"""
Phase 1 — Baseline Text-Only RAG Pipeline.

Now uses hybrid retrieval (dense + BM25 with RRF) and an optional cross-encoder
reranker. Falls back to dense-only when the BM25 index isn't on disk yet, so
existing builds keep working.

Query flow:
  user query
    → embed (TextEmbedder)
    → dense top-k from ChromaDB  ┐
    → BM25 top-k from disk index ┴── RRF fuse
    → cross-encoder rerank (optional)
    → VLM text-only generation
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from dotenv import load_dotenv

from src.embeddings.text_embedder import TextEmbedder
from src.storage.vector_store import VectorStore
from src.generation.vlm_generator import VLMGenerator
from src.retrieval.bm25 import BM25Index
from src.retrieval.hybrid import HybridRetriever
from src.reranking.cross_encoder import CrossEncoderReranker

load_dotenv()
logger = logging.getLogger(__name__)


class BaselinePipeline:
    def __init__(
        self,
        chroma_dir: str,
        text_top_k: int = 10,
        generation_model: str = "gpt-4o-mini",
        generation_backend: str = "ollama",
        ollama_text_model: str = "llama3.2",
        ollama_vision_model: str = "llava",
        embedding_model: str = "text-embedding-3-small",
        embedding_backend: str = "local",
        local_model: str = "BAAI/bge-base-en-v1.5",
        embedding_cache_dir: str | None = None,
        # Hybrid + reranker config
        bm25_index_path: str | None = None,
        reranker_model: str | None = None,
        rerank_top_n: int = 5,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        fused_top_k: int = 10,
        # Shared resources — passed in to avoid loading the same model twice
        # when the baseline and multimodal pipelines coexist (e.g. Gradio app).
        text_embedder: TextEmbedder | None = None,
        reranker: "CrossEncoderReranker | None" = None,
    ):
        self.top_k = text_top_k
        self.embedder = text_embedder or TextEmbedder(
            model=embedding_model,
            backend=embedding_backend,
            local_model=local_model,
        )
        self.store = VectorStore(persist_dir=chroma_dir)
        self.generator = VLMGenerator(
            model=generation_model,
            backend=generation_backend,
            ollama_text_model=ollama_text_model,
            ollama_vision_model=ollama_vision_model,
        )

        # Load BM25 index if available
        bm25_index = None
        if bm25_index_path and Path(bm25_index_path).exists():
            try:
                bm25_index = BM25Index.load(bm25_index_path)
            except Exception as e:
                logger.warning("Could not load BM25 index at %s: %s", bm25_index_path, e)

        # Load reranker if configured (skip if a shared one was passed in)
        if reranker is None and reranker_model:
            try:
                reranker = CrossEncoderReranker(model_name=reranker_model)
            except Exception as e:
                logger.warning("Could not init reranker %s: %s", reranker_model, e)
        self.reranker = reranker

        self.retriever = HybridRetriever(
            vector_store=self.store,
            bm25_index=bm25_index,
            text_embedder=self.embedder,
            reranker=reranker,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            fused_top_k=fused_top_k,
            rerank_top_n=rerank_top_n,
        )
        self.has_bm25 = bm25_index is not None
        self.has_reranker = reranker is not None

    @classmethod
    def from_config(
        cls,
        config: dict,
        text_embedder: TextEmbedder | None = None,
        reranker: "CrossEncoderReranker | None" = None,
    ) -> "BaselinePipeline":
        emb = config["embeddings"]
        gen = config["generation"]
        ret = config.get("retrieval", {})
        rrk = config.get("reranker", {})
        paths = config["paths"]
        return cls(
            chroma_dir=paths["chroma_db"],
            text_top_k=ret.get("text_top_k", 10),
            generation_model=gen.get("model", "gpt-4o-mini"),
            generation_backend=gen.get("backend", "ollama"),
            ollama_text_model=gen.get("ollama_text_model", "llama3.2"),
            ollama_vision_model=gen.get("ollama_vision_model", "llava"),
            embedding_model=emb.get("text_model", "text-embedding-3-small"),
            embedding_backend=emb.get("backend", "local"),
            local_model=emb.get("local_model", "BAAI/bge-base-en-v1.5"),
            bm25_index_path=paths.get("bm25_index"),
            reranker_model=rrk.get("model"),
            rerank_top_n=rrk.get("top_n", 5),
            bm25_top_k=ret.get("bm25_top_k", 20),
            dense_top_k=ret.get("text_top_k", 20),
            fused_top_k=ret.get("final_top_k", 10),
            text_embedder=text_embedder,
            reranker=reranker,
        )

    def query(self, question: str) -> dict:
        """
        Run the baseline text-only RAG pipeline.

        Returns:
            {
                answer, sources, citations, latency_ms, mode,
                timing_ms: {embed, dense, bm25, fuse, hydrate, rerank, generate, total},
                retrieval: {dense_ids, bm25_ids, fused_ids, has_bm25, has_reranker},
            }
        """
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question)
        t_retrieval = (time.perf_counter() - t0) * 1000

        chunks = retrieved["chunks"]
        # Caption-linked images: surfaced automatically by VLMGenerator.
        t_gen = time.perf_counter()
        gen = self.generator.generate(
            query=question,
            text_chunks=chunks,
            image_paths=None,
        )
        gen_ms = (time.perf_counter() - t_gen) * 1000

        latency_ms = (time.perf_counter() - t0) * 1000

        sources = [
            {
                "chunk_id": c["chunk_id"],
                "paper_id": c.get("paper_id", ""),
                "page": c.get("page", -1),
                "type": c.get("type", "text"),
                "section": c.get("section", ""),
                "snippet": (c.get("text") or "")[:300],
                "distance": c.get("distance"),
                "rerank_score": c.get("rerank_score"),
                "retrieval_source": c.get("retrieval_source", ""),
                "image_path": c.get("image_path"),
            }
            for c in chunks
        ]

        timing = {**retrieved["timing_ms"], "generate": round(gen_ms, 1),
                  "total": round(latency_ms, 1), "retrieval": round(t_retrieval, 1)}

        return {
            "answer": gen["answer"],
            "citations": gen.get("citations", []),
            "model": gen.get("model", ""),
            "sources": sources,
            "latency_ms": round(latency_ms, 1),
            "timing_ms": timing,
            "retrieval": {
                "dense_ids": retrieved["dense_ids"],
                "bm25_ids": retrieved["bm25_ids"],
                "fused_ids": retrieved["fused_ids"],
                "has_bm25": self.has_bm25,
                "has_reranker": self.has_reranker,
            },
            "mode": "baseline",
        }

    def stream(self, question: str):
        """Yields token deltas + final metadata. See VLMGenerator.stream."""
        retrieved = self.retriever.retrieve(question)
        chunks = retrieved["chunks"]
        sources = [
            {
                "chunk_id": c["chunk_id"],
                "paper_id": c.get("paper_id", ""),
                "page": c.get("page", -1),
                "type": c.get("type", "text"),
                "section": c.get("section", ""),
                "snippet": (c.get("text") or "")[:300],
                "distance": c.get("distance"),
                "rerank_score": c.get("rerank_score"),
                "retrieval_source": c.get("retrieval_source", ""),
                "image_path": c.get("image_path"),
            }
            for c in chunks
        ]
        # Surface retrieval state up front so the UI can render sources before
        # generation completes.
        yield {
            "type": "retrieval",
            "sources": sources,
            "timing_ms": retrieved["timing_ms"],
        }
        for event in self.generator.stream(
            query=question,
            text_chunks=chunks,
            image_paths=None,
        ):
            yield event
