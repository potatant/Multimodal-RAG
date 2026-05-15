"""
Phase 2 — Multimodal RAG Pipeline.

Hybrid retrieval over the text collection (which now also contains figure
captions of type='figure') + a CLIP-based image-similarity fallback for queries
that benefit from visual matching beyond what captions cover.

Image flow:
  - Primary path: figure-caption chunks retrieved by hybrid text retrieval
    bring their `image_path` along automatically (much higher precision than
    raw CLIP image-text similarity for academic figures).
  - Secondary path: top-N CLIP-text-image hits, deduped against the primary
    path. These pick up figures whose captions weren't extractable.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from dotenv import load_dotenv

from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder
from src.storage.vector_store import VectorStore
from src.generation.vlm_generator import VLMGenerator
from src.retrieval.bm25 import BM25Index
from src.retrieval.hybrid import HybridRetriever
from src.reranking.cross_encoder import CrossEncoderReranker

load_dotenv()
logger = logging.getLogger(__name__)


class MultimodalPipeline:
    def __init__(
        self,
        chroma_dir: str,
        text_top_k: int = 10,
        image_top_k: int = 4,
        image_distance_threshold: float = 0.95,
        max_images_in_context: int = 3,
        generation_model: str = "gpt-4o-mini",
        generation_backend: str = "ollama",
        ollama_text_model: str = "llama3.2",
        ollama_vision_model: str = "llava",
        text_embedding_model: str = "text-embedding-3-small",
        text_embedding_backend: str = "local",
        local_model: str = "BAAI/bge-base-en-v1.5",
        clip_model: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        embedding_cache_dir: str | None = None,
        bm25_index_path: str | None = None,
        reranker_model: str | None = None,
        rerank_top_n: int = 5,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        fused_top_k: int = 10,
        # Shared resources to avoid loading the same model twice
        text_embedder: TextEmbedder | None = None,
        image_embedder: ImageEmbedder | None = None,
        reranker: "CrossEncoderReranker | None" = None,
    ):
        self.text_top_k = text_top_k
        self.image_top_k = image_top_k
        self.image_distance_threshold = image_distance_threshold
        self.max_images_in_context = max_images_in_context

        self.text_embedder = text_embedder or TextEmbedder(
            model=text_embedding_model,
            backend=text_embedding_backend,
            local_model=local_model,
        )
        self.image_embedder = image_embedder or ImageEmbedder(
            model_name=clip_model,
            pretrained=clip_pretrained,
        )
        self.store = VectorStore(persist_dir=chroma_dir)
        self.generator = VLMGenerator(
            model=generation_model,
            backend=generation_backend,
            ollama_text_model=ollama_text_model,
            ollama_vision_model=ollama_vision_model,
        )

        bm25_index = None
        if bm25_index_path and Path(bm25_index_path).exists():
            try:
                bm25_index = BM25Index.load(bm25_index_path)
            except Exception as e:
                logger.warning("Could not load BM25 index at %s: %s", bm25_index_path, e)

        if reranker is None and reranker_model:
            try:
                reranker = CrossEncoderReranker(model_name=reranker_model)
            except Exception as e:
                logger.warning("Could not init reranker %s: %s", reranker_model, e)
        self.reranker = reranker

        self.retriever = HybridRetriever(
            vector_store=self.store,
            bm25_index=bm25_index,
            text_embedder=self.text_embedder,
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
        image_embedder: ImageEmbedder | None = None,
        reranker: "CrossEncoderReranker | None" = None,
    ) -> "MultimodalPipeline":
        emb = config["embeddings"]
        gen = config["generation"]
        ret = config.get("retrieval", {})
        rrk = config.get("reranker", {})
        paths = config["paths"]
        return cls(
            chroma_dir=paths["chroma_db"],
            text_top_k=ret.get("text_top_k", 10),
            image_top_k=ret.get("image_top_k", 4),
            image_distance_threshold=ret.get("image_distance_threshold", 0.95),
            max_images_in_context=gen.get("max_images_in_context", 3),
            generation_model=gen.get("model", "gpt-4o-mini"),
            generation_backend=gen.get("backend", "ollama"),
            ollama_text_model=gen.get("ollama_text_model", "llama3.2"),
            ollama_vision_model=gen.get("ollama_vision_model", "llava"),
            text_embedding_model=emb.get("text_model", "text-embedding-3-small"),
            text_embedding_backend=emb.get("backend", "local"),
            local_model=emb.get("local_model", "BAAI/bge-base-en-v1.5"),
            clip_model=emb["clip_model"],
            clip_pretrained=emb["clip_pretrained"],
            bm25_index_path=paths.get("bm25_index"),
            reranker_model=rrk.get("model"),
            rerank_top_n=rrk.get("top_n", 5),
            bm25_top_k=ret.get("bm25_top_k", 20),
            dense_top_k=ret.get("text_top_k", 20),
            fused_top_k=ret.get("final_top_k", 10),
            text_embedder=text_embedder,
            image_embedder=image_embedder,
            reranker=reranker,
        )

    def _retrieve_clip_images(self, question: str) -> list[dict]:
        """Secondary CLIP-based image retrieval, used to backfill primary path."""
        try:
            query_clip_emb = self.image_embedder.encode_text(question).tolist()
        except Exception as e:
            logger.warning("CLIP query encoding failed: %s", e)
            return []
        return self.store.query_images(
            query_clip_emb,
            top_k=self.image_top_k,
            distance_threshold=self.image_distance_threshold,
        )

    def query(self, question: str) -> dict:
        t0 = time.perf_counter()

        # Hybrid text retrieval (figure captions retrieved here too).
        retrieved = self.retriever.retrieve(question)
        chunks = retrieved["chunks"]
        retrieval_ms = sum(retrieved["timing_ms"].values())

        # Caption-linked images come through the chunk objects.
        primary_images: list[dict] = []
        seen_paths: set[str] = set()
        for c in chunks:
            p = c.get("image_path")
            if p and p not in seen_paths and Path(p).exists():
                seen_paths.add(p)
                primary_images.append({
                    "image_path": p,
                    "paper_id": c.get("paper_id", ""),
                    "page": c.get("page", -1),
                    "chunk_id": c.get("chunk_id", ""),
                    "source": "caption",
                })

        # CLIP fallback for queries where caption retrieval missed.
        t_clip = time.perf_counter()
        clip_image_results = []
        if len(primary_images) < self.max_images_in_context:
            clip_image_results = self._retrieve_clip_images(question)
        clip_ms = (time.perf_counter() - t_clip) * 1000

        secondary_images = []
        for r in clip_image_results:
            p = r["image_path"]
            if p in seen_paths:
                continue
            seen_paths.add(p)
            secondary_images.append({
                "image_path": p,
                "paper_id": r.get("paper_id", ""),
                "page": r.get("page", -1),
                "chunk_id": r.get("chunk_id", ""),
                "distance": r.get("distance"),
                "source": "clip",
            })

        all_image_records = primary_images + secondary_images
        all_image_paths = [r["image_path"] for r in all_image_records[: self.max_images_in_context]]

        t_gen = time.perf_counter()
        gen = self.generator.generate(
            query=question,
            text_chunks=chunks,
            image_paths=all_image_paths,
            max_images=self.max_images_in_context,
        )
        gen_ms = (time.perf_counter() - t_gen) * 1000

        latency_ms = (time.perf_counter() - t0) * 1000

        text_sources = [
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

        timing = {
            **retrieved["timing_ms"],
            "clip": round(clip_ms, 1),
            "generate": round(gen_ms, 1),
            "retrieval": round(retrieval_ms, 1),
            "total": round(latency_ms, 1),
        }

        return {
            "answer": gen["answer"],
            "citations": gen.get("citations", []),
            "model": gen.get("model", ""),
            "text_sources": text_sources,
            "image_sources": all_image_records,
            "used_images": gen.get("used_images", 0),
            "latency_ms": round(latency_ms, 1),
            "timing_ms": timing,
            "retrieval": {
                "dense_ids": retrieved["dense_ids"],
                "bm25_ids": retrieved["bm25_ids"],
                "fused_ids": retrieved["fused_ids"],
                "has_bm25": self.has_bm25,
                "has_reranker": self.has_reranker,
            },
            "mode": "multimodal",
        }

    def stream(self, question: str):
        retrieved = self.retriever.retrieve(question)
        chunks = retrieved["chunks"]
        text_sources = [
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
        primary_images: list[dict] = []
        seen_paths: set[str] = set()
        for c in chunks:
            p = c.get("image_path")
            if p and p not in seen_paths and Path(p).exists():
                seen_paths.add(p)
                primary_images.append({
                    "image_path": p,
                    "paper_id": c.get("paper_id", ""),
                    "page": c.get("page", -1),
                    "chunk_id": c.get("chunk_id", ""),
                    "source": "caption",
                })
        clip_image_results = (
            self._retrieve_clip_images(question)
            if len(primary_images) < self.max_images_in_context else []
        )
        for r in clip_image_results:
            p = r["image_path"]
            if p in seen_paths:
                continue
            seen_paths.add(p)
            primary_images.append({
                "image_path": p,
                "paper_id": r.get("paper_id", ""),
                "page": r.get("page", -1),
                "chunk_id": r.get("chunk_id", ""),
                "distance": r.get("distance"),
                "source": "clip",
            })

        yield {
            "type": "retrieval",
            "text_sources": text_sources,
            "image_sources": primary_images[: self.max_images_in_context],
            "timing_ms": retrieved["timing_ms"],
        }

        all_image_paths = [r["image_path"] for r in primary_images[: self.max_images_in_context]]
        for event in self.generator.stream(
            query=question,
            text_chunks=chunks,
            image_paths=all_image_paths,
            max_images=self.max_images_in_context,
        ):
            yield event
