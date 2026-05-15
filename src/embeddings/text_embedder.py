"""
Text embedding with two backends:

  backend="openai"  → OpenAI text-embedding-3-small (1536-dim) — requires API credits
  backend="local"   → sentence-transformers BAAI/bge-base-en-v1.5 (768-dim) — FREE, runs on CPU

Set in configs/config.yaml:
    embeddings:
      backend: local          # "openai" or "local"
      local_model: BAAI/bge-base-en-v1.5
      text_dim: 768           # must match the model above
"""

import json
import os
import hashlib
from pathlib import Path

import numpy as np
from tqdm import tqdm


# ── OpenAI backend ────────────────────────────────────────────────────────────

class _OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", cache_dir: Path | None = None):
        from openai import OpenAI
        from tenacity import retry, stop_after_attempt, wait_exponential
        self.model = model
        self.client = OpenAI()
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, text: str) -> str:
        return hashlib.md5(f"{self.model}:{text}".encode()).hexdigest()

    def _load(self, text: str):
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{self._cache_key(text)}.json"
        return json.load(open(p)) if p.exists() else None

    def _save(self, text: str, emb: list):
        if self.cache_dir:
            p = self.cache_dir / f"{self._cache_key(text)}.json"
            json.dump(emb, open(p, "w"))

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        from tenacity import retry, stop_after_attempt, wait_exponential
        from openai import RateLimitError

        @retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=60), reraise=True)
        def _call(t):
            return [d.embedding for d in self.client.embeddings.create(model=self.model, input=t).data]

        return _call(texts)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        embeddings = [None] * len(texts)
        uncached_idx, uncached_txt = [], []

        for i, t in enumerate(texts):
            c = self._load(t)
            if c is not None:
                embeddings[i] = c
            else:
                uncached_idx.append(i)
                uncached_txt.append(t)

        for start in tqdm(range(0, len(uncached_txt), batch_size),
                          desc="Embedding (OpenAI)", leave=False):
            batch = uncached_txt[start:start + batch_size]
            batch_embs = self.embed_batch(batch)
            for j, emb in enumerate(batch_embs):
                idx = uncached_idx[start + j]
                embeddings[idx] = emb
                self._save(uncached_txt[start + j], emb)

        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_batch([query])[0]


# ── Local sentence-transformers backend ───────────────────────────────────────

class _LocalEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        print(f"Loading local embedding model: {model_name}  (first run downloads ~400 MB)")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        print(f"Local embedder ready — dim={self.model.get_sentence_embedding_dimension()}")

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine similarity = dot product
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> list[float]:
        # BGE models benefit from a query prefix
        if "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"
        emb = self.model.encode([query], normalize_embeddings=True)
        return emb[0].tolist()


# ── Public interface ──────────────────────────────────────────────────────────

class TextEmbedder:
    """
    Unified text embedder. Choose backend via config:
        backend="openai"  → OpenAI API (requires credits)
        backend="local"   → sentence-transformers (free, CPU/GPU)
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        backend: str = "openai",
        local_model: str = "BAAI/bge-base-en-v1.5",
        cache_dir: str | None = None,
    ):
        self.backend = backend
        if backend == "openai":
            self._impl = _OpenAIEmbedder(
                model=model,
                cache_dir=Path(cache_dir) if cache_dir else None,
            )
        elif backend == "local":
            self._impl = _LocalEmbedder(model_name=local_model)
        else:
            raise ValueError(f"Unknown embedding backend: {backend!r}. Use 'openai' or 'local'.")

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self._impl.embed_texts(texts, batch_size=batch_size)

    def embed_chunks(self, chunks: list[dict], batch_size: int = 32) -> list[dict]:
        """Add 'embedding' key to each chunk dict in-place."""
        texts = [c["text"] for c in chunks]
        embeddings = self.embed_texts(texts, batch_size=batch_size)
        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb.tolist()
        return chunks

    def embed_query(self, query: str) -> list[float]:
        return self._impl.embed_query(query)
