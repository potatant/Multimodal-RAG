"""
BM25 sparse retrieval over the same chunk corpus that's in ChromaDB.

Why BM25 alongside dense retrieval:
  - Dense embeddings excel at semantic similarity ("how does attention work")
    but stumble on rare / out-of-distribution terms (specific model names,
    equation symbols, paper-specific jargon).
  - BM25 handles exact term matches well. Combining them via Reciprocal Rank
    Fusion (see hybrid.py) consistently outperforms either alone for academic
    QA workloads.

This module persists the index to disk so it doesn't have to be rebuilt every
time the app starts. The index is a single pickle file containing:
  - the rank_bm25 model
  - chunk_id list (positionally aligned with the model's documents)
  - tokenizer choice (for reproducibility)
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _default_tokenize(text: str) -> list[str]:
    """Lowercase + split on alphanumerics. Cheap, deterministic, no NLTK download."""
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    """Wraps rank_bm25.BM25Okapi with persistence."""

    def __init__(
        self,
        chunk_ids: list[str] | None = None,
        documents: list[list[str]] | None = None,
    ):
        self.chunk_ids: list[str] = chunk_ids or []
        # Tokenized document corpus, kept around so we can incrementally add later.
        self._tokenized: list[list[str]] = documents or []
        self._model = None
        if self._tokenized:
            self._build()

    def _build(self) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise ImportError(
                "rank-bm25 is required. Install with: pip install rank-bm25"
            ) from e
        self._model = BM25Okapi(self._tokenized)

    @classmethod
    def from_chunks(cls, chunks: Sequence[dict]) -> "BM25Index":
        """Build a fresh index from chunk dicts ({'chunk_id', 'text', ...})."""
        ids = [c["chunk_id"] for c in chunks]
        docs = [_default_tokenize(c["text"]) for c in chunks]
        idx = cls(chunk_ids=ids, documents=docs)
        return idx

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Return [(chunk_id, score)] sorted by descending BM25 score."""
        if self._model is None or not self.chunk_ids:
            return []
        tokens = _default_tokenize(query)
        if not tokens:
            return []
        scores = self._model.get_scores(tokens)
        # argsort descending — using a heap would be faster for very large corpora
        # but the chunk count here is in the low thousands, so this is fine.
        ranked = sorted(
            zip(self.chunk_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "chunk_ids": self.chunk_ids,
                    "tokenized": self._tokenized,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("Saved BM25 index: %d docs → %s", len(self.chunk_ids), path)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        idx = cls(
            chunk_ids=payload["chunk_ids"],
            documents=payload["tokenized"],
        )
        logger.info("Loaded BM25 index: %d docs ← %s", len(idx.chunk_ids), path)
        return idx
