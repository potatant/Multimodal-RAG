"""
Cross-encoder reranker.

A cross-encoder scores (query, candidate) pairs jointly, which is more accurate
than the dual-encoder dense retrieval used for the initial top-k. We retrieve
~20-30 candidates with cheap dense + BM25 retrieval, then rerank to top-N.

Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 (~90 MB, CPU-friendly).
"""

from __future__ import annotations

import logging
from typing import Sequence

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Thin wrapper around sentence-transformers' CrossEncoder.

    The model is lazily loaded so that environments that disable reranking
    (e.g. unit tests) don't pay the import + download cost.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for reranking. "
                "Install with: pip install sentence-transformers"
            ) from e
        logger.info("Loading cross-encoder reranker: %s", self.model_name)
        self._model = CrossEncoder(
            self.model_name,
            max_length=self.max_length,
            device=self.device,
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict],
        top_n: int = 5,
        text_key: str = "text",
        score_key: str = "rerank_score",
        batch_size: int = 32,
    ) -> list[dict]:
        """
        Rerank a list of candidate dicts. Each candidate must have a `text_key`
        field (default 'text'). Returns the top_n candidates by rerank score,
        with the score added under `score_key`.

        Original distance / dense rank is preserved on the dict for downstream
        analysis. Order is descending by rerank score.
        """
        if not candidates:
            return []
        if top_n <= 0:
            return []

        self._load()
        pairs = [(query, c[text_key]) for c in candidates]
        scores = self._model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        scored = []
        for cand, s in zip(candidates, scores):
            new = dict(cand)
            new[score_key] = float(s)
            scored.append(new)

        scored.sort(key=lambda c: c[score_key], reverse=True)
        return scored[:top_n]
