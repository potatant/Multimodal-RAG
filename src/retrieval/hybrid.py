"""
Hybrid retrieval: dense (ChromaDB) + BM25 with Reciprocal Rank Fusion (RRF),
optionally followed by a cross-encoder rerank.

RRF formula (Cormack et al. 2009): score(d) = sum_i 1 / (k + rank_i(d))
where rank_i is the rank of document d in retriever i's result list. RRF needs
no score calibration between retrievers, which is exactly what we want when
mixing cosine distances and BM25 raw scores.

Pipeline:
    query ──► dense top_k_dense  ─┐
              BM25  top_k_sparse ─┴─► RRF fuse ──► top fused N
                                                    │
                                       (optional)   ▼
                                            cross-encoder rerank top_n
"""

from __future__ import annotations

import logging
import time
from typing import Sequence

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    Standard RRF over multiple ranked lists of chunk_ids.

    `k=60` is the value originally used by Cormack et al.; it works well in
    practice across IR benchmarks and we have no reason to tune it here.
    """
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    """Dense + BM25 fusion. Reranker is optional."""

    def __init__(
        self,
        vector_store,
        bm25_index,
        text_embedder,
        reranker=None,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        fused_top_k: int = 10,
        rerank_top_n: int = 5,
        rrf_k: int = 60,
    ):
        self.store = vector_store
        self.bm25 = bm25_index
        self.embedder = text_embedder
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.fused_top_k = fused_top_k
        self.rerank_top_n = rerank_top_n
        self.rrf_k = rrf_k

    def retrieve(self, query: str) -> dict:
        """
        Returns {
            'chunks': [...final chunks...],
            'timing_ms': {'embed', 'dense', 'bm25', 'fuse', 'hydrate', 'rerank'},
            'dense_ids', 'bm25_ids', 'fused_ids',  # for diagnostics
        }
        """
        timing: dict[str, float] = {}

        # 1. Dense retrieval
        t = time.perf_counter()
        q_emb = self.embedder.embed_query(query)
        timing["embed"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        dense_hits = self.store.query_text(q_emb, top_k=self.dense_top_k)
        dense_ids = [h["chunk_id"] for h in dense_hits]
        timing["dense"] = (time.perf_counter() - t) * 1000

        # 2. BM25 retrieval
        t = time.perf_counter()
        bm25_hits = self.bm25.search(query, top_k=self.bm25_top_k) if self.bm25 else []
        bm25_ids = [cid for cid, _ in bm25_hits]
        timing["bm25"] = (time.perf_counter() - t) * 1000

        # 3. Reciprocal rank fusion
        t = time.perf_counter()
        if bm25_ids:
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=self.rrf_k)
        else:
            # Fall back to dense ordering when BM25 is unavailable.
            fused = [(cid, 1.0 / (self.rrf_k + i + 1)) for i, cid in enumerate(dense_ids)]
        fused_ids = [cid for cid, _ in fused[: self.fused_top_k]]
        timing["fuse"] = (time.perf_counter() - t) * 1000

        # 4. Hydrate fused ids back to full chunk dicts (BM25-only ids missing text).
        t = time.perf_counter()
        dense_by_id = {h["chunk_id"]: h for h in dense_hits}
        missing = [cid for cid in fused_ids if cid not in dense_by_id]
        hydrated = self.store.get_text_chunks_by_id(missing) if missing else []
        hydrated_by_id = {h["chunk_id"]: h for h in hydrated}

        candidates: list[dict] = []
        for cid in fused_ids:
            base = dense_by_id.get(cid) or hydrated_by_id.get(cid)
            if base is None:
                continue
            # Annotate provenance (dense / bm25 / both) — useful for the UI.
            in_dense = cid in dense_ids
            in_bm25 = cid in bm25_ids
            base = dict(base)
            base["retrieval_source"] = (
                "dense+bm25" if in_dense and in_bm25
                else "dense" if in_dense
                else "bm25"
            )
            candidates.append(base)
        timing["hydrate"] = (time.perf_counter() - t) * 1000

        # 5. Optional cross-encoder rerank.
        t = time.perf_counter()
        if self.reranker is not None and candidates:
            final = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_n=self.rerank_top_n,
            )
        else:
            final = candidates[: self.rerank_top_n]
        timing["rerank"] = (time.perf_counter() - t) * 1000

        return {
            "chunks": final,
            "timing_ms": {k: round(v, 1) for k, v in timing.items()},
            "dense_ids": dense_ids,
            "bm25_ids": bm25_ids,
            "fused_ids": fused_ids,
        }
