"""Smoke tests for BM25 + RRF hybrid retrieval (no LLM, no chromadb required)."""

import tempfile

from src.retrieval.bm25 import BM25Index, _default_tokenize
from src.retrieval.hybrid import reciprocal_rank_fusion


def test_tokenizer_basic():
    assert _default_tokenize("Attention Is All You Need!") == ["attention", "is", "all", "you", "need"]


def test_bm25_returns_relevant_doc_first():
    chunks = [
        {"chunk_id": "a", "text": "Transformers use self-attention to model dependencies."},
        {"chunk_id": "b", "text": "Convolutional networks process images via local filters."},
        {"chunk_id": "c", "text": "Recurrent networks process sequences one step at a time."},
    ]
    idx = BM25Index.from_chunks(chunks)
    hits = idx.search("self attention transformers", top_k=3)
    assert hits[0][0] == "a", hits


def test_bm25_persistence_round_trip():
    chunks = [
        {"chunk_id": "x", "text": "alpha beta gamma"},
        {"chunk_id": "y", "text": "delta epsilon zeta"},
    ]
    idx = BM25Index.from_chunks(chunks)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        path = f.name
    try:
        idx.save(path)
        reload = BM25Index.load(path)
        hits = reload.search("alpha", top_k=1)
        assert hits[0][0] == "x"
    finally:
        import os
        os.unlink(path)


def test_rrf_prefers_documents_in_both_lists():
    dense = ["a", "b", "c", "d"]
    bm25 = ["c", "b", "a", "e"]
    fused = reciprocal_rank_fusion([dense, bm25])
    fused_ids = [cid for cid, _ in fused]
    # 'b' appears at rank 2 and 2 — should beat 'a' (rank 1, 3) on RRF.
    # but also both should be ahead of items only present in one list.
    assert set(fused_ids[:3]) >= {"a", "b", "c"}
    # 'd' (only in dense) and 'e' (only in bm25) should rank below them.
    assert fused_ids.index("d") > 2
    assert fused_ids.index("e") > 2
