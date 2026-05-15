"""
RAGAS evaluation harness for a configured pipeline.

Computes:
  - faithfulness: how much of the answer is grounded in the retrieved context
  - answer_relevancy: how on-point the answer is for the question
  - context_precision: of the retrieved context, what fraction is relevant
  - context_recall: of the gold context, what fraction was retrieved

We also compute lightweight non-RAGAS metrics that don't require an LLM judge:
  - retrieval_hit@k: did the gold chunk_id appear in the top-k retrieved set?
  - mean latency / p95 latency

Usage:
    from src.evaluation.ragas_eval import evaluate_pipeline
    metrics = evaluate_pipeline(pipeline, qa_pairs)
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field, asdict
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Aggregate metrics + per-row details."""
    n: int = 0
    hit_at_k: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    ragas: dict[str, float] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return s[idx]


def _extract_contexts(result: dict) -> list[str]:
    """Pull retrieved-context texts from either pipeline shape."""
    if "sources" in result:
        return [s.get("snippet") or s.get("text") or "" for s in result["sources"]]
    if "text_sources" in result:
        return [s.get("snippet") or s.get("text") or "" for s in result["text_sources"]]
    return []


def _extract_chunk_ids(result: dict) -> list[str]:
    src = result.get("sources") or result.get("text_sources") or []
    return [s.get("chunk_id", "") for s in src]


def run_pipeline_on_qa(
    pipeline,
    qa_pairs: list[dict],
    progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """
    Run the pipeline once per QA pair. Returns rows with:
        { question, ground_truth, gold_chunk_id, retrieved_chunk_ids,
          contexts, answer, latency_ms, hit }
    """
    rows: list[dict] = []
    for i, qa in enumerate(qa_pairs, 1):
        question = qa["question"]
        gold_chunk_id = qa.get("chunk_id")
        try:
            result = pipeline.query(question)
        except Exception as e:
            logger.warning("Pipeline failed on Q=%r: %s", question, e)
            continue
        retrieved_ids = _extract_chunk_ids(result)
        contexts = _extract_contexts(result)
        rows.append({
            "question": question,
            "ground_truth": qa.get("ground_truth", ""),
            "gold_chunk_id": gold_chunk_id,
            "retrieved_chunk_ids": retrieved_ids,
            "contexts": contexts,
            "answer": result.get("answer", ""),
            "latency_ms": result.get("latency_ms", 0.0),
            "hit": gold_chunk_id in retrieved_ids if gold_chunk_id else None,
        })
        if progress:
            progress(i, len(qa_pairs))
    return rows


def compute_lightweight_metrics(rows: list[dict]) -> dict:
    """Hit@k + latency stats. No LLM judge required."""
    if not rows:
        return {"n": 0, "hit_at_k": 0.0, "mean_latency_ms": 0.0, "p95_latency_ms": 0.0}
    hits = [r["hit"] for r in rows if r["hit"] is not None]
    lats = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    return {
        "n": len(rows),
        "hit_at_k": (sum(1 for h in hits if h) / len(hits)) if hits else 0.0,
        "mean_latency_ms": statistics.mean(lats) if lats else 0.0,
        "p95_latency_ms": _percentile(lats, 0.95),
    }


def compute_ragas_metrics(
    rows: list[dict],
    metrics_to_run: list[str] | None = None,
) -> dict[str, float]:
    """
    Compute RAGAS metrics. Requires `ragas`, `datasets`, and a configured
    LLM judge (env vars OPENAI_API_KEY for OpenAI judge by default).

    Skipped silently if RAGAS isn't installed — `compute_lightweight_metrics`
    still gives a useful baseline in that case.
    """
    metrics_to_run = metrics_to_run or [
        "faithfulness", "answer_relevancy",
        "context_precision", "context_recall",
    ]

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness as m_faithfulness,
            answer_relevancy as m_answer_relevancy,
            context_precision as m_context_precision,
            context_recall as m_context_recall,
        )
    except ImportError:
        logger.warning("RAGAS or datasets not installed; skipping RAGAS metrics.")
        return {}

    metric_map = {
        "faithfulness": m_faithfulness,
        "answer_relevancy": m_answer_relevancy,
        "context_precision": m_context_precision,
        "context_recall": m_context_recall,
    }
    selected = [metric_map[m] for m in metrics_to_run if m in metric_map]
    if not selected:
        return {}

    valid_rows = [r for r in rows if r.get("answer") and r.get("contexts")]
    if not valid_rows:
        logger.warning("No valid rows for RAGAS evaluation.")
        return {}

    ds = Dataset.from_list([
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"],
            "ground_truth": r.get("ground_truth", ""),
        }
        for r in valid_rows
    ])
    logger.info("Running RAGAS on %d rows; metrics=%s", len(ds), metrics_to_run)
    result = evaluate(ds, metrics=selected)
    # ragas returns an object with .to_pandas(); reduce to means.
    df = result.to_pandas()
    return {col: float(df[col].mean()) for col in df.columns if col in metric_map}


def evaluate_pipeline(
    pipeline,
    qa_pairs: list[dict],
    metrics_to_run: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> EvalResult:
    """End-to-end: run pipeline, compute lightweight + RAGAS metrics."""
    rows = run_pipeline_on_qa(pipeline, qa_pairs, progress=progress)
    light = compute_lightweight_metrics(rows)
    ragas = compute_ragas_metrics(rows, metrics_to_run=metrics_to_run)
    return EvalResult(
        n=light["n"],
        hit_at_k=light["hit_at_k"],
        mean_latency_ms=light["mean_latency_ms"],
        p95_latency_ms=light["p95_latency_ms"],
        ragas=ragas,
        rows=rows,
    )
