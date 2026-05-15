"""
Evaluation CLI.

Usage:
    # Generate QA pairs (one-time)
    python scripts/evaluate.py generate-qa --out data/qa_pairs/eval.jsonl

    # Evaluate a pipeline against the QA set
    python scripts/evaluate.py run --mode baseline    --qa data/qa_pairs/eval.jsonl
    python scripts/evaluate.py run --mode multimodal  --qa data/qa_pairs/eval.jsonl

    # Compare baseline vs multimodal side-by-side
    python scripts/evaluate.py compare --qa data/qa_pairs/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.qa_generator import generate_qa_pairs, load_qa_pairs
from src.evaluation.ragas_eval import evaluate_pipeline
from src.ingestion.chunker import load_chunks_from_dir
from src.pipeline.baseline_pipeline import BaselinePipeline
from src.pipeline.multimodal_pipeline import MultimodalPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def cmd_generate_qa(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    chunks = load_chunks_from_dir(config["paths"]["processed_text"])
    if not chunks:
        raise SystemExit(
            f"No chunks found at {config['paths']['processed_text']!r}. "
            "Run `python scripts/build_index.py --phase 1` first."
        )

    out = args.out or str(Path(config["paths"]["qa_pairs"]) / "eval.jsonl")
    rows = generate_qa_pairs(
        chunks=chunks,
        output_path=out,
        qa_pairs_per_paper=config.get("evaluation", {}).get("qa_pairs_per_paper", 5),
        backend=args.backend or config.get("generation", {}).get("backend", "ollama"),
        ollama_text_model=config.get("generation", {}).get("ollama_text_model", "llama3.2"),
    )
    print(f"Wrote {len(rows)} QA pairs → {out}")


def _build_pipeline(mode: str, config: dict):
    if mode == "baseline":
        return BaselinePipeline.from_config(config)
    if mode == "multimodal":
        return MultimodalPipeline.from_config(config)
    raise ValueError(f"Unknown mode: {mode}")


def _run_eval(pipeline, qa_pairs, metrics):
    def _progress(i, n):
        if i % 5 == 0 or i == n:
            logger.info("  evaluated %d/%d", i, n)
    return evaluate_pipeline(pipeline, qa_pairs, metrics_to_run=metrics, progress=_progress)


def cmd_run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    qa = load_qa_pairs(args.qa)
    if args.limit:
        qa = qa[: args.limit]
    pipeline = _build_pipeline(args.mode, config)
    metrics = config.get("evaluation", {}).get("ragas_metrics") or None
    result = _run_eval(pipeline, qa, metrics)

    summary = {
        "mode": args.mode,
        "n": result.n,
        "hit_at_k": round(result.hit_at_k, 4),
        "mean_latency_ms": round(result.mean_latency_ms, 1),
        "p95_latency_ms": round(result.p95_latency_ms, 1),
        "ragas": {k: round(v, 4) for k, v in result.ragas.items()},
    }
    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Wrote per-row results → {args.out}")


def cmd_compare(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    qa = load_qa_pairs(args.qa)
    if args.limit:
        qa = qa[: args.limit]
    metrics = config.get("evaluation", {}).get("ragas_metrics") or None

    summaries = {}
    for mode in ("baseline", "multimodal"):
        logger.info("Evaluating %s pipeline on %d QA pairs …", mode, len(qa))
        pipeline = _build_pipeline(mode, config)
        result = _run_eval(pipeline, qa, metrics)
        summaries[mode] = {
            "n": result.n,
            "hit_at_k": round(result.hit_at_k, 4),
            "mean_latency_ms": round(result.mean_latency_ms, 1),
            "p95_latency_ms": round(result.p95_latency_ms, 1),
            "ragas": {k: round(v, 4) for k, v in result.ragas.items()},
        }

    print("\n=== COMPARISON ===")
    print(json.dumps(summaries, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2)
        print(f"Wrote summaries → {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Evaluation CLI")
    parser.add_argument("--config", default="configs/config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-qa", help="Generate QA pairs from indexed chunks")
    p_gen.add_argument("--out", help="Output JSONL path")
    p_gen.add_argument("--backend", help="LLM backend (openai|ollama). Default = config.generation.backend")
    p_gen.set_defaults(func=cmd_generate_qa)

    p_run = sub.add_parser("run", help="Evaluate one pipeline mode")
    p_run.add_argument("--mode", choices=["baseline", "multimodal"], required=True)
    p_run.add_argument("--qa", required=True, help="Path to qa pairs JSONL")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--out", help="Optional path to write per-row JSON")
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="Evaluate baseline AND multimodal, side by side")
    p_cmp.add_argument("--qa", required=True)
    p_cmp.add_argument("--limit", type=int, default=None)
    p_cmp.add_argument("--out", help="Optional path to write JSON summary")
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
