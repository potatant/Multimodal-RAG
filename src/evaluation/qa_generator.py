"""
Synthetic QA pair generation for evaluation.

Given a set of text chunks, sample a subset and ask an LLM to produce a
question-answer pair grounded in each chunk. The chunk itself is the gold
"context", which we reuse for context-precision/recall metrics.

Output schema (one row per pair):
    {
        "question": str,
        "ground_truth": str,
        "context": str,
        "paper_id": str,
        "page": int,
        "chunk_id": str,
    }

Saved as JSONL — easy to load into datasets / pandas / RAGAS.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterable

import httpx
from openai import OpenAI

logger = logging.getLogger(__name__)


QA_GEN_PROMPT = """\
You are designing an evaluation set for a research-paper RAG system.

Given the passage below, produce ONE question and answer pair that:
  - is fully answerable from the passage alone
  - is specific and not trivial (avoid "what is this paper about")
  - has a concise factual answer (1-3 sentences)

Return STRICT JSON with exactly two keys:
  {"question": "...", "answer": "..."}

Passage:
\"\"\"
{passage}
\"\"\"
"""


def _make_client(backend: str, ollama_text_model: str) -> tuple[OpenAI, str]:
    if backend == "openai":
        return OpenAI(timeout=httpx.Timeout(60.0)), "gpt-4o-mini"
    return (
        OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            timeout=httpx.Timeout(180.0),
        ),
        ollama_text_model,
    )


def _generate_one(client: OpenAI, model: str, passage: str) -> dict | None:
    """Single chunk → one QA pair, parsed from a JSON-only response."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Reply with valid JSON only. No preamble."},
                {"role": "user", "content": QA_GEN_PROMPT.format(passage=passage[:4000])},
            ],
            max_tokens=400,
            temperature=0.2,
        )
        text = (response.choices[0].message.content or "").strip()
        # Trim Markdown fencing if the model insists on it.
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].lstrip()
        payload = json.loads(text)
        q = (payload.get("question") or "").strip()
        a = (payload.get("answer") or "").strip()
        if not q or not a:
            return None
        return {"question": q, "answer": a}
    except Exception as e:
        logger.warning("QA generation failed for chunk: %s", e)
        return None


def sample_chunks_for_eval(
    chunks: list[dict],
    qa_pairs_per_paper: int = 5,
    seed: int = 42,
    min_token_count: int = 80,
) -> list[dict]:
    """Stratified sample: up to N chunks per paper, longer chunks preferred."""
    rng = random.Random(seed)
    by_paper: dict[str, list[dict]] = {}
    for c in chunks:
        if c.get("token_count", 0) < min_token_count:
            continue
        if c.get("type") not in (None, "text"):
            # Eval QA from prose, not from raw markdown tables / figure captions.
            continue
        by_paper.setdefault(c["paper_id"], []).append(c)

    sampled: list[dict] = []
    for paper_id, paper_chunks in by_paper.items():
        rng.shuffle(paper_chunks)
        sampled.extend(paper_chunks[:qa_pairs_per_paper])
    return sampled


def generate_qa_pairs(
    chunks: list[dict],
    output_path: str,
    qa_pairs_per_paper: int = 5,
    backend: str = "openai",
    ollama_text_model: str = "llama3.2",
    seed: int = 42,
) -> list[dict]:
    """Generate QA pairs and persist as JSONL."""
    client, model = _make_client(backend, ollama_text_model)
    sampled = sample_chunks_for_eval(
        chunks, qa_pairs_per_paper=qa_pairs_per_paper, seed=seed,
    )
    logger.info("Generating QA pairs for %d sampled chunks (model=%s)", len(sampled), model)

    rows: list[dict] = []
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(sampled, 1):
            qa = _generate_one(client, model, chunk["text"])
            if not qa:
                continue
            row = {
                "question": qa["question"],
                "ground_truth": qa["answer"],
                "context": chunk["text"],
                "paper_id": chunk["paper_id"],
                "page": chunk.get("page", -1),
                "chunk_id": chunk["chunk_id"],
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 10 == 0:
                logger.info("  generated %d/%d QA pairs", i, len(sampled))
    logger.info("Wrote %d QA pairs → %s", len(rows), output_path)
    return rows


def load_qa_pairs(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_qa_pairs(path: str) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
