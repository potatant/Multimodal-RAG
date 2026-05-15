"""
Section-aware chunker.

Goals over the original sliding-window chunker:
  1. Don't slice mid-sentence. Sliding by tokens routinely cut "the model com-"
     | "petes with..." which is meaningless to a retriever. We split on sentence
     boundaries first, then group sentences into ~target-token windows.
  2. Carry section context. Prepend the most recent section header to each
     chunk, e.g. "[Methods] We trained ResNet-50...". This boosts retrieval
     because chunks gain section-specific signal.
  3. Detect headers cheaply. We use heuristics that work on the
     PyMuPDF block stream without needing a layout model.

Output is shape-compatible with the original chunker — downstream embedder /
store don't need to change.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
import json

import tiktoken
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── Section header detection ────────────────────────────────────────────────

# Numbered section: "1 Introduction", "1.2 Method", "3.4.1 Training details"
NUMBERED_HEADER_RE = re.compile(
    r"^\s*(?P<num>\d+(?:\.\d+){0,3})\.?\s+(?P<title>[A-Z][A-Za-z0-9 ,'\-/&:]{2,80})\s*$"
)
# Common unnumbered headers in academic papers.
UNNUMBERED_HEADER_RE = re.compile(
    r"^\s*(?P<title>"
    r"Abstract|Introduction|Background|Related Work|Method(?:s|ology)?|Approach|"
    r"Experiments?|Results?|Discussion|Conclusion(?:s)?|References?|"
    r"Acknowledgements?|Appendix|Limitations?"
    r")\s*$",
    re.IGNORECASE,
)

# Sentence boundary regex. Doesn't match perfectly inside abbreviations
# (e.g. "et al.") but is good enough for chunk boundaries — overshooting one
# sentence is far cheaper than splitting in the middle of one.
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def _classify_block(text: str) -> tuple[str, str | None]:
    """Return ('header', title) or ('body', None)."""
    text = text.strip()
    if not text or len(text) > 120:
        return "body", None
    # Strip trailing whitespace / newlines from the test text.
    one_line = text.replace("\n", " ").strip()

    m = NUMBERED_HEADER_RE.match(one_line)
    if m:
        # Filter out figure / table captions that look like "1. Figure 2: ..."
        title = m.group("title").strip()
        if title.lower().startswith(("figure", "fig.", "table")):
            return "body", None
        return "header", f"{m.group('num')} {title}"

    m = UNNUMBERED_HEADER_RE.match(one_line)
    if m:
        return "header", m.group("title").title()

    return "body", None


def _split_sentences(text: str) -> list[str]:
    text = text.replace("\n", " ").strip()
    if not text:
        return []
    parts = SENTENCE_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text_blocks_section_aware(
    blocks: list[dict],
    paper_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_size: int = 100,
    encoding_name: str = "cl100k_base",
) -> list[dict]:
    """
    Section-aware sentence-bounded chunker. Same return shape as
    the original chunker, plus a 'section' field on every chunk.
    """
    enc = tiktoken.get_encoding(encoding_name)

    # 1. Walk blocks, classify, accumulate (section, page, sentences).
    #    A 'segment' is a contiguous run of body blocks under one section header.
    current_section = "Body"
    segments: list[dict] = [{"section": current_section, "items": []}]

    for block in blocks:
        kind, title = _classify_block(block["text"])
        if kind == "header" and title:
            current_section = title
            segments.append({"section": current_section, "items": []})
            continue
        sentences = _split_sentences(block["text"])
        for s in sentences:
            segments[-1]["items"].append({"text": s, "page": block["page"]})

    # 2. Within each segment, build chunks of ~chunk_size tokens by
    #    accumulating sentences and flushing when the next sentence would
    #    overflow. Overlap is implemented by keeping the last N tokens of the
    #    previous chunk as the seed of the next.
    chunks: list[dict] = []
    chunk_idx = 0

    for seg in segments:
        if not seg["items"]:
            continue
        section = seg["section"]
        section_prefix = f"[{section}] " if section else ""
        # Track tokens per sentence so we can decide where to flush.
        sent_with_tokens = [
            {**item, "tokens": enc.encode(item["text"])} for item in seg["items"]
        ]

        buffer: list[dict] = []
        buffer_token_count = 0

        def _flush(force: bool = False) -> None:
            nonlocal chunk_idx, buffer, buffer_token_count
            if not buffer:
                return
            if buffer_token_count < min_chunk_size and not force:
                return
            text = section_prefix + " ".join(item["text"] for item in buffer)
            pages = [item["page"] for item in buffer]
            dominant_page = max(set(pages), key=pages.count)
            chunks.append({
                "chunk_id": f"{paper_id}_chunk_{chunk_idx}",
                "paper_id": paper_id,
                "page": dominant_page,
                "text": text,
                "token_count": buffer_token_count,
                "type": "text",
                "section": section,
            })
            chunk_idx += 1

            # Build overlap seed by keeping the tail tokens of the buffer as
            # whole sentences (avoids cutting mid-sentence into the next chunk).
            tail: list[dict] = []
            tail_tokens = 0
            for item in reversed(buffer):
                if tail_tokens + len(item["tokens"]) > overlap:
                    break
                tail.insert(0, item)
                tail_tokens += len(item["tokens"])
            buffer = tail
            buffer_token_count = tail_tokens

        for item in sent_with_tokens:
            t_count = len(item["tokens"])
            # Edge case: a single sentence longer than chunk_size — emit it as
            # its own chunk so we never block the pipeline.
            if t_count > chunk_size:
                _flush(force=True)
                chunks.append({
                    "chunk_id": f"{paper_id}_chunk_{chunk_idx}",
                    "paper_id": paper_id,
                    "page": item["page"],
                    "text": section_prefix + item["text"],
                    "token_count": t_count,
                    "type": "text",
                    "section": section,
                })
                chunk_idx += 1
                continue
            if buffer_token_count + t_count > chunk_size and buffer:
                _flush()
            buffer.append(item)
            buffer_token_count += t_count

        _flush(force=True)

    return chunks


def chunk_all_papers_section_aware(
    parsed_papers: list[dict],
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_size: int = 100,
    save_dir: str | None = None,
) -> list[dict]:
    """Section-aware variant of chunker.chunk_all_papers."""
    all_chunks = []
    for parsed in tqdm(parsed_papers, desc="Chunking text (section-aware)"):
        paper_id = parsed["paper_id"]
        chunks = chunk_text_blocks_section_aware(
            blocks=parsed["text_blocks"],
            paper_id=paper_id,
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )
        all_chunks.extend(chunks)

        if save_dir and chunks:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            out_path = Path(save_dir) / f"{paper_id}_chunks.json"
            with open(out_path, "w") as f:
                json.dump(chunks, f, indent=2)

    logger.info("Created %d section-aware chunks from %d papers",
                len(all_chunks), len(parsed_papers))
    return all_chunks
