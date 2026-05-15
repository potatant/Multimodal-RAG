"""
Token-aware sliding window text chunker using tiktoken.
Produces overlapping chunks from a list of text blocks (from pdf_parser).
"""

import json
from pathlib import Path

import tiktoken
from tqdm import tqdm


def chunk_text_blocks(
    blocks: list[dict],
    paper_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_size: int = 100,
    encoding_name: str = "cl100k_base",
) -> list[dict]:
    """
    Sliding window chunker over a list of text blocks.

    Concatenates all blocks into a single token stream while tracking the
    source page for each token. Each chunk records the dominant page.

    Returns list of dicts:
        {chunk_id, paper_id, page, text, token_count, type='text'}
    """
    enc = tiktoken.get_encoding(encoding_name)

    # Build flat token stream with per-token page provenance
    tokens: list[int] = []
    token_pages: list[int] = []

    for block in blocks:
        block_tokens = enc.encode(block["text"])
        tokens.extend(block_tokens)
        token_pages.extend([block["page"]] * len(block_tokens))

    if not tokens:
        return []

    chunks = []
    chunk_idx = 0
    pos = 0

    while pos < len(tokens):
        end = min(pos + chunk_size, len(tokens))
        chunk_tokens = tokens[pos:end]

        if len(chunk_tokens) < min_chunk_size:
            # Absorb remaining tokens into the last chunk if possible
            if chunks:
                last = chunks[-1]
                extra_text = enc.decode(chunk_tokens)
                last["text"] = last["text"] + " " + extra_text
                last["token_count"] += len(chunk_tokens)
            break

        chunk_text = enc.decode(chunk_tokens)
        pages_in_chunk = token_pages[pos:end]
        dominant_page = max(set(pages_in_chunk), key=pages_in_chunk.count)

        chunks.append({
            "chunk_id": f"{paper_id}_chunk_{chunk_idx}",
            "paper_id": paper_id,
            "page": dominant_page,
            "text": chunk_text,
            "token_count": len(chunk_tokens),
            "type": "text",
        })

        pos += chunk_size - overlap
        chunk_idx += 1

    return chunks


def chunk_all_papers(
    parsed_papers: list[dict],
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_size: int = 100,
    save_dir: str | None = None,
) -> list[dict]:
    """
    Chunk all parsed papers. Returns flat list of all text chunks.
    """
    all_chunks = []

    for parsed in tqdm(parsed_papers, desc="Chunking text"):
        paper_id = parsed["paper_id"]
        chunks = chunk_text_blocks(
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

    print(f"Created {len(all_chunks)} text chunks from {len(parsed_papers)} papers")
    return all_chunks


def load_chunks_from_dir(chunks_dir: str) -> list[dict]:
    """Load all chunk JSON files from a directory into a flat list."""
    chunks = []
    for path in Path(chunks_dir).glob("*_chunks.json"):
        with open(path) as f:
            chunks.extend(json.load(f))
    return chunks
