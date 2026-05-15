"""
Extract tables from PDFs using pdfplumber and convert them to Markdown.
Table chunks are stored in the same text collection as regular text chunks.
"""

import json
from pathlib import Path

import pdfplumber
from tqdm import tqdm


def table_to_markdown(table: list[list]) -> str:
    """Convert a pdfplumber table (list of rows) to a Markdown table string."""
    if not table or not table[0]:
        return ""

    # Replace None cells with empty string
    rows = [[str(cell) if cell is not None else "" for cell in row] for row in table]

    # Ensure all rows have the same column count
    max_cols = max(len(row) for row in rows)
    rows = [row + [""] * (max_cols - len(row)) for row in rows]

    header = "| " + " | ".join(rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * max_cols) + " |"
    body_rows = ["| " + " | ".join(row) + " |" for row in rows[1:]]

    return "\n".join([header, separator] + body_rows)


def extract_tables(pdf_path: str, paper_id: str) -> list[dict]:
    """
    Extract all tables from a PDF and return them as text chunks (Markdown format).

    Returns list of dicts compatible with the chunker output format:
        {chunk_id, paper_id, page, text (markdown), token_count, type='table'}
    """
    tables = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    page_tables = page.extract_tables(
                        table_settings={
                            "snap_tolerance": 3,
                            "join_tolerance": 3,
                            "edge_min_length": 10,
                        }
                    )
                except Exception:
                    continue

                for tbl_idx, table in enumerate(page_tables):
                    if not table:
                        continue
                    markdown = table_to_markdown(table)
                    if len(markdown.strip()) < 20:
                        continue

                    # Rough token estimate (words * 1.3)
                    token_estimate = int(len(markdown.split()) * 1.3)

                    tables.append({
                        "chunk_id": f"{paper_id}_table_p{page_num}_t{tbl_idx}",
                        "paper_id": paper_id,
                        "page": page_num,
                        "text": f"[TABLE from page {page_num + 1}]\n{markdown}",
                        "token_count": token_estimate,
                        "type": "table",
                    })
    except Exception as e:
        print(f"  Table extraction failed for {pdf_path}: {e}")

    return tables


def extract_all_tables(
    papers: list[dict],
    save_dir: str | None = None,
) -> list[dict]:
    """
    Extract tables from all papers. Returns flat list of table chunks.
    """
    all_tables = []
    for paper in tqdm(papers, desc="Extracting tables"):
        paper_tables = extract_tables(paper["pdf_path"], paper["id"])
        all_tables.extend(paper_tables)

        if save_dir and paper_tables:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            out_path = Path(save_dir) / f"{paper['id']}_tables.json"
            with open(out_path, "w") as f:
                json.dump(paper_tables, f, indent=2)

    print(f"Extracted {len(all_tables)} table chunks from {len(papers)} papers")
    return all_tables
