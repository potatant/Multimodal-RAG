"""
Parse PDFs using PyMuPDF (fitz).
Extracts: text blocks (with page/bbox metadata) and embedded raster images.
"""

import io
import os
import json
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
from tqdm import tqdm


def extract_text_blocks(pdf_path: str) -> list[dict]:
    """
    Extract all text blocks from a PDF.

    Returns list of dicts:
        {page: int, text: str, bbox: [x0,y0,x1,y1], block_no: int}
    """
    doc = fitz.open(pdf_path)
    blocks = []
    for page_num, page in enumerate(doc):
        for block in page.get_text("blocks"):
            # block = (x0, y0, x1, y1, text, block_no, block_type)
            if block[6] != 0:  # skip image placeholder blocks
                continue
            text = block[4].strip()
            if not text:
                continue
            blocks.append({
                "page": page_num,
                "text": text,
                "bbox": list(block[:4]),
                "block_no": block[5],
            })
    doc.close()
    return blocks


def extract_images(
    pdf_path: str,
    output_dir: str,
    paper_id: str,
    min_dimension: int = 100,
    min_aspect: float = 0.1,
    max_aspect: float = 10.0,
) -> list[dict]:
    """
    Extract embedded raster images from a PDF and save them as PNG files.

    Filters out:
    - Images smaller than min_dimension in either dimension
    - Images with extreme aspect ratios (logos, thin lines, borders)

    Returns list of dicts:
        {chunk_id, paper_id, page, image_index, path, width, height}
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    saved = []
    seen_xrefs = set()  # deduplicate images shared across pages

    for page_num, page in enumerate(doc):
        for img_idx, img_ref in enumerate(page.get_images(full=True)):
            xref = img_ref[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                img_data = doc.extract_image(xref)
            except Exception:
                continue

            w, h = img_data["width"], img_data["height"]
            if w < min_dimension or h < min_dimension:
                continue
            aspect = w / h
            if not (min_aspect < aspect < max_aspect):
                continue

            try:
                img = Image.open(io.BytesIO(img_data["image"])).convert("RGB")
            except Exception:
                continue

            fname = f"{paper_id}_page{page_num}_img{img_idx}.png"
            fpath = str(Path(output_dir) / fname)
            img.save(fpath, format="PNG")

            saved.append({
                "chunk_id": f"{paper_id}_img_p{page_num}_{img_idx}",
                "paper_id": paper_id,
                "page": page_num,
                "image_index": img_idx,
                "path": fpath,
                "width": w,
                "height": h,
            })

    doc.close()
    return saved


def parse_pdf(
    pdf_path: str,
    paper_id: str,
    images_dir: str,
) -> dict:
    """
    Full parse of a single PDF: returns text blocks and image records.
    """
    text_blocks = extract_text_blocks(pdf_path)
    image_records = extract_images(pdf_path, images_dir, paper_id)
    return {
        "paper_id": paper_id,
        "pdf_path": pdf_path,
        "text_blocks": text_blocks,
        "image_records": image_records,
        "num_text_blocks": len(text_blocks),
        "num_images": len(image_records),
    }


def list_extracted_images(images_dir: str, paper_id: str) -> list[dict]:
    """
    Reconstruct image records from already-saved PNG files (no PDF re-opening).

    Filename convention: {paper_id}_page{page}_img{img_idx}.png
    Use this in Phase 2 instead of extract_images() to avoid redundant PDF parsing.
    """
    images_path = Path(images_dir)
    records = []
    for fpath in sorted(images_path.glob(f"{paper_id}_page*_img*.png")):
        stem = fpath.stem  # e.g. "2301.12345v1_page3_img0"
        try:
            after_page = stem.split("_page", 1)[1]          # "3_img0"
            page_str, img_str = after_page.split("_img", 1)  # "3", "0"
            page = int(page_str)
            img_idx = int(img_str)
        except (IndexError, ValueError):
            continue
        records.append({
            "chunk_id": f"{paper_id}_img_p{page}_{img_idx}",
            "paper_id": paper_id,
            "page": page,
            "image_index": img_idx,
            "path": str(fpath),
        })
    return records


def parse_all_papers(
    papers: list[dict],
    images_dir: str,
    save_dir: str | None = None,
) -> list[dict]:
    """
    Parse a list of paper metadata dicts (from arxiv_downloader).
    Optionally saves parsed results as JSON to save_dir.
    """
    results = []
    for paper in tqdm(papers, desc="Parsing PDFs"):
        parsed = parse_pdf(paper["pdf_path"], paper["id"], images_dir)
        parsed["title"] = paper["title"]
        parsed["abstract"] = paper["abstract"]
        results.append(parsed)

        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            out_path = Path(save_dir) / f"{paper['id']}_parsed.json"
            # Save without image bytes (paths only)
            serializable = {k: v for k, v in parsed.items() if k != "image_records"}
            serializable["image_records"] = parsed["image_records"]
            with open(out_path, "w") as f:
                json.dump(serializable, f, indent=2)

    return results
