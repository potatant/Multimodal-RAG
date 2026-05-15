"""
Extract figure captions from PDFs and pair them with the nearest image bbox.

The core insight for image retrieval quality: CLIP image-text similarity is weak
for academic figures (architecture diagrams, charts, equations). Captions written
by the authors ("Figure 3: Architecture of the proposed transformer encoder...")
are far better retrieval keys.

Strategy:
  1. Walk every page; collect (a) image bboxes, (b) text blocks whose first line
     matches a caption pattern (Figure N:, Fig. N:, Table N:).
  2. For each caption block, link it to the nearest image bbox on the same page
     within a vertical/horizontal threshold (captions typically sit directly
     below or directly above the figure).
  3. Persist as text chunks of type='figure' so they live in the same text
     collection as regular chunks. Each carries image_path metadata so the
     pipeline can surface the actual image when the caption is retrieved.

Notes:
  - We intentionally include the rest of the caption block, not just the first
    line — captions often span 2-4 lines with the substantive description.
  - We DO NOT depend on PyMuPDF >= 1.23 layout APIs; this works with 1.24.x
    as pinned in requirements.txt.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import fitz  # PyMuPDF
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Recognises "Figure 1:", "Figure 1.", "Fig. 1:", "Figure 1 -", and minor variants.
# Captures the leading kind ("Figure" / "Fig" / "Table") and the index.
CAPTION_RE = re.compile(
    r"^\s*(?P<kind>Figure|Fig\.?|Table)\s*(?P<idx>\d+(?:\.\d+)?)\s*[:.\-—]\s+(?P<rest>.+)",
    re.IGNORECASE | re.DOTALL,
)

# Maximum vertical distance (in PDF points) between a figure and its caption.
# 100 pt is roughly an inch and a half — enough for whitespace between figure
# and caption but tight enough not to grab unrelated body paragraphs.
MAX_VERTICAL_DISTANCE = 100.0
MAX_HORIZONTAL_OVERLAP_TOLERANCE = 50.0


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def _horizontal_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """How much horizontal overlap (in pt) between two bboxes."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _is_below(text_bbox: tuple, img_bbox: tuple) -> bool:
    return text_bbox[1] >= img_bbox[3] - 5.0


def _is_above(text_bbox: tuple, img_bbox: tuple) -> bool:
    return text_bbox[3] <= img_bbox[1] + 5.0


def _vertical_gap(text_bbox: tuple, img_bbox: tuple) -> float:
    """Vertical separation between the caption and the figure (smaller = closer)."""
    if _is_below(text_bbox, img_bbox):
        return text_bbox[1] - img_bbox[3]
    if _is_above(text_bbox, img_bbox):
        return img_bbox[1] - text_bbox[3]
    # Overlapping — treat as zero gap (rare; probably caption-on-figure).
    return 0.0


def _extract_image_bboxes(page: fitz.Page) -> list[tuple[int, tuple]]:
    """Return [(xref, bbox)] for every image on the page."""
    out: list[tuple[int, tuple]] = []
    for img_ref in page.get_images(full=True):
        xref = img_ref[0]
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            continue
        for rect in rects:
            out.append((xref, (rect.x0, rect.y0, rect.x1, rect.y1)))
    return out


def _extract_caption_blocks(page: fitz.Page) -> list[dict]:
    """Find text blocks whose first line matches a caption pattern."""
    captions = []
    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue
        text = (block[4] or "").strip()
        if not text:
            continue
        m = CAPTION_RE.match(text)
        if not m:
            continue
        captions.append({
            "bbox": tuple(block[:4]),
            "kind": m.group("kind").lower().rstrip("."),  # "figure" / "fig" / "table"
            "index": m.group("idx"),
            "text": text,
        })
    return captions


def _link_caption_to_image(
    caption: dict,
    image_bboxes: list[tuple[int, tuple]],
) -> tuple[int, tuple] | None:
    """Pick the closest image to a caption, preferring 'caption-below' layout."""
    if not image_bboxes:
        return None

    cap_bbox = caption["bbox"]
    candidates = []
    for xref, img_bbox in image_bboxes:
        h_overlap = _horizontal_overlap(cap_bbox, img_bbox)
        v_gap = _vertical_gap(cap_bbox, img_bbox)
        # Reject pairs that are too far apart vertically or share no horizontal extent.
        if v_gap > MAX_VERTICAL_DISTANCE:
            continue
        if h_overlap < 1.0:
            # Allow small misalignment (multi-column papers can shift slightly).
            cap_w = cap_bbox[2] - cap_bbox[0]
            img_w = img_bbox[2] - img_bbox[0]
            cx, _ = _bbox_center(cap_bbox)
            ix, _ = _bbox_center(img_bbox)
            if abs(cx - ix) > (cap_w + img_w) / 2 + MAX_HORIZONTAL_OVERLAP_TOLERANCE:
                continue
        # Score: closer (lower v_gap) is better; below-layout slightly preferred
        # (captions are below figures most of the time in IEEE/ACM/Springer styles).
        below_bonus = 0.0 if _is_below(cap_bbox, img_bbox) else 5.0
        score = v_gap + below_bonus
        candidates.append((score, xref, img_bbox))

    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    _, xref, img_bbox = candidates[0]
    return xref, img_bbox


def extract_figure_captions(pdf_path: str, paper_id: str) -> list[dict]:
    """
    Returns a list of dicts, one per detected figure caption:

        {
            chunk_id: f"{paper_id}_figcap_p{page}_{idx}",
            paper_id, page, bbox, image_xref, kind,
            text: full caption,
            type: "figure",          # or "table_caption"
        }

    Note: image_xref is the raw PyMuPDF xref. To resolve to a saved PNG path, the
    caller should match this against image records produced by pdf_parser.

    Real-world PDFs sometimes produce multiple text blocks that all start with
    e.g. "Table 10:" on the same page (continuation captions, multi-block
    captions split by PyMuPDF, forward references). The naive
    {paper_id}_tabcap_p{page}_{idx} key collides in those cases, so we
    dedupe-by-suffix using a per-paper counter.
    """
    out: list[dict] = []
    seen_ids: dict[str, int] = {}

    def _unique_id(base: str) -> str:
        n = seen_ids.get(base, 0)
        seen_ids[base] = n + 1
        return base if n == 0 else f"{base}_{n}"

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.warning("Could not open %s for caption extraction: %s", pdf_path, e)
        return out

    for page_num, page in enumerate(doc):
        image_bboxes = _extract_image_bboxes(page)
        if not image_bboxes:
            # Tables can have captions without an image — handle separately below.
            for cap in _extract_caption_blocks(page):
                if cap["kind"] != "table":
                    continue
                base = f"{paper_id}_tabcap_p{page_num}_{cap['index']}"
                out.append({
                    "chunk_id": _unique_id(base),
                    "paper_id": paper_id,
                    "page": page_num,
                    "bbox": list(cap["bbox"]),
                    "image_xref": None,
                    "kind": "table",
                    "text": cap["text"],
                    "type": "table_caption",
                })
            continue

        for cap in _extract_caption_blocks(page):
            if cap["kind"] in ("figure", "fig"):
                link = _link_caption_to_image(cap, image_bboxes)
                if link is None:
                    # Caption text without a matchable image — keep as a "figure"
                    # chunk anyway: it's still informative for retrieval, just
                    # without an attached image.
                    image_xref = None
                else:
                    image_xref, _ = link
                base = f"{paper_id}_figcap_p{page_num}_{cap['index']}"
                out.append({
                    "chunk_id": _unique_id(base),
                    "paper_id": paper_id,
                    "page": page_num,
                    "bbox": list(cap["bbox"]),
                    "image_xref": image_xref,
                    "kind": "figure",
                    "text": cap["text"],
                    "type": "figure",
                })
            elif cap["kind"] == "table":
                base = f"{paper_id}_tabcap_p{page_num}_{cap['index']}"
                out.append({
                    "chunk_id": _unique_id(base),
                    "paper_id": paper_id,
                    "page": page_num,
                    "bbox": list(cap["bbox"]),
                    "image_xref": None,
                    "kind": "table",
                    "text": cap["text"],
                    "type": "table_caption",
                })

    doc.close()
    return out


def link_captions_to_image_paths(
    captions: list[dict],
    image_records: list[dict],
    pdf_path: str | None = None,
) -> list[dict]:
    """
    Resolve image_xref (caption-side) to image path on disk (saved by pdf_parser).

    pdf_parser.extract_images saves images keyed by `image_index` (the 0-based
    position in page.get_images), not by xref. We rebuild a (page, xref) → path
    map by re-walking the PDF cheaply.

    Returns the captions list with an added 'image_path' key when a match is found.
    """
    if not captions:
        return captions

    # Build (page, xref) → image_index map (same iteration order as pdf_parser).
    if pdf_path is None:
        return captions

    page_xref_to_idx: dict[tuple[int, int], int] = {}
    try:
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc):
            for img_idx, img_ref in enumerate(page.get_images(full=True)):
                page_xref_to_idx[(page_num, img_ref[0])] = img_idx
        doc.close()
    except Exception as e:
        logger.warning("Could not rebuild xref map for %s: %s", pdf_path, e)
        return captions

    # Build chunk_id → path map from image_records.
    chunkid_to_path = {r["chunk_id"]: r["path"] for r in image_records}

    for cap in captions:
        if cap.get("image_xref") is None:
            continue
        img_idx = page_xref_to_idx.get((cap["page"], cap["image_xref"]))
        if img_idx is None:
            continue
        chunk_id = f"{cap['paper_id']}_img_p{cap['page']}_{img_idx}"
        path = chunkid_to_path.get(chunk_id)
        if path:
            cap["image_path"] = path
            cap["linked_image_chunk_id"] = chunk_id

    return captions


def captions_to_text_chunks(captions: list[dict]) -> list[dict]:
    """
    Convert caption records into the chunk dict format the embedder/store expect.

    A figure caption becomes a text chunk of type='figure' with image_path
    metadata, so when retrieval surfaces it the multimodal pipeline can attach
    the actual figure to the VLM context.
    """
    chunks = []
    for cap in captions:
        token_estimate = max(1, int(len(cap["text"].split()) * 1.3))
        chunks.append({
            "chunk_id": cap["chunk_id"],
            "paper_id": cap["paper_id"],
            "page": cap["page"],
            "text": cap["text"],
            "token_count": token_estimate,
            "type": cap.get("type", "figure"),
            "image_path": cap.get("image_path"),  # may be None for orphan/table captions
            "linked_image_chunk_id": cap.get("linked_image_chunk_id"),
        })
    return chunks


def extract_all_figure_captions(
    papers: list[dict],
    image_records_by_paper: dict[str, list[dict]] | None = None,
    save_dir: str | None = None,
) -> list[dict]:
    """
    Extract figure captions from every paper, link to image paths, persist.

    Returns a flat list of caption text chunks ready for embedding + upsert.
    """
    all_chunks: list[dict] = []
    image_records_by_paper = image_records_by_paper or {}

    for paper in tqdm(papers, desc="Extracting figure captions"):
        paper_id = paper["id"]
        pdf_path = paper["pdf_path"]
        captions = extract_figure_captions(pdf_path, paper_id)
        if not captions:
            continue
        records = image_records_by_paper.get(paper_id, [])
        captions = link_captions_to_image_paths(captions, records, pdf_path=pdf_path)
        chunks = captions_to_text_chunks(captions)
        all_chunks.extend(chunks)

        if save_dir and chunks:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            out_path = Path(save_dir) / f"{paper_id}_figcaps.json"
            with open(out_path, "w") as f:
                json.dump(chunks, f, indent=2)

    linked = sum(1 for c in all_chunks if c.get("image_path"))
    logger.info(
        "Extracted %d caption chunks (%d linked to images) from %d papers",
        len(all_chunks), linked, len(papers),
    )
    return all_chunks
