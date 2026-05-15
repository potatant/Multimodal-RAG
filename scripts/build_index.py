"""
CLI entry point for building the Multimodal RAG index.

Usage:
    python scripts/build_index.py --config configs/config.yaml --phase 1
    python scripts/build_index.py --config configs/config.yaml --phase 2
    python scripts/build_index.py --config configs/config.yaml --phase 2 --force-reindex

Phase 1: download → parse text → section-aware chunk → embed → upsert text +
         build BM25 index over the same corpus
Phase 2: phase 1 + tables + figure captions (with image links) + CLIP image
         embeddings — also rebuilds BM25 to include the new text-side chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.arxiv_downloader import download_papers
from src.ingestion.pdf_parser import parse_all_papers, list_extracted_images, extract_images
from src.ingestion.table_extractor import extract_all_tables
from src.ingestion.section_chunker import chunk_all_papers_section_aware
from src.ingestion.figure_extractor import extract_all_figure_captions
from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder
from src.storage.vector_store import VectorStore
from src.retrieval.bm25 import BM25Index
from src.logging_setup import configure_logging
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _make_text_embedder(config: dict) -> TextEmbedder:
    emb = config["embeddings"]
    return TextEmbedder(
        model=emb.get("text_model", "text-embedding-3-small"),
        backend=emb.get("backend", "local"),
        local_model=emb.get("local_model", "BAAI/bge-base-en-v1.5"),
    )


def _rebuild_bm25(store: VectorStore, bm25_path: str) -> None:
    """Build BM25 index from every chunk currently in the text collection."""
    chunks = store.all_text_chunks()
    if not chunks:
        logger.warning("Skipping BM25 build — text collection is empty.")
        return
    idx = BM25Index.from_chunks(chunks)
    idx.save(bm25_path)


def build_phase1(config: dict, force: bool = False) -> None:
    paths = config["paths"]
    chunking = config["chunking"]
    store = VectorStore(persist_dir=paths["chroma_db"])

    if not force and store.stats()["text_chunks"] > 0:
        logger.info(
            "Text collection already has %d chunks. Use --force-reindex to rebuild.",
            store.stats()["text_chunks"],
        )
    else:
        # 1. Download papers
        metadata_cache = str(Path(paths["raw_data"]) / "metadata.json")
        papers = download_papers(
            query=config["arxiv"]["query"],
            max_results=config["arxiv"]["max_results"],
            output_dir=paths["raw_data"],
            categories=config["arxiv"]["categories"],
            metadata_cache=metadata_cache,
        )
        logger.info("[Phase 1] Downloaded %d papers", len(papers))

        # 2. Parse text + extract images
        parsed = parse_all_papers(papers, images_dir=paths["processed_images"])
        logger.info("[Phase 1] Parsed %d PDFs", len(parsed))

        # 3. Section-aware chunking
        chunks = chunk_all_papers_section_aware(
            parsed,
            chunk_size=chunking["chunk_size"],
            overlap=chunking["overlap"],
            min_chunk_size=chunking["min_chunk_size"],
            save_dir=paths["processed_text"],
        )
        logger.info("[Phase 1] Created %d section-aware chunks", len(chunks))

        # 4. Embed
        embedder = _make_text_embedder(config)
        chunks = embedder.embed_chunks(chunks, batch_size=config["embeddings"]["batch_size"])
        logger.info("[Phase 1] Embedded %d chunks", len(chunks))

        # 5. Upsert
        store.upsert_text_chunks(chunks)
        logger.info("[Phase 1] Done. Index stats: %s", store.stats())

    # 6. (Re)build BM25 — quick, cheap, always re-do so it stays in sync.
    if paths.get("bm25_index"):
        logger.info("[Phase 1] Building BM25 index → %s", paths["bm25_index"])
        _rebuild_bm25(store, paths["bm25_index"])


def build_phase2(config: dict, force: bool = False) -> None:
    build_phase1(config, force=force)

    paths = config["paths"]
    store = VectorStore(persist_dir=paths["chroma_db"])

    metadata_cache = str(Path(paths["raw_data"]) / "metadata.json")
    with open(metadata_cache) as f:
        papers = json.load(f)

    text_embedder = _make_text_embedder(config)
    batch_size = config["embeddings"]["batch_size"]

    # 2a. Tables
    logger.info("[Phase 2] Extracting tables…")
    table_chunks = extract_all_tables(papers, save_dir=paths["processed_tables"])
    if table_chunks:
        table_chunks = text_embedder.embed_chunks(table_chunks, batch_size=batch_size)
        store.upsert_text_chunks(table_chunks)
        logger.info("[Phase 2] Upserted %d table chunks", len(table_chunks))

    # 2b. Collect image records (no PDF re-opening)
    logger.info("[Phase 2] Collecting extracted images…")
    max_imgs = config["embeddings"].get("max_images_per_paper", 10)
    images_dir = Path(paths["processed_images"])
    image_records_by_paper: dict[str, list[dict]] = {}
    all_image_records: list[dict] = []
    already_indexed = set(store.image_col.get(include=[])["ids"])

    for paper in tqdm(papers, desc="Collecting images"):
        paper_id = paper["id"]
        records = list_extracted_images(str(images_dir), paper_id)
        if not records:
            records = extract_images(paper["pdf_path"], str(images_dir), paper_id)
        image_records_by_paper[paper_id] = records
        new_records = [r for r in records if r["chunk_id"] not in already_indexed]
        all_image_records.extend(new_records[:max_imgs])

    logger.info(
        "[Phase 2] %d new images to embed (cap=%d/paper, %d already indexed)",
        len(all_image_records), max_imgs, len(already_indexed),
    )

    # 2c. Figure captions — extract, link to image paths, embed, upsert as
    #     type='figure' chunks in the text collection.
    logger.info("[Phase 2] Extracting figure captions…")
    figure_chunks = extract_all_figure_captions(
        papers,
        image_records_by_paper=image_records_by_paper,
        save_dir=str(Path(paths["processed_text"]).parent / "figure_captions"),
    )
    if figure_chunks:
        figure_chunks = text_embedder.embed_chunks(figure_chunks, batch_size=batch_size)
        store.upsert_text_chunks(figure_chunks)
        logger.info("[Phase 2] Upserted %d figure-caption chunks", len(figure_chunks))

    # 2d. CLIP image embeddings (visual fallback).
    if all_image_records:
        image_embedder = ImageEmbedder(
            model_name=config["embeddings"]["clip_model"],
            pretrained=config["embeddings"]["clip_pretrained"],
        )
        all_image_records = image_embedder.encode_images_batch(
            all_image_records, batch_size=32,
        )
        embedded_images = [r for r in all_image_records if "embedding" in r]
        store.upsert_image_chunks(embedded_images)
        logger.info("[Phase 2] Embedded + upserted %d images", len(embedded_images))
    else:
        logger.info("[Phase 2] No new images to embed.")

    # 2e. Rebuild BM25 to include tables + figure captions.
    if paths.get("bm25_index"):
        logger.info("[Phase 2] Rebuilding BM25 index → %s", paths["bm25_index"])
        _rebuild_bm25(store, paths["bm25_index"])

    logger.info("[Phase 2] Done. Index stats: %s", store.stats())


def main():
    parser = argparse.ArgumentParser(description="Build Multimodal RAG index")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=1)
    parser.add_argument("--force-reindex", action="store_true",
                        help="Delete existing index and rebuild from scratch")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    configure_logging(level=args.log_level)
    config = load_config(args.config)

    if args.force_reindex:
        import shutil
        chroma_dir = config["paths"]["chroma_db"]
        if Path(chroma_dir).exists():
            shutil.rmtree(chroma_dir)
            logger.info("Deleted existing index at %s", chroma_dir)

    if args.phase == 1:
        build_phase1(config, force=args.force_reindex)
    elif args.phase == 2:
        build_phase2(config, force=args.force_reindex)


if __name__ == "__main__":
    main()
