"""
ChromaDB wrapper managing two separate collections:
  - text_chunks:  1536-dim (OpenAI text-embedding-3-small)
  - image_chunks: 512-dim  (CLIP ViT-B/32)

Collections use cosine distance. Images are stored by file path (document field),
not as binary blobs, keeping the index lightweight.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings
from tqdm import tqdm


class VectorStore:
    def __init__(self, persist_dir: str):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        self.text_col = self.client.get_or_create_collection(
            name="text_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        self.image_col = self.client.get_or_create_collection(
            name="image_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    # ── Text collection ──────────────────────────────────────────────────────

    def upsert_text_chunks(self, chunks: list[dict], batch_size: int = 256) -> None:
        """
        Upsert text (and table / figure caption) chunks into the text collection.
        Each chunk must have: chunk_id, text, embedding, paper_id, page, type.
        Optional fields persisted to metadata when present:
          - image_path (str)             — figure caption → linked figure
          - linked_image_chunk_id (str)  — figure caption → image embedding id
          - section (str)                — section header context for the chunk
        """
        valid = [c for c in chunks if "embedding" in c and c["embedding"]]
        for i in tqdm(range(0, len(valid), batch_size), desc="Upserting text chunks"):
            batch = valid[i : i + batch_size]
            metadatas = []
            for c in batch:
                meta = {
                    "paper_id": c["paper_id"],
                    "page": int(c["page"]),
                    "type": c.get("type", "text"),
                    "token_count": int(c.get("token_count", 0)),
                }
                # ChromaDB metadata values must be primitives — drop None / non-scalars.
                if c.get("image_path"):
                    meta["image_path"] = str(c["image_path"])
                if c.get("linked_image_chunk_id"):
                    meta["linked_image_chunk_id"] = str(c["linked_image_chunk_id"])
                if c.get("section"):
                    meta["section"] = str(c["section"])
                metadatas.append(meta)

            self.text_col.upsert(
                ids=[c["chunk_id"] for c in batch],
                embeddings=[c["embedding"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=metadatas,
            )
        print(f"Text collection size: {self.text_col.count()} chunks")

    def query_text(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Query text collection. Returns list of result dicts:
            {chunk_id, text, paper_id, page, type, distance}
        """
        kwargs = dict(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.text_col.count()),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        results = self.text_col.query(**kwargs)
        return _unpack_results(results)

    # ── Image collection ─────────────────────────────────────────────────────

    def upsert_image_chunks(self, image_records: list[dict], batch_size: int = 256) -> None:
        """
        Upsert image records. Each must have: chunk_id, path, embedding (512-dim),
        paper_id, page.
        The image path is stored as the document field for retrieval at query time.
        """
        valid = [r for r in image_records if "embedding" in r and r["embedding"]]
        for i in tqdm(range(0, len(valid), batch_size), desc="Upserting image chunks"):
            batch = valid[i : i + batch_size]
            self.image_col.upsert(
                ids=[r["chunk_id"] for r in batch],
                embeddings=[r["embedding"] for r in batch],
                documents=[r["path"] for r in batch],  # path stored as document
                metadatas=[
                    {
                        "paper_id": r["paper_id"],
                        "page": int(r["page"]),
                        "width": int(r.get("width", 0)),
                        "height": int(r.get("height", 0)),
                    }
                    for r in batch
                ],
            )
        print(f"Image collection size: {self.image_col.count()} images")

    def query_images(
        self,
        clip_text_embedding: list[float],
        top_k: int = 4,
        distance_threshold: float = 0.6,
    ) -> list[dict]:
        """
        Query image collection using a CLIP text embedding.
        Returns list of result dicts: {chunk_id, image_path, paper_id, page, distance}
        Filters results by distance_threshold (cosine distance, lower = more similar).
        """
        if self.image_col.count() == 0:
            return []

        results = self.image_col.query(
            query_embeddings=[clip_text_embedding],
            n_results=min(top_k, self.image_col.count()),
            include=["documents", "metadatas", "distances"],
        )
        unpacked = _unpack_results(results)
        # Rename 'text' (document field) to 'image_path'
        for r in unpacked:
            r["image_path"] = r.pop("text", "")
        # Filter by relevance threshold
        return [r for r in unpacked if r["distance"] <= distance_threshold]

    def get_text_chunks_by_id(self, chunk_ids: list[str]) -> list[dict]:
        """Bulk fetch text chunks by id — used by hybrid retrieval to hydrate BM25 hits."""
        if not chunk_ids:
            return []
        result = self.text_col.get(
            ids=chunk_ids,
            include=["documents", "metadatas"],
        )
        out = []
        for cid, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            out.append({
                "chunk_id": cid,
                "text": doc,
                **(meta or {}),
                "distance": None,
            })
        return out

    def all_text_chunks(self, batch_size: int = 1000) -> list[dict]:
        """Stream every text chunk out of the collection — used to build the BM25 index."""
        total = self.text_col.count()
        out = []
        offset = 0
        while offset < total:
            batch = self.text_col.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            for cid, doc, meta in zip(batch["ids"], batch["documents"], batch["metadatas"]):
                out.append({
                    "chunk_id": cid,
                    "text": doc,
                    **(meta or {}),
                })
            offset += batch_size
        return out

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "text_chunks": self.text_col.count(),
            "image_chunks": self.image_col.count(),
        }


def _unpack_results(chroma_results: dict) -> list[dict]:
    """Convert ChromaDB query result format to a flat list of dicts."""
    ids = chroma_results["ids"][0]
    docs = chroma_results["documents"][0]
    metas = chroma_results["metadatas"][0]
    dists = chroma_results["distances"][0]

    results = []
    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        results.append({
            "chunk_id": chunk_id,
            "text": doc,
            **meta,
            "distance": dist,
        })
    return results
