"""
Pydantic schema for configs/config.yaml.

Centralising config validation gives us early failure on typos / missing keys
instead of cryptic KeyErrors deep inside a pipeline. Every consumer can call
`load_config(path)` and get a fully-typed AppConfig back.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class PathsConfig(BaseModel):
    raw_data: str
    processed_text: str
    processed_tables: str
    processed_images: str
    qa_pairs: str
    chroma_db: str
    bm25_index: str | None = None


class ArxivConfig(BaseModel):
    query: str
    max_results: int = Field(gt=0)
    categories: list[str] = []


class ChunkingConfig(BaseModel):
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)
    min_chunk_size: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_overlap(self) -> "ChunkingConfig":
        if self.overlap >= self.chunk_size:
            raise ValueError("chunking.overlap must be < chunk_size")
        return self


class EmbeddingsConfig(BaseModel):
    backend: str = "local"
    text_model: str = "text-embedding-3-small"
    local_model: str = "BAAI/bge-base-en-v1.5"
    text_dim: int = 768
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    clip_dim: int = 512
    batch_size: int = 64
    max_images_per_paper: int = 10


class ChromaConfig(BaseModel):
    text_collection: str = "text_chunks"
    image_collection: str = "image_chunks"
    distance_metric: str = "cosine"


class RetrievalConfig(BaseModel):
    text_top_k: int = 10
    image_top_k: int = 4
    image_distance_threshold: float = 0.95
    bm25_top_k: int = 10
    final_top_k: int = 5


class RerankerConfig(BaseModel):
    model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = 5


class GenerationConfig(BaseModel):
    backend: str = "ollama"
    model: str = "gpt-4o-mini"
    ollama_text_model: str = "llama3.2:1b"
    ollama_vision_model: str = "llava:latest"
    max_tokens: int = 1024
    temperature: float = 0.1
    max_images_in_context: int = 3
    max_image_size_px: int = 768


class EvaluationConfig(BaseModel):
    qa_pairs_per_paper: int = 5
    ragas_metrics: list[str] = []


class AppConfig(BaseModel):
    paths: PathsConfig
    arxiv: ArxivConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingsConfig
    chroma: ChromaConfig = ChromaConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    generation: GenerationConfig = GenerationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()


def load_config(path: str = "configs/config.yaml") -> AppConfig:
    """Read YAML and validate against AppConfig."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return AppConfig.model_validate(raw)


def load_config_dict(path: str = "configs/config.yaml") -> dict:
    """Validate then return a plain dict — for code paths that prefer dicts."""
    cfg = load_config(path)
    return cfg.model_dump()
