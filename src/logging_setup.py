"""
Single entry point for configuring logging across CLI scripts and the app.

Production-ready niceties:
  - Honour LOG_LEVEL env var (default INFO).
  - Tame the noisiest third-party loggers (urllib3, httpx, sentence-transformers).
  - Optional file handler for long-running indexing runs.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path


def configure_logging(
    level: str | None = None,
    log_file: str | None = None,
) -> None:
    """Idempotent — safe to call multiple times."""
    level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )

    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
