"""
Structured, level-aware logging for the project.

Usage:
    from src.utils.logging import get_logger
    log = get_logger(__name__)
    log.info("indexed %d chunks", n)

Honors the LOG_LEVEL environment variable (DEBUG / INFO / WARNING / ERROR).
"""

from __future__ import annotations

import logging
import os
import sys


_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s  %(levelname)-7s  %(name)s  %(message)s"


def configure_logging(level: str | int | None = None) -> None:
    """Idempotent root-logger setup. Safe to call from any module."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    if level is None:
        level = os.environ.get("LOG_LEVEL", "INFO").upper()
    if isinstance(level, str):
        level = getattr(logging, level, logging.INFO)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt="%H:%M:%S"))

    root = logging.getLogger()
    # Wipe any handlers Jupyter / other libs added so we don't double-print.
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # Tame third-party noise.
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "chromadb",
                  "sentence_transformers", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger; configures root on first call."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
