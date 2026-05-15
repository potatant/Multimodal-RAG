"""
VLM-based answer generation with two backends:

  backend="openai"  → GPT-4o-mini via OpenAI API (requires credits)
  backend="ollama"  → Local LLM via Ollama (FREE, runs on CPU/GPU)

Improvements over the prior version:
  - Citation-aware system prompt — model emits inline [paper_id, p.N] tags.
  - Larger context window for Ollama (was 3 chunks × 400 chars → 5 × 1500).
    The 400-char limit was the dominant cause of weak answers.
  - Streaming generation via .stream() — UI gets tokens as they arrive instead
    of waiting for the full response.
  - Inline figure references: when figure-caption chunks come through with an
    image_path, the prompt explicitly tells the model that the attached image
    corresponds to that citation.
  - Lighter image preprocessing path with deterministic sizing.
  - Output also includes 'citations' (list of cited paper_id+page) parsed from
    the answer — useful for UI rendering and post-hoc grounding checks.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from pathlib import Path
from typing import Iterator

import httpx
from openai import OpenAI
from PIL import Image

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a research assistant specialising in deep learning. "
    "Answer the question using ONLY the provided context. "
    "Be precise and concise. "
    "After every factual claim, cite the source inline as [paper_id, p.N], "
    "matching one of the [TAG] markers shown in the context. "
    "If a figure is attached AND helpful, refer to it as 'see [paper_id, fig p.N]'. "
    "If the context does not contain enough information to answer, say so explicitly "
    "rather than guessing."
)


# Parses citation strings out of an emitted answer. Matches both
# [arxiv_id, p.N] and [arxiv_id, fig p.N] forms.
_CITE_RE = re.compile(
    r"\[(?P<paper>[A-Za-z0-9._-]+),\s*(?:fig\s+)?p\.?\s*(?P<page>\d+)\]"
)


class VLMGenerator:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        backend: str = "ollama",
        ollama_text_model: str = "llama3.2",
        ollama_vision_model: str = "llava:latest",
        max_tokens: int = 1024,
        temperature: float = 0.1,
        max_image_size_px: int = 768,
        timeout: float = 180.0,
        # Ollama-specific context limits — much higher than the prior defaults.
        ollama_max_chunks: int = 5,
        ollama_chunk_char_limit: int = 1500,
        openai_chunk_char_limit: int = 2000,
    ):
        self.backend = backend
        self.temperature = temperature
        self.max_image_size_px = max_image_size_px
        self.max_tokens = max_tokens

        self.ollama_max_chunks = ollama_max_chunks
        self.ollama_chunk_char_limit = ollama_chunk_char_limit
        self.openai_chunk_char_limit = openai_chunk_char_limit

        if backend == "openai":
            self.client = OpenAI(timeout=httpx.Timeout(60.0))
            self.text_model = model
            self.vision_model = model
        elif backend == "ollama":
            self.client = OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                timeout=httpx.Timeout(timeout),
            )
            self.text_model = ollama_text_model
            self.vision_model = ollama_vision_model
        else:
            raise ValueError(
                f"Unknown generation backend: {backend!r}. Use 'openai' or 'ollama'."
            )

    # ── Image helper ─────────────────────────────────────────────────────────

    def _encode_image(self, image_path: str) -> str | None:
        try:
            img = Image.open(image_path).convert("RGB")
            img.thumbnail(
                (self.max_image_size_px, self.max_image_size_px),
                Image.LANCZOS,
            )
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            logger.warning("Image encode failed (%s): %s", image_path, e)
            return None

    # ── Prompt assembly ──────────────────────────────────────────────────────

    def _build_context(self, chunks: list[dict]) -> tuple[str, list[str]]:
        """
        Build the context block. Returns (context_string, image_paths_to_attach).

        Figure-caption chunks carry an image_path; we surface that image to the
        VLM in the same prompt and label its tag as 'fig p.N' so the model can
        ground 'see [paper, fig p.N]' style citations.
        """
        if self.backend == "ollama":
            max_chunks = self.ollama_max_chunks
            char_limit = self.ollama_chunk_char_limit
        else:
            max_chunks = len(chunks)
            char_limit = self.openai_chunk_char_limit

        context_parts: list[str] = []
        attached_images: list[str] = []

        for chunk in chunks[:max_chunks]:
            paper = chunk.get("paper_id", "?")
            page = chunk.get("page", "?")
            ctype = chunk.get("type", "text")
            section = chunk.get("section", "")
            text = (chunk.get("text") or "")[:char_limit]

            tag_kind = "fig p" if ctype == "figure" else "p"
            section_part = f" {section}" if section and section != "Body" else ""
            tag = f"[{paper}, {tag_kind}.{page}{section_part}]"
            context_parts.append(f"{tag} {text}")

            # If this chunk is a figure caption with a linked image, include it.
            img_path = chunk.get("image_path")
            if img_path and Path(img_path).exists():
                attached_images.append(img_path)

        return "\n\n".join(context_parts), attached_images

    def _build_messages(
        self,
        query: str,
        context_text: str,
        image_paths: list[str],
    ) -> tuple[list[dict], int]:
        """Returns (messages, num_images_attached)."""
        b64_images: list[str] = []
        for path in image_paths:
            b64 = self._encode_image(path)
            if b64:
                b64_images.append(b64)

        if self.backend == "ollama":
            user_content: list[dict] = [
                {
                    "type": "text",
                    "text": (
                        f"{SYSTEM_PROMPT}\n\n"
                        f"Context:\n{context_text}\n\n"
                        f"Question: {query}\n\n"
                        f"Answer:"
                    ),
                }
            ]
            for b64 in b64_images:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
            return [{"role": "user", "content": user_content}], len(b64_images)

        # OpenAI: proper system/user split.
        user_content = [{
            "type": "text",
            "text": f"Context:\n{context_text}\n\nQuestion: {query}",
        }]
        for b64 in b64_images:
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{b64}",
                    "detail": "high",
                },
            })
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ], len(b64_images)

    # ── Public API ───────────────────────────────────────────────────────────

    def generate(
        self,
        query: str,
        text_chunks: list[dict],
        image_paths: list[str] | None = None,
        max_images: int = 3,
    ) -> dict:
        """
        Non-streaming generation. Returns:
            {
                'answer': str,
                'used_images': int,
                'citations': [ {paper_id, page}, ... ],
                'model': str,
            }
        """
        context_text, caption_images = self._build_context(text_chunks)

        # Combine caption-linked images with explicit image_paths argument.
        all_images: list[str] = []
        for p in caption_images:
            if p not in all_images:
                all_images.append(p)
        for p in image_paths or []:
            if p and Path(p).exists() and p not in all_images:
                all_images.append(p)
        all_images = all_images[:max_images]

        use_vision = bool(all_images)
        model = self.vision_model if use_vision else self.text_model
        messages, n_imgs = self._build_messages(query, context_text, all_images)

        logger.info(
            "Generating with %s (%s) — %d ctx-chunks · %d images",
            model, self.backend,
            len(text_chunks[: self.ollama_max_chunks if self.backend == "ollama" else len(text_chunks)]),
            n_imgs,
        )

        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        answer = response.choices[0].message.content or ""

        return {
            "answer": answer,
            "used_images": n_imgs,
            "citations": parse_citations(answer),
            "model": model,
        }

    def stream(
        self,
        query: str,
        text_chunks: list[dict],
        image_paths: list[str] | None = None,
        max_images: int = 3,
    ) -> Iterator[dict]:
        """
        Token-streaming generation. Yields dicts of the form:
            {'type': 'token', 'delta': '...'}
            {'type': 'final', 'answer': str, 'used_images': int,
             'citations': [...], 'model': str}

        The UI can render incremental tokens by accumulating 'delta' fields
        and use the 'final' event for citations / metadata.
        """
        context_text, caption_images = self._build_context(text_chunks)
        all_images: list[str] = []
        for p in caption_images:
            if p not in all_images:
                all_images.append(p)
        for p in image_paths or []:
            if p and Path(p).exists() and p not in all_images:
                all_images.append(p)
        all_images = all_images[:max_images]

        use_vision = bool(all_images)
        model = self.vision_model if use_vision else self.text_model
        messages, n_imgs = self._build_messages(query, context_text, all_images)

        stream = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
        )
        accumulated: list[str] = []
        for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                accumulated.append(piece)
                yield {"type": "token", "delta": piece}

        answer = "".join(accumulated)
        yield {
            "type": "final",
            "answer": answer,
            "used_images": n_imgs,
            "citations": parse_citations(answer),
            "model": model,
        }


def parse_citations(answer: str) -> list[dict]:
    """Pull [paper_id, p.N] / [paper_id, fig p.N] markers out of an answer."""
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for m in _CITE_RE.finditer(answer or ""):
        key = (m.group("paper"), m.group("page"))
        if key in seen:
            continue
        seen.add(key)
        out.append({"paper_id": key[0], "page": int(key[1])})
    return out
