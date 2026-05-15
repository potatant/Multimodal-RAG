"""
Gradio demo for the Multimodal RAG system.

Aesthetic + UX overhaul:
  - Custom CSS: gradient hero, card panels, chip-style status bar, monospace
    latency tags, hover effects, section dividers.
  - Gallery: object-fit:contain forced via CSS, taller cells, 2-column layout
    for academic figures (which are usually wide). Figures no longer crop.
  - Status indicator: live "thinking…" dots while generation runs.
  - Source cards: provenance chip (dense / bm25 / both), section label,
    rerank score, clickable PDF deep link, inline figure thumbnail.
  - Sticky question box; answer area uses a softer typeface.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import gradio as gr
import yaml
from dotenv import load_dotenv
from PIL import Image

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.baseline_pipeline import BaselinePipeline
from src.pipeline.multimodal_pipeline import MultimodalPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("gradio_app")


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── Pipeline setup with shared resources ─────────────────────────────────────
print("Loading pipelines...")
config = load_config()

from src.embeddings.text_embedder import TextEmbedder
from src.reranking.cross_encoder import CrossEncoderReranker

_emb_cfg = config["embeddings"]
shared_text_embedder = TextEmbedder(
    model=_emb_cfg.get("text_model", "text-embedding-3-small"),
    backend=_emb_cfg.get("backend", "local"),
    local_model=_emb_cfg.get("local_model", "BAAI/bge-base-en-v1.5"),
)

_rrk_cfg = config.get("reranker", {})
shared_reranker = None
_rerank_model = _rrk_cfg.get("model")
if _rerank_model:
    try:
        shared_reranker = CrossEncoderReranker(model_name=_rerank_model)
    except Exception as e:
        logger.warning("Could not init reranker %s: %s", _rerank_model, e)

baseline = BaselinePipeline.from_config(
    config, text_embedder=shared_text_embedder, reranker=shared_reranker,
)
try:
    multimodal = MultimodalPipeline.from_config(
        config, text_embedder=shared_text_embedder, reranker=shared_reranker,
    )
    MULTIMODAL_AVAILABLE = True
except Exception as e:
    logger.warning("Multimodal pipeline unavailable: %s", e)
    MULTIMODAL_AVAILABLE = False

print("Pipelines ready.")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _check_ollama() -> tuple[bool, str]:
    import requests as _req
    try:
        _req.get("http://localhost:11434/", timeout=3)
        return True, ""
    except Exception:
        return False, (
            "**Ollama is not running.** Open a terminal and run `ollama serve`, "
            "then ask your question again."
        )


def _format_timing(timing: dict) -> str:
    if not timing:
        return ""
    chips = []
    for k in ("embed", "dense", "bm25", "fuse", "hydrate", "rerank", "clip", "generate"):
        v = timing.get(k)
        if v is None or v == 0:
            continue
        chips.append(f'<span class="lat-chip"><b>{k}</b> {v:.0f}ms</span>')
    total = timing.get("total")
    if total is not None:
        chips.append(f'<span class="lat-chip lat-total"><b>total</b> {total:.0f}ms</span>')
    return '<div class="lat-row">' + "".join(chips) + "</div>"


def _pdf_uri(paper_id: str, page: int | str, raw_dir: str) -> str | None:
    pdf_path = Path(raw_dir) / f"{paper_id}.pdf"
    if not pdf_path.exists():
        return None
    try:
        page_idx = int(page) + 1
    except (TypeError, ValueError):
        page_idx = 1
    return pdf_path.resolve().as_uri() + f"#page={page_idx}"


def _retrieval_chip(src: str) -> str:
    if not src:
        return ""
    color = {
        "dense+bm25": "linear-gradient(135deg,#6366f1,#8b5cf6)",
        "dense": "#6366f1",
        "bm25": "#10b981",
    }.get(src, "#64748b")
    return f'<span class="prov-chip" style="background:{color}">{src}</span>'


def _source_card(i: int, s: dict, raw_dir: str) -> str:
    paper = s.get("paper_id", "?")
    page = s.get("page", "?")
    ctype = s.get("type", "text")
    section = s.get("section") or ""
    snippet = (s.get("snippet") or "")[:320].replace("\n", " ").strip()

    pdf_uri = _pdf_uri(paper, page, raw_dir)
    title_html = (
        f'<a href="{pdf_uri}" target="_blank" class="src-link">'
        f'{paper} · p.{int(page)+1 if isinstance(page, int) else page}</a>'
        if pdf_uri else f"{paper} · p.{page}"
    )

    chips = []
    chips.append(f'<span class="type-chip type-{ctype}">{ctype}</span>')
    if section and section != "Body":
        chips.append(f'<span class="sec-chip">{section}</span>')
    if s.get("retrieval_source"):
        chips.append(_retrieval_chip(s["retrieval_source"]))
    rerank = s.get("rerank_score")
    if rerank is not None:
        chips.append(f'<span class="score-chip">rerank {rerank:.2f}</span>')

    img_html = ""
    img_path = s.get("image_path")
    if ctype == "figure" and img_path and Path(img_path).exists():
        uri = Path(img_path).resolve().as_uri()
        img_html = f'<img src="{uri}" class="src-thumb" />'

    return (
        f'<div class="src-card">'
        f'  <div class="src-head"><span class="src-num">{i}</span>{title_html}</div>'
        f'  <div class="src-chips">{"".join(chips)}</div>'
        f'  <div class="src-body">{snippet}…</div>'
        f'  {img_html}'
        f'</div>'
    )


def _format_text_sources(sources: list[dict], raw_dir: str) -> str:
    if not sources:
        return '<div class="src-empty">No sources retrieved.</div>'
    cards = [_source_card(i, s, raw_dir) for i, s in enumerate(sources, 1)]
    return '<div class="src-grid">' + "".join(cards) + "</div>"


def _format_citations(citations: list[dict], raw_dir: str) -> str:
    if not citations:
        return ""
    chips = []
    for c in citations:
        uri = _pdf_uri(c["paper_id"], c["page"], raw_dir)
        label = f'{c["paper_id"]} · p.{c["page"]+1}'
        if uri:
            chips.append(f'<a href="{uri}" target="_blank" class="cite-chip">{label}</a>')
        else:
            chips.append(f'<span class="cite-chip">{label}</span>')
    return '<div class="cite-row"><span class="cite-label">Cited:</span>' + "".join(chips) + "</div>"


def _load_image_records(image_records: list[dict]) -> list[tuple]:
    images = []
    for s in image_records:
        path = s.get("image_path", "")
        if not path or not Path(path).exists():
            continue
        try:
            img = Image.open(path).convert("RGB")
            tag = s.get("source", "")
            paper = s.get("paper_id", "?")
            page = s.get("page", "?")
            dist = s.get("distance")
            extra = f" · dist={dist:.2f}" if isinstance(dist, (int, float)) else ""
            caption = f"{paper} · p.{page}{extra} · [{tag}]"
            images.append((img, caption))
        except Exception as e:
            logger.warning("Could not load image %s: %s", path, e)
    return images


# ── Streaming handler ────────────────────────────────────────────────────────

def answer_question_streaming(query: str, pipeline_mode: str):
    if not query.strip():
        yield "Please enter a question.", [], "", "", ""
        return

    gen_backend = config.get("generation", {}).get("backend", "ollama")
    if gen_backend == "ollama":
        ok, msg = _check_ollama()
        if not ok:
            yield msg, [], "", "", ""
            return

    raw_dir = config["paths"]["raw_data"]
    is_multimodal = pipeline_mode.startswith("Multimodal")
    pipeline = multimodal if is_multimodal else baseline
    if is_multimodal and not MULTIMODAL_AVAILABLE:
        yield (
            "Multimodal pipeline unavailable.", [], "", "", "",
        )
        return

    answer_buffer: list[str] = []
    timing: dict = {}
    text_sources: list[dict] = []
    image_records: list[dict] = []

    try:
        for event in pipeline.stream(query):
            etype = event.get("type", "")
            if etype == "retrieval":
                text_sources = event.get("text_sources") or event.get("sources") or []
                image_records = event.get("image_sources") or []
                timing.update(event.get("timing_ms") or {})
                yield (
                    '<div class="thinking">Generating<span></span><span></span><span></span></div>',
                    _load_image_records(image_records),
                    _format_text_sources(text_sources, raw_dir),
                    _format_timing(timing),
                    "",
                )
            elif etype == "token":
                answer_buffer.append(event.get("delta", ""))
                yield (
                    "".join(answer_buffer),
                    _load_image_records(image_records),
                    _format_text_sources(text_sources, raw_dir),
                    _format_timing(timing),
                    "",
                )
            elif etype == "final":
                citations = event.get("citations", [])
                cite_md = _format_citations(citations, raw_dir)
                final_answer = event.get("answer") or "".join(answer_buffer)
                yield (
                    final_answer,
                    _load_image_records(image_records),
                    _format_text_sources(text_sources, raw_dir),
                    _format_timing(timing),
                    cite_md,
                )
    except Exception as e:
        err = str(e)
        if "model" in err.lower() and ("not found" in err.lower() or "pull" in err.lower()):
            model_name = config.get("generation", {}).get("ollama_text_model", "llama3.2")
            yield (
                f"**Ollama model `{model_name}` not found.** Run `ollama pull {model_name}` and try again.",
                [], "", "", "",
            )
        elif "connection" in err.lower() or "refused" in err.lower():
            yield ("**Connection refused.** Make sure Ollama is running: `ollama serve`",
                   [], "", "", "")
        elif "quota" in err.lower() or "429" in err:
            yield ("**OpenAI quota exceeded.** Switch to Ollama in `configs/config.yaml`.",
                   [], "", "", "")
        else:
            yield (f"**Error:** {err}", [], "", "", "")


def _index_status_html() -> str:
    try:
        from src.storage.vector_store import VectorStore
        store = VectorStore(persist_dir=config["paths"]["chroma_db"])
        s = store.stats()
        bm25_path = Path(config["paths"].get("bm25_index", ""))
        has_bm25 = bm25_path.exists() if bm25_path else False
        rerank_model = config.get("reranker", {}).get("model")
        rerank_short = rerank_model.split("/")[-1] if rerank_model else "—"
        chips = [
            f'<span class="stat-chip"><span class="stat-k">Text chunks</span><span class="stat-v">{s["text_chunks"]:,}</span></span>',
            f'<span class="stat-chip"><span class="stat-k">Images</span><span class="stat-v">{s["image_chunks"]:,}</span></span>',
            f'<span class="stat-chip {"ok" if has_bm25 else "warn"}"><span class="stat-k">BM25</span><span class="stat-v">{"✓" if has_bm25 else "off"}</span></span>',
            f'<span class="stat-chip"><span class="stat-k">Reranker</span><span class="stat-v">{rerank_short}</span></span>',
        ]
        return '<div class="stats-row">' + "".join(chips) + "</div>"
    except Exception:
        return ""


# ── CSS ──────────────────────────────────────────────────────────────────────
CSS = """
:root {
  --bg: #0b0f1a;
  --bg-soft: #131a2c;
  --bg-card: #1a2238;
  --border: rgba(255,255,255,0.08);
  --fg: #e6e9f2;
  --fg-soft: #9ba3b9;
  --accent: #818cf8;
  --accent-2: #a78bfa;
  --green: #34d399;
  --amber: #fbbf24;
}

/* Force dark mode for the WHOLE app — overrides any theme-level light defaults
   (Soft, Default) that would otherwise leave white radio labels, accordion
   bodies, etc. */
html, body, .gradio-container,
.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain {
  background: var(--bg) !important;
  color: var(--fg) !important;
}
body, .gradio-container { font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif !important; }

/* Every label / form text must be readable on dark */
.gradio-container label,
.gradio-container .label,
.gradio-container .label-wrap,
.gradio-container .gr-form > label,
.gradio-container span[data-testid="block-label"],
.gradio-container .block-title,
.gradio-container fieldset legend,
.gradio-container .gr-checkbox-label,
.gradio-container .gr-radio-row span,
.gradio-container fieldset label span {
  color: var(--fg) !important;
}

/* Radios and checkboxes — text + chip backgrounds */
.gradio-container fieldset { background: transparent !important; border: 0 !important; }
.gradio-container fieldset label,
.gradio-container .gr-radio label {
  background: rgba(255,255,255,0.04) !important;
  color: var(--fg) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  padding: .55rem .9rem !important;
  margin: .15rem !important;
  transition: all .15s ease;
}
.gradio-container fieldset label:hover { border-color: var(--accent) !important; }
.gradio-container fieldset label.selected,
.gradio-container fieldset label:has(input:checked) {
  background: rgba(129,140,248,0.18) !important;
  border-color: var(--accent) !important;
  color: var(--fg) !important;
}

/* Accordion: dark surface + dark contents */
.gradio-container .gr-accordion,
.gradio-container [data-testid="accordion"] {
  background: var(--bg-soft) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
.gradio-container .gr-accordion > .label-wrap,
.gradio-container [data-testid="accordion"] > .label-wrap {
  color: var(--fg) !important;
}
.gradio-container .gr-accordion > .label-wrap button,
.gradio-container [data-testid="accordion"] > .label-wrap button { color: var(--fg) !important; }

/* Examples block (was rendering on white) */
.gradio-container .gr-examples,
.gradio-container [data-testid="examples"] {
  background: var(--bg-soft) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: .5rem !important;
}
.gradio-container .gr-examples table,
.gradio-container [data-testid="examples"] table { background: transparent !important; }
.gradio-container .gr-examples td,
.gradio-container [data-testid="examples"] td {
  background: rgba(255,255,255,0.04) !important;
  color: var(--fg) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
}
.gradio-container .gr-examples td:hover,
.gradio-container [data-testid="examples"] td:hover { border-color: var(--accent) !important; }

/* Generic block backgrounds */
.gradio-container .gr-block,
.gradio-container .form,
.gradio-container .block { background: transparent !important; }

/* Hero */
.hero {
  margin: -1rem -1rem 1rem -1rem;
  padding: 2.2rem 2.4rem 1.4rem 2.4rem;
  background: radial-gradient(ellipse at top left, #312e81 0%, #1e1b4b 35%, #0b0f1a 70%);
  border-bottom: 1px solid var(--border);
}
.hero h1 {
  margin: 0 0 .25rem 0;
  font-size: 1.6rem;
  letter-spacing: -0.01em;
  background: linear-gradient(90deg, #c7d2fe, #a78bfa, #f0abfc);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.hero p { margin: 0; color: var(--fg-soft); font-size: .92rem; }

/* Stats row */
.stats-row { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .9rem; }
.stat-chip {
  display: inline-flex; align-items: center; gap: .4rem;
  padding: .35rem .7rem;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border);
  border-radius: 999px;
  font-size: .78rem;
}
.stat-chip .stat-k { color: var(--fg-soft); }
.stat-chip .stat-v { color: var(--fg); font-weight: 600; }
.stat-chip.ok .stat-v { color: var(--green); }
.stat-chip.warn .stat-v { color: var(--amber); }

/* Question */
.q-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem;
  box-shadow: 0 1px 0 rgba(255,255,255,0.02), 0 8px 24px rgba(0,0,0,0.25);
}

/* Ask button */
button.lg.primary,
button.gr-button-primary {
  background: linear-gradient(135deg, #6366f1 0%, #a78bfa 60%, #f0abfc 100%) !important;
  border: 0 !important;
  font-weight: 600 !important;
  letter-spacing: .01em;
  transition: transform .05s ease, box-shadow .15s ease;
}
button.lg.primary:hover { transform: translateY(-1px); box-shadow: 0 8px 24px rgba(99,102,241,0.35); }

/* Answer */
.answer-card {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 1.2rem 1.4rem !important;
  line-height: 1.65 !important;
  font-size: 1rem !important;
  color: var(--fg) !important;
}
/* Force readable color on every kind of child the Markdown renderer can emit. */
.answer-card,
.answer-card p,
.answer-card li,
.answer-card ul,
.answer-card ol,
.answer-card span,
.answer-card div,
.answer-card strong,
.answer-card em,
.answer-card blockquote,
.answer-card h1,
.answer-card h2,
.answer-card h3,
.answer-card h4,
.answer-card h5 {
  color: var(--fg) !important;
}
.answer-card h1, .answer-card h2, .answer-card h3, .answer-card h4 { margin-top: .8rem; }
.answer-card a { color: var(--accent-2) !important; text-decoration: underline; }
.answer-card code {
  background: rgba(255,255,255,0.06) !important;
  color: #c4b5fd !important;
  padding: .12rem .35rem;
  border-radius: 4px;
  font-size: .9em;
}
.answer-card pre {
  background: rgba(0,0,0,0.35) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px;
  padding: .8rem !important;
  overflow-x: auto;
}
.answer-card pre code { background: transparent !important; color: var(--fg) !important; }
.answer-card blockquote {
  border-left: 3px solid var(--accent) !important;
  padding-left: .8rem;
  color: var(--fg-soft) !important;
  margin: .5rem 0;
}

/* Latency */
.lat-row { display: flex; flex-wrap: wrap; gap: .35rem; margin: .25rem 0; }
.lat-chip {
  display: inline-flex; align-items: center; gap: .3rem;
  padding: .15rem .55rem;
  background: rgba(129,140,248,0.10);
  color: var(--fg-soft);
  border: 1px solid rgba(129,140,248,0.18);
  border-radius: 6px;
  font-family: ui-monospace, "JetBrains Mono", Menlo, monospace;
  font-size: .72rem;
}
.lat-chip b { color: var(--accent); font-weight: 600; }
.lat-total { background: rgba(167,139,250,0.18); border-color: rgba(167,139,250,0.30); }
.lat-total b { color: var(--accent-2); }

/* Citations */
.cite-row { display: flex; flex-wrap: wrap; gap: .35rem; align-items: center; margin: .5rem 0 0 0; }
.cite-label { color: var(--fg-soft); font-size: .8rem; margin-right: .3rem; }
.cite-chip {
  padding: .25rem .6rem;
  background: rgba(167,139,250,0.10);
  border: 1px solid rgba(167,139,250,0.25);
  border-radius: 999px;
  color: var(--accent-2) !important;
  font-size: .78rem;
  text-decoration: none !important;
  transition: background .15s ease;
}
.cite-chip:hover { background: rgba(167,139,250,0.22); }

/* Source cards */
.src-grid { display: grid; grid-template-columns: 1fr; gap: .65rem; }
.src-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: .8rem 1rem;
}
.src-head { display: flex; align-items: center; gap: .5rem; margin-bottom: .35rem; }
.src-num {
  display: inline-flex; align-items: center; justify-content: center;
  width: 22px; height: 22px;
  background: rgba(129,140,248,0.18);
  border-radius: 6px;
  font-size: .75rem; font-weight: 700; color: var(--accent);
}
.src-link {
  color: var(--fg) !important; font-weight: 600; text-decoration: none !important;
  font-family: ui-monospace, Menlo, monospace; font-size: .85rem;
}
.src-link:hover { color: var(--accent) !important; }

.src-chips { display: flex; flex-wrap: wrap; gap: .3rem; margin-bottom: .45rem; }
.type-chip, .sec-chip, .prov-chip, .score-chip {
  font-size: .7rem; padding: .12rem .5rem; border-radius: 999px;
  font-weight: 500; letter-spacing: .01em;
}
.type-chip { background: rgba(255,255,255,0.06); color: var(--fg-soft); }
.type-chip.type-figure { background: rgba(244,114,182,0.15); color: #f9a8d4; }
.type-chip.type-table_caption, .type-chip.type-table { background: rgba(52,211,153,0.15); color: #6ee7b7; }
.sec-chip { background: rgba(99,102,241,0.12); color: #a5b4fc; font-style: italic; }
.prov-chip { color: white !important; }
.score-chip {
  background: rgba(251,191,36,0.10); color: var(--amber);
  font-family: ui-monospace, Menlo, monospace;
}

.src-body { color: var(--fg-soft); font-size: .87rem; line-height: 1.55; }
.src-thumb {
  margin-top: .6rem;
  max-width: 100%; max-height: 260px;
  display: block;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: white;
  padding: 6px;
  object-fit: contain;
}
.src-empty { color: var(--fg-soft); padding: 1rem; text-align: center; font-style: italic; }

/* Gallery: force contain on every image */
.gradio-container .gallery img,
.gradio-container [data-testid="gallery"] img {
  object-fit: contain !important;
  background: white !important;
  padding: 8px !important;
}
.gradio-container .gallery .grid-wrap { padding: .25rem !important; }
.gradio-container .gallery .thumbnail-item {
  background: white !important;
  border: 1px solid var(--border) !important;
}

/* Thinking dots */
.thinking { color: var(--fg-soft); font-size: .95rem; padding: .5rem 0; font-style: italic; }
.thinking span {
  display: inline-block; width: 4px; height: 4px;
  margin-left: 3px; background: var(--accent); border-radius: 50%;
  animation: thinking-bounce 1.2s infinite ease-in-out;
}
.thinking span:nth-child(2) { animation-delay: .15s; }
.thinking span:nth-child(3) { animation-delay: .3s; }
@keyframes thinking-bounce {
  0%, 80%, 100% { transform: translateY(0); opacity: .4; }
  40% { transform: translateY(-4px); opacity: 1; }
}

/* Inputs — force dark on every wrapper layer Gradio renders around <textarea> */
.gradio-container [data-testid="textbox"],
.gradio-container .input-container,
.gradio-container .gr-input,
.gradio-container .gr-input-container,
.gradio-container .gr-textarea-container,
.gradio-container .gr-text-input,
.gradio-container .input-wrap,
.gradio-container .gradio-textbox,
.gradio-container .gradio-textbox > div,
.gradio-container .form,
.gradio-container .container .form {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
}
.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input:not([type]) {
  background: rgba(255,255,255,0.03) !important;
  color: var(--fg) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  font-size: .98rem !important;
  caret-color: var(--accent) !important;
}
.gradio-container textarea::placeholder,
.gradio-container input::placeholder { color: var(--fg-soft) !important; opacity: .7; }
.gradio-container textarea:focus,
.gradio-container input[type="text"]:focus,
.gradio-container input:not([type]):focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(129,140,248,0.18) !important;
  outline: 0 !important;
}

/* The Group wrapper used for .q-card was layering a second light surface
   under the textbox — flatten EVERY inner div, then force the textarea to
   render dark. Highest specificity wins regardless of Gradio class churn. */
.q-card,
.q-card * {
  background-color: transparent !important;
}
.q-card { background-color: var(--bg-card) !important; }   /* keep card itself dark */

.q-card textarea,
.q-card input,
.q-card [role="textbox"] {
  background-color: rgba(255,255,255,0.03) !important;
  color: var(--fg) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  padding: .7rem .9rem !important;
  font-size: .98rem !important;
  caret-color: var(--accent) !important;
  box-shadow: none !important;
}
.q-card textarea:focus,
.q-card input:focus,
.q-card [role="textbox"]:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(129,140,248,0.18) !important;
  outline: 0 !important;
}

/* Same treatment for ANY textarea or text input anywhere else in the app
   (covers future inputs without needing a new wrapper). */
.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="search"],
.gradio-container input:not([type]),
.gradio-container [role="textbox"] {
  background-color: rgba(255,255,255,0.03) !important;
  color: var(--fg) !important;
}

/* Radio/mode selector */
.gradio-container .gr-form { background: transparent !important; border: 0 !important; }
.gradio-container .gr-radio-row label,
.gradio-container fieldset label {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  padding: .5rem .8rem !important;
  transition: all .15s ease;
}
.gradio-container .gr-radio-row label:hover { border-color: var(--accent) !important; }

/* Accordion */
.gradio-container .gr-accordion {
  background: rgba(255,255,255,0.02) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
"""


# ── UI ───────────────────────────────────────────────────────────────────────
EXAMPLE_QUERIES = [
    "How does the attention mechanism work in transformers?",
    "What are the key differences between LSTM and GRU architectures?",
    "Explain batch normalization and why it helps training.",
    "What is the vanishing gradient problem and how is it addressed?",
    "How does dropout regularization prevent overfitting?",
]

with gr.Blocks(
    title="Multimodal RAG — ArXiv Deep Learning Papers",
    css=CSS,
) as demo:
    gr.HTML(
        '<div class="hero">'
        '<h1>Multimodal RAG · ArXiv Deep Learning Papers</h1>'
        '<p>Hybrid retrieval (dense + BM25 + cross-encoder rerank) over text chunks, '
        'tables, and figure captions. Streaming generation with inline citations.</p>'
        f'{_index_status_html()}'
        '</div>'
    )

    with gr.Row():
        with gr.Column(scale=3):
            with gr.Group(elem_classes=["q-card"]):
                query_input = gr.Textbox(
                    label="Your question",
                    placeholder="e.g. How does the attention mechanism work in transformers?",
                    lines=2,
                    show_label=True,
                )
        with gr.Column(scale=1):
            mode_selector = gr.Radio(
                choices=["Baseline (Text-Only)", "Multimodal (Text + Figures)"],
                value="Multimodal (Text + Figures)",
                label="Pipeline",
            )

    submit_btn = gr.Button("Ask", variant="primary", size="lg")

    answer_output = gr.Markdown(elem_classes=["answer-card"])
    citations_md = gr.HTML()
    timing_md = gr.HTML()

    with gr.Accordion("Retrieved Figures", open=True):
        image_gallery = gr.Gallery(
            label="Relevant Figures",
            columns=2,                # 2 columns -> wider cells, less cropping
            rows=2,
            height=560,               # taller container so wide figures fit
            object_fit="contain",
            show_label=False,
            preview=True,             # click to open large preview
            allow_preview=True,
            elem_classes=["fig-gallery"],
        )

    with gr.Accordion("Retrieved Text Sources", open=False):
        text_sources_output = gr.HTML()

    gr.Examples(
        examples=EXAMPLE_QUERIES,
        inputs=query_input,
        label="Try an example",
    )

    submit_btn.click(
        fn=answer_question_streaming,
        inputs=[query_input, mode_selector],
        outputs=[answer_output, image_gallery, text_sources_output, timing_md, citations_md],
    )
    query_input.submit(
        fn=answer_question_streaming,
        inputs=[query_input, mode_selector],
        outputs=[answer_output, image_gallery, text_sources_output, timing_md, citations_md],
    )


if __name__ == "__main__":
    # Use Base theme — neutral, lets our dark-mode CSS rule everything.
    # Soft/Default themes inject light backgrounds on radios/accordions that
    # then clash with the dark hero, leaving white-on-white labels.
    try:
        demo.launch(server_port=7860, share=False, theme=gr.themes.Base())
    except TypeError:
        demo.launch(server_port=7860, share=False)
