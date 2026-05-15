"""
Run the 8 benchmark queries through both pipelines and save:
  - data/phase2_benchmark.json   (raw numbers)
  - data/fig3_phase2_retrieval.png  (cosine dist table-style chart)
  - data/fig4_latency_comparison.png (Phase 1 vs Phase 2 latency)

Run: python scripts/benchmark_phase2.py
"""

import sys, json, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Config ────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent
with open(BASE / "configs/config.yaml") as f:
    config = yaml.safe_load(f)

# ── Lazy imports (only what we need for retrieval; skip LLM for speed) ────────
from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder
from src.storage.vector_store import VectorStore
from src.pipeline.baseline_pipeline import BaselinePipeline

print("Loading models...")
text_emb = TextEmbedder(
    model=config["embeddings"].get("text_model", "text-embedding-3-small"),
    backend=config["embeddings"].get("backend", "local"),
    local_model=config["embeddings"].get("local_model", "BAAI/bge-base-en-v1.5"),
)
clip_emb = ImageEmbedder(
    model_name=config["embeddings"]["clip_model"],
    pretrained=config["embeddings"]["clip_pretrained"],
)
store = VectorStore(persist_dir=config["paths"]["chroma_db"])
p1_pipeline = BaselinePipeline.from_config(config)
print("Models loaded.\n")

# ── Benchmark queries ─────────────────────────────────────────────────────────
QUERIES = [
    ("Attention",      "How does the self-attention mechanism work in transformers?"),
    ("Normalization",  "What is batch normalization and when should it be used?"),
    ("Gradients",      "Explain the vanishing gradient problem in deep networks."),
    ("Architecture",   "How do residual skip connections improve training?"),
    ("Regularization", "What is the purpose of dropout regularization?"),
    ("Optimization",   "How does Adam optimizer work compared to SGD?"),
    ("CNNs",           "Describe convolutional neural network layers and their roles."),
    ("Compression",    "What is knowledge distillation in deep learning?"),
]

IMAGE_THRESHOLD = config["retrieval"].get("image_distance_threshold", 0.95)
IMAGE_TOP_K     = config["retrieval"].get("image_top_k", 4)
TEXT_TOP_K      = config["retrieval"].get("text_top_k", 10)

results = []
for topic, query in QUERIES:
    print(f"  [{topic}] ...", end=" ", flush=True)

    # ── Text retrieval (BGE) ──────────────────────────────────────────────────
    t0 = time.perf_counter()
    q_text_emb = text_emb.embed_query(query)
    text_hits   = store.query_text(q_text_emb, top_k=TEXT_TOP_K)
    text_time   = time.perf_counter() - t0

    text_dist = text_hits[0]["distance"] if text_hits else None

    # ── Image retrieval (CLIP) ────────────────────────────────────────────────
    t1 = time.perf_counter()
    q_clip_emb  = clip_emb.encode_text(query).tolist()
    image_hits  = store.query_images(q_clip_emb, top_k=IMAGE_TOP_K,
                                     distance_threshold=IMAGE_THRESHOLD)
    clip_time   = time.perf_counter() - t1

    image_dist  = image_hits[0]["distance"] if image_hits else None

    # ── Phase 1 end-to-end latency (includes generation) ─────────────────────
    r1 = p1_pipeline.query(query)
    p1_latency = r1["latency_ms"]

    results.append({
        "topic":       topic,
        "query":       query,
        "text_dist":   round(text_dist, 4) if text_dist is not None else None,
        "image_dist":  round(image_dist, 4) if image_dist is not None else None,
        "images_found": len(image_hits),
        "p1_latency_ms": p1_latency,
        # Phase 2 retrieval-only latency (text + CLIP, no generation)
        "p2_retrieval_ms": round((text_time + clip_time) * 1000, 1),
    })
    img_str = f"{image_dist:.3f}" if image_dist is not None else "None"
    print(f"text_dist={text_dist:.3f}  img_dist={img_str}  "
          f"imgs={len(image_hits)}  p1={p1_latency:.0f}ms")

# Save raw data
out_json = BASE / "data" / "phase2_benchmark.json"
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nData saved: {out_json}")

# ── Figure 3: Phase 2 dual-distance bar chart ─────────────────────────────────
topics     = [r["topic"] for r in results]
text_dists = [r["text_dist"] or 0 for r in results]
img_dists  = [r["image_dist"] if r["image_dist"] is not None else float("nan") for r in results]

x     = np.arange(len(topics))
width = 0.38

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Left: side-by-side cosine distances
bars1 = axes[0].bar(x - width/2, text_dists, width, label="Text Top-1 (BGE)",  color="#2196F3", alpha=0.85)
bars2 = axes[0].bar(x + width/2, img_dists,  width, label="Image Top-1 (CLIP)", color="#FF7043", alpha=0.85,
                    zorder=3)

axes[0].axhline(0.40, color="#1565C0", linestyle="--", linewidth=1.2, label="Text good threshold (0.40)")
axes[0].axhline(0.80, color="#BF360C", linestyle=":",  linewidth=1.2, label="Image typical range start (0.80)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(topics, rotation=25, ha="right", fontsize=9)
axes[0].set_ylabel("Cosine Distance (lower = more relevant)")
axes[0].set_title("Fig 3a: Top-1 Retrieval Distance — Phase 2")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 1.05)

# Add value labels
for bar in bars1:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=7.5, color="#1565C0")
for bar in bars2:
    h = bar.get_height()
    if not np.isnan(h):
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.5, color="#BF360C")
    else:
        axes[0].text(bar.get_x() + bar.get_width()/2, 0.05, "No\nmatch",
                     ha="center", va="bottom", fontsize=7, color="#BF360C")

# Right: number of images retrieved per query
img_counts = [r["images_found"] for r in results]
colors_bar = ["#4CAF50" if c > 0 else "#EF9A9A" for c in img_counts]
axes[1].bar(topics, img_counts, color=colors_bar, alpha=0.85, edgecolor="white")
axes[1].set_xticks(range(len(topics)))
axes[1].set_xticklabels(topics, rotation=25, ha="right", fontsize=9)
axes[1].set_ylabel("Images retrieved")
axes[1].set_title(f"Fig 3b: Images Retrieved per Query (threshold={IMAGE_THRESHOLD})")
axes[1].axhline(IMAGE_TOP_K, color="grey", linestyle="--", linewidth=1, label=f"Max (top-{IMAGE_TOP_K})")
axes[1].legend(fontsize=8)

for i, c in enumerate(img_counts):
    axes[1].text(i, c + 0.05, str(c), ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.suptitle("Phase 2 Retrieval Performance", fontsize=13, fontweight="bold")
plt.tight_layout()
fig3_path = BASE / "data" / "fig3_phase2_retrieval.png"
plt.savefig(fig3_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure saved: {fig3_path}")

# ── Figure 4: Phase 1 vs Phase 2 retrieval latency ───────────────────────────
p1_lats = [r["p1_latency_ms"] for r in results]
p2_lats = [r["p2_retrieval_ms"] for r in results]   # retrieval only (no generation)

x2    = np.arange(len(topics))
w2    = 0.38
fig2, ax2 = plt.subplots(figsize=(11, 4.5))

b1 = ax2.bar(x2 - w2/2, p1_lats, w2, label="Phase 1 (Text-Only, incl. generation)",
             color="#42A5F5", alpha=0.85)
b2 = ax2.bar(x2 + w2/2, p2_lats, w2, label="Phase 2 (Text+CLIP retrieval only)",
             color="#FF7043", alpha=0.85)

ax2.axhline(np.mean(p1_lats), color="#1565C0", linestyle="--", linewidth=1.3,
            label=f"P1 mean: {np.mean(p1_lats):.0f} ms")
ax2.axhline(np.mean(p2_lats), color="#BF360C", linestyle=":",  linewidth=1.3,
            label=f"P2 retrieval mean: {np.mean(p2_lats):.0f} ms")

ax2.set_xticks(x2)
ax2.set_xticklabels(topics, rotation=25, ha="right", fontsize=9)
ax2.set_ylabel("Latency (ms)")
ax2.set_title("Fig 4: Latency Comparison — Phase 1 (full) vs Phase 2 Retrieval")
ax2.legend(fontsize=9)

plt.tight_layout()
fig4_path = BASE / "data" / "fig4_latency_comparison.png"
plt.savefig(fig4_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure saved: {fig4_path}")
print("\nDone. Now regenerate the report: python scripts/generate_report.py")
