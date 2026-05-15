"""
CLIP image and text embedder using open_clip (ViT-B/32).

Speed optimisations vs original:
- True batch encoding: stacks all tensors in a batch into one forward pass
  instead of calling encode_image() per image (was the main bottleneck)
- Images are resized to 224×224 (CLIP native) before tensor conversion
- torch.inference_mode() instead of torch.no_grad() (slightly faster)
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

try:
    import open_clip
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False
    print("Warning: open_clip not installed. Image embedding will be unavailable.")


class ImageEmbedder:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str | None = None,
    ):
        if not OPEN_CLIP_AVAILABLE:
            raise ImportError(
                "open_clip_torch is required. Run: pip install open-clip-torch"
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.model = self.model.to(self.device)
        print(f"CLIP model {model_name} loaded on {self.device}")

    # ── Single image (used at query time, not during indexing) ───────────────

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode one image → 512-dim L2-normalised vector."""
        img = Image.open(image_path).convert("RGB")
        tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            feat = self.model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().flatten().astype(np.float32)

    # ── Text query encoding ──────────────────────────────────────────────────

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a query string into the shared 512-dim CLIP space."""
        tokens = self.tokenizer([text]).to(self.device)
        with torch.inference_mode():
            feat = self.model.encode_text(tokens)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().flatten().astype(np.float32)

    # ── TRUE batch encoding (main indexing path) ─────────────────────────────

    def encode_images_batch(
        self,
        image_records: list[dict],
        batch_size: int = 32,
    ) -> list[dict]:
        """
        Encode images in true batches — loads `batch_size` images, stacks them
        into one tensor, runs a single forward pass. Much faster than calling
        encode_image() per image.

        Adds 'embedding' key (list[float]) to each record in-place.
        Records whose file doesn't exist are silently skipped.
        """
        valid = [r for r in image_records if Path(r["path"]).exists()]
        skipped = len(image_records) - len(valid)
        if skipped:
            print(f"  Skipping {skipped} missing image files")

        print(f"  CLIP-encoding {len(valid)} images in batches of {batch_size} ...")

        def _load_one(record):
            """Load and preprocess one image; returns (tensor, record) or (None, record)."""
            try:
                img = Image.open(record["path"]).convert("RGB")
                return self.preprocess(img), record
            except Exception as e:
                print(f"  Load error ({record['path']}): {e}")
                return None, record

        for i in tqdm(range(0, len(valid), batch_size), desc="CLIP encoding"):
            batch_records = valid[i : i + batch_size]

            # Parallel image loading (I/O-bound) — 4 threads is enough on CPU
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_load_one, batch_records))

            # Filter out failed loads
            good = [(t, r) for t, r in results if t is not None]
            if not good:
                continue

            batch_tensor = torch.stack([t for t, _ in good]).to(self.device)

            with torch.inference_mode():
                feats = self.model.encode_image(batch_tensor)
                feats = feats / feats.norm(dim=-1, keepdim=True)

            embeddings = feats.cpu().numpy().astype(np.float32)
            for emb, (_, record) in zip(embeddings, good):
                record["embedding"] = emb.tolist()

        return image_records
