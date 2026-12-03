"""Per-image monocular depth priors (Depth-Anything-V2) for depth regularization.

For every training image we run a monocular depth-estimation model and cache the
prediction as ``SCENE/mono_depth/<stem>.npy`` (float16, image resolution). The
3dgs trainer consumes these as a scale/shift-invariant regularizer (see
``mono_depth_loss`` in :mod:`splatlab.train.gsplat_training.simple_trainer_3dgs`).

IMPORTANT: Depth-Anything-V2's ``predicted_depth`` head outputs RELATIVE INVERSE
depth (disparity-like: larger value = closer), defined only up to an unknown
per-image affine transform. The maps are stored raw -- the training loss solves
for the per-image scale/shift itself, so no normalization happens here.

The model runs via HF ``transformers`` (a lazy Phase-3 extra, see
docs/INSTALL.md); the Large variant downloads ~1.3 GB on first use. Use
``--model-id depth-anything/Depth-Anything-V2-Base-hf`` on small GPUs.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..console import info, ok, stage
from .features import _discover_images


def compute_depth_targets(
    scene_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    model_id: str = "depth-anything/Depth-Anything-V2-Large-hf",
    overwrite: bool = False,
) -> Path:
    """Write mono-depth priors for ``SCENE/{images,color}`` to ``<out_dir>/<stem>.npy``.

    Images whose prior already exists are skipped unless ``overwrite``. Returns
    the prior root (default ``SCENE/mono_depth``).
    """
    scene_dir = Path(scene_dir)
    root = Path(out_dir) if out_dir else scene_dir / "mono_depth"
    root.mkdir(parents=True, exist_ok=True)

    with stage("Mono-depth priors", f"{model_id} -> {root}"):
        image_paths = _discover_images(scene_dir)
        todo = [
            p for p in image_paths
            if overwrite or not (root / (p.stem + ".npy")).exists()
        ]
        info(f"Found {len(image_paths)} images; {len(todo)} need priors")
        if not todo:
            ok("Mono-depth priors already cached")
            return root

        from PIL import Image
        from tqdm import tqdm
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

        try:
            for path in tqdm(todo, desc="Mono-depth priors"):
                image = Image.open(path).convert("RGB")
                W, H = image.size
                inputs = processor(images=image, return_tensors="pt").to(device)
                with torch.no_grad(), torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=device == "cuda"
                ):
                    pred = model(**inputs).predicted_depth  # [1, h', w']
                pred = F.interpolate(
                    pred[None].float(), size=(H, W),
                    mode="bilinear", align_corners=False,
                )[0, 0]
                np.save(root / (path.stem + ".npy"), pred.cpu().numpy().astype(np.float16))
        finally:
            del model, processor
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        ok(f"Mono-depth priors at {root}")
    return root
