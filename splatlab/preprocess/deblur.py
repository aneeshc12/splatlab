"""Optional blurry-frame filtering - NOT part of the default pipeline.

Preserved (ported from the legacy `scripts/remove_blurry_images.py`) for later
experimentation. Enable explicitly via `prepare_images(..., deblur_threshold=...)`
or `splatlab frames --deblur-threshold <T>`. Uses the variance of the Laplacian as a
sharpness score; frames scoring above the threshold are kept.
"""
from __future__ import annotations

from pathlib import Path

import cv2

from ..console import stage, summary, track, warn

VALID_EXTS = (".png", ".jpg", ".jpeg")


def laplacian_sharpness(image) -> float:
    """Variance of the Laplacian - higher means sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def filter_blurry(
    in_dir: str | Path, out_dir: str | Path, threshold: float = 50.0
) -> Path:
    """Copy frames with sharpness > `threshold` from `in_dir` to `out_dir`."""
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = [p for p in sorted(in_dir.iterdir()) if p.suffix.lower() in VALID_EXTS]
    kept = 0
    with stage("Deblur", f"keep sharpness > {threshold}"):
        for fpath in track(frames, "scoring"):
            img = cv2.imread(str(fpath))
            if img is None:
                warn(f"unreadable: {fpath.name}")
                continue
            if laplacian_sharpness(img) > threshold:
                cv2.imwrite(str(out_dir / fpath.name), img)
                kept += 1
        summary(
            "Deblur done",
            {"input": len(frames), "kept": kept, "dropped": len(frames) - kept,
             "out": out_dir},
        )
    return out_dir
