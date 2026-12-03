"""Crop a trained splat to a region of interest.

Full captures include a lot of distant background that nothing downstream needs, and
its surface area is what makes fine-voxel TSDF meshing explode: memory scales with
area / voxel^2, so a 0.5 cm mesh over a 67 x 45 m scene needs hundreds of GB while the
same resolution over the traversable core fits comfortably.

Cropping to the camera path is the principled default -- it keeps the region the
capture actually observed well (and, for robot captures, the region the robot drives
through), and discards the poorly-constrained periphery where floaters live.

The output is an ordinary gsplat checkpoint with the same layout and transform
metadata, so `mesh` and `export` consume it with no special handling.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..console import info, ok, stage, summary


def checkpoint_units_per_parser_unit(ckpt: dict) -> float:
    """How the checkpoint's units relate to `Parser(normalize=True)` units.

    `Parser` always rebuilds the normalized world, but a checkpoint may have been
    saved life-sized. 1.0 for legacy (normalized) checkpoints; 1/normalize_scale for
    un-normalized ones. Read from the checkpoint so callers cannot get it backwards.
    """
    from .transform import similarity_scale

    matrix = ckpt.get("unnormalize_transform")
    return 1.0 if matrix is None else similarity_scale(np.asarray(matrix, dtype=np.float64))


def filter_splats(splats: dict, keep) -> dict:
    """Index every per-gaussian tensor in a splats dict by a boolean mask.

    Entries that are not per-gaussian pass through untouched, so feature-head runs
    keep their `language_features` aligned with the rest.
    """
    n = int(keep.shape[0])
    return {
        k: (v[keep] if hasattr(v, "shape") and v.shape and v.shape[0] == n else v)
        for k, v in splats.items()
    }


# Sidecars that live in `ckpts/` beside the checkpoint rather than inside it. A cropped
# result dir is meant to be consumed like any other, and `segment` looks for the decoder
# at `<result_dir>/ckpts/feat_decoder.pt`; without it a crop keeps its per-gaussian
# `language_features` but cannot actually be segmented.
CKPT_SIDECARS = ("feat_decoder.pt",)


def copy_ckpt_sidecars(src_ckpt_dir: str | Path, dst_ckpt_dir: str | Path) -> list[Path]:
    """Copy the non-checkpoint files that make a result dir self-sufficient."""
    import shutil

    src_ckpt_dir, dst_ckpt_dir = Path(src_ckpt_dir), Path(dst_ckpt_dir)
    copied = []
    for name in CKPT_SIDECARS:
        src = src_ckpt_dir / name
        if src.exists():
            dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_ckpt_dir / name)
            copied.append(dst_ckpt_dir / name)
    return copied


def camera_bbox(scene_dir: str | Path, margin: float, scale: float = 1.0) -> np.ndarray:
    """Axis-aligned box around the training camera positions, expanded by `margin`.

    Both the camera positions and `margin` end up in checkpoint units: `scale` is
    checkpoint units per Parser unit (see `checkpoint_units_per_parser_unit`), and
    `margin` is given in checkpoint units.
    """
    from ..train.gsplat_training.datasets.colmap import Parser

    parser = Parser(data_dir=str(scene_dir), factor=1, normalize=True)
    centers = parser.camtoworlds[:, :3, 3] * scale
    return np.stack([centers.min(axis=0) - margin, centers.max(axis=0) + margin])


def crop_checkpoint(
    ckpt_path: str | Path,
    out_path: str | Path,
    bbox: np.ndarray | None = None,
    *,
    scene_dir: str | Path | None = None,
    margin: float | None = None,
    scale: float | None = None,
    opacity_range: tuple[float, float] | None = None,
) -> Path:
    """Write a copy of `ckpt_path` keeping only gaussians inside `bbox`.

    Give either an explicit `bbox` (2x3: min row, max row, in checkpoint units) or a
    `scene_dir` + `margin` to derive one from the camera path. `scale` defaults to the
    checkpoint's own recorded value. `opacity_range` (lo, hi) additionally keeps only
    gaussians whose trained opacity, sigmoid(opacities), lies in [lo, hi] -- the viewer's
    opacity keep-range, tested the same way, so a viewer mesh-region crop (whose bbox and
    range the cropped checkpoint records as `crop_bbox` / `opacity_filter`) can be redone
    from the command line gaussian for gaussian.
    """
    import torch

    ckpt_path, out_path = Path(ckpt_path), Path(out_path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    splats = ckpt["splats"]
    means = splats["means"].numpy()

    if bbox is None:
        if scene_dir is None or margin is None:
            raise SystemExit("crop needs either an explicit bbox or scene_dir + margin")
        if scale is None:
            scale = checkpoint_units_per_parser_unit(ckpt)
        bbox = camera_bbox(scene_dir, margin, scale)
    bbox = np.asarray(bbox, dtype=np.float64).reshape(2, 3)

    keep = ((means >= bbox[0]) & (means <= bbox[1])).all(axis=1)
    if opacity_range is not None:
        lo, hi = (float(v) for v in opacity_range)
        opac = torch.sigmoid(splats["opacities"]).numpy()
        keep &= (opac >= lo) & (opac <= hi)
    n_keep = int(keep.sum())
    if n_keep == 0:
        raise SystemExit(f"crop box {bbox.tolist()} contains no gaussians")

    n = means.shape[0]
    cropped = filter_splats(splats, torch.from_numpy(keep))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in ckpt.items() if k != "splats"}
    out["splats"] = cropped
    out["crop_bbox"] = torch.as_tensor(bbox, dtype=torch.float64)
    if opacity_range is not None:
        out["opacity_filter"] = torch.as_tensor(opacity_range, dtype=torch.float64)
    torch.save(out, str(out_path))
    for side in copy_ckpt_sidecars(ckpt_path.parent, out_path.parent):
        info(f"carried over {side.name}")

    extent = bbox[1] - bbox[0]
    info(f"kept {n_keep:,}/{n:,} gaussians ({100.0 * n_keep / n:.1f}%)")
    info(f"crop extent (checkpoint units): {np.round(extent, 2).tolist()}")
    return out_path


def crop_scene(
    ckpt_path: str | Path,
    out_dir: str | Path | None = None,
    bbox_str: str | None = None,
    *,
    scene_dir: str | Path | None = None,
    margin: float = 5.0,
    scale: float | None = None,
    opacity_range: str | None = None,
) -> Path:
    """CLI entry: crop a checkpoint into a sibling result dir ready for `mesh`.

    Returns the new result directory (containing `ckpts/`), which is what `mesh` takes.
    """
    ckpt_path = Path(ckpt_path)
    result_dir = ckpt_path.parent.parent
    scene_dir = Path(scene_dir) if scene_dir else result_dir.parent
    out_dir = Path(out_dir) if out_dir else scene_dir / f"{result_dir.name}_crop"

    bbox = None
    if bbox_str:
        vals = [float(v) for v in bbox_str.split(",")]
        if len(vals) != 6:
            raise SystemExit("--bbox needs 6 comma-separated values: x0,y0,z0,x1,y1,z1")
        bbox = np.array(vals).reshape(2, 3)
    opac = None
    if opacity_range:
        opac = tuple(float(v) for v in opacity_range.split(","))
        if len(opac) != 2 or not 0.0 <= opac[0] <= opac[1] <= 1.0:
            raise SystemExit("--opacity-range needs 'lo,hi' with 0 <= lo <= hi <= 1")

    with stage("Crop splat", f"{ckpt_path.name} -> {out_dir.name}"):
        out_ckpt = crop_checkpoint(
            ckpt_path, out_dir / "ckpts" / ckpt_path.name, bbox,
            scene_dir=scene_dir, margin=margin, scale=scale, opacity_range=opac,
        )
        summary("Cropped", {"ckpt": out_ckpt, "result_dir": out_dir,
                            "next": f"splatlab mesh {out_dir} --method depth_tsdf"})
    ok(f"cropped splat at {out_dir}")
    return out_dir
