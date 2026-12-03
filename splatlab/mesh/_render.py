"""Load a trained gsplat model + its cameras for the mesh extractors.

Cameras come from the same COLMAP model the splat was trained on (`SCENE/sparse/0`),
loaded via gsplat's read-only `datasets.colmap.Parser`, so poses/intrinsics match the
trained frame. The model itself is loaded from a gsplat checkpoint
(`<result_dir>/ckpts/ckpt_*.pt`, format `{"step", "splats": state_dict}`).

The actual per-view rendering lives inside each mesh method (see `tsdf2dgs.py` /
`depth_tsdf.py`): they iterate the dataset and rasterize each view directly, since the
two methods need different render paths (2DGS median depth + normals vs 3DGS
expected-depth).
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import torch


def find_checkpoint(result_dir: str | Path) -> Path:
    """Return the highest-step checkpoint under `<result_dir>/ckpts`.

    Sort by the integer step parsed from `ckpt_<step>_rank<r>.pt`, NOT lexicographically
    (otherwise `ckpt_29999` sorts before `ckpt_6999` and the latest is missed).
    """
    result_dir = Path(result_dir)
    ckpts = glob.glob(str(result_dir / "ckpts" / "ckpt_*.pt"))
    if not ckpts:
        raise SystemExit(f"No checkpoints under {result_dir}/ckpts - train first.")

    def _step(path: str) -> int:
        m = re.search(r"ckpt_(\d+)", Path(path).name)
        return int(m.group(1)) if m else -1

    return Path(max(ckpts, key=_step))


def load_splats(ckpt_path: str | Path, device: str = "cuda") -> dict:
    """Load raw splat parameters from a gsplat checkpoint onto `device`."""
    ckpt = torch.load(str(ckpt_path), map_location=device)
    state = ckpt["splats"]
    return {k: v.to(device) for k, v in state.items()}


def checkpoint_transform(ckpt_path: str | Path):
    """The trained-world -> stored-splat transform recorded in a checkpoint.

    Training saves life-sized splats by undoing the world normalization (see
    `splatlab/utils/transform.py`), but `Parser` always rebuilds the NORMALIZED world.
    Mesh extraction renders the stored splats from Parser cameras, so the cameras have
    to be moved into the same frame or the fused geometry comes out at the wrong scale
    -- which would silently make `--voxel-size` mean the wrong thing.

    Returns None for checkpoints written before this existed (they are normalized).
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    matrix = ckpt.get("unnormalize_transform")
    if matrix is None:
        return None
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float64)
    return None if np.allclose(matrix, np.eye(4)) else matrix


def unpack_splats(splats: dict):
    """Turn raw stored params into rasterization-ready tensors.

    Returns (means, quats, scales, opacities, colors) where scales/opacities are
    activated and colors are the concatenated SH coefficients [N, K, 3].
    """
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)  # [N, K, 3] SH coeffs
    return means, quats, scales, opacities, colors


def build_train_cameras(
    scene_dir: str | Path, normalize: bool = True, ckpt_path: str | Path | None = None
):
    """Build the gsplat training Dataset (camtoworld/K/image per view).

    Pass `ckpt_path` so the cameras are moved into whatever frame that checkpoint's
    splats are stored in (see `checkpoint_transform`). Without it, life-sized
    checkpoints would be rendered from normalized cameras.
    """
    from ..train.gsplat_training.datasets.colmap import Dataset, Parser

    parser = Parser(data_dir=str(scene_dir), factor=1, normalize=normalize)
    if ckpt_path is not None:
        matrix = checkpoint_transform(ckpt_path)
        if matrix is not None:
            from ..console import info
            from ..utils.transform import similarity_scale, unnormalize_camtoworlds

            parser.camtoworlds = unnormalize_camtoworlds(parser.camtoworlds, matrix)
            scale = similarity_scale(matrix)
            parser.scene_scale = parser.scene_scale * scale
            parser.points = parser.points * scale
            info(f"cameras rescaled x{scale:.4f} to match the life-sized checkpoint "
                 f"(--voxel-size is in source/world units)")
    return Dataset(parser, split="train")
