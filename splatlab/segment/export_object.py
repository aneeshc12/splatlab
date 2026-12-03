"""Write a segmented object as a 3DGS `.ply` subset of a trained splat.

Self-contained and representation-agnostic: given a boolean mask over Gaussians, slice
every per-Gaussian attribute and write a standard 3DGS ply (so the object can itself be
turned into a USD asset / collision mesh by the same downstream stages).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..console import ok


def save_gaussian_subset(splats: dict, mask, out_path: str | Path) -> Path:
    """Write the masked subset of `splats` (gsplat state dict) to a 3DGS ply.

    `splats` keys: means, scales (log), quats, opacities (logit), sh0, shN.
    """
    from plyfile import PlyData, PlyElement

    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask).astype(bool)

    def sel(key):
        v = splats[key]
        v = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        return v[mask]

    means = sel("means")            # [n,3]
    scales = sel("scales")          # [n,3] (log)
    quats = sel("quats")            # [n,4]
    opacities = sel("opacities").reshape(-1, 1)
    sh0 = sel("sh0").reshape(mask.sum(), -1)   # [n,3]
    shN = sel("shN").reshape(mask.sum(), -1)   # [n, 3*(K-1)]

    n = means.shape[0]
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    fields += [f"f_dc_{i}" for i in range(sh0.shape[1])]
    fields += [f"f_rest_{i}" for i in range(shN.shape[1])]
    fields += ["opacity"]
    fields += [f"scale_{i}" for i in range(scales.shape[1])]
    fields += [f"rot_{i}" for i in range(quats.shape[1])]

    dtype = [(f, "f4") for f in fields]
    arr = np.zeros(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    for i in range(sh0.shape[1]):
        arr[f"f_dc_{i}"] = sh0[:, i]
    for i in range(shN.shape[1]):
        arr[f"f_rest_{i}"] = shN[:, i]
    arr["opacity"] = opacities[:, 0]
    for i in range(scales.shape[1]):
        arr[f"scale_{i}"] = scales[:, i]
    for i in range(quats.shape[1]):
        arr[f"rot_{i}"] = quats[:, i]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(out_path))
    ok(f"Object ply ({n} gaussians) -> {out_path}")
    return out_path
