"""Representation-agnostic fallback: expected-depth render -> TSDF fusion (no normals).

Works for 3DGS or 2DGS splats. Use this when the NuRec/IsaacSim path forces a 3DGS visual
splat, or when 2DGS normals are unavailable/unreliable. No ground-normal filtering.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..console import info
from .base import (
    clean_mesh,
    decimate_mesh,
    integrate_view,
    new_tsdf_volume,
    register_mesh,
    save_mesh,
    tsdf_output_path,
)


@register_mesh("depth_tsdf")
@torch.no_grad()
def extract_depth_tsdf(
    result_dir: Path,
    scene_dir: Path,
    voxel_size: float,
    max_depth: float,
    cluster_to_keep: int = 1000,
    sdf_trunc_voxels: float = 4.0,
    decimation_target: int | None = None,
    **_,
) -> Path:
    from gsplat.rendering import rasterization

    from ._render import (
        build_train_cameras,
        find_checkpoint,
        load_splats,
        unpack_splats,
    )

    ckpt_path = find_checkpoint(result_dir)
    splats = load_splats(ckpt_path)
    means, quats, scales, opacities, colors = unpack_splats(splats)
    device = means.device
    dataset = build_train_cameras(scene_dir, ckpt_path=ckpt_path)
    volume = new_tsdf_volume(voxel_size, sdf_trunc_voxels)

    # render each view's expected depth (RGB+ED) and fuse it straight into the TSDF
    for item in tqdm(dataset, desc="TSDF fusion"):
        c2w = item["camtoworld"].to(device).unsqueeze(0)  # [1,4,4]
        K = item["K"].to(device).unsqueeze(0)             # [1,3,3]
        H, W = int(item["image"].shape[0]), int(item["image"].shape[1])

        renders, _alpha, _info = rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=colors, viewmats=torch.linalg.inv(c2w), Ks=K, width=W, height=H,
            sh_degree=3, near_plane=0.01, far_plane=1e10, render_mode="RGB+ED",
        )
        rgb = (renders[..., 0:3].squeeze(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        depth = renders[..., 3].squeeze(0).cpu().numpy()
        integrate_view(
            volume, rgb, depth, item["K"].numpy(), item["camtoworld"].numpy(), max_depth
        )

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    cleaned = clean_mesh(mesh, cluster_to_keep=cluster_to_keep)
    # named by what happened, not what was asked: a mesh already under the target is
    # not decimated and must not carry a _decim suffix
    decimated = bool(decimation_target) and len(cleaned.triangles) > decimation_target
    if decimated:
        cleaned = decimate_mesh(cleaned, decimation_target)
    elif decimation_target:
        info(f"decimation: {len(cleaned.triangles):,} triangles already <= target "
             f"{decimation_target:,}; left as is")

    return save_mesh(
        cleaned,
        tsdf_output_path(result_dir, "depth_tsdf", decimation_target if decimated else None),
    )
