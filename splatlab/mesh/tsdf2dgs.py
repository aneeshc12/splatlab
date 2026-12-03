"""2DGS mesh extraction: render median depth + surface normals -> TSDF fusion.

This is the high-quality path (cleaner geometry). It mirrors the official
2d-gaussian-splatting mesh recipe, ported from Vid2Sim's `export_mesh_from_ply.py`, but
driven by gsplat's `rasterization_2dgs`. Surface normals are used to drop near-ground
samples (so the floor doesn't bloat the collision mesh) before fusion.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..console import info
from .base import (
    clean_mesh,
    decimate_mesh,
    detect_representation,
    integrate_view,
    new_tsdf_volume,
    register_mesh,
    save_mesh,
    tsdf_output_path,
)


@register_mesh("tsdf2dgs")
@torch.no_grad()
def extract_tsdf2dgs(
    result_dir: Path,
    scene_dir: Path,
    voxel_size: float,
    max_depth: float,
    angle_threshold: float = 15.0,
    cluster_to_keep: int = 1000,
    sdf_trunc_voxels: float = 4.0,
    decimation_target: int | None = None,
    **_,
) -> Path:
    from gsplat.rendering import rasterization_2dgs

    from ._render import (
        build_train_cameras,
        find_checkpoint,
        load_splats,
        unpack_splats,
    )

    rep = detect_representation(result_dir)
    if rep != "2dgs":
        # still works, but normals/ground-filtering are only meaningful for 2DGS
        from ..console import warn

        warn(f"tsdf2dgs on a {rep} model - consider --method depth_tsdf instead.")

    ckpt_path = find_checkpoint(result_dir)
    splats = load_splats(ckpt_path)
    means, quats, scales, opacities, colors = unpack_splats(splats)
    device = means.device
    dataset = build_train_cameras(scene_dir, ckpt_path=ckpt_path)
    volume = new_tsdf_volume(voxel_size, sdf_trunc_voxels)

    ground = torch.tensor([0.0, -1.0, 0.0], device=device)
    cos_thresh = math.cos(angle_threshold / 180.0 * math.pi)

    # render each view's median depth + surface normals, drop near-ground pixels, fuse
    for item in tqdm(dataset, desc="TSDF fusion"):
        c2w = item["camtoworld"].to(device).unsqueeze(0)  # [1,4,4]
        K = item["K"].to(device).unsqueeze(0)             # [1,3,3]
        H, W = int(item["image"].shape[0]), int(item["image"].shape[1])

        (rgb, _alpha, normals, _n_from_d, _dist, median, _info) = rasterization_2dgs(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=colors, viewmats=torch.linalg.inv(c2w), Ks=K, width=W, height=H,
            sh_degree=3, near_plane=0.01, far_plane=1e10,
        )
        depth = median.squeeze(0).squeeze(-1)  # [H,W]
        normal = normals.squeeze(0)            # [H,W,3]

        n = normal / (normal.norm(dim=-1, keepdim=True) + 1e-8)
        # zero out near-ground pixels (normal ~ parallel to ground vector)
        ground_mask = (n * ground).sum(dim=-1).abs() > cos_thresh
        depth[ground_mask] = 0.0

        rgb_np = (rgb.squeeze(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        integrate_view(
            volume, rgb_np, depth.cpu().numpy(),
            item["K"].numpy(), item["camtoworld"].numpy(), max_depth,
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
        tsdf_output_path(result_dir, "tsdf2dgs", decimation_target if decimated else None),
    )
