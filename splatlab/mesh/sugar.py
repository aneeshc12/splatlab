"""SuGaR mesh extraction: density level-set sampling -> Poisson reconstruction.

Native port of Anttwo/SuGaR `sugar_extractors/coarse_mesh.py` (fast method) with
PyTorch3D removed. Per training view the splat's expected depth is rendered with
gsplat (the `use_gaussian_depth` variant of the reference implementation, since
the default path depends on a PyTorch3D mesh rasterizer); the valid depth pixels
are backprojected and, along each pixel ray, the gaussian-mixture density is
sampled inside a +-3 sigma window to locate the `surface_level` crossing by
linear interpolation. Point normals come from the analytic density gradient,
colors from the rendered RGB. The pooled cloud is split into foreground /
background boxes around the camera centers, Poisson-reconstructed per split
(open3d), density-filtered, quadric-decimated to the target vertex count,
cleaned and merged.

Works best on a `--representation sugar` checkpoint (surface-aligned, binarized
opacities), but runs on any 3dgs checkpoint (SuGaR's use_vanilla_3dgs mode) with
lower mesh quality.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .base import detect_representation, register_mesh, save_mesh
from ..console import info, warn


SUGAR_DECIMATION_DEFAULT = 200_000


@register_mesh("sugar")
@torch.no_grad()
def extract_sugar(
    result_dir: Path,
    scene_dir: Path,
    surface_level: float = 0.3,
    decimation_target: int | None = None,
    poisson_depth: int = 10,
    vertices_density_quantile: float = 0.1,
    n_total_points: int = 10_000_000,
    knn_to_track: int = 16,
    n_points_in_range: int = 21,
    range_size: float = 3.0,
    n_points_per_pass: int = 2_000_000,
    prune_opacity_below: float = 0.5,
    alpha_threshold: float = 0.5,
    fg_bbox_factor: float = 1.0,
    bg_bbox_factor: float = 4.0,
    **_,
) -> Path:
    import open3d as o3d
    from gsplat.rendering import rasterization
    from pykdtree.kdtree import KDTree

    # the CLI's --vertices is shared with the TSDF methods, where it defaults to off;
    # sugar's Poisson meshes always need decimating, so it keeps its own default here
    if decimation_target is None:
        decimation_target = SUGAR_DECIMATION_DEFAULT

    from ..train.gsplat_training.sugar_utils import (
        compute_density,
        compute_density_gradient,
        get_inv_scaled_rotation,
        quaternion_apply,
        quaternion_invert,
    )
    from ._render import (
        build_train_cameras,
        find_checkpoint,
        load_splats,
        unpack_splats,
    )

    rep = detect_representation(result_dir)
    if rep != "sugar":
        warn(f"sugar mesh extraction on a {rep} model - works, but geometry is "
             f"much cleaner after `train --representation sugar`.")

    ckpt_path = find_checkpoint(result_dir)
    splats = load_splats(ckpt_path)
    means, quats, scales, opacities, colors = unpack_splats(splats)
    device = means.device

    # Prune low-opacity gaussians (coarse_mesh.py L199-200); after SuGaR's
    # entropy phase opacities are near-binary so this removes the fluff.
    keep = opacities >= prune_opacity_below
    means, quats, scales, opacities, colors = (
        means[keep], quats[keep], scales[keep], opacities[keep], colors[keep]
    )
    quats = F.normalize(quats, dim=-1)
    info(f"{ckpt_path.name}: {int(keep.sum())}/{len(keep)} gaussians after "
         f"opacity >= {prune_opacity_below} prune")

    inv_scaled_rotation = get_inv_scaled_rotation(quats, scales)
    kdtree = KDTree(means.cpu().numpy().astype(np.float32))

    def knn_query(x: torch.Tensor) -> torch.Tensor:
        _, idx = kdtree.query(x.cpu().numpy().astype(np.float32), k=knn_to_track)
        return torch.from_numpy(idx.astype(np.int64)).to(device)

    dataset = build_train_cameras(scene_dir, ckpt_path=ckpt_path)
    # SuGaR's get_cameras_spatial_extent == max camera distance from the camera
    # centroid, which the colmap Parser already computes as scene_scale.
    camtoworlds = torch.from_numpy(dataset.parser.camtoworlds).float().to(device)
    cam_centers = camtoworlds[:, :3, 3]
    cam_center_mean = cam_centers.mean(dim=0)
    spatial_extent = float(dataset.parser.scene_scale)

    n_pts_per_frame = n_total_points // len(dataset) + 1
    all_points = torch.zeros(0, 3, device=device)
    all_colors = torch.zeros(0, 3, device=device)
    all_normals = torch.zeros(0, 3, device=device)

    for item in tqdm(dataset, desc="Level-set sampling"):
        c2w = item["camtoworld"].to(device)  # [4, 4]
        K = item["K"].to(device)  # [3, 3]
        H, W = int(item["image"].shape[0]), int(item["image"].shape[1])
        cam_pos = c2w[:3, 3]

        # RGB + expected depth + alpha in one pass (sh_degree=0 like SuGaR).
        renders, alphas, _ = rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=colors, sh_degree=0,
            viewmats=torch.linalg.inv(c2w)[None], Ks=K[None],
            width=W, height=H, near_plane=0.01, far_plane=1e10,
            packed=False, render_mode="RGB+ED",
        )
        rgb = renders[0, ..., 0:3].clamp(0.0, 1.0)  # [H, W, 3]
        depth = renders[0, ..., 3]  # [H, W]
        alpha = alphas[0, ..., 0]  # [H, W]

        # Valid pixels: confidently rendered (ED depth is noisy at low alpha).
        valid = (alpha > alpha_threshold) & (depth > 0)
        valid_idx = valid.reshape(-1).nonzero(as_tuple=True)[0]
        if valid_idx.numel() == 0:
            continue
        # 2x oversampling is safe against pixels that miss the level set
        # (coarse_mesh.py L278).
        pick = torch.randperm(valid_idx.numel(), device=device)[: 2 * n_pts_per_frame]
        pix = valid_idx[pick]

        # Backproject with the pinhole K (replaces SuGaR's NDC unproject).
        px = (pix % W).float()
        py = torch.div(pix, W, rounding_mode="floor").float()
        d = depth.reshape(-1)[pix]
        pix_h = torch.stack([px, py, torch.ones_like(px)], dim=-1)  # [M, 3]
        p_cam = d[:, None] * (pix_h @ torch.linalg.inv(K).T)
        world_points = p_cam @ c2w[:3, :3].T + cam_pos  # [M, 3]

        closest_idx = knn_query(world_points)  # [M, k]

        # Per-gaussian std along the view direction (sugar_model.py L2011-2013).
        gaussian_to_camera = F.normalize(cam_pos - means, dim=-1)
        gaussian_std = (
            scales * quaternion_apply(quaternion_invert(quats), gaussian_to_camera)
        ).norm(dim=-1)
        points_stds = gaussian_std[closest_idx[:, 0]]  # [M]

        # Sample the density along each ray inside +-range_size stds.
        t_range = torch.linspace(-range_size, range_size, n_points_in_range,
                                 device=device).view(1, -1)  # [1, R]
        t_range = t_range * points_stds[:, None]  # [M, R]
        ray_dir = F.normalize(world_points - cam_pos, dim=-1)  # [M, 3]
        samples = (
            world_points[:, None, :] + t_range[..., None] * ray_dir[:, None, :]
        ).reshape(-1, 3)  # [M*R, 3]
        samples_closest_idx = (
            closest_idx[:, None, :]
            .expand(-1, n_points_in_range, -1)
            .reshape(-1, knn_to_track)
        )

        densities = torch.zeros(len(samples), device=device)
        for i in range(0, len(samples), n_points_per_pass):
            j = min(len(samples), i + n_points_per_pass)
            densities[i:j] = compute_density(
                samples[i:j], samples_closest_idx[i:j], means,
                inv_scaled_rotation, opacities, saturate=True,
            )
        densities = densities.reshape(-1, n_points_in_range)  # [M, R]

        # First crossing of the level set, refined by linear interpolation
        # (sugar_model.py L2054-2081).
        above_level = densities > surface_level
        under_level = densities < surface_level
        _, first_above = above_level.max(dim=-1, keepdim=True)  # [M, 1]
        empty = ~under_level[:, 0] | (first_above[:, 0] == 0)
        if (~empty).sum() == 0:
            continue

        v_dens = densities[~empty]
        v_range = t_range[~empty]
        v_first = first_above[~empty]
        value_above = v_dens.gather(dim=-1, index=v_first).view(-1)
        value_before = v_dens.gather(dim=-1, index=v_first - 1).view(-1)
        t_above = v_range.gather(dim=-1, index=v_first).view(-1)
        t_before = v_range.gather(dim=-1, index=v_first - 1).view(-1)
        intersection_t = (
            (surface_level - value_before) / (value_above - value_before)
        ) * (t_above - t_before) + t_before
        pts = world_points[~empty] + intersection_t[:, None] * ray_dir[~empty]

        grad = compute_density_gradient(
            pts, closest_idx[~empty], means, inv_scaled_rotation, opacities
        )
        nrm = -F.normalize(grad, dim=-1)
        cols = rgb.reshape(-1, 3)[pix[~empty]]

        keep_idx = torch.randperm(len(pts), device=device)[:n_pts_per_frame]
        all_points = torch.cat([all_points, pts[keep_idx]], dim=0)
        all_colors = torch.cat([all_colors, cols[keep_idx]], dim=0)
        all_normals = torch.cat([all_normals, nrm[keep_idx]], dim=0)

    info(f"Level-set cloud: {len(all_points)} points at level {surface_level}")
    if len(all_points) == 0:
        raise SystemExit("No level-set points found - is the checkpoint trained?")

    # Foreground/background split around the camera centroid (coarse_mesh.py
    # L340-370 with center_bbox; the Parser-normalized world is roughly
    # camera-centered already, but centering explicitly is free).
    rel = all_points - cam_center_mean
    fg_mask = (rel.abs() < fg_bbox_factor * spatial_extent).all(dim=-1)
    bg_mask = (rel.abs().max(dim=-1)[0] < bg_bbox_factor * spatial_extent) & ~fg_mask

    def poisson_split(mask: torch.Tensor, tag: str):
        pts = all_points[mask]
        if pts.shape[0] == 0:
            warn(f"{tag} split is empty; skipping.")
            return None
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.double().cpu().numpy())
        pcd.colors = o3d.utility.Vector3dVector(all_colors[mask].double().cpu().numpy())
        pcd.normals = o3d.utility.Vector3dVector(all_normals[mask].double().cpu().numpy())
        _, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=20.0)
        pcd = pcd.select_by_index(ind)
        info(f"{tag}: Poisson over {len(pcd.points)} points (depth={poisson_depth})")
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=poisson_depth
        )
        if vertices_density_quantile > 0.0:
            densities = np.asarray(densities)
            mesh.remove_vertices_by_mask(
                densities < np.quantile(densities, vertices_density_quantile)
            )
        mesh = mesh.simplify_quadric_decimation(decimation_target)
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()
        return mesh

    fg_mesh = poisson_split(fg_mask, "foreground")
    bg_mesh = poisson_split(bg_mask, "background")
    if fg_mesh is not None and bg_mesh is not None:
        merged = fg_mesh + bg_mesh
    elif fg_mesh is not None:
        merged = fg_mesh
    elif bg_mesh is not None:
        merged = bg_mesh
    else:
        raise SystemExit("Both foreground and background splits were empty.")
    merged.compute_vertex_normals()

    out = result_dir / "mesh" / (
        f"sugar_level{surface_level}_decim{decimation_target}.obj"
    )
    save_mesh(merged, out)
    # obj drops vertex colors; keep a colored ply sibling for inspection.
    save_mesh(merged, out.with_suffix(".ply"))
    return out
