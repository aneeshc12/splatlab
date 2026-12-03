"""Mesh-extraction registry + shared open3d TSDF fusion helpers.

Add a new method by decorating a function with ``@register_mesh("name")``; it then
becomes available via ``splatlab mesh --method name`` with no trainer changes.

The default methods (``tsdf2dgs``, ``depth_tsdf``) use the canonical 2D-Gaussian-Splatting
mesh recipe: render depth (+ normals) per training view and fuse them into an open3d
``ScalableTSDFVolume`` (gsplat itself ships no mesh code; this mirrors the official
2d-gaussian-splatting `GaussianExtractor`).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Callable, Dict

import numpy as np

from ..console import info, ok, stage, summary, track

MESH_REGISTRY: Dict[str, Callable] = {}


def register_mesh(name: str):
    def deco(fn: Callable):
        MESH_REGISTRY[name] = fn
        return fn

    return deco


def detect_representation(result_dir: Path) -> str:
    """Best-effort guess of the representation a result dir was trained with."""
    name = result_dir.name.lower()
    if "sugar" in name:
        return "sugar"
    if "2dgs" in name:
        return "2dgs"
    if "3dgs" in name:
        return "3dgs"
    cfg = result_dir / "cfg.yml"
    if cfg.exists():
        cfg_text = cfg.read_text().lower()
        # The sugar trainer's cfg dump carries its phase fields.
        if "entropy_start_iter" in cfg_text:
            return "sugar"
        if "2dgs" in cfg_text:
            return "2dgs"
    return "3dgs"


def new_tsdf_volume(voxel_size: float, sdf_trunc_voxels: float = 4.0):
    """Open3D TSDF volume with the truncation band given in voxels.

    `sdf_trunc` is the half-width of the band around a surface in which signed values
    are written, and it decides the thinnest structure that can survive fusion: a front
    face writes its band and the back face writes the opposite sign, so anything thinner
    than about `2 * sdf_trunc` cancels out and marching cubes emits nothing there. Not
    smoothed away -- gone.

    The band is parameterized in voxels (KinectFusion's convention) rather than metres so
    it keeps its meaning when `voxel_size` changes. 4.0 is the usual default and is what
    the 2DGS reference uses; drop it toward ~1.5 to keep railings, wires and other thin
    geometry, at the cost of a noisier surface. Below ~1 voxel rays start stepping over
    the band entirely and the surface breaks up into holes.
    """
    import open3d as o3d

    return o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=sdf_trunc_voxels * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )


def integrate_view(volume, rgb_np, depth_np, K, c2w, max_depth: float) -> None:
    """Integrate one RGB-D view into the TSDF volume (open3d world = camera-to-world).

    NOTE (future improvement, not implemented): the reference 2DGS extractor masks
    background by zeroing depth where the rendered alpha < 0.5 before fusion. We already
    render alpha (see `_render.render_views`); wiring it here would suppress sky/empty
    regions and further clean the mesh. Deferred per scope.
    """
    import open3d as o3d

    H, W = depth_np.shape
    d = depth_np.copy()
    d[d > max_depth] = 0.0
    # open3d extrinsic is world->camera
    extrinsic = np.linalg.inv(c2w)
    color = o3d.geometry.Image(np.ascontiguousarray(rgb_np))
    # Float depth with depth_scale=1.0 (official 2DGS convention): no uint16-millimeter
    # quantization, so no ~65 m range cap and no 1 mm precision loss into the TSDF volume.
    depth = o3d.geometry.Image(np.ascontiguousarray(d.astype(np.float32)))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color, depth, depth_scale=1.0, depth_trunc=max_depth,
        convert_rgb_to_intensity=False,
    )
    intr = o3d.camera.PinholeCameraIntrinsic(
        W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    )
    volume.integrate(rgbd, intr, extrinsic)


def clean_mesh(mesh, cluster_to_keep: int = 1000, copy_input: bool = False):
    """Keep the largest `cluster_to_keep` connected triangle clusters (floor 50 tris).

    Port of 2d-gaussian-splatting's `post_process_mesh`. Keeping the K biggest components
    is more robust across scenes than an absolute "drop clusters < N triangles" threshold,
    which is scene-scale dependent. The cutoff is the triangle count of the K-th largest
    cluster, floored at 50 to always discard tiny floaters.

    Operates in place by default: every caller discards the input immediately, and at
    fine voxel sizes the mesh is large enough that duplicating it can be the allocation
    that exhausts memory, right at the end of an expensive fusion. Pass
    `copy_input=True` if you need the original preserved.
    """
    import open3d as o3d

    out = copy.deepcopy(mesh) if copy_input else mesh
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug):
        tri_clusters, cluster_n_tris, _ = out.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if cluster_n_tris.size == 0:
        return out

    k = min(cluster_to_keep, cluster_n_tris.size)
    n_cluster = np.sort(cluster_n_tris)[-k]   # size of the K-th largest cluster
    n_cluster = max(int(n_cluster), 50)
    out.remove_triangles_by_mask(cluster_n_tris[tri_clusters] < n_cluster)
    out.remove_unreferenced_vertices()
    out.remove_degenerate_triangles()
    return out


def decimate_mesh(mesh, target_triangles: int):
    """Quadric-decimate to `target_triangles`, then drop what decimation leaves behind.

    Runs after `clean_mesh`, so the triangle budget is spent on surviving surface rather
    than on floaters that were about to be culled. A target at or above the current
    count is a no-op. Normals are recomputed: the fused ones belong to the old vertices.
    """
    n_before = len(mesh.triangles)
    if target_triangles >= n_before:
        info(f"decimation: {n_before:,} triangles already <= target "
             f"{target_triangles:,}; left as is")
        return mesh
    mesh = mesh.simplify_quadric_decimation(int(target_triangles))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    info(f"decimation: {n_before:,} -> {len(mesh.triangles):,} triangles, "
         f"{len(mesh.vertices):,} vertices")
    return mesh


def tsdf_output_path(result_dir: Path, method: str, decimation_target) -> Path:
    """`collision_<method>.obj`, or `collision_<method>_decim<N>.obj` when decimated.

    Distinct names so a decimated run never overwrites the full-resolution mesh --
    terrain labels are tied to one exact mesh file. Both still match export's
    `collision_*.obj` default (newest wins).
    """
    suffix = f"_decim{int(decimation_target)}" if decimation_target else ""
    return result_dir / "mesh" / f"collision_{method}{suffix}.obj"


def save_mesh(mesh, out_path: Path) -> Path:
    import open3d as o3d

    out_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out_path), mesh)
    return out_path


def extract_mesh(
    result_dir: str | Path,
    method: str = "tsdf2dgs",
    voxel_size: float = 0.05,
    scene_dir: str | Path | None = None,
    max_depth: float = 999.0,
    **kwargs,
) -> Path:
    """Dispatch to a registered mesh extractor. Returns the written mesh path.

    `result_dir` is a gsplat training output dir. `scene_dir` (with sparse/0) defaults
    to `result_dir.parent` (matches the pipeline's `SCENE/recon_<rep>` layout).
    """
    # ensure built-in methods are registered
    from . import tsdf2dgs as _t2  # noqa: F401
    from . import depth_tsdf as _dt  # noqa: F401
    from . import sugar as _sg  # noqa: F401

    result_dir = Path(result_dir)
    if scene_dir is None:
        scene_dir = result_dir.parent
    if method not in MESH_REGISTRY:
        raise SystemExit(f"unknown mesh method {method!r}; have {list(MESH_REGISTRY)}")

    with stage("Mesh", f"{method} (voxel={voxel_size})"):
        out = MESH_REGISTRY[method](
            result_dir=result_dir, scene_dir=Path(scene_dir),
            voxel_size=voxel_size, max_depth=max_depth, **kwargs,
        )
        summary("Mesh extracted", {"method": method, "out": out})
    ok(f"Collision mesh at {out}")
    return out
