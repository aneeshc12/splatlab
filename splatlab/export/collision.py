"""Collision mesh -> an inlined `UsdGeom.Mesh` with PhysX collider APIs.

The mesh is written into the stage as real point/index arrays rather than referenced
from the `.obj`. Two reasons: a reference would need the USD OBJ file-format plugin at
load time, and it would leave an external path to resolve -- the exported asset is
meant to move between machines and containers without rewriting anything.

The mesh carries the same CONV transform as the splat volume (see nurec.CONV), which
is what puts the two branches in the same frame automatically.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..console import info, warn
from .nurec import CONV

# Beyond this, PhysX triangle-mesh cooking gets slow enough to be worth flagging.
TRIANGLE_WARN_THRESHOLD = 5_000_000


def load_mesh_arrays(
    obj: str | Path, decimate_to: int | None = None, allow_fallback: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Read a triangle mesh into (points [V,3] float32, triangles [F,3] int32).

    open3d is already the mesh stack's dependency (`splatlab/mesh/*`), so it is the
    primary reader; trimesh is the fallback for anything it chokes on. Terrain labels
    index faces in open3d's (= file) order, so they pass `allow_fallback=False`: the
    fallback's processing may merge or reorder, and the labels would silently land on
    the wrong faces.
    """
    obj = Path(obj)
    try:
        import open3d as o3d

        mesh = o3d.io.read_triangle_mesh(str(obj))
        if decimate_to:
            mesh = mesh.simplify_quadric_decimation(int(decimate_to))
        points = np.asarray(mesh.vertices, dtype=np.float32)
        tris = np.asarray(mesh.triangles, dtype=np.int32)
    except Exception as exc:
        if not allow_fallback:
            raise SystemExit(f"open3d could not read {obj.name} ({exc}); terrain labels "
                             "need open3d's face order, so there is no fallback")
        warn(f"open3d could not read {obj.name} ({exc}); falling back to trimesh.")
        import trimesh

        tm = trimesh.load(str(obj), force="mesh")
        points = np.asarray(tm.vertices, dtype=np.float32)
        tris = np.asarray(tm.faces, dtype=np.int32)

    if len(points) == 0 or len(tris) == 0:
        raise SystemExit(f"{obj}: mesh has no geometry ({len(points)} verts, {len(tris)} tris)")
    if len(tris) > TRIANGLE_WARN_THRESHOLD:
        warn(f"{len(tris):,} triangles: PhysX cooking will be slow; consider --decimate.")
    info(f"collision mesh: {len(points):,} verts / {len(tris):,} tris from {obj.name}")
    return points, tris


def define_mesh(
    stage,
    path: str,
    points: np.ndarray,
    tris: np.ndarray,
    transform: np.ndarray | None = None,
    approximation: str = "none",
    visible: bool = False,
    collide: bool = True,
):
    """Define one `UsdGeom.Mesh` at `path` with inlined arrays and the frame transform.

    `collide` applies CollisionAPI + MeshCollisionAPI. `approximation="none"` means
    PhysX collides against the exact triangle mesh, which is what a static environment
    wants (convex decomposition is for movable objects). No RigidBodyAPI: the
    environment is scenery, not a body.
    """
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    prim = mesh.GetPrim()

    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32)))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(tris, np.int32).reshape(-1))
    )
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(tris), 3, dtype=np.int32))
    )
    # extent is in LOCAL space (pre-CONV), which is what USD expects.
    mesh.CreateExtentAttr(
        Vt.Vec3fArray.FromNumpy(
            np.stack([points.min(axis=0), points.max(axis=0)]).astype(np.float32)
        )
    )
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    if transform is None:
        transform = CONV
    mesh.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(transform, dtype=float).flatten()))
    if not visible:
        mesh.MakeInvisible()

    if collide:
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(approximation)
    return mesh


def author_mesh(
    stage,
    root_path: str,
    points: np.ndarray,
    tris: np.ndarray,
    transform: np.ndarray | None = None,
    approximation: str = "none",
    visible: bool = False,
    collide: bool = True,
) -> None:
    """Author `<root>/mesh` Xform -> `mesh` Mesh, a collider unless `collide=False`.

    The mesh is invisible by default -- it is a collision proxy, and the splat provides
    the visuals. Both hand-built reference assets do the same. With terrain materials
    the collision moves to per-material meshes (`terrain.py`) and this one is written
    with `collide=False` as the full-resolution reference geometry.
    """
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, root_path)
    define_mesh(
        stage, f"{root_path}/mesh", points, tris, transform,
        approximation=approximation, visible=visible, collide=collide,
    )


def mesh_world_points(points: np.ndarray, transform: np.ndarray | None = None) -> np.ndarray:
    """Mesh vertices pushed through the frame transform.

    That is the space the root Xform sits above, so it is what the residual
    ground-plane leveling must be fitted in.
    """
    if transform is None:
        transform = CONV
    return (np.c_[points, np.ones(len(points))] @ np.asarray(transform, dtype=float))[:, :3]
