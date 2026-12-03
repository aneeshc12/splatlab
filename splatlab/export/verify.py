"""Offline validation of an assembled splat_env asset (no IsaacSim required).

This catches structural mistakes -- wrong prim types, unresolvable asset paths, broken
mesh indices, missing collider APIs -- before anything is shipped to the container.

It cannot catch rendering failures. `OmniNuRecFieldAsset` has no schema in usd-core, so
every NuRec attribute is a `custom` opinion and a misspelled field name would round-trip
happily and then render nothing. That is what `--reference` is for: diffing attribute
names against an asset known to work in IsaacSim.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EXPECTED_TYPES = {
    "/splat_env": "Xform",
    "/splat_env/gauss": "Xform",
    "/splat_env/gauss/gauss": "Volume",
    "/splat_env/gauss/gauss/density_field": "OmniNuRecFieldAsset",
    "/splat_env/gauss/gauss/emissive_color_field": "OmniNuRecFieldAsset",
}
MESH_PATH = "/splat_env/mesh/mesh"


def _nurec_attr_names(stage, path: str) -> set[str]:
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return set()
    return {a.GetName() for a in prim.GetAttributes()}


def _check_collider(prim, label: str, bad) -> None:
    applied = set(prim.GetAppliedSchemas())
    for schema in ("PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"):
        if schema not in applied:
            bad(f"{label} is missing {schema}")
    approx = prim.GetAttribute("physics:approximation").Get()
    if approx != "none":
        bad(f"{label}: physics:approximation is {approx!r}, expected 'none'")
    if prim.GetAttribute("physics:collisionEnabled").Get() is not True:
        bad(f"{label}: physics:collisionEnabled is not True")


def _verify_terrain(stage, bad) -> None:
    """Checks for the split terrain layout `terrain.author_terrain` writes. Skipped when
    the asset has no `/splat_env/materials` scope (exported without terrain labels).

    The pieces are held to the reference mesh face by face: each piece's triangles must
    be exactly the reference triangles its `source_face` names, and those must cover
    every reference face once -- so a piece cannot drift, overlap or leave a hole.
    """
    from pxr import UsdGeom, UsdPhysics, UsdShade

    from .terrain import (
        COMBINE_ATTR, FRICTION_COMBINE_MODE, INDEX_ATTR, JSON_ATTR, MATERIALS_SCOPE,
        PHYSICS_PURPOSE, PRIMVAR_NAME, SOURCE_FACE_PRIMVAR, TERRAIN_GROUP,
    )

    scope_path = f"/splat_env/{MATERIALS_SCOPE}"
    scope = stage.GetPrimAtPath(scope_path)
    if not scope or not scope.IsValid():
        return
    if scope.GetTypeName() != "Scope":
        bad(f"{scope_path} is {scope.GetTypeName()!r}, expected 'Scope'")
    if not scope.GetAttribute(JSON_ATTR).Get():
        bad(f"{scope_path} is missing the embedded {JSON_ATTR}")

    ref = stage.GetPrimAtPath(MESH_PATH)
    if not ref or not ref.IsValid():
        bad("terrain materials present but no reference mesh")
        return
    # multi-material triangle meshes lose their collision on GPU PhysX
    if ref.HasAPI(UsdPhysics.CollisionAPI):
        bad(f"{MESH_PATH} still collides; with terrain materials only the pieces may")
    if UsdShade.MaterialBindingAPI(ref).GetMaterialBindSubsets():
        bad(f"{MESH_PATH} has materialBind GeomSubsets (the GPU-incompatible layout)")
    ref_mesh = UsdGeom.Mesh(ref)
    ref_points = np.array(ref_mesh.GetPointsAttr().Get())
    ref_tris = np.array(ref_mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    ref_xf = ref.GetAttribute("xformOp:transform").Get()
    n_faces = len(ref_tris)

    labels = UsdGeom.PrimvarsAPI(ref).GetPrimvar(PRIMVAR_NAME)
    labels = np.array(labels.Get() or [], dtype=np.int64) if labels else None
    if labels is None or len(labels) != n_faces:
        bad(f"{MESH_PATH}: primvars:{PRIMVAR_NAME} missing or not one per face")
        labels = None

    group = stage.GetPrimAtPath(ref.GetParent().GetPath().AppendChild(TERRAIN_GROUP))
    pieces = [c for c in group.GetChildren()] if group else []
    if not pieces:
        bad(f"terrain materials present but no collision meshes under .../{TERRAIN_GROUP}")
        return

    covered = np.zeros(n_faces, dtype=np.int64)
    bound = set()
    for piece in pieces:
        path = piece.GetPath()
        if piece.GetTypeName() != "Mesh":
            bad(f"{path} is {piece.GetTypeName()!r}, expected 'Mesh'")
            continue
        _check_collider(piece, str(path), bad)
        if piece.GetAttribute("xformOp:transform").Get() != ref_xf:
            bad(f"{path}: transform differs from {MESH_PATH}; collider would be misplaced")
        index = piece.GetAttribute(INDEX_ATTR).Get()

        src = UsdGeom.PrimvarsAPI(piece).GetPrimvar(SOURCE_FACE_PRIMVAR)
        src = np.array(src.Get() or [], dtype=np.int64) if src else np.empty(0, np.int64)
        mesh = UsdGeom.Mesh(piece)
        pts = np.array(mesh.GetPointsAttr().Get())
        tris = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if len(src) != len(tris) or (len(src) and (src.min() < 0 or src.max() >= n_faces)):
            bad(f"{path}: primvars:{SOURCE_FACE_PRIMVAR} missing, wrong length or out of range")
        else:
            covered[src] += 1
            if not np.array_equal(pts[tris], ref_points[ref_tris[src]]):
                bad(f"{path}: triangles differ from the reference faces they claim to be")
            if labels is not None and index is not None and np.any(labels[src] != index):
                bad(f"{path}: carries faces whose {PRIMVAR_NAME} is not {index}")

        api = UsdShade.MaterialBindingAPI(piece)
        material = api.GetDirectBinding(materialPurpose=PHYSICS_PURPOSE).GetMaterial()
        if not material:
            bad(f"{path}: no physics-purpose material binding")
            continue
        # IsaacSim does not treat a physics-only binding as an assigned material
        visual = api.GetDirectBinding().GetMaterial()
        if not visual or visual.GetPath() != material.GetPath():
            bad(f"{path}: all-purpose binding is "
                f"{visual.GetPath() if visual else None}, expected {material.GetPath()}")
        mp = material.GetPrim()
        bound.add(mp.GetPath())
        if not str(mp.GetPath()).startswith(scope_path + "/"):
            bad(f"{path}: bound to {mp.GetPath()}, outside {scope_path}")
        # GetAppliedSchemas() lists only schemas usd-core has registered, and
        # PhysxMaterialAPI ships with IsaacSim, not usd-core -- read the authored list
        listop = mp.GetMetadata("apiSchemas")
        applied = set(listop.GetAddedOrExplicitItems()) if listop else set()
        for schema in ("PhysicsMaterialAPI", "PhysxMaterialAPI"):
            if schema not in applied:
                bad(f"{mp.GetPath()}: missing {schema}")
        for attr in ("physics:staticFriction", "physics:dynamicFriction"):
            value = mp.GetAttribute(attr).Get()
            if value is None or not np.isfinite(value) or value < 0:
                bad(f"{mp.GetPath()}: {attr} is {value!r}")
        mode = mp.GetAttribute(COMBINE_ATTR).Get()
        if mode != FRICTION_COMBINE_MODE:
            bad(f"{mp.GetPath()}: {COMBINE_ATTR} is {mode!r}, expected {FRICTION_COMBINE_MODE!r}")
        if mp.GetAttribute(INDEX_ATTR).Get() != index:
            bad(f"{mp.GetPath()}: {INDEX_ATTR} does not match its mesh {path}")
        for render_context in ("mdl", ""):
            source = material.GetSurfaceOutput(render_context)
            if not source or not source.HasConnectedSource():
                label = f"outputs:{render_context}:surface" if render_context else "outputs:surface"
                bad(f"{mp.GetPath()}: {label} is not connected to a shader")

    if np.any(covered != 1):
        bad(f"collision pieces do not partition {MESH_PATH}: "
            f"{int((covered == 0).sum())} faces uncovered, {int((covered > 1).sum())} duplicated")
    for child in scope.GetChildren():
        if child.GetPath() not in bound:
            bad(f"{child.GetPath()} is not bound by any collision mesh")


def verify_splat_env(
    usd_path: str | Path, reference: str | Path | None = None, strict: bool = True
) -> list[str]:
    """Return a list of problems (empty == clean). Raises SystemExit when `strict`."""
    from pxr import Usd, UsdGeom

    usd_path = Path(usd_path)
    problems: list[str] = []

    def bad(msg: str) -> None:
        problems.append(msg)

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SystemExit(f"{usd_path}: could not open as a USD stage")

    # --- stage metadata + flatness -------------------------------------------------
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        bad(f"stage up-axis is {UsdGeom.GetStageUpAxis(stage)}, expected Z")
    if abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9:
        bad(f"metersPerUnit is {UsdGeom.GetStageMetersPerUnit(stage)}, expected 1.0")
    default_prim = stage.GetDefaultPrim()
    if not default_prim or default_prim.GetPath().pathString != "/splat_env":
        bad(f"defaultPrim is {default_prim.GetPath() if default_prim else None}, expected /splat_env")
    if stage.GetRootLayer().subLayerPaths:
        bad("stage has sublayers; asset is not self-contained")

    # --- prim tree + types ---------------------------------------------------------
    for path, type_name in EXPECTED_TYPES.items():
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            bad(f"missing prim {path}")
        elif prim.GetTypeName() != type_name:
            bad(f"{path} is {prim.GetTypeName()!r}, expected {type_name!r}")

    # --- NuRec attributes ----------------------------------------------------------
    vol = stage.GetPrimAtPath("/splat_env/gauss/gauss")
    if vol and vol.IsValid():
        if vol.GetAttribute("omni:nurec:isNuRecVolume").Get() is not True:
            bad("omni:nurec:isNuRecVolume is not True")
        if vol.GetAttribute("omni:nurec:useProxyTransform").Get() is not False:
            bad("omni:nurec:useProxyTransform is not False")
        lo = vol.GetAttribute("omni:nurec:crop:minBounds").Get()
        hi = vol.GetAttribute("omni:nurec:crop:maxBounds").Get()
        if lo is None or hi is None:
            bad("crop bounds missing")
        elif not all(a < b for a, b in zip(lo, hi)):
            bad(f"crop minBounds {tuple(lo)} not strictly below maxBounds {tuple(hi)}")
        for rel_name in ("field:density", "field:emissiveColor"):
            rel = vol.GetRelationship(rel_name)
            targets = rel.GetTargets() if rel else []
            if not targets or not stage.GetPrimAtPath(targets[0]).IsValid():
                bad(f"{rel_name} does not resolve to a prim")

    # --- asset paths: relative AND resolvable --------------------------------------
    for field in ("density_field", "emissive_color_field"):
        prim = stage.GetPrimAtPath(f"/splat_env/gauss/gauss/{field}")
        if not prim or not prim.IsValid():
            continue
        asset = prim.GetAttribute("filePath").Get()
        if asset is None:
            bad(f"{field}: filePath missing")
            continue
        if asset.path.startswith("/"):
            bad(f"{field}: filePath {asset.path!r} is absolute; asset will not survive a move")
        resolved = asset.resolvedPath
        if not resolved or not Path(resolved).exists():
            bad(f"{field}: filePath {asset.path!r} does not resolve next to the usd")
        elif Path(resolved).stat().st_size < 1000:
            bad(f"{field}: .nurec is suspiciously small ({Path(resolved).stat().st_size} B)")

    # --- mesh ----------------------------------------------------------------------
    mesh_prim = stage.GetPrimAtPath(MESH_PATH)
    if mesh_prim and mesh_prim.IsValid():
        if mesh_prim.GetTypeName() != "Mesh":
            bad(f"{MESH_PATH} is {mesh_prim.GetTypeName()!r}, expected 'Mesh'")
        mesh = UsdGeom.Mesh(mesh_prim)
        pts = mesh.GetPointsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        cnt = mesh.GetFaceVertexCountsAttr().Get()
        if not pts or not idx or not cnt:
            bad("mesh is missing points/indices/counts")
        else:
            pts_np, idx_np, cnt_np = np.array(pts), np.array(idx), np.array(cnt)
            if not np.all(cnt_np == 3):
                bad("mesh has non-triangular faces")
            if len(cnt_np) * 3 != len(idx_np):
                bad(f"faceVertexCounts ({len(cnt_np)}*3) != faceVertexIndices ({len(idx_np)})")
            if idx_np.min() < 0 or idx_np.max() >= len(pts_np):
                bad(f"mesh indices out of range [0, {len(pts_np)})")
            ext = mesh.GetExtentAttr().Get()
            if ext is None:
                bad("mesh extent missing")
            elif not np.allclose(np.array(ext), np.stack([pts_np.min(0), pts_np.max(0)]), atol=1e-3):
                bad("mesh extent does not match its points")

        # with terrain materials the collision lives in the per-material pieces and this
        # mesh is reference geometry; _verify_terrain checks both sides of that
        if not stage.GetPrimAtPath("/splat_env/materials"):
            _check_collider(mesh_prim, "mesh", bad)

    _verify_terrain(stage, bad)

    # A static environment should carry no rigid bodies.
    for prim in stage.TraverseAll():
        if "PhysicsRigidBodyAPI" in prim.GetAppliedSchemas():
            bad(f"unexpected PhysicsRigidBodyAPI on {prim.GetPath()}")

    # --- diff NuRec attribute names against a known-good asset ---------------------
    if reference:
        ref_stage = Usd.Stage.Open(str(reference))
        if ref_stage is None:
            bad(f"could not open reference {reference}")
        else:
            ref_vol = next(
                (p for p in ref_stage.TraverseAll() if p.GetTypeName() == "Volume"), None
            )
            if ref_vol is None:
                bad(f"reference {reference} has no Volume prim to compare against")
            else:
                ours = _nurec_attr_names(stage, "/splat_env/gauss/gauss")
                theirs = {a.GetName() for a in ref_vol.GetAttributes()}
                missing = {a for a in theirs - ours if a.startswith("omni:nurec")}
                if missing:
                    bad(f"Volume is missing NuRec attributes present in the reference: "
                        f"{sorted(missing)}")

    if strict and problems:
        raise SystemExit(
            f"{usd_path}: {len(problems)} verification problem(s):\n  - "
            + "\n  - ".join(problems)
        )
    return problems
