"""Assemble the IsaacSim asset: NuRec splat + collision mesh -> one flattened USD.

Output is a directory that moves as a unit::

    <out_dir>/<name>.usd      flattened; mesh arrays inlined, no external references
    <out_dir>/<name>.nurec    gaussian blob, referenced as @./<name>.nurec@

The reference is RELATIVE, so the pair resolves identically wherever the folder is
mounted (e.g. on the host and inside a container). An absolute path would break as soon
as the folder moved. A `.usd`
cannot embed a binary blob, so the directory -- not a single file -- is the unit of
transport.

Prim structure::

    /splat_env                       Xform   defaultPrim; auto-level translate/orient/scale
    |-- gauss                        Xform
    |   `-- gauss                    Volume  xformOp:transform = CONV
    |       |-- density_field        OmniNuRecFieldAsset
    |       `-- emissive_color_field OmniNuRecFieldAsset
    `-- mesh                         Xform
        `-- mesh                     Mesh    xformOp:transform = CONV, collider, invisible

Both branches carry the same CONV, so the splat and its collider cannot desync; only
the root prim moves, which is what the auto-level writes to.
"""
from __future__ import annotations

from pathlib import Path

from ..console import info, ok, stage, summary, warn


def _default_mesh_for(splat: Path) -> Path | None:
    """Newest `mesh/collision_*.obj` beside the splat, if any.

    Checkpoints live in `<result>/ckpts/` and plys in `<result>/ply/`, so the mesh
    directory is two levels up in both cases -- letting `mesh` and `export` chain
    without retyping paths.
    """
    mesh_dir = splat.parent.parent / "mesh"
    candidates = sorted(mesh_dir.glob("collision_*.obj"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def _provenance_json(rec: dict | None, options: dict, **inputs) -> str:
    """The export's provenance record, its effective options and the sha256 of each
    input file, as JSON."""
    import hashlib
    import json

    from ..provenance import record

    rec = dict(rec) if rec is not None else record("export", command="export")
    hashes = {}
    for key, path in inputs.items():
        if path is None or not Path(path).is_file():
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        hashes[key] = {"path": str(Path(path).resolve()), "sha256": h.hexdigest()}
    rec["inputs"] = hashes
    rec["options"] = options
    return json.dumps(rec, sort_keys=True, default=str)


def export_scene(
    splat: str | Path,
    mesh_obj: str | Path | None = None,
    out: str | Path | None = None,
    usdz: str | Path | None = None,
    *,
    name: str | None = None,
    auto_level: bool = False,
    scale: float = 1.0,
    crop: str = "full",
    crop_percentile: float = 1.0,
    crop_pad: float = 0.5,
    decimate: int | None = None,
    source_up: str = "auto",
    visible_mesh: bool = False,
    usda: bool = False,
    force: bool = False,
    terrain_labels: str | Path | None = None,
    terrain_materials: str | Path | None = None,
    provenance: dict | None = None,
    root_orient: tuple[float, float, float, float] | None = None,
    root_translate: tuple[float, float, float] | None = None,
) -> Path:
    """Build the asset directory. `splat` is a gsplat checkpoint (.pt) or a 3DGS .ply.

    `terrain_labels` + `terrain_materials` (always together) add per-face physics
    materials to the collider; see `terrain.py`. `provenance` (a `provenance.record`;
    built here when omitted) is stamped, with the sha256 of every input file, into
    `customLayerData["splatlab"]` as a JSON string. `root_orient` (w, x, y, z) and
    `root_translate` set the root prim's orient / translate ops directly (with `scale`,
    the placement an asset was given by hand, e.g. metric scale + leveling); they
    replace auto-level, so the two are exclusive. Returns the written `.usd` path.
    """
    import numpy as np
    from pxr import Usd, UsdGeom

    from .align import (
        UP_CONFIDENCE_RATIO,
        author_root_transform,
        detect_source_up,
        frame_transform,
        level_transform,
    )
    from .collision import author_mesh, load_mesh_arrays, mesh_world_points
    from .nurec import author_gauss, crop_bounds, extract_nurec, read_gaussians, write_nurec
    from .terrain import author_terrain, check_pair, load_terrain, summary_rows
    from .verify import verify_splat_env

    check_pair(terrain_labels, terrain_materials)
    if auto_level and (root_orient is not None or root_translate is not None):
        raise SystemExit("--auto-level computes the root placement; it cannot be combined "
                         "with --root-orient / --root-translate")
    with_terrain = terrain_labels is not None
    if with_terrain and decimate:
        raise SystemExit("--decimate changes the faces the terrain labels index; decimate "
                         "at extraction (`mesh --vertices N`) and paint that mesh instead")

    splat = Path(splat)
    if not splat.exists():
        raise SystemExit(f"{splat} does not exist")

    name = name or splat.parent.parent.name
    out = Path(out) if out else splat.parent.parent / f"{name}.usd"
    if usda:
        out = out.with_suffix(".usda")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force:
        raise SystemExit(f"{out} exists; pass --force to overwrite")

    if mesh_obj is None:
        mesh_obj = _default_mesh_for(splat)
        if mesh_obj:
            info(f"using collision mesh {mesh_obj}")
    if with_terrain and mesh_obj is None:
        raise SystemExit("terrain materials need a collision mesh (--mesh-obj)")

    with stage("Assemble USD", f"{name} -> {out.parent}"):
        # 1. collision mesh, and the terrain labels checked against it. First, so a
        # label/mesh mismatch fails before the (large) .nurec is written.
        points = tris = terrain = None
        if mesh_obj is not None:
            points, tris = load_mesh_arrays(
                mesh_obj, decimate, allow_fallback=not with_terrain
            )
            if with_terrain:
                terrain = load_terrain(terrain_labels, terrain_materials, mesh_obj, len(tris))
        else:
            warn("no collision mesh - emitting a visual-only asset (nothing to collide with).")

        # 2. gaussians -> sibling .nurec
        nurec_path = out.with_suffix(".nurec")
        if usdz is not None:
            info(f"reusing gaussians from {Path(usdz).name}")
            extract_nurec(usdz, nurec_path)
            positions = None
        else:
            arrays = read_gaussians(splat)
            positions = arrays["positions"]
            info(f"{len(positions):,} gaussians, SH degree {arrays['n_active_features']}")
            write_nurec(arrays, nurec_path)

        # 3. source frame -> USD Z-up. Both branches get this same matrix, which is
        # what co-registers the splat with its collider.
        up_source = points if points is not None else positions
        if source_up != "auto":
            axis = {"x": 0, "y": 1, "z": 2}[source_up.lstrip("+-")[0]]
            up = np.zeros(3)
            up[axis] = -1.0 if source_up.startswith("-") else 1.0
            info(f"source up axis: {source_up} (forced)")
        elif up_source is None:
            up = np.array([0.0, 0.0, 1.0])
            warn("no geometry to detect the up axis from; assuming the frame is Z-up.")
        else:
            up, confidence = detect_source_up(up_source)
            if confidence < UP_CONFIDENCE_RATIO:
                warn(f"up-axis detection is unreliable (confidence {confidence:.2f} < "
                     f"{UP_CONFIDENCE_RATIO}); the scene is not floor-dominated. "
                     "Assuming Z-up; pass --source-up to override.")
                up = np.array([0.0, 0.0, 1.0])
            else:
                info(f"source up axis: {tuple(int(v) for v in up)} "
                     f"(detected, confidence {confidence:.1f})")
        frame = frame_transform(up)

        # 4. crop bounds + extent, in the gaussian frame
        if positions is None:
            # --usdz path: the blob's own AABB is unavailable without unpacking it, and
            # cropping is opt-in anyway, so fall back to the mesh box or a huge box.
            if crop != "full" and points is not None:
                lo, hi = crop_bounds(None, crop, crop_percentile, points, crop_pad)
            else:
                lo, hi = (-1e6, -1e6, -1e6), (1e6, 1e6, 1e6)
            extent = (lo, hi)
        else:
            lo, hi = crop_bounds(positions, crop, crop_percentile, points, crop_pad)
            extent = (positions.min(axis=0), positions.max(axis=0))
        if crop != "full":
            info(f"crop ({crop}): min {tuple(round(float(v), 2) for v in lo)} "
                 f"max {tuple(round(float(v), 2) for v in hi)}")

        # 5. author the stage
        usd_stage = Usd.Stage.CreateNew(str(out))
        UsdGeom.SetStageUpAxis(usd_stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(usd_stage, 1.0)
        root = UsdGeom.Xform.Define(usd_stage, "/splat_env")
        usd_stage.SetDefaultPrim(root.GetPrim())

        from .nurec import RENDER_SETTINGS

        usd_stage.SetMetadataByDictKey("customLayerData", "renderSettings", RENDER_SETTINGS)
        usd_stage.SetMetadataByDictKey(
            "customLayerData", "splatlab",
            _provenance_json(provenance, dict(
                name=name, auto_level=auto_level, scale=scale, crop=crop,
                crop_percentile=crop_percentile, crop_pad=crop_pad, decimate=decimate,
                source_up=source_up, detected_up=[float(v) for v in up],
                visible_mesh=visible_mesh,
                root_orient=None if root_orient is None else [float(v) for v in root_orient],
                root_translate=(None if root_translate is None
                                else [float(v) for v in root_translate]),
            ), splat=splat, mesh_obj=mesh_obj, usdz=usdz,
                             terrain_labels=terrain_labels,
                             terrain_materials=terrain_materials),
        )

        author_gauss(
            usd_stage, "/splat_env/gauss", f"./{nurec_path.name}", extent, (lo, hi), frame
        )
        if points is not None:
            # with terrain materials the full mesh stays as non-colliding reference
            # geometry and the collision moves to one mesh per material (terrain.py:
            # GPU PhysX drops multi-material triangle meshes)
            author_mesh(
                usd_stage, "/splat_env/mesh", points, tris, frame,
                visible=visible_mesh and terrain is None, collide=terrain is None,
            )
        if terrain is not None:
            author_terrain(
                usd_stage, "/splat_env", "/splat_env/mesh/mesh", terrain,
                points, tris, frame, visible=visible_mesh,
            )

        # 6. optional residual leveling on the root (splat and mesh move together).
        # OFF by default: it RANSAC-fits a dominant plane, which assumes the scene has
        # one, and these captures are often irregular terrain with no flat floor to
        # find. The frame transform above already puts the scene upright; this would
        # only take out residual tilt and drop the floor to z=0.
        if auto_level and points is not None:
            xf = level_transform(mesh_world_points(points, frame))
        else:
            if auto_level:
                warn("auto-level needs a collision mesh to find the floor; skipping.")
            xf = np.eye(4)
        author_root_transform(root.GetPrim(), xf, scale,
                              orient=root_orient, translate=root_translate)

        # The stage was authored entirely into the root layer, so it is already flat --
        # assert rather than calling Flatten(), which would deep-copy the mesh arrays.
        layer = usd_stage.GetRootLayer()
        assert not layer.subLayerPaths, "unexpected sublayers: asset would not be self-contained"
        layer.Save()

        problems = verify_splat_env(out, strict=False)
        if problems:
            for p in problems:
                warn(f"verify: {p}")
        summary("USD assembled", {
            "usd": out,
            "nurec": f"{nurec_path.name} ({nurec_path.stat().st_size / 1e6:.0f} MB)",
            "mesh": Path(mesh_obj).name if mesh_obj else "(none)",
            "crop": crop,
            "auto_level": auto_level,
            "verify": "clean" if not problems else f"{len(problems)} issue(s)",
            **(summary_rows(terrain) if terrain is not None else {"terrain": "(none)"}),
        })

    ok(f"asset at {out.parent}  (move {out.name} and {nurec_path.name} together)")
    return out
