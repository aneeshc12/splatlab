"""Terrain physics materials: painted face labels -> one collision mesh per material.

Input is the pair the viewer's terrain painter saves beside a mesh:
`<mesh>.terrain_labels.npy` (one terrain index per face, OBJ face order) and
`<mesh>.terrain_materials.json` (index -> name / friction / restitution record).

What gets authored::

    /splat_env
    |-- mesh                           Xform
    |   |-- mesh                       Mesh: full geometry, CONV, invisible, NOT a collider
    |   |   `-- primvars:terrain_index uniform int[], one per face
    |   `-- terrain                    Xform, the single parent of the collision meshes
    |       |-- <name>                 Mesh: that material's faces only, same CONV,
    |       |   `-- primvars:source_face   collider (approximation none), bound to
    |       `-- ...                        materials/<name> for both purposes
    `-- materials                      Scope, the single parent of every material
        |-- <name>                     Material + PhysicsMaterialAPI + PhysxMaterialAPI
        |   |-- Shader                 OmniPBR (MDL), diffuse = the viewer's colour
        |   `-- PreviewSurface         UsdPreviewSurface, same colour, for non-RTX viewers
        `-- ...

Why split, not GeomSubsets on one mesh: GPU PhysX (IsaacSim 6.1) silently DROPS the
collision of a multi-material triangle mesh -- one Mesh whose GeomSubsets bind
different physics materials. Bodies fall straight through with no warning; CPU PhysX
handles the same file correctly (measured with a Unitree G1 on a captured scene). One
collider per material has a single material per shape, which GPU PhysX supports.

`mesh/mesh` keeps its path and the full-resolution geometry so anything addressing it
(raycasters that need one mesh prim, face lookups via `terrain_index`) is unaffected;
it just stops colliding. Each piece carries `primvars:source_face`, the index of each of
its faces in `mesh/mesh`, so the split is exactly reversible and `verify` can prove the
pieces are the original faces, each exactly once.

Each material is bound twice on its mesh: all-purpose and purpose "physics". The
physics-purpose binding alone is not enough -- in the IsaacSim editor (2026-09-27) a
prim carrying only `material:binding:physics` showed no material assigned.

The friction combine mode is always "multiply". PhysX resolves two different combine
modes by priority (max > multiply > min > average), so this also wins against Isaac
Lab's default "average" on the robot side: the contact sees terrain_mu * robot_mu.
`PhysxMaterialAPI` has no schema in usd-core, so it is applied by name and its
attribute written with the type and variability the PhysX schema declares.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..console import info, warn

MATERIALS_SCOPE = "materials"
DEFAULT_FRICTION = 1.0
FRICTION_COMBINE_MODE = "multiply"
PHYSICS_PURPOSE = "physics"      # UsdShade has no token constant for it
TERRAIN_GROUP = "terrain"          # /splat_env/mesh/terrain
PRIMVAR_NAME = "terrain_index"
SOURCE_FACE_PRIMVAR = "source_face"
INDEX_ATTR = "splatlab:terrainIndex"
JSON_ATTR = "splatlab:terrainMaterials"
COMBINE_ATTR = "physxMaterial:frictionCombineMode"


@dataclass
class TerrainSpec:
    """Everything needed to author terrain materials, validated against one mesh."""

    labels: np.ndarray                          # (F,) int, face -> index
    materials: dict[int, dict]                  # used indices only, frictions resolved
    prim_names: dict[int, str]                  # index -> subset / material prim name
    source: dict                                # file names + hash, for the embedded JSON
    defaulted: dict[int, list[str]] = field(default_factory=dict)

    def counts(self) -> dict[int, int]:
        return {i: int((self.labels == i).sum()) for i in self.materials}


def check_pair(labels, materials) -> None:
    """The two files only make sense together; one without the other is an error."""
    if (labels is None) != (materials is None):
        given, missing = (
            ("--terrain-labels", "--terrain-materials") if labels is not None
            else ("--terrain-materials", "--terrain-labels")
        )
        raise SystemExit(f"{given} needs {missing}: terrain labels and materials are a pair")


def _prim_names(materials: dict[int, dict]) -> dict[int, str]:
    """Valid, unique prim names from the material names; the index breaks ties."""
    from pxr import Tf

    names, taken = {}, set()
    for index, record in materials.items():
        name = Tf.MakeValidIdentifier(record["name"])
        if name in taken:
            name = f"{name}_{index}"
        taken.add(name)
        names[index] = name
    return names


def _finite_nonneg(value, what: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"{what}: {value!r} is not a number")
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"{what}: {value!r} must be finite and >= 0")
    return value


def load_terrain(labels_path, materials_path, mesh_obj, n_faces: int) -> TerrainSpec:
    """Read and validate the pair against the collider mesh. Any mismatch is fatal.

    The labels index faces by position, so the only safe collider is the exact mesh
    that was painted: same face count, and -- when the JSON records it -- the same
    bytes (`mesh_sha256`). A missing friction becomes DEFAULT_FRICTION with a warning;
    an unauthored UsdPhysics friction would fall back to 0, i.e. ice.
    """
    from ..view.terrain_paint import TerrainLabels, file_sha256

    labels_path, materials_path, mesh_obj = map(Path, (labels_path, materials_path, mesh_obj))
    for path in (labels_path, materials_path):
        if not path.is_file():
            raise SystemExit(f"{path} does not exist")

    table = TerrainLabels(n_faces)
    try:
        table.load(labels_path)
        dropped = table.load_materials(materials_path)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"terrain: {exc}")
    if dropped:
        raise SystemExit(
            f"{materials_path.name} has invalid entries (export does not skip them):\n  - "
            + "\n  - ".join(dropped)
        )

    doc = json.loads(materials_path.read_text())
    sha = doc.get("mesh_sha256")
    if sha is not None:
        actual = file_sha256(mesh_obj)
        if actual != sha:
            raise SystemExit(
                f"{mesh_obj.name} is not the mesh these labels were painted on "
                f"(sha256 {actual[:12]}... != {sha[:12]}... recorded in {materials_path.name})"
            )
    else:
        warn(f"{materials_path.name} records no mesh_sha256 (saved before hashing); only "
             f"the face count ({n_faces:,}) ties it to {mesh_obj.name}. Re-save it from "
             "the viewer to pin the mesh.")
    if doc.get("mesh") and doc["mesh"] != mesh_obj.name:
        warn(f"{materials_path.name} was painted on {doc['mesh']!r}, exporting against "
             f"{mesh_obj.name!r} (same content, renamed?)")

    used = np.nonzero(table.counts())[0].tolist()
    full = table.material_table()
    materials, defaulted = {}, {}
    for index in used:
        record = dict(full[index])
        for key in ("static_friction", "dynamic_friction"):
            if record.get(key) is None:
                record[key] = DEFAULT_FRICTION
                defaulted.setdefault(index, []).append(key)
            else:
                record[key] = _finite_nonneg(record[key], f"index {index} {key}")
        if record.get("restitution") is not None:
            record["restitution"] = _finite_nonneg(record["restitution"], f"index {index} restitution")
        materials[index] = record
    for index, keys in defaulted.items():
        warn(f"terrain index {index} ({materials[index]['name']}): no {' / '.join(keys)} "
             f"-> {DEFAULT_FRICTION}")
    unused = sorted(set(full) - set(used))
    if unused:
        info(f"terrain: indices {unused} have no painted faces; no material authored")

    return TerrainSpec(
        labels=table.labels.astype(np.int32),
        materials=materials,
        prim_names=_prim_names(materials),
        source={
            "materials": materials_path.name,
            "face_labels": labels_path.name,
            "mesh": mesh_obj.name,
            "mesh_sha256": sha,
        },
        defaulted=defaulted,
    )


def author_terrain(
    stage, root_path: str, mesh_path: str, spec: TerrainSpec,
    points: np.ndarray, tris: np.ndarray, transform: np.ndarray, visible: bool = False,
) -> None:
    """Author the materials, one collision mesh per used material under
    `<mesh xform>/terrain`, the `terrain_index` primvar and the embedded JSON.

    `mesh_path` must already exist as the full, NON-colliding reference mesh
    (`collision.author_mesh(..., collide=False)`); the collision lives in the pieces.
    """
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    from .collision import define_mesh

    mesh_prim = stage.GetPrimAtPath(mesh_path)
    if not mesh_prim or not mesh_prim.IsValid():
        raise SystemExit(f"terrain: no mesh at {mesh_path}")
    if mesh_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise SystemExit(f"terrain: {mesh_path} must not collide; the pieces do")
    scope_path = f"{root_path}/{MATERIALS_SCOPE}"
    scope = UsdGeom.Scope.Define(stage, scope_path)
    group_path = f"{mesh_prim.GetParent().GetPath()}/{TERRAIN_GROUP}"
    UsdGeom.Xform.Define(stage, group_path)

    counts = spec.counts()
    resolved = {}
    for index, record in spec.materials.items():
        name = spec.prim_names[index]

        material = UsdShade.Material.Define(stage, f"{scope_path}/{name}")
        mat_prim = material.GetPrim()
        physics = UsdPhysics.MaterialAPI.Apply(mat_prim)
        physics.CreateStaticFrictionAttr().Set(float(record["static_friction"]))
        physics.CreateDynamicFrictionAttr().Set(float(record["dynamic_friction"]))
        if record.get("restitution") is not None:
            physics.CreateRestitutionAttr().Set(float(record["restitution"]))
        mat_prim.AddAppliedSchema("PhysxMaterialAPI")
        mat_prim.CreateAttribute(
            COMBINE_ATTR, Sdf.ValueTypeNames.Token, False, Sdf.VariabilityUniform
        ).Set(FRICTION_COMBINE_MODE)
        mat_prim.CreateAttribute(INDEX_ATTR, Sdf.ValueTypeNames.Int).Set(int(index))
        _author_visual(stage, material, record["color"])

        # this material's faces, with the vertex list compacted to what they use
        source_faces = np.nonzero(spec.labels == index)[0].astype(np.int32)
        piece_tris = tris[source_faces]
        used, compact = np.unique(piece_tris.reshape(-1), return_inverse=True)
        piece = define_mesh(
            stage, f"{group_path}/{name}", points[used], compact.reshape(-1, 3),
            transform, visible=visible, collide=True,
        )
        piece_prim = piece.GetPrim()
        binding = UsdShade.MaterialBindingAPI.Apply(piece_prim)
        for purpose in (UsdShade.Tokens.allPurpose, PHYSICS_PURPOSE):
            binding.Bind(
                material,
                bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                materialPurpose=purpose,
            )
        UsdGeom.PrimvarsAPI(piece_prim).CreatePrimvar(
            SOURCE_FACE_PRIMVAR, Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform
        ).Set(Vt.IntArray.FromNumpy(source_faces))
        piece_prim.CreateAttribute(INDEX_ATTR, Sdf.ValueTypeNames.Int).Set(int(index))
        resolved[str(index)] = record | {"prim": name, "n_faces": counts[index]}

    UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
        PRIMVAR_NAME, Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform
    ).Set(Vt.IntArray.FromNumpy(spec.labels))

    embedded = {
        "source": spec.source,
        "layout": "split",
        "friction_combine_mode": FRICTION_COMBINE_MODE,
        "friction_defaulted": {str(i): k for i, k in spec.defaulted.items()},
        "materials": resolved,
    }
    scope.GetPrim().CreateAttribute(JSON_ATTR, Sdf.ValueTypeNames.String).Set(
        json.dumps(embedded, indent=2)
    )


def _author_visual(stage, material, color) -> None:
    """Give a physics material a flat visual look in the viewer's colour for its index.

    OmniPBR is what the IsaacSim editor writes when a material is created by hand, so
    RTX renders it natively; UsdPreviewSurface is the portable fallback on the generic
    `outputs:surface`. The colour is the viewer's RGB / 255 as-is (no sRGB->linear), so
    the numbers match the terrain painter. Only visible when the collider is shown
    (`--visible-mesh`, or toggled in the editor) -- the splat is the visual by default.
    """
    from pxr import Gf, Sdf, UsdShade

    rgb = Gf.Vec3f(*(float(c) / 255.0 for c in color))
    base = material.GetPath()

    mdl = UsdShade.Shader.Define(stage, base.AppendChild("Shader"))
    UsdShade.NodeDefAPI.Apply(mdl.GetPrim())
    mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    mdl.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(rgb)
    out = mdl.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(out)
    material.CreateDisplacementOutput("mdl").ConnectToSource(out)
    material.CreateVolumeOutput("mdl").ConnectToSource(out)

    preview = UsdShade.Shader.Define(stage, base.AppendChild("PreviewSurface"))
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    material.CreateSurfaceOutput().ConnectToSource(
        preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )


def summary_rows(spec: TerrainSpec) -> dict[str, str]:
    counts = spec.counts()
    total = max(len(spec.labels), 1)
    rows = {}
    for index, record in spec.materials.items():
        s, d = record["static_friction"], record["dynamic_friction"]
        mu = f"{s:g}" if s == d else f"{s:g}/{d:g}"
        flag = " (default)" if index in spec.defaulted else ""
        rows[f"terrain {index}"] = (
            f"{spec.prim_names[index]}  mu {mu}{flag}  "
            f"{counts[index]:,} faces ({100.0 * counts[index] / total:.1f}%)"
        )
    return rows
