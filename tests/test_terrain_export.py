"""Terrain materials in the exported USD: painted labels -> one collision mesh per material.

The labels index faces by position, so the properties worth pinning are the ones that
would silently put a material on the wrong faces, drop a face, or drop the collision:
the per-material pieces must be exactly the reference faces the labels assign them, each
exactly once; each piece must bind its material for both purposes with multiply
friction; the reference mesh must NOT collide and must carry no material subsets (GPU
PhysX drops the collision of a multi-material triangle mesh); and any label/mesh
mismatch must stop the export rather than guess.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
o3d = pytest.importorskip("open3d")
torch = pytest.importorskip("torch")

from splatlab.export.assemble_usd import export_scene
from splatlab.export.terrain import (
    COMBINE_ATTR, DEFAULT_FRICTION, INDEX_ATTR, JSON_ATTR, PRIMVAR_NAME,
    SOURCE_FACE_PRIMVAR,
)
from splatlab.export.verify import verify_splat_env
from splatlab.view.terrain_paint import (
    TerrainLabels, labels_path_for, materials_path_for,
)

REF = "/splat_env/mesh/mesh"
GROUP = "/splat_env/mesh/terrain"


def _grid_mesh(path, n=12):
    """A flat, gently bumpy n x n grid in z-up: floor-dominated, so up-detection is sure."""
    xs, ys = np.meshgrid(np.linspace(0, 10, n), np.linspace(0, 10, n))
    zs = 0.1 * np.sin(xs) * np.cos(ys)
    vertices = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3)
    tris = []
    for r in range(n - 1):
        for c in range(n - 1):
            a, b, d = r * n + c, r * n + c + 1, (r + 1) * n + c
            tris += [[a, b, d], [b, d + 1, d]]
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(np.array(tris))
    )
    o3d.io.write_triangle_mesh(str(path), mesh)
    return len(tris)


def _fake_ckpt(path, n=300, seed=0):
    rng = np.random.default_rng(seed)
    means = np.c_[rng.uniform(0, 10, (n, 2)), rng.uniform(0, 0.2, n)]
    splats = {
        "means": torch.tensor(means, dtype=torch.float32),
        "quats": torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32),
        "scales": torch.full((n, 3), -3.0),
        "opacities": torch.zeros(n),
        "sh0": torch.zeros(n, 1, 3),
        "shN": torch.zeros(n, 15, 3),
    }
    torch.save({"step": 0, "splats": splats}, path)


@pytest.fixture
def scene(tmp_path):
    """mesh + checkpoint + a painted label pair, as the viewer would save it."""
    mesh = tmp_path / "mesh" / "collision_depth_tsdf_decim400000.obj"
    mesh.parent.mkdir()
    n_faces = _grid_mesh(mesh)
    ckpt = tmp_path / "ckpts" / "ckpt_0_rank0.pt"
    ckpt.parent.mkdir()
    _fake_ckpt(ckpt)

    table = TerrainLabels(n_faces)
    table.paint(np.arange(0, 40), 1)
    table.paint(np.arange(40, 90), 2)
    table.paint(np.arange(90, 100), 3)      # index 3 has no friction -> default
    table.set_name(1, "pavement")
    table.set_name(2, "grass")
    table.set_name(3, "dirt")
    table.set_friction(0, 10.0)
    table.set_friction(1, 1.0)
    table.set_friction(2, 0.3)
    table.set_name(7, "unused")              # recorded but never painted
    table.set_friction(7, 0.9)
    table.materials[2]["restitution"] = 0.1
    table.save(labels_path_for(mesh), materials_path_for(mesh), mesh)
    return {
        "mesh": mesh, "ckpt": ckpt, "labels": table.labels.copy(),
        "labels_path": labels_path_for(mesh), "materials_path": materials_path_for(mesh),
        "out": tmp_path / "asset" / "scene.usd",
    }


def _export(scene, **kwargs):
    args = dict(
        mesh_obj=scene["mesh"], out=scene["out"], name="scene",
        terrain_labels=scene["labels_path"], terrain_materials=scene["materials_path"],
    )
    args.update(kwargs)
    return export_scene(scene["ckpt"], **args)


def _pieces(stage):
    return list(stage.GetPrimAtPath(GROUP).GetChildren())


def _tris(prim):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.array(mesh.GetPointsAttr().Get())
    return points[np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]


def test_pieces_are_exactly_the_painted_faces(scene):
    from pxr import Usd, UsdGeom, UsdShade

    usd = _export(scene)
    assert verify_splat_env(usd, strict=False) == []
    stage = Usd.Stage.Open(str(usd))
    ref_tris = _tris(stage.GetPrimAtPath(REF))
    ref_xf = stage.GetPrimAtPath(REF).GetAttribute("xformOp:transform").Get()

    rebuilt = np.full(len(scene["labels"]), -1)
    for piece in _pieces(stage):
        index = piece.GetAttribute(INDEX_ATTR).Get()
        src = np.array(UsdGeom.PrimvarsAPI(piece).GetPrimvar(SOURCE_FACE_PRIMVAR).Get())
        assert np.all(rebuilt[src] == -1)                   # no face in two pieces
        rebuilt[src] = index
        assert np.array_equal(_tris(piece), ref_tris[src])  # same triangles, same place
        assert piece.GetAttribute("xformOp:transform").Get() == ref_xf
        material = UsdShade.MaterialBindingAPI(piece).GetDirectBinding(
            materialPurpose="physics").GetMaterial().GetPrim()
        assert str(material.GetPath()).startswith("/splat_env/materials/")
        assert material.GetAttribute(COMBINE_ATTR).Get() == "multiply"
    assert np.array_equal(rebuilt, scene["labels"])

    primvar = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(REF)).GetPrimvar(PRIMVAR_NAME)
    assert np.array_equal(np.array(primvar.Get()), scene["labels"])


def test_only_the_pieces_collide(scene):
    """The GPU PhysX failure mode: one triangle collider with several materials."""
    from pxr import Usd, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(_export(scene)))
    colliders = [p for p in stage.TraverseAll() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert sorted(str(p.GetPath()) for p in colliders) == sorted(
        str(p.GetPath()) for p in _pieces(stage))
    ref = stage.GetPrimAtPath(REF)
    assert not UsdShade.MaterialBindingAPI(ref).GetMaterialBindSubsets()
    assert not ref.GetChildren()
    for piece in colliders:
        assert piece.GetAttribute("physics:approximation").Get() == "none"
        assert piece.GetAttribute("physics:collisionEnabled").Get() is True
        # one material per collider -- the property GPU PhysX needs
        assert not UsdShade.MaterialBindingAPI(piece).GetMaterialBindSubsets()


def test_materials_values_defaults_and_single_parent(scene):
    from pxr import Usd

    stage = Usd.Stage.Open(str(_export(scene)))
    scope = stage.GetPrimAtPath("/splat_env/materials")
    names = sorted(c.GetName() for c in scope.GetChildren())
    assert names == ["dirt", "grass", "pavement", "unassigned"]   # 7 unused -> skipped
    assert sorted(p.GetName() for p in _pieces(stage)) == names
    for child in scope.GetChildren():
        assert child.GetTypeName() == "Material"
        assert sorted(c.GetName() for c in child.GetChildren()) == ["PreviewSurface", "Shader"]

    def mu(name, attr):
        return stage.GetPrimAtPath(f"/splat_env/materials/{name}").GetAttribute(
            f"physics:{attr}").Get()

    assert mu("unassigned", "staticFriction") == pytest.approx(10.0)
    assert mu("grass", "dynamicFriction") == pytest.approx(0.3)
    assert mu("grass", "restitution") == pytest.approx(0.1)
    assert mu("dirt", "staticFriction") == DEFAULT_FRICTION
    assert mu("dirt", "dynamicFriction") == DEFAULT_FRICTION
    restitution = stage.GetPrimAtPath("/splat_env/materials/pavement").GetAttribute(
        "physics:restitution")
    assert not restitution.HasAuthoredValue()         # never invented; schema fallback 0

    embedded = json.loads(scope.GetAttribute(JSON_ATTR).Get())
    assert embedded["layout"] == "split"
    assert embedded["friction_combine_mode"] == "multiply"
    assert embedded["friction_defaulted"] == {"3": ["static_friction", "dynamic_friction"]}
    assert embedded["materials"]["2"]["n_faces"] == 50


def test_existing_prims_keep_path_type_and_geometry(scene, tmp_path):
    from pxr import Usd

    plain = export_scene(scene["ckpt"], mesh_obj=scene["mesh"],
                         out=tmp_path / "plain" / "scene.usd", name="scene")
    with_terrain = _export(scene)
    a, b = Usd.Stage.Open(str(plain)), Usd.Stage.Open(str(with_terrain))
    for prim in a.TraverseAll():
        other = b.GetPrimAtPath(prim.GetPath())
        assert other and other.GetTypeName() == prim.GetTypeName(), prim.GetPath()
    mesh_a, mesh_b = a.GetPrimAtPath(REF), b.GetPrimAtPath(REF)
    for attr in ("points", "faceVertexIndices", "faceVertexCounts", "xformOp:transform"):
        assert mesh_a.GetAttribute(attr).Get() == mesh_b.GetAttribute(attr).Get()
    added = {str(p.GetPath()) for p in b.TraverseAll()} - {str(p.GetPath()) for p in a.TraverseAll()}
    assert all(p.startswith(("/splat_env/materials", GROUP)) for p in added)


def test_visible_mesh_shows_the_pieces_not_the_reference(scene):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(_export(scene, visible_mesh=True)))
    assert UsdGeom.Imageable(stage.GetPrimAtPath(REF)).ComputeVisibility() == "invisible"
    for piece in _pieces(stage):
        assert UsdGeom.Imageable(piece).ComputeVisibility() == "inherited"


def test_pieces_bind_one_material_for_both_purposes_in_viewer_colour(scene):
    from pxr import Usd, UsdShade

    from splatlab.view.terrain_paint import PALETTE

    stage = Usd.Stage.Open(str(_export(scene)))
    for piece in _pieces(stage):
        api = UsdShade.MaterialBindingAPI(piece)
        physics = api.GetDirectBinding(materialPurpose="physics").GetMaterial()
        visual = api.GetDirectBinding().GetMaterial()     # all-purpose
        assert physics and visual and physics.GetPath() == visual.GetPath()

        index = piece.GetAttribute(INDEX_ATTR).Get()
        want = tuple(c / 255.0 for c in PALETTE[index])
        mdl = stage.GetPrimAtPath(physics.GetPath().AppendChild("Shader"))
        preview = stage.GetPrimAtPath(physics.GetPath().AppendChild("PreviewSurface"))
        assert tuple(mdl.GetAttribute("inputs:diffuse_color_constant").Get()) == pytest.approx(want)
        assert tuple(preview.GetAttribute("inputs:diffuseColor").Get()) == pytest.approx(want)
        assert mdl.GetAttribute("info:mdl:sourceAsset").Get().path == "OmniPBR.mdl"
        assert physics.GetSurfaceOutput("mdl").HasConnectedSource()
        assert physics.GetSurfaceOutput().HasConnectedSource()


def test_verify_catches_a_physics_only_binding(scene):
    from pxr import Usd, UsdShade

    usd = _export(scene)
    stage = Usd.Stage.Open(str(usd))
    UsdShade.MaterialBindingAPI(_pieces(stage)[0]).UnbindDirectBinding()
    stage.GetRootLayer().Save()
    assert any("all-purpose binding" in p for p in verify_splat_env(usd, strict=False))


def test_verify_catches_a_colliding_reference_mesh(scene):
    from pxr import Usd, UsdPhysics

    usd = _export(scene)
    stage = Usd.Stage.Open(str(usd))
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(REF))
    stage.GetRootLayer().Save()
    assert any("still collides" in p for p in verify_splat_env(usd, strict=False))


def test_verify_catches_a_dropped_face(scene):
    from pxr import Usd, UsdGeom, Vt

    usd = _export(scene)
    stage = Usd.Stage.Open(str(usd))
    piece = _pieces(stage)[0]
    mesh = UsdGeom.Mesh(piece)
    tris = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)[1:]
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(tris.reshape(-1).astype(np.int32)))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
    src = UsdGeom.PrimvarsAPI(piece).GetPrimvar(SOURCE_FACE_PRIMVAR)
    src.Set(Vt.IntArray(list(src.Get())[1:]))                 # drop one face consistently
    stage.GetRootLayer().Save()
    problems = verify_splat_env(usd, strict=False)
    assert any("do not partition" in p and "1 faces uncovered" in p for p in problems)


@pytest.mark.parametrize("drop", ["terrain_labels", "terrain_materials"])
def test_half_a_pair_is_an_error(scene, drop):
    with pytest.raises(SystemExit, match="pair"):
        _export(scene, **{drop: None})


def test_decimate_is_refused(scene):
    with pytest.raises(SystemExit, match="decimate"):
        _export(scene, decimate=50)


def test_different_mesh_bytes_are_refused(scene):
    with open(scene["mesh"], "a") as f:
        f.write("# touched\n")
    with pytest.raises(SystemExit, match="sha256"):
        _export(scene)


def test_label_count_mismatch_is_refused(scene):
    np.save(scene["labels_path"], np.zeros(len(scene["labels"]) + 3, dtype=np.int16))
    with pytest.raises(SystemExit, match="labels for a mesh"):
        _export(scene)


def test_duplicate_names_get_unique_prims(scene):
    from pxr import Usd

    doc = json.loads(scene["materials_path"].read_text())
    doc["materials"]["2"]["name"] = "pavement"
    doc["materials"]["3"]["name"] = "pave ment!"     # not a valid identifier
    scene["materials_path"].write_text(json.dumps(doc))
    stage = Usd.Stage.Open(str(_export(scene)))
    names = sorted(c.GetName() for c in stage.GetPrimAtPath("/splat_env/materials").GetChildren())
    assert names == ["pave_ment_", "pavement", "pavement_2", "unassigned"]
    assert sorted(p.GetName() for p in _pieces(stage)) == names
