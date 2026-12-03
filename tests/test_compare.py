"""compare_assets: identical exports compare equal; any physical change is caught.

Also pins the root placement flags (`--scale --root-orient --root-translate`): values
read off an asset must reproduce it bit for bit, so a hand-placed asset can be
regenerated from its inputs.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("pxr")
pytest.importorskip("open3d")
pytest.importorskip("torch")

from pxr import Usd, UsdGeom

from splatlab.export.compare import compare_assets
from test_terrain_export import _export, scene  # noqa: F401  (fixture)



def test_two_exports_are_identical(scene):
    a = _export(scene)
    # same stem in another directory so the .nurec reference string matches
    b = _export(scene, out=scene["out"].parent.parent / "b" / "scene.usd")
    assert compare_assets(a, b) == []


def test_friction_change_is_caught(scene):
    a = _export(scene)
    table = json.loads(scene["materials_path"].read_text())
    table["materials"]["2"]["static_friction"] = 0.5
    scene["materials_path"].write_text(json.dumps(table))
    b = _export(scene, out=scene["out"].parent.parent / "b" / "scene.usd")
    diffs = compare_assets(a, b)
    assert any("staticFriction" in d for d in diffs), diffs


def test_root_placement_round_trips_bit_for_bit(scene):
    placement = dict(scale=5.420000076293945,
                     root_orient=(0.04900633916258812, 0.9986554384231567,
                                  -0.00024352285254281014, -0.01690082438290119),
                     root_translate=(0.00044819186322367745, 0.0018359851974274826,
                                     0.32424866902852517))
    a = _export(scene, **placement)
    stage = Usd.Stage.Open(str(a))
    root = stage.GetPrimAtPath("/splat_env")
    q = root.GetAttribute("xformOp:orient").Get()
    s = root.GetAttribute("xformOp:scale").Get()[0]
    t = root.GetAttribute("xformOp:translate").Get()
    again = dict(scale=float(s),
                 root_orient=(q.GetReal(), *[float(v) for v in q.GetImaginary()]),
                 root_translate=tuple(float(v) for v in t))
    b = _export(scene, out=scene["out"].parent.parent / "b" / "scene.usd", **again)
    assert compare_assets(a, b) == []
    c = _export(scene, out=scene["out"].parent.parent / "c" / "scene.usd")
    assert any("xformOp" in d for d in compare_assets(a, c))


def test_root_placement_and_auto_level_are_exclusive(scene):
    with pytest.raises(SystemExit):
        _export(scene, auto_level=True, root_orient=(1, 0, 0, 0))


def test_editor_resave_noise_is_ignored_only_on_request(scene):
    a = _export(scene)
    b = _export(scene, out=scene["out"].parent.parent / "b" / "scene.usd")
    stage = Usd.Stage.Open(str(b))
    stage.DefinePrim("/Render/Vars/LdrColor", "RenderVar")
    UsdGeom.Imageable(stage.GetPrimAtPath("/splat_env/gauss")).CreateVisibilityAttr(
        UsdGeom.Tokens.inherited)
    stage.SetMetadataByDictKey("customLayerData", "cameraSettings", {"x": 1})
    stage.GetRootLayer().Save()
    assert compare_assets(a, b) != []
    assert compare_assets(a, b, ignore_editor_state=True) == []
    # but a real change under editor mode is still a difference
    UsdGeom.Imageable(stage.GetPrimAtPath("/splat_env/gauss")).GetVisibilityAttr().Set(
        UsdGeom.Tokens.invisible)
    stage.GetRootLayer().Save()
    assert compare_assets(a, b, ignore_editor_state=True) != []
