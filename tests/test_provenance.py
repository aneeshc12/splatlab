"""Provenance: every CLI run, and the asset itself, says which code built it and how.

Pinned: a start and an end record land in the scene's `_tools/logs/provenance.jsonl`
for any command (a failing one included, with its exit code); records never stop a
command; the exported USD carries the record plus the sha256 of each input file, so a
shipped asset can be checked against the checkpoint / mesh / labels it claims.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from splatlab import cli, provenance

try:    # the exported-asset test reuses the terrain-export fixture scene
    from test_terrain_export import _export, scene  # noqa: F401
except pytest.skip.Exception:   # pxr / open3d / torch absent
    _export = scene = None


def _scene(tmp_path: Path) -> Path:
    scene = tmp_path / "scene"
    (scene / "sparse" / "0").mkdir(parents=True)
    (scene / "recon_3dgs" / "ckpts").mkdir(parents=True)
    return scene


def _records(scene: Path) -> list[dict]:
    log = scene / provenance.LOG_RELPATH
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_record_has_code_version_and_no_host_or_user():
    rec = provenance.record("start", command="mesh", argv=["mesh", "x"])
    for key in ("time", "event", "command", "argv", "cwd", "splatlab_version",
                "git_commit", "git_dirty"):
        assert key in rec
    assert rec["argv"] == ["mesh", "x"]
    assert "host" not in rec and "user" not in rec
    if (provenance.REPO_ROOT / ".git").exists():
        assert len(rec["git_commit"]) == 40


def test_scene_dir_is_found_from_any_depth(tmp_path):
    scene = _scene(tmp_path)
    deep = scene / "recon_3dgs" / "ckpts" / "ckpt_29999_rank0.pt"     # need not exist
    assert provenance.find_scene_dir(deep) == scene.resolve()
    assert provenance.log_path_for(scene / "asset" / "x.usd") == (
        scene.resolve() / provenance.LOG_RELPATH)
    # outside any scene: beside the target
    lone = tmp_path / "lone"
    lone.mkdir()
    assert provenance.find_scene_dir(lone) is None
    assert provenance.log_path_for(lone) == lone.resolve() / "provenance.jsonl"


@pytest.mark.parametrize("argv, expected", [
    (["frames", "S"], "S"),
    (["sfm", "S"], "S"),
    (["train", "S"], "S"),
    (["crop", "C.pt"], "C.pt"),
    (["crop", "C.pt", "--out-dir", "O"], "O"),
    (["segment", "R", "--text", "a", "--out-dir", "O"], "O"),
    (["mesh", "R"], "R"),
    (["segment", "R", "--text", "a"], "R"),
    (["export", "C.pt", "--out", "A/x.usd"], "A/x.usd"),
    (["export", "C.pt"], "C.pt"),
    (["export", "--verify-only", "A/x.usd"], None),
])
def test_target_path_per_command(argv, expected):
    args = cli.build_parser().parse_args(argv)
    got = provenance.target_path(args)
    assert (None if got is None else str(got)) == expected


def test_cli_writes_start_and_end(tmp_path, monkeypatch):
    scene = _scene(tmp_path)
    monkeypatch.setattr(cli, "_cmd_frames", lambda a: None)
    cli.main(["frames", str(scene), "--fps", "3"])
    start, end = _records(scene)
    assert (start["event"], end["event"]) == ("start", "end")
    assert start["command"] == end["command"] == "frames"
    assert start["argv"] == ["frames", str(scene), "--fps", "3"]
    assert end["exit_code"] == 0 and end["seconds"] >= 0


def test_cli_records_a_failure_and_reraises(tmp_path, monkeypatch):
    scene = _scene(tmp_path)

    def boom(a):
        raise SystemExit("bad input")

    monkeypatch.setattr(cli, "_cmd_mesh", boom)
    with pytest.raises(SystemExit):
        cli.main(["mesh", str(scene / "recon_3dgs")])
    assert _records(scene)[-1]["exit_code"] == 1


def test_unwritable_log_never_stops_the_command(tmp_path, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(cli, "_cmd_frames", lambda a: ran.append(1))
    blocker = tmp_path / "scene"
    (blocker / "images").mkdir(parents=True)
    (blocker / "_tools").write_text("a file where a directory should be")
    cli.main(["frames", str(blocker)])
    assert ran == [1]
    assert "could not write provenance" in capsys.readouterr().err


@pytest.mark.skipif(_export is None, reason="needs pxr, open3d and torch")
def test_export_stamps_record_and_input_hashes(scene):
    from pxr import Usd

    out = _export(scene)
    stage = Usd.Stage.Open(str(out))      # keep the stage alive while its layer is read
    data = stage.GetRootLayer().customLayerData
    rec = json.loads(data["splatlab"])
    assert rec["git_commit"] == provenance.code_version()["git_commit"]
    assert rec["options"]["crop"] == "full" and len(rec["options"]["detected_up"]) == 3
    for key in ("splat", "mesh_obj", "terrain_labels", "terrain_materials"):
        path = Path(rec["inputs"][key]["path"])
        assert rec["inputs"][key]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "renderSettings" in data          # existing layer data untouched
