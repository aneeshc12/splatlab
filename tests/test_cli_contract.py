"""Recorded command lines keep meaning what they meant.

Each case is a command recorded in a scene's `_tools/` scripts (physics1, hayley1,
commerce1, leaf_pile) and the exact keyword arguments it must reach the stage function
with -- defaults included, because those scripts rely on them (loop detection on, the
checkpoint un-normalized, TSDF band 4 voxels, export crop "full" and no auto-level).
A change that renames a flag, changes a default, or reroutes an argument fails here
before it silently changes what a rebuild of those scenes produces.

Stage functions are replaced by recorders, so nothing runs; no GPU or data needed.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from splatlab import cli

P = Path


def _record(monkeypatch, module: str, func: str) -> list:
    if module.startswith("train."):
        # the trainers import fused-ssim (a CUDA build) at module load; CPU-only CI lacks it
        pytest.importorskip("fused_ssim", reason="train stage needs the CUDA-built fused-ssim")
    calls: list = []
    mod = importlib.import_module(f"splatlab.{module}")
    monkeypatch.setattr(mod, func, lambda *a, **k: calls.append((a, k)))
    return calls


CASES = [
    # --- commerce1 / hayley1 _tools/run_sfm.sh ---
    pytest.param(
        "frames S --video S/Commerce1.MOV --fps 3 --scale-factor 2",
        "preprocess.frames", "prepare_images",
        (P("S"),), dict(video=P("S/Commerce1.MOV"), fps=3.0, deblur_threshold=None,
                        scale_factor=2),
        id="frames-commerce1"),
    pytest.param(
        "sfm S --matcher sequential --overlap 40 --focal-mm-equiv 24",
        "preprocess.sfm", "run_sfm",
        (P("S"),), dict(camera_model="OPENCV", matcher="sequential", use_gpu=True,
                        single_camera=True, overlap=40, loop_detection=True,
                        vocab_tree=None, focal_mm_equiv=24.0),
        id="sfm-commerce1"),
    # --- _tools/train_features.sh ---
    pytest.param(
        "features S",
        "preprocess.features", "compute_feature_targets",
        (P("S"),), dict(out_dir=None, part_level=False, overwrite=False),
        id="features"),
    pytest.param(
        "train S --representation 3dgs --language-features --max-steps 30000"
        " --data-factor 1 --result-dir S/recon_3dgs_features",
        "train.trainer", "train_scene",
        (P("S"),), dict(result_dir=P("S/recon_3dgs_features"), representation="3dgs",
                        packed=False, language_features=True, max_steps=30000,
                        data_factor=1, feature_dir=None, mono_depth_reg=False,
                        mono_depth_lambda=0.1, mono_depth_root=None, unnormalize=True),
        id="train-3dgs-features"),
    # --- physics1 _tools/train_physics1.sh ---
    pytest.param(
        "train S --representation sugar --max-steps 15000 --data-factor 1",
        "train.trainer", "train_scene",
        (P("S"),), dict(result_dir=None, representation="sugar", packed=False,
                        language_features=False, max_steps=15000, data_factor=1,
                        feature_dir=None, mono_depth_reg=False, mono_depth_lambda=0.1,
                        mono_depth_root=None, unnormalize=True),
        id="train-sugar-physics1"),
    # --- commerce1 _tools/crop_mesh.sh ---
    pytest.param(
        "crop S/recon_3dgs_features/ckpts/ckpt_29999_rank0.pt"
        " --bbox=-9.91,-5.41,-1000,5.34,5.76,1000 --out-dir S/recon_3dgs_features_crop",
        "utils.crop", "crop_scene",
        (P("S/recon_3dgs_features/ckpts/ckpt_29999_rank0.pt"),),
        dict(out_dir=P("S/recon_3dgs_features_crop"),
             bbox_str="-9.91,-5.41,-1000,5.34,5.76,1000", scene_dir=None, margin=5.0,
             scale=None, opacity_range=None),
        id="crop-commerce1"),
    pytest.param(
        "mesh R --method depth_tsdf --voxel-size 0.04 --max-depth 10 --vertices 400000",
        "mesh.base", "extract_mesh",
        (P("R"),), dict(method="depth_tsdf", voxel_size=0.04, max_depth=10.0,
                        sdf_trunc_voxels=4.0, cluster_to_keep=1000, surface_level=0.3,
                        decimation_target=400000, poisson_depth=10,
                        n_total_points=10_000_000),
        id="mesh-commerce1"),
    # --- leaf_pile _tools/run_piles.sh ---
    pytest.param(
        "mesh R --method depth_tsdf --voxel-size 0.01 --max-depth 3.0",
        "mesh.base", "extract_mesh",
        (P("R"),), dict(method="depth_tsdf", voxel_size=0.01, max_depth=3.0,
                        sdf_trunc_voxels=4.0, cluster_to_keep=1000, surface_level=0.3,
                        decimation_target=None, poisson_depth=10,
                        n_total_points=10_000_000),
        id="mesh-leaf-pile"),
    pytest.param(
        "export R/ckpts/ckpt_29999_rank0.pt --mesh-obj R/mesh/collision_depth_tsdf.obj"
        " --out S/asset/pile1/pile1.usd --name pile1 --source-up z",
        "export.assemble_usd", "export_scene",
        (P("R/ckpts/ckpt_29999_rank0.pt"), P("R/mesh/collision_depth_tsdf.obj")),
        dict(out=P("S/asset/pile1/pile1.usd"), usdz=None, name="pile1", auto_level=False,
             scale=1.0, crop="full", crop_percentile=1.0, crop_pad=0.5, decimate=None,
             source_up="z", visible_mesh=False, usda=False, force=False,
             terrain_labels=None, terrain_materials=None, root_orient=None,
             root_translate=None),
        id="export-leaf-pile"),
    # --- terrain-material export (physics1 / hayley1 / commerce1 assets) ---
    pytest.param(
        "export R/ckpts/ckpt_29999_rank0.pt --mesh-obj M.obj --out S/asset/s.usd"
        " --terrain-labels M.terrain_labels.npy --terrain-materials M.terrain_materials.json",
        "export.assemble_usd", "export_scene",
        (P("R/ckpts/ckpt_29999_rank0.pt"), P("M.obj")),
        dict(out=P("S/asset/s.usd"), usdz=None, name=None, auto_level=False, scale=1.0,
             crop="full", crop_percentile=1.0, crop_pad=0.5, decimate=None,
             source_up="auto", visible_mesh=False, usda=False, force=False,
             terrain_labels=P("M.terrain_labels.npy"),
             terrain_materials=P("M.terrain_materials.json"), root_orient=None,
             root_translate=None),
        id="export-terrain"),
]


@pytest.mark.parametrize("line, module, func, args, kwargs", CASES)
def test_recorded_command_reaches_stage_unchanged(monkeypatch, tmp_path, line, module,
                                                  func, args, kwargs):
    monkeypatch.chdir(tmp_path)          # provenance records land in tmp, not the repo
    calls = _record(monkeypatch, module, func)
    cli.main(line.split())
    assert len(calls) == 1
    got_args, got_kwargs = calls[0]
    got_kwargs.pop("provenance", None)   # added by cli.main; covered by test_provenance
    # paths may arrive as str or Path depending on the argparse type; compare as Paths
    # only where the expectation is a Path
    def same(exp, got):
        return P(got) == exp if isinstance(exp, P) and got is not None else got == exp
    assert len(got_args) == len(args)
    assert all(same(e, g) for e, g in zip(args, got_args)), got_args
    assert set(got_kwargs) == set(kwargs), set(got_kwargs) ^ set(kwargs)
    for k, exp in kwargs.items():
        assert same(exp, got_kwargs[k]), (k, got_kwargs[k], exp)


def test_verify_only_exit_code(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    from splatlab.export import verify

    monkeypatch.setattr(verify, "verify_splat_env", lambda *a, **k: [])
    with pytest.raises(SystemExit) as e:
        cli.main(["export", "--verify-only", "A/x.usd"])
    assert e.value.code == 0
    monkeypatch.setattr(verify, "verify_splat_env", lambda *a, **k: ["broken"])
    with pytest.raises(SystemExit) as e:
        cli.main(["export", "--verify-only", "A/x.usd"])
    assert e.value.code == 1


def test_light_commands_do_not_import_the_gpu_stack():
    """frames/sfm must run on a machine without torch/gsplat/open3d (AGENTS.md)."""
    import subprocess
    import sys

    code = (
        "import sys; from splatlab import cli; p = cli.build_parser();"
        "[p.parse_args(a) for a in (['frames','S'], ['sfm','S'])];"
        "import splatlab.preprocess.frames, splatlab.preprocess.sfm;"
        "bad = [m for m in ('torch','gsplat','open3d') if m in sys.modules];"
        "sys.exit(', '.join(bad) or 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(Path(cli.__file__).parents[1]))
    assert r.returncode == 0, f"heavy modules imported: {r.stderr or r.stdout}"
