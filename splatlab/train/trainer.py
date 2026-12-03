"""Training entry point: build the per-representation Config and drive the owned trainer.

This is the function the CLI's `train` command calls. It selects between the owned
gsplat trainers in `gsplat_training/` (self-contained, relative imports -- no
`gsplat/examples` on `sys.path`), builds their `Config`, and runs them:

- ``3dgs``  -> ``simple_trainer_3dgs`` (standard 3D Gaussians; confirmed
              IsaacSim/NuRec-renderable -- the safe choice for the visual splat).
- ``2dgs``  -> ``simple_trainer_2dgs`` (cleaner geometry/meshes; may or may not render
              in IsaacSim -- use for collision-mesh extraction at minimum).
- ``sugar`` -> ``simple_trainer_sugar`` (3dgs + SuGaR surface regularization; same
              checkpoint format as 3dgs, geometry tuned for `mesh --method sugar`).

Heavy imports (torch/gsplat) happen inside `run_training`, keeping this module
importable without a GPU stack.
"""
from __future__ import annotations

from pathlib import Path

from .gsplat_training import train_2dgs_with_features
from .gsplat_training import simple_trainer_2dgs

from .gsplat_training import train_3dgs_with_features
from .gsplat_training import simple_trainer_3dgs
from .gsplat_training import simple_trainer_sugar

from ..console import info, ok, stage, summary, warn

# Language-feature-head knobs. These are NOT base gsplat `Config` dataclass fields; they are
# set as plain instance attributes on the cfg and read by the FeatureRunner via getattr, so
# the base trainers stay untouched. See train_{2dgs,3dgs}_with_features.py.
FEATURE_CFG_KEYS = (
    "language_feature_dim",
    "feature_lr",
    "decoder_lr",
    "distill_lambda",
    "dino_lambda",
    "update_features_until_iter",
    "update_decoder_until_iter",
)


def _apply_feature_cfg(cfg, feat_cfg: dict) -> None:
    """Attach language-feature-head settings (defaults + overrides) onto a built cfg."""
    settings = dict(
        language_feature_dim=32,
        feature_lr=2.5e-3,
        decoder_lr=1e-3,
        distill_lambda=0.1,
        dino_lambda=0.1,
        update_features_until_iter=cfg.max_steps,
        update_decoder_until_iter=cfg.max_steps,
    )
    settings.update(feat_cfg)
    for k, v in settings.items():
        setattr(cfg, k, v)


def run_training(
    representation: str,
    data_dir: str | Path,
    result_dir: str | Path,
    packed: bool = False,
    max_steps: int = 30000,
    data_factor: int = 1,
    language_features: bool = False,
    **overrides,
) -> None:
    """Build the owned trainer's Config and run it.

    `overrides` set any extra Config field (e.g. ssim_lambda, normal_lambda). When
    ``language_features`` is set, the feature-head trainer variant is used and the
    ``FEATURE_CFG_KEYS`` overrides (e.g. distill_lambda) are attached to the cfg.
    """
    # Peel off feature-head settings so they are not passed to Config(**cfg_kwargs).
    feat_cfg = {k: overrides.pop(k) for k in list(overrides) if k in FEATURE_CFG_KEYS}

    # Life-size splats: undo the training-time world normalization when saving. Passed
    # through as a real Config field on every trainer.
    overrides.setdefault("unnormalize", True)

    # Mono-depth regularization (3dgs only; see simple_trainer_3dgs mono_depth_loss).
    mono_depth_reg = overrides.pop("mono_depth_reg", False)
    mono_depth_lambda = overrides.pop("mono_depth_lambda", 0.1)
    mono_depth_root = overrides.pop("mono_depth_root", None)
    if mono_depth_reg and (representation != "3dgs" or language_features):
        # Extending to the 2dgs/feature loops / sugar coarse phase is future work;
        # the loss itself only needs the RGB+ED depth render.
        raise SystemExit(
            "--mono-depth-reg is only supported with --representation 3dgs "
            "(without --language-features)"
        )

    # `feature_dir` is the single target root: the base Dataset prefetches CLIP/DINO maps
    # from it (so the feature head consumes them via the dataloader instead of a synchronous
    # per-step disk read) and the feature head validates it. Only meaningful with
    # language_features; default it so the loader finds the targets even when --feature-root
    # was not passed. None -> no feature loading (plain trainer).
    feature_dir = overrides.pop("feature_dir", None)
    if language_features:
        feature_dir = str(feature_dir or (Path(data_dir) / "clip_features"))
    else:
        feature_dir = None

    if representation == "2dgs":
        # Defaults tuned for clean meshes: enable normal-consistency + distortion regs.
        cfg_kwargs = dict(
            data_dir=str(data_dir),
            result_dir=str(result_dir),
            data_factor=data_factor,
            max_steps=max_steps,
            packed=packed,
            disable_viewer=True,
            disable_video=True,  # traj interp (scipy splprep) crashes on some scenes
            normal_loss=True,
            dist_loss=True,
            feature_dir=feature_dir,
        )
        cfg_kwargs.update(overrides)

        if language_features:
            cfg = train_2dgs_with_features.Config(**cfg_kwargs)
            cfg.adjust_steps(cfg.steps_scaler)
            _apply_feature_cfg(cfg, feat_cfg)
            info(f"2DGS training -> {result_dir} (packed={packed}, steps={cfg.max_steps}, "
                f"language_features={language_features})")
            train_2dgs_with_features.main(cfg)
        else:
            cfg = simple_trainer_2dgs.Config(**cfg_kwargs)
            cfg.adjust_steps(cfg.steps_scaler)
            info(f"2DGS training -> {result_dir} (packed={packed}, steps={cfg.max_steps}, "
                f"language_features={language_features})")
            simple_trainer_2dgs.main(cfg)

    elif representation == "3dgs":
        cfg_kwargs = dict(
            data_dir=str(data_dir),
            result_dir=str(result_dir),
            data_factor=data_factor,
            max_steps=max_steps,
            disable_viewer=True,
            disable_video=True,  # traj interp (scipy splprep) crashes on some scenes
            feature_dir=feature_dir,
        )

        if language_features:
            if "packed" in getattr(train_3dgs_with_features.Config, "__dataclass_fields__", {}):
                cfg_kwargs["packed"] = packed
            cfg_kwargs.update(overrides)
            cfg = train_3dgs_with_features.Config(**cfg_kwargs)
            cfg.adjust_steps(cfg.steps_scaler)
            _apply_feature_cfg(cfg, feat_cfg)
            info(f"3DGS training -> {result_dir} (packed={packed}, steps={cfg.max_steps}, "
                f"language_features={language_features})")
            # Single-process invocation (local_rank, world_rank, world_size).
            train_3dgs_with_features.main(0, 0, 1, cfg)
        else:
            if "packed" in getattr(simple_trainer_3dgs.Config, "__dataclass_fields__", {}):
                cfg_kwargs["packed"] = packed
            if mono_depth_reg:
                cfg_kwargs["mono_depth_loss"] = True
                cfg_kwargs["mono_depth_lambda"] = mono_depth_lambda
                cfg_kwargs["mono_depth_dir"] = str(mono_depth_root)
            cfg_kwargs.update(overrides)
            cfg = simple_trainer_3dgs.Config(**cfg_kwargs)
            cfg.adjust_steps(cfg.steps_scaler)
            info(f"3DGS training -> {result_dir} (packed={packed}, steps={cfg.max_steps}, "
                f"language_features={language_features})")
            # Single-process invocation (local_rank, world_rank, world_size).
            simple_trainer_3dgs.main(0, 0, 1, cfg)

    elif representation == "sugar":
        # SuGaR = 3dgs + surface regularization (see simple_trainer_sugar). The
        # SuGaR losses need dense per-gaussian visibility, so packed mode and the
        # feature head are not supported.
        if packed:
            raise SystemExit("--packed is not supported with --representation sugar")
        if language_features:
            raise SystemExit(
                "--language-features is not supported with --representation sugar"
            )
        cfg_kwargs = dict(
            data_dir=str(data_dir),
            result_dir=str(result_dir),
            data_factor=data_factor,
            max_steps=max_steps,
            disable_viewer=True,
            disable_video=True,  # traj interp (scipy splprep) crashes on some scenes
            feature_dir=None,
        )
        cfg_kwargs.update(overrides)
        cfg = simple_trainer_sugar.Config(**cfg_kwargs)
        # SuGaR stops densification when the entropy phase starts (coarse phase only).
        cfg.strategy.refine_stop_iter = min(
            cfg.strategy.refine_stop_iter, cfg.entropy_start_iter
        )
        cfg.adjust_steps(cfg.steps_scaler)
        info(f"SuGaR training -> {result_dir} (steps={cfg.max_steps}, "
             f"entropy at {cfg.entropy_start_iter}, regularization at {cfg.reg_start_iter})")
        simple_trainer_sugar.main(0, 0, 1, cfg)

    else:
        raise ValueError(f"unknown representation: {representation!r}")


def train_scene(
    scene_dir: str | Path,
    result_dir: str | Path | None = None,
    representation: str = "2dgs",
    packed: bool = False,
    language_features: bool = False,
    max_steps: int | None = None,
    **overrides,
) -> Path:
    """Train a splat for a prepared scene (`SCENE/images` + `SCENE/sparse/0`).

    `max_steps=None` resolves to a per-representation default: 15000 for sugar
    (the SuGaR 7k/9k/15k phase anchors are absolute), 30000 otherwise.

    Returns the result directory. The trained `.ply` is written by gsplat under
    `<result_dir>/ply/` (3DGS export) / checkpoints under `<result_dir>/ckpts/`.
    """
    scene_dir = Path(scene_dir)
    if max_steps is None:
        max_steps = 15000 if representation == "sugar" else 30000
    if not (scene_dir / "sparse" / "0").exists():
        raise SystemExit(f"{scene_dir}/sparse/0 missing - run `splatlab sfm` first.")

    result_dir = Path(result_dir) if result_dir else scene_dir / f"recon_{representation}"
    result_dir.mkdir(parents=True, exist_ok=True)

    if language_features:
        # Phase 2: distilled CLIP/DINO feature head via train_{2dgs,3dgs}_with_features. Needs
        # per-image targets under SCENE/clip_features (run `splatlab features <scene>` first).
        feat_root = Path(overrides.get("feature_dir") or scene_dir / "clip_features")
        if not (feat_root / "sam_clip_features").is_dir():
            raise SystemExit(
                f"Feature targets missing under {feat_root} - run `splatlab features "
                f"{scene_dir}` before training with --language-features."
            )

    if overrides.get("mono_depth_reg"):
        # Mono-depth priors are precomputed per image (run `splatlab depth <scene>` first).
        mono_root = Path(overrides.get("mono_depth_root") or scene_dir / "mono_depth")
        if not mono_root.is_dir() or not any(mono_root.glob("*.npy")):
            raise SystemExit(
                f"Mono-depth priors missing under {mono_root} - run `splatlab depth "
                f"{scene_dir}` before training with --mono-depth-reg."
            )
        overrides["mono_depth_root"] = mono_root

    with stage("Train", f"{representation} on {scene_dir.name}"
                        + (" (+language features)" if language_features else "")):
        run_training(
            representation=representation,
            data_dir=scene_dir,
            result_dir=result_dir,
            packed=packed,
            max_steps=max_steps,
            language_features=language_features,
            **overrides,
        )
        summary("Training complete", {"representation": representation,
                                      "language_features": language_features,
                                      "result_dir": result_dir, "max_steps": max_steps})

    ply_dir = result_dir / "ply"
    if ply_dir.exists():
        ok(f"Splat ply(s) at {ply_dir}")
    else:
        warn(f"No ply/ dir under {result_dir}; check gsplat export settings.")
    return result_dir
