"""splatlab command-line entry point.

    python -m splatlab.cli <command> [options]

Commands (run `... <command> --help` for options):
    frames    video -> frames -> size-normalized images/   (+ optional deblur)
    sfm       COLMAP + glomap poses -> sparse/0/
    train     gsplat 3DGS/2DGS/SuGaR training (+ language-feature head)
    depth     Depth-Anything-V2 per-image mono-depth priors -> mono_depth/
    crop      trim a trained splat to a region -> recon_*_crop/
    segment   open-vocabulary object extraction -> objects/<name>.ply
    mesh      collision-mesh extraction (tsdf2dgs | depth_tsdf | sugar)
    export    splat -> NuRec USD + assembled splat_env .usd
    view      view trained 2dgs or 3dgs'es

Heavy deps (torch/gsplat/open3d) are imported lazily per-command so light commands
(frames/sfm) work without a GPU stack.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _cmd_frames(a: argparse.Namespace) -> None:
    from .preprocess.frames import prepare_images

    prepare_images(
        a.scene, video=a.video, fps=a.fps,
        deblur_threshold=a.deblur_threshold, scale_factor=a.scale_factor,
    )


def _cmd_sfm(a: argparse.Namespace) -> None:
    from .preprocess.sfm import run_sfm

    run_sfm(
        a.scene, camera_model=a.camera, matcher=a.matcher,
        use_gpu=not a.no_gpu, single_camera=a.single_camera,
        overlap=a.overlap, loop_detection=a.loop_detection,
        vocab_tree=a.vocab_tree, focal_mm_equiv=a.focal_mm_equiv,
    )


def _cmd_train(a: argparse.Namespace) -> None:
    from .train.trainer import train_scene

    kw = dict(
        result_dir=a.result_dir,
        representation=a.representation,
        packed=a.packed,
        language_features=a.language_features,
        max_steps=a.max_steps,
        data_factor=a.data_factor,
        feature_dir=a.feature_root,
        mono_depth_reg=a.mono_depth_reg,
        mono_depth_lambda=a.mono_depth_lambda,
        mono_depth_root=a.mono_depth_root,
        unnormalize=a.unnormalize,
    )
    train_scene(a.scene, **kw)


def _cmd_crop(a: argparse.Namespace) -> None:
    from .utils.crop import crop_scene

    crop_scene(a.ckpt, out_dir=a.out_dir, bbox_str=a.bbox, scene_dir=a.scene_dir,
               margin=a.margin, scale=a.scale, opacity_range=a.opacity_range)


def _cmd_depth(a: argparse.Namespace) -> None:
    from .preprocess.depth import compute_depth_targets

    compute_depth_targets(
        a.scene, out_dir=a.out_dir, model_id=a.model_id, overwrite=a.overwrite
    )


def _cmd_features(a: argparse.Namespace) -> None:
    from .preprocess.features import compute_feature_targets

    compute_feature_targets(
        a.scene, out_dir=a.out_dir, part_level=a.part_level, overwrite=a.overwrite
    )


def _cmd_segment(a: argparse.Namespace) -> None:
    from .segment.language_seg import segment_object

    bbox = None
    if a.bbox is not None:
        bbox = tuple(float(x) for x in a.bbox.split(","))
        if len(bbox) != 6:
            raise SystemExit("--bbox needs 6 comma-separated values: xmin,ymin,zmin,xmax,ymax,zmax")

    segment_object(
        a.model, text=a.text, bg_text=a.bg_text, clip_threshold=a.clip_threshold,
        dbscan_eps=a.dbscan_eps, dbscan_neighbours=a.dbscan_neighbours,
        remove_ground_plane=a.remove_ground, ground_text=a.ground_text,
        ground_level=a.ground_level, bbox=bbox, rigid_object_name=a.rigid_object_name,
        out_dir=a.out_dir, interactive=a.interactive,
    )


def _cmd_mesh(a: argparse.Namespace) -> None:
    from .mesh.base import extract_mesh

    extract_mesh(
        a.model, method=a.method, voxel_size=a.voxel_size, max_depth=a.max_depth,
        sdf_trunc_voxels=a.sdf_trunc_voxels, cluster_to_keep=a.cluster_to_keep,
        surface_level=a.surface_level, decimation_target=a.vertices,
        poisson_depth=a.poisson_depth, n_total_points=a.n_total_points,
    )


def _floats(text: str | None, n: int, flag: str) -> tuple[float, ...] | None:
    if text is None:
        return None
    vals = tuple(float(v) for v in text.split(","))
    if len(vals) != n:
        raise SystemExit(f"{flag} needs {n} comma-separated numbers")
    return vals


def _cmd_export(a: argparse.Namespace) -> None:
    if a.verify_only:
        from .export.verify import verify_splat_env

        problems = verify_splat_env(a.verify_only, reference=a.reference, strict=False)
        for p in problems:
            print(f"[x] {p}")
        print(f"{a.verify_only}: {len(problems) or 'no'} problem(s)")
        raise SystemExit(1 if problems else 0)

    from .export.assemble_usd import export_scene

    export_scene(
        a.splat, a.mesh_obj, out=a.out, usdz=a.usdz, name=a.name,
        auto_level=a.auto_level, scale=a.scale, crop=a.crop,
        crop_percentile=a.crop_percentile, crop_pad=a.crop_pad,
        decimate=a.decimate, source_up=a.source_up, visible_mesh=a.visible_mesh,
        usda=a.usda, force=a.force,
        terrain_labels=a.terrain_labels, terrain_materials=a.terrain_materials,
        provenance=getattr(a, "_provenance", None),
        root_orient=_floats(a.root_orient, 4, "--root-orient"),
        root_translate=_floats(a.root_translate, 3, "--root-translate"),
    )

def _cmd_view(a: argparse.Namespace) -> None:
    from .view.simple_viewer_2dgs import main as view_2dgs
    from .view.simple_viewer_3dgs import main as view_3dgs

    if a.type == "2dgs":
        view_2dgs(0, 0, 1, args=a)
    else:
        view_3dgs(0, 0, 1, args=a)      # NO SUPPORT FOR LOCAL WORLD FRAMES/ MULTI GPU VIEWING


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="splatlab", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    # ffmpeg flags
    frames_parser = sub.add_parser("frames", help="video -> size-normalized images/")
    frames_parser.add_argument("scene", type=Path, help="scene root directory")
    frames_parser.add_argument("--video", type=Path, default=None, help="input video (else use SCENE/input)")
    frames_parser.add_argument("--fps", type=float, default=2.0)
    frames_parser.add_argument("--deblur-threshold", type=float, default=None,
                   dest="deblur_threshold", help="enable optional blur filtering")
    frames_parser.add_argument("--scale-factor", type=int, default=1, dest="scale_factor",
                   help="downscale all images by this integer factor before COLMAP + training")
    frames_parser.set_defaults(func=_cmd_frames)

    # sfm flags
    sfm_parser = sub.add_parser("sfm", help="pycolmap + glomap -> sparse/0")
    sfm_parser.add_argument("scene", type=Path)
    sfm_parser.add_argument("--camera", default="OPENCV")
    sfm_parser.add_argument("--matcher", default="sequential", choices=["sequential", "exhaustive"])
    sfm_parser.add_argument("--no-gpu", action="store_true", dest="no_gpu")
    sfm_parser.add_argument("--multi-camera", action="store_false", dest="single_camera",
                   help="one camera per image (default: all images share one camera)")
    sfm_parser.add_argument("--overlap", type=int, default=40,
                   help="sequential: match each frame to the next N frames")
    sfm_parser.add_argument("--no-loop-detection", action="store_false", dest="loop_detection",
                   help="sequential: skip vocab-tree loop closure (on by default; without it "
                        "the view graph is a band and the trajectory hinges into fragments)")
    sfm_parser.add_argument("--vocab-tree", type=Path, default=None, dest="vocab_tree",
                   help="faiss vocab tree for loop detection (default: ~/.cache/colmap)")
    sfm_parser.add_argument("--focal-mm-equiv", type=float, default=None, dest="focal_mm_equiv",
                   help="seed the focal from the lens' 35mm-equivalent focal length "
                        "(f_px = mm / 36 * width; e.g. 24 for an iPhone main camera at 1x)")
    sfm_parser.set_defaults(func=_cmd_sfm)

    # training flags
    train_parser = sub.add_parser("train", help="gsplat 3DGS/2DGS training")
    train_parser.add_argument("scene", type=Path)
    train_parser.add_argument("--result-dir", type=Path, default=None, dest="result_dir")
    train_parser.add_argument("--representation", default="3dgs", choices=["3dgs", "2dgs", "sugar"])
    train_parser.add_argument("--packed", action="store_true", help="low-memory rasterization")
    train_parser.add_argument("--language-features", action="store_true", dest="language_features",
                   help="train the distilled CLIP feature head")
    train_parser.add_argument("--feature-root", type=Path, default=None, dest="feature_root",
                   help="feature-target root from `splatlab features --out-dir` "
                        "(default SCENE/clip_features)")
    train_parser.add_argument("--max-steps", type=int, default=None, dest="max_steps",
                   help="training steps (default: 15000 for sugar, 30000 otherwise)")
    train_parser.add_argument("--data-factor", type=int, default=1, dest="data_factor",
                   help="downscale training images by this integer factor (uses images_<N>/)")
    train_parser.add_argument("--mono-depth-reg", action="store_true", dest="mono_depth_reg",
                   help="scale/shift-invariant mono-depth prior loss (3dgs only; "
                        "run `splatlab depth <scene>` first)")
    train_parser.add_argument("--mono-depth-lambda", type=float, default=0.1,
                   dest="mono_depth_lambda", help="weight for the mono-depth loss")
    train_parser.add_argument("--mono-depth-root", type=Path, default=None,
                   dest="mono_depth_root",
                   help="prior root from `splatlab depth --out-dir` (default SCENE/mono_depth)")
    train_parser.add_argument("--no-unnormalize", action="store_false", dest="unnormalize",
                   help="keep saved splats in the normalized training frame; by default "
                        "the world scale is restored so splats are life-sized and mesh "
                        "--voxel-size is in real units")
    train_parser.set_defaults(func=_cmd_train)

    # mono-depth prior flags
    depth_parser = sub.add_parser(
        "depth", help="Depth-Anything-V2 per-image mono-depth priors -> SCENE/mono_depth")
    depth_parser.add_argument("scene", type=Path, help="scene root (with images/ or color/)")
    depth_parser.add_argument("--out-dir", type=Path, default=None, dest="out_dir",
                   help="prior root (default SCENE/mono_depth)")
    depth_parser.add_argument("--model-id", default="depth-anything/Depth-Anything-V2-Large-hf",
                   dest="model_id",
                   help="HF depth-estimation model (use ...-Base-hf on small GPUs)")
    depth_parser.add_argument("--overwrite", action="store_true", help="recompute cached priors")
    depth_parser.set_defaults(func=_cmd_depth)

    # feature extraction flags
    features_parser = sub.add_parser("features", help="MaskCLIP + DINOv2 per-image distillation targets")
    features_parser.add_argument("scene", type=Path, help="scene root (with images/ or color/)")
    features_parser.add_argument("--out-dir", type=Path, default=None, dest="out_dir",
                   help="feature-target root (default SCENE/clip_features)")
    features_parser.add_argument("--part-level", action="store_true", dest="part_level",
                   help="also compute part-level CLIP crops (needed only for part_level decoder)")
    features_parser.add_argument("--overwrite", action="store_true", help="recompute cached targets")
    features_parser.set_defaults(func=_cmd_features)

    # segmentation flags
    segment_parser = sub.add_parser("segment", help="open-vocab object extraction")
    segment_parser.add_argument("model", type=Path, help="trained model dir")
    segment_parser.add_argument("--text", required=True,
                   help="foreground query, comma-separated for multiple, e.g. 'vase,flowers,plants'")
    segment_parser.add_argument("--bg-text", default="", dest="bg_text",
                   help="background objects to reject, comma-separated, e.g. 'tabletop,wooden table'")
    segment_parser.add_argument("--clip-threshold", type=float, default=0.6, dest="clip_threshold",
                   help="keep Gaussians with normalized CLIP similarity >= this (0-1)")
    segment_parser.add_argument("--dbscan-eps", type=float, default=None, dest="dbscan_eps",
                   help="DBSCAN neighbour distance (default: auto density estimate)")
    segment_parser.add_argument("--dbscan-neighbours", type=int, default=20, dest="dbscan_neighbours",
                   help="DBSCAN neighbourhood size (min_samples core-point density)")
    segment_parser.add_argument("--bbox", default=None,
                   help="pre-CLIP crop box 'xmin,ymin,zmin,xmax,ymax,zmax' (scene-wide if omitted); "
                        "with --interactive the box is edited live in an open3d window")
    segment_parser.add_argument("--remove-ground", action="store_true", dest="remove_ground",
                   help="RANSAC-fit a ground plane (from --ground-text) and drop points below it")
    segment_parser.add_argument("--ground-text", default="floor,ground", dest="ground_text",
                   help="comma-separated query locating the ground plane (with --remove-ground)")
    segment_parser.add_argument("--ground-level", type=float, default=0.0, dest="ground_level",
                   help="keep points above this height in the ground frame (with --remove-ground)")
    segment_parser.add_argument("--rigid-object-name", default=None, dest="rigid_object_name")
    segment_parser.add_argument("--out-dir", type=Path, default=None, dest="out_dir",
                   help="where to write objects/<name>.ply (default MODEL/objects)")
    segment_parser.add_argument("--interactive", action="store_true",
                   help="edit the crop box live, then tune threshold/bbox against an open3d preview")
    segment_parser.set_defaults(func=_cmd_segment)

    # crop flags
    crop_parser = sub.add_parser(
        "crop", help="crop a trained splat to a region of interest -> recon_*_crop/")
    crop_parser.add_argument("ckpt", type=Path, help="checkpoint to crop")
    crop_parser.add_argument("--out-dir", type=Path, default=None, dest="out_dir",
                   help="result dir to write (default SCENE/<recon>_crop)")
    crop_parser.add_argument("--bbox", default=None,
                   help="explicit box 'x0,y0,z0,x1,y1,z1' in checkpoint units")
    crop_parser.add_argument("--scene-dir", type=Path, default=None, dest="scene_dir",
                   help="scene with sparse/0 (default: two levels up from the ckpt)")
    crop_parser.add_argument("--margin", type=float, default=5.0,
                   help="with no --bbox: keep the camera-path box expanded by this much")
    crop_parser.add_argument("--scale", type=float, default=None,
                   help="override checkpoint-units-per-Parser-unit (read from the "
                        "checkpoint by default; only needed for hand-built inputs)")
    crop_parser.add_argument("--opacity-range", default=None, dest="opacity_range",
                   help="'lo,hi': also keep only gaussians with sigmoid(opacity) in "
                        "[lo, hi] (the viewer's opacity keep-range; recorded as "
                        "opacity_filter)")
    crop_parser.set_defaults(func=_cmd_crop)

    # mesh extraction flags
    mesh_parser = sub.add_parser("mesh", help="collision-mesh extraction")
    mesh_parser.add_argument("model", type=Path)
    mesh_parser.add_argument("--method", default="tsdf2dgs",
                   choices=["tsdf2dgs", "depth_tsdf", "sugar"])
    mesh_parser.add_argument("--voxel-size", type=float, default=0.05, dest="voxel_size")
    mesh_parser.add_argument("--max-depth", type=float, default=999.0, dest="max_depth",
                   help="ignore rendered depth beyond this (checkpoint units). Bounds "
                        "TSDF memory and keeps far background out of the mesh; important "
                        "on cropped splats, where empty regions render junk depth")
    mesh_parser.add_argument("--sdf-trunc-voxels", type=float, default=4.0,
                   dest="sdf_trunc_voxels",
                   help="TSDF truncation band, in voxels. Sets the thinnest structure "
                        "that survives fusion: anything thinner than ~2x the band "
                        "cancels out and is emitted as nothing. Lower it (~1.5) to keep "
                        "railings and wires, at the cost of a noisier surface; below ~1 "
                        "the surface breaks into holes")
    mesh_parser.add_argument("--cluster-to-keep", type=int, default=1000,
                   dest="cluster_to_keep",
                   help="keep only the N largest connected triangle clusters (a floor of "
                        "50 triangles always applies). Lower = more aggressive floater "
                        "removal; raise it if thin geometry fuses as small fragments and "
                        "is being culled")
    mesh_parser.add_argument("--vertices", type=int, default=None,
                   help="quadric-decimate the mesh to this many TRIANGLES (open3d's "
                        "target is a triangle count; a TSDF mesh has ~half as many "
                        "vertices). All methods. TSDF methods: off unless given, and the "
                        "output is named collision_<method>_decim<N>.obj so the full-res "
                        "mesh is kept. sugar: default 200000")
    # sugar-method options (ignored by the TSDF methods)
    mesh_parser.add_argument("--surface-level", type=float, default=0.3, dest="surface_level",
                   help="sugar: density level set defining the surface")
    mesh_parser.add_argument("--poisson-depth", type=int, default=10, dest="poisson_depth",
                   help="sugar: open3d Poisson reconstruction depth (6-8 = less noise)")
    mesh_parser.add_argument("--n-total-points", type=int, default=10_000_000,
                   dest="n_total_points",
                   help="sugar: total level-set points sampled across all views")
    mesh_parser.set_defaults(func=_cmd_mesh)

    # export to usd flags
    export_parser = sub.add_parser(
        "export", help="splat + mesh -> self-contained splat_env .usd (+ .nurec)")
    export_parser.add_argument("splat", type=Path, nargs="?", default=None,
                   help="gsplat checkpoint .pt (preferred) or 3DGS .ply")
    export_parser.add_argument("--mesh-obj", type=Path, default=None, dest="mesh_obj",
                   help="collision mesh .obj (default: newest ../mesh/collision_*.obj)")
    export_parser.add_argument("--out", type=Path, default=None,
                   help="output .usd path; the .nurec is written beside it")
    export_parser.add_argument("--name", default=None, help="asset stem (default: scene dir name)")
    export_parser.add_argument("--usdz", type=Path, default=None,
                   help="reuse the gaussians from an existing 3dgrut .usdz")
    export_parser.add_argument("--auto-level", action="store_true", dest="auto_level",
                   help="RANSAC-fit a ground plane to level the scene and drop the floor "
                        "to z=0; off by default since irregular terrain has no such plane")
    export_parser.add_argument("--scale", type=float, default=1.0,
                   help="uniform scale on the root prim. Checkpoints are life-sized in "
                        "reconstruction units; this is where a metric correction goes")
    export_parser.add_argument("--root-orient", default=None, dest="root_orient",
                   help="'w,x,y,z': root prim orientation, written as-is (e.g. a "
                        "leveling rotation); exclusive with --auto-level")
    export_parser.add_argument("--root-translate", default=None, dest="root_translate",
                   help="'x,y,z': root prim translation, written as-is")
    export_parser.add_argument("--crop", default="full", choices=["full", "percentile", "mesh"],
                   help="render-time crop of the splat (default full = crop nothing)")
    export_parser.add_argument("--crop-percentile", type=float, default=1.0,
                   dest="crop_percentile", help="with --crop percentile: per-axis percentile")
    export_parser.add_argument("--crop-pad", type=float, default=0.5, dest="crop_pad",
                   help="with --crop mesh: padding around the mesh AABB")
    export_parser.add_argument("--decimate", type=int, default=None,
                   help="decimate the collision mesh to this triangle count")
    export_parser.add_argument("--source-up", default="auto", dest="source_up",
                   choices=["auto", "x", "y", "z", "-x", "-y", "-z"],
                   help="up axis of the trained frame (default: detect from geometry; "
                        "gsplat scenes are Z-up, raw COLMAP plys are usually -Y)")
    export_parser.add_argument("--visible-mesh", action="store_true", dest="visible_mesh",
                   help="render the collision mesh instead of hiding it (for figures; "
                        "by default it is an invisible collision proxy behind the splat)")
    export_parser.add_argument("--terrain-labels", type=Path, default=None, dest="terrain_labels",
                   help="per-face terrain indices (<mesh>.terrain_labels.npy from the viewer's "
                        "terrain painter). Requires --terrain-materials and the exact painted "
                        "mesh as --mesh-obj; incompatible with --decimate")
    export_parser.add_argument("--terrain-materials", type=Path, default=None,
                   dest="terrain_materials",
                   help="index -> material table (<mesh>.terrain_materials.json). Requires "
                        "--terrain-labels. One physics material per used index under "
                        "/splat_env/materials, bound per face GeomSubset; friction combine "
                        "mode is always multiply; missing friction -> 1.0")
    export_parser.add_argument("--usda", action="store_true", help="write ascii .usda instead")
    export_parser.add_argument("--force", action="store_true", help="overwrite existing output")
    export_parser.add_argument("--verify-only", type=Path, default=None, dest="verify_only",
                   help="validate an existing .usd and exit")
    export_parser.add_argument("--reference", type=Path, default=None,
                   help="with --verify-only: diff NuRec attributes against this known-good asset")
    export_parser.set_defaults(func=_cmd_export)

    # view flags
    view_parser = sub.add_parser("view", help="Visualize splats (3d and 2dgs) with gsplats example viewer on a local port")
    view_parser.add_argument("--type", type=str, default="3dgs", help="3dgs or 2dgs")
    view_parser.add_argument("--ckpt", type=str, nargs="+", default=None, help="path to the .pt file")
    view_parser.add_argument("--port", type=int, default=8080, help="port for the viewer server")
    view_parser.add_argument("--with_ut", action="store_true", help="use uncentered transform")
    view_parser.add_argument("--output_dir", default="/dev/null", type=str, help="outputs for splat")
    view_parser.add_argument("--with_eval3d", default=False, action="store_true", help="use eval 3D")
    view_parser.add_argument("--mesh-obj", type=str, default=None,
                             help="3dgs only: collision mesh to display alongside the splat")
    view_parser.set_defaults(func=_cmd_view)

    return p


def main(argv: list[str] | None = None) -> None:
    import sys
    import time

    from . import provenance

    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)

    # Provenance: one record when the command starts and one when it ends, in the
    # scene's _tools/logs/provenance.jsonl. Never allowed to stop the command.
    log = provenance.log_path_for(provenance.target_path(args))
    start = provenance.record("start", command=args.command, argv=argv)
    args._provenance = start
    provenance.append(log, start)
    t0, code = time.monotonic(), 0
    try:
        args.func(args)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        raise
    except BaseException:
        code = 1
        raise
    finally:
        provenance.append(log, provenance.record(
            "end", command=args.command, argv=argv, exit_code=code,
            seconds=round(time.monotonic() - t0, 1),
        ))


if __name__ == "__main__":
    main()
