"""Structure-from-Motion through pycolmap (no dynamic-object masking).

Reference only (NOT ported verbatim): Vid2Sim's `tools/run_sfm.py`. We own each step
here so it is tunable. Everything runs through the `pycolmap` in the splatlab env, so
no colmap/glomap modules are needed.

Pipeline (static scenes):
    extract_features -> {sequential (+ loop detection)|exhaustive} matching
    -> global_mapping (glomap) -> undistort_images

Loop detection is on by default for sequential matching. Without it the view graph is a
band in which each frame only knows its `overlap` neighbours: there are no global
constraints, and the mapper hinges the trajectory into misregistered fragments. Loop
detection adds vocabulary-tree retrieval pairs whenever the capture revisits a place.

Layout::

    SCENE/
    |-- images/            # undistorted images (what training reads)
    |-- sparse/0/          # undistorted model (gsplat's COLMAP parser)
    `-- distorted/
        |-- database.db    # features + matches
        |-- sparse/0/      # the mapper's model, in the original (distorted) camera
        `-- images/        # the original frames, moved here by undistortion

A re-run reads `distorted/images/` when it exists, so SfM always sees the originals.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ..console import info, ok, stage, summary, warn

VOCAB_CACHE = Path.home() / ".cache" / "colmap"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def default_vocab_tree() -> Path | None:
    """The faiss vocabulary tree in COLMAP's download cache, if one is there."""
    hits = sorted(VOCAB_CACHE.glob("*vocab_tree_faiss*.bin"))
    return hits[-1] if hits else None


def _image_size(images: Path) -> tuple[int, int]:
    from PIL import Image

    for f in sorted(images.iterdir()):
        if f.suffix.lower() in IMAGE_EXTS:
            with Image.open(f) as im:
                return im.size
    raise SystemExit(f"No images found in {images}")


def run_sfm(
    scene_dir: str | Path,
    camera_model: str = "OPENCV",
    matcher: str = "sequential",
    use_gpu: bool = True,
    single_camera: bool = True,
    overlap: int = 40,
    loop_detection: bool = True,
    vocab_tree: str | Path | None = None,
    focal_mm_equiv: float | None = None,
) -> Path:
    """Recover poses + sparse point cloud for `SCENE/images` -> `SCENE/sparse/0`.

    Args:
        matcher: "sequential" (video frames) or "exhaustive" (unordered photos).
        overlap: sequential window; each frame is matched to the next `overlap` frames.
        loop_detection: add vocabulary-tree loop-closure pairs (sequential only).
        vocab_tree: faiss vocab tree; defaults to the one in ~/.cache/colmap.
        focal_mm_equiv: seed the focal from the lens' 35mm-equivalent focal length,
            as f_px = f_mm / 36 * width (refinement stays on). Without it COLMAP guesses
            1.2 * max(width, height), which is far too long for a phone's wide lens.
    """
    import pycolmap

    scene_dir = Path(scene_dir)
    distorted = scene_dir / "distorted"
    originals = distorted / "images"
    images = originals if originals.is_dir() else scene_dir / "images"
    if not images.is_dir():
        raise SystemExit(f"{scene_dir / 'images'} not found - run `frames` first.")
    if images == originals:
        info(f"reading the original frames from {originals} (an earlier run undistorted images/)")

    loop = loop_detection and matcher == "sequential"
    vocab = None
    if loop:
        vocab = Path(vocab_tree) if vocab_tree else default_vocab_tree()
        if vocab is None or not vocab.is_file():
            raise SystemExit(
                f"loop detection needs a faiss vocab tree; none found at "
                f"{vocab or VOCAB_CACHE}. Pass --vocab-tree PATH, or --no-loop-detection.")

    if use_gpu and not pycolmap.has_cuda:
        info("this pycolmap build has no CUDA; SIFT extraction and matching run on CPU")
    device = pycolmap.Device.auto if use_gpu else pycolmap.Device.cpu

    # Each run starts from scratch: a stale database would keep the previous camera
    # seed and pair set.
    db = distorted / "database.db"
    model_root = distorted / "sparse"
    db.unlink(missing_ok=True)
    shutil.rmtree(model_root, ignore_errors=True)
    model_root.mkdir(parents=True, exist_ok=True)

    n_img = sum(1 for f in images.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    pairing = (f"sequential overlap {overlap}, loop detection "
               f"{'ON' if loop else 'OFF'}" if matcher == "sequential" else "exhaustive")

    with stage("SfM", f"pycolmap + glomap ({pairing}, {camera_model})"):
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = camera_model
        if focal_mm_equiv is not None:
            w, h = _image_size(images)
            focal = focal_mm_equiv / 36.0 * w
            cam = pycolmap.Camera.create_from_model_id(
                1, pycolmap.CameraModelId(camera_model), focal, w, h)
            reader.camera_params = cam.params_to_string()
            info(f"focal seeded from {focal_mm_equiv:g}mm equiv: {focal:.1f} px at {w} wide "
                 f"(COLMAP's default guess would be {1.2 * max(w, h):.0f})")
        info(f"extract_features: {n_img} images, "
             f"{'single camera' if single_camera else 'one camera per image'}")
        pycolmap.extract_features(
            database_path=db, image_path=images,
            camera_mode=(pycolmap.CameraMode.SINGLE if single_camera
                         else pycolmap.CameraMode.PER_IMAGE),
            reader_options=reader, device=device,
        )

        match_opts = pycolmap.FeatureMatchingOptions()
        match_opts.max_num_matches = 16384
        if matcher == "sequential":
            pair_opts = pycolmap.SequentialPairingOptions()
            pair_opts.overlap = overlap
            pair_opts.quadratic_overlap = False
            pair_opts.loop_detection = loop
            if loop:
                pair_opts.vocab_tree_path = str(vocab)
                info(f"loop detection vocab tree: {vocab}")
            info(f"match_sequential: {pairing}")
            pycolmap.match_sequential(database_path=db, matching_options=match_opts,
                                      pairing_options=pair_opts, device=device)
        elif matcher == "exhaustive":
            info("match_exhaustive")
            pycolmap.match_exhaustive(database_path=db, matching_options=match_opts,
                                      device=device)
        else:
            raise SystemExit(f"unknown matcher {matcher!r}")

        info("global_mapping (glomap)")
        recs = pycolmap.global_mapping(database_path=db, image_path=images,
                                       output_path=model_root)
        if not recs:
            raise SystemExit("global_mapping produced no reconstruction")
        for i, r in sorted(recs.items()):
            info(f"  model {i}: {r.num_reg_images()}/{n_img} images, "
                 f"{r.num_points3D()} points")
        best = max(recs, key=lambda i: recs[i].num_reg_images())
        rec = recs[best]
        if len(recs) > 1:
            warn(f"{len(recs)} disconnected models; keeping model {best}, the largest")
        _drop_unanchored(rec, model_root / str(best))
        if rec.num_reg_images() < n_img:
            warn(f"{n_img - rec.num_reg_images()} of {n_img} images did not register")
        for cam in rec.cameras.values():
            info(f"camera {cam.camera_id}: {cam.model.name} {cam.width}x{cam.height} "
                 f"converged params {cam.params_to_string()}")

        _undistort(scene_dir, model_root / str(best), images)

        summary("SfM complete", {
            "model": scene_dir / "sparse" / "0",
            "registered": f"{rec.num_reg_images()}/{n_img}",
            "points": rec.num_points3D(),
            "originals": originals,
        })
    ok(f"Poses ready at {scene_dir / 'sparse' / '0'}")
    return scene_dir / "sparse" / "0"


def _drop_unanchored(rec, model: Path) -> None:
    """Deregister images that observe no 3D point, and rewrite the model.

    glomap can register an image from rotation averaging alone and still triangulate
    nothing in it; its position is then unconstrained (commerce1: one frame 831 units out
    while every other camera sat within 7). Training on that pose is noise, and `crop`'s
    default box is the camera-path extent, which one such camera blows up.
    """
    dropped = [im.name for im in rec.images.values()
               if im.has_pose and im.num_points3D == 0]
    if not dropped:
        return
    for im in list(rec.images.values()):
        if im.name in dropped:
            rec.deregister_frame(im.frame_id)
    rec.write(str(model))
    warn(f"deregistered {len(dropped)} image(s) with no triangulated points "
         f"(unconstrained position): {', '.join(sorted(dropped)[:10])}"
         f"{' ...' if len(dropped) > 10 else ''}")


def _undistort(scene_dir: Path, model: Path, images: Path) -> None:
    """Undistort into a staging dir, then swap it in: originals -> distorted/images/,
    undistorted -> images/ + sparse/0/."""
    import pycolmap

    staging = scene_dir / "undistorted"
    shutil.rmtree(staging, ignore_errors=True)
    opts = pycolmap.UndistortCameraOptions()
    opts.min_scale = 1.0
    info("undistort_images (min_scale 1)")
    pycolmap.undistort_images(output_path=staging, input_path=model, image_path=images,
                              output_type="COLMAP", undistort_options=opts)
    _consolidate_sparse(staging / "sparse")

    originals = scene_dir / "distorted" / "images"
    if images != originals:
        shutil.rmtree(originals, ignore_errors=True)
        images.rename(originals)
    else:
        shutil.rmtree(scene_dir / "images", ignore_errors=True)
    (staging / "images").rename(scene_dir / "images")
    shutil.rmtree(scene_dir / "sparse", ignore_errors=True)
    (staging / "sparse").rename(scene_dir / "sparse")
    shutil.rmtree(staging)


def _consolidate_sparse(sparse_dir: Path) -> None:
    """Ensure the model lives in `sparse/0/` (move stray top-level model files in)."""
    target = sparse_dir / "0"
    target.mkdir(parents=True, exist_ok=True)
    for entry in sparse_dir.iterdir():
        if entry.name == "0":
            continue
        shutil.move(str(entry), str(target / entry.name))
