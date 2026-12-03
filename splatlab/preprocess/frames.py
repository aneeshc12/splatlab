"""Video -> frames, and frame-size normalization.

Scene layout produced/consumed by the pipeline::

    SCENE/
    |-- input/      # raw extracted (or user-provided) frames
    |-- images/     # frames fed to COLMAP + training (normalized + optionally downscaled)
    |-- distorted/  # SfM working dir + original images/ (created by preprocess.sfm)
    `-- sparse/0/   # final undistorted COLMAP model (created by preprocess.sfm)

`normalize_sizes` is a clean port of the legacy `enforce_image_size.py` (COLMAP wants
all images the same resolution), extended with an integer downscale `factor`. All
resizing happens HERE, in preprocessing, before SfM - so COLMAP runs on the smaller
images and training reads them directly (no train-time `data_factor`/`images_N`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from ..console import info, ok, stage, summary, track, warn

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")


# HDR -> bt709 SDR. Without it, HLG/PQ frames (the iPhone default) are written with the
# HDR transfer curve baked in: flat midtones and blown sunlit highlights.
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
           "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")   # HLG, PQ


def find_ffmpeg() -> str:
    """`ffmpeg` on PATH, else the static binary bundled with imageio_ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("ffmpeg is not on PATH and imageio_ffmpeg is not installed") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def is_hdr(ffmpeg: str, video: Path) -> bool:
    """Whether the first video stream uses an HDR transfer (read off `ffmpeg -i`;
    ffprobe is not bundled with imageio_ffmpeg)."""
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True)
    stream = next((ln for ln in r.stderr.splitlines() if "Video:" in ln), "")
    return any(t in stream for t in HDR_TRANSFERS)


def extract_frames(video: str | Path, out_dir: str | Path, fps: float = 2.0) -> Path:
    """Split a video into frames with ffmpeg at `fps` frames/sec -> `out_dir`.
    HDR sources are tone-mapped to bt709."""
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    hdr = is_hdr(ffmpeg, video)
    vf = f"fps={fps},{TONEMAP}" if hdr else f"fps={fps}"
    with stage("Frames", f"ffmpeg split {video.name} @ {fps} fps"
                         f"{', HDR -> bt709 tone mapped' if hdr else ''}"):
        cmd = [
            ffmpeg, "-hide_banner", "-i", str(video),
            "-vf", vf,
            "-qscale:v", "2",
            str(out_dir / "frame_%05d.jpg"),
        ]
        info(" ".join(cmd))
        subprocess.run(cmd, check=True)
        n = len(list(out_dir.glob("*.jpg")))
        summary("Frames extracted", {"video": video.name, "frames": n, "hdr": hdr, "out": out_dir})
    return out_dir


def normalize_sizes(in_dir: str | Path, out_dir: str | Path, factor: int = 1) -> Path:
    """Make every image one uniform size by CENTER-CROPPING to the shared min W*H,
    then optionally downscaling by an integer `factor`.

    COLMAP's single-camera model wants all images the same resolution. Rather than
    stretch-resizing odd-sized frames up to a common size (which distorts the aspect
    ratio of mismatched images and tends to produce reconstruction/training artifacts),
    we crop every image to the per-dimension minimum across the set: no resampling, no
    aspect distortion, just a few border pixels trimmed off the larger frames. The
    optional `factor` downscale is then a single clean LANCZOS resample. All of this
    happens here, before SfM, so COLMAP and training both consume the final images
    (no train-time data_factor / images_N step).
    """
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images: list[tuple[Path, tuple[int, int]]] = []
    for fpath in sorted(in_dir.iterdir()):
        if fpath.suffix.lower() not in VALID_EXTS:
            continue
        try:
            with Image.open(fpath) as im:
                size = im.size
        except Exception as e:  # noqa: BLE001 - skip unreadable images
            warn(f"skipping {fpath.name}: {e}")
            continue
        images.append((fpath, size))

    if not images:
        raise SystemExit(f"No images found in {in_dir}")

    # Per-dimension minimum -> the largest box that fits inside every image. When all
    # images already share one size, cropping is skipped entirely (only the optional
    # downscale runs).
    uniform = len({sz for _, sz in images}) == 1
    crop_w = min(w for _, (w, _h) in images)
    crop_h = min(h for _, (_w, h) in images)
    target = (round(crop_w / factor), round(crop_h / factor))
    label = f"uniform {crop_w}x{crop_h} (no crop)" if uniform else f"crop -> {crop_w}x{crop_h}"
    if factor > 1:
        label += f" -> /{factor} -> {target[0]}x{target[1]}"
    with stage("Normalize sizes", label):
        cropped = downscaled = 0
        for fpath, (w, h) in track(images, "normalizing"):
            with Image.open(fpath) as im:
                if not uniform and (w, h) != (crop_w, crop_h):
                    left, top = (w - crop_w) // 2, (h - crop_h) // 2
                    im = im.crop((left, top, left + crop_w, top + crop_h))
                    cropped += 1
                if factor > 1:
                    im = im.resize(target, Image.LANCZOS)
                    downscaled += 1
                im.save(out_dir / fpath.name)
        summary(
            "Sizes normalized",
            {"crop_size": f"{crop_w}x{crop_h}", "final_size": f"{target[0]}x{target[1]}",
             "factor": factor, "total": len(images),
             "cropped": cropped, "downscaled": downscaled, "out": out_dir},
        )
    return out_dir


def prepare_images(
    scene_dir: str | Path,
    video: str | Path | None = None,
    fps: float = 2.0,
    deblur_threshold: float | None = None,
    scale_factor: int = 1,
) -> Path:
    """End-to-end image prep: (optional video -> input/) -> (optional deblur) -> images/.

    - If `video` is given, frames are extracted into `SCENE/input/`.
      Otherwise `SCENE/input/` is expected to already hold frames.
    - If `deblur_threshold` is set, blurry frames are filtered (off by default).
    - Final frames are made uniform (center-crop to shared min) and, if `scale_factor`
      > 1, downscaled by that integer factor; they land in `SCENE/images/` (what COLMAP
      AND training read). Downscaling here means SfM runs on the smaller images and no
      train-time data_factor is needed.
    """
    scene_dir = Path(scene_dir)
    input_dir = scene_dir / "input"

    if video is not None:
        extract_frames(video, input_dir, fps=fps)
    elif not input_dir.exists() or not any(input_dir.iterdir()):
        raise SystemExit(
            f"No video given and {input_dir} is empty. Place frames there or pass --video."
        )

    src = input_dir
    if deblur_threshold is not None:
        from .deblur import filter_blurry

        sharp_dir = scene_dir / "sharp"
        filter_blurry(input_dir, sharp_dir, threshold=deblur_threshold)
        src = sharp_dir

    images_dir = scene_dir / "images"
    normalize_sizes(src, images_dir, factor=scale_factor)
    ok(f"Images ready at {images_dir}")
    return images_dir
