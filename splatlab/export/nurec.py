"""Gaussians -> NuRec `.nurec` blob, and the `Volume` prim that points at it.

IsaacSim renders splats through NVIDIA's NuRec plugin, which reads a `.nurec` file:
gzipped msgpack holding the gaussian tensors as raw float16, plus a renderer config.
The schema comes from `threedgrut.export.nurec_templates.fill_3dgut_template`
(installed via `splatlab/thirdparty`, see its pyproject for why).

We do NOT drive 3dgrut's own exporter. Upstream's `ply_to_usd` script builds a
`MixtureOfGaussians` purely to read a ply and expose getters, which drags in hydra,
dataclasses_json and the CUDA tracers -- a second conda env and a GPU for what is a
pure array shuffle. Reading the arrays ourselves keeps the whole pipeline in one env
with no GPU, and lets the input be a gsplat CHECKPOINT (the native format; the ply is
optional and often not even written, `save_ply: false`).

Correctness of that shortcut is not assumed: `tests/test_nurec_golden.py` rebuilds the
tensors for a ply that 3dgrut already converted and asserts the float16 bytes are
IDENTICAL, which pins the fiddly SH layout below.

The USD side is re-authored here too (mirroring `threedgrut/export/usd_util.py:91-208`)
rather than referencing 3dgrut's `gauss.usda`, because we need to retarget the asset
path to a sibling `.nurec` and optionally override the crop bounds.
"""
from __future__ import annotations

import gzip
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

# NuRec stores gaussians in the ply/checkpoint frame and puts this fixed matrix on the
# Volume prim to reach USD's frame (`usd_util.py:141-152`; the ply path leaves
# `normalizing_transform` identity, so `corrected_matrix` is exactly this).
# Row-vector convention: (x, y, z) -> (-x, -z, -y). det = +1, and it is an involution
# (CONV @ CONV == I), which `crop_bounds(mode="mesh")` relies on.
#
# The collision mesh gets the SAME matrix, which is what co-registers the two branches:
# both come out of the same gsplat-normalized world, so no hand alignment is needed.
CONV = np.array(
    [[-1.0, 0.0, 0.0, 0.0],
     [0.0, 0.0, -1.0, 0.0],
     [0.0, -1.0, 0.0, 0.0],
     [0.0, 0.0, 0.0, 1.0]]
)

# Renderer parameters baked into every .nurec, frozen from the configs 3dgrut's
# ply->usdz path resolves: configs/render/3dgut.yaml (particle_kernel_degree,
# particle_kernel_min_response, min_transmittance, and the whole splat block),
# configs/render/3dgrt.yaml (density_clamping, radiance_sph_degree) and
# configs/base_gs.yaml (activations). Verified against the reference
# swivel_and_coat.nurec, which matches these values exactly.
NUREC_RENDER_PARAMS: Dict[str, Any] = {
    "density_activation": "sigmoid",
    "scale_activation": "exp",
    "rotation_activation": "normalize",
    "density_kernel_degree": 2,
    "density_kernel_density_clamping": True,
    "density_kernel_min_response": 0.0113,
    "radiance_sph_degree": 3,
    "transmittance_threshold": 0.0001,
    "global_z_order": True,
    "n_rolling_shutter_iterations": 5,
    "ut_alpha": 1.0,
    "ut_beta": 2.0,
    "ut_kappa": 0.0,
    "ut_require_all_sigma_points": False,
    "image_margin_factor": 0.1,
    "rect_bounding": True,
    "tight_opacity_bounding": True,
    "tile_based_culling": True,
    "k_buffer_size": 0,
}

# Copied from usd_util.py:123-133; IsaacSim reads these off the root layer.
RENDER_SETTINGS = {
    "rtx:rendermode": "RaytracedLighting",
    "rtx:directLighting:sampledLighting:samplesPerPixel": 8,
    "rtx:post:histogram:enabled": False,
    "rtx:post:registeredCompositing:invertToneMap": True,
    "rtx:post:registeredCompositing:invertColorCorrection": True,
    "rtx:material:enableRefraction": False,
    "rtx:post:tonemap:op": 2,
    "rtx:raytracing:fractionalCutoutOpacity": False,
    "rtx:matteObject:visibility:secondaryRays": True,
}


def _sh_degree_from_coeffs(n_coeffs: int) -> int:
    """Active SH degree from the number of higher-order coefficients per channel.

    NuRec's `n_active_features` is the SH degree: 15 coefficients -> (3+1)^2-1 -> 3.
    """
    deg = int(round((n_coeffs + 1) ** 0.5)) - 1
    if (deg + 1) ** 2 - 1 != n_coeffs:
        raise SystemExit(f"unexpected SH coefficient count {n_coeffs} (not (d+1)^2-1)")
    return deg


def read_ckpt_gaussians(path: str | Path) -> Dict[str, Any]:
    """Read a gsplat checkpoint (`{"step", "splats": {...}}`) into NuRec arrays.

    This is the preferred input: it is what training writes, it is lossless, and the
    ply is frequently absent (`save_ply: false`). Extra entries in `splats` are
    ignored on purpose -- feature-head runs also carry `language_features`, which has
    no place in the NuRec representation.

    All arrays are PREACTIVATION, matching what the ply stores and what the NuRec
    config's activations (sigmoid/exp/normalize) expect to be applied at render time.
    """
    import torch

    path = Path(path)
    ckpt = torch.load(str(path), map_location="cpu")
    splats = ckpt["splats"] if "splats" in ckpt else ckpt
    missing = {"means", "quats", "scales", "opacities", "sh0", "shN"} - set(splats)
    if missing:
        raise SystemExit(f"{path}: checkpoint missing splat keys {sorted(missing)}")

    n = splats["means"].shape[0]
    shN = splats["shN"].numpy()  # [N, K, 3] coefficient-major
    # gsplat's [N, K, 3] is already (coeff, channel); flattening reproduces the layout
    # init_from_ply builds from the ply's channel-major f_rest via its transpose.
    specular = shN.reshape(n, -1)
    return {
        "positions": splats["means"].numpy(),
        "rotations": splats["quats"].numpy(),
        "scales": splats["scales"].numpy(),
        "densities": splats["opacities"].numpy().reshape(n, 1),
        "features_albedo": splats["sh0"].numpy().reshape(n, 3),
        "features_specular": specular,
        "n_active_features": _sh_degree_from_coeffs(shN.shape[1]),
    }


def read_ply_gaussians(path: str | Path) -> Dict[str, Any]:
    """Read a standard 3DGS ply into NuRec arrays.

    Mirrors `threedgrut/model/model.py:713-775 init_from_ply` exactly, including the
    SH transpose: the ply stores `f_rest` channel-major ([3, K] flattened), while
    NuRec wants coefficient-major, hence the reshape/transpose below. Getting this
    backwards silently corrupts view-dependent color, so it is pinned by the golden test.

    Uses plyfile like upstream, which materializes the file; a multi-GB ply will peak
    at several GB of RAM. Prefer a checkpoint when one exists.
    """
    from plyfile import PlyData

    el = PlyData.read(str(path)).elements[0]
    n = el.count

    def _sorted(prefix: str) -> list[str]:
        names = [p.name for p in el.properties if p.name.startswith(prefix)]
        return sorted(names, key=lambda s: int(s.split("_")[-1]))

    positions = np.stack([el["x"], el["y"], el["z"]], axis=1)
    densities = np.asarray(el["opacity"])[..., None]
    albedo = np.stack([el["f_dc_0"], el["f_dc_1"], el["f_dc_2"]], axis=1)

    rest = _sorted("f_rest_")
    if rest:
        specular = np.zeros((n, len(rest)))
        for i, name in enumerate(rest):
            specular[:, i] = np.asarray(el[name])
        k = len(rest) // 3
        specular = specular.reshape(n, 3, k).transpose(0, 2, 1).reshape(n, k * 3)
        degree = _sh_degree_from_coeffs(k)
    else:
        # DC only: NuRec still expects the specular block, zero-filled at degree 3.
        degree = 3
        specular = np.zeros((n, ((degree + 1) ** 2 - 1) * 3))

    scales = np.stack([np.asarray(el[nm]) for nm in _sorted("scale_")], axis=1)
    rotations = np.stack([np.asarray(el[nm]) for nm in _sorted("rot")], axis=1)
    return {
        "positions": positions,
        "rotations": rotations,
        "scales": scales,
        "densities": densities,
        "features_albedo": albedo,
        "features_specular": specular,
        "n_active_features": degree,
    }


def read_gaussians(path: str | Path) -> Dict[str, Any]:
    """Dispatch on suffix: `.pt`/`.pth` -> checkpoint, `.ply` -> ply."""
    path = Path(path)
    if path.suffix.lower() in (".pt", ".pth"):
        return read_ckpt_gaussians(path)
    if path.suffix.lower() == ".ply":
        return read_ply_gaussians(path)
    raise SystemExit(f"{path}: expected a .pt checkpoint or a .ply, got {path.suffix!r}")


def write_nurec(arrays: Dict[str, Any], dest: str | Path) -> Path:
    """Serialize gaussians to `dest` as a NuRec blob.

    gzip at compresslevel=0 (framing only, no compression) to match
    `usdz_exporter.py:122-130` -- the plugin expects a gzip container, and the payload
    is float16 that compresses poorly anyway.
    """
    from threedgrut.export.nurec_templates import fill_3dgut_template

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    import msgpack

    template = fill_3dgut_template(
        positions=arrays["positions"],
        rotations=arrays["rotations"],
        scales=arrays["scales"],
        densities=arrays["densities"],
        features_albedo=arrays["features_albedo"],
        features_specular=arrays["features_specular"],
        n_active_features=arrays["n_active_features"],
        **NUREC_RENDER_PARAMS,
    )
    with open(dest, "wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=0) as gz:
            gz.write(msgpack.packb(template))
    return dest


def extract_nurec(usdz: str | Path, dest: str | Path) -> Path:
    """Copy the `.nurec` member out of an existing 3dgrut usdz (the `--usdz` path).

    Lets previously exported assets be re-assembled without re-serializing gaussians.
    Streamed, since the member can be gigabytes.
    """
    usdz, dest = Path(usdz), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(usdz) as zf:
        members = [i.filename for i in zf.infolist() if i.filename.endswith(".nurec")]
        if not members:
            raise SystemExit(f"{usdz}: no .nurec member (not a 3dgrut usdz?)")
        with zf.open(members[0]) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)
    return dest


def crop_bounds(
    positions: np.ndarray,
    mode: str = "full",
    percentile: float = 1.0,
    mesh_points: np.ndarray | None = None,
    pad: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) for `omni:nurec:crop:*`, in the gaussian (pre-CONV) frame.

    The plugin renders only gaussians whose centers fall inside this AABB. It is
    render-time and non-destructive: the gaussians stay in the blob, the file size is
    unchanged, and the numbers remain editable in the GUI afterwards.

    `full` reproduces 3dgrut (the exact AABB, cropping nothing) and is the default so
    export never silently hides geometry. `percentile` clips each axis to
    [p, 100-p], which suppresses floaters -- scenes reconstructed from unconstrained
    regions can have ~1% of gaussians stretch the box by 10x and render as haze.
    `mesh` uses the collision mesh's AABB instead, so the visible splat matches the
    collidable region; the mesh points are given in mesh-local space and pushed
    through CONV to reach the gaussian frame (CONV is its own inverse).
    """
    if mode == "full":
        return positions.min(axis=0), positions.max(axis=0)
    if mode == "percentile":
        lo = np.percentile(positions, percentile, axis=0)
        hi = np.percentile(positions, 100.0 - percentile, axis=0)
        return lo, hi
    if mode == "mesh":
        if mesh_points is None:
            raise SystemExit("--crop mesh needs a collision mesh (--mesh-obj)")
        # Mesh and gaussians share the source frame (both come out of the same
        # gsplat-normalized world), so the mesh AABB is already in gaussian space.
        pts = np.asarray(mesh_points)
        return pts.min(axis=0) - pad, pts.max(axis=0) + pad
    raise SystemExit(f"unknown crop mode {mode!r}")


def author_gauss(
    stage, root_path: str, nurec_rel: str, extent, crop, transform=None
) -> None:
    """Author `<root>/gauss` Xform -> `gauss` Volume -> two OmniNuRecFieldAsset children.

    Attribute-for-attribute port of `threedgrut/export/usd_util.py:130-207`.
    `OmniNuRecFieldAsset` has no schema in usd-core, so these are `custom` opinions --
    they round-trip fine, but nothing validates the names, which is why verify.py
    diffs them against a known-good reference asset.

    `transform` is the gaussian-frame -> USD-world matrix; the collision mesh gets the
    same one, which is what co-registers the branches. Defaults to CONV (3dgrut's
    Y-up assumption) only as a fallback -- callers should pass a detected transform.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdVol

    if transform is None:
        transform = CONV
    (cmin, cmax), (emin, emax) = crop, extent
    UsdGeom.Xform.Define(stage, root_path)
    vol = UsdVol.Volume.Define(stage, f"{root_path}/gauss")
    prim = vol.GetPrim()

    vol.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(transform, dtype=float).flatten()))
    prim.CreateAttribute("omni:nurec:isNuRecVolume", Sdf.ValueTypeNames.Bool).Set(True)
    # False so the Volume's own transform (CONV, plus whatever the parents add) applies.
    prim.CreateAttribute("omni:nurec:useProxyTransform", Sdf.ValueTypeNames.Bool).Set(False)

    density_path = f"{root_path}/gauss/density_field"
    emissive_path = f"{root_path}/gauss/emissive_color_field"
    density = stage.DefinePrim(density_path, "OmniNuRecFieldAsset")
    emissive = stage.DefinePrim(emissive_path, "OmniNuRecFieldAsset")
    vol.CreateFieldRelationship("density", density_path)
    vol.CreateFieldRelationship("emissiveColor", emissive_path)

    for field, name, dtype in (
        (density, "density", "float"),
        (emissive, "emissiveColor", "float3"),
    ):
        field.CreateAttribute("filePath", Sdf.ValueTypeNames.Asset).Set(nurec_rel)
        field.CreateAttribute("fieldName", Sdf.ValueTypeNames.Token).Set(name)
        field.CreateAttribute("fieldDataType", Sdf.ValueTypeNames.Token).Set(dtype)
        field.CreateAttribute("fieldRole", Sdf.ValueTypeNames.Token).Set(name)

    # Identity color-correction matrix rows.
    for chan, row in (("R", (1, 0, 0, 0)), ("G", (0, 1, 0, 0)), ("B", (0, 0, 1, 0))):
        emissive.CreateAttribute(
            f"omni:nurec:ccm{chan}", Sdf.ValueTypeNames.Float4
        ).Set(Gf.Vec4f(*[float(v) for v in row]))

    prim.GetAttribute("extent").Set([Gf.Vec3f(*map(float, emin)), Gf.Vec3f(*map(float, emax))])
    prim.CreateAttribute("omni:nurec:offset", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    prim.CreateAttribute("omni:nurec:crop:minBounds", Sdf.ValueTypeNames.Float3).Set(
        Gf.Vec3f(*map(float, cmin))
    )
    prim.CreateAttribute("omni:nurec:crop:maxBounds", Sdf.ValueTypeNames.Float3).Set(
        Gf.Vec3f(*map(float, cmax))
    )
    prim.CreateRelationship("proxy")  # empty, forward-compat (usd_util.py:206)
