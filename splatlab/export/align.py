"""Best-effort world-frame leveling for the exported asset.

The legacy workflow levelled the scene by hand in the IsaacSim GUI ("clean CRAL needed
180 degrees of rotation around X and Z", per ENV_CREATION_GUIDE.md). Splat/mesh
co-registration is now exact (both branches carry CONV, see nurec.CONV), so the only
thing left to guess is where the floor is -- which we can fit.

This is deliberately BEST-EFFORT. A few degrees of residual tilt or a small floor
offset do not matter for the intended use, and the result is authored as a
translate/orient/scale triple on the root prim so it stays easy to nudge in the GUI.
When the fit looks untrustworthy we warn and fall back to identity rather than
shipping a scene tipped on its side.

SCALE is not this module's job. Training un-normalizes on save
(`splatlab/utils/transform.py`), so checkpoints already carry source-world units and
the exporter's `--scale` defaults to 1.0; it is only needed for legacy checkpoints
stored in the normalized training frame.
"""
from __future__ import annotations

import numpy as np

from ..console import info, warn

# Beyond this the fit is more likely a wall than a floor; fall back to identity.
MAX_TILT_DEG = 30.0
# Fit only the lowest slice of the scene, so large ceilings/tables cannot win RANSAC.
LOW_FRACTION = 0.2
# The thinnest axis must be at least this much thinner than the next one before we
# believe it is the up axis. Below it the scene is not floor-dominated (an isolated
# object, say) and guessing would be worse than assuming the frame is already Z-up.
UP_CONFIDENCE_RATIO = 1.5


def detect_source_up(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Guess which axis of the source frame points up. Returns (unit vector, confidence).

    A ground-based scan is much thinner vertically than horizontally, so the axis with
    the smallest extent is up; percentile extents keep floaters from skewing it. The
    sign comes from where the mass sits: geometry piles up just above the floor and
    thins out toward the ceiling, so the median falls below the midpoint on the axis
    when it points up.

    This matters because splatlab and 3dgrut disagree about the source frame. gsplat
    trains with `normalize_world_space: true`, which aligns principal axes and yields a
    Z-up world; 3dgrut's exporter assumes a raw COLMAP ply and hardcodes the Y-up
    conversion (nurec.CONV). Applying CONV to a gsplat scene tips it on its side --
    which is exactly what the ground-plane fit reports as a ~70-90 degree "tilt".
    Checked against the hand-built reference: this returns -Y for the legacy
    eway_small mesh, which is the direction CONV encodes.

    Confidence is the ratio of the second-thinnest extent to the thinnest; 1.0 means
    the scene is isotropic and the answer is meaningless.
    """
    pts = np.asarray(points, dtype=np.float64)
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    extent = hi - lo
    order = np.argsort(extent)
    axis = int(order[0])
    confidence = float(extent[order[1]] / max(extent[axis], 1e-9))

    midpoint = 0.5 * (lo[axis] + hi[axis])
    sign = 1.0 if np.median(pts[:, axis]) < midpoint else -1.0
    up = np.zeros(3)
    up[axis] = sign
    return up, confidence


def frame_transform(up: np.ndarray) -> np.ndarray:
    """4x4 (row-vector) proper rotation taking `up` onto +Z.

    Only the up direction is recoverable from geometry; the remaining heading about
    that axis is arbitrary, so this picks the minimal rotation. Always det = +1 -- a
    reflection here would mirror the gaussians.
    """
    up = np.asarray(up, dtype=np.float64)
    up = up / (np.linalg.norm(up) + 1e-12)
    target = np.array([0.0, 0.0, 1.0])

    dot = float(np.clip(up @ target, -1.0, 1.0))
    if dot > 1 - 1e-9:
        rot = np.eye(3)
    elif dot < -1 + 1e-9:
        # Antiparallel: 180 degrees about any perpendicular axis.
        rot = np.diag([1.0, -1.0, -1.0])
    else:
        from scipy.spatial.transform import Rotation

        axis = np.cross(up, target)
        axis /= np.linalg.norm(axis)
        rot = Rotation.from_rotvec(axis * np.arccos(dot)).as_matrix()

    xf = np.eye(4)
    xf[:3, :3] = rot.T  # row-vector convention: v' = v @ xf
    return xf


def fit_ground_plane(
    points: np.ndarray,
    distance_threshold: float = 0.05,
    ransac_n: int = 3,
    num_iterations: int = 2000,
) -> tuple[np.ndarray, float]:
    """RANSAC-fit a plane, returning (unit normal, offset d) for n.x + d = 0.

    Same open3d primitive as `segment/language_seg.py:63-94 estimate_ground`, but that
    one targets feature-splatting's Y-up convention and returns a ready-made (R, T);
    USD is Z-up here, so this returns the raw plane and lets the caller build the
    transform. `distance_threshold` defaults to a mesh-appropriate 0.05 rather than
    that function's 0.005, which is tuned for gaussian centers.
    """
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    (a, b, c, d), _inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations,
    )
    normal = np.array([a, b, c], dtype=np.float64)
    norm = np.linalg.norm(normal)
    if norm < 1e-12:
        raise ValueError("degenerate plane fit")
    return normal / norm, float(d) / float(norm)


def level_transform(points: np.ndarray, drop_to_zero: bool = True) -> np.ndarray:
    """4x4 (row-vector) transform putting the fitted floor flat at z = 0.

    `points` must already be in the frame the transform will sit above -- i.e. mesh
    vertices pushed through CONV, since the root prim is a parent of the CONV ops.

    Returns identity (with a warning) when the fit fails or implies a tilt larger than
    MAX_TILT_DEG, on the grounds that no leveling beats wrong leveling.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        warn("auto-level: too few mesh vertices to fit a floor; skipping.")
        return np.eye(4)

    # Restrict to the lowest slice so the fit cannot latch onto a ceiling or tabletop.
    z_cut = np.quantile(pts[:, 2], LOW_FRACTION)
    low = pts[pts[:, 2] <= z_cut]
    if len(low) < 3:
        low = pts

    try:
        normal, d = fit_ground_plane(low)
    except Exception as exc:  # degenerate geometry, open3d failure
        warn(f"auto-level: ground-plane fit failed ({exc}); leaving frame unchanged.")
        return np.eye(4)

    up = np.array([0.0, 0.0, 1.0])
    if normal @ up < 0:  # orient the normal upward before measuring tilt
        normal, d = -normal, -d

    tilt = np.degrees(np.arccos(np.clip(normal @ up, -1.0, 1.0)))
    if tilt > MAX_TILT_DEG:
        warn(f"auto-level: fitted floor is {tilt:.1f} deg off vertical (> {MAX_TILT_DEG:.0f}); "
             "that is more likely a wall than a floor, leaving frame unchanged.")
        return np.eye(4)

    axis = np.cross(normal, up)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        rot = np.eye(3)
    else:
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_rotvec((axis / axis_norm) * np.radians(tilt)).as_matrix()

    xf = np.eye(4)
    xf[:3, :3] = rot.T  # row-vector convention: v' = v @ xf
    if drop_to_zero:
        floor_z = (pts @ rot.T)[:, 2].min()
        xf[3, 2] = -floor_z
    info(f"auto-level: floor tilt {tilt:.2f} deg corrected"
         + (f", floor dropped to z=0 (was {floor_z:.3f})" if drop_to_zero else ""))
    return xf


def author_root_transform(prim, transform: np.ndarray, scale: float = 1.0,
                          orient: tuple[float, float, float, float] | None = None,
                          translate: tuple[float, float, float] | None = None) -> None:
    """Write `transform` (+ uniform scale) onto a prim as translate/orient/scale.

    Decomposed into the three named ops rather than a raw matrix so the values are
    readable and draggable in the IsaacSim GUI, matching how the hand-built reference
    assets are authored. `orient` (w, x, y, z) and `translate`, when given, are written
    to their ops as-is instead of the ones decomposed from `transform` -- no matrix
    round-trip, so values read off an existing asset reproduce it bit for bit.
    """
    from pxr import Gf, UsdGeom

    from scipy.spatial.transform import Rotation

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()

    if translate is None:
        translate = transform[3, :3]
    if orient is None:
        x, y, z, w = Rotation.from_matrix(transform[:3, :3].T).as_quat()
        orient = (w, x, y, z)

    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, translate)))
    w, x, y, z = (float(v) for v in orient)
    xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    xform.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
