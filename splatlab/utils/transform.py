"""Undo gsplat's world normalization so saved splats are life-sized.

Training runs with `normalize_world_space: true`: the COLMAP world is rotated so the
camera-estimated up axis becomes +Z, recentered on the cameras, aligned to its
principal axes, and **rescaled so the median camera distance is 1**
(`datasets/normalize.py::similarity_from_cameras`). That last step is the problem --
it throws away real-world scale, so a `--voxel-size 0.05` at mesh time means "5% of the
median camera distance", not 5 cm, and the exported asset is not life-sized.

`Parser.transform` is the resulting 4x4 similarity (original -> normalized). Undoing
its scale restores the source units; the trainers store the transform in the checkpoint
either way, so nothing is lost.

WHY ONLY THE SCALE IS UNDONE BY DEFAULT
---------------------------------------
The rotation and translation are deliberately kept:

1. They are an improvement, not a distortion. COLMAP's frame has arbitrary orientation;
   the normalization makes the world gravity-aligned and Z-up, which is what USD wants.
   Undoing it would hand the exporter an arbitrarily-tilted scene and break the up-axis
   detection in `export/align.py`, which resolves up to a coordinate axis.
2. Rotating the world means rotating the spherical harmonics with it. The degree-0 term
   is rotation-invariant, but bands 1-3 are not: reusing them unrotated silently points
   every view-dependent highlight in the wrong direction. Scaling and translating need
   no such correction.

`mode="full"` is therefore NOT offered rather than offered-but-subtly-wrong. The stored
transform makes it recoverable later if the SH rotation is ever implemented.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

# Column-vector convention throughout, matching datasets/normalize.py:
#   p' = M[:3, :3] @ p + M[:3, 3]


def similarity_scale(matrix: np.ndarray) -> float:
    """Uniform scale factor of a similarity transform (linear part = scale * rotation)."""
    linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
    scale = float(np.linalg.norm(linear[0]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"transform has a degenerate scale ({scale})")
    return scale


def unnormalize_matrix(parser_transform: np.ndarray | None) -> np.ndarray:
    """4x4 taking the trained (normalized) world back to source scale.

    Uniform scale about the origin by 1/s. The normalized world is already centered on
    the cameras, so scaling about the origin keeps it centered.
    """
    if parser_transform is None:
        return np.eye(4)
    scale = similarity_scale(parser_transform)
    out = np.eye(4)
    out[:3, :3] = np.eye(3) / scale
    return out


def unnormalize_splats(state_dict: Dict[str, Any], matrix: np.ndarray) -> Dict[str, Any]:
    """Return a copy of a gsplat splats state_dict transformed by `matrix`.

    Handles a similarity: `means` are transformed as points, `scales` (stored in log
    space) shift by log(s), and `quats` rotate. Opacities and SH are untouched --
    correct here because `unnormalize_matrix` produces a pure uniform scale, which
    leaves orientation and therefore the SH basis alone.
    """
    import torch

    matrix = np.asarray(matrix, dtype=np.float64)
    linear, translation = matrix[:3, :3], matrix[:3, 3]
    scale = similarity_scale(matrix)
    rotation = linear / scale

    out = {k: v.clone() if hasattr(v, "clone") else v for k, v in state_dict.items()}
    device, dtype = out["means"].device, out["means"].dtype
    rot_t = torch.tensor(rotation.T, device=device, dtype=dtype)
    trans_t = torch.tensor(translation, device=device, dtype=dtype)

    out["means"] = out["means"] * scale @ rot_t + trans_t
    out["scales"] = out["scales"] + float(np.log(scale))

    if not np.allclose(rotation, np.eye(3), atol=1e-9):
        # Compose the world rotation onto each gaussian's orientation (wxyz).
        from scipy.spatial.transform import Rotation

        quats = out["quats"].detach().cpu().numpy()
        quats = quats / (np.linalg.norm(quats, axis=-1, keepdims=True) + 1e-12)
        xyzw = np.roll(quats, -1, axis=-1)
        composed = (Rotation.from_matrix(rotation) * Rotation.from_quat(xyzw)).as_quat()
        out["quats"] = torch.tensor(
            np.roll(composed, 1, axis=-1), device=device, dtype=out["quats"].dtype
        )
    return out


def unnormalize_camtoworlds(camtoworlds: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply the same transform to camera-to-world matrices.

    Mesh extraction renders the splat from these, so they must live in whatever frame
    the checkpoint was saved in or the fused geometry lands at the wrong scale.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    scale = similarity_scale(matrix)
    rotation = matrix[:3, :3] / scale

    out = np.asarray(camtoworlds, dtype=np.float64).copy()
    out[:, :3, 3] = out[:, :3, 3] * scale @ rotation.T + matrix[:3, 3]
    out[:, :3, :3] = rotation @ out[:, :3, :3]
    return out


def checkpoint_payload(splats_state_dict, parser_transform, unnormalize: bool = True):
    """Build the splats + transform metadata a checkpoint should carry.

    Returns `(splats, extra)`; `extra` always records the normalization that training
    ran under, so a checkpoint is self-describing whether or not it was un-normalized.

    Called from every trainer's save block so all representations agree.
    """
    import torch

    matrix = unnormalize_matrix(parser_transform) if unnormalize else np.eye(4)
    splats = unnormalize_splats(splats_state_dict, matrix) if unnormalize else splats_state_dict
    normalize = (
        np.asarray(parser_transform, dtype=np.float64)
        if parser_transform is not None
        else np.eye(4)
    )
    # Stored as tensors, not numpy: torch.load defaults to weights_only=True since
    # 2.6 and rejects pickled numpy arrays, which would break every existing loader
    # (including this trainer's own --ckpt eval path).
    extra = {
        # original world -> trained (normalized) world, from Parser
        "normalize_transform": torch.as_tensor(normalize, dtype=torch.float64),
        # trained world -> the frame these splats are actually stored in
        "unnormalize_transform": torch.as_tensor(matrix, dtype=torch.float64),
        "unnormalized": bool(unnormalize),
    }
    return splats, extra


def checkpoint_scale(ckpt: Dict[str, Any]) -> float:
    """Scale that was applied to a checkpoint's splats relative to the trained world.

    1.0 for checkpoints saved before this existed, or trained without normalization.
    """
    matrix = ckpt.get("unnormalize_transform")
    return similarity_scale(matrix) if matrix is not None else 1.0
