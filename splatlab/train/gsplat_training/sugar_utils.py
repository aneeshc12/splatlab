"""Pure-torch + pykdtree ports of the SuGaR model math (arXiv 2311.12775).

Ported from Anttwo/SuGaR `sugar_scene/sugar_model.py` and
`sugar_trainers/coarse_density_and_dn_consistency.py`, with PyTorch3D replaced:
quaternion ops are small torch helpers (gsplat quats are wxyz, same as PyTorch3D)
and `pytorch3d.ops.knn_points` is replaced by a pykdtree-backed `KnnTracker`.

Everything operates on ACTIVATED tensors:
    means      [N, 3]   world positions
    quats      [N, 4]   unit quaternions, wxyz
    scales     [N, 3]   exp-activated scales
    opacities  [N]      sigmoid-activated opacities (SuGaR "strengths")

The gsplat ParameterDict stays the source of truth; nothing here holds state
except the KnnTracker's cached neighbor indices.

Shared by `simple_trainer_sugar.py` (regularization losses) and
`mesh/sugar.py` (level-set surface sampling).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Quaternion helpers (wxyz convention, replacing pytorch3d.transforms)
# ---------------------------------------------------------------------------

def quaternion_to_matrix(quats: Tensor) -> Tensor:
    """Unit quaternions (wxyz) [N, 4] -> rotation matrices [N, 3, 3]."""
    w, x, y, z = quats.unbind(-1)
    two_s = 2.0 / (quats * quats).sum(-1)
    m = torch.stack(
        [
            1 - two_s * (y * y + z * z),
            two_s * (x * y - z * w),
            two_s * (x * z + y * w),
            two_s * (x * y + z * w),
            1 - two_s * (x * x + z * z),
            two_s * (y * z - x * w),
            two_s * (x * z - y * w),
            two_s * (y * z + x * w),
            1 - two_s * (x * x + y * y),
        ],
        dim=-1,
    )
    return m.reshape(quats.shape[:-1] + (3, 3))


def quaternion_invert(quats: Tensor) -> Tensor:
    """Inverse of unit quaternions (= conjugate), wxyz [..., 4]."""
    return quats * quats.new_tensor([1.0, -1.0, -1.0, -1.0])


def quaternion_apply(quats: Tensor, points: Tensor) -> Tensor:
    """Rotate points [..., 3] by unit quaternions (wxyz) [..., 4]."""
    w = quats[..., :1]
    v = quats[..., 1:]
    # q * p * q^-1 expanded: p + 2 w (v x p) + 2 v x (v x p)
    uv = torch.cross(v, points, dim=-1)
    uuv = torch.cross(v, uv, dim=-1)
    return points + 2.0 * (w * uv + uuv)


# ---------------------------------------------------------------------------
# KNN tracking (replacing pytorch3d.ops.knn_points)
# ---------------------------------------------------------------------------

class KnnTracker:
    """Cached self-KNN over gaussian centers, refreshed via reset().

    Port of SuGaR's `reset_neighbors` (sugar_model.py L1044): SuGaR keeps a
    `knn_idx [N, k]` table over the gaussian centers and refreshes it every
    `reset_neighbors_every` steps and after densification/pruning. Only the
    indices are consumed by the losses, never the distances.

    pykdtree builds/queries on CPU; like knn_points, the self-query returns
    the point itself as neighbor 0 (SuGaR relies on this ordering).
    """

    def __init__(self, k: int = 16):
        self.k = k
        self.knn_idx: Tensor | None = None  # [N, k] long, on the means' device

    @torch.no_grad()
    def reset(self, means: Tensor, k: int | None = None) -> None:
        from pykdtree.kdtree import KDTree

        if k is not None:
            self.k = k
        pts = means.detach().cpu().numpy().astype(np.float32)
        _, idx = KDTree(pts).query(pts, k=self.k)
        self.knn_idx = torch.from_numpy(idx.astype(np.int64)).to(means.device)

    @staticmethod
    @torch.no_grad()
    def query(x: Tensor, means: Tensor, k: int = 16) -> Tensor:
        """Indices [M, k] of the k gaussians closest to arbitrary points x [M, 3]."""
        from pykdtree.kdtree import KDTree

        tree = KDTree(means.detach().cpu().numpy().astype(np.float32))
        _, idx = tree.query(x.detach().cpu().numpy().astype(np.float32), k=k)
        return torch.from_numpy(idx.astype(np.int64)).to(x.device)


# ---------------------------------------------------------------------------
# Gaussian geometry
# ---------------------------------------------------------------------------

def get_smallest_axis(quats: Tensor, scales: Tensor) -> Tensor:
    """World-space direction of each gaussian's smallest axis [N, 3].

    Port of sugar_model.get_smallest_axis (L961): the column of the rotation
    matrix at the argmin scale. This is SuGaR's gaussian normal.
    """
    rotation_matrices = quaternion_to_matrix(quats)
    smallest_axis_idx = scales.min(dim=-1)[1][..., None, None].expand(-1, 3, -1)
    return rotation_matrices.gather(2, smallest_axis_idx).squeeze(dim=2)


def get_inv_scaled_rotation(quats: Tensor, scales: Tensor) -> Tensor:
    """R @ diag(1/s) per gaussian [N, 3, 3].

    Port of sugar_model.get_covariance(return_full_matrix=True, return_sqrt=True,
    inverse_scales=True) (L755). With M = R diag(1/s), the Mahalanobis distance
    of a shift d is ||M^T d||^2, which is how the density field is evaluated.
    """
    R = quaternion_to_matrix(quats)
    return R * (1.0 / scales.clamp(min=1e-8))[:, None, :]


def sample_points_in_gaussians(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    num_samples: int,
    mask: Tensor | None = None,
    sampling_scale_factor: float = 1.0,
):
    """Sample points from the gaussian mixture; returns (points [M,3], idx [M]).

    Port of sugar_model.sample_points_in_gaussians (L916) with
    probabilities_proportional_to_volume=False (the dn_consistency trainer's
    setting): uniform multinomial over the masked gaussians, then a gaussian
    perturbation in the local frame.
    """
    if mask is None:
        n = means.shape[0]
        probs = torch.ones(n, device=means.device)
    else:
        probs = torch.zeros(means.shape[0], device=means.device)
        probs[mask] = 1.0
    idx = torch.multinomial(probs, num_samples=num_samples, replacement=True)
    points = means[idx] + quaternion_apply(
        quats[idx], sampling_scale_factor * scales[idx] * torch.randn_like(means[idx])
    )
    return points, idx


# ---------------------------------------------------------------------------
# Density field
# ---------------------------------------------------------------------------

def compute_density(
    x: Tensor,
    closest_idx: Tensor,
    means: Tensor,
    inv_scaled_rotation: Tensor,
    opacities: Tensor,
    density_factor: float = 1.0,
    saturate: bool = True,
    return_neighbor_opacities: bool = False,
):
    """Gaussian-mixture density of points x [M, 3] over their KNN gaussians.

    Port of sugar_model.get_field_values (L1303-1312) / compute_density (L1376):
        d(p) = sum_j alpha_j * exp(-0.5 * ||M_j^T (p - mu_j)||^2)
    summed over the `closest_idx` [M, k] neighbors only. When `saturate`, values
    >= 1 are normalized to ~1 while keeping gradients (the trainer's saturation
    `dens / dens.detach()`).

    Returns density [M], and per-neighbor contributions [M, k] if requested
    (needed for the SDF-better-normal loss and the level-set normals).
    """
    closest_centers = means[closest_idx]  # [M, k, 3]
    closest_inv_rot = inv_scaled_rotation[closest_idx]  # [M, k, 3, 3]
    closest_opac = opacities[closest_idx]  # [M, k]

    shift = x[:, None] - closest_centers  # [M, k, 3]
    warped_shift = closest_inv_rot.transpose(-1, -2) @ shift[..., None]  # [M, k, 3, 1]
    maha = (warped_shift[..., 0] * warped_shift[..., 0]).sum(dim=-1).clamp(min=0.0, max=1e8)
    neighbor_opacities = density_factor * closest_opac * torch.exp(-0.5 * maha)  # [M, k]
    densities = neighbor_opacities.sum(dim=-1)  # [M]

    if saturate:
        density_mask = densities >= 1.0
        densities = torch.where(
            density_mask, densities / (densities.detach() + 1e-12), densities
        )

    if return_neighbor_opacities:
        return densities, neighbor_opacities
    return densities


def compute_density_gradient(
    x: Tensor,
    closest_idx: Tensor,
    means: Tensor,
    inv_scaled_rotation: Tensor,
    opacities: Tensor,
    density_factor: float = 1.0,
) -> Tensor:
    """Analytic gradient of the mixture density at points x [M, 3] -> [M, 3].

    Port of the normals branch of compute_level_surface_points_from_camera_fast
    (sugar_model.py L2091-2119): grad d(p) ~ -sum_j c_j(p) * M_j M_j^T (p - mu_j)
    where c_j are the per-neighbor density contributions. The surface normal is
    -normalize(grad) (pointing outward, against increasing density). The
    leading minus sign is folded in by the caller to match SuGaR exactly.
    """
    closest_centers = means[closest_idx]
    closest_inv_rot = inv_scaled_rotation[closest_idx]
    closest_opac = opacities[closest_idx]

    shift = x[:, None] - closest_centers  # [M, k, 3]
    warped_shift = closest_inv_rot.transpose(-1, -2) @ shift[..., None]  # [M, k, 3, 1]
    maha = (warped_shift[..., 0] * warped_shift[..., 0]).sum(dim=-1).clamp(min=0.0, max=1e8)
    neighbor_opacities = density_factor * closest_opac * torch.exp(-0.5 * maha)
    return (
        neighbor_opacities[..., None] * (closest_inv_rot @ warped_shift)[..., 0]
    ).sum(dim=-2)


def get_beta_average(scales: Tensor, closest_idx: Tensor) -> Tensor:
    """SuGaR beta (beta_mode='average', sugar_model.get_beta L1223-1226).

    Mean over the KNN neighbors of each gaussian's smallest scale; used as the
    standard deviation of the ideal density along the surface normal.
    """
    return scales.min(dim=-1)[0][closest_idx].mean(dim=1)


def entropy_loss(opacities: Tensor, eps: float = 1e-10) -> Tensor:
    """Binary entropy of activated opacities (trainer L640-643).

    Minimizing this pushes opacities toward 0 or 1 before the hard prune.
    """
    return (
        -opacities * torch.log(opacities + eps)
        - (1.0 - opacities) * torch.log(1.0 - opacities + eps)
    ).mean()


# ---------------------------------------------------------------------------
# Depth-normal consistency (dn_consistency variant)
# ---------------------------------------------------------------------------

def depth_to_normals_cam(depth: Tensor, K: Tensor) -> Tensor:
    """Camera-space normal map [H, W, 3] from a depth map [H, W] and pinhole K [3, 3].

    Simplified port of the 2DGS-derived depths_to_points/depth2normal helpers in
    SuGaR's dn_consistency trainer (L17-56): backproject the pixel grid into
    camera space and take normalize(cross(dx, dy)) of finite differences. We
    stay entirely in OpenCV camera space (x right, y down, z forward), so none
    of SuGaR's PyTorch3D/OpenGL sign flips apply. Border pixels get zero
    normals (excluded by the valid mask downstream).
    """
    H, W = depth.shape
    device = depth.device
    gy, gx = torch.meshgrid(
        torch.arange(H, device=device, dtype=depth.dtype),
        torch.arange(W, device=device, dtype=depth.dtype),
        indexing="ij",
    )
    ones = torch.ones_like(gx)
    pix = torch.stack([gx, gy, ones], dim=-1)  # [H, W, 3]
    points = depth[..., None] * (pix @ torch.linalg.inv(K).T)  # [H, W, 3] cam space

    output = torch.zeros_like(points)
    dx = points[2:, 1:-1] - points[:-2, 1:-1]
    dy = points[1:-1, 2:] - points[1:-1, :-2]
    normal_map = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output


def depth_normal_consistency_loss(
    depth: Tensor, normal_cam: Tensor, K: Tensor, valid_mask: Tensor
) -> Tensor:
    """1 - dot(rendered normal, depth-derived normal), mean over valid pixels.

    Port of depth_normal_consistency_loss in the dn_consistency trainer (L59-95,
    scale_rendered_normals=False). `depth` [H, W] and `normal_cam` [H, W, 3]
    both come from the rasterizer with gradients attached (SuGaR
    backpropagates through both renders); `valid_mask` [H, W] should exclude
    low-alpha pixels and the 1-pixel border lost to finite differences.
    """
    normal_from_depth = depth_to_normals_cam(depth, K)  # [H, W, 3]
    normal_error = 1.0 - (normal_cam * normal_from_depth).sum(dim=-1)  # [H, W]
    mask = valid_mask.clone()
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    if mask.sum() == 0:
        return depth.new_zeros(())
    return normal_error[mask].mean()
