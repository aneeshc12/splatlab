"""Un-normalization must restore source scale without disturbing anything else.

Training normalizes the world (median camera distance -> 1), which destroys real-world
scale; the trainers undo it when saving so `mesh --voxel-size 0.05` means 5 cm rather
than 5% of the camera spread. These tests pin that the transform round-trips and that
cameras and splats stay in the same frame -- if they drift apart, mesh extraction fuses
geometry at the wrong scale and nothing downstream notices.
"""
from __future__ import annotations

import numpy as np
import pytest

from splatlab.utils.transform import (
    checkpoint_payload,
    similarity_scale,
    unnormalize_camtoworlds,
    unnormalize_matrix,
    unnormalize_splats,
)


def _similarity(scale: float, seed: int = 0) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    matrix = np.eye(4)
    matrix[:3, :3] = scale * Rotation.random(random_state=seed).as_matrix()
    matrix[:3, 3] = rng.normal(size=3)
    return matrix


def test_similarity_scale_recovers_the_factor():
    for scale in (0.01, 0.5, 1.0, 7.3, 250.0):
        assert similarity_scale(_similarity(scale)) == pytest.approx(scale, rel=1e-9)


def test_unnormalize_matrix_inverts_only_the_scale():
    matrix = _similarity(4.0)
    undo = unnormalize_matrix(matrix)
    assert similarity_scale(undo) == pytest.approx(0.25, rel=1e-9)
    # pure scale: no rotation, no translation, so the SH basis is untouched
    assert np.allclose(undo[:3, :3], np.eye(3) * 0.25)
    assert np.allclose(undo[:3, 3], 0.0)


def test_splat_geometry_scales_consistently():
    """Distances and gaussian extents must scale by the same factor."""
    torch = pytest.importorskip("torch")

    n = 128
    g = torch.Generator().manual_seed(0)
    splats = {
        "means": torch.randn(n, 3, generator=g),
        "scales": torch.randn(n, 3, generator=g),  # log space
        "quats": torch.randn(n, 4, generator=g),
        "opacities": torch.randn(n, generator=g),
        "sh0": torch.randn(n, 1, 3, generator=g),
    }
    factor = 0.25
    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3) * factor

    out = unnormalize_splats(splats, matrix)
    assert torch.allclose(out["means"], splats["means"] * factor, atol=1e-6)
    # log-space scales shift by log(factor), i.e. real extents scale by factor
    assert torch.allclose(
        out["scales"].exp(), splats["scales"].exp() * factor, atol=1e-5, rtol=1e-4
    )
    # a pure scale must not touch orientation, opacity or color
    assert torch.allclose(out["quats"], splats["quats"])
    assert torch.allclose(out["opacities"], splats["opacities"])
    assert torch.allclose(out["sh0"], splats["sh0"])


def test_cameras_and_splats_stay_in_one_frame():
    """The camera-to-splat distances must be preserved up to the global factor.

    This is the property mesh extraction depends on: rendering the stored splats from
    these cameras has to reproduce the training geometry, just at a different scale.
    """
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(0)
    c2w = np.tile(np.eye(4), (8, 1, 1))
    c2w[:, :3, 3] = rng.normal(size=(8, 3))
    means = torch.tensor(rng.normal(size=(64, 3)), dtype=torch.float32)

    matrix = unnormalize_matrix(_similarity(5.0))  # scale by 1/5
    factor = similarity_scale(matrix)

    new_c2w = unnormalize_camtoworlds(c2w, matrix)
    new_means = unnormalize_splats({"means": means, "scales": torch.zeros(64, 3),
                                    "quats": torch.zeros(64, 4)}, matrix)["means"]

    before = np.linalg.norm(c2w[:, None, :3, 3] - means.numpy()[None], axis=-1)
    after = np.linalg.norm(new_c2w[:, None, :3, 3] - new_means.numpy()[None], axis=-1)
    assert np.allclose(after, before * factor, rtol=1e-5)
    # camera orientation is untouched by a pure scale
    assert np.allclose(new_c2w[:, :3, :3], c2w[:, :3, :3])


def test_checkpoint_payload_is_self_describing():
    torch = pytest.importorskip("torch")

    splats = {"means": torch.zeros(4, 3), "scales": torch.zeros(4, 3),
              "quats": torch.zeros(4, 4)}
    transform = _similarity(3.0)

    out, meta = checkpoint_payload(splats, transform, unnormalize=True)
    assert meta["unnormalized"] is True
    assert np.allclose(meta["normalize_transform"], transform)
    assert similarity_scale(meta["unnormalize_transform"]) == pytest.approx(1 / 3.0)

    out, meta = checkpoint_payload(splats, transform, unnormalize=False)
    assert meta["unnormalized"] is False
    # even when disabled, the checkpoint still records how training was normalized
    assert np.allclose(meta["normalize_transform"], transform)
    assert np.allclose(meta["unnormalize_transform"], np.eye(4))


def test_checkpoint_survives_weights_only_load(tmp_path):
    """Metadata must not break `torch.load(weights_only=True)`.

    That has been the default since torch 2.6 and is what the trainers' own `--ckpt`
    eval path uses, so pickling numpy arrays here would break every existing loader.
    """
    torch = pytest.importorskip("torch")

    splats = {"means": torch.zeros(4, 3), "scales": torch.zeros(4, 3),
              "quats": torch.zeros(4, 4)}
    out, meta = checkpoint_payload(splats, _similarity(2.0), unnormalize=True)
    path = tmp_path / "ckpt.pt"
    torch.save({"step": 0, "splats": out, **meta}, path)

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert similarity_scale(loaded["unnormalize_transform"].numpy()) == pytest.approx(0.5)
