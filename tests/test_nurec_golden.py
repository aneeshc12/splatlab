"""Pin the NuRec tensor layout against assets 3dgrut itself produced.

splatlab reads gaussians and builds the `.nurec` blob directly instead of driving
3dgrut's exporter (see splatlab/export/nurec.py for why). The risk that buys is a
silent numerical error -- above all the spherical-harmonics layout, where the ply
stores `f_rest` channel-major and NuRec wants coefficient-major. A wrong transpose
still produces a valid, loadable asset; it just renders wrong colors at angles.

So we check against ground truth: for a ply that 3dgrut already converted, our arrays
must be BYTE-IDENTICAL to the ones in its `.nurec`.

`tests/data/nurec_golden_subset*` is a 512-gaussian cut of the swivel_chair pair: the
raw ply rows, and 3dgrut's own float16 tensors for the same rows (`source_indices`). It
always runs; the full pair runs only when SPLATLAB_NUREC_GOLDEN names it.

Run:  pytest tests/test_nurec_golden.py -v
"""
from __future__ import annotations

import gzip
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from splatlab.export.nurec import read_gaussians

# Reference pairs: a ply and the usdz 3dgrut produced from it. Small one first.
# Optional full pair: SPLATLAB_NUREC_GOLDEN="<ply>,<usdz>" (e.g. the swivel_chair pair).
_PAIR = os.environ.get("SPLATLAB_NUREC_GOLDEN", "")
GOLDEN_PAIRS = [tuple(Path(s) for s in _PAIR.split(",", 1))] if "," in _PAIR else []

TENSORS = [
    "positions", "rotations", "scales",
    "densities", "features_albedo", "features_specular",
]


DATA = Path(__file__).parent / "data"


def _assert_bytes_equal(ours: dict, expected: dict) -> None:
    for name in TENSORS:
        exp = expected[name]
        got = ours[name].astype(np.float16)
        assert got.shape == exp.shape, f"{name}: shape {got.shape} != {exp.shape}"
        # Compare the raw float16 bit patterns, not values: this is the exact byte
        # sequence that lands in the file, and it catches sign/ordering errors that a
        # tolerance-based comparison could mask.
        assert np.array_equal(got.view(np.uint16), exp.view(np.uint16)), (
            f"{name}: float16 bytes differ from the 3dgrut reference "
            f"(max abs diff {np.abs(got.astype(np.float32) - exp.astype(np.float32)).max()})"
        )


def test_nurec_tensors_match_3dgrut_subset():
    ref = np.load(DATA / "nurec_golden_subset_3dgrut.npz")
    ours = read_gaussians(DATA / "nurec_golden_subset.ply")
    _assert_bytes_equal(ours, {name: ref[name] for name in TENSORS})
    assert ours["n_active_features"] == int(ref["n_active_features"][0])


def _reference_state_dict(usdz: Path) -> dict:
    import msgpack

    with zipfile.ZipFile(usdz) as zf:
        member = next(i.filename for i in zf.infolist() if i.filename.endswith(".nurec"))
        raw = zf.read(member)
    return msgpack.unpackb(gzip.decompress(raw), raw=False, strict_map_key=False)[
        "nre_data"
    ]["state_dict"]


@pytest.mark.skipif(not GOLDEN_PAIRS, reason="set SPLATLAB_NUREC_GOLDEN=<ply>,<usdz>")
@pytest.mark.parametrize("ply,usdz", GOLDEN_PAIRS or [(Path("-"), Path("-"))],
                         ids=lambda p: Path(p).stem)
def test_nurec_tensors_match_3dgrut(ply: Path, usdz: Path):
    if not ply.exists() or not usdz.exists():
        pytest.skip(f"reference pair not available: {ply.name}")

    ours = read_gaussians(ply)
    ref = _reference_state_dict(usdz)

    for name in TENSORS:
        key = f".gaussians_nodes.gaussians.{name}"
        shape = ref[f"{key}.shape"]
        expected = np.frombuffer(ref[key], dtype=np.float16).reshape(shape)
        got = ours[name].astype(np.float16)

        assert list(got.shape) == list(shape), f"{name}: shape {got.shape} != {tuple(shape)}"
        # Compare the raw float16 bit patterns, not values: this is the exact byte
        # sequence that lands in the file, and it catches sign/ordering errors that a
        # tolerance-based comparison could mask.
        assert np.array_equal(got.view(np.uint16), expected.view(np.uint16)), (
            f"{name}: float16 bytes differ from the 3dgrut reference "
            f"(max abs diff {np.abs(got.astype(np.float32) - expected.astype(np.float32)).max()})"
        )

    naf = int(np.frombuffer(ref[".gaussians_nodes.gaussians.n_active_features"], np.int64)[0])
    assert ours["n_active_features"] == naf


def test_ckpt_and_ply_paths_agree(tmp_path):
    """A checkpoint and a ply exported from it must yield identical NuRec arrays.

    Pins the ckpt-side SH handling (`shN` [N,K,3] flattened) against the ply side,
    which the golden test above ties to 3dgrut. Uses gsplat's own ply writer, the
    same one the trainers use, so this needs no external reference asset.
    """
    torch = pytest.importorskip("torch")
    gsplat = pytest.importorskip("gsplat")

    n, k = 64, 15
    g = torch.Generator().manual_seed(0)
    splats = {
        "means": torch.randn(n, 3, generator=g),
        "quats": torch.randn(n, 4, generator=g),
        "scales": torch.randn(n, 3, generator=g),
        "opacities": torch.randn(n, generator=g),
        "sh0": torch.randn(n, 1, 3, generator=g),
        "shN": torch.randn(n, k, 3, generator=g),
        # feature-head runs carry this; it must be ignored, not crash the reader
        "language_features": torch.randn(n, 32, generator=g),
    }
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"step": 0, "splats": splats}, ckpt)

    ply = tmp_path / "point_cloud.ply"
    gsplat.export_splats(
        means=splats["means"], scales=splats["scales"], quats=splats["quats"],
        opacities=splats["opacities"], sh0=splats["sh0"], shN=splats["shN"],
        format="ply", save_to=str(ply),
    )

    from_ckpt, from_ply = read_gaussians(ckpt), read_gaussians(ply)
    for name in TENSORS + ["n_active_features"]:
        a, b = from_ckpt[name], from_ply[name]
        if name == "n_active_features":
            assert a == b
        else:
            # float32 -> ply -> float32 is lossless; compare at float16, the stored precision
            assert np.array_equal(
                np.asarray(a).astype(np.float16), np.asarray(b).astype(np.float16)
            ), f"{name}: ckpt and ply paths disagree"
