"""crop: per-gaussian tensors stay aligned, the region is recorded, sidecars travel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from splatlab import cli


def _ckpt(path: Path, n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    splats = {
        "means": torch.rand(n, 3, generator=g) * 10 - 5,
        "quats": torch.randn(n, 4, generator=g),
        "scales": torch.randn(n, 3, generator=g),
        "opacities": torch.randn(n, generator=g) * 3,
        "sh0": torch.randn(n, 1, 3, generator=g),
        "shN": torch.randn(n, 15, 3, generator=g),
        "language_features": torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 4),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 29999, "splats": splats, "unnormalized": True,
                "unnormalize_transform": torch.eye(4, dtype=torch.float64)}, path)
    torch.save({"decoder": torch.zeros(2)}, path.parent / "feat_decoder.pt")
    return splats


def test_crop_bbox_and_opacity_range(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "scene" / "recon_3dgs_features" / "ckpts" / "ckpt_29999_rank0.pt"
    splats = _ckpt(src)
    out_dir = tmp_path / "scene" / "recon_3dgs_features_meshcrop"
    cli.main(["crop", str(src), "--bbox=-2,-2,-2,3,3,3", "--opacity-range", "0.2,0.9",
              "--out-dir", str(out_dir)])

    m = splats["means"].numpy()
    o = torch.sigmoid(splats["opacities"]).numpy()
    expect = ((m >= -2) & (m <= 3)).all(1) & (o >= 0.2) & (o <= 0.9)
    assert 0 < expect.sum() < len(expect)

    out = torch.load(out_dir / "ckpts" / src.name, weights_only=False)
    for k, v in splats.items():         # every per-gaussian tensor, same rows, same order
        assert torch.equal(out["splats"][k], v[torch.from_numpy(expect)]), k
    assert out["crop_bbox"].tolist() == [[-2, -2, -2], [3, 3, 3]]
    assert out["opacity_filter"].tolist() == [0.2, 0.9]
    assert out["unnormalized"] is True and "unnormalize_transform" in out
    assert (out_dir / "ckpts" / "feat_decoder.pt").exists()


@pytest.mark.parametrize("bad", ["0.5", "0.9,0.2", "-0.1,0.5", "0.2,1.5"])
def test_bad_opacity_range_is_refused(tmp_path, bad):
    src = tmp_path / "r" / "ckpts" / "ckpt_1_rank0.pt"
    _ckpt(src)
    with pytest.raises(SystemExit):
        cli.main(["crop", str(src), "--bbox=-1,-1,-1,1,1,1", "--opacity-range", bad])
