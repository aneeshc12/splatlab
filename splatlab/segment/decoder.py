"""Feature decoder: per-Gaussian distilled features -> DINO + CLIP embeddings.

Faithful port of feature-splatting-inria's ``scene/feat_decoder.py::skip_feat_decoder``.
It is a tiny stack of weight-normed 1x1 convolutions, so it applies identically to:
  - rendered feature MAPS during training, shape [B, C, H, W], and
  - per-Gaussian features at query time, shape [N, C, 1, 1].

Dual head on purpose: the **DINO** branch (384) carries part-level structure -> detailed
segmentation; the **CLIP** branch (768) carries open-vocabulary text alignment.

NOT pretrained/transferable: weights are randomly initialized and trained per-scene jointly
with the distilled per-Gaussian features (the low-dim feature space is scene-specific). The
encoder side (MaskCLIP, DINO) is the frozen, reusable part.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipFeatDecoder(nn.Module):
    """input_dim -> 256 -> {DINO 384, CLIP 768} (+ optional part-level 768) via 1x1 convs."""

    def __init__(self, input_dim: int = 32, part_level: bool = False):
        super().__init__()
        self.part_level = part_level
        self.conv1 = nn.utils.weight_norm(nn.Conv2d(input_dim, 256, kernel_size=1))
        self.dino_conv = nn.utils.weight_norm(nn.Conv2d(256, 384, kernel_size=1))
        self.clip_conv1 = nn.utils.weight_norm(nn.Conv2d(256, 768, kernel_size=1))

        for conv in (self.conv1, self.dino_conv, self.clip_conv1):
            nn.init.normal_(conv.weight)
            nn.init.normal_(conv.bias)

        if part_level:
            self.part_conv1 = nn.utils.weight_norm(nn.Conv2d(256, 768, kernel_size=1))
            nn.init.normal_(self.part_conv1.weight)
            nn.init.normal_(self.part_conv1.bias)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.conv1(x))
        dino_feature = self.dino_conv(h)
        clip_feature = self.clip_conv1(h)
        if self.part_level:
            return dino_feature, clip_feature, self.part_conv1(h)
        return dino_feature, clip_feature


def decode_per_gaussian(decoder: SkipFeatDecoder, feats: torch.Tensor):
    """Apply the decoder to per-Gaussian features `[N, C]` -> DINO/CLIP `[N, D]` tensors.

    Reshapes to the conv's `[N, C, 1, 1]` expectation and squeezes back.
    """
    x = feats.unsqueeze(-1).unsqueeze(-1)  # [N, C, 1, 1]
    out = decoder(x)
    return tuple(t.squeeze(-1).squeeze(-1) for t in out)
