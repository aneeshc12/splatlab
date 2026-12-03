"""Injectable, extensible loss terms for the vendored gsplat trainers.

The vendored trainers keep gsplat's native photometric / depth / normal / distortion
losses inline (their weights are already config-driven). On top of that, each training
step calls :func:`apply_extra_losses`, which sums every term registered here. This is the
seam for adding NEW loss terms (e.g. the Phase-2 CLIP feature-distillation loss) WITHOUT
editing upstream gsplat and without surgery on the proven inner loop.

Add a term::

    from splatlab.train.losses import register_loss

    @register_loss("distill")
    def distill_loss(ctx):
        if "feature_targets" not in ctx["extras"]:
            return None, {}
        rendered = ctx["extras"]["rendered_features"]
        target = ctx["extras"]["feature_targets"]
        val = ctx["cfg_extra"].get("distill_lambda", 1.0) * (rendered - target).abs().mean()
        return val, {"distill": float(val.detach())}

Each loss fn takes a `ctx` dict and returns `(term_or_None, log_dict)`. Returning ``None``
means "inactive this step" (e.g. data not present, or before a start iteration).

`ctx` keys provided by the trainers: ``step, cfg, colors, pixels, alphas, normals,
normals_from_depth, info, splats, extras``. ``extras`` is a free-form dict a custom
trainer/setup can populate (rendered feature maps, targets, hyper-params, ...).
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

# name -> fn(ctx) -> (term_tensor_or_None, logs)
LOSS_REGISTRY: Dict[str, Callable[[dict], Tuple[object, dict]]] = {}


def register_loss(name: str):
    """Decorator registering an extra loss term under `name`."""

    def deco(fn: Callable[[dict], Tuple[object, dict]]):
        LOSS_REGISTRY[name] = fn
        return fn

    return deco


def clear_losses() -> None:
    """Remove all registered extra losses (useful in tests)."""
    LOSS_REGISTRY.clear()


def apply_extra_losses(loss, **ctx):
    """Add every registered extra term to `loss`. Returns `(loss, logs)`.

    No-op (returns loss unchanged) when nothing is registered, so the default training
    behavior is identical to upstream gsplat.
    """
    logs: dict = {}
    for name, fn in LOSS_REGISTRY.items():
        term, term_logs = fn(ctx)
        if term is not None:
            loss = loss + term
        if term_logs:
            logs.update(term_logs)
    return loss, logs
