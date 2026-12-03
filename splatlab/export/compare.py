"""Strict equality of two exported assets (`.usd` + sibling `.nurec`).

`verify --reference` checks that an asset is *well-formed like* a known-good one. This
checks that two assets are *the same*: every prim (path, type, applied schemas, metadata),
every authored attribute value (time samples included), every relationship target, the
layer metadata, and the decompressed `.nurec` payload. It is what backs the claim that a
released asset is regenerable: re-export from the released inputs, then
`compare_assets(released, regenerated)` must return no differences.

Ignored on purpose: `customLayerData["splatlab"]` (the provenance stamp, which names the
code version and the time of the run) and the `.nurec` file's gzip header (it carries a
timestamp). Arrays compare exactly; there is no tolerance, because the exporter is
deterministic and a tolerance would hide a changed transform or a reordered face.
"""
from __future__ import annotations

import gzip
from pathlib import Path

IGNORED_LAYER_DATA = ("splatlab",)
# What the IsaacSim editor adds when an asset is opened and re-saved: its viewport /
# render-product prims and its session layer data. Ignored only with
# `ignore_editor_state=True` -- none of it changes geometry, physics or the splat.
EDITOR_PRIM_ROOTS = ("/Render",)
EDITOR_LAYER_DATA = ("cameraSettings", "omni_layer")


def _value_eq(a, b) -> bool:
    import numpy as np

    if a is None or b is None:
        return a is b
    # asset paths: compare what was authored, not where it resolved on this machine
    if hasattr(a, "resolvedPath") or hasattr(b, "resolvedPath"):
        return getattr(a, "path", a) == getattr(b, "path", b)
    if type(a).__name__ == "AssetPathArray":
        return [x.path for x in a] == [x.path for x in b]
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:
        return a == b


def _prim_summary(prim) -> dict:
    meta = {k: v for k, v in prim.GetAllAuthoredMetadata().items()
            if k not in ("specifier",)}
    return {"type": str(prim.GetTypeName()), "meta": meta}


def compare_usd(a: str | Path, b: str | Path, max_diffs: int = 50,
                ignore_editor_state: bool = False) -> list[str]:
    """Differences between two USD stages (empty list = identical).

    `ignore_editor_state` drops what an IsaacSim editor re-save adds (EDITOR_PRIM_ROOTS,
    EDITOR_LAYER_DATA) and accepts an attribute authored on one side only when its value
    equals the other side's unauthored (fallback) value, e.g. `visibility = inherited`.
    """
    from pxr import Usd

    sa, sb = Usd.Stage.Open(str(a)), Usd.Stage.Open(str(b))
    diffs: list[str] = []

    def add(msg: str) -> None:
        if len(diffs) < max_diffs:
            diffs.append(msg)

    la, lb = sa.GetRootLayer(), sb.GetRootLayer()
    skip_data = IGNORED_LAYER_DATA + (EDITOR_LAYER_DATA if ignore_editor_state else ())
    da = {k: v for k, v in la.customLayerData.items() if k not in skip_data}
    db = {k: v for k, v in lb.customLayerData.items() if k not in skip_data}
    if da != db:
        add(f"customLayerData differs: {sorted(da)} vs {sorted(db)}")
    for key in ("upAxis", "metersPerUnit", "defaultPrim"):
        if sa.GetMetadata(key) != sb.GetMetadata(key):
            add(f"layer {key}: {sa.GetMetadata(key)!r} != {sb.GetMetadata(key)!r}")

    def editor(path: str) -> bool:
        return ignore_editor_state and any(
            path == r or path.startswith(r + "/") for r in EDITOR_PRIM_ROOTS)

    pa = {str(p.GetPath()): p for p in sa.Traverse() if not editor(str(p.GetPath()))}
    pb = {str(p.GetPath()): p for p in sb.Traverse() if not editor(str(p.GetPath()))}
    for path in sorted(set(pa) ^ set(pb)):
        add(f"prim only in {'a' if path in pa else 'b'}: {path}")

    for path in sorted(set(pa) & set(pb)):
        x, y = pa[path], pb[path]
        if _prim_summary(x) != _prim_summary(y):
            add(f"{path}: prim type/metadata differ")
        ax = {at.GetName(): at for at in x.GetAuthoredAttributes()}
        ay = {at.GetName(): at for at in y.GetAuthoredAttributes()}
        for name in sorted(set(ax) ^ set(ay)):
            if ignore_editor_state:
                authored = ax.get(name) or ay.get(name)
                other = (y if name in ax else x).GetAttribute(name)
                if other and _value_eq(authored.Get(), other.Get()):
                    continue
            add(f"{path}.{name}: only in {'a' if name in ax else 'b'}")
        for name in sorted(set(ax) & set(ay)):
            u, v = ax[name], ay[name]
            if str(u.GetTypeName()) != str(v.GetTypeName()):
                add(f"{path}.{name}: type {u.GetTypeName()} != {v.GetTypeName()}")
                continue
            if u.GetTimeSamples() != v.GetTimeSamples():
                add(f"{path}.{name}: time samples differ")
                continue
            times = u.GetTimeSamples() or [Usd.TimeCode.Default()]
            for t in times:
                if not _value_eq(u.Get(t), v.Get(t)):
                    add(f"{path}.{name}: value differs")
                    break
            if u.GetAllAuthoredMetadata() != v.GetAllAuthoredMetadata():
                add(f"{path}.{name}: attribute metadata differs")
        rx = {r.GetName(): r.GetTargets() for r in x.GetAuthoredRelationships()}
        ry = {r.GetName(): r.GetTargets() for r in y.GetAuthoredRelationships()}
        if rx != ry:
            add(f"{path}: relationships differ")
    return diffs


def compare_nurec(a: str | Path, b: str | Path) -> list[str]:
    """Differences between two `.nurec` files, ignoring the gzip header timestamp."""
    ra, rb = Path(a).read_bytes(), Path(b).read_bytes()
    if ra == rb:
        return []
    try:
        ok = gzip.decompress(ra) == gzip.decompress(rb)
    except OSError:
        ok = False
    return [] if ok else [f"{Path(a).name}: gaussian payload differs from {Path(b).name}"]


def nurec_for(usd: str | Path) -> Path | None:
    """The `.nurec` an asset references (resolved relative to the `.usd`)."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd))
    for prim in stage.Traverse():
        for attr in prim.GetAuthoredAttributes():
            val = attr.Get()
            path = getattr(val, "path", None)
            if isinstance(path, str) and path.endswith(".nurec"):
                return (Path(usd).parent / path).resolve()
    return None


def compare_assets(a: str | Path, b: str | Path, ignore_editor_state: bool = False) -> list[str]:
    """Differences between two exported assets, `.usd` and referenced `.nurec` both."""
    diffs = compare_usd(a, b, ignore_editor_state=ignore_editor_state)
    na, nb = nurec_for(a), nurec_for(b)
    if (na is None) != (nb is None):
        diffs.append("only one asset references a .nurec")
    elif na is not None:
        diffs += compare_nurec(na, nb)
    return diffs
