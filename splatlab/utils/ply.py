"""Small geometry conversions: `.ply` mesh -> `.obj`, and `.splat` -> `.ply`.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path


def ply_to_obj(in_path: str | Path, out_path: str | Path) -> Path:
    """Convert a triangle-mesh PLY to OBJ via trimesh."""
    import trimesh

    out_path = Path(out_path)
    mesh = trimesh.load(str(in_path))
    mesh.export(str(out_path))
    return out_path


# .splat record: 3f position, 3f scale, 4B color/opacity, 4B rotation = 32 bytes
_SPLAT_FMT = "< fff fff BBBB BBBB"
_SPLAT_LEN = 32
_SH_C0 = 1.7724539  # 2*sqrt(pi)/... color -> SH DC scaling used by the original script


def splat_to_ply(in_path: str | Path, out_path: str | Path, binary: bool = True) -> Path:
    """Convert a web `.splat` blob to a 3DGS `.ply` (port of splat_to_ply.py)."""
    splats = []
    with open(in_path, "rb") as f:
        while True:
            buf = f.read(_SPLAT_LEN)
            if not buf or len(buf) < _SPLAT_LEN:
                break
            d = struct.unpack(_SPLAT_FMT, buf)
            x, y, z = d[0:3]
            scale = [math.log(s) if s > 0 else -1e-6 for s in d[3:6]]
            f_dc = [(c / 255.0 - 0.5) * 2.0 * _SH_C0 for c in d[6:9]]
            op = max(1e-4, min(0.9999, d[9] / 255.0))
            opacity = math.log(op / (1 - op))
            rot = [(r / 128.0) - 1.0 for r in d[10:14]]
            splats.append((x, y, z, opacity, *rot, *f_dc, *scale))

    out_path = Path(out_path)
    header = [
        "ply\n",
        f"format {'binary_little_endian' if binary else 'ascii'} 1.0\n",
        f"element vertex {len(splats)}\n",
        *[f"property float {p}\n" for p in (
            "x", "y", "z", "opacity",
            "rot_0", "rot_1", "rot_2", "rot_3",
            "f_dc_0", "f_dc_1", "f_dc_2",
            "scale_0", "scale_1", "scale_2",
        )],
        "end_header\n",
    ]
    mode = "wb" if binary else "w"
    with open(out_path, mode) as f:
        for line in header:
            f.write(line.encode() if binary else line)
        for s in splats:
            if binary:
                f.write(struct.pack("<14f", *s))
            else:
                f.write(" ".join(str(v) for v in s) + "\n")
    return out_path
