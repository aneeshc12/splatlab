"""Localized hole filling for collision meshes: find boundary loops, triangulate them.

A hole is a closed loop of boundary edges (edges used by exactly one triangle). Only
loops that lie **entirely** inside a box are filled; a loop with any vertex outside it
is skipped, never half-filled, because a partial patch would leave a seam. The mesh's
own outer rim is also a boundary loop, which is what `max_perimeter` guards against.

Filling only **appends**: existing vertices and faces keep their indices and order, so
per-face data indexed by face number (terrain labels) stays valid for every original
face, and the new faces are numbered after them.

Winding: a boundary edge a->b runs in its face's direction, so the patch must contain
b->a to be consistently oriented with its neighbour. Every triangle emitted here walks
the loop in reverse for that reason.

Pure numpy, no open3d: the viewer imports it, and so could a CLI.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FILL = "fill"           # inside the box, under the size limits
CROSSES = "crosses"     # some vertices inside the box, some outside -- skipped
OUTSIDE = "outside"     # no vertex inside the box
TOO_BIG = "too_big"     # inside the box, but over max_perimeter / max_vertices

# ear clipping is quadratic per ear; past this a loop is not a "small hole" anyway
DEFAULT_MAX_VERTICES = 5000


@dataclass
class Hole:
    loop: np.ndarray            # (n,) vertex indices, in the boundary edges' direction
    perimeter: float
    status: str = OUTSIDE
    faces: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.int64))


def boundary_loops(faces) -> list[np.ndarray]:
    """Closed loops of boundary edges, each in its faces' edge direction.

    Edges are keyed as a * n + b on the sorted pair (one 1-D unique instead of a row
    unique, which is several times slower on ~2M edges). A vertex where two holes touch
    (a bow-tie) is visited twice by one walk; the walk splits the sub-loop off there
    instead of emitting a figure-eight. Chains that never close -- only possible with
    inconsistently wound faces -- are dropped.
    """
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return []
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lo = directed.min(axis=1)
    hi = directed.max(axis=1)
    n = int(f.max()) + 1
    _, inverse, counts = np.unique(lo * n + hi, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse] == 1]

    succ: dict[int, list[int]] = {}
    for a, b in boundary.tolist():
        succ.setdefault(a, []).append(b)

    loops = []
    while succ:
        start = next(iter(succ))
        path = [start]
        where = {start: 0}
        cur = start
        while True:
            outs = succ.get(cur)
            if not outs:
                break                      # open chain: discard what was walked
            nxt = outs.pop()
            if not outs:
                del succ[cur]
            if nxt in where:
                # closed a loop at nxt: emit it, keep walking from nxt
                i = where[nxt]
                loop = path[i:]
                if len(loop) >= 3:
                    loops.append(np.asarray(loop, dtype=np.int64))
                for v in loop[1:]:
                    del where[v]
                del path[i + 1:]
                cur = nxt
                if nxt == start and start not in succ:
                    break
                continue
            where[nxt] = len(path)
            path.append(nxt)
            cur = nxt
    return loops


def _perimeter(vertices, loop) -> float:
    p = vertices[loop]
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum())


def find_holes(vertices, faces, box=None, max_perimeter=np.inf,
               max_vertices: int = DEFAULT_MAX_VERTICES) -> list[Hole]:
    """Every boundary loop, classified against `box` (2x3 min/max rows) and the limits."""
    vertices = np.asarray(vertices, dtype=np.float64)
    holes = []
    for loop in boundary_loops(faces):
        hole = Hole(loop, _perimeter(vertices, loop))
        if box is None:
            inside = np.ones(len(loop), dtype=bool)
        else:
            lo, hi = np.asarray(box, dtype=np.float64)
            pts = vertices[loop]
            inside = ((pts >= lo) & (pts <= hi)).all(axis=1)
        if not inside.any():
            hole.status = OUTSIDE
        elif not inside.all():
            hole.status = CROSSES
        elif hole.perimeter > max_perimeter or len(loop) > max_vertices:
            hole.status = TOO_BIG
        else:
            hole.status = FILL
        holes.append(hole)
    return holes


def _project(points: np.ndarray) -> np.ndarray:
    """Points onto their best-fit plane, as 2-D coordinates."""
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T


def _ear_clip(poly: np.ndarray, pts2: np.ndarray) -> list[tuple[int, int, int]] | None:
    """Triangulate a simple polygon (vertex ids `poly`, 2-D `pts2`), keeping its order.

    Each step clips the valid ear with the **largest minimum angle**. Taking the first
    valid ear instead strands collinear runs -- a straight stretch of rim, which TSDF
    holes are full of -- until the last triangle is three points on a line.

    Returns triangles as (prev, i, next) in `poly` order, or None when no ear exists or
    a degenerate triangle would be emitted (the projection self-intersects, e.g. a
    strongly curved hole); the caller falls back to a centroid fan.
    """
    x, y = pts2[:, 0], pts2[:, 1]
    area2 = (x * np.roll(y, -1) - np.roll(x, -1) * y).sum()
    if abs(area2) < 1e-12:
        return None
    sign = 1.0 if area2 > 0 else -1.0
    scale = float(np.ptp(pts2, axis=0).max()) or 1.0
    eps = 1e-9 * scale * scale
    idx = np.arange(len(poly))
    tris = []

    def cross(o, a, b):
        return ((pts2[a, 0] - pts2[o, 0]) * (pts2[b, 1] - pts2[o, 1])
                - (pts2[a, 1] - pts2[o, 1]) * (pts2[b, 0] - pts2[o, 0])) * sign

    def min_angle(a, b, c):
        ang = []
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            u, v = pts2[q] - pts2[p], pts2[r] - pts2[p]
            cosv = (u * v).sum(-1) / np.maximum(
                np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-30)
            ang.append(np.arccos(np.clip(cosv, -1.0, 1.0)))
        return np.minimum(np.minimum(ang[0], ang[1]), ang[2])

    while len(idx) > 3:
        a, b, c = np.roll(idx, 1), idx, np.roll(idx, -1)
        convex = cross(a, b, c) > eps
        order = np.argsort(-np.where(convex, min_angle(a, b, c), -1.0))
        clipped = False
        for k in order:
            if not convex[k]:
                break
            others = np.delete(idx, [(k - 1) % len(idx), k, (k + 1) % len(idx)])
            ka, kb, kc = a[k], b[k], c[k]
            # closed test: a rim vertex lying on the ear's edge also blocks it
            if ((cross(ka, kb, others) >= 0) & (cross(kb, kc, others) >= 0)
                    & (cross(kc, ka, others) >= 0)).any():
                continue
            tris.append((poly[ka], poly[kb], poly[kc]))
            idx = np.delete(idx, k)
            clipped = True
            break
        if not clipped:
            return None
    if cross(idx[0], idx[1], idx[2]) <= eps:
        return None
    tris.append(tuple(poly[j] for j in idx))
    return tris


def triangulate_loop(vertices, loop, next_vertex: int):
    """Patch one hole. Returns (new_vertices (k, 3), new_faces (m, 3)).

    Ear clipping on the loop projected to its best-fit plane, which adds no vertices.
    If that fails (a non-simple projection) it falls back to a fan around one new
    vertex at the loop centroid, numbered `next_vertex`.
    """
    poly = np.asarray(loop, dtype=np.int64)[::-1]       # reversed: see module docstring
    pts = np.asarray(vertices, dtype=np.float64)[poly]
    tris = _ear_clip(poly, _project(pts))
    if tris is not None:
        return np.empty((0, 3)), np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    centre = pts.mean(axis=0, keepdims=True)
    faces = np.stack([np.full(len(poly), next_vertex), poly, np.roll(poly, -1)], axis=1)
    return centre, faces.astype(np.int64)


def fill_holes(vertices, faces, holes: list[Hole]):
    """Append patches for every hole with status FILL.

    Returns (vertices, faces, n_new_vertices, n_new_faces). The inputs' rows come first,
    unchanged and in order; `hole.faces` is set to each hole's patch.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    new_v, new_f = [], []
    next_vertex = len(vertices)
    for hole in holes:
        if hole.status != FILL:
            continue
        v, f = triangulate_loop(vertices, hole.loop, next_vertex)
        next_vertex += len(v)
        hole.faces = f
        new_v.append(v)
        new_f.append(f)
    if not new_f:
        return vertices, faces, 0, 0
    add_v = np.concatenate(new_v) if new_v else np.empty((0, 3))
    add_f = np.concatenate(new_f)
    return (np.concatenate([vertices, add_v]), np.concatenate([faces, add_f]),
            len(add_v), len(add_f))
