"""Localized hole filling (splatlab/mesh/holes.py) on synthetic grids."""
import numpy as np

from splatlab.mesh.holes import (
    CROSSES, FILL, OUTSIDE, TOO_BIG, boundary_loops, fill_holes, find_holes,
)


def grid(n=20, holes=()):
    """n x n quads of unit size in z=0, two CCW triangles each, minus `holes` cells."""
    xs, ys = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    vertices = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1).astype(float)
    vid = lambda i, j: i * (n + 1) + j
    faces = []
    for i in range(n):
        for j in range(n):
            if (i, j) in holes:
                continue
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            faces += [(a, b, c), (a, c, d)]
    return vertices, np.asarray(faces)


def block(i0, j0, w, h):
    return {(i, j) for i in range(i0, i0 + w) for j in range(j0, j0 + h)}


def directed_edges(faces):
    f = np.asarray(faces)
    return np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])


def test_loops_found():
    v, f = grid(holes=block(3, 3, 2, 2) | block(12, 12, 3, 1))
    loops = boundary_loops(f)
    lengths = sorted(len(l) for l in loops)
    assert lengths == [8, 8, 80]  # two holes (2x2 and 3x1 -> both 8 edges) + outer rim


def test_fill_only_inside_box_and_keep_order():
    v, f = grid(holes=block(3, 3, 2, 2) | block(12, 12, 3, 1) | block(9, 3, 2, 2))
    # box holds the first hole fully, the third hole half (x 9..11 vs box to 10)
    box = np.array([[2.5, 2.5, -1], [10.0, 6.0, 1]])
    holes = find_holes(v, f, box, max_perimeter=20)
    status = sorted(h.status for h in holes)
    assert status == sorted([FILL, OUTSIDE, CROSSES, OUTSIDE])  # rim is outside too
    v2, f2, nv, nf = fill_holes(v, f, holes)
    assert np.array_equal(f2[: len(f)], f) and np.array_equal(v2[: len(v)], v)
    assert nv == 0 and nf == 6  # 8-vertex loop, ear clip -> n - 2 triangles, no new vertex
    # the filled hole's boundary is gone, the other two holes and the rim remain
    assert sorted(len(l) for l in boundary_loops(f2)) == [8, 8, 80]
    # consistent winding: every interior edge is used once in each direction
    e = directed_edges(f2)
    assert len({tuple(x) for x in e.tolist()}) == len(e)
    # patch normals point the same way as the grid (+z)
    patch = v2[f2[len(f):]]
    n = np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0])
    assert (n[:, 2] > 0).all()


def test_rim_guarded_by_perimeter():
    v, f = grid(holes=block(3, 3, 2, 2))
    box = np.array([[-1, -1, -1], [30, 30, 1]])  # the whole mesh, rim included
    holes = find_holes(v, f, box, max_perimeter=20)
    assert sorted(h.status for h in holes) == [FILL, TOO_BIG]


def test_curved_hole_falls_back_to_fan():
    # a hole whose rim zig-zags in z hard enough that the planar projection folds
    v, f = grid(holes=block(5, 5, 4, 4))
    loop = next(l for l in boundary_loops(f) if len(l) == 16)
    v = v.copy()
    v[loop, 2] = np.where(np.arange(16) % 2, 5.0, -5.0)
    holes = find_holes(v, f, None, max_perimeter=1e9)
    for h in holes:
        if len(h.loop) != 16:
            h.status = OUTSIDE
    v2, f2, nv, nf = fill_holes(v, f, holes)
    assert nf >= 14  # ear clip (14) or centroid fan (16 + 1 vertex): either closes it
    assert sorted(len(l) for l in boundary_loops(f2)) == [80]
    e = directed_edges(f2)
    assert len({tuple(x) for x in e.tolist()}) == len(e)
