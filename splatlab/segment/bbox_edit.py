"""Interactive 3D bounding-box editor for pre-CLIP cropping of a splat.

Renders the Gaussian means as a point cloud plus a bright wireframe box and lets the user
translate / resize the box with the keyboard, then returns the final axis-aligned box.
Cropping to this box BEFORE CLIP scoring matters because a text query's similarity is
scene-wide -- it lights up every similar-looking object anywhere in the scene -- so bounding
the object first removes those false positives (and, as a bonus, shrinks the CLIP decode).

Implementation note: this uses open3d's LEGACY OpenGL `VisualizerWithKeyCallback`, not the
newer gui/filament renderer. The filament path panics on some GPUs/drivers ("uniform named
srgbColor not found" from the transparency/line shaders), so we stay on the robust OpenGL
visualizer. The cost is no alpha blending -- the box is drawn as a wireframe (which reads
cleanly over the point cloud) instead of a translucent solid.

`edit_bbox` returns (min, max) numpy arrays, or None if open3d is unavailable / the user
cancels (caller then keeps the box it passed in / the full scene).
"""
from __future__ import annotations

import numpy as np

from ..console import info, warn

# GLFW key codes used by open3d's register_key_callback.
_KEY = {
    "A": 65, "D": 68, "W": 87, "S": 83, "Q": 81, "E": 69,
    "I": 73, "K": 75, "J": 74, "L": 76, "U": 85, "O": 79,
    "N": 78, "M": 77, "R": 82,
    "MINUS": 45, "EQUAL": 61, "ENTER": 257, "ESCAPE": 256,
}

KEYMAP_HELP = (
    "Bounding-box editor -- crop the splat before CLIP scoring:\n"
    "  translate box:  A/D -X/+X   W/S +Y/-Y   Q/E +Z/-Z\n"
    "  resize box:     J/L shrink/grow X   I/K grow/shrink Y   U/O shrink/grow Z\n"
    "  uniform:        -  shrink all      =  grow all\n"
    "  step size:      N smaller / M larger\n"
    "  R reset    ENTER accept    ESC cancel (keep full scene)"
)

# 12 edges of a box over corners ordered (x0/x1) x (y0/y1) x (z0/z1).
_EDGES = np.array([
    [0, 1], [0, 2], [1, 3], [2, 3],          # z = z0 face
    [4, 5], [4, 6], [5, 7], [6, 7],          # z = z1 face
    [0, 4], [1, 5], [2, 6], [3, 7],          # verticals
])


def _corners(cmin, cmax):
    x0, y0, z0 = cmin
    x1, y1, z1 = cmax
    return np.array([
        [x0, y0, z0], [x1, y0, z0], [x0, y1, z0], [x1, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x0, y1, z1], [x1, y1, z1],
    ], dtype=np.float64)


def edit_bbox(points: np.ndarray, init_min, init_max, step_frac: float = 0.01,
              max_display: int = 300_000, title: str = "splatlab bbox"):
    """Open the editor initialized to [init_min, init_max]; return final (min, max) or None.

    `step_frac` is the initial translate/resize step as a fraction of the scene extent (default
    1%); the N/M keys shrink/grow it live.
    """
    try:
        import open3d as o3d
    except Exception as e:                       # no open3d at all
        warn(f"open3d unavailable ({e}); skipping interactive box (using full scene / --bbox)")
        return None

    try:
        return _BBoxEditor(points, np.asarray(init_min, float), np.asarray(init_max, float),
                           step_frac, max_display, title, o3d).run()
    except Exception as e:                       # display/driver issues shouldn't kill the run
        warn(f"bbox editor failed ({e}); skipping interactive box")
        return None


class _BBoxEditor:
    def __init__(self, points, cmin, cmax, step_frac, max_display, title, o3d):
        self.o3d = o3d
        self.title = title
        self.cmin, self.cmax = cmin.copy(), cmax.copy()
        self.init = (cmin.copy(), cmax.copy())
        self.diag = float(np.linalg.norm(cmax - cmin)) or 1.0
        self.step_frac = float(step_frac)         # translate/resize delta as a fraction of extent
        self.result = None

        if points.shape[0] > max_display:        # display-only downsample; crop uses full array
            sel = np.random.choice(points.shape[0], max_display, replace=False)
            points = points[sel]
        self.display_pts = np.ascontiguousarray(points, dtype=np.float64)

    # --- edits ---
    def _step(self):
        return self.step_frac * self.diag

    def _translate(self, signs):
        v = np.asarray(signs, float) * self._step()
        self.cmin += v
        self.cmax += v

    def _resize(self, signs):
        d = np.asarray(signs, float) * self._step()
        self.cmin -= d
        self.cmax += d
        bad = self.cmax - self.cmin < 1e-4        # keep the box non-degenerate
        if bad.any():
            mid = (self.cmin + self.cmax) / 2
            self.cmin[bad] = mid[bad] - 5e-5
            self.cmax[bad] = mid[bad] + 5e-5

    def _scale_step(self, factor):
        self.step_frac = float(np.clip(self.step_frac * factor, 1e-4, 1.0))
        info(f"step size: {self.step_frac * 100:.2f}% of scene extent")

    def _refresh(self, vis):
        self.wire.points = self.o3d.utility.Vector3dVector(_corners(self.cmin, self.cmax))
        vis.update_geometry(self.wire)
        return False

    def run(self):
        o3d = self.o3d
        info(KEYMAP_HELP)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.display_pts)
        pcd.paint_uniform_color([0.45, 0.45, 0.45])

        self.wire = o3d.geometry.LineSet()
        self.wire.points = o3d.utility.Vector3dVector(_corners(self.cmin, self.cmax))
        self.wire.lines = o3d.utility.Vector2iVector(_EDGES)
        self.wire.paint_uniform_color([0.1, 0.9, 1.0])

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(self.title, 1280, 800)
        vis.add_geometry(pcd)
        vis.add_geometry(self.wire)

        def edit(fn):
            def cb(vis):
                fn()
                return self._refresh(vis)
            return cb

        # translate (WASD/QE) and resize (IKJL/UO) apply the current, N/M-adjustable step.
        binds = {
            "A": lambda: self._translate([-1, 0, 0]), "D": lambda: self._translate([1, 0, 0]),
            "W": lambda: self._translate([0, 1, 0]),  "S": lambda: self._translate([0, -1, 0]),
            "Q": lambda: self._translate([0, 0, 1]),  "E": lambda: self._translate([0, 0, -1]),
            "L": lambda: self._resize([1, 0, 0]),     "J": lambda: self._resize([-1, 0, 0]),
            "I": lambda: self._resize([0, 1, 0]),     "K": lambda: self._resize([0, -1, 0]),
            "O": lambda: self._resize([0, 0, 1]),     "U": lambda: self._resize([0, 0, -1]),
            "EQUAL": lambda: self._resize([1, 1, 1]), "MINUS": lambda: self._resize([-1, -1, -1]),
            "M": lambda: self._scale_step(1.5),       "N": lambda: self._scale_step(1 / 1.5),
            "R": lambda: (self.cmin.__setitem__(slice(None), self.init[0]),
                          self.cmax.__setitem__(slice(None), self.init[1])),
        }
        for name, fn in binds.items():
            vis.register_key_callback(_KEY[name], edit(fn))

        def accept(vis):
            self.result = (self.cmin.copy(), self.cmax.copy())
            vis.close()
            return False

        def cancel(vis):
            self.result = None
            vis.close()
            return False

        vis.register_key_callback(_KEY["ENTER"], accept)
        vis.register_key_callback(_KEY["ESCAPE"], cancel)

        vis.run()
        vis.destroy_window()
        return self.result
