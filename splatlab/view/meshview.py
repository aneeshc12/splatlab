"""Pick a mesh off disk and show it next to the splat.

The mesh is read **server-side** from a path, not pushed up from the browser with an
upload widget: the file already lives on the machine running the viewer, and routing it
through the client would mean shipping it up the websocket only to ship it back down.

The display geometry itself still has to reach the browser over the websocket -- viser
has no public hook for serving arbitrary files from its HTTP server, and every scene
node is a websocket message (zstd-compressed in transit). What is controllable is how
much geometry gets sent, so loading decimates to a triangle budget first. The file on
disk is never touched; decimation only affects what is drawn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MESH_SUFFIXES = (".obj", ".ply", ".glb", ".stl")

# Roughly where a collision mesh stops being a smooth thing to orbit in a browser.
DEFAULT_TRIANGLE_BUDGET = 400_000


def discover_meshes(roots, limit: int = 60) -> list[Path]:
    """Mesh files under `roots`, newest first.

    Scoped to the usual output locations rather than a full recursive walk: scene dirs
    also hold thousands of images, and `mesh/` and `objects/` are where the pipeline
    actually writes geometry.
    """
    found: dict[Path, float] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        patterns = ["*", "mesh/*", "objects/*", "*/mesh/*", "*/objects/*"]
        for pattern in patterns:
            for path in root.glob(pattern):
                if path.is_file() and path.suffix.lower() in MESH_SUFFIXES:
                    try:
                        found[path.resolve()] = path.stat().st_mtime
                    except OSError:
                        continue
    return sorted(found, key=lambda p: found[p], reverse=True)[:limit]


def read_mesh(path):
    """(vertices, faces) exactly as on disk: float64 / int64, faces in file order.

    `process=False` so trimesh neither merges vertices nor drops faces -- face `i` here
    is the `i`-th `f` line, the same numbering open3d (and so the exporter) reads.
    Terrain labels index faces by that number.
    """
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )


def decimate(vertices, faces, triangle_budget: int):
    """Quadric-decimate to `triangle_budget` faces; unchanged if already under it."""
    if not triangle_budget or len(faces) <= triangle_budget:
        return vertices, faces
    import open3d as o3d

    o3d_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(faces),
    )
    o3d_mesh = o3d_mesh.simplify_quadric_decimation(int(triangle_budget))
    return (
        np.asarray(o3d_mesh.vertices, dtype=np.float64),
        np.asarray(o3d_mesh.triangles, dtype=np.int64),
    )


def load_mesh(path, triangle_budget: int = DEFAULT_TRIANGLE_BUDGET):
    """Read a mesh from disk, decimating it to `triangle_budget` for display.

    Returns (vertices, faces, stats). `stats` reports the on-disk triangle count and
    what is actually being sent, so the panel can say when it decimated.
    """
    vertices, faces, stats, _ = _load_with_source(path, triangle_budget)
    return vertices, faces, stats


def _load_with_source(path, triangle_budget):
    source_vertices, source_faces = read_mesh(path)
    vertices, faces = decimate(source_vertices, source_faces, triangle_budget)
    stats = {
        "source_faces": len(source_faces),
        "sent_faces": len(faces),
        "sent_vertices": len(vertices),
        "decimated": len(faces) < len(source_faces),
    }
    return (
        vertices.astype(np.float32), faces.astype(np.uint32), stats,
        (source_vertices, source_faces),
    )


class MeshView:
    """The loaded-mesh scene node plus its panel."""

    def __init__(self, server, search_roots, name: str = "/loaded_mesh"):
        self.server = server
        self.name = name
        self.search_roots = [Path(r) for r in search_roots]
        self.handle = None
        self.path: Path | None = None
        self.bounds: np.ndarray | None = None
        # set by populate_gui; everything that puts a mesh on screen goes through
        # show_file so the panel's controls always own whatever is displayed
        self._controls: dict = {}
        self._options: list[str] = []
        # the full-resolution mesh as read, and the decimated copy that was sent; the
        # terrain painter labels the former and colours the latter
        self.source_vertices = self.source_faces = None
        self.display_vertices = self.display_faces = None
        # called as fn(self) after every show_file, once the mesh is on screen
        self.on_load: list = []

    def load(self, path, triangle_budget: int) -> dict:
        path = Path(path).expanduser()
        if not path.is_file():
            raise RuntimeError(f"no such file: {path}")
        vertices, faces, stats, source = _load_with_source(path, triangle_budget)
        if len(faces) == 0:
            raise RuntimeError(f"{path.name} has no triangles")

        if self.handle is not None:
            self.handle.remove()
        self.handle = self.server.scene.add_mesh_simple(
            self.name, vertices=vertices, faces=faces,
            color=(120, 200, 255), opacity=1.0, side="double", visible=True,
        )
        self.path = path
        self.source_vertices, self.source_faces = source
        self.display_vertices, self.display_faces = vertices, faces
        self.bounds = np.stack(
            [vertices.min(axis=0), vertices.max(axis=0)]
        ).astype(np.float64)
        return stats

    def _apply_display_state(self) -> None:
        """Push the panel's checkboxes onto the current scene node."""
        if self.handle is None or not self._controls:
            return
        self.handle.visible = self._controls["show"].value
        self.handle.wireframe = self._controls["wireframe"].value
        self.handle.opacity = self._controls["opacity"].value

    def show_file(self, path) -> str:
        """Load `path` and put it under this panel's controls. Returns a status note.

        The single entry point for displaying a mesh, whichever way it arrived -- the
        Load button or a finished extraction. A mesh added straight to the scene would
        have no toggles attached to it.
        """
        # resolved so the panel's path always matches how the dropdown spells it
        path = Path(path).expanduser().resolve()
        budget = int(self._controls["budget"].value) if self._controls else DEFAULT_TRIANGLE_BUDGET
        stats = self.load(path, budget)
        note = (
            f"{stats['sent_faces']:,} of {stats['source_faces']:,} tris"
            if stats["decimated"]
            else f"{stats['sent_faces']:,} tris"
        )
        if self._controls:
            # a mesh you just asked for should be on screen, and the checkbox has to
            # agree with the node or it takes two clicks to hide again
            self._controls["show"].value = True
            self._controls["path"].value = str(path)
            self._controls["status"].value = f"[ok] {path.name}: {note}"
        self._apply_display_state()
        for listener in self.on_load:
            # the mesh is already on screen; a listener failing (e.g. the terrain
            # painter) must not turn a successful load into a failed one
            try:
                listener(self)
            except Exception as exc:
                name = getattr(listener, "__qualname__", listener)
                print(f"[x] mesh load listener {name}: {exc}")
        return note

    def rescan(self) -> int:
        """Refresh the discovered-mesh dropdown (after an extraction writes one)."""
        if not self._controls:
            return 0
        found = discover_meshes(self.search_roots)
        self._options = ["(type a path below)"] + [str(p) for p in found]
        self._controls["found"].options = tuple(self._options)
        return len(found)

    def populate_gui(self, server) -> dict:
        found = discover_meshes(self.search_roots)
        options = ["(type a path below)"] + [str(p) for p in found]
        self._options = options

        with server.gui.add_folder("Mesh"):
            found_dropdown = server.gui.add_dropdown(
                "Found", tuple(options), initial_value=options[0],
                hint="Mesh files discovered next to the splat, newest first.",
            )
            path_text = server.gui.add_text(
                "Path", initial_value="",
                hint="Any path on the machine running the viewer. Read server-side;"
                     " nothing is uploaded from the browser.",
            )

            @found_dropdown.on_update
            def _(_) -> None:
                if found_dropdown.value != self._options[0]:
                    path_text.value = found_dropdown.value

            budget_number = server.gui.add_number(
                "Triangle budget", initial_value=DEFAULT_TRIANGLE_BUDGET,
                min=1000, max=20_000_000, step=1000,
                hint="Decimate above this before sending to the browser. The file on"
                     " disk is untouched; this only bounds the websocket payload.",
            )
            load_button = server.gui.add_button(
                "Load mesh", hint="Read the mesh from disk and show it."
            )
            rescan_button = server.gui.add_button(
                "Rescan", hint="Look for mesh files again (after an extraction)."
            )
            status_text = server.gui.add_text(
                "Status", initial_value="none loaded", disabled=True
            )

            show_checkbox = server.gui.add_checkbox(
                "Show mesh", initial_value=True,
                hint="Mesh visibility, independent of the splat's.",
            )

            @show_checkbox.on_update
            def _(_) -> None:
                if self.handle is not None:
                    self.handle.visible = show_checkbox.value

            wireframe_checkbox = server.gui.add_checkbox("Wireframe", initial_value=False)

            @wireframe_checkbox.on_update
            def _(_) -> None:
                if self.handle is not None:
                    self.handle.wireframe = wireframe_checkbox.value

            opacity_slider = server.gui.add_slider(
                "Mesh opacity", min=0.0, max=1.0, step=0.01, initial_value=1.0
            )

            @opacity_slider.on_update
            def _(_) -> None:
                if self.handle is not None:
                    self.handle.opacity = opacity_slider.value

            self._controls = {
                "show": show_checkbox, "wireframe": wireframe_checkbox,
                "opacity": opacity_slider, "budget": budget_number,
                "path": path_text, "status": status_text, "found": found_dropdown,
            }

            @load_button.on_click
            def _(_) -> None:
                load_button.disabled = True
                try:
                    note = self.show_file(path_text.value)
                    print(f"[ok] mesh {self.path} ({note})")
                except Exception as exc:
                    status_text.value = f"[x] {exc}"
                    print(f"[x] mesh load failed: {exc}")
                finally:
                    load_button.disabled = False

            @rescan_button.on_click
            def _(_) -> None:
                status_text.value = f"found {self.rescan()} mesh file(s)"

        return {
            "mesh_found_dropdown": found_dropdown,
            "mesh_path_text": path_text,
            "mesh_budget_number": budget_number,
            "mesh_load_button": load_button,
            "mesh_rescan_button": rescan_button,
            "mesh_status_text": status_text,
            "mesh_show_checkbox": show_checkbox,
            "mesh_wireframe_checkbox": wireframe_checkbox,
            "mesh_opacity_slider": opacity_slider,
            "mesh_view": self,
        }
