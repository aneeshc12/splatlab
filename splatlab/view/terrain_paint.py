"""Terrain painting: assign a terrain index to every face of a collision mesh.

The index is what later decides a face's physics material (friction, restitution, ...);
this module only maintains the face -> index mapping and the tools for editing it. Index
0 means "unassigned".

Painting is a **box drag** on the canvas. viser reports the rectangle in normalized
screen coordinates, and the server projects the mesh through the client's camera to
find the faces it covers -- nothing about the mesh is round-tripped through the
browser. A face is selected when its projected triangle overlaps the rectangle (a
separating-axis test, so a triangle larger than the box still counts), not merely when
a vertex lands inside it.

Labels live on the **source** faces, the mesh exactly as it sits on disk, indexed in
file order (the order of the OBJ's `f` lines, which is also how open3d and the exporter
read it). The browser is sent a decimated copy (see `meshview.py`), so what is drawn is
derived: each display face takes the label of the nearest source face. Selection never
touches the display copy, so decimation cannot make it miss or invent faces.

The display is one mesh node per index rather than one mesh with per-face colours:
`add_mesh_simple` only takes a single colour, and a node per index gives crisp region
boundaries. A paint re-sends only the nodes whose face sets changed.
"""
from __future__ import annotations

import copy
import json
import math
import re
import threading
from pathlib import Path

import numpy as np

UNASSIGNED = 0

# index 0 is the neutral "unassigned" grey; the rest are the 16 high-contrast colours
# from Sasha Trubetskoy's list, so neighbouring indices never look alike
PALETTE = (
    (150, 150, 150),
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
    (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
)
MAX_INDEX = len(PALETTE) - 1
NO_IMPORT_SOURCE = "(none found - type a path)"

# hole-fill preview colours: white = will be filled, red = crosses the box edge
# (skipped), orange = inside but over the perimeter limit (skipped)
HOLE_COLOURS = {"fill": (255, 255, 255), "crosses": (230, 0, 0), "too_big": (255, 140, 0)}
DEFAULT_MAX_HOLE_PERIMETER = 2.0

LABEL_SUFFIX = ".terrain_labels.npy"
MATERIALS_SUFFIX = ".terrain_materials.json"
MATERIALS_FORMAT = "splatlab-terrain-materials"
MATERIALS_VERSION = 1
# external friction -> appearance map format; built from a painted splat, so it carries the
# same index -> name / friction table and can seed another scene's labels
APPEARANCE_SUFFIX = ".terrain_appearance"
APPEARANCE_FORMAT = "rt_vision-terrain-appearance"

# per-material fields the USD step reads (UsdPhysics.MaterialAPI names, snake_cased).
# Everything else in a record -- notes, extra parameters -- is carried through untouched.
PHYSICS_KEYS = ("static_friction", "dynamic_friction", "restitution")


def labels_path_for(mesh_path) -> Path:
    """Where the labels for `mesh_path` are saved: beside it, same stem."""
    mesh_path = Path(mesh_path)
    return mesh_path.with_name(mesh_path.stem + LABEL_SUFFIX)


def materials_path_for(mesh_path) -> Path:
    """Where the index -> material table for `mesh_path` is saved, beside the labels."""
    mesh_path = Path(mesh_path)
    return mesh_path.with_name(mesh_path.stem + MATERIALS_SUFFIX)


def parse_friction(text: str) -> float | None:
    """GUI text -> friction coefficient. Blank = unset; otherwise a finite number >= 0."""
    text = text.strip()
    if not text:
        return None
    mu = float(text)  # ValueError on junk, which the caller reports
    if not math.isfinite(mu) or mu < 0:
        raise ValueError(f"friction must be a finite number >= 0, got {text!r}")
    return mu


def filled_path_for(mesh_path) -> Path:
    """`<stem>_filled.obj` beside the mesh, or `_filled2`, `_filled3`, ... -- never an
    existing file. Filling an already-filled mesh numbers on from its base stem.

    Always a new file: labels belong to one exact mesh, and the source keeps its own.
    """
    mesh_path = Path(mesh_path)
    base = re.sub(r"_filled\d*$", "", mesh_path.stem)
    k = 1
    while True:
        candidate = mesh_path.with_name(f"{base}_filled{'' if k == 1 else k}.obj")
        if not candidate.exists():
            return candidate
        k += 1


def file_sha256(path) -> str:
    """Hex SHA-256 of a file's bytes. Ties a label set to one exact mesh file."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def default_name(index: int) -> str:
    """What an index is called until someone names it. 0 is not a terrain type."""
    return "unassigned" if index == UNASSIGNED else f"terrain_{index}"


# ---------------------------------------------------------------------------
# selection geometry
# ---------------------------------------------------------------------------

def camera_frame(camera):
    """(R_c2w, position, vertical fov, aspect, near) from a viser CameraHandle.

    viser follows OpenCV: +Z looks forward, +Y points down the image, and `fov` is the
    vertical field of view (nerfview builds K from it the same way).
    """
    import viser.transforms as vt

    R = vt.SO3(np.asarray(camera.wxyz)).as_matrix()
    return (
        R, np.asarray(camera.position, dtype=np.float64),
        float(camera.fov), float(camera.aspect), float(camera.near),
    )


def project(points, R, t, fov, aspect):
    """World points -> (uv in normalized OpenCV screen coords [0, 1], camera depth z)."""
    cam = (np.asarray(points, dtype=np.float64) - t) @ R  # == R^T (p - t), row-wise
    z = cam[:, 2]
    tan_half = np.tan(fov / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = 0.5 + cam[:, 0] / z / (2.0 * tan_half * aspect)
        v = 0.5 + cam[:, 1] / z / (2.0 * tan_half)
    return np.stack([u, v], axis=1), z


def faces_in_rect(vertices, faces, R, t, fov, aspect, rect_min, rect_max, near=1e-3):
    """Indices of faces whose projected triangle overlaps the screen rectangle.

    Faces with any vertex at or behind the near plane are skipped: their projection is
    not a triangle any more, and a face straddling the camera is never what a box drag
    on the canvas meant.
    """
    uv, z = project(vertices, R, t, fov, aspect)
    in_front = z > near
    rmin = np.minimum(rect_min, rect_max)
    rmax = np.maximum(rect_min, rect_max)

    # axis-aligned prefilter: this is the rectangle's two SAT axes
    front = in_front[faces].all(axis=1)
    tri = uv[faces]                                    # (F, 3, 2)
    lo = tri.min(axis=1)
    hi = tri.max(axis=1)
    cand = front & (hi >= rmin).all(axis=1) & (lo <= rmax).all(axis=1)
    idx = np.nonzero(cand)[0]
    if len(idx) == 0:
        return idx

    # remaining SAT axes: the three edge normals of each triangle
    tri = tri[idx]
    corners = np.array(
        [[rmin[0], rmin[1]], [rmax[0], rmin[1]], [rmax[0], rmax[1]], [rmin[0], rmax[1]]]
    )
    keep = np.ones(len(idx), dtype=bool)
    for k in range(3):
        edge = tri[:, (k + 1) % 3] - tri[:, k]
        normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1)      # (M, 2)
        tri_proj = np.einsum("mvd,md->mv", tri, normal)           # (M, 3)
        box_proj = corners @ normal.T                             # (4, M)
        separated = (box_proj.max(axis=0) < tri_proj.min(axis=1)) | (
            box_proj.min(axis=0) > tri_proj.max(axis=1)
        )
        keep &= ~separated
    return idx[keep]


def visible_faces(raycaster, centroids, face_ids, eye):
    """Subset of `face_ids` whose centroid is not hidden behind other geometry.

    One ray per face from the eye to its centroid; the face is visible if the first hit
    is the face itself or lies no nearer than the centroid. A face whose centroid is
    covered but whose corner peeks out is dropped -- this is a centroid test.
    """
    import open3d.core as o3c

    if len(face_ids) == 0:
        return face_ids
    target = centroids[face_ids]
    dirs = target - eye
    dist = np.linalg.norm(dirs, axis=1)
    dirs = dirs / np.maximum(dist, 1e-12)[:, None]
    rays = np.concatenate([np.broadcast_to(eye, dirs.shape), dirs], axis=1)
    hits = raycaster.cast_rays(o3c.Tensor(rays.astype(np.float32)))
    hit_id = hits["primitive_ids"].numpy().astype(np.int64)
    t_hit = hits["t_hit"].numpy().astype(np.float64)
    tol = np.maximum(1e-4 * dist, 1e-5)
    visible = (hit_id == face_ids) | (t_hit >= dist - tol)
    return face_ids[visible]


# ---------------------------------------------------------------------------
# the mapping
# ---------------------------------------------------------------------------

class TerrainLabels:
    """face -> terrain index, index -> material record, and a one-step undo buffer.

    The buffer holds exactly the faces the last paint changed and what they were before,
    so undo is exact even when the box overlapped earlier strokes. A paint that changed
    nothing does not overwrite the buffer: re-dragging over an already-painted region
    must not cost you the ability to undo the stroke before it.

    `materials` maps an index to a free-form record: `name`, `color` and the
    `PHYSICS_KEYS` are understood, anything else is preserved as-is. A missing name or
    colour falls back to `default_name` / `PALETTE`. On save the table is completed for
    every index in use, so the file always describes every index the labels contain
    (physics fields are never invented -- an unset one stays absent). Material edits
    are not undoable.
    """

    def __init__(self, n_faces: int):
        self.labels = np.zeros(int(n_faces), dtype=np.int16)
        self.materials: dict[int, dict] = {}
        self._last: tuple[np.ndarray, np.ndarray, int] | None = None
        self.dirty = False

    @property
    def n_faces(self) -> int:
        return len(self.labels)

    @property
    def can_undo(self) -> bool:
        return self._last is not None

    @property
    def last_op(self) -> tuple[int, int] | None:
        """(index painted, faces changed) of the buffered operation."""
        if self._last is None:
            return None
        return self._last[2], len(self._last[0])

    def paint(self, face_ids, index: int) -> np.ndarray:
        """Assign `index` to `face_ids`. Returns the faces that actually changed."""
        face_ids = np.unique(np.asarray(face_ids, dtype=np.int64))
        changed = face_ids[self.labels[face_ids] != index]
        if len(changed):
            self._last = (changed, self.labels[changed].copy(), int(index))
            self.labels[changed] = index
            self.dirty = True
        return changed

    def undo(self) -> np.ndarray:
        """Revert the buffered operation and empty the buffer. Returns the faces touched."""
        if self._last is None:
            return np.empty(0, dtype=np.int64)
        faces, previous, _ = self._last
        self.labels[faces] = previous
        self._last = None
        self.dirty = True
        return faces

    def counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=MAX_INDEX + 1)

    def name_of(self, index: int) -> str:
        return self.explicit_name(index) or default_name(int(index))

    def explicit_name(self, index: int) -> str:
        """The typed name, or '' when the index is still on its default."""
        return self.materials.get(int(index), {}).get("name", "")

    def color_of(self, index: int) -> tuple[int, int, int]:
        record = self.materials.get(int(index), {})
        if "color" in record:
            return tuple(int(c) for c in record["color"])
        return PALETTE[int(index) % len(PALETTE)]

    def set_name(self, index: int, name: str) -> None:
        """Name `index`. Blank, or the default itself, clears it back to the default."""
        index, name = int(index), name.strip()
        record = self.materials.setdefault(index, {})
        if not name or name == default_name(index):
            changed = record.pop("name", None) is not None
        else:
            changed = record.get("name") != name
            record["name"] = name
        if not record:
            del self.materials[index]
        self.dirty |= changed

    def friction_text(self, index: int) -> str:
        """The combined friction as shown in the GUI: 'mu', 'static / dynamic' when a
        hand-edited record has them differ, or '' when unset."""
        record = self.materials.get(int(index), {})
        static = record.get("static_friction")
        dynamic = record.get("dynamic_friction")
        if static is None and dynamic is None:
            return ""
        if static == dynamic:
            return f"{static:g}"
        fmt = lambda v: "-" if v is None else f"{v:g}"
        return f"{fmt(static)} / {fmt(dynamic)}"

    def set_friction(self, index: int, mu: float | None) -> None:
        """Set `static_friction` and `dynamic_friction` together; None clears both."""
        index = int(index)
        record = self.materials.setdefault(index, {})
        before = (record.get("static_friction"), record.get("dynamic_friction"))
        if mu is None:
            record.pop("static_friction", None)
            record.pop("dynamic_friction", None)
        else:
            record["static_friction"] = record["dynamic_friction"] = float(mu)
        after = (record.get("static_friction"), record.get("dynamic_friction"))
        if not record:
            del self.materials[index]
        self.dirty |= after != before

    def material_table(self) -> dict[int, dict]:
        """Every index in use plus every recorded one, name and colour filled in."""
        used = np.nonzero(self.counts())[0].tolist()
        table = {}
        for i in sorted(set(used) | set(self.materials)):
            record = self.materials.get(i, {})
            table[i] = {"name": self.name_of(i), "color": list(self.color_of(i))} | {
                k: v for k, v in record.items() if k not in ("name", "color")
            }
        return table

    def save(self, path, materials_path, mesh_path) -> Path:
        path = Path(path)
        np.save(path, self.labels)
        self.save_materials(materials_path, mesh_path, path.name)
        self.dirty = False
        return path

    def save_materials(self, materials_path, mesh_path, labels_name: str) -> None:
        """Write the material table. File names are relative to the JSON's directory,
        so the mesh, labels and JSON can be moved together.

        `mesh_sha256` pins the exact mesh file the labels index into; export refuses a
        collider whose bytes differ. A mesh that is re-extracted, even with identical
        settings, is a different mesh as far as the labels are concerned.
        """
        mesh_path = Path(mesh_path)
        doc = {
            "format": MATERIALS_FORMAT,
            "version": MATERIALS_VERSION,
            "mesh": mesh_path.name,
            "mesh_sha256": file_sha256(mesh_path),
            "face_labels": labels_name,
            "n_faces": self.n_faces,
            # JSON object keys are strings; load_materials turns them back into ints
            "materials": {str(i): r for i, r in self.material_table().items()},
        }
        Path(materials_path).write_text(json.dumps(doc, indent=2) + "\n")

    def load(self, path) -> None:
        labels = np.load(path)
        if labels.shape != self.labels.shape:
            raise RuntimeError(
                f"{Path(path).name} has {labels.shape[0]:,} labels for a mesh with"
                f" {self.n_faces:,} faces"
            )
        if labels.size and (labels.min() < 0 or labels.max() > MAX_INDEX):
            raise RuntimeError(
                f"{Path(path).name} has indices outside 0-{MAX_INDEX}"
            )
        self.labels = labels.astype(np.int16)
        self._last = None
        self.dirty = False

    def load_materials(self, path) -> list[str]:
        """Read a material table. Returns warnings about entries that were dropped.

        Raises (leaving `materials` untouched) when the file as a whole is unusable:
        unparseable, not this format, or for a different face count. Inside a usable
        file, a bad record or a bad `name`/`color` is dropped with a warning rather than
        failing the load -- one typo must not cost every other material. Physics fields
        are not validated here; that is the USD step's job.
        """
        name = Path(path).name
        doc = json.loads(Path(path).read_text())
        if not isinstance(doc, dict) or doc.get("format") != MATERIALS_FORMAT:
            raise RuntimeError(f"{name} is not a {MATERIALS_FORMAT} file")
        if doc.get("n_faces", self.n_faces) != self.n_faces:
            raise RuntimeError(
                f"{name} describes {doc['n_faces']} faces, mesh has {self.n_faces:,}"
            )
        raw = doc.get("materials", {})
        if not isinstance(raw, dict):
            raise RuntimeError(f"{name}: 'materials' is not an object")

        materials, warnings = {}, []
        for key, record in raw.items():
            try:
                index = int(key)
            except (TypeError, ValueError):
                warnings.append(f"key {key!r} is not an index")
                continue
            if not 0 <= index <= MAX_INDEX or not isinstance(record, dict):
                warnings.append(f"index {key}: out of range or not an object")
                continue
            record = dict(record)
            if "name" in record and not isinstance(record["name"], str):
                warnings.append(f"index {index}: bad name {record.pop('name')!r}")
            if "color" in record and not _is_rgb(record["color"]):
                warnings.append(f"index {index}: bad color {record.pop('color')!r}")
            materials[index] = record
        self.materials = materials
        self.dirty = False
        return warnings

    def import_materials(self, path) -> tuple[list[int], list[str]]:
        """Merge another splat's index -> name / friction table into this one.

        Reads either a terrain appearance map (`APPEARANCE_FORMAT`, records
        keyed by name and carrying `index`) or a splatlab material table (keyed by
        index). Only `name` and the `PHYSICS_KEYS` are taken; colours, colour statistics
        and that file's face labels belong to the other mesh and are not. Indices the
        file does not mention keep their records, and no face changes index. The face
        count is deliberately not checked: the table is meant to move between meshes.

        Returns (indices imported, warnings). Raises, changing nothing, when the file as
        a whole is unusable.
        """
        name = Path(path).name
        doc = json.loads(Path(path).read_text())
        fmt = doc.get("format") if isinstance(doc, dict) else None
        if fmt not in (MATERIALS_FORMAT, APPEARANCE_FORMAT):
            raise RuntimeError(
                f"{name} is neither a {MATERIALS_FORMAT} nor a {APPEARANCE_FORMAT} file"
            )
        raw = doc.get("materials", {})
        if not isinstance(raw, dict):
            raise RuntimeError(f"{name}: 'materials' is not an object")

        incoming, warnings = {}, []
        for key, record in raw.items():
            if not isinstance(record, dict):
                warnings.append(f"{key!r}: not an object")
                continue
            try:
                if fmt == APPEARANCE_FORMAT:
                    index, label = int(record["index"]), str(key)
                else:
                    index, label = int(key), record.get("name")
            except (KeyError, TypeError, ValueError):
                warnings.append(f"{key!r}: no usable index")
                continue
            if not 0 <= index <= MAX_INDEX:
                warnings.append(f"{key!r}: index {index} out of range 0-{MAX_INDEX}")
                continue
            if index in incoming:
                warnings.append(f"index {index} appears twice; kept the first")
                continue
            fields = {}
            if isinstance(label, str) and label.strip():
                fields["name"] = label.strip()
            for k in PHYSICS_KEYS:
                value = record.get(k)
                if value is None:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not math.isfinite(value) or value < 0:
                    warnings.append(f"index {index}: bad {k} {value!r}")
                    continue
                fields[k] = float(value)
            incoming[index] = fields
        if not incoming:
            raise RuntimeError(f"{name} has no usable materials")

        for index, fields in incoming.items():
            record = self.materials.setdefault(index, {})
            # the table is replaced wholesale for these indices: a stale local friction
            # left beside an imported name would pair one material's name with another's mu
            for k in ("name", *PHYSICS_KEYS):
                record.pop(k, None)
            record.update(fields)
            if record.get("name") == default_name(index):
                del record["name"]
            if not record:
                del self.materials[index]
        self.dirty = True
        return sorted(incoming), warnings


def find_material_tables(mesh_path) -> list[Path]:
    """Label tables of other scenes beside this one, for the import dropdown.

    Looks at `<scenes>/*/recon_*/mesh/` only (the mesh sits at
    `<scenes>/<scene>/<recon>/mesh/`), never a full walk: scene dirs hold thousands of
    images. The loaded mesh's own table is left out.
    """
    mesh_path = Path(mesh_path).resolve()
    if len(mesh_path.parents) < 4:
        return []
    root = mesh_path.parents[3]
    own = materials_path_for(mesh_path)
    found = set()
    for pattern in (f"*{MATERIALS_SUFFIX}", f"*{APPEARANCE_SUFFIX}*.json"):
        found.update(root.glob(f"*/recon_*/mesh/{pattern}"))
    found.discard(own)
    return sorted(found)


def _is_rgb(value) -> bool:
    return (
        isinstance(value, (list, tuple)) and len(value) == 3
        and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255
                for c in value)
    )


def _free_backup_path(path: Path) -> Path:
    """`<path>.bak`, or `.bak1`, `.bak2`, ... -- never an existing file."""
    candidate, n = path.with_name(path.name + ".bak"), 0
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.name}.bak{n}")
    return candidate


# ---------------------------------------------------------------------------
# viewer panel
# ---------------------------------------------------------------------------

class TerrainPainter:
    """The terrain-painting panel plus its per-index display nodes.

    Paints whatever mesh the Mesh panel has loaded: `MeshView` calls `attach` after
    every load, so the painter and the panel can never disagree about the mesh.
    """

    def __init__(self, server, mesh_view, name_prefix: str = "/terrain_label_"):
        self.server = server
        self.mesh_view = mesh_view
        self.name_prefix = name_prefix  # flat names: no implicit parent frames
        self.lock = threading.Lock()

        self.mesh_path: Path | None = None
        self.labels: TerrainLabels | None = None
        self.vertices = None          # source mesh, the one that is labelled
        self.faces = None
        self.centroids = None
        self._raycaster = None        # built on first visible-only paint
        self.display_vertices = None
        self.display_faces = None
        self.display_to_source = None  # (Fd,) nearest source face per display face
        self.nodes: dict[int, object] = {}
        self._controls: dict = {}
        self._paint_cb = None
        self._syncing_fields = False
        # saved files that exist but could not be read at load time; a save backs them
        # up instead of overwriting them, since their contents never reached the viewer
        self._unread: set[Path] = set()
        self._fill_box = None          # BoxWidget, built in populate_gui
        self._hole_preview = None      # line-segments node from "Find holes"
        self._o3d_cache = None         # (path, open3d mesh) for find / fill

        mesh_view.on_load.append(self.attach)

    # --- mesh ------------------------------------------------------------------

    def attach(self, mesh_view) -> None:
        """Take over the mesh `mesh_view` just loaded; loads saved labels if present."""
        from scipy.spatial import cKDTree

        with self.lock:
            if self.labels is not None and self.labels.dirty:
                print(f"[x] unsaved terrain labels for {self.mesh_path} discarded")
            self.mesh_path = mesh_view.path
            self.vertices = mesh_view.source_vertices
            self.faces = mesh_view.source_faces
            self.centroids = self.vertices[self.faces].mean(axis=1)
            self._raycaster = None
            self.display_vertices = mesh_view.display_vertices
            self.display_faces = mesh_view.display_faces
            if len(self.display_faces) == len(self.faces):
                self.display_to_source = np.arange(len(self.faces))
            else:
                display_centroids = self.display_vertices[self.display_faces].mean(axis=1)
                _, self.display_to_source = cKDTree(self.centroids).query(display_centroids)

            # Neither file is required, and neither can stop the mesh from loading: a
            # missing or unreadable one leaves that half empty (all faces unassigned /
            # default names and colours) and says so in the status line.
            self.labels = TerrainLabels(len(self.faces))
            notes = []
            self._unread = set()
            saved = labels_path_for(self.mesh_path)
            if saved.is_file():
                try:
                    self.labels.load(saved)
                    notes.append(f"loaded {saved.name}")
                except Exception as exc:
                    self._unread.add(saved)
                    notes.append(f"[x] ignored {saved.name}: {exc}")
            saved_materials = materials_path_for(self.mesh_path)
            if saved_materials.is_file():
                try:
                    warnings = self.labels.load_materials(saved_materials)
                    notes.append(f"loaded {saved_materials.name}")
                    notes += [f"[x] {w}" for w in warnings]
                except Exception as exc:
                    self.labels.materials = {}
                    self._unread.add(saved_materials)
                    notes.append(f"[x] ignored {saved_materials.name}: {exc}")
            note = "; ".join(notes) or "new labels"
            for line in notes:
                if line.startswith("[x]"):
                    print(line)

            self._clear_nodes()
            self._clear_hole_preview()
            self._o3d_cache = None
            self._redraw(range(MAX_INDEX + 1))
        self._refresh_readouts(status=note)
        if self._controls:
            self._controls["paint"].disabled = False
            self._controls["import"].disabled = False
            for key in ("fit_mesh", "find_holes", "fill_holes"):
                self._controls[key].disabled = False
            index = int(self._controls["index"].value)
            self._controls["colour"].value = self.labels.color_of(index)
            self._show_index_fields(index)
            self._refresh_import_sources()

    def _load_raycaster(self):
        if self._raycaster is None:
            import open3d as o3d

            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(
                o3d.core.Tensor(self.vertices.astype(np.float32)),
                o3d.core.Tensor(self.faces.astype(np.uint32)),
            )
            self._raycaster = scene
        return self._raycaster

    # --- display ---------------------------------------------------------------

    def _clear_nodes(self) -> None:
        for handle in self.nodes.values():
            handle.remove()
        self.nodes = {}

    def _redraw(self, indices) -> None:
        """Rebuild the display nodes for `indices` from the current labels."""
        display_labels = self.labels.labels[self.display_to_source]
        show = self._controls["show"].value if self._controls else True
        opacity = self._controls["opacity"].value if self._controls else 1.0
        for index in indices:
            index = int(index)
            if index in self.nodes:
                self.nodes.pop(index).remove()
            faces = self.display_faces[display_labels == index]
            if len(faces) == 0:
                continue
            # send only the vertices this index uses, not the whole mesh per node
            used, compact = np.unique(faces, return_inverse=True)
            self.nodes[index] = self.server.scene.add_mesh_simple(
                f"{self.name_prefix}{index}",
                vertices=self.display_vertices[used].astype(np.float32),
                faces=compact.reshape(-1, 3).astype(np.uint32),
                color=self.labels.color_of(index), opacity=opacity, side="double", visible=show,
            )

    def _redraw_changed(self, source_faces, previous_labels) -> None:
        """Redraw only the indices a paint or undo moved faces in or out of."""
        affected = set(np.unique(previous_labels).tolist())
        affected |= set(np.unique(self.labels.labels[source_faces]).tolist())
        self._redraw(sorted(affected))

    # --- edits -----------------------------------------------------------------

    def paint_rect(self, camera, rect_min, rect_max) -> str:
        if self.labels is None:
            return "[x] no mesh loaded"
        index = int(self._controls["index"].value)
        R, t, fov, aspect, near = camera_frame(camera)
        with self.lock:
            hit = faces_in_rect(
                self.vertices, self.faces, R, t, fov, aspect,
                np.asarray(rect_min), np.asarray(rect_max), near=near,
            )
            n_hit = len(hit)
            if self._controls["visible_only"].value:
                hit = visible_faces(self._load_raycaster(), self.centroids, hit, t)
            previous = self.labels.labels[hit].copy()
            changed = self.labels.paint(hit, index)
            if len(changed):
                self._redraw_changed(hit, previous)
        occluded = f", {n_hit - len(hit):,} occluded" if n_hit != len(hit) else ""
        return (
            f"[ok] index {index}: {len(changed):,} faces changed"
            f" ({len(hit):,} in box{occluded})"
        )

    def undo(self) -> str:
        if self.labels is None or not self.labels.can_undo:
            return "nothing to undo"
        with self.lock:
            index, _ = self.labels.last_op
            before = np.full(1, index, dtype=np.int16)
            faces = self.labels.undo()
            self._redraw_changed(faces, before)
        return f"[ok] undid index {index} on {len(faces):,} faces"

    def save(self) -> str:
        if self.labels is None:
            return "[x] no mesh loaded"
        with self.lock:
            materials_path = materials_path_for(self.mesh_path)
            backups = []
            for unread in sorted(self._unread):
                if unread.is_file():
                    backup = _free_backup_path(unread)
                    unread.rename(backup)
                    backups.append(backup.name)
                    print(f"[x] unreadable {unread.name} kept as {backup.name}")
            self._unread = set()
            path = self.labels.save(
                labels_path_for(self.mesh_path), materials_path, self.mesh_path
            )
        print(f"[ok] terrain labels -> {path} (+ {materials_path.name})")
        kept = f"; unreadable files kept as {', '.join(backups)}" if backups else ""
        return f"[ok] saved {path.name} + {materials_path.name}{kept}"

    def import_table(self, path) -> str:
        if self.labels is None:
            return "[x] no mesh loaded"
        path = Path(path).expanduser()
        if not path.is_file():
            return f"[x] import: {path} not found"
        with self.lock:
            indices, warnings = self.labels.import_materials(path)
        for w in warnings:
            print(f"[x] import {path.name}: {w}")
        summary = ", ".join(
            f"{i} {self.labels.name_of(i)} ({self.labels.friction_text(i) or '-'})"
            for i in indices
        )
        skipped = f"; {len(warnings)} skipped (see console)" if warnings else ""
        print(f"[ok] imported from {path}: {summary}")
        return f"[ok] imported {len(indices)} from {path.name}: {summary}{skipped}"

    # --- hole filling ----------------------------------------------------------

    def _clear_hole_preview(self) -> None:
        if self._hole_preview is not None:
            self._hole_preview.remove()
            self._hole_preview = None

    def _open3d_mesh(self):
        """The loaded mesh as open3d reads it -- what the exporter reads. Find and fill
        both use this copy: the painter's own reader numbers vertices differently where
        two holes share a vertex, which splits bow-tie loops differently, and the
        preview must count exactly what the fill will patch. Cached per mesh."""
        import open3d as o3d

        if self._o3d_cache is None or self._o3d_cache[0] != self.mesh_path:
            self._o3d_cache = (
                self.mesh_path, o3d.io.read_triangle_mesh(str(self.mesh_path)))
        return self._o3d_cache[1]

    def find_holes(self, max_perimeter: float) -> str:
        """Classify every hole against the fill box and draw the ones that touch it."""
        from ..mesh.holes import CROSSES, FILL, TOO_BIG, find_holes

        if self.labels is None:
            return "[x] no mesh loaded"
        with self.lock:
            mesh = self._open3d_mesh()
            V = np.asarray(mesh.vertices)
            holes = find_holes(V, np.asarray(mesh.triangles), self._fill_box.aabb,
                               max_perimeter)
        self._clear_hole_preview()
        shown = [h for h in holes if h.status in HOLE_COLOURS]
        if shown:
            segments, colours = [], []
            for h in shown:
                p = V[h.loop]
                segments.append(np.stack([p, np.roll(p, -1, axis=0)], axis=1))
                colours.append(np.tile(HOLE_COLOURS[h.status], (len(p), 2, 1)))
            self._hole_preview = self.server.scene.add_line_segments(
                f"{self.name_prefix}holes",
                points=np.concatenate(segments).astype(np.float32),
                colors=np.concatenate(colours).astype(np.uint8), line_width=3.0,
            )
        count = lambda st: sum(h.status == st for h in holes)
        fill = [h for h in holes if h.status == FILL]
        largest = max((h.perimeter for h in fill), default=0.0)
        return (
            f"{count(FILL)} to fill (largest perimeter {largest:.2f}), skipped:"
            f" {count(CROSSES)} crossing the box edge (red), {count(TOO_BIG)} over the"
            f" perimeter limit (orange)"
        )

    def fill_holes(self, max_perimeter: float) -> str:
        """Fill the box's holes into a new mesh file, carry the labels over, load it.

        Reads the mesh with open3d -- what the exporter reads -- so the written file
        keeps open3d's vertex and face order: the original faces come first, unchanged,
        and the patches are appended with label 0. The written file is read back with
        both open3d and the painter's own reader and checked face for face before
        anything else is written. Labels and the material table (in-memory state,
        unsaved edits included) are saved beside the new mesh; the source mesh and its
        files are never touched.
        """
        import open3d as o3d

        from ..mesh.holes import FILL, fill_holes, find_holes
        from .meshview import read_mesh

        if self.labels is None:
            return "[x] no mesh loaded"
        with self.lock:
            src = self.mesh_path
            mesh = self._open3d_mesh()
            V = np.asarray(mesh.vertices)
            F = np.asarray(mesh.triangles).astype(np.int64)
            if len(F) != self.labels.n_faces:
                return (f"[x] open3d reads {len(F):,} faces from {src.name}, labels have"
                        f" {self.labels.n_faces:,}; not filling")
            holes = find_holes(V, F, self._fill_box.aabb, max_perimeter)
            todo = [h for h in holes if h.status == FILL]
            if not todo:
                return "[x] no fillable holes inside the box (Find holes shows why)"
            V2, F2, n_new_v, n_new_f = fill_holes(V, F, holes)

            out = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(V2), o3d.utility.Vector3iVector(F2))
            if mesh.has_vertex_colors():
                # a fan patch adds one centroid vertex: give it its rim's mean colour
                colours = np.asarray(mesh.vertex_colors)
                extra = [colours[h.loop].mean(axis=0) for h in todo
                         if (h.faces >= len(V)).any()]
                out.vertex_colors = o3d.utility.Vector3dVector(
                    np.concatenate([colours, np.reshape(extra, (-1, 3))]))
            out.compute_vertex_normals()
            if mesh.has_vertex_normals():
                # keep the original vertices' normals exactly; only new ones are computed
                normals = np.asarray(out.vertex_normals).copy()
                normals[: len(V)] = np.asarray(mesh.vertex_normals)
                out.vertex_normals = o3d.utility.Vector3dVector(normals)

            path = filled_path_for(src)
            o3d.io.write_triangle_mesh(str(path), out)
            try:
                for name, (rv, rf) in (
                    ("open3d", (np.asarray(o3d.io.read_triangle_mesh(str(path)).vertices),
                                np.asarray(o3d.io.read_triangle_mesh(str(path)).triangles))),
                    ("painter", read_mesh(path)),
                ):
                    if len(rf) != len(F2) or not np.allclose(
                            rv[rf], V2[F2], atol=1e-4):
                        raise RuntimeError(f"{name} does not read {path.name} back face"
                                           f" for face")
            except Exception:
                path.unlink(missing_ok=True)
                raise

            filled = TerrainLabels(len(F2))
            filled.labels[: len(F)] = self.labels.labels
            filled.materials = copy.deepcopy(self.labels.materials)
            filled.save(labels_path_for(path), materials_path_for(path), path)
            carried = " (unsaved edits carried into it)" if self.labels.dirty else ""
            # everything is in the new mesh's files now; attach must not report it lost
            self.labels.dirty = False
        from .. import provenance

        lo, hi = self._fill_box.aabb
        provenance.append(provenance.log_path_for(path), provenance.record(
            "viewer_fill_holes", command="view", source_mesh=str(src), output_mesh=str(path),
            box_min=[float(v) for v in lo], box_max=[float(v) for v in hi],
            max_perimeter=float(max_perimeter), holes_filled=len(todo),
            faces_added=int(n_new_f), vertices_added=int(n_new_v),
        ))
        print(f"[ok] filled {len(todo)} holes in {src.name}: +{n_new_f:,} faces,"
              f" +{n_new_v:,} vertices -> {path}")
        self.mesh_view.show_file(path)
        return (
            f"[ok] filled {len(todo)} holes: +{n_new_f:,} faces (label 0) -> {path.name},"
            f" labels saved{carried}; {src.name} untouched"
        )

    def _refresh_import_sources(self) -> None:
        c = self._controls
        if not c or self.mesh_path is None:
            return
        found = [str(p) for p in find_material_tables(self.mesh_path)]
        c["import_source"].options = found or [NO_IMPORT_SOURCE]
        c["import_source"].value = (found or [NO_IMPORT_SOURCE])[0]

    # --- gui -------------------------------------------------------------------

    def _refresh_readouts(self, status: str | None = None) -> None:
        c = self._controls
        if not c:
            return
        if status is not None:
            c["status"].value = status
        if self.labels is None:
            return
        c["mesh"].value = f"{self.mesh_path.name}: {self.labels.n_faces:,} faces"
        last = self.labels.last_op
        c["last"].value = (
            f"index {last[0]} ({self.labels.name_of(last[0])}): {last[1]:,} faces"
            if last else "(empty)"
        )
        c["undo"].disabled = not self.labels.can_undo
        counts = self.labels.counts()
        total = max(self.labels.n_faces, 1)
        rows = [
            f"| {i} | {m['name']} | {self.labels.friction_text(i) or '-'} | {counts[i]:,}"
            f" | {100.0 * counts[i] / total:.1f}% |"
            for i, m in self.labels.material_table().items()
        ]
        dirty = " (unsaved)" if self.labels.dirty else ""
        c["counts"].content = (
            f"**Faces per index**{dirty}\n\n| index | name | friction | faces | share |\n"
            "|---|---|---|---|---|\n" + "\n".join(rows)
        )

    def _show_index_fields(self, index: int) -> None:
        """Point the per-index fields (Name, Friction) at `index`.

        Name shows only a typed name -- blank means the default, and showing the default
        as a value would make it look typed. Friction shows the combined value, or blank
        when unset.
        """
        c = self._controls
        if not c:
            return
        labels = self.labels
        self._syncing_fields = True
        try:
            c["name"].value = labels.explicit_name(index) if labels is not None else ""
            c["friction"].value = labels.friction_text(index) if labels is not None else ""
        finally:
            self._syncing_fields = False

    def _set_paint_mode(self, on: bool) -> None:
        """Register the rect-select callback only while painting.

        A rect-select with no modifier filter takes over every left drag on the canvas
        (viser locks the camera for the gesture), so leaving it registered would make
        the scene impossible to orbit.
        """
        if on and self._paint_cb is None:
            @self.server.scene.on_rect_select()
            def _paint(event) -> None:
                try:
                    note = self.paint_rect(
                        event.client.camera, event.screen_min, event.screen_max
                    )
                except Exception as exc:
                    note = f"[x] paint failed: {exc}"
                print(note)
                self._refresh_readouts(status=note)

            self._paint_cb = _paint
        elif not on and self._paint_cb is not None:
            self.server.scene.remove_rect_select_callback(self._paint_cb)
            self._paint_cb = None

    def populate_gui(self, server, bounds=None) -> dict:
        """Build the panel. `bounds` (2x3) sizes the hole-fill box's sliders -- the
        splat's bounds, since no mesh is loaded yet; "Fit box to mesh" narrows it."""
        from .filters import BoxWidget

        if bounds is None:
            bounds = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
        self._fill_box = BoxWidget(
            server, f"{self.name_prefix}fill", (255, 140, 0), bounds, visible=False,
        )
        fill_handles = {}
        with server.gui.add_folder("Terrain painting"):
            mesh_text = server.gui.add_text(
                "Mesh", initial_value="load one in the Mesh panel", disabled=True,
                hint="Paints whatever the Mesh panel has loaded. Labels index its faces"
                     " in file order.",
            )
            index_number = server.gui.add_number(
                "Index", initial_value=1, min=0, max=MAX_INDEX, step=1,
                hint=f"Terrain index a drag assigns. 0 = unassigned (erases);"
                     f" 1-{MAX_INDEX} are terrain types.",
            )
            colour_rgb = server.gui.add_rgb(
                "Index colour", initial_value=PALETTE[1], disabled=True,
            )

            name_text = server.gui.add_text(
                "Name", initial_value="",
                hint="Text label for the selected index, saved with the labels. Blank ="
                     " the default (terrain_<index>; 0 is 'unassigned').",
            )

            friction_text = server.gui.add_text(
                "Friction (mu)", initial_value="",
                hint="Combined friction for the selected index: one value written to"
                     " both static_friction and dynamic_friction. Blank = unset. Shows"
                     " 'static / dynamic' if a hand-edited JSON has them differ; typing"
                     " one number sets both.",
            )

            @index_number.on_update
            def _(_) -> None:
                index = int(index_number.value)
                colour_rgb.value = (
                    self.labels.color_of(index) if self.labels is not None
                    else PALETTE[index]
                )
                self._show_index_fields(int(index_number.value))

            @friction_text.on_update
            def _(_) -> None:
                if self._syncing_fields or self.labels is None:
                    return
                index = int(index_number.value)
                # an echo of what the field already shows is not an edit; this also
                # keeps a 'static / dynamic' display from being parsed back as input
                if friction_text.value.strip() == self.labels.friction_text(index):
                    return
                try:
                    mu = parse_friction(friction_text.value)
                except ValueError as exc:
                    self._refresh_readouts(status=f"[x] friction: {exc}")
                    return
                with self.lock:
                    self.labels.set_friction(index, mu)
                note = (
                    f"[ok] index {index}: friction {mu:g} (static and dynamic)"
                    if mu is not None else f"[ok] index {index}: friction unset"
                )
                self._refresh_readouts(status=note)

            @name_text.on_update
            def _(_) -> None:
                # assigning the field when the index changes fires this too; that is a
                # display sync, not an edit
                if self._syncing_fields or self.labels is None:
                    return
                with self.lock:
                    self.labels.set_name(int(index_number.value), name_text.value)
                self._refresh_readouts()

            paint_checkbox = server.gui.add_checkbox(
                "Drag to paint", initial_value=False, disabled=True,
                hint="While on, a left drag on the canvas draws a box and paints every"
                     " face under it; the camera cannot be orbited. Turn off to move.",
            )

            @paint_checkbox.on_update
            def _(_) -> None:
                self._set_paint_mode(paint_checkbox.value)

            visible_checkbox = server.gui.add_checkbox(
                "Visible faces only", initial_value=False,
                hint="Off: every face the box covers, including ones hidden behind"
                     " hills. On: only faces whose centre is visible from the camera.",
            )
            undo_button = server.gui.add_button(
                "Undo", disabled=True, hint="Revert the last paint (one step)."
            )
            last_text = server.gui.add_text(
                "Last operation", initial_value="(empty)", disabled=True
            )

            show_checkbox = server.gui.add_checkbox(
                "Show labels", initial_value=True,
                hint="Draw the mesh coloured by index. Independent of the Mesh panel's"
                     " Show mesh: with both on the two surfaces z-fight, so turn the"
                     " plain mesh off, or switch it to wireframe as an overlay.",
            )

            @show_checkbox.on_update
            def _(_) -> None:
                for handle in self.nodes.values():
                    handle.visible = show_checkbox.value

            opacity_slider = server.gui.add_slider(
                "Label opacity", min=0.0, max=1.0, step=0.01, initial_value=1.0
            )

            @opacity_slider.on_update
            def _(_) -> None:
                for handle in self.nodes.values():
                    handle.opacity = opacity_slider.value

            save_button = server.gui.add_button(
                "Save labels",
                hint=f"Write <mesh stem>{LABEL_SUFFIX} (int16, one per face) and"
                     f" <mesh stem>{MATERIALS_SUFFIX} (index -> material record) beside"
                     f" the mesh. Physics fields in the JSON are kept as they are."
                     f" Both reload automatically with the mesh.",
            )
            import_dropdown = server.gui.add_dropdown(
                "Import from", options=[NO_IMPORT_SOURCE],
                hint="Label tables of the other scenes beside this one:"
                     f" <stem>{MATERIALS_SUFFIX} or a terrain appearance map"
                     f" <stem>{APPEARANCE_SUFFIX}.json.",
            )
            import_path_text = server.gui.add_text(
                "Import path", initial_value="",
                hint="Any other table file. Overrides the dropdown when not blank.",
            )
            import_button = server.gui.add_button(
                "Import labels + mu", disabled=True,
                hint="Copy each index's name and friction (and restitution, if the file"
                     " has one) from the chosen file. Painted faces, colours and indices"
                     " the file does not mention are untouched. Not undoable; nothing is"
                     " written until Save labels.",
            )
            with server.gui.add_folder("Hole filling", expand_by_default=False):
                fill_handles.update(self._fill_box.add_controls(
                    server, "terrain_fill", show_box=False))
                fit_mesh_button = server.gui.add_button(
                    "Fit box to mesh", disabled=True,
                    hint="Snap the box onto the loaded mesh's bounds.",
                )
                perimeter_number = server.gui.add_number(
                    "Max perimeter", initial_value=DEFAULT_MAX_HOLE_PERIMETER,
                    min=0.0, max=1e6, step=0.1,
                    hint="Skip holes whose rim is longer than this (checkpoint units)."
                         " Also what keeps the mesh's own outer rim from being filled"
                         " when the box covers the whole mesh.",
                )
                find_button = server.gui.add_button(
                    "Find holes", disabled=True,
                    hint="Draw the holes touching the box: white = will be filled,"
                         " red = crosses the box edge (skipped), orange = over the"
                         " perimeter limit (skipped).",
                )
                fill_button = server.gui.add_button(
                    "Fill holes in box", disabled=True,
                    hint="Patch every hole lying entirely inside the box into a new"
                         " <stem>_filled.obj beside the mesh, with label 0 on the new"
                         " faces and every existing label kept; saves its labels and"
                         " loads it. The current mesh and its files are not touched.",
                )

            status_text = server.gui.add_text(
                "Status", initial_value="no mesh", disabled=True
            )
            counts_md = server.gui.add_markdown("")

            @fit_mesh_button.on_click
            def _(_) -> None:
                if self.vertices is not None:
                    self._fill_box.fit(
                        np.stack([self.vertices.min(axis=0), self.vertices.max(axis=0)]))

            @find_button.on_click
            def _(_) -> None:
                try:
                    note = self.find_holes(float(perimeter_number.value))
                except Exception as exc:
                    note = f"[x] find holes failed: {exc}"
                print(note)
                self._refresh_readouts(status=note)

            @fill_button.on_click
            def _(_) -> None:
                fill_button.disabled = find_button.disabled = True
                self._refresh_readouts(status="filling...")
                try:
                    note = self.fill_holes(float(perimeter_number.value))
                except Exception as exc:
                    note = f"[x] fill failed: {exc}"
                finally:
                    fill_button.disabled = find_button.disabled = self.labels is None
                print(note)
                self._refresh_readouts(status=note)

            @import_button.on_click
            def _(_) -> None:
                source = import_path_text.value.strip() or import_dropdown.value
                if source == NO_IMPORT_SOURCE:
                    note = "[x] import: nothing found beside this scene; type a path"
                else:
                    try:
                        note = self.import_table(source)
                    except Exception as exc:
                        note = f"[x] import failed: {exc}"
                print(note)
                self._show_index_fields(int(index_number.value))
                self._refresh_readouts(status=note)

            @undo_button.on_click
            def _(_) -> None:
                note = self.undo()
                print(note)
                self._refresh_readouts(status=note)

            @save_button.on_click
            def _(_) -> None:
                try:
                    note = self.save()
                except Exception as exc:
                    note = f"[x] save failed: {exc}"
                self._refresh_readouts(status=note)

        self._controls = {
            "mesh": mesh_text, "index": index_number, "colour": colour_rgb,
            "name": name_text, "friction": friction_text,
            "paint": paint_checkbox, "visible_only": visible_checkbox,
            "undo": undo_button, "last": last_text, "show": show_checkbox,
            "opacity": opacity_slider, "status": status_text, "counts": counts_md,
            "import_source": import_dropdown, "import_path": import_path_text,
            "import": import_button,
            "fit_mesh": fit_mesh_button, "find_holes": find_button,
            "fill_holes": fill_button,
        }
        # the BoxWidget itself goes in the handles: the viewer's gizmo poller finds
        # boxes by scanning them
        return {f"terrain_{k}": v for k, v in self._controls.items()} | fill_handles | {
            "terrain_painter": self, "terrain_fill_box": self._fill_box,
        }
