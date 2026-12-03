"""Live per-gaussian filters for the gsplat viewer.

Every frame the viewer rasterizes whatever survives a boolean keep-mask rebuilt from
the GUI state. Masking gathers the surviving gaussians rather than zeroing the
opacity of the rejected ones: a zeroed gaussian is still projected and depth-sorted
by gsplat, so it would cost the same to draw and would still show up in the rendered
count.

Gathering copies N x (11 + 3*S) floats, which is not something to redo every frame at
a few million gaussians. The filter parameters only change on GUI events, never on
camera motion, so the gathered tensors are cached against a key built from those
parameters -- orbiting the scene reuses them untouched. The opacity override is
deliberately kept out of that key: it rewrites a single [M] tensor, so dragging its
slider never triggers a re-gather.

The override is a viewer-only effect and is never written to disk. Export applies the
keep-mask alone, so what lands in the checkpoint is exactly what is on screen, with
its trained opacities intact.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

# Trained opacities are a sigmoid, so they only ever span [0, 1]; that is the range the
# keep-range filter tests against. The override is not a trained value and is allowed to
# push past 1.0 to make sparse or faint regions readable -- gsplat saturates the core of
# an over-driven gaussian rather than misbehaving.
OPACITY_MIN = 0.0
OPACITY_MAX = 1.0
OPACITY_OVERRIDE_MAX = 3.0


class FilterTabState:
    """Filter fields mixed into the viewer's render tab state.

    Plain class attributes with immutable defaults, matching how
    `GsplatRenderTabState` extends nerfview's `RenderTabState` dataclass: the viewer
    only ever assigns instance attributes over them.
    """

    # controllable parameters
    filters_enabled: bool = True
    splat_visible: bool = True
    opacity_override_on: bool = False
    opacity_override: float = 1.0
    opacity_min: float = 0.0
    opacity_max: float = 1.0
    bbox_on: bool = False
    bbox_invert: bool = False
    bbox_center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_size: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # the mesh-extraction region. Independent of the display filters above: it never
    # changes what is rendered, it only bounds what `mesh` is handed.
    mesh_bbox_center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh_bbox_size: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # non-controllable readouts, refreshed every render
    n_total: int = 0
    n_kept: int = 0
    n_cut_opacity: int = 0
    n_cut_bbox: int = 0


def robust_bounds(means, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Percentile AABB of the gaussian centers, as a 2x3 (min row, max row).

    A handful of floaters can put the true AABB hundreds of metres out, which would
    leave the box sliders with no useful travel over the part of the scene anyone
    cares about. Percentiles keep the sliders scaled to the real content; the box can
    still be pushed well past them (see `populate_filter_gui`).
    """
    pts = means.detach().cpu().numpy()
    if pts.shape[0] > 1_000_000:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(pts.shape[0], 1_000_000, replace=False)]
    return np.stack([
        np.percentile(pts, lo_pct, axis=0),
        np.percentile(pts, hi_pct, axis=0),
    ]).astype(np.float64)


class GaussianFilters:
    """Owns the source tensors, the mask cache, and the readout counts."""

    def __init__(
        self,
        means,
        quats,
        scales,
        opacities,
        colors,
        ckpt_paths: Sequence[str | Path] | None = None,
        counts: Sequence[int] | None = None,
    ):
        self.source = (means, quats, scales, opacities, colors)
        self.n_total = int(means.shape[0])
        self.ckpt_paths = [Path(p) for p in (ckpt_paths or [])]
        self.counts = [int(c) for c in (counts or [])]
        self.bounds = robust_bounds(means)

        self._means_np = None   # host copy, built on first mesh-region query
        self._mesh_key: object = ()
        self._mesh_keep = None
        self._key: object = ()  # sentinel: never equal to a real key, forces a build
        self._cached = None
        self._keep = None
        self.n_kept = self.n_total
        self.n_cut_opacity = 0
        self.n_cut_bbox = 0

    # -- masking ---------------------------------------------------------------

    @staticmethod
    def _structural_key(state):
        """Everything that changes which gaussians survive. None == no filtering."""
        if not state.filters_enabled:
            return None
        return (
            round(float(state.opacity_min), 6),
            round(float(state.opacity_max), 6),
            bool(state.bbox_on),
            bool(state.bbox_invert),
            tuple(round(float(v), 6) for v in state.bbox_center),
            tuple(round(float(v), 6) for v in state.bbox_size),
        )

    def _rebuild(self, key, state) -> None:
        import torch

        means, _, _, opacities, _ = self.source
        keep = None
        self.n_cut_opacity = 0
        self.n_cut_bbox = 0

        if key is not None:
            lo, hi = float(state.opacity_min), float(state.opacity_max)
            if lo > 0.0 or hi < 1.0:
                passes = (opacities >= lo) & (opacities <= hi)
                self.n_cut_opacity = self.n_total - int(passes.sum())
                keep = passes
            if state.bbox_on:
                center = torch.as_tensor(
                    state.bbox_center, dtype=means.dtype, device=means.device
                )
                half = torch.as_tensor(
                    state.bbox_size, dtype=means.dtype, device=means.device
                ) / 2.0
                inside = ((means >= center - half) & (means <= center + half)).all(-1)
                passes = ~inside if state.bbox_invert else inside
                self.n_cut_bbox = self.n_total - int(passes.sum())
                keep = passes if keep is None else (keep & passes)

        self._key = key
        if keep is None:
            self._keep = None
            self._cached = None
            self.n_kept = self.n_total
        else:
            idx = keep.nonzero(as_tuple=True)[0]
            self._keep = keep
            self._cached = tuple(t[idx] for t in self.source)
            self.n_kept = int(idx.numel())

    def apply(self, state):
        """Return (means, quats, scales, opacities, colors) for this frame."""
        import torch

        key = self._structural_key(state)
        if key != self._key:
            self._rebuild(key, state)

        means, quats, scales, opacities, colors = (
            self.source if self._cached is None else self._cached
        )
        if state.filters_enabled and state.opacity_override_on:
            opacities = torch.full_like(opacities, float(state.opacity_override))

        state.n_total = self.n_total
        state.n_kept = self.n_kept
        state.n_cut_opacity = self.n_cut_opacity
        state.n_cut_bbox = self.n_cut_bbox
        return means, quats, scales, opacities, colors

    def keep_mask_numpy(self) -> np.ndarray:
        if self._keep is None:
            return np.ones(self.n_total, dtype=bool)
        return self._keep.detach().cpu().numpy()

    # -- export ----------------------------------------------------------------

    def default_export_path(self) -> Path:
        """`<result_dir>_filtered/ckpts/<ckpt name>`, an ordinary result dir layout."""
        if not self.ckpt_paths:
            return Path("filtered.pt")
        ckpt = self.ckpt_paths[0]
        result_dir = ckpt.parents[1]
        return result_dir.with_name(result_dir.name + "_filtered") / "ckpts" / ckpt.name

    def export(self, out_path: str | Path, state) -> list[Path]:
        """Write the gaussians currently visible back out as checkpoint(s).

        The keep-mask is re-derived from `state` first so that what is written matches
        what is on screen. The source checkpoints are re-read from disk rather than
        reconstructed from the viewer's tensors, so every per-gaussian entry the
        trainer saved -- `language_features` on feature-head runs included -- is
        carried through and stays aligned.
        """
        import torch

        from ..utils.crop import filter_splats

        if not self.ckpt_paths:
            raise RuntimeError("no source checkpoint to export from")
        self.apply(state)
        keep = self.keep_mask_numpy()
        if not keep.any():
            raise RuntimeError("the current filters keep no gaussians")

        bbox = None
        if state.filters_enabled and state.bbox_on and not state.bbox_invert:
            center = np.asarray(state.bbox_center, dtype=np.float64)
            half = np.asarray(state.bbox_size, dtype=np.float64) / 2.0
            bbox = np.stack([center - half, center + half])

        opacity_range = None
        if state.filters_enabled and (state.opacity_min > 0.0 or state.opacity_max < 1.0):
            opacity_range = (state.opacity_min, state.opacity_max)
        return self.write_filtered(out_path, keep, bbox=bbox, opacity_range=opacity_range)

    def write_filtered(self, out_path, keep, bbox=None, opacity_range=None) -> list[Path]:
        """Write `keep` back onto the source checkpoint(s) at `out_path`."""
        import torch

        from ..utils.crop import copy_ckpt_sidecars, filter_splats

        out_path = Path(out_path)
        multi = len(self.ckpt_paths) > 1
        written: list[Path] = []
        offset = 0
        for i, (path, n) in enumerate(zip(self.ckpt_paths, self.counts)):
            sub = torch.from_numpy(keep[offset:offset + n])
            offset += n
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            out = {k: v for k, v in ckpt.items() if k != "splats"}
            out["splats"] = filter_splats(ckpt["splats"], sub)
            if bbox is not None:
                # same field `crop` writes, so downstream stages stay self-describing
                out["crop_bbox"] = torch.as_tensor(bbox, dtype=torch.float64)
            if opacity_range is not None:
                out["opacity_filter"] = torch.as_tensor(
                    opacity_range, dtype=torch.float64
                )
            dst = out_path
            if multi:
                dst = out_path.with_name(f"{out_path.stem}_{i}{out_path.suffix}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            torch.save(out, str(dst))
            written.append(dst)
        # `language_features` ride along inside the checkpoint, but the decoder that
        # makes them usable is a sidecar; without it the result dir is not segment-able
        copy_ckpt_sidecars(self.ckpt_paths[0].parent, out_path.parent)
        return written

    # -- mesh-extraction region ------------------------------------------------

    @staticmethod
    def mesh_bbox(state) -> np.ndarray:
        """The mesh region as a 2x3 (min row, max row), in checkpoint units."""
        center = np.asarray(state.mesh_bbox_center, dtype=np.float64)
        half = np.asarray(state.mesh_bbox_size, dtype=np.float64) / 2.0
        return np.stack([center - half, center + half])

    @staticmethod
    def effective_mesh_bbox(state) -> np.ndarray:
        """The region actually cropped to, for the checkpoint's `crop_bbox` record.

        A non-inverted display box narrows the region further, so recording the mesh
        box alone would overstate what was kept. An inverted display box removes an
        interior volume instead of bounding one and cannot be expressed as an AABB, so
        it is left out of the record -- the mask still applies either way.
        """
        bbox = GaussianFilters.mesh_bbox(state)
        if state.filters_enabled and state.bbox_on and not state.bbox_invert:
            center = np.asarray(state.bbox_center, dtype=np.float64)
            half = np.asarray(state.bbox_size, dtype=np.float64) / 2.0
            bbox = np.stack([
                np.maximum(bbox[0], center - half),
                np.minimum(bbox[1], center + half),
            ])
        return bbox

    def content_center(self) -> np.ndarray:
        """Median gaussian center -- where the scene actually is.

        Captures are lopsided: on physics1 the percentile AABB centers on
        [2.3, 6.3, 1.7] while the median gaussian sits at [0.3, 0.0, 0.3], because the
        distribution has a long tail toward one corner. Shrinking a box about the AABB
        center therefore walks it straight out of the content, which is the opposite of
        what you want when you are trimming down to something meshable.
        """
        if self._means_np is None:
            self._means_np = self.source[0].detach().cpu().numpy()
        return np.median(self._means_np, axis=0)

    def mesh_keep_mask(self, state) -> np.ndarray:
        """Which gaussians `mesh` should be handed.

        The mesh region box intersected with **every** active display filter. There is
        deliberately no opt-out: extraction fuses what it is shown, so handing it
        gaussians you have filtered off screen would produce a surface that does not
        match what you tuned against -- the opacity floor in particular is what keeps
        floaters out of the fused geometry.

        The opacity override is not a filter and never participates: it changes how
        gaussians are drawn, not which ones exist.
        """
        self.apply(state)
        # Cached like the display mask, and against the same kind of key: the region
        # readout is refreshed every frame, and the display filters can move under it,
        # so neither recomputing 2M rows per frame nor caching on the box alone works.
        key = (
            self._structural_key(state),
            tuple(round(float(v), 6) for v in state.mesh_bbox_center),
            tuple(round(float(v), 6) for v in state.mesh_bbox_size),
        )
        if key == self._mesh_key and self._mesh_keep is not None:
            return self._mesh_keep

        keep = self.keep_mask_numpy().copy()
        # dragging the region sliders re-tests this on every update, so the host
        # copy of the centers is built once and kept
        if self._means_np is None:
            self._means_np = self.source[0].detach().cpu().numpy()
        means = self._means_np
        lo, hi = self.mesh_bbox(state)
        keep &= ((means >= lo) & (means <= hi)).all(axis=1)
        self._mesh_key, self._mesh_keep = key, keep
        return keep


# -- GUI ---------------------------------------------------------------------


class BoxWidget:
    """An axis-aligned box driven either from sliders or by dragging it in the scene.

    Three gizmos: one at the center that translates the whole box, and one at each of
    the min/max corners that resizes it. Corner handles rather than a single size
    gizmo because they can move one face at a time -- raising just the floor of a
    terrain region is the common edit, and a symmetric size control cannot express it.

    Slider edits, gizmo drags and programmatic `set` all funnel through `_apply`,
    which is reentrancy-guarded: assigning to a viser handle fires that handle's own
    callback, so without the guard a slider edit would bounce off the gizmos and back.

    Scene node names are flat, not nested under a shared parent: viser treats
    `/a/b` as a kinematic tree, which would make the gizmo positions relative to the
    box instead of world-space.
    """

    def __init__(self, server, name, color, bounds, on_change=None, visible=True,
                 enabled=True):
        lo, hi = np.asarray(bounds, dtype=np.float64)
        self.server = server
        self.name = name
        self.on_change = on_change
        self.bounds = np.stack([lo, hi])
        self.extent = np.maximum(hi - lo, 1e-6)
        self.step = float(self.extent.max()) / 1000.0
        self._center = (lo + hi) / 2.0
        self._size = self.extent.copy()
        self._syncing = False
        self._center_vec3 = None
        self._size_vec3 = None
        self._enabled = bool(enabled)
        self._handles_checkbox = None
        self._show_checkbox = None

        self.box = server.scene.add_box(
            f"{name}_box", color=color, dimensions=tuple(self._size),
            position=tuple(self._center), wireframe=True, visible=visible,
        )
        gizmo_scale = float(self.extent.max()) * 0.12
        self.gizmos = {}
        for key in ("center", "min", "max"):
            handle = server.scene.add_transform_controls(
                f"{name}_handle_{key}",
                scale=gizmo_scale,
                disable_rotations=True,   # an AABB has no orientation to edit
                depth_test=False,         # stay grabbable inside a dense splat
                visible=False,
                position=tuple(self._corner(key)),
            )
            self.gizmos[key] = handle
        # Deliberately NOT handle.on_update: viser only registers a client in
        # `_connected_clients` once its first camera message lands, and builds the
        # event for a gizmo drag by looking the client up there. A drag that arrives
        # first -- a tab reconnecting across a viewer restart, say -- raises KeyError
        # inside viser before it ever reaches the callback, so the box would silently
        # stop following the handle. The incoming-message handler does write
        # `handle._impl.position` and bump `update_timestamp` before that point, so
        # polling those is the one path that cannot be broken by the race.
        self._gizmo_stamps = {k: h.update_timestamp for k, h in self.gizmos.items()}

    # -- enablement ------------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        """Gate the drag handles on the box actually doing something.

        Gizmos for a box that is switched off are just clutter in the middle of the
        splat, and grabbing one would silently do nothing visible.
        """
        self._enabled = bool(enabled)
        # enabling a box you cannot see is a dead end -- you would have nothing to aim
        # the handles at -- so turning it on brings the wireframe up with it
        if self._enabled:
            self.set_shown(True)
        self._refresh_handles()

    def set_shown(self, shown: bool) -> None:
        self.box.visible = bool(shown)
        if self._show_checkbox is not None:
            self._show_checkbox.value = bool(shown)
        self._refresh_handles()

    def _refresh_handles(self) -> None:
        # handles need the box to be both in play and on screen -- there is nothing to
        # aim at when the wireframe is hidden
        available = self._enabled and self.box.visible
        wanted = self._handles_checkbox is not None and self._handles_checkbox.value
        for handle in self.gizmos.values():
            handle.visible = bool(wanted and available)
        if self._handles_checkbox is not None:
            self._handles_checkbox.disabled = not available

    # -- geometry --------------------------------------------------------------

    @property
    def center(self):
        return tuple(self._center)

    @property
    def size(self):
        return tuple(self._size)

    @property
    def aabb(self) -> np.ndarray:
        half = self._size / 2.0
        return np.stack([self._center - half, self._center + half])

    def _corner(self, key) -> np.ndarray:
        half = self._size / 2.0
        if key == "center":
            return self._center
        return self._center - half if key == "min" else self._center + half

    def set(self, center, size) -> None:
        self._apply(center, size)

    def fit(self, bounds) -> None:
        lo, hi = np.asarray(bounds, dtype=np.float64)
        self._apply((lo + hi) / 2.0, np.maximum(hi - lo, self.step))

    # -- synchronisation -------------------------------------------------------

    def _apply(self, center, size, from_gizmo=None, from_slider=False) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._center = np.asarray(center, dtype=np.float64)
            self._size = np.maximum(np.asarray(size, dtype=np.float64), 0.0)
            self.box.position = self._center.astype(np.float32)
            self.box.dimensions = self._size.astype(np.float32)
            if not from_slider and self._center_vec3 is not None:
                self._center_vec3.value = tuple(self._center)
                self._size_vec3.value = tuple(self._size)
            for key, handle in self.gizmos.items():
                # leave the grabbed handle alone; snapping it back fights the cursor
                if key != from_gizmo:
                    handle.position = self._corner(key).astype(np.float32)
        finally:
            self._syncing = False
        if self.on_change is not None:
            self.on_change(self.center, self.size)

    def _apply_from_gizmo(self, key) -> None:
        pos = np.asarray(self.gizmos[key].position, dtype=np.float64)
        lo, hi = self.aabb
        if key == "center":
            center, size = pos, self._size
        elif key == "min":
            lo = np.minimum(pos, hi - self.step)
            center, size = (lo + hi) / 2.0, hi - lo
        else:
            hi = np.maximum(pos, lo + self.step)
            center, size = (lo + hi) / 2.0, hi - lo
        self._apply(center, size, from_gizmo=key)

    def poll_gizmos(self) -> bool:
        """Apply any drag that has landed on a handle. Returns True if the box moved.

        Server-side writes to `handle.position` do not bump `update_timestamp` -- only
        the incoming-message handler does -- so syncing the other handles in `_apply`
        cannot feed back into this.
        """
        moved = False
        for key, handle in self.gizmos.items():
            stamp = handle.update_timestamp
            if stamp == self._gizmo_stamps[key]:
                continue
            self._gizmo_stamps[key] = stamp
            if handle.visible and not self._syncing:
                self._apply_from_gizmo(key)
                moved = True
        return moved

    # -- GUI -------------------------------------------------------------------

    def add_controls(self, server, prefix: str, show_box: bool = True) -> dict:
        """Create this box's controls. Must be called inside a GUI folder context."""
        lo, hi = self.bounds
        show_checkbox = server.gui.add_checkbox(
            "Show box", initial_value=show_box,
            hint="Draw the box as a wireframe in the scene.",
        )

        self._show_checkbox = show_checkbox

        @show_checkbox.on_update
        def _(_) -> None:
            self.box.visible = show_checkbox.value
            self._refresh_handles()

        handles_checkbox = server.gui.add_checkbox(
            "Drag handles", initial_value=False, disabled=not self._enabled,
            hint="Show gizmos in the scene: one at the center to move the box, one at"
                 " each corner to resize it. Drag them instead of typing numbers."
                 " Only available while the box is enabled.",
        )
        self._handles_checkbox = handles_checkbox
        self._refresh_handles()

        @handles_checkbox.on_update
        def _(_) -> None:
            self._refresh_handles()

        self._center_vec3 = server.gui.add_vector3(
            "Center", initial_value=self.center,
            min=tuple(lo - 0.5 * self.extent), max=tuple(hi + 0.5 * self.extent),
            step=self.step, hint="Box center, in checkpoint units.",
        )

        @self._center_vec3.on_update
        def _(_) -> None:
            self._apply(self._center_vec3.value, self._size, from_slider=True)

        self._size_vec3 = server.gui.add_vector3(
            "Size", initial_value=self.size,
            min=(0.0, 0.0, 0.0), max=tuple(2.0 * self.extent), step=self.step,
            hint="Full box extent per axis, in checkpoint units.",
        )

        @self._size_vec3.on_update
        def _(_) -> None:
            self._apply(self._center, self._size_vec3.value, from_slider=True)

        return {
            f"{prefix}_show_checkbox": show_checkbox,
            f"{prefix}_handles_checkbox": handles_checkbox,
            f"{prefix}_center_vec3": self._center_vec3,
            f"{prefix}_size_vec3": self._size_vec3,
        }



def populate_filter_gui(server, state, filters, rerender, mesh_bounds=None):
    """Build the Filters / Export / Stats folders. Returns the handles dict."""
    handles = {}
    lo, hi = filters.bounds
    extent = np.maximum(hi - lo, 1e-6)

    def on_box_change(center, size) -> None:
        state.bbox_center = center
        state.bbox_size = size
        rerender(None)

    box = BoxWidget(
        server, "/filter_box", (255, 140, 0), filters.bounds,
        on_change=on_box_change, visible=False, enabled=state.bbox_on,
    )
    state.bbox_center = box.center
    state.bbox_size = box.size

    with server.gui.add_folder("Filters"):
        splat_visible_checkbox = server.gui.add_checkbox(
            "Show splat", initial_value=state.splat_visible,
            hint="Hide the gaussians entirely. Independent of mesh visibility -- turn"
                 " this off to inspect a collision mesh on its own.",
        )

        @splat_visible_checkbox.on_update
        def _(_) -> None:
            state.splat_visible = splat_visible_checkbox.value
            rerender(_)

        enabled_checkbox = server.gui.add_checkbox(
            "Enable filters",
            initial_value=state.filters_enabled,
            hint="Master switch. Off renders every gaussian at its trained opacity.",
        )

        @enabled_checkbox.on_update
        def _(_) -> None:
            state.filters_enabled = enabled_checkbox.value
            rerender(_)

        with server.gui.add_folder("Opacity"):
            override_checkbox = server.gui.add_checkbox(
                "Override",
                initial_value=state.opacity_override_on,
                hint="Draw every surviving gaussian at a fixed opacity. Viewer only -"
                     " never written by Export.",
            )

            @override_checkbox.on_update
            def _(_) -> None:
                state.opacity_override_on = override_checkbox.value
                override_slider.disabled = not override_checkbox.value
                rerender(_)

            override_slider = server.gui.add_slider(
                "Value",
                min=OPACITY_MIN,
                max=OPACITY_OVERRIDE_MAX,
                step=0.01,
                initial_value=state.opacity_override,
                disabled=not state.opacity_override_on,
                hint=f"Opacity every gaussian is drawn with while Override is on."
                     f" Capped at {OPACITY_OVERRIDE_MAX:g}; above 1.0 over-drives them.",
            )

            @override_slider.on_update
            def _(_) -> None:
                state.opacity_override = override_slider.value
                rerender(_)

            opacity_range_slider = server.gui.add_multi_slider(
                "Keep min/max",
                min=OPACITY_MIN,
                max=OPACITY_MAX,
                step=0.001,
                initial_value=(state.opacity_min, state.opacity_max),
                hint="Discard gaussians whose trained opacity falls outside this range."
                     " Tested against the trained value, not the override.",
            )

            @opacity_range_slider.on_update
            def _(_) -> None:
                state.opacity_min, state.opacity_max = opacity_range_slider.value
                rerender(_)

        with server.gui.add_folder("Bounding box"):
            bbox_checkbox = server.gui.add_checkbox(
                "Enable",
                initial_value=state.bbox_on,
                hint="Trim gaussians against the box below.",
            )

            @bbox_checkbox.on_update
            def _(_) -> None:
                state.bbox_on = bbox_checkbox.value
                box.set_enabled(bbox_checkbox.value)
                rerender(_)

            invert_checkbox = server.gui.add_checkbox(
                "Invert",
                initial_value=state.bbox_invert,
                hint="Keep what is outside the box instead of inside it.",
            )

            @invert_checkbox.on_update
            def _(_) -> None:
                state.bbox_invert = invert_checkbox.value
                rerender(_)

            handles.update(box.add_controls(server, "filter_box", show_box=False))

            fit_scene_button = server.gui.add_button(
                "Fit to scene",
                hint="Reset the box to the splat's bounds (0.5-99.5 percentile).",
            )
            fit_scene_button.on_click(lambda _: box.fit(filters.bounds))

            center_content_button = server.gui.add_button(
                "Center on content",
                hint="Move the box onto the median gaussian, keeping its size.",
            )
            center_content_button.on_click(
                lambda _: box.set(filters.content_center(), box.size)
            )

            if mesh_bounds is not None:
                fit_mesh_button = server.gui.add_button(
                    "Fit to mesh", hint="Reset the box to the collision mesh's bounds."
                )
                fit_mesh_button.on_click(lambda _: box.fit(mesh_bounds))
                handles["fit_mesh_button"] = fit_mesh_button

    with server.gui.add_folder("Export"):
        export_path_text = server.gui.add_text(
            "Path",
            initial_value=str(filters.default_export_path()),
            hint="Destination .pt. Everything visible is written; the opacity override"
                 " is not.",
        )
        export_button = server.gui.add_button(
            "Export visible",
            disabled=not filters.ckpt_paths,
            hint="Write the surviving gaussians out as a checkpoint that mesh/export"
                 " consume unchanged.",
        )
        export_status_text = server.gui.add_text(
            "Status", initial_value="idle", disabled=True
        )

        @export_button.on_click
        def _(_) -> None:
            export_button.disabled = True
            export_status_text.value = f"writing {state.n_kept:,}..."
            try:
                written = filters.export(export_path_text.value, state)
                export_status_text.value = f"wrote {state.n_kept:,} -> {written[0].name}"
                print(f"[ok] exported {state.n_kept:,} gaussians:")
                for path in written:
                    print(f"     {path}")
            except Exception as exc:  # surfaced in the panel, not just the console
                export_status_text.value = f"[x] {exc}"
                print(f"[x] export failed: {exc}")
            finally:
                export_button.disabled = False

    with server.gui.add_folder("Stats"):
        stat_total = server.gui.add_number(
            "Total", initial_value=filters.n_total, disabled=True,
            hint="Gaussians loaded from the checkpoint(s).",
        )
        stat_kept = server.gui.add_number(
            "Visible", initial_value=filters.n_total, disabled=True,
            hint="Gaussians passing every filter -- what Export writes.",
        )
        stat_in_view = server.gui.add_number(
            "In view", initial_value=0, disabled=True,
            hint="Visible gaussians that actually projected into this frame.",
        )
        stat_cut_opacity = server.gui.add_number(
            "Cut by opacity", initial_value=0, disabled=True,
            hint="Gaussians outside the opacity keep range.",
        )
        stat_cut_bbox = server.gui.add_number(
            "Cut by box", initial_value=0, disabled=True,
            hint="Gaussians the bounding box rejects.",
        )
        stat_box_min = server.gui.add_vector3(
            "Box min", initial_value=tuple(lo), disabled=True
        )
        stat_box_max = server.gui.add_vector3(
            "Box max", initial_value=tuple(hi), disabled=True
        )
        stat_box_volume = server.gui.add_number(
            "Box volume", initial_value=float(np.prod(extent)), disabled=True,
            hint="Cubic checkpoint units.",
        )

    handles.update({
        "filter_box_widget": box,
        "splat_visible_checkbox": splat_visible_checkbox,
        "enabled_checkbox": enabled_checkbox,
        "override_checkbox": override_checkbox,
        "override_slider": override_slider,
        "opacity_range_slider": opacity_range_slider,
        "bbox_checkbox": bbox_checkbox,
        "invert_checkbox": invert_checkbox,
        "fit_scene_button": fit_scene_button,
        "center_content_button": center_content_button,
        "export_path_text": export_path_text,
        "export_button": export_button,
        "export_status_text": export_status_text,
        "stat_total": stat_total,
        "stat_kept": stat_kept,
        "stat_in_view": stat_in_view,
        "stat_cut_opacity": stat_cut_opacity,
        "stat_cut_bbox": stat_cut_bbox,
        "stat_box_min": stat_box_min,
        "stat_box_max": stat_box_max,
        "stat_box_volume": stat_box_volume,
    })
    return handles


def update_filter_readouts(handles, state) -> None:
    """Push the per-frame counts into the disabled Stats fields."""
    center = np.asarray(state.bbox_center, dtype=np.float64)
    half = np.asarray(state.bbox_size, dtype=np.float64) / 2.0
    handles["stat_total"].value = state.n_total
    handles["stat_kept"].value = state.n_kept
    handles["stat_cut_opacity"].value = state.n_cut_opacity
    handles["stat_cut_bbox"].value = state.n_cut_bbox
    handles["stat_box_min"].value = tuple(center - half)
    handles["stat_box_max"].value = tuple(center + half)
    handles["stat_box_volume"].value = float(np.prod(2.0 * half))


def add_mesh(server, mesh_path, name: str = "/collision_mesh", visible: bool = False):
    """Load an .obj/.ply collision mesh into the scene. Returns (handle, bounds)."""
    import trimesh

    mesh = trimesh.load(str(mesh_path), force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    handle = server.scene.add_mesh_simple(
        name,
        vertices=vertices,
        faces=faces,
        color=(120, 200, 255),
        opacity=1.0,
        side="double",
        visible=visible,
    )
    bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)]).astype(np.float64)
    print(f"mesh: {len(vertices):,} vertices, {len(faces):,} faces")
    return handle, bounds


def populate_mesh_gui(
    server, mesh_handle, rerender, label: str = "Mesh", show: bool = False,
    prefix: str = "mesh",
):
    """Visibility / wireframe / opacity controls for a mesh in the scene.

    `prefix` keys the returned handles; the viewer shows more than one mesh panel
    (the `--mesh-obj` one and the disk browser) and they must not collide.
    """
    # the scene node and the checkbox have to agree at creation: setting a checkbox
    # to the value it already holds fires no callback, so a mismatch here would take
    # two toggles to clear.
    mesh_handle.visible = show
    with server.gui.add_folder(label):
        show_checkbox = server.gui.add_checkbox(
            "Show", initial_value=show, hint="Draw the collision mesh in the scene."
        )

        @show_checkbox.on_update
        def _(_) -> None:
            mesh_handle.visible = show_checkbox.value

        wireframe_checkbox = server.gui.add_checkbox(
            "Wireframe", initial_value=False
        )

        @wireframe_checkbox.on_update
        def _(_) -> None:
            mesh_handle.wireframe = wireframe_checkbox.value

        opacity_slider = server.gui.add_slider(
            "Opacity", min=0.0, max=1.0, step=0.01, initial_value=1.0
        )

        @opacity_slider.on_update
        def _(_) -> None:
            mesh_handle.opacity = opacity_slider.value

    return {
        f"{prefix}_show_checkbox": show_checkbox,
        f"{prefix}_wireframe_checkbox": wireframe_checkbox,
        f"{prefix}_opacity_slider": opacity_slider,
    }
