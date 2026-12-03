"""Run the `mesh` stage from inside the viewer, over an adjustable region.

The point of the region box is tractability: TSDF memory scales as surface area /
voxel^2, so the difference between a fine voxel that finishes and one that exhausts
the machine is how much scene you hand it (see the `crop` notes in AGENTS.md). Being
able to drag that box against the rendered splat, rather than guessing six numbers on
a command line, is the whole reason this lives in the viewer.

Interoperability is the hard constraint here, so this module does not extract anything
itself. It writes a cropped checkpoint into an ordinary result dir and then shells out
to `python -m splatlab.cli mesh <that dir>` -- the real CLI, in its own process. The
output is therefore not "equivalent to" running the mesh stage by hand, it *is* running
the mesh stage by hand: same entry point, same registry, same `save_mesh`, so the same
`<result_dir>/mesh/collision_<method>.obj` path and the same open3d-written format.
Nothing here can drift from the CLI, because nothing here duplicates it.

A subprocess rather than a thread, deliberately:
- the viewer is holding the full splat on the GPU, and extraction loads its own copy;
  a separate process keeps that spike isolated and frees it on exit rather than
  fragmenting the viewer's allocator for the rest of the session
- TSDF fusion pins the GPU for minutes; in-process it would stall every client render
- a crashed or OOM-killed extraction takes down the job, not the viewer
"""
from __future__ import annotations

import io
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .filters import BoxWidget

# repo root -- the dir holding the `splatlab` package. `python -m splatlab.cli` must be
# run from here; never from its parent, where a sibling gsplat/ checkout shadows the
# installed package (AGENTS.md).
REPO_ROOT = Path(__file__).resolve().parents[2]

METHODS = ("tsdf2dgs", "depth_tsdf", "sugar")


def mesh_output_path(result_dir: Path, method: str, decimation_target: int | None = None,
                     since: float = 0.0) -> Path | None:
    """The mesh this run of `mesh` wrote, matching the extractors' own naming.

    A TSDF run asked to decimate writes `collision_<method>_decim<N>.obj` only if the mesh
    was actually over N; under it, the plain name. Which one happened is only known after
    the fact, so the candidates are filtered to files modified at or after `since` (the
    job's start) -- that also keeps a stale mesh from an earlier run from being shown as
    this run's result.
    """
    mesh_dir = Path(result_dir) / "mesh"
    if method == "sugar":
        candidates = list(mesh_dir.glob("sugar_level*.obj"))
    else:
        candidates = [mesh_dir / f"collision_{method}.obj"]
        if decimation_target:
            candidates.insert(0, mesh_dir / f"collision_{method}_decim{int(decimation_target)}.obj")
    fresh = [c for c in candidates if c.exists() and c.stat().st_mtime >= since]
    return max(fresh, key=lambda c: c.stat().st_mtime) if fresh else None


def default_mesh_dir(ckpt_path: Path) -> Path:
    """`<result_dir>_meshcrop`, a sibling of the source result dir.

    It has to sit inside the scene dir: `extract_mesh` derives `scene_dir` from
    `result_dir.parent` and the `mesh` CLI exposes no override, so a result dir
    anywhere else would not find `sparse/0` and the cameras.
    """
    result_dir = Path(ckpt_path).parents[1]
    return result_dir.with_name(result_dir.name + "_meshcrop")


def prepare_result_dir(filters, state, out_dir: Path) -> tuple[Path, int, int]:
    """Write the region's gaussians out as an ordinary result dir.

    Returns (checkpoint path, kept, total). The checkpoint keeps its original filename
    so `find_checkpoint`'s highest-integer-step rule picks it, and `cfg.yml` is carried
    across so `detect_representation` reads the same answer it would upstream.
    """
    import shutil

    out_dir = Path(out_dir)
    keep = filters.mesh_keep_mask(state)
    n_keep = int(keep.sum())
    if n_keep == 0:
        raise RuntimeError("the mesh region contains no gaussians")

    src_ckpt = filters.ckpt_paths[0]
    opacity_range = None
    if state.filters_enabled and (state.opacity_min > 0.0 or state.opacity_max < 1.0):
        opacity_range = (state.opacity_min, state.opacity_max)
    written = filters.write_filtered(
        out_dir / "ckpts" / src_ckpt.name, keep,
        bbox=filters.effective_mesh_bbox(state), opacity_range=opacity_range,
    )
    cfg = src_ckpt.parents[1] / "cfg.yml"
    if cfg.exists():
        shutil.copy2(cfg, out_dir / "cfg.yml")

    from .. import provenance

    bbox = filters.effective_mesh_bbox(state)
    provenance.append(provenance.log_path_for(out_dir), provenance.record(
        "viewer_mesh_region", command="view", source_ckpt=str(src_ckpt),
        output_ckpt=str(written[0]),
        bbox=None if bbox is None else [float(v) for v in np.ravel(bbox)],
        opacity_range=None if opacity_range is None else [float(v) for v in opacity_range],
        # an inverted display box also removed an interior volume the bbox cannot express
        display_box_inverted=bool(state.filters_enabled and state.bbox_on and state.bbox_invert),
        kept=n_keep, total=int(filters.n_total),
    ))
    return written[0], n_keep, filters.n_total


def iter_output(stream):
    """Yield (text, final) from a subprocess stream, breaking on \r as well as \n.

    TSDF fusion reports through tqdm, which redraws one line with carriage returns and
    emits no newline until it finishes. Splitting on newlines alone would leave the
    panel silent through the longest phase of the job. `final` marks the lines that
    really ended, so progress redraws can go to the GUI without spamming the console.
    """
    buf = ""
    while True:
        ch = stream.read(1)
        if not ch:
            break
        if ch in "\r\n":
            if buf.strip():
                yield buf, ch == "\n"
            buf = ""
        else:
            buf += ch
    if buf.strip():
        yield buf, True


# Large enough to exceed any plausible cluster count, so the cull keeps everything
# above `clean_mesh`'s hard 50-triangle floor.
KEEP_ALL_CLUSTERS = 10_000_000


def mesh_command(result_dir: Path, method: str, voxel_size: float, max_depth: float,
                 sdf_trunc_voxels: float = 4.0, cluster_to_keep: int = 1000,
                 decimation_target: int | None = None):
    cmd = [
        sys.executable, "-m", "splatlab.cli", "mesh", str(result_dir),
        "--method", method,
        "--voxel-size", str(voxel_size),
        "--max-depth", str(max_depth),
        "--sdf-trunc-voxels", str(sdf_trunc_voxels),
        "--cluster-to-keep", str(cluster_to_keep),
    ]
    if decimation_target:
        cmd += ["--vertices", str(int(decimation_target))]
    return cmd


def run_mesh_job(
    filters, state, out_dir, method, voxel_size, max_depth, on_line, on_done,
    sdf_trunc_voxels: float = 4.0, cluster_to_keep: int = 1000,
    decimation_target: int | None = None,
) -> threading.Thread:
    """Crop, then shell out to the mesh CLI. Returns the worker thread.

    `on_line(text, final)` is called for every output line; `final` is False for a tqdm
    progress redraw.
    """

    def work():
        result_dir = Path(out_dir)
        # 1 s of slack for filesystems with coarse mtimes (NFS)
        started = time.time() - 1.0
        try:
            ckpt, n_keep, n_total = prepare_result_dir(filters, state, result_dir)
            on_line(f"region: {n_keep:,}/{n_total:,} gaussians -> {ckpt}", True)
            scene_dir = result_dir.parent
            if not (scene_dir / "sparse").exists():
                on_line(
                    f"[x] no sparse/ under {scene_dir} - mesh needs the cameras", True
                )
                on_done(1, None)
                return

            cmd = mesh_command(
                result_dir, method, voxel_size, max_depth,
                sdf_trunc_voxels, cluster_to_keep, decimation_target,
            )
            on_line("$ " + " ".join(cmd), True)
            # binary pipe + newline="" on purpose: text mode would translate tqdm's
            # carriage returns into newlines, and the progress redraws would be
            # indistinguishable from real output lines.
            proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=0,
            )
            stream = io.TextIOWrapper(
                proc.stdout, encoding="utf-8", errors="replace", newline=""
            )
            for line, final in iter_output(stream):
                on_line(line.rstrip(), final)
            code = proc.wait()
            on_done(code, mesh_output_path(result_dir, method, decimation_target, started))
        except Exception as exc:
            on_line(f"[x] {exc}", True)
            on_done(1, None)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def populate_mesh_extraction_gui(server, state, filters, rerender, mesh_view=None):
    """The mesh region box plus the extraction job controls."""
    handles = {}
    lo, hi = filters.bounds
    extent = np.maximum(hi - lo, 1e-6)
    job = {"thread": None}

    def on_box_change(center, size) -> None:
        state.mesh_bbox_center = center
        state.mesh_bbox_size = size
        update_region_stats()

    box = BoxWidget(
        server, "/mesh_region_box", (80, 220, 120), filters.bounds,
        on_change=on_box_change, visible=True,
    )
    state.mesh_bbox_center = box.center
    state.mesh_bbox_size = box.size

    with server.gui.add_folder("Mesh region"):
        handles.update(box.add_controls(server, "mesh_region", show_box=True))

        fit_scene_button = server.gui.add_button(
            "Fit to scene", hint="Reset the region to the splat's bounds."
        )
        fit_scene_button.on_click(lambda _: box.fit(filters.bounds))

        copy_filter_button = server.gui.add_button(
            "Copy filter box", hint="Snap the region onto the display filter box."
        )

        @copy_filter_button.on_click
        def _(_) -> None:
            box.set(state.bbox_center, state.bbox_size)

        center_content_button = server.gui.add_button(
            "Center on content",
            hint="Move the region onto the median gaussian, keeping its size. The"
                 " scene's AABB center can sit well outside the dense part.",
        )

        @center_content_button.on_click
        def _(_) -> None:
            box.set(filters.content_center(), box.size)

        region_count_number = server.gui.add_number(
            "In region", initial_value=filters.n_total, disabled=True,
            hint="Gaussians the extraction would be handed: this region intersected"
                 " with every active display filter.",
        )
        region_volume_number = server.gui.add_number(
            "Region volume", initial_value=float(np.prod(extent)), disabled=True,
            hint="Cubic checkpoint units.",
        )

    def update_region_stats() -> None:
        region_volume_number.value = float(np.prod(np.asarray(state.mesh_bbox_size)))
        region_count_number.value = int(filters.mesh_keep_mask(state).sum())

    with server.gui.add_folder("Mesh extraction"):
        method_dropdown = server.gui.add_dropdown(
            "Method", METHODS, initial_value="tsdf2dgs",
            hint="Same choices as `mesh --method`. tsdf2dgs wants a 2dgs model;"
                 " depth_tsdf is the representation-agnostic fallback.",
        )
        voxel_number = server.gui.add_number(
            "Voxel size", initial_value=0.05, min=0.001, max=None, step=0.001,
            hint="Checkpoint units. Life-sized checkpoints make 0.05 mean 5 cm.",
        )
        max_depth_number = server.gui.add_number(
            "Max depth", initial_value=999.0, min=0.1, max=9999.0, step=0.1,
            hint="Ignore rendered depth beyond this. Required in practice on a cropped"
                 " region, where the removed parts render junk depth.",
        )
        sdf_trunc_slider = server.gui.add_slider(
            "SDF trunc (voxels)", min=0.5, max=8.0, step=0.1, initial_value=4.0,
            hint="Half-width of the TSDF band, in voxels. Sets the thinnest structure"
                 " that survives fusion -- anything thinner than ~2x the band cancels"
                 " out and is emitted as nothing. Lower for railings and wires; below"
                 " ~1 the surface breaks into holes.",
        )
        trunc_metres_number = server.gui.add_number(
            "Band / min thickness", initial_value=4.0 * 0.05, disabled=True,
            hint="The band in checkpoint units, and roughly the thinnest structure that"
                 " can survive (about twice it).",
        )

        def update_trunc_readout() -> None:
            trunc_metres_number.value = float(
                sdf_trunc_slider.value * voxel_number.value
            )

        sdf_trunc_slider.on_update(lambda _: update_trunc_readout())
        voxel_number.on_update(lambda _: update_trunc_readout())
        update_trunc_readout()

        cluster_keep_number = server.gui.add_number(
            "Keep N clusters", initial_value=1000, min=1, max=1_000_000, step=1,
            hint="Keep only the N largest connected triangle clusters. A number rather"
                 " than a slider: the useful range spans several orders of magnitude."
                 " Raise it if thin geometry fuses as small fragments and is culled.",
        )
        keep_all_checkbox = server.gui.add_checkbox(
            "Keep all clusters", initial_value=False,
            hint="Bypass the cull entirely (a 50-triangle floor still applies). Use this"
                 " first to tell 'never fused' apart from 'fused then discarded'.",
        )

        @keep_all_checkbox.on_update
        def _(_) -> None:
            cluster_keep_number.disabled = keep_all_checkbox.value

        decimate_number = server.gui.add_number(
            "Decimate to (tris)", initial_value=0, min=0, max=100_000_000, step=1000,
            hint="Passed as `mesh --vertices N`: quadric-decimate the final mesh to N"
                 " triangles. 0 = off. Writes collision_<method>_decim<N>.obj beside the"
                 " full-res name, never over it (a mesh already under N keeps the plain"
                 " name). For terrain painting use <= the Mesh panel's triangle budget"
                 " (400000) so the painted mesh is displayed 1:1. sugar always"
                 " decimates (200000 when 0).",
        )

        out_dir_text = server.gui.add_text(
            "Result dir",
            initial_value=str(
                default_mesh_dir(filters.ckpt_paths[0]) if filters.ckpt_paths else ""
            ),
            hint="Where the cropped checkpoint and mesh/ land. Must sit inside the"
                 " scene dir, next to sparse/.",
        )
        run_button = server.gui.add_button(
            "Extract mesh", disabled=not filters.ckpt_paths,
            hint="Crops to the region, then runs `splatlab mesh` on it in a"
                 " subprocess. Minutes, not seconds.",
        )
        status_text = server.gui.add_text("Status", initial_value="idle", disabled=True)
        log_text = server.gui.add_text("Last line", initial_value="", disabled=True)

        @run_button.on_click
        def _(_) -> None:
            if job["thread"] is not None and job["thread"].is_alive():
                return
            run_button.disabled = True
            status_text.value = "running..."

            def on_line(line: str, final: bool = True) -> None:
                log_text.value = line[-120:]
                if final:
                    print(line, flush=True)

            def on_done(code: int, mesh_path) -> None:
                run_button.disabled = False
                if code == 0 and mesh_path is not None:
                    status_text.value = f"[ok] {mesh_path.name}"
                    if mesh_view is None:
                        on_line(f"[ok] wrote {mesh_path}")
                        return
                    try:
                        # hand it to the Mesh panel rather than dropping a bare node in
                        # the scene: displayed there, it answers to the same show /
                        # wireframe / opacity controls as any mesh loaded from disk
                        note = mesh_view.show_file(mesh_path)
                        mesh_view.rescan()
                        on_line(f"[ok] {mesh_path} shown in the Mesh panel ({note})")
                    except Exception as exc:
                        on_line(f"[x] mesh written but not displayable: {exc}")

                elif code == 0:
                    status_text.value = "[x] finished but wrote no mesh"
                else:
                    status_text.value = f"[x] mesh exited {code}"

            job["thread"] = run_mesh_job(
                filters, state, out_dir_text.value, method_dropdown.value,
                float(voxel_number.value), float(max_depth_number.value),
                on_line, on_done,
                sdf_trunc_voxels=float(sdf_trunc_slider.value),
                cluster_to_keep=(
                    KEEP_ALL_CLUSTERS if keep_all_checkbox.value
                    else int(cluster_keep_number.value)
                ),
                decimation_target=int(decimate_number.value) or None,
            )

    handles.update({
        "mesh_region_box_widget": box,
        "mesh_region_fit_scene_button": fit_scene_button,
        "mesh_region_copy_filter_button": copy_filter_button,
        "mesh_region_center_content_button": center_content_button,
        "mesh_region_count_number": region_count_number,
        "mesh_region_volume_number": region_volume_number,
        "mesh_method_dropdown": method_dropdown,
        "mesh_voxel_number": voxel_number,
        "mesh_max_depth_number": max_depth_number,
        "mesh_sdf_trunc_slider": sdf_trunc_slider,
        "mesh_trunc_metres_number": trunc_metres_number,
        "mesh_cluster_keep_number": cluster_keep_number,
        "mesh_decimate_number": decimate_number,
        "mesh_keep_all_checkbox": keep_all_checkbox,
        "mesh_out_dir_text": out_dir_text,
        "mesh_run_button": run_button,
        "mesh_status_text": status_text,
        "mesh_log_text": log_text,
    })
    return handles
