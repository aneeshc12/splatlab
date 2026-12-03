"""Open-vocabulary object segmentation of a trained (feature-distilled) splat.

Pipeline (ported from feature-splatting-inria `segment_and_export.py` + `featsplat_editor`):

  bounding-box crop -> per-Gaussian CLIP similarity -> threshold
      (optional) fg/bg nearest-word filter to drop named background
      (optional) ground-plane removal
      -> DBSCAN, keep the largest spatial cluster -> object .ply

The bounding box (from `bbox` / the interactive editor) does the coarse spatial gating, so
there is no separate inward-AABB trim. DBSCAN then drops disconnected floaters, keeping only
the largest cluster of selected Gaussians.

Prompts follow feature-splatting: `text` is a comma-separated list of foreground queries
(e.g. "vase,flowers,plants") and `bg_text` a comma-separated list of background objects to
reject (e.g. "tabletop,wooden table"). A Gaussian survives the bg filter only if its nearest
CLIP word (cosine argmax over bg+fg) is a foreground query.

`interactive=True` mirrors feature-splatting's tuning loop: run the selection, preview the
kept Gaussian means in open3d (red = kept), then re-prompt for the three controls -- CLIP
similarity threshold, DBSCAN eps, DBSCAN neighbourhood size -- until accepted. The expensive
CLIP decode AND the DBSCAN kNN graph are cached: changing eps or the threshold re-uses the
neighbours; only changing the neighbourhood size recomputes them.

The CLIP step uses the per-Gaussian distilled `language_features` param + the `SkipFeatDecoder`
(`feat_decoder.pt`) from feature-distillation training (`splatlab train --language-features`).
Detailed, accurate segmentation is the priority, so these controls are all exposed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..console import info, stage, warn


# ----------------------------- geometry helpers (pure) -----------------------------

def _dbscan_largest(points: np.ndarray, mask: np.ndarray, eps: float,
                    neighbourhood: int) -> np.ndarray:
    """DBSCAN the selected points and keep the largest cluster.

    `eps` is the neighbour distance (points link only within `eps`); `neighbourhood` is DBSCAN's
    `min_samples` core-point density. Only the largest cluster is kept, so isolated floaters and
    DBSCAN noise (label -1) drop out. Neighbours are recomputed each call (no caching) -- DBSCAN
    bulk-builds each point's eps-neighbourhood, which is why big selections are costly (see the
    > 500k warning in `segment_object`; crop with a bounding box first).
    """
    from sklearn.cluster import DBSCAN

    out = np.zeros_like(mask)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return out
    labels = DBSCAN(eps=eps, min_samples=neighbourhood, n_jobs=-1).fit_predict(points[idx])
    if labels.max() < 0:                        # all noise
        return out
    counts = np.bincount(labels[labels >= 0])
    out[idx[labels == counts.argmax()]] = True
    return out

def estimate_ground(ground_pts: np.ndarray, distance_threshold: float = 0.005,
                    rotation_flip: bool = True):
    """RANSAC-fit a ground plane and return (R, T) mapping world -> ground-aligned frame.

    Port of feature-splatting `ground_estimation.ground_estimator.estimate`. Fits a plane to
    `ground_pts` (open3d `segment_plane`), then builds the rotation that takes the plane normal
    onto the up-axis (y, negated when `rotation_flip`) and a translation putting the plane at
    y = 0. In the returned frame, `pt @ R.T + T` has y = height above ground.
    """
    import open3d as o3d
    from scipy.spatial.transform import Rotation as R

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(ground_pts, dtype=np.float64))
    plane_model, _inliers = pcd.segment_plane(
        distance_threshold=distance_threshold, ransac_n=3, num_iterations=2000
    )
    a, b, c, d = plane_model
    origin_plane_distance = abs(d) / (np.sqrt(a * a + b * b + c * c) + 1e-12)

    normal = np.array(plane_model[:3], dtype=np.float64)
    normal /= np.linalg.norm(normal) + 1e-12
    up = np.array((0, -1, 0)) if rotation_flip else np.array((0, 1, 0))

    angle = np.arccos(np.clip(np.dot(normal, up), -1.0, 1.0))
    axis = np.cross(normal, up)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:                        # already (anti)parallel to up
        rot = np.eye(3)
    else:
        rot = R.from_rotvec((axis / axis_norm) * angle).as_matrix()
    return rot, np.array((0.0, origin_plane_distance, 0.0))


def remove_ground(points: np.ndarray, mask: np.ndarray, ground_R, ground_T,
                  ground_level: float = 0.0) -> np.ndarray:
    """Drop selected points that sit below the fitted ground plane.

    Port of feature-splatting `clip_segmenter.remove_ground`: transform to the ground frame
    (`pt @ R.T + T`) and keep only points with height (y) above `ground_level`, AND selected.
    """
    particles = points @ ground_R.T + ground_T
    above = particles[:, 1] > ground_level
    return mask & above


# ----------------------------- orchestrator -----------------------------

def segment_object(
    model: str | Path,
    text: str,
    bg_text: str = "",
    clip_threshold: float = 0.6,
    dbscan_eps: float | None = None,
    dbscan_neighbours: int = 20,
    remove_ground_plane: bool = False,
    ground_text: str = "floor,ground",
    ground_level: float = 0.0,
    bbox: tuple[float, ...] | None = None,
    rigid_object_name: str | None = None,
    out_dir: str | Path | None = None,
    interactive: bool = False,
) -> Path:
    """Extract the object matching `text` from a trained feature splat -> <out_dir>/<name>.ply.

    `text`/`bg_text` are comma-separated foreground/background query lists. `out_dir` defaults
    to `<model>/objects`.

    A CLIP text query is scene-wide -- it matches every similar-looking object anywhere -- so
    the splat is first spatially cropped to a bounding box BEFORE scoring. `bbox` is
    `(xmin,ymin,zmin, xmax,ymax,zmax)`; with `interactive=True` the box is edited live
    (translate/resize by keyboard, see `bbox_edit`). With no box and non-interactive, the whole
    scene is scored (original behavior).

    After thresholding, the selection is cleaned by DBSCAN, keeping the largest cluster. The
    three exposed controls are the CLIP similarity threshold (`clip_threshold`) and DBSCAN's
    `dbscan_eps` (neighbour distance; defaults to a density estimate) and `dbscan_neighbours`
    (min_samples). With `remove_ground_plane=True`, a ground plane is RANSAC-fit to the Gaussians
    matching `ground_text` and points below it are dropped. `interactive=True` tunes the three
    controls against an open3d preview before saving.
    """
    import torch

    model = Path(model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fg_list = [t.strip() for t in text.split(",") if t.strip()]
    bg_list = [t.strip() for t in bg_text.split(",") if t.strip()]
    ground_list = [t.strip() for t in ground_text.split(",") if t.strip()] if remove_ground_plane else []
    if not fg_list:
        raise SystemExit("--text must contain at least one (comma-separated) query")

    with stage("Segment", f"fg={fg_list} bg={bg_list or '-'}"):
        splats, features = _load_splats_and_features(model, device)
        decoder = _load_decoder(model, features.shape[1], device)
        points_all = splats["means"].detach().cpu().numpy()

        # 0. Pre-CLIP spatial crop. Resolve a box (explicit, interactively edited, or none),
        #    then restrict `features`/`points` to Gaussians inside it so CLIP only scores -- and
        #    only ever selects -- within the region of interest. Cropping first also shrinks the
        #    expensive decode. `crop_idx` maps the cropped rows back to full-scene indices.
        cmin = cmax = None
        if bbox is not None:
            v = np.asarray(bbox, dtype=float).reshape(2, 3)
            cmin, cmax = v[0], v[1]
        if interactive:
            from .bbox_edit import edit_bbox

            init_min = cmin if cmin is not None else points_all.min(0)
            init_max = cmax if cmax is not None else points_all.max(0)
            box = edit_bbox(points_all, init_min, init_max)
            if box is not None:
                cmin, cmax = box

        crop_idx = None
        points = points_all
        if cmin is not None:
            in_box = np.all((points_all >= cmin) & (points_all <= cmax), axis=1)
            crop_idx = np.where(in_box)[0]
            if crop_idx.size == 0:
                raise SystemExit("bounding box contains no Gaussians; widen it or drop --bbox")
            info(f"bbox crop: {crop_idx.size}/{points_all.shape[0]} Gaussians kept for scoring")
            features = features[torch.from_numpy(crop_idx).to(features.device)]
            points = points_all[crop_idx]

        # CLIP decode is the expensive step -> run ONCE. `sim` is per-Gaussian relative
        # similarity to the fg queries in [0, 1]; `bg_keep` (if bg queries given) rejects any
        # Gaussian whose nearest CLIP word is a background object; `ground_sim` (if requested)
        # scores the ground for plane fitting. All are independent of the threshold/geometry
        # params, so the interactive loop re-uses them freely.
        sim, bg_keep, ground_sim = _clip_gaussian_scores(
            features, fg_list, bg_list, decoder, device, ground_queries=ground_list
        )
        if bg_keep is not None:
            info(f"fg/bg filter keeps {int(bg_keep.sum())}/{bg_keep.size} Gaussians")

        # Fit the ground plane ONCE from the CLIP-selected ground Gaussians (geometry-only,
        # threshold-independent) so the interactive loop does not re-run RANSAC.
        ground_R = ground_T = None
        if ground_sim is not None:
            ground_idx = ground_sim >= clip_threshold
            n_ground = int(ground_idx.sum())
            if n_ground < 3:
                warn(f"ground query '{ground_text}' matched only {n_ground} Gaussians; "
                     "skipping ground removal")
            else:
                ground_R, ground_T = estimate_ground(points[ground_idx])
                info(f"ground plane fit from {n_ground} Gaussians")

        # DBSCAN neighbour computation is the costly step; warn before it runs on a big set.
        if points.shape[0] > 500_000:
            warn(f"{points.shape[0]} Gaussians going into DBSCAN (> 500k) -- the neighbour "
                 "computation will be slow and memory-heavy; crop with a tighter --bbox first.")
        default_eps = dbscan_eps if dbscan_eps is not None else _auto_eps(points)

        def _select(threshold: float, eps: float, neighbours: int) -> np.ndarray:
            mask = sim >= threshold
            if bg_keep is not None:
                mask = mask & bg_keep
            if ground_R is not None:
                mask = remove_ground(points, mask, ground_R, ground_T, ground_level)
            mask = _dbscan_largest(points, mask, eps, neighbours)
            return mask

        if interactive:
            mask = _interactive_select(
                points, sim, _select, clip_threshold, default_eps, dbscan_neighbours
            )
        else:
            info(f"{int((sim >= clip_threshold).sum())}/{sim.size} above threshold {clip_threshold}")
            mask = _select(clip_threshold, default_eps, dbscan_neighbours)

        from .export_object import save_gaussian_subset

        # `mask` is over the cropped rows; expand it back to a full-scene mask before saving.
        if crop_idx is not None:
            full_mask = np.zeros(points_all.shape[0], dtype=bool)
            full_mask[crop_idx] = mask
            mask = full_mask

        name = "_".join(fg_list).replace(" ", "_").replace(",", "_")
        base = Path(out_dir) if out_dir is not None else model / "objects"
        out = base / f"{name}.ply"
        return save_gaussian_subset(splats, mask, out)


def _interactive_select(points, sim, select_fn, threshold, eps, neighbours) -> np.ndarray:
    """Tune CLIP threshold / DBSCAN eps / DBSCAN neighbourhood against an open3d preview.

    Mirrors feature-splatting's `input()`-driven loop: render the current selection, show it,
    then re-prompt. Press Enter on every field to accept the current selection and save.
    """
    while True:
        mask = select_fn(threshold, eps, int(neighbours))
        info(f"{int((sim >= threshold).sum())}/{sim.size} above threshold {threshold}; "
             f"{int(mask.sum())} kept after DBSCAN "
             f"(eps={eps:.4f}, neighbours={int(neighbours)})")
        _viz_selection(points, mask)
        print("Adjust params and re-run, or press Enter on all fields to accept & save.")
        t = input(f"  clip_threshold     [{threshold}]: ").strip()
        e = input(f"  dbscan_eps         [{eps:.4f}]: ").strip()
        nb = input(f"  dbscan_neighbours  [{int(neighbours)}]: ").strip()
        if not (t or e or nb):
            return mask
        if t:
            threshold = float(t)
        if e:
            eps = float(e)
        if nb:
            neighbours = int(nb)


def _viz_selection(points: np.ndarray, mask: np.ndarray, max_bg_points: int = 400_000) -> None:
    """Open3d preview of a selection: kept means in red over a dark-gray scene backdrop.

    The unselected backdrop is downsampled for display only (mask untouched) so scenes with
    millions of Gaussians stay interactive. Non-fatal if open3d or a display is unavailable.
    """
    try:
        import open3d as o3d
    except ImportError:
        warn("open3d not installed; skipping interactive preview")
        return

    sel = points[mask]
    rest = points[~mask]
    if rest.shape[0] > max_bg_points:
        rest = rest[np.random.choice(rest.shape[0], max_bg_points, replace=False)]

    xyz = np.vstack([rest, sel]) if sel.size else rest
    colors = np.vstack([
        np.tile([0.25, 0.25, 0.25], (rest.shape[0], 1)),
        np.tile([1.0, 0.0, 0.0], (sel.shape[0], 1)),
    ]) if sel.size else np.tile([0.25, 0.25, 0.25], (rest.shape[0], 1))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    info(f"Preview: {int(mask.sum())} kept (red). Close the open3d window to continue.")
    try:
        o3d.visualization.draw_geometries([pcd])
    except Exception as e:                          # headless / no display
        warn(f"open3d preview failed ({e}); continuing without visualization")


def _load_splats_and_features(model: Path, device: str = "cuda"):
    """Load trained splats + their per-Gaussian distilled `language_features`.

    The `language_features` param is added by feature training
    (`splatlab train --language-features`); raise clearly if the checkpoint lacks it.
    """
    from ..mesh._render import find_checkpoint, load_splats

    splats = load_splats(find_checkpoint(model), device=device)
    if "language_features" not in splats:
        raise SystemExit(
            f"No `language_features` in the checkpoint under {model}/ckpts. Train the feature "
            "head first: `splatlab train --language-features` (needs targets from "
            "`splatlab features`)."
        )
    return splats, splats["language_features"]


def _load_decoder(model: Path, feature_dim: int, device: str):
    """Load the SkipFeatDecoder saved alongside the checkpoint (`ckpts/feat_decoder.pt`)."""
    import torch

    from .decoder import SkipFeatDecoder

    path = Path(model) / "ckpts" / "feat_decoder.pt"
    if not path.exists():
        raise SystemExit(
            f"No feat_decoder.pt under {model}/ckpts - train with `--language-features`."
        )
    decoder = SkipFeatDecoder(input_dim=feature_dim, part_level=False).to(device)
    decoder.load_state_dict(torch.load(str(path), map_location=device))
    decoder.eval()
    return decoder


def _auto_eps(points: np.ndarray) -> float:
    """Default DBSCAN neighbour distance ~ a few mean inter-point spacings.

    Estimates spacing as (bbox_volume / n_points)^(1/3) -- a closed-form density estimate, no
    neighbour queries. This is a LOCAL scale, unlike `extent/10` (a global-extent eps grew
    huge for large spread-out selections like a table and OOM-killed DBSCAN).
    """
    n = len(points)
    if n < 2:
        return 0.05
    extent = points.max(0) - points.min(0)
    vol = float(np.prod(extent))
    if vol <= 0:                                # planar / degenerate selection
        return float(max(extent.max(), 1e-6) / 50.0)
    spacing = (vol / n) ** (1.0 / 3.0)
    return float(3.0 * spacing)


def _clip_gaussian_scores(
    features,
    positive_queries: list[str],
    bg_queries: list[str],
    decoder,
    device: str,
    ground_queries: list[str] | None = None,
    canonical_words: tuple[str, ...] = ("object", "things"),
    temperature: float = 0.05,
    chunk_size: int = 2 ** 14,
):
    """Decode every Gaussian to CLIP space ONCE; return (sim, bg_keep, ground_sim).

    Port of feature-splatting `clip_segmenter.compute_similarity_one` (the `sim`/`ground_sim`
    paths) and the fg/bg argmax filter in `segment_and_export.run_query` (the `bg_keep` path).

    sim : [N] float in [0, 1]. Cosine-match each Gaussian's decoded CLIP embedding against
          [canonical negatives..., positive_queries...], softmax over words (temperature 0.05),
          sum the positive-query mass, then min-max normalize.
    bg_keep : None if `bg_queries` is empty, else [N] bool -- True where the Gaussian's nearest
          word (cosine argmax over [bg_queries..., positive_queries...], NO canonical words) is
          a positive query, i.e. it looks more like the object than any named background.
    ground_sim : None if `ground_queries` is empty, else [N] float in [0, 1] scored exactly
          like `sim` but for the ground queries -- used to select the ground for plane fitting.
    """
    import maskclip_onnx
    import torch

    from .decoder import decode_per_gaussian

    clip_model, _ = maskclip_onnx.clip.load("ViT-L/14@336px", device=device)
    clip_model.eval()

    def _embed(words: list[str]):
        tokens = maskclip_onnx.clip.tokenize(words).to(device)
        e = clip_model.encode_text(tokens).float()
        return e / e.norm(dim=-1, keepdim=True)

    def _positive_mass(sim_nm, n_positive):
        """softmax over words / temperature, sum the last n_positive columns, min-max to [0,1]."""
        m = sim_nm.softmax(dim=1)[:, -n_positive:].sum(dim=1).float().cpu().numpy(  ).flatten()
        m -= m.min()
        m /= m.max() + 1e-12
        return m

    n_pos = len(positive_queries)
    n_ground = len(ground_queries) if ground_queries else 0
    with torch.no_grad():
        pos_embed = _embed(list(canonical_words) + list(positive_queries))  # [C+P, 768]
        bg_embed = _embed(list(bg_queries) + list(positive_queries)) if bg_queries else None
        ground_embed = _embed(list(canonical_words) + list(ground_queries)) if ground_queries else None

        sims, bg_args, ground_sims = [], [], []
        N = features.shape[0]
        for i in range(0, N, chunk_size):
            chunk = features[i : i + chunk_size].to(device)
            _, clip_feat = decode_per_gaussian(decoder, chunk)  # (dino, clip)
            clip_feat = clip_feat / (clip_feat.norm(dim=1, keepdim=True) + 1e-6)
            clip_feat = clip_feat.float()
            sims.append((clip_feat @ pos_embed.T) / temperature)  # [n, C+P]
            if bg_embed is not None:
                bg_args.append((clip_feat @ bg_embed.T).argmax(dim=1))  # [n]
            if ground_embed is not None:
                ground_sims.append((clip_feat @ ground_embed.T) / temperature)

        sim = _positive_mass(torch.cat(sims, dim=0), n_pos)

        bg_keep = None
        if bg_embed is not None:
            bg_keep = (torch.cat(bg_args, dim=0) >= len(bg_queries)).cpu().numpy()

        ground_sim = None
        if ground_embed is not None:
            ground_sim = _positive_mass(torch.cat(ground_sims, dim=0), n_ground)

    return sim, bg_keep, ground_sim
