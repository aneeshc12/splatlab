# splatlab workflow - RGB sequence -> IsaacSim asset

This walkthrough takes a static scene from a video or image sequence to a Gaussian splat,
optional segmented objects, a clean collision mesh with per-face terrain materials, and an
IsaacSim `.usd` asset, all on a single **gsplat** backend.

> **Static scenes only.** There is no dynamic-object masking. Capture scenes without
> moving people or objects.

## New here? Quickstart

1. Install once: follow [INSTALL.md](INSTALL.md) (conda env + torch + pinned requirements).
2. Put a video or a folder of frames in a scene directory.
3. Run the stages below. Each prints a banner + progress and writes its output into the
   scene dir.

```bash
conda activate splatlab
export SCENE=/data/my_scene                # any working dir

# 1. images  (video -> frames -> size-normalized images/)
python -m splatlab.cli frames $SCENE --video my_capture.mp4 --fps 2

# 2. poses   (pycolmap SIFT + sequential matching + loop detection + global mapping -> sparse/0/)
python -m splatlab.cli sfm $SCENE

# 3. train   (2dgs default for clean meshes; 3dgs for the IsaacSim visual splat)
python -m splatlab.cli train $SCENE --representation 3dgs
python -m splatlab.cli train $SCENE --representation 2dgs

# 4. mesh    (collision mesh from the 2dgs model)
python -m splatlab.cli mesh $SCENE/recon_2dgs --method tsdf2dgs --voxel-size 0.05

# 5. export  (visual 3dgs splat + collision mesh -> IsaacSim asset directory)
python -m splatlab.cli export $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt \
    --mesh-obj $SCENE/recon_2dgs/mesh/collision_tsdf2dgs.obj \
    --out $SCENE/myscene/myscene.usd

# 6. (optional) segment an object by text - needs a feature-head model (see below)
python -m splatlab.cli features $SCENE
python -m splatlab.cli train $SCENE --representation 3dgs --language-features \
    --result-dir $SCENE/recon_3dgs_features
python -m splatlab.cli segment $SCENE/recon_3dgs_features --text "vase" --bg-text "table"
```

## Stages in detail

| Stage | Command | In | Out |
|---|---|---|---|
| Frames | `frames` | video or `SCENE/input/` | `SCENE/images/` (normalized) |
| SfM | `sfm` | `SCENE/images/` | `SCENE/sparse/0/` (COLMAP model) |
| Depth priors (optional) | `depth` | `SCENE/images/` | `SCENE/mono_depth/<stem>.npy` |
| Crop (optional) | `crop` | a checkpoint | `SCENE/recon_*_crop/ckpts/` |
| Train | `train` | `SCENE/{images,sparse}` | `SCENE/recon_<rep>/{ckpts,ply}` |
| Mesh | `mesh` | `recon_<rep>/` | `recon_<rep>/mesh/*.obj` |
| Segment | `segment` | `recon_3dgs_features/` (feature head) | `recon_3dgs_features/objects/<name>.ply` |
| Export | `export` | splat `.pt`/`.ply` (+ mesh `.obj`) | `<name>/{<name>.usd,.nurec}` |

### Choosing a representation (3dgs vs 2dgs vs sugar)
- **3dgs** - standard 3D Gaussians, **confirmed renderable** in IsaacSim (NuRec). Use it
  for the **visual splat** that goes into the `.usd`.
- **2dgs** - cleaner geometry/normals -> **better collision meshes**, but **may not render**
  in IsaacSim. Use it at least for `mesh`; try it as the visual splat and record whether
  IsaacSim renders it.
- **sugar** - 3dgs plus SuGaR surface regularization (arXiv 2311.12775, dn_consistency
  variant): a normal 3dgs run to 7k steps, opacity binarization 7k-9k, a hard low-opacity
  prune at 9k, then density/normal/depth-normal-consistency losses to 15k (the default
  `--max-steps` for sugar). The checkpoint is a **plain 3dgs state dict**, so it stays
  IsaacSim/NuRec-renderable and works with `view`/`export` unchanged - geometry is just
  much better aligned to the true surface, which `mesh --method sugar` exploits. Not
  compatible with `--packed` or `--language-features`.
- `--packed` trades a little speed for much lower memory (large scenes).

### Life-sized splats (world normalization)
Training runs with `normalize_world_space: true`, which rescales the world so the
median camera distance is 1 - convenient for optimization, but it destroys real-world
scale. Saved checkpoints and plys therefore have that scale **undone** by default, so
splats come out life-sized (source/COLMAP units) and `mesh --voxel-size 0.05` means
5 cm rather than "5% of the camera spread". `--no-unnormalize` keeps the training
frame.

Only the *scale* is undone. The normalization's rotation is kept deliberately: it
gravity-aligns the world to Z-up (which is what USD wants and what the exporter's
up-axis detection relies on), and undoing a rotation would also require rotating the
spherical harmonics - bands 1-3 are not rotation-invariant, so reusing them unrotated
would silently misdirect every view-dependent highlight.

Every checkpoint records both transforms (`normalize_transform`,
`unnormalize_transform`, `unnormalized`), so it is self-describing and the original
frame stays recoverable. Mesh extraction reads them and moves the cameras into the
checkpoint's frame automatically; checkpoints trained before this existed are still
normalized and are handled unchanged.

### Cropping before meshing
`crop` trims a trained checkpoint to a region and writes an ordinary result dir that
`mesh` and `export` consume unchanged:

```bash
python -m splatlab.cli crop $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt --margin 3
python -m splatlab.cli mesh $SCENE/recon_3dgs_crop --method depth_tsdf --voxel-size 0.005
```

With no `--bbox` it keeps the camera-path box expanded by `--margin` - the region the
capture actually observed, and for robot captures the region the robot drove through.
The periphery of a capture is poorly constrained and full of floaters, so this usually
improves the mesh as well as shrinking it. `--bbox x0,y0,z0,x1,y1,z1` selects a
specific region instead. All per-gaussian tensors are filtered together, so
feature-head checkpoints keep `language_features` aligned.

**Crop before meshing if you want a fine voxel.** TSDF memory scales with surface area
divided by voxel squared, so resolution is bounded by scene size, not just by the
number you pass. Measured on this hardware: a 0.5 cm mesh over a 67 x 45 m capture
consumed 40 GB by view 9 of 135 and would have needed hundreds of GB, while the same
0.5 cm over a 15 x 13 m crop is tractable. Pair it with `--max-depth` (in checkpoint
units), which bounds how far each view integrates - necessary on cropped splats, where
regions whose gaussians were removed render near-empty and would otherwise fuse junk
surface into the mesh.

### Mesh extraction
gsplat ships **no** mesh code. Three methods, all under `mesh --method <name>`:
- `tsdf2dgs` - canonical 2DGS recipe (median depth + normals -> open3d TSDF fusion ->
  cluster cleanup), mirroring the official `2d-gaussian-splatting` extractor. The quality
  path for 2dgs models.
- `depth_tsdf` - expected-depth TSDF fusion, representation-agnostic fallback.
- `sugar` - SuGaR level-set extraction (best used on a `--representation sugar` model):
  sample the gaussian-density level set (`--surface-level`, default 0.3) along the rays of
  every training view, then per foreground/background split run open3d Poisson
  (`--poisson-depth`), density-quantile filtering and quadric decimation to `--vertices`
  (default 200k). Writes `mesh/sugar_level*.obj` plus a colored `.ply` for inspection.

### Mono-depth regularization (3dgs)
Optional dense geometric prior for vanilla 3dgs training, useful when SfM points are
sparse or texture-poor regions produce floaters:

```bash
python -m splatlab.cli depth $SCENE                       # Depth-Anything-V2 priors (once)
python -m splatlab.cli train $SCENE --representation 3dgs --mono-depth-reg
```

The priors are relative inverse depth, so training aligns them to the rendered depth with
a per-image closed-form scale/shift (MiDaS-style SSI loss as used by DN-Splatter; the full
method notes live in the loss block in
`splatlab/train/gsplat_training/simple_trainer_3dgs.py`). Tune with
`--mono-depth-lambda` (default 0.1).

### Segmentation
Open-vocabulary object cut-out via distilled CLIP features: `features` computes MaskCLIP +
DINOv2 targets, `train --language-features` learns a per-gaussian feature and a decoder,
and `segment` scores the decoded features against `--text` (rejecting `--bg-text` by a
nearest-word argmax), then cleans the selection with DBSCAN (`--dbscan-eps`,
`--dbscan-neighbours`), optional ground removal (`--remove-ground`) and a pre-crop
(`--bbox`). `--interactive` tunes threshold and clustering against an open3d preview.

## Terrain materials (viewer)
`view --ckpt CKPT` -> Mesh panel: load a collision mesh -> "Terrain painting": drag boxes
to assign one of 16 terrain indices per face, name them, set a friction per index, and
"Save labels". That writes `<mesh>.terrain_labels.npy` + `<mesh>.terrain_materials.json`
beside the mesh; pass both to `export`. "Hole filling" in the same folder patches mesh
holes inside a box into a new `<mesh>_filled.obj` (labels carried over, patches get 0).
Decimate at extraction (`mesh --vertices N`) and paint that exact file: the labels index
faces by position, and `export` checks the mesh hash recorded in the JSON.

## Export: splat + mesh -> IsaacSim asset

```bash
python -m splatlab.cli export $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt \
    --mesh-obj $SCENE/recon_3dgs/mesh/collision_depth_tsdf.obj \
    --out $SCENE/asset/myscene.usd
```

Input is a **checkpoint** (preferred - it is what training writes, and `save_ply` is
often off) or a `.ply`. Output is a directory holding two files that **must travel
together**:

```
myscene/
  myscene.usd      flattened; mesh geometry inlined, no external references
  myscene.nurec    the gaussians, referenced as @./myscene.nurec@ (relative)
```

The relative reference means the folder can be moved or mounted elsewhere (e.g. into a
container) with nothing to rewrite. Load the `.usd` in Isaac Lab as a static scene.

What used to be manual GUI work is now automatic:
- **Splat/mesh co-registration.** Both branches come out of the same
  gsplat-normalized world and are authored with the same frame matrix, so they line
  up exactly. (The old workflow hand-rotated the mesh until it matched by eye.)
- **Up-axis.** Detected from the collision mesh - a ground-based scan is far thinner
  vertically than horizontally. gsplat scenes are Z-up; raw COLMAP plys are usually
  -Y, which is what 3dgrut's hardcoded conversion assumes. Override with
  `--source-up`.
- **Leveling.** Off by default - `--auto-level` opts into a RANSAC ground-plane fit
  that drops the floor to z=0 and removes residual tilt. It assumes the scene *has* a
  dominant flat plane, which irregular-terrain captures do not, so the frame transform
  above is normally all the orientation you get.
- **Collider.** `PhysicsCollisionAPI` + `PhysicsMeshCollisionAPI` with
  `physics:approximation="none"` (exact triangle mesh, right for static scenery) on
  an invisible mesh prim. No rigid body - the environment is scenery.

Not automatic: **metric scale** (splats are in reconstruction units) and any leveling
beyond the up-axis. Set them at export with `--scale S --root-orient w,x,y,z
--root-translate x,y,z`, written as-is onto the root prim, so a placement read off an
existing asset reproduces it exactly. Terrain materials: `--terrain-labels` +
`--terrain-materials` (one collider per material). Every export stamps the code version,
options and input sha256s into `customLayerData["splatlab"]`;
`splatlab.export.compare.compare_assets(a, b)` checks two assets for exact equality.

Useful flags: `--crop {full,percentile,mesh}` sets the render-time
`omni:nurec:crop` box - non-destructive and GUI-editable, handy when floaters haze
the view (default `full` crops nothing); `--decimate N` shrinks a heavy collider;
`--verify-only <usd>` re-runs validation on an existing asset.

Validation runs automatically and can be re-run standalone; it checks the prim tree,
NuRec attributes, mesh indices, collider schemas, and that the `.nurec` reference is
relative and resolves. It cannot confirm *rendering* - `OmniNuRecFieldAsset` has no
schema in usd-core, so a misspelled field name would validate and then render
nothing. `--reference <known-good.usd>` diffs attribute names to catch that.

This pipeline stops at the `.usd`.

## Extending splatlab
- **New loss term:** register it in `splatlab/train/losses.py` (`@register_loss`). It is
  summed in every training step with no edits to the vendored gsplat trainers.
- **New mesh method:** register it in `splatlab/mesh/` (`@register_mesh`); it appears under
  `mesh --method <name>`.
- **Large-scale splatting:** `--packed` + COLMAP image subsetting are the entry points.
