---
name: splatlab
description: Execution guide for splatlab - the gsplat-based pipeline turning an RGB image sequence into a Gaussian splat, collision mesh, segmented objects, and an IsaacSim .usd asset. Use when running, chaining, or debugging any splatlab stage.
---

# splatlab - agent execution guide

Pipeline: RGB images -> Gaussian splat -> (optional segmented objects) -> collision mesh
-> IsaacSim `.usd` asset. Single backend: [gsplat]. Static scenes only; there is no
dynamic-object masking.

Everything runs as `python -m splatlab.cli <command>` from the repo root. There is **no
pip install** of splatlab itself.

## Before running anything

```bash
conda activate splatlab                  # py3.10, torch 2.7.0+cu128, gsplat @ b60e917 (requirements.lock.txt)
```

Rules:
- Run on a GPU node and set `CUDA_VISIBLE_DEVICES`. gsplat is compiled against the CUDA
  toolkit present at install time; keep the same one loaded at run time.
- Never run from a directory that contains a `gsplat/` source checkout: it shadows the
  installed package and `import gsplat` fails.
- Install details, optional extras: `docs/INSTALL.md`. Full prose workflow: `docs/WORKFLOW.md`.

## Stage map

| Stage | Command | Input | Output |
|---|---|---|---|
| Frames | `frames SCENE` | video or `SCENE/input/` | `SCENE/images/` (size-normalized) |
| SfM | `sfm SCENE` | `SCENE/images/` | `SCENE/sparse/0/*.bin` + undistorted `images/`; originals + db in `distorted/` |
| Depth priors (opt) | `depth SCENE` | `SCENE/images/` | `SCENE/mono_depth/<stem>.npy` |
| Features (opt) | `features SCENE` | `SCENE/images/` | `SCENE/clip_features/{dinov2_vits14,sam_clip_features}/` |
| Train | `train SCENE` | `SCENE/{images,sparse}` | `SCENE/recon_<rep>/{ckpts,ply,cfg.yml}` |
| Crop (opt) | `crop CKPT` | a checkpoint | `SCENE/recon_<rep>_crop/ckpts/` |
| Mesh | `mesh RESULT_DIR` | `recon_*/` | `recon_*/mesh/*.obj` |
| Segment | `segment RESULT_DIR` | feature-head model dir | `<out>/objects/<name>.ply` |
| Export | `export SPLAT` | `.pt` (preferred) or `.ply` (+ mesh `.obj`) | `<out_dir>/{name.usd,name.nurec}` |
| View | `view --ckpt CKPT` | checkpoint(s) | viser server on `--port` |

Each stage prints a banner and writes into the scene dir; `<command> --help` is authoritative.

## Canonical run

```bash
export SCENE=/data/my_scene

python -m splatlab.cli frames $SCENE --video capture.mp4 --fps 2
python -m splatlab.cli sfm $SCENE --focal-mm-equiv 24              # iPhone main camera at 1x
python -m splatlab.cli train $SCENE --representation 3dgs        # visual splat
python -m splatlab.cli train $SCENE --representation 2dgs        # geometry for the mesh
python -m splatlab.cli mesh $SCENE/recon_2dgs --method tsdf2dgs --voxel-size 0.05
python -m splatlab.cli export $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt \
    --mesh-obj $SCENE/recon_2dgs/mesh/collision_tsdf2dgs.obj \
    --out $SCENE/myscene/myscene.usd
```

## Provenance (every run is recorded)

`cli.main` appends a `start` and an `end` JSON line per command to
`SCENE/_tools/logs/provenance.jsonl` (scene = first ancestor of the command's target with
`sparse/` or `images/`; outside a scene, `provenance.jsonl` beside the target): argv, cwd,
splatlab version, git commit + dirty flag, exit code, seconds. No host/user names. The
viewer adds `viewer_mesh_region` (source/output ckpt, bbox, opacity range, inverted-box flag)
and `viewer_fill_holes` (box, max perimeter, counts) records, the two interactive steps
that otherwise leave no command line. `export` stamps the record, its effective options
(incl. detected up axis) and the sha256 of every input file into the USD's
`customLayerData["splatlab"]` (JSON string). A provenance write failure warns and never
stops a stage. Code: `splatlab/provenance.py`; tests: `tests/test_provenance.py`.

## Stage options that matter

### frames
`--video PATH` (else reads `SCENE/input/`), `--fps` (default 2.0),
`--scale-factor N` (integer downscale applied **before** SfM, so no train-time `data_factor`),
`--deblur-threshold F` (opt-in blur filtering).
HDR sources (HLG `arib-std-b67` / PQ `smpte2084`, the iPhone default) are detected from
`ffmpeg -i` and tone-mapped to bt709 (hable); without it the HDR curve is baked into the
JPEGs (flat midtones, blown highlights). ffmpeg is `ffmpeg` on PATH, else the static binary
bundled with `imageio_ffmpeg` (that binary has no ffprobe).
`input/` keeps the full-resolution extracted frames; `images/` gets the normalized copies.

### sfm
All through the env's **pycolmap** (4.1.0) - no colmap/glomap modules needed.
Chain: extract_features -> match_sequential/match_exhaustive -> global_mapping (glomap) ->
undistort_images.

`--matcher {sequential,exhaustive}` (sequential = video frames, default; exhaustive = unordered
photos), `--overlap N` (sequential window, default 40, linear not quadratic),
`--no-loop-detection`, `--vocab-tree PATH`, `--focal-mm-equiv MM`, `--camera` (default
`OPENCV`), `--multi-camera` (default: one shared camera for all images), `--no-gpu`.

- **Loop detection is on by default for sequential matching - leave it on.** Without it each
  frame only knows its `overlap` neighbours, the view graph is a band with no global
  constraints, and the mapper hinges the trajectory into misregistered fragments. It needs the faiss vocab tree; the default is the one in
  `~/.cache/colmap/*vocab_tree_faiss*.bin`.
- `--focal-mm-equiv` seeds the focal as `mm / 36 * width` (refinement stays on). COLMAP's own
  guess is `1.2 * max(w, h)`, ~2x too long for an iPhone main camera (24) and 3.3x for the
  ultra-wide (13). The lens is in the MOV's timed metadata, not the container tags:
  `strings -n 8 X.MOV | grep "mm f/"` -> `iPhone 16 Pro back camera 6.765mm f/1.78` = main
  (24mm equiv), `2.22mm f/2.2` = ultra-wide (13mm equiv).
- Every run starts from scratch (database and models are deleted first). A re-run after
  undistortion reads the originals from `distorted/images/`.
- With several disconnected models, the one with the most registered images is undistorted,
  with a warning; unregistered image counts are reported too.
- This pycolmap build has no CUDA: SIFT extraction and matching run on CPU.

### train
`--representation {3dgs,2dgs,sugar}`, `--result-dir`, `--max-steps`
(default 30000; 15000 for sugar), `--data-factor N` (uses `images_<N>/`; splatlab defaults to 1,
unlike gsplat's upstream 4), `--packed` (slower, much lower memory - use on large scenes),
`--no-unnormalize`, `--mono-depth-reg` / `--mono-depth-lambda` (default 0.1) / `--mono-depth-root`,
`--language-features` / `--feature-root`.

Pick the representation:
- **3dgs** - confirmed renderable in IsaacSim (NuRec). Use for the visual splat that ships.
- **2dgs** - cleaner normals/geometry, best collision meshes; may not render in IsaacSim.
  Enables normal + distortion regularizers by default.
- **sugar** - 3dgs + SuGaR surface regularization (7k coarse / 7k-9k opacity binarization /
  9k prune / 15k regularized). Emits a **plain 3dgs state dict**, so `view`/`export` work
  unchanged; feeds `mesh --method sugar`. Incompatible with `--packed` and `--language-features`.

Constraints enforced at runtime: `--mono-depth-reg` is 3dgs-only and rejects
`--language-features`; both `depth` and `features` must have been run first or training exits.

Life-sized splats: training normalizes the world (median camera distance = 1) but saved
checkpoints/plys have the **scale undone** by default, so `mesh --voxel-size 0.05` means 5 cm.
The normalization's rotation is kept on purpose (Z-up for USD; undoing it would require
rotating the SH bands). Every checkpoint records `normalize_transform`,
`unnormalize_transform`, `unnormalized` and is therefore self-describing; mesh extraction moves
cameras into the checkpoint frame automatically.

Checkpoints land at `recon_<rep>/ckpts/ckpt_<step>_rank0.pt`; pick the highest **integer** step
(lexicographic sorting picks the wrong file).

### crop
`crop CKPT [--bbox x0,y0,z0,x1,y1,z1] [--opacity-range lo,hi] [--margin 5.0] [--out-dir] [--scene-dir] [--scale]`.
`--opacity-range` keeps only gaussians with sigmoid(opacity) in [lo, hi] -- the viewer's
opacity keep-range, tested identically and recorded as `opacity_filter` -- so a viewer
mesh-region crop is redone from the CLI with the `crop_bbox` / `opacity_filter` its
checkpoint records (verified tensor for tensor on physics1/hayley1/commerce1).
With no `--bbox` it keeps the camera-path box expanded by `--margin` - the region actually
observed. Writes an ordinary result dir that `mesh`/`export` consume unchanged, and filters all
per-gaussian tensors together (feature-head `language_features` stay aligned), and copies
the `ckpts/` sidecars (`feat_decoder.pt`) so the cropped dir is still segment-able - the
features are useless without the decoder that reads them.

**Crop before meshing whenever you want a fine voxel.** TSDF memory scales as surface area /
voxel^2: 0.5 cm over a 67x45 m capture blew past 40 GB by view 9 of 135; the same voxel over a
15x13 m crop is tractable. Pair with `mesh --max-depth`.

### mesh
`mesh RESULT_DIR --method {tsdf2dgs,depth_tsdf,sugar} --voxel-size 0.05 --max-depth 999`
`[--sdf-trunc-voxels 4.0] [--cluster-to-keep 1000] [--vertices N]` (the first two are also
sliders in the viewer)

`--vertices N` quadric-decimates to N **triangles** (open3d's target is a triangle count;
the flag name predates this). All methods. On the TSDF methods it is off unless given, runs
after `clean_mesh`, and the output is `collision_<method>_decim<N>.obj`, named by what
actually happened -- a mesh already under N keeps the plain name. The distinct name is
deliberate: terrain labels belong to one exact mesh file, so a decimated rerun must never
overwrite the full-res mesh. sugar keeps its own default of 200000. The viewer's
extraction panel passes it through as "Decimate to (tris)" (0 = off) and displays
whichever file the run actually wrote (picked by mtime against the job start, since the
name depends on whether N was exceeded).

**Terrain-painting workflow: decimate at extraction, then paint, then export -- no mesh
processing after painting.** Pick N <= the viewer's triangle budget (400k) so the painted
mesh is displayed 1:1. physics1 reference: `--voxel-size 0.04` (recovered from the old
mesh's grid spacing) gives 1.02M triangles over the 15.9 x 13.8 m meshcrop;
`--vertices 400000` -> 400,000 tris / 232,010 verts in 30 s, verified to load undecimated in
the viewer with the same face order open3d/export read.
- `tsdf2dgs` (default) - median depth + normals -> open3d TSDF -> cluster cleanup. Quality path
  for 2dgs models. Writes `mesh/collision_tsdf2dgs.obj`.
- `depth_tsdf` - expected-depth TSDF, representation-agnostic fallback.
  Writes `mesh/collision_depth_tsdf.obj`.
- `sugar` - level-set sampling + Poisson; extra flags `--surface-level` (0.3), `--poisson-depth`
  (10; 6-8 = less noise), `--vertices` (200k decimation target), `--n-total-points` (10M).
  Writes `mesh/sugar_level*.obj` plus a colored `.ply`.

`--max-depth` is in checkpoint units and bounds both TSDF memory and junk surface; it is
**required in practice on cropped splats**, where removed regions render near-empty depth.

**Thin structures (railings, wires) missing from a TSDF mesh is a truncation problem, not a
resolution problem.** `--sdf-trunc-voxels` (default 4.0) sets the half-width of the band in
which signed values are written; a front face writes its band and the back face writes the
opposite sign, so anything thinner than about twice the band cancels and marching cubes
emits nothing. The band is parameterized in voxels, so shrinking `--voxel-size` shrinks it
too and the two never decouple: at `--voxel-size 0.01` the default band is 4 cm and erases
anything under ~8 cm. Drop the multiplier toward ~1.5 instead; below ~1 voxel rays step over
the band and the surface breaks into holes.

`--cluster-to-keep` (default 1000) is the second thing that removes thin geometry, after
fusion rather than during it: `clean_mesh` keeps only the N largest connected clusters (hard
floor of 50 triangles). Thin geometry that fuses as small fragments gets culled here. Raise
it to tell "never fused" apart from "fused then discarded" - the viewer's "Keep all
clusters" checkbox does exactly that.

Two known limits of the TSDF path for thin geometry: `depth_tsdf` fuses **expected** depth,
which averages across a silhouette (railing in front, background metres behind) into a
phantom surface between them - `tsdf2dgs` uses **median** depth and is far better there, but
wants a 2dgs model. And `integrate_view` still does not mask by rendered alpha (see its
NOTE), which is what would suppress those partial-coverage rays.

### features / depth (preprocess for optional paths)
`depth SCENE [--out-dir] [--model-id depth-anything/Depth-Anything-V2-{Large,Base}-hf] [--overwrite]`
- needs `transformers`; first run downloads ~1.3 GB; use Base on small GPUs.
`features SCENE [--out-dir] [--part-level] [--overwrite]` - MaskCLIP + DINOv2 targets,
skip-if-exists (safe to resume). Needs the lazy extras: `maskclip_onnx` (git pin),
`segment-anything`, `pykdtree`, `einops`, `timm`, `ftfy`, `regex`, `setuptools<81`.
`--part-level` is only for the part-level decoder; the default `SkipFeatDecoder` does not need it.
- **The CLIP pass runs before the DINOv2 pass, on purpose - do not reorder.** With DINOv2 run
  first in the same process, MobileSAMV2's YOLO box proposer corrupts two of MaskCLIP's fp16
  weight tensors on the GPU and every CLIP target comes out NaN (physics1's "transient"
  all-NaN first pass; commerce1's first pass, 2026-10-05). Neither model alone does it. Both
  passes now raise on a non-finite output instead of writing it.
- **Validate targets before training anyway** (every `.npy` finite, non-zero, one per image):
  `<scene>/_tools/train_features.sh` does this; a NaN target trains to PSNR ~5 silently.

### segment (open-vocabulary object cut-out)
Requires a model trained with `--language-features` (needs `ckpts/feat_decoder.pt` and the
per-gaussian `language_features`).

```bash
python -m splatlab.cli segment $SCENE/recon_3dgs_features \
    --text "vase,flowers,plants" --bg-text "tabletop,wooden table" \
    --clip-threshold 0.6 --interactive
```
`--text` (required, comma-separated foreground queries), `--bg-text` (comma-separated background
to reject via a nearest-word argmax filter; empty skips it), `--clip-threshold` (0.6),
`--dbscan-eps` (auto), `--dbscan-neighbours` (20), `--bbox x0,..,z1` (pre-CLIP crop; editable live
under `--interactive`), `--remove-ground` + `--ground-text` + `--ground-level`,
`--rigid-object-name`, `--out-dir` (default `MODEL/objects`), `--interactive` (open3d preview,
re-tune threshold/eps/neighbours; CLIP decode and kNN graph are cached).
Crop with `--bbox` before segmenting large selections - DBSCAN gets expensive past ~500k points.

### export (IsaacSim asset)
```bash
python -m splatlab.cli export CKPT --mesh-obj MESH.obj --out /path/name/name.usd
```
Output directory holds two files that **must travel together**:
`name.usd` (flattened, mesh inlined) and `name.nurec` (gaussians, referenced relatively as
`@./name.nurec@` so it resolves on host and in-container with no rewriting). Point Isaac Lab's
`splat_scene_cfg.py` at the `.usd`.

Flags: `--mesh-obj` (defaults to newest `../mesh/collision_*.obj` beside the splat), `--out`,
`--name`, `--usdz` (reuse gaussians from an existing 3dgrut usdz), `--source-up
{auto,x,y,z,-x,-y,-z}` (auto-detected from the mesh; gsplat is Z-up, raw COLMAP plys usually -Y),
`--auto-level` (off by default; RANSAC ground fit - assumes a dominant flat plane),
`--scale` (default 1.0; uniform scale on the root prim -- where a metric correction goes),
`--root-orient w,x,y,z` / `--root-translate x,y,z` (written as-is onto the root prim's ops,
no matrix round-trip, so values read off an asset reproduce it bit for bit; exclusive with
`--auto-level`),
`--crop {full,percentile,mesh}` + `--crop-percentile` / `--crop-pad` (non-destructive render-time
`omni:nurec:crop`, useful against floaters), `--decimate N`, `--visible-mesh`, `--usda`, `--force`.

Automatic: splat/mesh co-registration (both branches carry the same CONV transform), up-axis
detection, PhysX exact-triangle collider on an invisible mesh prim (no rigid body - scenery).
Still manual: **metric scale** and the `spawns/{obstacle,goal,start}_spawn` cuboids.

**Terrain physics materials** (`export/terrain.py`): `--terrain-labels L.npy
--terrain-materials M.json` (the painter's pair; one without the other is an error) give the
collider per-region physics materials. Layout ("split", one collider per material):

```
/splat_env/mesh/mesh              full mesh, same path/geometry/CONV, invisible, NOT a collider,
                                  primvars:terrain_index (uniform int, one per face)
/splat_env/mesh/terrain/<name>    Mesh: that material's faces (vertex list compacted), same CONV,
                                  CollisionAPI + MeshCollisionAPI "none", bound to materials/<name>,
                                  primvars:source_face (index of each face in mesh/mesh)
/splat_env/materials/<name>       Material: PhysicsMaterialAPI + PhysxMaterialAPI + Shader (OmniPBR)
                                  + PreviewSurface; single parent Scope
```
- **Why split: GPU PhysX (IsaacSim 6.1) silently drops the collision of a multi-material
  triangle mesh** (one Mesh with GeomSubsets binding different physics materials) -- a G1
  fell straight through a scene with the first (subset) layout; CPU PhysX handled it.
  Never put
  per-subset physics materials on a collider again.
- `mesh/mesh` keeps its path and full geometry so raycasters (which want one mesh prim) and
  `terrain_index` lookups are unaffected; it just stops colliding. `--visible-mesh` shows the
  coloured pieces, never the reference.
- Each piece binds its material twice: all-purpose `material:binding` and
  `material:binding:physics`. A physics-only binding shows as "no material" in the IsaacSim
  editor (tested 2026-09-27); this is what the editor writes when assigning by hand.
- Materials: static/dynamic friction, restitution only if the record has it,
  `physxMaterial:frictionCombineMode = multiply` (always; not configurable; applied by name
  -- `GetAppliedSchemas()` will not list PhysxMaterialAPI offline, verify reads the raw
  `apiSchemas` listop), visual `Shader` (OmniPBR, `diffuse_color_constant` = viewer colour
  / 255) + `PreviewSurface` fallback. Only used indices get a material and a piece.
  Embedded resolved JSON (incl. `"layout": "split"`) in
  `/splat_env/materials.splatlab:terrainMaterials`; materials and pieces carry
  `splatlab:terrainIndex`.
- Missing friction -> 1.0 with a warning. Hard errors: half a pair, `--decimate`, face
  count mismatch, `mesh_sha256` mismatch (painter records it on save; older JSONs warn),
  invalid records, open3d unable to read the mesh (no trimesh fallback). Checked before
  the `.nurec` is written.
- `verify`: reference mesh must not collide or carry materialBind subsets; every piece is
  a `none` collider with the reference transform; its triangles equal the reference
  triangles named by `source_face`, which partition all faces exactly once and agree with
  `terrain_index`; both bindings resolve to the same material under `materials/` with
  frictions, multiply and connected shaders. `tests/test_terrain_export.py`.
- physics1 (400k faces -> 6 pieces, 338k in `default`): exported, verify clean, 5 s, 8.7 MB
  usd. **Not yet re-tested on GPU PhysX** with the split layout.

**Asset equality** (`splatlab/export/compare.py`): `compare_assets(a, b)` diffs two
assets exactly -- prims, authored attribute values, relationships, layer data, decompressed
`.nurec` payload -- ignoring only the provenance stamp; `ignore_editor_state=True` also
drops what an IsaacSim editor re-save adds (`/Render`, `cameraSettings`, `omni_layer`,
fallback-valued attributes). It backs the "released assets are regenerable" claim.

Validation runs on every export; re-run standalone with
`export --verify-only ASSET.usd [--reference known-good.usd]`. It checks prim tree, NuRec
attributes, mesh indices, collider schemas, and that the `.nurec` reference is relative and
resolves. It **cannot** confirm rendering - `OmniNuRecFieldAsset` has no usd-core schema, so a
misspelled field validates and renders nothing; that is what `--reference` diffing is for.

This pipeline stops at the `.usd`; load it in IsaacSim 6 / Isaac Lab as a static scene.

### view
`view --type {3dgs,2dgs} --ckpt CKPT [CKPT ...] --port 8080 [--mesh-obj MESH.obj]`.
(`--mesh-obj` is only a preload; meshes can also be picked from disk in the panel.)
Single-GPU only; no local/world frame support.

The **3dgs** viewer carries live per-gaussian filters (`splatlab/view/filters.py`): an
opacity override, an opacity keep-range, and an adjustable bounding box, all rebuilt into a
boolean keep-mask every frame, with a Stats folder reading out total / visible / in-view /
cut-by-opacity / cut-by-box and the box corners, extent and volume. `--mesh-obj` drops a
collision mesh into the scene (visibility, wireframe, opacity) and enables a "Fit to mesh"
button for the box.

- Masking **gathers** the survivors rather than zeroing rejected opacities: a zeroed gaussian
  is still projected and sorted, so it would cost the same and still count as rendered. The
  gather is cached against the filter parameters, which only change on GUI events - orbiting
  never re-gathers, and the opacity override is kept out of that key so its slider is free.
- The box sliders are scaled to the 0.5-99.5 percentile AABB of the means, not the true AABB,
  so a few floaters cannot leave the sliders with no useful travel. The box can be pushed
  past those bounds.
- The opacity **keep range** is a min/max pair tested against the trained (sigmoid) opacity,
  so it spans [0, 1]. The **override** is not a trained value and is capped at 3.0: driving
  it past 1.0 saturates gaussian cores, which makes sparse or faint regions readable.
- Both boxes are **draggable in the scene** (`BoxWidget`): "Drag handles" shows three
  gizmos - one at the center that moves the box, one at each of the min/max corners that
  resizes it. Handles require the box to be both enabled and shown, and the checkbox is
  disabled otherwise: gizmos for a box that is switched off are clutter in the middle of
  the splat, and grabbing one would do nothing visible. Enabling a box reveals its
  wireframe, since otherwise there would be nothing to aim at. Corner handles rather than a size gizmo because they move one face at a
  time, which is what raising just the floor of a terrain region needs. Sliders, gizmos
  and `set()` all funnel through one reentrancy-guarded `_apply`; assigning to a viser
  handle fires its own callback, so without the guard a slider edit bounces off the
  gizmos forever. Scene node names are flat - `/a/b` would make viser parent the gizmos
  to the box and turn their positions relative.
- The handles are driven by **polling** `TransformControlsHandle.update_timestamp` from one
  background thread, not by `on_update`. viser only registers a client in
  `_connected_clients` after its first camera message, and builds a gizmo-drag event by
  looking the client up there; a drag that arrives first (a browser tab reconnecting across
  a viewer restart) raises `KeyError` inside viser *before* the callback list is reached, so
  the box silently stops following the handle. The incoming-message handler does write
  `handle._impl.position` and bump the timestamp before throwing, so polling those is the
  one path the race cannot break. The `KeyError` traceback still appears on stderr - viser
  raises it whether or not a callback is registered - and is harmless noise.
- `Show splat` and the mesh panels' `Show mesh` are independent, so a collision mesh can
  be inspected on its own. With the splat hidden the render fn returns the background and
  skips rasterization entirely.
- the stock **Rendering** folder starts collapsed (`expand_by_default=False`) and the
  **far plane is uncapped** - pass a large value for scenes running to the horizon.
- **Export visible** writes the surviving gaussians as an ordinary checkpoint
  (`<result_dir>_filtered/ckpts/<name>.pt` by default) that `mesh`/`export` consume unchanged.
  It re-reads the source checkpoint, so every per-gaussian tensor - `language_features` on
  feature-head runs included - stays aligned, and carries `ckpts/feat_decoder.pt` across so
  the result stays segment-able (the same goes for the mesh-region crop). Verified on
  physics1: a 319,750/2,212,180 mask round-tripped through `segment`'s own `_load_decoder`
  + `decode_per_gaussian`. The box is recorded as `crop_bbox`, matching
  `crop`. **The opacity override is viewer-only and is never written.**

There is a **second, independent box** for mesh extraction ("Mesh region", green wireframe).
It never changes what is rendered; it only bounds what `mesh` is handed, which is the knob
that decides whether a fine voxel is tractable at all.

What gets extracted is that region **intersected with every active display filter**, with no
opt-out. Extraction fuses what it is shown, so handing it gaussians you filtered off screen
would produce a surface that does not match what you tuned against - the opacity floor in
particular is what keeps floaters out of the fused geometry. The opacity override never
participates: it changes how gaussians are drawn, not which ones exist. The written
checkpoint records the *intersected* box as `crop_bbox` (an inverted display box removes an
interior volume and cannot be expressed as an AABB, so it is left out of that record; the
mask still applies) and the opacity range as `opacity_filter`.

**Mesh extraction from the viewer** (`splatlab/view/meshgen.py`) crops to the region, writes
`<result_dir>_meshcrop/` (checkpoint under `ckpts/` with its original filename, `cfg.yml`
copied across), then **shells out to `python -m splatlab.cli mesh <that dir>`** in a
subprocess. It does not reimplement any part of the stage - the output is the mesh stage,
run the ordinary way, so `mesh/collision_<method>.obj` lands at the same path in the same
open3d-written format and cannot drift from the CLI. Requirements that fall out of this:

- the crop dir **must** sit inside the scene dir (next to `sparse/`): `extract_mesh` derives
  `scene_dir` from `result_dir.parent` and the `mesh` CLI exposes no override.
- the checkpoint keeps its original name so `find_checkpoint`'s highest-integer-step rule
  picks it, and `cfg.yml` is copied so `detect_representation` reads the same answer.
- a subprocess, not a thread: extraction loads its own copy of the splats onto the GPU while
  the viewer still holds one, pins the GPU for minutes, and may be OOM-killed. Isolating it
  keeps the viewer alive and frees the spike on exit.
- **the region bounds the TSDF volume, not the view loop** - every training view is still
  rendered, so extraction time stays roughly linear in image count no matter how small the
  box. The box buys memory and mesh cleanliness, not wall time.
- **the region bounds the gaussians, not the mesh.** TSDF fuses rendered depth, and a
  gaussian just inside the boundary still renders surface outside it; a sparse region
  renders noisy depth on top of that. Measured on physics1: a region with a z floor of 1.13
  produced a mesh reaching z = -0.06. Do not treat the box as a mesh clip plane.
- captures are lopsided, so the percentile AABB center is not where the content is
  (physics1: AABB center [2.3, 6.3, 1.7] vs median gaussian [0.3, 0.0, 0.3]). Shrinking a
  box about the AABB center walks it out of the scene - "Center on content" snaps it back.

Verified end to end on physics1 (3dgs feature-head run, 2.21M gaussians): region crop ->
`splatlab mesh --method depth_tsdf --voxel-size 0.1 --max-depth 10`, exit 0 in 80 s over 785
views, writing `recon_3dgs_features_meshcrop/mesh/collision_depth_tsdf.obj`. The cropped
checkpoint stayed self-describing - the stage logged `cameras rescaled x3.0087 to match the
life-sized checkpoint`, i.e. `unnormalize_transform` survived the crop and `--voxel-size`
still meant real metres. Viewer and extraction together peaked at 3.8 GB on an 8 GB card.

**Loading a mesh off disk** (`splatlab/view/meshview.py`): the Mesh panel lists mesh files
discovered under the result dir and the scene dir beside it (`mesh/`, `objects/`, one level
down; not a full walk - scene dirs also hold thousands of images), plus a free-text path.
The file is read **server-side** from that path; there is no upload widget, so nothing is
pushed up from the browser. `MeshView.show_file` is the **single entry point** for putting a
mesh on screen -- the Load button and a finished extraction both go through it, so whatever
is displayed always answers to the panel's show / wireframe / opacity controls. Adding a
scene node directly would leave a mesh nothing can hide. The display geometry still has to reach the client over the
websocket - viser exposes no hook for serving arbitrary files from its HTTP server, and
every scene node is a websocket message (zstd-compressed in transit) - so loading decimates
to a triangle budget first. That bounds the payload only; the file on disk is never touched.

**Terrain painting** (`splatlab/view/terrain_paint.py`, "Terrain painting" folder):
assigns a terrain index (0 = unassigned, 1-16 = terrain types) to every face of the mesh
the Mesh panel has loaded; the index will later select a physics material. `MeshView`
calls `TerrainPainter.attach` after every load via its `on_load` list.

- Labels live on the **source** faces, in OBJ `f`-line order (`read_mesh` loads with
  `process=False`; verified geometrically identical, face for face, to open3d's read, which is
  what export uses). The browser gets the decimated copy; each display face shows the label of
  the nearest source face (KD-tree on centroids). Selection never uses the display copy.
- "Drag to paint" registers a no-modifier `on_rect_select` only while on -- viser locks
  the camera for every left drag while one is registered, so leaving it on makes the
  scene un-orbitable. The rect is tested against every projected triangle with a
  separating-axis test (a triangle larger than the box still counts); faces with a vertex
  behind the near plane are skipped. "Visible faces only" adds an open3d raycast to each
  face centroid and drops occluded faces; it is off by default, so a box paints through hills.
- One-step undo: the buffer holds exactly the faces the last paint changed and their
  previous indices. A paint that changes nothing leaves the buffer alone.
- Display is one `add_mesh_simple` node per index; a paint re-sends only the indices it
  touched. "Show labels" and the Mesh panel's "Show mesh" are fully independent (they
  used to be coupled -- labels on hid the mesh, labels off re-showed it -- which made the
  plain mesh impossible to keep hidden). With both on the surfaces z-fight; the plain
  mesh in wireframe is a useful overlay.
- "Name" gives the selected index a text label (blank = default). "Save labels" writes two
  files beside the mesh: `<mesh stem>.terrain_labels.npy` (int16, one index per face, OBJ
  face order) and `<mesh stem>.terrain_materials.json`, the table the IsaacSim USD step is
  meant to read directly:
  `{"format": "splatlab-terrain-materials", "version": 1, "mesh", "face_labels", "n_faces",
  "materials": {"<index>": {"name", "color", "static_friction", "dynamic_friction",
  "restitution", ...}}}`. File names are relative to the JSON's directory. The viewer edits
  `name` and, through "Friction (mu)", `static_friction` + `dynamic_friction` together
  (one combined value; blank clears both; must be finite and >= 0). A hand-edited record
  whose two frictions differ shows as `static / dynamic`, and re-displaying it is never
  parsed back as an edit -- only typing a new number overwrites both. Every other field
  (`restitution`, `notes`, anything added later) is carried through untouched. Caveat: the
  viewer saves its in-memory table, so a JSON edited on disk while the mesh is loaded is
  overwritten by the next Save -- reload the mesh first. Each index in use gets a record on save (default name
  `terrain_<index>`, 0 = `unassigned`, colour from `PALETTE`); physics fields are never
  invented. A record's `color` overrides the palette for display. Material edits are not undoable.
- Both files are optional and neither can block the mesh load. Missing -> empty (all faces
  0, default names). Unparseable, wrong `format`, wrong `n_faces`, wrong-length or
  out-of-range npy -> that file is ignored and the status line says why. Inside a usable
  JSON, a bad record or a bad `name`/`color` is dropped with a warning and the rest loads.
  A file that existed but could not be read is **renamed to `.bak` (then `.bak1`, ...) on
  the next save**, never overwritten. `MeshView` also isolates `on_load` listeners, so a
  painter failure leaves the mesh on screen.
- physics1 `recon_3dgs_features_meshcrop/mesh/collision_depth_tsdf.terrain_materials.json`
  (hand-written 2026-09-27): 0 default mu 10 (stands in for no-slip), 1 pavement 1.0,
  2 grass 0.3, 3 dirt 0.5, 4 mulch 0.3, 5 packed_earth 0.8, restitution 0 throughout. Index
  2 is grass and 3 is dirt because that is what was painted on screen (palette: 2 green,
  3 yellow). Loading another mesh
  with unsaved labels discards them (printed as `[x]`).
- physics1 depth_tsdf (1.02M faces): load+attach ~11 s warm (7 s of it is the existing
  display decimation), a paint ~0.3 s, a visible-only paint ~0.6 s, an undo 0.04 s.
- Only meshes loaded through the Mesh panel are paintable, not the `--mesh-obj` preload.
- **"Import labels + mu"** seeds a new scene with another's label table: per index it
  copies `name`, `static_friction`, `dynamic_friction` (and `restitution` if present) from
  either a `<stem>.terrain_materials.json` or a terrain appearance map `<stem>.terrain_appearance.json`
  (records keyed by name, carrying `index`; its `params.exclude` drops `default` /
  `unassigned`, so index 0 does not come across from it). Face labels and colours never
  transfer -- they belong to the other mesh -- and indices the file omits are untouched.
  The dropdown lists `<scenes>/*/recon_*/mesh/` tables beside the loaded scene; "Import
  path" overrides it. Marks the table unsaved; nothing hits disk until Save labels.
- **Hole filling** ("Hole filling" subfolder; geometry in `splatlab/mesh/holes.py`, pure
  numpy, `tests/test_holes.py`). A hole is a closed loop of boundary edges. Only loops
  lying **entirely** inside the orange box are filled; a loop crossing the box edge is
  skipped, never half-filled, and "Max perimeter" (default 2.0, checkpoint units) skips
  big ones -- it is also what keeps the mesh's own outer rim from being filled when the
  box covers everything. "Find holes" previews: white = will fill, red = crosses the
  edge, orange = over the limit. Patches are ear-clipped on the loop's best-fit plane
  (largest-min-angle ear first, so straight rim runs never leave a collinear last
  triangle), falling back to a fan around one new centroid vertex for holes too curved
  to project (~11% of hayley1's). Winding is reversed from the rim so patches match
  their neighbours.
  - **Append-only**: original vertices and faces keep their indices and order, so every
    existing label stays valid; new faces get **label 0**. Writes a new
    `<stem>_filled.obj` (`_filled2`, ... -- never an existing file), reads it back with
    both open3d and the painter's reader and checks it face for face (deleting it on a
    mismatch), saves its labels + table (in-memory state, unsaved edits included), and
    loads it. The source mesh and its files are never touched.
  - Find and fill both use the open3d read of the mesh (what export reads): the
    painter's trimesh read numbers vertices differently where two holes share a vertex,
    which split bow-tie loops differently (1,348 previewed vs 1,350 filled before this).
  - hayley1 600k mesh, 8 x 8 m box, perimeter 2.0: 1,350 holes, +9,915 faces, 9 s; the
    export of the result verified clean with every non-zero label count unchanged.

**Not implemented:** filtering *by* feature content. `language_features` are carried through
masks and crops, but nothing in the viewer scores them - there is no CLIP-similarity filter.
`GaussianFilters.mesh_keep_mask`/`apply` are where an extra mask term would go.

The **2dgs** viewer (`simple_viewer_2dgs.py` / `gsplat_viewer_2dgs.py`) does not have any of
this yet - it is still the stock gsplat panel. `filters.py` is representation-agnostic, so
wiring it in is the same three calls the 3dgs pair makes.

## Verification

- Training path sanity check: the Mip-NeRF360 `garden` reference run in
  `docs/SANITY_CHECK_GARDEN.md` (the public Mip-NeRF360 release, no preprocessing needed).
  Pass criterion: ~26 PSNR at 30k (25.5-26.5); below ~24, or no climb from the 7k checkpoint,
  means a regression.
- `pytest` (~10 s, CPU): `test_cli_contract.py` replays recorded scene command lines
  and pins every stage kwarg (defaults included) -- update it deliberately,
  never to make a failure go away; `test_nurec_golden.py` pins the NuRec byte layout
  against 3dgrut output (in-repo 512-gaussian fixture); `test_unnormalize.py`,
  `test_terrain_export.py`, `test_compare.py`, `test_crop.py`, `test_holes.py`,
  `test_provenance.py`.

## Current status

- Working: frames, sfm, deblur, 3dgs/2dgs/sugar training, mono-depth regularization, TSDF and
  SuGaR meshing, crop, NuRec USD export + validation.
- Language features -> segmentation: working end to end - `features` ->
  `train --language-features` -> `segment`. Record any newly needed dep in `environment.yml`.
- Not implemented: automatic metric scale recovery (set it with `export --scale`), mesh-bound SuGaR
  refinement, spawn-zone authoring.

## Extension points (do not patch vendored gsplat)

- New loss term: `@register_loss("name")` in `splatlab/train/losses.py`. It is summed every step
  via `apply_extra_losses`; return `(None, {})` to be inactive. The vendored trainers stay untouched.
- New mesh method: `@register_mesh("name")` in `splatlab/mesh/`; it appears under
  `mesh --method name` automatically.
- Feature-head knobs (`language_feature_dim`, `feature_lr`, `decoder_lr`, `distill_lambda`,
  `dino_lambda`, `update_{features,decoder}_until_iter`) are attached as cfg instance attributes,
  not `Config` dataclass fields - see `FEATURE_CFG_KEYS` in `splatlab/train/trainer.py`.
- Large scenes: `--packed` plus COLMAP image subsetting.

## Scene directory layout (FIXED NAMES - scripts depend on these)

**Never put the scene name into a directory name.** Every directory inside a scene must be
identical across scenes so that scripts, globs and downstream tooling work on any scene
without per-scene special-casing. Write `SCENE/asset/`, never `SCENE/<scene>_asset/`.

```
SCENE/
  input/                  raw extracted frames (pre-normalization)
  images/                 the training images (undistorted after sfm)
  distorted/              sfm working dir: database.db, sparse/0 (distorted camera),
                          images/ (the originals undistortion replaced)
  sparse/0/               the COLMAP model train/mesh read
  mono_depth/             depth priors           (optional)
  clip_features/          dinov2_vits14/ + sam_clip_features/   (optional)
  recon_<rep>/            one per representation: 3dgs, 2dgs, sugar
      ckpts/              ckpt_<step>_rank0.pt (+ feat_decoder.pt on feature runs)
      mesh/               collision_<method>.obj
  recon_<rep>_crop/       what `crop` writes
  asset/                  the IsaacSim asset -- ALWAYS literally "asset"
  _tools/                 per-scene scripts + logs/
```

Rules:
- **Directory names are scene-independent. File names inside `asset/` are not** -
  `asset/<scene>.usd` + `asset/<scene>.nurec` is correct and deliberate: assets get collected
  into shared directories (e.g. a `splat_collection/`), where three scenes all producing
  `asset.usd` would collide. The folder is addressable by glob; the files stay identifiable.
- Suffix variants encode the **method or stage**, never the scene: `recon_3dgs_features`,
  `recon_3dgs_features_meshcrop`, `sparse_seq40_loop` are all fine.
- `export --out SCENE/asset/<scene>.usd` - the exporter creates the directory; `--name`
  sets the stem (defaults to the scene dir name, which is usually what you want).
- The `.usd` and `.nurec` must travel together; the reference is relative (`./<scene>.nurec`),
  so renaming or moving the **folder** is safe, and re-verification confirms it.

## Conventions for agents working here

- No emojis or non-ASCII glyphs in code, comments, logs, or committed files; use `->`, `[ok]`, `[x]`.
- Never touch `.git` directly; warn and confirm before any destructive git action.
- Heavy deps (torch/gsplat/open3d) are imported lazily per-command - keep it that way so
  `frames`/`sfm` run without a GPU stack.
- Fixed directory names, per the layout above. No scene names in directory names, ever.
