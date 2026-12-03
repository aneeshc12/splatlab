# Sanity check: 3DGS on the `garden` scene

A known-good reference run for verifying that the **full 3DGS training path works**
(parser -> gsplat rasterization -> optimization -> eval). If a future change keeps this
PSNR in the same ballpark, the recon pipeline is healthy; a large drop (or a crash) means
something regressed.

## Why garden
`garden` is the standard Mip-NeRF360 benchmark scene. Its public release
(`360_v2.zip`, scene `garden`) ships everything the trainer needs, so this test needs
**no preprocessing and no SfM** (`$GARDEN` below is the unpacked scene):

- `images/` -- 185 frames, all uniform `5187x3361` (`.JPG`)
- `images_2/`, `images_4/`, `images_8/` -- prebuilt downscales (only used with `--data-factor N`)
- `sparse/0/{cameras,images,points3D}.bin` -- canonical full-res COLMAP model (fx ~= 3845)

## Command (default = full resolution, no downscaling)
```
python -m splatlab.cli train --representation 3dgs --data-factor 1 \
  --result-dir $GARDEN/recon_3dgs_no_lang $GARDEN
```
`--data-factor 1` reads `images/` as-is (no resize). NOTE: omit the flag and it still
defaults to 1 in our CLI -- but gsplat's upstream `Config` default is `data_factor=4`, so
do not rely on the gsplat default; we override it.

## Expected results (reference run)
gsplat evaluates on the held-out split at steps 7000 and 30000.

| Step  | PSNR   | SSIM   | LPIPS  | num_GS     |
|-------|--------|--------|--------|------------|
| 7000  | 24.833 | 0.7286 | 0.425  | 3,404,797  |
| 30000 | 26.115 | 0.7860 | 0.270  | 5,372,761  |

- Initial GS (from COLMAP points): 138,766.
- **Pass criterion:** final (30k) PSNR ~= 26 (roughly 25.5-26.5). Anything < ~24 at 30k,
  or a PSNR that does not climb from the 7k checkpoint, indicates a regression. A crash or
  immediate exit means the parser / rasterization / loss path is broken.

## Runtime / hardware (reference)
- GPU: NVIDIA RTX 6000 Ada (49 GB). Peak mem ~8.5 GB at 30k.
- Speed: ~9.2 it/s at full res; total ~3937 s (~66 min) for 30k steps.
- For a *faster* smoke test use `--data-factor 4` (consumes `images_4/`; ~119 it/s, a few
  minutes). PSNR is not directly comparable across resolutions -- only compare runs at the
  same `--data-factor`.

## Outputs
Under `recon_3dgs_no_lang/`:
- `ckpts/ckpt_6999_rank0.pt`, `ckpts/ckpt_29999_rank0.pt` -- the trained models (the usable artifact)
- `renders/val_step29999_*.png` -- eval renders for visual spot-check
- `stats/`, `tb/`, `cfg.yml` -- metrics, tensorboard, resolved config
- `ply/` -- empty here (3DGS .ply export only fires at configured save steps); use the ckpt

## Notes
- Trajectory-video rendering is disabled (`disable_video=True`) so the run does not hit the
  scipy `splprep` crash; that is unrelated to recon quality.
- This run last verified 2026-06-28 (torch 2.7.0, CUDA 12.6 at the time). Re-run it after
  any change to `splatlab/train/` or a gsplat bump.
