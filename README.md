# splatlab

From a phone video of a real place to a physics-ready IsaacSim environment:

```
video -> frames -> SfM (pycolmap) -> Gaussian splat (gsplat) -> collision mesh (TSDF / SuGaR)
      -> per-face terrain materials (friction) -> IsaacSim .usd + .nurec (NuRec gaussians)
```

splatlab is a single pipeline to create simulation-ready gaussian splatting environments.

- one gsplat backend for 3DGS, 2DGS and SuGaR training (plus an optional language-feature
  head for open-vocabulary segmentation)
- TSDF and SuGaR mesh extraction, region cropping, quadric decimation, hole filling
- an interactive viewer: live gaussian filters, mesh-region cropping, mesh extraction,
  and a **terrain painter** that assigns a physics material to every mesh face
- export to a self-contained IsaacSim asset: NuRec gaussians co-registered with an
  invisible PhysX triangle-mesh collider, one collider per terrain material

Static scenes only. Splats are in reconstruction units; metric scale is set at export
(`--scale`).

## Install

See [docs/INSTALL.md](docs/INSTALL.md). In short: a Python 3.10 conda env, torch 2.7 for
your CUDA, then `pip install -r requirements.lock.txt` (exact, tested
versions) and the 3dgrut export shim.

## Quickstart

```bash
export SCENE=/data/my_scene
python -m splatlab.cli frames $SCENE --video capture.mov --fps 3 --scale-factor 2
python -m splatlab.cli sfm    $SCENE --focal-mm-equiv 24
python -m splatlab.cli train  $SCENE --representation 3dgs
python -m splatlab.cli crop   $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt --bbox=x0,y0,z0,x1,y1,z1
python -m splatlab.cli mesh   $SCENE/recon_3dgs_crop --method depth_tsdf --voxel-size 0.04 \
                              --max-depth 10 --vertices 400000  # generate a mesh headlessly, or:
python -m splatlab.cli view   --ckpt $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt   # filter out gaussians, paint terrain, crop, 
python -m splatlab.cli export $SCENE/recon_3dgs/ckpts/ckpt_29999_rank0.pt \
    --mesh-obj M.obj --terrain-labels M.terrain_labels.npy \
    --terrain-materials M.terrain_materials.json --out $SCENE/asset/my_scene.usd
```

`python -m splatlab.cli <command> --help` is authoritative. The full walkthrough is
[docs/WORKFLOW.md](docs/WORKFLOW.md); [AGENTS.md](AGENTS.md) is the detailed reference for
every stage option and design decision.

## Layout

```
splatlab/
  cli.py          python -m splatlab.cli {frames,sfm,depth,features,train,crop,mesh,segment,export,view}
  provenance.py   per-scene run log + USD provenance stamp
  preprocess/     frames (HDR tone-mapping), sfm (pycolmap + glomap), depth priors, feature targets
  train/          gsplat 3dgs/2dgs/sugar trainers (vendored from gsplat examples) + loss registry
  mesh/           mesh-method registry: tsdf2dgs, depth_tsdf, sugar; hole filling
  segment/        open-vocabulary segmentation (language-feature head)
  export/         NuRec + USD assembly, terrain materials, verify, compare
  view/           viser viewer: filters, mesh region, mesh panel, terrain painter
  utils/          crop, transforms, ply io
tests/            pytest (CPU; `-m gpu` marks GPU-only tests)
thirdparty/       3dgrut submodule + shim (NuRec schema only)
docs/             INSTALL, WORKFLOW, SANITY_CHECK_GARDEN
```

## Third-party code

- `splatlab/train/gsplat_training/` adapts the example trainers, datasets and viewer of
  [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0).
- `thirdparty/3dgrut` is [NVIDIA 3dgrut](https://github.com/nv-tlabs/3dgrut) (Apache-2.0),
  used only for the NuRec export schema.
- MaskCLIP, MobileSAMV2, DINOv2 and Depth-Anything-V2 are downloaded at first use under
  their own licences.


### Acknowledgements

Thanks to the authors of [gsplat](https://github.com/nerfstudio-project/gsplat), [feature_splatting](https://github.com/vuer-ai/feature-splatting), [2DGS](https://github.com/hbb1/2d-gaussian-splatting), [SuGaR](https://github.com/Anttwo/SuGaR) and [3DGS](https://github.com/graphdeco-inria/gaussian-splatting)! Check their code out!

Research funded by the NVIDIA Academic Grant Program.
