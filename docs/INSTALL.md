# Installing splatlab

splatlab runs from the source tree inside a conda env (`python -m splatlab.cli ...`);
it is not pip-installed itself. Tested on Linux, Python 3.10, CUDA 12.8, torch 2.7.0,
NVIDIA Ada and Blackwell GPUs.

## 1. Clone

```bash
git clone <this repo> splatlab && cd splatlab
git submodule update --init thirdparty/3dgrut      # NuRec export schema; no nested submodules needed
```

## 2. Environment

You need a CUDA toolkit (`nvcc`) matching the torch wheel, because gsplat and fused-ssim
compile CUDA extensions at install time.

```bash
conda create -n splatlab python=3.10 pip -y
conda activate splatlab
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.lock.txt --no-build-isolation   # exact, tested versions
pip install -e thirdparty                                   # threedgrut export shim
```

`requirements.lock.txt` pins every package, including gsplat at the upstream commit
`b60e917` (v1.5.3 + 7 commits). `requirements.txt` /
`environment.yml` are the loose, unpinned equivalents for new work.

Keep every CUDA-compiled package (torch, gsplat, fused-ssim) on the same CUDA version.

## 3. Check

```bash
python -c "import gsplat, torch; print('gsplat', gsplat.__version__, 'cuda', torch.version.cuda)"
python -c "import threedgrut.export.nurec_templates; print('3dgrut shim ok')"
python -m splatlab.cli --help
pytest                                       # ~10 s, CPU
```

## 4. Data the stages download or need

| Needed by | What | Where |
|---|---|---|
| `sfm` (loop detection, on by default) | COLMAP faiss vocab tree `vocab_tree_faiss_flickr100K_words256K.bin`, sha256 `96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc` | `~/.cache/colmap/` (any `*vocab_tree_faiss*.bin`), or `--vocab-tree PATH`. Download it from the COLMAP releases. |
| `frames` | ffmpeg | `ffmpeg` on PATH, else the binary bundled with `imageio-ffmpeg` (no ffprobe) |
| `depth` | Depth-Anything-V2 (~1.3 GB Large; `--model-id ...-Base-hf` on small GPUs) | Hugging Face cache (`HF_HOME`) |
| `features` | MaskCLIP (pip, pinned), MobileSAMV2 + DINOv2 via `torch.hub` | `TORCH_HOME` / `~/.cache/torch` |

On nodes without outbound network, prime these caches on a node that has it.

SfM runs on CPU (the pycolmap wheel has no CUDA); expect ~50 min for ~1,400 frames.

## Downstream: IsaacSim

The pipeline stops at the `.usd` + `.nurec` pair. Load it in IsaacSim 6.x / Isaac Lab as a
static scene (the `.usd` references the `.nurec` relatively, so keep them together).
