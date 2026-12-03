"""Per-image CLIP + DINO feature-target generation for language-feature distillation.

Port of feature-splatting-inria's ``compute_obj_part_feature.py``. For every training image
we compute the dense supervision targets the splat's distilled feature head is trained
against (see :mod:`splatlab.train.gsplat_training.train_2dgs_with_features` and
:mod:`splatlab.segment`):

- **DINOv2** patch features (384-D) -> ``<root>/dinov2_vits14/<name>.npy`` (CHW).
- **Object-level CLIP** features (768-D), MobileSAMV2 masks aggregating a MaskCLIP dense map
  -> ``<root>/sam_clip_features/<name>.npy`` (CHW).
- (optional, ``part_level=True``) **Part-level CLIP** features (768-D) from per-box crops
  -> ``<root>/part_level_features/<name>.npy`` (CHW).

The default dual-head decoder (``SkipFeatDecoder``, ``part_level=False``) only needs the
first two, so the part-level branch is skipped unless requested.

Heavy deps install lazily (see docs/INSTALL.md): ``maskclip_onnx`` (git), ``segment-anything``,
plus MobileSAMV2 / DINOv2 pulled via ``torch.hub``. Kept out of the default reconstruction
flow; only needed when training with ``--language-features``.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any, Generator, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..console import info, ok, stage, warn

# Rate-limit workaround (https://github.com/pytorch/pytorch/issues/61755#issuecomment-885801511)
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def _is_valid_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS and path.is_file()


def _resize_image(img, longest_edge: int):
    """Resize a PIL image so its longest edge equals `longest_edge` (bilinear)."""
    from PIL import Image

    width, height = img.size
    ratio = longest_edge / (width if width > height else height)
    return img.resize((int(width * ratio), int(height * ratio)), Image.BILINEAR)


def _interpolate_to_patch_size(img_bchw, patch_size: int):
    """Crop-interpolate an image so H and W are multiples of `patch_size`."""
    _, _, H, W = img_bchw.shape
    target_H = H // patch_size * patch_size
    target_W = W // patch_size * patch_size
    img_bchw = F.interpolate(img_bchw, size=(target_H, target_W))
    return img_bchw, target_H, target_W


def _batch_iterator(batch_size: int, *args) -> Generator[List[Any], None, None]:
    assert len(args) > 0 and all(len(a) == len(args[0]) for a in args), (
        "Batched iteration must have inputs of all the same size."
    )
    n = len(args[0]) // batch_size + int(len(args[0]) % batch_size != 0)
    for b in range(n):
        yield [arg[b * batch_size : (b + 1) * batch_size] for arg in args]


class MaskCLIPFeaturizer(nn.Module):
    """MaskCLIP (ViT-L/14@336px) dense patch encoder -> [B, 768, patch_h, patch_w]."""

    def __init__(self):
        super().__init__()
        import maskclip_onnx

        cache = os.getenv("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch"))
        self.model, self.preprocess = maskclip_onnx.clip.load("ViT-L/14@336px", download_root=cache)
        self.model.eval()
        self.patch_size = self.model.visual.patch_size

    def forward(self, img):
        b, _, h, w = img.shape
        patch_h, patch_w = h // self.patch_size, w // self.patch_size
        features = self.model.get_patch_encodings(img).to(torch.float32)
        return features.reshape(b, patch_h, patch_w, -1).permute(0, 3, 1, 2)


def _discover_images(scene_dir: Path) -> List[Path]:
    image_dir = scene_dir / "images"
    if not image_dir.is_dir():
        image_dir = scene_dir / "color"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"No image directory (images/ or color/) under {scene_dir}")
    paths = sorted(p for p in image_dir.iterdir() if _is_valid_image(p))
    if not paths:
        raise FileNotFoundError(f"No valid images ({', '.join(IMAGE_EXTS)}) in {image_dir}")
    return paths


def _dino_targets(image_paths, dino_dir, dino_resolution, device, todo):
    """Write DINOv2 patch-feature maps [384, h, w] for images whose target is missing."""
    import torchvision.transforms as T
    from PIL import Image
    from tqdm import tqdm

    dino_transform = T.Compose([T.ToTensor(), T.Normalize(mean=[0.5], std=[0.5])])
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
    try:
        for path in tqdm(todo, desc="DINOv2 targets"):
            image = _resize_image(Image.open(path), dino_resolution)
            image = dino_transform(image)[:3].unsqueeze(0)
            image, target_H, target_W = _interpolate_to_patch_size(image, dinov2.patch_size)
            with torch.no_grad():
                feats = dinov2.forward_features(image.to(device))["x_norm_patchtokens"][0]
            if not torch.isfinite(feats).all():
                raise SystemExit(f"DINOv2 output is non-finite on {path.name}; not writing it.")
            feats = feats.cpu().numpy().reshape(
                target_H // dinov2.patch_size, target_W // dinov2.patch_size, -1
            ).transpose(2, 0, 1)
            np.save(dino_dir / (path.stem + ".npy"), feats)
    finally:
        del dinov2
        gc.collect()
        torch.cuda.empty_cache()


def compute_feature_targets(
    scene_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    part_level: bool = False,
    sam_size: int = 1024,
    obj_feat_res: int = 100,
    part_feat_res: int = 400,
    final_feat_res: int = 64,
    dino_resolution: int = 800,
    part_resolution: int = 224,
    part_batch_size: int = 32,
    mobilesamv2_encoder_name: str = "mobilesamv2_efficientvit_l2",
    overwrite: bool = False,
) -> Path:
    """Compute distillation targets for ``SCENE/{images,color}`` under ``<root>`` subdirs.

    Writes ``dinov2_vits14/`` and ``sam_clip_features/`` (+ ``part_level_features/`` when
    ``part_level``). Images whose targets already exist are skipped unless ``overwrite``.
    Returns the feature root (default ``SCENE/clip_features``).
    """
    scene_dir = Path(scene_dir)
    root = Path(out_dir) if out_dir else scene_dir / "clip_features"
    dino_dir = root / "dinov2_vits14"
    obj_dir = root / "sam_clip_features"
    part_dir = root / "part_level_features"
    for d in (dino_dir, obj_dir) + ((part_dir,) if part_level else ()):
        d.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with stage("Feature targets", "MobileSAMV2 masks -> MaskCLIP + DINOv2 per-image embeddings"):
        image_paths = _discover_images(scene_dir)
        info(f"Found {len(image_paths)} images; feature root {root}")

        def _needs(path: Path) -> bool:
            needed = [dino_dir / (path.stem + ".npy"), obj_dir / (path.stem + ".npy")]
            if part_level:
                needed.append(part_dir / (path.stem + ".npy"))
            return overwrite or any(not p.exists() for p in needed)

        # --- CLIP pass (MobileSAMV2 + MaskCLIP), only images missing a CLIP target ---
        clip_todo = [p for p in image_paths if _needs(p) and (
            overwrite or not (obj_dir / (p.stem + ".npy")).exists()
            or (part_level and not (part_dir / (p.stem + ".npy")).exists())
        )]
        if clip_todo:
            _clip_targets(clip_todo, obj_dir, part_dir, part_level, device, sam_size,
                          obj_feat_res, part_feat_res, final_feat_res, part_resolution,
                          part_batch_size, mobilesamv2_encoder_name)
        else:
            ok("CLIP targets already cached")

        # --- DINOv2 pass (only images missing the DINO target) ---
        # AFTER the CLIP pass, deliberately. With DINOv2 run first in the same process,
        # MobileSAMV2's YOLO box proposer corrupts two of MaskCLIP's fp16 weight tensors
        # (visual.conv1, resblocks.2.mlp.c_fc) on the GPU, and every CLIP target after it
        # comes out NaN. Reproduced on an RTX PRO 6000 Blackwell by probing MaskCLIP
        # on a fixed input after each step: clean until the first YOLO call, then 100% NaN
        # -- and clean at every step when DINOv2 had not run. Neither model alone does it,
        # which points at a stray out-of-bounds write landing on whatever the allocator
        # put there. This is what physics1's "transient" all-NaN first pass was.
        dino_todo = [p for p in image_paths if overwrite or not (dino_dir / (p.stem + ".npy")).exists()]
        if dino_todo:
            _dino_targets(image_paths, dino_dir, dino_resolution, device, dino_todo)
        else:
            ok("DINOv2 targets already cached")
        return root


def _clip_targets(clip_todo, obj_dir, part_dir, part_level, device, sam_size,
                  obj_feat_res, part_feat_res, final_feat_res, part_resolution,
                  part_batch_size, mobilesamv2_encoder_name):
    """MobileSAMV2 masks -> mask-averaged MaskCLIP features, for images missing a target."""
    import cv2
    import torchvision.transforms as T
    from PIL import Image
    from tqdm import tqdm

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    raw_transform = T.Compose([T.ToTensor(), norm])
    part_transform = T.Compose([T.Resize((part_resolution, part_resolution)), T.ToTensor(), norm])
    yolo_iou, yolo_conf = 0.9, 0.4

    clip_model = MaskCLIPFeaturizer().to(device).eval()
    mobilesamv2, ObjAwareModel, predictor = torch.hub.load(
        "RogerQi/MobileSAMV2", mobilesamv2_encoder_name
    )
    mobilesamv2.to(device).eval()

    for path in tqdm(clip_todo, desc="CLIP targets"):
        image = cv2.imread(str(path))
        if max(image.shape[:2]) > sam_size:
            if image.shape[0] > image.shape[1]:
                image = cv2.resize(image, (int(sam_size * image.shape[1] / image.shape[0]), sam_size))
            else:
                image = cv2.resize(image, (sam_size, int(sam_size * image.shape[0] / image.shape[1])))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raw_H, raw_W = image.shape[:2]

        object_W, object_H = obj_feat_res, raw_H * obj_feat_res // raw_W
        final_W, final_H = final_feat_res, raw_H * final_feat_res // raw_W

        # ===== MobileSAMV2 class-agnostic masks =====
        obj_results = ObjAwareModel(
            image, device=device, imgsz=sam_size, conf=yolo_conf, iou=yolo_iou, verbose=False
        )
        predictor.set_image(image)
        input_boxes1 = obj_results[0].boxes.xyxy
        input_boxes = predictor.transform.apply_boxes(
            input_boxes1.cpu().numpy(), predictor.original_size
        )
        input_boxes = torch.from_numpy(input_boxes).to(device)
        sam_mask = []
        image_embedding = torch.repeat_interleave(predictor.features, 320, dim=0)
        prompt_embedding = torch.repeat_interleave(
            mobilesamv2.prompt_encoder.get_dense_pe(), 320, dim=0
        )
        for (boxes,) in _batch_iterator(320, input_boxes):
            with torch.no_grad():
                ie = image_embedding[: boxes.shape[0]]
                pe = prompt_embedding[: boxes.shape[0]]
                sparse_emb, dense_emb = mobilesamv2.prompt_encoder(points=None, boxes=boxes, masks=None)
                low_res_masks, _ = mobilesamv2.mask_decoder(
                    image_embeddings=ie,
                    image_pe=pe,
                    sparse_prompt_embeddings=sparse_emb,
                    dense_prompt_embeddings=dense_emb,
                    multimask_output=False,
                    simple_type=True,
                )
                low_res_masks = predictor.model.postprocess_masks(
                    low_res_masks, predictor.input_size, predictor.original_size
                )
                sam_mask.append(((low_res_masks > mobilesamv2.mask_threshold) * 1.0).squeeze(1))
        sam_mask = torch.cat(sam_mask)

        # ===== Object-level CLIP feature (SAM-mask mean-aggregated MaskCLIP) =====
        whole_feat = clip_model(raw_transform(Image.fromarray(image))[None].to(device))[0]
        if not torch.isfinite(whole_feat).all():
            raise SystemExit(
                f"MaskCLIP output is non-finite on {path.name}: its weights were corrupted "
                f"on the GPU (see the DINOv2 ordering note in compute_feature_targets). "
                f"Not writing garbage targets.")
        clip_dim = whole_feat.shape[0]
        resized_clip = F.interpolate(
            whole_feat[None].float(), size=(object_H, object_W), mode="bilinear", align_corners=False
        )
        resized_mask = F.interpolate(
            sam_mask.unsqueeze(1).float(), size=(object_H, object_W), mode="nearest"
        ).bool()

        agg = torch.zeros((clip_dim, object_H, object_W), dtype=torch.float, device=device)
        cnt = torch.zeros((object_H, object_W), dtype=torch.int, device=device)
        for m in range(resized_mask.shape[0]):
            mask_feat = resized_clip[0, :, resized_mask[m, 0]].mean(dim=1)
            agg[:, resized_mask[m, 0]] += mask_feat[:, None]
            cnt[resized_mask[m, 0]] += 1
        agg = agg / (cnt[None] + 1e-6)
        agg = F.interpolate(agg[None], (final_H, final_W), mode="bilinear", align_corners=False)[0]
        np.save(obj_dir / (path.stem + ".npy"), agg.cpu().detach().numpy())

        if not part_level:
            continue

        # ===== Part-level CLIP feature (per-box crops) =====
        small_W, small_H = part_feat_res, raw_H * part_feat_res // raw_W
        bbox_list, crop_tensors = [], []
        for bbox in input_boxes1:
            xyxy = bbox.cpu().numpy().astype(int)
            bbox_list.append(xyxy)
            crop = image[xyxy[1] : xyxy[3], xyxy[0] : xyxy[2]]
            crop_tensors.append(part_transform(Image.fromarray(crop)).unsqueeze(0).to(device))

        part_feats = []
        for i in range(0, len(crop_tensors), part_batch_size):
            with torch.no_grad():
                part_feats.append(clip_model(torch.cat(crop_tensors[i : i + part_batch_size], dim=0)))
        part_feats = torch.cat(part_feats, dim=0) if part_feats else torch.zeros(0, clip_dim, 1, 1, device=device)

        agg = torch.zeros((clip_dim, small_H, small_W), dtype=torch.float, device=device)
        cnt = torch.zeros((small_H, small_W), dtype=torch.int, device=device)
        for j in range(len(crop_tensors)):
            rb = (bbox_list[j] * (small_W / image.shape[1])).astype(int)
            fh, fw = int(rb[3] - rb[1]), int(rb[2] - rb[0])
            feat = F.interpolate(part_feats[j][None], (fh, fw), mode="bilinear", align_corners=False)[0]
            agg[:, rb[1] : rb[3], rb[0] : rb[2]] += feat
            cnt[rb[1] : rb[3], rb[0] : rb[2]] += 1
        agg = agg / (cnt[None] + 1e-6)
        agg = F.interpolate(agg[None], (final_H, final_W), mode="bilinear", align_corners=False)[0]
        np.save(part_dir / (path.stem + ".npy"), agg.cpu().numpy())

    del clip_model, mobilesamv2
    gc.collect()
    torch.cuda.empty_cache()
    ok(f"Wrote {len(clip_todo)} CLIP targets under {obj_dir.parent}")
