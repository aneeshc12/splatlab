"""2DGS trainer variant with a distilled language-feature head (Phase 2).

`FeatureRunner` subclasses the base 2DGS :class:`Runner` only to reuse its ``__init__``
(splat params, optimizers, densification strategy, viewer/eval scaffolding) and adds a
dedicated per-Gaussian ``language_features`` param + a :class:`SkipFeatDecoder`. It then
owns its **own** training loop (copied from the base ``Runner.train`` and adapted) so the
distilled CLIP/DINO targets are consumed straight from the dataloader batch and the
language-feature map is rasterized for the WHOLE batch of views in one ``rasterization_2dgs``
call -- the same B cameras the RGB pass renders. This replaces the previous design (an
overridden ``rasterize_splats`` that fired a second single-view feature pass keyed on
``image_ids[0]``), which rendered one image at a time and only distilled the first view.

Faithful to feature-splatting-inria's part_level=False path:
``feat_loss = clip_loss + 0.1 * dino_loss``, weighted by ``distill_lambda``; the decoder is
trained until ``update_decoder_until_iter``; distillation is applied until
``update_features_until_iter``.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import tqdm
from gsplat.rendering import rasterization_2dgs

from ...console import info, ok
from ...segment.decoder import SkipFeatDecoder
from .simple_trainer_2dgs import Config, Runner


class FeatureRunner(Runner):
    """2DGS Runner + distilled language-feature head, with an owned batched train loop."""

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        device = self.device

        # --- dedicated per-Gaussian language feature param (densified + stepped by the loop) ---
        self.language_feature_dim = int(getattr(cfg, "language_feature_dim", 32))
        N = self.splats["means"].shape[0]
        self.splats["language_features"] = torch.nn.Parameter(
            torch.rand(N, self.language_feature_dim, device=device)
        )
        feat_lr = float(getattr(cfg, "feature_lr", 2.5e-3))
        opt_cls = torch.optim.SparseAdam if cfg.sparse_grad else torch.optim.Adam
        self.optimizers["language_features"] = opt_cls(
            [{"params": self.splats["language_features"], "lr": feat_lr * math.sqrt(cfg.batch_size)}],
            eps=1e-15 / math.sqrt(cfg.batch_size),
            betas=(1 - cfg.batch_size * (1 - 0.9), 1 - cfg.batch_size * (1 - 0.999)),
        )

        # --- decoder (32 -> DINO/CLIP), own Adam, stepped by the loop via app_optimizers ---
        self.decoder = SkipFeatDecoder(input_dim=self.language_feature_dim, part_level=False).to(device)
        self.decoder_optimizer = torch.optim.Adam(
            self.decoder.parameters(), lr=float(getattr(cfg, "decoder_lr", 1e-3))
        )
        self.app_optimizers.append(self.decoder_optimizer)

        # --- distillation hyper-params ---
        self.distill_lambda = float(getattr(cfg, "distill_lambda", 0.1))
        self.dino_lambda = float(getattr(cfg, "dino_lambda", 0.1))
        self.update_features_until_iter = int(getattr(cfg, "update_features_until_iter", cfg.max_steps))
        self.update_decoder_until_iter = int(getattr(cfg, "update_decoder_until_iter", cfg.max_steps))
        self._decoder_frozen = False

        # --- feature-target root (targets are loaded by the base Dataset's dataloader
        #     workers, not here; this only validates the directory up front) ---
        self.feature_root = Path(cfg.feature_dir) if getattr(cfg, "feature_dir", None) \
            else Path(cfg.data_dir) / "clip_features"
        clip_dir = self.feature_root / "sam_clip_features"
        dino_dir = self.feature_root / "dinov2_vits14"
        if not clip_dir.is_dir() or not dino_dir.is_dir():
            raise FileNotFoundError(
                f"Feature targets not found under {self.feature_root}. Run "
                "`splatlab features <scene>` (preprocess.features.compute_feature_targets) first."
            )
        info(
            f"Language-feature head: {self.language_feature_dim}-D, targets {self.feature_root}, "
            f"distill_lambda={self.distill_lambda}, decoder until {self.update_decoder_until_iter}, "
            f"features until {self.update_features_until_iter}"
        )

    def _distill_term(self, camtoworlds, Ks, width, height, gt_clip, gt_dino):
        """Render the language-feature map for all B views, decode, return (weighted loss, logs).

        Stateless: the result depends only on the arguments and the current splat/decoder
        parameters. ``camtoworlds`` [B,4,4] / ``Ks`` [B,3,3] are the same batch the RGB pass
        renders; ``gt_clip`` [B,768,h,w] and ``gt_dino`` [B,384,h,w] are the dataloader-
        prefetched targets (already on device). One rasterization call covers the whole batch.
        """
        render_colors, *_ = rasterization_2dgs(
            means=self.splats["means"],
            quats=self.splats["quats"],
            scales=torch.exp(self.splats["scales"]),
            opacities=torch.sigmoid(self.splats["opacities"]),
            colors=self.splats["language_features"],
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            packed=self.cfg.packed,
            sh_degree=None,
            render_mode="RGB",
        )
        rendered = render_colors.permute(0, 3, 1, 2)  # [B, D, H, W]
        rendered = F.interpolate(rendered, size=gt_clip.shape[2:], mode="bilinear", align_corners=False)
        dino_feat, clip_feat = self.decoder(rendered)  # [B,384,.,.], [B,768,h,w]
        dino_feat = F.interpolate(dino_feat, size=gt_dino.shape[2:], mode="bilinear", align_corners=False)

        # Pixels whose CLIP target is all-zero (no valid SAM/CLIP signal) contribute no
        # gradient: set their target to the (detached) prediction so cosine sim is 1.
        ignore = (gt_clip == 0).all(dim=1, keepdim=True)  # [B,1,h,w]
        gt_clip = torch.where(ignore, clip_feat.detach(), gt_clip)

        clip_loss = (1.0 - F.cosine_similarity(clip_feat, gt_clip, dim=1)).mean()
        dino_loss = (1.0 - F.cosine_similarity(dino_feat, gt_dino, dim=1)).mean()
        feat_loss = clip_loss + self.dino_lambda * dino_loss
        logs = {"distill/clip": float(clip_loss.detach()), "distill/dino": float(dino_loss.detach())}
        return self.distill_lambda * feat_loss, logs

    def train(self):
        cfg = self.cfg
        device = self.device

        # Dump cfg.
        with open(f"{cfg.result_dir}/cfg.json", "w") as f:
            json.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]
        if cfg.pose_opt:
            schedulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                )
            )

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [B, 4, 4]
            Ks = data["K"].to(device)  # [B, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [B, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            # distilled CLIP/DINO targets, prefetched by the dataloader workers for this batch
            gt_clip = data["clip"].to(device, non_blocking=True)  # [B, 768, h, w]
            gt_dino = data["dino"].to(device, non_blocking=True)  # [B, 384, h, w]
            if cfg.depth_loss:
                points = data["points"].to(device)  # [B, M, 2]
                depths_gt = data["depths"].to(device)  # [B, M]

            height, width = pixels.shape[1:3]

            if cfg.pose_noise:
                camtoworlds = self.pose_perturb(camtoworlds, image_ids)

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            # forward (RGB + geometry)
            (
                renders,
                alphas,
                normals,
                normals_from_depth,
                render_distort,
                render_median,
                info,
            ) = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB+ED" if cfg.depth_loss else "RGB+D",
                distloss=self.cfg.dist_loss,
            )
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            self.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )
            masks = data["mask"].to(device) if "mask" in data else None
            if masks is not None:
                pixels = pixels * masks[..., None]
                colors = colors * masks[..., None]

            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - self.ssim(
                pixels.permute(0, 3, 1, 2), colors.permute(0, 3, 1, 2)
            )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            if cfg.depth_loss:
                # query depths from depth map
                points = torch.stack(
                    [
                        points[:, :, 0] / (width - 1) * 2 - 1,
                        points[:, :, 1] / (height - 1) * 2 - 1,
                    ],
                    dim=-1,
                )  # normalize to [-1, 1]
                grid = points.unsqueeze(2)  # [B, M, 1, 2]
                depths = F.grid_sample(
                    depths.permute(0, 3, 1, 2), grid, align_corners=True
                )  # [B, 1, M, 1]
                depths = depths.squeeze(3).squeeze(1)  # [B, M]
                # calculate loss in disparity space
                disp = torch.where(depths > 0.0, 1.0 / depths, torch.zeros_like(depths))
                disp_gt = 1.0 / depths_gt  # [B, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
                loss += depthloss * cfg.depth_lambda

            if cfg.normal_loss:
                if step > cfg.normal_start_iter:
                    curr_normal_lambda = cfg.normal_lambda
                else:
                    curr_normal_lambda = 0.0
                # normal consistency loss
                normals = normals.squeeze(0).permute((2, 0, 1))
                normals_from_depth *= alphas.squeeze(0).detach()
                if len(normals_from_depth.shape) == 4:
                    normals_from_depth = normals_from_depth.squeeze(0)
                normals_from_depth = normals_from_depth.permute((2, 0, 1))
                normal_error = (1 - (normals * normals_from_depth).sum(dim=0))[None]
                normalloss = curr_normal_lambda * normal_error.mean()
                loss += normalloss

            if cfg.dist_loss:
                if step > cfg.dist_start_iter:
                    curr_dist_lambda = cfg.dist_lambda
                else:
                    curr_dist_lambda = 0.0
                distloss = render_distort.mean()
                loss += distloss * curr_dist_lambda

            # distilled language-feature loss over the SAME batch of views (batched feature
            # rasterization -- the efficiency win over the old per-image second pass).
            distill_logs = {}
            if step < self.update_features_until_iter:
                if step >= self.update_decoder_until_iter and not self._decoder_frozen:
                    for p in self.decoder.parameters():
                        p.requires_grad_(False)
                    self._decoder_frozen = True
                distill_loss, distill_logs = self._distill_term(
                    camtoworlds, Ks, width, height, gt_clip, gt_dino
                )
                loss = loss + distill_loss

            loss.backward()

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
            if distill_logs:
                desc += f"clip={distill_logs['distill/clip']:.3f}| dino={distill_logs['distill/dino']:.3f}| "
            if cfg.depth_loss:
                desc += f"depth loss={depthloss.item():.6f}| "
            if cfg.dist_loss:
                desc += f"dist loss={distloss.item():.6f}"
            if cfg.pose_opt and cfg.pose_noise:
                # monitor the pose error if we inject noise
                pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                desc += f"pose err={pose_err.item():.6f}| "
            pbar.set_description(desc)

            if cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                if cfg.normal_loss:
                    self.writer.add_scalar("train/normalloss", normalloss.item(), step)
                if cfg.dist_loss:
                    self.writer.add_scalar("train/distloss", distloss.item(), step)
                if cfg.tb_save_image:
                    canvas = (
                        torch.cat([pixels, colors[..., :3]], dim=2)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                self.writer.flush()

            self.strategy.step_post_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
                packed=cfg.packed,
            )

            # Turn Gradients into Sparse Tensor before running optimizer
            if cfg.sparse_grad:
                assert cfg.packed, "Sparse gradients only work with packed mode."
                gaussian_ids = info["gaussian_ids"]
                for k in self.splats.keys():
                    grad = self.splats[k].grad
                    if grad is None or grad.is_sparse:
                        continue
                    self.splats[k].grad = torch.sparse_coo_tensor(
                        indices=gaussian_ids[None],  # [1, nnz]
                        values=grad[gaussian_ids],  # [nnz, ...]
                        size=self.splats[k].size(),  # [N, ...]
                        is_coalesced=len(Ks) == 1,
                    )

            # optimize
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # save checkpoint
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(f"{self.stats_dir}/train_step{step:04d}.json", "w") as f:
                    json.dump(stats, f)
                from splatlab.utils.transform import checkpoint_payload

                splats_out, xf_meta = checkpoint_payload(
                    self.splats.state_dict(), self.parser.transform,
                    getattr(cfg, "unnormalize", True),
                )
                torch.save(
                    {"step": step, "splats": splats_out, **xf_meta},
                    f"{self.ckpt_dir}/ckpt_{step}.pt",
                )

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps] or step == max_steps - 1:
                self.eval(step)
                self.render_traj(step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (max(time.time() - tic, 1e-10))
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                # Update the viewer state.
                self.viewer.render_tab_state.num_train_rays_per_sec = (
                    num_train_rays_per_sec
                )
                # Update the scene.
                self.viewer.update(step, num_train_rays_per_step)

        # persist the trained decoder alongside the splat checkpoints
        decoder_path = Path(self.ckpt_dir) / "feat_decoder.pt"
        torch.save(self.decoder.state_dict(), decoder_path)
        ok(f"Saved feature decoder to {decoder_path}")


def main(cfg: Config):
    runner = FeatureRunner(cfg)
    if cfg.ckpt is not None:
        ckpt = torch.load(cfg.ckpt, map_location=runner.device)
        for k in runner.splats.keys():
            if k in ckpt["splats"]:
                runner.splats[k].data = ckpt["splats"][k]
        runner.eval(step=ckpt["step"])
        runner.render_traj(step=ckpt["step"])
    else:
        runner.train()
