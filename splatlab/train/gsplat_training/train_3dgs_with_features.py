"""3DGS trainer variant with a distilled language-feature head (Phase 2).

`FeatureRunner` subclasses the base 3DGS :class:`Runner` only to reuse its ``__init__``
(splat params, optimizers, densification strategy, viewer/eval scaffolding) and adds a
dedicated per-Gaussian ``language_features`` param + a :class:`SkipFeatDecoder`. It then
owns its **own** training loop (copied from the base ``Runner.train`` and adapted) so the
distilled CLIP/DINO targets are consumed straight from the dataloader batch and the
language-feature map is rasterized for the WHOLE batch of views in one call -- the same B
cameras the RGB pass renders. This avoids the previous design (overriding
``rasterize_splats`` to fire a second single-view feature pass keyed on ``image_ids[0]``),
which rendered one image at a time and only distilled the first view of a batch.

3DGS is the IsaacSim-NuRec-renderable representation, so this variant is the path to a visual
splat that also carries open-vocabulary language features for segmentation.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import tqdm
import yaml
from fused_ssim import fused_ssim
from gsplat import export_splats
from gsplat.optimizers import SelectiveAdam
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from typing_extensions import assert_never

from ...console import info, ok
from ...segment.decoder import SkipFeatDecoder
from .simple_trainer_3dgs import Config, Runner
from .utils import rgb_to_sh


class FeatureRunner(Runner):
    """3DGS Runner + distilled language-feature head, with an owned batched train loop."""

    def __init__(self, local_rank: int, world_rank, world_size: int, cfg: Config) -> None:
        super().__init__(local_rank, world_rank, world_size, cfg)
        device = self.device
        BS = cfg.batch_size * self.world_size

        # --- dedicated per-Gaussian language feature param ---
        self.language_feature_dim = int(getattr(cfg, "language_feature_dim", 32))
        N = self.splats["means"].shape[0]
        self.splats["language_features"] = torch.nn.Parameter(
            torch.rand(N, self.language_feature_dim, device=device)
        )
        feat_lr = float(getattr(cfg, "feature_lr", 2.5e-3))
        if cfg.sparse_grad:
            opt_cls = torch.optim.SparseAdam
        elif cfg.visible_adam:
            opt_cls = SelectiveAdam
        else:
            opt_cls = torch.optim.Adam
        self.optimizers["language_features"] = opt_cls(
            [{"params": self.splats["language_features"], "lr": feat_lr * math.sqrt(BS), "name": "language_features"}],
            eps=1e-15 / math.sqrt(BS),
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
            fused=True,
        )

        # --- decoder (own Adam), stepped by the loop via app_optimizers ---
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
        render_colors, _, _ = rasterization(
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
            camera_model=self.cfg.camera_model,
            with_ut=self.cfg.with_ut,
            with_eval3d=self.cfg.with_eval3d,
            distributed=self.world_size > 1,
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
        world_rank = self.world_rank
        world_size = self.world_size

        # Dump cfg.
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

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
        if cfg.use_bilateral_grid:
            schedulers.append(
                torch.optim.lr_scheduler.ChainedScheduler(
                    [
                        torch.optim.lr_scheduler.LinearLR(
                            self.bil_grid_optimizers[0],
                            start_factor=0.01,
                            total_iters=1000,
                        ),
                        torch.optim.lr_scheduler.ExponentialLR(
                            self.bil_grid_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                        ),
                    ]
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
            masks = data["mask"].to(device) if "mask" in data else None  # [B, H, W]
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

            # forward (RGB)
            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB+ED" if cfg.depth_loss else "RGB",
                masks=masks,
            )
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            if cfg.use_bilateral_grid:
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=self.device) + 0.5) / height,
                    (torch.arange(width, device=self.device) + 0.5) / width,
                    indexing="ij",
                )
                grid_xy = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
                colors = slice(
                    self.bil_grids,
                    grid_xy.expand(colors.shape[0], -1, -1, -1),
                    colors,
                    image_ids.unsqueeze(-1),
                )["rgb"]

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            self.cfg.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )

            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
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
            if cfg.use_bilateral_grid:
                tvloss = 10 * total_variation_loss(self.bil_grids.grids)
                loss += tvloss

            # regularizations
            if cfg.opacity_reg > 0.0:
                loss += cfg.opacity_reg * torch.sigmoid(self.splats["opacities"]).mean()
            if cfg.scale_reg > 0.0:
                loss += cfg.scale_reg * torch.exp(self.splats["scales"]).mean()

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
            if cfg.pose_opt and cfg.pose_noise:
                # monitor the pose error if we inject noise
                pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                desc += f"pose err={pose_err.item():.6f}| "
            pbar.set_description(desc)

            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                if cfg.use_bilateral_grid:
                    self.writer.add_scalar("train/tvloss", tvloss.item(), step)
                if cfg.tb_save_image:
                    canvas = torch.cat([pixels, colors], dim=2).detach().cpu().numpy()
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                self.writer.flush()

            # save checkpoint before updating the model
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                from splatlab.utils.transform import checkpoint_payload

                splats_out, xf_meta = checkpoint_payload(
                    self.splats.state_dict(), self.parser.transform,
                    getattr(cfg, "unnormalize", True),
                )
                ckpt_data = {"step": step, "splats": splats_out, **xf_meta}
                if cfg.pose_opt:
                    if world_size > 1:
                        ckpt_data["pose_adjust"] = self.pose_adjust.module.state_dict()
                    else:
                        ckpt_data["pose_adjust"] = self.pose_adjust.state_dict()
                if cfg.app_opt:
                    if world_size > 1:
                        ckpt_data["app_module"] = self.app_module.module.state_dict()
                    else:
                        ckpt_data["app_module"] = self.app_module.state_dict()
                torch.save(
                    ckpt_data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )
            if (
                step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
            ) and cfg.save_ply:

                if self.cfg.app_opt:
                    # eval at origin to bake the appeareance into the colors
                    rgb = self.app_module(
                        features=self.splats["features"],
                        embed_ids=None,
                        dirs=torch.zeros_like(self.splats["means"][None, :, :]),
                        sh_degree=sh_degree_to_use,
                    )
                    rgb = rgb + self.splats["colors"]
                    rgb = torch.sigmoid(rgb).squeeze(0).unsqueeze(1)
                    sh0 = rgb_to_sh(rgb)
                    shN = torch.empty([sh0.shape[0], 0, 3], device=sh0.device)
                else:
                    sh0 = self.splats["sh0"]
                    shN = self.splats["shN"]

                export_splats(
                    means=self.splats["means"],
                    scales=self.splats["scales"],
                    quats=self.splats["quats"],
                    opacities=self.splats["opacities"],
                    sh0=sh0,
                    shN=shN,
                    format="ply",
                    save_to=f"{self.ply_dir}/point_cloud_{step}.ply",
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

            if cfg.visible_adam:
                gaussian_cnt = self.splats.means.shape[0]
                if cfg.packed:
                    visibility_mask = torch.zeros_like(
                        self.splats["opacities"], dtype=bool
                    )
                    visibility_mask.scatter_(0, info["gaussian_ids"], 1)
                else:
                    visibility_mask = (info["radii"] > 0).all(-1).any(0)

            # optimize
            for optimizer in self.optimizers.values():
                if cfg.visible_adam:
                    optimizer.step(visibility_mask)
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.bil_grid_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # Run post-backward steps after backward and optimizer
            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )
            else:
                assert_never(self.cfg.strategy)

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)
                self.render_traj(step)

            # run compression
            if cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
                self.run_compression(step=step)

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


def main(local_rank: int, world_rank, world_size: int, cfg: Config):
    if cfg.use_bilateral_grid or cfg.use_fused_bilagrid:
        global BilateralGrid, color_correct, slice, total_variation_loss
        if cfg.use_fused_bilagrid:
            cfg.use_bilateral_grid = True
            from fused_bilagrid import BilateralGrid, color_correct, slice, total_variation_loss
        else:
            cfg.use_bilateral_grid = True
            from .lib_bilagrid import BilateralGrid, color_correct, slice, total_variation_loss

    runner = FeatureRunner(local_rank, world_rank, world_size, cfg)
    if cfg.ckpt is not None:
        ckpts = [torch.load(file, map_location=runner.device, weights_only=True) for file in cfg.ckpt]
        for k in runner.splats.keys():
            if all(k in ckpt["splats"] for ckpt in ckpts):
                runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]
        runner.eval(step=step)
        runner.render_traj(step=step)
    else:
        runner.train()
