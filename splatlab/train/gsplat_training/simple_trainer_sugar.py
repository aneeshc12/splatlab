"""SuGaR trainer: 3dgs training with surface-alignment regularization.

Native port of SuGaR (arXiv 2311.12775, Anttwo/SuGaR) onto the owned gsplat
3dgs trainer, following the same subclass pattern as train_3dgs_with_features:
`SugarRunner` reuses `simple_trainer_3dgs.Runner.__init__` / `rasterize_splats`
and owns a copied+adapted `train()` loop.

One loop, three phases (the "dn_consistency" variant, SuGaR's recommended
default = density regularization + depth-normal consistency):

  1. coarse (0 .. entropy_start_iter):   plain 3dgs; densification stops here
     (the dispatcher clamps strategy.refine_stop_iter to entropy_start_iter).
  2. entropy (entropy_start .. entropy_end): binary-entropy loss on visible
     opacities pushes them toward 0/1.
  3. regularization (reg_start_iter .. max_steps): at reg_start the gaussians
     with opacity < 0.5 are hard-pruned, then per step:
       - density loss: for points sampled in the visible gaussians, the mixture
         density must match exp(-0.5 * sdf^2 / beta^2), where sdf is the
         projection of the sample onto its gaussian's smallest axis
         (use_projection_as_estimation=True path of the SuGaR trainer);
       - sdf-better-normal loss: each gaussian's normal must match the
         opacity/scale-weighted mean of its neighbors' normals;
       - depth-normal consistency: rendered normals must match normals derived
         from the rendered expected depth (both renders keep gradients).

The checkpoint format is unchanged from 3dgs ({"step", "splats": state_dict}
with means/scales/quats/opacities/sh0/shN), so view/mesh/export all work on
SuGaR outputs as-is; only the parameter values differ (flatter, binarized
gaussians aligned to the surface).

SuGaR schedule anchors (7k/9k/15k) are absolute and tuned; default max_steps
is therefore 15000 (set by train.trainer), not the 30000 used for 3dgs/2dgs.
"""
import json
import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F
import tqdm
import yaml
from fused_ssim import fused_ssim

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import remove as strategy_remove

from .simple_trainer_3dgs import Config as BaseConfig
from .simple_trainer_3dgs import Runner
from .sugar_utils import (
    KnnTracker,
    compute_density,
    depth_normal_consistency_loss,
    entropy_loss,
    get_beta_average,
    get_inv_scaled_rotation,
    get_smallest_axis,
    sample_points_in_gaussians,
)


@dataclass
class Config(BaseConfig):
    # ---- SuGaR phase schedule (absolute steps, SuGaR paper/repo values) ----
    # Coarse 3dgs phase ends here; entropy regularization runs until entropy_end_iter.
    entropy_start_iter: int = 7000
    entropy_end_iter: int = 9000
    entropy_lambda: float = 0.1
    # Density + normal regularization and dn consistency start here.
    reg_start_iter: int = 9000
    # Hard opacity prune (SuGaR prune_low_opacity_gaussians_at=[9000]).
    prune_at: int = 9000
    prune_hard_opacity_threshold: float = 0.5
    # ---- density regularization (sdf_estimation_mode='density',
    #      use_projection_as_estimation=True) ----
    density_reg_lambda: float = 0.2  # SuGaR --estimation_factor
    normal_reg_lambda: float = 0.2  # SuGaR --normal_factor (sdf_better_normal)
    # SuGaR uses 1M samples; 500k by default here for GPU headroom (overridable).
    n_samples_for_sdf_regularization: int = 500_000
    sdf_sampling_scale_factor: float = 1.5
    knn_to_track: int = 16
    reset_neighbors_every: int = 500
    # ---- depth-normal consistency ----
    dn_consistency_lambda: float = 0.05
    dn_alpha_threshold: float = 0.5

    # SuGaR-appropriate defaults for the base fields.
    max_steps: int = 15_000
    eval_steps: List[int] = field(default_factory=lambda: [7_000, 15_000])
    save_steps: List[int] = field(default_factory=lambda: [7_000, 15_000])
    ply_steps: List[int] = field(default_factory=lambda: [7_000, 15_000])

    def adjust_steps(self, factor: float):
        super().adjust_steps(factor)
        self.entropy_start_iter = int(self.entropy_start_iter * factor)
        self.entropy_end_iter = int(self.entropy_end_iter * factor)
        self.reg_start_iter = int(self.reg_start_iter * factor)
        self.prune_at = int(self.prune_at * factor)


class SugarRunner(Runner):
    """3dgs Runner with the SuGaR regularization phases in the train loop."""

    def __init__(self, local_rank: int, world_rank, world_size: int, cfg: Config):
        # The SuGaR losses index dense per-gaussian tensors and use the
        # non-packed [C, N, 2] radii for visibility; keep the unsupported
        # experimental branches out of the copied loop below.
        assert not cfg.packed, "sugar trainer requires packed=False"
        assert cfg.batch_size == 1, "sugar trainer requires batch_size=1"
        for flag in ("pose_opt", "app_opt", "use_bilateral_grid", "sparse_grad",
                     "visible_adam", "depth_loss"):
            assert not getattr(cfg, flag), f"sugar trainer does not support {flag}"
        assert isinstance(cfg.strategy, DefaultStrategy), (
            "sugar trainer requires DefaultStrategy densification"
        )
        super().__init__(local_rank, world_rank, world_size, cfg)
        self.knn = KnnTracker(k=cfg.knn_to_track)

    def render_depth_and_normal(self, camtoworlds, Ks, width, height):
        """Rasterize camera-space normals + expected depth for one camera.

        Replaces SuGaR's render_depth_and_normal (sugar_model.py L2343): the
        per-gaussian smallest-axis normal is sign-flipped toward the camera,
        moved to camera space and rasterized as a plain 3-channel color with
        render_mode="RGB+ED" (gsplat returns true expected depth, so no
        z-reconstruction is needed). Gradients flow through both outputs.

        Returns (normal_map [H, W, 3] cam space, depth [H, W], alpha [H, W]).
        """
        means = self.splats["means"]  # [N, 3]
        quats_n = F.normalize(self.splats["quats"], dim=-1)
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])

        n_world = get_smallest_axis(quats_n, scales)  # [N, 3]
        cam_pos = camtoworlds[0, :3, 3]
        flip = torch.sign(((cam_pos - means) * n_world).sum(-1, keepdim=True))
        n_world = n_world * torch.where(flip == 0, torch.ones_like(flip), flip)
        R_w2c = torch.linalg.inv(camtoworlds)[0, :3, :3]
        n_cam = n_world @ R_w2c.T  # [N, 3]

        renders, alphas, _ = rasterization(
            means=means,
            quats=self.splats["quats"],
            scales=scales,
            opacities=opacities,
            colors=n_cam,
            sh_degree=None,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            near_plane=self.cfg.near_plane,
            far_plane=self.cfg.far_plane,
            packed=False,
            render_mode="RGB+ED",
        )
        normal_map = renders[0, ..., 0:3]  # [H, W, 3]
        depth = renders[0, ..., 3]  # [H, W]
        alpha = alphas[0, ..., 0]  # [H, W]
        return normal_map, depth, alpha

    @torch.no_grad()
    def prune_low_opacity(self, threshold: float) -> int:
        """Hard-remove gaussians below the opacity threshold (optimizer-safe)."""
        mask = torch.sigmoid(self.splats["opacities"]) < threshold
        n_prune = int(mask.sum().item())
        if n_prune > 0:
            strategy_remove(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                mask=mask,
            )
        return n_prune

    def train(self):
        # Copied and adapted from simple_trainer_3dgs.Runner.train (same pattern
        # as the feature trainers); unsupported branches are asserted off in
        # __init__ and omitted here.
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        global_tic = time.time()
        pbar = tqdm.tqdm(range(0, max_steps))
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            # SuGaR: hard opacity prune right before the regularization phase.
            if step == cfg.prune_at:
                n_prune = self.prune_low_opacity(cfg.prune_hard_opacity_threshold)
                print(
                    f"[sugar] step {step}: pruned {n_prune} low-opacity gaussians, "
                    f"{len(self.splats['means'])} left"
                )
                self.knn.reset(self.splats["means"])

            # SuGaR: periodic neighbor refresh during regularization.
            if step >= cfg.reg_start_iter and (
                self.knn.knn_idx is None
                or self.knn.knn_idx.shape[0] != len(self.splats["means"])
                or step % cfg.reset_neighbors_every == 0
            ):
                self.knn.reset(self.splats["means"])

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            masks = data["mask"].to(device) if "mask" in data else None
            height, width = pixels.shape[1:3]

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            # forward
            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB",
                masks=masks,
            )
            colors = renders[..., 0:3]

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

            # photometric loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda

            if cfg.opacity_reg > 0.0:
                loss += cfg.opacity_reg * torch.sigmoid(self.splats["opacities"]).mean()
            if cfg.scale_reg > 0.0:
                loss += cfg.scale_reg * torch.exp(self.splats["scales"]).mean()

            # non-packed radii: [C, N, 2] -> per-gaussian visibility
            visible = (info["radii"] > 0).all(-1).any(0)  # [N]

            # ---- SuGaR phase 2: opacity entropy ----
            entropyloss = None
            if cfg.entropy_start_iter < step < cfg.entropy_end_iter:
                if step == cfg.entropy_start_iter + 1:
                    print("[sugar] starting entropy regularization")
                vis_opacities = torch.sigmoid(self.splats["opacities"])[visible]
                entropyloss = entropy_loss(vis_opacities)
                loss = loss + cfg.entropy_lambda * entropyloss

            # ---- SuGaR phase 3: density + normal + dn-consistency ----
            densityloss = None
            normalloss = None
            dnloss = None
            if step > cfg.reg_start_iter and visible.sum() > 0:
                if step == cfg.reg_start_iter + 1:
                    print("[sugar] starting density/normal/dn-consistency regularization")

                quats_n = F.normalize(self.splats["quats"], dim=-1)
                scales_act = torch.exp(self.splats["scales"])
                opac_act = torch.sigmoid(self.splats["opacities"])
                means = self.splats["means"]
                inv_scaled_rotation = get_inv_scaled_rotation(quats_n, scales_act)
                normals_all = get_smallest_axis(quats_n, scales_act)  # [N, 3]

                # density loss (use_projection_as_estimation=True):
                # ideal density at a sample is a gaussian of the distance to the
                # plane through the sampled gaussian's center, with std beta.
                sdf_samples, sdf_gaussian_idx = sample_points_in_gaussians(
                    means,
                    quats_n,
                    scales_act,
                    num_samples=cfg.n_samples_for_sdf_regularization,
                    mask=visible,
                    sampling_scale_factor=cfg.sdf_sampling_scale_factor,
                )
                closest_idx = self.knn.knn_idx[sdf_gaussian_idx]  # [M, k]
                # NOTE: saturate=False -- SuGaR's density-mode estimation loss uses
                # the raw mixture density (get_field_values clones fields['density']
                # BEFORE the >=1 saturation); saturation only applies to the
                # level-set sampling in mesh extraction.
                densities, neighbor_opacities = compute_density(
                    sdf_samples,
                    closest_idx,
                    means,
                    inv_scaled_rotation,
                    opac_act,
                    density_factor=1.0,
                    saturate=False,
                    return_neighbor_opacities=True,
                )
                beta = get_beta_average(scales_act, closest_idx)  # [M]
                samples_gaussian_normals = normals_all[sdf_gaussian_idx]  # [M, 3]
                sdf_estimation = (
                    (sdf_samples - means[sdf_gaussian_idx]) * samples_gaussian_normals
                ).sum(dim=-1)  # [M]
                target_densities = torch.exp(
                    -0.5 * sdf_estimation.pow(2) / beta.pow(2).clamp(min=1e-12)
                )
                densityloss = (densities - target_densities).abs().mean()
                loss = loss + cfg.density_reg_lambda * densityloss

                # sdf-better-normal loss: neighbor normals, sign-aligned to the
                # sample gaussian's normal, weighted by opacity * |plane dist| / s_min^2.
                closest_min_scaling = (
                    scales_act.min(dim=-1)[0][closest_idx].detach()
                )  # [M, k]
                closest_gaussian_normals = normals_all[closest_idx]  # [M, k, 3]
                closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                    (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(
                        dim=-1, keepdim=True
                    )
                ).detach()
                normal_weights = (
                    (sdf_samples[:, None] - means[closest_idx])
                    * closest_gaussian_normals
                ).sum(dim=-1).abs().detach()  # gradient through normals only
                normal_weights = (
                    neighbor_opacities.detach()
                    * normal_weights
                    / closest_min_scaling.clamp(min=1e-6) ** 2
                )  # [M, k]
                normal_weights_sum = normal_weights.sum(dim=-1).detach()
                normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                    min=1e-6
                )
                normalloss = (
                    (
                        samples_gaussian_normals
                        - (normal_weights[..., None] * closest_gaussian_normals).sum(
                            dim=-2
                        )
                    )
                    .pow(2)
                    .sum(dim=-1)
                    .mean()
                )
                loss = loss + cfg.normal_reg_lambda * normalloss

                # depth-normal consistency (gradients through both renders)
                normal_map, depth_map, alpha_map = self.render_depth_and_normal(
                    camtoworlds, Ks, width, height
                )
                valid_mask = alpha_map > cfg.dn_alpha_threshold
                dnloss = depth_normal_consistency_loss(
                    depth_map, normal_map, Ks[0], valid_mask
                )
                loss = loss + cfg.dn_consistency_lambda * dnloss

            loss.backward()

            desc = f"loss={loss.item():.3f}| sh degree={sh_degree_to_use}| "
            if entropyloss is not None:
                desc += f"entropy={entropyloss.item():.4f}| "
            if densityloss is not None:
                desc += (
                    f"density={densityloss.item():.4f}| "
                    f"normal={normalloss.item():.4f}| "
                    f"dn={dnloss.item():.4f}| "
                )
            pbar.set_description(desc)

            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if densityloss is not None:
                    self.writer.add_scalar(
                        "train/sugar_density", densityloss.item(), step
                    )
                    self.writer.add_scalar("train/sugar_normal", normalloss.item(), step)
                    self.writer.add_scalar("train/sugar_dn", dnloss.item(), step)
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
                    self.splats.state_dict(), self.parser.transform, cfg.unnormalize
                )
                data = {"step": step, "splats": splats_out, **xf_meta}
                torch.save(
                    data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )

            if (
                step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
            ) and cfg.save_ply:
                from gsplat import export_splats

                from splatlab.utils.transform import checkpoint_payload

                ply_splats, _ = checkpoint_payload(
                    {"means": self.splats["means"], "scales": self.splats["scales"],
                     "quats": self.splats["quats"]},
                    self.parser.transform, cfg.unnormalize,
                )
                export_splats(
                    means=ply_splats["means"],
                    scales=ply_splats["scales"],
                    quats=ply_splats["quats"],
                    opacities=self.splats["opacities"],
                    sh0=self.splats["sh0"],
                    shN=self.splats["shN"],
                    format="ply",
                    save_to=f"{self.ply_dir}/point_cloud_{step}.ply",
                )

            # optimize
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # densification (no-op once step >= refine_stop_iter, which the
            # dispatcher clamps to entropy_start_iter)
            self.cfg.strategy.step_post_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
                packed=cfg.packed,
            )

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)
                self.render_traj(step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (max(time.time() - tic, 1e-10))
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                self.viewer.render_tab_state.num_train_rays_per_sec = (
                    num_train_rays_per_sec
                )
                self.viewer.update(step, num_train_rays_per_step)


def main(local_rank: int, world_rank, world_size: int, cfg: Config):
    """Single-process entry point, same signature as simple_trainer_3dgs.main."""
    assert world_size == 1, "sugar trainer is single-GPU only"
    runner = SugarRunner(local_rank, world_rank, world_size, cfg)
    runner.train()
    if not cfg.disable_viewer:
        runner.viewer.complete()
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)
