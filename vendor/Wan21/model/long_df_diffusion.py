"""20-second block-wise Diffusion Forcing with functional KV caches."""

from __future__ import annotations

from typing import Tuple

import torch

from algorithms.flow_matching import flow_matching_loss
from model.diffusion import CausalDiffusion
from wan_utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder


class LongContextDiffusionForcing(CausalDiffusion):
    """Current-only flow objective with anchor/recent-one truncated BPTT."""

    def _initialize_models(self, args, device):
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True
        )
        if not self.generator.use_camera:
            raise ValueError("long-context DF requires use_camera=true")
        self.generator.model.requires_grad_(True)
        self.text_encoder = WanTextEncoder().requires_grad_(False)
        self.vae = torch.nn.Identity().requires_grad_(False)
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)
        self.old_prefix_cache_offload = int(
            getattr(args, "old_prefix_cache_offload", 0)
        )

    def generator_loss(
        self,
        clean_latent: torch.Tensor,
        conditional_dict: dict,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        target_horizon: torch.Tensor,
        history_policy: str = "fullkv",
        clean_recent_boundary_probability: float = 0.10,
        random_seed: int | None = None,
    ) -> Tuple[torch.Tensor, dict]:
        if clean_latent.ndim != 5 or tuple(clean_latent.shape[2:]) != (16, 44, 80):
            raise ValueError("expected clean latents [B,F,16,44,80]")
        if clean_latent.shape[0] != 1:
            raise ValueError("long-context DF freezes local_batch=1")
        horizon = int(target_horizon.flatten()[0].item())
        frames = 1 + 4 * horizon
        clean = clean_latent[:, :frames]
        viewmats, Ks = viewmats[:, :frames], Ks[:, :frames]
        if clean.shape[1] != frames:
            raise ValueError(f"sample cannot provide H{horizon} ({frames} latents)")

        random_generator = torch.Generator(device=self.device)
        if random_seed is not None:
            random_generator.manual_seed(int(random_seed))
        noise = torch.randn(
            clean.shape, device=clean.device, dtype=clean.dtype,
            generator=random_generator,
        )
        index = torch.randint(
            self.min_step, self.max_step, (clean.shape[0], frames),
            device=self.device, dtype=torch.long, generator=random_generator,
        )
        block_indices = index[:, 1:].reshape(clean.shape[0], horizon, 4)
        block_indices[:, :, 1:] = block_indices[:, :, :1]
        index = torch.cat([index[:, :1], block_indices.flatten(1)], dim=1)
        timestep = self.scheduler.timesteps[index].to(
            dtype=self.dtype, device=self.device
        )
        noisy = self.scheduler.add_noise(
            clean.flatten(0, 1), noise.flatten(0, 1), timestep.flatten(0, 1)
        ).unflatten(0, clean.shape[:2])

        # Permanent clean anchor.  It has no direct loss but its functional KV
        # remains on the current-loss autograd path.
        noisy[:, 0] = clean[:, 0]
        timestep[:, 0] = 0

        clean_recent_boundary = False
        if horizon >= 2 and clean_recent_boundary_probability > 0:
            clean_recent_boundary = bool(
                torch.rand((), device=self.device, generator=random_generator)
                < float(clean_recent_boundary_probability)
            )
            if clean_recent_boundary:
                recent_start = 1 + 4 * (horizon - 2)
                noisy[:, recent_start:recent_start + 4] = clean[:, recent_start:recent_start + 4]
                timestep[:, recent_start:recent_start + 4] = 0

        current_clean = clean[:, -4:]
        current_noise = noise[:, -4:]
        current_timestep = timestep[:, -4:]
        target = self.scheduler.training_target(
            current_clean, current_noise, current_timestep
        )
        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy,
            conditional_dict=conditional_dict,
            timestep=timestep,
            viewmats=viewmats,
            Ks=Ks,
            chunked_df=True,
            target_horizon=target_horizon,
            history_policy=history_policy,
            old_prefix_cache_offload=self.old_prefix_cache_offload,
        )
        weight = self.scheduler.training_weight(
            current_timestep.flatten(0, 1)
        ).unflatten(0, current_timestep.shape)[:, :, None, None, None]
        loss = flow_matching_loss(flow_pred, target, weight=weight)
        per_sample = (
            (flow_pred.float() - target.float()).square() * weight
        ).mean((1, 2, 3, 4))
        diagnostics = self.generator.model._last_chunked_df_diagnostics
        if diagnostics["old_requires_grad"]:
            raise RuntimeError("old Full-KV prefix unexpectedly kept autograd")
        if (
            history_policy == "fullkv" and horizon >= 3
            and self.old_prefix_cache_offload
            and not diagnostics["old_prefix_offloaded"]
        ):
            raise RuntimeError("detached Full-KV old prefix was not CPU-offloaded")
        return loss, {
            "unnormalized_loss": per_sample.detach(),
            "target_horizon": target_horizon.detach(),
            "x0": current_clean.detach(),
            "x0_pred": x0_pred.detach(),
            "current_timestep": current_timestep[:, 0].detach(),
            "clean_recent_boundary": float(clean_recent_boundary),
            "cached_latents": float(diagnostics["cached_latents"]),
            "old_latents": float(diagnostics["old_latents"]),
            "old_prefix_offloaded": float(diagnostics["old_prefix_offloaded"]),
            "old_prefix_offloaded_layers": float(
                diagnostics["old_prefix_offloaded_layers"]
            ),
            "anchor_cache_grad": float(diagnostics["anchor_requires_grad"]),
            "recent_cache_grad": float(diagnostics["recent_requires_grad"]),
            "df_random_seed": float(-1 if random_seed is None else random_seed),
        }
