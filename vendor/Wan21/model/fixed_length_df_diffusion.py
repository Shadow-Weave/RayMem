"""Fixed-length 20-second, all-target rolling FixedKV Diffusion Forcing."""

from __future__ import annotations

from typing import Tuple

import torch

from model.long_df_diffusion import LongContextDiffusionForcing
from model.standard_df import BlockwiseDFInputs, sample_blockwise_df_inputs


class FixedLengthFullObjectiveDiffusionForcing(LongContextDiffusionForcing):
    """Evaluate all 21 FixedKV targets from one coherent noise realization."""

    total_blocks = 21
    block_size = 4
    total_frames = 85

    def __init__(self, args, device):
        super().__init__(args, device)
        recent_latents = int(getattr(args, "recent_latent_slots", 4))
        if recent_latents < self.block_size or recent_latents % self.block_size:
            raise ValueError("recent_latent_slots must be a positive block multiple")
        self.recent_blocks = recent_latents // self.block_size
        self.active_context_latents = 1 + recent_latents + self.block_size

    def sample_trajectory(
        self,
        clean_latent: torch.Tensor,
        *,
        random_seed: int | None = None,
    ) -> BlockwiseDFInputs:
        if clean_latent.ndim != 5 or tuple(clean_latent.shape[1:]) != (
            self.total_frames, 16, 44, 80
        ):
            raise ValueError("full 20s DF requires [B,85,16,44,80]")
        if clean_latent.shape[0] != 1:
            raise ValueError("full 20s DF freezes local_batch=1")
        random_generator = torch.Generator(device=self.device)
        if random_seed is not None:
            random_generator.manual_seed(int(random_seed))
        return sample_blockwise_df_inputs(
            clean_latent,
            self.scheduler,
            block_size=self.block_size,
            min_timestep_index=self.min_step,
            max_timestep_index=self.max_step,
            generator=random_generator,
        )

    def full_objective_loss(
        self,
        sampled: BlockwiseDFInputs,
        conditional_dict: dict,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute exact mean(L1..L21) with rolling FixedKV full BPTT."""
        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=sampled.noisy,
            conditional_dict=conditional_dict,
            timestep=sampled.timestep,
            viewmats=viewmats,
            Ks=Ks,
            rolling_fixed_df=True,
            num_target_blocks=self.total_blocks,
            rolling_recent_blocks=self.recent_blocks,
        )
        expected_shape = sampled.target[:, 1:].shape
        if flow_pred.shape != expected_shape:
            raise RuntimeError(
                f"rolling output shape={tuple(flow_pred.shape)}, "
                f"expected={tuple(expected_shape)}"
            )
        squared = (
            (flow_pred.float() - sampled.target[:, 1:].float()).square()
            * sampled.weight[:, 1:]
        )
        per_block = squared.unflatten(
            1, (self.total_blocks, self.block_size)
        ).mean((0, 2, 3, 4, 5))
        loss = per_block.mean()
        diagnostics = self.generator.model._last_rolling_fixed_df_diagnostics
        if diagnostics["active_context_max_latents"] != self.active_context_latents:
            raise RuntimeError(
                "rolling FixedKV active context mismatch: "
                f"{diagnostics['active_context_max_latents']} != "
                f"{self.active_context_latents}"
            )
        if diagnostics["recent_blocks"] != self.recent_blocks:
            raise RuntimeError("rolling FixedKV recent-block contract mismatch")
        if not diagnostics["rolling_cache_reused"] or not diagnostics["full_bptt"]:
            raise RuntimeError("full objective lost exact rolling-cache BPTT")
        return loss, {
            "x0_pred": x0_pred.detach(),
            "block_losses": per_block.detach(),
            "block_timestep_indices": sampled.block_timestep_index.detach(),
            "block_timesteps": sampled.timestep[:, 1::self.block_size].detach(),
            "anchor_loss": 0.0,
            "direct_loss_blocks": self.total_blocks,
            **diagnostics,
        }
