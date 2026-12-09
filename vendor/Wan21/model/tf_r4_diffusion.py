"""Fixed-length 20-second Teacher-Forcing with a clean rolling KV cache."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Tuple

import torch

from model.long_df_diffusion import LongContextDiffusionForcing
from model.standard_df import BlockwiseDFInputs, sample_blockwise_df_inputs


@contextmanager
def _checkpoint_without_functional_cache_cycles():
    """Remove transient KV outputs from mutable checkpoint closure kwargs.

    The shared rolling core returns functional KV tensors and also writes them
    into its input dictionaries. Non-reentrant checkpointing retains the
    callable for recomputation, so leaving those writes in the captured dict
    creates a callable -> dict -> autograd-output cycle after backward. Wrap
    only this TF objective and clear the redundant writes after both the
    original call and checkpoint recomputation; returned tensors are unchanged.
    """
    original_checkpoint = torch.utils.checkpoint.checkpoint

    def checkpoint(function, *args, **kwargs):
        def call_and_clear(*function_args, **function_kwargs):
            outputs = function(*function_args, **function_kwargs)
            for captured in getattr(function, "__defaults__", ()) or ():
                if not isinstance(captured, dict):
                    continue
                for cache_name in ("kv_cache", "prope_kv_cache"):
                    cache = captured.get(cache_name)
                    if not isinstance(cache, dict):
                        continue
                    cache.pop("new_k", None)
                    cache.pop("new_v", None)
            return outputs

        return original_checkpoint(call_and_clear, *args, **kwargs)

    torch.utils.checkpoint.checkpoint = checkpoint
    try:
        yield
    finally:
        torch.utils.checkpoint.checkpoint = original_checkpoint


class TFR4FullObjectiveDiffusion(LongContextDiffusionForcing):
    """Evaluate all 21 noisy Currents against a clean rolling GT history.

    The historical class name is retained for checkpoint/config compatibility.
    ``recent_blocks`` is now read from the experiment config so the exact same
    objective can profile Recent-4/8/12/16/20 without another model path.
    """

    total_blocks = 21
    recent_blocks = 4
    block_size = 4
    total_frames = 85

    def __init__(self, args, device):
        super().__init__(args, device)
        self.total_blocks = int(getattr(args, "direct_targets_per_sample", 21))
        self.total_frames = 1 + 4 * self.total_blocks
        if self.total_blocks not in {5, 21}:
            raise ValueError("supported target blocks: 5 or 21")
        self.retain_anchor = bool(getattr(args, "retain_anchor", True))
        self.recent_blocks = int(getattr(args, "recent_blocks", 4))
        if self.recent_blocks not in {1, 2, 4, 8, 12, 16, 20}:
            raise ValueError("20s TF KV window must be one of 1/2/4/8/12/16/20")

    def sample_currents(
        self,
        clean_latent: torch.Tensor,
        *,
        random_seed: int | None = None,
    ) -> BlockwiseDFInputs:
        """Sample one timestep/noise pair per supervised Current block."""
        if clean_latent.ndim != 5 or tuple(clean_latent.shape[1:]) != (
            self.total_frames, 16, 44, 80
        ):
            raise ValueError("rolling TF input does not match configured frame count")
        if clean_latent.shape[0] != 1:
            raise ValueError("full 20s TF freezes local_batch=1")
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

    @staticmethod
    def reduce_target_losses(
        flow_pred: torch.Tensor,
        sampled: BlockwiseDFInputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected_shape = sampled.target[:, 1:].shape
        if flow_pred.shape != expected_shape:
            raise RuntimeError(
                f"rolling TF output shape={tuple(flow_pred.shape)}, "
                f"expected={tuple(expected_shape)}"
            )
        squared = (
            (flow_pred.float() - sampled.target[:, 1:].float()).square()
            * sampled.weight[:, 1:]
        )
        per_block = squared.unflatten(1, (squared.shape[1] // 4, 4)).mean((0, 2, 3, 4, 5))
        return per_block.mean(), per_block

    def full_objective_loss(
        self,
        sampled: BlockwiseDFInputs,
        conditional_dict: dict,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute mean(L1..L21) using clean-cache/noisy-query dual streams."""
        with _checkpoint_without_functional_cache_cycles():
            flow_pred, x0_pred = self.generator(
                noisy_image_or_video=sampled.noisy,
                clean_x=sampled.clean,
                conditional_dict=conditional_dict,
                timestep=sampled.timestep,
                viewmats=viewmats,
                Ks=Ks,
                rolling_tf_r4=True,
                num_target_blocks=self.total_blocks,
                recent_blocks=self.recent_blocks,
                retain_anchor=self.retain_anchor,
            )
        loss, per_block = self.reduce_target_losses(flow_pred, sampled)
        diagnostics = self.generator.model._last_rolling_tf_r4_diagnostics
        expected_active = int(self.retain_anchor) + 4 * min(self.total_blocks - 1, self.recent_blocks) + 4
        expected_cached = int(self.retain_anchor) + 4 * min(self.total_blocks, self.recent_blocks)
        required = {
            "num_target_blocks": self.total_blocks,
            "recent_blocks": self.recent_blocks,
            "active_context_max_latents": expected_active,
            "cached_latents": expected_cached,
            "clean_cache_insertions": self.total_blocks,
            "noisy_history_cache_blocks": 0,
            "rolling_cache_reused": True,
            "full_bptt": True,
            "anchor_permanent": self.retain_anchor,
            "final_direct_anchor_kv_present": self.retain_anchor,
            "anchor_timestep_zero": True,
            "queue_order_valid": True,
            "queue_evictions": max(0, self.total_blocks - self.recent_blocks),
            "absolute_positions": True,
        }
        for name, expected in required.items():
            if diagnostics.get(name) != expected:
                raise RuntimeError(
                    f"TF-R{self.recent_blocks} diagnostic "
                    f"{name}={diagnostics.get(name)!r}, "
                    f"expected {expected!r}"
                )
        return loss, {
            "x0_pred": x0_pred.detach(),
            "block_losses": per_block.detach(),
            "block_timestep_indices": sampled.block_timestep_index.detach(),
            "block_timesteps": sampled.timestep[:, 1::self.block_size].detach(),
            "anchor_loss": 0.0,
            "direct_loss_blocks": self.total_blocks,
            **diagnostics,
        }
