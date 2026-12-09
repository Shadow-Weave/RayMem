"""Shared tensor semantics for fixed-length block-wise Diffusion Forcing.

The helpers in this file deliberately contain no model-specific logic.  A
single call samples one noise realization and one timestep per temporal block
for a complete trajectory.  Both the packed 5-second objective and the
sequential Fixed1KV 20-second objective consume the returned tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BlockwiseDFInputs:
    clean: torch.Tensor
    noise: torch.Tensor
    noisy: torch.Tensor
    timestep_index: torch.Tensor
    block_timestep_index: torch.Tensor
    timestep: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor


def sample_blockwise_df_inputs(
    clean: torch.Tensor,
    scheduler,
    *,
    block_size: int = 4,
    min_timestep_index: int = 0,
    max_timestep_index: int | None = None,
    generator: torch.Generator | None = None,
) -> BlockwiseDFInputs:
    """Sample one coherent fixed-length DF realization.

    ``clean`` must use the layout ``[anchor-1 | N x block_size]``.  The anchor
    is returned exactly clean with scalar timestep zero.  Every target block
    receives one independently sampled scheduler index, repeated across the
    block's latent frames.  Noise is sampled once for the whole trajectory, so
    a block later reused as FixedKV Recent has exactly the same noisy value and
    timestep as when it is used as Current.
    """
    if clean.ndim != 5:
        raise ValueError("clean must be [B,F,C,H,W]")
    if block_size <= 0 or clean.shape[1] <= 1:
        raise ValueError("a positive block size and at least one target are required")
    target_frames = clean.shape[1] - 1
    if target_frames % block_size:
        raise ValueError(
            f"expected [anchor-1 | N x {block_size}], got F={clean.shape[1]}"
        )
    max_index = (
        int(scheduler.num_train_timesteps)
        if max_timestep_index is None else int(max_timestep_index)
    )
    min_index = int(min_timestep_index)
    if not 0 <= min_index < max_index <= int(scheduler.num_train_timesteps):
        raise ValueError("invalid scheduler timestep-index interval")

    batch = clean.shape[0]
    blocks = target_frames // block_size
    noise = torch.randn(
        clean.shape,
        device=clean.device,
        dtype=clean.dtype,
        generator=generator,
    )
    block_index = torch.randint(
        min_index,
        max_index,
        (batch, blocks),
        device=clean.device,
        dtype=torch.long,
        generator=generator,
    )
    target_index = block_index.repeat_interleave(block_size, dim=1)
    timestep_index = torch.cat(
        [torch.zeros(batch, 1, device=clean.device, dtype=torch.long), target_index],
        dim=1,
    )
    timestep = scheduler.timesteps[timestep_index].to(
        dtype=clean.dtype, device=clean.device
    )
    noisy = scheduler.add_noise(
        clean.flatten(0, 1),
        noise.flatten(0, 1),
        timestep.flatten(0, 1),
    ).unflatten(0, clean.shape[:2])

    # The permanent initial condition is not a diffusion target.
    noisy = torch.cat([clean[:, :1], noisy[:, 1:]], dim=1)
    timestep = torch.cat(
        [torch.zeros_like(timestep[:, :1]), timestep[:, 1:]], dim=1
    )
    target = scheduler.training_target(clean, noise, timestep)
    weight = scheduler.training_weight(timestep.flatten(0, 1)).unflatten(
        0, timestep.shape
    )[:, :, None, None, None]
    weight = torch.cat([torch.zeros_like(weight[:, :1]), weight[:, 1:]], dim=1)
    return BlockwiseDFInputs(
        clean=clean,
        noise=noise,
        noisy=noisy,
        timestep_index=timestep_index,
        block_timestep_index=block_index,
        timestep=timestep,
        target=target,
        weight=weight,
    )


def dense_target_block_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    *,
    block_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the equal-block mean and each non-anchor block's weighted MSE."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    if prediction.ndim != 5 or (prediction.shape[1] - 1) % block_size:
        raise ValueError("prediction must use [anchor-1 | N x block_size]")
    if weight.shape[:2] != prediction.shape[:2]:
        raise ValueError("weight must be latent-frame aligned")
    losses = []
    for start in range(1, prediction.shape[1], block_size):
        stop = start + block_size
        losses.append(
            (
                (prediction[:, start:stop].float() - target[:, start:stop].float())
                .square()
                * weight[:, start:stop]
            ).mean()
        )
    per_block = torch.stack(losses)
    return per_block.mean(), per_block


def block_latent_slice(block_one_based: int, block_size: int = 4) -> slice:
    if block_one_based < 1:
        raise ValueError("block index is one-based")
    start = 1 + (block_one_based - 1) * block_size
    return slice(start, start + block_size)
