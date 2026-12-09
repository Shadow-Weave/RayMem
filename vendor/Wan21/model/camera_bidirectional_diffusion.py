"""Camera-controlled bidirectional diffusion model with a clean anchor.

Inherits from BidirectionalDiffusion and only overrides:
1. Model initialization (WanDiffusionWrapper with use_camera=True)
2. generator_loss to pass viewmats/Ks to the generator
3. latent frame 0 stays clean and is excluded from the diffusion loss
"""

from typing import Optional, Tuple
import torch

from model.bidirectional_diffusion import BidirectionalDiffusion
from wan_utils.wan_wrapper import WanDiffusionWrapper


class CameraBidirectionalDiffusion(BidirectionalDiffusion):
    @staticmethod
    def _inject_clean_anchor(
        noisy_latents: torch.Tensor,
        initial_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Replace the prefix with clean conditioning latents, out of place."""
        if initial_latent is None:
            raise ValueError("clean_first_frame_anchor requires initial_latent")
        if initial_latent.ndim != noisy_latents.ndim:
            raise ValueError(
                f"anchor ndim {initial_latent.ndim} != latent ndim {noisy_latents.ndim}"
            )
        if initial_latent.shape[0] != noisy_latents.shape[0]:
            raise ValueError("anchor and target batch sizes differ")
        if initial_latent.shape[1] < 1 or initial_latent.shape[1] >= noisy_latents.shape[1]:
            raise ValueError("anchor must contain at least one but fewer than all frames")
        if initial_latent.shape[2:] != noisy_latents.shape[2:]:
            raise ValueError("anchor and target latent shapes differ")
        return torch.cat(
            [initial_latent.to(noisy_latents), noisy_latents[:, initial_latent.shape[1] :]],
            dim=1,
        )

    @staticmethod
    def _target_only_flow_loss(
        flow_pred: torch.Tensor,
        training_target: torch.Tensor,
        weight: torch.Tensor,
        anchor_frames: int,
    ) -> torch.Tensor:
        """Compute flow loss only on frames following the clean prefix."""
        from algorithms.flow_matching import flow_matching_loss

        if not 0 < anchor_frames < flow_pred.shape[1]:
            raise ValueError(f"invalid anchor frame count: {anchor_frames}")
        return flow_matching_loss(
            flow_pred[:, anchor_frames:],
            training_target[:, anchor_frames:],
            weight=weight[:, anchor_frames:],
        )

    def _initialize_models(self, args, device):
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=False
        )
        assert self.generator.use_camera is True
        self.generator.model.requires_grad_(True)

        from wan_utils.wan_wrapper import WanTextEncoder, WanVAEWrapper
        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        viewmats: Optional[torch.Tensor] = None,
        Ks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        noise = torch.randn_like(clean_latent)
        batch_size, num_frame = image_or_video_shape[:2]

        index = self._get_timestep(
            0,
            self.scheduler.num_train_timesteps,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True,
        )
        timestep = self.scheduler.timesteps[index].to(
            dtype=self.dtype, device=self.device
        )
        noisy_latents = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, (batch_size, num_frame))
        training_target = self.scheduler.training_target(
            clean_latent, noise, timestep
        )

        # Wan's bidirectional T2V model has one shared timestep embedding for
        # the clip. Keep that target timestep, but replace the first latent's
        # value with a genuinely clean prefix. This preserves strict loading of
        # the official Stage 0 architecture while giving all target tokens
        # bidirectional access to the visual world initializer.
        noisy_latents = self._inject_clean_anchor(noisy_latents, initial_latent)
        anchor_frames = initial_latent.shape[1]

        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            viewmats=viewmats,
            Ks=Ks,
        )

        weight = self.scheduler.training_weight(timestep).unflatten(
            0, (batch_size, num_frame)
        )
        weight = weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        loss = self._target_only_flow_loss(
            flow_pred, training_target, weight, anchor_frames=anchor_frames
        )

        return loss, {
            "x0": clean_latent.detach(),
            "x0_pred": x0_pred.detach(),
            "anchor_input": noisy_latents[:, :anchor_frames].detach(),
            "anchor_frames": anchor_frames,
        }
