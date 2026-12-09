"""Camera-controlled causal diffusion model (Stage 1 AR).

Inherits from CausalDiffusion and only overrides:
1. Model initialization (WanDiffusionWrapper with use_camera=True)
2. generator_loss to pass viewmats/Ks to the generator
"""

from typing import Optional, Tuple
import torch

from model.diffusion import CausalDiffusion
from wan_utils.wan_wrapper import WanDiffusionWrapper


class CameraCausalDiffusion(CausalDiffusion):
    @staticmethod
    def _inject_clean_anchor(noisy_latents, initial_latent):
        if initial_latent is None or initial_latent.shape[1] != 1:
            raise ValueError("Stage1 v2 requires exactly one clean anchor latent")
        if (initial_latent.shape[0] != noisy_latents.shape[0] or
                initial_latent.shape[2:] != noisy_latents.shape[2:]):
            raise ValueError("anchor and video latent shapes are incompatible")
        return torch.cat(
            [initial_latent.to(noisy_latents), noisy_latents[:, 1:]], dim=1
        )

    @staticmethod
    def _target_only_flow_loss(flow_pred, training_target, weight):
        from algorithms.flow_matching import flow_matching_loss
        return flow_matching_loss(
            flow_pred[:, 1:], training_target[:, 1:], weight=weight[:, 1:]
        )

    def _initialize_models(self, args, device):
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True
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
        batch_size, num_frame = image_or_video_shape[:2]
        if not self.independent_first_frame:
            raise ValueError(
                "Stage1 anchor training requires independent_first_frame=true"
            )
        if (num_frame != clean_latent.shape[1] or
                (num_frame - 1) % self.num_frame_per_block):
            raise ValueError(
                f"invalid anchor/block geometry: frames={num_frame}, "
                f"block={self.num_frame_per_block}"
            )

        if not self.teacher_forcing:
            from model.standard_df import (
                dense_target_block_losses,
                sample_blockwise_df_inputs,
            )

            if initial_latent is None or not torch.equal(
                initial_latent.to(clean_latent), clean_latent[:, :1]
            ):
                raise ValueError("standard DF requires the sample's exact clean anchor")
            sampled = sample_blockwise_df_inputs(
                clean_latent,
                self.scheduler,
                block_size=self.num_frame_per_block,
                min_timestep_index=0,
                max_timestep_index=self.scheduler.num_train_timesteps,
            )
            flow_pred, x0_pred = self.generator(
                noisy_image_or_video=sampled.noisy,
                conditional_dict=conditional_dict,
                timestep=sampled.timestep,
                clean_x=None,
                aug_t=None,
                viewmats=viewmats,
                Ks=Ks,
            )
            loss, per_block = dense_target_block_losses(
                flow_pred,
                sampled.target,
                sampled.weight,
                block_size=self.num_frame_per_block,
            )
            unweighted_blocks = []
            positive_weight_blocks = []
            for start in range(1, num_frame, self.num_frame_per_block):
                stop = start + self.num_frame_per_block
                unweighted_blocks.append(
                    (
                        flow_pred[:, start:stop].float()
                        - sampled.target[:, start:stop].float()
                    ).square().mean()
                )
                positive_weight_blocks.append(
                    bool((sampled.weight[:, start:stop] > 0).any().item())
                )
            return loss, {
                "x0": clean_latent.detach(),
                "x0_pred": x0_pred.detach(),
                "anchor_input": sampled.noisy[:, :1].detach(),
                "anchor_loss": 0.0,
                "direct_loss_blocks": int(per_block.numel()),
                "block_losses": per_block.detach(),
                "unweighted_block_losses": torch.stack(
                    unweighted_blocks
                ).detach(),
                "positive_weight_blocks": tuple(positive_weight_blocks),
                "block_timestep_indices": sampled.block_timestep_index.detach(),
                "block_timesteps": sampled.timestep[
                    :, 1::self.num_frame_per_block
                ].detach(),
                "timestep_shape": tuple(sampled.timestep.shape),
                "noise_shape": tuple(sampled.noise.shape),
            }

        from algorithms.flow_matching import flow_matching_loss

        noise = torch.randn_like(clean_latent)

        index = self._get_timestep(
            0,
            self.scheduler.num_train_timesteps,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=False
        )
        timestep = self.scheduler.timesteps[index].to(dtype=self.dtype, device=self.device)
        noisy_latents = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1)
        ).unflatten(0, (batch_size, num_frame))
        training_target = self.scheduler.training_target(clean_latent, noise, timestep)
        noisy_latents = self._inject_clean_anchor(noisy_latents, initial_latent)
        timestep = timestep.clone()
        timestep[:, 0] = 0

        if self.noise_augmentation_max_timestep > 0:
            index_clean_aug = self._get_timestep(
                self.noise_augmentation_max_timestep,
                1000,
                image_or_video_shape[0],
                image_or_video_shape[1],
                self.num_frame_per_block,
                uniform_timestep=False
            )
            timestep_clean_aug = self.scheduler.timesteps[index_clean_aug].to(dtype=self.dtype, device=self.device)
            clean_latent_aug = self.scheduler.add_noise(
                clean_latent.flatten(0, 1),
                noise.flatten(0, 1),
                timestep_clean_aug.flatten(0, 1)
            ).unflatten(0, (batch_size, num_frame))
        else:
            clean_latent_aug = clean_latent
            timestep_clean_aug = None

        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clean_x=clean_latent_aug if self.teacher_forcing else None,
            aug_t=timestep_clean_aug if self.teacher_forcing else None,
            viewmats=viewmats,
            Ks=Ks,
        )
        weight = self.scheduler.training_weight(timestep).unflatten(0, (batch_size, num_frame))
        weight = weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        loss = self._target_only_flow_loss(flow_pred, training_target, weight)

        return loss, {
            "x0": clean_latent.detach(),
            "x0_pred": x0_pred.detach(),
            "anchor_input": noisy_latents[:, :1].detach(),
            "target_frames": num_frame - 1,
        }
