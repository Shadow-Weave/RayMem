"""Offline-ready DA3 depth-only adapter, using the official model and preprocessing.

No export stack, alternative checkpoint, architecture change, or estimator training.
Each image is inferred independently (B=N=1), avoiding future views and
batch-shape-dependent BF16 numerical differences between cache and rollout.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_model

from raymem import paths

if paths.DA3_SRC.is_dir() and str(paths.DA3_SRC) not in sys.path:
    sys.path.insert(0, str(paths.DA3_SRC))

from depth_anything_3.cfg import create_object
from depth_anything_3.utils.io.input_processor import InputProcessor


class DA3Depth:
    def __init__(self, model_dir=None, device='cuda', process_res=504):
        model_dir = Path(model_dir or paths.DA3_DIR)
        assert (model_dir / 'config.json').is_file() and (model_dir / 'model.safetensors').is_file(), (
            f'DA3 checkpoint not found in {model_dir}; set RAYMEM_DA3_DIR to your DA3-LARGE directory'
        )
        cfg = json.loads((model_dir / 'config.json').read_text())
        self.model = create_object(OmegaConf.create(cfg['config']))
        # DA3 shares auxiliary LayerNorm modules across pyramid levels.
        # Safetensors removes duplicate aliases on save; load_model restores
        # shared tensors with strict checking, whereas load_file + load_state_dict
        # incorrectly reports the deduplicated aliases as missing parameters.
        wrapper = torch.nn.Module()
        wrapper.add_module('model', self.model)
        missing, unexpected = load_model(wrapper, str(model_dir / 'model.safetensors'),
                                        strict=True, device='cpu')
        assert not missing and not unexpected
        self.model.to(device).eval()
        self.device = device
        self.process_res = process_res
        self.preprocess = InputProcessor()

    @torch.inference_mode()
    def __call__(self, images):
        if len(images) > 1:
            return [self([image])[0] for image in images]
        assert len(images) == 1
        batch, _, _ = self.preprocess(images, process_res=self.process_res,
                                      process_res_method='upper_bound_resize', num_workers=1)
        batch = batch[:, None].to(self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = self.model(batch, infer_gs=False)
        depth = prediction['depth'].float().cpu().numpy().reshape(len(images), *batch.shape[-2:])
        assert np.isfinite(depth).all() and (depth > 0).all()
        return [cv2.resize(d, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
                for d, image in zip(depth, images)]

    @torch.inference_mode()
    def posed_pair_reference(self, previous_rgb, current_rgb, previous_view,
                             current_view, previous_k, current_k, return_confidence=False):
        """DA3's native posed inference on two already observed images.

        Match official API preprocessing, pose normalization and input-scale
        alignment. For two cameras the Sim(3) scale is exactly the baseline
        length ratio; no RGB/point-cloud state or oracle depth is retained.
        """
        images = [previous_rgb, current_rgb]
        views = np.stack([previous_view, current_view]).astype(np.float32)
        intrinsics = np.stack([previous_k, current_k]).astype(np.float32)
        for i, image in enumerate(images):
            intrinsics[i, 0] *= image.shape[1]
            intrinsics[i, 1] *= image.shape[0]
        batch, exts, ints = self.preprocess(images, extrinsics=views,
                                           intrinsics=intrinsics,
                                           process_res=self.process_res,
                                           process_res_method='upper_bound_resize',
                                           num_workers=1)
        from depth_anything_3.utils.geometry import affine_inverse
        exts = exts[None].to(self.device)
        normalized = exts @ affine_inverse(exts[:, :1])
        translations = affine_inverse(normalized)[..., :3, 3]
        median_dist = torch.median(translations.norm(dim=-1)).clamp(min=.1)
        normalized[..., :3, 3] /= median_dist
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = self.model(batch[None].to(self.device), normalized,
                                    ints[None].to(self.device), infer_gs=False)
        estimated = prediction['extrinsics'][0].float().cpu().numpy()
        centers_gt = [-v[:3, :3].T @ v[:3, 3] for v in views]
        centers_est = [-v[:3, :3].T @ v[:3, 3] for v in estimated]
        baseline_gt = float(np.linalg.norm(centers_gt[1] - centers_gt[0]))
        baseline_est = float(np.linalg.norm(centers_est[1] - centers_est[0]))
        if not np.isfinite([baseline_gt, baseline_est]).all() or min(baseline_gt, baseline_est) <= 1e-6:
            raise RuntimeError('DA3 posed reference has no identifiable camera baseline')
        metric_scale = baseline_gt / baseline_est
        depth = prediction['depth'][0, 1].float().cpu().numpy() * metric_scale
        depth = cv2.resize(depth, (current_rgb.shape[1], current_rgb.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        if not np.isfinite(depth).all() or (depth <= 0).any():
            raise RuntimeError('DA3 posed reference depth is invalid')
        info = dict(reference='DA3_known_pose_causal_pair', GT_baseline=baseline_gt,
                    predicted_baseline=baseline_est, pair_metric_scale=metric_scale)
        if return_confidence:
            confidence = prediction['depth_conf'][0, 1].float().cpu().numpy()
            confidence = cv2.resize(confidence, (current_rgb.shape[1], current_rgb.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
            return depth, confidence, info
        return depth, info
