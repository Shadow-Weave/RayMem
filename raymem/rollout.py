"""Generate-write-read loop (Algorithm 1 of the paper).

Inputs are only the seed image, the commanded cameras and a text embedding;
no ground-truth frame after the seed is ever read.

For each block b = 1..B:
  read   memory for the four target cameras of block b (from block 2 on)
  denoise the block with 20 UniPC steps, classifier-free guidance 3
  commit the clean block to the KV window
  write  the last frame of every latent frame (4 per block) into memory
"""
import gc
import json
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from raymem import paths
from raymem.common import autocast, entry_to, load_tensor_file, sha256, write_json
from raymem.generator import Generator
from raymem.memory import make_memory
from raymem.packing import read_pair

SAMPLING_STEPS = 20
GUIDANCE = 3.
SHIFT = 5.


def save_video(path, frames, fps=16):
    import shutil
    if shutil.which('ffmpeg') is None:
        print('ffmpeg not found: skipping mp4, frames are saved in frames.npz')
        return
    h, w = frames.shape[1:3]
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                    '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264', '-crf', '20',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], input=frames.tobytes(), check=True)


def resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


class Runner:
    """Holds the generator and the VAE; runs one trajectory per call."""

    def __init__(self, weights, memory='raymem', params_path=None):
        from wan_utils.wan_wrapper import WanVAEWrapper
        torch.set_num_threads(3)
        self.memory, self.params_path = memory, params_path
        self.model = Generator(weights).to('cuda', torch.bfloat16).eval()
        self.enc = WanVAEWrapper().to('cuda', torch.bfloat16).eval()
        self.dec = WanVAEWrapper().to('cuda', torch.bfloat16).eval()
        self.uncond = load_tensor_file(paths.ASSETS / 'text' / 'empty.safetensors')['embedding'].to('cuda', torch.bfloat16)
        self.scales = json.loads((paths.CONFIGS / 'scales.json').read_text())
        self.depth = None
        if memory == 'depthmem':
            from raymem.depth.da3 import DA3Depth
            self.depth = DA3Depth()

    def encode(self, im):
        x = torch.from_numpy(np.ascontiguousarray(im)).to('cuda', torch.bfloat16).permute(2, 0, 1)[None, :, None] / 127.5 - 1
        with autocast():
            return self.enc.encode_to_latent(x).to(torch.bfloat16)

    def decode(self, z):
        ims = []
        for zz in z.split(1, dim=1):
            with autocast():
                out = self.dec.decode_to_pixel(zz, use_cache=True)
            ims.append(((out[0].float().clamp(-1, 1).permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).round().astype('uint8'))
        return np.concatenate(ims)

    @torch.no_grad()
    def run(self, case, dest, seed=41, num_blocks=20, case_root=paths.ASSETS):
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        seed_path = resolve(case['seed_path'], case_root)
        assert sha256(seed_path) == case['seed_sha256'], f'seed image checksum mismatch: {seed_path}'
        seed_rgb = np.array(Image.open(seed_path).convert('RGB'))
        cams = np.load(resolve(case['camera_path'], case_root))
        v, k = cams['viewmats'], cams['Ks']
        assert len(v) >= 1 + 4 * num_blocks, f'{case["id"]}: cameras cover {(len(v) - 1) // 4} blocks, {num_blocks} requested'
        vm = torch.from_numpy(v)[None].to('cuda')
        ks = torch.from_numpy(k)[None].to('cuda')
        prompt = load_tensor_file(resolve(case['prompt_path'], case_root))['embedding'].to('cuda', torch.bfloat16)

        anchor = self.encode(seed_rgb)
        noise = torch.randn((1, 4 * num_blocks, 16, 44, 80), generator=torch.Generator().manual_seed(seed)).to('cuda', torch.bfloat16)
        chunks, frames, started = [anchor.cpu()], [seed_rgb[None]], time.time()

        env = case.get('trajectory', case.get('source_group', '')).rsplit('_', 1)[0]
        scale = self.scales.get(env, float(np.median(list(self.scales.values()))))
        bank = make_memory(self.memory, scale=scale, params_path=self.params_path)
        recent_rgb = deque([(seed_rgb, v[0], k[0])], maxlen=8)

        self.dec.model.clear_cache()
        self.decode(anchor)
        with autocast():
            cs = self.model.begin(anchor, prompt, vm, ks)
            us = self.model.begin(anchor, self.uncond, vm, ks)
        storage = []
        for b in range(1, num_blocks + 1):
            st, cutoff, entry = 1 + 4 * (b - 1), 16 * (b - 1), None
            if bank is not None and b >= 2:
                entry, _ = read_pair(bank, v[st:st + 4], k[st:st + 4], cutoff)
                entry = entry_to(entry)
            solver = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
            solver.set_timesteps(SAMPLING_STEPS, device='cuda', shift=SHIFT)
            z = noise[:, 4 * (b - 1):4 * b].clone()
            for tval in solver.timesteps:
                t = tval * torch.ones((1, 4), device='cuda')
                with autocast():
                    c = self.model.predict(cs, z, t, vm, ks, b, entry)
                    u = self.model.predict(us, z, t, vm, ks, b, entry)
                    z = solver.step(u + GUIDANCE * (c - u), tval, z, return_dict=False)[0]
            assert torch.isfinite(z).all()
            rgb = self.decode(z)
            assert len(rgb) == 16
            with autocast():
                self.model.commit(cs, z, b, vm, ks)
                self.model.commit(us, z, b, vm, ks)
            if bank is not None:
                for i in (3, 7, 11, 15):
                    stamp = cutoff + i + 1
                    zz = self.encode(rgb[i])[0, 0].float().cpu().numpy().astype(np.float16)
                    self._write(bank, rgb[i], v[stamp // 4], k[stamp // 4], stamp, zz, recent_rgb)
                storage.append(int(bank.payload_bytes()) if hasattr(bank, 'payload_bytes') else None)
            chunks.append(z.cpu())
            frames.append(rgb)
            del z, c, u, entry
            gc.collect()

        latent = torch.cat(chunks, 1)
        rgb = np.concatenate(frames)
        if case.get('num_frames') and num_blocks == case.get('num_blocks'):
            rgb = rgb[:int(case['num_frames'])]
        torch.save({'latent': latent}, dest / 'latent.pt')
        np.savez_compressed(dest / 'frames.npz', frames=rgb)
        save_video(dest / 'video.mp4', rgb)
        write_json(dest / 'meta.json', {'case': case['id'], 'memory': self.memory, 'seed': seed, 'num_blocks': num_blocks,
                                        'sampling_steps': SAMPLING_STEPS, 'guidance': GUIDANCE, 'shift': SHIFT,
                                        'frames': int(len(rgb)), 'memory_payload_bytes': storage,
                                        'seconds': round(time.time() - started, 1)})
        del cs, us, bank, frames, chunks
        gc.collect()
        torch.cuda.empty_cache()
        return dest

    def _write(self, bank, frame, view, k, stamp, z, recent_rgb):
        if self.memory == 'framelib':
            bank.write(frame, view, k, stamp, z)
            return
        if self.memory != 'depthmem':
            bank.write(None, view, k, stamp, z)
            return
        from raymem.depth.alignment import align_causal, patch_ranges
        raw_depth = self.depth([frame])[0]
        aligned, _ = align_causal(raw_depth, frame, view, k, bank, list(recent_rgb), depth_model=self.depth)
        bank.write(patch_ranges(aligned, k), view, k, stamp, z)
        recent_rgb.append((frame, view, k))
