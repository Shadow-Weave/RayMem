<div align="center">

# RayMem: Ray-Indexed Memory for Consistent Video World Models

[![Checkpoints](https://img.shields.io/badge/🤗%20HuggingFace-RayMem-yellow.svg)](https://huggingface.co/Shadow-Weave/RayMem)
[![Paper](https://img.shields.io/badge/arXiv-2612.13043-b31b1b.svg)](https://arxiv.org/abs/2612.13043)
[![Project Page](https://img.shields.io/badge/Project%20Page-Website-4b44ce.svg)](https://shadow-weave.github.io/RayMem/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

*A depth-free, ray-indexed memory for consistent autoregressive video world models.*

<img src="docs/figures/demo.gif" width="86%" alt="20s out-and-back revisit comparison: No memory vs RayMem"/>
<br/>
<sub><b>20 s out-and-back rollout</b>: <b>No memory</b> drifts, while <b>RayMem</b> preserves the courtyard.</sub>

</div>

---

## Overview

**RayMem** is a memory mechanism for autoregressive video world models. It stores past observations as **ray-patch records**—latent patches addressed directly by the observation rays derived from commanded camera poses—so neither writing nor reading relies on depth estimation.

- **Depth-free patch addressing**: Addresses individual latent patches by exact camera rays rather than whole-frame poses (2D) or estimated 3D points (3D).
- **Scene-dependent storage**: Merges redundant observations whose rays and latents agree, averaging **4.1 MB** after 20 s (vs. 9.0 MB for 2D frame libraries) and plateauing at **4.9–9.7 MB** over 60 s revisits.
- **Revisit consistency**: On 104 20 s test trajectories with Wan2.1-1.3B, RayMem improves revisit PSNR by **+1.1 dB** over 2D frame-library memory and **+2.6 dB** over 3D depth-based baselines at **12.05 GiB** peak VRAM.
- **Out-of-domain evaluation**: Reaches **69.52** Overall on the 720-case Orbia benchmark with a 1.3B generator.

<p align="center">
  <img src="docs/figures/teaser.png" width="96%" alt="RayMem Overview and Revisit Accuracy"/>
</p>

---

## Showcase

<p align="center">
  <img src="docs/figures/qualitative.png" width="96%" alt="Qualitative Comparison Across Baselines"/>
  <br/>
  <sub>First-visit vs. revisit comparison on ClothingStore (out-and-back) and ContainerYard (loop).</sub>
</p>

<p align="center">
  <img src="docs/figures/storage_60s.png" width="48%" alt="Persistent Memory Storage Over 60s"/>
  <br/>
  <sub>Persistent memory size over 60 s rollouts: RayMem scales with the explored scene rather than rollout time.</sub>
</p>

For interactive video comparisons across 20 s, 60 s, and Orbia trajectories, see the [Project Page](https://shadow-weave.github.io/RayMem/).

---

## Released Checkpoints

All four inference checkpoints are available on [Hugging Face](https://huggingface.co/Shadow-Weave/RayMem):

| Method (`--method`) | Checkpoint | Description |
|---|---|---|
| `raymem` | `raymem.safetensors` | **RayMem (Ours)** — ray-patch memory |
| `nomem` | `nomem.safetensors` | No-memory baseline (recent KV window only) |
| `framelib` | `framelib.safetensors` | 2D frame-library baseline (Context-as-Memory retrieval) |
| `depthmem` | `depthmem.safetensors` | 3D depth-addressed memory baseline (uses Depth Anything 3) |

---

## Quick Start

### 1. Installation

Python 3.10+, CUDA-enabled PyTorch, FlashAttention 2, and `ffmpeg` are required:

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

*(Optional, only for `--method depthmem`)*:

```bash
pip install omegaconf timm
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git third_party/Depth-Anything-3
```

### 2. Download Checkpoints

1. Download the official [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) checkpoint into `checkpoints/Wan2.1-T2V-1.3B` (or set `RAYMEM_WAN_DIR`).
2. Download the RayMem & baseline weights from Hugging Face:

```bash
python scripts/download_weights.py --dir checkpoints
```

*(Optional for `--method depthmem`)*: place `DA3-LARGE` under `checkpoints/DA3-LARGE` (or set `RAYMEM_DA3_DIR` / `RAYMEM_DA3_SRC`).

### 3. Run Built-in Demos

Four representative demos are bundled in `assets/demos/`:

| Demo ID | Scene | Duration | Trajectory |
|---|---|---|---|
| `feudal_japan_return_20s` | FeudalJapan | 20 s (20 blocks) | Out-and-back return |
| `clothing_store_return_20s` | ClothingStore | 20 s (20 blocks) | Out-and-back return |
| `feudal_japan_loop_60s` | FeudalJapan | 60 s (60 blocks) | Two-lap loop |
| `orbia_peek_22s` | Orbia | 22.25 s (23 blocks) | Peek-occlude-retract |

```bash
python infer.py --list
python infer.py --method raymem --demo feudal_japan_return_20s --out outputs/
python infer.py --method raymem --demo clothing_store_return_20s --out outputs/
python infer.py --method raymem --demo feudal_japan_loop_60s --out outputs/
python infer.py --method raymem --demo orbia_peek_22s --out outputs/

# Compare baselines on the same demo
python infer.py --method nomem    --demo feudal_japan_return_20s --out outputs/
python infer.py --method framelib --demo feudal_japan_return_20s --out outputs/
python infer.py --method depthmem --demo feudal_japan_return_20s --out outputs/
```

Outputs are saved to `outputs/<method>/<demo_id>/` (`video.mp4`, `frames.npz`, `latent.pt`, and `meta.json`).

<details>
<summary><b>Environment Variables & Repository Structure</b></summary>

| Variable | Default | Description |
|---|---|---|
| `RAYMEM_WAN_DIR` | `./checkpoints/Wan2.1-T2V-1.3B` | Official Wan2.1-T2V-1.3B directory |
| `RAYMEM_WEIGHTS_DIR` | `./checkpoints` | Directory containing `*.safetensors` weights |
| `RAYMEM_DA3_DIR` | `./checkpoints/DA3-LARGE` | Depth Anything 3 weights (`depthmem` only) |
| `RAYMEM_DA3_SRC` | `./third_party/Depth-Anything-3/src` | Depth Anything 3 source (`depthmem` only) |

```text
RayMem/
├── infer.py                    # Inference CLI for built-in demos
├── configs/                    # RayMem, DepthMem, and scene scale configs
├── assets/                     # Bundled demo seed images, cameras, and text embeddings
├── docs/figures/               # Visual assets for README
├── scripts/download_weights.py # Hugging Face weight downloader
├── raymem/                     # Generator, attention, packing, rollout, memory banks, DA3 depth
└── vendor/                     # Minimal Wan2.1 inference runtime
```

</details>

---

## Citation

```bibtex
@article{raymem2026,
  title         = {RayMem: Ray-Indexed Memory for Consistent Video World Models},
  year          = {2026},
  eprint        = {2612.13043},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.13043}
}
```

---

## License & Acknowledgements

Released under the [Apache License 2.0](LICENSE). Built upon [Wan2.1](https://github.com/Wan-Video/Wan2.1); evaluation trajectories and benchmarks use [Context-as-Memory](https://arxiv.org/abs/2506.03141) and [Orbia](https://arxiv.org/abs/2610.20693), and the `depthmem` baseline uses [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3).
