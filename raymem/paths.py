"""Filesystem layout. Every location can be overridden by an environment variable."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / 'vendor'
ASSETS = REPO / 'assets'
CONFIGS = REPO / 'configs'

# Wan2.1-T2V-1.3B from the official release (config, diffusion weights, VAE).
WAN_DIR = Path(os.environ.get('RAYMEM_WAN_DIR', REPO / 'checkpoints' / 'Wan2.1-T2V-1.3B'))
# RayMem / baseline generator weights (*.safetensors).
WEIGHTS_DIR = Path(os.environ.get('RAYMEM_WEIGHTS_DIR', REPO / 'checkpoints'))
# Depth Anything 3 (only for the DepthMem baseline).
DA3_DIR = Path(os.environ.get('RAYMEM_DA3_DIR', REPO / 'checkpoints' / 'DA3-LARGE'))
DA3_SRC = Path(os.environ.get('RAYMEM_DA3_SRC', REPO / 'third_party' / 'Depth-Anything-3' / 'src'))

for p in (VENDOR / 'Wan21', VENDOR / 'shared'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
