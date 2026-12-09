import hashlib
import json
import os
from pathlib import Path


def autocast():
    import torch
    return torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def load_tensor_file(path):
    """Load a prompt embedding (*.pt holding {'embedding': tensor}) or a safetensors file."""
    import torch
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(path, map_location='cpu', weights_only=True)


def entry_to(entry, device='cuda'):
    import torch
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in entry.items()}
