"""Memory implementations. One name per method; all share the write/read contract.

    raymem     ray-patch records addressed by the observation ray (ours)
    none       no memory: the generator only sees its recent KV window
    framelib   frame library: every generated frame, retrieved by view overlap
    depthmem   the same records addressed by a 3D point from estimated depth
"""
from pathlib import Path

from raymem import paths

METHODS = ('raymem', 'none', 'framelib', 'depthmem')


def _params(name, path):
    import json
    path = Path(path) if path else paths.CONFIGS / f'{name}.json'
    return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith('_')}


def make_memory(method, scale=1., params_path=None):
    if method not in METHODS:
        raise ValueError(f'unknown memory {method!r}; choose from {METHODS}')
    if method == 'raymem':
        from raymem.memory.raymem_bank import Bank
        return Bank(scale=scale, **_params('raymem', params_path))
    if method == 'depthmem':
        from raymem.memory.depthmem_bank import Bank
        return Bank(scale=scale, **_params('depthmem', params_path))
    if method == 'framelib':
        from raymem.memory.framelib_bank import FrameLibBank
        return FrameLibBank(scale=scale, rule='cam')
    return None
