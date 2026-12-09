"""Turn a bank's read into the four memory slots the generator consumes.

Slot layout: [4, 22, 40] patches, one slot per virtual keyframe. Every token
keeps its own source time, pixel and camera; the slot index is only a container.
"""
import numpy as np
import torch


def pack(raw, cutoff):
    valid = np.asarray(raw['valid'], bool)
    st = np.full((4, 22, 40), -1, np.int16)
    uv = st.copy()
    vm = np.broadcast_to(np.eye(4, dtype=np.float32), (4, 22, 40, 4, 4)).copy()
    ks = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 22, 40, 3, 3)).copy()
    st[valid] = raw['donor_stamps'][valid]
    uv[valid] = raw['donor_patch_ids'][valid]
    vm[valid] = raw['source_viewmats'][valid]
    ks[valid] = raw['source_Ks'][valid]
    assert ((st[valid] >= 0) & (st[valid] <= cutoff) & (st[valid] % 4 == 0)).all()
    positions = np.zeros((1, 4), np.int64)
    token_pos = np.zeros((1, 3520, 3), np.int64)
    for slot in range(4):
        m = valid[slot]
        positions[0, slot] = int(st[slot][m].max() // 4) if m.any() else 0
    token_pos[0, :, 0] = np.maximum(st.reshape(-1), 0) // 4
    token_pos[0, :, 1] = np.maximum(uv.reshape(-1), 0) // 40
    token_pos[0, :, 2] = np.maximum(uv.reshape(-1), 0) % 40
    return {'latent': torch.from_numpy(raw['latent'].copy()).to(torch.bfloat16),
            'valid': torch.from_numpy(valid.copy()),
            'token_vm': torch.from_numpy(vm.reshape(1, 3520, 4, 4)),
            'token_ks': torch.from_numpy(ks.reshape(1, 3520, 3, 3)),
            'positions': torch.from_numpy(positions),
            'token_positions': torch.from_numpy(token_pos),
            'donor_stamps': torch.from_numpy(st),
            'donor_uv': torch.from_numpy(uv),
            'cutoff': cutoff}


def read_pair(bank, views, ks, cutoff):
    raw = bank.read(views, ks, cutoff)
    return pack(raw, cutoff), raw['meta']
