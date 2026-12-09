"""Unbounded frame-library memory baselines.

Every written frame (native single-image latent, camera) is kept. Reads return 4 whole
past frames as the 4 memory slots, with their true source cameras and token positions,
through the same interface as KeyframeBank / RayMem (raymem.packing.pack).

Retrieval rules
  'cam'  Context-as-Memory style: rank past frames by field-of-view co-visibility with the
         target block's cameras, take the top 4.
  'wm'   WorldMem style: co-visibility plus a small recency bonus, greedy selection that
         skips frames redundant with an already selected frame.

Frames inside the recent KV window (stamp > cutoff-32) are excluded, as for RayMem.
No image matching or depth is used by 'cam'/'wm'.
"""
import numpy as np
from collections import deque
from raymem.memory.pose_bank import center

H, W = 1., 1.          # intrinsics are normalised (fx~1.01, cx=0.5)
FRAME_BYTES = 16 * 44 * 80 * 2


def _grid(nx=16, ny=9):
    xs = (np.arange(nx) + .5) / nx * W
    ys = (np.arange(ny) + .5) / ny * H
    u, v = np.meshgrid(xs, ys)
    return np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 1)


GRID = _grid()


def frustum_points(view, K, scale, depths=(.25, .5, 1, 2, 4)):
    """3D sample points of a camera frustum (world space), depths in units of the scene scale."""
    rays = GRID @ np.linalg.inv(K).T                       # camera-space directions, z=1
    R, t = view[:3, :3], view[:3, 3]
    pts = [(rays * d * scale - t) @ R for d in depths]      # x_w = R^T (x_c - t)
    return np.concatenate(pts, 0)


def visible_fraction(points, view, K):
    pc = points @ view[:3, :3].T + view[:3, 3]
    z = pc[:, 2]
    ok = z > 1e-4
    uv = pc[:, :2] / np.maximum(z[:, None], 1e-4) @ K[:2, :2].T + K[:2, 2]
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return float(ok.mean())


class FrameLibBank:
    def __init__(self, cap=4, latent_mode=True, scale=1., policy='first', rule='cam', depth_fn=None):
        assert rule in ('cam', 'wm', 'vmem')
        self.rule = rule; self.scale = max(float(scale), 1e-6)
        self.frames = {}; self.history = {}; self.last_stamp = 0; self.events = deque(maxlen=1)
        self.depth_fn = depth_fn; self.surfels = []; self.rgb = {}; self.pending = []   # vmem: list of (points[N,3], owner stamp) at 1/8 resolution

    # ---- accounting
    def fixed_bytes(self): return 0
    def payload_bytes(self): return len(self.frames) * FRAME_BYTES
    def surfel_bytes(self): return sum(p.nbytes // 2 + 4 for p, _ in self.surfels)   # stored as fp16 xyz + stamp

    def _lift(self):
        from depth_util import unproject
        new = self.pending; ctx = [s for s in sorted(self.rgb) if s not in new][-4:]; use = ctx + new
        d, c = self.depth_fn.depth([self.rgb[s] for s in use], [self.history[s][0] for s in use], [self.history[s][1] for s in use])
        for i, s in enumerate(use):
            if s not in new: continue
            pts = unproject(d[i], self.history[s][0], self.history[s][1]).astype(np.float32).reshape(176, 320, 3)[2::4, 2::4].reshape(-1, 3)
            self.surfels.append((pts[np.isfinite(pts).all(1)], s))
        self.pending = []
        for s in sorted(self.rgb)[:-4]: del self.rgb[s]
    def bytes(self): return self.payload_bytes() + self.surfel_bytes() + sum(v.nbytes + k.nbytes for v, k in self.history.values())

    def write(self, frame, view, k, stamp, z=None):
        assert stamp == self.last_stamp + 4 and z.shape == (16, 44, 80) and np.isfinite(z).all()
        view = np.array(view, np.float32); k = np.array(k, np.float32)
        self.history[stamp] = (view, k); self.frames[stamp] = z.astype(np.float16); self.last_stamp = stamp
        if self.rule == 'vmem':
            assert self.depth_fn is not None and frame is not None, 'vmem needs RGB and a depth function'
            self.rgb[stamp] = np.asarray(frame, np.uint8); self.pending.append(stamp)
            if len(self.pending) == 4: self._lift()
        event = {'stamp': stamp, 'stored': True, 'reason': 'append', 'evicted': None, 'committed_after_block': (stamp + 15) // 16,
                 'persistent_bytes': self.bytes(), 'fixed_array_bytes': self.fixed_bytes(), 'payload_bytes': self.payload_bytes(),
                 'active_frames': len(self.frames)}
        self.events.append(event); return event

    # ---- retrieval rules
    def _covis(self, views, ks, cands):
        # symmetric frustum co-visibility (target->candidate and candidate->target), averaged over the block's
        # 4 target cameras; a tiny camera-distance term breaks ties toward the nearer past camera
        out = {}
        tv = [(np.asarray(v, np.float64), np.asarray(kk, np.float64)) for v, kk in zip(views, ks)]
        tp = [frustum_points(v, kk, self.scale) for v, kk in tv]
        for s in cands:
            sv, sk = self.history[s][0].astype(np.float64), self.history[s][1].astype(np.float64)
            sp = frustum_points(sv, sk, self.scale)
            c = np.mean([.5 * (visible_fraction(p, sv, sk) + visible_fraction(sp, v, kk)) for p, (v, kk) in zip(tp, tv)])
            d = np.mean([np.linalg.norm(center(sv) - center(v)) for v, _ in tv]) / self.scale
            out[s] = float(c - 1e-3 * d)
        return out

    def _select(self, views, ks, cutoff):
        cands = [s for s in self.frames if s <= cutoff - 32]
        if not cands: return [], {}
        if self.rule == 'vmem': return self._select_vmem(views, ks, cands)
        cov = self._covis(views, ks, cands)
        if self.rule == 'cam':
            order = sorted(cands, key=lambda s: (-cov[s], -s))
            return [s for s in order if cov[s] > 0][:4], cov
        # WorldMem style: score = covis + 0.1 * recency, greedy with redundancy filter
        score = {s: cov[s] + .1 * s / max(cutoff, 1) for s in cands}
        chosen = []
        for s in sorted(cands, key=lambda s: (-score[s], -s)):
            if cov[s] <= 0: continue
            sv = self.history[s][0]
            def near(c):
                cv = self.history[c][0]; r = sv[:3, :3] @ cv[:3, :3].T
                ang = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
                return np.linalg.norm(center(sv) - center(cv)) / self.scale < .1 and ang < 10
            if any(near(c) for c in chosen): continue
            chosen.append(s)
            if len(chosen) == 4: break
        return chosen, cov

    def _select_vmem(self, views, ks, cands):
        """VMem-style read: render the surfels of past frames into each target camera; each frame votes with the
        number of target cells whose front-most surfel it owns; take the 4 frames with most votes."""
        from depth_util import visible_votes
        assert not self.pending
        cset = set(cands); keep = [x for x in self.surfels if x[1] in cset]
        if not keep: return [], {}
        P = np.concatenate([p for p, _ in keep]); O = np.concatenate([np.full(len(p), s, np.int32) for p, s in keep])
        votes = {}
        for v, kk in zip(views, ks):
            for s, c in visible_votes(P, O, np.asarray(v, np.float64), np.asarray(kk, np.float64)).items(): votes[s] = votes.get(s, 0) + c
        order = sorted(votes, key=lambda s: (-votes[s], -s))
        return order[:4], votes

    def read(self, views, ks, cutoff):
        assert self.last_stamp <= cutoff
        out = np.zeros((1, 4, 16, 44, 80), np.float16); valid = np.zeros((4, 22, 40), bool); st = np.full((4, 22, 40), -1, np.int32)
        uv = np.full((4, 22, 40), -1, np.int16)
        vm = np.broadcast_to(np.eye(4, dtype=np.float32), (4, 22, 40, 4, 4)).copy(); km = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 22, 40, 3, 3)).copy()
        chosen, score = self._select(views, ks, cutoff); meta = []
        for j in range(4):
            if j >= len(chosen):
                meta.append({'slot': j, 'valid_tokens': 0, 'sources': [], 'source_count': 0}); continue
            s = int(chosen[j]); assert 0 < s <= cutoff
            out[0, j] = self.frames[s]; valid[j] = True; st[j] = s; uv[j] = np.arange(880).reshape(22, 40); vm[j], km[j] = self.history[s]
            meta.append({'slot': j, 'reference': s, 'score': float(score.get(s, 0)), 'valid_tokens': 880, 'source_count': 1,
                         'sources': [{'stamp': s, 'time': s / 16, 'tokens': 880}]})
        return {'latent': out, 'valid': valid, 'donor_stamps': st, 'donor_patch_ids': uv, 'source_viewmats': vm, 'source_Ks': km, 'meta': meta}

    def snapshot(self):
        return {'charts': [], 'active_frames': len(self.frames), 'rule': self.rule, 'persistent_bytes': self.bytes(), 'fixed_array_bytes': 0,
                'payload_bytes': self.payload_bytes(), 'surfel_bytes': self.surfel_bytes(), 'last_stamp': self.last_stamp,
                'action_history_bytes': sum(v.nbytes + k.nbytes for v, k in self.history.values())}
