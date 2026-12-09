"""RayMem v2 reference implementation: a flat pool of ray-patch records, no index.

State = one fixed array of P records (latent patch 128 B + source stamp 4 B + source uv 2 B
+ confirm 1 B = 135 B in the final design; this reference keeps a 2 B last-observed field for the 'lro'
retention variant, so 137 B) plus the allowed linear camera history.
Ray (c, d) is recomputed from (stamp, uv) + camera history; cached, not state.

Three rules, each a consequence of the unit being a ray:
  write : a patch merges into a stored record iff same direction (<= theta) and no parallax
          (centres within eps, or centres within rho and latents agree within delta);
          merge keeps the old patch, refreshes last-observed, confirm += 1. Else store.
          rho is the baseline resolution of the stored light field: viewpoints farther apart
          than rho are kept as separate records even if they agree (default 0.25 s = one write
          step; rho=1 s stores only distinct content, rho=0 stores every viewpoint).
  retain: pool full -> evict the record re-observed fewest times (ties: oldest). Default; 'lro' / 'fifo' /
          'random' / 'nsub' / 'value' kept as alternative retention policies.
  read  : a record is visible to a target iff its ray, clipped to the target frustum
          (depth 0..inf, exact plane clipping), is non-empty and its direction is within 60 deg
          of the target axis. Default read_mode='views': slot k = a virtual keyframe, i.e. the
          visible rays rendered (by direction) into the image of the k-th seed past camera;
          seeds are past write cameras facing the target, chosen greedily by how many
          not-yet-presented rays they render. read_mode='direction': slot k = k-th nearest ray
          per target direction. read_mode='frame': v1-style one source frame per slot.
          Tokens always keep their SOURCE time / uv / camera for RoPE / PRoPE; the slot
          position is only a container.
Same packet format as the other memory banks, consumed by raymem.packing.pack().
"""
import numpy as np
from collections import deque

N = 880; PW, PH = 40, 22
BUDGET = 4424080
REC_BYTES = 128 + 4 + 2 + 2 + 1          # Z, stamp, uv, last_seen (in blocks), confirm
SCALAR_BYTES = 512                       # conservative reserve for scalar parameters/counters
CHANNEL_STD_BYTES = 16 * 4

_y, _x = np.mgrid[:PH, :PW]
UV = np.stack([(_x + .5) / PW, (_y + .5) / PH, np.ones_like(_x)], -1).reshape(N, 3).astype(np.float64)

def center(v): return -v[:3, :3].T @ v[:3, 3]
def blocks(z): return z.reshape(16, 22, 2, 40, 2).transpose(1, 3, 0, 2, 4).reshape(N, 64)
def unblocks(z): return z.reshape(22, 40, 16, 2, 2).transpose(2, 0, 3, 1, 4).reshape(16, 44, 80)
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def rays(view, k): return unit(UV @ np.linalg.inv(k).T @ view[:3, :3])

class Bank:
    def __init__(self, cap=4, latent_mode=True, scale=1., policy='raymem',
                 theta_deg=0.7, eps=.1, rho=.25, delta=None, cos_min=.5, recent_exclude=32,
                 margin=.1, channel_std=None, pool=None, retain='confirm', fill=True, cover_discount=.88, zmax=None, seed=0, read_mode='views', same_dir='footprint', anchor='source', seed_sep=0., budget=None):
        self.scale = max(float(scale), 1e-6)
        self.cos_theta = np.cos(np.deg2rad(theta_deg)); self.eps, self.rho, self.delta = eps, rho, delta
        self.cos_min, self.recent_exclude, self.margin = cos_min, recent_exclude, margin
        self.retain, self.fill = retain, fill          # retain: lro | fifo | random | confirm | nsub | value ; fill: fill holes with later frames
        self.cover_discount, self.zmax = cover_discount, zmax; self.rng = np.random.default_rng(seed)
        self.seed_sep = seed_sep     # views read: seed cameras must be >= seed_sep*s apart (4 slots = 4 distinct viewpoints); 0 = no constraint
        self.anchor = anchor         # 'source': no-parallax distance measured to the record's source camera; 'last': to the camera that last re-observed it (chain merging, drift bounded by delta)
        self.same_dir = same_dir     # 'footprint': new ray falls inside the stored patch's own pixel cell in its source camera (no angle parameter); 'cone': angle <= theta
        self.read_mode = read_mode   # 'direction': per target direction the nearest stored rays (slot k = k-th nearest); 'views': slot k = the pool rendered into the k-th seed historical camera (coherent viewpoints); 'frame': v1-style one source frame per slot
        self.channel_std = np.ones(16, np.float32) if channel_std is None else np.asarray(channel_std, np.float32)
        self.budget = BUDGET if budget is None else int(budget)   # 60 s v2: explicit budget from raymem_params.json
        self.P = (self.budget - SCALAR_BYTES - CHANNEL_STD_BYTES) // REC_BYTES if pool is None else int(pool)   # 32,288 records
        self.Z = np.zeros((self.P, 64), np.float16)
        self.stamp = np.full(self.P, -1, np.int32); self.uv = np.zeros(self.P, np.uint16)
        self.last_seen = np.zeros(self.P, np.uint16); self.confirm = np.zeros(self.P, np.uint8)
        self.history = {}; self.last_stamp = 0
        assert self.fixed_bytes() <= self.budget, self.accounting()
        # caches (derivable from state)
        self._c = np.zeros((self.P, 3)); self._d = np.zeros((self.P, 3)); self._zn = np.zeros((self.P, 64), np.float32)
        self.n_alive = 0; self._evicted = 0; self.events = deque(maxlen=1); self._nsub = np.zeros(self.P, np.int32)

    def accounting(self):
        arrays = {'Z': self.Z.nbytes, 'stamp': self.stamp.nbytes, 'uv': self.uv.nbytes, 'last_seen': self.last_seen.nbytes, 'confirm': self.confirm.nbytes, 'channel_std': self.channel_std.nbytes}
        return {'arrays': arrays, 'array_bytes': sum(arrays.values()), 'scalar_reserved_bytes': SCALAR_BYTES, 'fixed_state_bytes': sum(arrays.values()) + SCALAR_BYTES,
                'derived_caches': 'ray centres/directions (_c,_d) and normalised latents (_zn) are recomputable from (history, stamp, uv, Z, channel_std); not state',
                'diagnostics': 'events/last_detail/last_seeds/last_candidates are output only; never read by decisions'}
    def fixed_bytes(self): return self.accounting()['fixed_state_bytes']
    def bytes(self): return self.fixed_bytes() + sum(v.nbytes + k.nbytes for v, k in self.history.values())
    def payload_bytes(self): return int(self.n_alive) * 128

    def _norm(self, raw): return (raw.astype(np.float32).reshape(-1, 16, 4) / self.channel_std[None, :, None]).reshape(-1, 64)

    def _count_siblings(self, alive):
        """nsub[p] = other alive records in the same direction cone whose centres lie within rho (parallax layers / near-duplicates)."""
        D = self._d[alive]; C = self._c[alive]; out = np.zeros(len(alive), np.int32)
        for a in range(0, len(alive), 2048):
            cone = (D[a:a + 2048] @ D.T) >= self.cos_theta
            dist = np.linalg.norm(C[a:a + 2048, None] - C[None], axis=2) <= self.rho * self.scale
            out[a:a + 2048] = (cone & dist).sum(1) - 1
        self._nsub[alive] = out
    def _evict_order(self, m):
        """indices of m records to evict, by retention rule (lowest key first)."""
        alive = np.flatnonzero(self.stamp >= 0)
        r = self.retain
        if r == 'lro':      key = np.lexsort((self.stamp[alive], self.last_seen[alive]))
        elif r == 'fifo':   key = np.argsort(self.stamp[alive], kind='stable')
        elif r == 'random': key = self.rng.permutation(len(alive))
        elif r == 'confirm': key = np.lexsort((self.stamp[alive], self.confirm[alive]))            # never re-observed first, then oldest
        elif r == 'nsub':
            self._count_siblings(alive); key = np.lexsort((self.stamp[alive], -self._nsub[alive]))   # most substitutable first, then oldest
        elif r == 'value':
            self._count_siblings(alive); v = np.log1p(self.confirm[alive].astype(float)) + 1. / (1. + self._nsub[alive]); key = np.lexsort((-self.stamp[alive], v))  # ties: newest first (v1)
        else: raise ValueError(r)
        return alive[key[:m]]

    def write(self, frame, view, k, stamp, z=None):
        assert z.shape == (16, 44, 80) and np.isfinite(z).all()
        view = np.asarray(view, np.float32); k = np.asarray(k, np.float32)
        self.history[stamp] = (view.copy(), k.copy())
        c = center(view.astype(np.float64)); d = rays(view.astype(np.float64), k.astype(np.float64))
        raw = blocks(z).astype(np.float16); zn = self._norm(raw)
        alive = np.flatnonzero(self.stamp >= 0)
        status = np.ones(N, np.uint8)        # 1 new, 2 merged
        det_stamp = np.full(N, -1, np.int32); det_uv = np.full(N, -1, np.int32); det_dc = np.full(N, -1., np.float32); det_kind = np.zeros(N, np.uint8)  # kind 1 same-centre, 2 far+agree
        if len(alive):
            dist = np.linalg.norm(self._c[alive] - c, axis=1) / self.scale       # [A]
            if self.anchor == 'last':
                cl = np.stack([center(self.history[int(t) * 4][0].astype(np.float64)) if int(t) * 4 in self.history else self._c[p] for t, p in zip(self.last_seen[alive], alive)])
                dist = np.minimum(dist, np.linalg.norm(cl - c, axis=1) / self.scale)
            if self.same_dir == 'cone':
                same_dir = (d @ self._d[alive].T) >= self.cos_theta              # [N, A]
            else:
                # footprint: project the new directions into each source camera; same direction iff the direction lands in the stored patch's own cell
                same_dir = np.zeros((N, len(alive)), bool)
                near_alive = np.flatnonzero(dist <= self.rho)
                for s0 in np.unique(self.stamp[alive[near_alive]]):
                    v0, k0 = self.history[int(s0)]; R0 = v0.astype(np.float64)[:3, :3]; k0 = k0.astype(np.float64)
                    Dd = d @ R0.T
                    with np.errstate(divide='ignore', invalid='ignore'):
                        u = k0[0, 0] * Dd[:, 0] / Dd[:, 2] + k0[0, 2]; w = k0[1, 1] * Dd[:, 1] / Dd[:, 2] + k0[1, 2]
                    ok = (Dd[:, 2] > 0) & (u >= 0) & (u < 1) & (w >= 0) & (w < 1)
                    cell = np.where(ok, (w * PH).astype(int).clip(0, PH - 1) * PW + (u * PW).astype(int).clip(0, PW - 1), -1)
                    m = near_alive[self.stamp[alive[near_alive]] == s0]
                    same_dir[:, m] = cell[:, None] == self.uv[alive[m]][None, :].astype(int)
            near = same_dir & (dist <= self.eps)[None]
            cand = same_dir & (dist <= self.rho)[None] & ~near
            if self.delta is not None and cand.any():
                qi, ai = np.nonzero(cand)
                agree = ((zn[qi] - self._zn[alive[ai]]) ** 2).sum(1) <= self.delta
                far = np.zeros_like(cand); far[qi[agree], ai[agree]] = True
            else: far = np.zeros_like(cand)
            match = near | far
            hit = match.any(1)
            # merge target = nearest-centre matching record
            dd = np.where(match, dist[None], np.inf); tgt = alive[np.argmin(dd, 1)]
            for q in np.flatnonzero(hit):
                p = tgt[q]; self.confirm[p] = min(int(self.confirm[p]) + 1, 255); self.last_seen[p] = stamp // 4; status[q] = 2
                det_stamp[q] = self.stamp[p]; det_uv[q] = self.uv[p]; det_dc[q] = dd[q].min(); det_kind[q] = 1 if near[q].any() else 2
        new = np.flatnonzero(status == 1)
        free = np.flatnonzero(self.stamp < 0)
        need = len(new) - len(free); evicted = 0
        if need > 0:
            ev = self._evict_order(need); self.stamp[ev] = -1; evicted = len(ev); free = np.concatenate([free, ev])
        slots = free[:len(new)]
        self.Z[slots] = raw[new]; self.stamp[slots] = stamp; self.uv[slots] = new; self.last_seen[slots] = stamp // 4; self.confirm[slots] = 0
        self._c[slots] = c; self._d[slots] = d[new]; self._zn[slots] = zn[new]
        self.n_alive = int((self.stamp >= 0).sum()); self.last_stamp = stamp; self._evicted += evicted
        self.last_detail = {'stamp': det_stamp, 'uv': det_uv, 'dc': det_dc, 'kind': det_kind}
        ev = {'stamp': stamp, 'new': int(len(new)), 'same_ray_kept_old': int((status == 2).sum()), 'pool_evicted': int(evicted),
              'pool_alive': self.n_alive, 'pool_capacity': int(self.P), 'fixed_array_bytes': self.fixed_bytes(), 'persistent_bytes': self.bytes(),
              'payload_bytes': self.payload_bytes(), 'status': status.reshape(PH, PW).tolist()}
        self.events.append(ev); return ev

    # ---------------- read ----------------
    def _visible(self, ids, view, k):
        """Exact clipping of each stored ray (depth 0..inf) against the target frustum. Returns visible mask, cos score, vanishing-point bin."""
        v = np.asarray(view, np.float64); k = np.asarray(k, np.float64); R, t = v[:3, :3], v[:3, 3]
        P0 = self._c[ids] @ R.T + t; Dd = self._d[ids] @ R.T            # ray in target camera coords: X(z) = P0 + z Dd
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]; m = self.margin
        # half-spaces n.X >= 0 : z>0 ; u>=-m ; u<=1+m ; v>=-m ; v<=1+m  (u = fx X/Z + cx)
        planes = np.array([[0, 0, 1], [fx, 0, cx + m], [-fx, 0, 1 + m - cx], [0, fy, cy + m], [0, -fy, 1 + m - cy]])
        a = Dd @ planes.T; b = P0 @ planes.T                             # a z + b >= 0
        lo = np.zeros(len(ids)); hi = np.full(len(ids), np.inf if self.zmax is None else self.zmax * self.scale); ok = np.ones(len(ids), bool)
        with np.errstate(divide='ignore', invalid='ignore'):
            for j in range(5):
                aj, bj = a[:, j], b[:, j]
                pos, neg = aj > 1e-12, aj < -1e-12
                lo = np.where(pos, np.maximum(lo, -bj / aj), lo); hi = np.where(neg, np.minimum(hi, -bj / aj), hi)
                ok &= ~((~pos) & (~neg) & (bj < 0))
        vis = ok & (lo <= hi)
        axis = R[2]                                                      # target optical axis in world coords (row 2 of R)
        cosv = self._d[ids] @ axis
        vis &= cosv >= self.cos_min
        # vanishing point of d in the target image (depth-free nominal position)
        with np.errstate(divide='ignore', invalid='ignore'):
            u = fx * Dd[:, 0] / Dd[:, 2] + cx; vv = fy * Dd[:, 1] / Dd[:, 2] + cy
        binr = np.clip(np.nan_to_num(vv * PH, nan=0).astype(int), 0, PH - 1); binc = np.clip(np.nan_to_num(u * PW, nan=0).astype(int), 0, PW - 1)
        dist = np.linalg.norm(self._c[ids] - (-R.T @ t), axis=1) / self.scale
        return vis, cosv, np.stack([binr, binc], 1), dist

    def read(self, views, ks, cutoff):
        latent = np.zeros((1, 4, 16, 44, 80), np.float16); valid = np.zeros((4, PH, PW), bool)
        st = np.full((4, PH, PW), -1, np.int32); uv = np.full((4, PH, PW), -1, np.int16)
        vm = np.broadcast_to(np.eye(4, dtype=np.float32), (4, PH, PW, 4, 4)).copy(); intr = np.broadcast_to(np.eye(3, dtype=np.float32), (4, PH, PW, 3, 3)).copy()
        empty = {'latent': latent, 'valid': valid, 'donor_stamps': st, 'donor_patch_ids': uv, 'source_viewmats': vm, 'source_Ks': intr,
                 'meta': [{'slot': t, 'valid_tokens': 0, 'sources': [], 'source_count': 0} for t in range(4)]}
        ids = np.flatnonzero(self.stamp >= 0)
        if len(ids) == 0: return empty
        old = self.stamp[ids] <= cutoff - self.recent_exclude
        if old.sum() >= N: ids = ids[old]
        rel = np.zeros(len(ids)); nominal = np.zeros((len(ids), 2), int); dist = np.full(len(ids), np.inf)
        for v, k in zip(views, ks):
            vis, cosv, nb, dd = self._visible(ids, v, k)
            r = np.where(vis, cosv, 0.); better = r > rel; rel[better] = r[better]; nominal[better] = nb[better]; dist[better] = dd[better]
        keep = rel > 0; ids, rel, nominal, dist = ids[keep], rel[keep], nominal[keep], dist[keep]
        self.last_candidates = len(ids)
        if len(ids) == 0: return empty
        flat = np.zeros((4, N, 64), np.float16)
        def place(s2, p, pos):
            y, x = divmod(int(pos), PW)
            if valid[s2, y, x]: return False
            flat[s2, pos] = self.Z[p]; valid[s2, y, x] = True; st[s2, y, x] = self.stamp[p]; uv[s2, y, x] = int(self.uv[p])   # uv = SOURCE uv (RoPE); pos = container only
            vm[s2, y, x], intr[s2, y, x] = self.history[int(self.stamp[p])]; return True
        if self.read_mode == 'direction':
            # per target direction bin: candidates sorted by centre distance (least parallax first); slot k takes the k-th
            binid = nominal[:, 0] * PW + nominal[:, 1]
            order = np.lexsort((dist, binid))
            b_sorted = binid[order]; rank = np.zeros(len(order), int)
            starts = np.flatnonzero(np.r_[True, b_sorted[1:] != b_sorted[:-1]])
            for a, b2 in zip(starts, np.r_[starts[1:], len(order)]): rank[a:b2] = np.arange(b2 - a)
            self.last_layers = {}
            for n, rk in zip(order, rank):
                if rk < 4: place(rk, int(ids[n]), int(binid[n]))
                if rk < 6: self.last_layers.setdefault(int(binid[n]), []).append((int(self.stamp[ids[n]]), int(self.uv[ids[n]]), round(float(dist[n]), 2), int(rk) if rk < 4 else -1))
        elif self.read_mode == 'views':
            # slot k = the candidate rays rendered into the image of a seed historical camera (direction -> seed pixel, nearest-to-seed-centre per pixel).
            # seeds: historical write cameras (not recent), facing the target (axis cos >= cos_min), chosen greedily by how many not-yet-presented candidates they render.
            ct = center(np.asarray(views[0], np.float64)); axis_t = np.asarray(views[0], np.float64)[2, :3]
            # seed cameras obey the same recent-exclusion fallback as the candidates: only exclude the recent window if enough old records exist
            allowed = set(np.unique(self.stamp[ids]).tolist())
            seeds = [s for s in self.history if s <= cutoff and s in allowed]
            seeds = [s for s in seeds if (self.history[s][0].astype(np.float64)[2, :3] @ axis_t) >= self.cos_min] or [s for s in self.history if s <= cutoff and s in allowed]
            def render(s):
                v = self.history[s][0].astype(np.float64); k = self.history[s][1].astype(np.float64); R = v[:3, :3]; cs = center(v)
                Dd = self._d[ids] @ R.T
                with np.errstate(divide='ignore', invalid='ignore'):
                    u = k[0, 0] * Dd[:, 0] / Dd[:, 2] + k[0, 2]; w = k[1, 1] * Dd[:, 1] / Dd[:, 2] + k[1, 2]
                ok = (Dd[:, 2] > 0) & (u >= 0) & (u < 1) & (w >= 0) & (w < 1)
                pix = np.where(ok, np.clip((w * PH).astype(int), 0, PH - 1) * PW + np.clip((u * PW).astype(int), 0, PW - 1), -1)
                ds = np.linalg.norm(self._c[ids] - cs, axis=1)
                best = {}
                for n in np.flatnonzero(ok):
                    q = int(pix[n])
                    if q not in best or ds[n] < ds[best[q]]: best[q] = n
                return best   # pixel -> candidate index
            presented = np.zeros(len(ids), bool); chosen = []
            # pre-rank seeds by distance to target; evaluate the 24 nearest for the greedy (cheap and sufficient)
            seeds = sorted(seeds, key=lambda s: np.linalg.norm(center(self.history[s][0].astype(np.float64)) - ct))[:24]
            rendered = {s: render(s) for s in seeds}
            for slot in range(4):
                best_s, best_gain = None, 0
                for s in seeds:
                    if s in chosen: continue
                    if self.seed_sep > 0 and any(np.linalg.norm(center(self.history[s][0].astype(np.float64)) - center(self.history[c2][0].astype(np.float64))) < self.seed_sep * self.scale for c2 in chosen): continue
                    gain = sum(1 for n in rendered[s].values() if not presented[n])
                    if gain > best_gain: best_gain, best_s = gain, s
                if best_s is None: break
                chosen.append(best_s)
                for q, n in rendered[best_s].items(): place(slot, int(ids[n]), q); presented[n] = True
            self.last_seeds = chosen
        else:
            # v1-style: greedy source frames by uncovered bins, one frame per slot at its own source uv, later frames fill holes
            cov = np.zeros((PH, PW)); order = []
            stamps = self.stamp[ids]; groups = {s: np.flatnonzero(stamps == s) for s in np.unique(stamps)}; total = 0
            while groups and total < 4 * N:
                best_s, best = None, 0.
                for s, m in groups.items():
                    sc = (rel[m] * (1 - self.cover_discount * cov[nominal[m, 0], nominal[m, 1]])).sum()
                    if sc > best: best, best_s = sc, s
                if best_s is None: break
                m = groups.pop(best_s); order.append((best_s, m)); cov[nominal[m, 0], nominal[m, 1]] = 1; total += len(m)
            for rank, (s, m) in enumerate(order):
                for n in m[np.argsort(-rel[m])]:
                    p = int(ids[n])
                    if rank < 4: place(rank, p, int(self.uv[p]))
                    elif self.fill:
                        for s2 in range(4):
                            if place(s2, p, int(self.uv[p])): break
        meta = []
        for t in range(4):
            latent[0, t] = unblocks(flat[t]); ss, nn = np.unique(st[t][valid[t]], return_counts=True)
            meta.append({'slot': t, 'valid_tokens': int(valid[t].sum()), 'coverage': float(valid[t].mean()),
                         'sources': [{'stamp': int(a), 'time': float(a / 16), 'tokens': int(b)} for a, b in zip(ss, nn)], 'source_count': len(ss)})
        return {'latent': latent, 'valid': valid, 'donor_stamps': st, 'donor_patch_ids': uv, 'source_viewmats': vm, 'source_Ks': intr, 'meta': meta}

    def contains(self, c, d, zn):
        """evaluation helper: for query rays (c [M,3], d [M,3], zn [M,64]) -> bool mask: an alive record would merge with it (same ray / no parallax)."""
        alive = np.flatnonzero(self.stamp >= 0); out = np.zeros(len(d), bool)
        if len(alive) == 0: return out
        for a in range(0, len(d), 1024):
            dq, cq = d[a:a + 1024], c[a:a + 1024]
            dist = np.linalg.norm(cq[:, None] - self._c[alive][None], axis=2) / self.scale
            if self.same_dir == 'cone': cone = (dq @ self._d[alive].T) >= self.cos_theta
            else:
                cone = np.zeros((len(dq), len(alive)), bool)
                for s0 in np.unique(self.stamp[alive]):
                    v0, k0 = self.history[int(s0)]; R0 = v0.astype(np.float64)[:3, :3]; k0 = k0.astype(np.float64); Dd = dq @ R0.T
                    with np.errstate(divide='ignore', invalid='ignore'):
                        u = k0[0, 0] * Dd[:, 0] / Dd[:, 2] + k0[0, 2]; w = k0[1, 1] * Dd[:, 1] / Dd[:, 2] + k0[1, 2]
                    ok = (Dd[:, 2] > 0) & (u >= 0) & (u < 1) & (w >= 0) & (w < 1)
                    cell = np.where(ok, (w * PH).astype(int).clip(0, PH - 1) * PW + (u * PW).astype(int).clip(0, PW - 1), -1)
                    m = np.flatnonzero(self.stamp[alive] == s0); cone[:, m] = cell[:, None] == self.uv[alive[m]][None, :].astype(int)
            near = cone & (dist <= self.eps); cand = cone & (dist <= self.rho) & ~near
            qi, ai = np.nonzero(cand)
            if len(qi):
                agree = ((zn[a + qi] - self._zn[alive[ai]]) ** 2).sum(1) <= (self.delta if self.delta is not None else -1)
                near[qi[agree], ai[agree]] = True
            out[a:a + 1024] = near.any(1)
        return out

    def snapshot(self):
        alive = self.stamp >= 0; ss, nn = np.unique(self.stamp[alive], return_counts=True)
        return {'pool_capacity': int(self.P), 'pool_alive': int(alive.sum()), 'sources': [{'stamp': int(a), 'tokens': int(b)} for a, b in zip(ss, nn)],
                'persistent_bytes': self.bytes(), 'fixed_array_bytes': self.fixed_bytes(), 'payload_bytes': self.payload_bytes(),
                'last_stamp': self.last_stamp, 'action_history_bytes': sum(v.nbytes + k.nbytes for v, k in self.history.values()),
                'evicted_total': self._evicted}
