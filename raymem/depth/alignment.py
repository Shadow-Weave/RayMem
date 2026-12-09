"""Gen3C Eq.(4) affine depth fitting with independent, GT-pose scale anchors.

No recursive composition of (s,t), and no fitting to a refitted growing cloud.
The caller supplies a current image and an already available recent source image.
Sparse triangulation anchors the fit in GT camera coordinates without oracle depth.
No image, depth map, feature descriptor, or point cloud is retained by this module.
"""
import cv2
import numpy as np


class AlignmentFailure(RuntimeError):
    pass


def fit_scale_shift(raw, target, mask=None, min_points=32, minimum_raw=None):
    """Robust least squares target ~= s*raw+t; each call is absolute, not a delta."""
    x = np.asarray(raw, np.float64).reshape(-1)
    y = np.asarray(target, np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if mask is not None:
        valid &= np.asarray(mask, bool).reshape(-1)
    x, y = x[valid], y[valid]
    if len(x) < min_points or np.std(x) < 1e-7:
        raise AlignmentFailure(f'insufficient identifiable depth anchors: {len(x)}')
    # Robust initialization from deterministic pair slopes avoids LS collapse
    # when a small fraction of matches has extreme triangulated depths.
    rng = np.random.default_rng(0)
    a = rng.integers(len(x), size=4096)
    b = rng.integers(len(x), size=4096)
    dx = x[b] - x[a]
    ok = np.abs(dx) > np.std(x) * .1
    slopes = (y[b[ok]] - y[a[ok]]) / dx[ok]
    slopes = slopes[np.isfinite(slopes) & (slopes > 0)]
    if len(slopes) < 16:
        raise AlignmentFailure('no positive robust scale')
    s = float(np.median(slopes)); t = float(np.median(y - s * x))
    A = np.stack([x, np.ones_like(x)], 1)
    constrained_steps = 0
    depth_floor = max(float(np.median(y)) * 1e-6, 1e-8)
    xmin = None if minimum_raw is None else float(minimum_raw)
    for _ in range(20):
        residual = y - (s * x + t)
        sigma = max(1.4826 * np.median(np.abs(residual - np.median(residual))), np.median(y) * 1e-5)
        weight = np.minimum(1., 1.5 * sigma / np.maximum(np.abs(residual), 1e-12))
        root = np.sqrt(weight)
        sol, _, rank, _ = np.linalg.lstsq(A * root[:, None], y * root, rcond=None)
        if rank != 2:
            raise AlignmentFailure('singular affine fit')
        sn, tn = map(float, sol)
        if xmin is not None and (sn <= 0 or sn * xmin + tn < depth_floor):
            # Solve the SAME weighted affine LS objective in a physical
            # feasible set. With s>0, the minimum over the complete raw image
            # is b=t+s*xmin. Optimise (s,b), s>0 and b>=depth_floor; no output
            # pixel is clipped or assigned a guessed depth after fitting.
            from scipy.optimize import lsq_linear
            shifted = np.stack([x - xmin, np.ones_like(x)], 1)
            result = lsq_linear(shifted * root[:, None], y * root,
                                bounds=([1e-8, depth_floor], [np.inf, np.inf]),
                                tol=1e-10, lsq_solver='exact')
            if not result.success or result.active_mask[0] == -1:
                raise AlignmentFailure('positive-depth affine scale is not identifiable')
            sn, b = map(float, result.x)
            tn = b - sn * xmin
            constrained_steps += 1
        if abs(sn - s) + abs(tn - t) < 1e-9:
            s, t = sn, tn; break
        s, t = sn, tn
    residual = y - (s * x + t)
    inlier = np.abs(residual) <= max(3 * sigma, np.median(y) * .02)
    if not np.isfinite([s, t]).all() or s <= 0 or inlier.sum() < min_points:
        raise AlignmentFailure('nonpositive scale or insufficient fit inliers')
    relative_error = np.median(np.abs(residual[inlier]) / y[inlier])
    info = dict(anchors=int(len(x)), inliers=int(inlier.sum()),
                median_relative_error=float(relative_error), scale=s, shift=t)
    if xmin is not None:
        info.update(positive_depth_constrained_steps=constrained_steps,
                    positive_depth_floor=depth_floor, fitted_min_depth=float(s * xmin + t))
    return s, t, info


def world_points(depth_z, view, k, stride=1):
    """Camera-z depths -> world XYZ. K is normalized, view is world-to-camera."""
    depth_z = np.asarray(depth_z, np.float64)
    h, w = depth_z.shape
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    uv = np.stack([(xx + .5) / w, (yy + .5) / h, np.ones_like(xx)], -1)
    camera = (uv @ np.linalg.inv(k).T) * depth_z[yy, xx, None]
    view = np.asarray(view, np.float64)
    return ((camera - view[:3, 3]) @ view[:3, :3]).reshape(-1, 3)


def render_zbuffer(points, view, k, shape, colors=None):
    """Nearest point per pixel; no interpolation or hole filling in acceptance metrics."""
    h, w = shape
    xyz = np.asarray(points, np.float64) @ view[:3, :3].T + view[:3, 3]
    z = xyz[:, 2]
    safe = np.maximum(z, 1e-9)
    u = k[0, 0] * xyz[:, 0] / safe + k[0, 2]
    v = k[1, 1] * xyz[:, 1] / safe + k[1, 2]
    valid = (z > 1e-6) & np.isfinite(xyz).all(1) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    ix = np.flatnonzero(valid)
    pixel = np.floor(v[ix] * h).astype(int) * w + np.floor(u[ix] * w).astype(int)
    order = np.lexsort((z[ix], pixel))
    ix, pixel = ix[order], pixel[order]
    first = np.r_[True, pixel[1:] != pixel[:-1]] if len(pixel) else np.zeros(0, bool)
    ix, pixel = ix[first], pixel[first]
    out = np.zeros(h * w, np.float32); out[pixel] = z[ix]
    mask = out.reshape(h, w) > 0
    if colors is None:
        return out.reshape(h, w), mask
    rgb = np.zeros((h * w, 3), np.uint8)
    rgb[pixel] = np.asarray(colors).reshape(-1, 3)[ix]
    return out.reshape(h, w), mask, rgb.reshape(h, w, 3)


def align_to_immutable_points(raw_z, points, view, k, min_points=64):
    """Exact Eq.(4) target: z-buffer an immutable anchor, then robust affine fit."""
    target, mask = render_zbuffer(points, view, k, raw_z.shape)
    s, t, info = fit_scale_shift(raw_z, target, mask, min_points,
                                minimum_raw=float(np.min(raw_z)))
    aligned = s * np.asarray(raw_z, np.float64) + t
    if np.min(aligned) <= 0:
        raise AlignmentFailure('affine fit predicts nonpositive depths; no silent clamp')
    return aligned.astype(np.float32), info


def triangulation_anchors(previous_rgb, current_rgb, previous_view, current_view,
                          previous_k, current_k, max_features=4000):
    """Independent sparse GT-pose depths from a causal recent/current RGB pair."""
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(nfeatures=max_features)
    features = [sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None)
                for im in [previous_rgb, current_rgb]]
    (kp0, desc0), (kp1, desc1) = features
    if desc0 is None or desc1 is None:
        raise AlignmentFailure('no SIFT features')
    pairs = cv2.BFMatcher().knnMatch(desc0, desc1, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
    if len(matches) < 32:
        raise AlignmentFailure(f'insufficient image correspondences: {len(matches)}')
    uv0 = np.array([kp0[m.queryIdx].pt for m in matches], np.float64)
    uv1 = np.array([kp1[m.trainIdx].pt for m in matches], np.float64)
    h0, w0 = previous_rgb.shape[:2]; h1, w1 = current_rgb.shape[:2]
    xy0 = (uv0 + .5) / [w0, h0]; xy1 = (uv1 + .5) / [w1, h1]
    P0 = np.asarray(previous_k, np.float64) @ np.asarray(previous_view, np.float64)[:3]
    P1 = np.asarray(current_k, np.float64) @ np.asarray(current_view, np.float64)[:3]
    Xh = cv2.triangulatePoints(P0, P1, xy0.T, xy1.T)
    good_w = np.abs(Xh[3]) > 1e-9
    X = (Xh[:3] / np.where(good_w, Xh[3], 1.)).T
    z0 = (X @ previous_view[:3, :3].T + previous_view[:3, 3])[:, 2]
    z1 = (X @ current_view[:3, :3].T + current_view[:3, 3])[:, 2]
    projection0 = np.c_[X, np.ones(len(X))] @ P0.T
    projection1 = np.c_[X, np.ones(len(X))] @ P1.T
    reproj0 = projection0[:, :2] / np.maximum(projection0[:, 2:], 1e-9)
    reproj1 = projection1[:, :2] / np.maximum(projection1[:, 2:], 1e-9)
    e0 = np.linalg.norm((reproj0 - xy0) * [w0, h0], axis=1)
    e1 = np.linalg.norm((reproj1 - xy1) * [w1, h1], axis=1)
    centres = [-v[:3, :3].T @ v[:3, 3] for v in [previous_view, current_view]]
    rays = [X - c for c in centres]
    norm = [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) for v in rays]
    parallax = np.arccos(np.clip(np.sum(norm[0] * norm[1], 1), -1, 1))
    keep = good_w & (z0 > 0) & (z1 > 0) & (e0 < 1.5) & (e1 < 1.5) & (parallax > np.deg2rad(.3))
    if keep.sum() < 32:
        raise AlignmentFailure(f'insufficient triangulated GT-pose anchors: {keep.sum()}')
    return uv1[keep], z1[keep], dict(matches=len(matches), triangulated=int(keep.sum()))


def align_from_recent_pair(raw_z, previous_rgb, current_rgb, previous_view,
                           current_view, previous_k, current_k):
    """Fresh absolute s/t fit; no cloud/RGB history retained and no recursive scale."""
    uv, target, match_info = triangulation_anchors(previous_rgb, current_rgb, previous_view,
                                                  current_view, previous_k, current_k)
    h, w = current_rgb.shape[:2]
    raw_z = cv2.resize(np.asarray(raw_z, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sampled = cv2.remap(raw_z, uv[:, 0].astype(np.float32)[:, None],
                        uv[:, 1].astype(np.float32)[:, None], cv2.INTER_LINEAR).reshape(-1)
    s, t, info = fit_scale_shift(sampled, target, minimum_raw=float(np.min(raw_z)))
    aligned = s * raw_z.astype(np.float64) + t
    if (aligned <= 0).any():
        raise AlignmentFailure('affine fit predicts nonpositive image depth; no silent clamp')
    return aligned.astype(np.float32), {**match_info, **info, 'reference': 'independent_recent_pair_GT_pose_triangulation'}


def patch_ranges(depth_z, k):
    """Sample true patch centres, then convert camera-z to ray length exactly once."""
    h, w = depth_z.shape
    yy, xx = np.mgrid[:22, :40]
    u, v = (xx + .5) / 40, (yy + .5) / 22
    sampled = cv2.remap(np.asarray(depth_z, np.float32), (u * w - .5).astype(np.float32),
                         (v * h - .5).astype(np.float32), cv2.INTER_LINEAR)
    dirs = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(k).T
    return (sampled * np.linalg.norm(dirs, axis=-1)).astype(np.float32)


def align_from_posed_pair(raw_z, current_rgb, view, k, depth_model, previous):
    """Dense absolute reference from DA3's native known-pose causal pair."""
    previous_rgb, previous_view, previous_k = previous
    target, reference_info = depth_model.posed_pair_reference(previous_rgb, current_rgb,
                                                              previous_view, view,
                                                              previous_k, k)
    s, t, info = fit_scale_shift(raw_z[::4, ::4], target[::4, ::4],
                                minimum_raw=float(np.min(raw_z)))
    aligned = s * raw_z.astype(np.float64) + t
    if not np.isfinite(aligned).all() or (aligned <= 0).any():
        raise AlignmentFailure('DA3 posed affine fit predicts nonpositive depth')
    return aligned.astype(np.float32), {**reference_info, **info}


def align_causal(raw_z, current_rgb, view, k, bank, recent, depth_model=None):
    """Prefer immutable oldest live pool points; independently triangulate when needed.

    All persistent geometry lives in bank.point and is budgeted. `recent` is a
    caller-owned slice of the existing two-block recent RGB stream, oldest first.
    It is never retained here. No use of future RGB, first-frame side cache, or
    cumulative scale composition is allowed.
    """
    errors = []
    fallback = None

    def prefer_low_residual(candidate):
        nonlocal fallback
        depth, info = candidate
        if info['median_relative_error'] <= .10:
            return depth, info
        # Residual is estimator uncertainty, not an invalid address. Keep the
        # best physically valid least-squares estimate as a labelled fallback;
        # never guess s/t, clamp depth, or change the frozen acceptance tests.
        if fallback is None or info['median_relative_error'] < fallback[1]['median_relative_error']:
            fallback = (depth, {**info, 'high_fit_residual': True,
                                'residual_diagnostic_threshold': .10})
        return None
    alive = np.flatnonzero(bank.stamp >= 0)
    if not len(alive) and depth_model is not None:
        # Establish the world scale once, using only the seed/current causal
        # pair. Sparse feature triangulation alone is too fragile at startup.
        for previous in recent:
            try:
                accepted = prefer_low_residual(align_from_posed_pair(raw_z, current_rgb, view, k, depth_model, previous))
                if accepted is not None: return accepted
            except (AlignmentFailure, RuntimeError) as e:
                errors.append(str(e))
    if len(alive):
        # Oldest live source is the anchor. Add up to three other OLD sources
        # only for overlap; stored points themselves are never refitted.
        # The oldest sources can have left the current frustum entirely.
        # Anchor to the oldest STILL VISIBLE sources, never to a refitted cloud
        # or a newest-frame-only reference. This uses only budgeted pool points.
        xyz = bank.point[alive].astype(np.float64) @ view[:3, :3].T + view[:3, 3]
        den = np.maximum(xyz[:, 2], 1e-9)
        u = k[0, 0] * xyz[:, 0] / den + k[0, 2]
        vv = k[1, 1] * xyz[:, 1] / den + k[1, 2]
        visible = alive[(xyz[:, 2] > 1e-6) & (u >= 0) & (u < 1) & (vv >= 0) & (vv < 1)]
        # Do not z-buffer the union of inconsistent depth predictions from
        # different source views: its front envelope changes the anchor surface
        # and can make revisiting an identical frame fail the affine fit.
        # Try immutable source clouds individually, oldest first. This keeps
        # the earliest usable anchor rather than chaining to the newest cloud.
        for stamp in np.unique(bank.stamp[visible]):
            selected = visible[bank.stamp[visible] == stamp]
            if len(selected) < 64:
                continue
            try:
                depth, info = align_to_immutable_points(raw_z, bank.point[selected], view, k)
                accepted = prefer_low_residual((depth, {**info, 'reference': 'oldest_live_immutable_source_cloud',
                                                        'anchor_stamps': [int(stamp)]}))
                if accepted is not None: return accepted
            except AlignmentFailure as e:
                errors.append(f'source {stamp}: {e}')
    # Try the largest available recent baseline first, never a growing cloud.
    # This supplies an absolute GT-pose reference when the original anchor
    # leaves the frustum, rather than composing a transform from a recent fit.
    for previous_rgb, previous_view, previous_k in recent:
        try:
            depth, info = align_from_recent_pair(raw_z, previous_rgb, current_rgb,
                                                 previous_view, view, previous_k, k)
            accepted = prefer_low_residual((depth, info))
            if accepted is not None: return accepted
        except AlignmentFailure as e:
            errors.append(str(e))
    if len(alive) and depth_model is not None:
        # Independent GT-pose scale reference when neither old pool geometry
        # nor sparse triangulation provides a reliable fit. Never compose s/t.
        for previous in recent:
            try:
                accepted = prefer_low_residual(align_from_posed_pair(raw_z, current_rgb, view, k, depth_model, previous))
                if accepted is not None: return accepted
            except (AlignmentFailure, RuntimeError) as e:
                errors.append(str(e))
    if fallback is not None:
        return fallback
    raise AlignmentFailure('no physically valid causal alignment: ' + '; '.join(errors))
