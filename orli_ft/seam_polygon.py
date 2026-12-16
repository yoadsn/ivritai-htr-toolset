"""Connected-Component-Aware Viterbi Seam Carving for Curved Line Polygons.

Given ordered curved baselines (e.g. from ORLI) and a soft foreground ink alpha map
(from InkSep Stage 2 today, or from ORLI's future auxiliary ink-mask head), computes
tight, non-overlapping curved polygons that hug Hebrew ascenders (ל) and descenders
(ן, ף, ץ, ק, ך) while carving clean gutters between adjacent rows.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, label as cc_label, maximum_filter1d


def _smooth_and_resample_baseline(pts: np.ndarray, num_pts: int = 24) -> np.ndarray:
    """Ensure L->R order, gently smooth micro-jitter (preserving endpoints), and resample evenly."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 2:
        return pts
    if pts[-1, 0] < pts[0, 0]:
        pts = pts[::-1].copy()

    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
    tot = float(seg.sum())
    if tot <= 1e-3:
        return np.repeat(pts[:1], num_pts, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    q = np.linspace(0.0, tot, num_pts, dtype=np.float32)
    rx = np.interp(q, cum, pts[:, 0]).astype(np.float32)
    ry = np.interp(q, cum, pts[:, 1]).astype(np.float32)

    # Smooth interior y (and lightly x) so short-line micro-wiggles don't ripple polygon rims
    if num_pts >= 7:
        sy = gaussian_filter1d(ry, sigma=1.25, mode="nearest")
        sx = gaussian_filter1d(rx, sigma=0.75, mode="nearest")
        # Anchor endpoints smoothly
        w = np.ones(num_pts, dtype=np.float32)
        w[0] = 0.0
        w[-1] = 0.0
        w[1] = 0.5
        w[-2] = 0.5
        rx = rx * (1.0 - w) + sx * w
        ry = ry * (1.0 - w) + sy * w

    return np.stack([rx, ry], axis=-1).astype(np.float32)


def _baseline_normals(pts: np.ndarray) -> np.ndarray:
    """Compute smooth unit upward normal vectors along an L->R baseline."""
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-6)
    up_n = np.stack([tang[:, 1], -tang[:, 0]], axis=-1)
    flip = up_n[:, 1] > 0.0
    up_n[flip] = -up_n[flip]
    return up_n


def _viterbi_seam(cost_grid: np.ndarray, w_smooth: float = 22.0, max_step: int = 3) -> np.ndarray:
    """Solve minimum-cost left-to-right seam u*(x) in [0..Nu-1] over cost_grid (Nx, Nu)."""
    nx, nu = cost_grid.shape
    dp = np.full((nx, nu), 1e12, dtype=np.float64)
    bt = np.zeros((nx, nu), dtype=np.int32)
    dp[0] = cost_grid[0]

    # Precompute transition penalties normalized to u in [0, 1]
    u_step = 1.0 / max(nu - 1, 1)
    offsets = np.arange(-max_step, max_step + 1, dtype=np.int32)
    trans_pen = w_smooth * ((offsets * u_step) ** 2)

    for x in range(1, nx):
        prev_row = dp[x - 1]
        best_cost = np.full(nu, 1e12, dtype=np.float64)
        best_prev = np.zeros(nu, dtype=np.int32)
        for off, pen in zip(offsets, trans_pen):
            # prev index p = u - off must be in [0, nu-1]
            u_lo = max(0, int(off))
            u_hi = min(nu, nu + int(off))
            if u_lo >= u_hi:
                continue
            cand = prev_row[u_lo - int(off) : u_hi - int(off)] + float(pen)
            better = cand < best_cost[u_lo:u_hi]
            best_cost[u_lo:u_hi] = np.where(better, cand, best_cost[u_lo:u_hi])
            best_prev[u_lo:u_hi] = np.where(better, np.arange(u_lo, u_hi) - int(off), best_prev[u_lo:u_hi])
        dp[x] = cost_grid[x] + best_cost
        bt[x] = best_prev

    path = np.zeros(nx, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for x in range(nx - 2, -1, -1):
        path[x] = int(bt[x + 1, path[x + 1]])
    return path


def extract_viterbi_polygons(
    baselines_px: list[list[list[float]]] | list[np.ndarray],
    alpha_ink: np.ndarray,
    img_size: tuple[int, int],
    *,
    line_steps_px: list[float] | None = None,
    num_poly_pts: int = 40,
    ink_thresh: float = 0.22,
    u_prior: float = 0.22,
    w_ink: float = 3.5,
    w_own: float = 9.0,
    w_pad: float = 2.0,
    w_prior: float = 0.55,
    w_smooth: float = 10.0,
) -> list[dict[str, Any]]:
    """Extract tight, non-overlapping curved polygons using CC-aware Viterbi seam carving.

    Args:
        baselines_px: List of N polylines in image pixel coordinates (W, H).
        alpha_ink: Soft foreground ink alpha map (Ah, Aw) in [0, 1] (any resolution).
        img_size: Original image (W, H) matching `baselines_px`.
        line_steps_px: Optional per-line spacing hints in image pixels.

    Returns:
        List of dicts per baseline: ``polygon_px``, ``bbox_px``, ``n_seams_above``, ``n_seams_below``.
    """
    W, H = int(img_size[0]), int(img_size[1])
    N = len(baselines_px)
    if N == 0:
        return []

    alpha = np.asarray(alpha_ink, dtype=np.float32)
    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]
    ah, aw = alpha.shape
    sx = float(aw) / float(max(W, 1))
    sy = float(ah) / float(max(H, 1))

    # 1. Smooth & resample baselines
    bls = [_smooth_and_resample_baseline(np.asarray(b, dtype=np.float32), num_pts=num_poly_pts) for b in baselines_px]
    normals = [_baseline_normals(b) for b in bls]

    # Estimate fallback line step if not supplied
    if line_steps_px is None or len(line_steps_px) != N:
        ymeds = sorted(float(np.median(b[:, 1])) for b in bls)
        diffs = [ymeds[k + 1] - ymeds[k] for k in range(len(ymeds) - 1) if (ymeds[k + 1] - ymeds[k]) > 8.0]
        default_step = float(np.clip(np.percentile(diffs, 40), 0.018 * H, 0.22 * H)) if diffs else max(32.0, 0.05 * H)
        steps = [default_step] * N
    else:
        steps = [float(np.clip(s, 0.016 * H, 0.26 * H)) for s in line_steps_px]

    # 2. Connected components on alpha_ink (in alpha resolution)
    ink_bin = alpha >= float(ink_thresh)
    cc_map, num_cc = cc_label(ink_bin, structure=np.ones((3, 3), dtype=np.int32))

    # Map each CC to the set of baselines whose core letter-body band touches it
    cc_owners: list[set[int]] = [set() for _ in range(num_cc + 1)]
    for i in range(N):
        b = bls[i]
        up_n = normals[i]
        st = steps[i]
        # Dense x-sampling along baseline + core body band [-0.04..0.38] above baseline
        seg_len = float(np.linalg.norm(b[1:] - b[:-1], axis=-1).sum())
        n_dense = max(48, min(320, int(round(seg_len * sx * 0.9))))
        t_src = np.linspace(0.0, 1.0, b.shape[0], dtype=np.float32)
        t_dst = np.linspace(0.0, 1.0, n_dense, dtype=np.float32)
        bx = np.interp(t_dst, t_src, b[:, 0])
        by = np.interp(t_dst, t_src, b[:, 1])
        nx_v = np.interp(t_dst, t_src, up_n[:, 0])
        ny_v = np.interp(t_dst, t_src, up_n[:, 1])
        h_fracs = np.linspace(-0.04, 0.38, 11, dtype=np.float32)
        px = np.clip(np.round((bx[:, None] + h_fracs[None, :] * st * nx_v[:, None]) * sx).astype(np.int32), 0, aw - 1)
        py = np.clip(np.round((by[:, None] + h_fracs[None, :] * st * ny_v[:, None]) * sy).astype(np.int32), 0, ah - 1)
        touched = np.unique(cc_map[py, px])
        for cid in touched:
            if cid > 0:
                cc_owners[int(cid)].add(i)

    # Fast lookup table: cc_id -> single owner index (>=0), -1 if bridging (2+ owners), -2 if unowned/bg
    cc_single_owner = np.full(num_cc + 1, -2, dtype=np.int32)
    for cid in range(1, num_cc + 1):
        ow = cc_owners[cid]
        if len(ow) == 1:
            cc_single_owner[cid] = next(iter(ow))
        elif len(ow) >= 2:
            cc_single_owner[cid] = -1

    # Helper: evaluate baseline y(x) for x within [b[0,0], b[-1,0]]
    def _eval_bl_y(b: np.ndarray, xs: np.ndarray) -> np.ndarray:
        return np.interp(xs, b[:, 0], b[:, 1]).astype(np.float32)

    # 3. Find adjacent vertical baseline pairs (i above, j below) with horizontal overlap
    # Include each line's end_pad overhang so polygon endpoints stay strictly non-overlapping too.
    end_pads = [max(7.0, 0.11 * st) for st in steps]
    seams_below: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(N)]
    seams_above: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(N)]

    for i in range(N):
        bi = bls[i]
        xi0, xi1 = max(0.0, float(bi[0, 0]) - end_pads[i]), min(float(W - 1), float(bi[-1, 0]) + end_pads[i])
        for j in range(N):
            if i == j:
                continue
            bj = bls[j]
            xj0, xj1 = max(0.0, float(bj[0, 0]) - end_pads[j]), min(float(W - 1), float(bj[-1, 0]) + end_pads[j])
            ov0 = max(xi0, xj0)
            ov1 = min(xi1, xj1)
            if ov1 - ov0 < 12.0:
                continue
            # Check vertical ordering across the overlap
            probe_x = np.linspace(ov0, ov1, 9, dtype=np.float32)
            yi_p = _eval_bl_y(bi, probe_x)
            yj_p = _eval_bl_y(bj, probe_x)
            dy = yj_p - yi_p
            med_dy = float(np.median(dy))
            ref_step = 0.5 * (steps[i] + steps[j])
            if med_dy <= 0.30 * ref_step or med_dy > 2.15 * ref_step:
                continue
            # Ensure no third baseline k sits vertically between i and j on this overlap
            blocked = False
            for k in range(N):
                if k == i or k == j:
                    continue
                bk = bls[k]
                ko0 = max(ov0, float(bk[0, 0]))
                ko1 = min(ov1, float(bk[-1, 0]))
                if (ko1 - ko0) < 0.35 * (ov1 - ov0):
                    continue
                px_k = np.linspace(ko0, ko1, 5, dtype=np.float32)
                yk = _eval_bl_y(bk, px_k)
                yi_k = _eval_bl_y(bi, px_k)
                yj_k = _eval_bl_y(bj, px_k)
                if float(np.median(yk - yi_k)) > 0.15 * ref_step and float(np.median(yj_k - yk)) > 0.15 * ref_step:
                    blocked = True
                    break
            if blocked:
                continue

            # Solve CC-aware Viterbi seam across [ov0, ov1].
            # Extend u slightly past [0, 1] -> [-0.16, 1.08] so tall Hebrew ascenders (ל, ף, ץ)
            # can safely arch into an empty word-space of line i without ever crossing line i's ink.
            nx_g = max(36, min(144, int(round((ov1 - ov0) / max(5.0, ref_step * 0.10)))))
            nu_g = 45
            xs = np.linspace(ov0, ov1, nx_g, dtype=np.float32)
            yi = _eval_bl_y(bi, xs)
            yj = _eval_bl_y(bj, xs)
            us = np.linspace(-0.16, 1.08, nu_g, dtype=np.float32)
            # Strip coordinates (nx_g, nu_g).
            # Max-pool horizontally across each column's half-bin width in alpha space so razor-thin
            # vertical ascender stems (e.g. ballpoint ל) can NEVER slip between Viterbi x-samples!
            yg = yi[:, None] + us[None, :] * (yj - yi)[:, None]
            ax_c = np.clip(np.round(xs[:, None] * sx).astype(np.int32), 0, aw - 1)
            ay = np.clip(np.round(yg * sy).astype(np.int32), 0, ah - 1)
            dx_alpha = ((ov1 - ov0) / max(nx_g - 1, 1)) * sx
            rx = max(1, min(4, int(math.ceil(0.55 * dx_alpha))))

            a_strip = np.zeros((nx_g, nu_g), dtype=np.float32)
            is_upper = np.zeros((nx_g, nu_g), dtype=np.float32)
            is_lower = np.zeros((nx_g, nu_g), dtype=np.float32)
            for off_x in range(-rx, rx + 1):
                ax_o = np.clip(ax_c + off_x, 0, aw - 1)
                a_strip = np.maximum(a_strip, alpha[ay, ax_o])
                own_o = cc_single_owner[cc_map[ay, ax_o]]
                is_upper = np.maximum(is_upper, (own_o == i).astype(np.float32))
                is_lower = np.maximum(is_lower, (own_o == j).astype(np.float32))

            # Check just above the top of the corridor (u in [-0.36, -0.16]) for line i's body ink
            # so a seam can never jump above a floating letter on line i.
            u_above_check = np.linspace(-0.36, -0.18, 4, dtype=np.float32)
            yg_ab = yi[:, None] + u_above_check[None, :] * (yj - yi)[:, None]
            ay_ab = np.clip(np.round(yg_ab * sy).astype(np.int32), 0, ah - 1)
            upper_above = np.zeros(nx_g, dtype=np.float32)
            for off_x in range(-rx, rx + 1):
                ax_ab = np.repeat(np.clip(ax_c[:, :1] + off_x, 0, aw - 1), u_above_check.size, axis=1)
                upper_above = np.maximum(upper_above, (cc_single_owner[cc_map[ay_ab, ax_ab]] == i).any(axis=1).astype(np.float32))
            is_upper[:, 0] = np.maximum(is_upper[:, 0], upper_above)

            # Directional ownership barriers:
            # - If upper line i's ink exists at or below u, penalize placing seam at u (push seam BELOW it)
            forbid_above = np.maximum.accumulate(is_upper[:, ::-1], axis=1)[:, ::-1]
            # - If lower line j's ink exists at or above u, penalize placing seam at u (push seam ABOVE it)
            forbid_below = np.maximum.accumulate(is_lower, axis=1)

            # Soft whitespace cushion (dilate ±1 col horizontally, 2 u-bins vertically) so seams clear
            # ascenders/descenders with breathing room whenever space allows, yet thread tight gaps cleanly.
            upper_h = maximum_filter1d(is_upper, size=3, axis=0, mode="nearest")
            lower_h = maximum_filter1d(is_lower, size=3, axis=0, mode="nearest")
            upper_pad = np.zeros_like(upper_h)
            upper_pad[:, 2:] = np.maximum(upper_h[:, :-2], upper_h[:, 1:-1])
            upper_pad[:, 1] = upper_h[:, 0]
            upper_pad = np.maximum(upper_pad, upper_h)
            lower_pad = np.zeros_like(lower_h)
            lower_pad[:, :-2] = np.maximum(lower_h[:, 2:], lower_h[:, 1:-1])
            lower_pad[:, -2] = lower_h[:, -1]
            lower_pad = np.maximum(lower_pad, lower_h)
            forbid_above_pad = np.maximum.accumulate(upper_pad[:, ::-1], axis=1)[:, ::-1]
            forbid_below_pad = np.maximum.accumulate(lower_pad, axis=1)

            # Soft boundary cost for straying past [0.02, 0.96] (always weaker than w_own so true
            # ascenders into empty spaces are preserved, while empty runs stay nicely between baselines)
            edge_guard = np.zeros(nu_g, dtype=np.float32)
            neg_mask = us < 0.02
            edge_guard[neg_mask] = 1.8 * (((0.02 - us[neg_mask]) / 0.18) ** 2)
            pos_mask = us > 0.96
            edge_guard[pos_mask] = 2.8 * (((us[pos_mask] - 0.96) / 0.12) ** 2)
            edge_guard[0] += 1.5
            edge_guard[-1] += 3.0

            prior_cost = float(w_prior) * ((us - float(u_prior)) ** 2)
            cost_grid = (
                float(w_ink) * a_strip
                + float(w_own) * (forbid_above + forbid_below)
                + float(w_pad) * (forbid_above_pad + forbid_below_pad)
                + prior_cost[None, :]
                + edge_guard[None, :]
            ).astype(np.float64)

            path_idx = _viterbi_seam(cost_grid, w_smooth=float(w_smooth), max_step=5)
            u_path = us[path_idx]
            u_path = gaussian_filter1d(u_path, sigma=0.45, mode="nearest")
            y_seam = yi + u_path * (yj - yi)
            seams_below[i].append((xs, y_seam.astype(np.float32)))
            seams_above[j].append((xs, y_seam.astype(np.float32)))

    # 4. Assemble each line's top & bottom polygon curves (dense ink envelopes clipped by Viterbi seams)
    results: list[dict[str, Any]] = []
    for i in range(N):
        b = bls[i]
        up_n = normals[i]
        st = steps[i]
        K = b.shape[0]

        # Dense column-wise ink scan along baseline (including slight horizontal end overhang)
        # so narrow vertical ascenders (ל, ף, ץ) never slip between sparse polygon vertices.
        seg_len = float(np.linalg.norm(b[1:] - b[:-1], axis=-1).sum())
        end_pad = max(7.0, 0.11 * st)
        t_left = b[1] - b[0]
        t_left /= max(float(np.linalg.norm(t_left)), 1e-6)
        t_right = b[-1] - b[-2]
        t_right /= max(float(np.linalg.norm(t_right)), 1e-6)

        M = max(96, min(360, int(round((seg_len + 2.0 * end_pad) * sx))))
        ext_frac = end_pad / max(seg_len, 1.0)
        t_src = np.linspace(0.0, 1.0, K, dtype=np.float32)
        t_dense = np.linspace(-ext_frac, 1.0 + ext_frac, M, dtype=np.float32)

        # Extrapolate endpoints linearly along endpoint tangents
        bx_d = np.interp(np.clip(t_dense, 0.0, 1.0), t_src, b[:, 0]).astype(np.float32)
        by_d = np.interp(np.clip(t_dense, 0.0, 1.0), t_src, b[:, 1]).astype(np.float32)
        left_m = t_dense < 0.0
        if np.any(left_m):
            dist_l = (-t_dense[left_m]) * seg_len
            bx_d[left_m] = b[0, 0] - t_left[0] * dist_l
            by_d[left_m] = b[0, 1] - t_left[1] * dist_l
        right_m = t_dense > 1.0
        if np.any(right_m):
            dist_r = (t_dense[right_m] - 1.0) * seg_len
            bx_d[right_m] = b[-1, 0] + t_right[0] * dist_r
            by_d[right_m] = b[-1, 1] + t_right[1] * dist_r

        nx_d = np.interp(np.clip(t_dense, 0.0, 1.0), t_src, up_n[:, 0]).astype(np.float32)
        ny_d = np.interp(np.clip(t_dense, 0.0, 1.0), t_src, up_n[:, 1]).astype(np.float32)

        max_up_px = 1.90 * st
        max_dn_px = 0.95 * st
        n_scan_up = 48
        n_scan_dn = 32
        d_up = np.linspace(0.0, max_up_px, n_scan_up, dtype=np.float32)
        d_dn = np.linspace(0.0, max_dn_px, n_scan_dn, dtype=np.float32)

        # Sample above baseline along up_n at every dense column
        pts_up_x = np.clip(np.round((bx_d[:, None] + nx_d[:, None] * d_up[None, :]) * sx).astype(np.int32), 0, aw - 1)
        pts_up_y = np.clip(np.round((by_d[:, None] + ny_d[:, None] * d_up[None, :]) * sy).astype(np.int32), 0, ah - 1)
        own_up = cc_single_owner[cc_map[pts_up_y, pts_up_x]]
        a_up = alpha[pts_up_y, pts_up_x]
        # Accept ink owned by line i (any height up to 1.90*st), close unowned ink, or bridging ink
        # (bridging ink is always safely clipped below by the Viterbi seam with the neighbor line).
        valid_up = (
            (own_up == i)
            | ((own_up == -2) & (a_up >= ink_thresh) & (d_up[None, :] <= 0.92 * st))
            | ((own_up == -1) & (d_up[None, :] <= 1.05 * st))
        )

        # Sample below baseline along -up_n at every dense column
        pts_dn_x = np.clip(np.round((bx_d[:, None] - nx_d[:, None] * d_dn[None, :]) * sx).astype(np.int32), 0, aw - 1)
        pts_dn_y = np.clip(np.round((by_d[:, None] - ny_d[:, None] * d_dn[None, :]) * sy).astype(np.int32), 0, ah - 1)
        own_dn = cc_single_owner[cc_map[pts_dn_y, pts_dn_x]]
        a_dn = alpha[pts_dn_y, pts_dn_x]
        valid_dn = (
            (own_dn == i)
            | ((own_dn == -2) & (a_dn >= ink_thresh) & (d_dn[None, :] <= 0.52 * st))
            | ((own_dn == -1) & (d_dn[None, :] <= 0.55 * st))
        )

        # Dense per-column furthest ink extent
        # Reverse argmax trick gives the highest true index along axis=1 in pure vectorized NumPy
        has_up = valid_up.any(axis=1)
        last_up = (n_scan_up - 1) - np.argmax(valid_up[:, ::-1], axis=1)
        dense_asc = np.where(has_up, d_up[last_up], 0.0).astype(np.float32)

        has_dn = valid_dn.any(axis=1)
        last_dn = (n_scan_dn - 1) - np.argmax(valid_dn[:, ::-1], axis=1)
        dense_desc = np.where(has_dn, d_dn[last_dn], 0.0).astype(np.float32)

        # Aggregate dense columns to the K polygon vertices via local maximum (never misses thin stems!)
        pad_px = max(6.0, 0.10 * st)
        half_win = max(1.05 / max(K - 1, 1), (0.14 * st) / max(seg_len, 1.0))
        raw_asc = np.full(K, 0.50 * st, dtype=np.float32)
        raw_desc = np.full(K, 0.16 * st, dtype=np.float32)
        for k in range(K):
            tk = float(t_src[k])
            lo = tk - (half_win + ext_frac if k == 0 else half_win)
            hi = tk + (half_win + ext_frac if k == K - 1 else half_win)
            in_win = (t_dense >= lo) & (t_dense <= hi)
            if np.any(in_win):
                m_up = float(dense_asc[in_win].max())
                if m_up > 0.0:
                    raw_asc[k] = max(raw_asc[k], m_up + pad_px)
                m_dn = float(dense_desc[in_win].max())
                if m_dn > 0.0:
                    raw_desc[k] = max(raw_desc[k], m_dn + pad_px)

        # Peak-preserving upper-envelope smoothing:
        # Taking max(raw, smooth(dilate(raw))) creates graceful shoulders around tall ל/ף/ץ
        # ascenders and deep ן/ק descenders while GUARANTEED never pulling the curve below ink!
        raw_asc = np.maximum(raw_asc, float(np.percentile(raw_asc, 65)) * 0.86)
        raw_desc = np.maximum(raw_desc, float(np.percentile(raw_desc, 65)) * 0.84)
        smooth_asc = gaussian_filter1d(maximum_filter1d(raw_asc, size=3, mode="nearest"), sigma=1.05, mode="nearest")
        smooth_desc = gaussian_filter1d(maximum_filter1d(raw_desc, size=3, mode="nearest"), sigma=1.05, mode="nearest")
        ink_asc = np.clip(np.maximum(raw_asc, smooth_asc), 0.38 * st, max_up_px)
        ink_desc = np.clip(np.maximum(raw_desc, smooth_desc), 0.14 * st, max_dn_px)

        top_pts = b + up_n * ink_asc[:, None]
        bot_pts = b - up_n * ink_desc[:, None]

        # Slight horizontal end padding so first/last letter strokes aren't grazed
        # (applied BEFORE seam clipping so extended endpoints remain strictly non-overlapping!)
        top_pts[0] = top_pts[0] - t_left * end_pad
        bot_pts[0] = bot_pts[0] - t_left * end_pad
        top_pts[-1] = top_pts[-1] + t_right * end_pad
        bot_pts[-1] = bot_pts[-1] + t_right * end_pad

        # Constrain top_pts / bot_pts by Viterbi gutter seams ONLY as non-overlapping clip bounds
        # (a seam prevents overlap with a tight neighbor, but never inflates a polygon across blank space!).
        # Check membership using both the baseline vertex xk and the offset vertex x_top/x_bot so tilted
        # normals or end_pad extensions near k=0 / k=K-1 never slip past the seam's endpoints.
        for k in range(K):
            xk = float(b[k, 0])
            yk = float(b[k, 1])
            x_top = float(top_pts[k, 0])
            # Upper constraint: top_pts[k, 1] cannot go higher (smaller y) than seam_above
            best_top_y = None
            for xs_s, ys_s in seams_above[i]:
                if (xs_s[0] - 2.0 <= x_top <= xs_s[-1] + 2.0) or (xs_s[0] - 2.0 <= xk <= xs_s[-1] + 2.0):
                    xq = float(np.clip(x_top, xs_s[0], xs_s[-1]))
                    ys_val = float(np.interp(xq, xs_s, ys_s))
                    best_top_y = ys_val if best_top_y is None else max(best_top_y, ys_val)
            if best_top_y is not None:
                clamped_top = min(best_top_y, float(bot_pts[k, 1]) - 6.0)
                if top_pts[k, 1] < clamped_top:
                    # Shorten along the baseline-to-top ray so x doesn't jut sideways past neighbors
                    dy_old = float(top_pts[k, 1]) - yk
                    if dy_old < -1e-3:
                        frac = max(0.0, min(1.0, (clamped_top - yk) / dy_old))
                        x_base = xk - (float(t_left[0] * end_pad) if k == 0 else (-float(t_right[0] * end_pad) if k == K - 1 else 0.0))
                        top_pts[k, 0] = x_base + frac * (x_top - x_base)
                    top_pts[k, 1] = clamped_top

            x_bot = float(bot_pts[k, 0])
            # Lower constraint: bot_pts[k, 1] cannot go lower (larger y) than seam_below
            best_bot_y = None
            for xs_s, ys_s in seams_below[i]:
                if (xs_s[0] - 2.0 <= x_bot <= xs_s[-1] + 2.0) or (xs_s[0] - 2.0 <= xk <= xs_s[-1] + 2.0):
                    xq = float(np.clip(x_bot, xs_s[0], xs_s[-1]))
                    ys_val = float(np.interp(xq, xs_s, ys_s))
                    best_bot_y = ys_val if best_bot_y is None else min(best_bot_y, ys_val)
            if best_bot_y is not None:
                clamped_bot = max(best_bot_y, float(top_pts[k, 1]) + 6.0)
                if bot_pts[k, 1] > clamped_bot:
                    dy_old = float(bot_pts[k, 1]) - yk
                    if dy_old > 1e-3:
                        frac = max(0.0, min(1.0, (clamped_bot - yk) / dy_old))
                        x_base = xk - (float(t_left[0] * end_pad) if k == 0 else (-float(t_right[0] * end_pad) if k == K - 1 else 0.0))
                        bot_pts[k, 0] = x_base + frac * (x_bot - x_base)
                    bot_pts[k, 1] = clamped_bot

        poly = np.concatenate([top_pts, bot_pts[::-1]], axis=0)
        poly[:, 0] = np.clip(poly[:, 0], 0.0, float(W - 1))
        poly[:, 1] = np.clip(poly[:, 1], 0.0, float(H - 1))
        poly_list = [[round(float(x), 2), round(float(y), 2)] for x, y in poly]
        bbox = [
            round(float(poly[:, 0].min()), 2),
            round(float(poly[:, 1].min()), 2),
            round(float(poly[:, 0].max()), 2),
            round(float(poly[:, 1].max()), 2),
        ]
        results.append(
            {
                "polygon_px": poly_list,
                "bbox_px": bbox,
                "n_seams_above": len(seams_above[i]),
                "n_seams_below": len(seams_below[i]),
            }
        )

    return results
