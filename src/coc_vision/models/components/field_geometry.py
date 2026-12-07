"""Home village isometric lattice geometry, mask encoding, and fitting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SCREEN_W = 1600
SCREEN_H = 900
MAP_TILES = 50
BUILD_INSET = 3
MAP_SLOPE = 0.75

MASK_NEG = 0
MASK_IGNORE = 128
MASK_POS = 255

FIELD_CHANNELS: tuple[str, str, str] = ("playable", "no_deploy", "wall")

_HUD_Y_MIN = 727
_UI_PANELS: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 480, 260),
    (1230, 0, 1600, 220),
    (680, 0, 920, 110),
    (0, 620, 760, 712),
    (1320, 570, 1600, 712),
)
_PERIOD_MIN = 12.0
_PERIOD_MAX = 35.0
_EDGE_NORMALS: tuple[tuple[str, float, float, bool], ...] = (
    ("u_min", -0.6, 0.8, True),
    ("u_max", 0.6, -0.8, True),
    ("v_min", 0.6, 0.8, False),
    ("v_max", -0.6, -0.8, False),
)


@dataclass(frozen=True)
class FieldLattice:
    """Isometric 50x50 tile lattice for a Clash of Clans home village."""

    period: float
    u0: float
    v0: float

    @classmethod
    def from_center(cls, cx: float, cy: float, period: float) -> FieldLattice:
        """Construct a lattice from its screen center ``(cx, cy)`` and tile period."""
        half = MAP_TILES / 2.0
        u0 = cy - MAP_SLOPE * cx + half * period
        v0 = cy + MAP_SLOPE * cx - half * period
        return cls(period=float(period), u0=float(u0), v0=float(v0))

    @property
    def center(self) -> tuple[float, float]:
        """Return the screen ``(x, y)`` coordinates of tile corner ``(25, 25)``."""
        half = MAP_TILES / 2.0
        return self.at(half, half)

    @property
    def tile_width(self) -> float:
        """Return the horizontal width of one tile in screen pixels."""
        return self.period / MAP_SLOPE

    def at(self, i: float, j: float) -> tuple[float, float]:
        """Map tile coordinates ``(i, j)`` to screen ``(x, y)``."""
        u = self.u0 - i * self.period
        v = self.v0 + j * self.period
        return ((v - u) / (2.0 * MAP_SLOPE), (u + v) / 2.0)

    def tile_of(self, x: float, y: float) -> tuple[float, float]:
        """Map screen ``(x, y)`` to tile coordinates ``(i, j)``."""
        u = y - MAP_SLOPE * x
        v = y + MAP_SLOPE * x
        return ((self.u0 - u) / self.period, (v - self.v0) / self.period)

    def diamond(self, lo: float = 0.0, hi: float = 50.0) -> dict[str, tuple[float, float]]:
        """Return the four corners of the ``[lo, hi]`` tile square."""
        return {
            "left": self.at(lo, lo),
            "top": self.at(hi, lo),
            "right": self.at(hi, hi),
            "bottom": self.at(lo, hi),
        }

    def map_corners(self) -> dict[str, tuple[float, float]]:
        """Return the four corners of the full 50x50 playable map."""
        return self.diamond(0.0, float(MAP_TILES))

    def buildable_corners(self) -> dict[str, tuple[float, float]]:
        """Return the four corners of the 44x44 buildable area."""
        return self.diamond(float(BUILD_INSET), float(MAP_TILES - BUILD_INSET))

    def render_diamond_mask(
        self,
        out_hw: tuple[int, int],
        screen_hw: tuple[int, int] = (SCREEN_H, SCREEN_W),
        lo: float = 0.0,
        hi: float = 50.0,
    ) -> np.ndarray:
        """Rasterize the ``[lo, hi]`` diamond into a boolean mask of shape ``out_hw``."""
        h, w = out_hw
        h_scr, w_scr = screen_hw
        xs = (np.arange(w, dtype=np.float64) + 0.5) * (w_scr / w)
        ys = (np.arange(h, dtype=np.float64) + 0.5) * (h_scr / h)
        u = ys[:, None] - MAP_SLOPE * xs[None, :]
        v = ys[:, None] + MAP_SLOPE * xs[None, :]
        i = (self.u0 - u) / self.period
        j = (v - self.v0) / self.period
        return (i >= lo) & (i <= hi) & (j >= lo) & (j <= hi)

    def corner_errors(self, other: FieldLattice) -> dict[str, float]:
        """Compute per-corner and summary distances in screen pixels against ``other``."""
        c1 = self.map_corners()
        c2 = other.map_corners()
        errs = {
            k: math.hypot(c1[k][0] - c2[k][0], c1[k][1] - c2[k][1])
            for k in ("left", "top", "right", "bottom")
        }
        vals = list(errs.values())
        cx1, cy1 = self.center
        cx2, cy2 = other.center
        errs["mean"] = float(sum(vals) / len(vals))
        errs["max"] = float(max(vals))
        errs["period_err"] = float(abs(self.period - other.period))
        errs["center_err"] = float(math.hypot(cx1 - cx2, cy1 - cy2))
        return errs


def _extract_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract horizontal foreground runs ``(row, start_col, end_col)``."""
    padded = np.pad(mask.astype(bool), ((0, 0), (1, 1)), constant_values=False)
    diff = np.diff(padded.astype(np.int8), axis=1)
    start_r, start_c = np.nonzero(diff == 1)
    _, end_c = np.nonzero(diff == -1)
    return start_r, start_c, end_c


def _merge_adjacent_runs(
    start_r: np.ndarray, start_c: np.ndarray, end_c: np.ndarray, h: int
) -> list[int]:
    """Build union-find parent table linking 4-connected horizontal runs."""
    n_runs = len(start_r)
    parent = list(range(n_runs))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    row_bounds = np.searchsorted(start_r, np.arange(h + 1))
    for r in range(h - 1):
        a, a_end = int(row_bounds[r]), int(row_bounds[r + 1])
        b, b_end = int(row_bounds[r + 1]), int(row_bounds[r + 2])
        while a < a_end and b < b_end:
            if int(end_c[a]) <= int(start_c[b]):
                a += 1
            elif int(end_c[b]) <= int(start_c[a]):
                b += 1
            else:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
                if int(end_c[a]) <= int(end_c[b]):
                    a += 1
                else:
                    b += 1
    return [find(k) for k in range(n_runs)]


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the largest 4-connected foreground component."""
    bmask = mask.astype(bool, copy=False)
    if not np.any(bmask):
        return np.zeros_like(bmask, dtype=bool)
    h, w = bmask.shape
    if h * w > 32768 and h >= 8 and w >= 8:
        pad_h = (-h) % 4
        pad_w = (-w) % 4
        padded = np.pad(bmask, ((0, pad_h), (0, pad_w)), constant_values=False)
        ch, cw = padded.shape[0] // 4, padded.shape[1] // 4
        coarse = padded.reshape(ch, 4, cw, 4).any(axis=(1, 3))
        coarse_lcc = _largest_connected_component(coarse)
        coarse_dilated = _dilate_3x3(coarse_lcc)
        up = np.repeat(np.repeat(coarse_dilated, 4, axis=0), 4, axis=1)[:h, :w]
        return bmask & up

    start_r, start_c, end_c = _extract_runs(bmask)
    if len(start_r) == 0:
        return np.zeros_like(bmask, dtype=bool)

    roots = _merge_adjacent_runs(start_r, start_c, end_c, h)
    comp_sizes: dict[int, int] = {}
    for k, root in enumerate(roots):
        comp_sizes[root] = comp_sizes.get(root, 0) + int(end_c[k] - start_c[k])
    best_root = max(comp_sizes, key=lambda k: comp_sizes[k])

    out = np.zeros((h, w), dtype=bool)
    for k, root in enumerate(roots):
        if root == best_root:
            out[int(start_r[k]), int(start_c[k]) : int(end_c[k])] = True
    return out


def _robust_weighted_mean(values: np.ndarray, weights: np.ndarray, tol: float) -> float:
    """Compute a weighted mean after rejecting outliers farther than ``tol`` from median."""
    med = float(np.median(values))
    keep = np.abs(values - med) <= tol
    if not np.any(keep):
        return med
    v_in = values[keep]
    w_in = weights[keep]
    w_sum = float(np.sum(w_in))
    return float(np.sum(v_in * w_in) / w_sum) if w_sum > 0.0 else float(np.mean(v_in))


def _dilate_3x3(mask: np.ndarray) -> np.ndarray:
    """Dilate a 2D boolean mask by a 3x3 structuring element."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2]
        | p[:-2, 1:-1]
        | p[:-2, 2:]
        | p[1:-1, :-2]
        | p[1:-1, 1:-1]
        | p[1:-1, 2:]
        | p[2:, :-2]
        | p[2:, 1:-1]
        | p[2:, 2:]
    )


def _estimate_single_edge(
    prob: np.ndarray,
    rc_idx: tuple[np.ndarray, np.ndarray],
    edge_spec: tuple[str, float, float, bool],
    spacing: tuple[float, float],
    dg_dn: np.ndarray,
) -> float | None:
    """Estimate one diamond edge coordinate via 0.5-crossing interpolation."""
    _, nx, ny, is_u = edge_spec
    r_idx, c_idx = rc_idx
    sx, sy = spacing
    dc = 1 if nx > 0.0 else -1
    dr = 1 if ny > 0.0 else -1
    p0 = prob[r_idx, c_idx]
    pv = prob[r_idx + dr, c_idx]
    ph = prob[r_idx, c_idx + dc]
    cross_v = (p0 < 0.5) & (pv >= 0.5) & (pv > p0)
    cross_h = (p0 < 0.5) & (ph >= 0.5) & (ph > p0)
    any_cross = cross_v | cross_h

    if np.any(any_cross):
        r_c = r_idx[any_cross]
        c_c = c_idx[any_cross]
        p_c = p0[any_cross]
        cv = cross_v[any_cross]
        ch = cross_h[any_cross]
        pv_c = pv[any_cross]
        ph_c = ph[any_cross]

        u_sum = np.zeros(len(r_c), dtype=np.float64)
        cnt = np.zeros(len(r_c), dtype=np.float64)
        if np.any(cv):
            tv = (0.5 - p_c[cv]) / (pv_c[cv] - p_c[cv])
            xv = (c_c[cv].astype(np.float64) + 0.5) * sx
            yv = (r_c[cv].astype(np.float64) + 0.5 + tv * dr) * sy
            u_sum[cv] += (yv - MAP_SLOPE * xv) if is_u else (yv + MAP_SLOPE * xv)
            cnt[cv] += 1.0
        if np.any(ch):
            th = (0.5 - p_c[ch]) / (ph_c[ch] - p_c[ch])
            xh = (c_c[ch].astype(np.float64) + 0.5 + th * dc) * sx
            yh = (r_c[ch].astype(np.float64) + 0.5) * sy
            u_sum[ch] += (yh - MAP_SLOPE * xh) if is_u else (yh + MAP_SLOPE * xh)
            cnt[ch] += 1.0
        coord = u_sum / cnt
        weights = dg_dn[any_cross]
    else:
        delta = np.clip((0.5 - p0) / dg_dn, -max(sx, sy), max(sx, sy))
        xc = (c_idx.astype(np.float64) + 0.5) * sx + delta * nx
        yc = (r_idx.astype(np.float64) + 0.5) * sy + delta * ny
        coord = (yc - MAP_SLOPE * xc) if is_u else (yc + MAP_SLOPE * xc)
        weights = dg_dn

    return _robust_weighted_mean(coord, weights, max(sx, sy) * 1.25)


def _extract_edge_positions(
    prob: np.ndarray, comp: np.ndarray, screen_hw: tuple[int, int]
) -> dict[str, float]:
    """Estimate ``u_min``, ``u_max``, ``v_min``, ``v_max`` from interior gradients."""
    h, w = prob.shape
    if h < 6 or w < 6:
        return {}
    h_scr, w_scr = screen_hw
    sx = w_scr / w
    sy = h_scr / h

    gx_mask = 0.5 * (prob[2:-2, 3:-1] - prob[2:-2, 1:-3])
    gy_mask = 0.5 * (prob[3:-1, 2:-2] - prob[1:-3, 2:-2])
    gx = gx_mask / sx
    gy = gy_mask / sy
    g_norm_mask = np.hypot(gx_mask, gy_mask)
    g_norm = np.hypot(gx, gy)

    near_comp = _dilate_3x3(_dilate_3x3(comp))[2:-2, 2:-2]
    valid_g = near_comp & (g_norm_mask > 0.12) & (g_norm > 1e-6)
    if not np.any(valid_g):
        return {}

    ys_idx, xs_idx = np.nonzero(valid_g)
    r_idx = ys_idx + 2
    c_idx = xs_idx + 2
    gx_v = gx[ys_idx, xs_idx]
    gy_v = gy[ys_idx, xs_idx]
    gn_v = g_norm[ys_idx, xs_idx]

    edges: dict[str, float] = {}
    for spec in _EDGE_NORMALS:
        name, nx, ny, _ = spec
        dg_dn = gx_v * nx + gy_v * ny
        sel = (dg_dn / gn_v) >= 0.55
        if int(np.count_nonzero(sel)) < 6:
            continue
        est = _estimate_single_edge(prob, (r_idx[sel], c_idx[sel]), spec, (sx, sy), dg_dn[sel])
        if est is not None:
            edges[name] = est
    return edges


def _solve_square_from_edges(edges: dict[str, float]) -> tuple[FieldLattice | None, float]:
    """Solve ``(period, u0, v0)`` from 3 or 4 detected diamond edges."""
    has_u = "u_min" in edges and "u_max" in edges
    has_v = "v_min" in edges and "v_max" in edges
    if not (has_u or has_v) or len(edges) < 3:
        return None, 0.0

    if has_u and has_v:
        p_u = (edges["u_max"] - edges["u_min"]) / MAP_TILES
        p_v = (edges["v_max"] - edges["v_min"]) / MAP_TILES
        period_diff = abs(p_u - p_v)
        period = 0.5 * (p_u + p_v)
        u0 = 0.5 * (edges["u_max"] + (edges["u_min"] + MAP_TILES * period))
        v0 = 0.5 * (edges["v_min"] + (edges["v_max"] - MAP_TILES * period))
    elif has_u:
        period = (edges["u_max"] - edges["u_min"]) / MAP_TILES
        period_diff = 0.0
        u0 = edges["u_max"]
        v0 = edges["v_min"] if "v_min" in edges else edges["v_max"] - MAP_TILES * period
    else:
        period = (edges["v_max"] - edges["v_min"]) / MAP_TILES
        period_diff = 0.0
        v0 = edges["v_min"]
        u0 = edges["u_max"] if "u_max" in edges else edges["u_min"] + MAP_TILES * period

    if not (_PERIOD_MIN <= period <= _PERIOD_MAX):
        return None, period_diff
    return FieldLattice(period=float(period), u0=float(u0), v0=float(v0)), float(period_diff)


def _soft_iou_uv(
    prob: np.ndarray,
    prob_sum: float,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    lattice: FieldLattice,
) -> float:
    """Compute soft IoU using precomputed screen ``(u, v)`` grids."""
    u_hi = lattice.u0
    u_lo = lattice.u0 - MAP_TILES * lattice.period
    v_lo = lattice.v0
    v_hi = lattice.v0 + MAP_TILES * lattice.period
    m = (u_grid >= u_lo) & (u_grid <= u_hi) & (v_grid >= v_lo) & (v_grid <= v_hi)
    inter = float(np.sum(prob[m]))
    union = prob_sum + float(np.count_nonzero(m)) - inter
    return inter / union if union > 0.0 else 0.0


def _refine_lattice(
    lattice: FieldLattice, prob: np.ndarray, screen_hw: tuple[int, int]
) -> tuple[FieldLattice, float]:
    """Refine ``(u0, v0, period)`` via brief 1D coordinate search on soft IoU."""
    h, w = prob.shape
    h_scr, w_scr = screen_hw
    step = 3 if h * w > 32768 else 1
    p_ref = np.ascontiguousarray(prob[::step, ::step], dtype=np.float32)
    p_sum = float(np.sum(p_ref))

    xs = ((np.arange(0, w, step, dtype=np.float32) + 0.5) * (w_scr / w))[None, :]
    ys = ((np.arange(0, h, step, dtype=np.float32) + 0.5) * (h_scr / h))[:, None]
    u_grid = ys - np.float32(MAP_SLOPE) * xs
    v_grid = ys + np.float32(MAP_SLOPE) * xs

    best = lattice
    best_iou = _soft_iou_uv(p_ref, p_sum, u_grid, v_grid, best)

    for step_uv, step_p in ((0.5, 0.02), (0.15, 0.005)):
        for delta in (-step_uv, step_uv):
            cand = FieldLattice(best.period, best.u0 + delta, best.v0)
            iou = _soft_iou_uv(p_ref, p_sum, u_grid, v_grid, cand)
            if iou > best_iou + 1e-6:
                best, best_iou = cand, iou
        for delta in (-step_uv, step_uv):
            cand = FieldLattice(best.period, best.u0, best.v0 + delta)
            iou = _soft_iou_uv(p_ref, p_sum, u_grid, v_grid, cand)
            if iou > best_iou + 1e-6:
                best, best_iou = cand, iou
        for delta in (-step_p, step_p):
            p_cand = best.period + delta
            if _PERIOD_MIN <= p_cand <= _PERIOD_MAX:
                cand = FieldLattice(p_cand, best.u0, best.v0)
                iou = _soft_iou_uv(p_ref, p_sum, u_grid, v_grid, cand)
                if iou > best_iou + 1e-6:
                    best, best_iou = cand, iou
    return best, best_iou


def fit_lattice_from_mask(
    playable_prob: np.ndarray,
    screen_hw: tuple[int, int] = (SCREEN_H, SCREEN_W),
    threshold: float = 0.5,
) -> tuple[FieldLattice | None, dict[str, float]]:
    """Fit a ``FieldLattice`` from a predicted ``playable`` probability map.

    Args:
        playable_prob: 2D array of playable probabilities in ``[0, 1]``.
        screen_hw: Reference screen height and width ``(H, W)``.
        threshold: Foreground threshold for connected-component extraction.

    Returns:
        Tuple ``(lattice, diag)`` where ``lattice`` is ``None`` on failure and
        ``diag`` contains ``edges_found``, ``period_diff_px``, and ``fit_iou``.
    """
    prob = np.asarray(playable_prob, dtype=np.float64)
    comp = _largest_connected_component(prob >= threshold)
    edges = _extract_edge_positions(prob, comp, screen_hw)
    diag: dict[str, float] = {
        "edges_found": float(len(edges)),
        "period_diff_px": 0.0,
        "fit_iou": 0.0,
    }
    lattice, period_diff = _solve_square_from_edges(edges)
    diag["period_diff_px"] = period_diff
    if lattice is None:
        return None, diag

    refined, fit_iou = _refine_lattice(lattice, prob, screen_hw)
    diag["fit_iou"] = fit_iou
    return refined, diag


def _to_mask_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize a boolean or uint8 mask channel to ``{0, 128, 255}`` uint8."""
    if arr.dtype == np.bool_:
        return np.where(arr, MASK_POS, MASK_NEG).astype(np.uint8)
    return arr.astype(np.uint8, copy=False)


def encode_field_mask(playable: np.ndarray, no_deploy: np.ndarray, wall: np.ndarray) -> np.ndarray:
    """Encode ``(playable, no_deploy, wall)`` masks into a uint8 ``(H, W, 3)`` RGB image."""
    return np.stack(
        [_to_mask_uint8(playable), _to_mask_uint8(no_deploy), _to_mask_uint8(wall)], axis=-1
    )


def decode_field_mask(mask_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode a uint8 ``(H, W, 3)`` RGB mask into ``(targets, valid)`` float32 ``(3, H, W)``.

    Values ``>= 192`` map to ``(1.0, 1.0)``, values ``<= 64`` map to ``(0.0, 1.0)``,
    and intermediate values ``65..191`` map to ignore ``(0.0, 0.0)``.
    """
    chw = np.transpose(mask_rgb, (2, 0, 1))
    targets = (chw >= 192).astype(np.float32)
    valid = ((chw >= 192) | (chw <= 64)).astype(np.float32)
    return targets, valid


def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    """Compute the local mean over a ``(2*radius + 1)`` square using edge padding."""
    out = arr
    k = 2 * radius + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius + 1, radius)
        cs = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        n = out.shape[axis]
        lo = np.arange(n)
        hi = lo + k
        out = (cs[hi, :] - cs[lo, :]) / k if axis == 0 else (cs[:, hi] - cs[:, lo]) / k
    return out


def _detect_red_stroke(screen_rgb: np.ndarray) -> np.ndarray:
    """Detect thin CoC red deployment-line pixels, excluding UI panels and solid red roofs."""
    hs, ws = screen_rgb.shape[:2]
    rgb = screen_rgb.astype(np.float32, copy=False)
    if rgb.max() <= 1.0:
        rgb = rgb * 255.0

    red_dom = rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])
    is_red = (red_dom >= 40.0) & (rgb[..., 0] >= 80.0)
    local_contrast = red_dom - _box_mean(red_dom, 4)
    local_fill = _box_mean(is_red.astype(np.float32), 2)
    red_mask = is_red & (local_contrast >= 25.0) & (local_fill <= 0.48)

    hud_row = round(_HUD_Y_MIN * hs / SCREEN_H)
    red_mask[hud_row:, :] = False
    for x0, y0, x1, y1 in _UI_PANELS:
        sx0 = round(x0 * ws / SCREEN_W)
        sx1 = round(x1 * ws / SCREEN_W)
        sy0 = round(y0 * hs / SCREEN_H)
        sy1 = round(y1 * hs / SCREEN_H)
        red_mask[sy0:sy1, sx0:sx1] = False
    return red_mask


def red_line_boundary_metrics(
    screen_rgb: np.ndarray,
    pred_no_deploy_prob: np.ndarray,
    playable_mask: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Measure alignment between CoC red deployment lines and predicted ``no_deploy`` edges.

    Args:
        screen_rgb: Input RGB image ``(Hs, Ws, 3)`` uint8 or float.
        pred_no_deploy_prob: Predicted ``no_deploy`` probability map ``(Hm, Wm)``.
        playable_mask: Optional boolean mask restricting evaluation to playable tiles.
        threshold: Probability threshold for binarizing ``pred_no_deploy_prob``.

    Returns:
        Dictionary with ``red_pixels``, ``boundary_hit_rate``, and ``mean_dist_px``.
    """
    hm, wm = pred_no_deploy_prob.shape
    hs, ws = screen_rgb.shape[:2]
    red_mask = _detect_red_stroke(screen_rgb)

    ry, rx = np.nonzero(red_mask)
    if playable_mask is not None and len(ry) > 0:
        ph, pw = playable_mask.shape
        keep = playable_mask[(ry * ph) // hs, (rx * pw) // ws].astype(bool)
        ry, rx = ry[keep], rx[keep]

    nd_bin = pred_no_deploy_prob >= threshold
    if playable_mask is not None:
        if playable_mask.shape != (hm, wm):
            pr = (np.arange(hm) * playable_mask.shape[0]) // hm
            pc = (np.arange(wm) * playable_mask.shape[1]) // wm
            nd_bin = nd_bin & playable_mask[np.ix_(pr, pc)].astype(bool)
        else:
            nd_bin = nd_bin & playable_mask.astype(bool)
    padded = np.pad(nd_bin, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    boundary = nd_bin & (~eroded)
    by, bx = np.nonzero(boundary)

    n_red = len(ry)
    if n_red == 0:
        return {"red_pixels": 0.0, "boundary_hit_rate": 0.0, "mean_dist_px": 0.0}
    if len(by) == 0:
        return {
            "red_pixels": float(n_red),
            "boundary_hit_rate": 0.0,
            "mean_dist_px": float(SCREEN_W),
        }

    ry_s = (ry.astype(np.float32) + 0.5) * (SCREEN_H / hs)
    rx_s = (rx.astype(np.float32) + 0.5) * (SCREEN_W / ws)
    by_s = (by.astype(np.float32) + 0.5) * (SCREEN_H / hm)
    bx_s = (bx.astype(np.float32) + 0.5) * (SCREEN_W / wm)

    min_dists = np.empty(n_red, dtype=np.float32)
    chunk = 512
    for i in range(0, n_red, chunk):
        dy = ry_s[i : i + chunk, None] - by_s[None, :]
        dx = rx_s[i : i + chunk, None] - bx_s[None, :]
        min_dists[i : i + chunk] = np.sqrt(np.min(dx * dx + dy * dy, axis=1))

    return {
        "red_pixels": float(n_red),
        "boundary_hit_rate": float(np.mean(min_dists <= 6.0)),
        "mean_dist_px": float(np.mean(min_dists)),
    }
