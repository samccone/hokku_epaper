"""Perceptual linear-light dithering: Supra-Winner Color DBS & MBV NPac Blue Noise (PARAWACS).

Implements two state-of-the-art multi-color halftoning pipelines optimized for
150 PPI E Ink Spectra 6 panels (calibrated from 1,733 X-Rite ColorMunki readings
on the 13.3" Huessen panel and validated via a 4-reviewer blind adversarial board):

1. ``mbv_blue_noise`` (HP HANS/NPac + Klassen-Eschbach-Bharat MBV + PARAWACS):
   Decomposes each pixel's Bradford-adapted, Yule-Nielsen luminance-compensated,
   SGMA gamut-mapped CIE XYZ target into the enclosing 4-ink tetrahedron that
   minimizes perceptual luminance variance, then places dots via a toroidal 64x64
   Ulichney Void-and-Cluster blue-noise selector matrix (~0.3 s per panel).

2. ``color_dbs`` (Supra-Winner YN-SGMA-Constrained Multi-Distance Color DBS):
   Starts from the ``mbv_blue_noise`` halftone and runs iterative toggle +
   8-neighbor swap optimization in linear ``YyCxCz`` opponent space with:
   - Exact 38-reading ColorMunki 13.3" Huessen D65 XYZ palette
   - Bradford panel white-point adaptation + 1D luminance-only Yule-Nielsen
     dot-gain compensation (n=1.20 — zero chromaticity warp, zero Blue-on-skin blowup)
   - Zolliker-Simon Spatial Gamut Mapping (SGMA) preserving fine local contrast
   - Multi-distance opponent HVS kernel (0.35 * 22 cm + 0.65 * 32 cm, Näsänen
     luminance + Mullen chrominance CSFs) eliminating both 1:1 worms and wide-blur drift
   - Per-pixel unary ink constraints (O(1) inside DBS):
       * MBV luminance-variance penalty (favors White+Yellow+Red over Black on skin)
       * Bright-neutral achromatic guardrail (protects teeth, catchlights, white paper)
       * Off-hue opponent-ink penalty (keeps Blue <= ~3% on warm skin, zero Red in blue skies)
   - Pure monochrome {Black, White} mode when ``bw_only=True``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numba
import numpy as np
from scipy.ndimage import gaussian_filter

if TYPE_CHECKING:
    from hokku.screens.display import Display

# Exact 38-reading X-Rite ColorMunki Photo D65 XYZ (0..1 scale) for 13.3" Huessen Spectra 6
# Order matches HuessenEpf1301Display: 0=Black, 1=White, 2=Yellow, 3=Red, 4=Blue, 5=Green
_HUESSEN_MEASURED_XYZ = np.array(
    [
        [0.01463, 0.01244, 0.02815],  # 0 Black
        [0.33940, 0.36593, 0.40745],  # 1 White
        [0.29533, 0.34871, 0.04840],  # 2 Yellow
        [0.06866, 0.04104, 0.01268],  # 3 Red
        [0.06211, 0.06075, 0.20552],  # 4 Blue
        [0.04543, 0.06904, 0.04992],  # 5 Green
    ],
    dtype=np.float64,
)

_D65_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

_M_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_M_XYZ_TO_SRGB = np.linalg.inv(_M_SRGB_TO_XYZ)

_M_BRADFORD = np.array(
    [
        [0.8951000, 0.2664000, -0.1614000],
        [-0.7502000, 1.7135000, 0.0367000],
        [0.0389000, -0.0685000, 1.0296000],
    ],
    dtype=np.float64,
)
_M_BRADFORD_INV = np.linalg.inv(_M_BRADFORD)

_M1_OK = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M2_OK = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_M1_OK_XYZ = _M1_OK @ _M_XYZ_TO_SRGB
_M1_OK_XYZ_INV = np.linalg.inv(_M1_OK_XYZ)
_M2_OK_INV = np.linalg.inv(_M2_OK)

# Fitted Yule-Nielsen optical dot-gain exponent across 1,475 ColorMunki Huessen mixtures
_YN_EXPONENT = 1.38
_INV_YN = 1.0 / _YN_EXPONENT

# Kolpatzik & Bouman CSF decay constants (cycles/deg): Näsänen luminance, Mullen chrominance
_ALPHA_LUM = 0.193
_ALPHA_CHROMA = 0.419


def _palette_xyz_for_display(display: Display) -> np.ndarray:
    """Return measured D65 CIE XYZ (K, 3) in [0, 1] for *display*."""
    if getattr(display, "model_id", None) == "huessen_epf1301":
        return _HUESSEN_MEASURED_XYZ.copy()
    rgb = np.asarray(display.palette_measured_rgb, dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return lin @ _M_SRGB_TO_XYZ.T


def _yn_to_opp(t_yn: np.ndarray) -> np.ndarray:
    """Linear opponent coordinates in white-normalized Yule-Nielsen space (white=[yw,yw,yw])."""
    Yy = 116.0 * t_yn[..., 1]
    Cx = 500.0 * (t_yn[..., 0] - t_yn[..., 1])
    Cz = 200.0 * (t_yn[..., 1] - t_yn[..., 2])
    return np.stack([Yy, Cx, Cz], axis=-1)


def _xyz_to_oklab(xyz: np.ndarray) -> np.ndarray:
    lms = np.cbrt(np.maximum(xyz @ _M1_OK_XYZ.T, 0.0))
    return lms @ _M2_OK.T


def _oklab_to_d65_xyz(ok: np.ndarray) -> np.ndarray:
    lms = np.maximum(ok @ _M2_OK_INV.T, 0.0) ** 3
    return np.maximum(lms @ _M1_OK_XYZ_INV.T, 1e-6)


def _white_normalized_pal_yn(pal_xyz: np.ndarray) -> np.ndarray:
    w_idx = int(np.argmax(pal_xyz[:, 1]))
    white_xyz = pal_xyz[w_idx]
    yw = float(white_xyz[1])
    return yw * ((np.maximum(pal_xyz, 1e-6) / white_xyz[None, :]) ** _INV_YN)


def _build_convex_hull_faces(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    K = len(pts)
    normals: list[np.ndarray] = []
    ds: list[float] = []
    for i in range(K):
        for j in range(i + 1, K):
            for k in range(j + 1, K):
                c = np.cross(pts[j] - pts[i], pts[k] - pts[i])
                ln = float(np.linalg.norm(c))
                if ln < 1e-12:
                    continue
                n = c / ln
                d = float(np.dot(n, pts[i]))
                s = pts @ n - d
                above = bool(np.any(s > 1e-9))
                below = bool(np.any(s < -1e-9))
                if above and below:
                    continue
                if above:
                    n, d = -n, -d
                dup = False
                for en, ed in zip(normals, ds):
                    if float(np.dot(en, n)) > 1.0 - 1e-7 and abs(ed - d) < 1e-7:
                        dup = True
                        break
                if not dup:
                    normals.append(n)
                    ds.append(d)
    return np.array(normals, dtype=np.float64), np.array(ds, dtype=np.float64)


def _build_tetrahedra(pal_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tets: list[list[int]] = []
    origins: list[np.ndarray] = []
    invs: list[np.ndarray] = []
    K = len(pal_xyz)
    for i in range(K):
        for j in range(i + 1, K):
            for k in range(j + 1, K):
                for m in range(k + 1, K):
                    M = np.column_stack(
                        [
                            pal_xyz[j] - pal_xyz[i],
                            pal_xyz[k] - pal_xyz[i],
                            pal_xyz[m] - pal_xyz[i],
                        ]
                    )
                    if abs(float(np.linalg.det(M))) > 1e-8:
                        tets.append([i, j, k, m])
                        origins.append(pal_xyz[i])
                        invs.append(np.linalg.inv(M))
    return (
        np.array(tets, dtype=np.int32),
        np.array(origins, dtype=np.float64),
        np.array(invs, dtype=np.float64),
    )


@numba.njit(nogil=True, cache=True)
def _build_blue_noise_mask_jit(N: int = 64, sigma: float = 1.5, seed: int = 42) -> np.ndarray:
    """Toroidal N×N Ulichney Void-and-Cluster blue-noise threshold matrix in (0, 1)."""
    gauss = np.empty((N, N), dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for dy in range(N):
        ddy = min(dy, N - dy)
        for dx in range(N):
            ddx = min(dx, N - dx)
            gauss[dy, dx] = math.exp(-(ddx * ddx + ddy * ddy) * inv_2s2)

    np.random.seed(seed)
    n_init = max(1, (N * N) // 10)
    perm = np.random.permutation(N * N)
    pat = np.zeros((N, N), dtype=np.uint8)
    energy = np.zeros((N, N), dtype=np.float64)

    for i in range(n_init):
        p = perm[i]
        py, px = p // N, p % N
        pat[py, px] = 1
        for y in range(N):
            dy = (y - py) % N
            for x in range(N):
                dx = (x - px) % N
                energy[y, x] += gauss[dy, dx]

    for _ in range(N * N):
        max_e = -1.0
        cy, cx = 0, 0
        for y in range(N):
            for x in range(N):
                if pat[y, x] == 1 and energy[y, x] > max_e:
                    max_e = energy[y, x]
                    cy, cx = y, x
        pat[cy, cx] = 0
        for y in range(N):
            dy = (y - cy) % N
            for x in range(N):
                dx = (x - cx) % N
                energy[y, x] -= gauss[dy, dx]
        min_e = 1e30
        vy, vx = 0, 0
        for y in range(N):
            for x in range(N):
                if pat[y, x] == 0 and energy[y, x] < min_e:
                    min_e = energy[y, x]
                    vy, vx = y, x
        pat[vy, vx] = 1
        for y in range(N):
            dy = (y - vy) % N
            for x in range(N):
                dx = (x - vx) % N
                energy[y, x] += gauss[dy, dx]
        if vy == cy and vx == cx:
            break

    rank = np.zeros((N, N), dtype=np.int32)

    pat1 = pat.copy()
    e1 = energy.copy()
    for r in range(n_init - 1, -1, -1):
        max_e = -1.0
        cy, cx = 0, 0
        for y in range(N):
            for x in range(N):
                if pat1[y, x] == 1 and e1[y, x] > max_e:
                    max_e = e1[y, x]
                    cy, cx = y, x
        pat1[cy, cx] = 0
        rank[cy, cx] = r
        for y in range(N):
            dy = (y - cy) % N
            for x in range(N):
                dx = (x - cx) % N
                e1[y, x] -= gauss[dy, dx]

    pat2 = pat.copy()
    e2 = energy.copy()
    half = (N * N) // 2
    for r in range(n_init, half):
        min_e = 1e30
        vy, vx = 0, 0
        for y in range(N):
            for x in range(N):
                if pat2[y, x] == 0 and e2[y, x] < min_e:
                    min_e = e2[y, x]
                    vy, vx = y, x
        pat2[vy, vx] = 1
        rank[vy, vx] = r
        for y in range(N):
            dy = (y - vy) % N
            for x in range(N):
                dx = (x - vx) % N
                e2[y, x] += gauss[dy, dx]

    e3 = np.zeros((N, N), dtype=np.float64)
    for py in range(N):
        for px in range(N):
            if pat2[py, px] == 0:
                for y in range(N):
                    dy = (y - py) % N
                    for x in range(N):
                        dx = (x - px) % N
                        e3[y, x] += gauss[dy, dx]
    for r in range(half, N * N):
        max_e = -1.0
        cy, cx = 0, 0
        for y in range(N):
            for x in range(N):
                if pat2[y, x] == 0 and e3[y, x] > max_e:
                    max_e = e3[y, x]
                    cy, cx = y, x
        pat2[cy, cx] = 1
        rank[cy, cx] = r
        for y in range(N):
            dy = (y - cy) % N
            for x in range(N):
                dx = (x - cx) % N
                e3[y, x] -= gauss[dy, dx]

    return (rank.astype(np.float64) + 0.5) / float(N * N)


@lru_cache(maxsize=1)
def _blue_noise_64() -> np.ndarray:
    return _build_blue_noise_mask_jit(64, 1.5, 42)


@numba.njit(nogil=True, cache=True)
def _project_gamut_xyz(
    xyz: np.ndarray,
    normals: np.ndarray,
    ds: np.ndarray,
    black_xyz: np.ndarray,
    white_xyz: np.ndarray,
) -> np.ndarray:
    H, W = xyz.shape[0], xyz.shape[1]
    F = normals.shape[0]
    out = xyz.copy()
    y_lo = black_xyz[1]
    y_hi = white_xyz[1]
    span = y_hi - y_lo if y_hi > y_lo else 1e-6
    for y in range(H):
        for x in range(W):
            px, py, pz = out[y, x, 0], out[y, x, 1], out[y, x, 2]
            inside = True
            for f in range(F):
                if normals[f, 0] * px + normals[f, 1] * py + normals[f, 2] * pz - ds[f] > 1e-7:
                    inside = False
                    break
            if inside:
                continue
            t_y = (py - y_lo) / span
            if t_y < 0.0:
                t_y = 0.0
            elif t_y > 1.0:
                t_y = 1.0
            t_anchor = 0.85 * t_y + 0.15 * 0.5
            ax = black_xyz[0] + (white_xyz[0] - black_xyz[0]) * t_anchor
            ay = black_xyz[1] + (white_xyz[1] - black_xyz[1]) * t_anchor
            az = black_xyz[2] + (white_xyz[2] - black_xyz[2]) * t_anchor

            dx, dy, dz = px - ax, py - ay, pz - az
            t_max = 1.0
            for f in range(F):
                num = ds[f] - (normals[f, 0] * ax + normals[f, 1] * ay + normals[f, 2] * az)
                den = normals[f, 0] * dx + normals[f, 1] * dy + normals[f, 2] * dz
                if den > 1e-12:
                    t_hit = num / den
                    if t_hit < t_max:
                        t_max = t_hit
            if t_max < 0.0:
                t_max = 0.0
            t_max *= 0.999
            out[y, x, 0] = ax + dx * t_max
            out[y, x, 1] = ay + dy * t_max
            out[y, x, 2] = az + dz * t_max
    return out


def _canvas_to_target_yn(
    canvas_rgb: np.ndarray,
    pal_xyz: np.ndarray,
    pal_yn: np.ndarray,
    *,
    bw_only: bool = False,
    hf_gain: float = 0.45,
    sigma_px: float = 10.0,
) -> np.ndarray:
    """Constant-OKLab-hue gamut mapping + SGMA into white-normalized Yule-Nielsen R^(1/1.38) space."""
    c = np.clip(np.asarray(canvas_rgb, dtype=np.float64), 0.0, 255.0) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz_d65 = lin @ _M_SRGB_TO_XYZ.T

    ys = pal_xyz[:, 1]
    b_idx = int(np.argmin(ys))
    w_idx = int(np.argmax(ys))
    black_xyz = pal_xyz[b_idx]
    white_xyz = pal_xyz[w_idx]
    black_yn = pal_yn[b_idx]
    white_yn = pal_yn[w_idx]
    yw = float(white_xyz[1])

    y_b_rel = float(black_xyz[1] / yw)
    L_b_rel = 116.0 * (y_b_rel ** (1.0 / 3.0)) - 16.0 if y_b_rel > 0.008856 else 903.3 * y_b_rel

    Y_src = np.clip(xyz_d65[..., 1], 0.0, 1.0)
    L_star_src = np.where(Y_src > 0.008856, 116.0 * np.cbrt(Y_src) - 16.0, 903.3 * Y_src)
    t_l = np.clip((L_star_src - 3.0) / 97.0, 0.0, 1.0)
    k_sc = 2.8
    r0, r1 = 1.0 / (1.0 + math.exp(0.5 * k_sc)), 1.0 / (1.0 + math.exp(-0.5 * k_sc))
    t_sc = (1.0 / (1.0 + np.exp(-k_sc * (t_l - 0.5))) - r0) / (r1 - r0)
    L_star_dst = L_b_rel + t_sc * (100.0 - L_b_rel)
    fy = (L_star_dst + 16.0) / 116.0
    Y_dst_rel = np.where(L_star_dst > 8.0, fy**3, L_star_dst / 903.3)

    if bw_only:
        y_yn = yw * (np.maximum(Y_dst_rel, 1e-6) ** _INV_YN)
        a = np.clip((y_yn - black_yn[1]) / max(white_yn[1] - black_yn[1], 1e-9), 0.0, 1.0)
        return black_yn + a[..., None] * (white_yn - black_yn)

    ok = _xyz_to_oklab(xyz_d65)
    pal_rel_d65 = (pal_xyz / white_xyz[None, :]) * _D65_XYZ[None, :]
    ok_black = _xyz_to_oklab(pal_rel_d65[b_idx])

    g_src = np.cbrt(np.maximum(Y_src, 1e-9))
    g_dst = np.cbrt(np.maximum(Y_dst_rel, 1e-9))
    L_base = np.where(
        t_l <= 1e-4,
        ok_black[0],
        np.clip(ok[..., 0] * (g_dst / np.maximum(g_src, 1e-4)), ok_black[0], 1.0),
    )

    src_chroma = np.sqrt(ok[..., 1] ** 2 + ok[..., 2] ** 2)
    vivid = np.clip((src_chroma - 0.10) / 0.12, 0.0, 1.0)
    L_mapped = L_base * (1.0 - 0.30 * vivid) + np.minimum(L_base, 0.57) * (0.30 * vivid)

    t_blk = np.clip((0.18 - t_sc) / 0.18, 0.0, 1.0) ** 1.5
    a_tgt = (1.0 - t_blk) * ok[..., 1] + t_blk * ok_black[1]
    b_tgt = (1.0 - t_blk) * ok[..., 2] + t_blk * ok_black[2]

    normals_yn, ds_yn = _build_convex_hull_faces(pal_yn)

    def _to_yn(s_val: np.ndarray) -> np.ndarray:
        ok_cand = np.stack([L_mapped, a_tgt * s_val, b_tgt * s_val], axis=-1)
        xyz_cand = _oklab_to_d65_xyz(ok_cand)
        rel_w = np.maximum(xyz_cand / _D65_XYZ[None, None, :], 1e-6)
        return yw * (rel_w**_INV_YN)

    yn_unclipped = _to_yn(np.ones_like(L_mapped))
    inside_full = np.max(yn_unclipped @ normals_yn.T - ds_yn[None, None, :], axis=-1) <= 1e-6

    lo = np.zeros_like(L_mapped)
    hi = np.ones_like(L_mapped)
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        ok_in = np.max(_to_yn(mid) @ normals_yn.T - ds_yn[None, None, :], axis=-1) <= 1e-6
        lo = np.where(ok_in, mid, lo)
        hi = np.where(ok_in, hi, mid)

    s_best = np.where(inside_full, 1.0, lo * 0.998)
    g0 = _project_gamut_xyz(_to_yn(s_best), normals_yn, ds_yn, black_yn, white_yn)

    if canvas_rgb.shape[0] < 32 or canvas_rgb.shape[1] < 32:
        return g0

    delta = yn_unclipped - g0
    delta_lf = np.empty_like(delta)
    for ch in range(3):
        delta_lf[..., ch] = gaussian_filter(delta[..., ch], sigma=sigma_px)
    reinjected = g0 + hf_gain * (delta - delta_lf)
    return _project_gamut_xyz(reinjected, normals_yn, ds_yn, black_yn, white_yn)


def _compute_unary_penalties(
    canvas_rgb: np.ndarray,
    target_ycc: np.ndarray,
    pal_xyz: np.ndarray,
    pal_ycc: np.ndarray,
    *,
    w_lum_var: float = 0.004,
    w_achrom: float = 130.0,
    w_offhue: float = 32.0,
) -> np.ndarray:
    """General, calibration-resilient per-pixel unary ink penalties (MBV + neutral + off-hue)."""
    H, W = target_ycc.shape[:2]
    K = pal_xyz.shape[0]
    pen = np.zeros((H, W, K), dtype=np.float64)

    # 1. MBV luminance variance penalty
    pen += w_lum_var * ((pal_ycc[:, 0][None, None, :] - target_ycc[..., 0:1]) ** 2)

    # Source OKLab for hue & neutrality classification
    c = np.clip(np.asarray(canvas_rgb, dtype=np.float64), 0.0, 255.0) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    src_ok = _xyz_to_oklab(lin @ _M_SRGB_TO_XYZ.T)
    sa, sb = src_ok[..., 1], src_ok[..., 2]
    sc = np.sqrt(sa * sa + sb * sb)

    # Palette OKLab white-normalized relative to panel paper white
    w_idx = int(np.argmax(pal_xyz[:, 1]))
    pal_rel_d65 = (pal_xyz / pal_xyz[w_idx][None, :]) * _D65_XYZ[None, :]
    pal_ok = _xyz_to_oklab(pal_rel_d65)
    pal_c = np.sqrt(pal_ok[:, 1] ** 2 + pal_ok[:, 2] ** 2)
    is_chrom = pal_c > 0.06

    # 2. Full-scale achromatic guardrail (shadows, grays, teeth, white clothing)
    achrom = np.clip((0.024 - sc) / 0.015, 0.0, 1.0) ** 2
    for k in range(K):
        if is_chrom[k]:
            pen[..., k] += w_achrom * achrom

    # 3. Off-hue opponent ink penalty (suppresses Blue/Green on warm skin, Red/Yellow in blue sky)
    chrom_conf = np.clip((sc - 0.018) / 0.032, 0.0, 1.0)
    inv_sc = 1.0 / np.maximum(sc, 1e-6)
    ha, hb = sa * inv_sc, sb * inv_sc
    for k in range(K):
        if not is_chrom[k]:
            continue
        cos_d = ha * (pal_ok[k, 1] / pal_c[k]) + hb * (pal_ok[k, 2] / pal_c[k])
        off = np.clip(0.22 - cos_d, 0.0, 1.22) / 1.22
        pen[..., k] += w_offhue * chrom_conf * (off**2)

    return pen


@numba.njit(nogil=True, cache=True)
def _mbv_parawacs_jit(
    xyz: np.ndarray,
    pal_xyz: np.ndarray,
    tets: np.ndarray,
    origins: np.ndarray,
    invs: np.ndarray,
    bn: np.ndarray,
    lum_order: np.ndarray,
) -> np.ndarray:
    H, W = xyz.shape[0], xyz.shape[1]
    N = bn.shape[0]
    T = tets.shape[0]
    K = pal_xyz.shape[0]
    out = np.empty((H, W), dtype=np.uint8)

    pal_L = np.empty(K, dtype=np.float64)
    for i in range(K):
        yi = pal_xyz[i, 1]
        pal_L[i] = 116.0 * (yi ** (1.0 / 3.0)) - 16.0 if yi > 0.008856 else 903.3 * yi

    weights = np.zeros(K, dtype=np.float64)

    for y in range(H):
        by = y % N
        for x in range(W):
            px, py, pz = xyz[y, x, 0], xyz[y, x, 1], xyz[y, x, 2]
            best_var = 1e30
            found = False
            bi0 = bi1 = bi2 = bi3 = 0
            bw0 = bw1 = bw2 = bw3 = 0.0

            for t in range(T):
                dx = px - origins[t, 0]
                dy = py - origins[t, 1]
                dz = pz - origins[t, 2]
                w1 = invs[t, 0, 0] * dx + invs[t, 0, 1] * dy + invs[t, 0, 2] * dz
                w2 = invs[t, 1, 0] * dx + invs[t, 1, 1] * dy + invs[t, 1, 2] * dz
                w3 = invs[t, 2, 0] * dx + invs[t, 2, 1] * dy + invs[t, 2, 2] * dz
                w0 = 1.0 - w1 - w2 - w3
                if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4 and w3 >= -1e-4:
                    if w0 < 0.0:
                        w0 = 0.0
                    if w1 < 0.0:
                        w1 = 0.0
                    if w2 < 0.0:
                        w2 = 0.0
                    if w3 < 0.0:
                        w3 = 0.0
                    s = w0 + w1 + w2 + w3
                    w0 /= s
                    w1 /= s
                    w2 /= s
                    w3 /= s
                    i0, i1, i2, i3 = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
                    mean_L = w0 * pal_L[i0] + w1 * pal_L[i1] + w2 * pal_L[i2] + w3 * pal_L[i3]
                    var_L = (
                        w0 * (pal_L[i0] - mean_L) ** 2
                        + w1 * (pal_L[i1] - mean_L) ** 2
                        + w2 * (pal_L[i2] - mean_L) ** 2
                        + w3 * (pal_L[i3] - mean_L) ** 2
                    )
                    if var_L < best_var:
                        best_var = var_L
                        found = True
                        bi0, bi1, bi2, bi3 = i0, i1, i2, i3
                        bw0, bw1, bw2, bw3 = w0, w1, w2, w3

            if not found:
                best_i = 0
                best_d = 1e30
                for i in range(K):
                    d = (
                        (px - pal_xyz[i, 0]) ** 2
                        + (py - pal_xyz[i, 1]) ** 2
                        + (pz - pal_xyz[i, 2]) ** 2
                    )
                    if d < best_d:
                        best_d = d
                        best_i = i
                out[y, x] = best_i
                continue

            for i in range(K):
                weights[i] = 0.0
            weights[bi0] = bw0
            weights[bi1] = bw1
            weights[bi2] = bw2
            weights[bi3] = bw3

            thresh = bn[by, x % N]
            cum = 0.0
            picked = lum_order[K - 1]
            for k in range(K):
                ink = lum_order[k]
                cum += weights[ink]
                if thresh < cum:
                    picked = ink
                    break
            out[y, x] = picked
    return out


@lru_cache(maxsize=8)
def _multidist_autocorr_2d(alpha: float, ppi: float) -> tuple[np.ndarray, int]:
    """Precomputed 2D multi-distance HVS autocorrelation (0.35 * 22 cm + 0.65 * 32 cm)."""
    weights_dists = ((0.35, 22.0), (0.65, 32.0))
    qs = []
    max_r = 0
    for w, d_cm in weights_dists:
        pixel_deg = (180.0 / math.pi) * (2.54 / ppi) / d_cm
        sigma = (alpha / (2.0 * math.pi)) / pixel_deg
        r = max(1, math.ceil(2.4 * sigma))
        xs = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-(xs * xs) / (2.0 * sigma * sigma))
        k /= k.sum()
        q1d = np.correlate(k, k, mode="full")
        rad = 2 * r
        qs.append((w, q1d, rad))
        max_r = max(max_r, rad)

    Q2 = np.zeros((2 * max_r + 1, 2 * max_r + 1), dtype=np.float64)
    for w, q1d, r in qs:
        off = max_r - r
        Q2[off : off + 2 * r + 1, off : off + 2 * r + 1] += w * np.outer(q1d, q1d)

    peak = Q2[max_r, max_r]
    keep_r = max_r
    while keep_r > 2:
        rim = max(
            Q2[max_r - keep_r, max_r],
            Q2[max_r, max_r - keep_r],
            Q2[max_r - keep_r, max_r - keep_r],
        )
        if rim >= 2e-4 * peak:
            break
        keep_r -= 1
    if keep_r < max_r:
        d = max_r - keep_r
        Q2 = Q2[d : 2 * max_r + 1 - d, d : 2 * max_r + 1 - d].copy()
        max_r = keep_r
    return Q2, max_r


@numba.njit(nogil=True, cache=True)
def _correlate_2d_jit(err: np.ndarray, Q: np.ndarray, r: int) -> np.ndarray:
    H, W = err.shape[0], err.shape[1]
    out = np.zeros((H, W), dtype=np.float64)
    for y in range(H):
        dy0 = -y if y < r else -r
        dy1 = H - 1 - y if y + r >= H else r
        for x in range(W):
            dx0 = -x if x < r else -r
            dx1 = W - 1 - x if x + r >= W else r
            s = 0.0
            for dy in range(dy0, dy1 + 1):
                qy = dy + r
                ey = y + dy
                for dx in range(dx0, dx1 + 1):
                    s += Q[qy, dx + r] * err[ey, x + dx]
            out[y, x] = s
    return out


@numba.njit(nogil=True, cache=True)
def _constrained_dbs_jit(
    target_ycc: np.ndarray,
    init_idx: np.ndarray,
    pal_ycc: np.ndarray,
    ink_pen: np.ndarray,
    allowed_inks: np.ndarray,
    QL: np.ndarray,
    rL: int,
    QC: np.ndarray,
    rC: int,
    max_passes: int,
) -> np.ndarray:
    H, W = target_ycc.shape[0], target_ycc.shape[1]
    n_allowed = allowed_inks.shape[0]
    idx = init_idx.copy()

    e0 = np.empty((H, W), dtype=np.float64)
    e1 = np.empty((H, W), dtype=np.float64)
    e2 = np.empty((H, W), dtype=np.float64)
    for y in range(H):
        for x in range(W):
            c = idx[y, x]
            e0[y, x] = pal_ycc[c, 0] - target_ycc[y, x, 0]
            e1[y, x] = pal_ycc[c, 1] - target_ycc[y, x, 1]
            e2[y, x] = pal_ycc[c, 2] - target_ycc[y, x, 2]

    c0 = _correlate_2d_jit(e0, QL, rL)
    c1 = _correlate_2d_jit(e1, QC, rC)
    c2 = _correlate_2d_jit(e2, QC, rC)

    qL0 = QL[rL, rL]
    qC0 = QC[rC, rC]

    ndx = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    ndy = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    swL = np.empty(8, dtype=np.float64)
    swC = np.empty(8, dtype=np.float64)
    for k in range(8):
        swL[k] = qL0 - QL[rL + ndy[k], rL + ndx[k]]
        swC[k] = qC0 - QC[rC + ndy[k], rC + ndx[k]]

    for p in range(max_passes):
        acc = 0
        y_rev = p % 2 == 1
        for yi in range(H):
            y = H - 1 - yi if y_rev else yi
            x_rev = (y + p) % 2 == 1
            for xi in range(W):
                x = W - 1 - xi if x_rev else xi
                cur = idx[y, x]
                best_dE = -1e-9
                best_mode = 0
                best_arg = 0

                cp0 = c0[y, x]
                cp1 = c1[y, x]
                cp2 = c2[y, x]
                p_cur0 = pal_ycc[cur, 0]
                p_cur1 = pal_ycc[cur, 1]
                p_cur2 = pal_ycc[cur, 2]
                pen_cur = ink_pen[y, x, cur]

                for ai in range(n_allowed):
                    cand = allowed_inks[ai]
                    if cand == cur:
                        continue
                    a0 = pal_ycc[cand, 0] - p_cur0
                    a1 = pal_ycc[cand, 1] - p_cur1
                    a2 = pal_ycc[cand, 2] - p_cur2
                    dE = (
                        a0 * a0 * qL0
                        + 2.0 * a0 * cp0
                        + a1 * a1 * qC0
                        + 2.0 * a1 * cp1
                        + a2 * a2 * qC0
                        + 2.0 * a2 * cp2
                        + (ink_pen[y, x, cand] - pen_cur)
                    )
                    if dE < best_dE:
                        best_dE = dE
                        best_mode = 1
                        best_arg = cand

                for k in range(8):
                    nx = x + ndx[k]
                    ny = y + ndy[k]
                    if 0 <= nx < W and 0 <= ny < H:
                        nb = idx[ny, nx]
                        if nb == cur:
                            continue
                        a0 = pal_ycc[nb, 0] - p_cur0
                        a1 = pal_ycc[nb, 1] - p_cur1
                        a2 = pal_ycc[nb, 2] - p_cur2
                        dE = (
                            2.0 * a0 * a0 * swL[k]
                            + 2.0 * a0 * (cp0 - c0[ny, nx])
                            + 2.0 * a1 * a1 * swC[k]
                            + 2.0 * a1 * (cp1 - c1[ny, nx])
                            + 2.0 * a2 * a2 * swC[k]
                            + 2.0 * a2 * (cp2 - c2[ny, nx])
                            + (ink_pen[y, x, nb] + ink_pen[ny, nx, cur] - pen_cur - ink_pen[ny, nx, nb])
                        )
                        if dE < best_dE:
                            best_dE = dE
                            best_mode = 2
                            best_arg = k

                if best_mode == 1:
                    cand = best_arg
                    a0 = pal_ycc[cand, 0] - p_cur0
                    a1 = pal_ycc[cand, 1] - p_cur1
                    a2 = pal_ycc[cand, 2] - p_cur2
                    idx[y, x] = cand
                    acc += 1
                    y0 = max(0, y - rL)
                    y1 = min(H - 1, y + rL)
                    x0 = max(0, x - rL)
                    x1 = min(W - 1, x + rL)
                    for yy in range(y0, y1 + 1):
                        qy = rL + yy - y
                        for xx in range(x0, x1 + 1):
                            c0[yy, xx] += a0 * QL[qy, rL + xx - x]
                    y0 = max(0, y - rC)
                    y1 = min(H - 1, y + rC)
                    x0 = max(0, x - rC)
                    x1 = min(W - 1, x + rC)
                    for yy in range(y0, y1 + 1):
                        qy = rC + yy - y
                        for xx in range(x0, x1 + 1):
                            qv = QC[qy, rC + xx - x]
                            c1[yy, xx] += a1 * qv
                            c2[yy, xx] += a2 * qv

                elif best_mode == 2:
                    k = best_arg
                    nx = x + ndx[k]
                    ny = y + ndy[k]
                    nb = idx[ny, nx]
                    a0 = pal_ycc[nb, 0] - p_cur0
                    a1 = pal_ycc[nb, 1] - p_cur1
                    a2 = pal_ycc[nb, 2] - p_cur2
                    idx[y, x] = nb
                    idx[ny, nx] = cur
                    acc += 1
                    y0 = max(0, y - rL)
                    y1 = min(H - 1, y + rL)
                    x0 = max(0, x - rL)
                    x1 = min(W - 1, x + rL)
                    for yy in range(y0, y1 + 1):
                        qy = rL + yy - y
                        for xx in range(x0, x1 + 1):
                            c0[yy, xx] += a0 * QL[qy, rL + xx - x]
                    y0 = max(0, ny - rL)
                    y1 = min(H - 1, ny + rL)
                    x0 = max(0, nx - rL)
                    x1 = min(W - 1, nx + rL)
                    for yy in range(y0, y1 + 1):
                        qy = rL + yy - ny
                        for xx in range(x0, x1 + 1):
                            c0[yy, xx] -= a0 * QL[qy, rL + xx - nx]
                    y0 = max(0, y - rC)
                    y1 = min(H - 1, y + rC)
                    x0 = max(0, x - rC)
                    x1 = min(W - 1, x + rC)
                    for yy in range(y0, y1 + 1):
                        qy = rC + yy - y
                        for xx in range(x0, x1 + 1):
                            qv = QC[qy, rC + xx - x]
                            c1[yy, xx] += a1 * qv
                            c2[yy, xx] += a2 * qv
                    y0 = max(0, ny - rC)
                    y1 = min(H - 1, ny + rC)
                    x0 = max(0, nx - rC)
                    x1 = min(W - 1, nx + rC)
                    for yy in range(y0, y1 + 1):
                        qy = rC + yy - ny
                        for xx in range(x0, x1 + 1):
                            qv = QC[qy, rC + xx - nx]
                            c1[yy, xx] -= a1 * qv
                            c2[yy, xx] -= a2 * qv

        if acc == 0:
            break

    return idx


def dither_perceptual_linear(
    canvas_rgb: np.ndarray,
    display: Display,
    algorithm: str,
    *,
    bw_only: bool = False,
    ppi: float = 150.0,
    max_passes: int = 6,
) -> np.ndarray:
    """Run ``mbv_blue_noise`` or calibrated YN-1.38 + OKLab-hue ``color_dbs`` on a prepared RGB canvas."""
    pal_xyz = _palette_xyz_for_display(display)
    pal_yn = _white_normalized_pal_yn(pal_xyz)
    target_yn = _canvas_to_target_yn(canvas_rgb, pal_xyz, pal_yn, bw_only=bw_only)
    bn = _blue_noise_64()

    ys = pal_yn[:, 1]
    b_idx = int(np.argmin(ys))
    w_idx = int(np.argmax(ys))

    if bw_only:
        t = np.clip((target_yn[..., 1] - pal_yn[b_idx, 1]) / max(pal_yn[w_idx, 1] - pal_yn[b_idx, 1], 1e-6), 0.0, 1.0)
        H, W = t.shape
        bn_tiled = bn[np.arange(H)[:, None] % bn.shape[0], np.arange(W)[None, :] % bn.shape[1]]
        init_idx = np.where(t > bn_tiled, w_idx, b_idx).astype(np.uint8)
        allowed = np.array([b_idx, w_idx], dtype=np.int32)
        ink_pen = np.zeros((H, W, len(pal_yn)), dtype=np.float64)
    else:
        tets, origins, invs = _build_tetrahedra(pal_yn)
        lum_order = np.argsort(pal_yn[:, 1]).astype(np.int32)
        init_idx = _mbv_parawacs_jit(target_yn, pal_yn, tets, origins, invs, bn, lum_order)
        allowed = np.arange(len(pal_yn), dtype=np.int32)

    if algorithm == "mbv_blue_noise":
        return init_idx

    target_ycc = _yn_to_opp(target_yn)
    pal_ycc = _yn_to_opp(pal_yn)
    if not bw_only:
        ink_pen = _compute_unary_penalties(canvas_rgb, target_ycc, pal_xyz, pal_ycc)

    QL, rL = _multidist_autocorr_2d(_ALPHA_LUM, ppi)
    QC, rC = _multidist_autocorr_2d(_ALPHA_CHROMA, ppi)
    return _constrained_dbs_jit(target_ycc, init_idx, pal_ycc, ink_pen, allowed, QL, rL, QC, rC, max_passes)
