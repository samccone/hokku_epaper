//! Yule-Nielsen (n=1.38) + Constant-OKLab-Hue SGMA Multi-Distance Color DBS & MBV Blue Noise.
//!
//! Calibrated against all 1,733 X-Rite ColorMunki Photo readings of the 13.3" Huessen
//! Spectra 6 panel (`campaign.jsonl`, fitted Yule-Nielsen `n = 1.38`, 1.65 ΔE):
//! - Halftone mixing and HVS error correlation operate in white-normalized Yule-Nielsen
//!   `R^(1/1.38)` space where optical dot-gain mixing on glass is strictly linear
//!   (eliminating the +72% red-ink green-absorption dot-gain underestimate that caused
//!   warm skin, wood, and scarlet reds to shift magenta).
//! - Out-of-gamut colors are mapped at constant perceptual OKLab hue into the 6-ink
//!   Yule-Nielsen convex hull (eliminating linear-XYZ gamut-clipping Abney hue twist),
//!   followed by Zolliker-Simon Spatial Gamut Mapping (SGMA) for fine local contrast.

use std::path::Path;
use std::sync::OnceLock;

use image::imageops::{self, FilterType};
use image::{DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage};

use crate::config::{AppConfig, DitherAlgorithm, Orientation};
use crate::panel::{HUESSEN_MEASURED_XYZ, PANEL_H, PANEL_W};

const D65_XYZ: [f64; 3] = [0.95047, 1.00000, 1.08883];

const M_SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

const M1_OK: [[f64; 3]; 3] = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
];

const M2_OK: [[f64; 3]; 3] = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
];

const ALPHA_LUM: f64 = 0.193;
const ALPHA_CHROMA: f64 = 0.419;
const PANEL_PPI: f64 = 150.0;

/// Fitted Yule-Nielsen optical dot-gain exponent across 1,475 ColorMunki Huessen mixtures.
const YN_EXPONENT: f64 = 1.38;
const INV_YN: f64 = 1.0 / YN_EXPONENT;

const SGMA_HF_GAIN: f32 = 0.45;
const SGMA_SIGMA_PX: f64 = 10.0;

const W_LUM_VAR: f32 = 0.004;
const W_ACHROM: f32 = 130.0;
const W_OFFHUE: f32 = 32.0;

const MAX_SOURCE_LONG_SIDE: u32 = 2400;

/// Metadata extracted while decoding a source image.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub rgb: RgbImage,
    pub orig_w: u32,
    pub orig_h: u32,
    pub is_bw: bool,
}

/// Decode any supported image file with EXIF auto-orientation and memory-safe pre-shrink.
pub fn load_source_image(path: &Path) -> Result<DecodedImage, String> {
    let reader = ImageReader::open(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?
        .with_guessed_format()
        .map_err(|e| format!("failed to detect image format for {}: {e}", path.display()))?;

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| format!("failed to decode {}: {e}", path.display()))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("failed to read pixels from {}: {e}", path.display()))?;
    dyn_img.apply_orientation(orientation);

    let orig_w = dyn_img.width();
    let orig_h = dyn_img.height();
    if orig_w == 0 || orig_h == 0 {
        return Err("image has zero dimensions".into());
    }

    let long = orig_w.max(orig_h);
    if long > MAX_SOURCE_LONG_SIDE {
        let scale = MAX_SOURCE_LONG_SIDE as f64 / long as f64;
        let nw = ((orig_w as f64 * scale).round() as u32).max(1);
        let nh = ((orig_h as f64 * scale).round() as u32).max(1);
        dyn_img = dyn_img.resize_exact(nw, nh, FilterType::Triangle);
    }

    let rgb = match dyn_img {
        DynamicImage::ImageRgb8(rgb) => rgb,
        other => {
            let rgba = other.to_rgba8();
            let (w, h) = rgba.dimensions();
            let mut out = RgbImage::new(w, h);
            for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
                let a = src[3] as u32;
                if a == 255 {
                    *dst = Rgb([src[0], src[1], src[2]]);
                } else {
                    let inv = 255 - a;
                    let r = ((src[0] as u32 * a + 255 * inv + 127) / 255) as u8;
                    let g = ((src[1] as u32 * a + 255 * inv + 127) / 255) as u8;
                    let b = ((src[2] as u32 * a + 255 * inv + 127) / 255) as u8;
                    *dst = Rgb([r, g, b]);
                }
            }
            out
        }
    };

    let is_bw = detect_bw(&rgb);
    Ok(DecodedImage {
        rgb,
        orig_w,
        orig_h,
        is_bw,
    })
}

fn detect_bw(rgb: &RgbImage) -> bool {
    let (w, h) = rgb.dimensions();
    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);
    let m1_xyz = mat3_mul(&M1_OK, &mat3_inv(&M_SRGB_TO_XYZ));
    let mut chromas = Vec::with_capacity(4096);
    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            let p = rgb.get_pixel(x, y).0;
            let xyz = srgb_u8_to_xyz(p);
            let ok = xyz_to_oklab(xyz, &m1_xyz);
            chromas.push((ok[1] * ok[1] + ok[2] * ok[2]).sqrt());
            x += step_x;
        }
        y += step_y;
    }
    if chromas.is_empty() {
        return false;
    }
    chromas.sort_by(|a, b| a.total_cmp(b));
    let idx = ((chromas.len() as f64 * 0.98) as usize).min(chromas.len() - 1);
    chromas[idx] < 0.025
}

pub fn render_palette_indices(
    src: &RgbImage,
    is_bw: bool,
    orientation: Orientation,
    cfg: &AppConfig,
) -> Vec<u8> {
    let (canvas, padding_mask) = prepare_canvas(src, orientation, cfg);
    let bw_only = cfg.bw_auto_detect && is_bw;
    let mut idx = dither_perceptual_linear(
        &canvas,
        PANEL_W,
        PANEL_H,
        cfg.dither_algorithm,
        bw_only,
        PANEL_PPI,
        cfg.dbs_max_passes,
    );
    for (p, &is_pad) in idx.iter_mut().zip(padding_mask.iter()) {
        if is_pad {
            *p = 1;
        }
    }
    idx
}

fn prepare_canvas(
    src: &RgbImage,
    orientation: Orientation,
    cfg: &AppConfig,
) -> (RgbImage, Vec<bool>) {
    let portrait = orientation == Orientation::Portrait;
    let (vis_w, vis_h) = if portrait {
        (PANEL_W as u32, PANEL_H as u32)
    } else {
        (PANEL_H as u32, PANEL_W as u32)
    };

    let (src_w, src_h) = src.dimensions();
    let scale_fit = (vis_w as f64 / src_w as f64).min(vis_h as f64 / src_h as f64);
    let scale_cover = (vis_w as f64 / src_w as f64).max(vis_h as f64 / src_h as f64);
    let zoom_ratio = (scale_cover / scale_fit - 1.0) as f32;
    let use_cover = cfg.crop_to_fill_threshold > 0.0 && zoom_ratio <= cfg.crop_to_fill_threshold;

    let (mut composed, mut pad_mask) = if use_cover {
        let scaled_w = ((src_w as f64 * scale_cover).ceil() as u32).max(vis_w);
        let scaled_h = ((src_h as f64 * scale_cover).ceil() as u32).max(vis_h);
        let resized = imageops::resize(src, scaled_w, scaled_h, FilterType::Lanczos3);
        let x_off = (scaled_w - vis_w) / 2;
        let y_off = (scaled_h - vis_h) / 2;
        let cropped = imageops::crop_imm(&resized, x_off, y_off, vis_w, vis_h).to_image();
        (cropped, vec![false; (vis_w * vis_h) as usize])
    } else {
        let new_w = ((src_w as f64 * scale_fit) as u32).clamp(1, vis_w);
        let new_h = ((src_h as f64 * scale_fit) as u32).clamp(1, vis_h);
        let resized = imageops::resize(src, new_w, new_h, FilterType::Lanczos3);
        let mut canvas = RgbImage::from_pixel(vis_w, vis_h, Rgb([255, 255, 255]));
        let x_off = (vis_w - new_w) / 2;
        let y_off = (vis_h - new_h) / 2;
        imageops::overlay(&mut canvas, &resized, x_off as i64, y_off as i64);
        let mut mask = vec![true; (vis_w * vis_h) as usize];
        for y in y_off..y_off + new_h {
            let row = (y * vis_w) as usize;
            for x in x_off..x_off + new_w {
                mask[row + x as usize] = false;
            }
        }
        (canvas, mask)
    };

    if (cfg.prepare_contrast - 1.0).abs() > 1e-4 {
        apply_contrast_in_place(&mut composed, cfg.prepare_contrast);
    }
    if cfg.prepare_usm_amount > 0.0 && cfg.prepare_usm_radius > 0.0 {
        composed = apply_unsharp_mask(&composed, cfg.prepare_usm_radius, cfg.prepare_usm_amount, 3);
    }

    if !portrait {
        let rotated = imageops::rotate90(&composed);
        let mut rot_mask = vec![false; PANEL_W * PANEL_H];
        let vw = vis_w as usize;
        let vh = vis_h as usize;
        for y in 0..vh {
            for x in 0..vw {
                let dst_x = vh - 1 - y;
                let dst_y = x;
                rot_mask[dst_y * PANEL_W + dst_x] = pad_mask[y * vw + x];
            }
        }
        composed = rotated;
        pad_mask = rot_mask;
    }

    (composed, pad_mask)
}

fn apply_contrast_in_place(img: &mut RgbImage, factor: f32) {
    let mut sum = 0.0f64;
    let n = (img.width() as usize * img.height() as usize) as f64;
    for p in img.pixels() {
        sum += 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
    }
    let mean = (sum / n.max(1.0)) as f32;
    for p in img.pixels_mut() {
        for c in 0..3 {
            let v = mean + (p[c] as f32 - mean) * factor;
            p[c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn apply_unsharp_mask(img: &RgbImage, radius: f32, percent: f32, threshold: i32) -> RgbImage {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    let mut ch_buf = vec![0.0f32; n];
    let mut out = img.clone();
    let gain = percent / 100.0;

    for ch in 0..3 {
        for (i, p) in img.pixels().enumerate() {
            ch_buf[i] = p[ch] as f32;
        }
        let blurred = gaussian_blur_2d(&ch_buf, w, h, radius as f64);
        for (i, p) in out.pixels_mut().enumerate() {
            let orig = ch_buf[i];
            let diff = orig - blurred[i];
            if diff.abs() >= threshold as f32 {
                p[ch] = (orig + gain * diff).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

// ── Linear algebra helpers (3×3) ────────────────────────────────────────────

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

#[inline]
fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_det(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mat3_inv(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = mat3_det(m);
    let inv = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn srgb_u8_to_lin(v: u8) -> f64 {
    let c = v as f64 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_u8_to_xyz(rgb: [u8; 3]) -> [f64; 3] {
    mat3_vec(
        &M_SRGB_TO_XYZ,
        [
            srgb_u8_to_lin(rgb[0]),
            srgb_u8_to_lin(rgb[1]),
            srgb_u8_to_lin(rgb[2]),
        ],
    )
}

/// Linear opponent coordinates in white-normalized Yule-Nielsen space (`white = [yw, yw, yw]`).
/// Strictly linear in `yn_xyz` (so HVS convolution matches physical YN dot-gain mixing)
/// and zero-chroma (`Cx = 0, Cz = 0`) at panel paper white.
#[inline]
fn yn_to_opp(yn: [f64; 3]) -> [f32; 3] {
    [
        (116.0 * yn[1]) as f32,
        (500.0 * (yn[0] - yn[1])) as f32,
        (200.0 * (yn[1] - yn[2])) as f32,
    ]
}

#[inline]
fn xyz_to_oklab(xyz: [f64; 3], m1_xyz: &[[f64; 3]; 3]) -> [f64; 3] {
    let lms = mat3_vec(m1_xyz, xyz);
    let cbrt = [
        lms[0].max(0.0).cbrt(),
        lms[1].max(0.0).cbrt(),
        lms[2].max(0.0).cbrt(),
    ];
    mat3_vec(&M2_OK, cbrt)
}

#[inline]
fn oklab_to_d65_xyz(ok: [f64; 3], m2_inv: &[[f64; 3]; 3], m1_xyz_inv: &[[f64; 3]; 3]) -> [f64; 3] {
    let lms_cbrt = mat3_vec(m2_inv, ok);
    let l0 = lms_cbrt[0].max(0.0);
    let l1 = lms_cbrt[1].max(0.0);
    let l2 = lms_cbrt[2].max(0.0);
    let xyz = mat3_vec(m1_xyz_inv, [l0 * l0 * l0, l1 * l1 * l1, l2 * l2 * l2]);
    [xyz[0].max(1e-6), xyz[1].max(1e-6), xyz[2].max(1e-6)]
}

fn white_normalized_pal_yn(pal_xyz: &[[f64; 3]; 6]) -> [[f64; 3]; 6] {
    let w = pal_xyz[1];
    let yw = w[1];
    let mut out = [[0.0; 3]; 6];
    for k in 0..6 {
        out[k] = [
            yw * (pal_xyz[k][0].max(1e-6) / w[0]).powf(INV_YN),
            yw * (pal_xyz[k][1].max(1e-6) / w[1]).powf(INV_YN),
            yw * (pal_xyz[k][2].max(1e-6) / w[2]).powf(INV_YN),
        ];
    }
    out
}

// ── Separable Gaussian blur (reflect boundary) ──────────────────────────────

fn gaussian_blur_2d(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let r = (3.5 * sigma).ceil() as usize;
    if r == 0 {
        return src.to_vec();
    }
    let mut kern = vec![0.0f32; 2 * r + 1];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f64;
    for i in 0..=2 * r {
        let d = i as f64 - r as f64;
        let v = (-d * d * inv_2s2).exp();
        kern[i] = v as f32;
        sum += v;
    }
    let inv_sum = (1.0 / sum) as f32;
    for v in &mut kern {
        *v *= inv_sum;
    }

    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for k in 0..=2 * r {
                let sx = reflect_idx(x as isize + k as isize - r as isize, w);
                acc += src[row + sx] * kern[k];
            }
            tmp[row + x] = acc;
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for k in 0..=2 * r {
                let sy = reflect_idx(y as isize + k as isize - r as isize, h);
                acc += tmp[sy * w + x] * kern[k];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

#[inline]
fn reflect_idx(mut idx: isize, len: usize) -> usize {
    let n = len as isize;
    if n <= 1 {
        return 0;
    }
    while idx < 0 || idx >= n {
        if idx < 0 {
            idx = -idx - 1;
        }
        if idx >= n {
            idx = 2 * n - 1 - idx;
        }
    }
    idx as usize
}

// ── Convex hull + tetrahedra + blue noise ───────────────────────────────────

struct HullFaces {
    normals: Vec<[f64; 3]>,
    ds: Vec<f64>,
}

impl HullFaces {
    #[inline]
    fn contains(&self, p: [f64; 3]) -> bool {
        for (n, &d) in self.normals.iter().zip(self.ds.iter()) {
            if n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - d > 1e-6 {
                return false;
            }
        }
        true
    }
}

struct Tetrahedron {
    idx: [usize; 4],
    origin: [f64; 3],
    inv_m: [[f64; 3]; 3],
}

fn build_convex_hull_faces(pts: &[[f64; 3]; 6]) -> HullFaces {
    let mut normals: Vec<[f64; 3]> = Vec::new();
    let mut ds: Vec<f64> = Vec::new();

    for i in 0..6 {
        for j in (i + 1)..6 {
            for k in (j + 1)..6 {
                let c = cross3(sub3(pts[j], pts[i]), sub3(pts[k], pts[i]));
                let ln = dot3(c, c).sqrt();
                if ln < 1e-12 {
                    continue;
                }
                let mut n = [c[0] / ln, c[1] / ln, c[2] / ln];
                let mut d = dot3(n, pts[i]);
                let mut above = false;
                let mut below = false;
                for p in pts {
                    let s = dot3(*p, n) - d;
                    if s > 1e-9 {
                        above = true;
                    }
                    if s < -1e-9 {
                        below = true;
                    }
                }
                if above && below {
                    continue;
                }
                if above {
                    n = [-n[0], -n[1], -n[2]];
                    d = -d;
                }
                let dup = normals
                    .iter()
                    .zip(ds.iter())
                    .any(|(&en, &ed)| dot3(en, n) > 1.0 - 1e-7 && (ed - d).abs() < 1e-7);
                if !dup {
                    normals.push(n);
                    ds.push(d);
                }
            }
        }
    }
    HullFaces { normals, ds }
}

fn build_tetrahedra(pts: &[[f64; 3]; 6]) -> Vec<Tetrahedron> {
    let mut tets = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            for k in (j + 1)..6 {
                for m in (k + 1)..6 {
                    let e1 = sub3(pts[j], pts[i]);
                    let e2 = sub3(pts[k], pts[i]);
                    let e3 = sub3(pts[m], pts[i]);
                    let mat = [
                        [e1[0], e2[0], e3[0]],
                        [e1[1], e2[1], e3[1]],
                        [e1[2], e2[2], e3[2]],
                    ];
                    if mat3_det(&mat).abs() > 1e-8 {
                        tets.push(Tetrahedron {
                            idx: [i, j, k, m],
                            origin: pts[i],
                            inv_m: mat3_inv(&mat),
                        });
                    }
                }
            }
        }
    }
    tets
}

fn blue_noise_64() -> &'static [f64; 64 * 64] {
    static MASK: OnceLock<Box<[f64; 64 * 64]>> = OnceLock::new();
    MASK.get_or_init(|| {
        const N: usize = 64;
        const NN: usize = N * N;
        let sigma = 1.5f64;
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        let mut gauss = vec![0.0f64; NN];
        for dy in 0..N {
            let ddy = dy.min(N - dy) as f64;
            for dx in 0..N {
                let ddx = dx.min(N - dx) as f64;
                gauss[dy * N + dx] = (-(ddx * ddx + ddy * ddy) * inv_2s2).exp();
            }
        }

        let mut perm: Vec<usize> = (0..NN).collect();
        let mut rng: u64 = 42;
        for i in (1..NN).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = (rng as usize) % (i + 1);
            perm.swap(i, j);
        }

        let n_init = NN / 10;
        let mut pat = vec![0u8; NN];
        let mut energy = vec![0.0f64; NN];

        let add_energy = |e: &mut [f64], py: usize, px: usize, sign: f64| {
            for y in 0..N {
                let dy = (y + N - py) % N;
                let g_row = dy * N;
                let e_row = y * N;
                for x in 0..N {
                    let dx = (x + N - px) % N;
                    e[e_row + x] += sign * gauss[g_row + dx];
                }
            }
        };

        for &p in perm.iter().take(n_init) {
            let (py, px) = (p / N, p % N);
            pat[p] = 1;
            add_energy(&mut energy, py, px, 1.0);
        }

        for _ in 0..NN {
            let mut max_e = -1.0;
            let mut c_idx = 0;
            for i in 0..NN {
                if pat[i] == 1 && energy[i] > max_e {
                    max_e = energy[i];
                    c_idx = i;
                }
            }
            pat[c_idx] = 0;
            add_energy(&mut energy, c_idx / N, c_idx % N, -1.0);

            let mut min_e = 1e30;
            let mut v_idx = 0;
            for i in 0..NN {
                if pat[i] == 0 && energy[i] < min_e {
                    min_e = energy[i];
                    v_idx = i;
                }
            }
            pat[v_idx] = 1;
            add_energy(&mut energy, v_idx / N, v_idx % N, 1.0);
            if v_idx == c_idx {
                break;
            }
        }

        let mut rank = vec![0usize; NN];

        let mut pat1 = pat.clone();
        let mut e1 = energy.clone();
        for r in (0..n_init).rev() {
            let mut max_e = -1.0;
            let mut c_idx = 0;
            for i in 0..NN {
                if pat1[i] == 1 && e1[i] > max_e {
                    max_e = e1[i];
                    c_idx = i;
                }
            }
            pat1[c_idx] = 0;
            rank[c_idx] = r;
            add_energy(&mut e1, c_idx / N, c_idx % N, -1.0);
        }

        let mut pat2 = pat;
        let mut e2 = energy;
        let half = NN / 2;
        for r in n_init..half {
            let mut min_e = 1e30;
            let mut v_idx = 0;
            for i in 0..NN {
                if pat2[i] == 0 && e2[i] < min_e {
                    min_e = e2[i];
                    v_idx = i;
                }
            }
            pat2[v_idx] = 1;
            rank[v_idx] = r;
            add_energy(&mut e2, v_idx / N, v_idx % N, 1.0);
        }

        let mut e3 = vec![0.0f64; NN];
        for i in 0..NN {
            if pat2[i] == 0 {
                add_energy(&mut e3, i / N, i % N, 1.0);
            }
        }
        for r in half..NN {
            let mut max_e = -1.0;
            let mut c_idx = 0;
            for i in 0..NN {
                if pat2[i] == 0 && e3[i] > max_e {
                    max_e = e3[i];
                    c_idx = i;
                }
            }
            pat2[c_idx] = 1;
            rank[c_idx] = r;
            add_energy(&mut e3, c_idx / N, c_idx % N, -1.0);
        }

        let mut out = Box::new([0.0f64; NN]);
        for i in 0..NN {
            out[i] = (rank[i] as f64 + 0.5) / NN as f64;
        }
        out
    })
}

// ── Multi-distance HVS autocorrelation kernel ───────────────────────────────

struct Kernel2D {
    data: Vec<f32>,
    r: usize,
    size: usize,
}

fn build_multidist_autocorr(alpha: f64, ppi: f64) -> Kernel2D {
    let weights_dists = [(0.35f64, 22.0f64), (0.65f64, 32.0f64)];
    let mut qs: Vec<(f64, Vec<f64>, usize)> = Vec::new();
    let mut max_r = 0usize;

    for (w, d_cm) in weights_dists {
        let pixel_deg = (180.0 / std::f64::consts::PI) * (2.54 / ppi) / d_cm;
        let sigma = (alpha / (2.0 * std::f64::consts::PI)) / pixel_deg;
        let r = (2.4 * sigma).ceil().max(1.0) as usize;
        let len = 2 * r + 1;
        let mut k = vec![0.0f64; len];
        let mut sum = 0.0;
        for i in 0..len {
            let x = i as f64 - r as f64;
            let v = (-(x * x) / (2.0 * sigma * sigma)).exp();
            k[i] = v;
            sum += v;
        }
        for v in &mut k {
            *v /= sum;
        }
        let qlen = 2 * len - 1;
        let mut q1d = vec![0.0f64; qlen];
        for i in 0..len {
            for j in 0..len {
                q1d[i + j] += k[i] * k[j];
            }
        }
        let rad = 2 * r;
        max_r = max_r.max(rad);
        qs.push((w, q1d, rad));
    }

    let full_size = 2 * max_r + 1;
    let mut q2 = vec![0.0f64; full_size * full_size];
    for (w, q1d, r) in &qs {
        let off = max_r - r;
        let len = 2 * r + 1;
        for y in 0..len {
            for x in 0..len {
                q2[(off + y) * full_size + (off + x)] += w * q1d[y] * q1d[x];
            }
        }
    }

    let peak = q2[max_r * full_size + max_r];
    let mut keep_r = max_r;
    while keep_r > 2 {
        let rim = q2[(max_r - keep_r) * full_size + max_r]
            .max(q2[max_r * full_size + (max_r - keep_r)])
            .max(q2[(max_r - keep_r) * full_size + (max_r - keep_r)]);
        if rim >= 2e-4 * peak {
            break;
        }
        keep_r -= 1;
    }

    let size = 2 * keep_r + 1;
    let mut data = vec![0.0f32; size * size];
    let d = max_r - keep_r;
    for y in 0..size {
        for x in 0..size {
            data[y * size + x] = q2[(d + y) * full_size + (d + x)] as f32;
        }
    }

    Kernel2D {
        data,
        r: keep_r,
        size,
    }
}

fn hvs_kernels_150ppi() -> &'static (Kernel2D, Kernel2D) {
    static KERNELS: OnceLock<(Kernel2D, Kernel2D)> = OnceLock::new();
    KERNELS.get_or_init(|| {
        (
            build_multidist_autocorr(ALPHA_LUM, PANEL_PPI),
            build_multidist_autocorr(ALPHA_CHROMA, PANEL_PPI),
        )
    })
}

// ── Constant-OKLab-Hue Gamut Mapping into White-Normalized YN-1.38 Space ────

#[inline]
fn project_point_yn(
    p: [f64; 3],
    hull: &HullFaces,
    black_yn: [f64; 3],
    white_yn: [f64; 3],
) -> [f32; 3] {
    if hull.contains(p) {
        return [p[0] as f32, p[1] as f32, p[2] as f32];
    }
    let y_lo = black_yn[1];
    let y_hi = white_yn[1];
    let span = (y_hi - y_lo).max(1e-6);
    let t_y = ((p[1] - y_lo) / span).clamp(0.0, 1.0);
    let t_anchor = 0.85 * t_y + 0.15 * 0.5;
    let ax = black_yn[0] + (white_yn[0] - black_yn[0]) * t_anchor;
    let ay = black_yn[1] + (white_yn[1] - black_yn[1]) * t_anchor;
    let az = black_yn[2] + (white_yn[2] - black_yn[2]) * t_anchor;
    let (dx, dy, dz) = (p[0] - ax, p[1] - ay, p[2] - az);

    let mut t_max = 1.0f64;
    for (n, &d) in hull.normals.iter().zip(hull.ds.iter()) {
        let num = d - (n[0] * ax + n[1] * ay + n[2] * az);
        let den = n[0] * dx + n[1] * dy + n[2] * dz;
        if den > 1e-12 {
            let t_hit = num / den;
            if t_hit < t_max {
                t_max = t_hit;
            }
        }
    }
    t_max = t_max.max(0.0) * 0.999;
    [
        (ax + dx * t_max) as f32,
        (ay + dy * t_max) as f32,
        (az + dz * t_max) as f32,
    ]
}

fn canvas_to_target_yn(
    canvas: &RgbImage,
    w: usize,
    h: usize,
    pal_xyz: &[[f64; 3]; 6],
    pal_yn: &[[f64; 3]; 6],
    bw_only: bool,
) -> Vec<[f32; 3]> {
    let black_xyz = pal_xyz[0];
    let white_xyz = pal_xyz[1];
    let yw = white_xyz[1];
    let black_yn = pal_yn[0];
    let white_yn = pal_yn[1];

    let y_b_rel = black_xyz[1] / yw;
    let l_b_rel = if y_b_rel > 0.008856 {
        116.0 * y_b_rel.cbrt() - 16.0
    } else {
        903.3 * y_b_rel
    };

    let m_xyz_to_srgb = mat3_inv(&M_SRGB_TO_XYZ);
    let m1_xyz = mat3_mul(&M1_OK, &m_xyz_to_srgb);
    let m1_xyz_inv = mat3_inv(&m1_xyz);
    let m2_inv = mat3_inv(&M2_OK);

    let blk_rel_d65 = [
        (black_xyz[0] / white_xyz[0]) * D65_XYZ[0],
        (black_xyz[1] / white_xyz[1]) * D65_XYZ[1],
        (black_xyz[2] / white_xyz[2]) * D65_XYZ[2],
    ];
    let ok_black = xyz_to_oklab(blk_rel_d65, &m1_xyz);

    let k_sc = 2.8f64;
    let r0 = 1.0 / (1.0 + (0.5 * k_sc).exp());
    let r1 = 1.0 / (1.0 + (-0.5 * k_sc).exp());
    let r_span = r1 - r0;

    let hull = build_convex_hull_faces(pal_yn);
    let n = w * h;

    if bw_only {
        let mut out = vec![[0.0f32; 3]; n];
        let yb_yn = black_yn[1];
        let yw_yn = white_yn[1];
        for (i, px) in canvas.pixels().enumerate() {
            let xyz_d65 = srgb_u8_to_xyz(px.0);
            let y_src = xyz_d65[1].clamp(0.0, 1.0);
            let l_src = if y_src > 0.008856 {
                116.0 * y_src.cbrt() - 16.0
            } else {
                903.3 * y_src
            };
            let t_l = ((l_src - 3.0) / 97.0).clamp(0.0, 1.0);
            let t_sc = (1.0 / (1.0 + (-k_sc * (t_l - 0.5)).exp()) - r0) / r_span;
            let l_dst = l_b_rel + t_sc * (100.0 - l_b_rel);
            let y_dst_rel = if l_dst > 8.0 {
                let fy = (l_dst + 16.0) / 116.0;
                fy * fy * fy
            } else {
                l_dst / 903.3
            };
            let y_yn = yw * y_dst_rel.max(1e-6).powf(INV_YN);
            let a = ((y_yn - yb_yn) / (yw_yn - yb_yn).max(1e-9)).clamp(0.0, 1.0);
            out[i] = [
                (black_yn[0] + a * (white_yn[0] - black_yn[0])) as f32,
                (black_yn[1] + a * (white_yn[1] - black_yn[1])) as f32,
                (black_yn[2] + a * (white_yn[2] - black_yn[2])) as f32,
            ];
        }
        return out;
    }

    let mut yn_unclipped = vec![[0.0f32; 3]; n];
    let mut g0 = vec![[0.0f32; 3]; n];

    let ok_to_yn = |l_val: f64, a_val: f64, b_val: f64| -> [f64; 3] {
        let xyz_cand = oklab_to_d65_xyz([l_val, a_val, b_val], &m2_inv, &m1_xyz_inv);
        [
            yw * (xyz_cand[0] / D65_XYZ[0]).max(1e-6).powf(INV_YN),
            yw * (xyz_cand[1] / D65_XYZ[1]).max(1e-6).powf(INV_YN),
            yw * (xyz_cand[2] / D65_XYZ[2]).max(1e-6).powf(INV_YN),
        ]
    };

    for (i, px) in canvas.pixels().enumerate() {
        let xyz_d65 = srgb_u8_to_xyz(px.0);
        let ok = xyz_to_oklab(xyz_d65, &m1_xyz);
        let y_src = xyz_d65[1].clamp(0.0, 1.0);
        let l_src = if y_src > 0.008856 {
            116.0 * y_src.cbrt() - 16.0
        } else {
            903.3 * y_src
        };

        let t_l = ((l_src - 3.0) / 97.0).clamp(0.0, 1.0);
        let t_sc = (1.0 / (1.0 + (-k_sc * (t_l - 0.5)).exp()) - r0) / r_span;
        let l_dst = l_b_rel + t_sc * (100.0 - l_b_rel);
        let y_dst_rel = if l_dst > 8.0 {
            let fy = (l_dst + 16.0) / 116.0;
            fy * fy * fy
        } else {
            l_dst / 903.3
        };

        let l_base = if t_l <= 1e-4 {
            ok_black[0]
        } else {
            let g_src = y_src.max(1e-9).cbrt();
            let g_dst = y_dst_rel.max(1e-9).cbrt();
            (ok[0] * (g_dst / g_src.max(1e-4))).clamp(ok_black[0], 1.0)
        };

        // Gamut-cusp pull only for vivid saturated colors (chroma > 0.10)
        let src_chroma = (ok[1] * ok[1] + ok[2] * ok[2]).sqrt();
        let vivid = ((src_chroma - 0.10) / 0.12).clamp(0.0, 1.0);
        let l_mapped = l_base * (1.0 - 0.30 * vivid) + l_base.min(0.57) * (0.30 * vivid);

        // True convex shadow taper to physical Black ink so deep shadows land cleanly on solid Black
        let t_blk = ((0.18 - t_sc) / 0.18).clamp(0.0, 1.0).powf(1.5);
        let a_tgt = (1.0 - t_blk) * ok[1] + t_blk * ok_black[1];
        let b_tgt = (1.0 - t_blk) * ok[2] + t_blk * ok_black[2];

        let full_yn = ok_to_yn(l_mapped, a_tgt, b_tgt);
        yn_unclipped[i] = [full_yn[0] as f32, full_yn[1] as f32, full_yn[2] as f32];

        if hull.contains(full_yn) {
            g0[i] = yn_unclipped[i];
        } else {
            // Fast constant-OKLab-hue binary search for out-of-gamut pixels only
            let mut lo = 0.0f64;
            let mut hi = 1.0f64;
            for _ in 0..9 {
                let mid = 0.5 * (lo + hi);
                if hull.contains(ok_to_yn(l_mapped, a_tgt * mid, b_tgt * mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let s = lo * 0.998;
            let mapped = ok_to_yn(l_mapped, a_tgt * s, b_tgt * s);
            g0[i] = project_point_yn(mapped, &hull, black_yn, white_yn);
        }
    }

    if w < 32 || h < 32 {
        return g0;
    }

    // Zolliker-Simon Spatial Gamut Mapping (SGMA) in Yule-Nielsen space (in-place on yn_unclipped)
    let mut delta_ch = vec![0.0f32; n];
    for ch in 0..3 {
        for i in 0..n {
            delta_ch[i] = yn_unclipped[i][ch] - g0[i][ch];
        }
        let delta_lf = gaussian_blur_2d(&delta_ch, w, h, SGMA_SIGMA_PX);
        for i in 0..n {
            yn_unclipped[i][ch] = g0[i][ch] + SGMA_HF_GAIN * (delta_ch[i] - delta_lf[i]);
        }
    }
    drop(delta_ch);
    drop(g0);

    for p in &mut yn_unclipped {
        *p = project_point_yn([p[0] as f64, p[1] as f64, p[2] as f64], &hull, black_yn, white_yn);
    }
    yn_unclipped
}

// ── Per-pixel unary ink penalties (MBV + full-scale achromatic + off-hue) ──

fn compute_unary_penalties(
    canvas: &RgbImage,
    target_ycc: &[[f32; 3]],
    pal_xyz: &[[f64; 3]; 6],
    pal_ycc: &[[f32; 3]; 6],
) -> Vec<[f32; 6]> {
    let n = target_ycc.len();
    let mut pen = vec![[0.0f32; 6]; n];

    let m1_xyz = mat3_mul(&M1_OK, &mat3_inv(&M_SRGB_TO_XYZ));
    let white_xyz = pal_xyz[1];

    let mut pal_ok = [[0.0f64; 3]; 6];
    let mut pal_c = [0.0f64; 6];
    let mut is_chrom = [false; 6];
    let mut pal_ha = [0.0f32; 6];
    let mut pal_hb = [0.0f32; 6];
    for k in 0..6 {
        let rel_d65 = [
            (pal_xyz[k][0] / white_xyz[0]) * D65_XYZ[0],
            (pal_xyz[k][1] / white_xyz[1]) * D65_XYZ[1],
            (pal_xyz[k][2] / white_xyz[2]) * D65_XYZ[2],
        ];
        pal_ok[k] = xyz_to_oklab(rel_d65, &m1_xyz);
        pal_c[k] = (pal_ok[k][1].powi(2) + pal_ok[k][2].powi(2)).sqrt();
        is_chrom[k] = pal_c[k] > 0.06;
        if is_chrom[k] {
            pal_ha[k] = (pal_ok[k][1] / pal_c[k]) as f32;
            pal_hb[k] = (pal_ok[k][2] / pal_c[k]) as f32;
        }
    }

    for (i, px) in canvas.pixels().enumerate() {
        let ty = target_ycc[i][0];
        let src_ok = xyz_to_oklab(srgb_u8_to_xyz(px.0), &m1_xyz);
        let sa = src_ok[1] as f32;
        let sb = src_ok[2] as f32;
        let sc = (sa * sa + sb * sb).sqrt();

        // Neutral guardrail across entire tone scale (protects shadows, grays, teeth, white clothes)
        let achrom_c = ((0.024 - sc) / 0.015).clamp(0.0, 1.0);
        let achrom = achrom_c * achrom_c;

        let chrom_conf = ((sc - 0.018) / 0.032).clamp(0.0, 1.0);
        let inv_sc = 1.0 / sc.max(1e-6);
        let ha = sa * inv_sc;
        let hb = sb * inv_sc;

        let row = &mut pen[i];
        for k in 0..6 {
            let dl = pal_ycc[k][0] - ty;
            let mut cost = W_LUM_VAR * dl * dl;
            if is_chrom[k] {
                cost += W_ACHROM * achrom;
                let cos_d = ha * pal_ha[k] + hb * pal_hb[k];
                let off = ((0.22 - cos_d).clamp(0.0, 1.22)) / 1.22;
                cost += W_OFFHUE * chrom_conf * off * off;
            }
            row[k] = cost;
        }
    }

    pen
}

// ── MBV NPac Blue Noise (PARAWACS) initializer in Yule-Nielsen space ────────

fn mbv_parawacs_init(
    target_yn: &[[f32; 3]],
    w: usize,
    h: usize,
    pal_yn: &[[f64; 3]; 6],
) -> Vec<u8> {
    let tets = build_tetrahedra(pal_yn);
    let bn = blue_noise_64();

    let mut pal_l = [0.0f64; 6];
    let mut lum_order: [usize; 6] = [0, 1, 2, 3, 4, 5];
    for i in 0..6 {
        pal_l[i] = 116.0 * pal_yn[i][1];
    }
    lum_order.sort_by(|&a, &b| pal_yn[a][1].total_cmp(&pal_yn[b][1]));

    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let by = (y & 63) * 64;
        let row = y * w;
        for x in 0..w {
            let p = target_yn[row + x];
            let (px, py, pz) = (p[0] as f64, p[1] as f64, p[2] as f64);

            let mut best_var = 1e30f64;
            let mut found = false;
            let mut best_idx = [0usize; 4];
            let mut best_w = [0.0f64; 4];

            for tet in &tets {
                let dx = px - tet.origin[0];
                let dy = py - tet.origin[1];
                let dz = pz - tet.origin[2];
                let m = &tet.inv_m;
                let mut w1 = m[0][0] * dx + m[0][1] * dy + m[0][2] * dz;
                let mut w2 = m[1][0] * dx + m[1][1] * dy + m[1][2] * dz;
                let mut w3 = m[2][0] * dx + m[2][1] * dy + m[2][2] * dz;
                let mut w0 = 1.0 - w1 - w2 - w3;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && w3 >= -1e-4 {
                    w0 = w0.max(0.0);
                    w1 = w1.max(0.0);
                    w2 = w2.max(0.0);
                    w3 = w3.max(0.0);
                    let s = w0 + w1 + w2 + w3;
                    w0 /= s;
                    w1 /= s;
                    w2 /= s;
                    w3 /= s;
                    let [i0, i1, i2, i3] = tet.idx;
                    let mean_l =
                        w0 * pal_l[i0] + w1 * pal_l[i1] + w2 * pal_l[i2] + w3 * pal_l[i3];
                    let var_l = w0 * (pal_l[i0] - mean_l).powi(2)
                        + w1 * (pal_l[i1] - mean_l).powi(2)
                        + w2 * (pal_l[i2] - mean_l).powi(2)
                        + w3 * (pal_l[i3] - mean_l).powi(2);
                    if var_l < best_var {
                        best_var = var_l;
                        found = true;
                        best_idx = [i0, i1, i2, i3];
                        best_w = [w0, w1, w2, w3];
                    }
                }
            }

            if !found {
                let mut best_i = 0usize;
                let mut best_d = 1e30f64;
                for i in 0..6 {
                    let d = (px - pal_yn[i][0]).powi(2)
                        + (py - pal_yn[i][1]).powi(2)
                        + (pz - pal_yn[i][2]).powi(2);
                    if d < best_d {
                        best_d = d;
                        best_i = i;
                    }
                }
                out[row + x] = best_i as u8;
                continue;
            }

            let mut weights = [0.0f64; 6];
            weights[best_idx[0]] = best_w[0];
            weights[best_idx[1]] = best_w[1];
            weights[best_idx[2]] = best_w[2];
            weights[best_idx[3]] = best_w[3];

            let thresh = bn[by + (x & 63)];
            let mut cum = 0.0;
            let mut picked = lum_order[5];
            for &ink in &lum_order {
                cum += weights[ink];
                if thresh < cum {
                    picked = ink;
                    break;
                }
            }
            out[row + x] = picked as u8;
        }
    }
    out
}

// ── 2D correlation & Constrained Color DBS loop ─────────────────────────────

fn correlate_2d(err: &[f32], w: usize, h: usize, kern: &Kernel2D) -> Vec<f32> {
    let r = kern.r as isize;
    let ks = kern.size;
    let q = &kern.data;
    let mut out = vec![0.0f32; w * h];

    for y in 0..h {
        let yi = y as isize;
        let dy0 = (-yi).max(-r);
        let dy1 = (h as isize - 1 - yi).min(r);
        let out_row = y * w;
        for x in 0..w {
            let xi = x as isize;
            let dx0 = (-xi).max(-r);
            let dx1 = (w as isize - 1 - xi).min(r);
            let mut s = 0.0f32;
            for dy in dy0..=dy1 {
                let q_row = ((dy + r) as usize) * ks;
                let e_row = ((yi + dy) as usize) * w;
                let mut dx = dx0;
                while dx <= dx1 {
                    s += q[q_row + (dx + r) as usize] * err[e_row + (xi + dx) as usize];
                    dx += 1;
                }
            }
            out[out_row + x] = s;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn constrained_dbs(
    target_ycc: Vec<[f32; 3]>,
    mut idx: Vec<u8>,
    w: usize,
    h: usize,
    pal_ycc: &[[f32; 3]; 6],
    ink_pen: &[[f32; 6]],
    allowed_inks: &[u8],
    ql: &Kernel2D,
    qc: &Kernel2D,
    max_passes: usize,
) -> Vec<u8> {
    let n = w * h;
    let mut e = vec![0.0f32; n];
    for i in 0..n {
        e[i] = pal_ycc[idx[i] as usize][0] - target_ycc[i][0];
    }
    let mut c0 = correlate_2d(&e, w, h, ql);
    for i in 0..n {
        e[i] = pal_ycc[idx[i] as usize][1] - target_ycc[i][1];
    }
    let mut c1 = correlate_2d(&e, w, h, qc);
    for i in 0..n {
        e[i] = pal_ycc[idx[i] as usize][2] - target_ycc[i][2];
    }
    let mut c2 = correlate_2d(&e, w, h, qc);
    drop(e);
    drop(target_ycc);

    let rl = ql.r;
    let rc = qc.r;
    let qsl = ql.size;
    let qsc = qc.size;
    let ql0 = ql.data[rl * qsl + rl];
    let qc0 = qc.data[rc * qsc + rc];

    const NDX: [isize; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
    const NDY: [isize; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
    let mut swl = [0.0f32; 8];
    let mut swc = [0.0f32; 8];
    for k in 0..8 {
        let ly = (rl as isize + NDY[k]) as usize;
        let lx = (rl as isize + NDX[k]) as usize;
        let cy = (rc as isize + NDY[k]) as usize;
        let cx = (rc as isize + NDX[k]) as usize;
        swl[k] = ql0 - ql.data[ly * qsl + lx];
        swc[k] = qc0 - qc.data[cy * qsc + cx];
    }

    let update_c0 = |c0: &mut [f32], cy: usize, cx: usize, a0: f32| {
        let y0 = cy.saturating_sub(rl);
        let y1 = (cy + rl).min(h - 1);
        let x0 = cx.saturating_sub(rl);
        let x1 = (cx + rl).min(w - 1);
        let len = x1 - x0 + 1;
        let qx0 = rl + x0 - cx;
        let qd = &ql.data;
        for yy in y0..=y1 {
            let q_start = (rl + yy - cy) * qsl + qx0;
            let c_start = yy * w + x0;
            let c_slice = &mut c0[c_start..c_start + len];
            let q_slice = &qd[q_start..q_start + len];
            for (cv, &qv) in c_slice.iter_mut().zip(q_slice.iter()) {
                *cv += a0 * qv;
            }
        }
    };

    let update_c12 = |c1: &mut [f32], c2: &mut [f32], cy: usize, cx: usize, a1: f32, a2: f32| {
        let y0 = cy.saturating_sub(rc);
        let y1 = (cy + rc).min(h - 1);
        let x0 = cx.saturating_sub(rc);
        let x1 = (cx + rc).min(w - 1);
        let len = x1 - x0 + 1;
        let qx0 = rc + x0 - cx;
        let qd = &qc.data;
        for yy in y0..=y1 {
            let q_start = (rc + yy - cy) * qsc + qx0;
            let c_start = yy * w + x0;
            let c1_slice = &mut c1[c_start..c_start + len];
            let c2_slice = &mut c2[c_start..c_start + len];
            let q_slice = &qd[q_start..q_start + len];
            for ((v1, v2), &qv) in c1_slice
                .iter_mut()
                .zip(c2_slice.iter_mut())
                .zip(q_slice.iter())
            {
                *v1 += a1 * qv;
                *v2 += a2 * qv;
            }
        }
    };

    for pass in 0..max_passes {
        let mut acc = 0usize;
        let y_rev = pass % 2 == 1;
        for yi in 0..h {
            let y = if y_rev { h - 1 - yi } else { yi };
            let x_rev = (y + pass) % 2 == 1;
            let row = y * w;
            for xi in 0..w {
                let x = if x_rev { w - 1 - xi } else { xi };
                let p_idx = row + x;
                let cur = idx[p_idx];
                let cur_u = cur as usize;
                let mut best_de = -1e-6f32;
                let mut best_mode = 0u8;
                let mut best_arg = 0usize;

                let cp0 = c0[p_idx];
                let cp1 = c1[p_idx];
                let cp2 = c2[p_idx];
                let p_cur0 = pal_ycc[cur_u][0];
                let p_cur1 = pal_ycc[cur_u][1];
                let p_cur2 = pal_ycc[cur_u][2];
                let pen_row = &ink_pen[p_idx];
                let pen_cur = pen_row[cur_u];

                for &cand in allowed_inks {
                    if cand == cur {
                        continue;
                    }
                    let cu = cand as usize;
                    let a0 = pal_ycc[cu][0] - p_cur0;
                    let a1 = pal_ycc[cu][1] - p_cur1;
                    let a2 = pal_ycc[cu][2] - p_cur2;
                    let de = a0 * a0 * ql0
                        + 2.0 * a0 * cp0
                        + a1 * a1 * qc0
                        + 2.0 * a1 * cp1
                        + a2 * a2 * qc0
                        + 2.0 * a2 * cp2
                        + (pen_row[cu] - pen_cur);
                    if de < best_de {
                        best_de = de;
                        best_mode = 1;
                        best_arg = cu;
                    }
                }

                for k in 0..8 {
                    let nx = x as isize + NDX[k];
                    let ny = y as isize + NDY[k];
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let n_idx = (ny as usize) * w + (nx as usize);
                        let nb = idx[n_idx];
                        if nb == cur {
                            continue;
                        }
                        let nbu = nb as usize;
                        let a0 = pal_ycc[nbu][0] - p_cur0;
                        let a1 = pal_ycc[nbu][1] - p_cur1;
                        let a2 = pal_ycc[nbu][2] - p_cur2;
                        let n_pen = &ink_pen[n_idx];
                        let de = 2.0 * a0 * a0 * swl[k]
                            + 2.0 * a0 * (cp0 - c0[n_idx])
                            + 2.0 * a1 * a1 * swc[k]
                            + 2.0 * a1 * (cp1 - c1[n_idx])
                            + 2.0 * a2 * a2 * swc[k]
                            + 2.0 * a2 * (cp2 - c2[n_idx])
                            + (pen_row[nbu] + n_pen[cur_u] - pen_cur - n_pen[nbu]);
                        if de < best_de {
                            best_de = de;
                            best_mode = 2;
                            best_arg = k;
                        }
                    }
                }

                if best_mode == 1 {
                    let cu = best_arg;
                    let a0 = pal_ycc[cu][0] - p_cur0;
                    let a1 = pal_ycc[cu][1] - p_cur1;
                    let a2 = pal_ycc[cu][2] - p_cur2;
                    idx[p_idx] = cu as u8;
                    acc += 1;
                    update_c0(&mut c0, y, x, a0);
                    update_c12(&mut c1, &mut c2, y, x, a1, a2);
                } else if best_mode == 2 {
                    let k = best_arg;
                    let nx = (x as isize + NDX[k]) as usize;
                    let ny = (y as isize + NDY[k]) as usize;
                    let n_idx = ny * w + nx;
                    let nb = idx[n_idx];
                    let nbu = nb as usize;
                    let a0 = pal_ycc[nbu][0] - p_cur0;
                    let a1 = pal_ycc[nbu][1] - p_cur1;
                    let a2 = pal_ycc[nbu][2] - p_cur2;
                    idx[p_idx] = nb;
                    idx[n_idx] = cur;
                    acc += 1;
                    update_c0(&mut c0, y, x, a0);
                    update_c0(&mut c0, ny, nx, -a0);
                    update_c12(&mut c1, &mut c2, y, x, a1, a2);
                    update_c12(&mut c1, &mut c2, ny, nx, -a1, -a2);
                }
            }
        }
        if acc == 0 || (pass >= 2 && acc * 2000 < n) {
            break;
        }
    }

    idx
}

pub fn dither_perceptual_linear(
    canvas: &RgbImage,
    w: usize,
    h: usize,
    algorithm: DitherAlgorithm,
    bw_only: bool,
    _ppi: f64,
    max_passes: usize,
) -> Vec<u8> {
    let pal_xyz = &HUESSEN_MEASURED_XYZ;
    let pal_yn = white_normalized_pal_yn(pal_xyz);
    let target_yn = canvas_to_target_yn(canvas, w, h, pal_xyz, &pal_yn, bw_only);

    let init_idx = if bw_only {
        let bn = blue_noise_64();
        let yb = pal_yn[0][1] as f32;
        let span = (pal_yn[1][1] as f32 - yb).max(1e-6);
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let by = (y & 63) * 64;
            for x in 0..w {
                let i = y * w + x;
                let t = ((target_yn[i][1] - yb) / span).clamp(0.0, 1.0);
                out[i] = if t as f64 > bn[by + (x & 63)] { 1 } else { 0 };
            }
        }
        out
    } else {
        mbv_parawacs_init(&target_yn, w, h, &pal_yn)
    };

    if algorithm == DitherAlgorithm::MbvBlueNoise {
        return init_idx;
    }

    let mut pal_ycc = [[0.0f32; 3]; 6];
    for k in 0..6 {
        pal_ycc[k] = yn_to_opp(pal_yn[k]);
    }
    let target_ycc: Vec<[f32; 3]> = target_yn
        .iter()
        .map(|p| yn_to_opp([p[0] as f64, p[1] as f64, p[2] as f64]))
        .collect();
    drop(target_yn);

    let ink_pen = if bw_only {
        vec![[0.0f32; 6]; w * h]
    } else {
        compute_unary_penalties(canvas, &target_ycc, pal_xyz, &pal_ycc)
    };

    let allowed: &[u8] = if bw_only {
        &[0, 1]
    } else {
        &[0, 1, 2, 3, 4, 5]
    };

    let (ql, qc) = hvs_kernels_150ppi();
    constrained_dbs(
        target_ycc,
        init_idx,
        w,
        h,
        &pal_ycc,
        &ink_pen,
        allowed,
        ql,
        qc,
        max_passes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_dbs_produces_warm_skin_without_magenta_shift() {
        // Sunlit warm skin patch (238, 198, 160)
        let img = RgbImage::from_pixel(64, 48, Rgb([238, 198, 160]));
        let idx = dither_perceptual_linear(
            &img,
            64,
            48,
            DitherAlgorithm::ColorDbs,
            false,
            150.0,
            4,
        );
        assert_eq!(idx.len(), 64 * 48);
        assert!(idx.iter().all(|&v| v < 6));
        let n = idx.len() as f64;
        let yellow_frac = idx.iter().filter(|&&v| v == 2).count() as f64 / n;
        let red_frac = idx.iter().filter(|&&v| v == 3).count() as f64 / n;
        let blue_frac = idx.iter().filter(|&&v| v == 4).count() as f64 / n;
        assert!(blue_frac <= 0.01, "expected <= 1% blue on warm skin, got {:.2}%", blue_frac * 100.0);
        // Yellow/Red balance should be >= 0.45 on golden-peach skin (previously was ~0.30 -> magenta!)
        assert!(
            yellow_frac / red_frac.max(1e-6) >= 0.45,
            "expected healthy yellow/red ratio >= 0.45, got yellow={:.1}% red={:.1}%",
            yellow_frac * 100.0,
            red_frac * 100.0
        );
    }

    #[test]
    fn deep_black_shadow_is_solid_black() {
        let img = RgbImage::from_pixel(32, 32, Rgb([10, 10, 10]));
        let idx = dither_perceptual_linear(
            &img,
            32,
            32,
            DitherAlgorithm::ColorDbs,
            false,
            150.0,
            4,
        );
        let black_frac = idx.iter().filter(|&&v| v == 0).count() as f64 / idx.len() as f64;
        assert!(black_frac >= 0.98, "expected >= 98% solid black in deep shadow, got {:.1}%", black_frac * 100.0);
    }

    #[test]
    fn bw_mode_uses_only_black_and_white() {
        let img = RgbImage::from_pixel(32, 32, Rgb([128, 128, 128]));
        let idx = dither_perceptual_linear(
            &img,
            32,
            32,
            DitherAlgorithm::ColorDbs,
            true,
            150.0,
            4,
        );
        assert!(idx.iter().all(|&v| v == 0 || v == 1));
    }

    #[test]
    fn landscape_rotate90_and_preview_rotate270_roundtrip() {
        let mut src = RgbImage::new(16, 12);
        src.put_pixel(0, 0, Rgb([255, 0, 0]));
        let rot = imageops::rotate90(&src);
        assert_eq!(rot.dimensions(), (12, 16));
        assert_eq!(*rot.get_pixel(11, 0), Rgb([255, 0, 0]));
        let back = imageops::rotate270(&rot);
        assert_eq!(back.dimensions(), (16, 12));
        assert_eq!(*back.get_pixel(0, 0), Rgb([255, 0, 0]));
    }
}
