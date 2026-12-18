//! Huessen EPF1301 (E Ink Spectra 6 EL133UF3) panel geometry and binary wire format.
//!
//! Physical panel memory is 1200×1600 (two 600×1600 half-panels stitched left/right),
//! 4-bit nibble-packed (960,000 bytes total). Mounted landscape so visible dimensions
//! are 1600×1200 in landscape mode and 1200×1600 in portrait mode.

use image::{Rgb, RgbImage};

use crate::config::Orientation;

pub const PANEL_W: usize = 1200;
pub const PANEL_H: usize = 1600;
pub const PANEL_W_HALF: usize = 600;
pub const TOTAL_PANEL_BYTES: usize = 960_000;

/// Maps palette index 0..6 -> UC8179C wire nibble.
/// Order: 0=Black, 1=White, 2=Yellow, 3=Red, 4=Blue, 5=Green.
/// Nibbles 4 and 7 are undefined on hardware and skipped.
pub const PALETTE_NIBBLE: [u8; 6] = [0x0, 0x1, 0x2, 0x3, 0x5, 0x6];

/// Exact 38-reading X-Rite ColorMunki Photo D65 XYZ (0..1 scale) for 13.3" Huessen Spectra 6.
pub const HUESSEN_MEASURED_XYZ: [[f64; 3]; 6] = [
    [0.01463, 0.01244, 0.02815], // 0 Black
    [0.33940, 0.36593, 0.40745], // 1 White
    [0.29533, 0.34871, 0.04840], // 2 Yellow
    [0.06866, 0.04104, 0.01268], // 3 Red
    [0.06211, 0.06075, 0.20552], // 4 Blue
    [0.04543, 0.06904, 0.04992], // 5 Green
];

/// Preview RGB colors for browser display (matches Hokku's preview palette).
pub const PALETTE_PREVIEW_RGB: [[u8; 3]; 6] = [
    [0, 0, 0],       // 0 Black
    [255, 255, 255], // 1 White
    [255, 230, 50],  // 2 Yellow
    [200, 20, 20],   // 3 Red
    [30, 80, 200],   // 4 Blue
    [20, 120, 40],   // 5 Green
];

/// Pack a row-major `PANEL_H × PANEL_W` palette-index array (values 0..=5)
/// into the exact 960,000-byte wire format expected by Hokku firmware.
///
/// Layout: all rows of left half-panel (cols 0..600, 2 pixels/byte MSB-first),
/// followed by all rows of right half-panel (cols 600..1200, 2 pixels/byte MSB-first).
pub fn indices_to_panel_bytes(indices: &[u8]) -> Result<Vec<u8>, String> {
    if indices.len() != PANEL_W * PANEL_H {
        return Err(format!(
            "expected {} palette indices, got {}",
            PANEL_W * PANEL_H,
            indices.len()
        ));
    }
    let half_row_bytes = PANEL_W_HALF / 2;
    let half_total = PANEL_H * half_row_bytes;
    let mut out = vec![0u8; TOTAL_PANEL_BYTES];
    let (p1, p2) = out.split_at_mut(half_total);

    for y in 0..PANEL_H {
        let row = &indices[y * PANEL_W..(y + 1) * PANEL_W];
        let dst1 = &mut p1[y * half_row_bytes..(y + 1) * half_row_bytes];
        let dst2 = &mut p2[y * half_row_bytes..(y + 1) * half_row_bytes];

        for x in 0..half_row_bytes {
            let n0 = PALETTE_NIBBLE[row[2 * x].min(5) as usize];
            let n1 = PALETTE_NIBBLE[row[2 * x + 1].min(5) as usize];
            dst1[x] = (n0 << 4) | n1;

            let m0 = PALETTE_NIBBLE[row[PANEL_W_HALF + 2 * x].min(5) as usize];
            let m1 = PALETTE_NIBBLE[row[PANEL_W_HALF + 2 * x + 1].min(5) as usize];
            dst2[x] = (m0 << 4) | m1;
        }
    }
    Ok(out)
}

/// Decode a 960,000-byte Huessen panel binary back into `PANEL_H × PANEL_W` palette indices.
pub fn panel_bytes_to_indices(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() != TOTAL_PANEL_BYTES {
        return Err(format!(
            "expected {} panel bytes, got {}",
            TOTAL_PANEL_BYTES,
            raw.len()
        ));
    }
    let mut lut = [255u8; 16];
    for (idx, &nib) in PALETTE_NIBBLE.iter().enumerate() {
        lut[nib as usize] = idx as u8;
    }

    let half_row_bytes = PANEL_W_HALF / 2;
    let half_total = PANEL_H * half_row_bytes;
    let (p1, p2) = raw.split_at(half_total);
    let mut indices = vec![0u8; PANEL_W * PANEL_H];

    for y in 0..PANEL_H {
        let dst = &mut indices[y * PANEL_W..(y + 1) * PANEL_W];
        let src1 = &p1[y * half_row_bytes..(y + 1) * half_row_bytes];
        let src2 = &p2[y * half_row_bytes..(y + 1) * half_row_bytes];

        for x in 0..half_row_bytes {
            let b1 = src1[x];
            let i0 = lut[(b1 >> 4) as usize];
            let i1 = lut[(b1 & 0x0F) as usize];
            if i0 == 255 || i1 == 255 {
                return Err("panel bytes contain unknown nibble".into());
            }
            dst[2 * x] = i0;
            dst[2 * x + 1] = i1;

            let b2 = src2[x];
            let j0 = lut[(b2 >> 4) as usize];
            let j1 = lut[(b2 & 0x0F) as usize];
            if j0 == 255 || j1 == 255 {
                return Err("panel bytes contain unknown nibble".into());
            }
            dst[PANEL_W_HALF + 2 * x] = j0;
            dst[PANEL_W_HALF + 2 * x + 1] = j1;
        }
    }
    Ok(indices)
}

/// Convert `PANEL_H × PANEL_W` palette indices to a browser-oriented preview RGB image.
/// For `Landscape`, rotates 90° CCW (matching PIL's `rotate(90, expand=True)`).
pub fn indices_to_preview_image(indices: &[u8], orientation: Orientation) -> RgbImage {
    let mut img = RgbImage::new(PANEL_W as u32, PANEL_H as u32);
    for y in 0..PANEL_H {
        for x in 0..PANEL_W {
            let rgb = PALETTE_PREVIEW_RGB[indices[y * PANEL_W + x].min(5) as usize];
            img.put_pixel(x as u32, y as u32, Rgb(rgb));
        }
    }
    match orientation {
        Orientation::Portrait => img,
        Orientation::Landscape => image::imageops::rotate270(&img),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_panel_bytes() {
        let mut idx = vec![0u8; PANEL_W * PANEL_H];
        for (i, v) in idx.iter_mut().enumerate() {
            *v = (i % 6) as u8;
        }
        let bytes = indices_to_panel_bytes(&idx).unwrap();
        assert_eq!(bytes.len(), TOTAL_PANEL_BYTES);
        let back = panel_bytes_to_indices(&bytes).unwrap();
        assert_eq!(idx, back);
    }
}
