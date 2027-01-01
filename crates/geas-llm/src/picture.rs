// SPDX-License-Identifier: Apache-2.0
//! Opening a picture and bringing it to the size a network wants, as the networks' own software does (Pillow).

use std::io::Cursor;

use image::{ImageReader, Limits};

/// Three bytes for each point, row by row.
pub struct Picture {
    pub wide: usize,
    pub high: usize,
    pub rgb: Vec<u8>,
}

#[derive(Clone, Copy)]
pub enum Smooth {
    Bilinear,
    Bicubic,
}

impl Picture {
    /// A JPEG or PNG file. A note in it that says it lies on its side is not followed.
    pub fn open(file: &[u8]) -> Result<Picture, String> {
        let mut r = ImageReader::new(Cursor::new(file)).with_guessed_format().map_err(|e| e.to_string())?;
        let mut l = Limits::default();
        (l.max_image_width, l.max_image_height) = (Some(8192), Some(8192));
        r.limits(l);
        let p = r.decode().map_err(|e| format!("this picture could not be opened: {e}"))?.into_rgb8();
        if p.width() < 8 || p.height() < 8 {
            return Err("this picture is too small".into());
        }
        Ok(Picture { wide: p.width() as usize, high: p.height() as usize, rgb: p.into_raw() })
    }

    pub fn resized(&self, wide: usize, high: usize, how: Smooth) -> Picture {
        let across = if wide == self.wide { self.rgb.clone() } else { pass(&self.rgb, self.wide, self.high, wide, how, false) };
        let rgb = if high == self.high { across } else { pass(&across, wide, self.high, high, how, true) };
        Picture { wide, high, rgb }
    }

    /// How sharp it is: how much neighbouring points differ. Only to compare pictures of much the same thing.
    pub fn sharp(&self) -> f32 {
        let wide = self.wide.min(320);
        let p = self.resized(wide, (self.high * wide / self.wide).max(3), Smooth::Bilinear);
        let grey: Vec<f32> = p.rgb.as_chunks::<3>().0.iter().map(|c| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32).collect();
        let edges: Vec<f32> = (1..p.high - 1)
            .flat_map(|y| (1..p.wide - 1).map(move |x| y * p.wide + x))
            .map(|k| grey[k - 1] + grey[k + 1] + grey[k - p.wide] + grey[k + p.wide] - 4.0 * grey[k])
            .collect();
        let n = edges.len() as f32;
        let mean = edges.iter().sum::<f32>() / n;
        edges.iter().map(|e| (e - mean) * (e - mean)).sum::<f32>() / n
    }

    /// Brightness from -1 to 1 of the square with this corner, colour by colour, `times` over.
    pub fn square(&self, x: usize, y: usize, side: usize, times: usize, out: &mut Vec<f32>) {
        for c in 0..3 {
            for _ in 0..times {
                for row in y..y + side {
                    out.extend((x..x + side).map(|x| self.rgb[(row * self.wide + x) * 3 + c] as f32 / 127.5 - 1.0));
                }
            }
        }
    }
}

/// One direction. Making a picture smaller, every point counts, not only the nearest ones.
fn pass(from: &[u8], wide: usize, high: usize, to: usize, how: Smooth, down: bool) -> Vec<u8> {
    let (reach, curve): (f64, fn(f64) -> f64) = match how {
        Smooth::Bilinear => (1.0, |x| (1.0 - x.abs()).max(0.0)),
        Smooth::Bicubic => (2.0, |x| {
            let (x, a) = (x.abs(), -0.5);
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        }),
    };
    let n = if down { high } else { wide };
    let scale = n as f64 / to as f64;
    let wider = scale.max(1.0);
    let plan: Vec<(usize, Vec<f32>)> = (0..to)
        .map(|k| {
            let middle = (k as f64 + 0.5) * scale;
            let first = (middle - reach * wider + 0.5).max(0.0) as usize;
            let last = ((middle + reach * wider + 0.5) as usize).min(n);
            let w: Vec<f64> = (first..last).map(|i| curve((i as f64 - middle + 0.5) / wider)).collect();
            let sum: f64 = w.iter().sum();
            (first, w.iter().map(|w| (w / sum) as f32).collect())
        })
        .collect();
    let (w, h) = if down { (wide, to) } else { (to, high) };
    let mut out = vec![0; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (first, weights) = &plan[if down { y } else { x }];
            let (start, step) = if down { ((first * wide + x) * 3, wide * 3) } else { ((y * wide + first) * 3, 3) };
            for c in 0..3 {
                let s: f32 = weights.iter().enumerate().map(|(k, w)| w * from[start + k * step + c] as f32).sum();
                out[(y * w + x) * 3 + c] = (s + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_colour_stays_and_sizes_are_right() {
        let p = Picture { wide: 50, high: 30, rgb: [10, 200, 255].repeat(1500) };
        for how in [Smooth::Bilinear, Smooth::Bicubic] {
            for (w, h) in [(224, 224), (16, 8), (50, 11)] {
                let q = p.resized(w, h, how);
                assert_eq!(q.rgb, [10, 200, 255].repeat(w * h));
            }
        }
    }

    #[test]
    fn a_blurred_picture_is_less_sharp() {
        let p = Picture { wide: 64, high: 64, rgb: (0..64 * 64).flat_map(|k| [if (k / 8 + k / 512) % 2 == 0 { 0 } else { 255 }; 3]).collect() };
        let blurred = p.resized(16, 16, Smooth::Bilinear).resized(64, 64, Smooth::Bilinear);
        assert!(p.sharp() > 2.0 * blurred.sharp());
        assert_eq!(Picture { wide: 9, high: 9, rgb: vec![7; 243] }.sharp(), 0.0);
    }

    #[test]
    fn nonsense_is_refused() {
        assert!(Picture::open(b"not a picture").is_err());
        assert!(Picture::open(&[]).is_err());
        assert!(Picture::open(&[0xff, 0xd8, 0xff, 0xe0, 0, 0]).is_err());
    }
}
