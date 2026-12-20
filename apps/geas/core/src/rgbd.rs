//! Depth and color helpers: back-projection, transforms, color sampling and depth-to-color registration.
//!
//! Ported from lerobot_3d (`point_clouds/rgbd.py`, MIT, Sergio Orozco). Frames follow the optical convention
//! (x right, y down, z forward). Rounding to pixels uses round-half-to-even, like numpy's `np.round`, so the
//! results match the Python reference pixel for pixel.

use nalgebra::{Matrix3, Matrix4, Vector3};
use rayon::prelude::*;

/// Pinhole intrinsics (from a 3x3 K: fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2]).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Intrinsics {
    pub fn from_k(k: &Matrix3<f64>) -> Self {
        Self { fx: k[(0, 0)], fy: k[(1, 1)], cx: k[(0, 2)], cy: k[(1, 2)] }
    }

    /// Pixel (u, v) a camera-frame point lands on, rounded like numpy. None behind the camera.
    #[inline]
    pub fn project(&self, p: &Vector3<f64>) -> Option<(i64, i64)> {
        if p.z <= 1e-6 {
            return None;
        }
        let u = (p.x * self.fx / p.z + self.cx).round_ties_even() as i64;
        let v = (p.y * self.fy / p.z + self.cy).round_ties_even() as i64;
        Some((u, v))
    }
}

/// A uint16 depth image, row-major.
#[derive(Clone, Debug)]
pub struct DepthImage<'a> {
    pub data: &'a [u16],
    pub width: usize,
    pub height: usize,
}

/// Back-project depth into metres in the depth camera's optical frame.
///
/// Zero pixels and pixels beyond `max_depth` are dropped; `stride` subsamples rows and columns. Points come out
/// in row-major pixel order, like the Python version. z is computed in f32 (as numpy does for a uint16 image times a
/// float scale), x and y in f64.
pub fn depth_to_points(depth: &DepthImage, k: &Intrinsics, depth_scale: f64, stride: usize, max_depth: Option<f64>) -> Vec<Vector3<f64>> {
    let stride = stride.max(1);
    let scale = depth_scale as f32;
    let max = max_depth.map(|m| m as f32);
    let rows: Vec<usize> = (0..depth.height).step_by(stride).collect();
    rows.par_iter()
        .map(|&v| {
            let row = &depth.data[v * depth.width..(v + 1) * depth.width];
            let mut out = Vec::with_capacity(depth.width / stride + 1);
            for u in (0..depth.width).step_by(stride) {
                let z = row[u] as f32 * scale;
                if z <= 0.0 || max.is_some_and(|m| z > m) {
                    continue;
                }
                let z64 = z as f64;
                out.push(Vector3::new((u as f64 - k.cx) * z64 / k.fx, (v as f64 - k.cy) * z64 / k.fy, z64));
            }
            out
        })
        .flatten()
        .collect()
}

/// Apply a 4x4 rigid transform to every point, in place.
pub fn transform_points(t: &Matrix4<f64>, points: &mut [Vector3<f64>]) {
    let r = t.fixed_view::<3, 3>(0, 0).into_owned();
    let tr = Vector3::new(t[(0, 3)], t[(1, 3)], t[(2, 3)]);
    points.par_iter_mut().for_each(|p| *p = r * *p + tr);
}

/// Color for each point (already in the color camera's frame) from an RGB image. Points behind the camera or
/// outside the image get mid-gray (128).
pub fn sample_colors(points: &[Vector3<f64>], rgb: &[u8], width: usize, height: usize, k: &Intrinsics) -> Vec<[u8; 3]> {
    points
        .par_iter()
        .map(|p| match k.project(p) {
            Some((u, v)) if u >= 0 && v >= 0 && (u as usize) < width && (v as usize) < height => {
                let i = (v as usize * width + u as usize) * 3;
                [rgb[i], rgb[i + 1], rgb[i + 2]]
            }
            _ => [128, 128, 128],
        })
        .collect()
}

/// Resample `depth` onto the color image grid, keeping its units. Afterwards color pixel (v, u) and depth pixel
/// (v, u) see the same point. Pixels nothing lands on are 0; where several land on one pixel the nearest wins (the
/// first one in pixel order on an exact tie). Depth already on the color grid with the same K and an identity
/// transform is returned unchanged.
pub fn register_depth_to_color(
    depth: &DepthImage,
    k_depth: &Intrinsics,
    depth_scale: f64,
    t_color_depth: &Matrix4<f64>,
    k_color: &Intrinsics,
    color_width: usize,
    color_height: usize,
) -> Vec<u16> {
    let same_grid = depth.width == color_width && depth.height == color_height;
    if same_grid && approx_eq_k(k_depth, k_color) && approx_identity(t_color_depth) {
        return depth.data.to_vec();
    }
    let mut points = depth_to_points(depth, k_depth, depth_scale, 1, None);
    transform_points(t_color_depth, &mut points);
    // z-buffer: nearest z per pixel, strict < keeps the earliest point on a tie (numpy's stable argsort + unique).
    let mut best = vec![f64::INFINITY; color_width * color_height];
    for p in &points {
        if let Some((u, v)) = k_color.project(p) {
            if u >= 0 && v >= 0 && (u as usize) < color_width && (v as usize) < color_height {
                let i = v as usize * color_width + u as usize;
                if p.z < best[i] {
                    best[i] = p.z;
                }
            }
        }
    }
    best.par_iter()
        .map(|&z| if z.is_finite() { (z / depth_scale).round_ties_even().clamp(0.0, u16::MAX as f64) as u16 } else { 0 })
        .collect()
}

fn approx_eq_k(a: &Intrinsics, b: &Intrinsics) -> bool {
    // numpy.allclose defaults: |a - b| <= 1e-8 + 1e-5 * |b|
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-8 + 1e-5 * y.abs();
    close(a.fx, b.fx) && close(a.fy, b.fy) && close(a.cx, b.cx) && close(a.cy, b.cy)
}

fn approx_identity(t: &Matrix4<f64>) -> bool {
    let id = Matrix4::<f64>::identity();
    t.iter().zip(id.iter()).all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn back_projects_the_principal_point_straight_ahead() {
        let data = vec![0u16, 0, 0, 0, 1000, 0, 0, 0, 0];
        let img = DepthImage { data: &data, width: 3, height: 3 };
        let k = Intrinsics { fx: 500.0, fy: 500.0, cx: 1.0, cy: 1.0 };
        let p = depth_to_points(&img, &k, 0.001, 1, None);
        assert_eq!(p.len(), 1);
        assert!((p[0] - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-9);
    }

    #[test]
    fn registration_on_the_same_grid_is_a_no_op() {
        let data: Vec<u16> = (0..12).collect();
        let img = DepthImage { data: &data, width: 4, height: 3 };
        let k = Intrinsics { fx: 100.0, fy: 100.0, cx: 2.0, cy: 1.5 };
        assert_eq!(register_depth_to_color(&img, &k, 0.001, &Matrix4::identity(), &k, 4, 3), data);
    }
}
