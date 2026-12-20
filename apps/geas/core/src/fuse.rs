//! Fuse aligned RGB-D frames from several cameras into one world-frame colored point cloud.
//!
//! Ported from lerobot_3d `get_fused_point_cloud` (which used Open3D's `create_from_rgbd_image`): depth is already
//! aligned to color, so pixel (v, u) of the depth and of the color image see the same point and K is the color K.

use nalgebra::{Matrix4, Vector3};
use rayon::prelude::*;

use crate::rgbd::Intrinsics;

/// One camera's frame, depth aligned to color. `rgb` is RGB (camera adapters convert BGR streams).
#[derive(Clone, Debug)]
pub struct Frame<'a> {
    pub name: &'a str,
    pub depth: &'a [u16],
    pub rgb: &'a [u8],
    pub width: usize,
    pub height: usize,
    /// metres per depth unit
    pub depth_scale: f64,
    /// points farther than this (metres) are dropped, like Open3D's depth_trunc
    pub max_depth: f64,
    pub k: Intrinsics,
    /// camera to world
    pub x_wc: Matrix4<f64>,
    /// nonzero = keep (an object or robot mask on the color image); None keeps everything
    pub mask: Option<&'a [u8]>,
}

/// A colored point cloud: positions in metres (f32, ready to stream) and RGB colors.
#[derive(Clone, Debug, Default)]
pub struct Cloud {
    pub points: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
}

impl Cloud {
    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
    pub fn extend(&mut self, other: Cloud) {
        self.points.extend(other.points);
        self.colors.extend(other.colors);
    }
}

/// Rows `v0..v1` (every `stride`th) of one camera to a world-frame chunk. Depth to metres like Open3D:
/// raw / (1 / depth_scale) in f32, with the cut-off compared in f64 (a point at exactly max_depth, rounded up in f32,
/// is dropped). The rest is f32.
fn rows_cloud(f: &Frame, xf: &[f32], rows: std::ops::Range<usize>, stride: usize) -> Cloud {
    let r = f.x_wc.fixed_view::<3, 3>(0, 0).into_owned().cast::<f32>();
    let t = Vector3::new(f.x_wc[(0, 3)] as f32, f.x_wc[(1, 3)] as f32, f.x_wc[(2, 3)] as f32);
    let units_per_m = (1.0 / f.depth_scale) as f32;
    let cap = rows.len().div_ceil(stride) * xf.len();
    let mut c = Cloud { points: Vec::with_capacity(cap), colors: Vec::with_capacity(cap) };
    for v in rows.step_by(stride) {
        let yf = (v as f32 - f.k.cy as f32) / f.k.fy as f32;
        let row = v * f.width;
        for (n, &x) in xf.iter().enumerate() {
            let i = row + n * stride;
            let z = f.depth[i] as f32 / units_per_m;
            if z <= 0.0 || z as f64 > f.max_depth || f.mask.is_some_and(|m| m[i] == 0) {
                continue;
            }
            let p = r * Vector3::new(x * z, yf * z, z) + t;
            c.points.push([p.x, p.y, p.z]);
            c.colors.push([f.rgb[i * 3], f.rgb[i * 3 + 1], f.rgb[i * 3 + 2]]);
        }
    }
    c
}

/// One camera's frame as a world-frame cloud. `stride` subsamples pixels (1 = every pixel).
pub fn frame_cloud(f: &Frame, stride: usize) -> Cloud {
    fuse(std::slice::from_ref(f), stride).0
}

/// All cameras fused into one world-frame cloud, plus where each camera's points are in it. Blocks of rows from
/// every camera run in parallel, and the result is copied once into the output.
pub fn fuse(frames: &[Frame], stride: usize) -> (Cloud, Vec<std::ops::Range<usize>>) {
    const BLOCK: usize = 16;
    let stride = stride.max(1);
    let xfs: Vec<Vec<f32>> = frames
        .iter()
        .map(|f| (0..f.width).step_by(stride).map(|u| (u as f32 - f.k.cx as f32) / f.k.fx as f32).collect())
        .collect();
    let block = BLOCK * stride;
    let jobs: Vec<(usize, usize)> =
        frames.iter().enumerate().flat_map(|(ci, f)| (0..f.height).step_by(block).map(move |v| (ci, v))).collect();
    let chunks: Vec<Cloud> = jobs
        .par_iter()
        .map(|&(ci, v)| rows_cloud(&frames[ci], &xfs[ci], v..(v + block).min(frames[ci].height), stride))
        .collect();
    let total = chunks.iter().map(Cloud::len).sum();
    let mut out = Cloud { points: Vec::with_capacity(total), colors: Vec::with_capacity(total) };
    let mut ranges = vec![0..0; frames.len()];
    let mut seen = vec![false; frames.len()];
    for (&(ci, _), c) in jobs.iter().zip(chunks) {
        if !seen[ci] {
            seen[ci] = true;
            ranges[ci] = out.len()..out.len();
        }
        out.points.extend_from_slice(&c.points);
        out.colors.extend_from_slice(&c.colors);
        ranges[ci].end = out.len();
    }
    (out, ranges)
}

/// Average the points and colors in each `voxel`-sized cube, like Open3D's `voxel_down_sample` (whose grid starts
/// at the cloud's min corner; this one at the origin). Output is ordered by voxel, so it is the same for the same input.
pub fn voxel_downsample(cloud: &Cloud, voxel: f32) -> Cloud {
    if voxel <= 0.0 || cloud.is_empty() {
        return cloud.clone();
    }
    // Pack each point's voxel index into one u64 (21 bits per axis, about +-1 million voxels), sort, then average runs.
    const B: i64 = 1 << 20;
    let pack = |p: &[f32; 3]| -> u64 {
        let c = |x: f32| (((x / voxel).floor() as i64).clamp(-B, B - 1) + B) as u64;
        (c(p[0]) << 42) | (c(p[1]) << 21) | c(p[2])
    };
    let mut keyed: Vec<(u64, u32)> = cloud.points.par_iter().enumerate().map(|(i, p)| (pack(p), i as u32)).collect();
    keyed.par_sort_unstable();
    // Split into runs of equal keys, then average each run in parallel.
    let mut starts: Vec<usize> = Vec::with_capacity(keyed.len() / 4 + 1);
    for i in 0..keyed.len() {
        if i == 0 || keyed[i].0 != keyed[i - 1].0 {
            starts.push(i);
        }
    }
    starts.push(keyed.len());
    let (points, colors): (Vec<[f32; 3]>, Vec<[u8; 3]>) = starts
        .par_windows(2)
        .map(|w| {
            let run = &keyed[w[0]..w[1]];
            let (mut ps, mut cs) = ([0f64; 3], [0u32; 3]);
            for &(_, i) in run {
                let (p, c) = (cloud.points[i as usize], cloud.colors[i as usize]);
                for k in 0..3 {
                    ps[k] += p[k] as f64;
                    cs[k] += c[k] as u32;
                }
            }
            let n = run.len();
            ([(ps[0] / n as f64) as f32, (ps[1] / n as f64) as f32, (ps[2] / n as f64) as f32],
             [(cs[0] / n as u32) as u8, (cs[1] / n as u32) as u8, (cs[2] / n as u32) as u8])
        })
        .unzip();
    Cloud { points, colors }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame<'a>(depth: &'a [u16], rgb: &'a [u8], x_wc: Matrix4<f64>, mask: Option<&'a [u8]>) -> Frame<'a> {
        Frame {
            name: "cam",
            depth,
            rgb,
            width: 2,
            height: 2,
            depth_scale: 0.001,
            max_depth: 2.0,
            k: Intrinsics { fx: 100.0, fy: 100.0, cx: 0.5, cy: 0.5 },
            x_wc,
            mask,
        }
    }

    #[test]
    fn drops_invalid_truncated_and_masked_pixels() {
        let depth = [1000u16, 0, 3000, 500];
        let rgb = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mask = [1u8, 1, 1, 0];
        let (all, _) = fuse(&[frame(&depth, &rgb, Matrix4::identity(), Some(&mask))], 1);
        assert_eq!(all.len(), 1); // 0 is invalid, 3 m is past 2 m, the last pixel is masked out
        assert_eq!(all.colors[0], [1, 2, 3]);
    }

    #[test]
    fn places_points_with_the_camera_pose() {
        let depth = [1000u16; 4];
        let rgb = [0u8; 12];
        let mut x_wc = Matrix4::identity();
        x_wc[(2, 3)] = 1.0; // camera 1 m up its z
        let (all, per) = fuse(&[frame(&depth, &rgb, x_wc, None), frame(&depth, &rgb, Matrix4::identity(), None)], 1);
        assert_eq!(all.len(), 8);
        assert_eq!(per, vec![0..4, 4..8]);
        assert!((all.points[0][2] - 2.0).abs() < 1e-6 && (all.points[4][2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn voxel_downsample_averages_each_cell() {
        let c = Cloud { points: vec![[0.01, 0.01, 0.01], [0.03, 0.03, 0.03], [0.5, 0.5, 0.5]], colors: vec![[0, 0, 0], [100, 200, 50], [9, 9, 9]] };
        let d = voxel_downsample(&c, 0.05);
        assert_eq!(d.len(), 2);
        assert!((d.points[0][0] - 0.02).abs() < 1e-6);
        assert_eq!(d.colors[0], [50, 100, 25]);
    }
}
