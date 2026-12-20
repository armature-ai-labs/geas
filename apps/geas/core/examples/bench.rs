//! Timing at real camera sizes: cargo run --release --example bench
use std::collections::HashMap;
use std::time::Instant;

use armature_core::fuse::{fuse, voxel_downsample, Frame};
use armature_core::rgbd::{register_depth_to_color, DepthImage, Intrinsics};
use armature_core::robot::RobotModel;
use nalgebra::{Matrix4, Rotation3, Vector3};

fn time<T>(label: &str, n: usize, mut f: impl FnMut() -> T) {
    f();
    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(f());
    }
    println!("{label:<44} {:>8.2} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
}

fn main() {
    let (w, h) = (848, 480);
    let depth: Vec<u16> = (0..w * h).map(|i| if i % 13 == 0 { 0 } else { 400 + ((i * 7919) % 1800) as u16 }).collect();
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
    let k = Intrinsics { fx: 425.0, fy: 425.0, cx: 424.0, cy: 240.0 };
    let mut x = Matrix4::identity();
    x.fixed_view_mut::<3, 3>(0, 0).copy_from(Rotation3::from_axis_angle(&Vector3::x_axis(), 0.6).matrix());
    let frame = |x_wc| Frame { name: "cam", depth: &depth, rgb: &rgb, width: w, height: h, depth_scale: 0.001, max_depth: 3.0, k, x_wc, mask: None };
    let frames = [frame(Matrix4::identity()), frame(x)];
    time("fuse 2 cameras 848x480 (every pixel)", 20, || fuse(&frames, 1));
    let (cloud, _) = fuse(&frames, 1);
    println!("  {} points", cloud.len());
    time("voxel downsample 5 mm", 20, || voxel_downsample(&cloud, 0.005));

    let (w2, h2) = (640, 480);
    let d2: Vec<u16> = (0..w2 * h2).map(|i| 400 + ((i * 7919) % 1800) as u16).collect();
    let img = DepthImage { data: &d2, width: w2, height: h2 };
    let kd = Intrinsics { fx: 390.0, fy: 390.0, cx: 320.0, cy: 240.0 };
    let kc = Intrinsics { fx: 610.0, fy: 610.0, cx: 322.0, cy: 238.0 };
    let mut t = Matrix4::identity();
    t[(0, 3)] = 0.015;
    time("register depth to color 640x480", 20, || register_depth_to_color(&img, &kd, 0.001, &t, &kc, w2, h2));

    let m = RobotModel::load(&armature_core::assets_dir().join("so101/so101_new_calib.urdf")).unwrap();
    let s = m.sample_points(100, 1);
    let q: HashMap<String, f64> = m.movable_joints().iter().map(|j| (j.to_string(), 0.3)).collect();
    time("SO-101 FK + posed link points (100/mesh)", 1000, || s.posed(&m.fk(&q), None));
}
