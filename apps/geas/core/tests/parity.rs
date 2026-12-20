//! Parity with lerobot_3d's Python code. Fixtures come from tests/gen_fixtures.py (lerobot_3d's rgbd.py, the same
//! Open3D calls as its get_fused_point_cloud, and urchin forward kinematics).

use std::collections::HashMap;

use armature_core::fuse::{fuse, Frame};
use armature_core::rgbd::{depth_to_points, register_depth_to_color, sample_colors, transform_points, DepthImage, Intrinsics};
use armature_core::robot::RobotModel;
use nalgebra::{Matrix3, Matrix4};
use serde_json::Value;

fn fixture(name: &str) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn mat3(v: &Value) -> Matrix3<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(f64s).collect();
    Matrix3::from_fn(|r, c| rows[r][c])
}

fn mat4(v: &Value) -> Matrix4<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(f64s).collect();
    Matrix4::from_fn(|r, c| rows[r][c])
}

fn points(v: &Value) -> Vec<[f64; 3]> {
    v.as_array().unwrap().iter().map(|p| { let p = f64s(p); [p[0], p[1], p[2]] }).collect()
}

#[test]
fn rgbd_matches_lerobot_3d() {
    let f = fixture("rgbd.json");
    let depth: Vec<u16> = f64s(&f["depth"]).iter().map(|&x| x as u16).collect();
    let color: Vec<u8> = f64s(&f["color"]).iter().map(|&x| x as u8).collect();
    let (w, h) = (f["width"].as_u64().unwrap() as usize, f["height"].as_u64().unwrap() as usize);
    let (cw, ch) = (f["color_width"].as_u64().unwrap() as usize, f["color_height"].as_u64().unwrap() as usize);
    let scale = f["depth_scale"].as_f64().unwrap();
    let kd = Intrinsics::from_k(&mat3(&f["K_depth"]));
    let kc = Intrinsics::from_k(&mat3(&f["K_color"]));
    let t = mat4(&f["T_color_depth"]);
    let img = DepthImage { data: &depth, width: w, height: h };

    // depth_to_points with max_depth
    let got = depth_to_points(&img, &kd, scale, 1, Some(1.5));
    let want = points(&f["points_max1_5"]);
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        for k in 0..3 {
            assert!((g[k] - w[k]).abs() < 1e-9, "point {g:?} vs {w:?}");
        }
    }

    // colored_cloud: back-project (stride 2, max 2 m), move into the color frame, sample colors
    let mut pts = depth_to_points(&img, &kd, scale, 2, Some(2.0));
    transform_points(&t, &mut pts);
    let cols = sample_colors(&pts, &color, cw, ch, &kc);
    let want_p = points(&f["colored_points_stride2"]);
    let want_c: Vec<Vec<f64>> = f["colored_colors_stride2"].as_array().unwrap().iter().map(f64s).collect();
    assert_eq!(pts.len(), want_p.len());
    for i in 0..pts.len() {
        for k in 0..3 {
            assert!((pts[i][k] - want_p[i][k]).abs() < 1e-9);
            assert_eq!(cols[i][k] as f64, want_c[i][k], "color of point {i}");
        }
    }

    // register_depth_to_color: pixel for pixel
    let reg = register_depth_to_color(&img, &kd, scale, &t, &kc, cw, ch);
    let want_r: Vec<u16> = f64s(&f["registered"]).iter().map(|&x| x as u16).collect();
    let diff = reg.iter().zip(&want_r).filter(|(a, b)| a != b).count();
    assert_eq!(diff, 0, "{diff} of {} registered pixels differ", reg.len());
}

#[test]
fn fusion_matches_open3d() {
    let f = fixture("fusion.json");
    let cams = f["cameras"].as_array().unwrap();
    let owned: Vec<(Vec<u16>, Vec<u8>, Option<Vec<u8>>)> = cams
        .iter()
        .map(|c| {
            (
                f64s(&c["depth"]).iter().map(|&x| x as u16).collect(),
                f64s(&c["rgb"]).iter().map(|&x| x as u8).collect(),
                c["mask"].as_array().map(|m| m.iter().map(|x| x.as_u64().unwrap() as u8).collect()),
            )
        })
        .collect();
    let frames: Vec<Frame> = cams
        .iter()
        .zip(&owned)
        .map(|(c, (d, rgb, m))| Frame {
            name: "cam",
            depth: d,
            rgb,
            width: c["w"].as_u64().unwrap() as usize,
            height: c["h"].as_u64().unwrap() as usize,
            depth_scale: c["depth_scale"].as_f64().unwrap(),
            max_depth: c["max_depth"].as_f64().unwrap(),
            k: Intrinsics { fx: c["fx"].as_f64().unwrap(), fy: c["fy"].as_f64().unwrap(), cx: c["cx"].as_f64().unwrap(), cy: c["cy"].as_f64().unwrap() },
            x_wc: mat4(&c["X_WC"]),
            mask: m.as_deref(),
        })
        .collect();
    let (cloud, _) = fuse(&frames, 1);
    let want_p = points(&f["points"]);
    let want_c: Vec<Vec<f64>> = f["colors"].as_array().unwrap().iter().map(f64s).collect();
    assert_eq!(cloud.len(), want_p.len());
    for i in 0..cloud.len() {
        for k in 0..3 {
            assert!((cloud.points[i][k] as f64 - want_p[i][k]).abs() < 2e-5, "point {i}: {:?} vs {:?}", cloud.points[i], want_p[i]);
            assert_eq!(cloud.colors[i][k] as f64, want_c[i][k], "color {i}");
        }
    }
}

fn check_fk(name: &str) {
    let f = fixture(name);
    let model = RobotModel::load(&armature_core::assets_dir().join(f["urdf"].as_str().unwrap())).unwrap();
    for case in f["cases"].as_array().unwrap() {
        let q: HashMap<String, f64> = case["q"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap())).collect();
        let poses = model.fk(&q);
        for (link, want) in case["poses"].as_object().unwrap() {
            let got = poses[model.link_index(link).unwrap()];
            let want = mat4(want);
            assert!((got - want).abs().max() < 1e-9, "{name} link {link}:\n{got}\nvs\n{want}");
        }
    }
}

#[test]
fn so101_fk_matches_urchin() {
    check_fk("fk_so101.json");
}

#[test]
fn yam_fk_matches_urchin() {
    check_fk("fk_yam.json");
}
