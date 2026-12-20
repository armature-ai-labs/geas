use std::collections::HashMap;

use armature_core::assets_dir;
use armature_core::robot::RobotModel;

#[test]
fn so101_loads_with_its_six_joints_and_meshes() {
    let m = RobotModel::load(&assets_dir().join("so101/so101_new_calib.urdf")).unwrap();
    assert_eq!(m.movable_joints(), ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]);
    assert!(m.visuals.len() >= 10);
}

#[test]
fn yam_station_loads_both_arms() {
    let m = RobotModel::load(&assets_dir().join("yam/yam_station_linear_4310_d405.urdf")).unwrap();
    let j = m.movable_joints();
    assert_eq!(j.len(), 16);
    assert!(j.contains(&"left_joint1") && j.contains(&"right_joint8"));
}

#[test]
fn samples_lie_on_their_meshes_and_follow_the_links() {
    let m = RobotModel::load(&assets_dir().join("so101/so101_new_calib.urdf")).unwrap();
    let s = m.sample_points(100, 1);
    assert_eq!(s.per_link.iter().map(|(_, p)| p.len()).sum::<usize>(), 100 * m.visuals.len());
    // Every sample is inside its link meshes' bounding box (in the link frame).
    for (link, pts) in &s.per_link {
        let verts: Vec<[f32; 3]> = m.visuals.iter().filter(|v| v.link == *link).flat_map(|v| v.vertices.iter().copied()).collect();
        for p in pts {
            for k in 0..3 {
                let lo = verts.iter().map(|v| v[k]).fold(f32::INFINITY, f32::min);
                let hi = verts.iter().map(|v| v[k]).fold(f32::NEG_INFINITY, f32::max);
                assert!(p[k] >= lo - 1e-5 && p[k] <= hi + 1e-5);
            }
        }
    }
    // Same seed, same samples.
    assert_eq!(s.per_link[0].1, m.sample_points(100, 1).per_link[0].1);
    // Moving the shoulder moves the gripper's points but not the base's.
    let rest = s.posed(&m.fk(&HashMap::new()), None).1;
    let moved = s.posed(&m.fk(&[("shoulder_pan".to_string(), 0.8)].into()), None).1;
    let base = m.link_index("base_link").or_else(|| m.link_index("base")).unwrap();
    let grip = m.link_index("gripper_link").or_else(|| m.link_index("gripper")).unwrap();
    let find = |v: &Vec<(usize, Vec<[f32; 3]>)>, l: usize| v.iter().find(|(x, _)| *x == l).unwrap().1[0];
    assert_eq!(find(&rest, base), find(&moved, base));
    assert_ne!(find(&rest, grip), find(&moved, grip));
}
