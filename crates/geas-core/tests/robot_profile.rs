// SPDX-License-Identifier: Apache-2.0
//! The microDuck profile must say what the simulator does: same joints, limits, home pose, command
//! ranges, fall angle and control rate.

use geas_core::task::{TaskCfg, TaskKind, HEAD_JOINTS, HOME};

fn duck() -> geas_robot::Robot {
    geas_robot::built_in().into_iter().find(|r| r.id == "microduck").unwrap()
}

#[track_caller]
fn close(what: &str, a: f64, b: f64) {
    assert!((a - b).abs() < 1e-4, "{what}: profile {a}, simulator {b}");
}

#[test]
fn joints_and_home_match_the_task() {
    let d = duck();
    assert_eq!(
        d.joints.iter().map(|j| j.name.as_str()).collect::<Vec<_>>(),
        HOME.iter().map(|h| h.0).collect::<Vec<_>>()
    );
    for (j, h) in d.joints.iter().zip(HOME) {
        close(&j.name, j.home, h.1);
    }
}

#[test]
fn commands_and_safety_match_the_walking_task() {
    let (d, t) = (duck(), TaskCfg::for_kind(TaskKind::Velocity));
    let cmd = |id: &str| d.commands.iter().find(|c| c.id == id).unwrap_or_else(|| panic!("no command {id}"));
    for (id, r) in [("forward", t.lin_vel_x), ("sideways", t.lin_vel_y), ("turn", t.ang_vel_z)] {
        close(id, cmd(id).min, r.0);
        close(id, cmd(id).max, r.1);
    }
    for j in HEAD_JOINTS {
        assert_eq!(cmd(j).joint.as_deref(), Some(j));
    }
    close("max_tilt", d.safety.max_tilt.unwrap(), t.fell_over_angle);
    close("hz", d.control.hz, 1.0 / (t.timestep * t.decimation as f64));
}

/// Real ducks allow less travel here than the model (70 and 20 degrees against 90 and 25).
const TIGHTER_ON_REAL_DUCKS: [&str; 3] = ["left_ankle", "head_roll", "right_ankle"];

/// Joint limits against the MuJoCo model. The model is fetched by scripts/setup.sh and by CI.
#[test]
fn joint_limits_match_the_model() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/robot_walk.xml"
    );
    let Ok(xml) = std::fs::read_to_string(path) else {
        assert!(std::env::var_os("CI").is_none(), "CI must fetch the microDuck model");
        eprintln!("skipped: {path} is not here (run scripts/setup.sh)");
        return;
    };
    let attr = |tag: &str, name: &str| -> Option<String> {
        let rest = &tag[tag.find(&format!(" {name}=\""))? + name.len() + 3..];
        Some(rest[..rest.find('"')?].to_string())
    };
    let model: Vec<(String, f64, f64)> = xml
        .split("<joint")
        .skip(1)
        .filter_map(|t| {
            let t = &t[..t.find('>')?];
            let range = attr(t, "range")?;
            let mut r = range.split_whitespace().map(|x| x.parse::<f64>().unwrap());
            Some((attr(t, "name")?, r.next()?, r.next()?))
        })
        .collect();
    let d = duck();
    assert_eq!(model.len(), d.joints.len());
    for (name, lo, hi) in model {
        let j = d.joint(&name).unwrap_or_else(|| panic!("the profile has no joint {name}"));
        if TIGHTER_ON_REAL_DUCKS.contains(&name.as_str()) {
            assert!(j.min > lo && j.max < hi, "{name}: {}..{} is not inside {lo}..{hi}", j.min, j.max);
        } else {
            close(&name, j.min, lo);
            close(&name, j.max, hi);
        }
    }
}
