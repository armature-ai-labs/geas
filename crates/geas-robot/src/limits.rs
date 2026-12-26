// SPDX-License-Identifier: Apache-2.0
//! Enforcing a profile. Every path from an agent or a policy client to a robot goes through these
//! checks. A request with anything wrong in it is refused whole, never trimmed to fit: an agent that
//! asked for the wrong thing should find out, not get something else.

use std::collections::BTreeMap;

use crate::{Accepts, Robot};

/// Why a request was refused, one line per problem, written for the agent that sent it.
pub type Refused = Vec<String>;

impl Robot {
    /// Check values for `[[command]]` entries.
    pub fn check_commands(&self, values: &BTreeMap<String, f64>) -> Result<(), Refused> {
        let mut no = Vec::new();
        if values.is_empty() {
            no.push("no commands given".into());
        }
        for (id, &v) in values {
            match self.commands.iter().find(|c| &c.id == id) {
                None => no.push(unknown("command", id, self.commands.iter().map(|c| c.id.as_str()))),
                // `contains` is false for NaN.
                Some(c) if !(c.min..=c.max).contains(&v) => {
                    no.push(format!("{id} = {v} {} is outside {} to {}", c.unit, c.min, c.max))
                }
                Some(_) => {}
            }
        }
        verdict(no)
    }

    /// Check joint targets (rad). Refused for a robot whose joints a policy drives.
    pub fn check_joints(&self, targets: &BTreeMap<String, f64>) -> Result<(), Refused> {
        if self.control.accepts != Accepts::Joints {
            return Err(vec![format!("{} does not take joint targets: a policy drives its joints. Send commands instead", self.id)]);
        }
        let mut no = Vec::new();
        if targets.is_empty() {
            no.push("no joint targets given".into());
        }
        for (name, &v) in targets {
            match self.joint(name) {
                None => no.push(unknown("joint", name, self.joints.iter().map(|j| j.name.as_str()))),
                Some(j) if !(j.min..=j.max).contains(&v) => {
                    no.push(format!("{name} = {v} rad is outside {} to {}", j.min, j.max))
                }
                Some(_) => {}
            }
        }
        verdict(no)
    }

    /// The last check before the servos: move `goal` toward `target` (both in joint order) by no more
    /// than the speed limit allows in `dt` seconds, and never outside the joint limits.
    pub fn step_goal(&self, goal: &mut [f64], target: &[f64], dt: f64) {
        let step = self.safety.max_joint_speed.map_or(f64::INFINITY, |v| v * dt);
        for ((g, t), j) in goal.iter_mut().zip(target).zip(&self.joints) {
            if t.is_finite() {
                *g = (*g + (t - *g).clamp(-step, step)).clamp(j.min, j.max);
            }
        }
    }
}

fn unknown<'a>(what: &str, name: &str, known: impl Iterator<Item = &'a str>) -> String {
    format!("there is no {what} \"{name}\"; known: {}", known.collect::<Vec<_>>().join(", "))
}

fn verdict(no: Refused) -> Result<(), Refused> {
    if no.is_empty() {
        Ok(())
    } else {
        Err(no)
    }
}

#[cfg(test)]
mod tests {
    use crate::{built_in, Robot};
    use std::collections::BTreeMap;

    fn robot(id: &str) -> Robot {
        built_in().into_iter().find(|r| r.id == id).unwrap()
    }
    fn map(v: &[(&str, f64)]) -> BTreeMap<String, f64> {
        v.iter().map(|(k, x)| (k.to_string(), *x)).collect()
    }

    #[test]
    fn commands_inside_the_range_pass_and_the_edges_count_as_inside() {
        assert!(robot("microduck").check_commands(&map(&[("forward", 0.4), ("turn", -1.0), ("beak", 0.0)])).is_ok());
    }

    #[test]
    fn one_bad_value_refuses_the_whole_request_and_every_problem_is_named() {
        let no = robot("microduck")
            .check_commands(&map(&[("forward", 0.2), ("turn", 1.01), ("neck_pitch", f64::NAN), ("fly", 1.0)]))
            .unwrap_err();
        assert_eq!(no.len(), 3, "{no:?}");
        let all = no.join("\n");
        assert!(all.contains("turn = 1.01 rad/s is outside -1 to 1"), "{all}");
        assert!(all.contains("neck_pitch = NaN") && all.contains("no command \"fly\"; known: forward"), "{all}");
        assert!(robot("microduck").check_commands(&map(&[])).is_err());
        assert!(robot("microduck").check_commands(&map(&[("forward", f64::INFINITY)])).is_err());
    }

    #[test]
    fn joint_targets_are_checked_and_refused_for_a_policy_driven_robot() {
        let arm = robot("so101");
        assert!(arm.check_joints(&map(&[("elbow_flex", 1.69), ("gripper", 0.5)])).is_ok());
        let no = arm.check_joints(&map(&[("elbow_flex", 1.7), ("elbow", 0.0)])).unwrap_err();
        assert_eq!(no.len(), 2, "{no:?}");
        let no = robot("microduck").check_joints(&map(&[("left_knee", 0.1)])).unwrap_err();
        assert!(no[0].contains("a policy drives its joints"), "{no:?}");
    }

    #[test]
    fn goals_move_no_faster_than_the_limit_and_stay_inside_the_joint() {
        let arm = robot("so101");
        let (dt, v) = (0.02, arm.safety.max_joint_speed.unwrap());
        let mut goal = vec![0.0; 6];
        // A target far outside the limits, as if an earlier check had been missed.
        let target = [9.0, -9.0, 0.01, f64::NAN, 0.0, 0.0];
        arm.step_goal(&mut goal, &target, dt);
        assert!((goal[0] - v * dt).abs() < 1e-12 && (goal[1] + v * dt).abs() < 1e-12);
        assert_eq!((goal[2], goal[3]), (0.01, 0.0));
        for _ in 0..500 {
            arm.step_goal(&mut goal, &target, dt);
        }
        assert_eq!((goal[0], goal[1]), (arm.joints[0].max, arm.joints[1].min));
    }
}
