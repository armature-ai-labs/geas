//! SO-101 calibration: LeRobot's normalised motor positions to joint radians and back.
//!
//! Ported from lerobot_3d `RobotState` (MIT). LeRobot reports `<joint>.pos` as a fraction of that motor's own
//! calibrated `range_min..range_max` (-100..100, the gripper 0..100), so it is un-normalised through the robot's own
//! calibration file. Feetech firmware already applies the homing offset, so ticks are relative to the half turn.

use std::collections::{BTreeMap, HashMap};

use serde::Deserialize;

const TICKS_PER_REV: f64 = 4096.0;
const HALF_TURN: f64 = 2047.0; // (4096 - 1) // 2

/// One motor's entry in a LeRobot calibration JSON.
#[derive(Clone, Debug, Deserialize)]
pub struct MotorCalibration {
    pub range_min: f64,
    pub range_max: f64,
    #[serde(default)]
    pub drive_mode: i64,
}

#[derive(Clone, Copy, Debug)]
struct Range {
    lo: f64,
    hi: f64,
    inverted: bool,
}

/// A robot's calibrated physical range per joint, in radians.
#[derive(Clone, Debug)]
pub struct So101Calibration {
    ranges: BTreeMap<String, Range>,
}

pub fn ticks_to_radians(ticks: f64) -> f64 {
    (ticks - HALF_TURN) * (2.0 * std::f64::consts::PI / TICKS_PER_REV)
}

impl So101Calibration {
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        let raw: BTreeMap<String, MotorCalibration> = serde_json::from_str(text)?;
        Ok(Self::new(&raw))
    }

    pub fn new(motors: &BTreeMap<String, MotorCalibration>) -> Self {
        let ranges = motors
            .iter()
            .map(|(name, m)| {
                (name.clone(), Range { lo: ticks_to_radians(m.range_min), hi: ticks_to_radians(m.range_max), inverted: m.drive_mode != 0 })
            })
            .collect();
        Self { ranges }
    }

    pub fn joints(&self) -> impl Iterator<Item = &str> {
        self.ranges.keys().map(String::as_str)
    }

    /// `{"<joint>.pos": value}` (LeRobot motor space) to `{joint: radians}`. Missing joints are skipped.
    pub fn to_radians(&self, action: &HashMap<String, f64>) -> HashMap<String, f64> {
        let mut out = HashMap::new();
        for (joint, r) in &self.ranges {
            let Some(&value) = action.get(&format!("{joint}.pos")) else { continue };
            let frac = if joint == "gripper" {
                let n = value.clamp(0.0, 100.0);
                (if r.inverted { 100.0 - n } else { n }) / 100.0
            } else {
                let n = value.clamp(-100.0, 100.0);
                (if r.inverted { 100.0 - n } else { 100.0 + n }) / 200.0
            };
            out.insert(joint.clone(), r.lo + frac * (r.hi - r.lo));
        }
        out
    }

    /// `{joint: radians}` back to `{"<joint>.pos": value}`, clamped to the calibrated range.
    pub fn to_motor(&self, radians: &HashMap<String, f64>) -> HashMap<String, f64> {
        let mut out = HashMap::new();
        for (joint, r) in &self.ranges {
            let Some(&q) = radians.get(joint) else { continue };
            let frac = if r.hi == r.lo { 0.0 } else { ((q - r.lo) / (r.hi - r.lo)).clamp(0.0, 1.0) };
            let value = if joint == "gripper" {
                (if r.inverted { 100.0 - 100.0 * frac } else { 100.0 * frac }).clamp(0.0, 100.0)
            } else {
                (if r.inverted { 100.0 - 200.0 * frac } else { 200.0 * frac - 100.0 }).clamp(-100.0, 100.0)
            };
            out.insert(format!("{joint}.pos"), value);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAL: &str = r#"{"shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 12, "range_min": 1000, "range_max": 3000},
                          "gripper": {"id": 6, "drive_mode": 1, "homing_offset": 0, "range_min": 2000, "range_max": 3500}}"#;

    #[test]
    fn round_trips_through_radians() {
        let cal = So101Calibration::from_json(CAL).unwrap();
        let action: HashMap<String, f64> = [("shoulder_pan.pos".into(), 37.5), ("gripper.pos".into(), 20.0)].into();
        let back = cal.to_motor(&cal.to_radians(&action));
        for (k, v) in &action {
            assert!((back[k] - v).abs() < 1e-9, "{k}: {} vs {v}", back[k]);
        }
    }

    #[test]
    fn mid_range_is_the_middle_of_the_calibrated_range() {
        let cal = So101Calibration::from_json(CAL).unwrap();
        let q = cal.to_radians(&[("shoulder_pan.pos".to_string(), 0.0)].into());
        assert!((q["shoulder_pan"] - ticks_to_radians(2000.0)).abs() < 1e-12);
    }
}
