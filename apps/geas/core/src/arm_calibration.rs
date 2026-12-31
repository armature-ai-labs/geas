// SPDX-License-Identifier: Apache-2.0
//! Calibrating an arm by hand: with torque off, a person moves every joint from one end of its travel to
//! the other while [`Recorder`] watches the encoders. The result says where each joint's ends and zero are
//! in encoder ticks. Nothing is written to the servos, so an arm set up with LeRobot or SO101-Studio keeps
//! that setup.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

const TURN: i32 = 4096;
/// A recorded range smaller or larger than this share of the design's is refused.
const SPAN: (f64, f64) = (0.7, 1.15);
/// Kept free at both ends of the recorded range when moving (2 degrees).
const MARGIN: i32 = 23;

/// A joint as designed (from its robot profile), in radians.
#[derive(Clone, Debug)]
pub struct Design {
    pub id: u8,
    pub name: String,
    pub min: f64,
    pub max: f64,
}

impl Design {
    fn span(&self) -> f64 {
        (self.max - self.min) / TAU * TURN as f64
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointCal {
    pub id: u8,
    pub name: String,
    /// The ends a person reached, in ticks.
    pub range_min: u16,
    pub range_max: u16,
    /// Ticks at the profile's 0 rad.
    pub zero: i32,
    /// The offset stored in the servo when this was recorded. If it changes, the calibration is void.
    pub homing_offset: i16,
}

impl JointCal {
    pub fn angle(&self, ticks: u16) -> f64 {
        (ticks as i32 - self.zero) as f64 * TAU / TURN as f64
    }

    /// The ticks for an angle, or why the joint may not go there.
    pub fn ticks(&self, rad: f64) -> Result<u16, String> {
        self.check(self.zero as f64 + rad / TAU * TURN as f64)
    }

    /// `ticks` if it is inside the recorded range less a margin.
    pub fn check(&self, ticks: f64) -> Result<u16, String> {
        let (lo, hi) = (self.range_min as i32 + MARGIN, self.range_max as i32 - MARGIN);
        if !ticks.is_finite() || ticks < lo as f64 || ticks > hi as f64 {
            return Err(format!("{} would go outside its calibrated range", self.name));
        }
        Ok(ticks.round() as u16)
    }
}

/// Follows every joint while a person moves it, through the encoder's 4095 to 0 step.
#[derive(Clone, Debug)]
pub struct Recorder {
    last: Vec<Option<u16>>,
    pos: Vec<i32>,
    lo: Vec<i32>,
    hi: Vec<i32>,
}

impl Recorder {
    pub fn new(joints: usize) -> Self {
        Self { last: vec![None; joints], pos: vec![0; joints], lo: vec![0; joints], hi: vec![0; joints] }
    }

    /// One reading of every joint; `None` for a servo that did not answer.
    pub fn add(&mut self, ticks: &[Option<u16>]) {
        for (j, t) in ticks.iter().enumerate().take(self.last.len()) {
            let Some(t) = *t else { continue };
            match self.last[j] {
                None => (self.pos[j], self.lo[j], self.hi[j]) = (t as i32, t as i32, t as i32),
                Some(was) => {
                    let mut d = t as i32 - was as i32;
                    if d > TURN / 2 {
                        d -= TURN;
                    } else if d < -TURN / 2 {
                        d += TURN;
                    }
                    self.pos[j] += d;
                    self.lo[j] = self.lo[j].min(self.pos[j]);
                    self.hi[j] = self.hi[j].max(self.pos[j]);
                }
            }
            self.last[j] = Some(t);
        }
    }

    /// How much of each joint's design travel has been covered, 0 to 1 and a little over.
    pub fn progress(&self, design: &[Design]) -> Vec<f64> {
        design.iter().enumerate().map(|(j, d)| (self.hi[j] - self.lo[j]) as f64 / d.span()).collect()
    }

    /// The calibration, or every joint that still needs something. `offsets`: each servo's stored offset.
    pub fn finish(&self, design: &[Design], offsets: &[i16]) -> Result<Vec<JointCal>, Vec<String>> {
        let (mut out, mut no) = (Vec::new(), Vec::new());
        for (j, (d, share)) in design.iter().zip(self.progress(design)).enumerate() {
            let (lo, hi) = (self.lo[j], self.hi[j]);
            if self.last[j].is_none() {
                no.push(format!("{}: the servo did not answer", d.name));
            } else if share < SPAN.0 {
                no.push(format!("{}: only {:.0}% of its travel was covered. Move it to both ends", d.name, share * 100.0));
            } else if share > SPAN.1 {
                no.push(format!("{}: it moved {:.0}% of its designed travel. Check the horn and that this is an SO-101", d.name, share * 100.0));
            } else if lo < 0 || hi >= TURN {
                no.push(format!("{}: its travel crosses the encoder's zero point. The servo needs a new zero offset before Geas can move it", d.name));
            } else {
                // The profile's zero sits (max + min) / 2 away from the middle of the travel.
                let middle = (d.max + d.min) / 2.0 / TAU * TURN as f64;
                out.push(JointCal {
                    id: d.id,
                    name: d.name.clone(),
                    range_min: lo as u16,
                    range_max: hi as u16,
                    zero: ((lo + hi) as f64 / 2.0 - middle).round() as i32,
                    homing_offset: offsets.get(j).copied().unwrap_or(0),
                });
            }
        }
        if no.is_empty() { Ok(out) } else { Err(no) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design() -> Vec<Design> {
        let d = |id, name: &str, min, max| Design { id, name: name.into(), min, max };
        vec![d(1, "shoulder_pan", -1.9198, 1.9198), d(6, "gripper", -0.1745, 1.7453)]
    }

    fn sweep(r: &mut Recorder, j: usize, from: i32, to: i32) {
        let step = if to > from { 40 } else { -40 };
        let mut t = from;
        while (to - t).abs() >= 40 {
            t += step;
            let mut v = vec![None; 2];
            v[j] = Some(t.rem_euclid(TURN) as u16);
            r.add(&v);
        }
    }

    #[test]
    fn a_full_sweep_gives_ranges_and_zeros() {
        let mut r = Recorder::new(2);
        r.add(&[Some(2048), Some(2000)]);
        for (j, a, b) in [(0, 2048, 800), (0, 800, 3296), (1, 2000, 1900), (1, 1900, 3140)] {
            sweep(&mut r, j, a, b);
        }
        let c = r.finish(&design(), &[0, -50]).unwrap();
        assert!((c[0].zero - 2048).abs() < 40, "{:?}", c[0]);
        // The gripper's zero is near its closed end, not in the middle.
        assert!((c[1].zero - 2014).abs() < 60, "{:?}", c[1]);
        assert_eq!(c[1].homing_offset, -50);
        assert!(c[0].angle(c[0].range_max) > 1.8);
        assert_eq!(c[0].ticks(0.5).unwrap() as i32, c[0].zero + 326);
        // The ends themselves are inside the margin, so not reachable by command.
        assert!(c[0].check(c[0].range_max as f64).is_err());
        assert!(c[0].ticks(f64::NAN).is_err() && c[0].ticks(3.0).is_err());
    }

    #[test]
    fn a_short_sweep_names_the_joint() {
        let mut r = Recorder::new(2);
        r.add(&[Some(2048), None]);
        sweep(&mut r, 0, 2048, 2600);
        let no = r.finish(&design(), &[]).unwrap_err();
        assert!(no[0].starts_with("shoulder_pan: only") && no[1].contains("did not answer"), "{no:?}");
    }

    #[test]
    fn travel_across_the_encoder_step_is_followed_and_refused() {
        let mut r = Recorder::new(2);
        r.add(&[Some(3000), Some(2000)]);
        sweep(&mut r, 0, 3000, 5400);
        sweep(&mut r, 1, 2000, 3240);
        assert!(r.progress(&design())[0] > 0.9);
        let no = r.finish(&design(), &[]).unwrap_err();
        assert_eq!(no.len(), 1);
        assert!(no[0].contains("zero point"), "{no:?}");
    }
}
