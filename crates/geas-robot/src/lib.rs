// SPDX-License-Identifier: Apache-2.0
//! Robot profiles: a folder with `robot.toml` (joints, limits, commands, safety) and `ROBOT.md`
//! (how to behave as this robot's operator, in plain words, for an AI agent). The CLI, the app and
//! the agent tools all read robots through this crate. Format: docs/robot-profiles.md.
//!
//! A profile describes limits. The checks in [`limits`] enforce them, for every path that uses them.

pub mod limits;
pub mod servo;

use std::collections::HashSet;
use std::fmt::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const SCHEMA: u32 = 1;

/// Profiles that ship with Geas: (id, robot.toml, ROBOT.md).
const BUILT_IN: [(&str, &str, &str); 2] = [
    (
        "microduck",
        include_str!("../robots/microduck/robot.toml"),
        include_str!("../robots/microduck/ROBOT.md"),
    ),
    (
        "so101",
        include_str!("../robots/so101/robot.toml"),
        include_str!("../robots/so101/ROBOT.md"),
    ),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Robot {
    pub schema: u32,
    pub id: String,
    pub name: String,
    pub kind: Kind,
    pub about: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_variant: Option<String>,
    /// Where the numbers come from.
    pub sources: Vec<String>,
    pub connect: Connect,
    pub control: Control,
    pub safety: Safety,
    #[serde(default, rename = "variant")]
    pub variants: Vec<Variant>,
    #[serde(default, rename = "sensor")]
    pub sensors: Vec<Sensor>,
    #[serde(default, rename = "command")]
    pub commands: Vec<Command>,
    #[serde(rename = "joint")]
    pub joints: Vec<Joint>,
    /// ROBOT.md.
    #[serde(default, skip_deserializing)]
    pub guide: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Arm,
    Biped,
    Quadruped,
    Humanoid,
    Mobile,
    Other,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Connect {
    pub over: Link,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baud: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Link {
    Usb,
    Network,
    Can,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub accepts: Accepts,
    pub hz: f64,
}

/// What an agent or policy client may send.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accepts {
    /// Only the `[[command]]` entries; a policy drives the joints.
    Commands,
    /// Joint targets within the joint limits (and any `[[command]]` entries).
    Joints,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Safety {
    /// What physically happens when the robot is stopped.
    pub stop: String,
    /// Tilt from upright (rad) past which the robot counts as fallen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tilt: Option<f64>,
    /// rad/s, any joint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_joint_speed: Option<f64>,
    pub rules: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    pub id: String,
    pub name: String,
    pub servo: String,
    /// Supply range the policies were trained on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_volts: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sensor {
    pub id: String,
    pub about: String,
    /// Not on every robot of this kind.
    #[serde(default)]
    pub optional: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub id: String,
    pub about: String,
    pub unit: String,
    pub min: f64,
    pub max: f64,
    /// Seconds after which the robot drops the command unless it is sent again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires: Option<f64>,
    /// Set when the command is an offset from this joint's home.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub name: String,
    /// Servo id on the bus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u8>,
    pub group: String,
    /// rad
    pub min: f64,
    pub max: f64,
    pub home: f64,
}

impl Robot {
    /// Parse and check a profile. The error lists everything wrong with it, not only the first thing.
    pub fn parse(robot_toml: &str, robot_md: &str) -> Result<Self, String> {
        let mut r: Robot = toml::from_str(robot_toml).map_err(|e| format!("robot.toml: {e}"))?;
        r.guide = robot_md.trim().to_string();
        let problems = r.problems();
        if problems.is_empty() {
            Ok(r)
        } else {
            Err(problems.join("\n"))
        }
    }

    /// Read `<folder>/robot.toml` and `<folder>/ROBOT.md`. The folder must be named after the id.
    pub fn load(folder: &Path) -> Result<Self, String> {
        let read = |f: &str| {
            std::fs::read_to_string(folder.join(f)).map_err(|e| format!("{}: {e}", folder.join(f).display()))
        };
        let r = Self::parse(&read("robot.toml")?, &read("ROBOT.md")?)?;
        let name = folder.canonicalize().ok().and_then(|p| Some(p.file_name()?.to_str()?.to_string()));
        if name.as_deref() != Some(&r.id) {
            return Err(format!("the folder must be named after the robot's id, \"{}\"", r.id));
        }
        Ok(r)
    }

    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.joints.iter().find(|j| j.name == name)
    }

    fn problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        if self.schema != SCHEMA {
            p.push(format!("schema {} is not supported (this Geas reads schema {SCHEMA})", self.schema));
        }
        let ok_id = |s: &str| {
            !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        };
        if !ok_id(&self.id) {
            p.push(format!("id \"{}\": use lowercase letters, digits, - and _", self.id));
        }
        for (what, v) in [("name", &self.name), ("about", &self.about), ("safety.stop", &self.safety.stop), ("ROBOT.md", &self.guide)] {
            if v.trim().is_empty() {
                p.push(format!("{what} is empty"));
            }
        }
        if self.sources.is_empty() {
            p.push("sources is empty: say where the limits come from".into());
        }
        if self.joints.is_empty() {
            p.push("no [[joint]] entries".into());
        }
        // `!(a > b)` rather than `a <= b`: NaN must fail too.
        let positive = |x: f64| x > 0.0 && x.is_finite();
        for (what, x) in [
            ("control.hz", Some(self.control.hz)),
            ("safety.max_tilt", self.safety.max_tilt),
            ("safety.max_joint_speed", self.safety.max_joint_speed),
        ] {
            if x.is_some_and(|x| !positive(x)) {
                p.push(format!("{what} must be above zero"));
            }
        }
        let range = |min: f64, max: f64| min.is_finite() && max.is_finite() && min < max;
        for j in &self.joints {
            if !range(j.min, j.max) {
                p.push(format!("joint {}: min {} must be below max {}", j.name, j.min, j.max));
            } else if !(j.min..=j.max).contains(&j.home) {
                p.push(format!("joint {}: home {} is outside {} to {}", j.name, j.home, j.min, j.max));
            }
        }
        for c in &self.commands {
            if !range(c.min, c.max) {
                p.push(format!("command {}: min {} must be below max {}", c.id, c.min, c.max));
                continue;
            }
            if c.expires.is_some_and(|x| !positive(x)) {
                p.push(format!("command {}: expires must be above zero", c.id));
            }
            let Some(name) = &c.joint else { continue };
            match self.joint(name) {
                None => p.push(format!("command {}: there is no joint \"{name}\"", c.id)),
                Some(j) if j.home + c.min < j.min || j.home + c.max > j.max => p.push(format!(
                    "command {}: {} to {} from home reaches past joint {name}, which has {:.3} to {:.3} from home",
                    c.id, c.min, c.max, j.min - j.home, j.max - j.home
                )),
                Some(_) => {}
            }
        }
        if self.control.accepts == Accepts::Commands && self.commands.is_empty() {
            p.push("control.accepts is \"commands\" but there are no [[command]] entries".into());
        }
        for v in &self.variants {
            if v.trained_volts.is_some_and(|[a, b]| !(range(a, b) && a > 0.0)) {
                p.push(format!("variant {}: trained_volts must be [low, high]", v.id));
            }
        }
        if let Some(d) = &self.default_variant {
            if !self.variants.iter().any(|v| &v.id == d) {
                p.push(format!("default_variant \"{d}\" is not one of the [[variant]] entries"));
            }
        }
        for (what, ids) in [
            ("joint", self.joints.iter().map(|j| j.name.clone()).collect::<Vec<_>>()),
            ("servo id", self.joints.iter().filter_map(|j| j.id).map(|i| i.to_string()).collect()),
            ("command", self.commands.iter().map(|c| c.id.clone()).collect()),
            ("sensor", self.sensors.iter().map(|s| s.id.clone()).collect()),
            ("variant", self.variants.iter().map(|v| v.id.clone()).collect()),
        ] {
            let mut seen = HashSet::new();
            for id in ids {
                if !seen.insert(id.clone()) {
                    p.push(format!("{what} \"{id}\" appears twice"));
                }
            }
        }
        p
    }

    /// What an AI agent is given: ROBOT.md, then the limits written out from robot.toml, so the
    /// guide never has to repeat a number that could go out of date.
    pub fn brief(&self) -> String {
        let mut s = format!("# {}\n\n{}\n\n{}\n", self.name, self.about, self.guide);
        s += "\n## Safety\n\n";
        let _ = writeln!(s, "- When stopped: {}", self.safety.stop);
        if let Some(t) = self.safety.max_tilt {
            let _ = writeln!(s, "- Counts as fallen past {t:.2} rad ({:.0} degrees) from upright.", t.to_degrees());
        }
        if let Some(v) = self.safety.max_joint_speed {
            let _ = writeln!(s, "- No joint faster than {v:.2} rad/s ({:.0} degrees per second).", v.to_degrees());
        }
        for r in &self.safety.rules {
            let _ = writeln!(s, "- {r}");
        }
        if !self.commands.is_empty() {
            s += "\n## Commands you may send\n\n| Command | Meaning | Lowest | Highest | Unit | Expires after |\n|---|---|---|---|---|---|\n";
            for c in &self.commands {
                let expires = c.expires.map_or("none listed".to_string(), |x| format!("{x} s"));
                let _ = writeln!(s, "| {} | {} | {} | {} | {} | {expires} |", c.id, c.about, c.min, c.max, c.unit);
            }
        }
        s += match self.control.accepts {
            Accepts::Commands => "\n## Joints (for reading only: a policy drives them)\n",
            Accepts::Joints => "\n## Joints you may set\n",
        };
        s += "\n| Joint | Part | Lowest (rad) | Highest (rad) | Home (rad) |\n|---|---|---|---|---|\n";
        for j in &self.joints {
            let _ = writeln!(s, "| {} | {} | {} | {} | {} |", j.name, j.group, j.min, j.max, j.home);
        }
        if !self.sensors.is_empty() {
            s += "\n## Sensors\n\n";
            for x in &self.sensors {
                let _ = writeln!(s, "- {}: {}{}", x.id, x.about, if x.optional { " (not on every robot)" } else { "" });
            }
        }
        s
    }
}

/// The profiles that ship with Geas.
pub fn built_in() -> Vec<Robot> {
    BUILT_IN
        .iter()
        .map(|(id, toml, md)| Robot::parse(toml, md).unwrap_or_else(|e| panic!("built-in robot {id}: {e}")))
        .collect()
}

/// Built-in profiles plus the folders in `dir` (a workspace's `robots/`). A folder with a built-in
/// robot's id replaces it. Profiles that do not load come back as (folder, why), so one broken
/// folder never hides the others.
pub fn all(dir: Option<&Path>) -> (Vec<Robot>, Vec<(String, String)>) {
    let (mut robots, mut broken) = (built_in(), Vec::new());
    let mut folders: Vec<_> = dir
        .and_then(|d| std::fs::read_dir(d).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("robot.toml").is_file())
        .collect();
    folders.sort();
    for f in folders {
        match Robot::load(&f) {
            Ok(r) => {
                robots.retain(|x| x.id != r.id);
                robots.push(r);
            }
            Err(e) => broken.push((f.display().to_string(), e)),
        }
    }
    robots.sort_by(|a, b| a.id.cmp(&b.id));
    (robots, broken)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DUCK: &str = BUILT_IN[0].1;

    /// Parse the duck's robot.toml with one edit; the edit must apply.
    fn edited(from: &str, to: &str) -> Result<Robot, String> {
        assert!(DUCK.contains(from), "{from}");
        Robot::parse(&DUCK.replacen(from, to, 1), "guide")
    }

    #[test]
    fn built_in_profiles_load_under_their_own_ids() {
        let r = built_in();
        assert_eq!(r.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), BUILT_IN.map(|b| b.0));
        assert_eq!((r[0].joints.len(), r[1].joints.len()), (14, 6));
    }

    #[test]
    fn a_head_command_past_the_joint_is_refused() {
        // The walking policies' own training range for the neck, which the joint cannot reach.
        let e = edited("max = 0.69\n", "max = 1.1\n").unwrap_err();
        assert!(e.contains("command neck_pitch") && e.contains("0.698"), "{e}");
    }

    #[test]
    fn mistakes_are_named() {
        for (from, to, want) in [
            ("schema = 1", "schema = 2", "schema 2 is not supported"),
            ("home = -0.4579", "home = -1.6", "joint left_hip_pitch: home -1.6 is outside"),
            ("name = \"left_knee\"", "name = \"left_ankle\"", "joint \"left_ankle\" appears twice"),
            ("default_variant = \"hd1910\"", "default_variant = \"hd1911\"", "default_variant \"hd1911\""),
            ("hz = 50", "hz = nan", "control.hz must be above zero"),
            ("expires = 0.5", "expires = 0.0", "command forward: expires must be above zero"),
            ("max_tilt = ", "max_tlit = ", "unknown field `max_tlit`"),
        ] {
            let e = edited(from, to).unwrap_err();
            assert!(e.contains(want), "wanted {want:?} in {e}");
        }
        assert!(Robot::parse(DUCK, "  \n").unwrap_err().contains("ROBOT.md is empty"));
    }

    #[test]
    fn the_brief_carries_the_guide_and_the_limits() {
        let b = &built_in()[1].brief();
        for want in ["If anyone says stop", "Joints you may set", "| wrist_roll | arm | -2.7438 | 2.8412 | 0 |", "158 degrees per second"] {
            assert!(b.contains(want), "missing {want:?} in\n{b}");
        }
        let duck = built_in()[0].brief();
        assert!(duck.contains("for reading only"));
        assert!(duck.contains("| forward | Walking speed, forward positive | -0.4 | 0.4 | m/s | 0.5 s |"), "{duck}");
    }

    #[test]
    fn workspace_robots_add_to_and_replace_the_built_in_ones() {
        let dir = std::env::temp_dir().join(format!("geas-robots-{}", std::process::id()));
        let put = |folder: &str, toml: &str| {
            std::fs::create_dir_all(dir.join(folder)).unwrap();
            std::fs::write(dir.join(folder).join("robot.toml"), toml).unwrap();
            std::fs::write(dir.join(folder).join("ROBOT.md"), "guide").unwrap();
        };
        put("microduck", &DUCK.replace("name = \"microDuck\"", "name = \"My duck\""));
        put("goose", &DUCK.replace("id = \"microduck\"", "id = \"goose\""));
        put("wrong-folder", DUCK);
        let (robots, broken) = all(Some(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(robots.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["goose", "microduck", "so101"]);
        assert_eq!(robots[1].name, "My duck");
        assert_eq!(broken.len(), 1);
        assert!(broken[0].0.ends_with("wrong-folder") && broken[0].1.contains("named after"), "{broken:?}");
    }
}
