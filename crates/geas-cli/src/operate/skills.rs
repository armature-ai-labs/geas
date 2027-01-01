// SPDX-License-Identifier: Apache-2.0
//! What the duck can be asked to do. A skill runs by itself once started: it steers from where the duck really is,
//! gives up after a time limit, and afterwards measures what happened. The model only picks the skill.

use std::sync::atomic::AtomicBool;

use serde_json::{json, Value};

use super::llm::Tool;
use crate::sim::{End, SimRobot, Way};

const FURTHEST: f64 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// It did what was asked, as measured.
    Reached,
    FellShort,
    Fell,
    /// The person stopped it.
    Stopped,
    /// Nothing moved: the request was not possible.
    Refused,
}

impl Outcome {
    pub fn word(self) -> &'static str {
        match self {
            Outcome::Reached => "reached",
            Outcome::FellShort => "fell short",
            Outcome::Fell => "fell over",
            Outcome::Stopped => "stopped by the person",
            Outcome::Refused => "refused, nothing moved",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    /// The name its record is kept under, such as "walk forward". None for what is not a move.
    pub skill: Option<String>,
    pub asked: String,
    pub measured: String,
    pub outcome: Outcome,
}

impl Report {
    fn refused(asked: &str, why: impl Into<String>) -> Self {
        Self { skill: None, asked: asked.into(), measured: why.into(), outcome: Outcome::Refused }
    }
    pub fn to_value(&self) -> Value {
        json!({ "asked": self.asked, "measured": self.measured, "result": self.outcome.word() })
    }
}

pub fn tools() -> Vec<Tool> {
    let object = |props: Value, required: &[&str]| json!({ "type": "object", "properties": props, "required": required });
    vec![
        Tool {
            name: "walk",
            about: "Walk a distance in a straight line, then stand still. Forward is fastest; sideways is slow. For a longer way, walk again.",
            params: object(
                json!({
                    "direction": { "type": "string", "enum": ["forward", "back", "left", "right"], "description": "As the duck sees it. Left and right walk sideways without turning" },
                    "metres": { "type": "number", "description": "0.05 to 2" },
                }),
                &["direction", "metres"],
            ),
        },
        Tool {
            name: "turn",
            about: "Turn on the spot, then stand still.",
            params: object(
                json!({
                    "direction": { "type": "string", "enum": ["left", "right"] },
                    "degrees": { "type": "number", "description": "5 to 360. A quarter turn is 90, turning around is 180" },
                }),
                &["direction", "degrees"],
            ),
        },
        Tool {
            name: "look",
            about: "Turn the head without walking. It stays there until the next look. Use ahead to look straight again.",
            params: object(
                json!({
                    "direction": { "type": "string", "enum": ["left", "right", "up", "down", "ahead"] },
                    "degrees": { "type": "number", "description": "5 to 75 for left and right, 5 to 50 for up and down. Leave it out for a natural amount" },
                }),
                &["direction"],
            ),
        },
        Tool {
            name: "gesture",
            about: "Say yes or no with the head: nod, or shake it.",
            params: object(json!({ "kind": { "type": "string", "enum": ["nod", "shake"] } }), &["kind"]),
        },
        Tool {
            name: "return_to_start",
            about: "Walk back to the place where the duck started, and face the way it faced then. Use this for come back or go home.",
            params: object(json!({}), &[]),
        },
        Tool { name: "check_position", about: "Read where the duck is from its start, which way it faces, and whether it is standing. Moves nothing.", params: object(json!({}), &[]) },
        Tool {
            name: "remember",
            about: "Offer to keep a short note for later conversations. The person decides on the screen whether it is kept.",
            params: object(json!({ "note": { "type": "string", "description": "One short sentence, such as: Asha likes it when the duck nods" } }), &["note"]),
        },
    ]
}

/// A skill with its settings, known to be possible.
#[derive(Clone, Debug, PartialEq)]
pub enum Move {
    Walk { way: &'static str, metres: f64 },
    /// Left is positive.
    Turn { degrees: f64 },
    Look { way: &'static str, degrees: f64 },
    Gesture { nod: bool },
    Home,
    Where,
}

const WALKS: [(&str, [f64; 2]); 4] = [("forward", [1.0, 0.0]), ("back", [-1.0, 0.0]), ("left", [0.0, 1.0]), ("right", [0.0, -1.0])];
const LOOKS: [&str; 5] = ["left", "right", "up", "down", "ahead"];

fn side(degrees: f64) -> &'static str {
    if degrees < 0.0 { "right" } else { "left" }
}

impl Move {
    pub fn label(&self) -> String {
        match self {
            Move::Walk { way, metres } => format!("walk {way} {metres:.2} m"),
            Move::Turn { degrees } => format!("turn {} {:.0} degrees", side(*degrees), degrees.abs()),
            Move::Look { way: "ahead", .. } => "look ahead".into(),
            Move::Look { way, degrees } => format!("look {way} {degrees:.0} degrees"),
            Move::Gesture { nod } => if *nod { "nod" } else { "shake the head" }.into(),
            Move::Home => "return to the start".into(),
            Move::Where => "check position".into(),
        }
    }
    pub fn skill(&self) -> &'static str {
        match self {
            Move::Walk { .. } => "walk",
            Move::Turn { .. } => "turn",
            Move::Look { .. } => "look",
            Move::Gesture { .. } => "gesture",
            Move::Home => "return_to_start",
            Move::Where => "check_position",
        }
    }
    /// Its settings, complete.
    pub fn args(&self) -> Value {
        match self {
            Move::Walk { way, metres } => json!({ "direction": way, "metres": metres }),
            Move::Turn { degrees } => json!({ "direction": side(*degrees), "degrees": degrees.abs() }),
            Move::Look { way: "ahead", .. } => json!({ "direction": "ahead" }),
            Move::Look { way, degrees } => json!({ "direction": way, "degrees": degrees }),
            Move::Gesture { nod } => json!({ "kind": if *nod { "nod" } else { "shake" } }),
            Move::Home | Move::Where => json!({}),
        }
    }
}

/// For a page where a person puts steps together: each skill, its settings, and where a new one begins.
pub fn forms() -> Value {
    let pick = |key: &str, of: &[&str]| json!({ "key": key, "options": of });
    let number = |key: &str, unit: &str, min: f64, max: f64, step: f64, first: f64| json!({ "key": key, "unit": unit, "min": min, "max": max, "step": step, "first": first });
    json!([
        { "skill": "walk", "name": "Walk", "fields": [pick("direction", &WALKS.map(|w| w.0)), number("metres", "m", 0.05, FURTHEST, 0.05, 0.5)] },
        { "skill": "turn", "name": "Turn", "fields": [pick("direction", &["left", "right"]), number("degrees", "degrees", 5.0, 360.0, 5.0, 90.0)] },
        { "skill": "look", "name": "Look", "fields": [pick("direction", &LOOKS), number("degrees", "degrees", 5.0, 75.0, 5.0, 45.0)] },
        { "skill": "gesture", "name": "Say yes or no", "fields": [pick("kind", &["nod", "shake"])] },
        { "skill": "return_to_start", "name": "Return to the start", "fields": [] },
    ])
}

/// Whether a skill can be done as asked. Nothing moves. `remember` is not one: the operator handles it.
pub fn read(name: &str, args: &Value) -> Result<Move, Report> {
    let word = |k: &str| args[k].as_str().unwrap_or("").to_lowercase();
    // Small models send numbers as text now and then.
    let number = |k: &str| args[k].as_f64().or_else(|| args[k].as_str()?.trim().parse().ok());
    let no = |asked: &str, why: String| Err(Report::refused(asked, why));
    match name {
        "walk" => {
            let given = word("direction");
            let Some((way, _)) = WALKS.into_iter().find(|w| w.0 == given) else {
                return no("walk", format!("direction must be forward, back, left or right, not \"{given}\""));
            };
            match number("metres") {
                Some(metres) if (0.05..=FURTHEST).contains(&metres) => Ok(Move::Walk { way, metres }),
                Some(m) => no(&format!("walk {way} {m} m"), format!("one walk is 0.05 to {FURTHEST} metres")),
                None => no("walk", "metres must be a number".into()),
            }
        }
        "turn" => {
            let way = word("direction");
            if !["left", "right"].contains(&way.as_str()) {
                return no("turn", format!("direction must be left or right, not \"{way}\""));
            }
            match number("degrees") {
                Some(d) if (5.0..=360.0).contains(&d) => Ok(Move::Turn { degrees: if way == "left" { d } else { -d } }),
                Some(d) => no(&format!("turn {way} {d} degrees"), "one turn is 5 to 360 degrees".into()),
                None => no("turn", "degrees must be a number".into()),
            }
        }
        "look" => {
            let given = word("direction");
            let Some(way) = LOOKS.into_iter().find(|w| *w == given) else {
                return no("look", format!("direction must be left, right, up, down or ahead, not \"{given}\""));
            };
            let sideways = ["left", "right"].contains(&way);
            let most = if sideways { 75.0 } else { 50.0 };
            let degrees = number("degrees").filter(|_| way != "ahead").unwrap_or(if sideways { 45.0 } else { 25.0 });
            let m = Move::Look { way, degrees };
            if (5.0..=most).contains(&degrees) { Ok(m) } else { no(&m.label(), format!("looking {way} is 5 to {most:.0} degrees")) }
        }
        "gesture" => match word("kind").as_str() {
            "nod" => Ok(Move::Gesture { nod: true }),
            "shake" => Ok(Move::Gesture { nod: false }),
            other => no("gesture", format!("kind must be nod or shake, not \"{other}\"")),
        },
        "return_to_start" => Ok(Move::Home),
        "check_position" => Ok(Move::Where),
        _ => no(name, format!("there is no skill \"{name}\"")),
    }
}

/// A skill from a line of words, as [`Move::label`] writes it and people do: "walk forward 0.5 m", "nod".
pub fn from_words(line: &str) -> Result<Move, String> {
    let low = line.to_lowercase();
    // "40cm" is two words, "2." at the front of a list is none.
    let mut words: Vec<String> = Vec::new();
    for w in low.split(|c: char| c.is_whitespace() || ",;:()*".contains(c)).map(|w| w.trim_matches('.')).filter(|w| w.chars().any(char::is_alphanumeric)) {
        match w.find(|c: char| !c.is_ascii_digit() && c != '.') {
            Some(n) if n > 0 => words.extend([w[..n].to_string(), w[n..].to_string()]),
            _ => words.push(w.into()),
        }
    }
    let numbered = words.len() > 1 && words[0].bytes().all(|b| b.is_ascii_digit());
    let words = &words[usize::from(numbered)..];
    let has = |any: &[&str]| words.iter().find(|w| any.contains(&w.as_str())).map(|w| w.as_str());
    let number = words.iter().enumerate().find_map(|(n, w)| Some((w.parse::<f64>().ok()?, words.get(n + 1).map_or("", |u| u.as_str()))));
    let mut args = json!({});
    let name = match words.first().map_or("", |w| w.as_str()) {
        "walk" | "step" => {
            args["direction"] = json!(has(&["forward", "forwards", "back", "backward", "backwards", "left", "right"]).map(|w| if w.starts_with("back") { "back" } else { w.trim_end_matches("s") }));
            args["metres"] = json!(number.map(|(v, unit)| if unit.starts_with("cm") || unit.starts_with("centi") { v / 100.0 } else { v }));
            "walk"
        }
        "turn" => {
            args["direction"] = json!(has(&["left", "right"]));
            args["degrees"] = json!(number.map(|n| n.0));
            "turn"
        }
        "look" => {
            args["direction"] = json!(has(&LOOKS));
            args["degrees"] = json!(number.map(|n| n.0));
            "look"
        }
        "nod" | "shake" => {
            args["kind"] = json!(words[0]);
            "gesture"
        }
        "return" => "return_to_start",
        _ => return Err(format!("\"{}\" is not a step. A step is one of: {LINES}", line.trim())),
    };
    read(name, &args).map_err(|r| format!("\"{}\": {}", line.trim(), r.measured))
}

const LINES: &str = "walk forward|back|left|right <0.05 to 2> m; turn left|right <5 to 360> degrees; look left|right|up|down (add <5 to 50> degrees only if the person said how far); look ahead; nod; shake the head; return to the start";

/// What a model has while it plans: nothing that moves the duck.
pub fn planning_tools() -> Vec<Tool> {
    let plan = Tool {
        name: "make_plan",
        about: "Put a plan on the screen for the person to look at, change and run. Nothing moves. It takes the place of the plan that is there.",
        params: json!({ "type": "object", "properties": { "steps": { "type": "string", "description": format!("All the steps in order, one on each line. Each line is one of: {LINES}") } }, "required": ["steps"] }),
    };
    std::iter::once(plan).chain(tools().into_iter().filter(|t| ["check_position", "remember"].contains(&t.name))).collect()
}

/// Do it, and measure what came of it.
pub fn run(duck: &SimRobot, m: &Move, cancel: &AtomicBool) -> Report {
    match m {
        Move::Walk { way, metres } => walk(duck, way, WALKS.iter().find(|w| w.0 == *way).unwrap().1, *metres, cancel),
        Move::Turn { degrees } => turn(duck, *degrees, cancel),
        Move::Look { way, degrees } => look(duck, way, *degrees, cancel),
        Move::Gesture { nod } => gesture(duck, *nod, cancel),
        Move::Home => home(duck, cancel),
        Move::Where => Report { skill: None, asked: m.label(), measured: place(duck), outcome: Outcome::Reached },
    }
}

/// "Standing 0.50 m in front of its start and 0.02 m to the left of it, facing 3 degrees to the left."
pub fn place(duck: &SimRobot) -> String {
    let s = duck.state();
    let (x, y) = (&s["position_from_start_m"]["forward"], &s["position_from_start_m"]["left"]);
    let (x, y, yaw) = (x.as_f64().unwrap_or(0.0), y.as_f64().unwrap_or(0.0), s["heading_from_start_rad"].as_f64().unwrap_or(0.0).to_degrees());
    let how = match s["status"].as_str().unwrap_or("") {
        "fallen" => "Fallen over",
        "stopped" => "Stopped by the person",
        "moving" => "Moving",
        _ => "Standing",
    };
    if x.hypot(y) < 0.05 && yaw.abs() < 5.0 {
        return format!("{how} at its start, facing the way it started.");
    }
    format!(
        "{how} {:.2} m {} its start and {:.2} m to the {} of it, facing {:.0} degrees to the {} of where it first faced.",
        x.abs(), if x < 0.0 { "behind" } else { "in front of" }, y.abs(), if y < 0.0 { "right" } else { "left" }, yaw.abs(), if yaw < 0.0 { "right" } else { "left" },
    )
}

fn outcome(end: End, good: bool) -> Outcome {
    match end {
        End::Fell => Outcome::Fell,
        End::Stopped | End::Cancelled => Outcome::Stopped,
        End::Done if good => Outcome::Reached,
        End::Done => Outcome::FellShort,
    }
}

fn moved(w: &Way) -> String {
    let way = |v: f64, plus: &str, minus: &str| format!("{:.2} m {}", v.abs(), if v < 0.0 { minus } else { plus });
    format!(
        "{}, {}, turned {:.0} degrees {}, in {:.1} s",
        way(w.forward, "forward", "back"), way(w.left, "left", "right"), w.turned.to_degrees().abs(), if w.turned < 0.0 { "right" } else { "left" }, w.seconds,
    )
}

/// Fast while far, slower when close. Never so slow that the duck stands still instead.
fn speed(left_to_go: f64, full: f64, slow: f64, brake: f64) -> f64 {
    (full * left_to_go / brake).clamp(slow, full)
}

fn walk(duck: &SimRobot, name: &str, dir: [f64; 2], metres: f64, cancel: &AtomicBool) -> Report {
    let asked = format!("walk {name} {metres:.2} m");
    let sideways = dir[0] == 0.0;
    let (full, slow) = if sideways { (0.28, 0.2) } else { (0.3, 0.15) };
    // Enough for a policy that walks at a fifth of the speed it is asked for.
    let limit = 4.0 + metres / 0.05;
    let r = duck.drive(limit, cancel, |w| {
        let along = w.forward * dir[0] + w.left * dir[1];
        let off = w.left * dir[0] - w.forward * dir[1];
        let to_go = metres - along;
        if to_go <= 0.02 {
            return None;
        }
        let v = speed(to_go, full, slow, 0.15);
        // Keep to the line and to the heading it set off in.
        let back = (-1.5 * off).clamp(-0.12, 0.12);
        let turn = (-2.0 * w.turned).clamp(-0.6, 0.6);
        Some([(v * dir[0] - back * dir[1]).clamp(-0.4, 0.4), (v * dir[1] + back * dir[0]).clamp(-0.3, 0.3), turn])
    });
    done(r, Some(format!("walk {name}")), asked, |w| {
        let along = w.forward * dir[0] + w.left * dir[1];
        (along - metres).abs() <= (0.1 * metres).max(0.06)
    })
}

fn turn(duck: &SimRobot, degrees: f64, cancel: &AtomicBool) -> Report {
    let side = side(degrees);
    let goal = degrees.to_radians();
    let r = duck.drive(4.0 + goal.abs() / 0.15, cancel, |w| {
        let to_go = (goal - w.turned) * goal.signum();
        (to_go > 0.05).then(|| [0.0, 0.0, goal.signum() * speed(to_go, 0.8, 0.65, 0.5)])
    });
    done(r, Some(format!("turn {side}")), format!("turn {side} {:.0} degrees", degrees.abs()), |w| (w.turned - goal).abs() <= 10f64.to_radians())
}

fn done(r: Result<(End, bool, Way), String>, skill: Option<String>, asked: String, good: impl Fn(&Way) -> bool) -> Report {
    match r {
        Err(why) => Report::refused(&asked, why),
        Ok((end, _, w)) => Report { skill, asked, measured: moved(&w), outcome: outcome(end, good(&w)) },
    }
}

/// Turn towards the start, walk there, and turn back to the first heading.
fn home(duck: &SimRobot, cancel: &AtomicBool) -> Report {
    let at = || {
        let s = duck.state();
        let g = |k: &Value| k.as_f64().unwrap_or(0.0);
        let p = &s["position_from_start_m"];
        (g(&p["forward"]), g(&p["left"]), g(&s["heading_from_start_rad"]))
    };
    let report = |outcome| Report { skill: Some("return to start".into()), asked: "return to the start".into(), measured: place(duck), outcome };
    let over = |r: &Report| matches!(r.outcome, Outcome::Fell | Outcome::Stopped | Outcome::Refused);
    // A few legs: a far way takes more than one walk, and it drifts while it turns.
    for _ in 0..5 {
        let (x, y, yaw) = at();
        let far = x.hypot(y);
        if far < 0.1 {
            break;
        }
        let a = (-y).atan2(-x) - yaw;
        let towards = a.sin().atan2(a.cos());
        if towards.abs() > 0.15 {
            let r = turn(duck, towards.to_degrees(), cancel);
            if over(&r) {
                return report(r.outcome);
            }
        }
        let r = walk(duck, "forward", [1.0, 0.0], far.min(FURTHEST), cancel);
        if over(&r) {
            return report(r.outcome);
        }
    }
    let yaw = at().2;
    if yaw.abs() > 0.1 {
        let r = turn(duck, -yaw.to_degrees(), cancel);
        if over(&r) {
            return report(r.outcome);
        }
    }
    let (x, y, yaw) = at();
    report(if x.hypot(y) < 0.15 && yaw.abs() < 15f64.to_radians() { Outcome::Reached } else { Outcome::FellShort })
}

/// How far the head is from where it rests, in degrees: yaw (left positive) and pitch (down positive).
fn head(duck: &SimRobot) -> (f64, f64) {
    let h = duck.head().unwrap_or_default();
    (h[2].to_degrees(), (h[0] + h[1]).to_degrees())
}

fn pose(duck: &SimRobot, yaw: f64, pitch: f64, seconds: f64, cancel: &AtomicBool) -> Result<End, String> {
    duck.pose_head([0.0, pitch.to_radians(), yaw.to_radians(), 0.0], seconds, cancel)
}

fn look(duck: &SimRobot, way: &'static str, d: f64, cancel: &AtomicBool) -> Report {
    let asked = Move::Look { way, degrees: d }.label();
    let (yaw, pitch) = match way {
        "left" => (d, 0.0),
        "right" => (-d, 0.0),
        "up" => (0.0, -d),
        "down" => (0.0, d),
        _ => (0.0, 0.0),
    };
    match pose(duck, yaw, pitch, 1.0, cancel) {
        Err(why) => Report::refused(&asked, why),
        Ok(end) => {
            let (y, p) = head(duck);
            let measured = format!("head {:.0} degrees {}, {:.0} degrees {}", y.abs(), if y < 0.0 { "right" } else { "left" }, p.abs(), if p < 0.0 { "up" } else { "down" });
            Report { skill: Some("look".into()), asked, measured, outcome: outcome(end, (y - yaw).abs() < 12.0 && (p - pitch).abs() < 12.0) }
        }
    }
}

fn gesture(duck: &SimRobot, nod: bool, cancel: &AtomicBool) -> Report {
    let asked = if nod { "nod" } else { "shake the head" };
    let (mut low, mut high) = (f64::MAX, f64::MIN);
    for to in [1.0, -1.0, 1.0, -1.0, 0.0] {
        let r = if nod { pose(duck, 0.0, 18.0 * to, 0.3, cancel) } else { pose(duck, 28.0 * to, 0.0, 0.3, cancel) };
        match r {
            Err(why) => return Report::refused(asked, why),
            Ok(End::Done) => {}
            Ok(end) => return Report { skill: Some("gesture".into()), asked: asked.into(), measured: "broke off".into(), outcome: outcome(end, false) },
        }
        let now = if nod { head(duck).1 } else { head(duck).0 };
        (low, high) = (low.min(now), high.max(now));
    }
    let want = if nod { 18.0 } else { 28.0 };
    Report { skill: Some("gesture".into()), asked: asked.into(), measured: format!("the head moved {:.0} degrees to and fro", high - low), outcome: outcome(End::Done, high - low > want) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_of_words_is_a_skill_and_back() {
        for m in [Move::Walk { way: "forward", metres: 0.5 }, Move::Walk { way: "back", metres: 1.25 }, Move::Walk { way: "left", metres: 0.05 }, Move::Turn { degrees: -90.0 }, Move::Look { way: "down", degrees: 20.0 }, Move::Look { way: "ahead", degrees: 25.0 }, Move::Gesture { nod: false }, Move::Gesture { nod: true }, Move::Home] {
            assert_eq!(from_words(&m.label()).unwrap(), m);
        }
        let same = |a: &str, b: &str| assert_eq!(from_words(a).unwrap().label(), b);
        same("3. Walk forwards 40cm", "walk forward 0.40 m");
        same("2) walk backward 1 metre.", "walk back 1.00 m");
        same("- turn right by 45°", "turn right 45 degrees");
        same("Look left", "look left 45 degrees");
        same("nod.", "nod");
        for (bad, why) in [("walk forward 50 m", "0.05 to 2"), ("walk forward", "must be a number"), ("walk 1 m", "direction"), ("jump", "is not a step"), ("stand up", "is not a step"), ("turn right -90 degrees", "5 to 360"), ("", "is not a step")] {
            assert!(from_words(bad).unwrap_err().contains(why), "{bad}: {:?}", from_words(bad));
        }
    }
}
