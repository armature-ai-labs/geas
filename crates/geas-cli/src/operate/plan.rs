// SPDX-License-Identifier: Apache-2.0
//! A plan: skills in order, on the screen before anything moves. A model can write one, a person can write or change
//! it, and either way every step is checked against the skills' limits first. Running one needs no model: Geas does
//! a step, measures it, and stops at the first that does not work out.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::skills::{self, Outcome, Report};

const MOST: usize = 30;
const LONGEST_NAME: usize = 60;
/// How often a model may plan the rest anew after a step that did not work out.
pub const NEW_WAYS: usize = 2;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub skill: String,
    #[serde(default, rename = "with")]
    pub args: Value,
}

impl Step {
    /// As the skill understands it, with what was left out filled in. An error says what is wrong.
    pub fn checked(skill: &str, args: &Value) -> Result<Self, String> {
        let m = skills::read(skill, args).map_err(|r| r.measured)?;
        if matches!(m, skills::Move::Where) {
            return Err("reading the position is not a step of a plan".into());
        }
        Ok(Self::of(&m))
    }
    pub fn of(m: &skills::Move) -> Self {
        Self { skill: m.skill().into(), args: m.args() }
    }
    pub fn label(&self) -> String {
        skills::read(&self.skill, &self.args).map_or_else(|r| r.asked, |m| m.label())
    }
}

/// A saved plan, as it is on disk.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Saved {
    pub name: String,
    pub robot: String,
    pub steps: Vec<Step>,
}

impl Saved {
    pub fn read(f: &Path) -> Result<Self, String> {
        let wrong = |e: String| format!("{}: {e}", f.display());
        let s: Self = serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| wrong(e.to_string()))?).map_err(|e| wrong(e.to_string()))?;
        if s.robot != "microduck" {
            return Err(wrong(format!("this plan is for {}, not for a microDuck", s.robot)));
        }
        Ok(Self { steps: check(&s.steps).map_err(wrong)?, ..s })
    }
}

/// All of them possible, or the first that is not.
pub fn check(steps: &[Step]) -> Result<Vec<Step>, String> {
    if steps.len() > MOST {
        return Err(format!("a plan has at most {MOST} steps"));
    }
    steps.iter().enumerate().map(|(n, s)| Step::checked(&s.skill, &s.args).map_err(|e| format!("step {}: {e}", n + 1))).collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum State {
    /// Nothing has been done yet.
    #[default]
    Draft,
    Running,
    /// Ended at a step that did not work out, or by the person.
    Stopped,
    Done,
}

/// The plan on the screen.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub name: String,
    /// What the person asked for, if a model wrote it.
    pub request: String,
    pub steps: Vec<Step>,
    /// What came of each step so far.
    pub reports: Vec<Option<Report>>,
    pub state: State,
    /// The step it is at, or stopped at.
    pub at: usize,
    /// How often the rest was planned anew.
    pub new_ways: usize,
}

impl Plan {
    pub fn new(name: &str, request: &str, steps: Vec<Step>) -> Self {
        let mut name = name.split_whitespace().collect::<Vec<_>>().join(" ");
        if name.chars().count() > LONGEST_NAME {
            name = name.chars().take(LONGEST_NAME - 1).collect::<String>().trim_end().to_string() + "…";
        }
        Self { name, request: request.into(), reports: vec![None; steps.len()], steps, ..Self::default() }
    }

    pub fn to_value(&self) -> Value {
        let steps: Vec<Value> = self
            .steps
            .iter()
            .zip(&self.reports)
            .enumerate()
            .map(|(n, (s, r))| json!({ "skill": s.skill, "with": s.args, "label": s.label(), "report": r.as_ref().map(|r| r.to_value()), "going": self.state == State::Running && n == self.at }))
            .collect();
        let state = match self.state {
            State::Draft => "draft",
            State::Running => "running",
            State::Stopped => "stopped",
            State::Done => "done",
        };
        json!({ "name": self.name, "steps": steps, "state": state, "at": self.at, "new_ways_left": NEW_WAYS.saturating_sub(self.new_ways) })
    }

    /// "1. walk forward 0.50 m; 2. nod", with what was measured where something was.
    pub fn in_words(&self) -> String {
        let line = |(n, (s, r)): (usize, (&Step, &Option<Report>))| match r {
            None => format!("{}. {}", n + 1, s.label()),
            Some(r) => format!("{}. {}: {} ({})", n + 1, s.label(), r.outcome.word(), r.measured),
        };
        self.steps.iter().zip(&self.reports).enumerate().map(line).collect::<Vec<_>>().join("; ")
    }

    /// How it ended, for the person.
    pub fn ending(&self) -> String {
        let n = self.at + 1;
        match (self.state, self.reports.get(self.at).and_then(|r| r.as_ref())) {
            (State::Done, _) => {
                let skipped = self.reports.iter().filter(|r| !r.as_ref().is_some_and(|r| r.outcome == Outcome::Reached)).count();
                let all = self.steps.len();
                match skipped {
                    0 if all == 1 => "The plan is done: its one step worked.".into(),
                    0 => format!("The plan is done: all {all} steps worked."),
                    _ => format!("The plan is at its end: {} of {all} steps worked.", all - skipped),
                }
            }
            (_, Some(r)) if r.outcome == Outcome::Stopped => format!("Stopped at step {n}, {}.", r.asked),
            (_, Some(r)) => format!("The plan stopped at step {n}, {}: {}. Measured: {}.", r.asked, r.outcome.word(), r.measured.trim_end_matches('.')),
            _ => format!("Stopped before step {n}."),
        }
    }
}

/// Plans kept on disk, one file each.
pub struct Shelf(pub Option<PathBuf>);

impl Shelf {
    /// Id (the file's name) and the plan's name. Files that cannot be read are told apart, not hidden.
    pub fn list(&self) -> (Vec<(String, String)>, Vec<String>) {
        let (mut good, mut bad) = (Vec::new(), Vec::new());
        for f in self.0.iter().filter_map(|d| std::fs::read_dir(d).ok()).flatten().flatten().map(|f| f.path()).filter(|f| f.extension().is_some_and(|x| x == "json")) {
            match Saved::read(&f) {
                Ok(s) => good.push((f.file_stem().unwrap_or_default().to_string_lossy().to_string(), s.name)),
                Err(e) => bad.push(e),
            }
        }
        good.sort_by_key(|x| x.1.to_lowercase());
        bad.sort();
        (good, bad)
    }

    fn file(&self, id: &str) -> Result<PathBuf, String> {
        // Only a name that is really there: an id comes from a page.
        let d = self.0.as_ref().ok_or("plans are not kept here")?;
        std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).find(|f| f.extension().is_some_and(|x| x == "json") && f.file_stem().is_some_and(|s| s == id)).ok_or_else(|| "that plan is not there any more".into())
    }

    pub fn open(&self, id: &str) -> Result<Saved, String> {
        Saved::read(&self.file(id)?)
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        let f = self.file(id)?;
        std::fs::remove_file(&f).map_err(|e| format!("{}: {e}", f.display()))
    }

    /// A plan of the same name is replaced.
    pub fn save(&self, p: &Plan) -> Result<(), String> {
        if p.name.is_empty() || p.steps.is_empty() {
            return Err("a plan needs a name and at least one step to be saved".into());
        }
        let d = self.0.as_ref().ok_or("plans are not kept here")?;
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        let id = match self.list().0.into_iter().find(|x| x.1 == p.name) {
            Some((id, _)) => id,
            None => {
                let word: String = p.name.to_lowercase().split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join("-").chars().take(40).collect();
                let word = if word.is_empty() { "plan".to_string() } else { word };
                (1..).map(|n| if n == 1 { word.clone() } else { format!("{word}-{n}") }).find(|w| !d.join(format!("{w}.json")).exists()).unwrap()
            }
        };
        let (to, new) = (d.join(format!("{id}.json")), d.join(format!("{id}.new")));
        let s = Saved { name: p.name.clone(), robot: "microduck".into(), steps: p.steps.clone() };
        std::fs::write(&new, serde_json::to_string_pretty(&s).unwrap_or_default() + "\n").and_then(|_| std::fs::rename(&new, &to)).map_err(|e| format!("could not save {}: {e}", to.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(skill: &str, args: Value) -> Step {
        Step { skill: skill.into(), args }
    }

    #[test]
    fn a_plan_is_checked_before_anything_moves() {
        let ok = check(&[step("walk", json!({ "direction": "Forward", "metres": "0.5" })), step("look", json!({ "direction": "left" })), step("return_to_start", Value::Null)]).unwrap();
        // What was left out is filled in, so that the person sees it and can change it.
        assert_eq!((ok[0].args.clone(), ok[1].args.clone()), (json!({ "direction": "forward", "metres": 0.5 }), json!({ "direction": "left", "degrees": 45.0 })));
        assert_eq!(ok.iter().map(|s| s.label()).collect::<Vec<_>>(), ["walk forward 0.50 m", "look left 45 degrees", "return to the start"]);
        let no = |s: Step| check(&[ok[0].clone(), s]).unwrap_err();
        assert_eq!(no(step("walk", json!({ "direction": "forward", "metres": 50 }))), "step 2: one walk is 0.05 to 2 metres");
        assert!(no(step("stand_up", json!({}))).contains("no skill") && no(step("remember", json!({ "note": "x" }))).contains("no skill"));
        assert!(no(step("check_position", json!({}))).contains("not a step"));
        assert!(check(&vec![ok[0].clone(); 31]).is_err());
    }

    #[test]
    fn saved_plans_come_back_and_a_file_changed_by_hand_cannot_pass_a_limit() {
        let d = std::env::temp_dir().join(format!("geas-plans-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let s = Shelf(Some(d.clone()));
        let walk = |m: f64| vec![Step::checked("walk", &json!({ "direction": "back", "metres": m })).unwrap()];
        s.save(&Plan::new("Morning  round", "", walk(0.5))).unwrap();
        s.save(&Plan::new("Morning round", "", walk(0.7))).unwrap();
        s.save(&Plan::new("आगे चलो", "", walk(0.2))).unwrap();
        s.save(&Plan::new("Morning round!", "", walk(0.3))).unwrap();
        assert_eq!(s.list().0.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["morning-round", "morning-round-2", "plan"]);
        assert_eq!(s.open("morning-round").unwrap().steps[0].args["metres"], 0.7);
        assert!(s.open("../plan").is_err() && s.save(&Plan::new(" ", "", walk(0.2))).is_err());
        let f = d.join("morning-round.json");
        std::fs::write(&f, std::fs::read_to_string(&f).unwrap().replace("0.7", "70")).unwrap();
        assert!(s.open("morning-round").unwrap_err().contains("0.05 to 2 metres"));
        assert_eq!((s.list().0.len(), s.list().1.len()), (2, 1));
        s.delete("plan").unwrap();
        assert!(s.delete("plan").is_err());
        std::fs::remove_dir_all(d).unwrap();
    }
}
