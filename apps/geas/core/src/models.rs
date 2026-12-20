//! Models: which AI model handles a robot request, where it runs, and why.
//!
//! Uses the routing core of [Commutator](https://github.com/armature-ai-labs/geas/tree/main/commutator) (Armature's open-source AI
//! gateway for robots, Apache-2.0) as a library, from the same repo (`commutator/`, by path). [`COMMUTATOR_REV`]
//! is the Commutator commit the in-repo copy started from. The app adds what only it knows:
//! - each Studio hardware kind's robot type ([`embodiment_for`]), and robot families Commutator's default config
//!   doesn't list yet;
//! - Studio's stop state: while anything is stopped, every route goes to `safety-controller`;
//! - which cloud providers have an API key on this computer (the keys stay in the system keychain; the router
//!   only learns which providers have one);
//! - a per-user config file, falling back to Commutator's built-in config if that file is missing or broken.

use std::path::{Path, PathBuf};

use commutator_router::config::DEFAULT_CONFIG_YAML;
use commutator_router::{RobotRequest, RouteResult, Router, RouterConfig, TaskResult};
use serde::Serialize;
use serde_json::{json, Value};

/// The Commutator commit this build uses (see Cargo.toml).
pub const COMMUTATOR_REV: &str = "f6ce558";
pub const COMMUTATOR_VERSION: &str = "0.0.1";

/// Studio hardware kind to Commutator robot type (`embodiment`). None for a kind Studio doesn't know.
pub fn embodiment_for(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "microduck" => "microduck", // a small biped: no family yet, so only general-purpose models serve it
        "so101" => "so101",
        "piper_7dof" => "piper",
        "hiwonder_so101" => "hiwonder_so101",
        "so102" => "so102",
        "i2rt_yam" => "i2rt_yam",
        _ => return None,
    })
}

/// Robot families for Studio's kinds that Commutator's default config doesn't list (yet). A user config that
/// already lists one keeps its own value.
const STUDIO_FAMILIES: &[(&str, &str)] = &[("hiwonder_so101", "arm"), ("so102", "arm"), ("i2rt_yam", "bimanual")];

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConfigSource {
    BuiltIn,
    File { path: PathBuf },
}

pub struct Models {
    router: Router,
    config: RouterConfig,
    pub source: ConfigSource,
    /// Why the user's config file wasn't used, when it exists but couldn't be read.
    pub config_error: Option<String>,
}

/// Where Studio keeps its files: the same folder as the local service (ARMATURE_STUDIO_DATA overrides).
pub fn data_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("ARMATURE_STUDIO_DATA") {
        return PathBuf::from(p);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/Armature Studio")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| home.join("AppData/Roaming")).join("Armature Studio")
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/share")).join("armature-studio")
    }
}

/// The user's routing config, if they made one: `<data>/commutator/router.yaml`.
pub fn user_config_path() -> PathBuf {
    data_dir().join("commutator").join("router.yaml")
}

fn with_studio_families(mut config: RouterConfig) -> RouterConfig {
    for (robot, family) in STUDIO_FAMILIES {
        config.embodiment_families.entry(robot.to_string()).or_insert_with(|| family.to_string());
    }
    config
}

impl Models {
    /// Commutator's built-in config.
    pub fn built_in() -> Self {
        let config = with_studio_families(RouterConfig::from_yaml_str(DEFAULT_CONFIG_YAML).expect("Commutator's built-in config is valid"));
        let router = Router::new(config.clone()).expect("Commutator's built-in config is valid");
        Self { router, config, source: ConfigSource::BuiltIn, config_error: None }
    }

    /// The config at `path` if it exists and is valid; otherwise the built-in one (with the reason in
    /// `config_error` when the file exists but is broken).
    pub fn load(path: &Path) -> Self {
        if !path.is_file() {
            return Self::built_in();
        }
        let loaded = RouterConfig::load(path).map_err(|e| e.to_string()).and_then(|c| {
            let c = with_studio_families(c);
            Router::new(c.clone()).map(|r| (r, c)).map_err(|e| e.to_string())
        });
        match loaded {
            Ok((router, config)) => Self { router, config, source: ConfigSource::File { path: path.into() }, config_error: None },
            Err(e) => Self { config_error: Some(format!("{}: {e}", path.display())), ..Self::built_in() },
        }
    }

    /// Check a config file without using it. Ok(model count) or the error, in Commutator's words.
    pub fn check(path: &Path) -> Result<usize, String> {
        let config = RouterConfig::load(path).map_err(|e| e.to_string())?;
        let n = config.models.len();
        Router::new(with_studio_families(config)).map(|_| n).map_err(|e| e.to_string())
    }

    /// Write Commutator's built-in config to `path` (for the user to edit), unless a file is already there.
    pub fn write_default(path: &Path) -> std::io::Result<bool> {
        if path.exists() {
            return Ok(false);
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, DEFAULT_CONFIG_YAML)?;
        Ok(true)
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// Turn what the Models page sends into a Commutator request. `kind` sets the robot type; `stopped` (Studio's
    /// stop state) forces the e-stop; `keyed` lists the providers with an API key on this computer.
    pub fn request(&self, mut body: Value, kind: Option<&str>, stopped: bool, keyed: &[String]) -> Result<RobotRequest, String> {
        let obj = body.as_object_mut().ok_or("The request must be a JSON object")?;
        if let Some(robot) = kind.and_then(embodiment_for) {
            obj.insert("embodiment".into(), json!(robot));
        }
        if stopped {
            obj.insert("estop".into(), json!(true));
        }
        obj.insert("providers".into(), json!(keyed));
        let req: RobotRequest = serde_json::from_value(body).map_err(|e| format!("Invalid request: {e}"))?;
        if req.instruction.trim().is_empty() && !req.estop {
            return Err("Type an instruction for the robot".into());
        }
        Ok(req)
    }

    pub fn route(&self, req: &RobotRequest) -> RouteResult {
        self.router.route(req)
    }

    pub fn task(&self, req: &RobotRequest) -> TaskResult {
        self.router.route_task(req)
    }

    /// Everything the Models page lists: the models, providers (and whether each has a key), decisions, robot
    /// families, and where the config came from.
    pub fn overview(&self, has_key: impl Fn(&str) -> bool) -> Value {
        let c = &self.config;
        let models: Vec<Value> = c
            .models
            .values()
            .map(|m| {
                json!({
                    "name": m.name, "role": m.role, "kind": m.kind, "location": m.location,
                    "p50_latency_ms": m.p50_latency_ms, "max_hz": m.max_hz, "quality": m.quality,
                    "cost_per_1k": m.cost_per_1k, "embodiments": m.embodiments, "requires": m.requires,
                    "safety_tier": m.safety_tier, "provider": m.provider, "base_url": m.base_url,
                    "description": m.description,
                })
            })
            .collect();
        let providers: Vec<Value> = c
            .providers
            .values()
            .map(|p| json!({ "name": p.name, "label": p.label, "console_url": p.console_url, "has_key": has_key(&p.name) }))
            .collect();
        let decisions: Vec<Value> =
            c.decisions.iter().map(|d| json!({ "name": d.name, "priority": d.priority, "algorithm": d.algorithm })).collect();
        let robots: Vec<Value> = ["microduck", "so101", "piper_7dof", "hiwonder_so101", "so102", "i2rt_yam"]
            .iter()
            .map(|k| {
                let e = embodiment_for(k).unwrap_or(k);
                json!({ "kind": k, "embodiment": e, "family": c.embodiment_families.get(e) })
            })
            .collect();
        json!({
            "commutator": { "version": COMMUTATOR_VERSION, "rev": COMMUTATOR_REV, "repo": "https://github.com/armature-ai-labs/geas/tree/main/commutator" },
            "config": { "source": self.source, "user_path": user_config_path(), "error": self.config_error },
            "models": models, "providers": providers, "decisions": decisions, "robots": robots,
        })
    }
}

/// A one-line summary of a route for the log.
pub fn summary(req: &RobotRequest, r: &RouteResult) -> String {
    let what = if req.instruction.is_empty() { "(no instruction)".to_string() } else { format!("\"{}\"", req.instruction.chars().take(80).collect::<String>()) };
    format!(
        "{what} on {} -> {} ({}, {}, ~{:.0} ms){}",
        req.embodiment.as_deref().unwrap_or("any robot"),
        r.model,
        r.decision,
        r.location,
        r.est_latency_ms,
        if req.estop { ", stop is on" } else { "" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(m: &Models, body: Value, kind: Option<&str>, stopped: bool, keyed: &[&str]) -> RouteResult {
        let keyed: Vec<String> = keyed.iter().map(|s| s.to_string()).collect();
        m.route(&m.request(body, kind, stopped, &keyed).unwrap())
    }

    #[test]
    fn a_pick_on_an_so101_goes_to_a_manipulation_policy() {
        let m = Models::built_in();
        let r = route(&m, json!({"instruction": "pick up the red cup", "observations": ["rgb", "proprio"], "control_hz": 30}), Some("so101"), false, &[]);
        assert_eq!(r.decision, "realtime_manipulation");
        assert_ne!(r.model, "safety-controller");
        assert_eq!(r.fallbacks.last().map(String::as_str), Some("safety-controller"));
    }

    #[test]
    fn studio_stop_sends_everything_to_the_safety_controller() {
        let m = Models::built_in();
        let r = route(&m, json!({"instruction": "pick up the red cup", "control_hz": 30}), Some("so101"), true, &[]);
        assert_eq!(r.model, "safety-controller");
        assert_eq!(r.decision, "emergency_stop");
    }

    #[test]
    fn cloud_models_need_a_key_on_this_computer() {
        let m = Models::built_in();
        let body = json!({"instruction": "plan how to tidy the whole kitchen, step by step"});
        let without = route(&m, body.clone(), Some("so101"), false, &[]);
        assert!(without.rejected.iter().any(|(model, why)| model.starts_with("anthropic/") && !why.is_empty()));
        let with = route(&m, body, Some("so101"), false, &["anthropic"]);
        assert!(!with.rejected.contains_key("anthropic/claude-sonnet-5-5"));
    }

    #[test]
    fn studio_kinds_get_robot_types_and_families() {
        let m = Models::built_in();
        let o = m.overview(|_| false);
        let fam = |k: &str| o["robots"].as_array().unwrap().iter().find(|r| r["kind"] == k).unwrap()["family"].clone();
        assert_eq!(fam("so101"), json!("arm"));
        assert_eq!(fam("piper_7dof"), json!("arm"));
        assert_eq!(fam("i2rt_yam"), json!("bimanual"));
        assert_eq!(fam("microduck"), Value::Null);
        // A microDuck gets no arm policy: the act-so101 policy is rejected for it.
        let r = route(&m, json!({"instruction": "pick up the red cup", "control_hz": 30}), Some("microduck"), false, &[]);
        assert!(r.rejected.contains_key("act-so101"));
    }

    #[test]
    fn a_broken_user_config_falls_back_to_the_built_in_one() {
        let dir = std::env::temp_dir().join(format!("armature-models-{}", std::process::id()));
        let path = dir.join("router.yaml");
        assert!(Models::write_default(&path).unwrap());
        assert!(!Models::write_default(&path).unwrap()); // never overwrites
        assert!(matches!(Models::load(&path).source, ConfigSource::File { .. }));
        assert!(Models::check(&path).unwrap() > 10);
        std::fs::write(&path, "models: [this is not a model list").unwrap();
        let m = Models::load(&path);
        assert!(matches!(m.source, ConfigSource::BuiltIn));
        assert!(m.config_error.is_some());
        assert!(Models::check(&path).is_err());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn an_empty_instruction_is_refused_unless_stopping() {
        let m = Models::built_in();
        assert!(m.request(json!({"instruction": "  "}), Some("so101"), false, &[]).is_err());
        assert!(m.request(json!({"instruction": ""}), Some("so101"), true, &[]).is_ok());
    }
}
