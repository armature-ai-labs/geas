// SPDX-License-Identifier: Apache-2.0
//! `geas mcp`: robots as tools for an AI agent, over the Model Context Protocol on stdin and stdout.
//! Simulated robots only (see sim.rs). Every command goes through the robot profile's limits.
//!
//! Speaks protocol 2026-07-28 (no handshake, version on every request) and the `initialize`
//! versions before it. Each tool call runs on its own thread, so a stop or a cancel is acted on while
//! a move is still running. stdout carries protocol messages only.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use geas_core::duck::Duck;
use geas_core::policy::Policy;
use geas_robot::{Accepts, Robot};
use serde_json::{json, Value};

use crate::sim::{Body, End, SimRobot, MAX_SECONDS};

const MODERN: &str = "2026-07-28";
const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";

const INSTRUCTIONS: &str = "Geas lets you operate robots. Every robot here is SIMULATED: nothing you do moves a real machine, \
and you should say so if the person seems to think otherwise. Before you first use a robot, call describe_robot and follow what it says. \
After each move, check the result before you decide on the next one. Requests outside a robot's limits are refused, not trimmed. \
If anyone says stop, call stop first and talk after. After a stop or a fall, call reset_simulation only if the person asks you to.";

/// What the duck needs, found when it is first used.
pub struct DuckFiles {
    pub robot_dir: PathBuf,
    pub params: PathBuf,
    pub servo: String,
    /// The standing pose of the policy's task.
    pub straight_legs: bool,
    pub policy: PathBuf,
}

struct Entry {
    robot: Robot,
    /// Started on first use. An error says why there is no simulation.
    sim: OnceLock<Result<Arc<SimRobot>, String>>,
}

pub struct Server {
    robots: Vec<Entry>,
    duck: Result<DuckFiles, String>,
    out: Mutex<Box<dyn Write + Send>>,
    legacy: AtomicBool,
    /// Running calls by request id, with the flag that cancels each.
    calls: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

/// A JSON-RPC error: code, message, data.
type RpcError = (i64, String, Option<Value>);

impl Server {
    pub fn new(robots: Vec<Robot>, duck: Result<DuckFiles, String>, out: Box<dyn Write + Send>) -> Arc<Self> {
        Arc::new(Self {
            robots: robots.into_iter().map(|robot| Entry { robot, sim: OnceLock::new() }).collect(),
            duck,
            out: Mutex::new(out),
            legacy: AtomicBool::new(false),
            calls: Mutex::new(HashMap::new()),
        })
    }

    /// Read messages until stdin closes, then end every running move and wait for the last answers.
    pub fn serve(self: &Arc<Self>, input: impl BufRead) {
        let mut running = Vec::new();
        for line in input.lines() {
            let Ok(line) = line else { break };
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<Value>(&line) {
                Ok(m) => running.extend(self.receive(m)),
                Err(e) => self.reply(Value::Null, Err((-32700, format!("not JSON: {e}"), None))),
            }
            running.retain(|t: &thread::JoinHandle<()>| !t.is_finished());
        }
        for cancel in self.calls.lock().unwrap().values() {
            cancel.store(true, Ordering::SeqCst);
        }
        for t in running {
            let _ = t.join();
        }
    }

    fn receive(self: &Arc<Self>, m: Value) -> Option<thread::JoinHandle<()>> {
        let params = m.get("params").cloned().unwrap_or(json!({}));
        let method = m["method"].as_str().unwrap_or("").to_string();
        let Some(id) = m.get("id").filter(|i| !i.is_null()).cloned() else {
            if method == "notifications/cancelled" {
                if let Some(c) = self.calls.lock().unwrap().get(&params["requestId"].to_string()) {
                    c.store(true, Ordering::SeqCst);
                }
            }
            return None;
        };
        if method != "tools/call" {
            let r = self.answer(&method, &params);
            self.reply(id, r);
            return None;
        }
        // Registered here, on the reading thread: a cancel on the next line must find it.
        let cancel = Arc::new(AtomicBool::new(false));
        self.calls.lock().unwrap().insert(id.to_string(), cancel.clone());
        let s = self.clone();
        Some(thread::spawn(move || {
            let r = s.version(&params).and_then(|modern| Ok(finish(s.call(&params, &cancel)?, modern)));
            s.calls.lock().unwrap().remove(&id.to_string());
            // The protocol asks for no answer to a cancelled request.
            if !cancel.load(Ordering::SeqCst) {
                s.reply(id, r);
            }
        }))
    }

    fn reply(&self, id: Value, r: Result<Value, RpcError>) {
        let m = match r {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message, data)) => {
                let mut e = json!({ "code": code, "message": message });
                if let Some(d) = data {
                    e["data"] = d;
                }
                json!({ "jsonrpc": "2.0", "id": id, "error": e })
            }
        };
        let mut o = self.out.lock().unwrap();
        // The client may be gone; the reading loop ends on its own then.
        let _ = writeln!(o, "{m}").and_then(|_| o.flush());
    }

    /// Whether this request is in the modern form (true) or belongs to an `initialize` session (false).
    fn version(&self, params: &Value) -> Result<bool, RpcError> {
        match params["_meta"][META_VERSION].as_str() {
            Some(MODERN) => Ok(true),
            Some(v) => Err((
                -32022,
                "Unsupported protocol version".into(),
                Some(json!({ "supported": supported(), "requested": v })),
            )),
            None if self.legacy.load(Ordering::SeqCst) => Ok(false),
            None => Err((-32602, format!("send initialize first, or _meta[\"{META_VERSION}\"] with every request"), None)),
        }
    }

    fn answer(&self, method: &str, params: &Value) -> Result<Value, RpcError> {
        if method == "initialize" {
            self.legacy.store(true, Ordering::SeqCst);
            let asked = params["protocolVersion"].as_str().unwrap_or("");
            let v = LEGACY.into_iter().find(|v| *v == asked).unwrap_or(LEGACY[0]);
            return Ok(json!({
                "protocolVersion": v, "capabilities": { "tools": {} }, "serverInfo": server_info(), "instructions": INSTRUCTIONS,
            }));
        }
        if method == "ping" {
            return Ok(json!({}));
        }
        let modern = self.version(params)?;
        let mut r = match method {
            "tools/list" => json!({ "tools": tools() }),
            "server/discover" => json!({
                "supportedVersions": supported(), "capabilities": { "tools": {} }, "instructions": INSTRUCTIONS,
            }),
            _ => return Err((-32601, format!("no method {method}"), None)),
        };
        if modern {
            (r["ttlMs"], r["cacheScope"]) = (json!(3_600_000), json!("public"));
        }
        Ok(finish(r, modern))
    }

    fn call(&self, params: &Value, cancel: &AtomicBool) -> Result<Value, RpcError> {
        let name = params["name"].as_str().unwrap_or("");
        let args = &params["arguments"];
        let r = match name {
            "list_robots" => Ok(self.list()),
            "describe_robot" => self.entry(args).map(|e| e.robot.brief()),
            "robot_state" => self.sim(args).map(|s| pretty(&s.state())),
            "send_commands" => self.moved(args, "commands", 2.0, |s, v, t| s.command(v, t, cancel)),
            "move_joints" => self.moved(args, "targets", 1.0, |s, v, t| s.move_joints(v, t, cancel)),
            "stop" => self.stop(args),
            "reset_simulation" => self.sim(args).and_then(|s| s.reset().map(|_| format!("The simulated {} is back at its start and ready.", s.robot.id))),
            _ => return Err((-32602, format!("no tool \"{name}\""), None)),
        };
        // A refusal is an ordinary result with isError, so the agent reads it and can correct itself.
        let (text, bad) = match r {
            Ok(t) => (t, false),
            Err(t) => (t, true),
        };
        Ok(json!({ "content": [{ "type": "text", "text": text }], "isError": bad }))
    }

    fn entry(&self, args: &Value) -> Result<&Entry, String> {
        let known = || self.robots.iter().map(|e| e.robot.id.as_str()).collect::<Vec<_>>().join(", ");
        let id = args["robot"].as_str().ok_or_else(|| format!("say which robot: {}", known()))?;
        self.robots.iter().find(|e| e.robot.id == id).ok_or_else(|| format!("no robot \"{id}\"; known: {}", known()))
    }

    fn sim(&self, args: &Value) -> Result<Arc<SimRobot>, String> {
        let e = self.entry(args)?;
        e.sim.get_or_init(|| self.start(&e.robot)).clone()
    }

    fn start(&self, r: &Robot) -> Result<Arc<SimRobot>, String> {
        let body = match r.control.accepts {
            Accepts::Joints => Body::Joints { at: r.joints.iter().map(|j| j.home).collect() },
            Accepts::Commands if r.id == "microduck" => {
                let f = self.duck.as_ref().map_err(|e| format!("no simulated microDuck: {e}"))?;
                let policy = Policy::load(&f.policy)?;
                Body::Duck(Box::new(Duck::new(&f.robot_dir, &f.params, &f.servo, f.straight_legs, policy)?))
            }
            Accepts::Commands => return Err(format!("there is no simulation for {}", r.id)),
        };
        Ok(SimRobot::start(r.clone(), body))
    }

    fn list(&self) -> String {
        let rows: Vec<Value> = self
            .robots
            .iter()
            .map(|e| {
                let status = match (e.sim.get(), &self.duck) {
                    (Some(Ok(s)), _) => s.status().to_string(),
                    (Some(Err(why)), _) => format!("unavailable: {why}"),
                    (None, Err(why)) if e.robot.id == "microduck" => format!("unavailable: {why}"),
                    (None, _) => "ready".into(),
                };
                let kind = match e.robot.id.as_str() {
                    "microduck" => "physics, with a trained walking policy",
                    _ => "joint motion only: no gravity, contact, objects or camera",
                };
                json!({ "robot": e.robot.id, "name": e.robot.name, "about": e.robot.about, "simulated": true, "simulation": kind, "status": status })
            })
            .collect();
        pretty(&json!(rows))
    }

    fn moved(
        &self,
        args: &Value,
        key: &str,
        default_seconds: f64,
        run: impl FnOnce(&SimRobot, &BTreeMap<String, f64>, f64) -> Result<(End, String), String>,
    ) -> Result<String, String> {
        let s = self.sim(args)?;
        let refused = |e: String| format!("Refused, nothing moved.\n{e}");
        let Some(map) = args[key].as_object() else { return Err(refused(format!("{key} must be an object of names and numbers"))) };
        let mut values = BTreeMap::new();
        for (k, v) in map {
            values.insert(k.clone(), v.as_f64().ok_or_else(|| refused(format!("{k} must be a number, not {v}")))?);
        }
        let seconds = match &args["seconds"] {
            Value::Null => default_seconds,
            v => v.as_f64().ok_or_else(|| refused(format!("seconds must be a number, not {v}")))?,
        };
        let (end, what) = run(&s, &values, seconds).map_err(refused)?;
        match end {
            End::Done => Ok(format!("Done (simulated). {what}")),
            End::Cancelled => Ok(format!("Cancelled. {what}")),
            End::Stopped => Err(format!("Stopped before it finished. {what}")),
            End::Fell => Err(format!("The simulated duck fell. {what} Tell the person.")),
        }
    }

    /// Stop one robot, or all of them. A robot whose simulation has not started is started first, so
    /// that the stop holds for it too.
    fn stop(&self, args: &Value) -> Result<String, String> {
        let which: Vec<&Entry> = if args["robot"].is_null() { self.robots.iter().collect() } else { vec![self.entry(args)?] };
        let mut done = Vec::new();
        // Running ones first: starting a simulation takes time.
        for e in which.iter().filter(|e| e.sim.get().is_some()).chain(which.iter().filter(|e| e.sim.get().is_none())) {
            if let Ok(s) = e.sim.get_or_init(|| self.start(&e.robot)) {
                s.stop();
                done.push(e.robot.id.as_str());
            }
        }
        Ok(format!("Stopped (simulated): {}. They refuse every move until the person asks for reset_simulation.", done.join(", ")))
    }
}

fn supported() -> Vec<&'static str> {
    std::iter::once(MODERN).chain(LEGACY).collect()
}

fn server_info() -> Value {
    json!({ "name": "geas", "title": "Geas robots (simulated)", "version": env!("CARGO_PKG_VERSION") })
}

/// The fields every result carries in the modern protocol.
fn finish(mut r: Value, modern: bool) -> Value {
    if modern {
        r["resultType"] = json!("complete");
        r["_meta"] = json!({ "io.modelcontextprotocol/serverInfo": server_info() });
    }
    r
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

fn tools() -> Value {
    let robot = json!({ "type": "string", "description": "Robot id from list_robots" });
    let seconds = |about: &str| json!({ "type": "number", "minimum": 0.1, "maximum": MAX_SECONDS, "description": about });
    let tool = |name: &str, about: &str, props: Value, required: &[&str], reads: bool| {
        json!({
            "name": name,
            "description": about,
            "inputSchema": { "type": "object", "properties": props, "required": required, "additionalProperties": false },
            "annotations": { "readOnlyHint": reads, "destructiveHint": false, "openWorldHint": false },
        })
    };
    json!([
        tool("list_robots", "List the robots, what each one is, and whether it is ready. All are simulated.", json!({}), &[], true),
        tool("describe_robot", "How to operate a robot: its guide, limits, commands, joints and safety rules. Read this before you first use the robot.",
            json!({ "robot": robot }), &["robot"], true),
        tool("robot_state", "Read a robot now: status, joint positions and, for the duck, where it is, its heading, speed and tilt.",
            json!({ "robot": robot }), &["robot"], true),
        tool("send_commands", "For a robot that takes commands, such as microduck. Walking speeds run for `seconds` and then go to zero, and speeds you do not name are zero. A head pose or beak opening holds, and poses you do not name stay as they are. Returns when the move is over and says how far the robot really went. Anything outside the limits is refused.",
            json!({
                "robot": robot,
                "commands": { "type": "object", "additionalProperties": { "type": "number" }, "description": "Command names and values, for example {\"forward\": 0.2, \"turn\": 0.5}" },
                "seconds": seconds("How long the speeds last. Default 2"),
            }), &["robot", "commands"], false),
        tool("move_joints", "For a robot that takes joint targets, such as so101. Moves the named joints to their targets together; the others stay where they are. Returns the positions reached. Anything outside the limits is refused.",
            json!({
                "robot": robot,
                "targets": { "type": "object", "additionalProperties": { "type": "number" }, "description": "Joint names and target angles in radians, for example {\"shoulder_pan\": 0.5}" },
                "seconds": seconds("How long the move should take. Default 1; longer if the speed limit needs it"),
            }), &["robot", "targets"], false),
        tool("stop", "Stop a robot at once, or every robot if you name none. Works while a move is running. The robot then refuses every move until it is reset.",
            json!({ "robot": robot }), &[], false),
        tool("reset_simulation", "Put a simulated robot back at its start and clear a stop or a fall. Only when the person asks for it.",
            json!({ "robot": robot }), &["robot"], false),
    ])
}

/// The walking checkpoint to use when nobody names one: the newest that someone packed for a duck
/// (`geas export --duck`), because that one was chosen; without any, the newest under `runs/`.
pub fn newest_walk(root: &Path, task_motor: impl Fn(&Path) -> Option<(String, String)>) -> Option<PathBuf> {
    let mut best: Option<((bool, std::time::SystemTime, u32), PathBuf)> = None;
    for f in std::fs::read_dir(root.join("runs")).ok()?.flatten().filter_map(|d| std::fs::read_dir(d.path()).ok()).flatten().flatten() {
        let path = f.path();
        let Some(n) = path.file_name().and_then(|n| n.to_str()?.strip_prefix("model_")?.strip_suffix(".npz")?.parse::<u32>().ok()) else { continue };
        // Early checkpoints cannot walk yet.
        let Ok(time) = f.metadata().and_then(|m| m.modified()) else { continue };
        let packed = std::fs::read_dir(path.parent().unwrap()).into_iter().flatten().flatten().any(|f| {
            let f = f.file_name().to_string_lossy().to_string();
            f.starts_with(&format!("model_{n}-")) && f.ends_with("-duck.zip")
        });
        let key = (packed, time, n);
        if n < 1000 || best.as_ref().is_some_and(|b| b.0 >= key) {
            continue;
        }
        if task_motor(&path).is_some_and(|(task, _)| crate::tasks::is_walk(&task)) {
            best = Some((key, path));
        }
    }
    best.map(|b| b.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::time::{Duration, Instant};

    struct Pipe(Sender<Value>, Vec<u8>);
    impl Write for Pipe {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.1.extend_from_slice(b);
            while let Some(n) = self.1.iter().position(|c| *c == b'\n') {
                let line: Vec<u8> = self.1.drain(..=n).collect();
                let _ = self.0.send(serde_json::from_slice(&line).expect("stdout must be one JSON message per line"));
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_walk_packed_for_a_duck_comes_before_a_newer_one() {
        let d = std::env::temp_dir().join(format!("geas-walk-{}", std::process::id()));
        let walk = |_: &Path| Some(("velocity".to_string(), "hd1910".to_string()));
        for (n, f) in ["a/model_2500.npz", "a/model_500.npz", "b/model_2000.npz"].iter().enumerate() {
            let f = d.join("runs").join(f);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            let f = std::fs::File::create(f).unwrap();
            f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1000 * (n as u64 + 1))).unwrap();
        }
        let pick = || newest_walk(&d, walk).unwrap().strip_prefix(d.join("runs")).unwrap().to_string_lossy().replace('\\', "/");
        assert_eq!(pick(), "b/model_2000.npz");
        std::fs::write(d.join("runs/a/model_2500-velocity-duck.zip"), "").unwrap();
        assert_eq!(pick(), "a/model_2500.npz");
        std::fs::remove_dir_all(d).unwrap();
    }

    fn server() -> (Arc<Server>, Receiver<Value>) {
        let (tx, rx) = channel();
        (Server::new(geas_robot::built_in(), Err("not in this test".into()), Box::new(Pipe(tx, Vec::new()))), rx)
    }
    fn next(rx: &Receiver<Value>) -> Value {
        rx.recv_timeout(Duration::from_secs(5)).expect("an answer within 5 s")
    }
    fn modern(id: u32, method: &str, mut params: Value) -> Value {
        params["_meta"] = json!({ META_VERSION: MODERN, "io.modelcontextprotocol/clientCapabilities": {} });
        json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
    }
    fn call(id: u32, tool: &str, args: Value) -> Value {
        modern(id, "tools/call", json!({ "name": tool, "arguments": args }))
    }
    fn text(m: &Value) -> (&str, bool) {
        (m["result"]["content"][0]["text"].as_str().unwrap(), m["result"]["isError"].as_bool().unwrap())
    }

    #[test]
    fn a_modern_client_needs_no_handshake() {
        let (s, rx) = server();
        s.receive(modern(1, "server/discover", json!({})));
        let d = next(&rx)["result"].clone();
        assert_eq!((&d["resultType"], &d["supportedVersions"][0]), (&json!("complete"), &json!(MODERN)));
        s.receive(modern(2, "tools/list", json!({})));
        let t = next(&rx)["result"].clone();
        assert_eq!((t["tools"].as_array().unwrap().len(), &t["cacheScope"]), (7, &json!("public")));
        s.receive(json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": { "_meta": { META_VERSION: "1900-01-01" } } }));
        let e = next(&rx)["error"].clone();
        assert_eq!((&e["code"], &e["data"]["requested"]), (&json!(-32022), &json!("1900-01-01")));
    }

    #[test]
    fn an_older_client_shakes_hands_first() {
        let (s, rx) = server();
        let list = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" });
        s.receive(list.clone());
        assert_eq!(next(&rx)["error"]["code"], -32602);
        s.receive(json!({ "jsonrpc": "2.0", "id": 2, "method": "initialize", "params": { "protocolVersion": "2025-06-18", "capabilities": {} } }));
        assert_eq!(next(&rx)["result"]["protocolVersion"], "2025-06-18");
        s.receive(list);
        assert!(next(&rx)["result"].get("resultType").is_none());
        s.receive(json!({ "jsonrpc": "2.0", "id": 3, "method": "prompts/list" }));
        assert_eq!(next(&rx)["error"]["code"], -32601);
    }

    #[test]
    fn moves_inside_the_limits_happen_and_others_are_refused_whole() {
        let (s, rx) = server();
        s.receive(call(1, "move_joints", json!({ "robot": "so101", "targets": { "elbow_flex": 0.5, "gripper": 9.0 } })));
        let m = next(&rx);
        assert!(text(&m).1 && text(&m).0.contains("gripper = 9 rad is outside -0.1745 to 1.7453"), "{m}");
        s.receive(call(2, "move_joints", json!({ "robot": "so101", "targets": { "elbow_flex": 0.5 }, "seconds": 0.2 })));
        let m = next(&rx);
        assert!(!text(&m).1 && text(&m).0.contains("elbow_flex 0.500"), "{m}");
        for (tool, args, want) in [
            ("move_joints", json!({ "robot": "so101", "targets": { "elbow_flex": "0.1" } }), "must be a number"),
            ("move_joints", json!({ "robot": "so101", "targets": { "elbow_flex": 0.1 }, "seconds": 60 }), "outside 0.1 to 10"),
            ("move_joints", json!({ "robot": "so101" }), "must be an object"),
            ("send_commands", json!({ "robot": "so101", "commands": { "forward": 0.1 } }), "no command \"forward\""),
            ("robot_state", json!({ "robot": "so102" }), "no robot \"so102\""),
            ("robot_state", json!({ "robot": "microduck" }), "not in this test"),
        ] {
            s.receive(call(3, tool, args));
            let m = next(&rx);
            assert!(text(&m).1 && text(&m).0.contains(want), "wanted {want:?} in {m}");
        }
        s.receive(call(4, "robot_state", json!({ "robot": "so101" })));
        assert!(text(&next(&rx)).0.contains("\"elbow_flex\": 0.5"));
    }

    #[test]
    fn a_long_way_takes_as_long_as_the_speed_limit_needs() {
        let (s, rx) = server();
        let t = Instant::now();
        s.receive(call(1, "move_joints", json!({ "robot": "so101", "targets": { "wrist_roll": 2.8 }, "seconds": 0.1 })));
        assert!(text(&next(&rx)).0.contains("wrist_roll 2.800"));
        assert!(t.elapsed() > Duration::from_secs_f64(2.8 / 2.76), "{:?}", t.elapsed());
    }

    #[test]
    fn stop_gets_through_during_a_move_and_latches() {
        let (s, rx) = server();
        s.receive(call(1, "move_joints", json!({ "robot": "so101", "targets": { "shoulder_pan": 1.9 }, "seconds": 10 })));
        thread::sleep(Duration::from_millis(300));
        let t = Instant::now();
        s.receive(call(2, "stop", json!({})));
        let (a, b) = (next(&rx), next(&rx));
        assert!(t.elapsed() < Duration::from_millis(200), "{:?}", t.elapsed());
        let moved = if a["id"] == 1 { &a } else { &b };
        assert!(text(moved).1 && text(moved).0.starts_with("Stopped before it finished"), "{moved}");
        s.receive(call(3, "move_joints", json!({ "robot": "so101", "targets": { "gripper": 0.1 } })));
        assert!(text(&next(&rx)).0.contains("Refused, nothing moved.\nstopped"));
        s.receive(call(4, "reset_simulation", json!({ "robot": "so101" })));
        assert!(!text(&next(&rx)).1);
        s.receive(call(5, "move_joints", json!({ "robot": "so101", "targets": { "gripper": 0.1 }, "seconds": 0.1 })));
        assert!(!text(&next(&rx)).1);
    }

    #[test]
    fn a_stop_before_first_use_holds_too() {
        let (s, rx) = server();
        s.receive(call(1, "stop", json!({})));
        next(&rx);
        s.receive(call(2, "move_joints", json!({ "robot": "so101", "targets": { "gripper": 0.1 } })));
        assert!(text(&next(&rx)).0.contains("stopped"));
    }

    #[test]
    fn cancel_ends_the_move_without_an_answer_and_the_robot_holds() {
        let (s, rx) = server();
        let h = s.receive(call(1, "move_joints", json!({ "robot": "so101", "targets": { "shoulder_pan": 1.9 }, "seconds": 10 }))).unwrap();
        thread::sleep(Duration::from_millis(200));
        s.receive(json!({ "jsonrpc": "2.0", "method": "notifications/cancelled", "params": { "requestId": 1 } }));
        h.join().unwrap();
        s.receive(call(2, "robot_state", json!({ "robot": "so101" })));
        let m = next(&rx);
        assert_eq!(m["id"], 2);
        let st: Value = serde_json::from_str(text(&m).0).unwrap();
        let pan = st["joints_rad"]["shoulder_pan"].as_f64().unwrap();
        assert!(st["status"] == "ready" && pan > 0.0 && pan < 0.3, "{st}");
    }

    #[test]
    fn closing_stdin_ends_a_running_move() {
        let (s, _rx) = server();
        let line = call(1, "move_joints", json!({ "robot": "so101", "targets": { "shoulder_pan": 1.9 }, "seconds": 10 })).to_string();
        let t = Instant::now();
        s.serve(std::io::Cursor::new(format!("{line}\nnot json\n")));
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    }
}
