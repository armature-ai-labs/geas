// SPDX-License-Identifier: Apache-2.0
//! SO-101 arms: found on USB by the adapter's serial number, one worker thread per arm reading its six joints,
//! and stopped by Stop all (torque off on every arm, here in Rust before the service is told).
//!
//! Nicknames and roles (leader or follower) are kept per adapter serial number in the app's data folder, so an arm
//! keeps its name whichever port it lands on. `GEAS_SIM_ARMS=2` adds two simulated arms (a leader and a follower)
//! for trying the app with no arm plugged in.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use armature_core::feetech::{Bus, FakeBus, Servos};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// SO-101 servo ids, base to gripper.
pub const JOINTS: [(u8, &str); 6] = [
    (1, "shoulder_pan"), (2, "shoulder_lift"), (3, "elbow_flex"), (4, "wrist_flex"), (5, "wrist_roll"), (6, "gripper"),
];
const IDS: [u8; 6] = [1, 2, 3, 4, 5, 6];
const BAUD: u32 = 1_000_000;
/// Joint readings per second for each arm.
const READ_HZ: f64 = 50.0;

/// A serial port as a Feetech bus.
pub struct SerialBus(Box<dyn serialport::SerialPort>);

impl Bus for SerialBus {
    fn send(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        // Anything left over from an earlier reply would be read as this one's.
        let _ = self.0.clear(serialport::ClearBuffer::Input);
        self.0.write_all(bytes)?;
        self.0.flush()
    }

    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> std::io::Result<usize> {
        self.0.set_timeout(timeout.max(Duration::from_millis(1)))?;
        match self.0.read(buf) {
            Ok(n) => Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => Ok(0),
            Err(e) => Err(e),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Saved {
    #[serde(default)]
    pub nickname: String,
    #[serde(default)]
    pub role: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ArmState {
    /// The adapter's USB serial number (or `sim-…`): what the arm is known by.
    pub id: String,
    pub port: String,
    pub nickname: String,
    pub role: Option<String>,
    pub sim: bool,
    pub connected: bool,
    pub torque: bool,
    /// Present position of each joint in ticks (0..4095), base to gripper; null when a servo did not answer.
    pub joints: Vec<Option<u16>>,
    pub hz: f64,
    pub error: Option<String>,
    pub updated: f64,
}

enum Cmd {
    Torque(bool, Sender<Result<(), String>>),
    Goals(Vec<(u8, u16)>),
    Quit,
}

struct Handle {
    state: Arc<Mutex<ArmState>>,
    tx: Sender<Cmd>,
}

pub struct Arms {
    arms: Mutex<BTreeMap<String, Handle>>,
    latched: Arc<AtomicBool>,
    file: PathBuf,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn worker<B: Bus + 'static>(mut servos: Servos<B>, state: Arc<Mutex<ArmState>>, rx: Receiver<Cmd>, latched: Arc<AtomicBool>) {
    let period = Duration::from_secs_f64(1.0 / READ_HZ);
    let mut last = Instant::now();
    loop {
        let start = Instant::now();
        loop {
            match rx.try_recv() {
                Ok(Cmd::Torque(on, reply)) => {
                    let r = if on && latched.load(Ordering::SeqCst) {
                        Err("Stop all is on: reset it before turning torque on".to_string())
                    } else {
                        servos.set_torque(&IDS, on).map_err(|e| e.to_string())
                    };
                    if r.is_ok() {
                        state.lock().unwrap().torque = on;
                    }
                    let _ = reply.send(r);
                }
                Ok(Cmd::Goals(goals)) => {
                    if !latched.load(Ordering::SeqCst) && state.lock().unwrap().torque {
                        let _ = servos.goals(&goals, 0);
                    }
                }
                Ok(Cmd::Quit) | Err(mpsc::TryRecvError::Disconnected) => {
                    let _ = servos.set_torque(&IDS, false);
                    return;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        let read = servos.positions(&IDS);
        {
            let mut s = state.lock().unwrap();
            match read {
                Ok(j) => {
                    s.connected = j.iter().any(|x| x.is_some());
                    s.error = if j.iter().all(|x| x.is_some()) { None } else {
                        let missing: Vec<&str> = JOINTS.iter().zip(&j).filter(|(_, v)| v.is_none()).map(|((_, n), _)| *n).collect();
                        Some(format!("no answer from {}", missing.join(", ")))
                    };
                    s.joints = j;
                }
                Err(e) => {
                    s.connected = false;
                    s.error = Some(e.to_string());
                }
            }
            let dt = last.elapsed().as_secs_f64();
            s.hz = if dt > 0.0 { (0.8 * s.hz + 0.2 / dt * 1.0).min(1000.0) } else { s.hz };
            s.updated = now();
            last = Instant::now();
            if s.error.as_deref().is_some_and(|e| e.contains("serial port")) {
                return; // Unplugged: the next scan finds it again.
            }
        }
        if let Some(rest) = period.checked_sub(start.elapsed()) {
            std::thread::sleep(rest);
        }
    }
}

impl Arms {
    pub fn new(data_dir: PathBuf) -> Self {
        let a = Self { arms: Mutex::new(BTreeMap::new()), latched: Arc::new(AtomicBool::new(false)), file: data_dir.join("arms.json") };
        let n: usize = std::env::var("GEAS_SIM_ARMS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for i in 0..n.min(8) {
            let id = format!("sim-{}", i + 1);
            let mut bus = FakeBus::new(&IDS);
            for (k, id) in IDS.iter().enumerate() {
                bus.set_position(*id, 1800 + 100 * k as u16);
            }
            a.start(id, "simulated".into(), true, Servos::new(bus), if i % 2 == 0 { "leader" } else { "follower" });
        }
        a
    }

    fn saved(&self) -> BTreeMap<String, Saved> {
        std::fs::read_to_string(&self.file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    fn save(&self, id: &str, f: impl FnOnce(&mut Saved)) -> Result<Saved, String> {
        let mut all = self.saved();
        let e = all.entry(id.to_string()).or_default();
        f(e);
        let out = e.clone();
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::write(&self.file, serde_json::to_string_pretty(&all).unwrap()).map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn start<B: Bus + 'static>(&self, id: String, port: String, sim: bool, servos: Servos<B>, default_role: &str) {
        let saved = self.saved().remove(&id).unwrap_or_default();
        let n = self.arms.lock().unwrap().len() + 1;
        let state = Arc::new(Mutex::new(ArmState {
            nickname: if saved.nickname.is_empty() { format!("Arm {n}") } else { saved.nickname },
            role: saved.role.or_else(|| (!default_role.is_empty()).then(|| default_role.to_string())),
            id: id.clone(), port, sim, connected: false, torque: false, joints: vec![None; 6], hz: 0.0, error: None, updated: 0.0,
        }));
        let (tx, rx) = mpsc::channel();
        let (st, latched) = (state.clone(), self.latched.clone());
        std::thread::Builder::new().name(format!("arm-{id}")).spawn(move || worker(servos, st, rx, latched)).ok();
        self.arms.lock().unwrap().insert(id, Handle { state, tx });
    }

    /// Look for arms on USB serial ports not already in use, and start a worker for each that answers as an SO-101.
    pub fn scan(&self) -> Vec<Value> {
        let mut found = Vec::new();
        // Workers whose port went away have ended: forget them so the arm can be found again.
        self.arms.lock().unwrap().retain(|_, h| {
            let s = h.state.lock().unwrap();
            s.sim || !(s.error.as_deref().is_some_and(|e| e.contains("serial port")))
        });
        let ports = serialport::available_ports().unwrap_or_default();
        for p in ports {
            let serialport::SerialPortType::UsbPort(usb) = &p.port_type else { continue };
            // On macOS each device shows as /dev/tty.* and /dev/cu.*; the cu.* one does not wait for carrier detect.
            if cfg!(target_os = "macos") && p.port_name.starts_with("/dev/tty.") {
                continue;
            }
            let id = usb.serial_number.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| p.port_name.clone());
            if self.arms.lock().unwrap().contains_key(&id) {
                continue;
            }
            let Ok(port) = serialport::new(&p.port_name, BAUD).timeout(Duration::from_millis(20)).open() else {
                found.push(json!({ "port": p.port_name, "id": id, "result": "could not open (in use by another program?)" }));
                continue;
            };
            let mut servos = Servos::new(SerialBus(port));
            let answering = IDS.iter().filter(|i| servos.ping(**i).unwrap_or(false)).count();
            if answering >= 4 {
                self.start(id.clone(), p.port_name.clone(), false, servos, "");
                found.push(json!({ "port": p.port_name, "id": id, "result": format!("SO-101, {answering} of 6 servos answer") }));
            } else {
                found.push(json!({ "port": p.port_name, "id": id, "result": format!("not an SO-101 ({answering} servos answer at 1 Mbps)"),
                                   "vid": usb.vid, "pid": usb.pid, "product": usb.product }));
            }
        }
        found
    }

    pub fn list(&self) -> Vec<ArmState> {
        self.arms.lock().unwrap().values().map(|h| h.state.lock().unwrap().clone()).collect()
    }

    fn handle_tx(&self, id: &str) -> Result<Sender<Cmd>, String> {
        self.arms.lock().unwrap().get(id).map(|h| h.tx.clone()).ok_or_else(|| format!("no arm {id}"))
    }

    pub fn torque(&self, id: &str, on: bool) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        self.handle_tx(id)?.send(Cmd::Torque(on, tx)).map_err(|_| "the arm's worker has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(2)).map_err(|_| "the arm did not answer in time".to_string())?
    }

    pub fn goals(&self, id: &str, goals: Vec<(u8, u16)>) -> Result<(), String> {
        self.handle_tx(id)?.send(Cmd::Goals(goals)).map_err(|_| "the arm's worker has stopped".to_string())
    }

    pub fn rename(&self, id: &str, nickname: &str) -> Result<(), String> {
        let n = nickname.trim();
        if n.is_empty() || n.chars().count() > 40 {
            return Err("A nickname is 1 to 40 characters".into());
        }
        self.save(id, |s| s.nickname = n.to_string())?;
        if let Some(h) = self.arms.lock().unwrap().get(id) {
            h.state.lock().unwrap().nickname = n.to_string();
        }
        Ok(())
    }

    pub fn set_role(&self, id: &str, role: Option<String>) -> Result<(), String> {
        if role.as_deref().is_some_and(|r| r != "leader" && r != "follower") {
            return Err("A role is leader or follower".into());
        }
        self.save(id, |s| s.role = role.clone())?;
        if let Some(h) = self.arms.lock().unwrap().get(id) {
            h.state.lock().unwrap().role = role;
        }
        Ok(())
    }

    /// Stop all: latch, then torque off on every arm at once. Results in the shape the service's stop log takes.
    pub fn stop_all(&self) -> Vec<Value> {
        self.latched.store(true, Ordering::SeqCst);
        let handles: Vec<(String, String, Sender<Cmd>)> = self.arms.lock().unwrap().iter()
            .map(|(id, h)| (id.clone(), h.state.lock().unwrap().nickname.clone(), h.tx.clone())).collect();
        let waits: Vec<_> = handles.into_iter().map(|(id, name, tx)| {
            let (rtx, rrx) = mpsc::channel();
            let sent = tx.send(Cmd::Torque(false, rtx)).is_ok();
            (id, name, sent, rrx)
        }).collect();
        waits.into_iter().map(|(id, name, sent, rrx)| {
            let r = if !sent { Err("worker stopped".to_string()) } else {
                rrx.recv_timeout(Duration::from_secs(2)).unwrap_or_else(|_| Err("no answer in 2 s".into()))
            };
            json!({ "id": format!("arm-{id}"), "name": name, "ok": r.is_ok(),
                    "result": r.map(|_| "torque off".to_string()).unwrap_or_else(|e| e) })
        }).collect()
    }

    /// Stop all was reset: torque may come back on (by a button that says so; nothing turns on by itself).
    pub fn release(&self) {
        self.latched.store(false, Ordering::SeqCst);
    }

    pub fn latched(&self) -> bool {
        self.latched.load(Ordering::SeqCst)
    }

    pub fn shutdown(&self) {
        for h in self.arms.lock().unwrap().values() {
            let _ = h.tx.send(Cmd::Quit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sim_arms(n: usize) -> (Arms, PathBuf) {
        let dir = std::env::temp_dir().join(format!("geas-arms-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::env::set_var("GEAS_SIM_ARMS", n.to_string());
        let a = Arms::new(dir.clone());
        std::env::remove_var("GEAS_SIM_ARMS");
        (a, dir)
    }

    #[test]
    fn simulated_arms_read_stop_and_keep_names() {
        let (arms, dir) = sim_arms(2);
        std::thread::sleep(Duration::from_millis(150));
        let l = arms.list();
        assert_eq!(l.len(), 2);
        assert!(l.iter().all(|a| a.connected && a.joints.iter().all(|j| j.is_some())));
        assert_eq!(l[0].role.as_deref(), Some("leader"));
        arms.torque("sim-2", true).unwrap();
        arms.goals("sim-2", vec![(1, 3000)]).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(arms.list()[1].joints[0], Some(3000));
        // Stop all: torque off everywhere, and no torque until released.
        let r = arms.stop_all();
        assert!(r.iter().all(|x| x["ok"] == true));
        assert!(!arms.list()[1].torque);
        assert!(arms.torque("sim-2", true).is_err());
        arms.release();
        arms.torque("sim-2", true).unwrap();
        // Nicknames are kept by id.
        arms.rename("sim-1", "Lab leader A").unwrap();
        let saved: BTreeMap<String, Saved> = serde_json::from_str(&std::fs::read_to_string(dir.join("arms.json")).unwrap()).unwrap();
        assert_eq!(saved["sim-1"].nickname, "Lab leader A");
        assert!(arms.rename("sim-1", " ").is_err());
        assert!(arms.set_role("sim-1", Some("boss".into())).is_err());
        arms.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
