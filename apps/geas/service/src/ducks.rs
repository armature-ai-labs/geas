// SPDX-License-Identifier: Apache-2.0
//! microDucks this computer knows. Each duck runs its own Studio on port 8000; we keep its address and nickname.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

use crate::{clip, now, save_json};

pub const PORT: u16 = 8000;

/// A host name or an IPv4 address, nothing else.
pub fn valid_host(host: &str) -> bool {
    (1..=253).contains(&host.len())
        && !host.starts_with(['-', '.'])
        && host.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
}

pub struct Ducks {
    path: PathBuf,
    pub items: Vec<Value>,
}

fn nickname(given: &str) -> Option<String> {
    let n = clip(given.trim(), 40);
    (!n.is_empty()).then_some(n)
}

impl Ducks {
    pub fn load(path: PathBuf) -> Self {
        let saved = std::fs::read(&path).ok().and_then(|t| serde_json::from_slice::<Value>(&t).ok());
        let items = saved.and_then(|v| v["ducks"].as_array().cloned()).unwrap_or_default();
        Self { path, items: items.into_iter().filter(|d| d["id"].is_string() && d["host"].is_string()).collect() }
    }

    fn save(&self) -> Result<(), String> {
        save_json(&self.path, &json!({ "ducks": self.items }))
    }

    pub fn get(&self, id: &str) -> Option<&Value> {
        self.items.iter().find(|d| d["id"] == id)
    }

    /// The duck, and whether it is new. The same address is the same duck.
    pub fn add(&mut self, host: &str, name: Option<&str>) -> Result<(Value, bool), String> {
        let host = host.trim().to_lowercase();
        if !valid_host(&host) {
            return Err("That is not a valid duck address".into());
        }
        let name = name.and_then(nickname);
        if let Some(i) = self.items.iter().position(|d| d["host"] == host.as_str()) {
            if let Some(n) = name {
                self.items[i]["nickname"] = n.into();
                self.save()?;
            }
            return Ok((self.items[i].clone(), false));
        }
        let mut id = [0u8; 6];
        getrandom::getrandom(&mut id).map_err(|e| e.to_string())?;
        let id: String = id.iter().map(|b| format!("{b:02x}")).collect();
        let d = json!({ "id": id, "kind": "microduck", "host": host, "nickname": name.unwrap_or_else(|| "microDuck".into()), "added": now() });
        self.items.push(d.clone());
        self.save()?;
        Ok((d, true))
    }

    pub fn rename(&mut self, id: &str, name: &str) -> Option<Result<Value, String>> {
        let i = self.items.iter().position(|d| d["id"] == id)?;
        if let Some(n) = nickname(name) {
            self.items[i]["nickname"] = n.into();
        }
        Some(self.save().map(|()| self.items[i].clone()))
    }

    pub fn remove(&mut self, id: &str) -> Result<Option<Value>, String> {
        let Some(i) = self.items.iter().position(|d| d["id"] == id) else { return Ok(None) };
        let d = self.items.remove(i);
        self.save().map(|()| Some(d))
    }
}

/// Ask host:8000 whether it is the duck's Studio. Reads only; never signs in or changes anything.
pub fn probe(host: &str, timeout: Duration) -> Value {
    if !valid_host(host) {
        return json!({ "ok": false, "why": "Not a valid address" });
    }
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .max_redirects(0)
        .proxy(None)
        .build();
    let page = ureq::Agent::new_with_config(config)
        .get(format!("http://{host}:{PORT}/api/session"))
        .header("Accept", "application/json")
        .call()
        .and_then(|mut r| Ok((r.status().as_u16(), r.body_mut().with_config().limit(1 << 20).read_to_string()?)));
    match page {
        Ok((status, text)) if status < 500 && ["\"csrf\"", "\"has_password\"", "\"duck\""].iter().any(|k| text.contains(k)) => {
            let d: Value = serde_json::from_str(&text).unwrap_or_default();
            let yes = |k: &str| d[k].as_bool() == Some(true);
            json!({ "ok": true, "url": format!("http://{host}:{PORT}/"), "duck": d["duck"],
                    "version": d["version"].as_str(), "signed_in": yes("authenticated") || yes("ok") })
        }
        Ok(_) => json!({ "ok": false, "why": format!("{host}:{PORT} answered, but not as Armature Studio") }),
        Err(ureq::Error::HostNotFound) => json!({ "ok": false, "why": format!("Can't find {host} on this network") }),
        Err(ureq::Error::Timeout(_)) => slow(host, timeout),
        Err(ureq::Error::Io(e)) if blocked(&e) => json!({ "ok": false, "blocked": true, "why": BLOCKED }),
        // The system's own "no such name" arrives as a plain input and output error on some platforms.
        Err(ureq::Error::Io(e)) if e.to_string().contains("lookup address") => {
            json!({ "ok": false, "why": format!("Can't find {host} on this network") })
        }
        Err(e) => json!({ "ok": false, "why": format!("No answer from {host}:{PORT} ({})", clip(&e.to_string(), 120)) }),
    }
}

/// macOS keeps an app off the local network until the person allows it, and then says "no route to host".
pub fn blocked(e: &std::io::Error) -> bool {
    cfg!(target_os = "macos") && e.raw_os_error() == Some(65)
}

pub const BLOCKED: &str = "macOS does not let Geas use your local network, or the duck has just left it. \
    Open System Settings, Privacy & Security, Local Network, and turn on Geas";

pub fn slow(host: &str, timeout: Duration) -> Value {
    json!({ "ok": false, "why": format!("{host} did not answer within {} s", timeout.as_secs_f64()) })
}

pub fn file(data: &Path) -> PathBuf {
    data.join("ducks.json")
}
