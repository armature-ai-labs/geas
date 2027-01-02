// SPDX-License-Identifier: Apache-2.0
//! How well a duck's own computer keeps up: step rate, late steps, heat and slow-downs over a few minutes.
//!
//! Reads the state the duck's Studio already sends to any open page (its /ws stream). It sends page heartbeats and
//! nothing else: no command, no change on the duck. What the duck does not report is listed, not guessed.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::watch;
use tokio::time::{interval, sleep_until, timeout, Instant};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::Message;

use crate::{clip, lock, now, save_json, Service};

/// Less than this says nothing.
const MIN_S: f64 = 30.0;
/// A pass needs this long: heat builds up over minutes.
const FULL_S: f64 = 300.0;
const MAX_MINUTES: f64 = 30.0;
/// The duck's Studio asks its control program for these numbers every 2 s.
const STALE_MS: f64 = 8000.0;
/// No fresh reading for this long: a gap.
const QUIET_S: f64 = 10.0;
/// And for this long: stop the check.
const GIVE_UP: Duration = Duration::from_secs(45);
/// How long to wait for the duck to answer or take a heartbeat.
const ANSWER: Duration = Duration::from_secs(5);
/// Where the duck's own Studio starts to warn.
const HOT_C: f64 = 80.0;
/// The duck's words for a policy in control, standing or stepping.
const POLICY_RUNS: [&str; 2] = ["policy", "walking"];
const NOT_REPORTED: [&str; 2] = ["how long reading sensors, thinking and moving the servos each take", "memory used"];

#[derive(Clone, Debug)]
pub struct Sample {
    pub t: f64,
    pub hz: f64,
    pub target: f64,
    pub missed: i64,
    pub c: Option<f64>,
    pub slowed: Option<bool>,
    pub posture: Option<String>,
}

/// Rounded to `n` decimals.
fn round(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

/// 18000 -> 18,000
fn thousands(n: i64) -> String {
    let d = n.to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// One reading from a Studio state message, or None when it carries no fresh loop numbers.
pub fn sample(state: &Value, t: f64) -> Option<Sample> {
    if state["t"] != "state" {
        return None;
    }
    let (health, control, cpu) = (&state["health_age_ms"], &state["loop"], &state["cpu"]);
    let (age, hz) = (health.as_f64()?, control["hz"].as_f64()?);
    let (target, missed) = (control["target"].as_f64()?, control["missed"].as_f64()?);
    if age > STALE_MS || target <= 0.0 || missed < 0.0 {
        return None;
    }
    Some(Sample {
        t: round(t, 2),
        hz,
        target,
        missed: missed as i64,
        c: cpu["c"].as_f64(),
        slowed: cpu["throttled"].as_bool(),
        posture: state["posture"].as_str().map(|p| clip(p, 40)),
    })
}

/// What a list of readings shows. Late steps are counted between readings, so a restart is not a jump.
#[derive(Clone, Debug)]
pub struct Summary {
    pub seconds: f64,
    pub gaps_s: f64,
    pub restarts: u32,
    readings: usize,
    target_hz: f64,
    hz: f64,
    lowest_hz: f64,
    pub steps: i64,
    pub late: i64,
    pub late_by_minute: Vec<i64>,
    start_c: Option<f64>,
    end_c: Option<f64>,
    max_c: Option<f64>,
    slowed_share: Option<f64>,
    policy_s: f64,
}

pub fn summarise(samples: &[Sample]) -> Option<Summary> {
    let [first, .., last] = samples else { return None };
    let (mut late, mut restarts) = (0, 0);
    let (mut covered, mut expected, mut policy, mut gaps) = (0.0, 0.0, 0.0, 0.0);
    let mut minutes: BTreeMap<i64, i64> = BTreeMap::new();
    let minute = |s: &Sample| (s.t / 60.0).floor() as i64;
    let ran = |s: &Sample| s.posture.as_deref().is_some_and(|p| POLICY_RUNS.contains(&p));
    for w in samples.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let dt = b.t - a.t;
        if dt <= 0.0 {
            continue;
        }
        if b.missed < a.missed {
            restarts += 1; // Its counter went back: the control program started again
            continue;
        }
        if dt > QUIET_S {
            gaps += dt; // The count is cumulative, but nobody watched: leave it out
            continue;
        }
        covered += dt;
        expected += dt * b.target;
        late += b.missed - a.missed;
        *minutes.entry(minute(b)).or_default() += b.missed - a.missed;
        if ran(a) && ran(b) {
            policy += dt;
        }
    }
    let temps: Vec<f64> = samples.iter().filter_map(|s| s.c).collect();
    let slowed: Vec<bool> = samples.iter().filter_map(|s| s.slowed).collect();
    Some(Summary {
        seconds: round(covered, 1),
        gaps_s: round(gaps, 1),
        restarts,
        readings: samples.len(),
        target_hz: last.target,
        hz: round(samples.iter().map(|s| s.hz).sum::<f64>() / samples.len() as f64, 2),
        lowest_hz: round(samples.iter().map(|s| s.hz).fold(first.hz, f64::min), 2),
        steps: expected.round_ties_even() as i64,
        late,
        late_by_minute: (0..=minute(last)).map(|m| minutes.get(&m).copied().unwrap_or(0)).collect(),
        start_c: temps.first().copied(),
        end_c: temps.last().copied(),
        max_c: temps.iter().copied().reduce(f64::max),
        slowed_share: (!slowed.is_empty()).then(|| round(slowed.iter().filter(|s| **s).count() as f64 / slowed.len() as f64, 3)),
        policy_s: round(policy, 1),
    })
}

impl Summary {
    fn json(&self) -> Value {
        json!({
            "seconds": self.seconds, "gaps_s": self.gaps_s, "restarts": self.restarts, "readings": self.readings,
            "target_hz": self.target_hz, "hz": self.hz, "lowest_hz": self.lowest_hz,
            "steps": self.steps, "late": self.late, "late_by_minute": self.late_by_minute,
            "start_c": self.start_c, "end_c": self.end_c, "max_c": self.max_c,
            "slowed_share": self.slowed_share, "policy_s": self.policy_s,
        })
    }
}

pub struct Verdict {
    /// keeps_up / so_far / no_policy / watch / too_slow / unknown
    pub level: &'static str,
    title: &'static str,
    /// The reasons, in plain words.
    why: Vec<String>,
}

pub fn verdict(s: Option<&Summary>) -> Verdict {
    let say = |level, title, why| Verdict { level, title, why };
    let Some(s) = s.filter(|s| s.seconds >= MIN_S) else {
        return say("unknown", "Not enough readings yet", vec![format!("Geas needs at least {MIN_S} seconds of readings from the duck.")]);
    };
    let late = if s.steps > 0 { s.late as f64 / s.steps as f64 } else { 0.0 };
    let (mut bad, mut watch) = (vec![], vec![]);
    if s.hz < 0.95 * s.target_hz {
        bad.push(format!("It makes {:.1} steps a second instead of {}.", s.hz, s.target_hz));
    } else if s.lowest_hz < 0.95 * s.target_hz {
        watch.push(format!("The rate dipped to {:.1} steps a second.", s.lowest_hz));
    }
    if late > 0.01 {
        bad.push(format!("{:.1}% of its steps took longer than their time slot.", 100.0 * late));
    } else if late > 0.001 {
        watch.push(format!("{} of {} steps took longer than their time slot.", s.late, thousands(s.steps)));
    }
    match (s.slowed_share, s.max_c) {
        (Some(share), _) if share > 0.0 => {
            bad.push(format!("The chip slowed itself down because of heat for {:.0}% of the check.", 100.0 * share));
        }
        (_, Some(c)) if c >= HOT_C => watch.push(format!("The chip reached {c:.0} °C. It slows itself down when it gets too hot.")),
        _ => {}
    }
    if s.restarts > 0 {
        watch.push("The duck's control program restarted during the check.".into());
    }
    if s.gaps_s > 0.1 * (s.seconds + s.gaps_s) {
        watch.push(format!("No readings for {:.0} s of the check. Is the Wi-Fi weak?", s.gaps_s));
    }
    if !bad.is_empty() {
        bad.append(&mut watch);
        say("too_slow", "The duck's computer does not keep up", bad)
    } else if !watch.is_empty() {
        say("watch", "It keeps up, with something to watch", watch)
    } else if s.policy_s < MIN_S {
        let why = format!("A policy ran for {:.0} s of this check. Check again with one running to be sure.", s.policy_s);
        say("no_policy", "Keeps up, but no policy was running", vec![why])
    } else if s.seconds < FULL_S {
        let why = "This was a short look, and heat builds up over minutes. Run the 10-minute check to be sure.";
        say("so_far", "Keeps up so far", vec![why.into()])
    } else {
        say("keeps_up", "Fast enough. Nothing to fit.", vec!["A smaller or faster model would not help this duck.".into()])
    }
}

/// A check as the page shows it and as it is kept, with its verdict.
pub fn report(samples: &[Sample], at: f64, minutes: f64) -> (Value, Verdict) {
    let s = summarise(samples);
    let v = verdict(s.as_ref());
    let r = json!({
        "at": at, "minutes": minutes, "summary": s.map(|s| s.json()),
        "verdict": { "level": v.level, "title": v.title, "why": v.why }, "not_reported": NOT_REPORTED,
        "samples": samples.iter().map(|x| json!([x.t, x.hz, x.missed, x.c])).collect::<Vec<_>>(),
    });
    (r, v)
}

/// Why there is no connection to a duck's Studio.
#[derive(Debug)]
pub enum No {
    /// It wants a password, or the sign-in ran out.
    Password,
    Other(String),
}

impl From<No> for String {
    fn from(n: No) -> String {
        match n {
            No::Password => "This duck has a password. Sign in on its Control tab first.".into(),
            No::Other(why) => why,
        }
    }
}

/// What the duck's Studio says about this visitor: its name, its version and the word that has to come with commands.
fn session(host: &str, port: u16, cookie: Option<&str>) -> Result<Value, No> {
    let config = ureq::Agent::config_builder().timeout_global(Some(ANSWER)).http_status_as_error(false).max_redirects(0).proxy(None).build();
    let mut ask = ureq::Agent::new_with_config(config).get(format!("http://{host}:{port}/api/session"));
    if let Some(c) = cookie {
        ask = ask.header("Cookie", c);
    }
    match ask.call() {
        Ok(mut r) => match r.status().as_u16() {
            200 => Ok(r.body_mut().with_config().limit(1 << 16).read_to_string().ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()),
            401 => Err(No::Password),
            status => Err(No::Other(format!("The duck's Studio answered with an error ({status})."))),
        },
        Err(ureq::Error::Io(e)) if crate::ducks::blocked(&e) => Err(No::Other(format!("{}.", crate::ducks::BLOCKED))),
        Err(_) => Err(No::Other(format!("Can't reach {host}."))),
    }
}

pub type Stream = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// What a page sends to keep the stream going. It is all that Geas sends.
fn heartbeat() -> Message {
    Message::text(json!({ "t": "hb", "route": "/geas", "visible": true, "pad_visible": false }).to_string())
}

/// Open the state stream of a duck's Studio, as its own page does.
pub async fn connect(host: &str, port: u16, cookie: Option<String>) -> Result<(Stream, Value), No> {
    let lost = || No::Other(format!("Can't reach {host}."));
    let (h, c) = (host.to_string(), cookie.clone());
    let who = tokio::task::spawn_blocking(move || session(&h, port, c.as_deref())).await.map_err(|_| lost())??;

    let mut ask = format!("ws://{host}:{port}/ws").into_client_request().map_err(|_| lost())?;
    // The duck's Studio only streams to its own pages.
    ask.headers_mut().insert("Origin", format!("http://{host}:{port}").parse().map_err(|_| lost())?);
    if let Some(c) = cookie {
        ask.headers_mut().insert("Cookie", c.parse().map_err(|_| lost())?);
    }
    let limits = WebSocketConfig::default().max_message_size(Some(1 << 22));
    let connect = tokio_tungstenite::connect_async_with_config(ask, Some(limits), true);
    let (ws, _) = timeout(ANSWER, connect).await.map_err(|_| lost())?.map_err(|_| lost())?;
    Ok((ws, who))
}

/// The duck's state, once. Just after it starts some numbers are still missing: wait a few seconds for them.
pub async fn look(host: &str, port: u16, cookie: Option<String>) -> Result<Value, String> {
    let (mut out, mut inp) = connect(host, port, cookie).await?.0.split();
    let until = Instant::now() + ANSWER;
    let mut state = None;
    let _ = timeout(ANSWER, out.send(heartbeat())).await;
    while let Ok(Some(Ok(m))) = tokio::time::timeout_at(until, inp.next()).await {
        let Message::Text(t) = m else { continue };
        let v: Value = serde_json::from_str(&t).unwrap_or_default();
        if v["t"] != "state" {
            continue;
        }
        let whole = v["robotd_ok"] == true && v["servos"]["online"].is_number() && v["battery"]["volts"].is_number() && v["imu"]["status"].is_string();
        state = Some(v);
        if whole {
            break;
        }
    }
    state.ok_or_else(|| "The duck did not send its state.".into())
}

/// Follow a duck's state for `length`. `Err` says why it stopped early.
async fn read(host: &str, port: u16, cookie: Option<String>, length: Duration, keep: impl Fn(Sample)) -> Result<(), String> {
    let (mut out, mut inp) = connect(host, port, cookie).await?.0.split();

    let start = Instant::now();
    let mut last: Option<Instant> = None;
    let mut beat = interval(Duration::from_secs(2));
    loop {
        let msg = tokio::select! {
            biased;
            () = sleep_until(start + length) => return Ok(()),
            () = sleep_until(last.unwrap_or(start) + GIVE_UP) => {
                return Err("The duck stopped reporting its step rate. Is its control program running?".into());
            }
            _ = beat.tick() => {
                let sent = timeout(ANSWER, out.send(heartbeat())).await;
                if !matches!(sent, Ok(Ok(()))) {
                    return Err("Lost the connection to the duck.".into());
                }
                continue;
            }
            m = inp.next() => m,
        };
        let text = match msg {
            Some(Ok(Message::Text(t))) => t,
            Some(Ok(Message::Close(_)) | Err(_)) | None => return Err("The duck closed the connection.".into()),
            Some(Ok(_)) => continue,
        };
        let at = Instant::now();
        // The state comes 10 times a second, the numbers in it change every 2 s: keep one a second.
        if last.is_some_and(|l| at - l < Duration::from_secs(1)) {
            continue;
        }
        let state: Value = serde_json::from_str(&text).unwrap_or_default();
        if let Some(x) = sample(&state, (at - start).as_secs_f64()) {
            last = Some(at);
            keep(x);
        }
    }
}

struct Run {
    samples: Mutex<Vec<Sample>>,
    t0: Instant,
    at: f64,
    minutes: f64,
    stop: watch::Sender<bool>,
    /// Closes when the check is over and its result is kept.
    over: watch::Receiver<()>,
}

/// One check at a time per duck; the last finished one is kept on this computer.
pub struct Checks {
    folder: PathBuf,
    port: u16,
    running: Mutex<HashMap<String, Arc<Run>>>,
}

impl Checks {
    pub fn new(folder: PathBuf, port: u16) -> Self {
        Self { folder, port, running: Mutex::default() }
    }

    fn path(&self, id: &str) -> PathBuf {
        self.folder.join(format!("{id}.json"))
    }

    fn last(&self, id: &str) -> Option<Value> {
        std::fs::read(self.path(id)).ok().and_then(|t| serde_json::from_slice(&t).ok()).filter(Value::is_object)
    }

    /// The running check, if any, and the last one.
    pub fn view(&self, id: &str) -> Value {
        let run = lock(&self.running).get(id).cloned();
        let live = run.map(|r| {
            let mut v = report(&lock(&r.samples), r.at, r.minutes).0;
            v["elapsed"] = round(r.t0.elapsed().as_secs_f64(), 1).into();
            v
        });
        json!({ "running": live, "last": self.last(id) })
    }

    /// Stop this duck's check and wait until what it read is kept. False: there was none.
    pub async fn stop(&self, id: &str) -> bool {
        let Some(run) = lock(&self.running).get(id).cloned() else { return false };
        run.stop.send_replace(true);
        let mut over = run.over.clone();
        while over.changed().await.is_ok() {}
        true
    }

    pub fn forget(&self, id: &str) {
        let _ = std::fs::remove_file(self.path(id));
    }

    /// A check that read nothing never replaces one that did.
    fn keep(&self, id: &str, r: Value, why: Option<&str>) -> Result<(), String> {
        let v = match self.last(id) {
            Some(mut last) if r["summary"].is_null() => {
                last["failed_since"] = why.into();
                last
            }
            _ => r,
        };
        std::fs::create_dir_all(&self.folder).map_err(|e| e.to_string())?;
        save_json(&self.path(id), &v)
    }
}

/// Takes the check off the list however it ends, so a duck can always be checked again.
struct Listed(Service, String);
impl Drop for Listed {
    fn drop(&mut self) {
        lock(&self.0 .0.checks.running).remove(&self.1);
    }
}

/// Start a check of this duck. It runs on its own; `Checks::view` shows how it goes.
pub fn start(s: &Service, duck: &Value, minutes: &Value) -> Result<(), String> {
    let text = |k: &str| duck[k].as_str().unwrap_or("").to_string();
    let (id, host, name) = (text("id"), text("host"), text("nickname"));
    let mut running = lock(&s.0.checks.running);
    if running.contains_key(&id) {
        return Err("A check is already running".into());
    }
    let minutes = minutes
        .as_f64()
        .filter(|m| (0.5..=MAX_MINUTES).contains(m))
        .ok_or_else(|| format!("Choose between half a minute and {MAX_MINUTES} minutes"))?;
    let (stop, mut stopped) = watch::channel(false);
    let (ending, over) = watch::channel(());
    let run = Arc::new(Run { samples: Mutex::default(), t0: Instant::now(), at: now(), minutes, stop, over });
    running.insert(id.clone(), run.clone());
    drop(running);
    let cookie = s.0.links.cookie(&id);
    let s = s.clone();
    tokio::spawn(async move {
        // Dropped last to first: off the list, then `stop` hears that it is over.
        let _ending = ending;
        let _listed = Listed(s.clone(), id.clone());
        let checks = &s.0.checks;
        let why = tokio::select! {
            r = read(&host, checks.port, cookie, Duration::from_secs_f64(minutes * 60.0), |x| lock(&run.samples).push(x)) => r.err(),
            _ = stopped.wait_for(|x| *x) => Some("Stopped before the end.".to_string()),
        };
        let (mut r, v) = report(&lock(&run.samples), run.at, minutes);
        r["stopped"] = why.clone().into();
        let mut line = format!("Computer check of {name}: {}", v.title);
        if let Some(w) = &why {
            line += &format!(" ({w})");
        }
        let good = ["keeps_up", "so_far", "no_policy"].contains(&v.level);
        s.log(&line, if good { "info" } else { "warn" }, &name, "check");
        if let Err(e) = checks.keep(&id, r, why.as_deref()) {
            s.log(&format!("The result of the computer check was not kept: {e}"), "error", &name, "check");
        }
    });
    Ok(())
}

#[cfg(test)]
#[path = "computer_tests.rs"]
mod tests;
