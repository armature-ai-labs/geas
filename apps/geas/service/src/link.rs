// SPDX-License-Identifier: Apache-2.0
//! Geas's own connection to a duck, so that the duck's screens are part of Geas: its live state, E-STOP, standing,
//! walking, and which walk it uses.
//!
//! The program that decides stays on the duck (its Studio and robotd). Geas asks; the duck checks and refuses. Four
//! rules keep a lost connection from becoming a moving duck:
//! - Driving is sent again 10 times a second, and only while the page keeps asking. 0.3 s without the page: stop. If
//!   Geas or the Wi-Fi goes, the duck's own control program stops the walk by itself after half a second.
//! - E-STOP goes before everything else. Without a receipt in 0.4 s it also goes over a new connection.
//! - Standing and walking need the guard that runs on the duck itself (guard.rs). It has to agree to each move.
//! - "Sent" is never shown as "stopped": the duck reads its 15 servos back, and Geas waits for that.
//!
//! A password is passed on once and not kept. The sign-in it gives lives in memory until Geas closes.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio::time::{interval, sleep, timeout, Instant};
use tokio_tungstenite::tungstenite::Message;

use crate::computer::{connect, No, Stream};
use crate::guard::{self, Guard};
use crate::{clip, lock, Service};

/// The page asks for the picture several times a second; without it for this long nobody is looking.
const LOOKING: Duration = Duration::from_secs(3);
/// The page repeats a held direction 10 times a second. After this long without it, the duck stops.
const HELD: Duration = Duration::from_millis(300);
/// The duck sends its state 10 times a second, or a heartbeat every second.
const SILENT: Duration = Duration::from_secs(4);
const SEND: Duration = Duration::from_secs(2);
const AGAIN: Duration = Duration::from_secs(2);
/// Standing up and starting to walk are confirmed by the duck in a few seconds.
const DONE: Duration = Duration::from_secs(12);
/// No receipt for an E-STOP after this long: send it over a new connection too.
const SECOND_WAY: Duration = Duration::from_millis(400);
/// How long the duck's Studio itself waits for its servos to confirm.
const CONFIRM: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 9 });
/// A slow walk in m/s and a slow turn in rad/s.
const PACE: f64 = 0.1;
const TURN: f64 = 0.4;
/// From balancing to the first step, and from the last step to standing still.
const SETTLE: Duration = Duration::from_millis(1000);
const HALT: Duration = Duration::from_millis(700);
/// The longest move in seconds. The guard holds to it too.
const LONGEST: f64 = 20.0;
/// The duck's Studio takes packages up to this size.
pub const LARGEST: usize = 64 << 20;

const CUT: &str = "If the duck is still powered up, hold it and cut its power.";

type Answer = oneshot::Sender<Result<Value, String>>;

struct Ask {
    args: Value,
    answer: Answer,
}

enum Waiting {
    Ask(Answer, Instant),
    Stop(Answer),
    Drive,
}

#[derive(Clone, Copy)]
struct Held {
    forward: f64,
    left: f64,
    turn: f64,
    at: Instant,
}

#[derive(Default)]
struct Shown {
    /// connecting, password, on, lost
    phase: &'static str,
    why: Option<String>,
    /// It was connected once, so a stop has to try even when the connection is gone.
    was_on: bool,
    csrf: String,
    state: Value,
    state_at: Option<Instant>,
    pad: Value,
    drive_why: Option<String>,
    moving: bool,
}

pub struct Link {
    id: String,
    host: String,
    port: u16,
    asks: mpsc::UnboundedSender<Ask>,
    stops: mpsc::UnboundedSender<Answer>,
    shown: Mutex<Shown>,
    held: Mutex<Option<Held>>,
    /// Until when somebody is looking: a page, or a stop that waits for its confirmation.
    looking: Mutex<Instant>,
    again: Notify,
    over: watch::Sender<bool>,
    pub guard: Guard,
    /// Counts the moves asked for, so that an older one ends when something else is pressed.
    moves: AtomicU64,
}

/// The ducks Geas is connected to, and the sign-ins it holds.
pub struct Links {
    port: u16,
    runtime: std::sync::OnceLock<Handle>,
    items: Mutex<HashMap<String, Arc<Link>>>,
    cookies: Mutex<HashMap<String, String>>,
}

impl Links {
    pub fn new(port: u16) -> Self {
        Self { port, runtime: std::sync::OnceLock::new(), items: Mutex::default(), cookies: Mutex::default() }
    }

    /// Stops come from the app's own thread and run here.
    pub fn runs_on(&self, h: Handle) {
        let _ = self.runtime.set(h);
    }

    pub fn cookie(&self, id: &str) -> Option<String> {
        lock(&self.cookies).get(id).cloned()
    }

    pub fn get(&self, id: &str) -> Option<Arc<Link>> {
        lock(&self.items).get(id).cloned()
    }

    /// Ducks a stop has to reach.
    pub fn connected(&self) -> Vec<Arc<Link>> {
        lock(&self.items).values().filter(|l| lock(&l.shown).was_on).cloned().collect()
    }

    pub fn close(&self, id: &str) -> bool {
        let link = lock(&self.items).remove(id);
        link.inspect(|l| {
            l.over.send_replace(true);
        })
        .is_some()
    }

    pub fn forget(&self, id: &str) {
        self.close(id);
        lock(&self.cookies).remove(id);
    }
}

/// Connect to this duck and stay connected until `close`. Nothing moves. Already connected: nothing changes.
pub fn open(s: &Service, duck: &Value) -> Arc<Link> {
    let text = |k: &str| duck[k].as_str().unwrap_or("").to_string();
    let (id, host) = (text("id"), text("host"));
    let links = &s.0.links;
    let mut items = lock(&links.items);
    if let Some(l) = items.get(&id) {
        l.look(LOOKING);
        return l.clone();
    }
    let ((asks, ask_in), (stops, stop_in)) = (mpsc::unbounded_channel(), mpsc::unbounded_channel());
    let link = Arc::new(Link {
        id: id.clone(),
        host,
        port: links.port,
        asks,
        stops,
        shown: Mutex::new(Shown { phase: "connecting", ..Shown::default() }),
        held: Mutex::default(),
        looking: Mutex::new(Instant::now() + LOOKING),
        again: Notify::new(),
        over: watch::channel(false).0,
        guard: Guard::default(),
        moves: AtomicU64::new(0),
    });
    items.insert(id, link.clone());
    drop(items);
    let (s, l) = (s.clone(), link.clone());
    tokio::spawn(async move {
        let mut over = l.over.subscribe();
        tokio::select! {
            () = keep(&s, &l, ask_in, stop_in) => {}
            // A duck with a password is watched only after the right one.
            () = guard::keep(&s, &l.guard, || s.duck_name(&l.id), &l.host, || lock(&l.shown).phase == "on") => {}
            _ = over.wait_for(|x| *x) => {}
        }
    });
    link
}

/// Connect, follow, and connect again when it breaks.
async fn keep(s: &Service, l: &Link, mut asks: mpsc::UnboundedReceiver<Ask>, mut stops: mpsc::UnboundedReceiver<Answer>) {
    loop {
        let (phase, why) = match connect(&l.host, l.port, s.0.links.cookie(&l.id)).await {
            Ok((ws, who)) => {
                {
                    let mut x = lock(&l.shown);
                    (x.phase, x.why, x.was_on) = ("on", None, true);
                    x.csrf = who["csrf"].as_str().unwrap_or("").into();
                }
                s.log(&format!("Connected to {}", s.duck_name(&l.id)), "info", &s.duck_name(&l.id), "duck");
                // The app counts what it can stop.
                s.tell(json!({ "type": "estop", "estop": s.estop() }));
                let why = l.follow(ws, &mut asks, &mut stops).await;
                s.log(&format!("Lost the connection to {}: {why}", s.duck_name(&l.id)), "warn", &s.duck_name(&l.id), "duck");
                ("lost", why)
            }
            Err(No::Password) => ("password", "This duck has a password.".to_string()),
            Err(No::Other(why)) => ("lost", why),
        };
        *lock(&l.held) = None;
        {
            let mut x = lock(&l.shown);
            (x.phase, x.why, x.moving) = (phase, Some(why.clone()), false);
        }
        // Until the next try, say so at once instead of letting anyone wait.
        let wait = sleep(AGAIN);
        tokio::pin!(wait);
        loop {
            tokio::select! {
                biased;
                Some(a) = stops.recv() => { let _ = a.send(Err(why.clone())); }
                Some(a) = asks.recv() => { let _ = a.answer.send(Err(why.clone())); }
                () = l.again.notified() => break,
                // With a password missing, trying again changes nothing.
                () = &mut wait, if phase != "password" => break,
            }
        }
    }
}

async fn send(out: &mut (impl SinkExt<Message> + Unpin), v: &Value) -> Result<(), String> {
    match timeout(SEND, out.send(Message::text(v.to_string()))).await {
        Ok(Ok(())) => Ok(()),
        _ => Err("the duck does not take messages any more".into()),
    }
}

fn pad_op(id: u64, args: &Value) -> Value {
    json!({ "t": "cmd", "name": "pad.op", "id": id, "args": args })
}

/// What a command was answered with.
fn answer(v: &Value) -> Result<Value, String> {
    if v["ok"] == true { Ok(v["data"].clone()) } else { Err(clip(v["reason"].as_str().unwrap_or("The duck refused and did not say why"), 400)) }
}

impl Link {
    pub fn is(&self, id: &str) -> bool {
        self.id == id
    }

    pub fn look(&self, long: Duration) {
        let mut until = lock(&self.looking);
        *until = (*until).max(Instant::now() + long);
    }

    fn watched(&self) -> bool {
        *lock(&self.looking) > Instant::now()
    }

    /// Follow one connection until it ends; returns why it ended.
    async fn follow(&self, ws: Stream, asks: &mut mpsc::UnboundedReceiver<Ask>, stops: &mut mpsc::UnboundedReceiver<Answer>) -> String {
        let (mut out, mut inp) = ws.split();
        let mut waiting: HashMap<u64, Waiting> = HashMap::new();
        let (mut n, mut seq, mut beats) = (0u64, 0i64, 0u32);
        let mut moving = false;
        let mut heard = Instant::now();
        let mut beat = interval(Duration::from_secs(1));
        let mut tick = interval(Duration::from_millis(100));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut next = move || {
            n += 1;
            n
        };
        seq += 1;
        if let Err(e) = send(&mut out, &pad_op(next(), &json!({ "op": "drive", "open": true, "seq": seq }))).await {
            return e;
        }
        loop {
            let sent = tokio::select! {
                biased;
                Some(a) = stops.recv() => {
                    *lock(&self.held) = None;
                    moving = false;
                    let id = next();
                    waiting.insert(id, Waiting::Stop(a));
                    send(&mut out, &json!({ "t": "cmd", "name": "relax", "id": id })).await
                }
                _ = tick.tick() => {
                    if heard.elapsed() > SILENT {
                        return "the duck stopped answering".into();
                    }
                    for id in waiting.iter().filter(|(_, w)| matches!(w, Waiting::Ask(_, t) if t.elapsed() > DONE)).map(|(id, _)| *id).collect::<Vec<_>>() {
                        if let Some(Waiting::Ask(a, _)) = waiting.remove(&id) {
                            let _ = a.send(Err("The duck did not answer in time. Look at the duck before you try again.".into()));
                        }
                    }
                    let held = (*lock(&self.held)).filter(|h| h.at.elapsed() < HELD && (h.forward != 0.0 || h.left != 0.0 || h.turn != 0.0));
                    let order = match held {
                        // As on a gamepad: right and down are positive.
                        Some(h) => json!({ "op": "sticks", "mode": "drive", "lx": -h.left, "ly": -h.forward, "rx": -h.turn, "ry": 0 }),
                        None if moving => json!({ "op": "stop" }),
                        None => continue,
                    };
                    moving = held.is_some();
                    lock(&self.shown).moving = moving;
                    let mut order = order;
                    seq += 1;
                    order["seq"] = seq.into();
                    let id = next();
                    waiting.insert(id, Waiting::Drive);
                    send(&mut out, &pad_op(id, &order)).await
                }
                Some(a) = asks.recv() => {
                    let id = next();
                    waiting.insert(id, Waiting::Ask(a.answer, Instant::now()));
                    send(&mut out, &pad_op(id, &a.args)).await
                }
                _ = beat.tick() => {
                    let seen = self.watched();
                    let mut r = send(&mut out, &json!({ "t": "hb", "route": "/pad", "visible": seen, "pad_visible": seen })).await;
                    // Keeps the duck looking whether a real gamepad is connected: that one goes first.
                    if seen && beats % 3 == 0 && r.is_ok() {
                        r = send(&mut out, &pad_op(next(), &json!({ "op": "watch" }))).await;
                    }
                    beats += 1;
                    r
                }
                m = inp.next() => match m {
                    Some(Ok(Message::Text(t))) => {
                        heard = Instant::now();
                        self.hear(serde_json::from_str(&t).unwrap_or_default(), &mut waiting);
                        Ok(())
                    }
                    Some(Ok(Message::Close(_)) | Err(_)) | None => return "the duck closed the connection".into(),
                    Some(Ok(_)) => Ok(()),
                },
            };
            if let Err(e) = sent {
                return e;
            }
        }
    }

    fn hear(&self, mut v: Value, waiting: &mut HashMap<u64, Waiting>) {
        match v["t"].as_str() {
            Some("state") => {
                let mut x = lock(&self.shown);
                x.state = v;
                x.state_at = Some(Instant::now());
            }
            Some("pad") => {
                let mut x = lock(&self.shown);
                // Lists that did not change are left out of most messages.
                if v["lists_same"] == true {
                    if let (Some(new), Some(old)) = (v["motion"].as_object_mut(), x.pad["motion"].as_object()) {
                        for (k, o) in old {
                            new.entry(k.clone()).or_insert_with(|| o.clone());
                        }
                    }
                }
                x.pad = v;
            }
            Some("result") => match v["id"].as_u64().and_then(|id| waiting.remove(&id)) {
                Some(Waiting::Ask(a, _) | Waiting::Stop(a)) => {
                    let _ = a.send(answer(&v));
                }
                Some(Waiting::Drive) => {
                    let why = match answer(&v) {
                        Ok(d) => d["dropped"].as_str().map(|w| clip(w, 400)),
                        Err(why) => Some(why),
                    };
                    lock(&self.shown).drive_why = why;
                }
                None => {}
            },
            _ => {}
        }
    }

    /// Ask the duck for something and wait for its answer.
    async fn ask(&self, args: Value) -> Result<Value, String> {
        let (answer, got) = oneshot::channel();
        let gone = || "There is no connection to the duck".to_string();
        self.asks.send(Ask { args, answer }).map_err(|_| gone())?;
        timeout(DONE + Duration::from_secs(1), got).await.map_err(|_| "The duck did not answer in time".to_string())?.map_err(|_| gone())?
    }

    /// The buttons. The guard on the duck agrees to each move first, then the duck's own program decides.
    pub async fn act(self: &Arc<Self>, what: &str, seconds: f64, holding: bool) -> Result<Value, String> {
        *lock(&self.held) = None;
        let me = self.moves.fetch_add(1, SeqCst) + 1;
        let seconds = if seconds.is_finite() { seconds.clamp(1.0, LONGEST) } else { 2.0 };
        if what == "take_over" {
            return self.ask(json!({ "op": "drive", "on": true, "force": true })).await;
        }
        if what == "stop" {
            // Without the guard, the duck's own stop: it holds its last pose.
            return match self.guard.ask(json!({ "do": "ease", "why": "you pressed Stop" }), Duration::from_secs(3)).await {
                Ok(()) => Ok(Value::Null),
                Err(_) => self.ask(json!({ "op": "walk_stop" })).await,
            };
        }
        if !["stand", "balance", "walk", "back", "left", "right", "drive", "sit", "off"].contains(&what) {
            return Err("There is no such move".into());
        }
        if !holding {
            return Err("First hold the duck by its body, and say so.".into());
        }
        if what == "off" {
            return self.guard.ask(json!({ "do": "off" }), Duration::from_secs(8)).await.map(|()| Value::Null);
        }
        let sitting = self.guard.phase().as_deref() == Some("sit");
        let (kind, limit) = match what {
            "stand" if sitting => ("rise", 2.0),
            "stand" | "balance" | "sit" => (what, seconds),
            "drive" => ("walk", LONGEST),
            // The walk gets its balance first and comes to a halt after.
            _ => ("walk", (seconds + SETTLE.as_secs_f64() + HALT.as_secs_f64() + 1.5).min(LONGEST)),
        };
        self.guard.ask(json!({ "do": "arm", "kind": kind, "limit": limit }), Duration::from_secs(3)).await?;
        let op = if what == "stand" { "stand" } else { "walk" };
        if let Err(e) = self.ask(json!({ "op": op })).await {
            let _ = self.guard.ask(json!({ "do": "ease", "why": "the duck refused" }), Duration::from_secs(3)).await;
            return Err(e);
        }
        let go = match what {
            "walk" => (PACE, 0.0),
            "back" => (-PACE, 0.0),
            "left" => (0.0, TURN),
            "right" => (0.0, -TURN),
            "sit" => {
                self.until(me, "sit").await?;
                sleep(SETTLE).await;
                if let Err(e) = self.ask(json!({ "op": "sit" })).await {
                    let _ = self.guard.ask(json!({ "do": "ease", "why": "the duck did not sit down" }), Duration::from_secs(3)).await;
                    return Err(e);
                }
                return Ok(Value::Null);
            }
            _ => return Ok(Value::Null),
        };
        let l = self.clone();
        tokio::spawn(async move { l.steps(me, go, Duration::from_secs_f64(seconds)).await });
        Ok(Value::Null)
    }

    /// Wait until the guard sees this move.
    async fn until(&self, me: u64, phase: &str) -> Result<(), String> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(4) {
            if self.guard.phase().as_deref() == Some(phase) {
                return Ok(());
            }
            if self.moves.load(SeqCst) != me {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
        Err("The move did not start".into())
    }

    /// Walk or turn for a time, halt, and stand still. Ends early when something else is pressed, when nobody looks at
    /// the page any more, or when the guard has stopped it.
    async fn steps(&self, me: u64, (speed, turn): (f64, f64), long: Duration) {
        let mine = || self.moves.load(SeqCst) == me && self.guard.phase().as_deref() == Some("walk");
        if self.until(me, "walk").await.is_err() {
            return;
        }
        sleep(SETTLE).await;
        let limits = lock(&self.shown).pad["virtual"]["limits"].clone();
        // The duck ignores the first tenth of a stick.
        let part = |want: f64, most: &Value, usual: f64| if want == 0.0 { 0.0 } else { want.signum() * (want.abs() / most.as_f64().filter(|m| *m > 0.0).unwrap_or(usual)).clamp(0.12, 1.0) };
        let (forward, turn) = (part(speed, &limits["v"], 0.4), part(turn, &limits["w"], 1.5));
        let start = Instant::now();
        while start.elapsed() < long && mine() && self.watched() {
            if self.drive(forward, 0.0, turn).is_err() {
                break;
            }
            sleep(Duration::from_millis(80)).await;
        }
        if self.moves.load(SeqCst) == me {
            *lock(&self.held) = None;
            sleep(HALT).await;
            if mine() {
                let _ = self.guard.ask(json!({ "do": "ease", "why": "the walk is done" }), Duration::from_secs(3)).await;
            }
        }
    }

    /// A duck that was switched on with folded legs thinks it is sitting. With its legs straight, its control program
    /// starts again and looks anew.
    pub async fn look_anew(&self, s: &Service) -> Result<Value, String> {
        if !self.guard.is("torque", &json!(false)) {
            return Err("Its motors have to be off first.".into());
        }
        if !self.guard.is("where", &json!("straight")) {
            return Err("Straighten its legs first and keep holding them.".into());
        }
        let csrf = lock(&self.shown).csrf.clone();
        let web = Web { host: self.host.clone(), port: self.port, cookie: s.0.links.cookie(&self.id), csrf };
        let (_, _, v) = web.ask("/api/robotd/restart".into(), Some(b"{}".to_vec()), Duration::from_secs(60)).await?;
        if v["ok"] == true { Ok(Value::Null) } else { Err(clip(v["error"].as_str().or(v["message"].as_str()).unwrap_or("The duck did not say why"), 300)) }
    }

    /// A direction, held for now. All zero: let go.
    pub fn drive(&self, forward: f64, left: f64, turn: f64) -> Result<(), String> {
        let f = |x: f64| if x.is_finite() { x.clamp(-1.0, 1.0) } else { 0.0 };
        if lock(&self.shown).phase != "on" {
            return Err("There is no connection to the duck".into());
        }
        if (forward, left, turn) != (0.0, 0.0, 0.0) && self.guard.phase().as_deref() != Some("walk") {
            return Err("The automatic stop is not watching a walk, so Geas does not drive.".into());
        }
        *lock(&self.held) = Some(Held { forward: f(forward), left: f(left), turn: f(turn), at: Instant::now() });
        Ok(())
    }

    /// Tell the duck to let go of all its servos, over the live connection and, without a quick receipt, a new one.
    /// `Ok`: the duck took it. Whether the servos let go is `confirmed`.
    pub async fn estop(&self, cookie: Option<String>) -> Result<(), String> {
        *lock(&self.held) = None;
        self.moves.fetch_add(1, SeqCst);
        // A third way, which also keeps the guard from easing a duck that was just told to let go.
        self.guard.tell(json!({ "do": "off", "why": "E-STOP" }));
        self.look(CONFIRM);
        let why = Mutex::new("the duck did not answer".to_string());
        let note = |e: String| {
            *lock(&why) = e;
        };
        let live = async {
            let (tx, rx) = oneshot::channel();
            let _ = self.stops.send(tx);
            match timeout(Duration::from_secs(5), rx).await {
                Ok(Ok(Ok(_))) => true,
                Ok(Ok(Err(e))) => {
                    note(e);
                    false
                }
                _ => false,
            }
        };
        let quiet = lock(&self.shown).phase == "on";
        let second = async {
            if quiet {
                sleep(SECOND_WAY).await;
            }
            match timeout(Duration::from_secs(8), once(&self.host, self.port, cookie)).await {
                Ok(Ok(())) => true,
                Ok(Err(e)) => {
                    note(e);
                    false
                }
                Err(_) => false,
            }
        };
        let took = tokio::select! {
            true = live => true,
            true = second => true,
            else => false,
        };
        if took { Ok(()) } else { Err(lock(&why).clone()) }
    }

    /// Wait until the duck has read its servos back and all 15 let go. Returns how long that took, or what it says.
    pub async fn confirmed(&self, since: Instant) -> Result<Duration, String> {
        while since.elapsed() < CONFIRM {
            {
                let x = lock(&self.shown);
                // A state that was on its way before the stop says nothing about it.
                if x.state_at.is_some_and(|t| t > since + Duration::from_millis(50)) && x.state["estop"]["state"] == "confirmed" {
                    return Ok(since.elapsed());
                }
            }
            sleep(Duration::from_millis(50)).await;
        }
        let x = lock(&self.shown);
        Err(x.state["estop"]["why"].as_str().filter(|w| x.phase == "on" && !w.is_empty()).unwrap_or("no confirmation from the duck").to_string())
    }

    /// Everything the duck's page shows. Also how the service knows that somebody is looking.
    pub fn view(&self) -> Value {
        self.look(LOOKING);
        let x = lock(&self.shown);
        let (st, pad) = (&x.state, &x.pad);
        let m = &pad["motion"];
        json!({
            "guard": self.guard.view(), "phase": x.phase, "was_on": x.was_on, "why": x.why, "moving": x.moving, "drive_why": x.drive_why,
            "age_ms": x.state_at.map(|t| t.elapsed().as_millis() as u64),
            "duck": {
                "posture": st["posture"], "robotd_ok": st["robotd_ok"], "robotd_age_ms": st["robotd_age_ms"], "battery": st["battery"],
                "servos": st["servos"], "imu": st["imu"]["status"], "estop": st["estop"], "todo": st["todo"], "cpu_c": st["cpu"]["c"],
                "start_error": st["start_error"],
            },
            "buttons": m["buttons"], "posture": m["posture_cn"], "block": m["block"], "skills": m["skills"], "last": m["last"],
            "driving": m["driving"], "driver": pad["virtual"]["driver"], "gamepad": pad["virtual"]["mirror"], "limits": pad["virtual"]["limits"],
        })
    }
}

/// One E-STOP over a connection of its own.
async fn once(host: &str, port: u16, cookie: Option<String>) -> Result<(), String> {
    let (mut ws, _) = connect(host, port, cookie).await.map_err(|n| match n {
        No::Password => "the duck wants a password".to_string(),
        No::Other(e) => e,
    })?;
    send(&mut ws, &json!({ "t": "cmd", "name": "relax", "id": 1 })).await?;
    while let Some(Ok(m)) = ws.next().await {
        let Message::Text(t) = m else { continue };
        let v: Value = serde_json::from_str(&t).unwrap_or_default();
        if v["t"] == "result" && v["id"] == 1 {
            return answer(&v).map(|_| ());
        }
    }
    Err("the duck closed the connection".into())
}

// ---------- the duck's web requests: sign-in and walks ----------

struct Web {
    host: String,
    port: u16,
    cookie: Option<String>,
    csrf: String,
}

impl Web {
    /// `body: None` reads. Returns the status, the sign-in cookie if one came, and the answer.
    async fn ask(self, path: String, body: Option<Vec<u8>>, long: Duration) -> Result<(u16, Option<String>, Value), String> {
        let lost = format!("Can't reach {}.", self.host);
        tokio::task::spawn_blocking(move || {
            let config = ureq::Agent::config_builder().timeout_global(Some(long)).http_status_as_error(false).max_redirects(0).proxy(None).build();
            let agent = ureq::Agent::new_with_config(config);
            let (root, lost) = (format!("http://{}:{}", self.host, self.port), format!("Can't reach {}.", self.host));
            let url = format!("{root}{path}");
            // The duck's Studio only takes commands from its own pages, with the word it gave this visitor.
            let got = match body {
                None => {
                    let q = agent.get(&url).header("X-CSRF", &self.csrf);
                    if let Some(c) = &self.cookie { q.header("Cookie", c) } else { q }.call()
                }
                Some(b) => {
                    let q = agent.post(&url).header("X-CSRF", &self.csrf).header("Origin", &root).header("Content-Type", "application/json");
                    if let Some(c) = &self.cookie { q.header("Cookie", c) } else { q }.send(&b[..])
                }
            };
            let mut r = got.map_err(|_| lost)?;
            let cookie = r.headers().get("set-cookie").and_then(|c| c.to_str().ok()).and_then(|c| c.split(';').next()).filter(|c| c.starts_with("studio_session=")).map(Into::into);
            let text = r.body_mut().with_config().limit(1 << 22).read_to_string().unwrap_or_default();
            Ok((r.status().as_u16(), cookie, serde_json::from_str(&text).unwrap_or_default()))
        })
        .await
        .map_err(|_| lost)?
    }
}

/// Sign in with the duck's password. Geas passes it on and keeps only the sign-in, in memory.
pub async fn sign_in(s: &Service, duck: &Value, password: &str) -> Result<(), String> {
    let (id, host) = (duck["id"].as_str().unwrap_or(""), duck["host"].as_str().unwrap_or(""));
    let web = Web { host: host.into(), port: s.0.links.port, cookie: None, csrf: String::new() };
    let body = json!({ "password": password, "remember": false }).to_string().into_bytes();
    let (status, cookie, v) = web.ask("/api/login".into(), Some(body), Duration::from_secs(8)).await?;
    match cookie {
        Some(c) if status == 200 => {
            lock(&s.0.links.cookies).insert(id.into(), c);
            open(s, duck).again.notify_one();
            Ok(())
        }
        _ => Err(clip(v["error"].as_str().unwrap_or("The duck did not accept the password"), 200)),
    }
}

/// The walks on the duck, as its page shows them.
fn walks(v: &Value) -> Value {
    let d = &v["data"];
    let slot = d["slots"].as_array().into_iter().flatten().find(|x| x["slot"] == "walk").cloned().unwrap_or_default();
    let items: Vec<Value> = d["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| i["suggested_slot"] == "walk")
        .map(|i| {
            json!({ "id": i["id"], "name": i["name"], "on_card": i["source"] == "builtin", "task": i["task"], "sha": i["sha12"],
                    "in_use": i["path"] == slot["path"] && !slot["path"].is_null(), "installed": i["installed"] })
        })
        .collect();
    json!({ "items": items, "error": d["error"], "slot_error": slot["error"],
            "can_change": d["capabilities"]["select"], "why_not": d["capabilities"]["reason"],
            "can_import": d["capabilities"]["import"], "why_no_import": d["capabilities"]["import_reason"] })
}

impl Link {
    async fn models(&self, s: &Service, path: &str, body: Option<Vec<u8>>, long: Duration) -> Result<Value, String> {
        let csrf = {
            let x = lock(&self.shown);
            if x.phase != "on" {
                return Err("There is no connection to the duck".into());
            }
            x.csrf.clone()
        };
        let web = Web { host: self.host.clone(), port: self.port, cookie: s.0.links.cookie(&self.id), csrf };
        let (_, _, v) = web.ask(path.into(), body, long).await?;
        if v["ok"] == true { Ok(walks(&v)) } else { Err(plain(v["error"].as_str().unwrap_or("The duck did not say why"))) }
    }

    pub async fn walks(&self, s: &Service) -> Result<Value, String> {
        self.models(s, "/api/models", None, Duration::from_secs(10)).await
    }

    /// Put a walk on the duck. It is checked there and not used yet.
    pub async fn import(&self, s: &Service, file: &str, package: Vec<u8>) -> Result<Value, String> {
        let low = file.to_ascii_lowercase();
        if ![".zip", ".tar.gz", ".tgz"].iter().any(|e| low.ends_with(e)) {
            return Err("Choose a walk package: a .zip file made by Geas or by the training scripts.".into());
        }
        let name: String = file.chars().take(120).map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
        // A long name loses its ending above; the duck only looks at the ending.
        let name = if name.len() < file.chars().count() { "walk.zip".into() } else { name };
        self.models(s, &format!("/api/models/import?filename={name}"), Some(package), Duration::from_secs(120)).await
    }

    pub async fn use_walk(&self, s: &Service, id: &str) -> Result<Value, String> {
        let now = self.walks(s).await?;
        let to = now["items"].as_array().into_iter().flatten().find(|i| i["id"] == id).cloned().unwrap_or_default();
        if guard::straight(&to["task"]) || self.guard.straight_walk() {
            return Err("Walks for straight legs need their own settings on the duck and a restart with the legs in place. Use the install script that came with the walk. Nothing changed.".into());
        }
        let body = json!({ "op": "select", "slot": "walk", "id": id }).to_string().into_bytes();
        self.models(s, "/api/models/op", Some(body), Duration::from_secs(60)).await
    }
}

/// The duck's own words, with what to do where its words do not say.
fn plain(why: &str) -> String {
    let why = clip(why, 400);
    if why.contains("HOME pose differs") {
        return "This walk stands in a different pose from the one the duck started with, so the duck does not switch to it while it runs. \
                Nothing changed. Use a walk with the same pose, or ask whoever set up the duck to install this one and restart it."
            .into();
    }
    if why.contains("servo P differs") {
        return "This walk was made for a different servo strength setting. Nothing changed.".into();
    }
    why
}

// ---------- stopping ----------

/// What a person reads after an E-STOP.
pub fn told(r: &Result<Duration, String>) -> (bool, String) {
    match r {
        Ok(t) => (true, format!("E-STOP: all 15 servos let go after {:.1} s", t.as_secs_f64())),
        Err(e) => (false, format!("E-STOP NOT confirmed: {}. {CUT}", e.trim_end_matches('.'))),
    }
}

/// Stop one duck and wait for the servos.
pub async fn stop(s: &Service, l: &Link) -> (bool, String) {
    let since = Instant::now();
    let r = match l.estop(s.0.links.cookie(&l.id)).await {
        Ok(()) => l.confirmed(since).await,
        Err(e) => Err(e),
    };
    told(&r)
}

/// Stop every connected duck. Returns at once; what each duck confirms follows.
pub fn stop_all(s: &Service) -> Vec<Value> {
    let links = &s.0.links;
    let Some(rt) = links.runtime.get() else { return vec![] };
    links
        .connected()
        .into_iter()
        .map(|l| {
            let (id, name) = (l.id.clone(), s.duck_name(&l.id));
            let on = lock(&l.shown).phase == "on";
            let s = s.clone();
            rt.spawn(async move {
                let (ok, text) = stop(&s, &l).await;
                s.stop_result(&l.id, ok, &text);
            });
            json!({ "id": id, "name": name, "ok": on, "result": if on { "E-STOP sent, waiting for its servos" } else { "E-STOP: connection lost, trying again" } })
        })
        .collect()
}

#[cfg(test)]
#[path = "link_tests.rs"]
mod tests;
