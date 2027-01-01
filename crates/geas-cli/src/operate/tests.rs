// SPDX-License-Identifier: Apache-2.0
//! The operator with a scripted model in place of a real one.

use super::*;
use std::io::Read;
use std::net::TcpListener;
use std::sync::mpsc::{channel, Receiver};

/// A chat server that gives these answers in turn, and hands over what it was asked. None: hang up.
fn script(answers: Vec<Option<Value>>) -> (Model, Receiver<Value>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", l.local_addr().unwrap());
    let (tx, rx) = channel();
    thread::spawn(move || {
        for a in answers {
            let (mut s, _) = l.accept().unwrap();
            let (mut got, mut buf) = (Vec::new(), [0u8; 4096]);
            let body = loop {
                let n = s.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&got).to_string();
                let Some((head, body)) = text.split_once("\r\n\r\n") else { continue };
                let long: usize = head.to_lowercase().split("content-length: ").nth(1).and_then(|x| x.split("\r\n").next()?.parse().ok()).unwrap_or(0);
                if body.len() >= long {
                    break body.to_string();
                }
            };
            let _ = tx.send(serde_json::from_str(&body).unwrap_or(Value::Null));
            if let Some(a) = a {
                let t = json!({ "choices": [{ "message": a }], "usage": { "prompt_tokens": 10, "completion_tokens": 2 } }).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{t}", t.len());
            }
        }
    });
    (Model::new("local", "scripted", &url, "").unwrap(), rx)
}
fn says(t: &str) -> Option<Value> {
    Some(json!({ "role": "assistant", "content": t }))
}
fn does(calls: &[(&str, Value)]) -> Option<Value> {
    let c: Vec<Value> = calls.iter().enumerate().map(|(n, (k, a))| json!({ "id": format!("c{n}"), "type": "function", "function": { "name": k, "arguments": a.to_string() } })).collect();
    Some(json!({ "role": "assistant", "content": null, "tool_calls": c }))
}

/// A duck whose policy holds its joints whatever it is told: it stands for a moment, then falls.
fn still_duck() -> Option<Arc<SimRobot>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join(crate::ROBOTS);
    if !dir.is_dir() {
        assert!(std::env::var_os("CI").is_none(), "CI must fetch the microDuck model");
        eprintln!("skipped: the microDuck model is not here (run scripts/setup.sh)");
        return None;
    }
    let d = Duck::new(&dir, &dir.join("hd1910/1910_m6.json"), "hd1910", true, Policy::constant(61, vec![0.0; 14])).unwrap();
    let robot = geas_robot::built_in().into_iter().find(|r| r.id == "microduck").unwrap();
    Some(SimRobot::start(robot, Body::Duck(Box::new(d))))
}
fn operator(duck: Arc<SimRobot>, folder: Option<PathBuf>) -> (Arc<Operator>, Receiver<Value>) {
    let (tx, rx) = channel();
    let tx = Mutex::new(tx);
    (Operator::new(duck, folder, Box::new(move |v| drop(lock(&tx).send(v)))).unwrap(), rx)
}
fn events(rx: &Receiver<Value>, kind: &str) -> Vec<Value> {
    rx.try_iter().filter(|v| v["ev"] == kind).collect()
}

#[test]
fn the_answer_is_asked_for_in_the_language_of_the_person() {
    assert!(language("आधा मीटर आगे चलो").starts_with("Hindi") && language("please ಎಡಕ್ಕೆ ತಿರುಗು") == "Kannada");
    assert!(language("walk back").starts_with("English") && language("Où es-tu ?") == "the language of the words above");
}

#[test]
fn stop_words() {
    for yes in ["stop", "STOP!", "Stop it now", "please stop", "ruko", "रुको!", "ನಿಲ್ಲು"] {
        assert!(is_stop(yes), "{yes}");
    }
    for no in ["don't stop", "stop when you are back", "walk and do not stop until I say so", "walk", "", "never stop", "stop at 1 metre"] {
        assert!(!is_stop(no), "{no}");
    }
}

#[test]
fn what_was_measured_reaches_the_model_and_the_person() {
    let Some(duck) = still_duck() else { return };
    let (m, asked) = script(vec![does(&[("look", json!({ "direction": "left" })), ("gesture", json!({ "kind": "nod" }))]), says("I could not turn my head.")]);
    let (o, rx) = operator(duck, None);
    let t = o.say("look left and nod", &[m]).unwrap();
    assert_eq!((t.said.trim(), t.tokens, t.error), ("I could not turn my head.", 24, None));
    // It fell, so the plan ended there.
    assert_eq!((t.reports.len(), t.reports[0].outcome), (1, Outcome::Fell));
    assert!(asked.recv().unwrap()["messages"][0]["content"].as_str().unwrap().contains("SIMULATED"));
    let second = asked.recv().unwrap()["messages"].clone();
    let result = second[3]["content"].as_str().unwrap();
    assert!(result.contains("fell over") && result.contains("look left 45 degrees"), "{result}");
    assert!(second[4]["content"].as_str().unwrap().starts_with("not started"));
    assert_eq!(events(&rx, "step")[0]["report"]["result"], "fell over");
}

#[test]
fn limits_hold_whatever_the_model_asks_and_it_cannot_undo_a_stop() {
    let Some(duck) = still_duck() else { return };
    let (m, asked) = script(vec![
        does(&[("walk", json!({ "direction": "forward", "metres": 50 }))]),
        does(&[("turn", json!("nonsense"))]),
        does(&[("stand_up", json!({}))]),
        says("No."),
        does(&[("walk", json!({ "direction": "forward", "metres": 1 }))]),
        says("Stopped."),
    ]);
    let (o, _rx) = operator(duck, None);
    let t = o.say("go", std::slice::from_ref(&m)).unwrap();
    assert!(t.reports.iter().all(|r| r.outcome == Outcome::Refused && r.skill.is_none()) && t.reports.len() == 3, "{t:?}");
    let last = asked.iter().take(4).last().unwrap();
    assert!(last.to_string().contains("one walk is 0.05 to 2 metres") && last.to_string().contains("there is no skill"));
    o.emergency_stop();
    let t = o.say("walk on", &[m]).unwrap();
    assert!(t.reports[0].measured.contains("stopped"), "{t:?}");
    assert_eq!(o.duck.status(), "stopped");
    o.stand_up().unwrap();
    assert_eq!(o.duck.status(), "ready");
}

#[test]
fn stop_ends_a_walk_and_the_request_without_a_model() {
    let Some(duck) = still_duck() else { return };
    let (m, _asked) = script(vec![does(&[("walk", json!({ "direction": "forward", "metres": 2 })), ("turn", json!({ "direction": "left", "degrees": 90 }))])]);
    let (o, rx) = operator(duck, None);
    let o2 = o.clone();
    let h = thread::spawn(move || o2.say("walk", &[m]).unwrap());
    while o.duck.status() != "moving" {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(o.say("turn", &[Model::new("local", "x", "http://127.0.0.1:9/v1", "").unwrap()]).is_err(), "one request at a time");
    let t = Instant::now();
    o.say("stop!", &[]).unwrap();
    let turn = h.join().unwrap();
    // It comes to rest first.
    assert!(t.elapsed() < Duration::from_millis(1500), "{:?}", t.elapsed());
    // This duck may fall while it comes to rest. Either way the turn that was to follow never began.
    assert!(turn.reports.len() == 1 && [Outcome::Stopped, Outcome::Fell].contains(&turn.reports[0].outcome), "{turn:?}");
    assert!(events(&rx, "say").last().unwrap()["text"].as_str().unwrap().starts_with("Stopped"));
}

#[test]
fn another_model_takes_over_when_the_first_is_not_there() {
    let Some(duck) = still_duck() else { return };
    let gone = Model::new("local", "gone", "http://127.0.0.1:9/v1", "").unwrap();
    let (m, _asked) = script(vec![says("Hello.")]);
    let (o, rx) = operator(duck, None);
    assert_eq!(o.say("hi", &[gone.clone(), m]).unwrap().said.trim(), "Hello.");
    assert_eq!(events(&rx, "switched")[0]["to"], "scripted, on this computer");
    assert!(o.say("hi", &[gone]).unwrap().error.unwrap().contains("did not answer"));
}

#[test]
fn a_note_is_kept_only_after_a_yes_and_forgetting_leaves_nothing() {
    let Some(duck) = still_duck() else { return };
    let dir = std::env::temp_dir().join(format!("geas-operate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let note = |t: &str| does(&[("remember", json!({ "note": t }))]);
    let (m, asked) = script(vec![note("Asha likes nods"), says("Shall I keep that?"), note("Ravi is tall"), says("?"), says("Hi Asha.")]);
    let (o, rx) = operator(duck, Some(dir.clone()));
    let s = Session { o: o.clone(), models: PathBuf::from("no-models") };
    o.say("I'm Asha, remember I like nods", std::slice::from_ref(&m)).unwrap();
    let id = events(&rx, "offer")[0]["id"].clone();
    assert!(!dir.join("notes.json").exists());
    s.receive(&json!({ "do": "offer", "id": id, "yes": true })).unwrap();
    assert!(s.receive(&json!({ "do": "offer", "id": id, "yes": true })).is_err());
    o.say("and Ravi", std::slice::from_ref(&m)).unwrap();
    s.receive(&json!({ "do": "offer", "id": events(&rx, "offer")[0]["id"], "yes": false })).unwrap();
    o.say("hi", &[m]).unwrap();
    let system = asked.iter().take(5).last().unwrap()["messages"][0]["content"].to_string();
    assert!(system.contains("Asha likes nods") && !system.contains("Ravi"));
    s.receive(&json!({ "do": "forget_all" })).unwrap();
    for f in [dir.clone(), dir.join("conversations")].iter().flat_map(|d| std::fs::read_dir(d).unwrap().flatten()).filter(|f| f.path().is_file()) {
        assert!(!std::fs::read_to_string(f.path()).unwrap().contains("Asha"), "{f:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
