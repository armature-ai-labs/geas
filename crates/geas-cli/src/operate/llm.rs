// SPDX-License-Identifier: Apache-2.0
//! Asking a language model what to do next: on this computer (Geas's own engine, Ollama, LM Studio or any server
//! that speaks OpenAI's chat format) or in the cloud. Two formats: OpenAI's and Anthropic's.
//!
//! A conversation is kept in our own form, so the next step can go to a different model than the last.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use serde_json::{json, Value};

use super::own;

/// A cloud service Geas knows. A key goes only to the address listed here.
pub struct Provider {
    pub id: &'static str,
    pub url: &'static str,
}
pub const PROVIDERS: [Provider; 4] = [
    Provider { id: "anthropic", url: "https://api.anthropic.com/v1" },
    Provider { id: "openai", url: "https://api.openai.com/v1" },
    Provider { id: "google", url: "https://generativelanguage.googleapis.com/v1beta/openai" },
    Provider { id: "openrouter", url: "https://openrouter.ai/api/v1" },
];
/// Where Ollama and LM Studio listen.
pub const LOCAL: [(&str, &str); 2] = [("Ollama", "http://127.0.0.1:11434/v1"), ("LM Studio", "http://127.0.0.1:1234/v1")];

/// How long a model may take to answer. A local one may have to load first.
const ANSWER: Duration = Duration::from_secs(120);
const CONNECT: Duration = Duration::from_secs(6);

#[derive(Clone)]
pub struct Model {
    /// "local", or a [`PROVIDERS`] id.
    pub provider: String,
    pub name: String,
    url: String,
    key: String,
    /// A model file that Geas runs itself; then there is no address yet.
    file: Option<PathBuf>,
}

impl Model {
    /// `url` is for a local model only, and must be on this computer or the local network by name or number.
    pub fn new(provider: &str, name: &str, url: &str, key: &str) -> Result<Self, String> {
        let url = if provider == "local" {
            let url = url.trim().trim_end_matches('/');
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return Err("a local model needs the address of its server, such as http://127.0.0.1:11434/v1".into());
            }
            url
        } else {
            PROVIDERS.iter().find(|p| p.id == provider).ok_or_else(|| format!("unknown provider \"{provider}\""))?.url
        };
        Ok(Self { provider: provider.into(), name: name.into(), url: url.into(), key: key.trim().into(), file: None })
    }

    /// A model file on this computer, run by Geas's own engine.
    pub fn own(file: &Path) -> Self {
        let name = file.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        Self { provider: "local".into(), name, url: String::new(), key: String::new(), file: Some(file.into()) }
    }

    /// With its address: starts the engine if it is ours and not running yet.
    fn ready(&self, cancel: &AtomicBool) -> Result<Self, Fail> {
        Ok(match &self.file {
            Some(f) => Self { url: own::url(f, cancel)?, ..self.clone() },
            None => self.clone(),
        })
    }

    pub fn local(&self) -> bool {
        self.provider == "local"
    }

    fn same(&self, other: &(String, String)) -> bool {
        (&self.provider, &self.name) == (&other.0, &other.1)
    }

    /// "gemini-3.7-flash, google" or "qwen3.5:9b, on this computer".
    pub fn title(&self) -> String {
        let host = self.url.split("://").nth(1).unwrap_or("").split(['/', ':']).next().unwrap_or("");
        let place = match host {
            _ if !self.local() => self.provider.as_str(),
            _ if self.file.is_some() => "on this computer",
            "127.0.0.1" | "localhost" | "[" => "on this computer",
            other => other,
        };
        format!("{}, {place}", self.name)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Value,
}

#[derive(Clone, Debug)]
pub enum Msg {
    Person(String),
    /// `raw`: the message as that model wrote it. Some models want their own thoughts back untouched.
    Model { text: String, calls: Vec<Call>, raw: Value, by: (String, String) },
    Result { id: String, text: String, bad: bool },
}

#[derive(Debug, Default)]
pub struct Reply {
    pub text: String,
    pub calls: Vec<Call>,
    pub raw: Value,
    pub tokens_in: u64,
    pub tokens_out: u64,
    /// US dollars, when the service says.
    pub cost: Option<f64>,
}

#[derive(Debug, PartialEq)]
pub enum Fail {
    /// No answer from the service: another model may do.
    Unreachable(String),
    /// It answered no: a wrong key, an unknown model, no credit.
    Refused(String),
    Cancelled,
}

pub struct Tool {
    pub name: &'static str,
    pub about: &'static str,
    pub params: Value,
}

/// Ask `m` for the next message.
pub fn ask(m: &Model, system: &str, tools: &[Tool], msgs: &[Msg], cancel: &AtomicBool) -> Result<Reply, Fail> {
    let m = &m.ready(cancel)?;
    let (path, body) = if m.provider == "anthropic" {
        ("messages", anthropic_body(m, system, tools, msgs))
    } else {
        ("chat/completions", openai_body(m, system, tools, msgs))
    };
    let v = http(m, path, Some(body), ANSWER, cancel)?;
    let r = if m.provider == "anthropic" { anthropic_reply(&v) } else { openai_reply(&v) };
    r.ok_or_else(|| Fail::Refused(format!("{} sent an answer Geas cannot read", m.title())))
}

/// Names of the models `m`'s server offers, leaving out those that plainly do not chat.
pub fn models(m: &Model, cancel: &AtomicBool) -> Result<Vec<String>, Fail> {
    const OTHER: [&str; 17] = [
        "embed", "whisper", "tts", "audio", "realtime", "image", "dall-e", "moderation", "transcribe", "sora", "veo", "imagen", "rerank",
        "lyria", "live", "aqa", "babbage",
    ];
    let v = http(m, if m.provider == "anthropic" { "models?limit=100" } else { "models" }, None, Duration::from_secs(15), cancel)?;
    let mut names: Vec<String> = v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| x["id"].as_str())
        .map(|n| n.trim_start_matches("models/").to_string())
        .filter(|n| !OTHER.iter().any(|o| n.contains(o)))
        .collect();
    names.sort();
    Ok(names)
}

/// One request on its own thread, so that a stop does not wait for the answer.
fn http(m: &Model, path: &str, body: Option<Value>, limit: Duration, cancel: &AtomicBool) -> Result<Value, Fail> {
    let (url, key, title, anthropic) = (format!("{}/{path}", m.url), m.key.clone(), m.title(), m.provider == "anthropic");
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(CONNECT))
            .timeout_global(Some(limit))
            .http_status_as_error(false)
            // A key must not follow a redirect to another address.
            .max_redirects(0)
            .build()
            .into();
        let mut head = vec![("accept", "application/json".to_string())];
        if anthropic {
            head.push(("anthropic-version", "2023-06-01".into()));
            head.push(("x-api-key", key));
        } else if !key.is_empty() {
            head.push(("authorization", format!("Bearer {key}")));
        }
        let sent = match body {
            Some(b) => head.iter().fold(agent.post(&url), |r, (k, v)| r.header(*k, v)).send_json(b),
            None => head.iter().fold(agent.get(&url), |r, (k, v)| r.header(*k, v)).call(),
        };
        let _ = tx.send(match sent {
            Err(e) => Err(Fail::Unreachable(format!("{title} did not answer: {e}"))),
            Ok(mut r) => {
                let status = r.status().as_u16();
                match r.body_mut().read_to_string() {
                    Err(e) => Err(Fail::Unreachable(format!("{title} broke off: {e}"))),
                    Ok(t) => {
                        let v = serde_json::from_str::<Value>(&t).unwrap_or(Value::Null);
                        match status {
                            200..=299 => Ok(v),
                            // Too busy or broken: the same as not there.
                            408 | 429 | 500..=599 => Err(Fail::Unreachable(format!("{title} answered {status}: {}", why(&v, &t)))),
                            _ => Err(Fail::Refused(format!("{title} answered {status}: {}", why(&v, &t)))),
                        }
                    }
                }
            }
        });
    });
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(r) => return r,
            Err(RecvTimeoutError::Timeout) if cancel.load(Ordering::SeqCst) => return Err(Fail::Cancelled),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(Fail::Unreachable("the request failed".into())),
        }
    }
}

/// The service's own words about an error, cut short.
fn why(v: &Value, text: &str) -> String {
    let v = if v.is_array() { &v[0] } else { v };
    let said = v["error"]["message"].as_str().or(v["error"].as_str()).or(v["message"].as_str()).unwrap_or(text);
    said.chars().take(300).collect()
}

fn openai_body(m: &Model, system: &str, tools: &[Tool], msgs: &[Msg]) -> Value {
    let mut out = vec![json!({ "role": "system", "content": system })];
    for x in msgs {
        out.push(match x {
            Msg::Person(t) => json!({ "role": "user", "content": t }),
            Msg::Model { raw, by, .. } if m.same(by) => raw.clone(),
            Msg::Model { text, calls, .. } => {
                let mut a = json!({ "role": "assistant", "content": text });
                if !calls.is_empty() {
                    a["tool_calls"] = calls
                        .iter()
                        .map(|c| json!({ "id": c.id, "type": "function", "function": { "name": c.name, "arguments": c.args.to_string() } }))
                        .collect();
                }
                a
            }
            Msg::Result { id, text, .. } => json!({ "role": "tool", "tool_call_id": id, "content": text }),
        });
    }
    let tools: Vec<Value> = tools
        .iter()
        .map(|t| json!({ "type": "function", "function": { "name": t.name, "description": t.about, "parameters": t.params } }))
        .collect();
    json!({ "model": m.name, "messages": out, "tools": tools })
}

fn openai_reply(v: &Value) -> Option<Reply> {
    let mut raw = v["choices"][0]["message"].clone();
    raw.as_object()?;
    let mut calls = Vec::new();
    for (n, c) in raw["tool_calls"].as_array().into_iter().flatten().enumerate() {
        let a = &c["function"]["arguments"];
        // Unreadable arguments go on as they are; the skill refuses them and the model reads why.
        let args = a.as_str().map_or_else(|| a.clone(), |s| if s.trim().is_empty() { json!({}) } else { serde_json::from_str(s).unwrap_or(json!(s)) });
        calls.push(Call {
            id: c["id"].as_str().filter(|s| !s.is_empty()).map_or_else(|| format!("call_{n}"), String::from),
            name: c["function"]["name"].as_str().unwrap_or("").into(),
            args,
        });
    }
    for (c, x) in calls.iter().zip(raw["tool_calls"].as_array_mut().into_iter().flatten()) {
        x["id"] = json!(c.id);
    }
    // What a local model thought is not for the next request.
    if let Some(o) = raw.as_object_mut() {
        o.remove("reasoning");
        o.remove("reasoning_content");
    }
    Some(Reply {
        text: without_thoughts(raw["content"].as_str().unwrap_or("")),
        calls,
        raw,
        tokens_in: v["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
        tokens_out: v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        cost: v["usage"]["cost"].as_f64(),
    })
}

/// Some local models put their thoughts in the answer, between think tags.
fn without_thoughts(t: &str) -> String {
    t.rsplit_once("</think>").map_or(t, |x| x.1).trim().into()
}

fn anthropic_body(m: &Model, system: &str, tools: &[Tool], msgs: &[Msg]) -> Value {
    let mut out: Vec<Value> = Vec::new();
    for x in msgs {
        let (role, mut parts) = match x {
            Msg::Person(t) => ("user", vec![json!({ "type": "text", "text": t })]),
            Msg::Result { id, text, bad } => ("user", vec![json!({ "type": "tool_result", "tool_use_id": id, "content": text, "is_error": bad })]),
            Msg::Model { raw, by, .. } if m.same(by) => ("assistant", raw.as_array().cloned().unwrap_or_default()),
            Msg::Model { text, calls, .. } => {
                let mut p = Vec::new();
                if !text.is_empty() {
                    p.push(json!({ "type": "text", "text": text }));
                }
                p.extend(calls.iter().map(|c| json!({ "type": "tool_use", "id": c.id, "name": c.name, "input": if c.args.is_object() { c.args.clone() } else { json!({}) } })));
                ("assistant", p)
            }
        };
        if parts.is_empty() {
            continue;
        }
        // Results and what the person says next belong in one message.
        match out.last_mut().filter(|l| l["role"] == role) {
            Some(l) => l["content"].as_array_mut().unwrap().append(&mut parts),
            None => out.push(json!({ "role": role, "content": parts })),
        }
    }
    let tools: Vec<Value> = tools.iter().map(|t| json!({ "name": t.name, "description": t.about, "input_schema": t.params })).collect();
    json!({ "model": m.name, "max_tokens": 4096, "system": system, "messages": out, "tools": tools })
}

fn anthropic_reply(v: &Value) -> Option<Reply> {
    let parts = v["content"].as_array()?;
    Some(Reply {
        text: parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n").trim().into(),
        calls: parts
            .iter()
            .filter(|p| p["type"] == "tool_use")
            .map(|p| Call { id: p["id"].as_str().unwrap_or("").into(), name: p["name"].as_str().unwrap_or("").into(), args: p["input"].clone() })
            .collect(),
        raw: v["content"].clone(),
        tokens_in: v["usage"]["input_tokens"].as_u64().unwrap_or(0),
        tokens_out: v["usage"]["output_tokens"].as_u64().unwrap_or(0),
        cost: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn talk() -> Vec<Msg> {
        let call = Call { id: "a1".into(), name: "walk".into(), args: json!({ "metres": 0.5 }) };
        vec![
            Msg::Person("walk".into()),
            Msg::Model {
                text: "On it.".into(),
                calls: vec![call],
                raw: json!([{ "type": "thinking", "thinking": "hm", "signature": "s" }, { "type": "tool_use", "id": "a1", "name": "walk", "input": {} }]),
                by: ("anthropic".into(), "big".into()),
            },
            Msg::Result { id: "a1".into(), text: "reached".into(), bad: false },
            Msg::Person("and back".into()),
        ]
    }

    #[test]
    fn a_conversation_can_move_to_another_model() {
        let same = Model::new("anthropic", "big", "", "k").unwrap();
        let b = anthropic_body(&same, "s", &[], &talk());
        // Its own message goes back untouched, and the result and the next request are one message.
        assert_eq!(b["messages"].as_array().unwrap().len(), 3);
        assert_eq!(b["messages"][1]["content"][0]["type"], "thinking");
        assert_eq!(b["messages"][2]["content"][1]["text"], "and back");
        let other = Model::new("local", "small", "http://127.0.0.1:1/v1/", "").unwrap();
        let b = openai_body(&other, "s", &[], &talk());
        assert_eq!(b["messages"][2]["tool_calls"][0]["function"]["arguments"], "{\"metres\":0.5}");
        assert_eq!(b["messages"][3], json!({ "role": "tool", "tool_call_id": "a1", "content": "reached" }));
        assert!(!b.to_string().contains("thinking"));
    }

    #[test]
    fn answers_are_read_in_both_formats() {
        let r = openai_reply(&json!({ "choices": [{ "message": { "content": "<think>hm</think> Hi", "reasoning": "x", "tool_calls": [{ "function": { "name": "walk", "arguments": "{\"metres\": 1}" } }] } }], "usage": { "prompt_tokens": 5, "cost": 0.01 } })).unwrap();
        assert_eq!((r.text.as_str(), &r.calls[0].args["metres"], r.calls[0].id.as_str(), r.tokens_in, r.cost), ("Hi", &json!(1), "call_0", 5, Some(0.01)));
        assert_eq!((&r.raw["tool_calls"][0]["id"], r.raw.get("reasoning")), (&json!("call_0"), None));
        let r = anthropic_reply(&json!({ "content": [{ "type": "text", "text": "Hi" }, { "type": "tool_use", "id": "t", "name": "turn", "input": { "degrees": 90 } }] })).unwrap();
        assert_eq!((r.text.as_str(), &r.calls[0].args["degrees"]), ("Hi", &json!(90)));
        assert!(openai_reply(&json!({ "error": "no" })).is_none() && anthropic_reply(&json!({})).is_none());
    }

    #[test]
    fn a_key_only_goes_to_its_own_service() {
        let m = Model::new("openai", "x", "http://elsewhere.example/v1", "secret").unwrap();
        assert_eq!(m.url, "https://api.openai.com/v1");
        assert!(Model::new("nobody", "x", "", "").is_err() && Model::new("local", "x", "file:///etc", "").is_err());
    }

    #[test]
    fn a_model_of_our_own_has_no_address_and_a_page_cannot_give_it_one() {
        let m = Model::own(Path::new("/m/Qwen3.5-9B.gguf"));
        assert_eq!((m.title().as_str(), m.local()), ("Qwen3.5-9B, on this computer", true));
        assert!(Model::new("local", "x", own::HERE, "").is_err());
    }

    #[test]
    fn nobody_there_is_not_the_same_as_no() {
        let m = Model::new("local", "x", "http://127.0.0.1:9/v1", "").unwrap();
        assert!(matches!(ask(&m, "", &[], &[], &AtomicBool::new(false)), Err(Fail::Unreachable(_))));
    }
}
