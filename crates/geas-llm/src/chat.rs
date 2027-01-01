// SPDX-License-Identifier: Apache-2.0
//! A conversation as the text Qwen3.5 was trained on: its own template (chat_template.jinja), for text and skill
//! calls, without the thinking part, and with pictures. Markers are put in as tokens here and nowhere else, so nothing a person, a
//! note or a skill says can pass for one.

use base64::prelude::{Engine, BASE64_STANDARD};
use serde_json::Value;

use crate::tokenizer::Tokenizer;

const CALLS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Builds the tokens piece by piece. Neighbouring ordinary text is cut into tokens together, as the reference does.
struct Writer<'a> {
    t: &'a Tokenizer,
    plain: String,
    out: Vec<u32>,
    pictures: Vec<Vec<u8>>,
}

/// A piece of what somebody said.
enum Bit {
    Text(String),
    Picture(Vec<u8>),
}

impl Writer<'_> {
    fn flush(&mut self) {
        let t = std::mem::take(&mut self.plain);
        self.t.encode(&t, &mut self.out);
    }
    /// Our own text: the markers in it are markers.
    fn ours(&mut self, mut s: &str) {
        while let Some(n) = s.find('<') {
            self.plain += &s[..n];
            s = &s[n..];
            let end = s.find('>').map_or(s.len(), |e| e + 1);
            match self.t.special(&s[..end]) {
                Some(id) => {
                    self.flush();
                    self.out.push(id);
                }
                None => {
                    // Not one: go on after the "<", a marker may start before the next ">".
                    self.plain.push('<');
                    s = &s[1..];
                    continue;
                }
            }
            s = &s[end..];
        }
        self.plain += s;
    }
    fn theirs(&mut self, s: &str) {
        self.plain += s;
    }
    fn bits(&mut self, bits: Vec<Bit>) {
        for b in bits {
            match b {
                Bit::Text(s) => self.theirs(&s),
                Bit::Picture(p) => {
                    self.ours("<|vision_start|><|image_pad|><|vision_end|>");
                    self.pictures.push(p);
                }
            }
        }
    }
}

/// The order people write a tool's description in, and so what the model has seen most.
const ORDER: [&str; 8] = ["type", "function", "name", "enum", "description", "parameters", "properties", "required"];

/// Python's way to write JSON, which the template uses: a space after commas and colons.
fn json_text(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (n, x) in a.iter().enumerate() {
                if n > 0 {
                    *out += ", ";
                }
                json_text(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            let mut all: Vec<_> = o.iter().collect();
            all.sort_by_key(|(k, _)| ORDER.iter().position(|o| o == k).unwrap_or(ORDER.len()));
            for (n, (k, x)) in all.into_iter().enumerate() {
                if n > 0 {
                    *out += ", ";
                }
                *out += &Value::from(k.as_str()).to_string();
                *out += ": ";
                json_text(x, out);
            }
            out.push('}');
        }
        v => *out += &v.to_string(),
    }
}

/// A picture as chat programs send it: `data:image/jpeg;base64,...`. An address is never fetched.
fn picture(p: &Value) -> Result<Bit, String> {
    let u = p["image_url"]["url"].as_str().or(p["image_url"].as_str()).unwrap_or("");
    let data = u.strip_prefix("data:image/").and_then(|u| u.split_once(";base64,")).ok_or("a picture must be inside the message, as data:image/...;base64,")?;
    BASE64_STANDARD.decode(data.1).map(Bit::Picture).map_err(|_| "a picture in the message is damaged".to_string())
}

/// Text only, as token numbers.
pub fn tokens(t: &Tokenizer, messages: &[Value], tools: &[Value]) -> Result<Vec<u32>, String> {
    let (tokens, pictures) = read(t, messages, tools)?;
    if pictures.is_empty() { Ok(tokens) } else { Err("there are pictures in this".into()) }
}

/// `messages` and `tools` in OpenAI's format. Ends where the model's answer begins. Every picture is one
/// `<|image_pad|>` in the tokens, in the order of the list.
pub fn read(t: &Tokenizer, messages: &[Value], tools: &[Value]) -> Result<(Vec<u32>, Vec<Vec<u8>>), String> {
    let role = |m: &Value| m["role"].as_str().unwrap_or("").to_string();
    let content = |m: &Value| match &m["content"] {
        Value::String(s) => Ok(s.trim().to_string()),
        Value::Null => Ok(String::new()),
        Value::Array(parts) if parts.iter().all(|p| p["text"].is_string()) => Ok(parts.iter().filter_map(|p| p["text"].as_str()).collect::<String>().trim().to_string()),
        _ => Err("this can only have text in it".to_string()),
    };
    let mixed = |m: &Value| match &m["content"] {
        Value::Array(parts) if parts.iter().any(|p| p["type"] == "image_url") => {
            let last = parts.len() - 1;
            let bit = |(n, p): (usize, &Value)| match p["text"].as_str() {
                Some(s) => {
                    let s = if n == 0 { s.trim_start() } else { s };
                    Ok(Bit::Text(if n == last { s.trim_end() } else { s }.to_string()))
                }
                None => picture(p),
            };
            parts.iter().enumerate().map(bit).collect()
        }
        _ => content(m).map(|s| vec![Bit::Text(s)]),
    };
    let asked = messages.iter().rposition(|m| role(m) == "user").ok_or("nobody has asked anything yet")?;
    let mut w = Writer { t, plain: String::new(), out: Vec::new(), pictures: Vec::new() };
    let system = messages.first().filter(|m| role(m) == "system").map(content).transpose()?.unwrap_or_default();
    if !tools.is_empty() {
        w.ours("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for x in tools {
            let mut s = String::from("\n");
            json_text(x, &mut s);
            w.theirs(&s);
        }
        w.ours("\n</tools>");
        w.ours(CALLS);
        if !system.is_empty() {
            w.theirs("\n\n");
            w.theirs(&system);
        }
        w.ours("<|im_end|>\n");
    } else if !system.is_empty() {
        w.ours("<|im_start|>system\n");
        w.theirs(&system);
        w.ours("<|im_end|>\n");
    }
    for (n, m) in messages.iter().enumerate() {
        match role(m).as_str() {
            "system" if n == 0 => {}
            "user" => {
                w.ours("<|im_start|>user\n");
                w.bits(mixed(m)?);
                w.ours("<|im_end|>\n");
            }
            "assistant" => {
                let text = content(m)?;
                w.ours("<|im_start|>assistant\n");
                if n > asked {
                    w.ours("<think>\n\n</think>\n\n");
                }
                w.theirs(&text);
                for (k, c) in m["tool_calls"].as_array().into_iter().flatten().enumerate() {
                    let f = &c["function"];
                    w.ours(if k > 0 { "\n<tool_call>" } else if text.is_empty() { "<tool_call>" } else { "\n\n<tool_call>" });
                    w.theirs(&format!("\n<function={}>\n", f["name"].as_str().unwrap_or("")));
                    let args = f["arguments"].as_str().map_or_else(|| f["arguments"].clone(), |s| serde_json::from_str(s).unwrap_or(Value::Null));
                    for (k, v) in args.as_object().into_iter().flatten() {
                        let v = v.as_str().map_or_else(|| { let mut s = String::new(); json_text(v, &mut s); s }, String::from);
                        w.theirs(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
                    }
                    w.theirs("</function>\n");
                    w.ours("</tool_call>");
                }
                w.ours("<|im_end|>\n");
            }
            "tool" => {
                let side = |k: Option<usize>| k.and_then(|k| messages.get(k)).is_some_and(|m| role(m) == "tool");
                if !side(n.checked_sub(1)) {
                    w.ours("<|im_start|>user");
                }
                w.ours("\n<tool_response>\n");
                w.bits(mixed(m)?);
                w.ours("\n</tool_response>");
                if !side(Some(n + 1)) {
                    w.ours("<|im_end|>\n");
                }
            }
            r => return Err(format!("unexpected role \"{r}\"")),
        }
    }
    w.ours("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    w.flush();
    Ok((w.out, w.pictures))
}
