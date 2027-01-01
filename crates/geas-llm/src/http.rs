// SPDX-License-Identifier: Apache-2.0
//! OpenAI's chat format over HTTP, for programs on this computer only. One answer at a time; an answer ends when
//! whoever asked hangs up. Beside it, for a robot's memory: `/v1/look`, whether something is in a picture, and
//! `/v1/vectors`, words and pictures as numbers that can be compared.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::time::Duration;

use base64::prelude::{Engine as _, BASE64_STANDARD};
use serde_json::{json, Value};

use crate::engine::{Ask, Engine, Fail};
use crate::picture::Picture;

/// Largest request: a picture of 32 MB, and room for the rest.
const LARGEST: usize = 48 << 20;

/// `port` 0 takes a free one. `ready` is told which.
pub fn serve(mut engine: Engine, name: &str, port: u16, ready: impl FnOnce(u16)) -> std::io::Result<()> {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    ready(l.local_addr()?.port());
    let mut count = 0;
    for s in l.incoming() {
        let Ok(mut s) = s else { continue };
        let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
        count += 1;
        let (status, body) = match request(&s) {
            Err(e) => (400, json!({ "error": { "message": e } })),
            Ok((what, body)) => answer(&mut engine, name, &what, &body, &s, count),
        };
        let body = body.to_string();
        let word = if status == 200 { "OK" } else { "Error" };
        let _ = write!(s, "HTTP/1.1 {status} {word}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
    }
    Ok(())
}

/// Method and path, and the body.
fn request(s: &TcpStream) -> Result<(String, Value), String> {
    let mut r = BufReader::new(s.take(LARGEST as u64));
    let mut line = || {
        let mut l = String::new();
        r.read_line(&mut l).map_err(|e| e.to_string()).map(|_| l.trim_end().to_string())
    };
    let first = line()?;
    let what = first.split(' ').take(2).collect::<Vec<_>>().join(" ");
    let mut length = 0;
    loop {
        let l = line()?.to_lowercase();
        if l.is_empty() {
            break;
        }
        if let Some(n) = l.strip_prefix("content-length:") {
            length = n.trim().parse().map_err(|_| "a wrong content-length")?;
        }
        // A web page must not use this: browsers say where a request comes from, programs do not.
        if l.starts_with("origin:") {
            return Err("requests from web pages are not accepted".into());
        }
    }
    if length == 0 {
        return Ok((what, Value::Null));
    }
    if length > LARGEST {
        return Err("the request is too large".into());
    }
    let mut body = vec![0; length];
    r.read_exact(&mut body).map_err(|e| e.to_string())?;
    serde_json::from_slice(&body).map(|v| (what, v)).map_err(|e| format!("not JSON: {e}"))
}

/// A picture's file, sent as base64.
fn file(v: &Value) -> Result<Vec<u8>, String> {
    v.as_str().and_then(|s| BASE64_STANDARD.decode(s).ok()).ok_or_else(|| "a picture must be sent as base64".into())
}

fn answer(engine: &mut Engine, name: &str, what: &str, m: &Value, s: &TcpStream, count: u64) -> (u16, Value) {
    let bad = |status: u16, e: String| (status, json!({ "error": { "message": e } }));
    match what {
        "GET /v1/models" => (200, json!({ "object": "list", "data": [{ "id": name, "object": "model", "owned_by": "geas" }] })),
        "POST /v1/chat/completions" if m["stream"] == true => bad(400, "streaming is not there yet".into()),
        "POST /v1/chat/completions" => {
            let none = Vec::new();
            let ask = Ask {
                messages: m["messages"].as_array().unwrap_or(&none),
                tools: m["tools"].as_array().unwrap_or(&none),
                warmth: m["temperature"].as_f64().unwrap_or(0.0) as f32,
                most: m["max_completion_tokens"].as_u64().or(m["max_tokens"].as_u64()).unwrap_or(1024) as usize,
            };
            let _ = s.set_nonblocking(true);
            let here = || !matches!(s.peek(&mut [0; 1]), Ok(0)) && s.peek(&mut [0; 1]).err().is_none_or(|e| e.kind() == ErrorKind::WouldBlock);
            let r = engine.answer(&ask, here);
            let _ = s.set_nonblocking(false);
            match r {
                Ok(a) => (200, a.to_value(name, count)),
                Err(Fail::Stopped) => bad(499, "stopped".into()),
                Err(Fail::Refused(e)) => bad(400, e),
            }
        }
        "POST /v1/look" => match (file(&m["picture"]), m["for"].as_str().filter(|s| !s.trim().is_empty())) {
            _ if !engine.can_see() => bad(400, "this model was started without its picture part".into()),
            (Ok(p), Some(what)) => match engine.look(&p, what) {
                Ok(sure) => (200, json!({ "sure": sure })),
                Err(Fail::Refused(e)) => bad(400, e),
                Err(Fail::Stopped) => bad(499, "stopped".into()),
            },
            (Err(e), _) => bad(400, e),
            (_, None) => bad(400, "say what to look `for`".into()),
        },
        "POST /v1/vectors" => {
            let Some(f) = engine.finder() else { return bad(400, "this was started without a model that finds pictures".into()) };
            let none = Vec::new();
            let words = m["words"].as_array().unwrap_or(&none).iter().map(|w| w.as_str().map(|w| f.words(w)).ok_or_else(|| "`words` must be a list of texts".to_string()));
            let pictures = m["pictures"].as_array().unwrap_or(&none).iter().map(|p| file(p).and_then(|p| Picture::open(&p)).map(|p| (f.picture(&p), p.sharp())));
            match (words.collect::<Result<Vec<_>, _>>(), pictures.collect::<Result<Vec<_>, _>>()) {
                (Ok(w), Ok(p)) => {
                    let (p, sharp): (Vec<_>, Vec<_>) = p.into_iter().unzip();
                    (200, json!({ "model": f.name, "words": w, "pictures": p, "sharp": sharp }))
                }
                (Err(e), _) | (_, Err(e)) => bad(400, e),
            }
        }
        _ => bad(404, format!("no {what}")),
    }
}
