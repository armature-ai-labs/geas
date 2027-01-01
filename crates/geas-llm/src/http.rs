// SPDX-License-Identifier: Apache-2.0
//! OpenAI's chat format over HTTP, for programs on this computer only. One answer at a time; an answer ends when
//! whoever asked hangs up.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::time::Duration;

use serde_json::{json, Value};

use crate::engine::{Ask, Engine, Fail};

/// Largest request.
const LARGEST: usize = 4 << 20;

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
        _ => bad(404, format!("no {what}")),
    }
}
