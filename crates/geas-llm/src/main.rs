// SPDX-License-Identifier: Apache-2.0
//! `geas-llm MODEL.gguf [--eyes MMPROJ] [--find SIGLIP2-FOLDER] [--port 0] [--room 8192] [--cpu]`: serves the model
//! to programs on this computer. With `--eyes` it sees pictures, with `--find` it finds them by words.
//! `geas-llm --list FOLDER`: the model files in it that this engine can run.
//! Prints one line of JSON when it is ready. It ends when its standard input closes, so it never outlives Geas.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use geas_llm::engine::Engine;
use geas_llm::http;
use geas_vla::gguf::Gguf;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let after = |k: &str| a.iter().position(|x| x == k).and_then(|n| a.get(n + 1)).cloned();
    let number = |k: &str, d: usize| after(k).map_or(Ok(d), |v| v.parse()).unwrap_or_else(|_| quit(&format!("{k} must be a number")));
    if let Some(d) = after("--list") {
        let mut found = Vec::new();
        list(Path::new(&d), Path::new(""), 4, &mut found);
        // The largest first: it is the cleverest.
        found.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        return println!("{}", serde_json::json!(found.into_iter().map(|f| f.1).collect::<Vec<_>>()));
    }
    let Some(path) = a.first().filter(|p| !p.starts_with('-')).map(PathBuf::from) else {
        quit("usage: geas-llm MODEL.gguf [--eyes MMPROJ] [--find SIGLIP2-FOLDER] [--port 0] [--room 8192] [--cpu] [--stay]");
    };
    let begun = Instant::now();
    let mut engine = Engine::load(&path, number("--room", 8192), a.iter().any(|x| x == "--cpu")).unwrap_or_else(|e| quit(&e.to_string()));
    for (k, r) in [("--eyes", after("--eyes").map(|p| engine.open_eyes(Path::new(&p)))), ("--find", after("--find").map(|p| engine.open_finder(Path::new(&p))))] {
        if let Some(Err(e)) = r {
            quit(&format!("{k}: {e}"));
        }
    }
    let name = path.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let device = engine.device().to_string();
    let (sees, finds) = (engine.can_see(), engine.finder().map(|f| f.name.clone()));
    if !a.iter().any(|x| x == "--stay") {
        std::thread::spawn(|| {
            let _ = std::io::stdin().read_to_end(&mut Vec::new());
            std::process::exit(0);
        });
    }
    let told = name.clone();
    let r = http::serve(engine, &name, number("--port", 0) as u16, move |port| {
        println!("{}", serde_json::json!({ "ready": true, "url": format!("http://127.0.0.1:{port}/v1"), "model": told, "device": device, "sees": sees, "finds": finds, "load_seconds": begun.elapsed().as_secs_f32() }));
    });
    if let Err(e) = r {
        quit(&format!("could not listen: {e}"));
    }
}

/// Files it can run, by their path below `top`.
fn list(top: &Path, below: &Path, deep: usize, found: &mut Vec<(u64, String)>) {
    for f in std::fs::read_dir(top.join(below)).into_iter().flatten().flatten() {
        let (p, at) = (f.path(), below.join(f.file_name()));
        if p.is_dir() && deep > 0 {
            list(top, &at, deep - 1, found);
        } else if p.extension().is_some_and(|x| x == "gguf") && Gguf::head(&p).is_ok_and(|g| geas_llm::model::can_run(&g)) {
            found.push((p.metadata().map_or(0, |m| m.len()), at.to_string_lossy().replace('\\', "/")));
        }
    }
}

fn quit(why: &str) -> ! {
    eprintln!("geas-llm: {why}");
    std::process::exit(2);
}
