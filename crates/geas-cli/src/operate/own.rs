// SPDX-License-Identifier: Apache-2.0
//! Geas's own language-model engine: the program geas-llm (crates/geas-llm), started here when a model file from
//! this computer is asked. It is a program of its own so that nothing it does can reach the loop that keeps the
//! duck on its feet. It ends when this program does, because its standard input closes.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::Value;

use super::llm::Fail;

/// What the page and the command line give as the address of a model that Geas runs itself.
pub const HERE: &str = "geas";

struct Running {
    file: PathBuf,
    with: Vec<(&'static str, PathBuf)>,
    url: String,
    child: Child,
}
impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
/// One at a time: a model takes gigabytes.
static ENGINE: Mutex<Option<Running>> = Mutex::new(None);

fn program() -> Result<PathBuf, String> {
    let me = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|e| e.to_string())?;
    let p = me.with_file_name(format!("geas-llm{}", std::env::consts::EXE_SUFFIX));
    if p.is_file() { Ok(p) } else { Err(format!("geas-llm is not built: {} is missing", p.display())) }
}

/// Model files under `folder` that the engine can run, by their path in it.
pub fn files(folder: &Path) -> Vec<String> {
    let list = || {
        let out = Command::new(program().ok()?).arg("--list").arg(folder).output().ok()?;
        serde_json::from_slice::<Vec<String>>(&out.stdout).ok()
    };
    if folder.is_dir() { list().unwrap_or_default() } else { Vec::new() }
}

/// The file a page may name: only one from the workspace's own models folder.
pub fn file(folder: &Path, name: &str) -> Result<PathBuf, String> {
    let all = folder.canonicalize().map_err(|_| format!("there is no folder {}", folder.display()))?;
    let f = all.join(name).canonicalize().map_err(|_| format!("{name} is not in {}", folder.display()))?;
    if f.starts_with(&all) && f.extension().is_some_and(|x| x == "gguf") { Ok(f) } else { Err(format!("{name} is not a model in {}", folder.display())) }
}

/// The address of the engine with `file` loaded. Starts it if it is not there, which takes a few seconds.
pub fn url(file: &Path, cancel: &AtomicBool) -> Result<String, Fail> {
    url_with(file, &[], cancel)
}

/// As `url`, with more files for the engine: `--eyes` to see, `--find` to find pictures.
pub fn url_with(file: &Path, with: &[(&'static str, PathBuf)], cancel: &AtomicBool) -> Result<String, Fail> {
    let mut e = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = e.as_mut().filter(|r| r.file == file && r.with == with) {
        if matches!(r.child.try_wait(), Ok(None)) {
            return Ok(r.url.clone());
        }
    }
    *e = None;
    let wrong = |w: String| Fail::Unreachable(format!("Geas could not start the model: {w}"));
    let mut child = Command::new(program().map_err(wrong)?)
        .arg(file)
        .args(with.iter().flat_map(|(k, f)| [k.as_ref(), f.as_os_str()]))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| wrong(e.to_string()))?;
    let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let mut r = Running { file: file.into(), with: with.into(), url: String::new(), child };
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let _ = BufReader::new(out).read_line(&mut line);
        let _ = tx.send(line);
    });
    // Keep only its last words, and keep reading so that it never waits for us.
    let last = std::thread::spawn(move || {
        let mut last = String::new();
        for l in BufReader::new(err.take(u64::MAX)).lines().map_while(Result::ok) {
            if let Some(l) = l.strip_prefix("geas-llm: ") {
                last = l.to_string();
            }
        }
        last
    });
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(line) => match serde_json::from_str::<Value>(&line).ok().and_then(|v| v["url"].as_str().map(String::from)) {
                Some(u) => {
                    r.url = u.clone();
                    *e = Some(r);
                    return Ok(u);
                }
                None => {
                    drop(r);
                    return Err(wrong(last.join().ok().filter(|l| !l.is_empty()).unwrap_or_else(|| "it ended at once".into())));
                }
            },
            Err(RecvTimeoutError::Timeout) if cancel.load(Ordering::SeqCst) => return Err(Fail::Cancelled),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(wrong("it ended at once".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_can_only_name_a_model_in_the_models_folder() {
        let d = std::env::temp_dir().join(format!("geas-own-{}", std::process::id()));
        std::fs::create_dir_all(d.join("models/a")).unwrap();
        for f in ["models/a/m.gguf", "models/note.txt", "other.gguf"] {
            std::fs::write(d.join(f), "").unwrap();
        }
        let ok = |n: &str| file(&d.join("models"), n).is_ok();
        assert!(ok("a/m.gguf") && !ok("note.txt") && !ok("../other.gguf") && !ok(&d.join("other.gguf").to_string_lossy()) && !ok("a/none.gguf"));
        assert!(files(&d.join("nowhere")).is_empty());
        std::fs::remove_dir_all(d).unwrap();
    }
}
