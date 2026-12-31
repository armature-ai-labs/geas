// SPDX-License-Identifier: Apache-2.0
//! The local service on its own, to use Geas's screens in a browser while working on them. The app has it built in.
//!
//!   cargo run -- [--port N] [--data DIR] [--ui DIR] [--lan] [--smoke-test]

use std::path::PathBuf;

use geas_service::{default_data_dir, smoke_test, start, Build, Options};

fn main() {
    if let Err(e) = run() {
        eprintln!("geas-service: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut o = Options::new(
        default_data_dir(),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ui"),
        Build { version: env!("CARGO_PKG_VERSION").into(), ..Build::default() },
    );
    o.token = std::env::var("ARMATURE_STUDIO_TOKEN").ok();
    let mut smoke = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--port" => o.port = value()?.parse().map_err(|_| "--port takes a number")?,
            "--data" => o.data = value()?.into(),
            "--ui" => o.ui = value()?.into(),
            "--lan" => o.lan = true,
            "--smoke-test" => smoke = true,
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if smoke {
        println!("{}", smoke_test(o.ui, o.build)?);
        return Ok(());
    }
    let s = start(o)?;
    println!("Geas in your browser: {}  (Ctrl+C stops it)", s.url());
    loop {
        std::thread::park();
    }
}
