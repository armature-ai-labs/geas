//! Route one request the way the Models page does, and print Commutator's answer as JSON:
//!   cargo run --example route -- "pick up the red cup" so101
//!   cargo run --example route -- --overview
use armature_core::models::{self, Models};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let m = Models::load(&models::user_config_path());
    if args.first().map(String::as_str) == Some("--overview") {
        println!("{}", serde_json::to_string_pretty(&m.overview(|_| false)).unwrap());
        return;
    }
    let instruction = args.first().cloned().unwrap_or_else(|| "pick up the red cup".into());
    let kind = args.get(1).map(String::as_str).or(Some("so101"));
    let body = serde_json::json!({ "instruction": instruction, "observations": ["rgb", "proprio"], "control_hz": 30 });
    match m.request(body, kind, false, &[]) {
        Ok(req) => {
            let r = m.route(&req);
            eprintln!("{}", models::summary(&req, &r));
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "route": r, "stopped": false, "embodiment": req.embodiment })).unwrap());
        }
        Err(e) => eprintln!("{e}"),
    }
}
