// SPDX-License-Identifier: Apache-2.0
//! With a real model file: GEAS_LLM_MODEL=models/Qwen3.5-0.8B-BF16.gguf cargo test --release -p geas-llm -- --ignored

use geas_llm::engine::{Ask, Engine, Fail};
use serde_json::{json, Value};

fn engine() -> Engine {
    let f = std::env::var("GEAS_LLM_MODEL").expect("GEAS_LLM_MODEL must name a .gguf file");
    Engine::load(f.as_ref(), 4096, false).unwrap()
}

#[test]
#[ignore]
fn what_it_still_holds_changes_no_answer() {
    let tools = [json!({ "type": "function", "function": { "name": "walk", "description": "Walk a straight line", "parameters": { "type": "object",
        "properties": { "direction": { "type": "string", "enum": ["forward", "back"] }, "metres": { "type": "number" } }, "required": ["direction", "metres"] } } })];
    let say = |role: &str, t: &str| json!({ "role": role, "content": t });
    let s = say("system", "You steer a small robot. Use the tool to move it.");
    let call = json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "a", "type": "function", "function": { "name": "walk", "arguments": "{\"direction\":\"forward\",\"metres\":1}" } }] });
    let talks: [Vec<Value>; 5] = [
        vec![s.clone(), say("user", "Walk forward one metre")],
        vec![s.clone(), say("user", "Walk forward one metre"), call.clone(), json!({ "role": "tool", "tool_call_id": "a", "content": "reached" })],
        // Another way from the same start, then back to the first.
        vec![s.clone(), say("user", "Hello! What can you do?")],
        vec![s.clone(), say("user", "Walk forward one metre"), call, json!({ "role": "tool", "tool_call_id": "a", "content": "it fell" })],
        vec![say("user", "Count to five")],
    ];
    let mut one = engine();
    let mut held = 0;
    for m in &talks {
        let ask = Ask { messages: m, tools: &tools, warmth: 0.0, most: 60 };
        let (a, b) = (one.answer(&ask, || true).unwrap(), engine().answer(&ask, || true).unwrap());
        assert_eq!((&a.text, &a.calls), (&b.text, &b.calls));
        assert_eq!(b.held, 0);
        held += a.held;
        for (name, args) in &a.calls {
            assert!(name == "walk" && args["metres"].is_number() && ["forward", "back"].contains(&args["direction"].as_str().unwrap()), "{args}");
        }
    }
    assert!(held > 0);
    // Stopped in the middle, it goes on as if nothing had happened.
    let ask = Ask { messages: &talks[0], tools: &tools, warmth: 0.0, most: 60 };
    let mut left = 9;
    let cut = one.answer(&ask, || { left -= 1; left > 0 });
    assert_eq!(cut.err(), Some(Fail::Stopped));
    let (a, b) = (one.answer(&ask, || true).unwrap(), engine().answer(&ask, || true).unwrap());
    assert_eq!((a.text, a.calls), (b.text, b.calls));
}
