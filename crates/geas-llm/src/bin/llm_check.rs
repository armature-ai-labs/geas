// SPDX-License-Identifier: Apache-2.0
//! For comparing with other engines. llm_check MODEL.gguf encode < JSON-lines of text: token lists.
//! llm_check MODEL.gguf chat < JSON-lines of {messages, tools}: token lists.
//! llm_check MODEL.gguf logits OUT.f32 [--cpu] [--split N] < one JSON list of tokens: what it expects after the last
//! N tokens, one by one. llm_check MODEL.gguf speed [--cpu]: words a second.

use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::time::Instant;

use geas_llm::{chat, model::Llm, tokenizer::Tokenizer};
use geas_vla::gguf::Gguf;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, cpu) = (Path::new(&a[1]), a.iter().any(|x| x == "--cpu"));
    let split: usize = a.iter().position(|x| x == "--split").map_or(8, |n| a[n + 1].parse().unwrap());
    let lines = || std::io::stdin().lock().lines().map_while(Result::ok).map(|l| serde_json::from_str::<serde_json::Value>(&l).unwrap());
    match a[2].as_str() {
        "encode" | "chat" => {
            let t = Tokenizer::load(&Gguf::head(path).unwrap()).unwrap();
            for v in lines() {
                let mut ids = Vec::new();
                match v.as_str() {
                    Some(s) => t.encode(s, &mut ids),
                    None => ids = chat::tokens(&t, v["messages"].as_array().unwrap(), v["tools"].as_array().unwrap_or(&vec![])).unwrap(),
                }
                println!("{ids:?}");
            }
        }
        "logits" => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).unwrap();
            let ids: Vec<u32> = serde_json::from_str(&s).unwrap();
            let mut m = Llm::load(path, ids.len() + 1, 1, cpu).unwrap();
            let mut out = std::fs::File::create(&a[3]).unwrap();
            let mut put = |l: &[f32]| out.write_all(&l.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let cut = ids.len() - split;
            put(m.read(&ids[..cut], || true).unwrap());
            m.keep(0);
            // Read on, go back, read on again: both times the same.
            m.read(&ids[cut..], || true).unwrap();
            m.back(0, cut);
            for id in &ids[cut..] {
                put(m.read(&[*id], || true).unwrap());
            }
            eprintln!("{} on {}", ids.len(), m.be.name);
        }
        "speed" => {
            let t = Instant::now();
            let mut m = Llm::load(path, 4096, 1, cpu).unwrap();
            eprintln!("loaded in {:.1} s on {}", t.elapsed().as_secs_f64(), m.be.name);
            for round in 0..4 {
                m.clear();
                let t = Instant::now();
                m.read(&vec![1000; 2048], || true).unwrap();
                let read = 2048.0 / t.elapsed().as_secs_f64();
                let t = Instant::now();
                for _ in 0..128 {
                    m.read(&[1000], || true).unwrap();
                }
                if round > 0 {
                    println!("read {read:.0} tokens a second, write {:.1}", 128.0 / t.elapsed().as_secs_f64());
                }
            }
        }
        _ => panic!("encode, chat, logits or speed"),
    }
}
