// SPDX-License-Identifier: Apache-2.0
//! For comparing pictures with other engines. Writes numbers as raw f32.
//! see_check eyes FILE PICTURE OUT: what the picture part makes of it, without changing its size more than needed.
//! see_check find FOLDER OUT < JSON lines, each a text or {"picture": file}: one vector for each line.
//! see_check pieces FOLDER < JSON lines of text: their token numbers.
//! see_check ask MODEL EYES PICTURE WHAT...: how sure it is that each is in the picture.

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use geas_llm::{engine::Engine, eyes::Eyes, picture::Picture, siglip::Siglip, spm::Pieces};
use geas_vla::ggml::Backends;

fn main() {
    let a: Vec<String> = std::env::args().filter(|x| x != "--cpu").collect();
    let cpu = std::env::args().any(|x| x == "--cpu");
    let lines = || std::io::stdin().lock().lines().map_while(Result::ok).map(|l| serde_json::from_str::<serde_json::Value>(&l).unwrap());
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let open = |p: &str| Picture::open(&std::fs::read(p).unwrap()).unwrap();
    match a[1].as_str() {
        "eyes" => {
            let e = Eyes::load(Path::new(&a[2]), Arc::new(Backends::new(cpu))).unwrap();
            let p = open(&a[3]);
            e.see(&p, 1 << 24).unwrap();
            let t = Instant::now();
            let s = e.see(&p, 1 << 24).unwrap();
            eprintln!("{} x {} words, {:.0} ms", s.wide, s.high, t.elapsed().as_secs_f64() * 1e3);
            std::fs::write(&a[4], raw(&s.rows)).unwrap();
        }
        "find" => {
            let f = Siglip::load(Path::new(&a[2]), Arc::new(Backends::new(cpu))).unwrap();
            let mut out = std::fs::File::create(&a[3]).unwrap();
            let (mut n, t) = (0, Instant::now());
            for v in lines() {
                n += 1;
                let v = match v.as_str() {
                    Some(s) => f.words(s),
                    None => f.picture(&open(v["picture"].as_str().unwrap())),
                };
                out.write_all(&raw(&v)).unwrap();
            }
            eprintln!("{:.1} ms each", t.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
        "pieces" => {
            let p = Pieces::load(&Path::new(&a[2]).join("tokenizer.model")).unwrap();
            lines().for_each(|v| println!("{:?}", p.encode(v.as_str().unwrap())));
        }
        "ask" => {
            let mut e = Engine::load(Path::new(&a[2]), 1024, cpu).unwrap();
            e.open_eyes(Path::new(&a[3])).unwrap();
            let p = std::fs::read(&a[4]).unwrap();
            for w in &a[5..] {
                let t = Instant::now();
                let s = e.look(&p, w).unwrap();
                println!("{s:.3} {w} ({:.0} ms)", t.elapsed().as_secs_f64() * 1e3);
            }
        }
        _ => panic!("eyes, find, pieces or ask"),
    }
}
