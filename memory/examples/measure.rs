// SPDX-License-Identifier: Apache-2.0
//! `measure PICTURES VECTORS SIZE FOLDER lance|plain [--quick]`: how fast this memory is with these pictures.
//! PICTURES holds each picture after its length (4 bytes, little-endian); VECTORS holds SIZE numbers for each.
//! FOLDER must not exist. `--quick` does not wait for the disk after each moment.

use std::time::Instant;

use geas_memory::{Kind, Look, Memory, Moment};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn middle(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    format!("{:.2} ms (slowest in a hundred {:.2})", v[v.len() / 2], v[v.len() * 99 / 100])
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (all, v, size) = (std::fs::read(&a[0])?, std::fs::read(&a[1])?, a[2].parse::<usize>()?);
    let (kind, sure) = (if a[4] == "plain" { Kind::Plain } else { Kind::Lance }, a.get(5).is_none());
    let vectors: Vec<Vec<f32>> = v.chunks_exact(size * 4).map(|v| v.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect()).collect();
    let (mut pictures, mut rest) = (Vec::new(), &all[..]);
    while let Some((n, r)) = rest.split_first_chunk::<4>() {
        let (p, r) = r.split_at(u32::from_le_bytes(*n) as usize);
        pictures.push(p);
        rest = r;
    }
    if std::path::Path::new(&a[3]).exists() {
        return Err("the folder exists already".into());
    }
    let n = vectors.len();
    let mut m = Memory::open_with(&a[3], kind, sure)?;
    let (begun, mut t, mut ids) = (Instant::now(), Vec::new(), Vec::new());
    for (i, v) in vectors.iter().enumerate() {
        let (w, v, p) = (Moment { time: 1_766_747_348.0 + i as f64 * 0.07, place: Some([i as f64 * 0.01, 0.0, 0.0]), ..Moment::default() }, v.clone(), pictures[i % pictures.len()].to_vec());
        let b = Instant::now();
        ids.push(m.add(w, Some(("random", v)), Some(p))?);
        t.push(ms(b));
    }
    println!("{kind:?}, {n} moments, {}", if sure { "each on the disk before the next" } else { "not waiting for the disk" });
    println!("store one:       {}; all in {:.1} s", middle(t), begun.elapsed().as_secs_f64());
    drop(m);
    let b = Instant::now();
    let mut m = Memory::open(&a[3], kind)?;
    println!("open:            {:.0} ms", ms(b));
    println!("on disk:         {:.1} MB, pictures alone {:.1}", m.stats().bytes as f64 / 1e6, (0..n).map(|i| pictures[i % pictures.len()].len()).sum::<usize>() as f64 / 1e6);
    let (mut t, mut p) = (Vec::new(), Vec::new());
    for i in 0..200 {
        let q = vectors[i * 7919 % n].iter().zip(&vectors[i * 104_729 % n]).map(|(a, b)| a + b * 0.5).collect();
        let b = Instant::now();
        let h = m.recall(&Look { vector: Some(q), ..Look::default() })?;
        t.push(ms(b));
        assert_eq!(h[0].moment.id, ids[i * 7919 % n]);
        let b = Instant::now();
        for h in &h[..3] {
            let at = ids.binary_search(&h.moment.id).unwrap();
            assert!(m.picture(h.moment.id)?.as_deref() == Some(pictures[at % pictures.len()]));
        }
        p.push(ms(b));
    }
    println!("find 5:          {}\nread 3 pictures: {}", middle(t), middle(p));
    let mut t = Vec::new();
    for i in 1..=20 {
        let b = Instant::now();
        assert_eq!(m.forget(&[ids[i * n / 22]])?, 1);
        t.push(ms(b));
    }
    println!("forget one:      {}", middle(t));
    Ok(())
}
