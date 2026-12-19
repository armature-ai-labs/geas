//! Runs pi0.5 on fixed inputs and writes every tap as raw little-endian files, for
//! `python/geas_vla/pi05_parity.py diff`. Usage:
//!   pi05_check MODEL.gguf IN_DIR OUT_DIR [--cpu] [--runs N]
use geas_vla::pi05::{Input, Pi05, Taps};
use std::path::{Path, PathBuf};

fn read<T: Copy + Default>(p: &Path) -> Vec<T> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let n = b.len() / std::mem::size_of::<T>();
    let mut v = vec![T::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
    v
}
fn write<T: Copy>(p: &Path, v: &[T]) {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    std::fs::write(p, b).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage: pi05_check MODEL.gguf IN_DIR OUT_DIR [--cpu] [--runs N]"); std::process::exit(2); }
    let (model, inp, out) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]), PathBuf::from(&a[3]));
    let cpu = a.iter().any(|x| x == "--cpu");
    let runs: usize = a.iter().position(|x| x == "--runs").map(|i| a[i + 1].parse().unwrap()).unwrap_or(3);
    std::fs::create_dir_all(&out).unwrap();

    let t = std::time::Instant::now();
    let m = Pi05::load(&model, cpu).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("loaded {} ({:.0} MB of weights) on {} in {:.1} s", model.display(), m.weight_bytes() as f64 / 1e6, m.be.name, t.elapsed().as_secs_f64());

    let images: Vec<f32> = read(&inp.join("images.f32"));
    let tokens: Vec<i32> = read(&inp.join("tokens.i32"));
    let mask: Vec<bool> = read::<u8>(&inp.join("mask.u8")).iter().map(|&x| x != 0).collect();
    let noise: Vec<f32> = read(&inp.join("noise.f32"));
    let px = 3 * m.hp.image_size * m.hp.image_size;
    let imgs: Vec<&[f32]> = images.chunks(px).collect();
    let input = Input { images: &imgs, tokens: &tokens, mask: &mask, noise: &noise };

    let mut taps = Taps::default();
    let (actions, first) = m.infer(&input, Some(&mut taps)).unwrap_or_else(|e| panic!("{e}"));
    write(&out.join("vision.f32"), &taps.vision.concat());
    write(&out.join("lang.f32"), &taps.lang);
    write(&out.join("keys.f32"), &taps.keys.concat());
    write(&out.join("values.f32"), &taps.values.concat());
    write(&out.join("v_first.f32"), &taps.v_first);
    write(&out.join("actions.f32"), &actions);

    let mut times = vec![first];
    for _ in 1..runs { times.push(m.infer(&input, None).unwrap().1); }
    let warm: Vec<_> = if times.len() > 1 { times[1..].to_vec() } else { times.clone() };
    let mean = |f: fn(&geas_vla::pi05::Timing) -> f64| warm.iter().map(f).sum::<f64>() / warm.len() as f64;
    let json = format!(
        "{{\"backend\": \"{}\", \"first_total_ms\": {:.1}, \"warm_runs\": {}, \"vision_ms\": {:.1}, \"prefill_ms\": {:.1}, \"ode_ms\": {:.1}, \"total_ms\": {:.1}}}",
        m.be.name, first.total_ms, warm.len(), mean(|t| t.vision_ms), mean(|t| t.prefill_ms), mean(|t| t.ode_ms), mean(|t| t.total_ms));
    std::fs::write(out.join("timing.json"), &json).unwrap();
    println!("{json}");
}
