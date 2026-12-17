//! Armature Gym, benchmark B1: raw batched MuJoCo physics on CPU.
//!
//! N independent copies of the robot share one compiled MjModel. Every control tick
//! (50 Hz with the defaults) each env gets a new position target (stand pose plus
//! random noise, a stand-in for a policy), then steps `decimation` physics steps.
//! Envs that fall or time out are reset to the stand keyframe. Envs are spread over
//! a rayon thread pool, one MjData per env, no Python anywhere in the loop.
//!
//! Output: one JSON line per (envs, threads) config on stdout, plus a summary table on stderr.

use std::sync::Arc;
use std::time::{Duration, Instant};

use mujoco_rs::prelude::*;
use rayon::prelude::*;

struct Args {
    model: String,
    envs: Vec<usize>,
    threads: Vec<usize>,
    seconds: f64,
    decimation: usize,
    timestep: f64,
    iterations: i32,
    ls_iterations: i32,
    keyframe: String,
    noise: f64,
    fall_height: f64,
    max_ticks: u32,
    label: String,
}

fn usage() -> ! {
    eprintln!(
        "geas-bench --model scene.xml [--envs 1,64,256,1024,4096] [--threads 0] [--seconds 5]\n\
         \x20 [--decimation 4] [--timestep 0.005] [--iterations 10] [--ls-iterations 20]\n\
         \x20 [--keyframe STAND] [--noise 0.3] [--fall-height 0.05] [--max-ticks 1000] [--label name]\n\
         --threads takes a list; 0 means all logical cores."
    );
    std::process::exit(2)
}

fn parse_list(s: &str) -> Vec<usize> {
    s.split(',')
        .map(|x| x.trim().parse().unwrap_or_else(|_| usage()))
        .collect()
}

fn parse_args() -> Args {
    let mut a = Args {
        model: String::new(),
        envs: vec![1, 64, 256, 1024, 4096],
        threads: vec![0],
        seconds: 5.0,
        decimation: 4,
        timestep: 0.005,
        iterations: 10,
        ls_iterations: 20,
        keyframe: "STAND".into(),
        noise: 0.3,
        fall_height: 0.05,
        max_ticks: 1000,
        label: "mujoco-cpu-rust".into(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| usage());
        match k.as_str() {
            "--model" => a.model = v(),
            "--envs" => a.envs = parse_list(&v()),
            "--threads" => a.threads = parse_list(&v()),
            "--seconds" => a.seconds = v().parse().unwrap_or_else(|_| usage()),
            "--decimation" => a.decimation = v().parse().unwrap_or_else(|_| usage()),
            "--timestep" => a.timestep = v().parse().unwrap_or_else(|_| usage()),
            "--iterations" => a.iterations = v().parse().unwrap_or_else(|_| usage()),
            "--ls-iterations" => a.ls_iterations = v().parse().unwrap_or_else(|_| usage()),
            "--keyframe" => a.keyframe = v(),
            "--noise" => a.noise = v().parse().unwrap_or_else(|_| usage()),
            "--fall-height" => a.fall_height = v().parse().unwrap_or_else(|_| usage()),
            "--max-ticks" => a.max_ticks = v().parse().unwrap_or_else(|_| usage()),
            "--label" => a.label = v(),
            "-h" | "--help" => usage(),
            _ => usage(),
        }
    }
    if a.model.is_empty() {
        usage()
    }
    a
}

/// Small fast RNG (xorshift64*), one per env, so runs are reproducible and lock-free.
struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

struct Env {
    data: MjData<Arc<MjModel>>,
    rng: Rng,
    ticks: u32,
    resets: u64,
}

fn find_keyframe(model: &MjModel, name: &str) -> usize {
    let nkey = model.ffi().nkey as usize;
    for k in 0..nkey {
        let adr = unsafe { *model.ffi().name_keyadr.add(k) } as usize;
        let cname = unsafe { std::ffi::CStr::from_ptr(model.ffi().names.add(adr)) };
        if cname.to_str().map(|s| s == name).unwrap_or(false) {
            return k;
        }
    }
    eprintln!("keyframe '{name}' not found, using keyframe 0");
    0
}

fn main() {
    let args = parse_args();

    let mut model = MjModel::from_xml(&args.model).unwrap_or_else(|e| {
        eprintln!("could not load {}: {e:?}", args.model);
        std::process::exit(1)
    });
    model.opt_mut().timestep = args.timestep;
    model.opt_mut().iterations = args.iterations;
    model.opt_mut().ls_iterations = args.ls_iterations;
    let key = find_keyframe(&model, &args.keyframe);
    let (nq, nv, nu) = (model.ffi().nq, model.ffi().nv, model.ffi().nu);
    let model = Arc::new(model);

    // Stand-pose control from the keyframe, the centre of the random "policy".
    let stand_ctrl: Vec<f64> = {
        let mut d = MjData::new(model.clone());
        d.reset_keyframe(key).expect("keyframe");
        d.ctrl().to_vec()
    };

    eprintln!(
        "model {}  nq={nq} nv={nv} nu={nu}  dt={} decimation={} (control {:.0} Hz)  iterations={}/{}",
        args.model,
        args.timestep,
        args.decimation,
        1.0 / (args.timestep * args.decimation as f64),
        args.iterations,
        args.ls_iterations
    );
    eprintln!(
        "{:>7} {:>7} {:>15} {:>15} {:>10} {:>9}",
        "envs", "threads", "physics st/s", "env st/s(ctl)", "ms/tick", "resets"
    );

    for &threads in &args.threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let nthreads = pool.current_num_threads();
        for &n in &args.envs {
            let mut envs: Vec<Env> = (0..n)
                .map(|i| {
                    let mut data = MjData::new(model.clone());
                    data.reset_keyframe(key).expect("keyframe");
                    Env {
                        data,
                        rng: Rng(0x9E3779B97F4A7C15 ^ ((i as u64 + 1) * 0xBF58476D1CE4E5B9)),
                        ticks: 0,
                        resets: 0,
                    }
                })
                .collect();

            let tick = |envs: &mut Vec<Env>| {
                envs.par_iter_mut().for_each(|e| {
                    {
                        let ctrl = e.data.ctrl_mut();
                        for (j, c) in ctrl.iter_mut().enumerate() {
                            *c = stand_ctrl[j] + e.rng.uniform(-args.noise, args.noise);
                        }
                    }
                    for _ in 0..args.decimation {
                        e.data.step();
                    }
                    e.ticks += 1;
                    let z = e.data.qpos()[2];
                    if z < args.fall_height || e.ticks >= args.max_ticks || !z.is_finite() {
                        e.data.reset_keyframe(key).expect("keyframe");
                        e.ticks = 0;
                        e.resets += 1;
                    }
                });
            };

            pool.install(|| {
                // Warm-up: caches, thread spin-up, first contacts.
                let warm = Instant::now();
                while warm.elapsed() < Duration::from_millis(500) {
                    tick(&mut envs);
                }
                for e in envs.iter_mut() {
                    e.resets = 0;
                }

                let start = Instant::now();
                let mut ticks: u64 = 0;
                while start.elapsed().as_secs_f64() < args.seconds {
                    tick(&mut envs);
                    ticks += 1;
                }
                let secs = start.elapsed().as_secs_f64();
                let env_steps = ticks as f64 * n as f64;
                let phys_steps = env_steps * args.decimation as f64;
                let resets: u64 = envs.iter().map(|e| e.resets).sum();

                eprintln!(
                    "{:>7} {:>7} {:>15.0} {:>15.0} {:>10.3} {:>9}",
                    n,
                    nthreads,
                    phys_steps / secs,
                    env_steps / secs,
                    1000.0 * secs / ticks as f64,
                    resets
                );
                println!(
                    "{}",
                    serde_json::json!({
                        "bench": "B1",
                        "backend": args.label,
                        "model": args.model,
                        "envs": n,
                        "threads": nthreads,
                        "seconds": secs,
                        "timestep": args.timestep,
                        "decimation": args.decimation,
                        "iterations": args.iterations,
                        "ls_iterations": args.ls_iterations,
                        "physics_steps_per_s": phys_steps / secs,
                        "env_steps_per_s": env_steps / secs,
                        "ms_per_tick": 1000.0 * secs / ticks as f64,
                        "resets": resets,
                    })
                );
            });
        }
    }
}
