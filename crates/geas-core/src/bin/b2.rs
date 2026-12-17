//! Armature Gym benchmark B2: full env step for Velocity-Flat-MicroDuck-HD1910, in Rust.
//! Physics + BAM M6 actuator every substep + actuator delay + sensors + 61-dim actor obs
//! + 15 reward terms + terminations + resets + domain randomisation.
//! Actions: random (uniform +-0.2 rad around the default pose), standing in for a policy.
//!
//! armature-b2 --model scene_walk.xml --params 1910_m6.json [--envs 64,256,1024,4096]
//!             [--threads 0] [--seconds 5] [--chunks-per-thread 4] [--label name]

use std::time::{Duration, Instant};

use geas_core::bam::{BamCfg, M6Params};
use geas_core::env::BatchEnv;
use geas_core::math::Rng;
use geas_core::task::TaskCfg;

fn list(s: &str) -> Vec<usize> {
    s.split(',')
        .map(|x| x.trim().parse().expect("number list"))
        .collect()
}

fn main() {
    let mut model = String::new();
    let mut params = String::new();
    let mut envs = vec![64, 256, 1024, 4096];
    let mut threads = vec![0usize];
    let mut seconds = 5.0f64;
    let mut cpt = 4usize;
    let mut label = "rust-env-b2".to_string();
    let mut motor = "hd1910".to_string();
    let mut task = "velocity".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().unwrap_or_default();
        match k.as_str() {
            "--model" => model = v,
            "--params" => params = v,
            "--envs" => envs = list(&v),
            "--threads" => threads = list(&v),
            "--seconds" => seconds = v.parse().unwrap(),
            "--chunks-per-thread" => cpt = v.parse().unwrap(),
            "--label" => label = v,
            "--motor" => motor = v,
            "--task" => task = v,
            _ => {
                eprintln!("unknown arg {k}");
                std::process::exit(2)
            }
        }
    }
    if model.is_empty() || params.is_empty() {
        eprintln!("usage: armature-b2 --model scene_walk.xml --params 1910_m6.json [...]");
        std::process::exit(2);
    }
    let p = M6Params::from_json_file(&params).expect("params");

    eprintln!(
        "{:>7} {:>7} {:>15} {:>10} {:>9} {:>12}",
        "envs", "threads", "env steps/s", "ms/tick", "episodes", "mean return"
    );
    for &t in &threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        let nthreads = pool.current_num_threads();
        for &n in &envs {
            pool.install(|| {
                let mut env = BatchEnv::new(&model, p.clone(), n, nthreads * cpt, TaskCfg::for_name(&task).expect("--task velocity|standup|standup-roll"), BamCfg::by_name(&motor).expect("--motor hd1910|xl330"), 7)
                    .expect("env");
                let nj = env.layout.nj;
                let mut rng = Rng::seeded(99);
                let mut actions = vec![0.0f32; n * nj];
                let tick = |env: &mut BatchEnv, rng: &mut Rng, actions: &mut Vec<f32>| {
                    for a in actions.iter_mut() {
                        *a = rng.uniform(-0.2, 0.2) as f32;
                    }
                    env.step(actions);
                };
                let warm = Instant::now();
                while warm.elapsed() < Duration::from_millis(500) {
                    tick(&mut env, &mut rng, &mut actions);
                }
                env.finished_returns.clear();
                let _ = env.take_term_means(1);
                let start = Instant::now();
                let mut ticks = 0u64;
                let mut rew_sum = 0.0f64;
                while start.elapsed().as_secs_f64() < seconds {
                    tick(&mut env, &mut rng, &mut actions);
                    rew_sum += env.rew.iter().map(|&x| x as f64).sum::<f64>();
                    ticks += 1;
                }
                let secs = start.elapsed().as_secs_f64();
                let sps = ticks as f64 * n as f64 / secs;
                let eps = env.finished_returns.len();
                let mean_ret = if eps > 0 { env.finished_returns.iter().sum::<f64>() / eps as f64 } else { f64::NAN };
                let finite = env.obs.iter().all(|x| x.is_finite());
                let terms = env.take_term_means(ticks);
                let total_ticks = ticks as f64 * n as f64;
                let mean_len = if eps > 0 { total_ticks / eps as f64 } else { f64::NAN };
                eprintln!(
                    "{:>7} {:>7} {:>15.0} {:>10.3} {:>9} {:>12.3}{}",
                    n, nthreads, sps, 1000.0 * secs / ticks as f64, eps, mean_ret,
                    if finite { "" } else { "  NON-FINITE OBS" }
                );
                println!(
                    "{}",
                    serde_json::json!({
                        "bench": "B2", "backend": label, "motor": motor, "task": task, "model": model, "envs": n, "threads": nthreads,
                        "seconds": secs, "env_steps_per_s": sps, "ms_per_tick": 1000.0 * secs / ticks as f64,
                        "episodes": eps, "mean_episode_return": mean_ret,
                        "mean_reward_per_step": rew_sum / (ticks as f64 * n as f64),
                        "obs_dim": env.obs_dim, "obs_finite": finite, "mean_episode_len_ticks": mean_len,
                        "terms_per_step": terms.iter().map(|(k, v)| (k.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>(),
                    })
                );
            });
        }
    }
}
