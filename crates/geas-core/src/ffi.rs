//! C ABI for Python (ctypes) and other languages. Buffers are owned by the env and stay at a
//! fixed address for its lifetime, so callers can wrap them once (numpy / torch, zero-copy).

use std::ffi::{c_char, CStr};

use crate::bam::{BamCfg, M6Params};
use crate::env::BatchEnv;
use crate::task::{TaskCfg, TaskKind};
use crate::task_file::TaskFile;

pub struct Handle {
    env: BatchEnv,
    term_names: std::ffi::CString,
    pool: rayon::ThreadPool,
    stats: [f64; 3], // finished episodes: count, sum of returns, (reserved)
}

fn cstr(p: *const c_char) -> String {
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Create a walking (Velocity-Flat) env. Kept for existing callers; see `ae_create_task`.
#[no_mangle]
pub extern "C" fn ae_create(
    model_xml: *const c_char,
    params_json: *const c_char,
    motor: *const c_char,
    num_envs: u32,
    num_threads: u32,
    chunks_per_thread: u32,
    seed: u64,
) -> *mut Handle {
    create(
        model_xml,
        params_json,
        motor,
        TaskCfg::for_kind(TaskKind::Velocity),
        num_envs,
        num_threads,
        chunks_per_thread,
        seed,
    )
}

/// Create an env for a task: a built-in name such as "velocity" or "standup", or the path of a task file
/// (.toml, docs/task-files.md). Returns null on error (stderr has why).
#[no_mangle]
pub extern "C" fn ae_create_task(
    model_xml: *const c_char,
    params_json: *const c_char,
    motor: *const c_char,
    task: *const c_char,
    num_envs: u32,
    num_threads: u32,
    chunks_per_thread: u32,
    seed: u64,
) -> *mut Handle {
    let cfg = match TaskFile::load(&cstr(task)) {
        Ok(t) => t.cfg,
        Err(e) => {
            eprintln!("geas_core: {e}");
            return std::ptr::null_mut();
        }
    };
    create(
        model_xml,
        params_json,
        motor,
        cfg,
        num_envs,
        num_threads,
        chunks_per_thread,
        seed,
    )
}

/// What a task is, as JSON: name, title, kind ("walk" or "get-up"), iterations, last_stage, command
/// ranges; or {"error": why}. Give the string back with `ae_string_free`.
#[no_mangle]
pub extern "C" fn ae_task_info(task: *const c_char) -> *mut c_char {
    let v = match TaskFile::load(&cstr(task)) {
        Ok(t) => t.info(),
        Err(e) => serde_json::json!({ "error": e }),
    };
    std::ffi::CString::new(v.to_string()).unwrap_or_default().into_raw()
}

#[no_mangle]
pub extern "C" fn ae_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { std::ffi::CString::from_raw(s) });
    }
}

#[allow(clippy::too_many_arguments)]
fn create(
    model_xml: *const c_char,
    params_json: *const c_char,
    motor: *const c_char,
    task_cfg: TaskCfg,
    num_envs: u32,
    num_threads: u32,
    chunks_per_thread: u32,
    seed: u64,
) -> *mut Handle {
    let params = match M6Params::from_json_file(&cstr(params_json)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("geas_core: {e}");
            return std::ptr::null_mut();
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads as usize)
        .build()
        .unwrap();
    let chunks = pool.current_num_threads() * chunks_per_thread.max(1) as usize;
    let xml = cstr(model_xml);
    let Some(bcfg) = BamCfg::by_name(&cstr(motor)) else {
        eprintln!("geas_core: unknown motor (use hd1910 or xl330)");
        return std::ptr::null_mut();
    };
    let env = pool.install(|| {
        BatchEnv::new(
            &xml,
            params,
            num_envs as usize,
            chunks,
            task_cfg,
            bcfg,
            seed,
        )
    });
    match env {
        Ok(env) => {
            let term_names = std::ffi::CString::new(env.term_names().join(",")).unwrap();
            Box::into_raw(Box::new(Handle {
                env,
                term_names,
                pool,
                stats: [0.0; 3],
            }))
        }
        Err(e) => {
            eprintln!("geas_core: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn ae_destroy(h: *mut Handle) {
    if !h.is_null() {
        unsafe { drop(Box::from_raw(h)) }
    }
}

/// dims = [num_envs, num_actions, obs_dim, critic_dim, episode_ticks]
#[no_mangle]
pub extern "C" fn ae_dims(h: *const Handle, dims: *mut u32) {
    let e = unsafe { &(*h).env };
    let d = unsafe { std::slice::from_raw_parts_mut(dims, 5) };
    d.copy_from_slice(&[
        e.num_envs as u32,
        e.layout.nj as u32,
        e.obs_dim as u32,
        e.critic_dim as u32,
        e.cfg.episode_ticks,
    ]);
}

#[no_mangle]
pub extern "C" fn ae_obs(h: *mut Handle) -> *mut f32 {
    unsafe { (*h).env.obs.as_mut_ptr() }
}
#[no_mangle]
pub extern "C" fn ae_critic(h: *mut Handle) -> *mut f32 {
    unsafe { (*h).env.critic.as_mut_ptr() }
}
#[no_mangle]
pub extern "C" fn ae_rew(h: *mut Handle) -> *mut f32 {
    unsafe { (*h).env.rew.as_mut_ptr() }
}
#[no_mangle]
pub extern "C" fn ae_done(h: *mut Handle) -> *mut u8 {
    unsafe { (*h).env.done.as_mut_ptr() }
}
#[no_mangle]
pub extern "C" fn ae_timeout(h: *mut Handle) -> *mut u8 {
    unsafe { (*h).env.timeout.as_mut_ptr() }
}

/// One control tick. `actions` holds num_envs * num_actions floats.
#[no_mangle]
pub extern "C" fn ae_step(h: *mut Handle, actions: *const f32) {
    let hh = unsafe { &mut *h };
    let n = hh.env.num_envs * hh.env.layout.nj;
    let a = unsafe { std::slice::from_raw_parts(actions, n) };
    let env = &mut hh.env;
    hh.pool.install(|| env.step(a));
    for r in env.finished_returns.drain(..) {
        hh.stats[0] += 1.0;
        hh.stats[1] += r;
    }
}

#[no_mangle]
pub extern "C" fn ae_reset(h: *mut Handle) {
    let hh = unsafe { &mut *h };
    let env = &mut hh.env;
    hh.pool.install(|| env.reset_all());
}

/// Read and clear finished-episode stats: out = [count, mean_return].
#[no_mangle]
pub extern "C" fn ae_take_episode_stats(h: *mut Handle, out: *mut f64) {
    let hh = unsafe { &mut *h };
    let o = unsafe { std::slice::from_raw_parts_mut(out, 2) };
    o[0] = hh.stats[0];
    o[1] = if hh.stats[0] > 0.0 {
        hh.stats[1] / hh.stats[0]
    } else {
        0.0
    };
    hh.stats = [0.0; 3];
}

#[no_mangle]
pub extern "C" fn ae_set_episode_ticks(h: *mut Handle, ticks: *const u32) {
    let hh = unsafe { &mut *h };
    let n = hh.env.num_envs;
    hh.env
        .set_episode_ticks(unsafe { std::slice::from_raw_parts(ticks, n) });
}

#[no_mangle]
pub extern "C" fn ae_get_episode_ticks(h: *const Handle, out: *mut u32) {
    let hh = unsafe { &*h };
    let t = hh.env.episode_ticks();
    unsafe { std::slice::from_raw_parts_mut(out, t.len()) }.copy_from_slice(&t);
}

/// Comma-separated reward term names for this env's task (valid for the handle's lifetime).
#[no_mangle]
pub extern "C" fn ae_term_names(h: *const Handle) -> *const c_char {
    unsafe { (*h).term_names.as_ptr() }
}

/// Mean weighted reward terms since the last call (one value per name in `ae_term_names`).
#[no_mangle]
pub extern "C" fn ae_take_term_means(h: *mut Handle, ticks: u64, out: *mut f64) {
    let hh = unsafe { &mut *h };
    let v = hh.env.take_term_means(ticks);
    let o = unsafe { std::slice::from_raw_parts_mut(out, v.len()) };
    for (i, (_, x)) in v.iter().enumerate() {
        o[i] = *x;
    }
}

/// Resume helper: set the curriculum counter to `step` env ticks; it keeps advancing from there.
#[no_mangle]
pub extern "C" fn ae_set_common_step(h: *mut Handle, step: u64) {
    unsafe { (*h).env.set_common_step(step) }
}

/// Evaluation helper: set the curriculum to `step` env ticks and freeze it.
#[no_mangle]
pub extern "C" fn ae_freeze_curriculum_at(h: *mut Handle, step: u64) {
    unsafe { (*h).env.freeze_curriculum_at(step) }
}

/// Stand-up reset mix (4 doubles: face down, face up, sitting, standing). Applies from the next reset.
#[no_mangle]
pub extern "C" fn ae_set_ground_mix(h: *mut Handle, mix: *const f64) {
    let m = unsafe { std::slice::from_raw_parts(mix, 4) };
    unsafe { (*h).env.set_ground_mix([m[0], m[1], m[2], m[3]]) }
}

/// Per env (trunk z in m, tilt in deg): writes 2 * num_envs doubles.
#[no_mangle]
pub extern "C" fn ae_root_z_tilt(h: *const Handle, out: *mut f64) {
    let hh = unsafe { &*h };
    let o = unsafe { std::slice::from_raw_parts_mut(out, 2 * hh.env.num_envs) };
    hh.env.root_z_tilt(o);
}

/// Number of qpos values per env (MuJoCo model nq).
#[no_mangle]
pub extern "C" fn ae_nq(h: *const Handle) -> u32 {
    unsafe { (*h).env.nq() as u32 }
}

/// Copy env `index`'s qpos into `out` (ae_nq doubles). Returns 1 on success, 0 for a bad index.
#[no_mangle]
pub extern "C" fn ae_qpos(h: *const Handle, index: u32, out: *mut f64) -> u8 {
    let hh = unsafe { &*h };
    let o = unsafe { std::slice::from_raw_parts_mut(out, hh.env.nq()) };
    hh.env.env_qpos(index as usize, o) as u8
}

/// Switch the env to Geas GPU physics (macOS builds with the `gpu` feature). Resets every env.
/// Returns 1 on success, 0 if unavailable or on error (stderr has why).
#[no_mangle]
pub extern "C" fn ae_enable_gpu(h: *mut Handle) -> u8 {
    let hh = unsafe { &mut *h };
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        let env = &mut hh.env;
        match hh.pool.install(|| env.enable_gpu()) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("geas_core: GPU physics unavailable: {e}");
                0
            }
        }
    }
    #[cfg(not(all(feature = "gpu", target_os = "macos")))]
    {
        let _ = hh;
        eprintln!("geas_core: built without the gpu feature");
        0
    }
}

/// Turn off body mass / inertia / CoM randomisation (for CPU vs GPU comparisons). Resets every env.
#[no_mangle]
pub extern "C" fn ae_disable_body_dr(h: *mut Handle) {
    let hh = unsafe { &mut *h };
    let env = &mut hh.env;
    hh.pool.install(|| env.disable_body_dr());
}

/// Fix the command delay at `lag` substeps (paired checks). Call before `ae_enable_gpu`.
#[no_mangle]
pub extern "C" fn ae_set_fixed_act_delay(h: *mut Handle, lag: u32) {
    unsafe { (*h).env.set_fixed_act_delay(lag as usize) }
}

/// Give every env its own command (7 numbers each: 3 speeds, 4 head angles), held until it resets.
/// CPU physics only. See `BatchEnv::set_commands`.
#[no_mangle]
pub extern "C" fn ae_set_commands(h: *mut Handle, all: *const f64) {
    let env = unsafe { &mut (*h).env };
    let all = unsafe { std::slice::from_raw_parts(all, 7 * env.num_envs) };
    env.set_commands(all);
}

/// Re-seed every env's random stream and reset every env; `nudge` is added to each env's first
/// velocity (0 for none). See `BatchEnv::reseed`.
#[no_mangle]
pub extern "C" fn ae_reseed(h: *mut Handle, seed: u64, nudge: f64) {
    let hh = unsafe { &mut *h };
    let env = &mut hh.env;
    hh.pool.install(|| env.reseed(seed, nudge));
}
