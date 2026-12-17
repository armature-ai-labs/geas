// SPDX-License-Identifier: Apache-2.0
// Portions of this file follow MuJoCo (Copyright 2021 DeepMind Technologies Limited) and MuJoCo Warp
// (Copyright 2025 The Newton Developers, incl. the lucidrains Metal/MLX backend) designs, Apache License 2.0.
// See NOTICE.
//! Metal Shading Language generator: one source per model, one SIMD group (32 lanes) per world.
//!
//! The model's tables become `constant` arrays and its sizes become compile-time constants, so the
//! Metal compiler sees fixed loop bounds. Float32 throughout. Kernels:
//!
//! * `geas_kin_crb` (phase 0): mj_kinematics, mj_comPos, mj_crb (dense mass matrix).
//! * `geas_step` (phase 1a): the contact-free physics step. Per sub-step: the stages above, then
//!   mj_comVel, mj_rne (bias forces), passive damping and stiffness, joint actuators, the mass
//!   matrix LDL factorisation along the dof tree, and Euler or implicitfast integration.
//!   Constraints (contacts, limits, dof friction) and the solver come in phase 1b/1c.

use std::fmt::Write;

use crate::model::Tables;

pub const KERNEL: &str = "geas_kin_crb";
pub const KERNEL_STEP: &str = "geas_step";
/// Threads per threadgroup (one SIMD group). Each world runs on a team of `team()` lanes, so
/// one SIMD group holds 32 / team() worlds.
pub const LANES: usize = 32;

/// Lanes per world: GEAS_TEAM = 32 (default), 16, 8, 4, 2 or 1 (one thread per world).
pub fn team() -> usize {
    match std::env::var("GEAS_TEAM")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
    {
        Some(t @ (1 | 2 | 4 | 8 | 16 | 32)) => t,
        _ => 32,
    }
}

/// Rewrite generated kernels for teams: each kernel's `w` and `lane` come from the threadgroup
/// and thread index (WPG worlds per threadgroup), and each threadgroup variable becomes one per
/// team. With 32 lanes per world this changes nothing. Idempotent.
pub fn teamify(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 4096);
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        let t = l.trim();
        if t.starts_with("uint w [[threadgroup_position_in_grid]]")
            && i + 2 < lines.len()
            && lines[i + 1]
                .trim()
                .starts_with("ushort lane [[thread_index_in_threadgroup]])")
            && lines[i + 2].trim() == "{"
        {
            let ind = &l[..l.len() - l.trim_start().len()];
            out.push_str(&format!(
                "{ind}uint tg_ [[threadgroup_position_in_grid]],\n"
            ));
            out.push_str(&format!(
                "{ind}ushort tid_ [[thread_index_in_threadgroup]])\n{{\n"
            ));
            out.push_str("    const ushort lane = tid_ % LANES;\n    const uint w = tg_ * WPG + tid_ / LANES;\n");
            i += 3;
            continue;
        }
        // Threadgroup variable declarations (kernel scope only: no pointers, references or '=').
        // Pointers (`threadgroup T* p`) are skipped; array sizes may contain '*' (NV * NV).
        let is_decl = |t: &str| {
            let rest = &t["threadgroup ".len()..t.len() - 1];
            match rest.split_once(' ') {
                Some((ty, d)) => !ty.contains('*') && !d.trim_start().starts_with('*'),
                None => false,
            }
        };
        if t.starts_with("threadgroup ")
            && t.ends_with(';')
            && !t.contains('&')
            && !t.contains('=')
            && !t.contains("WPG")
            && is_decl(t)
        {
            let rest = &t["threadgroup ".len()..t.len() - 1];
            let (ty, decls) = rest.split_once(' ').unwrap();
            for d in decls.split(',') {
                let d = d.trim();
                if let Some((name, dims)) = d.split_once('[') {
                    let dims = dims.trim_end_matches(']');
                    out.push_str(&format!("    threadgroup {ty} {name}_t[WPG][{dims}];\n    threadgroup {ty}* {name} = {name}_t[tid_ / LANES];\n"));
                } else {
                    out.push_str(&format!("    threadgroup {ty} {d}_t[WPG];\n    threadgroup {ty}& {d} = {d}_t[tid_ / LANES];\n"));
                }
            }
            i += 1;
            continue;
        }
        out.push_str(l);
        out.push('\n');
        i += 1;
    }
    out
}

/// SIMD groups per threadgroup: GEAS_TGS = 1 (default), 2, 4 or 8.
pub fn tg_simds() -> usize {
    match std::env::var("GEAS_TGS")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
    {
        Some(t @ (1 | 2 | 4 | 8)) => t,
        _ => 1,
    }
}

fn define_of(src: &str, name: &str) -> Option<usize> {
    let key = format!("#define {name} ");
    src.lines().find_map(|l| {
        l.trim()
            .strip_prefix(key.as_str())
            .and_then(|x| x.trim().parse::<usize>().ok())
    })
}

/// (worlds per threadgroup, threads per threadgroup) for a source, from its LANES and TGS defines.
pub fn wpg_of(src: &str) -> (usize, usize) {
    let lanes = define_of(src, "LANES").unwrap_or(32);
    let tgs = define_of(src, "TGS").unwrap_or(1);
    (tgs * 32 / lanes, tgs * 32)
}

fn floats(v: &[f64]) -> String {
    if v.is_empty() {
        return "0.0f".into();
    }
    v.iter()
        .map(|x| format!("{:.9e}f", *x as f32))
        .collect::<Vec<_>>()
        .join(", ")
}
fn ints(v: &[i32]) -> String {
    if v.is_empty() {
        return "0".into();
    }
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn generate(t: &Tables) -> String {
    let lw = t.level_width();
    let nlev = t.levels.len();
    let mut levels = Vec::new();
    for l in &t.levels {
        for k in 0..lw {
            levels.push(*l.get(k).unwrap_or(&-1));
        }
    }
    let mut child_start = vec![0i32];
    let mut child_list = Vec::new();
    for c in &t.children {
        child_list.extend(c.iter().copied());
        child_start.push(child_list.len() as i32);
    }
    // Bodies in each body's subtree (itself first), for the one-wave subtree com and CRB.
    let mut sub_ptr = vec![0i32];
    let mut sub_idx = Vec::new();
    for b in 0..t.nbody {
        for c in 0..t.nbody {
            let mut x = c as i32;
            while x > 0 && x as usize != b {
                x = t.body_parent[x as usize];
            }
            if x as usize == b || (b == 0) {
                sub_idx.push(c as i32);
            }
        }
        sub_ptr.push(sub_idx.len() as i32);
    }
    let nj = t.njnt.max(1);
    let nu1 = t.nu.max(1);
    // Ancestor dofs of each dof (parent first), for the parallel LDL factorisation.
    let mut ancs: Vec<Vec<i32>> = Vec::new();
    for i in 0..t.nv {
        let mut a = Vec::new();
        let mut j = t.dof_parent[i];
        while j >= 0 {
            a.push(j);
            j = t.dof_parent[j as usize];
        }
        ancs.push(a);
    }
    let maxanc = ancs.iter().map(|a| a.len()).max().unwrap_or(0).max(1);
    let nanc: Vec<i32> = ancs.iter().map(|a| a.len() as i32).collect();
    let mut anc = Vec::new();
    for a in &ancs {
        for k in 0..maxanc {
            anc.push(*a.get(k).unwrap_or(&-1));
        }
    }
    // Sparse mass-matrix rows (MuJoCo's legacy qM layout): row i holds M(i,i) then M(i, ancestors).
    let mut madr = Vec::new();
    let mut nm = 0i32;
    for a in &ancs {
        madr.push(nm);
        nm += a.len() as i32 + 1;
    }
    // e2[i * nv + j]: storage index of M(i, j) for j an ancestor of i, else -1 (register solves).
    let nv = t.nv;
    let mut e2 = vec![-1i32; nv * nv];
    for (i, a) in ancs.iter().enumerate() {
        for (q, &j) in a.iter().enumerate() {
            e2[i * nv + j as usize] = madr[i] + 1 + q as i32;
        }
    }
    // L'DL elimination of row k as one flat list of updates M[T] -= (M[rk+1+A] / M[rk]) * M[S]
    // (every ancestor row of k, every entry), so lanes share the work evenly.
    let (mut fl_ptr, mut fl_t, mut fl_s, mut fl_a) =
        (vec![0i32; nv + 1], Vec::new(), Vec::new(), Vec::new());
    for k in (0..nv).rev() {
        let _ = k;
    }
    for k in 0..nv {
        let rk = madr[k];
        for (q, &i) in ancs[k].iter().enumerate() {
            let ri = madr[i as usize];
            for p in 0..=ancs[i as usize].len() as i32 {
                fl_t.push(ri + p);
                fl_s.push(rk + 1 + q as i32 + p);
                fl_a.push(q as i32);
            }
        }
        fl_ptr[k + 1] = fl_t.len() as i32;
    }
    let mut s = String::new();
    let _ = write!(
        s,
        r#"// Generated by geas-gpu. Do not edit.
#include <metal_stdlib>
using namespace metal;

#define NB {nb}
#define NJ {nj}
#define NQ {nq}
#define NV {nv}
#define NU {nu}
#define NU1 {nu1}
#define NLEV {nlev}
#define LW {lw}
#define LANES {lanes}
#define TGS {tgs}
#define WPG (TGS * 32 / LANES)
#define DT {dt:.9e}f
#define BAR simdgroup_barrier(mem_flags::mem_threadgroup)

// Reductions over a world's team of lanes (aligned groups of LANES inside the SIMD group).
// The butterfly can leave lanes with differently rounded sums, so every lane takes the value of
// its team's first lane (simd lane ^ team-local lane = the team's base lane). Callers have `lane`.
inline float team_sum_(float x, ushort lane) {{
#if LANES < 32
    for (ushort o = LANES / 2; o > 0; o >>= 1) x += simd_shuffle_xor(x, o);
    return simd_shuffle_xor(x, lane);
#else
    return simd_sum(x);
#endif
}}
inline int team_sum_(int x, ushort lane) {{
#if LANES < 32
    for (ushort o = LANES / 2; o > 0; o >>= 1) x += simd_shuffle_xor(x, o);
    return simd_shuffle_xor(x, lane);
#else
    return simd_sum(x);
#endif
}}
#define team_sum(x) team_sum_((x), lane)
inline int team_prefix(int x, ushort lane) {{
#if LANES < 32
    int v = x;
    for (ushort o = 1; o < LANES; o <<= 1) {{ int y = simd_shuffle_up(v, o); if (lane >= o) v += y; }}
    return v - x;
#else
    return simd_prefix_exclusive_sum(x);
#endif
}}
#define MAXANC {maxanc}
#define NM {nm}
#define INTEG {integ}
#define EULERDAMP {eulerdamp}

constant float GRAV[3] = {{ {grav} }};
constant short BODY_PARENT[NB] = {{ {body_parent} }};
constant short BODY_ROOT[NB] = {{ {body_root} }};
constant short BODY_JNTADR[NB] = {{ {body_jntadr} }};
constant short BODY_JNTNUM[NB] = {{ {body_jntnum} }};
constant short BODY_DOFADR[NB] = {{ {body_dofadr} }};
constant short BODY_DOFNUM[NB] = {{ {body_dofnum} }};
constant float BODY_POS[NB * 3] = {{ {body_pos} }};
constant float BODY_QUAT[NB * 4] = {{ {body_quat} }};
constant float BODY_IPOS[NB * 3] = {{ {body_ipos} }};
constant float BODY_IQUAT[NB * 4] = {{ {body_iquat} }};
constant float BODY_MASS[NB] = {{ {body_mass} }};
constant float BODY_SUBMASS[NB] = {{ {body_submass} }};
constant float BODY_INERTIA[NB * 3] = {{ {body_inertia} }};
constant short JNT_TYPE[NJ] = {{ {jnt_type} }};
constant short JNT_QADR[NJ] = {{ {jnt_qadr} }};
constant short JNT_DADR[NJ] = {{ {jnt_dadr} }};
constant float JNT_POS[NJ * 3] = {{ {jnt_pos} }};
constant float JNT_AXIS[NJ * 3] = {{ {jnt_axis} }};
constant float JNT_STIFF[NJ] = {{ {jnt_stiff} }};
constant float QPOS0[NQ] = {{ {qpos0} }};
constant float QPOS_SPRING[NQ] = {{ {qpos_spring} }};
constant short DOF_BODY[NV] = {{ {dof_body} }};
constant short DOF_PARENT[NV] = {{ {dof_parent} }};
constant short DOF_JNT[NV] = {{ {dof_jnt} }};
constant float DOF_ARM[NV] = {{ {dof_arm} }};
constant short DOF_ACT[NV] = {{ {dof_act} }};
constant float ACT_GEAR[NU1] = {{ {act_gear} }};
constant float ACT_GAIN[NU1] = {{ {act_gain} }};
constant float ACT_BIAS[NU1 * 3] = {{ {act_bias} }};
constant short ACT_CL[NU1] = {{ {act_cl} }};
constant float ACT_CR[NU1 * 2] = {{ {act_cr} }};
constant short ACT_FL[NU1] = {{ {act_fl} }};
constant float ACT_FR[NU1 * 2] = {{ {act_fr} }};
constant short NANC[NV] = {{ {nanc} }};
constant short ANC[NV * MAXANC] = {{ {anc} }};
constant short MADR[NV] = {{ {madr} }};
constant short E2[NV * NV] = {{ {e2} }};
constant uint ANC_MASK[NV] = {{ {ancmask} }};   // bit j: dof j is an ancestor (NV <= 32)
constant short FL_PTR[NV + 1] = {{ {fl_ptr} }};
constant short FL_T[{nfl}] = {{ {fl_t} }};
constant short FL_S[{nfl}] = {{ {fl_s} }};
constant short FL_A[{nfl}] = {{ {fl_a} }};
constant short LEVELS[NLEV * LW] = {{ {levels} }};
constant short CHILD_START[NB + 1] = {{ {child_start} }};
constant short CHILDREN[{nchild}] = {{ {child_list} }};
constant short SUB_PTR[NB + 1] = {{ {sub_ptr} }};
constant short SUB_IDX[{nsub_idx}] = {{ {sub_idx} }};
"#,
        nb = t.nbody,
        nq = t.nq,
        nv = t.nv,
        nu = t.nu,
        lanes = team(),
        tgs = tg_simds(),
        dt = t.timestep,
        integ = t.integrator,
        eulerdamp = t.eulerdamp as i32,
        grav = floats(&t.gravity),
        body_parent = ints(&t.body_parent),
        body_root = ints(&t.body_root),
        body_jntadr = ints(&t.body_jntadr),
        body_jntnum = ints(&t.body_jntnum),
        body_dofadr = ints(&t.body_dofadr),
        body_dofnum = ints(&t.body_dofnum),
        body_pos = floats(&t.body_pos),
        body_quat = floats(&t.body_quat),
        body_ipos = floats(&t.body_ipos),
        body_iquat = floats(&t.body_iquat),
        body_mass = floats(&t.body_mass),
        body_submass = floats(&t.body_subtreemass),
        body_inertia = floats(&t.body_inertia),
        jnt_type = ints(&t.jnt_type),
        jnt_qadr = ints(&t.jnt_qposadr),
        jnt_dadr = ints(&t.jnt_dofadr),
        jnt_pos = floats(&t.jnt_pos),
        jnt_axis = floats(&t.jnt_axis),
        jnt_stiff = floats(&t.jnt_stiffness),
        qpos0 = floats(&t.qpos0),
        qpos_spring = floats(&t.qpos_spring),
        dof_body = ints(&t.dof_body),
        dof_parent = ints(&t.dof_parent),
        dof_jnt = ints(&t.dof_jnt),
        dof_arm = floats(&t.dof_armature),
        dof_act = ints(&t.dof_act),
        act_gear = floats(&t.act_gear),
        act_gain = floats(&t.act_gain),
        act_bias = floats(&t.act_bias),
        act_cl = ints(&t.act_ctrllimited),
        act_cr = floats(&t.act_ctrlrange),
        act_fl = ints(&t.act_forcelimited),
        act_fr = floats(&t.act_forcerange),
        levels = ints(&levels),
        maxanc = maxanc,
        nanc = ints(&nanc),
        anc = ints(&anc),
        nm = nm.max(1),
        madr = ints(&madr),
        e2 = ints(&e2),
        ancmask = ancs
            .iter()
            .map(|a| {
                let mut m: u64 = 0;
                for &j in a {
                    if j < 32 {
                        m |= 1 << j;
                    }
                }
                (m as u32).to_string()
            })
            .collect::<Vec<_>>()
            .join(", "),
        fl_ptr = ints(&fl_ptr),
        nfl = fl_t.len().max(1),
        fl_t = ints(&fl_t),
        fl_s = ints(&fl_s),
        fl_a = ints(&fl_a),
        child_start = ints(&child_start),
        nchild = child_list.len().max(1),
        sub_ptr = ints(&sub_ptr),
        nsub_idx = sub_idx.len().max(1),
        sub_idx = ints(&sub_idx),
        child_list = ints(&child_list),
    );
    s.push_str(BODY);
    s
}

const BODY: &str = r#"
// Quaternions are (w, x, y, z) stored in float4 .x .y .z .w.
inline float4 qmul(float4 a, float4 b) {
    return float4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
                  a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                  a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
                  a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}
// Row-major 3x3 from a unit quaternion (MuJoCo mju_quat2Mat).
inline void q2m(float4 q, thread float* r) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    r[0] = w*w + x*x - y*y - z*z; r[1] = 2*(x*y - w*z);         r[2] = 2*(x*z + w*y);
    r[3] = 2*(x*y + w*z);         r[4] = w*w - x*x + y*y - z*z; r[5] = 2*(y*z - w*x);
    r[6] = 2*(x*z - w*y);         r[7] = 2*(y*z + w*x);         r[8] = w*w - x*x - y*y + z*z;
}
inline float3 rotq(float4 q, float3 v) {
    float r[9]; q2m(q, r);
    return float3(r[0]*v.x + r[1]*v.y + r[2]*v.z, r[3]*v.x + r[4]*v.y + r[5]*v.z, r[6]*v.x + r[7]*v.y + r[8]*v.z);
}
inline float3 ld3(constant float* p, int i) { return float3(p[3*i], p[3*i+1], p[3*i+2]); }
inline float4 ld4(constant float* p, int i) { return float4(p[4*i], p[4*i+1], p[4*i+2], p[4*i+3]); }
inline float3 tl3(threadgroup float* p, int i) { return float3(p[3*i], p[3*i+1], p[3*i+2]); }
inline void ts3(threadgroup float* p, int i, float3 v) { p[3*i] = v.x; p[3*i+1] = v.y; p[3*i+2] = v.z; }
inline float4 tq(threadgroup float* p, int i) { return float4(p[4*i], p[4*i+1], p[4*i+2], p[4*i+3]); }

// cinert layout (MuJoCo): I00 I11 I22 I01 I02 I12, m*c0 m*c1 m*c2, m. Spatial vectors [ang; lin].
template <typename CP>
inline void mul_inert(CP c, thread const float* v, thread float* o) {
    o[0] = c[0]*v[0] + c[3]*v[1] + c[4]*v[2] - c[8]*v[4] + c[7]*v[5];
    o[1] = c[3]*v[0] + c[1]*v[1] + c[5]*v[2] + c[8]*v[3] - c[6]*v[5];
    o[2] = c[4]*v[0] + c[5]*v[1] + c[2]*v[2] - c[7]*v[3] + c[6]*v[4];
    o[3] = c[8]*v[1] - c[7]*v[2] + c[9]*v[3];
    o[4] = c[6]*v[2] - c[8]*v[0] + c[9]*v[4];
    o[5] = c[7]*v[0] - c[6]*v[1] + c[9]*v[5];
}
// mju_crossMotion: motion vector v x motion vector m.
inline void cross_motion(thread float* r, thread const float* v, threadgroup const float* m) {
    r[0] = -v[2]*m[1] + v[1]*m[2];
    r[1] =  v[2]*m[0] - v[0]*m[2];
    r[2] = -v[1]*m[0] + v[0]*m[1];
    r[3] = -v[2]*m[4] + v[1]*m[5] - v[5]*m[1] + v[4]*m[2];
    r[4] =  v[2]*m[3] - v[0]*m[5] + v[5]*m[0] - v[3]*m[2];
    r[5] = -v[1]*m[3] + v[0]*m[4] - v[4]*m[0] + v[3]*m[1];
}
// mju_crossForce: motion vector v x* force vector f.
inline void cross_force(thread float* r, thread const float* v, thread const float* f) {
    r[0] = -v[2]*f[1] + v[1]*f[2] - v[5]*f[4] + v[4]*f[5];
    r[1] =  v[2]*f[0] - v[0]*f[2] + v[5]*f[3] - v[3]*f[5];
    r[2] = -v[1]*f[0] + v[0]*f[1] - v[4]*f[3] + v[3]*f[4];
    r[3] = -v[2]*f[4] + v[1]*f[5];
    r[4] =  v[2]*f[3] - v[0]*f[5];
    r[5] = -v[1]*f[3] + v[0]*f[4];
}

// Per-world state in threadgroup memory. The GPU core's 32 KB of threadgroup memory is what limits
// how many worlds run at once (throughput scales with it), so every array here is kept minimal:
// no stored rotation matrices, joint axes or anchors, a tree-sparse mass matrix, and one shared
// scratch area U used for the composite inertias (until M is built) and then for body velocities
// and accelerations / forces.
struct KS {
    // qpos, arm, U and the start of cin come first: the v4-shape solver kernel maps only this
    // prefix (integration state and solver scratch) and keeps the rest in device memory.
    float qpos[NQ], arm[NV];
    float U[NB * 12];            // crb (NB*10), later cvel (NB*6) + cacc/cfrc (NB*6)
    float cin[NB * 10];          // stage 1: rotated inertia + xipos in [6..8]; stage 3: cinert
    float xpos[NB * 3], xquat[NB * 4], scom[NB * 3];
    float cdof[NV * 6];          // stage 1: axis + partial linear part; stage 3: com-based
    float M[NM];                 // sparse rows, factorised in place by the solver
};
struct DS {
    // qvel, qacc, fsm first: the v4-shape solver kernel maps only this prefix (qvel, qacc when its
    // rows are in threadgroup memory and fsm is read from the workspace).
    float qvel[NV], qacc[NV], fsm[NV];
    float bias[NV], hdiag[NV], ctrl[NU1], damp[NV];
};

// M(i, j) for the debug / check outputs (dense expansion of the sparse rows).
inline float mget(threadgroup const float* M, int i, int j) {
    if (i < j) { int t = i; i = j; j = t; }
    if (i == j) return M[MADR[i]];
    for (int a = 0; a < NANC[i]; a++) if (ANC[i * MAXANC + a] == j) return M[MADR[i] + 1 + a];
    return 0;
}

// mj_kinematics, mj_comPos, mj_crb: body poses, com quantities, sparse mass matrix (written to
// Mout: k.M, or device memory for the v4 front kernel).
template <typename MP>
// Per-world body parameters (BDR_N bodies, 7 floats each: inertial-frame position, mass,
// principal inertia) for body randomisation; other bodies use the model's values. Subtree masses
// stay the model's, as MuJoCo does when body_mass changes without mj_setConst.
#ifndef BDR_N
#define BDR_N 0
#endif
#if BDR_N
#define BDR_S(b) ((bdr != nullptr) ? BDR_SLOT[b] : -1)
#define BIPOS(b) (BDR_S(b) >= 0 ? float3(bdr[7*BDR_S(b)], bdr[7*BDR_S(b)+1], bdr[7*BDR_S(b)+2]) : ld3(BODY_IPOS, b))
#define BMASS(b) (BDR_S(b) >= 0 ? bdr[7*BDR_S(b)+3] : BODY_MASS[b])
#define BINERT(b) (BDR_S(b) >= 0 ? float3(bdr[7*BDR_S(b)+4], bdr[7*BDR_S(b)+5], bdr[7*BDR_S(b)+6]) : ld3(BODY_INERTIA, b))
#else
#define BIPOS(b) ld3(BODY_IPOS, b)
#define BMASS(b) BODY_MASS[b]
#define BINERT(b) ld3(BODY_INERTIA, b)
#endif
inline void st_kin_m(ushort lane, threadgroup KS& k, MP Mout, device const float* bdr = nullptr) {
    (void)bdr;
    if (lane == 0) { k.xpos[0] = k.xpos[1] = k.xpos[2] = 0; k.xquat[0] = 1; k.xquat[1] = k.xquat[2] = k.xquat[3] = 0; }
    BAR;

    // 1. Kinematics, one tree level at a time, one lane per body. Also the rotated body inertia,
    //    the inertial frame position, and each dof's axis with the anchor part of its linear term.
    for (int l = 0; l < NLEV; l++) {
        for (int lq = lane; lq < LW; lq += LANES) {
            int b = LEVELS[l * LW + lq];
            if (b >= 0) {
                int p = BODY_PARENT[b];
                float3 pos; float4 q;
                int j0 = BODY_JNTADR[b];
                if (BODY_JNTNUM[b] > 0 && JNT_TYPE[j0] == 0) {
                    int a = JNT_QADR[j0], d = JNT_DADR[j0];
                    pos = float3(k.qpos[a], k.qpos[a + 1], k.qpos[a + 2]);
                    q = normalize(float4(k.qpos[a + 3], k.qpos[a + 4], k.qpos[a + 5], k.qpos[a + 6]));
                    float R[9]; q2m(q, R);
                    for (int t = 0; t < 3; t++) {
                        threadgroup float* c = k.cdof + 6 * (d + t);
                        c[0] = c[1] = c[2] = 0; c[3] = c[4] = c[5] = 0; c[3 + t] = 1;
                        float3 ang = float3(R[t], R[3 + t], R[6 + t]);
                        float3 lp = cross(pos, ang);
                        threadgroup float* r = k.cdof + 6 * (d + 3 + t);
                        r[0] = ang.x; r[1] = ang.y; r[2] = ang.z; r[3] = lp.x; r[4] = lp.y; r[5] = lp.z;
                    }
                } else {
                    float4 pq = tq(k.xquat, p);
                    pos = tl3(k.xpos, p) + rotq(pq, ld3(BODY_POS, b));
                    q = qmul(pq, ld4(BODY_QUAT, b));
                    for (int j = j0; j < j0 + BODY_JNTNUM[b]; j++) {
                        float3 jp = ld3(JNT_POS, j), ja = ld3(JNT_AXIS, j);
                        float3 anchor = rotq(q, jp) + pos;
                        float3 ang = rotq(q, ja);
                        float3 lp = cross(anchor, ang);
                        threadgroup float* c = k.cdof + 6 * JNT_DADR[j];
                        c[0] = ang.x; c[1] = ang.y; c[2] = ang.z; c[3] = lp.x; c[4] = lp.y; c[5] = lp.z;
                        int a = JNT_QADR[j];
                        float ha = 0.5f * (k.qpos[a] - QPOS0[a]);
                        q = qmul(q, float4(cos(ha), ja * sin(ha)));
                        pos = anchor - rotq(q, jp);
                    }
                    q = normalize(q);
                }
                ts3(k.xpos, b, pos);
                k.xquat[4*b] = q.x; k.xquat[4*b+1] = q.y; k.xquat[4*b+2] = q.z; k.xquat[4*b+3] = q.w;
                float R[9]; q2m(qmul(q, ld4(BODY_IQUAT, b)), R);
                float3 I = BINERT(b);
                threadgroup float* o = k.cin + 10 * b;
                o[0] = R[0]*R[0]*I.x + R[1]*R[1]*I.y + R[2]*R[2]*I.z;
                o[1] = R[3]*R[3]*I.x + R[4]*R[4]*I.y + R[5]*R[5]*I.z;
                o[2] = R[6]*R[6]*I.x + R[7]*R[7]*I.y + R[8]*R[8]*I.z;
                o[3] = R[0]*R[3]*I.x + R[1]*R[4]*I.y + R[2]*R[5]*I.z;
                o[4] = R[0]*R[6]*I.x + R[1]*R[7]*I.y + R[2]*R[8]*I.z;
                o[5] = R[3]*R[6]*I.x + R[4]*R[7]*I.y + R[5]*R[8]*I.z;
                float3 xi = pos + rotq(q, BIPOS(b));
                o[6] = xi.x; o[7] = xi.y; o[8] = xi.z;
            }
        }
        BAR;
    }

#ifndef KIN_ONEWAVE
#define KIN_ONEWAVE 1
#endif
#if KIN_ONEWAVE
    // 2. Subtree centres of mass in one wave: each body sums its subtree's mass-weighted inertial
    //    positions directly (no level-by-level chain).
    for (ushort b = lane; b < NB; b += LANES) {
        float3 s = float3(0);
        for (int t = SUB_PTR[b]; t < SUB_PTR[b + 1]; t++) {
            int c = SUB_IDX[t];
            s += BMASS(c) * float3(k.cin[10*c + 6], k.cin[10*c + 7], k.cin[10*c + 8]);
        }
        float sm = BODY_SUBMASS[b];
        ts3(k.scom, b, sm > 1e-15f ? s / sm : float3(k.cin[10*b + 6], k.cin[10*b + 7], k.cin[10*b + 8]));
    }
    BAR;
    if (false)
#endif
    // 2. Subtree centres of mass, deepest level first.
    for (int l = NLEV - 1; l >= 0; l--) {
        for (int lq = lane; lq < LW; lq += LANES) {
            int b = LEVELS[l * LW + lq];
            if (b >= 0) {
                float3 xi = float3(k.cin[10*b + 6], k.cin[10*b + 7], k.cin[10*b + 8]);
                float3 s = BMASS(b) * xi;
                for (int c = CHILD_START[b]; c < CHILD_START[b + 1]; c++) {
                    int ch = CHILDREN[c];
                    s += BODY_SUBMASS[ch] * tl3(k.scom, ch);
                }
                float sm = BODY_SUBMASS[b];
                ts3(k.scom, b, sm > 1e-15f ? s / sm : xi);
            }
        }
        BAR;
    }

    // 3a. Com-based inertia of each body about its tree root's subtree centre of mass.
    for (ushort b = lane; b < NB; b += LANES) {
        threadgroup float* o = k.cin + 10 * b;
        if (b == 0) { for (int i = 0; i < 10; i++) o[i] = 0; continue; }
        float3 d = float3(o[6], o[7], o[8]) - tl3(k.scom, BODY_ROOT[b]);
        float m = BMASS(b);
        o[0] += m * (d.y*d.y + d.z*d.z);
        o[1] += m * (d.x*d.x + d.z*d.z);
        o[2] += m * (d.x*d.x + d.y*d.y);
        o[3] -= m * d.x * d.y;
        o[4] -= m * d.x * d.z;
        o[5] -= m * d.y * d.z;
        o[6] = m * d.x; o[7] = m * d.y; o[8] = m * d.z; o[9] = m;
    }
    // 3b. Com-based motion axes: add axis x (root subtree com) to the linear part (not for the
    //     free joint's translations, whose axes are the world axes).
    for (ushort i = lane; i < NV; i += LANES) {
        int j = DOF_JNT[i];
        if (JNT_TYPE[j] == 0 && i - JNT_DADR[j] < 3) continue;
        threadgroup float* c = k.cdof + 6 * i;
        float3 sc = tl3(k.scom, BODY_ROOT[DOF_BODY[i]]);
        float3 add = cross(float3(c[0], c[1], c[2]), sc);
        c[3] += add.x; c[4] += add.y; c[5] += add.z;
    }
    BAR;

#if KIN_ONEWAVE
    // 4+5. Mass matrix rows in one wave: each dof sums its body's subtree inertias (the composite
    //      rigid-body inertia) in registers, then forms its row; no level-by-level chain.
    for (ushort i = lane; i < NV; i += LANES) {
        int b = DOF_BODY[i];
        float crb[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int t = SUB_PTR[b]; t < SUB_PTR[b + 1]; t++) {
            threadgroup const float* o = k.cin + 10 * SUB_IDX[t];
            for (int q = 0; q < 10; q++) crb[q] += o[q];
        }
        float v[6], buf[6];
        for (int t = 0; t < 6; t++) v[t] = k.cdof[6*i + t];
        mul_inert((thread const float*)crb, v, buf);
        for (int p = 0; p <= NANC[i]; p++) {
            int j = p == 0 ? i : ANC[i * MAXANC + p - 1];
            threadgroup float* u = k.cdof + 6 * j;
            float s = 0;
            for (int t = 0; t < 6; t++) s += u[t] * buf[t];
            if (p == 0) s += k.arm[i];
            Mout[MADR[i] + p] = s;
        }
    }
    BAR;
#else
    // 4. Composite rigid-body inertias (in U), deepest level first; one lane per (body, component).
    for (int l = NLEV - 1; l >= 0; l--) {
        for (int q = lane; q < LW * 10; q += LANES) {
            int b = LEVELS[l * LW + q / 10], t = q % 10;
            if (b >= 0) {
                float v = k.cin[10*b + t];
                for (int c = CHILD_START[b]; c < CHILD_START[b + 1]; c++) v += k.U[10*CHILDREN[c] + t];
                k.U[10*b + t] = v;
            }
        }
        BAR;
    }

    // 5. Mass matrix rows: one lane per dof, over the dof and its ancestors.
    for (ushort i = lane; i < NV; i += LANES) {
        float v[6], buf[6];
        for (int t = 0; t < 6; t++) v[t] = k.cdof[6*i + t];
        mul_inert(k.U + 10 * DOF_BODY[i], v, buf);
        for (int p = 0; p <= NANC[i]; p++) {
            int j = p == 0 ? i : ANC[i * MAXANC + p - 1];
            threadgroup float* u = k.cdof + 6 * j;
            float s = 0;
            for (int t = 0; t < 6; t++) s += u[t] * buf[t];
            if (p == 0) s += k.arm[i];
            Mout[MADR[i] + p] = s;
        }
    }
    BAR;
#endif
}
inline void st_kin(ushort lane, threadgroup KS& k) { st_kin_m(lane, k, k.M); }

// mj_comVel and the forward pass of mj_rne in one sweep: body velocities (U[0..NB*6]) and body
// accelerations including gravity (U[NB*6..]). The dof axis derivatives are used on the fly.
inline void st_vel(ushort lane, threadgroup KS& k, threadgroup DS& s) {
    threadgroup float* cvel = k.U;
    threadgroup float* cacc = k.U + NB * 6;
    if (lane < 3) { cvel[lane] = 0; cvel[3 + lane] = 0; cacc[lane] = 0; cacc[3 + lane] = -GRAV[lane]; }
    BAR;
    for (int l = 0; l < NLEV; l++) {
        for (int lq = lane; lq < LW; lq += LANES) {
            int b = LEVELS[l * LW + lq];
            if (b >= 0) {
                int p = BODY_PARENT[b];
                float v[6], a[6], dd[6];
                for (int t = 0; t < 6; t++) { v[t] = cvel[6*p + t]; a[t] = cacc[6*p + t]; }
                for (int j = BODY_JNTADR[b]; j < BODY_JNTADR[b] + BODY_JNTNUM[b]; j++) {
                    int d = JNT_DADR[j];
                    if (JNT_TYPE[j] == 0) {
                        for (int e = 0; e < 3; e++) for (int t = 0; t < 6; t++) v[t] += k.cdof[6*(d+e) + t] * s.qvel[d+e];
                        for (int e = 3; e < 6; e++) {
                            cross_motion(dd, v, k.cdof + 6*(d+e));
                            for (int t = 0; t < 6; t++) a[t] += dd[t] * s.qvel[d+e];
                        }
                        for (int e = 3; e < 6; e++) for (int t = 0; t < 6; t++) v[t] += k.cdof[6*(d+e) + t] * s.qvel[d+e];
                    } else {
                        cross_motion(dd, v, k.cdof + 6*d);
                        for (int t = 0; t < 6; t++) { a[t] += dd[t] * s.qvel[d]; v[t] += k.cdof[6*d + t] * s.qvel[d]; }
                    }
                }
                for (int t = 0; t < 6; t++) { cvel[6*b + t] = v[t]; cacc[6*b + t] = a[t]; }
            }
        }
        BAR;
    }
}

// Rest of mj_rne (flg_acc = 0): body forces (in place over cacc), backward sum, qfrc_bias.
inline void st_rne(ushort lane, threadgroup KS& k, threadgroup DS& s) {
    threadgroup float* cvel = k.U;
    threadgroup float* cfrc = k.U + NB * 6;
    for (ushort b = lane; b < NB; b += LANES) {
        if (b == 0) continue;
        float a[6], v[6], ia[6], iv[6], cf[6];
        for (int t = 0; t < 6; t++) { a[t] = cfrc[6*b + t]; v[t] = cvel[6*b + t]; }
        mul_inert(k.cin + 10 * b, a, ia);
        mul_inert(k.cin + 10 * b, v, iv);
        cross_force(cf, v, iv);
        for (int t = 0; t < 6; t++) cfrc[6*b + t] = ia[t] + cf[t];
    }
    BAR;
    for (int l = NLEV - 1; l >= 0; l--) {
        for (int lq = lane; lq < LW; lq += LANES) {
            int b = LEVELS[l * LW + lq];
            if (b >= 0) {
                for (int c = CHILD_START[b]; c < CHILD_START[b + 1]; c++)
                    for (int t = 0; t < 6; t++) cfrc[6*b + t] += cfrc[6*CHILDREN[c] + t];
            }
        }
        BAR;
    }
    for (ushort i = lane; i < NV; i += LANES) {
        int b = DOF_BODY[i];
        float r = 0;
        for (int t = 0; t < 6; t++) r += k.cdof[6*i + t] * cfrc[6*b + t];
        s.bias[i] = r;
    }
    BAR;
}

// mj_passive (damping, hinge springs) + mj_fwdActuation (joint actuators) -> qfrc_smooth, plus the
// diagonal the implicit integrator adds to M (dt * velocity derivative of the smooth force).
inline void st_force(ushort lane, threadgroup KS& k, threadgroup DS& s) {
    for (ushort i = lane; i < NV; i += LANES) {
        float f = -s.damp[i] * s.qvel[i];
        float hd = (INTEG == 0 && !EULERDAMP) ? 0.0f : DT * s.damp[i];
        int j = DOF_JNT[i];
        int qa = JNT_QADR[j];
        if (JNT_TYPE[j] == 3 && JNT_STIFF[j] != 0) f -= JNT_STIFF[j] * (k.qpos[qa] - QPOS_SPRING[qa]);
        int a = DOF_ACT[i];
        if (a >= 0) {
            float g = ACT_GEAR[a];
            float c = s.ctrl[a];
            if (ACT_CL[a]) c = clamp(c, ACT_CR[2*a], ACT_CR[2*a + 1]);
            float force = ACT_GAIN[a] * c + ACT_BIAS[3*a] + ACT_BIAS[3*a + 1] * g * k.qpos[qa] + ACT_BIAS[3*a + 2] * g * s.qvel[i];
            bool clamped = false;
            if (ACT_FL[a]) {
                float fc = clamp(force, ACT_FR[2*a], ACT_FR[2*a + 1]);
                clamped = fc != force;
                force = fc;
            }
            f += g * force;
            if (INTEG == 3 && !clamped) hd -= DT * ACT_BIAS[3*a + 2] * g * g;
        }
        s.fsm[i] = f - s.bias[i];
        s.hdiag[i] = hd;
    }
    BAR;
}

// L'DL factorisation of the sparse rows (MuJoCo mj_factorI) and solve (mj_solveLD), in place.
// Row i's ancestors are a suffix of row k's when i is an ancestor of k, so each lane updates one
// ancestor row of k with no conflicts. The solve uses one lane per ancestor plus simd_sum.
inline void ld_factor(ushort lane, threadgroup float* M) {
    for (int k = NV - 1; k >= 0; k--) {
        int n = NANC[k];
        if (n == 0) continue;
        int rk = MADR[k];
        float dk = M[rk];
        for (int t = FL_PTR[k] + lane; t < FL_PTR[k + 1]; t += LANES) M[FL_T[t]] -= (M[rk + 1 + FL_A[t]] / dk) * M[FL_S[t]];
        BAR;
        for (int a = lane; a < n; a += LANES) M[rk + 1 + a] = M[rk + 1 + a] / M[rk];
        BAR;
    }
}
inline void ld_solve(ushort lane, threadgroup const float* M, threadgroup float* x) {
#if LANES == 32 && NV <= 32
    // Lane i holds x[i]; each finished x[i] is broadcast by SIMD shuffle and the lanes of its
    // ancestors (first pass) or descendants (second pass) subtract it: no barriers or reductions.
    bool own = lane < NV;
    int li = min((int)lane, NV - 1);
    float xv = own ? x[li] : 0.0f;
    // Entry (i, a) for ancestor a of i sits at MADR[i] + 1 + (number of i's ancestors above a);
    // ANC_MASK[i] and MADR[i] are the same for every lane (uniform loads).
    uint mymask = ANC_MASK[li];
    int myadr = MADR[li];
    for (int i = NV - 1; i >= 0; i--) {
        float xi = simd_shuffle(xv, (ushort)i);
        uint m = ANC_MASK[i];
        if (own && ((m >> li) & 1u)) xv -= M[MADR[i] + 1 + popcount((m >> li) >> 1)] * xi;
    }
    xv /= M[MADR[li]];
    for (int j = 0; j < NV; j++) {
        float xj = simd_shuffle(xv, (ushort)j);
        if (own && ((mymask >> j) & 1u)) xv -= M[myadr + 1 + popcount((mymask >> j) >> 1)] * xj;
    }
    if (own) x[li] = xv;
    BAR;
    return;
#endif
    for (int i = NV - 1; i >= 0; i--) {
        float xi = x[i];
        for (int a = lane; a < NANC[i]; a += LANES) x[ANC[i * MAXANC + a]] -= M[MADR[i] + 1 + a] * xi;
        BAR;
    }
    for (ushort i = lane; i < NV; i += LANES) x[i] /= M[MADR[i]];
    BAR;
    for (int i = 0; i < NV; i++) {
        float v = 0;
        for (int a = lane; a < NANC[i]; a += LANES) v += M[MADR[i] + 1 + a] * x[ANC[i * MAXANC + a]];
        float tot = team_sum(v);
        if (lane == 0) x[i] -= tot;
        BAR;
    }
}
// x = (M + diag(hdiag if implicit)) \ b. Factorises k.M in place (st_kin rebuilds it every step).
inline void solve_m(ushort lane, threadgroup KS& k, threadgroup DS& s, bool implicit_diag,
                    threadgroup const float* b, threadgroup float* x) {
    for (ushort i = lane; i < NV; i += LANES) {
        if (implicit_diag) k.M[MADR[i]] += s.hdiag[i];
        x[i] = b[i];
    }
    BAR;
    ld_factor(lane, k.M);
    ld_solve(lane, k.M, x);
}

// mj_advance without activations: qvel += dt * qacc, then mj_integratePos with the new qvel.
inline void st_integrate(ushort lane, threadgroup KS& k, threadgroup DS& s) {
    for (ushort i = lane; i < NV; i += LANES) s.qvel[i] += DT * s.qacc[i];
    BAR;
    for (ushort j = lane; j < NJ; j += LANES) {
        int a = JNT_QADR[j], d = JNT_DADR[j];
        if (JNT_TYPE[j] == 0) {
            for (int t = 0; t < 3; t++) k.qpos[a + t] += DT * s.qvel[d + t];
            float4 q = float4(k.qpos[a+3], k.qpos[a+4], k.qpos[a+5], k.qpos[a+6]);
            float3 w = float3(s.qvel[d+3], s.qvel[d+4], s.qvel[d+5]);
            float n = length(w);
            if (n > 1e-15f) {
                float ha = 0.5f * DT * n;
                q = qmul(q, float4(cos(ha), (w / n) * sin(ha)));
            }
            q = normalize(q);
            k.qpos[a+3] = q.x; k.qpos[a+4] = q.y; k.qpos[a+5] = q.z; k.qpos[a+6] = q.w;
        } else {
            k.qpos[a] += DT * s.qvel[d];
        }
    }
    BAR;
}

kernel void geas_kin_crb(device const float* qpos_in [[buffer(0)]],
                         device float* out_x [[buffer(1)]],     // per world: NB * 7 (xpos, xquat)
                         device float* out_m [[buffer(2)]],     // per world: NV * NV, dense
                         device float* out_com [[buffer(3)]],   // per world: NB * 3 subtree com
                         constant uint& nworld [[buffer(4)]],
                         constant uint& reps [[buffer(5)]],
                         constant uint& write_out [[buffer(6)]],
                         uint w [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_threadgroup]])
{
    if (w >= nworld) return;
    threadgroup KS k;
    for (ushort i = lane; i < NQ; i += LANES) k.qpos[i] = qpos_in[w * NQ + i];
    for (ushort i = lane; i < NV; i += LANES) k.arm[i] = DOF_ARM[i];
    BAR;
    for (uint r = 0; r < reps; r++) {
        if (r > 0) {
            // Benchmark repeats: nudge the pose so no work can be reused between repeats.
            for (ushort i = lane; i < NQ; i += LANES) k.qpos[i] += 1e-7f;
            BAR;
        }
        st_kin(lane, k);
    }
    if (write_out != 0) {
        for (ushort b = lane; b < NB; b += LANES) {
            for (int t = 0; t < 3; t++) out_x[(w * NB + b) * 7 + t] = k.xpos[3*b + t];
            for (int t = 0; t < 4; t++) out_x[(w * NB + b) * 7 + 3 + t] = k.xquat[4*b + t];
            for (int t = 0; t < 3; t++) out_com[(w * NB + b) * 3 + t] = k.scom[3*b + t];
        }
        for (ushort i = lane; i < NV; i += LANES)
            for (int j = 0; j < NV; j++) out_m[w * NV * NV + i * NV + j] = mget(k.M, i, j);
    }
}

// Contact-free physics step, nsub sub-steps per launch. State is read and written in place.
kernel void geas_step(device float* qpos_io [[buffer(0)]],      // per world: NQ
                      device float* qvel_io [[buffer(1)]],      // per world: NV
                      device const float* ctrl_in [[buffer(2)]],// per world: NU
                      device const float* dofp [[buffer(3)]],   // per world: NV damping, NV armature
                      device float* out [[buffer(4)]],          // per world: NV bias, NV qacc_smooth, NV qfrc_smooth
                      constant uint& nworld [[buffer(5)]],
                      constant uint& nsub [[buffer(6)]],
                      constant uint& write_out [[buffer(7)]],
                      uint w [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_threadgroup]])
{
    if (w >= nworld) return;
    threadgroup KS k;
    threadgroup DS s;
    for (ushort i = lane; i < NQ; i += LANES) k.qpos[i] = qpos_io[w * NQ + i];
    for (ushort i = lane; i < NV; i += LANES) {
        s.qvel[i] = qvel_io[w * NV + i];
        s.damp[i] = dofp[w * 2 * NV + i];
        k.arm[i] = dofp[w * 2 * NV + NV + i];
    }
    for (ushort i = lane; i < NU; i += LANES) s.ctrl[i] = ctrl_in[w * NU + i];
    BAR;
    for (uint sub = 0; sub < nsub; sub++) {
        st_kin(lane, k);
        st_vel(lane, k, s);
        st_rne(lane, k, s);
        st_force(lane, k, s);
        if (write_out != 0 && sub == 0) {
            // Debug output: plain-M solve (qacc_smooth), then rebuild M for the integrator.
            solve_m(lane, k, s, false, s.fsm, s.qacc);
            for (ushort i = lane; i < NV; i += LANES) {
                out[w * 3 * NV + i] = s.bias[i];
                out[w * 3 * NV + NV + i] = s.qacc[i];
                out[w * 3 * NV + 2 * NV + i] = s.fsm[i];
            }
            st_kin(lane, k);
        }
        solve_m(lane, k, s, true, s.fsm, s.qacc);
        st_integrate(lane, k, s);
    }
    for (ushort i = lane; i < NQ; i += LANES) qpos_io[w * NQ + i] = k.qpos[i];
    for (ushort i = lane; i < NV; i += LANES) qvel_io[w * NV + i] = s.qvel[i];
}
"#;
