// SPDX-License-Identifier: Apache-2.0
//! Metal source for the mesh-mesh collision kernel `geas_mm` (MuJoCo's nativeccd for convex
//! mesh pairs: GJK, EPA, multi-contact; see ccd_mesh.h). One thread per world, run before the
//! front kernel in each substep. Each thread computes the poses of the bodies its pairs need
//! (the same float operations as the front kernel's kinematics), tests MuJoCo's bounding spheres,
//! and writes up to 4 contacts per pair after `out`'s per-world words:
//! out[MM_BASE * nworld + w * NMM * MM_STRIDE + slot * MM_STRIDE] = count, then per contact
//! pos (3), normal (3, from geom 1 to geom 2), dist.
//!
//! Kept out of the front kernel on purpose: EPA needs ~20 KB of scratch per thread, which would
//! cut how many worlds the front kernel keeps resident.

use std::fmt::Write;

use crate::coll::{ConTables, KIND_MESH_MESH, MESH_HDR};
use crate::model::Tables;

pub const KERNEL_MM: &str = "geas_mm";
/// `out` floats per world before the mesh-mesh region (the steppers allocate `MM_BASE * nw`).
pub const MM_BASE: usize = 34;
/// Floats per pair slot: count, then 4 x (pos 3, normal 3, dist).
pub const MM_STRIDE: usize = 29;

const CCD: &str = include_str!("ccd_mesh.h");

fn floats(v: &[f64]) -> String {
    if v.is_empty() {
        return "0.0f".into();
    }
    v.iter().map(|x| format!("{:.9e}f", x)).collect::<Vec<_>>().join(", ")
}
fn ints(v: &[i32]) -> String {
    if v.is_empty() {
        return "0".into();
    }
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
}

/// Defines the front kernel needs when mesh-mesh pairs are on.
pub fn fa_defines(c: &ConTables) -> String {
    format!(
        "#define F_MM 1\n#define NMM {}\n#define MM_STRIDE {}\n#define MM_BASE {}\n",
        c.nmm, MM_STRIDE, MM_BASE
    )
}

/// Kernel source, or None if the model has no mesh-mesh pairs.
pub fn generate(t: &Tables, c: &ConTables) -> Option<String> {
    let mm: Vec<_> = c.pairs.iter().filter(|p| p.kind == KIND_MESH_MESH).collect();
    if mm.is_empty() {
        return None;
    }
    let nb = t.nbody;
    // Bodies whose poses are needed: the pairs' bodies and their ancestors (MuJoCo numbers
    // parents before children, so ascending order is a valid evaluation order).
    let mut need = vec![false; nb];
    for p in &mm {
        for &b in &[p.body1, p.body] {
            let mut b = b;
            while b > 0 {
                need[b as usize] = true;
                b = t.body_parent[b as usize];
            }
        }
    }
    let chain: Vec<i32> = (1..nb).filter(|&b| need[b]).map(|b| b as i32).collect();
    let mut s = String::new();
    let _ = write!(
        s,
        r#"#include <metal_stdlib>
using namespace metal;
#define LANES 1
#define TGS 1
#define GEAS_MSL 1
#define CCD_ITER {iter}
#define CCD_TOL {tol:.9e}f
#define NPOLYMAX {npm}
#define NDEGMAX {ndm}
#define NB {nb}
#define NJ {nj}
#define NQ {nq}
#define NMM {nmm}
#define MM_STRIDE {mms}
#define MM_BASE {mmb}
#define MESHHDR {mh}
#define NCHAIN {nchain}
constant short BODY_PARENT[NB] = {{ {bparent} }};
constant short BODY_JNTADR[NB] = {{ {bjadr} }};
constant short BODY_JNTNUM[NB] = {{ {bjnum} }};
constant float BODY_POS[NB * 3] = {{ {bpos} }};
constant float BODY_QUAT[NB * 4] = {{ {bquat} }};
constant short JNT_TYPE[NJ] = {{ {jtype} }};
constant short JNT_QADR[NJ] = {{ {jqadr} }};
constant float JNT_POS[NJ * 3] = {{ {jpos} }};
constant float JNT_AXIS[NJ * 3] = {{ {jaxis} }};
constant float QPOS0[NQ] = {{ {qpos0} }};
constant short CHAIN[NCHAIN] = {{ {chain} }};
constant int MESH_H[{nmh}] = {{ {mhdr} }};
constant short MM_SLOT[NMM] = {{ {mslot} }};
constant short MM_B1[NMM] = {{ {mb1} }};
constant short MM_B2[NMM] = {{ {mb2} }};
constant short MM_M1[NMM] = {{ {mm1} }};
constant short MM_M2[NMM] = {{ {mm2} }};
constant float MM_P1[NMM * 3] = {{ {mp1} }};
constant float MM_Q1[NMM * 4] = {{ {mq1} }};
constant float MM_P2[NMM * 3] = {{ {mp2} }};
constant float MM_Q2[NMM * 4] = {{ {mq2} }};
constant float MM_RB[NMM] = {{ {mrb} }};
"#,
        iter = c.ccd_iterations,
        tol = c.ccd_tolerance,
        npm = c.npolymax,
        ndm = c.ndegmax,
        nb = nb,
        nj = t.njnt.max(1),
        nq = t.nq,
        nmm = mm.len(),
        mms = MM_STRIDE,
        mmb = MM_BASE,
        mh = MESH_HDR,
        nchain = chain.len().max(1),
        bparent = ints(&t.body_parent),
        bjadr = ints(&t.body_jntadr),
        bjnum = ints(&t.body_jntnum),
        bpos = floats(&t.body_pos),
        bquat = floats(&t.body_quat),
        jtype = ints(&t.jnt_type),
        jqadr = ints(&t.jnt_qposadr),
        jpos = floats(&t.jnt_pos),
        jaxis = floats(&t.jnt_axis),
        qpos0 = floats(&t.qpos0),
        chain = ints(&chain),
        nmh = c.mesh.hdr.len().max(1),
        mhdr = ints(&c.mesh.hdr),
        mslot = ints(&mm.iter().map(|p| p.mesh).collect::<Vec<_>>()),
        mb1 = ints(&mm.iter().map(|p| p.body1).collect::<Vec<_>>()),
        mb2 = ints(&mm.iter().map(|p| p.body).collect::<Vec<_>>()),
        mm1 = ints(&mm.iter().map(|p| p.mesh1).collect::<Vec<_>>()),
        mm2 = ints(&mm.iter().map(|p| p.mesh2).collect::<Vec<_>>()),
        mp1 = floats(&mm.iter().flat_map(|p| p.pos1).collect::<Vec<_>>()),
        mq1 = floats(&mm.iter().flat_map(|p| p.quat1).collect::<Vec<_>>()),
        mp2 = floats(&mm.iter().flat_map(|p| p.geom_pos).collect::<Vec<_>>()),
        mq2 = floats(&mm.iter().flat_map(|p| p.geom_quat).collect::<Vec<_>>()),
        mrb = floats(&mm.iter().map(|p| p.rb).collect::<Vec<_>>()),
    );
    s.push_str(CCD);
    s.push_str(KERNEL_SRC);
    Some(s)
}

const KERNEL_SRC: &str = r#"
// Same quaternion helpers and float operations as the front kernel (msl.rs), so poses agree.
inline float4 qmul(float4 a, float4 b) {
    return float4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
                  a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                  a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
                  a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}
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
inline float3 cl3(constant float* p, int i) { return float3(p[3*i], p[3*i+1], p[3*i+2]); }
inline float4 cl4(constant float* p, int i) { return float4(p[4*i], p[4*i+1], p[4*i+2], p[4*i+3]); }

inline MeshD mesh_of(int idx, device const int* MI, device const float* MF) {
    constant int* H = MESH_H + MESHHDR * idx;
    MeshD m;
    m.nvert = H[0]; m.vert = MF + H[1]; m.npoly = H[2]; m.pn = MF + H[3];
    m.hasgraph = H[4] >= 0;
    m.graph = H[4] >= 0 ? MI + H[4] : MI;
    m.extrema = MI + H[5];
    m.pmadr = MI + H[6]; m.pmnum = MI + H[7]; m.pm = MI + H[8];
    m.pvadr = MI + H[9]; m.pvnum = MI + H[10]; m.pv = MI + H[11];
    return m;
}
inline void obj_pose(thread Obj& o, float3 bp, float4 bq, float3 lp, float4 lq) {
    float Rm[9]; q2m(qmul(bq, lq), Rm);
    float3 g = bp + rotq(bq, lp);
    o.pos[0] = g.x; o.pos[1] = g.y; o.pos[2] = g.z;
    for (int i = 0; i < 9; i++) o.mat[i] = Rm[i];
}

kernel void geas_mm(device const float* qpos_io [[buffer(0)]],
                    device const float* b1_ [[buffer(1)]],
                    device const float* b2_ [[buffer(2)]],
                    device const float* b3_ [[buffer(3)]],
                    device const float* b4_ [[buffer(4)]],
                    device const float* b5_ [[buffer(5)]],
                    device const float* b6_ [[buffer(6)]],
                    device const float* b7_ [[buffer(7)]],
                    device float* out [[buffer(8)]],
                    device const int* MI [[buffer(9)]],
                    device const float* MF [[buffer(10)]],
                    constant uint& nworld [[buffer(11)]],
                    uint w [[thread_position_in_grid]])
{
    if (w >= nworld) return;
    device float* res = out + MM_BASE * nworld + w * (NMM * MM_STRIDE);
    device const float* qpos = qpos_io + w * NQ;
    // Body poses (as st_kin_m: free joint from qpos, hinges as axis-angle about their anchors).
    float3 xp[NB]; float4 xq[NB];
    xp[0] = float3(0); xq[0] = float4(1, 0, 0, 0);
    for (int ci = 0; ci < NCHAIN; ci++) {
        int b = CHAIN[ci];
        int p = BODY_PARENT[b];
        float3 pos; float4 q;
        int j0 = BODY_JNTADR[b];
        if (BODY_JNTNUM[b] > 0 && JNT_TYPE[j0] == 0) {
            int a = JNT_QADR[j0];
            pos = float3(qpos[a], qpos[a + 1], qpos[a + 2]);
            q = normalize(float4(qpos[a + 3], qpos[a + 4], qpos[a + 5], qpos[a + 6]));
        } else {
            float4 pq = xq[p];
            pos = xp[p] + rotq(pq, cl3(BODY_POS, b));
            q = qmul(pq, cl4(BODY_QUAT, b));
            for (int j = j0; j < j0 + BODY_JNTNUM[b]; j++) {
                float3 jp = cl3(JNT_POS, j), ja = cl3(JNT_AXIS, j);
                float3 anchor = rotq(q, jp) + pos;
                int a = JNT_QADR[j];
                float ha = 0.5f * (qpos[a] - QPOS0[a]);
                q = qmul(q, float4(cos(ha), ja * sin(ha)));
                pos = anchor - rotq(q, jp);
            }
            q = normalize(q);
        }
        xp[b] = pos; xq[b] = q;
    }
    CcdScratch S;
    for (int m = 0; m < NMM; m++) {
        device float* r = res + MM_SLOT[m] * MM_STRIDE;
        r[0] = 0;
        int b1 = MM_B1[m], b2 = MM_B2[m];
        float3 c1 = xp[b1] + rotq(xq[b1], cl3(MM_P1, m));
        float3 c2 = xp[b2] + rotq(xq[b2], cl3(MM_P2, m));
        float3 dd = c1 - c2;
        if (MM_RB[m] > 0 && dot(dd, dd) > MM_RB[m] * MM_RB[m]) continue;
        Obj o1, o2;
        o1.m = mesh_of(MM_M1[m], MI, MF);
        o2.m = mesh_of(MM_M2[m], MI, MF);
        obj_pose(o1, xp[b1], xq[b1], cl3(MM_P1, m), cl4(MM_Q1, m));
        obj_pose(o2, xp[b2], xq[b2], cl3(MM_P2, m), cl4(MM_Q2, m));
        float cp[12], cn[12], cd[4];
        int n = ccd_mesh_mesh(&o1, &o2, cp, cn, cd, &S);
        r[0] = n;
        for (int i = 0; i < n; i++) {
            device float* c = r + 1 + 7 * i;
            c[0] = cp[3*i]; c[1] = cp[3*i+1]; c[2] = cp[3*i+2];
            c[3] = cn[3*i]; c[4] = cn[3*i+1]; c[5] = cn[3*i+2];
            c[6] = cd[i];
        }
    }
}
"#;
