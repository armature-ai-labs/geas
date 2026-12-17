// SPDX-License-Identifier: Apache-2.0
// Portions of this file re-implement MuJoCo algorithms (https://github.com/google-deepmind/mujoco),
// Copyright 2021 DeepMind Technologies Limited, Apache License 2.0. See NOTICE.
//! Metal source for collisions and constraint rows (phase 1b), appended to the phase 1a source.
//!
//! Rows are written per world to a device buffer (`EFS` floats per row: the dense Jacobian row,
//! then pos, margin, frictionloss, R, D, aref, vel, type), in MuJoCo's order: dof friction, joint
//! limits, contacts. Kept out of threadgroup memory on purpose: threadgroup memory sets how many
//! worlds run at once (docs/gpu-physics-phase1.md).

use std::fmt::Write;

use crate::coll::{ConTables, MESH_HDR};
use crate::model::Tables;

pub const KERNEL_CONS: &str = "geas_cons";
pub const KERNEL_SOLVE: &str = "geas_solve";
pub const KERNEL_STEP_C: &str = "geas_step_c";
pub const KERNEL_PRE: &str = "geas_pre";
pub const KERNEL_POST: &str = "geas_post";
pub const KERNEL_STEP_F: &str = "geas_step_f";
pub const KERNEL_FA: &str = "geas_fa";
pub const KERNEL_FB: &str = "geas_fb";

const FUSED: &str = include_str!("msl_fused.metal.txt");

/// Solver source plus the fused one-kernel step (geas_step_f): every per-world array in threadgroup
/// memory, contact Jacobians applied on the fly (tables: dof chains per body, support dofs per pair,
/// reverse mass-matrix entries).
pub fn generate_fused(t: &Tables, c: &ConTables) -> String {
    let mut s = generate_solve(t, c);
    let (nv, nb) = (t.nv, t.nbody);
    // Dof chain of each body (its own dofs and every ancestor's).
    let mut ancd = vec![0i32; nb * nv];
    for b in 1..nb {
        let mut bb = b as i32;
        while bb > 0 {
            let (a, n) = (t.body_dofadr[bb as usize], t.body_dofnum[bb as usize]);
            for d in a..a + n {
                ancd[b * nv + d as usize] = 1;
            }
            bb = t.body_parent[bb as usize];
        }
    }
    // Support of each pair: dofs in exactly one of the two chains (shared ones cancel).
    let sup: Vec<Vec<i32>> = c
        .pairs
        .iter()
        .map(|p| {
            (0..nv)
                .filter(|&d| ancd[p.body1 as usize * nv + d] != ancd[p.body as usize * nv + d])
                .map(|d| d as i32)
                .collect()
        })
        .collect();
    let msf = sup.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
    let mut psup = vec![0i32; sup.len().max(1) * msf];
    for (p, v) in sup.iter().enumerate() {
        for (k, d) in v.iter().enumerate() {
            psup[p * msf + k] = *d;
        }
    }
    // A pair's support is one dof chain (every two support dofs are ancestor-related) when one body
    // is the world or an ancestor of the other: then J'DJ keeps M's tree sparsity.
    let anc_of = |a: usize, b: usize| -> bool {
        // dof a is an ancestor of (or equal to) dof b
        let mut j = b as i32;
        while j >= 0 {
            if j as usize == a {
                return true;
            }
            j = t.dof_parent[j as usize];
        }
        false
    };
    let ptree: Vec<i32> = if sup.is_empty() {
        vec![1]
    } else {
        sup.iter()
            .map(|v| {
                v.iter().all(|&a| {
                    v.iter()
                        .all(|&b| anc_of(a as usize, b as usize) || anc_of(b as usize, a as usize))
                }) as i32
            })
            .collect()
    };
    let pnsup: Vec<i32> = if sup.is_empty() {
        vec![0]
    } else {
        sup.iter().map(|v| v.len() as i32).collect()
    };
    let (mut tri_a, mut tri_b) = (Vec::new(), Vec::new());
    for ka in 0..msf as i32 {
        for kb in 0..=ka {
            tri_a.push(ka);
            tri_b.push(kb);
        }
    }
    // Hessian entry index of every support pair term (tri order), per distinct support set: tree
    // layout (M's rows: diagonal, then ancestors nearest first) and packed dense lower triangle.
    let mut madr_v = vec![0i32; nv];
    let mut ancl: Vec<Vec<i32>> = vec![Vec::new(); nv];
    {
        let mut adr = 0i32;
        for i in 0..nv {
            let mut a = t.dof_parent[i];
            while a >= 0 {
                ancl[i].push(a);
                a = t.dof_parent[a as usize];
            }
            madr_v[i] = adr;
            adr += 1 + ancl[i].len() as i32;
        }
    }
    let ntri_all = msf * (msf + 1) / 2;
    let mut sets: Vec<Vec<i32>> = Vec::new();
    let mut pset = Vec::new();
    for v in &sup {
        let id = match sets.iter().position(|x| x == v) {
            Some(i) => i,
            None => {
                sets.push(v.clone());
                sets.len() - 1
            }
        };
        pset.push(id as i32);
    }
    if pset.is_empty() {
        pset.push(0);
    }
    if sets.is_empty() {
        sets.push(Vec::new());
    }
    let (mut set_ht, mut set_hd) = (
        vec![0i32; sets.len() * ntri_all],
        vec![0i32; sets.len() * ntri_all],
    );
    for (si, v) in sets.iter().enumerate() {
        let mut tt = 0;
        for ka in 0..msf {
            for kb in 0..=ka {
                if ka < v.len() && kb < v.len() {
                    let (da, db) = (v[ka], v[kb]);
                    let (i, j) = (da.max(db) as usize, da.min(db) as usize);
                    set_hd[si * ntri_all + tt] = (i * (i + 1) / 2 + j) as i32;
                    set_ht[si * ntri_all + tt] = if i == j {
                        madr_v[i]
                    } else {
                        match ancl[i].iter().position(|&a| a as usize == j) {
                            Some(q) => madr_v[i] + 1 + q as i32,
                            None => -1,
                        }
                    };
                }
                tt += 1;
            }
        }
    }
    // Sparse M entries in storage order (row i: diagonal, then ancestors nearest first) and, per
    // dof a, the entries (i, a) of its descendants i.
    let (mut trin_a, mut trin_b) = (Vec::new(), Vec::new());
    for ka in 0..nv.max(2) as i32 - 1 {
        for kb in 0..=ka {
            trin_a.push(ka);
            trin_b.push(kb);
        }
    }
    let mut rev: Vec<Vec<(i32, i32)>> = vec![Vec::new(); nv];
    let mut e = 0i32;
    for i in 0..nv {
        e += 1;
        let mut a = t.dof_parent[i];
        while a >= 0 {
            rev[a as usize].push((e, i as i32));
            e += 1;
            a = t.dof_parent[a as usize];
        }
    }
    // Balanced M multiply: every term of y = M x as a flat list grouped by output row, split into
    // at most 32 contiguous pieces (one per lane) so the longest piece is as short as possible.
    let mb_tables = {
        let mut terms: Vec<Vec<(i32, i32)>> = vec![Vec::new(); nv];
        let mut e = 0i32;
        for i in 0..nv {
            terms[i].push((e, i as i32));
            e += 1;
            let mut a = t.dof_parent[i];
            while a >= 0 {
                terms[i].push((e, a));
                e += 1;
                a = t.dof_parent[a as usize];
            }
        }
        for i in 0..nv {
            let extra = rev[i].clone();
            terms[i].extend(extra);
        }
        let lanes = 32usize;
        if nv > lanes || nv == 0 {
            "#define MB_OK 0\n".to_string()
        } else {
            let mut np = vec![1usize; nv];
            let mut used = nv;
            while used < lanes {
                let (mut bi, mut bl) = (0usize, 0usize);
                for i in 0..nv {
                    let l = (terms[i].len() + np[i] - 1) / np[i];
                    if l > bl {
                        bl = l;
                        bi = i;
                    }
                }
                if bl <= 1 {
                    break;
                }
                np[bi] += 1;
                used += 1;
            }
            let (mut me, mut mc) = (Vec::new(), Vec::new());
            let (mut row, mut beg, mut len, mut first, mut npc) = (
                vec![-1i32; lanes],
                vec![0i32; lanes],
                vec![0i32; lanes],
                vec![0i32; lanes],
                vec![0i32; lanes],
            );
            let (mut lane, mut pmax, mut maxp) = (0usize, 1usize, 1usize);
            for i in 0..nv {
                let n = terms[i].len();
                let base = me.len();
                for &(ee, cc) in &terms[i] {
                    me.push(ee);
                    mc.push(cc);
                }
                let k = np[i];
                maxp = maxp.max(k);
                for q in 0..k {
                    let b = q * n / k;
                    let en = (q + 1) * n / k;
                    row[lane] = i as i32;
                    beg[lane] = (base + b) as i32;
                    len[lane] = (en - b) as i32;
                    first[lane] = (q == 0) as i32;
                    npc[lane] = if q == 0 { k as i32 } else { 0 };
                    pmax = pmax.max(en - b);
                    lane += 1;
                }
            }
            format!("#define MB_OK 1\n#define MB_PMAX {pmax}\n#define MB_MAXP {maxp}\nconstant short MB_ROW[32] = {{ {} }};\nconstant short MB_BEG[32] = {{ {} }};\nconstant char MB_LEN[32] = {{ {} }};\nconstant char MB_NP[32] = {{ {} }};\nconstant short MT_E[{}] = {{ {} }};\nconstant short MT_C[{}] = {{ {} }};\n",
                ints(&row), ints(&beg), ints(&len), ints(&npc), me.len(), ints(&me), mc.len(), ints(&mc))
        }
    };
    let mut rev_ptr = vec![0i32];
    let (mut rev_e, mut rev_c) = (Vec::new(), Vec::new());
    for r in &rev {
        for &(ee, cc) in r {
            rev_e.push(ee);
            rev_c.push(cc);
        }
        rev_ptr.push(rev_e.len() as i32);
    }
    let _ = write!(
        s,
        r#"
// ---------------- fused-step tables ----------------
#define MSF {msf}
constant char ANCD[NB * NV] = {{ {ancd} }};
constant short PAIR_SUP[NPAIR1 * MSF] = {{ {psup} }};
constant short PAIR_NSUP[NPAIR1] = {{ {pnsup} }};
constant char PAIR_TREE[NPAIR1] = {{ {ptree} }};
constant short TRI_A[{ntri}] = {{ {tri_a} }};
constant short TRI_B[{ntri}] = {{ {tri_b} }};
constant short TRIN_A[{ntrin}] = {{ {trin_a} }};
constant short TRIN_B[{ntrin}] = {{ {trin_b} }};
constant short PSET[NPAIR1] = {{ {pset} }};             // support set of each pair
constant short SET_HT[{nsetht}] = {{ {set_ht} }};       // tree-layout H index per (set, support pair)
constant short SET_HD[{nsetht}] = {{ {set_hd} }};       // packed dense H index per (set, support pair)
#define NTRI_ALL {ntri_all}
constant short REV_PTR[NV + 1] = {{ {rev_ptr} }};
constant short REV_E[{nrev}] = {{ {rev_e} }};
constant short REV_C[{nrev}] = {{ {rev_c} }};
constant short BCH_PTR[NB + 1] = {{ {bch_ptr} }};   // each body's dof chain as a flat list
constant short BCH_IDX[{nbch}] = {{ {bch_idx} }};
"#,
        ancd = ints(&ancd),
        psup = ints(&psup),
        pnsup = ints(&pnsup),
        ptree = ints(&ptree),
        ntri = tri_a.len(),
        tri_a = ints(&tri_a),
        tri_b = ints(&tri_b),
        ntrin = trin_a.len().max(1),
        trin_a = ints(&trin_a),
        trin_b = ints(&trin_b),
        rev_ptr = ints(&rev_ptr),
        pset = ints(&pset),
        nsetht = set_ht.len().max(1),
        set_ht = ints(&set_ht),
        set_hd = ints(&set_hd),
        ntri_all = ntri_all,
        nrev = rev_e.len().max(1),
        rev_e = ints(&rev_e),
        rev_c = ints(&rev_c),
        bch_ptr = ints(&{
            let mut p = vec![0i32];
            let mut n = 0;
            for b in 0..nb {
                n += (0..nv).filter(|&d| ancd[b * nv + d] != 0).count() as i32;
                p.push(n);
            }
            p
        }),
        nbch = (0..nb * nv).filter(|&i| ancd[i] != 0).count().max(1),
        bch_idx = ints(&{
            let mut v: Vec<i32> = Vec::new();
            for b in 0..nb {
                for d in 0..nv {
                    if ancd[b * nv + d] != 0 {
                        v.push(d as i32);
                    }
                }
            }
            if v.is_empty() {
                vec![0]
            } else {
                v
            }
        }),
    );
    s.push_str(&mb_tables);
    s.push_str(FUSED);
    s
}

const SPLIT: &str = include_str!("msl_split.metal.txt");

/// Solver source plus the split step (geas_pre + geas_post; geas_post needs a tree-sparse Hessian).
pub fn generate_split(t: &Tables, c: &ConTables) -> String {
    let mut s = generate_solve(t, c);
    s.push_str(SPLIT);
    s
}

const SOLVE: &str = include_str!("msl_solve.metal.txt");

/// Constraint source plus the Newton solver and its check kernel.
pub fn generate_solve(t: &Tables, c: &ConTables) -> String {
    let mut s = generate(t, c);
    s.push_str(
        &SOLVE
            .replace("{tol:.9e}", &format!("{:.9e}", c.tolerance))
            .replace("{ls_tol:.9e}", &format!("{:.9e}", c.ls_tolerance))
            .replace("{ls_iter}", &c.ls_iterations.to_string())
            .replace("{iter}", &c.iterations.to_string()),
    );
    s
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

/// Full source: the phase 1a kernels plus the constraint kernel.
pub fn generate(t: &Tables, c: &ConTables) -> String {
    let mut s = crate::msl::generate(t);
    let np = c.pairs.len();
    let p = &c.pairs;
    let cat = |f: &dyn Fn(&crate::coll::PlanePair) -> Vec<f64>| {
        p.iter().flat_map(f).collect::<Vec<f64>>()
    };
    // Last dof of each body or of its nearest ancestor with dofs (the head of its dof chain).
    let mut ldof = vec![-1i32; t.nbody];
    for b in 1..t.nbody {
        ldof[b] = if t.body_dofnum[b] > 0 {
            t.body_dofadr[b] + t.body_dofnum[b] - 1
        } else {
            ldof[t.body_parent[b] as usize]
        };
    }
    // Sparse mass-matrix entries (row, column), for building the tree-sparse Hessian.
    let (mut ent_i, mut ent_j) = (Vec::new(), Vec::new());
    for i in 0..t.nv {
        ent_i.push(i as i32);
        ent_j.push(i as i32);
        let mut a = t.dof_parent[i];
        while a >= 0 {
            ent_i.push(i as i32);
            ent_j.push(a);
            a = t.dof_parent[a as usize];
        }
    }
    // H = M + J'DJ keeps M's tree sparsity when every contact Jacobian lives on one body's dof
    // chain (contacts against the world): true for every pair type supported so far.
    let tree_h = c.pairs.iter().all(|p| p.body1 == 0 || p.body == 0);
    let _ = write!(
        s,
        r#"
// ---------------- phase 1b: collisions and constraint rows ----------------
#define TREE_H {tree_h}
constant short ENT_I[NM] = {{ {ent_i} }};
constant short ENT_J[NM] = {{ {ent_j} }};
#define NPAIR {np}
#define NPAIR1 {np1}
#define NEFCMAX {nefc}
#define NEFCROWS {nefcrows}
#define EFS (NV + 8)
#define IMPRATIO {impratio:.9e}f
#define MESHHDR {mesh_hdr}
constant short BODY_LDOF[NB] = {{ {ldof} }};
#define CMAX {cmax}
constant short PAIR_KIND[NPAIR1] = {{ {pkind} }};
constant float PAIR_RB[NPAIR1] = {{ {prb} }};
constant short PAIR_B1[NPAIR1] = {{ {pb1} }};
constant short PAIR_BODY[NPAIR1] = {{ {pbody} }};
constant float PAIR_P1POS[NPAIR1 * 3] = {{ {pp1pos} }};
constant float PAIR_P1QUAT[NPAIR1 * 4] = {{ {pp1quat} }};
constant float PAIR_SIZE1[NPAIR1 * 3] = {{ {psize1} }};
constant float PAIR_SIZE2[NPAIR1 * 3] = {{ {psize2} }};
constant short PAIR_MESH[NPAIR1] = {{ {pmesh} }};
constant short PAIR_CONDIM[NPAIR1] = {{ {pcondim} }};
constant float PAIR_GPOS[NPAIR1 * 3] = {{ {pgpos} }};
constant float PAIR_GQUAT[NPAIR1 * 4] = {{ {pgquat} }};
constant float PAIR_PPOS[NPAIR1 * 3] = {{ {pppos} }};
constant float PAIR_PNORM[NPAIR1 * 3] = {{ {ppnorm} }};
constant float PAIR_SOLREF[NPAIR1 * 2] = {{ {psolref} }};
constant float PAIR_SOLIMP[NPAIR1 * 5] = {{ {psolimp} }};
constant float PAIR_FRIC[NPAIR1 * 5] = {{ {pfric} }};
constant float PAIR_MARGIN[NPAIR1] = {{ {pmargin} }};
constant float PAIR_GAP[NPAIR1] = {{ {pgap} }};
constant int MESH_H[{nmh}] = {{ {mhdr} }};
constant short JNT_LIMITED[NJ] = {{ {jlim} }};
constant float JNT_RANGE[NJ * 2] = {{ {jrange} }};
constant float JNT_MARGIN[NJ] = {{ {jmargin} }};
constant float JNT_SOLREF[NJ * 2] = {{ {jsolref} }};
constant float JNT_SOLIMP[NJ * 5] = {{ {jsolimp} }};
constant float DOF_SOLREF[NV * 2] = {{ {dsolref} }};
constant float DOF_SOLIMP[NV * 5] = {{ {dsolimp} }};
constant float BODY_IW[NB * 2] = {{ {biw} }};
constant float DOF_IW[NV] = {{ {diw} }};
"#,
        tree_h = tree_h as i32,
        ent_i = ints(&ent_i),
        ent_j = ints(&ent_j),
        np1 = np.max(1),
        nefc = c.nefc_cap,
        nefcrows = c.nefc_max,
        impratio = c.impratio,
        mesh_hdr = MESH_HDR,
        ldof = ints(&ldof),
        cmax = c.cmax,
        pkind = ints(&p.iter().map(|x| x.kind).collect::<Vec<_>>()),
        prb = floats(&cat(&|x| vec![x.rb])),
        pb1 = ints(&p.iter().map(|x| x.body1).collect::<Vec<_>>()),
        pp1pos = floats(&cat(&|x| x.pos1.to_vec())),
        pp1quat = floats(&cat(&|x| x.quat1.to_vec())),
        psize1 = floats(&cat(&|x| x.size1.to_vec())),
        psize2 = floats(&cat(&|x| x.size2.to_vec())),
        pbody = ints(&p.iter().map(|x| x.body).collect::<Vec<_>>()),
        pmesh = ints(&p.iter().map(|x| x.mesh).collect::<Vec<_>>()),
        pcondim = ints(&p.iter().map(|x| x.condim).collect::<Vec<_>>()),
        pgpos = floats(&cat(&|x| x.geom_pos.to_vec())),
        pgquat = floats(&cat(&|x| x.geom_quat.to_vec())),
        pppos = floats(&cat(&|x| x.plane_pos.to_vec())),
        ppnorm = floats(&cat(&|x| x.plane_normal.to_vec())),
        psolref = floats(&cat(&|x| x.solref.to_vec())),
        psolimp = floats(&cat(&|x| x.solimp.to_vec())),
        pfric = floats(&cat(&|x| x.friction.to_vec())),
        pmargin = floats(&cat(&|x| vec![x.margin])),
        pgap = floats(&cat(&|x| vec![x.gap])),
        nmh = c.mesh.hdr.len().max(1),
        mhdr = ints(&c.mesh.hdr),
        jlim = ints(&c.jnt_limited),
        jrange = floats(&c.jnt_range),
        jmargin = floats(&c.jnt_margin),
        jsolref = floats(&c.jnt_solref),
        jsolimp = floats(&c.jnt_solimp),
        dsolref = floats(&c.dof_solref),
        dsolimp = floats(&c.dof_solimp),
        biw = floats(&c.body_invweight0),
        diw = floats(&c.dof_invweight0),
    );
    s.push_str(CONS);
    s
}

const CONS: &str = include_str!("msl_cons.metal.txt");
