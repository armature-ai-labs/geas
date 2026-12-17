// SPDX-License-Identifier: Apache-2.0
// Portions of this file re-implement MuJoCo algorithms (https://github.com/google-deepmind/mujoco),
// Copyright 2021 DeepMind Technologies Limited, Apache License 2.0. See NOTICE.
//! Collision and constraint tables (phase 1b).
//!
//! Supported so far: world planes against convex meshes (MuJoCo `mjc_PlaneConvex` with the
//! hill-climbing support on the mesh's convex hull graph), joint limits on hinges, dof friction
//! loss, pyramidal friction cones. Other colliding geom pairs (for example mesh against mesh
//! self-collision) are listed in `unsupported` so callers can see what is missing.

use mujoco_rs::mujoco_c::*;

pub const GEOM_PLANE: i32 = 0;
pub const GEOM_MESH: i32 = 7;
/// Upper bound on contacts per world on the GPU.
pub const CMAX_LIMIT: usize = 64;

fn vi(p: *const i32, n: usize) -> Vec<i32> {
    (0..n).map(|k| unsafe { *p.add(k) }).collect()
}
fn vf(p: *const f64, n: usize) -> Vec<f64> {
    (0..n).map(|k| unsafe { *p.add(k) }).collect()
}

pub const GEOM_SPHERE: i32 = 2;
pub const GEOM_CAPSULE: i32 = 3;
pub const GEOM_BOX: i32 = 6;

/// Collision pair kinds handled on the GPU (MuJoCo collision function in brackets).
pub const KIND_PLANE_MESH: i32 = 0; // mjc_PlaneConvex
pub const KIND_PLANE_SPHERE: i32 = 1; // mjc_PlaneSphere
pub const KIND_PLANE_CAPSULE: i32 = 2; // mjc_PlaneCapsule
pub const KIND_PLANE_BOX: i32 = 3; // mjc_PlaneBox
pub const KIND_SPHERE_SPHERE: i32 = 4; // mjc_SphereSphere
pub const KIND_SPHERE_CAPSULE: i32 = 5; // mjc_SphereCapsule
pub const KIND_CAPSULE_CAPSULE: i32 = 6; // mjc_CapsuleCapsule
/// Convex mesh vs convex mesh (mjc_Convex with nativeccd + multiccd), computed by the geas_mm
/// kernel (ccd_mesh.h) before the front kernel; `mesh` is then the pair's slot in its output.
pub const KIND_MESH_MESH: i32 = 7;

/// One collision pair with MuJoCo's combined contact parameters. Geom 1 (`plane_geom`) has the
/// lower geom type, as in MuJoCo's collision table; the contact normal points from geom 1 to 2.
#[derive(Clone, Debug)]
pub struct PlanePair {
    pub kind: i32,
    /// Geom 1 (a plane for the plane kinds).
    pub plane_geom: i32,
    /// Geom 2.
    pub mesh_geom: i32,
    pub body1: i32,
    /// Body of geom 2.
    pub body: i32,
    pub pos1: [f64; 3],
    pub quat1: [f64; 4],
    pub size1: [f64; 3],
    pub geom_pos: [f64; 3],
    pub geom_quat: [f64; 4],
    pub size2: [f64; 3],
    pub plane_pos: [f64; 3],
    pub plane_normal: [f64; 3],
    pub mesh: i32,
    /// Mesh-mesh pairs: packed mesh index of geom 1 and geom 2 (-1 otherwise).
    pub mesh1: i32,
    pub mesh2: i32,
    pub maxcon: i32,
    /// rbound(geom 1) + rbound(geom 2) + margin for the bounding-sphere test; 0 if either geom is
    /// a plane (no test).
    pub rb: f64,
    pub condim: i32,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub friction: [f64; 5],
    pub margin: f64,
    pub gap: f64,
    /// True if geom 2 has the higher priority, so a per-world geom-2 friction decides.
    pub mesh_decides_friction: bool,
}

/// Mesh data packed for the GPU (local indices). Header per mesh, `MESH_HDR` ints:
/// nvert, vert (float offset), npoly, polynormal (float offset), graph (int offset, -1 = none),
/// extrema, polymapadr, polymapnum, polymap, polyvertadr, polyvertnum, polyvert (int offsets).
pub const MESH_HDR: usize = 12;
#[derive(Clone, Debug, Default)]
pub struct MeshPack {
    pub hdr: Vec<i32>,
    pub ints: Vec<i32>,
    pub floats: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct ConTables {
    pub pairs: Vec<PlanePair>,
    pub unsupported: Vec<(i32, i32)>,
    /// Mesh-mesh pairs (KIND_MESH_MESH), the largest polygon and vertex degree of their meshes,
    /// and MuJoCo's ccd settings.
    pub nmm: usize,
    pub npolymax: usize,
    pub ndegmax: usize,
    pub ccd_iterations: i32,
    pub ccd_tolerance: f64,
    pub mesh: MeshPack,
    pub jnt_limited: Vec<i32>,
    pub jnt_range: Vec<f64>,
    pub jnt_margin: Vec<f64>,
    pub jnt_solref: Vec<f64>,
    pub jnt_solimp: Vec<f64>,
    pub dof_solref: Vec<f64>,
    pub dof_solimp: Vec<f64>,
    pub dof_frictionloss: Vec<f64>,
    pub body_invweight0: Vec<f64>,
    pub dof_invweight0: Vec<f64>,
    pub impratio: f64,
    /// Contact capacity per world.
    pub cmax: usize,
    /// Solver options (Newton only).
    pub tolerance: f64,
    pub ls_tolerance: f64,
    pub iterations: i32,
    pub ls_iterations: i32,
    /// Upper bound on constraint rows per world.
    /// Rows allocated per world in the efc scratch: the row cap plus room for the per-world
    /// contact list and row bookkeeping (CS), which lives in device memory after the rows.
    pub nefc_max: usize,
    /// Most constraint rows a world can have (NEFCMAX on the GPU).
    pub nefc_cap: usize,
}

fn pack_mesh(m: &mjModel, id: usize, pack: &mut MeshPack) {
    unsafe {
        let vadr = *m.mesh_vertadr.add(id) as usize;
        let nvert = *m.mesh_vertnum.add(id) as usize;
        let padr = *m.mesh_polyadr.add(id) as usize;
        let npoly = *m.mesh_polynum.add(id) as usize;
        let gadr = *m.mesh_graphadr.add(id);
        let mut h = vec![0i32; MESH_HDR];
        h[0] = nvert as i32;
        h[1] = pack.floats.len() as i32;
        for k in 0..3 * nvert {
            pack.floats.push(*m.mesh_vert.add(3 * vadr + k));
        }
        h[2] = npoly as i32;
        h[3] = pack.floats.len() as i32;
        for k in 0..3 * npoly {
            pack.floats
                .push(*m.mesh_polynormal.add(3 * padr + k) as f32);
        }
        // Hull graph: [numvert, numface, vert_edgeadr[numvert], vert_globalid[numvert], edges...].
        if gadr >= 0 && nvert >= 10 {
            let g = m.mesh_graph.add(gadr as usize);
            let nv = *g as usize;
            let edgeadr = g.add(2);
            let mut end = 2 + 2 * nv;
            for v in 0..nv {
                let mut i = *edgeadr.add(v) as usize;
                while *g.add(2 + 2 * nv + i) >= 0 {
                    i += 1;
                }
                end = end.max(2 + 2 * nv + i + 1);
            }
            h[4] = pack.ints.len() as i32;
            for k in 0..end {
                pack.ints.push(*g.add(k));
            }
            h[5] = pack.ints.len() as i32;
            for k in 0..27 {
                pack.ints.push(*m.mesh_extrema.add(27 * id + k));
            }
        } else {
            h[4] = -1;
            h[5] = -1;
        }
        // Polygon map per vertex (rebased to this mesh's polymap block).
        let pm0 = if nvert > 0 {
            *m.mesh_polymapadr.add(vadr)
        } else {
            0
        };
        h[6] = pack.ints.len() as i32;
        for v in 0..nvert {
            pack.ints.push(*m.mesh_polymapadr.add(vadr + v) - pm0);
        }
        h[7] = pack.ints.len() as i32;
        let mut npm = 0;
        for v in 0..nvert {
            let n = *m.mesh_polymapnum.add(vadr + v);
            pack.ints.push(n);
            npm = npm.max(*m.mesh_polymapadr.add(vadr + v) - pm0 + n);
        }
        h[8] = pack.ints.len() as i32;
        for k in 0..npm as usize {
            pack.ints.push(*m.mesh_polymap.add(pm0 as usize + k));
        }
        let pv0 = if npoly > 0 {
            *m.mesh_polyvertadr.add(padr)
        } else {
            0
        };
        h[9] = pack.ints.len() as i32;
        let mut npv = 0;
        for p in 0..npoly {
            pack.ints.push(*m.mesh_polyvertadr.add(padr + p) - pv0);
        }
        h[10] = pack.ints.len() as i32;
        for p in 0..npoly {
            let n = *m.mesh_polyvertnum.add(padr + p);
            pack.ints.push(n);
            npv = npv.max(*m.mesh_polyvertadr.add(padr + p) - pv0 + n);
        }
        h[11] = pack.ints.len() as i32;
        for k in 0..npv as usize {
            pack.ints.push(*m.mesh_polyvert.add(pv0 as usize + k));
        }
        pack.hdr.extend(h);
    }
}

fn quat2mat(q: &[f64]) -> [f64; 9] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ]
}

/// MuJoCo mj_contactParam for two geoms (no explicit pairs, no flex).
fn contact_param(m: &mjModel, g1: usize, g2: usize) -> (i32, [f64; 2], [f64; 5], [f64; 5], i32) {
    unsafe {
        let p1 = *m.geom_priority.add(g1);
        let p2 = *m.geom_priority.add(g2);
        let c1 = *m.geom_condim.add(g1);
        let c2 = *m.geom_condim.add(g2);
        let s1 = *m.geom_solmix.add(g1);
        let s2 = *m.geom_solmix.add(g2);
        let r1 = vf(m.geom_solref.add(2 * g1), 2);
        let r2 = vf(m.geom_solref.add(2 * g2), 2);
        let i1 = vf(m.geom_solimp.add(5 * g1), 5);
        let i2 = vf(m.geom_solimp.add(5 * g2), 5);
        let f1 = vf(m.geom_friction.add(3 * g1), 3);
        let f2 = vf(m.geom_friction.add(3 * g2), 3);
        let (mut condim, mut solref, mut solimp, mut fri) = (0, [0.0; 2], [0.0; 5], [0.0; 3]);
        let decider;
        if p1 > p2 {
            condim = c1;
            solref.copy_from_slice(&r1);
            solimp.copy_from_slice(&i1);
            fri.copy_from_slice(&f1);
            decider = 1;
        } else if p1 < p2 {
            condim = c2;
            solref.copy_from_slice(&r2);
            solimp.copy_from_slice(&i2);
            fri.copy_from_slice(&f2);
            decider = 2;
        } else {
            condim = condim.max(c1).max(c2);
            let minval = 1e-15;
            let mix = if s1 >= minval && s2 >= minval {
                s1 / (s1 + s2)
            } else if s1 < minval && s2 < minval {
                0.5
            } else if s1 < minval {
                0.0
            } else {
                1.0
            };
            for i in 0..2 {
                solref[i] = if r1[0] > 0.0 && r2[0] > 0.0 {
                    mix * r1[i] + (1.0 - mix) * r2[i]
                } else {
                    r1[i].min(r2[i])
                };
            }
            for i in 0..5 {
                solimp[i] = mix * i1[i] + (1.0 - mix) * i2[i];
            }
            for i in 0..3 {
                fri[i] = f1[i].max(f2[i]);
            }
            decider = 0;
        }
        let friction = [fri[0], fri[0], fri[1], fri[2], fri[2]].map(|x| x.max(1e-5));
        (condim, solref, solimp, friction, decider)
    }
}

fn is_ancestor(parent: &[i32], a: i32, mut b: i32) -> bool {
    while b > 0 {
        if b == a {
            return true;
        }
        b = parent[b as usize];
    }
    false
}

impl ConTables {
    /// Tables without mesh-mesh pairs (they are listed in `unsupported`).
    pub fn from_model(m: &mjModel) -> Result<Self, String> {
        Self::from_model_opts(m, false)
    }

    /// `mesh_mesh`: include convex mesh-mesh pairs (KIND_MESH_MESH, needs the geas_mm kernel).
    pub fn from_model_opts(m: &mjModel, mesh_mesh: bool) -> Result<Self, String> {
        if m.opt.cone != 0 {
            return Err("only pyramidal friction cones are supported".into());
        }
        if m.opt.solver != 2 {
            return Err("only the Newton solver is supported".into());
        }
        if m.nv > 32 {
            return Err("more than 32 dofs not supported yet (one lane per dof)".into());
        }
        if m.npair != 0 || m.nexclude != 0 {
            return Err("explicit contact pairs and excludes not supported yet".into());
        }
        let (ng, nb, nj, nv) = (
            m.ngeom as usize,
            m.nbody as usize,
            m.njnt as usize,
            m.nv as usize,
        );
        let gtype = vi(m.geom_type, ng);
        let gct = vi(m.geom_contype, ng);
        let gca = vi(m.geom_conaffinity, ng);
        let gbody = vi(m.geom_bodyid, ng);
        let gdata = vi(m.geom_dataid, ng);
        let bparent = vi(m.body_parentid, nb);
        let bweld = vi(m.body_weldid, nb);
        let filterparent = m.opt.disableflags & (mjtDisableBit::mjDSBL_FILTERPARENT as i32) == 0;
        if m.npair > 0 {
            return Err("explicit <contact><pair> entries are not supported yet".into());
        }
        // <contact><exclude> body pairs (signature = body1 << 16 | body2, body1 < body2).
        let excluded: Vec<i32> = unsafe {
            (0..m.nexclude as usize)
                .map(|i| *m.exclude_signature.add(i))
                .collect()
        };
        let mut pairs = Vec::new();
        let mut unsupported = Vec::new();
        let mut pack = MeshPack::default();
        let mut mesh_of: Vec<(i32, i32)> = Vec::new();
        let (mut nmm, mut npolymax, mut ndegmax) = (0usize, 0usize, 0usize);
        if mesh_mesh {
            let off = mjtDisableBit::mjDSBL_NATIVECCD as i32 | mjtDisableBit::mjDSBL_MULTICCD as i32;
            if m.opt.disableflags & off != 0 {
                return Err("mesh-mesh pairs on the GPU need MuJoCo's nativeccd and multiccd (both on by default)".into());
            }
        }
        for g1 in 0..ng {
            for g2 in g1 + 1..ng {
                if (gct[g1] & gca[g2]) == 0 && (gct[g2] & gca[g1]) == 0 {
                    continue;
                }
                let (b1, b2) = (bweld[gbody[g1] as usize], bweld[gbody[g2] as usize]);
                if b1 == b2 {
                    continue;
                }
                {
                    let (x, y) = (gbody[g1].min(gbody[g2]), gbody[g1].max(gbody[g2]));
                    if excluded.contains(&((x << 16) + y)) {
                        continue;
                    }
                }
                if filterparent && b1 != 0 && b2 != 0 {
                    let (p1, p2) = (
                        bweld[bparent[b1 as usize] as usize],
                        bweld[bparent[b2 as usize] as usize],
                    );
                    if p1 == b2 || p2 == b1 {
                        continue;
                    }
                }
                let _ = is_ancestor;
                // MuJoCo calls the collision function with the lower geom type first.
                let (a, b) = if gtype[g1] <= gtype[g2] {
                    (g1, g2)
                } else {
                    (g2, g1)
                };
                let (ta, tb) = (gtype[a], gtype[b]);
                let world_plane = ta == GEOM_PLANE && gbody[a] == 0;
                let kind = match (ta, tb) {
                    (GEOM_PLANE, GEOM_MESH) if world_plane => KIND_PLANE_MESH,
                    (GEOM_PLANE, GEOM_SPHERE) if world_plane => KIND_PLANE_SPHERE,
                    (GEOM_PLANE, GEOM_CAPSULE) if world_plane => KIND_PLANE_CAPSULE,
                    (GEOM_PLANE, GEOM_BOX) if world_plane => KIND_PLANE_BOX,
                    (GEOM_SPHERE, GEOM_SPHERE) => KIND_SPHERE_SPHERE,
                    (GEOM_SPHERE, GEOM_CAPSULE) => KIND_SPHERE_CAPSULE,
                    (GEOM_CAPSULE, GEOM_CAPSULE) => KIND_CAPSULE_CAPSULE,
                    (GEOM_MESH, GEOM_MESH) if mesh_mesh => KIND_MESH_MESH,
                    _ => -1,
                };
                if kind < 0 {
                    unsupported.push((a as i32, b as i32));
                    continue;
                }
                let mut packed = |mid: i32| -> i32 {
                    match mesh_of.iter().find(|x| x.0 == mid) {
                        Some(x) => x.1,
                        None => {
                            let k = (pack.hdr.len() / MESH_HDR) as i32;
                            pack_mesh(m, mid as usize, &mut pack);
                            mesh_of.push((mid, k));
                            k
                        }
                    }
                };
                let (mut mesh1, mut mesh2) = (-1, -1);
                let mesh = if kind == KIND_PLANE_MESH {
                    packed(gdata[b])
                } else if kind == KIND_MESH_MESH {
                    mesh1 = packed(gdata[a]);
                    mesh2 = packed(gdata[b]);
                    for &mid in &[gdata[a], gdata[b]] {
                        unsafe {
                            let (va, nvv) = (*m.mesh_vertadr.add(mid as usize) as usize, *m.mesh_vertnum.add(mid as usize) as usize);
                            let (pa, np) = (*m.mesh_polyadr.add(mid as usize) as usize, *m.mesh_polynum.add(mid as usize) as usize);
                            for v in 0..nvv {
                                ndegmax = ndegmax.max(*m.mesh_polymapnum.add(va + v) as usize);
                            }
                            for p in 0..np {
                                npolymax = npolymax.max(*m.mesh_polyvertnum.add(pa + p) as usize);
                            }
                        }
                    }
                    let gm = unsafe { *m.geom_margin.add(a) + *m.geom_margin.add(b) + *m.geom_gap.add(a) + *m.geom_gap.add(b) };
                    if gm != 0.0 {
                        return Err(format!("geoms {a},{b}: mesh-mesh pairs need zero margin and gap on the GPU"));
                    }
                    nmm += 1;
                    nmm as i32 - 1
                } else {
                    -1
                };
                let (condim, solref, solimp, friction, decider) = contact_param(m, a, b);
                if condim != 1 && condim != 3 {
                    return Err(format!(
                        "geoms {a},{b}: condim {condim} not supported yet (1 or 3)"
                    ));
                }
                let v3 = |p: *const f64, g: usize| unsafe {
                    [*p.add(3 * g), *p.add(3 * g + 1), *p.add(3 * g + 2)]
                };
                let v4 = |p: *const f64, g: usize| unsafe {
                    [
                        *p.add(4 * g),
                        *p.add(4 * g + 1),
                        *p.add(4 * g + 2),
                        *p.add(4 * g + 3),
                    ]
                };
                let pm = quat2mat(&v4(m.geom_quat, a));
                let margin = unsafe { *m.geom_margin.add(a) + *m.geom_margin.add(b) };
                let gap = unsafe { *m.geom_gap.add(a) + *m.geom_gap.add(b) };
                let maxcon = match kind {
                    KIND_PLANE_MESH | KIND_PLANE_BOX | KIND_MESH_MESH => 4,
                    KIND_PLANE_CAPSULE | KIND_CAPSULE_CAPSULE => 2,
                    _ => 1,
                };
                pairs.push(PlanePair {
                    kind,
                    plane_geom: a as i32,
                    mesh_geom: b as i32,
                    body1: gbody[a],
                    body: gbody[b],
                    pos1: v3(m.geom_pos, a),
                    quat1: v4(m.geom_quat, a),
                    size1: v3(m.geom_size, a),
                    geom_pos: v3(m.geom_pos, b),
                    geom_quat: v4(m.geom_quat, b),
                    size2: v3(m.geom_size, b),
                    plane_pos: v3(m.geom_pos, a),
                    plane_normal: [pm[2], pm[5], pm[8]],
                    mesh,
                    mesh1,
                    mesh2,
                    maxcon,
                    rb: unsafe {
                        let (r1, r2) = (*m.geom_rbound.add(a), *m.geom_rbound.add(b));
                        if r1 <= 0.0 || r2 <= 0.0 {
                            0.0
                        } else {
                            r1 + r2 + margin
                        }
                    },
                    condim,
                    solref,
                    solimp,
                    friction,
                    margin,
                    gap,
                    mesh_decides_friction: decider == 2,
                });
            }
        }
        let jnt_limited: Vec<i32> = (0..nj)
            .map(|j| unsafe { (*m.jnt_limited.add(j)) as i32 })
            .collect();
        // Limit rows: one per limited joint, two only if the range is narrower than twice the margin.
        let nlim: usize = (0..nj)
            .filter(|&j| jnt_limited[j] != 0)
            .map(|j| unsafe {
                let (lo, hi, mg) = (
                    *m.jnt_range.add(2 * j),
                    *m.jnt_range.add(2 * j + 1),
                    *m.jnt_margin.add(j),
                );
                if hi - lo <= 2.0 * mg {
                    2
                } else {
                    1
                }
            })
            .sum();
        let rows_per_contact = |c: i32| if c == 1 { 1 } else { 2 * (c as usize - 1) };
        // Contact capacity per world: every pair's maximum, capped (MuJoCo grows its contact
        // buffer; on the GPU the list is fixed, and an overflow is reported per world).
        let cmax_env: Option<usize> = std::env::var("GEAS_CMAX").ok().and_then(|x| x.parse().ok());
        // Mesh-mesh (self) contacts are rare and short: room for 8 of them in total, not 4 per
        // pair, so the per-world contact list (threadgroup memory) stays small.
        let cmax = (pairs
            .iter()
            .filter(|p| p.kind != KIND_MESH_MESH)
            .map(|p| p.maxcon as usize)
            .sum::<usize>()
            + (4 * nmm).min(8))
        .min(cmax_env.unwrap_or(CMAX_LIMIT))
        .max(1);
        let maxrows = pairs
            .iter()
            .map(|p| rows_per_contact(p.condim))
            .max()
            .unwrap_or(1);
        let ncontact_rows = cmax * maxrows;
        Ok(Self {
            nefc_max: {
                let cap = (nv + nlim + ncontact_rows).max(1);
                let cs_bytes = 40 * cmax + 2 * cmax + 6 * cap + 64;
                cap + (cs_bytes / 4).div_ceil(nv + 8)
            },
            nefc_cap: (nv + nlim + ncontact_rows).max(1),
            pairs,
            unsupported,
            nmm,
            npolymax: npolymax.max(3),
            ndegmax: ndegmax.max(3),
            ccd_iterations: m.opt.ccd_iterations,
            ccd_tolerance: m.opt.ccd_tolerance,
            mesh: pack,
            jnt_limited,
            jnt_range: vf(m.jnt_range, 2 * nj),
            jnt_margin: vf(m.jnt_margin, nj),
            jnt_solref: vf(m.jnt_solref, 2 * nj),
            jnt_solimp: vf(m.jnt_solimp, 5 * nj),
            dof_solref: vf(m.dof_solref, 2 * nv),
            dof_solimp: vf(m.dof_solimp, 5 * nv),
            dof_frictionloss: vf(m.dof_frictionloss, nv),
            body_invweight0: vf(m.body_invweight0, 2 * nb),
            dof_invweight0: vf(m.dof_invweight0, nv),
            impratio: m.opt.impratio,
            cmax,
            tolerance: m.opt.tolerance,
            ls_tolerance: m.opt.ls_tolerance,
            iterations: m.opt.iterations,
            ls_iterations: m.opt.ls_iterations,
        })
    }
}
