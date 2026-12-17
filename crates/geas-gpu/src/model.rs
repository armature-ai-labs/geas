//! Model tables read from a compiled MuJoCo model, plus the tree structure the GPU kernel walks.
//!
//! Supported so far: one free joint on a root body, hinge joints, bodies with any number of
//! hinges; joint-transmission actuators with fixed gain and no or affine bias (motors and position
//! servos); dof damping, hinge stiffness, armature; Euler and implicitfast integrators. Anything
//! else is rejected at load so a model never runs with silently missing physics.

use std::ffi::CString;

use mujoco_rs::mujoco_c::*;

pub const JNT_FREE: i32 = 0;
pub const JNT_HINGE: i32 = 3;
pub const INT_EULER: i32 = 0;
pub const INT_IMPLICITFAST: i32 = 3;

/// Owned MuJoCo model (freed on drop).
pub struct Model(pub *mut mjModel);
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { mj_deleteModel(self.0) }
    }
}

impl Model {
    pub fn load(path: &str) -> Result<Self, String> {
        let c = CString::new(path).map_err(|e| e.to_string())?;
        let mut err = [0i8; 1000];
        let m = unsafe { mj_loadXML(c.as_ptr(), std::ptr::null(), err.as_mut_ptr(), 1000) };
        if m.is_null() {
            let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("load {path}: {msg}"));
        }
        Ok(Self(m))
    }
    pub fn raw(&self) -> &mjModel {
        unsafe { &*self.0 }
    }
    pub fn raw_mut(&mut self) -> &mut mjModel {
        unsafe { &mut *self.0 }
    }
}

fn vi(p: *const i32, n: usize) -> Vec<i32> {
    (0..n).map(|k| unsafe { *p.add(k) }).collect()
}
fn vf(p: *const f64, n: usize) -> Vec<f64> {
    (0..n).map(|k| unsafe { *p.add(k) }).collect()
}

/// Everything the GPU kernels need, in MuJoCo's layout.
#[derive(Clone, Debug)]
pub struct Tables {
    pub nbody: usize,
    pub njnt: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub timestep: f64,
    pub integrator: i32,
    /// Euler only: damping integrated implicitly (MuJoCo's eulerdamp flag, on by default).
    pub eulerdamp: bool,
    pub gravity: [f64; 3],
    pub body_parent: Vec<i32>,
    pub body_root: Vec<i32>,
    pub body_jntadr: Vec<i32>,
    pub body_jntnum: Vec<i32>,
    pub body_dofadr: Vec<i32>,
    pub body_dofnum: Vec<i32>,
    pub body_pos: Vec<f64>,
    pub body_quat: Vec<f64>,
    pub body_ipos: Vec<f64>,
    pub body_iquat: Vec<f64>,
    pub body_mass: Vec<f64>,
    pub body_subtreemass: Vec<f64>,
    pub body_inertia: Vec<f64>,
    pub jnt_type: Vec<i32>,
    pub jnt_qposadr: Vec<i32>,
    pub jnt_dofadr: Vec<i32>,
    pub jnt_pos: Vec<f64>,
    pub jnt_axis: Vec<f64>,
    pub jnt_stiffness: Vec<f64>,
    pub qpos0: Vec<f64>,
    pub qpos_spring: Vec<f64>,
    pub dof_body: Vec<i32>,
    pub dof_parent: Vec<i32>,
    pub dof_jnt: Vec<i32>,
    pub dof_armature: Vec<f64>,
    pub dof_damping: Vec<f64>,
    /// Actuator driving each dof, or -1.
    pub dof_act: Vec<i32>,
    pub act_gear: Vec<f64>,
    pub act_gain: Vec<f64>,
    /// biastype affine ? [b0, b1, b2] : zeros.
    pub act_bias: Vec<f64>,
    pub act_ctrllimited: Vec<i32>,
    pub act_ctrlrange: Vec<f64>,
    pub act_forcelimited: Vec<i32>,
    pub act_forcerange: Vec<f64>,
    /// Bodies by tree depth (depth 1 = children of the world), forward order.
    pub levels: Vec<Vec<i32>>,
    /// Children of each body.
    pub children: Vec<Vec<i32>>,
}

impl Tables {
    pub fn from_model(m: &mjModel) -> Result<Self, String> {
        let (nb, nj, nq, nv, nu) = (
            m.nbody as usize,
            m.njnt as usize,
            m.nq as usize,
            m.nv as usize,
            m.nu as usize,
        );
        let mut dof_act = vec![-1i32; nv];
        let (mut act_gear, mut act_gain, mut act_bias) =
            (vec![0.0; nu], vec![0.0; nu], vec![0.0; 3 * nu]);
        let (mut act_cl, mut act_cr, mut act_fl, mut act_fr) = (
            vec![0; nu],
            vec![0.0; 2 * nu],
            vec![0; nu],
            vec![0.0; 2 * nu],
        );
        unsafe {
            for a in 0..nu {
                if *m.actuator_trntype.add(a) != 0 {
                    return Err(format!(
                        "actuator {a}: only joint transmissions are supported"
                    ));
                }
                if *m.actuator_dyntype.add(a) != 0 {
                    return Err(format!(
                        "actuator {a}: activation dynamics not supported yet"
                    ));
                }
                if *m.actuator_gaintype.add(a) != 0 {
                    return Err(format!("actuator {a}: only fixed gain is supported"));
                }
                let bt = *m.actuator_biastype.add(a);
                if bt > 1 {
                    return Err(format!("actuator {a}: bias type {bt} not supported"));
                }
                let j = *m.actuator_trnid.add(2 * a) as usize;
                if *m.jnt_type.add(j) != JNT_HINGE {
                    return Err(format!("actuator {a}: only hinge joints"));
                }
                let d = *m.jnt_dofadr.add(j) as usize;
                if dof_act[d] >= 0 {
                    return Err(format!("dof {d}: more than one actuator"));
                }
                dof_act[d] = a as i32;
                act_gear[a] = *m.actuator_gear.add(6 * a);
                act_gain[a] = *m.actuator_gainprm.add(10 * a);
                if bt == 1 {
                    for k in 0..3 {
                        act_bias[3 * a + k] = *m.actuator_biasprm.add(10 * a + k);
                    }
                }
                act_cl[a] = (*m.actuator_ctrllimited.add(a)) as i32;
                act_fl[a] = (*m.actuator_forcelimited.add(a)) as i32;
                for k in 0..2 {
                    act_cr[2 * a + k] = *m.actuator_ctrlrange.add(2 * a + k);
                    act_fr[2 * a + k] = *m.actuator_forcerange.add(2 * a + k);
                }
            }
            for j in 0..nj {
                if (*m.jnt_actfrclimited.add(j)) as i32 != 0 {
                    return Err(format!(
                        "joint {j}: actuator force limits on joints not supported yet"
                    ));
                }
            }
            for b in 0..nb {
                if *m.body_gravcomp.add(b) != 0.0 {
                    return Err(format!("body {b}: gravity compensation not supported yet"));
                }
            }
        }
        if m.ntendon != 0 || m.neq != 0 {
            return Err("tendons and equality constraints not supported yet".into());
        }
        if m.opt.density != 0.0 || m.opt.viscosity != 0.0 {
            return Err("fluid forces not supported yet".into());
        }
        let integrator = m.opt.integrator;
        if integrator != INT_EULER && integrator != INT_IMPLICITFAST {
            return Err(format!(
                "integrator {integrator}: only Euler and implicitfast"
            ));
        }
        let eulerdamp = m.opt.disableflags & (mjtDisableBit::mjDSBL_EULERDAMP as i32) == 0;
        let gdis = m.opt.disableflags & (mjtDisableBit::mjDSBL_GRAVITY as i32) != 0;
        let gravity = if gdis { [0.0; 3] } else { m.opt.gravity };
        let t = Self {
            nbody: nb,
            njnt: nj,
            nq,
            nv,
            nu,
            timestep: m.opt.timestep,
            integrator,
            eulerdamp,
            gravity,
            body_parent: vi(m.body_parentid, nb),
            body_root: vi(m.body_rootid, nb),
            body_jntadr: vi(m.body_jntadr, nb),
            body_jntnum: vi(m.body_jntnum, nb),
            body_dofadr: vi(m.body_dofadr, nb),
            body_dofnum: vi(m.body_dofnum, nb),
            body_pos: vf(m.body_pos, 3 * nb),
            body_quat: vf(m.body_quat, 4 * nb),
            body_ipos: vf(m.body_ipos, 3 * nb),
            body_iquat: vf(m.body_iquat, 4 * nb),
            body_mass: vf(m.body_mass, nb),
            body_subtreemass: vf(m.body_subtreemass, nb),
            body_inertia: vf(m.body_inertia, 3 * nb),
            jnt_type: vi(m.jnt_type, nj),
            jnt_qposadr: vi(m.jnt_qposadr, nj),
            jnt_dofadr: vi(m.jnt_dofadr, nj),
            jnt_pos: vf(m.jnt_pos, 3 * nj),
            jnt_axis: vf(m.jnt_axis, 3 * nj),
            jnt_stiffness: vf(m.jnt_stiffness, nj),
            qpos0: vf(m.qpos0, nq),
            qpos_spring: vf(m.qpos_spring, nq),
            dof_body: vi(m.dof_bodyid, nv),
            dof_parent: vi(m.dof_parentid, nv),
            dof_jnt: vi(m.dof_jntid, nv),
            dof_armature: vf(m.dof_armature, nv),
            dof_damping: vf(m.dof_damping, nv),
            dof_act,
            act_gear,
            act_gain,
            act_bias,
            act_ctrllimited: act_cl,
            act_ctrlrange: act_cr,
            act_forcelimited: act_fl,
            act_forcerange: act_fr,
            levels: Vec::new(),
            children: Vec::new(),
        };
        t.check_supported()?;
        Ok(t.with_tree())
    }

    fn check_supported(&self) -> Result<(), String> {
        for j in 0..self.njnt {
            match self.jnt_type[j] {
                JNT_HINGE => {}
                JNT_FREE => {
                    let b = (0..self.nbody).find(|&b| self.body_jntadr[b] == j as i32);
                    let ok =
                        b.is_some_and(|b| self.body_parent[b] == 0 && self.body_jntnum[b] == 1);
                    if !ok {
                        return Err(
                            "free joint must be the only joint of a child of the world".into()
                        );
                    }
                    if self.jnt_stiffness[j] != 0.0 {
                        return Err("free joint stiffness not supported".into());
                    }
                }
                t => {
                    return Err(format!(
                        "joint {j}: type {t} not supported yet (free and hinge only)"
                    ))
                }
            }
        }
        Ok(())
    }

    fn with_tree(mut self) -> Self {
        let nb = self.nbody;
        let mut depth = vec![0usize; nb];
        let mut children = vec![Vec::new(); nb];
        for b in 1..nb {
            // MuJoCo orders bodies so a parent always comes before its children.
            depth[b] = depth[self.body_parent[b] as usize] + 1;
            children[self.body_parent[b] as usize].push(b as i32);
        }
        let maxd = depth.iter().copied().max().unwrap_or(0);
        let mut levels = vec![Vec::new(); maxd];
        for b in 1..nb {
            levels[depth[b] - 1].push(b as i32);
        }
        self.levels = levels;
        self.children = children;
        self
    }

    pub fn level_width(&self) -> usize {
        self.levels
            .iter()
            .map(|l| l.len())
            .max()
            .unwrap_or(1)
            .max(1)
    }
}
