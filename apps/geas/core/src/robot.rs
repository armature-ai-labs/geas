//! Robot model from a URDF: forward kinematics, visual meshes and per-link point samples.
//!
//! Replaces lerobot_3d's `RobotState` / `urchin` + Open3D path. Meshes are loaded once in each link's frame (the
//! visual origin applied); each frame only the link poses change, so the robot point cloud is a rigid transform of
//! cached samples, and the 3D view moves meshes by their link pose instead of re-uploading them.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use nalgebra::{Matrix4, Rotation3, Translation3, Unit, Vector3};
use rayon::prelude::*;

#[derive(Debug, thiserror::Error)]
pub enum RobotError {
    #[error("URDF {0}: {1}")]
    Urdf(PathBuf, String),
    #[error("mesh {0}: {1}")]
    Mesh(PathBuf, String),
    #[error("URDF has no single root link")]
    NoRoot,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Fixed,
    Revolute,
    Prismatic,
}

#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    kind: Kind,
    parent: usize,
    child: usize,
    origin: Matrix4<f64>,
    axis: Unit<Vector3<f64>>,
    pub lower: f64,
    pub upper: f64,
    mimic: Option<(String, f64, f64)>,
}

impl Joint {
    pub fn movable(&self) -> bool {
        self.kind != Kind::Fixed && self.mimic.is_none()
    }
}

/// A visual mesh in its link's frame.
#[derive(Clone, Debug)]
pub struct VisualMesh {
    pub link: usize,
    pub name: String,
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Clone, Debug)]
pub struct RobotModel {
    pub links: Vec<String>,
    pub joints: Vec<Joint>,
    pub visuals: Vec<VisualMesh>,
    root: usize,
    /// joints ordered parent before child
    order: Vec<usize>,
    link_index: HashMap<String, usize>,
}

/// URDF fixed-axis roll, pitch, yaw plus a translation, as a 4x4.
pub fn pose(xyz: [f64; 3], rpy: [f64; 3]) -> Matrix4<f64> {
    let r = Rotation3::from_euler_angles(rpy[0], rpy[1], rpy[2]); // Rz(yaw) Ry(pitch) Rx(roll)
    Translation3::new(xyz[0], xyz[1], xyz[2]).to_homogeneous() * r.to_homogeneous()
}

impl RobotModel {
    /// Load a URDF and its meshes. Mesh paths are relative to the URDF's folder (`package://` is stripped).
    pub fn load(urdf: &Path) -> Result<Self, RobotError> {
        let robot = urdf_rs::read_file(urdf).map_err(|e| RobotError::Urdf(urdf.into(), e.to_string()))?;
        let base = urdf.parent().unwrap_or(Path::new("."));
        let links: Vec<String> = robot.links.iter().map(|l| l.name.clone()).collect();
        let link_index: HashMap<String, usize> = links.iter().enumerate().map(|(i, n)| (n.clone(), i)).collect();
        let idx = |n: &str| link_index.get(n).copied().ok_or_else(|| RobotError::Urdf(urdf.into(), format!("unknown link {n}")));

        let mut joints = Vec::with_capacity(robot.joints.len());
        for j in &robot.joints {
            use urdf_rs::JointType as T;
            let kind = match j.joint_type {
                T::Revolute | T::Continuous => Kind::Revolute,
                T::Prismatic => Kind::Prismatic,
                T::Fixed => Kind::Fixed,
                ref other => return Err(RobotError::Urdf(urdf.into(), format!("joint {} has unsupported type {other:?}", j.name))),
            };
            let axis = Vector3::from(*j.axis.xyz);
            joints.push(Joint {
                name: j.name.clone(),
                kind,
                parent: idx(&j.parent.link)?,
                child: idx(&j.child.link)?,
                origin: pose(*j.origin.xyz, *j.origin.rpy),
                axis: Unit::new_normalize(if axis.norm() > 0.0 { axis } else { Vector3::x() }),
                lower: j.limit.lower,
                upper: j.limit.upper,
                mimic: j.mimic.as_ref().map(|m| (m.joint.clone(), m.multiplier.unwrap_or(1.0), m.offset.unwrap_or(0.0))),
            });
        }

        let children: Vec<usize> = joints.iter().map(|j| j.child).collect();
        let roots: Vec<usize> = (0..links.len()).filter(|i| !children.contains(i)).collect();
        let [root] = roots[..] else { return Err(RobotError::NoRoot) };
        // Parent-before-child order, breadth first from the root.
        let mut order = Vec::with_capacity(joints.len());
        let mut frontier = vec![root];
        while let Some(link) = frontier.pop() {
            for (ji, j) in joints.iter().enumerate().filter(|(_, j)| j.parent == link) {
                order.push(ji);
                frontier.push(j.child);
            }
        }

        let mut visuals = Vec::new();
        for (li, l) in robot.links.iter().enumerate() {
            for v in &l.visual {
                let urdf_rs::Geometry::Mesh { filename, scale } = &v.geometry else { continue };
                let rel = filename.trim_start_matches("package://");
                let path = base.join(rel);
                let mut reader = BufReader::new(File::open(&path).map_err(|e| RobotError::Mesh(path.clone(), e.to_string()))?);
                let mesh = stl_io::read_stl(&mut reader).map_err(|e| RobotError::Mesh(path.clone(), e.to_string()))?;
                let s = scale.as_ref().map(|s| **s).unwrap_or([1.0; 3]);
                let t = pose(*v.origin.xyz, *v.origin.rpy);
                let vertices = mesh
                    .vertices
                    .iter()
                    .map(|p| {
                        let q = t.transform_point(&nalgebra::Point3::new(p.0[0] as f64 * s[0], p.0[1] as f64 * s[1], p.0[2] as f64 * s[2]));
                        [q.x as f32, q.y as f32, q.z as f32]
                    })
                    .collect();
                let triangles = mesh.faces.iter().map(|f| [f.vertices[0] as u32, f.vertices[1] as u32, f.vertices[2] as u32]).collect();
                visuals.push(VisualMesh { link: li, name: rel.to_string(), vertices, triangles });
            }
        }
        Ok(Self { links, joints, visuals, root, order, link_index })
    }

    pub fn link_index(&self, name: &str) -> Option<usize> {
        self.link_index.get(name).copied()
    }

    /// Names of the joints a caller sets (not fixed, not mimic), base to tip (each parent before its children).
    pub fn movable_joints(&self) -> Vec<&str> {
        self.order.iter().map(|&i| &self.joints[i]).filter(|j| j.movable()).map(|j| j.name.as_str()).collect()
    }

    /// Pose of every link in the root frame. Joints missing from `q` are at 0; mimic joints follow their joint.
    pub fn fk(&self, q: &HashMap<String, f64>) -> Vec<Matrix4<f64>> {
        let mut poses = vec![Matrix4::identity(); self.links.len()];
        poses[self.root] = Matrix4::identity();
        for &ji in &self.order {
            let j = &self.joints[ji];
            let value = match &j.mimic {
                Some((master, mul, off)) => q.get(master).copied().unwrap_or(0.0) * mul + off,
                None => q.get(&j.name).copied().unwrap_or(0.0),
            };
            let motion = match j.kind {
                Kind::Fixed => Matrix4::identity(),
                Kind::Revolute => Rotation3::from_axis_angle(&j.axis, value).to_homogeneous(),
                Kind::Prismatic => Translation3::from(j.axis.into_inner() * value).to_homogeneous(),
            };
            poses[j.child] = poses[j.parent] * j.origin * motion;
        }
        poses
    }

    /// Area-weighted uniform samples on each visual mesh, `per_visual` points each, in the link's frame.
    /// Deterministic for a given seed (lerobot_3d used Open3D's random sampling, 100 points per visual).
    pub fn sample_points(&self, per_visual: usize, seed: u64) -> LinkSamples {
        let parts: Vec<(usize, Vec<[f32; 3]>)> = self
            .visuals
            .par_iter()
            .enumerate()
            .map(|(vi, v)| (v.link, sample_mesh(v, per_visual, seed ^ (vi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))))
            .collect();
        let mut per_link: Vec<(usize, Vec<[f32; 3]>)> = Vec::new();
        for (link, pts) in parts {
            match per_link.iter_mut().find(|(l, _)| *l == link) {
                Some((_, v)) => v.extend(pts),
                None => per_link.push((link, pts)),
            }
        }
        LinkSamples { per_link }
    }
}

/// Points sampled on each link's meshes, in that link's frame.
#[derive(Clone, Debug)]
pub struct LinkSamples {
    pub per_link: Vec<(usize, Vec<[f32; 3]>)>,
}

impl LinkSamples {
    /// The samples posed by `poses` (from [`RobotModel::fk`]), optionally moved by a base pose: per link and all.
    pub fn posed(&self, poses: &[Matrix4<f64>], base: Option<&Matrix4<f64>>) -> (Vec<[f32; 3]>, Vec<(usize, Vec<[f32; 3]>)>) {
        let per: Vec<(usize, Vec<[f32; 3]>)> = self
            .per_link
            .par_iter()
            .map(|(link, pts)| {
                let t = match base {
                    Some(b) => b * poses[*link],
                    None => poses[*link],
                };
                let t = t.cast::<f32>();
                (*link, pts.iter().map(|p| {
                    let q = t.transform_point(&nalgebra::Point3::new(p[0], p[1], p[2]));
                    [q.x, q.y, q.z]
                }).collect())
            })
            .collect();
        let all = per.iter().flat_map(|(_, p)| p.iter().copied()).collect();
        (all, per)
    }
}

/// SplitMix64: small, fast and deterministic, enough for sampling.
struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn sample_mesh(m: &VisualMesh, n: usize, seed: u64) -> Vec<[f32; 3]> {
    let v = |i: u32| Vector3::new(m.vertices[i as usize][0] as f64, m.vertices[i as usize][1] as f64, m.vertices[i as usize][2] as f64);
    let mut cumulative = Vec::with_capacity(m.triangles.len());
    let mut total = 0.0;
    for t in &m.triangles {
        total += (v(t[1]) - v(t[0])).cross(&(v(t[2]) - v(t[0]))).norm() * 0.5;
        cumulative.push(total);
    }
    if total <= 0.0 || n == 0 {
        return Vec::new();
    }
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let pick = rng.next_f64() * total;
            let ti = cumulative.partition_point(|&c| c < pick).min(m.triangles.len() - 1);
            let t = m.triangles[ti];
            let (mut a, mut b) = (rng.next_f64(), rng.next_f64());
            if a + b > 1.0 {
                a = 1.0 - a;
                b = 1.0 - b;
            }
            let p = v(t[0]) + (v(t[1]) - v(t[0])) * a + (v(t[2]) - v(t[0])) * b;
            [p.x as f32, p.y as f32, p.z as f32]
        })
        .collect()
}
