//! `geas_vla._native`: the Rust models of geas-vla for Python (geas serve). Arrays cross as raw
//! little-endian bytes, so no numpy dependency on this side.
use geas_vla::pi05::{Input, Pi05 as Model};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::sync::Mutex;

struct Shared(Mutex<Model>);

fn cast<T: Copy + Default>(b: &[u8]) -> Vec<T> {
    let n = b.len() / std::mem::size_of::<T>();
    let mut v = vec![T::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
    v
}

/// pi0.5 on ggml. `Pi05(path_to_gguf, force_cpu=False)`.
#[pyclass(frozen)]
struct Pi05 {
    m: Shared,
    #[pyo3(get)] backend: String,
    #[pyo3(get)] horizon: usize,
    #[pyo3(get)] action_dim: usize,
    #[pyo3(get)] max_tokens: usize,
    #[pyo3(get)] num_cameras: usize,
    #[pyo3(get)] image_size: usize,
    #[pyo3(get)] weight_bytes: usize,
}

#[pymethods]
impl Pi05 {
    #[new]
    #[pyo3(signature = (path, force_cpu = false))]
    fn new(py: Python<'_>, path: std::path::PathBuf, force_cpu: bool) -> PyResult<Self> {
        let m = py.allow_threads(|| Model::load(&path, force_cpu)).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let hp = m.hp.clone();
        Ok(Pi05 {
            backend: m.be.name.clone(), weight_bytes: m.weight_bytes(),
            horizon: hp.horizon, action_dim: hp.action_dim, max_tokens: hp.max_tokens,
            num_cameras: hp.num_cameras, image_size: hp.image_size, m: Shared(Mutex::new(m)),
        })
    }

    /// images: list of CHW float32 bytes in [-1, 1]; tokens: int32 bytes (max_tokens);
    /// mask: uint8 bytes (max_tokens, one leading run of 1s); noise: float32 bytes (horizon x action_dim).
    /// Returns (actions float32 bytes [horizon x action_dim], timing dict in ms).
    fn infer<'py>(&self, py: Python<'py>, images: Vec<Vec<u8>>, tokens: Vec<u8>, mask: Vec<u8>, noise: Vec<u8>)
        -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
        let imgs: Vec<Vec<f32>> = images.iter().map(|b| cast::<f32>(b)).collect();
        let toks: Vec<i32> = cast(&tokens);
        let msk: Vec<bool> = mask.iter().map(|&x| x != 0).collect();
        let nz: Vec<f32> = cast(&noise);
        let (actions, t) = py.allow_threads(|| {
            let m = self.m.0.lock().unwrap();
            let views: Vec<&[f32]> = imgs.iter().map(|v| v.as_slice()).collect();
            m.infer(&Input { images: &views, tokens: &toks, mask: &msk, noise: &nz }, None)
        }).map_err(PyValueError::new_err)?;
        let bytes = unsafe { std::slice::from_raw_parts(actions.as_ptr() as *const u8, actions.len() * 4) };
        let d = PyDict::new(py);
        d.set_item("vision_ms", t.vision_ms)?;
        d.set_item("prefill_ms", t.prefill_ms)?;
        d.set_item("ode_ms", t.ode_ms)?;
        d.set_item("total_ms", t.total_ms)?;
        Ok((PyBytes::new(py, bytes), d))
    }
}

#[pymodule]
fn geas_vla_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Pi05>()?;
    Ok(())
}
