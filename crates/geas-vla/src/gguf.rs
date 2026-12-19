//! Loading a GGUF model file: metadata, and every tensor copied into a backend buffer
//! (GPU memory when a GPU is in use, host memory otherwise).
use crate::ggml::{Backends, T};
use geas_ggml_sys as sys;
use std::ffi::{CStr, CString};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;

pub struct Gguf {
    pub path: PathBuf,
    gguf: *mut sys::gguf_context,
    ctx_w: *mut sys::ggml_context,
    buf: sys::ggml_backend_buffer_t,
}

#[derive(Debug)]
pub struct LoadError(pub String);
impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for LoadError {}

impl Gguf {
    /// Reads the metadata, allocates every tensor on the main backend and copies the weights in.
    pub fn load(path: &Path, be: &Backends) -> Result<Self, LoadError> {
        let cpath = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let mut ctx_w: *mut sys::ggml_context = null_mut();
        let params = sys::gguf_init_params { no_alloc: true, ctx: &mut ctx_w };
        let gguf = unsafe { sys::gguf_init_from_file(cpath.as_ptr(), params) };
        if gguf.is_null() {
            return Err(LoadError(format!("cannot read GGUF {}", path.display())));
        }
        let buf = unsafe { sys::ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, sys::ggml_backend_get_default_buffer_type(be.main())) };
        if buf.is_null() {
            unsafe { sys::gguf_free(gguf); sys::ggml_free(ctx_w); }
            return Err(LoadError(format!("cannot allocate the weights on {}", be.name)));
        }
        unsafe { sys::ggml_backend_buffer_set_usage(buf, sys::GGML_BACKEND_BUFFER_USAGE_WEIGHTS) };
        let me = Gguf { path: path.to_path_buf(), gguf, ctx_w, buf };
        me.copy_weights().map_err(|e| LoadError(format!("reading {}: {e}", path.display())))?;
        Ok(me)
    }

    fn copy_weights(&self) -> std::io::Result<()> {
        let mut f = std::fs::File::open(&self.path)?;
        let base = unsafe { sys::gguf_get_data_offset(self.gguf) } as u64;
        let n = unsafe { sys::gguf_get_n_tensors(self.gguf) };
        let mut data = Vec::new();
        for i in 0..n {
            unsafe {
                let name = sys::gguf_get_tensor_name(self.gguf, i);
                let t = sys::ggml_get_tensor(self.ctx_w, name);
                if t.is_null() { continue; }
                let nbytes = sys::ggml_nbytes(t);
                data.resize(nbytes, 0u8);
                f.seek(SeekFrom::Start(base + sys::gguf_get_tensor_offset(self.gguf, i) as u64))?;
                f.read_exact(&mut data)?;
                sys::ggml_backend_tensor_set(t, data.as_ptr().cast(), 0, nbytes);
            }
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Result<T, LoadError> {
        let c = CString::new(name).unwrap();
        let t = unsafe { sys::ggml_get_tensor(self.ctx_w, c.as_ptr()) };
        if t.is_null() { Err(LoadError(format!("tensor missing from GGUF: {name}"))) } else { Ok(t) }
    }

    fn key(&self, k: &str) -> Option<i64> {
        let c = CString::new(k).unwrap();
        let id = unsafe { sys::gguf_find_key(self.gguf, c.as_ptr()) };
        (id >= 0).then_some(id)
    }
    pub fn u32_or(&self, k: &str, default: u32) -> u32 {
        match self.key(k) {
            Some(id) if unsafe { sys::gguf_get_kv_type(self.gguf, id) } == sys::GGUF_TYPE_UINT32 => unsafe { sys::gguf_get_val_u32(self.gguf, id) },
            _ => default,
        }
    }
    pub fn str_or(&self, k: &str, default: &str) -> String {
        match self.key(k) {
            Some(id) if unsafe { sys::gguf_get_kv_type(self.gguf, id) } == sys::GGUF_TYPE_STRING => unsafe {
                CStr::from_ptr(sys::gguf_get_val_str(self.gguf, id)).to_string_lossy().into_owned()
            },
            _ => default.to_string(),
        }
    }
    /// Total bytes of all weights.
    pub fn weight_bytes(&self) -> usize { unsafe { sys::ggml_backend_buffer_get_size(self.buf) } }
}

impl Drop for Gguf {
    fn drop(&mut self) {
        unsafe {
            sys::ggml_backend_buffer_free(self.buf);
            sys::gguf_free(self.gguf);
            sys::ggml_free(self.ctx_w);
        }
    }
}
