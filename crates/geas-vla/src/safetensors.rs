//! Weights straight from a model's original `.safetensors` file. Matrices become half precision, the rest full.
use crate::ggml::{Backends, T};
use crate::gguf::LoadError;
use geas_ggml_sys as sys;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr::null_mut;

pub struct Safetensors {
    ctx: *mut sys::ggml_context,
    buf: sys::ggml_backend_buffer_t,
    tensors: HashMap<String, T>,
}

impl Safetensors {
    /// Every tensor whose name `want` says yes to. The dimensions come out in ggml's order, which is the other way
    /// round; of more than four, the outer ones but the last are joined.
    pub fn load(path: &Path, be: &Backends, want: impl Fn(&str) -> bool) -> Result<Self, LoadError> {
        let bad = |e: &str| LoadError(format!("{}: {e}", path.display()));
        let mut f = std::fs::File::open(path).map_err(|e| bad(&e.to_string()))?;
        let mut n = [0; 8];
        f.read_exact(&mut n).map_err(|e| bad(&e.to_string()))?;
        let n = u64::from_le_bytes(n);
        if n > 100 << 20 {
            return Err(bad("not a safetensors file"));
        }
        let mut head = vec![0; n as usize];
        f.read_exact(&mut head).map_err(|e| bad(&e.to_string()))?;
        let head: serde_json::Value = serde_json::from_slice(&head).map_err(|e| bad(&e.to_string()))?;
        let all: Vec<_> = head.as_object().into_iter().flatten().filter(|(k, _)| *k != "__metadata__" && want(k)).collect();
        let size = unsafe { sys::ggml_tensor_overhead() } * (all.len() + 1);
        let ctx = unsafe { sys::ggml_init(sys::ggml_init_params { mem_size: size, mem_buffer: null_mut(), no_alloc: true }) };
        let mut me = Safetensors { ctx, buf: null_mut(), tensors: HashMap::new() };
        let mut from = Vec::new();
        for (name, t) in all {
            let list = |v: &serde_json::Value| -> Option<Vec<u64>> { v.as_array()?.iter().map(|x| x.as_u64()).collect() };
            let (Some(shape), Some(at), Some(kind)) = (list(&t["shape"]), list(&t["data_offsets"]), t["dtype"].as_str()) else { return Err(bad("damaged")) };
            let width = match kind { "F32" => 4, "F16" | "BF16" => 2, k => return Err(bad(&format!("{name} is {k}, which this cannot read"))) };
            let count: u64 = shape.iter().product();
            if at.len() != 2 || at[1].checked_sub(at[0]) != Some(count * width) {
                return Err(bad("damaged"));
            }
            let mut ne: Vec<i64> = shape.iter().rev().map(|x| *x as i64).collect();
            while ne.len() > 4 {
                let x = ne.remove(3);
                ne[2] *= x;
            }
            let ty = if shape.len() > 1 { sys::GGML_TYPE_F16 } else { sys::GGML_TYPE_F32 };
            let t = unsafe { sys::ggml_new_tensor(ctx, ty, ne.len() as i32, ne.as_ptr()) };
            me.tensors.insert(name.clone(), t);
            from.push((t, kind.to_string(), at[0], count as usize, width as usize));
        }
        me.buf = unsafe { sys::ggml_backend_alloc_ctx_tensors_from_buft(ctx, sys::ggml_backend_get_default_buffer_type(be.main())) };
        if me.buf.is_null() {
            return Err(bad("there is not enough memory for it, or it holds nothing that was looked for"));
        }
        unsafe { sys::ggml_backend_buffer_set_usage(me.buf, sys::GGML_BACKEND_BUFFER_USAGE_WEIGHTS) };
        for (t, kind, at, count, width) in from {
            let mut raw = vec![0u8; count * width];
            f.seek(SeekFrom::Start(8 + n + at)).and_then(|_| f.read_exact(&mut raw)).map_err(|e| bad(&e.to_string()))?;
            let full: Vec<f32> = match kind.as_str() {
                "F32" => raw.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                // The upper half of a full number.
                "BF16" => raw.as_chunks().0.iter().map(|b: &[u8; 2]| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect(),
                _ => raw.as_chunks().0.iter().map(|b: &[u8; 2]| unsafe { sys::ggml_fp16_to_fp32(u16::from_le_bytes(*b)) }).collect(),
            };
            unsafe {
                if (*t).type_ == sys::GGML_TYPE_F16 {
                    let mut half = vec![0u16; count];
                    sys::ggml_fp32_to_fp16_row(full.as_ptr(), half.as_mut_ptr(), count as i64);
                    sys::ggml_backend_tensor_set(t, half.as_ptr().cast(), 0, count * 2);
                } else {
                    sys::ggml_backend_tensor_set(t, full.as_ptr().cast(), 0, count * 4);
                }
            }
        }
        Ok(me)
    }

    pub fn tensor(&self, name: &str) -> Result<T, LoadError> {
        self.tensors.get(name).copied().ok_or_else(|| LoadError(format!("tensor missing from the model: {name}")))
    }
}

impl Drop for Safetensors {
    fn drop(&mut self) {
        unsafe {
            sys::ggml_backend_buffer_free(self.buf);
            sys::ggml_free(self.ctx);
        }
    }
}
