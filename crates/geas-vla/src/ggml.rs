//! A thin layer over the raw ggml calls: a graph context, tensor helpers and a staged graph
//! that runs on one backend (gallocr) or on GPU + CPU (scheduler, CPU takes unsupported ops).
use geas_ggml_sys as sys;
use std::ffi::{c_void, CStr};
use std::ptr::null_mut;

pub type T = *mut sys::ggml_tensor;

/// A graph-building context (no data; tensors are allocated by the staged graph or a buffer).
pub struct Ctx(pub *mut sys::ggml_context);

impl Ctx {
    pub fn new(bytes: usize) -> Self {
        let p = sys::ggml_init_params { mem_size: bytes, mem_buffer: null_mut(), no_alloc: true };
        let c = unsafe { sys::ggml_init(p) };
        assert!(!c.is_null(), "ggml_init failed");
        Ctx(c)
    }
    pub fn t1(&self, ty: sys::ggml_type, n0: i64) -> T { unsafe { sys::ggml_new_tensor_1d(self.0, ty, n0) } }
    pub fn t2(&self, ty: sys::ggml_type, n0: i64, n1: i64) -> T { unsafe { sys::ggml_new_tensor_2d(self.0, ty, n0, n1) } }
    pub fn t3(&self, ty: sys::ggml_type, n0: i64, n1: i64, n2: i64) -> T { unsafe { sys::ggml_new_tensor_3d(self.0, ty, n0, n1, n2) } }
    pub fn t4(&self, ty: sys::ggml_type, n0: i64, n1: i64, n2: i64, n3: i64) -> T {
        unsafe { sys::ggml_new_tensor_4d(self.0, ty, n0, n1, n2, n3) }
    }

    pub fn to_f32(&self, x: T) -> T { unsafe { if (*x).type_ != sys::GGML_TYPE_F32 { sys::ggml_cast(self.0, x, sys::GGML_TYPE_F32) } else { x } } }
    pub fn cast(&self, x: T, ty: sys::ggml_type) -> T { unsafe { sys::ggml_cast(self.0, x, ty) } }
    pub fn add(&self, a: T, b: T) -> T { unsafe { sys::ggml_add(self.0, a, b) } }
    pub fn mul(&self, a: T, b: T) -> T { unsafe { sys::ggml_mul(self.0, a, b) } }
    pub fn scale(&self, a: T, s: f32) -> T { unsafe { sys::ggml_scale(self.0, a, s) } }
    pub fn gelu(&self, a: T) -> T { unsafe { sys::ggml_gelu(self.0, a) } }
    pub fn silu(&self, a: T) -> T { unsafe { sys::ggml_silu(self.0, a) } }
    pub fn geglu(&self, gate: T, up: T) -> T { unsafe { sys::ggml_geglu_split(self.0, gate, up) } }
    pub fn norm(&self, a: T, eps: f32) -> T { unsafe { sys::ggml_norm(self.0, a, eps) } }
    pub fn rms_norm(&self, a: T, eps: f32) -> T { unsafe { sys::ggml_rms_norm(self.0, a, eps) } }
    pub fn cont(&self, a: T) -> T { unsafe { sys::ggml_cont(self.0, a) } }
    pub fn transpose(&self, a: T) -> T { unsafe { sys::ggml_transpose(self.0, a) } }
    pub fn permute(&self, a: T, p0: i32, p1: i32, p2: i32, p3: i32) -> T { unsafe { sys::ggml_permute(self.0, a, p0, p1, p2, p3) } }
    pub fn reshape2(&self, a: T, n0: i64, n1: i64) -> T { unsafe { sys::ggml_reshape_2d(self.0, a, n0, n1) } }
    pub fn reshape3(&self, a: T, n0: i64, n1: i64, n2: i64) -> T { unsafe { sys::ggml_reshape_3d(self.0, a, n0, n1, n2) } }
    pub fn reshape4(&self, a: T, n0: i64, n1: i64, n2: i64, n3: i64) -> T { unsafe { sys::ggml_reshape_4d(self.0, a, n0, n1, n2, n3) } }
    pub fn view1(&self, a: T, n0: i64, offset: usize) -> T { unsafe { sys::ggml_view_1d(self.0, a, n0, offset) } }
    pub fn view3(&self, a: T, n0: i64, n1: i64, n2: i64, nb1: usize, nb2: usize, offset: usize) -> T {
        unsafe { sys::ggml_view_3d(self.0, a, n0, n1, n2, nb1, nb2, offset) }
    }
    pub fn cpy(&self, a: T, b: T) -> T { unsafe { sys::ggml_cpy(self.0, a, b) } }
    pub fn get_rows(&self, a: T, idx: T) -> T { unsafe { sys::ggml_get_rows(self.0, a, idx) } }
    pub fn conv2d(&self, kernel: T, x: T, stride: i32) -> T { unsafe { sys::ggml_conv_2d(self.0, kernel, x, stride, stride, 0, 0, 1, 1) } }

    /// y = W x (+ b). `w` is ne=[in, out]; `x` is ne=[in, ...].
    pub fn linear(&self, x: T, w: T, b: Option<T>) -> T {
        let y = unsafe { sys::ggml_mul_mat(self.0, w, x) };
        match b { Some(b) => self.add(y, self.to_f32(b)), None => y }
    }
    pub fn layer_norm(&self, x: T, w: T, b: T, eps: f32) -> T {
        let x = self.norm(x, eps);
        self.add(self.mul(x, self.to_f32(w)), self.to_f32(b))
    }
    /// NEOX RoPE over the full head dim, as Gemma uses.
    pub fn rope_neox(&self, x: T, pos: T, head_dim: i32, base: f32) -> T {
        unsafe {
            sys::ggml_rope_ext(self.0, x, pos, null_mut(), head_dim, sys::GGML_ROPE_TYPE_NEOX as i32, 0, base, 1.0, 0.0, 1.0, 32.0, 1.0)
        }
    }
    /// Flash attention with F32 accumulation. q [hd, n_q, heads, b], k/v F16 [hd, n_kv, kv_heads, b].
    /// Output [hd, heads, n_q, b].
    pub fn flash_attn(&self, q: T, k: T, v: T, mask: Option<T>, scale: f32) -> T {
        unsafe {
            let o = sys::ggml_flash_attn_ext(self.0, q, k, v, mask.unwrap_or(null_mut()), scale, 0.0, 0.0);
            sys::ggml_prec_set_acc(o, sys::GGML_PREC_F32);
            o
        }
    }
    pub fn element_size(x: T) -> usize { unsafe { sys::ggml_element_size(x) } }
    pub fn ne(x: T, i: usize) -> i64 { unsafe { (*x).ne[i] } }
}

impl Drop for Ctx {
    fn drop(&mut self) { if !self.0.is_null() { unsafe { sys::ggml_free(self.0) } } }
}

pub fn set_input(x: T) { unsafe { sys::ggml_set_input(x) } }
pub fn set_output(x: T) { unsafe { sys::ggml_set_output(x) } }
pub fn upload<V: Copy>(x: T, data: &[V], offset_elems: usize) {
    unsafe {
        sys::ggml_backend_tensor_set(x, data.as_ptr() as *const c_void, offset_elems * std::mem::size_of::<V>(), std::mem::size_of_val(data))
    }
}
pub fn download<V: Copy>(x: T, out: &mut [V], offset_elems: usize) {
    unsafe {
        sys::ggml_backend_tensor_get(x, out.as_mut_ptr() as *mut c_void, offset_elems * std::mem::size_of::<V>(), std::mem::size_of_val(out))
    }
}

/// The compute devices: always a CPU backend, and a GPU (Metal, CUDA, Vulkan) when one is usable.
pub struct Backends {
    pub cpu: sys::ggml_backend_t,
    pub gpu: Option<sys::ggml_backend_t>,
    pub name: String,
}

impl Backends {
    /// `force_cpu` skips the GPU. Otherwise the first GPU device ggml finds is used.
    pub fn new(force_cpu: bool) -> Self {
        unsafe {
            let cpu = sys::ggml_backend_cpu_init();
            assert!(!cpu.is_null(), "no CPU backend");
            let mut gpu = None;
            if !force_cpu {
                let g = sys::ggml_backend_init_by_type(sys::GGML_BACKEND_DEVICE_TYPE_GPU, std::ptr::null());
                if !g.is_null() { gpu = Some(g); }
            }
            let main = gpu.unwrap_or(cpu);
            let name = CStr::from_ptr(sys::ggml_backend_name(main)).to_string_lossy().into_owned();
            Backends { cpu, gpu, name }
        }
    }
    pub fn main(&self) -> sys::ggml_backend_t { self.gpu.unwrap_or(self.cpu) }
}

impl Drop for Backends {
    fn drop(&mut self) {
        unsafe {
            if let Some(g) = self.gpu { sys::ggml_backend_free(g); }
            sys::ggml_backend_free(self.cpu);
        }
    }
}

/// One graph with its own context and allocator. With a GPU, a scheduler places each op on the
/// GPU and falls back to the CPU for ops the GPU lacks; on CPU alone the plain allocator is used.
pub struct Staged {
    pub ctx: Ctx,
    pub gf: *mut sys::ggml_cgraph,
    allocr: sys::ggml_gallocr_t,
    sched: sys::ggml_backend_sched_t,
}

impl Staged {
    pub fn new(ctx_bytes: usize, max_nodes: usize) -> Self {
        let ctx = Ctx::new(ctx_bytes);
        let gf = unsafe { sys::ggml_new_graph_custom(ctx.0, max_nodes, false) };
        Staged { ctx, gf, allocr: null_mut(), sched: null_mut() }
    }
    pub fn expand(&self, x: T) { unsafe { sys::ggml_build_forward_expand(self.gf, x) } }
    /// Allocate on one backend (no CPU fallback).
    pub fn alloc_simple(&mut self, backend: sys::ggml_backend_t) {
        unsafe {
            self.allocr = sys::ggml_gallocr_new(sys::ggml_backend_get_default_buffer_type(backend));
            assert!(sys::ggml_gallocr_alloc_graph(self.allocr, self.gf), "graph allocation failed");
        }
    }
    /// Allocate on the GPU with the CPU as fallback, or simply on the CPU when there is no GPU.
    pub fn alloc(&mut self, be: &Backends) {
        match be.gpu {
            None => self.alloc_simple(be.cpu),
            Some(g) => unsafe {
                let mut bs = [g, be.cpu];
                self.sched = sys::ggml_backend_sched_new(bs.as_mut_ptr(), null_mut(), 2, sys::GGML_DEFAULT_GRAPH_SIZE as usize, false, true);
                assert!(sys::ggml_backend_sched_alloc_graph(self.sched, self.gf), "scheduler allocation failed");
            },
        }
    }
    /// Whether `backend` can do every step; otherwise the first that it cannot.
    pub fn check(&self, backend: sys::ggml_backend_t) -> Result<(), String> {
        unsafe {
            for k in 0..sys::ggml_graph_n_nodes(self.gf) {
                let t = sys::ggml_graph_node(self.gf, k);
                if !sys::ggml_backend_supports_op(backend, t) {
                    return Err(format!("step {k}, {:?}", CStr::from_ptr(sys::ggml_op_desc(t))));
                }
            }
        }
        Ok(())
    }
    pub fn compute(&self, backend: sys::ggml_backend_t) {
        let st = unsafe {
            if !self.sched.is_null() { sys::ggml_backend_sched_graph_compute(self.sched, self.gf) } else { sys::ggml_backend_graph_compute(backend, self.gf) }
        };
        assert_eq!(st, sys::GGML_STATUS_SUCCESS, "graph compute failed");
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        unsafe {
            if !self.sched.is_null() { sys::ggml_backend_sched_free(self.sched); }
            if !self.allocr.is_null() { sys::ggml_gallocr_free(self.allocr); }
        }
    }
}
