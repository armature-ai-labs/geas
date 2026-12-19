//! Builds one matmul graph and runs it on the CPU and, when present, a GPU backend.
use geas_ggml_sys::*;
use std::ptr::null_mut;

const K: i64 = 96; // shared dim
const M: i64 = 64; // rows of a
const N: i64 = 48; // rows of b

fn inputs() -> (Vec<f32>, Vec<f32>) {
    let a = (0..K * M).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let b = (0..K * N).map(|i| ((i * 53 % 89) as f32 - 44.0) / 44.0).collect();
    (a, b)
}

/// ggml_mul_mat(a, b) with a [K, M] and b [K, N] gives c [M, N]: c[n][m] = sum_k a[m][k] * b[n][k].
fn reference(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; (M * N) as usize];
    for n in 0..N as usize { for m in 0..M as usize {
        c[n * M as usize + m] = (0..K as usize).map(|k| a[m * K as usize + k] * b[n * K as usize + k]).sum();
    }}
    c
}

/// None when the backend cannot run the op (e.g. the paravirtual GPU on CI Macs).
unsafe fn run(backend: ggml_backend_t) -> Option<Vec<f32>> {
    let params = ggml_init_params { mem_size: ggml_tensor_overhead() * 8 + ggml_graph_overhead(), mem_buffer: null_mut(), no_alloc: true };
    let ctx = ggml_init(params);
    let ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    let tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    let tc = ggml_mul_mat(ctx, ta, tb);
    let gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tc);
    if !ggml_backend_supports_op(backend, tc) {
        ggml_free(ctx);
        return None;
    }
    let buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert!(!buf.is_null());
    let (a, b) = inputs();
    ggml_backend_tensor_set(ta, a.as_ptr().cast(), 0, ggml_nbytes(ta));
    ggml_backend_tensor_set(tb, b.as_ptr().cast(), 0, ggml_nbytes(tb));
    assert_eq!(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    let mut out = vec![0.0f32; (M * N) as usize];
    ggml_backend_tensor_get(tc, out.as_mut_ptr().cast(), 0, ggml_nbytes(tc));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    Some(out)
}

fn max_err(x: &[f32], y: &[f32]) -> f32 { x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) }

#[test]
fn matmul_matches_on_cpu_and_gpu() {
    let (a, b) = inputs();
    let want = reference(&a, &b);
    unsafe {
        let cpu = ggml_backend_cpu_init();
        let got = run(cpu).expect("CPU must run mul_mat");
        eprintln!("cpu ({}): max abs error {:.2e}", std::ffi::CStr::from_ptr(ggml_backend_name(cpu)).to_string_lossy(), max_err(&got, &want));
        assert!(max_err(&got, &want) < 1e-3);
        ggml_backend_free(cpu);

        let gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, std::ptr::null());
        if gpu.is_null() {
            eprintln!("no GPU backend in this build");
        } else {
            let name = std::ffi::CStr::from_ptr(ggml_backend_name(gpu)).to_string_lossy().into_owned();
            match run(gpu) {
                Some(got) => {
                    let e = max_err(&got, &want);
                    eprintln!("gpu ({name}): max abs error {e:.2e}");
                    assert!(e < 5e-2, "GPU result differs: {e}");
                }
                None => eprintln!("gpu ({name}) cannot run mul_mat here; skipped"),
            }
            ggml_backend_free(gpu);
        }
    }
}
