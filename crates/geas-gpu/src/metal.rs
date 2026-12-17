//! Minimal Metal host for the generated kernel (objc2-metal). Shared-storage buffers: on Apple
//! silicon the CPU reads and writes them in place, so nothing is copied between CPU and GPU.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Extra kernels from the same source (`with_kernels`), for multi-kernel steps.
    extra: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    /// Worlds per threadgroup (32 / lanes per world); `run` and `run_seq` take world counts.
    wpg: usize,
    /// Threads per threadgroup.
    tpg: usize,
    /// (worlds, threads) per threadgroup of each extra kernel (they can come from other sources).
    extra_dims: Vec<(usize, usize)>,
}

/// One dispatch of a multi-kernel step: kernel index (0 = main), buffers, uint arguments, groups.
pub struct Dispatch<'a> {
    pub kernel: usize,
    pub buffers: Vec<&'a Buffer>,
    pub uints: Vec<u32>,
    pub groups: usize,
}

impl Gpu {
    pub fn new(source: &str, kernel: &str) -> Result<Self, String> {
        let source = &crate::msl::teamify(source);
        if let Ok(p) = std::env::var("GEAS_DUMP_MSL") {
            let _ = std::fs::write(p, source);
        }
        let (wpg, tpg) = crate::msl::wpg_of(source);
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?;
        let f = lib
            .newFunctionWithName(&NSString::from_str(kernel))
            .ok_or("kernel not found")?;
        let pso = device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| format!("pipeline failed: {}", e.localizedDescription()))?;
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        Ok(Self {
            device,
            queue,
            pso,
            extra: Vec::new(),
            wpg,
            tpg,
            extra_dims: Vec::new(),
        })
    }

    /// Compile `kernels` from one source; kernel 0 is the main one (`run`, `info`).
    pub fn with_kernels(source: &str, kernels: &[&str]) -> Result<Self, String> {
        let source = &crate::msl::teamify(source);
        let mut g = Self::new(source, kernels[0])?;
        let lib = g
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?;
        for k in &kernels[1..] {
            let f = lib
                .newFunctionWithName(&NSString::from_str(k))
                .ok_or("kernel not found")?;
            let p = g
                .device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| format!("pipeline failed: {}", e.localizedDescription()))?;
            g.extra.push(p);
            g.extra_dims.push((g.wpg, g.tpg));
        }
        Ok(g)
    }

    /// Compile each (source, kernel) on its own, e.g. kernels generated with different team
    /// sizes; kernel 0 is the main one.
    pub fn with_kernel_sources(parts: &[(&str, &str)]) -> Result<Self, String> {
        let mut g = Self::new(parts[0].0, parts[0].1)?;
        for (src, k) in &parts[1..] {
            let src = crate::msl::teamify(src);
            let lib = g
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&src), None)
                .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?;
            let f = lib
                .newFunctionWithName(&NSString::from_str(k))
                .ok_or("kernel not found")?;
            let p = g
                .device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| format!("pipeline failed: {}", e.localizedDescription()))?;
            g.extra.push(p);
            g.extra_dims.push(crate::msl::wpg_of(&src));
        }
        Ok(g)
    }

    /// Info for kernel k (0 = main).
    pub fn info_of(&self, k: usize) -> (usize, usize, usize) {
        let p = if k == 0 {
            &self.pso
        } else {
            &self.extra[k - 1]
        };
        (
            p.maxTotalThreadsPerThreadgroup() as usize,
            p.threadExecutionWidth() as usize,
            p.staticThreadgroupMemoryLength() as usize,
        )
    }

    /// Run several dispatches in order in one command buffer (a serial compute encoder: each
    /// dispatch sees the previous one's writes). Returns GPU execution time in seconds.
    pub fn run_seq(&self, steps: &[Dispatch], lanes: usize) -> f64 {
        // GEAS_CAPTURE=path.gputrace: record the first call into a GPU trace document for Xcode
        // (needs METAL_CAPTURE_ENABLED=1 when not launched from Xcode).
        // GEAS_CAPTURE_AT=n picks the n-th call (0-based); GEAS_CAPTURE_LIST=1 prints each call's size.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if std::env::var("GEAS_CAPTURE_LIST").is_ok() {
            eprintln!(
                "run_seq call {call}: {} dispatches, {} worlds",
                steps.len(),
                steps.first().map(|d| d.groups).unwrap_or(0)
            );
        }
        let at: usize = std::env::var("GEAS_CAPTURE_AT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let capture = match std::env::var("GEAS_CAPTURE") {
            Ok(path) if call == at => {
                let mgr = unsafe { MTLCaptureManager::sharedCaptureManager() };
                let desc = MTLCaptureDescriptor::new();
                let obj: &objc2::runtime::AnyObject = self.queue.as_ref();
                unsafe { desc.setCaptureObject(Some(obj)) };
                desc.setDestination(MTLCaptureDestination::GPUTraceDocument);
                let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(&path));
                desc.setOutputURL(Some(&url));
                match mgr.startCaptureWithDescriptor_error(&desc) {
                    Ok(()) => {
                        eprintln!("capturing GPU trace to {path}");
                        Some(mgr)
                    }
                    Err(e) => {
                        eprintln!("capture failed: {}", e.localizedDescription());
                        None
                    }
                }
            }
            _ => None,
        };
        let r = self.run_seq_inner(steps, lanes);
        if let Some(m) = capture {
            m.stopCapture();
        }
        r
    }
    fn run_seq_inner(&self, steps: &[Dispatch], lanes: usize) -> f64 {
        let cmd = self.queue.commandBuffer().expect("command buffer");
        let enc = cmd.computeCommandEncoder().expect("encoder");
        for st in steps {
            let p = if st.kernel == 0 {
                &self.pso
            } else {
                &self.extra[st.kernel - 1]
            };
            enc.setComputePipelineState(p);
            unsafe {
                for (i, b) in st.buffers.iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i as _);
                }
                for (k, v) in st.uints.iter().enumerate() {
                    let ptr = NonNull::new(v as *const u32 as *mut c_void).unwrap();
                    enc.setBytes_length_atIndex(ptr, 4, (st.buffers.len() + k) as _);
                }
            }
            let (wpg, tpg) = if st.kernel == 0 {
                (self.wpg, self.tpg)
            } else {
                self.extra_dims[st.kernel - 1]
            };
            let grid = MTLSize {
                width: st.groups.div_ceil(wpg) as _,
                height: 1,
                depth: 1,
            };
            let tg = MTLSize {
                width: {
                    let _ = lanes;
                    tpg
                } as _,
                height: 1,
                depth: 1,
            };
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
        }
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if let Some(e) = cmd.error() {
            panic!("GPU error: {}", e.localizedDescription());
        }
        cmd.GPUEndTime() - cmd.GPUStartTime()
    }

    /// (max threads per threadgroup, SIMD width, static threadgroup memory bytes) of the kernel.
    pub fn info(&self) -> (usize, usize, usize) {
        (
            self.pso.maxTotalThreadsPerThreadgroup() as usize,
            self.pso.threadExecutionWidth() as usize,
            self.pso.staticThreadgroupMemoryLength() as usize,
        )
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn buffer(&self, floats: usize) -> Buffer {
        self.device
            .newBufferWithLength_options(
                (floats.max(1) * 4) as _,
                MTLResourceOptions::StorageModeShared,
            )
            .expect("buffer allocation failed")
    }

    /// Run `groups` threadgroups of `lanes` threads. Returns GPU execution time in seconds.
    pub fn run(&self, buffers: &[&Buffer], uints: &[u32], groups: usize, lanes: usize) -> f64 {
        let cmd = self.queue.commandBuffer().expect("command buffer");
        let enc = cmd.computeCommandEncoder().expect("encoder");
        enc.setComputePipelineState(&self.pso);
        unsafe {
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i as _);
            }
            for (k, v) in uints.iter().enumerate() {
                let p = NonNull::new(v as *const u32 as *mut c_void).unwrap();
                enc.setBytes_length_atIndex(p, 4, (buffers.len() + k) as _);
            }
        }
        let grid = MTLSize {
            width: groups.div_ceil(self.wpg) as _,
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: {
                let _ = lanes;
                self.tpg
            } as _,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if let Some(e) = cmd.error() {
            panic!("GPU error: {}", e.localizedDescription());
        }
        cmd.GPUEndTime() - cmd.GPUStartTime()
    }
}

pub fn slice(b: &Buffer, n: usize) -> &[f32] {
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const f32, n) }
}
pub fn slice_mut(b: &Buffer, n: usize) -> &mut [f32] {
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr() as *mut f32, n) }
}
