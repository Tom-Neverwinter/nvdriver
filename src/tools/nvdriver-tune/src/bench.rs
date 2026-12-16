//! Zero-link-dependency GPU microbenchmark engine (`dlopen("libcuda.so.1")` + embedded PTX).
//!
//! Launches short, interruptible HBM streaming-verify and SM local-register-file (LRF) FMA
//! stress slices with bounded event-polling synchronization while checking for:
//! - Any user process opening the GPU (immediate yield, even while a slice is in flight).
//! - Live clock telemetry verification so an unapplied/gated rung is never certified.
//! - Data verification mismatches (silent bit flips).
//! - NVML DRAM/SM ECC counter increments (via optional `dlopen("libnvidia-ml.so.1")`).
//! - Kernel `/dev/kmsg` Xid 13/48/63/64/94/95 or HBM adaptive backoff events.
//! - Thermal safety guard (`temp >= 80 C` or missing telemetry).

use std::collections::BTreeSet;
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CString};
use std::ptr;
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::sys;

static UNCONFIRMED_TEARDOWN_GPUS: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();

fn teardown_set() -> &'static Mutex<BTreeSet<String>> {
    UNCONFIRMED_TEARDOWN_GPUS.get_or_init(|| Mutex::new(BTreeSet::new()))
}

/// True if a prior probe on `bdf` exited with work in flight and `cuCtxDestroy` has not yet
/// confirmed clean teardown; callers treat the GPU as ineligible for new probes until cleared.
pub fn is_gpu_teardown_pending(bdf: &str) -> bool {
    teardown_set()
        .lock()
        .map(|s| s.contains(bdf))
        .unwrap_or(true)
}

fn mark_teardown_pending(bdf: &str) {
    if let Ok(mut s) = teardown_set().lock() {
        s.insert(bdf.to_string());
    }
}

fn clear_teardown_pending(bdf: &str) {
    if let Ok(mut s) = teardown_set().lock() {
        s.remove(bdf);
    }
}

/// Default SM stress iteration count per slice (~100 ms on GV100).
pub const SM_PROBE_ITERS: u32 = 4096;
/// Contractive FMA coefficient (`|alpha| < 0.5`) guaranteeing every accumulator stays strictly
/// bounded inside `(-2.0, +2.0)` at all iteration counts while every forward and reverse FMA
/// directly feeds the final checksum.
pub const SM_PROBE_ALPHA: f32 = -0.499_511_72;

const CUDA_SUCCESS: c_int = 0;
const CUDA_ERROR_NOT_READY: c_int = 600;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const SLICE_TIMEOUT: Duration = Duration::from_secs(5);
const SLICE_POLL_INTERVAL: Duration = Duration::from_millis(5);
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(2);

/// Outcome of probing a single `(domain, ndiv)` rung on a GPU.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeOutcome {
    /// Rung completed cleanly with verified clock readback, 0 mismatches, 0 ECC deltas, 0 Xids.
    Passed { metric: f32 },
    /// Rung failed stability/integrity (ECC delta, Xid, checksum mismatch, or runtime CUDA error).
    Failed { reason: String },
    /// Benchmark setup failed before launching slices (`cuInit`, PTX load, allocation).
    /// Callers restore the previous setting without blacklisting the rung.
    SetupError { reason: String },
    /// The requested clock rung was not confirmed by live hwmon telemetry (gated/deferred/capped).
    /// Callers restore without certifying or blacklisting the rung.
    ClockNotApplied {
        requested_mhz: f32,
        observed_mhz: Option<u32>,
    },
    /// A launched CUDA slice exceeded the bounded synchronization deadline.
    TimedOut { reason: String },
    /// Another process opened the GPU or thermal/telemetry guard triggered; abort without blacklisting.
    YieldedBusy,
    /// `libcuda.so.1` is unavailable on this host; skip synthetic probes gracefully.
    Unavailable,
}

/// Embedded PTX 6.0 HBM streaming write + read-verify kernel (targets `sm_60`+, JIT'd by libcuda).
///
/// Writes `pattern(idx, seed)` across `n_words` `u32` elements in pass 1 (`mode == 0`),
/// then reads and verifies every element in pass 2 (`mode == 1`), atomically adding mismatches
/// to `*err_out`.
pub const PTX_HBM_STREAM_VERIFY: &str = r#".version 6.0
.target sm_60
.address_size 64

.visible .entry hbm_stream_verify(
    .param .u64 p_buf,
    .param .u32 p_nwords,
    .param .u32 p_seed,
    .param .u32 p_mode,
    .param .u64 p_err
)
{
    .reg .pred %p<4>;
    .reg .b32  %r<12>;
    .reg .b64  %rd<8>;

    ld.param.u64 %rd1, [p_buf];
    ld.param.u32 %r1,  [p_nwords];
    ld.param.u32 %r2,  [p_seed];
    ld.param.u32 %r3,  [p_mode];
    ld.param.u64 %rd2, [p_err];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    mov.u32 %r8, %nctaid.x;
    mul.lo.u32 %r9, %r8, %r5;

LOOP:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    // expected = (idx * 2654435761) ^ seed ^ (idx >> 3)
    mul.lo.u32 %r10, %r7, 2654435761;
    shr.u32    %r11, %r7, 3;
    xor.b32    %r10, %r10, %r2;
    xor.b32    %r10, %r10, %r11;

    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;

    setp.eq.u32 %p2, %r3, 0;
    @%p2 bra DO_WRITE;

    ld.global.u32 %r11, [%rd4];
    setp.eq.u32 %p3, %r11, %r10;
    @%p3 bra NEXT;
    atom.global.add.u32 %r11, [%rd2], 1;
    bra NEXT;

DO_WRITE:
    st.global.u32 [%rd4], %r10;

NEXT:
    add.u32 %r7, %r7, %r9;
    bra LOOP;

DONE:
    ret;
}
"#;

/// Embedded PTX 6.0 SM Local Register File (LRF) + FMA stress kernel (`sm_60`+).
///
/// Keeps 16 live `.reg .f32` accumulators active across `iters` tightly unrolled contractive
/// `fma.rn.f32` rounds (64 FLOPs per iteration per thread), folds intermediate IEEE-754 bits into
/// an undamped running 32-bit signature every iteration so early transient SM/LRF flips cannot
/// decay away, and writes `(checksum_bits, running_sig)` (`u64` / 2x `u32`) per thread.
pub const PTX_SM_LRF_FMA_STRESS: &str = r#".version 6.0
.target sm_60
.address_size 64

.visible .entry sm_lrf_fma_stress(
    .param .u64 p_out,
    .param .u32 p_iters,
    .param .f32 p_alpha
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<10>;
    .reg .f32  %f<20>;
    .reg .b64  %rd<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1,  [p_iters];
    ld.param.f32 %f18, [p_alpha];
    mov.f32 %f17, 0f3E800000; // 0.25f32

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;

    add.u32 %r2, %r4, 1;
    cvt.rn.f32.u32 %f19, %r2;
    mul.rn.f32 %f19, %f19, 0f3B800000; // (tid + 1) / 256 in (0, 1]

    mov.f32 %f0,  %f19;
    add.rn.f32 %f1,  %f0,  0f3D000000;
    add.rn.f32 %f2,  %f1,  0f3D000000;
    add.rn.f32 %f3,  %f2,  0f3D000000;
    add.rn.f32 %f4,  %f3,  0f3D000000;
    add.rn.f32 %f5,  %f4,  0f3D000000;
    add.rn.f32 %f6,  %f5,  0f3D000000;
    add.rn.f32 %f7,  %f6,  0f3D000000;
    add.rn.f32 %f8,  %f7,  0f3D000000;
    add.rn.f32 %f9,  %f8,  0f3D000000;
    add.rn.f32 %f10, %f9,  0f3D000000;
    add.rn.f32 %f11, %f10, 0f3D000000;
    add.rn.f32 %f12, %f11, 0f3D000000;
    add.rn.f32 %f13, %f12, 0f3D000000;
    add.rn.f32 %f14, %f13, 0f3D000000;
    add.rn.f32 %f15, %f14, 0f3D000000;

    mov.u32 %r2, 0;
    mov.b32 %r6, 0; // undamped running bit-signature across all iterations
LOOP:
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra STORE;

    // Contractive two-pass FMA recurrence where every forward and coupling result feeds directly
    // into the cyclic chain and final checksum while staying strictly bounded (`|f| < 3.5`).
    fma.rn.f32 %f0,  %f0,  %f17, %f19;
    fma.rn.f32 %f1,  %f1,  %f17, %f19;
    fma.rn.f32 %f2,  %f2,  %f17, %f19;
    fma.rn.f32 %f3,  %f3,  %f17, %f19;
    fma.rn.f32 %f4,  %f4,  %f17, %f19;
    fma.rn.f32 %f5,  %f5,  %f17, %f19;
    fma.rn.f32 %f6,  %f6,  %f17, %f19;
    fma.rn.f32 %f7,  %f7,  %f17, %f19;
    fma.rn.f32 %f8,  %f8,  %f17, %f19;
    fma.rn.f32 %f9,  %f9,  %f17, %f19;
    fma.rn.f32 %f10, %f10, %f17, %f19;
    fma.rn.f32 %f11, %f11, %f17, %f19;
    fma.rn.f32 %f12, %f12, %f17, %f19;
    fma.rn.f32 %f13, %f13, %f17, %f19;
    fma.rn.f32 %f14, %f14, %f17, %f19;
    fma.rn.f32 %f15, %f15, %f17, %f19;

    // Fold forward-pass accumulators into `%r6` BEFORE the coupling pass so forward-pass
    // transients that coupling could round away still alter the signature.
    shl.b32 %r7, %r6, 1;
    shr.b32 %r8, %r6, 31;
    or.b32  %r6, %r7, %r8;
    mov.b32 %r9, %f0;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f1;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f2;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f3;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f4;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f5;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f6;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f7;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f8;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f9;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f10; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f11; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f12; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f13; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f14; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f15; xor.b32 %r6, %r6, %r9;

    fma.rn.f32 %f0,  %f0,  %f18, %f1;
    fma.rn.f32 %f1,  %f1,  %f18, %f2;
    fma.rn.f32 %f2,  %f2,  %f18, %f3;
    fma.rn.f32 %f3,  %f3,  %f18, %f4;
    fma.rn.f32 %f4,  %f4,  %f18, %f5;
    fma.rn.f32 %f5,  %f5,  %f18, %f6;
    fma.rn.f32 %f6,  %f6,  %f18, %f7;
    fma.rn.f32 %f7,  %f7,  %f18, %f8;
    fma.rn.f32 %f8,  %f8,  %f18, %f9;
    fma.rn.f32 %f9,  %f9,  %f18, %f10;
    fma.rn.f32 %f10, %f10, %f18, %f11;
    fma.rn.f32 %f11, %f11, %f18, %f12;
    fma.rn.f32 %f12, %f12, %f18, %f13;
    fma.rn.f32 %f13, %f13, %f18, %f14;
    fma.rn.f32 %f14, %f14, %f18, %f15;
    fma.rn.f32 %f15, %f15, %f18, %f0;

    // Fold every accumulator's IEEE-754 bit pattern into the undamped running signature `%r6`
    // (rotl 1 + xor) so transient errors at any iteration survive until the host verifies.
    shl.b32 %r7, %r6, 1;
    shr.b32 %r8, %r6, 31;
    or.b32  %r6, %r7, %r8;
    mov.b32 %r9, %f0;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f1;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f2;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f3;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f4;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f5;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f6;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f7;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f8;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f9;  xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f10; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f11; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f12; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f13; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f14; xor.b32 %r6, %r6, %r9;
    mov.b32 %r9, %f15; xor.b32 %r6, %r6, %r9;

    add.u32 %r2, %r2, 1;
    bra LOOP;

STORE:
    add.rn.f32 %f0, %f0, %f1;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f10, %f10, %f11;
    add.rn.f32 %f12, %f12, %f13;
    add.rn.f32 %f14, %f14, %f15;
    add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f8, %f8, %f10;
    add.rn.f32 %f12, %f12, %f14;
    add.rn.f32 %f0, %f0, %f4;
    add.rn.f32 %f8, %f8, %f12;
    add.rn.f32 %f0, %f0, %f8;

    mul.wide.u32 %rd2, %r5, 8;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f0;
    st.global.u32 [%rd3+4], %r6;
    ret;
}
"#;

/// Exact IEEE-754 single-rounding FMA reference model for `sm_lrf_fma_stress` lane `tid`.
/// Returns `(final_checksum, running_bit_signature)`.
pub fn sm_lrf_reference_lane(tid: u32, iters: u32, alpha: f32) -> (f32, u32) {
    let f18 = alpha;
    let f17 = 0.25f32;
    let f19 = ((tid + 1) as f32) * (1.0f32 / 256.0f32);
    let step = f32::from_bits(0x3D00_0000); // 1/32 = 0.03125
    let mut f = [0.0f32; 16];
    f[0] = f19;
    for i in 1..16 {
        f[i] = f[i - 1] + step;
    }
    let mut sig: u32 = 0;
    for _ in 0..iters {
        for slot in &mut f {
            *slot = slot.mul_add(f17, f19);
        }
        sig = sig.rotate_left(1);
        for slot in &f {
            sig ^= slot.to_bits();
        }
        for i in 0..15 {
            f[i] = f[i].mul_add(f18, f[i + 1]);
        }
        f[15] = f[15].mul_add(f18, f[0]);
        sig = sig.rotate_left(1);
        for slot in &f {
            sig ^= slot.to_bits();
        }
    }
    let a = (f[0] + f[1]) + (f[2] + f[3]);
    let b = (f[4] + f[5]) + (f[6] + f[7]);
    let c = (f[8] + f[9]) + (f[10] + f[11]);
    let d = (f[12] + f[13]) + (f[14] + f[15]);
    ((a + b) + (c + d), sig)
}

/// RAII guard for a `dlopen` handle so partial initialization errors always call `dlclose`.
struct DlHandle(*mut c_void);

unsafe impl Send for DlHandle {}
unsafe impl Sync for DlHandle {}

impl DlHandle {
    fn open(name: &std::ffi::CStr) -> Option<Self> {
        let ptr = unsafe { sys::dlopen(name.as_ptr(), sys::RTLD_LAZY | sys::RTLD_LOCAL) };
        if ptr.is_null() {
            None
        } else {
            Some(Self(ptr))
        }
    }

    unsafe fn load_sym<T: Copy>(&self, name: &[u8]) -> Option<T> {
        let ptr = unsafe { sys::dlsym(self.0, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for DlHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                sys::dlclose(self.0);
            }
        }
    }
}

type CuHandle = *mut c_void;
type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type CuDevByBusFn = unsafe extern "C" fn(*mut c_int, *const c_char) -> c_int;
type CuDevAttrFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type CuCtxCreateFn = unsafe extern "C" fn(*mut CuHandle, c_uint, c_int) -> c_int;
type CuCtxDestroyFn = unsafe extern "C" fn(CuHandle) -> c_int;
type CuEventCreateFn = unsafe extern "C" fn(*mut CuHandle, c_uint) -> c_int;
type CuEventDestroyFn = unsafe extern "C" fn(CuHandle) -> c_int;
type CuEventRecordFn = unsafe extern "C" fn(CuHandle, CuHandle) -> c_int;
type CuEventQueryFn = unsafe extern "C" fn(CuHandle) -> c_int;
type CuModLoadDataFn = unsafe extern "C" fn(*mut CuHandle, *const c_void) -> c_int;
type CuModUnloadFn = unsafe extern "C" fn(CuHandle) -> c_int;
type CuModGetFn = unsafe extern "C" fn(*mut CuHandle, CuHandle, *const c_char) -> c_int;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
type CuMemsetD32Fn = unsafe extern "C" fn(u64, c_uint, usize) -> c_int;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CuHandle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuHandle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;

struct CudaApi {
    _lib: DlHandle,
    cu_init: CuInitFn,
    cu_dev_by_bus: CuDevByBusFn,
    cu_dev_attr: CuDevAttrFn,
    cu_ctx_create: CuCtxCreateFn,
    cu_ctx_destroy: CuCtxDestroyFn,
    cu_event_create: CuEventCreateFn,
    cu_event_destroy: CuEventDestroyFn,
    cu_event_record: CuEventRecordFn,
    cu_event_query: CuEventQueryFn,
    cu_mod_load_data: CuModLoadDataFn,
    cu_mod_unload: CuModUnloadFn,
    cu_mod_get_fn: CuModGetFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memset_d32: CuMemsetD32Fn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_launch_kernel: CuLaunchKernelFn,
}

impl CudaApi {
    fn open() -> Option<Arc<Self>> {
        let lib = DlHandle::open(c"libcuda.so.1")?;
        let api = unsafe {
            Self {
                cu_init: lib.load_sym(b"cuInit\0")?,
                cu_dev_by_bus: lib.load_sym(b"cuDeviceGetByPCIBusId\0")?,
                cu_dev_attr: lib.load_sym(b"cuDeviceGetAttribute\0")?,
                cu_ctx_create: lib.load_sym(b"cuCtxCreate_v2\0")?,
                cu_ctx_destroy: lib.load_sym(b"cuCtxDestroy_v2\0")?,
                cu_event_create: lib.load_sym(b"cuEventCreate\0")?,
                cu_event_destroy: lib.load_sym(b"cuEventDestroy_v2\0")?,
                cu_event_record: lib.load_sym(b"cuEventRecord\0")?,
                cu_event_query: lib.load_sym(b"cuEventQuery\0")?,
                cu_mod_load_data: lib.load_sym(b"cuModuleLoadData\0")?,
                cu_mod_unload: lib.load_sym(b"cuModuleUnload\0")?,
                cu_mod_get_fn: lib.load_sym(b"cuModuleGetFunction\0")?,
                cu_mem_alloc: lib.load_sym(b"cuMemAlloc_v2\0")?,
                cu_mem_free: lib.load_sym(b"cuMemFree_v2\0")?,
                cu_memset_d32: lib.load_sym(b"cuMemsetD32_v2\0")?,
                cu_memcpy_dtoh: lib.load_sym(b"cuMemcpyDtoH_v2\0")?,
                cu_launch_kernel: lib.load_sym(b"cuLaunchKernel\0")?,
                _lib: lib,
            }
        };
        Some(Arc::new(api))
    }
}

// Optional NVML dynamic loader for direct DRAM/SM ECC delta checks.
type NvmlInitFn = unsafe extern "C" fn() -> c_int;
type NvmlShutdownFn = unsafe extern "C" fn() -> c_int;
type NvmlDevByBusFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type NvmlTotalEccFn = unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_ulonglong) -> c_int;

/// Snapshot of volatile single-bit + double-bit ECC counters from NVML (when installed).
/// Each counter tracks its own validity (`Option<u64>`) so a failed read is never treated as 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EccSnapshot {
    pub corrected: Option<u64>,
    pub uncorrected: Option<u64>,
}

impl EccSnapshot {
    /// Returns `Some((sbe_delta, dbe_delta))` only when at least one counter succeeded on BOTH
    /// baseline and follow-up reads and strictly increased.
    pub fn delta_against(&self, before: &Self) -> Option<(u64, u64)> {
        let sbe = match (before.corrected, self.corrected) {
            (Some(b), Some(a)) if a > b => a - b,
            _ => 0,
        };
        let dbe = match (before.uncorrected, self.uncorrected) {
            (Some(b), Some(a)) if a > b => a - b,
            _ => 0,
        };
        if sbe > 0 || dbe > 0 {
            Some((sbe, dbe))
        } else {
            None
        }
    }
}

struct NvmlApi {
    shutdown: NvmlShutdownFn,
    dev_by_bus: NvmlDevByBusFn,
    total_ecc: NvmlTotalEccFn,
    // Dropped AFTER `Drop::drop` calls `shutdown`.
    _lib: DlHandle,
}

impl NvmlApi {
    fn open() -> Option<Self> {
        let lib = DlHandle::open(c"libnvidia-ml.so.1")?;
        let init: NvmlInitFn = unsafe { lib.load_sym(b"nvmlInit_v2\0")? };
        let shutdown: NvmlShutdownFn = unsafe { lib.load_sym(b"nvmlShutdown\0")? };
        let dev_by_bus: NvmlDevByBusFn =
            unsafe { lib.load_sym(b"nvmlDeviceGetHandleByPciBusId_v2\0")? };
        let total_ecc: NvmlTotalEccFn = unsafe { lib.load_sym(b"nvmlDeviceGetTotalEccErrors\0")? };
        if unsafe { init() } != 0 {
            // `lib` drops here and calls `dlclose`.
            return None;
        }
        Some(Self {
            shutdown,
            dev_by_bus,
            total_ecc,
            _lib: lib,
        })
    }

    fn read_volatile_ecc(&self, bdf: &str) -> Option<EccSnapshot> {
        let c_bdf = CString::new(bdf).ok()?;
        let mut dev: *mut c_void = ptr::null_mut();
        if unsafe { (self.dev_by_bus)(c_bdf.as_ptr(), &mut dev) } != 0 || dev.is_null() {
            return None;
        }
        let mut sbe: c_ulonglong = 0;
        let mut dbe: c_ulonglong = 0;
        // NVML_MEMORY_ERROR_TYPE_CORRECTED = 0, UNCORRECTED = 1; NVML_VOLATILE_ECC = 0.
        let rc0 = unsafe { (self.total_ecc)(dev, 0, 0, &mut sbe) };
        let rc1 = unsafe { (self.total_ecc)(dev, 1, 0, &mut dbe) };
        if rc0 != 0 && rc1 != 0 {
            return None;
        }
        Some(EccSnapshot {
            corrected: (rc0 == 0).then_some(sbe),
            uncorrected: (rc1 == 0).then_some(dbe),
        })
    }
}

impl Drop for NvmlApi {
    fn drop(&mut self) {
        unsafe {
            (self.shutdown)();
        }
    }
}

struct TeardownHandles {
    api: Arc<CudaApi>,
    bdf: String,
    ctx: CuHandle,
    module: CuHandle,
    event: CuHandle,
    bufs: Vec<u64>,
}

// Ownership of the CUDA handles is exclusively transferred to the teardown thread after the probe
// stops touching them.
unsafe impl Send for TeardownHandles {}

impl TeardownHandles {
    /// Releases all CUDA resources. Returns `true` only when `cuCtxDestroy` succeeded (or no
    /// context was created). When `cuCtxDestroy` fails, keeps `self.ctx` non-null so the teardown
    /// worker can retry destruction cleanly.
    fn destroy_step(&mut self) -> bool {
        unsafe {
            if !self.event.is_null() {
                let _ = (self.api.cu_event_destroy)(self.event);
                self.event = ptr::null_mut();
            }
            for b in self.bufs.drain(..) {
                let _ = (self.api.cu_mem_free)(b);
            }
            if !self.module.is_null() {
                let _ = (self.api.cu_mod_unload)(self.module);
                self.module = ptr::null_mut();
            }
            if !self.ctx.is_null() {
                if (self.api.cu_ctx_destroy)(self.ctx) == CUDA_SUCCESS {
                    self.ctx = ptr::null_mut();
                    return true;
                }
                return false;
            }
        }
        true
    }
}

struct CuContextGuard {
    api: Arc<CudaApi>,
    bdf: String,
    ctx: CuHandle,
    module: CuHandle,
    event: CuHandle,
    bufs: Vec<u64>,
    /// True whenever GPU work may still be in flight (set before launch, cleared only after
    /// `cuEventQuery` reports completion) so ANY early exit uses bounded teardown.
    work_in_flight: bool,
    /// Pre-spawned teardown worker acquired BEFORE GPU allocation so bounded teardown can never
    /// fail to spawn or fall back to a blocking CUDA call on the watcher thread.
    teardown_tx: Option<mpsc::Sender<(TeardownHandles, mpsc::Sender<bool>)>>,
}

impl CuContextGuard {
    fn create(api: Arc<CudaApi>, bdf: &str) -> Result<(Self, i32), String> {
        let (teardown_tx, teardown_rx) = mpsc::channel::<(TeardownHandles, mpsc::Sender<bool>)>();
        thread::Builder::new()
            .name("nvdriver-tune-cu-teardown".into())
            .spawn(move || {
                if let Ok((mut handles, done_tx)) = teardown_rx.recv() {
                    let bdf_key = handles.bdf.clone();
                    let first_ok = handles.destroy_step();
                    if first_ok {
                        clear_teardown_pending(&bdf_key);
                        let _ = done_tx.send(true);
                        return;
                    }
                    let _ = done_tx.send(false);
                    // Keep retrying `cuCtxDestroy` in the background until cleanup is confirmed so
                    // `UNCONFIRMED_TEARDOWN_GPUS` always has an active cleanup owner.
                    for _ in 0..60 {
                        thread::sleep(Duration::from_secs(1));
                        if handles.destroy_step() {
                            clear_teardown_pending(&bdf_key);
                            return;
                        }
                    }
                    eprintln!(
                        "nvdriver-tune: CUDA context teardown on {bdf_key} remained unconfirmed after retries"
                    );
                }
            })
            .map_err(|e| format!("failed to spawn CUDA teardown worker: {e}"))?;

        let st = unsafe { (api.cu_init)(0) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuInit failed: {st}"));
        }
        let c_bdf = CString::new(bdf).map_err(|_| "invalid BDF".to_string())?;
        let mut dev: c_int = 0;
        let st = unsafe { (api.cu_dev_by_bus)(&mut dev, c_bdf.as_ptr()) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuDeviceGetByPCIBusId({bdf}) failed: {st}"));
        }
        let mut sm_count: c_int = 16;
        let _ = unsafe {
            (api.cu_dev_attr)(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
        };
        let mut ctx: CuHandle = ptr::null_mut();
        let st = unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuCtxCreate_v2 failed: {st}"));
        }
        let mut guard = Self {
            api,
            bdf: bdf.to_string(),
            ctx,
            module: ptr::null_mut(),
            event: ptr::null_mut(),
            bufs: Vec::new(),
            work_in_flight: false,
            teardown_tx: Some(teardown_tx),
        };
        let mut ev: CuHandle = ptr::null_mut();
        let st = unsafe { (guard.api.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuEventCreate failed: {st}"));
        }
        guard.event = ev;
        Ok((guard, sm_count.max(1)))
    }

    fn load_ptx(&mut self, ptx: &str, entry: &str) -> Result<CuHandle, String> {
        let c_ptx = CString::new(ptx).map_err(|_| "PTX contains NUL".to_string())?;
        let mut module: CuHandle = ptr::null_mut();
        let st = unsafe { (self.api.cu_mod_load_data)(&mut module, c_ptx.as_ptr().cast()) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuModuleLoadData failed: {st}"));
        }
        self.module = module;
        let c_entry = CString::new(entry).map_err(|_| "invalid entry".to_string())?;
        let mut func: CuHandle = ptr::null_mut();
        let st = unsafe { (self.api.cu_mod_get_fn)(&mut func, module, c_entry.as_ptr()) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuModuleGetFunction({entry}) failed: {st}"));
        }
        Ok(func)
    }

    fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        let mut ptr_dev = 0u64;
        let st = unsafe { (self.api.cu_mem_alloc)(&mut ptr_dev, bytes) };
        if st != CUDA_SUCCESS {
            return Err(format!("cuMemAlloc_v2({bytes}) failed: {st}"));
        }
        self.bufs.push(ptr_dev);
        Ok(ptr_dev)
    }

    /// Bounded event-polling wait on the default stream so a stalled kernel cannot wedge the
    /// watcher or hold `StateLock` indefinitely, while checking busy/fault/clock mid-slice.
    fn wait_slice_bounded<FBusy, FFault, FClock>(
        &mut self,
        label: &str,
        is_busy: &mut FBusy,
        check_fault: &mut FFault,
        sample_clock: &mut FClock,
    ) -> Result<(), ProbeOutcome>
    where
        FBusy: FnMut() -> bool,
        FFault: FnMut() -> Option<String>,
        FClock: FnMut(),
    {
        let st = unsafe { (self.api.cu_event_record)(self.event, ptr::null_mut()) };
        if st != CUDA_SUCCESS {
            return Err(ProbeOutcome::Failed {
                reason: format!("cuEventRecord({label}) failed: {st}"),
            });
        }
        let deadline = Instant::now() + SLICE_TIMEOUT;
        loop {
            let st = unsafe { (self.api.cu_event_query)(self.event) };
            match st {
                CUDA_SUCCESS => {
                    self.work_in_flight = false;
                    // Do NOT call `sample_clock()` after `CUDA_SUCCESS`: only samples taken while
                    // the slice is actively in flight (`CUDA_ERROR_NOT_READY`) count as in-work.
                    return Ok(());
                }
                CUDA_ERROR_NOT_READY => {
                    sample_clock();
                    if let Some(reason) = check_fault() {
                        return Err(ProbeOutcome::Failed { reason });
                    }
                    if is_busy() {
                        return Err(ProbeOutcome::YieldedBusy);
                    }
                    if Instant::now() >= deadline {
                        return Err(ProbeOutcome::TimedOut {
                            reason: format!(
                                "{label} slice exceeded {} s synchronization deadline",
                                SLICE_TIMEOUT.as_secs()
                            ),
                        });
                    }
                    thread::sleep(SLICE_POLL_INTERVAL);
                }
                other => {
                    return Err(ProbeOutcome::Failed {
                        reason: format!("cuEventQuery({label}) failed: {other}"),
                    });
                }
            }
        }
    }
}

impl Drop for CuContextGuard {
    fn drop(&mut self) {
        let bdf = self.bdf.clone();
        let mut handles = TeardownHandles {
            api: Arc::clone(&self.api),
            bdf: bdf.clone(),
            ctx: std::mem::replace(&mut self.ctx, ptr::null_mut()),
            module: std::mem::replace(&mut self.module, ptr::null_mut()),
            event: std::mem::replace(&mut self.event, ptr::null_mut()),
            bufs: std::mem::take(&mut self.bufs),
        };
        if self.work_in_flight {
            // Mark GPU ineligible for new probes until the pre-spawned teardown worker confirms
            // `cuCtxDestroy == CUDA_SUCCESS`.
            mark_teardown_pending(&bdf);
            if let Some(tx) = self.teardown_tx.take() {
                let (done_tx, done_rx) = mpsc::channel();
                if tx.send((handles, done_tx)).is_ok() {
                    if let Ok(true) = done_rx.recv_timeout(TEARDOWN_TIMEOUT) {
                        clear_teardown_pending(&bdf);
                    }
                }
            }
            return;
        }
        // Normal synchronous cleanup when all GPU work has cleanly completed. If `cuCtxDestroy`
        // unexpectedly fails, hand the remaining context to the pre-spawned teardown worker so
        // `UNCONFIRMED_TEARDOWN_GPUS` always has an active cleanup retry path.
        if !handles.destroy_step() {
            mark_teardown_pending(&bdf);
            if let Some(tx) = self.teardown_tx.take() {
                let (done_tx, done_rx) = mpsc::channel();
                if tx.send((handles, done_tx)).is_ok() {
                    if let Ok(true) = done_rx.recv_timeout(TEARDOWN_TIMEOUT) {
                        clear_teardown_pending(&bdf);
                    }
                }
            }
            return;
        }
        drop(self.teardown_tx.take());
    }
}

fn check_ecc_delta(
    nvml: Option<&NvmlApi>,
    bdf: &str,
    ecc_before: Option<EccSnapshot>,
    label: &str,
) -> Option<ProbeOutcome> {
    let before = ecc_before?;
    let after = nvml?.read_volatile_ecc(bdf)?;
    let (sbe, dbe) = after.delta_against(&before)?;
    Some(ProbeOutcome::Failed {
        reason: format!("{label} ECC delta (+{sbe} corrected, +{dbe} uncorrected)"),
    })
}

/// Runs the HBM streaming write+verify probe on `bdf` for `duration` (e.g. 1.5 s), verifying
/// that live `read_mem_clock_mhz()` matches `expected_mhz` within `clock_tol_mhz`.
pub fn run_hbm_probe<FBusy, FFault, FClk>(
    bdf: &str,
    duration: Duration,
    expected_mhz: f32,
    clock_tol_mhz: f32,
    mut is_busy: FBusy,
    mut check_fault: FFault,
    mut read_mem_clock_mhz: FClk,
) -> ProbeOutcome
where
    FBusy: FnMut() -> bool,
    FFault: FnMut() -> Option<String>,
    FClk: FnMut() -> Option<u32>,
{
    if is_gpu_teardown_pending(bdf) {
        return ProbeOutcome::SetupError {
            reason: format!("prior CUDA context teardown on {bdf} is still unconfirmed"),
        };
    }
    let Some(cuda) = CudaApi::open() else {
        return ProbeOutcome::Unavailable;
    };
    let nvml = NvmlApi::open();
    let ecc_before = nvml.as_ref().and_then(|n| n.read_volatile_ecc(bdf));

    let (mut guard, sm_count) = match CuContextGuard::create(Arc::clone(&cuda), bdf) {
        Ok(v) => v,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };
    let func = match guard.load_ptx(PTX_HBM_STREAM_VERIFY, "hbm_stream_verify") {
        Ok(f) => f,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };

    // 128 MiB streaming buffer (33,554,432 u32 words) + 4-byte error counter.
    let n_words: u32 = 32 * 1024 * 1024;
    let buf_bytes = (n_words as usize) * 4;
    let mut d_buf = match guard.alloc(buf_bytes) {
        Ok(p) => p,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };
    let mut d_err = match guard.alloc(4) {
        Ok(p) => p,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };
    let blocks = (sm_count as u32).saturating_mul(16).max(64);
    let threads = 256u32;

    let start = Instant::now();
    let mut total_bytes: u64 = 0;
    let mut seed: u32 = 0x5631_3030;
    let mut passes = 0u32;
    let mut slice_clock_matched = false;
    let mut last_slice_clock_mhz: Option<u32> = None;

    while passes < 2 || start.elapsed() < duration {
        if is_busy() {
            return ProbeOutcome::YieldedBusy;
        }
        if let Some(reason) = check_fault() {
            return ProbeOutcome::Failed { reason };
        }
        let st = unsafe { (cuda.cu_memset_d32)(d_err, 0, 1) };
        if st != CUDA_SUCCESS {
            return ProbeOutcome::Failed {
                reason: format!("cuMemsetD32 failed: {st}"),
            };
        }
        for mode in [0u32, 1u32] {
            let mut m = mode;
            let mut n = n_words;
            let mut s = seed;
            let mut params: [*mut c_void; 5] = [
                (&raw mut d_buf).cast(),
                (&raw mut n).cast(),
                (&raw mut s).cast(),
                (&raw mut m).cast(),
                (&raw mut d_err).cast(),
            ];
            guard.work_in_flight = true;
            let st = unsafe {
                (cuda.cu_launch_kernel)(
                    func,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            if st != CUDA_SUCCESS {
                return ProbeOutcome::Failed {
                    reason: format!("cuLaunchKernel(hbm) failed: {st}"),
                };
            }
        }
        if let Err(outcome) =
            guard.wait_slice_bounded("hbm", &mut is_busy, &mut check_fault, &mut || {
                if let Some(clk) = read_mem_clock_mhz() {
                    last_slice_clock_mhz = Some(clk);
                    if (clk as f32 - expected_mhz).abs() <= clock_tol_mhz {
                        slice_clock_matched = true;
                    }
                }
            })
        {
            return outcome;
        }
        let mut errs: u32 = 0;
        let st = unsafe { (cuda.cu_memcpy_dtoh)((&raw mut errs).cast(), d_err, 4) };
        if st != CUDA_SUCCESS {
            return ProbeOutcome::Failed {
                reason: format!("cuMemcpyDtoH(err) failed: {st}"),
            };
        }
        if errs != 0 {
            return ProbeOutcome::Failed {
                reason: format!("HBM verify detected {errs} corrupted words"),
            };
        }
        if let Some(fail) = check_ecc_delta(nvml.as_ref(), bdf, ecc_before, "HBM") {
            return fail;
        }
        // Each pass writes 128 MiB + reads 128 MiB = 256 MiB.
        total_bytes = total_bytes.saturating_add((buf_bytes as u64) * 2);
        seed = seed.wrapping_add(0x9e37_79b9);
        passes += 1;
    }

    if let Some(reason) = check_fault() {
        return ProbeOutcome::Failed { reason };
    }
    if is_busy() {
        return ProbeOutcome::YieldedBusy;
    }
    // Require BOTH a matching sample observed during a verified slice AND a fresh matching
    // post-verification read (never let a post-work read satisfy the slice check or reuse a
    // stale reading if the final read fails).
    let final_clock_mhz = read_mem_clock_mhz();
    let final_matches =
        final_clock_mhz.is_some_and(|c| (c as f32 - expected_mhz).abs() <= clock_tol_mhz);
    if !slice_clock_matched || !final_matches {
        return ProbeOutcome::ClockNotApplied {
            requested_mhz: expected_mhz,
            observed_mhz: final_clock_mhz.or(last_slice_clock_mhz),
        };
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let gbps = (total_bytes as f64 / 1e9 / secs) as f32;
    ProbeOutcome::Passed { metric: gbps }
}

/// Runs the SM local-register-file + FMA stress probe on `bdf` for `duration` (e.g. 2.0 s),
/// verifying that active `read_gpc_clock_mhz()` matches `expected_mhz` within `clock_tol_mhz`.
pub fn run_sm_probe<FBusy, FFault, FClk>(
    bdf: &str,
    duration: Duration,
    expected_mhz: f32,
    clock_tol_mhz: f32,
    mut is_busy: FBusy,
    mut check_fault: FFault,
    mut read_gpc_clock_mhz: FClk,
) -> ProbeOutcome
where
    FBusy: FnMut() -> bool,
    FFault: FnMut() -> Option<String>,
    FClk: FnMut() -> Option<u32>,
{
    if is_gpu_teardown_pending(bdf) {
        return ProbeOutcome::SetupError {
            reason: format!("prior CUDA context teardown on {bdf} is still unconfirmed"),
        };
    }
    let Some(cuda) = CudaApi::open() else {
        return ProbeOutcome::Unavailable;
    };
    let nvml = NvmlApi::open();
    let ecc_before = nvml.as_ref().and_then(|n| n.read_volatile_ecc(bdf));

    let (mut guard, sm_count) = match CuContextGuard::create(Arc::clone(&cuda), bdf) {
        Ok(v) => v,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };
    let func = match guard.load_ptx(PTX_SM_LRF_FMA_STRESS, "sm_lrf_fma_stress") {
        Ok(f) => f,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };

    let blocks = (sm_count as u32).saturating_mul(8).max(64);
    let threads = 256u32;
    let total_threads = (blocks as usize) * (threads as usize);
    // Each thread writes `[checksum_bits: u32, running_sig: u32]` (8 bytes).
    let mut d_out = match guard.alloc(total_threads * 8) {
        Ok(p) => p,
        Err(reason) => return ProbeOutcome::SetupError { reason },
    };
    let mut host_out = vec![[0u32; 2]; total_threads];
    let mut baseline: Option<Vec<[u32; 2]>> = None;

    let mut iters: u32 = SM_PROBE_ITERS;
    let mut alpha: f32 = SM_PROBE_ALPHA;
    let ref_pairs: Vec<[u32; 2]> = (0..threads)
        .map(|lane| {
            let (chk, sig) = sm_lrf_reference_lane(lane, iters, alpha);
            [chk.to_bits(), sig]
        })
        .collect();
    let start = Instant::now();
    // Wait past one 1 Hz hwmon refresh window before accepting `gpc_clock_mhz` samples so a
    // stale reading published before the candidate write and probe launch can never certify a rung.
    let gpc_fresh_after = (duration / 2).min(Duration::from_millis(1100));
    let mut total_flops: f64 = 0.0;
    let mut slices = 0u32;
    let mut peak_gpc_mhz: Option<u32> = None;

    while slices < 2 || start.elapsed() < duration {
        if is_busy() {
            return ProbeOutcome::YieldedBusy;
        }
        if let Some(reason) = check_fault() {
            return ProbeOutcome::Failed { reason };
        }
        let mut params: [*mut c_void; 3] = [
            (&raw mut d_out).cast(),
            (&raw mut iters).cast(),
            (&raw mut alpha).cast(),
        ];
        guard.work_in_flight = true;
        let st = unsafe {
            (cuda.cu_launch_kernel)(
                func,
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if st != CUDA_SUCCESS {
            return ProbeOutcome::Failed {
                reason: format!("cuLaunchKernel(sm) failed: {st}"),
            };
        }
        if let Err(outcome) =
            guard.wait_slice_bounded("sm", &mut is_busy, &mut check_fault, &mut || {
                if slices >= 1 && start.elapsed() >= gpc_fresh_after {
                    if let Some(clk) = read_gpc_clock_mhz() {
                        peak_gpc_mhz = Some(peak_gpc_mhz.map_or(clk, |p| p.max(clk)));
                    }
                }
            })
        {
            return outcome;
        }
        let st = unsafe {
            (cuda.cu_memcpy_dtoh)(host_out.as_mut_ptr().cast(), d_out, total_threads * 8)
        };
        if st != CUDA_SUCCESS {
            return ProbeOutcome::Failed {
                reason: format!("cuMemcpyDtoH(sm) failed: {st}"),
            };
        }
        // Every block executes identical per-lane math (`tid.x`), so all blocks MUST produce
        // bit-identical finite checksums AND undamped running bit-signatures matching the CPU
        // reference and repeating identically across slices.
        for pair in &host_out {
            if !f32::from_bits(pair[0]).is_finite() {
                return ProbeOutcome::Failed {
                    reason: "SM LRF stress produced non-finite output".into(),
                };
            }
        }
        let first_block: Vec<[u32; 2]> = host_out[..threads as usize].to_vec();
        if first_block != ref_pairs {
            return ProbeOutcome::Failed {
                reason: "SM LRF checksum or running signature did not match reference recurrence"
                    .into(),
            };
        }
        for blk in 1..blocks as usize {
            let off = blk * (threads as usize);
            for lane in 0..threads as usize {
                if host_out[off + lane] != first_block[lane] {
                    return ProbeOutcome::Failed {
                        reason: format!("SM LRF checksum mismatch on block {blk} lane {lane}"),
                    };
                }
            }
        }
        if let Some(ref exp) = baseline {
            if exp != &first_block {
                return ProbeOutcome::Failed {
                    reason: "SM LRF checksum diverged across slices".into(),
                };
            }
        } else {
            baseline = Some(first_block);
        }

        if let Some(fail) = check_ecc_delta(nvml.as_ref(), bdf, ecc_before, "SM/DRAM") {
            return fail;
        }
        total_flops += (total_threads as f64) * f64::from(iters) * 64.0;
        slices += 1;
    }

    if let Some(reason) = check_fault() {
        return ProbeOutcome::Failed { reason };
    }
    if is_busy() {
        return ProbeOutcome::YieldedBusy;
    }
    if peak_gpc_mhz.is_none_or(|c| (c as f32 - expected_mhz).abs() > clock_tol_mhz) {
        return ProbeOutcome::ClockNotApplied {
            requested_mhz: expected_mhz,
            observed_mhz: peak_gpc_mhz,
        };
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let gflops = (total_flops / 1e9 / secs) as f32;
    ProbeOutcome::Passed { metric: gflops }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ptx_kernels_are_well_formed() {
        assert!(PTX_HBM_STREAM_VERIFY.contains(".entry hbm_stream_verify"));
        assert!(PTX_HBM_STREAM_VERIFY.contains("atom.global.add.u32"));
        assert!(PTX_SM_LRF_FMA_STRESS.contains(".entry sm_lrf_fma_stress"));
        assert!(PTX_SM_LRF_FMA_STRESS.contains("fma.rn.f32"));
        assert!(!PTX_HBM_STREAM_VERIFY.contains('\0'));
        assert!(!PTX_SM_LRF_FMA_STRESS.contains('\0'));
    }

    #[test]
    fn sm_stress_recurrence_stays_finite_for_all_256_lanes_at_configured_iters() {
        let mut prev = None;
        for lane in 0..256u32 {
            let (val, sig) = sm_lrf_reference_lane(lane, SM_PROBE_ITERS, SM_PROBE_ALPHA);
            assert!(
                val.is_finite() && val.abs() > 1e-6 && val.abs() < 64.0,
                "lane {lane} produced invalid checksum {val}"
            );
            assert_ne!(sig, 0, "lane {lane} running bit-signature collapsed to 0");
            if let Some((p_val, p_sig)) = prev {
                assert_ne!(
                    val.to_bits(),
                    p_val,
                    "lane {lane} collapsed to previous lane"
                );
                assert_ne!(
                    sig, p_sig,
                    "lane {lane} signature collapsed to previous lane"
                );
            }
            prev = Some((val.to_bits(), sig));
        }
    }

    #[test]
    fn sm_stress_signature_detects_forward_pass_low_bit_transient() {
        let (_, ref_sig) = sm_lrf_reference_lane(0, SM_PROBE_ITERS, SM_PROBE_ALPHA);
        // Inject a single 1-ULP flip in forward-pass accumulator `f[0]` on iteration 0 and verify
        // the signature captures it even though later contractive steps damp the final float.
        let f18 = SM_PROBE_ALPHA;
        let f17 = 0.25f32;
        let f19 = 1.0f32 / 256.0f32;
        let step = f32::from_bits(0x3D00_0000);
        let mut f = [0.0f32; 16];
        f[0] = f19;
        for i in 1..16 {
            f[i] = f[i - 1] + step;
        }
        let mut sig: u32 = 0;
        for iter in 0..SM_PROBE_ITERS {
            for slot in &mut f {
                *slot = slot.mul_add(f17, f19);
            }
            if iter == 0 {
                f[0] = f32::from_bits(f[0].to_bits() ^ 1);
            }
            sig = sig.rotate_left(1);
            for slot in &f {
                sig ^= slot.to_bits();
            }
            for i in 0..15 {
                f[i] = f[i].mul_add(f18, f[i + 1]);
            }
            f[15] = f[15].mul_add(f18, f[0]);
            sig = sig.rotate_left(1);
            for slot in &f {
                sig ^= slot.to_bits();
            }
        }
        assert_ne!(sig, ref_sig);
    }

    #[test]
    fn ecc_snapshot_ignores_failed_reads_and_catches_real_deltas() {
        // Failed baseline corrected read + valid follow-up `5` must NOT report a false 0->5 delta.
        let before = EccSnapshot {
            corrected: None,
            uncorrected: Some(0),
        };
        let after = EccSnapshot {
            corrected: Some(5),
            uncorrected: Some(0),
        };
        assert_eq!(after.delta_against(&before), None);

        // Real 0 -> 5 increase MUST fail.
        let before_ok = EccSnapshot {
            corrected: Some(0),
            uncorrected: Some(0),
        };
        assert_eq!(after.delta_against(&before_ok), Some((5, 0)));
    }
}
