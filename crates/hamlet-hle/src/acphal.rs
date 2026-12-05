//! Clean-room null Xbox Audio Co-Processor (ACP / SHAPE / APU / XApu) implementation.
//!
//! Backs `acphal.dll` and `xapu.dll` with a real contiguous host APU heap (invertible
//! 32-bit APU addresses), zero-filled SHAPE context arrays, a 6-slot non-`IUnknown`
//! `IAcpHal` vtable, and `XApuConnect` result buffers so title audio initialization
//! succeeds cleanly without null-pointer dereferences.

use hamlet_d3d12x::com::{E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, HResult, S_OK};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::Threading::CreateEventW;

const APU_HEAP_RESERVE_BYTES: usize = 512 * 1024 * 1024; // 512 MiB virtual reservation
const APU_ADDR_BIAS: u32 = 0x0010_0000; // Non-zero base so valid APU addresses are never 0
const DEFAULT_XAPU_BASE_DATA_BYTES: usize = 0x104000;

struct ApuHeap {
    base: usize,
    reserved: usize,
    cursor: usize,
    shape_allocated: bool,
}

impl ApuHeap {
    fn new() -> Self {
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                APU_HEAP_RESERVE_BYTES,
                MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        Self {
            base: ptr as usize,
            reserved: if ptr.is_null() { 0 } else { APU_HEAP_RESERVE_BYTES },
            cursor: 0,
            shape_allocated: false,
        }
    }

    fn alloc(&mut self, size: usize, align: usize) -> Option<(usize, u32)> {
        if self.base == 0 {
            return None;
        }
        let sz = size.max(16);
        let al = align.max(16).next_power_of_two();
        let off = (self.cursor + (al - 1)) & !(al - 1);
        let end = off.checked_add(sz)?;
        if end > self.reserved {
            return None;
        }
        let va = self.base + off;
        let committed = unsafe {
            VirtualAlloc(va as *const c_void, sz, MEM_COMMIT, PAGE_READWRITE)
        };
        if committed.is_null() {
            return None;
        }
        unsafe { std::ptr::write_bytes(va as *mut u8, 0, sz) };
        self.cursor = end;
        let apu_addr = APU_ADDR_BIAS.wrapping_add(off as u32);
        Some((va, apu_addr))
    }

    fn map_va_to_apu(&self, va: usize) -> u32 {
        if self.base != 0 && va >= self.base && va < self.base + self.reserved {
            APU_ADDR_BIAS.wrapping_add((va - self.base) as u32)
        } else {
            0
        }
    }

    fn map_apu_to_va(&self, apu: u32) -> usize {
        if self.base != 0 && apu >= APU_ADDR_BIAS {
            let off = (apu - APU_ADDR_BIAS) as usize;
            if off < self.reserved {
                return self.base + off;
            }
        }
        0
    }

    fn is_valid_va(&self, va: usize, align: usize) -> bool {
        if self.base == 0 || va < self.base || va >= self.base + self.reserved {
            return false;
        }
        let al = align.max(1);
        (va & (al - 1)) == 0
    }
}

static APU_HEAP: OnceLock<Mutex<ApuHeap>> = OnceLock::new();

fn heap() -> &'static Mutex<ApuHeap> {
    APU_HEAP.get_or_init(|| Mutex::new(ApuHeap::new()))
}

/// Verified `SHAPE_CONTEXTS` layout (`0x60` bytes, packed 1).
#[repr(C, packed)]
pub struct ShapeContexts {
    pub num_src_contexts: u32,
    pub num_eq_comp_contexts: u32,
    pub num_filt_vol_contexts: u32,
    pub num_dma_contexts: u32,
    pub num_xma_contexts: u32,
    pub num_pcm_contexts: u32,
    pub src_context_array: usize,
    pub eq_comp_context_array: usize,
    pub filt_vol_context_array: usize,
    pub dma_context_array: usize,
    pub xma_context_array: usize,
    pub pcm_context_array: usize,
    pub apu_src_context_array: u32,
    pub apu_eq_comp_context_array: u32,
    pub apu_filt_vol_context_array: u32,
    pub apu_dma_context_array: u32,
    pub apu_xma_context_array: u32,
    pub apu_pcm_context_array: u32,
}

pub unsafe extern "system" fn apu_create_heap(_cached_bytes: u32, _non_cached_bytes: u32) -> HResult {
    let g = heap().lock().unwrap();
    if g.base == 0 { E_OUTOFMEMORY } else { S_OK }
}

pub unsafe extern "system" fn apu_alloc(
    va_out: *mut *mut c_void,
    apu_addr_opt: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> HResult {
    if va_out.is_null() {
        return E_POINTER;
    }
    let mut g = heap().lock().unwrap();
    match g.alloc(size as usize, align as usize) {
        Some((va, apu)) => {
            unsafe {
                *va_out = va as *mut c_void;
                if !apu_addr_opt.is_null() {
                    *apu_addr_opt = apu;
                }
            }
            S_OK
        }
        None => {
            unsafe { *va_out = std::ptr::null_mut() };
            E_OUTOFMEMORY
        }
    }
}

pub unsafe extern "system" fn apu_free(_va: *mut c_void) {}

pub unsafe extern "system" fn apu_map_virtual_address(va: *const c_void) -> u32 {
    heap().lock().unwrap().map_va_to_apu(va as usize)
}

pub unsafe extern "system" fn apu_map_apu_address(apu_addr: u32) -> *mut c_void {
    heap().lock().unwrap().map_apu_to_va(apu_addr) as *mut c_void
}

pub unsafe extern "system" fn apu_is_virtual_address_valid(va: *const c_void, align: u32) -> i32 {
    if heap().lock().unwrap().is_valid_va(va as usize, align as usize) {
        1
    } else {
        0
    }
}

pub unsafe extern "system" fn acphal_allocate_shape_contexts(inout: *mut ShapeContexts) -> HResult {
    if inout.is_null() {
        return E_POINTER;
    }
    let mut g = heap().lock().unwrap();
    if g.shape_allocated {
        return E_INVALIDARG;
    }
    // Element sizes: SRC 32, EQCOMP 160, FILTVOL 32, DMA 16, XMA 64, PCM 32.
    let counts = unsafe {
        [
            (*inout).num_src_contexts,
            (*inout).num_eq_comp_contexts,
            (*inout).num_filt_vol_contexts,
            (*inout).num_dma_contexts,
            (*inout).num_xma_contexts,
            (*inout).num_pcm_contexts,
        ]
    };
    const ELEM_SIZES: [usize; 6] = [32, 160, 32, 16, 64, 32];
    let mut ptrs = [0usize; 6];
    let mut apus = [0u32; 6];
    for i in 0..6 {
        if counts[i] > 0 {
            let bytes = (counts[i] as usize).saturating_mul(ELEM_SIZES[i]);
            let Some((va, apu)) = g.alloc(bytes, 64) else {
                return E_OUTOFMEMORY;
            };
            ptrs[i] = va;
            apus[i] = apu;
        }
    }
    g.shape_allocated = true;
    unsafe {
        (*inout).src_context_array = ptrs[0];
        (*inout).eq_comp_context_array = ptrs[1];
        (*inout).filt_vol_context_array = ptrs[2];
        (*inout).dma_context_array = ptrs[3];
        (*inout).xma_context_array = ptrs[4];
        (*inout).pcm_context_array = ptrs[5];
        (*inout).apu_src_context_array = apus[0];
        (*inout).apu_eq_comp_context_array = apus[1];
        (*inout).apu_filt_vol_context_array = apus[2];
        (*inout).apu_dma_context_array = apus[3];
        (*inout).apu_xma_context_array = apus[4];
        (*inout).apu_pcm_context_array = apus[5];
    }
    S_OK
}

pub unsafe extern "system" fn acphal_release_shape_contexts() -> HResult {
    heap().lock().unwrap().shape_allocated = false;
    S_OK
}

// ---------------------------------------------------------------------------------------------
// IAcpHal (6-slot non-IUnknown vtable)
// ---------------------------------------------------------------------------------------------

#[repr(C)]
struct IAcpHalVtbl {
    connect: unsafe extern "system" fn(*mut c_void, u32, u32) -> HResult,
    disconnect: unsafe extern "system" fn(*mut c_void) -> HResult,
    submit_command:
        unsafe extern "system" fn(*mut c_void, u32, u64, u32, *const c_void, u32) -> HResult,
    pop_message: unsafe extern "system" fn(*mut c_void, *mut c_void) -> u8,
    get_num_messages: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void),
}

unsafe extern "system" fn acp_connect(_this: *mut c_void, _cmds: u32, _msgs: u32) -> HResult {
    S_OK
}
unsafe extern "system" fn acp_disconnect(_this: *mut c_void) -> HResult {
    S_OK
}
unsafe extern "system" fn acp_submit_command(
    _this: *mut c_void,
    _cmd_type: u32,
    _cmd_id: u64,
    _audio_frame: u32,
    _data: *const c_void,
    _notify: u32,
) -> HResult {
    S_OK
}
unsafe extern "system" fn acp_pop_message(_this: *mut c_void, _out: *mut c_void) -> u8 {
    0 // false
}
unsafe extern "system" fn acp_get_num_messages(_this: *mut c_void) -> u32 {
    0
}
unsafe extern "system" fn acp_release(_this: *mut c_void) {}

static ACP_HAL_VTBL: IAcpHalVtbl = IAcpHalVtbl {
    connect: acp_connect,
    disconnect: acp_disconnect,
    submit_command: acp_submit_command,
    pop_message: acp_pop_message,
    get_num_messages: acp_get_num_messages,
    release: acp_release,
};

#[repr(C)]
struct NullAcpHalObj {
    vtbl: *const IAcpHalVtbl,
}

unsafe impl Sync for NullAcpHalObj {}

static NULL_ACP_HAL: NullAcpHalObj = NullAcpHalObj {
    vtbl: &ACP_HAL_VTBL as *const IAcpHalVtbl,
};

pub unsafe extern "system" fn acphal_create(out: *mut *mut c_void) -> HResult {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = (&NULL_ACP_HAL as *const NullAcpHalObj) as *mut c_void };
    S_OK
}

// ---------------------------------------------------------------------------------------------
// XApu (xapu.dll)
// ---------------------------------------------------------------------------------------------

#[repr(C)]
pub struct XApuConnectOut {
    pub base_data: *mut c_void,
    pub result_ready_event: *mut c_void,
}

pub unsafe extern "system" fn xapu_connect(
    in_params: *const u32,
    out_params: *mut XApuConnectOut,
    out_handle: *mut *mut c_void,
) -> HResult {
    // Field at +0x0C in the title's XApuConnect input struct is baseDataSize (0x104000).
    let requested = if !in_params.is_null() {
        unsafe { *in_params.add(3) as usize }
    } else {
        0
    };
    let alloc_bytes = if (4096..=64 * 1024 * 1024).contains(&requested) {
        requested
    } else {
        DEFAULT_XAPU_BASE_DATA_BYTES
    };
    let mut g = heap().lock().unwrap();
    let Some((va, _)) = g.alloc(alloc_bytes, 64) else {
        return E_OUTOFMEMORY;
    };
    if !out_params.is_null() {
        let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        unsafe {
            (*out_params).base_data = va as *mut c_void;
            (*out_params).result_ready_event = ev;
        }
    }
    if !out_handle.is_null() {
        unsafe { *out_handle = 0x4150_5501usize as *mut c_void };
    }
    S_OK
}

pub unsafe extern "system" fn xapu_disconnect(_handle: *mut c_void) -> HResult {
    S_OK
}

pub unsafe extern "system" fn xapu_enqueue_command(
    _handle: *mut c_void,
    _cmd: *const c_void,
) -> HResult {
    S_OK
}

pub unsafe extern "system" fn xapu_get_result_count(_handle: *mut c_void) -> u32 {
    0
}

pub unsafe extern "system" fn xapu_dequeue_result(
    _handle: *mut c_void,
    _out: *mut c_void,
) -> HResult {
    1 // S_FALSE (no result available)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_contexts_and_apu_heap_roundtrip() {
        assert_eq!(std::mem::size_of::<ShapeContexts>(), 0x60);
        unsafe {
            assert_eq!(apu_create_heap(16 << 20, 4 << 20), S_OK);
            let _ = acphal_release_shape_contexts();
            let mut ctx: ShapeContexts = std::mem::zeroed();
            ctx.num_xma_contexts = 350;
            assert_eq!(acphal_allocate_shape_contexts(&mut ctx), S_OK);
            let xma_ptr = { ctx.xma_context_array };
            let xma_apu = { ctx.apu_xma_context_array };
            assert_ne!(xma_ptr, 0);
            assert_ne!(xma_apu, 0);
            assert_eq!(apu_map_virtual_address(xma_ptr as *const c_void), xma_apu);
            assert_eq!(apu_map_apu_address(xma_apu) as usize, xma_ptr);
            assert_eq!(apu_is_virtual_address_valid(xma_ptr as *const c_void, 64), 1);

            let mut va: *mut c_void = std::ptr::null_mut();
            let mut apu = 0u32;
            assert_eq!(apu_alloc(&mut va, &mut apu, 0x222e00, 0x800, 2), S_OK);
            assert!(!va.is_null());
            assert_eq!((va as usize) % 0x800, 0);
            assert_ne!(apu, 0);

            let mut hal: *mut c_void = std::ptr::null_mut();
            assert_eq!(acphal_create(&mut hal), S_OK);
            assert!(!hal.is_null());
            let vtbl = *(hal as *const *const IAcpHalVtbl);
            assert_eq!(((*vtbl).connect)(hal, 0x1000, 0x1000), S_OK);
            assert_eq!(((*vtbl).get_num_messages)(hal), 0);
            assert_eq!(((*vtbl).pop_message)(hal, std::ptr::null_mut()), 0);

            let in_p = [1u32, 0x100, 2, 0x104000];
            let mut out_p = XApuConnectOut {
                base_data: std::ptr::null_mut(),
                result_ready_event: std::ptr::null_mut(),
            };
            let mut handle: *mut c_void = std::ptr::null_mut();
            assert_eq!(xapu_connect(in_p.as_ptr(), &mut out_p, &mut handle), S_OK);
            assert!(!out_p.base_data.is_null());
            assert!(!handle.is_null());
            assert_eq!(acphal_release_shape_contexts(), S_OK);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// chad.dll XDsp* (m6 p3a3)
// ---------------------------------------------------------------------------------------------
//
// Measured call shape (title code): `XDspConnectWithMaximumStreamLimit(ptr, u32, u32, 0x80, 1,
// &out_handle)`. The earlier `stub_return_ok` left `out_handle` untouched (0); the title's DSP
// command ring later dereferenced a null connection field after `XDspSubmitCommand` (AV at
// `image+0x4e5ad4d`, m6 p3a3 runs d3..d5). Connect now hands out a distinct, zero-filled,
// 64 KiB-aligned block per connection as the handle; nothing ever completes on it (no DSP).

const XDSP_HANDLE_BYTES: usize = 64 * 1024;
static XDSP_CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn xdsp_log(what: std::fmt::Arguments) {
    let n = XDSP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 48 {
        eprintln!("[hamlet-hle] {what}");
    }
}

pub unsafe extern "system" fn xdsp_connect_with_maximum_stream_limit(
    a: usize,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    out: *mut u64,
) -> HResult {
    let block = unsafe { VirtualAlloc(std::ptr::null(), XDSP_HANDLE_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    if !block.is_null() {
        xdsp_blocks().lock().unwrap().connections.insert(block as usize);
        if !out.is_null() {
            unsafe { out.write_unaligned(block as u64) };
        }
    }
    xdsp_log(format_args!("XDspConnectWithMaximumStreamLimit({a:#x}, {b:#x}, {c:#x}, {d:#x}, {e:#x}, {out:p}) -> handle {block:p}"));
    if block.is_null() { E_OUTOFMEMORY } else { S_OK }
}

/// Measured (m6 p3a3 `d6`): `XDspActivate(connection, desc, &status_ptr, &activation)`; the
/// title keeps both outputs in its DSP command ring and, after a submit, compares
/// `status_ptr[+4]` with the submitted command id (`[+0xc]` = error). The status block is
/// zero-filled and never updated (no DSP runs), so every command stays "not complete" and the
/// title takes its own not-complete path.
pub unsafe extern "system" fn xdsp_activate(a: usize, b: usize, status_out: *mut u64, activation_out: *mut u64) -> HResult {
    let status = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    let activation = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    if status.is_null() || activation.is_null() {
        // Release whichever block did succeed.
        for p in [status, activation] {
            if !p.is_null() {
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            }
        }
        return E_OUTOFMEMORY;
    }
    xdsp_blocks().lock().unwrap().activations.insert(activation as usize, status as usize);
    if !status_out.is_null() {
        unsafe { status_out.write_unaligned(status as u64) };
    }
    if !activation_out.is_null() {
        unsafe { activation_out.write_unaligned(activation as u64) };
    }
    xdsp_log(format_args!("XDspActivate({a:#x}, {b:#x}, {status_out:p}, {activation_out:p}) -> status {status:p} activation {activation:p}"));
    S_OK
}

/// `XDspDeactivate(connection, activation)`: releases the activation block and its status block
/// (only blocks `xdsp_activate` handed out; anything else is left alone).
pub unsafe extern "system" fn xdsp_deactivate(a: usize, b: usize) -> HResult {
    let status = xdsp_blocks().lock().unwrap().activations.remove(&b);
    if let Some(status) = status {
        unsafe {
            VirtualFree(b as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(status as *mut c_void, 0, MEM_RELEASE);
        }
    }
    xdsp_log(format_args!("XDspDeactivate({a:#x}, {b:#x}) released={}", status.is_some()));
    S_OK
}

/// `XDspDisconnect(connection)`: releases the connection block `xdsp_connect…` handed out.
pub unsafe extern "system" fn xdsp_disconnect(a: usize) -> HResult {
    let ours = xdsp_blocks().lock().unwrap().connections.remove(&a);
    if ours {
        unsafe { VirtualFree(a as *mut c_void, 0, MEM_RELEASE) };
    }
    xdsp_log(format_args!("XDspDisconnect({a:#x}) released={ours}"));
    S_OK
}

/// Blocks handed out by the XDsp HLE, so deactivate / disconnect free only their own.
#[derive(Default)]
struct XdspBlocks {
    connections: std::collections::HashSet<usize>,
    /// activation block -> status block
    activations: std::collections::HashMap<usize, usize>,
}

fn xdsp_blocks() -> &'static Mutex<XdspBlocks> {
    static B: OnceLock<Mutex<XdspBlocks>> = OnceLock::new();
    B.get_or_init(Default::default)
}

/// `XDspSubmitCommand(activation, command, &id)`: hands out a non-zero id per call (the status
/// block's completion word stays 0, so it never matches).
pub unsafe extern "system" fn xdsp_submit_command(a: usize, b: usize, id_out: *mut u32) -> HResult {
    static NEXT_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed).max(1);
    if !id_out.is_null() {
        unsafe { id_out.write_unaligned(id) };
    }
    xdsp_log(format_args!("XDspSubmitCommand({a:#x}, {b:#x}, {id_out:p}) -> id {id}"));
    S_OK
}
