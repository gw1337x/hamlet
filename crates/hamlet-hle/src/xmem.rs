use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    MapViewOfFileEx, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLastError() -> u32;
    fn SetLastError(code: u32);
    fn ReadFile(
        file: HANDLE,
        buf: *mut c_void,
        bytes_to_read: u32,
        bytes_read: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
    fn ReadFileEx(
        file: HANDLE,
        buf: *mut c_void,
        bytes_to_read: u32,
        overlapped: *mut c_void,
        completion_routine: *const c_void,
    ) -> i32;
    fn ReadFileScatter(
        file: HANDLE,
        segment_array: *const u64,
        bytes_to_read: u32,
        reserved: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
    fn DeviceIoControl(
        device: HANDLE,
        io_control_code: u32,
        in_buf: *const c_void,
        in_buf_size: u32,
        out_buf: *mut c_void,
        out_buf_size: u32,
        bytes_returned: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
    fn GetOverlappedResult(
        file: HANDLE,
        overlapped: *const c_void,
        bytes_transferred: *mut u32,
        wait: i32,
    ) -> i32;
    fn GetOverlappedResultEx(
        file: HANDLE,
        overlapped: *const c_void,
        bytes_transferred: *mut u32,
        milliseconds: u32,
        alertable: i32,
    ) -> i32;
    fn GetQueuedCompletionStatus(
        completion_port: HANDLE,
        bytes_transferred: *mut u32,
        completion_key: *mut usize,
        overlapped: *mut *mut c_void,
        milliseconds: u32,
    ) -> i32;
    fn GetQueuedCompletionStatusEx(
        completion_port: HANDLE,
        completion_port_entries: *mut OverlappedEntry,
        count: u32,
        num_entries_removed: *mut u32,
        milliseconds: u32,
        alertable: i32,
    ) -> i32;
}

#[repr(C)]
pub struct OverlappedEntry {
    pub completion_key: usize,
    pub overlapped: *mut c_void,
    pub internal: usize,
    pub bytes_transferred: u32,
}

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

/// First-priority Vectored Exception Handler for M7-V1 Tier 3 section-view write tracking and
/// Ticket 05 `VramGpuDirty` GPU→CPU readbacks (Deadlock Rule #4).
///
/// Tier 3 write faults (`PROT_MODE_TIER3_RO`) are strictly lock-free and zero-allocation;
/// `PROT_MODE_GPU_NOACCESS` delegates to the dedicated GPU→CPU readback path without ever
/// acquiring `TIER3_PROTECT_LOCK`, the XMem mutex, `GuestAliasSpace`, or the presenter mutex.
pub unsafe extern "system" fn mirror_veh_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { (*info).ExceptionRecord };
    if rec.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let code = unsafe { (*rec).ExceptionCode as u32 };
    if code != EXCEPTION_ACCESS_VIOLATION {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let nparams = unsafe { (*rec).NumberParameters };
    if nparams < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let access_kind = unsafe { (*rec).ExceptionInformation[0] };
    if access_kind != 0 && access_kind != 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_addr = unsafe { (*rec).ExceptionInformation[1] };
    let is_write = access_kind == 1;
    if hamlet_d3d12x::mirror_sync::handle_access_violation_lockfree(fault_addr, is_write) {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// RAII guard for the first-priority lock-free M7-V1 VEH.
pub struct MirrorVehGuard(*mut c_void);

impl Drop for MirrorVehGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { RemoveVectoredExceptionHandler(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// Install [`mirror_veh_handler`] at the front (`First = 1`) of the Windows VEH chain, ahead of
/// `hamlet_veh_handler`.
pub fn install_mirror_veh() -> MirrorVehGuard {
    let h = unsafe { AddVectoredExceptionHandler(1, Some(mirror_veh_handler)) };
    MirrorVehGuard(h)
}

/// Guarded Win32 `ReadFile` thunk: pins / unprotects any overlapping Tier 3 or `VramGpuDirty`
/// title section views across the kernel call so `ReadFile` never races `VirtualProtect(PAGE_READONLY)`
/// or fails with `ERROR_NOACCESS`, and preserves `GetLastError()`.
pub unsafe extern "system" fn hook_read_file(
    file: HANDLE,
    buf: *mut c_void,
    bytes_to_read: u32,
    bytes_read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_NOACCESS: u32 = 998;
    static NOACCESS_LOGS: AtomicU64 = AtomicU64::new(0);
    let is_ov = !overlapped.is_null();
    // Start with a synchronous `io_pin_count` pin; for overlapped calls, pre-register in
    // `PENDING_OVERLAPPED_IO` BEFORE calling `ReadFile` (eliminating the IOCP completion race)
    // and immediately retire the entry if `ReadFile` completes synchronously or fails.
    let mut guard = (!buf.is_null() && bytes_to_read > 0).then(|| {
        hamlet_d3d12x::mirror_sync::begin_kernel_write_target(buf as usize, bytes_to_read as usize)
    });
    if let Some(ref mut g) = guard
        && is_ov
    {
        g.arm_overlapped_before_syscall(overlapped as usize);
    }
    let ok = unsafe { ReadFile(file, buf, bytes_to_read, bytes_read, overlapped) };
    let last_err = unsafe { GetLastError() };
    if ok == 0 && last_err == ERROR_NOACCESS {
        let n = NOACCESS_LOGS.fetch_add(1, Ordering::Relaxed);
        if n < 32 {
            eprintln!(
                "[hamlet-hle] WARNING: ReadFile ERROR_NOACCESS buf={buf:#p} len={bytes_to_read} overlapped={is_ov}"
            );
        }
    }
    if is_ov {
        if ok == 0 && last_err == ERROR_IO_PENDING {
            hamlet_d3d12x::mirror_sync::confirm_overlapped_pending(overlapped as usize);
        } else {
            hamlet_d3d12x::mirror_sync::complete_overlapped_io(overlapped as usize);
        }
    }
    if let Some(g) = guard {
        let written = if ok != 0 {
            if !bytes_read.is_null() {
                unsafe { (*bytes_read) as usize }
            } else {
                bytes_to_read as usize
            }
        } else if is_ov && last_err == ERROR_IO_PENDING {
            bytes_to_read as usize
        } else {
            0
        };
        g.finish(written);
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `ReadFileEx` thunk preventing `ERROR_NOACCESS` on write-protected section views
/// and preserving `GetLastError()`.
pub unsafe extern "system" fn hook_read_file_ex(
    file: HANDLE,
    buf: *mut c_void,
    bytes_to_read: u32,
    overlapped: *mut c_void,
    completion_routine: *const c_void,
) -> i32 {
    const ERROR_NOACCESS: u32 = 998;
    static NOACCESS_LOGS: AtomicU64 = AtomicU64::new(0);
    let mut guard = (!buf.is_null() && bytes_to_read > 0).then(|| {
        hamlet_d3d12x::mirror_sync::begin_kernel_write_target(buf as usize, bytes_to_read as usize)
    });
    if let Some(ref mut g) = guard
        && !overlapped.is_null()
    {
        g.arm_overlapped_before_syscall(overlapped as usize);
    }
    let ok = unsafe { ReadFileEx(file, buf, bytes_to_read, overlapped, completion_routine) };
    let last_err = unsafe { GetLastError() };
    if ok == 0 && last_err == ERROR_NOACCESS {
        let n = NOACCESS_LOGS.fetch_add(1, Ordering::Relaxed);
        if n < 32 {
            eprintln!("[hamlet-hle] WARNING: ReadFileEx ERROR_NOACCESS buf={buf:#p} len={bytes_to_read}");
        }
    }
    if !overlapped.is_null() {
        if ok != 0 {
            hamlet_d3d12x::mirror_sync::confirm_overlapped_pending(overlapped as usize);
        } else {
            hamlet_d3d12x::mirror_sync::complete_overlapped_io(overlapped as usize);
        }
    }
    if let Some(g) = guard {
        let written = if ok != 0 { bytes_to_read as usize } else { 0 };
        g.finish(written);
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `ReadFileScatter` thunk preventing `ERROR_NOACCESS` on write-protected section
/// views and preserving `GetLastError()`.
pub unsafe extern "system" fn hook_read_file_scatter(
    file: HANDLE,
    segment_array: *const u64,
    bytes_to_read: u32,
    reserved: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_NOACCESS: u32 = 998;
    const SYSTEM_PAGE_SIZE: usize = 4096;
    static NOACCESS_LOGS: AtomicU64 = AtomicU64::new(0);
    let mut guards = Vec::new();
    if !segment_array.is_null() && bytes_to_read > 0 {
        let seg_count = (bytes_to_read as usize).div_ceil(SYSTEM_PAGE_SIZE);
        for i in 0..seg_count {
            let seg_va = unsafe { *segment_array.add(i) } as usize;
            if seg_va == 0 {
                break;
            }
            guards.push(hamlet_d3d12x::mirror_sync::begin_kernel_write_target(
                seg_va,
                SYSTEM_PAGE_SIZE,
            ));
        }
    }
    if !overlapped.is_null() && !guards.is_empty() {
        hamlet_d3d12x::mirror_sync::KernelIoGuard::arm_slice_overlapped_before_syscall(
            &mut guards,
            overlapped as usize,
        );
    }
    let ok = unsafe { ReadFileScatter(file, segment_array, bytes_to_read, reserved, overlapped) };
    let last_err = unsafe { GetLastError() };
    if ok == 0 && last_err == ERROR_NOACCESS {
        let n = NOACCESS_LOGS.fetch_add(1, Ordering::Relaxed);
        if n < 32 {
            eprintln!(
                "[hamlet-hle] WARNING: ReadFileScatter ERROR_NOACCESS segments={segment_array:#p} len={bytes_to_read}"
            );
        }
    }
    if !overlapped.is_null() {
        if ok == 0 && last_err == ERROR_IO_PENDING {
            hamlet_d3d12x::mirror_sync::confirm_overlapped_pending(overlapped as usize);
        } else {
            hamlet_d3d12x::mirror_sync::complete_overlapped_io(overlapped as usize);
        }
    }
    let written_per_seg = if ok != 0 || last_err == ERROR_IO_PENDING {
        SYSTEM_PAGE_SIZE
    } else {
        0
    };
    for g in guards {
        g.finish(written_per_seg);
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `DeviceIoControl` thunk preventing `ERROR_NOACCESS` on write-protected output
/// buffers and preserving `GetLastError()`.
pub unsafe extern "system" fn hook_device_io_control(
    device: HANDLE,
    io_control_code: u32,
    in_buf: *const c_void,
    in_buf_size: u32,
    out_buf: *mut c_void,
    out_buf_size: u32,
    bytes_returned: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_NOACCESS: u32 = 998;
    static NOACCESS_LOGS: AtomicU64 = AtomicU64::new(0);
    let is_ov = !overlapped.is_null();
    let mut guard = (!out_buf.is_null() && out_buf_size > 0).then(|| {
        hamlet_d3d12x::mirror_sync::begin_kernel_write_target(out_buf as usize, out_buf_size as usize)
    });
    if let Some(ref mut g) = guard
        && is_ov
    {
        g.arm_overlapped_before_syscall(overlapped as usize);
    }
    let ok = unsafe {
        DeviceIoControl(
            device,
            io_control_code,
            in_buf,
            in_buf_size,
            out_buf,
            out_buf_size,
            bytes_returned,
            overlapped,
        )
    };
    let last_err = unsafe { GetLastError() };
    if ok == 0 && last_err == ERROR_NOACCESS {
        let n = NOACCESS_LOGS.fetch_add(1, Ordering::Relaxed);
        if n < 32 {
            eprintln!(
                "[hamlet-hle] WARNING: DeviceIoControl ERROR_NOACCESS out_buf={out_buf:#p} len={out_buf_size} overlapped={is_ov}"
            );
        }
    }
    if is_ov {
        if ok == 0 && last_err == ERROR_IO_PENDING {
            hamlet_d3d12x::mirror_sync::confirm_overlapped_pending(overlapped as usize);
        } else {
            hamlet_d3d12x::mirror_sync::complete_overlapped_io(overlapped as usize);
        }
    }
    if let Some(g) = guard {
        let written = if ok != 0 {
            if !bytes_returned.is_null() {
                unsafe { (*bytes_returned) as usize }
            } else {
                out_buf_size as usize
            }
        } else if is_ov && last_err == ERROR_IO_PENDING {
            out_buf_size as usize
        } else {
            0
        };
        g.finish(written);
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `GetOverlappedResult` thunk: releases pending overlapped I/O pins when an async
/// IRP completes so Tier 3 pages can re-arm `PAGE_READONLY` cleanly.
pub unsafe extern "system" fn hook_get_overlapped_result(
    file: HANDLE,
    overlapped: *const c_void,
    bytes_transferred: *mut u32,
    wait: i32,
) -> i32 {
    const ERROR_IO_INCOMPLETE: u32 = 996;
    const ERROR_IO_PENDING: u32 = 997;
    let ok = unsafe { GetOverlappedResult(file, overlapped, bytes_transferred, wait) };
    let last_err = unsafe { GetLastError() };
    if !overlapped.is_null() && (ok != 0 || (last_err != ERROR_IO_INCOMPLETE && last_err != ERROR_IO_PENDING)) {
        hamlet_d3d12x::mirror_sync::complete_overlapped_io(overlapped as usize);
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `GetOverlappedResultEx` thunk.
pub unsafe extern "system" fn hook_get_overlapped_result_ex(
    file: HANDLE,
    overlapped: *const c_void,
    bytes_transferred: *mut u32,
    milliseconds: u32,
    alertable: i32,
) -> i32 {
    const WAIT_IO_COMPLETION: u32 = 192;
    const WAIT_TIMEOUT: u32 = 258;
    const ERROR_IO_INCOMPLETE: u32 = 996;
    const ERROR_IO_PENDING: u32 = 997;
    let ok = unsafe { GetOverlappedResultEx(file, overlapped, bytes_transferred, milliseconds, alertable) };
    let last_err = unsafe { GetLastError() };
    if !overlapped.is_null()
        && (ok != 0
            || (last_err != ERROR_IO_INCOMPLETE
                && last_err != ERROR_IO_PENDING
                && last_err != WAIT_TIMEOUT
                && last_err != WAIT_IO_COMPLETION))
    {
        hamlet_d3d12x::mirror_sync::complete_overlapped_io(overlapped as usize);
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `GetQueuedCompletionStatus` thunk.
pub unsafe extern "system" fn hook_get_queued_completion_status(
    completion_port: HANDLE,
    bytes_transferred: *mut u32,
    completion_key: *mut usize,
    overlapped: *mut *mut c_void,
    milliseconds: u32,
) -> i32 {
    let ok = unsafe {
        GetQueuedCompletionStatus(
            completion_port,
            bytes_transferred,
            completion_key,
            overlapped,
            milliseconds,
        )
    };
    let last_err = unsafe { GetLastError() };
    if !overlapped.is_null() {
        let ov = unsafe { *overlapped };
        if !ov.is_null() {
            hamlet_d3d12x::mirror_sync::complete_overlapped_io(ov as usize);
        }
    }
    unsafe { SetLastError(last_err) };
    ok
}

/// Guarded Win32 `GetQueuedCompletionStatusEx` thunk.
pub unsafe extern "system" fn hook_get_queued_completion_status_ex(
    completion_port: HANDLE,
    entries: *mut OverlappedEntry,
    count: u32,
    num_entries_removed: *mut u32,
    milliseconds: u32,
    alertable: i32,
) -> i32 {
    let ok = unsafe {
        GetQueuedCompletionStatusEx(
            completion_port,
            entries,
            count,
            num_entries_removed,
            milliseconds,
            alertable,
        )
    };
    let last_err = unsafe { GetLastError() };
    if ok != 0 && !entries.is_null() && !num_entries_removed.is_null() {
        let n = (unsafe { *num_entries_removed } as usize).min(count as usize);
        for i in 0..n {
            let ov = unsafe { (*entries.add(i)).overlapped };
            if !ov.is_null() {
                hamlet_d3d12x::mirror_sync::complete_overlapped_io(ov as usize);
            }
        }
    }
    unsafe { SetLastError(last_err) };
    ok
}

const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
/// `VirtualFree` / `UnmapViewOfFile2` flag: keep the range as a placeholder (with
/// `MEM_RELEASE` on a placeholder: split it).
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
/// `VirtualFree` flag: merge neighbouring placeholders.
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
/// Console `MEM_PHYSICAL`: the range only ever holds pages mapped with `XMemMapPhysicalPages*`.
const MEM_PHYSICAL: u32 = 0x0040_0000;
/// Low `XMemFlags` bits: 1 = CPU-only memory, 3 = graphics memory.
const XMEM_KIND_MASK: u64 = 0x3;
const XMEM_KIND_CPU: u64 = 0x1;

type FnUnmapViewOfFile2 = unsafe extern "system" fn(HANDLE, *const c_void, u32) -> i32;

fn unmap_view_of_file2_fn() -> Option<FnUnmapViewOfFile2> {
    static F: OnceLock<Option<FnUnmapViewOfFile2>> = OnceLock::new();
    *F.get_or_init(|| unsafe {
        let h = LoadLibraryA(b"kernelbase.dll\0".as_ptr());
        GetProcAddress(h, b"UnmapViewOfFile2\0".as_ptr()).map(|p| std::mem::transmute::<_, FnUnmapViewOfFile2>(p))
    })
}

/// The pseudo handle of this process (`GetCurrentProcess()`).
fn current_process() -> HANDLE {
    usize::MAX as HANDLE
}

/// `false` with `HAMLET_XMEM_VIEWS=0`: every mapping into a reservation is an anonymous copy,
/// as before milestone 6 phase 2D (A/B switch).
fn views_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_XMEM_VIEWS").map_or(true, |v| v != "0"))
}

/// `false` with `HAMLET_XMEM_GFX_VIEWS=0`: only CPU-only `MEM_PHYSICAL` reservations are kept as
/// placeholders, as in milestone 6 phase 2D (graphics ones and the title's own placeholder
/// pieces then take anonymous copies). A/B switch for phase 2E.
fn gfx_views_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_XMEM_GFX_VIEWS").map_or(true, |v| v != "0"))
}

/// `true` when `[addr, addr + len)` is exactly one free placeholder (what the title gets back
/// from its own `VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` splits).
fn is_exact_placeholder(addr: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(addr as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && mbi.AllocationBase as usize == addr && mbi.State == MEM_RESERVE && mbi.RegionSize == len
}

/// Unmap every view of `r` (keeping its placeholders) and merge the pieces back into one
/// placeholder `[base, base + r.len)`. `false` if the OS refused a step.
fn collapse_reservation(base: usize, r: &PhysReservation) -> bool {
    let mut ok = true;
    for (&start, &(bytes, e)) in &r.extents {
        if let Extent::View { .. } = e {
            hamlet_d3d12x::mirror_sync::unregister_section_view(start, bytes);
            hamlet_d3d12x::sys::note_host_unmap(start as u64, bytes as u64);
            ok &= match unmap_view_of_file2_fn() {
                Some(unmap) => unsafe { unmap(current_process(), start as *const c_void, MEM_PRESERVE_PLACEHOLDER) != 0 },
                None => false,
            };
        }
    }
    if r.extents.len() > 1 {
        ok &= unsafe { VirtualFree(base as *mut c_void, r.len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) } != 0;
    }
    ok
}

type FnVirtualAlloc2 = unsafe extern "system" fn(
    HANDLE,
    *const c_void,
    usize,
    u32,
    u32,
    *mut c_void,
    u32,
) -> *mut c_void;

type FnMapViewOfFile3 = unsafe extern "system" fn(
    HANDLE,
    HANDLE,
    *mut c_void,
    u64,
    usize,
    u32,
    u32,
    *mut c_void,
    u32,
) -> *mut c_void;

fn virtual_alloc2_fn() -> Option<FnVirtualAlloc2> {
    static F: OnceLock<Option<FnVirtualAlloc2>> = OnceLock::new();
    *F.get_or_init(|| unsafe {
        let h = LoadLibraryA(b"kernelbase.dll\0".as_ptr());
        GetProcAddress(h, b"VirtualAlloc2\0".as_ptr()).map(|p| std::mem::transmute::<_, FnVirtualAlloc2>(p))
    })
}

fn map_view_of_file3_fn() -> Option<FnMapViewOfFile3> {
    static F: OnceLock<Option<FnMapViewOfFile3>> = OnceLock::new();
    *F.get_or_init(|| unsafe {
        let h = LoadLibraryA(b"kernelbase.dll\0".as_ptr());
        GetProcAddress(h, b"MapViewOfFile3\0".as_ptr())
            .map(|p| std::mem::transmute::<_, FnMapViewOfFile3>(p))
    })
}

/// Bytes in one console physical page.
pub const PHYSICAL_PAGE_BYTES: usize = 64 * 1024;

/// First page number `XMemAllocatePhysicalPages` hands out (0 is kept unused).
pub const FIRST_PAGE_NUMBER: u64 = 0x1000;

/// Distance between the numbers of two neighbouring 64 KiB pages. A console page number is the
/// number of the page's first 4 KiB frame, so 64 KiB pages are 16 apart and their low four bits
/// are zero. The title relies on that: it keeps `page >> 4` in 21-bit fields and passes
/// `field << 4` back to `XMemMapPhysicalPages*` and DirectStorage (measured in milestone 6
/// phase 2D: with consecutive numbers, 16 pages collapsed into one).
pub const PAGE_NUMBER_STEP: u64 = 16;

struct PhysicalPagePool {
    mapping: HANDLE,
    _page_count: usize,
    page_size: usize,
    /// Hamlet's own eagerly mapped whole-pool `PAGE_READWRITE` view of the section. Never
    /// write-protected and never `PAGE_NOACCESS`; writes through it show in every
    /// `MapViewOfFile*` alias of the same pages. Unmapped only after GPU epochs retire.
    cpu_view: usize,
    /// Lock-free per-pool O(1) atomic dirty bitmap shared with `hamlet_d3d12x::mirror_sync`.
    dirty: std::sync::Arc<hamlet_d3d12x::mirror_sync::PoolDirtyTracker>,
    /// One bit per page: set once DirectStorage wrote into the page through Hamlet's view.
    /// Only such pages are copied into later anonymous mappings.
    written: Vec<u64>,
}

impl PhysicalPagePool {
    fn is_written(&self, idx: usize) -> bool {
        self.written.get(idx / 64).is_some_and(|w| w & (1 << (idx % 64)) != 0)
    }
}

unsafe impl Send for PhysicalPagePool {}

/// What one extent of a [`PhysReservation`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Extent {
    /// A free placeholder (no access, as an unmapped console page).
    Free,
    /// A section view of consecutive pool pages starting at page number `page`.
    View { page: u64 },
}

/// A CPU-only `MEM_PHYSICAL` reservation kept as Win11 placeholders, so every page mapped into
/// it is a real section view: all mappings of a physical page share its bytes, as on the
/// console. `extents` tiles `[base, base + len)` exactly as the OS has it split:
/// start -> (bytes, content).
struct PhysReservation {
    len: usize,
    extents: BTreeMap<usize, (usize, Extent)>,
}

struct XMemState {
    /// Tracked `XMemAlloc` allocations: ptr -> (size, is_virtual_alloc)
    allocs: HashMap<usize, usize>,
    /// Tracked physical page allocations, keyed by the pool's first page number. Page numbers
    /// are console-shaped: 4 KiB frame numbers [`PAGE_NUMBER_STEP`] apart from
    /// [`FIRST_PAGE_NUMBER`], under 2^25 (the title keeps `page >> 4` in 21 bits).
    phys_pools: BTreeMap<u64, PhysicalPagePool>,
    /// Next never-used page number, and freed page-number ranges `(first, count)` for reuse.
    next_page_number: u64,
    free_page_numbers: Vec<(u64, u64)>,
    /// Mapped views created by `XMemMapPhysicalPages`: addr -> mapping view ptr
    mapped_views: HashMap<usize, usize>,
    /// Pages `XMemMapPhysicalPages` could not map as a section view and backed with plain
    /// committed memory instead: page handle -> the 64 KiB-aligned VAs holding its copy.
    /// Such copies do not alias, so page writes go to each of them as well.
    anon_aliases: HashMap<u64, Vec<usize>>,
    /// Reverse of `anon_aliases`: VA -> page handle (ordered, for range drops).
    anon_by_va: BTreeMap<usize, u64>,
    /// Placeholder-backed reservations by base address.
    reservations: BTreeMap<usize, PhysReservation>,
    total_allocated_bytes: AtomicU64,
    call_counts: HashMap<&'static str, u64>,
}

impl XMemState {
    fn new() -> Self {
        Self {
            allocs: HashMap::new(),
            phys_pools: BTreeMap::new(),
            next_page_number: FIRST_PAGE_NUMBER,
            free_page_numbers: Vec::new(),
            mapped_views: HashMap::new(),
            anon_aliases: HashMap::new(),
            anon_by_va: BTreeMap::new(),
            reservations: BTreeMap::new(),
            total_allocated_bytes: AtomicU64::new(0),
            call_counts: HashMap::new(),
        }
    }

    fn count(&mut self, name: &'static str) {
        self.count_n(name, 1);
    }

    fn count_n(&mut self, name: &'static str, n: u64) {
        *self.call_counts.entry(name).or_insert(0) += n;
    }

    /// Reserve the numbers of `pages` consecutive pages (first fit in freed ranges, else new
    /// ones). Returns the first; page `i` is `first + i * PAGE_NUMBER_STEP`.
    fn take_page_numbers(&mut self, pages: u64) -> u64 {
        let count = pages * PAGE_NUMBER_STEP;
        if let Some(i) = self.free_page_numbers.iter().position(|&(_, n)| n >= count) {
            let (first, n) = self.free_page_numbers[i];
            if n == count {
                self.free_page_numbers.remove(i);
            } else {
                self.free_page_numbers[i] = (first + count, n - count);
            }
            return first;
        }
        let first = self.next_page_number;
        self.next_page_number += count;
        first
    }

    /// The pool holding page number `page`: `(pool key, index in pool)`.
    fn locate(&self, page: u64) -> Option<(u64, usize)> {
        let (&first, pool) = self.phys_pools.range(..=page).next_back()?;
        if (page - first) % PAGE_NUMBER_STEP != 0 {
            return None;
        }
        let idx = ((page - first) / PAGE_NUMBER_STEP) as usize;
        (idx < pool._page_count).then_some((first, idx))
    }

    /// Forget anonymous page copies at `num_pages` pages from `base` (the VA is being remapped
    /// or unmapped). The copy's memory is left as it is, as before page tracking existed.
    fn drop_anon_range(&mut self, base: usize, num_pages: usize) {
        if self.anon_by_va.is_empty() {
            return;
        }
        for i in 0..num_pages {
            let va = base + i * PHYSICAL_PAGE_BYTES;
            if let Some(page) = self.anon_by_va.remove(&va) {
                if let Some(list) = self.anon_aliases.get_mut(&page) {
                    list.retain(|&v| v != va);
                    if list.is_empty() {
                        self.anon_aliases.remove(&page);
                    }
                }
            }
        }
    }

    /// Forget every anonymous page copy whose 64 KiB VA lies in `[base, base + len)`: that
    /// memory was freed or is a new reservation, so it no longer holds the page. Returns how
    /// many copies were dropped.
    fn drop_anon_bytes(&mut self, base: usize, len: usize) -> usize {
        if self.anon_by_va.is_empty() || len == 0 {
            return 0;
        }
        let vas: Vec<usize> = self.anon_by_va.range(base..base.saturating_add(len)).map(|(&v, _)| v).collect();
        // A/B switch `HAMLET_KEEP_STALE_ANON=1`: count, but keep the copies registered.
        static KEEP: OnceLock<bool> = OnceLock::new();
        if *KEEP.get_or_init(|| std::env::var("HAMLET_KEEP_STALE_ANON").is_ok_and(|v| v == "1")) {
            return vas.len();
        }
        for &va in &vas {
            if let Some(page) = self.anon_by_va.remove(&va)
                && let Some(list) = self.anon_aliases.get_mut(&page)
            {
                list.retain(|&v| v != va);
                if list.is_empty() {
                    self.anon_aliases.remove(&page);
                }
            }
        }
        vas.len()
    }

    /// Base of the placeholder reservation that contains all of `[va, va + len)`.
    fn reservation_of(&self, va: usize, len: usize) -> Option<usize> {
        let (&base, r) = self.reservations.range(..=va).next_back()?;
        (va.checked_add(len)? <= base + r.len).then_some(base)
    }

    /// Make `[va, va + len)` of reservation `rb` exactly one free placeholder: views in the
    /// range are unmapped, a view that reaches outside the range keeps its outside part (it is
    /// unmapped and mapped again around the cut), and placeholders are merged and split to fit.
    /// `false` if the OS refused a step (the extent table then no longer matches; counted).
    fn carve(&mut self, rb: usize, va: usize, len: usize) -> bool {
        let end = va + len;
        let hit: Vec<(usize, usize, Extent)> = {
            let Some(r) = self.reservations.get(&rb) else { return false };
            let Some((&first, _)) = r.extents.range(..=va).next_back() else { return false };
            r.extents.range(first..end).map(|(&s, &(l, e))| (s, l, e)).collect()
        };
        if hit.is_empty() {
            return false;
        }
        if hit.len() == 1 && hit[0] == (va, len, Extent::Free) {
            return true;
        }
        let (span_start, span_end) = (hit[0].0, hit[hit.len() - 1].0 + hit[hit.len() - 1].1);
        let mut ok = true;
        // Parts of cut views that stay mapped: (va, bytes, first page).
        let mut keep: Vec<(usize, usize, u64)> = Vec::new();
        for &(start, bytes, e) in &hit {
            let Extent::View { page } = e else { continue };
            hamlet_d3d12x::mirror_sync::unregister_section_view(start, bytes);
            hamlet_d3d12x::sys::note_host_unmap(start as u64, bytes as u64);
            ok &= match unmap_view_of_file2_fn() {
                Some(unmap) => unsafe { unmap(current_process(), start as *const c_void, MEM_PRESERVE_PLACEHOLDER) != 0 },
                None => false,
            };
            if start < va {
                keep.push((start, va - start, page));
            }
            if start + bytes > end {
                keep.push((end, start + bytes - end, page + ((end - start) / PHYSICAL_PAGE_BYTES) as u64 * PAGE_NUMBER_STEP));
            }
        }
        if !keep.is_empty() {
            self.count("XMemMapPhysicalPages(view-cut)");
        }
        if hit.len() > 1 {
            ok &= unsafe { VirtualFree(span_start as *mut c_void, span_end - span_start, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) } != 0;
        }
        if va > span_start {
            ok &= unsafe { VirtualFree(span_start as *mut c_void, va - span_start, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0;
        }
        if end < span_end {
            ok &= unsafe { VirtualFree(va as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0;
        }
        if let Some(r) = self.reservations.get_mut(&rb) {
            for &(start, _, _) in &hit {
                r.extents.remove(&start);
            }
            if va > span_start {
                r.extents.insert(span_start, (va - span_start, Extent::Free));
            }
            r.extents.insert(va, (len, Extent::Free));
            if end < span_end {
                r.extents.insert(end, (span_end - end, Extent::Free));
            }
        }
        for (start, bytes, page) in keep {
            ok &= self.map_view_at(rb, start, bytes, page);
        }
        if !ok {
            self.count("XMemMapPhysicalPages(placeholder-carve-failed)");
        }
        ok
    }

    /// Replace the free placeholder `[va, va + len)` of reservation `rb` with a section view of
    /// the consecutive pool pages starting at `page`.
    fn map_view_at(&mut self, rb: usize, va: usize, len: usize, page: u64) -> bool {
        let Some((pool_id, idx)) = self.locate(page) else { return false };
        let Some(pool) = self.phys_pools.get(&pool_id) else { return false };
        if idx * PHYSICAL_PAGE_BYTES + len > pool._page_count * pool.page_size {
            return false;
        }
        let Some(mv3) = map_view_of_file3_fn() else { return false };
        let p = unsafe {
            mv3(
                pool.mapping,
                current_process(),
                va as *mut c_void,
                (idx * PHYSICAL_PAGE_BYTES) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        if p as usize != va {
            return false;
        }
        if let Some(r) = self.reservations.get_mut(&rb) {
            r.extents.insert(va, (len, Extent::View { page }));
        }
        hamlet_d3d12x::mirror_sync::register_section_view(va, len, pool_id, idx);
        true
    }

    /// `XMemMapPhysicalPages` into placeholder reservation `rb`: each run of consecutive pool
    /// pages becomes one section view; a NULL array, a 0 entry or an unknown page unmaps.
    ///
    /// # Safety
    /// `pages` is NULL or holds `num_pages` entries.
    unsafe fn map_in_reservation(&mut self, rb: usize, base: usize, num_pages: usize, pages: *const usize) -> bool {
        let page_at = |i: usize| if pages.is_null() { 0 } else { (unsafe { *pages.add(i) }) as u64 };
        let mut all_ok = true;
        let mut i = 0;
        while i < num_pages {
            let page = page_at(i);
            let known = page != 0 && self.locate(page).is_some();
            let mut k = 1;
            if known {
                while i + k < num_pages && page_at(i + k) == page + k as u64 * PAGE_NUMBER_STEP && self.locate(page_at(i + k)).is_some_and(|(p, _)| Some(p) == self.locate(page).map(|l| l.0)) {
                    k += 1;
                }
            } else {
                if page != 0 {
                    self.count("XMemMapPhysicalPages(unknown-page)");
                }
                while i + k < num_pages && (page_at(i + k) == 0 || self.locate(page_at(i + k)).is_none()) {
                    k += 1;
                }
            }
            let va = base + i * PHYSICAL_PAGE_BYTES;
            let carved = self.carve(rb, va, k * PHYSICAL_PAGE_BYTES);
            if known {
                if carved && self.map_view_at(rb, va, k * PHYSICAL_PAGE_BYTES, page) {
                    self.count("XMemMapPhysicalPages(placeholder-view)");
                } else {
                    self.count("XMemMapPhysicalPages(placeholder-map-failed)");
                    all_ok = false;
                }
            } else {
                self.count("XMemMapPhysicalPages(placeholder-unmap)");
            }
            i += k;
        }
        all_ok
    }

    /// Host address of byte 0 of `page` in Hamlet's whole-pool view (mapped on first use).
    fn page_host_ptr(&mut self, page: u64) -> Option<*mut u8> {
        let (pool_id, idx) = self.locate(page)?;
        let pool = self.phys_pools.get_mut(&pool_id)?;
        if pool.page_size != PHYSICAL_PAGE_BYTES {
            return None;
        }
        if pool.cpu_view == 0 {
            let view = unsafe { MapViewOfFileEx(pool.mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0, std::ptr::null()) };
            if view.Value.is_null() {
                return None;
            }
            pool.cpu_view = view.Value as usize;
            let bytes = pool._page_count.saturating_mul(pool.page_size);
            hamlet_d3d12x::sys::register_xmem_cpu_view(pool.cpu_view, bytes);
        }
        Some((pool.cpu_view + idx * PHYSICAL_PAGE_BYTES) as *mut u8)
    }
}

use hamlet_d3d12x::services::{xtrace, xtrace_on};

/// The handles of a title page array as text for the call trace (runs folded).
unsafe fn trace_pages(pages: *const usize, n: usize) -> String {
    if pages.is_null() {
        return "null".to_string();
    }
    let v: Vec<u64> = (0..n).map(|i| unsafe { *pages.add(i) } as u64).collect();
    hamlet_d3d12x::services::page_runs_text(&v)
}

static XMEM_STATE: OnceLock<Mutex<XMemState>> = OnceLock::new();

fn state() -> &'static Mutex<XMemState> {
    XMEM_STATE.get_or_init(|| {
        // Start the shared diagnostic clock with the memory layer (boot).
        let _ = hamlet_d3d12x::services::diag_clock();
        Mutex::new(XMemState::new())
    })
}

pub fn xmem_stats_snapshot() -> (u64, HashMap<&'static str, u64>) {
    let Ok(g) = state().try_lock() else {
        return (0, HashMap::new());
    };
    (
        g.total_allocated_bytes.load(Ordering::Relaxed),
        g.call_counts.clone(),
    )
}

fn sanitize_win32_alloc_type(alloc_type: u32) -> u32 {
    // Whitelist only standard Win11 VirtualAlloc allocation flags, stripping all Xbox-only
    // page-size / graphics / title flags (MEM_LARGE_PAGES 0x2000_0000, MEM_4MB_PAGES,
    // MEM_PHYSICAL 0x0040_0000, MEM_GRAPHICS, MEM_TITLE, etc.).
    const WIN32_ALLOWED: u32 = MEM_COMMIT | MEM_RESERVE | 0x0010_0000 /* MEM_TOP_DOWN */ | 0x0008_0000 /* MEM_RESET */;
    let mut cleaned = alloc_type & WIN32_ALLOWED;
    if (cleaned & (MEM_RESERVE | MEM_COMMIT)) == 0 {
        cleaned |= MEM_RESERVE | MEM_COMMIT;
    }
    cleaned
}

fn sanitize_win32_protect(protect: u32) -> u32 {
    // Strip Xbox-only cache/GPU modifiers (PAGE_WRITECOMBINE / PAGE_GPU_COHERENT etc.)
    let base = protect & 0xFF;
    match base {
        PAGE_NOACCESS | PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE => base,
        0 => PAGE_READWRITE,
        _ => PAGE_READWRITE,
    }
}

/// Win32 `MEM_WRITE_WATCH`: zero-fault kernel 4 KiB dirty-page tracking for private allocations.
const MEM_WRITE_WATCH: u32 = hamlet_d3d12x::sys::MEM_WRITE_WATCH;

/// Allocate private Win32 memory, requesting `MEM_WRITE_WATCH` whenever `MEM_RESERVE` is set
/// (and falling back to plain `VirtualAlloc` if the OS declines `MEM_WRITE_WATCH`).
/// Never called for Win11 placeholders or `MEM_MAPPED` section views.
unsafe fn alloc_private_with_write_watch(
    addr: *const c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> (*mut c_void, bool) {
    let alloc_len = size.max(4096);
    if (alloc_type & MEM_RESERVE) != 0 {
        let p = unsafe { VirtualAlloc(addr, alloc_len, alloc_type | MEM_WRITE_WATCH, protect) };
        if !p.is_null() {
            return (p, true);
        }
    }
    let p = unsafe { VirtualAlloc(addr, alloc_len, alloc_type, protect) };
    (p, false)
}

pub unsafe extern "system" fn xmem_alloc(size: usize, _attrs: u64) -> *mut c_void {
    let alloc_size = size.max(64);
    let alloc_len = alloc_size.max(4096);
    let (ptr, watched) = unsafe {
        alloc_private_with_write_watch(
            std::ptr::null(),
            alloc_len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    xtrace(|| format!("XMemAlloc size={size:#x} attrs={_attrs:#x} -> {ptr:p}"));
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemAlloc");
    if !ptr.is_null() {
        if watched {
            hamlet_d3d12x::sys::register_write_watch_range(ptr as usize, alloc_len);
        }
        let dropped = g.drop_anon_bytes(ptr as usize, alloc_size);
        note_stale_anon(&mut g, "XMemAlloc", ptr as usize, alloc_size, dropped);
        g.allocs.insert(ptr as usize, alloc_size);
        g.total_allocated_bytes
            .fetch_add(alloc_size as u64, Ordering::Relaxed);
    }
    ptr
}

pub unsafe extern "system" fn xmem_free(ptr: *mut c_void, _attrs: u64) {
    xtrace(|| format!("XMemFree ptr={ptr:p} attrs={_attrs:#x}"));
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemFree");
    if ptr.is_null() {
        return;
    }
    if let Some(sz) = g.allocs.remove(&(ptr as usize)) {
        g.total_allocated_bytes
            .fetch_sub(sz as u64, Ordering::Relaxed);
        let dropped = g.drop_anon_bytes(ptr as usize, sz);
        note_stale_anon(&mut g, "XMemFree", ptr as usize, sz, dropped);
        hamlet_d3d12x::sys::unregister_write_watch_range(ptr as usize, sz.max(4096));
        hamlet_d3d12x::sys::note_host_unmap(ptr as u64, sz as u64);
    } else {
        let len = reservation_bytes(ptr as usize);
        hamlet_d3d12x::sys::unregister_write_watch_range(ptr as usize, len);
        if len > 0 {
            hamlet_d3d12x::sys::note_host_unmap(ptr as u64, len as u64);
        }
    }
    unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
}

/// Anonymous page copies dropped because their memory was freed or re-reserved (before this
/// existed they stayed registered, and DirectStorage page writes kept landing there).
static STALE_ANON_DROPS: AtomicU64 = AtomicU64::new(0);

pub fn stale_anon_drops() -> u64 {
    STALE_ANON_DROPS.load(Ordering::Relaxed)
}

fn note_stale_anon(g: &mut XMemState, site: &'static str, base: usize, len: usize, dropped: usize) {
    if dropped == 0 {
        return;
    }
    STALE_ANON_DROPS.fetch_add(dropped as u64, Ordering::Relaxed);
    g.count("anon-copy-dropped (memory freed / re-reserved)");
    static EV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    crate::callstats::event_limited(&EV, 32, || format!("{site} base={base:#x} len={len:#x} dropped {dropped} anonymous page copies"));
}

/// Bytes of the reservation that starts at `base` (the range `VirtualFree(MEM_RELEASE)` frees).
fn reservation_bytes(base: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut total = 0usize;
    loop {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery((base + total) as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        if n == 0 || mbi.AllocationBase as usize != base || mbi.RegionSize == 0 {
            return total;
        }
        total += mbi.RegionSize;
    }
}

/// `true` when `[base, base + bytes)` is exactly one plain reservation with nothing committed.
fn whole_plain_reservation(base: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(base as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && mbi.AllocationBase as usize == base && mbi.State == MEM_RESERVE && mbi.RegionSize == bytes && reservation_bytes(base) == bytes
}

/// Standard 3-arg Win32 `VirtualFree(addr, size, free_type)`: forgets anonymous page copies in
/// the freed range, then frees.
pub unsafe extern "system" fn win32_virtual_free(addr: *mut c_void, size: usize, free_type: u32) -> i32 {
    const MEM_DECOMMIT: u32 = 0x4000;
    if !addr.is_null() && free_type & MEM_RELEASE != 0 {
        if free_type & MEM_PRESERVE_PLACEHOLDER == 0 {
            hamlet_d3d12x::sys::unregister_title_reservation(addr as usize);
        }
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        let base = addr as usize;
        let whole = g.reservations.get(&base).is_some_and(|r| size == 0 || size == r.len);
        if whole && free_type & MEM_PRESERVE_PLACEHOLDER != 0 {
            // The title takes a placeholder piece back as a plain placeholder: unmap its views
            // and merge its pieces, so its own later split or map sees one placeholder.
            if let Some(r) = g.reservations.remove(&base) {
                g.count("VirtualFree(placeholder-piece back to placeholder)");
                if !collapse_reservation(base, &r) {
                    g.count("VirtualFree(placeholder-collapse-failed)");
                }
            }
            return 1;
        }
        if whole && free_type & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
            // Releasing a placeholder reservation: unmap every view (keeping the placeholders),
            // merge the pieces into one placeholder and release it once.
            if let Some(r) = g.reservations.remove(&base) {
                g.count("VirtualFree(placeholder-reservation)");
                let merged = collapse_reservation(base, &r);
                if !(merged && unsafe { VirtualFree(addr, 0, MEM_RELEASE) } != 0) {
                    // Release whatever pieces are left one by one.
                    g.count("VirtualFree(placeholder-release-piecewise)");
                    for &start in r.extents.keys() {
                        unsafe { VirtualFree(start as *mut c_void, 0, MEM_RELEASE) };
                    }
                }
            }
            return 1;
        }
    }
    if !addr.is_null() {
        let len = if free_type & MEM_RELEASE != 0 { reservation_bytes(addr as usize) } else if free_type & MEM_DECOMMIT != 0 { size } else { 0 };
        xtrace(|| format!("VirtualFree addr={addr:p} size={size:#x} type={free_type:#x} len={len:#x}"));
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        g.count("VirtualFree");
        if free_type & MEM_RELEASE != 0 && free_type & MEM_PRESERVE_PLACEHOLDER == 0 {
            hamlet_d3d12x::sys::unregister_write_watch_range(addr as usize, len);
        }
        let dropped = g.drop_anon_bytes(addr as usize, len);
        note_stale_anon(&mut g, "VirtualFree", addr as usize, len, dropped);
        hamlet_d3d12x::sys::note_host_unmap(addr as u64, len as u64);
    }
    unsafe { VirtualFree(addr, size, free_type) }
}

/// Recent DirectStorage page writes that reached anonymous copies (`image+0x4da6315` diagnosis).
struct AliasWrite {
    va: usize,
    len: usize,
    page: u64,
    t: f64,
}

static ALIAS_WRITES: Mutex<std::collections::VecDeque<AliasWrite>> = Mutex::new(std::collections::VecDeque::new());

/// Recent `XMemMapPhysicalPages` calls `(t, base, pages, first page or None for unmap, path)`.
struct MapCall {
    t: f64,
    base: usize,
    pages: usize,
    first: Option<u64>,
    path: &'static str,
}

static MAP_CALLS: Mutex<std::collections::VecDeque<MapCall>> = Mutex::new(std::collections::VecDeque::new());

fn push_map_call(base: usize, pages: usize, first: Option<u64>, path: &'static str) {
    let t = hamlet_d3d12x::services::diag_clock();
    let mut ring = MAP_CALLS.lock().unwrap_or_else(|p| p.into_inner());
    if ring.len() >= 1 << 16 {
        ring.pop_front();
    }
    ring.push_back(MapCall { t, base, pages, first, path });
}

/// The kept map calls whose range covers `va` (`try_lock`, safe in the VEH).
pub fn map_calls_covering(va: usize) -> Vec<String> {
    let Ok(r) = MAP_CALLS.try_lock() else { return vec!["map-calls: busy".to_string()] };
    r.iter()
        .filter(|c| va >= c.base && va - c.base < c.pages * PHYSICAL_PAGE_BYTES)
        .map(|c| match c.first {
            Some(p) => format!("t={:.3} map base={:#x} pages={} first={p:#x} page@va={:#x} {}", c.t, c.base, c.pages, p + ((va - c.base) / PHYSICAL_PAGE_BYTES) as u64 * PAGE_NUMBER_STEP, c.path),
            None => format!("t={:.3} unmap base={:#x} pages={}", c.t, c.base, c.pages),
        })
        .collect()
}

/// Every anonymous copy registered for `page` (`try_lock`).
pub fn anon_copies_of(page: u64) -> Vec<usize> {
    state().try_lock().ok().and_then(|g| g.anon_aliases.get(&page).cloned()).unwrap_or_default()
}

fn push_alias_write(va: usize, len: usize, page: u64) {
    let t = hamlet_d3d12x::services::diag_clock();
    let mut ring = ALIAS_WRITES.lock().unwrap_or_else(|p| p.into_inner());
    if ring.len() >= 8192 {
        ring.pop_front();
    }
    ring.push_back(AliasWrite { va, len, page, t });
}

/// Anonymous-copy writes that covered `addr` (newest last; `try_lock`, safe in the VEH).
pub fn alias_writes_covering(addr: usize) -> Vec<String> {
    let Ok(w) = ALIAS_WRITES.try_lock() else { return vec!["alias-writes: busy".to_string()] };
    w.iter()
        .filter(|e| addr >= e.va && addr - e.va < e.len)
        .map(|e| format!("t={:.3} va={:#x} len={:#x} page={:#x}{}", e.t, e.va, e.len, e.page, if e.len == PHYSICAL_PAGE_BYTES + 1 { " (map-seed)" } else { "" }))
        .collect()
}

/// The page handle an anonymous copy at `va` (64 KiB granule) is registered for, if any
/// (`try_lock`; `None` when busy).
pub fn anon_page_at(va: usize) -> Option<u64> {
    let g = state().try_lock().ok()?;
    g.anon_by_va.get(&(va & !(PHYSICAL_PAGE_BYTES - 1))).copied()
}

/// Standard 4-arg Win32 `VirtualAlloc(addr, size, alloc_type, protect)` sanitizing Xbox flags.
pub unsafe extern "system" fn win32_virtual_alloc(
    addr: *const c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    const MEM_RESET: u32 = 0x0008_0000;
    const MEM_RESET_UNDO: u32 = 0x0100_0000;
    if !addr.is_null() && (alloc_type & (MEM_RESET | MEM_RESET_UNDO)) != 0 && (alloc_type & (MEM_RESERVE | MEM_COMMIT)) == 0 {
        state().lock().unwrap_or_else(|p| p.into_inner()).count("VirtualAlloc(MEM_RESET-noop)");
        return addr as *mut c_void;
    }
    let clean_type = sanitize_win32_alloc_type(alloc_type);
    let clean_prot = sanitize_win32_protect(protect);
    let alloc_len = size.max(4096);
    let (ptr, watched) = unsafe { alloc_private_with_write_watch(addr, alloc_len, clean_type, clean_prot) };
    xtrace(|| format!("VirtualAlloc addr={addr:p} size={size:#x} type={alloc_type:#x} protect={protect:#x} -> {ptr:p}"));
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("VirtualAlloc");
    if !ptr.is_null() && watched {
        hamlet_d3d12x::sys::register_write_watch_range(ptr as usize, alloc_len);
    }
    if !ptr.is_null() && clean_type & MEM_RESERVE != 0 {
        let dropped = g.drop_anon_bytes(ptr as usize, size.max(4096));
        note_stale_anon(&mut g, "VirtualAlloc", ptr as usize, size, dropped);
    }
    if !ptr.is_null() && (clean_type & MEM_COMMIT) != 0 {
        g.total_allocated_bytes
            .fetch_add(size as u64, Ordering::Relaxed);
    }
    ptr
}

/// Verified 5-arg Xbox `XMemVirtualAlloc(BaseAddress, Size, AllocationType, XMemFlags, PageProtection)`.
pub unsafe extern "system" fn xmem_virtual_alloc(
    addr: *const c_void,
    size: usize,
    alloc_type: u32,
    _xmem_flags: u64,
    protect: u32,
) -> *mut c_void {
    const MEM_RESET: u32 = 0x0008_0000;
    const MEM_RESET_UNDO: u32 = 0x0100_0000;
    if !addr.is_null() && (alloc_type & (MEM_RESET | MEM_RESET_UNDO)) != 0 && (alloc_type & (MEM_RESERVE | MEM_COMMIT)) == 0 {
        state().lock().unwrap_or_else(|p| p.into_inner()).count("XMemVirtualAlloc(MEM_RESET-noop)");
        return addr as *mut c_void;
    }
    // A `MEM_PHYSICAL` reservation (no commit) only ever takes `XMemMapPhysicalPages*`
    // mappings: reserve it as a placeholder so those mappings can be real section views. CPU
    // and graphics kinds alike (the presenter imports ranges made of section views; measured
    // in `hamlet-vk` `section_view_tests`).
    let fns = unmap_view_of_file2_fn().is_some() && map_view_of_file3_fn().is_some();
    let physical_reserve = views_enabled()
        && fns
        && alloc_type & MEM_PHYSICAL != 0
        && alloc_type & MEM_RESERVE != 0
        && alloc_type & (MEM_COMMIT | MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER) == 0
        && (gfx_views_enabled() || _xmem_flags & XMEM_KIND_MASK == XMEM_KIND_CPU);
    // The title turning one of its own placeholder pieces into a `MEM_PHYSICAL` range: the
    // piece stays a placeholder and is tracked like a reservation (it used to be committed as
    // anonymous memory, so the pages mapped there were copies).
    let piece_len = size.next_multiple_of(PHYSICAL_PAGE_BYTES);
    let title_piece = views_enabled()
        && gfx_views_enabled()
        && fns
        && !addr.is_null()
        && size != 0
        && alloc_type & MEM_PHYSICAL != 0
        && alloc_type & MEM_REPLACE_PLACEHOLDER != 0
        && alloc_type & MEM_COMMIT == 0
        && is_exact_placeholder(addr as usize, piece_len);
    let placeholder = if title_piece {
        Some((addr as *mut c_void, piece_len, "XMemVirtualAlloc(placeholder-piece)"))
    } else if physical_reserve {
        let len = size.max(1).next_multiple_of(PHYSICAL_PAGE_BYTES);
        virtual_alloc2_fn()
            .map(|va2| unsafe { va2(std::ptr::null_mut(), addr, len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) })
            .filter(|p| !p.is_null())
            .map(|p| (p, len, "XMemVirtualAlloc(placeholder-reservation)"))
    } else {
        None
    };
    let mut private_write_watched = false;
    let ptr = if let Some((p, len, what)) = placeholder {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        g.count(what);
        g.drop_anon_bytes(p as usize, len);
        g.reservations.insert(p as usize, PhysReservation { len, extents: BTreeMap::from([(p as usize, (len, Extent::Free))]) });
        // Its section views are one piece of title memory for GPU adoption (`committed_rw_run`).
        hamlet_d3d12x::sys::register_title_reservation(p as usize, len);
        p
    } else if (alloc_type & MEM_RESERVE_PLACEHOLDER) != 0 {
        if let Some(va2) = virtual_alloc2_fn() {
            unsafe {
                va2(
                    std::ptr::null_mut(),
                    addr,
                    size.max(65536),
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            }
        } else {
            let clean_type = sanitize_win32_alloc_type(alloc_type);
            let clean_prot = sanitize_win32_protect(protect);
            unsafe { VirtualAlloc(addr, size.max(4096), clean_type, clean_prot) }
        }
    } else if (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0 {
        let clean_prot = sanitize_win32_protect(protect);
        if let Some(va2) = virtual_alloc2_fn() {
            unsafe {
                va2(
                    std::ptr::null_mut(),
                    addr,
                    size.max(4096),
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    clean_prot,
                    std::ptr::null_mut(),
                    0,
                )
            }
        } else {
            unsafe { VirtualAlloc(addr, size.max(4096), MEM_RESERVE | MEM_COMMIT, clean_prot) }
        }
    } else {
        let clean_type = sanitize_win32_alloc_type(alloc_type);
        let clean_prot = sanitize_win32_protect(protect);
        let (p, watched) = unsafe { alloc_private_with_write_watch(addr, size.max(4096), clean_type, clean_prot) };
        private_write_watched = watched;
        p
    };
    static SITE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    crate::callstats::event_limited(&SITE, 32, || {
        format!(
            "XMemVirtualAlloc addr={addr:p} size={size:#x} type={alloc_type:#x} xmem_flags={_xmem_flags:#x} protect={protect:#x} -> {ptr:p}"
        )
    });
    xtrace(|| format!("XMemVirtualAlloc addr={addr:p} size={size:#x} type={alloc_type:#x} xmem_flags={_xmem_flags:#x} protect={protect:#x} -> {ptr:p}"));
    // A `MEM_PHYSICAL` reservation without CPU access is the title's GPU-only view: pool pages
    // reach it through `CopyPageMappings*X` only (m6 p3f).
    if !ptr.is_null()
        && alloc_type & MEM_PHYSICAL != 0
        && alloc_type & MEM_RESERVE != 0
        && alloc_type & (MEM_COMMIT | MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER) == 0
        && protect & 0xFF == PAGE_NOACCESS
    {
        hamlet_d3d12x::sys::register_gpu_only_reservation(ptr as usize, size.max(1).next_multiple_of(PHYSICAL_PAGE_BYTES));
    }
    if !ptr.is_null() && alloc_type & MEM_RESERVE_PLACEHOLDER != 0 && alloc_type & MEM_REPLACE_PLACEHOLDER == 0 {
        // The title's own placeholder: views it maps into it are one piece of title memory.
        hamlet_d3d12x::sys::register_title_reservation(ptr as usize, size.max(65536));
    }
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemVirtualAlloc");
    if !ptr.is_null() && private_write_watched {
        hamlet_d3d12x::sys::register_write_watch_range(ptr as usize, size.max(4096));
    }
    if !ptr.is_null() && alloc_type & MEM_RESERVE != 0 && alloc_type & MEM_REPLACE_PLACEHOLDER == 0 {
        let dropped = g.drop_anon_bytes(ptr as usize, size.max(4096));
        note_stale_anon(&mut g, "XMemVirtualAlloc", ptr as usize, size, dropped);
    }
    if !ptr.is_null() && (alloc_type & MEM_COMMIT) != 0 {
        g.total_allocated_bytes
            .fetch_add(size as u64, Ordering::Relaxed);
    }
    ptr
}

/// Verified Xbox `BOOL XMemAllocatePhysicalPages(ULONGLONG XMemFlags, PULONG_PTR NumberOfPages, PULONG_PTR PageArray)`.
pub unsafe extern "system" fn xmem_allocate_physical_pages(
    _xmem_flags: u64,
    p_num_pages: *mut usize,
    out_pages: *mut usize,
) -> i32 {
    if p_num_pages.is_null() {
        return 0;
    }
    let num_pages = unsafe { *p_num_pages };
    if num_pages == 0 {
        return 1;
    }
    let page_size = 64 * 1024usize;
    let total_bytes = (num_pages as u64).saturating_mul(page_size as u64);
    let hi = (total_bytes >> 32) as u32;
    let lo = (total_bytes & 0xFFFF_FFFF) as u32;
    let mapping = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            hi,
            lo,
            std::ptr::null(),
        )
    };
    // Eagerly map the whole-pool permanently `PAGE_READWRITE` `cpu_view` so every physical page
    // has a stable canonical Host Shadow address from allocation until deferred GPU-epoch free.
    let cpu_view = if !mapping.is_null() {
        let view = unsafe { MapViewOfFileEx(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0, std::ptr::null()) };
        if view.Value.is_null() {
            unsafe { CloseHandle(mapping) };
            0
        } else {
            view.Value as usize
        }
    } else {
        0
    };
    let ok = !mapping.is_null() && cpu_view != 0;
    crate::callstats::event(format!(
        "XMemAllocatePhysicalPages flags={_xmem_flags:#x} pages={num_pages} ok={ok}"
    ));
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemAllocatePhysicalPages");
    if !ok {
        unsafe { *p_num_pages = 0 };
        return 0;
    }
    let pool_id = g.take_page_numbers(num_pages as u64);
    hamlet_d3d12x::sys::register_xmem_cpu_view(cpu_view, total_bytes as usize);
    let dirty = hamlet_d3d12x::mirror_sync::register_pool(pool_id, cpu_view, num_pages);
    if xtrace_on() {
        let marker = 0usize;
        let rvas = crate::boot::stack_rvas_above(&marker as *const usize as usize, 96, 4);
        xtrace(|| format!("XMemAllocatePhysicalPages flags={_xmem_flags:#x} pages={num_pages} out={out_pages:p} -> first={pool_id:#x} callers={rvas:x?}"));
    }
    g.phys_pools.insert(
        pool_id,
        PhysicalPagePool {
            mapping,
            _page_count: num_pages,
            page_size,
            cpu_view,
            dirty,
            written: vec![0; num_pages.div_ceil(64)],
        },
    );
    if !out_pages.is_null() {
        for i in 0..num_pages {
            unsafe { *out_pages.add(i) = pool_id as usize + i * PAGE_NUMBER_STEP as usize };
        }
    }
    g.total_allocated_bytes
        .fetch_add(total_bytes, Ordering::Relaxed);
    1 // TRUE
}

pub unsafe extern "system" fn xmem_free_physical_pages(
    num_pages: usize,
    pages: *const usize,
) -> i32 {
    xtrace(|| format!("XMemFreePhysicalPages n={num_pages} pages=[{}]", unsafe { trace_pages(pages, num_pages.min(64)) }));
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemFreePhysicalPages");
    if num_pages > 0 && !pages.is_null() {
        let first = unsafe { *pages } as u64;
        // Only a whole pool is released (every title free seen so far is one). A partial free
        // keeps the pool and its page numbers, and is counted.
        let pool_id = g.locate(first).map_or(u64::MAX, |(p, _)| p);
        if g.phys_pools.get(&pool_id).is_some_and(|p| pool_id != first || p._page_count != num_pages) {
            g.count("XMemFreePhysicalPages(partial, kept)");
            return 1;
        }
        if let Some(pool) = g.phys_pools.remove(&pool_id) {
            let freed = (pool._page_count as u64).saturating_mul(pool.page_size as u64);
            let _ = g
                .total_allocated_bytes
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(freed))
                });
            hamlet_d3d12x::mirror_sync::unregister_pool(pool_id);
            if pool.cpu_view != 0 {
                hamlet_d3d12x::sys::unregister_xmem_cpu_view(pool.cpu_view);
                hamlet_d3d12x::sys::note_host_unmap(pool.cpu_view as u64, freed);
            }
            // Defer `UnmapViewOfFile(pool.cpu_view)` and `CloseHandle(pool.mapping)` until all
            // referencing GPU submission epochs retire (immediate when no GPU timeline is active).
            hamlet_d3d12x::mirror_sync::defer_pool_free(pool.cpu_view, pool.mapping as usize);
            let st = &mut *g;
            st.free_page_numbers.push((pool_id, pool._page_count as u64 * PAGE_NUMBER_STEP));
            let end = pool_id + pool._page_count as u64 * PAGE_NUMBER_STEP;
            st.anon_aliases.retain(|page, vas| {
                if (pool_id..end).contains(page) {
                    for va in vas.iter() {
                        st.anon_by_va.remove(va);
                    }
                    false
                } else {
                    true
                }
            });
        }
    }
    1
}

/// Copy `data` into physical page `page` at `offset`, through Hamlet's pool view (so every
/// section view of the page sees it) and into every anonymous copy of the page. `false` for an
/// unknown page or a range that leaves the page.
pub fn physical_page_write(page: u64, offset: usize, data: &[u8]) -> bool {
    if offset.checked_add(data.len()).is_none_or(|end| end > PHYSICAL_PAGE_BYTES) {
        return false;
    }
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut dst) = g.page_host_ptr(page) else {
        return false;
    };
    let canon_hp = (dst as u64) >> 16;
    if hamlet_d3d12x::mirror_sync::is_canonical_page_gpu_noaccess(canon_hp) {
        let full_page = offset == 0 && data.len() == PHYSICAL_PAGE_BYTES;
        drop(g);
        hamlet_d3d12x::mirror_sync::prepare_canonical_page_write(canon_hp, full_page);
        g = state().lock().unwrap_or_else(|p| p.into_inner());
        let Some(refreshed_dst) = g.page_host_ptr(page) else {
            return false;
        };
        dst = refreshed_dst;
    }
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst.add(offset), data.len()) };
    hamlet_d3d12x::pagetrack::record_range(
        dst as u64 + offset as u64,
        data.len() as u64,
        hamlet_d3d12x::pagetrack::WriterKind::DirectStorage,
    );
    if let Some((pool_id, idx)) = g.locate(page)
        && let Some(pool) = g.phys_pools.get_mut(&pool_id)
    {
        pool.dirty.mark_page_idx(idx);
        if let Some(w) = pool.written.get_mut(idx / 64) {
            *w |= 1 << (idx % 64);
        }
    }
    if let Some(vas) = g.anon_aliases.get(&page) {
        for &va in vas {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), (va + offset) as *mut u8, data.len()) };
            push_alias_write(va + offset, data.len(), page);
            hamlet_d3d12x::pagetrack::record_range(
                (va + offset) as u64,
                data.len() as u64,
                hamlet_d3d12x::pagetrack::WriterKind::DirectStorage,
            );
        }
    }
    g.count("physical_page_write (DirectStorage)");
    true
}

/// Copy physical page `page` at `offset` into `out`. An anonymous copy, if the title mapped one,
/// is read first, since the title's own CPU writes land there.
pub fn physical_page_read(page: u64, offset: usize, out: &mut [u8]) -> bool {
    if offset.checked_add(out.len()).is_none_or(|end| end > PHYSICAL_PAGE_BYTES) {
        return false;
    }
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    let src = match g.anon_aliases.get(&page).and_then(|v| v.first()) {
        Some(&va) => va as *const u8,
        None => match g.page_host_ptr(page) {
            Some(p) => p as *const u8,
            None => return false,
        },
    };
    unsafe { std::ptr::copy_nonoverlapping(src.add(offset), out.as_mut_ptr(), out.len()) };
    g.count("physical_page_read (DirectStorage)");
    true
}

/// The accessor `hamlet-d3d12x` uses for DirectStorage physical-page requests.
pub fn physical_page_accessor() -> hamlet_d3d12x::services::PhysicalPageAccessor {
    hamlet_d3d12x::services::PhysicalPageAccessor { write: physical_page_write, read: physical_page_read }
}

/// Verified 3-arg Xbox `PVOID XMemMapPhysicalPages(PVOID VirtualAddress, ULONG_PTR NumberOfPages, PULONG_PTR PageArray)`.
pub unsafe extern "system" fn xmem_map_physical_pages(
    base_addr: *mut c_void,
    num_pages: usize,
    pages: *const usize,
) -> *mut c_void {
    if xtrace_on() {
        static MAP_SITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let rvas = if num_pages > 1 || MAP_SITES.fetch_add(1, Ordering::Relaxed) < 4096 {
            let marker = 0usize;
            crate::boot::stack_rvas_above(&marker as *const usize as usize, 96, 4)
        } else {
            Vec::new()
        };
        xtrace(|| format!("MAP base={base_addr:p} n={num_pages} array={pages:p} pages=[{}] callers={rvas:x?}", unsafe { trace_pages(pages, num_pages) }));
    }
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemMapPhysicalPages");
    if num_pages == 0 {
        return base_addr;
    }
    g.drop_anon_range(base_addr as usize, num_pages);
    if let Some(rb) = g.reservation_of(base_addr as usize, num_pages * PHYSICAL_PAGE_BYTES) {
        let first = if pages.is_null() { None } else { Some(unsafe { *pages } as u64) };
        push_map_call(base_addr as usize, num_pages, first, "placeholder");
        let t0 = std::time::Instant::now();
        let ok = unsafe { g.map_in_reservation(rb, base_addr as usize, num_pages, pages) };
        g.count_n("XMemMapPhysicalPages(placeholder total us)", t0.elapsed().as_micros() as u64);
        g.count(match num_pages {
            1 => "XMemMapPhysicalPages(placeholder n=1)",
            2..=16 => "XMemMapPhysicalPages(placeholder n=2..16)",
            _ => "XMemMapPhysicalPages(placeholder n>16)",
        });
        return if ok { base_addr } else { std::ptr::null_mut() };
    }
    if pages.is_null() {
        push_map_call(base_addr as usize, num_pages, None, "unmap");
        // NULL PageArray unmaps physical pages from the virtual range.
        g.count("XMemMapPhysicalPages(unmap)");
        if let Some(mapped_bytes) = g.mapped_views.remove(&(base_addr as usize)) {
            let unmap_len = mapped_bytes.max(num_pages * PHYSICAL_PAGE_BYTES);
            hamlet_d3d12x::mirror_sync::unregister_section_view(base_addr as usize, unmap_len);
            hamlet_d3d12x::sys::note_host_unmap(base_addr as u64, unmap_len as u64);
            unsafe {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base_addr,
                });
            }
        }
        return base_addr;
    }
    let first = unsafe { *pages };
    let located = g.locate(first as u64);
    let (pool_id, page_idx) = located.unwrap_or((u64::MAX, 0));
    // A section view maps consecutive pages of one pool; any other page list is mapped
    // through the anonymous path below.
    let contiguous = (1..num_pages).all(|i| unsafe { *pages.add(i) } == first + i * PAGE_NUMBER_STEP as usize);
    if !contiguous {
        g.count("XMemMapPhysicalPages(non-contiguous)");
    }
    let mut reservation_view_failed = false;
    if let Some(pool) = g.phys_pools.get(&pool_id).filter(|p| contiguous && page_idx + num_pages <= p._page_count) {
        let byte_off = (page_idx as u64) * (pool.page_size as u64);
        let map_bytes = num_pages * pool.page_size;
        let view = unsafe {
            MapViewOfFileEx(
                pool.mapping,
                FILE_MAP_ALL_ACCESS,
                (byte_off >> 32) as u32,
                (byte_off & 0xFFFF_FFFF) as u32,
                map_bytes,
                base_addr,
            )
        };
        if !view.Value.is_null() {
            g.mapped_views.insert(view.Value as usize, map_bytes);
            hamlet_d3d12x::mirror_sync::register_section_view(view.Value as usize, map_bytes, pool_id, page_idx);
            g.count("XMemMapPhysicalPages(section-view)");
            push_map_call(view.Value as usize, num_pages, Some(first as u64), "section-view");
            return view.Value;
        }
        // The call maps one whole plain reservation (the title's linear view of a pool): give
        // the reservation up and map the section view at the same address, so the pool's
        // pages are shared with every other view of them. If the address is lost in between
        // (another thread took it), the range is reserved again and the copy path below runs.
        if !base_addr.is_null() && views_enabled() && whole_plain_reservation(base_addr as usize, map_bytes) {
            unsafe { VirtualFree(base_addr, 0, MEM_RELEASE) };
            let view = unsafe {
                MapViewOfFileEx(pool.mapping, FILE_MAP_ALL_ACCESS, (byte_off >> 32) as u32, (byte_off & 0xFFFF_FFFF) as u32, map_bytes, base_addr)
            };
            if !view.Value.is_null() {
                g.mapped_views.insert(view.Value as usize, map_bytes);
                hamlet_d3d12x::mirror_sync::register_section_view(view.Value as usize, map_bytes, pool_id, page_idx);
                g.count("XMemMapPhysicalPages(reservation-view)");
                push_map_call(view.Value as usize, num_pages, Some(first as u64), "reservation-view");
                return view.Value;
            }
            reservation_view_failed = true;
            unsafe { VirtualAlloc(base_addr, map_bytes, MEM_RESERVE, PAGE_NOACCESS) };
        }
        // If base_addr is a Win11 placeholder (created via VirtualAlloc2 MEM_RESERVE_PLACEHOLDER),
        // replace the placeholder with MapViewOfFile3!
        if !base_addr.is_null() {
            if let Some(mv3) = map_view_of_file3_fn() {
                let p = unsafe {
                    mv3(
                        pool.mapping,
                        std::ptr::null_mut(),
                        base_addr,
                        byte_off,
                        map_bytes,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    )
                };
                if !p.is_null() {
                    g.mapped_views.insert(p as usize, map_bytes);
                    hamlet_d3d12x::mirror_sync::register_section_view(p as usize, map_bytes, pool_id, page_idx);
                    g.count("XMemMapPhysicalPages(placeholder-view)");
                    push_map_call(p as usize, num_pages, Some(first as u64), "placeholder-view");
                    return p;
                }
            }
        }
    }
    if reservation_view_failed {
        g.count("XMemMapPhysicalPages(reservation-view-failed)");
    }
    // Fallback: commit anonymous virtual pages (normal, reserved, or placeholder!)
    let fallback_bytes = num_pages * 64 * 1024;
    let ptr = unsafe {
        let p = VirtualAlloc(base_addr, fallback_bytes, MEM_COMMIT, PAGE_READWRITE);
        if !p.is_null() {
            p
        } else {
            let p2 = VirtualAlloc(base_addr, fallback_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if !p2.is_null() {
                p2
            } else if let Some(va2) = virtual_alloc2_fn() {
                va2(
                    std::ptr::null_mut(),
                    base_addr,
                    fallback_bytes,
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            } else {
                std::ptr::null_mut()
            }
        }
    };
    if !ptr.is_null() && !g.phys_pools.contains_key(&pool_id) {
        g.total_allocated_bytes
            .fetch_add(fallback_bytes as u64, Ordering::Relaxed);
    }
    if ptr.is_null() {
        g.count("XMemMapPhysicalPages(failed)");
        return ptr;
    }
    g.count("XMemMapPhysicalPages(anonymous-copy)");
    push_map_call(ptr as usize, num_pages, Some(first as u64), if contiguous { "anon" } else { "anon-scatter" });
    static ANON_SITE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    crate::callstats::event_limited(&ANON_SITE, 16, || {
        format!(
            "XMemMapPhysicalPages anonymous copy base={base_addr:p} pages={num_pages} first={first:#x} known_pool={} contiguous={contiguous} -> {ptr:p}",
            g.phys_pools.contains_key(&pool_id)
        )
    });
    // Plain committed memory does not alias the pages: remember which page each 64 KiB holds,
    // so DirectStorage page writes reach this copy too, and copy in pages DirectStorage
    // already wrote (other pages keep whatever the memory held, as before).
    let base = ptr as usize;
    for i in 0..num_pages {
        let page = unsafe { *pages.add(i) } as u64;
        let Some(written) = g.locate(page).and_then(|(p, idx)| g.phys_pools.get(&p).map(|pool| pool.is_written(idx))) else {
            continue;
        };
        let va = base + i * PHYSICAL_PAGE_BYTES;
        if written {
            if let Some(src) = g.page_host_ptr(page) {
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, va as *mut u8, PHYSICAL_PAGE_BYTES) };
                g.count("XMemMapPhysicalPages(anonymous-copy-seeded-page)");
                // Marked with len = page + 1 (shown as "map-seed"); covers the whole page.
                push_alias_write(va, PHYSICAL_PAGE_BYTES + 1, page);
            }
        }
        g.anon_aliases.entry(page).or_default().push(va);
        g.anon_by_va.insert(va, page);
    }
    ptr
}

/// Verified Xbox `BOOL XMemMapPhysicalPagesScatter(PVOID *VirtualAddressArray, ULONG_PTR NumberOfPages, PULONG_PTR PageArray)`.
pub unsafe extern "system" fn xmem_map_physical_pages_scatter(
    va_array: *const *mut c_void,
    num_pages: usize,
    pages: *const usize,
) -> i32 {
    state().lock().unwrap_or_else(|p| p.into_inner()).count("XMemMapPhysicalPagesScatter");
    if xtrace_on() {
        let marker = 0usize;
        let rvas = crate::boot::stack_rvas_above(&marker as *const usize as usize, 96, 4);
        xtrace(|| format!("SCATTER n={num_pages} vas={va_array:p} array={pages:p} callers={rvas:x?}"));
    }
    if va_array.is_null() || num_pages == 0 {
        return 1;
    }
    for i in 0..num_pages {
        let va = unsafe { *va_array.add(i) };
        let page_ptr = if pages.is_null() { std::ptr::null() } else { unsafe { pages.add(i) } };
        let res = unsafe { xmem_map_physical_pages(va, 1, page_ptr) };
        if res.is_null() && !pages.is_null() {
            return 0;
        }
    }
    1
}

/// Verified Xbox `BOOL XMemTransferMemory(XMEM_TRANSFER_TYPE TransferType, SIZE_T TransferSize)`.
pub unsafe extern "system" fn xmem_transfer_memory(
    _transfer_type: u32,
    _transfer_size: usize,
) -> i32 {
    state().lock().unwrap_or_else(|p| p.into_inner()).count("XMemTransferMemory");
    1 // TRUE
}

/// Verified 120-byte Xbox `XMEM_WORKING_SET_STATISTICS` layout.
#[repr(C)]
pub struct XMemWorkingSetStats {
    pub game_limit: u64,
    pub game_used: u64,
    pub tools_limit: u64,
    pub tools_used: u64,
    pub stack_used: u32,
    pub game_allocated_physical_page_count: u32,
    pub gpu_optimal_bandwidth_limit: u64,
    pub gpu_optimal_bandwidth_used: u64,
    pub tools_gpu_optimal_bandwidth_limit: u64,
    pub tools_gpu_optimal_bandwidth_used: u64,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
    pub direct_storage_used: u32,
    pub frame_preserve_buffer_size: u32,
    pub game_used_peak: u64,
    pub gpu_page_table_size: u32,
    pub cpu_page_table_size: u32,
    pub reserved1: [u64; 2],
}

/// Verified 2-arg Xbox `BOOL XMemGetWorkingSetStatistics(DWORD WorkingSetFlags, PXMEM_WORKING_SET_STATISTICS Statistics)`.
pub unsafe extern "system" fn xmem_get_working_set_stats(
    _flags: u32,
    out: *mut XMemWorkingSetStats,
) -> i32 {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    g.count("XMemGetWorkingSetStatistics");
    if !out.is_null() {
        let total = 13u64 * 1024 * 1024 * 1024 + 512 * 1024 * 1024; // 13.5 GiB Series X title budget
        let used = g.total_allocated_bytes.load(Ordering::Relaxed).min(total);
        unsafe {
            *out = XMemWorkingSetStats {
                game_limit: total,
                game_used: used,
                tools_limit: 0,
                tools_used: 0,
                stack_used: 0,
                game_allocated_physical_page_count: (used / (64 * 1024)) as u32,
                gpu_optimal_bandwidth_limit: 10u64 << 30,
                gpu_optimal_bandwidth_used: used.min(10u64 << 30),
                tools_gpu_optimal_bandwidth_limit: 0,
                tools_gpu_optimal_bandwidth_used: 0,
                kernel_pool_used: 0,
                kernel_pool_limit: 256 << 20,
                direct_storage_used: 0,
                frame_preserve_buffer_size: 0,
                game_used_peak: used,
                gpu_page_table_size: 20 << 20,
                cpu_page_table_size: 20 << 20,
                reserved1: [0; 2],
            };
        }
    }
    1 // TRUE
}

pub unsafe extern "system" fn xmem_is_tools_mem_available() -> i32 {
    state().lock().unwrap_or_else(|p| p.into_inner()).count("XMemIsToolsMemAvailable");
    0 // FALSE
}

pub fn cleanup_all_views() {
    if let Some(m) = XMEM_STATE.get() {
        let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
        for (view, len) in g.mapped_views.drain() {
            hamlet_d3d12x::mirror_sync::unregister_section_view(view, len);
            unsafe {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut c_void,
                });
            }
        }
    }
    hamlet_d3d12x::mirror_sync::flush_all_deferred_pool_frees();
}

#[cfg(test)]
mod tests {
    use super::*;
    use hamlet_d3d12x::com::{Guid, HResult, S_OK};
    use hamlet_d3d12x::services::DsRequestRaw;
    use std::io::Write;

    unsafe fn vfn<F: Copy>(obj: *mut c_void, idx: usize) -> F {
        unsafe {
            let vtbl = *(obj as *const *const usize);
            std::mem::transmute_copy::<usize, F>(&*vtbl.add(idx))
        }
    }

    type FnEnqueue = unsafe extern "system" fn(*mut c_void, *const DsRequestRaw);
    type FnStatus = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
    type FnVoid = unsafe extern "system" fn(*mut c_void);
    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
    const ZLIB: u64 = 1;
    const DST_PAGES: u64 = 1 << 21;
    const MEMORY_SOURCE: u64 = 1 << 22;

    /// Run requests through a real DirectStorage queue with `xmem` as the page accessor.
    fn run_requests(reqs: &[DsRequestRaw]) -> Vec<HResult> {
        hamlet_d3d12x::services::set_physical_page_accessor(Some(physical_page_accessor()));
        let rt = hamlet_d3d12x::D3D12XRuntime::new(false, None).unwrap();
        let f = rt.create_dstorage_factory();
        let mut out = Vec::new();
        unsafe {
            let mut dq = std::ptr::null_mut();
            let create_queue = vfn::<unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult>(f, 3);
            assert_eq!(create_queue(f, std::ptr::null(), &Guid::default(), &mut dq), S_OK);
            let mut status = std::ptr::null_mut();
            let create_status = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const i8, *const Guid, *mut *mut c_void) -> HResult>(f, 5);
            assert_eq!(create_status(f, 16, std::ptr::null(), &Guid::default(), &mut status), S_OK);
            let get_hr = vfn::<unsafe extern "system" fn(*mut c_void, u32) -> HResult>(status, 4);
            for (i, r) in reqs.iter().enumerate() {
                vfn::<FnEnqueue>(dq, 3)(dq, r);
                vfn::<FnStatus>(dq, 4)(dq, status, i as u32);
            }
            vfn::<FnVoid>(dq, 6)(dq);
            for i in 0..reqs.len() {
                out.push(get_hr(status, i as u32));
            }
            for o in [status, dq, f] {
                vfn::<FnRelease>(o, 2)(o);
            }
        }
        out
    }

    #[test]
    fn dstorage_physical_page_writes_show_through_mapped_views() {
        // Four physical pages, mapped twice: one view of all four, and a second view of pages
        // 1..=2 only (another alias of the same pages).
        let mut n = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let view = unsafe { xmem_map_physical_pages(std::ptr::null_mut(), 4, pages.as_ptr()) } as *mut u8;
        let alias = unsafe { xmem_map_physical_pages(std::ptr::null_mut(), 2, pages[1..].as_ptr()) } as *mut u8;
        assert!(!view.is_null() && !alias.is_null());
        unsafe { std::ptr::write_bytes(view, 0x11, 4 * PHYSICAL_PAGE_BYTES) };

        // 100 000 bytes starting 0xF000 into page 0: spans pages 0, 1 and into 2. The page
        // table lists the handles from page 0 on.
        let page_offset = 0xF000usize;
        let payload: Vec<u8> = (0..100_000u32).map(|i| (i ^ (i >> 7)) as u8).collect();
        let table: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
        let plain = DsRequestRaw {
            options: MEMORY_SOURCE | DST_PAGES,
            destination: table.as_ptr() as u64,
            destination_page_offset: page_offset as u64,
            destination_size: payload.len() as u32,
            source: payload.as_ptr() as u64,
            source_size: payload.len() as u32,
            ..Default::default()
        };
        assert_eq!(run_requests(&[plain]), vec![S_OK]);
        let seen = unsafe { std::slice::from_raw_parts(view, 4 * PHYSICAL_PAGE_BYTES) };
        assert!(seen[..page_offset].iter().all(|&b| b == 0x11));
        assert_eq!(&seen[page_offset..page_offset + payload.len()], &payload[..]);
        assert!(seen[page_offset + payload.len()..].iter().all(|&b| b == 0x11));
        // The second alias sees page 1 and 2 bytes too.
        let alias_seen = unsafe { std::slice::from_raw_parts(alias, 2 * PHYSICAL_PAGE_BYTES) };
        assert_eq!(alias_seen, &seen[PHYSICAL_PAGE_BYTES..3 * PHYSICAL_PAGE_BYTES]);

        // zlib into the same pages, starting in page 2 (page table entry 2 onwards).
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&payload[..90_000]).unwrap();
        let zdata = z.finish().unwrap();
        let zreq = DsRequestRaw {
            options: MEMORY_SOURCE | ZLIB | DST_PAGES,
            destination: table[2..].as_ptr() as u64,
            destination_page_offset: 0x10,
            destination_size: 90_000,
            source: zdata.as_ptr() as u64,
            source_size: zdata.len() as u32,
            ..Default::default()
        };
        assert_eq!(run_requests(&[zreq]), vec![S_OK]);
        let start = 2 * PHYSICAL_PAGE_BYTES + 0x10;
        assert_eq!(&seen[start..start + 90_000], &payload[..90_000]);

        unsafe {
            xmem_map_physical_pages(view as *mut c_void, 4, std::ptr::null());
            xmem_map_physical_pages(alias as *mut c_void, 2, std::ptr::null());
            xmem_free_physical_pages(4, pages.as_ptr());
        }
    }

    #[test]
    fn dstorage_page_writes_reach_anonymous_copies_and_survive_remaps() {
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        // A map into part of a plain reservation cannot be a section view, so it takes the
        // anonymous path (a map of a whole reservation becomes a view, tested below).
        let reserved = unsafe { VirtualAlloc(std::ptr::null(), 3 * PHYSICAL_PAGE_BYTES, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!reserved.is_null());
        let va = unsafe { xmem_map_physical_pages(reserved, 2, pages.as_ptr()) } as *mut u8;
        assert_eq!(va, reserved as *mut u8);
        let table: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
        let payload = vec![0xA5u8; PHYSICAL_PAGE_BYTES + 0x40];
        let req = DsRequestRaw {
            options: MEMORY_SOURCE | DST_PAGES,
            destination: table.as_ptr() as u64,
            destination_page_offset: 0x20,
            destination_size: payload.len() as u32,
            source: payload.as_ptr() as u64,
            source_size: payload.len() as u32,
            ..Default::default()
        };
        assert_eq!(run_requests(&[req]), vec![S_OK]);
        let seen = unsafe { std::slice::from_raw_parts(va, 2 * PHYSICAL_PAGE_BYTES) };
        assert!(seen[..0x20].iter().all(|&b| b == 0));
        assert_eq!(&seen[0x20..0x20 + payload.len()], &payload[..]);

        // DirectStorage-written content follows the page to a later mapping: a section view, and
        // another anonymous copy in a second reservation.
        unsafe { xmem_map_physical_pages(reserved, 2, std::ptr::null()) };
        let fresh = unsafe { xmem_map_physical_pages(std::ptr::null_mut(), 1, pages[1..].as_ptr()) } as *const u8;
        assert!(!fresh.is_null());
        assert_eq!(unsafe { *fresh.add(0x5F) }, 0xA5);
        assert_eq!(unsafe { *fresh.add(0x60) }, 0, "page 1 holds the last 0x60 bytes of the payload");
        let reserved2 = unsafe { VirtualAlloc(std::ptr::null(), 2 * PHYSICAL_PAGE_BYTES, MEM_RESERVE, PAGE_READWRITE) };
        let va2 = unsafe { xmem_map_physical_pages(reserved2, 1, pages.as_ptr()) } as *const u8;
        assert_eq!(va2, reserved2 as *const u8);
        assert_eq!(unsafe { *va2.add(0x1F) }, 0);
        assert_eq!(unsafe { *va2.add(0x20) }, 0xA5);
        unsafe {
            xmem_map_physical_pages(fresh as *mut c_void, 1, std::ptr::null());
            xmem_map_physical_pages(reserved2, 1, std::ptr::null());
            VirtualFree(reserved, 0, MEM_RELEASE);
            VirtualFree(reserved2, 0, MEM_RELEASE);
            xmem_free_physical_pages(2, pages.as_ptr());
        }
        // Unknown pages are refused.
        assert!(!physical_page_write(0xFFFF_0000_0000, 0, &[1]));
    }

    fn committed(va: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(va as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        mbi.State == MEM_COMMIT
    }

    #[test]
    fn page_numbers_are_frame_numbers_sixteen_apart() {
        // The title keeps `page >> 4` and hands back `field << 4`: that must name the same page.
        let mut n = 40usize;
        let mut pages = [0usize; 40];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0x380, &mut n, pages.as_mut_ptr()) }, 1);
        for (i, &p) in pages.iter().enumerate() {
            assert_eq!(p & 0xF, 0, "page {i}");
            assert_eq!(p, pages[0] + i * PAGE_NUMBER_STEP as usize);
            assert_eq!((p >> 4) << 4, p);
            assert!(p >> 4 < 1 << 21, "fits the title's 21-bit field");
        }
        let distinct: std::collections::HashSet<usize> = pages.iter().map(|p| p >> 4).collect();
        assert_eq!(distinct.len(), pages.len(), "no two pages share a packed number");
        // A number between two pages is not a page.
        assert!(!physical_page_write(pages[3] as u64 + 1, 0, &[1]));
        assert!(physical_page_write(pages[3] as u64, 0, &[1]));
        unsafe { xmem_free_physical_pages(40, pages.as_ptr()) };
    }

    #[test]
    fn placeholder_reservation_views_share_physical_pages() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        let mut n = 6usize;
        let mut pages = [0usize; 6];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        // A CPU-only MEM_PHYSICAL reservation of 16 pages (console type 0x20402000, XMEM_CPU | XMEM_MAPPABLE).
        let base = unsafe { xmem_virtual_alloc(std::ptr::null(), 16 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        assert!(!committed(base));
        // Page 0 at slots 2 and 9, page 1 at slot 3, through the scatter call.
        let vas = [(base + 2 * P) as *mut c_void, (base + 9 * P) as *mut c_void, (base + 3 * P) as *mut c_void];
        let which = [pages[0], pages[0], pages[1]];
        assert_eq!(unsafe { xmem_map_physical_pages_scatter(vas.as_ptr(), 3, which.as_ptr()) }, 1);
        let (a, b) = (vas[0] as *mut u8, vas[1] as *mut u8);
        // A CPU write through one mapping shows through the other, and to DirectStorage reads.
        unsafe { *a.add(0x123) = 0x5A };
        assert_eq!(unsafe { *b.add(0x123) }, 0x5A);
        let mut got = [0u8; 1];
        assert!(physical_page_read(pages[0] as u64, 0x123, &mut got));
        assert_eq!(got[0], 0x5A);
        // A DirectStorage page write shows through both mappings.
        assert!(physical_page_write(pages[0] as u64, 0x200, &[1, 2, 3]));
        assert_eq!(unsafe { std::slice::from_raw_parts(a.add(0x200), 3) }, &[1, 2, 3]);
        assert_eq!(unsafe { std::slice::from_raw_parts(b.add(0x200), 3) }, &[1, 2, 3]);
        // A 0 entry unmaps slot 2 only: no access there, slot 9 keeps the page.
        let zero = [0usize];
        unsafe { xmem_map_physical_pages(vas[0], 1, zero.as_ptr()) };
        assert!(!committed(base + 2 * P));
        assert!(committed(base + 9 * P));
        assert_eq!(unsafe { *b.add(0x123) }, 0x5A);
        // Three consecutive pages in one call are one view; remapping only its middle page
        // keeps the outer two.
        let run = (base + 12 * P) as *mut u8;
        assert_eq!(unsafe { xmem_map_physical_pages(run as *mut c_void, 3, pages[2..].as_ptr()) } as usize, run as usize);
        for k in 0..3 {
            unsafe { *run.add(k * P + 7) = 0x30 + k as u8 };
        }
        assert_eq!(unsafe { xmem_map_physical_pages(run.add(P) as *mut c_void, 1, pages[5..].as_ptr()) } as usize, run as usize + P);
        assert_eq!(unsafe { (*run.add(7), *run.add(2 * P + 7)) }, (0x30, 0x32));
        unsafe { *run.add(P + 7) = 0x77 };
        assert!(physical_page_read(pages[5] as u64, 7, &mut got));
        assert_eq!(got[0], 0x77, "the middle slot now holds the new page");
        assert!(physical_page_read(pages[3] as u64, 7, &mut got));
        assert_eq!(got[0], 0x31, "the page that left the middle slot kept its bytes");
        // A NULL array unmaps the whole run.
        unsafe { xmem_map_physical_pages(run as *mut c_void, 3, std::ptr::null()) };
        assert!(!committed(run as usize) && !committed(run as usize + P) && !committed(run as usize + 2 * P));
        // Releasing the reservation frees every piece.
        assert_eq!(unsafe { win32_virtual_free(base as *mut c_void, 0, MEM_RELEASE) }, 1);
        {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            const MEM_FREE: u32 = 0x10000;
            for slot in [0usize, 2, 9, 12, 15] {
                let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                unsafe { VirtualQuery((base + slot * P) as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
                assert_eq!(mbi.State, MEM_FREE, "slot {slot}");
            }
        }
        unsafe { xmem_free_physical_pages(6, pages.as_ptr()) };
    }

    #[test]
    fn a_map_of_a_whole_reservation_is_a_shared_view() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        let mut n = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        // The title's linear pool view: a plain (graphics) reservation mapped whole in one call.
        let reserved = unsafe { xmem_virtual_alloc(std::ptr::null(), 4 * P, 0x2040_2000, 0x23, 0x2004) };
        assert!(!reserved.is_null());
        let linear = unsafe { xmem_map_physical_pages(reserved, 4, pages.as_ptr()) } as *mut u8;
        assert_eq!(linear as usize, reserved as usize);
        let other = unsafe { xmem_map_physical_pages(std::ptr::null_mut(), 1, pages[2..].as_ptr()) } as *mut u8;
        assert!(!other.is_null());
        unsafe { *other.add(0x40) = 0xC3 };
        assert_eq!(unsafe { *linear.add(2 * P + 0x40) }, 0xC3, "the linear view shares the page");
        assert!(physical_page_write(pages[1] as u64, 0, &[9]));
        assert_eq!(unsafe { *linear.add(P) }, 9);
        unsafe {
            xmem_map_physical_pages(other as *mut c_void, 1, std::ptr::null());
            xmem_map_physical_pages(linear as *mut c_void, 4, std::ptr::null());
            xmem_free_physical_pages(4, pages.as_ptr());
        }
    }

    fn region(va: usize) -> windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(va as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        mbi
    }

    const MEM_MAPPED: u32 = 0x0004_0000;
    const MEM_FREE: u32 = 0x10000;

    #[test]
    fn graphics_24_gib_physical_reservation_is_zero_copy() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        const LEN: usize = 0x6_0000_0000; // 24 GiB, as the title's two big reservations
        let mut n = 8usize;
        let mut pages = [0usize; 8];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0x380, &mut n, pages.as_mut_ptr()) }, 1);
        // Graphics kind (xmem_flags 0x3), protect 0x801, MEM_LARGE_PAGES | MEM_PHYSICAL | MEM_RESERVE.
        let base = unsafe { xmem_virtual_alloc(std::ptr::null(), LEN, 0x2040_2000, 0x3, 0x801) } as usize;
        assert_ne!(base, 0);
        assert_eq!(region(base).State, MEM_RESERVE);
        assert!(!committed(base) && !committed(base + LEN - P));

        // The title's pattern: one page at several single-page slots far apart (no two of
        // them adjacent), each its own call.
        let slots = [7usize, 0x1_2345, 0x5_0000 - 3, 0x2_0000];
        for &k in &slots {
            let va = (base + k * P) as *mut c_void;
            assert_eq!(unsafe { xmem_map_physical_pages(va, 1, pages[..1].as_ptr()) }, va);
            assert_eq!(region(va as usize).Type, MEM_MAPPED, "slot {k:#x} is a section view, not a copy");
        }
        let at = |k: usize| (base + k * P) as *mut u8;
        unsafe { *at(slots[0]).add(0x1234) = 0x6B };
        for &k in &slots[1..] {
            assert_eq!(unsafe { *at(k).add(0x1234) }, 0x6B, "write through VA A, read through VA B");
        }
        assert!(physical_page_write(pages[0] as u64, 0x10, &[0xDE, 0xAD]));
        assert_eq!(unsafe { std::slice::from_raw_parts(at(slots[3]).add(0x10), 2) }, &[0xDE, 0xAD]);

        // Non-contiguous pages in one call (pages 5, 2, 7) and a contiguous run (3, 4).
        let scatter = [pages[5], pages[2], pages[7]];
        let s0 = 0x3_0000usize;
        assert_eq!(unsafe { xmem_map_physical_pages(at(s0) as *mut c_void, 3, scatter.as_ptr()) } as usize, at(s0) as usize);
        let run = 0x3_0010usize;
        assert_eq!(unsafe { xmem_map_physical_pages(at(run) as *mut c_void, 2, pages[3..].as_ptr()) } as usize, at(run) as usize);
        for (i, &pg) in [pages[5], pages[2], pages[7], pages[3], pages[4]].iter().enumerate() {
            let va = if i < 3 { at(s0 + i) } else { at(run + i - 3) };
            unsafe { *va.add(0x40) = 0x90 + i as u8 };
            let mut got = [0u8];
            assert!(physical_page_read(pg as u64, 0x40, &mut got));
            assert_eq!(got[0], 0x90 + i as u8, "slot {i} writes reach its page");
        }
        // Alias page 2 again elsewhere: it shows the byte written through the scatter slot.
        let again = 0x4_0000usize;
        unsafe { xmem_map_physical_pages(at(again) as *mut c_void, 1, pages[2..].as_ptr()) };
        assert_eq!(unsafe { *at(again).add(0x40) }, 0x91);

        // Remap one slot to another page: it now shows that page; the old page keeps its bytes.
        unsafe { xmem_map_physical_pages(at(slots[1]) as *mut c_void, 1, pages[6..].as_ptr()) };
        unsafe { *at(slots[1]).add(0x1234) = 0x11 };
        let mut got = [0u8];
        assert!(physical_page_read(pages[6] as u64, 0x1234, &mut got));
        assert_eq!(got[0], 0x11);
        assert_eq!(unsafe { *at(slots[0]).add(0x1234) }, 0x6B, "page 0 untouched by the remap");

        // Unmap (NULL array) one slot: no access there, the other aliases keep the page.
        unsafe { xmem_map_physical_pages(at(slots[2]) as *mut c_void, 1, std::ptr::null()) };
        assert!(!committed(at(slots[2]) as usize));
        assert_eq!(unsafe { *at(slots[3]).add(0x1234) }, 0x6B);

        // Releasing the reservation frees all 24 GiB: no view, no placeholder piece is left.
        assert_eq!(unsafe { win32_virtual_free(base as *mut c_void, 0, MEM_RELEASE) }, 1);
        let mut va = base;
        while va < base + LEN {
            let m = region(va);
            assert_eq!(m.State, MEM_FREE, "{:#x} is free", va - base);
            va = m.BaseAddress as usize + m.RegionSize;
        }
        unsafe { xmem_free_physical_pages(8, pages.as_ptr()) };
    }

    #[test]
    fn title_placeholder_pieces_take_shared_views() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        let mut n = 6usize;
        let mut pages = [0usize; 6];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0x280, &mut n, pages.as_mut_ptr()) }, 1);
        // The title's own placeholder (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER), split into two
        // pieces with its own VirtualFree calls, then each piece made MEM_PHYSICAL.
        let parent = unsafe { xmem_virtual_alloc(std::ptr::null(), 10 * P, 0x42000, 0x7, PAGE_NOACCESS) } as usize;
        assert_ne!(parent, 0);
        assert_eq!(unsafe { win32_virtual_free(parent as *mut c_void, 4 * P, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) }, 1);
        let a = unsafe { xmem_virtual_alloc(parent as *const c_void, 4 * P, 0x2040_6000, 0x27, 0x2404) } as usize;
        let b = unsafe { xmem_virtual_alloc((parent + 4 * P) as *const c_void, 6 * P, 0x2040_6000, 0x27, 0x1004) } as usize;
        assert_eq!((a, b), (parent, parent + 4 * P));
        assert!(!committed(a) && !committed(b), "a physical piece holds nothing until mapped");
        // A whole-piece map (as the title maps its 752-page piece), and an alias of the same
        // pages elsewhere.
        assert_eq!(unsafe { xmem_map_physical_pages(a as *mut c_void, 4, pages.as_ptr()) } as usize, a);
        assert_eq!(region(a).Type, MEM_MAPPED);
        let alias = unsafe { xmem_map_physical_pages((b + P) as *mut c_void, 2, pages[2..].as_ptr()) } as usize;
        assert_eq!(alias, b + P);
        unsafe { *((a + 3 * P + 5) as *mut u8) = 0x4E };
        assert_eq!(unsafe { *((b + 2 * P + 5) as *const u8) }, 0x4E, "two pieces share page 3");
        // Giving piece b back as a placeholder, then the whole parent away.
        assert_eq!(unsafe { win32_virtual_free(b as *mut c_void, 6 * P, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) }, 1);
        assert_eq!(region(b).State, MEM_RESERVE);
        assert_eq!(region(b).RegionSize, 6 * P, "piece b is one placeholder again");
        assert_eq!(unsafe { win32_virtual_free(a as *mut c_void, 0, MEM_RELEASE) }, 1);
        assert_eq!(region(a).State, MEM_FREE);
        assert_eq!(unsafe { win32_virtual_free(b as *mut c_void, 0, MEM_RELEASE) }, 1);
        assert_eq!(region(b).State, MEM_FREE);
        unsafe { xmem_free_physical_pages(6, pages.as_ptr()) };
    }

    #[test]
    fn mem_reset_is_safe_noop_preserving_contents() {
        const MEM_RESET: u32 = 0x0008_0000;
        const MEM_RESET_UNDO: u32 = 0x0100_0000;
        let ptr = unsafe { win32_virtual_alloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        unsafe {
            *(ptr as *mut u64) = 0xDEAD_BEEF_CAFE_BABEu64;
            assert_eq!(win32_virtual_alloc(ptr, 65536, MEM_RESET, PAGE_READWRITE), ptr);
            assert_eq!(win32_virtual_alloc(ptr, 65536, MEM_RESET_UNDO, PAGE_READWRITE), ptr);
            assert_eq!(xmem_virtual_alloc(ptr, 65536, MEM_RESET, 0, PAGE_READWRITE), ptr);
            assert_eq!(*(ptr as *const u64), 0xDEAD_BEEF_CAFE_BABEu64);
            assert_eq!(win32_virtual_free(ptr, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn tier1_private_write_watch_reports_exact_4k_slices_and_cleans_up_on_free() {
        const P: usize = PHYSICAL_PAGE_BYTES; // 64 KiB
        // 1. Private XMemVirtualAlloc (MEM_RESERVE | MEM_COMMIT) is tracked with MEM_WRITE_WATCH.
        let len = 4 * P;
        let base = unsafe { xmem_virtual_alloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, 0x23, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        assert!(hamlet_d3d12x::sys::is_write_watched(base), "private XMemVirtualAlloc must be write-watched");
        // Drain any initial state, then touch exact 4 KiB slices: page 0 slice 0 & 3, page 2 slice 15.
        let _ = hamlet_d3d12x::sys::poll_write_watch_range_4k(base, len);
        unsafe {
            *(base as *mut u8) = 0xAA;
            *((base + 3 * 4096 + 17) as *mut u8) = 0xBB;
            *((base + 2 * P + 15 * 4096 + 99) as *mut u8) = 0xCC;
        }
        let dirty = hamlet_d3d12x::sys::poll_write_watch_range_4k(base, len);
        let hp0 = (base as u64) >> 16;
        assert_eq!(
            dirty,
            vec![(hp0, (1u16 << 0) | (1u16 << 3)), (hp0 + 2, 1u16 << 15)],
            "GetWriteWatch must report exact 4 KiB sub-page slices"
        );
        // WRITE_WATCH_FLAG_RESET clears dirty state so a second poll sees nothing.
        assert!(hamlet_d3d12x::sys::poll_write_watch_range_4k(base, len).is_empty());

        // Freeing unregisters cleanly without leaking entries.
        assert_eq!(unsafe { win32_virtual_free(base as *mut c_void, 0, MEM_RELEASE) }, 1);
        assert!(!hamlet_d3d12x::sys::is_write_watched(base), "VirtualFree must unregister write-watch range");

        // 2. XMemAlloc is also write-watched and unregistered on XMemFree.
        let xa = unsafe { xmem_alloc(2 * P, 0) } as usize;
        assert_ne!(xa, 0);
        assert!(hamlet_d3d12x::sys::is_write_watched(xa));
        let _ = hamlet_d3d12x::sys::poll_write_watch_range_4k(xa, 2 * P);
        unsafe { *((xa + 5 * 4096) as *mut u8) = 0x55 };
        assert_eq!(
            hamlet_d3d12x::sys::poll_write_watch_range_4k(xa, 2 * P),
            vec![((xa as u64) >> 16, 1u16 << 5)]
        );
        unsafe { xmem_free(xa as *mut c_void, 0) };
        assert!(!hamlet_d3d12x::sys::is_write_watched(xa));

        // 3. Placeholder reservations & section views must NEVER be registered as MEM_WRITE_WATCH.
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let ph = unsafe { xmem_virtual_alloc(std::ptr::null(), 4 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(ph, 0);
        assert!(!hamlet_d3d12x::sys::is_write_watched(ph), "placeholder reservation must not use MEM_WRITE_WATCH");
        let mapped = unsafe { xmem_map_physical_pages(ph as *mut c_void, 2, pages.as_ptr()) } as usize;
        assert_eq!(mapped, ph);
        assert!(!hamlet_d3d12x::sys::is_write_watched(mapped), "section view must not use MEM_WRITE_WATCH");
        assert_eq!(unsafe { win32_virtual_free(ph as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(2, pages.as_ptr()) };
    }

    #[test]
    fn tier2_map_before_stream_directstorage_coherency_and_deferred_pool_free() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        let mut n = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);

        // 1. Eagerly mapped whole-pool `cpu_view` is immediately PAGE_READWRITE at allocation time.
        let (pool_id, cpu_view_base) = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, idx) = g.locate(pages[0] as u64).expect("pool located");
            assert_eq!(idx, 0);
            let pool = g.phys_pools.get(&pid).expect("pool present");
            assert_ne!(pool.cpu_view, 0, "cpu_view must be mapped eagerly at XMemAllocatePhysicalPages");
            assert_eq!(region(pool.cpu_view).Protect & 0xFF, PAGE_READWRITE);
            (pid, pool.cpu_view)
        };
        let _ = pool_id;

        // 2. Map page 0 at two distinct placeholder section aliases BEFORE DirectStorage writes.
        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 8 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let va_a = resv + P;
        let va_b = resv + 4 * P;
        assert_eq!(unsafe { xmem_map_physical_pages(va_a as *mut c_void, 1, pages[..1].as_ptr()) } as usize, va_a);
        assert_eq!(unsafe { xmem_map_physical_pages(va_b as *mut c_void, 1, pages[..1].as_ptr()) } as usize, va_b);

        // Both section aliases and `cpu_view` resolve to the EXACT SAME canonical PhysicalPageKey.
        let canon_cv = hamlet_d3d12x::mirror_sync::canonical_host_page((cpu_view_base as u64) >> 16);
        let canon_a = hamlet_d3d12x::mirror_sync::canonical_host_page((va_a as u64) >> 16);
        let canon_b = hamlet_d3d12x::mirror_sync::canonical_host_page((va_b as u64) >> 16);
        assert_eq!(canon_a, canon_cv);
        assert_eq!(canon_b, canon_cv);

        // 3. Map page 0 into Vulkan VramMirrorPool via CopyPageMappings-style remap while STILL ZERO.
        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(hamlet_d3d12x::mirror_sync::canonical_page_resolver());
        let mirror = hamlet_vk::VramMirrorPool::new_with_config(&vk, cfg);
        assert!(mirror.is_enabled());
        let mut host_mem = hamlet_vk::host_mem::HostMemoryImporter::new(&vk);
        host_mem.import_region(&vk, cpu_view_base as *const u8, 4 * P).unwrap();
        let mut pt = hamlet_vk::page_table::VkPageTable::new(&vk).unwrap();

        let cmd_pool = unsafe {
            vk.device.create_command_pool(
                &hamlet_vk::ash::vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(hamlet_vk::ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &hamlet_vk::ash::vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(hamlet_vk::ash::vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &hamlet_vk::ash::vk::CommandBufferBeginInfo::default()
                        .flags(hamlet_vk::ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        let remaps = [hamlet_vk::GuestPageRemap {
            dst_page: hamlet_vk::page_table::HIGH_FIRST + 64,
            src_page: 0,
            count: 1,
            constant: false,
            src_host: cpu_view_base as u64,
        }];
        pt.record_remaps_with_mirror(cmd, &remaps, &|h, l| host_mem.resolve_buffer_for_remap(h, l), &mirror);
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mirror.on_submit(0);
        mirror.on_slot_complete(0);

        // Drain any stale dirty entries from earlier tests.
        let _ = hamlet_d3d12x::mirror_sync::drain_tier2_dirty_pages();

        // 4. DirectStorage streams asset bytes AFTER CopyPageMappings mapped the page (4D-4A race!).
        let streamed = vec![0x42u8; P];
        assert!(physical_page_write(pages[0] as u64, 0, &streamed));
        let refreshed = hamlet_d3d12x::mirror_sync::with_tier2_dirty_pages(|dirty| {
            assert!(dirty.contains(&canon_cv.0), "Tier 2 atomic bitmap must contain page 0");
            unsafe { mirror.sync_tier2_dirty_pages(dirty) }
        });
        assert!(refreshed >= 1);

        // Both section aliases AND `cpu_view` observe the newly streamed `0x42` in GDDR6 VRAM!
        let mut rb_a = vec![0u8; 256];
        let mut rb_b = vec![0u8; 256];
        assert!(mirror.overlay_mirrored_reads(va_a as u64, &mut rb_a));
        assert!(mirror.overlay_mirrored_reads(va_b as u64, &mut rb_b));
        assert!(rb_a.iter().all(|&b| b == 0x42));
        assert!(rb_b.iter().all(|&b| b == 0x42));

        // 5. Hamlet-initiated host write (`XgCopy` / BVH / `CpuCopyAtExecute`) through section alias `va_b`.
        unsafe { std::ptr::write_bytes(va_b as *mut u8, 0x99, P) };
        hamlet_d3d12x::mirror_sync::mark_host_range_tier2_dirty(va_b as u64, P as u64);
        let refreshed2 = hamlet_d3d12x::mirror_sync::with_tier2_dirty_pages(|dirty| {
            assert!(dirty.contains(&canon_cv.0));
            unsafe { mirror.sync_tier2_dirty_pages(dirty) }
        });
        assert!(refreshed2 >= 1);
        assert!(mirror.overlay_mirrored_reads(va_a as u64, &mut rb_a));
        assert!(rb_a.iter().all(|&b| b == 0x99));
        assert!(mirror.stats().tier2_upload_pages >= 2);

        // Clean up Vulkan objects before testing deferred pool free.
        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        drop(pt);
        mirror.destroy();
        drop(host_mem);
        vk.validation.assert_clean().unwrap();

        // 6. Deferred pool free: with GPU epoch mode active, `xmem_free_physical_pages` keeps
        //    `cpu_view` alive until referencing GPU submission epochs retire.
        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        hamlet_d3d12x::mirror_sync::set_gpu_epoch_mode(true);
        let before_pending = hamlet_d3d12x::mirror_sync::pending_deferred_pool_frees();
        assert_eq!(unsafe { xmem_free_physical_pages(4, pages.as_ptr()) }, 1);
        assert_eq!(
            hamlet_d3d12x::mirror_sync::pending_deferred_pool_frees(),
            before_pending + 1,
            "pool free must be deferred while GPU epochs are active"
        );
        // `cpu_view` is still committed while in-flight GPU epochs haven't retired yet.
        assert_eq!(region(cpu_view_base).State, MEM_COMMIT);
        // Advance GPU submissions & retire epochs -> deferred pool unmaps and closes cleanly.
        let mut last_ep = 0u64;
        for _ in 0..=hamlet_vk::swapchain::FRAMES_IN_FLIGHT {
            last_ep = hamlet_d3d12x::mirror_sync::note_gpu_submit();
        }
        let released = hamlet_d3d12x::mirror_sync::advance_completed_gpu_epoch(last_ep);
        assert!(released >= 1, "retired epoch must release deferred pool free");
        assert_eq!(region(cpu_view_base).State, MEM_FREE, "cpu_view must be unmapped after epoch retirement");
        hamlet_d3d12x::mirror_sync::set_gpu_epoch_mode(false);
    }

    #[test]
    fn tier3_multi_alias_veh_storm_strict_rearm_hot_demotion_and_readfile_guard() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        const P: usize = PHYSICAL_PAGE_BYTES;
        let _veh = install_mirror_veh();

        let mut n = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon0 = (cpu_view_base as u64) >> 16;
        let canon1 = canon0 + 1;

        // 1. Multi-alias write protection traps writes through ANY alias VA (including newly mapped aliases).
        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 12 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let alias_a = resv + P;
        let alias_b = resv + 3 * P;
        let alias_c = resv + 5 * P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias_a as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias_a);
        assert_eq!(unsafe { xmem_map_physical_pages(alias_b as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias_b);

        let mut mirror_copy = vec![0u8; P];
        hamlet_d3d12x::mirror_sync::arm_tier3_for_canonical_pages(&[canon0], |hp| {
            unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_copy.as_mut_ptr(), P) };
            true
        });
        assert_eq!(region(alias_a).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(cpu_view_base).Protect & 0xFF, PAGE_READWRITE, "pool.cpu_view must stay PAGE_READWRITE");

        // Newly mapped alias C for an already-armed physical page automatically inherits PAGE_READONLY!
        assert_eq!(unsafe { xmem_map_physical_pages(alias_c as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias_c);
        assert_eq!(region(alias_c).Protect & 0xFF, PAGE_READONLY, "new alias must synchronize with active RO state");

        // Write through alias B -> lock-free VEH catches write fault, unprotects 64 KiB, sets dirty.
        let (wf0, _, _, _) = hamlet_d3d12x::mirror_sync::veh_coherency_stats();
        unsafe { *((alias_b + 0x100) as *mut u64) = 0x1122_3344_5566_7788 };
        let (wf1, _, _, _) = hamlet_d3d12x::mirror_sync::veh_coherency_stats();
        assert!(wf1 > wf0, "write through alias B must be trapped by first-priority lock-free VEH");
        let (refreshed, demoted) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(10, |hp| {
            if hp == canon0 {
                unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_copy.as_mut_ptr(), P) };
                true
            } else {
                false
            }
        });
        assert_eq!((refreshed, demoted), (1, 0));
        assert_eq!(u64::from_le_bytes(mirror_copy[0x100..0x108].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READONLY, "re-arm must restore PAGE_READONLY on all aliases");

        // Write through newly mapped alias C is also trapped and synced.
        unsafe { *((alias_c + 0x200) as *mut u64) = 0xAABB_CCDD_EEFF_0011 };
        let (refreshed_c, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(20, |hp| {
            if hp == canon0 {
                unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_copy.as_mut_ptr(), P) };
                true
            } else {
                false
            }
        });
        assert_eq!(refreshed_c, 1);
        assert_eq!(u64::from_le_bytes(mirror_copy[0x200..0x208].try_into().unwrap()), 0xAABB_CCDD_EEFF_0011);

        // 2. Hot-writer auto-demotion after > 3 consecutive fault frames (frames 100, 101, 102, 103).
        let mut saw_demotion = false;
        for f in 100u64..=103 {
            unsafe { *((alias_a + 0x300) as *mut u64) = f };
            let (_, d) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(f, |hp| {
                if hp == canon0 {
                    unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_copy.as_mut_ptr(), P) };
                    true
                } else {
                    false
                }
            });
            if d > 0 {
                saw_demotion = true;
            }
        }
        assert!(saw_demotion, "> 3 consecutive fault frames must auto-demote hot writer");
        assert!(hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon0));
        assert_eq!(region(alias_a).Protect & 0xFF, PAGE_READWRITE);
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READWRITE);
        // Subsequent writes incur ZERO VEH faults and still sync unconditionally.
        let (wf_before_hot, _, _, _) = hamlet_d3d12x::mirror_sync::veh_coherency_stats();
        unsafe { *((alias_a + 0x300) as *mut u64) = 0xDEAD_BEEF };
        let (wf_after_hot, _, _, _) = hamlet_d3d12x::mirror_sync::veh_coherency_stats();
        assert_eq!(wf_before_hot, wf_after_hot, "demoted hot writer must incur 0 VEH write faults");
        let (refreshed_hot, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(104, |hp| {
            if hp == canon0 {
                unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_copy.as_mut_ptr(), P) };
                true
            } else {
                false
            }
        });
        assert_eq!(refreshed_hot, 1);
        assert_eq!(u64::from_le_bytes(mirror_copy[0x300..0x308].try_into().unwrap()), 0xDEAD_BEEF);

        // 2b. Unchanged hot-writer page skips redundant copies (refreshed == 0) and auto-rearms
        //     back to PAGE_READONLY after TIER3_COLD_REARM_FRAMES consecutive unchanged frames!
        for k in 0..hamlet_d3d12x::mirror_sync::TIER3_COLD_REARM_FRAMES {
            let (r_cold, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(105 + k as u64, |hp| {
                if hp == canon0 {
                    unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_copy.as_mut_ptr(), P) };
                    true
                } else {
                    false
                }
            });
            assert_eq!(r_cold, 0, "unchanged hot-writer page must skip redundant 64 KiB VRAM copy on frame +{k}");
        }
        assert!(
            !hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon0),
            "cold hot-writer page must exit hot demotion after TIER3_COLD_REARM_FRAMES unchanged frames"
        );
        assert_eq!(
            region(alias_a).Protect & 0xFF,
            PAGE_READONLY,
            "cold hot-writer page must automatically re-arm PAGE_READONLY"
        );
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READONLY);

        // 3. Kernel I/O ReadFile guard into a PAGE_READONLY section view (page 1): succeeds with 0 ERROR_NOACCESS.
        let alias_io = resv + 7 * P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias_io as *mut c_void, 1, pages[1..2].as_ptr()) } as usize, alias_io);
        let mut mirror_io = vec![0u8; P];
        hamlet_d3d12x::mirror_sync::arm_tier3_for_canonical_pages(&[canon1], |hp| {
            unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_io.as_mut_ptr(), P) };
            true
        });
        assert_eq!(region(alias_io).Protect & 0xFF, PAGE_READONLY);
        let tmp_path = std::env::temp_dir().join(format!("hamlet_m7v1_io_guard_{}.bin", std::process::id()));
        let io_payload = b"HAMLET_M7V1_KERNEL_READFILE_COHERENCY_OK!";
        std::fs::write(&tmp_path, io_payload).unwrap();
        {
            use std::os::windows::io::AsRawHandle;
            let f = std::fs::File::open(&tmp_path).unwrap();
            let mut got = 0u32;
            let ok = unsafe {
                hook_read_file(
                    f.as_raw_handle() as HANDLE,
                    alias_io as *mut c_void,
                    io_payload.len() as u32,
                    &mut got,
                    std::ptr::null_mut(),
                )
            };
            assert_ne!(ok, 0, "hook_read_file into write-protected section view must succeed (zero ERROR_NOACCESS)");
            assert_eq!(got as usize, io_payload.len());
        }
        let _ = std::fs::remove_file(&tmp_path);
        let (refreshed_io, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(200, |hp| {
            if hp == canon1 {
                unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, mirror_io.as_mut_ptr(), P) };
                true
            } else {
                false
            }
        });
        assert!(refreshed_io >= 1);
        assert_eq!(&mirror_io[..io_payload.len()], io_payload);

        // 4. Multi-thread concurrent write storm + concurrent XMem map/unmap + strict re-arm race check.
        //    Uses page 2 (fresh, not demoted) mapped at two aliases, while a separate thread hammers
        //    XMem map/unmap on page 3 (holding XMEM mutex!) and the sync thread repeatedly runs strict re-arm.
        let canon2 = canon0 + 2;
        let storm_a = resv + 8 * P;
        let storm_b = resv + 9 * P;
        let map_slot = resv + 10 * P;
        assert_eq!(unsafe { xmem_map_physical_pages(storm_a as *mut c_void, 1, pages[2..3].as_ptr()) } as usize, storm_a);
        assert_eq!(unsafe { xmem_map_physical_pages(storm_b as *mut c_void, 1, pages[2..3].as_ptr()) } as usize, storm_b);
        let mut storm_mirror = vec![0u8; P];
        hamlet_d3d12x::mirror_sync::arm_tier3_for_canonical_pages(&[canon2], |hp| {
            unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, storm_mirror.as_mut_ptr(), P) };
            true
        });

        let stop = Arc::new(AtomicBool::new(false));
        let final_a = Arc::new(AtomicU64::new(0));
        let final_b = Arc::new(AtomicU64::new(0));

        // Writer thread 1 hammering alias A
        let stop1 = Arc::clone(&stop);
        let fa = Arc::clone(&final_a);
        let t_w1 = std::thread::spawn(move || {
            let mut v = 1u64;
            while !stop1.load(Ordering::Relaxed) {
                unsafe { std::ptr::write_volatile(storm_a as *mut u64, v) };
                fa.store(v, Ordering::Release);
                v += 1;
            }
        });
        // Writer thread 2 hammering alias B
        let stop2 = Arc::clone(&stop);
        let fb = Arc::clone(&final_b);
        let t_w2 = std::thread::spawn(move || {
            let mut v = 1u64;
            while !stop2.load(Ordering::Relaxed) {
                unsafe { std::ptr::write_volatile((storm_b + 8) as *mut u64, v) };
                fb.store(v, Ordering::Release);
                v += 1;
            }
        });
        // XMem churn thread acquiring XMEM lock continuously via map/unmap on page 3 (Deadlock Rule #4 proof!)
        let stop3 = Arc::clone(&stop);
        let page3 = pages[3];
        let t_xmem = std::thread::spawn(move || {
            let arr = [page3];
            while !stop3.load(Ordering::Relaxed) {
                unsafe {
                    let _ = xmem_map_physical_pages(map_slot as *mut c_void, 1, arr.as_ptr());
                    let _ = xmem_map_physical_pages(map_slot as *mut c_void, 1, std::ptr::null());
                }
            }
        });

        // Repeatedly run strict re-arm on non-consecutive frame IDs (so page 2 stays in RO mode
        // throughout the concurrent write storm!), ensuring both writers actually execute under storm.
        let mut step = 0u64;
        while step < 40 || final_a.load(Ordering::Acquire) < 200 || final_b.load(Ordering::Acquire) < 200 {
            let _ = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(500 + step * 5, |hp| {
                if hp == canon2 {
                    unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, storm_mirror.as_mut_ptr(), P) };
                    true
                } else {
                    false
                }
            });
            step += 1;
            std::thread::yield_now();
            if step > 5000 {
                break;
            }
        }
        stop.store(true, Ordering::Release);
        t_w1.join().unwrap();
        t_w2.join().unwrap();
        t_xmem.join().unwrap();

        // One final drain after writers stop MUST capture the exact final written values (0 dropped stores!).
        let _ = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(1000, |hp| {
            if hp == canon2 {
                unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, storm_mirror.as_mut_ptr(), P) };
                true
            } else {
                false
            }
        });
        let got_a = u64::from_le_bytes(storm_mirror[0..8].try_into().unwrap());
        let got_b = u64::from_le_bytes(storm_mirror[8..16].try_into().unwrap());
        assert_eq!(got_a, final_a.load(Ordering::Acquire), "strict re-arm must never drop a concurrent store on alias A");
        assert_eq!(got_b, final_b.load(Ordering::Acquire), "strict re-arm must never drop a concurrent store on alias B");
        assert!(got_a > 0 && got_b > 0);

        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon0);
        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon1);
        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon2);
        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(4, pages.as_ptr()) };
    }

    #[test]
    fn ticket05_vram_gpu_dirty_noaccess_veh_readback_and_ping_pong_demotion() {
        use std::sync::Arc;
        const P: usize = PHYSICAL_PAGE_BYTES;
        let _veh = install_mirror_veh();

        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon0 = (cpu_view_base as u64) >> 16;

        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 4 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let alias = resv + P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias);

        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(hamlet_d3d12x::mirror_sync::canonical_page_resolver());
        let mirror = Arc::new(hamlet_vk::VramMirrorPool::new_with_config(&vk, cfg));
        assert!(mirror.is_enabled());
        hamlet_d3d12x::mirror_sync::set_active_vram_mirror(Some(Arc::clone(&mirror)));

        let init = vec![0x01u8; P];
        let _ = mirror.mirror_full_host_pages(cpu_view_base as u64, &init, &|_| vec![600]);
        let (rebar_buf, rebar_off, _) = mirror.resolve_bda_range(cpu_view_base as u64, P as u64).unwrap();

        let cmd_pool = unsafe {
            vk.device.create_command_pool(
                &hamlet_vk::ash::vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(hamlet_vk::ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &hamlet_vk::ash::vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(hamlet_vk::ash::vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        // Execute 3 GPU-write -> PAGE_NOACCESS -> CPU-read-fault cycles:
        // each cycle reads exact GPU bytes via HOST_CACHED staging without deadlock, and the 3rd
        // cycle auto-demotes to PinnedHost in a native mem_type=3 Spill Slab!
        for iter in 1..=hamlet_vk::vram_mirror::PING_PONG_DEMOTE_THRESHOLD {
            let pattern = 0xDEAD_0000u32 + iter as u32;
            unsafe {
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &hamlet_vk::ash::vk::CommandBufferBeginInfo::default()
                            .flags(hamlet_vk::ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
                vk.device.cmd_fill_buffer(cmd, rebar_buf, rebar_off, P as u64, pattern);
                let b = [hamlet_vk::ash::vk::MemoryBarrier2::default()
                    .src_stage_mask(hamlet_vk::ash::vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(hamlet_vk::ash::vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(hamlet_vk::ash::vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        hamlet_vk::ash::vk::AccessFlags2::MEMORY_READ
                            | hamlet_vk::ash::vk::AccessFlags2::MEMORY_WRITE,
                    )];
                vk.device
                    .cmd_pipeline_barrier2(cmd, &hamlet_vk::ash::vk::DependencyInfo::default().memory_barriers(&b));
                vk.device.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();

            let dirty = mirror.mark_gpu_write_range(cpu_view_base as u64, P as u64);
            assert_eq!(dirty, vec![(canon0, 0xFFFF)]);
            hamlet_d3d12x::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&dirty);
            assert_eq!(region(alias).Protect & 0xFF, PAGE_NOACCESS, "title alias must be PAGE_NOACCESS");
            assert_eq!(region(cpu_view_base).Protect & 0xFF, PAGE_READWRITE, "pool.cpu_view must stay PAGE_READWRITE");

            // Title CPU read on PAGE_NOACCESS alias traps into lock-free VEH -> HOST_CACHED readback!
            let observed = unsafe { std::ptr::read_volatile(alias as *const u32) };
            assert_eq!(observed, pattern, "VEH readback must deliver exact GPU-written dword on iter {iter}");
            let observed_tail = unsafe { std::ptr::read_volatile((alias + P - 4) as *const u32) };
            assert_eq!(observed_tail, pattern);
        }

        assert_eq!(
            mirror.page_owner_state(hamlet_vk::PhysicalPageKey(canon0)),
            Some(hamlet_vk::PageOwnerState::PinnedHost)
        );
        assert_eq!(
            mirror.page_backing(hamlet_vk::PhysicalPageKey(canon0)),
            Some(hamlet_vk::MirrorBacking::Spill)
        );
        assert_eq!(region(alias).Protect & 0xFF, PAGE_READWRITE, "PinnedHost demotion restores PAGE_READWRITE");

        mirror.destroy();
        hamlet_d3d12x::mirror_sync::set_active_vram_mirror(None);
        hamlet_d3d12x::mirror_sync::disarm_all_for_canonical_page(canon0);
        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        vk.validation.assert_clean().unwrap();

        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(2, pages.as_ptr()) };
    }

    /// Regression test for the live-gate deadlock: concurrent `POOL_REGISTRY.write()` churn
    /// (`register_section_view` / `unregister_section_view`) while another thread holds
    /// `with_tier2_dirty_pages` (`POOL_REGISTRY.read()`) and calls `canonical_host_page` +
    /// `VramMirrorPool::sync_tier2_dirty_pages` (and `arm_tier3_for_canonical_pages` /
    /// `sync_tier3_and_rearm`) must complete with ZERO deadlock.
    #[test]
    fn m7v1_lockfree_canonical_page_no_deadlock_under_pool_registry_churn() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        const P: usize = PHYSICAL_PAGE_BYTES;

        let mut n = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let (pool_id, cpu_view_base) = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            (pid, g.phys_pools[&pid].cpu_view)
        };
        let canon0 = (cpu_view_base as u64) >> 16;

        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 4 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let alias_a = resv + P;
        let alias_b = resv + 2 * P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias_a as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias_a);

        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(hamlet_d3d12x::mirror_sync::canonical_page_resolver());
        let mirror = Arc::new(hamlet_vk::VramMirrorPool::new_with_config(&vk, cfg));
        assert!(mirror.is_enabled());

        let init = vec![0x33u8; P];
        let _ = mirror.mirror_full_host_pages(cpu_view_base as u64, &init, &|_| vec![700]);
        assert_eq!(
            hamlet_d3d12x::mirror_sync::canonical_host_page((alias_a as u64) >> 16),
            hamlet_vk::PhysicalPageKey(canon0)
        );
        assert_eq!(
            hamlet_d3d12x::mirror_sync::resolve_pool_cpu_view_addr(alias_a as u64 + 0x123),
            Some(cpu_view_base as u64 + 0x123)
        );
        assert_eq!(
            hamlet_d3d12x::mirror_sync::resolve_pool_cpu_view_addr(cpu_view_base as u64 + 0x456),
            Some(cpu_view_base as u64 + 0x456)
        );

        let stop = Arc::new(AtomicBool::new(false));
        let stop_churn = Arc::clone(&stop);
        let churn_thread = std::thread::spawn(move || {
            let mut iters = 0u64;
            while !stop_churn.load(Ordering::Acquire) {
                hamlet_d3d12x::mirror_sync::register_section_view(alias_b, P, pool_id, 0);
                let _ = hamlet_d3d12x::mirror_sync::canonical_host_page((alias_b as u64) >> 16);
                hamlet_d3d12x::mirror_sync::unregister_section_view(alias_b, P);
                iters += 1;
                if iters % 64 == 0 {
                    std::thread::yield_now();
                }
            }
            iters
        });

        // Stress `with_tier2_dirty_pages` (holds `POOL_REGISTRY.read()`) calling into
        // `sync_tier2_dirty_pages` (acquires `mirror.inner.read()` -> `canonical_host_page`),
        // which previously deadlocked immediately on Windows SRWLOCK whenever a writer queued!
        let mut total_refreshed = 0usize;
        for iter in 0..500u64 {
            let payload = [(iter & 0xFF) as u8; 64];
            assert!(physical_page_write(pages[0] as u64, 0, &payload));
            let n_ref = hamlet_d3d12x::mirror_sync::with_tier2_dirty_pages(|dirty| {
                let _ = hamlet_d3d12x::mirror_sync::canonical_host_page((alias_a as u64) >> 16);
                let _ = hamlet_d3d12x::mirror_sync::resolve_pool_cpu_view_addr(alias_a as u64);
                unsafe { mirror.sync_tier2_dirty_pages(dirty) }
            });
            total_refreshed += n_ref;
            if iter % 32 == 0 {
                let _ = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(iter + 1, |hp| unsafe {
                    mirror.sync_tier3_page(hp)
                });
            }
        }

        stop.store(true, Ordering::Release);
        let churn_iters = churn_thread.join().unwrap();
        assert!(churn_iters > 0);
        assert!(total_refreshed >= 500, "all Tier 2 dirty syncs must complete cleanly");

        mirror.destroy();
        vk.validation.assert_clean().unwrap();
        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(4, pages.as_ptr()) };
    }

    /// Regression test for sibling-alias `PAGE_NOACCESS` recovery when `slot.prot_mode` has
    /// already transitioned out of `PROT_MODE_GPU_NOACCESS` (e.g. `POOL_REGISTRY.try_read()` was
    /// contended during another alias's readback), plus full-page DirectStorage overwrite on a
    /// `VramGpuDirty` page.
    #[test]
    fn m7v1_sibling_alias_noaccess_recovery_and_full_overwrite() {
        use std::sync::Arc;
        use windows_sys::Win32::System::Memory::VirtualProtect;
        const P: usize = PHYSICAL_PAGE_BYTES;
        let _veh = install_mirror_veh();

        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon0 = (cpu_view_base as u64) >> 16;

        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 4 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let alias_a = resv + P;
        let alias_b = resv + 2 * P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias_a as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias_a);
        assert_eq!(unsafe { xmem_map_physical_pages(alias_b as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias_b);

        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(hamlet_d3d12x::mirror_sync::canonical_page_resolver());
        let mirror = Arc::new(hamlet_vk::VramMirrorPool::new_with_config(&vk, cfg));
        assert!(mirror.is_enabled());
        hamlet_d3d12x::mirror_sync::set_active_vram_mirror(Some(Arc::clone(&mirror)));

        let mut init = vec![0u8; P];
        init[0..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        let _ = mirror.mirror_full_host_pages(cpu_view_base as u64, &init, &|_| vec![710]);
        unsafe { std::ptr::copy_nonoverlapping(init.as_ptr(), cpu_view_base as *mut u8, P) };

        // Case A: `slot.prot_mode == PROT_MODE_TIER3_RO`, sibling `alias_b` left `PAGE_NOACCESS`.
        hamlet_d3d12x::mirror_sync::arm_tier3_for_canonical_pages(&[canon0], |_| true);
        let mut old = 0u32;
        assert_ne!(unsafe { VirtualProtect(alias_b as *const c_void, P, PAGE_NOACCESS, &mut old) }, 0);
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_NOACCESS);
        let got_ro = unsafe { std::ptr::read_volatile(alias_b as *const u32) };
        assert_eq!(got_ro, 0xCAFE_BABE, "VEH must recover sibling PAGE_NOACCESS under PROT_MODE_TIER3_RO");
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READONLY);

        // Case B: `slot.prot_mode == PROT_MODE_RW`, sibling `alias_b` left `PAGE_NOACCESS` (read + write).
        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon0);
        assert_ne!(unsafe { VirtualProtect(alias_b as *const c_void, P, PAGE_NOACCESS, &mut old) }, 0);
        let got_rw_read = unsafe { std::ptr::read_volatile(alias_b as *const u32) };
        assert_eq!(got_rw_read, 0xCAFE_BABE, "VEH must recover sibling PAGE_NOACCESS read under PROT_MODE_RW");
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READWRITE);

        assert_ne!(unsafe { VirtualProtect(alias_b as *const c_void, P, PAGE_NOACCESS, &mut old) }, 0);
        unsafe { std::ptr::write_volatile(alias_b as *mut u32, 0x1234_5678) };
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_READWRITE);
        assert_eq!(unsafe { std::ptr::read_volatile(alias_a as *const u32) }, 0x1234_5678);

        // Case C: Full-page DirectStorage overwrite on a `VramGpuDirty` page clears `VramGpuDirty`
        // and unprotects title aliases without a GPU readback stall so Tier 2 upload succeeds.
        let dirty = mirror.mark_gpu_write_range(cpu_view_base as u64, P as u64);
        assert_eq!(dirty, vec![(canon0, 0xFFFF)]);
        hamlet_d3d12x::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&dirty);
        assert_eq!(region(alias_a).Protect & 0xFF, PAGE_NOACCESS);
        assert_eq!(region(alias_b).Protect & 0xFF, PAGE_NOACCESS);

        let streamed = vec![0x5Au8; P];
        assert!(physical_page_write(pages[0] as u64, 0, &streamed));
        assert_eq!(
            mirror.page_owner_state(hamlet_vk::PhysicalPageKey(canon0)),
            Some(hamlet_vk::PageOwnerState::VramClean)
        );
        assert_ne!(region(alias_a).Protect & 0xFF, PAGE_NOACCESS);
        assert_ne!(region(alias_b).Protect & 0xFF, PAGE_NOACCESS);
        let refreshed = hamlet_d3d12x::mirror_sync::with_tier2_dirty_pages(|d| unsafe {
            mirror.sync_tier2_dirty_pages(d)
        });
        assert!(refreshed >= 1, "full-page DirectStorage overwrite must upload in Tier 2");
        let mut check_vram = vec![0u8; P];
        assert!(mirror.overlay_mirrored_reads(cpu_view_base as u64, &mut check_vram));
        assert_eq!(check_vram[0], 0x5A);
        assert_eq!(check_vram[P - 1], 0x5A);

        mirror.destroy();
        hamlet_d3d12x::mirror_sync::set_active_vram_mirror(None);
        hamlet_d3d12x::mirror_sync::disarm_all_for_canonical_page(canon0);
        vk.validation.assert_clean().unwrap();

        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(2, pages.as_ptr()) };
    }

    /// Regression test for Fix 3: a physical pool page demoted to `PinnedHost` (Spill Slab)
    /// inside the lock-free VEH on a CPU write fault must keep BOTH the faulting write AND all
    /// subsequent CPU writes through its title alias coherent in the Spill Slab via
    /// `take_newly_demoted_pages` + `keep_pool_page_hot_sync` + `tier3_hot_slots` with ZERO faults.
    #[test]
    fn pool_page_demoted_to_pinned_host_spill_slab_stays_coherent_via_tier3_hot_slots() {
        use std::sync::Arc;
        const P: usize = PHYSICAL_PAGE_BYTES;
        let _veh = install_mirror_veh();

        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon0 = (cpu_view_base as u64) >> 16;

        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 4 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let alias = resv + P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias as *mut c_void, 1, pages[..1].as_ptr()) } as usize, alias);

        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(hamlet_d3d12x::mirror_sync::canonical_page_resolver());
        let mirror = Arc::new(hamlet_vk::VramMirrorPool::new_with_config(&vk, cfg));
        assert!(mirror.is_enabled());
        hamlet_d3d12x::mirror_sync::set_active_vram_mirror(Some(Arc::clone(&mirror)));

        let init = vec![0x33u8; P];
        let _ = mirror.mirror_full_host_pages(cpu_view_base as u64, &init, &|_| vec![740]);
        hamlet_d3d12x::mirror_sync::arm_tier3_for_canonical_pages(&[canon0], |hp| unsafe {
            mirror.sync_tier3_page(hp)
        });
        let (rebar_buf, rebar_off, _) = mirror
            .resolve_bda_range(cpu_view_base as u64, P as u64)
            .expect("page 0 resident in ReBAR");
        let cmd_pool = unsafe {
            vk.device.create_command_pool(
                &hamlet_vk::ash::vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(hamlet_vk::ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &hamlet_vk::ash::vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(hamlet_vk::ash::vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        // Trigger ping-pong demotion to `PinnedHost` (Spill Slab), with the final cycle faulting
        // on a CPU WRITE (`0xCAFE_1111`) so the faulting write lands AFTER `demote_to_pinned_host`.
        for iter in 1..=hamlet_vk::vram_mirror::PING_PONG_DEMOTE_THRESHOLD {
            let pattern = 0xABCD_0000u32 + iter as u32;
            unsafe {
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &hamlet_vk::ash::vk::CommandBufferBeginInfo::default()
                            .flags(hamlet_vk::ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
                vk.device.cmd_fill_buffer(cmd, rebar_buf, rebar_off, P as u64, pattern);
                let b = [hamlet_vk::ash::vk::MemoryBarrier2::default()
                    .src_stage_mask(hamlet_vk::ash::vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(hamlet_vk::ash::vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(hamlet_vk::ash::vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        hamlet_vk::ash::vk::AccessFlags2::MEMORY_READ
                            | hamlet_vk::ash::vk::AccessFlags2::MEMORY_WRITE,
                    )];
                vk.device
                    .cmd_pipeline_barrier2(cmd, &hamlet_vk::ash::vk::DependencyInfo::default().memory_barriers(&b));
                vk.device.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();

            let dirty = mirror.mark_gpu_write_range(cpu_view_base as u64, P as u64);
            assert_eq!(dirty, vec![(canon0, 0xFFFF)]);
            hamlet_d3d12x::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&dirty);

            if iter < hamlet_vk::vram_mirror::PING_PONG_DEMOTE_THRESHOLD {
                let observed = unsafe { std::ptr::read_volatile(alias as *const u32) };
                assert_eq!(observed, pattern);
            } else {
                // Final cycle: CPU WRITE fault triggers `demote_to_pinned_host`, then writes `0xCAFE_1111`.
                unsafe { std::ptr::write_volatile(alias as *mut u32, 0xCAFE_1111) };
                // Tail dword from the GPU write must still be preserved in Host Shadow!
                let tail = unsafe { std::ptr::read_volatile((alias + P - 4) as *const u32) };
                assert_eq!(tail, pattern);
            }
        }

        assert_eq!(
            mirror.page_owner_state(hamlet_vk::PhysicalPageKey(canon0)),
            Some(hamlet_vk::PageOwnerState::PinnedHost)
        );
        assert_eq!(
            mirror.page_backing(hamlet_vk::PhysicalPageKey(canon0)),
            Some(hamlet_vk::MirrorBacking::Spill)
        );
        let newly_demoted = mirror.take_newly_demoted_pages();
        assert!(newly_demoted.contains(&canon0), "demoted pool page must be reported by take_newly_demoted_pages");
        for hp in newly_demoted {
            hamlet_d3d12x::mirror_sync::keep_pool_page_hot_sync(hp);
        }
        assert!(hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon0));

        // Next frame sync must upload the faulting write (`0xCAFE_1111`) into the Spill Slab!
        let (refreshed, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(10, |hp| unsafe {
            mirror.sync_tier3_page(hp)
        });
        assert!(refreshed >= 1);
        let mut rb = vec![0u8; P];
        assert!(mirror.overlay_mirrored_reads(cpu_view_base as u64, &mut rb));
        assert_eq!(u32::from_le_bytes(rb[0..4].try_into().unwrap()), 0xCAFE_1111);

        // Subsequent CPU writes through the title alias must incur ZERO VEH faults and stay
        // byte-exact in the Spill Slab across frames via `tier3_hot_slots`.
        let (wf_before, rf_before, _, _) = hamlet_d3d12x::mirror_sync::veh_coherency_stats();
        for (f, val) in [(11u64, 0xBEEF_2222u32), (12u64, 0x1234_5678u32)] {
            unsafe { std::ptr::write_volatile(alias as *mut u32, val) };
            let (r, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(f, |hp| unsafe {
                mirror.sync_tier3_page(hp)
            });
            assert!(r >= 1);
            assert!(mirror.overlay_mirrored_reads(cpu_view_base as u64, &mut rb));
            assert_eq!(u32::from_le_bytes(rb[0..4].try_into().unwrap()), val);
        }
        let (wf_after, rf_after, _, _) = hamlet_d3d12x::mirror_sync::veh_coherency_stats();
        assert_eq!(wf_after, wf_before, "hot Spill Slab pool page must incur ZERO VEH write faults");
        assert_eq!(rf_after, rf_before, "hot Spill Slab pool page must incur ZERO VEH readback faults");

        mirror.destroy();
        hamlet_d3d12x::mirror_sync::set_active_vram_mirror(None);
        hamlet_d3d12x::mirror_sync::disarm_all_for_canonical_page(canon0);
        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        vk.validation.assert_clean().unwrap();

        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(2, pages.as_ptr()) };
    }

    /// Concurrent Windows stress test for kernel I/O (`hook_read_file` sync + overlapped) vs
    /// Tier 3 `sync_tier3_and_rearm` (`VirtualProtect(PAGE_READONLY)`):
    /// 1. Deterministic pending-IRP overlapped test via a real Windows named pipe: proves
    ///    `hook_read_file` preserves `ERROR_IO_PENDING` (`GetLastError() == 997`), permanently
    ///    marks the target page `hot_writer_demoted`, never lets concurrent `sync_tier3_and_rearm`
    ///    re-arm `PAGE_READONLY` while the kernel IRP is pending, and delivers byte-exact data
    ///    into both the section view and Tier 3 mirror copy when the IRP completes.
    /// 2. Multi-thread storm: a presenter thread hammers `sync_tier3_and_rearm` on non-consecutive
    ///    frame IDs while 2 worker threads perform hundreds of synchronous and overlapped
    ///    `hook_read_file` calls into `PAGE_READONLY`-armed section views, asserting 0
    ///    `ERROR_NOACCESS`, 100% byte integrity, and 0 deadlocks.
    #[test]
    fn m7v1_concurrent_kernel_readfile_vs_tier3_rearm_no_noaccess_and_preserves_last_error() {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[repr(C)]
        struct Overlapped {
            internal: usize,
            internal_high: usize,
            offset: u32,
            offset_high: u32,
            h_event: HANDLE,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateEventW(
                attrs: *const c_void,
                manual_reset: i32,
                initial_state: i32,
                name: *const u16,
            ) -> HANDLE;
            fn ResetEvent(h: HANDLE) -> i32;
            fn CreateNamedPipeA(
                name: *const u8,
                open_mode: u32,
                pipe_mode: u32,
                max_instances: u32,
                out_buf_size: u32,
                in_buf_size: u32,
                default_timeout: u32,
                security: *const c_void,
            ) -> HANDLE;
            fn CreateFileA(
                name: *const u8,
                access: u32,
                share: u32,
                security: *const c_void,
                disposition: u32,
                flags: u32,
                template: HANDLE,
            ) -> HANDLE;
            fn WriteFile(
                file: HANDLE,
                buf: *const c_void,
                bytes_to_write: u32,
                bytes_written: *mut u32,
                overlapped: *mut c_void,
            ) -> i32;
        }

        const P: usize = PHYSICAL_PAGE_BYTES;
        const ERROR_IO_PENDING: u32 = 997;
        const ERROR_NOACCESS: u32 = 998;
        const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
        const FILE_SHARE_ALL: u32 = 0x1 | 0x2 | 0x4;
        const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
        const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
        const GENERIC_READ: u32 = 0x8000_0000;
        const OPEN_EXISTING: u32 = 3;

        let _veh = install_mirror_veh();

        let mut n = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon0 = (cpu_view_base as u64) >> 16;
        let canon1 = canon0 + 1;
        let canon2 = canon0 + 2;
        let canon3 = canon0 + 3;

        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 8 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let sync_alias_a = resv + P;
        let sync_alias_a2 = resv + 2 * P;
        let sync_alias_b = resv + 3 * P;
        let ov_file_alias = resv + 4 * P;
        let ov_pipe_alias = resv + 5 * P;

        assert_eq!(
            unsafe { xmem_map_physical_pages(sync_alias_a as *mut c_void, 1, pages[0..1].as_ptr()) } as usize,
            sync_alias_a
        );
        assert_eq!(
            unsafe { xmem_map_physical_pages(sync_alias_a2 as *mut c_void, 1, pages[0..1].as_ptr()) } as usize,
            sync_alias_a2
        );
        assert_eq!(
            unsafe { xmem_map_physical_pages(sync_alias_b as *mut c_void, 1, pages[1..2].as_ptr()) } as usize,
            sync_alias_b
        );
        assert_eq!(
            unsafe { xmem_map_physical_pages(ov_file_alias as *mut c_void, 1, pages[2..3].as_ptr()) } as usize,
            ov_file_alias
        );
        assert_eq!(
            unsafe { xmem_map_physical_pages(ov_pipe_alias as *mut c_void, 1, pages[3..4].as_ptr()) } as usize,
            ov_pipe_alias
        );

        let mirror_bufs = Arc::new(Mutex::new(vec![vec![0u8; P]; 4]));
        {
            let mb = Arc::clone(&mirror_bufs);
            hamlet_d3d12x::mirror_sync::arm_tier3_for_canonical_pages(&[canon0, canon1, canon2, canon3], |hp| {
                if hp >= canon0 && hp < canon0 + 4 {
                    let idx = (hp - canon0) as usize;
                    let mut g = mb.lock().unwrap();
                    unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, g[idx].as_mut_ptr(), P) };
                    true
                } else {
                    false
                }
            });
        }
        assert_eq!(region(sync_alias_a).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(sync_alias_a2).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(sync_alias_b).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(ov_file_alias).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(ov_pipe_alias).Protect & 0xFF, PAGE_READONLY);

        // Part 1: Deterministic pending-IRP overlapped ReadFile via a named pipe.
        {
            let pipe_name = format!(
                "\\\\.\\pipe\\hamlet_m7v1_ov_pending_{}_{}\0",
                std::process::id(),
                canon3
            );
            let server = unsafe {
                CreateNamedPipeA(
                    pipe_name.as_ptr(),
                    PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                    PIPE_TYPE_BYTE,
                    1,
                    8192,
                    8192,
                    0,
                    std::ptr::null(),
                )
            };
            assert_ne!(server, INVALID_HANDLE_VALUE, "CreateNamedPipeA failed");
            let client = unsafe {
                CreateFileA(
                    pipe_name.as_ptr(),
                    GENERIC_READ,
                    0,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    std::ptr::null_mut(),
                )
            };
            assert_ne!(client, INVALID_HANDLE_VALUE, "CreateFileA pipe client failed");

            let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            assert!(!ev.is_null());
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: ev,
            };
            const PIPE_LEN: usize = 4096;
            let ok = unsafe {
                hook_read_file(
                    client,
                    ov_pipe_alias as *mut c_void,
                    PIPE_LEN as u32,
                    std::ptr::null_mut(),
                    (&mut ov as *mut Overlapped).cast::<c_void>(),
                )
            };
            let err = unsafe { GetLastError() };
            assert_eq!(ok, 0, "overlapped pipe ReadFile before write must pend");
            assert_eq!(
                err, ERROR_IO_PENDING,
                "hook_read_file MUST preserve GetLastError() == ERROR_IO_PENDING (997), got {err}"
            );
            assert!(
                hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon3),
                "overlapped ReadFile must permanently mark target page hot_writer_demoted"
            );

            // Hammer sync_tier3_and_rearm while the overlapped IRP is STILL PENDING in the kernel!
            for f in 10u64..20 {
                let mb = Arc::clone(&mirror_bufs);
                let _ = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(f * 5, |hp| {
                    if hp >= canon0 && hp < canon0 + 4 {
                        let idx = (hp - canon0) as usize;
                        let mut g = mb.lock().unwrap();
                        unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, g[idx].as_mut_ptr(), P) };
                        true
                    } else {
                        false
                    }
                });
                assert_eq!(
                    region(ov_pipe_alias).Protect & 0xFF,
                    PAGE_READWRITE,
                    "sync_tier3_and_rearm must NEVER re-arm PAGE_READONLY on overlapped I/O target page"
                );
            }

            // Now complete the pending IRP from the server side; kernel writes directly into ov_pipe_alias.
            let pipe_payload: Vec<u8> = (0..PIPE_LEN).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let mut wrote = 0u32;
            let wok = unsafe {
                WriteFile(
                    server,
                    pipe_payload.as_ptr().cast::<c_void>(),
                    PIPE_LEN as u32,
                    &mut wrote,
                    std::ptr::null_mut(),
                )
            };
            assert_ne!(wok, 0);
            assert_eq!(wrote as usize, PIPE_LEN);

            let mut got = 0u32;
            let gok = unsafe {
                hook_get_overlapped_result(client, (&ov as *const Overlapped).cast::<c_void>(), &mut got, 1)
            };
            let gerr = unsafe { GetLastError() };
            assert_ne!(gok, 0, "pending overlapped ReadFile must complete cleanly (err={gerr})");
            assert_eq!(got as usize, PIPE_LEN);

            let actual = unsafe { std::slice::from_raw_parts(ov_pipe_alias as *const u8, PIPE_LEN) };
            assert_eq!(actual, &pipe_payload[..], "overlapped pipe IRP bytes must match 100%");

            // Next Tier 3 sync must propagate the completed overlapped IRP bytes AND re-arm PAGE_READONLY!
            {
                let mb = Arc::clone(&mirror_bufs);
                let (refreshed, _) = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(200, |hp| {
                    if hp >= canon0 && hp < canon0 + 4 {
                        let idx = (hp - canon0) as usize;
                        let mut g = mb.lock().unwrap();
                        unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, g[idx].as_mut_ptr(), P) };
                        true
                    } else {
                        false
                    }
                });
                assert!(refreshed >= 1);
            }
            assert_eq!(&mirror_bufs.lock().unwrap()[3][..PIPE_LEN], &pipe_payload[..]);
            assert_eq!(
                region(ov_pipe_alias).Protect & 0xFF,
                PAGE_READONLY,
                "completed overlapped IRP page must re-arm PAGE_READONLY instead of staying pinned in tier3_hot_slots"
            );
            assert!(
                !hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon3),
                "completed overlapped IRP must release overlapped_io_count"
            );

            unsafe {
                CloseHandle(ev);
                CloseHandle(client);
                CloseHandle(server);
            }
        }

        // Part 2: 3-thread concurrent storm — presenter thread hammering sync_tier3_and_rearm while
        // 2 worker threads perform hundreds of sync + overlapped hook_read_file calls into RO views.
        let tmp_path = std::env::temp_dir().join(format!("hamlet_m7v1_io_storm_{}.bin", std::process::id()));
        const CHUNK: usize = 16 * 1024;
        const NUM_PATTERNS: usize = 8;
        let mut file_data = vec![0u8; CHUNK * NUM_PATTERNS];
        for p in 0..NUM_PATTERNS {
            for i in 0..CHUNK {
                file_data[p * CHUNK + i] = (((p * 37) ^ (i * 13 + 7)) & 0xFF) as u8;
            }
        }
        std::fs::write(&tmp_path, &file_data).unwrap();
        let file_data = Arc::new(file_data);

        let stop_presenter = Arc::new(AtomicBool::new(false));
        let rearm_iters = Arc::new(AtomicUsize::new(0));
        let presenter_stop = Arc::clone(&stop_presenter);
        let presenter_iters = Arc::clone(&rearm_iters);
        let presenter_mb = Arc::clone(&mirror_bufs);
        let t_presenter = std::thread::spawn(move || {
            let mut step = 0u64;
            while !presenter_stop.load(Ordering::Acquire) {
                // Non-consecutive frame IDs (+5) keep sync pages in PROT_MODE_TIER3_RO so every
                // iteration aggressively tries to re-arm PAGE_READONLY!
                let _ = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(1000 + step * 5, |hp| {
                    if hp >= canon0 && hp < canon0 + 4 {
                        let idx = (hp - canon0) as usize;
                        let mut g = presenter_mb.lock().unwrap();
                        unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, g[idx].as_mut_ptr(), P) };
                        true
                    } else {
                        false
                    }
                });
                step += 1;
                presenter_iters.fetch_add(1, Ordering::Relaxed);
                if step % 32 == 0 {
                    std::thread::yield_now();
                }
            }
        });

        const ITERS_PER_WORKER: usize = 300;
        let noaccess_hits = Arc::new(AtomicUsize::new(0));
        let corrupt_hits = Arc::new(AtomicUsize::new(0));

        // Worker 1: synchronous ReadFile alternating between alias_a and alias_a2 of canon0.
        let path1 = tmp_path.clone();
        let data1 = Arc::clone(&file_data);
        let na1 = Arc::clone(&noaccess_hits);
        let bad1 = Arc::clone(&corrupt_hits);
        let t_w1 = std::thread::spawn(move || {
            use std::io::{Seek, SeekFrom};
            let mut f = std::fs::File::open(&path1).unwrap();
            for iter in 0..ITERS_PER_WORKER {
                let pat = iter % NUM_PATTERNS;
                let off = (pat * CHUNK) as u64;
                f.seek(SeekFrom::Start(off)).unwrap();
                let dst = if iter % 2 == 0 { sync_alias_a } else { sync_alias_a2 };
                let mut got = 0u32;
                let ok = unsafe {
                    hook_read_file(
                        f.as_raw_handle() as HANDLE,
                        dst as *mut c_void,
                        CHUNK as u32,
                        &mut got,
                        std::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_NOACCESS {
                        na1.fetch_add(1, Ordering::Relaxed);
                    }
                    panic!("Worker 1 sync hook_read_file failed on iter {iter} with Win32 err={err}");
                }
                assert_eq!(got as usize, CHUNK);
                let actual = unsafe { std::slice::from_raw_parts(dst as *const u8, CHUNK) };
                if actual != &data1[pat * CHUNK..(pat + 1) * CHUNK] {
                    bad1.fetch_add(1, Ordering::Relaxed);
                }
            }
        });

        // Worker 2: interleaves synchronous ReadFile on canon1 + overlapped ReadFile on canon2.
        let path2 = tmp_path.clone();
        let data2 = Arc::clone(&file_data);
        let na2 = Arc::clone(&noaccess_hits);
        let bad2 = Arc::clone(&corrupt_hits);
        let t_w2 = std::thread::spawn(move || {
            use std::io::{Seek, SeekFrom};
            let mut f_sync = std::fs::File::open(&path2).unwrap();
            let f_ov = std::fs::OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_ALL)
                .custom_flags(FILE_FLAG_OVERLAPPED)
                .open(&path2)
                .unwrap();
            let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            assert!(!ev.is_null());

            for iter in 0..ITERS_PER_WORKER {
                let pat = (iter + 3) % NUM_PATTERNS;
                let off = (pat * CHUNK) as u64;

                // (a) Sync ReadFile into canon1 (stays RO-armed under presenter hammering)
                f_sync.seek(SeekFrom::Start(off)).unwrap();
                let mut got = 0u32;
                let ok = unsafe {
                    hook_read_file(
                        f_sync.as_raw_handle() as HANDLE,
                        sync_alias_b as *mut c_void,
                        CHUNK as u32,
                        &mut got,
                        std::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_NOACCESS {
                        na2.fetch_add(1, Ordering::Relaxed);
                    }
                    panic!("Worker 2 sync hook_read_file failed on iter {iter} with Win32 err={err}");
                }
                assert_eq!(got as usize, CHUNK);
                let actual_sync = unsafe { std::slice::from_raw_parts(sync_alias_b as *const u8, CHUNK) };
                if actual_sync != &data2[pat * CHUNK..(pat + 1) * CHUNK] {
                    bad2.fetch_add(1, Ordering::Relaxed);
                }

                // (b) Overlapped ReadFile into canon2 (permanently demoted, preserves ERROR_IO_PENDING)
                unsafe { ResetEvent(ev) };
                let mut ov = Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: off as u32,
                    offset_high: (off >> 32) as u32,
                    h_event: ev,
                };
                let ok_ov = unsafe {
                    hook_read_file(
                        f_ov.as_raw_handle() as HANDLE,
                        ov_file_alias as *mut c_void,
                        CHUNK as u32,
                        std::ptr::null_mut(),
                        (&mut ov as *mut Overlapped).cast::<c_void>(),
                    )
                };
                if ok_ov == 0 {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_NOACCESS {
                        na2.fetch_add(1, Ordering::Relaxed);
                    }
                    assert_eq!(
                        err, ERROR_IO_PENDING,
                        "Worker 2 overlapped hook_read_file unexpected err={err} on iter {iter}"
                    );
                }
                let mut got_ov = 0u32;
                let gok = unsafe {
                    hook_get_overlapped_result(
                        f_ov.as_raw_handle() as HANDLE,
                        (&ov as *const Overlapped).cast::<c_void>(),
                        &mut got_ov,
                        1,
                    )
                };
                assert_ne!(
                    gok,
                    0,
                    "Worker 2 GetOverlappedResult failed on iter {iter} err={}",
                    unsafe { GetLastError() }
                );
                assert_eq!(got_ov as usize, CHUNK);
                let actual_ov = unsafe { std::slice::from_raw_parts(ov_file_alias as *const u8, CHUNK) };
                if actual_ov != &data2[pat * CHUNK..(pat + 1) * CHUNK] {
                    bad2.fetch_add(1, Ordering::Relaxed);
                }
            }
            unsafe { CloseHandle(ev) };
        });

        t_w1.join().unwrap();
        t_w2.join().unwrap();
        stop_presenter.store(true, Ordering::Release);
        t_presenter.join().unwrap();

        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(noaccess_hits.load(Ordering::Relaxed), 0, "must have ZERO ERROR_NOACCESS hits");
        assert_eq!(corrupt_hits.load(Ordering::Relaxed), 0, "must have 100% exact byte integrity");
        assert!(rearm_iters.load(Ordering::Relaxed) > 0, "presenter thread must have executed sync_tier3_and_rearm");
        assert!(
            !hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon2),
            "completed overlapped ReadFile must NOT permanently pin target page in tier3_hot_slots"
        );
        assert!(
            !hamlet_d3d12x::mirror_sync::is_tier3_hot_writer_demoted(canon0),
            "sync ReadFile target on non-consecutive frames must remain Tier 3 RO-capable"
        );

        // Final drain after storm must leave canon0, canon1, and completed canon2 re-armed PAGE_READONLY!
        {
            let mb = Arc::clone(&mirror_bufs);
            let _ = hamlet_d3d12x::mirror_sync::sync_tier3_and_rearm(999_999, |hp| {
                if hp >= canon0 && hp < canon0 + 4 {
                    let idx = (hp - canon0) as usize;
                    let mut g = mb.lock().unwrap();
                    unsafe { std::ptr::copy_nonoverlapping((hp << 16) as *const u8, g[idx].as_mut_ptr(), P) };
                    true
                } else {
                    false
                }
            });
        }
        assert_eq!(region(sync_alias_a).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(sync_alias_a2).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(sync_alias_b).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(ov_file_alias).Protect & 0xFF, PAGE_READONLY);
        assert_eq!(region(ov_pipe_alias).Protect & 0xFF, PAGE_READONLY);

        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon0);
        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon1);
        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon2);
        hamlet_d3d12x::mirror_sync::disarm_protection_for_canonical_page(canon3);
        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(4, pages.as_ptr()) };
    }

    /// Regression test for Standards Unsafe Defect (#1): `EXTRA_TIER2_DIRTY` private pages are
    /// separated from registered physical-pool `cpu_view` pages via `with_tier2_dirty_pages_split`
    /// so a private page freed by concurrent `VirtualFree` is NEVER raw-copied under `POOL_REGISTRY`,
    /// while live private pages safely copy via `try_read_into` + `sync_tier2_dirty_page_from_slice`.
    #[test]
    fn m7v1_extra_tier2_dirty_private_page_safe_copy_survives_virtual_free() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        let _ = hamlet_d3d12x::mirror_sync::drain_tier2_dirty_pages();

        // Allocate 1 physical pool page + 2 private VirtualAlloc pages (1 freed before sync, 1 live).
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon_pool = (cpu_view_base as u64) >> 16;

        let priv_freed = unsafe { VirtualAlloc(std::ptr::null(), P, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        let priv_live = unsafe { VirtualAlloc(std::ptr::null(), P, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(priv_freed, 0);
        assert_ne!(priv_live, 0);
        let hp_freed = (priv_freed as u64) >> 16;
        let hp_live = (priv_live as u64) >> 16;

        unsafe {
            std::ptr::write_bytes(cpu_view_base as *mut u8, 0xAA, P);
            std::ptr::write_bytes(priv_freed as *mut u8, 0xBB, P);
            std::ptr::write_bytes(priv_live as *mut u8, 0xCC, P);
        }

        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(hamlet_d3d12x::mirror_sync::canonical_page_resolver());
        let mirror = hamlet_vk::VramMirrorPool::new_with_config(&vk, cfg);
        assert!(mirror.is_enabled());

        let init = vec![0u8; P];
        let _ = mirror.mirror_full_host_pages(cpu_view_base as u64, &init, &|_| vec![760]);
        let _ = mirror.mirror_full_host_pages(priv_freed as u64, &init, &|_| vec![761]);
        let _ = mirror.mirror_full_host_pages(priv_live as u64, &init, &|_| vec![762]);

        hamlet_d3d12x::mirror_sync::mark_host_range_tier2_dirty(cpu_view_base as u64, P as u64);
        hamlet_d3d12x::mirror_sync::mark_host_range_tier2_dirty(priv_freed as u64, P as u64);
        hamlet_d3d12x::mirror_sync::mark_host_range_tier2_dirty(priv_live as u64, P as u64);

        // Simulate concurrent `VirtualFree` on the private page BEFORE Tier 2 sync drains!
        assert_ne!(unsafe { VirtualFree(priv_freed as *mut c_void, 0, MEM_RELEASE) }, 0);

        let (pool_refreshed, non_pool) = hamlet_d3d12x::mirror_sync::with_tier2_dirty_pages_split(|pool_t2, non_pool_t2| {
            assert!(pool_t2.contains(&canon_pool), "pool page must drain in pool_t2");
            assert!(!pool_t2.contains(&hp_freed), "private freed page must NEVER appear in pool_t2");
            assert!(!pool_t2.contains(&hp_live), "private live page must NEVER appear in pool_t2");
            assert!(non_pool_t2.contains(&hp_freed));
            assert!(non_pool_t2.contains(&hp_live));
            let n_pool = unsafe { mirror.sync_tier2_dirty_pages(pool_t2) };
            (n_pool, non_pool_t2.to_vec())
        });
        assert!(pool_refreshed >= 1);

        let mut buf = vec![0u8; P];
        let mut live_ok = false;
        let mut freed_skipped = false;
        for hp in non_pool {
            let key = mirror.canonical_key(hp);
            if hamlet_d3d12x::sys::try_read_into((hp << 16) as usize, &mut buf) {
                assert!(mirror.sync_tier2_dirty_page_from_slice(key, &buf));
                if hp == hp_live {
                    live_ok = true;
                }
            } else if hp == hp_freed {
                freed_skipped = true;
            }
        }
        assert!(live_ok, "live private page must upload via try_read_into + sync_tier2_dirty_page_from_slice");
        assert!(freed_skipped, "freed private page must safely return false from try_read_into without UB");

        let mut check_pool = vec![0u8; 64];
        let mut check_live = vec![0u8; 64];
        assert!(mirror.overlay_mirrored_reads(cpu_view_base as u64, &mut check_pool));
        assert!(mirror.overlay_mirrored_reads(priv_live as u64, &mut check_live));
        assert!(check_pool.iter().all(|&b| b == 0xAA));
        assert!(check_live.iter().all(|&b| b == 0xCC));

        mirror.destroy();
        vk.validation.assert_clean().unwrap();
        assert_ne!(unsafe { VirtualFree(priv_live as *mut c_void, 0, MEM_RELEASE) }, 0);
        unsafe { xmem_free_physical_pages(1, pages.as_ptr()) };
    }

    /// Regression test for Standards #2: `arm_gpu_dirty_noaccess_for_pages` serializes with
    /// `TIER3_PROTECT_LOCK` and skips tightening to `PAGE_NOACCESS` while `io_pin_count > 0`,
    /// leaving `PAGE_READWRITE` until kernel I/O completes.
    #[test]
    fn m7v1_arm_gpu_dirty_noaccess_respects_io_pin_count() {
        const P: usize = PHYSICAL_PAGE_BYTES;
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(unsafe { xmem_allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        let cpu_view_base = {
            let g = state().lock().unwrap_or_else(|p| p.into_inner());
            let (pid, _) = g.locate(pages[0] as u64).unwrap();
            g.phys_pools[&pid].cpu_view
        };
        let canon0 = (cpu_view_base as u64) >> 16;

        let resv = unsafe { xmem_virtual_alloc(std::ptr::null(), 2 * P, 0x2040_2000, 0x21, PAGE_READWRITE) } as usize;
        assert_ne!(resv, 0);
        let alias = resv + P;
        assert_eq!(unsafe { xmem_map_physical_pages(alias as *mut c_void, 1, pages.as_ptr()) } as usize, alias);

        // Pin `alias` for synchronous kernel-write I/O (`io_pin_count == 1`).
        let guard = hamlet_d3d12x::mirror_sync::begin_kernel_write_target(alias, P);
        hamlet_d3d12x::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&[(canon0, 0xFFFF)]);
        assert_eq!(
            region(alias).Protect & 0xFF,
            PAGE_READWRITE,
            "arm_gpu_dirty_noaccess_for_pages MUST NOT tighten to PAGE_NOACCESS while io_pin_count > 0"
        );
        guard.finish(P);

        // Once kernel I/O releases the pin (`io_pin_count == 0`), arming `PAGE_NOACCESS` succeeds.
        hamlet_d3d12x::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&[(canon0, 0xFFFF)]);
        assert_eq!(
            region(alias).Protect & 0xFF,
            PAGE_NOACCESS,
            "after KernelIoGuard::finish releases io_pin_count, arm_gpu_dirty_noaccess_for_pages arms PAGE_NOACCESS"
        );

        hamlet_d3d12x::mirror_sync::disarm_all_for_canonical_page(canon0);
        assert_eq!(region(alias).Protect & 0xFF, PAGE_READWRITE);
        assert_eq!(unsafe { win32_virtual_free(resv as *mut c_void, 0, MEM_RELEASE) }, 1);
        unsafe { xmem_free_physical_pages(1, pages.as_ptr()) };
    }
}
