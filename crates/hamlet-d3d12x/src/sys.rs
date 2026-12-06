//! Minimal host OS bindings (kernel32) used by the proxy objects.
//!
//! Declared by hand so this crate needs no extra dependency. Non-Windows builds get
//! portable fallbacks so the crate still compiles and unit-tests there.

use std::ffi::c_void;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetEvent(h: *mut c_void) -> i32;
    fn CreateEventW(attrs: *const c_void, manual_reset: i32, initial: i32, name: *const u16) -> *mut c_void;
    fn CloseHandle(h: *mut c_void) -> i32;
    fn WaitForSingleObject(h: *mut c_void, ms: u32) -> u32;
    fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    fn GetWriteWatch(
        flags: u32,
        base_address: *const c_void,
        region_size: usize,
        addresses: *mut *mut c_void,
        count: *mut usize,
        granularity: *mut u32,
    ) -> u32;
    fn ResetWriteWatch(base_address: *const c_void, region_size: usize) -> u32;
    fn QueryPerformanceCounter(out: *mut i64) -> i32;
    fn QueryPerformanceFrequency(out: *mut i64) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(process: *mut c_void, base: *const c_void, buf: *mut c_void, size: usize, read: *mut usize) -> i32;
    fn WriteProcessMemory(process: *mut c_void, base: *mut c_void, buf: *const c_void, size: usize, written: *mut usize) -> i32;
    fn VirtualQuery(addr: *const c_void, info: *mut MemoryBasicInformation, len: usize) -> usize;
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
    fn GetProcessHeaps(n: u32, heaps: *mut *mut c_void) -> u32;
    fn HeapSummary(heap: *mut c_void, flags: u32, summary: *mut HeapSummaryInfo) -> i32;
    fn GetProcessHeap() -> *mut c_void;
    fn K32GetPerformanceInfo(info: *mut PerformanceInformation, cb: u32) -> i32;
}

/// `PERFORMANCE_INFORMATION` (x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct PerformanceInformation {
    cb: u32,
    commit_total: usize,
    commit_limit: usize,
    commit_peak: usize,
    physical_total: usize,
    physical_available: usize,
    system_cache: usize,
    kernel_total: usize,
    kernel_paged: usize,
    kernel_nonpaged: usize,
    page_size: usize,
    handle_count: u32,
    process_count: u32,
    thread_count: u32,
}

/// System-wide OS memory metrics in MiB: `(commit_total, commit_limit, physical_avail)`.
pub fn system_commit_mib() -> (u64, u64, u64) {
    #[cfg(windows)]
    {
        let mut p = PerformanceInformation { cb: size_of::<PerformanceInformation>() as u32, ..Default::default() };
        if unsafe { K32GetPerformanceInfo(&mut p, p.cb) } != 0 {
            let ps = p.page_size as u64;
            return (
                (p.commit_total as u64).saturating_mul(ps) >> 20,
                (p.commit_limit as u64).saturating_mul(ps) >> 20,
                (p.physical_available as u64).saturating_mul(ps) >> 20,
            );
        }
        (0, 0, 0)
    }
    #[cfg(not(windows))]
    {
        (0, 0, 0)
    }
}

/// Win32 `MEM_WRITE_WATCH`: enables zero-fault kernel 4 KiB dirty-page tracking on private
/// `VirtualAlloc` reservations (`GetWriteWatch(WRITE_WATCH_FLAG_RESET)`).
pub const MEM_WRITE_WATCH: u32 = 0x0020_0000;
/// Win32 `WRITE_WATCH_FLAG_RESET`: atomically resets tracked dirty bits during `GetWriteWatch`.
pub const WRITE_WATCH_FLAG_RESET: u32 = 0x01;

/// Registry of private Win32 `MEM_WRITE_WATCH` allocations (`base -> len`).
///
/// Lock order: strictly a leaf lock (`XMEM` / `HOST_SLAB_ARENA` may call register/unregister
/// while holding their own lock; `poll_all_write_watch_dirty_4k` acquires only this lock in
/// shared read mode and never calls back into `xmem`, `HOST_SLAB_ARENA`, or `hamlet-vk`).
static WRITE_WATCH_RANGES: std::sync::RwLock<std::collections::BTreeMap<usize, usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Register a private `MEM_WRITE_WATCH` allocation `[base, base + len)` for Tier 1 dirty polling.
pub fn register_write_watch_range(base: usize, len: usize) {
    if base == 0 || len == 0 {
        return;
    }
    let mut g = WRITE_WATCH_RANGES.write().unwrap_or_else(|p| p.into_inner());
    g.insert(base, len);
}

/// Unregister any tracked `MEM_WRITE_WATCH` range at `base` or overlapping `[base, base + len)`.
/// Must be called before `VirtualFree(MEM_RELEASE)` so `poll_all_write_watch_dirty_4k` never
/// polls a released address.
pub fn unregister_write_watch_range(base: usize, len: usize) {
    if base == 0 {
        return;
    }
    let mut g = WRITE_WATCH_RANGES.write().unwrap_or_else(|p| p.into_inner());
    if g.remove(&base).is_some() && len == 0 {
        return;
    }
    if len == 0 {
        return;
    }
    let end = base.saturating_add(len);
    let overlapping: Vec<usize> = g
        .iter()
        .filter_map(|(&b, &l)| {
            let b_end = b.saturating_add(l);
            (b < end && b_end > base).then_some(b)
        })
        .collect();
    for b in overlapping {
        g.remove(&b);
    }
}

/// `true` if `addr` lies inside a registered Tier 1 `MEM_WRITE_WATCH` private allocation.
pub fn is_write_watched(addr: usize) -> bool {
    if addr == 0 {
        return false;
    }
    let g = WRITE_WATCH_RANGES.read().unwrap_or_else(|p| p.into_inner());
    g.range(..=addr).next_back().is_some_and(|(&b, &l)| addr - b < l)
}

/// Number of currently tracked Tier 1 `MEM_WRITE_WATCH` private ranges.
pub fn write_watch_range_count() -> usize {
    WRITE_WATCH_RANGES.read().unwrap_or_else(|p| p.into_inner()).len()
}

/// Reset write-watch dirty bits for `[base, base + len)` without reading them.
pub fn reset_write_watch(base: usize, len: usize) -> bool {
    if base == 0 || len == 0 {
        return false;
    }
    #[cfg(windows)]
    unsafe {
        ResetWriteWatch(base as *const c_void, len) == 0
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
        false
    }
}

#[cfg(windows)]
#[inline]
fn for_each_watch_4k_page(addrs: &[*mut c_void], gran: u32, mut emit: impl FnMut(u64, u16)) {
    let step_4k = (gran as usize).max(4096) / 4096;
    let mut last_hp = 0u64;
    let mut last_mask = 0u16;
    for &ptr in addrs {
        let addr = ptr as u64;
        if addr == 0 {
            continue;
        }
        for k in 0..step_4k {
            let a = addr.saturating_add((k as u64) << 12);
            let hp64 = a >> 16;
            let bit = 1u16 << ((a >> 12) & 0xF);
            if hp64 == last_hp {
                last_mask |= bit;
            } else {
                if last_hp != 0 {
                    emit(last_hp, last_mask);
                }
                last_hp = hp64;
                last_mask = bit;
            }
        }
    }
    if last_hp != 0 {
        emit(last_hp, last_mask);
    }
}

#[cfg(windows)]
fn poll_single_write_watch_into(
    base: usize,
    len: usize,
    scratch: &mut Vec<*mut c_void>,
    out: &mut std::collections::HashMap<u64, u16>,
) {
    if base == 0 || len == 0 {
        return;
    }
    const BATCH: usize = 65_536;
    if scratch.len() < BATCH {
        scratch.resize(BATCH, std::ptr::null_mut());
    }
    loop {
        let mut count = scratch.len();
        let mut gran = 0u32;
        // SAFETY: `scratch` is valid for `count` pointers and `base..base+len` is held live under
        // `WRITE_WATCH_RANGES.read()` (or caller-pinned).
        let rc = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                base as *const c_void,
                len,
                scratch.as_mut_ptr(),
                &mut count,
                &mut gran,
            )
        };
        if rc != 0 {
            break;
        }
        for_each_watch_4k_page(&scratch[..count], gran, |hp64, mask| {
            *out.entry(hp64).or_insert(0) |= mask;
        });
        if count < scratch.len() {
            break;
        }
    }
}

/// Poll one `MEM_WRITE_WATCH` range `[base, base + len)` with `WRITE_WATCH_FLAG_RESET`,
/// returning sorted `(host_page_64k, dirty_4k_mask)` entries with zero page faults.
pub fn poll_write_watch_range_4k(base: usize, len: usize) -> Vec<(u64, u16)> {
    #[cfg(windows)]
    {
        let mut scratch = Vec::with_capacity(4096);
        let mut map = std::collections::HashMap::new();
        poll_single_write_watch_into(base, len, &mut scratch, &mut map);
        let mut out: Vec<(u64, u16)> = map.into_iter().collect();
        out.sort_unstable_by_key(|&(hp, _)| hp);
        out
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
        Vec::new()
    }
}

/// Poll all registered Tier 1 `MEM_WRITE_WATCH` private allocations with `WRITE_WATCH_FLAG_RESET`
/// while holding the write-watch registry read lock across `f(&dirty_4k)`, guaranteeing no
/// concurrent `VirtualFree(MEM_RELEASE)` can unmap any polled range while `f` reads its 4 KiB slices.
pub fn with_write_watch_dirty_4k<R>(f: impl FnOnce(&[(u64, u16)]) -> R) -> R {
    #[cfg(windows)]
    {
        let g = WRITE_WATCH_RANGES.read().unwrap_or_else(|p| p.into_inner());
        if g.is_empty() {
            drop(g);
            return f(&[]);
        }
        let mut scratch = Vec::new();
        let mut map = std::collections::HashMap::new();
        for (&base, &len) in g.iter() {
            poll_single_write_watch_into(base, len, &mut scratch, &mut map);
        }
        let mut out: Vec<(u64, u16)> = map.into_iter().collect();
        out.sort_unstable_by_key(|&(hp, _)| hp);
        let r = f(&out);
        drop(g);
        r
    }
    #[cfg(not(windows))]
    {
        f(&[])
    }
}

/// Poll one `MEM_WRITE_WATCH` sub-range `[base, base + len)` with `WRITE_WATCH_FLAG_RESET`
/// directly into `out` (coalescing consecutive 4 KiB pages on the same 64 KiB page with zero
/// `HashMap` hashing or allocations). Safe to invoke concurrently on disjoint 64 KiB-aligned
/// sub-ranges while holding `WRITE_WATCH_RANGES.read()`.
pub fn poll_write_watch_subrange_into(base: usize, len: usize, out: &mut Vec<(u64, u16)>) {
    out.clear();
    if base == 0 || len == 0 {
        return;
    }
    #[cfg(windows)]
    {
        use std::cell::RefCell;
        thread_local! {
            static TL_ADDRS: RefCell<Vec<*mut c_void>> = const { RefCell::new(Vec::new()) };
        }
        TL_ADDRS.with(|cell| {
            let mut scratch = cell.borrow_mut();
            const BATCH: usize = 65_536;
            if scratch.len() < BATCH {
                scratch.resize(BATCH, std::ptr::null_mut());
            }
            loop {
                let mut count = scratch.len();
                let mut gran = 0u32;
                // SAFETY: `scratch` is valid for `count` pointers and `[base, base + len)` is
                // pinned live by the caller holding `WRITE_WATCH_RANGES.read()`.
                let rc = unsafe {
                    GetWriteWatch(
                        WRITE_WATCH_FLAG_RESET,
                        base as *const c_void,
                        len,
                        scratch.as_mut_ptr(),
                        &mut count,
                        &mut gran,
                    )
                };
                if rc != 0 {
                    break;
                }
                for_each_watch_4k_page(&scratch[..count], gran, |hp64, mask| {
                    if let Some(last) = out.last_mut()
                        && last.0 == hp64
                    {
                        last.1 |= mask;
                    } else {
                        out.push((hp64, mask));
                    }
                });
                if count < scratch.len() {
                    break;
                }
            }
        });
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
    }
}

/// Hold `WRITE_WATCH_RANGES.read()`, filter registered ranges via `filter_ranges` to the active
/// resident 64 KiB-aligned sub-ranges (1 range per active `VirtualAlloc` to avoid extra kernel
/// `GetWriteWatch(RESET)` TLB shootdowns), and invoke `f(&active)` while `WRITE_WATCH_RANGES.read()`
/// pins all allocations live.
pub fn with_write_watch_active_chunks<R>(
    filter_ranges: impl FnOnce(&[(usize, usize)]) -> Vec<(usize, usize)>,
    f: impl FnOnce(&[(usize, usize)]) -> R,
) -> R {
    #[cfg(windows)]
    {
        let g = WRITE_WATCH_RANGES.read().unwrap_or_else(|p| p.into_inner());
        if g.is_empty() {
            drop(g);
            return f(&[]);
        }
        let all: Vec<(usize, usize)> = g.iter().map(|(&b, &l)| (b, l)).collect();
        let active = filter_ranges(&all);
        if active.is_empty() {
            drop(g);
            return f(&[]);
        }
        // Keep 1 `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` per active `VirtualAlloc` range instead of
        // splitting into many small chunks (each `GetWriteWatch(RESET)` triggers a Windows kernel
        // TLB shootdown across all cores).
        let r = f(&active);
        drop(g);
        r
    }
    #[cfg(not(windows))]
    {
        let _ = filter_ranges;
        f(&[])
    }
}

/// Poll all registered Tier 1 `MEM_WRITE_WATCH` private allocations with `WRITE_WATCH_FLAG_RESET`
/// and return `(host_page_64k, dirty_4k_mask)` pairs with zero page faults.
pub fn poll_all_write_watch_dirty_4k() -> Vec<(u64, u16)> {
    with_write_watch_dirty_4k(|dirty| dirty.to_vec())
}

/// Registered `xmem` whole-pool `cpu_view` host mappings (`base -> len`), tracked so
/// `memory_census` can separate double-mapped `cpu_view` aliases from title section views.
static XMEM_CPU_VIEWS: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

pub fn register_xmem_cpu_view(base: usize, len: usize) {
    if base != 0 && len != 0 {
        XMEM_CPU_VIEWS.lock().unwrap_or_else(|p| p.into_inner()).insert(base, len);
    }
}

pub fn unregister_xmem_cpu_view(base: usize) {
    if base != 0 {
        XMEM_CPU_VIEWS.lock().unwrap_or_else(|p| p.into_inner()).remove(&base);
    }
}

pub fn xmem_cpu_view_bytes() -> u64 {
    XMEM_CPU_VIEWS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .values()
        .map(|&v| v as u64)
        .sum()
}

/// `HEAP_SUMMARY` (x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct HeapSummaryInfo {
    cb: u32,
    allocated: usize,
    committed: usize,
    reserved: usize,
    max_reserve: usize,
}

/// Every NT heap of the process: `(handle, allocated, committed, is the default process heap)`,
/// largest committed first (m6 p3h memory census).
pub fn heap_summaries() -> Vec<(usize, u64, u64, bool)> {
    #[cfg(windows)]
    {
        let mut hs = vec![std::ptr::null_mut(); 256];
        let n = unsafe { GetProcessHeaps(hs.len() as u32, hs.as_mut_ptr()) } as usize;
        let def = unsafe { GetProcessHeap() };
        let mut out = Vec::new();
        for &h in hs.iter().take(n.min(256)) {
            let mut s = HeapSummaryInfo { cb: size_of::<HeapSummaryInfo>() as u32, ..Default::default() };
            if unsafe { HeapSummary(h, 0, &mut s) } != 0 {
                out.push((h as usize, s.allocated as u64, s.committed as u64, h == def));
            }
        }
        out.sort_by(|a, b| b.2.cmp(&a.2));
        out
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// `PROCESS_MEMORY_COUNTERS_EX` (x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set: usize,
    working_set: usize,
    quota_peak_paged_pool: usize,
    quota_paged_pool: usize,
    quota_peak_non_paged_pool: usize,
    quota_non_paged_pool: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
    private_usage: usize,
}

/// Process memory census (m6 p3h): `[working set, peak working set, private bytes]`, then the
/// committed bytes of the whole user address space by region type `[private, mapped, image]`
/// and the region count. The walk visits every region (tens of thousands with the title's
/// page views), so call it off the present thread or rarely.
pub fn memory_census(walk: bool) -> ([u64; 3], [u64; 3], u64) {
    #[cfg(windows)]
    {
        let mut c = ProcessMemoryCounters { cb: size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
        let proc = if ok { [c.working_set as u64, c.peak_working_set as u64, c.private_usage as u64] } else { [0; 3] };
        let mut by_type = [0u64; 3];
        let mut regions = 0u64;
        if walk {
            let mut addr = 0x10000usize;
            while addr < 0x7FFF_FFFF_0000 {
                let mut m = MemoryBasicInformation::default();
                let n = unsafe { VirtualQuery(addr as *const c_void, &mut m, size_of::<MemoryBasicInformation>()) };
                if n != size_of::<MemoryBasicInformation>() || m.region_size == 0 {
                    break;
                }
                regions += 1;
                if m.state == 0x1000 {
                    match m.kind {
                        0x20000 => by_type[0] += m.region_size as u64,
                        0x40000 => by_type[1] += m.region_size as u64,
                        0x100_0000 => by_type[2] += m.region_size as u64,
                        _ => {}
                    }
                }
                addr = m.base_address.saturating_add(m.region_size);
            }
        }
        (proc, by_type, regions)
    }
    #[cfg(not(windows))]
    {
        let _ = walk;
        ([0; 3], [0; 3], 0)
    }
}

/// The `n` allocations (by `AllocationBase`) with the most committed private bytes:
/// `(allocation base, committed bytes, regions, protect of the first committed region)`.
pub fn largest_private_allocations(n: usize) -> Vec<(usize, u64, u32, u32)> {
    #[cfg(windows)]
    {
        let mut by_base: std::collections::HashMap<usize, (u64, u32, u32)> = std::collections::HashMap::new();
        let mut addr = 0x10000usize;
        while addr < 0x7FFF_FFFF_0000 {
            let mut m = MemoryBasicInformation::default();
            let got = unsafe { VirtualQuery(addr as *const c_void, &mut m, size_of::<MemoryBasicInformation>()) };
            if got != size_of::<MemoryBasicInformation>() || m.region_size == 0 {
                break;
            }
            if m.state == 0x1000 && m.kind == 0x20000 {
                let e = by_base.entry(m.allocation_base).or_insert((0, 0, m.protect));
                e.0 += m.region_size as u64;
                e.1 += 1;
            }
            addr = m.base_address.saturating_add(m.region_size);
        }
        let mut v: Vec<(usize, u64, u32, u32)> = by_base.into_iter().map(|(b, (s, r, p))| (b, s, r, p)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v.truncate(n);
        v
    }
    #[cfg(not(windows))]
    {
        let _ = n;
        Vec::new()
    }
}

/// Load the DLL at `path` and return the address of its export `symbol` (NUL-terminated).
/// `None` if either is missing. The module stays loaded for the life of the process.
pub fn load_library_symbol(path: &std::ffi::OsStr, symbol: &[u8]) -> Option<usize> {
    if symbol.last() != Some(&0) {
        return None;
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.encode_wide().chain(std::iter::once(0)).collect();
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let p = unsafe { GetProcAddress(module, symbol.as_ptr()) };
        (!p.is_null()).then_some(p as usize)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        None
    }
}

/// `MEMORY_BASIC_INFORMATION` (x64, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryBasicInformation {
    pub base_address: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub kind: u32,
}

const MEM_COMMIT: u32 = 0x1000;
const MEM_IMAGE: u32 = 0x0100_0000;
const MEM_MAPPED: u32 = 0x0004_0000;
const PAGE_GUARD: u32 = 0x100;
/// `PAGE_NOCACHE | PAGE_WRITECOMBINE`: caching modifiers, irrelevant to writability.
const PAGE_CACHE_MODIFIERS: u32 = 0x200 | 0x400;

/// A committed, read-write, non-image page run as GPU-visible title memory.
pub fn is_gpu_importable(m: &MemoryBasicInformation) -> bool {
    let p = m.protect & !PAGE_CACHE_MODIFIERS;
    m.state == MEM_COMMIT && m.kind != MEM_IMAGE && m.protect & PAGE_GUARD == 0 && matches!(p, 0x04 | 0x40)
}

/// Whether a read (or write, when `is_write`) of `addr` would succeed under its current page
/// protection: committed, no guard page, and a readable / writable base protection. Used by the
/// VEH to recognise faults another thread already resolved.
pub fn access_permitted(addr: usize, is_write: bool) -> bool {
    let Some((state, prot, _, _)) = query_region(addr) else {
        return false;
    };
    if state != MEM_COMMIT || prot & PAGE_GUARD != 0 {
        return false;
    }
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    let base = prot & 0xFF;
    let writable = matches!(
        base,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    );
    writable || (!is_write && matches!(base, PAGE_READONLY | PAGE_EXECUTE_READ))
}

/// `(State, Protect, Type, RegionSize)` of the region at `addr` (`VirtualQuery`; diagnostics and
/// the VEH's lock-free protection checks).
pub fn query_region(addr: usize) -> Option<(u32, u32, u32, usize)> {
    #[cfg(windows)]
    {
        let mut m = MemoryBasicInformation::default();
        let n = unsafe { VirtualQuery(addr as *const c_void, &mut m, size_of::<MemoryBasicInformation>()) };
        (n == size_of::<MemoryBasicInformation>()).then_some((m.state, m.protect, m.kind, m.region_size))
    }
    #[cfg(not(windows))]
    {
        let _ = addr;
        None
    }
}

/// Placeholder reservations the title's memory manager (`hamlet-hle` `xmem`) backs with one
/// section view per physical page run: `base -> len`. Neighbouring views of one such
/// reservation are separate allocations but one piece of title memory.
static TITLE_RESERVATIONS: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Adoption counters: runs that stopped at a mapped neighbour from another allocation (outside
/// one title reservation), and adoptions refused because they reach Hamlet's own mappings.
pub static RUN_CROSS_ALLOC_STOPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RUN_OWN_STOPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record a title placeholder reservation (see [`TITLE_RESERVATIONS`]).
pub fn register_title_reservation(base: usize, len: usize) {
    if base != 0 && len != 0 {
        TITLE_RESERVATIONS.lock().unwrap_or_else(|p| p.into_inner()).insert(base, len);
    }
}

/// Forget the title reservation at `base`.
pub fn unregister_title_reservation(base: usize) {
    TITLE_RESERVATIONS.lock().unwrap_or_else(|p| p.into_inner()).remove(&base);
}

/// Title reservations no CPU access ever reaches (`MEM_PHYSICAL` reserve with `PAGE_NOACCESS`):
/// the GPU-only view the title maps pool pages into with `CopyPageMappings*X` (m6 p3f). Views
/// and page mappings there go through a virtual region of the guest high window.
static GPU_ONLY_RESERVATIONS: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Record a GPU-only title reservation (see [`GPU_ONLY_RESERVATIONS`]).
pub fn register_gpu_only_reservation(base: usize, len: usize) {
    if base != 0 && len != 0 {
        GPU_ONLY_RESERVATIONS.lock().unwrap_or_else(|p| p.into_inner()).insert(base, len);
    }
}

/// Forget the GPU-only reservation at `base`.
pub fn unregister_gpu_only_reservation(base: usize) {
    GPU_ONLY_RESERVATIONS.lock().unwrap_or_else(|p| p.into_inner()).remove(&base);
}

/// The GPU-only title reservation containing `addr`, as `(base, len)`.
pub fn gpu_only_reservation_of(addr: usize) -> Option<(usize, usize)> {
    let r = GPU_ONLY_RESERVATIONS.lock().unwrap_or_else(|p| p.into_inner());
    r.range(..=addr).next_back().filter(|(b, l)| addr - **b < **l).map(|(b, l)| (*b, *l))
}

/// The registered title reservation containing `addr`, as `(base, len)`.
pub fn title_reservation_of(addr: usize) -> Option<(usize, usize)> {
    let r = TITLE_RESERVATIONS.lock().unwrap_or_else(|p| p.into_inner());
    r.range(..=addr).next_back().filter(|(b, l)| addr - **b < **l).map(|(b, l)| (*b, *l))
}

/// The committed read-write run of pages around `addr` (`(base, len)`, at most `max_len`
/// bytes): the region `VirtualQuery` reports for `addr`, extended over following regions that
/// are committed read-write too. `None` for anything else (free, reserved, read-only, guard or
/// image pages).
///
/// A following region continues the run only when it is committed read-write and either
/// belongs to the same allocation as the first region, or both are section views inside one
/// registered title reservation. A run never covers one of Hamlet's own host-visible Vulkan
/// mappings ([`hamlet_vk::own_ranges`]): a first region that overlaps one is refused, and the
/// run stops before one (m6 p3c §3.5.2: neighbouring views of other allocations used to be
/// merged, which can reach the page table).
/// The whole `MEMORY_BASIC_INFORMATION` of the region at `addr` (diagnostics).
pub fn query_info(addr: usize) -> Option<MemoryBasicInformation> {
    #[cfg(windows)]
    {
        let mut m = MemoryBasicInformation::default();
        let n = unsafe { VirtualQuery(addr as *const c_void, &mut m, size_of::<MemoryBasicInformation>()) };
        (n == size_of::<MemoryBasicInformation>()).then_some(m)
    }
    #[cfg(not(windows))]
    {
        let _ = addr;
        None
    }
}

pub fn committed_rw_run(addr: usize, max_len: usize) -> Option<(usize, usize)> {
    committed_rw_run_covering(addr, 1, max_len)
}

/// Like [`committed_rw_run`], but when a full-span adoption request (`addr..addr+min_len`)
/// straddles a `max_len` chunk boundary, widens the adoption window to cover `need_end`
/// (capped at 2 chunks = `2 * max_len`) so large buffers/BLASes straddling chunk boundaries
/// are adopted in one contiguous run instead of failing adoption.
pub fn committed_rw_run_covering(addr: usize, min_len: usize, max_len: usize) -> Option<(usize, usize)> {
    #[cfg(windows)]
    {
        if max_len == 0 {
            return None;
        }
        let query = |a: usize| {
            let mut m = MemoryBasicInformation::default();
            let n = unsafe { VirtualQuery(a as *const c_void, &mut m, size_of::<MemoryBasicInformation>()) };
            (n == size_of::<MemoryBasicInformation>()).then_some(m)
        };
        let first = query(addr)?;
        if !is_gpu_importable(&first) {
            return None;
        }
        let target_page = first.base_address;
        if hamlet_vk::own_ranges::refuse(target_page as u64, 4096).is_some() {
            RUN_OWN_STOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
        // Partition the allocation (or registered title reservation) into disjoint `max_len`
        // chunks anchored at its 64 KiB-aligned base so nearby probes inside the same large
        // allocation land in one single adopted run instead of creating overlapping 256 MiB runs.
        let reservation = title_reservation_of(target_page);
        let grid_base = if first.kind == MEM_MAPPED {
            reservation.map(|(rb, _)| rb).unwrap_or(first.allocation_base)
        } else {
            first.allocation_base
        };
        let (win_lo, mut win_hi) = if grid_base != 0 && target_page >= grid_base {
            let chunk_idx = (target_page - grid_base) / max_len;
            let lo = grid_base.saturating_add(chunk_idx.saturating_mul(max_len));
            (lo, lo.saturating_add(max_len))
        } else {
            (target_page, target_page.saturating_add(max_len))
        };
        let need_end = addr.saturating_add(min_len.max(1));
        if need_end > win_hi {
            let two_chunks_hi = win_lo.saturating_add(max_len.saturating_mul(2));
            let aligned_end = need_end.checked_add(4095).map_or(two_chunks_hi, |v| v & !4095);
            win_hi = aligned_end.min(two_chunks_hi);
        }
        let cap_len = win_hi.saturating_sub(win_lo);

        let mut run_start: Option<usize> = None;
        let mut run_end = win_lo;
        let mut cur = win_lo;
        while cur < win_hi {
            let Some(m) = query(cur) else { break };
            if m.region_size == 0 {
                break;
            }
            let reg_start = m.base_address;
            let reg_end = reg_start.saturating_add(m.region_size).min(win_hi);
            let same_alloc = m.allocation_base == first.allocation_base;
            let same_reservation = m.kind == MEM_MAPPED
                && first.kind == MEM_MAPPED
                && reservation.is_some_and(|(rb, rl)| reg_start >= rb && reg_end <= rb + rl);
            let own = hamlet_vk::own_ranges::refuse(reg_start as u64, (reg_end - reg_start) as u64).is_some();
            let ok = is_gpu_importable(&m) && (same_alloc || same_reservation) && !own;
            if ok {
                if run_start.is_some() && reg_start == run_end {
                    run_end = reg_end;
                } else {
                    if run_start.is_some_and(|s| s <= target_page) && run_end > target_page {
                        break;
                    }
                    run_start = Some(reg_start);
                    run_end = reg_end;
                }
            } else {
                if own && reg_start <= target_page && reg_end > target_page {
                    RUN_OWN_STOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
                if run_start.is_some_and(|s| s <= target_page) && run_end > target_page {
                    if own {
                        RUN_OWN_STOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else if is_gpu_importable(&m) && m.kind == MEM_MAPPED && first.kind == MEM_MAPPED && !same_alloc && !same_reservation {
                        RUN_CROSS_ALLOC_STOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    break;
                }
                run_start = None;
                run_end = reg_end;
            }
            if reg_end <= cur {
                break;
            }
            cur = reg_end;
        }
        match run_start {
            Some(s) if s <= target_page && run_end > target_page => Some((s, (run_end - s).min(cap_len))),
            _ => None,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, min_len, max_len);
        None
    }
}

/// Copy `len` bytes at `addr`, or `None` unless the whole range is readable. Never faults,
/// so diagnostics can follow pointers the title handed in.
pub fn try_read(addr: usize, len: usize) -> Option<Vec<u8>> {
    if addr == 0 || len == 0 {
        return None;
    }
    #[cfg(windows)]
    {
        let mut buf: Vec<u8> = Vec::with_capacity(len);
        let mut read = 0usize;
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), addr as *const c_void, buf.as_mut_ptr() as *mut c_void, len, &mut read) };
        if ok != 0 && read == len {
            // SAFETY: `ReadProcessMemory` initialized all `len` bytes.
            unsafe { buf.set_len(len) };
            Some(buf)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Copy `dst.len()` bytes at `addr` into `dst`, returning `false` unless the whole range is
/// readable. Never faults and allocates nothing.
pub fn try_read_into(addr: usize, dst: &mut [u8]) -> bool {
    if addr == 0 || dst.is_empty() {
        return false;
    }
    #[cfg(windows)]
    {
        let mut read = 0usize;
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), addr as *const c_void, dst.as_mut_ptr() as *mut c_void, dst.len(), &mut read) };
        ok != 0 && read == dst.len()
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, dst);
        false
    }
}

/// Copy `data` to `addr`; `false` unless the whole range is writable. Never faults (m6 p3m9:
/// diagnostics that write into memory the title handed in).
pub fn try_write(addr: usize, data: &[u8]) -> bool {
    if addr == 0 || data.is_empty() {
        return false;
    }
    #[cfg(windows)]
    {
        let mut written = 0usize;
        let ok = unsafe { WriteProcessMemory(GetCurrentProcess(), addr as *mut c_void, data.as_ptr() as *const c_void, data.len(), &mut written) };
        ok != 0 && written == data.len()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Signal a Win32 event handle. Returns `true` on success.
pub fn set_event(h: *mut c_void) -> bool {
    if h.is_null() {
        return false;
    }
    #[cfg(windows)]
    unsafe {
        SetEvent(h) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Create an unnamed manual-reset or auto-reset event (non-signalled).
pub fn create_event(manual_reset: bool) -> *mut c_void {
    #[cfg(windows)]
    unsafe {
        CreateEventW(std::ptr::null(), manual_reset as i32, 0, std::ptr::null())
    }
    #[cfg(not(windows))]
    {
        let _ = manual_reset;
        std::ptr::null_mut()
    }
}

pub fn close_handle(h: *mut c_void) {
    #[cfg(windows)]
    if !h.is_null() {
        unsafe { CloseHandle(h) };
    }
    #[cfg(not(windows))]
    let _ = h;
}

/// `true` if the event is signalled (zero-timeout wait).
pub fn event_is_signalled(h: *mut c_void) -> bool {
    #[cfg(windows)]
    unsafe {
        WaitForSingleObject(h, 0) == 0
    }
    #[cfg(not(windows))]
    {
        let _ = h;
        false
    }
}

pub fn qpc() -> u64 {
    #[cfg(windows)]
    unsafe {
        let mut v = 0i64;
        QueryPerformanceCounter(&mut v);
        v as u64
    }
    #[cfg(not(windows))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64 / 100).unwrap_or(0)
    }
}

pub fn qpc_frequency() -> u64 {
    #[cfg(windows)]
    unsafe {
        let mut v = 0i64;
        QueryPerformanceFrequency(&mut v);
        v.max(1) as u64
    }
    #[cfg(not(windows))]
    {
        10_000_000
    }
}

/// Maximum single `HostAlloc` size served out of the 64 MiB slab arena (`16 MiB`).
/// Larger allocations use a dedicated `VirtualAlloc` so big transient buffers can be released
/// straight back to the OS.
const HOST_SLAB_MAX_ALLOC: usize = 16 << 20;
/// Size of each contiguous `VirtualAlloc` slab in [`HostSlabArena`] (`64 MiB`).
/// One slab imports as a single `VK_EXT_external_memory_host` `VkDeviceMemory` instead of
/// hundreds of per-resource imports.
const HOST_SLAB_BYTES: usize = 64 << 20;
/// Frames a freed slab slice stays quarantined before reuse so in-flight GPU reads cannot alias it.
const HOST_SLAB_QUARANTINE_FRAMES: u64 = 8;

struct HostSlab {
    base: usize,
    len: usize,
    /// Sorted disjoint free `(offset, len)` intervals inside `[0, len)`.
    free: Vec<(usize, usize)>,
    /// FIFO quarantined frees `(freed_at_present, offset, len)`.
    quarantine: std::collections::VecDeque<(u64, usize, usize)>,
}

impl HostSlab {
    fn drain_quarantine(&mut self, now: u64) {
        while let Some(&(t, off, len)) = self.quarantine.front() {
            if now.saturating_sub(t) < HOST_SLAB_QUARANTINE_FRAMES {
                break;
            }
            self.quarantine.pop_front();
            self.return_free(off, len);
        }
    }

    fn return_free(&mut self, off: usize, len: usize) {
        let pos = self.free.partition_point(|&(o, _)| o < off);
        self.free.insert(pos, (off, len));
        if pos + 1 < self.free.len() && self.free[pos].0 + self.free[pos].1 == self.free[pos + 1].0 {
            self.free[pos].1 += self.free[pos + 1].1;
            self.free.remove(pos + 1);
        }
        if pos > 0 && self.free[pos - 1].0 + self.free[pos - 1].1 == self.free[pos].0 {
            self.free[pos - 1].1 += self.free[pos].1;
            self.free.remove(pos);
        }
    }

    fn take_first_fit(&mut self, need: usize) -> Option<usize> {
        for i in 0..self.free.len() {
            let (off, avail) = self.free[i];
            if avail >= need {
                if avail == need {
                    self.free.remove(i);
                } else {
                    self.free[i] = (off + need, avail - need);
                }
                return Some(off);
            }
        }
        None
    }
}

struct HostSlabArena {
    slabs: Vec<HostSlab>,
    /// `(base, base + len)` sorted by `base` for fast [`is_host_slab_addr`] lookup.
    ranges: Vec<(usize, usize)>,
}

impl HostSlabArena {
    const fn new() -> Self {
        Self { slabs: Vec::new(), ranges: Vec::new() }
    }

    /// Returns `(ptr, slab_idx, needs_zero)`: reused slices must be zeroed by the caller outside
    /// the arena lock so other threads never stall on up to 16 MiB `memset`s.
    fn alloc(&mut self, len: usize, now: u64) -> Option<(*mut u8, usize, bool)> {
        // Drain due quarantined slices on every slab first so reclaimed space is never missed.
        for s in &mut self.slabs {
            s.drain_quarantine(now);
        }
        for (idx, s) in self.slabs.iter_mut().enumerate() {
            if let Some(off) = s.take_first_fit(len) {
                let ptr = (s.base + off) as *mut u8;
                return Some((ptr, idx, true));
            }
        }
        let slab_len = HOST_SLAB_BYTES;
        #[cfg(windows)]
        let (raw, watched) = unsafe {
            const MEM_COMMIT: u32 = 0x1000;
            const MEM_RESERVE: u32 = 0x2000;
            const PAGE_READWRITE: u32 = 0x04;
            let p = VirtualAlloc(
                std::ptr::null_mut(),
                slab_len,
                MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as *mut u8;
            if !p.is_null() {
                (p, true)
            } else {
                (
                    VirtualAlloc(std::ptr::null_mut(), slab_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8,
                    false,
                )
            }
        };
        #[cfg(not(windows))]
        let (raw, watched) = unsafe {
            (
                std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(slab_len, HOST_ALLOC_ALIGN).ok()?),
                false,
            )
        };
        if raw.is_null() {
            return None;
        }
        let base = raw as usize;
        if watched {
            register_write_watch_range(base, slab_len);
        }
        let idx = self.slabs.len();
        let mut free = Vec::new();
        if len < slab_len {
            free.push((len, slab_len - len));
        }
        self.slabs.push(HostSlab {
            base,
            len: slab_len,
            free,
            quarantine: std::collections::VecDeque::new(),
        });
        let pos = self.ranges.partition_point(|&(b, _)| b < base);
        self.ranges.insert(pos, (base, base + slab_len));
        Some((raw, idx, false))
    }

    fn free(&mut self, slab_idx: usize, ptr: usize, len: usize, now: u64) {
        let Some(s) = self.slabs.get_mut(slab_idx) else {
            debug_assert!(false, "HostSlabArena::free invalid slab_idx={slab_idx}");
            return;
        };
        debug_assert!(ptr >= s.base && ptr + len <= s.base + s.len, "HostSlabArena::free out-of-bounds slice");
        if ptr >= s.base && ptr + len <= s.base + s.len {
            s.quarantine.push_back((now, ptr - s.base, len));
        }
    }

    fn contains(&self, addr: usize) -> bool {
        let pos = self.ranges.partition_point(|&(b, _)| b <= addr);
        pos > 0 && addr < self.ranges[pos - 1].1
    }
}

static HOST_SLAB_ARENA: std::sync::Mutex<HostSlabArena> = std::sync::Mutex::new(HostSlabArena::new());

/// `true` when `addr` lies inside a Hamlet-owned `HostAlloc` slab (never adopt as unknown title
/// memory: every live resource/heap inside a slab registers its exact range explicitly).
pub fn is_host_slab_addr(addr: usize) -> bool {
    HOST_SLAB_ARENA.lock().unwrap_or_else(|p| p.into_inner()).contains(addr)
}

/// Zero-initialised, 64 KiB-aligned host allocation used to back resources, heaps and
/// descriptor heaps. Allocations `<= 16 MiB` sub-allocate from 64 MiB contiguous slabs so
/// hundreds of resources share a handful of `VK_EXT_external_memory_host` imports instead of
/// pinning one `VkDeviceMemory` each.
pub struct HostAlloc {
    ptr: *mut u8,
    len: usize,
    /// `Some(slab_idx)` when sub-allocated from [`HOST_SLAB_ARENA`]; `None` for standalone OS allocs.
    slab_idx: Option<usize>,
}

unsafe impl Send for HostAlloc {}
unsafe impl Sync for HostAlloc {}

pub const HOST_ALLOC_ALIGN: usize = 64 * 1024;

impl HostAlloc {
    /// Standalone 64 KiB-aligned OS allocation (`VirtualAlloc`).
    pub fn new(len: usize) -> Option<Self> {
        let len = len.max(1).checked_add(HOST_ALLOC_ALIGN - 1)? & !(HOST_ALLOC_ALIGN - 1);
        #[cfg(windows)]
        let (ptr, watched) = unsafe {
            const MEM_COMMIT: u32 = 0x1000;
            const MEM_RESERVE: u32 = 0x2000;
            const PAGE_READWRITE: u32 = 0x04;
            let p = VirtualAlloc(
                std::ptr::null_mut(),
                len,
                MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as *mut u8;
            if !p.is_null() {
                (p, true)
            } else {
                (
                    VirtualAlloc(std::ptr::null_mut(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8,
                    false,
                )
            }
        };
        #[cfg(not(windows))]
        let (ptr, watched) = unsafe {
            (
                std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(len, HOST_ALLOC_ALIGN).ok()?),
                false,
            )
        };
        if ptr.is_null() {
            None
        } else {
            if watched {
                register_write_watch_range(ptr as usize, len);
            }
            Some(Self { ptr, len, slab_idx: None })
        }
    }

    /// Pooled 64 KiB-aligned allocation for Hamlet-owned D3D12 resources, heaps, and descriptor
    /// heaps: requests `<= 16 MiB` sub-allocate out of shared 64 MiB slabs so hundreds of objects
    /// share a handful of `VK_EXT_external_memory_host` imports.
    pub fn new_pooled(len: usize) -> Option<Self> {
        let len = len.max(1).checked_add(HOST_ALLOC_ALIGN - 1)? & !(HOST_ALLOC_ALIGN - 1);
        if len <= HOST_SLAB_MAX_ALLOC {
            let now = crate::vk_bridge::present_count();
            let (ptr, slab_idx, needs_zero) =
                HOST_SLAB_ARENA.lock().unwrap_or_else(|p| p.into_inner()).alloc(len, now)?;
            if needs_zero {
                unsafe { std::ptr::write_bytes(ptr, 0, len) };
            }
            return Some(Self { ptr, len, slab_idx: Some(slab_idx) });
        }
        Self::new(len)
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for HostAlloc {
    fn drop(&mut self) {
        if let Some(slab_idx) = self.slab_idx {
            let now = crate::vk_bridge::present_count();
            HOST_SLAB_ARENA
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .free(slab_idx, self.ptr as usize, self.len, now);
            return;
        }
        unregister_write_watch_range(self.ptr as usize, self.len);
        note_host_unmap(self.ptr as u64, self.len as u64);
        #[cfg(windows)]
        unsafe {
            const MEM_RELEASE: u32 = 0x8000;
            VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
        #[cfg(not(windows))]
        unsafe {
            std::alloc::dealloc(
                self.ptr,
                std::alloc::Layout::from_size_align_unchecked(self.len, HOST_ALLOC_ALIGN),
            );
        }
    }
}

/// Global allocator wrapper that counts the bytes Hamlet's Rust heap holds (m6 p3h memory
/// census: separates Hamlet's own allocations from the title's heaps and the driver's).
/// Installed by the `hamlet-cli` binary.
pub struct CountingAlloc;

/// Leaf queue of host `(base, len)` ranges unmapped or freed by `xmem.rs` / `VirtualFree`.
/// Drained by the presenter before `sync_guest_memory` so stale `VK_EXT_external_memory_host`
/// imports are removed from lookup and freed after their in-flight GPU submission completes.
/// Never acquires any other lock (preserves `xmem.rs` leaf lock ordering).
static HOST_UNMAPS: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

const MAX_HOST_UNMAPS: usize = 65_536;

/// Record that host virtual range `[base, base + len)` is being unmapped or freed.
pub fn note_host_unmap(base: u64, len: u64) {
    if base == 0 || len == 0 {
        return;
    }
    let mut g = HOST_UNMAPS.lock().unwrap_or_else(|p| p.into_inner());
    if g.len() < MAX_HOST_UNMAPS {
        g.push((base, len));
    }
}

/// Drain all host unmap/free notifications recorded since the last call.
pub fn take_host_unmaps() -> Vec<(u64, u64)> {
    let mut g = HOST_UNMAPS.lock().unwrap_or_else(|p| p.into_inner());
    if g.is_empty() {
        return Vec::new();
    }
    std::mem::take(&mut *g)
}

/// Bytes currently allocated through [`CountingAlloc`].
pub static RUST_HEAP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            RUST_HEAP_BYTES.fetch_add(layout.size() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !p.is_null() {
            RUST_HEAP_BYTES.fetch_add(layout.size() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) };
        RUST_HEAP_BYTES.fetch_sub(layout.size() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { std::alloc::System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            RUST_HEAP_BYTES.fetch_add(new_size as u64, std::sync::atomic::Ordering::Relaxed);
            RUST_HEAP_BYTES.fetch_sub(layout.size() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        p
    }
}

#[cfg(all(test, windows))]
mod batch1a_tests {
    use super::*;

    #[test]
    fn committed_rw_run_covering_widens_across_chunk_boundary() {
        let block = HostAlloc::new(256 * 1024).expect("HostAlloc 256 KiB");
        let base = block.ptr() as usize;
        let chunk = 64 * 1024;
        let probe = base + 48 * 1024;
        // Single-chunk call stays within [base, base + 64 KiB).
        let (s1, l1) = committed_rw_run(probe, chunk).expect("single-chunk run");
        assert_eq!((s1, l1), (base, chunk));
        // Full-span call straddling the 64 KiB boundary widens to cover [probe, probe + 32 KiB).
        let (s2, l2) = committed_rw_run_covering(probe, 32 * 1024, chunk).expect("widened run");
        assert_eq!(s2, base);
        assert!(s2 + l2 >= probe + 32 * 1024, "widened end {:#x} must cover {:#x}", s2 + l2, probe + 32 * 1024);
        assert!(l2 <= chunk * 2, "widened run {l2:#x} must be capped at 2 chunks");
    }
}
