use crate::loader::MappedImage;
use crate::thunks::ThunkRegistry;
use crate::{dynload, tls, xmem};
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
};

#[derive(Debug, Default, Serialize)]
pub struct BootTraceReport {
    pub image_base_hex: String,
    pub image_size_bytes: usize,
    pub entry_point_rva_hex: String,
    pub unresolved_imports: usize,
    pub patched_tls_sites: usize,
    pub exit_reason: String,
    pub exception_code_hex: Option<String>,
    pub fault_rip_hex: Option<String>,
    pub fault_rva_hex: Option<String>,
    pub fault_address_hex: Option<String>,
    pub stack_return_rvas: Vec<String>,
    pub xmem_allocated_bytes: u64,
    pub xmem_calls: BTreeMap<String, u64>,
    pub dynamic_loads: Vec<String>,
    pub soft_breakpoints: Vec<String>,
    /// Every soft-`int3` hit per site (logged and fast-path), `image+0x..` -> count.
    pub soft_int3_sites: BTreeMap<String, u64>,
    /// Frames presented to the title's window through the Vulkan swapchain.
    pub vk_presented_frames: u64,
    pub vk_vvl_errors: u64,
    pub vk_vvl_warnings: u64,
    /// Calls per Hamlet import thunk (`dll!symbol`), per runtime-provider vtable slot and per
    /// `QueryApiImpl` pair. Only entries called at least once are listed.
    pub hle_call_counts: BTreeMap<String, u64>,
    /// Timestamped HLE events: memory-watch changes, save-provider calls, failed enumerations.
    pub hle_events: Vec<String>,
}

/// Call counters gathered across the HLE layer, for the boot trace.
fn hle_call_counts() -> BTreeMap<String, u64> {
    let mut counts = crate::callstats::snapshot(false);
    counts.extend(crate::xgrt::query_counts());
    counts.extend(crate::trace::hit_counts());
    counts
}

/// `(presented_frames, vvl_errors, vvl_warnings)` of the global D3D12.X runtime. Lock-free,
/// so it is safe to call from the exception handler.
pub fn vk_summary() -> (u64, u64, u64) {
    hamlet_d3d12x::global_runtime_opt().map_or((0, 0, 0), |rt| {
        let (e, w) = rt.vvl_counts();
        (rt.presented_frames(), e, w)
    })
}

fn print_vk_summary() {
    let (frames, errors, warnings) = vk_summary();
    let validation = if hamlet_vk::validation_enabled() { "on" } else { "OFF" };
    println!("[Hamlet Boot] Vulkan: presented_frames={frames} vvl_errors={errors} vvl_warnings={warnings} validation={validation}");
}

struct BootGuardState {
    image_base: usize,
    image_end: usize,
    entry_point_rva: u32,
    unresolved_imports: usize,
    patched_tls_sites: usize,
    report_path: Option<PathBuf>,
    d3d12_report_path: Option<PathBuf>,
    dynamic_loads: Mutex<Vec<String>>,
    soft_breakpoints: Mutex<Vec<String>>,
    exiting: AtomicBool,
}

static BOOT_GUARD: OnceLock<BootGuardState> = OnceLock::new();
static LAST_TRAP_COUNT: AtomicUsize = AtomicUsize::new(0);

pub fn record_dynamic_load(desc: String) {
    if let Some(bg) = BOOT_GUARD.get() {
        let mut g = bg.dynamic_loads.lock().unwrap();
        if g.len() < 8192 {
            g.push(format!("t={:.3}s {desc}", crate::callstats::elapsed_secs()));
        }
    }
}

pub fn record_trap_hit(symbol: &str) {
    let n = LAST_TRAP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 {
        eprintln!("[Hamlet HLE] Trap hit #{n}: {symbol}");
    }
}

/// Image return addresses (as RVAs) among the `slots` stack qwords above `from` (diagnostics).
pub fn stack_rvas_above(from: usize, slots: usize, max: usize) -> Vec<usize> {
    let Some(bg) = BOOT_GUARD.get() else { return Vec::new() };
    let mut out = Vec::new();
    for k in 0..slots {
        let v = unsafe { std::ptr::read_volatile(((from & !7) + k * 8) as *const usize) };
        if v >= bg.image_base && v < bg.image_end {
            out.push(v - bg.image_base);
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

fn format_rva(addr: usize, base: usize, end: usize) -> Option<String> {
    if addr >= base && addr < end {
        Some(format!("image+0x{:x}", addr - base))
    } else {
        None
    }
}

/// Soft-`int3` hits logged in full per assert site; later hits take the counting fast path
/// (`HAMLET_INT3_FULL=1` logs every hit as before, up to the cap).
const SOFT_INT3_LOGGED_PER_SITE: u64 = 16;
static INT3_SITE_COUNTS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
static INT3_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INT3_READ_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INT3_LOG_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INT3_FAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INT3_FAST_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn int3_full_logging() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_INT3_FULL").is_ok_and(|v| v == "1"))
}

/// Per-site soft-`int3` counts (logged and fast-path hits), for the boot report.
pub fn soft_int3_site_counts() -> Vec<(usize, u64)> {
    let mut v: Vec<(usize, u64)> = INT3_SITE_COUNTS.lock().unwrap_or_else(|p| p.into_inner()).iter().map(|(k, c)| (*k, *c)).collect();
    v.sort();
    v
}

/// Soft-`int3` cap per run: `HAMLET_SOFT_INT3_CAP` (1..=4096), default 16.
fn soft_int3_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("HAMLET_SOFT_INT3_CAP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16).clamp(1, 4096)
    })
}

/// `HAMLET_INT3_DIAG=1`: extra evidence at two soft-`int3` sites (milestone 6 phase 2C):
/// the image return addresses on the stack at the DirectStorage request builder's partial-chunk
/// asserts (`image+0x4ffd868` / `0x4ffd879`), and at the in-place relocation lookup miss
/// (`image+0x4da6315`) its region table (`R8 - 0x10`), the object header (`RSI - 8`) and the
/// DirectStorage writes that last covered both.
fn int3_diag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let _ = hamlet_d3d12x::services::diag_clock();
    *ON.get_or_init(|| std::env::var("HAMLET_INT3_DIAG").is_ok_and(|v| v == "1"))
}

/// Up to `max` image return addresses among the first `slots` stack qwords at `rsp`.
fn stack_image_rvas(rsp: usize, slots: usize, max: usize, base: usize, end: usize) -> Vec<String> {
    let mut out = Vec::new();
    for k in 0..slots {
        let Some(v) = read_qword(rsp + k * 8) else { break };
        if let Some(r) = format_rva(v as usize, base, end) {
            out.push(format!("[rsp+{:#x}]={r}", k * 8));
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

fn qwords(addr: usize, n: usize) -> String {
    (0..n)
        .map(|k| match read_qword(addr.wrapping_add(k * 8)) {
            Some(v) => format!("{v:#x}"),
            None => "?".to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn int3_site_diag(rva: usize, ctx: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, base: usize, end: usize) -> Option<String> {
    match rva {
        0x4ffd868 | 0x4ffd879 => {
            let rvas = stack_image_rvas(ctx.Rsp as usize, 96, 12, base, end);
            Some(format!("int3-diag {rva:#x} callers: {}", rvas.join(" ")))
        }
        0x4da6315 => {
            let r8 = ctx.R8 as usize;
            let rsi = ctx.Rsi as usize;
            let hdr = rsi.wrapping_sub(8);
            let w_hdr = hamlet_d3d12x::services::ds_writes_covering(hdr as u64);
            let w_rdx = hamlet_d3d12x::services::ds_writes_covering(ctx.Rdx);
            let a_hdr = crate::xmem::alias_writes_covering(hdr.wrapping_add(8));
            let maps = crate::xmem::map_calls_covering(hdr);
            let page = crate::xmem::anon_page_at(hdr);
            let copies: Vec<String> = page.map(crate::xmem::anon_copies_of).unwrap_or_default().iter().map(|v| format!("{v:#x}")).collect();
            eprintln!("  int3-diag 0x4da6315 map-calls(obj)={:?} anon-copies(page)={copies:?}", &maps[maps.len().saturating_sub(8)..]);
            Some(format!(
                "int3-diag 0x4da6315 lookup={:#x} table[r8-0x10..+0x60]={} obj[rsi-8..+0x40]={} ds-writes(obj)={:?} ds-writes(lookup)={:?} anon-page(obj)={:?} alias-writes(obj+8)={:?} stale-anon-drops={} callers: {}",
                ctx.Rdx,
                qwords(r8.wrapping_sub(0x10), 14),
                qwords(hdr, 9),
                &w_hdr[w_hdr.len().saturating_sub(6)..],
                &w_rdx[w_rdx.len().saturating_sub(4)..],
                crate::xmem::anon_page_at(hdr),
                &a_hdr[a_hdr.len().saturating_sub(6)..],
                crate::xmem::stale_anon_drops(),
                stack_image_rvas(ctx.Rsp as usize, 96, 10, base, end).join(" ")
            ))
        }
        _ => None,
    }
}

/// The title's per-texture stream records (`image+0x9c3e1d0`, 4,096 x 0x38 bytes; m6 prep J
/// section 1.3).
const STREAM_RECORDS_RVA: usize = 0x9c3e1d0;
const STREAM_RECORD_BYTES: usize = 0x38;
static STREAM_ASSERT_SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<Vec<u8>>>> = std::sync::LazyLock::new(Default::default);

/// At the DirectStorage request builder's partial-block asserts (`image+0x4ffd868` /
/// `0x4ffd879`): log the asserting request against the file block and the title's stream record
/// that sized it (prep J section 1.6, "the measurement that closes this"). Cheap enough for every
/// hit: the record pointer is found among the stack qwords of the current thread (bounded by its
/// stack limits) and the record is read from the image directly. One line per distinct
/// `(site, record, block delta, block size, remaining)`, at most 4,096, into `HAMLET_DS_TEXLOG`.
fn stream_assert_record(site: usize, ctx: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, base: usize, end: usize) {
    let (mut lo, mut hi) = (0usize, 0usize);
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi) };
    let rsp = ctx.Rsp as usize;
    if rsp < lo || rsp >= hi {
        return;
    }
    let tbl = base + STREAM_RECORDS_RVA;
    let tbl_end = tbl + STREAM_RECORD_BYTES * 0x1000;
    if tbl_end > end {
        return;
    }
    let mut rec = None;
    let mut caller = 0usize;
    let mut a = rsp;
    while a + 8 <= hi && a < rsp + 0x600 {
        let v = unsafe { std::ptr::read_volatile(a as *const u64) } as usize;
        if rec.is_none() && v >= tbl && v < tbl_end && (v - tbl) % STREAM_RECORD_BYTES == 0 {
            rec = Some(v);
        }
        if caller == 0 && (v == base + 0x43c4b46 || v == base + 0x43c4bdd) {
            caller = v - base;
        }
        a += 8;
    }
    let Some(r) = rec else { return };
    let b: Vec<u8> = unsafe { std::slice::from_raw_parts(r as *const u8, STREAM_RECORD_BYTES) }.to_vec();
    let at = |o: usize| unsafe { std::ptr::read_unaligned((rsp + o) as *const u64) };
    let off = at(0x20);
    let (blk_start, blk, rem) = (ctx.Rsi, ctx.R8 & 0xffff_ffff, ctx.R14);
    let mut key = b.clone();
    for v in [site as u64, off.wrapping_sub(blk_start), blk, rem] {
        key.extend_from_slice(&v.to_le_bytes());
    }
    {
        let mut seen = STREAM_ASSERT_SEEN.lock().unwrap_or_else(|p| p.into_inner());
        if seen.len() >= 4096 || !seen.insert(key) {
            return;
        }
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let comp = (ctx.Rbx >> 26) & 0xf;
    // The file's block table around the asserting entry (`RDI`; table `[R15+0x20]`, count
    // `[R15+0x28]`): `(uncompressed offset, uncompressed size, compression)` of up to 8 entries
    // before it and 2 after. The entries before it are the blocks this request already read.
    let mut blocks = String::new();
    if let (Some(t), Some(cnt)) = (read_qword(ctx.R15 as usize + 0x20), read_qword(ctx.R15 as usize + 0x28)) {
        let (t, cnt, e) = (t as usize, (cnt & 0xffff_ffff) as usize, ctx.Rdi as usize);
        if e >= t && e < t + cnt * 8 && (e - t) % 8 == 0 {
            let i = (e - t) / 8;
            let ent = |k: usize| read_qword(t + k * 8);
            let uoff = |v: u64| ((v >> 30) & 0x3f_ffff) << 12;
            for k in i.saturating_sub(8)..(i + 3).min(cnt.saturating_sub(1)) {
                if let (Some(a), Some(b)) = (ent(k), ent(k + 1)) {
                    blocks.push_str(&format!("{}{:#x}+{:#x}c{}", if k == i { "*" } else { " " }, uoff(a), uoff(b).wrapping_sub(uoff(a)), (a >> 26) & 0xf));
                }
            }
        }
    }
    let desc = format!(
        "{}x{}x{} fmt={} mips={}",
        (u32_at(0) & 0x3fff) + 1,
        ((u32_at(0) >> 14) & 0x3fff) + 1,
        u16_at(0xc),
        b[0xf],
        u16_at(0x12)
    );
    hamlet_d3d12x::services::diag_line(|| {
        format!(
            "stream-assert site={site:#x} caller={caller:#x} rec={:#x} desc=[{desc}] blocks=[{blocks}] off={off:#x} delta={:#x} blk={blk:#x} rem={rem:#x} comp={comp} f0={:#x} f4={:#x} f16={:#x} f18=[{:#x},{:#x},{:#x},{:#x}] f20=[{:#x},{:#x},{:#x},{:#x}] f28={} f2a={:#x} f2c={:#x} raw={}",
            (r - tbl) / STREAM_RECORD_BYTES,
            off.wrapping_sub(blk_start),
            u32_at(0),
            u32_at(4),
            u16_at(0x16),
            u16_at(0x18),
            u16_at(0x1a),
            u16_at(0x1c),
            u16_at(0x1e),
            u16_at(0x20),
            u16_at(0x22),
            u16_at(0x24),
            u16_at(0x26),
            u16_at(0x28),
            u16_at(0x2a),
            u32_at(0x2c),
            b.iter().map(|x| format!("{x:02x}")).collect::<String>()
        )
    });
}

/// Calls the faulting thread made last and calls any thread made last, per ring record.
const FAULT_THREAD_CALLS: usize = 32;
const FAULT_PROCESS_CALLS: usize = 16;

/// The crash handler's call history (m6 p3m12): the last [`FAULT_THREAD_CALLS`] HLE import /
/// D3D12 / XG / DirectStorage calls of thread `tid` and the last [`FAULT_PROCESS_CALLS`] of the
/// whole process, each list oldest first and merged by the sequence number the two rings share.
/// A line: sequence, thread, name, `this` or `rcx`, further argument registers, and for HLE
/// imports the caller's return address as an image RVA.
pub(crate) fn recent_call_lines(tid: u32, image_base: usize, image_end: usize) -> Vec<String> {
    let merged = |who: Option<u32>, max: usize| -> Vec<(u64, String)> {
        let mut v: Vec<(u64, String)> = hamlet_d3d12x::callring::recent(who, max)
            .into_iter()
            .map(|r| (r.seq, format!("#{} tid={} f={} {} this={:#x} args=[{:#x}, {:#x}, {:#x}]", r.seq, r.tid, r.frame, r.name, r.this, r.args[0], r.args[1], r.args[2])))
            .collect();
        v.extend(crate::callstats::recent_calls(who, max).into_iter().map(|c| {
            let ret = format_rva(c.return_address as usize, image_base, image_end).unwrap_or_else(|| format!("{:#x}", c.return_address));
            (c.seq, format!("#{} tid={} hle {} args=[{:#x}, {:#x}, {:#x}, {:#x}] ret={ret}", c.seq, c.tid, c.label, c.args[0], c.args[1], c.args[2], c.args[3]))
        }));
        v.sort_by_key(|e| e.0);
        let skip = v.len().saturating_sub(max);
        v.split_off(skip)
    };
    let mut out = vec![format!("recent calls of faulting thread {tid} (oldest first):")];
    let mine = merged(Some(tid), FAULT_THREAD_CALLS);
    if mine.is_empty() {
        out.push("  (none recorded)".into());
    }
    out.extend(mine.into_iter().map(|(_, l)| format!("  {l}")));
    out.push("recent calls of every thread (oldest first):".into());
    out.extend(merged(None, FAULT_PROCESS_CALLS).into_iter().map(|(_, l)| format!("  {l}")));
    out
}

/// Read one qword if the address is committed, readable memory (safe inside the VEH).
fn read_qword(addr: usize) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    if addr == 0 || addr & 7 != 0 {
        return None;
    }
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(addr as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    if n == 0 || mbi.State != MEM_COMMIT || mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || mbi.Protect == 0 {
        return None;
    }
    Some(unsafe { std::ptr::read_volatile(addr as *const u64) })
}

unsafe extern "system" fn hamlet_veh_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*(*info).ExceptionRecord };
    let ctx = unsafe { &mut *(*info).ContextRecord };
    let code = rec.ExceptionCode as u32;

    // Ignore benign C++ / MSVC thread-naming / debugger output exceptions so CRT init proceeds normally.
    if code == 0x406D_1388 || code == 0x4001_0006 || code == 0x4001_000A || code == 0xE06D_7363 {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    // Diagnostic tracepoints (HAMLET_TRACE) own their breakpoints and single steps.
    if code == 0x8000_0003 && unsafe { crate::trace::on_breakpoint(ctx) } {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if code == 0x8000_0004 && unsafe { crate::profile_watch::on_single_step(ctx, BOOT_GUARD.get().map_or(0, |b| b.image_base)) } {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if code == 0x8000_0004 && unsafe { crate::trace::on_single_step(ctx) } {
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    let Some(bg) = BOOT_GUARD.get() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };

    // Handle non-fatal 1-byte `int 3` (0xCC) assertions by logging RVA and advancing RIP by 1
    // (capped per run, `HAMLET_SOFT_INT3_CAP`, default 16, so an assert loop cannot hang).
    if code == 0x8000_0003 {
        let rip = ctx.Rip as usize;
        let is_cc = rip >= bg.image_base && rip < bg.image_end && unsafe { *(rip as *const u8) } == 0xCC;
        if is_cc {
            let t_int3 = std::time::Instant::now();
            let mut bps = bg.soft_breakpoints.lock().unwrap();
            // Fast path: an assert site already logged `SOFT_INT3_LOGGED_PER_SITE` times is only
            // counted (no memory queries, no formatting): its evidence is in the log already, and
            // the full path costs the asserting thread milliseconds per hit.
            let site = rip - bg.image_base;
            if site == 0x4ffd868 || site == 0x4ffd879 {
                stream_assert_record(site, ctx, bg.image_base, bg.image_end);
            }
            let seen = {
                let mut m = INT3_SITE_COUNTS.lock().unwrap_or_else(|p| p.into_inner());
                let c = m.entry(site).or_insert(0);
                *c += 1;
                *c
            };
            if seen > SOFT_INT3_LOGGED_PER_SITE && !int3_full_logging() {
                INT3_FAST.fetch_add(1, Ordering::Relaxed);
                INT3_FAST_US.fetch_add(t_int3.elapsed().as_micros() as u64, Ordering::Relaxed);
                ctx.Rip = (rip + 1) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if bps.len() < soft_int3_cap() {
                let rva = format_rva(rip, bg.image_base, bg.image_end)
                    .unwrap_or_else(|| format!("0x{rip:016x}"));
                let n = bps.len() + 1;
                let regs = format!(
                    "RAX={:#x} RBX={:#x} RCX={:#x} RDX={:#x} RSI={:#x} RDI={:#x} RBP={:#x} RSP={:#x} R8={:#x} R9={:#x} R10={:#x} R11={:#x} R12={:#x} R13={:#x} R14={:#x} R15={:#x}",
                    ctx.Rax, ctx.Rbx, ctx.Rcx, ctx.Rdx, ctx.Rsi, ctx.Rdi, ctx.Rbp, ctx.Rsp,
                    ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15
                );
                let rsp = ctx.Rsp as usize;
                let stack: Vec<String> = (0..12usize)
                    .map(|k| match read_qword(rsp + k * 8) {
                        Some(v) => format!("[rsp+{:#x}]={v:#x}", k * 8),
                        None => format!("[rsp+{:#x}]=?", k * 8),
                    })
                    .collect();
                // The streaming builder keeps its file object in R15 (m6 prep report): dump
                // its first qwords (size at +0x8, chunk table at +0x20 / count at +0x28).
                let r15: Vec<String> = (0..8usize)
                    .map(|k| match read_qword(ctx.R15 as usize + k * 8) {
                        Some(v) => format!("{v:#x}"),
                        None => "?".to_string(),
                    })
                    .collect();
                let t_read = t_int3.elapsed().as_micros() as u64;
                eprintln!("[Hamlet VEH] Soft int3 #{n}: {rva} (continuing)");
                if int3_diag_on()
                    && let Some(d) = int3_site_diag(rip - bg.image_base, ctx, bg.image_base, bg.image_end)
                {
                    eprintln!("  {d}");
                    crate::callstats::event(format!("soft int3 #{n} {d}"));
                }
                if n <= 64 {
                    eprintln!("  {regs}");
                    eprintln!("  {}", stack.join(" "));
                    eprintln!("  [r15+0..0x40]: {}", r15.join(" "));
                }
                let t_log = t_int3.elapsed().as_micros() as u64;
                crate::callstats::event(format!(
                    "soft int3 #{n} {rva} {regs} {} [r15+0..0x40]={}",
                    stack.join(" "),
                    r15.join(",")
                ));
                bps.push(rva);
                // Handler cost by phase: register / stack / r15 reads, stderr + diag, event log.
                let us = t_int3.elapsed().as_micros() as u64;
                let total = INT3_US.fetch_add(us, Ordering::Relaxed) + us;
                INT3_READ_US.fetch_add(t_read, Ordering::Relaxed);
                INT3_LOG_US.fetch_add(t_log - t_read, Ordering::Relaxed);
                if n % 25 == 0 || n <= 3 {
                    eprintln!(
                        "[Hamlet VEH] soft int3 handler: {n} logged, {:.1} ms total ({:.0} us each: reads {:.0} us, stderr+diag {:.0} us); fast path {} hits, {} us total",
                        total as f64 / 1e3,
                        total as f64 / n as f64,
                        INT3_READ_US.load(Ordering::Relaxed) as f64 / n as f64,
                        INT3_LOG_US.load(Ordering::Relaxed) as f64 / n as f64,
                        INT3_FAST.load(Ordering::Relaxed),
                        INT3_FAST_US.load(Ordering::Relaxed)
                    );
                }
                ctx.Rip = (rip + 1) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
    }
    if bg.exiting.swap(true, Ordering::SeqCst) {
        // Another thread is already flushing the crash/telemetry reports; wait briefly so it finishes.
        std::thread::sleep(std::time::Duration::from_millis(500));
        return EXCEPTION_CONTINUE_SEARCH;
    }

    let rip = ctx.Rip as usize;
    let rsp = ctx.Rsp as usize;
    let fault_rva = format_rva(rip, bg.image_base, bg.image_end);
    let fault_addr = if rec.NumberParameters >= 2 {
        Some(format!("0x{:016x}", rec.ExceptionInformation[1]))
    } else {
        None
    };

    // Walk top 32 qwords of stack for return addresses inside the mapped title image
    let mut stack_rvas = Vec::new();
    if rsp != 0 && (rsp & 7) == 0 {
        for slot in 0..48usize {
            let val = unsafe { *((rsp + slot * 8) as *const usize) };
            if let Some(rva) = format_rva(val, bg.image_base, bg.image_end) {
                stack_rvas.push(rva);
                if stack_rvas.len() >= 10 {
                    break;
                }
            }
        }
    }

    // m6 p3m12 (audit 5.3 item 1): the faulting thread and the frame it faulted in.
    let fault_tid = hamlet_d3d12x::callring::current_thread_id();
    let fault_frame = hamlet_d3d12x::vk_bridge::present_count();
    eprintln!(
        "\n[Hamlet VEH] Exception 0x{code:08x} at RIP=0x{rip:016x} ({}) fault_addr={} tid={fault_tid} frame={fault_frame}",
        fault_rva.as_deref().unwrap_or("outside-image"),
        fault_addr.as_deref().unwrap_or("none")
    );
    if fault_rva.is_none() {
        // Outside the image: name the module and the module return addresses on the stack.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let mods: Vec<String> = (0..160usize)
            .filter_map(|k| read_qword(rsp + k * 8))
            .filter(|&v| v > 0x10000)
            .map(|v| crate::stall::where_is(v, bg.image_base, bg.image_end))
            .filter(|s| !s.starts_with("0x"))
            .take(24)
            .collect();
        eprintln!("  tid {tid} at {} ; stack modules: {}", crate::stall::where_is(rip as u64, bg.image_base, bg.image_end), mods.join(" "));
    }
    eprintln!(
        "  RAX=0x{:016x} RCX=0x{:016x} RDX=0x{:016x} RBX=0x{:016x}",
        ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx
    );
    eprintln!(
        "  RSP=0x{:016x} RBP=0x{:016x} RSI=0x{:016x} RDI=0x{:016x}",
        ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi
    );
    eprintln!(
        "  R8=0x{:016x} R9=0x{:016x} R10=0x{:016x} R11=0x{:016x} R12=0x{:016x} R13=0x{:016x} R14=0x{:016x} R15=0x{:016x}",
        ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15
    );
    eprintln!("  Stack return RVAs: {:?}", stack_rvas);
    // m6 p3m12 (audit 5.3 item 2): what this thread, and the process, called last.
    for line in recent_call_lines(fault_tid, bg.image_base, bg.image_end) {
        eprintln!("  {line}");
        crate::callstats::event(format!("fault {line}"));
    }
    // m6 p3m13a: if the faulting thread just created/copied descriptors, dump up to 4 unique
    // recent descriptor slots so any recurrence of image+0x4fd2b64 shows exact slot bytes.
    let mut seen_desc = Vec::new();
    for r in hamlet_d3d12x::callring::recent(Some(fault_tid), FAULT_THREAD_CALLS).into_iter().rev() {
        if r.name == "ID3D12Device::CopyDescriptorsSimple" {
            for (tag, addr) in [("dst", r.args[1]), ("src", r.args[2])] {
                if addr >= 0x10000 && !seen_desc.contains(&addr) && seen_desc.len() < 4 {
                    seen_desc.push(addr);
                    let q: Vec<String> = (0..4usize)
                        .map(|k| read_qword(addr as usize + k * 8).map_or("?".to_string(), |x| format!("{x:#x}")))
                        .collect();
                    eprintln!(
                        "  recent CopyDescriptorsSimple({tag}={addr:#x} n={} type={}): [{}]",
                        r.args[0] as u32,
                        (r.args[0] >> 32) as u32,
                        q.join(", ")
                    );
                }
            }
        } else if r.name == "ID3D12Device::CreatePlacedRawShaderResourceViewX" {
            let addr = r.args[0];
            if addr >= 0x10000 && !seen_desc.contains(&addr) && seen_desc.len() < 4 {
                seen_desc.push(addr);
                let q: Vec<String> = (0..4usize)
                    .map(|k| read_qword(addr as usize + k * 8).map_or("?".to_string(), |x| format!("{x:#x}")))
                    .collect();
                eprintln!(
                    "  recent CreatePlacedRawSRV(dest={addr:#x} loc={:#x} dim={} fmt={}): [{}]",
                    r.args[1],
                    (r.args[2] >> 32) as u32,
                    r.args[2] as u32,
                    q.join(", ")
                );
            }
        }
    }
    // Who owns the memory the faulting code was walking: for each pointer-sized register,
    // its first qwords, whether Hamlet made that memory GPU-visible (alias / adopted run),
    // and its 4 KiB page's last writer (m6 p3m14a, audit §5.3 item 4).
    for (name, v) in [
        ("RCX", ctx.Rcx),
        ("RDI", ctx.Rdi),
        ("R15", ctx.R15),
        ("RBX", ctx.Rbx),
        ("RSI", ctx.Rsi),
        ("R8", ctx.R8),
        ("R14", ctx.R14),
    ] {
        if v < 0x10000 {
            continue;
        }
        let q: Vec<String> = (0..6usize)
            .map(|k| read_qword(v as usize + k * 8).map_or("?".to_string(), |x| format!("{x:#x}")))
            .collect();
        let who = hamlet_d3d12x::describe_host_addr(v).unwrap_or_default();
        let lw = hamlet_d3d12x::pagetrack::describe_page(v);
        eprintln!("  [{name}={v:#x}] {} | {who} | last_writer={lw}", q.join(" "));
    }
    // m6 p3a3: the DSP command ring at image+0x4e5ad4d reads [rbx+0x68]; dump the object.
    if (0x4e5acc0..0x4e5b010).contains(&rip.wrapping_sub(bg.image_base)) {
        let q: Vec<String> = (0..24usize)
            .map(|k| read_qword(ctx.Rbx as usize + k * 8).map_or("?".to_string(), |x| format!("{x:#x}")))
            .collect();
        eprintln!("  dsp-ring object rbx+0x00..0xc0: {}", q.join(" "));
    }
    // m6 p3a3: the fence-list walk at image+0x4e9b530 (callers +0x4e9b4bf / +0x50b89af) keeps
    // the caller's context object in the saved RDI ([rsp+0x28]) and the list node in R15; the
    // nodes are carved from the buffer at [context+0x10].
    let site = rip.wrapping_sub(bg.image_base);
    if (0x4e9b530..0x4e9b620).contains(&site) {
        if let Some(c) = read_qword(rsp + 0x28) {
            let q: Vec<String> = (0..12usize)
                .map(|k| read_qword(c as usize + k * 8).map_or("?".to_string(), |x| format!("{x:#x}")))
                .collect();
            eprintln!("  fence-list context {c:#x}: {} | {}", q.join(" "), hamlet_d3d12x::describe_host_addr(c).unwrap_or_default());
            if let Some(buf) = read_qword(c as usize + 0x10) {
                eprintln!("  node buffer [ctx+0x10]={buf:#x} | {}", hamlet_d3d12x::describe_host_addr(buf).unwrap_or_default());
            }
            if let Some(head) = read_qword(c as usize + 0x48) {
                let mut n = head;
                for k in 0..8 {
                    if n < 0x10000 {
                        break;
                    }
                    let q: Vec<String> = (0..3usize)
                        .map(|j| read_qword(n as usize + j * 8).map_or("?".to_string(), |x| format!("{x:#x}")))
                        .collect();
                    eprintln!("  node[{k}] {n:#x}: {} | {}", q.join(" "), hamlet_d3d12x::describe_host_addr(n).unwrap_or_default());
                    n = read_qword(n as usize).unwrap_or(0);
                }
            }
        }
    }

    let (xmem_bytes, xmem_map) = xmem::xmem_stats_snapshot();
    let xmem_calls: BTreeMap<String, u64> =
        xmem_map.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let dyn_loads = bg.dynamic_loads.try_lock().map(|g| g.clone()).unwrap_or_default();
    let soft_bps = bg.soft_breakpoints.try_lock().map(|g| g.clone()).unwrap_or_default();
    let (vk_frames, vk_errors, vk_warnings) = vk_summary();
    print_vk_summary();
    hamlet_d3d12x::log_mirror_diag_on_crash();

    let report = BootTraceReport {
        image_base_hex: format!("0x{:016x}", bg.image_base),
        image_size_bytes: bg.image_end - bg.image_base,
        entry_point_rva_hex: format!("0x{:x}", bg.entry_point_rva),
        unresolved_imports: bg.unresolved_imports,
        patched_tls_sites: bg.patched_tls_sites,
        exit_reason: format!("VEH exception 0x{code:08x}"),
        exception_code_hex: Some(format!("0x{code:08x}")),
        fault_rip_hex: Some(format!("0x{rip:016x}")),
        fault_rva_hex: fault_rva,
        fault_address_hex: fault_addr,
        stack_return_rvas: stack_rvas,
        xmem_allocated_bytes: xmem_bytes,
        vk_presented_frames: vk_frames,
        vk_vvl_errors: vk_errors,
        vk_vvl_warnings: vk_warnings,
        xmem_calls,
        dynamic_loads: dyn_loads,
        soft_breakpoints: soft_bps,
        soft_int3_sites: soft_int3_site_counts().into_iter().map(|(r, c)| (format!("image+{r:#x}"), c)).collect(),
        hle_call_counts: hle_call_counts(),
        hle_events: crate::callstats::events(),
    };

    if let Some(ref p) = bg.report_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(p, serde_json::to_string_pretty(&report).unwrap_or_default());
    }
    if let Some(ref dp) = bg.d3d12_report_path {
        let _ = hamlet_d3d12x::exports::flush_global_reports(dp);
    }

    hamlet_d3d12x::services::xtrace_flush();
    hamlet_d3d12x::exports::flush_pipeline_caches(3000);
    // Exit cleanly with code 2 so parent harness receives full trace instead of Windows WER hang
    std::process::exit(2);
}

/// DirectStorage event sink. File names inside the install can carry title-specific words, so
/// a file is identified by a hash of its path (stable within and across runs), never by name.
fn ds_event_sink(message: &str, host_path: Option<&str>) {
    match host_path {
        Some(p) => crate::callstats::event(format!("{message} file_id={:016x}", path_hash(p))),
        None => crate::callstats::event(message),
    }
}

/// FNV-1a over the lower-cased path.
fn path_hash(path: &str) -> u64 {
    path.to_lowercase().bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// Boot a PE32+ title binary under Hamlet's VEH crash/trace monitor and timeout watchdog.
pub fn boot_pe_image(
    pe_path: &Path,
    registry: &ThunkRegistry,
    timeout_secs: u64,
    report_path: Option<PathBuf>,
    d3d12_report_path: Option<PathBuf>,
) -> Result<()> {
    let bytes = std::fs::read(pe_path)?;
    let image = MappedImage::load(&bytes, registry)?;
    let base = image.base.as_ptr() as usize;
    let end = base + image.size;

    // Wire dynamic loader hooks + static TLS before executing any guest instructions.
    dynload::set_guest_image_base(base);
    let exe_name = pe_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("title.exe");
    dynload::set_guest_exe_virtual_path(&format!("G:\\{exe_name}"));
    dynload::set_global_registry(ThunkRegistry::new());
    let patched_tls = unsafe { tls::init_static_tls(base, &image.pe)? };

    println!(
        "[Hamlet Boot] Mapped image at 0x{base:016x} ({} MiB), entry=0x{:016x} (RVA 0x{:x}), unresolved={}, tls_sites_patched={patched_tls}",
        image.size / (1024 * 1024),
        image.entry_point,
        image.pe.entry_point_rva,
        image.unresolved_count
    );

    // Change CWD to the binary's parent directory (read-only asset root) and mount console drives.
    if let Some(dir) = pe_path.parent() {
        // Keep the title's install location and executable name out of every log and report.
        crate::vfs::add_private_path(dir, pe_path.file_stem().and_then(|n| n.to_str()));
        let _ = std::env::set_current_dir(dir);
        crate::vfs::mount_drive('G', dir.to_path_buf());
        hamlet_d3d12x::services::set_drive_root('G', dir.to_path_buf());
    }
    let temp_root = std::env::var_os("HAMLET_TEMP_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"D:\gw\hamlet\runtime-data\temp"));
    crate::vfs::mount_drive('T', temp_root.clone());
    hamlet_d3d12x::services::set_drive_root('T', temp_root);
    // Persistent local storage is the console's `D:` drive. Mounting it keeps every path the
    // title builds from that drive root inside the isolated store instead of the host's D:.
    let pls_root = PathBuf::from(crate::xgrt::persistent_local_storage_dir());
    crate::vfs::mount_drive(crate::xgrt::PLS_DRIVE, pls_root.clone());
    hamlet_d3d12x::services::set_drive_root(crate::xgrt::PLS_DRIVE, pls_root);
    // DirectStorage reaches console physical pages through `xmem`, and reports into `hle_events`.
    hamlet_d3d12x::services::set_physical_page_accessor(Some(xmem::physical_page_accessor()));
    hamlet_d3d12x::services::set_event_sink(Some(ds_event_sink));
    hamlet_d3d12x::exports::set_report_path(d3d12_report_path.clone());

    let entry_rva = image.pe.entry_point_rva;
    let unresolved = image.unresolved_count;
    let _ = BOOT_GUARD.set(BootGuardState {
        image_base: base,
        image_end: end,
        entry_point_rva: entry_rva,
        unresolved_imports: unresolved,
        patched_tls_sites: patched_tls,
        report_path: report_path.clone(),
        d3d12_report_path: d3d12_report_path.clone(),
        dynamic_loads: Mutex::new(Vec::new()),
        soft_breakpoints: Mutex::new(Vec::new()),
        exiting: AtomicBool::new(false),
    });

    // Spawn hard timeout watchdog so first boot experiments never hang the GPU slot
    let rp_clone = report_path.clone();
    let dp_clone = d3d12_report_path.clone();
    std::thread::spawn(move || {
        // The timeout, or an earlier stop asked for by the presenter (`HAMLET_EXIT_AFTER_3D`).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);
        while std::time::Instant::now() < deadline && !hamlet_vk::stop_requested() {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if hamlet_vk::stop_requested() {
            // Let the frames in flight finish (their profile and dump read-backs).
            std::thread::sleep(std::time::Duration::from_millis(1500));
            eprintln!("\n[Hamlet Boot] Stop requested after the 3D frame limit — flushing reports and exiting.");
        } else {
            eprintln!("\n[Hamlet Boot] Timeout ({timeout_secs}s) reached — flushing reports and exiting.");
        }
        let (xmem_bytes, xmem_map) = xmem::xmem_stats_snapshot();
        let xmem_calls: BTreeMap<String, u64> =
            xmem_map.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let dyn_loads = BOOT_GUARD
            .get()
            .map(|b| b.dynamic_loads.lock().unwrap().clone())
            .unwrap_or_default();
        let soft_bps = BOOT_GUARD
            .get()
            .map(|b| b.soft_breakpoints.lock().unwrap().clone())
            .unwrap_or_default();
        let (vk_frames, vk_errors, vk_warnings) = vk_summary();
        print_vk_summary();
        if let Some(ref p) = rp_clone {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let report = BootTraceReport {
                image_base_hex: format!("0x{base:016x}"),
                image_size_bytes: end - base,
                entry_point_rva_hex: format!("0x{entry_rva:x}"),
                unresolved_imports: unresolved,
                patched_tls_sites: patched_tls,
                exit_reason: format!("timeout after {timeout_secs}s"),
                exception_code_hex: None,
                fault_rip_hex: None,
                fault_rva_hex: None,
                fault_address_hex: None,
                stack_return_rvas: Vec::new(),
                xmem_allocated_bytes: xmem_bytes,
                vk_presented_frames: vk_frames,
                vk_vvl_errors: vk_errors,
                vk_vvl_warnings: vk_warnings,
                xmem_calls,
                dynamic_loads: dyn_loads,
                soft_breakpoints: soft_bps,
                soft_int3_sites: soft_int3_site_counts().into_iter().map(|(r, c)| (format!("image+{r:#x}"), c)).collect(),
                hle_call_counts: hle_call_counts(),
                hle_events: crate::callstats::events(),
            };
            let _ = std::fs::write(p, serde_json::to_string_pretty(&report).unwrap_or_default());
        }
        if let Some(ref dp) = dp_clone {
            let _ = hamlet_d3d12x::exports::flush_global_reports(dp);
        }
        hamlet_d3d12x::services::xtrace_flush();
        hamlet_d3d12x::exports::flush_pipeline_caches(3000);
        std::process::exit(0);
    });

    // Optional title-memory watch: `HAMLET_WATCH=rva[:bytes],...` (hex RVAs), sampled every
    // `HAMLET_WATCH_MS` (default 100) and logged to `hle_events` on first read and on change.
    crate::callstats::start_clock();
    if let Ok(spec) = std::env::var("HAMLET_WATCH") {
        let period = std::env::var("HAMLET_WATCH_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
        crate::callstats::spawn_memory_watch(base, end - base, crate::callstats::parse_watch_spec(&spec), period);
    }

    // Optional stall sampler: `HAMLET_STALL_DUMP_MS=<ms>` dumps every thread's stack when no
    // frame was presented for that long.
    crate::stall::spawn(base, end);
    crate::profile_watch::spawn(base);

    let veh = unsafe { AddVectoredExceptionHandler(1, Some(hamlet_veh_handler)) };
    // Install the strictly lock-free M7-V1 dirty-tracking / readback VEH AFTER `hamlet_veh_handler`
    // with `First=1`, placing it at the FRONT of the Windows VEH chain (ahead of the crash handler).
    let _mirror_veh = crate::xmem::install_mirror_veh();
    // Optional diagnostics, armed only once the handler that services them is in place:
    // `HAMLET_TRACE=rva,...` counts executions of title addresses, `HAMLET_POKE=secs:rva:hex,...`
    // writes title memory at a given time.
    if let Ok(spec) = std::env::var("HAMLET_TRACE") {
        crate::trace::install(base, end - base, &crate::trace::parse_trace_spec(&spec));
    }
    if let Ok(spec) = std::env::var("HAMLET_POKE") {
        crate::trace::spawn_pokes(base, end - base, crate::trace::parse_poke_spec(&spec));
    }
    let entry_fn: extern "system" fn() -> i32 = unsafe { std::mem::transmute(image.entry_point) };
    println!("[Hamlet Boot] Jumping to PE entry point...");
    let code = entry_fn();
    println!("[Hamlet Boot] Entry point returned cleanly with exit code {code}");
    print_vk_summary();

    if !veh.is_null() {
        unsafe { RemoveVectoredExceptionHandler(veh) };
    }
    xmem::cleanup_all_views();
    Ok(())
}

#[cfg(test)]
mod p3m12_tests {
    unsafe extern "system" fn first_of_four(a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
        a
    }

    /// m6 p3m12 (audit 5.3 items 1 and 2): the crash handler's call history lists the faulting
    /// thread's HLE import calls and frontend calls in one time order, with arguments, and the
    /// caller of an HLE import as an image RVA when it lies in the image.
    #[test]
    fn fault_call_history_merges_both_rings_in_time_order() {
        let entry = crate::callstats::counted("test:fault-history", first_of_four as *const () as usize);
        let f: unsafe extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        let me = hamlet_d3d12x::callring::current_thread_id();
        hamlet_d3d12x::callring::push("TestKind", "Before", 0x1001);
        hamlet_d3d12x::callring::amend_args([7, 8, 9]);
        assert_eq!(unsafe { f(0xAA, 0xBB, 0xCC, 0xDD) }, 0xAA);
        hamlet_d3d12x::callring::push("TestKind", "After", 0x1002);
        // An "image" that covers this test's own code, so the return address prints as an RVA.
        let here = fault_call_history_merges_both_rings_in_time_order as *const () as usize;
        let (base, end) = (here & !0xFFFF_FFF, (here & !0xFFFF_FFF) + 0x2000_0000);
        let lines = super::recent_call_lines(me, base, end);
        assert_eq!(lines[0], format!("recent calls of faulting thread {me} (oldest first):"));
        let split = lines.iter().position(|l| l == "recent calls of every thread (oldest first):").expect("second list");
        let mine = &lines[1..split];
        let at = |needle: &str| mine.iter().position(|l| l.contains(needle)).unwrap_or_else(|| panic!("{needle} missing in {mine:?}"));
        let (before, hle, after) = (at("TestKind::Before this=0x1001 args=[0x7, 0x8, 0x9]"), at("hle test:fault-history args=[0xaa, 0xbb, 0xcc, 0xdd] ret=image+0x"), at("TestKind::After this=0x1002"));
        assert!(before < hle && hle < after, "{mine:?}");
        assert!(mine.iter().all(|l| l.contains(&format!("tid={me} "))), "only the faulting thread's calls: {mine:?}");
        assert!(mine.len() <= super::FAULT_THREAD_CALLS);
        assert!(lines[split + 1..].len() <= super::FAULT_PROCESS_CALLS && lines.len() > split + 1);
        // A thread that made no call gets an explicit empty list.
        let none = super::recent_call_lines(0xFFFF_FFF0, base, end);
        assert_eq!(none[1], "  (none recorded)");
    }
}
