//! Diagnostic tracepoints inside the mapped title image.
//!
//! `HAMLET_TRACE=rva[,rva...]` (hex RVAs of instruction starts) plants a one-byte breakpoint at
//! each address. The boot exception handler forwards breakpoint and single-step exceptions here:
//! a hit is counted, its first few occurrences are logged with the argument registers and the
//! return address, the original byte is restored for one instruction (trap flag), and the
//! breakpoint is re-armed on the following single-step. Hits by a second thread during that one
//! instruction are missed; this is a counting aid, not a debugger.
//!
//! `HAMLET_TRACE_LOG=n` sets how many hits per address are logged in full (default 6).
//!
//! `HAMLET_POKE=seconds:rva:hexbytes[,...]` writes bytes into the image at a given time after
//! boot. Both exist to answer "does the title ever get here?" and "what if this were set?"
//! without an external debugger, and do nothing unless the variables are set.

use crate::callstats::event;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache};
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

const TRAP_FLAG: u32 = 0x100;
/// Hits per tracepoint that are logged in full (`HAMLET_TRACE_LOG` overrides); all are counted.
const DEFAULT_LOGGED_HITS_PER_SITE: u64 = 6;

struct Site {
    rva: usize,
    original: u8,
    hits: AtomicU64,
}

struct Tracer {
    base: usize,
    size: usize,
    /// Keyed by absolute address.
    sites: HashMap<usize, Site>,
    /// Thread id -> breakpoint address to re-arm after its single step.
    pending: Mutex<HashMap<u32, usize>>,
    logged_hits: u64,
}

static TRACER: OnceLock<Tracer> = OnceLock::new();
static ARMED: AtomicUsize = AtomicUsize::new(0);

fn parse_hex(text: &str) -> Option<usize> {
    let t = text.trim();
    let t = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    usize::from_str_radix(t, 16).ok()
}

/// Parse a comma-separated list of hex RVAs, dropping duplicates and unparsable items.
pub fn parse_trace_spec(text: &str) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for rva in text.split(',').filter_map(parse_hex) {
        if !out.contains(&rva) {
            out.push(rva);
        }
    }
    out
}

/// One timed write: `(seconds after boot, rva, bytes)`.
pub type Poke = (f64, usize, Vec<u8>);

/// Parse `seconds:rva:hexbytes[,...]`.
pub fn parse_poke_spec(text: &str) -> Vec<Poke> {
    text.split(',')
        .filter_map(|item| {
            let mut parts = item.trim().splitn(3, ':');
            let seconds = parts.next()?.trim().parse::<f64>().ok()?;
            let rva = parse_hex(parts.next()?)?;
            let hex = parts.next()?.trim();
            if hex.is_empty() || hex.len() % 2 != 0 {
                return None;
            }
            let bytes = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
                .collect::<Option<Vec<u8>>>()?;
            Some((seconds, rva, bytes))
        })
        .collect()
}

unsafe fn write_code_byte(addr: usize, value: u8) -> bool {
    let mut old = 0u32;
    unsafe {
        if VirtualProtect(addr as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::write_volatile(addr as *mut u8, value);
        let mut ignored = 0u32;
        VirtualProtect(addr as *const _, 1, old, &mut ignored);
        FlushInstructionCache(GetCurrentProcess(), addr as *const _, 1);
    }
    true
}

/// Plant the tracepoints. Call once, after the image is mapped and before its entry point runs.
pub fn install(base: usize, size: usize, rvas: &[usize]) {
    if rvas.is_empty() {
        return;
    }
    let mut sites = HashMap::new();
    for &rva in rvas.iter().filter(|&&rva| rva < size) {
        let addr = base + rva;
        let original = unsafe { std::ptr::read_volatile(addr as *const u8) };
        sites.insert(addr, Site { rva, original, hits: AtomicU64::new(0) });
    }
    let logged_hits = std::env::var("HAMLET_TRACE_LOG")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_LOGGED_HITS_PER_SITE);
    if TRACER.set(Tracer { base, size, sites, pending: Mutex::new(HashMap::new()), logged_hits }).is_err() {
        return;
    }
    let tracer = TRACER.get().unwrap();
    for (&addr, site) in &tracer.sites {
        if unsafe { write_code_byte(addr, 0xCC) } {
            ARMED.fetch_add(1, Ordering::SeqCst);
        } else {
            event(format!("trace image+0x{:x}: could not be armed", site.rva));
        }
    }
    event(format!("trace: {} tracepoints armed", ARMED.load(Ordering::SeqCst)));
}

fn describe(tracer: &Tracer, addr: usize) -> String {
    if addr >= tracer.base && addr - tracer.base < tracer.size {
        format!("image+0x{:x}", addr - tracer.base)
    } else {
        format!("0x{addr:x}")
    }
}

/// Image addresses found in the first qwords above `rsp` (skipping the return address itself):
/// a cheap, unwinder-free approximation of the call chain. Entries may include stale values.
unsafe fn image_addresses_on_stack(tracer: &Tracer, rsp: usize) -> Vec<String> {
    const QWORDS: usize = 160;
    const MAX_FOUND: usize = 14;
    let mut found = Vec::new();
    if rsp == 0 || rsp % 8 != 0 {
        return found;
    }
    // Stay inside the page run that is certainly mapped: the thread's own stack above `rsp`.
    let mut info: windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let got = unsafe {
        windows_sys::Win32::System::Memory::VirtualQuery(rsp as *const _, &mut info, std::mem::size_of_val(&info))
    };
    if got == 0 {
        return found;
    }
    let region_end = info.BaseAddress as usize + info.RegionSize;
    for slot in 1..QWORDS {
        let at = rsp + slot * 8;
        if at + 8 > region_end {
            break;
        }
        let value = unsafe { std::ptr::read_volatile(at as *const usize) };
        if value >= tracer.base && value - tracer.base < tracer.size {
            found.push(format!("+0x{:x}", value - tracer.base));
            if found.len() >= MAX_FOUND {
                break;
            }
        }
    }
    found
}

/// Handle a breakpoint exception. Returns `true` if it was one of ours (execution continues at
/// the same address with the original instruction restored for one step).
///
/// # Safety
/// `ctx` must be the faulting thread's context record from the exception handler.
pub unsafe fn on_breakpoint(ctx: &mut CONTEXT) -> bool {
    let Some(tracer) = TRACER.get() else {
        return false;
    };
    let addr = ctx.Rip as usize;
    let Some(site) = tracer.sites.get(&addr) else {
        return false;
    };
    let n = site.hits.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= tracer.logged_hits {
        let ret = unsafe { std::ptr::read_volatile(ctx.Rsp as *const usize) };
        event(format!(
            "trace image+0x{:x} hit #{n} tid={} rcx=0x{:x} rdx=0x{:x} r8=0x{:x} r9=0x{:x} [rsp]={} stack=[{}]",
            site.rva,
            unsafe { GetCurrentThreadId() },
            ctx.Rcx,
            ctx.Rdx,
            ctx.R8,
            ctx.R9,
            describe(tracer, ret),
            unsafe { image_addresses_on_stack(tracer, ctx.Rsp as usize) }.join(" ")
        ));
    }
    unsafe { write_code_byte(addr, site.original) };
    tracer.pending.lock().unwrap_or_else(|p| p.into_inner()).insert(unsafe { GetCurrentThreadId() }, addr);
    ctx.EFlags |= TRAP_FLAG;
    true
}

/// Handle a single-step exception. Returns `true` if it re-armed one of our tracepoints.
///
/// # Safety
/// `ctx` must be the faulting thread's context record from the exception handler.
pub unsafe fn on_single_step(ctx: &mut CONTEXT) -> bool {
    let Some(tracer) = TRACER.get() else {
        return false;
    };
    let pending = tracer.pending.lock().unwrap_or_else(|p| p.into_inner()).remove(&unsafe { GetCurrentThreadId() });
    let Some(addr) = pending else {
        return false;
    };
    unsafe { write_code_byte(addr, 0xCC) };
    ctx.EFlags &= !TRAP_FLAG;
    true
}

/// Hit counts per tracepoint (including those never hit), for the boot trace.
pub fn hit_counts() -> Vec<(String, u64)> {
    let Some(tracer) = TRACER.get() else {
        return Vec::new();
    };
    let mut out: Vec<(String, u64)> = tracer
        .sites
        .values()
        .map(|s| (format!("trace image+0x{:08x}", s.rva), s.hits.load(Ordering::Relaxed)))
        .collect();
    out.sort();
    out
}

/// Apply each poke at its time on a background thread, logging what was overwritten.
pub fn spawn_pokes(base: usize, size: usize, mut pokes: Vec<Poke>) {
    pokes.retain(|(_, rva, bytes)| rva.checked_add(bytes.len()).is_some_and(|end| end <= size));
    if pokes.is_empty() {
        return;
    }
    pokes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let started = std::time::Instant::now();
    let _ = std::thread::Builder::new().name("hamlet-poke".into()).spawn(move || {
        for (seconds, rva, bytes) in pokes {
            let due = std::time::Duration::from_secs_f64(seconds.max(0.0));
            if let Some(wait) = due.checked_sub(started.elapsed()) {
                std::thread::sleep(wait);
            }
            let addr = base + rva;
            let before: String =
                (0..bytes.len()).map(|i| format!("{:02x}", unsafe { std::ptr::read_volatile((addr + i) as *const u8) })).collect();
            let mut old = 0u32;
            unsafe {
                // Data pages are already writable; this only matters for read-only targets.
                let changed = VirtualProtect(addr as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) != 0;
                for (i, b) in bytes.iter().enumerate() {
                    std::ptr::write_volatile((addr + i) as *mut u8, *b);
                }
                if changed {
                    let mut ignored = 0u32;
                    VirtualProtect(addr as *const _, bytes.len(), old, &mut ignored);
                }
            }
            let after: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            event(format!("poke image+0x{rva:x}: {before} -> {after}"));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_trace_and_poke_specs() {
        assert_eq!(parse_trace_spec("0x2348ed0, 2355d40,zz,2355d40,"), vec![0x2348ed0, 0x2355d40]);
        assert_eq!(
            parse_poke_spec("20:78acb20:0100000000000000, 1.5:0x10:ff, bad, 3:10:f"),
            vec![(20.0, 0x78acb20, vec![1, 0, 0, 0, 0, 0, 0, 0]), (1.5, 0x10, vec![0xff])]
        );
    }

    #[test]
    fn nothing_is_handled_without_tracepoints() {
        // The process-wide tracer is never installed by unit tests.
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        assert!(!unsafe { on_breakpoint(&mut ctx) });
        assert!(!unsafe { on_single_step(&mut ctx) });
        assert!(hit_counts().is_empty());
    }
}
