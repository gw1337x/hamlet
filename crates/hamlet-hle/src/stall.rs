//! Stall sampler (milestone 6 phase 2E diagnosis): `HAMLET_STALL_DUMP_MS=<ms>`.
//!
//! When no frame has been presented for `<ms>`, every other thread of the process is suspended
//! in turn, its `RIP` and the image return addresses on its stack are captured, and the thread
//! is resumed at once. Nothing is allocated or locked while a thread is suspended (it may hold
//! the heap lock); text is built afterwards. At most `HAMLET_STALL_DUMPS` dumps (default 3), one
//! per stall, each also written to `hle_events`.

use std::time::Duration;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
};

const STACK_QWORDS: usize = 2048;
const MAX_RVAS: usize = 12;

#[repr(C)]
struct ThreadEntry32 {
    size: u32,
    usage: u32,
    thread_id: u32,
    owner_process_id: u32,
    base_pri: i32,
    delta_pri: i32,
    flags: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> HANDLE;
    fn Thread32First(snap: HANDLE, te: *mut ThreadEntry32) -> i32;
    fn Thread32Next(snap: HANDLE, te: *mut ThreadEntry32) -> i32;
    fn GetThreadDescription(thread: HANDLE, desc: *mut *mut u16) -> i32;
    fn LocalFree(p: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
}

#[repr(C, align(16))]
struct AlignedContext(CONTEXT);

/// Thread ids of this process other than the caller (for the profile-watch arming thread).
pub(crate) fn thread_ids_except_caller() -> Vec<u32> {
    other_threads()
}

/// Thread ids of this process other than the caller.
fn other_threads() -> Vec<u32> {
    const TH32CS_SNAPTHREAD: u32 = 0x4;
    let pid = unsafe { GetCurrentProcessId() };
    let me = unsafe { GetCurrentThreadId() };
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    let mut out = Vec::new();
    if snap == INVALID_HANDLE_VALUE {
        return out;
    }
    let mut te = ThreadEntry32 { size: size_of::<ThreadEntry32>() as u32, usage: 0, thread_id: 0, owner_process_id: 0, base_pri: 0, delta_pri: 0, flags: 0 };
    let mut ok = unsafe { Thread32First(snap, &mut te) } != 0;
    while ok {
        if te.owner_process_id == pid && te.thread_id != me {
            out.push(te.thread_id);
        }
        ok = unsafe { Thread32Next(snap, &mut te) } != 0;
    }
    unsafe { CloseHandle(snap) };
    out
}

fn thread_name(h: HANDLE) -> String {
    let mut p: *mut u16 = std::ptr::null_mut();
    if unsafe { GetThreadDescription(h, &mut p) } < 0 || p.is_null() {
        return String::new();
    }
    let mut n = 0;
    while n < 256 && unsafe { *p.add(n) } != 0 {
        n += 1;
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, n) });
    unsafe { LocalFree(p.cast()) };
    s
}

/// `(rip, image return addresses)` of thread `h`, sampled while it is suspended. `stack` is the
/// caller's scratch buffer (no allocation happens while the thread is stopped).
fn sample(h: HANDLE, stack: &mut [u64; STACK_QWORDS]) -> Option<(u64, usize)> {
    if unsafe { SuspendThread(h) } == u32::MAX {
        return None;
    }
    let mut ctx: AlignedContext = unsafe { std::mem::zeroed() };
    ctx.0.ContextFlags = 0x0010_0001 | 0x0010_0002; // CONTEXT_AMD64 | CONTROL | INTEGER
    let got = unsafe { GetThreadContext(h, &mut ctx.0) } != 0;
    let mut n = 0;
    if got {
        let rsp = ctx.0.Rsp as usize & !7;
        // Copy what is readable of the stack; stop at the first unreadable page.
        let mut k = 0;
        while k < STACK_QWORDS {
            let a = rsp + k * 8;
            if a & 0xFFF == 0 || k == 0 {
                if !readable(a) {
                    break;
                }
            }
            stack[k] = unsafe { std::ptr::read_volatile(a as *const u64) };
            k += 1;
        }
        n = k;
    }
    unsafe { ResumeThread(h) };
    got.then_some((ctx.0.Rip, n))
}

fn readable(addr: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(addr as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && mbi.State == MEM_COMMIT && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && mbi.Protect != 0
}

/// Module-relative text for `a`: `image+0x..` for the title, `name+0x..` for loaded modules.
pub(crate) fn where_is(a: u64, image_base: usize, image_end: usize) -> String {
    let a = a as usize;
    if a >= image_base && a < image_end {
        return format!("image+0x{:x}", a - image_base);
    }
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
    let mut m = std::ptr::null_mut();
    if unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, a as *const u16, &mut m) } != 0 {
        let mut buf = [0u16; 260];
        let n = unsafe { GetModuleFileNameW(m, buf.as_mut_ptr(), 260) } as usize;
        let full = String::from_utf16_lossy(&buf[..n]);
        let name = full.rsplit('\\').next().unwrap_or("?").to_string();
        return format!("{name}+0x{:x}", a - m as usize);
    }
    format!("0x{a:x}")
}

/// One dump of every other thread: `tid name rip [return addresses]` per line.
pub fn dump_threads(image_base: usize, image_end: usize) -> Vec<String> {
    let mut stack = Box::new([0u64; STACK_QWORDS]);
    let mut lines = Vec::new();
    for tid in other_threads() {
        let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
        if h.is_null() {
            continue;
        }
        let name = thread_name(h);
        let s = sample(h, &mut stack);
        unsafe { CloseHandle(h) };
        let Some((rip, n)) = s else { continue };
        let rets: Vec<String> = stack[..n]
            .iter()
            .filter(|&&v| (v as usize) >= image_base && (v as usize) < image_end)
            .take(MAX_RVAS)
            .map(|&v| format!("image+0x{:x}", v as usize - image_base))
            .collect();
        let name = if tid == hamlet_d3d12x::vk_bridge::present_thread_id() { format!("{name}*PresentX*") } else { name };
        lines.push(format!("tid {tid} '{name}' rip={} rets=[{}]", where_is(rip, image_base, image_end), rets.join(" ")));
    }
    lines
}

/// Start the sampler if `HAMLET_STALL_DUMP_MS` is set.
pub fn spawn(image_base: usize, image_end: usize) {
    let Some(ms) = std::env::var("HAMLET_STALL_DUMP_MS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| m >= 200) else {
        return;
    };
    let max_dumps: u32 = std::env::var("HAMLET_STALL_DUMPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let _ = std::thread::Builder::new().name("hamlet-stall-sampler".into()).spawn(move || {
        let mut last = crate::boot::vk_summary().0;
        let mut since = std::time::Instant::now();
        let mut dumped_this_stall = false;
        let mut dumps = 0;
        while dumps < max_dumps {
            std::thread::sleep(Duration::from_millis(100));
            let now = crate::boot::vk_summary().0;
            if now != last {
                last = now;
                since = std::time::Instant::now();
                dumped_this_stall = false;
                continue;
            }
            // Only once frames have started (boot itself presents nothing for a while).
            if now == 0 || dumped_this_stall || since.elapsed() < Duration::from_millis(ms) {
                continue;
            }
            dumped_this_stall = true;
            dumps += 1;
            let lines = dump_threads(image_base, image_end);
            eprintln!("[Hamlet stall] no frame for {} ms after frame {now}; {} threads:", since.elapsed().as_millis(), lines.len());
            for l in &lines {
                eprintln!("  {l}");
            }
            crate::callstats::event(format!("stall dump after frame {now}: {}", lines.join(" | ")));
        }
    });
}
