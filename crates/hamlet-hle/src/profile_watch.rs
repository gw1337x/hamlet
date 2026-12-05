//! Profile-watch probe (milestone 6 phase 3M-1): `HAMLET_PROFILE_WATCH=1` (off by default).
//!
//! After the saved profile container is read back with `S_OK`, hardware read/write watchpoints
//! (DR0..DR3, 4 bytes each) are set on every thread over four dwords of the title's global
//! profile buffer, and each hit is logged (thread, image-relative RIP, return RVAs) until
//! `MAX_HITS` is reached. This finds the code that consumes the profile.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext, SetThreadContext};
use windows_sys::Win32::System::Threading::{
    GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT,
    THREAD_SUSPEND_RESUME,
};

/// Image RVA of the title's global profile-buffer pointer (spec `m7_skip_wizard_spec.md` §3.1).
const BUFFER_PTR_RVA: usize = 0x78c_b680;
/// Dword offsets inside the profile buffer: entry count, then the three entry ids.
const WATCH_OFFSETS: [usize; 4] = [0x174, 0x17c, 0x184, 0x18c];
const MAX_HITS: usize = 64;
const CONTEXT_DEBUG: u32 = 0x0010_0000 | 0x10; // CONTEXT_AMD64 | CONTEXT_DEBUG_REGISTERS

static READ_OK: AtomicBool = AtomicBool::new(false);
static ARMED: AtomicBool = AtomicBool::new(false);
static HITS: AtomicUsize = AtomicUsize::new(0);

pub fn enabled() -> bool {
    std::env::var("HAMLET_PROFILE_WATCH").is_ok_and(|v| v == "1")
}

/// Called when the profile read returned `S_OK` for the data blob.
pub fn note_read_ok() {
    READ_OK.store(true, Ordering::Release);
}

/// Start the arming thread (no-op unless enabled).
pub fn spawn(base: usize) {
    if !enabled() {
        return;
    }
    std::thread::spawn(move || {
        while !READ_OK.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        let ptr_addr = base + BUFFER_PTR_RVA;
        let mut last = u64::MAX;
        let mut tick = 0u32;
        let dest = loop {
            let v = unsafe { std::ptr::read_volatile(ptr_addr as *const u64) };
            let sz = unsafe { std::ptr::read_volatile((ptr_addr + 8) as *const u64) };
            if v != last {
                crate::callstats::event(format!("profile-watch: buffer ptr={v:#x} size={sz:#x}"));
                last = v;
            }
            if v != 0 {
                break v as usize;
            }
            tick += 1;
            if tick > 400_000 {
                crate::callstats::event("profile-watch: buffer pointer stayed null; giving up");
                return;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        };
        crate::callstats::event(format!("profile-watch: buffer=0x{dest:x}; arming dword watches at +0x174/+0x17c/+0x184/+0x18c"));
        ARMED.store(true, Ordering::Release);
        // Threads can start later; re-apply to new ones for a while.
        let mut done: Vec<u32> = Vec::new();
        for _ in 0..200 {
            for tid in crate::stall::thread_ids_except_caller() {
                if !done.contains(&tid) && arm_thread(tid, dest) {
                    done.push(tid);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });
}

fn arm_thread(tid: u32, dest: usize) -> bool {
    let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, 0, tid) };
    if h.is_null() {
        return false;
    }
    let mut ok = false;
    if unsafe { SuspendThread(h) } != u32::MAX {
        #[repr(C, align(16))]
        struct Aligned(CONTEXT);
        let mut c: Aligned = unsafe { std::mem::zeroed() };
        c.0.ContextFlags = CONTEXT_DEBUG;
        if unsafe { GetThreadContext(h, &mut c.0) } != 0 {
            c.0.Dr0 = (dest + WATCH_OFFSETS[0]) as u64;
            c.0.Dr1 = (dest + WATCH_OFFSETS[1]) as u64;
            c.0.Dr2 = (dest + WATCH_OFFSETS[2]) as u64;
            c.0.Dr3 = (dest + WATCH_OFFSETS[3]) as u64;
            c.0.Dr6 = 0;
            // Local enable bits 0,2,4,6; RW=11 (read/write), LEN=11 (4 bytes) per slot.
            let mut dr7 = 0u64;
            for i in 0..4 {
                dr7 |= 1 << (2 * i);
                dr7 |= 0b1111 << (16 + 4 * i);
            }
            c.0.Dr7 = dr7;
            ok = unsafe { SetThreadContext(h, &c.0) } != 0;
        }
        unsafe { ResumeThread(h) };
    }
    unsafe { CloseHandle(h) };
    ok
}

/// Single-step handler: a watchpoint hit is logged and consumed. Returns true when handled.
///
/// # Safety
/// `ctx` must be the faulting thread's context record.
pub unsafe fn on_single_step(ctx: &mut CONTEXT, image_base: usize) -> bool {
    if !ARMED.load(Ordering::Acquire) || ctx.Dr6 & 0xF == 0 {
        return false;
    }
    let which = (ctx.Dr6 & 0xF).trailing_zeros() as usize;
    let n = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= MAX_HITS {
        let rvas: Vec<String> = crate::boot::stack_rvas_above(ctx.Rsp as usize, 256, 8)
            .into_iter()
            .map(|r| format!("{r:#x}"))
            .collect();
        let rip = ctx.Rip as usize;
        let rip_s = if rip >= image_base && rip < image_base + 0x8000_0000 {
            format!("image+{:#x}", rip - image_base)
        } else {
            format!("{rip:#x}")
        };
        crate::callstats::event(format!(
            "profile-watch hit #{n}: +{:#x} tid={} rip={rip_s} ret=[{}]",
            WATCH_OFFSETS[which.min(3)],
            unsafe { GetCurrentThreadId() },
            rvas.join(",")
        ));
    }
    if n >= MAX_HITS {
        ctx.Dr7 = 0;
    }
    ctx.Dr6 = 0;
    true
}
