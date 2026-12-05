use anyhow::{Result, bail};
use hamlet_pe::{DIR_TLS, IMAGE_SCN_MEM_EXECUTE, PeImage};
use std::ffi::c_void;
use std::sync::OnceLock;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TlsAlloc, TlsSetValue};

const TLS_LOAD_LEN: usize = 9;
const THUNK_STRIDE: usize = 256;

struct GuestTlsTemplate {
    slot: u32,
    raw_start: usize,
    raw_len: usize,
    total_bytes: usize,
}

static GUEST_TLS: OnceLock<GuestTlsTemplate> = OnceLock::new();

/// Allocate and initialize a fresh static TLS block + 1-entry pointer array for the calling thread.
extern "C" fn hamlet_init_thread_tls_array() -> *mut usize {
    let Some(tpl) = GUEST_TLS.get() else {
        return std::ptr::null_mut();
    };
    let tls_block = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            tpl.total_bytes,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as *mut u8;
    if tls_block.is_null() {
        return std::ptr::null_mut();
    }
    if tpl.raw_start != 0 && tpl.raw_len > 0 {
        unsafe { std::ptr::copy_nonoverlapping(tpl.raw_start as *const u8, tls_block, tpl.raw_len) };
    }
    let tls_array = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4096,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as *mut usize;
    if tls_array.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        *tls_array = tls_block as usize;
        TlsSetValue(tpl.slot, tls_array as *const c_void);
    }
    tls_array
}

/// Prepare thread-safe per-thread static TLS for a manually mapped PE32+ executable.
///
/// Rewrites every `mov r64, gs:[0x58]` inside executable sections to call a register- and
/// flag-preserving thunk backed by a dedicated Win32 `TlsAlloc()` slot (`TEB->TlsSlots[slot]`).
/// Every thread (main and spawned workers) gets its own isolated copy of the PE static TLS
/// template on first access.
pub unsafe fn init_static_tls(base: usize, pe: &PeImage) -> Result<usize> {
    let Some(tls) = pe.tls else {
        return Ok(0);
    };
    let Some(tls_dir) = pe.directory(DIR_TLS) else {
        return Ok(0);
    };

    let index_va = unsafe { *((base + tls_dir.rva as usize + 16) as *const usize) };
    if index_va == 0 {
        return Ok(0);
    }
    let index_ptr = index_va as *mut u32;

    let raw_len = tls
        .end_address_of_raw_data
        .saturating_sub(tls.start_address_of_raw_data) as usize;
    let total_bytes = (raw_len + tls.size_of_zero_fill as usize).max(64);
    let raw_start = unsafe { *((base + tls_dir.rva as usize) as *const usize) };

    let slot = unsafe { TlsAlloc() };
    if slot >= 64 {
        bail!("TlsAlloc() returned slot {slot} >= 64 (cannot use inline TEB->TlsSlots fast path)");
    }

    let _ = GUEST_TLS.set(GuestTlsTemplate {
        slot,
        raw_start,
        raw_len,
        total_bytes,
    });

    // Pre-initialize the main thread's TLS slot immediately and set guest _tls_index = 0.
    let main_arr = hamlet_init_thread_tls_array();
    if main_arr.is_null() {
        bail!("Failed to allocate initial static TLS block for main thread");
    }
    unsafe { *index_ptr = 0 };

    // Allocate near-image thunk page within +/- 2 GiB so 5-byte `call rel32` reaches it.
    let thunk_base = alloc_near(base, pe.size_of_image as usize)?;
    emit_tls_thunks(thunk_base, slot)?;

    let mut patched = 0usize;
    for sec in pe
        .sections
        .iter()
        .filter(|s| (s.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0)
    {
        let start = base + sec.virtual_address as usize;
        let len = sec.virtual_size.max(sec.raw_size) as usize;
        if len < TLS_LOAD_LEN {
            continue;
        }
        let mut old = 0u32;
        if unsafe { VirtualProtect(start as *const c_void, len, PAGE_EXECUTE_READWRITE, &mut old) }
            == 0
        {
            bail!("VirtualProtect(RWX) failed for section {}", sec.name);
        }
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += patch_gs58_loads(code, start, thunk_base as usize);
        unsafe {
            VirtualProtect(start as *const c_void, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as *const c_void, len);
        }
    }

    Ok(patched)
}

fn alloc_near(base: usize, image_size: usize) -> Result<*mut u8> {
    let aligned_end = (base + image_size + 0xFFFF) & !0xFFFF;
    let aligned_start = base & !0xFFFF;
    for step in 1usize..0x6000 {
        let delta = step * 0x10_0000;
        for cand in [aligned_end.checked_add(delta), aligned_start.checked_sub(delta)] {
            if let Some(addr) = cand {
                let ptr = unsafe {
                    VirtualAlloc(
                        addr as *const c_void,
                        4096,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                } as *mut u8;
                if !ptr.is_null() {
                    return Ok(ptr);
                }
            }
        }
    }
    bail!("Failed to allocate TLS thunk page within +/- 2 GiB of image")
}

/// Emit 16 register-specific, flag-preserving, thread-safe thunks:
/// Fast path reads `gs:[0x1480 + slot * 8]` directly; slow path saves volatile GP + XMM0..5,
/// calls `hamlet_init_thread_tls_array()`, writes the result to `reg`, restores all state, returns.
fn emit_tls_thunks(block: *mut u8, slot: u32) -> Result<()> {
    let teb_off = 0x1480u32 + slot * 8;
    let helper_addr = hamlet_init_thread_tls_array as *const () as u64;

    for reg in 0u8..16 {
        if reg == 4 {
            continue; // RSP is never a TLS destination
        }
        let mut c: Vec<u8> = Vec::with_capacity(160);
        let hi = (reg >> 3) & 1;
        let lo = reg & 7;

        // pushfq (RSP moves from 8 mod 16 -> 0 mod 16)
        c.push(0x9C);
        // mov reg, gs:[teb_off]
        c.push(0x65);
        c.push(0x48 | (hi << 2)); // REX.W + REX.R
        c.push(0x8B);
        c.push(0x04 | (lo << 3)); // ModRM: reg, SIB
        c.push(0x25); // SIB: disp32
        c.extend_from_slice(&teb_off.to_le_bytes());
        // test reg, reg
        c.push(0x48 | (hi << 2) | hi); // REX.W + REX.R + REX.B
        c.push(0x85);
        c.push(0xC0 | (lo << 3) | lo);
        // jz +2 (skip popfq; ret)
        c.extend_from_slice(&[0x74, 0x02]);
        // popfq; ret
        c.push(0x9D);
        c.push(0xC3);

        // Slow path: save all 7 volatile GP regs (push rax, rcx, rdx, r8, r9, r10, r11)
        // Order on stack from high to low: [rflags] [rax] [rcx] [rdx] [r8] [r9] [r10] [r11] <- RSP
        // Stack alignment after 7 pushes: 8 mod 16.
        c.push(0x50); // push rax (offset +48 from post-push RSP)
        c.push(0x51); // push rcx (+40)
        c.push(0x52); // push rdx (+32)
        c.extend_from_slice(&[0x41, 0x50]); // push r8  (+24)
        c.extend_from_slice(&[0x41, 0x51]); // push r9  (+16)
        c.extend_from_slice(&[0x41, 0x52]); // push r10 (+8)
        c.extend_from_slice(&[0x41, 0x53]); // push r11 (+0)

        // Save RBP and dynamically 16-byte align RSP so calling Rust / Win32 is ABI-valid
        // regardless of whether the guest call site had RSP at 0 mod 16 or 8 mod 16.
        c.push(0x55); // push rbp
        c.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        // Allocate 0x80 bytes: 0x20 shadow + 0x60 for XMM0..5 (RSP stays 0 mod 16)
        c.extend_from_slice(&[0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00]); // sub rsp, 0x80
        for x in 0u8..6 {
            // movdqu [rsp + 0x20 + x*16], xmm{x}
            let disp = 0x20u8 + x * 16;
            c.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x44 | (x << 3), 0x24, disp]);
        }

        // mov rax, helper_addr; call rax
        c.extend_from_slice(&[0x48, 0xB8]);
        c.extend_from_slice(&helper_addr.to_le_bytes());
        c.extend_from_slice(&[0xFF, 0xD0]);

        // Restore XMM0..5 and restore RSP/RBP
        for x in 0u8..6 {
            let disp = 0x20u8 + x * 16;
            c.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x44 | (x << 3), 0x24, disp]);
        }
        c.extend_from_slice(&[0x48, 0x89, 0xEC]); // mov rsp, rbp
        c.push(0x5D); // pop rbp

        // Store returned RAX into the target register (either saved stack slot for volatile reg,
        // or directly into `reg` for non-volatile reg).
        let volatile_slot: Option<u8> = match reg {
            0 => Some(48),  // rax
            1 => Some(40),  // rcx
            2 => Some(32),  // rdx
            8 => Some(24),  // r8
            9 => Some(16),  // r9
            10 => Some(8),  // r10
            11 => Some(0),  // r11
            _ => None,
        };
        if let Some(off) = volatile_slot {
            // mov [rsp + off], rax
            c.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, off]);
        } else {
            // mov reg, rax (REX.W + REX.B, 0x89, ModRM = 11_000_lo)
            c.extend_from_slice(&[0x48 | hi, 0x89, 0xC0 | lo]);
        }

        // Pop 7 volatile GP regs, popfq, ret
        c.extend_from_slice(&[0x41, 0x5B]); // pop r11
        c.extend_from_slice(&[0x41, 0x5A]); // pop r10
        c.extend_from_slice(&[0x41, 0x59]); // pop r9
        c.extend_from_slice(&[0x41, 0x58]); // pop r8
        c.push(0x5A); // pop rdx
        c.push(0x59); // pop rcx
        c.push(0x58); // pop rax
        c.push(0x9D); // popfq
        c.push(0xC3); // ret

        assert!(c.len() <= THUNK_STRIDE);
        let dst = unsafe { block.add((reg as usize) * THUNK_STRIDE) };
        unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), dst, c.len()) };
    }

    let mut old = 0u32;
    if unsafe { VirtualProtect(block as *const c_void, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!("VirtualProtect(RX) failed for TLS thunk page");
    }
    unsafe { FlushInstructionCache(GetCurrentProcess(), block as *const c_void, 4096) };
    Ok(())
}

/// Rewrite every 9-byte `mov r64, gs:[0x58]` (`65 48/4C 8B ModRM 25 58 00 00 00`) into
/// `call rel32(thunk[reg]); nop4`.
fn patch_gs58_loads(code: &mut [u8], base_va: usize, thunk_base: usize) -> usize {
    let mut patched = 0usize;
    let mut i = 0usize;
    while i + TLS_LOAD_LEN <= code.len() {
        let c = &code[i..i + TLS_LOAD_LEN];
        let rex = c[1];
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && (c[3] & 0xC7) == 0x04
            && c[4..] == [0x25, 0x58, 0x00, 0x00, 0x00]
        {
            let reg = (((c[3] >> 3) & 7) as usize) | if (rex & 4) != 0 { 8 } else { 0 };
            if reg != 4 {
                let target = thunk_base + reg * THUNK_STRIDE;
                let rel = (target as i64) - ((base_va + i + 5) as i64);
                if let Ok(rel32) = i32::try_from(rel) {
                    code[i] = 0xE8;
                    code[i + 1..i + 5].copy_from_slice(&rel32.to_le_bytes());
                    code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]); // 4-byte NOP
                    patched += 1;
                    i += TLS_LOAD_LEN;
                    continue;
                }
            }
        }
        i += 1;
    }
    patched
}
