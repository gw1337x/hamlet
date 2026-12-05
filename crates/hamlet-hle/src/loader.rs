use crate::thunks::{ThunkRegistry, unresolved_import_trap};
use anyhow::{Result, bail};
use hamlet_pe::{
    DIR_EXCEPTION, IMAGE_REL_BASED_DIR64, IMAGE_REL_BASED_HIGHLOW, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, PeImage,
};
use std::ffi::c_void;
use std::ptr::NonNull;
use windows_sys::Win32::System::Diagnostics::Debug::{
    IMAGE_RUNTIME_FUNCTION_ENTRY, RtlAddFunctionTable, RtlDeleteFunctionTable,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};

/// A PE32+ executable mapped into host virtual memory, relocated, IAT-patched, and SEH-registered.
pub struct MappedImage {
    pub pe: PeImage,
    pub base: NonNull<u8>,
    pub size: usize,
    pub entry_point: usize,
    pub unresolved_count: usize,
    pdata_registered: Option<*mut IMAGE_RUNTIME_FUNCTION_ENTRY>,
}

impl MappedImage {
    pub fn load(bytes: &[u8], registry: &ThunkRegistry) -> Result<Self> {
        let pe = PeImage::parse(bytes)?;
        let size = pe.size_of_image as usize;
        if size == 0 {
            bail!("PE SizeOfImage is 0");
        }

        // Try preferred ImageBase first, then fall back to OS-chosen base (relocating via .reloc).
        let mut raw = unsafe {
            VirtualAlloc(
                pe.image_base as *const c_void,
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if raw.is_null() {
            raw = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    size,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
        }
        let base = NonNull::new(raw as *mut u8)
            .ok_or_else(|| anyhow::anyhow!("VirtualAlloc({size} bytes) for PE image failed"))?;

        // Copy PE headers
        let hdr_len = (pe.size_of_headers as usize).min(bytes.len()).min(size);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.as_ptr(), hdr_len);
        }

        // Copy each section to its VirtualAddress
        for sec in &pe.sections {
            let va = sec.virtual_address as usize;
            let raw_off = sec.raw_offset as usize;
            let copy_len = (sec.raw_size as usize)
                .min(bytes.len().saturating_sub(raw_off))
                .min(size.saturating_sub(va));
            if copy_len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr().add(raw_off),
                        base.as_ptr().add(va),
                        copy_len,
                    );
                }
            }
        }

        // Apply base relocations if mapped away from preferred ImageBase
        let delta = (base.as_ptr() as u64).wrapping_sub(pe.image_base);
        if delta != 0 {
            for reloc in &pe.relocations {
                let off = reloc.rva as usize;
                match reloc.kind {
                    IMAGE_REL_BASED_DIR64 => {
                        if off + 8 <= size {
                            unsafe {
                                let p = base.as_ptr().add(off) as *mut u64;
                                let old = std::ptr::read_unaligned(p);
                                std::ptr::write_unaligned(p, old.wrapping_add(delta));
                            }
                        }
                    }
                    IMAGE_REL_BASED_HIGHLOW => {
                        if off + 4 <= size {
                            unsafe {
                                let p = base.as_ptr().add(off) as *mut u32;
                                let old = std::ptr::read_unaligned(p);
                                std::ptr::write_unaligned(p, old.wrapping_add(delta as u32));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Patch IAT entries (non-delay-load imports)
        let mut unresolved_count = 0usize;
        for dll in &pe.imports {
            if dll.is_delay_load {
                continue;
            }
            for imp in &dll.entries {
                let iat_off = imp.iat_rva as usize;
                if iat_off + 8 > size {
                    continue;
                }
                let (_, resolved) = registry.resolve(&dll.dll_name, &imp.symbol);
                let target = match resolved {
                    Some(addr) => addr as u64,
                    None => {
                        unresolved_count += 1;
                        unresolved_import_trap as *const () as u64
                    }
                };
                unsafe {
                    let slot = base.as_ptr().add(iat_off) as *mut u64;
                    std::ptr::write_unaligned(slot, target);
                }
            }
        }

        // Apply section memory protections
        for sec in &pe.sections {
            let va = sec.virtual_address as usize;
            let span = (sec.virtual_size.max(sec.raw_size) as usize).min(size.saturating_sub(va));
            if span == 0 {
                continue;
            }
            let protect = section_characteristics_to_protect(sec.characteristics);
            let mut old = 0u32;
            unsafe {
                VirtualProtect(base.as_ptr().add(va) as *const c_void, span, protect, &mut old);
            }
        }

        // Register Win64 .pdata unwind table for SEH / C++ exceptions
        let pdata_registered = if let Some(exc_dir) = pe.directory(DIR_EXCEPTION) {
            let count = exc_dir.size / 12;
            let rva = exc_dir.rva as usize;
            if count > 0 && rva + (exc_dir.size as usize) <= size {
                let table_ptr =
                    unsafe { base.as_ptr().add(rva) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY };
                let ok = unsafe { RtlAddFunctionTable(table_ptr, count, base.as_ptr() as u64) };
                if ok != 0 { Some(table_ptr) } else { None }
            } else {
                None
            }
        } else {
            None
        };

        let entry_point = (base.as_ptr() as usize) + (pe.entry_point_rva as usize);
        Ok(Self {
            pe,
            base,
            size,
            entry_point,
            unresolved_count,
            pdata_registered,
        })
    }
}

impl Drop for MappedImage {
    fn drop(&mut self) {
        if let Some(table_ptr) = self.pdata_registered {
            unsafe {
                RtlDeleteFunctionTable(table_ptr);
            }
        }
        unsafe {
            VirtualFree(self.base.as_ptr() as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

fn section_characteristics_to_protect(ch: u32) -> u32 {
    let r = (ch & IMAGE_SCN_MEM_READ) != 0;
    let w = (ch & IMAGE_SCN_MEM_WRITE) != 0;
    let x = (ch & IMAGE_SCN_MEM_EXECUTE) != 0;
    match (r, w, x) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (true, false, true) => PAGE_EXECUTE_READ,
        (false, false, true) => PAGE_EXECUTE,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}
