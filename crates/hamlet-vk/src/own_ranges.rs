//! Host ranges of Hamlet's own host-visible Vulkan mappings: the page table, its zero page and
//! write sink, the marker and diagnostics buffers, the indirect sanitizer ring, upload staging
//! and readback buffers.
//!
//! The frontend adopts committed read-write memory the title points the GPU at
//! (`hamlet-d3d12x` `GpuMemory::guest_va`). Such a run must never reach one of these mappings:
//! aliased as title memory, Hamlet's page table would be imported and written by title GPU work
//! (m6 p3c spec §3.5, hypothesis H1 for the `0x3f800000` page faults). Every mapping is
//! registered here by its `VkDeviceMemory` handle while it is mapped, and adoption, aliasing and
//! page-table imports check [`overlap`] first.

use ash::vk;
use ash::vk::Handle;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// One registered mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnRange {
    pub base: u64,
    pub len: u64,
    pub name: &'static str,
    memory: u64,
}

static RANGES: Mutex<Vec<OwnRange>> = Mutex::new(Vec::new());
/// Host ranges refused because they overlap a registered mapping (adoption, aliasing, import).
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn ranges() -> std::sync::MutexGuard<'static, Vec<OwnRange>> {
    RANGES.lock().unwrap_or_else(|p| p.into_inner())
}

/// Page-rounded `[start, end)` of `[base, base + len)` (4 KiB, the OS commit granularity).
fn rounded(base: u64, len: u64) -> (u64, u64) {
    (base & !0xFFF, base.saturating_add(len.max(1)).saturating_add(0xFFF) & !0xFFF)
}

/// Record that `memory` is mapped at `[base, base + len)`.
pub fn register(memory: u64, base: u64, len: u64, name: &'static str) {
    if base == 0 || len == 0 {
        return;
    }
    let mut r = ranges();
    r.retain(|o| o.memory != memory);
    r.push(OwnRange { base, len, name, memory });
}

/// `register` for a raw test range not tied to a device memory (tests, diagnostics).
pub fn register_raw(base: u64, len: u64, name: &'static str) {
    register(base ^ 0x8000_0000_0000_0000, base, len, name);
}

/// Forget the mapping of `memory` (unmapped or freed). Unknown handles are ignored.
pub fn release(memory: u64) {
    ranges().retain(|o| o.memory != memory);
}

/// Forget a range registered with [`register_raw`].
pub fn release_raw(base: u64) {
    release(base ^ 0x8000_0000_0000_0000);
}

/// The first registered mapping that overlaps `[base, base + len)` (4 KiB page granularity).
pub fn overlap(base: u64, len: u64) -> Option<OwnRange> {
    let (s, e) = rounded(base, len);
    ranges().iter().find(|o| {
        let (os, oe) = rounded(o.base, o.len);
        s < oe && os < e
    }).copied()
}

/// [`overlap`], counting a hit in [`refused`].
pub fn refuse(base: u64, len: u64) -> Option<OwnRange> {
    let o = overlap(base, len);
    if o.is_some() {
        REFUSED.fetch_add(1, Ordering::Relaxed);
    }
    o
}

/// Ranges refused so far by [`refuse`].
pub fn refused() -> u64 {
    REFUSED.load(Ordering::Relaxed)
}

/// Every registered mapping (diagnostics).
pub fn snapshot() -> Vec<OwnRange> {
    ranges().clone()
}

/// `vkMapMemory(memory, 0, WHOLE_SIZE)` and register the mapping (`size` = allocation size).
///
/// # Safety
/// As `vkMapMemory`: `memory` must be host-visible, unmapped and owned by `d`.
pub unsafe fn map(d: &ash::Device, memory: vk::DeviceMemory, size: u64, name: &'static str) -> Result<*mut std::ffi::c_void, vk::Result> {
    let p = unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
    register(memory.as_raw(), p as u64, size, name);
    Ok(p)
}

/// Unregister and `vkUnmapMemory` a mapping made with [`map`].
///
/// # Safety
/// As `vkUnmapMemory`.
pub unsafe fn unmap(d: &ash::Device, memory: vk::DeviceMemory) {
    release(memory.as_raw());
    unsafe { d.unmap_memory(memory) };
}

/// Unregister and `vkFreeMemory` (a mapped allocation is unmapped by the free).
///
/// # Safety
/// As `vkFreeMemory`.
pub unsafe fn free(d: &ash::Device, memory: vk::DeviceMemory) {
    if memory != vk::DeviceMemory::null() {
        release(memory.as_raw());
        unsafe { d.free_memory(memory, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_is_page_rounded_and_released() {
        let base = 0x7ff0_1234_0000u64;
        register_raw(base, 0x2_0000, "test.table");
        assert_eq!(overlap(base + 0x1_0000, 8).map(|o| o.name), Some("test.table"));
        // The page just below the mapping and the one right after it do not overlap.
        assert!(overlap(base - 0x1000, 0x1000).is_none());
        assert!(overlap(base + 0x2_0000, 0x1000).is_none());
        // A run starting below that reaches into the mapping does.
        assert!(overlap(base - 0x10_0000, 0x10_0001).is_some());
        let n = refused();
        assert!(refuse(base, 1).is_some());
        assert_eq!(refused(), n + 1);
        release_raw(base);
        assert!(overlap(base, 0x2_0000).is_none());
    }
}
