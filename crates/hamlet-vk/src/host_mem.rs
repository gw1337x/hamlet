//! Host memory -> Vulkan buffer-device-address importer (`VK_EXT_external_memory_host`).
//!
//! The title's memory lives in ordinary host allocations. [`HostMemoryImporter`] imports
//! page-aligned windows of it as `VkDeviceMemory`, binds each to a `VkBuffer` usable as
//! `STORAGE_BUFFER | SHADER_DEVICE_ADDRESS | TRANSFER_SRC | TRANSFER_DST`, and hands back the
//! device address that corresponds to the host pointer, so compiled shaders read and write
//! title memory in place. Pointers that cannot be imported can be copied into a host-visible
//! staging buffer with [`HostMemoryImporter::upload_staging_buffer`] instead.

use crate::VkContext;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn find_memory_type_in(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && props.memory_types[i as usize].property_flags.contains(required)
    })
}

fn import_host_window_raw(
    device: &ash::Device,
    get_props_fp: vk::PFN_vkGetMemoryHostPointerPropertiesEXT,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    max_buffer_size: u64,
    base: u64,
    len: u64,
    skip_importable_check: bool,
) -> Result<Region> {
    if len > max_buffer_size {
        bail!("import_region: {len} bytes exceeds maxBufferSize {max_buffer_size}");
    }
    if let Some(o) = crate::own_ranges::refuse(base, len) {
        bail!(
            "import_region: 0x{base:x}+0x{len:x} overlaps Hamlet mapping {} 0x{:x}+0x{:x}",
            o.name,
            o.base,
            o.len
        );
    }
    if !skip_importable_check && !host_window_importable(base, len) {
        if import_log_enabled() {
            eprintln!(
                "[hamlet-vk] host import 0x{base:x}+0x{len:x} refused: {}",
                describe_host_window(base, len)
            );
        }
        bail!("import_region: 0x{base:x}+0x{len:x} is not all committed read-write memory");
    }
    let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
    let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
    unsafe {
        (get_props_fp)(
            device.handle(),
            handle_type,
            base as *const std::ffi::c_void,
            &mut host_props,
        )
        .result()
    }
    .with_context(|| format!("vkGetMemoryHostPointerPropertiesEXT(0x{base:x}) failed"))?;
    if import_log_enabled() {
        eprintln!(
            "[hamlet-vk] host import 0x{base:x}+0x{len:x}: host pointer memory types 0x{:x}; regions {}",
            host_props.memory_type_bits,
            describe_host_window(base, len)
        );
    }

    let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
    let buf_info = vk::BufferCreateInfo::default()
        .size(len)
        .usage(BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_info);
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.context("vkCreateBuffer (host import)")?;
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let fail = |memory: vk::DeviceMemory, e: anyhow::Error| {
        unsafe {
            device.destroy_buffer(buffer, None);
            if memory != vk::DeviceMemory::null() {
                device.free_memory(memory, None);
            }
        }
        Err(e)
    };
    if reqs.size > len {
        return fail(
            vk::DeviceMemory::null(),
            anyhow::anyhow!("imported buffer needs {} bytes but the host window is {len}", reqs.size),
        );
    }
    let bits = reqs.memory_type_bits & host_props.memory_type_bits;
    let mem_type = match find_memory_type_in(
        mem_props,
        bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .or_else(|| find_memory_type_in(mem_props, bits, vk::MemoryPropertyFlags::empty()))
    {
        Some(t) => t,
        None => return fail(vk::DeviceMemory::null(), anyhow::anyhow!("no compatible memory type for host import (bits={bits:#x})")),
    };
    let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(handle_type)
        .host_pointer(base as *mut std::ffi::c_void);
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(len)
        .memory_type_index(mem_type)
        .push_next(&mut import)
        .push_next(&mut flags);
    let memory = match unsafe { device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            return fail(
                vk::DeviceMemory::null(),
                anyhow::anyhow!("vkAllocateMemory (host import 0x{base:x}+0x{len:x}) failed: {e}"),
            );
        }
    };
    if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        return fail(memory, anyhow::anyhow!("vkBindBufferMemory (host import) failed: {e}"));
    }
    let bda = unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    Ok(Region { base, len, buffer, memory, bda, owned: true })
}

struct Region {
    /// Host address of the first imported byte (aligned down).
    base: u64,
    /// Imported length in bytes (aligned up).
    len: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bda: u64,
    /// `true` for windows owned by `HostMemoryImporter` (`VK_EXT_external_memory_host`);
    /// `false` for borrowed slabs registered from [`RebarSlabPool`].
    owned: bool,
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bda: u64,
    len: u64,
}

/// Metadata of a retired imported host window (`[host_base, host_base + len)` -> `[bda, bda + len)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredWindow {
    pub host_base: u64,
    pub bda: u64,
    pub len: u64,
}

/// Imports host memory windows as BDA-addressable Vulkan buffers. Must be dropped before the
/// [`VkContext`] it was created from; imported windows overlapping unmapped/freed host ranges
/// are removed from lookup immediately via [`Self::retire_overlapping`] and freed once the GPU
/// finishes the in-flight submission epoch.
pub struct HostMemoryImporter {
    device: ash::Device,
    regions: Vec<Option<Region>>,
    free_slots: Vec<usize>,
    live_regions: usize,
    live_bytes: u64,
    total_imports: u64,
    /// `(base, index_in_regions)` sorted by `base` for O(log N) address lookup.
    sorted_by_base: Vec<(u64, usize)>,
    /// Indices in `self.regions` of borrowed native [`RebarSlabPool`] slabs (`!r.owned`,
    /// append-only for the lifetime of the importer) for fast BDA lookup without scanning
    /// every `VK_EXT_external_memory_host` window.
    rebar_slab_indices: Vec<usize>,
    max_region_len: u64,
    by_range: HashMap<(u64, u64), usize>,
    staging: Vec<Staging>,
    submit_epoch: u64,
    completed_epoch: u64,
    slot_epoch: [u64; crate::swapchain::FRAMES_IN_FLIGHT],
    retired: VecDeque<(u64, Region)>,
    pub retired_regions: u64,
    pub retired_bytes: u64,
    /// Per-caller import telemetry: `caller -> (import_count, imported_bytes)`.
    caller_stats: HashMap<&'static str, (u64, u64)>,
}

unsafe impl Send for HostMemoryImporter {}

/// `INDEX_BUFFER`: `DrawIndexedInstanced` binds the title's index buffer in place.
/// `INDIRECT_BUFFER`: `ExecuteIndirect` reads its argument buffer in place.
const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
);

/// `HAMLET_IMPORT_LOG=1`: log every host import with the OS regions it covers (diagnosis).
fn import_log_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_IMPORT_LOG").is_ok_and(|v| v == "1"))
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct Mbi {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualQuery(addr: *const std::ffi::c_void, info: *mut Mbi, len: usize) -> usize;
}

/// The OS regions covering `[base, base + len)` (at most `max` of them).
#[cfg(windows)]
fn host_regions(base: u64, len: u64, max: usize) -> Vec<Mbi> {
    let mut out = Vec::new();
    let mut a = base as usize;
    while a < (base + len) as usize && out.len() < max {
        let mut m = Mbi::default();
        if unsafe { VirtualQuery(a as *const std::ffi::c_void, &mut m, size_of::<Mbi>()) } == 0 || m.region_size == 0 {
            break;
        }
        a = m.base_address + m.region_size;
        out.push(m);
    }
    out
}

/// `true` when every byte of `[base, base + len)` is committed, read-write, non-guard,
/// non-image memory: the only memory a host-pointer import accepts. A window over an unmapped
/// placeholder slot of an `xmem` reservation (no access, as an unmapped console page) is
/// refused here instead of by `vkAllocateMemory`.
pub fn host_window_importable(base: u64, len: u64) -> bool {
    #[cfg(windows)]
    {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_IMAGE: u32 = 0x0100_0000;
        const PAGE_GUARD: u32 = 0x100;
        let mut covered = base as usize;
        let end = (base + len) as usize;
        for m in host_regions(base, len, usize::MAX) {
            let p = m.protect & 0xFF;
            if m.state != MEM_COMMIT || m.kind == MEM_IMAGE || m.protect & PAGE_GUARD != 0 || !matches!(p, 0x04 | 0x40) {
                return false;
            }
            covered = m.base_address + m.region_size;
        }
        covered >= end
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
        true
    }
}

/// Import granularity of page-pool memory ([`HostMemoryImporter::import_pool_window`]).
/// 128 MiB balances WDDM GART residency & per-chunk import stalls against VkDeviceMemory count.
pub const POOL_IMPORT_CHUNK: u64 = 128 << 20;
/// Import granularity for general `AliasRegion` / `HostAlloc` slab syncing (`64 MiB`):
/// matches `HostAlloc` 64 MiB slabs while pinning less unused tail memory than 128 MiB tiles.
pub const SYNC_IMPORT_CHUNK: u64 = 64 << 20;

/// The window to import for `[host, host + len)`: the chunk-aligned window around it, clipped
/// to the run of importable (committed read-write) OS regions that holds the range. Returns
/// `(host, host + len)` itself when the range is not importable or spans chunks.
pub fn pool_window(host: u64, len: u64, chunk: u64) -> (u64, u64) {
    let exact = (host, host + len);
    let lo = host / chunk * chunk;
    let hi = lo + chunk;
    if host + len > hi {
        return exact;
    }
    #[cfg(windows)]
    {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_MAPPED: u32 = 0x40000;
        const MEM_IMAGE: u32 = 0x0100_0000;
        const PAGE_GUARD: u32 = 0x100;
        let mut target_mbi = Mbi::default();
        if unsafe { VirtualQuery(host as *const std::ffi::c_void, &mut target_mbi, size_of::<Mbi>()) } == 0 {
            return exact;
        }
        let target_alloc = target_mbi.allocation_base;
        let target_kind = target_mbi.kind;
        let (mut start, mut end) = (None::<u64>, lo);
        for m in host_regions(lo, chunk, usize::MAX) {
            let (rb, re) = ((m.base_address as u64).max(lo), ((m.base_address + m.region_size) as u64).min(hi));
            let p = m.protect & 0xFF;
            let same_owner = m.kind == target_kind && (m.kind == MEM_MAPPED || m.allocation_base == target_alloc);
            let ok = same_owner && m.state == MEM_COMMIT && m.kind != MEM_IMAGE && m.protect & PAGE_GUARD == 0 && matches!(p, 0x04 | 0x40);
            if ok && rb == end && start.is_some() {
                end = re;
            } else if ok {
                if end >= host + len && start.is_some_and(|s| s <= host) {
                    break;
                }
                start = Some(rb);
                end = re;
            } else {
                if start.is_some_and(|s| s <= host) && end >= host + len {
                    break;
                }
                start = None;
                end = re;
            }
        }
        match start {
            Some(s) if s <= host && end >= host + len && crate::own_ranges::refuse(s, end - s).is_none() => (s, end),
            _ => exact,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hi;
        exact
    }
}

/// The OS regions of `[base, base + len)` as `base:size:state:protect:type:allocation_base`
/// (at most 8 listed).
fn describe_host_window(base: u64, len: u64) -> String {
    #[cfg(windows)]
    {
        host_regions(base, len, 8)
            .iter()
            .map(|m| format!("{:#x}:{:#x}:{:#x}:{:#x}:{:#x}:{:#x}", m.base_address, m.region_size, m.state, m.protect, m.kind, m.allocation_base))
            .collect::<Vec<_>>()
            .join(" ")
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
        String::new()
    }
}

/// Import granularity: the device's `minImportedHostPointerAlignment`, at least one page.
pub fn import_alignment(vk: &VkContext) -> u64 {
    vk.caps.min_imported_host_pointer_alignment.max(4096)
}

/// `(aligned_base, aligned_len)` covering `[ptr, ptr + len)` at `align` granularity.
pub fn aligned_window(ptr: u64, len: u64, align: u64) -> (u64, u64) {
    let base = ptr & !(align - 1);
    let end = (ptr + len.max(1)).div_ceil(align) * align;
    (base, end - base)
}

impl HostMemoryImporter {
    pub fn new(vk: &VkContext) -> Self {
        Self {
            device: vk.device.clone(),
            regions: Vec::new(),
            free_slots: Vec::new(),
            live_regions: 0,
            live_bytes: 0,
            total_imports: 0,
            sorted_by_base: Vec::new(),
            rebar_slab_indices: Vec::new(),
            max_region_len: 0,
            by_range: HashMap::new(),
            staging: Vec::new(),
            submit_epoch: 0,
            completed_epoch: 0,
            slot_epoch: [0; crate::swapchain::FRAMES_IN_FLIGHT],
            retired: VecDeque::new(),
            retired_regions: 0,
            retired_bytes: 0,
            caller_stats: HashMap::new(),
        }
    }

    #[inline]
    fn find_region_with_idx(&self, ptr: u64, len: u64) -> Option<(usize, &Region)> {
        let pos = self.sorted_by_base.partition_point(|&(b, _)| b <= ptr);
        // Regions may occasionally overlap (e.g. exact-range fallback + wider chunk), so walk
        // backward over any entries whose base could still cover `ptr` (in practice 1-2 steps).
        for &(base, idx) in self.sorted_by_base[..pos].iter().rev() {
            let Some(r) = self.regions[idx].as_ref() else { continue };
            let off = ptr - base;
            if off < r.len && len <= r.len - off {
                return Some((idx, r));
            }
            if ptr.saturating_sub(base) >= self.max_region_len {
                break;
            }
        }
        None
    }

    #[inline]
    fn find_region_covering(&self, ptr: u64, len: u64) -> Option<&Region> {
        self.find_region_with_idx(ptr, len).map(|(_, r)| r)
    }

    /// Register a borrowed `DEVICE_LOCAL` ReBAR slab owned by [`RebarSlabPool`] so address
    /// lookups and page-table sync resolve directly to the slab's `VkBuffer` + BDA without
    /// calling `VK_EXT_external_memory_host`. Idempotent by `slab.host_base`; returns `true`
    /// when newly inserted.
    ///
    /// **Slab lifetime invariant:** [`RebarSlabPool`] slabs are append-only and never destroyed
    /// until `RebarSlabInner::drop` (which calls `vkDeviceWaitIdle`), and `D3D12XRuntime::drop`
    /// destroys `VkPresenter` (including `VkPageTable` sparse chunk bindings and
    /// `HostMemoryImporter`) before dropping `RebarSlabPool`. Borrowed slabs are never retired by
    /// [`Self::retire_overlapping`].
    pub fn register_rebar_slab(&mut self, slab: &RebarSlabDescriptor) -> bool {
        if slab.host_base == 0 || slab.size == 0 || slab.buffer == vk::Buffer::null() {
            return false;
        }
        let pos = self.sorted_by_base.partition_point(|&(b, _)| b < slab.host_base);
        for &(b, idx) in &self.sorted_by_base[pos..] {
            if b != slab.host_base {
                break;
            }
            if self.regions[idx].is_some() {
                return false;
            }
        }
        let region = Region {
            base: slab.host_base,
            len: slab.size,
            buffer: slab.buffer,
            memory: slab.memory,
            bda: slab.bda,
            owned: false,
        };
        let idx = if let Some(slot) = self.free_slots.pop() {
            self.regions[slot] = Some(region);
            slot
        } else {
            let slot = self.regions.len();
            self.regions.push(Some(region));
            slot
        };
        self.by_range.insert((slab.host_base, slab.size), idx);
        let ins = self.sorted_by_base.partition_point(|&(b, _)| b <= slab.host_base);
        self.sorted_by_base.insert(ins, (slab.host_base, idx));
        self.rebar_slab_indices.push(idx);
        self.max_region_len = self.max_region_len.max(slab.size);
        self.live_regions += 1;
        self.live_bytes += slab.size;
        self.total_imports += 1;
        let entry = self.caller_stats.entry("rebar_default").or_insert((0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(slab.size);
        true
    }

    /// Number of live imported host regions.
    pub fn region_count(&self) -> usize {
        self.live_regions
    }

    /// Monotonic count of host imports performed since creation (does not decrease on retire).
    pub fn total_imports(&self) -> u64 {
        self.total_imports
    }

    /// Total bytes across all live imported host regions (counts overlapping imports multiple times).
    pub fn imported_bytes(&self) -> u64 {
        self.live_bytes
    }

    /// Unique host bytes covered by the union of all live imported regions (merges overlaps).
    pub fn unique_covered_bytes(&self) -> u64 {
        let mut total = 0u64;
        let mut cur_lo = 0u64;
        let mut cur_hi = 0u64;
        for &(base, idx) in &self.sorted_by_base {
            let Some(r) = self.regions[idx].as_ref() else { continue };
            let end = base.saturating_add(r.len);
            if cur_hi == 0 {
                cur_lo = base;
                cur_hi = end;
            } else if base <= cur_hi {
                cur_hi = cur_hi.max(end);
            } else {
                total = total.saturating_add(cur_hi - cur_lo);
                cur_lo = base;
                cur_hi = end;
            }
        }
        total.saturating_add(cur_hi.saturating_sub(cur_lo))
    }

    /// Single-line telemetry summary shared across `mem-stats`, OOM logs, and `Drop`.
    pub fn summary_line(&self) -> String {
        format!(
            "regions={} live={}MiB unique={}MiB ret={}/{}MiB [{}]",
            self.live_regions,
            self.live_bytes >> 20,
            self.unique_covered_bytes() >> 20,
            self.retired_regions,
            self.retired_bytes >> 20,
            self.caller_summary()
        )
    }

    /// Per-caller histogram formatted as `caller:count/MiB` (sorted descending by count).
    pub fn caller_summary(&self) -> String {
        let mut items: Vec<(&'static str, u64, u64)> =
            self.caller_stats.iter().map(|(&k, &(n, b))| (k, n, b)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
        items
            .into_iter()
            .map(|(k, n, b)| format!("{k}:{n}/{}MiB", b >> 20))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Remove all live imported host windows overlapping `[base, base + len)` from lookup
    /// immediately and defer destroying their Vulkan handles until the GPU finishes the
    /// upcoming submission epoch. Returns the `(host_base, bda, len)` metadata of every retired
    /// window so the caller can null freed sub-ranges and re-import surviving live neighbors.
    pub fn retire_overlapping(&mut self, base: u64, len: u64) -> Vec<RetiredWindow> {
        if len == 0 || self.live_regions == 0 {
            return Vec::new();
        }
        let end = base.saturating_add(len);
        let limit = self.sorted_by_base.partition_point(|&(b, _)| b < end);
        let mut hit_indices = Vec::new();
        for &(rb, idx) in &self.sorted_by_base[..limit] {
            if let Some(r) = self.regions[idx].as_ref()
                && r.owned
                && rb < end
                && rb.saturating_add(r.len) > base
            {
                hit_indices.push(idx);
            }
        }
        if hit_indices.is_empty() {
            return Vec::new();
        }
        let retire_after = self.submit_epoch + 1;
        let mut windows = Vec::with_capacity(hit_indices.len());
        let mut recompute_max = false;
        let mut removed_set = std::collections::HashSet::with_capacity(hit_indices.len());
        for idx in hit_indices {
            if let Some(r) = self.regions[idx].take() {
                removed_set.insert(idx);
                self.free_slots.push(idx);
                self.by_range.remove(&(r.base, r.len));
                self.live_regions = self.live_regions.saturating_sub(1);
                self.live_bytes = self.live_bytes.saturating_sub(r.len);
                if r.len >= self.max_region_len {
                    recompute_max = true;
                }
                windows.push(RetiredWindow { host_base: r.base, bda: r.bda, len: r.len });
                self.retired.push_back((retire_after, r));
            }
        }
        self.sorted_by_base.retain(|&(_, idx)| !removed_set.contains(&idx));
        if recompute_max {
            self.max_region_len = self.regions.iter().flatten().map(|r| r.len).max().unwrap_or(0);
        }
        windows
    }

    /// Record that frame slot `slot` has just been submitted to the GPU queue.
    pub fn note_submitted(&mut self, slot: usize) {
        self.submit_epoch += 1;
        if let Some(se) = self.slot_epoch.get_mut(slot) {
            *se = self.submit_epoch;
        }
    }

    /// Frame slot `slot` finished on the GPU (its fence was waited): destroy any retired
    /// imported host windows whose unmap submission epoch has completed.
    pub fn retire_slot(&mut self, slot: usize) {
        if let Some(&ep) = self.slot_epoch.get(slot) {
            self.completed_epoch = self.completed_epoch.max(ep);
        }
        let done = self.completed_epoch;
        while self.retired.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, r)) = self.retired.pop_front() {
                self.retired_regions += 1;
                self.retired_bytes += r.len;
                if r.owned {
                    unsafe {
                        if r.buffer != vk::Buffer::null() {
                            self.device.destroy_buffer(r.buffer, None);
                        }
                        if r.memory != vk::DeviceMemory::null() {
                            self.device.free_memory(r.memory, None);
                        }
                    }
                }
            }
        }
    }

    /// Whether any retired imported host windows are awaiting GPU completion before `vkFreeMemory`.
    pub fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Import `[host_ptr, host_ptr + byte_len)` and return the device address of `host_ptr`.
    ///
    /// The window is widened to the import alignment on both ends; every byte of the widened
    /// window must be committed, readable+writable host memory owned by this process. Repeated
    /// calls for the same window, or for any range already inside an imported window, return
    /// the cached address without touching Vulkan.
    pub fn import_region(&mut self, vk: &VkContext, host_ptr: *const u8, byte_len: usize) -> Result<u64> {
        self.import_region_tagged(vk, host_ptr, byte_len, "direct")
    }

    /// Like [`Self::import_region`], attributing any newly created `VkDeviceMemory` import to `caller`.
    pub fn import_region_tagged(
        &mut self,
        vk: &VkContext,
        host_ptr: *const u8,
        byte_len: usize,
        caller: &'static str,
    ) -> Result<u64> {
        self.import_region_inner(vk, host_ptr, byte_len, caller, false)
    }

    fn import_region_inner(
        &mut self,
        vk: &VkContext,
        host_ptr: *const u8,
        byte_len: usize,
        caller: &'static str,
        skip_importable_check: bool,
    ) -> Result<u64> {
        if host_ptr.is_null() || byte_len == 0 {
            bail!("import_region: null pointer or empty range");
        }
        let ptr = host_ptr as u64;
        let align = import_alignment(vk);
        let (base, len) = aligned_window(ptr, byte_len as u64, align);
        if let Some(&i) = self.by_range.get(&(base, len))
            && let Some(r) = self.regions[i].as_ref()
        {
            return Ok(r.bda + (ptr - r.base));
        }
        if let Some(r) = self.find_region_covering(ptr, byte_len as u64) {
            return Ok(r.bda + (ptr - r.base));
        }
        let region = import_host_window_raw(
            &self.device,
            vk.ext_external_memory_host.fp().get_memory_host_pointer_properties_ext,
            &vk.memory_properties,
            vk.caps.max_buffer_size,
            base,
            len,
            skip_importable_check,
        )?;
        let bda = region.bda;
        vk.set_object_name(region.buffer, &format!("hamlet.host_import[0x{base:x}+0x{len:x}]"));
        let idx = if let Some(slot) = self.free_slots.pop() {
            self.regions[slot] = Some(region);
            slot
        } else {
            let slot = self.regions.len();
            self.regions.push(Some(region));
            slot
        };
        self.by_range.insert((base, len), idx);
        let ins = self.sorted_by_base.partition_point(|&(b, _)| b <= base);
        self.sorted_by_base.insert(ins, (base, idx));
        self.max_region_len = self.max_region_len.max(len);
        self.live_regions += 1;
        self.live_bytes += len;
        self.total_imports += 1;
        let entry = self.caller_stats.entry(caller).or_insert((0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(len);
        Ok(bda + (ptr - base))
    }

    /// Clip candidate `[lo, hi)` around `[host, host + len)` so it never overlaps any
    /// already-imported host region (preventing O(N^2) duplicate overlapping `VkDeviceMemory`
    /// handles when pools commit pages incrementally). Returns `None` if an existing region
    /// partially overlaps `[host, host + len)` itself (caller falls back to exact range).
    pub(crate) fn clip_non_overlapping_window(
        &self,
        host: u64,
        len: u64,
        mut lo: u64,
        mut hi: u64,
    ) -> Option<(u64, u64)> {
        let req_end = host.checked_add(len)?;
        if lo > host || hi < req_end {
            return None;
        }
        let min_base = lo.saturating_sub(self.max_region_len);
        let start_idx = self.sorted_by_base.partition_point(|&(b, _)| b < min_base);
        for &(b, idx) in &self.sorted_by_base[start_idx..] {
            if b >= hi {
                break;
            }
            let Some(r) = self.regions[idx].as_ref() else {
                continue;
            };
            let r_end = r.base.saturating_add(r.len);
            if r_end <= lo {
                continue;
            }
            if r_end <= host {
                lo = lo.max(r_end);
            } else if r.base >= req_end {
                hi = hi.min(r.base);
            } else {
                return None;
            }
        }
        (lo <= host && hi >= req_end).then_some((lo, hi))
    }

    /// Return the sorted, disjoint sub-intervals of `[lo, hi)` not yet covered by any live
    /// imported host region.
    pub(crate) fn uncovered_gaps(&self, lo: u64, hi: u64) -> Vec<(u64, u64)> {
        if lo >= hi {
            return Vec::new();
        }
        let min_base = lo.saturating_sub(self.max_region_len);
        let start_idx = self.sorted_by_base.partition_point(|&(b, _)| b < min_base);
        let mut gaps = Vec::new();
        let mut cur = lo;
        for &(b, idx) in &self.sorted_by_base[start_idx..] {
            if b >= hi || cur >= hi {
                break;
            }
            let Some(r) = self.regions[idx].as_ref() else { continue };
            let r_end = r.base.saturating_add(r.len);
            if r_end <= cur {
                continue;
            }
            if b > cur {
                gaps.push((cur, b.min(hi)));
            }
            cur = cur.max(r_end);
        }
        if cur < hi {
            gaps.push((cur, hi));
        }
        gaps
    }

    /// Ensure `[host, host + len)` is covered by strictly non-overlapping imported host windows
    /// aligned to [`POOL_IMPORT_CHUNK`] (`128 MiB`) tiles. Existing imports are reused without
    /// overlap; only uncovered gaps are expanded within their tile and clipped against neighbors.
    /// Returns `true` when every byte of `[host, host + len)` is covered after the call.
    pub fn import_range_tiled(&mut self, vk: &VkContext, host: u64, len: u64, caller: &'static str) -> bool {
        self.import_range_tiled_chunk(vk, host, len, POOL_IMPORT_CHUNK, caller)
    }

    /// Like [`Self::import_range_tiled`] with an explicit tile alignment (`chunk`, power of two).
    pub fn import_range_tiled_chunk(
        &mut self,
        vk: &VkContext,
        host: u64,
        len: u64,
        chunk: u64,
        caller: &'static str,
    ) -> bool {
        if host == 0 || len == 0 || chunk == 0 {
            return false;
        }
        if self.find_region_covering(host, len).is_some() {
            return true;
        }
        let Some(end) = host.checked_add(len) else {
            return false;
        };
        let align = import_alignment(vk);
        let mut all_ok = true;
        let mut at = host;
        while at < end {
            let tile_lo = at / chunk * chunk;
            let tile_hi = tile_lo.saturating_add(chunk);
            let slice_end = end.min(tile_hi);
            let gaps = self.uncovered_gaps(at, slice_end);
            for (gap_lo, gap_hi) in gaps {
                let (req_lo, req_len) = aligned_window(gap_lo, gap_hi - gap_lo, align);
                let (wlo, whi) = pool_window(req_lo, req_len, chunk);
                let verified_by_pool_window = wlo < req_lo || whi > req_lo.saturating_add(req_len);
                let imported = if let Some((lo, hi)) = self.clip_non_overlapping_window(req_lo, req_len, wlo, whi) {
                    self.import_region_inner(vk, lo as *const u8, (hi - lo) as usize, caller, verified_by_pool_window)
                        .is_ok()
                } else {
                    false
                };
                if !imported {
                    // Fallback: import committed 4 MiB sub-runs of the gap without overlapping.
                    const FALLBACK_CHUNK: u64 = 4 << 20;
                    let mut sub = gap_lo;
                    let mut sub_all_ok = true;
                    while sub < gap_hi {
                        let sub_end = (sub + FALLBACK_CHUNK).min(gap_hi);
                        let (s_lo, s_len) = aligned_window(sub, sub_end - sub, align);
                        let ok = self
                            .clip_non_overlapping_window(s_lo, s_len, s_lo, s_lo + s_len)
                            .is_some_and(|(lo, hi)| {
                                self.import_region_tagged(vk, lo as *const u8, (hi - lo) as usize, caller).is_ok()
                            });
                        if !ok {
                            sub_all_ok = false;
                        }
                        sub = sub_end;
                    }
                    if !sub_all_ok {
                        all_ok = false;
                    }
                }
            }
            at = slice_end;
        }
        all_ok
    }

    /// Largest imported prefix of `[guest_ptr, guest_ptr + max_len)` inside one imported window,
    /// returning `(bda, avail_len)`.
    pub fn resolve_bda_prefix(&self, guest_ptr: u64, max_len: u64) -> Option<(u64, u64)> {
        if max_len == 0 {
            return None;
        }
        let r = self.find_region_covering(guest_ptr, 1)?;
        let off = guest_ptr - r.base;
        let avail = (r.len - off).min(max_len);
        (avail > 0).then_some((r.bda + off, avail))
    }

    /// Make `[host, host + len)` importable-by-lookup for page remaps (m6 p3f): if it is not
    /// inside an import yet, import the largest non-overlapping all-committed window around it
    /// inside its [`POOL_IMPORT_CHUNK`]-aligned chunk, so a page pool of several GiB takes a few
    /// dozen imports instead of one per mapped run or O(N^2) overlapping duplicates. Falls back to
    /// the exact range. `false` when the range cannot be imported at all.
    pub fn import_pool_window(&mut self, vk: &VkContext, host: u64, len: u64) -> bool {
        self.import_pool_window_chunk_tagged(vk, host, len, POOL_IMPORT_CHUNK, "pool_window")
    }

    /// Like [`Self::import_pool_window`] with an explicit tile `chunk` size and caller tag.
    pub fn import_pool_window_chunk_tagged(
        &mut self,
        vk: &VkContext,
        host: u64,
        len: u64,
        chunk: u64,
        caller: &'static str,
    ) -> bool {
        if host == 0 || len == 0 {
            return false;
        }
        if self.resolve_bda_range(host, len).is_some() {
            return true;
        }
        let (wlo, whi) = pool_window(host, len, chunk);
        if let Some((lo, hi)) = self.clip_non_overlapping_window(host, len, wlo, whi)
            && (lo, hi - lo) != (host, len)
            && self.import_region_tagged(vk, lo as *const u8, (hi - lo) as usize, caller).is_ok()
        {
            return true;
        }
        self.import_region_tagged(vk, host as *const u8, len as usize, caller).is_ok()
    }

    /// Device address of `guest_ptr` if it lies inside an imported region.
    pub fn resolve_bda(&self, guest_ptr: u64) -> Option<u64> {
        self.find_region_covering(guest_ptr, 1).map(|r| r.bda + (guest_ptr - r.base))
    }

    /// Device address and region index of `host_va` if it lies inside an imported or registered region.
    pub fn resolve_bda_with_region(&self, host_va: u64) -> Option<(u64, u32)> {
        self.find_region_with_idx(host_va, 1)
            .map(|(idx, r)| (r.bda + (host_va - r.base), idx as u32))
    }

    /// Like [`Self::resolve_buffer_with_region`], also returning `already_vram = !r.owned`
    /// (`true` for borrowed `DEVICE_LOCAL` ReBAR slabs so [`crate::vram_mirror::VramMirrorPool`]
    /// never duplicates them).
    pub fn resolve_buffer_for_remap(&self, host_va: u64, len: u64) -> Option<(vk::Buffer, u64, u64, u32, bool)> {
        self.find_region_with_idx(host_va, len).map(|(idx, r)| {
            let off = host_va - r.base;
            (r.buffer, off, r.bda + off, idx as u32, !r.owned)
        })
    }

    /// `(buffer, offset_in_buffer, bda, region_idx)` when `[host_va, host_va + len)` lies inside
    /// a single imported or registered region.
    pub fn resolve_buffer_with_region(&self, host_va: u64, len: u64) -> Option<(vk::Buffer, u64, u64, u32)> {
        self.find_region_with_idx(host_va, len).map(|(idx, r)| {
            let off = host_va - r.base;
            (r.buffer, off, r.bda + off, idx as u32)
        })
    }

    /// `VkBuffer` backing the imported region containing `guest_ptr`, with the byte offset.
    pub fn resolve_buffer(&self, guest_ptr: u64) -> Option<(vk::Buffer, u64)> {
        self.find_region_covering(guest_ptr, 1).map(|r| (r.buffer, guest_ptr - r.base))
    }

    /// `VkBuffer` + offset of `[guest_ptr, guest_ptr + len)` when the whole range lies in one
    /// imported region (a binding may not run past its buffer).
    /// [`Self::resolve_buffer_range`] plus the device address of `guest_ptr`.
    pub fn resolve_bda_range(&self, guest_ptr: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        self.find_region_covering(guest_ptr, len)
            .map(|r| (r.buffer, guest_ptr - r.base, r.bda + (guest_ptr - r.base)))
    }

    pub fn resolve_buffer_range(&self, guest_ptr: u64, len: u64) -> Option<(vk::Buffer, u64)> {
        self.find_region_covering(guest_ptr, len).map(|r| (r.buffer, guest_ptr - r.base))
    }

    #[inline]
    fn native_rebar_page_offset(addr: u64, base: u64, len: u64) -> Option<u64> {
        const PAGE: u64 = crate::page_table::GUEST_PAGE_SIZE;
        let off = addr.checked_sub(base)?;
        ((off & (PAGE - 1)) == 0 && off.saturating_add(PAGE) <= len).then_some(off)
    }

    /// Resolve a 64 KiB-aligned host address inside a borrowed native [`RebarSlabPool`] slab
    /// (`!r.owned`, native `VkDeviceMemory` — never `VK_EXT_external_memory_host`) to
    /// `(vk::DeviceMemory, memory_offset)` for zero-copy hardware **Sparse VA Chunk** binding.
    ///
    /// Safe to bind into sparse chunks because [`RebarSlabPool`] slabs are append-only until
    /// `RebarSlabInner::drop` (which runs after `VkPresenter`/`VkPageTable` drop).
    pub fn lookup_native_rebar_page(&self, host_addr: u64) -> Option<(vk::DeviceMemory, u64)> {
        const PAGE: u64 = crate::page_table::GUEST_PAGE_SIZE;
        let r = self.find_region_covering(host_addr, PAGE)?;
        if r.owned || r.memory == vk::DeviceMemory::null() {
            return None;
        }
        Self::native_rebar_page_offset(host_addr, r.base, r.len).map(|off| (r.memory, off))
    }

    /// Resolve a 64 KiB-aligned GPU BDA inside a borrowed native [`RebarSlabPool`] slab
    /// (`!r.owned`) to `(vk::DeviceMemory, memory_offset)`.
    pub fn lookup_native_rebar_by_bda(&self, bda: u64) -> Option<(vk::DeviceMemory, u64)> {
        let addr = bda & crate::page_table::ENTRY_ADDR_MASK;
        if addr == 0 {
            return None;
        }
        for &idx in &self.rebar_slab_indices {
            let Some(r) = self.regions.get(idx).and_then(|o| o.as_ref()) else {
                continue;
            };
            if r.owned || r.memory == vk::DeviceMemory::null() {
                continue;
            }
            if let Some(off) = Self::native_rebar_page_offset(addr, r.bda, r.len) {
                return Some((r.memory, off));
            }
        }
        None
    }

    /// Largest imported prefix of `[guest_ptr, guest_ptr + max_len)` inside one imported window:
    /// `(buffer, offset, avail_len)`. Lets `record_copy_buffer` split copies spanning adjacent
    /// imported tiles into multiple `vkCmdCopyBuffer` commands instead of CPU `memcpy`.
    pub fn resolve_buffer_prefix(&self, guest_ptr: u64, max_len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if max_len == 0 {
            return None;
        }
        let r = self.find_region_covering(guest_ptr, 1)?;
        let off = guest_ptr - r.base;
        let avail = (r.len - off).min(max_len);
        (avail > 0).then_some((r.buffer, off, avail))
    }

    /// Copy `bytes` into a new host-visible BDA buffer and return its device address
    /// (fallback for pointers that cannot be imported directly).
    pub fn upload_staging_buffer(&mut self, vk: &VkContext, bytes: &[u8]) -> Result<u64> {
        let size = (bytes.len() as u64).max(16).next_multiple_of(16);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }.context("vkCreateBuffer (staging)")?;
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory = match host_visible_alloc(vk, &self.device, reqs, true) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // From here on Drop releases the pair.
        self.staging.push(Staging { buffer, memory, bda: 0, len: size });
        unsafe {
            self.device.bind_buffer_memory(buffer, memory, 0).context("vkBindBufferMemory (staging)")?;
            let p = crate::own_ranges::map(&self.device, memory, reqs.size, "staging")?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            crate::own_ranges::unmap(&self.device, memory);
        }
        vk.set_object_name(buffer, "hamlet.host_staging");
        let bda = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if let Some(st) = self.staging.last_mut() {
            st.bda = bda;
        }
        Ok(bda)
    }

    /// `true` when `addr` lies inside an imported host window's device range.
    pub fn bda_in_import(&self, addr: u64) -> bool {
        self.regions.iter().flatten().any(|r| addr >= r.bda && addr - r.bda < r.len)
    }

    /// Imported host windows that overlap one of Hamlet's own mappings
    /// ([`crate::own_ranges`]), as text (device-loss diagnosis).
    pub fn imports_overlapping_own(&self) -> Vec<String> {
        self.regions
            .iter()
            .flatten()
            .filter_map(|r| crate::own_ranges::overlap(r.base, r.len).map(|o| format!("import host 0x{:x}+0x{:x} (bda 0x{:x}) overlaps {} 0x{:x}+0x{:x}", r.base, r.len, r.bda, o.name, o.base, o.len)))
            .collect()
    }

    /// What owns device address `addr` (after a GPU page fault): the imported host window
    /// that contains it, with that window's current OS state, or the staging buffer; else the
    /// nearest imported windows below and above it.
    pub fn describe_device_address(&self, addr: u64) -> String {
        if let Some(r) = self.regions.iter().flatten().find(|r| addr >= r.bda && addr < r.bda + r.len) {
            let host = r.base + (addr - r.bda);
            return format!(
                "imported host window 0x{:x}+0x{:x} (bda 0x{:x}), host 0x{host:x} now [{}]",
                r.base,
                r.len,
                r.bda,
                describe_host_window(host & !0xFFF, 0x1000)
            );
        }
        if let Some(st) = self.staging.iter().find(|st| addr >= st.bda && addr < st.bda + st.len) {
            return format!("staging buffer bda 0x{:x}+0x{:x}", st.bda, st.len);
        }
        let below = self.regions.iter().flatten().filter(|r| r.bda <= addr).max_by_key(|r| r.bda);
        let above = self.regions.iter().flatten().filter(|r| r.bda > addr).min_by_key(|r| r.bda);
        let f = |r: Option<&Region>| r.map(|r| format!("bda 0x{:x}+0x{:x} (host 0x{:x})", r.bda, r.len, r.base)).unwrap_or_else(|| "-".into());
        format!("no imported window or staging buffer ({} imports); nearest below {}, above {}", self.live_regions, f(below), f(above))
    }
}

/// Allocate host-visible, host-coherent memory for `reqs` (optionally BDA-capable).
pub(crate) fn host_visible_alloc(
    vk: &VkContext,
    device: &ash::Device,
    reqs: vk::MemoryRequirements,
    device_address: bool,
) -> Result<vk::DeviceMemory> {
    let mem_type = vk.find_memory_type(
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mem_type);
    if device_address {
        alloc = alloc.push_next(&mut flags);
    }
    unsafe { device.allocate_memory(&alloc, None) }.context("vkAllocateMemory (host visible)")
}

/// Allocate from a large (`>= 1 GiB`) `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` ReBAR VRAM
/// heap when present (so hot GPU-read buffers like the page table sit in GDDR6/Infinity Cache
/// instead of crossing PCIe), falling back to host-visible system RAM. Returns `(memory, is_rebar)`.
pub(crate) fn rebar_or_host_alloc(
    vk: &VkContext,
    device: &ash::Device,
    reqs: vk::MemoryRequirements,
    device_address: bool,
) -> Result<(vk::DeviceMemory, bool)> {
    const MIN_REBAR_HEAP_BYTES: u64 = 1 << 30;
    let allow_rebar = !std::env::var("HAMLET_REBAR_PAGETABLE").is_ok_and(|v| v == "0");
    if allow_rebar {
        let props = &vk.memory_properties;
        let need = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        for i in 0..props.memory_type_count as usize {
            let mt = props.memory_types[i];
            if (reqs.memory_type_bits & (1u32 << i)) != 0
                && mt.property_flags.contains(need)
                && props.memory_heaps[mt.heap_index as usize].size >= MIN_REBAR_HEAP_BYTES
            {
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(i as u32);
                if device_address {
                    alloc = alloc.push_next(&mut flags);
                }
                if let Ok(mem) = unsafe { device.allocate_memory(&alloc, None) } {
                    return Ok((mem, true));
                }
            }
        }
    }
    Ok((host_visible_alloc(vk, device, reqs, device_address)?, false))
}

/// Returns `true` when `VK_EXT_memory_budget` reports any `DEVICE_LOCAL` heap at or above
/// `pct_limit` percent of its WDDM budget.
pub(crate) fn device_local_over_budget(vk: &VkContext, pct_limit: u128) -> bool {
    if !vk.caps.has_memory_budget {
        return false;
    }
    vk.query_memory_budget().into_iter().any(|(usage, budget, flags)| {
        flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            && budget > 0
            && (usage as u128).saturating_mul(100) >= (budget as u128).saturating_mul(pct_limit)
    })
}

/// Size of each `DEVICE_LOCAL` ReBAR slab allocated by [`RebarSlabPool`] (`64 MiB`).
pub const REBAR_SLAB_BYTES: u64 = 64 << 20;
const DEFAULT_REBAR_DEFAULT_MIB: u64 = 2560; // 40 x 64 MiB
const REBAR_BUDGET_PCT_LIMIT: u128 = 82;
const MIN_REBAR_HEAP_BYTES: u64 = 1 << 30;

/// Metadata of one `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` ReBAR slab owned by
/// [`RebarSlabPool`] and registered as a borrowed region in [`HostMemoryImporter`].
#[derive(Clone, Copy, Debug)]
pub struct RebarSlabDescriptor {
    pub host_base: u64,
    pub size: u64,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bda: u64,
}

const REBAR_QUARANTINE_EPOCHS: u64 = 8;

struct RebarSlabFreeState {
    cursor: u64,
    free_list: Vec<(u64, u64)>,
    /// Quarantined freed intervals `(ready_epoch, offset, len)` waiting for in-flight GPU work
    /// to finish before returning to `free_list` (mirrors `HOST_SLAB_QUARANTINE_FRAMES`).
    retired: VecDeque<(u64, u64, u64)>,
}

impl RebarSlabFreeState {
    fn new() -> Self {
        Self { cursor: 0, free_list: Vec::new(), retired: VecDeque::new() }
    }

    fn drain_retired(&mut self, now_epoch: u64) {
        while let Some(&(ready, off, len)) = self.retired.front() {
            if ready <= now_epoch {
                self.retired.pop_front();
                self.return_range(off, len);
            } else {
                break;
            }
        }
    }

    fn alloc(&mut self, slab_size: u64, alloc_len: u64, align: u64, now_epoch: u64) -> Option<u64> {
        self.drain_retired(now_epoch);
        // First-fit from coalesced free list (with aligned split).
        for i in 0..self.free_list.len() {
            let (f_off, f_len) = self.free_list[i];
            let aligned_off = f_off.checked_next_multiple_of(align)?;
            let pad = aligned_off - f_off;
            let need = pad.checked_add(alloc_len)?;
            if need <= f_len {
                let tail_off = aligned_off + alloc_len;
                let tail_len = (f_off + f_len) - tail_off;
                self.free_list.remove(i);
                if pad > 0 {
                    self.return_range(f_off, pad);
                }
                if tail_len > 0 {
                    self.return_range(tail_off, tail_len);
                }
                return Some(aligned_off);
            }
        }
        let off = self.cursor.checked_next_multiple_of(align)?;
        let end = off.checked_add(alloc_len)?;
        if end > slab_size {
            return None;
        }
        let pad = off - self.cursor;
        if pad > 0 {
            self.return_range(self.cursor, pad);
        }
        self.cursor = end;
        Some(off)
    }

    fn return_range(&mut self, off: u64, len: u64) {
        if len == 0 {
            return;
        }
        let pos = self.free_list.partition_point(|&(o, _)| o < off);
        self.free_list.insert(pos, (off, len));
        // Coalesce with next interval.
        if pos + 1 < self.free_list.len() {
            let (o0, l0) = self.free_list[pos];
            let (o1, l1) = self.free_list[pos + 1];
            if o0 + l0 == o1 {
                self.free_list[pos] = (o0, l0 + l1);
                self.free_list.remove(pos + 1);
            }
        }
        // Coalesce with previous interval.
        if pos > 0 {
            let (o0, l0) = self.free_list[pos - 1];
            let (o1, l1) = self.free_list[pos];
            if o0 + l0 == o1 {
                self.free_list[pos - 1] = (o0, l0 + l1);
                self.free_list.remove(pos);
            }
        }
        // Reclaim tail back into bump cursor when touching cursor.
        while let Some(&(o, l)) = self.free_list.last() {
            if o + l == self.cursor {
                self.cursor = o;
                self.free_list.pop();
            } else {
                break;
            }
        }
    }
}

struct RebarSlabInner {
    vk: Arc<VkContext>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    host_base: u64,
    bda: u64,
    size: u64,
    alloc_bytes: u64,
    alloc_state: Mutex<RebarSlabFreeState>,
    pool_used_bytes: Arc<AtomicU64>,
    pool_epoch: Arc<AtomicU64>,
}

// SAFETY: `ptr` points to persistently mapped host-coherent ReBAR memory that outlives every
// `RebarAlloc` referencing this `Arc<RebarSlabInner>`; mutable sub-allocation state is guarded
// by `alloc_state`.
unsafe impl Send for RebarSlabInner {}
unsafe impl Sync for RebarSlabInner {}

impl Drop for RebarSlabInner {
    fn drop(&mut self) {
        // Teardown invariant: slabs in `RebarSlabPool::slabs` are append-only and never removed
        // early, so `RebarSlabInner::drop` only runs after `VkPresenter` (and its `VkPageTable`
        // sparse chunk bindings) and all `RebarAlloc` handles have been dropped (`D3D12XRuntime`
        // explicitly shuts down presentation first). `device_wait_idle` provides an extra fence
        // before destroying/unmapping the underlying `VkBuffer` and `VkDeviceMemory`.
        unsafe {
            let _ = self.vk.device.device_wait_idle();
            if self.buffer != vk::Buffer::null() {
                self.vk.device.destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.vk.device.unmap_memory(self.memory);
                self.vk.device.free_memory(self.memory, None);
            }
        }
    }
}

/// One sub-allocated slice inside a [`RebarSlabPool`] `DEVICE_LOCAL` ReBAR slab.
/// Dropping the handle returns its interval to the slab's coalescing free list.
pub struct RebarAlloc {
    slab: Arc<RebarSlabInner>,
    offset: u64,
    len: usize,
    alloc_len: u64,
}

// SAFETY: Owns a disjoint byte sub-slice of the slab's persistently mapped ReBAR buffer.
unsafe impl Send for RebarAlloc {}
unsafe impl Sync for RebarAlloc {}

impl RebarAlloc {
    pub fn ptr(&self) -> *mut u8 {
        unsafe { self.slab.ptr.add(self.offset as usize) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn bda(&self) -> u64 {
        self.slab.bda + self.offset
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for RebarAlloc {
    fn drop(&mut self) {
        let ready = self.slab.pool_epoch.load(Ordering::Relaxed).saturating_add(REBAR_QUARANTINE_EPOCHS);
        self.slab
            .alloc_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retired
            .push_back((ready, self.offset, self.alloc_len));
        self.slab.pool_used_bytes.fetch_sub(self.alloc_len, Ordering::Relaxed);
    }
}

fn parse_rebar_default_max_bytes() -> u64 {
    match std::env::var("HAMLET_REBAR_DEFAULT_MIB") {
        Ok(v) if v.trim() == "0" => 0,
        Ok(v) => v
            .trim()
            .parse::<u64>()
            .map(|mib| mib.saturating_mul(1 << 20))
            .unwrap_or(DEFAULT_REBAR_DEFAULT_MIB << 20),
        Err(_) => DEFAULT_REBAR_DEFAULT_MIB << 20,
    }
}

/// Thread-safe 64 MiB `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` ReBAR slab pool for D3D12
/// `DEFAULT` buffers, keeping hot GPU buffers in GDDR6 / Infinity Cache while remaining directly
/// CPU-accessible and registered in [`HostMemoryImporter`] without `VK_EXT_external_memory_host`.
///
/// **Slab lifetime invariant (ADR 0002 zero-copy sparse binding):** `slabs` is strictly
/// append-only for the pool's entire lifetime; individual slabs are never removed or freed until
/// `RebarSlabPool` (and every `RebarAlloc`) drops, at which point `RebarSlabInner::drop` waits
/// for `vkDeviceWaitIdle`. In `D3D12XRuntime`, `Drop` shuts down `VkPresenter` (destroying
/// `VkPageTable` and its sparse buffers) before `reg` and `rebar_pool` drop, guaranteeing every
/// zero-copy sparse binding to a `RebarSlabPool` slab remains valid for its full lifetime.
pub struct RebarSlabPool {
    vk: Arc<VkContext>,
    rebar_mem_type: Option<u32>,
    max_bytes: u64,
    used_bytes: Arc<AtomicU64>,
    epoch: Arc<AtomicU64>,
    slabs: Mutex<Vec<Arc<RebarSlabInner>>>,
}

unsafe impl Send for RebarSlabPool {}
unsafe impl Sync for RebarSlabPool {}

impl RebarSlabPool {
    /// Detect the large-ReBAR Vulkan memory type index used by [`RebarSlabPool`] on `vk`
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` on a `>= 1 GiB` heap), if supported.
    pub fn detect_memory_type(vk: &VkContext) -> Option<u32> {
        if vk.caps.max_buffer_size < REBAR_SLAB_BYTES
            || vk.caps.max_memory_allocation_size < REBAR_SLAB_BYTES
        {
            return None;
        }
        let props = &vk.memory_properties;
        let need = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        (0..props.memory_type_count as usize).find_map(|i| {
            let mt = props.memory_types[i];
            (mt.property_flags.contains(need)
                && props.memory_heaps[mt.heap_index as usize].size >= MIN_REBAR_HEAP_BYTES)
                .then_some(i as u32)
        })
    }

    pub fn new(vk: &Arc<VkContext>) -> Self {
        let max_bytes = parse_rebar_default_max_bytes();
        Self::new_with_cap(vk, max_bytes)
    }

    pub(crate) fn new_with_cap(vk: &Arc<VkContext>, max_bytes: u64) -> Self {
        let rebar_mem_type = if max_bytes >= REBAR_SLAB_BYTES {
            Self::detect_memory_type(vk)
        } else {
            None
        };
        if let Some(mt) = rebar_mem_type {
            eprintln!(
                "[hamlet-vk] RebarSlabPool: enabled (mem_type={mt}, slab={}MiB, max={}MiB)",
                REBAR_SLAB_BYTES >> 20,
                max_bytes >> 20
            );
        }
        Self {
            vk: Arc::clone(vk),
            rebar_mem_type,
            max_bytes,
            used_bytes: Arc::new(AtomicU64::new(0)),
            epoch: Arc::new(AtomicU64::new(0)),
            slabs: Mutex::new(Vec::new()),
        }
    }

    /// Advance the frame/present epoch so quarantined freed ReBAR slices become eligible for
    /// reuse once [`REBAR_QUARANTINE_EPOCHS`] presents have elapsed.
    pub fn advance_epoch(&self, epoch: u64) {
        self.epoch.fetch_max(epoch, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        self.rebar_mem_type.is_some()
    }

    fn create_slab(&self, rebar_mt: u32, slab_idx: usize) -> Option<Arc<RebarSlabInner>> {
        let d = &self.vk.device;
        let info = vk::BufferCreateInfo::default()
            .size(REBAR_SLAB_BYTES)
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&info, None) }.ok()?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        if (reqs.memory_type_bits & (1u32 << rebar_mt)) == 0 {
            unsafe { d.destroy_buffer(buffer, None) };
            return None;
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(rebar_mt)
            .push_next(&mut flags);
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return None;
            }
        };
        if unsafe { d.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return None;
        }
        // NOTE: Do NOT register in `crate::own_ranges`: `RebarSlabPool` backs title-visible
        // `DEFAULT` buffers that are aliased in `GuestAliasSpace` (which rejects `own_ranges`).
        let mapped = unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
        let ptr = match mapped {
            Ok(p) if !p.is_null() => p.cast::<u8>(),
            _ => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return None;
            }
        };
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        self.vk.set_object_name(buffer, &format!("hamlet.rebar_default_slab[{slab_idx}]"));
        Some(Arc::new(RebarSlabInner {
            vk: Arc::clone(&self.vk),
            buffer,
            memory,
            ptr,
            host_base: ptr as u64,
            bda,
            size: REBAR_SLAB_BYTES,
            alloc_bytes: reqs.size,
            alloc_state: Mutex::new(RebarSlabFreeState::new()),
            pool_used_bytes: Arc::clone(&self.used_bytes),
            pool_epoch: Arc::clone(&self.epoch),
        }))
    }

    /// Sub-allocate `size` bytes aligned to `align.max(256)` from a 64 MiB `DEVICE_LOCAL` ReBAR
    /// slab, zero-initializing the allocated slice for D3D12 zero-init semantics. Returns `None`
    /// when disabled, for requests `> 64 MiB`, or when the cap / 82% WDDM VRAM budget is reached.
    pub fn alloc(&self, size: usize, align: usize) -> Option<RebarAlloc> {
        let rebar_mt = self.rebar_mem_type?;
        if size == 0 || size as u64 > REBAR_SLAB_BYTES {
            return None;
        }
        let align_u64 = (align as u64).max(256);
        let align_u64 = if align_u64.is_power_of_two() {
            align_u64
        } else {
            align_u64.checked_next_power_of_two()?
        };
        if align_u64 > REBAR_SLAB_BYTES {
            return None;
        }
        let alloc_len = (size as u64).checked_next_multiple_of(256)?;
        if alloc_len > REBAR_SLAB_BYTES {
            return None;
        }

        let now_epoch = self.epoch.load(Ordering::Relaxed);
        let (slab, offset) = {
            let mut slabs = self.slabs.lock().unwrap_or_else(|p| p.into_inner());
            let mut found = None;
            for s in slabs.iter() {
                if let Some(off) = s
                    .alloc_state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .alloc(s.size, alloc_len, align_u64, now_epoch)
                {
                    found = Some((Arc::clone(s), off));
                    break;
                }
            }
            if let Some(hit) = found {
                hit
            } else {
                let committed = slabs.len() as u64 * REBAR_SLAB_BYTES;
                if committed.saturating_add(REBAR_SLAB_BYTES) > self.max_bytes {
                    return None;
                }
                if device_local_over_budget(&self.vk, REBAR_BUDGET_PCT_LIMIT) {
                    return None;
                }
                let new_slab = self.create_slab(rebar_mt, slabs.len())?;
                let off = new_slab
                    .alloc_state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .alloc(new_slab.size, alloc_len, align_u64, now_epoch)?;
                slabs.push(Arc::clone(&new_slab));
                (new_slab, off)
            }
        };

        self.used_bytes.fetch_add(alloc_len, Ordering::Relaxed);
        // Zero-initialize only the allocated slice outside pool locks for D3D12 zero-init semantics.
        unsafe {
            std::ptr::write_bytes(slab.ptr.add(offset as usize), 0, alloc_len as usize);
        }
        Some(RebarAlloc { slab, offset, len: size, alloc_len })
    }

    /// Snapshot all currently allocated slabs so [`HostMemoryImporter::register_rebar_slab`] can
    /// register any new slabs without holding the pool lock.
    pub fn slabs_snapshot(&self) -> Vec<RebarSlabDescriptor> {
        self.slabs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|s| RebarSlabDescriptor {
                host_base: s.host_base,
                size: s.size,
                buffer: s.buffer,
                memory: s.memory,
                bda: s.bda,
            })
            .collect()
    }

    /// `(used_bytes, committed_slab_bytes, slab_count)` for `mem-stats`.
    pub fn stats(&self) -> (u64, u64, usize) {
        let slabs = self.slabs.lock().unwrap_or_else(|p| p.into_inner());
        let committed: u64 = slabs.iter().map(|s| s.alloc_bytes).sum();
        (self.used_bytes.load(Ordering::Relaxed), committed, slabs.len())
    }
}

impl Drop for HostMemoryImporter {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for r in self.regions.drain(..).flatten() {
                if r.owned {
                    if r.buffer != vk::Buffer::null() {
                        self.device.destroy_buffer(r.buffer, None);
                    }
                    if r.memory != vk::DeviceMemory::null() {
                        self.device.free_memory(r.memory, None);
                    }
                }
            }
            for (_, r) in self.retired.drain(..) {
                if r.owned {
                    if r.buffer != vk::Buffer::null() {
                        self.device.destroy_buffer(r.buffer, None);
                    }
                    if r.memory != vk::DeviceMemory::null() {
                        self.device.free_memory(r.memory, None);
                    }
                }
            }
            for s in self.staging.drain(..) {
                self.device.destroy_buffer(s.buffer, None);
                crate::own_ranges::free(&self.device, s.memory);
            }
        }
        self.by_range.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_mock(imp: &mut HostMemoryImporter, base: u64, len: u64, bda: u64) {
        let idx = if let Some(slot) = imp.free_slots.pop() {
            imp.regions[slot] = Some(Region { base, len, buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), bda, owned: true });
            slot
        } else {
            let slot = imp.regions.len();
            imp.regions.push(Some(Region { base, len, buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), bda, owned: true }));
            slot
        };
        imp.by_range.insert((base, len), idx);
        let ins = imp.sorted_by_base.partition_point(|&(b, _)| b <= base);
        imp.sorted_by_base.insert(ins, (base, idx));
        imp.max_region_len = imp.max_region_len.max(len);
        imp.live_regions += 1;
        imp.live_bytes += len;
        imp.total_imports += 1;
    }

    #[test]
    fn same_base_overlap_prefers_newest_and_retire_waits_for_epoch() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mut imp = HostMemoryImporter::new(&vk);
        push_mock(&mut imp, 0x10000, 0x10000, 0x100);
        push_mock(&mut imp, 0x10000, 0x20000, 0x200);
        assert_eq!(imp.find_region_covering(0x10000, 0x1000).unwrap().bda, 0x200);
        assert_eq!(imp.region_count(), 2);

        let retired = imp.retire_overlapping(0x10000, 0x1000);
        assert_eq!(retired.len(), 2);
        assert!(imp.find_region_covering(0x10000, 0x1000).is_none());
        assert_eq!(imp.region_count(), 0);
        assert_eq!(imp.retired_regions, 0);

        // Retiring slot 0 before submitting does not destroy yet.
        imp.retire_slot(0);
        assert_eq!(imp.retired_regions, 0);

        // Submit epoch 1 on slot 0, then retire slot 0 -> both regions destroyed.
        imp.note_submitted(0);
        imp.retire_slot(0);
        assert_eq!(imp.retired_regions, 2);
        assert_eq!(imp.retired_bytes, 0x30000);
        assert_eq!(imp.total_imports(), 2);
    }

    #[test]
    fn clip_non_overlapping_window_avoids_duplicate_imports() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mut imp = HostMemoryImporter::new(&vk);
        // Existing regions at [0x10000, 0x20000) and [0x50000, 0x60000).
        push_mock(&mut imp, 0x10000, 0x10000, 0x1000);
        push_mock(&mut imp, 0x50000, 0x10000, 0x5000);
        // Incremental growth request [0x20000, 0x30000) with candidate [0x10000, 0x80000)
        // must clip cleanly to the non-overlapping gap [0x20000, 0x50000).
        assert_eq!(imp.clip_non_overlapping_window(0x20000, 0x10000, 0x10000, 0x80000), Some((0x20000, 0x50000)));
        // Request partially overlapping an existing region returns None (caller uses exact range).
        assert_eq!(imp.clip_non_overlapping_window(0x18000, 0x10000, 0x10000, 0x80000), None);
    }

    #[test]
    fn rebar_slab_pool_alloc_free_coalesce_and_register_without_double_free() {
        let vk = Arc::new(
            VkContext::new(&crate::VkConfig {
                enable_validation: true,
                enable_sync_validation: true,
                ..Default::default()
            })
            .unwrap(),
        );
        let pool = RebarSlabPool::new_with_cap(&vk, 2 * REBAR_SLAB_BYTES);
        if !pool.is_enabled() {
            return;
        }
        // Single allocations > 64 MiB must be rejected so caller falls back to HostAlloc.
        assert!(pool.alloc((REBAR_SLAB_BYTES as usize) + 1, 256).is_none());

        let a = pool.alloc(1 << 20, 256).expect("alloc A");
        let b = pool.alloc(1 << 20, 4096).expect("alloc B");
        let c = pool.alloc(1 << 20, 256).expect("alloc C");
        assert_eq!(a.len(), 1 << 20);
        assert!(!a.is_empty());
        assert_eq!(a.bda() % 256, 0);
        assert_eq!(b.bda() % 4096, 0);
        assert_eq!(b.ptr() as usize % 4096, 0);
        // Verify D3D12 zero-init on fresh allocation and write sentinels before freeing.
        unsafe {
            assert!(std::slice::from_raw_parts(a.ptr(), 64).iter().all(|&v| v == 0));
            std::ptr::write_bytes(a.ptr(), 0xAA, 1 << 20);
            std::ptr::write_bytes(b.ptr(), 0xBB, 1 << 20);
            std::ptr::write_bytes(c.ptr(), 0xCC, 1 << 20);
        }
        let a_bda = a.bda();
        let (used, committed, slab_cnt) = pool.stats();
        assert_eq!(used, 3 << 20);
        assert!(committed >= REBAR_SLAB_BYTES);
        assert_eq!(slab_cnt, 1);

        // Drop A and B -> quarantined for REBAR_QUARANTINE_EPOCHS before reuse!
        drop(a);
        drop(b);
        let q = pool.alloc(2 << 20, 256).expect("quarantine alloc Q");
        assert_ne!(q.bda(), a_bda, "quarantined [0, 2 MiB) must not be reused while frames are in flight");
        drop(q);
        // After advancing past the quarantine window, [0, 2 MiB) coalesces and reuses offset 0.
        pool.advance_epoch(REBAR_QUARANTINE_EPOCHS);
        let d = pool.alloc(2 << 20, 256).expect("coalesced alloc D");
        assert_eq!(d.bda(), a_bda, "coalesced free list must reuse [0, 2 MiB) at offset 0 after quarantine");
        assert_eq!(pool.stats().2, 1, "coalesced reuse must not allocate a second slab");
        // Reused slice must be zero-initialized (not retaining stale 0xAA/0xBB bytes).
        unsafe {
            assert!(std::slice::from_raw_parts(d.ptr(), 64).iter().all(|&v| v == 0));
            assert!(std::slice::from_raw_parts(d.ptr().add(1 << 20), 64).iter().all(|&v| v == 0));
        }

        // Register slab in HostMemoryImporter (idempotent), verify lookup + skip external_memory_host,
        // and drop importer BEFORE pool/allocs to guarantee zero double-free.
        {
            let mut imp = HostMemoryImporter::new(&vk);
            let snaps = pool.slabs_snapshot();
            assert_eq!(snaps.len(), 1);
            let slab = snaps[0];
            assert!(imp.register_rebar_slab(&slab));
            assert!(!imp.register_rebar_slab(&slab), "register_rebar_slab must be idempotent");

            let (bda_hit, reg_id) = imp.resolve_bda_with_region(d.ptr() as u64).expect("resolve_bda_with_region");
            assert_eq!(bda_hit, d.bda());
            let (buf, off, bda2, reg_id2) =
                imp.resolve_buffer_with_region(d.ptr() as u64, d.len() as u64).expect("resolve_buffer_with_region");
            assert_eq!(buf, slab.buffer);
            assert_eq!(off, 0);
            assert_eq!(bda2, d.bda());
            assert_eq!(reg_id2, reg_id);

            let imports_before = imp.total_imports();
            let imp_bda = imp.import_region(&vk, d.ptr(), d.len()).expect("import_region hits registered slab");
            assert_eq!(imp_bda, d.bda());
            assert_eq!(imp.total_imports(), imports_before, "registered ReBAR slab must skip VK_EXT_external_memory_host");
            // `imp` drops here with borrowed `owned: false` slab — must NOT destroy slab buffer/memory!
        }

        // Allocations `c` and `d` must remain valid after `HostMemoryImporter` dropped.
        unsafe {
            assert!(std::slice::from_raw_parts(c.ptr(), 64).iter().all(|&v| v == 0xCC));
        }
        drop(c);
        drop(d);
        assert_eq!(pool.stats().0, 0, "all ReBAR allocations freed cleanly");
        drop(pool);
        vk.validation.assert_clean().unwrap();
    }
}
