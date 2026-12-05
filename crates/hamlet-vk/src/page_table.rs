//! Guest-VA alias space (4 GiB low space + high window) and the GPU page table compiled shaders
//! translate through.
//!
//! The title hands the GPU three pointer widths: 32-bit descriptor-table handles that the
//! shader zero-extends, 40-bit vertex-buffer-block pointers, and 48-bit buffer bases inside
//! descriptors and root arguments. Host addresses do not fit the first two, so every address
//! the frontend passes to the GPU is first rewritten into a **guest alias** below 4 GiB:
//!
//! * [`GuestAliasSpace`] (CPU only) hands each host range it is asked about one contiguous,
//!   64 KiB-aligned guest range in `[0x0001_0000, 0x1_0000_0000)` and translates host
//!   addresses inside it (`guest = guest_base + (host - host_base)`). Page 0 is never handed
//!   out, so a null pointer stays null.
//! * [`VkPageTable`] is the [`TABLE_PAGES`]-entry x 8-byte (8 MiB) GPU table `hamlet-spv` reads
//!   (`entry = table[guest_va >> 16]`, address = `entry + (guest_va & 0xFFFF)`). Each aliased
//!   region is imported with [`HostMemoryImporter`] and its pages point at the matching
//!   device addresses; every other entry points at a zeroed 128 KiB null page, so a stray
//!   pointer reads zeros instead of faulting the GPU.
//!
//! **High window (m6 p3f).** The title keeps its streamed geometry in a reserved, GPU-only
//! address range: it never commits that range for the CPU, it maps 64 KiB pool pages into it
//! with `CopyPageMappings*X`. Such a reservation is far larger than the low space (24 GiB), so
//! it gets an [`AliasRegion::virtual_only`] region in guest pages `[HIGH_FIRST, TABLE_PAGES)`
//! (`guest = high base + (host - reservation base)`): nothing is imported for it, its entries
//! start at the zero page and are only ever written by page remaps whose source is a pool
//! page's host address ([`crate::frame::GuestPageRemap::src_host`]). Only 48-bit buffer bases
//! and 64-bit root views can point there; 32-bit table handles cannot.
//!
//! Regions are append-only and the CPU never rewrites an entry it wrote, so a frame still in
//! flight keeps seeing the translation it was recorded with. Page remaps
//! (`CopyPageMappings*X`) change entries only in queue order: [`VkPageTable::record_remaps`]
//! writes them with `vkCmdUpdateBuffer` inside the frame's command buffer, fenced by Sync2
//! barriers, so a frame sees the table as of its position in the stream.

use crate::VkContext;
use crate::frame::RecordedCmd;
use crate::host_mem::{HostMemoryImporter, rebar_or_host_alloc};
use crate::vram_mirror::{
    MirrorDmaCopy, NativePageBinding, SparseBindUpdate, VramMirrorPool,
    record_dma_copies_with_barriers,
};
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// 64 KiB-aligned native Vulkan `(VkDeviceMemory, memory_offset)` target bound into a
/// **Sparse VA Chunk** page slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparsePageTarget {
    pub memory: vk::DeviceMemory,
    pub memory_offset: u64,
}

impl SparsePageTarget {
    #[inline]
    pub const fn new(memory: vk::DeviceMemory, memory_offset: u64) -> Self {
        Self { memory, memory_offset }
    }
}

impl From<NativePageBinding> for SparsePageTarget {
    #[inline]
    fn from(b: NativePageBinding) -> Self {
        Self { memory: b.memory, memory_offset: b.memory_offset }
    }
}

/// Guest page size (`hamlet-spv` page-table granularity).
pub const GUEST_PAGE_SHIFT: u32 = 16;
pub const GUEST_PAGE_SIZE: u64 = 1 << GUEST_PAGE_SHIFT;
/// Pages in the 4 GiB low alias space.
pub const GUEST_PAGES: u32 = 1 << 16;
/// First page of the high window (virtual regions).
pub const HIGH_FIRST: u32 = GUEST_PAGES;
/// Page entries of the GPU table: 64 GiB of guest space (low space + high window). Must equal
/// `hamlet-spv` `GUEST_TABLE_PAGES`.
pub const TABLE_PAGES: u32 = 1 << 20;
/// Total size of the guest VA space in bytes (`64 GiB`).
pub const GUEST_SPACE_BYTES: u64 = (TABLE_PAGES as u64) << GUEST_PAGE_SHIFT;
/// Bit shift of one hardware **Sparse VA Chunk** (`2 GiB = 0x8000_0000`, ADR 0002).
pub const SPARSE_CHUNK_SHIFT: u32 = 31;
/// Size of one hardware **Sparse VA Chunk** `VkBuffer` in bytes (`2 GiB <= maxBufferSize`).
pub const SPARSE_CHUNK_BYTES: u64 = 1u64 << SPARSE_CHUNK_SHIFT;
/// Number of `2 GiB` **Sparse VA Chunk**s covering the `64 GiB` guest VA space (`32`).
pub const SPARSE_CHUNK_COUNT: usize = 32;
/// Number of `64 KiB` guest pages per `2 GiB` **Sparse VA Chunk** (`1 << 15 = 32,768`).
pub const CHUNK_PAGES: u32 = 1 << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT);
/// Byte size of the 512-byte **Chunk Table** holding 32 RW **Sparse VA Chunk** BDAs (`[0..256)`)
/// followed by 32 permanently-resident RO **Sparse VA Chunk** BDAs (`[256..512)`).
pub const CHUNK_TABLE_BYTES: u64 = (SPARSE_CHUNK_COUNT * 2 * 8) as u64;
/// Byte offset of `chunk_base_ro[0..32]` inside the 512-byte **Chunk Table**.
pub const CHUNK_TABLE_RO_OFFSET: u64 = (SPARSE_CHUNK_COUNT * 8) as u64;
/// Size of the immutable all-zero `DEVICE_LOCAL` slab backing unmapped/guard/poison pages in
/// `sparse_chunks_ro[0..32]` (`16 MiB` -> `128` binds per 2 GiB chunk at init).
const SPARSE_RO_ZERO_SLAB_BYTES: u64 = 16 << 20;

const _: () = assert!((SPARSE_CHUNK_COUNT as u64) * SPARSE_CHUNK_BYTES == GUEST_SPACE_BYTES);
const _: () = assert!(CHUNK_PAGES * 2 == GUEST_PAGES);
const _: () = assert!(CHUNK_TABLE_BYTES == 512);
const _: () = assert!(CHUNK_TABLE_RO_OFFSET == 256);
const _: () = assert!(SPARSE_CHUNK_BYTES % SPARSE_RO_ZERO_SLAB_BYTES == 0);

/// Default per-frame discontiguous coalesced `VkSparseMemoryBind` budget for cold/unreferenced
/// speculative binds during active 3D gameplay (`HAMLET_SPARSE_BIND_BUDGET`, ADR 0002).
pub const DEFAULT_SPARSE_BIND_BUDGET: usize = 256;

/// Read `HAMLET_SPARSE_BIND_BUDGET` (`0` = unlimited, default [`DEFAULT_SPARSE_BIND_BUDGET`]).
pub fn sparse_bind_budget_from_env() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("HAMLET_SPARSE_BIND_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_SPARSE_BIND_BUDGET)
    })
}

/// Telemetry snapshot for hardware sparse VA residency, coalesced `vkQueueBindSparse`
/// scheduling, conflict-only splits, burst pacing, and 2 GiB chunk diagnostics (ADR 0002).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseVaStats {
    /// `true` when the `32 × 2 GiB` hardware **Sparse VA Chunk** array is active (`"sparse"`),
    /// `false` for the legacy 8 MiB software 64 KiB page table (`"legacy-pt"`).
    pub sparse_active: bool,
    /// Currently bound 64 KiB guest pages in the **Sparse VA Chunk** array.
    pub bound_pages: u64,
    /// Currently unbound 64 KiB guest pages (`TABLE_PAGES - bound_pages`, `0` in legacy mode).
    pub unbound_pages: u64,
    /// Pre-frame `vkQueueBindSparse` batches submitted.
    pub bind_batches_pre_frame: u64,
    /// Rare mid-frame conflict-split `vkQueueBindSparse` batches submitted.
    pub bind_batches_mid_frame_split: u64,
    /// Cumulative coalesced `VkSparseMemoryBind` entries submitted.
    pub coalesced_bind_entries: u64,
    /// Cumulative raw 64 KiB page updates submitted.
    pub coalesced_raw_pages: u64,
    /// Cumulative cold/unreferenced coalesced bind entries deferred by `HAMLET_SPARSE_BIND_BUDGET`.
    pub paced_deferred_binds: u64,
    /// High-window buffer/view 2 GiB **Sparse VA Chunk** boundary crossings observed.
    pub high_window_2gib_crossings: u64,
    /// Sub-64-KiB / non-64-KiB-aligned host views backed by padded 64 KiB native slots.
    pub sub_64k_padded_slots: u64,
    /// CPU time (µs) spent in the most recent `vkQueueBindSparse` submission.
    pub last_bind_cpu_us: u64,
    /// Cumulative CPU time (µs) spent in `vkQueueBindSparse` submissions.
    pub total_bind_cpu_us: u64,
}

impl SparseVaStats {
    pub fn mode_str(&self) -> &'static str {
        if self.sparse_active { "sparse" } else { "legacy-pt" }
    }

    pub fn format_totals(&self) -> String {
        format!(
            "[hamlet-vk] SparseVaTotals: mode={} bound={} unbound={} batches[pre={} split={}] coalesced={}/{} paced_defer={} crossings_2g={} padded_slots={} bind_cpu[last={}us total={:.2}ms]",
            self.mode_str(),
            self.bound_pages,
            self.unbound_pages,
            self.bind_batches_pre_frame,
            self.bind_batches_mid_frame_split,
            self.coalesced_bind_entries,
            self.coalesced_raw_pages,
            self.paced_deferred_binds,
            self.high_window_2gib_crossings,
            self.sub_64k_padded_slots,
            self.last_bind_cpu_us,
            self.total_bind_cpu_us as f64 / 1000.0,
        )
    }
}

/// One coalesced `vkQueueBindSparse` batch partitioned by `2 GiB` **Sparse VA Chunk** (`0..32`).
#[derive(Debug, Clone, Default)]
pub struct CoalescedSparseBatch {
    /// Non-empty `(chunk_idx, binds)` groups sorted ascending by `chunk_idx` and `resource_offset`.
    pub per_chunk: Vec<(usize, Vec<vk::SparseMemoryBind>)>,
    /// Effective `(guest_page, target)` updates in ascending `guest_page` order (no-ops removed).
    pub effective_updates: Vec<(u32, Option<SparsePageTarget>)>,
    /// Total coalesced `VkSparseMemoryBind` entries across all chunks.
    pub bind_entries: usize,
    /// `true` iff at least one effective update overwrites or unbinds an already-bound page
    /// (`Some(A) -> Some(B)` or `Some(A) -> None`), requiring a `frame_timeline` wait before
    /// mutating PTEs that earlier in-flight frames may still read.
    pub has_overwrite_or_unbind: bool,
}

impl CoalescedSparseBatch {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.effective_updates.is_empty()
    }
}

/// One rare mid-frame conflict split point produced by [`VkPageTable::plan_frame_sparse_batches`].
#[derive(Debug, Clone)]
pub struct MidFrameSparseSplit {
    /// Command index in `frame.cmds` immediately before which `batch` must execute on
    /// `vk.sparse_queue` (after earlier commands `0..split_before_ci` signal `frame_timeline`).
    pub split_before_ci: usize,
    /// Coalesced sparse bind batch for this split point.
    pub batch: CoalescedSparseBatch,
    /// Deferred `VramMirrorPool` guest-alias remaps applied right at `split_before_ci` (after
    /// segment `k` finishes recording) so segment `k` dirty-tracking observes pre-split aliases.
    pub deferred_remaps: Vec<crate::frame::GuestPageRemap>,
}

/// Complete sparse binding schedule for one recorded frame: one hoisted pre-frame batch plus
/// zero (steady state) or more rare conflict-only mid-frame split batches.
#[derive(Debug, Clone, Default)]
pub struct FrameSparsePlan {
    pub pre_frame: CoalescedSparseBatch,
    pub mid_frame_splits: Vec<MidFrameSparseSplit>,
    /// Number of coalesced cold/unreferenced bind entries deferred to later frames this turn.
    pub deferred_cold_entries: u64,
}

#[inline]
fn sparse_target_valid(target: Option<SparsePageTarget>) -> bool {
    match target {
        None => true,
        Some(t) => t.memory != vk::DeviceMemory::null() && (t.memory_offset & (GUEST_PAGE_SIZE - 1)) == 0,
    }
}

/// Deduplicate `updates` against `sparse_bound` (applying last-write-wins per `guest_page`),
/// partition by `2 GiB` **Sparse VA Chunk** `0..32`, sort ascending by `guest_page`, and merge
/// adjacent same-slab contiguous-offset bindings and adjacent `VK_NULL_HANDLE` unbinds into
/// minimal `VkSparseMemoryBind` entries.
pub fn coalesce_sparse_binds(
    updates: &[(u32, Option<SparsePageTarget>)],
    sparse_bound: &[Option<SparsePageTarget>],
) -> CoalescedSparseBatch {
    coalesce_sparse_binds_with_overlay(updates, sparse_bound, None)
}

fn coalesce_sparse_binds_with_overlay(
    updates: &[(u32, Option<SparsePageTarget>)],
    sparse_bound: &[Option<SparsePageTarget>],
    overlay: Option<&HashMap<u32, Option<SparsePageTarget>>>,
) -> CoalescedSparseBatch {
    if updates.is_empty() || sparse_bound.len() < TABLE_PAGES as usize {
        return CoalescedSparseBatch::default();
    }
    let mut collapsed: BTreeMap<u32, Option<SparsePageTarget>> = BTreeMap::new();
    for &(gp, target) in updates {
        if is_sparse_unmappable_guard(gp) || !sparse_target_valid(target) {
            continue;
        }
        collapsed.insert(gp, target);
    }
    let mut per_chunk: Vec<(usize, Vec<vk::SparseMemoryBind>)> = Vec::new();
    let mut effective_updates: Vec<(u32, Option<SparsePageTarget>)> = Vec::with_capacity(collapsed.len());
    let mut bind_entries = 0usize;
    let mut has_overwrite_or_unbind = false;

    let mut cur_chunk: Option<usize> = None;
    let mut cur_binds: Vec<vk::SparseMemoryBind> = Vec::new();
    let mut prev_gp: Option<u32> = None;
    let mut prev_target: Option<Option<SparsePageTarget>> = None;

    for (gp, target) in collapsed {
        let cur = overlay
            .and_then(|m| m.get(&gp).copied())
            .unwrap_or(sparse_bound[gp as usize]);
        if cur == target {
            continue;
        }
        if cur.is_some() {
            has_overwrite_or_unbind = true;
        }
        effective_updates.push((gp, target));

        let chunk_idx = (gp >> (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT)) as usize;
        let page_in_chunk = gp & (CHUNK_PAGES - 1);
        let resource_offset = (page_in_chunk as u64) << GUEST_PAGE_SHIFT;

        if cur_chunk != Some(chunk_idx) {
            if let Some(prev_c) = cur_chunk
                && !cur_binds.is_empty()
            {
                bind_entries += cur_binds.len();
                per_chunk.push((prev_c, std::mem::take(&mut cur_binds)));
            }
            cur_chunk = Some(chunk_idx);
            prev_gp = None;
            prev_target = None;
        }

        let can_merge = match (prev_gp, prev_target, target, cur_binds.last_mut()) {
            (Some(pgp), Some(None), None, Some(last)) if pgp + 1 == gp => {
                last.size += GUEST_PAGE_SIZE;
                true
            }
            (Some(pgp), Some(Some(pt)), Some(t), Some(last))
                if pgp + 1 == gp
                    && pt.memory == t.memory
                    && pt.memory_offset.checked_add(GUEST_PAGE_SIZE) == Some(t.memory_offset) =>
            {
                last.size += GUEST_PAGE_SIZE;
                true
            }
            _ => false,
        };
        if !can_merge {
            let (memory, memory_offset) = match target {
                Some(t) => (t.memory, t.memory_offset),
                None => (vk::DeviceMemory::null(), 0),
            };
            cur_binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(resource_offset)
                    .size(GUEST_PAGE_SIZE)
                    .memory(memory)
                    .memory_offset(memory_offset),
            );
        }
        prev_gp = Some(gp);
        prev_target = Some(target);
    }

    if let Some(prev_c) = cur_chunk
        && !cur_binds.is_empty()
    {
        bind_entries += cur_binds.len();
        per_chunk.push((prev_c, cur_binds));
    }

    CoalescedSparseBatch {
        per_chunk,
        effective_updates,
        bind_entries,
        has_overwrite_or_unbind,
    }
}

/// `true` when `cmd` executes GPU work that may read or write guest buffer VAs (requiring a
/// mid-frame command-buffer split if a subsequent remap overwrites/unbinds an already-bound page).
pub fn is_sparse_gpu_consumer(cmd: &RecordedCmd) -> bool {
    matches!(
        cmd,
        RecordedCmd::DrawInstanced { .. }
            | RecordedCmd::DrawIndexedInstanced { .. }
            | RecordedCmd::DrawIndirect { .. }
            | RecordedCmd::DrawMeshTasks { .. }
            | RecordedCmd::DrawMeshTasksIndirect { .. }
            | RecordedCmd::Dispatch { .. }
            | RecordedCmd::DispatchIndirect { .. }
            | RecordedCmd::CopyBuffer { .. }
            | RecordedCmd::CopyImageToBuffer { .. }
            | RecordedCmd::ResolveQueryData { .. }
            | RecordedCmd::RefitBlasBatch(_)
            | RecordedCmd::RefitTlasBatch(_)
            | RecordedCmd::HwRtBuildBlasBatch(_)
            | RecordedCmd::HwRtCopyBlas { .. }
            | RecordedCmd::HwRtBuildTlas(_)
    )
}

/// `true` when `page` lies in a permanently unbound hardware guard band (`[0, 16 MiB)` low guard
/// or `[0xF000_0000, 4 GiB)` poison window) or outside the `64 GiB` guest VA space (`>= TABLE_PAGES`).
#[inline]
pub const fn is_sparse_unmappable_guard(page: u32) -> bool {
    page < GUARD_PAGES || (page >= HIGH_GUARD_FIRST && page < GUEST_PAGES) || page >= TABLE_PAGES
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn ReadProcessMemory(
        process: *mut std::ffi::c_void,
        base: *const std::ffi::c_void,
        buf: *mut std::ffi::c_void,
        len: usize,
        read: *mut usize,
    ) -> i32;
}

/// Fault-free read of `dst.len()` host bytes from `host_addr` (returns `false` on uncommitted,
/// guard, or `PAGE_NOACCESS` pages without triggering a CPU exception).
pub(crate) fn try_read_host_bytes(host_addr: u64, dst: &mut [u8]) -> bool {
    if host_addr == 0 || dst.is_empty() {
        return false;
    }
    #[cfg(windows)]
    {
        let mut read = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                host_addr as *const std::ffi::c_void,
                dst.as_mut_ptr().cast(),
                dst.len(),
                &mut read,
            )
        };
        ok != 0 && read == dst.len()
    }
    #[cfg(not(windows))]
    {
        let _ = (host_addr, dst);
        false
    }
}
/// Bytes of the zero page every unmapped entry points at (a page plus room for the widest
/// load that starts at its last byte).
pub const NULL_PAGE_BYTES: u64 = 2 * GUEST_PAGE_SIZE;
/// Guest pages `[0, GUARD_PAGES)` are never handed out (16 MiB): a descriptor whose base the
/// frontend resolved to 0 plus an offset reads zeros and its stores go to the write sink, instead
/// of reaching the first aliased region. Measured in m6 p3a3 `d2`: GPU stores at guest `0x2ffe8`
/// (page 2) overwrote the title's CPU fence-list nodes in the first region and crashed it at
/// `image+0x4e9b54a`.
pub const GUARD_PAGES: u32 = 256;
/// Guest pages `[HIGH_GUARD_FIRST, GUEST_PAGES)` (the top 256 MiB) are never handed out either:
/// the **poison window**. A root view or descriptor table whose host address the frontend could
/// not resolve points at [`POISON_GUEST_VA`] instead of 0, so any offset from it reads zeros and
/// stores to the write sink, however large (root views carry no size; m6 p3c spec §2.4 C1). Must
/// equal `hamlet-spv` `STORE_HIGH_GUARD_FIRST`.
pub const HIGH_GUARD_FIRST: u32 = 0xF000;
/// Guest address handed out for an unresolvable root view / descriptor table.
pub const POISON_GUEST_VA: u64 = (HIGH_GUARD_FIRST as u64) << GUEST_PAGE_SHIFT;
/// Extra page-table entries after the page entries: `[SINK_ENTRY]` = the write sink,
/// `[NULL_ENTRY]` = the zero page (what every unmapped page holds). Compiled stores redirect to
/// the sink when their page is a guard page or its entry equals `table[NULL_ENTRY]`.
pub const SINK_ENTRY: u32 = TABLE_PAGES;
pub const NULL_ENTRY: u32 = TABLE_PAGES + 1;
/// Entries in the GPU table.
pub const TABLE_ENTRIES: u32 = TABLE_PAGES + 2;

/// One host range and the guest range it is visible at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AliasRegion {
    pub guest_base: u64,
    pub host_base: u64,
    pub len: u64,
    /// Title memory no D3D12 object owns, adopted because the GPU was handed an address in it
    /// (`hamlet-d3d12x` `GpuMemory::guest_va`). Its page-table entries carry [`ADOPTED_TAG`].
    pub adopted: bool,
    /// The first region aliased (see [`CMDMEM_TAG`]).
    pub watched: bool,
    /// A reserved, GPU-only host range in the high window: never imported, its entries are
    /// written by page remaps only (see the module docs).
    pub virtual_only: bool,
}

/// Bit 0 of a page-table entry: the page is adopted title memory. Compiled loads mask it off;
/// compiled stores count themselves in the diagnostics buffer (`DIAG_ADOPTED_STORE_*`), so a GPU
/// write into CPU-owned title memory is visible (m6 p3a3 measurement; the store still lands).
pub const ADOPTED_TAG: u64 = 1;
/// Bit 1 of a page-table entry: the page belongs to the watched region (the first region
/// aliased, which held the title's CPU command memory in every measured run). Compiled stores
/// there count themselves at `DIAG_CMDMEM_STORE_*` (m6 p3c spec §2.4 C4); loads mask it off.
pub const CMDMEM_TAG: u64 = 2;
/// Both tag bits.
pub const ENTRY_TAGS: u64 = ADOPTED_TAG | CMDMEM_TAG;
/// Bit offset of the 6-bit `CONTIG_RUN` field in encoded GPU page-table entries (`bits [63:58]`).
/// Value `r` in `0..=63` guarantees that pages `[p ..= p + r]` belong to the same backing
/// allocation, share identical [`ENTRY_TAGS`], and have strictly linear BDAs
/// `bda(p + k) == bda(p) + k * 64 KiB` (up to `64 * 64 KiB = 4 MiB` contiguous span).
pub const CONTIG_RUN_SHIFT: u32 = 58;
/// Maximum `CONTIG_RUN` count (6 bits -> 63 additional contiguous pages = 64 pages / 4 MiB).
pub const CONTIG_RUN_MAX: u8 = 63;
/// Mask of the 6-bit `CONTIG_RUN` field in an encoded GPU page-table entry.
pub const CONTIG_RUN_MASK: u64 = (CONTIG_RUN_MAX as u64) << CONTIG_RUN_SHIFT;
/// Mask preserving the 48-bit physical BDA (strips low `[1:0]` [`ENTRY_TAGS`] and upper `[63:58]`
/// [`CONTIG_RUN_MASK`] bits).
pub const ENTRY_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_FFFC;

impl AliasRegion {
    pub fn first_page(&self) -> u32 {
        (self.guest_base >> GUEST_PAGE_SHIFT) as u32
    }

    pub fn page_count(&self) -> u32 {
        self.len.div_ceil(GUEST_PAGE_SIZE) as u32
    }

    pub fn contains_host(&self, host: u64) -> bool {
        host >= self.host_base && host - self.host_base < self.len
    }

    /// `true` when the entire host range `[host, host + len.max(1))` lies inside this region.
    pub fn contains_host_range(&self, host: u64, len: u64) -> bool {
        let Some(end) = host.checked_add(len.max(1)) else {
            return false;
        };
        host >= self.host_base && end <= self.host_base.saturating_add(self.len)
    }
}

/// CPU-side allocator and translator of guest aliases (see the module docs).
#[derive(Debug, Clone)]
pub struct GuestAliasSpace {
    next_page: u32,
    /// Next free page of the high window.
    next_high_page: u32,
    regions: Vec<AliasRegion>,
    /// host_base -> region indices starting there (normally one).
    by_host: BTreeMap<u64, Vec<usize>>,
    /// `(host_base, region_idx)` sorted ascending by `(host_base, region_idx)` for O(log N) lookups.
    sorted_by_host: Vec<(u64, usize)>,
    /// Maximum `AliasRegion::len` inserted so far, bounding the lower search window.
    max_region_len: u64,
}

impl Default for GuestAliasSpace {
    fn default() -> Self {
        Self {
            next_page: GUARD_PAGES,
            next_high_page: HIGH_FIRST,
            regions: Vec::new(),
            by_host: BTreeMap::new(),
            sorted_by_host: Vec::new(),
            max_region_len: 0,
        }
    }
}

impl GuestAliasSpace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Regions in creation order (append-only; a consumer can sync incrementally).
    pub fn regions(&self) -> &[AliasRegion] {
        &self.regions
    }

    /// Pages still free.
    pub fn free_pages(&self) -> u32 {
        HIGH_GUARD_FIRST.saturating_sub(self.next_page)
    }

    /// `true` for a page that is never handed out: the low guard band or the poison window.
    pub fn is_guard(page: u32) -> bool {
        page < GUARD_PAGES || page >= HIGH_GUARD_FIRST
    }

    /// Guest address of `host` if it lies inside an aliased region.
    pub fn translate(&self, host: u64) -> Option<u64> {
        self.translate_range(host, 1)
    }

    /// Guest address of `host` if a single aliased region covers `[host, host + len.max(1))`.
    ///
    /// Requiring the whole span to fit inside one region prevents a buffer/CBV view from
    /// reusing a smaller earlier region and spilling over its last 64 KiB guest page into an
    /// unrelated neighbouring region.
    pub fn translate_range(&self, host: u64, len: u64) -> Option<u64> {
        self.translate_range_with_remaining(host, len).map(|(g, _)| g)
    }

    fn push_sorted(&mut self, host_base: u64, len: u64, idx: usize) {
        let pos = self.sorted_by_host.partition_point(|&(b, _)| b <= host_base);
        self.sorted_by_host.insert(pos, (host_base, idx));
        if len > self.max_region_len {
            self.max_region_len = len;
        }
    }

    #[inline]
    fn covering_slice(&self, host: u64) -> &[(u64, usize)] {
        if self.max_region_len == 0 || self.sorted_by_host.is_empty() {
            return &[];
        }
        let lo_base = host.saturating_sub(self.max_region_len.saturating_sub(1));
        let lo = self.sorted_by_host.partition_point(|&(b, _)| b < lo_base);
        let hi = self.sorted_by_host.partition_point(|&(b, _)| b <= host);
        &self.sorted_by_host[lo..hi]
    }

    /// Visit every [`AliasRegion`] covering `host` (`O(log N + k)` via `sorted_by_host`).
    #[inline]
    fn walk_covering<'a>(&'a self, host: u64, mut f: impl FnMut(usize, &'a AliasRegion)) {
        for &(_, idx) in self.covering_slice(host) {
            let r = &self.regions[idx];
            if r.contains_host(host) {
                f(idx, r);
            }
        }
    }

    /// Like [`Self::translate_range`], returning `(guest_va, remaining_bytes_in_region)` from
    /// the single matched [`AliasRegion`]. Walks from the highest covering `host_base` down and
    /// returns the largest covering region within that nearest `host_base` group (matching
    /// placed-resource priority inside aliased heaps).
    pub fn translate_range_with_remaining(&self, host: u64, len: u64) -> Option<(u64, u64)> {
        let mut best: Option<&AliasRegion> = None;
        for &(_, idx) in self.covering_slice(host).iter().rev() {
            let r = &self.regions[idx];
            if let Some(b) = best
                && r.host_base < b.host_base
            {
                break;
            }
            if r.contains_host_range(host, len) && best.is_none_or(|b| r.len >= b.len) {
                best = Some(r);
            }
        }
        best.map(|r| {
            let off = host - r.host_base;
            (r.guest_base + off, r.len - off)
        })
    }

    /// Guest address and maximum remaining byte span from `host` across every [`AliasRegion`]
    /// covering `host`, so a small nested placed region inside a larger heap cannot over-clamp
    /// a vertex buffer below what the enclosing region backs.
    pub fn max_remaining_at(&self, host: u64) -> Option<(u64, u64)> {
        let mut best: Option<(u64, u64)> = None;
        self.walk_covering(host, |_, r| {
            let off = host - r.host_base;
            let rem = r.len - off;
            if best.is_none_or(|(_, b_rem)| rem >= b_rem) {
                best = Some((r.guest_base + off, rem));
            }
        });
        best
    }

    /// `true` when `[host, host + len)` lies entirely inside an already-aliased committed
    /// (non-virtual) region.
    pub fn is_known_committed_range(&self, host: u64, len: u64) -> bool {
        if host == 0 || len == 0 || host.checked_add(len).is_none() {
            return false;
        }
        let mut found = false;
        for &(_, idx) in self.covering_slice(host) {
            let r = &self.regions[idx];
            if !r.virtual_only && r.contains_host_range(host, len) {
                found = true;
                break;
            }
        }
        found
    }

    /// All committed guest pages (`>= GUARD_PAGES`) that alias the full 64 KiB host page
    /// `[host_page << 16, (host_page + 1) << 16)`. Used by physical-page-keyed `VramMirrorPool`
    /// mirroring so every guest alias of a mirrored page is redirected to the same VRAM slot.
    pub fn all_guest_pages_for_host_page(&self, host_page: u64) -> Vec<u32> {
        let Some(host_va) = host_page.checked_shl(GUEST_PAGE_SHIFT) else {
            return Vec::new();
        };
        if host_va == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.walk_covering(host_va, |_, r| {
            if !r.virtual_only && r.contains_host_range(host_va, GUEST_PAGE_SIZE) {
                let gva = r.guest_base + (host_va - r.host_base);
                let gp = (gva >> GUEST_PAGE_SHIFT) as u32;
                if gp >= GUARD_PAGES && gp < TABLE_PAGES && !out.contains(&gp) {
                    out.push(gp);
                }
            }
        });
        out
    }

    /// Most recently created [`AliasRegion`] covering `host` (equivalent to
    /// `self.regions().iter().rev().find(|r| r.contains_host(host))`, in `O(log N + k)`).
    pub fn latest_region_covering(&self, host: u64) -> Option<&AliasRegion> {
        let mut best: Option<(usize, &AliasRegion)> = None;
        self.walk_covering(host, |idx, r| {
            if best.is_none_or(|(b_idx, _)| idx > b_idx) {
                best = Some((idx, r));
            }
        });
        best.map(|(_, r)| r)
    }

    /// Alias `[host_base, host_base + len)` (a no-op returning the existing guest base if a
    /// single region already covers it) and return the guest address of `host_base`. `None` when
    /// the 4 GiB space is exhausted or the range is empty.
    pub fn alias(&mut self, host_base: u64, len: u64) -> Option<u64> {
        if len == 0 || host_base == 0 || host_base.checked_add(len).is_none() {
            return None;
        }
        if let Some(g) = self.translate_range(host_base, len) {
            return Some(g);
        }
        let pages_u64 = len.div_ceil(GUEST_PAGE_SIZE);
        if pages_u64 > HIGH_GUARD_FIRST as u64 {
            return None;
        }
        let pages = pages_u64 as u32;
        // Phase M7-V2 (ADR 0002): never place a low-space region (`len <= 2 GiB`) across the
        // `2 GiB` (`0x8000_0000`, `CHUNK_PAGES`) Sparse VA Chunk boundary.
        let start_page = if pages <= CHUNK_PAGES
            && self.next_page < CHUNK_PAGES
            && self.next_page.saturating_add(pages) > CHUNK_PAGES
        {
            CHUNK_PAGES
        } else {
            self.next_page
        };
        let end_page = start_page.checked_add(pages)?;
        if end_page > HIGH_GUARD_FIRST {
            return None;
        }
        // Hamlet's own host-visible mappings (page table, sink, markers ...) are never title
        // memory (m6 p3c §3.5.2).
        if let Some(o) = crate::own_ranges::refuse(host_base, len) {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                eprintln!("[hamlet-vk] alias refused: host {host_base:#x}+{len:#x} overlaps Hamlet mapping {} {:#x}+{:#x}", o.name, o.base, o.len);
            }
            return None;
        }
        let guest_base = (start_page as u64) << GUEST_PAGE_SHIFT;
        self.next_page = end_page;
        let idx = self.regions.len();
        self.by_host.entry(host_base).or_default().push(idx);
        let watched = self.regions.is_empty();
        self.regions.push(AliasRegion { guest_base, host_base, len, adopted: false, watched, virtual_only: false });
        self.push_sorted(host_base, len, idx);
        Some(guest_base)
    }

    /// Alias `[host_base, host_base + len)` preferring to round a non-64-KiB-aligned `host_base`
    /// (or non-64-KiB-multiple `len`) out to its enclosing committed 64 KiB host page(s) whenever
    /// safe (`host_window_importable` and disjoint from Hamlet's `own_ranges`), so multiple
    /// sub-64-KiB views inside the same committed 64 KiB host page automatically share one
    /// canonical **Physical Mirror Page** (ADR 0002). Falls back to [`Self::alias`] (which sparse
    /// sync backs with a dedicated 64 KiB zero-padded native slot) whenever rounding out is unsafe.
    pub fn alias_sharing_enclosing_page(&mut self, host_base: u64, len: u64) -> Option<u64> {
        self.alias_sharing_enclosing_page_ex(host_base, len, false, false)
    }

    /// Like [`Self::alias_sharing_enclosing_page`], preserving `adopted` and `allow_high` routing
    /// (`alias`, `alias_adopted`, or `alias_high_fallback`).
    pub fn alias_sharing_enclosing_page_ex(
        &mut self,
        host_base: u64,
        len: u64,
        adopted: bool,
        allow_high: bool,
    ) -> Option<u64> {
        if len == 0 || host_base == 0 || host_base.checked_add(len).is_none() {
            return None;
        }
        if let Some(g) = self.translate_range(host_base, len) {
            return Some(g);
        }
        let page_base = host_base & !(GUEST_PAGE_SIZE - 1);
        let end_aligned = host_base
            .checked_add(len)
            .and_then(|end| end.checked_next_multiple_of(GUEST_PAGE_SIZE));
        if let Some(end_aligned) = end_aligned {
            let aligned_len = end_aligned.saturating_sub(page_base);
            if (page_base != host_base || aligned_len != len)
                && aligned_len > 0
                && crate::own_ranges::overlap(page_base, aligned_len).is_none()
                && crate::host_mem::host_window_importable(page_base, aligned_len)
            {
                let g_base = if allow_high {
                    self.alias_high_fallback(page_base, aligned_len, adopted)
                } else if adopted {
                    self.alias_adopted(page_base, aligned_len)
                } else {
                    self.alias(page_base, aligned_len)
                };
                if let Some(g_base) = g_base {
                    return Some(g_base + (host_base - page_base));
                }
            }
        }
        if allow_high {
            self.alias_high_fallback(host_base, len, adopted)
        } else if adopted {
            self.alias_adopted(host_base, len)
        } else {
            self.alias(host_base, len)
        }
    }

    /// Pages still free in the high window.
    pub fn free_high_pages(&self) -> u32 {
        TABLE_PAGES.saturating_sub(self.next_high_page)
    }

    /// Give the reserved, GPU-only host range `[host_base, host_base + len)` a virtual region
    /// in the high window (a no-op returning the existing guest base if `host_base` already
    /// starts a virtual region of that length). `None` when the range is empty, not 64 KiB
    /// aligned, or the window is full.
    /// Read-only lookup of an existing virtual (high-window) alias region.
    pub fn lookup_virtual(&self, host_base: u64, len: u64) -> Option<u64> {
        if len == 0 || host_base == 0 || host_base % GUEST_PAGE_SIZE != 0 {
            return None;
        }
        self.by_host
            .get(&host_base)
            .into_iter()
            .flatten()
            .map(|&i| &self.regions[i])
            .find(|r| r.virtual_only && r.len == len)
            .map(|r| r.guest_base)
    }

    /// Give the reserved GPU-only host range `[host_base, host_base + len)` a virtual region in
    /// the guest high window (idempotent; returns `None` when the high window is full).
    pub fn alias_virtual(&mut self, host_base: u64, len: u64) -> Option<u64> {
        if len == 0 || host_base == 0 || host_base % GUEST_PAGE_SIZE != 0 {
            return None;
        }
        if let Some(g) = self.lookup_virtual(host_base, len) {
            return Some(g);
        }
        let pages = len.div_ceil(GUEST_PAGE_SIZE);
        if pages > self.free_high_pages() as u64 {
            return None;
        }
        let guest_base = (self.next_high_page as u64) << GUEST_PAGE_SHIFT;
        self.next_high_page += pages as u32;
        let idx = self.regions.len();
        self.by_host.entry(host_base).or_default().push(idx);
        self.regions.push(AliasRegion { guest_base, host_base, len, adopted: false, watched: false, virtual_only: true });
        self.push_sorted(host_base, len, idx);
        Some(guest_base)
    }

    /// The virtual region containing `host`, if any.
    pub fn virtual_region_of(&self, host: u64) -> Option<AliasRegion> {
        let mut best: Option<(usize, AliasRegion)> = None;
        self.walk_covering(host, |idx, r| {
            if r.virtual_only && best.is_none_or(|(b_idx, _)| idx < b_idx) {
                best = Some((idx, *r));
            }
        });
        best.map(|(_, r)| r)
    }

    /// [`Self::alias`] for adopted title memory: a region created by this call is marked
    /// [`AliasRegion::adopted`].
    pub fn alias_adopted(&mut self, host_base: u64, len: u64) -> Option<u64> {
        let n = self.regions.len();
        let g = self.alias(host_base, len)?;
        if self.regions.len() > n {
            self.regions[n].adopted = true;
        }
        Some(g)
    }

    /// Alias `[host_base, host_base + len)` in the low 4 GiB space first, falling back to the
    /// 60 GiB high window (`virtual_only = false`) when low space is exhausted. Safe for 64-bit
    /// BVH/AS addresses (`InstanceNode[+0x3C]` stores `guest_va >> 8` up to 1 TiB, and
    /// `VkPageTable` / `VramMirrorPool` cover all `TABLE_PAGES = 1 << 20` = 64 GiB).
    pub fn alias_high_fallback(&mut self, host_base: u64, len: u64, adopted: bool) -> Option<u64> {
        let low = if adopted { self.alias_adopted(host_base, len) } else { self.alias(host_base, len) };
        if low.is_some() {
            return low;
        }
        if len == 0 || host_base == 0 || host_base.checked_add(len).is_none() {
            return None;
        }
        let pages_u64 = len.div_ceil(GUEST_PAGE_SIZE);
        if pages_u64 > TABLE_PAGES as u64 {
            return None;
        }
        let pages = pages_u64 as u32;
        // Phase M7-V2 (ADR 0002): never place a non-virtual high-window region (`len <= 2 GiB`)
        // across a `2 GiB` (`CHUNK_PAGES`) Sparse VA Chunk boundary.
        let start_page = if pages <= CHUNK_PAGES {
            let off_in_chunk = self.next_high_page & (CHUNK_PAGES - 1);
            if off_in_chunk != 0 && off_in_chunk.saturating_add(pages) > CHUNK_PAGES {
                self.next_high_page.checked_add(CHUNK_PAGES - off_in_chunk)?
            } else {
                self.next_high_page
            }
        } else {
            self.next_high_page
        };
        let end_page = start_page.checked_add(pages)?;
        if end_page > TABLE_PAGES {
            return None;
        }
        if let Some(o) = crate::own_ranges::refuse(host_base, len) {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                eprintln!(
                    "[hamlet-vk] alias refused: host {host_base:#x}+{len:#x} overlaps Hamlet mapping {} {:#x}+{:#x}",
                    o.name, o.base, o.len
                );
            }
            return None;
        }
        let guest_base = (start_page as u64) << GUEST_PAGE_SHIFT;
        self.next_high_page = end_page;
        let idx = self.regions.len();
        self.by_host.entry(host_base).or_default().push(idx);
        self.regions.push(AliasRegion { guest_base, host_base, len, adopted, watched: false, virtual_only: false });
        self.push_sorted(host_base, len, idx);
        Some(guest_base)
    }
}

/// High bit of `cpu_alloc_id`: distinguishes GPU-command-ordered entries (`record_remaps` /
/// `record_direct_updates`, bit 31 = 1) from CPU-mapped entries (`set_pages`, bit 31 = 0) so the
/// two writer domains never share a `CONTIG_RUN` and `set_pages` never host-writes a page owned
/// by a GPU-ordered command-stream update.
const GPU_ORDERED_ALLOC_BIT: u32 = 1 << 31;

/// One binary-semaphore bridge slot on `vk.sparse_queue`:
/// - `in_sem`: `vkQueueSubmit2` (waits `frame_timeline`) -> `vkQueueBindSparse` (waits `in_sem`)
/// - `out_sem`: `vkQueueBindSparse` (signals `out_sem`) -> `vkQueueSubmit2` (signals `sparse_timeline`)
///
/// Bridging both timeline edges through empty `vkQueueSubmit2` calls on `vk.sparse_queue` keeps
/// 100% pure GPU-GPU async pipelining while ensuring both VVL SyncVal and AMDVLK WDDM track
/// cross-queue timeline dependencies faithfully with zero CPU stall.
struct SparseBridgeSlot {
    in_sem: vk::Semaphore,
    out_sem: vk::Semaphore,
    last_tl_sem: vk::Semaphore,
    last_tl_serial: u64,
}

/// The GPU page table (see the module docs). Must be dropped before the [`VkContext`] (and
/// before [`VramMirrorPool::destroy`] when hardware sparse VA is active).
pub struct VkPageTable {
    device: ash::Device,
    /// `true` when the `32 × 2 GiB` hardware **Sparse VA Chunk** array + 512-byte Dual
    /// **Chunk Table** (`chunk_base_rw[32]` + `chunk_base_ro[32]`) is active (ADR 0002); `false`
    /// for the legacy 8 MiB software 64 KiB page table.
    sparse_va: bool,
    /// `32 × 2 GiB` hardware **Sparse VA Chunk** buffers (`VK_NULL_HANDLE` in legacy mode).
    sparse_chunks: [vk::Buffer; SPARSE_CHUNK_COUNT],
    /// Parallel `32 × 2 GiB` read-only **Sparse VA Chunk** buffers whose unmapped/guard/poison
    /// pages stay permanently resident on `sparse_zero_slab_memory` (never written by shaders),
    /// enabling K$-cached GFX1101 scalar SMEM `s_load_*` with zero PRT faults.
    sparse_chunks_ro: [vk::Buffer; SPARSE_CHUNK_COUNT],
    /// Immutable 16 MiB all-zero `DEVICE_LOCAL` memory backing unmapped pages in `sparse_chunks_ro`.
    sparse_zero_slab_memory: vk::DeviceMemory,
    /// Ring of binary bridge semaphore pairs bracketing `vkQueueBindSparse` on `vk.sparse_queue`.
    sparse_bridge_sems: Vec<SparseBridgeSlot>,
    sparse_bridge_cursor: usize,
    /// `true` when `vk.queue_families.graphics_compute` also supports `SPARSE_BINDING`, allowing
    /// overwrite/unbind batches waiting on `frame_timeline` to serialize directly on the graphics
    /// WDDM context with zero CPU stall.
    graphics_qf_supports_sparse: bool,
    /// Immutable 48-bit device addresses of `sparse_chunks[0..32]` (`0` in legacy mode).
    sparse_chunk_bdas: [u64; SPARSE_CHUNK_COUNT],
    /// Immutable 48-bit device addresses of `sparse_chunks_ro[0..32]` (`0` in legacy mode).
    sparse_chunk_ro_bdas: [u64; SPARSE_CHUNK_COUNT],
    /// Persistently mapped 512-byte **Chunk Table** in ReBAR holding `sparse_chunk_bdas` followed
    /// by `sparse_chunk_ro_bdas`.
    chunk_table: vk::Buffer,
    chunk_table_memory: vk::DeviceMemory,
    chunk_table_bda: u64,
    /// CPU shadow of currently committed [`SparsePageTarget`] per guest page
    /// (`0..TABLE_PAGES`) in sparse mode for O(1) no-op deduplication (empty in legacy mode).
    sparse_bound: Vec<Option<SparsePageTarget>>,
    /// Number of currently bound 64 KiB guest pages in `sparse_bound`.
    sparse_bound_pages: u64,
    /// Chronological queue of pending `(guest_page, target_binding, is_cold)` sparse updates.
    /// Keeping required (`is_cold = false`) and cold (`is_cold = true`) entries in one ordered
    /// queue guarantees exact last-write-wins semantics when a guest page is retired and reused.
    pending_sparse_binds: Vec<(u32, Option<SparsePageTarget>, bool)>,
    /// Optional explicit burst-pacing budget override (used by tests without env mutation).
    sparse_bind_budget_override: Option<usize>,
    /// `true` once 3D gameplay has begun (`first_3d_frame.is_some()`), activating cold burst pacing.
    in_3d_gameplay: bool,
    /// Cumulative hardware sparse VA telemetry counters.
    sparse_stats: SparseVaStats,
    /// Observed high-window buffer/view 2 GiB **Sparse VA Chunk** crossings (atomic so `&self`
    /// direct buffer resolvers can increment it without `&mut self`).
    high_window_2gib_crossings: AtomicU64,
    table: vk::Buffer,
    table_memory: vk::DeviceMemory,
    entries: *mut u64,
    /// CPU-cached shadow of `entries` (base BDA | low `ENTRY_TAGS`, without upper `CONTIG_RUN`
    /// bits, so `entry()` never reads write-combined ReBAR VRAM and preserves raw BDA+tag API).
    cpu_entries: Vec<u64>,
    /// CPU-only backing allocation id per guest page (`0` = unmapped / null / guard page;
    /// bit 31 = 0 for CPU-mapped `set_pages` imports, bit 31 = 1 for GPU-ordered updates).
    /// Pages only merge into a `CONTIG_RUN` when `cpu_alloc_id` matches and BDAs are linear.
    cpu_alloc_id: Vec<u32>,
    /// Cached 6-bit `CONTIG_RUN` (`0..=63`) per guest page, encoded into GPU bits `[63:58]`.
    cpu_contig_runs: Vec<u8>,
    /// Monotonic non-zero CPU allocation id counter (`1..=0x7FFF_FFFF`, bit 31 always 0).
    next_cpu_alloc_id: u32,
    /// Monotonic non-zero GPU-ordered allocation id counter (`1..=0x7FFF_FFFF`, OR'd with
    /// [`GPU_ORDERED_ALLOC_BIT`] when stored).
    next_gpu_alloc_id: u32,
    table_bda: u64,
    table_rebar: bool,
    null_page: vk::Buffer,
    null_memory: vk::DeviceMemory,
    null_bda: u64,
    sink: vk::Buffer,
    sink_memory: vk::DeviceMemory,
    synced: usize,
    mapped_pages: u64,
    remapped_pages: u64,
    /// Remapped pages whose host source was in no import (they read the zero page).
    unresolved_remap_pages: u64,
    failures: Vec<String>,
    padded_regions: u64,
    /// Regions synced so far (trace diagnostics: guest -> host, m6 p3f).
    regions: Vec<AliasRegion>,
}

unsafe impl Send for VkPageTable {}

const TABLE_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

const SPARSE_CHUNK_FLAGS: vk::BufferCreateFlags = vk::BufferCreateFlags::from_raw(
    vk::BufferCreateFlags::SPARSE_BINDING.as_raw()
        | vk::BufferCreateFlags::SPARSE_RESIDENCY.as_raw()
        | vk::BufferCreateFlags::SPARSE_ALIASED.as_raw(),
);

const SPARSE_CHUNK_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
);

/// Largest `vkCmdUpdateBuffer` payload (bytes).
const MAX_UPDATE_BYTES: usize = 65536;

/// Page-table push-constant BDA parameters passed to [`crate::bvh_refit::BvhRefitPass`].
///
/// When hardware sparse VA is active, `pt_bda` points to the 512-byte Dual **Chunk Table**
/// (`chunk_base_rw[32]` at `+0`) and `null_bda == 0` / `sink_bda == 0` select **Chunk Table**
/// translation in `bvh_refit_*.comp`.
/// In legacy 8 MiB software PT mode, `pt_bda` is the 8 MiB table BDA and `null_bda`/`sink_bda`
/// are the non-zero null and write-sink page BDAs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhRefitPtParams {
    pub pt_bda: u64,
    pub null_bda: u64,
    pub sink_bda: u64,
}

impl VkPageTable {
    /// Construct a legacy 8 MiB software page table (no [`VramMirrorPool`] supplied, so hardware
    /// sparse VA cannot activate).
    pub fn new(vk: &VkContext) -> Result<Self> {
        Self::new_with_sparse_mode(vk, None, false)
    }

    /// Construct a [`VkPageTable`] respecting `HAMLET_SPARSE_VA`, device sparse VA capabilities,
    /// and `mirror.is_enabled()` (falling back cleanly to the legacy 8 MiB software page table
    /// whenever the canonical [`VkContext::resolve_sparse_va_mode`] predicate returns `false`).
    pub fn new_with_mirror(vk: &VkContext, mirror: &VramMirrorPool) -> Result<Self> {
        let active = vk.resolve_sparse_va_mode(crate::sparse_va_enabled(), mirror.is_enabled());
        Self::new_with_sparse_mode(vk, Some(mirror), active)
    }

    /// Construct a [`VkPageTable`] with an explicit `request_sparse` mode selector (for
    /// deterministic testing without process-wide env mutation). Falls back cleanly to the legacy
    /// 8 MiB software page table if `!vk.caps.has_sparse_va`, `!mirror.is_enabled()`, or if
    /// sparse chunk creation fails alignment or memory-type compatibility verification.
    pub fn new_with_sparse_mode(
        vk: &VkContext,
        mirror: Option<&VramMirrorPool>,
        request_sparse: bool,
    ) -> Result<Self> {
        let mut me = Self {
            device: vk.device.clone(),
            sparse_va: false,
            sparse_chunks: [vk::Buffer::null(); SPARSE_CHUNK_COUNT],
            sparse_chunks_ro: [vk::Buffer::null(); SPARSE_CHUNK_COUNT],
            sparse_zero_slab_memory: vk::DeviceMemory::null(),
            sparse_bridge_sems: Vec::new(),
            sparse_bridge_cursor: 0,
            graphics_qf_supports_sparse: false,
            sparse_chunk_bdas: [0u64; SPARSE_CHUNK_COUNT],
            sparse_chunk_ro_bdas: [0u64; SPARSE_CHUNK_COUNT],
            chunk_table: vk::Buffer::null(),
            chunk_table_memory: vk::DeviceMemory::null(),
            chunk_table_bda: 0,
            sparse_bound: Vec::new(),
            sparse_bound_pages: 0,
            pending_sparse_binds: Vec::new(),
            sparse_bind_budget_override: None,
            in_3d_gameplay: false,
            sparse_stats: SparseVaStats::default(),
            high_window_2gib_crossings: AtomicU64::new(0),
            table: vk::Buffer::null(),
            table_memory: vk::DeviceMemory::null(),
            entries: std::ptr::null_mut(),
            cpu_entries: Vec::new(),
            cpu_alloc_id: Vec::new(),
            cpu_contig_runs: Vec::new(),
            next_cpu_alloc_id: 1,
            next_gpu_alloc_id: 1,
            table_bda: 0,
            table_rebar: false,
            null_page: vk::Buffer::null(),
            null_memory: vk::DeviceMemory::null(),
            null_bda: 0,
            sink: vk::Buffer::null(),
            sink_memory: vk::DeviceMemory::null(),
            synced: 0,
            mapped_pages: 0,
            remapped_pages: 0,
            unresolved_remap_pages: 0,
            failures: Vec::new(),
            padded_regions: 0,
            regions: Vec::new(),
        };

        if request_sparse && me.try_init_sparse(vk, mirror)? {
            return Ok(me);
        }

        // Legacy 8 MiB software 64 KiB page table (`HAMLET_SPARSE_VA=0` or fallback).
        me.cpu_entries = vec![0; TABLE_PAGES as usize];
        me.cpu_alloc_id = vec![0; TABLE_PAGES as usize];
        me.cpu_contig_runs = vec![0; TABLE_PAGES as usize];
        let (b, m, p, rebar) = me.rebar_buffer(vk, TABLE_ENTRIES as u64 * 8, "hamlet.page_table")?;
        me.table = b;
        me.table_memory = m;
        me.entries = p.cast();
        me.table_bda = me.bda(me.table);
        me.table_rebar = rebar;
        let (b, m, p, _) = me.rebar_buffer(vk, NULL_PAGE_BYTES, "hamlet.page_table.null_page")?;
        me.null_page = b;
        me.null_memory = m;
        unsafe { std::ptr::write_bytes(p, 0, NULL_PAGE_BYTES as usize) };
        me.null_bda = me.bda(me.null_page);
        assert_eq!(me.null_bda >> 48, 0, "VkPageTable null_bda exceeds 48 bits: {:#x}", me.null_bda);
        let (b, m, p, _) = me.rebar_buffer(vk, NULL_PAGE_BYTES, "hamlet.page_table.write_sink")?;
        me.sink = b;
        me.sink_memory = m;
        unsafe { std::ptr::write_bytes(p, 0, NULL_PAGE_BYTES as usize) };
        let sink_bda = me.bda(me.sink);
        assert_eq!(sink_bda >> 48, 0, "VkPageTable sink_bda exceeds 48 bits: {:#x}", sink_bda);
        me.cpu_entries.fill(me.null_bda);
        for i in 0..TABLE_PAGES as usize {
            unsafe { me.entries.add(i).write(me.null_bda) };
        }
        unsafe {
            me.entries.add(SINK_ENTRY as usize).write(sink_bda);
            me.entries.add(NULL_ENTRY as usize).write(me.null_bda);
        }
        eprintln!(
            "[hamlet-vk] VkPageTable: mode=legacy-pt rebar={} ({} MiB table + null/sink)",
            me.table_rebar,
            (TABLE_ENTRIES as u64 * 8) >> 20
        );
        Ok(me)
    }

    /// Attempt to initialize the `32 × 2 GiB` hardware **Sparse VA Chunk** array (RW + RO) and
    /// 512-byte Dual **Chunk Table** in ReBAR. Returns `Ok(true)` on success, or cleans up any
    /// partial resources and returns `Ok(false)` to fall back cleanly to the legacy 8 MiB software
    /// page table.
    fn try_init_sparse(
        &mut self,
        vk: &VkContext,
        mirror: Option<&VramMirrorPool>,
    ) -> Result<bool> {
        let Some(pool) = mirror else {
            return Ok(false);
        };
        if !vk.sparse_va_can_activate(true, pool.is_enabled()) {
            return Ok(false);
        }
        let (Some(rebar_mt), Some(spill_mt)) = (pool.rebar_memory_type(), pool.spill_memory_type()) else {
            eprintln!("[hamlet-vk] VkPageTable: sparse VA fallback (missing ReBAR or Spill Slab memory type)");
            return Ok(false);
        };
        let mut req_mask = (1u32 << rebar_mt) | (1u32 << spill_mt);
        if let Some(rebar_slab_mt) = crate::host_mem::RebarSlabPool::detect_memory_type(vk) {
            req_mask |= 1u32 << rebar_slab_mt;
        }
        let d = &self.device;
        let buf_info = vk::BufferCreateInfo::default()
            .flags(SPARSE_CHUNK_FLAGS)
            .size(SPARSE_CHUNK_BYTES)
            .usage(SPARSE_CHUNK_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let mut chunks = [vk::Buffer::null(); SPARSE_CHUNK_COUNT];
        let mut bdas = [0u64; SPARSE_CHUNK_COUNT];
        let mut chunks_ro = [vk::Buffer::null(); SPARSE_CHUNK_COUNT];
        let mut ro_bdas = [0u64; SPARSE_CHUNK_COUNT];
        let cleanup_all = |chunks: &mut [vk::Buffer; SPARSE_CHUNK_COUNT],
                           chunks_ro: &mut [vk::Buffer; SPARSE_CHUNK_COUNT],
                           zero_mem: &mut vk::DeviceMemory| {
            for buf in chunks.iter_mut().chain(chunks_ro.iter_mut()) {
                if *buf != vk::Buffer::null() {
                    unsafe { d.destroy_buffer(*buf, None) };
                    *buf = vk::Buffer::null();
                }
            }
            if *zero_mem != vk::DeviceMemory::null() {
                unsafe { d.free_memory(*zero_mem, None) };
                *zero_mem = vk::DeviceMemory::null();
            }
        };
        let mut zero_slab_mem = vk::DeviceMemory::null();

        for i in 0..SPARSE_CHUNK_COUNT {
            let buf = match unsafe { d.create_buffer(&buf_info, None) } {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("[hamlet-vk] VkPageTable: sparse chunk[{i}] creation failed ({err:?}); falling back to legacy PT");
                    cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                    return Ok(false);
                }
            };
            chunks[i] = buf;
            let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
            if reqs.alignment != GUEST_PAGE_SIZE || (reqs.memory_type_bits & req_mask) != req_mask {
                eprintln!(
                    "[hamlet-vk] VkPageTable: sparse chunk[{i}] incompatible (align={}, mem_type_bits={:#x}, need={:#x}); falling back to legacy PT",
                    reqs.alignment, reqs.memory_type_bits, req_mask
                );
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
            let bda = self.bda(buf);
            if bda == 0 || (bda >> 48) != 0 {
                eprintln!(
                    "[hamlet-vk] VkPageTable: sparse chunk[{i}] BDA {bda:#x} invalid or >48 bits; falling back to legacy PT"
                );
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
            vk.set_object_name(buf, &format!("hamlet.sparse_va.chunk[{i}]"));
            bdas[i] = bda;

            let ro_buf = match unsafe { d.create_buffer(&buf_info, None) } {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("[hamlet-vk] VkPageTable: sparse RO chunk[{i}] creation failed ({err:?}); falling back to legacy PT");
                    cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                    return Ok(false);
                }
            };
            chunks_ro[i] = ro_buf;
            let ro_reqs = unsafe { d.get_buffer_memory_requirements(ro_buf) };
            if ro_reqs.alignment != GUEST_PAGE_SIZE || (ro_reqs.memory_type_bits & req_mask) != req_mask {
                eprintln!(
                    "[hamlet-vk] VkPageTable: sparse RO chunk[{i}] incompatible (align={}, mem_type_bits={:#x}, need={:#x}); falling back to legacy PT",
                    ro_reqs.alignment, ro_reqs.memory_type_bits, req_mask
                );
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
            let ro_bda = self.bda(ro_buf);
            if ro_bda == 0 || (ro_bda >> 48) != 0 {
                eprintln!(
                    "[hamlet-vk] VkPageTable: sparse RO chunk[{i}] BDA {ro_bda:#x} invalid or >48 bits; falling back to legacy PT"
                );
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
            vk.set_object_name(ro_buf, &format!("hamlet.sparse_va.chunk_ro[{i}]"));
            ro_bdas[i] = ro_bda;
        }

        // Allocate and zero the immutable 16 MiB `DEVICE_LOCAL` Zero Slab (on ReBAR `rebar_mt`
        // so CPU zero-init needs zero command-buffer submission, then immediately unmapped).
        let zero_alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(SPARSE_RO_ZERO_SLAB_BYTES)
            .memory_type_index(rebar_mt);
        zero_slab_mem = match unsafe { d.allocate_memory(&zero_alloc_info, None) } {
            Ok(m) => m,
            Err(err) => {
                eprintln!("[hamlet-vk] VkPageTable: 16 MiB RO zero slab alloc failed ({err:?}); falling back to legacy PT");
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
        };
        vk.set_object_name(zero_slab_mem, "hamlet.sparse_va.ro_zero_slab");
        match unsafe { d.map_memory(zero_slab_mem, 0, SPARSE_RO_ZERO_SLAB_BYTES, vk::MemoryMapFlags::empty()) } {
            Ok(ptr) => {
                // SAFETY: `ptr` is mapped for `SPARSE_RO_ZERO_SLAB_BYTES` and exclusively owned here.
                unsafe {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, SPARSE_RO_ZERO_SLAB_BYTES as usize);
                    d.unmap_memory(zero_slab_mem);
                }
            }
            Err(err) => {
                eprintln!("[hamlet-vk] VkPageTable: 16 MiB RO zero slab map failed ({err:?}); falling back to legacy PT");
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
        }

        // Pre-bind every 16 MiB tile of all 32 × 2 GiB RO chunks to `zero_slab_mem` once at init
        // so 100% of the 64 GiB RO sparse address space is permanently hardware-resident.
        let tiles_per_chunk = (SPARSE_CHUNK_BYTES / SPARSE_RO_ZERO_SLAB_BYTES) as usize;
        let zero_tile_binds: Vec<vk::SparseMemoryBind> = (0..tiles_per_chunk)
            .map(|t| vk::SparseMemoryBind {
                resource_offset: (t as u64) * SPARSE_RO_ZERO_SLAB_BYTES,
                size: SPARSE_RO_ZERO_SLAB_BYTES,
                memory: zero_slab_mem,
                memory_offset: 0,
                flags: vk::SparseMemoryBindFlags::empty(),
            })
            .collect();
        let ro_init_buf_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> = chunks_ro
            .iter()
            .map(|&buf| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(buf)
                    .binds(&zero_tile_binds)
            })
            .collect();
        let init_bind_info = [vk::BindSparseInfo::default().buffer_binds(&ro_init_buf_binds)];
        let init_fence = match unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[hamlet-vk] VkPageTable: RO zero-bind fence creation failed ({err:?}); falling back to legacy PT");
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
        };
        let init_bind_res = {
            let q = vk.sparse_queue.lock().unwrap_or_else(|p| p.into_inner());
            unsafe { d.queue_bind_sparse(*q, &init_bind_info, init_fence) }
        };
        let init_wait_res = init_bind_res.and_then(|()| {
            unsafe { d.wait_for_fences(&[init_fence], true, 10_000_000_000) }
        });
        if let Err(err) = init_wait_res {
            // Drain the device before destroying the fence, sparse buffers, or Zero Slab so an
            // in-flight sparse bind can never reference freed Vulkan objects after a timeout.
            let _ = unsafe { d.device_wait_idle() };
            unsafe { d.destroy_fence(init_fence, None) };
            eprintln!("[hamlet-vk] VkPageTable: initial RO zero-slab bind failed ({err:?}); falling back to legacy PT");
            cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
            return Ok(false);
        }
        unsafe { d.destroy_fence(init_fence, None) };

        let (ct_buf, ct_mem, ct_ptr, ct_rebar) =
            match self.rebar_buffer(vk, CHUNK_TABLE_BYTES, "hamlet.sparse_va.chunk_table") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("[hamlet-vk] VkPageTable: 512B Chunk Table allocation failed ({err:#}); falling back to legacy PT");
                    cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                    return Ok(false);
                }
            };
        let ct_bda = self.bda(ct_buf);
        if ct_bda == 0 || (ct_bda >> 48) != 0 {
            eprintln!("[hamlet-vk] VkPageTable: 512B Chunk Table BDA {ct_bda:#x} invalid; falling back to legacy PT");
            unsafe {
                d.destroy_buffer(ct_buf, None);
                crate::own_ranges::free(d, ct_mem);
            }
            cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
            return Ok(false);
        }
        let dst_u64 = ct_ptr.cast::<u64>();
        for (i, &chunk_bda) in bdas.iter().enumerate() {
            // SAFETY: `ct_ptr` is persistently mapped for `CHUNK_TABLE_BYTES == 64 * 8` bytes.
            unsafe { dst_u64.add(i).write(chunk_bda) };
        }
        for (i, &ro_bda) in ro_bdas.iter().enumerate() {
            // SAFETY: `ct_ptr` is persistently mapped for `CHUNK_TABLE_BYTES == 64 * 8` bytes.
            unsafe { dst_u64.add(SPARSE_CHUNK_COUNT + i).write(ro_bda) };
        }

        let qf_props =
            unsafe { vk.instance.get_physical_device_queue_family_properties(vk.physical_device) };
        let graphics_qf_supports_sparse = qf_props
            .get(vk.queue_families.graphics_compute as usize)
            .is_some_and(|p| p.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
        let sparse_qf_supports_submit2 = qf_props
            .get(vk.queue_families.sparse_bind as usize)
            .is_some_and(|p| {
                p.queue_flags.intersects(
                    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                )
            });
        let mut bridge_sems: Vec<SparseBridgeSlot> = Vec::new();
        if sparse_qf_supports_submit2 {
            bridge_sems.reserve(16);
            let mut bridge_err: Option<vk::Result> = None;
            for i in 0..16 {
                let in_sem = match unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) } {
                    Ok(s) => s,
                    Err(e) => {
                        bridge_err = Some(e);
                        break;
                    }
                };
                let out_sem = match unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) } {
                    Ok(s) => s,
                    Err(e) => {
                        unsafe { d.destroy_semaphore(in_sem, None) };
                        bridge_err = Some(e);
                        break;
                    }
                };
                vk.set_object_name(in_sem, &format!("hamlet.sparse_va.bridge_in[{i}]"));
                vk.set_object_name(out_sem, &format!("hamlet.sparse_va.bridge_out[{i}]"));
                bridge_sems.push(SparseBridgeSlot {
                    in_sem,
                    out_sem,
                    last_tl_sem: vk::Semaphore::null(),
                    last_tl_serial: 0,
                });
            }
            if let Some(err) = bridge_err {
                eprintln!(
                    "[hamlet-vk] VkPageTable: sparse bridge semaphore creation failed ({err:?}); falling back to legacy PT"
                );
                unsafe {
                    for slot in bridge_sems.drain(..) {
                        d.destroy_semaphore(slot.in_sem, None);
                        d.destroy_semaphore(slot.out_sem, None);
                    }
                    d.destroy_buffer(ct_buf, None);
                    crate::own_ranges::free(d, ct_mem);
                }
                cleanup_all(&mut chunks, &mut chunks_ro, &mut zero_slab_mem);
                return Ok(false);
            }
        }

        self.sparse_va = true;
        self.sparse_chunks = chunks;
        self.sparse_chunks_ro = chunks_ro;
        self.sparse_zero_slab_memory = zero_slab_mem;
        self.sparse_bridge_sems = bridge_sems;
        self.sparse_bridge_cursor = 0;
        self.graphics_qf_supports_sparse = graphics_qf_supports_sparse;
        self.sparse_chunk_bdas = bdas;
        self.sparse_chunk_ro_bdas = ro_bdas;
        self.chunk_table = ct_buf;
        self.chunk_table_memory = ct_mem;
        self.chunk_table_bda = ct_bda;
        self.table_rebar = ct_rebar;
        self.sparse_bound = vec![None; TABLE_PAGES as usize];
        self.sparse_bound_pages = 0;
        pool.set_sparse_va_enabled(true);
        eprintln!(
            "[hamlet-vk] VkPageTable: mode=sparse (32x2GiB RW+RO chunks + 16MiB zero_slab + 512B chunk_table rebar={} bda={:#x}, align=64KiB, rebar_mt={}, spill_mt={})",
            ct_rebar, ct_bda, rebar_mt, spill_mt
        );
        Ok(true)
    }

    fn rebar_buffer(&self, vk: &VkContext, size: u64, name: &'static str) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8, bool)> {
        let d = &self.device;
        let info = vk::BufferCreateInfo::default().size(size).usage(TABLE_USAGE).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&info, None) }.context("vkCreateBuffer (page table)")?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let (memory, rebar) = match rebar_or_host_alloc(vk, d, reqs, true) {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| crate::own_ranges::map(d, memory, reqs.size, name))
        };
        match mapped {
            Ok(p) => {
                vk.set_object_name(buffer, name);
                Ok((buffer, memory, p.cast(), rebar))
            }
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                bail!("page table buffer bind/map failed: {e}")
            }
        }
    }

    /// `Some` when `addr` lies in the table, null/sink page, 512-byte Dual **Chunk Table**, or one
    /// of the `32 × 2 GiB` RW or RO **Sparse VA Chunk**s.
    pub fn describe_device_address(&self, addr: u64) -> Option<String> {
        if self.sparse_va {
            if self.chunk_table != vk::Buffer::null()
                && addr >= self.chunk_table_bda
                && addr < self.chunk_table_bda + CHUNK_TABLE_BYTES
            {
                return Some(format!(
                    "sparse chunk table bda 0x{:x}+0x{:x}",
                    self.chunk_table_bda, CHUNK_TABLE_BYTES
                ));
            }
            for (i, &base) in self.sparse_chunk_bdas.iter().enumerate() {
                if base != 0 && addr >= base && addr < base + SPARSE_CHUNK_BYTES {
                    return Some(format!(
                        "sparse va chunk_rw[{i}] bda 0x{base:x}+0x{:x}",
                        SPARSE_CHUNK_BYTES
                    ));
                }
            }
            for (i, &base) in self.sparse_chunk_ro_bdas.iter().enumerate() {
                if base != 0 && addr >= base && addr < base + SPARSE_CHUNK_BYTES {
                    return Some(format!(
                        "sparse va chunk_ro[{i}] bda 0x{base:x}+0x{:x}",
                        SPARSE_CHUNK_BYTES
                    ));
                }
            }
            return None;
        }
        for (b, len, name) in [
            (self.table, TABLE_ENTRIES as u64 * 8, "page table"),
            (self.null_page, NULL_PAGE_BYTES, "null page"),
            (self.sink, NULL_PAGE_BYTES, "write sink"),
        ] {
            if b == vk::Buffer::null() {
                continue;
            }
            let base = self.bda(b);
            if addr >= base && addr < base + len {
                return Some(format!("{name} bda 0x{base:x}+0x{len:x}"));
            }
        }
        None
    }

    fn bda(&self, b: vk::Buffer) -> u64 {
        unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) }
    }

    /// `true` when the `32 × 2 GiB` hardware **Sparse VA Chunk** array and 512-byte Dual
    /// **Chunk Table** are active (ADR 0002).
    pub fn is_sparse(&self) -> bool {
        self.sparse_va
    }

    /// Device address of the table (`AbiPushConstants::page_table_bda`): returns the 512-byte Dual
    /// **Chunk Table** BDA in sparse mode, or the legacy 8 MiB software page table BDA otherwise.
    pub fn table_bda(&self) -> u64 {
        if self.sparse_va { self.chunk_table_bda } else { self.table_bda }
    }

    /// Push-constant page-table parameters for [`crate::bvh_refit::BvhRefitPass`]: returns
    /// `{ pt_bda: chunk_table_bda, null_bda: 0, sink_bda: 0 }` when hardware sparse VA is active
    /// (**Chunk Table** mode) and `{ pt_bda: table_bda, null_bda, sink_bda }` in legacy 8 MiB PT mode.
    pub fn bvh_refit_params(&self) -> BvhRefitPtParams {
        if self.sparse_va {
            BvhRefitPtParams { pt_bda: self.chunk_table_bda, null_bda: 0, sink_bda: 0 }
        } else {
            BvhRefitPtParams {
                pt_bda: self.table_bda,
                null_bda: self.null_bda,
                sink_bda: self.sink_page_bda(),
            }
        }
    }

    /// Handle of **Sparse VA Chunk** `chunk_idx` (`0..32`), or `None` in legacy mode.
    pub fn sparse_chunk_buffer(&self, chunk_idx: usize) -> Option<vk::Buffer> {
        if self.sparse_va && chunk_idx < SPARSE_CHUNK_COUNT {
            Some(self.sparse_chunks[chunk_idx])
        } else {
            None
        }
    }

    /// Immutable 48-bit BDA of **Sparse VA Chunk** `chunk_idx` (`0..32`), or `None` in legacy mode.
    pub fn sparse_chunk_bda(&self, chunk_idx: usize) -> Option<u64> {
        if self.sparse_va && chunk_idx < SPARSE_CHUNK_COUNT {
            Some(self.sparse_chunk_bdas[chunk_idx])
        } else {
            None
        }
    }

    /// All 32 immutable 48-bit **Sparse VA Chunk** BDAs, or `None` in legacy mode.
    pub fn sparse_chunk_bdas(&self) -> Option<&[u64; SPARSE_CHUNK_COUNT]> {
        self.sparse_va.then_some(&self.sparse_chunk_bdas)
    }

    /// Current CPU-shadow committed sparse binding for `guest_page`, or `None` if unbound / guard
    /// / legacy mode.
    pub fn sparse_bound_binding(&self, guest_page: u32) -> Option<SparsePageTarget> {
        if !self.sparse_va || is_sparse_unmappable_guard(guest_page) {
            return None;
        }
        self.sparse_bound[guest_page as usize]
    }

    /// Total number of currently bound 64 KiB guest pages in the **Sparse VA Chunk** array.
    pub fn sparse_bound_page_count(&self) -> u64 {
        self.sparse_bound_pages
    }

    /// Snapshot of [`SparseVaStats`] (including live bound/unbound page counts, 2 GiB crossing
    /// count, and padded sub-64-KiB slot count from `mirror` when provided).
    pub fn sparse_va_stats(&self, mirror: Option<&VramMirrorPool>) -> SparseVaStats {
        let mut s = self.sparse_stats;
        s.sparse_active = self.sparse_va;
        if self.sparse_va {
            s.bound_pages = self.sparse_bound_pages;
            s.unbound_pages = (TABLE_PAGES as u64).saturating_sub(self.sparse_bound_pages);
        } else {
            s.bound_pages = 0;
            s.unbound_pages = 0;
        }
        s.high_window_2gib_crossings = self.high_window_2gib_crossings.load(Ordering::Relaxed);
        s.sub_64k_padded_slots = mirror.map_or(self.padded_regions, |m| m.padded_host_view_count() as u64);
        s
    }

    /// Non-blocking `try_read` variant of [`Self::sparse_va_stats`] safe for crash/VEH logs.
    pub fn try_sparse_va_stats(&self, mirror: Option<&VramMirrorPool>) -> SparseVaStats {
        let mut s = self.sparse_stats;
        s.sparse_active = self.sparse_va;
        if self.sparse_va {
            s.bound_pages = self.sparse_bound_pages;
            s.unbound_pages = (TABLE_PAGES as u64).saturating_sub(self.sparse_bound_pages);
        } else {
            s.bound_pages = 0;
            s.unbound_pages = 0;
        }
        s.high_window_2gib_crossings = self.high_window_2gib_crossings.load(Ordering::Relaxed);
        s.sub_64k_padded_slots = mirror
            .and_then(|m| m.try_padded_host_view_count())
            .map_or(self.padded_regions, |n| n as u64);
        s
    }

    /// Record an observed high-window 2 GiB **Sparse VA Chunk** boundary crossing.
    pub fn note_high_window_2gib_crossing(&self) {
        self.high_window_2gib_crossings.fetch_add(1, Ordering::Relaxed);
    }

    /// Set an explicit per-frame cold sparse bind budget override (`Some(0)` = unlimited,
    /// `None` = read `HAMLET_SPARSE_BIND_BUDGET`). Used by tests without env mutation.
    pub fn set_sparse_bind_budget(&mut self, budget: Option<usize>) {
        self.sparse_bind_budget_override = budget;
    }

    /// Notify the sparse scheduler whether 3D gameplay is active (enables
    /// `HAMLET_SPARSE_BIND_BUDGET` pacing for cold/unreferenced binds; pre-3D loading is unlimited).
    pub fn set_3d_active(&mut self, active: bool) {
        self.in_3d_gameplay = active;
    }

    /// Number of currently deferred cold/unreferenced sparse page updates awaiting later frames.
    pub fn pending_cold_sparse_bind_count(&self) -> usize {
        self.pending_sparse_binds.iter().filter(|e| e.2).count()
    }

    fn effective_sparse_bind_budget(&self) -> usize {
        if !self.in_3d_gameplay {
            return usize::MAX;
        }
        let raw = self
            .sparse_bind_budget_override
            .unwrap_or_else(sparse_bind_budget_from_env);
        if raw == 0 { usize::MAX } else { raw }
    }

    /// Queue a required 64 KiB sparse bind (`Some(SparsePageTarget)`) or unbind (`None`) for
    /// `guest_page`. Guard/poison/OOB pages and unaligned offsets are rejected; when no earlier
    /// pending update exists, updates matching `sparse_bound[guest_page]` are skipped in O(1).
    pub fn queue_sparse_bind(&mut self, guest_page: u32, target: Option<SparsePageTarget>) -> bool {
        if !self.sparse_va || is_sparse_unmappable_guard(guest_page) || !sparse_target_valid(target) {
            return false;
        }
        if self.pending_sparse_binds.is_empty() && self.sparse_bound[guest_page as usize] == target {
            return false;
        }
        self.pending_sparse_binds.push((guest_page, target, false));
        true
    }

    /// Queue a cold/speculative 64 KiB sparse bind for `guest_page`, subject to
    /// `HAMLET_SPARSE_BIND_BUDGET` pacing during 3D gameplay unless referenced by a frame command.
    pub fn queue_cold_sparse_bind(&mut self, guest_page: u32, target: Option<SparsePageTarget>) -> bool {
        if !self.sparse_va || is_sparse_unmappable_guard(guest_page) || !sparse_target_valid(target) {
            return false;
        }
        if self.pending_sparse_binds.is_empty() && self.sparse_bound[guest_page as usize] == target {
            return false;
        }
        self.pending_sparse_binds.push((guest_page, target, true));
        true
    }

    /// Queue a batch of [`SparseBindUpdate`] entries drained from [`VramMirrorPool`].
    pub fn queue_sparse_updates(&mut self, updates: &[SparseBindUpdate]) -> usize {
        let mut queued = 0usize;
        for u in updates {
            let target = u.binding.map(SparsePageTarget::from);
            if self.queue_sparse_bind(u.guest_page, target) {
                queued += 1;
            }
        }
        queued
    }

    /// Drain all queued sparse bind updates without submitting.
    pub fn take_pending_sparse_binds(&mut self) -> Vec<(u32, Option<SparsePageTarget>)> {
        std::mem::take(&mut self.pending_sparse_binds)
            .into_iter()
            .map(|(gp, target, _)| (gp, target))
            .collect()
    }

    /// Promote queued `(raw_host_page, explicit_buffer)` pages into native ReBAR / **Spill Slab**
    /// backing in hardware sparse VA mode (populating from **Host Shadow** without external host
    /// imports and queuing any resulting sparse bind updates).
    pub fn promote_mirror_pages_sparse(&mut self, pending: &[(u64, bool)], mirror: &VramMirrorPool) {
        self.promote_mirror_pages_sparse_with_importer(pending, mirror, None);
    }

    /// Like [`Self::promote_mirror_pages_sparse`], binding borrowed native [`crate::RebarSlabPool`]
    /// pages directly via `importer` without copying them into [`VramMirrorPool`].
    pub fn promote_mirror_pages_sparse_with_importer(
        &mut self,
        pending: &[(u64, bool)],
        mirror: &VramMirrorPool,
        importer: Option<&HostMemoryImporter>,
    ) {
        if !self.sparse_va || pending.is_empty() || !mirror.is_enabled() {
            return;
        }
        let mut direct_binds: Vec<(u32, Option<SparsePageTarget>)> = Vec::new();
        for &(raw_hp, explicit_buffer) in pending {
            let host_va = raw_hp << GUEST_PAGE_SHIFT;
            if host_va == 0 {
                continue;
            }
            let gpages = self.synced_guest_pages_for_host_page(raw_hp);
            if let Some((mem, off)) = importer.and_then(|imp| imp.lookup_native_rebar_page(host_va)) {
                let target = Some(SparsePageTarget::new(mem, off));
                for gp in gpages {
                    mirror.detach_guest_pages_sync(gp, 1);
                    direct_binds.push((gp, target));
                }
                continue;
            }
            let canon_va = mirror.canonical_key(raw_hp).0 << GUEST_PAGE_SHIFT;
            if let Some(b) = mirror.ensure_native_backing_for_page(
                raw_hp,
                &gpages,
                explicit_buffer,
                &|dst| (canon_va != 0 && try_read_host_bytes(canon_va, dst)) || try_read_host_bytes(host_va, dst),
            ) {
                let target = Some(SparsePageTarget::from(b));
                for gp in gpages {
                    direct_binds.push((gp, target));
                }
            }
        }
        // Drain mirror-generated side effects (e.g. `detach_guest_pages_sync` unbinds and LRU
        // eviction rebinds) BEFORE queueing authoritative `direct_binds` so a detached guest
        // page's `None` unbind never overwrites its zero-copy `RebarSlabPool` binding.
        let extra = mirror.take_pending_sparse_binds();
        if !extra.is_empty() {
            self.queue_sparse_updates(&extra);
        }
        for (gp, target) in direct_binds {
            self.queue_sparse_bind(gp, target);
        }
    }

    /// Apply committed `effective_updates` from `batch` to CPU shadow `sparse_bound` and counters.
    fn record_committed_sparse_batch(&mut self, batch: &CoalescedSparseBatch, is_mid_frame_split: bool, cpu_us: u64) {
        for &(gp, target) in &batch.effective_updates {
            let slot = &mut self.sparse_bound[gp as usize];
            match (*slot, target) {
                (None, Some(_)) => self.sparse_bound_pages += 1,
                (Some(_), None) => self.sparse_bound_pages = self.sparse_bound_pages.saturating_sub(1),
                _ => {}
            }
            *slot = target;
        }
        if is_mid_frame_split {
            self.sparse_stats.bind_batches_mid_frame_split += 1;
        } else {
            self.sparse_stats.bind_batches_pre_frame += 1;
        }
        self.sparse_stats.coalesced_bind_entries += batch.bind_entries as u64;
        self.sparse_stats.coalesced_raw_pages += batch.effective_updates.len() as u64;
        self.sparse_stats.last_bind_cpu_us = cpu_us;
        self.sparse_stats.total_bind_cpu_us += cpu_us;
    }

    /// Submit one [`CoalescedSparseBatch`] in a single `vkQueueBindSparse` call on
    /// `vk.sparse_queue`, with optional timeline semaphore wait/signal and optional completion
    /// fence, updating `sparse_bound` and [`SparseVaStats`] on success.
    ///
    /// Returns the number of effective 64 KiB pages submitted (`0` if `batch.is_empty()`).
    pub fn submit_coalesced_sparse_batch(
        &mut self,
        vk: &VkContext,
        batch: &CoalescedSparseBatch,
        wait_timeline: Option<(vk::Semaphore, u64)>,
        signal_timeline: Option<(vk::Semaphore, u64)>,
        fence: vk::Fence,
        is_mid_frame_split: bool,
    ) -> Result<usize> {
        const BRIDGE_WAIT_TIMEOUT_NS: u64 = 5_000_000_000;
        if !self.sparse_va || batch.is_empty() {
            return Ok(0);
        }
        // Build mirrored RO chunk binds: live binds map to the exact same `VkDeviceMemory+offset`;
        // unbinds (`VK_NULL_HANDLE` on RW chunks) rebind RO chunks back to `sparse_zero_slab_memory`
        // so 100% of `sparse_chunks_ro[0..32]` remains permanently hardware-resident.
        let mut ro_bind_vecs: Vec<(usize, Vec<vk::SparseMemoryBind>)> =
            Vec::with_capacity(batch.per_chunk.len());
        for (chunk_idx, binds) in &batch.per_chunk {
            if binds.is_empty() {
                continue;
            }
            let mut ro_binds = Vec::with_capacity(binds.len());
            for b in binds {
                if b.memory != vk::DeviceMemory::null() {
                    ro_binds.push(*b);
                } else {
                    let mut rem = b.size;
                    let mut res_off = b.resource_offset;
                    while rem > 0 {
                        let slab_off = res_off % SPARSE_RO_ZERO_SLAB_BYTES;
                        let piece = rem.min(SPARSE_RO_ZERO_SLAB_BYTES - slab_off);
                        ro_binds.push(vk::SparseMemoryBind {
                            resource_offset: res_off,
                            size: piece,
                            memory: self.sparse_zero_slab_memory,
                            memory_offset: slab_off,
                            flags: vk::SparseMemoryBindFlags::empty(),
                        });
                        res_off += piece;
                        rem -= piece;
                    }
                }
            }
            ro_bind_vecs.push((*chunk_idx, ro_binds));
        }

        let mut buf_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> =
            Vec::with_capacity(batch.per_chunk.len() * 2);
        for (chunk_idx, binds) in &batch.per_chunk {
            if !binds.is_empty() {
                buf_binds.push(
                    vk::SparseBufferMemoryBindInfo::default()
                        .buffer(self.sparse_chunks[*chunk_idx])
                        .binds(binds),
                );
            }
        }
        for (chunk_idx, ro_binds) in &ro_bind_vecs {
            if !ro_binds.is_empty() {
                buf_binds.push(
                    vk::SparseBufferMemoryBindInfo::default()
                        .buffer(self.sparse_chunks_ro[*chunk_idx])
                        .binds(ro_binds),
                );
            }
        }
        if buf_binds.is_empty() {
            return Ok(0);
        }

        let use_bridge = signal_timeline.is_some()
            && fence == vk::Fence::null()
            && !self.sparse_bridge_sems.is_empty();
        let bridge_idx = if use_bridge {
            let idx = self.sparse_bridge_cursor % self.sparse_bridge_sems.len();
            let slot = &self.sparse_bridge_sems[idx];
            if slot.last_tl_serial > 0 && slot.last_tl_sem != vk::Semaphore::null() {
                let sems = [slot.last_tl_sem];
                let vals = [slot.last_tl_serial];
                let wi = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
                unsafe { self.device.wait_semaphores(&wi, BRIDGE_WAIT_TIMEOUT_NS) }
                    .context("vkWaitSemaphores (sparse bridge ring) failed or timed out")?;
            }
            Some(idx)
        } else {
            None
        };

        let in_bridge_sem = bridge_idx.and_then(|idx| wait_timeline.map(|_| self.sparse_bridge_sems[idx].in_sem));
        let out_bridge_sem = bridge_idx.map(|idx| self.sparse_bridge_sems[idx].out_sem);

        let (wait_sems, wait_vals, has_wait, wait_is_tl) = if let Some(in_sem) = in_bridge_sem {
            ([in_sem], [0u64], true, false)
        } else {
            match wait_timeline {
                Some((sem, val)) => ([sem], [val], true, true),
                None => ([vk::Semaphore::null()], [0u64], false, false),
            }
        };
        let (sig_sems, sig_vals, has_sig, sig_is_tl) = if let Some(out_sem) = out_bridge_sem {
            ([out_sem], [0u64], true, false)
        } else {
            match signal_timeline {
                Some((sem, val)) => ([sem], [val], true, true),
                None => ([vk::Semaphore::null()], [0u64], false, false),
            }
        };
        let wait_sem_slice: &[vk::Semaphore] = if has_wait { &wait_sems } else { &[] };
        let sig_sem_slice: &[vk::Semaphore] = if has_sig { &sig_sems } else { &[] };
        let need_tl_info = wait_is_tl || sig_is_tl;
        let wait_val_slice: &[u64] = if need_tl_info && has_wait { &wait_vals } else { &[] };
        let sig_val_slice: &[u64] = if need_tl_info && has_sig { &sig_vals } else { &[] };

        let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(wait_val_slice)
            .signal_semaphore_values(sig_val_slice);
        let mut info = vk::BindSparseInfo::default()
            .wait_semaphores(wait_sem_slice)
            .buffer_binds(&buf_binds)
            .signal_semaphores(sig_sem_slice);
        if need_tl_info {
            info = info.push_next(&mut tl_info);
        }
        let bind_infos = [info];
        let t0 = Instant::now();
        let mut bind_committed = false;
        let mut inbound_submitted = false;
        let submit_res: Result<()> = {
            // Pure fresh binds (`wait_timeline.is_none()`) run asynchronously on dedicated
            // `vk.sparse_queue`. Overwrite/unbind batches depending on `frame_timeline` serialize
            // on `vk.graphics_queue` when it supports `SPARSE_BINDING` so Windows WDDM
            // `D3DKMTUpdateGpuVirtualAddress` stays strictly ordered behind WSI-gated graphics
            // work on the same WDDM context with zero CPU stall.
            let target_queue = if wait_timeline.is_some() && self.graphics_qf_supports_sparse {
                &vk.graphics_queue
            } else {
                &vk.sparse_queue
            };
            let q = target_queue.lock().unwrap_or_else(|p| p.into_inner());
            let r = (|| -> Result<()> {
                if let (Some(in_sem), Some((wtl_sem, wtl_val))) = (in_bridge_sem, wait_timeline) {
                    let iw = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(wtl_sem)
                        .value(wtl_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let isig = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(in_sem)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let sub = [vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&iw)
                        .signal_semaphore_infos(&isig)];
                    unsafe { self.device.queue_submit2(*q, &sub, vk::Fence::null()) }
                        .context("vkQueueSubmit2 (sparse inbound timeline bridge) failed")?;
                    inbound_submitted = true;
                }
                unsafe { self.device.queue_bind_sparse(*q, &bind_infos, fence) }
                    .context("vkQueueBindSparse failed")?;
                bind_committed = true;
                if let (Some(out_sem), Some((stl_sem, stl_val))) = (out_bridge_sem, signal_timeline) {
                    let ow = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(out_sem)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let osig = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(stl_sem)
                        .value(stl_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let sub = [vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&ow)
                        .signal_semaphore_infos(&osig)];
                    unsafe { self.device.queue_submit2(*q, &sub, vk::Fence::null()) }
                        .context("vkQueueSubmit2 (sparse outbound timeline bridge) failed")?;
                }
                Ok(())
            })();
            if r.is_err() && (inbound_submitted || bind_committed) {
                let _ = unsafe { self.device.queue_wait_idle(*q) };
            }
            r
        };
        let cpu_us = t0.elapsed().as_micros() as u64;

        if let Err(err) = submit_res {
            if bind_committed {
                // `vkQueueBindSparse` already mutated GPU PTEs before the outbound bridge failed:
                // keep CPU shadow `sparse_bound` in sync with GPU state.
                self.record_committed_sparse_batch(batch, is_mid_frame_split, cpu_us);
            }
            if let Some(idx) = bridge_idx
                && (inbound_submitted || bind_committed)
            {
                // Recreate any binary bridge semaphore that may have been left signaled.
                let slot = &mut self.sparse_bridge_sems[idx];
                unsafe {
                    if inbound_submitted && !bind_committed && slot.in_sem != vk::Semaphore::null() {
                        self.device.destroy_semaphore(slot.in_sem, None);
                        slot.in_sem = self
                            .device
                            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                            .unwrap_or(vk::Semaphore::null());
                    }
                    if bind_committed && slot.out_sem != vk::Semaphore::null() {
                        self.device.destroy_semaphore(slot.out_sem, None);
                        slot.out_sem = self
                            .device
                            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                            .unwrap_or(vk::Semaphore::null());
                    }
                }
                slot.last_tl_sem = vk::Semaphore::null();
                slot.last_tl_serial = 0;
            }
            return Err(err);
        }

        if let (Some(idx), Some((stl_sem, stl_val))) = (bridge_idx, signal_timeline) {
            let slot = &mut self.sparse_bridge_sems[idx];
            slot.last_tl_sem = stl_sem;
            slot.last_tl_serial = stl_val;
            self.sparse_bridge_cursor = self.sparse_bridge_cursor.wrapping_add(1);
        }
        self.record_committed_sparse_batch(batch, is_mid_frame_split, cpu_us);
        Ok(batch.effective_updates.len())
    }

    /// Coalesce queued sparse updates (last-write-wins per `guest_page`, merging adjacent
    /// contiguous-offset bindings and contiguous unbinds), submit one `vkQueueBindSparse` batch on
    /// `vk.sparse_queue`, wait on its completion fence, and update `sparse_bound`. Returns the
    /// number of effective 64 KiB page bindings submitted (`0` when every queued entry was a no-op).
    pub fn flush_sparse_binds_sync(&mut self, vk: &VkContext) -> Result<usize> {
        if !self.sparse_va || self.pending_sparse_binds.is_empty() {
            self.pending_sparse_binds.clear();
            return Ok(0);
        }
        let raw: Vec<(u32, Option<SparsePageTarget>)> = std::mem::take(&mut self.pending_sparse_binds)
            .into_iter()
            .map(|(gp, target, _)| (gp, target))
            .collect();
        let batch = coalesce_sparse_binds(&raw, &self.sparse_bound);
        if batch.is_empty() {
            return Ok(0);
        }
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .context("vkCreateFence (sparse bind)")?;
        let submit_res = self.submit_coalesced_sparse_batch(vk, &batch, None, None, fence, false);
        if let Err(err) = submit_res {
            unsafe { self.device.destroy_fence(fence, None) };
            return Err(err);
        }
        let wait_res = unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) };
        unsafe { self.device.destroy_fence(fence, None) };
        wait_res.context("vkWaitForFences (sparse bind)")?;
        Ok(batch.effective_updates.len())
    }

    /// Collect sorted, merged inclusive `(first_gp, last_gp)` guest-page intervals referenced by
    /// `cmds` (direct VB/IB/indirect/copy/query/BVH/HW-RT/`RemapGuestPages` addresses plus aligned
    /// 64-bit high-window SGPR pairs in `[4 GiB, 64 GiB)`).
    ///
    /// Runs in O(cmds + K log K) with zero per-page HashSet expansion and never scans 32-bit float
    /// user SGPRs (`1.0f = 0x3F80_0000`) against low-space regions, eliminating O(draws × 4096)
    /// stalls. Queried via binary search ONLY for pages currently in `cold_map`.
    fn collect_referenced_guest_intervals(&self, cmds: &[RecordedCmd]) -> Vec<(u32, u32)> {
        const MAX_PAGES_PER_CMD: u64 = 4096;
        let mut raw: Vec<(u32, u32)> = Vec::new();
        let add_guest_interval = |out: &mut Vec<(u32, u32)>, gva: u64, len: u64| {
            if gva == 0 || len == 0 || gva >= GUEST_SPACE_BYTES {
                return;
            }
            let first = (gva >> GUEST_PAGE_SHIFT) as u32;
            let end_va = gva.saturating_add(len - 1).min(GUEST_SPACE_BYTES - 1);
            let last = ((end_va >> GUEST_PAGE_SHIFT) as u32)
                .min(first.saturating_add(MAX_PAGES_PER_CMD as u32 - 1))
                .min(TABLE_PAGES - 1);
            if first <= last {
                out.push((first, last));
            }
        };
        let add_addr_interval = |out: &mut Vec<(u32, u32)>, addr: u64, len: u64| {
            if addr == 0 || len == 0 {
                return;
            }
            if let Some(gva) = self.host_range_to_guest(addr, len).or_else(|| self.host_to_guest(addr)) {
                add_guest_interval(out, gva, len);
            } else if addr < GUEST_SPACE_BYTES {
                add_guest_interval(out, addr, len);
            }
        };

        let high_base = (HIGH_FIRST as u64) << GUEST_PAGE_SHIFT;
        for cmd in cmds {
            match cmd {
                RecordedCmd::SetIndexBuffer { buffer_location, size_in_bytes, .. } => {
                    add_addr_interval(&mut raw, *buffer_location, (*size_in_bytes as u64).max(1));
                }
                RecordedCmd::SetVertexBuffers { views, .. } => {
                    for v in views {
                        add_addr_interval(&mut raw, v.buffer_location, (v.size_in_bytes as u64).max(1));
                    }
                }
                RecordedCmd::DrawIndirect { args, max_count, stride, indexed, count_args } => {
                    let cmd_bytes = if *indexed { 20u64 } else { 16u64 };
                    let count = (*max_count).max(1) as u64;
                    let eff_stride = (*stride as u64).max(cmd_bytes);
                    let span = eff_stride.saturating_mul(count - 1).saturating_add(cmd_bytes);
                    add_addr_interval(&mut raw, *args, span);
                    if *count_args != 0 {
                        add_addr_interval(&mut raw, *count_args, 4);
                    }
                }
                RecordedCmd::DrawMeshTasksIndirect { args, max_count, stride, count_args } => {
                    let count = (*max_count).max(1) as u64;
                    let eff_stride = (*stride as u64).max(12);
                    let span = eff_stride.saturating_mul(count - 1).saturating_add(12);
                    add_addr_interval(&mut raw, *args, span);
                    if *count_args != 0 {
                        add_addr_interval(&mut raw, *count_args, 4);
                    }
                }
                RecordedCmd::DispatchIndirect { args, max_count, stride } => {
                    let count = (*max_count).max(1) as u64;
                    let eff_stride = (*stride as u64).max(12);
                    let span = eff_stride.saturating_mul(count - 1).saturating_add(12);
                    add_addr_interval(&mut raw, *args, span);
                }
                RecordedCmd::CopyBuffer { src_host, dst_host, bytes } => {
                    add_addr_interval(&mut raw, *src_host, *bytes);
                    add_addr_interval(&mut raw, *dst_host, *bytes);
                }
                RecordedCmd::CopyImageToBuffer { dst_host, dst_bytes, .. } => {
                    add_addr_interval(&mut raw, *dst_host, *dst_bytes);
                }
                RecordedCmd::ResolveQueryData { dst_host, num_queries, .. } => {
                    add_addr_interval(&mut raw, *dst_host, (*num_queries as u64).saturating_mul(8));
                }
                RecordedCmd::RemapGuestPages { remaps, .. } => {
                    for r in remaps {
                        if r.src_host == 0 && r.src_page != 0 && r.count > 0 {
                            let n = if r.constant { 1 } else { r.count.min(TABLE_PAGES.saturating_sub(r.src_page)) };
                            if n > 0 {
                                raw.push((r.src_page, r.src_page.saturating_add(n - 1)));
                            }
                        }
                    }
                }
                RecordedCmd::RefitBlasBatch(jobs) => {
                    for j in jobs {
                        let leaf_bytes = (j.nleaf as u64).saturating_mul(64).max(GUEST_PAGE_SIZE);
                        let box_bytes = (j.nbox as u64).saturating_mul(128).max(GUEST_PAGE_SIZE);
                        add_guest_interval(&mut raw, j.src_gva, GUEST_PAGE_SIZE);
                        add_guest_interval(&mut raw, j.src_gva.saturating_add(j.leaf_off as u64), leaf_bytes);
                        add_guest_interval(&mut raw, j.dst_gva, GUEST_PAGE_SIZE);
                        add_guest_interval(&mut raw, j.dst_gva.saturating_add(j.leaf_off as u64), leaf_bytes);
                        add_guest_interval(&mut raw, j.dst_gva.saturating_add(j.int_off as u64), box_bytes);
                        for g in &j.geoms {
                            let vb_bytes = (g.vertex_count as u64)
                                .saturating_mul((g.vb_stride as u64).max(12))
                                .max(GUEST_PAGE_SIZE);
                            add_guest_interval(&mut raw, g.vb_gva, vb_bytes);
                            if g.ib_gva != 0 {
                                let ib_bytes = (g.index_count as u64).saturating_mul(4).max(GUEST_PAGE_SIZE);
                                add_guest_interval(&mut raw, g.ib_gva, ib_bytes);
                            }
                            if g.xform_gva != 0 {
                                add_guest_interval(&mut raw, g.xform_gva, 48);
                            }
                        }
                    }
                }
                RecordedCmd::RefitTlasBatch(jobs) => {
                    for j in jobs {
                        let box_bytes = (j.nbox as u64).saturating_mul(128).max(GUEST_PAGE_SIZE);
                        let parent_bytes = (j.nbox as u64).saturating_mul(4).max(GUEST_PAGE_SIZE);
                        add_guest_interval(&mut raw, j.tlas_gva, GUEST_PAGE_SIZE);
                        add_guest_interval(&mut raw, j.tlas_gva.saturating_add(j.leaf_off as u64), GUEST_PAGE_SIZE);
                        add_guest_interval(&mut raw, j.tlas_gva.saturating_add(j.int_off as u64), box_bytes);
                        add_guest_interval(&mut raw, j.tlas_gva.saturating_add(j.parents_off as u64), parent_bytes);
                    }
                }
                RecordedCmd::HwRtBuildBlasBatch(jobs) => {
                    for j in jobs {
                        add_guest_interval(&mut raw, j.dst_gva, GUEST_PAGE_SIZE);
                    }
                }
                RecordedCmd::HwRtCopyBlas { dst_gva, src_gva } => {
                    add_guest_interval(&mut raw, *dst_gva, GUEST_PAGE_SIZE);
                    add_guest_interval(&mut raw, *src_gva, GUEST_PAGE_SIZE);
                }
                RecordedCmd::HwRtBuildTlas(job) => {
                    add_guest_interval(&mut raw, job.dst_gva, (job.guest_bytes as u64).max(GUEST_PAGE_SIZE));
                }
                RecordedCmd::SetGraphicsUserSgprs { sgprs, .. }
                | RecordedCmd::SetComputeUserSgprs { sgprs, .. } => {
                    // Only inspect aligned 64-bit high-window SGPR pairs `[4 GiB, 64 GiB)` (`hi32`
                    // in `1..16`): never match 32-bit float constants (`0x3F80_0000`, etc.) and
                    // never expand entire 4,096-page adopted regions per draw.
                    for pair in sgprs.windows(2) {
                        let hi = pair[1];
                        if hi >= 1 && hi < 16 && (pair[0] & 3) == 0 {
                            let gva64 = (pair[0] as u64) | ((hi as u64) << 32);
                            if gva64 >= high_base && gva64 < GUEST_SPACE_BYTES {
                                let gp = (gva64 >> GUEST_PAGE_SHIFT) as u32;
                                raw.push((gp, gp));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if raw.is_empty() {
            return raw;
        }
        raw.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
        for (lo, hi) in raw {
            if let Some(last) = merged.last_mut()
                && lo <= last.1.saturating_add(1)
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        merged
    }

    #[inline]
    fn intervals_contain_page(intervals: &[(u32, u32)], gp: u32) -> bool {
        let idx = intervals.partition_point(|&(lo, _)| lo <= gp);
        idx > 0 && gp <= intervals[idx - 1].1
    }

    /// Resolve one `RecordedCmd::RemapGuestPages` or `RecordedCmd::UpdatePageTableEntries` into
    /// concrete `(guest_page, Option<SparsePageTarget>)` updates WITHOUT mutating `mirror`'s
    /// existing `guest_to_phys` mappings on destination pages (so mid-frame conflict splits keep
    /// pre-split mirror state intact for segment `k` dirty-tracking until `split_before_ci`).
    ///
    /// Any unrelated LRU eviction rebinds triggered while ensuring native backing slabs for
    /// `src_host != 0` are pushed into `side_effect_pre` (hoisted pre-frame, never causing
    /// spurious mid-frame splits), while evictions affecting an already-resolved page in `ops`
    /// update `local_state` and `ops` immediately so no eviction rebind is ever dropped.
    fn resolve_cmd_sparse_updates_readonly(
        &self,
        cmd: &RecordedCmd,
        mirror: &VramMirrorPool,
        importer: Option<&HostMemoryImporter>,
        cur_state: &HashMap<u32, Option<SparsePageTarget>>,
        side_effect_pre: &mut Vec<(u32, Option<SparsePageTarget>)>,
    ) -> (Vec<(u32, Option<SparsePageTarget>)>, Vec<crate::frame::GuestPageRemap>, u64, u64) {
        let mut ops: Vec<(u32, Option<SparsePageTarget>)> = Vec::new();
        let mut deferred_remaps: Vec<crate::frame::GuestPageRemap> = Vec::new();
        let mut remapped = 0u64;
        let mut unresolved = 0u64;

        match cmd {
            RecordedCmd::RemapGuestPages { remaps, .. } => {
                // Local shadow overlay so consecutive remaps inside the SAME command observe
                // earlier remaps from this command (e.g. remap A -> B followed by copy B -> C).
                let mut local_state: HashMap<u32, Option<SparsePageTarget>> = HashMap::new();
                let lookup_page = |gp: u32, local: &HashMap<u32, Option<SparsePageTarget>>| -> Option<SparsePageTarget> {
                    if is_sparse_unmappable_guard(gp) {
                        return None;
                    }
                    if let Some(&v) = local.get(&gp) {
                        return v;
                    }
                    cur_state
                        .get(&gp)
                        .copied()
                        .unwrap_or(self.sparse_bound[gp as usize])
                };
                let drain_side_effects = |local: &mut HashMap<u32, Option<SparsePageTarget>>,
                                          ops: &mut Vec<(u32, Option<SparsePageTarget>)>,
                                          side_effect_pre: &mut Vec<(u32, Option<SparsePageTarget>)>| {
                    for extra in mirror.take_pending_sparse_binds() {
                        if is_sparse_unmappable_guard(extra.guest_page) {
                            continue;
                        }
                        let t = extra.binding.map(SparsePageTarget::from);
                        if local.contains_key(&extra.guest_page) {
                            ops.push((extra.guest_page, t));
                            local.insert(extra.guest_page, t);
                        } else {
                            side_effect_pre.push((extra.guest_page, t));
                        }
                    }
                };

                for r in remaps {
                    let n = r.count.min(TABLE_PAGES.saturating_sub(r.dst_page));
                    if n == 0 {
                        continue;
                    }
                    deferred_remaps.push(*r);
                    let first = r.dst_page;
                    let end = first + n;

                    if r.src_host != 0 && (!r.constant || n == 1) {
                        let aligned = (r.src_host & (GUEST_PAGE_SIZE - 1)) == 0;
                        if aligned {
                            for i in 0..n {
                                let dp = first + i;
                                remapped += 1;
                                if is_sparse_unmappable_guard(dp) {
                                    continue;
                                }
                                let host_addr = r.src_host + i as u64 * GUEST_PAGE_SIZE;
                                let raw_hp = host_addr >> GUEST_PAGE_SHIFT;
                                if let Some((mem, off)) =
                                    importer.and_then(|imp| imp.lookup_native_rebar_page(host_addr))
                                {
                                    let target = Some(SparsePageTarget::new(mem, off));
                                    ops.push((dp, target));
                                    local_state.insert(dp, target);
                                    for agp in self.synced_guest_pages_for_host_page(raw_hp) {
                                        if agp != dp && !is_sparse_unmappable_guard(agp) {
                                            side_effect_pre.push((agp, target));
                                        }
                                    }
                                    continue;
                                }
                                let canon_va = mirror.canonical_key(raw_hp).0 << GUEST_PAGE_SHIFT;
                                // Pass `&[]` so `mirror.guest_to_phys[dp]` is NOT mutated yet.
                                let binding = mirror.ensure_native_backing_for_page(
                                    raw_hp,
                                    &[],
                                    false,
                                    &|dst| {
                                        (canon_va != 0 && try_read_host_bytes(canon_va, dst))
                                            || try_read_host_bytes(host_addr, dst)
                                    },
                                );
                                drain_side_effects(&mut local_state, &mut ops, side_effect_pre);
                                if let Some(b) = binding {
                                    let target = Some(SparsePageTarget::from(b));
                                    ops.push((dp, target));
                                    local_state.insert(dp, target);
                                    for agp in self.synced_guest_pages_for_host_page(raw_hp) {
                                        if agp != dp && !is_sparse_unmappable_guard(agp) {
                                            side_effect_pre.push((agp, target));
                                        }
                                    }
                                } else {
                                    ops.push((dp, None));
                                    local_state.insert(dp, None);
                                    unresolved += 1;
                                }
                            }
                        } else {
                            for dp in first..end {
                                remapped += 1;
                                unresolved += 1;
                                if !is_sparse_unmappable_guard(dp) {
                                    ops.push((dp, None));
                                    local_state.insert(dp, None);
                                }
                            }
                        }
                    } else if r.src_host != 0 {
                        // Constant fill `src_host != 0` with `count > 1`: bind every `dst_page`
                        // to the exact same canonical physical tile (`SPARSE_ALIASED`).
                        let aligned = (r.src_host & (GUEST_PAGE_SIZE - 1)) == 0;
                        if aligned {
                            let raw_hp = r.src_host >> GUEST_PAGE_SHIFT;
                            let target = if let Some((mem, off)) =
                                importer.and_then(|imp| imp.lookup_native_rebar_page(r.src_host))
                            {
                                Some(SparsePageTarget::new(mem, off))
                            } else {
                                let canon_va = mirror.canonical_key(raw_hp).0 << GUEST_PAGE_SHIFT;
                                let binding = mirror.ensure_native_backing_for_page(
                                    raw_hp,
                                    &[],
                                    false,
                                    &|dst| {
                                        (canon_va != 0 && try_read_host_bytes(canon_va, dst))
                                            || try_read_host_bytes(r.src_host, dst)
                                    },
                                );
                                drain_side_effects(&mut local_state, &mut ops, side_effect_pre);
                                binding.map(SparsePageTarget::from)
                            };
                            if target.is_some() {
                                for dp in first..end {
                                    if !is_sparse_unmappable_guard(dp) {
                                        ops.push((dp, target));
                                        local_state.insert(dp, target);
                                    }
                                }
                                for agp in self.synced_guest_pages_for_host_page(raw_hp) {
                                    if !(first..end).contains(&agp) && !is_sparse_unmappable_guard(agp) {
                                        side_effect_pre.push((agp, target));
                                    }
                                }
                                remapped += n as u64;
                            } else {
                                for dp in first..end {
                                    if !is_sparse_unmappable_guard(dp) {
                                        ops.push((dp, None));
                                        local_state.insert(dp, None);
                                    }
                                }
                                remapped += n as u64;
                                unresolved += n as u64;
                            }
                        } else {
                            for dp in first..end {
                                if !is_sparse_unmappable_guard(dp) {
                                    ops.push((dp, None));
                                    local_state.insert(dp, None);
                                }
                            }
                            remapped += n as u64;
                            unresolved += n as u64;
                        }
                    } else if r.src_page != 0 {
                        // Snapshot sources before updating destination pages so overlapping copies stay exact.
                        let src_targets: Vec<Option<SparsePageTarget>> = (0..n)
                            .map(|i| {
                                let sp = if r.constant { r.src_page } else { r.src_page.saturating_add(i) };
                                lookup_page(sp, &local_state)
                            })
                            .collect();
                        for (i, target) in src_targets.into_iter().enumerate() {
                            let dp = first + i as u32;
                            remapped += 1;
                            if !is_sparse_unmappable_guard(dp) {
                                ops.push((dp, target));
                                local_state.insert(dp, target);
                            }
                        }
                    } else {
                        // ClearPageMappingsX (`src_page == 0 && src_host == 0`): unbind to VK_NULL_HANDLE.
                        for dp in first..end {
                            remapped += 1;
                            if !is_sparse_unmappable_guard(dp) {
                                ops.push((dp, None));
                                local_state.insert(dp, None);
                            }
                        }
                    }
                }
            }
            RecordedCmd::UpdatePageTableEntries(entries) => {
                for &(gp, raw_bda) in entries {
                    if is_sparse_unmappable_guard(gp) {
                        continue;
                    }
                    remapped += 1;
                    let addr = raw_bda & ENTRY_ADDR_MASK;
                    let target = if addr == 0 || addr == self.null_bda {
                        None
                    } else {
                        let found = mirror
                            .lookup_native_binding_by_bda(addr)
                            .map(SparsePageTarget::from)
                            .or_else(|| {
                                importer
                                    .and_then(|imp| imp.lookup_native_rebar_by_bda(addr))
                                    .map(|(m, o)| SparsePageTarget::new(m, o))
                            });
                        if found.is_none() {
                            unresolved += 1;
                        }
                        found
                    };
                    ops.push((gp, target));
                }
            }
            _ => {}
        }
        (ops, deferred_remaps, remapped, unresolved)
    }

    /// Apply `VramMirrorPool` guest-alias mutations for a `RemapGuestPages` list (either
    /// immediately during pre-frame hoisting or at `split_before_ci` during a mid-frame conflict
    /// split so segment `k` dirty-tracking always observes pre-split aliases).
    pub fn apply_remap_mirror_aliases(
        &self,
        remaps: &[crate::frame::GuestPageRemap],
        mirror: &VramMirrorPool,
    ) {
        self.apply_remap_mirror_aliases_with_importer(remaps, mirror, None);
    }

    /// Like [`Self::apply_remap_mirror_aliases`], skipping `VramMirrorPool` duplication for
    /// `src_host` pages backed directly by borrowed [`crate::RebarSlabPool`] native memory.
    pub fn apply_remap_mirror_aliases_with_importer(
        &self,
        remaps: &[crate::frame::GuestPageRemap],
        mirror: &VramMirrorPool,
        importer: Option<&HostMemoryImporter>,
    ) {
        if !self.sparse_va || remaps.is_empty() || !mirror.is_enabled() {
            return;
        }
        for r in remaps {
            let n = r.count.min(TABLE_PAGES.saturating_sub(r.dst_page));
            if n == 0 {
                continue;
            }
            let first = r.dst_page;
            let end = first + n;
            if r.src_host != 0 && (!r.constant || n == 1) {
                if (r.src_host & (GUEST_PAGE_SIZE - 1)) == 0 {
                    for i in 0..n {
                        let dp = first + i;
                        if is_sparse_unmappable_guard(dp) {
                            continue;
                        }
                        let host_addr = r.src_host + i as u64 * GUEST_PAGE_SIZE;
                        if importer.and_then(|imp| imp.lookup_native_rebar_page(host_addr)).is_some() {
                            mirror.detach_guest_pages_sync(dp, 1);
                            continue;
                        }
                        let raw_hp = host_addr >> GUEST_PAGE_SHIFT;
                        let canon_va = mirror.canonical_key(raw_hp).0 << GUEST_PAGE_SHIFT;
                        let mut gpages = self.synced_guest_pages_for_host_page(raw_hp);
                        if !gpages.contains(&dp) {
                            gpages.push(dp);
                        }
                        let attached = mirror.ensure_native_backing_for_page(
                            raw_hp,
                            &gpages,
                            false,
                            &|dst| {
                                (canon_va != 0 && try_read_host_bytes(canon_va, dst))
                                    || try_read_host_bytes(host_addr, dst)
                            },
                        );
                        if attached.is_none() {
                            mirror.detach_guest_pages_sync(dp, 1);
                        }
                    }
                } else {
                    mirror.detach_guest_pages_sync(first, n);
                }
            } else if r.src_host != 0 {
                if (r.src_host & (GUEST_PAGE_SIZE - 1)) == 0 {
                    if importer.and_then(|imp| imp.lookup_native_rebar_page(r.src_host)).is_some() {
                        mirror.detach_guest_pages_sync(first, n);
                        continue;
                    }
                    let raw_hp = r.src_host >> GUEST_PAGE_SHIFT;
                    let canon_va = mirror.canonical_key(raw_hp).0 << GUEST_PAGE_SHIFT;
                    let mut gpages: Vec<u32> = (first..end)
                        .filter(|&gp| !is_sparse_unmappable_guard(gp))
                        .collect();
                    for agp in self.synced_guest_pages_for_host_page(raw_hp) {
                        if !is_sparse_unmappable_guard(agp) && !gpages.contains(&agp) {
                            gpages.push(agp);
                        }
                    }
                    let attached = mirror.ensure_native_backing_for_page(
                        raw_hp,
                        &gpages,
                        false,
                        &|dst| {
                            (canon_va != 0 && try_read_host_bytes(canon_va, dst))
                                || try_read_host_bytes(r.src_host, dst)
                        },
                    );
                    if attached.is_none() {
                        mirror.detach_guest_pages_sync(first, n);
                    }
                } else {
                    mirror.detach_guest_pages_sync(first, n);
                }
            } else if r.src_page != 0 {
                let _ = mirror.remap_copy_guest_pages(first, r.src_page, n, r.constant);
            } else {
                mirror.detach_guest_pages_sync(first, n);
            }
        }
    }

    /// Apply `HAMLET_SPARSE_BIND_BUDGET` burst pacing to remaining unreferenced cold binds in
    /// FIFO arrival order (preserving contiguous multi-page coalescing without starving high
    /// addresses). Returns `(pre_frame_batch, deferred_cold_entries)`.
    fn pace_cold_sparse_binds(
        &mut self,
        required_pre: &mut Vec<(u32, Option<SparsePageTarget>)>,
        cold_map: HashMap<u32, (Option<SparsePageTarget>, usize)>,
    ) -> (CoalescedSparseBatch, u64) {
        if cold_map.is_empty() {
            return (coalesce_sparse_binds(required_pre, &self.sparse_bound), 0);
        }
        let budget = self.effective_sparse_bind_budget();
        let cold_pairs: Vec<(u32, Option<SparsePageTarget>)> =
            cold_map.iter().map(|(&gp, &(target, _))| (gp, target)).collect();
        if budget == usize::MAX {
            required_pre.extend(cold_pairs);
            return (coalesce_sparse_binds(required_pre, &self.sparse_bound), 0);
        }
        let req_batch = coalesce_sparse_binds(required_pre, &self.sparse_bound);
        let cold_batch = coalesce_sparse_binds(&cold_pairs, &self.sparse_bound);
        let allowance = budget.saturating_sub(req_batch.bind_entries);

        // Sort coalesced cold runs by oldest constituent page's FIFO arrival sequence so newer
        // low-address streaming bursts can never starve older deferred high-address cold binds.
        let mut cold_runs: Vec<(usize, usize, vk::SparseMemoryBind)> = Vec::with_capacity(cold_batch.bind_entries);
        for (chunk_idx, binds) in cold_batch.per_chunk {
            let chunk_first_gp = (chunk_idx as u32) << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT);
            for bind in binds {
                let first_gp = chunk_first_gp + ((bind.resource_offset >> GUEST_PAGE_SHIFT) as u32);
                let page_count = (bind.size >> GUEST_PAGE_SHIFT) as u32;
                let min_seq = (0..page_count)
                    .filter_map(|k| cold_map.get(&(first_gp + k)).map(|&(_, seq)| seq))
                    .min()
                    .unwrap_or(usize::MAX);
                cold_runs.push((min_seq, chunk_idx, bind));
            }
        }
        cold_runs.sort_by_key(|&(min_seq, chunk_idx, bind)| (min_seq, chunk_idx, bind.resource_offset));

        let mut admitted_entries = 0usize;
        let mut deferred_cold_entries = 0u64;
        for (_, chunk_idx, bind) in cold_runs {
            let chunk_first_gp = (chunk_idx as u32) << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT);
            let first_gp = chunk_first_gp + ((bind.resource_offset >> GUEST_PAGE_SHIFT) as u32);
            let page_count = (bind.size >> GUEST_PAGE_SHIFT) as u32;
            let admit = admitted_entries < allowance;
            if admit {
                admitted_entries += 1;
            } else {
                deferred_cold_entries += 1;
            }
            for k in 0..page_count {
                let gp = first_gp + k;
                let target = if bind.memory == vk::DeviceMemory::null() {
                    None
                } else {
                    Some(SparsePageTarget::new(
                        bind.memory,
                        bind.memory_offset + k as u64 * GUEST_PAGE_SIZE,
                    ))
                };
                if admit {
                    required_pre.push((gp, target));
                } else {
                    self.pending_sparse_binds.push((gp, target, true));
                }
            }
        }
        self.sparse_stats.paced_deferred_binds += deferred_cold_entries;
        if admitted_entries == 0 {
            (req_batch, deferred_cold_entries)
        } else {
            (coalesce_sparse_binds(required_pre, &self.sparse_bound), deferred_cold_entries)
        }
    }

    /// Plan all hardware sparse VA updates for one frame:
    /// 1. Drains pending mirror/region updates and hoists all non-conflicting `RemapGuestPages`
    ///    and `UpdatePageTableEntries` commands (including pure `None -> Some` fresh binds and
    ///    pre-consumer remaps) into a single coalesced `pre_frame` batch.
    /// 2. Emits a `MidFrameSparseSplit` *only* when a `RemapGuestPages` / `UpdatePageTableEntries`
    ///    command overwrites or unbinds an already-bound `dst_page` (or mutates a page already
    ///    assigned to an earlier split) after earlier GPU consumer commands in the same frame.
    /// 3. Paces excess unreferenced cold/speculative binds according to `HAMLET_SPARSE_BIND_BUDGET`
    ///    during 3D gameplay (unlimited during pre-3D loading) in FIFO arrival order, always
    ///    promoting any cold bind referenced by current-frame commands into `pre_frame`.
    pub fn plan_frame_sparse_batches(
        &mut self,
        cmds: &[RecordedCmd],
        mirror: &VramMirrorPool,
    ) -> FrameSparsePlan {
        self.plan_frame_sparse_batches_with_importer(cmds, mirror, None)
    }

    /// Like [`Self::plan_frame_sparse_batches`], resolving borrowed native [`crate::RebarSlabPool`]
    /// pages directly via `importer` without duplicating them into [`VramMirrorPool`].
    pub fn plan_frame_sparse_batches_with_importer(
        &mut self,
        cmds: &[RecordedCmd],
        mirror: &VramMirrorPool,
        importer: Option<&HostMemoryImporter>,
    ) -> FrameSparsePlan {
        if !self.sparse_va {
            self.pending_sparse_binds.clear();
            return FrameSparsePlan::default();
        }
        let mirror_pending = mirror.take_pending_sparse_binds();
        if !mirror_pending.is_empty() {
            self.queue_sparse_updates(&mirror_pending);
        }

        let all_pending = std::mem::take(&mut self.pending_sparse_binds);
        let has_any_cold = all_pending.iter().any(|e| e.2);
        let referenced_intervals = if has_any_cold {
            self.collect_referenced_guest_intervals(cmds)
        } else {
            Vec::new()
        };

        // Collapse unified chronological pending queue (last-write-wins per `guest_page`,
        // preserving FIFO arrival sequence for cold entries so re-allocated pages are never
        // dropped by an earlier retire unbind and older high-address cold binds never starve).
        let mut pending_collapsed: HashMap<u32, (Option<SparsePageTarget>, bool, usize)> =
            HashMap::with_capacity(all_pending.len());
        for (seq, (gp, target, is_cold)) in all_pending.into_iter().enumerate() {
            if is_sparse_unmappable_guard(gp) || !sparse_target_valid(target) {
                continue;
            }
            pending_collapsed
                .entry(gp)
                .and_modify(|e| {
                    e.0 = target;
                    e.1 = is_cold;
                })
                .or_insert((target, is_cold, seq));
        }
        let mut required_pre: Vec<(u32, Option<SparsePageTarget>)> = Vec::new();
        let mut cold_map: HashMap<u32, (Option<SparsePageTarget>, usize)> = HashMap::new();
        for (gp, (target, is_cold, seq)) in pending_collapsed {
            if is_cold && !Self::intervals_contain_page(&referenced_intervals, gp) {
                cold_map.insert(gp, (target, seq));
            } else {
                required_pre.push((gp, target));
            }
        }

        // Seed projected state with pre-frame required updates.
        let mut cur_state: HashMap<u32, Option<SparsePageTarget>> = HashMap::with_capacity(required_pre.len());
        for &(gp, target) in &required_pre {
            cur_state.insert(gp, target);
        }

        let mut seen_consumer = false;
        let mut consumer_since_last_split = false;
        let mut split_mutated_pages: HashSet<u32> = HashSet::new();
        let mut splits_raw: Vec<(
            usize,
            Vec<(u32, Option<SparsePageTarget>)>,
            Vec<crate::frame::GuestPageRemap>,
        )> = Vec::new();

        for (ci, cmd) in cmds.iter().enumerate() {
            if is_sparse_gpu_consumer(cmd) {
                seen_consumer = true;
                consumer_since_last_split = true;
                continue;
            }
            if !matches!(cmd, RecordedCmd::RemapGuestPages { .. } | RecordedCmd::UpdatePageTableEntries(_)) {
                continue;
            }
            let mut side_effect_pre: Vec<(u32, Option<SparsePageTarget>)> = Vec::new();
            let (ops, deferred_remaps, remapped_n, unresolved_n) =
                self.resolve_cmd_sparse_updates_readonly(cmd, mirror, importer, &cur_state, &mut side_effect_pre);
            self.remapped_pages += remapped_n;
            self.unresolved_remap_pages += unresolved_n;

            // Unrelated LRU eviction/alias side-effects hoist cleanly into `pre_frame`.
            for (gp, target) in side_effect_pre {
                if !is_sparse_unmappable_guard(gp) && sparse_target_valid(target) {
                    cold_map.remove(&gp);
                    required_pre.push((gp, target));
                    cur_state.insert(gp, target);
                }
            }
            if ops.is_empty() {
                if !deferred_remaps.is_empty() {
                    self.apply_remap_mirror_aliases_with_importer(&deferred_remaps, mirror, importer);
                    for extra in mirror.take_pending_sparse_binds() {
                        let t = extra.binding.map(SparsePageTarget::from);
                        if !is_sparse_unmappable_guard(extra.guest_page) && sparse_target_valid(t) {
                            cold_map.remove(&extra.guest_page);
                            required_pre.push((extra.guest_page, t));
                            cur_state.insert(extra.guest_page, t);
                        }
                    }
                }
                continue;
            }

            // Net last-write-wins effect within this single command.
            let mut cmd_net: BTreeMap<u32, Option<SparsePageTarget>> = BTreeMap::new();
            for (gp, target) in ops {
                if !is_sparse_unmappable_guard(gp) && sparse_target_valid(target) {
                    cmd_net.insert(gp, target);
                }
            }
            if cmd_net.is_empty() {
                continue;
            }
            // Any cold pending update on a page written by this command is now superseded.
            for &gp in cmd_net.keys() {
                cold_map.remove(&gp);
            }

            let has_conflict = seen_consumer
                && cmd_net.iter().any(|(&gp, &target)| {
                    let cur = cur_state
                        .get(&gp)
                        .copied()
                        .unwrap_or(self.sparse_bound[gp as usize]);
                    cur != target && (cur.is_some() || split_mutated_pages.contains(&gp))
                });

            if !has_conflict {
                // Hoist into pre-frame AND apply `VramMirrorPool` aliases now before segment 0.
                if !deferred_remaps.is_empty() {
                    self.apply_remap_mirror_aliases_with_importer(&deferred_remaps, mirror, importer);
                    for extra in mirror.take_pending_sparse_binds() {
                        let t = extra.binding.map(SparsePageTarget::from);
                        if !is_sparse_unmappable_guard(extra.guest_page) && sparse_target_valid(t) {
                            cold_map.remove(&extra.guest_page);
                            if !cmd_net.contains_key(&extra.guest_page) {
                                required_pre.push((extra.guest_page, t));
                                cur_state.insert(extra.guest_page, t);
                            }
                        }
                    }
                }
                for (gp, target) in cmd_net {
                    required_pre.push((gp, target));
                    cur_state.insert(gp, target);
                }
            } else {
                // True mid-frame overwrite/unbind conflict: defer mirror alias updates until
                // `execute_mid_frame_sparse_split` runs at `split_before_ci`.
                let net_vec: Vec<(u32, Option<SparsePageTarget>)> = cmd_net.into_iter().collect();
                for &(gp, target) in &net_vec {
                    split_mutated_pages.insert(gp);
                    cur_state.insert(gp, target);
                }
                if !consumer_since_last_split && let Some(last_split) = splits_raw.last_mut() {
                    last_split.1.extend(net_vec);
                    last_split.2.extend(deferred_remaps);
                } else {
                    splits_raw.push((ci, net_vec, deferred_remaps));
                    consumer_since_last_split = false;
                }
            }
        }

        let (pre_frame, deferred_cold_entries) = self.pace_cold_sparse_binds(&mut required_pre, cold_map);

        // Coalesce rare mid-frame splits sequentially against projected post-pre_frame state.
        let mut mid_frame_splits = Vec::with_capacity(splits_raw.len());
        if !splits_raw.is_empty() {
            let mut projected: HashMap<u32, Option<SparsePageTarget>> =
                HashMap::with_capacity(pre_frame.effective_updates.len());
            for &(gp, target) in &pre_frame.effective_updates {
                projected.insert(gp, target);
            }
            for (split_before_ci, ops, deferred_remaps) in splits_raw {
                let batch = coalesce_sparse_binds_with_overlay(&ops, &self.sparse_bound, Some(&projected));
                if !batch.is_empty() {
                    for &(gp, target) in &batch.effective_updates {
                        projected.insert(gp, target);
                    }
                    mid_frame_splits.push(MidFrameSparseSplit {
                        split_before_ci,
                        batch,
                        deferred_remaps,
                    });
                } else if !deferred_remaps.is_empty() {
                    self.apply_remap_mirror_aliases_with_importer(&deferred_remaps, mirror, importer);
                    let _ = mirror.take_pending_sparse_binds();
                }
            }
        }

        FrameSparsePlan {
            pre_frame,
            mid_frame_splits,
            deferred_cold_entries,
        }
    }

    /// Select the synced [`AliasRegion`] covering `[host, host + len)` using the exact same
    /// rule as [`GuestAliasSpace::translate_range_with_remaining`]: highest `host_base <= host`
    /// (nearest enclosing base), breaking ties by largest `len` (and earliest region index on
    /// exact `(host_base, len)` tie) so presenter indirect/buffer resolvers always match shader
    /// descriptor translations.
    fn select_covering_region(&self, host: u64, len: u64) -> Option<&AliasRegion> {
        if host == 0 || len == 0 {
            return None;
        }
        let mut best: Option<&AliasRegion> = None;
        for r in self.regions.iter().rev() {
            if !r.contains_host_range(host, len) {
                continue;
            }
            match best {
                None => best = Some(r),
                Some(b) if r.host_base > b.host_base => best = Some(r),
                Some(b) if r.host_base == b.host_base && r.len >= b.len => best = Some(r),
                Some(_) => {}
            }
        }
        best
    }

    /// Translate a host VA range `[host, host + len)` into a contiguous guest VA inside one synced
    /// [`AliasRegion`] (matching [`GuestAliasSpace::translate_range`] nearest-base, largest-len
    /// priority).
    pub fn host_range_to_guest(&self, host: u64, len: u64) -> Option<u64> {
        self.select_covering_region(host, len)
            .map(|r| r.guest_base + (host - r.host_base))
    }

    /// Translate `host` to `(guest_va, remaining_bytes_in_region)` from synced regions
    /// (matching [`GuestAliasSpace::translate_range_with_remaining`] priority).
    pub fn host_to_guest_with_remaining(&self, host: u64) -> Option<(u64, u64)> {
        self.select_covering_region(host, 1).map(|r| {
            let off = host - r.host_base;
            (r.guest_base + off, r.len - off)
        })
    }

    /// Resolve a contiguous guest VA span `[guest_va, guest_va + len)` against the `32 × 2 GiB`
    /// hardware **Sparse VA Chunk** array when sparse VA is active.
    ///
    /// Succeeds iff `sparse_va == true`, `len > 0`, the entire span lies inside ONE `2 GiB`
    /// **Sparse VA Chunk** (`chunk_idx < 32` and `(guest_va & 0x7FFF_FFFF) + len <= 2 GiB`), and
    /// every 64 KiB guest page covering `[guest_va, guest_va + len)` is currently bound in
    /// `sparse_bound` — seamlessly handling physically discontiguous ReBAR / **Spill Slab** tiles!
    pub fn resolve_sparse_guest_range(&self, guest_va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if !self.sparse_va || len == 0 || guest_va >= GUEST_SPACE_BYTES {
            return None;
        }
        let end_va = guest_va.checked_add(len)?;
        if end_va > GUEST_SPACE_BYTES {
            return None;
        }
        let chunk_idx = (guest_va >> SPARSE_CHUNK_SHIFT) as usize;
        let last_chunk_idx = ((end_va - 1) >> SPARSE_CHUNK_SHIFT) as usize;
        if chunk_idx >= SPARSE_CHUNK_COUNT {
            return None;
        }
        if chunk_idx != last_chunk_idx {
            if guest_va >= ((HIGH_FIRST as u64) << GUEST_PAGE_SHIFT) {
                self.note_high_window_2gib_crossing();
            }
            return None;
        }
        let first_gp = (guest_va >> GUEST_PAGE_SHIFT) as u32;
        let last_gp = ((end_va - 1) >> GUEST_PAGE_SHIFT) as u32;
        for gp in first_gp..=last_gp {
            if is_sparse_unmappable_guard(gp) || self.sparse_bound[gp as usize].is_none() {
                return None;
            }
        }
        let chunk_off = guest_va & (SPARSE_CHUNK_BYTES - 1);
        let buf = self.sparse_chunks[chunk_idx];
        let bda = self.sparse_chunk_bdas[chunk_idx] + chunk_off;
        Some((buf, chunk_off, bda))
    }

    /// Resolve the longest currently bound contiguous prefix of `[guest_va, guest_va + len)`
    /// inside a single `2 GiB` **Sparse VA Chunk**, returning
    /// `(chunk_buffer, in_chunk_offset, prefix_bytes)`.
    pub fn resolve_sparse_guest_prefix(&self, guest_va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if !self.sparse_va || len == 0 || guest_va >= GUEST_SPACE_BYTES {
            return None;
        }
        let chunk_idx = (guest_va >> SPARSE_CHUNK_SHIFT) as usize;
        if chunk_idx >= SPARSE_CHUNK_COUNT {
            return None;
        }
        let chunk_off = guest_va & (SPARSE_CHUNK_BYTES - 1);
        let max_in_chunk = (SPARSE_CHUNK_BYTES - chunk_off).min(len);
        let first_gp = (guest_va >> GUEST_PAGE_SHIFT) as u32;
        let last_gp = ((guest_va + max_in_chunk - 1) >> GUEST_PAGE_SHIFT) as u32;
        if is_sparse_unmappable_guard(first_gp) || self.sparse_bound[first_gp as usize].is_none() {
            return None;
        }
        let mut bound_end_gp = first_gp;
        for gp in (first_gp + 1)..=last_gp {
            if is_sparse_unmappable_guard(gp) || self.sparse_bound[gp as usize].is_none() {
                break;
            }
            bound_end_gp = gp;
        }
        let end_va = ((bound_end_gp as u64 + 1) << GUEST_PAGE_SHIFT).min(guest_va + max_in_chunk);
        let avail = end_va.saturating_sub(guest_va);
        if avail == 0 {
            return None;
        }
        if len > max_in_chunk && guest_va >= ((HIGH_FIRST as u64) << GUEST_PAGE_SHIFT) {
            self.note_high_window_2gib_crossing();
        }
        Some((self.sparse_chunks[chunk_idx], chunk_off, avail))
    }

    /// `true` if two sparse chunk subranges `(chunk_buf_a, off_a, len_a)` and
    /// `(chunk_buf_b, off_b, len_b)` share any underlying physical `(VkDeviceMemory, offset)` tile
    /// (catching `SPARSE_ALIASED` hazards inside batched `CopyBuffer` runs).
    pub fn sparse_chunk_ranges_physically_overlap(
        &self,
        buf_a: vk::Buffer,
        off_a: u64,
        len_a: u64,
        buf_b: vk::Buffer,
        off_b: u64,
        len_b: u64,
    ) -> bool {
        if !self.sparse_va || len_a == 0 || len_b == 0 {
            return false;
        }
        let Some(ca) = self.sparse_chunks.iter().position(|&b| b == buf_a) else {
            return false;
        };
        let Some(cb) = self.sparse_chunks.iter().position(|&b| b == buf_b) else {
            return false;
        };
        let Some(end_a) = off_a.checked_add(len_a) else {
            return true;
        };
        let Some(end_b) = off_b.checked_add(len_b) else {
            return true;
        };
        if end_a > SPARSE_CHUNK_BYTES || end_b > SPARSE_CHUNK_BYTES {
            return true;
        }
        let gp_a0 = ((ca as u32) << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT)) + ((off_a >> GUEST_PAGE_SHIFT) as u32);
        let gp_a1 = ((ca as u32) << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT)) + (((end_a - 1) >> GUEST_PAGE_SHIFT) as u32);
        let gp_b0 = ((cb as u32) << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT)) + ((off_b >> GUEST_PAGE_SHIFT) as u32);
        let gp_b1 = ((cb as u32) << (SPARSE_CHUNK_SHIFT - GUEST_PAGE_SHIFT)) + (((end_b - 1) >> GUEST_PAGE_SHIFT) as u32);
        if (gp_a1 - gp_a0) > 256 || (gp_b1 - gp_b0) > 256 {
            // Conservative fast bail for huge copies: split the CopyBuffer batch.
            return true;
        }
        for ga in gp_a0..=gp_a1 {
            let Some(ta) = self.sparse_bound.get(ga as usize).copied().flatten() else {
                continue;
            };
            for gb in gp_b0..=gp_b1 {
                if self.sparse_bound.get(gb as usize).copied().flatten() == Some(ta) {
                    return true;
                }
            }
        }
        false
    }

    /// Device address every unmapped entry holds.
    pub fn null_page_bda(&self) -> u64 {
        self.null_bda
    }

    /// Device address the sink page holds (absorbs out-of-range writes).
    pub fn sink_page_bda(&self) -> u64 {
        if self.sink == vk::Buffer::null() { 0 } else { self.bda(self.sink) }
    }

    /// Host address of guest address `guest` from the synced regions (latest region wins;
    /// ignores page remaps). Trace diagnostics only.
    pub fn guest_to_host(&self, guest: u64) -> Option<u64> {
        self.regions.iter().rev().find(|r| guest >= r.guest_base && guest - r.guest_base < r.len).map(|r| r.host_base + (guest - r.guest_base))
    }

    /// Guest address of host address `host` from the synced regions (matching
    /// [`GuestAliasSpace::translate`] nearest-base, largest-len priority; covers high-window
    /// `MEM_RESERVE` virtual reservations not present in `CANON_RADIX`).
    pub fn host_to_guest(&self, host: u64) -> Option<u64> {
        self.select_covering_region(host, 1)
            .map(|r| r.guest_base + (host - r.host_base))
    }

    /// Current entry of guest page `page` (read from CPU shadow mirror, avoiding WC VRAM reads).
    /// Returns raw `bda | ENTRY_TAGS` without the upper `CONTIG_RUN` field.
    pub fn entry(&self, page: u32) -> u64 {
        if self.sparse_va || page >= TABLE_PAGES {
            return self.null_bda;
        }
        self.cpu_entries[page as usize]
    }

    /// Current 6-bit `CONTIG_RUN` (`0..=63`) for guest page `page`.
    pub fn contig_run(&self, page: u32) -> u8 {
        if self.sparse_va || page >= TABLE_PAGES {
            return 0;
        }
        self.cpu_contig_runs[page as usize]
    }

    /// Current GPU-encoded entry for guest page `page`: `bda | ENTRY_TAGS | (run << 58)`.
    pub fn encoded_entry(&self, page: u32) -> u64 {
        if self.sparse_va || page >= TABLE_PAGES {
            return self.null_bda;
        }
        let idx = page as usize;
        self.cpu_entries[idx] | ((self.cpu_contig_runs[idx] as u64) << CONTIG_RUN_SHIFT)
    }

    fn alloc_id_of(&self, page: u32) -> u32 {
        if self.sparse_va || page >= TABLE_PAGES {
            return 0;
        }
        self.cpu_alloc_id[page as usize]
    }

    fn alloc_next_cpu_id(&mut self) -> u32 {
        let id = self.next_cpu_alloc_id;
        self.next_cpu_alloc_id = (self.next_cpu_alloc_id + 1) & !GPU_ORDERED_ALLOC_BIT;
        if self.next_cpu_alloc_id == 0 {
            self.next_cpu_alloc_id = 1;
        }
        id
    }

    fn alloc_next_gpu_id(&mut self) -> u32 {
        let id = self.next_gpu_alloc_id | GPU_ORDERED_ALLOC_BIT;
        self.next_gpu_alloc_id = (self.next_gpu_alloc_id + 1) & !GPU_ORDERED_ALLOC_BIT;
        if self.next_gpu_alloc_id == 0 {
            self.next_gpu_alloc_id = 1;
        }
        id
    }

    /// Recompute `cpu_contig_runs` for mutated pages `[lo, hi)` and up to `CONTIG_RUN_MAX`
    /// preceding pages `[lo.saturating_sub(63), lo)`. Returns `(dirty_lo, hi)` where `dirty_lo`
    /// is the lowest page index that was mutated or whose `CONTIG_RUN` changed.
    fn recompute_contig_runs(&mut self, lo: u32, hi: u32) -> (u32, u32) {
        let lo = lo.min(TABLE_PAGES);
        let hi = hi.min(TABLE_PAGES);
        if lo >= hi {
            return (lo, lo);
        }
        let scan_lo = lo.saturating_sub(CONTIG_RUN_MAX as u32);
        let mut dirty_lo = lo;
        for p in (scan_lo..hi).rev() {
            let idx = p as usize;
            let cur_entry = self.cpu_entries[idx];
            let cur_aid = self.cpu_alloc_id[idx];
            let cur_addr = cur_entry & ENTRY_ADDR_MASK;
            let new_run: u8 = if cur_aid != 0 && cur_addr != 0 && cur_addr != self.null_bda && p + 1 < TABLE_PAGES {
                let next_idx = idx + 1;
                let next_entry = self.cpu_entries[next_idx];
                let next_aid = self.cpu_alloc_id[next_idx];
                let next_addr = next_entry & ENTRY_ADDR_MASK;
                if next_aid == cur_aid
                    && (cur_entry & ENTRY_TAGS) == (next_entry & ENTRY_TAGS)
                    && next_addr == cur_addr.wrapping_add(GUEST_PAGE_SIZE)
                {
                    self.cpu_contig_runs[next_idx].saturating_add(1).min(CONTIG_RUN_MAX)
                } else {
                    0
                }
            } else {
                0
            };
            if p < lo {
                if self.cpu_contig_runs[idx] == new_run {
                    // `p`'s entry, `alloc_id`, and `CONTIG_RUN` are all unchanged, so no earlier
                    // page `< p` can be affected.
                    break;
                }
                dirty_lo = p;
            }
            self.cpu_contig_runs[idx] = new_run;
        }
        (dirty_lo, hi)
    }

    /// Recompute `CONTIG_RUN` across a set of mutated `[lo, hi)` intervals (processing highest
    /// intervals first so adjacent runs propagate accurately) and return sorted, disjoint
    /// `[dirty_lo, dirty_hi)` GPU update spans.
    fn finalize_dirty_spans(&mut self, mut mutated: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
        if mutated.is_empty() {
            return Vec::new();
        }
        mutated.sort_unstable();
        let mut merged_mut: Vec<(u32, u32)> = Vec::with_capacity(mutated.len());
        for (lo, hi) in mutated {
            let lo = lo.min(TABLE_PAGES);
            let hi = hi.min(TABLE_PAGES);
            if lo >= hi {
                continue;
            }
            if let Some(last) = merged_mut.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
            } else {
                merged_mut.push((lo, hi));
            }
        }
        let mut dirty: Vec<(u32, u32)> = Vec::with_capacity(merged_mut.len());
        for &(lo, hi) in merged_mut.iter().rev() {
            let (dlo, dhi) = self.recompute_contig_runs(lo, hi);
            if dlo < dhi {
                dirty.push((dlo, dhi));
            }
        }
        dirty.sort_unstable();
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(dirty.len());
        for (lo, hi) in dirty {
            if let Some(last) = out.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
            } else {
                out.push((lo, hi));
            }
        }
        out
    }

    pub fn mapped_pages(&self) -> u64 {
        self.mapped_pages
    }

    /// Regions that could not be imported (their pages read the null page).
    pub fn failures(&self) -> &[String] {
        &self.failures
    }

    /// Regions imported rounded up to whole 64 KiB guest pages.
    pub fn padded_regions(&self) -> u64 {
        self.padded_regions
    }

    fn set_pages(&mut self, first: u32, count: u32, bda: u64) {
        if self.sparse_va || self.entries.is_null() || count == 0 || first >= TABLE_PAGES {
            return;
        }
        let end = first.saturating_add(count).min(TABLE_PAGES);
        let raw_base = bda & !CONTIG_RUN_MASK;
        let aid = self.alloc_next_cpu_id();
        for i in 0..(end - first) {
            let p = (first + i) as usize;
            // Append-only `GuestAliasSpace` pages are never owned by GPU-ordered remaps.
            debug_assert_eq!(
                self.cpu_alloc_id[p] & GPU_ORDERED_ALLOC_BIT,
                0,
                "set_pages must not overwrite GPU-ordered page {p}"
            );
            let val = raw_base + i as u64 * GUEST_PAGE_SIZE;
            assert_eq!(val >> 48, 0, "VkPageTable BDA exceeds 48 bits: {val:#x}");
            self.cpu_entries[p] = val;
            self.cpu_alloc_id[p] = if (val & ENTRY_ADDR_MASK) == self.null_bda { 0 } else { aid };
            self.mapped_pages += 1;
        }
        let (dirty_lo, dirty_hi) = self.recompute_contig_runs(first, end);
        for p in dirty_lo..dirty_hi {
            // Never host-write a preceding page owned by a GPU-ordered command-stream update.
            if p < first && (self.cpu_alloc_id[p as usize] & GPU_ORDERED_ALLOC_BIT) != 0 {
                continue;
            }
            let encoded = self.encoded_entry(p);
            unsafe { self.entries.add(p as usize).write(encoded) };
        }
    }

    /// Apply `remaps` to CPU page-table state (including GPU-ordered `cpu_alloc_id` and
    /// `CONTIG_RUN` recomputation over `[lo.saturating_sub(63)..hi]`), returning
    /// `(dirty_gpu_spans, remapped_pages, unresolved_pages)`.
    ///
    /// Backing-allocation soundness:
    /// - `src_page != 0` copies preserve provenance by mapping each distinct source `alloc_id`
    ///   (from a proven single-`VkBuffer` import) to a fresh GPU-ordered `alloc_id` (`bit 31 = 1`),
    ///   keeping GPU-ordered entries strictly disjoint from CPU-mapped `set_pages` entries.
    /// - `src_host != 0` remaps carry `(bda, region_id)` from `HostMemoryImporter` and map each
    ///   distinct `region_id` in the batch to a fresh GPU-ordered `alloc_id`, so contiguous 64 KiB
    ///   pages from the same `VkBuffer` import automatically get full `CONTIG_RUN` coalescing while
    ///   never merging across distinct `VkBuffer` imports.
    fn apply_remaps_cpu(
        &mut self,
        remaps: &[crate::frame::GuestPageRemap],
        host_bda: &dyn Fn(u64) -> Option<(u64, u32)>,
    ) -> (Vec<(u32, u32)>, u64, u64) {
        if self.sparse_va {
            return (Vec::new(), 0, 0);
        }
        #[derive(Clone, Copy)]
        enum RemapAlloc {
            Null,
            Inherit(u32),
            HostRegion(u32),
        }
        let mut mutated: Vec<(u32, u32)> = Vec::with_capacity(remaps.len());
        let mut remapped = 0u64;
        let mut unresolved = 0u64;
        // Map each inherited source `alloc_id` and each `HostMemoryImporter` `region_id` to
        // separate fresh GPU-ordered `alloc_id`s for this batch so same-buffer pages keep full
        // `CONTIG_RUN` while remaining strictly disjoint across buffers and writer domains.
        let mut inherited_gpu_aids: BTreeMap<u32, u32> = BTreeMap::new();
        let mut host_region_gpu_aids: BTreeMap<u32, u32> = BTreeMap::new();

        for r in remaps {
            let n = r.count.min(TABLE_PAGES.saturating_sub(r.dst_page));
            if n == 0 {
                continue;
            }
            let items: Vec<(u64, RemapAlloc)> = if r.src_host != 0 {
                let first = host_bda(r.src_host);
                let last = if r.constant {
                    first
                } else {
                    host_bda(r.src_host + (n as u64 - 1) * GUEST_PAGE_SIZE)
                };
                let linear = matches!(
                    (first, last),
                    (Some((a, reg_a)), Some((b, reg_b)))
                        if r.constant || (reg_a == reg_b && b == a + (n as u64 - 1) * GUEST_PAGE_SIZE)
                );
                (0..n as u64)
                    .map(|i| {
                        let v = if r.constant {
                            first
                        } else if linear {
                            first.map(|(a, reg)| (a + i * GUEST_PAGE_SIZE, reg))
                        } else {
                            host_bda(r.src_host + i * GUEST_PAGE_SIZE)
                        };
                        match v {
                            Some((bda, reg_id)) => (bda & !CONTIG_RUN_MASK, RemapAlloc::HostRegion(reg_id)),
                            None => {
                                unresolved += 1;
                                (self.null_bda, RemapAlloc::Null)
                            }
                        }
                    })
                    .collect()
            } else {
                (0..n)
                    .map(|i| match (r.src_page, r.constant) {
                        (0, _) => (self.null_bda, RemapAlloc::Null),
                        (s, true) => (self.entry(s), RemapAlloc::Inherit(self.alloc_id_of(s))),
                        (s, false) => {
                            let sp = s.saturating_add(i);
                            (self.entry(sp), RemapAlloc::Inherit(self.alloc_id_of(sp)))
                        }
                    })
                    .collect()
            };
            let first = r.dst_page;
            let end = first.saturating_add(items.len() as u32).min(TABLE_PAGES);
            for (i, (val, alloc)) in items.into_iter().enumerate() {
                let p = first as usize + i;
                if p >= TABLE_PAGES as usize {
                    break;
                }
                let raw = val & !CONTIG_RUN_MASK;
                assert_eq!(raw >> 48, 0, "VkPageTable remap BDA exceeds 48 bits: {raw:#x}");
                let addr = raw & ENTRY_ADDR_MASK;
                let aid = match alloc {
                    RemapAlloc::Null => 0,
                    RemapAlloc::Inherit(src_aid) => {
                        if addr == 0 || addr == self.null_bda || src_aid == 0 {
                            0
                        } else if let Some(&mapped) = inherited_gpu_aids.get(&src_aid) {
                            mapped
                        } else {
                            let fresh = self.alloc_next_gpu_id();
                            inherited_gpu_aids.insert(src_aid, fresh);
                            fresh
                        }
                    }
                    RemapAlloc::HostRegion(reg_id) => {
                        if addr == 0 || addr == self.null_bda {
                            0
                        } else if let Some(&mapped) = host_region_gpu_aids.get(&reg_id) {
                            mapped
                        } else {
                            let fresh = self.alloc_next_gpu_id();
                            host_region_gpu_aids.insert(reg_id, fresh);
                            fresh
                        }
                    }
                };
                self.cpu_entries[p] = raw;
                self.cpu_alloc_id[p] = aid;
                remapped += 1;
            }
            if first < end {
                mutated.push((first, end));
            }
        }
        if mutated.is_empty() {
            return (Vec::new(), 0, unresolved);
        }
        let spans = self.finalize_dirty_spans(mutated);
        (spans, remapped, unresolved)
    }

    /// Apply direct `(guest_page, raw_entry)` updates to CPU page-table state (including
    /// GPU-ordered `cpu_alloc_id` and `CONTIG_RUN` recomputation over `[lo.saturating_sub(63)..hi]`),
    /// returning sorted, disjoint GPU update spans.
    ///
    /// When `mirror` is supplied, pages whose BDA lies inside a [`VramMirrorPool`] ReBAR or Spill
    /// Slab map each distinct `slab_id` to a shared GPU-ordered `alloc_id` for this batch so
    /// contiguous same-slab updates preserve `CONTIG_RUN` while never merging across distinct
    /// slabs or between ReBAR and Spill Slabs.
    fn apply_direct_updates_cpu(
        &mut self,
        entries: &[(u32, u64)],
        mirror: Option<&VramMirrorPool>,
    ) -> (Vec<(u32, u32)>, u64) {
        if self.sparse_va {
            return (Vec::new(), 0);
        }
        let mut by_page: BTreeMap<u32, u64> = BTreeMap::new();
        for &(p, bda) in entries {
            if p < TABLE_PAGES && bda != 0 {
                let raw = bda & !CONTIG_RUN_MASK;
                debug_assert_eq!(raw >> 48, 0, "VkPageTable direct BDA exceeds 48 bits: {raw:#x}");
                if (raw >> 48) == 0 {
                    by_page.insert(p, raw);
                }
            }
        }
        if by_page.is_empty() {
            return (Vec::new(), 0);
        }
        let mut mutated: Vec<(u32, u32)> = Vec::new();
        let mut updated = 0u64;
        let mut slab_gpu_aids: BTreeMap<u32, u32> = BTreeMap::new();
        for (p, raw) in by_page {
            let addr = raw & ENTRY_ADDR_MASK;
            let (final_raw, aid) = if addr == 0 || addr == self.null_bda {
                (raw, 0)
            } else if let Some(slab_id) = mirror.and_then(|m| m.slab_id_for_bda(addr)) {
                let tags = if (raw & ENTRY_TAGS) != 0 {
                    raw & ENTRY_TAGS
                } else {
                    self.cpu_entries[p as usize] & ENTRY_TAGS
                };
                let aid = *slab_gpu_aids.entry(slab_id).or_insert_with(|| self.alloc_next_gpu_id());
                (addr | tags, aid)
            } else {
                (raw, self.alloc_next_gpu_id())
            };
            self.cpu_entries[p as usize] = final_raw;
            self.cpu_alloc_id[p as usize] = aid;
            updated += 1;
            match mutated.last_mut() {
                Some((_, hi)) if *hi == p => *hi = p + 1,
                _ => mutated.push((p, p + 1)),
            }
        }
        let spans = self.finalize_dirty_spans(mutated);
        (spans, updated)
    }

    /// Emit `vkCmdUpdateBuffer` for sorted, disjoint `[lo, hi)` spans inside one Sync2 barrier
    /// bracket.
    fn record_gpu_spans(&self, cmd: vk::CommandBuffer, spans: &[(u32, u32)]) -> u64 {
        if self.sparse_va || self.table == vk::Buffer::null() || spans.is_empty() {
            return 0;
        }
        let d = &self.device;
        let barrier = |src_stage, src_access, dst_stage, dst_access| {
            [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(self.table)
                .offset(0)
                .size(vk::WHOLE_SIZE)]
        };
        // Earlier table writes (another remap batch) are ordered too: m6 p3a3 d12 had
        // SYNC-HAZARD-WRITE-AFTER-WRITE between two batches' `vkCmdUpdateBuffer`.
        let before = barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&before)) };
        let max_entries = (MAX_UPDATE_BYTES / 8) as u32;
        let mut written = 0u64;
        let mut bytes: Vec<u8> = Vec::new();
        for &(lo, hi) in spans {
            let mut cur = lo;
            while cur < hi {
                let chunk_end = (cur + max_entries).min(hi);
                let count = (chunk_end - cur) as usize;
                bytes.clear();
                bytes.reserve(count * 8);
                for p in cur..chunk_end {
                    bytes.extend_from_slice(&self.encoded_entry(p).to_le_bytes());
                }
                let offset = cur as u64 * 8;
                unsafe { d.cmd_update_buffer(cmd, self.table, offset, &bytes) };
                written += count as u64;
                cur = chunk_end;
            }
        }
        let after = barrier(
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&after)) };
        written
    }

    /// Record `remaps` into `cmd` (outside any render pass): a barrier that orders every earlier
    /// read of the table before the writes, `vkCmdUpdateBuffer` per disjoint dirty span (including
    /// predecessor `CONTIG_RUN` updates up to 63 pages before each mutated range), and a barrier
    /// that makes the new entries visible to every later command. Returns the number of remapped
    /// pages (excluding predecessor `CONTIG_RUN` rewrites).
    pub fn record_remaps(
        &mut self,
        cmd: vk::CommandBuffer,
        remaps: &[crate::frame::GuestPageRemap],
        host_bda: &dyn Fn(u64) -> Option<(u64, u32)>,
    ) -> u64 {
        let (spans, remapped, unresolved) = self.apply_remaps_cpu(remaps, host_bda);
        self.unresolved_remap_pages += unresolved;
        let _written = self.record_gpu_spans(cmd, &spans);
        self.remapped_pages += remapped;
        remapped
    }

    /// Record `remaps` into `cmd` while mirroring non-constant `src_host != 0` pages into the
    /// unified physical-page-keyed [`VramMirrorPool`] via GPU `vkCmdCopyBuffer` + Sync2 barriers
    /// so streamed buffers are read from GDDR6 ReBAR with full `CONTIG_RUN` coalescing and exact
    /// physical-page aliasing across both low-space synced regions and high-window remaps.
    ///
    /// When `mirror.is_enabled()` is `false` (`HAMLET_VRAM_MIRROR=0`), detaches any overwritten
    /// BVH mirror aliases and delegates directly to [`Self::record_remaps`] for exact Phase 4D-4C
    /// host-import parity.
    pub fn record_remaps_with_mirror(
        &mut self,
        cmd: vk::CommandBuffer,
        remaps: &[crate::frame::GuestPageRemap],
        host_buf: &dyn Fn(u64, u64) -> Option<(vk::Buffer, u64, u64, u32, bool)>,
        mirror: &VramMirrorPool,
    ) -> u64 {
        if self.sparse_va {
            return 0;
        }
        if !mirror.is_enabled() {
            if mirror.is_bvh_enabled() {
                for r in remaps {
                    let n = r.count.min(TABLE_PAGES.saturating_sub(r.dst_page));
                    if n > 0 {
                        mirror.detach_guest_pages_sync(r.dst_page, n);
                    }
                }
            }
            return self.record_remaps(cmd, remaps, &|h| {
                host_buf(h, 1).map(|(_, _, bda, reg, _)| (bda, reg))
            });
        }
        let mut copies: Vec<MirrorDmaCopy> = Vec::new();
        let mut mutated: Vec<(u32, u32)> = Vec::with_capacity(remaps.len());
        let mut remapped = 0u64;
        let mut unresolved = 0u64;
        let mut inherited_gpu_aids: BTreeMap<u32, u32> = BTreeMap::new();
        let mut host_region_gpu_aids: BTreeMap<u32, u32> = BTreeMap::new();
        let mut mirror_slab_gpu_aids: BTreeMap<u32, u32> = BTreeMap::new();

        let encode_host_fallback = |pt: &mut Self,
                                    aids: &mut BTreeMap<u32, u32>,
                                    src_bda: u64,
                                    src_reg: u32|
         -> (u64, u32) {
            let raw = src_bda & !CONTIG_RUN_MASK;
            debug_assert_eq!(raw >> 48, 0, "VkPageTable remap BDA exceeds 48 bits: {raw:#x}");
            let addr = raw & ENTRY_ADDR_MASK;
            let aid = if addr == 0 || addr == pt.null_bda || (raw >> 48) != 0 {
                0
            } else {
                *aids.entry(src_reg).or_insert_with(|| pt.alloc_next_gpu_id())
            };
            if (raw >> 48) != 0 { (pt.null_bda, 0) } else { (raw, aid) }
        };

        for r in remaps {
            let n = r.count.min(TABLE_PAGES.saturating_sub(r.dst_page));
            if n == 0 {
                continue;
            }
            let first = r.dst_page;
            let end = first + n;

            if r.src_host != 0 && (!r.constant || n == 1) {
                let aligned = (r.src_host & (GUEST_PAGE_SIZE - 1)) == 0;
                let resolved: Vec<Option<(vk::Buffer, u64, u64, u32, bool)>> =
                    if let Some((src_buf, src_off0, src_bda0, src_reg, already_vram)) =
                        host_buf(r.src_host, n as u64 * GUEST_PAGE_SIZE)
                    {
                        (0..n as u64)
                            .map(|i| {
                                let d = i * GUEST_PAGE_SIZE;
                                Some((src_buf, src_off0 + d, src_bda0 + d, src_reg, already_vram))
                            })
                            .collect()
                    } else {
                        (0..n as u64)
                            .map(|i| host_buf(r.src_host + i * GUEST_PAGE_SIZE, GUEST_PAGE_SIZE))
                            .collect()
                    };

                let (bound_slots, extra_alias_updates) = if aligned {
                    let regions_snapshot = &self.regions;
                    mirror.remap_bind_phys_run(
                        first,
                        r.src_host >> GUEST_PAGE_SHIFT,
                        &resolved,
                        &|raw_hp| Self::synced_guest_pages_in_regions(regions_snapshot, raw_hp),
                        &mut copies,
                    )
                } else {
                    mirror.detach_guest_pages_sync(first, n);
                    (vec![None; n as usize], Vec::new())
                };

                for i in 0..n as usize {
                    let dp = first + i as u32;
                    if let Some(bound) = bound_slots[i] {
                        let aid = *mirror_slab_gpu_aids
                            .entry(bound.slab_id)
                            .or_insert_with(|| self.alloc_next_gpu_id());
                        self.cpu_entries[dp as usize] = bound.bda;
                        self.cpu_alloc_id[dp as usize] = aid;
                    } else if let Some((_, _, src_bda, src_reg, _)) = resolved[i] {
                        let (raw, aid) = encode_host_fallback(self, &mut host_region_gpu_aids, src_bda, src_reg);
                        self.cpu_entries[dp as usize] = raw;
                        self.cpu_alloc_id[dp as usize] = aid;
                    } else {
                        self.cpu_entries[dp as usize] = self.null_bda;
                        self.cpu_alloc_id[dp as usize] = 0;
                        unresolved += 1;
                    }
                    remapped += 1;
                }
                // Redirect any already-synced low-space aliases of promoted physical pages so
                // low-space and high-window aliases always observe the exact same mirror slot.
                for (alias_gp, bound) in extra_alias_updates {
                    if alias_gp < TABLE_PAGES {
                        let tags = self.cpu_entries[alias_gp as usize] & ENTRY_TAGS;
                        let aid = *mirror_slab_gpu_aids
                            .entry(bound.slab_id)
                            .or_insert_with(|| self.alloc_next_gpu_id());
                        self.cpu_entries[alias_gp as usize] = bound.bda | tags;
                        self.cpu_alloc_id[alias_gp as usize] = aid;
                        mutated.push((alias_gp, alias_gp + 1));
                    }
                }
            } else if r.src_host != 0 {
                // Constant fill page: if canonical physical page is already resident, share it;
                // otherwise point directly to the single host page (always `CONTIG_RUN == 0`).
                let aligned = (r.src_host & (GUEST_PAGE_SIZE - 1)) == 0;
                if aligned
                    && let Some(bound) =
                        mirror.remap_bind_constant_phys(first, n, r.src_host >> GUEST_PAGE_SHIFT)
                {
                    let aid = *mirror_slab_gpu_aids
                        .entry(bound.slab_id)
                        .or_insert_with(|| self.alloc_next_gpu_id());
                    for dp in first..end {
                        self.cpu_entries[dp as usize] = bound.bda;
                        self.cpu_alloc_id[dp as usize] = aid;
                        remapped += 1;
                    }
                } else {
                    if !aligned {
                        mirror.detach_guest_pages_sync(first, n);
                    }
                    if let Some((_, _, src_bda, src_reg, _)) = host_buf(r.src_host, GUEST_PAGE_SIZE) {
                        let (raw, aid) = encode_host_fallback(self, &mut host_region_gpu_aids, src_bda, src_reg);
                        for dp in first..end {
                            self.cpu_entries[dp as usize] = raw;
                            self.cpu_alloc_id[dp as usize] = aid;
                            remapped += 1;
                        }
                    } else {
                        for dp in first..end {
                            self.cpu_entries[dp as usize] = self.null_bda;
                            self.cpu_alloc_id[dp as usize] = 0;
                            unresolved += 1;
                            remapped += 1;
                        }
                    }
                }
            } else if r.src_page != 0 {
                // Snapshot source entries BEFORE updating `cpu_entries` or detaching `dst_page`
                // so overlapping `src_page`/`dst_page` copies never observe overwritten state.
                let src_items: Vec<(u64, u32)> = (0..n)
                    .map(|i| {
                        let sp = if r.constant { r.src_page } else { r.src_page.saturating_add(i) };
                        (self.entry(sp), self.alloc_id_of(sp))
                    })
                    .collect();
                let bound_slots = mirror.remap_copy_guest_pages(first, r.src_page, n, r.constant);
                for (i, (val, src_aid)) in src_items.into_iter().enumerate() {
                    let dp = first + i as u32;
                    if let Some(bound) = bound_slots[i] {
                        let aid = *mirror_slab_gpu_aids
                            .entry(bound.slab_id)
                            .or_insert_with(|| self.alloc_next_gpu_id());
                        self.cpu_entries[dp as usize] = bound.bda | (val & ENTRY_TAGS);
                        self.cpu_alloc_id[dp as usize] = aid;
                    } else {
                        let raw = val & !CONTIG_RUN_MASK;
                        debug_assert_eq!(raw >> 48, 0, "VkPageTable remap BDA exceeds 48 bits: {raw:#x}");
                        let addr = raw & ENTRY_ADDR_MASK;
                        let aid = if addr == 0 || addr == self.null_bda || src_aid == 0 || (raw >> 48) != 0 {
                            0
                        } else {
                            *inherited_gpu_aids
                                .entry(src_aid)
                                .or_insert_with(|| self.alloc_next_gpu_id())
                        };
                        self.cpu_entries[dp as usize] = if (raw >> 48) != 0 { self.null_bda } else { raw };
                        self.cpu_alloc_id[dp as usize] = aid;
                    }
                    remapped += 1;
                }
            } else {
                // `src_page == 0 && src_host == 0`: unmap to null page and detach mirror aliases.
                mirror.detach_guest_pages_sync(first, n);
                for dp in first..end {
                    self.cpu_entries[dp as usize] = self.null_bda;
                    self.cpu_alloc_id[dp as usize] = 0;
                    remapped += 1;
                }
            }

            mutated.push((first, end));
        }

        record_dma_copies_with_barriers(&self.device, cmd, &copies);
        let spans = self.finalize_dirty_spans(mutated);
        self.unresolved_remap_pages += unresolved;
        let _written = self.record_gpu_spans(cmd, &spans);
        self.remapped_pages += remapped;
        remapped
    }

    pub(crate) fn synced_guest_pages_for_host_page(&self, raw_host_page: u64) -> Vec<u32> {
        Self::synced_guest_pages_in_regions(&self.regions, raw_host_page)
    }

    fn synced_guest_pages_in_regions(regions: &[AliasRegion], raw_host_page: u64) -> Vec<u32> {
        let Some(host_va) = raw_host_page.checked_shl(GUEST_PAGE_SHIFT) else {
            return Vec::new();
        };
        if host_va == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for r in regions {
            if !r.virtual_only && r.contains_host_range(host_va, GUEST_PAGE_SIZE) {
                let gva = r.guest_base + (host_va - r.host_base);
                let gp = (gva >> GUEST_PAGE_SHIFT) as u32;
                if gp >= GUARD_PAGES && gp < TABLE_PAGES && !out.contains(&gp) {
                    out.push(gp);
                }
            }
        }
        out
    }

    /// Record direct `(guest_page, bda)` page-table overrides in command-stream order using the
    /// exact same Sync2 barriers and `CONTIG_RUN` maintenance as [`Self::record_remaps`].
    pub fn record_direct_updates(&mut self, cmd: vk::CommandBuffer, entries: &[(u32, u64)]) -> u64 {
        let (spans, updated) = self.apply_direct_updates_cpu(entries, None);
        let _written = self.record_gpu_spans(cmd, &spans);
        self.remapped_pages += updated;
        updated
    }

    /// Like [`Self::record_direct_updates`], resolving [`VramMirrorPool`] slab identity so
    /// contiguous same-slab ReBAR or Spill Slab updates preserve `CONTIG_RUN`.
    pub fn record_direct_updates_with_mirror(
        &mut self,
        cmd: vk::CommandBuffer,
        entries: &[(u32, u64)],
        mirror: &VramMirrorPool,
    ) -> u64 {
        let (spans, updated) = self.apply_direct_updates_cpu(entries, Some(mirror));
        let _written = self.record_gpu_spans(cmd, &spans);
        self.remapped_pages += updated;
        updated
    }

    /// Device-loss diagnosis (m6 p3c §3.5.1): every page entry that is neither the zero page,
    /// the write sink, an imported host window, nor a [`VramMirrorPool`] ReBAR/Spill slab
    /// (`(page, entry)`, at most `max`), plus the number of entries checked. Reads `cpu_entries`
    /// so it never reads write-combined ReBAR VRAM.
    pub fn scan_entries(
        &self,
        importer: &HostMemoryImporter,
        mirror: Option<&VramMirrorPool>,
        max: usize,
    ) -> (Vec<(u32, u64)>, u32) {
        let mut bad = Vec::new();
        if self.entries.is_null() {
            return (bad, 0);
        }
        let sink = unsafe { self.entries.add(SINK_ENTRY as usize).read() };
        for page in 0..TABLE_ENTRIES {
            let e = match page {
                SINK_ENTRY => sink,
                NULL_ENTRY => unsafe { self.entries.add(NULL_ENTRY as usize).read() },
                p => self.cpu_entries[p as usize],
            };
            let addr = e & !ENTRY_TAGS;
            let ok = match page {
                SINK_ENTRY => e == sink && e != 0,
                NULL_ENTRY => e == self.null_bda,
                _ => {
                    e == self.null_bda
                        || e == sink
                        || importer.bda_in_import(addr)
                        || mirror.is_some_and(|p| p.bda_in_pool(addr))
                }
            };
            if !ok && bad.len() < max {
                bad.push((page, e));
            }
        }
        (bad, TABLE_ENTRIES)
    }

    /// Entries written by [`Self::record_remaps`] so far.
    pub fn remapped_pages(&self) -> u64 {
        self.remapped_pages
    }

    /// Remapped pages whose host source could not be resolved (see [`Self::record_remaps`]).
    pub fn unresolved_remap_pages(&self) -> u64 {
        self.unresolved_remap_pages
    }

    /// Import and map every region of `regions` not mapped yet (`regions` must be the same
    /// append-only list each call, e.g. [`GuestAliasSpace::regions`]). Returns the number of
    /// newly mapped regions. Regions are imported in strictly non-overlapping `SYNC_IMPORT_CHUNK`
    /// (`64 MiB`) tiles; any unbacked pages keep reading the null page.
    pub fn sync(&mut self, vk: &VkContext, importer: &mut HostMemoryImporter, regions: &[AliasRegion]) -> usize {
        self.sync_with_mirror(vk, importer, regions, None)
    }

    pub fn sync_with_mirror(
        &mut self,
        vk: &VkContext,
        importer: &mut HostMemoryImporter,
        regions: &[AliasRegion],
        mirror: Option<&VramMirrorPool>,
    ) -> usize {
        let start = self.synced.min(regions.len());
        self.regions.extend_from_slice(&regions[start..]);
        if self.sparse_va {
            let Some(pool) = mirror.filter(|p| p.is_enabled()) else {
                self.synced = regions.len();
                return regions.len() - start;
            };
            // Drain any pre-existing mirror bind updates first so ordering stays chronological and
            // `sync_with_mirror` never leaves duplicate/stale entries queued in `pool`.
            let pre_pending = pool.take_pending_sparse_binds();
            if !pre_pending.is_empty() {
                self.queue_sparse_updates(&pre_pending);
            }
            let mut pad_scratch = vec![0u8; GUEST_PAGE_SIZE as usize];
            let mut already_attached_binds: Vec<(u32, SparsePageTarget)> = Vec::new();
            for r in &regions[start..] {
                if r.virtual_only {
                    // Virtual high-window reservation: pages stay unbound until remapped.
                    continue;
                }
                // Bind all adopted and non-adopted pages immediately as required (`vkQueueBindSparse`
                // costs only ~6 µs per coalesced entry whereas deferring adopted pages leaves
                // descriptor-table-accessed vertex/morph buffers unbound and reading 0.0).
                let unaligned_host = (r.host_base & (GUEST_PAGE_SIZE - 1)) != 0;
                let total_pages = r.page_count();
                let first_gp = r.first_page();
                let mut region_binds: Vec<(u32, SparsePageTarget)> =
                    Vec::with_capacity(total_pages as usize);
                for page_i in 0..total_pages {
                    let gp = first_gp.saturating_add(page_i);
                    if is_sparse_unmappable_guard(gp) {
                        continue;
                    }
                    let off = page_i as u64 * GUEST_PAGE_SIZE;
                    let host_addr = r.host_base + off;
                    let page_len = GUEST_PAGE_SIZE.min(r.len.saturating_sub(off));
                    if page_len == 0 {
                        continue;
                    }
                    let raw_hp = host_addr >> GUEST_PAGE_SHIFT;
                    let canon_key = pool.canonical_key(raw_hp);
                    let canon_va = canon_key.0 << GUEST_PAGE_SHIFT;
                    if !unaligned_host {
                        // `RebarSlabPool` already backs title-owned `D3D12_HEAP_TYPE_DEFAULT`
                        // committed resources directly in native `DEVICE_LOCAL` ReBAR
                        // `VkDeviceMemory` (never `VK_EXT_external_memory_host`). Zero-copy
                        // binding into the Sparse VA Chunk avoids duplicating them into a second
                        // `VramMirrorPool` ReBAR slab; detach any stale mirror reverse mapping so
                        // later mirror eviction/demotion cannot overwrite this binding.
                        if let Some((mem, mem_off)) = importer.lookup_native_rebar_page(host_addr) {
                            pool.detach_guest_pages_sync(gp, 1);
                            region_binds.push((gp, SparsePageTarget::new(mem, mem_off)));
                            self.mapped_pages += 1;
                            continue;
                        }
                        let full_page_safe = page_len == GUEST_PAGE_SIZE
                            || pool.lookup_native_binding_by_host_page(raw_hp).is_some()
                            || (crate::own_ranges::overlap(host_addr, GUEST_PAGE_SIZE).is_none()
                                && crate::host_mem::host_window_importable(host_addr, GUEST_PAGE_SIZE));
                        if full_page_safe {
                            let binding = pool.ensure_native_backing_for_page_ex(
                                raw_hp,
                                &[gp],
                                false,
                                r.adopted && crate::vram_mirror::m7_v25_opt_enabled(),
                                &|dst| {
                                    (canon_va != 0 && try_read_host_bytes(canon_va, dst))
                                        || try_read_host_bytes(host_addr, dst)
                                },
                            );
                            if let Some(b) = binding {
                                region_binds.push((gp, SparsePageTarget::from(b)));
                                self.mapped_pages += 1;
                            }
                            continue;
                        }
                    }
                    // Rare sub-64-KiB tail (whose enclosing 64 KiB page cannot be safely shared)
                    // or non-64-KiB-aligned host view: copy `[host_addr..+page_len)` into offset 0
                    // of an aligned 64 KiB native Vulkan slot with zero-padded tail (routes to
                    // Spill when `image_excluded` or `gpu_write_excluded` so sparse pages are
                    // never left `VK_NULL_HANDLE`). Try `overlay_mirrored_reads` / canonical
                    // `cpu_view` / fault-free host read so `PAGE_NOACCESS` mirrored pages are
                    // never missed.
                    let payload = &mut pad_scratch[..page_len as usize];
                    let canon_sub = canon_va.saturating_add(host_addr & (GUEST_PAGE_SIZE - 1));
                    let loaded = pool.overlay_mirrored_reads(host_addr, payload)
                        || (canon_va != 0
                            && (host_addr & (GUEST_PAGE_SIZE - 1)) + page_len <= GUEST_PAGE_SIZE
                            && try_read_host_bytes(canon_sub, payload))
                        || try_read_host_bytes(host_addr, payload);
                    if loaded
                        && let Some(b) = pool.allocate_padded_host_view(gp, host_addr, payload)
                    {
                        region_binds.push((gp, SparsePageTarget::from(b)));
                        self.padded_regions += 1;
                        self.mapped_pages += 1;
                    }
                }
                already_attached_binds.extend(region_binds);
            }
            let new_pending = pool.take_pending_sparse_binds();
            for u in &new_pending {
                let target = u.binding.map(SparsePageTarget::from);
                self.queue_sparse_bind(u.guest_page, target);
            }
            for (gp, target) in already_attached_binds {
                if self.sparse_bound[gp as usize] != Some(target) {
                    self.queue_sparse_bind(gp, Some(target));
                }
            }
            self.synced = regions.len();
            return regions.len() - start;
        }
        for r in &regions[start..] {
            if r.virtual_only {
                // Nothing to import: page remaps fill its entries.
                continue;
            }
            // A page-table entry maps a whole 64 KiB guest page: a region whose length is not a
            // multiple of that leaves its last page partly unbacked, and a shader reading past
            // the region's end (in bounds on the console, where the next bytes are other title
            // memory) faults. Import whole pages when the tail is committed host memory
            // (m6 p3a2 run b3: READ_INVALID 0x6000 bytes past a 0x5dc8000-byte region).
            let padded = r.len.next_multiple_of(GUEST_PAGE_SIZE);
            let pad_is_own = padded > r.len && crate::own_ranges::refuse(r.host_base + r.len, padded - r.len).is_some();
            let caller = if r.adopted { "sync_adopted_tile" } else { "sync_tile" };
            let tile = crate::host_mem::SYNC_IMPORT_CHUNK;
            let imported_len = if padded > r.len && !pad_is_own {
                if importer.import_range_tiled_chunk(vk, r.host_base, padded, tile, caller) {
                    self.padded_regions += 1;
                    padded
                } else {
                    let _ = importer.import_range_tiled_chunk(vk, r.host_base, r.len, tile, caller);
                    r.len
                }
            } else {
                let _ = importer.import_range_tiled_chunk(vk, r.host_base, r.len, tile, caller);
                r.len
            };
            let tag = if r.adopted { ADOPTED_TAG } else { 0 } | if r.watched { CMDMEM_TAG } else { 0 };
            let total_pages = r.page_count();
            let first_gp = r.first_page();
            let mut page_i = 0u32;
            let mut mapped_bytes = 0u64;
            while page_i < total_pages {
                let off = page_i as u64 * GUEST_PAGE_SIZE;
                let host_addr = r.host_base + off;
                let rem_pages = total_pages - page_i;
                let rem_bytes = imported_len.saturating_sub(off).max(1);
                let page_need = GUEST_PAGE_SIZE.min(rem_bytes);
                if let Some((bda, avail)) = importer.resolve_bda_prefix(host_addr, rem_pages as u64 * GUEST_PAGE_SIZE)
                    && avail >= page_need
                {
                    let run_pages = if avail >= rem_pages as u64 * GUEST_PAGE_SIZE {
                        rem_pages
                    } else {
                        ((avail >> GUEST_PAGE_SHIFT) as u32).max(1).min(rem_pages)
                    };
                    self.set_pages(first_gp + page_i, run_pages, bda | tag);
                    // Coherent mirror aliasing: if any full 64 KiB host page inside this new alias
                    // region is already resident in `VramMirrorPool`, redirect this new guest alias
                    // to the same ReBAR/Spill slot immediately, grouping contiguous same-slab runs
                    // so `CONTIG_RUN` stays accurate.
                    if let Some(pool) = mirror
                        && pool.is_bvh_enabled()
                        && (r.host_base & (GUEST_PAGE_SIZE - 1)) == 0
                    {
                        let full_pages = (r.len >> GUEST_PAGE_SHIFT) as u32;
                        let mut k = 0u32;
                        while k < run_pages {
                            let idx = page_i + k;
                            if idx >= full_pages {
                                break;
                            }
                            let hp = (r.host_base >> GUEST_PAGE_SHIFT) + idx as u64;
                            let gp = first_gp + idx;
                            if let Some((start_bda, start_slab)) = pool.lookup_and_bind_guest_page(hp, gp) {
                                let mut span = 1u32;
                                while k + span < run_pages && idx + span < full_pages {
                                    let nhp = (r.host_base >> GUEST_PAGE_SHIFT) + (idx + span) as u64;
                                    let ngp = first_gp + idx + span;
                                    if let Some((nbda, nslab)) = pool.lookup_and_bind_guest_page(nhp, ngp) {
                                        if nslab == start_slab
                                            && nbda == start_bda + span as u64 * GUEST_PAGE_SIZE
                                        {
                                            span += 1;
                                        } else {
                                            // Already bound `ngp`, commit current span and start next at `ngp`.
                                            self.set_pages(gp, span, start_bda | tag);
                                            self.set_pages(ngp, 1, nbda | tag);
                                            k += span + 1;
                                            span = 0;
                                            break;
                                        }
                                    } else {
                                        break;
                                    }
                                }
                                if span > 0 {
                                    self.set_pages(gp, span, start_bda | tag);
                                    k += span;
                                }
                            } else {
                                k += 1;
                            }
                        }
                    }
                    mapped_bytes = mapped_bytes.saturating_add(
                        (run_pages as u64 * GUEST_PAGE_SIZE).min(r.len.saturating_sub(off)),
                    );
                    page_i += run_pages;
                } else if (r.host_base & (GUEST_PAGE_SIZE - 1)) != 0
                    && let Ok(bda) = importer.import_region_tagged(vk, host_addr as *const u8, page_need as usize, "sync_unaligned_page")
                {
                    // Rare sub-64 KiB placed buffer straddling a 64 MiB sync-tile boundary on one page.
                    self.set_pages(first_gp + page_i, 1, bda | tag);
                    mapped_bytes = mapped_bytes.saturating_add(page_need.min(r.len.saturating_sub(off)));
                    page_i += 1;
                } else {
                    page_i += 1;
                }
            }
            if mapped_bytes < r.len {
                let msg = format!(
                    "host 0x{:x}+0x{:x} (guest 0x{:x}): tiled import partial ({mapped_bytes} of {} bytes mapped)",
                    r.host_base, r.len, r.guest_base, r.len
                );
                eprintln!("[hamlet-vk] page table: {msg}");
                self.failures.push(msg);
            }
        }
        self.synced = regions.len();
        regions.len() - start
    }

    /// Device address of the read-as-zero fallback page.
    pub fn null_bda(&self) -> u64 {
        self.null_bda
    }

    /// Filter queued `(page, expected_old_entry, new_entry)` updates against current
    /// `cpu_entries`, dropping any update whose page was already remapped (e.g. by a newer
    /// `sync_guest_memory` `set_pages` call).
    pub fn filter_expected_updates(&self, pending: &[(u32, u64, u64)]) -> Vec<(u32, u64)> {
        pending
            .iter()
            .filter_map(|&(page, expected_old, new_entry)| {
                (self.cpu_entries.get(page as usize).copied() == Some(expected_old)).then_some((page, new_entry))
            })
            .collect()
    }

    /// Return `(guest_page, full_entry)` for every page-table entry whose target BDA lies inside
    /// `[bda, bda + len)`, skipping `0`, `null_bda`, and entries backed by [`VramMirrorPool`] slabs.
    pub fn pages_in_bda_window(
        &self,
        bda: u64,
        len: u64,
        mirror: Option<&VramMirrorPool>,
    ) -> Vec<(u32, u64)> {
        if len == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (idx, &entry) in self.cpu_entries.iter().enumerate() {
            let addr = entry & !ENTRY_TAGS;
            if addr == 0 || addr == self.null_bda {
                continue;
            }
            if mirror.is_some_and(|m| m.bda_in_pool(addr)) {
                continue;
            }
            if addr >= bda && addr.saturating_sub(bda) < len {
                out.push((idx as u32, entry));
            }
        }
        out
    }

    /// Plan queued `(page, expected_old_entry, new_entry)` page-table updates for host windows
    /// retired by `freed_ranges`:
    /// - Pages overlapping an actually-freed host range are updated to `self.null_bda`.
    /// - Live neighbor pages inside surviving sub-ranges of a retired window are re-imported
    ///   (preserving `old_entry & ENTRY_TAGS`), falling back to `self.null_bda` only if re-import
    ///   fails.
    pub fn retire_host_windows(
        &self,
        vk: &VkContext,
        host_mem: &mut HostMemoryImporter,
        mirror: Option<&VramMirrorPool>,
        freed_ranges: &[(u64, u64)],
        retired: &[crate::host_mem::RetiredWindow],
    ) -> Vec<(u32, u64, u64)> {
        if retired.is_empty() {
            return Vec::new();
        }
        let mut freed: Vec<(u64, u64)> = freed_ranges
            .iter()
            .filter(|&&(_, l)| l > 0)
            .map(|&(b, l)| (b, b.saturating_add(l)))
            .collect();
        freed.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(freed.len());
        for (lo, hi) in freed {
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }

        let mut updates = Vec::new();
        for w in retired {
            let hits = self.pages_in_bda_window(w.bda, w.len, mirror);
            if hits.is_empty() {
                continue;
            }
            let w_end = w.host_base.saturating_add(w.len);
            // Subtract `merged` freed intervals from `[w.host_base, w_end)` -> surviving intervals.
            let mut surviving: Vec<(u64, u64)> = Vec::new();
            let mut cur = w.host_base;
            for &(flo, fhi) in &merged {
                if fhi <= cur {
                    continue;
                }
                if flo >= w_end {
                    break;
                }
                if flo > cur {
                    surviving.push((cur, flo));
                }
                cur = cur.max(fhi);
            }
            if cur < w_end {
                surviving.push((cur, w_end));
            }

            let mut by_surviving: Vec<Vec<(u32, u64, u64)>> = vec![Vec::new(); surviving.len()];
            for (page, old_entry) in hits {
                let addr = old_entry & !ENTRY_TAGS;
                let h = w.host_base.saturating_add(addr - w.bda);
                let h_end = h.saturating_add(GUEST_PAGE_SIZE);
                let overlaps_freed = merged.iter().any(|&(flo, fhi)| h < fhi && h_end > flo);
                if overlaps_freed {
                    updates.push((page, old_entry, self.null_bda));
                } else if let Some(si) = surviving.iter().position(|&(slo, shi)| h >= slo && h < shi) {
                    by_surviving[si].push((page, old_entry, h));
                } else {
                    updates.push((page, old_entry, self.null_bda));
                }
            }

            for (si, group) in by_surviving.into_iter().enumerate() {
                if group.is_empty() {
                    continue;
                }
                let (_, shi) = surviving[si];
                let min_h = group.iter().map(|&(_, _, h)| h).min().unwrap();
                let max_h_end = group.iter().map(|&(_, _, h)| h.saturating_add(GUEST_PAGE_SIZE).min(shi)).max().unwrap();
                let span = max_h_end.saturating_sub(min_h);
                if span > 0 {
                    let _ = host_mem.import_range_tiled_chunk(
                        vk,
                        min_h,
                        span,
                        crate::host_mem::SYNC_IMPORT_CHUNK,
                        "retire_reimport",
                    );
                }
                for (page, old_entry, h) in group {
                    let pspan = GUEST_PAGE_SIZE.min(shi.saturating_sub(h));
                    if pspan > 0 {
                        if let Some((_, _, pbda)) = host_mem.resolve_bda_range(h, pspan) {
                            updates.push((page, old_entry, pbda | (old_entry & ENTRY_TAGS)));
                        } else if let Ok(pbda) = host_mem.import_region_tagged(
                            vk,
                            h as *const u8,
                            pspan as usize,
                            "retire_unaligned_page",
                        ) {
                            updates.push((page, old_entry, pbda | (old_entry & ENTRY_TAGS)));
                        } else {
                            updates.push((page, old_entry, self.null_bda));
                        }
                    } else {
                        updates.push((page, old_entry, self.null_bda));
                    }
                }
            }
        }
        updates
    }

    /// Return `(guest_page, self.null_bda)` for every page-table entry whose target BDA lies
    /// inside any retired host import `(bda, len)` range, skipping entries backed by
    /// [`VramMirrorPool`] ReBAR/Spill slabs. Only scans `self.cpu_entries` when `ranges` is non-empty.
    pub fn pages_matching_bdas(&self, ranges: &[(u64, u64)], mirror: Option<&VramMirrorPool>) -> Vec<(u32, u64)> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (idx, &entry) in self.cpu_entries.iter().enumerate() {
            let addr = entry & !ENTRY_TAGS;
            if addr == 0 || addr == self.null_bda {
                continue;
            }
            if mirror.is_some_and(|m| m.bda_in_pool(addr)) {
                continue;
            }
            if ranges.iter().any(|&(b, len)| addr >= b && addr.saturating_sub(b) < len) {
                out.push((idx as u32, self.null_bda));
            }
        }
        out
    }

    /// Guest `(first_page, page_count)` slices from synced `AliasRegion`s whose host range
    /// overlaps `[base, base + len)` (used to invalidate mirrored BVH pages on host unmap).
    pub fn guest_pages_covering_host(&self, base: u64, len: u64) -> Vec<(u32, u32)> {
        if len == 0 {
            return Vec::new();
        }
        let end = base.saturating_add(len);
        let mut out = Vec::new();
        for r in &self.regions {
            let r_end = r.host_base.saturating_add(r.len);
            if r.host_base < end && r_end > base {
                let ov_start = base.max(r.host_base);
                let ov_end = end.min(r_end);
                let first_off = (ov_start - r.host_base) >> GUEST_PAGE_SHIFT;
                let last_off = (ov_end - r.host_base).div_ceil(GUEST_PAGE_SIZE);
                let first_page = r.first_page().saturating_add(first_off as u32);
                let count = last_off.saturating_sub(first_off) as u32;
                if count > 0 {
                    out.push((first_page, count));
                }
            }
        }
        out
    }
}

impl Drop for VkPageTable {
    fn drop(&mut self) {
        let d = &self.device;
        unsafe {
            let _ = d.device_wait_idle();
            for slot in self.sparse_bridge_sems.drain(..) {
                if slot.in_sem != vk::Semaphore::null() {
                    d.destroy_semaphore(slot.in_sem, None);
                }
                if slot.out_sem != vk::Semaphore::null() {
                    d.destroy_semaphore(slot.out_sem, None);
                }
            }
            for chunk in self.sparse_chunks.iter_mut().chain(self.sparse_chunks_ro.iter_mut()) {
                if *chunk != vk::Buffer::null() {
                    d.destroy_buffer(*chunk, None);
                    *chunk = vk::Buffer::null();
                }
            }
            if self.sparse_zero_slab_memory != vk::DeviceMemory::null() {
                d.free_memory(self.sparse_zero_slab_memory, None);
                self.sparse_zero_slab_memory = vk::DeviceMemory::null();
            }
            for (b, m) in [
                (self.chunk_table, self.chunk_table_memory),
                (self.table, self.table_memory),
                (self.null_page, self.null_memory),
                (self.sink, self.sink_memory),
            ] {
                if b != vk::Buffer::null() {
                    d.destroy_buffer(b, None);
                }
                crate::own_ranges::free(d, m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_mirror::{MIRROR_SLAB_BYTES, MirrorBacking, PhysicalPageKey, VramMirrorConfig};

    fn enabled_mirror(vk: &VkContext) -> VramMirrorPool {
        VramMirrorPool::new_with_config(vk, VramMirrorConfig::enabled_with_caps(256 << 20, 256 << 20))
    }

    #[test]
    fn pages_matching_bdas_nulls_retired_and_spares_vram_mirror_pool() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mut pt = VkPageTable::new(&vk).unwrap();
        let mirror = enabled_mirror(&vk);
        assert!(mirror.is_enabled(), "VramMirrorPool must enable on ReBAR GPU");
        // Write two synthetic entries: page 300 in a retired host BDA, page 301 outside.
        pt.cpu_entries[300] = 0x1_0000_0000 | ADOPTED_TAG;
        pt.cpu_entries[301] = 0x2_0000_0000;
        let hits = pt.pages_matching_bdas(&[(0x1_0000_0000, 0x10_0000)], Some(&mirror));
        assert_eq!(hits, vec![(300, pt.null_bda)]);
        // Both ReBAR and Spill Slab BDAs must be spared even if included in ranges.
        let full_page = vec![0u8; GUEST_PAGE_SIZE as usize];
        let mirrored = mirror.mirror_full_host_pages(0x10_0000, &full_page, &|_| vec![302]);
        let &(_, rebar_bda) = mirrored.first().expect("ReBAR mirror page must allocate");
        pt.cpu_entries[302] = rebar_bda;
        let hits2 = pt.pages_matching_bdas(&[(rebar_bda, 0x10_0000)], Some(&mirror));
        assert!(hits2.is_empty(), "VramMirrorPool ReBAR BDA must not be nulled: {hits2:?}");

        let spilled = mirror
            .place_in_spill_slab(PhysicalPageKey(0x11), &full_page, &[303])
            .expect("Spill Slab page must allocate");
        let spill_bda = spilled[0].1;
        pt.cpu_entries[303] = spill_bda;
        let hits3 = pt.pages_matching_bdas(&[(spill_bda, 0x10_0000)], Some(&mirror));
        assert!(hits3.is_empty(), "VramMirrorPool Spill Slab BDA must not be nulled: {hits3:?}");
    }

    #[test]
    fn vram_mirror_pool_configs_control_general_and_bvh_modes_cleanly() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let off = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::disabled());
        assert!(!off.is_enabled());
        assert!(!off.is_bvh_enabled());

        let bvh_only = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::default());
        assert!(!bvh_only.is_enabled(), "default HAMLET_VRAM_MIRROR=0 keeps general mirror off");
        assert!(bvh_only.is_bvh_enabled(), "default config preserves Phase 4D-4C BVH ReBAR mirroring");

        let unified = enabled_mirror(&vk);
        assert!(unified.is_enabled());
        assert!(unified.is_bvh_enabled());
    }

    #[test]
    fn coherent_physical_keyed_vram_mirror_redirects_all_aliases_and_resolves_copies() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mirror = enabled_mirror(&vk);
        assert!(mirror.is_enabled(), "VramMirrorPool must enable on ReBAR GPU");
        // Mirror one full 64 KiB host page at 0x20_0000 aliased by two guest pages (300 and 500).
        let payload = vec![0xA5u8; GUEST_PAGE_SIZE as usize];
        let updates = mirror.mirror_full_host_pages(0x20_0000, &payload, &|hp| {
            assert_eq!(hp, 0x20);
            vec![300, 500]
        });
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].0, 300);
        assert_eq!(updates[1].0, 500);
        assert_eq!(updates[0].1, updates[1].1, "both guest aliases must share one ReBAR slot BDA");
        let bda = updates[0].1;

        // A later alias (guest page 700) must bind to the exact same VRAM BDA.
        assert_eq!(mirror.lookup_and_bind_guest_page(0x20, 700).map(|(b, _)| b), Some(bda));

        // CopyBuffer prefix resolution hits VRAM at 0x20_0100 and stops before 0x20_0000 from 0x1F_F000.
        assert!(mirror.resolve_buffer_prefix(0x20_0100, 4096).is_some());
        assert_eq!(mirror.unmirrored_prefix_len(0x1F_F000, 0x2_0000), 0x1000);

        // Live overlay read returns exact bytes via HOST_CACHED staging ring.
        let mut out = vec![0u8; 64];
        assert!(mirror.overlay_mirrored_reads(0x20_0040, &mut out));
        assert!(out.iter().all(|&b| b == 0xA5));

        // Invalidating by host range detaches all 3 guest aliases.
        let detached = mirror.invalidate_host_range(0x20_0000, GUEST_PAGE_SIZE);
        assert_eq!(detached.len(), 3);
        assert!(mirror.resolve_buffer_prefix(0x20_0100, 4096).is_none());
    }

    #[test]
    fn pending_update_does_not_clobber_remapped_page() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mut pt = VkPageTable::new(&vk).unwrap();
        let old0 = 0x1_0000_0000 | ADOPTED_TAG;
        let old1 = 0x1_0001_0000 | ADOPTED_TAG;
        pt.cpu_entries[300] = old0;
        pt.cpu_entries[301] = old1;
        let pending = vec![(300, old0, pt.null_bda()), (301, old1, pt.null_bda())];
        // Simulate `sync_guest_memory` remapping page 300 to a fresh BDA before `record()` flushes.
        let fresh = 0x5_0000_0000 | ADOPTED_TAG;
        pt.set_pages(300, 1, fresh);
        let filtered = pt.filter_expected_updates(&pending);
        assert_eq!(filtered, vec![(301, pt.null_bda())]);
        assert_eq!(pt.entry(300), fresh);
    }

    #[test]
    fn partial_unmap_nulls_freed_half_and_reimports_surviving_neighbor() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mut pt = VkPageTable::new(&vk).unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);
        let mirror = VramMirrorPool::new(&vk);
        // Allocate 3 x 64 KiB and slice a 64 KiB-aligned 128 KiB window of real host memory.
        let backing = vec![0x5Au8; (3 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let len = 2 * GUEST_PAGE_SIZE;
        let orig_bda = host_mem.import_region(&vk, base as *const u8, len as usize).unwrap();
        let old_p0 = orig_bda | ADOPTED_TAG;
        let old_p1 = (orig_bda + GUEST_PAGE_SIZE) | ADOPTED_TAG;
        pt.cpu_entries[400] = old_p0;
        pt.cpu_entries[401] = old_p1;

        // Retire only the first 64 KiB half; the second 64 KiB half stays live.
        let retired = host_mem.retire_overlapping(base, GUEST_PAGE_SIZE);
        assert_eq!(retired.len(), 1);
        let updates = pt.retire_host_windows(&vk, &mut host_mem, Some(&mirror), &[(base, GUEST_PAGE_SIZE)], &retired);
        let u400 = updates.iter().find(|&&(p, _, _)| p == 400).copied().expect("page 400 update");
        let u401 = updates.iter().find(|&&(p, _, _)| p == 401).copied().expect("page 401 update");
        assert_eq!(u400, (400, old_p0, pt.null_bda()));
        assert_eq!(u401.1, old_p1);
        assert_ne!(u401.2 & !ENTRY_TAGS, 0);
        assert_ne!(u401.2 & !ENTRY_TAGS, pt.null_bda());
        assert_eq!(u401.2 & ENTRY_TAGS, ADOPTED_TAG);
        assert!(host_mem.resolve_bda_range(base + GUEST_PAGE_SIZE, GUEST_PAGE_SIZE).is_some());
        drop(backing);
    }

    #[test]
    fn guest_alias_space_binary_search_matches_nested_and_watched_regions() {
        let mut sp = GuestAliasSpace::new();
        // Region 0 (watched = true): large 16 MiB base region.
        let g0 = sp.alias(0x1_0000_0000, 16 << 20).unwrap();
        assert!(sp.regions()[0].watched);
        // Many small non-overlapping regions above and below.
        for i in 0..32u64 {
            let base = 0x2_0000_0000 + i * 0x10_0000;
            sp.alias(base, 0x2_0000).unwrap();
        }
        // Nested larger committed region containing a smaller earlier placed region.
        let g_small = sp.alias(0x3_0001_0000, 0x1_0000).unwrap();
        let g_big = sp.alias(0x3_0000_0000, 0x10_0000).unwrap();
        // Virtual region in high window.
        let g_virt = sp.alias_virtual(0x4_0000_0000, 0x20_0000).unwrap();

        // Watched region #0 lookup.
        let r0 = sp.latest_region_covering(0x1_0080_0000).unwrap();
        assert!(r0.watched);
        assert_eq!(r0.guest_base, g0);
        assert!(sp.is_known_committed_range(0x1_0080_0000, 0x1_0000));
        assert!(!sp.is_known_committed_range(0x1_00ff_0000, 0x2_0000));

        // Nested regions: translate_range_with_remaining picks the nearest covering host_base
        // (`g_small` for a range fitting inside it; `g_big` once the range exceeds `g_small`),
        // while max_remaining_at picks the enclosing 1 MiB region and latest_region_covering picks
        // the most recently added region (`g_big`).
        let (gt, rem) = sp.translate_range_with_remaining(0x3_0001_2000, 0x8000).unwrap();
        assert_eq!(gt, g_small + 0x2000);
        assert_eq!(rem, 0x1_0000 - 0x2000);
        assert_ne!(gt, g_big + 0x1_2000);
        let (gt_wide, rem_wide) = sp.translate_range_with_remaining(0x3_0001_2000, 0x2_0000).unwrap();
        assert_eq!(gt_wide, g_big + 0x1_2000);
        assert_eq!(rem_wide, 0x10_0000 - 0x1_2000);
        assert_eq!(sp.max_remaining_at(0x3_0001_2000), Some((g_big + 0x1_2000, 0x10_0000 - 0x1_2000)));
        assert_eq!(sp.latest_region_covering(0x3_0001_2000).unwrap().guest_base, g_big);

        // Virtual region is NOT a committed range, but virtual_region_of finds it.
        assert!(!sp.is_known_committed_range(0x4_0001_0000, 0x1_0000));
        let vr = sp.virtual_region_of(0x4_0001_0000).unwrap();
        assert_eq!(vr.guest_base, g_virt);
        assert!(vr.virtual_only);
        assert!(sp.virtual_region_of(0x3_0001_2000).is_none());
    }

    #[test]
    fn alias_high_fallback_uses_high_window_when_low_space_exhausted() {
        let mut sp = GuestAliasSpace::new();
        // Exhaust low 4 GiB space completely.
        sp.next_page = HIGH_GUARD_FIRST;
        assert_eq!(sp.free_pages(), 0);

        let host = 0x5_0000_0000u64;
        let len = 4 * GUEST_PAGE_SIZE;
        assert_eq!(sp.alias(host, len), None);
        assert_eq!(sp.alias_adopted(host, len), None);

        let g = sp.alias_high_fallback(host, len, false).expect("high window fallback succeeds");
        assert!(g >= (HIGH_FIRST as u64) << GUEST_PAGE_SHIFT);
        let r = sp.latest_region_covering(host).expect("high fallback region visible");
        assert_eq!(r.guest_base, g);
        assert!(!r.virtual_only);
        assert!(!r.watched);
        assert!(sp.is_known_committed_range(host, len));
        // Second lookup hits the already-aliased high region without consuming more pages.
        let free_after = sp.free_high_pages();
        assert_eq!(sp.alias_high_fallback(host, len, false), Some(g));
        assert_eq!(sp.free_high_pages(), free_after);
    }

    #[test]
    fn guest_alias_space_never_straddles_2gib_chunk_boundary_in_low_or_high_space() {
        let mut sp = GuestAliasSpace::new();

        // Fill chunk 0 up to 4 pages before the 2 GiB (0x8000_0000 / CHUNK_PAGES) boundary.
        let fill_pages = (CHUNK_PAGES - GUARD_PAGES - 4) as u64;
        let g_fill = sp
            .alias(0x1_0000_0000, fill_pages * GUEST_PAGE_SIZE)
            .expect("fill chunk 0 near 2 GiB");
        assert_eq!(g_fill, (GUARD_PAGES as u64) << GUEST_PAGE_SHIFT);
        assert_eq!(sp.next_page, CHUNK_PAGES - 4);

        // An allocation that fits *exactly* to 2 GiB (last byte 0x7FFF_FFFF) stays in chunk 0.
        let g_fit = sp
            .alias(0x2_0000_0000, 4 * GUEST_PAGE_SIZE)
            .expect("exact fit at end of chunk 0");
        assert_eq!(g_fit, ((CHUNK_PAGES - 4) as u64) << GUEST_PAGE_SHIFT);
        assert_eq!(g_fit >> SPARSE_CHUNK_SHIFT, 0);
        assert_eq!((g_fit + 4 * GUEST_PAGE_SIZE - 1) >> SPARSE_CHUNK_SHIFT, 0);
        assert_eq!(sp.next_page, CHUNK_PAGES);

        // Now reset to 4 pages before 2 GiB and test a straddling allocation -> advances to 2 GiB!
        let mut sp2 = GuestAliasSpace::new();
        // A full 2 GiB low-space request cannot fit in either chunk 0 (2032 MiB) or chunk 1 (1792 MiB)
        // and must fail atomically without mutating `next_page`.
        assert_eq!(sp2.alias(0x2_8000_0000, SPARSE_CHUNK_BYTES), None);
        assert_eq!(sp2.next_page, GUARD_PAGES);

        sp2.next_page = CHUNK_PAGES - 4;
        // First try an oversized request that cannot fit in chunk 1 (HIGH_GUARD_FIRST - CHUNK_PAGES):
        // must fail atomically WITHOUT mutating `next_page`.
        let chunk1_cap = (HIGH_GUARD_FIRST - CHUNK_PAGES) as u64;
        assert_eq!(
            sp2.alias(0x3_0000_0000, (chunk1_cap + 1) * GUEST_PAGE_SIZE),
            None
        );
        assert_eq!(
            sp2.next_page,
            CHUNK_PAGES - 4,
            "failed low-space allocation must not advance next_page"
        );

        // A non-page-multiple allocation (4 pages + 1 byte -> 5 pages) would straddle 2 GiB ->
        // must advance cleanly to 0x8000_0000 (chunk 1).
        let g_chunk1 = sp2
            .alias_adopted(0x3_0000_0000, 4 * GUEST_PAGE_SIZE + 1)
            .expect("straddling low-space allocation advances to chunk 1");
        assert_eq!(g_chunk1, SPARSE_CHUNK_BYTES);
        assert_eq!(g_chunk1 >> SPARSE_CHUNK_SHIFT, 1);
        assert_eq!((g_chunk1 + 4 * GUEST_PAGE_SIZE) >> SPARSE_CHUNK_SHIFT, 1);
        assert!(sp2.regions().last().unwrap().adopted);

        // Guard bands [0, 16 MiB) and [0xF000_0000, 4 GiB) remain strictly unallocated.
        let rem_chunk1 = (HIGH_GUARD_FIRST - sp2.next_page) as u64;
        let g_last = sp2
            .alias(0x3_1000_0000, rem_chunk1 * GUEST_PAGE_SIZE)
            .expect("fill remainder of chunk 1 up to HIGH_GUARD_FIRST");
        assert_eq!(g_last + rem_chunk1 * GUEST_PAGE_SIZE, POISON_GUEST_VA);
        assert_eq!(sp2.alias(0x3_9000_0000, GUEST_PAGE_SIZE), None);
        for r in sp2.regions() {
            assert!(!GuestAliasSpace::is_guard(r.first_page()));
            assert!(!GuestAliasSpace::is_guard(r.first_page() + r.page_count() - 1));
            assert_eq!(
                r.guest_base >> SPARSE_CHUNK_SHIFT,
                (r.guest_base + r.len - 1) >> SPARSE_CHUNK_SHIFT,
                "low-space AliasRegion must never cross 2 GiB chunk boundary"
            );
        }

        // High-window non-virtual fallback (`alias_high_fallback`) must also never straddle 2 GiB.
        // Low space is now full (`sp2.next_page == HIGH_GUARD_FIRST`).
        // 1. Exact full 2 GiB allocation at chunk 2 start (4 GiB) succeeds inside chunk 2.
        let g_h2_full = sp2
            .alias_high_fallback(0x4_0000_0000, SPARSE_CHUNK_BYTES, false)
            .expect("2 GiB exact chunk 2 allocation");
        assert_eq!(g_h2_full, 2 * SPARSE_CHUNK_BYTES);
        assert_eq!(g_h2_full >> SPARSE_CHUNK_SHIFT, 2);
        assert_eq!((g_h2_full + SPARSE_CHUNK_BYTES - 1) >> SPARSE_CHUNK_SHIFT, 2);

        // 2. Position near the end of chunk 3 (6 pages left) and test exact fit vs straddle.
        sp2.next_high_page = 3 * CHUNK_PAGES + (CHUNK_PAGES - 6);
        let g_h3_fit = sp2
            .alias_high_fallback(0x5_0000_0000, 6 * GUEST_PAGE_SIZE, false)
            .expect("exact fit at end of chunk 3");
        assert_eq!(g_h3_fit >> SPARSE_CHUNK_SHIFT, 3);
        assert_eq!((g_h3_fit + 6 * GUEST_PAGE_SIZE - 1) >> SPARSE_CHUNK_SHIFT, 3);
        assert_eq!(sp2.next_high_page, 4 * CHUNK_PAGES);

        // 3. Straddling chunk 4 -> chunk 5 advances cleanly to chunk 5 (0x2_8000_0000).
        sp2.next_high_page = 4 * CHUNK_PAGES + (CHUNK_PAGES - 3);
        let g_h5 = sp2
            .alias_high_fallback(0x6_0000_0000, 5 * GUEST_PAGE_SIZE, true)
            .expect("straddling high fallback advances to chunk 5");
        assert_eq!(g_h5, 5 * SPARSE_CHUNK_BYTES);
        assert_eq!(g_h5 >> SPARSE_CHUNK_SHIFT, 5);
        assert_eq!((g_h5 + 5 * GUEST_PAGE_SIZE - 1) >> SPARSE_CHUNK_SHIFT, 5);
        assert!(sp2.regions().last().unwrap().adopted);

        // 4. Near end of chunk 31 (64 GiB ceiling): straddling fails atomically without advancing.
        sp2.next_high_page = TABLE_PAGES - 2;
        assert_eq!(
            sp2.alias_high_fallback(0x7_0000_0000, 4 * GUEST_PAGE_SIZE, false),
            None
        );
        assert_eq!(
            sp2.next_high_page,
            TABLE_PAGES - 2,
            "failed high-window fallback must not advance next_high_page"
        );
    }

    #[test]
    fn contig_run_tracks_runs_boundary_63_partial_unmap_split_alloc_and_clear_mappings() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let mut pt = VkPageTable::new(&vk).unwrap();

        // 1. 100-page contiguous allocation -> boundary-63 clamping & exact GPU entry encoding.
        let base_a = 0x1_0000_0000u64 | ADOPTED_TAG;
        pt.set_pages(500, 100, base_a);
        assert_eq!(pt.contig_run(500), CONTIG_RUN_MAX);
        assert_eq!(pt.contig_run(536), CONTIG_RUN_MAX);
        assert_eq!(pt.contig_run(537), 62);
        assert_eq!(pt.contig_run(598), 1);
        assert_eq!(pt.contig_run(599), 0);
        // Verify GPU buffer holds the encoded upper 6-bit CONTIG_RUN and raw entry() stays unmasked.
        assert_eq!(pt.entry(500), base_a);
        assert_eq!(pt.encoded_entry(500), base_a | ((CONTIG_RUN_MAX as u64) << CONTIG_RUN_SHIFT));
        assert_eq!(unsafe { pt.entries.add(500).read() }, pt.encoded_entry(500));
        assert_eq!(pt.encoded_entry(500) & ENTRY_ADDR_MASK, 0x1_0000_0000);
        assert_eq!(pt.encoded_entry(500) & ENTRY_TAGS, ADOPTED_TAG);

        // 2. Adjacent allocation with numerically contiguous BDA but DIFFERENT alloc_id must NOT merge.
        let base_b = (0x1_0000_0000u64 + 100 * GUEST_PAGE_SIZE) | ADOPTED_TAG;
        pt.set_pages(600, 10, base_b);
        assert_eq!(pt.contig_run(599), 0, "distinct allocations must never merge CONTIG_RUN");
        assert_eq!(pt.contig_run(600), 9);
        assert_eq!(pt.contig_run(609), 0);

        // 3. Partial unmap in the middle via record_direct_updates (e.g., retire_host_windows)
        //    shrinks [k-63..k-1] and includes those predecessors in the returned GPU dirty span.
        let null_bda = pt.null_bda();
        let (spans, updated) = pt.apply_direct_updates_cpu(&[(570, null_bda)], None);
        assert_eq!(updated, 1);
        assert_eq!(pt.contig_run(570), 0);
        assert_eq!(pt.contig_run(569), 0);
        assert_eq!(pt.contig_run(568), 1);
        assert_eq!(pt.contig_run(507), 62);
        assert_eq!(pt.contig_run(506), CONTIG_RUN_MAX, "506 + 63 = 569 < 570 stays clamped at 63");
        assert_eq!(pt.contig_run(571), 28, "pages after unmap keep their remaining run");
        assert_eq!(spans, vec![(507, 571)], "exact shrunk predecessor span + unmapped page");

        // 4. ClearPageMappingsX (src_page=0, src_host=0) clears pages 520..522 and shrinks [500..520).
        let clear_remap = crate::frame::GuestPageRemap { dst_page: 520, src_page: 0, src_host: 0, count: 2, constant: false };
        let (clear_spans, _, unresolved) = pt.apply_remaps_cpu(&[clear_remap], &|_| None);
        assert_eq!(unresolved, 0);
        assert_eq!(pt.contig_run(520), 0);
        assert_eq!(pt.contig_run(521), 0);
        assert_eq!(pt.contig_run(519), 0);
        assert_eq!(pt.contig_run(500), 19);
        assert_eq!(pt.contig_run(522), 47, "522..=569 = 48 pages -> run 47");
        assert_eq!(clear_spans, vec![(500, 522)]);

        // 5. Remap from proven `src_page` copies and region-tagged `src_host` pages both build
        //    `CONTIG_RUN` under fresh GPU-ordered `alloc_id`s (strictly disjoint from CPU
        //    `set_pages` ids); constant remaps stay `run == 0` because every page shares one BDA.
        let copy_remap = crate::frame::GuestPageRemap { dst_page: 850, src_page: 522, src_host: 0, count: 8, constant: false };
        let host_base = 0x9_0000_0000u64;
        let bda_base = 0x3_0000_0000u64;
        let lin_remap = crate::frame::GuestPageRemap { dst_page: 900, src_page: 0, src_host: host_base, count: 8, constant: false };
        let const_remap = crate::frame::GuestPageRemap { dst_page: 910, src_page: 0, src_host: host_base, count: 4, constant: true };
        let (remap_spans, remapped_cnt, unres2) =
            pt.apply_remaps_cpu(&[copy_remap, lin_remap, const_remap], &|h| Some((bda_base + (h - host_base), 7)));
        assert_eq!(unres2, 0);
        assert_eq!(remapped_cnt, 20);
        assert_eq!(remap_spans, vec![(850, 858), (900, 908), (910, 914)]);
        assert_eq!(pt.contig_run(850), 7, "proven src_page remap keeps CONTIG_RUN");
        assert_eq!(pt.contig_run(857), 0);
        assert_ne!(pt.alloc_id_of(850) & GPU_ORDERED_ALLOC_BIT, 0, "remapped page must use GPU-ordered alloc_id");
        assert_eq!(pt.alloc_id_of(522) & GPU_ORDERED_ALLOC_BIT, 0, "set_pages page must use CPU alloc_id");
        assert_eq!(pt.contig_run(900), 7, "same-region src_host remap builds CONTIG_RUN");
        assert_eq!(pt.contig_run(907), 0);
        for p in 910..914 {
            assert_eq!(pt.contig_run(p), 0, "constant-page remap must have run == 0");
        }
    }

    #[test]
    fn record_remaps_preserves_contig_run_within_region_and_breaks_across_regions() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: false,
            enable_sync_validation: false,
            ..Default::default()
        })
        .unwrap();
        let mut pt = VkPageTable::new(&vk).unwrap();
        let host_base = 0x10_0000_0000u64;
        let bda_base = 0x4_0000_0000u64;

        // 8 pages whose BDAs are numerically linear, but pages 0..4 belong to region 10 and
        // pages 4..8 belong to region 20 -> CONTIG_RUN MUST break at the region boundary!
        let split_remap = crate::frame::GuestPageRemap {
            dst_page: 1000,
            src_page: 0,
            src_host: host_base,
            count: 8,
            constant: false,
        };
        // Two consecutive remaps in the same batch from the SAME region 10 -> MUST coalesce!
        let part_a = crate::frame::GuestPageRemap {
            dst_page: 1100,
            src_page: 0,
            src_host: host_base,
            count: 2,
            constant: false,
        };
        let part_b = crate::frame::GuestPageRemap {
            dst_page: 1102,
            src_page: 0,
            src_host: host_base + 2 * GUEST_PAGE_SIZE,
            count: 2,
            constant: false,
        };
        let (_spans, cnt, unres) = pt.apply_remaps_cpu(&[split_remap, part_a, part_b], &|h| {
            let page_idx = (h - host_base) / GUEST_PAGE_SIZE;
            let reg_id = if page_idx < 4 { 10 } else { 20 };
            Some((bda_base + (h - host_base), reg_id))
        });
        assert_eq!(unres, 0);
        assert_eq!(cnt, 12);
        // Region 10 run [1000..1004)
        assert_eq!(pt.contig_run(1000), 3);
        assert_eq!(pt.contig_run(1001), 2);
        assert_eq!(pt.contig_run(1002), 1);
        assert_eq!(pt.contig_run(1003), 0, "CONTIG_RUN must break at region_id boundary");
        // Region 20 run [1004..1008)
        assert_eq!(pt.contig_run(1004), 3);
        assert_eq!(pt.contig_run(1007), 0);
        // Adjacent same-region remaps coalesce across GuestPageRemap boundaries.
        assert_eq!(pt.contig_run(1100), 3);
        assert_eq!(pt.contig_run(1101), 2);
        assert_eq!(pt.contig_run(1102), 1);
        assert_eq!(pt.contig_run(1103), 0);
    }

    #[test]
    fn vram_mirror_remaps_physical_aliasing_contig_run_demotion_epoch_retirement_and_disabled_parity() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut pt = VkPageTable::new(&vk).unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);
        let pool = enabled_mirror(&vk);
        assert!(pool.is_enabled(), "VramMirrorPool must be enabled on ReBAR GPU");

        // Allocate 5 x 64 KiB host memory and slice a 64 KiB-aligned 4-page (256 KiB) window.
        let mut backing = vec![0u8; (5 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let off_in_vec = (base - raw_base) as usize;
        let patterns = [0x11u8, 0x22, 0x33, 0x44];
        for (pi, &pat) in patterns.iter().enumerate() {
            let start = off_in_vec + pi * GUEST_PAGE_SIZE as usize;
            backing[start..start + GUEST_PAGE_SIZE as usize].fill(pat);
        }
        let src_len = 4 * GUEST_PAGE_SIZE;
        let host_bda_base = host_mem.import_region(&vk, base as *const u8, src_len as usize).unwrap();

        let d = &vk.device;
        let cmd_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        // Also sync a low-space alias region covering the exact same 4 host pages BEFORE the
        // high-window remap so we prove low-space + high-window aliases never fork!
        let mut alias_space = GuestAliasSpace::new();
        let low_gva = alias_space.alias_adopted(base, src_len).unwrap();
        let low_gp0 = (low_gva >> GUEST_PAGE_SHIFT) as u32;
        pt.sync_with_mirror(&vk, &mut host_mem, alias_space.regions(), Some(&pool));
        // Region #0 is automatically `watched = true`, so its tags are `ADOPTED_TAG | CMDMEM_TAG`.
        let low_tags = ADOPTED_TAG | CMDMEM_TAG;
        assert_eq!(pt.entry(low_gp0), host_bda_base | low_tags);

        // 1. Remap 4 contiguous physical pages to TWO distinct high-window guest VA spans
        //    (`dst_a`, `dst_c`) via `src_host`: physical-page keying MUST allocate only 4 ReBAR
        //    slots total and redirect `dst_a`, `dst_c`, AND the pre-existing `low_gp0..low_gp0+4`
        //    low-space aliases to the exact same BDAs (preserving `ADOPTED_TAG` on low-space)!
        let dst_a = HIGH_FIRST + 10;
        let dst_c = HIGH_FIRST + 30;
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        let remap_a = crate::frame::GuestPageRemap {
            dst_page: dst_a,
            src_page: 0,
            src_host: base,
            count: 4,
            constant: false,
        };
        let remap_c = crate::frame::GuestPageRemap {
            dst_page: dst_c,
            src_page: 0,
            src_host: base,
            count: 4,
            constant: false,
        };
        let n_ac = pt.record_remaps_with_mirror(
            cmd,
            &[remap_a, remap_c],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
            &pool,
        );
        assert_eq!(n_ac, 8);
        assert_eq!(pt.contig_run(dst_a), 3);
        assert_eq!(pt.contig_run(dst_a + 1), 2);
        assert_eq!(pt.contig_run(dst_a + 2), 1);
        assert_eq!(pt.contig_run(dst_a + 3), 0);
        assert_eq!(pt.entry(dst_c), pt.entry(dst_a), "distinct guest VAs for same physical page must share one BDA");
        assert_eq!(pt.contig_run(dst_c), 3);
        assert_eq!(
            pt.entry(low_gp0),
            pt.entry(dst_a) | low_tags,
            "pre-existing low-space alias must redirect to the exact same Physical Mirror Page (preserving tags)"
        );
        assert_eq!(pt.contig_run(low_gp0), 3);

        let (vram_buf, vram_off, vram_bda) = pool
            .resolve_guest_bda_range((dst_a as u64) << GUEST_PAGE_SHIFT, src_len)
            .expect("4 contiguous VRAM pages resolve as one buffer span");
        assert_eq!(vram_bda, pt.entry(dst_a));
        assert_eq!(
            pool.resolve_guest_bda_range((dst_c as u64) << GUEST_PAGE_SHIFT, src_len),
            Some((vram_buf, vram_off, vram_bda))
        );
        assert_eq!(
            pool.resolve_guest_bda_range(low_gva, src_len),
            Some((vram_buf, vram_off, vram_bda))
        );
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_submit(0);

        let st = pool.stats();
        assert_eq!(st.rebar_live_pages, 4, "aliasing 3 guest VAs to 4 physical pages uses only 4 ReBAR slots");
        assert!(st.rebar_committed_bytes >= MIRROR_SLAB_BYTES);
        assert_eq!(st.dma_promoted_pages, 4);
        assert_eq!(st.fallback_pages, 0);

        // Read back through the dedicated HOST_CACHED staging ring (never direct WC ReBAR reads).
        let mut rb = vec![0u8; src_len as usize];
        assert!(pool.overlay_mirrored_reads(base, &mut rb));
        for (pi, &pat) in patterns.iter().enumerate() {
            let slice = &rb[pi * GUEST_PAGE_SIZE as usize..(pi + 1) * GUEST_PAGE_SIZE as usize];
            assert!(slice.iter().all(|&b| b == pat), "DMA-copied page {pi} bytes must match host source");
        }

        // 2. Demote page 2 (of 0..4) to a native HOST_CACHED Spill Slab and apply direct PT updates:
        //    CONTIG_RUN MUST shrink cleanly across `dst_a`, `dst_c`, AND `low_gp0` to `[1, 0, 0, 0]`!
        let phys_p2 = PhysicalPageKey((base >> GUEST_PAGE_SHIFT) + 2);
        let spill_payload = vec![0x99u8; GUEST_PAGE_SIZE as usize];
        let spill_updates = pool
            .place_in_spill_slab(phys_p2, &spill_payload, &[])
            .expect("demote page 2 to Spill Slab");
        assert_eq!(spill_updates.len(), 3, "dst_a+2, dst_c+2, and low_gp0+2 must all rebind to Spill Slab");
        assert_eq!(pool.page_backing(phys_p2), Some(MirrorBacking::Spill));
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        pt.record_direct_updates_with_mirror(cmd, &spill_updates, &pool);
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_submit(1);
        pool.on_slot_complete(0);
        pool.on_slot_complete(1);

        assert_eq!(pt.contig_run(dst_a), 1, "demoting page 2 breaks CONTIG_RUN at page 2");
        assert_eq!(pt.contig_run(dst_a + 1), 0);
        assert_eq!(pt.contig_run(dst_a + 2), 0);
        assert_eq!(pt.contig_run(dst_a + 3), 0);
        assert_eq!(pt.contig_run(dst_c), 1);
        assert_eq!(pt.contig_run(low_gp0), 1);
        assert_eq!(pt.entry(dst_a + 2), pt.entry(dst_c + 2));
        assert_eq!(pt.entry(low_gp0 + 2), pt.entry(dst_a + 2) | low_tags);

        // 3. Share `dst_a` to `dst_b` via `src_page` remap and unmap `dst_a`, `dst_c`, and `low_gp0`:
        //    all 4 pages remain LIVE because `dst_b` still references them.
        let dst_b = HIGH_FIRST + 20;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        let share_b = crate::frame::GuestPageRemap { dst_page: dst_b, src_page: dst_a, src_host: 0, count: 4, constant: false };
        let unmap_a = crate::frame::GuestPageRemap { dst_page: dst_a, src_page: 0, src_host: 0, count: 4, constant: false };
        let unmap_c = crate::frame::GuestPageRemap { dst_page: dst_c, src_page: 0, src_host: 0, count: 4, constant: false };
        let unmap_low = crate::frame::GuestPageRemap { dst_page: low_gp0, src_page: 0, src_host: 0, count: 4, constant: false };
        pt.record_remaps_with_mirror(
            cmd,
            &[share_b, unmap_a, unmap_c, unmap_low],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
            &pool,
        );
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_submit(0);
        pool.on_slot_complete(0);

        assert_eq!(pt.entry(dst_b), vram_bda);
        assert_eq!(pt.contig_run(dst_b), 1);
        assert_eq!(pt.entry(dst_a), pt.null_bda());
        assert_eq!(pt.entry(dst_c), pt.null_bda());
        assert_eq!(pt.entry(low_gp0), pt.null_bda());
        assert_eq!(pool.stats().rebar_live_pages, 3);
        assert_eq!(pool.stats().spill_live_pages, 1);

        // 4. Unmap `dst_b`: all 3 ReBAR + 1 Spill slots enter epoch quarantine until submit+complete.
        let free_rebar_before = pool.stats().rebar_free_pages;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        let unmap_b = crate::frame::GuestPageRemap { dst_page: dst_b, src_page: 0, src_host: 0, count: 4, constant: false };
        pt.record_remaps_with_mirror(
            cmd,
            &[unmap_b],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
            &pool,
        );
        unsafe { d.end_command_buffer(cmd).unwrap() };
        assert_eq!(pool.stats().rebar_live_pages, 0);
        assert_eq!(pool.stats().spill_live_pages, 0);
        assert_eq!(pool.stats().rebar_retired_pages, 3);
        assert_eq!(pool.stats().spill_retired_pages, 1);
        assert_eq!(pool.stats().rebar_free_pages, free_rebar_before);

        // Completing an earlier slot before submitting must NOT release quarantined slots.
        pool.on_slot_complete(1);
        assert_eq!(pool.stats().rebar_retired_pages, 3);
        assert_eq!(pool.stats().spill_retired_pages, 1);

        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_submit(0);
        assert_eq!(pool.stats().rebar_retired_pages, 3);
        assert_eq!(pool.stats().spill_retired_pages, 1);

        pool.on_slot_complete(0);
        assert_eq!(pool.stats().rebar_retired_pages, 0);
        assert_eq!(pool.stats().spill_retired_pages, 0);
        assert_eq!(pool.stats().rebar_free_pages, free_rebar_before + 3);
        assert_eq!(pool.stats().spill_free_pages, 1);

        // 5. HAMLET_VRAM_MIRROR=0 parity (default config): high-window remaps route directly to
        //    host imports with CONTIG_RUN while BVH ReBAR mirroring stays active inside the pool.
        let default_mode = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::default());
        assert!(!default_mode.is_enabled());
        assert!(default_mode.is_bvh_enabled());
        let dst_d = HIGH_FIRST + 50;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        let remap_d = crate::frame::GuestPageRemap { dst_page: dst_d, src_page: 0, src_host: base, count: 4, constant: false };
        let n_d = pt.record_remaps_with_mirror(
            cmd,
            &[remap_d],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
            &default_mode,
        );
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert_eq!(n_d, 4);
        assert_eq!(pt.entry(dst_d), host_bda_base, "HAMLET_VRAM_MIRROR=0 must route remaps to host import BDA");
        assert_eq!(pt.contig_run(dst_d), 3, "HAMLET_VRAM_MIRROR=0 must preserve host-import CONTIG_RUN");
        assert_eq!(default_mode.stats().rebar_slabs, 0);
        assert_eq!(default_mode.stats().spill_slabs, 0);

        unsafe { d.destroy_command_pool(cmd_pool, None) };
        default_mode.destroy();
        pool.destroy();
        drop(pt);
        drop(host_mem);
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    /// Hand-assembled SPIR-V 1.6 compute shader executing exact ADR 0002 branchless 256-byte
    /// **Chunk Table** translation (`chunk_base[chunk_idx] + chunk_off`, clamping `gva >= 64 GiB`
    /// to `chunk_base[0] + 0`) with a single `uvec4` `PhysicalStorageBuffer` load (`mode == 0`)
    /// or store (`mode == 1`).
    fn build_sparse_va_probe_spv() -> Vec<u32> {
        fn w_op(op: u16, args: &[u32]) -> Vec<u32> {
            let mut v = Vec::with_capacity(1 + args.len());
            v.push((((1 + args.len()) as u32) << 16) | (op as u32));
            v.extend_from_slice(args);
            v
        }
        fn str_words(s: &str) -> Vec<u32> {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            while b.len() % 4 != 0 {
                b.push(0);
            }
            b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        let mut out = vec![0x0723_0203u32, 0x0001_0600, 0, 100, 0];
        let mut emit = |op: u16, args: &[u32]| out.extend(w_op(op, args));

        // Capabilities & memory model
        emit(17, &[1]); // Shader
        emit(17, &[11]); // Int64
        emit(17, &[5347]); // PhysicalStorageBufferAddresses
        emit(14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
        let mut ep = vec![5, 1]; // GLCompute, %1
        ep.extend(str_words("main"));
        ep.push(24); // %24 = var PushConstant
        emit(15, &ep);
        emit(16, &[1, 17, 1, 1, 1]); // LocalSize 1 1 1

        // Decorations
        emit(71, &[10, 2]); // Block on Pc struct
        emit(72, &[10, 0, 35, 0]); // Member 0 Offset 0
        emit(71, &[9, 6, 8]); // ArrayStride 8 on [u64; 6]
        emit(71, &[13, 2]); // Block on struct { u64 }
        emit(72, &[13, 0, 35, 0]);
        emit(71, &[15, 2]); // Block on struct { uvec4 }
        emit(72, &[15, 0, 35, 0]);

        // Types
        emit(19, &[2]); // void
        emit(33, &[3, 2]); // fn() -> void
        emit(20, &[4]); // bool
        emit(21, &[5, 32, 0]); // u32
        emit(21, &[6, 64, 0]); // u64
        emit(23, &[7, 5, 4]); // uvec4
        emit(43, &[5, 8, 6]); // const u32 6
        emit(28, &[9, 6, 8]); // [u64; 6]
        emit(30, &[10, 9]); // struct { [u64; 6] }
        emit(32, &[11, 9, 10]); // ptr PushConstant %10
        emit(32, &[12, 9, 6]); // ptr PushConstant u64
        emit(30, &[13, 6]); // struct { u64 }
        emit(32, &[14, 5349, 13]); // ptr PSB struct { u64 }
        emit(30, &[15, 7]); // struct { uvec4 }
        emit(32, &[16, 5349, 15]); // ptr PSB struct { uvec4 }
        emit(32, &[17, 5349, 6]); // ptr PSB u64
        emit(32, &[18, 5349, 7]); // ptr PSB uvec4

        // Constants
        emit(43, &[5, 20, 0]); // 0u
        emit(43, &[5, 21, 1]); // 1u
        emit(43, &[5, 22, 2]); // 2u
        emit(43, &[5, 23, 3]); // 3u
        emit(43, &[5, 25, 4]); // 4u
        emit(43, &[5, 26, 5]); // 5u
        emit(43, &[5, 27, 16]); // 16u
        emit(43, &[5, 28, 31]); // 31u
        emit(43, &[5, 30, 0x7FFF_FFFF]); // 0x7FFF_FFFFu
        emit(43, &[6, 31, 0, 0]); // 0u64
        emit(43, &[6, 32, 32, 0]); // 32u64

        // Global variable
        emit(59, &[11, 24, 9]); // %24 = var PushConstant

        // Function %1 = main
        emit(54, &[2, 1, 0, 3]);
        emit(248, &[40]); // Label %40

        // Load pc[0..6]
        emit(65, &[12, 41, 24, 20, 20]);
        emit(61, &[6, 42, 41]); // %42 = chunk_table_bda
        emit(65, &[12, 43, 24, 20, 21]);
        emit(61, &[6, 44, 43]); // %44 = gva
        emit(65, &[12, 45, 24, 20, 22]);
        emit(61, &[6, 46, 45]); // %46 = out_bda
        emit(65, &[12, 47, 24, 20, 23]);
        emit(61, &[6, 48, 47]); // %48 = w01
        emit(65, &[12, 49, 24, 20, 25]);
        emit(61, &[6, 50, 49]); // %50 = w23
        emit(65, &[12, 51, 24, 20, 26]);
        emit(61, &[6, 52, 51]); // %52 = mode

        // Branchless Chunk Table translation:
        // lo32 = u32(gva); hi32 = u32(gva >> 32); in_space = hi32 < 16u;
        // raw_chunk = (hi32 << 1) | (lo32 >> 31);
        // chunk_idx = in_space ? raw_chunk : 0u;
        // chunk_off = in_space ? (lo32 & 0x7FFF_FFFFu) : 0u;
        // host_bda = *(u64*)(chunk_table_bda + u64(chunk_idx << 3)) + u64(chunk_off);
        emit(113, &[5, 53, 44]); // lo32
        emit(194, &[6, 54, 44, 32]); // gva >> 32
        emit(113, &[5, 55, 54]); // hi32
        emit(176, &[4, 56, 55, 27]); // in_space = hi32 < 16u
        emit(196, &[5, 57, 55, 21]); // hi32 << 1
        emit(194, &[5, 58, 53, 28]); // lo32 >> 31
        emit(197, &[5, 59, 57, 58]); // raw_chunk
        emit(169, &[5, 60, 56, 59, 20]); // chunk_idx
        emit(199, &[5, 61, 53, 30]); // lo32 & 0x7FFF_FFFF
        emit(169, &[5, 62, 56, 61, 20]); // chunk_off
        emit(196, &[5, 63, 60, 23]); // chunk_idx << 3
        emit(113, &[6, 64, 63]); // u64(chunk_idx << 3)
        emit(128, &[6, 65, 42, 64]); // entry_addr
        emit(120, &[14, 66, 65]); // ptr PSB struct { u64 }
        emit(65, &[17, 67, 66, 20]); // ptr PSB u64
        emit(61, &[6, 68, 67, 2, 8]); // chunk_base (Aligned 8)
        emit(113, &[6, 69, 62]); // u64(chunk_off)
        emit(128, &[6, 70, 68, 69]); // host_bda
        emit(120, &[16, 71, 70]); // ptr PSB struct { uvec4 }
        emit(65, &[18, 72, 71, 20]); // ptr PSB uvec4

        // if (mode != 0) store uvec4 else load uvec4 -> out_bda
        emit(171, &[4, 73, 52, 31]); // is_write = mode != 0
        emit(247, &[90, 0]); // OpSelectionMerge %90 None
        emit(250, &[73, 80, 85]); // OpBranchConditional

        // Write branch %80
        emit(248, &[80]);
        emit(113, &[5, 81, 48]); // w0
        emit(194, &[6, 82, 48, 32]);
        emit(113, &[5, 83, 82]); // w1
        emit(113, &[5, 84, 50]); // w2
        emit(194, &[6, 86, 50, 32]);
        emit(113, &[5, 87, 86]); // w3
        emit(80, &[7, 88, 81, 83, 84, 87]); // uvec4(w0, w1, w2, w3)
        emit(62, &[72, 88, 2, 4]); // OpStore Aligned 4
        emit(249, &[90]);

        // Read branch %85
        emit(248, &[85]);
        emit(61, &[7, 91, 72, 2, 4]); // OpLoad uvec4 Aligned 4
        emit(120, &[16, 92, 46]); // ptr PSB struct { uvec4 }
        emit(65, &[18, 93, 92, 20]); // ptr PSB uvec4
        emit(62, &[93, 91, 2, 4]); // OpStore to out_bda Aligned 4
        emit(249, &[90]);

        // Merge %90
        emit(248, &[90]);
        emit(253, &[]);
        emit(56, &[]);
        out
    }

    struct SparseVaProbeHarness {
        device: ash::Device,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        cmd_pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        out_buf: vk::Buffer,
        out_mem: vk::DeviceMemory,
        out_ptr: *mut [u32; 4],
        out_bda: u64,
    }

    impl SparseVaProbeHarness {
        fn new(vk: &VkContext) -> Self {
            let d = &vk.device;
            let spv = build_sparse_va_probe_spv();
            let sm = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None) }
                .expect("sparse probe shader module");
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(48)];
            let layout = unsafe {
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)
            }
            .expect("sparse probe pipeline layout");
            let entry = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(sm)
                .name(entry);
            let pipeline = unsafe {
                d.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                    None,
                )
            }
            .expect("sparse probe compute pipeline")[0];
            unsafe { d.destroy_shader_module(sm, None) };

            let cmd_pool = unsafe {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(vk.queue_families.graphics_compute)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .expect("sparse probe cmd_pool");
            let cmd = unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .expect("sparse probe cmd")[0];

            // Allocate 64-byte HOST_VISIBLE | HOST_COHERENT | HOST_CACHED output buffer for readback.
            let out_info = vk::BufferCreateInfo::default()
                .size(64)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let out_buf = unsafe { d.create_buffer(&out_info, None) }.expect("probe out_buf");
            let reqs = unsafe { d.get_buffer_memory_requirements(out_buf) };
            let mt = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT
                        | vk::MemoryPropertyFlags::HOST_CACHED,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .expect("HOST_CACHED memory type");
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mt)
                .push_next(&mut flags);
            let out_mem = unsafe { d.allocate_memory(&alloc, None) }.expect("probe out_mem");
            unsafe { d.bind_buffer_memory(out_buf, out_mem, 0) }.expect("probe bind out_buf");
            let out_ptr = unsafe { crate::own_ranges::map(d, out_mem, reqs.size, "hamlet.test.sparse_probe_out") }
                .expect("probe map out_mem")
                .cast::<[u32; 4]>();
            let out_bda = unsafe {
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(out_buf))
            };
            Self {
                device: d.clone(),
                layout,
                pipeline,
                cmd_pool,
                cmd,
                out_buf,
                out_mem,
                out_ptr,
                out_bda,
            }
        }

        fn dispatch_op(&self, vk: &VkContext, chunk_table_bda: u64, gva: u64, write_vals: Option<[u32; 4]>) -> [u32; 4] {
            let d = &self.device;
            let (w01, w23, mode) = match write_vals {
                Some([w0, w1, w2, w3]) => (
                    (w0 as u64) | ((w1 as u64) << 32),
                    (w2 as u64) | ((w3 as u64) << 32),
                    1u64,
                ),
                None => {
                    // Poison output slot with sentinel before read so a missed store cannot pass by accident.
                    unsafe { self.out_ptr.write([0xCAFE_BABEu32; 4]) };
                    (0, 0, 0)
                }
            };
            let pc: [u64; 6] = [chunk_table_bda, gva, self.out_bda, w01, w23, mode];
            let pc_bytes: [u8; 48] = unsafe { std::mem::transmute(pc) };
            unsafe {
                d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                d.begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::HOST_WRITE | vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                d.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
                d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                d.cmd_push_constants(self.cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc_bytes);
                d.cmd_dispatch(self.cmd, 1, 1, 1);
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&post));
                d.end_command_buffer(self.cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, self.cmd).unwrap();
            unsafe { self.out_ptr.read() }
        }

        fn read_uvec4(&self, vk: &VkContext, chunk_table_bda: u64, gva: u64) -> [u32; 4] {
            self.dispatch_op(vk, chunk_table_bda, gva, None)
        }

        fn write_uvec4(&self, vk: &VkContext, chunk_table_bda: u64, gva: u64, vals: [u32; 4]) {
            let _ = self.dispatch_op(vk, chunk_table_bda, gva, Some(vals));
        }
    }

    impl Drop for SparseVaProbeHarness {
        fn drop(&mut self) {
            let d = &self.device;
            unsafe {
                let _ = d.device_wait_idle();
                d.destroy_pipeline(self.pipeline, None);
                d.destroy_pipeline_layout(self.layout, None);
                d.destroy_command_pool(self.cmd_pool, None);
                d.destroy_buffer(self.out_buf, None);
                crate::own_ranges::free(d, self.out_mem);
            }
        }
    }

    #[test]
    fn sparse_va_chunk_array_aliasing_strict_guards_straddle_padding_eviction_and_rollback_clean() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        assert!(vk.caps.has_sparse_va, "RX 7800 XT must support hardware sparse VA");

        let mirror = enabled_mirror(&vk);
        assert!(mirror.is_enabled(), "VramMirrorPool must enable on ReBAR GPU");
        let rebar_mt = mirror.rebar_memory_type().expect("ReBAR memory type");
        let spill_mt = mirror.spill_memory_type().expect("Spill Slab memory type");
        assert_ne!(rebar_mt, spill_mt);

        // (a) 32 x 2 GiB Sparse VA Chunk creation, 64 KiB alignment, ReBAR + Spill memory-type
        //     compatibility, 256-byte Chunk Table in ReBAR returned from `table_bda()`.
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).unwrap();
        assert!(pt.is_sparse(), "VkPageTable must activate hardware sparse VA");
        assert!(mirror.is_sparse_va_enabled(), "sparse tracking must activate on VramMirrorPool");
        assert_ne!(pt.table_bda(), 0);
        assert_eq!(pt.table_bda() >> 48, 0);
        assert_eq!(pt.null_page_bda(), 0, "sparse mode allocates no legacy null page");
        let bdas = *pt.sparse_chunk_bdas().expect("32 chunk BDAs");
        let mut unique_bdas = std::collections::HashSet::new();
        for i in 0..SPARSE_CHUNK_COUNT {
            let buf = pt.sparse_chunk_buffer(i).expect("chunk buffer handle");
            assert_ne!(buf, vk::Buffer::null());
            let reqs = unsafe { vk.device.get_buffer_memory_requirements(buf) };
            assert_eq!(reqs.alignment, GUEST_PAGE_SIZE, "chunk[{i}] alignment must be 64 KiB");
            assert_ne!(reqs.memory_type_bits & (1u32 << rebar_mt), 0, "chunk[{i}] must accept ReBAR mem_type");
            assert_ne!(reqs.memory_type_bits & (1u32 << spill_mt), 0, "chunk[{i}] must accept Spill mem_type");
            assert_ne!(bdas[i], 0);
            assert_eq!(bdas[i] >> 48, 0, "chunk[{i}] BDA must fit in 48 bits");
            assert!(unique_bdas.insert(bdas[i]), "every Sparse VA Chunk BDA must be distinct");
            assert!(pt.describe_device_address(bdas[i] + 0x1000).is_some());
        }
        assert!(pt.describe_device_address(pt.table_bda()).is_some());

        let probe = SparseVaProbeHarness::new(&vk);
        let ct_bda = pt.table_bda();

        // (b) SPARSE_ALIASED cross-chunk physical-page aliasing between ReBAR (mem_type=2) and
        //     Spill Slab (mem_type=3) tiles + O(1) sparse_bound deduplication.
        let key_rebar = PhysicalPageKey(0x2000);
        let key_spill = PhysicalPageKey(0x2001);
        let gp_rebar_c0: u32 = 300; // chunk 0 (low space)
        let gp_rebar_c2: u32 = HIGH_FIRST + 5; // chunk 2 (high window)
        let gp_spill_c1: u32 = CHUNK_PAGES + 10; // chunk 1 (low space upper 2 GiB)
        let gp_spill_c31: u32 = TABLE_PAGES - 1; // chunk 31 (top page of 64 GiB!)

        let init_rebar = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        let b_rebar = mirror
            .ensure_native_backing_for_page(
                key_rebar.0,
                &[gp_rebar_c0, gp_rebar_c2],
                true,
                &|dst| {
                    dst.copy_from_slice(&init_rebar);
                    true
                },
            )
            .expect("ReBAR native binding");
        assert_eq!(b_rebar.backing, MirrorBacking::Rebar);
        assert_eq!(b_rebar.memory_offset % GUEST_PAGE_SIZE, 0);
        assert_eq!(mirror.lookup_native_binding_by_key(key_rebar), Some(b_rebar));
        assert_eq!(mirror.lookup_native_binding_by_bda(b_rebar.bda), Some(b_rebar));
        assert_eq!(mirror.lookup_native_binding_by_guest_page(gp_rebar_c0), Some(b_rebar));
        assert_eq!(mirror.lookup_native_binding_by_guest_page(gp_rebar_c2), Some(b_rebar));

        let init_spill = vec![0x22u8; GUEST_PAGE_SIZE as usize];
        let _ = mirror
            .place_in_spill_slab(key_spill, &init_spill, &[gp_spill_c1, gp_spill_c31])
            .expect("Spill Slab native binding");
        let b_spill = mirror
            .lookup_native_binding_by_key(key_spill)
            .expect("Spill Slab binding lookup");
        assert_eq!(b_spill.backing, MirrorBacking::Spill);
        assert_eq!(b_spill.memory_offset % GUEST_PAGE_SIZE, 0);
        assert_ne!(b_spill.memory, b_rebar.memory);
        assert_eq!(mirror.lookup_native_binding_by_bda(b_spill.bda), Some(b_spill));

        let queued_updates = mirror.take_pending_sparse_binds();
        assert_eq!(queued_updates.len(), 4, "all 4 aliased guest pages queued sparse binds");
        pt.queue_sparse_updates(&queued_updates);
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 4);
        assert_eq!(pt.sparse_bound_page_count(), 4);
        assert_eq!(pt.sparse_bound_binding(gp_rebar_c0), Some(SparsePageTarget::from(b_rebar)));
        assert_eq!(pt.sparse_bound_binding(gp_rebar_c2), Some(SparsePageTarget::from(b_rebar)));
        assert_eq!(pt.sparse_bound_binding(gp_spill_c1), Some(SparsePageTarget::from(b_spill)));
        assert_eq!(pt.sparse_bound_binding(gp_spill_c31), Some(SparsePageTarget::from(b_spill)));

        // O(1) deduplication: re-queuing identical binding skips immediately and flushes 0 entries.
        assert!(
            !pt.queue_sparse_bind(gp_rebar_c0, Some(SparsePageTarget::from(b_rebar))),
            "identical binding must be skipped in O(1)"
        );
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 0);

        // GPU write through chunk 0 -> GPU read through aliased chunk 2 (ReBAR physical alias).
        let pat_rebar = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        probe.write_uvec4(&vk, ct_bda, ((gp_rebar_c0 as u64) << GUEST_PAGE_SHIFT) + 0x100, pat_rebar);
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, ((gp_rebar_c2 as u64) << GUEST_PAGE_SHIFT) + 0x100),
            pat_rebar,
            "SPARSE_ALIASED ReBAR tile must observe identical bytes across chunk 0 and chunk 2"
        );
        // CPU readback via HOST_CACHED staging matches bit-for-bit.
        let mut rb_rebar = [0u8; 16];
        assert!(mirror.overlay_mirrored_reads((key_rebar.0 << GUEST_PAGE_SHIFT) + 0x100, &mut rb_rebar));
        let rb_words: [u32; 4] = unsafe { std::mem::transmute(rb_rebar) };
        assert_eq!(rb_words, pat_rebar);

        // GPU write through chunk 1 -> GPU read through aliased chunk 31 (Spill Slab physical alias).
        let pat_spill = [0xA1B2_C3D4, 0xE5F6_0718, 0x293A_4B5C, 0x6D7E_8F90];
        probe.write_uvec4(&vk, ct_bda, ((gp_spill_c1 as u64) << GUEST_PAGE_SHIFT) + 0x200, pat_spill);
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, ((gp_spill_c31 as u64) << GUEST_PAGE_SHIFT) + 0x200),
            pat_spill,
            "SPARSE_ALIASED Spill Slab tile must observe identical bytes across chunk 1 and chunk 31"
        );
        let mut rb_spill = [0u8; 16];
        assert!(mirror.overlay_mirrored_reads((key_spill.0 << GUEST_PAGE_SHIFT) + 0x200, &mut rb_spill));
        let rb_spill_words: [u32; 4] = unsafe { std::mem::transmute(rb_spill) };
        assert_eq!(rb_spill_words, pat_spill);

        // (c) Hardware residencyNonResidentStrict zero-read & silent drop-write on guard, poison,
        //     unmapped high-window, OOB >= 64 GiB, and image-excluded pages (+ explicit override).
        assert!(!pt.queue_sparse_bind(0, Some(SparsePageTarget::from(b_rebar))));
        assert!(!pt.queue_sparse_bind(GUARD_PAGES - 1, Some(SparsePageTarget::from(b_rebar))));
        assert!(!pt.queue_sparse_bind(HIGH_GUARD_FIRST, Some(SparsePageTarget::from(b_rebar))));
        assert!(!pt.queue_sparse_bind(GUEST_PAGES - 1, Some(SparsePageTarget::from(b_rebar))));
        assert!(pt.sparse_bound_binding(0).is_none());
        assert!(pt.sparse_bound_binding(HIGH_GUARD_FIRST).is_none());

        let poison_drop = [0xDEAD_BEEF, 0xBAD0_C0DE, 0xFEAD_FACE, 0x1337_C0DE];
        for &gva in &[
            0x0000_0000u64,                                    // low guard band start (chunk 0)
            0x00FF_FFE0u64,                                    // low guard band end (chunk 0)
            POISON_GUEST_VA,                                   // poison window start (chunk 1)
            0xFFFF_FFE0u64,                                    // poison window end (chunk 1)
            ((HIGH_FIRST + 100) as u64) << GUEST_PAGE_SHIFT,   // unmapped high-window page (chunk 2)
            GUEST_SPACE_BYTES,                                 // OOB == 64 GiB (clamped to chunk 0 + 0)
            0xFFFF_FFFF_FFFF_FFF0u64,                          // OOB max u64 (clamped to chunk 0 + 0)
        ] {
            assert_eq!(probe.read_uvec4(&vk, ct_bda, gva), [0, 0, 0, 0], "unbound VA {gva:#x} must read zero");
            probe.write_uvec4(&vk, ct_bda, gva, poison_drop);
            assert_eq!(
                probe.read_uvec4(&vk, ct_bda, gva),
                [0, 0, 0, 0],
                "store to unbound VA {gva:#x} must be silently dropped"
            );
        }

        // Image-excluded page in sparse mode backs in `HOST_CACHED` Spill (`HostClean`, NOT ReBAR,
        // NOT `PinnedHost`) on passive ensure so dual-use buffers sharing a 64 KiB page with a
        // texture/RT stay bound and coherent, and promotes cleanly to ReBAR on `explicit_buffer=true`.
        let key_img = PhysicalPageKey(0x2050);
        let gp_img: u32 = HIGH_FIRST + 150;
        mirror.mark_image_excluded_range(key_img.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
        let b_img_spill = mirror
            .ensure_native_backing_for_page(key_img.0, &[gp_img], false, &|dst| {
                dst.fill(0x77);
                true
            })
            .expect("sparse passive ensure on image-excluded page must back in Spill, not None");
        assert_eq!(b_img_spill.backing, MirrorBacking::Spill);
        assert_eq!(
            mirror.page_owner_state(key_img),
            Some(crate::vram_mirror::PageOwnerState::HostClean),
            "passive image-excluded Spill page must stay HostClean (not PinnedHost)"
        );
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(pt.sparse_bound_binding(gp_img), Some(SparsePageTarget::from(b_img_spill)));
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, (gp_img as u64) << GUEST_PAGE_SHIFT),
            [0x7777_7777; 4],
            "passive image-excluded Spill page must be immediately readable after sparse bind"
        );
        let b_img = mirror
            .ensure_native_backing_for_page(key_img.0, &[gp_img], true, &|dst| {
                dst.fill(0x77);
                true
            })
            .expect("explicit buffer-view override must promote dual-use page to ReBAR");
        assert_eq!(b_img.backing, MirrorBacking::Rebar);
        assert_eq!(
            mirror.page_owner_state(key_img),
            Some(crate::vram_mirror::PageOwnerState::VramClean)
        );
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(pt.sparse_bound_binding(gp_img), Some(SparsePageTarget::from(b_img)));
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, (gp_img as u64) << GUEST_PAGE_SHIFT),
            [0x7777_7777; 4],
            "explicit buffer override must remain readable immediately after ReBAR sparse rebind"
        );

        // (d) Single uvec4 load/store straddling a 64 KiB seam between two physically discontiguous
        //     tiles (ReBAR tile at p, Spill Slab tile at p + 1) inside one 2 GiB chunk!
        let gp_seam: u32 = HIGH_FIRST + 200; // chunk 2
        assert!(pt.queue_sparse_bind(gp_seam, Some(SparsePageTarget::from(b_rebar))));
        assert!(pt.queue_sparse_bind(gp_seam + 1, Some(SparsePageTarget::from(b_spill))));
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 2);
        let seam_va = ((gp_seam as u64) << GUEST_PAGE_SHIFT) + 0xFFF8;
        let seam_pat = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
        probe.write_uvec4(&vk, ct_bda, seam_va, seam_pat);
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, seam_va),
            seam_pat,
            "single uvec4 load/store straddling 64 KiB ReBAR|Spill seam must match bit-for-bit"
        );
        // Independently verify first 8 bytes landed at end of ReBAR tile and last 8 bytes at start of Spill tile.
        let mut tail_rebar = [0u8; 8];
        let mut head_spill = [0u8; 8];
        assert!(mirror.overlay_mirrored_reads((key_rebar.0 << GUEST_PAGE_SHIFT) + 0xFFF8, &mut tail_rebar));
        assert!(mirror.overlay_mirrored_reads(key_spill.0 << GUEST_PAGE_SHIFT, &mut head_spill));
        assert_eq!(u32::from_le_bytes(tail_rebar[0..4].try_into().unwrap()), seam_pat[0]);
        assert_eq!(u32::from_le_bytes(tail_rebar[4..8].try_into().unwrap()), seam_pat[1]);
        assert_eq!(u32::from_le_bytes(head_spill[0..4].try_into().unwrap()), seam_pat[2]);
        assert_eq!(u32::from_le_bytes(head_spill[4..8].try_into().unwrap()), seam_pat[3]);

        // (e) Sub-64-KiB unaligned host-view padding (zero VK_EXT_external_memory_host imports,
        //     64 KiB alignment, exact payload bytes, zero-padded tail, dirty sync).
        let mut unaligned_backing = vec![0xEEu8; (3 * GUEST_PAGE_SIZE) as usize];
        let raw_ptr = unaligned_backing.as_ptr() as u64;
        let aligned_page = raw_ptr.next_multiple_of(GUEST_PAGE_SIZE);
        let unaligned_host = aligned_page + 0x1230; // strictly non-64-KiB aligned
        let view_len = 4096usize;
        let view_off = (unaligned_host - raw_ptr) as usize;
        for i in 0..(view_len / 4) {
            let word = 0x5A00_0000u32 + i as u32;
            unaligned_backing[view_off + i * 4..view_off + (i + 1) * 4].copy_from_slice(&word.to_le_bytes());
        }
        let mut alias_space = GuestAliasSpace::new();
        let unaligned_gva = alias_space.alias(unaligned_host, view_len as u64).unwrap();
        let unaligned_gp = (unaligned_gva >> GUEST_PAGE_SHIFT) as u32;
        let mut host_mem = HostMemoryImporter::new(&vk);
        pt.sync_with_mirror(&vk, &mut host_mem, alias_space.regions(), Some(&mirror));
        assert_eq!(
            host_mem.total_imports(),
            0,
            "sparse VA sync must import ZERO VK_EXT_external_memory_host windows (0 VUID-00920)"
        );
        assert_eq!(mirror.padded_host_view_count(), 1);
        assert!(
            mirror.take_pending_sparse_binds().is_empty(),
            "sync_with_mirror must drain mirror pending_sparse_binds cleanly without double-queuing"
        );
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        let padded_target = pt.sparse_bound_binding(unaligned_gp).expect("padded view must be bound");
        assert_eq!(padded_target.memory_offset % GUEST_PAGE_SIZE, 0, "padded slot offset must be 64 KiB aligned");

        // GPU reads payload start, payload end, and zero-padded tail (never leaking 0xEE neighbors).
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, unaligned_gva),
            [0x5A00_0000, 0x5A00_0001, 0x5A00_0002, 0x5A00_0003]
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, unaligned_gva + (view_len as u64 - 16)),
            [0x5A00_03FC, 0x5A00_03FD, 0x5A00_03FE, 0x5A00_03FF]
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, unaligned_gva + view_len as u64),
            [0, 0, 0, 0],
            "tail immediately past sub-64-KiB view must read zero"
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, unaligned_gva + GUEST_PAGE_SIZE - 16),
            [0, 0, 0, 0],
            "end of 64 KiB padded slot must read zero"
        );

        // Dirty sync updates the padded slot while keeping tail zeroed, and skips unchanged views.
        let updated_word = 0x7C7C_8888u32;
        unaligned_backing[view_off..view_off + 4].copy_from_slice(&updated_word.to_le_bytes());
        assert_eq!(
            mirror.sync_all_padded_host_views(&|addr, dst| try_read_host_bytes(addr, dst)),
            1
        );
        assert_eq!(
            mirror.sync_all_padded_host_views(&|addr, dst| try_read_host_bytes(addr, dst)),
            0,
            "unchanged padded host view must skip redundant write"
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, unaligned_gva)[0],
            updated_word,
            "dirty sync must refresh padded host view"
        );
        assert_eq!(probe.read_uvec4(&vk, ct_bda, unaligned_gva + view_len as u64), [0, 0, 0, 0]);

        // (f) Rebar -> Spill LRU eviction, PinnedHost demotion, and invalidation rebind/unbind
        //     across all aliased guest pages without data loss.
        let key_evict = PhysicalPageKey(0x2100);
        let gp_ev_a: u32 = 400; // chunk 0
        let gp_ev_b: u32 = HIGH_FIRST + 300; // chunk 2
        let evict_shadow = std::sync::Mutex::new(vec![0x33u8; GUEST_PAGE_SIZE as usize]);
        let b_ev0 = mirror
            .ensure_native_backing_for_page(key_evict.0, &[gp_ev_a, gp_ev_b], true, &|dst| {
                dst.copy_from_slice(&evict_shadow.lock().unwrap());
                true
            })
            .expect("evict test page in ReBAR");
        assert_eq!(b_ev0.backing, MirrorBacking::Rebar);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 2);

        // GPU writes a distinctive pattern through gp_ev_a and marks page VramGpuDirty.
        let ev_pat = [0xFACE_0001, 0xFACE_0002, 0xFACE_0003, 0xFACE_0004];
        probe.write_uvec4(&vk, ct_bda, (gp_ev_a as u64) << GUEST_PAGE_SHIFT, ev_pat);
        assert!(mirror.mark_gpu_write_4k_slices(key_evict, 0x0001));

        // Evict ReBAR pages until `key_evict` moves to a native Spill Slab (flushing VramGpuDirty).
        let live_rebar = mirror.stats().rebar_live_pages as usize;
        let (_pt_updates, _disarmed) = mirror.evict_rebar_pages_to_spill(
            live_rebar,
            &|_, _| false,
            &|k, data, _, _| {
                if k == key_evict {
                    evict_shadow.lock().unwrap().copy_from_slice(data);
                }
            },
        );
        {
            let flushed = evict_shadow.lock().unwrap();
            let flushed_words: [u32; 4] = [
                u32::from_le_bytes(flushed[0..4].try_into().unwrap()),
                u32::from_le_bytes(flushed[4..8].try_into().unwrap()),
                u32::from_le_bytes(flushed[8..12].try_into().unwrap()),
                u32::from_le_bytes(flushed[12..16].try_into().unwrap()),
            ];
            assert_eq!(flushed_words, ev_pat, "VramGpuDirty eviction must flush GPU bytes to Host Shadow");
        }
        assert_eq!(mirror.page_backing(key_evict), Some(MirrorBacking::Spill));
        let b_ev_spill = mirror.lookup_native_binding_by_key(key_evict).expect("evicted Spill binding");
        assert_eq!(b_ev_spill.backing, MirrorBacking::Spill);
        assert_ne!(b_ev_spill.memory, b_ev0.memory);

        let evict_sparse = mirror.take_pending_sparse_binds();
        assert!(
            evict_sparse.iter().any(|u| u.guest_page == gp_ev_a && u.binding == Some(b_ev_spill))
                && evict_sparse.iter().any(|u| u.guest_page == gp_ev_b && u.binding == Some(b_ev_spill)),
            "Rebar -> Spill eviction must queue sparse rebinds for all aliased guest pages"
        );
        pt.queue_sparse_updates(&evict_sparse);
        assert!(pt.flush_sparse_binds_sync(&vk).unwrap() >= 2);
        assert_eq!(pt.sparse_bound_binding(gp_ev_a), Some(SparsePageTarget::from(b_ev_spill)));
        assert_eq!(pt.sparse_bound_binding(gp_ev_b), Some(SparsePageTarget::from(b_ev_spill)));
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, (gp_ev_a as u64) << GUEST_PAGE_SHIFT),
            ev_pat,
            "evicted page gp_ev_a must preserve GPU-written data without loss"
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, (gp_ev_b as u64) << GUEST_PAGE_SHIFT),
            ev_pat,
            "evicted alias gp_ev_b must preserve GPU-written data without loss"
        );

        // PinnedHost demotion rebinds all aliases to a fresh Spill Slab slot cleanly.
        let mut demote_data = vec![0x44u8; GUEST_PAGE_SIZE as usize];
        let demote_pat = [0x9000_0001u32, 0x9000_0002, 0x9000_0003, 0x9000_0004];
        for (i, &w) in demote_pat.iter().enumerate() {
            demote_data[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        assert!(mirror.demote_to_pinned_host(key_evict, &demote_data, true).is_some());
        let b_demoted = mirror.lookup_native_binding_by_key(key_evict).expect("demoted Spill binding");
        assert_eq!(b_demoted.backing, MirrorBacking::Spill);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 2);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_ev_a as u64) << GUEST_PAGE_SHIFT), demote_pat);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_ev_b as u64) << GUEST_PAGE_SHIFT), demote_pat);

        // Invalidation unbinds all aliases cleanly (`VK_NULL_HANDLE` -> reads zero).
        let detached = mirror.invalidate_host_range(key_evict.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
        assert_eq!(detached.len(), 2);
        let unbind_updates = mirror.take_pending_sparse_binds();
        assert_eq!(unbind_updates.len(), 2);
        assert!(unbind_updates.iter().all(|u| u.binding.is_none()));
        pt.queue_sparse_updates(&unbind_updates);
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 2);
        assert!(pt.sparse_bound_binding(gp_ev_a).is_none());
        assert!(pt.sparse_bound_binding(gp_ev_b).is_none());
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_ev_a as u64) << GUEST_PAGE_SHIFT), [0, 0, 0, 0]);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_ev_b as u64) << GUEST_PAGE_SHIFT), [0, 0, 0, 0]);

        // (g) HAMLET_SPARSE_VA=0 and HAMLET_VRAM_MIRROR=0 rollback parity -> legacy 8 MiB PT.
        let pt_legacy = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), false).unwrap();
        assert!(!pt_legacy.is_sparse(), "request_sparse=false must stay on legacy 8 MiB PT");
        assert_ne!(pt_legacy.table_bda(), 0);
        assert_ne!(pt_legacy.null_page_bda(), 0);
        assert!(pt_legacy.sparse_chunk_buffer(0).is_none());

        let disabled_mirror = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::disabled());
        let pt_fallback = VkPageTable::new_with_sparse_mode(&vk, Some(&disabled_mirror), true).unwrap();
        assert!(
            !pt_fallback.is_sparse(),
            "disabled VramMirrorPool must fall back cleanly to legacy 8 MiB PT"
        );
        assert_ne!(pt_fallback.null_page_bda(), 0);
        assert!(pt_fallback.sparse_chunk_buffer(0).is_none());

        // Strict teardown order: drop sparse VkPageTables & probe before destroying VramMirrorPool!
        drop(pt_fallback);
        drop(pt_legacy);
        drop(probe);
        drop(pt);
        drop(host_mem);
        disabled_mirror.destroy();
        mirror.destroy();
        drop(unaligned_backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn sparse_va_aligned_sub64k_sharing_own_ranges_padding_and_gpu_write_excluded_spill() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        assert!(vk.caps.has_sparse_va);
        let mirror = enabled_mirror(&vk);
        assert!(mirror.is_enabled());
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).unwrap();
        assert!(pt.is_sparse());
        let probe = SparseVaProbeHarness::new(&vk);
        let ct_bda = pt.table_bda();

        // 1. 64 KiB-aligned sub-64-KiB view inside a committed 64 KiB host page shares the
        //    canonical 64 KiB Physical Mirror Page cleanly (no duplicate padded slot needed).
        let mut host_backing = vec![0xAAu8; (4 * GUEST_PAGE_SIZE) as usize];
        let raw_base = host_backing.as_ptr() as u64;
        let page0 = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let page1 = page0 + GUEST_PAGE_SIZE;
        let off0 = (page0 - raw_base) as usize;
        let off1 = (page1 - raw_base) as usize;
        let pat0 = [0x1020_3040u32, 0x5060_7080, 0x90A0_B0C0, 0xD0E0_F001];
        for (i, &w) in pat0.iter().enumerate() {
            host_backing[off0 + i * 4..off0 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let pat1 = [0xCAFE_0001u32, 0xCAFE_0002, 0xCAFE_0003, 0xCAFE_0004];
        for (i, &w) in pat1.iter().enumerate() {
            host_backing[off1 + i * 4..off1 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut alias_space = GuestAliasSpace::new();
        let gva_shared = alias_space.alias(page0, 4096).unwrap();
        let gp_shared = (gva_shared >> GUEST_PAGE_SHIFT) as u32;
        let mut host_mem = HostMemoryImporter::new(&vk);
        pt.sync_with_mirror(&vk, &mut host_mem, alias_space.regions(), Some(&mirror));
        assert_eq!(host_mem.total_imports(), 0);
        assert_eq!(mirror.padded_host_view_count(), 0, "safe aligned sub-64 KiB view shares canonical page");
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        let b_shared = mirror
            .lookup_native_binding_by_host_page(page0 >> GUEST_PAGE_SHIFT)
            .expect("canonical page resident");
        assert_eq!(pt.sparse_bound_binding(gp_shared), Some(SparsePageTarget::from(b_shared)));
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva_shared), pat0);

        // 1b. Two distinct non-64-KiB-aligned views inside the SAME committed 64 KiB host page
        //     aliased via `alias_sharing_enclosing_page` share ONE canonical Physical Mirror Page!
        let page2 = page1 + GUEST_PAGE_SIZE;
        let off2 = (page2 - raw_base) as usize;
        let pat2a = [0x1111_0001u32, 0x1111_0002, 0x1111_0003, 0x1111_0004];
        let pat2b = [0x2222_0001u32, 0x2222_0002, 0x2222_0003, 0x2222_0004];
        for (i, &w) in pat2a.iter().enumerate() {
            host_backing[off2 + 0x100 + i * 4..off2 + 0x100 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, &w) in pat2b.iter().enumerate() {
            host_backing[off2 + 0x2200 + i * 4..off2 + 0x2200 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let gva_2a = alias_space.alias_sharing_enclosing_page(page2 + 0x100, 256).unwrap();
        let gva_2b = alias_space.alias_sharing_enclosing_page(page2 + 0x2200, 256).unwrap();
        assert_eq!(
            gva_2a >> GUEST_PAGE_SHIFT,
            gva_2b >> GUEST_PAGE_SHIFT,
            "two unaligned views inside one committed 64 KiB host page must share one guest page"
        );
        pt.sync_with_mirror(&vk, &mut host_mem, alias_space.regions(), Some(&mirror));
        assert_eq!(mirror.padded_host_view_count(), 0);
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva_2a), pat2a);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva_2b), pat2b);

        // 2. 64 KiB-aligned sub-64-KiB view whose tail overlaps Hamlet's `own_ranges` MUST NOT
        //    share the enclosing 64 KiB host page: it falls back to a padded 64 KiB native slot
        //    with zero-padded tail!
        crate::own_ranges::register_raw(page1 + 4096, 4096, "hamlet.test.synthetic_own_tail");
        let gva_own_tail = alias_space.alias(page1, 4096).unwrap();
        let gp_own_tail = (gva_own_tail >> GUEST_PAGE_SHIFT) as u32;
        pt.sync_with_mirror(&vk, &mut host_mem, alias_space.regions(), Some(&mirror));
        crate::own_ranges::release_raw(page1 + 4096);
        assert_eq!(host_mem.total_imports(), 0);
        assert_eq!(mirror.padded_host_view_count(), 1, "own_ranges tail overlap must use padded slot");
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert!(pt.sparse_bound_binding(gp_own_tail).is_some());
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva_own_tail), pat1);
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, gva_own_tail + 4096),
            [0, 0, 0, 0],
            "padded slot tail must read zero (never exposing own_ranges bytes)"
        );

        // 2b. GPU write to ReBAR padded view is visible to `overlay_mirrored_reads` and survives
        //     `mark_gpu_writable_guest_range_with_flush` migration to a native Spill Slab!
        let padded_gpu_pat = [0xBEEF_1111u32, 0xBEEF_2222, 0xBEEF_3333, 0xBEEF_4444];
        probe.write_uvec4(&vk, ct_bda, gva_own_tail, padded_gpu_pat);
        let mut padded_rb = [0u8; 16];
        assert!(mirror.overlay_mirrored_reads(page1, &mut padded_rb));
        assert_eq!(unsafe { std::mem::transmute::<[u8; 16], [u32; 4]>(padded_rb) }, padded_gpu_pat);
        let _ = mirror.mark_gpu_writable_guest_range_with_flush(gva_own_tail, 4096, None);
        let migrated_padded = mirror
            .lookup_native_binding_by_guest_page(gp_own_tail)
            .expect("padded view must stay natively bound in Spill Slab after mark_gpu_writable");
        assert_eq!(migrated_padded.backing, MirrorBacking::Spill);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva_own_tail), padded_gpu_pat);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva_own_tail + 4096), [0, 0, 0, 0]);

        // 3. Marking a LIVE ReBAR canonical page GPU-writable in sparse VA mode migrates all
        //    aliases cleanly to a native Spill Slab (never unbinding to VK_NULL_HANDLE) without
        //    data loss, and future `ensure_native_backing_for_page` allocates directly in Spill.
        let key_live_uav = PhysicalPageKey(0x2201);
        let gp_uav_a: u32 = HIGH_FIRST + 401;
        let gp_uav_b: u32 = HIGH_FIRST + 402;
        let b_live0 = mirror
            .ensure_native_backing_for_page(key_live_uav.0, &[gp_uav_a, gp_uav_b], true, &|dst| {
                dst.fill(0x12);
                true
            })
            .expect("live page in ReBAR");
        assert_eq!(b_live0.backing, MirrorBacking::Rebar);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 2);
        let live_uav_pat = [0xAAAA_0001u32, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004];
        probe.write_uvec4(&vk, ct_bda, (gp_uav_a as u64) << GUEST_PAGE_SHIFT, live_uav_pat);
        assert!(mirror.mark_gpu_write_4k_slices(key_live_uav, 0x0001));
        let flushed_flag = std::sync::atomic::AtomicBool::new(false);
        let _ = mirror.mark_gpu_writable_range_with_flush(
            key_live_uav.0 << GUEST_PAGE_SHIFT,
            GUEST_PAGE_SIZE,
            Some(&|k, _, _, _| {
                if k == key_live_uav {
                    flushed_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }),
        );
        assert!(flushed_flag.load(std::sync::atomic::Ordering::Relaxed));
        let b_live_spill = mirror
            .lookup_native_binding_by_key(key_live_uav)
            .expect("live GPU-writable page must remain natively bound in Spill Slab");
        assert_eq!(b_live_spill.backing, MirrorBacking::Spill);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 2);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_uav_a as u64) << GUEST_PAGE_SHIFT), live_uav_pat);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_uav_b as u64) << GUEST_PAGE_SHIFT), live_uav_pat);

        // 4. `TrackablePageResolver` returning `false` routes untracked pages directly to native
        //    HOST_CACHED Spill Slab (never promoting untracked pages into ReBAR VRAM).
        let key_untracked = PhysicalPageKey(0x2202);
        let gp_untracked: u32 = HIGH_FIRST + 403;
        mirror.set_trackable_page_resolver(std::sync::Arc::new(move |hp| hp != key_untracked.0));
        let b_untracked = mirror
            .ensure_native_backing_for_page(key_untracked.0, &[gp_untracked], true, &|dst| {
                dst.fill(0x66);
                true
            })
            .expect("untracked page must get native Spill Slab backing");
        assert_eq!(b_untracked.backing, MirrorBacking::Spill);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_untracked as u64) << GUEST_PAGE_SHIFT), [0x6666_6666; 4]);

        // Pre-marked `gpu_write_excluded` page allocates directly in native Spill Slab.
        let key_uav = PhysicalPageKey(0x2200);
        let gp_uav: u32 = HIGH_FIRST + 400;
        let _ = mirror.mark_gpu_writable_range(key_uav.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
        let b_uav = mirror
            .ensure_native_backing_for_page(key_uav.0, &[gp_uav], true, &|dst| {
                dst.fill(0x55);
                true
            })
            .expect("gpu_write_excluded page must get native Spill Slab backing");
        assert_eq!(b_uav.backing, MirrorBacking::Spill);
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (gp_uav as u64) << GUEST_PAGE_SHIFT), [0x5555_5555; 4]);

        drop(probe);
        drop(pt);
        drop(host_mem);
        mirror.destroy();
        drop(host_backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn sparse_va_coalescing_pre_frame_hoist_conflict_planner_and_burst_pacing() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        assert!(vk.caps.has_sparse_va);
        let mirror = enabled_mirror(&vk);
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).unwrap();
        assert!(pt.is_sparse());
        let probe = SparseVaProbeHarness::new(&vk);
        let ct_bda = pt.table_bda();

        // Allocate 24 distinct physical pages (20 contiguous in ReBAR slab 0 + 4 extra for unbind/overwrite).
        let mut bindings = Vec::new();
        for i in 0u64..24 {
            let pat = (0x30 + i as u8).wrapping_mul(3);
            let b = mirror
                .ensure_native_backing_for_page(0x8000 + i, &[], true, &|dst| {
                    dst.fill(pat);
                    true
                })
                .expect("native ReBAR backing");
            bindings.push(b);
        }
        let _ = mirror.take_pending_sparse_binds();

        // Verify the first 16 bindings share one ReBAR slab with contiguous 64 KiB offsets.
        for i in 1..16 {
            assert_eq!(bindings[i].memory, bindings[0].memory);
            assert_eq!(
                bindings[i].memory_offset,
                bindings[0].memory_offset + i as u64 * GUEST_PAGE_SIZE
            );
        }

        // Pre-bind 4 contiguous pages [HIGH_FIRST + 500 .. +504) so we can unbind them in the
        // coalescing batch below.
        let unbind_base: u32 = HIGH_FIRST + 500;
        for i in 0u32..4 {
            assert!(pt.queue_sparse_bind(unbind_base + i, Some(SparsePageTarget::from(bindings[20 + i as usize]))));
        }
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 4);

        // (a) Contiguous coalescing:
        //     - 16 contiguous same-slab bindings [HIGH_FIRST + 100 .. +116) -> 1 entry (1 MiB)
        //     - 2 discontiguous bindings (HIGH_FIRST + 200, HIGH_FIRST + 300) -> 2 entries
        //     - 4 contiguous unbinds [HIGH_FIRST + 500 .. +504) -> 1 entry (256 KiB VK_NULL_HANDLE)
        //     - Plus a duplicate earlier write on HIGH_FIRST + 200 (last-write-wins!) and a no-op!
        //     Total: 22 raw effective pages -> EXACTLY 4 VkSparseMemoryBind entries in ONE call!
        let mut updates = Vec::new();
        let run16_base: u32 = HIGH_FIRST + 100;
        for i in 0u32..16 {
            updates.push((run16_base + i, Some(SparsePageTarget::from(bindings[i as usize]))));
        }
        // Last-write-wins test on discontiguous page 1: first write bindings[0], then overwrite with bindings[16].
        updates.push((HIGH_FIRST + 200, Some(SparsePageTarget::from(bindings[0]))));
        updates.push((HIGH_FIRST + 200, Some(SparsePageTarget::from(bindings[16]))));
        updates.push((HIGH_FIRST + 300, Some(SparsePageTarget::from(bindings[17]))));
        for i in 0u32..4 {
            updates.push((unbind_base + i, None));
        }
        // Unbound -> None is a no-op and must be deduplicated out.
        updates.push((HIGH_FIRST + 999, None));

        let batch = coalesce_sparse_binds(&updates, &pt.sparse_bound);
        assert_eq!(batch.effective_updates.len(), 22, "22 effective page updates");
        assert_eq!(
            batch.bind_entries, 4,
            "16 contiguous + 2 discontiguous + 4 contiguous unbinds MUST coalesce into 4 VkSparseMemoryBind entries"
        );
        assert!(batch.has_overwrite_or_unbind, "4 unbinds must mark has_overwrite_or_unbind=true");
        assert_eq!(batch.per_chunk.len(), 1);
        assert_eq!(batch.per_chunk[0].0, 2); // chunk 2
        let c2_binds = &batch.per_chunk[0].1;
        assert_eq!(c2_binds[0].size, 16 * GUEST_PAGE_SIZE);
        assert_eq!(c2_binds[1].size, GUEST_PAGE_SIZE);
        assert_eq!(c2_binds[1].memory_offset, bindings[16].memory_offset, "last-write-wins");
        assert_eq!(c2_binds[2].size, GUEST_PAGE_SIZE);
        assert_eq!(c2_binds[3].size, 4 * GUEST_PAGE_SIZE);
        assert_eq!(c2_binds[3].memory, vk::DeviceMemory::null());

        // Submit the coalesced batch in ONE vkQueueBindSparse call and verify GPU observes all 22 pages!
        let fence = unsafe { vk.device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let submitted = pt
            .submit_coalesced_sparse_batch(&vk, &batch, None, None, fence, false)
            .unwrap();
        assert_eq!(submitted, 22);
        unsafe {
            vk.device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            vk.device.destroy_fence(fence, None);
        }
        // Verify first & last pages of the 16-page coalesced run, last-write-wins page, and unbound page.
        let p0_word = u32::from_le_bytes([(0x30u8).wrapping_mul(3); 4]);
        let p15_word = u32::from_le_bytes([(0x30u8 + 15).wrapping_mul(3); 4]);
        let p16_word = u32::from_le_bytes([(0x30u8 + 16).wrapping_mul(3); 4]);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, (run16_base as u64) << GUEST_PAGE_SHIFT), [p0_word; 4]);
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, ((run16_base + 15) as u64) << GUEST_PAGE_SHIFT),
            [p15_word; 4]
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, ((HIGH_FIRST + 200) as u64) << GUEST_PAGE_SHIFT),
            [p16_word; 4]
        );
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, (unbind_base as u64) << GUEST_PAGE_SHIFT),
            [0, 0, 0, 0],
            "coalesced unbind must read zero"
        );

        // (b) Non-conflicting pre-frame hoist with 0 splits:
        //     - Pre-consumer overwrite remap (before any Dispatch) -> hoists cleanly!
        //     - Post-consumer pure fresh `None -> Some` remap -> hoists cleanly!
        //     - Post-consumer no-op remap (`Some(A) -> Some(A)`) -> hoists cleanly!
        let fresh_gp: u32 = HIGH_FIRST + 600;
        let cmds_no_conflict = vec![
            // Pre-consumer overwrite of already-bound HIGH_FIRST + 300 -> bindings[18]
            RecordedCmd::UpdatePageTableEntries(vec![(HIGH_FIRST + 300, bindings[18].bda)]),
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
            // Post-consumer fresh bind into unbound `fresh_gp`
            RecordedCmd::UpdatePageTableEntries(vec![(fresh_gp, bindings[19].bda)]),
            // Post-consumer no-op remap (same target bindings[18])
            RecordedCmd::UpdatePageTableEntries(vec![(HIGH_FIRST + 300, bindings[18].bda)]),
        ];
        let plan_clean = pt.plan_frame_sparse_batches(&cmds_no_conflict, &mirror);
        assert!(
            plan_clean.mid_frame_splits.is_empty(),
            "pre-consumer remap, post-consumer fresh None->Some, and no-op must produce 0 splits"
        );
        assert_eq!(plan_clean.pre_frame.effective_updates.len(), 2);
        assert!(plan_clean.pre_frame.has_overwrite_or_unbind);
        // Apply plan_clean so `fresh_gp` and `HIGH_FIRST + 300` become committed.
        let fence2 = unsafe { vk.device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        pt.submit_coalesced_sparse_batch(&vk, &plan_clean.pre_frame, None, None, fence2, false)
            .unwrap();
        unsafe {
            vk.device.wait_for_fences(&[fence2], true, u64::MAX).unwrap();
            vk.device.destroy_fence(fence2, None);
        }

        // (c) True mid-frame overwrite conflict inserts EXACTLY 1 split at ci == 1!
        let cmds_conflict = vec![
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
            RecordedCmd::UpdatePageTableEntries(vec![(fresh_gp, bindings[0].bda)]),
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
        ];
        let plan_conflict = pt.plan_frame_sparse_batches(&cmds_conflict, &mirror);
        assert!(plan_conflict.pre_frame.is_empty());
        assert_eq!(plan_conflict.mid_frame_splits.len(), 1, "mid-frame overwrite must emit exactly 1 split");
        assert_eq!(plan_conflict.mid_frame_splits[0].split_before_ci, 1);
        assert_eq!(plan_conflict.mid_frame_splits[0].batch.effective_updates, vec![(fresh_gp, Some(SparsePageTarget::from(bindings[0])))]);

        // (d) Burst pacing:
        //     - Pre-3D (`in_3d == false`), budget = 3: 8 discontiguous cold binds execute ALL 8 immediately!
        pt.set_sparse_bind_budget(Some(3));
        pt.set_3d_active(false);
        for i in 0u32..8 {
            let gp = HIGH_FIRST + 700 + i * 2; // discontiguous
            assert!(pt.queue_cold_sparse_bind(gp, Some(SparsePageTarget::from(bindings[i as usize]))));
        }
        let plan_pre3d = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(plan_pre3d.pre_frame.bind_entries, 8, "pre-3D mode must not throttle cold binds");
        assert_eq!(plan_pre3d.deferred_cold_entries, 0);
        assert_eq!(pt.pending_cold_sparse_bind_count(), 0);

        //     - 3D active (`in_3d == true`), budget = 3:
        //       Queue 8 discontiguous cold binds + 1 referenced cold bind + 1 required bind!
        //       Referenced cold bind + required bind MUST execute immediately (2 entries),
        //       plus 1 remaining budget slot of unreferenced cold binds = 3 entries total,
        //       and 7 unreferenced cold binds MUST defer to the next frame!
        pt.set_3d_active(true);
        let ref_cold_gp: u32 = HIGH_FIRST + 800;
        let req_gp: u32 = HIGH_FIRST + 802;
        assert!(pt.queue_sparse_bind(req_gp, Some(SparsePageTarget::from(bindings[0]))));
        assert!(pt.queue_cold_sparse_bind(ref_cold_gp, Some(SparsePageTarget::from(bindings[1]))));
        for i in 0u32..8 {
            let gp = HIGH_FIRST + 900 + i * 2;
            assert!(pt.queue_cold_sparse_bind(gp, Some(SparsePageTarget::from(bindings[2 + i as usize]))));
        }
        // Frame command references `ref_cold_gp` via CopyBuffer!
        let cmds_paced = vec![RecordedCmd::CopyBuffer {
            src_host: (ref_cold_gp as u64) << GUEST_PAGE_SHIFT,
            dst_host: (req_gp as u64) << GUEST_PAGE_SHIFT,
            bytes: 64,
        }];
        let plan_3d_f1 = pt.plan_frame_sparse_batches(&cmds_paced, &mirror);
        assert_eq!(plan_3d_f1.pre_frame.bind_entries, 3, "budget=3: 2 required/referenced + 1 cold");
        assert!(
            plan_3d_f1.pre_frame.effective_updates.iter().any(|&(gp, _)| gp == req_gp)
                && plan_3d_f1.pre_frame.effective_updates.iter().any(|&(gp, _)| gp == ref_cold_gp),
            "required and current-frame referenced binds MUST always execute immediately"
        );
        assert_eq!(plan_3d_f1.deferred_cold_entries, 7, "7 excess unreferenced cold binds deferred");
        assert_eq!(pt.pending_cold_sparse_bind_count(), 7);

        // Next frame drains 3 more cold binds (4 left), then 3 more (1 left), then 1 (0 left).
        let plan_3d_f2 = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(plan_3d_f2.pre_frame.bind_entries, 3);
        assert_eq!(plan_3d_f2.deferred_cold_entries, 4);
        let plan_3d_f3 = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(plan_3d_f3.pre_frame.bind_entries, 3);
        assert_eq!(plan_3d_f3.deferred_cold_entries, 1);
        let plan_3d_f4 = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(plan_3d_f4.pre_frame.bind_entries, 1);
        assert_eq!(plan_3d_f4.deferred_cold_entries, 0);
        assert_eq!(pt.pending_cold_sparse_bind_count(), 0);

        // (e) Review regressions:
        //   1. Chronological retire-then-rebind cold order: retiring a bound `gp -> None` followed
        //      by a newer cold bind `gp -> Some(B)` keeps `Some(B)` (never dropped by the earlier unbind).
        let reuse_gp: u32 = HIGH_FIRST + 1100;
        assert!(pt.queue_sparse_bind(reuse_gp, Some(SparsePageTarget::from(bindings[1]))));
        pt.flush_sparse_binds_sync(&vk).unwrap();
        pt.set_sparse_bind_budget(Some(0)); // unlimited
        assert!(pt.queue_sparse_bind(reuse_gp, None));
        assert!(pt.queue_cold_sparse_bind(reuse_gp, Some(SparsePageTarget::from(bindings[0]))));
        let plan_reuse = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(
            plan_reuse.pre_frame.effective_updates,
            vec![(reuse_gp, Some(SparsePageTarget::from(bindings[0])))]
        );

        //   2. FIFO cold burst pacing: older high-address cold page admits BEFORE newer
        //      low-address cold page (no high-address starvation).
        pt.set_sparse_bind_budget(Some(1));
        let hi_cold_gp: u32 = HIGH_FIRST + 1250;
        let lo_cold_gp: u32 = HIGH_FIRST + 1210;
        assert!(pt.queue_cold_sparse_bind(hi_cold_gp, Some(SparsePageTarget::from(bindings[0]))));
        assert!(pt.queue_cold_sparse_bind(lo_cold_gp, Some(SparsePageTarget::from(bindings[1]))));
        let plan_fifo1 = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(
            plan_fifo1.pre_frame.effective_updates,
            vec![(hi_cold_gp, Some(SparsePageTarget::from(bindings[0])))]
        );
        let plan_fifo2 = pt.plan_frame_sparse_batches(&[], &mirror);
        assert_eq!(
            plan_fifo2.pre_frame.effective_updates,
            vec![(lo_cold_gp, Some(SparsePageTarget::from(bindings[1])))]
        );

        //   3. Mid-frame `RemapGuestPages` conflict split defers `VramMirrorPool` alias mutation
        //      so segment 0 keeps observing pre-split `mirror.lookup_native_binding_by_guest_page`.
        let split_src_gp: u32 = HIGH_FIRST + 1300;
        let split_dst_gp: u32 = HIGH_FIRST + 1301;
        let _ = mirror.ensure_native_backing_for_page(0x6100, &[split_dst_gp], true, &|d| { d.fill(0x11); true }).unwrap();
        let _ = mirror.ensure_native_backing_for_page(0x6101, &[split_src_gp], true, &|d| { d.fill(0x22); true }).unwrap();
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        pt.flush_sparse_binds_sync(&vk).unwrap();
        let pre_mirror_dst = mirror.lookup_native_binding_by_guest_page(split_dst_gp).unwrap();
        let expected_post_dst = mirror.lookup_native_binding_by_guest_page(split_src_gp).unwrap();
        assert_ne!(pre_mirror_dst.memory_offset, expected_post_dst.memory_offset);
        let cmds_remap_split = vec![
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
            RecordedCmd::RemapGuestPages {
                remaps: vec![crate::frame::GuestPageRemap {
                    dst_page: split_dst_gp,
                    src_page: split_src_gp,
                    src_host: 0,
                    count: 1,
                    constant: false,
                }],
                no_hazard: false,
            },
        ];
        let plan_remap_split = pt.plan_frame_sparse_batches(&cmds_remap_split, &mirror);
        assert_eq!(plan_remap_split.mid_frame_splits.len(), 1);
        assert_eq!(
            mirror.lookup_native_binding_by_guest_page(split_dst_gp).unwrap().memory_offset,
            pre_mirror_dst.memory_offset,
            "mirror alias MUST remain on pre-split physical page during segment 0"
        );
        pt.apply_remap_mirror_aliases(&plan_remap_split.mid_frame_splits[0].deferred_remaps, &mirror);
        let _ = mirror.take_pending_sparse_binds();
        assert_eq!(
            mirror.lookup_native_binding_by_guest_page(split_dst_gp).unwrap().memory_offset,
            expected_post_dst.memory_offset,
            "mirror alias MUST update to post-split physical page when split executes"
        );

        //   4. `sparse_chunk_ranges_physically_overlap` bounds & overflow safety (never panics).
        let c0 = pt.sparse_chunk_buffer(0).unwrap();
        assert!(pt.sparse_chunk_ranges_physically_overlap(c0, SPARSE_CHUNK_BYTES - 16, 64, c0, 0, 64));
        assert!(pt.sparse_chunk_ranges_physically_overlap(c0, u64::MAX - 8, 64, c0, 0, 64));

        // Verify SparseVaStats formatting and counters.
        let stats = pt.sparse_va_stats(Some(&mirror));
        assert!(stats.sparse_active);
        assert_eq!(stats.bound_pages + stats.unbound_pages, TABLE_PAGES as u64);
        assert!(stats.bind_batches_pre_frame >= 4);
        assert_eq!(stats.bind_batches_mid_frame_split, 0);
        assert_eq!(stats.paced_deferred_binds, 7 + 4 + 1 + 1);
        let line = stats.format_totals();
        assert!(line.starts_with("[hamlet-vk] SparseVaTotals: mode=sparse "));

        drop(probe);
        drop(pt);
        mirror.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn zero_copy_rebar_slab_sparse_binding_detaches_stale_mirror_reverse_mapping() {
        let vk = std::sync::Arc::new(
            VkContext::new(&crate::VkConfig {
                enable_validation: true,
                enable_sync_validation: true,
                ..Default::default()
            })
            .unwrap(),
        );
        if !vk.caps.has_sparse_va {
            return;
        }
        let rebar_pool = crate::host_mem::RebarSlabPool::new(&vk);
        if !rebar_pool.is_enabled() {
            return;
        }
        let mirror = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(mirror.is_enabled());
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).unwrap();
        assert!(pt.is_sparse());

        let alloc = rebar_pool
            .alloc(GUEST_PAGE_SIZE as usize, GUEST_PAGE_SIZE as usize)
            .expect("64 KiB aligned RebarSlabPool alloc");
        let rebar_va = alloc.ptr() as u64;
        let rebar_bda = alloc.bda();
        assert_eq!(rebar_va & (GUEST_PAGE_SIZE - 1), 0);

        let mut importer = HostMemoryImporter::new(&vk);
        for slab in rebar_pool.slabs_snapshot() {
            importer.register_rebar_slab(&slab);
        }
        let (rebar_mem, rebar_off) = importer
            .lookup_native_rebar_page(rebar_va)
            .expect("registered RebarSlabPool page must resolve by host VA");
        assert_eq!(
            importer.lookup_native_rebar_by_bda(rebar_bda),
            Some((rebar_mem, rebar_off)),
            "lookup_native_rebar_by_bda must match lookup_native_rebar_page"
        );
        let rebar_target = Some(SparsePageTarget::new(rebar_mem, rebar_off));

        // 1. `sync_with_mirror` path: seed a stale `VramMirrorPool` reverse mapping on the exact
        //    guest page that `GuestAliasSpace::alias` will assign to `rebar_va` (plus a sibling
        //    guest page `gp_keep1` so `stale_hp1` stays resident in ReBAR after `gp_sync` detaches
        //    and can be actively evicted below), then sync.
        let mut space = GuestAliasSpace::new();
        let guest_base_sync = space.alias(rebar_va, GUEST_PAGE_SIZE).expect("low alias");
        let gp_sync = (guest_base_sync >> GUEST_PAGE_SHIFT) as u32;
        let gp_keep1: u32 = HIGH_FIRST + 1400;
        let gp_keep2: u32 = HIGH_FIRST + 1401;
        let stale_hp1 = 0x5500u64;
        let _ = mirror
            .ensure_native_backing_for_page(stale_hp1, &[gp_sync, gp_keep1], true, &|d| {
                d.fill(0x11);
                true
            })
            .unwrap();
        pt.queue_sparse_updates(&mirror.take_pending_sparse_binds());
        pt.flush_sparse_binds_sync(&vk).unwrap();
        assert!(
            mirror.lookup_native_binding_by_guest_page(gp_sync).is_some(),
            "precondition: stale mirror reverse mapping exists on gp_sync"
        );

        let regions = space.regions();
        pt.sync_with_mirror(&vk, &mut importer, &regions, Some(&mirror));
        pt.flush_sparse_binds_sync(&vk).unwrap();
        assert!(
            mirror.lookup_native_binding_by_guest_page(gp_sync).is_none(),
            "sync_with_mirror zero-copy RebarSlabPool binding must detach stale mirror reverse mapping"
        );
        assert_eq!(pt.sparse_bound[gp_sync as usize], rebar_target);

        // 2. `promote_mirror_pages_sparse_with_importer` path: re-inject a stale reverse mapping
        //    on `gp_sync` (with sibling `gp_keep2` keeping `stale_hp2` alive in ReBAR) and verify
        //    `promote_mirror_pages_sparse_with_importer` detaches `gp_sync` cleanly too.
        let stale_hp2 = 0x5501u64;
        let _ = mirror
            .ensure_native_backing_for_page(stale_hp2, &[gp_sync, gp_keep2], true, &|d| {
                d.fill(0x22);
                true
            })
            .unwrap();
        let _ = mirror.take_pending_sparse_binds();
        assert!(mirror.lookup_native_binding_by_guest_page(gp_sync).is_some());

        pt.promote_mirror_pages_sparse_with_importer(&[(rebar_va >> GUEST_PAGE_SHIFT, true)], &mirror, Some(&importer));
        pt.flush_sparse_binds_sync(&vk).unwrap();
        assert!(
            mirror.lookup_native_binding_by_guest_page(gp_sync).is_none(),
            "promote_mirror_pages_sparse_with_importer zero-copy binding must detach stale mirror reverse mapping"
        );
        assert_eq!(pt.sparse_bound[gp_sync as usize], rebar_target);

        // 3. Evict ALL ReBAR mirror pages (`stale_hp1`, `stale_hp2`) to Spill Slabs and flush any
        //    resulting mirror sparse updates: `gp_keep1` and `gp_keep2` rebind to Spill Slabs,
        //    while zero updates touch `gp_sync`, leaving its zero-copy `RebarSlabPool` binding intact!
        let (evicted, _) = mirror.evict_rebar_pages_to_spill(8, &|_, _| false, &|_, _, _, _| {});
        assert_eq!(evicted.len(), 2);
        let post_evict_binds = mirror.take_pending_sparse_binds();
        assert!(post_evict_binds.iter().any(|u| u.guest_page == gp_keep1));
        assert!(post_evict_binds.iter().any(|u| u.guest_page == gp_keep2));
        assert!(
            post_evict_binds.iter().all(|u| u.guest_page != gp_sync),
            "mirror eviction must never emit a sparse bind overwriting zero-copy RebarSlabPool gp_sync"
        );
        pt.queue_sparse_updates(&post_evict_binds);
        pt.flush_sparse_binds_sync(&vk).unwrap();
        assert_eq!(
            pt.sparse_bound[gp_sync as usize], rebar_target,
            "zero-copy RebarSlabPool sparse binding must remain untouched after mirror eviction"
        );

        drop(pt);
        drop(importer);
        drop(alloc);
        drop(rebar_pool);
        mirror.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn plan_frame_sparse_batches_12k_draws_float_sgprs_fast_and_no_false_low_matches() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        assert!(vk.caps.has_sparse_va);
        let mirror = enabled_mirror(&vk);
        assert!(mirror.is_enabled());
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).unwrap();
        assert!(pt.is_sparse());
        pt.set_3d_active(true);
        pt.set_sparse_bind_budget(Some(4));

        // Seed a synthetic 256 MiB low-space adopted region covering float `1.0f = 0x3F80_0000`
        // (guest page `0x3F80`), and queue cold binds on `0x3F80..0x3F80 + 16` plus 16 discontiguous
        // cold binds so `has_any_cold == true`.
        let float_one_gp: u32 = 0x3F80_0000u32 >> GUEST_PAGE_SHIFT;
        pt.regions.push(AliasRegion {
            guest_base: 0x3000_0000,
            host_base: 0x1000_0000_0000,
            len: 256 << 20,
            adopted: true,
            watched: false,
            virtual_only: false,
        });
        let b0 = mirror
            .ensure_native_backing_for_page(0x9000, &[HIGH_FIRST + 2000], true, &|d| {
                d.fill(0x11);
                true
            })
            .unwrap();
        let _ = mirror.take_pending_sparse_binds();
        let target = Some(SparsePageTarget::from(b0));
        for k in 0..16u32 {
            assert!(pt.queue_cold_sparse_bind(float_one_gp + k * 2, target));
        }

        // Build 12,000 draws each carrying float `1.0f = 0x3F80_0000`, `0.5f = 0x3F00_0000`,
        // `-1.0f = 0xBF80_0000` user SGPRs (which previously triggered 12,000 × 4,096 HashSet
        // inserts = 540 ms/frame!).
        let mut cmds: Vec<RecordedCmd> = Vec::with_capacity(24_000);
        for i in 0..12_000u32 {
            cmds.push(RecordedCmd::SetGraphicsUserSgprs {
                shader_id: i & 0xFF,
                page_table_bda: 0,
                sgprs: [
                    0x3F80_0000, 0x3F00_0000, 0xBF80_0000, 0x4000_0000,
                    0x3F80_0000, 0x3F80_0000, 0x0000_0000, 0x0000_0001,
                    0x3F80_0000, 0x3E80_0000, 0x3F40_0000, 0x3F80_0000,
                    0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
                ],
            });
            cmds.push(RecordedCmd::DrawInstanced {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            });
        }

        let t0 = Instant::now();
        let plan = pt.plan_frame_sparse_batches(&cmds, &mirror);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let limit_ms = if cfg!(debug_assertions) { 50.0 } else { 5.0 };
        assert!(
            elapsed_ms < limit_ms,
            "plan_frame_sparse_batches with 12k float-SGPR draws took {elapsed_ms:.2}ms (limit {limit_ms:.1}ms)"
        );
        // Budget = 4: float `0x3F80_0000` must NOT falsely match low-space cold pages, so only 4
        // cold entries are admitted and 12 remain deferred!
        assert_eq!(plan.pre_frame.bind_entries, 4, "float 0x3F80_0000 must not falsely promote low-space cold pages");
        assert_eq!(plan.deferred_cold_entries, 12);

        drop(pt);
        mirror.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn padded_host_view_refresh_updates_gpu_visible_slot_and_skips_unchanged() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        assert!(vk.caps.has_sparse_va);
        let mirror = enabled_mirror(&vk);
        assert!(mirror.is_enabled());
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).unwrap();
        assert!(pt.is_sparse());
        let probe = SparseVaProbeHarness::new(&vk);
        let ct_bda = pt.table_bda();

        // Allocate an unaligned 4 KiB view inside a backing buffer so `sync_with_mirror` backs it
        // with a dedicated 64 KiB padded host view slot.
        let mut backing = vec![0xAAu8; (2 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let aligned = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let view_off = (aligned - raw_base) as usize + 0x1200; // unaligned 64 KiB offset
        let view_addr = aligned + 0x1200;
        let view_len = 4096usize;
        let init_pat = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        for (i, &w) in init_pat.iter().enumerate() {
            backing[view_off + i * 4..view_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut space = GuestAliasSpace::new();
        let gva = space.alias(view_addr, view_len as u64).unwrap();
        let mut importer = HostMemoryImporter::new(&vk);
        pt.sync_with_mirror(&vk, &mut importer, space.regions(), Some(&mirror));
        assert_eq!(mirror.padded_host_view_count(), 1);
        assert_eq!(pt.flush_sparse_binds_sync(&vk).unwrap(), 1);
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva), init_pat);

        // No mutation yet -> fast comparison skips write and returns 0.
        assert_eq!(
            mirror.sync_all_padded_host_views(&|addr, dst| try_read_host_bytes(addr, dst)),
            0
        );

        // Mutate host bytes behind the sub-64-KiB padded view -> refresh updates GPU-visible slot!
        let next_pat = [0xCAFE_0001u32, 0xCAFE_0002, 0xCAFE_0003, 0xCAFE_0004];
        for (i, &w) in next_pat.iter().enumerate() {
            backing[view_off + i * 4..view_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        assert_eq!(
            mirror.sync_all_padded_host_views(&|addr, dst| try_read_host_bytes(addr, dst)),
            1
        );
        assert_eq!(probe.read_uvec4(&vk, ct_bda, gva), next_pat);
        assert_eq!(
            probe.read_uvec4(&vk, ct_bda, gva + view_len as u64),
            [0, 0, 0, 0],
            "zero-padded tail must remain zero after refresh"
        );
        // Second sync without mutation skips write again.
        assert_eq!(
            mirror.sync_all_padded_host_views(&|addr, dst| try_read_host_bytes(addr, dst)),
            0
        );

        drop(probe);
        drop(pt);
        drop(importer);
        mirror.destroy();
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn host_range_to_guest_matches_alias_space_translate_on_overlapping_regions() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut space = GuestAliasSpace::new();

        // 1. Enclosing heap region (base 0x1_0000_0000, len 1 MiB).
        let g_heap = space.alias(0x1_0000_0000, 0x10_0000).unwrap();
        // 2. Placed indirect-argument buffer inside heap (nearer base 0x1_0004_0000, len 64 KiB).
        let g_placed = space.alias(0x1_0004_0000, 0x1_0000).unwrap();
        // 3. Later larger region starting at the SAME earlier base 0x1_0000_0000 (len 2 MiB):
        //    previously `host_range_to_guest` picked this "most recent" region even for addresses
        //    inside `g_placed`, diverging from `GuestAliasSpace::translate`!
        let g_later_wider = space.alias(0x1_0000_0000, 0x20_0000).unwrap();
        // 4. Tie on `host_base = 0x1_0004_0000` with larger len (128 KiB): largest len must win.
        let g_placed_wider = space.alias(0x1_0004_0000, 0x2_0000).unwrap();

        assert_ne!(g_heap, g_later_wider);
        assert_ne!(g_placed, g_placed_wider);

        let mut pt = VkPageTable::new_with_sparse_mode(&vk, None, false).expect("legacy PT");
        let mut importer = HostMemoryImporter::new(&vk);
        pt.sync(&vk, &mut importer, space.regions());

        // Inside placed region (0x1_0004_0200, len 64): nearest base 0x1_0004_0000 + largest len wins!
        let addr_placed = 0x1_0004_0200u64;
        assert_eq!(space.translate_range(addr_placed, 64), Some(g_placed_wider + 0x200));
        assert_eq!(pt.host_range_to_guest(addr_placed, 64), space.translate_range(addr_placed, 64));
        assert_eq!(pt.host_to_guest(addr_placed), space.translate(addr_placed));
        assert_eq!(
            pt.host_to_guest_with_remaining(addr_placed),
            space.translate_range_with_remaining(addr_placed, 1)
        );

        // Span extending past `g_placed_wider` (len 256 KiB): falls back to `g_later_wider` (largest len at 0x1_0000_0000).
        assert_eq!(space.translate_range(addr_placed, 0x4_0000), Some(g_later_wider + 0x4_0200));
        assert_eq!(
            pt.host_range_to_guest(addr_placed, 0x4_0000),
            space.translate_range(addr_placed, 0x4_0000)
        );

        // Address before placed region (0x1_0001_0000): tie at base 0x1_0000_0000 -> larger `g_later_wider` wins.
        let addr_early = 0x1_0001_0000u64;
        assert_eq!(space.translate_range(addr_early, 4096), Some(g_later_wider + 0x1_0000));
        assert_eq!(pt.host_range_to_guest(addr_early, 4096), space.translate_range(addr_early, 4096));
        assert_eq!(pt.host_to_guest(addr_early), space.translate(addr_early));

        drop(pt);
        drop(importer);
        vk.validation.assert_clean().unwrap();
    }
}
