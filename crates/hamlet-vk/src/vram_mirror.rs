//! Coherent GDDR6 VRAM Mirror (`HAMLET_VRAM_MIRROR`) — unified **Physical Mirror Page** and
//! native Vulkan **Spill Slab** residency core (Phase M7-V1, ADR 0001).
//!
//! Every promoted 64 KiB GPU buffer page is keyed strictly by its canonical 64 KiB physical/host
//! page ID ([`PhysicalPageKey`]), never by destination guest virtual page, so aliased guest
//! virtual mappings always share a single ReBAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`,
//! `64 MiB` slab) **Physical Mirror Page** or native Vulkan
//! `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (`64 MiB` slab) **Spill Slab**.
//!
//! CPU code never reads directly from a mapped ReBAR (`mem_type=2`) pointer: ReBAR pointers are
//! wrapped in [`RebarWritePtr`] (write-only streaming uploads), and all GPU→CPU readbacks route
//! through a dedicated `HOST_CACHED` (`mem_type=3`) readback staging ring via `vkCmdCopyBuffer`
//! with explicit Sync2 `TRANSFER_WRITE -> HOST_READ` barriers.

use crate::VkContext;
use crate::page_table::{
    ENTRY_ADDR_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, TABLE_PAGES, is_sparse_unmappable_guard,
};
use ash::vk;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

/// Size of each ReBAR **Physical Mirror Page** slab and native **Spill Slab** (`64 MiB`).
pub const MIRROR_SLAB_BYTES: u64 = 64 << 20;
/// Number of 64 KiB pages per `64 MiB` slab (`1024`).
pub const MIRROR_PAGES_PER_SLAB: u16 = (MIRROR_SLAB_BYTES / GUEST_PAGE_SIZE) as u16;
/// Default ReBAR slab pool ceiling when only Phase 4D-4C BVH mirroring is active (`1 GiB`).
pub const DEFAULT_BVH_ONLY_MAX_REBAR_BYTES: u64 = 1024 << 20;
/// Default ReBAR slab pool ceiling when `HAMLET_VRAM_MIRROR=1` is active (`8 GiB`, bounded
/// dynamically by the `13.5 GiB` / `88% WDDM` **VRAM Watermark** + O(1) clock/LRU eviction).
pub const DEFAULT_MAX_REBAR_BYTES: u64 = 8192 << 20;
/// Default ceiling on total native `HOST_CACHED` **Spill Slab**s (`4 GiB`).
pub const DEFAULT_MAX_SPILL_BYTES: u64 = 4096 << 20;
/// Default ceiling on total native `HOST_CACHED` **Spill Slab**s when hardware sparse VA
/// (`HAMLET_SPARSE_VA=1`) is active (`6 GiB` — headroom for passive `image_excluded` Spill pages).
pub const DEFAULT_SPARSE_MAX_SPILL_BYTES: u64 = 6144 << 20;
/// Finite timeout (`10 s`) for synchronous readback fence waits so a lost GPU device never hangs.
const SYNC_READBACK_FENCE_TIMEOUT_NS: u64 = 10_000_000_000;
/// Hard default **VRAM Watermark** on 16 GiB GPUs (`13.5 GiB`, ADR 0001).
pub const DEFAULT_VRAM_WATERMARK_BYTES: u64 = (13u64 << 30) + (512u64 << 20);
/// Default WDDM `DEVICE_LOCAL` budget percentage cap (`88%`, ADR 0001).
pub const DEFAULT_VRAM_WATERMARK_WDDM_PCT: u64 = 88;
/// Total size of the dedicated `HOST_CACHED` (`mem_type=3`) readback staging buffer (`16 MiB`).
pub const READBACK_RING_BYTES: u64 = 16 << 20;

const READBACK_SYNC_WINDOW_BYTES: u64 = 2 << 20;
const READBACK_ASYNC_RING_BYTES: u64 = READBACK_RING_BYTES - READBACK_SYNC_WINDOW_BYTES;
const READBACK_ASYNC_SLOTS: u64 = READBACK_ASYNC_RING_BYTES / GUEST_PAGE_SIZE;
const MIN_REBAR_HEAP_BYTES: u64 = 1 << 30;
const CROSS_THREAD_RETIRE_EPOCHS: u64 = crate::swapchain::FRAMES_IN_FLIGHT as u64;
/// 64 KiB pages per queue-ordered baseline capture batch.
const BASELINE_BATCH_PAGES: usize = 64;
/// Baseline capture batches that may be in flight at once (`8 x 64 x 64 KiB = 32 MiB` staging).
const BASELINE_BATCHES: usize = 8;
const BASELINE_STAGING_BYTES: u64 = (BASELINE_BATCHES * BASELINE_BATCH_PAGES) as u64 * GUEST_PAGE_SIZE;
/// Free ReBAR slots kept available by watermark eviction while slab growth is blocked (`32 MiB`).
const REBAR_FREE_RESERVE_PAGES: usize = MIRROR_PAGES_PER_SLAB as usize / 2;
/// Upper bound on watermark evictions per frame (`16 MiB`).
const MAX_WATERMARK_EVICTIONS_PER_FRAME: usize = 256;

/// Source of [`ResidentPage::incarnation`] values (unique per page lifetime, carried across
/// same-key slot migrations so queued baseline batches still land on the replacement page).
static NEXT_PAGE_INCARNATION: AtomicU64 = AtomicU64::new(1);

/// Canonical 64 KiB physical/host page identifier.
///
/// For private allocations, this is `host_va >> 16`. For Win32 section-aliased physical pools,
/// a [`CanonicalPageResolver`] maps every section alias VA to the physical page's canonical
/// whole-pool view page ID so all virtual aliases share one **Physical Mirror Page**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalPageKey(pub u64);

/// Maps a raw 64 KiB host page (`host_va >> 16`) to its canonical [`PhysicalPageKey`].
pub type CanonicalPageResolver = Arc<dyn Fn(u64) -> PhysicalPageKey + Send + Sync>;

/// Maps a canonical 64 KiB [`PhysicalPageKey`] to all raw 64 KiB host pages (e.g. Win32
/// section-view aliases plus the canonical `cpu_view` page) currently aliasing it.
pub type AliasHostPagesResolver = Arc<dyn Fn(PhysicalPageKey) -> Vec<u64> + Send + Sync>;

/// Predicate reporting whether CPU writes to raw 64 KiB host page (`host_va >> 16`) are tracked
/// (`is_pool_host_va` or `is_write_watched`) so untracked pages never promote into ReBAR VRAM.
pub type TrackablePageResolver = Arc<dyn Fn(u64) -> bool + Send + Sync>;

/// Active Vulkan memory backing of a tracked canonical 64 KiB physical page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorBacking {
    /// Active **Physical Mirror Page** in a `64 MiB` ReBAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`) slab.
    Rebar,
    /// Evicted or `PinnedHost` page in a `64 MiB` native Vulkan `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` **Spill Slab**.
    Spill,
}

/// Per-64-KiB coherency state machine (ADR 0001, Phase M7-V1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageOwnerState {
    /// **Host Shadow** is authoritative (unpromoted, or evicted to a **Spill Slab**).
    HostClean,
    /// Identical bytes in **Host Shadow** and ReBAR **Physical Mirror Page**.
    VramClean,
    /// GPU wrote to this **Physical Mirror Page** (or, in hardware sparse VA mode, a native
    /// `HOST_CACHED` **Spill Slab** page, including `gpu_write_excluded` / `PinnedHost` pages):
    /// GPU backing is authoritative, title aliases are protected `PAGE_NOACCESS`, and host syncs
    /// must never clobber GPU-written 4 KiB slices.
    VramGpuDirty,
    /// Auto-demoted (repeated CPU↔GPU ping-pong or same-4-KiB CPU/GPU write collision) or
    /// `gpu_write_excluded` page pinned to a native Vulkan `HOST_CACHED` (`mem_type=3`) **Spill Slab**.
    PinnedHost,
}

/// Consecutive `VramGpuDirty` CPU readback faults (ping-pong) that trigger automatic demotion
/// to [`PageOwnerState::PinnedHost`] in a native `mem_type=3` **Spill Slab**.
pub const PING_PONG_DEMOTE_THRESHOLD: u8 = 3;

/// Runtime rollback flag for Phase M7-V2.5 runtime optimizations (`HAMLET_M7_V25_OPT`, default ON).
///
/// Setting `HAMLET_M7_V25_OPT=0` / `false` / `off` / `no` cleanly reverts Tier 3 overlapped-I/O
/// re-arm, 4-frame ring-buffer streak, cold-rearm & hash-skip, parallel filtered write-watch sync,
/// 4 KiB `PAGE_NOACCESS` false-sharing skip, speculative `adopted` Spill placement, BVH
/// cached-metadata fast paths, and sparse-mode ReBAR UAV/CopyBuffer promotion back to M7-V2
/// runtime behavior. Permanent architectural/correctness changes remain active: the Dual Sparse VA
/// 512B Chunk Table (rolls back via `HAMLET_SPARSE_VA=0`), `capture_gpu_write_baselines` batched
/// GPU DMA, and `BuiltBlasMeta` `BTreeMap` invalidation / 65,536-entry capacity.
#[inline]
pub fn m7_v25_opt_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("HAMLET_M7_V25_OPT") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    })
}

/// Configuration for [`VramMirrorPool`].
#[derive(Clone)]
pub struct VramMirrorConfig {
    /// Enables full unified mirroring (`HAMLET_VRAM_MIRROR != 0`, default ON in
    /// [`VramMirrorPool::new`]): general/remap DMA promotion + BVH mirroring + native
    /// **Spill Slab**s. Set `HAMLET_VRAM_MIRROR=0` (or [`VramMirrorConfig::default`]) for
    /// Phase 4D-4C BVH-only rollback parity.
    pub enabled: bool,
    /// Enables BVH ReBAR mirroring (`HAMLET_BVH_VRAM != 0`, default `true` on ReBAR GPUs) so
    /// `HAMLET_VRAM_MIRROR=0` preserves full Phase 4D-4C rollback parity with zero regression.
    pub bvh_enabled: bool,
    /// Cap on total ReBAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`) slab bytes.
    pub max_rebar_bytes: u64,
    /// Cap on total native Vulkan `HOST_CACHED` **Spill Slab** bytes.
    pub max_spill_bytes: u64,
    /// Optional canonicalizer mapping raw `host_va >> 16` (e.g. Win32 section aliases) to the
    /// canonical 64 KiB [`PhysicalPageKey`]. Defaults to identity (`PhysicalPageKey(raw)`).
    pub canonical_page_resolver: Option<CanonicalPageResolver>,
    /// Optional explicit **VRAM Watermark** byte cap override (for deterministic LRU eviction tests
    /// or `HAMLET_VRAM_WATERMARK_MIB`). When `None`, enforces `min(13.5 GiB, 88% WDDM DEVICE_LOCAL budget)`.
    pub vram_watermark_bytes: Option<u64>,
}

impl VramMirrorConfig {
    /// Completely disabled configuration (allocates zero Vulkan buffers/slabs).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            bvh_enabled: false,
            max_rebar_bytes: 0,
            max_spill_bytes: 0,
            canonical_page_resolver: None,
            vram_watermark_bytes: None,
        }
    }

    /// Full unified mirror enabled configuration with explicit ReBAR/Spill caps.
    pub fn enabled_with_caps(max_rebar_bytes: u64, max_spill_bytes: u64) -> Self {
        Self {
            enabled: true,
            bvh_enabled: true,
            max_rebar_bytes,
            max_spill_bytes,
            canonical_page_resolver: None,
            vram_watermark_bytes: None,
        }
    }
}

impl Default for VramMirrorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bvh_enabled: true,
            max_rebar_bytes: DEFAULT_BVH_ONLY_MAX_REBAR_BYTES,
            max_spill_bytes: DEFAULT_MAX_SPILL_BYTES,
            canonical_page_resolver: None,
            vram_watermark_bytes: None,
        }
    }
}

/// Size of one 4 KiB sub-page slice inside a 64 KiB **Physical Mirror Page** (`4096` bytes).
pub const MIRROR_SLICE_4K_BYTES: usize = 4096;
/// Number of 4 KiB slices in a 64 KiB page (`16`).
pub const MIRROR_SLICES_PER_PAGE: usize = (GUEST_PAGE_SIZE as usize) / MIRROR_SLICE_4K_BYTES;

/// Diagnostic and residency counters for [`VramMirrorPool`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VramMirrorStats {
    pub enabled: bool,
    pub bvh_enabled: bool,
    pub rebar_slabs: usize,
    pub rebar_committed_bytes: u64,
    pub rebar_live_pages: u64,
    pub rebar_retired_pages: u64,
    pub rebar_free_pages: u64,
    pub spill_slabs: usize,
    pub spill_committed_bytes: u64,
    pub spill_live_pages: u64,
    pub spill_retired_pages: u64,
    pub spill_free_pages: u64,
    pub direct_writes: u64,
    pub direct_bytes_written: u64,
    pub tier1_upload_ops: u64,
    pub tier1_upload_slices: u64,
    pub tier1_upload_rebar_slices: u64,
    pub tier1_upload_spill_slices: u64,
    pub tier1_upload_bytes: u64,
    pub tier2_upload_ops: u64,
    pub tier2_upload_pages: u64,
    pub tier2_upload_bytes: u64,
    pub tier3_upload_ops: u64,
    pub tier3_upload_pages: u64,
    pub tier3_upload_bytes: u64,
    pub owner_host_clean: u64,
    pub owner_vram_clean: u64,
    pub owner_vram_gpu_dirty: u64,
    pub owner_pinned_host: u64,
    pub ping_pong_demotions: u64,
    pub collision_4k_demotions: u64,
    pub gpu_dirty_host_sync_skips: u64,
    pub image_excluded_pages: u64,
    pub image_dedup_skips: u64,
    pub gpu_write_excluded_pages: u64,
    pub lru_evictions: u64,
    pub lru_gpu_dirty_flushes: u64,
    pub watermark_bytes: u64,
    pub last_sync_cpu_us: u64,
    pub dma_promoted_pages: u64,
    pub fallback_pages: u64,
    pub invalidations: u64,
    pub slab_full_skips: u64,
    pub readback_ops: u64,
    pub readback_bytes: u64,
    /// Readbacks that submitted on `graphics_queue` and waited on a fence.
    pub sync_submit_readbacks: u64,
    /// Cumulative wall time blocked in synchronous readback / baseline batch fence waits.
    pub sync_readback_wait_us: u64,
    /// Pages snapshotted by queue-ordered baseline batches.
    pub baseline_captures: u64,
    /// Baseline captures that waited for a busy batch.
    pub baseline_ring_stalls: u64,
}

impl VramMirrorStats {
    /// Formatted one-line summary for presenter totals logging.
    pub fn format_totals(&self) -> String {
        format!(
            "[hamlet-vk] VramMirrorTotals: mode={} rebar_slabs={} ({}/{}MiB) spill_slabs={} ({}/{}MiB) state[hc={} vc={} gd={} ph={}] t1={}/{:.1}MiB t2={}/{:.1}MiB t3={}/{:.1}MiB dma={} fallback={} dedup_skip={} evict={}(gd_flush={}) demote[pp={} c4k={}] inv={} skips={} readbacks={} ({:.1}MiB) sync={:.2}ms",
            if self.enabled {
                "unified"
            } else if self.bvh_enabled {
                "bvh-only"
            } else {
                "off"
            },
            self.rebar_slabs,
            (self.rebar_live_pages * GUEST_PAGE_SIZE) >> 20,
            self.rebar_committed_bytes >> 20,
            self.spill_slabs,
            (self.spill_live_pages * GUEST_PAGE_SIZE) >> 20,
            self.spill_committed_bytes >> 20,
            self.owner_host_clean,
            self.owner_vram_clean,
            self.owner_vram_gpu_dirty,
            self.owner_pinned_host,
            self.tier1_upload_slices,
            self.tier1_upload_bytes as f64 / (1024.0 * 1024.0),
            self.tier2_upload_pages,
            self.tier2_upload_bytes as f64 / (1024.0 * 1024.0),
            self.tier3_upload_pages,
            self.tier3_upload_bytes as f64 / (1024.0 * 1024.0),
            self.dma_promoted_pages,
            self.fallback_pages,
            self.image_dedup_skips,
            self.lru_evictions,
            self.lru_gpu_dirty_flushes,
            self.ping_pong_demotions,
            self.collision_4k_demotions,
            self.invalidations,
            self.slab_full_skips,
            self.readback_ops,
            self.readback_bytes as f64 / (1024.0 * 1024.0),
            self.last_sync_cpu_us as f64 / 1000.0,
        )
    }
}

/// Owned ticket returned by [`VramMirrorPool::record_readback_range`] /
/// [`VramMirrorPool::record_readback_page`]. Must be consumed via
/// [`VramMirrorPool::finish_readback_ticket`] (or released via
/// [`VramMirrorPool::release_readback_ticket`]) so in-flight staging slots are never overwritten.
#[must_use = "consume with finish_readback_ticket or release_readback_ticket to return the staging slot"]
#[derive(Debug)]
pub struct ReadbackTicket {
    slot_idx: u64,
    pub ring_offset: u64,
    pub len: usize,
}

/// One coalesced GPU `vkCmdCopyBuffer` region produced by bulk DMA promotion.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MirrorDmaCopy {
    pub src_buf: vk::Buffer,
    pub dst_buf: vk::Buffer,
    pub region: vk::BufferCopy,
}

/// Resolved binding of a guest page produced during physical-page-keyed remap handling.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundMirrorPage {
    pub bda: u64,
    pub slab_id: u32,
}

/// 64 KiB-aligned native Vulkan memory binding for one resident page in [`VramMirrorPool`].
///
/// Backed exclusively by native Vulkan `VkDeviceMemory` (a `mem_type=2` ReBAR
/// **Physical Mirror Page** slab or a `mem_type=3` native `HOST_CACHED` **Spill Slab** — never
/// `VK_EXT_external_memory_host`, preserving `VUID-VkBufferCreateInfo-pNext-00920`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativePageBinding {
    pub memory: vk::DeviceMemory,
    pub memory_offset: u64,
    pub bda: u64,
    pub backing: MirrorBacking,
}

/// One pending 64 KiB hardware sparse virtual-address binding update for a guest page.
///
/// `binding == None` unbinds the guest page (`VK_NULL_HANDLE`), letting hardware
/// `residencyNonResidentStrict` return zero on read and silently drop writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseBindUpdate {
    pub guest_page: u32,
    pub binding: Option<NativePageBinding>,
}

/// Static zeroed 64 KiB page used to zero-pad tails of sub-64-KiB / unaligned host views
/// without stack-allocating multi-KiB buffers.
static ZERO_PAGE_64K: [u8; GUEST_PAGE_SIZE as usize] = [0u8; GUEST_PAGE_SIZE as usize];

/// Write-only pointer wrapper for persistently mapped Write-Combined ReBAR (`mem_type=2`) memory.
///
/// Structurally guarantees no CPU code path can read directly from ReBAR VRAM: only streaming
/// writes (`write_from`) are exposed.
#[derive(Clone, Copy)]
struct RebarWritePtr(*mut u8);

// SAFETY: Points to a persistently mapped Vulkan ReBAR slab pinned for the lifetime of `VramMirrorInner`;
// callers only access disjoint 64 KiB slots concurrently under `VramMirrorInner` read lock.
unsafe impl Send for RebarWritePtr {}
unsafe impl Sync for RebarWritePtr {}

impl RebarWritePtr {
    /// Offset pointer by `byte_offset` within an allocated 64 MiB ReBAR slab.
    ///
    /// # Safety
    /// `byte_offset` must lie strictly within the mapped 64 MiB slab allocation.
    #[inline]
    unsafe fn add(self, byte_offset: usize) -> Self {
        Self(unsafe { self.0.add(byte_offset) })
    }

    /// Stream-write `len` bytes from `src` into Write-Combined ReBAR memory.
    ///
    /// # Safety
    /// `src..src+len` must be valid for reads, and `self + byte_offset .. + len` must lie within
    /// the mapped 64 KiB ReBAR slot without overlapping `src`.
    #[inline]
    unsafe fn write_from(self, byte_offset: usize, src: *const u8, len: usize) {
        unsafe {
            std::ptr::copy_nonoverlapping(src, self.0.add(byte_offset), len);
        }
    }
}

#[derive(Clone, Copy)]
enum SlotPtr {
    Rebar(RebarWritePtr),
    Spill(*mut u8),
}

// SAFETY: Points to a persistently mapped Vulkan slab pinned while `VramMirrorInner` lock is held;
// concurrent workers under `inner.read()` only write to strictly disjoint 64 KiB slots.
unsafe impl Send for SlotPtr {}
unsafe impl Sync for SlotPtr {}

impl SlotPtr {
    /// # Safety
    /// `src..src+len` must be valid for reads, and `byte_offset + len <= GUEST_PAGE_SIZE`.
    #[inline]
    unsafe fn write_from(self, byte_offset: usize, src: *const u8, len: usize) {
        match self {
            Self::Rebar(p) => unsafe { p.write_from(byte_offset, src, len) },
            Self::Spill(p) => unsafe { std::ptr::copy_nonoverlapping(src, p.add(byte_offset), len) },
        }
    }

    /// Readable CPU pointer ONLY for `HOST_CACHED` **Spill Slab** slots (`None` for write-only ReBAR).
    #[inline]
    fn spill_read_ptr(self) -> Option<*const u8> {
        match self {
            Self::Rebar(_) => None,
            Self::Spill(p) => Some(p as *const u8),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SlabSlot {
    slab_idx: u16,
    page_in_slab: u16,
}

#[derive(Clone, Copy)]
struct RetiredSlot {
    retire_after: u64,
    slot: SlabSlot,
}

struct MappedSlab {
    slab_id: u32,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: SlotPtr,
    bda: u64,
    alloc_bytes: u64,
    next_page: u16,
}

#[derive(Clone, Copy)]
struct MirrorSlot {
    backing: MirrorBacking,
    loc: SlabSlot,
    slab_id: u32,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: u64,
    bda: u64,
    ptr: SlotPtr,
}

impl MirrorSlot {
    #[inline]
    fn native_binding(&self) -> NativePageBinding {
        NativePageBinding {
            memory: self.memory,
            memory_offset: self.offset,
            bda: self.bda,
            backing: self.backing,
        }
    }
}

/// Dedicated 64 KiB-aligned native Vulkan slot backing a rare sub-64-KiB or non-64-KiB-aligned
/// host view (payload at byte offset `0`, zero-padded tail `[byte_len..65536)`).
struct PaddedHostView {
    host_addr: u64,
    byte_len: usize,
    /// Pre-resolved canonical 64 KiB host page key(s) overlapped by `[host_addr..+byte_len)`.
    host_keys: (PhysicalPageKey, Option<PhysicalPageKey>),
    slot: MirrorSlot,
    /// Exact copy of the last **Host Shadow** payload uploaded into `slot` (kept for **both**
    /// ReBAR and `HOST_CACHED` Spill Slabs so [`VramMirrorPool::sync_padded_host_view`] compares
    /// fresh host bytes against `last_host_bytes` and NEVER against live GPU writes in a Spill slot).
    last_host_bytes: Vec<u8>,
}

struct ResidentPage {
    slot: MirrorSlot,
    guest_pages: Vec<u32>,
    owner: PageOwnerState,
    /// Bit `s` (`0..16`) = 4 KiB slice `s` was written by the GPU since the last CPU readback.
    gpu_written_4k_mask: u16,
    /// Submission epoch that produced the latest GPU write on this page.
    producing_epoch: u64,
    /// Pre-submit 64 KiB baseline captured strictly before GPU execution (`Some` only while
    /// pending submit / `VramGpuDirty`) so GPU→CPU readbacks write back ONLY exact changed bytes
    /// (`staged[i] != base[i]`) and never clobber concurrent CPU heap writes on the same page.
    gpu_dirty_baseline: Option<Arc<Vec<u8>>>,
    /// 4 KiB slices already covered by `gpu_dirty_baseline` for the current pending/dirty cycle
    /// (including slices whose queued baseline batch has not been applied yet).
    baseline_captured_mask: u16,
    /// Queued baseline batches ([`BaselineRing`]) holding a snapshot of this page that have not
    /// been applied to `gpu_dirty_baseline` yet.
    baseline_pending: u16,
    /// Slices captured for a recording that has not been committed via
    /// [`VramMirrorPool::commit_submitted_gpu_writes`] (or discarded) yet; clearing the
    /// baseline must keep these.
    baseline_inflight_mask: u16,
    /// Identity of this page's lifetime (see [`NEXT_PAGE_INCARNATION`]).
    incarnation: u64,
    /// Number of CPU↔GPU ownership ping-pongs (`VramGpuDirty` CPU readback faults).
    ping_pong_count: u8,
    /// O(1) clock/LRU reference bit (Ticket 06).
    clock_ref: bool,
    /// Index in `VramMirrorInner::clock_ring` when resident in a ReBAR slab (`None` for Spill).
    clock_idx: Option<usize>,
}

impl ResidentPage {
    fn new_rebar(slot: MirrorSlot) -> Self {
        Self {
            slot,
            guest_pages: Vec::new(),
            owner: PageOwnerState::VramClean,
            gpu_written_4k_mask: 0,
            producing_epoch: 0,
            gpu_dirty_baseline: None,
            baseline_captured_mask: 0,
            baseline_pending: 0,
            baseline_inflight_mask: 0,
            incarnation: NEXT_PAGE_INCARNATION.fetch_add(1, Ordering::Relaxed),
            ping_pong_count: 0,
            clock_ref: true,
            clock_idx: None,
        }
    }

    fn new_spill(slot: MirrorSlot, owner: PageOwnerState, guest_pages: Vec<u32>) -> Self {
        Self {
            slot,
            guest_pages,
            owner,
            gpu_written_4k_mask: 0,
            producing_epoch: 0,
            gpu_dirty_baseline: None,
            baseline_captured_mask: 0,
            baseline_pending: 0,
            baseline_inflight_mask: 0,
            incarnation: NEXT_PAGE_INCARNATION.fetch_add(1, Ordering::Relaxed),
            ping_pong_count: 0,
            clock_ref: false,
            clock_idx: None,
        }
    }

    /// Drop the baseline unless an uncommitted recording still relies on it: keeps only the
    /// `baseline_inflight_mask` slices captured and returns the baseline when none remain.
    fn take_settled_baseline(&mut self) -> Option<Arc<Vec<u8>>> {
        self.baseline_captured_mask &= self.baseline_inflight_mask;
        if self.baseline_captured_mask == 0 {
            self.gpu_dirty_baseline.take()
        } else {
            None
        }
    }

    /// Move this (removed) page's uncommitted baseline capture into `new`, its same-key
    /// replacement, so queued baseline batches and the next commit still find their
    /// pre-write baseline. Returns the baseline when `new` does not take it.
    fn carry_baseline_capture_into(&mut self, new: &mut ResidentPage) -> Option<Arc<Vec<u8>>> {
        new.incarnation = self.incarnation;
        new.baseline_pending = self.baseline_pending;
        new.baseline_inflight_mask |= self.baseline_inflight_mask;
        let base = self.gpu_dirty_baseline.take();
        let inflight_captured = self.baseline_captured_mask & self.baseline_inflight_mask;
        if new.gpu_dirty_baseline.is_none() && (inflight_captured != 0 || self.baseline_pending > 0) {
            new.baseline_captured_mask |= inflight_captured;
            new.gpu_dirty_baseline = base;
            None
        } else {
            base
        }
    }
}

/// One page of a queued baseline batch: the page identity at capture time and the slices the
/// staged snapshot may fill.
struct BaselineBatchEntry {
    key: PhysicalPageKey,
    incarnation: u64,
    fresh_mask: u16,
}

struct BaselineBatch {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Epoch the frame following this batch will be submitted as (batches always execute
    /// before that frame's GPU writes).
    target_epoch: u64,
    /// Entry `i` is staged at page `i` of this batch's staging window.
    entries: Vec<BaselineBatchEntry>,
    /// Threads in `vkWaitForFences` on `fence` with the ring lock released. The batch is only
    /// returned to `free` (where its fence gets reset) once this drops to zero.
    waiters: u32,
    /// Applied while `waiters > 0`: the last waiter returns it to `free`.
    free_when_unwaited: bool,
}

/// Queue-ordered pre-write baseline capture (`vkCmdCopyBuffer` slot -> `HOST_CACHED` staging,
/// submitted right before the frame without waiting). Batches are applied FIFO once their fence
/// signals, so the present thread never blocks on in-flight GPU work and baselines never tear
/// against GPU writes from earlier frames.
struct BaselineRing {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    cmd_pool: vk::CommandPool,
    batches: Vec<BaselineBatch>,
    free: Vec<usize>,
    fifo: VecDeque<usize>,
}

fn destroy_baseline_ring(d: &ash::Device, ring: &mut BaselineRing) {
    // SAFETY: callers guarantee every batch is idle (fence waited or queue idle).
    unsafe {
        for b in ring.batches.drain(..) {
            d.destroy_fence(b.fence, None);
        }
        if ring.cmd_pool != vk::CommandPool::null() {
            d.destroy_command_pool(ring.cmd_pool, None);
            ring.cmd_pool = vk::CommandPool::null();
        }
        if ring.buffer != vk::Buffer::null() {
            d.destroy_buffer(ring.buffer, None);
            ring.buffer = vk::Buffer::null();
        }
        if ring.memory != vk::DeviceMemory::null() {
            crate::own_ranges::free(d, ring.memory);
            ring.memory = vk::DeviceMemory::null();
        }
    }
    ring.free.clear();
    ring.fifo.clear();
}

fn create_baseline_ring(vk: &VkContext, spill_mem_type: u32) -> Option<BaselineRing> {
    let d = &vk.device;
    let mut ring = BaselineRing {
        buffer: vk::Buffer::null(),
        memory: vk::DeviceMemory::null(),
        ptr: std::ptr::null_mut(),
        cmd_pool: vk::CommandPool::null(),
        batches: Vec::with_capacity(BASELINE_BATCHES),
        free: Vec::with_capacity(BASELINE_BATCHES),
        fifo: VecDeque::with_capacity(BASELINE_BATCHES),
    };
    let ok = (|| -> Option<()> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(BASELINE_STAGING_BYTES)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        ring.buffer = unsafe { d.create_buffer(&buf_info, None) }.ok()?;
        let reqs = unsafe { d.get_buffer_memory_requirements(ring.buffer) };
        if (reqs.memory_type_bits & (1u32 << spill_mem_type)) == 0 {
            return None;
        }
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(spill_mem_type);
        ring.memory = unsafe { d.allocate_memory(&alloc, None) }.ok()?;
        unsafe { d.bind_buffer_memory(ring.buffer, ring.memory, 0) }.ok()?;
        ring.ptr = unsafe { crate::own_ranges::map(d, ring.memory, reqs.size, "hamlet.vram_mirror.baseline") }
            .ok()?
            .cast::<u8>();
        ring.cmd_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .ok()?;
        let cmds = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(ring.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(BASELINE_BATCHES as u32),
            )
        }
        .ok()?;
        for (i, cmd) in cmds.into_iter().enumerate() {
            let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.ok()?;
            ring.batches.push(BaselineBatch {
                cmd,
                fence,
                target_epoch: 0,
                entries: Vec::with_capacity(BASELINE_BATCH_PAGES),
                waiters: 0,
                free_when_unwaited: false,
            });
            ring.free.push(BASELINE_BATCHES - 1 - i);
        }
        vk.set_object_name(ring.buffer, "hamlet.vram_mirror.baseline");
        Some(())
    })();
    if ok.is_none() {
        destroy_baseline_ring(d, &mut ring);
        return None;
    }
    Some(ring)
}

struct ReadbackSyncExec {
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

struct ReadbackStaging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    mem_type_flags: vk::MemoryPropertyFlags,
    /// Pool of available 64 KiB async staging slot indices in `0..READBACK_ASYNC_SLOTS`.
    async_free_slots: Mutex<Vec<u64>>,
    sync_exec: Mutex<ReadbackSyncExec>,
    /// Lock order: `sync_exec` -> `baselines` -> `queue` / `inner`. Never held across a fence wait
    /// (except by `destroy`, which waits for the queue to go idle under it).
    baselines: Mutex<BaselineRing>,
    /// Threads waiting on a baseline batch fence outside `baselines` (`destroy` waits for zero
    /// before destroying the fences).
    baseline_fence_waiters: AtomicU32,
}

// SAFETY: `ReadbackStaging` buffer/memory/mapped pointers (including `BaselineRing::ptr`) live
// until `VramMirrorPool::destroy`; async slot allocation, synchronous readbacks and baseline
// batches are guarded by their respective `Mutex`es.
unsafe impl Send for ReadbackStaging {}
unsafe impl Sync for ReadbackStaging {}

struct VramMirrorInner {
    next_slab_id: u32,
    rebar_slabs: Vec<MappedSlab>,
    free_rebar_slots: Vec<SlabSlot>,
    retired_rebar_slots: VecDeque<RetiredSlot>,
    spill_slabs: Vec<MappedSlab>,
    free_spill_slots: Vec<SlabSlot>,
    retired_spill_slots: VecDeque<RetiredSlot>,
    submit_epoch: u64,
    completed_epoch: u64,
    slot_epoch: [u64; crate::swapchain::FRAMES_IN_FLIGHT],
    /// Monotonic `(submit_epoch, timeline_serial)` pairs recorded on presenter submissions so
    /// Spill readbacks can query `GpuTimeline::completed()` without locking `graphics_queue`.
    epoch_to_timeline: VecDeque<(u64, u64)>,
    /// Canonical 64 KiB physical/host page ID -> resident slot + all aliased guest VA pages.
    pages: HashMap<PhysicalPageKey, ResidentPage>,
    /// Reverse index `guest_page -> canonical PhysicalPageKey` for O(1) remap/unmap/resolver lookup.
    guest_to_phys: HashMap<u32, PhysicalPageKey>,
    /// Canonical 64 KiB pages newly promoted into ReBAR (or placed into fault-driven Spill Slabs)
    /// since the last drain so Tier 3 `PAGE_READONLY` alias tracking can be armed immediately.
    newly_promoted_rebar: Vec<u64>,
    /// Canonical 64 KiB pages newly demoted into genuine `PinnedHost` **Spill Slab**s (ping-pong
    /// or 4 KiB collision only) since the last drain, so pool pages enter `tier3_hot_slots` sync.
    newly_demoted_pinned: Vec<u64>,
    /// Canonical 64 KiB pages whose `VramGpuDirty` state was cleared by an explicit host overwrite
    /// (`mirror_host_range`) so any `PAGE_NOACCESS` title alias can be disarmed cleanly.
    newly_cleared_gpu_dirty: Vec<u64>,
    /// Pre-reserved recycled 64 KiB baseline buffers (`Arc<Vec<u8>>`) so VEH readbacks clear
    /// `gpu_dirty_baseline` with zero `HeapFree` and presenter pre-submit snapshots reuse them
    /// with zero steady-state `HeapAlloc`.
    free_baselines: Vec<Arc<Vec<u8>>>,
    /// Canonical 64 KiB pages permanently auto-demoted to [`PageOwnerState::PinnedHost`] (never
    /// re-promoted to ReBAR; always served from native `mem_type=3` **Spill Slab**s).
    pinned_host_pages: HashSet<PhysicalPageKey>,
    /// Queued `(guest_page, new_bda)` page-table updates produced by asynchronous demotions
    /// (ping-pong / 4 KiB collision / LRU eviction) and flushed at the start of the next frame.
    pending_pt_updates: Vec<(u32, u64)>,
    /// When `true`, records guest-page sparse binding updates across promotions, evictions,
    /// demotions, remaps, padded host views, and invalidations in `pending_sparse_binds`.
    sparse_tracking: bool,
    /// Queued 64 KiB hardware sparse-bind updates drained by `VkPageTable` / `VkPresenter`.
    pending_sparse_binds: Vec<SparseBindUpdate>,
    /// Rare sub-64-KiB / non-64-KiB-aligned host views backed by dedicated 64 KiB-aligned native
    /// Vulkan slots (`guest_page -> PaddedHostView`), tracked for dirty sync and invalidation.
    padded_views: HashMap<u32, PaddedHostView>,
    /// Refcounted canonical 64 KiB physical/host pages currently backed by `BindlessResources`
    /// `VkImage`s or `RenderTargetPool` images (skipped during passive buffer promotion unless
    /// overridden by an explicit buffer view).
    image_excluded: HashMap<PhysicalPageKey, u32>,
    /// Canonical 64 KiB physical/host pages permanently excluded from ReBAR/Spill promotion
    /// because they back GPU-writable buffers (UAV, Readback, CopyDst, ResolveQueryDst,
    /// CopyImageToBufferDst). Even `explicit_buffer == true` NEVER overrides this exclusion.
    gpu_write_excluded: HashSet<PhysicalPageKey>,
    /// High-window virtual guest pages (`guest_va >> 16`) marked GPU-writable so subsequent
    /// `CopyPageMappingsBatchX` / `remap_bind_phys_run` remaps never passively promote Pool #2
    /// pages mapped into them.
    gpu_write_excluded_guest_pages: HashSet<u32>,
    /// Sorted set of currently resident canonical 64 KiB page keys (`key.0`) for O(log N)
    /// active write-watch sub-range tightening (skips polling CPU-only allocations with 0 resident pages).
    resident_keys: std::collections::BTreeSet<u64>,
    /// Number of currently resident pages in [`PageOwnerState::VramGpuDirty`] (mirrored atomically
    /// to `VramMirrorPool::gpu_dirty_count` for lock-free early-out checks).
    gpu_dirty_count: u64,
    /// O(1) clock/LRU ring of currently resident ReBAR **Physical Mirror Page** keys.
    clock_ring: Vec<PhysicalPageKey>,
    /// Current clock hand position inside `clock_ring`.
    clock_hand: usize,
    rebar_live_pages: u64,
    spill_live_pages: u64,
    dma_promoted_pages: u64,
    fallback_pages: u64,
    invalidations: u64,
    slab_full_skips: u64,
    ping_pong_demotions: u64,
    collision_4k_demotions: u64,
    image_dedup_skips: u64,
    lru_evictions: u64,
    lru_gpu_dirty_flushes: u64,
    last_watermark_bytes: u64,
    destroyed: bool,
}

/// Guard ensuring `active_sync_readbacks` is decremented on every exit path from
/// [`VramMirrorPool::overlay_mirrored_reads`].
struct SyncReadbackGuard<'a>(&'a AtomicU64);

impl Drop for SyncReadbackGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Unified physical-page-keyed VRAM mirror and native Vulkan **Spill Slab** pool.
///
/// Lock order:
/// 1. `VramMirrorPool::inner` may be held while invoking caller-supplied `guest_pages_for_host`
///    (`GuestAliasSpace` read lock); never acquire `VramMirrorPool::inner` while holding a
///    `GuestAliasSpace` write lock.
/// 2. Never hold `VramMirrorPool::inner` while locking `readback.sync_exec` or `queue`.
/// 3. Whenever both `readback.sync_exec` and `queue` are acquired (e.g. `overlay_mirrored_reads`
///    and `destroy`), always lock `readback.sync_exec` before `queue`.
pub struct VramMirrorPool {
    device: ash::Device,
    queue: Arc<Mutex<vk::Queue>>,
    debug_utils: Option<ash::ext::debug_utils::Device>,
    has_ray_query: bool,
    general_enabled: bool,
    bvh_enabled: bool,
    rebar_mem_type: Option<u32>,
    rebar_mem_flags: vk::MemoryPropertyFlags,
    spill_mem_type: Option<u32>,
    spill_mem_flags: vk::MemoryPropertyFlags,
    max_rebar_bytes: u64,
    max_spill_bytes: u64,
    watermark_override_bytes: Option<u64>,
    canonical_resolver: RwLock<Option<CanonicalPageResolver>>,
    alias_host_pages_resolver: RwLock<Option<AliasHostPagesResolver>>,
    trackable_page_resolver: RwLock<Option<TrackablePageResolver>>,
    gpu_timeline: RwLock<Option<Arc<crate::timeline::GpuTimeline>>>,
    readback: Option<ReadbackStaging>,
    inner: RwLock<VramMirrorInner>,
    sparse_tracking_enabled: AtomicBool,
    /// Set by [`Self::enforce_vram_watermark`] while committed `DEVICE_LOCAL` usage is at or above
    /// the **VRAM Watermark**: new ReBAR slabs are refused, so promotions reuse evicted slots.
    rebar_growth_blocked: AtomicBool,
    destroyed: AtomicBool,
    device_lost: AtomicBool,
    readback_fault_logged: AtomicBool,
    /// Mirrors `inner.submit_epoch` (updated inside `on_submit` while `queue` lock is held) so
    /// synchronous readbacks can snapshot the exact submitted epoch under `queue` lock without
    /// acquiring `inner`.
    submitted_epoch: AtomicU64,
    /// Highest submission epoch confirmed complete on the GPU (via frame fence completion in
    /// `on_slot_complete`, explicit `mark_completed_epoch`, or `GpuTimeline::completed`).
    completed_epoch: AtomicU64,
    gpu_dirty_count: AtomicU64,
    active_sync_readbacks: AtomicU64,
    direct_writes: AtomicU64,
    direct_bytes_written: AtomicU64,
    tier1_upload_ops: AtomicU64,
    tier1_upload_slices: AtomicU64,
    tier1_upload_rebar_slices: AtomicU64,
    tier1_upload_spill_slices: AtomicU64,
    tier1_upload_bytes: AtomicU64,
    tier2_upload_ops: AtomicU64,
    tier2_upload_pages: AtomicU64,
    tier2_upload_bytes: AtomicU64,
    tier3_upload_ops: AtomicU64,
    tier3_upload_pages: AtomicU64,
    tier3_upload_bytes: AtomicU64,
    gpu_dirty_host_sync_skips: AtomicU64,
    last_sync_cpu_us: AtomicU64,
    readback_ops: AtomicU64,
    readback_bytes: AtomicU64,
    /// Retired Spill Slab readbacks satisfied via the zero-submit fast path (no `vkQueueSubmit2`,
    /// no `vkWaitForFences`, no `graphics_queue` lock).
    retired_spill_fast_readbacks: AtomicU64,
    /// Synchronous readbacks that submitted a command buffer and waited on a fence on `graphics_queue`.
    sync_submit_readbacks: AtomicU64,
    /// Cumulative wall time blocked in `wait_sync_readback_fence_with_timeout`.
    sync_readback_wait_us: AtomicU64,
    /// Pages snapshotted by queue-ordered baseline batches.
    baseline_captures: AtomicU64,
    /// Captures that had to wait for an in-flight baseline batch because all were busy.
    baseline_ring_stalls: AtomicU64,
}

// SAFETY: Vulkan handles and persistently mapped slab pointers are synchronized by `inner`,
// `readback.sync_exec`, and `queue`.
unsafe impl Send for VramMirrorPool {}
unsafe impl Sync for VramMirrorPool {}

fn slab_buffer_usage(has_ray_query: bool) -> vk::BufferUsageFlags {
    let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER;
    if has_ray_query {
        usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    usage
}

fn find_rebar_memory_type(props: &vk::PhysicalDeviceMemoryProperties) -> Option<(u32, vk::MemoryPropertyFlags)> {
    let need = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    (0..props.memory_type_count as usize).find_map(|i| {
        let mt = props.memory_types[i];
        (mt.property_flags.contains(need) && props.memory_heaps[mt.heap_index as usize].size >= MIN_REBAR_HEAP_BYTES)
            .then_some((i as u32, mt.property_flags))
    })
}

/// Strictly require native `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (not `DEVICE_LOCAL`)
/// for **Spill Slab**s and the GPU→CPU readback staging ring (ADR 0001, `mem_type=3`).
fn find_host_cached_memory_type(props: &vk::PhysicalDeviceMemoryProperties) -> Option<(u32, vk::MemoryPropertyFlags)> {
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED;
    (0..props.memory_type_count as usize).find_map(|i| {
        let flags = props.memory_types[i].property_flags;
        (flags.contains(required) && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .then_some((i as u32, flags))
    })
}

fn emit_readback_pre_barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let pre = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    // SAFETY: `cmd` is in the recording state outside any render pass.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
    }
}

fn emit_readback_post_barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
    // SAFETY: `cmd` is in the recording state outside any render pass.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
    }
}

/// Baseline batches make the staged copy host-visible AND order every later command after the
/// copy's reads (write-after-read on the source slot: the frame submitted next must not
/// overwrite a slot before its baseline has been copied out).
fn emit_baseline_post_barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let post = [
        vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ),
        vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
    ];
    // SAFETY: `cmd` is in the recording state outside any render pass.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
    }
}

fn create_readback_staging(
    vk: &VkContext,
    spill_mem_type: u32,
    spill_mem_flags: vk::MemoryPropertyFlags,
) -> Option<ReadbackStaging> {
    let d = &vk.device;
    let buf_info = vk::BufferCreateInfo::default()
        .size(READBACK_RING_BYTES)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { d.create_buffer(&buf_info, None) }.ok()?;
    let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
    if (reqs.memory_type_bits & (1u32 << spill_mem_type)) == 0 {
        unsafe { d.destroy_buffer(buffer, None) };
        return None;
    }
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(spill_mem_type);
    let memory = match unsafe { d.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(_) => {
            unsafe { d.destroy_buffer(buffer, None) };
            return None;
        }
    };
    let ptr = match unsafe {
        d.bind_buffer_memory(buffer, memory, 0)
            .and_then(|_| crate::own_ranges::map(d, memory, reqs.size, "hamlet.vram_mirror.readback"))
    } {
        Ok(p) => p.cast::<u8>(),
        Err(_) => {
            unsafe {
                d.destroy_buffer(buffer, None);
                crate::own_ranges::free(d, memory);
            }
            return None;
        }
    };
    let cmd_pool = match unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(vk.queue_families.graphics_compute)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    } {
        Ok(p) => p,
        Err(_) => {
            unsafe {
                d.destroy_buffer(buffer, None);
                crate::own_ranges::free(d, memory);
            }
            return None;
        }
    };
    let cmd = match unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    } {
        Ok(v) if !v.is_empty() => v[0],
        _ => {
            unsafe {
                d.destroy_command_pool(cmd_pool, None);
                d.destroy_buffer(buffer, None);
                crate::own_ranges::free(d, memory);
            }
            return None;
        }
    };
    let fence = match unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) } {
        Ok(f) => f,
        Err(_) => {
            unsafe {
                d.destroy_command_pool(cmd_pool, None);
                d.destroy_buffer(buffer, None);
                crate::own_ranges::free(d, memory);
            }
            return None;
        }
    };
    let Some(baselines) = create_baseline_ring(vk, spill_mem_type) else {
        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(cmd_pool, None);
            d.destroy_buffer(buffer, None);
            crate::own_ranges::free(d, memory);
        }
        return None;
    };
    vk.set_object_name(buffer, "hamlet.vram_mirror.readback");
    let free_slots: Vec<u64> = (0..READBACK_ASYNC_SLOTS).rev().collect();
    Some(ReadbackStaging {
        buffer,
        memory,
        ptr,
        mem_type_flags: spill_mem_flags,
        async_free_slots: Mutex::new(free_slots),
        sync_exec: Mutex::new(ReadbackSyncExec { cmd_pool, cmd, fence }),
        baselines: Mutex::new(baselines),
        baseline_fence_waiters: AtomicU32::new(0),
    })
}

pub(crate) fn push_coalesced_copy(
    copies: &mut Vec<MirrorDmaCopy>,
    src_buf: vk::Buffer,
    src_off: u64,
    dst_buf: vk::Buffer,
    dst_off: u64,
    size: u64,
) {
    if let Some(last) = copies.last_mut()
        && last.src_buf == src_buf
        && last.dst_buf == dst_buf
        && last.region.src_offset + last.region.size == src_off
        && last.region.dst_offset + last.region.size == dst_off
    {
        last.region.size += size;
    } else {
        copies.push(MirrorDmaCopy {
            src_buf,
            dst_buf,
            region: vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size },
        });
    }
}

pub(crate) fn record_dma_copies_with_barriers(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    copies: &[MirrorDmaCopy],
) {
    if copies.is_empty() {
        return;
    }
    let pre = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
    }
    let mut idx = 0usize;
    let mut regions: Vec<vk::BufferCopy> = Vec::new();
    while idx < copies.len() {
        let src_buf = copies[idx].src_buf;
        let dst_buf = copies[idx].dst_buf;
        regions.clear();
        while idx < copies.len() && copies[idx].src_buf == src_buf && copies[idx].dst_buf == dst_buf {
            regions.push(copies[idx].region);
            idx += 1;
        }
        unsafe { device.cmd_copy_buffer(cmd, src_buf, dst_buf, &regions) };
    }
    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
    }
}

fn parse_env_enabled(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        let t = v.trim();
        t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off")
    })
}

impl VramMirrorPool {
    /// Returns `true` when unified VRAM mirroring is active (`HAMLET_VRAM_MIRROR != 0`, default
    /// ON; set `HAMLET_VRAM_MIRROR=0` to revert cleanly to Phase 4D-4C host-import + BVH-only
    /// rollback parity).
    pub fn env_enabled() -> bool {
        parse_env_enabled(std::env::var("HAMLET_VRAM_MIRROR").ok().as_deref())
    }

    /// Returns `true` when `vk` + `mirror_enabled` satisfy every precondition for hardware
    /// sparse VA native backing (unified mirror enabled, slab limits, ReBAR + Spill memory types
    /// present AND compatible with `vk.caps.sparse_buffer_memory_type_bits`).
    pub fn supports_sparse_va_with_flag(vk: &VkContext, mirror_enabled: bool) -> bool {
        if !mirror_enabled
            || vk.caps.max_buffer_size < MIRROR_SLAB_BYTES
            || vk.caps.max_memory_allocation_size < MIRROR_SLAB_BYTES
        {
            return false;
        }
        let (Some((rmt, _)), Some((smt, _))) = (
            find_rebar_memory_type(&vk.memory_properties),
            find_host_cached_memory_type(&vk.memory_properties),
        ) else {
            return false;
        };
        let req_mask = (1u32 << rmt) | (1u32 << smt);
        (vk.caps.sparse_buffer_memory_type_bits & req_mask) == req_mask
    }

    /// Returns `true` when `HAMLET_VRAM_MIRROR` and `vk` can back hardware **Sparse VA Chunk**s.
    pub fn supports_sparse_va(vk: &VkContext) -> bool {
        Self::supports_sparse_va_with_flag(vk, Self::env_enabled())
    }

    /// Returns `true` when Phase 4D-4C BVH ReBAR mirroring is active (`HAMLET_BVH_VRAM != 0`).
    pub fn bvh_env_enabled() -> bool {
        !std::env::var("HAMLET_BVH_VRAM").is_ok_and(|v| v.trim() == "0")
    }

    pub fn new(vk: &VkContext) -> Self {
        let general = Self::env_enabled();
        let bvh = general || Self::bvh_env_enabled();
        let max_rebar_bytes = if general {
            DEFAULT_MAX_REBAR_BYTES
        } else {
            DEFAULT_BVH_ONLY_MAX_REBAR_BYTES
        };
        let sparse_active = general
            && crate::sparse_va_enabled()
            && vk.caps.has_sparse_va
            && Self::supports_sparse_va_with_flag(vk, general);
        let max_spill_bytes = if sparse_active {
            DEFAULT_SPARSE_MAX_SPILL_BYTES
        } else {
            DEFAULT_MAX_SPILL_BYTES
        };
        let vram_watermark_bytes = std::env::var("HAMLET_VRAM_WATERMARK_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&m| m > 0)
            .map(|m| m << 20);
        Self::new_with_config(
            vk,
            VramMirrorConfig {
                enabled: general,
                bvh_enabled: bvh,
                max_rebar_bytes,
                max_spill_bytes,
                canonical_page_resolver: None,
                vram_watermark_bytes,
            },
        )
    }

    pub fn new_with_config(vk: &VkContext, cfg: VramMirrorConfig) -> Self {
        let want_any = cfg.enabled || cfg.bvh_enabled;
        let can_create_slabs = want_any
            && vk.caps.max_buffer_size >= MIRROR_SLAB_BYTES
            && vk.caps.max_memory_allocation_size >= MIRROR_SLAB_BYTES;
        let rebar_mt = can_create_slabs
            .then(|| find_rebar_memory_type(&vk.memory_properties))
            .flatten();
        let spill_mt = can_create_slabs
            .then(|| find_host_cached_memory_type(&vk.memory_properties))
            .flatten();
        let (rebar_mem_type, rebar_mem_flags, spill_mem_type, spill_mem_flags, readback) =
            match (rebar_mt, spill_mt) {
                (Some((rmt, rflags)), Some((smt, sflags))) => {
                    match create_readback_staging(vk, smt, sflags) {
                        Some(rb) => (Some(rmt), rflags, Some(smt), sflags, Some(rb)),
                        None => (None, vk::MemoryPropertyFlags::empty(), None, vk::MemoryPropertyFlags::empty(), None),
                    }
                }
                _ => (None, vk::MemoryPropertyFlags::empty(), None, vk::MemoryPropertyFlags::empty(), None),
            };
        let hw_ready = rebar_mem_type.is_some() && spill_mem_type.is_some() && readback.is_some();
        let general_enabled = hw_ready && cfg.enabled;
        let bvh_enabled = hw_ready && (cfg.enabled || cfg.bvh_enabled);
        if hw_ready {
            eprintln!(
                "[hamlet-vk] VramMirrorPool: mode={} (rebar_mt={:?}, spill_mt={:?}, slab={}MiB, max_rebar={}MiB, max_spill={}MiB, readback={}MiB)",
                if general_enabled { "unified" } else { "bvh-only" },
                rebar_mem_type,
                spill_mem_type,
                MIRROR_SLAB_BYTES >> 20,
                cfg.max_rebar_bytes >> 20,
                cfg.max_spill_bytes >> 20,
                READBACK_RING_BYTES >> 20,
            );
        }
        Self {
            device: vk.device.clone(),
            queue: Arc::clone(&vk.graphics_queue),
            debug_utils: vk.debug_utils_device.clone(),
            has_ray_query: vk.caps.has_ray_query,
            general_enabled,
            bvh_enabled,
            rebar_mem_type,
            rebar_mem_flags,
            spill_mem_type,
            spill_mem_flags,
            max_rebar_bytes: cfg.max_rebar_bytes,
            max_spill_bytes: cfg.max_spill_bytes,
            watermark_override_bytes: cfg.vram_watermark_bytes,
            canonical_resolver: RwLock::new(cfg.canonical_page_resolver),
            alias_host_pages_resolver: RwLock::new(None),
            trackable_page_resolver: RwLock::new(None),
            gpu_timeline: RwLock::new(None),
            readback,
            inner: RwLock::new(VramMirrorInner {
                next_slab_id: 1,
                rebar_slabs: Vec::new(),
                free_rebar_slots: Vec::new(),
                retired_rebar_slots: VecDeque::new(),
                spill_slabs: Vec::new(),
                free_spill_slots: Vec::new(),
                retired_spill_slots: VecDeque::new(),
                submit_epoch: 0,
                completed_epoch: 0,
                slot_epoch: [0; crate::swapchain::FRAMES_IN_FLIGHT],
                epoch_to_timeline: VecDeque::with_capacity(16),
                pages: HashMap::new(),
                guest_to_phys: HashMap::new(),
                newly_promoted_rebar: Vec::new(),
                newly_demoted_pinned: Vec::new(),
                newly_cleared_gpu_dirty: Vec::new(),
                free_baselines: Vec::with_capacity(64),
                pinned_host_pages: HashSet::new(),
                pending_pt_updates: Vec::new(),
                sparse_tracking: false,
                pending_sparse_binds: Vec::new(),
                padded_views: HashMap::new(),
                image_excluded: HashMap::new(),
                gpu_write_excluded: HashSet::new(),
                gpu_write_excluded_guest_pages: HashSet::new(),
                resident_keys: std::collections::BTreeSet::new(),
                gpu_dirty_count: 0,
                clock_ring: Vec::new(),
                clock_hand: 0,
                rebar_live_pages: 0,
                spill_live_pages: 0,
                dma_promoted_pages: 0,
                fallback_pages: 0,
                invalidations: 0,
                slab_full_skips: 0,
                ping_pong_demotions: 0,
                collision_4k_demotions: 0,
                image_dedup_skips: 0,
                lru_evictions: 0,
                lru_gpu_dirty_flushes: 0,
                last_watermark_bytes: cfg.vram_watermark_bytes.unwrap_or(DEFAULT_VRAM_WATERMARK_BYTES),
                destroyed: false,
            }),
            sparse_tracking_enabled: AtomicBool::new(false),
            rebar_growth_blocked: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            device_lost: AtomicBool::new(false),
            readback_fault_logged: AtomicBool::new(false),
            submitted_epoch: AtomicU64::new(0),
            completed_epoch: AtomicU64::new(0),
            gpu_dirty_count: AtomicU64::new(0),
            active_sync_readbacks: AtomicU64::new(0),
            direct_writes: AtomicU64::new(0),
            direct_bytes_written: AtomicU64::new(0),
            tier1_upload_ops: AtomicU64::new(0),
            tier1_upload_slices: AtomicU64::new(0),
            tier1_upload_rebar_slices: AtomicU64::new(0),
            tier1_upload_spill_slices: AtomicU64::new(0),
            tier1_upload_bytes: AtomicU64::new(0),
            tier2_upload_ops: AtomicU64::new(0),
            tier2_upload_pages: AtomicU64::new(0),
            tier2_upload_bytes: AtomicU64::new(0),
            tier3_upload_ops: AtomicU64::new(0),
            tier3_upload_pages: AtomicU64::new(0),
            tier3_upload_bytes: AtomicU64::new(0),
            gpu_dirty_host_sync_skips: AtomicU64::new(0),
            last_sync_cpu_us: AtomicU64::new(0),
            readback_ops: AtomicU64::new(0),
            readback_bytes: AtomicU64::new(0),
            retired_spill_fast_readbacks: AtomicU64::new(0),
            sync_submit_readbacks: AtomicU64::new(0),
            sync_readback_wait_us: AtomicU64::new(0),
            baseline_captures: AtomicU64::new(0),
            baseline_ring_stalls: AtomicU64::new(0),
        }
    }

    /// `true` when full unified mirroring (`HAMLET_VRAM_MIRROR=1`) is active.
    pub fn is_enabled(&self) -> bool {
        self.general_enabled
    }

    /// `true` when at least Phase 4D-4C BVH ReBAR mirroring is active inside the unified pool.
    pub fn is_bvh_enabled(&self) -> bool {
        self.bvh_enabled
    }

    /// Install or replace the canonical physical-page resolver mapping raw 64 KiB host pages
    /// (such as Win32 section-view aliases) to their canonical [`PhysicalPageKey`].
    pub fn set_canonical_page_resolver(&self, resolver: CanonicalPageResolver) {
        *self.canonical_resolver.write().unwrap_or_else(|p| p.into_inner()) = Some(resolver);
    }

    /// Install or replace the alias-host-page resolver mapping a canonical [`PhysicalPageKey`] to
    /// all currently mapped raw 64 KiB host pages (all Win32 section aliases + canonical `cpu_view`)
    /// so promoting any pool page immediately redirects every mapped alias to the single ReBAR slot.
    pub fn set_alias_host_pages_resolver(&self, resolver: AliasHostPagesResolver) {
        *self.alias_host_pages_resolver.write().unwrap_or_else(|p| p.into_inner()) = Some(resolver);
    }

    /// Install or replace the trackability predicate checking whether CPU writes to `raw_host_page`
    /// are tracked (`is_pool_host_va` or `is_write_watched`). When installed, untracked pages route
    /// to native `HOST_CACHED` **Spill Slab**s rather than promoting into ReBAR VRAM.
    pub fn set_trackable_page_resolver(&self, resolver: TrackablePageResolver) {
        *self.trackable_page_resolver.write().unwrap_or_else(|p| p.into_inner()) = Some(resolver);
    }

    /// Attach the presenter's frame [`crate::timeline::GpuTimeline`] so retired **Spill Slab**
    /// readbacks can observe GPU frame completion via lock-free `vkGetSemaphoreCounterValue`
    /// without waiting for the next frame's `vkWaitForFences` or locking `graphics_queue`.
    pub fn set_gpu_timeline(&self, timeline: Arc<crate::timeline::GpuTimeline>) {
        *self.gpu_timeline.write().unwrap_or_else(|p| p.into_inner()) = Some(timeline);
    }

    /// Current number of resident pages in [`PageOwnerState::VramGpuDirty`] (lock-free atomic).
    pub fn gpu_dirty_count(&self) -> u64 {
        self.gpu_dirty_count.load(Ordering::Acquire)
    }

    /// Cumulative retired **Spill Slab** readbacks satisfied via the zero-submit fast path.
    pub fn retired_spill_fast_readbacks(&self) -> u64 {
        self.retired_spill_fast_readbacks.load(Ordering::Relaxed)
    }

    /// Cumulative synchronous readbacks that submitted a command buffer and waited on a fence.
    pub fn sync_submit_readbacks(&self) -> u64 {
        self.sync_submit_readbacks.load(Ordering::Relaxed)
    }

    #[inline]
    fn is_page_trackable_for_rebar(&self, raw_host_page: u64) -> bool {
        if let Some(ref f) = *self.trackable_page_resolver.read().unwrap_or_else(|p| p.into_inner()) {
            f(raw_host_page)
        } else {
            true
        }
    }

    #[inline]
    fn alias_host_pages_for_key(&self, raw_hp: u64, key: PhysicalPageKey) -> Vec<u64> {
        let mut out = if let Some(ref f) = *self.alias_host_pages_resolver.read().unwrap_or_else(|p| p.into_inner()) {
            f(key)
        } else {
            Vec::new()
        };
        if raw_hp != 0 && !out.contains(&raw_hp) {
            out.push(raw_hp);
        }
        if key.0 != 0 && !out.contains(&key.0) {
            out.push(key.0);
        }
        out
    }

    #[inline]
    pub fn canonical_key(&self, raw_host_page: u64) -> PhysicalPageKey {
        if let Some(ref f) = *self.canonical_resolver.read().unwrap_or_else(|p| p.into_inner()) {
            f(raw_host_page)
        } else {
            PhysicalPageKey(raw_host_page)
        }
    }

    /// Memory type index of ReBAR **Physical Mirror Page** slabs (`mem_type=2` on RX 7800 XT).
    pub fn rebar_memory_type(&self) -> Option<u32> {
        self.rebar_mem_type
    }

    /// Memory type index of native Vulkan `HOST_CACHED` **Spill Slab**s (`mem_type=3` on RX 7800 XT).
    pub fn spill_memory_type(&self) -> Option<u32> {
        self.spill_mem_type
    }

    /// Enable or disable queuing hardware sparse-bind updates in [`Self::take_pending_sparse_binds`].
    ///
    /// Called automatically when `VkPageTable` initializes in hardware sparse VA mode so legacy
    /// `HAMLET_SPARSE_VA=0` runs accumulate zero unused sparse-bind entries.
    pub fn set_sparse_va_enabled(&self, enabled: bool) {
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        inner.sparse_tracking = enabled;
        if !enabled {
            inner.pending_sparse_binds.clear();
        }
        self.sparse_tracking_enabled.store(enabled, Ordering::Release);
    }

    /// `true` when sparse-bind update queuing is active on this pool.
    pub fn is_sparse_va_enabled(&self) -> bool {
        self.sparse_tracking_enabled.load(Ordering::Acquire)
    }

    /// Drain queued 64 KiB hardware sparse-bind updates produced by promotions, `Rebar -> Spill`
    /// LRU evictions, `PinnedHost` demotions, remaps, padded host views, and invalidations.
    pub fn take_pending_sparse_binds(&self) -> Vec<SparseBindUpdate> {
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.pending_sparse_binds.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut inner.pending_sparse_binds)
    }

    /// Number of currently live 64 KiB-aligned padded slots backing sub-64-KiB / unaligned host views.
    pub fn padded_host_view_count(&self) -> usize {
        self.inner.read().unwrap_or_else(|p| p.into_inner()).padded_views.len()
    }

    /// Non-blocking `try_read` variant of [`Self::padded_host_view_count`] safe for crash/VEH logs.
    pub fn try_padded_host_view_count(&self) -> Option<usize> {
        let inner = match self.inner.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(inner.padded_views.len())
    }

    /// Look up the 64 KiB-aligned native Vulkan binding for canonical physical page `key`.
    pub fn lookup_native_binding_by_key(&self, key: PhysicalPageKey) -> Option<NativePageBinding> {
        if !self.is_bvh_enabled() {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        inner.pages.get(&key).map(|p| p.slot.native_binding())
    }

    /// Look up the 64 KiB-aligned native Vulkan binding for raw 64 KiB host page `raw_host_page`
    /// (canonicalized through [`Self::canonical_key`]).
    pub fn lookup_native_binding_by_host_page(&self, raw_host_page: u64) -> Option<NativePageBinding> {
        self.lookup_native_binding_by_key(self.canonical_key(raw_host_page))
    }

    /// Look up the 64 KiB-aligned native Vulkan binding currently attached to `guest_page`
    /// (covering both canonical physical pages and padded sub-64-KiB / unaligned host views).
    pub fn lookup_native_binding_by_guest_page(&self, guest_page: u32) -> Option<NativePageBinding> {
        if !self.is_bvh_enabled() || is_sparse_unmappable_guard(guest_page) {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        if let Some(&key) = inner.guest_to_phys.get(&guest_page)
            && let Some(res) = inner.pages.get(&key)
        {
            return Some(res.slot.native_binding());
        }
        inner.padded_views.get(&guest_page).map(|v| v.slot.native_binding())
    }

    /// Resolve any BDA inside a ReBAR slab or native **Spill Slab** to its enclosing 64 KiB-aligned
    /// [`NativePageBinding`]. Returns `None` for any external host-import or unknown address.
    pub fn lookup_native_binding_by_bda(&self, bda: u64) -> Option<NativePageBinding> {
        let addr = bda & ENTRY_ADDR_MASK;
        if addr == 0 {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        for (backing, slabs) in [
            (MirrorBacking::Rebar, &inner.rebar_slabs),
            (MirrorBacking::Spill, &inner.spill_slabs),
        ] {
            for s in slabs {
                if addr >= s.bda && addr < s.bda + MIRROR_SLAB_BYTES {
                    let off = (addr - s.bda) & !(GUEST_PAGE_SIZE - 1);
                    return Some(NativePageBinding {
                        memory: s.memory,
                        memory_offset: off,
                        bda: s.bda + off,
                        backing,
                    });
                }
            }
        }
        None
    }

    /// Attach `valid_gpages` to an already-resident canonical page `key` under `inner.write()`,
    /// marking it recently referenced and returning its [`NativePageBinding`].
    fn attach_existing_page_locked(
        inner: &mut VramMirrorInner,
        key: PhysicalPageKey,
        valid_gpages: &[u32],
    ) -> Option<NativePageBinding> {
        let binding = inner.pages.get_mut(&key).map(|res| {
            res.clock_ref = true;
            res.slot.native_binding()
        })?;
        for &gp in valid_gpages {
            let _ = Self::attach_guest_page_locked(inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS);
        }
        Some(binding)
    }

    /// Attach `valid_gpages` to an already-resident canonical page `key` under `inner.write()`.
    /// When `explicit_buffer == true` and the page is currently backed in a `HOST_CACHED`
    /// **Spill Slab** in [`PageOwnerState::HostClean`] (e.g. a passive `image_excluded` page in
    /// sparse VA mode) and is eligible for ReBAR (`trackable_for_rebar`, not `pinned_host_pages`,
    /// not `gpu_write_excluded`), upgrades it cleanly to a ReBAR **Physical Mirror Page**
    /// (`VramClean`), retires the old Spill slot, and rebinds all attached guest pages.
    fn attach_or_upgrade_existing_page_locked(
        &self,
        inner: &mut VramMirrorInner,
        key: PhysicalPageKey,
        valid_gpages: &[u32],
        explicit_buffer: bool,
        trackable_for_rebar: bool,
    ) -> Option<NativePageBinding> {
        let should_upgrade = explicit_buffer
            && trackable_for_rebar
            && !inner.pinned_host_pages.contains(&key)
            && !inner.gpu_write_excluded.contains(&key)
            && inner.pages.get(&key).is_some_and(|res| {
                res.slot.backing == MirrorBacking::Spill && res.owner == PageOwnerState::HostClean
            });
        if should_upgrade {
            let spill_ptr = inner
                .pages
                .get(&key)
                .and_then(|res| res.slot.ptr.spill_read_ptr());
            if let Some(src_ptr) = spill_ptr
                && let Some(new_slot) = self.alloc_rebar_slot(inner)
            {
                // Copy synchronously so `new_slot` is fully initialized BEFORE it becomes the page's
                // resident slot: CPU Tier 1/2/3 syncs write straight into `res.slot`, so a deferred
                // GPU `old_slot -> new_slot` copy would overwrite their fresh bytes with stale Spill
                // bytes (and a pre-submit baseline DMA would snapshot an uninitialized slot).
                // `HostClean` + not `gpu_write_excluded` guarantees no tracked or untracked GPU
                // writer targets the Spill slot, so in-flight frames only ever read it.
                // SAFETY: `self.inner.write()` grants exclusive CPU access to both the `HOST_CACHED`
                // Spill slot (`src_ptr`) and the newly allocated ReBAR slot.
                unsafe { new_slot.ptr.write_from(0, src_ptr, GUEST_PAGE_SIZE as usize) };
                let new_binding = new_slot.native_binding();
                let (old_slot, existing_gpages) = {
                    let res = inner.pages.get_mut(&key).unwrap();
                    let prev = res.slot;
                    res.slot = new_slot;
                    res.owner = PageOwnerState::VramClean;
                    res.clock_ref = true;
                    (prev, res.guest_pages.clone())
                };
                Self::clock_push_locked(inner, key);
                Self::retire_slot_locked(inner, old_slot, CROSS_THREAD_RETIRE_EPOCHS);
                // Do NOT re-push `key.0` into `newly_promoted_rebar`: every `HostClean` Spill page
                // was already Tier-3 armed on initial allocation, and re-arming here would invoke
                // `sync_tier3_page` and overwrite GPU-written Spill bytes with stale `pool.cpu_view`.
                for &gp in &existing_gpages {
                    Self::record_sparse_bind_locked(inner, gp, Some(new_binding));
                    if !inner.sparse_tracking {
                        inner.pending_pt_updates.push((gp, new_slot.bda));
                    }
                }
                for &gp in valid_gpages {
                    let _ = Self::attach_guest_page_locked(inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS);
                }
                self.direct_writes.fetch_add(1, Ordering::Relaxed);
                self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
                return Some(new_binding);
            }
        }
        Self::attach_existing_page_locked(inner, key, valid_gpages)
    }

    #[inline]
    fn is_padded_view_gpu_dirty_locked(
        inner: &VramMirrorInner,
        host_keys: (PhysicalPageKey, Option<PhysicalPageKey>),
    ) -> bool {
        let (k0, k1) = host_keys;
        inner.pages.get(&k0).is_some_and(|p| p.owner == PageOwnerState::VramGpuDirty)
            || k1.is_some_and(|k| {
                inner.pages.get(&k).is_some_and(|p| p.owner == PageOwnerState::VramGpuDirty)
            })
    }

    /// Write `payload` to byte offset `0` of a 64 KiB native slot and zero-pad the remainder
    /// `[payload.len() .. 65536)` from `ZERO_PAGE_64K`.
    ///
    /// # Safety
    /// Caller must hold exclusive write access to `slot` (`self.inner.write()`), `slot.ptr` must
    /// point to a live mapped 64 KiB slab page owned by this pool, and
    /// `payload.len() <= GUEST_PAGE_SIZE`.
    #[inline]
    unsafe fn write_padded_slot(slot: MirrorSlot, payload: &[u8]) {
        let copy_len = payload.len();
        unsafe {
            slot.ptr.write_from(0, payload.as_ptr(), copy_len);
            if copy_len < GUEST_PAGE_SIZE as usize {
                slot.ptr
                    .write_from(copy_len, ZERO_PAGE_64K.as_ptr(), GUEST_PAGE_SIZE as usize - copy_len);
            }
        }
    }

    /// Guarantee canonical 64 KiB physical page (`raw_host_page`, canonicalized via
    /// [`Self::canonical_key`]) is backed exclusively by native Vulkan `VkDeviceMemory` (ReBAR
    /// `mem_type=2` **Physical Mirror Page** or native `HOST_CACHED` `mem_type=3` **Spill Slab** —
    /// never `VK_EXT_external_memory_host`), attach all valid `guest_pages` (skipping low guard,
    /// poison window, and out-of-range pages), and queue sparse-bind updates when sparse tracking
    /// is active.
    ///
    /// - Pages marked `image_excluded` with `explicit_buffer == false`:
    ///   - In hardware sparse VA mode (`sparse_tracking == true`), back in a native `HOST_CACHED`
    ///     (`mem_type=3`) **Spill Slab** (`PageOwnerState::HostClean`, fault-tracked via Tier 1 /
    ///     Tier 3, NOT `PinnedHost`) so ReBAR VRAM is conserved while dual-use buffers sharing a
    ///     64 KiB page with a texture/RT stay bound and coherent (never left `VK_NULL_HANDLE`).
    ///   - In legacy mode (`sparse_tracking == false`), return `None` so legacy page-table paths
    ///     fall back to `VK_EXT_external_memory_host`.
    ///   - `explicit_buffer == true` promotes dual-use pages cleanly into ReBAR **Physical Mirror
    ///     Page**s (including upgrading an already-resident `HostClean` Spill page).
    /// - Pages in `pinned_host_pages` or `gpu_write_excluded` (or untracked pages when a
    ///   [`TrackablePageResolver`] is installed) allocate directly in a native `HOST_CACHED`
    ///   **Spill Slab**; ReBAR cap pressure also falls back cleanly to a **Spill Slab**.
    /// - `load_page(&mut [u8; 65536]) -> bool` is invoked outside `self.inner` lock only when the
    ///   canonical page is not yet resident; returning `false` leaves the page unbound.
    pub fn ensure_native_backing_for_page(
        &self,
        raw_host_page: u64,
        guest_pages: &[u32],
        explicit_buffer: bool,
        load_page: &dyn Fn(&mut [u8]) -> bool,
    ) -> Option<NativePageBinding> {
        self.ensure_native_backing_for_page_ex(raw_host_page, guest_pages, explicit_buffer, false, load_page)
    }

    /// Like [`Self::ensure_native_backing_for_page`], with `prefer_spill` to place speculative /
    /// unreferenced `adopted` heap pages in native `HOST_CACHED` **Spill Slab**s (`HostClean`)
    /// until an explicit buffer binding (`explicit_buffer == true`) upgrades them to ReBAR.
    pub fn ensure_native_backing_for_page_ex(
        &self,
        raw_host_page: u64,
        guest_pages: &[u32],
        explicit_buffer: bool,
        prefer_spill: bool,
        load_page: &dyn Fn(&mut [u8]) -> bool,
    ) -> Option<NativePageBinding> {
        if !self.is_enabled() || raw_host_page == 0 {
            return None;
        }
        let key = self.canonical_key(raw_host_page);
        let trackable_for_rebar = self.is_page_trackable_for_rebar(raw_host_page);
        let valid_gpages: Vec<u32> = guest_pages
            .iter()
            .copied()
            .filter(|&gp| !is_sparse_unmappable_guard(gp))
            .collect();

        // Fast read-only check: already resident, no ReBAR upgrade needed, and all requested guest
        // pages already attached.
        let need_load = {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return None;
            }
            if let Some(res) = inner.pages.get(&key) {
                let needs_rebar_upgrade = explicit_buffer
                    && trackable_for_rebar
                    && res.slot.backing == MirrorBacking::Spill
                    && res.owner == PageOwnerState::HostClean
                    && !inner.pinned_host_pages.contains(&key)
                    && !inner.gpu_write_excluded.contains(&key);
                if !needs_rebar_upgrade && valid_gpages.iter().all(|gp| res.guest_pages.contains(gp)) {
                    return Some(res.slot.native_binding());
                }
                false
            } else if !explicit_buffer && !inner.sparse_tracking && inner.image_excluded.contains_key(&key) {
                drop(inner);
                let mut w = self.inner.write().unwrap_or_else(|p| p.into_inner());
                if !w.destroyed
                    && !w.sparse_tracking
                    && !w.pages.contains_key(&key)
                    && w.image_excluded.contains_key(&key)
                {
                    w.image_dedup_skips += 1;
                    return None;
                }
                !w.pages.contains_key(&key)
            } else {
                true
            }
        };

        // Load initial 64 KiB host bytes outside `self.inner` lock (heap buffer, never stack 64 KiB).
        let init_buf = if need_load {
            let mut buf = vec![0u8; GUEST_PAGE_SIZE as usize];
            if !load_page(&mut buf) {
                return None;
            }
            Some(buf)
        } else {
            None
        };

        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        if let Some(binding) = self.attach_or_upgrade_existing_page_locked(
            &mut inner,
            key,
            &valid_gpages,
            explicit_buffer,
            trackable_for_rebar,
        ) {
            return Some(binding);
        }
        if !explicit_buffer && !inner.sparse_tracking && inner.image_excluded.contains_key(&key) {
            inner.image_dedup_skips += 1;
            return None;
        }
        let buf = match init_buf {
            Some(b) => b,
            None => {
                // Page was evicted between our read check and write lock; load outside lock.
                drop(inner);
                let mut b = vec![0u8; GUEST_PAGE_SIZE as usize];
                if !load_page(&mut b) {
                    return None;
                }
                inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
                if inner.destroyed {
                    return None;
                }
                if let Some(binding) = self.attach_or_upgrade_existing_page_locked(
                    &mut inner,
                    key,
                    &valid_gpages,
                    explicit_buffer,
                    trackable_for_rebar,
                ) {
                    return Some(binding);
                }
                if !explicit_buffer && !inner.sparse_tracking && inner.image_excluded.contains_key(&key) {
                    inner.image_dedup_skips += 1;
                    return None;
                }
                b
            }
        };

        let is_pinned = inner.pinned_host_pages.contains(&key);
        let is_image_excluded_passive = !explicit_buffer && inner.image_excluded.contains_key(&key);
        if is_image_excluded_passive {
            inner.image_dedup_skips += 1;
        }
        let want_spill = !trackable_for_rebar
            || is_pinned
            || inner.gpu_write_excluded.contains(&key)
            || is_image_excluded_passive
            || (!explicit_buffer && prefer_spill);
        let slot = if want_spill {
            self.alloc_spill_slot(&mut inner)?
        } else {
            self.alloc_rebar_slot(&mut inner)
                .or_else(|| self.alloc_spill_slot(&mut inner))?
        };
        // SAFETY: `self.inner.write()` guarantees exclusive access to `slot`; `buf.len() == GUEST_PAGE_SIZE`.
        unsafe { slot.ptr.write_from(0, buf.as_ptr(), GUEST_PAGE_SIZE as usize) };
        let page = match slot.backing {
            MirrorBacking::Rebar => {
                inner.newly_promoted_rebar.push(key.0);
                ResidentPage::new_rebar(slot)
            }
            MirrorBacking::Spill => {
                let owner = if is_pinned {
                    inner.newly_demoted_pinned.push(key.0);
                    PageOwnerState::PinnedHost
                } else {
                    // Fault-driven Tier 3 tracking for non-pinned Spill Slab pages
                    // (`gpu_write_excluded`, ReBAR overflow, etc.) — never pollute `tier3_hot_slots`!
                    inner.newly_promoted_rebar.push(key.0);
                    PageOwnerState::HostClean
                };
                ResidentPage::new_spill(slot, owner, Vec::new())
            }
        };
        Self::insert_page_locked(&mut inner, key, page);
        for &gp in &valid_gpages {
            let _ = Self::attach_guest_page_locked(&mut inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS);
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        Some(slot.native_binding())
    }

    /// Allocate a dedicated 64 KiB-aligned native Vulkan slot (ReBAR preferred when trackable,
    /// **Spill Slab** fallback) for a rare sub-64-KiB or non-64-KiB-aligned host view mapped at
    /// `guest_page`.
    ///
    /// Copies `payload` to byte offset `0`, zero-pads `[payload.len() .. 65536)`, tracks the view
    /// for dirty sync and invalidation, and queues a sparse-bind update when sparse tracking is active.
    pub fn allocate_padded_host_view(
        &self,
        guest_page: u32,
        host_addr: u64,
        payload: &[u8],
    ) -> Option<NativePageBinding> {
        if !self.is_enabled()
            || is_sparse_unmappable_guard(guest_page)
            || host_addr == 0
            || payload.is_empty()
            || payload.len() > GUEST_PAGE_SIZE as usize
        {
            return None;
        }
        let first_hp = host_addr >> GUEST_PAGE_SHIFT;
        let last_hp = host_addr.saturating_add(payload.len() as u64 - 1) >> GUEST_PAGE_SHIFT;
        let key0 = self.canonical_key(first_hp);
        let key1 = (last_hp != first_hp).then(|| self.canonical_key(last_hp));
        let trackable_for_rebar = self.is_page_trackable_for_rebar(first_hp)
            && (last_hp == first_hp || self.is_page_trackable_for_rebar(last_hp));
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        // Detach any prior binding on `guest_page` without emitting an intermediate unbind.
        Self::detach_guest_page_locked_ex(&mut inner, guest_page, CROSS_THREAD_RETIRE_EPOCHS, false);
        if let Some(old_view) = inner.padded_views.remove(&guest_page) {
            Self::retire_slot_locked(&mut inner, old_view.slot, CROSS_THREAD_RETIRE_EPOCHS);
        }
        let want_spill = !trackable_for_rebar
            || inner.gpu_write_excluded_guest_pages.contains(&guest_page)
            || inner.pinned_host_pages.contains(&key0)
            || inner.gpu_write_excluded.contains(&key0)
            || inner.image_excluded.contains_key(&key0)
            || key1.is_some_and(|k| {
                inner.pinned_host_pages.contains(&k)
                    || inner.gpu_write_excluded.contains(&k)
                    || inner.image_excluded.contains_key(&k)
            });
        let slot = if want_spill {
            self.alloc_spill_slot(&mut inner)?
        } else {
            self.alloc_rebar_slot(&mut inner)
                .or_else(|| self.alloc_spill_slot(&mut inner))?
        };
        // SAFETY: `self.inner.write()` grants exclusive access to `slot`; `payload.len() <= GUEST_PAGE_SIZE`.
        unsafe { Self::write_padded_slot(slot, payload) };
        let binding = slot.native_binding();
        let last_host_bytes = payload.to_vec();
        inner.padded_views.insert(
            guest_page,
            PaddedHostView {
                host_addr,
                byte_len: payload.len(),
                host_keys: (key0, key1),
                slot,
                last_host_bytes,
            },
        );
        Self::record_sparse_bind_locked(&mut inner, guest_page, Some(binding));
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        Some(binding)
    }

    /// Refresh a tracked sub-64-KiB / unaligned padded host view at `guest_page` with fresh host
    /// `payload` bytes (preserving the zero-padded tail `[copy_len .. 65536)`).
    ///
    /// - Compares fresh **Host Shadow** bytes against `last_host_bytes` for **both** ReBAR and
    ///   **Spill Slab** views (NEVER against the Spill slot, which may contain GPU writes) and
    ///   streams only the changed byte runs so CPU-side updates to dual-use padded pages refresh
    ///   cleanly without clobbering untouched GPU bytes.
    /// - Skips overwriting only while a backing page is [`PageOwnerState::VramGpuDirty`] (NOT
    ///   permanently on `gpu_write_excluded`).
    pub fn sync_padded_host_view(&self, guest_page: u32, payload: &[u8]) -> bool {
        if !self.is_enabled() || payload.is_empty() || payload.len() > GUEST_PAGE_SIZE as usize {
            return false;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return false;
        }
        let Some(host_keys) = inner.padded_views.get(&guest_page).map(|v| v.host_keys) else {
            return false;
        };
        if Self::is_padded_view_gpu_dirty_locked(&inner, host_keys) {
            self.gpu_dirty_host_sync_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let view = inner.padded_views.get_mut(&guest_page).unwrap();
        let copy_len = payload.len().min(view.byte_len);
        let new_bytes = &payload[..copy_len];
        let mut written_bytes = 0usize;
        if view.last_host_bytes.len() == copy_len {
            let prev = view.last_host_bytes.as_slice();
            if prev == new_bytes {
                return false;
            }
            let mut i = 0usize;
            while i < copy_len {
                while i + 8 <= copy_len && new_bytes[i..i + 8] == prev[i..i + 8] {
                    i += 8;
                }
                while i < copy_len && new_bytes[i] == prev[i] {
                    i += 1;
                }
                if i >= copy_len {
                    break;
                }
                let run_start = i;
                i += 1;
                while i < copy_len && new_bytes[i] != prev[i] {
                    i += 1;
                }
                let run_len = i - run_start;
                // SAFETY: `self.inner.write()` guarantees exclusive write access to `view.slot`;
                // `run_start + run_len <= copy_len <= view.byte_len <= GUEST_PAGE_SIZE`, and tail
                // `[view.byte_len..65536)` was already zeroed at allocation time.
                unsafe {
                    view.slot
                        .ptr
                        .write_from(run_start, new_bytes.as_ptr().add(run_start), run_len);
                }
                written_bytes += run_len;
            }
            view.last_host_bytes.copy_from_slice(new_bytes);
        } else {
            // SAFETY: `self.inner.write()` guarantees exclusive write access to `view.slot`;
            // `copy_len <= view.byte_len <= GUEST_PAGE_SIZE`, and tail `[view.byte_len..65536)` was
            // already zeroed at allocation time.
            unsafe { view.slot.ptr.write_from(0, new_bytes.as_ptr(), copy_len) };
            written_bytes = copy_len;
            view.last_host_bytes = new_bytes.to_vec();
        }
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written
            .fetch_add(written_bytes as u64, Ordering::Relaxed);
        true
    }

    /// Refresh all tracked padded host views by invoking `read_host(host_addr, dst)` outside
    /// `self.inner` lock and streaming updated payloads into their aligned 64 KiB native slots.
    pub fn sync_all_padded_host_views(&self, read_host: &dyn Fn(u64, &mut [u8]) -> bool) -> usize {
        if !self.is_enabled() {
            return 0;
        }
        let snapshot: Vec<(u32, u64, usize)> = {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed || inner.padded_views.is_empty() {
                return 0;
            }
            inner
                .padded_views
                .iter()
                .filter(|&(_, v)| !Self::is_padded_view_gpu_dirty_locked(&inner, v.host_keys))
                .map(|(&gp, v)| (gp, v.host_addr, v.byte_len))
                .collect()
        };
        let mut scratch = vec![0u8; GUEST_PAGE_SIZE as usize];
        let mut refreshed = 0usize;
        for (gp, host_addr, byte_len) in snapshot {
            if byte_len == 0 || byte_len > GUEST_PAGE_SIZE as usize {
                continue;
            }
            let dst = &mut scratch[..byte_len];
            if read_host(host_addr, dst) && self.sync_padded_host_view(gp, dst) {
                refreshed += 1;
            }
        }
        refreshed
    }

    /// Memory property flags of ReBAR **Physical Mirror Page** slabs (if hardware-active).
    pub fn rebar_memory_flags(&self) -> Option<vk::MemoryPropertyFlags> {
        self.rebar_mem_type.map(|_| self.rebar_mem_flags)
    }

    /// Memory property flags of native Vulkan **Spill Slab** allocations (if hardware-active).
    pub fn spill_memory_flags(&self) -> Option<vk::MemoryPropertyFlags> {
        self.spill_mem_type.map(|_| self.spill_mem_flags)
    }

    /// Memory property flags of the dedicated `HOST_CACHED` readback staging ring (if active).
    pub fn readback_memory_flags(&self) -> Option<vk::MemoryPropertyFlags> {
        self.readback.as_ref().map(|r| r.mem_type_flags)
    }

    /// Total `DEVICE_LOCAL` ReBAR slab bytes currently committed by [`VramMirrorPool`].
    pub fn rebar_vram_bytes(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .rebar_slabs
            .iter()
            .map(|s| s.alloc_bytes)
            .sum()
    }

    /// Total native `HOST_CACHED` **Spill Slab** bytes currently committed by [`VramMirrorPool`].
    pub fn spill_bytes(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .spill_slabs
            .iter()
            .map(|s| s.alloc_bytes)
            .sum()
    }

    /// Current active backing (`Rebar` or `Spill`) for canonical 64 KiB physical page `key`.
    pub fn page_backing(&self, key: PhysicalPageKey) -> Option<MirrorBacking> {
        if !self.is_bvh_enabled() {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        inner.pages.get(&key).map(|p| p.slot.backing)
    }

    /// Current [`PageOwnerState`] for canonical 64 KiB physical page `key`.
    pub fn page_owner_state(&self, key: PhysicalPageKey) -> Option<PageOwnerState> {
        if !self.is_bvh_enabled() {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        if let Some(p) = inner.pages.get(&key) {
            Some(p.owner)
        } else if inner.pinned_host_pages.contains(&key) {
            Some(PageOwnerState::PinnedHost)
        } else {
            None
        }
    }

    /// Current per-4-KiB GPU-written slice mask (`u16`) for canonical 64 KiB physical page `key`.
    pub fn page_gpu_written_mask(&self, key: PhysicalPageKey) -> u16 {
        if !self.is_bvh_enabled() {
            return 0;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        inner.pages.get(&key).map_or(0, |p| p.gpu_written_4k_mask)
    }

    /// `true` if `key` has been auto-demoted to [`PageOwnerState::PinnedHost`].
    pub fn is_pinned_host(&self, key: PhysicalPageKey) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .pinned_host_pages
            .contains(&key)
    }

    /// Record the CPU duration (µs) of the latest per-frame mirror sync pass for telemetry.
    pub fn record_sync_cpu_us(&self, us: u64) {
        self.last_sync_cpu_us.store(us, Ordering::Relaxed);
    }

    /// Increment image-exclusion reference counts for canonical 64 KiB physical/host pages
    /// overlapping `[host_va .. host_va + byte_len)` (owned by `BindlessResources` `VkImage`s or
    /// `RenderTargetPool` images). Excluded pages skip passive buffer promotion unless overridden
    /// by an explicit buffer view.
    pub fn mark_image_excluded_range(&self, host_va: u64, byte_len: u64) {
        if !self.is_enabled() || host_va < 0x10000 || byte_len == 0 {
            return;
        }
        const MAX_IMAGE_PAGES: u64 = 4096; // 256 MiB cap per single image resource
        let first_hp = host_va >> GUEST_PAGE_SHIFT;
        let last_hp = (host_va.saturating_add(byte_len - 1) >> GUEST_PAGE_SHIFT)
            .min(first_hp.saturating_add(MAX_IMAGE_PAGES - 1));
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return;
        }
        for hp in first_hp..=last_hp {
            let key = self.canonical_key(hp);
            let cnt = inner.image_excluded.entry(key).or_insert(0);
            *cnt = cnt.saturating_add(1);
        }
    }

    /// Decrement image-exclusion reference counts for canonical 64 KiB pages overlapping
    /// `[host_va .. host_va + byte_len)` when a texture or render target is retired/destroyed.
    pub fn unmark_image_excluded_range(&self, host_va: u64, byte_len: u64) {
        if !self.is_enabled() || host_va < 0x10000 || byte_len == 0 {
            return;
        }
        const MAX_IMAGE_PAGES: u64 = 4096;
        let first_hp = host_va >> GUEST_PAGE_SHIFT;
        let last_hp = (host_va.saturating_add(byte_len - 1) >> GUEST_PAGE_SHIFT)
            .min(first_hp.saturating_add(MAX_IMAGE_PAGES - 1));
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.image_excluded.is_empty() {
            return;
        }
        for hp in first_hp..=last_hp {
            let key = self.canonical_key(hp);
            if let Some(cnt) = inner.image_excluded.get_mut(&key) {
                if *cnt <= 1 {
                    inner.image_excluded.remove(&key);
                } else {
                    *cnt -= 1;
                }
            }
        }
    }

    /// `true` if canonical 64 KiB physical page `key` is currently backed by a tracked texture or
    /// render-target image.
    pub fn is_image_excluded(&self, key: PhysicalPageKey) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .image_excluded
            .contains_key(&key)
    }

    /// `true` if canonical 64 KiB physical page `key` is excluded from ReBAR/Spill promotion
    /// because it backs a GPU-writable buffer (UAV, Readback, CopyDst, QueryDst, etc.).
    pub fn is_gpu_write_excluded(&self, key: PhysicalPageKey) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .gpu_write_excluded
            .contains(&key)
    }

    /// Mark canonical 64 KiB pages overlapping `[host_va .. host_va + byte_len)` as GPU-writable
    /// (permanently excluded from ReBAR/Spill promotion, even when `explicit_buffer == true`).
    /// If any such page is currently resident in ReBAR or a Spill Slab, immediately detaches it
    /// and returns `(detached_guest_and_raw_hp, detached_canonical_hps)` so the caller can rebind
    /// those guest pages back to coherent `VkHostMemory` in stream order and disarm title alias
    /// protections.
    pub fn mark_gpu_writable_range(&self, host_va: u64, byte_len: u64) -> (Vec<(u32, u64)>, Vec<u64>) {
        self.mark_gpu_writable_range_with_flush(host_va, byte_len, None)
    }

    /// Sparse-VA helper: migrate any resident ReBAR canonical pages (`keys`) and ReBAR padded
    /// host views (`padded_gps`) to native `HOST_CACHED` (`mem_type=3`) **Spill Slab**s without
    /// ever unbinding them to `VK_NULL_HANDLE`, flushing `VramGpuDirty` pages via queue-ordered
    /// GPU→HOST barrier + fence wait outside `inner` lock while preserving any concurrent newer
    /// or unsubmitted `producing_epoch`.
    fn migrate_gpu_writable_to_spill_sparse(
        &self,
        keys: &[PhysicalPageKey],
        padded_gps: &[u32],
        flush_gpu_dirty: Option<&dyn Fn(PhysicalPageKey, &[u8], Option<&[u8]>, u16)>,
    ) -> Vec<u64> {
        let mut disarmed_canons = Vec::new();
        let mut page_buf = vec![0u8; GUEST_PAGE_SIZE as usize];
        let mut seen = HashSet::with_capacity(keys.len());
        for &key in keys {
            if !seen.insert(key) {
                continue;
            }
            let snap = self.with_materialized_page(key, |inner| {
                if inner.destroyed {
                    return Err(());
                }
                inner.gpu_write_excluded.insert(key);
                let is_pinned = inner.pinned_host_pages.contains(&key);
                Ok(match inner.pages.get_mut(&key) {
                    Some(res) if res.slot.backing == MirrorBacking::Rebar => {
                        self.active_sync_readbacks.fetch_add(1, Ordering::AcqRel);
                        Some((
                            true,
                            res.slot,
                            res.owner,
                            res.gpu_written_4k_mask,
                            res.producing_epoch,
                            res.gpu_dirty_baseline.clone(),
                        ))
                    }
                    Some(res) if res.owner == PageOwnerState::VramGpuDirty && res.gpu_written_4k_mask != 0 => {
                        if flush_gpu_dirty.is_some() {
                            self.active_sync_readbacks.fetch_add(1, Ordering::AcqRel);
                            Some((
                                false,
                                res.slot,
                                res.owner,
                                res.gpu_written_4k_mask,
                                res.producing_epoch,
                                res.gpu_dirty_baseline.clone(),
                            ))
                        } else {
                            // Preserve pending GPU-dirty slices when caller cannot flush right now.
                            None
                        }
                    }
                    Some(res) => {
                        res.owner = if is_pinned {
                            PageOwnerState::PinnedHost
                        } else {
                            PageOwnerState::HostClean
                        };
                        None
                    }
                    None => None,
                })
            });
            let Ok(snap) = snap else {
                return disarmed_canons;
            };
            let Some((needs_migrate, slot, owner, gpu_mask, snap_epoch, baseline)) = snap else {
                continue;
            };
            let _guard = SyncReadbackGuard(&self.active_sync_readbacks);
            let mut baseline = baseline;
            if !needs_migrate {
                // Already-Spill `VramGpuDirty` page: take the zero-submit fast path when
                // `snap_epoch` has already completed on the GPU (after its end-of-frame
                // `ALL_COMMANDS -> HOST_READ` barrier), otherwise fall back to queue-ordered
                // barrier + fence wait, then verify `producing_epoch == snap_epoch &&
                // snap_epoch <= submitted_epoch` before clearing only the flushed mask bits.
                let Some(()) = self.readback_slot_64k_for_epoch(slot, snap_epoch, |staged, submitted_epoch| {
                    if let Some(flush_cb) = flush_gpu_dirty {
                        flush_cb(key, staged, baseline.as_deref().map(Vec::as_slice), gpu_mask);
                    }
                    let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
                    let is_pinned = inner.pinned_host_pages.contains(&key);
                    let mut cleared_old_base = None;
                    let mut cleared_all = false;
                    let mut still_dirty = false;
                    if !inner.destroyed
                        && let Some(res) = inner.pages.get_mut(&key)
                        && res.slot.backing == MirrorBacking::Spill
                        && res.owner == PageOwnerState::VramGpuDirty
                    {
                        if res.producing_epoch == snap_epoch && snap_epoch <= submitted_epoch {
                            res.gpu_written_4k_mask &= !gpu_mask;
                            if res.gpu_written_4k_mask == 0 {
                                res.owner = if is_pinned {
                                    PageOwnerState::PinnedHost
                                } else {
                                    PageOwnerState::HostClean
                                };
                                cleared_old_base = res.take_settled_baseline();
                                cleared_all = true;
                            } else {
                                still_dirty = true;
                            }
                        } else {
                            still_dirty = true;
                        }
                    }
                    if cleared_all {
                        // Also true when `take_settled_baseline` kept the baseline attached for an
                        // uncommitted capture: dropping our clone then never frees.
                        let same_recycled = matches!(
                            (&cleared_old_base, &baseline),
                            (Some(rec), Some(loc)) if Arc::ptr_eq(rec, loc)
                        ) || Self::baseline_still_attached(&inner, key, baseline.as_ref());
                        Self::recycle_baseline_locked(&mut inner, cleared_old_base);
                        if same_recycled {
                            drop(baseline.take());
                        } else {
                            Self::recycle_baseline_locked(&mut inner, baseline.take());
                        }
                        inner.gpu_dirty_count = inner.gpu_dirty_count.saturating_sub(1);
                        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
                        if !is_pinned {
                            inner.newly_promoted_rebar.push(key.0);
                        }
                        disarmed_canons.push(key.0);
                    } else if still_dirty && flush_gpu_dirty.is_some() {
                        Self::refresh_flushed_baseline_locked(
                            &mut inner,
                            key,
                            staged,
                            gpu_mask,
                            baseline.take(),
                        );
                    } else {
                        Self::recycle_baseline_locked(&mut inner, baseline.take());
                    }
                }) else {
                    continue;
                };
                continue;
            }
            // ReBAR -> Spill Slab migration: copy through `HOST_CACHED` staging with queue-ordered
            // barriers + fence wait so both `page_buf` and any optional `flush_gpu_dirty` observe
            // synchronized GPU writes.
            let flushed_slices = flush_gpu_dirty.is_some()
                && owner == PageOwnerState::VramGpuDirty
                && gpu_mask != 0;
            let Some(submitted_epoch) = self.sync_readback_slot_64k(slot, |staged, submitted_ep| {
                page_buf.copy_from_slice(staged);
                if let Some(flush_cb) = flush_gpu_dirty
                    && flushed_slices
                {
                    flush_cb(key, staged, baseline.as_deref().map(Vec::as_slice), gpu_mask);
                }
                submitted_ep
            }) else {
                continue;
            };
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed
                || !inner
                    .pages
                    .get(&key)
                    .is_some_and(|res| res.slot.backing == MirrorBacking::Rebar)
            {
                continue;
            }
            let Some(spill_slot) = self.alloc_spill_slot(&mut inner) else {
                continue;
            };
            // SAFETY: `self.inner.write()` grants exclusive access to `spill_slot`; `page_buf.len() == 64 KiB`.
            unsafe { spill_slot.ptr.write_from(0, page_buf.as_ptr(), GUEST_PAGE_SIZE as usize) };
            let mut old = Self::remove_page_locked(&mut inner, &key).unwrap();
            Self::retire_slot_locked(&mut inner, old.slot, CROSS_THREAD_RETIRE_EPOCHS);
            let aliases = std::mem::take(&mut old.guest_pages);
            let is_pinned = inner.pinned_host_pages.contains(&key);
            let rem_dirty_mask = if old.owner == PageOwnerState::VramGpuDirty {
                if flush_gpu_dirty.is_some()
                    && old.producing_epoch == snap_epoch
                    && snap_epoch <= submitted_epoch
                {
                    old.gpu_written_4k_mask & !gpu_mask
                } else {
                    old.gpu_written_4k_mask
                }
            } else {
                0
            };
            let new_owner = if rem_dirty_mask != 0 {
                PageOwnerState::VramGpuDirty
            } else if is_pinned {
                PageOwnerState::PinnedHost
            } else {
                PageOwnerState::HostClean
            };
            let mut new_page = ResidentPage::new_spill(spill_slot, new_owner, Vec::with_capacity(aliases.len()));
            if rem_dirty_mask != 0 {
                new_page.gpu_written_4k_mask = rem_dirty_mask;
                new_page.producing_epoch = old.producing_epoch;
                new_page.gpu_dirty_baseline = old.gpu_dirty_baseline.take();
                new_page.baseline_captured_mask = old.baseline_captured_mask;
            }
            let unused_base = old.carry_baseline_capture_into(&mut new_page);
            Self::recycle_baseline_locked(&mut inner, unused_base);
            Self::insert_page_locked(&mut inner, key, new_page);
            if rem_dirty_mask != 0 && flushed_slices {
                Self::refresh_flushed_baseline_locked(
                    &mut inner,
                    key,
                    &page_buf,
                    gpu_mask,
                    baseline.take(),
                );
            }
            if is_pinned {
                inner.newly_demoted_pinned.push(key.0);
            } else if rem_dirty_mask == 0 {
                // Keep non-pinned `gpu_write_excluded` Spill pages on fault-driven Tier 3 tracking.
                inner.newly_promoted_rebar.push(key.0);
            }
            for gp in aliases {
                if Self::attach_guest_page_locked(&mut inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS).is_some() {
                    inner.pending_pt_updates.push((gp, spill_slot.bda));
                }
            }
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
            if rem_dirty_mask == 0 {
                disarmed_canons.push(key.0);
            }
            drop(baseline);
        }

        for &gp in padded_gps {
            let snap = {
                let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
                if inner.destroyed {
                    return disarmed_canons;
                }
                inner.padded_views.get(&gp).and_then(|v| {
                    (v.slot.backing == MirrorBacking::Rebar).then_some((v.host_addr, v.byte_len))
                })
            };
            let Some((host_addr, byte_len)) = snap else {
                continue;
            };
            if byte_len == 0 || byte_len > GUEST_PAGE_SIZE as usize {
                continue;
            }
            if !self.overlay_mirrored_reads(host_addr, &mut page_buf[..byte_len]) {
                continue;
            }
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed
                || !inner
                    .padded_views
                    .get(&gp)
                    .is_some_and(|v| v.slot.backing == MirrorBacking::Rebar)
            {
                continue;
            }
            let Some(spill_slot) = self.alloc_spill_slot(&mut inner) else {
                continue;
            };
            // SAFETY: `self.inner.write()` grants exclusive access; `byte_len <= GUEST_PAGE_SIZE`.
            unsafe { Self::write_padded_slot(spill_slot, &page_buf[..byte_len]) };
            let old_slot = {
                let view = inner.padded_views.get_mut(&gp).unwrap();
                let prev = view.slot;
                view.slot = spill_slot;
                prev
            };
            Self::retire_slot_locked(&mut inner, old_slot, CROSS_THREAD_RETIRE_EPOCHS);
            Self::record_sparse_bind_locked(&mut inner, gp, Some(spill_slot.native_binding()));
        }
        disarmed_canons
    }

    /// Like [`Self::mark_gpu_writable_range`], invoking optional `flush_gpu_dirty(key, page_64k,
    /// baseline_64k, gpu_written_4k_mask)` outside the `inner` lock for any resident `VramGpuDirty`
    /// page before detaching it back to coherent `VkHostMemory` (legacy mode) or migrating it
    /// cleanly to a native `HOST_CACHED` **Spill Slab** (hardware sparse VA mode).
    pub fn mark_gpu_writable_range_with_flush(
        &self,
        host_va: u64,
        byte_len: u64,
        flush_gpu_dirty: Option<&dyn Fn(PhysicalPageKey, &[u8], Option<&[u8]>, u16)>,
    ) -> (Vec<(u32, u64)>, Vec<u64>) {
        if !self.is_enabled() || host_va < 0x10000 || byte_len == 0 {
            return (Vec::new(), Vec::new());
        }
        const MAX_GPU_WRITABLE_PAGES: u64 = 4096; // 256 MiB cap per call
        let first_hp = host_va >> GUEST_PAGE_SHIFT;
        let last_hp = (host_va.saturating_add(byte_len - 1) >> GUEST_PAGE_SHIFT)
            .min(first_hp.saturating_add(MAX_GPU_WRITABLE_PAGES - 1));

        if self.is_sparse_va_enabled() {
            let range_end = host_va.saturating_add(byte_len);
            let keys: Vec<PhysicalPageKey> = (first_hp..=last_hp).map(|hp| self.canonical_key(hp)).collect();
            let padded_gps: Vec<u32> = {
                let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
                inner
                    .padded_views
                    .iter()
                    .filter_map(|(&gp, v)| {
                        let v_end = v.host_addr.saturating_add(v.byte_len as u64);
                        (v.host_addr < range_end && v_end > host_va).then_some(gp)
                    })
                    .collect()
            };
            let disarmed = self.migrate_gpu_writable_to_spill_sparse(&keys, &padded_gps, flush_gpu_dirty);
            return (Vec::new(), disarmed);
        }

        // Optional pre-detach flush of resident `VramGpuDirty` ReBAR pages outside `inner` lock
        // (respects Lock DAG: never hold `inner` while calling `overlay_mirrored_reads`).
        if let Some(flush_cb) = flush_gpu_dirty
            && self.gpu_dirty_count.load(Ordering::Acquire) > 0
        {
            let dirty_to_flush: Vec<(PhysicalPageKey, u16)> = {
                let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
                if inner.destroyed {
                    return (Vec::new(), Vec::new());
                }
                let mut seen_keys = HashSet::new();
                let mut list = Vec::new();
                for hp in first_hp..=last_hp {
                    let key = self.canonical_key(hp);
                    if seen_keys.insert(key)
                        && let Some(res) = inner.pages.get(&key)
                        && res.slot.backing == MirrorBacking::Rebar
                        && res.owner == PageOwnerState::VramGpuDirty
                        && res.gpu_written_4k_mask != 0
                    {
                        list.push((key, res.gpu_written_4k_mask));
                    }
                }
                list
            };
            if !dirty_to_flush.is_empty() {
                let mut page_buf = vec![0u8; GUEST_PAGE_SIZE as usize];
                for (key, mask) in dirty_to_flush {
                    let base = self.materialized_baseline(key);
                    if self.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut page_buf) {
                        flush_cb(key, &page_buf, base.as_deref().map(Vec::as_slice), mask);
                    }
                }
            }
        }

        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return (Vec::new(), Vec::new());
        }
        let mut detached = Vec::new();
        let mut detached_canons = Vec::new();
        for hp in first_hp..=last_hp {
            let key = self.canonical_key(hp);
            inner.gpu_write_excluded.insert(key);
            if let Some(removed) = Self::remove_page_locked(&mut inner, &key) {
                Self::recycle_baseline_locked(&mut inner, removed.gpu_dirty_baseline);
                for gp in removed.guest_pages {
                    inner.guest_to_phys.remove(&gp);
                    detached.push((gp, hp));
                }
                Self::retire_slot_locked(&mut inner, removed.slot, CROSS_THREAD_RETIRE_EPOCHS);
                inner.invalidations += 1;
                detached_canons.push(key.0);
            }
        }
        if !detached.is_empty() && !inner.pending_pt_updates.is_empty() {
            let inner_ref = &mut *inner;
            let g2p = &inner_ref.guest_to_phys;
            inner_ref.pending_pt_updates.retain(|&(gp, _)| g2p.contains_key(&gp));
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        (detached, detached_canons)
    }

    /// Mark canonical 64 KiB physical pages mapped under guest VA range `[guest_va .. guest_va + byte_len)`
    /// (such as high-window `MEM_RESERVE` virtual reservations whose Pool #2 pages were passively
    /// promoted via `CopyPageMappingsBatchX` / `remap_bind_phys_run`) as GPU-writable
    /// (`gpu_write_excluded`).
    ///
    /// In legacy mode, detaches resident pages back to coherent `VkHostMemory`; in hardware sparse
    /// VA mode, migrates resident ReBAR pages and padded host views cleanly to native `HOST_CACHED`
    /// **Spill Slab**s so no live page is ever unbound to `VK_NULL_HANDLE`.
    pub fn mark_gpu_writable_guest_range_with_flush(
        &self,
        guest_va: u64,
        byte_len: u64,
        flush_gpu_dirty: Option<&dyn Fn(PhysicalPageKey, &[u8], Option<&[u8]>, u16)>,
    ) -> (Vec<(u32, u64)>, Vec<u64>) {
        if !self.is_enabled() || byte_len == 0 {
            return (Vec::new(), Vec::new());
        }
        const MAX_GPU_WRITABLE_PAGES: u64 = 4096; // 256 MiB cap per call
        let first_gp = guest_va >> GUEST_PAGE_SHIFT;
        let last_gp = (guest_va.saturating_add(byte_len - 1) >> GUEST_PAGE_SHIFT)
            .min(first_gp.saturating_add(MAX_GPU_WRITABLE_PAGES - 1))
            .min(TABLE_PAGES as u64 - 1);
        if first_gp > last_gp {
            return (Vec::new(), Vec::new());
        }

        if self.is_sparse_va_enabled() {
            let (keys, padded_gps) = {
                let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
                if inner.destroyed {
                    return (Vec::new(), Vec::new());
                }
                let mut ks = Vec::new();
                let mut pgs = Vec::new();
                for gp_u64 in first_gp..=last_gp {
                    let gp = gp_u64 as u32;
                    inner.gpu_write_excluded_guest_pages.insert(gp);
                    if let Some(&key) = inner.guest_to_phys.get(&gp) {
                        ks.push(key);
                    }
                    if inner.padded_views.contains_key(&gp) {
                        pgs.push(gp);
                    }
                }
                (ks, pgs)
            };
            let disarmed = self.migrate_gpu_writable_to_spill_sparse(&keys, &padded_gps, flush_gpu_dirty);
            return (Vec::new(), disarmed);
        }

        // Optional pre-detach flush of resident `VramGpuDirty` ReBAR pages outside `inner` lock.
        if let Some(flush_cb) = flush_gpu_dirty
            && self.gpu_dirty_count.load(Ordering::Acquire) > 0
        {
            let dirty_to_flush: Vec<(PhysicalPageKey, u16)> = {
                let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
                if inner.destroyed {
                    return (Vec::new(), Vec::new());
                }
                let mut seen_keys = HashSet::new();
                let mut list = Vec::new();
                for gp_u64 in first_gp..=last_gp {
                    let gp = gp_u64 as u32;
                    if let Some(&key) = inner.guest_to_phys.get(&gp)
                        && seen_keys.insert(key)
                        && let Some(res) = inner.pages.get(&key)
                        && res.slot.backing == MirrorBacking::Rebar
                        && res.owner == PageOwnerState::VramGpuDirty
                        && res.gpu_written_4k_mask != 0
                    {
                        list.push((key, res.gpu_written_4k_mask));
                    }
                }
                list
            };
            if !dirty_to_flush.is_empty() {
                let mut page_buf = vec![0u8; GUEST_PAGE_SIZE as usize];
                for (key, mask) in dirty_to_flush {
                    let base = self.materialized_baseline(key);
                    if self.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut page_buf) {
                        flush_cb(key, &page_buf, base.as_deref().map(Vec::as_slice), mask);
                    }
                }
            }
        }

        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return (Vec::new(), Vec::new());
        }
        let mut detached = Vec::new();
        let mut detached_canons = Vec::new();
        for gp_u64 in first_gp..=last_gp {
            let gp = gp_u64 as u32;
            inner.gpu_write_excluded_guest_pages.insert(gp);
            let Some(&key) = inner.guest_to_phys.get(&gp) else {
                continue;
            };
            inner.gpu_write_excluded.insert(key);
            if let Some(removed) = Self::remove_page_locked(&mut inner, &key) {
                Self::recycle_baseline_locked(&mut inner, removed.gpu_dirty_baseline);
                for alias_gp in removed.guest_pages {
                    inner.guest_to_phys.remove(&alias_gp);
                    detached.push((alias_gp, key.0));
                }
                Self::retire_slot_locked(&mut inner, removed.slot, CROSS_THREAD_RETIRE_EPOCHS);
                inner.invalidations += 1;
                detached_canons.push(key.0);
            }
        }
        if !detached.is_empty() && !inner.pending_pt_updates.is_empty() {
            let inner_ref = &mut *inner;
            let g2p = &inner_ref.guest_to_phys;
            inner_ref.pending_pt_updates.retain(|&(gp, _)| g2p.contains_key(&gp));
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        (detached, detached_canons)
    }

    /// Fast O(1) early-out check returning `true` only when at least one canonical 64 KiB page
    /// overlapping `[host_addr .. host_addr + len)` is currently in [`PageOwnerState::VramGpuDirty`].
    pub fn has_gpu_dirty_in_range(&self, host_addr: u64, len: u64) -> bool {
        if !self.is_enabled() || host_addr < 0x10000 || len == 0 {
            return false;
        }
        if self.gpu_dirty_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.gpu_dirty_count == 0 {
            return false;
        }
        let first_hp = host_addr >> GUEST_PAGE_SHIFT;
        let last_hp = host_addr.saturating_add(len - 1) >> GUEST_PAGE_SHIFT;
        for hp in first_hp..=last_hp {
            if inner
                .pages
                .get(&self.canonical_key(hp))
                .is_some_and(|p| p.owner == PageOwnerState::VramGpuDirty)
            {
                return true;
            }
        }
        false
    }

    /// Query `VK_EXT_memory_budget` and compute `(effective_usage_bytes, effective_watermark_bytes)`
    /// enforcing `min(13.5 GiB, 88% WDDM DEVICE_LOCAL budget)` (or explicit test/env override).
    pub fn effective_vram_watermark(&self, vk: &VkContext) -> (u64, u64) {
        let mut dl_usage = 0u64;
        let mut dl_budget = 0u64;
        for (u, b, flags) in vk.query_memory_budget() {
            if flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                dl_usage = dl_usage.saturating_add(u);
                dl_budget = dl_budget.saturating_add(b);
            }
        }
        let wddm_88 = if dl_budget > 0 {
            dl_budget.saturating_mul(DEFAULT_VRAM_WATERMARK_WDDM_PCT) / 100
        } else {
            DEFAULT_VRAM_WATERMARK_BYTES
        };
        let default_limit = DEFAULT_VRAM_WATERMARK_BYTES.min(wddm_88);
        let rebar_live_bytes = self
            .inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .rebar_live_pages
            .saturating_mul(GUEST_PAGE_SIZE);
        match self.watermark_override_bytes {
            Some(cap) => {
                // Deterministic small test watermark (< 512 MiB) measures live ReBAR pages directly
                // so unit tests trigger eviction cleanly without allocating 13.5 GiB.
                let usage = if cap < (512 << 20) {
                    rebar_live_bytes
                } else {
                    dl_usage.max(rebar_live_bytes)
                };
                (usage, cap)
            }
            None => (dl_usage.max(rebar_live_bytes), default_limit),
        }
    }

    /// Enforce the hard **VRAM Watermark** (`min(13.5 GiB, 88% WDDM DEVICE_LOCAL budget)` or
    /// configured test override): whenever current usage + `extra_need_bytes` meets or exceeds
    /// the watermark, blocks new ReBAR slabs and sweeps cold `VramClean` ReBAR **Physical Mirror
    /// Page**s using O(1) clock/LRU eviction until `REBAR_FREE_RESERVE_PAGES` slots are free
    /// (at most `MAX_WATERMARK_EVICTIONS_PER_FRAME` per call), rebinding evicted pages to native
    /// `mem_type=3` **Spill Slab**s and retiring freed ReBAR slots strictly by submission epoch
    /// (`on_submit` / `on_slot_complete`). Small (`< 512 MiB`) test caps measure live ReBAR pages
    /// and evict the exact excess, flushing `VramGpuDirty` candidates to **Host Shadow** first.
    ///
    /// Returns `(page_table_updates, disarmed_canonical_pages)`.
    pub fn enforce_vram_watermark(
        &self,
        vk: &VkContext,
        extra_need_bytes: u64,
        read_host_shadow: &dyn Fn(PhysicalPageKey, &mut [u8]) -> bool,
        write_host_shadow: &dyn Fn(PhysicalPageKey, &[u8], Option<&[u8]>, u16),
    ) -> (Vec<(u32, u64)>, Vec<u64>) {
        if !self.is_enabled() {
            return (Vec::new(), Vec::new());
        }
        let (usage, limit) = self.effective_vram_watermark(vk);
        let projected = usage.saturating_add(extra_need_bytes);
        let over = projected >= limit;
        // Small deterministic test caps measure live ReBAR pages, which eviction lowers.
        let live_measured = matches!(self.watermark_override_bytes, Some(cap) if cap < (512 << 20));
        self.rebar_growth_blocked.store(over && !live_measured, Ordering::Release);
        let free_rebar_pages = {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            inner.last_watermark_bytes = limit;
            if inner.destroyed || inner.clock_ring.is_empty() {
                return (Vec::new(), Vec::new());
            }
            let tail = inner
                .rebar_slabs
                .last()
                .map_or(0, |s| (MIRROR_PAGES_PER_SLAB - s.next_page) as usize);
            inner.free_rebar_slots.len() + inner.retired_rebar_slots.len() + tail
        };
        if !over {
            return (Vec::new(), Vec::new());
        }
        if live_measured {
            let excess = projected.saturating_sub(limit).max(GUEST_PAGE_SIZE);
            let target_pages = excess.div_ceil(GUEST_PAGE_SIZE) as usize;
            return self.evict_rebar_pages_to_spill(target_pages, read_host_shadow, write_host_shadow);
        }
        // Production usage is committed `DEVICE_LOCAL` memory. ReBAR slabs are never freed, so
        // evicting pages cannot lower it; slab growth is blocked above instead, and eviction only
        // keeps a reserve of free ReBAR slots for new promotions (cold `VramClean` pages first,
        // bounded per frame) rather than churning every resident page through Spill each frame.
        let target_pages = REBAR_FREE_RESERVE_PAGES
            .saturating_sub(free_rebar_pages)
            .min(MAX_WATERMARK_EVICTIONS_PER_FRAME);
        if target_pages == 0 {
            return (Vec::new(), Vec::new());
        }
        self.evict_rebar_pages_to_spill_ex(target_pages, true, read_host_shadow, write_host_shadow)
    }

    /// Evict up to `target_evict` coldest ReBAR **Physical Mirror Page**s using an O(1) clock/LRU
    /// sweep:
    /// - `VramClean` pages populate a native `mem_type=3` **Spill Slab** from Host Shadow (falling
    ///   back to `HOST_CACHED` staging readback if `read_host_shadow` returns `false`).
    /// - `VramGpuDirty` pages flush 64 KiB through the `HOST_CACHED` staging ring into **Host
    ///   Shadow** (`write_host_shadow`) before populating a native `mem_type=3` **Spill Slab**.
    /// - All evicted ReBAR slots retire strictly by submission epoch (`retire_slot_locked`).
    ///
    /// Returns `(page_table_updates, disarmed_canonical_pages)`.
    pub fn evict_rebar_pages_to_spill(
        &self,
        target_evict: usize,
        read_host_shadow: &dyn Fn(PhysicalPageKey, &mut [u8]) -> bool,
        write_host_shadow: &dyn Fn(PhysicalPageKey, &[u8], Option<&[u8]>, u16),
    ) -> (Vec<(u32, u64)>, Vec<u64>) {
        self.evict_rebar_pages_to_spill_ex(target_evict, false, read_host_shadow, write_host_shadow)
    }

    /// [`Self::evict_rebar_pages_to_spill`]; `clean_only` skips `VramGpuDirty` pages and pages with
    /// an uncommitted baseline capture (no synchronous readback, no page the next frame writes).
    fn evict_rebar_pages_to_spill_ex(
        &self,
        target_evict: usize,
        clean_only: bool,
        read_host_shadow: &dyn Fn(PhysicalPageKey, &mut [u8]) -> bool,
        write_host_shadow: &dyn Fn(PhysicalPageKey, &[u8], Option<&[u8]>, u16),
    ) -> (Vec<(u32, u64)>, Vec<u64>) {
        if !self.is_enabled() || target_evict == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut out_updates: Vec<(u32, u64)> = Vec::new();
        let mut disarmed_pages: Vec<u64> = Vec::new();
        let mut page_buf = vec![0u8; GUEST_PAGE_SIZE as usize];

        for _ in 0..target_evict {
            // 1. O(1) amortized clock hand selection under `inner.write()`.
            let victim = {
                let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
                if inner.destroyed || inner.clock_ring.is_empty() {
                    break;
                }
                let ring_len = inner.clock_ring.len();
                let mut chosen: Option<(PhysicalPageKey, PageOwnerState, u16)> = None;
                for _ in 0..(ring_len * 2) {
                    if inner.clock_hand >= inner.clock_ring.len() {
                        inner.clock_hand = 0;
                    }
                    let key = inner.clock_ring[inner.clock_hand];
                    inner.clock_hand = (inner.clock_hand + 1) % inner.clock_ring.len();
                    if let Some(p) = inner.pages.get_mut(&key) {
                        if p.slot.backing != MirrorBacking::Rebar {
                            continue;
                        }
                        if clean_only
                            && (p.owner == PageOwnerState::VramGpuDirty
                                || p.baseline_pending > 0
                                || p.baseline_inflight_mask != 0)
                        {
                            continue;
                        }
                        if p.clock_ref {
                            p.clock_ref = false;
                        } else {
                            chosen = Some((key, p.owner, p.gpu_written_4k_mask));
                            break;
                        }
                    }
                }
                chosen
            };
            let Some((key, owner, gpu_mask)) = victim else {
                break;
            };

            // 2. Outside `inner` lock: flush `VramGpuDirty` via HOST_CACHED staging to Host Shadow,
            //    or gather `VramClean` bytes from Host Shadow (with HOST_CACHED staging fallback).
            let mut flushed_gpu_dirty = false;
            if owner == PageOwnerState::VramGpuDirty {
                let baseline = self.materialized_baseline(key);
                if !self.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut page_buf) {
                    continue;
                }
                write_host_shadow(key, &page_buf, baseline.as_deref().map(Vec::as_slice), gpu_mask);
                flushed_gpu_dirty = true;
            } else if !read_host_shadow(key, &mut page_buf)
                && !self.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut page_buf)
            {
                continue;
            }

            // 3. Rebind all aliases to a native `mem_type=3` Spill Slab (`HostClean`) and
            //    epoch-retire the freed ReBAR slot.
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                break;
            }
            if !inner
                .pages
                .get(&key)
                .is_some_and(|p| p.slot.backing == MirrorBacking::Rebar)
            {
                continue;
            }
            let Some(spill_slot) = self.alloc_spill_slot(&mut inner) else {
                break;
            };
            // SAFETY: `page_buf.len() == GUEST_PAGE_SIZE`.
            unsafe { spill_slot.ptr.write_from(0, page_buf.as_ptr(), GUEST_PAGE_SIZE as usize) };
            let mut old = Self::remove_page_locked(&mut inner, &key).unwrap();
            Self::retire_slot_locked(&mut inner, old.slot, 1);
            let aliases = std::mem::take(&mut old.guest_pages);
            let mut new_page =
                ResidentPage::new_spill(spill_slot, PageOwnerState::HostClean, Vec::with_capacity(aliases.len()));
            let unused_base = old.carry_baseline_capture_into(&mut new_page);
            Self::recycle_baseline_locked(&mut inner, unused_base);
            Self::insert_page_locked(&mut inner, key, new_page);
            let mut updates_this = Vec::with_capacity(aliases.len());
            for gp in aliases {
                if Self::attach_guest_page_locked(&mut inner, key, gp, 1).is_some() {
                    updates_this.push((gp, spill_slot.bda));
                }
            }
            inner.pending_pt_updates.extend_from_slice(&updates_this);
            out_updates.extend(updates_this);
            disarmed_pages.push(key.0);
            inner.lru_evictions += 1;
            if flushed_gpu_dirty {
                inner.lru_gpu_dirty_flushes += 1;
            }
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        }
        (out_updates, disarmed_pages)
    }

    /// Drain queued `(guest_page, new_bda)` page-table updates from demotions/evictions to apply
    /// in command-stream order at the start of the next frame.
    pub fn take_pending_pt_updates(&self) -> Vec<(u32, u64)> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.pending_pt_updates.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut inner.pending_pt_updates)
    }

    fn stats_from_inner(&self, inner: &VramMirrorInner) -> VramMirrorStats {
        let (mut hc, mut vc, mut vgd, mut ph) = (0u64, 0u64, 0u64, 0u64);
        for p in inner.pages.values() {
            match p.owner {
                PageOwnerState::HostClean => hc += 1,
                PageOwnerState::VramClean => vc += 1,
                PageOwnerState::VramGpuDirty => vgd += 1,
                PageOwnerState::PinnedHost => ph += 1,
            }
        }
        VramMirrorStats {
            enabled: self.general_enabled && !inner.destroyed,
            bvh_enabled: self.bvh_enabled && !inner.destroyed,
            rebar_slabs: inner.rebar_slabs.len(),
            rebar_committed_bytes: inner.rebar_slabs.iter().map(|s| s.alloc_bytes).sum(),
            rebar_live_pages: inner.rebar_live_pages,
            rebar_retired_pages: inner.retired_rebar_slots.len() as u64,
            rebar_free_pages: inner.free_rebar_slots.len() as u64,
            spill_slabs: inner.spill_slabs.len(),
            spill_committed_bytes: inner.spill_slabs.iter().map(|s| s.alloc_bytes).sum(),
            spill_live_pages: inner.spill_live_pages,
            spill_retired_pages: inner.retired_spill_slots.len() as u64,
            spill_free_pages: inner.free_spill_slots.len() as u64,
            direct_writes: self.direct_writes.load(Ordering::Relaxed),
            direct_bytes_written: self.direct_bytes_written.load(Ordering::Relaxed),
            tier1_upload_ops: self.tier1_upload_ops.load(Ordering::Relaxed),
            tier1_upload_slices: self.tier1_upload_slices.load(Ordering::Relaxed),
            tier1_upload_rebar_slices: self.tier1_upload_rebar_slices.load(Ordering::Relaxed),
            tier1_upload_spill_slices: self.tier1_upload_spill_slices.load(Ordering::Relaxed),
            tier1_upload_bytes: self.tier1_upload_bytes.load(Ordering::Relaxed),
            tier2_upload_ops: self.tier2_upload_ops.load(Ordering::Relaxed),
            tier2_upload_pages: self.tier2_upload_pages.load(Ordering::Relaxed),
            tier2_upload_bytes: self.tier2_upload_bytes.load(Ordering::Relaxed),
            tier3_upload_ops: self.tier3_upload_ops.load(Ordering::Relaxed),
            tier3_upload_pages: self.tier3_upload_pages.load(Ordering::Relaxed),
            tier3_upload_bytes: self.tier3_upload_bytes.load(Ordering::Relaxed),
            owner_host_clean: hc,
            owner_vram_clean: vc,
            owner_vram_gpu_dirty: vgd,
            owner_pinned_host: ph,
            ping_pong_demotions: inner.ping_pong_demotions,
            collision_4k_demotions: inner.collision_4k_demotions,
            gpu_dirty_host_sync_skips: self.gpu_dirty_host_sync_skips.load(Ordering::Relaxed),
            image_excluded_pages: inner.image_excluded.len() as u64,
            image_dedup_skips: inner.image_dedup_skips,
            gpu_write_excluded_pages: inner.gpu_write_excluded.len() as u64,
            lru_evictions: inner.lru_evictions,
            lru_gpu_dirty_flushes: inner.lru_gpu_dirty_flushes,
            watermark_bytes: inner.last_watermark_bytes,
            last_sync_cpu_us: self.last_sync_cpu_us.load(Ordering::Relaxed),
            dma_promoted_pages: inner.dma_promoted_pages,
            fallback_pages: inner.fallback_pages,
            invalidations: inner.invalidations,
            slab_full_skips: inner.slab_full_skips,
            readback_ops: self.readback_ops.load(Ordering::Relaxed),
            readback_bytes: self.readback_bytes.load(Ordering::Relaxed),
            sync_submit_readbacks: self.sync_submit_readbacks.load(Ordering::Relaxed),
            sync_readback_wait_us: self.sync_readback_wait_us.load(Ordering::Relaxed),
            baseline_captures: self.baseline_captures.load(Ordering::Relaxed),
            baseline_ring_stalls: self.baseline_ring_stalls.load(Ordering::Relaxed),
        }
    }

    /// Snapshot residency and activity counters.
    pub fn stats(&self) -> VramMirrorStats {
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        self.stats_from_inner(&inner)
    }

    /// Non-blocking `try_read` variant of [`Self::stats`] safe for fatal crash / VEH logging.
    pub fn try_stats(&self) -> Option<VramMirrorStats> {
        let inner = match self.inner.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(self.stats_from_inner(&inner))
    }

    fn set_object_name<T: vk::Handle>(&self, handle: T, name: &str) {
        if let Some(ref du) = self.debug_utils
            && let Ok(cname) = CString::new(name)
        {
            let info = vk::DebugUtilsObjectNameInfoEXT::default()
                .object_handle(handle)
                .object_name(&cname);
            let _ = unsafe { du.set_debug_utils_object_name(&info) };
        }
    }

    /// Shared native Vulkan `64 MiB` slab allocator used by both ReBAR slabs and **Spill Slab**s.
    /// Never uses `VK_EXT_external_memory_host` (preserves `VUID-VkBufferCreateInfo-pNext-00920`).
    fn alloc_mapped_slab(
        &self,
        backing: MirrorBacking,
        inner: &mut VramMirrorInner,
    ) -> bool {
        let (mem_type, max_bytes, own_name, obj_prefix) = match backing {
            MirrorBacking::Rebar => (
                self.rebar_mem_type,
                self.max_rebar_bytes,
                "hamlet.vram_mirror.rebar",
                "hamlet.vram_mirror.rebar",
            ),
            MirrorBacking::Spill => (
                self.spill_mem_type,
                self.max_spill_bytes,
                "hamlet.vram_mirror.spill",
                "hamlet.vram_mirror.spill",
            ),
        };
        let Some(mt) = mem_type else {
            return false;
        };
        if inner.destroyed {
            return false;
        }
        let slab_count = match backing {
            MirrorBacking::Rebar => inner.rebar_slabs.len(),
            MirrorBacking::Spill => inner.spill_slabs.len(),
        };
        if slab_count >= u16::MAX as usize {
            return false;
        }
        let committed = slab_count as u64 * MIRROR_SLAB_BYTES;
        if committed.saturating_add(MIRROR_SLAB_BYTES) > max_bytes
            || (backing == MirrorBacking::Rebar && self.rebar_growth_blocked.load(Ordering::Acquire))
        {
            inner.slab_full_skips += 1;
            return false;
        }
        let d = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(MIRROR_SLAB_BYTES)
            .usage(slab_buffer_usage(self.has_ray_query))
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = match unsafe { d.create_buffer(&info, None) } {
            Ok(b) => b,
            Err(_) => {
                inner.slab_full_skips += 1;
                return false;
            }
        };
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        if (reqs.memory_type_bits & (1u32 << mt)) == 0 {
            unsafe { d.destroy_buffer(buffer, None) };
            inner.slab_full_skips += 1;
            return false;
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mt)
            .push_next(&mut flags);
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { d.destroy_buffer(buffer, None) };
                inner.slab_full_skips += 1;
                return false;
            }
        };
        let raw_ptr = match unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| crate::own_ranges::map(d, memory, reqs.size, own_name))
        } {
            Ok(p) => p.cast::<u8>(),
            Err(_) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    crate::own_ranges::free(d, memory);
                }
                inner.slab_full_skips += 1;
                return false;
            }
        };
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if (bda >> 48) != 0 {
            eprintln!("[hamlet-vk] VramMirrorPool: rejecting >48-bit slab BDA {bda:#x} ({backing:?})");
            unsafe {
                d.destroy_buffer(buffer, None);
                crate::own_ranges::free(d, memory);
            }
            inner.slab_full_skips += 1;
            return false;
        }
        self.set_object_name(buffer, &format!("{obj_prefix}[{slab_count}]"));

        let ptr = match backing {
            MirrorBacking::Rebar => SlotPtr::Rebar(RebarWritePtr(raw_ptr)),
            MirrorBacking::Spill => SlotPtr::Spill(raw_ptr),
        };
        let slab_id = inner.next_slab_id;
        inner.next_slab_id = inner.next_slab_id.wrapping_add(1).max(1);
        let new_slab = MappedSlab {
            slab_id,
            buffer,
            memory,
            ptr,
            bda,
            alloc_bytes: reqs.size,
            next_page: 0,
        };
        let (slabs, free_slots) = match backing {
            MirrorBacking::Rebar => (&mut inner.rebar_slabs, &mut inner.free_rebar_slots),
            MirrorBacking::Spill => (&mut inner.spill_slabs, &mut inner.free_spill_slots),
        };
        if let Some(prev) = slabs.last_mut()
            && prev.next_page < MIRROR_PAGES_PER_SLAB
        {
            let prev_idx = (slab_count - 1) as u16;
            for p in prev.next_page..MIRROR_PAGES_PER_SLAB {
                free_slots.push(SlabSlot { slab_idx: prev_idx, page_in_slab: p });
            }
            prev.next_page = MIRROR_PAGES_PER_SLAB;
        }
        slabs.push(new_slab);
        true
    }

    fn make_slot(backing: MirrorBacking, inner: &VramMirrorInner, loc: SlabSlot) -> MirrorSlot {
        let slab = match backing {
            MirrorBacking::Rebar => &inner.rebar_slabs[loc.slab_idx as usize],
            MirrorBacking::Spill => &inner.spill_slabs[loc.slab_idx as usize],
        };
        let off = loc.page_in_slab as u64 * GUEST_PAGE_SIZE;
        // SAFETY: `loc.page_in_slab < MIRROR_PAGES_PER_SLAB`, so `off < MIRROR_SLAB_BYTES` lies
        // strictly inside the mapped 64 MiB slab.
        let ptr = match slab.ptr {
            SlotPtr::Rebar(p) => SlotPtr::Rebar(unsafe { p.add(off as usize) }),
            SlotPtr::Spill(p) => SlotPtr::Spill(unsafe { p.add(off as usize) }),
        };
        MirrorSlot {
            backing,
            loc,
            slab_id: slab.slab_id,
            buffer: slab.buffer,
            memory: slab.memory,
            offset: off,
            bda: slab.bda + off,
            ptr,
        }
    }

    fn alloc_rebar_run(&self, inner: &mut VramMirrorInner, count: usize) -> Vec<MirrorSlot> {
        if inner.destroyed || count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mut rem = count;
        while rem > 0 {
            let want = rem.min(MIRROR_PAGES_PER_SLAB as usize);
            // 1. Contiguous bump from active slab when it fits the chunk.
            let last_idx = inner.rebar_slabs.len().saturating_sub(1) as u16;
            if let Some(slab) = inner.rebar_slabs.last_mut()
                && (MIRROR_PAGES_PER_SLAB - slab.next_page) as usize >= want
            {
                let start = slab.next_page;
                slab.next_page += want as u16;
                for k in 0..want as u16 {
                    out.push(Self::make_slot(
                        MirrorBacking::Rebar,
                        inner,
                        SlabSlot { slab_idx: last_idx, page_in_slab: start + k },
                    ));
                }
                inner.rebar_live_pages += want as u64;
                rem -= want;
                continue;
            }
            // 2. Reuse a contiguous recycled run at the tail of `free_rebar_slots`.
            let tail_contiguous = inner.free_rebar_slots.len() >= want && {
                let slice = &inner.free_rebar_slots[inner.free_rebar_slots.len() - want..];
                let first = slice[0];
                slice.iter().enumerate().all(|(k, &s)| {
                    s.slab_idx == first.slab_idx && s.page_in_slab as usize == first.page_in_slab as usize + k
                })
            };
            if tail_contiguous {
                let start_idx = inner.free_rebar_slots.len() - want;
                let taken: Vec<SlabSlot> = inner.free_rebar_slots.drain(start_idx..).collect();
                for loc in taken {
                    out.push(Self::make_slot(MirrorBacking::Rebar, inner, loc));
                }
                inner.rebar_live_pages += want as u64;
                rem -= want;
                continue;
            }
            // 3. Allocate a fresh 64 MiB ReBAR slab if under the pool cap.
            if self.alloc_mapped_slab(MirrorBacking::Rebar, inner) {
                let slab_idx = (inner.rebar_slabs.len() - 1) as u16;
                inner.rebar_slabs[slab_idx as usize].next_page = want as u16;
                for p in 0..want as u16 {
                    out.push(Self::make_slot(
                        MirrorBacking::Rebar,
                        inner,
                        SlabSlot { slab_idx, page_in_slab: p },
                    ));
                }
                inner.rebar_live_pages += want as u64;
                rem -= want;
                continue;
            }
            // 4. Cap reached: flush active slab tail into `free_rebar_slots`, then take remaining
            //    recycled slots.
            let last_idx = inner.rebar_slabs.len().saturating_sub(1) as u16;
            if let Some(slab) = inner.rebar_slabs.last_mut()
                && slab.next_page < MIRROR_PAGES_PER_SLAB
            {
                for p in slab.next_page..MIRROR_PAGES_PER_SLAB {
                    inner
                        .free_rebar_slots
                        .push(SlabSlot { slab_idx: last_idx, page_in_slab: p });
                }
                slab.next_page = MIRROR_PAGES_PER_SLAB;
            }
            let take = want.min(inner.free_rebar_slots.len());
            if take == 0 {
                break;
            }
            let start_idx = inner.free_rebar_slots.len() - take;
            let taken: Vec<SlabSlot> = inner.free_rebar_slots.drain(start_idx..).collect();
            for loc in taken {
                out.push(Self::make_slot(MirrorBacking::Rebar, inner, loc));
            }
            inner.rebar_live_pages += take as u64;
            rem -= take;
        }
        out
    }

    fn alloc_rebar_slot(&self, inner: &mut VramMirrorInner) -> Option<MirrorSlot> {
        // Reuse a recycled single slot first before bumping the active slab or growing slabs.
        if let Some(loc) = inner.free_rebar_slots.pop() {
            inner.rebar_live_pages += 1;
            return Some(Self::make_slot(MirrorBacking::Rebar, inner, loc));
        }
        self.alloc_rebar_run(inner, 1).pop()
    }

    fn alloc_spill_slot(&self, inner: &mut VramMirrorInner) -> Option<MirrorSlot> {
        if inner.destroyed {
            return None;
        }
        if let Some(loc) = inner.free_spill_slots.pop() {
            inner.spill_live_pages += 1;
            return Some(Self::make_slot(MirrorBacking::Spill, inner, loc));
        }
        let last_idx = inner.spill_slabs.len().saturating_sub(1) as u16;
        if let Some(slab) = inner.spill_slabs.last_mut()
            && slab.next_page < MIRROR_PAGES_PER_SLAB
        {
            let p = slab.next_page;
            slab.next_page += 1;
            inner.spill_live_pages += 1;
            return Some(Self::make_slot(
                MirrorBacking::Spill,
                inner,
                SlabSlot { slab_idx: last_idx, page_in_slab: p },
            ));
        }
        if !self.alloc_mapped_slab(MirrorBacking::Spill, inner) {
            return None;
        }
        let slab_idx = (inner.spill_slabs.len() - 1) as u16;
        inner.spill_slabs[slab_idx as usize].next_page = 1;
        inner.spill_live_pages += 1;
        Some(Self::make_slot(
            MirrorBacking::Spill,
            inner,
            SlabSlot { slab_idx, page_in_slab: 0 },
        ))
    }

    fn clock_push_locked(inner: &mut VramMirrorInner, key: PhysicalPageKey) {
        if let Some(p) = inner.pages.get_mut(&key)
            && p.slot.backing == MirrorBacking::Rebar
            && p.clock_idx.is_none()
        {
            let idx = inner.clock_ring.len();
            inner.clock_ring.push(key);
            p.clock_idx = Some(idx);
        }
    }

    fn clock_remove_locked(inner: &mut VramMirrorInner, clock_idx: Option<usize>) {
        let Some(idx) = clock_idx else {
            return;
        };
        if idx < inner.clock_ring.len() {
            inner.clock_ring.swap_remove(idx);
            if idx < inner.clock_ring.len() {
                let moved_key = inner.clock_ring[idx];
                if let Some(p) = inner.pages.get_mut(&moved_key) {
                    p.clock_idx = Some(idx);
                }
            }
            if inner.clock_ring.is_empty() {
                inner.clock_hand = 0;
            } else {
                inner.clock_hand %= inner.clock_ring.len();
            }
        }
    }

    fn alloc_baseline_buf_locked(inner: &mut VramMirrorInner) -> Vec<u8> {
        while let Some(arc) = inner.free_baselines.pop() {
            if let Ok(buf) = Arc::try_unwrap(arc)
                && buf.len() == GUEST_PAGE_SIZE as usize
            {
                return buf;
            }
        }
        vec![0u8; GUEST_PAGE_SIZE as usize]
    }

    /// Maximum recycled 64 KiB baselines retained in `free_baselines` after present-thread trim
    /// inside [`Self::on_slot_complete`]. VEH paths always push without dropping to avoid `HeapFree`.
    const MAX_FREE_BASELINES: usize = 64;

    /// Whether `local` is the same `Arc` as `key`'s current baseline.
    fn baseline_still_attached(inner: &VramMirrorInner, key: PhysicalPageKey, local: Option<&Arc<Vec<u8>>>) -> bool {
        matches!(
            (inner.pages.get(&key).and_then(|r| r.gpu_dirty_baseline.as_ref()), local),
            (Some(cur), Some(loc)) if Arc::ptr_eq(cur, loc)
        )
    }

    fn recycle_baseline_locked(inner: &mut VramMirrorInner, baseline: Option<Arc<Vec<u8>>>) {
        if let Some(arc) = baseline {
            inner.free_baselines.push(arc);
        }
    }

    /// Refresh `res.gpu_dirty_baseline` slices in `flushed_mask` to `staged` (and clear
    /// `res.baseline_captured_mask &= !flushed_mask`) after `flushed_mask` diffs have been
    /// written into Host Shadow while the page remains [`PageOwnerState::VramGpuDirty`].
    ///
    /// Never invokes `HeapFree` inside VEH: if `local_baseline` points to the same `Arc` as
    /// `res.gpu_dirty_baseline`, dropping it transitions refcount `>= 2 -> >= 1` so `Arc::get_mut`
    /// can update in place with zero allocation; if another concurrent reader still holds a ref,
    /// allocates/reuses a buffer from `inner.free_baselines` and recycles the previous `Arc`.
    fn refresh_flushed_baseline_locked(
        inner: &mut VramMirrorInner,
        key: PhysicalPageKey,
        staged: &[u8],
        flushed_mask: u16,
        local_baseline: Option<Arc<Vec<u8>>>,
    ) {
        if flushed_mask == 0 || staged.len() != GUEST_PAGE_SIZE as usize {
            Self::recycle_baseline_locked(inner, local_baseline);
            return;
        }
        let same_arc = inner.pages.get(&key).is_some_and(|res| {
            matches!(
                (&res.gpu_dirty_baseline, &local_baseline),
                (Some(cur), Some(loc)) if Arc::ptr_eq(cur, loc)
            )
        });
        if same_arc {
            // `res.gpu_dirty_baseline` holds a live ref under `inner.write()`, so dropping
            // `local_baseline` transitions refcount >= 2 -> >= 1 (zero `HeapFree`).
            drop(local_baseline);
        } else {
            Self::recycle_baseline_locked(inner, local_baseline);
        }
        let need_cow = {
            let Some(res) = inner.pages.get_mut(&key) else {
                return;
            };
            res.baseline_captured_mask &= !flushed_mask;
            match res.gpu_dirty_baseline.as_mut() {
                None => false,
                Some(base_arc) => {
                    if let Some(base) = Arc::get_mut(base_arc) {
                        Self::for_each_4k_run(flushed_mask, |start, count| {
                            let off = start * MIRROR_SLICE_4K_BYTES;
                            let len = count * MIRROR_SLICE_4K_BYTES;
                            base[off..off + len].copy_from_slice(&staged[off..off + len]);
                        });
                        false
                    } else {
                        true
                    }
                }
            }
        };
        if need_cow {
            let mut new_buf = Self::alloc_baseline_buf_locked(inner);
            let old_arc = if let Some(res) = inner.pages.get_mut(&key)
                && let Some(cur_arc) = res.gpu_dirty_baseline.as_ref()
            {
                new_buf.copy_from_slice(cur_arc.as_slice());
                Self::for_each_4k_run(flushed_mask, |start, count| {
                    let off = start * MIRROR_SLICE_4K_BYTES;
                    let len = count * MIRROR_SLICE_4K_BYTES;
                    new_buf[off..off + len].copy_from_slice(&staged[off..off + len]);
                });
                res.gpu_dirty_baseline.replace(Arc::new(new_buf))
            } else {
                None
            };
            Self::recycle_baseline_locked(inner, old_arc);
        }
    }

    fn insert_page_locked(inner: &mut VramMirrorInner, key: PhysicalPageKey, page: ResidentPage) {
        let is_rebar = page.slot.backing == MirrorBacking::Rebar;
        let new_dirty = page.owner == PageOwnerState::VramGpuDirty;
        if let Some(prev) = inner.pages.insert(key, page) {
            if prev.owner == PageOwnerState::VramGpuDirty {
                inner.gpu_dirty_count = inner.gpu_dirty_count.saturating_sub(1);
            }
            Self::clock_remove_locked(inner, prev.clock_idx);
        } else {
            inner.resident_keys.insert(key.0);
        }
        if new_dirty {
            inner.gpu_dirty_count += 1;
        }
        if is_rebar {
            Self::clock_push_locked(inner, key);
        }
    }

    fn remove_page_locked(inner: &mut VramMirrorInner, key: &PhysicalPageKey) -> Option<ResidentPage> {
        let removed = inner.pages.remove(key)?;
        inner.resident_keys.remove(&key.0);
        if removed.owner == PageOwnerState::VramGpuDirty {
            inner.gpu_dirty_count = inner.gpu_dirty_count.saturating_sub(1);
        }
        Self::clock_remove_locked(inner, removed.clock_idx);
        Some(removed)
    }

    fn retire_slot_locked(inner: &mut VramMirrorInner, slot: MirrorSlot, delay_epochs: u64) {
        let retired = RetiredSlot {
            retire_after: inner.submit_epoch.saturating_add(delay_epochs.max(1)),
            slot: slot.loc,
        };
        match slot.backing {
            MirrorBacking::Rebar => {
                inner.rebar_live_pages = inner.rebar_live_pages.saturating_sub(1);
                inner.retired_rebar_slots.push_back(retired);
            }
            MirrorBacking::Spill => {
                inner.spill_live_pages = inner.spill_live_pages.saturating_sub(1);
                inner.retired_spill_slots.push_back(retired);
            }
        }
    }

    #[inline]
    fn record_sparse_bind_locked(
        inner: &mut VramMirrorInner,
        gp: u32,
        binding: Option<NativePageBinding>,
    ) {
        if inner.sparse_tracking && !is_sparse_unmappable_guard(gp) {
            inner
                .pending_sparse_binds
                .push(SparseBindUpdate { guest_page: gp, binding });
        }
    }

    fn detach_guest_page_locked_ex(
        inner: &mut VramMirrorInner,
        gp: u32,
        delay_epochs: u64,
        emit_unbind: bool,
    ) {
        let mut detached_any = false;
        if let Some(key) = inner.guest_to_phys.remove(&gp) {
            detached_any = true;
            let empty = if let Some(entry) = inner.pages.get_mut(&key) {
                entry.guest_pages.retain(|&p| p != gp);
                entry.guest_pages.is_empty()
            } else {
                false
            };
            if empty && let Some(removed) = Self::remove_page_locked(inner, &key) {
                Self::retire_slot_locked(inner, removed.slot, delay_epochs);
                inner.invalidations += 1;
            }
        }
        if let Some(view) = inner.padded_views.remove(&gp) {
            detached_any = true;
            Self::retire_slot_locked(inner, view.slot, delay_epochs);
            inner.invalidations += 1;
        }
        if detached_any && emit_unbind {
            Self::record_sparse_bind_locked(inner, gp, None);
        }
    }

    fn detach_guest_page_locked(inner: &mut VramMirrorInner, gp: u32, delay_epochs: u64) {
        Self::detach_guest_page_locked_ex(inner, gp, delay_epochs, true);
    }

    fn attach_guest_page_locked(
        inner: &mut VramMirrorInner,
        key: PhysicalPageKey,
        gp: u32,
        delay_epochs: u64,
    ) -> Option<BoundMirrorPage> {
        if is_sparse_unmappable_guard(gp) {
            return None;
        }
        if let Some(&old_key) = inner.guest_to_phys.get(&gp)
            && old_key != key
        {
            Self::detach_guest_page_locked_ex(inner, gp, delay_epochs, false);
        }
        if let Some(old_view) = inner.padded_views.remove(&gp) {
            Self::retire_slot_locked(inner, old_view.slot, delay_epochs);
        }
        let (bound, native, newly_attached) = {
            let entry = inner.pages.get_mut(&key)?;
            let newly = if !entry.guest_pages.contains(&gp) {
                entry.guest_pages.push(gp);
                true
            } else {
                false
            };
            (
                BoundMirrorPage { bda: entry.slot.bda, slab_id: entry.slot.slab_id },
                entry.slot.native_binding(),
                newly,
            )
        };
        inner.guest_to_phys.insert(gp, key);
        if newly_attached {
            Self::record_sparse_bind_locked(inner, gp, Some(native));
        }
        Some(bound)
    }

    /// Compute the 16-bit mask of 4 KiB slices **fully covered** by `[page_off .. page_off + step)`
    /// inside a 64 KiB page. Slices that are only partially overwritten stay 0 so sibling GPU-written
    /// bytes on those slices remain protected in `gpu_written_4k_mask`.
    #[inline]
    fn full_4k_slices_covered(page_off: usize, step: usize) -> u16 {
        let first_full = page_off.div_ceil(MIRROR_SLICE_4K_BYTES);
        let end_full = page_off.saturating_add(step).min(GUEST_PAGE_SIZE as usize) / MIRROR_SLICE_4K_BYTES;
        if first_full >= end_full {
            return 0;
        }
        let mut mask = 0u16;
        for s in first_full..end_full.min(MIRROR_SLICES_PER_PAGE) {
            mask |= 1u16 << s;
        }
        mask
    }

    /// Mirror an arbitrary host byte range `[host_va .. host_va + data.len())` into ReBAR
    /// **Physical Mirror Page**s keyed by canonical 64 KiB physical page, redirecting every guest
    /// alias of each mirrored page.
    ///
    /// - For a page already resident, writes only the exact byte sub-slice of `data` so sibling
    ///   data packed on the same 64 KiB page is preserved intact.
    /// - For a newly mirrored page, initializes the full 64 KiB slot from `full_host_page_ptr`
    ///   when `data` does not cover the whole 64 KiB page.
    pub fn mirror_host_range(
        &self,
        host_va: u64,
        data: &[u8],
        guest_pages_for_host: &dyn Fn(u64) -> Vec<u32>,
        full_host_page_ptr: &dyn Fn(u64) -> Option<*const u8>,
    ) -> Vec<(u32, u64)> {
        if !self.is_bvh_enabled() || host_va == 0 || data.is_empty() {
            return Vec::new();
        }
        let first_hp = host_va >> GUEST_PAGE_SHIFT;
        let last_hp = host_va.saturating_add(data.len() as u64 - 1) >> GUEST_PAGE_SHIFT;
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return Vec::new();
            }
            if (first_hp..=last_hp).all(|hp| {
                inner
                    .pages
                    .get(&self.canonical_key(hp))
                    .is_some_and(|res| res.owner != PageOwnerState::VramGpuDirty)
            }) {
                let mut off = 0usize;
                let mut written = 0u64;
                while off < data.len() {
                    let cur = host_va + off as u64;
                    let key = self.canonical_key(cur >> GUEST_PAGE_SHIFT);
                    let page_off = (cur & (GUEST_PAGE_SIZE - 1)) as usize;
                    let step = (data.len() - off).min(GUEST_PAGE_SIZE as usize - page_off);
                    if let Some(res) = inner.pages.get(&key) {
                        // SAFETY: `off + step <= data.len()` and `page_off + step <= GUEST_PAGE_SIZE`.
                        unsafe { res.slot.ptr.write_from(page_off, data.as_ptr().add(off), step) };
                        written += step as u64;
                    }
                    off += step;
                }
                self.direct_bytes_written.fetch_add(written, Ordering::Relaxed);
                return Vec::new();
            }
        }
        let mut newly_mirrored = Vec::new();
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return Vec::new();
        }
        let mut off = 0usize;
        let mut written = 0u64;
        while off < data.len() {
            let cur = host_va + off as u64;
            let hp = cur >> GUEST_PAGE_SHIFT;
            let key = self.canonical_key(hp);
            let page_base = hp << GUEST_PAGE_SHIFT;
            let page_off = (cur & (GUEST_PAGE_SIZE - 1)) as usize;
            let step = (data.len() - off).min(GUEST_PAGE_SIZE as usize - page_off);
            let gpages: Vec<u32> = guest_pages_for_host(hp)
                .into_iter()
                .filter(|&gp| !is_sparse_unmappable_guard(gp))
                .collect();
            if inner.pages.contains_key(&key) {
                let is_pinned = inner.pinned_host_pages.contains(&key);
                let (bda, cleared_gpu_dirty, cleared_base) = {
                    let res = inner.pages.get_mut(&key).unwrap();
                    let (cleared, old_base) = if res.owner == PageOwnerState::VramGpuDirty {
                        let covered_mask = Self::full_4k_slices_covered(page_off, step);
                        res.gpu_written_4k_mask &= !covered_mask;
                        // Slices captured for a recording not committed yet keep their capture: the
                        // queued snapshot is their only pre-write baseline.
                        res.baseline_captured_mask &= !(covered_mask & !res.baseline_inflight_mask);
                        if res.gpu_written_4k_mask == 0 {
                            res.owner = if res.slot.backing == MirrorBacking::Spill {
                                if is_pinned {
                                    PageOwnerState::PinnedHost
                                } else {
                                    PageOwnerState::HostClean
                                }
                            } else {
                                PageOwnerState::VramClean
                            };
                            (true, res.take_settled_baseline())
                        } else {
                            (false, None)
                        }
                    } else {
                        (false, None)
                    };
                    // SAFETY: `off + step <= data.len()` and `page_off + step <= GUEST_PAGE_SIZE`.
                    unsafe { res.slot.ptr.write_from(page_off, data.as_ptr().add(off), step) };
                    (res.slot.bda, cleared, old_base)
                };
                if cleared_gpu_dirty {
                    Self::recycle_baseline_locked(&mut inner, cleared_base);
                    inner.gpu_dirty_count = inner.gpu_dirty_count.saturating_sub(1);
                    inner.newly_cleared_gpu_dirty.push(key.0);
                }
                written += step as u64;
                for gp in gpages {
                    let already = inner.pages.get(&key).is_some_and(|r| r.guest_pages.contains(&gp));
                    if !already && Self::attach_guest_page_locked(&mut inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS).is_some() {
                        newly_mirrored.push((gp, bda));
                    }
                }
            } else if !gpages.is_empty() && (inner.sparse_tracking || !inner.gpu_write_excluded.contains(&key)) {
                let init_src = if page_off == 0 && step == GUEST_PAGE_SIZE as usize {
                    // SAFETY: `off + GUEST_PAGE_SIZE <= data.len()`.
                    Some(unsafe { data.as_ptr().add(off) })
                } else {
                    full_host_page_ptr(page_base)
                };
                if let Some(src_page) = init_src {
                    let is_pinned = inner.pinned_host_pages.contains(&key);
                    let want_spill = self.general_enabled
                        && (is_pinned || inner.gpu_write_excluded.contains(&key));
                    let slot = if want_spill {
                        self.alloc_spill_slot(&mut inner)
                    } else {
                        self.alloc_rebar_slot(&mut inner)
                    };
                    if let Some(slot) = slot {
                        // SAFETY: caller guarantees `src_page` points to a readable 64 KiB committed page.
                        unsafe { slot.ptr.write_from(0, src_page, GUEST_PAGE_SIZE as usize) };
                        written += GUEST_PAGE_SIZE;
                        let page = if want_spill {
                            if is_pinned {
                                inner.newly_demoted_pinned.push(key.0);
                                ResidentPage::new_spill(slot, PageOwnerState::PinnedHost, Vec::new())
                            } else {
                                inner.newly_promoted_rebar.push(key.0);
                                ResidentPage::new_spill(slot, PageOwnerState::HostClean, Vec::new())
                            }
                        } else {
                            if self.general_enabled {
                                inner.newly_promoted_rebar.push(key.0);
                            }
                            ResidentPage::new_rebar(slot)
                        };
                        Self::insert_page_locked(&mut inner, key, page);
                        for gp in gpages {
                            if Self::attach_guest_page_locked(&mut inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS).is_some() {
                                newly_mirrored.push((gp, slot.bda));
                            }
                        }
                    }
                }
            }
            off += step;
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        self.direct_bytes_written.fetch_add(written, Ordering::Relaxed);
        newly_mirrored
    }

    /// Mirror full 64 KiB host pages `[first_host_va .. first_host_va + data.len())` into ReBAR
    /// **Physical Mirror Page**s keyed by canonical 64 KiB physical page, redirecting every guest
    /// alias of each mirrored page.
    pub fn mirror_full_host_pages(
        &self,
        first_host_va: u64,
        data: &[u8],
        guest_pages_for_host: &dyn Fn(u64) -> Vec<u32>,
    ) -> Vec<(u32, u64)> {
        if first_host_va == 0
            || data.is_empty()
            || (first_host_va & (GUEST_PAGE_SIZE - 1)) != 0
            || (data.len() as u64 & (GUEST_PAGE_SIZE - 1)) != 0
        {
            return Vec::new();
        }
        self.mirror_host_range(first_host_va, data, guest_pages_for_host, &|_| None)
    }

    /// Invoke `f(start_slice, slice_count)` for each maximal contiguous run of set bits in a
    /// 16-bit 4 KiB sub-page dirty mask (`0..16`).
    #[inline]
    pub fn for_each_4k_run(mask: u16, mut f: impl FnMut(usize, usize)) {
        let mut s = 0usize;
        while s < MIRROR_SLICES_PER_PAGE {
            if (mask & (1u16 << s)) == 0 {
                s += 1;
                continue;
            }
            let start = s;
            while s < MIRROR_SLICES_PER_PAGE && (mask & (1u16 << s)) != 0 {
                s += 1;
            }
            f(start, s - start);
        }
    }

    /// Invoke `write_run(byte_offset, &gpu_bytes[byte_offset..end])` for every maximal contiguous
    /// run of bytes inside `gpu_mask` 4 KiB slices where `gpu_bytes[i] != base[i]`.
    ///
    /// When `baseline` is `Some(base)` (exact pre-submit snapshot), untouched sibling CPU bytes
    /// inside the same 4 KiB slice are NEVER emitted. When `baseline` is `None`, emits each
    /// contiguous 4 KiB slice run in `gpu_mask`.
    pub fn for_each_diff_run(
        gpu_bytes: &[u8],
        baseline: Option<&[u8]>,
        gpu_mask: u16,
        mut write_run: impl FnMut(usize, &[u8]),
    ) {
        if gpu_mask == 0 || gpu_bytes.len() != GUEST_PAGE_SIZE as usize {
            return;
        }
        let Some(base) = baseline.filter(|b| b.len() == GUEST_PAGE_SIZE as usize) else {
            Self::for_each_4k_run(gpu_mask, |start, count| {
                let off = start * MIRROR_SLICE_4K_BYTES;
                let len = count * MIRROR_SLICE_4K_BYTES;
                write_run(off, &gpu_bytes[off..off + len]);
            });
            return;
        };
        Self::for_each_4k_run(gpu_mask, |start, count| {
            let range_start = start * MIRROR_SLICE_4K_BYTES;
            let range_end = range_start + count * MIRROR_SLICE_4K_BYTES;
            let mut i = range_start;
            while i < range_end {
                while i + 8 <= range_end && gpu_bytes[i..i + 8] == base[i..i + 8] {
                    i += 8;
                }
                while i < range_end && gpu_bytes[i] == base[i] {
                    i += 1;
                }
                if i >= range_end {
                    break;
                }
                let run_start = i;
                i += 1;
                while i < range_end && gpu_bytes[i] != base[i] {
                    i += 1;
                }
                write_run(run_start, &gpu_bytes[run_start..i]);
            }
        });
    }

    /// Filter and tighten registered `MEM_WRITE_WATCH` private ranges `(base, len)` to the minimal
    /// sub-spans actually containing at least one resident page in [`VramMirrorPool`].
    ///
    /// Eliminates kernel `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` syscalls and multi-core TLB
    /// shootdowns on CPU-only `VirtualAlloc`/`XMemAlloc` regions with zero GPU-resident pages.
    pub fn resident_subranges_for_watch(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        if !self.is_enabled() || ranges.is_empty() {
            return Vec::new();
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.resident_keys.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(ranges.len().min(64));
        for &(base, len) in ranges {
            if base == 0 || len == 0 {
                continue;
            }
            let end = base.saturating_add(len);
            let lo_hp = (base as u64) >> GUEST_PAGE_SHIFT;
            let hi_hp = ((end - 1) as u64) >> GUEST_PAGE_SHIFT;
            let Some(&first_hp) = inner.resident_keys.range(lo_hp..=hi_hp).next() else {
                continue;
            };
            let last_hp = *inner.resident_keys.range(lo_hp..=hi_hp).next_back().unwrap_or(&first_hp);
            let sub_lo = base.max((first_hp << GUEST_PAGE_SHIFT) as usize);
            let sub_hi = end.min(((last_hp + 1) << GUEST_PAGE_SHIFT) as usize);
            if sub_hi > sub_lo {
                out.push((sub_lo, sub_hi - sub_lo));
            }
        }
        out
    }

    /// Stream all non-colliding dirty **4 KiB sub-page slices** identified by Tier 1
    /// `MEM_WRITE_WATCH` (`(raw_host_page_64k, dirty_4k_mask)`) directly into their resident
    /// **Physical Mirror Page** (or **Spill Slab**), and return any true same-4-KiB CPU/GPU
    /// collision entries `(key, raw_hp, cpu_mask)` **without** touching their `PAGE_NOACCESS`
    /// host memory.
    ///
    /// Callers holding `WRITE_WATCH_RANGES.read()` MUST drop that read lock and disarm
    /// `PAGE_NOACCESS` on each returned collision key BEFORE calling [`Self::resolve_4k_collision`]
    /// so resolving a collision never self-faults inside the VEH while holding `WRITE_WATCH_RANGES`.
    ///
    /// # Safety
    /// Every `(raw_hp, mask)` entry whose canonical page is currently resident must refer to a
    /// committed, readable 64 KiB host page at `raw_hp << 16` on all non-colliding 4 KiB slices.
    pub unsafe fn sync_dirty_4k_slices_split(
        &self,
        dirty_pages: &[(u64, u16)],
    ) -> (usize, Vec<(PhysicalPageKey, u64, u16)>) {
        if !self.is_enabled() || dirty_pages.is_empty() {
            return (0, Vec::new());
        }
        let mut total_slices = 0usize;
        let mut rebar_slices = 0usize;
        let mut spill_slices = 0usize;
        let mut total_ops = 0u64;
        let mut collisions: Vec<(PhysicalPageKey, u64, u16)> = Vec::new();
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed || inner.pages.is_empty() {
                return (0, Vec::new());
            }
            let resolver = self.canonical_resolver.read().unwrap_or_else(|p| p.into_inner());
            for &(raw_hp, mask) in dirty_pages {
                if mask == 0 || raw_hp == 0 {
                    continue;
                }
                let key = match resolver.as_ref() {
                    Some(f) => f(raw_hp),
                    None => PhysicalPageKey(raw_hp),
                };
                let Some(res) = inner.pages.get(&key) else {
                    continue;
                };
                if res.owner == PageOwnerState::VramGpuDirty && (mask & res.gpu_written_4k_mask) != 0 {
                    collisions.push((key, raw_hp, mask));
                    continue;
                }
                let host_base = raw_hp << GUEST_PAGE_SHIFT;
                let is_rebar = res.slot.backing == MirrorBacking::Rebar;
                Self::for_each_4k_run(mask, |start_slice, count| {
                    let byte_off = start_slice * MIRROR_SLICE_4K_BYTES;
                    let byte_len = count * MIRROR_SLICE_4K_BYTES;
                    let src = (host_base + byte_off as u64) as *const u8;
                    // SAFETY: caller guarantees `raw_hp << 16` is committed and readable on all
                    // non-colliding 4 KiB slices; `byte_off + byte_len <= GUEST_PAGE_SIZE`.
                    unsafe { res.slot.ptr.write_from(byte_off, src, byte_len) };
                    total_slices += count;
                    if is_rebar {
                        rebar_slices += count;
                    } else {
                        spill_slices += count;
                    }
                    total_ops += 1;
                });
            }
        }
        if total_slices > 0 {
            let bytes = (total_slices * MIRROR_SLICE_4K_BYTES) as u64;
            self.tier1_upload_ops.fetch_add(total_ops, Ordering::Relaxed);
            self.tier1_upload_slices.fetch_add(total_slices as u64, Ordering::Relaxed);
            self.tier1_upload_rebar_slices.fetch_add(rebar_slices as u64, Ordering::Relaxed);
            self.tier1_upload_spill_slices.fetch_add(spill_slices as u64, Ordering::Relaxed);
            self.tier1_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.direct_writes.fetch_add(total_ops, Ordering::Relaxed);
            self.direct_bytes_written.fetch_add(bytes, Ordering::Relaxed);
        }
        (total_slices, collisions)
    }

    /// Stream non-aliased (`key.0 == raw_hp`) dirty **4 KiB sub-page slices** from a single
    /// worker's disjoint `MEM_WRITE_WATCH` range under shared `self.inner.read()` ->
    /// `self.canonical_resolver.read()` with zero foreign callbacks.
    ///
    /// Returns `(slices_uploaded, collisions, aliased_raw)` where `aliased_raw` contains any
    /// aliased entries (`key.0 != raw_hp`) that the caller must stream sequentially via
    /// [`Self::sync_dirty_4k_slices_split`] after all parallel workers join.
    ///
    /// # Safety
    /// Caller must hold `WRITE_WATCH_RANGES.read()` until this function returns so no `VirtualFree`
    /// can unmap any page in `dirty_pages`, and concurrent callers must pass strictly 64 KiB-disjoint
    /// `raw_hp` sets so every non-aliased (`key.0 == raw_hp`) destination `MirrorSlot` is owned by
    /// at most one thread.
    pub unsafe fn sync_dirty_4k_batch_non_aliased(
        &self,
        dirty_pages: &[(u64, u16)],
    ) -> (usize, Vec<(PhysicalPageKey, u64, u16)>, Vec<(u64, u16)>) {
        if !self.is_enabled() || dirty_pages.is_empty() {
            return (0, Vec::new(), Vec::new());
        }
        let mut l_slices = 0u64;
        let mut l_rebar = 0u64;
        let mut l_spill = 0u64;
        let mut l_ops = 0u64;
        let mut collisions: Vec<(PhysicalPageKey, u64, u16)> = Vec::new();
        let mut aliased_raw: Vec<(u64, u16)> = Vec::new();
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed || inner.pages.is_empty() {
                return (0, Vec::new(), Vec::new());
            }
            let resolver = self.canonical_resolver.read().unwrap_or_else(|p| p.into_inner());
            for &(raw_hp, mask) in dirty_pages {
                if mask == 0 || raw_hp == 0 {
                    continue;
                }
                let key = match resolver.as_ref() {
                    Some(f) => f(raw_hp),
                    None => PhysicalPageKey(raw_hp),
                };
                let Some(res) = inner.pages.get(&key) else {
                    continue;
                };
                if res.owner == PageOwnerState::VramGpuDirty && (mask & res.gpu_written_4k_mask) != 0 {
                    collisions.push((key, raw_hp, mask));
                    continue;
                }
                if key.0 != raw_hp {
                    // Aliased address class (`canonical_resolver` mapped `raw_hp` to another
                    // canonical page): return to caller for sequential post-join streaming so
                    // concurrent workers covering distinct alias VAs never race on `MirrorSlot`.
                    aliased_raw.push((raw_hp, mask));
                    continue;
                }
                let host_base = raw_hp << GUEST_PAGE_SHIFT;
                let is_rebar = res.slot.backing == MirrorBacking::Rebar;
                Self::for_each_4k_run(mask, |start_slice, count| {
                    let byte_off = start_slice * MIRROR_SLICE_4K_BYTES;
                    let byte_len = count * MIRROR_SLICE_4K_BYTES;
                    let src = (host_base + byte_off as u64) as *const u8;
                    // SAFETY: caller holds `WRITE_WATCH_RANGES.read()`, `self.inner.read()` pins
                    // all slabs, concurrent callers pass strictly 64 KiB-disjoint `raw_hp` sets,
                    // and `key.0 == raw_hp` guarantees exclusive access to this `MirrorSlot`.
                    unsafe { res.slot.ptr.write_from(byte_off, src, byte_len) };
                    l_slices += count as u64;
                    if is_rebar {
                        l_rebar += count as u64;
                    } else {
                        l_spill += count as u64;
                    }
                    l_ops += 1;
                });
            }
        }
        if l_slices > 0 {
            let bytes = l_slices * MIRROR_SLICE_4K_BYTES as u64;
            self.tier1_upload_ops.fetch_add(l_ops, Ordering::Relaxed);
            self.tier1_upload_slices.fetch_add(l_slices, Ordering::Relaxed);
            self.tier1_upload_rebar_slices.fetch_add(l_rebar, Ordering::Relaxed);
            self.tier1_upload_spill_slices.fetch_add(l_spill, Ordering::Relaxed);
            self.tier1_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.direct_writes.fetch_add(l_ops, Ordering::Relaxed);
            self.direct_bytes_written.fetch_add(bytes, Ordering::Relaxed);
        }
        (l_slices as usize, collisions, aliased_raw)
    }

    /// Resolve a single same-4-KiB CPU/GPU write collision returned by
    /// [`Self::sync_dirty_4k_slices_split`] AFTER `WRITE_WATCH_RANGES.read()` has been released
    /// and `PAGE_NOACCESS` has been disarmed on `key`:
    /// reads the latest GPU bytes via `HOST_CACHED` staging ([`Self::overlay_mirrored_reads`]),
    /// overlays the CPU-dirty 4 KiB slices via `read_host`, invokes `write_host(host_base,
    /// &merged, gpu_mask & !cpu_mask)` so pool pages update `pool.cpu_view` while private Tier 1
    /// pages flush ONLY non-colliding GPU-owned 4 KiB slices, and auto-demotes `key` to
    /// [`PageOwnerState::PinnedHost`] in a native `mem_type=3` **Spill Slab** with the merged
    /// 64 KiB bytes.
    ///
    /// Returns the number of CPU-dirty 4 KiB slices merged.
    pub fn resolve_4k_collision(
        &self,
        key: PhysicalPageKey,
        raw_hp: u64,
        cpu_mask: u16,
        read_host: &dyn Fn(u64, &mut [u8]) -> bool,
        write_host: &dyn Fn(u64, &[u8], Option<&[u8]>, u16),
    ) -> usize {
        if !self.is_enabled() || cpu_mask == 0 || raw_hp == 0 {
            return 0;
        }
        let (gpu_mask, baseline) = self.with_materialized_page_read(key, |inner| {
            inner
                .pages
                .get(&key)
                .map_or((0, None), |p| (p.gpu_written_4k_mask, p.gpu_dirty_baseline.clone()))
        });
        let mut gpu_staged = vec![0u8; GUEST_PAGE_SIZE as usize];
        if !self.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut gpu_staged) {
            return 0;
        }
        let mut merged = gpu_staged.clone();
        let host_base = raw_hp << GUEST_PAGE_SHIFT;
        let mut total_slices = 0usize;
        let mut total_ops = 0u64;
        let base_slice = baseline.as_deref().map(Vec::as_slice);
        let mut host_slice_buf = vec![0u8; GUEST_PAGE_SIZE as usize];
        Self::for_each_4k_run(cpu_mask, |start_slice, count| {
            let byte_off = start_slice * MIRROR_SLICE_4K_BYTES;
            let byte_len = count * MIRROR_SLICE_4K_BYTES;
            if read_host(
                host_base + byte_off as u64,
                &mut host_slice_buf[byte_off..byte_off + byte_len],
            ) {
                if let Some(base) = base_slice {
                    // Exact byte-level merge inside colliding 4 KiB slices: keep GPU-changed bytes
                    // (`gpu_staged[i] != base[i]`) and preserve all untouched CPU bytes from Host Shadow!
                    for i in byte_off..byte_off + byte_len {
                        if gpu_staged[i] == base[i] {
                            merged[i] = host_slice_buf[i];
                        }
                    }
                } else {
                    merged[byte_off..byte_off + byte_len]
                        .copy_from_slice(&host_slice_buf[byte_off..byte_off + byte_len]);
                }
                total_slices += count;
                total_ops += 1;
            }
        });
        let write_mask = if base_slice.is_some() {
            gpu_mask
        } else {
            gpu_mask & !cpu_mask
        };
        write_host(host_base, &gpu_staged, base_slice, write_mask);
        let _ = self.demote_to_pinned_host(key, &merged, false);
        if total_slices > 0 {
            let bytes = (total_slices * MIRROR_SLICE_4K_BYTES) as u64;
            self.tier1_upload_ops.fetch_add(total_ops, Ordering::Relaxed);
            self.tier1_upload_slices.fetch_add(total_slices as u64, Ordering::Relaxed);
            self.tier1_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.direct_writes.fetch_add(total_ops, Ordering::Relaxed);
            self.direct_bytes_written.fetch_add(bytes, Ordering::Relaxed);
        }
        total_slices
    }

    /// Stream only the dirty **4 KiB sub-page slices** identified by Tier 1 `MEM_WRITE_WATCH`
    /// (`(raw_host_page_64k, dirty_4k_mask)`) from each page's **Host Shadow** directly into the
    /// matching 4 KiB offsets of its resident **Physical Mirror Page** (or **Spill Slab**).
    ///
    /// Preserves untouched 4 KiB sibling slices (e.g. GPU UAV writes sharing the same 64 KiB page)
    /// intact. Returns the total number of 4 KiB slices uploaded.
    ///
    /// # Safety
    /// Every `(raw_hp, mask)` entry whose canonical page is currently resident must refer to a
    /// committed, readable and writable 64 KiB host page at `raw_hp << 16`.
    pub unsafe fn sync_dirty_4k_slices(&self, dirty_pages: &[(u64, u16)]) -> usize {
        let (mut total_slices, collisions) = unsafe { self.sync_dirty_4k_slices_split(dirty_pages) };
        for (key, raw_hp, cpu_mask) in collisions {
            total_slices += self.resolve_4k_collision(
                key,
                raw_hp,
                cpu_mask,
                &|addr, dst| {
                    // SAFETY: caller guarantees `raw_hp << 16` is committed and readable.
                    unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len()) };
                    true
                },
                &|addr, src, baseline, mask| {
                    Self::for_each_diff_run(src, baseline, mask, |off, bytes| {
                        // SAFETY: caller guarantees `raw_hp << 16` is committed and writable.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (addr as usize + off) as *mut u8, bytes.len()) };
                    });
                },
            );
        }
        total_slices
    }

    /// Safe slice-backed variant of [`Self::sync_dirty_4k_slices`] for a single 64 KiB page:
    /// uploads only the 4 KiB slices indicated by `dirty_mask` from `page_bytes` into the
    /// resident slot of `raw_host_page`. Returns the number of 4 KiB slices written.
    pub fn sync_dirty_4k_slices_from_slice(
        &self,
        raw_host_page: u64,
        page_bytes: &[u8],
        dirty_mask: u16,
    ) -> usize {
        if !self.is_enabled() || dirty_mask == 0 || page_bytes.len() != GUEST_PAGE_SIZE as usize {
            return 0;
        }
        let mut total_slices = 0usize;
        let mut total_ops = 0u64;
        let mut collided = false;
        let key = self.canonical_key(raw_host_page);
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return 0;
            }
            let Some(res) = inner.pages.get(&key) else {
                return 0;
            };
            if res.owner == PageOwnerState::VramGpuDirty && (dirty_mask & res.gpu_written_4k_mask) != 0 {
                collided = true;
            } else {
                Self::for_each_4k_run(dirty_mask, |start_slice, count| {
                    let byte_off = start_slice * MIRROR_SLICE_4K_BYTES;
                    let byte_len = count * MIRROR_SLICE_4K_BYTES;
                    // SAFETY: `page_bytes.len() == GUEST_PAGE_SIZE` and `byte_off + byte_len <= GUEST_PAGE_SIZE`.
                    unsafe { res.slot.ptr.write_from(byte_off, page_bytes.as_ptr().add(byte_off), byte_len) };
                    total_slices += count;
                    total_ops += 1;
                });
            }
        }
        if collided {
            let mut merged = vec![0u8; GUEST_PAGE_SIZE as usize];
            if self.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut merged) {
                Self::for_each_4k_run(dirty_mask, |start_slice, count| {
                    let byte_off = start_slice * MIRROR_SLICE_4K_BYTES;
                    let byte_len = count * MIRROR_SLICE_4K_BYTES;
                    merged[byte_off..byte_off + byte_len]
                        .copy_from_slice(&page_bytes[byte_off..byte_off + byte_len]);
                    total_slices += count;
                    total_ops += 1;
                });
                let _ = self.demote_to_pinned_host(key, &merged, false);
            }
        }
        if total_slices > 0 {
            let bytes = (total_slices * MIRROR_SLICE_4K_BYTES) as u64;
            self.tier1_upload_ops.fetch_add(total_ops, Ordering::Relaxed);
            self.tier1_upload_slices.fetch_add(total_slices as u64, Ordering::Relaxed);
            self.tier1_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.direct_writes.fetch_add(total_ops, Ordering::Relaxed);
            self.direct_bytes_written.fetch_add(bytes, Ordering::Relaxed);
        }
        total_slices
    }

    /// Refresh resident **Physical Mirror Page**s (and **Spill Slab**s) for Tier 2 zero-fault
    /// dirty canonical 64 KiB physical pages (DirectStorage `physical_page_write`, `XgCopy`,
    /// `CpuCopyAtExecute`, BVH host writes), streaming 64 KiB from each page's permanently
    /// `PAGE_READWRITE` whole-pool `cpu_view` (or **Host Shadow**) into its shared VRAM slot.
    ///
    /// Returns the number of resident 64 KiB pages refreshed.
    ///
    /// # Safety
    /// Every canonical 64 KiB host page number `hp` in `canonical_host_pages` whose key is
    /// resident must remain mapped and readable for 64 KiB at `hp << 16` for the duration of this
    /// call (guaranteed when invoked inside `mirror_sync::with_tier2_dirty_pages`).
    pub unsafe fn sync_tier2_dirty_pages(&self, canonical_host_pages: &[u64]) -> usize {
        if !self.is_enabled() || canonical_host_pages.is_empty() {
            return 0;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return 0;
        }
        let mut refreshed = 0usize;
        for &hp in canonical_host_pages {
            if hp == 0 {
                continue;
            }
            let key = self.canonical_key(hp);
            let Some(res) = inner.pages.get(&key) else {
                continue;
            };
            if res.owner == PageOwnerState::VramGpuDirty {
                self.gpu_dirty_host_sync_skips.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            // Always copy from the canonical page's permanently `PAGE_READWRITE` `cpu_view` / Host Shadow.
            let src = (key.0 << GUEST_PAGE_SHIFT) as *const u8;
            // SAFETY: caller guarantees canonical `cpu_view` / Host Shadow page is mapped RW for 64 KiB.
            unsafe { res.slot.ptr.write_from(0, src, GUEST_PAGE_SIZE as usize) };
            refreshed += 1;
        }
        if refreshed > 0 {
            let bytes = refreshed as u64 * GUEST_PAGE_SIZE;
            self.tier2_upload_ops.fetch_add(refreshed as u64, Ordering::Relaxed);
            self.tier2_upload_pages.fetch_add(refreshed as u64, Ordering::Relaxed);
            self.tier2_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.direct_writes.fetch_add(refreshed as u64, Ordering::Relaxed);
            self.direct_bytes_written.fetch_add(bytes, Ordering::Relaxed);
        }
        refreshed
    }

    /// Safe slice-backed variant of [`Self::sync_tier2_dirty_pages`] for a single 64 KiB canonical page.
    pub fn sync_tier2_dirty_page_from_slice(&self, key: PhysicalPageKey, data_64k: &[u8]) -> bool {
        if !self.is_enabled() || data_64k.len() != GUEST_PAGE_SIZE as usize {
            return false;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return false;
        }
        let Some(res) = inner.pages.get(&key) else {
            return false;
        };
        if res.owner == PageOwnerState::VramGpuDirty {
            self.gpu_dirty_host_sync_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // SAFETY: `data_64k.len() == GUEST_PAGE_SIZE`.
        unsafe { res.slot.ptr.write_from(0, data_64k.as_ptr(), GUEST_PAGE_SIZE as usize) };
        self.tier2_upload_ops.fetch_add(1, Ordering::Relaxed);
        self.tier2_upload_pages.fetch_add(1, Ordering::Relaxed);
        self.tier2_upload_bytes.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        true
    }

    /// Most recent submission epoch confirmed completed on the GPU via [`Self::on_slot_complete`],
    /// [`Self::mark_completed_epoch`], or timeline semaphore completion.
    pub fn completed_epoch(&self) -> u64 {
        self.completed_epoch.load(Ordering::Acquire)
    }

    /// Explicitly advance the confirmed GPU-completed submission epoch (clamped to `submit_epoch`)
    /// so retired **Spill Slab** readbacks can use the zero-submit fast path.
    pub fn mark_completed_epoch(&self, epoch: u64) {
        if !self.is_bvh_enabled() || epoch == 0 {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return;
        }
        let clamped = epoch.min(inner.submit_epoch);
        if clamped > inner.completed_epoch {
            inner.completed_epoch = clamped;
            self.completed_epoch.fetch_max(clamped, Ordering::AcqRel);
            while inner.epoch_to_timeline.front().is_some_and(|&(ep, _)| ep <= clamped) {
                inner.epoch_to_timeline.pop_front();
            }
        }
    }

    /// Drain canonical 64 KiB page IDs newly promoted into ReBAR since the last drain so the
    /// frontend can arm Tier 3 `PAGE_READONLY` tracking across their title section aliases.
    pub fn take_newly_promoted_rebar_pages(&self) -> Vec<u64> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.newly_promoted_rebar.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut inner.newly_promoted_rebar)
    }

    /// Drain canonical 64 KiB page IDs newly demoted (or re-bound) into `PinnedHost` **Spill Slab**s
    /// since the last drain so pool pages enter unconditional zero-fault `tier3_hot_slots` sync.
    pub fn take_newly_demoted_pages(&self) -> Vec<u64> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.newly_demoted_pinned.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut inner.newly_demoted_pinned)
    }

    /// Drain canonical 64 KiB page IDs whose `VramGpuDirty` state was cleared by an explicit host
    /// overwrite (`mirror_host_range`) so any `PAGE_NOACCESS` title alias can be disarmed cleanly.
    pub fn take_newly_cleared_gpu_dirty_pages(&self) -> Vec<u64> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.newly_cleared_gpu_dirty.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut inner.newly_cleared_gpu_dirty)
    }

    /// Stream 64 KiB from permanently `PAGE_READWRITE` `pool.cpu_view` (`canon_hp << 16`) into
    /// the resident **Physical Mirror Page** for Tier 3 strict re-arm / hot-writer sync.
    ///
    /// # Safety
    /// `canon_hp << 16` must be a committed, readable 64 KiB `pool.cpu_view` page for the
    /// duration of this call (guaranteed inside `mirror_sync::sync_tier3_and_rearm`).
    pub unsafe fn sync_tier3_page(&self, canon_hp: u64) -> bool {
        if !self.is_enabled() || canon_hp == 0 {
            return false;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return false;
        }
        let Some(res) = inner.pages.get(&PhysicalPageKey(canon_hp)) else {
            return false;
        };
        let src = (canon_hp << GUEST_PAGE_SHIFT) as *const u8;
        if res.owner == PageOwnerState::VramGpuDirty {
            // Only the GPU-written slices are stale in **Host Shadow**: upload the CPU-owned
            // slices so title writes there (an RW hot page is never fault-tracked) keep reaching
            // the GPU while the page awaits readback, exactly like Tier 1 disjoint slices. Slices
            // under an in-flight baseline are still uploaded: the baseline range is conservative,
            // and once committed those slices join `gpu_written_4k_mask`, so skipping them here
            // would strand CPU writes (live skinned vertices) on the GPU until readback.
            let cpu_mask = !res.gpu_written_4k_mask;
            if cpu_mask == 0 {
                self.gpu_dirty_host_sync_skips.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let mut bytes = 0u64;
            Self::for_each_4k_run(cpu_mask, |start, count| {
                let off = start * MIRROR_SLICE_4K_BYTES;
                let len = count * MIRROR_SLICE_4K_BYTES;
                // SAFETY: as below; `off + len <= GUEST_PAGE_SIZE`.
                unsafe { res.slot.ptr.write_from(off, src.add(off), len) };
                bytes += len as u64;
            });
            self.tier3_upload_ops.fetch_add(1, Ordering::Relaxed);
            self.tier3_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.direct_writes.fetch_add(1, Ordering::Relaxed);
            self.direct_bytes_written.fetch_add(bytes, Ordering::Relaxed);
            return true;
        }
        // SAFETY: caller guarantees `canon_hp << 16` is a mapped RW 64 KiB `pool.cpu_view` page.
        unsafe { res.slot.ptr.write_from(0, src, GUEST_PAGE_SIZE as usize) };
        self.tier3_upload_ops.fetch_add(1, Ordering::Relaxed);
        self.tier3_upload_pages.fetch_add(1, Ordering::Relaxed);
        self.tier3_upload_bytes.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        true
    }

    /// Compute the 16-bit 4 KiB sub-page slice mask touched within page `page_idx` by byte range
    /// `[range_start .. range_end)` (inclusive end `range_end_incl`).
    #[inline]
    fn slice_mask_for_page(page_idx: u64, range_start: u64, range_end_incl: u64) -> u16 {
        let p_start = page_idx << GUEST_PAGE_SHIFT;
        let p_end_incl = p_start + GUEST_PAGE_SIZE - 1;
        let lo = range_start.max(p_start) - p_start;
        let hi = range_end_incl.min(p_end_incl) - p_start;
        let first_s = (lo >> 12) as u32;
        let last_s = (hi >> 12) as u32;
        let mut mask = 0u16;
        for s in first_s..=last_s.min(15) {
            mask |= 1u16 << s;
        }
        mask
    }

    /// Clear [`PageOwnerState::VramGpuDirty`] back to [`PageOwnerState::VramClean`] when the host
    /// is about to overwrite the entire 64 KiB physical page (e.g. full-page DirectStorage stream
    /// overwrite into a recycled physical pool page) so the subsequent Tier 2 upload is not skipped.
    pub fn clear_gpu_dirty_for_full_overwrite(&self, key: PhysicalPageKey) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return false;
        }
        let is_pinned = inner.pinned_host_pages.contains(&key);
        let mut old_base = None;
        let mut cleared = false;
        if let Some(res) = inner.pages.get_mut(&key)
            && res.owner == PageOwnerState::VramGpuDirty
        {
            res.owner = if res.slot.backing == MirrorBacking::Spill {
                if is_pinned {
                    PageOwnerState::PinnedHost
                } else {
                    PageOwnerState::HostClean
                }
            } else {
                PageOwnerState::VramClean
            };
            res.gpu_written_4k_mask = 0;
            old_base = res.take_settled_baseline();
            cleared = true;
        }
        if cleared {
            Self::recycle_baseline_locked(&mut inner, old_base);
            inner.gpu_dirty_count = inner.gpu_dirty_count.saturating_sub(1);
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
            return true;
        }
        false
    }

    /// Capture exact pre-write 64 KiB baselines for every resident page in `writes`, strictly
    /// BEFORE the recording that writes them is submitted to `graphics_queue`.
    ///
    /// Each page is snapshotted by a queue-ordered `vkCmdCopyBuffer` (slot -> `HOST_CACHED`
    /// baseline staging) submitted immediately, without waiting: the copy executes after every
    /// earlier GPU write to the slot and before the frame that follows, for both ReBAR and Spill
    /// slots. The staged bytes are applied to `gpu_dirty_baseline` FIFO once the batch fence
    /// signals ([`Self::materialize_baselines`]); readers that diff against a baseline first
    /// materialize every batch their committed GPU writes depend on.
    ///
    /// Already-protected slices (`gpu_written_4k_mask | baseline_captured_mask`) are never
    /// recaptured, preserving the earliest pre-GPU-write baseline across consecutive GPU writes
    /// until readback clears `VramGpuDirty`.
    pub fn capture_gpu_write_baselines(&self, writes: &[(PhysicalPageKey, u16)]) {
        if !self.is_enabled() || writes.is_empty() || self.device_lost.load(Ordering::Acquire) {
            return;
        }
        let Some(rb) = self.readback.as_ref() else {
            return;
        };
        // Pin retired slots until the copies are submitted: once queued, a slot retired at
        // `submit_epoch` is only recycled after epoch `submit_epoch + 1`, which follows the batch.
        self.active_sync_readbacks.fetch_add(1, Ordering::AcqRel);
        let _rb_guard = SyncReadbackGuard(&self.active_sync_readbacks);
        let ring = rb.baselines.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        let Some(mut ring) = self.drain_baseline_batches(rb, ring, 0) else {
            return;
        };

        // (key, incarnation, fresh slices, captured bits this call added, slot)
        let mut items: Vec<(PhysicalPageKey, u64, u16, u16, MirrorSlot)> = Vec::new();
        let target_epoch = {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed || inner.pages.is_empty() {
                return;
            }
            let sparse_mode = inner.sparse_tracking;
            // One snapshot per page: union the slice masks of repeated keys (several UAV ranges on
            // one page) so a frame never spends more than one ring entry per page.
            let mut merged: Vec<(PhysicalPageKey, u16)> = Vec::with_capacity(writes.len());
            let mut index: HashMap<PhysicalPageKey, usize> = HashMap::with_capacity(writes.len());
            for &(key, mask) in writes {
                if mask == 0 || key.0 == 0 {
                    continue;
                }
                match index.get(&key) {
                    Some(&i) => merged[i].1 |= mask,
                    None => {
                        index.insert(key, merged.len());
                        merged.push((key, mask));
                    }
                }
            }
            for (key, mask) in merged {
                let Some(res) = inner.pages.get_mut(&key) else {
                    continue;
                };
                if !sparse_mode
                    && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
                {
                    continue;
                }
                let has_base = res.gpu_dirty_baseline.is_some() || res.baseline_pending > 0;
                let fresh = if has_base {
                    mask & !(res.gpu_written_4k_mask | res.baseline_captured_mask)
                } else {
                    0xFFFF
                };
                if fresh == 0 {
                    continue;
                }
                let added = mask & !res.baseline_captured_mask;
                res.baseline_captured_mask |= mask;
                res.baseline_inflight_mask |= mask;
                res.baseline_pending = res.baseline_pending.saturating_add(1);
                items.push((key, res.incarnation, fresh, added, res.slot));
            }
            inner.submit_epoch.saturating_add(1)
        };
        if items.is_empty() {
            return;
        }

        let d = &self.device;
        let mut submitted = 0usize;
        for chunk in items.chunks(BASELINE_BATCH_PAGES) {
            if ring.free.is_empty() {
                // All batches in flight: wait for the oldest (normally an earlier frame's).
                self.baseline_ring_stalls.fetch_add(1, Ordering::Relaxed);
                match self.wait_for_free_baseline_batch(rb, ring) {
                    Some(g) => ring = g,
                    // Destroyed meanwhile: the pages (and their pending counts) are gone.
                    None => return,
                }
            }
            let Some(idx) = ring.free.pop() else {
                break;
            };
            let staging = ring.buffer;
            let batch = &mut ring.batches[idx];
            let (cmd, fence) = (batch.cmd, batch.fence);
            // SAFETY: `idx` came from `ring.free`, so `cmd` / `fence` are idle and no thread is
            // waiting on `fence` (`drain_baseline_batches` frees a batch only after its last
            // waiter); `ring` serializes their use.
            let recorded = unsafe {
                d.reset_fences(&[fence]).is_ok()
                    && d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).is_ok()
                    && d.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .is_ok()
            };
            if !recorded {
                ring.free.push(idx);
                break;
            }
            emit_readback_pre_barrier(d, cmd);
            for (i, &(_, _, _, _, slot)) in chunk.iter().enumerate() {
                let region = [vk::BufferCopy {
                    src_offset: slot.offset,
                    dst_offset: ((idx * BASELINE_BATCH_PAGES + i) as u64) * GUEST_PAGE_SIZE,
                    size: GUEST_PAGE_SIZE,
                }];
                // SAFETY: `SyncReadbackGuard` pins `slot.buffer`; the destination page lies inside
                // batch `idx`'s staging window; `cmd` is recording.
                unsafe { d.cmd_copy_buffer(cmd, slot.buffer, staging, &region) };
            }
            emit_baseline_post_barrier(d, cmd);
            // SAFETY: `cmd` is recording and owned under `ring`.
            if unsafe { d.end_command_buffer(cmd) }.is_err() {
                ring.free.push(idx);
                break;
            }
            let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_info)];
            let submit_res = {
                let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: `self.queue` serializes queue submission and `fence` is unsignaled.
                unsafe { d.queue_submit2(*q, &submit, fence) }
            };
            if let Err(err) = submit_res {
                if err == vk::Result::ERROR_DEVICE_LOST {
                    self.device_lost.store(true, Ordering::Release);
                }
                if !self.readback_fault_logged.swap(true, Ordering::AcqRel) {
                    eprintln!(
                        "[hamlet-vk] VramMirrorPool::capture_gpu_write_baselines: queue_submit2 failed ({err:?})"
                    );
                }
                ring.free.push(idx);
                break;
            }
            let batch = &mut ring.batches[idx];
            batch.target_epoch = target_epoch;
            batch.entries.clear();
            batch.entries.extend(chunk.iter().map(|&(key, incarnation, fresh_mask, _, _)| BaselineBatchEntry {
                key,
                incarnation,
                fresh_mask,
            }));
            ring.fifo.push_back(idx);
            submitted += chunk.len();
            self.baseline_captures.fetch_add(chunk.len() as u64, Ordering::Relaxed);
        }
        if submitted < items.len() {
            // Roll back captures that never reached the GPU so `baseline_pending` stays exact.
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            for &(key, incarnation, _, added, _) in &items[submitted..] {
                if let Some(res) = inner.pages.get_mut(&key)
                    && res.incarnation == incarnation
                {
                    res.baseline_pending = res.baseline_pending.saturating_sub(1);
                    res.baseline_captured_mask &= !added;
                    res.baseline_inflight_mask &= !added;
                }
            }
        }
    }

    /// Apply every queued baseline batch whose fence has signaled, in FIFO order, additionally
    /// waiting for batches with `target_epoch <= block_up_to_epoch` (`0` never waits).
    ///
    /// Fence waits release `ring` (a VEH readback waiting here never blocks the present thread's
    /// next capture); the waited batch stays out of `free` until its last waiter is done, so its
    /// fence is never reset or destroyed during another thread's `vkWaitForFences`. Returns `None`
    /// once the pool is destroyed.
    fn drain_baseline_batches<'a>(
        &self,
        rb: &'a ReadbackStaging,
        mut ring: MutexGuard<'a, BaselineRing>,
        block_up_to_epoch: u64,
    ) -> Option<MutexGuard<'a, BaselineRing>> {
        while let Some(&idx) = ring.fifo.front() {
            if self.device_lost.load(Ordering::Acquire) {
                break;
            }
            let (fence, target) = (ring.batches[idx].fence, ring.batches[idx].target_epoch);
            // SAFETY: `fence` belongs to a submitted batch owned under `ring`.
            match unsafe { self.device.get_fence_status(fence) } {
                Ok(true) => {}
                Ok(false) => {
                    if target > block_up_to_epoch {
                        break;
                    }
                    ring.batches[idx].waiters += 1;
                    rb.baseline_fence_waiters.fetch_add(1, Ordering::AcqRel);
                    drop(ring);
                    let signaled = self.wait_sync_readback_fence(fence, Ok(()), "materialize_baselines");
                    rb.baseline_fence_waiters.fetch_sub(1, Ordering::AcqRel);
                    ring = rb.baselines.lock().unwrap_or_else(|p| p.into_inner());
                    if self.destroyed.load(Ordering::Acquire) {
                        return None;
                    }
                    let batch = &mut ring.batches[idx];
                    batch.waiters -= 1;
                    if batch.waiters == 0 && batch.free_when_unwaited {
                        batch.free_when_unwaited = false;
                        ring.free.push(idx);
                    }
                    if !signaled {
                        break;
                    }
                    // Another thread may have applied it meanwhile: re-examine the FIFO head.
                    continue;
                }
                Err(err) => {
                    if err == vk::Result::ERROR_DEVICE_LOST {
                        self.device_lost.store(true, Ordering::Release);
                    }
                    break;
                }
            }
            ring.fifo.pop_front();
            let entries = std::mem::take(&mut ring.batches[idx].entries);
            {
                let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
                if !inner.destroyed {
                    for (i, e) in entries.iter().enumerate() {
                        let off = (idx * BASELINE_BATCH_PAGES + i) * GUEST_PAGE_SIZE as usize;
                        // SAFETY: the batch fence signaled after its `TRANSFER_WRITE -> HOST_READ`
                        // barrier, and the batch stays out of `free` (so its staging window is not
                        // reused) until it is pushed below.
                        let staged = unsafe { std::slice::from_raw_parts(ring.ptr.add(off), GUEST_PAGE_SIZE as usize) };
                        Self::apply_staged_baseline_locked(&mut inner, e, staged);
                    }
                }
            }
            let mut entries = entries;
            entries.clear();
            let batch = &mut ring.batches[idx];
            batch.entries = entries;
            if batch.waiters > 0 {
                batch.free_when_unwaited = true;
            } else {
                ring.free.push(idx);
            }
        }
        Some(ring)
    }

    /// Block until `ring.free` is non-empty (oldest batches first). Returns `None` once the pool
    /// is destroyed; on device loss returns with `free` possibly still empty.
    fn wait_for_free_baseline_batch<'a>(
        &self,
        rb: &'a ReadbackStaging,
        mut ring: MutexGuard<'a, BaselineRing>,
    ) -> Option<MutexGuard<'a, BaselineRing>> {
        while ring.free.is_empty() && !self.device_lost.load(Ordering::Acquire) {
            match ring.fifo.front().map(|&i| ring.batches[i].target_epoch) {
                Some(oldest) => ring = self.drain_baseline_batches(rb, ring, oldest)?,
                None => {
                    // Every applied batch is still pinned by a fence waiter that is about to
                    // release it (its fence has signaled).
                    drop(ring);
                    std::thread::yield_now();
                    ring = rb.baselines.lock().unwrap_or_else(|p| p.into_inner());
                    if self.destroyed.load(Ordering::Acquire) {
                        return None;
                    }
                }
            }
        }
        Some(ring)
    }

    fn apply_staged_baseline_locked(inner: &mut VramMirrorInner, e: &BaselineBatchEntry, staged: &[u8]) {
        let need_alloc = match inner.pages.get(&e.key) {
            Some(res) if res.incarnation == e.incarnation => {
                res.gpu_dirty_baseline.is_none() && res.baseline_captured_mask != 0
            }
            _ => return,
        };
        let new_buf = need_alloc.then(|| Self::alloc_baseline_buf_locked(inner));
        let Some(res) = inner.pages.get_mut(&e.key) else {
            return;
        };
        res.baseline_pending = res.baseline_pending.saturating_sub(1);
        if let Some(mut buf) = new_buf {
            buf.copy_from_slice(staged);
            res.gpu_dirty_baseline = Some(Arc::new(buf));
            return;
        }
        // Slices whose capture was invalidated meanwhile (readback refresh, CPU overwrite) keep
        // their newer baseline bytes.
        let live = e.fresh_mask & res.baseline_captured_mask;
        if live != 0
            && let Some(base_arc) = res.gpu_dirty_baseline.as_mut()
        {
            let base = Arc::make_mut(base_arc);
            Self::for_each_4k_run(live, |start, count| {
                let off = start * MIRROR_SLICE_4K_BYTES;
                let len = count * MIRROR_SLICE_4K_BYTES;
                base[off..off + len].copy_from_slice(&staged[off..off + len]);
            });
        }
    }

    /// Apply queued baseline batches, waiting for every batch the GPU writes of epochs
    /// `<= up_to_epoch` depend on.
    fn materialize_baselines(&self, up_to_epoch: u64) {
        let Some(rb) = self.readback.as_ref() else {
            return;
        };
        let ring = rb.baselines.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        let _ = self.drain_baseline_batches(rb, ring, up_to_epoch);
    }

    /// Epoch to materialize baseline batches through before `key`'s baseline is complete, if any
    /// queued batch may still cover it (`done_through` = epoch already materialized).
    fn baseline_materialize_need(inner: &VramMirrorInner, key: PhysicalPageKey, done_through: u64) -> Option<u64> {
        if inner.destroyed {
            return None;
        }
        inner
            .pages
            .get(&key)
            .filter(|res| res.baseline_pending > 0 && res.producing_epoch > done_through)
            .map(|res| res.producing_epoch)
    }

    /// Run `f` under `inner.write()` once every queued baseline batch covering `key`'s committed
    /// GPU writes (`target_epoch <= producing_epoch`) has been applied, so baseline snapshots taken
    /// by `f` are complete. Never call while holding `inner` or `readback.baselines`.
    fn with_materialized_page<R>(&self, key: PhysicalPageKey, f: impl FnOnce(&mut VramMirrorInner) -> R) -> R {
        let mut done_through = 0u64;
        loop {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            let Some(ep) = Self::baseline_materialize_need(&inner, key, done_through) else {
                return f(&mut inner);
            };
            drop(inner);
            self.materialize_baselines(ep);
            done_through = ep;
        }
    }

    /// [`Self::with_materialized_page`] for read-only snapshots (`inner.read()`).
    fn with_materialized_page_read<R>(&self, key: PhysicalPageKey, f: impl FnOnce(&VramMirrorInner) -> R) -> R {
        let mut done_through = 0u64;
        loop {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            let Some(ep) = Self::baseline_materialize_need(&inner, key, done_through) else {
                return f(&inner);
            };
            drop(inner);
            self.materialize_baselines(ep);
            done_through = ep;
        }
    }

    /// Clone `key`'s baseline after materializing its queued batches (see
    /// [`Self::with_materialized_page`]).
    fn materialized_baseline(&self, key: PhysicalPageKey) -> Option<Arc<Vec<u8>>> {
        self.with_materialized_page_read(key, |inner| {
            inner.pages.get(&key).and_then(|res| res.gpu_dirty_baseline.clone())
        })
    }

    /// Convenience single-page wrapper around [`Self::capture_gpu_write_baselines`].
    pub fn capture_gpu_write_baseline(&self, key: PhysicalPageKey, mask_4k: u16) {
        self.capture_gpu_write_baselines(&[(key, mask_4k)]);
    }

    /// Release any uncommitted pre-submit baselines (e.g. if `vkQueueSubmit2` failed with OOM
    /// and the frame was dropped before marking pages `VramGpuDirty`).
    pub(crate) fn discard_uncommitted_gpu_write_baselines(&self, writes: &[(PhysicalPageKey, u16)]) {
        if !self.is_enabled() || writes.is_empty() {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return;
        }
        for &(key, mask) in writes {
            let mut old_base = None;
            if let Some(res) = inner.pages.get_mut(&key) {
                res.baseline_inflight_mask &= !mask;
                if res.owner != PageOwnerState::VramGpuDirty {
                    old_base = res.take_settled_baseline();
                }
            }
            Self::recycle_baseline_locked(&mut inner, old_base);
        }
    }

    /// Last GPU submission epoch recorded via [`Self::on_submit`] (strictly updated under the
    /// `graphics_queue` lock immediately after `vkQueueSubmit2`).
    pub fn submitted_epoch(&self) -> u64 {
        self.submitted_epoch.load(Ordering::Acquire)
    }

    /// Claim an already-submitted GPU buffer write on canonical 64 KiB physical page `key` covering
    /// 4 KiB slices `mask_4k` (`0xFFFF` for whole-page / unknown sub-page extent).
    ///
    /// Transitions a resident ReBAR page (or any resident Spill Slab page in sparse VA mode) to
    /// [`PageOwnerState::VramGpuDirty`] and stamps `producing_epoch = inner.submit_epoch` (the
    /// latest epoch already submitted to `graphics_queue`). Returns `true` if the page is now in
    /// `VramGpuDirty` state (so the caller should arm `PAGE_NOACCESS` on title aliases).
    ///
    /// Epoch invariant: callers invoke this AFTER submitting the producing GPU command buffer
    /// (and calling [`Self::on_submit`] for presenter frames). Pre-submit callers must use
    /// [`Self::mark_gpu_write_4k_slices_unsubmitted`] so synchronous readbacks never clear a
    /// future epoch that has not yet been submitted to `graphics_queue`.
    pub fn mark_gpu_write_4k_slices(&self, key: PhysicalPageKey, mask_4k: u16) -> bool {
        self.mark_gpu_write_4k_slices_inner(key, mask_4k, false)
    }

    /// Like [`Self::mark_gpu_write_4k_slices`], for an unsubmitted in-progress recording whose
    /// command buffer has NOT yet been submitted to `graphics_queue`: stamps
    /// `producing_epoch = inner.submit_epoch + 1` (`> submitted_epoch`) so any concurrent
    /// [`Self::readback_vram_gpu_dirty_page_with_copy`] running before `on_submit` preserves
    /// `VramGpuDirty` and `gpu_written_4k_mask` until the producing submission actually lands.
    pub fn mark_gpu_write_4k_slices_unsubmitted(&self, key: PhysicalPageKey, mask_4k: u16) -> bool {
        self.mark_gpu_write_4k_slices_inner(key, mask_4k, true)
    }

    fn mark_gpu_write_4k_slices_inner(&self, key: PhysicalPageKey, mask_4k: u16, unsubmitted: bool) -> bool {
        if !self.is_enabled() || mask_4k == 0 {
            return false;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return false;
        }
        let ep = if unsubmitted {
            inner.submit_epoch.saturating_add(1)
        } else {
            inner.submit_epoch
        };
        let sparse_mode = inner.sparse_tracking;
        let became_dirty = {
            let Some(res) = inner.pages.get_mut(&key) else {
                return false;
            };
            // Marking the write commits any capture taken for it (`gpu_written_4k_mask` now
            // protects those slices), exactly like `commit_submitted_gpu_writes`.
            res.baseline_inflight_mask &= !mask_4k;
            if !sparse_mode
                && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
            {
                return false;
            }
            let newly = res.owner != PageOwnerState::VramGpuDirty;
            res.owner = PageOwnerState::VramGpuDirty;
            res.gpu_written_4k_mask |= mask_4k;
            res.producing_epoch = res.producing_epoch.max(ep);
            res.clock_ref = true;
            newly
        };
        if became_dirty {
            inner.gpu_dirty_count += 1;
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        }
        true
    }

    /// Read-only resolution of resident pages overlapping `[host_va .. host_va + len)` that would
    /// be marked `VramGpuDirty`, without mutating owner state yet (used by `VkPresenter` during
    /// command recording so writes are committed strictly after `vkQueueSubmit2` + `on_submit`).
    pub(crate) fn resolve_gpu_write_range(&self, host_va: u64, len: u64) -> Vec<(PhysicalPageKey, u16)> {
        if !self.is_enabled() || host_va < 0x10000 || len == 0 {
            return Vec::new();
        }
        let end_incl = host_va.saturating_add(len - 1);
        let first_hp = host_va >> GUEST_PAGE_SHIFT;
        let last_hp = end_incl >> GUEST_PAGE_SHIFT;
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return Vec::new();
        }
        let sparse_mode = inner.sparse_tracking;
        let mut out = Vec::new();
        for hp in first_hp..=last_hp {
            let key = self.canonical_key(hp);
            let Some(res) = inner.pages.get(&key) else {
                continue;
            };
            if !sparse_mode
                && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
            {
                continue;
            }
            let mask = Self::slice_mask_for_page(hp, host_va, end_incl);
            out.push((key, mask));
        }
        out
    }

    /// Read-only resolution of resident pages overlapping guest VA `[guest_va .. guest_va + len)`
    /// via `guest_to_phys` (used by `VkPresenter` during command recording so writes commit
    /// strictly after `vkQueueSubmit2` + `on_submit` while capturing exact mid-frame remap identity).
    pub(crate) fn resolve_gpu_write_guest_range(&self, guest_va: u64, len: u64) -> Vec<(PhysicalPageKey, u16)> {
        if !self.is_enabled() || len == 0 {
            return Vec::new();
        }
        let end_incl = guest_va.saturating_add(len - 1);
        let first_gp = guest_va >> GUEST_PAGE_SHIFT;
        let last_gp = (end_incl >> GUEST_PAGE_SHIFT).min(TABLE_PAGES as u64 - 1);
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.guest_to_phys.is_empty() {
            return Vec::new();
        }
        let sparse_mode = inner.sparse_tracking;
        let mut out = Vec::new();
        for gp_u64 in first_gp..=last_gp {
            let gp = gp_u64 as u32;
            let Some(&key) = inner.guest_to_phys.get(&gp) else {
                continue;
            };
            let Some(res) = inner.pages.get(&key) else {
                continue;
            };
            if !sparse_mode
                && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
            {
                continue;
            }
            let mask = Self::slice_mask_for_page(gp_u64, guest_va, end_incl);
            out.push((key, mask));
        }
        out
    }

    /// Commit a batch of `(PhysicalPageKey, mask_4k)` GPU writes recorded for a command buffer
    /// that was just submitted to `graphics_queue`, stamping `producing_epoch = inner.submit_epoch`.
    /// Returns deduplicated `(canonical_hp, gpu_written_4k_mask)` entries for `PAGE_NOACCESS` arming.
    pub(crate) fn commit_submitted_gpu_writes(&self, writes: &[(PhysicalPageKey, u16)]) -> Vec<(u64, u16)> {
        if !self.is_enabled() || writes.is_empty() {
            return Vec::new();
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return Vec::new();
        }
        let ep = inner.submit_epoch;
        let sparse_mode = inner.sparse_tracking;
        let mut dirty_pages: Vec<(u64, u16)> = Vec::new();
        let mut newly_dirty = 0u64;
        for &(key, mask) in writes {
            if mask == 0 {
                continue;
            }
            let Some(res) = inner.pages.get_mut(&key) else {
                continue;
            };
            res.baseline_inflight_mask &= !mask;
            if !sparse_mode
                && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
            {
                continue;
            }
            if res.owner != PageOwnerState::VramGpuDirty {
                newly_dirty += 1;
            }
            res.owner = PageOwnerState::VramGpuDirty;
            res.gpu_written_4k_mask |= mask;
            res.producing_epoch = res.producing_epoch.max(ep);
            res.clock_ref = true;
            if let Some(existing) = dirty_pages.iter_mut().find(|(k, _)| *k == key.0) {
                existing.1 |= res.gpu_written_4k_mask;
            } else {
                dirty_pages.push((key.0, res.gpu_written_4k_mask));
            }
        }
        if newly_dirty > 0 {
            inner.gpu_dirty_count += newly_dirty;
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        }
        dirty_pages
    }

    /// Mark every resident ReBAR page (or any resident Spill Slab page in sparse VA mode)
    /// overlapping host byte range `[host_va .. host_va + len)` as [`PageOwnerState::VramGpuDirty`]
    /// with exact 4 KiB slice masks for an already-submitted GPU command buffer
    /// (`producing_epoch = inner.submit_epoch`). Returns the canonical 64 KiB page IDs that are
    /// now `VramGpuDirty` so title aliases can be protected with `PAGE_NOACCESS`.
    pub fn mark_gpu_write_range(&self, host_va: u64, len: u64) -> Vec<(u64, u16)> {
        if !self.is_enabled() || host_va < 0x10000 || len == 0 {
            return Vec::new();
        }
        let end_incl = host_va.saturating_add(len - 1);
        let first_hp = host_va >> GUEST_PAGE_SHIFT;
        let last_hp = end_incl >> GUEST_PAGE_SHIFT;
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return Vec::new();
        }
        let ep = inner.submit_epoch;
        let sparse_mode = inner.sparse_tracking;
        let mut dirty_pages = Vec::new();
        let mut newly_dirty = 0u64;
        for hp in first_hp..=last_hp {
            let key = self.canonical_key(hp);
            let Some(res) = inner.pages.get_mut(&key) else {
                continue;
            };
            if !sparse_mode
                && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
            {
                continue;
            }
            let mask = Self::slice_mask_for_page(hp, host_va, end_incl);
            if res.owner != PageOwnerState::VramGpuDirty {
                newly_dirty += 1;
            }
            res.owner = PageOwnerState::VramGpuDirty;
            res.gpu_written_4k_mask |= mask;
            res.producing_epoch = res.producing_epoch.max(ep);
            res.clock_ref = true;
            dirty_pages.push((key.0, res.gpu_written_4k_mask));
        }
        if newly_dirty > 0 {
            inner.gpu_dirty_count += newly_dirty;
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        }
        dirty_pages
    }

    /// Mark every resident ReBAR page (or any resident Spill Slab page in sparse VA mode)
    /// overlapping guest VA range `[guest_va .. guest_va + len)` as [`PageOwnerState::VramGpuDirty`]
    /// via `guest_to_phys` for an already-submitted GPU command buffer
    /// (`producing_epoch = inner.submit_epoch`). Returns `(canonical_hp, gpu_4k_mask)`.
    pub fn mark_gpu_write_guest_range(&self, guest_va: u64, len: u64) -> Vec<(u64, u16)> {
        if !self.is_enabled() || len == 0 {
            return Vec::new();
        }
        let end_incl = guest_va.saturating_add(len - 1);
        let first_gp = guest_va >> GUEST_PAGE_SHIFT;
        let last_gp = (end_incl >> GUEST_PAGE_SHIFT).min(TABLE_PAGES as u64 - 1);
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.guest_to_phys.is_empty() {
            return Vec::new();
        }
        let ep = inner.submit_epoch;
        let sparse_mode = inner.sparse_tracking;
        let mut dirty_pages: Vec<(u64, u16)> = Vec::new();
        let mut newly_dirty = 0u64;
        for gp_u64 in first_gp..=last_gp {
            let gp = gp_u64 as u32;
            let Some(&key) = inner.guest_to_phys.get(&gp) else {
                continue;
            };
            let Some(res) = inner.pages.get_mut(&key) else {
                continue;
            };
            if !sparse_mode
                && (res.slot.backing != MirrorBacking::Rebar || res.owner == PageOwnerState::PinnedHost)
            {
                continue;
            }
            let mask = Self::slice_mask_for_page(gp_u64, guest_va, end_incl);
            if res.owner != PageOwnerState::VramGpuDirty {
                newly_dirty += 1;
            }
            res.owner = PageOwnerState::VramGpuDirty;
            res.gpu_written_4k_mask |= mask;
            res.producing_epoch = res.producing_epoch.max(ep);
            res.clock_ref = true;
            if let Some(existing) = dirty_pages.iter_mut().find(|(k, _)| *k == key.0) {
                existing.1 |= res.gpu_written_4k_mask;
            } else {
                dirty_pages.push((key.0, res.gpu_written_4k_mask));
            }
        }
        if newly_dirty > 0 {
            inner.gpu_dirty_count += newly_dirty;
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        }
        dirty_pages
    }

    /// Auto-demote canonical physical page `key` to [`PageOwnerState::PinnedHost`] backed by a
    /// native Vulkan `HOST_CACHED` (`mem_type=3`) **Spill Slab** initialized with `page_data`
    /// (`64 KiB`), recording `key` in `pinned_host_pages` so it is never re-promoted to ReBAR
    /// and queueing `(guest_page, spill_bda)` updates for the next frame's `VkPageTable` batch.
    pub fn demote_to_pinned_host(
        &self,
        key: PhysicalPageKey,
        page_data: &[u8],
        from_ping_pong: bool,
    ) -> Option<Vec<(u32, u64)>> {
        if !self.is_enabled() || page_data.len() != GUEST_PAGE_SIZE as usize {
            return None;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        let new_slot = self.alloc_spill_slot(&mut inner)?;
        // SAFETY: `page_data.len() == GUEST_PAGE_SIZE` and `new_slot` covers 64 KiB.
        unsafe { new_slot.ptr.write_from(0, page_data.as_ptr(), GUEST_PAGE_SIZE as usize) };

        let mut new_page = ResidentPage::new_spill(new_slot, PageOwnerState::PinnedHost, Vec::new());
        let aliases: Vec<u32> = if let Some(mut old) = Self::remove_page_locked(&mut inner, &key) {
            let unused_base = old.carry_baseline_capture_into(&mut new_page);
            Self::recycle_baseline_locked(&mut inner, unused_base);
            Self::retire_slot_locked(&mut inner, old.slot, CROSS_THREAD_RETIRE_EPOCHS);
            old.guest_pages
        } else {
            Vec::new()
        };
        new_page.guest_pages.reserve(aliases.len());
        inner.pinned_host_pages.insert(key);
        inner.newly_demoted_pinned.push(key.0);
        if from_ping_pong {
            inner.ping_pong_demotions += 1;
        } else {
            inner.collision_4k_demotions += 1;
        }
        Self::insert_page_locked(&mut inner, key, new_page);
        let mut updates = Vec::with_capacity(aliases.len());
        for gp in aliases {
            if Self::attach_guest_page_locked(&mut inner, key, gp, CROSS_THREAD_RETIRE_EPOCHS).is_some() {
                updates.push((gp, new_slot.bda));
            }
        }
        inner.pending_pt_updates.extend_from_slice(&updates);
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        Some(updates)
    }

    /// Execute a queue-ordered GPU→HOST synchronization of 64 KiB `slot` while the caller holds
    /// an active [`SyncReadbackGuard`] (`active_sync_readbacks > 0`), invoking
    /// `on_staged(bytes_64k, submitted_epoch)` while `rb.sync_exec` keeps all slab and staging
    /// mappings alive.
    ///
    /// - For [`MirrorBacking::Spill`] (`HOST_CACHED` `mem_type=3`): emits a single Sync2
    ///   `ALL_COMMANDS (MEMORY_WRITE) -> HOST (HOST_READ)` barrier + fence wait (zero staging
    ///   copy) and reads directly through [`SlotPtr::spill_read_ptr`].
    /// - For [`MirrorBacking::Rebar`] (`mem_type=2`, structural write-only): copies `slot` into
    ///   the dedicated `HOST_CACHED` readback staging window via `vkCmdCopyBuffer` + Sync2
    ///   barriers + fence wait and reads from `rb.ptr`.
    ///
    /// `submitted_epoch` is sampled from `self.submitted_epoch` while holding `self.queue` lock
    /// right alongside `queue_submit2` of `exec.cmd`, guaranteeing mathematically that every
    /// presenter submission with `producing_epoch <= submitted_epoch` is queue-ordered ahead of
    /// this readback's barrier and fence wait.
    /// Wait on a synchronous readback fence with a finite `10 s` timeout, logging once and
    /// marking `device_lost` on ANY non-`VK_SUCCESS` wait outcome (including `VK_TIMEOUT` and
    /// `VK_ERROR_DEVICE_LOST`) so subsequent readbacks never reset still-pending GPU fences or
    /// command buffers (`VUID-vkResetFences-01123`).
    fn wait_sync_readback_fence(
        &self,
        fence: vk::Fence,
        submit_res: Result<(), vk::Result>,
        caller: &'static str,
    ) -> bool {
        self.wait_sync_readback_fence_with_timeout(
            fence,
            submit_res,
            SYNC_READBACK_FENCE_TIMEOUT_NS,
            caller,
        )
    }

    fn wait_sync_readback_fence_with_timeout(
        &self,
        fence: vk::Fence,
        submit_res: Result<(), vk::Result>,
        timeout_ns: u64,
        caller: &'static str,
    ) -> bool {
        if let Err(err) = submit_res {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.device_lost.store(true, Ordering::Release);
            }
            if !self.readback_fault_logged.swap(true, Ordering::AcqRel) {
                eprintln!(
                    "[hamlet-vk] VramMirrorPool::{caller}: queue_submit2 failed ({err:?}) — aborting readback cleanly"
                );
            }
            return false;
        }
        let t_wait = std::time::Instant::now();
        let waited = unsafe { self.device.wait_for_fences(&[fence], true, timeout_ns) };
        self.sync_readback_wait_us
            .fetch_add(t_wait.elapsed().as_micros() as u64, Ordering::Relaxed);
        match waited {
            Ok(()) => true,
            Err(err) => {
                // Any non-`SUCCESS` wait outcome (including `TIMEOUT` or `ERROR_DEVICE_LOST`) leaves
                // the submitted fence/command buffer potentially in-flight on the GPU; mark
                // `device_lost` so subsequent readbacks never call `reset_fences` /
                // `reset_command_buffer` on pending GPU work (`VUID-vkResetFences-01123`).
                self.device_lost.store(true, Ordering::Release);
                if !self.readback_fault_logged.swap(true, Ordering::AcqRel) {
                    eprintln!(
                        "[hamlet-vk] VramMirrorPool::{caller}: wait_for_fences failed ({err:?}, timeout={}s) — marking device_lost and aborting readback cleanly",
                        timeout_ns / 1_000_000_000
                    );
                }
                false
            }
        }
    }

    fn sync_readback_slot_64k<R>(
        &self,
        slot: MirrorSlot,
        on_staged: impl FnOnce(&[u8], u64) -> R,
    ) -> Option<R> {
        if self.device_lost.load(Ordering::Acquire) {
            return None;
        }
        let rb = self.readback.as_ref()?;
        let sync_off = READBACK_ASYNC_RING_BYTES;
        let d = &self.device;
        let exec = rb.sync_exec.lock().unwrap_or_else(|p| p.into_inner());
        if self.device_lost.load(Ordering::Acquire) || self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        if unsafe { d.reset_fences(&[exec.fence]) }.is_err()
            || unsafe { d.reset_command_buffer(exec.cmd, vk::CommandBufferResetFlags::empty()) }.is_err()
            || unsafe {
                d.begin_command_buffer(
                    exec.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
            }
            .is_err()
        {
            return None;
        }
        if slot.backing == MirrorBacking::Spill {
            // Spill Slab (`mem_type=3`) is already `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`:
            // only a queue-ordered `ALL_COMMANDS -> HOST_READ` barrier is needed (zero staging copy).
            let host_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            unsafe {
                d.cmd_pipeline_barrier2(
                    exec.cmd,
                    &vk::DependencyInfo::default().memory_barriers(&host_barrier),
                );
            }
        } else {
            emit_readback_pre_barrier(d, exec.cmd);
            let region = [vk::BufferCopy {
                src_offset: slot.offset,
                dst_offset: sync_off,
                size: GUEST_PAGE_SIZE,
            }];
            unsafe { d.cmd_copy_buffer(exec.cmd, slot.buffer, rb.buffer, &region) };
            emit_readback_post_barrier(d, exec.cmd);
        }
        if unsafe { d.end_command_buffer(exec.cmd) }.is_err() {
            return None;
        }
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(exec.cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_info)];
        let (submit_res, submitted_epoch) = {
            let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            let res = unsafe { d.queue_submit2(*q, &submit, exec.fence) };
            let ep = self.submitted_epoch.load(Ordering::Acquire);
            (res, ep)
        };
        if !self.wait_sync_readback_fence(exec.fence, submit_res, "sync_readback_slot_64k") {
            return None;
        }
        // SAFETY:
        // 1. Holding `exec` (`rb.sync_exec`) prevents `destroy()` from unmapping/freeing slabs or
        //    `rb.buffer`.
        // 2. The caller's `SyncReadbackGuard` keeps `active_sync_readbacks > 0`, which prevents
        //    `on_slot_complete` from recycling retired ReBAR or Spill Slab slots while `slot` is
        //    being read.
        // 3. Fence completion after the `HOST_READ` barrier guarantees all queue-ordered GPU
        //    writes (`epoch <= submitted_epoch`) are visible in `HOST_CACHED` memory, and
        //    `slot.ptr.spill_read_ptr()` only returns `Some` for `HOST_CACHED` Spill Slabs
        //    (`sync_off + GUEST_PAGE_SIZE <= READBACK_RING_BYTES` for ReBAR staging).
        let staged = if let Some(spill_ptr) = slot.ptr.spill_read_ptr() {
            unsafe { std::slice::from_raw_parts(spill_ptr, GUEST_PAGE_SIZE as usize) }
        } else {
            unsafe { std::slice::from_raw_parts(rb.ptr.add(sync_off as usize), GUEST_PAGE_SIZE as usize) }
        };
        let out = on_staged(staged, submitted_epoch);
        self.readback_ops.fetch_add(1, Ordering::Relaxed);
        self.readback_bytes.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        self.sync_submit_readbacks.fetch_add(1, Ordering::Relaxed);
        Some(out)
    }

    /// Return the highest confirmed GPU-completed submission epoch, lazily polling
    /// `GpuTimeline::completed()` (`vkGetSemaphoreCounterValue`, zero queue locks) only when
    /// `want_epoch > self.completed_epoch`.
    fn poll_completed_epoch(&self, want_epoch: u64) -> u64 {
        let mut done = self.completed_epoch.load(Ordering::Acquire);
        if want_epoch <= done {
            return done;
        }
        let tl = self
            .gpu_timeline
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let Some(tl) = tl else {
            return done;
        };
        let Some(tl_done) = crate::timeline::GpuProgress::completed(&*tl) else {
            return done;
        };
        let max_ep = {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return done;
            }
            let mut m = done;
            for &(ep, serial) in &inner.epoch_to_timeline {
                if serial <= tl_done {
                    m = m.max(ep);
                } else {
                    break;
                }
            }
            m
        };
        if max_ep > done {
            self.completed_epoch.fetch_max(max_ep, Ordering::AcqRel);
            done = max_ep;
        }
        done
    }

    /// Zero-submit fast path for already-retired **Spill Slab** (`HOST_CACHED` `mem_type=3`)
    /// readbacks: when `slot` is a Spill Slab and `snap_epoch > 0 && snap_epoch <= completed_epoch`
    /// (confirmed via frame fence or timeline semaphore after the producing frame's end-of-frame
    /// `ALL_COMMANDS -> HOST_READ` barrier), reads directly through [`SlotPtr::spill_read_ptr`]
    /// without calling `vkQueueSubmit2`, `vkWaitForFences`, or locking `graphics_queue`.
    ///
    /// Falls back cleanly to [`Self::sync_readback_slot_64k`] for ReBAR slots or any in-flight
    /// (`snap_epoch > completed_epoch`) or unsubmitted (`snap_epoch == 0`) epoch.
    fn readback_slot_64k_for_epoch<R>(
        &self,
        slot: MirrorSlot,
        snap_epoch: u64,
        on_staged: impl FnOnce(&[u8], u64) -> R,
    ) -> Option<R> {
        if slot.backing == MirrorBacking::Spill
            && snap_epoch > 0
            && let Some(spill_ptr) = slot.ptr.spill_read_ptr()
        {
            let done = self.poll_completed_epoch(snap_epoch);
            if snap_epoch <= done {
                if self.device_lost.load(Ordering::Acquire) {
                    return None;
                }
                let rb = self.readback.as_ref()?;
                let _exec = rb.sync_exec.lock().unwrap_or_else(|p| p.into_inner());
                if self.device_lost.load(Ordering::Acquire) || self.destroyed.load(Ordering::Acquire) {
                    return None;
                }
                let submitted_epoch = self.submitted_epoch.load(Ordering::Acquire).max(snap_epoch);
                // SAFETY:
                // 1. Holding `_exec` (`rb.sync_exec`) prevents `destroy()` from unmapping/freeing
                //    Spill slabs while this readback executes.
                // 2. Caller's `SyncReadbackGuard` keeps `active_sync_readbacks > 0`, preventing
                //    `on_slot_complete` from recycling retired Spill slots.
                // 3. `snap_epoch > 0 && snap_epoch <= done` guarantees the producing frame already
                //    completed after its end-of-frame `ALL_COMMANDS (MEMORY_WRITE) -> HOST
                //    (HOST_READ)` barrier, so GPU writes through `snap_epoch` are visible in
                //    `HOST_CACHED` Spill Slab memory.
                let staged = unsafe { std::slice::from_raw_parts(spill_ptr, GUEST_PAGE_SIZE as usize) };
                let out = on_staged(staged, submitted_epoch);
                self.readback_ops.fetch_add(1, Ordering::Relaxed);
                self.readback_bytes.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
                self.retired_spill_fast_readbacks.fetch_add(1, Ordering::Relaxed);
                return Some(out);
            }
        }
        self.sync_readback_slot_64k(slot, on_staged)
    }

    /// Synchronously read back a 64 KiB [`PageOwnerState::VramGpuDirty`] page to **Host Shadow**
    /// (zero heap allocations, zero 64 KiB stack buffers, zero direct ReBAR CPU reads, never
    /// acquires XMem or presenter mutexes):
    /// - ReBAR **Physical Mirror Page** (`mem_type=2`): copies through the dedicated `HOST_CACHED`
    ///   (`mem_type=3`) readback staging ring via `vkCmdCopyBuffer` + Sync2 barriers + fence wait.
    /// - Sparse-mode **Spill Slab** (`mem_type=3`, `HOST_CACHED`): synchronizes GPU→HOST via a
    ///   queue-ordered `ALL_COMMANDS -> HOST_READ` barrier + fence wait and reads directly through
    ///   [`SlotPtr::spill_read_ptr`] (zero staging copy).
    ///
    /// Invokes `copy_out(&[u8; 65536], gpu_mask)` while the synchronized `HOST_CACHED` slice is
    /// pinned so the caller writes only the exact GPU-written 4 KiB slices straight into
    /// **Host Shadow**. Only clears `gpu_written_4k_mask` and transitions out of `VramGpuDirty`
    /// when `res.producing_epoch == snap_epoch && snap_epoch <= submitted_epoch` (preserving any
    /// concurrent newer GPU write or unsubmitted recording epoch).
    ///
    /// Before snapshotting, applies every queued baseline batch covering the page's committed GPU
    /// writes (locks `readback.baselines` then `inner`, and may wait on a batch fence submitted
    /// before the producing frame).
    ///
    /// Returns `Some(true)` **only** when the page actually transitioned to (or in sparse mode,
    /// was already clean in) [`PageOwnerState::PinnedHost`]; returns `Some(false)` when it
    /// transitioned to `VramClean` or `HostClean`, when an unsubmitted or concurrent newer
    /// `producing_epoch` kept it `VramGpuDirty`, or (when `gpu_written_4k_mask == 0` under
    /// `HAMLET_SPARSE_VA=0`) to preserve M7-V1 rollback parity.
    pub fn readback_vram_gpu_dirty_page_with_copy(
        &self,
        key: PhysicalPageKey,
        copy_out: impl FnOnce(&[u8], Option<&[u8]>, u16),
    ) -> Option<bool> {
        if !self.is_enabled() || self.readback.is_none() {
            return None;
        }
        let snap = self.with_materialized_page_read(key, |inner| {
            if inner.destroyed {
                return Err(None);
            }
            let res = inner.pages.get(&key).ok_or(None)?;
            if res.slot.backing != MirrorBacking::Rebar && !inner.sparse_tracking {
                return Err(Some(res.owner == PageOwnerState::PinnedHost));
            }
            if res.gpu_written_4k_mask == 0 {
                return Err(Some(inner.sparse_tracking && res.owner == PageOwnerState::PinnedHost));
            }
            self.active_sync_readbacks.fetch_add(1, Ordering::AcqRel);
            Ok((
                res.slot,
                res.gpu_written_4k_mask,
                res.producing_epoch,
                res.gpu_dirty_baseline.clone(),
            ))
        });
        let (slot, gpu_mask, snap_epoch, baseline) = match snap {
            Ok(s) => s,
            Err(early) => return early,
        };
        let _guard = SyncReadbackGuard(&self.active_sync_readbacks);
        let is_spill = slot.backing == MirrorBacking::Spill;
        let mut baseline = baseline;

        let out = self.readback_slot_64k_for_epoch(slot, snap_epoch, |staged, submitted_epoch| {
            copy_out(staged, baseline.as_deref().map(Vec::as_slice), gpu_mask);
            let (should_demote_rebar, spill_transitioned_to_pinned) = {
                let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
                let is_pinned = inner.pinned_host_pages.contains(&key);
                let mut recycled_base = None;
                let mut cleared_all_flag = false;
                let mut still_dirty = false;
                let res_tuple = if let Some(res) = inner.pages.get_mut(&key) {
                    if !is_spill {
                        res.ping_pong_count = res.ping_pong_count.saturating_add(1);
                    }
                    if res.producing_epoch == snap_epoch && snap_epoch <= submitted_epoch {
                        let was_dirty = res.owner == PageOwnerState::VramGpuDirty;
                        res.gpu_written_4k_mask &= !gpu_mask;
                        let cleared_all = res.gpu_written_4k_mask == 0;
                        let mut spill_pinned = false;
                        if cleared_all {
                            cleared_all_flag = true;
                            recycled_base = res.take_settled_baseline();
                            res.owner = if is_spill {
                                if is_pinned {
                                    spill_pinned = true;
                                    PageOwnerState::PinnedHost
                                } else {
                                    PageOwnerState::HostClean
                                }
                            } else {
                                PageOwnerState::VramClean
                            };
                        } else if res.owner == PageOwnerState::VramGpuDirty {
                            still_dirty = true;
                        }
                        let demote =
                            !is_spill && cleared_all && res.ping_pong_count >= PING_PONG_DEMOTE_THRESHOLD;
                        if cleared_all && was_dirty {
                            inner.gpu_dirty_count = inner.gpu_dirty_count.saturating_sub(1);
                            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
                        }
                        (demote, spill_pinned)
                    } else {
                        // Either a concurrent newer GPU write (`producing_epoch != snap_epoch`)
                        // landed while this readback was in flight, or `snap_epoch > submitted_epoch`
                        // (unsubmitted recording epoch): preserve `VramGpuDirty` and its
                        // `gpu_written_4k_mask`, refresh the flushed baseline slices to `staged`,
                        // and never demote or report `PinnedHost`.
                        if res.owner == PageOwnerState::VramGpuDirty {
                            still_dirty = true;
                        }
                        (false, false)
                    }
                } else {
                    (false, false)
                };
                if cleared_all_flag {
                    // Keep recycled `Arc<Vec<u8>>` alive in `inner.free_baselines` BEFORE dropping
                    // our local `baseline` clone so refcount transitions 2 -> 1 (zero `HeapFree`
                    // inside VEH). If another path replaced `gpu_dirty_baseline`, push `baseline`
                    // too instead of dropping it on the VEH thread.
                    let same_recycled = matches!(
                        (&recycled_base, &baseline),
                        (Some(rec), Some(loc)) if Arc::ptr_eq(rec, loc)
                    ) || Self::baseline_still_attached(&inner, key, baseline.as_ref());
                    Self::recycle_baseline_locked(&mut inner, recycled_base);
                    if same_recycled {
                        drop(baseline.take());
                    } else {
                        Self::recycle_baseline_locked(&mut inner, baseline.take());
                    }
                } else if still_dirty {
                    // Flushed `gpu_mask` diffs into Host Shadow while the page stays `VramGpuDirty`
                    // (partial clear or newer `producing_epoch` arrived mid-readback): advance
                    // those baseline slices to `staged` and clear `baseline_captured_mask` bits so
                    // a subsequent GPU write back to the original value (`0 -> 5 -> 0`) is never
                    // skipped by `for_each_diff_run`.
                    Self::refresh_flushed_baseline_locked(
                        &mut inner,
                        key,
                        staged,
                        gpu_mask,
                        baseline.take(),
                    );
                } else {
                    Self::recycle_baseline_locked(&mut inner, baseline.take());
                }
                res_tuple
            };
            if is_spill {
                return spill_transitioned_to_pinned;
            }
            if should_demote_rebar {
                // Lock order: `demote_to_pinned_host` acquires only `self.inner.write()` (never
                // `sync_exec` or `queue`), so copying directly from `staged` while `exec` pins it
                // uses zero stack arrays and zero extra 64 KiB copies.
                let _ = self.demote_to_pinned_host(key, staged, true);
                return true;
            }
            false
        });
        if let Some(leftover) = baseline {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if !inner.destroyed {
                Self::recycle_baseline_locked(&mut inner, Some(leftover));
            }
        }
        out
    }

    /// Place or demote canonical physical page `key` into a native Vulkan
    /// `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (`mem_type=3`) **Spill Slab**, initializing
    /// its 64 KiB contents from `page_data` (`page_data.len() == 64 KiB`).
    ///
    /// If `key` was previously backed by a ReBAR **Physical Mirror Page**, its old ReBAR slot is
    /// quarantined until `on_submit` + `on_slot_complete` confirms the producing epoch finished,
    /// and all existing + `extra_guest_pages` aliases are returned with the new Spill Slab BDA so
    /// `VkPageTable` can rebind every guest alias atomically.
    pub fn place_in_spill_slab(
        &self,
        key: PhysicalPageKey,
        page_data: &[u8],
        extra_guest_pages: &[u32],
    ) -> Option<Vec<(u32, u64)>> {
        if !self.is_enabled() || page_data.len() != GUEST_PAGE_SIZE as usize {
            return None;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        let new_slot = self.alloc_spill_slot(&mut inner)?;
        // SAFETY: `page_data.len() == GUEST_PAGE_SIZE` and `new_slot` covers 64 KiB.
        unsafe { new_slot.ptr.write_from(0, page_data.as_ptr(), GUEST_PAGE_SIZE as usize) };

        let mut new_page = ResidentPage::new_spill(new_slot, PageOwnerState::PinnedHost, Vec::new());
        let mut aliases: Vec<u32> = if let Some(mut old) = Self::remove_page_locked(&mut inner, &key) {
            let unused_base = old.carry_baseline_capture_into(&mut new_page);
            Self::recycle_baseline_locked(&mut inner, unused_base);
            Self::retire_slot_locked(&mut inner, old.slot, 1);
            old.guest_pages
        } else {
            Vec::new()
        };
        for &gp in extra_guest_pages {
            if !is_sparse_unmappable_guard(gp) && !aliases.contains(&gp) {
                aliases.push(gp);
            }
        }
        new_page.guest_pages.reserve(aliases.len());
        Self::insert_page_locked(&mut inner, key, new_page);
        let mut updates = Vec::with_capacity(aliases.len());
        for gp in aliases {
            if Self::attach_guest_page_locked(&mut inner, key, gp, 1).is_some() {
                updates.push((gp, new_slot.bda));
            }
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        self.direct_writes.fetch_add(1, Ordering::Relaxed);
        self.direct_bytes_written.fetch_add(GUEST_PAGE_SIZE, Ordering::Relaxed);
        Some(updates)
    }

    /// Record bulk GPU `vkCmdCopyBuffer` initial promotions for a list of 64 KiB host pages
    /// (canonicalized through [`Self::canonical_key`]) with Sync2 pre/post barriers.
    pub fn record_promote_pages_dma(
        &self,
        cmd: vk::CommandBuffer,
        raw_host_pages: &[u64],
        guest_pages_for_host: &dyn Fn(u64) -> Vec<u32>,
        host_buf: &dyn Fn(u64, u64) -> Option<(vk::Buffer, u64, u64, u32, bool)>,
    ) -> Vec<(u32, u64)> {
        let tagged: Vec<(u64, bool)> = raw_host_pages.iter().map(|&hp| (hp, false)).collect();
        self.record_promote_pages_dma_ex(cmd, &tagged, guest_pages_for_host, host_buf)
    }

    /// Like [`Self::record_promote_pages_dma`], taking `(raw_host_page, explicit_buffer)` pairs:
    /// pages backed by `BindlessResources` `VkImage`s or `RenderTargetPool` images are skipped
    /// when `explicit_buffer == false` (`image_dedup_skips += 1`), while `explicit_buffer == true`
    /// (buffer BDA SRV, CBV, VB, IB, indirect args) cleanly overrides image exclusion.
    /// Pages in `gpu_write_excluded` (UAV, Readback, CopyDst, QueryDst) are ALWAYS skipped even
    /// when `explicit_buffer == true`.
    pub fn record_promote_pages_dma_ex(
        &self,
        cmd: vk::CommandBuffer,
        raw_host_pages: &[(u64, bool)],
        guest_pages_for_host: &dyn Fn(u64) -> Vec<u32>,
        host_buf: &dyn Fn(u64, u64) -> Option<(vk::Buffer, u64, u64, u32, bool)>,
    ) -> Vec<(u32, u64)> {
        if !self.is_enabled() || raw_host_pages.is_empty() {
            return Vec::new();
        }
        // Pre-resolve canonical keys and synced guest pages across ALL mapped aliases of each
        // canonical page BEFORE acquiring `self.inner.write()` so `alias_host_pages_resolver`
        // (which reads `POOL_REGISTRY`) strictly obeys `POOL_REGISTRY -> VramMirrorPool::inner`.
        let mut resolved_entries: Vec<(u64, PhysicalPageKey, bool, Vec<u32>)> =
            Vec::with_capacity(raw_host_pages.len());
        let mut alias_gpages_cache: HashMap<PhysicalPageKey, Vec<u32>> = HashMap::new();
        for &(raw_hp, explicit_buf) in raw_host_pages {
            let key = self.canonical_key(raw_hp);
            let gpages = if let Some(cached) = alias_gpages_cache.get(&key) {
                cached.clone()
            } else {
                let mut gps: Vec<u32> = Vec::new();
                for alias_hp in self.alias_host_pages_for_key(raw_hp, key) {
                    for gp in guest_pages_for_host(alias_hp) {
                        if !is_sparse_unmappable_guard(gp) && !gps.contains(&gp) {
                            gps.push(gp);
                        }
                    }
                }
                alias_gpages_cache.insert(key, gps.clone());
                gps
            };
            resolved_entries.push((raw_hp, key, explicit_buf, gpages));
        }

        let mut copies: Vec<MirrorDmaCopy> = Vec::new();
        let mut updates: Vec<(u32, u64)> = Vec::new();
        {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return Vec::new();
            }
            let mut i = 0usize;
            while i < resolved_entries.len() {
                let (_, key, explicit_buf, ref gpages_i) = resolved_entries[i];
                if inner.gpu_write_excluded.contains(&key) {
                    i += 1;
                    continue;
                }
                if inner.pages.contains_key(&key) {
                    let bda = {
                        let p = inner.pages.get_mut(&key).unwrap();
                        p.clock_ref = true;
                        p.slot.bda
                    };
                    for &gp in gpages_i {
                        if Self::attach_guest_page_locked(&mut inner, key, gp, 1).is_some() {
                            updates.push((gp, bda));
                        }
                    }
                    i += 1;
                    continue;
                }
                if !explicit_buf && inner.image_excluded.contains_key(&key) {
                    inner.image_dedup_skips += 1;
                    i += 1;
                    continue;
                }
                let mut pending: Vec<(PhysicalPageKey, vk::Buffer, u64, Vec<u32>)> = Vec::new();
                while i < resolved_entries.len() {
                    let (cur_raw, cur_key, cur_explicit, ref cur_gpages) = resolved_entries[i];
                    if inner.gpu_write_excluded.contains(&cur_key) {
                        i += 1;
                        continue;
                    }
                    if inner.pages.contains_key(&cur_key) {
                        break;
                    }
                    if !cur_explicit && inner.image_excluded.contains_key(&cur_key) {
                        inner.image_dedup_skips += 1;
                        i += 1;
                        continue;
                    }
                    let host_va = cur_raw << GUEST_PAGE_SHIFT;
                    if let Some((src_buf, src_off, _, _, already_vram)) = host_buf(host_va, GUEST_PAGE_SIZE)
                        && !already_vram
                        && !cur_gpages.is_empty()
                    {
                        pending.push((cur_key, src_buf, src_off, cur_gpages.clone()));
                    }
                    i += 1;
                }
                if pending.is_empty() {
                    continue;
                }
                let mut unique_indices: Vec<usize> = Vec::with_capacity(pending.len());
                let mut pinned_indices: Vec<usize> = Vec::new();
                let mut seen: HashMap<PhysicalPageKey, usize> = HashMap::with_capacity(pending.len());
                for (idx, (k, _, _, _)) in pending.iter().enumerate() {
                    if !seen.contains_key(k) {
                        seen.insert(*k, idx);
                        if inner.pinned_host_pages.contains(k) {
                            pinned_indices.push(idx);
                        } else {
                            unique_indices.push(idx);
                        }
                    }
                }
                for &pend_idx in &pinned_indices {
                    let (k, src_buf, src_off, _) = pending[pend_idx];
                    if let Some(slot) = self.alloc_spill_slot(&mut inner) {
                        push_coalesced_copy(&mut copies, src_buf, src_off, slot.buffer, slot.offset, GUEST_PAGE_SIZE);
                        Self::insert_page_locked(&mut inner, k, ResidentPage::new_spill(slot, PageOwnerState::PinnedHost, Vec::new()));
                        inner.newly_demoted_pinned.push(k.0);
                    } else {
                        inner.fallback_pages += 1;
                    }
                }
                let slots = self.alloc_rebar_run(&mut inner, unique_indices.len());
                for (slot_pos, &pend_idx) in unique_indices.iter().enumerate() {
                    let Some(&slot) = slots.get(slot_pos) else {
                        inner.fallback_pages += 1;
                        continue;
                    };
                    let (k, src_buf, src_off, _) = pending[pend_idx];
                    push_coalesced_copy(&mut copies, src_buf, src_off, slot.buffer, slot.offset, GUEST_PAGE_SIZE);
                    Self::insert_page_locked(&mut inner, k, ResidentPage::new_rebar(slot));
                    inner.newly_promoted_rebar.push(k.0);
                    inner.dma_promoted_pages += 1;
                }
                for (k, _, _, gpages) in pending {
                    if let Some(bda) = inner.pages.get(&k).map(|r| r.slot.bda) {
                        for gp in gpages {
                            if Self::attach_guest_page_locked(&mut inner, k, gp, 1).is_some() {
                                updates.push((gp, bda));
                            }
                        }
                    }
                }
            }
            self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        }
        record_dma_copies_with_barriers(&self.device, cmd, &copies);
        updates
    }

    /// Physical-page-keyed helper for [`crate::page_table::VkPageTable::record_remaps_with_mirror`]:
    /// resolves/promotes a contiguous slice of `resolved.len()` host pages starting at
    /// `first_raw_host_page`, binding `dst_first + k` (plus any extra synced aliases supplied by
    /// `extra_aliases_for_host_page`) to each page's canonical slot and appending required initial
    /// DMA copies to `copies`.
    ///
    /// Returns `(bound_per_dst_page, extra_alias_updates)` where `extra_alias_updates` holds
    /// `(guest_page, BoundMirrorPage)` for every low-space/other synced alias redirected to the
    /// same **Physical Mirror Page** so aliases never fork.
    pub(crate) fn remap_bind_phys_run(
        &self,
        dst_first: u32,
        first_raw_host_page: u64,
        resolved: &[Option<(vk::Buffer, u64, u64, u32, bool)>],
        extra_aliases_for_host_page: &dyn Fn(u64) -> Vec<u32>,
        copies: &mut Vec<MirrorDmaCopy>,
    ) -> (Vec<Option<BoundMirrorPage>>, Vec<(u32, BoundMirrorPage)>) {
        let n = resolved.len();
        let mut out = vec![None; n];
        let mut extra_updates = Vec::new();
        if !self.is_enabled() || n == 0 {
            return (out, extra_updates);
        }
        // Pre-resolve canonical keys and synced guest-page aliases across ALL section views of
        // each canonical page BEFORE acquiring `self.inner.write()` (respects Lock DAG).
        let keys: Vec<PhysicalPageKey> = (0..n)
            .map(|i| self.canonical_key(first_raw_host_page + i as u64))
            .collect();
        let extra_gpages_per_item: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                if resolved[i].is_none() {
                    return Vec::new();
                }
                let raw_hp = first_raw_host_page + i as u64;
                let mut gps = Vec::new();
                for alias_hp in self.alias_host_pages_for_key(raw_hp, keys[i]) {
                    for gp in extra_aliases_for_host_page(alias_hp) {
                        if !gps.contains(&gp) {
                            gps.push(gp);
                        }
                    }
                }
                gps
            })
            .collect();

        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return (out, extra_updates);
        }

        let mut need_alloc: Vec<(usize, PhysicalPageKey)> = Vec::new();
        let mut need_spill_alloc: Vec<(usize, PhysicalPageKey)> = Vec::new();
        let mut planned_new: HashMap<PhysicalPageKey, usize> = HashMap::new();
        for (i, item) in resolved.iter().enumerate() {
            let Some((_, _, _, _, already_vram)) = item else {
                continue;
            };
            if *already_vram {
                continue;
            }
            let key = keys[i];
            let mut is_gpu_writable = inner.gpu_write_excluded.contains(&key);
            if !is_gpu_writable
                && dst_first
                    .checked_add(i as u32)
                    .is_some_and(|dp| inner.gpu_write_excluded_guest_pages.contains(&dp))
                && !inner.pages.contains_key(&key)
            {
                inner.gpu_write_excluded.insert(key);
                is_gpu_writable = true;
            }
            if is_gpu_writable && !inner.sparse_tracking {
                continue;
            }
            if !inner.pages.contains_key(&key) && !planned_new.contains_key(&key) {
                if inner.image_excluded.contains_key(&key) {
                    inner.image_dedup_skips += 1;
                    continue;
                }
                planned_new.insert(key, i);
                if is_gpu_writable || inner.pinned_host_pages.contains(&key) {
                    need_spill_alloc.push((i, key));
                } else {
                    need_alloc.push((i, key));
                }
            }
        }

        for &(src_i, key) in &need_spill_alloc {
            if let Some(slot) = self.alloc_spill_slot(&mut inner) {
                let (src_buf, src_off, _, _, _) = resolved[src_i].unwrap();
                push_coalesced_copy(copies, src_buf, src_off, slot.buffer, slot.offset, GUEST_PAGE_SIZE);
                let is_pinned = inner.pinned_host_pages.contains(&key);
                let owner = if is_pinned {
                    inner.newly_demoted_pinned.push(key.0);
                    PageOwnerState::PinnedHost
                } else {
                    inner.newly_promoted_rebar.push(key.0);
                    PageOwnerState::HostClean
                };
                Self::insert_page_locked(&mut inner, key, ResidentPage::new_spill(slot, owner, Vec::new()));
            } else {
                inner.fallback_pages += 1;
            }
        }

        let new_slots = if need_alloc.is_empty() {
            Vec::new()
        } else {
            self.alloc_rebar_run(&mut inner, need_alloc.len())
        };

        for (slot_i, &(src_i, key)) in need_alloc.iter().enumerate() {
            let Some(&slot) = new_slots.get(slot_i) else {
                inner.fallback_pages += 1;
                continue;
            };
            let (src_buf, src_off, _, _, _) = resolved[src_i].unwrap();
            push_coalesced_copy(copies, src_buf, src_off, slot.buffer, slot.offset, GUEST_PAGE_SIZE);
            Self::insert_page_locked(&mut inner, key, ResidentPage::new_rebar(slot));
            inner.newly_promoted_rebar.push(key.0);
            inner.dma_promoted_pages += 1;
        }

        for (i, item) in resolved.iter().enumerate() {
            let Some(dp) = dst_first.checked_add(i as u32) else {
                break;
            };
            let key = keys[i];
            if item.is_some()
                && (inner.sparse_tracking || !inner.gpu_write_excluded.contains(&key))
                && inner.pages.contains_key(&key)
            {
                out[i] = Self::attach_guest_page_locked(&mut inner, key, dp, 1);
                for &extra_gp in &extra_gpages_per_item[i] {
                    if extra_gp != dp
                        && let Some(bound) = Self::attach_guest_page_locked(&mut inner, key, extra_gp, 1)
                    {
                        extra_updates.push((extra_gp, bound));
                    }
                }
            } else {
                Self::detach_guest_page_locked(&mut inner, dp, 1);
            }
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        (out, extra_updates)
    }

    /// Physical-page-keyed helper for constant `src_host != 0` remaps (`count > 1`): if the single
    /// canonical physical page is already resident, bind every `dst_first + k` to it; otherwise
    /// detach any stale bindings on `dst_first..dst_first+count`.
    pub(crate) fn remap_bind_constant_phys(
        &self,
        dst_first: u32,
        count: u32,
        raw_host_page: u64,
    ) -> Option<BoundMirrorPage> {
        if !self.is_enabled() || count == 0 {
            return None;
        }
        let key = self.canonical_key(raw_host_page);
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        if !inner.pages.contains_key(&key) {
            for k in 0..count {
                if let Some(dp) = dst_first.checked_add(k) {
                    Self::detach_guest_page_locked(&mut inner, dp, 1);
                }
            }
            return None;
        }
        let mut bound = None;
        for k in 0..count {
            if let Some(dp) = dst_first.checked_add(k) {
                bound = Self::attach_guest_page_locked(&mut inner, key, dp, 1);
            }
        }
        bound
    }

    /// Physical-page-keyed helper for `src_page != 0` remaps (`CopyPageMappings` between guest
    /// VAs): snapshots source canonical physical pages before detaching destination bindings so
    /// overlapping `src_page`/`dst_page` ranges never drop a still-live page's alias count to 0.
    pub(crate) fn remap_copy_guest_pages(
        &self,
        dst_first: u32,
        src_first: u32,
        count: u32,
        constant: bool,
    ) -> Vec<Option<BoundMirrorPage>> {
        let mut out = vec![None; count as usize];
        if !self.is_enabled() || count == 0 {
            return out;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return out;
        }
        let src_keys: Vec<Option<PhysicalPageKey>> = (0..count)
            .map(|i| {
                let sp = if constant { src_first } else { src_first.saturating_add(i) };
                inner.guest_to_phys.get(&sp).copied()
            })
            .collect();
        let mut to_detach: Vec<(u32, PhysicalPageKey)> = Vec::new();
        for (i, &opt_key) in src_keys.iter().enumerate() {
            let Some(dp) = dst_first.checked_add(i as u32) else {
                break;
            };
            if is_sparse_unmappable_guard(dp) {
                continue;
            }
            let old_key = inner.guest_to_phys.get(&dp).copied();
            if let Some(key) = opt_key {
                if let Some(old) = old_key
                    && old != key
                {
                    to_detach.push((dp, old));
                }
                if let Some(old_view) = inner.padded_views.remove(&dp) {
                    Self::retire_slot_locked(&mut inner, old_view.slot, 1);
                }
                if let Some((bound, native)) = inner.pages.get_mut(&key).map(|entry| {
                    if !entry.guest_pages.contains(&dp) {
                        entry.guest_pages.push(dp);
                    }
                    (
                        BoundMirrorPage { bda: entry.slot.bda, slab_id: entry.slot.slab_id },
                        entry.slot.native_binding(),
                    )
                }) {
                    out[i] = Some(bound);
                    inner.guest_to_phys.insert(dp, key);
                    Self::record_sparse_bind_locked(&mut inner, dp, Some(native));
                }
            } else {
                let mut unbound = false;
                if let Some(old) = old_key {
                    to_detach.push((dp, old));
                    inner.guest_to_phys.remove(&dp);
                    unbound = true;
                }
                if let Some(old_view) = inner.padded_views.remove(&dp) {
                    Self::retire_slot_locked(&mut inner, old_view.slot, 1);
                    unbound = true;
                }
                if unbound {
                    Self::record_sparse_bind_locked(&mut inner, dp, None);
                }
            }
        }
        for (dp, old_key) in to_detach {
            let empty = if let Some(entry) = inner.pages.get_mut(&old_key) {
                entry.guest_pages.retain(|&p| p != dp);
                entry.guest_pages.is_empty()
            } else {
                false
            };
            if empty && let Some(removed) = Self::remove_page_locked(&mut inner, &old_key) {
                Self::retire_slot_locked(&mut inner, removed.slot, 1);
                inner.invalidations += 1;
            }
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        out
    }

    /// Synchronous in-command-buffer guest-page detachment used by `record_remaps_with_mirror`
    /// (retires freed slots at `submit_epoch + 1`, matching the submission that records the unmap).
    pub(crate) fn detach_guest_pages_sync(&self, first_page: u32, count: u32) {
        if !self.is_bvh_enabled() || count == 0 {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || (inner.guest_to_phys.is_empty() && inner.padded_views.is_empty()) {
            return;
        }
        for i in 0..count {
            if let Some(gp) = first_page.checked_add(i) {
                inner.gpu_write_excluded_guest_pages.remove(&gp);
                Self::detach_guest_page_locked(&mut inner, gp, 1);
            }
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
    }

    /// Record a GPU→CPU readback of `[page_off .. page_off + len)` from canonical `key` into the
    /// dedicated `HOST_CACHED` (`mem_type=3`) staging ring with explicit Sync2 barriers
    /// (`ALL_COMMANDS / MEMORY_WRITE -> COPY / TRANSFER_READ|TRANSFER_WRITE` and
    /// `COPY / TRANSFER_WRITE -> HOST / HOST_READ`).
    ///
    /// Returns `None` if all `224` async staging slots are currently in flight (never silently
    /// overwrites an unconsumed ticket).
    pub fn record_readback_range(
        &self,
        cmd: vk::CommandBuffer,
        key: PhysicalPageKey,
        page_off: u64,
        len: u64,
    ) -> Option<ReadbackTicket> {
        let rb = self.readback.as_ref()?;
        if len == 0 || page_off.checked_add(len).is_none_or(|e| e > GUEST_PAGE_SIZE) {
            return None;
        }
        let slot = {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return None;
            }
            inner.pages.get(&key)?.slot
        };
        let slot_idx = rb
            .async_free_slots
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pop()?;
        let ring_offset = slot_idx * GUEST_PAGE_SIZE;

        emit_readback_pre_barrier(&self.device, cmd);
        let copy = [vk::BufferCopy {
            src_offset: slot.offset + page_off,
            dst_offset: ring_offset,
            size: len,
        }];
        // SAFETY: `cmd` is recording; `slot.buffer` and `rb.buffer` remain valid until `destroy()`.
        unsafe { self.device.cmd_copy_buffer(cmd, slot.buffer, rb.buffer, &copy) };
        emit_readback_post_barrier(&self.device, cmd);

        self.readback_ops.fetch_add(1, Ordering::Relaxed);
        self.readback_bytes.fetch_add(len, Ordering::Relaxed);
        Some(ReadbackTicket { slot_idx, ring_offset, len: len as usize })
    }

    /// Record a full 64 KiB GPU→CPU readback of `key` into the `HOST_CACHED` staging ring.
    pub fn record_readback_page(&self, cmd: vk::CommandBuffer, key: PhysicalPageKey) -> Option<ReadbackTicket> {
        self.record_readback_range(cmd, key, 0, GUEST_PAGE_SIZE)
    }

    /// Copy completed readback bytes for `ticket` out of the `HOST_CACHED` (`mem_type=3`) staging
    /// ring into `dst` and return its staging slot to the free pool. Caller must ensure the
    /// command buffer that recorded `ticket` has finished on the GPU.
    pub fn finish_readback_ticket(&self, ticket: ReadbackTicket, dst: &mut [u8]) -> bool {
        let Some(rb) = self.readback.as_ref() else {
            return false;
        };
        let ok = if dst.len() >= ticket.len
            && ticket
                .ring_offset
                .checked_add(ticket.len as u64)
                .is_some_and(|e| e <= READBACK_ASYNC_RING_BYTES)
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                false
            } else {
                // SAFETY: `rb.ptr` is persistently mapped `HOST_CACHED` memory valid until `destroy()`,
                // and `ring_offset + len <= READBACK_ASYNC_RING_BYTES`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        rb.ptr.add(ticket.ring_offset as usize),
                        dst.as_mut_ptr(),
                        ticket.len,
                    );
                }
                true
            }
        } else {
            false
        };
        rb.async_free_slots
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(ticket.slot_idx);
        ok
    }

    /// Release an unconsumed [`ReadbackTicket`] back to the staging ring after its command buffer
    /// has completed (or been discarded).
    pub fn release_readback_ticket(&self, ticket: ReadbackTicket) {
        if let Some(rb) = self.readback.as_ref() {
            rb.async_free_slots
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(ticket.slot_idx);
        }
    }

    /// Synchronously read live bytes from mirrored pages covering `[host_addr .. host_addr + out.len())`,
    /// returning `true` if any page in the range was resident in [`VramMirrorPool`].
    ///
    /// - Pages in native `HOST_CACHED` **Spill Slab**s copy directly from cached DDR5.
    /// - Pages in ReBAR **Physical Mirror Page**s copy through the dedicated `HOST_CACHED`
    ///   (`mem_type=3`) readback staging ring via `vkCmdCopyBuffer` + Sync2
    ///   `TRANSFER_WRITE -> HOST_READ` barrier + fence wait. CPU code **never** reads directly
    ///   from a mapped ReBAR (`mem_type=2`) pointer.
    pub fn overlay_mirrored_reads(&self, host_addr: u64, out: &mut [u8]) -> bool {
        let Some(rb) = self.readback.as_ref() else {
            return false;
        };
        if !self.is_bvh_enabled() || host_addr == 0 || out.is_empty() {
            return false;
        }
        struct RebarReadOp {
            src_buf: vk::Buffer,
            src_off: u64,
            out_off: usize,
            len: usize,
        }
        let mut rebar_ops: Vec<RebarReadOp> = Vec::new();
        let mut hit = false;
        let _readback_guard: Option<SyncReadbackGuard<'_>>;
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed || (inner.pages.is_empty() && inner.padded_views.is_empty()) {
                return false;
            }
            let mut off = 0usize;
            while off < out.len() {
                let cur = host_addr.saturating_add(off as u64);
                let key = self.canonical_key(cur >> GUEST_PAGE_SHIFT);
                let page_off = (cur & (GUEST_PAGE_SIZE - 1)) as usize;
                let step = (out.len() - off).min(GUEST_PAGE_SIZE as usize - page_off);
                if let Some(res) = inner.pages.get(&key) {
                    hit = true;
                    match res.slot.ptr {
                        SlotPtr::Spill(ptr) => {
                            // SAFETY: Spill Slabs are `HOST_CACHED` system RAM; `page_off + step <= GUEST_PAGE_SIZE`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(ptr.add(page_off), out.as_mut_ptr().add(off), step);
                            }
                        }
                        SlotPtr::Rebar(_) => {
                            rebar_ops.push(RebarReadOp {
                                src_buf: res.slot.buffer,
                                src_off: res.slot.offset + page_off as u64,
                                out_off: off,
                                len: step,
                            });
                        }
                    }
                }
                off += step;
            }
            if !inner.padded_views.is_empty() {
                let req_end = host_addr.saturating_add(out.len() as u64);
                for view in inner.padded_views.values() {
                    let v_end = view.host_addr.saturating_add(view.byte_len as u64);
                    let ov_lo = host_addr.max(view.host_addr);
                    let ov_hi = req_end.min(v_end);
                    if ov_lo < ov_hi {
                        hit = true;
                        let view_off = (ov_lo - view.host_addr) as usize;
                        let out_off = (ov_lo - host_addr) as usize;
                        let len = (ov_hi - ov_lo) as usize;
                        match view.slot.ptr {
                            SlotPtr::Spill(ptr) => {
                                // SAFETY: Spill Slabs are `HOST_CACHED` system RAM; `view_off + len <= view.byte_len <= 64 KiB`.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(ptr.add(view_off), out.as_mut_ptr().add(out_off), len);
                                }
                            }
                            SlotPtr::Rebar(_) => {
                                rebar_ops.push(RebarReadOp {
                                    src_buf: view.slot.buffer,
                                    src_off: view.slot.offset + view_off as u64,
                                    out_off,
                                    len,
                                });
                            }
                        }
                    }
                }
            }
            // Pin slot recycling while ReBAR readback ops execute outside `inner` lock.
            _readback_guard = if rebar_ops.is_empty() {
                None
            } else {
                self.active_sync_readbacks.fetch_add(1, Ordering::AcqRel);
                Some(SyncReadbackGuard(&self.active_sync_readbacks))
            };
        }
        if rebar_ops.is_empty() {
            return hit;
        }
        if self.device_lost.load(Ordering::Acquire) {
            return false;
        }
        let sync_base = READBACK_ASYNC_RING_BYTES;
        let exec = rb.sync_exec.lock().unwrap_or_else(|p| p.into_inner());
        let mut op_idx = 0usize;
        while op_idx < rebar_ops.len() {
            if self.device_lost.load(Ordering::Acquire) || self.destroyed.load(Ordering::Acquire) {
                return false;
            }
            let batch_start = op_idx;
            let mut staged_bytes = 0u64;
            let mut staged_offsets: Vec<u64> = Vec::new();
            while op_idx < rebar_ops.len() {
                let len = rebar_ops[op_idx].len as u64;
                if staged_bytes > 0 && staged_bytes + len > READBACK_SYNC_WINDOW_BYTES {
                    break;
                }
                staged_offsets.push(sync_base + staged_bytes);
                staged_bytes += len;
                op_idx += 1;
            }
            let d = &self.device;
            if unsafe { d.reset_fences(&[exec.fence]) }.is_err()
                || unsafe { d.reset_command_buffer(exec.cmd, vk::CommandBufferResetFlags::empty()) }.is_err()
                || unsafe {
                    d.begin_command_buffer(
                        exec.cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                }
                .is_err()
            {
                return false;
            }
            emit_readback_pre_barrier(d, exec.cmd);
            for (k, op) in rebar_ops[batch_start..op_idx].iter().enumerate() {
                let region = [vk::BufferCopy {
                    src_offset: op.src_off,
                    dst_offset: staged_offsets[k],
                    size: op.len as u64,
                }];
                unsafe { d.cmd_copy_buffer(exec.cmd, op.src_buf, rb.buffer, &region) };
            }
            emit_readback_post_barrier(d, exec.cmd);
            if unsafe { d.end_command_buffer(exec.cmd) }.is_err() {
                return false;
            }
            let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(exec.cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_info)];
            let submit_res = {
                let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
                unsafe { d.queue_submit2(*q, &submit, exec.fence) }
            };
            if !self.wait_sync_readback_fence(exec.fence, submit_res, "overlay_mirrored_reads") {
                return false;
            }
            for (k, op) in rebar_ops[batch_start..op_idx].iter().enumerate() {
                // SAFETY: fence completed after `TRANSFER_WRITE -> HOST_READ`; `staged_offsets[k] + op.len <= READBACK_RING_BYTES`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        rb.ptr.add(staged_offsets[k] as usize),
                        out.as_mut_ptr().add(op.out_off),
                        op.len,
                    );
                }
            }
            self.readback_ops.fetch_add(1, Ordering::Relaxed);
            self.readback_bytes.fetch_add(staged_bytes, Ordering::Relaxed);
        }
        hit
    }

    /// If `raw_host_page` (canonicalized) is already resident in [`VramMirrorPool`], bind
    /// `guest_page` to that exact same slot and return `(bda, slab_id)` so newly created alias
    /// regions stay 100% coherent.
    pub fn lookup_and_bind_guest_page(&self, raw_host_page: u64, guest_page: u32) -> Option<(u64, u32)> {
        if !self.is_bvh_enabled() || is_sparse_unmappable_guard(guest_page) {
            return None;
        }
        let key = self.canonical_key(raw_host_page);
        {
            let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return None;
            }
            let res = inner.pages.get(&key)?;
            if res.guest_pages.contains(&guest_page) {
                return Some((res.slot.bda, res.slot.slab_id));
            }
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed {
            return None;
        }
        let bound = Self::attach_guest_page_locked(&mut inner, key, guest_page, 1)?;
        Some((bound.bda, bound.slab_id))
    }

    /// Resolve host range `[host_addr .. host_addr + len)` (canonicalized per 64 KiB page) to
    /// `(buffer, offset, bda)` when every covered 64 KiB page lies contiguously in one ReBAR or
    /// **Spill Slab**.
    pub fn resolve_bda_range(&self, host_addr: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if !self.is_bvh_enabled() || host_addr == 0 || len == 0 {
            return None;
        }
        let end = host_addr.checked_add(len)?;
        let first_hp = host_addr >> GUEST_PAGE_SHIFT;
        let last_hp = (end - 1) >> GUEST_PAGE_SHIFT;
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return None;
        }
        let slot0 = inner.pages.get(&self.canonical_key(first_hp))?.slot;
        let span_pages = last_hp - first_hp;
        if slot0.loc.page_in_slab as u64 + span_pages >= MIRROR_PAGES_PER_SLAB as u64 {
            return None;
        }
        for k in 1..=span_pages {
            let s = inner.pages.get(&self.canonical_key(first_hp + k))?.slot;
            if s.slab_id != slot0.slab_id || s.loc.page_in_slab != slot0.loc.page_in_slab + k as u16 {
                return None;
            }
        }
        let page_off = host_addr & (GUEST_PAGE_SIZE - 1);
        Some((slot0.buffer, slot0.offset + page_off, slot0.bda + page_off))
    }

    /// Resolve guest VA range `[guest_va .. guest_va + len)` to `(buffer, offset, bda)` when every
    /// covered guest page maps contiguously inside one ReBAR or **Spill Slab**.
    pub fn resolve_guest_bda_range(&self, guest_va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if !self.is_bvh_enabled() || len == 0 {
            return None;
        }
        let end_va = guest_va.checked_add(len)?;
        let first_page_u64 = guest_va >> GUEST_PAGE_SHIFT;
        let last_page_u64 = (end_va - 1) >> GUEST_PAGE_SHIFT;
        if last_page_u64 >= TABLE_PAGES as u64 {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.guest_to_phys.is_empty() {
            return None;
        }
        let first_page = first_page_u64 as u32;
        let last_page = last_page_u64 as u32;
        let key0 = *inner.guest_to_phys.get(&first_page)?;
        let slot0 = inner.pages.get(&key0)?.slot;
        let span_pages = last_page - first_page;
        if slot0.loc.page_in_slab as u32 + span_pages >= MIRROR_PAGES_PER_SLAB as u32 {
            return None;
        }
        for k in 1..=span_pages {
            let key = *inner.guest_to_phys.get(&(first_page + k))?;
            let s = inner.pages.get(&key)?.slot;
            if s.slab_id != slot0.slab_id || s.loc.page_in_slab != slot0.loc.page_in_slab + k as u16 {
                return None;
            }
        }
        let page_off = guest_va & (GUEST_PAGE_SIZE - 1);
        Some((slot0.buffer, slot0.offset + page_off, slot0.bda + page_off))
    }

    /// Resolve the largest contiguous mirrored prefix of `[host_addr .. host_addr + max_len)`
    /// inside a single ReBAR or **Spill Slab** for coherent GPU `vkCmdCopyBuffer`.
    pub fn resolve_buffer_prefix(&self, host_addr: u64, max_len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if !self.is_bvh_enabled() || host_addr == 0 || max_len == 0 {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return None;
        }
        let first_hp = host_addr >> GUEST_PAGE_SHIFT;
        let slot0 = inner.pages.get(&self.canonical_key(first_hp))?.slot;
        let page_off = host_addr & (GUEST_PAGE_SIZE - 1);
        let max_pages = (page_off.saturating_add(max_len)).div_ceil(GUEST_PAGE_SIZE);
        let mut contig = 1u64;
        while contig < max_pages && (slot0.loc.page_in_slab as u64 + contig) < MIRROR_PAGES_PER_SLAB as u64 {
            let Some(next) = inner.pages.get(&self.canonical_key(first_hp + contig)) else {
                break;
            };
            if next.slot.slab_id != slot0.slab_id
                || next.slot.loc.page_in_slab != slot0.loc.page_in_slab + contig as u16
            {
                break;
            }
            contig += 1;
        }
        let avail = (contig * GUEST_PAGE_SIZE - page_off).min(max_len);
        (avail > 0).then_some((slot0.buffer, slot0.offset + page_off, avail))
    }

    /// Distance from `host_addr` (up to `max_len`) before hitting any resident page in
    /// [`VramMirrorPool`], so `host_mem` copy chunks never cross over a mirrored or spilled page.
    pub fn unmirrored_prefix_len(&self, host_addr: u64, max_len: u64) -> u64 {
        if !self.is_bvh_enabled() || host_addr == 0 || max_len == 0 {
            return max_len;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.pages.is_empty() {
            return max_len;
        }
        let mut covered = 0u64;
        while covered < max_len {
            let cur = host_addr + covered;
            let key = self.canonical_key(cur >> GUEST_PAGE_SHIFT);
            if inner.pages.contains_key(&key) {
                break;
            }
            let to_next = GUEST_PAGE_SIZE - (cur & (GUEST_PAGE_SIZE - 1));
            covered = (covered + to_next).min(max_len);
        }
        covered
    }

    /// Detach guest pages `[first_page .. first_page + count)` from external/title threads; any
    /// canonical physical page whose last guest alias detaches is quarantined for
    /// `FRAMES_IN_FLIGHT` epochs so both in-flight and open frames finish before reuse.
    pub fn invalidate_pages(&self, first_page: u32, count: u32) {
        if !self.is_bvh_enabled() || count == 0 {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || (inner.guest_to_phys.is_empty() && inner.padded_views.is_empty()) {
            return;
        }
        for i in 0..count {
            if let Some(gp) = first_page.checked_add(i) {
                inner.gpu_write_excluded_guest_pages.remove(&gp);
                Self::detach_guest_page_locked(&mut inner, gp, CROSS_THREAD_RETIRE_EPOCHS);
            }
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
    }

    /// Invalidate every resident canonical physical page overlapping `[host_base .. host_base + len)`,
    /// returning all detached `(guest_page, raw_host_page)` pairs and quarantining freed slots for
    /// `FRAMES_IN_FLIGHT` epochs so in-flight and open-frame submissions finish before reuse.
    pub fn invalidate_host_range(&self, host_base: u64, len: u64) -> Vec<(u32, u64)> {
        if !self.is_bvh_enabled() || host_base == 0 || len == 0 {
            return Vec::new();
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed
            || (inner.pages.is_empty()
                && inner.gpu_write_excluded.is_empty()
                && inner.padded_views.is_empty())
        {
            return Vec::new();
        }
        let first_hp = host_base >> GUEST_PAGE_SHIFT;
        let last_hp = host_base.saturating_add(len - 1) >> GUEST_PAGE_SHIFT;
        let range_end = host_base.saturating_add(len);
        let mut detached = Vec::new();
        if last_hp - first_hp <= 4096 {
            for hp in first_hp..=last_hp {
                let key = self.canonical_key(hp);
                inner.gpu_write_excluded.remove(&key);
                if let Some(removed) = Self::remove_page_locked(&mut inner, &key) {
                    for gp in removed.guest_pages {
                        inner.guest_to_phys.remove(&gp);
                        Self::record_sparse_bind_locked(&mut inner, gp, None);
                        detached.push((gp, hp));
                    }
                    Self::retire_slot_locked(&mut inner, removed.slot, CROSS_THREAD_RETIRE_EPOCHS);
                    inner.invalidations += 1;
                }
            }
        } else {
            inner
                .gpu_write_excluded
                .retain(|k| k.0 < first_hp || k.0 > last_hp);
            let keys_to_remove: Vec<PhysicalPageKey> = inner
                .pages
                .keys()
                .copied()
                .filter(|k| k.0 >= first_hp && k.0 <= last_hp)
                .collect();
            for key in keys_to_remove {
                if let Some(removed) = Self::remove_page_locked(&mut inner, &key) {
                    for gp in removed.guest_pages {
                        inner.guest_to_phys.remove(&gp);
                        Self::record_sparse_bind_locked(&mut inner, gp, None);
                        detached.push((gp, key.0));
                    }
                    Self::retire_slot_locked(&mut inner, removed.slot, CROSS_THREAD_RETIRE_EPOCHS);
                    inner.invalidations += 1;
                }
            }
        }
        if !inner.padded_views.is_empty() {
            let padded_to_remove: Vec<u32> = inner
                .padded_views
                .iter()
                .filter_map(|(&gp, v)| {
                    let v_end = v.host_addr.saturating_add(v.byte_len as u64);
                    (v.host_addr < range_end && v_end > host_base).then_some(gp)
                })
                .collect();
            for gp in padded_to_remove {
                if let Some(view) = inner.padded_views.remove(&gp) {
                    Self::record_sparse_bind_locked(&mut inner, gp, None);
                    Self::retire_slot_locked(&mut inner, view.slot, CROSS_THREAD_RETIRE_EPOCHS);
                    inner.invalidations += 1;
                    detached.push((gp, view.host_addr >> GUEST_PAGE_SHIFT));
                }
            }
        }
        self.gpu_dirty_count.store(inner.gpu_dirty_count, Ordering::Release);
        detached
    }

    /// Record that frame slot `slot` has just been submitted to the GPU queue.
    pub fn on_submit(&self, slot: usize) {
        self.on_submit_with_timeline(slot, None);
    }

    /// Record that frame slot `slot` has just been submitted to the GPU queue, optionally
    /// associating the submission's `GpuTimeline` signal serial with the new submit epoch so
    /// retired **Spill Slab** readbacks can observe GPU completion via `vkGetSemaphoreCounterValue`.
    pub fn on_submit_with_timeline(&self, slot: usize, timeline_serial: Option<u64>) {
        if !self.is_bvh_enabled() {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        inner.submit_epoch += 1;
        let ep = inner.submit_epoch;
        if let Some(se) = inner.slot_epoch.get_mut(slot) {
            *se = ep;
        }
        if let Some(serial) = timeline_serial {
            inner.epoch_to_timeline.push_back((ep, serial));
            while inner.epoch_to_timeline.len() > 32 {
                inner.epoch_to_timeline.pop_front();
            }
        }
        self.submitted_epoch.store(ep, Ordering::Release);
    }

    /// Frame slot `slot` finished on the GPU (its fence was waited): recycle any quarantined ReBAR
    /// and **Spill Slab** slots whose last referencing submission epoch has completed (unless a
    /// synchronous readback is actively reading from ReBAR or Spill Slab slots).
    pub fn on_slot_complete(&self, slot: usize) {
        if !self.is_bvh_enabled() {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if let Some(&ep) = inner.slot_epoch.get(slot) {
            inner.completed_epoch = inner.completed_epoch.max(ep);
        }
        let done = inner.completed_epoch.max(self.completed_epoch.load(Ordering::Acquire));
        inner.completed_epoch = done;
        self.completed_epoch.fetch_max(done, Ordering::AcqRel);
        while inner.epoch_to_timeline.front().is_some_and(|&(ep, _)| ep <= done) {
            inner.epoch_to_timeline.pop_front();
        }
        if self.active_sync_readbacks.load(Ordering::Acquire) == 0 {
            while inner.retired_rebar_slots.front().is_some_and(|r| r.retire_after <= done) {
                if let Some(r) = inner.retired_rebar_slots.pop_front() {
                    inner.free_rebar_slots.push(r.slot);
                }
            }
            while inner.retired_spill_slots.front().is_some_and(|r| r.retire_after <= done) {
                if let Some(r) = inner.retired_spill_slots.pop_front() {
                    inner.free_spill_slots.push(r.slot);
                }
            }
        }
        // Trim excess recycled 64 KiB baselines strictly on the present thread (never inside VEH).
        if inner.free_baselines.len() > Self::MAX_FREE_BASELINES {
            inner.free_baselines.truncate(Self::MAX_FREE_BASELINES);
        }
    }

    /// Returns `Some(slab_id)` if `addr` lies inside any allocated ReBAR or **Spill Slab**.
    pub fn slab_id_for_bda(&self, addr: u64) -> Option<u32> {
        if addr == 0 {
            return None;
        }
        let inner = self.inner.read().unwrap_or_else(|p| p.into_inner());
        for s in &inner.rebar_slabs {
            if addr >= s.bda && addr < s.bda + MIRROR_SLAB_BYTES {
                return Some(s.slab_id);
            }
        }
        for s in &inner.spill_slabs {
            if addr >= s.bda && addr < s.bda + MIRROR_SLAB_BYTES {
                return Some(s.slab_id);
            }
        }
        None
    }

    /// Returns `true` if `addr` lies inside any allocated ReBAR slab or native **Spill Slab**.
    pub fn bda_in_pool(&self, addr: u64) -> bool {
        self.slab_id_for_bda(addr).is_some()
    }

    /// Destroy all ReBAR slabs, native **Spill Slab**s, and the readback staging ring before
    /// `VkContext` drops. Acquires `sync_exec` and `queue` locks in lock order and waits on
    /// `vkQueueWaitIdle` so Vulkan queue external-synchronization rules are strictly respected.
    pub fn destroy(&self) {
        let (rebar_slabs, spill_slabs) = {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return;
            }
            inner.destroyed = true;
            self.destroyed.store(true, Ordering::Release);
            inner.pages.clear();
            inner.resident_keys.clear();
            inner.guest_to_phys.clear();
            inner.clock_ring.clear();
            inner.clock_hand = 0;
            inner.image_excluded.clear();
            inner.gpu_write_excluded.clear();
            inner.gpu_write_excluded_guest_pages.clear();
            inner.gpu_dirty_count = 0;
            self.gpu_dirty_count.store(0, Ordering::Release);
            inner.pinned_host_pages.clear();
            inner.pending_pt_updates.clear();
            inner.sparse_tracking = false;
            self.sparse_tracking_enabled.store(false, Ordering::Release);
            inner.pending_sparse_binds.clear();
            inner.padded_views.clear();
            inner.newly_promoted_rebar.clear();
            inner.newly_demoted_pinned.clear();
            inner.newly_cleared_gpu_dirty.clear();
            inner.free_baselines.clear();
            inner.epoch_to_timeline.clear();
            inner.free_rebar_slots.clear();
            inner.retired_rebar_slots.clear();
            inner.free_spill_slots.clear();
            inner.retired_spill_slots.clear();
            inner.rebar_live_pages = 0;
            inner.spill_live_pages = 0;
            (
                std::mem::take(&mut inner.rebar_slabs),
                std::mem::take(&mut inner.spill_slabs),
            )
        };
        let _ = self.gpu_timeline.write().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(rb) = self.readback.as_ref() {
            let mut exec = rb.sync_exec.lock().unwrap_or_else(|p| p.into_inner());
            // Hold `baselines` across the idle wait so no capture can queue a batch after it.
            let mut ring = rb.baselines.lock().unwrap_or_else(|p| p.into_inner());
            {
                let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
                let _ = unsafe { self.device.queue_wait_idle(*q) };
            }
            // Every batch fence has signaled; let threads still inside `vkWaitForFences` (they
            // never take `baselines` before decrementing) leave before the fences are destroyed.
            while rb.baseline_fence_waiters.load(Ordering::Acquire) != 0 {
                std::thread::yield_now();
            }
            destroy_baseline_ring(&self.device, &mut ring);
            drop(ring);
            unsafe {
                if exec.fence != vk::Fence::null() {
                    self.device.destroy_fence(exec.fence, None);
                    exec.fence = vk::Fence::null();
                }
                if exec.cmd_pool != vk::CommandPool::null() {
                    self.device.destroy_command_pool(exec.cmd_pool, None);
                    exec.cmd_pool = vk::CommandPool::null();
                }
                self.device.destroy_buffer(rb.buffer, None);
                crate::own_ranges::free(&self.device, rb.memory);
            }
        } else if !rebar_slabs.is_empty() || !spill_slabs.is_empty() {
            let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            let _ = unsafe { self.device.queue_wait_idle(*q) };
        }
        unsafe {
            for s in rebar_slabs {
                self.device.destroy_buffer(s.buffer, None);
                crate::own_ranges::free(&self.device, s.memory);
            }
            for s in spill_slabs {
                self.device.destroy_buffer(s.buffer, None);
                crate::own_ranges::free(&self.device, s.memory);
            }
        }
    }
}

impl Drop for VramMirrorPool {
    fn drop(&mut self) {
        self.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_mem::HostMemoryImporter;
    use crate::page_table::{HIGH_FIRST, VkPageTable};

    fn make_oneoff_cmd(vk: &VkContext) -> (vk::CommandPool, vk::CommandBuffer) {
        let d = &vk.device;
        let pool = unsafe {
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
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];
        (pool, cmd)
    }

    #[test]
    fn disabled_and_bvh_only_modes_preserve_phase_4d4c_parity() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();

        // 1. Fully disabled config allocates zero Vulkan objects and no-ops cleanly.
        let off = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::disabled());
        assert!(!off.is_enabled());
        assert!(!off.is_bvh_enabled());
        let st_off = off.stats();
        assert_eq!(st_off.rebar_slabs, 0);
        assert_eq!(st_off.spill_slabs, 0);
        let payload = vec![0x5Au8; GUEST_PAGE_SIZE as usize];
        assert!(off.mirror_full_host_pages(0x20_0000, &payload, &|_| vec![300]).is_empty());
        assert!(off.lookup_and_bind_guest_page(0x20, 300).is_none());
        assert!(off.resolve_bda_range(0x20_0000, 64).is_none());
        assert!(off.resolve_guest_bda_range(300u64 << GUEST_PAGE_SHIFT, 64).is_none());
        assert!(off.page_backing(PhysicalPageKey(0x20)).is_none());
        let mut out = vec![0u8; 64];
        assert!(!off.overlay_mirrored_reads(0x20_0000, &mut out));
        off.destroy();

        // 2. BVH-only config (`VramMirrorConfig::default()`, matching `HAMLET_VRAM_MIRROR=0` rollback parity): general mirror OFF, BVH mirror ON.
        let bvh_only = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::default());
        assert!(!bvh_only.is_enabled(), "general VRAM mirror stays off under HAMLET_VRAM_MIRROR=0 rollback preset");
        assert!(bvh_only.is_bvh_enabled(), "Phase 4D-4C BVH ReBAR mirroring stays active under default config");
        let bvh_updates = bvh_only.mirror_full_host_pages(0x30_0000, &payload, &|_| vec![310]);
        assert_eq!(bvh_updates.len(), 1);
        assert!(bvh_only.overlay_mirrored_reads(0x30_0000, &mut out));
        assert!(out.iter().all(|&b| b == 0x5A));
        // Spill Slab placement is gated by general `enabled`, not active in bvh-only mode.
        assert!(bvh_only.place_in_spill_slab(PhysicalPageKey(0x31), &payload, &[311]).is_none());
        bvh_only.destroy();

        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn two_guest_vas_and_section_aliases_share_one_rebar_slot_and_readback_via_host_cached_ring() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();

        // Simulate two distinct Win32 section-view host VAs (`0x40_0000` and `0x90_0000`)
        // aliasing the same canonical physical pool page (`PhysicalPageKey(0x40)`).
        let canonicalizer: CanonicalPageResolver = Arc::new(|raw_hp| {
            if raw_hp == 0x90 {
                PhysicalPageKey(0x40)
            } else {
                PhysicalPageKey(raw_hp)
            }
        });
        let mut cfg = VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(canonicalizer);
        let pool = VramMirrorPool::new_with_config(&vk, cfg);
        assert!(pool.is_enabled(), "VramMirrorPool must enable on RX 7800 XT ReBAR GPU");

        let rebar_flags = pool.rebar_memory_flags().unwrap();
        assert!(rebar_flags.contains(
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
        ));
        let rb_flags = pool.readback_memory_flags().unwrap();
        assert!(rb_flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED
        ));
        assert!(!rb_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));

        let view_a_va = 0x40_0000u64;
        let view_b_va = 0x90_0000u64;
        let canon_key = PhysicalPageKey(0x40);
        let mut payload = vec![0xA5u8; GUEST_PAGE_SIZE as usize];
        payload[0..8].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());

        let updates = pool.mirror_full_host_pages(view_a_va, &payload, &|hp| {
            assert_eq!(hp, 0x40);
            vec![300, 500]
        });
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].1, updates[1].1, "both guest VAs must alias the exact same Physical Mirror Page BDA");
        assert_eq!(pool.page_backing(canon_key), Some(MirrorBacking::Rebar));

        // Binding via the second section-view VA (`0x90_0000`) resolves to the EXACT SAME BDA.
        let (bda_c, slab_c) = pool
            .lookup_and_bind_guest_page(0x90, 700)
            .expect("second section alias must resolve to the same Physical Mirror Page");
        assert_eq!(bda_c, updates[0].1);
        assert_ne!(slab_c, 0);

        let host_a = pool.resolve_bda_range(view_a_va + 0x120, 256).expect("host view A hit");
        let host_b = pool.resolve_bda_range(view_b_va + 0x120, 256).expect("host view B hit");
        let guest_a = pool.resolve_guest_bda_range((300u64 << GUEST_PAGE_SHIFT) + 0x120, 256).expect("guest A hit");
        let guest_c = pool.resolve_guest_bda_range((700u64 << GUEST_PAGE_SHIFT) + 0x120, 256).expect("guest C hit");
        assert_eq!(host_a, host_b);
        assert_eq!(host_a, guest_a);
        assert_eq!(guest_a, guest_c);

        // Patch a 4 KiB sub-slice via `mirror_host_range` on view B and read back via the HOST_CACHED ring.
        let slice_patch = vec![0x3Cu8; 4096];
        let extra = pool.mirror_host_range(view_b_va + 4096, &slice_patch, &|_| vec![700], &|_| None);
        assert!(extra.is_empty(), "patching an already-resident canonical page must not allocate a second slot");

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        let ticket = pool.record_readback_page(cmd, canon_key).expect("record readback ticket");
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();

        let mut rb_bytes = vec![0u8; GUEST_PAGE_SIZE as usize];
        assert!(pool.finish_readback_ticket(ticket, &mut rb_bytes));
        assert_eq!(&rb_bytes[0..8], &0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
        assert!(rb_bytes[8..4096].iter().all(|&b| b == 0xA5));
        assert!(rb_bytes[4096..8192].iter().all(|&b| b == 0x3C));
        assert!(rb_bytes[8192..].iter().all(|&b| b == 0xA5));

        let mut sync_out = vec![0u8; 8192];
        assert!(pool.overlay_mirrored_reads(view_a_va, &mut sync_out));
        assert_eq!(&sync_out[0..8], &0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
        assert!(sync_out[4096..8192].iter().all(|&b| b == 0x3C));

        let st = pool.stats();
        assert_eq!(st.rebar_slabs, 1);
        assert_eq!(st.rebar_live_pages, 1);

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn native_host_cached_spill_slab_allocation_demotion_and_no_premature_slot_reuse() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(pool.is_enabled());

        let spill_flags = pool.spill_memory_flags().unwrap();
        assert!(spill_flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED
        ));
        assert!(!spill_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));

        // 1. Promote page into ReBAR at two guest aliases (300, 400).
        let host_va = 0x80_0000u64;
        let phys_key = PhysicalPageKey(host_va >> GUEST_PAGE_SHIFT);
        let init_rebar = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        let u_rebar = pool.mirror_full_host_pages(host_va, &init_rebar, &|_| vec![300, 400]);
        assert_eq!(u_rebar.len(), 2);
        let quarantined_rebar_bda = u_rebar[0].1;
        assert_eq!(pool.page_backing(phys_key), Some(MirrorBacking::Rebar));

        // 2. Demote that physical page to a native HOST_CACHED Spill Slab -> old ReBAR slot quarantined.
        let spill_data = vec![0x77u8; GUEST_PAGE_SIZE as usize];
        let u_spill = pool
            .place_in_spill_slab(phys_key, &spill_data, &[])
            .expect("place_in_spill_slab must succeed");
        assert_eq!(u_spill.len(), 2);
        let spill_bda = u_spill[0].1;
        assert_ne!(spill_bda, quarantined_rebar_bda);
        assert_eq!(pool.page_backing(phys_key), Some(MirrorBacking::Spill));

        // Allocate a brand-new ReBAR page while `quarantined_rebar_bda` is STILL quarantined:
        // it MUST NOT reuse `quarantined_rebar_bda`!
        let other_va = 0x81_0000u64;
        let u_other = pool.mirror_full_host_pages(other_va, &init_rebar, &|_| vec![410]);
        assert_eq!(u_other.len(), 1);
        assert_ne!(
            u_other[0].1, quarantined_rebar_bda,
            "quarantined ReBAR slot must NEVER be reused before on_submit + on_slot_complete"
        );

        // Premature completion of another slot must NOT recycle the quarantined ReBAR slot.
        pool.on_slot_complete(1);
        assert_eq!(pool.stats().rebar_retired_pages, 1);
        pool.on_submit(0);
        assert_eq!(pool.stats().rebar_retired_pages, 1);
        pool.on_slot_complete(0);
        assert_eq!(pool.stats().rebar_retired_pages, 0);
        assert_eq!(pool.stats().rebar_free_pages, 1);

        // Now that epoch completed, the next single-page allocation DOES recycle `quarantined_rebar_bda`.
        let reuse_va = 0x82_0000u64;
        let u_reuse = pool.mirror_full_host_pages(reuse_va, &init_rebar, &|_| vec![420]);
        assert_eq!(u_reuse[0].1, quarantined_rebar_bda, "retired ReBAR slot recycles once its epoch completes");

        // 3. Cross-thread `invalidate_host_range` on the Spill Slab page quarantines for FRAMES_IN_FLIGHT
        //    epochs so in-flight AND open frames finish before reuse.
        let detached = pool.invalidate_host_range(host_va, GUEST_PAGE_SIZE);
        assert_eq!(detached.len(), 2);
        assert_eq!(pool.stats().spill_retired_pages, 1);

        // One submit+complete is NOT enough for cross-thread FRAMES_IN_FLIGHT (=2) quarantine.
        pool.on_submit(1);
        pool.on_slot_complete(1);
        assert_eq!(pool.stats().spill_retired_pages, 1, "cross-thread invalidation waits FRAMES_IN_FLIGHT epochs");
        let new_spill = pool
            .place_in_spill_slab(PhysicalPageKey(0x83), &spill_data, &[430])
            .expect("second Spill Slab slot");
        assert_ne!(new_spill[0].1, spill_bda, "quarantined Spill slot must not be reused prematurely");

        // Second submit+complete finishes the open-frame epoch -> Spill slot recycles cleanly.
        pool.on_submit(0);
        pool.on_slot_complete(0);
        assert_eq!(pool.stats().spill_retired_pages, 0);
        assert_eq!(pool.stats().spill_free_pages, 1);
        let recycled_spill = pool
            .place_in_spill_slab(PhysicalPageKey(0x84), &spill_data, &[440])
            .expect("recycled Spill Slab slot");
        assert_eq!(recycled_spill[0].1, spill_bda, "retired Spill slot recycles after FRAMES_IN_FLIGHT epochs");

        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn bulk_gpu_dma_promotion_delivers_exact_bytes_and_shares_aliases_with_validation_on() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);
        let pool = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(pool.is_enabled());

        let mut backing = vec![0u8; (5 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let off_in_vec = (base - raw_base) as usize;
        let patterns = [0x12u8, 0x34, 0x56, 0x78];
        for (pi, &pat) in patterns.iter().enumerate() {
            let start = off_in_vec + pi * GUEST_PAGE_SIZE as usize;
            backing[start..start + GUEST_PAGE_SIZE as usize].fill(pat);
        }
        let src_len = 4 * GUEST_PAGE_SIZE;
        host_mem.import_region(&vk, base as *const u8, src_len as usize).unwrap();

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let phys_pages: Vec<u64> = (0..4u64).map(|i| (base >> GUEST_PAGE_SHIFT) + i).collect();
        let gp_a = HIGH_FIRST + 16;
        let gp_b = HIGH_FIRST + 32;

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        let mut pt = VkPageTable::new(&vk).unwrap();
        let updates = pool.record_promote_pages_dma(
            cmd,
            &phys_pages,
            &|pp| {
                let idx = (pp - phys_pages[0]) as u32;
                vec![gp_a + idx, gp_b + idx]
            },
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        assert_eq!(updates.len(), 8);
        pt.record_direct_updates_with_mirror(cmd, &updates, &pool);
        assert_eq!(pt.contig_run(gp_a), 3);
        assert_eq!(pt.contig_run(gp_b), 3);
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_submit(0);
        pool.on_slot_complete(0);

        let span_a = pool
            .resolve_guest_bda_range((gp_a as u64) << GUEST_PAGE_SHIFT, src_len)
            .expect("contiguous guest VA span A");
        let span_b = pool
            .resolve_guest_bda_range((gp_b as u64) << GUEST_PAGE_SHIFT, src_len)
            .expect("contiguous guest VA span B");
        let span_h = pool
            .resolve_bda_range(base, src_len)
            .expect("contiguous canonical host span");
        assert_eq!(span_a, span_b);
        assert_eq!(span_a, span_h);
        assert_eq!(pool.stats().rebar_live_pages, 4);
        assert_eq!(pool.stats().dma_promoted_pages, 4);

        let mut rb = vec![0u8; src_len as usize];
        assert!(pool.overlay_mirrored_reads(base, &mut rb));
        for (pi, &pat) in patterns.iter().enumerate() {
            let s = &rb[pi * GUEST_PAGE_SIZE as usize..(pi + 1) * GUEST_PAGE_SIZE as usize];
            assert!(s.iter().all(|&b| b == pat), "DMA-promoted page {pi} mismatch");
        }

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        drop(pt);
        pool.destroy();
        drop(host_mem);
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn tier1_4k_subpage_sync_preserves_sibling_gpu_writes_with_validation_on() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(pool.is_enabled());

        // 1. Promote a 64 KiB page initialized to 0x11 into ReBAR VRAM.
        let mut host_shadow = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        let host_va = 0x120_0000u64;
        let raw_hp = host_va >> GUEST_PAGE_SHIFT;
        let updates = pool.mirror_full_host_pages(host_va, &host_shadow, &|_| vec![350]);
        assert_eq!(updates.len(), 1);
        let (rebar_buf, rebar_off, _) = pool
            .resolve_bda_range(host_va, GUEST_PAGE_SIZE)
            .expect("resident ReBAR slot");

        // 2. GPU writes 0xDD_CC_BB_AA across 4 KiB slice 1 (`[4096..8192)`) inside the same 64 KiB page.
        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.cmd_fill_buffer(cmd, rebar_buf, rebar_off + 4096, 4096, 0xDDCC_BBAA);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            vk.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();

        // 3. Meanwhile CPU updates 4 KiB slice 0 (`[0..4096)`) and slice 3 (`[12288..16384)`)
        //    in Host Shadow, leaving slice 1 stale (0x11) in Host Shadow.
        host_shadow[0..4096].fill(0x55);
        host_shadow[12288..16384].fill(0x77);
        let dirty_mask: u16 = (1u16 << 0) | (1u16 << 3);
        let uploaded = pool.sync_dirty_4k_slices_from_slice(raw_hp, &host_shadow, dirty_mask);
        assert_eq!(uploaded, 2, "must upload exactly the 2 dirty 4 KiB slices");

        // 4. Read back full 64 KiB via HOST_CACHED staging: slice 0 = 0x55, slice 1 = GPU 0xDDCCBBAA
        //    (untouched!), slice 2 = 0x11, slice 3 = 0x77, slices 4..16 = 0x11.
        let mut rb = vec![0u8; GUEST_PAGE_SIZE as usize];
        assert!(pool.overlay_mirrored_reads(host_va, &mut rb));
        assert!(rb[0..4096].iter().all(|&b| b == 0x55), "slice 0 must reflect new CPU bytes");
        for chunk in rb[4096..8192].chunks_exact(4) {
            assert_eq!(
                u32::from_le_bytes(chunk.try_into().unwrap()),
                0xDDCC_BBAA,
                "slice 1 must preserve GPU-written bytes untouched"
            );
        }
        assert!(rb[8192..12288].iter().all(|&b| b == 0x11), "slice 2 untouched");
        assert!(rb[12288..16384].iter().all(|&b| b == 0x77), "slice 3 must reflect new CPU bytes");
        assert!(rb[16384..].iter().all(|&b| b == 0x11), "remaining slices untouched");

        let st = pool.stats();
        assert_eq!(st.tier1_upload_slices, 2);
        assert_eq!(st.tier1_upload_bytes, 8192);

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn page_owner_state_machine_gpu_dirty_4k_collision_and_ping_pong_demotion_with_validation_on() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(pool.is_enabled());

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let gpu_fill = |buf: vk::Buffer, off: u64, size: u64, val: u32| {
            unsafe {
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
                vk.device.cmd_fill_buffer(cmd, buf, off, size, val);
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                vk.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                vk.device.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        };

        // 1. Page A: GPU writes 4 KiB slice 1 -> VramGpuDirty blocks Tier 2 clobbering, disjoint
        //    CPU write to slice 0 stays in GDDR6 ReBAR, then colliding CPU write to slice 1
        //    auto-demotes to PinnedHost in a native mem_type=3 Spill Slab.
        let mut shadow_a = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        let va_a = 0x200_0000u64;
        let key_a = PhysicalPageKey(va_a >> GUEST_PAGE_SHIFT);
        let u_a = pool.mirror_full_host_pages(va_a, &shadow_a, &|_| vec![500, 501]);
        assert_eq!(u_a.len(), 2);
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::VramClean));

        let (buf_a, off_a, _) = pool.resolve_bda_range(va_a, GUEST_PAGE_SIZE).unwrap();
        gpu_fill(buf_a, off_a + 4096, 4096, 0xCAFE_BABE);
        assert!(pool.mark_gpu_write_4k_slices(key_a, 1u16 << 1));
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::VramGpuDirty));
        assert_eq!(pool.page_gpu_written_mask(key_a), 1u16 << 1);

        // Tier 2 full-page host sync MUST NOT clobber VramGpuDirty page A.
        shadow_a.fill(0xEE);
        assert!(!pool.sync_tier2_dirty_page_from_slice(key_a, &shadow_a));
        assert!(pool.stats().gpu_dirty_host_sync_skips >= 1);

        // Disjoint CPU write on slice 0 keeps page A in GDDR6 ReBAR without clobbering slice 1.
        shadow_a[0..4096].fill(0x33);
        assert_eq!(pool.sync_dirty_4k_slices_from_slice(key_a.0, &shadow_a, 1u16 << 0), 1);
        assert_eq!(pool.page_backing(key_a), Some(MirrorBacking::Rebar));
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::VramGpuDirty));

        // Colliding CPU write on slice 1 (same 4 KiB slice GPU wrote!) auto-demotes to PinnedHost Spill Slab.
        shadow_a[4096..8192].fill(0x77);
        assert_eq!(pool.sync_dirty_4k_slices_from_slice(key_a.0, &shadow_a, 1u16 << 1), 1);
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::PinnedHost));
        assert_eq!(pool.page_backing(key_a), Some(MirrorBacking::Spill));
        assert!(pool.is_pinned_host(key_a));
        assert_eq!(pool.stats().collision_4k_demotions, 1);
        let pt_updates_a = pool.take_pending_pt_updates();
        assert_eq!(pt_updates_a.len(), 2, "both guest aliases must receive Spill Slab rebind updates");
        let mut rb_a = vec![0u8; 8192];
        assert!(pool.overlay_mirrored_reads(va_a, &mut rb_a));
        assert!(rb_a[0..4096].iter().all(|&b| b == 0x33), "slice 0 preserved");
        assert!(rb_a[4096..8192].iter().all(|&b| b == 0x77), "colliding slice 1 holds latest merged CPU bytes");

        // 2. Page B: repeated VramGpuDirty readbacks (ping-pong) auto-demote to PinnedHost Spill Slab.
        let shadow_b = vec![0x22u8; GUEST_PAGE_SIZE as usize];
        let va_b = 0x201_0000u64;
        let key_b = PhysicalPageKey(va_b >> GUEST_PAGE_SHIFT);
        let _ = pool.mirror_full_host_pages(va_b, &shadow_b, &|_| vec![510]);
        let (buf_b, off_b, _) = pool.resolve_bda_range(va_b, GUEST_PAGE_SIZE).unwrap();
        for iter in 1..=PING_PONG_DEMOTE_THRESHOLD {
            let pat = 0x1000_0000u32 + iter as u32;
            gpu_fill(buf_b, off_b, GUEST_PAGE_SIZE, pat);
            assert!(pool.mark_gpu_write_4k_slices(key_b, 0xFFFF));
            let mut got_word = 0u32;
            let demoted = pool
                .readback_vram_gpu_dirty_page_with_copy(key_b, |bytes, _base, _| {
                    got_word = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
                })
                .expect("readback succeeds");
            assert_eq!(got_word, pat);
            if iter < PING_PONG_DEMOTE_THRESHOLD {
                assert!(!demoted);
                assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::VramClean));
                assert_eq!(pool.page_backing(key_b), Some(MirrorBacking::Rebar));
            } else {
                assert!(demoted, "threshold ping-pong must auto-demote to PinnedHost");
                assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::PinnedHost));
                assert_eq!(pool.page_backing(key_b), Some(MirrorBacking::Spill));
                assert_eq!(pool.stats().ping_pong_demotions, 1);
            }
        }

        // Detached PinnedHost page never promotes back to ReBAR on subsequent mirror_full_host_pages.
        pool.invalidate_pages(510, 1);
        let u_re = pool.mirror_full_host_pages(va_b, &shadow_b, &|_| vec![511]);
        assert_eq!(u_re.len(), 1);
        assert_eq!(pool.page_backing(key_b), Some(MirrorBacking::Spill));
        assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::PinnedHost));

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn ticket06_image_dedup_override_and_watermark_clock_lru_eviction_with_validation_on() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);
        // Low deterministic test VRAM Watermark = 2 x 64 KiB (128 KiB) to exercise O(1) clock/LRU eviction.
        let mut cfg = VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.vram_watermark_bytes = Some(2 * GUEST_PAGE_SIZE);
        let pool = VramMirrorPool::new_with_config(&vk, cfg);
        assert!(pool.is_enabled());

        let mut backing = vec![0u8; (7 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let off_in_vec = (base - raw_base) as usize;
        for pi in 0..6usize {
            let start = off_in_vec + pi * GUEST_PAGE_SIZE as usize;
            backing[start..start + GUEST_PAGE_SIZE as usize].fill(0x20 + pi as u8);
        }
        host_mem.import_region(&vk, base as *const u8, 6 * GUEST_PAGE_SIZE as usize).unwrap();

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let begin_oneoff = || unsafe {
            vk.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        };

        // 1. Image deduplication & explicit buffer override on pages 4 and 5.
        let hp0 = base >> GUEST_PAGE_SHIFT;
        let img_va_4 = base + 4 * GUEST_PAGE_SIZE;
        pool.mark_image_excluded_range(img_va_4, 2 * GUEST_PAGE_SIZE);
        assert!(pool.is_image_excluded(PhysicalPageKey(hp0 + 4)));
        assert!(pool.is_image_excluded(PhysicalPageKey(hp0 + 5)));

        // Passive promotion skips both image-owned pages.
        begin_oneoff();
        let skipped = pool.record_promote_pages_dma_ex(
            cmd,
            &[(hp0 + 4, false), (hp0 + 5, false)],
            &|hp| vec![700 + (hp - hp0) as u32],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert!(skipped.is_empty(), "passive promotion must skip excluded image pages");
        assert_eq!(pool.page_backing(PhysicalPageKey(hp0 + 4)), None);
        assert_eq!(pool.stats().image_dedup_skips, 2);

        // Explicit buffer view overrides image exclusion on page 4 cleanly!
        begin_oneoff();
        let promoted_override = pool.record_promote_pages_dma_ex(
            cmd,
            &[(hp0 + 4, true)],
            &|_| vec![704],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert_eq!(promoted_override.len(), 1);
        assert_eq!(pool.page_backing(PhysicalPageKey(hp0 + 4)), Some(MirrorBacking::Rebar));
        pool.invalidate_pages(704, 1);
        pool.on_submit(0);
        pool.on_slot_complete(0);
        pool.on_submit(1);
        pool.on_slot_complete(1);
        pool.unmark_image_excluded_range(img_va_4, 2 * GUEST_PAGE_SIZE);
        assert!(!pool.is_image_excluded(PhysicalPageKey(hp0 + 4)));

        // 2. Watermark O(1) clock/LRU eviction: promote 4 pages (past the 2-page test watermark),
        //    mark page 1 VramGpuDirty with GPU-written 0xFACE_B00C, then enforce watermark.
        begin_oneoff();
        let u4 = pool.record_promote_pages_dma_ex(
            cmd,
            &[(hp0, true), (hp0 + 1, true), (hp0 + 2, true), (hp0 + 3, true)],
            &|hp| vec![710 + (hp - hp0) as u32],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        assert_eq!(u4.len(), 4);
        let (buf1, off1, _) = pool.resolve_bda_range(base + GUEST_PAGE_SIZE, GUEST_PAGE_SIZE).unwrap();
        unsafe {
            vk.device.cmd_fill_buffer(cmd, buf1, off1, GUEST_PAGE_SIZE, 0xFACE_B00C);
        }
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            vk.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert!(pool.mark_gpu_write_4k_slices(PhysicalPageKey(hp0 + 1), 0xFFFF));

        let flushed_shadows: std::sync::Mutex<HashMap<u64, Vec<u8>>> = std::sync::Mutex::new(HashMap::new());
        let (evict_updates, disarmed) = pool.enforce_vram_watermark(
            &vk,
            0,
            &|key, dst| {
                let idx = (key.0 - hp0) as usize;
                let s = off_in_vec + idx * GUEST_PAGE_SIZE as usize;
                dst.copy_from_slice(&backing[s..s + GUEST_PAGE_SIZE as usize]);
                true
            },
            &|key, src, _base, _mask| {
                flushed_shadows.lock().unwrap().insert(key.0, src.to_vec());
            },
        );
        assert!(evict_updates.len() >= 2, "must evict at least 2 pages to satisfy 2-page watermark");
        assert_eq!(disarmed.len(), evict_updates.len());
        let st = pool.stats();
        assert_eq!(st.rebar_live_pages, 2, "live ReBAR pages must drop to watermark ceiling");
        assert_eq!(st.spill_live_pages, 2, "evicted pages must reside in native mem_type=3 Spill Slabs");
        assert_eq!(st.lru_evictions, 2);
        assert_eq!(st.rebar_retired_pages, 2, "evicted ReBAR slots must stay quarantined until epoch retirement");

        // Evict remaining 2 pages too so we deterministically verify BOTH VramClean and VramGpuDirty flush paths!
        let (evict_rest, _) = pool.evict_rebar_pages_to_spill(
            2,
            &|key, dst| {
                let idx = (key.0 - hp0) as usize;
                let s = off_in_vec + idx * GUEST_PAGE_SIZE as usize;
                dst.copy_from_slice(&backing[s..s + GUEST_PAGE_SIZE as usize]);
                true
            },
            &|key, src, _base, _mask| {
                flushed_shadows.lock().unwrap().insert(key.0, src.to_vec());
            },
        );
        assert_eq!(evict_rest.len(), 2);
        assert_eq!(pool.stats().lru_gpu_dirty_flushes, 1, "VramGpuDirty page 1 must flush before eviction");

        // Verify Host Shadow received exact GPU-written 0xFACE_B00C for page 1, AND Spill Slab holds it!
        let shadow1 = flushed_shadows.lock().unwrap().get(&(hp0 + 1)).cloned().expect("page 1 flushed to Host Shadow");
        assert_eq!(u32::from_le_bytes(shadow1[0..4].try_into().unwrap()), 0xFACE_B00C);
        let mut spill_rb1 = vec![0u8; 64];
        assert!(pool.overlay_mirrored_reads(base + GUEST_PAGE_SIZE, &mut spill_rb1));
        assert_eq!(u32::from_le_bytes(spill_rb1[0..4].try_into().unwrap()), 0xFACE_B00C);
        assert_eq!(pool.page_backing(PhysicalPageKey(hp0 + 1)), Some(MirrorBacking::Spill));
        assert_eq!(pool.page_owner_state(PhysicalPageKey(hp0 + 1)), Some(PageOwnerState::HostClean));

        // Verify VramClean page 0 in Spill Slab kept 100% byte integrity.
        let mut spill_rb0 = vec![0u8; 64];
        assert!(pool.overlay_mirrored_reads(base, &mut spill_rb0));
        assert!(spill_rb0.iter().all(|&b| b == 0x20));

        // Epoch retirement recycles evicted ReBAR slots cleanly.
        pool.on_submit(0);
        pool.on_slot_complete(0);
        assert_eq!(pool.stats().rebar_retired_pages, 0);
        assert!(pool.stats().rebar_free_pages >= 4);

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        drop(host_mem);
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn mirror_host_range_clears_vram_gpu_dirty_and_allows_subsequent_tier2_sync() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan 1.4 headless context");
        let pool = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(MIRROR_SLAB_BYTES, MIRROR_SLAB_BYTES),
        );
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        let host_va = 0x5000_0000u64;
        let key = PhysicalPageKey(host_va >> GUEST_PAGE_SHIFT);
        let init = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        let u = pool.mirror_full_host_pages(host_va, &init, &|_| vec![820]);
        assert_eq!(u.len(), 1);
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramClean));

        // Mark VramGpuDirty; verify Tier 2 sync skips while GPU owns the page.
        assert!(pool.mark_gpu_write_4k_slices(key, 0x00FF));
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));
        let skip_try = vec![0x22u8; GUEST_PAGE_SIZE as usize];
        assert!(!pool.sync_tier2_dirty_page_from_slice(key, &skip_try));

        // Partial host overwrite via `mirror_host_range` covering only 4 KiB slice 1 must clear
        // ONLY bit 1 of `gpu_written_4k_mask`, keeping `VramGpuDirty` active for remaining slices!
        let host_patch = vec![0x77u8; 4096];
        let _ = pool.mirror_host_range(host_va + 4096, &host_patch, &|_| Vec::new(), &|_| None);
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));
        assert_eq!(pool.page_gpu_written_mask(key), 0x00FF & !(1u16 << 1));
        assert!(pool.take_newly_cleared_gpu_dirty_pages().is_empty());

        let mut rb = vec![0u8; GUEST_PAGE_SIZE as usize];
        assert!(pool.overlay_mirrored_reads(host_va, &mut rb));
        assert!(rb[0..4096].iter().all(|&b| b == 0x11));
        assert!(rb[4096..8192].iter().all(|&b| b == 0x77));

        // Sub-4 KiB partial overwrite inside slice 2 (`[8192..10240)`) must NOT clear bit 2!
        let sub_slice_patch = vec![0x66u8; 2048];
        let _ = pool.mirror_host_range(host_va + 8192, &sub_slice_patch, &|_| Vec::new(), &|_| None);
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));
        assert_eq!(pool.page_gpu_written_mask(key), 0x00FF & !(1u16 << 1));

        // Overwriting all remaining GPU-written slices (`[0..8 * 4096)`) clears `gpu_written_4k_mask`
        // to `0`, transitions `VramGpuDirty -> VramClean`, and reports `key.0` via
        // `take_newly_cleared_gpu_dirty_pages()`.
        let full_cover = vec![0x88u8; 8 * 4096];
        let _ = pool.mirror_host_range(host_va, &full_cover, &|_| Vec::new(), &|_| None);
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramClean));
        assert_eq!(pool.page_gpu_written_mask(key), 0);
        assert_eq!(pool.take_newly_cleared_gpu_dirty_pages(), vec![key.0]);
        assert!(pool.take_newly_cleared_gpu_dirty_pages().is_empty());

        // Subsequent Tier 2 sync must NOT be skipped now that `VramGpuDirty` is cleared.
        let t2_fresh = vec![0xA5u8; GUEST_PAGE_SIZE as usize];
        assert!(pool.sync_tier2_dirty_page_from_slice(key, &t2_fresh));
        assert!(pool.overlay_mirrored_reads(host_va, &mut rb));
        assert!(rb.iter().all(|&b| b == 0xA5));

        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn parse_env_enabled_defaults_on_and_disables_on_zero_false_off() {
        assert!(parse_env_enabled(None));
        assert!(parse_env_enabled(Some("1")));
        assert!(parse_env_enabled(Some("true")));
        assert!(parse_env_enabled(Some("")));
        assert!(!parse_env_enabled(Some("0")));
        assert!(!parse_env_enabled(Some(" 0 ")));
        assert!(!parse_env_enabled(Some("false")));
        assert!(!parse_env_enabled(Some("FALSE")));
        assert!(!parse_env_enabled(Some(" False ")));
        assert!(!parse_env_enabled(Some("off")));
        assert!(!parse_env_enabled(Some(" OFF ")));
    }

    #[test]
    fn gpu_writable_range_blocks_explicit_promotion_and_detaches_resident_pages_with_validation_on() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);
        let pool = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(pool.is_enabled());

        let mut backing = vec![0u8; (4 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let off = (base - raw_base) as usize;
        backing[off..off + GUEST_PAGE_SIZE as usize].fill(0x41);
        backing[off + GUEST_PAGE_SIZE as usize..off + 2 * GUEST_PAGE_SIZE as usize].fill(0x42);
        host_mem.import_region(&vk, base as *const u8, (2 * GUEST_PAGE_SIZE) as usize).unwrap();

        let hp0 = base >> GUEST_PAGE_SHIFT;
        let hp1 = hp0 + 1;
        let key0 = PhysicalPageKey(hp0);
        let key1 = PhysicalPageKey(hp1);
        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let begin_oneoff = || unsafe {
            vk.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        };

        // 1. Promote page 0 into ReBAR first; verify readback with gpu_mask == 0 skips copy_out.
        begin_oneoff();
        let u0 = pool.record_promote_pages_dma_ex(
            cmd,
            &[(hp0, true)],
            &|_| vec![600, 601],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert_eq!(u0.len(), 2);
        assert_eq!(pool.page_backing(key0), Some(MirrorBacking::Rebar));
        let mut called = false;
        assert_eq!(
            pool.readback_vram_gpu_dirty_page_with_copy(key0, |_, _, _| {
                called = true;
            }),
            Some(false)
        );
        assert!(!called, "gpu_written_4k_mask == 0 must skip copy_out instead of widening to 0xFFFF");

        // 2. Mark BOTH page 0 (already resident) and page 1 (not yet promoted) as GPU-writable.
        let (detached, detached_canons) = pool.mark_gpu_writable_range(base, 2 * GUEST_PAGE_SIZE);
        assert_eq!(detached.len(), 2, "both guest aliases of resident page 0 must detach");
        assert_eq!(detached_canons, vec![hp0]);
        assert!(pool.is_gpu_write_excluded(key0));
        assert!(pool.is_gpu_write_excluded(key1));
        assert_eq!(pool.page_backing(key0), None);
        assert_eq!(pool.page_backing(key1), None);

        // 3. Subsequent promotion with explicit_buffer == true MUST NOT promote either page.
        begin_oneoff();
        let blocked = pool.record_promote_pages_dma_ex(
            cmd,
            &[(hp0, true), (hp1, true)],
            &|hp| vec![610 + (hp - hp0) as u32],
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert!(blocked.is_empty(), "gpu_write_excluded must block even explicit_buffer == true");
        assert_eq!(pool.page_backing(key0), None);
        assert_eq!(pool.page_backing(key1), None);

        // 4. `remap_bind_phys_run` must also skip excluded pages so they stay on host-import.
        let resolved: Vec<_> = (0..2u64)
            .map(|i| host_mem.resolve_buffer_for_remap(base + i * GUEST_PAGE_SIZE, GUEST_PAGE_SIZE))
            .collect();
        let mut copies = Vec::new();
        let (bound, extra) = pool.remap_bind_phys_run(620, hp0, &resolved, &|_| Vec::new(), &mut copies);
        assert!(bound.iter().all(|b| b.is_none()));
        assert!(extra.is_empty());
        assert!(copies.is_empty());

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        drop(host_mem);
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn multi_alias_pool_promotion_redirects_all_mapped_section_aliases_to_one_rebar_slot() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);

        let mut backing = vec![0u8; (3 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let off = (base - raw_base) as usize;
        backing[off..off + GUEST_PAGE_SIZE as usize].fill(0x9C);
        host_mem.import_region(&vk, base as *const u8, GUEST_PAGE_SIZE as usize).unwrap();

        // Simulate canonical `cpu_view` page (`canon_hp`) + two mapped section-view aliases
        // (`alias_a_hp` backed by `base`, and `alias_b_hp` at another VA) resolving to one key.
        let alias_a_hp = base >> GUEST_PAGE_SHIFT;
        let canon_hp = 0x5500u64;
        let alias_b_hp = 0x6600u64;
        let mut cfg = VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20);
        cfg.canonical_page_resolver = Some(Arc::new(move |raw_hp| {
            if raw_hp == alias_a_hp || raw_hp == alias_b_hp || raw_hp == canon_hp {
                PhysicalPageKey(canon_hp)
            } else {
                PhysicalPageKey(raw_hp)
            }
        }));
        let pool = VramMirrorPool::new_with_config(&vk, cfg);
        assert!(pool.is_enabled());
        pool.set_alias_host_pages_resolver(Arc::new(move |key| {
            if key == PhysicalPageKey(canon_hp) {
                vec![canon_hp, alias_a_hp, alias_b_hp]
            } else {
                vec![key.0]
            }
        }));

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        // Promote ONLY via `alias_a_hp`; all 3 guest pages (across `alias_a_hp`, `alias_b_hp`,
        // and `canon_hp`) must immediately bind to the single ReBAR slot!
        let updates = pool.record_promote_pages_dma_ex(
            cmd,
            &[(alias_a_hp, true)],
            &|hp| {
                if hp == alias_a_hp {
                    vec![700]
                } else if hp == alias_b_hp {
                    vec![710]
                } else if hp == canon_hp {
                    vec![720]
                } else {
                    Vec::new()
                }
            },
            &|h, l| host_mem.resolve_buffer_for_remap(h, l),
        );
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();

        assert_eq!(updates.len(), 3, "all mapped section aliases + canonical page must bind together");
        let bda0 = updates[0].1;
        assert!(updates.iter().all(|&(_, b)| b == bda0), "every alias must share the exact same ReBAR BDA");
        let gps: Vec<u32> = updates.iter().map(|&(gp, _)| gp).collect();
        assert!(gps.contains(&700) && gps.contains(&710) && gps.contains(&720));
        assert_eq!(pool.stats().rebar_live_pages, 1);

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        drop(host_mem);
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn high_window_mark_gpu_writable_guest_range_detaches_and_excludes_passively_promoted_pages() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut host_mem = HostMemoryImporter::new(&vk);
        let mut backing = vec![0u8; (4 * GUEST_PAGE_SIZE) as usize];
        let raw_base = backing.as_ptr() as u64;
        let base = raw_base.next_multiple_of(GUEST_PAGE_SIZE);
        let off = (base - raw_base) as usize;
        backing[off..off + GUEST_PAGE_SIZE as usize].fill(0x33);
        backing[off + GUEST_PAGE_SIZE as usize..off + 2 * GUEST_PAGE_SIZE as usize].fill(0x44);
        host_mem.import_region(&vk, base as *const u8, (2 * GUEST_PAGE_SIZE) as usize).unwrap();

        let hp0 = base >> GUEST_PAGE_SHIFT;
        let hp1 = hp0 + 1;
        let key0 = PhysicalPageKey(hp0);
        let key1 = PhysicalPageKey(hp1);
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());

        // 1. Passively promote Pool #2 page 0 into ReBAR via `remap_bind_phys_run` at a high-window
        //    guest page (`HIGH_FIRST + 32`), mimicking `CopyPageMappingsBatchX`.
        let hi_gp = HIGH_FIRST + 32;
        let hi_gva = (hi_gp as u64) << GUEST_PAGE_SHIFT;
        let resolved0 = vec![host_mem.resolve_buffer_for_remap(base, GUEST_PAGE_SIZE)];
        let mut copies = Vec::new();
        let (bound0, _) = pool.remap_bind_phys_run(hi_gp, hp0, &resolved0, &|_| Vec::new(), &mut copies);
        assert!(bound0[0].is_some(), "page 0 must passively promote into ReBAR under high-window guest page");
        assert_eq!(pool.page_backing(key0), Some(MirrorBacking::Rebar));

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        record_dma_copies_with_barriers(&vk.device, cmd, &copies);
        let (slot_buf, slot_off, _) = pool.resolve_guest_bda_range(hi_gva, GUEST_PAGE_SIZE).unwrap();
        unsafe {
            vk.device.cmd_fill_buffer(cmd, slot_buf, slot_off, 4096, 0xA1B2_C3D4);
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            vk.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert_eq!(pool.mark_gpu_write_guest_range(hi_gva, 4096), vec![(hp0, 0x0001)]);

        // 2. Call `mark_gpu_writable_guest_range_with_flush` on `[hi_gva .. hi_gva + 2*64K)`:
        //    must flush slice 0 of page 0, detach page 0, exclude `key0`, and record `hi_gp+1`
        //    as GPU-writable so a subsequent passive remap of page 1 into `hi_gp+1` is blocked.
        let flushed = std::sync::Mutex::new(Vec::<(u64, u16, u32)>::new());
        let (detached, canons) = pool.mark_gpu_writable_guest_range_with_flush(
            hi_gva,
            2 * GUEST_PAGE_SIZE,
            Some(&|key, bytes, _base, mask| {
                let first_dw = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
                flushed.lock().unwrap().push((key.0, mask, first_dw));
            }),
        );
        assert_eq!(detached, vec![(hi_gp, hp0)]);
        assert_eq!(canons, vec![hp0]);
        assert_eq!(*flushed.lock().unwrap(), vec![(hp0, 0x0001, 0xA1B2_C3D4)]);
        assert!(pool.is_gpu_write_excluded(key0));
        assert_eq!(pool.page_backing(key0), None);

        // 3. Subsequent `remap_bind_phys_run` mapping page 1 into `hi_gp + 1` must NOT promote it.
        let resolved1 = vec![host_mem.resolve_buffer_for_remap(base + GUEST_PAGE_SIZE, GUEST_PAGE_SIZE)];
        let mut copies1 = Vec::new();
        let (bound1, _) = pool.remap_bind_phys_run(hi_gp + 1, hp1, &resolved1, &|_| Vec::new(), &mut copies1);
        assert!(bound1[0].is_none(), "excluded high-window guest page must block passive promotion");
        assert!(copies1.is_empty());
        assert!(pool.is_gpu_write_excluded(key1));
        assert_eq!(pool.page_backing(key1), None);

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        drop(host_mem);
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn readback_preserves_concurrent_newer_producing_epoch_and_slice_mask() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());

        let base = 0x2000_0000u64;
        let hp = base >> GUEST_PAGE_SHIFT;
        let key = PhysicalPageKey(hp);
        let init = vec![0x7Au8; GUEST_PAGE_SIZE as usize];
        let updates = pool.mirror_full_host_pages(base, &init, &|_| vec![740]);
        assert_eq!(updates.len(), 1);

        // Case 1: Concurrent newer GPU write claim (`on_submit` bumps `producing_epoch`) arrives
        // while `readback_vram_gpu_dirty_page_with_copy` is executing its `copy_out` callback.
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        let demoted = pool.readback_vram_gpu_dirty_page_with_copy(key, |_staged, _base, mask| {
            assert_eq!(mask, 0x0001);
            pool.on_submit(0);
            assert!(pool.mark_gpu_write_4k_slices(key, 1u16 << 3));
        });
        assert_eq!(demoted, Some(false), "newer producing_epoch must not demote with older staged bytes");
        assert_eq!(
            pool.page_owner_state(key),
            Some(PageOwnerState::VramGpuDirty),
            "newer producing_epoch must preserve VramGpuDirty"
        );
        assert_ne!(
            pool.page_gpu_written_mask(key) & (1u16 << 3),
            0,
            "newer GPU write slice bit must be preserved"
        );

        // Case 2: Same-epoch partial mask expansion: slice 1 is claimed during readback of slice 0.
        // Clear to clean first, then mark slice 0 only.
        assert!(pool.clear_gpu_dirty_for_full_overwrite(key));
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        let demoted2 = pool.readback_vram_gpu_dirty_page_with_copy(key, |_staged, _base, mask| {
            assert_eq!(mask, 0x0001);
            // Same epoch (`on_submit` not called), additional slice 2 claimed concurrently.
            assert!(pool.mark_gpu_write_4k_slices(key, 1u16 << 2));
        });
        assert_eq!(demoted2, Some(false));
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));
        assert_eq!(
            pool.page_gpu_written_mask(key),
            1u16 << 2,
            "only snapshotted slice 0 clears; concurrently claimed slice 2 remains dirty"
        );

        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn private_vram_gpu_dirty_eviction_and_detach_flush_only_gpu_mask_slices() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        // Simulate a private Tier 1 page where slice 0 is GPU-written (`0xDEAD_BEEF`) and
        // sibling slice 1 has live CPU bytes (`0x5566_7788`) that MUST NOT be clobbered!
        let mut shadow_a = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        let mut shadow_b = vec![0x22u8; GUEST_PAGE_SIZE as usize];
        let va_a = 0x3000_0000u64;
        let va_b = 0x3001_0000u64;
        let key_a = PhysicalPageKey(va_a >> GUEST_PAGE_SHIFT);
        let key_b = PhysicalPageKey(va_b >> GUEST_PAGE_SHIFT);

        assert_eq!(pool.mirror_full_host_pages(va_a, &shadow_a, &|_| vec![750]).len(), 1);
        assert_eq!(pool.mirror_full_host_pages(va_b, &shadow_b, &|_| vec![751]).len(), 1);

        // GPU fills ONLY slice 0 (bytes 0..4096) on both pages.
        let (buf_a, off_a, _) = pool.resolve_bda_range(va_a, GUEST_PAGE_SIZE).unwrap();
        let (buf_b, off_b, _) = pool.resolve_bda_range(va_b, GUEST_PAGE_SIZE).unwrap();
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.cmd_fill_buffer(cmd, buf_a, off_a, 4096, 0xDEAD_BEEF);
            vk.device.cmd_fill_buffer(cmd, buf_b, off_b, 4096, 0xCAFE_BABE);
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            vk.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert!(pool.mark_gpu_write_4k_slices(key_a, 0x0001));
        assert!(pool.mark_gpu_write_4k_slices(key_b, 0x0001));

        // Sibling slice 1 (bytes 4096..8192) receives newer CPU writes in Host Shadow.
        shadow_a[4096..4100].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        shadow_b[4096..4100].copy_from_slice(&0x99AA_BBCCu32.to_le_bytes());

        // 1. Detach-flush on `va_a`: callback receives `gpu_mask == 0x0001`, writes ONLY slice 0!
        let shadow_a_cell = std::sync::Mutex::new(&mut shadow_a);
        let (det, _) = pool.mark_gpu_writable_range_with_flush(
            va_a,
            GUEST_PAGE_SIZE,
            Some(&|_key, gpu_bytes, _base, gpu_mask| {
                assert_eq!(gpu_mask, 0x0001);
                let mut dst = shadow_a_cell.lock().unwrap();
                VramMirrorPool::for_each_4k_run(gpu_mask, |start, count| {
                    let off = start * 4096;
                    let len = count * 4096;
                    dst[off..off + len].copy_from_slice(&gpu_bytes[off..off + len]);
                });
            }),
        );
        assert_eq!(det.len(), 1);
        assert_eq!(u32::from_le_bytes(shadow_a[0..4].try_into().unwrap()), 0xDEAD_BEEF);
        assert_eq!(
            u32::from_le_bytes(shadow_a[4096..4100].try_into().unwrap()),
            0x5566_7788,
            "detach-flush must NOT clobber sibling CPU 4 KiB slice 1"
        );

        // 2. Eviction flush on `va_b`: callback receives `gpu_mask == 0x0001`, writes ONLY slice 0!
        let shadow_b_cell = std::sync::Mutex::new(&mut shadow_b);
        let (evicted, _) = pool.evict_rebar_pages_to_spill(
            1,
            &|_key, _dst| false,
            &|_key, gpu_bytes, _base, gpu_mask| {
                assert_eq!(gpu_mask, 0x0001);
                let mut dst = shadow_b_cell.lock().unwrap();
                VramMirrorPool::for_each_4k_run(gpu_mask, |start, count| {
                    let off = start * 4096;
                    let len = count * 4096;
                    dst[off..off + len].copy_from_slice(&gpu_bytes[off..off + len]);
                });
            },
        );
        assert_eq!(evicted.len(), 1);
        assert_eq!(u32::from_le_bytes(shadow_b[0..4].try_into().unwrap()), 0xCAFE_BABE);
        assert_eq!(
            u32::from_le_bytes(shadow_b[4096..4100].try_into().unwrap()),
            0x99AA_BBCC,
            "eviction flush must NOT clobber sibling CPU 4 KiB slice 1"
        );

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn sparse_spill_readback_return_value_and_epoch_guards() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());
        pool.set_sparse_va_enabled(true);

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let init = vec![0x33u8; GUEST_PAGE_SIZE as usize];

        // Case A: Non-pinned (`HostClean`, LRU-evicted) Spill Slab page -> readback must return
        // `Some(false)` and transition cleanly to `HostClean` (never falsely reporting `PinnedHost`).
        let va_a = 0x4100_0000u64;
        let key_a = PhysicalPageKey(va_a >> GUEST_PAGE_SHIFT);
        assert_eq!(pool.mirror_full_host_pages(va_a, &init, &|_| vec![760]).len(), 1);
        let (ev_a, _) = pool.evict_rebar_pages_to_spill(1, &|_, _| false, &|_, _, _, _| {});
        assert_eq!(ev_a.len(), 1);
        assert_eq!(pool.page_backing(key_a), Some(MirrorBacking::Spill));
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::HostClean));
        let (buf_a, off_a, _) = pool.resolve_bda_range(va_a, GUEST_PAGE_SIZE).unwrap();
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.cmd_fill_buffer(cmd, buf_a, off_a, 4096, 0xA1A2_A3A4);
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        assert!(pool.mark_gpu_write_4k_slices(key_a, 0x0001));
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::VramGpuDirty));

        let mut got_a = 0u32;
        let demoted_a = pool
            .readback_vram_gpu_dirty_page_with_copy(key_a, |bytes, _base, mask| {
                assert_eq!(mask, 0x0001);
                got_a = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            })
            .expect("Spill HostClean readback must succeed");
        assert_eq!(got_a, 0xA1A2_A3A4);
        assert!(!demoted_a, "HostClean Spill page readback must return Some(false), not Some(true)");
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::HostClean));
        assert_eq!(pool.page_gpu_written_mask(key_a), 0);

        // Case B: Genuine `PinnedHost` (auto-demoted) Spill Slab page with concurrent newer
        // `producing_epoch` arriving mid-readback -> must return `Some(false)` and preserve
        // `VramGpuDirty` + newer slice mask.
        let va_b = 0x4101_0000u64;
        let key_b = PhysicalPageKey(va_b >> GUEST_PAGE_SHIFT);
        assert_eq!(pool.mirror_full_host_pages(va_b, &init, &|_| vec![761]).len(), 1);
        assert!(pool.demote_to_pinned_host(key_b, &init, true).is_some());
        assert!(pool.is_pinned_host(key_b));
        assert!(pool.mark_gpu_write_4k_slices(key_b, 0x0001));

        let demoted_b_race = pool
            .readback_vram_gpu_dirty_page_with_copy(key_b, |_bytes, _base, mask| {
                assert_eq!(mask, 0x0001);
                pool.on_submit(0);
                assert!(pool.mark_gpu_write_4k_slices(key_b, 1u16 << 2));
            })
            .expect("Spill readback during concurrent newer epoch must succeed");
        assert!(
            !demoted_b_race,
            "Spill readback superseded by newer producing_epoch must return Some(false)"
        );
        assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::VramGpuDirty));
        assert_ne!(
            pool.page_gpu_written_mask(key_b) & (1u16 << 2),
            0,
            "newer producing_epoch slice bit must be preserved"
        );

        // Case C: Unsubmitted `producing_epoch > submitted_epoch` must NOT clear
        // `gpu_written_4k_mask` or report `PinnedHost` until `on_submit` advances `submitted_epoch`.
        assert!(pool.clear_gpu_dirty_for_full_overwrite(key_b));
        assert!(pool.mark_gpu_write_4k_slices_unsubmitted(key_b, 1u16 << 4));
        let demoted_b_unsub = pool
            .readback_vram_gpu_dirty_page_with_copy(key_b, |_bytes, _base, mask| {
                assert_eq!(mask, 1u16 << 4);
            })
            .expect("readback with unsubmitted producing_epoch must succeed without clearing");
        assert!(
            !demoted_b_unsub,
            "unsubmitted producing_epoch must keep VramGpuDirty and return Some(false)"
        );
        assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::VramGpuDirty));
        assert_eq!(pool.page_gpu_written_mask(key_b), 1u16 << 4);

        // Once the producing submission lands (`on_submit`), readback cleanly transitions the
        // genuine `PinnedHost` Spill page to `PinnedHost` and returns `Some(true)`.
        pool.on_submit(1);
        let demoted_b_clean = pool
            .readback_vram_gpu_dirty_page_with_copy(key_b, |_bytes, _base, mask| {
                assert_eq!(mask, 1u16 << 4);
            })
            .expect("post-submit Spill readback must succeed");
        assert!(
            demoted_b_clean,
            "pinned Spill page cleanly flushed on latest submitted epoch must return Some(true)"
        );
        assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::PinnedHost));
        assert_eq!(pool.page_gpu_written_mask(key_b), 0);

        // Case D: `HAMLET_SPARSE_VA=0` rollback parity when `gpu_written_4k_mask == 0`.
        pool.set_sparse_va_enabled(false);
        let va_c = 0x4102_0000u64;
        let key_c = PhysicalPageKey(va_c >> GUEST_PAGE_SHIFT);
        assert_eq!(pool.mirror_full_host_pages(va_c, &init, &|_| vec![762]).len(), 1);
        assert_eq!(
            pool.readback_vram_gpu_dirty_page_with_copy(key_c, |_, _, _| panic!("must not copy")),
            Some(false)
        );

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn migrate_gpu_writable_already_spill_syncs_and_preserves_newer_epoch() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());
        pool.set_sparse_va_enabled(true);

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let init = vec![0x44u8; GUEST_PAGE_SIZE as usize];
        let va = 0x4200_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        assert!(pool.place_in_spill_slab(key, &init, &[770]).is_some());
        let (buf, off, _) = pool.resolve_bda_range(va, GUEST_PAGE_SIZE).unwrap();

        // Submit GPU write to `vk.graphics_queue` WITHOUT waiting on the host first, so
        // `migrate_gpu_writable_to_spill_sparse` must synchronize via its own queue-ordered
        // `ALL_COMMANDS -> HOST_READ` barrier + fence wait.
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.cmd_fill_buffer(cmd, buf, off, 4096, 0x5A5B_5C5D);
            vk.device.end_command_buffer(cmd).unwrap();
        }
        let cb_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cb_info)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            unsafe { vk.device.queue_submit2(*q, &submit, vk::Fence::null()) }.unwrap();
            pool.on_submit(0);
        }
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));

        // 1. Concurrent newer `producing_epoch` arrives during flush callback: must synchronize
        //    and deliver `0x5A5B_5C5D` cleanly, yet preserve `VramGpuDirty` + newer slice bit 5
        //    and NOT disarm `key.0`.
        let flushed_word = std::sync::Mutex::new(0u32);
        let (_det1, disarmed1) = pool.mark_gpu_writable_range_with_flush(
            va,
            GUEST_PAGE_SIZE,
            Some(&|_k, gpu_bytes, _base, mask| {
                assert_eq!(mask, 0x0001);
                *flushed_word.lock().unwrap() = u32::from_le_bytes(gpu_bytes[0..4].try_into().unwrap());
                pool.on_submit(1);
                assert!(pool.mark_gpu_write_4k_slices(key, 1u16 << 5));
            }),
        );
        assert_eq!(*flushed_word.lock().unwrap(), 0x5A5B_5C5D);
        assert!(
            disarmed1.is_empty(),
            "must NOT disarm PAGE_NOACCESS when a newer producing_epoch arrived mid-flush"
        );
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));
        assert_ne!(pool.page_gpu_written_mask(key) & (1u16 << 5), 0);

        // 2. Subsequent flush on the latest epoch cleanly clears the remaining mask, transitions
        //    non-pinned `gpu_write_excluded` Spill page to `HostClean` (NOT `PinnedHost`!), and
        //    returns `key.0` in `disarmed`.
        let mut saw_bit5 = false;
        let saw_bit5_cell = std::sync::Mutex::new(&mut saw_bit5);
        let (_det2, disarmed2) = pool.mark_gpu_writable_range_with_flush(
            va,
            GUEST_PAGE_SIZE,
            Some(&|_k, gpu_bytes, _base, mask| {
                assert_eq!(u32::from_le_bytes(gpu_bytes[0..4].try_into().unwrap()), 0x5A5B_5C5D);
                if (mask & (1u16 << 5)) != 0 {
                    **saw_bit5_cell.lock().unwrap() = true;
                }
            }),
        );
        assert!(saw_bit5);
        assert_eq!(disarmed2, vec![key.0]);
        assert!(!pool.is_pinned_host(key));
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::HostClean));
        assert_eq!(pool.page_gpu_written_mask(key), 0);

        unsafe {
            let _ = vk.device.device_wait_idle();
            vk.device.destroy_command_pool(cmd_pool, None);
        }
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn diff_only_gpu_readback_preserves_concurrent_cpu_heap_bytes_in_same_4k_slice() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());
        pool.set_sparse_va_enabled(true);

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        // Simulate a 64 KiB `ADOPTED` page in a native Spill Slab containing BOTH a GPU UAV buffer
        // at bytes `[0..16]` and unrelated title CPU heap bookkeeping at bytes `[64..80]` (inside
        // the EXACT same 4 KiB slice 0!).
        let va = 0x4300_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let mut host_shadow = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        host_shadow[64..80].fill(0xAA); // initial pre-submit CPU heap bytes
        let _ = pool.mark_gpu_writable_range(va, GUEST_PAGE_SIZE);
        assert!(
            pool.ensure_native_backing_for_page(key.0, &[780], true, &|dst| {
                dst.copy_from_slice(&host_shadow);
                true
            })
            .is_some()
        );
        assert_eq!(pool.page_backing(key), Some(MirrorBacking::Spill));

        // 1. Capture exact pre-submit baseline BEFORE GPU submits work.
        pool.capture_gpu_write_baseline(key, 0x0001);

        // 2. GPU writes `[0..16]` (`0xDEADBEEF`) into Spill slot, while CPU concurrently mutates
        //    heap bookkeeping `[64..80]` (`0x77`) in Host Shadow inside the exact same 4 KiB slice!
        let (buf, off, _) = pool.resolve_bda_range(va, GUEST_PAGE_SIZE).unwrap();
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.cmd_fill_buffer(cmd, buf, off, 16, 0xDEAD_BEEF);
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_submit(0);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));

        // Concurrent title CPU heap write at `[64..80]` (same 4 KiB slice 0!).
        let cpu_heap_pat: [u8; 16] = [
            0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77,
            0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0x7F,
        ];
        host_shadow[64..80].copy_from_slice(&cpu_heap_pat);

        // 3. Diff-only readback writes ONLY GPU-changed bytes `[0..16]` to Host Shadow while
        //    preserving concurrent CPU heap bytes `[64..80]` bit-for-bit!
        let mut diff_runs_written = 0usize;
        let demoted = pool
            .readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
                assert_eq!(mask, 0x0001);
                assert!(baseline.is_some(), "pre-submit baseline must be supplied to readback callback");
                VramMirrorPool::for_each_diff_run(staged, baseline, mask, |run_off, bytes| {
                    diff_runs_written += 1;
                    host_shadow[run_off..run_off + bytes.len()].copy_from_slice(bytes);
                });
            })
            .expect("diff-only Spill readback must succeed");
        assert!(!demoted, "non-pinned gpu_write_excluded Spill page must stay fault-driven (HostClean)");
        assert_eq!(diff_runs_written, 1, "only the single 16-byte GPU-written span [0..16] should diff");
        for i in 0..4 {
            assert_eq!(
                u32::from_le_bytes(host_shadow[i * 4..(i + 1) * 4].try_into().unwrap()),
                0xDEAD_BEEF,
                "GPU-written dword {i} at [0..16] must land in Host Shadow"
            );
        }
        assert_eq!(
            &host_shadow[64..80],
            &cpu_heap_pat,
            "concurrent CPU heap bytes [64..80] in same 4 KiB slice must be preserved bit-for-bit"
        );
        assert!(
            host_shadow[16..64].iter().all(|&b| b == 0x11),
            "untouched sibling bytes [16..64] must remain unchanged"
        );

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn gpu_write_excluded_spill_pages_stay_fault_tracked_and_out_of_pinned_host() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        assert!(pool.is_enabled());
        pool.set_sparse_va_enabled(true);

        // 1. Pre-excluded `gpu_write_excluded` page placed via `ensure_native_backing_for_page`
        //    allocates in Spill, stays `HostClean` (NOT `PinnedHost`), stays OUT of
        //    `pinned_host_pages` and `newly_demoted_pinned`, and enters `newly_promoted_rebar`
        //    for fault-driven Tier 3 tracking!
        let backing_a = vec![0x22u8; (2 * GUEST_PAGE_SIZE) as usize];
        let raw_a = backing_a.as_ptr() as u64;
        let va_a = raw_a.next_multiple_of(GUEST_PAGE_SIZE);
        let off_a = (va_a - raw_a) as usize;
        let key_a = PhysicalPageKey(va_a >> GUEST_PAGE_SHIFT);
        let _ = pool.mark_gpu_writable_range(va_a, GUEST_PAGE_SIZE);
        assert!(
            pool.ensure_native_backing_for_page(key_a.0, &[790], true, &|dst| {
                dst.copy_from_slice(&backing_a[off_a..off_a + GUEST_PAGE_SIZE as usize]);
                true
            })
            .is_some()
        );
        assert_eq!(pool.page_backing(key_a), Some(MirrorBacking::Spill));
        assert_eq!(pool.page_owner_state(key_a), Some(PageOwnerState::HostClean));
        assert!(!pool.is_pinned_host(key_a), "gpu_write_excluded must NOT enter pinned_host_pages");
        assert!(
            pool.take_newly_demoted_pages().is_empty(),
            "gpu_write_excluded must NOT enter newly_demoted_pinned / tier3_hot_slots"
        );
        assert_eq!(
            pool.take_newly_promoted_rebar_pages(),
            vec![key_a.0],
            "non-pinned Spill page must queue for fault-driven Tier 3 arming"
        );

        // 2. Migrating a live ReBAR page to Spill via `mark_gpu_writable_range_with_flush` also
        //    keeps it `HostClean`, out of `pinned_host_pages` and `newly_demoted_pinned`, and
        //    writable via BOTH Tier 1 (`sync_dirty_4k_slices_from_slice`) and Tier 3 (`sync_tier3_page`)!
        let mut backing_b = vec![0x33u8; (2 * GUEST_PAGE_SIZE) as usize];
        let raw_b = backing_b.as_ptr() as u64;
        let va_b = raw_b.next_multiple_of(GUEST_PAGE_SIZE);
        let off_b = (va_b - raw_b) as usize;
        let key_b = PhysicalPageKey(va_b >> GUEST_PAGE_SHIFT);
        assert_eq!(
            pool.mirror_full_host_pages(va_b, &backing_b[off_b..off_b + GUEST_PAGE_SIZE as usize], &|_| vec![791]).len(),
            1
        );
        let _ = pool.take_newly_promoted_rebar_pages();
        assert_eq!(pool.page_backing(key_b), Some(MirrorBacking::Rebar));
        let _ = pool.mark_gpu_writable_range(va_b, GUEST_PAGE_SIZE);
        assert_eq!(pool.page_backing(key_b), Some(MirrorBacking::Spill));
        assert_eq!(pool.page_owner_state(key_b), Some(PageOwnerState::HostClean));
        assert!(!pool.is_pinned_host(key_b));
        assert!(pool.take_newly_demoted_pages().is_empty());
        assert_eq!(pool.take_newly_promoted_rebar_pages(), vec![key_b.0]);
        assert_eq!(pool.stats().owner_pinned_host, 0);

        // Tier 1 4 KiB slice upload updates Spill slot cleanly.
        backing_b[off_b..off_b + 4096].fill(0x55);
        assert_eq!(
            pool.sync_dirty_4k_slices_from_slice(
                key_b.0,
                &backing_b[off_b..off_b + GUEST_PAGE_SIZE as usize],
                0x0001
            ),
            1
        );
        let mut rb = vec![0u8; 8192];
        assert!(pool.overlay_mirrored_reads(va_b, &mut rb));
        assert!(rb[0..4096].iter().all(|&b| b == 0x55));
        assert!(rb[4096..8192].iter().all(|&b| b == 0x33));

        // Tier 3 fault-driven full-page sync (`sync_tier3_page`) updates Spill slot cleanly.
        backing_b[off_b + 4096..off_b + 8192].fill(0x66);
        assert!(unsafe { pool.sync_tier3_page(key_b.0) });
        assert!(pool.overlay_mirrored_reads(va_b, &mut rb));
        assert!(rb[0..4096].iter().all(|&b| b == 0x55));
        assert!(rb[4096..8192].iter().all(|&b| b == 0x66));

        pool.destroy();
        drop(backing_a);
        drop(backing_b);
        vk.validation.assert_clean().unwrap();
    }

    /// M7-V2.5b vertex spikes: a hot (`PAGE_READWRITE`, never fault-tracked) pool page that the
    /// GPU partially wrote stays `VramGpuDirty` until readback. Tier 3 sync must keep uploading its
    /// CPU-owned 4 KiB slices (per-frame title writes such as bone palettes) without touching the
    /// GPU-written slices, or the GPU keeps reading stale CPU data.
    #[test]
    fn tier3_sync_uploads_cpu_slices_of_gpu_dirty_pool_page() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        let mut backing = vec![0x33u8; (2 * GUEST_PAGE_SIZE) as usize];
        let raw = backing.as_ptr() as u64;
        let va = raw.next_multiple_of(GUEST_PAGE_SIZE);
        let off = (va - raw) as usize;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        assert_eq!(
            pool.mirror_full_host_pages(va, &backing[off..off + GUEST_PAGE_SIZE as usize], &|_| vec![795]).len(),
            1
        );
        pool.on_submit(0);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));

        // Host Shadow: GPU-written slice 0 is stale (must NOT be uploaded); CPU slice 1 is new.
        backing[off..off + 4096].fill(0x99);
        backing[off + 4096..off + 8192].fill(0x77);
        assert!(
            unsafe { pool.sync_tier3_page(key.0) },
            "CPU-owned slices of a VramGpuDirty pool page must be uploaded"
        );
        let mut slot_ok = false;
        let res = pool.readback_vram_gpu_dirty_page_with_copy(key, |gpu_bytes, _, gpu_mask| {
            assert_eq!(gpu_mask, 0x0001);
            slot_ok = gpu_bytes[..4096].iter().all(|&b| b == 0x33)
                && gpu_bytes[4096..8192].iter().all(|&b| b == 0x77)
                && gpu_bytes[8192..].iter().all(|&b| b == 0x33);
        });
        assert!(res.is_some());
        assert!(slot_ok, "slot must hold GPU slice 0 untouched and CPU slice 1 uploaded");

        pool.destroy();
        drop(backing);
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn sparse_image_excluded_backs_in_spill_host_clean_and_promotes_to_rebar_on_explicit() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);

        // 1. In sparse mode, passive `ensure_native_backing_for_page` on an `image_excluded` page
        //    must back it in a `HOST_CACHED` Spill Slab (`HostClean`, NOT ReBAR, NOT `PinnedHost`),
        //    queuing it for fault-driven Tier 3 tracking rather than leaving it `VK_NULL_HANDLE`.
        let key_img = PhysicalPageKey(0x2150);
        let gp_img: u32 = 810;
        pool.mark_image_excluded_range(key_img.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
        let b_passive = pool
            .ensure_native_backing_for_page(key_img.0, &[gp_img], false, &|dst| {
                dst.fill(0x5C);
                true
            })
            .expect("sparse passive ensure on image_excluded page must back in Spill, not None");
        assert_eq!(b_passive.backing, MirrorBacking::Spill);
        assert_eq!(pool.page_backing(key_img), Some(MirrorBacking::Spill));
        assert_eq!(pool.page_owner_state(key_img), Some(PageOwnerState::HostClean));
        assert!(!pool.is_pinned_host(key_img));
        assert!(pool.take_newly_demoted_pages().is_empty());
        assert_eq!(pool.take_newly_promoted_rebar_pages(), vec![key_img.0]);
        let binds_passive = pool.take_pending_sparse_binds();
        assert_eq!(binds_passive.len(), 1);
        assert_eq!(binds_passive[0].guest_page, gp_img);
        assert_eq!(binds_passive[0].binding, Some(b_passive));

        // 2. Explicit buffer promotion (`explicit_buffer = true`) upgrades that `HostClean` Spill
        //    page cleanly to ReBAR (`VramClean`), preserving its contents and emitting a rebind.
        let b_explicit = pool
            .ensure_native_backing_for_page(key_img.0, &[gp_img], true, &|_| {
                panic!("upgrade from resident Spill page must copy from Spill without re-calling load_page");
            })
            .expect("explicit buffer promotion must upgrade image_excluded Spill page to ReBAR");
        assert_eq!(b_explicit.backing, MirrorBacking::Rebar);
        assert_eq!(pool.page_backing(key_img), Some(MirrorBacking::Rebar));
        assert_eq!(pool.page_owner_state(key_img), Some(PageOwnerState::VramClean));
        let binds_explicit = pool.take_pending_sparse_binds();
        assert_eq!(binds_explicit.len(), 1);
        assert_eq!(binds_explicit[0].guest_page, gp_img);
        assert_eq!(binds_explicit[0].binding, Some(b_explicit));
        let mut check = [0u8; 16];
        assert!(pool.overlay_mirrored_reads(key_img.0 << GUEST_PAGE_SHIFT, &mut check));
        assert_eq!(check, [0x5Cu8; 16]);

        // 3. Legacy mode (`sparse_tracking == false`) keeps returning `None` on passive
        //    `image_excluded` ensure so `HAMLET_SPARSE_VA=0` falls back to external host memory.
        pool.set_sparse_va_enabled(false);
        let key_legacy = PhysicalPageKey(0x2151);
        pool.mark_image_excluded_range(key_legacy.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
        assert!(
            pool.ensure_native_backing_for_page(key_legacy.0, &[811], false, &|dst| {
                dst.fill(0xAA);
                true
            })
            .is_none(),
            "legacy mode passive ensure on image_excluded page must still return None"
        );

        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn sync_padded_host_view_spill_compares_last_host_bytes_and_never_clobbers_gpu_writes() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);
        // Route padded views to `HOST_CACHED` Spill Slabs without marking them `gpu_write_excluded`
        // so we can directly verify `last_host_bytes` diffing against simulated GPU writes.
        pool.set_trackable_page_resolver(Arc::new(|_| false));

        let host_addr = (0x2200u64 << GUEST_PAGE_SHIFT) + 0x100;
        let gp: u32 = 820;
        let initial_host = vec![0x11u8; 4096];
        let binding = pool
            .allocate_padded_host_view(gp, host_addr, &initial_host)
            .expect("allocate Spill padded view");
        assert_eq!(binding.backing, MirrorBacking::Spill);

        // Simulate a GPU write landing directly in the `HOST_CACHED` Spill slot.
        let gpu_bytes = vec![0xABu8; 4096];
        {
            let inner = pool.inner.write().unwrap();
            let view = inner.padded_views.get(&gp).expect("padded view present");
            let spill_ptr = view.slot.ptr.spill_read_ptr().expect("Spill slot ptr") as *mut u8;
            // SAFETY: exclusive `inner.write()` lock on live 64 KiB `HOST_CACHED` Spill slot.
            unsafe { std::ptr::copy_nonoverlapping(gpu_bytes.as_ptr(), spill_ptr, gpu_bytes.len()) };
        }

        // Unchanged Host Shadow bytes MUST compare against `last_host_bytes` (NOT Spill slot)
        // -> return `false` and preserve GPU writes in the Spill slot!
        assert!(
            !pool.sync_padded_host_view(gp, &initial_host),
            "unchanged Host Shadow must NOT overwrite GPU writes in a Spill padded slot"
        );
        let mut readback = vec![0u8; 4096];
        assert!(pool.overlay_mirrored_reads(host_addr, &mut readback));
        assert_eq!(readback, gpu_bytes, "GPU writes in Spill padded slot must survive unchanged host sync");

        // When Host Shadow genuinely changes (non-GPU-writable view), sync updates the slot.
        let host_v2 = vec![0x22u8; 4096];
        assert!(pool.sync_padded_host_view(gp, &host_v2));
        assert!(pool.overlay_mirrored_reads(host_addr, &mut readback));
        assert_eq!(readback, host_v2);

        // Once marked GPU-writable (`gpu_write_excluded`, NOT `VramGpuDirty`):
        // - unchanged Host Shadow bytes still preserve GPU writes,
        // - CPU-side changes in a subrange refresh cleanly without clobbering untouched GPU bytes!
        let _ = pool.mark_gpu_writable_range(host_addr, 4096);
        let gpu_bytes_2 = vec![0xCDu8; 4096];
        {
            let inner = pool.inner.write().unwrap();
            let view = inner.padded_views.get(&gp).expect("padded view present");
            let spill_ptr = view.slot.ptr.spill_read_ptr().expect("Spill slot ptr") as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(gpu_bytes_2.as_ptr(), spill_ptr, gpu_bytes_2.len()) };
        }
        assert!(
            !pool.sync_padded_host_view(gp, &host_v2),
            "unchanged Host Shadow on gpu_write_excluded padded view must preserve GPU writes"
        );
        let mut host_v3 = host_v2.clone();
        host_v3[2048..4096].fill(0x33);
        assert!(
            pool.sync_padded_host_view(gp, &host_v3),
            "CPU updates to a non-VramGpuDirty dual-use padded view must refresh cleanly"
        );
        assert!(pool.overlay_mirrored_reads(host_addr, &mut readback));
        assert!(
            readback[0..2048].iter().all(|&b| b == 0xCD),
            "untouched GPU bytes [0..2048] must NOT be clobbered by CPU refresh of [2048..4096]"
        );
        assert!(
            readback[2048..4096].iter().all(|&b| b == 0x33),
            "CPU-updated bytes [2048..4096] must land cleanly in the padded Spill slot"
        );

        // While the backing page IS `VramGpuDirty`, `sync_padded_host_view` MUST skip overwriting
        // the padded slot, and resume cleanly once `VramGpuDirty` clears.
        let key0 = PhysicalPageKey(host_addr >> GUEST_PAGE_SHIFT);
        assert!(pool.place_in_spill_slab(key0, &vec![0x55u8; GUEST_PAGE_SIZE as usize], &[821]).is_some());
        assert!(pool.mark_gpu_write_4k_slices(key0, 0x0001));
        let host_v4 = vec![0x44u8; 4096];
        assert!(
            !pool.sync_padded_host_view(gp, &host_v4),
            "VramGpuDirty backing page must block sync_padded_host_view"
        );
        assert!(pool.overlay_mirrored_reads(host_addr, &mut readback));
        assert!(readback[0..2048].iter().all(|&b| b == 0xCD));
        assert!(readback[2048..4096].iter().all(|&b| b == 0x33));

        assert!(pool.clear_gpu_dirty_for_full_overwrite(key0));
        assert!(
            pool.sync_padded_host_view(gp, &host_v4),
            "sync_padded_host_view must resume refreshing once VramGpuDirty clears"
        );
        assert!(pool.overlay_mirrored_reads(host_addr, &mut readback));
        assert_eq!(readback, host_v4);

        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn baseline_refresh_preserves_zero_five_zero_across_partial_and_concurrent_readback() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        let va = 0x4400_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let mut host_shadow = vec![0u8; GUEST_PAGE_SIZE as usize];
        let _ = pool.mark_gpu_writable_range(va, GUEST_PAGE_SIZE);
        assert!(
            pool.ensure_native_backing_for_page(key.0, &[830], true, &|dst| {
                dst.copy_from_slice(&host_shadow);
                true
            })
            .is_some()
        );
        let (buf, off, _) = pool.resolve_bda_range(va, GUEST_PAGE_SIZE).unwrap();

        let gpu_write_dword = |val: u32| {
            unsafe {
                vk.device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .unwrap();
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
                vk.device.cmd_fill_buffer(cmd, buf, off, 4, val);
                vk.device.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        };

        // --- Scenario A: Partial clear (slice 0 flushed while slice 1 keeps page VramGpuDirty) ---
        pool.capture_gpu_write_baseline(key, 0x0001);
        gpu_write_dword(5);
        pool.on_submit(0);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));

        let res1 = pool.readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
            assert_eq!(mask, 0x0001);
            VramMirrorPool::for_each_diff_run(staged, baseline, mask, |run_off, bytes| {
                host_shadow[run_off..run_off + bytes.len()].copy_from_slice(bytes);
            });
            // Mark sibling slice 1 dirty at the SAME epoch so slice 0 clears while page stays VramGpuDirty.
            assert!(pool.mark_gpu_write_4k_slices(key, 0x0002));
        });
        assert_eq!(res1, Some(false));
        assert_eq!(u32::from_le_bytes(host_shadow[0..4].try_into().unwrap()), 5);
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));
        assert_eq!(pool.page_gpu_written_mask(key), 0x0002);

        // Now GPU writes 0 back to slice 0 (`0 -> 5 -> 0`): refreshed baseline MUST allow diff!
        pool.capture_gpu_write_baseline(key, 0x0001);
        gpu_write_dword(0);
        pool.on_submit(1);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));

        let res2 = pool.readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
            assert_eq!(mask, 0x0003);
            VramMirrorPool::for_each_diff_run(staged, baseline, mask, |run_off, bytes| {
                host_shadow[run_off..run_off + bytes.len()].copy_from_slice(bytes);
            });
        });
        assert_eq!(res2, Some(false));
        assert_eq!(
            u32::from_le_bytes(host_shadow[0..4].try_into().unwrap()),
            0,
            "0 -> 5 -> 0 GPU write after partial readback flush must NOT be skipped by for_each_diff_run"
        );
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::HostClean));

        // --- Scenario B: Concurrent newer producing_epoch mid-readback (`0 -> 5 -> 0`) ---
        pool.capture_gpu_write_baseline(key, 0x0001);
        gpu_write_dword(5);
        pool.on_submit(0);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));

        let res3 = pool.readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
            assert_eq!(mask, 0x0001);
            VramMirrorPool::for_each_diff_run(staged, baseline, mask, |run_off, bytes| {
                host_shadow[run_off..run_off + bytes.len()].copy_from_slice(bytes);
            });
            // Simulate Frame 2 submitting `0` back to slice 0 mid-readback (producing_epoch advances;
            // pre-submit baseline capture could not overwrite protected slice 0 while it was dirty).
            pool.on_submit(1);
            assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        });
        assert_eq!(res3, Some(false));
        assert_eq!(u32::from_le_bytes(host_shadow[0..4].try_into().unwrap()), 5);
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::VramGpuDirty));

        // Frame 2 writes 0 to GPU and subsequent readback runs against refreshed baseline (`5`).
        gpu_write_dword(0);
        let res4 = pool.readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
            assert_eq!(mask, 0x0001);
            VramMirrorPool::for_each_diff_run(staged, baseline, mask, |run_off, bytes| {
                host_shadow[run_off..run_off + bytes.len()].copy_from_slice(bytes);
            });
        });
        assert_eq!(res4, Some(false));
        assert_eq!(
            u32::from_le_bytes(host_shadow[0..4].try_into().unwrap()),
            0,
            "0 -> 5 -> 0 GPU write after concurrent-epoch readback flush must NOT be skipped"
        );
        assert_eq!(pool.page_owner_state(key), Some(PageOwnerState::HostClean));

        // --- Verify VEH-safe recycle_baseline_locked never drops above 64 and on_slot_complete trims ---
        {
            let mut inner = pool.inner.write().unwrap();
            inner.free_baselines.clear();
            for _ in 0..72 {
                VramMirrorPool::recycle_baseline_locked(
                    &mut inner,
                    Some(Arc::new(vec![0u8; GUEST_PAGE_SIZE as usize])),
                );
            }
            assert_eq!(
                inner.free_baselines.len(),
                72,
                "recycle_baseline_locked must never drop baselines inside VEH even above 64"
            );
        }
        pool.on_slot_complete(0);
        assert_eq!(
            pool.inner.read().unwrap().free_baselines.len(),
            VramMirrorPool::MAX_FREE_BASELINES,
            "on_slot_complete must trim excess free_baselines on the present thread"
        );

        unsafe {
            let _ = vk.device.device_wait_idle();
            vk.device.destroy_command_pool(cmd_pool, None);
        }
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    #[test]
    fn wait_sync_readback_fence_timeout_marks_device_lost_and_prevents_fence_reuse() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }

        let va = 0x4500_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let init = vec![0x7Au8; GUEST_PAGE_SIZE as usize];
        assert_eq!(pool.mirror_full_host_pages(va, &init, &|_| vec![840]).len(), 1);
        pool.on_submit(0);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        assert!(!pool.device_lost.load(Ordering::Acquire));

        // Waiting with 0 ns timeout on an unsignaled fence triggers `VK_TIMEOUT`, which MUST set
        // `device_lost` so subsequent sync readbacks / overlays never execute `reset_fences` or
        // `reset_command_buffer` on potentially still-pending GPU work (`VUID-vkResetFences-01123`).
        let unsignaled_fence = unsafe {
            vk.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap()
        };
        assert!(
            !pool.wait_sync_readback_fence_with_timeout(unsignaled_fence, Ok(()), 0, "unit_test_timeout"),
            "unsignaled fence with 0 ns timeout must return false"
        );
        assert!(
            pool.device_lost.load(Ordering::Acquire),
            "VK_TIMEOUT in wait_sync_readback_fence must set device_lost = true"
        );

        let mut called = false;
        assert_eq!(
            pool.readback_vram_gpu_dirty_page_with_copy(key, |_, _, _| {
                called = true;
            }),
            None,
            "sync readback must abort immediately once device_lost is set after fence timeout"
        );
        assert!(!called);

        let mut out = [0u8; 64];
        assert!(
            !pool.overlay_mirrored_reads(va, &mut out),
            "overlay_mirrored_reads must abort immediately once device_lost is set after fence timeout"
        );

        unsafe {
            vk.device.destroy_fence(unsignaled_fence, None);
        }
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    /// Scratch `DEVICE_LOCAL` buffer + memory used to keep `graphics_queue` busy for a few hundred
    /// milliseconds so tests can observe whether a call blocks on (or orders after) in-flight work.
    struct BusyGpu {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bytes: u64,
    }

    impl BusyGpu {
        fn new(vk: &VkContext) -> Self {
            let d = &vk.device;
            let bytes = 256u64 << 20;
            let buffer = unsafe {
                d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
            }
            .unwrap();
            let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
            let mt = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::HOST_VISIBLE,
                )
                .unwrap();
            let memory = unsafe {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mt),
                    None,
                )
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(buffer, memory, 0) }.unwrap();
            Self { buffer, memory, bytes }
        }

        /// Record `passes` full-buffer fills (~0.4 ms each on RDNA 3) separated by transfer barriers.
        fn record(&self, vk: &VkContext, cmd: vk::CommandBuffer, passes: u32) {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            for i in 0..passes {
                unsafe {
                    vk.device.cmd_fill_buffer(cmd, self.buffer, 0, self.bytes, i);
                    vk.device
                        .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                }
            }
        }

        fn destroy(self, vk: &VkContext) {
            unsafe {
                vk.device.destroy_buffer(self.buffer, None);
                vk.device.free_memory(self.memory, None);
            }
        }
    }

    fn submit_no_wait(vk: &VkContext, cmd: vk::CommandBuffer) -> vk::Fence {
        let fence = unsafe { vk.device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_info)];
        let q = vk.graphics_queue.lock().unwrap();
        unsafe { vk.device.queue_submit2(*q, &submit, fence) }.unwrap();
        fence
    }

    fn wait_and_destroy_fence(vk: &VkContext, fence: vk::Fence) {
        unsafe {
            vk.device.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            vk.device.destroy_fence(fence, None);
        }
    }

    /// M7-V2.5b Bug 1B: upgrading a `HostClean` Spill page to ReBAR while an earlier submission
    /// is still in flight must never expose an uninitialized ReBAR slot to CPU Tier 1 syncs (whose
    /// fresh bytes a deferred `old_slot -> new_slot` DMA would later overwrite with stale bytes).
    #[test]
    fn sparse_spill_upgrade_while_gpu_in_flight_preserves_cpu_synced_slices() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);

        let key = PhysicalPageKey(0x2170);
        let gp: u32 = 850;
        pool.mark_image_excluded_range(key.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
        let spill = pool
            .ensure_native_backing_for_page(key.0, &[gp], false, &|dst| {
                dst.fill(0x11);
                true
            })
            .expect("passive sparse ensure backs image_excluded page in Spill");
        assert_eq!(spill.backing, MirrorBacking::Spill);
        let _ = pool.take_pending_sparse_binds();
        let _ = pool.take_newly_promoted_rebar_pages();

        // A prior frame is still in flight (`submit_epoch > completed_epoch`).
        pool.on_submit(0);
        let rebar = pool
            .ensure_native_backing_for_page(key.0, &[gp], true, &|_| {
                panic!("upgrade must copy from the resident Spill slot");
            })
            .expect("explicit buffer view upgrades HostClean Spill page to ReBAR");
        assert_eq!(rebar.backing, MirrorBacking::Rebar);

        // CPU Tier 1 streams a fresh 4 KiB slice into the resident slot before the next frame.
        let mut page = vec![0x11u8; GUEST_PAGE_SIZE as usize];
        page[4096..8192].fill(0x77);
        assert_eq!(pool.sync_dirty_4k_slices_from_slice(key.0, &page, 0b10), 1);

        // The next frame executes (no deferred mirror copy may be pending for it).
        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        pool.on_slot_complete(0);

        let mut out = vec![0u8; 8192];
        assert!(pool.overlay_mirrored_reads(key.0 << GUEST_PAGE_SHIFT, &mut out));
        assert!(out[..4096].iter().all(|&b| b == 0x11), "upgraded slot must hold the Spill contents");
        assert!(
            out[4096..].iter().all(|&b| b == 0x77),
            "CPU-synced 4 KiB slice must survive the Spill -> ReBAR upgrade (got {:#x})",
            out[4096]
        );

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    /// M7-V2.5b Bug 2: the pre-write baseline captured for a frame must equal the slot contents
    /// the GPU observes when that frame starts (queue-ordered AFTER earlier in-flight submissions),
    /// never a torn CPU snapshot taken while an earlier submission is still writing the slot.
    #[test]
    fn gpu_write_baseline_is_queue_ordered_after_in_flight_writes() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);
        let busy = BusyGpu::new(&vk);

        let va = 0x4600_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let _ = pool.mark_gpu_writable_range(va, GUEST_PAGE_SIZE);
        assert!(
            pool.ensure_native_backing_for_page(key.0, &[860], true, &|dst| {
                dst.fill(0);
                true
            })
            .is_some()
        );
        assert_eq!(pool.page_backing(key), Some(MirrorBacking::Spill));
        let (buf, off, _) = pool.resolve_bda_range(va, GUEST_PAGE_SIZE).unwrap();

        // Frame 1 (queued behind ~250 ms of GPU work) writes 0xEE over slice 0.
        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        busy.record(&vk, cmd, 600);
        unsafe {
            vk.device.cmd_fill_buffer(cmd, buf, off, 4096, 0xEEEE_EEEE);
            vk.device.end_command_buffer(cmd).unwrap();
        }
        let fence = submit_no_wait(&vk, cmd);
        pool.on_submit(0);

        // Frame 2 captures its pre-write baseline for slice 0 before submitting, then leaves the
        // slice untouched on the GPU.
        pool.capture_gpu_write_baseline(key, 0x0001);
        pool.on_submit(1);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        wait_and_destroy_fence(&vk, fence);

        let mut emitted = 0usize;
        let mut base_byte = None;
        let res = pool.readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
            assert_eq!(staged[0], 0xEE);
            base_byte = baseline.map(|b| b[0]);
            VramMirrorPool::for_each_diff_run(staged, baseline, mask, |_, bytes| emitted += bytes.len());
        });
        assert!(res.is_some());
        assert_eq!(base_byte, Some(0xEE), "baseline must snapshot the slot after frame 1's GPU write");
        assert_eq!(emitted, 0, "frame 2 wrote nothing, so the diff flush must emit no bytes");

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        busy.destroy(&vk);
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    /// M7-V2.5b Stall 3A: capturing pre-submit baselines must never block the present thread on
    /// earlier in-flight GPU work (`vkQueueSubmit2` + `vkWaitForFences` on `graphics_queue`).
    #[test]
    fn capture_gpu_write_baselines_never_waits_on_in_flight_gpu_work() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);
        let busy = BusyGpu::new(&vk);

        let va = 0x4700_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let init = vec![0x5Au8; GUEST_PAGE_SIZE as usize];
        assert_eq!(pool.mirror_full_host_pages(va, &init, &|_| vec![870]).len(), 1);
        assert_eq!(pool.page_backing(key), Some(MirrorBacking::Rebar));

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        busy.record(&vk, cmd, 600);
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        let fence = submit_no_wait(&vk, cmd);
        pool.on_submit(0);

        let busy_pending = unsafe { vk.device.get_fence_status(fence) } == Ok(false);
        assert!(busy_pending, "busy workload must still be executing to make this measurement meaningful");
        let t = std::time::Instant::now();
        // Three UAV ranges on one page must cost one snapshot.
        pool.capture_gpu_write_baselines(&[(key, 0x0001), (key, 0x0002), (key, 0x0004)]);
        let capture_ms = t.elapsed().as_secs_f64() * 1000.0;
        assert!(
            capture_ms < 20.0,
            "capture_gpu_write_baselines blocked {capture_ms:.1} ms on in-flight GPU work"
        );
        assert_eq!(pool.stats().baseline_captures, 1, "repeated keys must merge into one snapshot");

        pool.on_submit(1);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0007));
        wait_and_destroy_fence(&vk, fence);
        let mut base_ok = false;
        let res = pool.readback_vram_gpu_dirty_page_with_copy(key, |_, baseline, _| {
            base_ok = baseline.is_some_and(|b| b.iter().all(|&x| x == 0x5A));
        });
        assert!(res.is_some());
        assert!(base_ok, "deferred GPU-ordered baseline must materialize before the readback flush");

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        busy.destroy(&vk);
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    /// M7-V2.5b: a thread waiting on a baseline batch fence (a VEH readback materializing its
    /// baseline) must not hold the baseline ring lock, or the present thread's next capture
    /// stalls behind the in-flight frame.
    #[test]
    fn baseline_fence_wait_does_not_block_concurrent_capture() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);
        let busy = BusyGpu::new(&vk);

        let va = 0x4710_0000u64;
        let key_a = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let key_b = PhysicalPageKey(key_a.0 + 1);
        let init = vec![0x6Bu8; 2 * GUEST_PAGE_SIZE as usize];
        assert_eq!(pool.mirror_full_host_pages(va, &init, &|hp| vec![890 + (hp - key_a.0) as u32]).len(), 2);

        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        busy.record(&vk, cmd, 600);
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        let fence = submit_no_wait(&vk, cmd);
        pool.on_submit(0);
        // Batch for `key_a` queues behind the busy workload.
        pool.capture_gpu_write_baselines(&[(key_a, 0x0001)]);
        assert_eq!(unsafe { vk.device.get_fence_status(fence) }, Ok(false), "busy workload must still be executing");

        let rb = pool.readback.as_ref().unwrap();
        let capture_ms = std::thread::scope(|sc| {
            let waiter = sc.spawn(|| pool.materialize_baselines(u64::MAX));
            let t0 = std::time::Instant::now();
            while rb.baseline_fence_waiters.load(Ordering::Acquire) == 0 && !waiter.is_finished() {
                assert!(t0.elapsed().as_secs() < 5, "materializer never reached its fence wait");
                std::thread::yield_now();
            }
            assert!(!waiter.is_finished(), "busy workload finished before the materializer waited");
            let t = std::time::Instant::now();
            pool.capture_gpu_write_baselines(&[(key_b, 0x0001)]);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            waiter.join().unwrap();
            ms
        });
        assert!(
            capture_ms < 20.0,
            "capture blocked {capture_ms:.1} ms behind another thread's baseline fence wait"
        );
        assert_eq!(pool.stats().baseline_captures, 2);

        pool.on_submit(1);
        assert!(pool.mark_gpu_write_4k_slices(key_a, 0x0001));
        assert!(pool.mark_gpu_write_4k_slices(key_b, 0x0001));
        wait_and_destroy_fence(&vk, fence);
        for key in [key_a, key_b] {
            let mut base_ok = false;
            let res = pool.readback_vram_gpu_dirty_page_with_copy(key, |_, baseline, _| {
                base_ok = baseline.is_some_and(|b| b.iter().all(|&x| x == 0x6B));
            });
            assert!(res.is_some());
            assert!(base_ok, "queued baseline for {key:?} must materialize intact");
        }

        unsafe { vk.device.destroy_command_pool(cmd_pool, None) };
        busy.destroy(&vk);
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    /// M7-V2.5b Spill fill: production watermark usage is committed `DEVICE_LOCAL` memory, which
    /// evicting ReBAR pages never lowers (slabs are not freed). Over the watermark the pool must
    /// stop growing ReBAR slabs and keep only a free-slot reserve instead of evicting every
    /// resident page through Spill on every frame.
    #[test]
    fn production_watermark_blocks_rebar_growth_instead_of_churning_evictions() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mut cfg = VramMirrorConfig::enabled_with_caps(256 << 20, 128 << 20);
        cfg.vram_watermark_bytes = Some(512 << 20);
        let pool = VramMirrorPool::new_with_config(&vk, cfg);
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        // Push this process's committed DEVICE_LOCAL usage past the 512 MiB watermark.
        let hogs = [BusyGpu::new(&vk), BusyGpu::new(&vk), BusyGpu::new(&vk)];

        let va = 0x4800_0000u64;
        let hp0 = va >> GUEST_PAGE_SHIFT;
        let init = vec![0x33u8; 4 * GUEST_PAGE_SIZE as usize];
        assert_eq!(pool.mirror_full_host_pages(va, &init, &|hp| vec![880 + (hp - hp0) as u32]).len(), 4);
        let (usage, limit) = pool.effective_vram_watermark(&vk);
        assert!(usage >= limit, "test setup must exceed the watermark (usage={usage} limit={limit})");

        let (updates, disarmed) = pool.enforce_vram_watermark(
            &vk,
            0,
            &|_, dst| {
                dst.fill(0x33);
                true
            },
            &|_, _, _, _| {},
        );
        assert!(
            updates.is_empty() && disarmed.is_empty(),
            "free ReBAR slots already cover the reserve, so evicting would only churn pages through Spill"
        );
        let st = pool.stats();
        assert_eq!(st.lru_evictions, 0);
        assert_eq!(st.rebar_live_pages, 4);
        {
            let mut inner = pool.inner.write().unwrap();
            assert!(
                !pool.alloc_mapped_slab(MirrorBacking::Rebar, &mut inner),
                "ReBAR slabs must not grow while committed usage is over the watermark"
            );
        }

        for h in hogs {
            h.destroy(&vk);
        }
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }

    /// M7-V2.5b review: a CPU overwrite of a slice between its baseline capture and the commit
    /// of the recording that writes it must keep the queued capture, or the slice keeps a stale
    /// baseline from an older cycle and a GPU write equal to those stale bytes is never flushed.
    #[test]
    fn cpu_overwrite_between_capture_and_commit_keeps_queued_baseline() {
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let pool = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
        if !pool.is_enabled() {
            pool.destroy();
            return;
        }
        pool.set_sparse_va_enabled(true);
        let busy = BusyGpu::new(&vk);
        let no_ptr = |_: u64| -> Option<*const u8> { None };

        let va = 0x4900_0000u64;
        let key = PhysicalPageKey(va >> GUEST_PAGE_SHIFT);
        let slice = MIRROR_SLICE_4K_BYTES;
        assert_eq!(
            pool.mirror_full_host_pages(va, &vec![0x5Au8; GUEST_PAGE_SIZE as usize], &|_| vec![890]).len(),
            1
        );
        // Cycle 1: slice 0 GPU-dirty; its baseline (all 0x5A) is installed.
        pool.capture_gpu_write_baseline(key, 0x0001);
        pool.on_submit(0);
        assert!(pool.mark_gpu_write_4k_slices(key, 0x0001));
        assert!(pool.materialized_baseline(key).is_some_and(|b| b[slice] == 0x5A));
        // CPU moves slice 1 to 0x66 (the baseline keeps the cycle-1 bytes there).
        let _ = pool.mirror_host_range(va + slice as u64, &vec![0x66u8; slice], &|_| vec![890], &no_ptr);

        // Frame F captures slice 1 behind busy GPU work, so the snapshot runs after the CPU write.
        let (cmd_pool, cmd) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        busy.record(&vk, cmd, 600);
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        let busy_fence = submit_no_wait(&vk, cmd);
        pool.on_submit(1);
        pool.capture_gpu_write_baseline(key, 0x0002);
        assert_eq!(unsafe { vk.device.get_fence_status(busy_fence) }, Ok(false));
        // CPU fully overwrites slice 1 (0x77) before F is submitted.
        let _ = pool.mirror_host_range(va + slice as u64, &vec![0x77u8; slice], &|_| vec![890], &no_ptr);

        // F writes 0x5A (equal to the stale cycle-1 baseline bytes) over slice 1.
        let (buf, off, _) = pool.resolve_bda_range(va, GUEST_PAGE_SIZE).unwrap();
        let (cmd_pool2, cmd2) = make_oneoff_cmd(&vk);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd2,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            vk.device.cmd_fill_buffer(cmd2, buf, off + slice as u64, slice as u64, 0x5A5A_5A5A);
            vk.device.end_command_buffer(cmd2).unwrap();
        }
        let f_fence = submit_no_wait(&vk, cmd2);
        pool.on_submit(0);
        let _ = pool.commit_submitted_gpu_writes(&[(key, 0x0002)]);
        wait_and_destroy_fence(&vk, busy_fence);
        wait_and_destroy_fence(&vk, f_fence);

        let mut host = vec![0u8; GUEST_PAGE_SIZE as usize];
        host[slice..2 * slice].fill(0x77);
        let res = pool.readback_vram_gpu_dirty_page_with_copy(key, |staged, baseline, mask| {
            VramMirrorPool::for_each_diff_run(staged, baseline, mask, |o, bytes| {
                host[o..o + bytes.len()].copy_from_slice(bytes);
            });
        });
        assert!(res.is_some());
        assert!(
            host[slice..2 * slice].iter().all(|&b| b == 0x5A),
            "frame F's GPU write over slice 1 must reach Host Shadow"
        );

        unsafe {
            vk.device.destroy_command_pool(cmd_pool, None);
            vk.device.destroy_command_pool(cmd_pool2, None);
        }
        busy.destroy(&vk);
        pool.destroy();
        vk.validation.assert_clean().unwrap();
    }
}
