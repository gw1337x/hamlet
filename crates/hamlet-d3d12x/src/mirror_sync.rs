//! Cross-crate M7-V1 coherency registries shared between `hamlet-hle` (XMem + VEH + Win32 I/O),
//! `hamlet-d3d12x` (DirectStorage / XgCopy / CpuCopyAtExecute / BVH / presenter bridge), and
//! `hamlet-vk` (`VramMirrorPool`).
//!
//! Responsibilities:
//! - **Tier 2 zero-fault atomic dirty bitmaps** per physical page pool (`PoolDirtyTracker`) plus
//!   host-write dirty tracking for `XgCopy`, `CpuCopyAtExecute`, and BVH host writes.
//! - **Canonical physical-page resolution** mapping any Win32 section-view alias VA or pool
//!   `cpu_view` VA to its single canonical 64 KiB [`hamlet_vk::PhysicalPageKey`] (`(cpu_view >> 16) + idx`).
//! - **Epoch-deferred physical pool cleanup** (`UnmapViewOfFile` + `CloseHandle`) so a pool's
//!   permanently `PAGE_READWRITE` whole-pool `cpu_view` outlives all referencing GPU submissions.

use hamlet_vk::page_table::{GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE};
use hamlet_vk::{CanonicalPageResolver, PhysicalPageKey};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn UnmapViewOfFile(base: *const c_void) -> i32;
    fn CloseHandle(h: *mut c_void) -> i32;
    fn VirtualProtect(addr: *const c_void, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
}

const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const MEM_COMMIT: u32 = 0x1000;
const ALL_4K_SLICES: u16 = 0xFFFF;

/// Protection mode stored atomically per canonical 64 KiB page in [`MirrorVehSlot::prot_mode`].
pub const PROT_MODE_RW: u8 = 0;
/// Tier 3 section-view aliases are armed `PAGE_READONLY` (write fault -> unprotect 64 KiB + dirty).
pub const PROT_MODE_TIER3_RO: u8 = 1;
/// Ticket 05 `VramGpuDirty`: title aliases are armed `PAGE_NOACCESS` (fault -> GPU->CPU readback).
pub const PROT_MODE_GPU_NOACCESS: u8 = 2;

/// Number of consecutive frames with Tier 3 write faults above which a hot writer auto-demotes
/// out of `PAGE_READONLY` trapping to unconditional per-frame sync (0 faults, 0 TLB shootdowns).
pub const TIER3_HOT_WRITER_STREAK_LIMIT: u8 = 3;

/// Number of consecutive unchanged frames after which a hot-writer-demoted Tier 3 page
/// automatically re-arms `PAGE_READONLY` and exits `tier3_hot_slots` (0 per-frame sync cost).
pub const TIER3_COLD_REARM_FRAMES: u32 = 16;

/// Fast 8-way unrolled 64-bit content hash over a permanently RW 64 KiB `pool.cpu_view` page.
/// Uses `AtomicU64::load(Ordering::Relaxed)` to avoid compiler load elision/tearing while
/// hashing a live `pool.cpu_view` page, and multiplies every loaded word by an odd 64-bit mixing
/// constant then rotates, so equal XOR deltas across neighboring words (or confined to the same
/// high bit within a lane) cannot cancel out.
/// Always sets bit 0 (`| 1`) so `0` unambiguously means "unhashed / must sync".
///
/// # Safety
/// `base_va` must be 8-byte aligned (64 KiB page aligned) and point to a committed, readable
/// 64 KiB (`GUEST_PAGE_SIZE` bytes) `pool.cpu_view` mapping that remains live for the duration
/// of this call (e.g., while `POOL_REGISTRY` read/write lock is held).
#[inline]
unsafe fn hash_64k_page(base_va: usize) -> u64 {
    debug_assert_eq!(base_va & 7, 0);
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xD6E8_FEB8_6659_FD93;
    const HASH_ROT: u32 = 29;
    // SAFETY: `base_va` is 8-byte aligned and committed for 64 KiB (`8192` u64s); `AtomicU64` has
    // identical size and alignment to `u64`.
    let words: &[AtomicU64; 8192] = unsafe { &*(base_va as *const [AtomicU64; 8192]) };
    let mut h0 = K0;
    let mut h1 = K1;
    let mut h2 = K2;
    let mut h3 = K3;
    let mut i = 0usize;
    while i < 8192 {
        let w0 = words[i].load(Ordering::Relaxed);
        let w1 = words[i + 1].load(Ordering::Relaxed);
        let w2 = words[i + 2].load(Ordering::Relaxed);
        let w3 = words[i + 3].load(Ordering::Relaxed);
        let w4 = words[i + 4].load(Ordering::Relaxed);
        let w5 = words[i + 5].load(Ordering::Relaxed);
        let w6 = words[i + 6].load(Ordering::Relaxed);
        let w7 = words[i + 7].load(Ordering::Relaxed);
        // `rotate_left` after each multiply carries high-bit differences (a multiply only
        // propagates upward) back into the low bits, so same-bit deltas in one lane cannot cancel.
        h0 = (h0 ^ w0).wrapping_mul(K0).rotate_left(HASH_ROT);
        h1 = (h1 ^ w1).wrapping_mul(K1).rotate_left(HASH_ROT);
        h2 = (h2 ^ w2).wrapping_mul(K2).rotate_left(HASH_ROT);
        h3 = (h3 ^ w3).wrapping_mul(K3).rotate_left(HASH_ROT);
        h0 = (h0 ^ w4).wrapping_mul(K2).rotate_left(HASH_ROT);
        h1 = (h1 ^ w5).wrapping_mul(K3).rotate_left(HASH_ROT);
        h2 = (h2 ^ w6).wrapping_mul(K0).rotate_left(HASH_ROT);
        h3 = (h3 ^ w7).wrapping_mul(K1).rotate_left(HASH_ROT);
        i += 8;
    }
    let mut h = h0 ^ h1.rotate_left(17) ^ h2.rotate_left(33) ^ h3.rotate_left(49);
    h ^= h >> 30;
    h = h.wrapping_mul(K1);
    h ^= h >> 27;
    h | 1
}

/// Compute the 16-bit 4 KiB sub-page slice mask touched within 64 KiB page `page_va` by
/// `[range_start, range_end)`.
#[inline]
fn slice_mask_4k_for_page(page_va: usize, range_start: usize, range_end: usize) -> u16 {
    let page_end = page_va.saturating_add(GUEST_PAGE_SIZE as usize);
    let lo = range_start.max(page_va);
    let hi = range_end.min(page_end);
    if lo >= hi {
        return 0;
    }
    let first_s = ((lo - page_va) >> 12) as u32;
    let last_s = (((hi - 1) - page_va) >> 12) as u32;
    let mut mask = 0u16;
    for s in first_s..=last_s.min(15) {
        mask |= 1u16 << s;
    }
    mask
}

// ---------------------------------------------------------------------------
// Lock-free 2-level VA radix table + append-only `MirrorVehSlot` slab (Deadlock Rule #4)
// ---------------------------------------------------------------------------

const VEH_SLOT_CHUNK_SHIFT: usize = 10; // 1024 slots per chunk
const VEH_SLOT_CHUNK_LEN: usize = 1 << VEH_SLOT_CHUNK_SHIFT;
const VEH_MAX_SLOT_CHUNKS: usize = 1024; // up to 1,048,576 tracked canonical pages (64 GiB)

const VEH_RADIX_L1_LEN: usize = 65_536; // bits 31..46 (2 GiB per L1 entry)
const VEH_RADIX_L2_LEN: usize = 32_768; // bits 16..30 (64 KiB per L2 entry)
const VEH_RADIX_VALID_BIT: u64 = 1u64 << 63;

/// Per-canonical-64-KiB-page lock-free state inspected by the first-priority VEH.
/// Allocated inside append-only chunks that live for the process lifetime (zero ABA / UAF).
pub struct MirrorVehSlot {
    /// Canonical 64 KiB host page number (`(pool.cpu_view >> 16) + idx`, or private `va >> 16`).
    pub canonical_hp: AtomicU64,
    /// `true` when this canonical page belongs to a physical pool (`pool.cpu_view` stays RW).
    pub is_pool_page: AtomicBool,
    /// Set atomically by the lock-free VEH on a Tier 3 write fault; cleared strictly BEFORE
    /// `VirtualProtect(PAGE_READONLY)` during re-arming.
    pub tier3_dirty: AtomicBool,
    /// Active protection mode (`PROT_MODE_RW`, `PROT_MODE_TIER3_RO`, or `PROT_MODE_GPU_NOACCESS`).
    pub prot_mode: AtomicU8,
    /// Auto-demoted hot writer (> 3 consecutive fault frames): stays `PAGE_READWRITE` and syncs
    /// unconditionally from `pool.cpu_view` with zero faults/TLB shootdowns.
    pub hot_writer_demoted: AtomicBool,
    /// Frame number of the previous Tier 3 fault sync (for consecutive-frame streak tracking).
    pub last_fault_frame: AtomicU64,
    /// Consecutive frames with Tier 3 write faults.
    pub fault_streak: AtomicU8,
    /// Serialization flag for Ticket 05 synchronous `VramGpuDirty` readbacks on this page.
    pub readback_busy: AtomicBool,
    /// Number of active synchronous kernel-write I/O operations (`ReadFile`, `DeviceIoControl`,
    /// DirectStorage `read_overlapped_exact` / `seek_read`, `WriteProcessMemory`) currently
    /// targeting this canonical 64 KiB page. While `> 0`, Tier 3 arming/re-arming MUST NOT call
    /// `VirtualProtect(PAGE_READONLY)` on any alias of this page.
    pub io_pin_count: AtomicU32,
    /// Number of in-flight asynchronous overlapped kernel-write IRPs (`ERROR_IO_PENDING`,
    /// `ReadFileEx`, `ReadFileScatter`) targeting this canonical 64 KiB page. While `> 0`,
    /// aliases stay `PAGE_READWRITE` and never re-arm `PAGE_READONLY`.
    pub overlapped_io_count: AtomicU32,
    /// Keeps `PinnedHost` / evicted pool pages `PAGE_READWRITE` in `tier3_hot_slots` (using
    /// `last_sync_hash` to skip unchanged copies). Under `HAMLET_M7_V25_OPT=1`, the page still
    /// auto-rearms `PAGE_READONLY` once it remains unchanged for [`TIER3_COLD_REARM_FRAMES`];
    /// under `HAMLET_M7_V25_OPT=0`, it remains permanently `PAGE_READWRITE`.
    pub pinned_host_no_rearm: AtomicBool,
    /// Last synced 64-bit content hash (`| 1`; `0` = unhashed / must sync) for `tier3_hot_slots`.
    pub last_sync_hash: AtomicU64,
    /// Consecutive frames in `tier3_hot_slots` with an unchanged `last_sync_hash`.
    pub cold_frames: AtomicU32,
    /// Exact 16-bit 4 KiB sub-page mask currently armed `PAGE_NOACCESS` (`VramGpuDirty`).
    /// Prevents false-sharing GPU readbacks when writing to disjoint 4 KiB slices.
    pub gpu_noaccess_4k_mask: AtomicU16,
}

impl MirrorVehSlot {
    fn new() -> Self {
        Self {
            canonical_hp: AtomicU64::new(0),
            is_pool_page: AtomicBool::new(false),
            tier3_dirty: AtomicBool::new(false),
            prot_mode: AtomicU8::new(PROT_MODE_RW),
            hot_writer_demoted: AtomicBool::new(false),
            last_fault_frame: AtomicU64::new(0),
            fault_streak: AtomicU8::new(0),
            readback_busy: AtomicBool::new(false),
            io_pin_count: AtomicU32::new(0),
            overlapped_io_count: AtomicU32::new(0),
            pinned_host_no_rearm: AtomicBool::new(false),
            last_sync_hash: AtomicU64::new(0),
            cold_frames: AtomicU32::new(0),
            gpu_noaccess_4k_mask: AtomicU16::new(0),
        }
    }

    #[inline]
    fn is_io_pinned(&self) -> bool {
        self.io_pin_count.load(Ordering::Acquire) > 0
            || self.overlapped_io_count.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn is_hot_or_pinned(&self) -> bool {
        self.hot_writer_demoted.load(Ordering::Acquire)
            || self.pinned_host_no_rearm.load(Ordering::Acquire)
    }

    #[inline]
    fn stays_rw(&self) -> bool {
        self.is_hot_or_pinned() || self.overlapped_io_count.load(Ordering::Acquire) > 0
    }

    /// Returns `true` if a kernel-I/O or host write covering `write_mask` on this slot must
    /// trigger a `VramGpuDirty` readback first. For kernel-I/O callers, pool pages always read
    /// back (avoiding `ERROR_NOACCESS` across any sibling `PAGE_READONLY`/`PAGE_NOACCESS` slice);
    /// private Tier 1 pages skip disjoint 4 KiB slices when `HAMLET_M7_V25_OPT` is active because
    /// their sibling slices are already `PAGE_READWRITE` and tracked at 4 KiB granularity by
    /// `MEM_WRITE_WATCH`. (Title CPU write faults on disjoint CPU slices of a partially
    /// `VramGpuDirty` pool page bypass readback separately inside `handle_access_violation_lockfree`.)
    #[inline]
    fn write_hits_gpu_noaccess(&self, write_mask: u16) -> bool {
        if self.prot_mode.load(Ordering::Acquire) != PROT_MODE_GPU_NOACCESS {
            return false;
        }
        if self.is_pool_page.load(Ordering::Acquire) || !hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
            return true;
        }
        let armed = self.gpu_noaccess_4k_mask.load(Ordering::Acquire);
        armed == 0 || (armed & write_mask) != 0
    }

    /// Return a VA inside an armed `PAGE_NOACCESS` 4 KiB slice of `va_64k` overlapping
    /// `write_mask` (falling back to the first armed slice if disjoint, or slice 0 when `armed == 0`),
    /// so kernel-I/O callers invoking [`handle_access_violation_lockfree`] always enter the GPU
    /// readback path instead of the disjoint CPU-slice fast path.
    #[inline]
    fn gpu_noaccess_fault_va(&self, va_64k: usize, write_mask: u16) -> usize {
        let armed = self.gpu_noaccess_4k_mask.load(Ordering::Acquire);
        let hit = armed & write_mask;
        let slice_idx = if hit != 0 {
            hit.trailing_zeros() as usize
        } else if armed != 0 {
            armed.trailing_zeros() as usize
        } else {
            0
        };
        va_64k + slice_idx * 4096
    }
}

/// Hash a permanently mapped 64 KiB `pool.cpu_view` page and sync to VRAM via `copy_from_cpu_view`
/// (unconditionally when `force == true` or `HAMLET_M7_V25_OPT=0`; otherwise skipping when content
/// hash is unchanged). Returns `true` if `copy_from_cpu_view` copied the page.
///
/// # Safety
/// Caller must hold `POOL_REGISTRY` read or write lock and have verified `canon_hp` is a live
/// canonical pool page (`canon_hp != 0`).
#[inline]
unsafe fn sync_pool_slot_hashed(
    slot: &MirrorVehSlot,
    canon_hp: u64,
    force: bool,
    copy_from_cpu_view: &mut impl FnMut(u64) -> bool,
) -> bool {
    let opt = hamlet_vk::vram_mirror::m7_v25_opt_enabled();
    let cur_hash = if opt {
        // SAFETY: `canon_hp << 16` is a 64 KiB-aligned live `pool.cpu_view` page pinned by `POOL_REGISTRY`.
        unsafe { hash_64k_page((canon_hp << GUEST_PAGE_SHIFT) as usize) }
    } else {
        0
    };
    let prev_hash = slot.last_sync_hash.load(Ordering::Relaxed);
    let changed = !opt || force || prev_hash == 0 || cur_hash != prev_hash;
    if changed {
        let copied = copy_from_cpu_view(canon_hp);
        if copied {
            let stored_hash = if opt {
                // Re-hash after copying so a concurrent title store between pre-hash and copy
                // stores `0` (forcing a re-sync next frame) instead of caching a stale pre-write hash.
                // SAFETY: `canon_hp << 16` remains pinned by `POOL_REGISTRY`.
                let post_hash = unsafe { hash_64k_page((canon_hp << GUEST_PAGE_SHIFT) as usize) };
                if post_hash == cur_hash { cur_hash } else { 0 }
            } else {
                0
            };
            slot.last_sync_hash.store(stored_hash, Ordering::Relaxed);
        }
        slot.cold_frames.store(0, Ordering::Relaxed);
        copied
    } else {
        slot.cold_frames.fetch_add(1, Ordering::Relaxed);
        false
    }
}

struct VehSlotChunk {
    slots: Box<[MirrorVehSlot]>,
}

struct VehSlotSlab {
    chunks: Box<[AtomicPtr<VehSlotChunk>]>,
    next_id: AtomicU32,
}

impl VehSlotSlab {
    fn new() -> Self {
        Self {
            chunks: (0..VEH_MAX_SLOT_CHUNKS)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            next_id: AtomicU32::new(0),
        }
    }

    #[inline]
    fn get(&self, slot_id: u32) -> Option<&MirrorVehSlot> {
        let idx = slot_id as usize;
        let ci = idx >> VEH_SLOT_CHUNK_SHIFT;
        if ci >= VEH_MAX_SLOT_CHUNKS {
            return None;
        }
        let ptr = self.chunks[ci].load(Ordering::Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `VehSlotChunk` pointers are published once and live for the process lifetime.
        let chunk = unsafe { &*ptr };
        chunk.slots.get(idx & (VEH_SLOT_CHUNK_LEN - 1))
    }

    fn alloc(&self, canonical_hp: u64, is_pool_page: bool) -> Option<u32> {
        let id = self.next_id.fetch_add(1, Ordering::AcqRel);
        let ci = (id as usize) >> VEH_SLOT_CHUNK_SHIFT;
        if ci >= VEH_MAX_SLOT_CHUNKS {
            return None;
        }
        if self.chunks[ci].load(Ordering::Acquire).is_null() {
            let new_chunk = Box::into_raw(Box::new(VehSlotChunk {
                slots: (0..VEH_SLOT_CHUNK_LEN)
                    .map(|_| MirrorVehSlot::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            }));
            if self.chunks[ci]
                .compare_exchange(std::ptr::null_mut(), new_chunk, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                // Another thread installed the chunk concurrently; free our spare box.
                // SAFETY: `new_chunk` was never published.
                unsafe { drop(Box::from_raw(new_chunk)) };
            }
        }
        let slot = self.get(id)?;
        slot.canonical_hp.store(canonical_hp, Ordering::Release);
        slot.is_pool_page.store(is_pool_page, Ordering::Release);
        slot.tier3_dirty.store(false, Ordering::Release);
        slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
        slot.hot_writer_demoted.store(false, Ordering::Release);
        slot.last_fault_frame.store(0, Ordering::Release);
        slot.fault_streak.store(0, Ordering::Release);
        slot.readback_busy.store(false, Ordering::Release);
        slot.io_pin_count.store(0, Ordering::Release);
        slot.overlapped_io_count.store(0, Ordering::Release);
        slot.pinned_host_no_rearm.store(false, Ordering::Release);
        slot.last_sync_hash.store(0, Ordering::Release);
        slot.cold_frames.store(0, Ordering::Release);
        slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
        Some(id)
    }
}

struct VehRadixL2 {
    entries: Box<[AtomicU64]>,
}

struct VehRadixTable {
    l1: Box<[AtomicPtr<VehRadixL2>]>,
}

impl VehRadixTable {
    fn new() -> Self {
        Self {
            l1: (0..VEH_RADIX_L1_LEN)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    #[inline]
    fn split_va(va: usize) -> Option<(usize, usize)> {
        let p64 = va >> (GUEST_PAGE_SHIFT as usize);
        let l1_idx = p64 >> 15;
        if l1_idx >= VEH_RADIX_L1_LEN {
            return None;
        }
        let l2_idx = p64 & (VEH_RADIX_L2_LEN - 1);
        Some((l1_idx, l2_idx))
    }

    #[inline]
    fn lookup_lockfree(&self, va: usize) -> Option<u32> {
        let (l1_idx, l2_idx) = Self::split_va(va)?;
        let l2_ptr = self.l1[l1_idx].load(Ordering::Acquire);
        if l2_ptr.is_null() {
            return None;
        }
        // SAFETY: L2 tables are published once and live for the process lifetime.
        let entry = unsafe { (*l2_ptr).entries[l2_idx].load(Ordering::Acquire) };
        if (entry & VEH_RADIX_VALID_BIT) == 0 {
            return None;
        }
        Some(entry as u32)
    }

    fn set_entry(&self, va: usize, slot_id: u32) {
        let Some((l1_idx, l2_idx)) = Self::split_va(va) else {
            return;
        };
        let mut l2_ptr = self.l1[l1_idx].load(Ordering::Acquire);
        if l2_ptr.is_null() {
            let new_l2 = Box::into_raw(Box::new(VehRadixL2 {
                entries: (0..VEH_RADIX_L2_LEN)
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            }));
            match self.l1[l1_idx].compare_exchange(
                std::ptr::null_mut(),
                new_l2,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => l2_ptr = new_l2,
                Err(existing) => {
                    // SAFETY: `new_l2` was never published.
                    unsafe { drop(Box::from_raw(new_l2)) };
                    l2_ptr = existing;
                }
            }
        }
        // SAFETY: `l2_ptr` is non-null and valid for the process lifetime.
        unsafe {
            (*l2_ptr).entries[l2_idx].store((slot_id as u64) | VEH_RADIX_VALID_BIT, Ordering::Release);
        }
    }

    fn clear_entry(&self, va: usize) {
        let Some((l1_idx, l2_idx)) = Self::split_va(va) else {
            return;
        };
        let l2_ptr = self.l1[l1_idx].load(Ordering::Acquire);
        if l2_ptr.is_null() {
            return;
        }
        // SAFETY: `l2_ptr` is valid for the process lifetime.
        unsafe {
            (*l2_ptr).entries[l2_idx].store(0, Ordering::Release);
        }
    }
}

struct CanonRadixL2 {
    entries: Box<[AtomicU64]>,
}

/// Lock-free 2-level 64 KiB VA -> canonical 64 KiB host page number radix table.
/// Mirrors [`VehRadixTable`]'s 47-bit layout (65536 L1 x 32768 L2) and returns `0` when unmapped.
/// Eliminates all `POOL_REGISTRY` locking from [`canonical_host_page`] and
/// [`resolve_pool_cpu_view_addr`], preventing SRWLOCK recursive read deadlocks and AB-BA lock
/// inversions against `VramMirrorPool::inner`.
struct CanonRadixTable {
    l1: Box<[AtomicPtr<CanonRadixL2>]>,
}

impl CanonRadixTable {
    fn new() -> Self {
        Self {
            l1: (0..VEH_RADIX_L1_LEN)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    #[inline]
    fn lookup_lockfree(&self, va: usize) -> u64 {
        let Some((l1_idx, l2_idx)) = VehRadixTable::split_va(va) else {
            return 0;
        };
        let l2_ptr = self.l1[l1_idx].load(Ordering::Acquire);
        if l2_ptr.is_null() {
            return 0;
        }
        // SAFETY: L2 tables are published once and live for the process lifetime.
        unsafe { (*l2_ptr).entries[l2_idx].load(Ordering::Acquire) }
    }

    fn set_entry(&self, va: usize, canon_hp: u64) {
        let Some((l1_idx, l2_idx)) = VehRadixTable::split_va(va) else {
            return;
        };
        let mut l2_ptr = self.l1[l1_idx].load(Ordering::Acquire);
        if l2_ptr.is_null() {
            let new_l2 = Box::into_raw(Box::new(CanonRadixL2 {
                entries: (0..VEH_RADIX_L2_LEN)
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            }));
            match self.l1[l1_idx].compare_exchange(
                std::ptr::null_mut(),
                new_l2,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => l2_ptr = new_l2,
                Err(existing) => {
                    // SAFETY: `new_l2` was never published.
                    unsafe { drop(Box::from_raw(new_l2)) };
                    l2_ptr = existing;
                }
            }
        }
        // SAFETY: `l2_ptr` is non-null and valid for the process lifetime.
        unsafe {
            (*l2_ptr).entries[l2_idx].store(canon_hp, Ordering::Release);
        }
    }

    fn clear_entry(&self, va: usize) {
        let Some((l1_idx, l2_idx)) = VehRadixTable::split_va(va) else {
            return;
        };
        let l2_ptr = self.l1[l1_idx].load(Ordering::Acquire);
        if l2_ptr.is_null() {
            return;
        }
        // SAFETY: `l2_ptr` is valid for the process lifetime.
        unsafe {
            (*l2_ptr).entries[l2_idx].store(0, Ordering::Release);
        }
    }
}

static VEH_SLOTS: LazyLock<VehSlotSlab> = LazyLock::new(VehSlotSlab::new);
static VEH_RADIX: LazyLock<VehRadixTable> = LazyLock::new(VehRadixTable::new);
static CANON_RADIX: LazyLock<CanonRadixTable> = LazyLock::new(CanonRadixTable::new);
static TIER3_ANY_DIRTY: AtomicBool = AtomicBool::new(false);

/// Lock-free, const-initialized 2-level dirty bitset covering all `1,048,576` possible
/// `MirrorVehSlot` IDs (`256` L1 summary words x `64` L2 words x `64` bits = `1,048,576` slots).
/// Const-initialized in BSS (zero `LazyLock` / `Once` synchronization and zero heap allocation
/// inside the lock-free VEH).
/// Producer order: `L2 -> L1 -> TIER3_ANY_DIRTY`; consumer order: `TIER3_ANY_DIRTY -> L1 -> L2`.
/// Eliminates the O(85,000) linear scan of `tier3_active_slots` in `sync_tier3_and_rearm` Phase 2.
const TIER3_DIRTY_L1_WORDS: usize = 256;
const TIER3_DIRTY_L2_WORDS: usize = TIER3_DIRTY_L1_WORDS * 64; // 16,384 words (128 KiB)

static TIER3_DIRTY_L1: [AtomicU64; TIER3_DIRTY_L1_WORDS] =
    [const { AtomicU64::new(0) }; TIER3_DIRTY_L1_WORDS];
static TIER3_DIRTY_L2: [AtomicU64; TIER3_DIRTY_L2_WORDS] =
    [const { AtomicU64::new(0) }; TIER3_DIRTY_L2_WORDS];

/// Record `slot_id` in the lock-free 2-level dirty bitset (`L2 -> L1 -> TIER3_ANY_DIRTY`).
/// Safe to call inside the lock-free VEH handler (zero locks, zero allocations).
#[inline]
fn mark_slot_dirty(slot_id: u32) {
    let idx = slot_id as usize;
    let word = idx >> 6;
    if word < TIER3_DIRTY_L2_WORDS {
        TIER3_DIRTY_L2[word].fetch_or(1u64 << (idx & 63), Ordering::Release);
        TIER3_DIRTY_L1[word >> 6].fetch_or(1u64 << (word & 63), Ordering::Release);
    }
    TIER3_ANY_DIRTY.store(true, Ordering::Release);
}

/// Drain every `slot_id` set in [`TIER3_DIRTY_L1`]/[`TIER3_DIRTY_L2`] (`L1 -> L2` order, strictly
/// after consumer swapped `TIER3_ANY_DIRTY` to `false`).
fn drain_dirty_slot_ids(out: &mut Vec<u32>) {
    out.clear();
    for (l1_i, l1_atom) in TIER3_DIRTY_L1.iter().enumerate() {
        let mut l1 = l1_atom.swap(0, Ordering::AcqRel);
        while l1 != 0 {
            let b1 = l1.trailing_zeros() as usize;
            l1 &= l1 - 1;
            let w = (l1_i << 6) | b1;
            let mut l2 = TIER3_DIRTY_L2[w].swap(0, Ordering::AcqRel);
            while l2 != 0 {
                let b2 = l2.trailing_zeros() as usize;
                l2 &= l2 - 1;
                out.push(((w << 6) | b2) as u32);
            }
        }
    }
}

/// Strict top-of-hierarchy lock serializing Tier 3 `VirtualProtect(PAGE_READONLY)` arming/re-arming
/// (writers) against kernel-write I/O target pinning/unprotection (readers).
///
/// Strict Lock DAG: `TIER3_PROTECT_LOCK` -> `POOL_REGISTRY` -> `VramMirrorPool::inner` ->
/// `sync_exec` -> `graphics_queue`.
///
/// NEVER acquired inside `mirror_veh_handler` / `handle_access_violation_lockfree` /
/// `gpu_readback_fault_handler`, and NEVER acquired while holding `XMEM` or `POOL_REGISTRY`.
static TIER3_PROTECT_LOCK: LazyLock<RwLock<()>> = LazyLock::new(|| RwLock::new(()));

/// Telemetry counters for lock-free VEH and Tier 3 / Ticket 05 coherency.
static VEH_WRITE_FAULTS: AtomicU64 = AtomicU64::new(0);
static VEH_READBACK_FAULTS: AtomicU64 = AtomicU64::new(0);
static HOT_WRITER_DEMOTIONS: AtomicU64 = AtomicU64::new(0);
static KERNEL_IO_UNPROTECTS: AtomicU64 = AtomicU64::new(0);
static TIER3_LAST_HOT_US: AtomicU64 = AtomicU64::new(0);
static TIER3_LAST_ACT_US: AtomicU64 = AtomicU64::new(0);
static TIER3_LAST_HOT_LIVE: AtomicU64 = AtomicU64::new(0);
static TIER3_LAST_ACT_LIVE: AtomicU64 = AtomicU64::new(0);
static TIER3_LAST_REARM: AtomicU64 = AtomicU64::new(0);
static TIER3_LAST_DEMOTE: AtomicU64 = AtomicU64::new(0);

/// Last-frame Tier 3 sync timing and queue-depth snapshot for `mirror_diag`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Tier3DiagStats {
    pub hot_us: u64,
    pub act_us: u64,
    pub hot_live: u64,
    pub act_live: u64,
    pub rearm_cnt: u64,
    pub demote_cnt: u64,
}

/// Snapshot last-frame Tier 3 sync timing and queue depths.
pub fn tier3_diag_stats() -> Tier3DiagStats {
    Tier3DiagStats {
        hot_us: TIER3_LAST_HOT_US.load(Ordering::Relaxed),
        act_us: TIER3_LAST_ACT_US.load(Ordering::Relaxed),
        hot_live: TIER3_LAST_HOT_LIVE.load(Ordering::Relaxed),
        act_live: TIER3_LAST_ACT_LIVE.load(Ordering::Relaxed),
        rearm_cnt: TIER3_LAST_REARM.load(Ordering::Relaxed),
        demote_cnt: TIER3_LAST_DEMOTE.load(Ordering::Relaxed),
    }
}

/// Optional Ticket 05 readback handler invoked on `PROT_MODE_GPU_NOACCESS` faults without
/// holding any XMem or presenter mutex: `(canonical_hp, fault_va_64k, is_pool_page, is_write) -> bool`.
pub type GpuReadbackFaultFn = fn(u64, usize, bool, bool) -> bool;
static GPU_READBACK_HANDLER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Active [`hamlet_vk::VramMirrorPool`] used by the deadlock-free Ticket 05 GPU→CPU readback
/// fault handler. Only mutated at presenter attach/detach (never under the XMem mutex).
static ACTIVE_MIRROR_POOL: LazyLock<RwLock<Option<Arc<hamlet_vk::VramMirrorPool>>>> =
    LazyLock::new(|| RwLock::new(None));

/// Apply `VirtualProtect` to each contiguous run of set 4 KiB slices in `mask_4k` within the
/// 64 KiB page starting at `va_64k`, leaving untouched sibling 4 KiB slices unaltered.
#[inline]
fn virtual_protect_4k_mask(va_64k: usize, mask_4k: u16, protect: u32) {
    #[cfg(windows)]
    {
        if mask_4k == ALL_4K_SLICES {
            let _ = virtual_protect_64k(va_64k, protect);
            return;
        }
        hamlet_vk::VramMirrorPool::for_each_4k_run(mask_4k, |start, count| {
            let mut old = 0u32;
            unsafe {
                VirtualProtect(
                    (va_64k + start * 4096) as *const c_void,
                    count * 4096,
                    protect,
                    &mut old,
                );
            }
        });
    }
    #[cfg(not(windows))]
    {
        let _ = (va_64k, mask_4k, protect);
    }
}

/// Recover a tracked 64 KiB alias whose backing mirror page was concurrently evicted,
/// invalidated, or detached while one or more 4 KiB slices still had `PAGE_NOACCESS` armed.
fn recover_unbacked_noaccess_page(fault_va_64k: usize) -> bool {
    if fault_va_64k == 0 {
        return false;
    }
    let end = fault_va_64k.saturating_add(GUEST_PAGE_SIZE as usize);
    let mut cur = fault_va_64k;
    let mut found_noaccess = false;
    while cur < end {
        let Some((state, prot, _, region_size)) = crate::sys::query_region(cur) else {
            break;
        };
        if state == MEM_COMMIT && (prot & 0xFF) == PAGE_NOACCESS {
            found_noaccess = true;
            break;
        }
        let step = region_size.max(4096);
        let next = cur.saturating_add(step);
        if next <= cur {
            break;
        }
        cur = next;
    }
    if !found_noaccess {
        return false;
    }
    let _ = virtual_protect_64k(fault_va_64k, PAGE_READWRITE);
    if let Some(slot_id) = VEH_RADIX.lookup_lockfree(fault_va_64k)
        && let Some(slot) = VEH_SLOTS.get(slot_id)
    {
        slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
        slot.tier3_dirty.store(false, Ordering::Release);
    }
    true
}

/// Deadlock-free Ticket 05 `VramGpuDirty` fault handler: waits on the producing GPU queue via
/// `VramMirrorPool::readback_vram_gpu_dirty_page_with_copy` (copies 64 KiB through the `HOST_CACHED`
/// `mem_type=3` staging ring with zero heap allocation and zero direct ReBAR CPU reads), updates
/// **Host Shadow**, restores alias protection, and returns `true` (`EXCEPTION_CONTINUE_EXECUTION`).
///
/// Acquires only `ACTIVE_MIRROR_POOL.read()` and `VramMirrorPool` readback synchronization locks
/// (`sync_exec`, the baseline batch ring, `queue`, `inner`; it may wait on a baseline batch fence
/// already submitted before the producing frame), plus non-blocking `POOL_REGISTRY.try_read()`
/// for sibling alias recovery; never acquires
/// `TIER3_PROTECT_LOCK`, `XMEM`, `GuestAliasSpace`, or the presenter mutex. Callers tearing down
/// the presenter MUST call `VramMirrorPool::destroy()` BEFORE `set_active_vram_mirror(None)` so
/// dropping a cloned `Arc<VramMirrorPool>` here never runs Vulkan teardown inside VEH.
fn gpu_readback_fault_handler(canon_hp: u64, fault_va_64k: usize, is_pool: bool, is_write: bool) -> bool {
    let pool = {
        ACTIVE_MIRROR_POOL
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    };
    let Some(pool) = pool else {
        return recover_unbacked_noaccess_page(fault_va_64k);
    };
    let key = PhysicalPageKey(canon_hp);
    let Some(demoted_to_pinned) = pool.readback_vram_gpu_dirty_page_with_copy(key, |gpu_bytes, baseline, gpu_mask| {
        if is_pool {
            // `pool.cpu_view` is permanently `PAGE_READWRITE`: write ONLY exact GPU-changed bytes
            // inside `gpu_mask` 4 KiB slices (preserving any untouched sibling CPU bytes).
            let dst_base = (canon_hp << GUEST_PAGE_SHIFT) as usize;
            hamlet_vk::VramMirrorPool::for_each_diff_run(gpu_bytes, baseline, gpu_mask, |off, bytes| {
                // SAFETY: `canon_hp << 16` is the pool's permanently mapped 64 KiB `cpu_view` page.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (dst_base + off) as *mut u8, bytes.len()) };
                crate::pagetrack::record_range_try(
                    (dst_base + off) as u64,
                    bytes.len() as u64,
                    crate::pagetrack::WriterKind::MirrorReadback,
                );
            });
        } else {
            // Private Tier 1 page: unprotect ONLY the GPU-written 4 KiB slices and write back ONLY
            // exact GPU-changed bytes (`staged[i] != base[i]`). Reset `MEM_WRITE_WATCH` ONLY when
            // `baseline.is_none()` (full-slice overwrite); when a baseline exists, preserve all
            // write-watch dirty bits so concurrent title CPU writes between `VirtualProtect` and
            // readback can never be lost.
            virtual_protect_4k_mask(fault_va_64k, gpu_mask, PAGE_READWRITE);
            hamlet_vk::VramMirrorPool::for_each_diff_run(gpu_bytes, baseline, gpu_mask, |off, bytes| {
                let dst = fault_va_64k + off;
                // SAFETY: `virtual_protect_4k_mask` restored `PAGE_READWRITE` on all `gpu_mask` slices.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                }
                crate::pagetrack::record_range_try(
                    dst as u64,
                    bytes.len() as u64,
                    crate::pagetrack::WriterKind::MirrorReadback,
                );
            });
            if baseline.is_none() {
                hamlet_vk::VramMirrorPool::for_each_4k_run(gpu_mask, |start, count| {
                    let off = start * 4096;
                    let len = count * 4096;
                    let _ = crate::sys::reset_write_watch(fault_va_64k + off, len);
                });
            }
        }
    }) else {
        return recover_unbacked_noaccess_page(fault_va_64k);
    };

    // Restore alias protection cleanly without acquiring XMem mutex.
    let slot_id = if fault_va_64k != 0 {
        VEH_RADIX.lookup_lockfree(fault_va_64k)
    } else {
        POOL_REGISTRY
            .try_read()
            .ok()
            .and_then(|g| g.slot_by_canon_hp.get(&canon_hp).copied())
    };
    let Some(slot_id) = slot_id else {
        if fault_va_64k != 0 {
            let _ = virtual_protect_64k(fault_va_64k, PAGE_READWRITE);
        }
        return true;
    };
    let Some(slot) = VEH_SLOTS.get(slot_id) else {
        if fault_va_64k != 0 {
            let _ = virtual_protect_64k(fault_va_64k, PAGE_READWRITE);
        }
        return true;
    };
    if demoted_to_pinned {
        if fault_va_64k != 0 {
            let _ = virtual_protect_64k(fault_va_64k, PAGE_READWRITE);
        }
        // Restore any sibling title aliases of this pool page if accessible without blocking XMem.
        if is_pool
            && let Ok(g) = POOL_REGISTRY.try_read()
            && let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp)
        {
            for &alias_va in aliases {
                let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
            }
        }
        slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
        if is_pool {
            slot.hot_writer_demoted.store(true, Ordering::Release);
            slot.pinned_host_no_rearm.store(true, Ordering::Release);
            slot.last_sync_hash.store(0, Ordering::Release);
            slot.cold_frames.store(0, Ordering::Release);
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
        } else {
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.tier3_dirty.store(false, Ordering::Release);
        }
    } else if is_pool {
        let hot = slot.is_hot_or_pinned();
        let io_pinned = slot.is_io_pinned();
        if is_write || hot || io_pinned {
            // STRICT ORDER: restore `PAGE_READWRITE` BEFORE publishing `tier3_dirty` +
            // `mark_slot_dirty` so Phase 2 can never re-arm `PAGE_READONLY` and then be
            // overwritten by a late `VirtualProtect(PAGE_READWRITE)` leaving the page RW + clean.
            if fault_va_64k != 0 {
                let _ = virtual_protect_64k(fault_va_64k, PAGE_READWRITE);
            }
            if !hot
                && !io_pinned
                && let Ok(g) = POOL_REGISTRY.try_read()
                && let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp)
            {
                for &alias_va in aliases {
                    if alias_va != fault_va_64k {
                        let _ = virtual_protect_64k(alias_va, PAGE_READONLY);
                    }
                }
            } else if (hot || io_pinned)
                && let Ok(g) = POOL_REGISTRY.try_read()
                && let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp)
            {
                for &alias_va in aliases {
                    if alias_va != fault_va_64k {
                        let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
                    }
                }
            }
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            slot.prot_mode.store(if hot || io_pinned { PROT_MODE_RW } else { PROT_MODE_TIER3_RO }, Ordering::Release);
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
        } else {
            // Read fault on a pool page: transition to Tier 3 PAGE_READONLY so future CPU reads
            // run at full DDR5 speed and any future CPU write traps into Tier 3 cleanly.
            if fault_va_64k != 0 {
                let _ = virtual_protect_64k(fault_va_64k, PAGE_READONLY);
            }
            if let Ok(g) = POOL_REGISTRY.try_read()
                && let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp)
            {
                for &alias_va in aliases {
                    if alias_va != fault_va_64k {
                        let _ = virtual_protect_64k(alias_va, PAGE_READONLY);
                    }
                }
            }
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
            if slot.tier3_dirty.load(Ordering::Acquire) {
                // Preserve any prior CPU write in `cpu_view` (left intact by diff-only readback)
                // so the next Phase 2 uploads it after the page exits `PROT_MODE_GPU_NOACCESS`.
                mark_slot_dirty(slot_id);
            }
        }
    } else {
        // Private Tier 1 page: already `PAGE_READWRITE` and tracked by `MEM_WRITE_WATCH`.
        slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
        slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
    }
    true
}

/// Bind or clear the active [`hamlet_vk::VramMirrorPool`] for Ticket 05 VEH readbacks.
///
/// Callers tearing down a presenter MUST invoke [`hamlet_vk::VramMirrorPool::destroy`] BEFORE
/// calling `set_active_vram_mirror(None)` so any VEH thread that cloned the `Arc` before clearing
/// sees `destroyed == true` and never runs Vulkan teardown on drop.
pub fn set_active_vram_mirror(pool: Option<Arc<hamlet_vk::VramMirrorPool>>) {
    let has_pool = pool.is_some();
    let prev = {
        let mut g = ACTIVE_MIRROR_POOL.write().unwrap_or_else(|p| p.into_inner());
        std::mem::replace(&mut *g, pool)
    };
    set_gpu_readback_handler(has_pool.then_some(gpu_readback_fault_handler));
    drop(prev);
}

/// Arm `PAGE_NOACCESS` on title **Host Shadow** aliases for canonical `(canon_hp, mask_4k)` pages
/// that the GPU just wrote (`VramGpuDirty`). Protects only the GPU-written 4 KiB slices (private
/// Tier 1 pages keep disjoint CPU slices on `MEM_WRITE_WATCH`; pool aliases keep their Tier 3
/// state — `PAGE_READONLY`, or `PAGE_READWRITE` hot slices synced by the per-frame hash pass via
/// `sync_tier3_page`'s CPU-slice upload), skips tightening while
/// `slot.io_pin_count > 0` (leaving `PAGE_READWRITE` until kernel I/O finishes), and NEVER
/// protects `pool.cpu_view`.
///
/// Lock order: acquires `TIER3_PROTECT_LOCK.write()` strictly BEFORE `POOL_REGISTRY.write()`.
pub fn arm_gpu_dirty_noaccess_for_pages(canon_pages: &[(u64, u16)]) {
    if canon_pages.is_empty() {
        return;
    }
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    for &(canon_hp, mask_4k) in canon_pages {
        if canon_hp == 0 || mask_4k == 0 {
            continue;
        }
        let is_pool = g.is_pool_canonical_hp(canon_hp);
        let Some(slot_id) = g.ensure_slot(canon_hp, is_pool) else {
            continue;
        };
        let Some(slot) = VEH_SLOTS.get(slot_id) else {
            continue;
        };
        if slot.is_io_pinned() {
            // Active kernel I/O is targeting this page: never tighten to
            // `PAGE_NOACCESS` (which would fail `ReadFile`/`DeviceIoControl` with
            // `ERROR_NOACCESS`). Leave `PAGE_READWRITE` until kernel I/O completes.
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
            continue;
        }
        let opt = hamlet_vk::vram_mirror::m7_v25_opt_enabled();
        let combined_mask = slot.gpu_noaccess_4k_mask.fetch_or(mask_4k, Ordering::AcqRel) | mask_4k;
        let prev_mode = slot.prot_mode.swap(PROT_MODE_GPU_NOACCESS, Ordering::AcqRel);
        if is_pool {
            if opt {
                let stays_rw = slot.stays_rw();
                if stays_rw {
                    g.remove_active_slot(slot_id);
                    if !g.tier3_hot_pos.contains_key(&slot_id) {
                        slot.last_sync_hash.store(0, Ordering::Release);
                        g.add_hot_slot(slot_id);
                    }
                } else {
                    g.add_active_slot(slot_id);
                }
                let was_dirty = slot.tier3_dirty.load(Ordering::Acquire);
                let arm_fresh_cpu_ro = !stays_rw
                    && !was_dirty
                    && prev_mode == PROT_MODE_RW
                    && combined_mask != ALL_4K_SLICES;
                // Protect every title section alias, NEVER `pool.cpu_view`!
                if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
                    for &alias_va in aliases {
                        if arm_fresh_cpu_ro {
                            // Fresh non-hot pool page whose aliases are still `PAGE_READWRITE`:
                            // arm sibling CPU slices `PAGE_READONLY` (matching `register_section_view`)
                            // so subsequent CPU writes fault and sync through Tier 3.
                            virtual_protect_4k_mask(alias_va, !combined_mask, PAGE_READONLY);
                        }
                        virtual_protect_4k_mask(alias_va, mask_4k, PAGE_NOACCESS);
                    }
                }
                if !stays_rw && (was_dirty || arm_fresh_cpu_ro) {
                    // Keep dirty active slots (and freshly RO-armed pages whose prior CPU writes
                    // landed while still `PAGE_READWRITE`) queued for Phase 2 so CPU-owned slices
                    // upload and re-arm back to `PAGE_READONLY`.
                    slot.tier3_dirty.store(true, Ordering::Release);
                    mark_slot_dirty(slot_id);
                }
            } else if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
                for &alias_va in aliases {
                    virtual_protect_4k_mask(alias_va, mask_4k, PAGE_NOACCESS);
                }
            }
        } else {
            let va_64k = (canon_hp << GUEST_PAGE_SHIFT) as usize;
            VEH_RADIX.set_entry(va_64k, slot_id);
            virtual_protect_4k_mask(va_64k, mask_4k, PAGE_NOACCESS);
        }
    }
}

/// Lock-free check whether any 4 KiB slice overlapping `[host_va, host_va + byte_len)` is
/// explicitly armed `PROT_MODE_GPU_NOACCESS` (`VramGpuDirty`).
///
/// Requires a non-zero `gpu_noaccess_4k_mask` matching `want_mask` (never treats `armed == 0` as
/// dirty) so callers deciding whether to skip a live header read only take the fast path when
/// those exact 4 KiB slices are armed `PAGE_NOACCESS`.
#[inline]
pub fn is_host_va_gpu_noaccess_slice(host_va: u64, byte_len: u64) -> bool {
    if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() || host_va < 0x10000 || byte_len == 0 {
        return false;
    }
    let start = host_va as usize;
    let end = start.saturating_add(byte_len as usize);
    let first_p = start & !(GUEST_PAGE_SIZE as usize - 1);
    let last_p = end.saturating_sub(1) & !(GUEST_PAGE_SIZE as usize - 1);
    let mut cur = first_p;
    loop {
        if let Some(slot_id) = VEH_RADIX.lookup_lockfree(cur)
            && let Some(slot) = VEH_SLOTS.get(slot_id)
            && slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS
        {
            let want_mask = slice_mask_4k_for_page(cur, start, end);
            let armed_mask = slot.gpu_noaccess_4k_mask.load(Ordering::Acquire);
            if armed_mask != 0 && (armed_mask & want_mask) != 0 {
                return true;
            }
        }
        if cur >= last_p {
            break;
        }
        cur = cur.saturating_add(GUEST_PAGE_SIZE as usize);
    }
    false
}

/// Keep a demoted (`PinnedHost`) or LRU-evicted **Spill Slab** pool page coherent with its
/// **Host Shadow** (`pool.cpu_view`) via unconditional zero-fault per-frame sync
/// (`tier3_hot_slots`), restoring `PAGE_READWRITE` across all title aliases.
///
/// For private (non-pool) pages, behaves identically to [`disarm_all_for_canonical_page`] because
/// private pages stay coherent via Tier 1 `MEM_WRITE_WATCH`.
///
/// Lock order: acquires `TIER3_PROTECT_LOCK.write()` strictly BEFORE `POOL_REGISTRY.write()`.
pub fn keep_pool_page_hot_sync(canon_hp: u64) {
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    let is_pool = g.is_pool_canonical_hp(canon_hp);
    if !is_pool {
        if let Some(&slot_id) = g.slot_by_canon_hp.get(&canon_hp) {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
                slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
                slot.tier3_dirty.store(false, Ordering::Release);
            }
            g.remove_active_slot(slot_id);
            g.remove_hot_slot(slot_id);
        }
        if canon_hp != 0 {
            let va_64k = (canon_hp << GUEST_PAGE_SHIFT) as usize;
            let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
            VEH_RADIX.clear_entry(va_64k);
        }
        return;
    }
    if let Some(slot_id) = g.ensure_slot(canon_hp, true) {
        if let Some(slot) = VEH_SLOTS.get(slot_id) {
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            slot.hot_writer_demoted.store(true, Ordering::Release);
            slot.pinned_host_no_rearm.store(true, Ordering::Release);
            slot.last_sync_hash.store(0, Ordering::Release);
            slot.cold_frames.store(0, Ordering::Release);
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.tier3_dirty.store(false, Ordering::Release);
        }
        g.remove_active_slot(slot_id);
        g.add_hot_slot(slot_id);
    }
    if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
        for &alias_va in aliases {
            let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
        }
    }
}

/// Disarm `PROT_MODE_GPU_NOACCESS` (`PAGE_NOACCESS`) on `canon_hp` after an explicit host
/// overwrite (such as `VramMirrorPool::mirror_host_range`) already transitioned the resident page
/// from `VramGpuDirty` back to `VramClean`.
pub fn disarm_gpu_noaccess_after_host_overwrite(canon_hp: u64) {
    if canon_hp == 0 {
        return;
    }
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    let Some(&slot_id) = g.slot_by_canon_hp.get(&canon_hp) else {
        return;
    };
    let Some(slot) = VEH_SLOTS.get(slot_id) else {
        return;
    };
    if slot.prot_mode.load(Ordering::Acquire) != PROT_MODE_GPU_NOACCESS {
        return;
    }
    slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
    let is_pool = g.is_pool_canonical_hp(canon_hp);
    if is_pool {
        let hot = slot.is_hot_or_pinned();
        let io_pinned = slot.is_io_pinned();
        if hot || slot.overlapped_io_count.load(Ordering::Acquire) > 0 {
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.last_sync_hash.store(0, Ordering::Release);
            g.remove_active_slot(slot_id);
            g.add_hot_slot(slot_id);
        } else {
            slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
            g.add_active_slot(slot_id);
        }
        let was_dirty = slot.tier3_dirty.load(Ordering::Acquire);
        if io_pinned || was_dirty {
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
        } else {
            slot.tier3_dirty.store(false, Ordering::Release);
        }
        let prot = if hot || io_pinned { PAGE_READWRITE } else { PAGE_READONLY };
        if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
            for &alias_va in aliases {
                let _ = virtual_protect_64k(alias_va, prot);
            }
        }
    } else {
        slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
        slot.tier3_dirty.store(false, Ordering::Release);
        let va_64k = (canon_hp << GUEST_PAGE_SHIFT) as usize;
        let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
        VEH_RADIX.clear_entry(va_64k);
    }
}

/// Disarm `PAGE_NOACCESS` / Tier 3 protection for a private or pool canonical 64 KiB page and
/// restore `PAGE_READWRITE` across its title aliases (or private VA).
///
/// Lock order: acquires `TIER3_PROTECT_LOCK.write()` strictly BEFORE `POOL_REGISTRY.write()`.
pub fn disarm_all_for_canonical_page(canon_hp: u64) {
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    let is_pool = g.is_pool_canonical_hp(canon_hp);
    if let Some(&slot_id) = g.slot_by_canon_hp.get(&canon_hp) {
        if let Some(slot) = VEH_SLOTS.get(slot_id) {
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.tier3_dirty.store(false, Ordering::Release);
        }
        g.remove_active_slot(slot_id);
        g.remove_hot_slot(slot_id);
    }
    if is_pool {
        if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
            for &alias_va in aliases {
                let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
            }
        }
    } else if canon_hp != 0 {
        let va_64k = (canon_hp << GUEST_PAGE_SHIFT) as usize;
        let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
        VEH_RADIX.clear_entry(va_64k);
    }
}

/// Presenter teardown: read every `PROT_MODE_GPU_NOACCESS` page back into **Host Shadow** while
/// the mirror pool is still active, then restore `PAGE_READWRITE` on every tracked title alias
/// (and private page) and reset all slots to `PROT_MODE_RW`, so title threads that keep running
/// after the presenter is gone never fault on a protection whose mirror page no longer exists.
///
/// Call BEFORE `VramMirrorPool::destroy()` / `set_active_vram_mirror(None)`, after GPU-dirty
/// arming has stopped (`set_vram_mirror_active(false)`). Never call while holding
/// `TIER3_PROTECT_LOCK` or `POOL_REGISTRY`.
///
/// Readback writes are fault-free (`teardown_readback_page`), so a range the title releases
/// concurrently is skipped rather than faulted on.
pub fn flush_and_disarm_all_protections() {
    let armed: Vec<(u64, u32, bool)> = {
        let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
        g.slot_by_canon_hp
            .iter()
            .filter(|&(_, &slot_id)| {
                VEH_SLOTS
                    .get(slot_id)
                    .is_some_and(|s| s.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS)
            })
            .map(|(&canon_hp, &slot_id)| (canon_hp, slot_id, g.is_pool_canonical_hp(canon_hp)))
            .collect()
    };
    let pool = ACTIVE_MIRROR_POOL.read().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(pool) = pool {
        for &(canon_hp, slot_id, is_pool) in &armed {
            let Some(slot) = VEH_SLOTS.get(slot_id) else {
                continue;
            };
            // Serialize with a VEH readback of the same page (same protocol as the VEH).
            while slot
                .readback_busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                std::thread::yield_now();
            }
            if slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS {
                teardown_readback_page(&pool, canon_hp, is_pool);
            }
            slot.readback_busy.store(false, Ordering::Release);
        }
    }
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    let tracked: Vec<(u64, u32)> = g.slot_by_canon_hp.iter().map(|(&hp, &id)| (hp, id)).collect();
    for (canon_hp, slot_id) in tracked {
        if let Some(slot) = VEH_SLOTS.get(slot_id) {
            if slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_RW
                && slot.gpu_noaccess_4k_mask.load(Ordering::Acquire) == 0
            {
                continue;
            }
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.tier3_dirty.store(false, Ordering::Release);
        }
        g.remove_active_slot(slot_id);
        g.remove_hot_slot(slot_id);
        if g.is_pool_canonical_hp(canon_hp) {
            if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
                for &alias_va in aliases {
                    let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
                }
            }
        } else if canon_hp != 0 {
            let va_64k = (canon_hp << GUEST_PAGE_SHIFT) as usize;
            let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
            VEH_RADIX.clear_entry(va_64k);
        }
    }
}

/// Write `canon_hp`'s GPU-changed bytes back to **Host Shadow** (`pool.cpu_view` for pool pages,
/// the private page itself otherwise) for [`flush_and_disarm_all_protections`]. Unlike the VEH
/// path no fault proves the target is still mapped, so every write goes through fault-free
/// `sys::try_write` (a range released concurrently is skipped, never faulted on).
fn teardown_readback_page(pool: &hamlet_vk::VramMirrorPool, canon_hp: u64, is_pool: bool) {
    let page_va = (canon_hp << GUEST_PAGE_SHIFT) as usize;
    let _ = pool.readback_vram_gpu_dirty_page_with_copy(PhysicalPageKey(canon_hp), |gpu_bytes, baseline, gpu_mask| {
        if !is_pool {
            virtual_protect_4k_mask(page_va, gpu_mask, PAGE_READWRITE);
        }
        hamlet_vk::VramMirrorPool::for_each_diff_run(gpu_bytes, baseline, gpu_mask, |off, bytes| {
            let _ = crate::sys::try_write(page_va + off, bytes);
        });
        if !is_pool && baseline.is_none() {
            hamlet_vk::VramMirrorPool::for_each_4k_run(gpu_mask, |start, count| {
                let _ = crate::sys::reset_write_watch(page_va + start * 4096, count * 4096);
            });
        }
    });
}

/// Install or clear the Ticket 05 lock-free GPU→CPU readback fault handler.
pub fn set_gpu_readback_handler(handler: Option<GpuReadbackFaultFn>) {
    let ptr = handler.map_or(std::ptr::null_mut(), |f| f as *mut c_void);
    GPU_READBACK_HANDLER.store(ptr, Ordering::Release);
}

#[inline]
fn virtual_protect_64k(va_64k: usize, protect: u32) -> Option<u32> {
    #[cfg(windows)]
    {
        let mut old = 0u32;
        let ok = unsafe {
            VirtualProtect(
                va_64k as *const c_void,
                GUEST_PAGE_SIZE as usize,
                protect,
                &mut old,
            )
        };
        (ok != 0).then_some(old)
    }
    #[cfg(not(windows))]
    {
        let _ = (va_64k, protect);
        None
    }
}

/// Apply `VirtualProtect` to a set of 64 KiB page VAs by sorting and coalescing contiguous
/// 64 KiB runs into single syscalls (collapsing hundreds of streaming-page TLB shootdowns into
/// a handful of calls). Falls back per-page if a contiguous run crosses two distinct Windows
/// `AllocationBase` section views.
fn virtual_protect_coalesced(vas: &mut [usize], protect: u32) {
    if vas.is_empty() {
        return;
    }
    if vas.len() == 1 {
        let _ = virtual_protect_64k(vas[0], protect);
        return;
    }
    vas.sort_unstable();
    let step = GUEST_PAGE_SIZE as usize;
    let mut i = 0usize;
    while i < vas.len() {
        let start = vas[i];
        let mut end = start.saturating_add(step);
        i += 1;
        while i < vas.len() {
            let v = vas[i];
            if v == end.saturating_sub(step) {
                i += 1;
            } else if v == end {
                end = end.saturating_add(step);
                i += 1;
            } else {
                break;
            }
        }
        let len = end - start;
        #[cfg(windows)]
        {
            let mut old = 0u32;
            // SAFETY: every 64 KiB VA in `[start, end)` is a live title section view pinned under
            // `POOL_REGISTRY`; fallback handles adjacent distinct `AllocationBase` boundaries.
            let ok = unsafe { VirtualProtect(start as *const c_void, len, protect, &mut old) };
            if ok == 0 && len > step {
                let mut cur = start;
                while cur < end {
                    let _ = virtual_protect_64k(cur, protect);
                    cur = cur.saturating_add(step);
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (start, len, protect);
        }
    }
}

/// First-priority VEH access-violation dispatcher (Deadlock Rule #4).
///
/// - **Tier 3 write faults (`PROT_MODE_TIER3_RO`) and benign SMP stale-TLB races:** strictly
///   lock-free and zero-allocation — marks `slot.tier3_dirty`, calls 64 KiB-aligned
///   `VirtualProtect(PAGE_READWRITE)` idempotently, and returns `true`
///   (`EXCEPTION_CONTINUE_EXECUTION`).
/// - **Ticket 05 `VramGpuDirty` faults (`PROT_MODE_GPU_NOACCESS`):** delegates to the dedicated
///   GPU→CPU readback path (`gpu_readback_fault_handler`), which synchronizes via
///   `ACTIVE_MIRROR_POOL.read()` + `VramMirrorPool` readback staging without ever acquiring
///   `TIER3_PROTECT_LOCK`, `XMEM`, `GuestAliasSpace`, or presenter mutexes.
/// - **Disarm races:** a fault on an address with no radix entry (or whose readback found nothing
///   left armed) whose page now permits the access was disarmed by another thread after it
///   faulted: returns `true` so the access is retried.
/// - Returns `false` (`EXCEPTION_CONTINUE_SEARCH`) for any other untracked address or genuine fault.
pub fn handle_access_violation_lockfree(fault_addr: usize, is_write: bool) -> bool {
    let Some(slot_id) = VEH_RADIX.lookup_lockfree(fault_addr) else {
        // Disarming a page restores its protection and then clears its radix entry, so a thread
        // that faulted while the page was still armed can arrive here with no entry. The access
        // faulted, so if the page now permits it another thread disarmed it in between: retry.
        return crate::sys::access_permitted(fault_addr, is_write);
    };
    let Some(slot) = VEH_SLOTS.get(slot_id) else {
        return false;
    };
    let va_64k = fault_addr & !(GUEST_PAGE_SIZE as usize - 1);
    let mode = slot.prot_mode.load(Ordering::Acquire);
    match mode {
        PROT_MODE_TIER3_RO if is_write => {
            // STRICT ORDER: unprotect to PAGE_READWRITE FIRST, THEN mark `tier3_dirty` +
            // `TIER3_ANY_DIRTY` so `sync_tier3_and_rearm` can never clear `tier3_dirty` and
            // re-arm RO before `VirtualProtect(PAGE_READWRITE)` executes (leaving the page RW + clean).
            let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
            VEH_WRITE_FAULTS.fetch_add(1, Ordering::Relaxed);
            // If `arm_gpu_dirty_noaccess_for_pages` armed GPU slices on this page while we were
            // calling `virtual_protect_64k`, immediately restore `PAGE_NOACCESS` on those GPU
            // slices. Re-checking `!slot.is_io_pinned()` preserves §1 kernel-I/O safety (and
            // `arm_gpu_dirty_noaccess_for_pages` never arms while `is_io_pinned()` is set).
            let post_gpu = slot.gpu_noaccess_4k_mask.load(Ordering::Acquire);
            if post_gpu != 0
                && !slot.is_io_pinned()
                && slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS
            {
                virtual_protect_4k_mask(va_64k, post_gpu, PAGE_NOACCESS);
            }
            true
        }
        PROT_MODE_TIER3_RO => {
            // Read fault on a tracked alias whose slot already transitioned to `PROT_MODE_TIER3_RO`:
            // recover sibling aliases left `PAGE_NOACCESS` when `POOL_REGISTRY.try_read()` was
            // contended during another alias's readback, as well as benign stale-TLB races.
            if let Some((state, prot, _, _)) = crate::sys::query_region(fault_addr) {
                let base_prot = prot & 0xFF;
                if state == MEM_COMMIT && base_prot == PAGE_NOACCESS {
                    let prot = if slot.hot_writer_demoted.load(Ordering::Acquire)
                        || slot.pinned_host_no_rearm.load(Ordering::Acquire)
                        || slot.io_pin_count.load(Ordering::Acquire) > 0
                        || slot.overlapped_io_count.load(Ordering::Acquire) > 0
                    {
                        PAGE_READWRITE
                    } else {
                        PAGE_READONLY
                    };
                    let _ = virtual_protect_64k(va_64k, prot);
                    return true;
                }
                if state == MEM_COMMIT && (base_prot == PAGE_READONLY || base_prot == PAGE_READWRITE) {
                    return true;
                }
            }
            false
        }
        PROT_MODE_GPU_NOACCESS => {
            if hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
                let slice_bit = 1u16 << ((fault_addr >> 12) & 15);
                let armed_mask = slot.gpu_noaccess_4k_mask.load(Ordering::Acquire);
                if armed_mask != 0 && (armed_mask & slice_bit) == 0 {
                    if is_write && slot.is_pool_page.load(Ordering::Acquire) {
                        // Faulted on a CPU-owned `PAGE_READONLY` 4 KiB slice of a partially
                        // `VramGpuDirty` pool page: handle as a lock-free Tier 3 write fault
                        // WITHOUT triggering a synchronous GPU readback. Unprotect only the
                        // faulting 4 KiB slice so GPU-owned sibling slices remain `PAGE_NOACCESS`.
                        // STRICT ORDER: unprotect FIRST, THEN set `tier3_dirty` + `mark_slot_dirty`.
                        virtual_protect_4k_mask(va_64k, slice_bit, PAGE_READWRITE);
                        slot.tier3_dirty.store(true, Ordering::Release);
                        mark_slot_dirty(slot_id);
                        VEH_WRITE_FAULTS.fetch_add(1, Ordering::Relaxed);
                        // Re-check against concurrent `arm_gpu_dirty_noaccess_for_pages` arming this slice.
                        if (slot.gpu_noaccess_4k_mask.load(Ordering::Acquire) & slice_bit) == 0 {
                            return true;
                        }
                        // Slice became GPU-owned concurrently: fall through to GPU readback below.
                    } else if !is_write {
                        if crate::sys::access_permitted(fault_addr, false) {
                            // Benign stale-TLB read fault on a CPU-owned slice already permitting reads.
                            return true;
                        }
                        if slot.is_pool_page.load(Ordering::Acquire)
                            && let Some((state, prot, _, _)) = crate::sys::query_region(fault_addr)
                            && state == MEM_COMMIT
                            && (prot & 0xFF) == PAGE_NOACCESS
                        {
                            // Sibling alias CPU slice left `PAGE_NOACCESS` (e.g. contended prior
                            // readback): recover just this CPU slice without stalling on GPU readback.
                            let target_prot = if slot.stays_rw() || slot.is_io_pinned() {
                                PAGE_READWRITE
                            } else {
                                PAGE_READONLY
                            };
                            virtual_protect_4k_mask(va_64k, slice_bit, target_prot);
                            if (slot.gpu_noaccess_4k_mask.load(Ordering::Acquire) & slice_bit) == 0 {
                                return true;
                            }
                        }
                    }
                }
            }
            let fn_ptr = GPU_READBACK_HANDLER.load(Ordering::Acquire);
            if fn_ptr.is_null() {
                return recover_unbacked_noaccess_page(va_64k) || crate::sys::access_permitted(fault_addr, is_write);
            }
            // Wait if another thread is already executing the synchronous readback for this exact
            // 64 KiB page so concurrent readers observe completed Host Shadow bytes without
            // pinning a CPU core at 100%.
            let mut spins = 0u32;
            while slot
                .readback_busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
                if slot.prot_mode.load(Ordering::Acquire) != PROT_MODE_GPU_NOACCESS {
                    return true;
                }
            }
            let handled = if slot.prot_mode.load(Ordering::Acquire) != PROT_MODE_GPU_NOACCESS {
                true
            } else {
                let canon_hp = slot.canonical_hp.load(Ordering::Acquire);
                let is_pool = slot.is_pool_page.load(Ordering::Acquire);
                // SAFETY: `fn_ptr` was installed by `set_gpu_readback_handler` from a `GpuReadbackFaultFn`.
                let handler: GpuReadbackFaultFn = unsafe { std::mem::transmute(fn_ptr) };
                let ok = handler(canon_hp, va_64k, is_pool, is_write);
                if ok {
                    VEH_READBACK_FAULTS.fetch_add(1, Ordering::Relaxed);
                }
                ok || crate::sys::access_permitted(fault_addr, is_write)
            };
            slot.readback_busy.store(false, Ordering::Release);
            handled
        }
        PROT_MODE_RW => {
            // Sibling-alias `PAGE_NOACCESS` recovery (contended `POOL_REGISTRY.try_read()` on
            // readback completion) and benign SMP stale-TLB fault race after another thread
            // unprotected or auto-demoted this tracked alias.
            if let Some((state, prot, _, _)) = crate::sys::query_region(fault_addr) {
                let base_prot = prot & 0xFF;
                if state == MEM_COMMIT && base_prot == PAGE_NOACCESS {
                    let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
                    if is_write {
                        slot.tier3_dirty.store(true, Ordering::Release);
                        mark_slot_dirty(slot_id);
                        VEH_WRITE_FAULTS.fetch_add(1, Ordering::Relaxed);
                    }
                    return true;
                }
                if state == MEM_COMMIT && (base_prot == PAGE_READWRITE || base_prot == PAGE_READONLY) {
                    if is_write {
                        if base_prot == PAGE_READONLY {
                            let _ = virtual_protect_64k(va_64k, PAGE_READWRITE);
                        }
                        slot.tier3_dirty.store(true, Ordering::Release);
                        mark_slot_dirty(slot_id);
                        VEH_WRITE_FAULTS.fetch_add(1, Ordering::Relaxed);
                    }
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Snapshot `(veh_write_faults, veh_readback_faults, hot_writer_demotions, kernel_io_unprotects)`.
pub fn veh_coherency_stats() -> (u64, u64, u64, u64) {
    (
        VEH_WRITE_FAULTS.load(Ordering::Relaxed),
        VEH_READBACK_FAULTS.load(Ordering::Relaxed),
        HOT_WRITER_DEMOTIONS.load(Ordering::Relaxed),
        KERNEL_IO_UNPROTECTS.load(Ordering::Relaxed),
    )
}

/// Lock-free per-pool O(1) atomic dirty bitmap keyed by page index `0..page_count`.
///
/// DirectStorage (`physical_page_write`), `XgCopy`, `CpuCopyAtExecute`, and BVH host writes mark
/// affected pages with zero page faults and zero locks.
pub struct PoolDirtyTracker {
    pub pool_id: u64,
    pub cpu_view: usize,
    pub page_count: usize,
    any_dirty: AtomicBool,
    dirty_words: Box<[AtomicU64]>,
}

impl PoolDirtyTracker {
    fn new(pool_id: u64, cpu_view: usize, page_count: usize) -> Self {
        let words = page_count.div_ceil(64);
        Self {
            pool_id,
            cpu_view,
            page_count,
            any_dirty: AtomicBool::new(false),
            dirty_words: (0..words).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
        }
    }

    /// Canonical 64 KiB host page number `(cpu_view >> 16) + idx` for page `idx` in this pool.
    #[inline]
    pub fn canonical_host_page(&self, idx: usize) -> u64 {
        ((self.cpu_view as u64) >> GUEST_PAGE_SHIFT) + idx as u64
    }

    /// Mark physical page `idx` dirty with O(1) atomic release semantics (zero faults, zero locks).
    #[inline]
    pub fn mark_page_idx(&self, idx: usize) {
        if idx >= self.page_count {
            return;
        }
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        self.dirty_words[word].fetch_or(bit, Ordering::Release);
        self.any_dirty.store(true, Ordering::Release);
    }

    /// Mark a contiguous run `[first_idx .. first_idx + count)` dirty atomically.
    pub fn mark_page_range(&self, first_idx: usize, count: usize) {
        let end = first_idx.saturating_add(count).min(self.page_count);
        if first_idx >= end {
            return;
        }
        for idx in first_idx..end {
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            self.dirty_words[word].fetch_or(bit, Ordering::Release);
        }
        self.any_dirty.store(true, Ordering::Release);
    }

    /// `true` if page `idx` currently has its Tier 2 dirty bit set (diagnostic / tests).
    pub fn is_page_dirty(&self, idx: usize) -> bool {
        if idx >= self.page_count {
            return false;
        }
        (self.dirty_words[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) != 0
    }

    /// Atomically drain all dirty bits into `out` as canonical 64 KiB host page numbers
    /// (`(cpu_view >> 16) + idx`).
    pub fn drain_dirty_into(&self, out: &mut Vec<u64>) {
        if !self.any_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        let base_hp = (self.cpu_view as u64) >> GUEST_PAGE_SHIFT;
        for (wi, w) in self.dirty_words.iter().enumerate() {
            let mut bits = w.swap(0, Ordering::AcqRel);
            if bits == 0 {
                continue;
            }
            let base_idx = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let idx = base_idx + tz;
                if idx < self.page_count {
                    out.push(base_hp + idx as u64);
                }
                bits &= bits - 1;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SectionViewMapping {
    len: usize,
    pool_id: u64,
    first_idx: usize,
    canonical_base_hp: u64,
}

#[derive(Default)]
struct PoolRegistryState {
    by_pool_id: BTreeMap<u64, Arc<PoolDirtyTracker>>,
    by_cpu_view: BTreeMap<usize, Arc<PoolDirtyTracker>>,
    /// Title section views: `view_va -> SectionViewMapping` (disjoint mapped intervals).
    section_views: BTreeMap<usize, SectionViewMapping>,
    /// Canonical 64 KiB host page -> lock-free `MirrorVehSlot` ID in `VEH_SLOTS`.
    slot_by_canon_hp: HashMap<u64, u32>,
    /// Reverse alias table: canonical 64 KiB host page -> all currently mapped 64 KiB title
    /// section-view VAs aliasing it (never includes `pool.cpu_view`).
    aliases_by_canon_hp: HashMap<u64, Vec<usize>>,
    /// Slot IDs currently armed for Tier 3 `PAGE_READONLY` dirty tracking.
    tier3_active_slots: Vec<u32>,
    /// O(1) membership + `swap_remove` index map for `tier3_active_slots`.
    tier3_active_pos: HashMap<u32, usize>,
    /// Slot IDs auto-demoted out of Tier 3 `PAGE_READONLY` (> 3 consecutive fault frames)
    /// that sync unconditionally from `pool.cpu_view` each frame with zero faults.
    tier3_hot_slots: Vec<u32>,
    /// O(1) membership + `swap_remove` index map for `tier3_hot_slots`.
    tier3_hot_pos: HashMap<u32, usize>,
}

impl PoolRegistryState {
    #[inline]
    fn add_active_slot(&mut self, slot_id: u32) {
        if !self.tier3_active_pos.contains_key(&slot_id) {
            let idx = self.tier3_active_slots.len();
            self.tier3_active_slots.push(slot_id);
            self.tier3_active_pos.insert(slot_id, idx);
        }
    }

    #[inline]
    fn remove_active_slot(&mut self, slot_id: u32) {
        if let Some(idx) = self.tier3_active_pos.remove(&slot_id) {
            self.tier3_active_slots.swap_remove(idx);
            if let Some(&moved) = self.tier3_active_slots.get(idx) {
                self.tier3_active_pos.insert(moved, idx);
            }
        }
    }

    #[inline]
    fn add_hot_slot(&mut self, slot_id: u32) {
        if !self.tier3_hot_pos.contains_key(&slot_id) {
            let idx = self.tier3_hot_slots.len();
            self.tier3_hot_slots.push(slot_id);
            self.tier3_hot_pos.insert(slot_id, idx);
        }
    }

    #[inline]
    fn remove_hot_slot(&mut self, slot_id: u32) {
        if let Some(idx) = self.tier3_hot_pos.remove(&slot_id) {
            self.tier3_hot_slots.swap_remove(idx);
            if let Some(&moved) = self.tier3_hot_slots.get(idx) {
                self.tier3_hot_pos.insert(moved, idx);
            }
        }
    }
    fn ensure_slot(&mut self, canon_hp: u64, is_pool_page: bool) -> Option<u32> {
        if let Some(&id) = self.slot_by_canon_hp.get(&canon_hp) {
            return Some(id);
        }
        let id = VEH_SLOTS.alloc(canon_hp, is_pool_page)?;
        self.slot_by_canon_hp.insert(canon_hp, id);
        Some(id)
    }

    fn is_pool_canonical_hp(&self, canon_hp: u64) -> bool {
        let Some(va) = canon_hp.checked_shl(GUEST_PAGE_SHIFT) else {
            return false;
        };
        let va_usize = va as usize;
        self.by_cpu_view.range(..=va_usize).next_back().is_some_and(|(&cv, pool)| {
            va_usize - cv < pool.page_count.saturating_mul(GUEST_PAGE_SIZE as usize)
        })
    }
}

static POOL_REGISTRY: LazyLock<RwLock<PoolRegistryState>> = LazyLock::new(|| RwLock::new(PoolRegistryState::default()));

/// Non-pool host pages marked dirty by Hamlet-initiated writes (`XgCopy`, `CpuCopyAtExecute`,
/// BVH host writes, DirectStorage memory-destination writes).
static EXTRA_TIER2_DIRTY: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Register an eagerly mapped physical page pool (`cpu_view` is permanently `PAGE_READWRITE`).
pub fn register_pool(pool_id: u64, cpu_view: usize, page_count: usize) -> Arc<PoolDirtyTracker> {
    let tracker = Arc::new(PoolDirtyTracker::new(pool_id, cpu_view, page_count));
    if cpu_view != 0 && page_count > 0 {
        let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
        g.by_pool_id.insert(pool_id, Arc::clone(&tracker));
        g.by_cpu_view.insert(cpu_view, Arc::clone(&tracker));
        let base_hp = (cpu_view as u64) >> GUEST_PAGE_SHIFT;
        for idx in 0..page_count {
            CANON_RADIX.set_entry(cpu_view + idx * GUEST_PAGE_SIZE as usize, base_hp + idx as u64);
        }
    }
    tracker
}

/// Unregister a freed physical page pool from active canonical lookup and dirty draining.
pub fn unregister_pool(pool_id: u64) {
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    if let Some(t) = g.by_pool_id.remove(&pool_id) {
        g.by_cpu_view.remove(&t.cpu_view);
        let removed_views: Vec<(usize, usize)> = g
            .section_views
            .iter()
            .filter_map(|(&va, m)| (m.pool_id == pool_id).then_some((va, m.len)))
            .collect();
        for (va, len) in removed_views {
            g.section_views.remove(&va);
            let pages = len / (GUEST_PAGE_SIZE as usize);
            for k in 0..pages {
                let alias_va = va + k * GUEST_PAGE_SIZE as usize;
                VEH_RADIX.clear_entry(alias_va);
                CANON_RADIX.clear_entry(alias_va);
            }
        }
        let base_hp = (t.cpu_view as u64) >> GUEST_PAGE_SHIFT;
        for idx in 0..t.page_count {
            CANON_RADIX.clear_entry(t.cpu_view + idx * GUEST_PAGE_SIZE as usize);
            let canon_hp = base_hp + idx as u64;
            g.aliases_by_canon_hp.remove(&canon_hp);
            if let Some(slot_id) = g.slot_by_canon_hp.remove(&canon_hp) {
                if let Some(slot) = VEH_SLOTS.get(slot_id) {
                    slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
                    slot.tier3_dirty.store(false, Ordering::Release);
                }
                g.remove_active_slot(slot_id);
                g.remove_hot_slot(slot_id);
            }
        }
    }
}

/// Register a mapped title section view `[va, va + len)` aliasing consecutive pages
/// `[first_idx .. first_idx + len / 64K)` of physical pool `pool_id`.
///
/// Updates the reverse alias table, publishes every 64 KiB page into the lock-free VEH and
/// canonical radix tables, and synchronizes newly mapped aliases with each physical page's
/// current protection state (`PAGE_READONLY` for Tier 3 `VramClean`, `PAGE_NOACCESS` for
/// `VramGpuDirty`).
pub fn register_section_view(va: usize, len: usize, pool_id: u64, first_idx: usize) {
    if va == 0 || len == 0 {
        return;
    }
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    let Some(canonical_base_hp) = g.by_pool_id.get(&pool_id).map(|p| p.canonical_host_page(first_idx)) else {
        return;
    };
    if let Some(old) = g.section_views.insert(
        va,
        SectionViewMapping { len, pool_id, first_idx, canonical_base_hp },
    ) {
        let old_pages = old.len / (GUEST_PAGE_SIZE as usize);
        let new_pages = len / (GUEST_PAGE_SIZE as usize);
        for k in new_pages..old_pages {
            let stale_va = va + k * GUEST_PAGE_SIZE as usize;
            VEH_RADIX.clear_entry(stale_va);
            CANON_RADIX.clear_entry(stale_va);
        }
    }
    let pages = len / (GUEST_PAGE_SIZE as usize);
    for k in 0..pages {
        let alias_va = va + k * GUEST_PAGE_SIZE as usize;
        let canon_hp = canonical_base_hp + k as u64;
        CANON_RADIX.set_entry(alias_va, canon_hp);
        let Some(slot_id) = g.ensure_slot(canon_hp, true) else {
            continue;
        };
        let list = g.aliases_by_canon_hp.entry(canon_hp).or_default();
        if !list.contains(&alias_va) {
            list.push(alias_va);
        }
        VEH_RADIX.set_entry(alias_va, slot_id);
        // Synchronize the newly mapped alias with the physical page's active protection state.
        // Never tighten to PAGE_READONLY while kernel I/O holds an active pin or the page is demoted.
        if let Some(slot) = VEH_SLOTS.get(slot_id) {
            match slot.prot_mode.load(Ordering::Acquire) {
                PROT_MODE_TIER3_RO if !slot.is_hot_or_pinned() && !slot.is_io_pinned() => {
                    let _ = virtual_protect_64k(alias_va, PAGE_READONLY);
                }
                PROT_MODE_GPU_NOACCESS if !slot.is_io_pinned() => {
                    let m = slot.gpu_noaccess_4k_mask.load(Ordering::Acquire);
                    if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() || m == 0 || m == ALL_4K_SLICES {
                        let _ = virtual_protect_64k(alias_va, PAGE_NOACCESS);
                    } else {
                        // A fresh view maps `PAGE_READWRITE`: keep non-hot CPU slices Tier 3
                        // tracked (`PAGE_READONLY`) so their writes still fault and sync.
                        if !slot.is_hot_or_pinned() {
                            virtual_protect_4k_mask(alias_va, !m, PAGE_READONLY);
                        }
                        virtual_protect_4k_mask(alias_va, m, PAGE_NOACCESS);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Unregister any title section view overlapping `[va, va + len)` from the reverse alias table
/// and lock-free VEH / canonical radix tables (must be called before `UnmapViewOfFile*`).
pub fn unregister_section_view(va: usize, len: usize) {
    if va == 0 {
        return;
    }
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    let removed: Vec<(usize, SectionViewMapping)> = if len == 0 {
        g.section_views.remove(&va).map(|m| vec![(va, m)]).unwrap_or_default()
    } else {
        let end = va.saturating_add(len);
        let keys: Vec<usize> = g
            .section_views
            .range(..end)
            .filter_map(|(&start, m)| (start.saturating_add(m.len) > va).then_some(start))
            .collect();
        keys.into_iter()
            .filter_map(|k| g.section_views.remove(&k).map(|m| (k, m)))
            .collect()
    };
    for (start, m) in removed {
        let pages = m.len / (GUEST_PAGE_SIZE as usize);
        for k in 0..pages {
            let alias_va = start + k * GUEST_PAGE_SIZE as usize;
            let canon_hp = m.canonical_base_hp + k as u64;
            VEH_RADIX.clear_entry(alias_va);
            CANON_RADIX.clear_entry(alias_va);
            if let Some(list) = g.aliases_by_canon_hp.get_mut(&canon_hp) {
                list.retain(|&v| v != alias_va);
                if list.is_empty() {
                    g.aliases_by_canon_hp.remove(&canon_hp);
                }
            }
        }
    }
}

/// Snapshot all currently mapped 64 KiB title section-view alias VAs for canonical page `canon_hp`
/// (never includes `pool.cpu_view`; diagnostic / tests).
pub fn title_aliases_for_canonical_page(canon_hp: u64) -> Vec<usize> {
    POOL_REGISTRY
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .aliases_by_canon_hp
        .get(&canon_hp)
        .cloned()
        .unwrap_or_default()
}

/// `true` if `canon_hp` is currently out of Tier 3 `PAGE_READONLY` trapping (hot-writer demoted,
/// pinned host, or has an in-flight overlapped kernel-write IRP).
pub fn is_tier3_hot_writer_demoted(canon_hp: u64) -> bool {
    let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
    g.slot_by_canon_hp
        .get(&canon_hp)
        .and_then(|&id| VEH_SLOTS.get(id))
        .is_some_and(|s| s.stays_rw())
}

/// Arm Tier 3 `PAGE_READONLY` protection across every mapped title alias of canonical pool page
/// `canon_hp` (never protecting `pool.cpu_view`), and immediately invoke `copy_from_cpu_view`
/// strictly AFTER clearing dirty + arming `PAGE_READONLY` so no concurrent store is dropped.
pub fn arm_tier3_for_canonical_pages(
    canon_pages: &[u64],
    mut copy_from_cpu_view: impl FnMut(u64) -> bool,
) {
    if canon_pages.is_empty() {
        return;
    }
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    for &canon_hp in canon_pages {
        if canon_hp == 0 || !g.is_pool_canonical_hp(canon_hp) {
            continue;
        }
        let Some(slot_id) = g.ensure_slot(canon_hp, true) else {
            continue;
        };
        let Some(slot) = VEH_SLOTS.get(slot_id) else {
            continue;
        };
        let opt = hamlet_vk::vram_mirror::m7_v25_opt_enabled();
        let is_gpu_noaccess = slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS;
        if is_gpu_noaccess && !opt {
            continue;
        }
        if slot.stays_rw() {
            g.remove_active_slot(slot_id);
            g.add_hot_slot(slot_id);
            // SAFETY: `canon_hp` is verified in `g.is_pool_canonical_hp` while `POOL_REGISTRY` is held.
            let _ = unsafe { sync_pool_slot_hashed(slot, canon_hp, true, &mut copy_from_cpu_view) };
            continue;
        }
        g.add_active_slot(slot_id);
        if slot.io_pin_count.load(Ordering::Acquire) > 0 {
            // Active synchronous kernel I/O is writing into this page: DO NOT arm PAGE_READONLY.
            // Keep `tier3_dirty` + `TIER3_ANY_DIRTY` set so the next frame syncs and arms RO once
            // the I/O finishes, and copy current `cpu_view` bytes safely.
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
            let _ = copy_from_cpu_view(canon_hp);
            continue;
        }
        if is_gpu_noaccess {
            let gpu_mask = slot.gpu_noaccess_4k_mask.load(Ordering::Acquire);
            if gpu_mask != 0
                && gpu_mask != ALL_4K_SLICES
                && !slot.readback_busy.load(Ordering::Acquire)
            {
                slot.tier3_dirty.store(false, Ordering::SeqCst);
                slot.last_sync_hash.store(0, Ordering::Relaxed);
                if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
                    for &alias_va in aliases {
                        virtual_protect_4k_mask(alias_va, !gpu_mask, PAGE_READONLY);
                    }
                }
                let _ = copy_from_cpu_view(canon_hp);
            } else if slot.tier3_dirty.load(Ordering::Acquire) {
                mark_slot_dirty(slot_id);
            }
            continue;
        }
        // Strict 3-step arming: (1) clear dirty -> (2) RO on all title aliases -> (3) copy from cpu_view.
        slot.tier3_dirty.store(false, Ordering::SeqCst);
        slot.last_sync_hash.store(0, Ordering::Relaxed);
        slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
        if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
            for &alias_va in aliases {
                let _ = virtual_protect_64k(alias_va, PAGE_READONLY);
            }
        }
        let _ = copy_from_cpu_view(canon_hp);
    }
}

/// Disarm Tier 3 / `PAGE_NOACCESS` protection on `canon_hp`, restoring `PAGE_READWRITE` across
/// all mapped title aliases (used on eviction to Spill Slab, demotion to `PinnedHost`, or unmap).
///
/// Lock order: acquires `TIER3_PROTECT_LOCK.write()` strictly BEFORE `POOL_REGISTRY.write()`.
pub fn disarm_protection_for_canonical_page(canon_hp: u64) {
    let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
    if let Some(&slot_id) = g.slot_by_canon_hp.get(&canon_hp) {
        if let Some(slot) = VEH_SLOTS.get(slot_id) {
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            slot.tier3_dirty.store(false, Ordering::Release);
        }
        g.remove_active_slot(slot_id);
        g.remove_hot_slot(slot_id);
    }
    if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
        for &alias_va in aliases {
            let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
        }
    }
}

/// Sweep `PENDING_OVERLAPPED_IO` using Windows' official `HasOverlappedIoCompleted` condition
/// (`(DWORD)OVERLAPPED.Internal != STATUS_PENDING (0x0000_0103)`), read safely via fault-free
/// `sys::try_read_into`. Only sweeps entries with `syscall_returned == true` (guaranteeing the
/// kernel already wrote `STATUS_PENDING` before returning `ERROR_IO_PENDING`), retiring completed
/// or cancelled IRPs across ALL Win32 completion paths (`ReadFileEx` APCs, `hEvent` waits,
/// `HasOverlappedIoCompleted`, threadpool I/O, `CancelIo`, `CancelIoEx`, `CloseHandle`, or
/// unmapped/freed `OVERLAPPED` structs).
fn sweep_completed_overlapped_io() {
    #[cfg(windows)]
    {
        const STATUS_PENDING: u32 = 0x0000_0103;
        let keys: Vec<usize> = {
            let map = PENDING_OVERLAPPED_IO.lock().unwrap_or_else(|p| p.into_inner());
            if map.is_empty() {
                return;
            }
            map.iter()
                .filter_map(|(&k, entry)| entry.syscall_returned.then_some(k))
                .collect()
        };
        if keys.is_empty() {
            return;
        }
        let mut completed_keys = Vec::new();
        let mut buf = [0u8; 4];
        for ov_key in keys {
            let still_pending = crate::sys::try_read_into(ov_key, &mut buf)
                && u32::from_le_bytes(buf) == STATUS_PENDING;
            if !still_pending {
                completed_keys.push(ov_key);
            }
        }
        if !completed_keys.is_empty() {
            let mut released = Vec::new();
            {
                let mut map = PENDING_OVERLAPPED_IO.lock().unwrap_or_else(|p| p.into_inner());
                for k in completed_keys {
                    if let Some(entry) = map.remove(&k) {
                        released.push(entry.slots);
                    }
                }
            }
            for slots in released {
                release_overlapped_slots(&slots);
            }
        }
    }
}

enum Tier3CopyCb<'a> {
    Seq(&'a mut dyn FnMut(u64) -> bool),
    Par(&'a (dyn Fn(u64) -> bool + Sync)),
}

impl Tier3CopyCb<'_> {
    #[inline]
    fn call_one(&mut self, hp: u64) -> bool {
        match self {
            Self::Seq(f) => f(hp),
            Self::Par(f) => f(hp),
        }
    }
}

fn sync_tier3_and_rearm_inner(frame_idx: u64, mut cb: Tier3CopyCb<'_>) -> (usize, usize) {
    let opt = hamlet_vk::vram_mirror::m7_v25_opt_enabled();
    // Always sweep pending overlapped entries (O(1) no-op when empty) so `overlapped_io_count`
    // can never leak regardless of `HAMLET_M7_V25_OPT`.
    sweep_completed_overlapped_io();
    let mut refreshed = 0usize;
    let mut newly_demoted: Vec<u32> = Vec::new();
    let mut cold_rearm: Vec<u32> = Vec::new();

    // Phase 1 (NO `TIER3_PROTECT_LOCK` held!): hash-skip & copy `tier3_hot_slots` under
    // `POOL_REGISTRY.read()` so title I/O threads calling `begin_kernel_write_target` are never
    // blocked by 64 KiB content hashing.
    let t_hot = std::time::Instant::now();
    let hot_live: usize;
    let act_live: usize;
    {
        let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
        hot_live = g.tier3_hot_slots.len();
        act_live = g.tier3_active_slots.len();
        let mut candidates: Vec<(u32, u64, bool)> = Vec::with_capacity(hot_live);
        for &slot_id in &g.tier3_hot_slots {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                // `PROT_MODE_GPU_NOACCESS` hot slots stay included: only their GPU-written 4 KiB
                // slices are protected, so title writes to the remaining `PAGE_READWRITE` slices
                // are tracked by nothing but this hash (`sync_tier3_page` uploads just those
                // CPU-owned slices while the page is `VramGpuDirty`).
                let canon_hp = slot.canonical_hp.load(Ordering::Acquire);
                if canon_hp == 0 {
                    continue;
                }
                let dirty = slot.tier3_dirty.swap(false, Ordering::AcqRel);
                candidates.push((slot_id, canon_hp, dirty));
            }
        }
        match (&mut cb, opt && candidates.len() >= 16) {
            (Tier3CopyCb::Par(par_copy), true) => {
                let par_refreshed = AtomicUsize::new(0);
                let par_copy = *par_copy;
                crate::bvh::parallel_run_tex(6, candidates.len(), &|i| {
                    let (slot_id, canon_hp, dirty) = candidates[i];
                    if let Some(slot) = VEH_SLOTS.get(slot_id) {
                        // SAFETY: `POOL_REGISTRY.read()` pins every live `pool.cpu_view` page until
                        // `parallel_run_tex` joins all workers; every `slot_id` in `tier3_hot_slots`
                        // has a distinct `canon_hp`, so `par_copy` targets disjoint slots.
                        if unsafe { sync_pool_slot_hashed(slot, canon_hp, dirty, &mut |hp| par_copy(hp)) } {
                            par_refreshed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
                refreshed += par_refreshed.load(Ordering::Relaxed);
            }
            _ => {
                for &(slot_id, canon_hp, dirty) in &candidates {
                    if let Some(slot) = VEH_SLOTS.get(slot_id) {
                        // SAFETY: `tier3_hot_slots` holds live pool pages pinned by `POOL_REGISTRY.read()`.
                        if unsafe { sync_pool_slot_hashed(slot, canon_hp, dirty, &mut |hp| cb.call_one(hp)) } {
                            refreshed += 1;
                        }
                    }
                }
            }
        }
        if opt {
            for &(slot_id, _, _) in &candidates {
                if let Some(slot) = VEH_SLOTS.get(slot_id)
                    && !slot.is_io_pinned()
                {
                    let is_hot = slot.is_hot_or_pinned();
                    if !is_hot || slot.cold_frames.load(Ordering::Relaxed) >= TIER3_COLD_REARM_FRAMES {
                        cold_rearm.push(slot_id);
                    }
                }
            }
        }
    }
    let hot_us = t_hot.elapsed().as_micros() as u64;
    let t_act = std::time::Instant::now();
    let rearm_cnt = cold_rearm.len() as u64;

    // Phase 2: Acquire `TIER3_PROTECT_LOCK.write()` ONLY if we have dirty active slots or cold
    // slots ready to re-arm `PAGE_READONLY`.
    let has_dirty_active = TIER3_ANY_DIRTY.swap(false, Ordering::AcqRel);
    if has_dirty_active || !cold_rearm.is_empty() {
        let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
        if has_dirty_active {
            let mut dirty_ids: Vec<u32> = Vec::new();
            if opt {
                drain_dirty_slot_ids(&mut dirty_ids);
            }
            let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
            let slot_slice: &[u32] = if opt {
                &dirty_ids
            } else {
                &g.tier3_active_slots
            };
            struct PartialAliasProtect {
                slot_id: u32,
                alias_va: usize,
                mask: u16,
            }
            fn queue_slot_aliases(
                aliases_map: &HashMap<u64, Vec<usize>>,
                canon_hp: u64,
                slot_id: u32,
                is_gpu_noaccess: bool,
                cpu_mask: u16,
                full_vas: &mut Vec<usize>,
                partial: &mut Vec<PartialAliasProtect>,
            ) {
                if let Some(aliases) = aliases_map.get(&canon_hp) {
                    if is_gpu_noaccess {
                        for &alias_va in aliases {
                            partial.push(PartialAliasProtect {
                                slot_id,
                                alias_va,
                                mask: cpu_mask,
                            });
                        }
                    } else {
                        full_vas.extend_from_slice(aliases);
                    }
                }
            }
            let mut ro_alias_vas: Vec<usize> = Vec::new();
            let mut rw_alias_vas: Vec<usize> = Vec::new();
            let mut partial_ro_aliases: Vec<PartialAliasProtect> = Vec::new();
            let mut partial_rw_aliases: Vec<PartialAliasProtect> = Vec::new();
            let mut copy_only: Vec<u64> = Vec::new();
            let mut copy_and_hash: Vec<(u32, u64)> = Vec::new();
            for &slot_id in slot_slice {
                if opt && !g.tier3_active_pos.contains_key(&slot_id) {
                    continue;
                }
                let Some(slot) = VEH_SLOTS.get(slot_id) else {
                    continue;
                };
                let already_hot = slot.is_hot_or_pinned();
                let ov_active = slot.overlapped_io_count.load(Ordering::Acquire) > 0;
                let io_pinned = slot.io_pin_count.load(Ordering::Acquire) > 0;
                if !already_hot && !ov_active && !io_pinned && !slot.tier3_dirty.load(Ordering::Acquire) {
                    continue;
                }
                let is_gpu_noaccess = slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS;
                if is_gpu_noaccess && !opt {
                    continue;
                }
                let gpu_mask = if is_gpu_noaccess {
                    slot.gpu_noaccess_4k_mask.load(Ordering::Acquire)
                } else {
                    0
                };
                if is_gpu_noaccess {
                    if gpu_mask == 0 || slot.readback_busy.load(Ordering::Acquire) {
                        // Concurrent VEH readback is active or finishing on this slot:
                        // keep it queued for next frame without racing readback's VirtualProtect.
                        mark_slot_dirty(slot_id);
                        continue;
                    }
                    if gpu_mask == ALL_4K_SLICES {
                        // All 16 slices are GPU-owned (`PAGE_NOACCESS`): nothing to upload or
                        // re-arm on CPU slices, but still move hot/overlapped slots to
                        // `tier3_hot_slots` (preserving `PROT_MODE_GPU_NOACCESS`). Any non-hot
                        // `tier3_dirty` flag stays intact so a subsequent read-fault readback
                        // re-queues it.
                        if already_hot || ov_active {
                            slot.tier3_dirty.store(false, Ordering::Release);
                            slot.last_sync_hash.store(0, Ordering::Relaxed);
                            newly_demoted.push(slot_id);
                        } else if io_pinned {
                            slot.tier3_dirty.store(true, Ordering::Release);
                            mark_slot_dirty(slot_id);
                        }
                        continue;
                    }
                }
                let cpu_mask = !gpu_mask;
                let canon_hp = slot.canonical_hp.load(Ordering::Acquire);
                if already_hot || ov_active {
                    if !is_gpu_noaccess {
                        slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
                    }
                    slot.tier3_dirty.store(false, Ordering::Release);
                    queue_slot_aliases(
                        &g.aliases_by_canon_hp,
                        canon_hp,
                        slot_id,
                        is_gpu_noaccess,
                        cpu_mask,
                        &mut rw_alias_vas,
                        &mut partial_rw_aliases,
                    );
                    if canon_hp != 0 {
                        copy_and_hash.push((slot_id, canon_hp));
                    }
                    newly_demoted.push(slot_id);
                    continue;
                }
                if io_pinned {
                    slot.tier3_dirty.store(true, Ordering::Release);
                    mark_slot_dirty(slot_id);
                    if canon_hp != 0 {
                        copy_only.push(canon_hp);
                    }
                    continue;
                }
                let prev_f = slot.last_fault_frame.swap(frame_idx, Ordering::Relaxed);
                let prev_streak = slot.fault_streak.load(Ordering::Relaxed);
                // Under `HAMLET_M7_V25_OPT=1`, detect 1-, 2-, 3-, and 4-frame ring buffers
                // (double/triple-buffered upload rings fault every 2-3 frames); under `=0`,
                // restore M7-V2's strict consecutive-frame streak (`prev_f + 1`).
                let in_streak_window = if opt {
                    prev_f != 0 && frame_idx <= prev_f.saturating_add(4)
                } else {
                    prev_f != 0 && (frame_idx == prev_f.saturating_add(1) || frame_idx == prev_f)
                };
                let streak = if in_streak_window {
                    if frame_idx == prev_f {
                        prev_streak.max(1)
                    } else {
                        prev_streak.saturating_add(1)
                    }
                } else {
                    1
                };
                slot.fault_streak.store(streak, Ordering::Relaxed);
                if streak > TIER3_HOT_WRITER_STREAK_LIMIT {
                    slot.hot_writer_demoted.store(true, Ordering::Release);
                    if !is_gpu_noaccess {
                        slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
                    }
                    slot.tier3_dirty.store(false, Ordering::Release);
                    queue_slot_aliases(
                        &g.aliases_by_canon_hp,
                        canon_hp,
                        slot_id,
                        is_gpu_noaccess,
                        cpu_mask,
                        &mut rw_alias_vas,
                        &mut partial_rw_aliases,
                    );
                    if canon_hp != 0 {
                        copy_and_hash.push((slot_id, canon_hp));
                    }
                    newly_demoted.push(slot_id);
                    HOT_WRITER_DEMOTIONS.fetch_add(1, Ordering::Relaxed);
                } else {
                    // STRICT ORDER (Ticket 04):
                    // (1) clear dirty bit -> (2) PAGE_READONLY across ALL title aliases (only
                    //     CPU-owned `!gpu_mask` slices when `PROT_MODE_GPU_NOACCESS`) -> (3) copy
                    //     from cpu_view (`sync_tier3_page` uploads `!gpu_written_4k_mask`).
                    // Normal RO re-arms never read `last_sync_hash`, so skip the 64 KiB hash!
                    slot.tier3_dirty.store(false, Ordering::SeqCst);
                    slot.last_sync_hash.store(0, Ordering::Relaxed);
                    if !is_gpu_noaccess {
                        slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
                    }
                    queue_slot_aliases(
                        &g.aliases_by_canon_hp,
                        canon_hp,
                        slot_id,
                        is_gpu_noaccess,
                        cpu_mask,
                        &mut ro_alias_vas,
                        &mut partial_ro_aliases,
                    );
                    if canon_hp != 0 {
                        copy_only.push(canon_hp);
                    }
                }
            }
            // Step (2): apply `VirtualProtect` strictly BEFORE Step (3) copies!
            if opt {
                virtual_protect_coalesced(&mut rw_alias_vas, PAGE_READWRITE);
                virtual_protect_coalesced(&mut ro_alias_vas, PAGE_READONLY);
            } else {
                for alias_va in rw_alias_vas {
                    let _ = virtual_protect_64k(alias_va, PAGE_READWRITE);
                }
                for alias_va in ro_alias_vas {
                    let _ = virtual_protect_64k(alias_va, PAGE_READONLY);
                }
            }
            for p in partial_rw_aliases {
                if let Some(slot) = VEH_SLOTS.get(p.slot_id)
                    && slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS
                {
                    virtual_protect_4k_mask(p.alias_va, p.mask, PAGE_READWRITE);
                }
            }
            for p in partial_ro_aliases {
                if let Some(slot) = VEH_SLOTS.get(p.slot_id)
                    && slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS
                    && !slot.is_hot_or_pinned()
                    && !slot.is_io_pinned()
                {
                    virtual_protect_4k_mask(p.alias_va, p.mask, PAGE_READONLY);
                }
            }
            // Step (3): stream copies while `POOL_REGISTRY.read()` pins `cpu_view`.
            match (&mut cb, opt && copy_only.len() >= 16) {
                (Tier3CopyCb::Par(par_copy), true) => {
                    let par_n = AtomicUsize::new(0);
                    let par_copy = *par_copy;
                    crate::bvh::parallel_run_tex(6, copy_only.len(), &|i| {
                        if par_copy(copy_only[i]) {
                            par_n.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                    refreshed += par_n.load(Ordering::Relaxed);
                }
                _ => {
                    for hp in copy_only {
                        if cb.call_one(hp) {
                            refreshed += 1;
                        }
                    }
                }
            }
            for (slot_id, canon_hp) in copy_and_hash {
                if let Some(slot) = VEH_SLOTS.get(slot_id) {
                    // SAFETY: `POOL_REGISTRY.read()` pins `canon_hp`.
                    if unsafe { sync_pool_slot_hashed(slot, canon_hp, true, &mut |hp| cb.call_one(hp)) } {
                        refreshed += 1;
                    }
                }
            }
        }
        if !newly_demoted.is_empty() || !cold_rearm.is_empty() {
            let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
            for &slot_id in &newly_demoted {
                g.remove_active_slot(slot_id);
                g.add_hot_slot(slot_id);
            }
            let mut rearm_aliases: Vec<usize> = Vec::new();
            let mut rearm_check: Vec<(u32, u64)> = Vec::new();
            for slot_id in cold_rearm {
                let Some(slot) = VEH_SLOTS.get(slot_id) else {
                    continue;
                };
                if slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS
                    || slot.is_io_pinned()
                {
                    continue;
                }
                let canon_hp = slot.canonical_hp.load(Ordering::Acquire);
                if canon_hp == 0 {
                    continue;
                }
                // Strict re-arm out of `tier3_hot_slots` back to `PAGE_READONLY`:
                // (1) clear flags & dirty -> (2) `VirtualProtect(PAGE_READONLY)` -> (3) re-hash & copy if raced!
                slot.tier3_dirty.store(false, Ordering::SeqCst);
                slot.hot_writer_demoted.store(false, Ordering::Release);
                slot.pinned_host_no_rearm.store(false, Ordering::Release);
                slot.fault_streak.store(0, Ordering::Relaxed);
                slot.cold_frames.store(0, Ordering::Relaxed);
                slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
                if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
                    rearm_aliases.extend_from_slice(aliases);
                }
                rearm_check.push((slot_id, canon_hp));
                g.remove_hot_slot(slot_id);
                g.add_active_slot(slot_id);
            }
            virtual_protect_coalesced(&mut rearm_aliases, PAGE_READONLY);
            for (slot_id, canon_hp) in rearm_check {
                if let Some(slot) = VEH_SLOTS.get(slot_id) {
                    // SAFETY: `POOL_REGISTRY.write()` pins `canon_hp`.
                    if unsafe { sync_pool_slot_hashed(slot, canon_hp, false, &mut |hp| cb.call_one(hp)) } {
                        refreshed += 1;
                    }
                }
            }
        }
    }
    let act_us = t_act.elapsed().as_micros() as u64;
    TIER3_LAST_HOT_US.store(hot_us, Ordering::Relaxed);
    TIER3_LAST_ACT_US.store(act_us, Ordering::Relaxed);
    TIER3_LAST_HOT_LIVE.store(hot_live as u64, Ordering::Relaxed);
    TIER3_LAST_ACT_LIVE.store(act_live as u64, Ordering::Relaxed);
    TIER3_LAST_REARM.store(rearm_cnt, Ordering::Relaxed);
    TIER3_LAST_DEMOTE.store(newly_demoted.len() as u64, Ordering::Relaxed);
    (refreshed, newly_demoted.len())
}

/// Pre-submit Tier 3 sync & strict re-arm for frame `frame_idx`:
/// 0. Sweeps `PENDING_OVERLAPPED_IO` outside `TIER3_PROTECT_LOCK` so IRPs completed via APC,
///    `hEvent`, threadpool, or `CancelIoEx` release `overlapped_io_count` cleanly.
/// 1. Checks `tier3_hot_slots` OUTSIDE `TIER3_PROTECT_LOCK` (under `POOL_REGISTRY.read()` only,
///    so kernel I/O hooks on title threads never block on 64 KiB hashing!): copies to VRAM ONLY
///    when bytes actually changed (under `HAMLET_M7_V25_OPT=1`), immediately schedules re-arm
///    once a pending overlapped IRP completes, and schedules cold re-arm after
///    [`TIER3_COLD_REARM_FRAMES`] unchanged frames.
/// 2. Acquires `TIER3_PROTECT_LOCK.write()` ONLY for actual `VirtualProtect` re-arming of dirty
///    active slots and cold `tier3_hot_slots`.
///
/// Returns `(refreshed_pages, newly_demoted_hot_writers)`.
pub fn sync_tier3_and_rearm(
    frame_idx: u64,
    mut copy_from_cpu_view: impl FnMut(u64) -> bool,
) -> (usize, usize) {
    sync_tier3_and_rearm_inner(frame_idx, Tier3CopyCb::Seq(&mut copy_from_cpu_view))
}

/// Parallel-capable variant of [`sync_tier3_and_rearm`] used by `vk_bridge.rs`:
/// hashes and copies changed `tier3_hot_slots` and dirty active slots in parallel across worker
/// threads when `HAMLET_M7_V25_OPT=1` (falling back to sequential M7-V2 behavior when `=0`).
pub fn sync_tier3_and_rearm_parallel(
    frame_idx: u64,
    copy_from_cpu_view: impl Fn(u64) -> bool + Sync,
) -> (usize, usize) {
    sync_tier3_and_rearm_inner(frame_idx, Tier3CopyCb::Par(&copy_from_cpu_view))
}

struct PendingOverlappedEntry {
    slots: Vec<u32>,
    /// Set to `true` only AFTER the Win32 syscall returns `ERROR_IO_PENDING` (or `ReadFileEx`
    /// returns non-zero), guaranteeing the Windows kernel has already written `STATUS_PENDING`
    /// into `OVERLAPPED.Internal` before `sweep_completed_overlapped_io()` ever inspects it.
    syscall_returned: bool,
}

/// Active pending asynchronous overlapped I/O table: maps `OVERLAPPED*` address to the
/// `MirrorVehSlot` IDs whose `overlapped_io_count` was incremented before the syscall.
/// Leaf lock: never acquired while holding `TIER3_PROTECT_LOCK`, `POOL_REGISTRY`, or `VramMirrorPool`.
static PENDING_OVERLAPPED_IO: LazyLock<Mutex<HashMap<usize, PendingOverlappedEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn release_overlapped_slots(slots: &[u32]) {
    if slots.is_empty() {
        return;
    }
    for &slot_id in slots {
        if let Some(slot) = VEH_SLOTS.get(slot_id) {
            slot.tier3_dirty.store(true, Ordering::Release);
            slot.cold_frames.store(0, Ordering::Relaxed);
            let _ = slot.overlapped_io_count.try_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                c.checked_sub(1)
            });
            mark_slot_dirty(slot_id);
        }
    }
}

/// Mark a pre-registered overlapped I/O entry as eligible for `STATUS_PENDING` sweeping once the
/// Win32 syscall has returned `ERROR_IO_PENDING` (or `ReadFileEx` succeeded).
pub fn confirm_overlapped_pending(overlapped_key: usize) {
    if overlapped_key == 0 {
        return;
    }
    let mut map = PENDING_OVERLAPPED_IO.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(entry) = map.get_mut(&overlapped_key) {
        entry.syscall_returned = true;
    }
}

/// Notify Tier 3 tracking that an asynchronous overlapped kernel I/O keyed by `overlapped_key`
/// (`OVERLAPPED* as usize`) has completed (`GetOverlappedResult*`, `GetQueuedCompletionStatus*`,
/// or synchronous syscall completion), releasing `overlapped_io_count` so pages re-arm
/// `PAGE_READONLY` on the next `sync_tier3_and_rearm` instead of staying pinned forever.
pub fn complete_overlapped_io(overlapped_key: usize) {
    if overlapped_key == 0 {
        return;
    }
    let entry = {
        let mut map = PENDING_OVERLAPPED_IO.lock().unwrap_or_else(|p| p.into_inner());
        map.remove(&overlapped_key)
    };
    if let Some(entry) = entry {
        release_overlapped_slots(&entry.slots);
    }
}

/// RAII guard pinning target 64 KiB section-view pages `PAGE_READWRITE` across a Win32 kernel
/// write I/O syscall (`ReadFile`, `ReadFileEx`, `ReadFileScatter`, `DeviceIoControl`,
/// DirectStorage `read_overlapped_exact` / `seek_read`, or `WriteProcessMemory`).
///
/// While alive, every pinned synchronous slot has `io_pin_count > 0`, preventing
/// [`arm_tier3_for_canonical_pages`] and [`sync_tier3_and_rearm`] from racing
/// `VirtualProtect(PAGE_READONLY)` against the Windows kernel. For overlapped syscalls, call
/// [`Self::arm_overlapped_before_syscall`] BEFORE issuing the syscall (and [`confirm_overlapped_pending`]
/// / [`complete_overlapped_io`] after it returns) so `overlapped_io_count` keeps the pages
/// `PAGE_READWRITE` until completion without permanently pinning synchronous or completed I/O in
/// `tier3_hot_slots`.
#[must_use = "KernelIoGuard must be held across the kernel-write I/O syscall"]
pub struct KernelIoGuard {
    buf: usize,
    len: usize,
    inline_slots: [u32; 8],
    inline_len: u8,
    overflow_slots: Vec<u32>,
    finished: bool,
}

impl KernelIoGuard {
    fn empty(buf: usize, len: usize) -> Self {
        Self {
            buf,
            len,
            inline_slots: [0; 8],
            inline_len: 0,
            overflow_slots: Vec::new(),
            finished: false,
        }
    }

    #[inline]
    fn push_pinned_slot(&mut self, slot_id: u32) {
        if (self.inline_len as usize) < self.inline_slots.len() {
            self.inline_slots[self.inline_len as usize] = slot_id;
            self.inline_len += 1;
        } else {
            self.overflow_slots.push(slot_id);
        }
    }

    /// Pre-register all pinned slots held by this guard into `PENDING_OVERLAPPED_IO` BEFORE
    /// issuing an overlapped Win32 syscall (`ReadFile`, `ReadFileEx`, `DeviceIoControl`).
    /// Eliminates the IOCP worker completion race: if a worker dequeues the completion before the
    /// syscall returns, `complete_overlapped_io` finds and retires the entry immediately. If the
    /// syscall completes synchronously or fails (non-`ERROR_IO_PENDING`), the caller calls
    /// `complete_overlapped_io(overlapped_key)` immediately after the syscall returns.
    pub fn arm_overlapped_before_syscall(&mut self, overlapped_key: usize) {
        Self::arm_slice_overlapped_before_syscall(std::slice::from_mut(self), overlapped_key);
    }

    /// Pre-register all pinned slots across a slice of guards (e.g. `ReadFileScatter`) under a
    /// single `overlapped_key` BEFORE issuing the Win32 syscall.
    pub fn arm_slice_overlapped_before_syscall(guards: &mut [Self], overlapped_key: usize) {
        if overlapped_key == 0 {
            return;
        }
        // Retire any stale entry for `overlapped_key` first (title cannot reuse an in-flight OVERLAPPED).
        complete_overlapped_io(overlapped_key);
        let mut slots = Vec::new();
        for g in guards.iter() {
            let inline_n = g.inline_len as usize;
            slots.extend_from_slice(&g.inline_slots[..inline_n]);
            slots.extend_from_slice(&g.overflow_slots);
        }
        if slots.is_empty() {
            return;
        }
        if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
            // M7-V2 rollback (`HAMLET_M7_V25_OPT=0`): permanently demote overlapped I/O target
            // pages out of Tier 3 RO into `tier3_hot_slots` without touching `overlapped_io_count`
            // or `PENDING_OVERLAPPED_IO`.
            for &slot_id in &slots {
                if let Some(slot) = VEH_SLOTS.get(slot_id) {
                    slot.hot_writer_demoted.store(true, Ordering::Release);
                    slot.pinned_host_no_rearm.store(true, Ordering::Release);
                    let _ = slot.prot_mode.compare_exchange(
                        PROT_MODE_TIER3_RO,
                        PROT_MODE_RW,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    slot.tier3_dirty.store(true, Ordering::Release);
                    slot.cold_frames.store(0, Ordering::Relaxed);
                    mark_slot_dirty(slot_id);
                }
            }
            return;
        }
        for &slot_id in &slots {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                slot.overlapped_io_count.fetch_add(1, Ordering::AcqRel);
                // Only transition TIER3_RO -> RW; NEVER overwrite PROT_MODE_GPU_NOACCESS!
                let _ = slot.prot_mode.compare_exchange(
                    PROT_MODE_TIER3_RO,
                    PROT_MODE_RW,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                slot.tier3_dirty.store(true, Ordering::Release);
                slot.cold_frames.store(0, Ordering::Relaxed);
                mark_slot_dirty(slot_id);
            }
        }
        let prev = {
            let mut map = PENDING_OVERLAPPED_IO.lock().unwrap_or_else(|p| p.into_inner());
            map.insert(
                overlapped_key,
                PendingOverlappedEntry {
                    slots,
                    syscall_returned: false,
                },
            )
        };
        if let Some(old_entry) = prev {
            release_overlapped_slots(&old_entry.slots);
        }
    }

    fn unpin_all(&mut self) {
        let inline_n = self.inline_len as usize;
        for &slot_id in &self.inline_slots[..inline_n] {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                slot.tier3_dirty.store(true, Ordering::Release);
                mark_slot_dirty(slot_id);
            }
        }
        for &slot_id in &self.overflow_slots {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                slot.tier3_dirty.store(true, Ordering::Release);
                mark_slot_dirty(slot_id);
            }
        }
        for &slot_id in &self.inline_slots[..inline_n] {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                slot.io_pin_count.fetch_sub(1, Ordering::Release);
            }
        }
        for &slot_id in &self.overflow_slots {
            if let Some(slot) = VEH_SLOTS.get(slot_id) {
                slot.io_pin_count.fetch_sub(1, Ordering::Release);
            }
        }
        self.inline_len = 0;
        self.overflow_slots.clear();
    }

    /// Complete the kernel-write I/O guard after `bytes_written` bytes landed in `buf`:
    /// marks affected pages dirty in Tier 3 + Tier 2, then releases all synchronous `io_pin_count`
    /// pins so subsequent frames may re-arm `PAGE_READONLY`.
    pub fn finish(mut self, bytes_written: usize) {
        if !self.finished {
            self.finished = true;
            finish_kernel_write_target(self.buf, bytes_written);
            self.unpin_all();
        }
    }
}

impl Drop for KernelIoGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            finish_kernel_write_target(self.buf, self.len);
            self.unpin_all();
        }
    }
}

/// Begin a race-free kernel-write I/O guard over `[buf, buf + len)`.
///
/// 1. Pass 1 (OUTSIDE `TIER3_PROTECT_LOCK`): completes any pending Ticket 05 `VramGpuDirty`
///    `PAGE_NOACCESS` GPU->CPU readback without holding `TIER3_PROTECT_LOCK` (skipping disjoint
///    4 KiB slices on private Tier 1 pages; pool pages always resolve cleanly).
/// 2. Pass 2 (holding `TIER3_PROTECT_LOCK.read()`, zero inner locks): increments
///    `slot.io_pin_count` (recorded in [`KernelIoGuard`]), unprotects `PAGE_READONLY` pages to
///    `PAGE_READWRITE`, and marks dirty so `sync_tier3_and_rearm` / `arm_tier3_for_canonical_pages`
///    cannot re-arm `PAGE_READONLY` until [`KernelIoGuard::finish`] (or `Drop`). For asynchronous
///    overlapped syscalls, call [`KernelIoGuard::arm_overlapped_before_syscall`] before the syscall
///    and [`complete_overlapped_io`] if it completes synchronously or fails.
pub fn begin_kernel_write_target(buf: usize, len: usize) -> KernelIoGuard {
    let mut guard = KernelIoGuard::empty(buf, len);
    if buf < 0x10000 || len == 0 {
        guard.finished = true;
        return guard;
    }
    let first_p = buf & !(GUEST_PAGE_SIZE as usize - 1);
    let end = buf.saturating_add(len);
    let last_p = buf.saturating_add(len - 1) & !(GUEST_PAGE_SIZE as usize - 1);

    for attempt in 0..4u8 {
        // Pass 1 (BEFORE acquiring TIER3_PROTECT_LOCK): resolve any colliding VramGpuDirty
        // PAGE_NOACCESS pages (pool pages always resolve; private Tier 1 pages skip disjoint 4K).
        let mut cur = first_p;
        loop {
            let write_mask = slice_mask_4k_for_page(cur, buf, end);
            if let Some(slot_id) = VEH_RADIX.lookup_lockfree(cur)
                && let Some(slot) = VEH_SLOTS.get(slot_id)
            {
                if slot.write_hits_gpu_noaccess(write_mask) {
                    let _ = handle_access_violation_lockfree(slot.gpu_noaccess_fault_va(cur, write_mask), true);
                }
            } else {
                let canon_hp = CANON_RADIX.lookup_lockfree(cur);
                if canon_hp != 0 && is_canonical_page_gpu_noaccess(canon_hp) {
                    let full_page = buf <= cur && end >= cur.saturating_add(GUEST_PAGE_SIZE as usize);
                    prepare_canonical_page_write(canon_hp, full_page);
                }
            }
            if cur >= last_p {
                break;
            }
            cur = cur.saturating_add(GUEST_PAGE_SIZE as usize);
        }

        // Pass 2 (holding TIER3_PROTECT_LOCK.read(), zero inner locks): pin / unprotect Tier 3 RO.
        let mut saw_noaccess_race = false;
        {
            let _prot = TIER3_PROTECT_LOCK.read().unwrap_or_else(|p| p.into_inner());
            let mut cur = first_p;
            loop {
                let write_mask = slice_mask_4k_for_page(cur, buf, end);
                if let Some(slot_id) = VEH_RADIX.lookup_lockfree(cur)
                    && let Some(slot) = VEH_SLOTS.get(slot_id)
                {
                    if slot.write_hits_gpu_noaccess(write_mask) {
                        saw_noaccess_race = true;
                        break;
                    }
                    let mode = slot.prot_mode.load(Ordering::Acquire);
                    let was_ro = mode == PROT_MODE_TIER3_RO;
                    slot.io_pin_count.fetch_add(1, Ordering::AcqRel);
                    guard.push_pinned_slot(slot_id);
                    if mode == PROT_MODE_TIER3_RO
                        || (mode == PROT_MODE_RW
                            && slot.is_hot_or_pinned()
                            && slot.tier3_dirty.load(Ordering::Acquire))
                    {
                        let _ = virtual_protect_64k(cur, PAGE_READWRITE);
                    }
                    slot.tier3_dirty.store(true, Ordering::Release);
                    mark_slot_dirty(slot_id);
                    if was_ro {
                        KERNEL_IO_UNPROTECTS.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if cur >= last_p {
                    break;
                }
                cur = cur.saturating_add(GUEST_PAGE_SIZE as usize);
            }
        }
        if !saw_noaccess_race || attempt == 3 {
            break;
        }
        // A concurrent GPU submit flipped a page to PAGE_NOACCESS between Pass 1 and Pass 2:
        // drop any partial pins before retrying Pass 1 outside TIER3_PROTECT_LOCK.
        guard.unpin_all();
    }

    guard
}

/// Guard before host-side CPU memory writes (`XgCopy`, `CpuCopyAtExecute`, BVH host writes):
/// unprotects any overlapping write-protected or `PAGE_NOACCESS` title section views (triggering
/// readback first if `VramGpuDirty`) and marks affected pages dirty.
///
/// For Win32 kernel-write I/O syscalls (`ReadFile`, `ReadFileEx`, `DeviceIoControl`, DirectStorage
/// `read_overlapped_exact` / `seek_read`, `WriteProcessMemory`), use [`begin_kernel_write_target`]
/// so the returned [`KernelIoGuard`] pins `PAGE_READWRITE` across the entire syscall.
pub fn prepare_kernel_write_target(buf: usize, len: usize) {
    if buf < 0x10000 || len == 0 {
        return;
    }
    let first_p = buf & !(GUEST_PAGE_SIZE as usize - 1);
    let end = buf.saturating_add(len);
    let last_p = buf.saturating_add(len - 1) & !(GUEST_PAGE_SIZE as usize - 1);
    let mut any_touched = false;

    // Pass 1 (outside TIER3_PROTECT_LOCK): complete any colliding VramGpuDirty readbacks
    // (pool pages always resolve; private Tier 1 pages skip disjoint 4 KiB slices).
    let mut cur = first_p;
    loop {
        let write_mask = slice_mask_4k_for_page(cur, buf, end);
        if let Some(slot_id) = VEH_RADIX.lookup_lockfree(cur)
            && let Some(slot) = VEH_SLOTS.get(slot_id)
        {
            if slot.write_hits_gpu_noaccess(write_mask) {
                let _ = handle_access_violation_lockfree(slot.gpu_noaccess_fault_va(cur, write_mask), true);
                any_touched = true;
            }
        } else {
            let canon_hp = CANON_RADIX.lookup_lockfree(cur);
            if canon_hp != 0 && is_canonical_page_gpu_noaccess(canon_hp) {
                let full_page = buf <= cur && end >= cur.saturating_add(GUEST_PAGE_SIZE as usize);
                prepare_canonical_page_write(canon_hp, full_page);
                any_touched = true;
            }
        }
        if cur >= last_p {
            break;
        }
        cur = cur.saturating_add(GUEST_PAGE_SIZE as usize);
    }

    // Pass 2 (under TIER3_PROTECT_LOCK.read()): unprotect any Tier 3 RO aliases cleanly.
    {
        let _prot = TIER3_PROTECT_LOCK.read().unwrap_or_else(|p| p.into_inner());
        let mut cur = first_p;
        loop {
            if let Some(slot_id) = VEH_RADIX.lookup_lockfree(cur)
                && let Some(slot) = VEH_SLOTS.get(slot_id)
            {
                let mode = slot.prot_mode.load(Ordering::Acquire);
                if mode == PROT_MODE_TIER3_RO {
                    let _ = virtual_protect_64k(cur, PAGE_READWRITE);
                    slot.tier3_dirty.store(true, Ordering::Release);
                    mark_slot_dirty(slot_id);
                    KERNEL_IO_UNPROTECTS.fetch_add(1, Ordering::Relaxed);
                    any_touched = true;
                }
            }
            if cur >= last_p {
                break;
            }
            cur = cur.saturating_add(GUEST_PAGE_SIZE as usize);
        }
    }

    if any_touched {
        mark_host_range_tier2_dirty(buf as u64, len as u64);
    }
}

/// Post-I/O dirty mark after a kernel-write syscall wrote `bytes_written` bytes into `buf`.
pub fn finish_kernel_write_target(buf: usize, bytes_written: usize) {
    if buf < 0x10000 || bytes_written == 0 {
        return;
    }
    let first_p = buf & !(GUEST_PAGE_SIZE as usize - 1);
    let last_p = buf.saturating_add(bytes_written - 1) & !(GUEST_PAGE_SIZE as usize - 1);
    let mut cur = first_p;
    let mut tracked = false;
    loop {
        if let Some(slot_id) = VEH_RADIX.lookup_lockfree(cur)
            && let Some(slot) = VEH_SLOTS.get(slot_id)
        {
            slot.tier3_dirty.store(true, Ordering::Release);
            mark_slot_dirty(slot_id);
            tracked = true;
        }
        if cur >= last_p {
            break;
        }
        cur = cur.saturating_add(GUEST_PAGE_SIZE as usize);
    }
    if tracked {
        mark_host_range_tier2_dirty(buf as u64, bytes_written as u64);
    }
}

/// Fast check whether canonical pool page `canon_hp` is currently armed `PROT_MODE_GPU_NOACCESS`.
/// Safe to call while holding `xmem::state()` (follows the `xmem -> POOL_REGISTRY` lock order).
pub fn is_canonical_page_gpu_noaccess(canon_hp: u64) -> bool {
    if canon_hp == 0 || GPU_READBACK_HANDLER.load(Ordering::Acquire).is_null() {
        return false;
    }
    let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
    g.slot_by_canon_hp
        .get(&canon_hp)
        .and_then(|&id| VEH_SLOTS.get(id))
        .is_some_and(|s| s.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS)
}

/// Prepare a canonical physical pool page (`pool.cpu_view`) before a DirectStorage
/// `physical_page_write` overwrites it while it is `VramGpuDirty` (`PROT_MODE_GPU_NOACCESS`).
/// Must be called WITHOUT holding `xmem::state()`.
///
/// - For a full 64 KiB overwrite (`full_page == true`), clears `VramGpuDirty -> VramClean` in
///   `VramMirrorPool` and disarms `PAGE_NOACCESS` across mapped title aliases without an
///   unnecessary GPU readback stall, so the subsequent Tier 2 sync uploads the fresh 64 KiB.
/// - For a partial-page write (`full_page == false`), executes the synchronous GPU->CPU readback
///   into `pool.cpu_view` first so untouched bytes stay coherent before the partial write lands.
pub fn prepare_canonical_page_write(canon_hp: u64, full_page: bool) {
    if canon_hp == 0 || GPU_READBACK_HANDLER.load(Ordering::Acquire).is_null() {
        return;
    }
    let (slot_id, first_alias) = {
        let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
        let Some(&slot_id) = g.slot_by_canon_hp.get(&canon_hp) else {
            return;
        };
        let alias = g
            .aliases_by_canon_hp
            .get(&canon_hp)
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        (slot_id, alias)
    };
    let Some(slot) = VEH_SLOTS.get(slot_id) else {
        return;
    };
    if slot.prot_mode.load(Ordering::Acquire) != PROT_MODE_GPU_NOACCESS {
        return;
    }
    // Serialize against any concurrent VEH readback on this exact canonical page.
    let mut spins = 0u32;
    while slot
        .readback_busy
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        if spins < 64 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
        if slot.prot_mode.load(Ordering::Acquire) != PROT_MODE_GPU_NOACCESS {
            return;
        }
    }
    if slot.prot_mode.load(Ordering::Acquire) == PROT_MODE_GPU_NOACCESS {
        if full_page {
            let pool = ACTIVE_MIRROR_POOL
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            if let Some(pool) = pool {
                let _ = pool.clear_gpu_dirty_for_full_overwrite(PhysicalPageKey(canon_hp));
            }
            let _prot = TIER3_PROTECT_LOCK.write().unwrap_or_else(|p| p.into_inner());
            let mut g = POOL_REGISTRY.write().unwrap_or_else(|p| p.into_inner());
            slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
            let hot = slot.is_hot_or_pinned();
            let io_pinned = slot.is_io_pinned();
            if hot || slot.overlapped_io_count.load(Ordering::Acquire) > 0 {
                slot.prot_mode.store(PROT_MODE_RW, Ordering::Release);
            } else {
                slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
                g.add_active_slot(slot_id);
            }
            if io_pinned {
                slot.tier3_dirty.store(true, Ordering::Release);
                mark_slot_dirty(slot_id);
            } else {
                slot.tier3_dirty.store(false, Ordering::Release);
            }
            let prot = if hot || io_pinned { PAGE_READWRITE } else { PAGE_READONLY };
            if let Some(aliases) = g.aliases_by_canon_hp.get(&canon_hp) {
                for &alias_va in aliases {
                    let _ = virtual_protect_64k(alias_va, prot);
                }
            }
        } else {
            let _ = gpu_readback_fault_handler(canon_hp, first_alias, true, true);
        }
    }
    slot.readback_busy.store(false, Ordering::Release);
}

/// Resolve a raw 64 KiB host page (`host_va >> 16`) to its canonical [`PhysicalPageKey`] using
/// the lock-free [`CANON_RADIX`] table (ZERO locks):
/// - Title section views map to their pool's permanently mapped whole-pool `cpu_view` page.
/// - Pool `cpu_view` pages and private allocations map to themselves.
#[inline]
pub fn canonical_host_page(raw_host_page: u64) -> PhysicalPageKey {
    let Some(va) = raw_host_page.checked_shl(GUEST_PAGE_SHIFT) else {
        return PhysicalPageKey(raw_host_page);
    };
    let canon = CANON_RADIX.lookup_lockfree(va as usize);
    if canon != 0 {
        PhysicalPageKey(canon)
    } else {
        PhysicalPageKey(raw_host_page)
    }
}

/// Construct the [`CanonicalPageResolver`] callback wired into [`hamlet_vk::VramMirrorPool`].
pub fn canonical_page_resolver() -> CanonicalPageResolver {
    Arc::new(canonical_host_page)
}

/// Construct the [`hamlet_vk::AliasHostPagesResolver`] callback wired into
/// [`hamlet_vk::VramMirrorPool`] so promoting any physical pool page redirects ALL currently
/// mapped title section-view aliases (plus canonical `cpu_view`) to the single ReBAR slot.
pub fn alias_host_pages_resolver() -> hamlet_vk::AliasHostPagesResolver {
    Arc::new(|key: PhysicalPageKey| {
        let mut pages = Vec::new();
        if key.0 != 0 {
            pages.push(key.0);
        }
        let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
        if let Some(aliases) = g.aliases_by_canon_hp.get(&key.0) {
            for &alias_va in aliases {
                let hp = (alias_va as u64) >> GUEST_PAGE_SHIFT;
                if hp != 0 && !pages.contains(&hp) {
                    pages.push(hp);
                }
            }
        }
        pages
    })
}

/// Lock-free O(1) check returning `true` when `host_va` lies inside any registered physical page
/// pool (`pool.cpu_view` or any mapped Win32 section-view alias).
#[inline]
pub fn is_pool_host_va(host_va: u64) -> bool {
    host_va >= 0x10000 && CANON_RADIX.lookup_lockfree(host_va as usize) != 0
}

/// Resolve any host VA inside a registered physical pool (`cpu_view` or title section alias) to
/// its permanently `PAGE_READWRITE` whole-pool `cpu_view` address (byte-accurate, ZERO locks).
#[inline]
pub fn resolve_pool_cpu_view_addr(host_va: u64) -> Option<u64> {
    if host_va == 0 {
        return None;
    }
    let canon_hp = CANON_RADIX.lookup_lockfree(host_va as usize);
    if canon_hp != 0 {
        let page_off = host_va & (GUEST_PAGE_SIZE - 1);
        Some((canon_hp << GUEST_PAGE_SHIFT) | page_off)
    } else {
        None
    }
}

/// Mark all 64 KiB physical/host pages overlapping `[host_va .. host_va + len)` dirty in Tier 2
/// with zero page faults. Called by `XgCopy`, `CpuCopyAtExecute`, BVH host writes, and
/// DirectStorage memory-destination writes.
pub fn mark_host_range_tier2_dirty(host_va: u64, len: u64) {
    if host_va < 0x10000 || len == 0 {
        return;
    }
    let first_hp = host_va >> GUEST_PAGE_SHIFT;
    let last_hp = host_va.saturating_add(len - 1) >> GUEST_PAGE_SHIFT;
    let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
    let mut non_pool: Vec<u64> = Vec::new();
    let mut hp = first_hp;
    while hp <= last_hp {
        let va = (hp << GUEST_PAGE_SHIFT) as usize;
        // 1. Direct write into a pool's whole-pool `cpu_view`.
        if let Some((&cv, pool)) = g.by_cpu_view.range(..=va).next_back() {
            let pool_bytes = pool.page_count.saturating_mul(GUEST_PAGE_SIZE as usize);
            if va - cv < pool_bytes {
                let first_idx = (va - cv) >> GUEST_PAGE_SHIFT;
                let avail_pages = (pool.page_count - first_idx) as u64;
                let step = (last_hp - hp + 1).min(avail_pages);
                pool.mark_page_range(first_idx, step as usize);
                hp += step;
                continue;
            }
        }
        // 2. Write through a mapped title section alias of a physical pool.
        if let Some((&start, m)) = g.section_views.range(..=va).next_back()
            && va - start < m.len
            && let Some(pool) = g.by_pool_id.get(&m.pool_id)
        {
            let rel_page = (va - start) >> GUEST_PAGE_SHIFT;
            let avail_pages = ((m.len - (va - start)) >> GUEST_PAGE_SHIFT).max(1) as u64;
            let step = (last_hp - hp + 1).min(avail_pages);
            pool.mark_page_range(m.first_idx + rel_page, step as usize);
            hp += step;
            continue;
        }
        non_pool.push(hp);
        hp += 1;
    }
    drop(g);
    if !non_pool.is_empty() {
        let mut extra = EXTRA_TIER2_DIRTY.lock().unwrap_or_else(|p| p.into_inner());
        extra.extend(non_pool);
    }
}

/// Drain all Tier 2 dirty canonical 64 KiB host pages split into `(pool_pages, non_pool_pages)`
/// while holding `POOL_REGISTRY.read()` across `f(&pool_pages, &non_pool_pages)`:
/// - `pool_pages` are guaranteed to lie in permanently `PAGE_READWRITE` registered `pool.cpu_view`
///   mappings that cannot be unmapped while `POOL_REGISTRY.read()` is held (safe for raw copies in
///   `VramMirrorPool::sync_tier2_dirty_pages`).
/// - `non_pool_pages` (`EXTRA_TIER2_DIRTY`) are private allocations not protected from concurrent
///   `VirtualFree` by `POOL_REGISTRY`; callers MUST copy them via SEH-safe `sys::try_read_into` +
///   `VramMirrorPool::sync_tier2_dirty_page_from_slice` rather than raw `copy_nonoverlapping`.
pub fn with_tier2_dirty_pages_split<R>(f: impl FnOnce(&[u64], &[u64]) -> R) -> R {
    let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
    let mut pool_dirty: Vec<u64> = Vec::new();
    for pool in g.by_pool_id.values() {
        pool.drain_dirty_into(&mut pool_dirty);
    }
    let non_pool_dirty: Vec<u64> = {
        let mut extra = EXTRA_TIER2_DIRTY.lock().unwrap_or_else(|p| p.into_inner());
        if extra.is_empty() {
            Vec::new()
        } else {
            extra.drain().collect()
        }
    };
    let res = f(&pool_dirty, &non_pool_dirty);
    drop(g);
    res
}

/// Drain Tier 2 dirty canonical 64 KiB physical-pool (`pool.cpu_view`) host pages while holding
/// `POOL_REGISTRY.read()` across `f(&pool_pages)`, guaranteeing no pool's `cpu_view` can be
/// unmapped concurrently while `f` copies dirty pages into ReBAR VRAM.
///
/// Only drains registered pool pages (never `EXTRA_TIER2_DIRTY` private pages); use
/// [`with_tier2_dirty_pages_split`] to also drain non-pool private pages for SEH-safe copying.
pub fn with_tier2_dirty_pages<R>(f: impl FnOnce(&[u64]) -> R) -> R {
    let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
    let mut dirty: Vec<u64> = Vec::new();
    for pool in g.by_pool_id.values() {
        pool.drain_dirty_into(&mut dirty);
    }
    let res = f(&dirty);
    drop(g);
    res
}

/// Drain all Tier 2 dirty canonical 64 KiB host pages (pool + non-pool; convenience helper for tests).
pub fn drain_tier2_dirty_pages() -> Vec<u64> {
    with_tier2_dirty_pages_split(|pool_pages, non_pool_pages| {
        let mut out = Vec::with_capacity(pool_pages.len() + non_pool_pages.len());
        out.extend_from_slice(pool_pages);
        out.extend_from_slice(non_pool_pages);
        out
    })
}

// ---------------------------------------------------------------------------
// Epoch-deferred physical pool cleanup (`UnmapViewOfFile` + `CloseHandle`)
// ---------------------------------------------------------------------------

struct DeferredPoolFree {
    cpu_view: usize,
    mapping: usize,
    retire_after_epoch: u64,
}

static GPU_EPOCH_MODE: AtomicBool = AtomicBool::new(false);
static GPU_SUBMIT_EPOCH: AtomicU64 = AtomicU64::new(0);
static GPU_COMPLETED_EPOCH: AtomicU64 = AtomicU64::new(0);
static DEFERRED_POOL_FREES: LazyLock<Mutex<VecDeque<DeferredPoolFree>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
static DEFERRED_POOL_FREES_RELEASED: AtomicU64 = AtomicU64::new(0);

fn release_os_pool_handles(cpu_view: usize, mapping: usize) {
    #[cfg(windows)]
    unsafe {
        if cpu_view != 0 {
            UnmapViewOfFile(cpu_view as *const c_void);
        }
        if mapping != 0 {
            CloseHandle(mapping as *mut c_void);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (cpu_view, mapping);
    }
    DEFERRED_POOL_FREES_RELEASED.fetch_add(1, Ordering::Relaxed);
}

/// Enable or disable GPU submission-epoch deferral for freed physical pools.
/// Enabled while a live `VkPresenter` is attached; disabled in headless unit tests.
pub fn set_gpu_epoch_mode(active: bool) {
    GPU_EPOCH_MODE.store(active, Ordering::Release);
    if !active {
        flush_all_deferred_pool_frees();
    }
}

/// Record that a GPU frame submission occurred (increments the submission epoch).
pub fn note_gpu_submit() -> u64 {
    GPU_SUBMIT_EPOCH.fetch_add(1, Ordering::AcqRel) + 1
}

/// Record that all GPU work up through `completed_epoch` has finished on the GPU, releasing any
/// deferred physical pool `cpu_view` mappings and section handles whose epochs have retired.
pub fn advance_completed_gpu_epoch(completed_epoch: u64) -> usize {
    let mut prev = GPU_COMPLETED_EPOCH.load(Ordering::Acquire);
    while completed_epoch > prev {
        match GPU_COMPLETED_EPOCH.compare_exchange_weak(
            prev,
            completed_epoch,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(cur) => prev = cur,
        }
    }
    let done = GPU_COMPLETED_EPOCH.load(Ordering::Acquire);
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_POOL_FREES.lock().unwrap_or_else(|p| p.into_inner());
        while q.front().is_some_and(|e| e.retire_after_epoch <= done) {
            if let Some(e) = q.pop_front() {
                ready.push(e);
            }
        }
    }
    let n = ready.len();
    for e in ready {
        release_os_pool_handles(e.cpu_view, e.mapping);
    }
    n
}

/// Defer unmapping `cpu_view` and closing `mapping` until referencing GPU epochs retire
/// (`submit_epoch + FRAMES_IN_FLIGHT`). Releases immediately when no GPU timeline is active.
pub fn defer_pool_free(cpu_view: usize, mapping: usize) {
    if !GPU_EPOCH_MODE.load(Ordering::Acquire) {
        release_os_pool_handles(cpu_view, mapping);
        return;
    }
    let retire_after_epoch = GPU_SUBMIT_EPOCH
        .load(Ordering::Acquire)
        .saturating_add(hamlet_vk::swapchain::FRAMES_IN_FLIGHT as u64);
    let mut q = DEFERRED_POOL_FREES.lock().unwrap_or_else(|p| p.into_inner());
    q.push_back(DeferredPoolFree { cpu_view, mapping, retire_after_epoch });
}

/// Immediately release all deferred pool frees (used at process shutdown / presenter teardown).
pub fn flush_all_deferred_pool_frees() -> usize {
    let all: Vec<DeferredPoolFree> = {
        let mut q = DEFERRED_POOL_FREES.lock().unwrap_or_else(|p| p.into_inner());
        q.drain(..).collect()
    };
    let n = all.len();
    for e in all {
        release_os_pool_handles(e.cpu_view, e.mapping);
    }
    n
}

/// Number of physical pools currently waiting for GPU epoch retirement before `UnmapViewOfFile`.
pub fn pending_deferred_pool_frees() -> usize {
    DEFERRED_POOL_FREES.lock().unwrap_or_else(|p| p.into_inner()).len()
}

/// Total physical pool handles released after retirement (diagnostic / tests).
pub fn released_deferred_pool_frees() -> u64 {
    DEFERRED_POOL_FREES_RELEASED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_64k_page_no_adjacent_xor_cancellation() {
        let mut page = vec![0u64; (GUEST_PAGE_SIZE as usize) / 8];
        for (i, w) in page.iter_mut().enumerate() {
            *w = (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA5A5_5A5A_1234_5678;
        }
        // SAFETY: `page` is 8-byte aligned and owns 64 KiB (`8192` u64s).
        let base_h = unsafe { hash_64k_page(page.as_ptr() as usize) };
        assert_ne!(base_h, 0);
        // Previously `(h0 ^ w0).wrapping_mul(K0) ^ w4` followed by `(h0 ^ w8)` cancelled equal
        // XOR deltas at words `i+4` and `i+8` (32 bytes apart). Verify that flipping the same bits
        // at words 4 & 8 (and 0 & 4) always changes the hash.
        page[4] ^= 0xDEAD_BEEF_CAFE_BABE;
        page[8] ^= 0xDEAD_BEEF_CAFE_BABE;
        // SAFETY: `page` is 8-byte aligned and owns 64 KiB (`8192` u64s).
        let h_4_8 = unsafe { hash_64k_page(page.as_ptr() as usize) };
        assert_ne!(h_4_8, base_h, "equal XOR deltas at w4 and w8 must not cancel");
        page[4] ^= 0xDEAD_BEEF_CAFE_BABE;
        page[8] ^= 0xDEAD_BEEF_CAFE_BABE;
        page[0] ^= 0x0123_4567_89AB_CDEF;
        page[4] ^= 0x0123_4567_89AB_CDEF;
        // SAFETY: `page` is 8-byte aligned and owns 64 KiB (`8192` u64s).
        let h_0_4 = unsafe { hash_64k_page(page.as_ptr() as usize) };
        assert_ne!(h_0_4, base_h, "equal XOR deltas at w0 and w4 must not cancel");
    }

    /// M7-V2.5b vertex spikes: a per-word `(h ^ w) * K` step never carries a high-bit difference
    /// into lower bits, so two changes confined to the same high bit in one lane (e.g. two
    /// float32 sign flips at bit 63, as in animation data) cancelled and the Tier 3 hash-skip
    /// left stale bytes on the GPU. Every single-bit pair must change the hash.
    #[test]
    fn hash_64k_page_detects_paired_same_bit_changes_in_one_lane() {
        let mut page = vec![0u64; (GUEST_PAGE_SIZE as usize) / 8];
        for (i, w) in page.iter_mut().enumerate() {
            *w = (i as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x3C6E_F372_FE94_F82B;
        }
        // SAFETY: `page` is 8-byte aligned and owns 64 KiB (`8192` u64s).
        let base_h = unsafe { hash_64k_page(page.as_ptr() as usize) };
        for bit in [31u32, 32, 47, 62, 63] {
            for (a, b) in [(0usize, 8usize), (0, 4), (1, 4001), (7, 8191), (100, 104)] {
                page[a] ^= 1u64 << bit;
                page[b] ^= 1u64 << bit;
                // SAFETY: as above.
                let h = unsafe { hash_64k_page(page.as_ptr() as usize) };
                page[a] ^= 1u64 << bit;
                page[b] ^= 1u64 << bit;
                assert_ne!(h, base_h, "bit {bit} changes at words {a} and {b} must not cancel");
            }
        }
    }

    /// M7-V2.5b P1 shutdown AV: disarming a tracked page restores `PAGE_READWRITE` and then
    /// clears its VEH radix entry, so a thread that faulted while the page was still
    /// `PAGE_NOACCESS` reaches the VEH with no radix entry. If the page now permits the access,
    /// the fault was a stale race and must be retried, not passed on as a fatal crash.
    #[cfg(windows)]
    #[test]
    fn veh_retries_fault_whose_protection_was_disarmed_before_lookup() {
        let base = alloc_test_64k_page();
        assert!(VEH_RADIX.lookup_lockfree(base).is_none());

        assert!(handle_access_violation_lockfree(base + 0x40, false), "read on a now-RW page must be retried");
        assert!(handle_access_violation_lockfree(base + 0x40, true), "write on a now-RW page must be retried");

        assert!(virtual_protect_64k(base, PAGE_READONLY).is_some());
        assert!(handle_access_violation_lockfree(base, false), "read on a now-RO page must be retried");
        assert!(
            !handle_access_violation_lockfree(base, true),
            "a write fault on untracked read-only memory must reach the next handler"
        );

        assert!(virtual_protect_64k(base, PAGE_NOACCESS).is_some());
        assert!(
            !handle_access_violation_lockfree(base, false),
            "a fault on untracked inaccessible memory must reach the next handler"
        );
        free_test_64k_page(base);
    }

    #[cfg(windows)]
    fn alloc_test_64k_page() -> usize {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        }
        const MEM_RESERVE: u32 = 0x2000;
        // SAFETY: fresh 64 KiB private allocation owned by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                GUEST_PAGE_SIZE as usize,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        assert_eq!(p & (GUEST_PAGE_SIZE as usize - 1), 0);
        p
    }

    #[cfg(windows)]
    fn free_test_64k_page(base: usize) {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        }
        const MEM_RELEASE: u32 = 0x8000;
        // SAFETY: `base` came from `alloc_test_64k_page`.
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    #[cfg(windows)]
    fn slice_base_prot(alias_va: usize, slice_idx: usize) -> u32 {
        let (_, prot, _, _) = crate::sys::query_region(alias_va + slice_idx * 4096)
            .expect("test page slice must be committed");
        prot & 0xFF
    }

    /// M7-V2.5c Root Cause #1: a dirty `tier3_active_slots` pool page that gets partially armed
    /// `PROT_MODE_GPU_NOACCESS` before Phase 2 must STILL sync its CPU-owned slices and re-arm
    /// `!gpu_noaccess_4k_mask` back to `PAGE_READONLY` (instead of dropping the dirty bit and
    /// stranding CPU slices `PAGE_READWRITE` forever).
    #[cfg(windows)]
    #[test]
    fn dirty_active_gpu_noaccess_slot_syncs_cpu_slices_and_rearms_ro() {
        if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
            return;
        }
        let pool_id = 0x7001_0001u64;
        let cpu_view = alloc_test_64k_page();
        let alias_va = alloc_test_64k_page();
        let canon_hp = (cpu_view as u64) >> GUEST_PAGE_SHIFT;

        let _tracker = register_pool(pool_id, cpu_view, 1);
        register_section_view(alias_va, GUEST_PAGE_SIZE as usize, pool_id, 0);
        arm_tier3_for_canonical_pages(&[canon_hp], |_| true);
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READONLY);

        // Title writes to CPU slice 0 -> VEH unprotects to RW and marks slot dirty.
        assert!(handle_access_violation_lockfree(alias_va + 0x40, true));
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READWRITE);

        // GPU submit writes to slice 1 (`0x0002`) before Phase 2 runs.
        arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0002)]);
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS);

        // Phase 2 must sync CPU-owned slices and re-arm `!0x0002` back to `PAGE_READONLY`.
        let mut synced = Vec::new();
        let _ = sync_tier3_and_rearm(100, |hp| {
            synced.push(hp);
            true
        });
        assert!(
            synced.contains(&canon_hp),
            "Phase 2 must upload CPU-owned slices of a dirty partial PROT_MODE_GPU_NOACCESS active slot"
        );
        assert_eq!(
            slice_base_prot(alias_va, 0),
            PAGE_READONLY,
            "CPU slice 0 must be re-armed PAGE_READONLY after Phase 2"
        );
        assert_eq!(
            slice_base_prot(alias_va, 1),
            PAGE_NOACCESS,
            "GPU slice 1 must remain PAGE_NOACCESS after Phase 2"
        );
        assert_eq!(
            slice_base_prot(alias_va, 2),
            PAGE_READONLY,
            "CPU slice 2 must be re-armed PAGE_READONLY after Phase 2"
        );

        unregister_section_view(alias_va, GUEST_PAGE_SIZE as usize);
        unregister_pool(pool_id);
        free_test_64k_page(alias_va);
        free_test_64k_page(cpu_view);
    }

    /// M7-V2.5c Root Cause #2: arming a fresh non-hot pool page with partial `PAGE_NOACCESS`
    /// must also protect sibling CPU slices `!mask_4k` as `PAGE_READONLY` and add the slot to
    /// `tier3_active_slots` so CPU writes never silently go untracked.
    #[cfg(windows)]
    #[test]
    fn arm_gpu_dirty_noaccess_fresh_pool_page_protects_cpu_slices_ro() {
        if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
            return;
        }
        let pool_id = 0x7001_0002u64;
        let cpu_view = alloc_test_64k_page();
        let alias_va = alloc_test_64k_page();
        let canon_hp = (cpu_view as u64) >> GUEST_PAGE_SHIFT;

        let _tracker = register_pool(pool_id, cpu_view, 1);
        register_section_view(alias_va, GUEST_PAGE_SIZE as usize, pool_id, 0);
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READWRITE);

        // Arm GPU-dirty on slice 2 (`0x0004`) directly on a fresh non-hot pool page.
        arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0004)]);
        assert_eq!(slice_base_prot(alias_va, 2), PAGE_NOACCESS);
        assert_eq!(
            slice_base_prot(alias_va, 0),
            PAGE_READONLY,
            "sibling CPU slice 0 on fresh pool page must be armed PAGE_READONLY"
        );
        assert_eq!(
            slice_base_prot(alias_va, 3),
            PAGE_READONLY,
            "sibling CPU slice 3 on fresh pool page must be armed PAGE_READONLY"
        );
        {
            let g = POOL_REGISTRY.read().unwrap_or_else(|p| p.into_inner());
            let slot_id = *g.slot_by_canon_hp.get(&canon_hp).expect("slot exists");
            assert!(
                g.tier3_active_pos.contains_key(&slot_id),
                "fresh non-hot partial GPU-dirty pool slot must be registered in tier3_active_slots"
            );
        }
        // Any CPU writes made while the fresh page was still `PAGE_READWRITE` must also sync on
        // the very next Phase 2 without waiting for another write fault.
        let mut synced = Vec::new();
        let _ = sync_tier3_and_rearm(150, |hp| {
            synced.push(hp);
            true
        });
        assert!(
            synced.contains(&canon_hp),
            "fresh partial GPU-dirty pool page must flush pre-arm CPU writes on next Phase 2"
        );
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READONLY);
        assert_eq!(slice_base_prot(alias_va, 2), PAGE_NOACCESS);

        unregister_section_view(alias_va, GUEST_PAGE_SIZE as usize);
        unregister_pool(pool_id);
        free_test_64k_page(alias_va);
        free_test_64k_page(cpu_view);
    }

    /// M7-V2.5c Root Cause #3: a VEH write fault on a CPU-owned `PAGE_READONLY` slice of a
    /// partially `PROT_MODE_GPU_NOACCESS` pool page must take the fast Tier 3 path (unprotect
    /// CPU slice + mark dirty) WITHOUT invoking `GPU_READBACK_HANDLER`, while a fault on a
    /// GPU-owned `PAGE_NOACCESS` slice (or `begin_kernel_write_target` overlapping it) still
    /// invokes `GPU_READBACK_HANDLER`.
    #[cfg(windows)]
    #[test]
    fn veh_disjoint_cpu_slice_write_on_partial_gpu_noaccess_skips_readback() {
        if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
            return;
        }
        struct ReadbackHandlerGuard(*mut c_void);
        impl Drop for ReadbackHandlerGuard {
            fn drop(&mut self) {
                GPU_READBACK_HANDLER.store(self.0, Ordering::Release);
            }
        }
        static TEST_RB_CALLS: AtomicU32 = AtomicU32::new(0);
        fn fake_readback(_canon_hp: u64, fault_va_64k: usize, _is_pool: bool, _is_write: bool) -> bool {
            TEST_RB_CALLS.fetch_add(1, Ordering::AcqRel);
            if let Some(slot_id) = VEH_RADIX.lookup_lockfree(fault_va_64k)
                && let Some(slot) = VEH_SLOTS.get(slot_id)
            {
                let _ = virtual_protect_64k(fault_va_64k, PAGE_READWRITE);
                slot.gpu_noaccess_4k_mask.store(0, Ordering::Release);
                slot.prot_mode.store(PROT_MODE_TIER3_RO, Ordering::Release);
                slot.tier3_dirty.store(true, Ordering::Release);
                mark_slot_dirty(slot_id);
                return true;
            }
            false
        }

        TEST_RB_CALLS.store(0, Ordering::Release);
        let _rb_guard = ReadbackHandlerGuard(
            GPU_READBACK_HANDLER.swap(fake_readback as *mut c_void, Ordering::AcqRel),
        );

        let pool_id = 0x7001_0003u64;
        let cpu_view = alloc_test_64k_page();
        let alias_va = alloc_test_64k_page();
        let canon_hp = (cpu_view as u64) >> GUEST_PAGE_SHIFT;

        let _tracker = register_pool(pool_id, cpu_view, 1);
        register_section_view(alias_va, GUEST_PAGE_SIZE as usize, pool_id, 0);
        arm_tier3_for_canonical_pages(&[canon_hp], |_| true);
        arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0002)]);
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READONLY);
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS);
        assert_eq!(slice_base_prot(alias_va, 2), PAGE_READONLY);

        // Write fault on CPU-owned slice 0 must NOT invoke `GPU_READBACK_HANDLER`.
        assert!(handle_access_violation_lockfree(alias_va + 0x100, true));
        assert_eq!(
            TEST_RB_CALLS.load(Ordering::Acquire),
            0,
            "write fault on CPU-owned slice 0 must NOT trigger synchronous GPU readback"
        );
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READWRITE);
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS);
        assert_eq!(slice_base_prot(alias_va, 2), PAGE_READONLY);

        // Phase 2 uploads CPU slices and re-arms slice 0 back to `PAGE_READONLY`.
        let mut synced = Vec::new();
        let _ = sync_tier3_and_rearm(200, |hp| {
            synced.push(hp);
            true
        });
        assert!(synced.contains(&canon_hp));
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READONLY);
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS);

        // Write fault on GPU-owned slice 1 MUST invoke `GPU_READBACK_HANDLER`.
        assert!(handle_access_violation_lockfree(alias_va + 4096 + 0x20, true));
        assert_eq!(
            TEST_RB_CALLS.load(Ordering::Acquire),
            1,
            "write fault on GPU-owned slice 1 MUST trigger GPU readback"
        );

        // Re-arm GPU-dirty on slice 1 only and verify `begin_kernel_write_target` on slice 1
        // invokes GPU readback cleanly instead of hitting slice 0's fast path.
        arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0002)]);
        let guard = begin_kernel_write_target(alias_va + 4096, 4096);
        assert_eq!(
            TEST_RB_CALLS.load(Ordering::Acquire),
            2,
            "begin_kernel_write_target on slice 1 must resolve GPU-dirty slice 1 via readback"
        );
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_READWRITE);
        guard.finish(4096);

        drop(_rb_guard);
        unregister_section_view(alias_va, GUEST_PAGE_SIZE as usize);
        unregister_pool(pool_id);
        free_test_64k_page(alias_va);
        free_test_64k_page(cpu_view);
    }

    /// M7-V2.5c audit: `disarm_gpu_noaccess_after_host_overwrite` on a partially GPU-dirty pool
    /// page with pending CPU writes (`tier3_dirty == true`) must preserve `tier3_dirty` so Phase 2
    /// still uploads the CPU-written slices.
    #[cfg(windows)]
    #[test]
    fn disarm_gpu_noaccess_after_host_overwrite_preserves_tier3_dirty() {
        let pool_id = 0x7001_0004u64;
        let cpu_view = alloc_test_64k_page();
        let alias_va = alloc_test_64k_page();
        let canon_hp = (cpu_view as u64) >> GUEST_PAGE_SHIFT;

        let _tracker = register_pool(pool_id, cpu_view, 1);
        register_section_view(alias_va, GUEST_PAGE_SIZE as usize, pool_id, 0);
        arm_tier3_for_canonical_pages(&[canon_hp], |_| true);
        // Fault CPU slice 0 -> dirty, then arm partial GPU slice 1.
        assert!(handle_access_violation_lockfree(alias_va, true));
        arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0002)]);

        // Partial host overwrite clears GPU-dirty slice 1 -> disarms `PROT_MODE_GPU_NOACCESS`.
        disarm_gpu_noaccess_after_host_overwrite(canon_hp);

        let mut synced = Vec::new();
        let _ = sync_tier3_and_rearm(300, |hp| {
            synced.push(hp);
            true
        });
        assert!(
            synced.contains(&canon_hp),
            "disarm_gpu_noaccess_after_host_overwrite must preserve pending tier3_dirty CPU writes"
        );

        unregister_section_view(alias_va, GUEST_PAGE_SIZE as usize);
        unregister_pool(pool_id);
        free_test_64k_page(alias_va);
        free_test_64k_page(cpu_view);
    }

    /// M7-V2.5c: repeated CPU-slice faults on a partially `PROT_MODE_GPU_NOACCESS` active slot
    /// auto-demote into `tier3_hot_slots` while preserving `PAGE_NOACCESS` on GPU slices and
    /// unprotecting `!gpu_noaccess_4k_mask` to `PAGE_READWRITE` for zero-fault Phase 1 hashing.
    #[cfg(windows)]
    #[test]
    fn partial_gpu_noaccess_hot_writer_demotes_preserving_gpu_slices() {
        if !hamlet_vk::vram_mirror::m7_v25_opt_enabled() {
            return;
        }
        let pool_id = 0x7001_0005u64;
        let cpu_view = alloc_test_64k_page();
        let alias_va = alloc_test_64k_page();
        let canon_hp = (cpu_view as u64) >> GUEST_PAGE_SHIFT;

        let _tracker = register_pool(pool_id, cpu_view, 1);
        register_section_view(alias_va, GUEST_PAGE_SIZE as usize, pool_id, 0);
        arm_tier3_for_canonical_pages(&[canon_hp], |_| true);
        arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0002)]);

        for f in 400u64..(400 + TIER3_HOT_WRITER_STREAK_LIMIT as u64 + 1) {
            assert!(handle_access_violation_lockfree(alias_va + 0x20, true));
            let mut synced = Vec::new();
            let _ = sync_tier3_and_rearm(f, |hp| {
                synced.push(hp);
                true
            });
            assert!(synced.contains(&canon_hp), "frame {f} must sync CPU slices");
            assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS, "GPU slice 1 must stay PAGE_NOACCESS");
        }

        assert!(is_tier3_hot_writer_demoted(canon_hp));
        assert_eq!(slice_base_prot(alias_va, 0), PAGE_READWRITE, "CPU slice 0 must be RW after hot demotion");
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS, "GPU slice 1 must stay PAGE_NOACCESS after hot demotion");
        assert_eq!(slice_base_prot(alias_va, 2), PAGE_READWRITE, "CPU slice 2 must be RW after hot demotion");

        // Mutate `cpu_view` directly and verify Phase 1 hashes & syncs the hot partial GPU-dirty slot.
        // SAFETY: `cpu_view` is our test's 64 KiB RW allocation.
        unsafe { std::ptr::write_volatile(cpu_view as *mut u32, 0x1357_2468) };
        let mut synced = Vec::new();
        let _ = sync_tier3_and_rearm(410, |hp| {
            synced.push(hp);
            true
        });
        assert!(synced.contains(&canon_hp), "Phase 1 must sync hot partial GPU-dirty slot on CPU-slice change");
        assert_eq!(slice_base_prot(alias_va, 1), PAGE_NOACCESS);

        unregister_section_view(alias_va, GUEST_PAGE_SIZE as usize);
        unregister_pool(pool_id);
        free_test_64k_page(alias_va);
        free_test_64k_page(cpu_view);
    }
}
