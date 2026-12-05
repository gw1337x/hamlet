//! Clean-room `XboxBvhBuilder` RDNA 2 BVH4 implementation (Milestone 6 Phases 3M-15A & 3M-15B):
//! - B2: Real 256-byte-aligned RDNA 2 BVH4 prebuild sizing (`write_real_prebuild_info`)
//! - B3 / Target 1: Full-fidelity command-list-ordered `RehydrateRaytracingAccelerationStructureBatched2X`
//!   (`idx_fmt=53` meshlet IB decoding, `vtx_fmt=16` `U24/U24/U16` UNORM quantization header decoding,
//!   level-by-level SoA interior node unpacking, tight bottom-up `Box16`/`Box32` bounds, stackless parent table)
//! - B4–B7 / Target 2: Command-list-ordered `BuildRaytracingAccelerationStructureBatched2X` for
//!   dynamic/static BLAS (`Type=1`) and TLAS (`Type=0`, 128B Instance nodes with `ObjectToWorld`/
//!   `WorldToObject`, translation-only bit 31, `InstanceIndex`, `tlas_parent_ptr`), `PostbuildInfoDescs`,
//!   `CopyRaytracingAccelerationStructure`, and `Set64BitMortonCodes`.

use crate::com::*;
use crate::device::write_prebuild_info;
use crate::proxy::{ProxyState, iface};
use crate::services::{
    ELEMENTS_LAYOUT_ARRAY_OF_POINTERS, GEOMETRY_DESC_SIZE, RAYTRACING_AS_BYTE_ALIGNMENT,
    RAYTRACING_AS_TYPE_BOTTOM_LEVEL, RAYTRACING_AS_TYPE_TOP_LEVEL,
    RAYTRACING_GEOMETRY_TYPE_TRIANGLES, raytracing_prebuild_info,
};
use crate::D3D12XRuntime;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::Instant;

/// Magic word observed at `+0x00` of every dehydrated Xbox static BLAS header.
pub const DEHYDRATED_BLAS_MAGIC: u32 = 0x8102_0006;

/// Magic word written at `+0x00` of Hamlet-built RDNA 2 BVH4 BLAS and TLAS buffers (`"HBV4"`).
pub const BUILT_AS_MAGIC: u32 = 0x3456_4248;

/// Invalid RDNA 2 BVH4 node pointer sentinel.
pub const BVH_INVALID_NODE: u32 = 0xFFFF_FFFF;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE`.
pub const BUILD_FLAG_ALLOW_UPDATE: u32 = 0x01;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD`.
pub const BUILD_FLAG_PREFER_FAST_BUILD: u32 = 0x08;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE`.
pub const BUILD_FLAG_PERFORM_UPDATE: u32 = 0x20;

/// Opt-in trace flag (`HAMLET_BVH_TRACE=1`). Cached on first query.
pub fn bvh_trace_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_BVH_TRACE").is_ok_and(|v| v == "1"))
}

/// 64-bit Morton code flag recorded by `XboxBvhBuilder::Set64BitMortonCodes(bool)`.
static MORTON_64_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_morton_64(enable: bool) {
    MORTON_64_ENABLED.store(enable, Ordering::Relaxed);
}

pub fn morton_64_enabled() -> bool {
    MORTON_64_ENABLED.load(Ordering::Relaxed)
}

/// All 13 RT compute shader code hashes that execute `BvhIntersectRay` / `Bvh64IntersectRay`.
pub const RT_SHADER_HASHES: &[u64] = &[
    0xf54b_0bce_31df_bd4c,
    0x601c_3a8f_f530_bf6c,
    0x116f_d375_7db0_d910,
    0x3031_904c_6d23_b36c,
    0x3c33_15fa_2636_d223,
    0x3e8b_0691_2537_1bff,
    0x7d5f_7297_1c89_8c6e,
    0xf98e_e453_4ec1_c14f,
    0xefd1_37c8_056c_2482,
    0xfdf6_9d58_bbff_812d,
    0xd0bb_8cb2_880c_ed15,
    0xdfb2_5cc7_fdbd_c232,
    0xd02d_c675_8ed5_4b24,
];

/// Snapshot of one `D3D12_RAYTRACING_GEOMETRY_DESC` captured at command-list record time.
#[derive(Debug, Clone, Copy)]
pub struct GeomDescSnapshot {
    pub geom_type: u32,
    pub flags: u32,
    pub transform_3x4: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
    pub vertex_stride: u64,
}

/// Snapshot of one `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[derive(Debug, Clone, Copy)]
pub struct PostbuildDescSnapshot {
    pub dest_buffer: u64,
    pub info_type: u32,
}

/// Snapshot of one entry from `RehydrateRaytracingAccelerationStructureBatched2X`.
#[derive(Debug, Clone)]
pub struct RehydrateEntry {
    pub dest_va: u64,
    pub src_va: u64,
    pub cpu_ptr: u64,
    pub flags: u32,
    pub geoms: Vec<GeomDescSnapshot>,
}

/// Snapshot of one 80-byte `BATCHED_DESC2` entry from `BuildRaytracingAccelerationStructureBatched2X`.
#[derive(Debug, Clone)]
pub struct BuildEntry {
    pub dest_va: u64,
    pub as_type: u32,
    pub flags: u32,
    pub num_descs: u32,
    pub descs_layout: u32,
    pub p_descs: u64,
    pub src_va: u64,
    pub scratch_va: u64,
    pub geoms: Vec<GeomDescSnapshot>,
    pub postbuilds: Vec<PostbuildDescSnapshot>,
}

/// Deferred BVH command recorded on an `ID3D12GraphicsCommandList` and executed in
/// submission order during `ExecuteCommandLists`.
#[derive(Debug, Clone)]
pub enum BvhCmd {
    BuildBatch(Vec<BuildEntry>),
    RehydrateBatch(Vec<RehydrateEntry>),
    CopyAs { dst: u64, src: u64, mode: u32 },
}

/// Result metrics from rehydrating a single BLAS.
#[derive(Debug, Clone, Copy, Default)]
pub struct RehydrateOutcome {
    pub total_bytes: usize,
    pub leaf_count: u32,
    pub paired_leaves: u32,
    pub want_paired_leaves: u32,
    pub zero_fallback_leaves: u32,
    pub interior_box16: u32,
    pub interior_box32: u32,
    pub root_ptr: u32,
    pub already_hydrated: bool,
    pub soa_unpacked: bool,
    pub soa_reject_reason: &'static str,
    pub decode_mode: &'static str,
    pub aabb_max_err: f32,
    pub hdr_aabb: [f32; 6],
    pub computed_aabb: [f32; 6],
}

/// Aggregate counters for `Rehydrate` executions.
#[derive(Default)]
pub struct RehydrateStats {
    pub batches_executed: AtomicU64,
    pub entries_total: AtomicU64,
    pub entries_hydrated: AtomicU64,
    pub entries_already_hydrated: AtomicU64,
    pub entries_skipped: AtomicU64,
    pub entries_soa_unpacked: AtomicU64,
    pub total_leaves: AtomicU64,
    pub total_paired_leaves: AtomicU64,
    pub total_want_paired_leaves: AtomicU64,
    pub total_zero_leaves: AtomicU64,
    pub total_box16: AtomicU64,
    pub total_box32: AtomicU64,
    pub total_bytes: AtomicU64,
    pub total_us: AtomicU64,
    pub wall_us: AtomicU64,
    pub v16_hdr_hits: AtomicU64,
    pub v16_fallbacks: AtomicU64,
    pub meshlet_geoms: AtomicU64,
}

static REHYDRATE_STATS: OnceLock<RehydrateStats> = OnceLock::new();

pub fn rehydrate_stats() -> &'static RehydrateStats {
    REHYDRATE_STATS.get_or_init(RehydrateStats::default)
}

/// Aggregate counters for `BuildRaytracingAccelerationStructureBatched2X` executions.
#[derive(Default)]
pub struct BuildStats {
    pub batches_executed: AtomicU64,
    pub tlas_builds: AtomicU64,
    pub tlas_empty: AtomicU64,
    pub tlas_input_instances: AtomicU64,
    pub tlas_active_instances: AtomicU64,
    pub tlas_rehyd_instances: AtomicU64,
    pub tlas_built_instances: AtomicU64,
    pub tlas_skipped_instances: AtomicU64,
    pub tlas_bytes: AtomicU64,
    pub tlas_us: AtomicU64,
    pub blas_builds: AtomicU64,
    pub blas_updates: AtomicU64,
    pub blas_refits: AtomicU64,
    pub blas_refit_fallbacks: AtomicU64,
    /// Fallback breakdown: `[no_hdr, bad_magic, bad_size_or_read, fn_nleaf0, fn_layout_or_geom, fn_pair, fn_wake_or_cnt, fn_box]`.
    pub blas_refit_fb_reasons: [AtomicU64; 8],
    /// `bad_magic` sub-histogram: `[zero_in, zero_oop, dehyd_in, dehyd_oop, other]`.
    pub blas_bad_magic_hist: [AtomicU64; 5],
    pub blas_empty: AtomicU64,
    pub blas_total_tris: AtomicU64,
    pub blas_total_leaves: AtomicU64,
    pub blas_paired_leaves: AtomicU64,
    pub blas_v16_geoms: AtomicU64,
    pub blas_v6_geoms: AtomicU64,
    pub blas_bytes: AtomicU64,
    pub blas_us: AtomicU64,
    pub blas_wall_us: AtomicU64,
    pub postbuilds_written: AtomicU64,
    pub copy_as_executed: AtomicU64,
    /// ReBAR BVH mirror miss histogram: `[no_pool, watched, guard_page, no_alias]`.
    pub bvh_mirror_miss: [AtomicU64; 4],
    /// Bytes mirrored into ReBAR VRAM from strictly-interior full 64 KiB pages of watched region #0.
    pub bvh_mirror_watched_bytes: AtomicU64,
    /// Inline GPU compute BLAS refits scheduled (both `PERFORM_UPDATE` and Frame-0 `ALLOW_UPDATE`).
    pub blas_gpu_refits: AtomicU64,
    /// Inline GPU compute TLAS Box32 AABB refits scheduled.
    pub tlas_gpu_refits: AtomicU64,
    /// GPU BLAS refit fallback breakdown on `PERFORM_UPDATE`: `[fmt, meta, va, env]`.
    pub blas_gpu_refit_fb: [AtomicU64; 4],
    /// CPU-vs-GPU BVH ordering hazards resolved in `execute_bvh_ops`: `[cancelled_waw, forced_cpu_raw]`.
    pub blas_gpu_refit_hazards: [AtomicU64; 2],
    /// `PAGE_NOACCESS` slice hits before `read_gpu_bytes`: `[resolve_blas_hdr, tlas_descs, blas_src, copy_as, rehyd]`.
    pub noaccess_hits: [AtomicU64; 5],
}

static BUILD_STATS: OnceLock<BuildStats> = OnceLock::new();

pub fn build_stats() -> &'static BuildStats {
    BUILD_STATS.get_or_init(BuildStats::default)
}

/// Summary counters collected when `HAMLET_BVH_TRACE=1`.
#[derive(Default)]
struct TraceStats {
    prebuild_total: u64,
    prebuild_tlas: u64,
    prebuild_blas: u64,
    prebuild_other: u64,
    prebuild_stream_nonnull: u64,
    prebuild_max_tlas_descs: u32,
    prebuild_max_blas_descs: u32,
    prebuild_max_blas_prims: u64,
    prebuild_flags_or: u32,
    prebuild_layouts_or: u32,
    prebuild_geom_types_or: u32,
    prebuild_distinct_seen: HashSet<(u32, u32, u32, u32, bool, u32)>,
    prebuild_logged: usize,
    build_total: u64,
    build_total_entries: u64,
    build_logged: usize,
    build_tlas_exec_logged: usize,
    build_blas_exec_logged: usize,
    rehydrate_rec_calls: u64,
    rehydrate_exec_logged: usize,
    rehydrate_non_soa_logged: usize,
    rehydrate_zero_leaf_logged: usize,
    morton_calls: u64,
    morton_true: u64,
    morton_false: u64,
    copy_calls: u64,
    as_srv_calls: u64,
    as_srv_logged: usize,
    rt_dispatch_logged: HashMap<u64, usize>,
    build_dest_vas: HashSet<u64>,
    rehydrate_dest_vas: HashSet<u64>,
}

fn stats() -> &'static Mutex<TraceStats> {
    static S: OnceLock<Mutex<TraceStats>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(TraceStats::default()))
}

// ---------------------------------------------------------------------------------------------
// Safe GPU / pool-mapped memory read & write helpers
// ---------------------------------------------------------------------------------------------

enum GpuBytesInner {
    Borrowed { ptr: *const u8, len: usize },
    Owned(Vec<u8>),
}

/// Zero-copy view over either a committed host/pool byte slice (borrowed for the duration of an
/// `ExecuteCommandLists` BVH op) or an owned `Vec<u8>` (fallback / multi-segment / unit tests).
/// Opaque wrapper ensures safe code can never construct a dangling borrowed view.
pub struct GpuBytes(GpuBytesInner);

// SAFETY: `Borrowed` is only constructed via private `unsafe fn from_raw` pointing at committed
// host/pool pages owned by the title process and scoped to the synchronous `ExecuteCommandLists` op.
unsafe impl Send for GpuBytes {}
unsafe impl Sync for GpuBytes {}

impl GpuBytes {
    pub fn from_vec(v: Vec<u8>) -> Self {
        Self(GpuBytesInner::Owned(v))
    }

    /// SAFETY: `ptr` must remain valid and readable for `len` bytes for the lifetime of `Self`.
    unsafe fn from_raw(ptr: *const u8, len: usize) -> Self {
        Self(GpuBytesInner::Borrowed { ptr, len })
    }
}

impl Default for GpuBytes {
    fn default() -> Self {
        Self(GpuBytesInner::Owned(Vec::new()))
    }
}

impl From<Vec<u8>> for GpuBytes {
    fn from(v: Vec<u8>) -> Self {
        Self::from_vec(v)
    }
}

impl Deref for GpuBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match &self.0 {
            GpuBytesInner::Borrowed { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
            GpuBytesInner::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy read of `len` bytes from a title GPU/host VA when the backing is a single contiguous
/// committed host or pool slice, falling back to an owned `Vec<u8>` otherwise.
fn read_gpu_bytes_zc(rt: &D3D12XRuntime, host_va: u64, len: usize) -> Option<GpuBytes> {
    if host_va == 0 || len == 0 {
        return None;
    }
    if crate::sys::gpu_only_reservation_of(host_va as usize).is_some() {
        let segs = rt.texsrc.pool_segments(host_va, len as u64)?;
        if let &[(addr, seg_len)] = segs.as_slice()
            && addr != 0
            && seg_len as usize == len
        {
            return Some(unsafe { GpuBytes::from_raw(addr as *const u8, len) });
        }
        let mut out: Vec<u8> = Vec::with_capacity(len);
        for (addr, seg_len) in segs {
            let n = seg_len as usize;
            let dst = out.len();
            unsafe {
                std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr().add(dst), n);
                out.set_len(dst + n);
            }
        }
        return Some(GpuBytes::from_vec(out));
    }
    if rt.gpu.is_known_committed_range(host_va, len as u64) {
        return Some(unsafe { GpuBytes::from_raw(host_va as *const u8, len) });
    }
    crate::sys::try_read(host_va as usize, len).map(GpuBytes::from_vec)
}

/// Returns `(first_full_va, slice_lo, slice_hi)` for the strictly-interior full 64 KiB pages
/// inside `[va, va + len)`. Leading/trailing partial 64 KiB pages are excluded so mirroring
/// a BVH never remaps an adjacent non-BVH page on shared heaps.
fn strict_interior_64k_range(va: u64, len: usize) -> Option<(u64, usize, usize)> {
    let end = va.checked_add(len as u64)?;
    let first_full = va.next_multiple_of(65536);
    let last_full = end & !65535;
    if last_full > first_full {
        Some((first_full, (first_full - va) as usize, (last_full - va) as usize))
    } else {
        None
    }
}

/// Mirror BVH host pages covering `[host_va .. host_va + data.len())` into ReBAR `DEVICE_LOCAL`
/// VRAM when `VramMirrorPool` (`HAMLET_VRAM_MIRROR=1`) is active.
/// - On watched region #0 (command memory), only strictly-interior full 64 KiB pages are mirrored
///   so CPU-written neighbor command buffers on shared pages stay in host RAM.
/// - On non-watched BVH heaps (default), all covering 64 KiB host pages (including leading root
///   pages and sub-64 KiB BLASes) are mirrored coherently across all guest aliases.
fn mirror_bvh_to_vram(rt: &D3D12XRuntime, host_va: u64, data: &[u8]) {
    if rt.gpu.is_rebar_addr(host_va) {
        return;
    }
    let bs = build_stats();
    let Some(pool) = rt.presentation.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
        bs.bvh_mirror_miss[0].fetch_add(1, Ordering::Relaxed);
        return;
    };
    let watched = matches!(
        rt.gpu.bvh_mirror_guest_va(host_va),
        crate::gpu::BvhMirrorLookup::Ready { watched: true, .. }
    );
    let full_pages_only = watched || std::env::var("HAMLET_BVH_VRAM_FULL").is_ok_and(|v| v == "0");
    let newly = if full_pages_only {
        let Some((first_full_host, lo, hi)) = strict_interior_64k_range(host_va, data.len()) else {
            bs.bvh_mirror_miss[1].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let slice = &data[lo..hi];
        pool.mirror_full_host_pages(first_full_host, slice, &|hp| {
            rt.gpu.all_guest_pages_for_host_page(hp)
        })
    } else {
        pool.mirror_host_range(
            host_va,
            data,
            &|hp| rt.gpu.all_guest_pages_for_host_page(hp),
            &|page_base| {
                rt.gpu
                    .is_known_committed_range(page_base, hamlet_vk::page_table::GUEST_PAGE_SIZE)
                    .then_some(page_base as *const u8)
            },
        )
    };
    if !newly.is_empty() {
        rt.presentation.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()).extend(newly);
    }
    for hp in pool.take_newly_cleared_gpu_dirty_pages() {
        crate::mirror_sync::disarm_gpu_noaccess_after_host_overwrite(hp);
    }
}

/// Safely read `len` bytes from a title GPU/host VA, supporting both committed host memory and
/// GPU-only reservations backed by `CopyPageMappings*X` pool pages.
pub fn read_gpu_bytes(rt: &D3D12XRuntime, host_va: u64, len: usize) -> Option<(Vec<u8>, &'static str)> {
    if host_va == 0 || len == 0 {
        return None;
    }
    if crate::sys::gpu_only_reservation_of(host_va as usize).is_some() {
        let segs = rt.texsrc.pool_segments(host_va, len as u64)?;
        let mut out: Vec<u8> = Vec::with_capacity(len);
        for (addr, seg_len) in segs {
            let n = seg_len as usize;
            // Pool pages from `CopyPageMappings*X` are committed `XMemAllocatePhysicalPages` slabs.
            let dst = out.len();
            unsafe {
                std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr().add(dst), n);
                out.set_len(dst + n);
            }
        }
        return Some((out, "gpu-only-pool"));
    }
    if rt.gpu.is_known_committed_range(host_va, len as u64) {
        let mut out: Vec<u8> = Vec::with_capacity(len);
        unsafe {
            std::ptr::copy_nonoverlapping(host_va as *const u8, out.as_mut_ptr(), len);
            out.set_len(len);
        }
        return Some((out, "host"));
    }
    let b = crate::sys::try_read(host_va as usize, len)?;
    Some((b, "host"))
}

/// Write `data` to a title GPU/host VA without BVH VRAM mirroring (used for non-AS buffers such
/// as 8/16-byte postbuild-info readback descriptors so general host pages are never redirected).
fn write_gpu_bytes_host(rt: &D3D12XRuntime, host_va: u64, data: &[u8]) -> bool {
    if host_va == 0 || data.is_empty() {
        return false;
    }
    if crate::sys::gpu_only_reservation_of(host_va as usize).is_some() {
        let Some(segs) = rt.texsrc.pool_segments(host_va, data.len() as u64) else {
            return false;
        };
        let total: usize = segs.iter().map(|&(_, seg_len)| seg_len as usize).sum();
        if total != data.len() {
            return false;
        }
        let mut off = 0usize;
        for (addr, seg_len) in segs {
            let n = seg_len as usize;
            if addr == 0 {
                return false;
            }
            crate::mirror_sync::prepare_kernel_write_target(addr as usize, n);
            // Pool pages from `CopyPageMappings*X` are committed RW physical slabs; direct copy
            // avoids `WriteProcessMemory`'s process address-space kernel lock across BVH threads.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(off), addr as *mut u8, n) };
            crate::pagetrack::record_range(addr, seg_len, crate::pagetrack::WriterKind::CpuCopyAtExecute);
            crate::mirror_sync::mark_host_range_tier2_dirty(addr, seg_len);
            off += n;
        }
        true
    } else if rt.gpu.is_known_committed_range(host_va, data.len() as u64) {
        crate::mirror_sync::prepare_kernel_write_target(host_va as usize, data.len());
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host_va as *mut u8, data.len()) };
        crate::pagetrack::record_range(host_va, data.len() as u64, crate::pagetrack::WriterKind::CpuCopyAtExecute);
        crate::mirror_sync::mark_host_range_tier2_dirty(host_va, data.len() as u64);
        true
    } else {
        let io_guard = crate::mirror_sync::begin_kernel_write_target(host_va as usize, data.len());
        if !crate::sys::try_write(host_va as usize, data) {
            io_guard.finish(0);
            return false;
        }
        io_guard.finish(data.len());
        crate::pagetrack::record_range(host_va, data.len() as u64, crate::pagetrack::WriterKind::CpuCopyAtExecute);
        crate::mirror_sync::mark_host_range_tier2_dirty(host_va, data.len() as u64);
        true
    }
}

/// When hardware RT lifting is actively enabled (`hamlet_spv::hw_rt_lift_enabled()`, respecting
/// runtime fallback overrides from `vk_bridge`), lifted RT shaders traverse hardware
/// `VK_KHR_ray_query` acceleration structures and only read guest BLAS leaves / TLAS instance
/// descriptors (not SW BVH4 Box16/Box32 interior nodes). Skipping CPU BVH4 interior tree builds,
/// Box16/Box32 rehydration, and TLAS GPU box refits avoids redundant CPU build work while still
/// mirroring the written guest leaf/instance bytes into ReBAR `DEVICE_LOCAL` VRAM via
/// `VramMirrorPool` (`HAMLET_HW_RT_SKIP_SW_BVH=0` restores full SW BVH4 trees for A/B checks).
pub fn hw_rt_skip_sw_bvh() -> bool {
    static ENV_OPT_OUT: OnceLock<bool> = OnceLock::new();
    let opt_out = *ENV_OPT_OUT.get_or_init(|| std::env::var("HAMLET_HW_RT_SKIP_SW_BVH").is_ok_and(|v| v == "0"));
    !opt_out && hamlet_spv::hw_rt_lift_enabled()
}

/// Safely write acceleration-structure `data` to a title GPU/host VA, supporting both committed
/// host memory and GPU-only reservations backed by `CopyPageMappings*X` pool pages, and mirror
/// the written AS bytes (including guest BLAS leaves and TLAS instance descriptors under HW-RT)
/// into ReBAR `DEVICE_LOCAL` VRAM whenever `VramMirrorPool` is active.
pub fn write_gpu_bytes(rt: &D3D12XRuntime, host_va: u64, data: &[u8]) -> bool {
    let ok = write_gpu_bytes_host(rt, host_va, data);
    if ok {
        mirror_bvh_to_vram(rt, host_va, data);
    }
    ok
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[inline]
fn read_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn write_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f32(b: &mut [u8], off: usize, v: f32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn read_u24_le(b: &[u8], off: usize) -> u32 {
    (b[off] as u32) | ((b[off + 1] as u32) << 8) | ((b[off + 2] as u32) << 16)
}

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn describe_va(rt: &D3D12XRuntime, va: u64) -> String {
    if va == 0 {
        return "0".to_string();
    }
    let gpu_only = crate::sys::gpu_only_reservation_of(va as usize).is_some();
    let gva = rt.gpu.existing_guest_va(va);
    let mut s = format!("{va:#x}");
    if gpu_only {
        s.push_str("(gpu-only)");
    }
    if let Some(g) = gva {
        s.push_str(&format!("[g={g:#x}]"));
    }
    s
}

// ---------------------------------------------------------------------------------------------
// IEEE-754 half-precision helpers with mathematically conservative Box16 rounding
// ---------------------------------------------------------------------------------------------

/// Convert an IEEE-754 binary16 bit pattern to `f32`.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 127u32 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Convert `f32` to IEEE-754 binary16 (round-to-nearest-even).
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let round_bit = 1u32 << (shift - 1);
        let sticky = (mant & (round_bit - 1)) != 0;
        let mut h = (mant >> shift) as u16;
        if (mant & round_bit) != 0 && (sticky || (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let round_bit = 0x1000u32;
    let sticky = (frac & 0x0FFF) != 0;
    let mut h = ((half_exp as u16) << 10) | ((frac >> 13) as u16);
    if (frac & round_bit) != 0 && (sticky || (h & 1) != 0) {
        h += 1;
    }
    sign | h
}

/// Conservative downward `f32 -> f16`: guarantees `f16_to_f32(ret) <= v` for every finite `v`.
pub fn f32_to_f16_floor(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    if v == f32::INFINITY {
        return 0x7C00;
    }
    if v == f32::NEG_INFINITY {
        return 0xFC00;
    }
    let mut h = f32_to_f16_rne(v);
    if f16_to_f32(h) > v {
        h = step_f16_down(h);
    }
    h
}

/// Conservative upward `f32 -> f16`: guarantees `f16_to_f32(ret) >= v` for every finite `v`.
pub fn f32_to_f16_ceil(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    if v == f32::INFINITY {
        return 0x7C00;
    }
    if v == f32::NEG_INFINITY {
        return 0xFC00;
    }
    let mut h = f32_to_f16_rne(v);
    if f16_to_f32(h) < v {
        h = step_f16_up(h);
    }
    h
}

fn step_f16_down(h: u16) -> u16 {
    if (h & 0x7FFF) == 0 {
        0x8001
    } else if (h & 0x8000) == 0 {
        h - 1
    } else if h < 0xFC00 {
        h + 1
    } else {
        0xFC00
    }
}

fn step_f16_up(h: u16) -> u16 {
    if (h & 0x7FFF) == 0 {
        0x0001
    } else if (h & 0x8000) == 0 {
        if h < 0x7C00 { h + 1 } else { 0x7C00 }
    } else {
        h - 1
    }
}

// ---------------------------------------------------------------------------------------------
// B2: Real BVH4 prebuild sizing
// ---------------------------------------------------------------------------------------------

/// Write real RDNA 2 BVH4 prebuild info for `inputs` (falling back to 64 KiB only if `inputs`
/// is null/unreadable so legacy null-input tests continue to pass).
///
/// # Safety
/// `out` must be null or writable for 24 bytes.
pub unsafe fn write_real_prebuild_info(
    inputs: *const BuildRaytracingInputsPrefix,
    _stream_desc: *const c_void,
    out: *mut RaytracingPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    if inputs.is_null()
        || crate::sys::try_read(inputs as usize, std::mem::size_of::<BuildRaytracingInputsPrefix>()).is_none()
    {
        unsafe { write_prebuild_info(out) };
        return;
    }
    let info = unsafe { raytracing_prebuild_info(&*inputs) };
    unsafe { *out = info };
}

// ---------------------------------------------------------------------------------------------
// AABB & 3x4 / 3x3 math helpers
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(crate) struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    #[inline]
    pub fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    #[inline]
    pub fn from_slice(s: [f32; 6]) -> Self {
        Self {
            min: [s[0], s[1], s[2]],
            max: [s[3], s[4], s[5]],
        }
    }

    #[inline]
    pub fn to_slice(self) -> [f32; 6] {
        [self.min[0], self.min[1], self.min[2], self.max[0], self.max[1], self.max[2]]
    }

    #[inline]
    pub fn is_valid(self) -> bool {
        self.min[0].is_finite()
            && self.min[1].is_finite()
            && self.min[2].is_finite()
            && self.max[0].is_finite()
            && self.max[1].is_finite()
            && self.max[2].is_finite()
            && self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
            && self.min[2] <= self.max[2]
    }

    #[inline]
    pub fn include_point(&mut self, p: [f32; 3]) {
        for c in 0..3 {
            if p[c] < self.min[c] {
                self.min[c] = p[c];
            }
            if p[c] > self.max[c] {
                self.max[c] = p[c];
            }
        }
    }

    #[inline]
    pub fn union(&mut self, other: Self) {
        if !other.is_valid() {
            return;
        }
        for c in 0..3 {
            if other.min[c] < self.min[c] {
                self.min[c] = other.min[c];
            }
            if other.max[c] > self.max[c] {
                self.max[c] = other.max[c];
            }
        }
    }

    #[inline]
    pub fn centroid(self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    #[inline]
    pub fn half_area(self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        dx * dy + dy * dz + dz * dx
    }

    pub fn max_diff(self, other: Self) -> f32 {
        if !self.is_valid() || !other.is_valid() {
            return f32::INFINITY;
        }
        let mut m = 0.0f32;
        for c in 0..3 {
            m = m.max((self.min[c] - other.min[c]).abs());
            m = m.max((self.max[c] - other.max[c]).abs());
        }
        m
    }

    /// Transform all 8 corners of this AABB by a 3x4 row-major matrix and return the enclosing AABB.
    pub fn transform_3x4(self, m: &[f32; 12]) -> Self {
        let mut out = Self::empty();
        for ix in 0..2 {
            let x = if ix == 0 { self.min[0] } else { self.max[0] };
            for iy in 0..2 {
                let y = if iy == 0 { self.min[1] } else { self.max[1] };
                for iz in 0..2 {
                    let z = if iz == 0 { self.min[2] } else { self.max[2] };
                    let p = [
                        m[0] * x + m[1] * y + m[2] * z + m[3],
                        m[4] * x + m[5] * y + m[6] * z + m[7],
                        m[8] * x + m[9] * y + m[10] * z + m[11],
                    ];
                    if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                        out.include_point(p);
                    }
                }
            }
        }
        out
    }
}

/// Invert a 3x4 row-major `ObjectToWorld` affine transform `(A, b)` into `WorldToObject`
/// `(w2o_translation = -A^-1 b, w2o_matrix_3x3 = A^-1, is_translation_only)` in `f64` precision.
/// Returns `None` if any element is non-finite or the 3x3 linear part is singular.
pub fn invert_transform_3x4(o2w: &[f32; 12]) -> Option<([f32; 3], [f32; 9], bool)> {
    if !o2w.iter().all(|v| v.is_finite()) {
        return None;
    }
    let is_trans_only = o2w[0] == 1.0
        && o2w[1] == 0.0
        && o2w[2] == 0.0
        && o2w[4] == 0.0
        && o2w[5] == 1.0
        && o2w[6] == 0.0
        && o2w[8] == 0.0
        && o2w[9] == 0.0
        && o2w[10] == 1.0;
    if is_trans_only {
        return Some((
            [-o2w[3], -o2w[7], -o2w[11]],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            true,
        ));
    }
    let a00 = o2w[0] as f64;
    let a01 = o2w[1] as f64;
    let a02 = o2w[2] as f64;
    let tx = o2w[3] as f64;
    let a10 = o2w[4] as f64;
    let a11 = o2w[5] as f64;
    let a12 = o2w[6] as f64;
    let ty = o2w[7] as f64;
    let a20 = o2w[8] as f64;
    let a21 = o2w[9] as f64;
    let a22 = o2w[10] as f64;
    let tz = o2w[11] as f64;

    let c00 = a11 * a22 - a12 * a21;
    let c01 = a02 * a21 - a01 * a22;
    let c02 = a01 * a12 - a02 * a11;
    let c10 = a12 * a20 - a10 * a22;
    let c11 = a00 * a22 - a02 * a20;
    let c12 = a02 * a10 - a00 * a12;
    let c20 = a10 * a21 - a11 * a20;
    let c21 = a01 * a20 - a00 * a21;
    let c22 = a00 * a11 - a01 * a10;

    let det = a00 * c00 + a01 * c10 + a02 * c20;
    if !det.is_finite() || det.abs() < 1e-24 {
        return None;
    }
    let inv_det = 1.0 / det;
    let m00 = c00 * inv_det;
    let m01 = c01 * inv_det;
    let m02 = c02 * inv_det;
    let m10 = c10 * inv_det;
    let m11 = c11 * inv_det;
    let m12 = c12 * inv_det;
    let m20 = c20 * inv_det;
    let m21 = c21 * inv_det;
    let m22 = c22 * inv_det;

    let wt = [
        -(m00 * tx + m01 * ty + m02 * tz) as f32,
        -(m10 * tx + m11 * ty + m12 * tz) as f32,
        -(m20 * tx + m21 * ty + m22 * tz) as f32,
    ];
    let wm = [
        m00 as f32, m01 as f32, m02 as f32,
        m10 as f32, m11 as f32, m12 as f32,
        m20 as f32, m21 as f32, m22 as f32,
    ];
    if !wt.iter().all(|v| v.is_finite()) || !wm.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((wt, wm, false))
}

#[inline]
fn apply_xform(p: [f32; 3], xform: Option<[f32; 12]>) -> [f32; 3] {
    let Some(m) = xform else { return p };
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

// ---------------------------------------------------------------------------------------------
// Vertex (`vtx_fmt=16` U24/U24/U16) & Meshlet Index (`idx_fmt=53`) decoders
// ---------------------------------------------------------------------------------------------

/// 32-byte quantization header located at `[vb - 0x20 .. vb)` (preceded by tag `0x0000_0200` at
/// `vb - 0x24`, ending with `4.0f` at `vb - 0x04`) for Xbox `vtx_fmt == 16` (`U24/U24/U16` UNORM)
/// compressed static vertex buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V16QuantHeader {
    pub orig: [f32; 3],
    pub scale: [f32; 3],
}

impl V16QuantHeader {
    /// Parse a 36-byte prefix `[vb - 0x24 .. vb)` into a validated quantization header.
    pub fn parse_prefix36(pre: &[u8]) -> Option<Self> {
        if pre.len() < 36 {
            return None;
        }
        let tag = read_u32(pre, 0);
        let tail = read_u32(pre, 32);
        if tag != 0x0000_0200 || tail != 0x4080_0000 {
            return None;
        }
        let orig = [read_f32(pre, 4), read_f32(pre, 8), read_f32(pre, 12)];
        let scale = [read_f32(pre, 20), read_f32(pre, 24), read_f32(pre, 28)];
        if !orig.iter().all(|v| v.is_finite())
            || !scale.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 100.0)
        {
            return None;
        }
        Some(Self { orig, scale })
    }

    /// Decode an 8-byte `U24 / U24 / U16` UNORM vertex using this quantization header:
    /// - `q0 = (dw0 >> 8)` (24-bit unsigned)
    /// - `q1 = ((dw1 & 0xFFFF) << 8) | (dw0 & 0xFF)` (24-bit unsigned)
    /// - `q2 = (dw1 >> 16)` (16-bit unsigned)
    /// - `pos = orig + (q0 * sx, q1 * sy, q2 * sz)`
    #[inline]
    pub fn decode_vertex(self, b: &[u8]) -> [f32; 3] {
        let dw0 = read_u32(b, 0);
        let dw1 = read_u32(b, 4);
        let q0 = (dw0 >> 8) as f32;
        let q1 = (((dw1 & 0xFFFF) << 8) | (dw0 & 0xFF)) as f32;
        let q2 = (dw1 >> 16) as f32;
        [
            self.orig[0] + q0 * self.scale[0],
            self.orig[1] + q1 * self.scale[1],
            self.orig[2] + q2 * self.scale[2],
        ]
    }
}

/// Decoded Xbox `idx_fmt == 53` meshlet/cluster index buffer layout:
/// - `+0x00`: `0x8000_0000 | num_meshlets`
/// - `+0x04`: `total_tris`
/// - `+0x08`: `total_meshlet_verts`
/// - `+0x0C .. +0x0C + 16 * num_meshlets`: 16-byte meshlet descriptors (`dw1 = (first_tri << 16) | first_vert`)
/// - `tris_off .. tris_off + 4 * total_tris`: packed 3×7-bit local-index triangles `(i0 | (i1<<7) | (i2<<14))`
/// - `vremap_off .. vremap_off + 2 * total_meshlet_verts`: `u16` global vertex-index remap table
#[derive(Debug, Clone)]
pub struct MeshletIbTable {
    pub num_meshlets: u32,
    pub total_tris: u32,
    pub total_mverts: u32,
    pub first_tri: Vec<u32>,
    pub first_vert: Vec<u32>,
    pub tris_off: usize,
    pub vremap_off: usize,
}

impl MeshletIbTable {
    /// Inspect a 12-byte IB header and return the required total byte length if it is a meshlet IB.
    pub fn required_bytes_from_hdr12(hdr: &[u8]) -> Option<usize> {
        if hdr.len() < 12 {
            return None;
        }
        let w0 = read_u32(hdr, 0);
        if (w0 & 0x8000_0000) == 0 {
            return None;
        }
        let num_m = (w0 & 0x7FFF_FFFF) as usize;
        let total_tris = read_u32(hdr, 4) as usize;
        let total_mverts = read_u32(hdr, 8) as usize;
        if num_m == 0 || num_m > (1 << 20) || total_tris == 0 || total_tris > (1 << 24) || total_mverts > (1 << 24) {
            return None;
        }
        let bytes = 12usize
            .checked_add(num_m.checked_mul(16)?)?
            .checked_add(total_tris.checked_mul(4)?)?
            .checked_add(total_mverts.checked_mul(2)?)?;
        (bytes <= (64 << 20)).then_some(bytes)
    }

    /// Parse meshlet descriptor offsets from a complete `ib` byte slice.
    pub fn parse(ib: &[u8]) -> Option<Self> {
        let req = Self::required_bytes_from_hdr12(ib)?;
        if ib.len() < req {
            return None;
        }
        let num_meshlets = read_u32(ib, 0) & 0x7FFF_FFFF;
        let total_tris = read_u32(ib, 4);
        let total_mverts = read_u32(ib, 8);
        let nm = num_meshlets as usize;
        let mut first_tri = Vec::with_capacity(nm);
        let mut first_vert = Vec::with_capacity(nm);

        let mut acc_tri = 0u32;
        let mut acc_vert = 0u32;
        let mut prev_tri16 = 0u16;
        let mut prev_vert16 = 0u16;
        for m in 0..nm {
            let dw1 = read_u32(ib, 12 + m * 16 + 4);
            let t16 = (dw1 >> 16) as u16;
            let v16 = (dw1 & 0xFFFF) as u16;
            if m == 0 {
                acc_tri = t16 as u32;
                acc_vert = v16 as u32;
            } else {
                acc_tri = acc_tri.saturating_add(t16.wrapping_sub(prev_tri16) as u32);
                acc_vert = acc_vert.saturating_add(v16.wrapping_sub(prev_vert16) as u32);
            }
            prev_tri16 = t16;
            prev_vert16 = v16;
            first_tri.push(acc_tri);
            first_vert.push(acc_vert);
        }
        let tris_off = 12 + nm * 16;
        let vremap_off = tris_off + (total_tris as usize) * 4;
        Some(Self {
            num_meshlets,
            total_tris,
            total_mverts,
            first_tri,
            first_vert,
            tris_off,
            vremap_off,
        })
    }

    /// Decode triangle `prim` into 3 global vertex indices.
    #[inline]
    pub fn tri_indices(&self, ib: &[u8], prim: u32) -> Option<[u32; 3]> {
        if prim >= self.total_tris {
            return None;
        }
        // Fast path: standard 128 tris/meshlet hits on the very first probe.
        let guess = (prim >> 7) as usize;
        let m = if guess < self.first_tri.len()
            && self.first_tri[guess] <= prim
            && (guess + 1 == self.first_tri.len() || prim < self.first_tri[guess + 1])
        {
            guess
        } else {
            let p = self.first_tri.partition_point(|&ft| ft <= prim);
            if p == 0 {
                return None;
            }
            p - 1
        };
        let w = read_u32(ib, self.tris_off + (prim as usize) * 4);
        let vbase = self.first_vert[m];
        let r0 = (vbase + (w & 0x7F)) as usize;
        let r1 = (vbase + ((w >> 7) & 0x7F)) as usize;
        let r2 = (vbase + ((w >> 14) & 0x7F)) as usize;
        let lim = self.total_mverts as usize;
        if r0 >= lim || r1 >= lim || r2 >= lim {
            return None;
        }
        Some([
            read_u16(ib, self.vremap_off + r0 * 2) as u32,
            read_u16(ib, self.vremap_off + r1 * 2) as u32,
            read_u16(ib, self.vremap_off + r2 * 2) as u32,
        ])
    }
}

#[inline]
fn sext_u64(v: u64, bits: u32) -> i32 {
    let shift = 64 - bits;
    (((v << shift) as i64) >> shift) as i32
}

/// Candidate 8-byte vertex decoders for `vtx_fmt == 16` when no `vb - 0x20` quantization header is
/// present (fallback & legacy unit-test compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vtx8Mode {
    U24U24U16InAabb,
    Signed22_22_20Fixed11,
    Signed22_20_22Fixed11,
    Signed20_22_22Fixed11,
    Signed21_22_21Fixed11,
    Signed21_21_22Fixed11,
    Signed22_21_21Fixed11,
    Signed21_21_21Fixed11,
    I16x4Fixed11,
    F16x4,
    I16x4Snorm,
    U16x4UnormInAabb,
    F32x2,
}

impl Vtx8Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::U24U24U16InAabb => "u24_u24_u16_aabb",
            Self::Signed22_22_20Fixed11 => "s22_22_20_f11",
            Self::Signed22_20_22Fixed11 => "s22_20_22_f11",
            Self::Signed20_22_22Fixed11 => "s20_22_22_f11",
            Self::Signed21_22_21Fixed11 => "s21_22_21_f11",
            Self::Signed21_21_22Fixed11 => "s21_21_22_f11",
            Self::Signed22_21_21Fixed11 => "s22_21_21_f11",
            Self::Signed21_21_21Fixed11 => "s21_21_21_f11",
            Self::I16x4Fixed11 => "i16x4_f11",
            Self::F16x4 => "f16x4",
            Self::I16x4Snorm => "i16x4_snorm",
            Self::U16x4UnormInAabb => "u16x4_unorm_aabb",
            Self::F32x2 => "f32x2",
        }
    }

    #[inline]
    pub fn decode(self, b: &[u8], hdr_aabb: [f32; 6]) -> [f32; 3] {
        const INV_2048: f32 = 1.0 / 2048.0;
        const INV_32767: f32 = 1.0 / 32767.0;
        const INV_65535: f32 = 1.0 / 65535.0;
        const INV_U24: f32 = 1.0 / 16777215.0;
        let w = read_u64(b, 0);
        match self {
            Self::U24U24U16InAabb => {
                let dw0 = w as u32;
                let dw1 = (w >> 32) as u32;
                let ux = (dw0 >> 8) as f32 * INV_U24;
                let uy = (((dw1 & 0xFFFF) << 8) | (dw0 & 0xFF)) as f32 * INV_U24;
                let uz = (dw1 >> 16) as f32 * INV_65535;
                [
                    hdr_aabb[0] + ux * (hdr_aabb[3] - hdr_aabb[0]),
                    hdr_aabb[1] + uy * (hdr_aabb[4] - hdr_aabb[1]),
                    hdr_aabb[2] + uz * (hdr_aabb[5] - hdr_aabb[2]),
                ]
            }
            Self::Signed22_22_20Fixed11 => [
                sext_u64(w, 22) as f32 * INV_2048,
                sext_u64(w >> 22, 22) as f32 * INV_2048,
                sext_u64(w >> 44, 20) as f32 * INV_2048,
            ],
            Self::Signed22_20_22Fixed11 => [
                sext_u64(w, 22) as f32 * INV_2048,
                sext_u64(w >> 22, 20) as f32 * INV_2048,
                sext_u64(w >> 42, 22) as f32 * INV_2048,
            ],
            Self::Signed20_22_22Fixed11 => [
                sext_u64(w, 20) as f32 * INV_2048,
                sext_u64(w >> 20, 22) as f32 * INV_2048,
                sext_u64(w >> 42, 22) as f32 * INV_2048,
            ],
            Self::Signed21_22_21Fixed11 => [
                sext_u64(w, 21) as f32 * INV_2048,
                sext_u64(w >> 21, 22) as f32 * INV_2048,
                sext_u64(w >> 43, 21) as f32 * INV_2048,
            ],
            Self::Signed21_21_22Fixed11 => [
                sext_u64(w, 21) as f32 * INV_2048,
                sext_u64(w >> 21, 21) as f32 * INV_2048,
                sext_u64(w >> 42, 22) as f32 * INV_2048,
            ],
            Self::Signed22_21_21Fixed11 => [
                sext_u64(w, 22) as f32 * INV_2048,
                sext_u64(w >> 22, 21) as f32 * INV_2048,
                sext_u64(w >> 43, 21) as f32 * INV_2048,
            ],
            Self::Signed21_21_21Fixed11 => [
                sext_u64(w, 21) as f32 * INV_2048,
                sext_u64(w >> 21, 21) as f32 * INV_2048,
                sext_u64(w >> 42, 21) as f32 * INV_2048,
            ],
            Self::I16x4Fixed11 => [
                (w as i16) as f32 * INV_2048,
                ((w >> 16) as i16) as f32 * INV_2048,
                ((w >> 32) as i16) as f32 * INV_2048,
            ],
            Self::F16x4 => [
                f16_to_f32(w as u16),
                f16_to_f32((w >> 16) as u16),
                f16_to_f32((w >> 32) as u16),
            ],
            Self::I16x4Snorm => [
                ((w as i16) as f32 * INV_32767).clamp(-1.0, 1.0),
                (((w >> 16) as i16) as f32 * INV_32767).clamp(-1.0, 1.0),
                (((w >> 32) as i16) as f32 * INV_32767).clamp(-1.0, 1.0),
            ],
            Self::U16x4UnormInAabb => {
                let u0 = (w as u16) as f32 * INV_65535;
                let u1 = ((w >> 16) as u16) as f32 * INV_65535;
                let u2 = ((w >> 32) as u16) as f32 * INV_65535;
                [
                    hdr_aabb[0] + u0 * (hdr_aabb[3] - hdr_aabb[0]),
                    hdr_aabb[1] + u1 * (hdr_aabb[4] - hdr_aabb[1]),
                    hdr_aabb[2] + u2 * (hdr_aabb[5] - hdr_aabb[2]),
                ]
            }
            Self::F32x2 => [read_f32(b, 0), read_f32(b, 4), 0.0],
        }
    }
}

/// Cached (or zero-copy borrowed) view of one geometry's index buffer, vertex buffer, optional
/// meshlet table, optional `vtx_fmt=16` quantization header, and optional 3x4 transform.
pub struct CachedGeom {
    pub desc: GeomDescSnapshot,
    pub ib: GpuBytes,
    pub vb: GpuBytes,
    pub stride: usize,
    pub xform: Option<[f32; 12]>,
    pub v16_quant: Option<V16QuantHeader>,
    pub meshlet: Option<MeshletIbTable>,
}

impl CachedGeom {
    /// Construct a `CachedGeom` directly from CPU buffers (used in unit tests).
    pub fn from_buffers(
        desc: GeomDescSnapshot,
        ib: Vec<u8>,
        vb: Vec<u8>,
        stride: usize,
        xform: Option<[f32; 12]>,
        v16_quant: Option<V16QuantHeader>,
    ) -> Self {
        let meshlet = if desc.index_format == 53 {
            MeshletIbTable::parse(&ib)
        } else {
            None
        };
        Self { desc, ib: GpuBytes::from_vec(ib), vb: GpuBytes::from_vec(vb), stride, xform, v16_quant, meshlet }
    }

    pub fn from_runtime(rt: &D3D12XRuntime, desc: GeomDescSnapshot) -> Self {
        // Low 15 bits hold byte stride (`0x8008` observed in static BuildBatched2X -> stride 8).
        let raw_stride = (desc.vertex_stride & 0x7FFF) as usize;
        let default_stride = match desc.vertex_format {
            6 => 12,
            10 | 11 | 13 | 16 => 8,
            _ => 12,
        };
        let stride = if raw_stride >= 4 { raw_stride } else { default_stride };

        // Index buffer: `idx_fmt == 53` may be a meshlet IB whose true size exceeds `index_count * 2`.
        let (ib, meshlet) = if desc.index_format == 53 && desc.index_buffer != 0 {
            if let Some(hdr12) = read_gpu_bytes_zc(rt, desc.index_buffer, 12) {
                if let Some(req) = MeshletIbTable::required_bytes_from_hdr12(&hdr12) {
                    if let Some(full) = read_gpu_bytes_zc(rt, desc.index_buffer, req) {
                        let table = MeshletIbTable::parse(&full);
                        if table.is_some() {
                            rehydrate_stats().meshlet_geoms.fetch_add(1, Ordering::Relaxed);
                        }
                        (full, table)
                    } else {
                        (GpuBytes::default(), None)
                    }
                } else {
                    let ib_bytes = (desc.index_count as usize).saturating_mul(2).min(64 << 20);
                    let raw = if ib_bytes > 0 {
                        read_gpu_bytes_zc(rt, desc.index_buffer, ib_bytes).unwrap_or_default()
                    } else {
                        GpuBytes::default()
                    };
                    (raw, None)
                }
            } else {
                (GpuBytes::default(), None)
            }
        } else {
            let ib_elem = match desc.index_format {
                0 => 0usize,
                57 => 2usize,
                39 | 42 => 4usize,
                _ => 2usize,
            };
            let ib_bytes = (desc.index_count as usize).saturating_mul(ib_elem).min(64 << 20);
            let raw = if ib_bytes > 0 && desc.index_buffer != 0 {
                read_gpu_bytes_zc(rt, desc.index_buffer, ib_bytes).unwrap_or_default()
            } else {
                GpuBytes::default()
            };
            (raw, None)
        };

        let vb_bytes = (desc.vertex_count as usize).saturating_mul(stride).min(128 << 20);
        let vb = if vb_bytes > 0 && desc.vertex_buffer != 0 {
            read_gpu_bytes_zc(rt, desc.vertex_buffer, vb_bytes).unwrap_or_default()
        } else {
            GpuBytes::default()
        };

        // Read the 36-byte quantization header `[vb - 0x24 .. vb)` for `vtx_fmt == 16`.
        let v16_quant = if desc.vertex_format == 16 && desc.vertex_buffer >= 0x24 {
            let hdr = read_gpu_bytes_zc(rt, desc.vertex_buffer - 0x24, 36)
                .and_then(|b| V16QuantHeader::parse_prefix36(&b));
            if hdr.is_some() {
                rehydrate_stats().v16_hdr_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                rehydrate_stats().v16_fallbacks.fetch_add(1, Ordering::Relaxed);
            }
            hdr
        } else {
            None
        };

        let xform = if desc.transform_3x4 != 0 && desc.transform_3x4 != u64::MAX {
            read_gpu_bytes_zc(rt, desc.transform_3x4, 48).map(|b| {
                let mut m = [0.0f32; 12];
                for (k, slot) in m.iter_mut().enumerate() {
                    *slot = read_f32(&b, k * 4);
                }
                m
            })
        } else {
            None
        };

        Self { desc, ib, vb, stride, xform, v16_quant, meshlet }
    }

    #[inline]
    pub fn prim_count(&self) -> u32 {
        if let Some(m) = &self.meshlet {
            return m.total_tris;
        }
        if self.desc.index_format != 0 {
            self.desc.index_count / 3
        } else {
            self.desc.vertex_count / 3
        }
    }

    #[inline]
    pub fn tri_indices(&self, prim: u32) -> Option<[u32; 3]> {
        if let Some(m) = &self.meshlet {
            return m.tri_indices(&self.ib, prim);
        }
        let p = prim as usize;
        match self.desc.index_format {
            0 => {
                let base = p.checked_mul(3)?;
                if base + 2 < self.desc.vertex_count as usize {
                    Some([base as u32, (base + 1) as u32, (base + 2) as u32])
                } else {
                    None
                }
            }
            53 | 57 => {
                let off = p.checked_mul(6)?;
                if off + 6 <= self.ib.len() {
                    Some([
                        read_u16(&self.ib, off) as u32,
                        read_u16(&self.ib, off + 2) as u32,
                        read_u16(&self.ib, off + 4) as u32,
                    ])
                } else {
                    None
                }
            }
            39 | 42 => {
                let off = p.checked_mul(12)?;
                if off + 12 <= self.ib.len() {
                    Some([
                        read_u32(&self.ib, off),
                        read_u32(&self.ib, off + 4),
                        read_u32(&self.ib, off + 8),
                    ])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn vertex_pos(&self, idx: u32, vtx8_mode: Vtx8Mode, hdr_aabb: [f32; 6]) -> Option<[f32; 3]> {
        let off = (idx as usize).checked_mul(self.stride)?;
        let raw = match self.desc.vertex_format {
            6 => {
                if off + 12 > self.vb.len() {
                    return None;
                }
                [
                    read_f32(&self.vb, off),
                    read_f32(&self.vb, off + 4),
                    read_f32(&self.vb, off + 8),
                ]
            }
            10 => {
                if off + 8 > self.vb.len() {
                    return None;
                }
                Vtx8Mode::F16x4.decode(&self.vb[off..off + 8], hdr_aabb)
            }
            13 => {
                if off + 8 > self.vb.len() {
                    return None;
                }
                Vtx8Mode::I16x4Snorm.decode(&self.vb[off..off + 8], hdr_aabb)
            }
            16 => {
                if off + 8 > self.vb.len() {
                    return None;
                }
                if let Some(q) = self.v16_quant {
                    q.decode_vertex(&self.vb[off..off + 8])
                } else {
                    vtx8_mode.decode(&self.vb[off..off + 8], hdr_aabb)
                }
            }
            _ => {
                if off + 12 > self.vb.len() {
                    return None;
                }
                [
                    read_f32(&self.vb, off),
                    read_f32(&self.vb, off + 4),
                    read_f32(&self.vb, off + 8),
                ]
            }
        };
        let p = apply_xform(raw, self.xform);
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            Some(p)
        } else {
            None
        }
    }
}

/// Choose the best 8-byte fallback decoder for `vtx_fmt == 16` geometries that lack a `vb - 0x20`
/// quantization header (e.g. synthetic unit tests).
fn select_vtx8_mode(geoms: &[CachedGeom], leaves: &[(u32, u8, u32, u32)], hdr_aabb: [f32; 6]) -> (Vtx8Mode, f32) {
    let needs_fallback = geoms.iter().any(|g| g.desc.vertex_format == 16 && g.v16_quant.is_none());
    if !needs_fallback {
        return (Vtx8Mode::U24U24U16InAabb, 0.0);
    }
    let target = Aabb::from_slice(hdr_aabb);
    let exact_candidates = [
        Vtx8Mode::Signed22_22_20Fixed11,
        Vtx8Mode::Signed22_20_22Fixed11,
        Vtx8Mode::Signed20_22_22Fixed11,
        Vtx8Mode::Signed21_22_21Fixed11,
        Vtx8Mode::Signed21_21_22Fixed11,
        Vtx8Mode::Signed22_21_21Fixed11,
        Vtx8Mode::Signed21_21_21Fixed11,
        Vtx8Mode::I16x4Fixed11,
        Vtx8Mode::F16x4,
        Vtx8Mode::I16x4Snorm,
        Vtx8Mode::F32x2,
    ];
    let step = (leaves.len() / 512).max(1);
    let mut best_mode = Vtx8Mode::Signed21_22_21Fixed11;
    let mut best_err = f32::INFINITY;
    for mode in exact_candidates {
        let mut bb = Aabb::empty();
        for &(gidx, flags, p0, p1) in leaves.iter().step_by(step) {
            let Some(g) = geoms.get(gidx as usize) else { continue };
            if let Some(i0) = g.tri_indices(p0) {
                for v in i0 {
                    if let Some(pt) = g.vertex_pos(v, mode, hdr_aabb) {
                        bb.include_point(pt);
                    }
                }
            }
            if (flags & 0x80) != 0 && p1 != 0x00FF_FFFF {
                if let Some(i1) = g.tri_indices(p1) {
                    for v in i1 {
                        if let Some(pt) = g.vertex_pos(v, mode, hdr_aabb) {
                            bb.include_point(pt);
                        }
                    }
                }
            }
        }
        let err = bb.max_diff(target);
        if err < best_err {
            best_err = err;
            best_mode = mode;
        }
    }
    if best_err > 0.5 {
        for mode in [Vtx8Mode::U24U24U16InAabb, Vtx8Mode::U16x4UnormInAabb] {
            let mut bb = Aabb::empty();
            for &(gidx, _, p0, _) in leaves.iter().step_by(step) {
                let Some(g) = geoms.get(gidx as usize) else { continue };
                if let Some(i0) = g.tri_indices(p0) {
                    for v in i0 {
                        if let Some(pt) = g.vertex_pos(v, mode, hdr_aabb) {
                            bb.include_point(pt);
                        }
                    }
                }
            }
            let err = bb.max_diff(target);
            if err < best_err {
                best_err = err;
                best_mode = mode;
            }
        }
    }
    (best_mode, best_err)
}

/// Pair two triangles `(i0, a)` and `(i1, b)` sharing an edge into RDNA 2 quad vertices
/// `(v0, v1, v2, v3)` where subtype 0 is `(v0, v1, v2)` and subtype 1 is `(v1, v3, v2)`.
fn pack_tri_pair_opts(
    i0: [u32; 3],
    a: [[f32; 3]; 3],
    i1: [u32; 3],
    b: [[f32; 3]; 3],
    allow_pos_match: bool,
) -> Option<([[f32; 3]; 4], u32)> {
    let same_v = |u_idx: u32, u_pos: [f32; 3], v_idx: u32, v_pos: [f32; 3]| {
        u_idx == v_idx || (allow_pos_match && u_pos[0] == v_pos[0] && u_pos[1] == v_pos[1] && u_pos[2] == v_pos[2])
    };
    for k0 in 0..3 {
        let k1 = (k0 + 1) % 3;
        let k2 = (k0 + 2) % 3;
        for m0 in 0..3 {
            let m1 = (m0 + 1) % 3;
            let m2 = (m0 + 2) % 3;
            if same_v(i0[k1], a[k1], i1[m0], b[m0]) && same_v(i0[k2], a[k2], i1[m2], b[m2]) {
                return Some(([a[k0], a[k1], a[k2], b[m1]], 0x0000_0909));
            }
        }
    }
    None
}

fn pack_tri_pair(
    i0: [u32; 3],
    a: [[f32; 3]; 3],
    i1: [u32; 3],
    b: [[f32; 3]; 3],
) -> Option<([[f32; 3]; 4], u32)> {
    pack_tri_pair_opts(i0, a, i1, b, true)
}

/// Compute the byte offset of a node's parent pointer entry inside the AS buffer, matching
/// the exact RDNA shader arithmetic (`f54b0bce` `0440-044c`, `7d5f7297` `0808-0824`):
///   `v17 = (hdr[+0x34] >> 6).wrapping_sub(hdr[+0x38] >> 2)`
///   `parent_byte_off = ((node_ptr >> 3).wrapping_sub(v17)) << 2`
#[inline]
pub fn parent_pointer_byte_offset(node_ptr: u32, leaf_off: u32, parents_off: u32) -> usize {
    let v17 = (leaf_off >> 6).wrapping_sub(parents_off >> 2);
    (((node_ptr >> 3).wrapping_sub(v17)) << 2) as usize
}

/// Compute `hdr[+0x38]` (`parents_base_off`) so that `parent_pointer_byte_offset` maps
/// the first interior chunk at `int_off` to byte offset `0x40`.
#[inline]
pub fn compute_parents_base_off(leaf_off: u32, int_off: u32) -> u32 {
    let delta_chunks = (int_off >> 6).wrapping_sub(leaf_off >> 6);
    0x40u32.wrapping_sub(delta_chunks << 2)
}

// ---------------------------------------------------------------------------------------------
// Target 1: Level-by-level SoA interior unpacking & full-fidelity Rehydrate
// ---------------------------------------------------------------------------------------------

/// Attempt to parse the dehydrated level-band trailer ending at `total_bytes + 64` and unpack
/// every interior `Box32` / `Box16` node's 4 child pointers into a flat chunk-indexed vector
/// (`chunk_idx = (node_off - int_off) / 64`).
///
/// Trailer format (proven across all Run 1 `depth = 2..=9` streamed BLASes):
/// - `depth` at `[total_bytes + 0x3C .. total_bytes + 0x40)`.
/// - `2 * depth + 1` byte offsets relative to `int_off`, right-aligned immediately preceding `depth`
///   (occupying `[total_bytes + 64 - (2*depth + 2)*4 .. total_bytes + 60)`; for `depth >= 8` the
///   leading offsets sit in `[root_end .. total_bytes)` right before `total_bytes`).
/// - For each level `l in 0..depth`:
///   - Box32 band: `[int_off + offs[2*l] .. int_off + offs[2*l + 1])` (`N = size / 128` nodes)
///   - Box16 band: `[int_off + offs[2*l + 1] .. int_off + offs[2*l + 2])` (`N = size / 64` nodes)
///   - Inside each non-empty band of `N` nodes: chunked in blocks of up to 64 nodes at stride
///     `64 * node_sz` (`0x2000` for Box32, `0x1000` for Box16); each chunk of `m` nodes starts
///     with `m` header dwords (child count `1..=4` in bits `[31:24]`, optional metadata in `[23:0]`)
///     followed tightly by `sum(count_i)` child `node_ptr` dwords (m6 p3m16).
fn unpack_soa_interior_bands(
    buf: &[u8],
    trailer_tail: &[u8],
    leaf_off: usize,
    int_off: usize,
    total_bytes: usize,
    root_off: usize,
) -> Result<Vec<[u32; 4]>, &'static str> {
    if trailer_tail.len() < 64 {
        return Err("trailer-short");
    }
    if int_off >= total_bytes {
        return Err("int-ge-total");
    }
    let depth = read_u32(trailer_tail, 60) as usize;
    if depth == 0 {
        return Err("depth-0");
    }
    if depth > 31 {
        return Err("depth-gt-31");
    }
    let n_offs = 2 * depth + 1;
    let table_bytes = (n_offs + 1) * 4;
    let virtual_end = total_bytes + 64;
    if table_bytes > virtual_end {
        return Err("table-too-big");
    }
    let table_start = virtual_end - table_bytes;
    let read_virtual_u32 = |voff: usize| -> Option<u32> {
        if voff + 4 <= total_bytes {
            Some(read_u32(buf, voff))
        } else if voff >= total_bytes && voff + 4 <= virtual_end {
            Some(read_u32(trailer_tail, voff - total_bytes))
        } else {
            None
        }
    };

    let mut offs = Vec::with_capacity(n_offs);
    for k in 0..n_offs {
        offs.push(read_virtual_u32(table_start + k * 4).ok_or("virt-oob")? as usize);
    }
    if offs[0] != 0 {
        return Err("offs0-nonzero");
    }
    for k in 1..n_offs {
        if offs[k] < offs[k - 1] {
            return Err("non-monotonic");
        }
    }
    let last_end = int_off.checked_add(*offs.last().ok_or("no-last")?).ok_or("last-ovf")?;
    if last_end > total_bytes {
        return Err("last-end-gt-total");
    }
    if root_off < int_off || root_off >= last_end {
        return Err("root-outside-bands");
    }
    // For deep trees (`depth >= 8`), the overflow prefix of the trailer must not overlap the bands.
    if table_start < last_end {
        return Err("table-overlaps-bands");
    }

    let num_int_chunks = (total_bytes - int_off) / 64;
    let mut unpacked = vec![[BVH_INVALID_NODE; 4]; num_int_chunks];

    const INT_CHUNK: usize = 64;
    for lvl in 0..depth {
        let bands = [
            (int_off + offs[2 * lvl], int_off + offs[2 * lvl + 1], 128usize),
            (int_off + offs[2 * lvl + 1], int_off + offs[2 * lvl + 2], 64usize),
        ];
        for (s, e, node_sz) in bands {
            if s == e {
                continue;
            }
            if (e - s) % node_sz != 0 || e > total_bytes {
                return Err("band-unaligned");
            }
            let n = (e - s) / node_sz;
            let n_chunks = n.div_ceil(INT_CHUNK);
            for c_idx in 0..n_chunks {
                let m = (n - c_idx * INT_CHUNK).min(INT_CHUNK);
                let cs = s + c_idx * INT_CHUNK * node_sz;
                let ce = cs + m * node_sz;
                if cs + m * 4 > ce {
                    return Err("band-hdr-ovf");
                }
                let mut counts = Vec::with_capacity(m);
                let mut total_children = 0usize;
                for i in 0..m {
                    let hdr = read_u32(buf, cs + i * 4);
                    let c = (hdr >> 24) as usize;
                    if !(1..=4).contains(&c) {
                        return Err("bad-node-hdr");
                    }
                    counts.push(c);
                    total_children += c;
                }
                let mut cursor = cs + m * 4;
                if cursor + total_children * 4 > ce {
                    return Err("band-children-ovf");
                }
                for (i, c) in counts.into_iter().enumerate() {
                    let mut ch = [BVH_INVALID_NODE; 4];
                    for slot in ch.iter_mut().take(c) {
                        let ptr = read_u32(buf, cursor);
                        cursor += 4;
                        if ptr != 0 && ptr != BVH_INVALID_NODE {
                            let ct = ptr & 7;
                            let coff = ((ptr >> 3) as usize) << 6;
                            let valid = (ct < 4 && coff >= leaf_off && coff + 64 <= int_off)
                                || ((ct == 4 || ct == 5)
                                    && coff >= int_off
                                    && coff + (if ct == 5 { 128 } else { 64 }) <= total_bytes);
                            if !valid {
                                return Err("bad-child-ptr");
                            }
                        }
                        *slot = ptr;
                    }
                    let node_off = cs + i * node_sz;
                    unpacked[(node_off - int_off) / 64] = ch;
                }
            }
        }
    }

    Ok(unpacked)
}

/// Core bounds-checked in-place BLAS rehydrator operating strictly on `buf[0..total_bytes]`.
/// Wrapper kept for existing tests (no separate trailer slice).
pub fn rehydrate_blas_slice(buf: &mut [u8], geoms: &[CachedGeom]) -> Result<RehydrateOutcome, &'static str> {
    rehydrate_blas_slice_with_trailer(buf, None, geoms)
}

/// Full-fidelity bounds-checked in-place BLAS rehydrator with optional 64-byte level-band trailer
/// slice read from `[total_bytes .. total_bytes + 64)`. Only `buf[0..total_bytes]` is mutated.
pub fn rehydrate_blas_slice_with_trailer(
    buf: &mut [u8],
    trailer_tail: Option<&[u8]>,
    geoms: &[CachedGeom],
) -> Result<RehydrateOutcome, &'static str> {
    rehydrate_blas_slice_with_trailer_opts(buf, trailer_tail, geoms, false)
}

pub fn rehydrate_blas_slice_with_trailer_opts(
    buf: &mut [u8],
    trailer_tail: Option<&[u8]>,
    geoms: &[CachedGeom],
    skip_sw_tree: bool,
) -> Result<RehydrateOutcome, &'static str> {
    if buf.len() < 128 {
        return Err("buffer-too-small");
    }
    let magic = read_u32(buf, 0x00);
    if magic != DEHYDRATED_BLAS_MAGIC {
        return Err("unknown-magic");
    }
    let total_chunks = read_u32(buf, 0x04) as usize;
    let total_bytes = total_chunks.checked_mul(64).ok_or("size-overflow")?;
    if total_bytes < 128 || total_bytes > buf.len() {
        return Err("total-bytes-out-of-range");
    }
    let nleaf = read_u32(buf, 0x0C) as usize;
    let hdr_aabb = [
        read_f32(buf, 0x10),
        read_f32(buf, 0x14),
        read_f32(buf, 0x18),
        read_f32(buf, 0x1C),
        read_f32(buf, 0x20),
        read_f32(buf, 0x24),
    ];
    let int_off = read_u32(buf, 0x28) as usize;
    let root_ptr = read_u32(buf, 0x30);
    let leaf_off = read_u32(buf, 0x34) as usize;
    let parents_off = read_u32(buf, 0x38);

    if leaf_off < 0x40 || leaf_off > int_off || int_off > total_bytes || (leaf_off & 63) != 0 || (int_off & 63) != 0 {
        return Err("invalid-section-offsets");
    }
    let leaf_bytes = nleaf.checked_mul(64).ok_or("nleaf-overflow")?;
    if leaf_off + leaf_bytes > int_off {
        return Err("leaves-exceed-int-off");
    }
    if root_ptr == 0 || root_ptr == BVH_INVALID_NODE {
        return Err("empty-root");
    }
    let root_type = root_ptr & 7;
    let root_off = ((root_ptr >> 3) as usize) << 6;
    let root_size = if root_type == 5 { 128 } else { 64 };
    if root_off + root_size > total_bytes {
        return Err("root-out-of-range");
    }

    // Idempotency guard: dehydrated interior nodes carry child count `1..=5` in bits `[31:24]`
    // (with optional metadata in `[23:0]`), which would decode to a byte offset >= 128 MiB >>
    // `total_bytes`, whereas hydrated child pointers sit inside `[0 .. total_bytes)` or equal
    // `BVH_INVALID_NODE` (`0xFFFF_FFFF`). Hydrated single-leaf roots have `hdr[+0x3C] == 0` and
    // `leaf[+0x3C] & 0xFF == 0x09`.
    if root_type == 4 || root_type == 5 {
        let rw0 = read_u32(buf, root_off);
        let is_hydrated_child =
            rw0 == BVH_INVALID_NODE || (rw0 != 0 && (((rw0 >> 3) as usize) << 6) < total_bytes);
        if read_u32(buf, 0x3C) == 0 && is_hydrated_child {
            return Ok(RehydrateOutcome {
                total_bytes,
                leaf_count: nleaf as u32,
                root_ptr,
                already_hydrated: true,
                decode_mode: "already-hydrated",
                hdr_aabb,
                computed_aabb: hdr_aabb,
                ..Default::default()
            });
        }
    } else if root_type < 4 && read_u32(buf, 0x3C) == 0 && (read_u32(buf, root_off + 0x3C) & 0xFF) == 0x09 {
        return Ok(RehydrateOutcome {
            total_bytes,
            leaf_count: nleaf as u32,
            root_ptr,
            already_hydrated: true,
            decode_mode: "already-hydrated",
            hdr_aabb,
            computed_aabb: hdr_aabb,
            ..Default::default()
        });
    }

    // 1. Parse SoA leaf metadata table before overwriting `[leaf_off .. leaf_off + nleaf * 64)`.
    // Leaves are packed in chunks of up to 2048 leaves at destination stride `2048 * 64 = 0x20000`
    // (m6 p3m16); each chunk of `m` leaves lays out `gidx[3*m] | flags[m] | prim0[3*m] | prim1[3*m]`.
    const LEAF_CHUNK: usize = 2048;
    const LEAF_CHUNK_BYTES: usize = LEAF_CHUNK * 64;
    let mut leaves_meta = Vec::with_capacity(nleaf);
    if nleaf > 0 {
        let n_chunks = nleaf.div_ceil(LEAF_CHUNK);
        for c_idx in 0..n_chunks {
            let m = (nleaf - c_idx * LEAF_CHUNK).min(LEAF_CHUNK);
            let chunk_base = leaf_off + c_idx * LEAF_CHUNK_BYTES;
            let soa_bytes = m.checked_mul(10).ok_or("soa-overflow")?;
            if chunk_base + soa_bytes > int_off {
                return Err("soa-exceeds-int-off");
            }
            let flags_base = chunk_base + 3 * m;
            let prim0_base = chunk_base + 4 * m;
            let prim1_base = chunk_base + 7 * m;
            for i in 0..m {
                let gidx = read_u24_le(buf, chunk_base + 3 * i);
                let lflags = buf[flags_base + i];
                let p0 = read_u24_le(buf, prim0_base + 3 * i);
                let p1 = read_u24_le(buf, prim1_base + 3 * i);
                leaves_meta.push((gidx, lflags, p0, p1));
            }
        }
    }

    // 2. Unpack level-by-level SoA interior bands BEFORE mutating interior memory (skipped in
    // HW-RT-only mode where no shader traverses Box16/Box32 interior nodes).
    let (unpacked_soa, soa_reject_reason) = if skip_sw_tree {
        (None, "hw-rt-skip")
    } else if root_type == 4 || root_type == 5 {
        match trailer_tail {
            Some(tt) => match unpack_soa_interior_bands(buf, tt, leaf_off, int_off, total_bytes, root_off) {
                Ok(u) => (Some(u), ""),
                Err(r) => (None, r),
            },
            None => (None, "no-trailer"),
        }
    } else {
        (None, "leaf-root")
    };
    let soa_unpacked = unpacked_soa.is_some();

    // 3. Auto-select fallback 8-byte decoder only if a `vtx_fmt=16` geometry lacks `vb - 0x20` header.
    let (vtx8_mode, aabb_sample_err) = select_vtx8_mode(geoms, &leaves_meta, hdr_aabb);
    let mode_name = if geoms.iter().any(|g| g.desc.vertex_format == 16 && g.v16_quant.is_some()) {
        "u24_u24_u16_hdr"
    } else if geoms.iter().any(|g| g.desc.vertex_format == 16) {
        vtx8_mode.name()
    } else {
        "f32x3"
    };

    // 4. Expand all `nleaf` 64-byte Triangle leaf nodes and compute their exact AABBs.
    let mut leaf_aabbs = vec![Aabb::empty(); nleaf];
    let mut paired_leaves = 0u32;
    let mut want_paired_leaves = 0u32;
    let mut zero_fallback_leaves = 0u32;
    let mut total_aabb = Aabb::empty();

    for (i, &(gidx, lflags, p0, p1)) in leaves_meta.iter().enumerate() {
        let dst = leaf_off + i * 64;
        let want_tri1 = (lflags & 0x80) != 0 && p1 != 0x00FF_FFFF;
        if want_tri1 {
            want_paired_leaves += 1;
        }
        let is_opaque = (lflags & 0x01) != 0;

        let mut verts = [[0.0f32; 3]; 4];
        let mut actual_tri1 = false;
        let mut tri_id = 0x0000_0909u32;
        let mut bb = Aabb::empty();
        let mut decoded_ok = false;

        if let Some(g) = geoms.get(gidx as usize) {
            if let Some(i0) = g.tri_indices(p0) {
                if let (Some(a0), Some(a1), Some(a2)) = (
                    g.vertex_pos(i0[0], vtx8_mode, hdr_aabb),
                    g.vertex_pos(i0[1], vtx8_mode, hdr_aabb),
                    g.vertex_pos(i0[2], vtx8_mode, hdr_aabb),
                ) {
                    decoded_ok = true;
                    let a = [a0, a1, a2];
                    if want_tri1 {
                        if let Some(i1) = g.tri_indices(p1) {
                            if let (Some(b0), Some(b1), Some(b2)) = (
                                g.vertex_pos(i1[0], vtx8_mode, hdr_aabb),
                                g.vertex_pos(i1[1], vtx8_mode, hdr_aabb),
                                g.vertex_pos(i1[2], vtx8_mode, hdr_aabb),
                            ) {
                                if let Some((packed, tid)) = pack_tri_pair(i0, a, i1, [b0, b1, b2]) {
                                    verts = packed;
                                    tri_id = tid;
                                    actual_tri1 = true;
                                    paired_leaves += 1;
                                }
                            }
                        }
                    }
                    if !actual_tri1 {
                        verts = [a0, a1, a2, a2];
                    }
                    bb.include_point(verts[0]);
                    bb.include_point(verts[1]);
                    bb.include_point(verts[2]);
                    if actual_tri1 {
                        bb.include_point(verts[3]);
                    }
                }
            }
        }
        if !decoded_ok {
            zero_fallback_leaves += 1;
        }
        leaf_aabbs[i] = bb;
        total_aabb.union(bb);

        for (vi, v) in verts.iter().enumerate() {
            write_f32(buf, dst + vi * 12, v[0]);
            write_f32(buf, dst + vi * 12 + 4, v[1]);
            write_f32(buf, dst + vi * 12 + 8, v[2]);
        }
        let meta30 = (gidx << 8) | (if actual_tri1 { 0x80 } else { 0 }) | (if is_opaque { 1 } else { 0 });
        write_u32(buf, dst + 0x30, meta30);
        write_u32(buf, dst + 0x34, p0);
        write_u32(buf, dst + 0x38, if actual_tri1 { p1 } else { BVH_INVALID_NODE });
        write_u32(buf, dst + 0x3C, tri_id);
    }

    let mut box16_count = 0u32;
    let mut box32_count = 0u32;
    if skip_sw_tree {
        // HW-RT-only mode: mark root child 0 with `BVH_INVALID_NODE` so the idempotency guard
        // recognizes this BLAS as already hydrated on any subsequent call, skipping interior DFS.
        if (root_type == 4 || root_type == 5) && root_off + 4 <= total_bytes {
            write_u32(buf, root_off, BVH_INVALID_NODE);
        }
    } else {
    // 5. Clear parent pointer table `[0x40 .. leaf_off)` to `0xFFFF_FFFF` (root sentinel).
    buf[0x40..leaf_off].fill(0xFF);

    // 6. Hydrate all reachable interior Box16/Box32 nodes bottom-up via iterative post-order DFS.
    let num_int_chunks = (total_bytes - int_off) / 64;
    let mut node_aabbs = vec![Aabb::empty(); num_int_chunks];
    let mut visited = vec![0u8; num_int_chunks];

    if root_type == 4 || root_type == 5 {
        let mut stack: Vec<(u32, bool)> = Vec::with_capacity(128);
        stack.push((root_ptr, false));

        while let Some((nptr, children_done)) = stack.pop() {
            let ntype = nptr & 7;
            if ntype != 4 && ntype != 5 {
                continue;
            }
            let noff = ((nptr >> 3) as usize) << 6;
            let nsize = if ntype == 5 { 128 } else { 64 };
            if noff < int_off || noff + nsize > total_bytes {
                continue;
            }
            let chunk_idx = (noff - int_off) / 64;
            let raw_children = if let Some(ref table) = unpacked_soa {
                table[chunk_idx]
            } else {
                [
                    read_u32(buf, noff + 4),
                    read_u32(buf, noff + 8),
                    read_u32(buf, noff + 12),
                    read_u32(buf, noff + 16),
                ]
            };

            if !children_done {
                if visited[chunk_idx] != 0 {
                    continue;
                }
                visited[chunk_idx] = 1;
                stack.push((nptr, true));
                for &c in &raw_children {
                    let ct = c & 7;
                    if c != 0 && c != BVH_INVALID_NODE && (ct == 4 || ct == 5) {
                        let coff = ((c >> 3) as usize) << 6;
                        let csize = if ct == 5 { 128 } else { 64 };
                        if coff >= int_off && coff + csize <= total_bytes {
                            let cidx = (coff - int_off) / 64;
                            if visited[cidx] == 0 {
                                stack.push((c, false));
                            }
                        }
                    }
                }
            } else {
                let mut children = [BVH_INVALID_NODE; 4];
                let mut child_bbs = [Aabb::empty(); 4];
                let mut my_bb = Aabb::empty();

                for (k, &c) in raw_children.iter().enumerate() {
                    if c == 0 || c == BVH_INVALID_NODE {
                        continue;
                    }
                    let ct = c & 7;
                    let coff = ((c >> 3) as usize) << 6;
                    let cb = if ct < 4 {
                        if coff >= leaf_off && coff + 64 <= int_off {
                            let li = (coff - leaf_off) / 64;
                            if li < nleaf { leaf_aabbs[li] } else { Aabb::empty() }
                        } else {
                            Aabb::empty()
                        }
                    } else if (ct == 4 || ct == 5)
                        && coff >= int_off
                        && coff + (if ct == 5 { 128 } else { 64 }) <= total_bytes
                    {
                        let poff = parent_pointer_byte_offset(c, leaf_off as u32, parents_off);
                        if poff >= 0x40 && poff + 4 <= leaf_off {
                            write_u32(buf, poff, nptr);
                        }
                        node_aabbs[(coff - int_off) / 64]
                    } else {
                        Aabb::empty()
                    };
                    if cb.is_valid() {
                        children[k] = c;
                        child_bbs[k] = cb;
                        my_bb.union(cb);
                    }
                }

                // Write hydrated Box16 (64 B) or Box32 (128 B) in place.
                for k in 0..4 {
                    write_u32(buf, noff + k * 4, children[k]);
                }
                if ntype == 4 {
                    box16_count += 1;
                    write_box16_aabbs(buf, noff, &child_bbs);
                } else {
                    box32_count += 1;
                    write_box32_aabbs(buf, noff, &child_bbs);
                }

                node_aabbs[chunk_idx] = my_bb;
                visited[chunk_idx] = 2;
            }
        }
    }
    } // !skip_sw_tree

    // 7. Conservatively update header AABB if decoded triangles exceed it (or header was invalid),
    // and clear `hdr[+0x3C] = 0` (unscaled object-space coordinates, zero OBB rotation).
    if total_aabb.is_valid() {
        let mut merged = Aabb::from_slice(hdr_aabb);
        if !merged.is_valid() {
            merged = total_aabb;
        } else {
            merged.union(total_aabb);
        }
        let s = merged.to_slice();
        for (k, &v) in s.iter().enumerate() {
            write_f32(buf, 0x10 + k * 4, v);
        }
    }
    write_u32(buf, 0x3C, 0);

    let computed_slice = if total_aabb.is_valid() { total_aabb.to_slice() } else { hdr_aabb };
    let final_err = if total_aabb.is_valid() {
        total_aabb.max_diff(Aabb::from_slice(hdr_aabb))
    } else {
        aabb_sample_err
    };

    Ok(RehydrateOutcome {
        total_bytes,
        leaf_count: nleaf as u32,
        paired_leaves,
        want_paired_leaves,
        zero_fallback_leaves,
        interior_box16: box16_count,
        interior_box32: box32_count,
        root_ptr,
        already_hydrated: false,
        soa_unpacked,
        soa_reject_reason,
        decode_mode: mode_name,
        aabb_max_err: final_err,
        hdr_aabb,
        computed_aabb: computed_slice,
    })
}

#[inline]
fn write_box16_aabbs(buf: &mut [u8], noff: usize, child_bbs: &[Aabb; 4]) {
    for (k, &cb) in child_bbs.iter().enumerate() {
        let boff = noff + 16 + k * 12;
        if cb.is_valid() {
            write_u16(buf, boff, f32_to_f16_floor(cb.min[0]));
            write_u16(buf, boff + 2, f32_to_f16_floor(cb.min[1]));
            write_u16(buf, boff + 4, f32_to_f16_floor(cb.min[2]));
            write_u16(buf, boff + 6, f32_to_f16_ceil(cb.max[0]));
            write_u16(buf, boff + 8, f32_to_f16_ceil(cb.max[1]));
            write_u16(buf, boff + 10, f32_to_f16_ceil(cb.max[2]));
        } else {
            write_u16(buf, boff, 0x7C00);
            write_u16(buf, boff + 2, 0x7C00);
            write_u16(buf, boff + 4, 0x7C00);
            write_u16(buf, boff + 6, 0xFC00);
            write_u16(buf, boff + 8, 0xFC00);
            write_u16(buf, boff + 10, 0xFC00);
        }
    }
}

#[inline]
fn write_box32_aabbs(buf: &mut [u8], noff: usize, child_bbs: &[Aabb; 4]) {
    for (k, &cb) in child_bbs.iter().enumerate() {
        let boff = noff + 16 + k * 24;
        if cb.is_valid() {
            write_f32(buf, boff, cb.min[0]);
            write_f32(buf, boff + 4, cb.min[1]);
            write_f32(buf, boff + 8, cb.min[2]);
            write_f32(buf, boff + 12, cb.max[0]);
            write_f32(buf, boff + 16, cb.max[1]);
            write_f32(buf, boff + 20, cb.max[2]);
        } else {
            write_f32(buf, boff, f32::INFINITY);
            write_f32(buf, boff + 4, f32::INFINITY);
            write_f32(buf, boff + 8, f32::INFINITY);
            write_f32(buf, boff + 12, f32::NEG_INFINITY);
            write_f32(buf, boff + 16, f32::NEG_INFINITY);
            write_f32(buf, boff + 20, f32::NEG_INFINITY);
        }
    }
    buf[noff + 112..noff + 128].fill(0);
}

// ---------------------------------------------------------------------------------------------
// Target 2: Fast flat-memory 4-way BVH4 Box32 builder (shared by BLAS & TLAS)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BuildPrim {
    aabb: Aabb,
    centroid: [f32; 3],
    /// Leaf index in the caller's leaf/instance array (`0..n`).
    leaf_idx: u32,
}

#[derive(Clone, Copy)]
struct BuiltBox32 {
    /// Positive encoded slot: if `is_leaf[k]`, holds `leaf_idx`; else holds child `Box32` node index.
    child_ref: [u32; 4],
    is_leaf: [bool; 4],
    child_bb: [Aabb; 4],
    count: u8,
    parent_node: u32, // `u32::MAX` for root
}

const SAH_BINS: usize = 8;

/// Partition `indices[start..end)` into two non-empty ranges `[start..mid)` and `[mid..end)`.
/// When `fast_split` is true (dynamic `ALLOW_UPDATE` / `PREFER_FAST_BUILD` BLASes) or `count <= 32`,
/// splits by centroid midpoint on the longest centroid axis; otherwise runs 8-bin SAH.
/// Guarantees `start < mid && mid < end` whenever `end - start >= 2`.
fn partition_sah(prims: &[BuildPrim], indices: &mut [u32], start: usize, end: usize, fast_split: bool) -> usize {
    let count = end - start;
    debug_assert!(count >= 2);
    if count <= 2 {
        return start + 1;
    }

    // Compute centroid bounds.
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for &idx in &indices[start..end] {
        let c = prims[idx as usize].centroid;
        for a in 0..3 {
            if c[a] < cmin[a] {
                cmin[a] = c[a];
            }
            if c[a] > cmax[a] {
                cmax[a] = c[a];
            }
        }
    }
    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let mut axis = 0usize;
    if ext[1] > ext[axis] {
        axis = 1;
    }
    if ext[2] > ext[axis] {
        axis = 2;
    }
    if !(ext[axis] > 1e-7) || !ext[axis].is_finite() {
        return start + count / 2;
    }

    // Fast path for dynamic/fast-build BLASes or tiny partitions (<= 8): split by centroid
    // midpoint on the longest axis; keep 8-bin SAH for static BLAS & TLAS nodes above 8.
    if fast_split || count <= 8 {
        let mid_val = 0.5 * (cmin[axis] + cmax[axis]);
        let mut i = start;
        let mut j = end;
        while i < j {
            if prims[indices[i] as usize].centroid[axis] < mid_val {
                i += 1;
            } else {
                j -= 1;
                indices.swap(i, j);
            }
        }
        return if i > start && i < end { i } else { start + count / 2 };
    }

    // 8-bin SAH along the longest centroid axis.
    let mut bin_bb = [Aabb::empty(); SAH_BINS];
    let mut bin_cnt = [0u32; SAH_BINS];
    let scale = (SAH_BINS as f32) / ext[axis];
    let origin = cmin[axis];

    for &idx in &indices[start..end] {
        let p = &prims[idx as usize];
        let b = (((p.centroid[axis] - origin) * scale) as usize).min(SAH_BINS - 1);
        bin_bb[b].union(p.aabb);
        bin_cnt[b] += 1;
    }

    let mut left_area = [0.0f32; SAH_BINS - 1];
    let mut left_cnt = [0u32; SAH_BINS - 1];
    let mut acc_bb = Aabb::empty();
    let mut acc_n = 0u32;
    for b in 0..(SAH_BINS - 1) {
        acc_bb.union(bin_bb[b]);
        acc_n += bin_cnt[b];
        left_area[b] = acc_bb.half_area();
        left_cnt[b] = acc_n;
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split = SAH_BINS / 2;
    acc_bb = Aabb::empty();
    acc_n = 0;
    for b in (1..SAH_BINS).rev() {
        acc_bb.union(bin_bb[b]);
        acc_n += bin_cnt[b];
        let ln = left_cnt[b - 1];
        if ln > 0 && acc_n > 0 {
            let cost = left_area[b - 1] * (ln as f32) + acc_bb.half_area() * (acc_n as f32);
            if cost < best_cost {
                best_cost = cost;
                best_split = b;
            }
        }
    }

    let mut i = start;
    let mut j = end;
    while i < j {
        let p = &prims[indices[i] as usize];
        let b = (((p.centroid[axis] - origin) * scale) as usize).min(SAH_BINS - 1);
        if b < best_split {
            i += 1;
        } else {
            j -= 1;
            indices.swap(i, j);
        }
    }
    if i > start && i < end {
        i
    } else {
        start + count / 2
    }
}

/// Build a flat 4-way BVH4 `Box32` tree over `prims` (`prims.len() >= 1`).
/// Returns `(nodes, root_aabb, leaf_parent_node_idx)`.
/// Guaranteed: `nodes[0]` is the root, every non-root `Box32` has `parent_node < nodes.len()`,
/// and `nodes.len() <= prims.len().max(1)` (typically `~0.35 * prims.len()`).
fn build_bvh4_tree(prims: &[BuildPrim]) -> (Vec<BuiltBox32>, Aabb, Vec<u32>) {
    let mut scratch = BvhBuildScratch::default();
    let root_aabb = build_bvh4_tree_scratch(prims, false, &mut scratch);
    (scratch.nodes, root_aabb, scratch.leaf_parent)
}

#[derive(Default)]
struct BvhBuildScratch {
    leaves: Vec<BlasLeaf>,
    prims: Vec<BuildPrim>,
    indices: Vec<u32>,
    nodes: Vec<BuiltBox32>,
    leaf_parent: Vec<u32>,
    leaf_aabbs: Vec<Aabb>,
    node_aabbs: Vec<Aabb>,
    stack: Vec<(u32, usize, usize)>,
    out_buf: Vec<u8>,
}

thread_local! {
    static BLAS_SCRATCH: RefCell<BvhBuildScratch> = RefCell::new(BvhBuildScratch::default());
}

fn build_bvh4_tree_scratch(prims: &[BuildPrim], fast_split: bool, s: &mut BvhBuildScratch) -> Aabb {
    let n = prims.len();
    debug_assert!(n >= 1);
    s.indices.clear();
    s.indices.extend(0..n as u32);
    s.nodes.clear();
    s.nodes.reserve((n / 2).max(2));
    s.leaf_parent.clear();
    s.leaf_parent.resize(n, u32::MAX);

    // Iterative top-down stack: `(node_idx, range_start, range_end)`
    s.nodes.push(BuiltBox32 {
        child_ref: [0; 4],
        is_leaf: [false; 4],
        child_bb: [Aabb::empty(); 4],
        count: 0,
        parent_node: u32::MAX,
    });
    s.stack.clear();
    s.stack.push((0, 0, n));

    while let Some((node_idx, start, end)) = s.stack.pop() {
        let count = end - start;
        if count <= 4 {
            let mut node = s.nodes[node_idx as usize];
            node.count = count as u8;
            for k in 0..count {
                let p = &prims[s.indices[start + k] as usize];
                node.child_ref[k] = p.leaf_idx;
                node.is_leaf[k] = true;
                node.child_bb[k] = p.aabb;
                s.leaf_parent[p.leaf_idx as usize] = node_idx;
            }
            s.nodes[node_idx as usize] = node;
            continue;
        }

        // Split `[start..end)` into up to 4 non-empty ranges by repeatedly splitting the largest.
        let mut ranges: [(usize, usize); 4] = [(start, end), (0, 0), (0, 0), (0, 0)];
        let mut nr = 1usize;
        while nr < 4 {
            let mut best_r = usize::MAX;
            let mut best_len = 1usize;
            for (ri, &(rs, re)) in ranges.iter().enumerate().take(nr) {
                let len = re - rs;
                if len > best_len {
                    best_len = len;
                    best_r = ri;
                }
            }
            if best_r == usize::MAX {
                break;
            }
            let (rs, re) = ranges[best_r];
            let mid = partition_sah(prims, &mut s.indices, rs, re, fast_split);
            ranges[best_r] = (rs, mid);
            ranges[nr] = (mid, re);
            nr += 1;
        }

        let mut child_ref = [0u32; 4];
        let mut is_leaf = [false; 4];
        let mut child_bb = [Aabb::empty(); 4];
        for k in 0..nr {
            let (rs, re) = ranges[k];
            if re - rs == 1 {
                let p = &prims[s.indices[rs] as usize];
                child_ref[k] = p.leaf_idx;
                is_leaf[k] = true;
                child_bb[k] = p.aabb;
                s.leaf_parent[p.leaf_idx as usize] = node_idx;
            } else {
                let c_idx = s.nodes.len() as u32;
                s.nodes.push(BuiltBox32 {
                    child_ref: [0; 4],
                    is_leaf: [false; 4],
                    child_bb: [Aabb::empty(); 4],
                    count: 0,
                    parent_node: node_idx,
                });
                child_ref[k] = c_idx;
                is_leaf[k] = false;
                s.stack.push((c_idx, rs, re));
            }
        }
        let node = &mut s.nodes[node_idx as usize];
        node.child_ref = child_ref;
        node.is_leaf = is_leaf;
        node.child_bb = child_bb;
        node.count = nr as u8;
    }

    // Bottom-up AABB propagation: because children are always pushed AFTER their parent,
    // reverse node order is guaranteed strict post-order!
    let nlen = s.nodes.len();
    s.node_aabbs.clear();
    s.node_aabbs.resize(nlen, Aabb::empty());
    for ni in (0..nlen).rev() {
        let cnt = s.nodes[ni].count as usize;
        let mut bb = Aabb::empty();
        for k in 0..cnt {
            if !s.nodes[ni].is_leaf[k] {
                let ci = s.nodes[ni].child_ref[k] as usize;
                s.nodes[ni].child_bb[k] = s.node_aabbs[ci];
            }
            bb.union(s.nodes[ni].child_bb[k]);
        }
        s.node_aabbs[ni] = bb;
    }

    s.node_aabbs[0]
}

/// Write a clean 64-byte empty AS header (`root_ptr = 0xFFFF_FFFF`).
pub fn build_empty_as_bytes() -> Vec<u8> {
    let mut buf = vec![0u8; 64];
    write_u32(&mut buf, 0x00, BUILT_AS_MAGIC);
    write_u32(&mut buf, 0x04, 1); // 1 * 64B chunk
    write_u32(&mut buf, 0x28, 0x40);
    write_u32(&mut buf, 0x30, BVH_INVALID_NODE);
    write_u32(&mut buf, 0x34, 0x40);
    write_u32(&mut buf, 0x38, 0x40);
    write_u32(&mut buf, 0x3C, 0);
    buf
}

// ---------------------------------------------------------------------------------------------
// Target 2 (B5): Real RDNA 2 BVH4 BLAS Builder
// ---------------------------------------------------------------------------------------------

struct BlasLeaf {
    verts: [[f32; 3]; 4],
    geom_idx: u32,
    prim0: u32,
    prim1: u32,
    has_tri1: bool,
    is_opaque: bool,
    tri_id: u32,
    aabb: Aabb,
}

/// Result metrics from building a BLAS into a byte buffer.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltBlasInfo {
    pub total_bytes: usize,
    pub aligned_bytes: u64,
    pub num_tris: u32,
    pub num_leaves: u32,
    pub paired_leaves: u32,
    pub num_box32: u32,
    pub leaf_off: u32,
    pub int_off: u32,
    pub parents_off: u32,
    pub root_ptr: u32,
    pub root_aabb: [f32; 6],
}

/// Build a complete, hardware-accurate RDNA 2 BVH4 `Box32` + `Triangle` BLAS from `geoms`.
/// Pure CPU function (no runtime state needed) for clean unit testing & live execution.
pub fn build_blas_bytes(geoms: &[CachedGeom]) -> (Vec<u8>, BuiltBlasInfo) {
    let mut s = BvhBuildScratch::default();
    let info = build_blas_into_scratch(geoms, false, false, &mut s);
    (s.out_buf, info)
}

/// Build a BLAS into `s.out_buf`, reusing all scratch vectors across builds on the same worker.
/// When `keep_degenerate` is true (dynamic/updatable BLAS), degenerate zero-area triangles are
/// retained as unpaired leaves with `Aabb::empty()` so subsequent refits update in O(N) without
/// triggering `nl0` or `wake` fallbacks.
fn build_blas_into_scratch(geoms: &[CachedGeom], fast_split: bool, keep_degenerate: bool, s: &mut BvhBuildScratch) -> BuiltBlasInfo {
    build_blas_into_scratch_opts(geoms, fast_split, keep_degenerate, false, s)
}

fn build_blas_into_scratch_opts(
    geoms: &[CachedGeom],
    fast_split: bool,
    keep_degenerate: bool,
    skip_sw_tree: bool,
    s: &mut BvhBuildScratch,
) -> BuiltBlasInfo {
    let est_tris: usize = geoms.iter().map(|g| g.prim_count() as usize).sum();
    s.leaves.clear();
    s.leaves.reserve(est_tris);
    let mut num_tris = 0u32;
    let mut paired_leaves = 0u32;
    let fallback_aabb = [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0];

    for (gi, g) in geoms.iter().enumerate() {
        if g.desc.geom_type != RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            continue;
        }
        let nprim = g.prim_count();
        if nprim == 0 || g.vb.is_empty() {
            continue;
        }
        let is_opaque = (g.desc.flags & 0x1) != 0;
        let mut p = 0u32;
        while p < nprim {
            let Some(i0) = g.tri_indices(p) else {
                p += 1;
                continue;
            };
            let (Some(a0), Some(a1), Some(a2)) = (
                g.vertex_pos(i0[0], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                g.vertex_pos(i0[1], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                g.vertex_pos(i0[2], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
            ) else {
                p += 1;
                continue;
            };
            let tri0_valid = a0 != a1 && a1 != a2 && a2 != a0;
            // Filter degenerate zero-area / identical-vertex triangles on static BLASes.
            // On dynamic BLASes (`keep_degenerate`), emit an unpaired empty-AABB leaf instead so
            // all-degenerate frame-0 builds and later waking triangles refit in O(N).
            if !tri0_valid {
                if !keep_degenerate {
                    p += 1;
                    continue;
                }
                s.leaves.push(BlasLeaf {
                    verts: [a0, a1, a2, a2],
                    geom_idx: gi as u32,
                    prim0: p,
                    prim1: BVH_INVALID_NODE,
                    has_tri1: false,
                    is_opaque,
                    tri_id: 0x0000_0909,
                    aabb: Aabb::empty(),
                });
                num_tris += 1;
                p += 1;
                continue;
            }

            // Try fast adjacent shared-edge triangle pairing (cuts leaf count & BVH size up to 2x!).
            let mut paired = false;
            if p + 1 < nprim {
                if let Some(i1) = g.tri_indices(p + 1) {
                    if let (Some(b0), Some(b1), Some(b2)) = (
                        g.vertex_pos(i1[0], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                        g.vertex_pos(i1[1], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                        g.vertex_pos(i1[2], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                    ) {
                        if b0 != b1 && b1 != b2 && b2 != b0 {
                            if let Some((verts, tri_id)) = pack_tri_pair_opts(i0, [a0, a1, a2], i1, [b0, b1, b2], false) {
                                let mut bb = Aabb::empty();
                                for v in &verts {
                                    bb.include_point(*v);
                                }
                                s.leaves.push(BlasLeaf {
                                    verts,
                                    geom_idx: gi as u32,
                                    prim0: p,
                                    prim1: p + 1,
                                    has_tri1: true,
                                    is_opaque,
                                    tri_id,
                                    aabb: bb,
                                });
                                num_tris += 2;
                                paired_leaves += 1;
                                p += 2;
                                paired = true;
                            }
                        }
                    }
                }
            }
            if !paired {
                let verts = [a0, a1, a2, a2];
                let mut bb = Aabb::empty();
                bb.include_point(a0);
                bb.include_point(a1);
                bb.include_point(a2);
                s.leaves.push(BlasLeaf {
                    verts,
                    geom_idx: gi as u32,
                    prim0: p,
                    prim1: BVH_INVALID_NODE,
                    has_tri1: false,
                    is_opaque,
                    tri_id: 0x0000_0909,
                    aabb: bb,
                });
                num_tris += 1;
                p += 1;
            }
        }
    }

    if s.leaves.is_empty() {
        s.out_buf = build_empty_as_bytes();
        return BuiltBlasInfo {
            total_bytes: 64,
            aligned_bytes: RAYTRACING_AS_BYTE_ALIGNMENT,
            root_ptr: BVH_INVALID_NODE,
            ..Default::default()
        };
    }

    let (root_aabb, nbox) = if skip_sw_tree {
        let mut ra = Aabb::empty();
        for l in &s.leaves {
            if l.aabb.is_valid() {
                ra.union(l.aabb);
            }
        }
        s.nodes.clear();
        (ra, 0usize)
    } else {
        s.prims.clear();
        s.prims.extend(s.leaves.iter().enumerate().map(|(i, l)| {
            let centroid = if l.aabb.is_valid() {
                l.aabb.centroid()
            } else if l.verts[0].iter().all(|v| v.is_finite()) {
                l.verts[0]
            } else {
                [0.0; 3]
            };
            BuildPrim {
                aabb: l.aabb,
                centroid,
                leaf_idx: i as u32,
            }
        }));
        let prims = std::mem::take(&mut s.prims);
        let ra = build_bvh4_tree_scratch(&prims, fast_split, s);
        s.prims = prims;
        (ra, s.nodes.len())
    };
    let nleaf = s.leaves.len();

    // Layout:
    //   [0x00 .. 0x40)      : 64B AS header
    //   [0x40 .. leaf_off)  : parent-pointer table (2 dwords per Box32 = 8 * nbox bytes)
    //   [leaf_off .. int_off): nleaf * 64B Triangle leaves (padded to 128B so Box32s are 128B-aligned!)
    //   [int_off .. total)  : nbox * 128B Box32 interior nodes (root is nodes[0] at int_off; empty when skip_sw_tree)
    let leaf_off = align_up(0x40 + nbox * 8, 64);
    let int_off = align_up(leaf_off + nleaf * 64, 128);
    let total_bytes = int_off + nbox * 128;
    let total_chunks = (total_bytes / 64) as u32;
    let parents_off = compute_parents_base_off(leaf_off as u32, int_off as u32);
    let box_ptr = |ni: usize| -> u32 { ((((int_off + ni * 128) >> 6) as u32) << 3) | 5 };
    let leaf_ptr = |li: usize| -> u32 { ((((leaf_off + li * 64) >> 6) as u32) << 3) | 0 };
    let root_ptr = if nbox > 0 { box_ptr(0) } else { leaf_ptr(0) };

    s.out_buf.clear();
    s.out_buf.resize(total_bytes, 0);
    let buf = &mut s.out_buf;

    // Header
    write_u32(buf, 0x00, BUILT_AS_MAGIC);
    write_u32(buf, 0x04, total_chunks);
    write_u32(buf, 0x0C, nleaf as u32);
    let ra = root_aabb.to_slice();
    for (k, &v) in ra.iter().enumerate() {
        write_f32(buf, 0x10 + k * 4, v);
    }
    write_u32(buf, 0x28, int_off as u32);
    write_u32(buf, 0x30, root_ptr);
    write_u32(buf, 0x34, leaf_off as u32);
    write_u32(buf, 0x38, parents_off);
    write_u32(buf, 0x3C, 0);

    // Parent table initialized to 0xFFFF_FFFF (root sentinel).
    buf[0x40..leaf_off].fill(0xFF);

    // Triangle leaves
    for (li, l) in s.leaves.iter().enumerate() {
        let dst = leaf_off + li * 64;
        for (vi, v) in l.verts.iter().enumerate() {
            write_f32(buf, dst + vi * 12, v[0]);
            write_f32(buf, dst + vi * 12 + 4, v[1]);
            write_f32(buf, dst + vi * 12 + 8, v[2]);
        }
        let meta30 = (l.geom_idx << 8)
            | (if l.has_tri1 { 0x80 } else { 0 })
            | (if l.is_opaque { 1 } else { 0 });
        write_u32(buf, dst + 0x30, meta30);
        write_u32(buf, dst + 0x34, l.prim0);
        write_u32(buf, dst + 0x38, l.prim1);
        write_u32(buf, dst + 0x3C, l.tri_id);
    }

    // Interior Box32 nodes + parent pointers
    for (ni, node) in s.nodes.iter().enumerate() {
        let noff = int_off + ni * 128;
        let my_ptr = box_ptr(ni);
        let mut children = [BVH_INVALID_NODE; 4];
        for k in 0..(node.count as usize) {
            children[k] = if node.is_leaf[k] {
                leaf_ptr(node.child_ref[k] as usize)
            } else {
                box_ptr(node.child_ref[k] as usize)
            };
        }
        for k in 0..4 {
            write_u32(buf, noff + k * 4, children[k]);
        }
        write_box32_aabbs(buf, noff, &node.child_bb);

        if node.parent_node != u32::MAX {
            let poff = parent_pointer_byte_offset(my_ptr, leaf_off as u32, parents_off);
            if poff >= 0x40 && poff + 4 <= leaf_off {
                write_u32(buf, poff, box_ptr(node.parent_node as usize));
            }
        }
    }

    let aligned_bytes = (total_bytes as u64).next_multiple_of(RAYTRACING_AS_BYTE_ALIGNMENT);
    BuiltBlasInfo {
        total_bytes,
        aligned_bytes,
        num_tris,
        num_leaves: nleaf as u32,
        paired_leaves,
        num_box32: nbox as u32,
        leaf_off: leaf_off as u32,
        int_off: int_off as u32,
        parents_off,
        root_ptr,
        root_aabb: ra,
    }
}

/// In-place `O(N)` AABB refit for an existing Hamlet-built (`BUILT_AS_MAGIC`) RDNA 2 BVH4 BLAS
/// when `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE` (`0x20`) is set.
///
/// Re-decodes every triangle leaf's vertex positions from `geoms`, preserves exact node/leaf
/// addresses and stackless parent pointers, and propagates tight `Box32` AABBs bottom-up in
/// a single reverse pass. Returns `None` if `buf` is not a compatible `BUILT_AS_MAGIC` BLAS,
/// if triangle counts changed (e.g. previously-unwritten frame-0 degenerate triangles became
/// active), or if any leaf cannot be cleanly updated — callers then fall back to
/// [`build_blas_bytes`].
pub fn refit_blas_bytes(buf: &mut [u8], geoms: &[CachedGeom]) -> Option<BuiltBlasInfo> {
    refit_blas_bytes_inner(buf, geoms).ok()
}

/// Returns `Ok(info)` on successful in-place refit, or `Err(reason_idx)` (`3..=7`) naming why
/// refit fell back: `3=nleaf0, 4=layout_or_geom, 5=pair, 6=wake_or_cnt, 7=box`.
fn refit_blas_bytes_inner(buf: &mut [u8], geoms: &[CachedGeom]) -> Result<BuiltBlasInfo, i32> {
    let mut leaf_aabbs = Vec::new();
    let mut node_aabbs = Vec::new();
    refit_blas_bytes_with_scratch(buf, geoms, &mut leaf_aabbs, &mut node_aabbs)
}

fn refit_blas_bytes_with_scratch(
    buf: &mut [u8],
    geoms: &[CachedGeom],
    leaf_aabbs: &mut Vec<Aabb>,
    node_aabbs: &mut Vec<Aabb>,
) -> Result<BuiltBlasInfo, i32> {
    if buf.len() < 64 || read_u32(buf, 0x00) != BUILT_AS_MAGIC {
        return Err(4);
    }
    let total_chunks = read_u32(buf, 0x04) as usize;
    let total_bytes = total_chunks.checked_mul(64).ok_or(4)?;
    if total_bytes < 64 || total_bytes > buf.len() {
        return Err(4);
    }
    let nleaf = read_u32(buf, 0x0C) as usize;
    if nleaf == 0 {
        return Err(3);
    }
    let int_off = read_u32(buf, 0x28) as usize;
    let root_ptr = read_u32(buf, 0x30);
    let leaf_off = read_u32(buf, 0x34) as usize;
    if leaf_off < 0x40
        || (leaf_off & 63) != 0
        || (int_off & 127) != 0
        || leaf_off.checked_add(nleaf.checked_mul(64).ok_or(4)?).ok_or(4)? > int_off
        || int_off > total_bytes
        || (total_bytes - int_off) % 128 != 0
    {
        return Err(4);
    }
    let nbox = (total_bytes - int_off) / 128;
    let expected_root_ptr = if nbox > 0 {
        ((((int_off) >> 6) as u32) << 3) | 5
    } else {
        (((leaf_off) >> 6) as u32) << 3
    };
    if root_ptr != expected_root_ptr {
        return Err(4);
    }

    // Build per-geometry primitive base offsets so if the source BLAS dropped permanent
    // degenerate padding triangles (`num_tris < expected_prims`), we can verify in O(N) that
    // every dropped primitive is STILL degenerate — refitting permanent-degenerate meshes
    // cleanly while still falling back once whenever a previously-degenerate triangle wakes up.
    let mut geom_base = Vec::with_capacity(geoms.len());
    let mut expected_prims = 0usize;
    for g in geoms {
        geom_base.push(expected_prims);
        if g.desc.geom_type == RAYTRACING_GEOMETRY_TYPE_TRIANGLES && !g.vb.is_empty() {
            expected_prims = expected_prims.checked_add(g.prim_count() as usize).ok_or(4)?;
        }
    }
    if expected_prims == 0 {
        return Err(4);
    }

    let fallback_aabb = [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0];
    leaf_aabbs.clear();
    leaf_aabbs.resize(nleaf, Aabb::empty());
    let mut num_tris = 0u32;
    let mut paired_leaves = 0u32;

    // Track visited primitives only when we may need to inspect dropped degenerate triangles.
    let mut visited_prims: Option<Vec<u8>> = None;
    let maybe_mark = |vp: &mut Option<Vec<u8>>, gidx: usize, prim: u32| {
        if let Some(v) = vp.as_mut() {
            if let Some(slot) = v.get_mut(geom_base[gidx] + prim as usize) {
                *slot = 1;
            }
        }
    };
    if nleaf.saturating_mul(2) < expected_prims {
        visited_prims = Some(vec![0u8; expected_prims]);
    }

    for li in 0..nleaf {
        let dst = leaf_off + li * 64;
        let meta30 = read_u32(buf, dst + 0x30);
        let geom_idx = (meta30 >> 8) as usize;
        let has_tri1 = (meta30 & 0x80) != 0;
        let prim0 = read_u32(buf, dst + 0x34);
        let prim1 = read_u32(buf, dst + 0x38);

        let g = geoms.get(geom_idx).ok_or(4)?;
        if g.desc.geom_type != RAYTRACING_GEOMETRY_TYPE_TRIANGLES || g.vb.is_empty() {
            return Err(4);
        }
        let is_opaque = (g.desc.flags & 0x1) != 0;
        let i0 = g.tri_indices(prim0).ok_or(4)?;
        let a0 = g.vertex_pos(i0[0], Vtx8Mode::U24U24U16InAabb, fallback_aabb).ok_or(4)?;
        let a1 = g.vertex_pos(i0[1], Vtx8Mode::U24U24U16InAabb, fallback_aabb).ok_or(4)?;
        let a2 = g.vertex_pos(i0[2], Vtx8Mode::U24U24U16InAabb, fallback_aabb).ok_or(4)?;
        let tri0_valid = a0 != a1 && a1 != a2 && a2 != a0;
        maybe_mark(&mut visited_prims, geom_idx, prim0);

        let (verts, tri_id, bb) = if has_tri1 {
            let i1 = g.tri_indices(prim1).ok_or(4)?;
            let b0 = g.vertex_pos(i1[0], Vtx8Mode::U24U24U16InAabb, fallback_aabb).ok_or(4)?;
            let b1 = g.vertex_pos(i1[1], Vtx8Mode::U24U24U16InAabb, fallback_aabb).ok_or(4)?;
            let b2 = g.vertex_pos(i1[2], Vtx8Mode::U24U24U16InAabb, fallback_aabb).ok_or(4)?;
            let tri1_valid = b0 != b1 && b1 != b2 && b2 != b0;
            maybe_mark(&mut visited_prims, geom_idx, prim1);
            let (verts, tri_id) = pack_tri_pair(i0, [a0, a1, a2], i1, [b0, b1, b2]).ok_or(5)?;
            let mut bb = Aabb::empty();
            if tri0_valid {
                bb.include_point(a0);
                bb.include_point(a1);
                bb.include_point(a2);
            }
            if tri1_valid {
                bb.include_point(b0);
                bb.include_point(b1);
                bb.include_point(b2);
            }
            num_tris += 2;
            paired_leaves += 1;
            (verts, tri_id, bb)
        } else {
            let mut bb = Aabb::empty();
            if tri0_valid {
                bb.include_point(a0);
                bb.include_point(a1);
                bb.include_point(a2);
            }
            num_tris += 1;
            ([a0, a1, a2, a2], 0x0000_0909, bb)
        };

        leaf_aabbs[li] = bb;

        for (vi, v) in verts.iter().enumerate() {
            write_f32(buf, dst + vi * 12, v[0]);
            write_f32(buf, dst + vi * 12 + 4, v[1]);
            write_f32(buf, dst + vi * 12 + 8, v[2]);
        }
        let new_meta30 = ((geom_idx as u32) << 8)
            | (if has_tri1 { 0x80 } else { 0 })
            | (if is_opaque { 1 } else { 0 });
        write_u32(buf, dst + 0x30, new_meta30);
        write_u32(buf, dst + 0x3C, tri_id);
    }

    if (num_tris as usize) > expected_prims {
        return Err(6);
    }
    if (num_tris as usize) < expected_prims {
        // Build visited bitmap if it wasn't pre-allocated (e.g. unpaired leaves).
        let vp = match visited_prims {
            Some(v) => v,
            None => {
                let mut v = vec![0u8; expected_prims];
                for li in 0..nleaf {
                    let dst = leaf_off + li * 64;
                    let meta30 = read_u32(buf, dst + 0x30);
                    let gi = (meta30 >> 8) as usize;
                    let Some(&base) = geom_base.get(gi) else {
                        return Err(4);
                    };
                    let has_tri1 = (meta30 & 0x80) != 0;
                    let p0 = read_u32(buf, dst + 0x34) as usize;
                    if let Some(s) = v.get_mut(base + p0) {
                        *s = 1;
                    }
                    if has_tri1 {
                        let p1 = read_u32(buf, dst + 0x38) as usize;
                        if let Some(s) = v.get_mut(base + p1) {
                            *s = 1;
                        }
                    }
                }
                v
            }
        };
        // Verify every omitted primitive is still degenerate/unreadable; if any woke up, rebuild.
        for (gi, g) in geoms.iter().enumerate() {
            if g.desc.geom_type != RAYTRACING_GEOMETRY_TYPE_TRIANGLES || g.vb.is_empty() {
                continue;
            }
            let base = geom_base[gi];
            for p in 0..g.prim_count() {
                if vp[base + p as usize] != 0 {
                    continue;
                }
                if let Some(ix) = g.tri_indices(p) {
                    if let (Some(a0), Some(a1), Some(a2)) = (
                        g.vertex_pos(ix[0], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                        g.vertex_pos(ix[1], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                        g.vertex_pos(ix[2], Vtx8Mode::U24U24U16InAabb, fallback_aabb),
                    ) {
                        if a0 != a1 && a1 != a2 && a2 != a0 {
                            return Err(6);
                        }
                    }
                }
            }
        }
    }

    let root_aabb = if nbox == 0 {
        let mut ra = Aabb::empty();
        for &bb in leaf_aabbs.iter() {
            if bb.is_valid() {
                ra.union(bb);
            }
        }
        ra
    } else {
        // Bottom-up Box32 refit: `build_blas_bytes` lays out interior nodes in strict pre-order
        // (every interior child has `coff > noff`), so reverse order is strict post-order.
        node_aabbs.clear();
        node_aabbs.resize(nbox, Aabb::empty());
        for ni in (0..nbox).rev() {
            let noff = int_off + ni * 128;
            let mut child_bbs = [Aabb::empty(); 4];
            let mut my_bb = Aabb::empty();
            for k in 0..4 {
                let c = read_u32(buf, noff + k * 4);
                if c == BVH_INVALID_NODE {
                    continue;
                }
                let ct = c & 7;
                let coff = ((c >> 3) as usize) << 6;
                let cb = if ct < 4 {
                    if coff < leaf_off || coff + 64 > int_off {
                        return Err(7);
                    }
                    let li = (coff - leaf_off) / 64;
                    if li >= nleaf {
                        return Err(7);
                    }
                    leaf_aabbs[li]
                } else if ct == 5 {
                    if coff <= noff || coff + 128 > total_bytes || (coff - int_off) % 128 != 0 {
                        return Err(7);
                    }
                    let ci = (coff - int_off) / 128;
                    node_aabbs[ci]
                } else {
                    return Err(7);
                };
                child_bbs[k] = cb;
                my_bb.union(cb);
            }
            write_box32_aabbs(buf, noff, &child_bbs);
            node_aabbs[ni] = my_bb;
        }
        node_aabbs[0]
    };
    let ra = root_aabb.to_slice();
    for (k, &v) in ra.iter().enumerate() {
        write_f32(buf, 0x10 + k * 4, v);
    }

    let aligned_bytes = (total_bytes as u64).next_multiple_of(RAYTRACING_AS_BYTE_ALIGNMENT);
    let parents_off = read_u32(buf, 0x38);
    Ok(BuiltBlasInfo {
        total_bytes,
        aligned_bytes,
        num_tris,
        num_leaves: nleaf as u32,
        paired_leaves,
        num_box32: nbox as u32,
        leaf_off: leaf_off as u32,
        int_off: int_off as u32,
        parents_off,
        root_ptr,
        root_aabb: ra,
    })
}

// ---------------------------------------------------------------------------------------------
// Target 2 (B4): Real RDNA 2 BVH4 TLAS Builder
// ---------------------------------------------------------------------------------------------

/// Validated, active TLAS instance ready to emit as a 128-byte RDNA 2 Instance Node (type `6`).
#[derive(Debug, Clone, Copy)]
pub struct ResolvedInstance {
    pub object_to_world: [f32; 12],
    pub id_and_mask: u32,
    pub contrib_and_flags: u32,
    pub blas_root_ptr: u32,
    pub blas_guest_va: u64,
    pub w2o_translation: [f32; 3],
    pub w2o_matrix_3x3: [f32; 9],
    pub is_translation_only: bool,
    pub instance_index: u32,
    pub world_aabb: [f32; 6],
}

/// Result metrics from building a TLAS into a byte buffer.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltTlasInfo {
    pub total_bytes: usize,
    pub aligned_bytes: u64,
    pub active_instances: u32,
    pub num_box32: u32,
    pub leaf_off: u32,
    pub int_off: u32,
    pub parents_off: u32,
    pub root_ptr: u32,
    pub root_aabb: [f32; 6],
}

/// Build a complete, hardware-accurate RDNA 2 BVH4 `Box32` + 128B `InstanceNode` TLAS from
/// pre-resolved active instances. Pure CPU function for unit testing & live execution.
pub fn build_tlas_bytes(instances: &[ResolvedInstance]) -> (Vec<u8>, BuiltTlasInfo) {
    build_tlas_bytes_opts(instances, false)
}

pub fn build_tlas_bytes_opts(instances: &[ResolvedInstance], skip_sw_tree: bool) -> (Vec<u8>, BuiltTlasInfo) {
    if instances.is_empty() {
        let buf = build_empty_as_bytes();
        return (
            buf,
            BuiltTlasInfo {
                total_bytes: 64,
                aligned_bytes: RAYTRACING_AS_BYTE_ALIGNMENT,
                root_ptr: BVH_INVALID_NODE,
                ..Default::default()
            },
        );
    }

    let ninst = instances.len();
    let (nodes, root_aabb, inst_parent_node) = if skip_sw_tree {
        let mut ra = Aabb::empty();
        for inst in instances {
            let bb = Aabb::from_slice(inst.world_aabb);
            if bb.is_valid() {
                ra.union(bb);
            }
        }
        (Vec::new(), ra, vec![u32::MAX; ninst])
    } else {
        let prims: Vec<BuildPrim> = instances
            .iter()
            .enumerate()
            .map(|(i, inst)| {
                let aabb = Aabb::from_slice(inst.world_aabb);
                BuildPrim {
                    aabb,
                    centroid: aabb.centroid(),
                    leaf_idx: i as u32,
                }
            })
            .collect();
        build_bvh4_tree(&prims)
    };
    let nbox = nodes.len();

    // Layout (all 128B InstanceNodes and 128B Box32 nodes are strictly 128B-aligned!):
    //   [0x00 .. 0x40)       : 64B AS header
    //   [0x40 .. leaf_off)   : parent-pointer table (8 * nbox bytes, padded to 128B)
    //   [leaf_off .. int_off): ninst * 128B InstanceNodes (type 6)
    //   [int_off .. total)   : nbox * 128B Box32 interior nodes (type 5; empty when skip_sw_tree)
    let leaf_off = align_up(0x40 + nbox * 8, 128);
    let int_off = leaf_off + ninst * 128;
    let total_bytes = int_off + nbox * 128;
    let total_chunks = (total_bytes / 64) as u32;
    let parents_off = compute_parents_base_off(leaf_off as u32, int_off as u32);
    let box_ptr = |ni: usize| -> u32 { ((((int_off + ni * 128) >> 6) as u32) << 3) | 5 };
    let inst_ptr = |ii: usize| -> u32 { ((((leaf_off + ii * 128) >> 6) as u32) << 3) | 6 };
    let root_ptr = if nbox > 0 { box_ptr(0) } else { inst_ptr(0) };

    let mut buf = vec![0u8; total_bytes];

    // Header
    write_u32(&mut buf, 0x00, BUILT_AS_MAGIC);
    write_u32(&mut buf, 0x04, total_chunks);
    write_u32(&mut buf, 0x0C, ninst as u32);
    let ra = root_aabb.to_slice();
    for (k, &v) in ra.iter().enumerate() {
        write_f32(&mut buf, 0x10 + k * 4, v);
    }
    write_u32(&mut buf, 0x28, int_off as u32);
    write_u32(&mut buf, 0x30, root_ptr);
    write_u32(&mut buf, 0x34, leaf_off as u32);
    write_u32(&mut buf, 0x38, parents_off);
    write_u32(&mut buf, 0x3C, 0);

    // Parent table initialized to 0xFFFF_FFFF (root sentinel).
    buf[0x40..leaf_off].fill(0xFF);

    // 128-byte Instance Nodes (type 6, Section 2.3 exact spec)
    for (ii, inst) in instances.iter().enumerate() {
        let dst = leaf_off + ii * 128;
        // +0x00..+0x2F: ObjectToWorld (3x4 row-major)
        for (k, &v) in inst.object_to_world.iter().enumerate() {
            write_f32(&mut buf, dst + k * 4, v);
        }
        // +0x30: id_and_mask; +0x34: contrib_and_flags
        write_u32(&mut buf, dst + 0x30, inst.id_and_mask);
        write_u32(&mut buf, dst + 0x34, inst.contrib_and_flags);
        // +0x38: (is_translation_only << 31) | (blas_root_ptr & 0x3FFF_FFFF)
        let root_and_flags = ((inst.is_translation_only as u32) << 31) | (inst.blas_root_ptr & 0x3FFF_FFFF);
        write_u32(&mut buf, dst + 0x38, root_and_flags);
        // +0x3C: (blas_guest_va >> 8) as u32
        write_u32(&mut buf, dst + 0x3C, (inst.blas_guest_va >> 8) as u32);
        // +0x40..+0x4B: w2o_translation
        for (k, &v) in inst.w2o_translation.iter().enumerate() {
            write_f32(&mut buf, dst + 0x40 + k * 4, v);
        }
        // +0x4C..+0x6F: w2o_matrix_3x3 (row-major)
        for (k, &v) in inst.w2o_matrix_3x3.iter().enumerate() {
            write_f32(&mut buf, dst + 0x4C + k * 4, v);
        }
        // +0x70: original instance_index in InstanceDescs
        write_u32(&mut buf, dst + 0x70, inst.instance_index);
        // +0x74: tlas_parent_ptr (Box32 node owning this instance)
        let p_node = inst_parent_node[ii];
        let parent_ptr = if p_node != u32::MAX {
            box_ptr(p_node as usize)
        } else {
            BVH_INVALID_NODE
        };
        write_u32(&mut buf, dst + 0x74, parent_ptr);
        // +0x78..+0x7F: 0 (already zeroed)
    }

    // Interior Box32 nodes + parent pointers
    for (ni, node) in nodes.iter().enumerate() {
        let noff = int_off + ni * 128;
        let my_ptr = box_ptr(ni);
        let mut children = [BVH_INVALID_NODE; 4];
        for k in 0..(node.count as usize) {
            children[k] = if node.is_leaf[k] {
                inst_ptr(node.child_ref[k] as usize)
            } else {
                box_ptr(node.child_ref[k] as usize)
            };
        }
        for k in 0..4 {
            write_u32(&mut buf, noff + k * 4, children[k]);
        }
        write_box32_aabbs(&mut buf, noff, &node.child_bb);

        if node.parent_node != u32::MAX {
            let poff = parent_pointer_byte_offset(my_ptr, leaf_off as u32, parents_off);
            if poff >= 0x40 && poff + 4 <= leaf_off {
                write_u32(&mut buf, poff, box_ptr(node.parent_node as usize));
            }
        }
    }

    let aligned_bytes = (total_bytes as u64).next_multiple_of(RAYTRACING_AS_BYTE_ALIGNMENT);
    (
        buf,
        BuiltTlasInfo {
            total_bytes,
            aligned_bytes,
            active_instances: ninst as u32,
            num_box32: nbox as u32,
            leaf_off: leaf_off as u32,
            int_off: int_off as u32,
            parents_off,
            root_ptr,
            root_aabb: ra,
        },
    )
}

/// Write `PostbuildInfoDescs` results (`COMPACTED_SIZE` = 0, `TOOLS_VISUALIZATION` = 1,
/// `SERIALIZATION` = 2, `CURRENT_SIZE` = 3).
fn write_postbuild_descs(rt: &D3D12XRuntime, postbuilds: &[PostbuildDescSnapshot], aligned_bytes: u64) {
    let bs = build_stats();
    for pb in postbuilds {
        if pb.dest_buffer == 0 {
            continue;
        }
        let ok = match pb.info_type {
            2 => {
                // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION_DESC (16 bytes)
                let mut out = [0u8; 16];
                out[0..8].copy_from_slice(&aligned_bytes.to_le_bytes());
                write_gpu_bytes_host(rt, pb.dest_buffer, &out)
            }
            _ => {
                // COMPACTED_SIZE (0), TOOLS_VISUALIZATION (1), CURRENT_SIZE (3): 8 bytes
                write_gpu_bytes_host(rt, pb.dest_buffer, &aligned_bytes.to_le_bytes())
            }
        };
        if ok {
            bs.postbuilds_written.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Cached per-geometry static metadata captured on initial CPU BLAS build so Frame 1+
/// `PERFORM_UPDATE` GPU refits never re-read or re-parse index buffers or `V16QuantHeader`s.
#[derive(Clone, Debug)]
struct BuiltGeomMeta {
    prim_count: u32,
    index_buffer: u64,
    has_v16_hdr: bool,
    meshlet: Option<Arc<hamlet_vk::MeshletGpuTable>>,
}

/// CPU side-table tracking every Hamlet-built `BUILT_AS_MAGIC` BLAS so GPU-refitted dynamic
/// BLASes can be scheduled on the GPU without re-reading host memory and `resolve_blas_header`
/// never drops out-of-place GPU-refitted or Frame-0 zero-VB instances.
#[derive(Clone, Debug)]
struct BuiltBlasMeta {
    guest_va: u64,
    total_bytes: u32,
    aligned_bytes: u64,
    leaf_off: u32,
    int_off: u32,
    parents_off: u32,
    root_ptr: u32,
    nleaf: u32,
    nbox: u32,
    last_aabb: [f32; 6],
    geoms: Vec<BuiltGeomMeta>,
    /// True when this VA was produced by an out-of-place GPU refit whose `BUILT_AS_MAGIC`
    /// write may still be in-flight (so host RAM can momentarily read `0` before completion).
    oop_gpu_written: bool,
    /// `true` once our own `BvhRefitPass` (or GPU `CopyRaytracingAccelerationStructure`) has queued
    /// a GPU write to this BLAS address and no tracked non-BVH GPU overwrite (root UAV,
    /// `CopyBufferRegion`, `ResolveQueryData`, `CopyImageToBuffer`) or memory unmap has invalidated
    /// it. Guards `execute_build_blas`'s `PERFORM_UPDATE` magic-check skip so recycled addresses
    /// written by tracked non-BVH operations never match stale refit geometry metadata.
    gpu_refit_owned: bool,
    /// `true` for rehydrated (`DEHYDRATED_BLAS_MAGIC`) static BLAS header cache entries (`nleaf == 0`).
    is_rehyd: bool,
}

static BUILT_BLAS_MAX_BYTES: AtomicU64 = AtomicU64::new(64);

/// Invalidate any cached [`BuiltBlasMeta`] overlapping `[base, base + len)` when memory is freed
/// or written by a non-BVH GPU operation (root UAV, `CopyBufferRegion`).
pub fn invalidate_built_blas_meta_range(base: u64, len: u64) {
    if base == 0 || len == 0 {
        return;
    }
    let Some(lock) = BUILT_BLAS_META.get() else {
        return;
    };
    let end = base.saturating_add(len);
    let lo = base.saturating_sub(BUILT_BLAS_MAX_BYTES.load(Ordering::Relaxed));
    let any_overlap = lock
        .read()
        .ok()
        .is_some_and(|map| {
            map.range(lo..end).any(|(&k, m)| {
                let m_end = k.saturating_add(m.total_bytes.max(64) as u64);
                k < end && m_end > base
            })
        });
    if any_overlap && let Ok(mut map) = lock.write() {
        let to_remove: Vec<u64> = map
            .range(lo..end)
            .filter_map(|(&k, m)| {
                let m_end = k.saturating_add(m.total_bytes.max(64) as u64);
                (k < end && m_end > base).then_some(k)
            })
            .collect();
        for k in to_remove {
            map.remove(&k);
        }
    }
}

#[inline]
fn gpu_refit_src_magic_valid(live_magic: Option<u32>, oop_gpu_written: bool) -> bool {
    match live_magic {
        Some(m) if m == BUILT_AS_MAGIC => true,
        Some(0) => oop_gpu_written,
        _ => false,
    }
}

const MAX_BUILT_BLAS_META: usize = 65_536;

static BUILT_BLAS_META: OnceLock<RwLock<std::collections::BTreeMap<u64, BuiltBlasMeta>>> = OnceLock::new();

fn built_blas_meta() -> &'static RwLock<std::collections::BTreeMap<u64, BuiltBlasMeta>> {
    BUILT_BLAS_META.get_or_init(|| RwLock::new(std::collections::BTreeMap::new()))
}

static EVICTED_HW_BLAS: OnceLock<RwLock<Option<Arc<RwLock<HashSet<u64>>>>>> = OnceLock::new();

fn evicted_hw_blas_slot() -> &'static RwLock<Option<Arc<RwLock<HashSet<u64>>>>> {
    EVICTED_HW_BLAS.get_or_init(|| RwLock::new(None))
}

/// Register the shared `evicted_gvas` handle owned by `HwRtManager` so `bvh.rs` can lazily
/// rebuild guest-unmapped or idle-evicted hardware BLASes when referenced again.
pub fn register_evicted_hw_blas(h: Arc<RwLock<HashSet<u64>>>) {
    *evicted_hw_blas_slot().write().unwrap_or_else(|e| e.into_inner()) = Some(h);
}

/// Clear any previously registered `evicted_gvas` handle (e.g. on presenter teardown).
pub fn clear_registered_evicted_hw_blas() {
    *evicted_hw_blas_slot().write().unwrap_or_else(|e| e.into_inner()) = None;
}

fn evicted_hw_blas_handle() -> Option<Arc<RwLock<HashSet<u64>>>> {
    evicted_hw_blas_slot().read().unwrap_or_else(|e| e.into_inner()).clone()
}

fn is_hw_blas_evicted(gva: u64) -> bool {
    if gva == 0 {
        return false;
    }
    let Some(set) = evicted_hw_blas_handle() else {
        return false;
    };
    set.read().unwrap_or_else(|e| e.into_inner()).contains(&gva)
}

/// Lazily reconstruct a hardware BLAS build job directly from a hydrated guest BLAS buffer when
/// `HwRtManager` evicted `blas_gva` (due to guest-page unmap or idle eviction).
fn rebuild_evicted_hw_blas(
    rt: &D3D12XRuntime,
    blas_va: u64,
    blas_gva: u64,
    allow_update: bool,
) -> Option<hamlet_vk::hw_rt::HwBlasBuildJob> {
    if blas_gva == 0 {
        return None;
    }
    let (host_va, mut hdr) = match read_gpu_bytes(rt, blas_va, 64) {
        Some((h, _)) => (blas_va, h),
        None => {
            let h_va = rt.gpu.host_of_guest(blas_gva)?;
            let (h, _) = read_gpu_bytes(rt, h_va, 64)?;
            (h_va, h)
        }
    };
    let vram_pool = rt.presentation.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(pool) = &vram_pool {
        pool.overlay_mirrored_reads(host_va, &mut hdr);
    }
    let magic = read_u32(&hdr, 0x00);
    let hdr3c = read_u32(&hdr, 0x3C);
    if (magic != BUILT_AS_MAGIC && magic != DEHYDRATED_BLAS_MAGIC) || hdr3c != 0 {
        return None;
    }
    let total_chunks = read_u32(&hdr, 0x04) as usize;
    let total_bytes = total_chunks.saturating_mul(64);
    if total_bytes < 64 || total_bytes > (64 << 20) {
        return None;
    }
    let (mut data, _) = read_gpu_bytes(rt, host_va, total_bytes)?;
    if let Some(pool) = &vram_pool {
        pool.overlay_mirrored_reads(host_va, &mut data);
    }
    hw_blas_job_from_guest_blas(blas_gva, &data, allow_update)
}

fn insert_built_blas_meta(va: u64, meta: BuiltBlasMeta) {
    let span = meta.total_bytes.max(64) as u64;
    let _ = BUILT_BLAS_MAX_BYTES.fetch_max(span, Ordering::Relaxed);
    if let Ok(mut map) = built_blas_meta().write() {
        if map.len() >= MAX_BUILT_BLAS_META && !map.contains_key(&va) {
            map.clear();
        }
        map.insert(va, meta);
    }
}

fn cache_blas_header_meta(va: u64, guest_va: u64, total_bytes: u32, hdr: &[u8], is_rehyd: bool) {
    if va == 0 || hdr.len() < 64 {
        return;
    }
    let root_ptr = read_u32(hdr, 0x30);
    if root_ptr == 0
        || root_ptr == BVH_INVALID_NODE
        || (root_ptr as i32) <= 0
        || (root_ptr & 0x3FFF_FFFF) == 0x3FFF_FFFF
    {
        return;
    }
    let last_aabb = [
        read_f32(hdr, 0x10),
        read_f32(hdr, 0x14),
        read_f32(hdr, 0x18),
        read_f32(hdr, 0x1C),
        read_f32(hdr, 0x20),
        read_f32(hdr, 0x24),
    ];
    insert_built_blas_meta(
        va,
        BuiltBlasMeta {
            guest_va,
            total_bytes: total_bytes.max(64),
            aligned_bytes: total_bytes.max(64) as u64,
            leaf_off: read_u32(hdr, 0x34),
            int_off: read_u32(hdr, 0x28),
            parents_off: read_u32(hdr, 0x38),
            root_ptr,
            nleaf: 0,
            nbox: 0,
            last_aabb,
            geoms: Vec::new(),
            oop_gpu_written: false,
            gpu_refit_owned: false,
            is_rehyd,
        },
    );
}

#[inline]
fn gpu_refit_active() -> bool {
    hamlet_vk::bvh_refit::gpu_bvh_refit_enabled() && hamlet_vk::bvh_refit::gpu_bvh_refit_live()
}

fn build_geom_metas(cached_geoms: &[CachedGeom]) -> Vec<BuiltGeomMeta> {
    cached_geoms
        .iter()
        .map(|g| BuiltGeomMeta {
            prim_count: g.prim_count(),
            index_buffer: g.desc.index_buffer,
            has_v16_hdr: g.v16_quant.is_some(),
            meshlet: g.meshlet.as_ref().map(|m| {
                Arc::new(hamlet_vk::MeshletGpuTable {
                    tris_off: m.tris_off as u32,
                    vremap_off: m.vremap_off as u32,
                    total_tris: m.total_tris,
                    total_mverts: m.total_mverts,
                    entries: m.first_tri.iter().copied().zip(m.first_vert.iter().copied()).map(|(t, v)| [t, v]).collect(),
                })
            }),
        })
        .collect()
}

/// Resolve a **write target** host VA `[va, va + byte_len)` strictly into a single contiguous
/// 64-bit guest alias region (falling back to the 60 GiB high window when low space is full).
/// Never falls back to `host_of_guest(va)` so GPU writes cannot cross alias boundaries or target
/// an unverified guest address.
fn resolve_as_write_guest_va(rt: &D3D12XRuntime, va: u64, byte_len: u64, tag: &'static str) -> Option<u64> {
    if va == 0 {
        return None;
    }
    rt.gpu.guest_va_range_high_ok(va, byte_len.max(1), tag).filter(|&g| g != 0)
}

/// Resolve a **read source** title VA (either host VA or already-translated guest VA) into a
/// single contiguous 64-bit guest alias region covering the full `[va, va + byte_len)` span.
fn resolve_as_read_guest_va(rt: &D3D12XRuntime, va: u64, byte_len: u64, tag: &'static str) -> Option<u64> {
    if va == 0 {
        return None;
    }
    let span = byte_len.max(1);
    if let Some(g) = rt.gpu.guest_va_range_high_ok(va, span, tag)
        && g != 0
    {
        return Some(g);
    }
    if let Some(h) = rt.gpu.host_of_guest(va)
        && rt.gpu.existing_guest_va_range(h, span) == Some(va)
    {
        return Some(va);
    }
    None
}

/// Validate and translate geometry descriptors for inline GPU BLAS refit (supports `vtx_fmt`
/// `2, 6, 10, 13, 16` and `idx_fmt` `0, 53 [meshlet or R16], 57, 39, 42`, plus bit-15 flagged
/// strides `& 0x7FFF`).
/// Returns `Err(reason)` matching `BuildStats::blas_gpu_refit_fb` (`0=fmt, 1=meta, 2=va`).
fn resolve_entry_gpu_geoms(
    rt: &D3D12XRuntime,
    geoms: &[GeomDescSnapshot],
    meta_geoms: &[BuiltGeomMeta],
) -> Result<Vec<hamlet_vk::BlasRefitGeom>, usize> {
    if geoms.is_empty() || geoms.len() != meta_geoms.len() {
        return Err(1);
    }
    let log_fmt_fb = |why: &'static str, g: &GeomDescSnapshot, has_v16_hdr: bool| {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 {
            eprintln!(
                "[hamlet-bvh] gpu-refit fmt-fb #{n} ({why}): type={} vfmt={} ifmt={} stride={:#x} vb={:#x} ib={:#x} vcnt={} icnt={} v16_hdr={has_v16_hdr}",
                g.geom_type, g.vertex_format, g.index_format, g.vertex_stride, g.vertex_buffer, g.index_buffer, g.vertex_count, g.index_count
            );
        }
    };
    let mut out = Vec::with_capacity(geoms.len());
    for (g, mg) in geoms.iter().zip(meta_geoms.iter()) {
        if g.geom_type != RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            log_fmt_fb("non-tri", g, mg.has_v16_hdr);
            return Err(0);
        }
        if !matches!(g.vertex_format, 2 | 6 | 10 | 13 | 16) {
            log_fmt_fb("vfmt", g, mg.has_v16_hdr);
            return Err(0);
        }
        if !matches!(g.index_format, 0 | 53 | 57 | 39 | 42) {
            log_fmt_fb("ifmt", g, mg.has_v16_hdr);
            return Err(0);
        }
        // Low 15 bits hold byte stride (`0x8008` observed in BuildBatched2X -> stride 8).
        let raw_stride = (g.vertex_stride & 0x7FFF) as u32;
        let default_stride = match g.vertex_format {
            6 => 12,
            2 => 16,
            10 | 13 | 16 => 8,
            _ => 12,
        };
        let stride = if raw_stride >= 4 { raw_stride } else { default_stride };
        let min_vtx_bytes = if matches!(g.vertex_format, 10 | 13 | 16) { 8 } else { 12 };
        if g.vertex_buffer == 0
            || g.vertex_count == 0
            || stride < min_vtx_bytes
            || (stride & 3) != 0
            || (g.vertex_buffer & 3) != 0
        {
            log_fmt_fb("vb-stride-align", g, mg.has_v16_hdr);
            return Err(0);
        }
        if g.vertex_format == 16 && (!mg.has_v16_hdr || g.vertex_buffer < 0x24) {
            log_fmt_fb("v16-no-hdr", g, mg.has_v16_hdr);
            return Err(0);
        }

        let meshlet = if g.index_format == 53 {
            if g.index_buffer != mg.index_buffer {
                return Err(1);
            }
            if let Some(m) = &mg.meshlet {
                if g.index_buffer == 0 || (g.index_buffer & 3) != 0 || m.total_tris != mg.prim_count {
                    log_fmt_fb("meshlet-ib", g, mg.has_v16_hdr);
                    return Err(0);
                }
                Some(Arc::clone(m))
            } else {
                if g.index_buffer == 0 || g.index_count < 3 || (g.index_buffer & 1) != 0 {
                    log_fmt_fb("ifmt53-u16", g, mg.has_v16_hdr);
                    return Err(0);
                }
                if g.index_count / 3 != mg.prim_count {
                    return Err(1);
                }
                None
            }
        } else {
            let prim_count = if g.index_format == 0 {
                g.vertex_count / 3
            } else {
                let align_ok = if g.index_format == 57 { (g.index_buffer & 1) == 0 } else { (g.index_buffer & 3) == 0 };
                if g.index_buffer == 0 || g.index_count < 3 || !align_ok {
                    log_fmt_fb("ib-align", g, mg.has_v16_hdr);
                    return Err(0);
                }
                g.index_count / 3
            };
            if prim_count == 0 || prim_count != mg.prim_count {
                return Err(1);
            }
            None
        };

        let vb_span = (g.vertex_count as u64)
            .saturating_sub(1)
            .checked_mul(stride as u64)
            .and_then(|s| s.checked_add(min_vtx_bytes as u64))
            .ok_or(2usize)?;
        let vb_gva = if g.vertex_format == 16 {
            let full_span = vb_span.checked_add(0x24).ok_or(2usize)?;
            let hdr_gva = resolve_as_read_guest_va(rt, g.vertex_buffer - 0x24, full_span, "bvh_refit_vb_hdr").ok_or(2usize)?;
            hdr_gva.wrapping_add(0x24)
        } else {
            resolve_as_read_guest_va(rt, g.vertex_buffer, vb_span, "bvh_refit_vb").ok_or(2usize)?
        };
        if (vb_gva & 3) != 0 {
            return Err(2);
        }
        let ib_gva = if g.index_format != 0 {
            let ib_span = if let Some(m) = meshlet.as_deref() {
                let tris_end = (m.tris_off as u64).checked_add((m.total_tris as u64).checked_mul(4).ok_or(2usize)?).ok_or(2usize)?;
                let remap_end = (m.vremap_off as u64).checked_add((m.total_mverts as u64).checked_mul(2).ok_or(2usize)?).ok_or(2usize)?;
                tris_end.max(remap_end)
            } else if g.index_format == 57 || g.index_format == 53 {
                (g.index_count as u64).checked_mul(2).ok_or(2usize)?
            } else {
                (g.index_count as u64).checked_mul(4).ok_or(2usize)?
            };
            resolve_as_read_guest_va(rt, g.index_buffer, ib_span, "bvh_refit_ib").ok_or(2usize)?
        } else {
            0
        };
        let xform_gva = if g.transform_3x4 != 0 && g.transform_3x4 != u64::MAX {
            let x = resolve_as_read_guest_va(rt, g.transform_3x4, 48, "bvh_refit_xform").ok_or(2usize)?;
            if (x & 3) != 0 {
                return Err(2);
            }
            x
        } else {
            0
        };
        out.push(hamlet_vk::BlasRefitGeom {
            vb_gva,
            ib_gva,
            xform_gva,
            vb_stride: stride,
            vertex_count: g.vertex_count,
            index_count: g.index_count,
            index_format: g.index_format,
            vertex_format: g.vertex_format,
            flags: g.flags,
            meshlet,
        });
    }
    Ok(out)
}

/// Resolve a BLAS VA from `D3D12_RAYTRACING_INSTANCE_DESC.AccelerationStructure` (handling both
/// host VAs — normal and gpu-only reservations — and already-translated guest VAs) and read its
/// validated `(blas_guest_va, blas_root_ptr, blas_aabb, is_rehydrated)`.
fn resolve_blas_header(rt: &D3D12XRuntime, blas_va: u64) -> Option<(u64, u32, Aabb, bool)> {
    if blas_va == 0 {
        return None;
    }
    let (host_va, guest_va) = if let Some(g) = rt.gpu.guest_va_high_ok(blas_va, "tlas_blas") {
        if g != 0 {
            (blas_va, g)
        } else if let Some(h) = rt.gpu.host_of_guest(blas_va) {
            (h, blas_va)
        } else {
            return None;
        }
    } else if let Some(h) = rt.gpu.host_of_guest(blas_va) {
        (h, blas_va)
    } else {
        return None;
    };

    if (guest_va & 0xFF) != 0 || (guest_va >> 8) > u32::MAX as u64 {
        return None;
    }
    // Fast path (`HAMLET_M7_V25_OPT=1`, gated inside `is_host_va_gpu_noaccess_slice`): if
    // `host_va`'s 64-byte header slice is explicitly armed `PAGE_NOACCESS` AND `built_blas_meta()`
    // holds a valid live entry (invalidated via `invalidate_built_blas_meta_range` on root UAVs,
    // `CopyBufferRegion`, `ResolveQueryData`, `CopyImageToBuffer`, or memory unmaps, and any CPU
    // overwrite would have faulted and disarmed `PAGE_NOACCESS`), satisfy directly from
    // `built_blas_meta()` without stalling on a synchronous GPU readback (covering GPU-refitted
    // BLASes as well as static/rehydrated/copied BLASes sharing a 64 KiB pool page or 4 KiB slice
    // with a GPU-refitted neighbor; under `HAMLET_HW_RT=1` hardware BLAS bounds are updated on GPU,
    // and under SW RT `RefitTlasBatch` refreshes world AABBs from the GPU BLAS headers on GPU).
    if crate::mirror_sync::is_host_va_gpu_noaccess_slice(host_va, 64) {
        if let Ok(map) = built_blas_meta().read()
            && let Some(m) = map.get(&blas_va).or_else(|| map.get(&host_va))
            && m.root_ptr != 0
            && m.root_ptr != BVH_INVALID_NODE
        {
            let aabb = Aabb::from_slice(m.last_aabb);
            let aabb = if aabb.is_valid() { aabb } else { Aabb::from_slice([0.0; 6]) };
            return Some((guest_va, m.root_ptr, aabb, m.is_rehyd));
        }
        build_stats().noaccess_hits[0].fetch_add(1, Ordering::Relaxed);
    }
    let live_hdr = read_gpu_bytes(rt, host_va, 64);
    let live_magic = live_hdr.as_ref().map(|(h, _)| read_u32(h, 0x00));
    // Check CPU metadata side-table ONLY when live header magic is absent/zero (out-of-place
    // GPU-refitted BLAS whose host RAM is still zero) or `BUILT_AS_MAGIC`, so a reused address
    // holding a newly rehydrated (`DEHYDRATED_BLAS_MAGIC`) or overwritten BLAS never picks up
    // stale metadata.
    if matches!(live_magic, None | Some(0) | Some(BUILT_AS_MAGIC))
        && let Ok(map) = built_blas_meta().read()
        && let Some(m) = map.get(&blas_va).or_else(|| map.get(&host_va))
        && !m.is_rehyd
        && m.root_ptr != 0
        && m.root_ptr != BVH_INVALID_NODE
    {
        let aabb = Aabb::from_slice(m.last_aabb);
        let aabb = if aabb.is_valid() { aabb } else { Aabb::from_slice([0.0; 6]) };
        return Some((guest_va, m.root_ptr, aabb, false));
    }
    let (hdr, _) = live_hdr?;
    let magic = read_u32(&hdr, 0x00);
    let root_ptr = read_u32(&hdr, 0x30);
    let hdr3c = read_u32(&hdr, 0x3C);
    // Reject empty, un-rehydrated (`hdr3c != 0`), or invalid root pointers.
    if root_ptr == 0
        || root_ptr == BVH_INVALID_NODE
        || (root_ptr as i32) <= 0
        || (root_ptr & 0x3FFF_FFFF) == 0x3FFF_FFFF
        || hdr3c != 0
    {
        return None;
    }
    let aabb = Aabb::from_slice([
        read_f32(&hdr, 0x10),
        read_f32(&hdr, 0x14),
        read_f32(&hdr, 0x18),
        read_f32(&hdr, 0x1C),
        read_f32(&hdr, 0x20),
        read_f32(&hdr, 0x24),
    ]);
    if !aabb.is_valid() {
        return None;
    }
    Some((guest_va, root_ptr, aabb, magic == DEHYDRATED_BLAS_MAGIC))
}

/// Build a hardware `VK_KHR_acceleration_structure` BLAS job + exact `(geom_idx, prim_idx) -> tri_ptr`
/// `leaf_map` directly from a hydrated guest BLAS buffer (`BUILT_AS_MAGIC` or `DEHYDRATED_BLAS_MAGIC`).
///
/// Using the hydrated guest leaf array guarantees 100% identical vertex winding `(v0,v1,v2)` for
/// subtype 0 and `(v1,v3,v2)` for subtype 1, exact `is_opaque` flags (`meta30 & 1`), and exact
/// guest `tri_ptr = ((dst >> 6) << 3) | subtype` for post-loop triangle node reads.
pub fn hw_blas_job_from_guest_blas(
    dst_gva: u64,
    buf: &[u8],
    allow_update: bool,
) -> Option<hamlet_vk::hw_rt::HwBlasBuildJob> {
    if dst_gva == 0 || buf.len() < 64 {
        return None;
    }
    let nleaf = read_u32(buf, 0x0C) as usize;
    let leaf_off = read_u32(buf, 0x34) as usize;
    let leaf_bytes = nleaf.checked_mul(64)?;
    if nleaf == 0 || leaf_off < 0x40 || leaf_off.checked_add(leaf_bytes)? > buf.len() {
        return None;
    }

    let mut opaque_verts: Vec<[f32; 3]> = Vec::new();
    let mut opaque_ptrs: Vec<u32> = Vec::new();
    let mut nonopaque_verts: Vec<[f32; 3]> = Vec::new();
    let mut nonopaque_ptrs: Vec<u32> = Vec::new();
    // Per-leaf inverse mapping `[slot_tri0, slot_tri1]` (with bit 31 = 1 for non-opaque group until
    // offset by `opaque_ptrs.len()`), populated for `allow_update` BLASes so `bvh_refit_leaves.comp`
    // writes refreshed leaf-order vertices into the exact HW triangle slots matching `leaf_map`.
    const NONOPAQUE_TAG: u32 = 0x8000_0000;
    const SLOT_NONE: u32 = u32::MAX;
    let mut leaf_slots: Vec<[u32; 2]> = if allow_update {
        vec![[SLOT_NONE, SLOT_NONE]; nleaf]
    } else {
        Vec::new()
    };

    for li in 0..nleaf {
        let dst = leaf_off + li * 64;
        let read_v = |off: usize| -> [f32; 3] {
            [read_f32(buf, off), read_f32(buf, off + 4), read_f32(buf, off + 8)]
        };
        let v0 = read_v(dst);
        let v1 = read_v(dst + 12);
        let v2 = read_v(dst + 24);
        let v3 = read_v(dst + 36);
        let meta30 = read_u32(buf, dst + 0x30);
        let is_opaque = (meta30 & 1) != 0;
        let has_tri1 = (meta30 & 0x80) != 0;
        let base_ptr = ((dst >> 6) as u32) << 3;
        let tag = if is_opaque { 0 } else { NONOPAQUE_TAG };

        let (verts_dst, ptrs_dst) = if is_opaque {
            (&mut opaque_verts, &mut opaque_ptrs)
        } else {
            (&mut nonopaque_verts, &mut nonopaque_ptrs)
        };
        let tri0_ok = v0 != v1 && v1 != v2 && v2 != v0;
        if tri0_ok || allow_update {
            let slot = ptrs_dst.len() as u32;
            if tri0_ok {
                verts_dst.push(v0);
                verts_dst.push(v1);
                verts_dst.push(v2);
            } else {
                verts_dst.extend_from_slice(&[[0.0; 3]; 3]);
            }
            ptrs_dst.push(base_ptr);
            if allow_update {
                leaf_slots[li][0] = tag | slot;
            }
        }
        let tri1_ok = has_tri1 && v1 != v3 && v3 != v2 && v2 != v1;
        if tri1_ok || (allow_update && has_tri1) {
            let slot = ptrs_dst.len() as u32;
            if tri1_ok {
                verts_dst.push(v1);
                verts_dst.push(v3);
                verts_dst.push(v2);
            } else {
                verts_dst.extend_from_slice(&[[0.0; 3]; 3]);
            }
            ptrs_dst.push(base_ptr | 1);
            if allow_update {
                leaf_slots[li][1] = tag | slot;
            }
        }
    }

    let opaque_prims = opaque_ptrs.len() as u32;
    if allow_update {
        for pair in &mut leaf_slots {
            for s in pair.iter_mut() {
                if *s != SLOT_NONE {
                    if (*s & NONOPAQUE_TAG) != 0 {
                        *s = opaque_prims + (*s & !NONOPAQUE_TAG);
                    }
                }
            }
        }
    }

    let mut geoms = Vec::with_capacity(2);
    let mut ptr_groups: Vec<Vec<u32>> = Vec::with_capacity(2);
    if !opaque_ptrs.is_empty() {
        geoms.push(hamlet_vk::hw_rt::HwBlasGeom { vertices: opaque_verts, opaque: true });
        ptr_groups.push(opaque_ptrs);
    }
    if !nonopaque_ptrs.is_empty() {
        geoms.push(hamlet_vk::hw_rt::HwBlasGeom { vertices: nonopaque_verts, opaque: false });
        ptr_groups.push(nonopaque_ptrs);
    }
    if geoms.is_empty() {
        return None;
    }
    let num_geoms = geoms.len();
    let total_ptrs: usize = ptr_groups.iter().map(|g| g.len()).sum();
    let mut leaf_map = Vec::with_capacity(1 + num_geoms + total_ptrs);
    leaf_map.push(num_geoms as u32);
    let mut cursor = (1 + num_geoms) as u32;
    for g in &ptr_groups {
        leaf_map.push(cursor);
        cursor += g.len() as u32;
    }
    for g in ptr_groups {
        leaf_map.extend_from_slice(&g);
    }
    Some(hamlet_vk::hw_rt::HwBlasBuildJob {
        dst_gva,
        guest_bytes: buf.len() as u64,
        geoms,
        leaf_map,
        leaf_slots,
        allow_update,
    })
}

enum BlasBuildHwAction {
    None,
    Build(hamlet_vk::hw_rt::HwBlasBuildJob),
}

/// Execute one BLAS build entry from `BuildRaytracingAccelerationStructureBatched2X`.
/// Returns `(Option<BlasRefitJob>, BlasBuildHwAction)`.
fn execute_build_blas(
    rt: &D3D12XRuntime,
    e: &BuildEntry,
    force_cpu: bool,
) -> (Option<hamlet_vk::BlasRefitJob>, BlasBuildHwAction) {
    let t0 = Instant::now();
    let bs = build_stats();
    bs.blas_builds.fetch_add(1, Ordering::Relaxed);
    let is_update = (e.flags & BUILD_FLAG_PERFORM_UPDATE) != 0;
    if is_update {
        bs.blas_updates.fetch_add(1, Ordering::Relaxed);
    }
    if e.dest_va == 0 {
        bs.blas_empty.fetch_add(1, Ordering::Relaxed);
        return (None, BlasBuildHwAction::None);
    }

    // Fast path: inline GPU compute BLAS refit on `PERFORM_UPDATE` for compatible dynamic BLASes
    // (`vtx_fmt` 2/6/10/13/16, `idx_fmt` 0/53[meshlet|u16]/57/39/42). Skips CPU VB/IB reads and
    // CPU host/VRAM writes completely so RT shaders see exact Frame N GPU-skinned vertices.
    let skip_sw_tree = hw_rt_skip_sw_bvh();
    let gpu_refit_on = !force_cpu && gpu_refit_active();
    if is_update {
        if !gpu_refit_on {
            bs.blas_gpu_refit_fb[3].fetch_add(1, Ordering::Relaxed);
        } else {
            let src_va = if e.src_va != 0 { e.src_va } else { e.dest_va };
            let meta_opt = built_blas_meta().read().ok().and_then(|m| m.get(&src_va).cloned());
            let meta_valid = meta_opt.and_then(|m| {
                if m.nleaf == 0 || (m.nbox == 0 && !skip_sw_tree) || m.total_bytes < 64 {
                    return None;
                }
                // If `src_va`'s header slice is explicitly armed `PAGE_NOACCESS` AND
                // `m.gpu_refit_owned` confirms our own GPU BVH refit still owns this BLAS
                // (invalidated on any non-BVH GPU write or free), skip `read_gpu_bytes_zc` so we
                // never fault and stall the BVH worker pool waiting for the in-flight GPU frame!
                if !(m.gpu_refit_owned && crate::mirror_sync::is_host_va_gpu_noaccess_slice(src_va, 4)) {
                    if crate::mirror_sync::is_host_va_gpu_noaccess_slice(src_va, 4) {
                        bs.noaccess_hits[2].fetch_add(1, Ordering::Relaxed);
                    }
                    let live_magic = read_gpu_bytes_zc(rt, src_va, 4).map(|b| read_u32(&b, 0));
                    if !gpu_refit_src_magic_valid(live_magic, m.oop_gpu_written) {
                        if let Ok(mut map) = built_blas_meta().write() {
                            map.remove(&src_va);
                        }
                        return None;
                    }
                }
                Some(m)
            });
            if let Some(meta) = meta_valid {
                match resolve_entry_gpu_geoms(rt, &e.geoms, &meta.geoms) {
                    Err(reason) => {
                        bs.blas_gpu_refit_fb[reason].fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(gpu_geoms) => {
                        let span = meta.total_bytes as u64;
                        let dst_gva_opt = resolve_as_write_guest_va(rt, e.dest_va, span, "bvh_blas_dest");
                        let src_gva_opt = if src_va == e.dest_va {
                            dst_gva_opt
                        } else {
                            resolve_as_read_guest_va(rt, src_va, span, "bvh_blas_src")
                        };
                        if let (Some(dst_gva), Some(src_gva)) = (dst_gva_opt, src_gva_opt)
                            && (dst_gva & 0xFF) == 0
                            && (src_gva & 0xFF) == 0
                        {
                            let mut hw_act = BlasBuildHwAction::None;
                            let mut can_use_gpu_refit = true;
                            if hamlet_vk::hw_rt::hw_rt_enabled() && is_hw_blas_evicted(src_gva) {
                                if let Some(rebuilt) = rebuild_evicted_hw_blas(rt, src_va, src_gva, true) {
                                    hw_act = BlasBuildHwAction::Build(rebuilt);
                                } else {
                                    can_use_gpu_refit = false;
                                }
                            }
                            if can_use_gpu_refit {
                                if e.dest_va != src_va {
                                    let mut dst_meta = meta.clone();
                                    dst_meta.guest_va = dst_gva;
                                    dst_meta.oop_gpu_written = true;
                                    dst_meta.gpu_refit_owned = true;
                                    insert_built_blas_meta(e.dest_va, dst_meta);
                                } else if !meta.gpu_refit_owned
                                    && let Ok(mut map) = built_blas_meta().write()
                                    && let Some(entry) = map.get_mut(&e.dest_va)
                                {
                                    entry.gpu_refit_owned = true;
                                }
                                let mut v16_cnt = 0u64;
                                let mut v6_cnt = 0u64;
                                for g in &e.geoms {
                                    if g.vertex_format == 16 {
                                        v16_cnt += 1;
                                    } else if g.vertex_format == 6 {
                                        v6_cnt += 1;
                                    }
                                }
                                write_postbuild_descs(rt, &e.postbuilds, meta.aligned_bytes);
                                bs.blas_gpu_refits.fetch_add(1, Ordering::Relaxed);
                                bs.blas_refits.fetch_add(1, Ordering::Relaxed);
                                bs.blas_v16_geoms.fetch_add(v16_cnt, Ordering::Relaxed);
                                bs.blas_v6_geoms.fetch_add(v6_cnt, Ordering::Relaxed);
                                bs.blas_total_leaves.fetch_add(meta.nleaf as u64, Ordering::Relaxed);
                                bs.blas_bytes.fetch_add(meta.total_bytes as u64, Ordering::Relaxed);
                                bs.blas_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                                return (
                                    Some(hamlet_vk::BlasRefitJob {
                                        dst_gva,
                                        src_gva,
                                        leaf_off: meta.leaf_off,
                                        int_off: meta.int_off,
                                        parents_off: meta.parents_off,
                                        nleaf: meta.nleaf,
                                        nbox: meta.nbox,
                                        geoms: gpu_geoms,
                                    }),
                                    hw_act,
                                );
                            }
                        } else {
                            bs.blas_gpu_refit_fb[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            } else {
                bs.blas_gpu_refit_fb[1].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let mut v16_cnt = 0u64;
    let mut v6_cnt = 0u64;
    let cached_geoms: Vec<CachedGeom> = e
        .geoms
        .iter()
        .map(|&g| {
            if g.vertex_format == 16 {
                v16_cnt += 1;
            } else if g.vertex_format == 6 {
                v6_cnt += 1;
            }
            CachedGeom::from_runtime(rt, g)
        })
        .collect();
    bs.blas_v16_geoms.fetch_add(v16_cnt, Ordering::Relaxed);
    bs.blas_v6_geoms.fetch_add(v6_cnt, Ordering::Relaxed);

    // Fast O(N) AABB refit when `PERFORM_UPDATE` (`0x20`) is set and the source BLAS is a
    // compatible Hamlet-built `BUILT_AS_MAGIC` tree. Always refit into the thread-local
    // `BLAS_SCRATCH.out` buffer (never creating `&mut [u8]` over live guest memory, so concurrent
    // title writes or partial refit fallbacks can never corrupt the tree or race with refit reads),
    // then publish host + ReBAR VRAM atomically via `write_gpu_bytes`.
    let mut built_info: Option<BuiltBlasInfo> = None;
    let mut hw_action = BlasBuildHwAction::None;
    let hw_rt_on = hamlet_vk::hw_rt::hw_rt_enabled();
    let allow_upd = (e.flags & BUILD_FLAG_ALLOW_UPDATE) != 0;
    let mut was_empty_inplace = false;
    if is_update {
        let src_va = if e.src_va != 0 { e.src_va } else { e.dest_va };
        let mut fb_idx = 0usize; // 0 = no_hdr
        if let Some(hdr) = read_gpu_bytes_zc(rt, src_va, 64) {
            let magic = read_u32(&hdr, 0x00);
            if magic == BUILT_AS_MAGIC {
                let total_bytes = (read_u32(&hdr, 0x04) as usize).saturating_mul(64);
                let nleaf = read_u32(&hdr, 0x0C);
                if nleaf == 0 {
                    fb_idx = 3;
                    if src_va == e.dest_va {
                        was_empty_inplace = true;
                    }
                } else if (64..=(64 << 20)).contains(&total_bytes) {
                    if let Some(src_bytes) = read_gpu_bytes_zc(rt, src_va, total_bytes) {
                        BLAS_SCRATCH.with(|cell| {
                            let mut scratch = cell.borrow_mut();
                            let s = &mut *scratch;
                            s.out_buf.clear();
                            s.out_buf.extend_from_slice(&src_bytes);
                            match refit_blas_bytes_with_scratch(&mut s.out_buf, &cached_geoms, &mut s.leaf_aabbs, &mut s.node_aabbs) {
                                Ok(info) => {
                                    let _ = write_gpu_bytes(rt, e.dest_va, &s.out_buf);
                                    if hw_rt_on
                                        && let Some(gva) = resolve_as_write_guest_va(rt, e.dest_va, s.out_buf.len() as u64, "bvh_blas_dest")
                                            .or_else(|| rt.gpu.guest_va_high_ok(e.dest_va, "bvh_blas_dest"))
                                        && let Some(job) = hw_blas_job_from_guest_blas(gva, &s.out_buf, allow_upd)
                                    {
                                        hw_action = BlasBuildHwAction::Build(job);
                                    }
                                    built_info = Some(info);
                                }
                                Err(r) => fb_idx = r as usize,
                            }
                        });
                    } else {
                        fb_idx = 2; // read_gpu_bytes(total_bytes) failed
                    }
                } else {
                    fb_idx = 2; // bad total_bytes
                }
            } else {
                fb_idx = 1; // bad magic (e.g. 0 or dehydrated)
                let oop = src_va != e.dest_va;
                let bucket = match (magic, oop) {
                    (0, false) => 0,
                    (0, true) => 1,
                    (DEHYDRATED_BLAS_MAGIC, false) => 2,
                    (DEHYDRATED_BLAS_MAGIC, true) => 3,
                    _ => 4,
                };
                bs.blas_bad_magic_hist[bucket].fetch_add(1, Ordering::Relaxed);
            }
        }
        if built_info.is_some() {
            bs.blas_refits.fetch_add(1, Ordering::Relaxed);
        } else {
            bs.blas_refit_fallbacks.fetch_add(1, Ordering::Relaxed);
            bs.blas_refit_fb_reasons[fb_idx].fetch_add(1, Ordering::Relaxed);
        }
    }

    let info = match built_info {
        Some(info) => info,
        None => {
            let fast_split = (e.flags & (BUILD_FLAG_ALLOW_UPDATE | BUILD_FLAG_PREFER_FAST_BUILD | BUILD_FLAG_PERFORM_UPDATE)) != 0;
            let keep_degenerate = (e.flags & (BUILD_FLAG_ALLOW_UPDATE | BUILD_FLAG_PERFORM_UPDATE)) != 0;
            BLAS_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let info = build_blas_into_scratch_opts(&cached_geoms, fast_split, keep_degenerate, skip_sw_tree, &mut scratch);
                // If an in-place update started from an empty BLAS and is still empty, `dest_va`
                // already holds the exact 64-byte empty header — skip the redundant write.
                if !(was_empty_inplace && (info.num_tris == 0 || !Aabb::from_slice(info.root_aabb).is_valid())) {
                    let gva_opt = resolve_as_write_guest_va(rt, e.dest_va, scratch.out_buf.len() as u64, "bvh_blas_dest")
                        .or_else(|| rt.gpu.guest_va_high_ok(e.dest_va, "bvh_blas_dest"));
                    let _ = write_gpu_bytes(rt, e.dest_va, &scratch.out_buf);
                    if hw_rt_on
                        && let Some(gva) = gva_opt
                        && let Some(job) = hw_blas_job_from_guest_blas(gva, &scratch.out_buf, allow_upd)
                    {
                        hw_action = BlasBuildHwAction::Build(job);
                    }
                }
                info
            })
        }
    };
    write_postbuild_descs(rt, &e.postbuilds, info.aligned_bytes);

    if info.num_tris == 0 || !Aabb::from_slice(info.root_aabb).is_valid() {
        bs.blas_empty.fetch_add(1, Ordering::Relaxed);
    } else {
        bs.blas_total_tris.fetch_add(info.num_tris as u64, Ordering::Relaxed);
        bs.blas_total_leaves.fetch_add(info.num_leaves as u64, Ordering::Relaxed);
        bs.blas_paired_leaves.fetch_add(info.paired_leaves as u64, Ordering::Relaxed);
    }
    bs.blas_bytes.fetch_add(info.total_bytes as u64, Ordering::Relaxed);
    bs.blas_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);

    // Update CPU side-table for built BLASes and schedule an immediate Frame-0 GPU refit for
    // `ALLOW_UPDATE` `vtx_fmt=6` GPU-skinned BLASes so even Frame 0 sees exact GPU-skinned vertices.
    let mut frame0_gpu_job: Option<hamlet_vk::BlasRefitJob> = None;
    let dst_gva_opt = resolve_as_write_guest_va(rt, e.dest_va, info.total_bytes as u64, "bvh_blas_dest");
    if info.num_leaves > 0 && (info.num_box32 > 0 || skip_sw_tree)
        && let Some(dst_gva) = dst_gva_opt
    {
        let last_aabb = if Aabb::from_slice(info.root_aabb).is_valid() {
            info.root_aabb
        } else {
            [0.0f32; 6]
        };
        let geom_metas = build_geom_metas(&cached_geoms);
        let has_skinned_v6 = e.geoms.iter().any(|g| g.vertex_format == 6);
        if !is_update
            && (e.flags & BUILD_FLAG_ALLOW_UPDATE) != 0
            && has_skinned_v6
            && gpu_refit_on
            && (dst_gva & 0xFF) == 0
            && let Ok(gpu_geoms) = resolve_entry_gpu_geoms(rt, &e.geoms, &geom_metas)
        {
            bs.blas_gpu_refits.fetch_add(1, Ordering::Relaxed);
            frame0_gpu_job = Some(hamlet_vk::BlasRefitJob {
                dst_gva,
                src_gva: dst_gva,
                leaf_off: info.leaf_off,
                int_off: info.int_off,
                parents_off: info.parents_off,
                nleaf: info.num_leaves,
                nbox: info.num_box32,
                geoms: gpu_geoms,
            });
        }
        insert_built_blas_meta(
            e.dest_va,
            BuiltBlasMeta {
                guest_va: dst_gva,
                total_bytes: info.total_bytes as u32,
                aligned_bytes: info.aligned_bytes,
                leaf_off: info.leaf_off,
                int_off: info.int_off,
                parents_off: info.parents_off,
                root_ptr: info.root_ptr,
                nleaf: info.num_leaves,
                nbox: info.num_box32,
                last_aabb,
                geoms: geom_metas,
                oop_gpu_written: false,
                gpu_refit_owned: frame0_gpu_job.is_some(),
                is_rehyd: false,
            },
        );
    } else if let Ok(mut map) = built_blas_meta().write() {
        map.remove(&e.dest_va);
    }

    if bvh_trace_enabled() {
        let log_idx = {
            let mut s = stats().lock().unwrap();
            if s.build_blas_exec_logged < 12 {
                s.build_blas_exec_logged += 1;
                Some(s.build_blas_exec_logged)
            } else {
                None
            }
        };
        if let Some(idx) = log_idx {
            eprintln!(
                "[hamlet-bvh] BuildBlasExec #{idx} (frame={}): dest={} flags={:#x} geoms={} tris={} leaves={} (paired={}) box32={} bytes={:#x} root={:#x} aabb=[{:.2},{:.2},{:.2}..{:.2},{:.2},{:.2}] pb={}",
                crate::vk_bridge::present_count(),
                describe_va(rt, e.dest_va),
                e.flags,
                cached_geoms.len(),
                info.num_tris,
                info.num_leaves,
                info.paired_leaves,
                info.num_box32,
                info.total_bytes,
                info.root_ptr,
                info.root_aabb[0], info.root_aabb[1], info.root_aabb[2],
                info.root_aabb[3], info.root_aabb[4], info.root_aabb[5],
                e.postbuilds.len(),
            );
        }
    }
    (frame0_gpu_job, hw_action)
}

/// Execute one TLAS build entry from `BuildRaytracingAccelerationStructureBatched2X`.
/// Returns `(Option<TlasRefitJob>, Vec<HwBlasBuildJob>, Option<HwTlasBuildJob>)` where the middle
/// `Vec` holds any evicted hardware BLASes lazily rebuilt from guest memory for this TLAS.
fn execute_build_tlas(
    rt: &D3D12XRuntime,
    e: &BuildEntry,
    force_cpu: bool,
) -> (
    Option<hamlet_vk::TlasRefitJob>,
    Vec<hamlet_vk::hw_rt::HwBlasBuildJob>,
    Option<hamlet_vk::hw_rt::HwTlasBuildJob>,
) {
    let t0 = Instant::now();
    let bs = build_stats();
    bs.tlas_builds.fetch_add(1, Ordering::Relaxed);
    if e.dest_va == 0 {
        bs.tlas_empty.fetch_add(1, Ordering::Relaxed);
        return (None, Vec::new(), None);
    }

    let n = (e.num_descs as usize).min(1 << 20);
    bs.tlas_input_instances.fetch_add(n as u64, Ordering::Relaxed);

    let mut active = Vec::with_capacity(n);
    let mut blas_cache: HashMap<u64, Option<(u64, u32, Aabb, bool)>> = HashMap::with_capacity(256);
    let mut rehyd_cnt = 0u64;
    let mut built_cnt = 0u64;
    let mut skipped_cnt = 0u64;

    if n > 0 && e.p_descs != 0 {
        let mut process_raw_inst = |i: usize, raw_d: Option<&[u8]>| {
            let Some(d) = raw_d else {
                skipped_cnt += 1;
                return;
            };
            let id_and_mask = read_u32(d, 0x30);
            let mask = (id_and_mask >> 24) as u8;
            let blas_va = read_u64(d, 0x38);
            if mask == 0 || blas_va == 0 {
                skipped_cnt += 1;
                return;
            }
            let cached = *blas_cache.entry(blas_va).or_insert_with(|| resolve_blas_header(rt, blas_va));
            let Some((blas_gva, blas_root, blas_aabb, is_rehyd)) = cached else {
                skipped_cnt += 1;
                return;
            };
            let mut o2w = [0.0f32; 12];
            for (k, slot) in o2w.iter_mut().enumerate() {
                *slot = read_f32(d, k * 4);
            }
            let Some((w2o_t, w2o_m, is_trans_only)) = invert_transform_3x4(&o2w) else {
                skipped_cnt += 1;
                return;
            };
            let world_aabb = blas_aabb.transform_3x4(&o2w);
            if !world_aabb.is_valid() {
                skipped_cnt += 1;
                return;
            }
            let contrib_and_flags = read_u32(d, 0x34);
            if is_rehyd {
                rehyd_cnt += 1;
            } else {
                built_cnt += 1;
            }
            active.push(ResolvedInstance {
                object_to_world: o2w,
                id_and_mask,
                contrib_and_flags,
                blas_root_ptr: blas_root,
                blas_guest_va: blas_gva,
                w2o_translation: w2o_t,
                w2o_matrix_3x3: w2o_m,
                is_translation_only: is_trans_only,
                instance_index: i as u32,
                world_aabb: world_aabb.to_slice(),
            });
        };

        if e.descs_layout == ELEMENTS_LAYOUT_ARRAY_OF_POINTERS {
            if crate::mirror_sync::is_host_va_gpu_noaccess_slice(e.p_descs, (n * 8) as u64) {
                bs.noaccess_hits[1].fetch_add(1, Ordering::Relaxed);
            }
            if let Some((ptrs, _)) = read_gpu_bytes(rt, e.p_descs, n * 8) {
                for i in 0..n {
                    let p = read_u64(&ptrs, i * 8);
                    let raw_d = read_gpu_bytes(rt, p, 64).map(|(d, _)| d);
                    process_raw_inst(i, raw_d.as_deref());
                }
            }
        } else {
            if crate::mirror_sync::is_host_va_gpu_noaccess_slice(e.p_descs, (n * 64) as u64) {
                bs.noaccess_hits[1].fetch_add(1, Ordering::Relaxed);
            }
            if let Some((raw, _)) = read_gpu_bytes(rt, e.p_descs, n * 64) {
                for i in 0..n {
                    process_raw_inst(i, Some(&raw[i * 64..(i + 1) * 64]));
                }
            }
        }
    }

    let (bytes, info) = build_tlas_bytes_opts(&active, hw_rt_skip_sw_bvh());
    let tlas_gva_opt = resolve_as_write_guest_va(rt, e.dest_va, bytes.len() as u64, "bvh_tlas_dest");
    let _ = write_gpu_bytes(rt, e.dest_va, &bytes);
    write_postbuild_descs(rt, &e.postbuilds, info.aligned_bytes);

    if info.active_instances == 0 {
        bs.tlas_empty.fetch_add(1, Ordering::Relaxed);
    }
    bs.tlas_active_instances.fetch_add(info.active_instances as u64, Ordering::Relaxed);
    bs.tlas_rehyd_instances.fetch_add(rehyd_cnt, Ordering::Relaxed);
    bs.tlas_built_instances.fetch_add(built_cnt, Ordering::Relaxed);
    bs.tlas_skipped_instances.fetch_add(skipped_cnt, Ordering::Relaxed);
    bs.tlas_bytes.fetch_add(info.total_bytes as u64, Ordering::Relaxed);
    let us = t0.elapsed().as_micros() as u64;
    bs.tlas_us.fetch_add(us, Ordering::Relaxed);

    if bvh_trace_enabled() {
        let log_idx = {
            let mut s = stats().lock().unwrap();
            if s.build_tlas_exec_logged < 12 {
                s.build_tlas_exec_logged += 1;
                Some(s.build_tlas_exec_logged)
            } else {
                None
            }
        };
        if let Some(idx) = log_idx {
            eprintln!(
                "[hamlet-bvh] BuildTlasExec #{idx} (frame={}): dest={} flags={:#x} in={n} active={} (built={built_cnt} rehyd={rehyd_cnt} skip={skipped_cnt}) box32={} bytes={:#x} root={:#x} us={us} aabb=[{:.1},{:.1},{:.1}..{:.1},{:.1},{:.1}]",
                crate::vk_bridge::present_count(),
                describe_va(rt, e.dest_va),
                e.flags,
                info.active_instances,
                info.num_box32,
                info.total_bytes,
                info.root_ptr,
                info.root_aabb[0], info.root_aabb[1], info.root_aabb[2],
                info.root_aabb[3], info.root_aabb[4], info.root_aabb[5],
            );
        }
    }
    let mut hw_rebuilt_blases: Vec<hamlet_vk::hw_rt::HwBlasBuildJob> = Vec::new();
    let hw_tlas = if hamlet_vk::hw_rt::hw_rt_enabled()
        && let Some(tlas_gva) = tlas_gva_opt.or_else(|| rt.gpu.guest_va_high_ok(e.dest_va, "bvh_tlas_dest"))
    {
        // Lazily rebuild any BLAS referenced by this TLAS that `HwRtManager` previously evicted
        // (via guest-page unmap or two-stage idle eviction).
        if let Some(evicted_arc) = evicted_hw_blas_handle() {
            let mut to_rebuild: Vec<(u64, u64, bool)> = Vec::new();
            {
                let evicted = evicted_arc.read().unwrap_or_else(|e| e.into_inner());
                if !evicted.is_empty() {
                    let mut seen_gvas: HashSet<u64> = HashSet::new();
                    for (&blas_va, entry) in &blas_cache {
                        if let Some((blas_gva, _, _, is_rehyd)) = *entry
                            && evicted.contains(&blas_gva)
                            && seen_gvas.insert(blas_gva)
                        {
                            to_rebuild.push((blas_va, blas_gva, is_rehyd));
                        }
                    }
                }
            }
            for (blas_va, blas_gva, is_rehyd) in to_rebuild {
                let allow_update = !is_rehyd
                    && built_blas_meta()
                        .read()
                        .ok()
                        .is_some_and(|m| m.contains_key(&blas_va));
                if let Some(job) = rebuild_evicted_hw_blas(rt, blas_va, blas_gva, allow_update) {
                    hw_rebuilt_blases.push(job);
                }
            }
        }
        let instances = active
            .iter()
            .map(|inst| hamlet_vk::hw_rt::HwTlasInstance {
                transform: inst.object_to_world,
                id_and_mask: inst.id_and_mask,
                contrib_and_flags: inst.contrib_and_flags,
                blas_guest_va: inst.blas_guest_va,
            })
            .collect();
        Some(hamlet_vk::hw_rt::HwTlasBuildJob {
            dst_gva: tlas_gva,
            guest_bytes: bytes.len() as u64,
            leaf_off: info.leaf_off,
            instances,
        })
    } else {
        None
    };
    let refit_job = if !force_cpu
        && gpu_refit_active()
        && info.num_box32 > 0
        && built_cnt > 0
        && let Some(tlas_gva) = tlas_gva_opt
        && (tlas_gva & 0xFF) == 0
    {
        bs.tlas_gpu_refits.fetch_add(1, Ordering::Relaxed);
        Some(hamlet_vk::TlasRefitJob {
            tlas_gva,
            leaf_off: info.leaf_off,
            int_off: info.int_off,
            parents_off: info.parents_off,
            nbox: info.num_box32,
        })
    } else {
        None
    };
    (refit_job, hw_rebuilt_blases, hw_tlas)
}

/// Execute one `RehydrateEntry` against live runtime memory (at `ExecuteCommandLists` time).
fn execute_rehydrate_entry(rt: &D3D12XRuntime, e: &RehydrateEntry) -> Option<hamlet_vk::hw_rt::HwBlasBuildJob> {
    let t0 = Instant::now();
    let rs = rehydrate_stats();
    rs.entries_total.fetch_add(1, Ordering::Relaxed);

    if crate::mirror_sync::is_host_va_gpu_noaccess_slice(e.dest_va, 64) {
        build_stats().noaccess_hits[4].fetch_add(1, Ordering::Relaxed);
    }
    let (target_va, hdr) = match read_gpu_bytes(rt, e.dest_va, 64) {
        Some((h, _)) => (e.dest_va, h),
        None => match (e.cpu_ptr != 0).then(|| read_gpu_bytes(rt, e.cpu_ptr, 64)).flatten() {
            Some((h, _)) => (e.cpu_ptr, h),
            None => {
                rs.entries_skipped.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        },
    };

    let magic = read_u32(&hdr, 0x00);
    let total_chunks = read_u32(&hdr, 0x04) as usize;
    let total_bytes = total_chunks.saturating_mul(64);
    if magic != DEHYDRATED_BLAS_MAGIC || total_bytes < 128 || total_bytes > (64 << 20) {
        rs.entries_skipped.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let Some((mut buf, mem_kind)) = read_gpu_bytes(rt, target_va, total_bytes) else {
        rs.entries_skipped.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let dst_gva_opt = rt
        .gpu
        .guest_va_range_high_ok(target_va, total_bytes as u64, "bvh_rehydrate_dest")
        .or_else(|| rt.gpu.guest_va_high_ok(target_va, "bvh_rehydrate_dest"));
    if let Ok(mut map) = built_blas_meta().write() {
        map.remove(&target_va);
        if e.dest_va != 0 {
            map.remove(&e.dest_va);
        }
        if e.cpu_ptr != 0 {
            map.remove(&e.cpu_ptr);
        }
    }
    let trailer_tail = read_gpu_bytes(rt, target_va.saturating_add(total_bytes as u64), 64).map(|(b, _)| b);

    let cached_geoms: Vec<CachedGeom> = e.geoms.iter().map(|&g| CachedGeom::from_runtime(rt, g)).collect();
    let pre_diag = if bvh_trace_enabled() {
        let s = stats().lock().unwrap();
        if s.rehydrate_non_soa_logged < 5 || s.rehydrate_zero_leaf_logged < 5 {
            let hdr64 = buf[..64].to_vec();
            let leaf_off = read_u32(&hdr64, 0x34) as usize;
            let int_off = read_u32(&hdr64, 0x28) as usize;
            let root_ptr = read_u32(&hdr64, 0x30);
            let root_off = ((root_ptr >> 3) as usize) << 6;
            let slice64 = |off: usize| -> Vec<u8> {
                if off < buf.len() { buf[off..(off + 64).min(buf.len())].to_vec() } else { Vec::new() }
            };
            let leaf128 = if leaf_off < buf.len() { buf[leaf_off..(leaf_off + 128).min(buf.len())].to_vec() } else { Vec::new() };
            let tail128 = buf[total_bytes.saturating_sub(128)..total_bytes].to_vec();
            Some((hdr64, leaf128, slice64(int_off), slice64(root_off), tail128))
        } else {
            None
        }
    } else {
        None
    };
    let skip_sw_tree = hw_rt_skip_sw_bvh();
    let leaf_off_hdr = read_u32(&hdr, 0x34) as usize;
    let nleaf_hdr = read_u32(&hdr, 0x0C) as usize;
    let root_ptr_hdr = read_u32(&hdr, 0x30);
    let root_off_hdr = ((root_ptr_hdr >> 3) as usize) << 6;
    match rehydrate_blas_slice_with_trailer_opts(&mut buf, trailer_tail.as_deref(), &cached_geoms, skip_sw_tree) {
        Ok(out) => {
            if out.already_hydrated {
                rs.entries_already_hydrated.fetch_add(1, Ordering::Relaxed);
                cache_blas_header_meta(target_va, dst_gva_opt.unwrap_or(0), total_bytes as u32, &buf, true);
                if hamlet_vk::hw_rt::hw_rt_enabled()
                    && let Some(gva) = dst_gva_opt
                    && let Some(job) = hw_blas_job_from_guest_blas(gva, &buf, false)
                {
                    return Some(job);
                }
                return None;
            }
            let write_ok = if skip_sw_tree {
                // `rehydrate_blas_slice_with_trailer_opts` already validated `leaf_off + nleaf * 64 <= int_off <= total_bytes`.
                let leaf_end = leaf_off_hdr.checked_add(nleaf_hdr.saturating_mul(64)).unwrap_or(buf.len());
                debug_assert!(leaf_end <= buf.len());
                // Write the root idempotency sentinel FIRST so a partial failure never leaves
                // `hdr[0x3C] == 0` with compressed interior bytes (which would re-decode hydrated leaves).
                let mut ok = true;
                if root_off_hdr >= leaf_end && root_off_hdr + 4 <= buf.len() {
                    ok = write_gpu_bytes(rt, target_va + root_off_hdr as u64, &buf[root_off_hdr..root_off_hdr + 4]);
                }
                if ok {
                    ok = write_gpu_bytes(rt, target_va, &buf[..leaf_end]);
                }
                ok
            } else {
                write_gpu_bytes(rt, target_va, &buf)
            };
            if !write_ok {
                rs.entries_skipped.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            cache_blas_header_meta(target_va, dst_gva_opt.unwrap_or(0), total_bytes as u32, &buf, true);
            let n_hyd = rs.entries_hydrated.fetch_add(1, Ordering::Relaxed) + 1;
            if out.soa_unpacked {
                rs.entries_soa_unpacked.fetch_add(1, Ordering::Relaxed);
            }
            rs.total_leaves.fetch_add(out.leaf_count as u64, Ordering::Relaxed);
            rs.total_paired_leaves.fetch_add(out.paired_leaves as u64, Ordering::Relaxed);
            rs.total_want_paired_leaves.fetch_add(out.want_paired_leaves as u64, Ordering::Relaxed);
            rs.total_zero_leaves.fetch_add(out.zero_fallback_leaves as u64, Ordering::Relaxed);
            rs.total_box16.fetch_add(out.interior_box16 as u64, Ordering::Relaxed);
            rs.total_box32.fetch_add(out.interior_box32 as u64, Ordering::Relaxed);
            rs.total_bytes.fetch_add(out.total_bytes as u64, Ordering::Relaxed);
            rs.total_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);

            if bvh_trace_enabled() {
                let fmt_dw = |b: &[u8]| -> String {
                    b.chunks_exact(4).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect::<Vec<_>>().join(" ")
                };
                if !out.soa_unpacked {
                    let idx = {
                        let mut s = stats().lock().unwrap();
                        if s.rehydrate_non_soa_logged < 5 {
                            s.rehydrate_non_soa_logged += 1;
                            Some(s.rehydrate_non_soa_logged)
                        } else {
                            None
                        }
                    };
                    if let (Some(idx), Some((hdr64, _, int64, root64, tail128))) = (idx, &pre_diag) {
                        let extra_tail = read_gpu_bytes(rt, target_va.saturating_add(total_bytes as u64 + 64), 64).map(|(b, _)| b);
                        eprintln!(
                            "[hamlet-bvh] NON-SOA #{idx}: dest={} tot={:#x} nleaf={} geoms={} root={:#x} reason={} zero={} box16={} box32={}",
                            describe_va(rt, target_va), total_bytes, out.leaf_count, cached_geoms.len(), out.root_ptr, out.soa_reject_reason, out.zero_fallback_leaves, out.interior_box16, out.interior_box32
                        );
                        eprintln!("[hamlet-bvh]   hdr[00..40]: [{}]", fmt_dw(hdr64));
                        eprintln!("[hamlet-bvh]   int[00..40]: [{}]", fmt_dw(int64));
                        eprintln!("[hamlet-bvh]   root[00..40]: [{}]", fmt_dw(root64));
                        eprintln!("[hamlet-bvh]   tot-80..tot: [{}]", fmt_dw(tail128));
                        eprintln!("[hamlet-bvh]   tot..tot+40: [{}]", trailer_tail.as_deref().map(&fmt_dw).unwrap_or_else(|| "UNREADABLE".into()));
                        eprintln!("[hamlet-bvh]   tot+40..+80: [{}]", extra_tail.as_deref().map(&fmt_dw).unwrap_or_else(|| "UNREADABLE".into()));
                    }
                }
                if out.zero_fallback_leaves > 0 {
                    let idx = {
                        let mut s = stats().lock().unwrap();
                        if s.rehydrate_zero_leaf_logged < 5 {
                            s.rehydrate_zero_leaf_logged += 1;
                            Some(s.rehydrate_zero_leaf_logged)
                        } else {
                            None
                        }
                    };
                    if let (Some(idx), Some((hdr64, leaf128, _, _, _))) = (idx, &pre_diag) {
                        let leaf_off = read_u32(hdr64, 0x34) as usize;
                        let int_off = read_u32(hdr64, 0x28) as usize;
                        eprintln!(
                            "[hamlet-bvh] ZERO-LEAF #{idx}: dest={} tot={:#x} leaf_off={:#x} int_off={:#x} nleaf={} zero={}/{} paired={}/{} geoms={} soa={}({})",
                            describe_va(rt, target_va), total_bytes, leaf_off, int_off, out.leaf_count, out.zero_fallback_leaves, out.leaf_count, out.paired_leaves, out.want_paired_leaves, cached_geoms.len(), out.soa_unpacked, out.soa_reject_reason
                        );
                        eprintln!("[hamlet-bvh]   hdr[00..40]: [{}]", fmt_dw(hdr64));
                        eprintln!("[hamlet-bvh]   leaf_raw[00..80]: [{}]", fmt_dw(leaf128));
                        for (gi, g) in cached_geoms.iter().take(4).enumerate() {
                            let ib_head = &g.ib[..g.ib.len().min(32)];
                            eprintln!(
                                "[hamlet-bvh]   g[{gi}]: type={} flags={:#x} ifmt={} vfmt={} icnt={} vcnt={} prims={} stride={:#x} ib_len={} vb_len={} meshlet={} v16q={} ib_hdr=[{}]",
                                g.desc.geom_type, g.desc.flags, g.desc.index_format, g.desc.vertex_format, g.desc.index_count, g.desc.vertex_count, g.prim_count(), g.stride, g.ib.len(), g.vb.len(), g.meshlet.is_some(), g.v16_quant.is_some(), fmt_dw(ib_head)
                            );
                        }
                        // Also print first 4 hydrated leaf metadata slots `[+0x30..+0x3C]` and check first 4 raw SoA leaves.
                        let mut fail_s = String::new();
                        for li in 0..(out.leaf_count as usize).min(128) {
                            let ldst = leaf_off + li * 64;
                            let m30 = read_u32(&buf, ldst + 0x30);
                            let p0 = read_u32(&buf, ldst + 0x34);
                            let p1 = read_u32(&buf, ldst + 0x38);
                            let v0x = read_f32(&buf, ldst);
                            let v1x = read_f32(&buf, ldst + 12);
                            let v2x = read_f32(&buf, ldst + 24);
                            if v0x == 0.0 && v1x == 0.0 && v2x == 0.0 {
                                let gidx = m30 >> 8;
                                let why = match cached_geoms.get(gidx as usize) {
                                    None => "gidx-oob",
                                    Some(g) => match g.tri_indices(p0) {
                                        None => "tri-none",
                                        Some(ix) => if ix.iter().any(|&vi| g.vertex_pos(vi, Vtx8Mode::U24U24U16InAabb, out.hdr_aabb).is_none()) { "vtx-none" } else { "actually-zero" },
                                    },
                                };
                                fail_s.push_str(&format!(" [{li}:g={gidx} p0={p0} p1={p1:#x} {why}]"));
                                if fail_s.len() > 220 { break; }
                            }
                        }
                        eprintln!("[hamlet-bvh]   first zero leaves:{fail_s}");
                    }
                }
                let log_idx = {
                    let mut s = stats().lock().unwrap();
                    if s.rehydrate_exec_logged < 16 {
                        s.rehydrate_exec_logged += 1;
                        Some(s.rehydrate_exec_logged)
                    } else {
                        None
                    }
                };
                if let Some(idx) = log_idx {
                    eprintln!(
                        "[hamlet-bvh] RehydrateExec #{idx} (total={n_hyd}, frame={}): dest={} ({mem_kind}) bytes={:#x} geoms={} leaves={} (paired={}/{}, zero={}) box16={} box32={} soa={} root={:#x} mode={} err={:.5}",
                        crate::vk_bridge::present_count(),
                        describe_va(rt, target_va),
                        out.total_bytes,
                        cached_geoms.len(),
                        out.leaf_count,
                        out.paired_leaves,
                        out.want_paired_leaves,
                        out.zero_fallback_leaves,
                        out.interior_box16,
                        out.interior_box32,
                        out.soa_unpacked,
                        out.root_ptr,
                        out.decode_mode,
                        out.aabb_max_err,
                    );
                } else if n_hyd % 250 == 0 {
                    log_rehydrate_totals("progress");
                }
            }
            if hamlet_vk::hw_rt::hw_rt_enabled()
                && let Some(gva) = dst_gva_opt
                && let Some(job) = hw_blas_job_from_guest_blas(gva, &buf, false)
            {
                return Some(job);
            }
            None
        }
        Err(reason) => {
            rs.entries_skipped.fetch_add(1, Ordering::Relaxed);
            if bvh_trace_enabled() {
                eprintln!(
                    "[hamlet-bvh] RehydrateExec SKIPPED ({reason}): dest={} bytes={:#x}",
                    describe_va(rt, target_va),
                    total_bytes
                );
            }
            None
        }
    }
}

/// Execute `CopyRaytracingAccelerationStructure` (`mode 0 = CLONE`, `mode 1 = COMPACT`).
fn execute_copy_as(rt: &D3D12XRuntime, dst: u64, src: u64, _mode: u32) -> Vec<hamlet_vk::RecordedCmd> {
    if crate::mirror_sync::is_host_va_gpu_noaccess_slice(src, 64)
        && hamlet_vk::hw_rt::hw_rt_enabled()
        && hw_rt_skip_sw_bvh()
        && crate::sys::gpu_only_reservation_of(src as usize).is_none()
        && crate::sys::gpu_only_reservation_of(dst as usize).is_none()
        && let Some(src_meta) = built_blas_meta().read().ok().and_then(|m| m.get(&src).cloned())
        && src_meta.total_bytes >= 64
        && src_meta.root_ptr != 0
        && src_meta.root_ptr != BVH_INVALID_NODE
    {
        let total_bytes = src_meta.total_bytes as u64;
        let non_overlapping =
            src.saturating_add(total_bytes) <= dst || dst.saturating_add(total_bytes) <= src;
        if non_overlapping
            && !rt.gpu.sampled_overlaps(dst, total_bytes)
            && rt.gpu.texture_at(dst).is_none()
            && rt.gpu.guest_va_range_high_ok(src, total_bytes, "bvh_copy_src").is_some_and(|g| g != 0)
            && rt.gpu.guest_va_range_high_ok(dst, total_bytes, "bvh_copy_dst").is_some_and(|g| g != 0)
            && let Some(src_gva) = resolve_as_read_guest_va(rt, src, total_bytes, "bvh_copy_src")
                .or_else(|| rt.gpu.guest_va_high_ok(src, "bvh_copy_src"))
            && !is_hw_blas_evicted(src_gva)
            && let Some(dst_gva) = resolve_as_write_guest_va(rt, dst, total_bytes, "bvh_copy_dst")
                .or_else(|| rt.gpu.guest_va_high_ok(dst, "bvh_copy_dst"))
        {
            // Match `execute_copies_indexed` bookkeeping because `execute_bvh_ops` splices these
            // commands directly into the executed stream after `execute_copies_indexed`.
            crate::pagetrack::record_range(dst, total_bytes, crate::pagetrack::WriterKind::GpuCopy);
            invalidate_built_blas_meta_range(dst, total_bytes);
            rt.gpu.note_buffer_mirror_range(src, total_bytes, true);
            rt.gpu.note_gpu_writable_range(dst, total_bytes);
            rt.presentation.gpu_copies_queued.fetch_add(1, Ordering::Relaxed);
            let mut dst_meta = src_meta;
            dst_meta.guest_va = dst_gva;
            dst_meta.oop_gpu_written = true;
            dst_meta.gpu_refit_owned = true;
            insert_built_blas_meta(dst, dst_meta);
            build_stats().copy_as_executed.fetch_add(1, Ordering::Relaxed);
            return vec![
                hamlet_vk::RecordedCmd::CopyBuffer {
                    src_host: src,
                    dst_host: dst,
                    bytes: total_bytes,
                },
                hamlet_vk::RecordedCmd::HwRtCopyBlas { dst_gva, src_gva },
            ];
        }
    }
    if crate::mirror_sync::is_host_va_gpu_noaccess_slice(src, 64) {
        build_stats().noaccess_hits[3].fetch_add(1, Ordering::Relaxed);
    }
    let Some((hdr, _)) = read_gpu_bytes(rt, src, 64) else {
        return Vec::new();
    };
    let total_chunks = read_u32(&hdr, 0x04) as usize;
    let total_bytes = total_chunks.saturating_mul(64);
    if total_bytes < 64 || total_bytes > (64 << 20) {
        return Vec::new();
    }
    let dst_gva_opt = rt
        .gpu
        .guest_va_range_high_ok(dst, total_bytes as u64, "bvh_copy_dst")
        .or_else(|| rt.gpu.guest_va_high_ok(dst, "bvh_copy_dst"));
    if let Ok(mut map) = built_blas_meta().write() {
        map.remove(&dst);
    }
    if let Some((mut data, _)) = read_gpu_bytes(rt, src, total_bytes) {
        // Overlay live VRAM mirror pages via HOST_CACHED staging ring when newer GPU-refitted data exists.
        if let Some(pool) = rt.presentation.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            pool.overlay_mirrored_reads(src, &mut data);
        }
        if write_gpu_bytes(rt, dst, &data) {
            let is_rehyd = read_u32(&data, 0x00) == DEHYDRATED_BLAS_MAGIC;
            cache_blas_header_meta(dst, dst_gva_opt.unwrap_or(0), total_bytes as u32, &data, is_rehyd);
            build_stats().copy_as_executed.fetch_add(1, Ordering::Relaxed);
            if hamlet_vk::hw_rt::hw_rt_enabled()
                && let Some(dst_gva) = dst_gva_opt
            {
                let src_gva_opt = resolve_as_read_guest_va(rt, src, total_bytes as u64, "bvh_copy_src")
                    .or_else(|| rt.gpu.guest_va_high_ok(src, "bvh_copy_src"));
                if let Some(src_gva) = src_gva_opt
                    && !is_hw_blas_evicted(src_gva)
                {
                    return vec![hamlet_vk::RecordedCmd::HwRtCopyBlas { dst_gva, src_gva }];
                } else if let Some(job) = hw_blas_job_from_guest_blas(dst_gva, &data, false) {
                    return vec![hamlet_vk::RecordedCmd::HwRtBuildBlasBatch(vec![job])];
                }
            }
        }
    }
    Vec::new()
}

/// Worker thread count for batched BVH4 BLAS builds and `Rehydrate` batches
/// (`HAMLET_BVH_WORKERS`, default `min(cpus - 2, 8).max(1)`; `1` = single-threaded).
fn bvh_worker_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("HAMLET_BVH_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.clamp(1, 32);
            }
        }
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        cpus.saturating_sub(2).clamp(1, 16)
    })
}

#[derive(Clone, Copy)]
struct SyncFnPtr(*const (dyn Fn(usize) + Sync));
// SAFETY: only dereferenced while the caller of `WorkerPool::run` is blocked waiting on `done_cv`,
// guaranteeing the referent closure outlives every worker invocation.
unsafe impl Send for SyncFnPtr {}
unsafe impl Sync for SyncFnPtr {}

struct PoolJob {
    epoch: u64,
    count: usize,
    active_bg: usize,
    func: Option<SyncFnPtr>,
}

struct PoolShared {
    job: Mutex<PoolJob>,
    wake: Condvar,
    done_cv: Condvar,
    next: AtomicUsize,
    done: AtomicUsize,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

/// Persistent work-stealing thread pool avoiding per-batch OS thread creation and
/// `DllMain(DLL_THREAD_ATTACH/DETACH)` overhead on Windows. Panics in any worker are caught,
/// keeping every worker thread alive for future runs, and re-raised on the caller thread.
pub(crate) struct WorkerPool {
    caller: Mutex<()>,
    bg_threads: usize,
    shared: Arc<PoolShared>,
}

impl WorkerPool {
    fn new(name: &'static str, max_workers: usize) -> Self {
        let bg_threads = max_workers.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            job: Mutex::new(PoolJob { epoch: 0, count: 0, active_bg: 0, func: None }),
            wake: Condvar::new(),
            done_cv: Condvar::new(),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panic: Mutex::new(None),
        });
        let mut spawned = 0usize;
        for tid in 0..bg_threads {
            let sh = Arc::clone(&shared);
            let res = std::thread::Builder::new()
                .name(format!("{name}-{tid}"))
                .spawn(move || {
                    let mut seen_epoch = 0u64;
                    loop {
                        let (count, fptr) = {
                            let mut g = sh.job.lock().unwrap_or_else(|e| e.into_inner());
                            while g.epoch == seen_epoch {
                                g = sh.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            seen_epoch = g.epoch;
                            if tid >= g.active_bg {
                                continue;
                            }
                            (g.count, g.func)
                        };
                        struct DoneGuard<'a>(&'a PoolShared);
                        impl Drop for DoneGuard<'_> {
                            fn drop(&mut self) {
                                let prev = self.0.done.fetch_add(1, Ordering::AcqRel);
                                let g = self.0.job.lock().unwrap_or_else(|e| e.into_inner());
                                if prev + 1 >= g.active_bg {
                                    self.0.done_cv.notify_one();
                                }
                            }
                        }
                        let _guard = DoneGuard(&sh);
                        if let Some(fp) = fptr {
                            // SAFETY: caller holds `caller` lock and blocks until `done == active_bg`.
                            let f: &(dyn Fn(usize) + Sync) = unsafe { &*fp.0 };
                            loop {
                                let i = sh.next.fetch_add(1, Ordering::Relaxed);
                                if i >= count {
                                    break;
                                }
                                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i))) {
                                    sh.next.store(count, Ordering::Relaxed);
                                    let mut p = sh.panic.lock().unwrap_or_else(|e| e.into_inner());
                                    if p.is_none() {
                                        *p = Some(payload);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                });
            if res.is_ok() {
                spawned += 1;
            } else {
                break;
            }
        }
        Self { caller: Mutex::new(()), bg_threads: spawned, shared }
    }

    pub(crate) fn run(&self, max_workers: usize, count: usize, f: &(dyn Fn(usize) + Sync)) {
        let workers = max_workers.min(self.bg_threads + 1).min(count);
        if workers <= 1 {
            for i in 0..count {
                f(i);
            }
            return;
        }
        let caller = self.caller.lock().unwrap_or_else(|e| e.into_inner());
        self.run_locked(caller, workers, count, f);
    }

    /// Non-blocking variant of [`Self::run`]: if another caller already owns the pool, runs
    /// directly on the calling thread instead of head-of-line blocking behind another queue.
    pub(crate) fn run_or_inline(&self, max_workers: usize, count: usize, f: &(dyn Fn(usize) + Sync)) {
        let workers = max_workers.min(self.bg_threads + 1).min(count);
        if workers <= 1 {
            for i in 0..count {
                f(i);
            }
            return;
        }
        match self.caller.try_lock() {
            Ok(caller) => self.run_locked(caller, workers, count, f),
            Err(std::sync::TryLockError::Poisoned(p)) => self.run_locked(p.into_inner(), workers, count, f),
            Err(std::sync::TryLockError::WouldBlock) => {
                for i in 0..count {
                    f(i);
                }
            }
        }
    }

    fn run_locked(&self, _caller: std::sync::MutexGuard<'_, ()>, workers: usize, count: usize, f: &(dyn Fn(usize) + Sync)) {
        let active_bg = workers - 1;
        // Erase the borrow lifetime ONLY across the bounded window before `FinishGuard::drop`.
        let fp: *const (dyn Fn(usize) + Sync) = f;
        let fp_static: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(fp) };
        *self.shared.panic.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.shared.next.store(0, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Release);
        {
            let mut g = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            g.count = count;
            g.active_bg = active_bg;
            g.func = Some(SyncFnPtr(fp_static));
            g.epoch = g.epoch.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        struct FinishGuard<'a> {
            sh: &'a PoolShared,
            active_bg: usize,
        }
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                let mut g = self.sh.job.lock().unwrap_or_else(|e| e.into_inner());
                while self.sh.done.load(Ordering::Acquire) < self.active_bg {
                    g = self.sh.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                g.func = None;
            }
        }
        {
            let _finish = FinishGuard { sh: &self.shared, active_bg };
            loop {
                let i = self.shared.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i))) {
                    self.shared.next.store(count, Ordering::Relaxed);
                    let mut p = self.shared.panic.lock().unwrap_or_else(|e| e.into_inner());
                    if p.is_none() {
                        *p = Some(payload);
                    }
                    break;
                }
            }
        }
        if let Some(payload) = self.shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
            std::panic::resume_unwind(payload);
        }
    }
}

/// Shared persistent worker pool for parallel texture read/hash/pack in `vk_bridge.rs`.
pub(crate) fn parallel_run_tex(max_workers: usize, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static TEX_POOL: OnceLock<WorkerPool> = OnceLock::new();
    let pool = TEX_POOL.get_or_init(|| {
        let n = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(4)
            .clamp(1, 8);
        WorkerPool::new("hamlet-tex", n)
    });
    pool.run(max_workers, count, f);
}

/// Shared persistent worker pool for parallel DirectStorage decompression in `services.rs`.
/// Uses [`WorkerPool::run_or_inline`] so concurrent DirectStorage queues never head-of-line block
/// each other behind a busy pool.
pub(crate) fn parallel_run_ds(max_workers: usize, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static DS_POOL: OnceLock<WorkerPool> = OnceLock::new();
    let pool = DS_POOL.get_or_init(|| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(4)
            .clamp(1, 8);
        let n = max_workers.max(default_n).clamp(1, 12);
        WorkerPool::new("hamlet-ds", n)
    });
    pool.run_or_inline(max_workers, count, f);
}

/// Execute `f` across `items` using the persistent work-stealing BVH worker pool when
/// `items.len() >= 2` and `bvh_worker_count() > 1`, falling back to a direct loop for single items.
fn parallel_for_each<T: Sync, F: Fn(&T) + Sync>(items: &[T], f: F) {
    static BVH_POOL: OnceLock<WorkerPool> = OnceLock::new();
    let workers = bvh_worker_count().min(items.len());
    if workers <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    let pool = BVH_POOL.get_or_init(|| WorkerPool::new("hamlet-bvh", bvh_worker_count()));
    pool.run(workers, items.len(), &|i| f(&items[i]));
}

enum PendingGpuRefit {
    Blas {
        cmd_idx: usize,
        jobs: Vec<(u64, hamlet_vk::BlasRefitJob)>,
    },
    Tlas {
        cmd_idx: usize,
        dest_va: u64,
        job: hamlet_vk::TlasRefitJob,
    },
    HwRt {
        cmd_idx: usize,
        cmd: hamlet_vk::RecordedCmd,
    },
}

fn cancel_pending_gpu_refits(pending: &mut Vec<PendingGpuRefit>, pending_targets: &mut HashSet<u64>, va: u64, why: &'static str) {
    if va == 0 || !pending_targets.remove(&va) {
        return;
    }
    let mut cancelled = 0u64;
    for item in pending.iter_mut() {
        match item {
            PendingGpuRefit::Blas { jobs, .. } => {
                let before = jobs.len();
                jobs.retain(|(dst, _)| *dst != va);
                cancelled += (before - jobs.len()) as u64;
            }
            PendingGpuRefit::Tlas { dest_va, .. } => {
                if *dest_va == va {
                    *dest_va = 0;
                    cancelled += 1;
                }
            }
            PendingGpuRefit::HwRt { .. } => {}
        }
    }
    pending.retain(|item| match item {
        PendingGpuRefit::Blas { jobs, .. } => !jobs.is_empty(),
        PendingGpuRefit::Tlas { dest_va, .. } => *dest_va != 0,
        PendingGpuRefit::HwRt { .. } => true,
    });
    if cancelled > 0 {
        let total = build_stats().blas_gpu_refit_hazards[0].fetch_add(cancelled, Ordering::Relaxed) + cancelled;
        if total <= 8 {
            eprintln!("[hamlet-bvh] gpu-refit WAW hazard ({why}): cancelled {cancelled} earlier pending GPU refit(s) for va={va:#x}");
        }
    }
}

/// Execute all recorded BVH operations on a command list in strict recorded submission order
/// during `ExecuteCommandLists` (after CPU copies, before recorded GPU dispatches).
/// Returns `(orig_cmd_idx, RecordedCmd::Refit*Batch)` commands to splice directly into the
/// command stream at the exact `orig_cmd_idx` where each build was recorded (strictly after
/// Frame N GPU skinning and strictly before RT traversal).
pub fn execute_bvh_ops(rt: &D3D12XRuntime, ops: &[(usize, BvhCmd)]) -> Vec<(usize, hamlet_vk::RecordedCmd)> {
    if ops.is_empty() {
        return Vec::new();
    }
    // Pre-scan `ops` in reverse to collect every AS VA that a later CPU-only op (`CopyAs` src)
    // will read on the CPU; propagate backwards through `PERFORM_UPDATE` chains so those builds
    // take the CPU path instead of deferring to GPU refit (eliminating CPU-after-GPU RAW hazards).
    let mut force_cpu_vas: HashSet<u64> = HashSet::new();
    for (_, op) in ops.iter().rev() {
        match op {
            BvhCmd::CopyAs { dst, src, .. } => {
                force_cpu_vas.remove(dst);
                if *src != 0 {
                    force_cpu_vas.insert(*src);
                }
            }
            BvhCmd::RehydrateBatch(entries) => {
                for e in entries.iter().rev() {
                    force_cpu_vas.remove(&e.dest_va);
                    if e.cpu_ptr != 0 {
                        force_cpu_vas.remove(&e.cpu_ptr);
                    }
                }
            }
            BvhCmd::BuildBatch(entries) => {
                for e in entries.iter().rev() {
                    if force_cpu_vas.contains(&e.dest_va) {
                        if (e.flags & BUILD_FLAG_PERFORM_UPDATE) != 0 {
                            let src = if e.src_va != 0 { e.src_va } else { e.dest_va };
                            if src != 0 {
                                force_cpu_vas.insert(src);
                            }
                        } else {
                            // Full rebuild does not read prior `dest_va` contents, but this build
                            // itself must still run on CPU so the later reader sees its output;
                            // keep `dest_va` in `force_cpu_vas`.
                        }
                    }
                }
            }
        }
    }

    let mut pending: Vec<PendingGpuRefit> = Vec::new();
    let mut pending_targets: HashSet<u64> = HashSet::new();

    for (cmd_idx, op) in ops {
        let cmd_idx = *cmd_idx;
        match op {
            BvhCmd::BuildBatch(entries) => {
                build_stats().batches_executed.fetch_add(1, Ordering::Relaxed);
                let mut i = 0usize;
                while i < entries.len() {
                    if entries[i].as_type == RAYTRACING_AS_TYPE_TOP_LEVEL {
                        let dst = entries[i].dest_va;
                        let force_cpu = force_cpu_vas.contains(&dst);
                        if force_cpu {
                            let n = build_stats().blas_gpu_refit_hazards[1].fetch_add(1, Ordering::Relaxed) + 1;
                            if n <= 8 {
                                eprintln!("[hamlet-bvh] gpu-refit RAW hazard (tlas): forcing CPU path for va={dst:#x}");
                            }
                        }
                        cancel_pending_gpu_refits(&mut pending, &mut pending_targets, dst, "tlas-build");
                        let (tjob_opt, hw_rebuilt_blases, hw_tlas_opt) = execute_build_tlas(rt, &entries[i], force_cpu);
                        if !hw_rebuilt_blases.is_empty() {
                            pending.push(PendingGpuRefit::HwRt {
                                cmd_idx,
                                cmd: hamlet_vk::RecordedCmd::HwRtBuildBlasBatch(hw_rebuilt_blases),
                            });
                        }
                        if let Some(tjob) = tjob_opt {
                            pending_targets.insert(dst);
                            pending.push(PendingGpuRefit::Tlas { cmd_idx, dest_va: dst, job: tjob });
                        }
                        if let Some(hw_tlas) = hw_tlas_opt {
                            pending.push(PendingGpuRefit::HwRt {
                                cmd_idx,
                                cmd: hamlet_vk::RecordedCmd::HwRtBuildTlas(hw_tlas),
                            });
                        }
                        i += 1;
                        continue;
                    }
                    // Collect the longest consecutive run of BLAS entries whose source,
                    // destination, and postbuild VAs do not alias each other (preserving WAW/RAW/WAR).
                    let run_start = i;
                    let mut written = HashSet::new();
                    let mut read_srcs = HashSet::new();
                    while i < entries.len() && entries[i].as_type != RAYTRACING_AS_TYPE_TOP_LEVEL {
                        let dst = entries[i].dest_va;
                        let src = if (entries[i].flags & BUILD_FLAG_PERFORM_UPDATE) != 0 {
                            if entries[i].src_va != 0 { entries[i].src_va } else { dst }
                        } else {
                            0
                        };
                        let pb_conflict = entries[i].postbuilds.iter().any(|pb| {
                            pb.dest_buffer != 0
                                && (written.contains(&pb.dest_buffer) || read_srcs.contains(&pb.dest_buffer))
                        });
                        let conflicts = pb_conflict
                            || (dst != 0 && (written.contains(&dst) || read_srcs.contains(&dst)))
                            || (src != 0 && src != dst && written.contains(&src));
                        if conflicts && i > run_start {
                            break;
                        }
                        if dst != 0 {
                            written.insert(dst);
                        }
                        if src != 0 {
                            read_srcs.insert(src);
                        }
                        for pb in &entries[i].postbuilds {
                            if pb.dest_buffer != 0 {
                                written.insert(pb.dest_buffer);
                            }
                        }
                        i += 1;
                    }
                    let t_wall = Instant::now();
                    let run = &entries[run_start..i];
                    let collected: Mutex<Vec<(usize, u64, Option<hamlet_vk::BlasRefitJob>, BlasBuildHwAction)>> =
                        Mutex::new(Vec::new());
                    let idxs: Vec<usize> = (0..run.len()).collect();
                    parallel_for_each(&idxs, |&k| {
                        let e = &run[k];
                        let force_cpu = force_cpu_vas.contains(&e.dest_va);
                        if force_cpu {
                            let n = build_stats().blas_gpu_refit_hazards[1].fetch_add(1, Ordering::Relaxed) + 1;
                            if n <= 8 {
                                eprintln!(
                                    "[hamlet-bvh] gpu-refit RAW hazard (blas): forcing CPU path for va={:#x}",
                                    e.dest_va
                                );
                            }
                        }
                        let (job, hw_act) = execute_build_blas(rt, e, force_cpu);
                        collected.lock().unwrap().push((k, e.dest_va, job, hw_act));
                    });
                    let mut run_results = collected.into_inner().unwrap();
                    run_results.sort_unstable_by_key(|(k, _, _, _)| *k);
                    let mut gpu_jobs: Vec<(u64, hamlet_vk::BlasRefitJob)> = Vec::new();
                    let mut hw_builds: Vec<hamlet_vk::hw_rt::HwBlasBuildJob> = Vec::new();
                    for (_, dst, job_opt, hw_act) in run_results {
                        if let Some(job) = job_opt {
                            if dst != 0 {
                                pending_targets.insert(dst);
                            }
                            gpu_jobs.push((dst, job));
                        } else {
                            // CPU build/refit wrote `dst` immediately: cancel any earlier pending
                            // GPU refit for `dst` so it cannot overwrite the newer CPU output.
                            cancel_pending_gpu_refits(&mut pending, &mut pending_targets, dst, "blas-cpu-build");
                        }
                        if let BlasBuildHwAction::Build(j) = hw_act {
                            hw_builds.push(j);
                        }
                    }
                    // Emit initial HW BLAS builds BEFORE `RefitBlasBatch` so Frame-0 `ALLOW_UPDATE`
                    // GPU-skinned BLASes exist in `HwRtManager` before their immediate GPU update runs.
                    if !hw_builds.is_empty() {
                        pending.push(PendingGpuRefit::HwRt {
                            cmd_idx,
                            cmd: hamlet_vk::RecordedCmd::HwRtBuildBlasBatch(hw_builds),
                        });
                    }
                    if !gpu_jobs.is_empty() {
                        pending.push(PendingGpuRefit::Blas { cmd_idx, jobs: gpu_jobs });
                    }
                    build_stats().blas_wall_us.fetch_add(t_wall.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            BvhCmd::RehydrateBatch(entries) => {
                rehydrate_stats().batches_executed.fetch_add(1, Ordering::Relaxed);
                for entry in entries {
                    cancel_pending_gpu_refits(&mut pending, &mut pending_targets, entry.dest_va, "rehydrate");
                    if entry.cpu_ptr != 0 {
                        cancel_pending_gpu_refits(&mut pending, &mut pending_targets, entry.cpu_ptr, "rehydrate-cpu-ptr");
                    }
                }
                let mut i = 0usize;
                while i < entries.len() {
                    let run_start = i;
                    let mut seen = HashSet::new();
                    while i < entries.len() {
                        let d = entries[i].dest_va;
                        let c = entries[i].cpu_ptr;
                        let conflict = (d != 0 && seen.contains(&d)) || (c != 0 && seen.contains(&c));
                        if conflict && i > run_start {
                            break;
                        }
                        if d != 0 {
                            seen.insert(d);
                        }
                        if c != 0 {
                            seen.insert(c);
                        }
                        i += 1;
                    }
                    let t_wall = Instant::now();
                    let run = &entries[run_start..i];
                    let hw_collected: Mutex<Vec<(usize, hamlet_vk::hw_rt::HwBlasBuildJob)>> = Mutex::new(Vec::new());
                    let idxs: Vec<usize> = (0..run.len()).collect();
                    parallel_for_each(&idxs, |&k| {
                        if let Some(job) = execute_rehydrate_entry(rt, &run[k]) {
                            hw_collected.lock().unwrap().push((k, job));
                        }
                    });
                    let mut hw_rehyd = hw_collected.into_inner().unwrap();
                    if !hw_rehyd.is_empty() {
                        hw_rehyd.sort_unstable_by_key(|(k, _)| *k);
                        pending.push(PendingGpuRefit::HwRt {
                            cmd_idx,
                            cmd: hamlet_vk::RecordedCmd::HwRtBuildBlasBatch(
                                hw_rehyd.into_iter().map(|(_, j)| j).collect(),
                            ),
                        });
                    }
                    rehydrate_stats().wall_us.fetch_add(t_wall.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            BvhCmd::CopyAs { dst, src, mode } => {
                cancel_pending_gpu_refits(&mut pending, &mut pending_targets, *dst, "copy-as");
                for hw_cmd in execute_copy_as(rt, *dst, *src, *mode) {
                    pending.push(PendingGpuRefit::HwRt { cmd_idx, cmd: hw_cmd });
                }
            }
        }
    }

    pending
        .into_iter()
        .map(|item| match item {
            PendingGpuRefit::Blas { cmd_idx, jobs } => {
                (cmd_idx, hamlet_vk::RecordedCmd::RefitBlasBatch(jobs.into_iter().map(|(_, j)| j).collect()))
            }
            PendingGpuRefit::Tlas { cmd_idx, job, .. } => (cmd_idx, hamlet_vk::RecordedCmd::RefitTlasBatch(vec![job])),
            PendingGpuRefit::HwRt { cmd_idx, cmd } => (cmd_idx, cmd),
        })
        .collect()
}

fn execute_bvh_op_immediate(rt: &D3D12XRuntime, op: BvhCmd) {
    let refit = execute_bvh_ops(rt, &[(0, op)]);
    let pt_updates = std::mem::take(&mut *rt.presentation.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()));
    if !pt_updates.is_empty() {
        rt.submit_recorded(&[hamlet_vk::RecordedCmd::UpdatePageTableEntries(pt_updates)]);
    }
    if !refit.is_empty() {
        let cmds: Vec<hamlet_vk::RecordedCmd> = refit.into_iter().map(|(_, c)| c).collect();
        rt.submit_recorded(&cmds);
    }
}

pub fn log_rehydrate_totals(tag: &str) {
    let rs = rehydrate_stats();
    let total_leaves = rs.total_leaves.load(Ordering::Relaxed);
    let paired = rs.total_paired_leaves.load(Ordering::Relaxed);
    let total_tris = total_leaves.saturating_add(paired);
    eprintln!(
        "[hamlet-bvh] RehydrateTotals({tag}): batches={} entries={} hydrated={} (soa={}) already={} skipped={} leaves={} (paired={}/{}, zero={}, tris={total_tris}) box16={} box32={} v16_hdr={}/{} meshlet_geoms={} total_mib={:.2} wall_ms={:.2} cpu_ms={:.2}",
        rs.batches_executed.load(Ordering::Relaxed),
        rs.entries_total.load(Ordering::Relaxed),
        rs.entries_hydrated.load(Ordering::Relaxed),
        rs.entries_soa_unpacked.load(Ordering::Relaxed),
        rs.entries_already_hydrated.load(Ordering::Relaxed),
        rs.entries_skipped.load(Ordering::Relaxed),
        total_leaves,
        paired,
        rs.total_want_paired_leaves.load(Ordering::Relaxed),
        rs.total_zero_leaves.load(Ordering::Relaxed),
        rs.total_box16.load(Ordering::Relaxed),
        rs.total_box32.load(Ordering::Relaxed),
        rs.v16_hdr_hits.load(Ordering::Relaxed),
        rs.v16_hdr_hits.load(Ordering::Relaxed) + rs.v16_fallbacks.load(Ordering::Relaxed),
        rs.meshlet_geoms.load(Ordering::Relaxed),
        rs.total_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        rs.wall_us.load(Ordering::Relaxed) as f64 / 1000.0,
        rs.total_us.load(Ordering::Relaxed) as f64 / 1000.0,
    );
}

pub fn log_build_totals(tag: &str) {
    let bs = build_stats();
    let tlas_n = bs.tlas_builds.load(Ordering::Relaxed);
    let tlas_act = bs.tlas_active_instances.load(Ordering::Relaxed);
    let avg_inst = if tlas_n > 0 { tlas_act as f64 / tlas_n as f64 } else { 0.0 };
    let tlas_ms = bs.tlas_us.load(Ordering::Relaxed) as f64 / 1000.0;
    let blas_ms = bs.blas_us.load(Ordering::Relaxed) as f64 / 1000.0;
    let blas_wall_ms = bs.blas_wall_us.load(Ordering::Relaxed) as f64 / 1000.0;
    eprintln!(
        "[hamlet-bvh] BuildTotals({tag}): batches={} tlas={{builds={tlas_n}, gpu_refits={}, empty={}, in_inst={}, active={tlas_act} (avg={avg_inst:.1}, built={}, rehyd={}, skip={}), mib={:.2}, time_ms={tlas_ms:.2}}} blas={{builds={}, updates={} (refits={}, gpu_refits={}, gpu_fb=[fmt={},meta={},va={},env={}], gpu_hazards=[cancel={},force_cpu={}], fb={} [hdr={},magic={},read={},nl0={},geom={},pair={},wake={},box={}] bad_magic=[z_in={},z_oop={},d_in={},d_oop={},oth={}]), empty={}, tris={}, leaves={} (paired={}), v16_geoms={}, v6_geoms={}, mib={:.2}, wall_ms={blas_wall_ms:.2}, cpu_ms={blas_ms:.2}}} mirror_miss=[no_pool={},watched={},guard={},no_alias={}] watched_mib={:.2} postbuild={} copy_as={} na=[hdr={},descs={},blas={},copy={},rehyd={}]",
        bs.batches_executed.load(Ordering::Relaxed),
        bs.tlas_gpu_refits.load(Ordering::Relaxed),
        bs.tlas_empty.load(Ordering::Relaxed),
        bs.tlas_input_instances.load(Ordering::Relaxed),
        bs.tlas_built_instances.load(Ordering::Relaxed),
        bs.tlas_rehyd_instances.load(Ordering::Relaxed),
        bs.tlas_skipped_instances.load(Ordering::Relaxed),
        bs.tlas_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        bs.blas_builds.load(Ordering::Relaxed),
        bs.blas_updates.load(Ordering::Relaxed),
        bs.blas_refits.load(Ordering::Relaxed),
        bs.blas_gpu_refits.load(Ordering::Relaxed),
        bs.blas_gpu_refit_fb[0].load(Ordering::Relaxed),
        bs.blas_gpu_refit_fb[1].load(Ordering::Relaxed),
        bs.blas_gpu_refit_fb[2].load(Ordering::Relaxed),
        bs.blas_gpu_refit_fb[3].load(Ordering::Relaxed),
        bs.blas_gpu_refit_hazards[0].load(Ordering::Relaxed),
        bs.blas_gpu_refit_hazards[1].load(Ordering::Relaxed),
        bs.blas_refit_fallbacks.load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[0].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[1].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[2].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[3].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[4].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[5].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[6].load(Ordering::Relaxed),
        bs.blas_refit_fb_reasons[7].load(Ordering::Relaxed),
        bs.blas_bad_magic_hist[0].load(Ordering::Relaxed),
        bs.blas_bad_magic_hist[1].load(Ordering::Relaxed),
        bs.blas_bad_magic_hist[2].load(Ordering::Relaxed),
        bs.blas_bad_magic_hist[3].load(Ordering::Relaxed),
        bs.blas_bad_magic_hist[4].load(Ordering::Relaxed),
        bs.blas_empty.load(Ordering::Relaxed),
        bs.blas_total_tris.load(Ordering::Relaxed),
        bs.blas_total_leaves.load(Ordering::Relaxed),
        bs.blas_paired_leaves.load(Ordering::Relaxed),
        bs.blas_v16_geoms.load(Ordering::Relaxed),
        bs.blas_v6_geoms.load(Ordering::Relaxed),
        bs.blas_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        bs.bvh_mirror_miss[0].load(Ordering::Relaxed),
        bs.bvh_mirror_miss[1].load(Ordering::Relaxed),
        bs.bvh_mirror_miss[2].load(Ordering::Relaxed),
        bs.bvh_mirror_miss[3].load(Ordering::Relaxed),
        bs.bvh_mirror_watched_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        bs.postbuilds_written.load(Ordering::Relaxed),
        bs.copy_as_executed.load(Ordering::Relaxed),
        bs.noaccess_hits[0].load(Ordering::Relaxed),
        bs.noaccess_hits[1].load(Ordering::Relaxed),
        bs.noaccess_hits[2].load(Ordering::Relaxed),
        bs.noaccess_hits[3].load(Ordering::Relaxed),
        bs.noaccess_hits[4].load(Ordering::Relaxed),
    );
}

// ---------------------------------------------------------------------------------------------
// Geometry & Postbuild snapshot helpers
// ---------------------------------------------------------------------------------------------

fn parse_geom_snapshot(g: &[u8]) -> GeomDescSnapshot {
    let geom_type = read_u32(g, 0);
    let flags = read_u32(g, 4);
    if geom_type == RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        GeomDescSnapshot {
            geom_type,
            flags,
            transform_3x4: read_u64(g, 8),
            index_format: read_u32(g, 16),
            vertex_format: read_u32(g, 20),
            index_count: read_u32(g, 24),
            vertex_count: read_u32(g, 28),
            index_buffer: read_u64(g, 32),
            vertex_buffer: read_u64(g, 40),
            vertex_stride: read_u64(g, 48),
        }
    } else {
        GeomDescSnapshot {
            geom_type,
            flags,
            transform_3x4: 0,
            index_format: 0,
            vertex_format: 0,
            index_count: read_u64(g, 8).min(u32::MAX as u64) as u32,
            vertex_count: 0,
            index_buffer: read_u64(g, 16),
            vertex_buffer: 0,
            vertex_stride: read_u64(g, 24),
        }
    }
}

fn snapshot_geoms(num_descs: u32, descs_layout: u32, p_descs: u64) -> Vec<GeomDescSnapshot> {
    if p_descs == 0 || num_descs == 0 {
        return Vec::new();
    }
    let n = (num_descs as usize).min(1 << 16);
    let mut out = Vec::with_capacity(n);
    if descs_layout == ELEMENTS_LAYOUT_ARRAY_OF_POINTERS {
        if let Some(ptrs) = crate::sys::try_read(p_descs as usize, n * 8) {
            for i in 0..n {
                let gptr = read_u64(&ptrs, i * 8);
                if let Some(gb) = (gptr != 0)
                    .then(|| crate::sys::try_read(gptr as usize, GEOMETRY_DESC_SIZE))
                    .flatten()
                {
                    out.push(parse_geom_snapshot(&gb));
                }
            }
        }
    } else if let Some(all) = crate::sys::try_read(p_descs as usize, n * GEOMETRY_DESC_SIZE) {
        for i in 0..n {
            out.push(parse_geom_snapshot(&all[i * GEOMETRY_DESC_SIZE..(i + 1) * GEOMETRY_DESC_SIZE]));
        }
    }
    out
}

fn snapshot_postbuilds(num_pb: u32, p_pb: u64) -> Vec<PostbuildDescSnapshot> {
    if num_pb == 0 || p_pb == 0 {
        return Vec::new();
    }
    let n = (num_pb as usize).min(64);
    let Some(raw) = crate::sys::try_read(p_pb as usize, n * 16) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(PostbuildDescSnapshot {
            dest_buffer: read_u64(&raw, i * 16),
            info_type: read_u32(&raw, i * 16 + 8),
        });
    }
    out
}

fn fmt_geom_desc(g: &[u8]) -> (String, u64, u32) {
    let s = parse_geom_snapshot(g);
    if s.geom_type == RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        let tris = (if s.index_format != 0 { s.index_count } else { s.vertex_count } / 3) as u64;
        (
            format!(
                "TRI(flags={:#x} xform={:#x} idx_fmt={} vtx_fmt={} idx={} vtx={} tris={tris} ib={:#x} vb={:#x} stride={:#x})",
                s.flags, s.transform_3x4, s.index_format, s.vertex_format, s.index_count, s.vertex_count, s.index_buffer, s.vertex_buffer, s.vertex_stride
            ),
            tris,
            s.geom_type,
        )
    } else {
        (
            format!("AABB/T{}(flags={:#x} count={})", s.geom_type, s.flags, s.index_count),
            s.index_count as u64,
            s.geom_type,
        )
    }
}

// ---------------------------------------------------------------------------------------------
// XboxBvhBuilder C++ ABI entry points
// ---------------------------------------------------------------------------------------------

/// Entry for `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)`.
pub unsafe fn bvh_construct(this: *mut c_void, device: *mut c_void, flag: u8) -> *mut c_void {
    crate::exports::rt().telemetry.record("XboxBvhBuilder::XboxBvhBuilder");
    if bvh_trace_enabled() {
        eprintln!("[hamlet-bvh] ctor this={this:p} device={device:p} flag={flag}");
    }
    this
}

/// Entry for `XboxBvhBuilder::~XboxBvhBuilder()`.
pub unsafe fn bvh_destruct(this: *mut c_void) {
    crate::exports::rt().telemetry.record("XboxBvhBuilder::~XboxBvhBuilder");
    if bvh_trace_enabled() {
        eprintln!("[hamlet-bvh] dtor this={this:p}");
    }
}

/// Entry for `XboxBvhBuilder::Set64BitMortonCodes(bool)`.
pub unsafe fn bvh_set_64bit_morton_codes(this: *mut c_void, enable: u8) {
    crate::exports::rt().telemetry.record("XboxBvhBuilder::Set64BitMortonCodes");
    let en = enable != 0;
    set_morton_64(en);
    if bvh_trace_enabled() {
        let mut s = stats().lock().unwrap();
        s.morton_calls += 1;
        if en {
            s.morton_true += 1;
        } else {
            s.morton_false += 1;
        }
        if s.morton_calls <= 8 {
            eprintln!("[hamlet-bvh] Set64BitMortonCodes #{}: this={this:p} enable={en}", s.morton_calls);
        }
    }
}

/// Entry for `XboxBvhBuilder::CopyRaytracingAccelerationStructure(cmdList4, dst, src, mode)`.
pub unsafe fn bvh_copy_acceleration_structure(
    this: *mut c_void,
    cmd_list: *mut c_void,
    dst: u64,
    src: u64,
    mode: u32,
) {
    let runtime = crate::exports::rt();
    runtime.telemetry.record("XboxBvhBuilder::CopyRaytracingAccelerationStructure");
    if bvh_trace_enabled() {
        let mut s = stats().lock().unwrap();
        s.copy_calls += 1;
        if s.copy_calls <= 16 {
            eprintln!(
                "[hamlet-bvh] CopyAS #{}: this={this:p} cl={cmd_list:p} dst={dst:#x} src={src:#x} mode={mode}",
                s.copy_calls
            );
        }
    }
    let op = BvhCmd::CopyAs { dst, src, mode };
    if let Some(o) = runtime.proxy_of(cmd_list, iface::COMMAND_LIST) {
        if let ProxyState::CommandList(c) = &o.state {
            c.record_bvh_op(op);
            return;
        }
    }
    execute_copy_as(runtime, dst, src, mode);
}

/// Entry for `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(inputs, streamDesc, info)`.
pub unsafe fn bvh_get_prebuild_info(
    this: *mut c_void,
    inputs: *const c_void,
    stream_desc: *const c_void,
    out_info: *mut c_void,
) {
    let runtime = crate::exports::rt();
    runtime.telemetry.record("XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo");

    unsafe {
        write_real_prebuild_info(
            inputs as *const BuildRaytracingInputsPrefix,
            stream_desc,
            out_info as *mut RaytracingPrebuildInfo,
        );
    }

    if bvh_trace_enabled() {
        let in_bytes = if inputs.is_null() { None } else { crate::sys::try_read(inputs as usize, 32) };
        let out_copy = if out_info.is_null() {
            RaytracingPrebuildInfo::default()
        } else {
            crate::sys::try_read(out_info as usize, 24)
                .map(|b| RaytracingPrebuildInfo {
                    result_data_max_size_in_bytes: read_u64(&b, 0),
                    scratch_data_size_in_bytes: read_u64(&b, 8),
                    update_scratch_data_size_in_bytes: read_u64(&b, 16),
                })
                .unwrap_or_default()
        };
        if let Some(ib) = in_bytes {
            let as_type = read_u32(&ib, 0);
            let flags = read_u32(&ib, 4);
            let num_descs = read_u32(&ib, 8);
            let descs_layout = read_u32(&ib, 12);
            let p_descs = read_u64(&ib, 16);

            let mut total_prims = 0u64;
            let mut first_gtype = u32::MAX;
            let mut geom_samples = Vec::new();
            let mut geom_types_or = 0u32;

            if as_type == RAYTRACING_AS_TYPE_BOTTOM_LEVEL && p_descs != 0 && num_descs > 0 {
                let n = (num_descs as usize).min(1 << 20);
                for i in 0..n {
                    let gptr = if descs_layout == ELEMENTS_LAYOUT_ARRAY_OF_POINTERS {
                        crate::sys::try_read(p_descs as usize + i * 8, 8).map(|p| read_u64(&p, 0)).unwrap_or(0)
                    } else {
                        p_descs.wrapping_add((i * GEOMETRY_DESC_SIZE) as u64)
                    };
                    if let Some(gb) = (gptr != 0).then(|| crate::sys::try_read(gptr as usize, GEOMETRY_DESC_SIZE)).flatten() {
                        let (desc_str, prims, gtype) = fmt_geom_desc(&gb);
                        total_prims = total_prims.saturating_add(prims);
                        geom_types_or |= 1u32.wrapping_shl(gtype.min(31));
                        if first_gtype == u32::MAX {
                            first_gtype = gtype;
                        }
                        if i < 2 {
                            geom_samples.push(desc_str);
                        }
                    }
                }
            } else if as_type == RAYTRACING_AS_TYPE_TOP_LEVEL {
                total_prims = num_descs as u64;
            }

            let key = (as_type, flags, num_descs, descs_layout, !stream_desc.is_null(), first_gtype);
            let should_log = {
                let mut s = stats().lock().unwrap();
                s.prebuild_total += 1;
                s.prebuild_flags_or |= flags;
                s.prebuild_layouts_or |= 1u32.wrapping_shl(descs_layout.min(31));
                s.prebuild_geom_types_or |= geom_types_or;
                if !stream_desc.is_null() {
                    s.prebuild_stream_nonnull += 1;
                }
                match as_type {
                    RAYTRACING_AS_TYPE_TOP_LEVEL => {
                        s.prebuild_tlas += 1;
                        s.prebuild_max_tlas_descs = s.prebuild_max_tlas_descs.max(num_descs);
                    }
                    RAYTRACING_AS_TYPE_BOTTOM_LEVEL => {
                        s.prebuild_blas += 1;
                        s.prebuild_max_blas_descs = s.prebuild_max_blas_descs.max(num_descs);
                        s.prebuild_max_blas_prims = s.prebuild_max_blas_prims.max(total_prims);
                    }
                    _ => s.prebuild_other += 1,
                }
                if s.prebuild_logged < 24 && s.prebuild_distinct_seen.insert(key) {
                    s.prebuild_logged += 1;
                    Some((s.prebuild_logged, s.prebuild_total))
                } else {
                    None
                }
            };
            if let Some((idx, total)) = should_log {
                let kind = if as_type == 0 { "TLAS" } else { "BLAS" };
                eprintln!(
                    "[hamlet-bvh] PrebuildB2 #{idx} (call #{total}): this={this:p} {kind} flags={flags:#x} num={num_descs} prims={total_prims} -> result={:#x} ({:.1} KiB) scratch={:#x} update={:#x}",
                    out_copy.result_data_max_size_in_bytes,
                    out_copy.result_data_max_size_in_bytes as f64 / 1024.0,
                    out_copy.scratch_data_size_in_bytes,
                    out_copy.update_scratch_data_size_in_bytes,
                );
                if !geom_samples.is_empty() {
                    eprintln!("[hamlet-bvh]   geoms: {}", geom_samples.join(" | "));
                }
            }
        }
    }
}

/// Entry for `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(cmdList6, count, batchedDescs2)`.
///
/// Snapshots all 80-byte `BATCHED_DESC2` entries (48B build desc + `NumPostbuildInfoDescs` +
/// `pPostbuildInfoDescs` + `GeometryDescs` for BLAS) at record time and pushes a
/// [`BvhCmd::BuildBatch`] onto `CommandListState::bvh_ops` so BLAS + TLAS construction executes
/// in strict submission order during `ExecuteCommandLists`.
pub unsafe fn bvh_build_batched_2x(
    this: *mut c_void,
    cmd_list: *mut c_void,
    count: u32,
    batched_descs2: *const c_void,
) {
    let runtime = crate::exports::rt();
    runtime.telemetry.record("XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X");

    if count == 0 || batched_descs2.is_null() {
        return;
    }
    let n = (count as usize).min(4096);
    let Some(raw) = crate::sys::try_read(batched_descs2 as usize, n * 80) else {
        return;
    };

    let mut entries = Vec::with_capacity(n);
    for k in 0..n {
        let e = &raw[k * 80..(k + 1) * 80];
        let dest_va = read_u64(e, 0);
        let as_type = read_u32(e, 8);
        let flags = read_u32(e, 12);
        let num_descs = read_u32(e, 16);
        let descs_layout = read_u32(e, 20);
        let p_descs = read_u64(e, 24);
        let src_va = read_u64(e, 32);
        let scratch_va = read_u64(e, 40);
        let num_pb = read_u32(e, 48);
        let p_pb = read_u64(e, 56);

        let geoms = if as_type == RAYTRACING_AS_TYPE_BOTTOM_LEVEL {
            snapshot_geoms(num_descs, descs_layout, p_descs)
        } else {
            Vec::new()
        };
        let postbuilds = snapshot_postbuilds(num_pb, p_pb);

        entries.push(BuildEntry {
            dest_va,
            as_type,
            flags,
            num_descs,
            descs_layout,
            p_descs,
            src_va,
            scratch_va,
            geoms,
            postbuilds,
        });
    }

    if bvh_trace_enabled() {
        let log_idx = {
            let mut s = stats().lock().unwrap();
            s.build_total += 1;
            s.build_total_entries += entries.len() as u64;
            for ent in &entries {
                if ent.dest_va != 0 {
                    s.build_dest_vas.insert(ent.dest_va);
                }
            }
            if s.build_logged < 8 {
                s.build_logged += 1;
                Some((s.build_logged, s.build_total))
            } else {
                None
            }
        };
        if let (Some((idx, total)), Some(e0)) = (log_idx, entries.first()) {
            eprintln!(
                "[hamlet-bvh] BuildBatched2X #{idx} (call #{total}, frame={}): this={this:p} cl={cmd_list:p} count={count} e0={{type={} num={} dest={} scratch={:#x}}}",
                crate::vk_bridge::present_count(),
                if e0.as_type == RAYTRACING_AS_TYPE_TOP_LEVEL { "TLAS" } else { "BLAS" },
                e0.num_descs,
                describe_va(runtime, e0.dest_va),
                e0.scratch_va,
            );
        }
    }

    let op = BvhCmd::BuildBatch(entries);
    if let Some(o) = runtime.proxy_of(cmd_list, iface::COMMAND_LIST) {
        if let ProxyState::CommandList(c) = &o.state {
            c.record_bvh_op(op);
            return;
        }
    }
    execute_bvh_op_immediate(runtime, op);
}

/// Entry for `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(cmdList8, count, buildDescs, ptrs)`.
pub unsafe fn bvh_rehydrate_batched_2x(
    _this: *mut c_void,
    cmd_list: *mut c_void,
    count: u32,
    build_descs: *const c_void,
    ptrs: *const u64,
) -> HResult {
    let runtime = crate::exports::rt();
    runtime.telemetry.record("XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X");

    if count == 0 || build_descs.is_null() {
        return S_OK;
    }
    let n = (count as usize).min(4096);
    let Some(raw_descs) = crate::sys::try_read(build_descs as usize, n * 48) else {
        return S_OK;
    };
    let raw_ptrs: Vec<u64> = if !ptrs.is_null() {
        crate::sys::try_read(ptrs as usize, n * 8)
            .map(|b| (0..n).map(|k| read_u64(&b, k * 8)).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let mut entries = Vec::with_capacity(n);
    for k in 0..n {
        let e = &raw_descs[k * 48..(k + 1) * 48];
        let dest_va = read_u64(e, 0);
        let flags = read_u32(e, 12);
        let num_descs = read_u32(e, 16);
        let layout = read_u32(e, 20);
        let p_descs = read_u64(e, 24);
        let src_va = read_u64(e, 32);
        let cpu_ptr = raw_ptrs.get(k).copied().unwrap_or(0);
        let geoms = snapshot_geoms(num_descs, layout, p_descs);
        if bvh_trace_enabled() && dest_va != 0 {
            stats().lock().unwrap().rehydrate_dest_vas.insert(dest_va);
        }
        entries.push(RehydrateEntry {
            dest_va,
            src_va,
            cpu_ptr,
            flags,
            geoms,
        });
    }

    if bvh_trace_enabled() {
        stats().lock().unwrap().rehydrate_rec_calls += 1;
    }

    let op = BvhCmd::RehydrateBatch(entries);
    if let Some(o) = runtime.proxy_of(cmd_list, iface::COMMAND_LIST) {
        if let ProxyState::CommandList(c) = &o.state {
            c.record_bvh_op(op);
            return S_OK;
        }
    }
    execute_bvh_op_immediate(runtime, op);
    S_OK
}

/// Trace `CreateShaderResourceView` / `CreatePlacedRawShaderResourceViewX` calls whose
/// `ViewDimension == 11` (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`).
pub fn trace_as_srv(
    rt: &D3D12XRuntime,
    api: &'static str,
    res: *mut c_void,
    desc_bytes: &[u8],
    dest: u64,
    native_written: [u64; 2],
) {
    if !bvh_trace_enabled() {
        return;
    }
    let idx = {
        let mut s = stats().lock().unwrap();
        s.as_srv_calls += 1;
        if s.as_srv_logged < 32 {
            s.as_srv_logged += 1;
            Some((s.as_srv_logged, s.as_srv_calls))
        } else {
            None
        }
    };
    if let Some((i, total)) = idx {
        let loc16 = if desc_bytes.len() >= 24 { read_u64(desc_bytes, 16) } else { 0 };
        let loc40 = if desc_bytes.len() >= 48 { read_u64(desc_bytes, 40) } else { 0 };
        eprintln!(
            "[hamlet-bvh] AS-SRV #{i} (call #{total}) via {api}: res={res:p} dest={dest:#x} loc+16={} loc+40={} native=[{:#018x}, {:#018x}]",
            describe_va(rt, loc16),
            describe_va(rt, loc40),
            native_written[0],
            native_written[1],
        );
    }
}

/// Trace the first 2 dispatches of each of the 13 RT compute shaders when `HAMLET_BVH_TRACE=1`.
pub fn trace_rt_dispatch(
    rt: &D3D12XRuntime,
    pso: usize,
    root: &crate::cmd::ComputeRootState,
    sgprs: &[u32; 16],
) {
    if !bvh_trace_enabled() {
        return;
    }
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else {
        return;
    };
    let ProxyState::Pso(p) = &o.state else {
        return;
    };
    let Some((_, hash)) = p.stages.iter().find(|(_, h)| RT_SHADER_HASHES.contains(h)).copied() else {
        return;
    };
    let count = {
        let mut s = stats().lock().unwrap();
        let e = s.rt_dispatch_logged.entry(hash).or_insert(0);
        *e += 1;
        *e
    };
    if count > 2 {
        return;
    }
    let params = root.root_layout.as_ref().map(|l| l.params.clone()).unwrap_or_default();
    let mut out = format!(
        "[hamlet-bvh] RT-dispatch cs={hash:016x} #{count} frame={} sgprs={sgprs:x?}",
        crate::vk_bridge::present_count()
    );
    for (pi, param) in params.iter().enumerate() {
        if param.kind != crate::gpu::ROOT_PARAM_TABLE {
            continue;
        }
        let table_gva = root.root_data[(param.first_sgpr - crate::gpu::ROOT_SGPR_BASE) as usize] as u64;
        let Some(table_host) = rt.gpu.host_of_guest(table_gva) else {
            out += &format!(" | p{pi} table={table_gva:#x}(unmapped)");
            continue;
        };
        out += &format!(" | p{pi} table={table_gva:#x}:");
        for slot in 0..8usize {
            let byte_off = slot * 32;
            let Some(b) = crate::sys::try_read(table_host as usize + byte_off, 32) else {
                break;
            };
            let q0 = read_u64(&b, 0);
            let q1 = read_u64(&b, 8);
            let extra = read_u64(&b, 16);
            let tag = read_u64(&b, 24) as u32;
            if q0 == 0 && q1 == 0 && extra == 0 && tag == 0 {
                continue;
            }
            let va48 = q0 & 0x0000_FFFF_FFFF_FFFF;
            let host_match = if va48 != 0 { rt.gpu.host_of_guest(va48) } else { None };
            let in_build = host_match.is_some_and(|h| stats().lock().unwrap().build_dest_vas.contains(&h));
            let in_rehyd = host_match.is_some_and(|h| stats().lock().unwrap().rehydrate_dest_vas.contains(&h));
            if in_build || in_rehyd || (tag == 2 && q1 == 0 && extra == 0) {
                out += &format!(
                    " [+{byte_off:#x}:t={tag} q0={q0:#x} q1={q1:#x}{}{}{}]",
                    host_match.map_or(String::new(), |h| format!("->host={h:#x}")),
                    if in_build { " MATCH_BUILD" } else { "" },
                    if in_rehyd { " MATCH_REHYD" } else { "" },
                );
            }
        }
    }
    eprintln!("{out}");
}

/// Print final summary counts on runtime teardown (or exit). Emits compact final totals whenever
/// any BVH build or rehydration executed (even without `HAMLET_BVH_TRACE=1`), plus detailed trace
/// stats when `HAMLET_BVH_TRACE=1`.
pub fn dump_trace_summary() {
    let any_bvh = build_stats().batches_executed.load(Ordering::Relaxed) > 0
        || rehydrate_stats().batches_executed.load(Ordering::Relaxed) > 0;
    if !bvh_trace_enabled() && !any_bvh {
        return;
    }
    if bvh_trace_enabled() {
        let s = stats().lock().unwrap();
        eprintln!(
            "[hamlet-bvh] SUMMARY: prebuild={{total={}, tlas={}, blas={}, other={}, stream_nonnull={}, max_tlas={}, max_blas_descs={}, max_blas_prims={}, flags_or={:#x}}} build={{calls={}, entries={}, unique_dests={}}} rehydrate_rec={} morton={{calls={}, true={}, false={}}} copy={} as_srv={} rt_shaders_dispatched={}",
            s.prebuild_total,
            s.prebuild_tlas,
            s.prebuild_blas,
            s.prebuild_other,
            s.prebuild_stream_nonnull,
            s.prebuild_max_tlas_descs,
            s.prebuild_max_blas_descs,
            s.prebuild_max_blas_prims,
            s.prebuild_flags_or,
            s.build_total,
            s.build_total_entries,
            s.build_dest_vas.len(),
            s.rehydrate_rec_calls,
            s.morton_calls,
            s.morton_true,
            s.morton_false,
            s.copy_calls,
            s.as_srv_calls,
            s.rt_dispatch_logged.len(),
        );
    }
    log_build_totals("final");
    log_rehydrate_totals("final");
}

#[cfg(test)]
mod refit_and_parallel_tests {
    use super::*;

    fn make_f32_geom(tris: &[[[f32; 3]; 3]]) -> CachedGeom {
        let mut vb = Vec::with_capacity(tris.len() * 3 * 12);
        let mut ib = Vec::with_capacity(tris.len() * 3 * 2);
        let mut vi = 0u16;
        for tri in tris {
            for v in tri {
                for &c in v {
                    vb.extend_from_slice(&c.to_le_bytes());
                }
                ib.extend_from_slice(&vi.to_le_bytes());
                vi += 1;
            }
        }
        let desc = GeomDescSnapshot {
            geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            flags: 1,
            transform_3x4: 0,
            index_format: 57, // R16_UINT
            vertex_format: 6, // R32G32B32_FLOAT
            index_count: (tris.len() * 3) as u32,
            vertex_count: (tris.len() * 3) as u32,
            index_buffer: 0x1000,
            vertex_buffer: 0x2000,
            vertex_stride: 12,
        };
        CachedGeom::from_buffers(desc, ib, vb, 12, None, None)
    }

    #[test]
    fn refit_blas_updates_bounds_to_match_fresh_rebuild() {
        let mut tris = Vec::new();
        for i in 0..24 {
            let x = (i as f32) * 2.0;
            tris.push([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
            // Shared edge with previous triangle so pairing is exercised too.
            tris.push([[x + 1.0, 0.0, 0.0], [x + 1.0, 1.0, 0.0], [x, 1.0, 0.0]]);
        }
        let g0 = make_f32_geom(&tris);
        let (mut buf, info0) = build_blas_bytes(&[g0]);
        assert_eq!(info0.num_tris, 48);

        // Translate and scale all vertices non-uniformly.
        let deformed: Vec<[[f32; 3]; 3]> = tris
            .iter()
            .map(|t| t.map(|[x, y, z]| [x * 1.5 + 10.0, y * 2.0 - 5.0, z + 3.0]))
            .collect();
        let g1 = make_f32_geom(&deformed);
        let (_, fresh) = build_blas_bytes(&[make_f32_geom(&deformed)]);

        let refit = refit_blas_bytes(&mut buf, &[g1]).expect("refit must succeed on deformed mesh");
        assert_eq!(refit.num_tris, fresh.num_tris);
        assert_eq!(refit.num_leaves, info0.num_leaves);
        assert_eq!(refit.num_box32, info0.num_box32);
        assert_eq!(refit.root_ptr, info0.root_ptr);
        for k in 0..6 {
            assert!(
                (refit.root_aabb[k] - fresh.root_aabb[k]).abs() < 1e-4,
                "root_aabb[{k}] mismatch: refit={} fresh={}",
                refit.root_aabb[k],
                fresh.root_aabb[k]
            );
            assert!(
                (read_f32(&buf, 0x10 + k * 4) - fresh.root_aabb[k]).abs() < 1e-4,
                "header root_aabb[{k}] not updated"
            );
        }
        // Verify every interior Box32 child AABB encloses its referenced child tightly.
        let int_off = read_u32(&buf, 0x28) as usize;
        let leaf_off = read_u32(&buf, 0x34) as usize;
        let nbox = (buf.len() - int_off) / 128;
        assert!(nbox >= 2);
        for ni in 0..nbox {
            let noff = int_off + ni * 128;
            for k in 0..4 {
                let c = read_u32(&buf, noff + k * 4);
                if c == BVH_INVALID_NODE {
                    continue;
                }
                let boff = noff + 16 + k * 24;
                let cbb = Aabb::from_slice([
                    read_f32(&buf, boff),
                    read_f32(&buf, boff + 4),
                    read_f32(&buf, boff + 8),
                    read_f32(&buf, boff + 12),
                    read_f32(&buf, boff + 16),
                    read_f32(&buf, boff + 20),
                ]);
                assert!(cbb.is_valid(), "box {ni} child {k} has invalid AABB");
                if (c & 7) < 4 {
                    let loff = ((c >> 3) as usize) << 6;
                    assert!(loff >= leaf_off && loff + 64 <= int_off);
                    for vi in 0..4 {
                        let p = [
                            read_f32(&buf, loff + vi * 12),
                            read_f32(&buf, loff + vi * 12 + 4),
                            read_f32(&buf, loff + vi * 12 + 8),
                        ];
                        for a in 0..3 {
                            assert!(p[a] >= cbb.min[a] - 1e-4 && p[a] <= cbb.max[a] + 1e-4);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn refit_blas_handles_permanent_degenerate_and_waking_triangles() {
        // Mesh with 2 active triangles and 1 permanent degenerate padding triangle.
        let tris = vec![
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], // degenerate padding
            [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        ];
        let (mut buf, info0) = build_blas_bytes(&[make_f32_geom(&tris)]);
        assert_eq!(info0.num_tris, 2);

        // Move active triangles while padding triangle stays degenerate -> refit succeeds!
        let moved = vec![
            [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[7.0, 0.0, 0.0], [8.0, 0.0, 0.0], [7.0, 1.0, 0.0]],
        ];
        let refit = refit_blas_bytes(&mut buf, &[make_f32_geom(&moved)])
            .expect("permanent degenerate triangle must still refit");
        assert_eq!(refit.num_tris, 2);
        assert!((refit.root_aabb[0] - 5.0).abs() < 1e-4);
        assert!((refit.root_aabb[3] - 8.0).abs() < 1e-4);

        // Now wake up the previously degenerate triangle -> must fall back to full rebuild!
        let woken = vec![
            [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]],
            [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
            [[7.0, 0.0, 0.0], [8.0, 0.0, 0.0], [7.0, 1.0, 0.0]],
        ];
        assert!(refit_blas_bytes(&mut buf, &[make_f32_geom(&woken)]).is_none());
    }

    #[test]
    fn refit_blas_falls_back_on_invalid_magic_or_tri_count_change() {
        let tris = vec![
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        ];
        let g0 = make_f32_geom(&tris);
        let (mut buf, _) = build_blas_bytes(&[g0]);

        // Extra triangle added -> must fall back to full rebuild.
        let mut tris2 = tris.clone();
        tris2.push([[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]]);
        assert!(refit_blas_bytes(&mut buf, &[make_f32_geom(&tris2)]).is_none());

        // Corrupted magic -> must fall back to full rebuild.
        write_u32(&mut buf, 0x00, DEHYDRATED_BLAS_MAGIC);
        assert!(refit_blas_bytes(&mut buf, &[make_f32_geom(&tris)]).is_none());
    }

    #[test]
    fn parallel_for_each_visits_every_item_once() {
        use std::sync::atomic::AtomicU32;
        for len in [0usize, 1, 2, 7, 32] {
            let slots: Vec<AtomicU32> = (0..len).map(|_| AtomicU32::new(0)).collect();
            let indices: Vec<usize> = (0..len).collect();
            parallel_for_each(&indices, |&i| {
                slots[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, s) in slots.iter().enumerate() {
                assert_eq!(s.load(Ordering::Relaxed), 1, "item {i} of len={len}");
            }
        }
    }

    #[test]
    fn worker_pool_propagates_panic_and_survives_for_next_run() {
        use std::sync::atomic::AtomicU32;
        let pool = WorkerPool::new("hamlet-test-pool", 4);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, 16, &|i| {
                if i == 7 {
                    panic!("deliberate worker panic");
                }
            });
        }));
        assert!(res.is_err(), "worker panic must propagate to caller");

        // Subsequent run must complete cleanly without deadlocking.
        let sum = AtomicU32::new(0);
        pool.run(4, 32, &|i| {
            sum.fetch_add(i as u32 + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 32 * 33 / 2);
    }

    #[test]
    fn enhanced_barrier_classification_handles_split_deactivate_and_non_pixel() {
        use crate::cmd::{BarrierKind, classify_barrier_item};
        // Pure no-op (NONE -> NONE) and non-UAV RT acquire -> elided
        assert_eq!(classify_barrier_item(0, 0, 0, 0, 0), BarrierKind::None);
        assert_eq!(classify_barrier_item(1, 0, 0x40, 0, 0), BarrierKind::None);
        // SYNC_NONE -> COMPUTE acquire must NOT be dropped!
        assert_eq!(classify_barrier_item(1, 0, 0x80, 0, 0), BarrierKind::Full);
        // COMPUTE -> NONE / NO_ACCESS (deactivate-before-alias) must be Full (not Compute)!
        assert_eq!(classify_barrier_item(2, 0x80, 0, 0x80, 0x8000_0000), BarrierKind::Full);
        // Split-end barrier (SYNC_SPLIT on before) must NOT be dropped!
        assert_eq!(classify_barrier_item(1, 0x8000_0000, 0x80, 0, 0), BarrierKind::Full);
        // NON_PIXEL_SHADING (0x2000), VERTEX_SHADING (0x8), CLEAR_UAV (0x8000), PS UAV (access=0x10),
        // NONE -> EXECUTE_INDIRECT, EXECUTE_INDIRECT on `before`, or INDIRECT_ARGUMENT on `before` -> Full!
        assert_eq!(classify_barrier_item(1, 0x2000, 0x2000, 0, 0), BarrierKind::Full);
        assert_eq!(classify_barrier_item(1, 0x8, 0x8, 0, 0), BarrierKind::Full);
        assert_eq!(classify_barrier_item(1, 0x8000, 0x8000, 0, 0), BarrierKind::Full);
        assert_eq!(classify_barrier_item(1, 0x10, 0x10, 0x10, 0x10), BarrierKind::Full);
        assert_eq!(classify_barrier_item(2, 0, 0x800, 0, 0x200), BarrierKind::Full);
        assert_eq!(classify_barrier_item(2, 0x800, 0x80, 0x200, 0x10), BarrierKind::Full);
        // Pure render-target/pixel/copy texture transition -> elided (managed by targets.rs)
        assert_eq!(classify_barrier_item(1, 0x200, 0x400, 0, 0), BarrierKind::None);
        // Pure COMPUTE -> COMPUTE -> narrow ComputeBarrier
        assert_eq!(classify_barrier_item(2, 0x80, 0x80, 0, 0), BarrierKind::Compute);
        // Pure ALL_SHADING (0x1000) shader-to-shader (UAV/SRV/CBV) -> narrow ComputeBarrier
        assert_eq!(classify_barrier_item(1, 0x1000, 0x1000, 0x10, 0x80), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x1000, 0x10, 0x10), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x1000, 0x80, 0x10), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x80, 0x10, 0x80), BarrierKind::Compute);
        // Shader UAV -> EXECUTE_INDIRECT / INDIRECT_ARGUMENT -> narrow ComputeBarrier (clears indirect_barrier_valid)
        assert_eq!(classify_barrier_item(2, 0x80, 0x80, 0, 0x200), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x1000, 0x10, 0x200), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x80, 0x800, 0, 0), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x800, 0x10, 0x200), BarrierKind::Compute);
        // ALL_SHADING with RT, COPY, or release -> Full
        assert_eq!(classify_barrier_item(1, 0x40, 0x1000, 0x8, 0x80), BarrierKind::Full);
        assert_eq!(classify_barrier_item(1, 0x1000, 0, 0x80, 0x8000_0000), BarrierKind::Full);
    }

    #[test]
    fn dynamic_blas_keeps_degenerate_leaves_and_refits_from_empty_and_partial() {
        // Case 1: Frame 0 has all-degenerate triangles -> keep_degenerate preserves leaves with invalid root AABB.
        let all_degen = vec![
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        ];
        let mut s = BvhBuildScratch::default();
        let info0 = build_blas_into_scratch(&[make_f32_geom(&all_degen)], true, true, &mut s);
        assert_eq!(info0.num_leaves, 2);
        assert!(!Aabb::from_slice(info0.root_aabb).is_valid());
        let mut buf = s.out_buf.clone();

        // Still all-degenerate on frame 1 -> refit succeeds in O(N) with invalid root AABB.
        let info1 = refit_blas_bytes_inner(&mut buf, &[make_f32_geom(&all_degen)]).expect("all-degen refit ok");
        assert!(!Aabb::from_slice(info1.root_aabb).is_valid());

        // Frame 2 wakes up both triangles -> refit succeeds in O(N) with exact bounds!
        let woken = vec![
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
            [[4.0, 5.0, 6.0], [5.0, 5.0, 6.0], [4.0, 6.0, 6.0]],
        ];
        let info2 = refit_blas_bytes_inner(&mut buf, &[make_f32_geom(&woken)]).expect("wake-from-empty refit ok");
        assert_eq!(info2.root_aabb, [0.0, 0.0, 0.0, 5.0, 6.0, 6.0]);

        // Case 2: Partial degenerate (1 valid + 1 degenerate) -> waking triangle refits with 0 wake fallback!
        let partial = vec![
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ];
        let mut s2 = BvhBuildScratch::default();
        let pinfo0 = build_blas_into_scratch(&[make_f32_geom(&partial)], true, true, &mut s2);
        assert_eq!(pinfo0.num_leaves, 2);
        assert_eq!(pinfo0.root_aabb, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
        let mut buf2 = s2.out_buf.clone();
        let pinfo1 = refit_blas_bytes_inner(&mut buf2, &[make_f32_geom(&woken)]).expect("partial-wake refit ok");
        assert_eq!(pinfo1.root_aabb, [0.0, 0.0, 0.0, 5.0, 6.0, 6.0]);
    }

    #[test]
    fn watched_blas_mirrors_only_strictly_interior_64k_pages() {
        // Sub-64 KiB BLAS or one straddling a single boundary has no strictly-interior 64 KiB page.
        assert_eq!(strict_interior_64k_range(0x10_0000, 32768), None);
        assert_eq!(strict_interior_64k_range(0x10_8000, 65536), None);
        // Exactly 64 KiB aligned: mirrors the full page.
        assert_eq!(strict_interior_64k_range(0x10_0000, 65536), Some((0x10_0000, 0, 65536)));
        // Unaligned start + trailing partial page: excludes both leading and trailing partial pages.
        // gva = 0x10_1000, len = 0x3_2000 -> end = 0x13_3000 -> interior = [0x11_0000, 0x13_0000) (2 pages).
        assert_eq!(
            strict_interior_64k_range(0x10_1000, 0x3_2000),
            Some((0x11_0000, 0x0_F000, 0x2_F000))
        );
        // Verify GpuMemory::bvh_mirror_guest_va reports watched=true for region #0 and watched=false for #1.
        let gpu = crate::gpu::GpuMemory::default();
        gpu.register_range(0x1_0000_0000, 0x10_0000);
        gpu.register_range(0x2_0000_0000, 0x10_0000);
        let _ = gpu.guest_va(0x1_0000_0000);
        let _ = gpu.guest_va(0x2_0000_0000);
        assert!(matches!(
            gpu.bvh_mirror_guest_va(0x1_0001_0000),
            crate::gpu::BvhMirrorLookup::Ready { watched: true, .. }
        ));
        assert!(matches!(
            gpu.bvh_mirror_guest_va(0x2_0001_0000),
            crate::gpu::BvhMirrorLookup::Ready { watched: false, .. }
        ));
        assert_eq!(gpu.bvh_mirror_guest_va(0x9_0000_0000), crate::gpu::BvhMirrorLookup::NoAlias);
    }

    #[test]
    fn pack_tri_pair_rejects_opposite_winding_and_keeps_consistent_winding() {
        let v0 = [0.0f32, 0.0, 0.0];
        let v1 = [1.0f32, 0.0, 0.0];
        let v2 = [0.0f32, 1.0, 0.0];
        let v3 = [1.0f32, 1.0, 0.0];
        // Opposite-winding non-manifold pair sharing edge (1,2) in the SAME direction:
        // tri0 = (0,1,2), tri1 = (1,2,3) -> must NOT pair (would emit broken 0x0609 tri_id).
        assert!(pack_tri_pair([0, 1, 2], [v0, v1, v2], [1, 2, 3], [v1, v2, v3]).is_none());
        // Consistent-winding manifold pair sharing edge (2,1) / (1,2) in opposite directions:
        // tri0 = (0,2,1), tri1 = (1,2,3) -> pairs with 0x0000_0909!
        let (quad, tri_id) = pack_tri_pair([0, 2, 1], [v0, v2, v1], [1, 2, 3], [v1, v2, v3]).expect("consistent pair");
        assert_eq!(tri_id, 0x0000_0909);
        assert_eq!(quad.len(), 4);
    }

    #[test]
    fn splice_bvh_refits_preserves_order_across_stripped_copies() {
        use hamlet_vk::RecordedCmd;
        // Original cmds: [0: skin dispatch, 1: cpu copy (stripped), 2: RT dispatch, 3: cpu copy (stripped), 4: post dispatch]
        // Kept after execute_copies_indexed: orig indices [0, 2, 4]
        let kept = vec![
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
            RecordedCmd::Dispatch { x: 2, y: 1, z: 1 },
            RecordedCmd::Dispatch { x: 3, y: 1, z: 1 },
        ];
        let orig_idxs = [0usize, 2, 4];
        let refits = vec![
            (2usize, RecordedCmd::RefitBlasBatch(Vec::new())),
            (2usize, RecordedCmd::RefitTlasBatch(Vec::new())),
            (5usize, RecordedCmd::RefitTlasBatch(Vec::new())),
        ];
        let spliced = crate::cmd::splice_bvh_refits(&kept, Some(&orig_idxs), refits);
        assert_eq!(spliced.len(), 6);
        assert!(matches!(spliced[0], RecordedCmd::Dispatch { x: 1, .. }));
        assert!(matches!(spliced[1], RecordedCmd::RefitBlasBatch(_)));
        assert!(matches!(spliced[2], RecordedCmd::RefitTlasBatch(_)));
        assert!(matches!(spliced[3], RecordedCmd::Dispatch { x: 2, .. }));
        assert!(matches!(spliced[4], RecordedCmd::Dispatch { x: 3, .. }));
        assert!(matches!(spliced[5], RecordedCmd::RefitTlasBatch(_)));
    }

    #[test]
    fn gpu_bvh_refit_matches_cpu_refit_for_blas_and_tlas_with_validation() {
        use hamlet_vk::ash::vk;
        use hamlet_vk::bvh_refit::{BlasRefitGeom, BlasRefitJob, BvhRefitPass, TlasRefitJob};
        use hamlet_vk::{VkConfig, VkContext, VkPageTable};

        let vk = VkContext::new(&VkConfig {
            app_name: "hamlet-bvh-refit-test".to_string(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_descriptor_buffer: false,
            enable_ray_query: false,
            enable_mesh_shader: false,
            ..Default::default()
        })
        .expect("Vulkan context with VVL + SyncVal");
        let validation = std::sync::Arc::clone(&vk.validation);
        let d = &vk.device;

        // Build a 32-triangle mesh (15 paired manifold quads + 1 unpaired + 1 collapsed degenerate)
        // with vertex stride 16B and a vertex positioned to straddle a 64 KiB page boundary!
        // Place vertex 0 at offset 0xFFF8 inside a 128 KiB VB so vertex 0's (x,y,z) straddles 0x10000.
        const VB_OFFSET: usize = 0xFFF8;
        const STRIDE: usize = 16;
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u16> = Vec::new();
        // 15 manifold quads (30 tris) in a 5x3 grid, all consistent winding.
        for gy in 0..4u32 {
            for gx in 0..6u32 {
                verts.push([gx as f32 * 1.5, gy as f32 * 1.5, ((gx + gy) & 1) as f32 * 0.5]);
            }
        }
        for gy in 0..3u16 {
            for gx in 0..5u16 {
                let v00 = gy * 6 + gx;
                let v10 = v00 + 1;
                let v01 = v00 + 6;
                let v11 = v01 + 1;
                // Consistent winding sharing diagonal (v10, v01) in opposite directions:
                indices.extend_from_slice(&[v00, v10, v01, v11, v01, v10]);
            }
        }
        // Plus 1 unpaired valid tri + 1 degenerate tri (will stay degenerate).
        let base_v = verts.len() as u16;
        verts.push([10.0, 0.0, 0.0]);
        verts.push([11.0, 0.0, 0.0]);
        verts.push([10.5, 1.0, 0.0]);
        indices.extend_from_slice(&[base_v, base_v + 1, base_v + 2]);
        let deg_v = verts.len() as u16;
        verts.push([2.0, 2.0, 2.0]);
        verts.push([2.0, 2.0, 2.0]);
        verts.push([2.0, 2.0, 2.0]);
        indices.extend_from_slice(&[deg_v, deg_v + 1, deg_v + 2]);

        let pack_vb = |vs: &[[f32; 3]]| -> Vec<u8> {
            let mut b = vec![0u8; vs.len() * STRIDE];
            for (i, v) in vs.iter().enumerate() {
                write_f32(&mut b, i * STRIDE, v[0]);
                write_f32(&mut b, i * STRIDE + 4, v[1]);
                write_f32(&mut b, i * STRIDE + 8, v[2]);
            }
            b
        };
        let ib_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let make_geom = |vs: &[[f32; 3]]| CachedGeom {
            desc: GeomDescSnapshot {
                geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags: 1,
                transform_3x4: 0,
                index_format: 57,
                vertex_format: 6,
                index_count: indices.len() as u32,
                vertex_count: vs.len() as u32,
                index_buffer: 1,
                vertex_buffer: 1,
                vertex_stride: STRIDE as u64,
            },
            stride: STRIDE,
            ib: GpuBytes::from_vec(ib_bytes.clone()),
            vb: GpuBytes::from_vec(pack_vb(vs)),
            xform: None,
            meshlet: None,
            v16_quant: None,
        };

        let mut scratch = BvhBuildScratch::default();
        let init_geom = make_geom(&verts);
        let init_info = build_blas_into_scratch(&[init_geom], true, true, &mut scratch);
        let init_blas = scratch.out_buf.clone();
        assert!(init_info.num_box32 >= 2, "must exercise multi-level Box32 climb (got {})", init_info.num_box32);
        assert!(init_info.paired_leaves >= 10, "must exercise paired quad refit");

        // Deform vertices substantially (translate + scale + twist; collapse unpaired tri to degenerate).
        let mut deformed = verts.clone();
        for (i, v) in deformed.iter_mut().enumerate() {
            v[0] = v[0] * 1.7 + 12.5 + (i as f32) * 0.03;
            v[1] = v[1] * 0.8 - 7.25;
            v[2] = v[2] * 2.2 + 4.0;
        }
        // Keep deg_v collapsed so degenerate AABB exclusion is tested.
        deformed[deg_v as usize] = [0.0, 0.0, 0.0];
        deformed[deg_v as usize + 1] = [0.0, 0.0, 0.0];
        deformed[deg_v as usize + 2] = [0.0, 0.0, 0.0];

        // CPU ground-truth refit.
        let mut cpu_blas = init_blas.clone();
        let def_geom = make_geom(&deformed);
        let cpu_info = refit_blas_bytes(&mut cpu_blas, &[def_geom]).expect("CPU refit succeeded");

        // Build TLAS with:
        // - Instance 0: dynamic BLAS at page 0x110 (out-of-place dst) with rotation + translation o2w
        // - Instance 1: static rehydrated BLAS at page 0x150 (magic = DEHYDRATED_BLAS_MAGIC)
        const PAGE_SRC_BLAS: u32 = 0x100;
        const PAGE_DST_BLAS: u32 = 0x110;
        const PAGE_INPLACE_BLAS: u32 = 0x118;
        const PAGE_VB: u32 = 0x120; // 2 pages (0x120, 0x121) for page-straddling VB
        const PAGE_IB: u32 = 0x130;
        const PAGE_TLAS: u32 = 0x140;
        const PAGE_STATIC_BLAS: u32 = 0x150;
        const PAGE_V16_BLAS: u32 = 0x160;
        const PAGE_V16_VB: u32 = 0x168;
        const PAGE_V16_IB: u32 = 0x170;
        const PAGE_F16_BLAS: u32 = 0x178;
        const PAGE_F16_VB: u32 = 0x180;
        const PAGE_SNORM_VB: u32 = 0x184;
        const PAGE_V2_BLAS: u32 = 0x188;
        const PAGE_V2_VB: u32 = 0x190;
        const PAGE_V2_IB: u32 = 0x194;

        // Build a vtx_fmt=16 (U24/U24/U16 + 36B V16QuantHeader at vb - 0x24) + idx_fmt=53
        // (2-meshlet MeshletIbTable) dynamic BLAS to verify exact GPU decoding against CPU.
        let encode_v16_prefix = |q: V16QuantHeader| -> [u8; 36] {
            let mut h = [0u8; 36];
            write_u32(&mut h, 0, 0x0000_0200);
            write_f32(&mut h, 4, q.orig[0]);
            write_f32(&mut h, 8, q.orig[1]);
            write_f32(&mut h, 12, q.orig[2]);
            write_f32(&mut h, 20, q.scale[0]);
            write_f32(&mut h, 24, q.scale[1]);
            write_f32(&mut h, 28, q.scale[2]);
            write_u32(&mut h, 32, 0x4080_0000);
            h
        };
        let encode_v16_verts = |pts: &[[f32; 3]], q: V16QuantHeader| -> Vec<u8> {
            let mut b = vec![0u8; pts.len() * 8];
            for (i, p) in pts.iter().enumerate() {
                let q0 = ((p[0] - q.orig[0]) / q.scale[0]).round().clamp(0.0, 16777215.0) as u32;
                let q1 = ((p[1] - q.orig[1]) / q.scale[1]).round().clamp(0.0, 16777215.0) as u32;
                let q2 = ((p[2] - q.orig[2]) / q.scale[2]).round().clamp(0.0, 65535.0) as u32;
                let dw0 = (q0 << 8) | (q1 & 0xFF);
                let dw1 = (q2 << 16) | ((q1 >> 8) & 0xFFFF);
                write_u32(&mut b, i * 8, dw0);
                write_u32(&mut b, i * 8 + 4, dw1);
            }
            b
        };
        // Pack 2 meshlets (meshlet 0: 2 tris / 4 verts, meshlet 1: 2 tris / 4 verts = 4 tris, 8 mverts).
        let v16_pts_init = [
            [0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.2],
            [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.4],
        ];
        let v16_pts_def = [
            [5.0f32, -2.0, 1.0], [7.5, -2.0, 1.2], [5.0, 0.5, 1.0], [7.5, 0.5, 2.0],
            [8.0, -1.0, 0.5], [10.0, -1.0, 0.5], [8.0, 2.0, 0.8], [10.0, 2.0, 1.6],
        ];
        let q_init = V16QuantHeader { orig: [-1.0, -1.0, -1.0], scale: [1e-4, 1e-4, 1e-3] };
        let q_def = V16QuantHeader { orig: [4.0, -3.0, 0.0], scale: [5e-4, 5e-4, 2e-3] };
        let mut meshlet_ib = Vec::new();
        meshlet_ib.extend_from_slice(&(0x8000_0000u32 | 2u32).to_le_bytes()); // num_meshlets = 2
        meshlet_ib.extend_from_slice(&4u32.to_le_bytes()); // total_tris = 4
        meshlet_ib.extend_from_slice(&8u32.to_le_bytes()); // total_mverts = 8
        // Meshlet 0 desc (16B): dw1 = (first_tri=0 << 16) | first_vert=0
        meshlet_ib.extend_from_slice(&[0u8; 16]);
        // Meshlet 1 desc (16B): dw1 = (first_tri=2 << 16) | first_vert=4
        let mut m1_desc = [0u8; 16];
        write_u32(&mut m1_desc, 4, (2u32 << 16) | 4u32);
        meshlet_ib.extend_from_slice(&m1_desc);
        // 4 packed 3x7-bit triangles (each meshlet is a consistent-winding quad: (0,1,2) & (3,2,1))
        for _ in 0..2 {
            let t0 = 0u32 | (1u32 << 7) | (2u32 << 14);
            let t1 = 3u32 | (2u32 << 7) | (1u32 << 14);
            meshlet_ib.extend_from_slice(&t0.to_le_bytes());
            meshlet_ib.extend_from_slice(&t1.to_le_bytes());
        }
        // 8 u16 vertex remap entries mapping to global vertices 0..8
        for vi in 0..8u16 {
            meshlet_ib.extend_from_slice(&vi.to_le_bytes());
        }
        let meshlet_table = MeshletIbTable::parse(&meshlet_ib).expect("meshlet IB parses");
        let meshlet_gpu = Arc::new(hamlet_vk::MeshletGpuTable {
            tris_off: meshlet_table.tris_off as u32,
            vremap_off: meshlet_table.vremap_off as u32,
            total_tris: meshlet_table.total_tris,
            total_mverts: meshlet_table.total_mverts,
            entries: meshlet_table
                .first_tri
                .iter()
                .copied()
                .zip(meshlet_table.first_vert.iter().copied())
                .map(|(t, v)| [t, v])
                .collect(),
        });
        let make_v16_geom = |pts: &[[f32; 3]], q: V16QuantHeader| CachedGeom::from_buffers(
            GeomDescSnapshot {
                geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags: 1,
                transform_3x4: 0,
                index_format: 53,
                vertex_format: 16,
                index_count: 12,
                vertex_count: pts.len() as u32,
                index_buffer: 1,
                vertex_buffer: 0x24,
                vertex_stride: 0x8008, // tests bit-15 flagged stride masking!
            },
            meshlet_ib.clone(),
            encode_v16_verts(pts, q),
            8,
            None,
            Some(q),
        );
        let mut s_v16 = BvhBuildScratch::default();
        let v16_init_info = build_blas_into_scratch(&[make_v16_geom(&v16_pts_init, q_init)], true, true, &mut s_v16);
        let v16_init_blas = s_v16.out_buf.clone();
        let mut v16_cpu_blas = v16_init_blas.clone();
        refit_blas_bytes(&mut v16_cpu_blas, &[make_v16_geom(&v16_pts_def, q_def)]).expect("v16 CPU refit");

        // Build a 2-geometry BLAS with geom 0 = vtx_fmt=10 (F16x4) and geom 1 = vtx_fmt=13 (I16x4Snorm).
        let pack_f16 = |pts: &[[f32; 3]]| -> Vec<u8> {
            // Exact half encoding for clean binary fractions (multiples of 0.25)
            let f32_to_f16 = |x: f32| -> u16 {
                let bits = x.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
                let mant = ((bits >> 13) & 0x3FF) as u16;
                if x == 0.0 { sign } else { sign | ((exp as u16) << 10) | mant }
            };
            let mut b = vec![0u8; pts.len() * 8];
            for (i, p) in pts.iter().enumerate() {
                write_u32(&mut b, i * 8, (f32_to_f16(p[0]) as u32) | ((f32_to_f16(p[1]) as u32) << 16));
                write_u32(&mut b, i * 8 + 4, f32_to_f16(p[2]) as u32);
            }
            b
        };
        let pack_snorm = |pts: &[[f32; 3]]| -> Vec<u8> {
            let mut b = vec![0u8; pts.len() * 8];
            for (i, p) in pts.iter().enumerate() {
                let s0 = (p[0] * 32767.0).round().clamp(-32768.0, 32767.0) as i16 as u16;
                let s1 = (p[1] * 32767.0).round().clamp(-32768.0, 32767.0) as i16 as u16;
                let s2 = (p[2] * 32767.0).round().clamp(-32768.0, 32767.0) as i16 as u16;
                write_u32(&mut b, i * 8, (s0 as u32) | ((s1 as u32) << 16));
                write_u32(&mut b, i * 8 + 4, s2 as u32);
            }
            b
        };
        let f16_init = [[0.0f32, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.25, 0.5]];
        let f16_def = [[-2.5f32, 1.25, 0.5], [3.75, 1.25, 0.5], [-2.5, 4.5, 1.75]];
        let snorm_init = [[-0.5f32, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.25]];
        let snorm_def = [[-0.75f32, 0.25, -0.5], [0.75, 0.25, -0.5], [0.0, 0.9, 0.5]];
        let make_f16_snorm_geoms = |fp: &[[f32; 3]], sp: &[[f32; 3]]| {
            vec![
                CachedGeom::from_buffers(
                    GeomDescSnapshot {
                        geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        flags: 1,
                        transform_3x4: 0,
                        index_format: 0,
                        vertex_format: 10,
                        index_count: 0,
                        vertex_count: 3,
                        index_buffer: 0,
                        vertex_buffer: 1,
                        vertex_stride: 8,
                    },
                    Vec::new(),
                    pack_f16(fp),
                    8,
                    None,
                    None,
                ),
                CachedGeom::from_buffers(
                    GeomDescSnapshot {
                        geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        flags: 0,
                        transform_3x4: 0,
                        index_format: 0,
                        vertex_format: 13,
                        index_count: 0,
                        vertex_count: 3,
                        index_buffer: 0,
                        vertex_buffer: 1,
                        vertex_stride: 8,
                    },
                    Vec::new(),
                    pack_snorm(sp),
                    8,
                    None,
                    None,
                ),
            ]
        };
        let mut s_f16 = BvhBuildScratch::default();
        let f16_init_info = build_blas_into_scratch(&make_f16_snorm_geoms(&f16_init, &snorm_init), true, true, &mut s_f16);
        let f16_init_blas = s_f16.out_buf.clone();
        let mut f16_cpu_blas = f16_init_blas.clone();
        refit_blas_bytes(&mut f16_cpu_blas, &make_f16_snorm_geoms(&f16_def, &snorm_def)).expect("f16/snorm CPU refit");

        // Build a vtx_fmt=2 (R32G32B32A32_FLOAT, 16B stride with bit-15 flagged `0x8010`) BLAS
        // with 2 triangles: tri 0 valid far from origin ([50..52]), tri 1 valid at build time then
        // given an OOB vertex index (99 >= vertex_count) on GPU refit to prove OOB vertices become
        // clean degenerate leaves instead of stretching the BLAS AABB to (0,0,0)!
        let pack_v2 = |pts: &[[f32; 3]]| -> Vec<u8> {
            let mut b = vec![0u8; pts.len() * 16];
            for (i, p) in pts.iter().enumerate() {
                write_f32(&mut b, i * 16, p[0]);
                write_f32(&mut b, i * 16 + 4, p[1]);
                write_f32(&mut b, i * 16 + 8, p[2]);
                write_f32(&mut b, i * 16 + 12, 1.0); // W component
            }
            b
        };
        let v2_pts_init = [[50.0f32, 60.0, 70.0], [52.0, 60.0, 70.0], [50.0, 62.0, 70.0], [55.0, 65.0, 75.0], [56.0, 65.0, 75.0], [55.0, 66.0, 75.0]];
        let v2_pts_def = [[51.0f32, 61.0, 71.0], [53.0, 61.0, 71.0], [51.0, 63.0, 72.0]];
        let v2_ib_init: Vec<u8> = [0u16, 1, 2, 3, 4, 5].iter().flat_map(|i| i.to_le_bytes()).collect();
        let v2_ib_oob: Vec<u8> = [0u16, 1, 2, 0, 1, 99].iter().flat_map(|i| i.to_le_bytes()).collect();
        let v2_raw_stride: u64 = 0x8010; // bit-15 flagged stride -> masked to 16 bytes
        let v2_stride = (v2_raw_stride & 0x7FFF) as usize;
        assert_eq!(v2_stride, 16);
        let v2_geom_init = CachedGeom::from_buffers(
            GeomDescSnapshot {
                geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags: 1,
                transform_3x4: 0,
                index_format: 57,
                vertex_format: 2,
                index_count: 6,
                vertex_count: v2_pts_init.len() as u32,
                index_buffer: 1,
                vertex_buffer: 1,
                vertex_stride: v2_raw_stride,
            },
            v2_ib_init,
            pack_v2(&v2_pts_init),
            v2_stride,
            None,
            None,
        );
        let mut s_v2 = BvhBuildScratch::default();
        let v2_init_info = build_blas_into_scratch(&[v2_geom_init], true, true, &mut s_v2);
        let v2_init_blas = s_v2.out_buf.clone();

        let dyn_o2w: [f32; 12] = [0.0, -2.0, 0.0, 100.0, 2.0, 0.0, 0.0, -50.0, 0.0, 0.0, 1.5, 25.0];
        let (w2o_t, w2o_m, is_trans) = invert_transform_3x4(&dyn_o2w).unwrap();
        let static_aabb = [-5.0f32, -6.0, -7.0, 8.0, 9.0, 10.0];
        let id_o2w: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (sw_t, sw_m, s_trans) = invert_transform_3x4(&id_o2w).unwrap();

        let init_dyn_world = Aabb::from_slice(init_info.root_aabb).transform_3x4(&dyn_o2w);
        let init_tlas_insts = [
            ResolvedInstance {
                object_to_world: dyn_o2w,
                id_and_mask: 0xFF00_0001,
                contrib_and_flags: 0,
                blas_root_ptr: init_info.root_ptr,
                blas_guest_va: (PAGE_DST_BLAS as u64) << 16,
                w2o_translation: w2o_t,
                w2o_matrix_3x3: w2o_m,
                is_translation_only: is_trans,
                instance_index: 0,
                world_aabb: init_dyn_world.to_slice(),
            },
            ResolvedInstance {
                object_to_world: id_o2w,
                id_and_mask: 0xFF00_0002,
                contrib_and_flags: 0,
                blas_root_ptr: 0x15,
                blas_guest_va: (PAGE_STATIC_BLAS as u64) << 16,
                w2o_translation: sw_t,
                w2o_matrix_3x3: sw_m,
                is_translation_only: s_trans,
                instance_index: 1,
                world_aabb: static_aabb,
            },
        ];
        let (init_tlas, tlas_info) = build_tlas_bytes(&init_tlas_insts);
        let expected_dyn_world = Aabb::from_slice(cpu_info.root_aabb).transform_3x4(&dyn_o2w);
        let mut expected_tlas_root = expected_dyn_world;
        expected_tlas_root.union(Aabb::from_slice(static_aabb));

        // Allocate host-visible coherent GPU buffers for each page-table-backed resource.
        let alloc_hv = |size: u64| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }.unwrap();
            let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
            let mt = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = unsafe {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mt)
                        .push_next(&mut flags),
                    None,
                )
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(buf, mem, 0) }.unwrap();
            let ptr = unsafe { d.map_memory(mem, 0, reqs.size, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();
            unsafe { std::ptr::write_bytes(ptr, 0, size as usize) };
            let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
            (buf, mem, ptr, bda)
        };

        let pg = 65536u64;
        let b_src = alloc_hv(pg);
        let b_dst = alloc_hv(pg);
        let b_inp = alloc_hv(pg);
        let b_vb = alloc_hv(2 * pg);
        let b_ib = alloc_hv(pg);
        let b_tlas = alloc_hv(pg);
        let b_stat = alloc_hv(pg);
        let b_v16_blas = alloc_hv(pg);
        let b_v16_vb = alloc_hv(pg);
        let b_v16_ib = alloc_hv(pg);
        let b_f16_blas = alloc_hv(pg);
        let b_f16_vb = alloc_hv(pg);
        let b_snorm_vb = alloc_hv(pg);
        let b_v2_blas = alloc_hv(pg);
        let b_v2_vb = alloc_hv(pg);
        let b_v2_ib = alloc_hv(pg);

        const V16_VB_OFF: usize = 0x100;
        unsafe {
            std::ptr::copy_nonoverlapping(init_blas.as_ptr(), b_src.2, init_blas.len());
            std::ptr::copy_nonoverlapping(init_blas.as_ptr(), b_inp.2, init_blas.len());
            let vb_raw = pack_vb(&deformed);
            std::ptr::copy_nonoverlapping(vb_raw.as_ptr(), b_vb.2.add(VB_OFFSET), vb_raw.len());
            std::ptr::copy_nonoverlapping(ib_bytes.as_ptr(), b_ib.2, ib_bytes.len());
            std::ptr::copy_nonoverlapping(init_tlas.as_ptr(), b_tlas.2, init_tlas.len());
            // Static BLAS has DEHYDRATED_BLAS_MAGIC so TLAS refit must preserve its CPU AABB.
            let mut stat_hdr = [0u8; 64];
            write_u32(&mut stat_hdr, 0x00, DEHYDRATED_BLAS_MAGIC);
            std::ptr::copy_nonoverlapping(stat_hdr.as_ptr(), b_stat.2, 64);
            // vtx_fmt=16 + meshlet IB buffers (live deformed V16QuantHeader at V16_VB_OFF - 0x24!)
            std::ptr::copy_nonoverlapping(v16_init_blas.as_ptr(), b_v16_blas.2, v16_init_blas.len());
            let q_hdr = encode_v16_prefix(q_def);
            std::ptr::copy_nonoverlapping(q_hdr.as_ptr(), b_v16_vb.2.add(V16_VB_OFF - 0x24), 36);
            let v16_raw = encode_v16_verts(&v16_pts_def, q_def);
            std::ptr::copy_nonoverlapping(v16_raw.as_ptr(), b_v16_vb.2.add(V16_VB_OFF), v16_raw.len());
            std::ptr::copy_nonoverlapping(meshlet_ib.as_ptr(), b_v16_ib.2, meshlet_ib.len());
            // vtx_fmt=10 (F16x4) + vtx_fmt=13 (I16x4Snorm) buffers
            std::ptr::copy_nonoverlapping(f16_init_blas.as_ptr(), b_f16_blas.2, f16_init_blas.len());
            let f16_raw = pack_f16(&f16_def);
            std::ptr::copy_nonoverlapping(f16_raw.as_ptr(), b_f16_vb.2, f16_raw.len());
            let snorm_raw = pack_snorm(&snorm_def);
            std::ptr::copy_nonoverlapping(snorm_raw.as_ptr(), b_snorm_vb.2, snorm_raw.len());
            // vtx_fmt=2 (F32x4, bit-15 stride 0x8010 -> 16) + OOB vertex index test buffers
            std::ptr::copy_nonoverlapping(v2_init_blas.as_ptr(), b_v2_blas.2, v2_init_blas.len());
            let v2_raw = pack_v2(&v2_pts_def);
            std::ptr::copy_nonoverlapping(v2_raw.as_ptr(), b_v2_vb.2, v2_raw.len());
            std::ptr::copy_nonoverlapping(v2_ib_oob.as_ptr(), b_v2_ib.2, v2_ib_oob.len());
        }

        let mut pt = VkPageTable::new(&vk).expect("VkPageTable");
        let push_stages = vk::ShaderStageFlags::COMPUTE;
        let pc_range = [vk::PushConstantRange::default().stage_flags(push_stages).size(112)];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range), None) }.unwrap();
        let mut refit = BvhRefitPass::new(&vk, layout, 2).expect("BvhRefitPass");

        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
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
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();

        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .unwrap();
        }
        pt.record_direct_updates(
            cmd,
            &[
                (PAGE_SRC_BLAS, b_src.3),
                (PAGE_DST_BLAS, b_dst.3),
                (PAGE_INPLACE_BLAS, b_inp.3),
                (PAGE_VB, b_vb.3),
                (PAGE_VB + 1, b_vb.3 + pg),
                (PAGE_IB, b_ib.3),
                (PAGE_TLAS, b_tlas.3),
                (PAGE_STATIC_BLAS, b_stat.3),
                (PAGE_V16_BLAS, b_v16_blas.3),
                (PAGE_V16_VB, b_v16_vb.3),
                (PAGE_V16_IB, b_v16_ib.3),
                (PAGE_F16_BLAS, b_f16_blas.3),
                (PAGE_F16_VB, b_f16_vb.3),
                (PAGE_SNORM_VB, b_snorm_vb.3),
                (PAGE_V2_BLAS, b_v2_blas.3),
                (PAGE_V2_VB, b_v2_vb.3),
                (PAGE_V2_IB, b_v2_ib.3),
            ],
        );

        let gpu_geom = BlasRefitGeom {
            vb_gva: ((PAGE_VB as u64) << 16) + VB_OFFSET as u64,
            ib_gva: (PAGE_IB as u64) << 16,
            xform_gva: 0,
            vb_stride: STRIDE as u32,
            vertex_count: deformed.len() as u32,
            index_count: indices.len() as u32,
            index_format: 57,
            vertex_format: 6,
            flags: 1,
            meshlet: None,
        };
        let blas_jobs = [
            // Job 0: out-of-place (src != dst) vtx_fmt=6
            BlasRefitJob {
                dst_gva: (PAGE_DST_BLAS as u64) << 16,
                src_gva: (PAGE_SRC_BLAS as u64) << 16,
                leaf_off: init_info.leaf_off,
                int_off: init_info.int_off,
                parents_off: init_info.parents_off,
                nleaf: init_info.num_leaves,
                nbox: init_info.num_box32,
                geoms: vec![gpu_geom.clone()],
            },
            // Job 1: in-place (src == dst) vtx_fmt=6
            BlasRefitJob {
                dst_gva: (PAGE_INPLACE_BLAS as u64) << 16,
                src_gva: (PAGE_INPLACE_BLAS as u64) << 16,
                leaf_off: init_info.leaf_off,
                int_off: init_info.int_off,
                parents_off: init_info.parents_off,
                nleaf: init_info.num_leaves,
                nbox: init_info.num_box32,
                geoms: vec![gpu_geom],
            },
            // Job 2: vtx_fmt=16 (U24/U24/U16 + live V16QuantHeader) + idx_fmt=53 (2-meshlet MeshletIbTable)
            BlasRefitJob {
                dst_gva: (PAGE_V16_BLAS as u64) << 16,
                src_gva: (PAGE_V16_BLAS as u64) << 16,
                leaf_off: v16_init_info.leaf_off,
                int_off: v16_init_info.int_off,
                parents_off: v16_init_info.parents_off,
                nleaf: v16_init_info.num_leaves,
                nbox: v16_init_info.num_box32,
                geoms: vec![BlasRefitGeom {
                    vb_gva: ((PAGE_V16_VB as u64) << 16) + V16_VB_OFF as u64,
                    ib_gva: (PAGE_V16_IB as u64) << 16,
                    xform_gva: 0,
                    vb_stride: 8,
                    vertex_count: v16_pts_def.len() as u32,
                    index_count: 12,
                    index_format: 53,
                    vertex_format: 16,
                    flags: 1,
                    meshlet: Some(meshlet_gpu),
                }],
            },
            // Job 3: multi-geom vtx_fmt=10 (F16x4) + vtx_fmt=13 (I16x4Snorm)
            BlasRefitJob {
                dst_gva: (PAGE_F16_BLAS as u64) << 16,
                src_gva: (PAGE_F16_BLAS as u64) << 16,
                leaf_off: f16_init_info.leaf_off,
                int_off: f16_init_info.int_off,
                parents_off: f16_init_info.parents_off,
                nleaf: f16_init_info.num_leaves,
                nbox: f16_init_info.num_box32,
                geoms: vec![
                    BlasRefitGeom {
                        vb_gva: (PAGE_F16_VB as u64) << 16,
                        ib_gva: 0,
                        xform_gva: 0,
                        vb_stride: 8,
                        vertex_count: 3,
                        index_count: 0,
                        index_format: 0,
                        vertex_format: 10,
                        flags: 1,
                        meshlet: None,
                    },
                    BlasRefitGeom {
                        vb_gva: (PAGE_SNORM_VB as u64) << 16,
                        ib_gva: 0,
                        xform_gva: 0,
                        vb_stride: 8,
                        vertex_count: 3,
                        index_count: 0,
                        index_format: 0,
                        vertex_format: 13,
                        flags: 0,
                        meshlet: None,
                    },
                ],
            },
            // Job 4: vtx_fmt=2 (F32x4) with bit-15 flagged stride (0x8010 & 0x7FFF = 16) + OOB vertex index
            BlasRefitJob {
                dst_gva: (PAGE_V2_BLAS as u64) << 16,
                src_gva: (PAGE_V2_BLAS as u64) << 16,
                leaf_off: v2_init_info.leaf_off,
                int_off: v2_init_info.int_off,
                parents_off: v2_init_info.parents_off,
                nleaf: v2_init_info.num_leaves,
                nbox: v2_init_info.num_box32,
                geoms: vec![BlasRefitGeom {
                    vb_gva: (PAGE_V2_VB as u64) << 16,
                    ib_gva: (PAGE_V2_IB as u64) << 16,
                    xform_gva: 0,
                    vb_stride: v2_stride as u32,
                    vertex_count: v2_pts_def.len() as u32,
                    index_count: 6,
                    index_format: 57,
                    vertex_format: 2,
                    flags: 1,
                    meshlet: None,
                }],
            },
        ];
        let pt_params = pt.bvh_refit_params();
        assert!(refit
            .record_blas_batch(cmd, layout, push_stages, 0, pt_params, &blas_jobs)
            .expect("record_blas_batch"));

        let tlas_jobs = [TlasRefitJob {
            tlas_gva: (PAGE_TLAS as u64) << 16,
            leaf_off: tlas_info.leaf_off,
            int_off: tlas_info.int_off,
            parents_off: tlas_info.parents_off,
            nbox: tlas_info.num_box32,
        }];
        assert!(refit
            .record_tlas_batch(cmd, layout, push_stages, 0, pt_params, &tlas_jobs)
            .expect("record_tlas_batch"));

        unsafe {
            d.end_command_buffer(cmd).unwrap();
            let cbs = [cmd];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let q = *vk.graphics_queue.lock().unwrap();
            d.queue_submit(q, &sub, fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        }

        // Verify BOTH out-of-place (`b_dst`) and in-place (`b_inp`) BLASes match CPU `cpu_blas`!
        let gpu_oop = unsafe { std::slice::from_raw_parts(b_dst.2, cpu_blas.len()) };
        let gpu_inp = unsafe { std::slice::from_raw_parts(b_inp.2, cpu_blas.len()) };
        for (label, gpu_buf) in [("oop", gpu_oop), ("inplace", gpu_inp)] {
            assert_eq!(read_u32(gpu_buf, 0x00), BUILT_AS_MAGIC, "{label} magic");
            assert_eq!(read_u32(gpu_buf, 0x0C), init_info.num_leaves, "{label} nleaf");
            for k in 0..6 {
                let g = read_f32(gpu_buf, 0x10 + k * 4);
                let c = read_f32(&cpu_blas, 0x10 + k * 4);
                assert!((g - c).abs() < 1e-5, "{label} root_aabb[{k}] gpu={g} cpu={c}");
            }
            for li in 0..init_info.num_leaves as usize {
                let off = init_info.leaf_off as usize + li * 64;
                for f in 0..12 {
                    let g = read_f32(gpu_buf, off + f * 4);
                    let c = read_f32(&cpu_blas, off + f * 4);
                    assert!((g - c).abs() < 1e-5, "{label} leaf[{li}] f[{f}] gpu={g} cpu={c}");
                }
                for w in 12..16 {
                    assert_eq!(
                        read_u32(gpu_buf, off + w * 4),
                        read_u32(&cpu_blas, off + w * 4),
                        "{label} leaf[{li}] meta w[{w}]"
                    );
                }
            }
            for ni in 0..init_info.num_box32 as usize {
                let off = init_info.int_off as usize + ni * 128;
                for w in 0..4 {
                    assert_eq!(read_u32(gpu_buf, off + w * 4), read_u32(&cpu_blas, off + w * 4), "{label} box[{ni}] child[{w}]");
                }
                for f in 4..28 {
                    let g = read_f32(gpu_buf, off + f * 4);
                    let c = read_f32(&cpu_blas, off + f * 4);
                    if c.is_infinite() {
                        assert_eq!(g.to_bits(), c.to_bits(), "{label} box[{ni}] inf f[{f}]");
                    } else {
                        assert!((g - c).abs() < 1e-5, "{label} box[{ni}] f[{f}] gpu={g} cpu={c}");
                    }
                }
            }
        }

        // Verify vtx_fmt=16 + meshlet IB (`b_v16_blas`) and vtx_fmt=10/13 (`b_f16_blas`) match CPU
        // within float tolerance, with bit-exact leaf metadata.
        let gpu_v16 = unsafe { std::slice::from_raw_parts(b_v16_blas.2, v16_cpu_blas.len()) };
        let gpu_f16 = unsafe { std::slice::from_raw_parts(b_f16_blas.2, f16_cpu_blas.len()) };
        for (label, gpu_buf, cpu_buf, info) in [
            ("v16_meshlet", gpu_v16, &v16_cpu_blas, v16_init_info),
            ("f16_snorm", gpu_f16, &f16_cpu_blas, f16_init_info),
        ] {
            for k in 0..6 {
                let g = read_f32(gpu_buf, 0x10 + k * 4);
                let c = read_f32(cpu_buf, 0x10 + k * 4);
                assert!((g - c).abs() < 1e-4, "{label} root_aabb[{k}] gpu={g} cpu={c}");
            }
            for li in 0..info.num_leaves as usize {
                let off = info.leaf_off as usize + li * 64;
                for f in 0..12 {
                    let g = read_f32(gpu_buf, off + f * 4);
                    let c = read_f32(cpu_buf, off + f * 4);
                    assert!((g - c).abs() < 1e-4, "{label} leaf[{li}] f[{f}] gpu={g} cpu={c}");
                }
                for w in 12..16 {
                    assert_eq!(read_u32(gpu_buf, off + w * 4), read_u32(cpu_buf, off + w * 4), "{label} leaf[{li}] meta[{w}]");
                }
            }
        }

        // Verify vtx_fmt=2 (bit-15 stride 0x8010 -> 16) + OOB vertex exclusion: root AABB must
        // cover ONLY tri 0 ([51,61,71]..[53,63,72]) and must NOT stretch to (0,0,0)!
        let gpu_v2 = unsafe { std::slice::from_raw_parts(b_v2_blas.2, v2_init_blas.len()) };
        let exp_v2_aabb = [51.0f32, 61.0, 71.0, 53.0, 63.0, 72.0];
        for k in 0..6 {
            let g = read_f32(gpu_v2, 0x10 + k * 4);
            assert!(
                (g - exp_v2_aabb[k]).abs() < 1e-5,
                "v2_oob root_aabb[{k}] gpu={g} exp={} (must not stretch to 0,0,0)",
                exp_v2_aabb[k]
            );
        }

        // Verify TLAS root AABB and child AABBs (dynamic updated, static preserved!).
        let gpu_tlas = unsafe { std::slice::from_raw_parts(b_tlas.2, init_tlas.len()) };
        let exp_ra = expected_tlas_root.to_slice();
        for k in 0..6 {
            let g = read_f32(gpu_tlas, 0x10 + k * 4);
            assert!((g - exp_ra[k]).abs() < 1e-4, "tlas root_aabb[{k}] gpu={g} exp={}", exp_ra[k]);
        }
        // Check root Box32 child AABBs contain exact expected dynamic & static world AABBs.
        let t_off = tlas_info.int_off as usize;
        let dyn_c_exp = expected_dyn_world.to_slice();
        let mut saw_dyn = false;
        let mut saw_stat = false;
        for slot in 0..4 {
            let c = read_u32(gpu_tlas, t_off + slot * 4);
            if c == BVH_INVALID_NODE {
                continue;
            }
            let bo = t_off + 16 + slot * 24;
            let bb: [f32; 6] = std::array::from_fn(|k| read_f32(gpu_tlas, bo + k * 4));
            if bb.iter().zip(dyn_c_exp.iter()).all(|(a, b)| (a - b).abs() < 1e-4) {
                saw_dyn = true;
            }
            if bb.iter().zip(static_aabb.iter()).all(|(a, b)| (a - b).abs() < 1e-4) {
                saw_stat = true;
            }
        }
        assert!(saw_dyn, "TLAS root Box32 must reflect GPU-refitted dynamic BLAS world AABB");
        assert!(saw_stat, "TLAS root Box32 must preserve static rehydrated BLAS world AABB");

        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            drop(refit);
            d.destroy_pipeline_layout(layout, None);
            drop(pt);
            for (buf, mem, _, _) in [
                b_src, b_dst, b_inp, b_vb, b_ib, b_tlas, b_stat, b_v16_blas, b_v16_vb, b_v16_ib, b_f16_blas, b_f16_vb, b_snorm_vb,
                b_v2_blas, b_v2_vb, b_v2_ib,
            ] {
                d.unmap_memory(mem);
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
        }

        let (vvl_err, vvl_warn) = (validation.error_count(), validation.warning_count());
        assert_eq!(
            (vvl_err, vvl_warn),
            (0, 0),
            "VVL/SyncVal messages:\n{}",
            validation.snapshot_messages().join("\n")
        );
    }

    #[test]
    fn gpu_refit_src_magic_rejects_stale_and_overwritten_buffers() {
        assert!(gpu_refit_src_magic_valid(Some(BUILT_AS_MAGIC), false));
        assert!(gpu_refit_src_magic_valid(Some(BUILT_AS_MAGIC), true));
        assert!(!gpu_refit_src_magic_valid(Some(0), false));
        assert!(gpu_refit_src_magic_valid(Some(0), true));
        assert!(!gpu_refit_src_magic_valid(Some(0xDEAD_BEEF), false));
        assert!(!gpu_refit_src_magic_valid(Some(0xDEAD_BEEF), true));
        assert!(!gpu_refit_src_magic_valid(None, false));
        assert!(!gpu_refit_src_magic_valid(None, true));
    }

    #[test]
    fn bvh_vram_gpu_dirty_skips_header_readback_and_disjoint_4k_write_avoids_stall() {
        use std::sync::atomic::AtomicUsize;

        static READBACK_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn fail_if_readback(_canon_hp: u64, _va: usize, _is_pool: bool, _is_write: bool) -> bool {
            READBACK_CALLS.fetch_add(1, Ordering::SeqCst);
            true
        }

        let rt = D3D12XRuntime::new(false, None).expect("runtime");
        let alloc = crate::sys::HostAlloc::new(65_536).expect("alloc 64 KiB page");
        let base_va = alloc.ptr() as u64;
        assert_eq!(base_va & 0xFFFF, 0);
        let guest_va = rt.gpu.guest_va_high_ok(base_va, "bvh_noaccess_test").expect("guest va");
        let canon_hp = base_va >> 16;

        // Populate `built_blas_meta` for `base_va`.
        let meta = BuiltBlasMeta {
            guest_va,
            total_bytes: 256,
            aligned_bytes: 256,
            leaf_off: 0x40,
            int_off: 0xC0,
            parents_off: 0x100,
            root_ptr: 0x18,
            nleaf: 1,
            nbox: 1,
            last_aabb: [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            geoms: Vec::new(),
            oop_gpu_written: false,
            gpu_refit_owned: true,
            is_rehyd: false,
        };
        insert_built_blas_meta(base_va, meta);

        // Arm ONLY 4 KiB slice 0 (where the BLAS header lives) as `PAGE_NOACCESS` (`VramGpuDirty`).
        READBACK_CALLS.store(0, Ordering::SeqCst);
        crate::mirror_sync::set_gpu_readback_handler(Some(fail_if_readback));
        crate::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&[(canon_hp, 0x0001)]);
        assert!(crate::mirror_sync::is_host_va_gpu_noaccess_slice(base_va, 64));
        assert!(!crate::mirror_sync::is_host_va_gpu_noaccess_slice(base_va + 0x4000, 64));

        // 1. `resolve_blas_header` MUST resolve from `built_blas_meta` without touching `PAGE_NOACCESS`!
        let resolved = resolve_blas_header(&rt, base_va);
        assert!(resolved.is_some(), "resolve_blas_header must succeed on VramGpuDirty BLAS");
        let (gva, root_ptr, _aabb, is_rehyd) = resolved.unwrap();
        assert_eq!(gva, guest_va);
        assert_eq!(root_ptr, 0x18);
        assert!(!is_rehyd);
        assert_eq!(
            READBACK_CALLS.load(Ordering::SeqCst),
            0,
            "resolve_blas_header must trigger ZERO synchronous readbacks on VramGpuDirty BLAS"
        );

        // 2. Writing a disjoint 4 KiB slice (slice 4 = +0x4000) via `prepare_kernel_write_target`
        //    must NOT trigger a false-sharing GPU readback stall!
        crate::mirror_sync::prepare_kernel_write_target((base_va + 0x4000) as usize, 128);
        assert_eq!(
            READBACK_CALLS.load(Ordering::SeqCst),
            0,
            "disjoint 4 KiB slice write must NOT trigger VramGpuDirty readback"
        );

        // 3. Clean up protections & test handler before `alloc` drops.
        crate::mirror_sync::disarm_all_for_canonical_page(canon_hp);
        crate::mirror_sync::set_gpu_readback_handler(None);
        if let Ok(mut map) = built_blas_meta().write() {
            map.remove(&base_va);
        }
    }

    #[test]
    fn gpu_skinned_hw_blas_update_end_to_end_with_validation() {
        use hamlet_vk::ash::vk;
        use hamlet_vk::bvh_refit::{BlasRefitGeom, BlasRefitJob, BvhRefitPass};
        use hamlet_vk::hw_rt::{HwRtManager, HwTlasBuildJob, HwTlasInstance};
        use hamlet_vk::{BindlessResources, VkConfig, VkContext, VkPageTable};

        let vk = VkContext::new(&VkConfig {
            app_name: "hamlet-hw-rt-skinned-e2e".to_string(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan context with VVL + SyncVal");
        if !vk.caps.has_ray_query {
            return;
        }
        let validation = std::sync::Arc::clone(&vk.validation);
        let d = &vk.device;

        // 2-geometry skinned BLAS:
        //   geom 0 (opaque=true): 2 paired triangles forming a quad (4 verts, 6 indices)
        //   geom 1 (opaque=false): 1 non-opaque triangle (3 verts, 3 indices)
        // Exercises multi-geometry opacity grouping + paired leaf_slots extraction in `bvh_refit_leaves.spv`.
        let g0_init: [[f32; 3]; 4] = [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
        ];
        let g0_idx: [u16; 6] = [0, 1, 2, 3, 2, 1];
        let g1_init: [[f32; 3]; 3] = [
            [4.0, 0.0, 3.0],
            [6.0, 0.0, 3.0],
            [4.0, 2.0, 3.0],
        ];
        let g1_idx: [u16; 3] = [0, 1, 2];

        let pack_vb = |vs: &[[f32; 3]]| -> Vec<u8> {
            let mut b = vec![0u8; vs.len() * 12];
            for (i, v) in vs.iter().enumerate() {
                write_f32(&mut b, i * 12, v[0]);
                write_f32(&mut b, i * 12 + 4, v[1]);
                write_f32(&mut b, i * 12 + 8, v[2]);
            }
            b
        };
        let pack_ib = |ix: &[u16]| -> Vec<u8> { ix.iter().flat_map(|v| v.to_le_bytes()).collect() };

        let make_cached = |vs: &[[f32; 3]], ix: &[u16], flags: u32| CachedGeom {
            desc: GeomDescSnapshot {
                geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags,
                transform_3x4: 0,
                index_format: 57, // R16_UINT
                vertex_format: 6, // R32G32B32_FLOAT
                index_count: ix.len() as u32,
                vertex_count: vs.len() as u32,
                index_buffer: 1,
                vertex_buffer: 1,
                vertex_stride: 12,
            },
            stride: 12,
            ib: GpuBytes::from_vec(pack_ib(ix)),
            vb: GpuBytes::from_vec(pack_vb(vs)),
            xform: None,
            meshlet: None,
            v16_quant: None,
        };

        let mut scratch = BvhBuildScratch::default();
        let init_geoms = [make_cached(&g0_init, &g0_idx, 1), make_cached(&g1_init, &g1_idx, 0)];
        let init_info = build_blas_into_scratch(&init_geoms, true, true, &mut scratch);
        let init_blas = scratch.out_buf.clone();
        assert!(init_info.num_leaves >= 2, "expected >= 2 leaves across 2 geometries");

        const PAGE_SRC_BLAS: u32 = 0x200;
        const PAGE_OOP_BLAS: u32 = 0x204;
        const PAGE_VB0: u32 = 0x210;
        const PAGE_IB0: u32 = 0x212;
        const PAGE_VB1: u32 = 0x214;
        const PAGE_IB1: u32 = 0x216;
        let src_gva = (PAGE_SRC_BLAS as u64) << 16;
        let oop_gva = (PAGE_OOP_BLAS as u64) << 16;

        let hw_init_job = hw_blas_job_from_guest_blas(src_gva, &init_blas, true)
            .expect("hw_blas_job_from_guest_blas");
        assert_eq!(hw_init_job.geoms.len(), 2, "1 opaque + 1 non-opaque HW geometry");
        assert_eq!(hw_init_job.leaf_slots.len(), init_info.num_leaves as usize);

        // Animate both geometries to a new pose (+10 in X, +1 in Z).
        let g0_anim: [[f32; 3]; 4] = g0_init.map(|v| [v[0] + 10.0, v[1], v[2] + 1.0]);
        let g1_anim: [[f32; 3]; 3] = g1_init.map(|v| [v[0] + 10.0, v[1], v[2] + 1.0]);

        let alloc_hv = |size: u64| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }.unwrap();
            let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
            let mt = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = unsafe {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mt)
                        .push_next(&mut flags),
                    None,
                )
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(buf, mem, 0) }.unwrap();
            let ptr = unsafe { d.map_memory(mem, 0, reqs.size, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();
            unsafe { std::ptr::write_bytes(ptr, 0, size as usize) };
            let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
            (buf, mem, ptr, bda)
        };

        let pg = 65536u64;
        let b_src = alloc_hv(pg);
        let b_oop = alloc_hv(pg);
        let b_vb0 = alloc_hv(pg);
        let b_ib0 = alloc_hv(pg);
        let b_vb1 = alloc_hv(pg);
        let b_ib1 = alloc_hv(pg);
        unsafe {
            std::ptr::copy_nonoverlapping(init_blas.as_ptr(), b_src.2, init_blas.len());
            std::ptr::copy_nonoverlapping(init_blas.as_ptr(), b_oop.2, init_blas.len());
            let vb0 = pack_vb(&g0_anim);
            let ib0 = pack_ib(&g0_idx);
            let vb1 = pack_vb(&g1_anim);
            let ib1 = pack_ib(&g1_idx);
            std::ptr::copy_nonoverlapping(vb0.as_ptr(), b_vb0.2, vb0.len());
            std::ptr::copy_nonoverlapping(ib0.as_ptr(), b_ib0.2, ib0.len());
            std::ptr::copy_nonoverlapping(vb1.as_ptr(), b_vb1.2, vb1.len());
            std::ptr::copy_nonoverlapping(ib1.as_ptr(), b_ib1.2, ib1.len());
        }

        let mut pt = VkPageTable::new(&vk).expect("VkPageTable");

        let bindless = BindlessResources::new(&vk).expect("bindless");
        let push_range = vk::PushConstantRange::default()
            .stage_flags(hamlet_vk::compiled_stages())
            .offset(0)
            .size(hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES);
        let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )
        }
        .unwrap();

        let mut refit = BvhRefitPass::new(&vk, layout, 2).expect("BvhRefitPass::new");
        let mut hw_rt = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            hamlet_vk::compiled_stages(),
            hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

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

        // Frame 0: populate page table + initial ALLOW_UPDATE HW BLAS build.
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        pt.record_direct_updates(
            cmd,
            &[
                (PAGE_SRC_BLAS, b_src.3),
                (PAGE_OOP_BLAS, b_oop.3),
                (PAGE_VB0, b_vb0.3),
                (PAGE_IB0, b_ib0.3),
                (PAGE_VB1, b_vb1.3),
                (PAGE_IB1, b_ib1.3),
            ],
        );
        hw_rt.record_build_blas_batch(&vk, cmd, 0, &[hw_init_job]).unwrap();
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        hw_rt.note_submitted(0);
        hw_rt.retire_slot(0);

        // Frame 1: real GPU `bvh_refit_leaves.spv` extraction + HW BLAS mode=UPDATE for BOTH
        // in-place (`dst == src`) and out-of-place (`dst != src`) + TLAS build.
        let refit_geoms = vec![
            BlasRefitGeom {
                vb_gva: (PAGE_VB0 as u64) << 16,
                ib_gva: (PAGE_IB0 as u64) << 16,
                xform_gva: 0,
                vb_stride: 12,
                vertex_count: g0_anim.len() as u32,
                index_count: g0_idx.len() as u32,
                index_format: 57,
                vertex_format: 6,
                flags: 1,
                meshlet: None,
            },
            BlasRefitGeom {
                vb_gva: (PAGE_VB1 as u64) << 16,
                ib_gva: (PAGE_IB1 as u64) << 16,
                xform_gva: 0,
                vb_stride: 12,
                vertex_count: g1_anim.len() as u32,
                index_count: g1_idx.len() as u32,
                index_format: 57,
                vertex_format: 6,
                flags: 0,
                meshlet: None,
            },
        ];
        let job_inplace = BlasRefitJob {
            dst_gva: src_gva,
            src_gva,
            leaf_off: init_info.leaf_off,
            int_off: init_info.int_off,
            parents_off: init_info.parents_off,
            nleaf: init_info.num_leaves,
            nbox: init_info.num_box32,
            geoms: refit_geoms.clone(),
        };
        let job_oop = BlasRefitJob {
            dst_gva: oop_gva,
            src_gva,
            leaf_off: init_info.leaf_off,
            int_off: init_info.int_off,
            parents_off: init_info.parents_off,
            nleaf: init_info.num_leaves,
            nbox: init_info.num_box32,
            geoms: refit_geoms,
        };
        let jobs = [job_oop, job_inplace];

        unsafe {
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).unwrap();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        let plan = hw_rt.prepare_refit_vert_targets(&vk, cmd, 0, &jobs).unwrap();
        assert!(plan.has_updates(), "both 2-geometry skinned jobs must target HW UPDATE");
        let pt_params = pt.bvh_refit_params();
        let ran = refit
            .record_blas_batch_with_hw_targets(
                cmd,
                layout,
                hamlet_vk::compiled_stages(),
                0,
                pt_params,
                &jobs,
                Some(&plan.bvh_targets),
            )
            .expect("record_blas_batch_with_hw_targets");
        assert!(ran, "bvh_refit_leaves.spv must execute");
        hw_rt.record_refit_blas_updates(&vk, cmd, 0, &plan).unwrap();
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x3000_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 1,
                    contrib_and_flags: 0,
                    blas_guest_va: src_gva,
                },
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 2,
                    contrib_and_flags: 0,
                    blas_guest_va: oop_gva,
                },
            ],
        };
        hw_rt.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        hw_rt.note_submitted(0);
        hw_rt.retire_slot(0);

        assert_eq!(hw_rt.stats.blas_gpu_updates, 2, "both in-place and out-of-place HW BLAS updates");
        assert_eq!(hw_rt.stats.blas_gpu_update_skipped, 0, "multi-geom skinned BLAS must not be skipped");
        assert_eq!(hw_rt.stats.tlas_instances_missing_blas, 0, "both updated BLASes must resolve in TLAS");

        // Verify guest BVH root AABB also updated to animated pose (+10 X, +1 Z).
        let gpu_oop = unsafe { std::slice::from_raw_parts(b_oop.2, init_blas.len()) };
        assert!((read_f32(gpu_oop, 0x10) - 10.0).abs() < 1e-4, "animated min_x=10");
        assert!((read_f32(gpu_oop, 0x1C) - 16.0).abs() < 1e-4, "animated max_x=16");

        unsafe {
            d.destroy_command_pool(pool, None);
            drop(hw_rt);
            drop(refit);
            d.destroy_pipeline_layout(layout, None);
            drop(bindless);
            drop(pt);
            for (buf, mem, _, _) in [b_src, b_oop, b_vb0, b_ib0, b_vb1, b_ib1] {
                d.unmap_memory(mem);
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
        }

        let (vvl_err, vvl_warn) = (validation.error_count(), validation.warning_count());
        assert_eq!(
            (vvl_err, vvl_warn),
            (0, 0),
            "VVL/SyncVal messages:\n{}",
            validation.snapshot_messages().join("\n")
        );
    }

    #[test]
    fn hw_rt_skip_sw_tree_blas_tlas_and_gpu_refit_vvl_syncval_clean() {
        use hamlet_vk::ash::vk;
        use hamlet_vk::bvh_refit::{BlasRefitGeom, BlasRefitJob, BvhRefitPass};
        use hamlet_vk::hw_rt::{HwRtManager, HwTlasBuildJob, HwTlasInstance};
        use hamlet_vk::{BindlessResources, VkConfig, VkContext, VkPageTable};

        let pack_vb = |vs: &[[f32; 3]]| -> Vec<u8> {
            let mut b = vec![0u8; vs.len() * 12];
            for (i, v) in vs.iter().enumerate() {
                write_f32(&mut b, i * 12, v[0]);
                write_f32(&mut b, i * 12 + 4, v[1]);
                write_f32(&mut b, i * 12 + 8, v[2]);
            }
            b
        };
        let pack_ib = |ix: &[u16]| -> Vec<u8> { ix.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let g0_init: [[f32; 3]; 4] = [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
        ];
        let g0_idx: [u16; 6] = [0, 1, 2, 3, 2, 1];
        let g0_anim: [[f32; 3]; 4] = g0_init.map(|v| [v[0] + 5.0, v[1], v[2] + 1.0]);
        let make_cached = |vs: &[[f32; 3]], ix: &[u16]| CachedGeom {
            desc: GeomDescSnapshot {
                geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags: 1,
                transform_3x4: 0,
                index_format: 57,
                vertex_format: 6,
                index_count: ix.len() as u32,
                vertex_count: vs.len() as u32,
                index_buffer: 1,
                vertex_buffer: 1,
                vertex_stride: 12,
            },
            stride: 12,
            ib: GpuBytes::from_vec(pack_ib(ix)),
            vb: GpuBytes::from_vec(pack_vb(vs)),
            xform: None,
            meshlet: None,
            v16_quant: None,
        };

        // 1. Build BLAS with `skip_sw_tree = true` -> nbox=0, valid root_ptr=0x08, valid CPU refit.
        let mut scratch = BvhBuildScratch::default();
        let init_geom = make_cached(&g0_init, &g0_idx);
        let init_info = build_blas_into_scratch_opts(&[init_geom], true, true, true, &mut scratch);
        assert_eq!(init_info.num_box32, 0);
        assert_eq!(init_info.leaf_off, 0x40);
        assert_eq!(init_info.root_ptr, 0x08);
        assert!(init_info.num_leaves >= 1);
        let init_blas = scratch.out_buf.clone();

        // CPU refit fallback must handle `nbox == 0` cleanly.
        let mut cpu_copy = init_blas.clone();
        let anim_geom = make_cached(&g0_anim, &g0_idx);
        let cpu_info = refit_blas_bytes(&mut cpu_copy, &[anim_geom]).expect("nbox==0 CPU refit");
        assert_eq!(cpu_info.num_box32, 0);
        for (k, exp) in [5.0f32, 0.0, 3.0, 7.0, 2.0, 3.0].iter().enumerate() {
            assert!((cpu_info.root_aabb[k] - exp).abs() < 1e-4, "cpu root_aabb[{k}]={} exp={exp}", cpu_info.root_aabb[k]);
        }

        // 2. Build TLAS with `skip_sw_tree = true` -> nbox=0, leaf_off=0x80, root_ptr=0x16.
        let inst = ResolvedInstance {
            object_to_world: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            id_and_mask: (0xFF << 24) | 1,
            contrib_and_flags: 0,
            blas_root_ptr: init_info.root_ptr,
            blas_guest_va: 0x0200_0000,
            w2o_translation: [0.0; 3],
            w2o_matrix_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            is_translation_only: true,
            instance_index: 0,
            world_aabb: init_info.root_aabb,
        };
        let (tlas_buf, tlas_info) = build_tlas_bytes_opts(&[inst], true);
        assert_eq!(tlas_info.num_box32, 0);
        assert_eq!(tlas_info.leaf_off, 0x80);
        assert_eq!(tlas_info.root_ptr, 0x16);
        assert_eq!(tlas_buf.len(), 0x100);

        // 3. GPU refit (`nbox == 0`, skipping `bvh_refit_boxes.spv`) + HW BLAS UPDATE under VVL + SyncVal.
        let vk = VkContext::new(&VkConfig {
            app_name: "hamlet-hw-rt-skip-sw-bvh".to_string(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let validation = std::sync::Arc::clone(&vk.validation);
        let d = &vk.device;

        let alloc_hv = |size: u64| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }.unwrap();
            let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
            let mt = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = unsafe {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mt)
                        .push_next(&mut flags),
                    None,
                )
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(buf, mem, 0) }.unwrap();
            let ptr = unsafe { d.map_memory(mem, 0, reqs.size, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();
            unsafe { std::ptr::write_bytes(ptr, 0, size as usize) };
            let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
            (buf, mem, ptr, bda)
        };

        const PG_BLAS: u32 = 0x240;
        const PG_VB: u32 = 0x244;
        const PG_IB: u32 = 0x246;
        let b_blas = alloc_hv(65536);
        let b_vb = alloc_hv(65536);
        let b_ib = alloc_hv(65536);
        unsafe {
            std::ptr::copy_nonoverlapping(init_blas.as_ptr(), b_blas.2, init_blas.len());
            let vb = pack_vb(&g0_anim);
            let ib = pack_ib(&g0_idx);
            std::ptr::copy_nonoverlapping(vb.as_ptr(), b_vb.2, vb.len());
            std::ptr::copy_nonoverlapping(ib.as_ptr(), b_ib.2, ib.len());
        }

        let mut pt = VkPageTable::new(&vk).expect("VkPageTable");
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let push_range = vk::PushConstantRange::default()
            .stage_flags(hamlet_vk::compiled_stages())
            .offset(0)
            .size(hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES);
        let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )
        }
        .unwrap();
        let mut refit = BvhRefitPass::new(&vk, layout, 2).expect("BvhRefitPass");
        let mut hw_rt = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            hamlet_vk::compiled_stages(),
            hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager");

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

        let blas_gva = (PG_BLAS as u64) << 16;
        let hw_job = hw_blas_job_from_guest_blas(blas_gva, &init_blas, true).expect("hw job");
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        }
        pt.record_direct_updates(cmd, &[(PG_BLAS, b_blas.3), (PG_VB, b_vb.3), (PG_IB, b_ib.3)]);
        hw_rt.record_build_blas_batch(&vk, cmd, 0, &[hw_job]).unwrap();
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        hw_rt.note_submitted(0);
        hw_rt.retire_slot(0);

        let refit_job = BlasRefitJob {
            dst_gva: blas_gva,
            src_gva: blas_gva,
            leaf_off: init_info.leaf_off,
            int_off: init_info.int_off,
            parents_off: init_info.parents_off,
            nleaf: init_info.num_leaves,
            nbox: 0,
            geoms: vec![BlasRefitGeom {
                vb_gva: (PG_VB as u64) << 16,
                ib_gva: (PG_IB as u64) << 16,
                xform_gva: 0,
                vb_stride: 12,
                vertex_count: g0_anim.len() as u32,
                index_count: g0_idx.len() as u32,
                index_format: 57,
                vertex_format: 6,
                flags: 1,
                meshlet: None,
            }],
        };

        unsafe {
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).unwrap();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        }
        let plan = hw_rt.prepare_refit_vert_targets(&vk, cmd, 0, &[refit_job.clone()]).unwrap();
        assert!(plan.has_updates());
        let pt_params = pt.bvh_refit_params();
        let ran = refit
            .record_blas_batch_with_hw_targets(
                cmd,
                layout,
                hamlet_vk::compiled_stages(),
                0,
                pt_params,
                &[refit_job],
                Some(&plan.bvh_targets),
            )
            .unwrap();
        assert!(ran);
        hw_rt.record_refit_blas_updates(&vk, cmd, 0, &plan).unwrap();
        hw_rt
            .record_build_tlas(
                &vk,
                cmd,
                0,
                &HwTlasBuildJob {
                    dst_gva: 0x3100_0000,
                    guest_bytes: 4096,
                    leaf_off: 0x80,
                    instances: vec![HwTlasInstance {
                        transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                        id_and_mask: (0xFF << 24) | 1,
                        contrib_and_flags: 0,
                        blas_guest_va: blas_gva,
                    }],
                },
            )
            .unwrap();
        unsafe { d.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        hw_rt.note_submitted(0);
        hw_rt.retire_slot(0);

        assert_eq!(hw_rt.stats.blas_gpu_updates, 1);
        assert_eq!(hw_rt.stats.blas_gpu_update_skipped, 0);
        // Confirm moved vertices (`+5` in X, `+1` in Z) reached the guest leaf buffer via `bvh_refit_leaves.spv`.
        let gpu_blas = unsafe { std::slice::from_raw_parts(b_blas.2, init_blas.len()) };
        let leaf_v0x = read_f32(gpu_blas, init_info.leaf_off as usize);
        let leaf_v0z = read_f32(gpu_blas, init_info.leaf_off as usize + 8);
        assert!(leaf_v0x >= 4.99 && leaf_v0x <= 7.01, "expected animated leaf v0.x in [5,7], got {leaf_v0x}");
        assert!((leaf_v0z - 3.0).abs() < 1e-4, "expected animated leaf v0.z=3.0, got {leaf_v0z}");

        unsafe {
            d.destroy_command_pool(pool, None);
            drop(hw_rt);
            drop(refit);
            d.destroy_pipeline_layout(layout, None);
            drop(bindless);
            drop(pt);
            for (buf, mem, _, _) in [b_blas, b_vb, b_ib] {
                d.unmap_memory(mem);
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
        }
        assert_eq!((validation.error_count(), validation.warning_count()), (0, 0));
    }
}

/// Test fixture built from `bvh.rs`'s real BVH4 BLAS/TLAS builders for Phase M7-V2 Ticket 05
/// Seam A + Seam B `BvhRefitPass` sparse **Chunk Table** vs legacy 8 MiB PT bit-exact parity tests.
#[cfg(test)]
pub(crate) struct SparseVaBvhFixture {
    pub init_blas_f32: Vec<u8>,
    pub blas_f32_leaf_off: u32,
    pub blas_f32_int_off: u32,
    pub blas_f32_parents_off: u32,
    pub blas_f32_nleaf: u32,
    pub blas_f32_nbox: u32,
    /// Deformed R32G32B32_FLOAT vertex bytes placed at `vb_offset = 0xFFF8` to straddle a 64 KiB seam.
    pub def_vb_f32: Vec<u8>,
    pub vb_f32_offset: usize,
    pub vb_f32_stride: u32,
    pub vb_f32_count: u32,
    pub ib_f32: Vec<u8>,
    pub ib_f32_count: u32,

    pub init_blas_f16: Vec<u8>,
    pub blas_f16_leaf_off: u32,
    pub blas_f16_int_off: u32,
    pub blas_f16_parents_off: u32,
    pub blas_f16_nleaf: u32,
    pub blas_f16_nbox: u32,
    /// Deformed R16G16B16A16_FLOAT vertex bytes placed at `vb_offset = 0xFFFC` to straddle a 64 KiB
    /// seam (directly exercising `pt_load_u32x2_ok` cross-64-KiB contiguous read in sparse mode).
    pub def_vb_f16: Vec<u8>,
    pub vb_f16_offset: usize,
    pub vb_f16_stride: u32,
    pub vb_f16_count: u32,

    pub init_tlas: Vec<u8>,
    pub tlas_leaf_off: u32,
    pub tlas_int_off: u32,
    pub tlas_parents_off: u32,
    pub tlas_nbox: u32,

    pub cpu_refit_blas_f32: Vec<u8>,
    pub cpu_refit_blas_f16: Vec<u8>,
}

#[cfg(test)]
pub(crate) fn build_sparse_va_bvh_refit_fixture(
    blas_f32_dst_gva: u64,
    blas_f16_dst_gva: u64,
) -> SparseVaBvhFixture {
    // 1. Multi-level R32G32B32_FLOAT BLAS (16 quads = 32 tris -> >= 2 Box32 levels) with vertex 0
    //    positioned at offset 0xFFF8 to straddle a 64 KiB page boundary across discontiguous tiles.
    const F32_STRIDE: usize = 16;
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    for gy in 0..4u32 {
        for gx in 0..6u32 {
            verts.push([gx as f32 * 1.25, gy as f32 * 1.5, ((gx + gy) & 1) as f32 * 0.5]);
        }
    }
    for gy in 0..3u16 {
        for gx in 0..5u16 {
            let v00 = gy * 6 + gx;
            let v10 = v00 + 1;
            let v01 = v00 + 6;
            let v11 = v01 + 1;
            indices.extend_from_slice(&[v00, v10, v01, v11, v01, v10]);
        }
    }
    let pack_f32_vb = |vs: &[[f32; 3]]| -> Vec<u8> {
        let mut b = vec![0u8; vs.len() * F32_STRIDE];
        for (i, v) in vs.iter().enumerate() {
            write_f32(&mut b, i * F32_STRIDE, v[0]);
            write_f32(&mut b, i * F32_STRIDE + 4, v[1]);
            write_f32(&mut b, i * F32_STRIDE + 8, v[2]);
        }
        b
    };
    let ib_f32: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    let make_f32_geom = |vs: &[[f32; 3]]| CachedGeom {
        desc: GeomDescSnapshot {
            geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            flags: 1,
            transform_3x4: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: indices.len() as u32,
            vertex_count: vs.len() as u32,
            index_buffer: 1,
            vertex_buffer: 1,
            vertex_stride: F32_STRIDE as u64,
        },
        stride: F32_STRIDE,
        ib: GpuBytes::from_vec(ib_f32.clone()),
        vb: GpuBytes::from_vec(pack_f32_vb(vs)),
        xform: None,
        meshlet: None,
        v16_quant: None,
    };
    let mut s_f32 = BvhBuildScratch::default();
    let f32_info = build_blas_into_scratch(&[make_f32_geom(&verts)], true, true, &mut s_f32);
    let init_blas_f32 = s_f32.out_buf.clone();
    assert!(f32_info.num_box32 >= 2, "multi-level BLAS expected");

    let mut def_verts = verts.clone();
    for (i, v) in def_verts.iter_mut().enumerate() {
        v[0] = v[0] * 1.6 + 11.25 + (i as f32) * 0.05;
        v[1] = v[1] * 0.9 - 6.5;
        v[2] = v[2] * 2.0 + 3.75;
    }
    let def_vb_f32 = pack_f32_vb(&def_verts);
    let mut cpu_refit_blas_f32 = init_blas_f32.clone();
    refit_blas_bytes(&mut cpu_refit_blas_f32, &[make_f32_geom(&def_verts)]).expect("cpu refit f32");

    // 2. R16G16B16A16_FLOAT (vertex_format = 10, 8B stride) BLAS with vertex 0 at offset 0xFFFC
    //    straddling the 64 KiB boundary so `pt_load_u32x2_ok` exercises cross-64-KiB sparse reads.
    let f32_to_f16 = |x: f32| -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits & 0x007F_FFFF) >> 13;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    };
    let pack_f16_vb = |pts: &[[f32; 3]]| -> Vec<u8> {
        let mut b = vec![0u8; pts.len() * 8];
        for (i, p) in pts.iter().enumerate() {
            b[i * 8..i * 8 + 2].copy_from_slice(&f32_to_f16(p[0]).to_le_bytes());
            b[i * 8 + 2..i * 8 + 4].copy_from_slice(&f32_to_f16(p[1]).to_le_bytes());
            b[i * 8 + 4..i * 8 + 6].copy_from_slice(&f32_to_f16(p[2]).to_le_bytes());
            b[i * 8 + 6..i * 8 + 8].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        }
        b
    };
    let f16_init = [[1.0f32, 2.0, 3.0], [4.0, 2.0, 3.0], [1.0, 5.0, 3.0]];
    let f16_def = [[-3.5f32, 4.0, 1.5], [2.5, 4.0, 6.0], [-1.0, 9.5, 2.0]];
    let make_f16_geom = |pts: &[[f32; 3]]| {
        CachedGeom::from_buffers(
            GeomDescSnapshot {
                geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags: 1,
                transform_3x4: 0,
                index_format: 0,
                vertex_format: 10,
                index_count: 0,
                vertex_count: pts.len() as u32,
                index_buffer: 0,
                vertex_buffer: 1,
                vertex_stride: 8,
            },
            Vec::new(),
            pack_f16_vb(pts),
            8,
            None,
            None,
        )
    };
    let mut s_f16 = BvhBuildScratch::default();
    let f16_info = build_blas_into_scratch(&[make_f16_geom(&f16_init)], true, true, &mut s_f16);
    let init_blas_f16 = s_f16.out_buf.clone();
    let def_vb_f16 = pack_f16_vb(&f16_def);
    let mut cpu_refit_blas_f16 = init_blas_f16.clone();
    refit_blas_bytes(&mut cpu_refit_blas_f16, &[make_f16_geom(&f16_def)]).expect("cpu refit f16");

    // 3. TLAS referencing both dynamic BLASes with non-identity 3x4 transforms.
    let o2w_0: [f32; 12] = [0.0, -2.0, 0.0, 50.0, 2.0, 0.0, 0.0, -30.0, 0.0, 0.0, 1.5, 10.0];
    let (w2o_t0, w2o_m0, is_t0) = invert_transform_3x4(&o2w_0).unwrap();
    let o2w_1: [f32; 12] = [1.5, 0.0, 0.0, -20.0, 0.0, 1.0, 0.0, 15.0, 0.0, 0.0, -1.0, 40.0];
    let (w2o_t1, w2o_m1, is_t1) = invert_transform_3x4(&o2w_1).unwrap();
    let insts = [
        ResolvedInstance {
            object_to_world: o2w_0,
            id_and_mask: 0xFF00_0001,
            contrib_and_flags: 0,
            blas_root_ptr: f32_info.root_ptr,
            blas_guest_va: blas_f32_dst_gva,
            w2o_translation: w2o_t0,
            w2o_matrix_3x3: w2o_m0,
            is_translation_only: is_t0,
            instance_index: 0,
            world_aabb: Aabb::from_slice(f32_info.root_aabb).transform_3x4(&o2w_0).to_slice(),
        },
        ResolvedInstance {
            object_to_world: o2w_1,
            id_and_mask: 0xFF00_0002,
            contrib_and_flags: 0,
            blas_root_ptr: f16_info.root_ptr,
            blas_guest_va: blas_f16_dst_gva,
            w2o_translation: w2o_t1,
            w2o_matrix_3x3: w2o_m1,
            is_translation_only: is_t1,
            instance_index: 1,
            world_aabb: Aabb::from_slice(f16_info.root_aabb).transform_3x4(&o2w_1).to_slice(),
        },
    ];
    let (init_tlas, tlas_info) = build_tlas_bytes(&insts);

    SparseVaBvhFixture {
        init_blas_f32,
        blas_f32_leaf_off: f32_info.leaf_off,
        blas_f32_int_off: f32_info.int_off,
        blas_f32_parents_off: f32_info.parents_off,
        blas_f32_nleaf: f32_info.num_leaves,
        blas_f32_nbox: f32_info.num_box32,
        def_vb_f32,
        vb_f32_offset: 0xFFF8,
        vb_f32_stride: F32_STRIDE as u32,
        vb_f32_count: def_verts.len() as u32,
        ib_f32,
        ib_f32_count: indices.len() as u32,
        init_blas_f16,
        blas_f16_leaf_off: f16_info.leaf_off,
        blas_f16_int_off: f16_info.int_off,
        blas_f16_parents_off: f16_info.parents_off,
        blas_f16_nleaf: f16_info.num_leaves,
        blas_f16_nbox: f16_info.num_box32,
        def_vb_f16,
        vb_f16_offset: 0xFFFC,
        vb_f16_stride: 8,
        vb_f16_count: f16_def.len() as u32,
        init_tlas,
        tlas_leaf_off: tlas_info.leaf_off,
        tlas_int_off: tlas_info.int_off,
        tlas_parents_off: tlas_info.parents_off,
        tlas_nbox: tlas_info.num_box32,
        cpu_refit_blas_f32,
        cpu_refit_blas_f16,
    }
}
