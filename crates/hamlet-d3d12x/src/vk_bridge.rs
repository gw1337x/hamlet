//! Bridge from the recorded D3D12.X command stream to the Vulkan presenter.
//!
//! * `ExecuteCommandLists` appends each list's [`RecordedCmd`]s to the current frame.
//! * `PresentX` drains the frame and, in live mode (`rt.vk` is `Some` and a window was
//!   attached with [`set_presentation_window`]), replays it through a lazily created
//!   [`VkPresenter`].
//! * `WaitFrameEventX` paces to ~60 Hz in live mode when presentation did not already block.

use crate::D3D12XRuntime;
use crate::com::{HResult, S_OK};
use crate::gpu::{SampledTexture, content_hash};
use hamlet_vk::{GraphicsState, RecordedCmd, RecordedFrame, VkPresenter};
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Cap on commands buffered for one frame (protects against a title that never presents).
pub const MAX_FRAME_CMDS: usize = 1 << 21;
/// Target cadence of `WaitFrameEventX` in live mode.
pub const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);
/// Sampled-texture bytes read for content checks per present.
pub const TEXTURE_CHECK_BUDGET_BYTES: u64 = 64 << 20;
/// Uploads per present at most of textures larger than [`SMALL_TEXTURE_BYTES`]; smaller ones
/// are bounded by the byte budget only (m6 p3c P3).
pub const TEXTURE_UPLOADS_PER_PRESENT: usize = 192;
/// Textures up to this size do not count against [`TEXTURE_UPLOADS_PER_PRESENT`].
pub const SMALL_TEXTURE_BYTES: u64 = 64 << 10;

/// Longest back-off (presents) between content checks of a texture that keeps not changing.
pub const UNCHANGED_MAX_SKIP: u32 = 60;
/// Largest texture treated as dynamic ([`crate::gpu::SampledTexture::dynamic`]): 4 MiB, the
/// size of the title's 2048x2048 A8 glyph atlas (measured, m6 p3a1 `a7` texlog).
pub const DYNAMIC_TEXTURE_MAX_BYTES: u64 = 4 << 20;
/// Longest back-off (presents) of a hot dynamic texture: 0 = checked every present (m6 p3la: 1
/// let new glyph / icon quads sample an atlas one present old, the startup flicker).
pub const DYNAMIC_MAX_SKIP: u32 = 0;
/// Back-off cap (presents) once a dynamic texture has stayed unchanged for 4+ checks.
pub const DYNAMIC_COLD_MAX_SKIP: u32 = 4;
/// Consecutive unchanged checks after which a dynamic texture demotes back to normal backoff.
pub const DYNAMIC_DEMOTE_UNCHANGED: u32 = 30;
/// Dynamic-texture bytes read for content checks per present (on top of the round-robin).
pub const DYNAMIC_CHECK_BUDGET_BYTES: u64 = 16 << 20;

/// Synchronize the process-wide `hamlet-spv` shader compiler sparse-VA mode (across main,
/// title, proactive-compile, and warm worker threads) and `GpuMemory` with the active runtime
/// `VkPageTable::is_sparse()` state. Returns the previous `hamlet_spv::sparse_va_enabled()` value.
pub fn sync_sparse_va_compiler_mode(gpu: Option<&crate::gpu::GpuMemory>, active: bool) -> bool {
    let prev = hamlet_spv::sparse_va_enabled();
    hamlet_spv::set_sparse_va_runtime_mode(Some(active));
    if let Some(g) = gpu {
        g.set_sparse_va_active(active);
    }
    prev
}

/// Resolve and synchronize runtime + compiler sparse-VA mode for a device + explicit
/// `(requested, mirror_enabled)` pair via the canonical [`hamlet_vk::VkContext::resolve_sparse_va_mode`]
/// predicate (used by runtime init and Seam A+B fallback tests; fallback warning logs at most once).
pub fn resolve_and_sync_sparse_va_mode(
    vk: &hamlet_vk::VkContext,
    gpu: Option<&crate::gpu::GpuMemory>,
    requested: bool,
    mirror_enabled: bool,
) -> bool {
    let active = vk.resolve_sparse_va_mode(requested, mirror_enabled);
    sync_sparse_va_compiler_mode(gpu, active);
    active
}

/// Snapshot into `hamlet-spv` whether the device lets compute pipelines require subgroup size
/// 32 (M7-V3 **Wave32 Narrowing** is `HAMLET_NARROW_WAVE32`, default on, ANDed with it). Call before any
/// compile or cache-key use, like [`resolve_and_sync_sparse_va_mode`]. When narrowing is
/// requested but unsupported, compute stays Wave64 and one line is logged.
pub fn sync_narrow_wave32_capability(compute_subgroup32: bool) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    hamlet_spv::set_narrow_wave32_compute_capability(Some(compute_subgroup32));
    if hamlet_spv::narrow_wave32_requested() && !compute_subgroup32 && !LOGGED.swap(true, Ordering::AcqRel) {
        eprintln!(
            "[hamlet] HAMLET_NARROW_WAVE32 is on but compute pipelines cannot require subgroup size 32 on this device: Wave32 Narrowing off (Wave64)"
        );
    }
}

struct SyncSubUs {
    ex: AtomicU64,
    ww: AtomicU64,
    t1: AtomicU64,
    coll: AtomicU64,
    t2: AtomicU64,
    pad: AtomicU64,
    wm: AtomicU64,
}

static LAST_SYNC_SUB_US: SyncSubUs = SyncSubUs {
    ex: AtomicU64::new(0),
    ww: AtomicU64::new(0),
    t1: AtomicU64::new(0),
    coll: AtomicU64::new(0),
    t2: AtomicU64::new(0),
    pad: AtomicU64::new(0),
    wm: AtomicU64::new(0),
};

/// Format the full `mirror_diag={...}` diagnostic snapshot from `VramMirrorStats` (reads only
/// in-memory stats and lock-free VEH atomics).
fn format_mirror_diag_stats(ms: &hamlet_vk::VramMirrorStats) -> String {
    let (veh_wf, veh_rf, hot_dem, io_unprot) = crate::mirror_sync::veh_coherency_stats();
    let t3 = crate::mirror_sync::tier3_diag_stats();
    format!(
        "mirror_diag={{rebar={}/{}MiB spill={}/{}MiB wm={}MiB state[hc={} vc={} gd={} ph={}] t1={}/{:.1}MiB(rb={} sp={}) t2={}/{:.1}MiB t3={}/{:.1}MiB veh[wf={} rf={} hot={} io={}] demote[pp={} c4k={}] dedup[excl={} skip={} gw_excl={}] evict={}(gdf={}) sync_ms={:.2} sub_us=[ex={} ww={} t1={} coll={} t2={} t3h={} t3a={} pad={} wm={}] t3_q=[hot={} act={} rm={} dm={}] rbw=[n={} ms={:.1}] bl=[cap={} stall={}]}}",
        (ms.rebar_live_pages * hamlet_vk::page_table::GUEST_PAGE_SIZE) >> 20,
        ms.rebar_committed_bytes >> 20,
        (ms.spill_live_pages * hamlet_vk::page_table::GUEST_PAGE_SIZE) >> 20,
        ms.spill_committed_bytes >> 20,
        ms.watermark_bytes >> 20,
        ms.owner_host_clean,
        ms.owner_vram_clean,
        ms.owner_vram_gpu_dirty,
        ms.owner_pinned_host,
        ms.tier1_upload_slices,
        ms.tier1_upload_bytes as f64 / (1024.0 * 1024.0),
        ms.tier1_upload_rebar_slices,
        ms.tier1_upload_spill_slices,
        ms.tier2_upload_pages,
        ms.tier2_upload_bytes as f64 / (1024.0 * 1024.0),
        ms.tier3_upload_pages,
        ms.tier3_upload_bytes as f64 / (1024.0 * 1024.0),
        veh_wf,
        veh_rf,
        hot_dem,
        io_unprot,
        ms.ping_pong_demotions,
        ms.collision_4k_demotions,
        ms.image_excluded_pages,
        ms.image_dedup_skips,
        ms.gpu_write_excluded_pages,
        ms.lru_evictions,
        ms.lru_gpu_dirty_flushes,
        ms.last_sync_cpu_us as f64 / 1000.0,
        LAST_SYNC_SUB_US.ex.load(Ordering::Relaxed),
        LAST_SYNC_SUB_US.ww.load(Ordering::Relaxed),
        LAST_SYNC_SUB_US.t1.load(Ordering::Relaxed),
        LAST_SYNC_SUB_US.coll.load(Ordering::Relaxed),
        LAST_SYNC_SUB_US.t2.load(Ordering::Relaxed),
        t3.hot_us,
        t3.act_us,
        LAST_SYNC_SUB_US.pad.load(Ordering::Relaxed),
        LAST_SYNC_SUB_US.wm.load(Ordering::Relaxed),
        t3.hot_live,
        t3.act_live,
        t3.rearm_cnt,
        t3.demote_cnt,
        ms.sync_submit_readbacks,
        ms.sync_readback_wait_us as f64 / 1000.0,
        ms.baseline_captures,
        ms.baseline_ring_stalls,
    )
}

/// Format the full `mirror_diag={...}` diagnostic snapshot for periodic `mem-stats` and
/// `VK_ERROR_DEVICE_LOST` / `present failed` failure logs (reads only in-memory stats/atomics).
fn format_mirror_diag(p: &VkPresenter) -> String {
    format_mirror_diag_stats(&p.vram_mirror().stats())
}

/// Best-effort lock-safe `mirror_diag={...}` and `SparseVaTotals` lines printed from the fatal
/// VEH crash handler. Uses `try_lock` / `try_read` throughout so it can never deadlock if a crash
/// occurred while holding a presenter or mirror lock.
pub fn log_mirror_diag_on_crash() {
    let Some(rt) = crate::global_runtime_opt() else {
        return;
    };
    match rt.presentation.vram_mirror.try_lock() {
        Ok(guard) => {
            if let Some(ref mirror) = *guard {
                match mirror.try_stats() {
                    Some(ms) => eprintln!("[Hamlet Boot] {}", format_mirror_diag_stats(&ms)),
                    None => eprintln!("[Hamlet Boot] mirror_diag=<vram_mirror inner rwlock contended>"),
                }
            }
        }
        Err(_) => {
            eprintln!("[Hamlet Boot] mirror_diag=<vram_mirror mutex contended>");
        }
    }
    if let Ok(st) = rt.presentation.state.try_lock()
        && let Some(ref p) = st.presenter
    {
        eprintln!("[Hamlet Boot] {}", p.try_sparse_va_stats().format_totals());
    }
}
/// Bytes per present of "hot" dynamic textures ([`dynamic_hot`]), checked ahead of and
/// outside [`DYNAMIC_CHECK_BUDGET_BYTES`] so an atlas in use is never starved by the others.
pub const DYNAMIC_HOT_BUDGET_BYTES: u64 = 48 << 20;

/// Advance `unchanged` / `dynamic` on an unchanged texture check and return the new `skip` count.
pub(crate) fn advance_unchanged_skip(dynamic: &mut bool, unchanged: &mut u32) -> u32 {
    *unchanged = unchanged.saturating_add(1);
    if *dynamic && *unchanged >= DYNAMIC_DEMOTE_UNCHANGED {
        *dynamic = false;
    }
    let cap = if !*dynamic {
        UNCHANGED_MAX_SKIP
    } else if *unchanged < 4 {
        DYNAMIC_MAX_SKIP
    } else {
        DYNAMIC_COLD_MAX_SKIP
    };
    (1u32 << (*unchanged).min(16)).min(cap)
}

/// Exponentially back off consecutive non-paged `Unreadable` texture checks (`6 -> 12 -> 24 -> 60`)
/// instead of retrying every 6 presents forever.
pub(crate) fn advance_unreadable_skip(streak: &mut u8) -> u32 {
    let skip = match *streak {
        0 => 6,
        1 => 12,
        2 => 24,
        _ => UNCHANGED_MAX_SKIP,
    };
    *streak = streak.saturating_add(1);
    skip
}

/// A dynamic texture uploaded within its last 4 checks (an atlas the title is filling now).
pub(crate) fn dynamic_hot(t: &SampledTexture) -> bool {
    t.dynamic && t.uploads > 0 && t.unchanged < 4
}
/// Default pre-3D (loading) per-present texture upload byte budget; the first upload of a
/// present always goes, whatever its size.
pub const DEFAULT_UPLOAD_BUDGET_BYTES: u64 = 64 << 20;
/// Default active-3D per-present texture upload byte budget (`HAMLET_TEX_UPLOAD_BUDGET_MIB`,
/// legacy alias `HAMLET_TEX_UPLOAD_BUDGET_MB`), sized for the parallel detile worker pool so
/// scene-cut texture bursts drain rapidly without starving UI or character textures.
pub const DEFAULT_3D_UPLOAD_BUDGET_BYTES: u64 = 64 << 20;
/// Minimum texture count and total planned byte threshold required to wake the texture worker
/// pool, keeping small batches inline to avoid condvar wake overhead.
pub const PARALLEL_TEX_MIN_COUNT: usize = 4;
pub const PARALLEL_TEX_MIN_BYTES: u64 = 256 << 10;

pub(crate) fn resolve_upload_budget_bytes(in_3d: bool, env_mib: Option<u64>, env_mb: Option<u64>) -> u64 {
    if let Some(m) = env_mib.or(env_mb) {
        return m << 20;
    }
    if in_3d { DEFAULT_3D_UPLOAD_BUDGET_BYTES } else { DEFAULT_UPLOAD_BUDGET_BYTES }
}

fn upload_budget_override_mib() -> Option<u64> {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("HAMLET_TEX_UPLOAD_BUDGET_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .or_else(|| std::env::var("HAMLET_TEX_UPLOAD_BUDGET_MB").ok().and_then(|v| v.parse::<u64>().ok()))
    })
}

fn upload_budget_bytes(in_3d: bool) -> u64 {
    resolve_upload_budget_bytes(in_3d, upload_budget_override_mib(), None)
}

pub(crate) fn should_parallelize_tex(count: usize, total_bytes: u64, workers: usize) -> bool {
    workers > 1 && count >= PARALLEL_TEX_MIN_COUNT && total_bytes >= PARALLEL_TEX_MIN_BYTES
}

fn tex_worker_count() -> usize {
    static WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .saturating_sub(2)
            .clamp(1, 8)
    })
}

fn dump_tiled_dir() -> Option<&'static std::path::Path> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("HAMLET_DUMP_TILED").map(std::path::PathBuf::from)).as_deref()
}

fn us(t: Instant) -> u64 {
    t.elapsed().as_micros() as u64
}

/// Per-frame CPU work timers between presents (only accumulated when `HAMLET_PRESENT_TIMING=1`).
#[derive(Default)]
pub(crate) struct GapProf {
    pub exec_total_us: AtomicU64,
    pub exec_bvh_us: AtomicU64,
    pub exec_copy_us: AtomicU64,
    pub page_map_us: AtomicU64,
    pub placed_srv_us: AtomicU64,
}

impl GapProf {
    fn take(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.exec_total_us.swap(0, Ordering::Relaxed),
            self.exec_bvh_us.swap(0, Ordering::Relaxed),
            self.exec_copy_us.swap(0, Ordering::Relaxed),
            self.page_map_us.swap(0, Ordering::Relaxed),
            self.placed_srv_us.swap(0, Ordering::Relaxed),
        )
    }
}

/// One `PresentX`'s phase times (µs) and texture work.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PhaseSample {
    /// Time from the end of the previous `PresentX` to the start of this one.
    pub gap_us: u64,
    pub total_us: u64,
    pub lock_wait_us: u64,
    pub exec_total_us: u64,
    pub exec_bvh_us: u64,
    pub exec_copy_us: u64,
    pub page_map_us: u64,
    pub placed_srv_us: u64,
    pub sync_mem_us: u64,
    pub targets_us: u64,
    pub textures_us: u64,
    pub tex_read_us: u64,
    pub tex_hash_us: u64,
    pub tex_pack_us: u64,
    pub tex_upload_us: u64,
    pub tex_checked: u64,
    pub tex_read_bytes: u64,
    pub tex_uploads: u64,
    pub tex_upload_bytes: u64,
    pub tex_deferred: u64,
    pub present_frame_us: u64,
    pub draws: u64,
    pub vk: hamlet_vk::swapchain::FramePhases,
}

/// `HAMLET_PRESENT_TIMING=1`: log every present slower than `HAMLET_PRESENT_TIMING_MS`
/// (default 50) with its phase breakdown, and a p50/p95/max summary every 300 presents.
#[derive(Default)]
pub(crate) struct PresentTiming {
    window: Vec<PhaseSample>,
    slow_logged: u64,
    last_end: Option<Instant>,
}

/// Process memory census thread (m6 p3h): every 10 s one `mem-census` line with O(1) working
/// set, private bytes, and system commit (with `HAMLET_PRESENT_TIMING`). Deep `VirtualQuery`
/// region walks and `HeapSummary()` (which acquires the global NT heap lock for 250–300 ms on
/// multi-GiB default heaps) are strictly opt-in via `HAMLET_MEM_CENSUS_DEEP=1`.
fn start_mem_census() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if timing_config().is_none() {
        return;
    }
    let deep = std::env::var("HAMLET_MEM_CENSUS_DEEP").is_ok_and(|v| v == "1");
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("hamlet-mem-census".into()).spawn(move || {
            loop {
                let t = Instant::now();
                let (p, c, n) = crate::sys::memory_census(deep);
                let (sys_commit, sys_limit, sys_avail) = crate::sys::system_commit_mib();
                let cpu_views_mib = crate::sys::xmem_cpu_view_bytes() >> 20;
                let m = |b: u64| b >> 20;
                let title_mapped_mib = m(c[1]).saturating_sub(cpu_views_mib);
                eprintln!(
                    "[hamlet-d3d12x] mem-census t={:.1} rust_heap_mib={} ws_mib={} peak_ws_mib={} private_mib={} sys_commit_mib={sys_commit}/{sys_limit} phys_avail_mib={sys_avail} va_mapped_mib(private, title_mapped, xmem_cpu_view, image)=({}, {title_mapped_mib}, {cpu_views_mib}, {}) regions={n} walk_ms={}",
                    crate::services::diag_clock(),
                    m(crate::sys::RUST_HEAP_BYTES.load(Ordering::Relaxed)),
                    m(p[0]),
                    m(p[1]),
                    m(p[2]),
                    m(c[0]),
                    m(c[2]),
                    t.elapsed().as_millis()
                );
                // Deep opt-in only: 155k-region VirtualQuery + HeapSummary() (blocks RtlLockHeap).
                if deep && (crate::services::diag_clock() as u64) % 30 < 10 {
                    let top = crate::sys::largest_private_allocations(16);
                    let line: Vec<String> = top.iter().map(|(b, s, r, p)| format!("{b:#x}:{}MiB/{r}r/p{p:#x}", s >> 20)).collect();
                    eprintln!("[hamlet-d3d12x] mem-top t={:.1} {}", crate::services::diag_clock(), line.join(" "));
                    let heaps = crate::sys::heap_summaries();
                    let all: u64 = heaps.iter().map(|h| h.2).sum();
                    let line: Vec<String> = heaps.iter().take(8).map(|(h, a, c, d)| format!("{h:#x}{}:{}/{}MiB", if *d { "(default)" } else { "" }, a >> 20, c >> 20)).collect();
                    eprintln!("[hamlet-d3d12x] mem-heaps t={:.1} heaps={} committed_mib={} top(allocated/committed)=[{}]", crate::services::diag_clock(), heaps.len(), all >> 20, line.join(" "));
                }
                std::thread::sleep(Duration::from_secs(10));
            }
        });
    });
}

pub(crate) fn timing_enabled() -> bool {
    timing_config().is_some()
}

fn timing_config() -> Option<u64> {
    static C: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("HAMLET_PRESENT_TIMING").ok().filter(|v| v != "0").map(|_| {
            std::env::var("HAMLET_PRESENT_TIMING_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(50)
        })
    })
}

fn phase_line(s: &PhaseSample) -> String {
    let v = &s.vk;
    format!(
        "gap={:.1}ms gap_cpu[exec={:.1} bvh={:.1} copy={:.1} pmap={:.1} psrv={:.1}] total={:.1}ms lock={:.1} sync_mem={:.1} targets={:.1} tex={:.1} [read={:.1} hash={:.1} pack={:.1} upload={:.1}; checked={} read={}KiB uploads={} {}KiB deferred={}] present_frame={:.1} [fence={:.1} desc_wait={:.1} prepare={:.1} acquire={:.1} sparse={:.1} record={:.1} (pipelines {} in {:.1} worker-ms, wait={:.1} miss={} in_flight={}, dispatches {} in {:.1} transitions {}, copies {} {}KiB) submit={:.1} present={:.1}] draws={}",
        s.gap_us as f64 / 1e3,
        s.exec_total_us as f64 / 1e3,
        s.exec_bvh_us as f64 / 1e3,
        s.exec_copy_us as f64 / 1e3,
        s.page_map_us as f64 / 1e3,
        s.placed_srv_us as f64 / 1e3,
        s.total_us as f64 / 1e3,
        s.lock_wait_us as f64 / 1e3,
        s.sync_mem_us as f64 / 1e3,
        s.targets_us as f64 / 1e3,
        s.textures_us as f64 / 1e3,
        s.tex_read_us as f64 / 1e3,
        s.tex_hash_us as f64 / 1e3,
        s.tex_pack_us as f64 / 1e3,
        s.tex_upload_us as f64 / 1e3,
        s.tex_checked,
        s.tex_read_bytes >> 10,
        s.tex_uploads,
        s.tex_upload_bytes >> 10,
        s.tex_deferred,
        s.present_frame_us as f64 / 1e3,
        v.fence_wait_us as f64 / 1e3,
        v.descriptor_wait_us as f64 / 1e3,
        v.prepare_us as f64 / 1e3,
        v.acquire_us as f64 / 1e3,
        v.sparse_us as f64 / 1e3,
        v.record_us as f64 / 1e3,
        v.pipelines_built,
        v.pipeline_build_us as f64 / 1e3,
        v.pipeline_wait_us as f64 / 1e3,
        v.pipeline_misses,
        v.pipelines_in_flight,
        v.dispatches,
        v.dispatch_us as f64 / 1e3,
        v.storage_transitions,
        v.upload_copies,
        v.upload_bytes >> 10,
        v.submit_us as f64 / 1e3,
        v.present_us as f64 / 1e3,
        s.draws,
    )
}

static WINDOW_HINSTANCE: AtomicUsize = AtomicUsize::new(0);
/// `PresentX` calls of every runtime (frame anchors of the scripted input).
static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);

/// `PresentX` calls so far (process-wide).
pub fn present_count() -> u64 {
    PRESENT_COUNT.load(Ordering::Relaxed)
}

/// Thread that made the last `PresentX` call (0 = none yet), for the stall sampler.
static PRESENT_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn present_thread_id() -> u32 {
    PRESENT_TID.load(Ordering::Relaxed)
}

unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentThread() -> *mut c_void;
    fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
}
static WINDOW_HWND: AtomicUsize = AtomicUsize::new(0);

/// Exit code used when `HAMLET_EXIT_ON_DEVICE_LOST=1` terminates immediately after
/// `VK_ERROR_DEVICE_LOST` diagnostics have been printed.
pub const DEVICE_LOST_EXIT_CODE: i32 = 77;

/// Parse `HAMLET_EXIT_ON_DEVICE_LOST`: enabled only for `"1"`, `"true"`, or `"yes"`
/// (trimmed, ASCII case-insensitive); default OFF.
pub fn parse_exit_on_device_lost(val: Option<&str>) -> bool {
    val.map(str::trim)
        .is_some_and(|s| s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes"))
}

/// Whether `HAMLET_EXIT_ON_DEVICE_LOST=1` is set (fail-fast exit on `VK_ERROR_DEVICE_LOST`).
pub fn exit_on_device_lost_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_exit_on_device_lost(std::env::var("HAMLET_EXIT_ON_DEVICE_LOST").ok().as_deref()))
}

/// Whether registered pipelines are queued ahead of their first use (m6 p3g).
/// `HAMLET_PREBUILD=0` restores build-at-first-use.
fn prebuild_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_PREBUILD").is_ok_and(|v| v == "0"))
}

/// Queued builds wait while the validation layer is on and a scripted setup input is still
/// running. Measured in runs `g1` / `g4` (validation on, builds queued from boot): while the
/// workers created the shader modules (the layer took up to 3.3 s per large module, 515 s in
/// all) the present thread had frames of 1.0 to 2.8 s, the title reached frame 465 after 25 s
/// instead of 8 s, and the time-based setup script ran out of step with the screens, so the
/// run never left them. Without the layer the same queue costs nothing visible (`r2`..`r4`).
fn prebuild_held() -> bool {
    hamlet_vk::validation_enabled() && crate::input::auto_script_pending()
}

/// Whether unseen PSOs are proactively translated from RDNA to SPIR-V on low-priority
/// background workers at PSO creation time (`HAMLET_PROACTIVE_COMPILE=1` opts in; default OFF
/// because the title creates 3,000+ unused boot PSOs including 47 s megashaders that starve live
/// pipeline builds and inflate heap usage).
pub(crate) fn proactive_compile_enabled() -> bool {
    if cfg!(test) {
        return false;
    }
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_PROACTIVE_COMPILE").is_ok_and(|v| v == "1"))
}

const PROACTIVE_LOAD_WORKERS: usize = 4;
const PROACTIVE_3D_MAX_WORKERS: usize = 2;
const PROACTIVE_WORKER_STACK_BYTES: usize = 8 << 20;
const PROACTIVE_GRAPHICS_QUEUE_CAP: usize = 4096;

#[derive(Default)]
struct ProactiveQueue {
    /// Priority 0: unseen compute PSOs (always compiled ahead of graphics so they never block
    /// on `wait_pipeline_blocking` at first dispatch).
    compute: VecDeque<usize>,
    /// Priority 1: unique unseen graphics / mesh PSOs (deduplicated by shader-pair key).
    graphics: VecDeque<usize>,
    seen_graphics: HashSet<(u64, u64, u64)>,
    running: usize,
    stop: bool,
}

impl ProactiveQueue {
    fn pop_next(&mut self, in_3d: bool) -> Option<(usize, bool)> {
        let cap = if in_3d { PROACTIVE_3D_MAX_WORKERS } else { PROACTIVE_LOAD_WORKERS };
        if self.running >= cap {
            return None;
        }
        if let Some(pso) = self.compute.pop_front() {
            self.running += 1;
            return Some((pso, true));
        }
        if let Some(pso) = self.graphics.pop_front() {
            self.running += 1;
            return Some((pso, false));
        }
        None
    }
}

/// Low-priority background RDNA -> SPIR-V precompiler for unseen PSOs created at level load.
/// Joined and drained in [`D3D12XRuntime::shutdown_presentation`] before the runtime drops.
pub(crate) struct ProactiveCompiler {
    inner: Arc<(Mutex<ProactiveQueue>, Condvar)>,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    in_3d: Arc<AtomicBool>,
}

impl Default for ProactiveCompiler {
    fn default() -> Self {
        Self {
            inner: Arc::default(),
            workers: Mutex::new(Vec::new()),
            in_3d: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl ProactiveCompiler {
    fn ensure_workers(&self, rt_addr: usize) {
        let mut ws = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        if !ws.is_empty() {
            return;
        }
        for i in 0..PROACTIVE_LOAD_WORKERS {
            let inner = Arc::clone(&self.inner);
            let in_3d = Arc::clone(&self.in_3d);
            if let Ok(h) = std::thread::Builder::new()
                .name(format!("hamlet-pso-pre-{i}"))
                .stack_size(PROACTIVE_WORKER_STACK_BYTES)
                .spawn(move || proactive_worker(rt_addr, inner, in_3d))
            {
                ws.push(h);
            }
        }
    }

    pub(crate) fn enqueue_compute(&self, rt: &D3D12XRuntime, pso: *mut c_void) {
        let mut q = self.inner.0.lock().unwrap_or_else(|p| p.into_inner());
        if q.stop {
            return;
        }
        unsafe { crate::proxy::com_add_ref(pso) };
        q.compute.push_back(pso as usize);
        drop(q);
        self.ensure_workers(rt as *const D3D12XRuntime as usize);
        self.inner.1.notify_one();
    }

    pub(crate) fn enqueue_graphics(&self, rt: &D3D12XRuntime, pso: *mut c_void, dedup_key: (u64, u64, u64)) {
        let mut q = self.inner.0.lock().unwrap_or_else(|p| p.into_inner());
        if q.stop || q.graphics.len() >= PROACTIVE_GRAPHICS_QUEUE_CAP || !q.seen_graphics.insert(dedup_key) {
            return;
        }
        unsafe { crate::proxy::com_add_ref(pso) };
        q.graphics.push_back(pso as usize);
        drop(q);
        self.ensure_workers(rt as *const D3D12XRuntime as usize);
        self.inner.1.notify_one();
    }

    pub(crate) fn mark_3d_active(&self) {
        self.in_3d.store(true, Ordering::Release);
    }

    pub(crate) fn is_3d_active(&self) -> bool {
        self.in_3d.load(Ordering::Acquire)
    }

    pub(crate) fn shutdown(&self) {
        let dropped: Vec<usize> = {
            let mut q = self.inner.0.lock().unwrap_or_else(|p| p.into_inner());
            q.stop = true;
            let q = &mut *q;
            q.compute.drain(..).chain(q.graphics.drain(..)).collect()
        };
        self.inner.1.notify_all();
        let handles: Vec<_> = std::mem::take(&mut *self.workers.lock().unwrap_or_else(|p| p.into_inner()));
        for h in handles {
            let _ = h.join();
        }
        for pso in dropped {
            unsafe { crate::proxy::com_release(pso as *mut c_void) };
        }
    }
}

impl Drop for ProactiveCompiler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn proactive_worker(rt_addr: usize, inner: Arc<(Mutex<ProactiveQueue>, Condvar)>, in_3d: Arc<AtomicBool>) {
    unsafe {
        SetThreadPriority(GetCurrentThread(), -1); // THREAD_PRIORITY_BELOW_NORMAL
    }
    let (m, cv) = &*inner;
    loop {
        let (pso, is_compute) = {
            let mut q = m.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if q.stop {
                    return;
                }
                if let Some(job) = q.pop_next(in_3d.load(Ordering::Acquire)) {
                    break job;
                }
                q = cv.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        };
        // SAFETY: `ProactiveCompiler::shutdown` joins every worker before `D3D12XRuntime` drops.
        let rt = unsafe { &*(rt_addr as *const D3D12XRuntime) };
        if is_compute {
            let _ = rt.ensure_native_compute(pso);
        } else {
            let _ = rt.ensure_native_pso(pso);
        }
        unsafe { crate::proxy::com_release(pso as *mut c_void) };
        {
            let mut q = m.lock().unwrap_or_else(|p| p.into_inner());
            q.running -= 1;
            if !q.compute.is_empty() || !q.graphics.is_empty() {
                cv.notify_one();
            }
        }
    }
}

struct SubmitGuard<'a>(&'a AtomicUsize);

impl Drop for SubmitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Record the title's top-level window; the presenter attaches to it on the next `PresentX`.
pub fn set_presentation_window(hinstance: *mut c_void, hwnd: *mut c_void) {
    WINDOW_HINSTANCE.store(hinstance as usize, Ordering::Release);
    WINDOW_HWND.store(hwnd as usize, Ordering::Release);
}

/// The window last passed to [`set_presentation_window`], if any.
pub fn presentation_window() -> Option<(*mut c_void, *mut c_void)> {
    let hwnd = WINDOW_HWND.load(Ordering::Acquire);
    (hwnd != 0).then(|| (WINDOW_HINSTANCE.load(Ordering::Acquire) as *mut c_void, hwnd as *mut c_void))
}

/// A registered PSO whose builds wait: `Some(passes)` for a graphics / mesh program, `None`
/// for a compute program.
type DeferredBuild = (usize, Option<Vec<crate::recipes::Variant>>);

/// A compiled graphics / mesh program waiting for the presenter. The modules are shared with
/// the compile cache (m6 p3g: every registration used to copy them).
struct PendingProgram {
    pso: usize,
    vs: Arc<Vec<u32>>,
    fs: Arc<Vec<u32>>,
    state: GraphicsState,
    first: hamlet_vk::FirstStage,
    /// Recorded passes of the program: their pipelines are queued at registration.
    variants: Vec<crate::recipes::Variant>,
    /// On-disk SPIR-V cache key for lazy reload after dropping resident SPIR-V `Arc`s.
    disk_key: Option<crate::spirv_disk::Key>,
    /// Sparse VA mode the modules were compiled with (`None` = direct test-registered SPIR-V).
    compiled_sparse_va: Option<bool>,
}

/// A compiled compute program waiting for the presenter.
struct PendingCompute {
    pso: usize,
    spirv: Arc<Vec<u32>>,
    local_x: u32,
    /// `requiredSubgroupSize` of the compute stage (from the compiled artifact).
    wave: u32,
    disk_key: Option<crate::spirv_disk::Key>,
    /// Sparse VA mode `spirv` was compiled with (`None` = direct test-registered SPIR-V).
    compiled_sparse_va: Option<bool>,
}

enum StoredCompute {
    Strong(Arc<Vec<u32>>),
    Weak {
        weak: std::sync::Weak<Vec<u32>>,
        disk_key: crate::spirv_disk::Key,
        pack_id: u64,
    },
}

impl StoredCompute {
    fn from_arc(arc: &Arc<Vec<u32>>, disk_key: Option<crate::spirv_disk::Key>, pack_id: u64) -> Self {
        if let Some(dk) = disk_key
            && crate::spirv_disk::is_readable_for_compiler_id(pack_id)
        {
            Self::Weak { weak: Arc::downgrade(arc), disk_key: dk, pack_id }
        } else {
            Self::Strong(Arc::clone(arc))
        }
    }

    fn reload(&self) -> Option<Arc<Vec<u32>>> {
        match self {
            Self::Strong(a) => Some(Arc::clone(a)),
            Self::Weak { weak, disk_key, pack_id } => weak.upgrade().or_else(|| {
                let rec = crate::spirv_disk::lookup_for_compiler_id(*pack_id, disk_key)?.ok()?;
                rec.into_compute().ok().map(|c| Arc::new(c.spirv))
            }),
        }
    }
}

/// Presenter state (the presenter is not re-entrant; `PresentX` holds this across VSync).
#[derive(Default)]
struct PresentState {
    presenter: Option<VkPresenter>,
    /// Set after a presenter creation or present failure; live presentation then stays off.
    failed: Option<String>,
    attached_hwnd: usize,
    /// Graphics and NGG (`MeshEXT` + optional fragment) programs waiting for the next present.
    pending_compiled: Vec<PendingProgram>,
    /// Compute programs waiting for the next present.
    pending_compute: Vec<PendingCompute>,
    /// Compute pipelines ever registered (re-sent to a re-created presenter; disk-reloadable when weak).
    registered_compute: Vec<(usize, StoredCompute, u32, u32, Option<bool>)>,
    /// Registered pipelines whose queued build is held back ([`prebuild_held`]).
    deferred_prebuild: Vec<DeferredBuild>,
    storage_failures_logged: u32,
}

/// Per-runtime presentation bookkeeping. The frame being recorded has its own lock so
/// `ExecuteCommandLists` on other threads never waits behind a VSync-blocked present.
#[derive(Default)]
pub(crate) struct Presentation {
    state: Mutex<PresentState>,
    pub(crate) frame: Mutex<RecordedFrame>,
    /// Number of `PresentX` calls between `take_open()` and `frame_submitted()`; prevents
    /// `queue_signal_fast` from attaching to the previous serial while a present is mid-flight.
    submitting: AtomicUsize,
    pacer: Mutex<Option<Instant>>,
    present_calls: AtomicU64,
    /// Background RDNA -> SPIR-V precompiler for unseen PSOs created during level load.
    pub(crate) proactive: ProactiveCompiler,
    /// Volume (3D UAV) images the presenter could not create.
    volume_failures: AtomicU64,
    presented_frames: AtomicU64,
    skipped_frames: AtomicU64,
    recorded_draws: AtomicU64,
    gpu_draws: AtomicU64,
    compiled_draws: AtomicU64,
    dropped_cmds: AtomicU64,
    /// Window used instead of the process-wide one (tests run several runtimes at once).
    window_override: Mutex<Option<(usize, usize)>>,
    texture_failures_logged: AtomicU64,
    /// Queue signals held until the GPU finishes their frame (see [`crate::signals`]).
    pub(crate) signals: crate::signals::DeferredSignals,
    /// `HAMLET_PRESENT_TIMING` phase timers.
    pub(crate) timing: Mutex<PresentTiming>,
    /// Per-frame CPU work timers accumulated between presents (`HAMLET_PRESENT_TIMING=1`).
    pub(crate) gap_prof: GapProf,
    /// Title samplers (`CreateSampler*`), created by the presenter at the next present.
    pub(crate) samplers: Mutex<crate::device::SamplerTable>,
    /// Fence value addresses handed out by `GetGpuAddressX`: address -> fence proxy.
    pub(crate) fence_addrs: Mutex<HashMap<u64, usize>>,
    flusher_set: std::sync::atomic::AtomicBool,
    /// `CopyBufferRegion` / `CopyResource` queued for the GPU, and copied by the CPU at
    /// `ExecuteCommandLists` (headless, or into a tracked sampled texture) (m6 p3c P2).
    pub(crate) gpu_copies_queued: AtomicU64,
    pub(crate) cpu_copies_at_execute: AtomicU64,
    /// Dirty textures deferred by the per-present upload cap and marked dirty again (P3).
    tex_redirtied: AtomicU64,
    /// Rolling EMA (µs) of per-present texture sync (`tex_read_us + tex_pack_us + tex_upload_us`)
    /// used to gate adaptive driving upload cap scaling.
    tex_sync_ema_us: AtomicU64,
    /// Pipelines not registered because their module uses ray queries and no TLAS is bound.
    ray_query_skipped: AtomicU64,
    /// Flush-submits that could not be made (the open entries then retire by age).
    flush_failures: AtomicU64,
    /// Draws suppressed because `(pso_sample_mask & dynamic_sample_mask) == 0` (m6 p3m14a/p3m14b Z6).
    pub(crate) sample_mask_suppressed_draws: AtomicU64,
    /// Unified physical-page-keyed ReBAR VRAM mirror and Spill Slab pool (owned by presenter).
    pub(crate) vram_mirror: Mutex<Option<Arc<hamlet_vk::VramMirrorPool>>>,
    /// Newly-mirrored `(guest_page, vram_bda)` entries queued by `bvh::write_gpu_bytes` to be
    /// submitted in stream order as `RecordedCmd::UpdatePageTableEntries`.
    pub(crate) bvh_pt_updates: Mutex<Vec<(u32, u64)>>,
    /// Per-queue `Wait{32,64}BitValueX` / `Write*BottomOfPipeX` cross-queue segment scheduler.
    pub(crate) wait64_sched: Mutex<crate::cmd::Wait64Scheduler>,
    /// Number of ReBAR buffer slabs last registered on the active presenter (steady-state O(1) check).
    last_rebar_slab_count: AtomicUsize,
    /// Currently excluded `(seg_va, seg_len)` pool segments per paged texture key so
    /// `mark_image_excluded_range` / `unmark_image_excluded_range` stay balanced with zero leaks.
    paged_tex_image_excludes: Mutex<HashMap<u64, Vec<(u64, u64)>>>,
}

/// Hard cap on total texture uploads (including small textures) per present so loading-screen
/// bursts cannot cram 2,000+ `VkImage` allocations & barriers into one WDDM queue submission.
pub const MAX_TOTAL_UPLOADS_PER_PRESENT: usize = 512;
/// Dirty-queue depth above which adaptive driving upload caps may engage.
pub const ADAPTIVE_DIRTY_THRESHOLD: usize = 512;
/// Rolling texture-sync EMA ceiling (µs) required for adaptive upload cap scaling (12 ms).
pub const ADAPTIVE_EMA_LIMIT_US: u64 = 12_000;
/// Adaptive total upload cap per present during fast streaming bursts.
pub const ADAPTIVE_MAX_TOTAL_UPLOADS: usize = 1024;
/// Adaptive large-texture upload cap per present during fast streaming bursts.
pub const ADAPTIVE_MAX_LARGE_UPLOADS: usize = 384;
/// Adaptive per-present byte budget ceiling when no explicit env override is set (96 MiB).
pub const ADAPTIVE_MAX_BUDGET_BYTES: u64 = 96 << 20;
/// `DEVICE_LOCAL` VRAM usage percentage at or above which adaptive cap scaling stays off.
const ADAPTIVE_VRAM_PRESSURE_PCT: u64 = 80;

/// Effective per-present texture upload caps (default or adaptively scaled for streaming bursts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UploadCaps {
    pub budget: u64,
    pub max_total: usize,
    pub max_large: usize,
}

/// Resolve per-present upload caps: scales up to `1024 / 384 / min(1.5x, 96 MiB)` (preserving any
/// explicit `HAMLET_TEX_UPLOAD_BUDGET_MIB` override) only when the dirty backlog exceeds 512,
/// texture sync EMA is under 12 ms, and `DEVICE_LOCAL` VRAM is below 80% of budget.
pub(crate) fn resolve_upload_caps(
    base_budget: u64,
    has_budget_override: bool,
    dirty_len: usize,
    ema_us: u64,
    under_vram_pressure: bool,
) -> UploadCaps {
    if dirty_len > ADAPTIVE_DIRTY_THRESHOLD && ema_us < ADAPTIVE_EMA_LIMIT_US && !under_vram_pressure {
        let budget = if has_budget_override {
            base_budget
        } else {
            base_budget.saturating_mul(3).saturating_div(2).min(ADAPTIVE_MAX_BUDGET_BYTES)
        };
        UploadCaps {
            budget,
            max_total: ADAPTIVE_MAX_TOTAL_UPLOADS,
            max_large: ADAPTIVE_MAX_LARGE_UPLOADS,
        }
    } else {
        UploadCaps {
            budget: base_budget,
            max_total: MAX_TOTAL_UPLOADS_PER_PRESENT,
            max_large: TEXTURE_UPLOADS_PER_PRESENT,
        }
    }
}

/// Update the rolling exponential moving average (µs) of per-present texture sync work (alpha = 0.25).
pub(crate) fn update_tex_sync_ema(ema: &AtomicU64, sample_us: u64) -> u64 {
    let mut updated = sample_us;
    let _ = ema.try_update(Ordering::Relaxed, Ordering::Relaxed, |prev| {
        let next = if prev == 0 {
            sample_us
        } else {
            prev.saturating_mul(3).saturating_add(sample_us) / 4
        };
        updated = next;
        Some(next)
    });
    updated
}

/// `true` when any `DEVICE_LOCAL` Vulkan memory heap is at or above 80% of its WDDM budget.
fn under_vram_pressure(vk: &hamlet_vk::VkContext) -> bool {
    vk.query_memory_budget().iter().any(|&(usage, budget, flags)| {
        flags.contains(hamlet_vk::ash::vk::MemoryHeapFlags::DEVICE_LOCAL)
            && budget > 0
            && usage.saturating_mul(100) >= budget.saturating_mul(ADAPTIVE_VRAM_PRESSURE_PCT)
    })
}

/// Priority tier for draining `s.dirty`:
/// * `0`: never uploaded and not failed (fixes missing white world textures first)
/// * `1`: paged streaming upgrade (`t.pages && t.uploads > 0`)
/// * `2`: everything else (`!t.pages && t.uploads > 0`, or failed retries)
#[inline]
pub(crate) fn dirty_priority_tier(t: &SampledTexture) -> u8 {
    if t.uploads == 0 && !t.failed {
        0
    } else if t.pages && t.uploads > 0 {
        1
    } else {
        2
    }
}

/// Sort `dirty` in-place by priority tier ascending, then `last_touch` descending, dropping keys
/// no longer present in `by_key`. Runs in O(N log N) only when `dirty.len() > 1`.
pub(crate) fn sort_dirty_keys(dirty: &mut Vec<u64>, by_key: &HashMap<u64, SampledTexture>) {
    if dirty.len() <= 1 {
        return;
    }
    let mut scored: Vec<(u8, u64, u64)> = Vec::with_capacity(dirty.len());
    for &key in dirty.iter() {
        if let Some(t) = by_key.get(&key) {
            scored.push((dirty_priority_tier(t), t.last_touch, key));
        }
    }
    scored.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
    dirty.clear();
    dirty.extend(scored.into_iter().map(|(_, _, k)| k));
}

/// Drain pure page unmaps before Step 1 (`s.dirty`):
/// * Fully unmapped paged textures (`!texsrc.any_mapped`) park immediately (`skip = u32::MAX`),
///   clear `dirty`, and (if previously uploaded) return their frontend slot index for release
///   without spending `DirtyCap` or Phase-1 read slots.
/// * Partially unmapped paged textures (`texsrc.any_mapped`) are re-enqueued onto `s.dirty`
///   (`via = "Unmap"`) so their remaining mapped pages upload.
pub(crate) fn drain_unmapped_dirty(
    s: &mut crate::gpu::SampledTextures,
    texsrc: &crate::texsrc::TexSourceState,
) -> Vec<(u64, u32)> {
    let unmapped = std::mem::take(&mut s.unmapped_dirty);
    let mut unmapped_set = std::mem::take(&mut s.unmapped_dirty_set);
    let mut unload = Vec::new();
    for key in unmapped {
        if !unmapped_set.remove(&key) {
            continue;
        }
        let Some(t) = s.by_key.get_mut(&key) else { continue };
        if !t.pages || t.gpu_owned {
            continue;
        }
        if !texsrc.any_mapped(t.ptr, t.bytes) {
            t.skip = u32::MAX;
            t.dirty = false;
            if t.uploaded_hash.is_some() || t.had_frontend_image {
                t.uploaded_hash = None;
                t.uploads = 0;
                t.unloaded = true;
                t.had_frontend_image = false;
                unload.push((key, t.index));
            }
        } else {
            t.skip = 0;
            if !t.dirty {
                t.dirty = true;
                *s.dirty_by_via.entry("Unmap").or_insert(0) += 1;
                s.dirty.push(key);
            }
        }
    }
    unload
}

/// Flush GPU-written bytes from a resident `VramGpuDirty` page back to its **Host Shadow**:
/// - When `baseline` is `Some(base)`, writes back ONLY exact changed byte runs inside `gpu_mask`
///   4 KiB slices (`gpu_bytes[i] != base[i]`) for BOTH pool and private pages so untouched CPU
///   heap bytes on the same 4 KiB / 64 KiB page are NEVER overwritten (and leaves `MEM_WRITE_WATCH`
///   dirty bits intact so any concurrent CPU writes propagate on the next Tier 1 sync).
/// - When `baseline` is `None`, writes back only the exact `gpu_mask` 4 KiB slices (never blindly
///   overwriting all 64 KiB of pool pages!).
fn flush_gpu_dirty_slices_to_host_shadow(
    host_base: u64,
    gpu_bytes: &[u8],
    baseline: Option<&[u8]>,
    gpu_mask: u16,
) {
    if host_base < 0x10000
        || gpu_mask == 0
        || gpu_bytes.len() != hamlet_vk::page_table::GUEST_PAGE_SIZE as usize
    {
        return;
    }
    let is_pool = crate::mirror_sync::is_pool_host_va(host_base);
    hamlet_vk::VramMirrorPool::for_each_diff_run(gpu_bytes, baseline, gpu_mask, |off, bytes| {
        let dst_addr = host_base as usize + off;
        if crate::sys::try_write(dst_addr, bytes) {
            crate::pagetrack::record_range(
                dst_addr as u64,
                bytes.len() as u64,
                crate::pagetrack::WriterKind::MirrorReadback,
            );
        }
    });
    if !is_pool && baseline.is_none() {
        hamlet_vk::VramMirrorPool::for_each_4k_run(gpu_mask, |start, count| {
            let off = start * 4096;
            let len = count * 4096;
            let _ = crate::sys::reset_write_watch(host_base as usize + off, len);
        });
    }
}

/// Read host bytes `[ptr .. ptr + len)` cleanly even when one or more overlapping 64 KiB pages
/// are `VramGpuDirty` (armed `PAGE_NOACCESS` on title aliases, which makes whole-range
/// `ReadProcessMemory` / `sys::try_read` return `None`):
/// - Fast path: if `sys::try_read` succeeds, overlay live VRAM bytes when `gpu_dirty_overlap`.
/// - Fallback (only when `gpu_dirty_overlap`): read page-by-page using permanently `PAGE_READWRITE`
///   `pool.cpu_view` (`resolve_pool_cpu_view_addr`), direct `try_read_into` for non-dirty pages,
///   or 4 KiB sub-slice reads + zero-init for private `VramGpuDirty` pages, followed by
///   `mirror.overlay_mirrored_reads` so GPU-dirty textures never fail as `Unreadable`.
fn try_read_with_gpu_dirty_mirror(
    mirror: &hamlet_vk::VramMirrorPool,
    ptr: u64,
    len: u64,
    gpu_dirty_overlap: bool,
) -> Option<Vec<u8>> {
    if ptr == 0 || len == 0 {
        return None;
    }
    if let Some(mut bytes) = crate::sys::try_read(ptr as usize, len as usize) {
        if gpu_dirty_overlap {
            mirror.overlay_mirrored_reads(ptr, &mut bytes);
        }
        return Some(bytes);
    }
    if !gpu_dirty_overlap {
        return None;
    }
    const P: u64 = hamlet_vk::page_table::GUEST_PAGE_SIZE;
    let total = len as usize;
    let mut out = vec![0u8; total];
    let mut off = 0usize;
    while off < total {
        let cur = ptr.saturating_add(off as u64);
        let page_off = (cur & (P - 1)) as usize;
        let step = (total - off).min(P as usize - page_off);
        let dst = &mut out[off..off + step];
        if let Some(cv_addr) = crate::mirror_sync::resolve_pool_cpu_view_addr(cur)
            && crate::sys::try_read_into(cv_addr as usize, dst)
        {
            off += step;
            continue;
        }
        if crate::sys::try_read_into(cur as usize, dst) {
            off += step;
            continue;
        }
        if mirror.has_gpu_dirty_in_range(cur, step as u64) {
            let mut sub_off = 0usize;
            while sub_off < step {
                let sub_cur = cur.saturating_add(sub_off as u64);
                let sub_page_off = (sub_cur & 4095) as usize;
                let sub_step = (step - sub_off).min(4096 - sub_page_off);
                let _ = crate::sys::try_read_into(sub_cur as usize, &mut dst[sub_off..sub_off + sub_step]);
                sub_off += sub_step;
            }
            off += step;
            continue;
        }
        return None;
    }
    mirror.overlay_mirrored_reads(ptr, &mut out);
    Some(out)
}

/// Whether a changed texture of `bytes` waits for the next present under explicit caps: the first
/// upload of a present always goes; later ones until `budget`; textures over
/// [`SMALL_TEXTURE_BYTES`] also count against `max_large`.
pub(crate) fn defer_upload_with_caps(
    bytes: u64,
    uploads: usize,
    large_uploads: usize,
    upload_bytes: u64,
    budget: u64,
    max_total: usize,
    max_large: usize,
) -> bool {
    let large = bytes > SMALL_TEXTURE_BYTES;
    uploads >= max_total
        || (large && large_uploads >= max_large)
        || (uploads > 0 && upload_bytes.saturating_add(bytes) > budget)
}

/// Whether a changed texture of `bytes` waits for the next present: the first upload of a
/// present always goes; later ones until the byte budget; textures over
/// [`SMALL_TEXTURE_BYTES`] also count against [`TEXTURE_UPLOADS_PER_PRESENT`] (m6 p3c P3).
#[cfg(test)]
pub(crate) fn defer_upload(bytes: u64, uploads: usize, large_uploads: usize, upload_bytes: u64, budget: u64) -> bool {
    defer_upload_with_caps(
        bytes,
        uploads,
        large_uploads,
        upload_bytes,
        budget,
        MAX_TOTAL_UPLOADS_PER_PRESENT,
        TEXTURE_UPLOADS_PER_PRESENT,
    )
}

/// Per-present cap on the dirty textures read and hashed (m6 p3la): the same rule as
/// [`defer_upload_with_caps`], applied before the read, so a dirty texture that could not be
/// uploaded this present is not read at all. The first one always goes.
pub(crate) struct DirtyCap {
    budget: u64,
    max_total: usize,
    max_large: usize,
    taken: usize,
    large: usize,
    bytes: u64,
}

impl DirtyCap {
    #[cfg(test)]
    pub(crate) fn new(budget: u64) -> Self {
        Self::with_caps(budget, MAX_TOTAL_UPLOADS_PER_PRESENT, TEXTURE_UPLOADS_PER_PRESENT)
    }

    pub(crate) fn with_caps(budget: u64, max_total: usize, max_large: usize) -> Self {
        Self { budget, max_total, max_large, taken: 0, large: 0, bytes: 0 }
    }

    /// Whether a dirty texture of `bytes` is checked this present (and count it if so).
    pub(crate) fn take(&mut self, bytes: u64) -> bool {
        if defer_upload_with_caps(bytes, self.taken, self.large, self.bytes, self.budget, self.max_total, self.max_large) {
            return false;
        }
        self.taken += 1;
        self.large += (bytes > SMALL_TEXTURE_BYTES) as usize;
        self.bytes = self.bytes.saturating_add(bytes);
        true
    }

    /// `true` once no further upload can fit within `max_total` or `budget`.
    pub(crate) fn is_saturated(&self) -> bool {
        self.taken >= self.max_total || (self.taken > 0 && self.bytes >= self.budget)
    }
}

/// `true` when SPIR-V `words` declares `OpCapability RayQueryKHR` (m6 p3c §3.5.3).
pub fn uses_ray_query(words: &[u32]) -> bool {
    const OP_CAPABILITY: u32 = 17;
    const CAP_RAY_QUERY_KHR: u32 = 4472;
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if n == 0 {
            return false;
        }
        if op == OP_CAPABILITY && words.get(i + 1) == Some(&CAP_RAY_QUERY_KHR) {
            return true;
        }
        // Capabilities come first; stop at the first instruction past the preamble.
        if !matches!(op, 17 | 10 | 11 | 14 | 15 | 16) {
            return false;
        }
        i += n;
    }
    false
}

/// Presentation section of the combined report.
#[derive(Debug, Clone, Default, Serialize)]
pub struct PresentationReport {
    pub live: bool,
    pub window_attached: bool,
    pub present_calls: u64,
    pub presented_frames: u64,
    pub skipped_frames: u64,
    pub recorded_draws: u64,
    pub gpu_draws: u64,
    /// Draws that ran the title's compiled shaders.
    pub compiled_draws: u64,
    pub dropped_cmds: u64,
    pub swapchain_extent: (u32, u32),
    pub swapchain_images: u32,
    pub swapchain_recreations: u64,
    /// Compiled indexed draws that bound the title's index buffer / that had none usable.
    pub indexed_draws: u64,
    pub unindexed_fallbacks: u64,
    /// `[no index buffer, bad format, range past the view, not in imported memory]`.
    pub unindexed_reasons: [u64; 4],
    /// Sampled textures tracked, uploads done (incl. re-uploads), failed, bytes uploaded.
    pub sampled_textures: u64,
    pub texture_uploads: u64,
    pub texture_upload_failures: u64,
    pub texture_upload_bytes: u64,
    /// Sampled textures marked dirty by each write API, and textures currently on the
    /// dynamic (atlas) check path.
    pub texture_dirty_marks: std::collections::BTreeMap<String, u64>,
    pub dynamic_textures: u64,
    /// Draws / dispatches skipped while their pipeline was still being built.
    pub pipeline_miss_draws: u64,
    pub pipeline_miss_dispatches: u64,
    /// `ExecuteIndirect` executed on the GPU (draw / dispatch calls) and skipped
    /// (`[args not imported, count buffer, index buffer, stride]`).
    pub indirect_draws: u64,
    pub indirect_dispatches: u64,
    pub indirect_skipped: [u64; 4],
    /// `vkCmdDrawMeshTasks*EXT` calls, mesh draws skipped (`[no mesh pipeline, arguments,
    /// mesh off]`) and plain draws with a mesh PSO bound.
    pub mesh_draws: u64,
    pub mesh_skipped: [u64; 3],
    pub mesh_pso_plain_draws: u64,
    /// m6 p3m12: direct `DispatchMesh` draws executed (`vkCmdDrawMeshTasksEXT`), dynamic depth
    /// bias sets with a non-zero bias, and depth-bounds sets `[all, bounds other than 0..1]`.
    pub mesh_direct_draws: u64,
    pub depth_bias_binds: u64,
    pub depth_bounds_binds: [u64; 2],
    /// Vertex-only (depth/stencil-only) draws executed and pipelines built (m6 p3m13b).
    pub vs_only_draws: u64,
    pub vs_only_pipelines_built: u64,
    /// Draws suppressed by 1-sample mask bit 0 == 0 (`OMSetSampleMaskX` / derived type 3; m6 p3m14a Z6).
    pub sample_mask_suppressed_draws: u64,
    /// Draws & pipelines built with `SetPixelShaderDepthForceZOrderX` forced early-Z (m6 p3m14a Z7).
    pub force_early_z_draws: u64,
    pub force_early_z_pipelines_built: u64,
    /// Real occlusion queries: `[begun, resolved, resolved_empty, split_across_passes]` (m6 p3m14a Z9).
    pub occlusion_queries: [u64; 4],
    /// Partial-rectangle clears via `vkCmdClearAttachments`: `[rtv, dsv]` (m6 p3m14a Z13).
    pub partial_rect_clears: [u64; 2],
    /// Pixel shaders where `SPI_PS_IN_CONTROL.PS_W32_EN` disagreed with the code heuristic:
    /// `[flipped_to_wave32, flipped_to_wave64]`.
    pub ps_w32_disagreements: [u64; 2],
    /// Indirect sanitizer: records copied, records zeroed (out of range), ring-full skips.
    pub indirect_sanitized: [u64; 3],
    /// Compiled-shader stores sent to the write sink / into adopted title memory.
    pub stray_gpu_stores: u64,
    pub adopted_gpu_stores: u64,
    /// Pipeline cache file bytes loaded at presenter creation (0 = cold) and shader modules created.
    pub pipeline_cache_loaded_bytes: u64,
    pub shader_modules_created: u64,
    pub screenshots: u64,
    /// GPU addresses outside all known memory (read as the zero page) / title-memory runs
    /// adopted as GPU-visible.
    pub unresolved_gpu_addresses: u64,
    pub adopted_memory_runs: u64,
    /// `vkCmdDispatch` calls executed, and dispatches skipped by the presenter
    /// (`[no compute PSO, no compiled program, pipeline build failed, empty grid]`).
    pub gpu_dispatches: u64,
    pub skipped_dispatches: [u64; 4],
    /// Native compute shaders compiled / skipped (unimplemented instruction or bad packet).
    pub compute_compiles: u64,
    pub compute_compile_failures: u64,
    pub compute_pipelines_built: u64,
    /// RDNA -> SPIR-V compiles (graphics pairs) and results read from the on-disk SPIR-V cache.
    pub graphics_compiles: u64,
    pub spirv_disk_hits: u64,
    /// UAV images bound to storage slots / UAVs that stayed on the default image.
    pub storage_targets: u64,
    pub storage_failures: u64,
    /// `CopyPageMappings*X` / `ClearPageMappingsX`: calls, pages mapped / unmapped, pages whose
    /// destination is not Hamlet-visible memory, rejected calls; remap commands replayed and
    /// page-table entries they rewrote on the GPU.
    pub page_mapping_calls: u64,
    pub page_mapping_mapped_pages: u64,
    pub page_mapping_unmapped_pages: u64,
    pub page_mapping_unaliased_pages: u64,
    pub page_mapping_rejected: u64,
    pub page_remaps_replayed: u64,
    pub page_table_entries_remapped: u64,
    /// m6 p3f: pages mapped / unmapped in GPU-only reservations (virtual regions), addresses
    /// resolved through a virtual region, pool windows imported for them, and remapped pages
    /// whose pool page could not be imported.
    pub page_mapping_virtual_mapped_pages: u64,
    pub page_mapping_virtual_unmapped_pages: u64,
    pub virtual_region_addresses: u64,
    pub pool_imports: u64,
    pub unresolved_remap_pages: u64,
    /// Queue fence signals: `[immediate, deferred, retired by the GPU, forced by a wait,
    /// forced by age, forced by lost progress]` and `(open, in flight)` still held.
    pub fence_signals: [u64; 6],
    pub fence_signals_held: (usize, usize),
    /// Bottom-of-pipe writes: `[immediate, deferred, retired by the GPU, performed early,
    /// onto fence values]`.
    pub pipe_writes: [u64; 5],
    /// Cross-queue `Wait64BitValueX` segment scheduler: `[deferred, satisfied, forced_drains, segments]`.
    pub wait64_stats: [u64; 4],
    /// Open frames flush-submitted without a present (frontend count, presenter count) and
    /// flushes that could not be made.
    pub flush_submits: u64,
    pub presenter_flush_submits: u64,
    pub flush_failures: u64,
    /// Buffer copies queued for the GPU / run as `vkCmdCopyBuffer` / copied by the CPU at
    /// execute time / copied by the presenter's CPU fallback.
    pub gpu_copies_queued: u64,
    pub gpu_copies: u64,
    pub cpu_copies_at_execute: u64,
    pub copy_fallbacks: u64,
    /// `CopyImage` (`CopyResourceX` / `CopyTextureRegionX`) run as `vkCmdCopyImage` / skipped.
    pub gpu_image_copies: u64,
    pub image_copy_skipped: u64,
    /// Presents that blitted a `PresentSource` image (else: clear colour + heartbeat bar).
    pub blit_presents: u64,
    /// Dirty sampled textures deferred by the upload cap and marked dirty again.
    pub tex_redirtied: u64,
    /// Unresolvable views written as null descriptors / roots and tables given the poison VA.
    pub null_views_unresolved: u64,
    pub poison_roots_unresolved: u64,
    /// Adoptions refused because the run reached Hamlet's own mappings; runs stopped at a
    /// mapped neighbour of another allocation; all own-range refusals (adopt, alias, import).
    pub adopt_refused_own: u64,
    pub adopt_cross_alloc_stops: u64,
    pub own_range_refusals: u64,
    /// Compiled stores into the watched first alias region (`HAMLET_GPU_MARKERS=1`).
    pub cmdmem_gpu_stores: u64,
    /// Pipelines not built because they use ray queries without a bound TLAS.
    pub ray_query_skipped: u64,
    pub failure: Option<String>,
}

impl D3D12XRuntime {
    #[cfg(test)]
    pub(crate) fn take_recorded_cmds(&self) -> Vec<RecordedCmd> {
        let mut f = self.presentation.frame.lock().unwrap();
        std::mem::take(&mut f.cmds)
    }

    /// Append one executed command list's commands to the current frame.
    pub(crate) fn submit_recorded(&self, cmds: &[RecordedCmd]) {
        self.submit_recorded_ex(cmds, true);
    }

    /// Append one executed command list's (or scheduler segment's) commands to the current frame.
    /// When `allow_boundary_barrier` is `true`, separates submissions with a `GpuBarrier` if the
    /// previous submission left an un-barriered compute dispatch (same-queue segments split
    /// purely on bottom-of-pipe writes pass `false` so no spurious `ALL_COMMANDS` drain is added).
    pub(crate) fn submit_recorded_ex(&self, cmds: &[RecordedCmd], allow_boundary_barrier: bool) {
        let has_work = cmds.iter().any(|c| {
            matches!(
                c,
                RecordedCmd::DrawInstanced { .. }
                    | RecordedCmd::DrawIndexedInstanced { .. }
                    | RecordedCmd::DrawIndirect { .. }
                    | RecordedCmd::DrawMeshTasks { .. }
                    | RecordedCmd::DrawMeshTasksIndirect { .. }
                    | RecordedCmd::Dispatch { .. }
                    | RecordedCmd::DispatchIndirect { .. }
            )
        });
        let mut f = self.presentation.frame.lock().unwrap();
        // Separate command-list submissions with a GPU barrier when the previous submission left
        // an un-barriered compute dispatch (under title-driven barriers, `swapchain.rs` only skips
        // barriers between compute dispatches; clears/copies/remaps/draws already flush compute).
        if allow_boundary_barrier && !cmds.is_empty() && !f.cmds.is_empty() && f.cmds.len() < MAX_FRAME_CMDS {
            let mut has_unflushed_compute = false;
            for c in f.cmds.iter().rev() {
                match c {
                    RecordedCmd::GpuBarrier
                    | RecordedCmd::ComputeBarrier
                    | RecordedCmd::ClearRenderTarget { .. }
                    | RecordedCmd::ClearTarget { .. }
                    | RecordedCmd::ClearDepthStencil { .. }
                    | RecordedCmd::CopyBuffer { .. }
                    | RecordedCmd::CopyImage { .. }
                    | RecordedCmd::CopyImageToBuffer { .. }
                    | RecordedCmd::CopyImageToBc { .. }
                    | RecordedCmd::CopyBcImage { .. }
                    | RecordedCmd::RemapGuestPages { .. }
                    | RecordedCmd::UpdatePageTableEntries(_)
                    | RecordedCmd::RefitBlasBatch(_)
                    | RecordedCmd::RefitTlasBatch(_)
                    | RecordedCmd::SyncDepthStorage { .. }
                    | RecordedCmd::DrawInstanced { .. }
                    | RecordedCmd::DrawIndexedInstanced { .. }
                    | RecordedCmd::DrawIndirect { .. }
                    | RecordedCmd::DrawMeshTasks { .. }
                    | RecordedCmd::DrawMeshTasksIndirect { .. } => break,
                    RecordedCmd::Dispatch { .. } | RecordedCmd::DispatchIndirect { .. } => {
                        has_unflushed_compute = true;
                        break;
                    }
                    _ => {}
                }
            }
            if has_unflushed_compute && !matches!(cmds.first(), Some(RecordedCmd::GpuBarrier | RecordedCmd::ComputeBarrier)) {
                f.cmds.push(RecordedCmd::GpuBarrier);
            }
        }
        let room = MAX_FRAME_CMDS.saturating_sub(f.cmds.len());
        let take = cmds.len().min(room);
        f.cmds.extend_from_slice(&cmds[..take]);
        drop(f);
        if has_work {
            self.presentation.signals.note_activity(true);
        }
        if take < cmds.len() {
            self.presentation.dropped_cmds.fetch_add((cmds.len() - take) as u64, Ordering::Relaxed);
        }
    }

    /// Fast path for `ID3D12CommandQueue::Signal`: when live presentation is active, no
    /// `PresentX` / flush is mid-submission, and no new GPU commands have been recorded into the
    /// open frame since the last submission, attach the signal directly to the latest submitted
    /// GPU serial (firing immediately if already completed). Otherwise fall back to deferred
    /// `open` queueing.
    pub(crate) fn queue_signal_fast(
        &self,
        fence: *mut c_void,
        value: u64,
        f: &crate::resource::FenceState,
    ) {
        let c = &self.presentation;
        if c.signals.is_live() && c.submitting.load(Ordering::Acquire) == 0 {
            if let Ok(st) = c.state.try_lock() {
                if st.failed.is_none() {
                    let frame = c.frame.lock().unwrap_or_else(|p| p.into_inner());
                    // Re-check `submitting` after locking `c.frame`: `present_x` increments
                    // `submitting` before taking `c.frame`, closing the window where a frame is
                    // extracted but has not yet acquired `c.state`.
                    if c.submitting.load(Ordering::Acquire) == 0 && frame.cmds.is_empty() {
                        c.signals.queue_signal_attached(fence, value, f);
                        return;
                    }
                }
            }
        }
        c.signals.queue_signal(fence, value, f);
    }

    /// Whether unseen PSOs should be proactively compiled in the background at creation time.
    pub(crate) fn should_proactive_compile(&self) -> bool {
        self.vk.is_some() && proactive_compile_enabled() && !prebuild_held()
    }

    /// Queue an unseen native compute PSO for background RDNA -> SPIR-V translation.
    pub(crate) fn enqueue_proactive_compute(&self, pso: *mut c_void) {
        self.presentation.proactive.enqueue_compute(self, pso);
    }

    /// Queue an unseen native graphics / mesh PSO for background RDNA -> SPIR-V translation
    /// (deduplicated by shader-pair key).
    pub(crate) fn enqueue_proactive_graphics(&self, pso: *mut c_void, dedup_key: (u64, u64, u64)) {
        self.presentation.proactive.enqueue_graphics(self, pso, dedup_key);
    }

    /// `PresentX`: end the current frame and present it when live presentation is active.
    pub(crate) fn present_x(&self) -> HResult {
        let c = &self.presentation;
        let index = c.present_calls.fetch_add(1, Ordering::Relaxed);
        PRESENT_COUNT.fetch_add(1, Ordering::Relaxed);
        PRESENT_TID.store(unsafe { GetCurrentThreadId() }, Ordering::Relaxed);
        c.submitting.fetch_add(1, Ordering::AcqRel);
        let submit_guard = SubmitGuard(&c.submitting);
        // The frame and the signals recorded with it are taken together (see signals).
        let (mut frame, batch) = {
            let mut f = c.frame.lock().unwrap();
            (std::mem::take(&mut *f), c.signals.take_open())
        };
        frame.index = index;
        self.present_frame_live(frame, batch, submit_guard)
    }

    /// Let the retire thread flush-submit aged open work through this runtime (once). The
    /// runtime lives at a fixed address for as long as its proxies (and so the retire thread,
    /// which `Drop` joins before the fields go) exist.
    fn install_flusher(&self) {
        if self.presentation.flusher_set.swap(true, Ordering::AcqRel) {
            return;
        }
        let me = self as *const D3D12XRuntime as usize;
        // SAFETY: see above; `DeferredSignals::shutdown` clears the flusher and joins the thread.
        let f: crate::signals::Flusher = std::sync::Arc::new(move || unsafe { &*(me as *const D3D12XRuntime) }.flush_open_frame());
        self.presentation.signals.set_flusher(Some(f));
    }

    /// Recipe key of the native graphics / mesh program of PSO proxy `pso`.
    fn graphics_recipe_key(&self, pso: usize) -> Option<u64> {
        let o = self.proxy_of(pso as *const c_void, crate::proxy::iface::PIPELINE_STATE)?;
        let crate::proxy::ProxyState::Pso(p) = &o.state else { return None };
        p.native.as_ref().map(crate::recipes::graphics_key)
    }

    /// Hand the presenter everything queued since the last submission: compiled pipelines
    /// (ray-query modules are held back while no TLAS is bound), samplers, guest memory,
    /// render and storage targets. Also points the signal queue at its GPU timeline.
    fn prepare_presenter(&self, st: &mut PresentState, vk: &hamlet_vk::VkContext, ph: &mut PhaseSample) {
        let c = &self.presentation;
        let pending = std::mem::take(&mut st.pending_compiled);
        let pending_compute = std::mem::take(&mut st.pending_compute);
        // Held-back builds: taken out while the hold is over, added to while it lasts.
        let deferred = if prebuild_held() { Vec::new() } else { std::mem::take(&mut st.deferred_prebuild) };
        let mut newly_deferred: Vec<DeferredBuild> = Vec::new();
        let actual_sparse = st.presenter.as_ref().is_some_and(|p| p.sparse_va_active());
        let pack_id = crate::spirv_disk::compiler_id_for_variant(hamlet_spv::codegen_variant_for_sparse_va(actual_sparse));
        st.registered_compute.extend(
            pending_compute
                .iter()
                .map(|c| (c.pso, StoredCompute::from_arc(&c.spirv, c.disk_key, pack_id), c.local_x, c.wave, c.compiled_sparse_va)),
        );
        let mut storage_failures_logged = st.storage_failures_logged;
        let Some(p) = st.presenter.as_mut() else { return };
        {
            let mut vm = c.vram_mirror.lock().unwrap_or_else(|e| e.into_inner());
            if vm.is_none() {
                let mirror = p.vram_mirror();
                mirror.set_canonical_page_resolver(crate::mirror_sync::canonical_page_resolver());
                mirror.set_alias_host_pages_resolver(crate::mirror_sync::alias_host_pages_resolver());
                crate::mirror_sync::set_active_vram_mirror(Some(Arc::clone(&mirror)));
                crate::mirror_sync::set_gpu_epoch_mode(true);
                self.gpu.set_vram_mirror_active(mirror.is_enabled());
                self.gpu.set_sparse_va_active(p.sparse_va_active());
                *vm = Some(mirror);
                if let Some(ev) = p.hw_rt_evicted_gvas() {
                    crate::bvh::register_evicted_hw_blas(ev);
                }
            }
        }
        c.signals.set_progress(p.gpu_timeline().map(|t| t as std::sync::Arc<dyn hamlet_vk::GpuProgress>));
        // Passes the last frames drew registered programs in: logged as recipe variants.
        for v in p.pipeline_cache_mut().take_new_keys() {
            if let Some(key) = self.graphics_recipe_key(v.pso) {
                crate::recipes::note_variant(key, crate::recipes::Variant::of(&v));
            }
        }
        let tlas = p.tlas_bound();
        let rq_skip = |key: usize, kind: &str, a: &[u32], b: &[u32]| {
            let rq = uses_ray_query(a) || uses_ray_query(b);
            if rq && !tlas {
                let n = c.ray_query_skipped.fetch_add(1, Ordering::Relaxed);
                if n < 16 {
                    eprintln!("[hamlet-d3d12x] {kind} pso 0x{key:x}: uses_ray_query=true and no TLAS is bound: pipeline not built");
                }
            }
            rq && !tlas
        };
        // m6 p3g: a registered pipeline is queued on the compile pool at once (compute always,
        // graphics for every pass recorded for the program) instead of at its first use, so it
        // is built during loading. `HAMLET_PREBUILD=0` restores build-at-first-use.
        let prebuild = prebuild_enabled();
        let held = prebuild && prebuild_held();
        let mut prebuilt = 0u64;
        // Builds held back earlier start once the hold is over: queue compute ahead of graphics
        // so slow NGG/graphics prebuilds never starve stateful compute pipelines (m6 p3m17a).
        if !held {
            let mut deferred_gfx: Vec<(usize, Vec<crate::recipes::Variant>)> = Vec::new();
            for (pso, variants) in deferred {
                match variants {
                    None => prebuilt += u64::from(p.prebuild_compute(pso)),
                    Some(vs) => deferred_gfx.push((pso, vs)),
                }
            }
            for (pso, vs) in deferred_gfx {
                for v in &vs {
                    prebuilt += u64::from(p.prebuild_graphics(v.for_pso(pso)));
                }
            }
        }
        for pc in pending_compute {
            if !rq_skip(pc.pso, "compute", &pc.spirv, &[]) {
                if let Some((_, words)) = pc.disk_key {
                    p.set_pso_label(pc.pso, format!("cs={:016x}", words[0]));
                }
                p.compute_cache_mut().insert_compute_shared(pc.pso, pc.spirv, pc.local_x, pc.wave);
                if held {
                    newly_deferred.push((pc.pso, None));
                } else if prebuild {
                    prebuilt += u64::from(p.prebuild_compute(pc.pso));
                }
            }
        }
        for g in pending {
            if !rq_skip(g.pso, if g.first.is_mesh() { "mesh" } else { "graphics" }, &g.vs, &g.fs) {
                let reload: Option<hamlet_vk::SpirvPairReloader> = g
                    .disk_key
                    .filter(|_| crate::spirv_disk::is_readable_for_compiler_id(pack_id))
                    .map(|dk| {
                        let f: hamlet_vk::SpirvPairReloader = Box::new(move || {
                            let p = crate::spirv_disk::lookup_for_compiler_id(pack_id, &dk)?.ok()?.into_program().ok()?;
                            Some((Arc::new(p.first), Arc::new(p.pixel)))
                        });
                        f
                    });
                p.pipeline_cache_mut().insert_program_shared(g.pso, &g.vs, &g.fs, g.state, g.first, reload);
                if held {
                    if !g.variants.is_empty() {
                        newly_deferred.push((g.pso, Some(g.variants)));
                    }
                } else if prebuild {
                    for v in &g.variants {
                        prebuilt += u64::from(p.prebuild_graphics(v.for_pso(g.pso)));
                    }
                }
            }
        }
        crate::recipes::PREBUILDS.fetch_add(prebuilt, Ordering::Relaxed);
        let new_samplers = c.samplers.lock().unwrap_or_else(|p| p.into_inner()).take_pending();
        for (index, desc) in new_samplers {
            if let Err(e) = p.create_title_sampler(vk, index, &desc) {
                eprintln!("[hamlet-d3d12x] sampler {index} not created: {e:#}");
            }
        }
        let t = Instant::now();
        let unmaps = crate::sys::take_host_unmaps();
        if !unmaps.is_empty() {
            self.gpu.forget_mirror_host_ranges(&unmaps);
            p.retire_host_ranges(vk, &unmaps);
        }
        if let Some(pool) = self.rebar_pool.as_ref() {
            pool.advance_epoch(present_count());
            let (_, _, slab_count) = pool.stats();
            if slab_count != c.last_rebar_slab_count.load(Ordering::Relaxed) {
                let slabs = pool.slabs_snapshot();
                p.register_rebar_slabs(&slabs);
                let ranges: Vec<(u64, u64)> = slabs.iter().map(|s| (s.host_base, s.size)).collect();
                self.gpu.set_rebar_slabs(&ranges);
                c.last_rebar_slab_count.store(slabs.len(), Ordering::Relaxed);
            }
        }
        p.sync_guest_memory(vk, &self.gpu.alias_regions());
        if p.vram_mirror().is_enabled() {
            let t_mirror_sync = Instant::now();
            let mirror = p.vram_mirror();
            // 1. Drain GPU-writable buffer exclusions (UAV, Readback, CopyDst, QueryDst,
            //    CopyImageToBufferDst, plus high-window `gpu_only_reservation_of` guest ranges)
            //    FIRST so any already-resident pages detach back to coherent `VkHostMemory`
            //    BEFORE `pending_mirror_promotions` and BEFORE any draws/dispatches.
            let gpu_writable_excludes = self.gpu.take_pending_gpu_writable_excludes();
            let gpu_writable_guest_excludes = self.gpu.take_pending_gpu_writable_guest_excludes();
            if !gpu_writable_excludes.is_empty() || !gpu_writable_guest_excludes.is_empty() {
                let mut detached_pages = Vec::new();
                let mut detached_canons = Vec::new();
                let flush_detach = |key: hamlet_vk::PhysicalPageKey,
                                    gpu_bytes: &[u8],
                                    baseline: Option<&[u8]>,
                                    gpu_mask: u16| {
                    let host_base = key.0 << hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                    if !crate::mirror_sync::is_pool_host_va(host_base) {
                        // Restore `PAGE_READWRITE` on private Tier 1 pages before writing back
                        // exact GPU-changed bytes via `WriteProcessMemory`.
                        crate::mirror_sync::disarm_all_for_canonical_page(key.0);
                    }
                    flush_gpu_dirty_slices_to_host_shadow(host_base, gpu_bytes, baseline, gpu_mask);
                };
                for (va, len) in gpu_writable_excludes {
                    let (det, canons) = mirror.mark_gpu_writable_range_with_flush(va, len, Some(&flush_detach));
                    detached_pages.extend(det);
                    detached_canons.extend(canons);
                }
                for (gva, len) in gpu_writable_guest_excludes {
                    let (det, canons) =
                        mirror.mark_gpu_writable_guest_range_with_flush(gva, len, Some(&flush_detach));
                    detached_pages.extend(det);
                    detached_canons.extend(canons);
                }
                for canon_hp in detached_canons {
                    crate::mirror_sync::disarm_all_for_canonical_page(canon_hp);
                }
                if !detached_pages.is_empty() {
                    p.queue_mirror_detaches(&detached_pages);
                }
            }
            for (img_va, img_len, add) in self.gpu.take_pending_image_excludes() {
                if add {
                    mirror.mark_image_excluded_range(img_va, img_len);
                } else {
                    mirror.unmark_image_excluded_range(img_va, img_len);
                }
            }
            let pending_promos = self.gpu.take_pending_mirror_pages();
            if !pending_promos.is_empty() {
                p.queue_mirror_promotions(&pending_promos);
            }
            // Disarm `PAGE_NOACCESS` on pages cleared by explicit host overwrites BEFORE polling
            // Tier 1 `with_write_watch_dirty_4k` so `sync_dirty_4k_slices_split` cannot self-fault
            // while holding `WRITE_WATCH_RANGES.read()`.
            for canon_hp in mirror.take_newly_cleared_gpu_dirty_pages() {
                crate::mirror_sync::disarm_gpu_noaccess_after_host_overwrite(canon_hp);
            }
            let ex_us = us(t_mirror_sync);
            let t_ww_start = Instant::now();
            let mut t1_copy_us = 0u64;
            let opt = hamlet_vk::vram_mirror::m7_v25_opt_enabled();
            let collisions = if opt {
                crate::sys::with_write_watch_active_chunks(
                    |all_ranges| mirror.resident_subranges_for_watch(all_ranges),
                    |chunks| {
                        let t_c = Instant::now();
                        let res = if chunks.is_empty() {
                            Vec::new()
                        } else {
                            let par_coll: Mutex<Vec<(hamlet_vk::PhysicalPageKey, u64, u16)>> =
                                Mutex::new(Vec::new());
                            let par_aliased: Mutex<Vec<(u64, u16)>> = Mutex::new(Vec::new());
                            let work = |ci: usize| {
                                let (base, len) = chunks[ci];
                                let mut local_dirty: Vec<(u64, u16)> = Vec::with_capacity(256);
                                crate::sys::poll_write_watch_subrange_into(base, len, &mut local_dirty);
                                if local_dirty.is_empty() {
                                    return;
                                }
                                // SAFETY: `with_write_watch_active_chunks` holds
                                // `WRITE_WATCH_RANGES.read()`, `chunks` are strictly 64 KiB-disjoint,
                                // and `sync_dirty_4k_batch_non_aliased` only writes non-aliased
                                // (`key.0 == raw_hp`) slots without holding `VramMirrorPool` locks
                                // across any cross-crate callback.
                                let (_, coll, aliased) =
                                    unsafe { mirror.sync_dirty_4k_batch_non_aliased(&local_dirty) };
                                if !coll.is_empty() {
                                    par_coll.lock().unwrap_or_else(|p| p.into_inner()).extend(coll);
                                }
                                if !aliased.is_empty() {
                                    par_aliased.lock().unwrap_or_else(|p| p.into_inner()).extend(aliased);
                                }
                            };
                            if chunks.len() >= 2 {
                                crate::bvh::parallel_run_tex(6, chunks.len(), &work);
                            } else {
                                work(0);
                            }
                            let mut all_coll = par_coll.into_inner().unwrap_or_else(|p| p.into_inner());
                            let aliased = par_aliased.into_inner().unwrap_or_else(|p| p.into_inner());
                            if !aliased.is_empty() {
                                // SAFETY: executed sequentially after `parallel_run_tex` joined all
                                // workers while `WRITE_WATCH_RANGES.read()` remains held.
                                let (_, a_coll) = unsafe { mirror.sync_dirty_4k_slices_split(&aliased) };
                                all_coll.extend(a_coll);
                            }
                            all_coll
                        };
                        t1_copy_us = us(t_c);
                        res
                    },
                )
            } else {
                crate::sys::with_write_watch_dirty_4k(|dirty_4k| {
                    let t_c = Instant::now();
                    let res = if dirty_4k.is_empty() {
                        Vec::new()
                    } else {
                        // SAFETY: `with_write_watch_dirty_4k` holds `WRITE_WATCH_RANGES.read()`.
                        unsafe { mirror.sync_dirty_4k_slices_split(dirty_4k) }.1
                    };
                    t1_copy_us = us(t_c);
                    res
                })
            };
            let ww_poll_us = us(t_ww_start).saturating_sub(t1_copy_us);
            let t_coll = Instant::now();
            for (key, raw_hp, cpu_mask) in collisions {
                crate::mirror_sync::keep_pool_page_hot_sync(key.0);
                mirror.resolve_4k_collision(
                    key,
                    raw_hp,
                    cpu_mask,
                    &|addr, dst| crate::sys::try_read_into(addr as usize, dst),
                    &|addr, src, baseline, gpu_only_mask| {
                        flush_gpu_dirty_slices_to_host_shadow(addr, src, baseline, gpu_only_mask);
                    },
                );
            }
            let coll_us = us(t_coll);
            let t_t2 = Instant::now();
            let non_pool_t2 = crate::mirror_sync::with_tier2_dirty_pages_split(|pool_t2, non_pool_t2| {
                if !pool_t2.is_empty() {
                    // SAFETY: `with_tier2_dirty_pages_split` holds `POOL_REGISTRY.read()`, so
                    // every page in `pool_t2` belongs to a live pool's permanently RW `cpu_view`
                    // that cannot be unmapped concurrently while copying.
                    unsafe { mirror.sync_tier2_dirty_pages(pool_t2) };
                }
                non_pool_t2.to_vec()
            });
            if !non_pool_t2.is_empty() {
                // Non-pool `EXTRA_TIER2_DIRTY` private pages are not pinned by `POOL_REGISTRY`:
                // copy via fault-free `ReadProcessMemory` (`sys::try_read_into`) + slice upload so
                // a concurrent `VirtualFree` can never cause UB or an access violation.
                let mut page_buf = vec![0u8; hamlet_vk::page_table::GUEST_PAGE_SIZE as usize];
                for hp in non_pool_t2 {
                    if hp == 0 {
                        continue;
                    }
                    let key = mirror.canonical_key(hp);
                    if mirror.page_backing(key).is_none() {
                        continue;
                    }
                    if crate::sys::try_read_into(
                        (hp << hamlet_vk::page_table::GUEST_PAGE_SHIFT) as usize,
                        &mut page_buf,
                    ) {
                        mirror.sync_tier2_dirty_page_from_slice(key, &page_buf);
                    }
                }
            }
            for canon_hp in mirror.take_newly_demoted_pages() {
                crate::mirror_sync::keep_pool_page_hot_sync(canon_hp);
            }
            let newly_promoted = mirror.take_newly_promoted_rebar_pages();
            if !newly_promoted.is_empty() {
                crate::mirror_sync::arm_tier3_for_canonical_pages(&newly_promoted, |hp| unsafe {
                    mirror.sync_tier3_page(hp)
                });
            }
            let t2_us = us(t_t2);
            let _ = crate::mirror_sync::sync_tier3_and_rearm_parallel(
                present_count().saturating_add(1),
                |hp| unsafe { mirror.sync_tier3_page(hp) },
            );
            let t_pad = Instant::now();
            if p.sparse_va_active() {
                let _ = mirror.sync_all_padded_host_views(&|addr, dst| {
                    if let Some(cv) = crate::mirror_sync::resolve_pool_cpu_view_addr(addr)
                        && (addr & (hamlet_vk::page_table::GUEST_PAGE_SIZE - 1)) + dst.len() as u64
                            <= hamlet_vk::page_table::GUEST_PAGE_SIZE
                        && crate::sys::try_read_into(cv as usize, dst)
                    {
                        return true;
                    }
                    crate::sys::try_read_into(addr as usize, dst)
                });
            }
            let pad_us = us(t_pad);
            let t_wm = Instant::now();
            let (_, disarmed) = mirror.enforce_vram_watermark(
                vk,
                0,
                &|key, dst| crate::sys::try_read_into((key.0 << 16) as usize, dst),
                &|key, src, baseline, gpu_mask| {
                    let host_base = key.0 << hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                    crate::mirror_sync::keep_pool_page_hot_sync(key.0);
                    flush_gpu_dirty_slices_to_host_shadow(host_base, src, baseline, gpu_mask);
                },
            );
            for canon_hp in disarmed {
                crate::mirror_sync::keep_pool_page_hot_sync(canon_hp);
            }
            let wm_us = us(t_wm);
            LAST_SYNC_SUB_US.ex.store(ex_us, Ordering::Relaxed);
            LAST_SYNC_SUB_US.ww.store(ww_poll_us, Ordering::Relaxed);
            LAST_SYNC_SUB_US.t1.store(t1_copy_us, Ordering::Relaxed);
            LAST_SYNC_SUB_US.coll.store(coll_us, Ordering::Relaxed);
            LAST_SYNC_SUB_US.t2.store(t2_us, Ordering::Relaxed);
            LAST_SYNC_SUB_US.pad.store(pad_us, Ordering::Relaxed);
            LAST_SYNC_SUB_US.wm.store(wm_us, Ordering::Relaxed);
            crate::mirror_sync::advance_completed_gpu_epoch(mirror.completed_epoch());
            mirror.record_sync_cpu_us(us(t_mirror_sync));
        }
        ph.sync_mem_us = us(t);
        let t = Instant::now();
        for t in self.gpu.take_pending_targets() {
            if let Err(e) = p.register_target(vk, &t) {
                eprintln!("[hamlet-d3d12x] texture target 0x{:x} unavailable: {e:#}", t.key);
            }
        }
        for v in self.gpu.take_pending_volumes() {
            if let Err(e) = p.register_volume(vk, &v) {
                let n = c.volume_failures.fetch_add(1, Ordering::Relaxed);
                if n < 8 {
                    eprintln!("[hamlet-d3d12x] volume 0x{:x} ({}x{}x{} DXGI {}) unavailable: {e:#}", v.key, v.width, v.height, v.depth, v.dxgi_format);
                }
            }
        }
        // m6 p3j: texels of sampled 3D textures that changed (images registered just above).
        let vol_mirror = p.vram_mirror();
        let read = |ptr: u64, len: u64| {
            let gpu_dirty = vol_mirror.is_enabled() && vol_mirror.has_gpu_dirty_in_range(ptr, len);
            try_read_with_gpu_dirty_mirror(&vol_mirror, ptr, len, gpu_dirty)
                .or_else(|| self.texsrc.gather(ptr, len))
        };
        for (key, data) in crate::volsrc::sources().due(present_count(), read) {
            if let Err(e) = p.volume_data(key, &data) {
                crate::volsrc::sources().retry(key);
                let n = c.volume_failures.fetch_add(1, Ordering::Relaxed);
                if n < 8 {
                    eprintln!("[hamlet-d3d12x] volume 0x{key:x} texels not uploaded: {e:#}");
                }
            }
        }
        for (t, slot) in self.gpu.take_pending_storage() {
            if let Err(e) = p.register_storage_target(vk, &t, slot) {
                if storage_failures_logged < 8 {
                    storage_failures_logged += 1;
                    eprintln!("[hamlet-d3d12x] UAV image 0x{:x} (DXGI {}) not writable: {e:#}", t.key, t.dxgi_format);
                }
                self.gpu.storage_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
        for a in self.gpu.take_pending_aliases() {
            let (kind_str, r) = match a.kind {
                crate::gpu::PendingTargetAliasKind::Target(ref d) => ("target", p.register_target_alias(vk, d, a.dxgi_format, a.srv_index)),
                crate::gpu::PendingTargetAliasKind::TargetMip { ref desc, first_mip, mip_count } => (
                    "target-mip",
                    p.register_target_mip_alias(vk, desc, a.dxgi_format, first_mip, mip_count, a.srv_index),
                ),
                crate::gpu::PendingTargetAliasKind::TargetStencil(ref d) => ("target-stencil", p.register_target_stencil_alias(vk, d, a.srv_index)),
                crate::gpu::PendingTargetAliasKind::TargetMipUav { ref desc, mip } => (
                    "target-mip-uav",
                    p.register_target_mip_uav(vk, desc, mip, a.srv_index),
                ),
                crate::gpu::PendingTargetAliasKind::Volume(ref d) => ("volume", p.register_volume_alias(vk, d, a.dxgi_format, a.srv_index)),
            };
            if let Err(e) = r {
                static ALIAS_ERRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if ALIAS_ERRS.fetch_add(1, Ordering::Relaxed) < 32 {
                    eprintln!(
                        "[hamlet-d3d12x] {kind_str} alias 0x{:x} (DXGI {}, slot {}) unavailable: {e:#}",
                        a.key,
                        a.dxgi_format,
                        a.srv_index
                    );
                }
            }
        }
        for (slot, is_uav) in self.gpu.take_due_retired_aliases(present_count()) {
            if is_uav {
                let _ = p.reset_frontend_uav_slot(slot);
                self.gpu.release_uav_alias_index(slot);
            } else {
                let _ = p.reset_frontend_texture(slot);
                self.gpu.release_alias_index(slot);
            }
        }
        // m6 p3m4: GPU-filled BC textures. Slots bind the image (SRV created before or after the
        // first copy); a destroyed resource's slots reset first, its image goes after the frames
        // in flight are done.
        for (desc, index) in self.gpu.take_pending_bc() {
            if let Err(e) = p.register_bc_image(vk, &desc, index) {
                static BC_ERRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if BC_ERRS.fetch_add(1, Ordering::Relaxed) < 16 {
                    eprintln!("[hamlet-d3d12x] BC image 0x{:x} ({}x{} m{} DXGI {}, slot {index}) unavailable: {e:#}", desc.key, desc.width, desc.height, desc.mips, desc.dxgi_format);
                }
            }
        }
        for (key, index) in self.gpu.take_gone_bc() {
            let _ = p.reset_frontend_texture(index);
            self.gpu.release_texture_index(key, index);
        }
        for id in self.gpu.take_due_retired_bc(present_count()) {
            p.retire_bc_image(id);
        }
        st.storage_failures_logged = storage_failures_logged;
        st.deferred_prebuild.extend(newly_deferred);
        ph.targets_us = us(t);
    }

    /// Flush-submit (m6 p3c P1.3), called by the signal retire thread when open entries aged:
    /// take the frame recorded so far and its open entries together (as `PresentX` does),
    /// record and submit the commands without a present, and let the entries retire with that
    /// submission. `false` when no submission could be made (no presenter, presentation off):
    /// the frame and its entries are put back.
    pub(crate) fn flush_open_frame(&self) -> bool {
        self.pump_wait64_queues();
        let c = &self.presentation;
        let Some(vk) = self.vk.as_deref() else { return false };
        // Acquire `c.state` via `try_lock` BEFORE taking `(frame, batch)` or inspecting
        // `p.submitted()`: if `PresentX` has already taken frame N and is still recording/
        // submitting serial S+1, we must NOT attach a newer signal batch to serial S.
        let mut st = match c.state.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(2));
                return true;
            }
        };
        if st.failed.is_some() || st.presenter.is_none() {
            c.flush_failures.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let (mut frame, batch) = {
            let mut f = c.frame.lock().unwrap();
            (std::mem::take(&mut *f), c.signals.take_open())
        };
        if batch.is_empty() {
            if !frame.cmds.is_empty() {
                let mut f = c.frame.lock().unwrap();
                let later = std::mem::replace(&mut f.cmds, frame.cmds);
                f.cmds.extend(later);
            }
            return true;
        }
        // Fast path: with `c.state` held and no `present_x` mid-submission, all earlier frames
        // are already submitted on the GPU timeline; if no new GPU commands were recorded since
        // then, attach `batch` directly to the latest submitted serial while still holding
        // `c.state` so `queue_signal_fast` cannot overtake it.
        if frame.cmds.is_empty() && c.submitting.load(Ordering::Acquire) == 0 {
            c.signals.frame_submitted(batch);
            drop(st);
            return true;
        }
        let t_flush = timing_enabled().then(Instant::now);
        let flush_cmds = frame.cmds.len();
        let flush_draws = frame.draw_count();
        frame.index = c.present_calls.load(Ordering::Relaxed);
        let mut ph = PhaseSample::default();
        if let Some(actual_sparse) = st.presenter.as_ref().map(|p| p.sparse_va_active()) {
            st = self.reconcile_queued_shaders_for_mode(st, actual_sparse, false);
        }
        if st.presenter.is_none() || st.failed.is_some() {
            c.signals.frame_submitted(batch);
            drop(st);
            return true;
        }
        self.prepare_presenter(&mut st, vk, &mut ph);
        let p = st.presenter.as_mut().expect("checked above");
        // Skip the 64 MiB round-robin texture scan on background flush submits; only upload
        // explicitly dirtied textures so an offscreen flush stays brief.
        self.sync_sampled_textures(p, vk, &mut ph, false);
        let p = st.presenter.as_mut().expect("checked above");
        let uav_writes = self.gpu.take_pending_gpu_uav_writes();
        let uav_guest_writes = self.gpu.take_pending_gpu_uav_guest_writes();
        p.queue_gpu_uav_writes(&uav_writes, &uav_guest_writes);
        match p.submit_offscreen(vk, &frame) {
            Ok(true) => {
                crate::mirror_sync::note_gpu_submit();
                let mirror = p.vram_mirror();
                if mirror.is_enabled() {
                    for canon_hp in mirror.take_newly_demoted_pages() {
                        crate::mirror_sync::keep_pool_page_hot_sync(canon_hp);
                    }
                    let newly_promoted = mirror.take_newly_promoted_rebar_pages();
                    if !newly_promoted.is_empty() {
                        crate::mirror_sync::arm_tier3_for_canonical_pages(&newly_promoted, |hp| unsafe {
                            mirror.sync_tier3_page(hp)
                        });
                    }
                    let gpu_dirty = p.take_submitted_gpu_dirty_pages();
                    if !gpu_dirty.is_empty() {
                        crate::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&gpu_dirty);
                    }
                }
                crate::mirror_sync::advance_completed_gpu_epoch(mirror.completed_epoch());
                c.recorded_draws.fetch_add(frame.draw_count() as u64, Ordering::Relaxed);
                // Attach `batch` while still holding `c.state` so `queue_signal_fast` cannot
                // slip ahead of this batch on the same GPU serial.
                c.signals.frame_submitted(batch);
                drop(st);
                let n = c.signals.stats.flush_submits.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(tf) = t_flush {
                    if n <= 16 || n % 20 == 0 {
                        eprintln!(
                            "[hamlet-d3d12x] flush-submit #{n} f={} cmds={flush_cmds} draws={flush_draws} ms={:.1} (tex={:.1})",
                            frame.index,
                            tf.elapsed().as_secs_f64() * 1e3,
                            ph.textures_us as f64 / 1e3
                        );
                    }
                }
                true
            }
            Ok(false) => {
                drop(st);
                let mut f = c.frame.lock().unwrap();
                let later = std::mem::replace(&mut f.cmds, frame.cmds);
                f.cmds.extend(later);
                c.signals.reopen(batch);
                drop(f);
                c.flush_failures.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(e) => {
                eprintln!("[hamlet-d3d12x] flush-submit failed; live presentation disabled: {e:#}");
                let lost = format!("{e:#}").contains("device has been lost")
                    || e.chain().any(|c| c.downcast_ref::<hamlet_vk::ash::vk::Result>() == Some(&hamlet_vk::ash::vk::Result::ERROR_DEVICE_LOST));
                if lost {
                    let addrs = vk.report_device_fault();
                    if let Some(p) = st.presenter.as_mut() {
                        eprintln!(
                            "[hamlet-d3d12x] mirror-stats final f={} {}",
                            frame.index,
                            format_mirror_diag(p)
                        );
                        eprintln!("{}", p.sparse_va_stats().format_totals());
                        p.report_gpu_markers();
                        for &a in &addrs {
                            eprintln!("[hamlet-vk]   fault address 0x{a:x}: {}", p.describe_device_address(a));
                        }
                        self.log_device_loss_scan(p);
                    }
                }
                st.failed = Some(format!("{e:#}"));
                let fast_exit = lost && exit_on_device_lost_enabled();
                self.gpu.set_vram_mirror_active(false);
                self.gpu.set_sparse_va_active(false);
                if !fast_exit
                    && let Some(p) = st.presenter.as_ref()
                {
                    crate::mirror_sync::flush_and_disarm_all_protections();
                    p.vram_mirror().destroy();
                }
                crate::mirror_sync::set_active_vram_mirror(None);
                *c.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()) = None;
                c.paged_tex_image_excludes.lock().unwrap_or_else(|e| e.into_inner()).clear();
                c.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()).clear();
                c.last_rebar_slab_count.store(0, Ordering::Relaxed);
                if fast_exit {
                    // Avoid blocking inside driver teardown on a lost device before fail-fast exit.
                    std::mem::forget(st.presenter.take());
                } else {
                    st.presenter = None;
                }
                drop(st);
                c.signals.set_progress(None);
                c.signals.frame_submitted(batch);
                c.flush_failures.fetch_add(1, Ordering::Relaxed);
                if fast_exit {
                    self.exit_on_device_lost("flush_submit");
                }
                true
            }
        }
    }

    /// m6 p3c §3.5.1: the page-table scan plus every alias region (adopted or not) that
    /// overlaps one of Hamlet's own mappings.
    fn log_device_loss_scan(&self, p: &VkPresenter) {
        for l in p.page_table_scan() {
            eprintln!("[hamlet-vk] {l}");
        }
        for r in self.gpu.alias_regions() {
            if let Some(o) = hamlet_vk::own_ranges::overlap(r.host_base, r.len) {
                eprintln!(
                    "[hamlet-vk]   ALIAS OVERLAPS OWN MAPPING: guest 0x{:x} host 0x{:x}+0x{:x} adopted={} vs {} 0x{:x}+0x{:x}",
                    r.guest_base, r.host_base, r.len, r.adopted, o.name, o.base, o.len
                );
            }
        }
    }

    fn present_frame_live(
        &self,
        frame: RecordedFrame,
        batch: crate::signals::OpenBatch,
        submit_guard: SubmitGuard<'_>,
    ) -> HResult {
        let c = &self.presentation;
        let t_start = Instant::now();
        let mut ph = PhaseSample::default();
        c.recorded_draws.fetch_add(frame.draw_count() as u64, Ordering::Relaxed);
        let Some(vk) = self.vk.as_deref() else {
            c.signals.frame_submitted(batch);
            drop(submit_guard);
            return S_OK;
        };
        let Some((hinst, hwnd)) = self.window() else {
            c.signals.frame_submitted(batch);
            drop(submit_guard);
            return S_OK;
        };
        let t_lock = Instant::now();
        let mut st = c.state.lock().unwrap();
        ph.lock_wait_us = us(t_lock);
        if timing_enabled() {
            let (et, eb, ec, pm, ps) = c.gap_prof.take();
            ph.exec_total_us = et;
            ph.exec_bvh_us = eb;
            ph.exec_copy_us = ec;
            ph.page_map_us = pm;
            ph.placed_srv_us = ps;
        }
        if st.failed.is_some() {
            c.signals.frame_submitted(batch);
            drop(submit_guard);
            return S_OK;
        }
        if st.presenter.is_some() && st.attached_hwnd != hwnd as usize {
            self.gpu.set_vram_mirror_active(false);
            self.gpu.set_sparse_va_active(false);
            if let Some(p) = st.presenter.as_ref() {
                crate::mirror_sync::flush_and_disarm_all_protections();
                p.vram_mirror().destroy();
            }
            crate::mirror_sync::set_active_vram_mirror(None);
            *c.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()) = None;
            c.paged_tex_image_excludes.lock().unwrap_or_else(|e| e.into_inner()).clear();
            c.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()).clear();
            c.last_rebar_slab_count.store(0, Ordering::Relaxed);
            st.presenter = None; // the title switched windows: re-attach
        }
        if st.presenter.is_none() {
            match VkPresenter::new(vk, hinst, hwnd) {
                Ok(p) => {
                    eprintln!("[hamlet-d3d12x] Vulkan presenter attached to hwnd=0x{:x}", hwnd as usize);
                    if hamlet_vk::hw_rt::hw_rt_enabled() && !p.hw_rt_active() {
                        eprintln!("[hamlet-d3d12x] HW RT unavailable on presenter; falling back to SW BVH");
                        hamlet_spv::set_hw_rt_override(Some(false));
                    }
                    let actual_sparse = p.sparse_va_active();
                    let prev_sparse = sync_sparse_va_compiler_mode(Some(&self.gpu), actual_sparse);
                    st.presenter = Some(p);
                    st.attached_hwnd = hwnd as usize;
                    if prev_sparse != actual_sparse {
                        eprintln!(
                            "[hamlet-d3d12x] sparse VA mode changed at presenter attach (compiler_was={prev_sparse} -> presenter={actual_sparse}); recompiling queued shaders"
                        );
                        st = self.reconcile_queued_shaders_for_mode(st, actual_sparse, true);
                    }
                    // A new presenter starts with an empty compute cache.
                    let again = std::mem::take(&mut st.registered_compute);
                    for (pso, sc, lx, w, compiled_sparse_va) in again {
                        let dk = match &sc {
                            StoredCompute::Weak { disk_key, .. } => Some(*disk_key),
                            StoredCompute::Strong(_) => None,
                        };
                        if let Some(spv) = sc.reload() {
                            st.pending_compute.push(PendingCompute {
                                pso,
                                spirv: spv,
                                local_x: lx,
                                wave: w,
                                disk_key: dk,
                                compiled_sparse_va,
                            });
                        }
                    }
                    st = self.reconcile_queued_shaders_for_mode(st, actual_sparse, false);
                }
                Err(e) => {
                    eprintln!("[hamlet-d3d12x] Vulkan presenter unavailable: {e:#}");
                    st.failed = Some(format!("{e:#}"));
                    c.signals.set_progress(None);
                    c.signals.frame_submitted(batch);
                    drop(submit_guard);
                    return S_OK;
                }
            }
        }
        self.install_flusher();
        start_mem_census();
        if let Some(actual_sparse) = st.presenter.as_ref().map(|p| p.sparse_va_active()) {
            st = self.reconcile_queued_shaders_for_mode(st, actual_sparse, false);
        }
        if st.presenter.is_none() || st.failed.is_some() {
            c.signals.frame_submitted(batch);
            drop(st);
            drop(submit_guard);
            return S_OK;
        }
        self.prepare_presenter(&mut st, vk, &mut ph);
        let p = st.presenter.as_mut().expect("presenter attached above");
        if frame.draw_count() > 256 || p.stats().mesh_draws > 0 {
            c.proactive.mark_3d_active();
        }
        let t = Instant::now();
        self.sync_sampled_textures(p, vk, &mut ph, true);
        ph.textures_us = us(t);
        let t = Instant::now();
        let uav_writes = self.gpu.take_pending_gpu_uav_writes();
        let uav_guest_writes = self.gpu.take_pending_gpu_uav_guest_writes();
        p.queue_gpu_uav_writes(&uav_writes, &uav_guest_writes);
        let presented = p.present_frame(vk, &frame);
        if presented.is_ok() {
            crate::mirror_sync::note_gpu_submit();
            let mirror = p.vram_mirror();
            if mirror.is_enabled() {
                for canon_hp in mirror.take_newly_demoted_pages() {
                    crate::mirror_sync::keep_pool_page_hot_sync(canon_hp);
                }
                let newly_promoted = mirror.take_newly_promoted_rebar_pages();
                if !newly_promoted.is_empty() {
                    crate::mirror_sync::arm_tier3_for_canonical_pages(&newly_promoted, |hp| unsafe {
                        mirror.sync_tier3_page(hp)
                    });
                }
                let gpu_dirty = p.take_submitted_gpu_dirty_pages();
                if !gpu_dirty.is_empty() {
                    crate::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&gpu_dirty);
                }
            }
            crate::mirror_sync::advance_completed_gpu_epoch(mirror.completed_epoch());
        }
        ph.present_frame_us = us(t);
        // Attach this frame's deferred signals to its just-submitted GPU serial while `c.state`
        // is still held, so neither `flush_open_frame` nor a post-`PresentX` `queue_signal_fast`
        // can race with `progress.submitted()`.
        c.signals.frame_submitted(batch);
        drop(submit_guard);
        ph.vk = p.frame_phases();
        ph.total_us = us(t_start);
        ph.draws = frame.draw_count() as u64;
        self.record_timing(frame.index, &ph);
        if timing_config().is_some()
            && (frame.index % 300 == 299 || (frame.index >= 4000 && frame.index % 25 == 24) || hamlet_vk::stop_requested())
        {
            let s = p.stats();
            let san = p.sanitizer_stats();
            let dirty = self.gpu.with_sampled(|t| {
                format!(
                    "{:?} dynamic={} tracked={} tracked_mib={} failed={}",
                    t.dirty_by_via,
                    t.by_key.values().filter(|x| x.dynamic).count(),
                    t.by_key.len(),
                    t.by_key.values().map(|x| x.bytes).sum::<u64>() >> 20,
                    t.by_key.values().filter(|x| x.failed).count()
                )
            });
            let (idx_used, idx_recycled) = self.gpu.texture_index_stats();
            let heaps = vk.format_memory_heaps_mib();
            let (rebar_used_mib, rebar_committed_mib) = self
                .rebar_pool
                .as_ref()
                .map_or((0, 0), |rp| {
                    let (u, c, _) = rp.stats();
                    (u >> 20, c >> 20)
                });
            let mirror_diag = format_mirror_diag(p);
            eprintln!(
                "[hamlet-d3d12x] mem-stats f={} t={:.1} tex_index_used={idx_used} recycled={idx_recycled} evicted={} unmapped_released={} shape_replaces={} frontend_images={} modules_live={} vk_heaps_mib={heaps:?} vram={{{}}} rebar_buf={}/{}MiB host_imports={{{}}} {mirror_diag}",
                frame.index,
                crate::services::diag_clock(),
                self.gpu.evicted_total.load(Ordering::Relaxed),
                self.gpu.unmapped_released.load(Ordering::Relaxed),
                self.gpu.shape_replaces.load(Ordering::Relaxed),
                p.bindless().map_or(0, |b| b.frontend_texture_count()),
                p.shader_modules_created().saturating_sub(p.shader_modules_destroyed()),
                p.vram_summary(),
                rebar_used_mib,
                rebar_committed_mib,
                p.host_imports_summary(),
            );
            eprintln!("{}", p.sparse_va_stats().format_totals());
            eprintln!(
                "[hamlet-d3d12x] presenter-stats f={} compiled_draws={} miss_draws={} miss_dispatches={} dispatches={} indirect_draws={} indirect_dispatches={} indirect_skipped={:?} mesh_draws={} mesh_direct={} mesh_skipped={:?} mesh_pso_plain={} vs_only_draws={} vs_only_built={} sm_suppressed={} earlyz_draws={} earlyz_built={} occ_q={:?} clear_rects={:?} depth_bias={} depth_bounds={:?} ps_w32_flips={:?} sanitized={san:?} ring_full={} pipelines_built={} in_flight={} modules={} padded_imports={} depth_storage_syncs={:?} tex_dirty={dirty} {}",
                frame.index,
                s.compiled_draws,
                s.pipeline_miss_draws,
                s.pipeline_miss_dispatches,
                s.gpu_dispatches,
                s.indirect_draws,
                s.indirect_dispatches,
                s.indirect_skipped,
                s.mesh_draws,
                s.mesh_direct_draws,
                s.mesh_skipped,
                s.mesh_pso_plain_draws,
                s.vs_only_draws,
                p.vs_only_pipelines_built(),
                c.sample_mask_suppressed_draws.load(Ordering::Relaxed),
                s.force_early_z_draws,
                p.force_early_z_built_len(),
                s.occlusion_queries,
                s.partial_rect_clears,
                s.depth_bias_binds,
                s.depth_bounds_binds,
                [
                    crate::gpu::PS_W32_DISAGREEMENTS[0].load(Ordering::Relaxed),
                    crate::gpu::PS_W32_DISAGREEMENTS[1].load(Ordering::Relaxed),
                ],
                san.2,
                p.pipeline_cache_mut().built_len() + p.compute_built_len(),
                p.pipelines_in_flight(),
                p.shader_modules_created(),
                p.page_table().map_or(0, |t| t.padded_regions()),
                s.depth_storage_syncs,
                self.sync_stats_line(&s)
            );
        }
        match presented {
            Ok(n) => {
                let s = p.stats();
                c.presented_frames.store(n, Ordering::Relaxed);
                c.skipped_frames.store(s.skipped_frames, Ordering::Relaxed);
                c.gpu_draws.store(s.gpu_draws, Ordering::Relaxed);
                c.compiled_draws.store(s.compiled_draws, Ordering::Relaxed);
            }
            Err(e) => {
                eprintln!("[hamlet-d3d12x] present failed; live presentation disabled: {e:#}");
                // `vkGetDeviceFaultInfoEXT` is only valid on a lost device (a fence timeout is not
                // one: VUID-vkGetDeviceFaultInfoEXT-device-07336, m6 p3a2 run b6).
                let lost = e.chain().any(|c| c.downcast_ref::<hamlet_vk::ash::vk::Result>() == Some(&hamlet_vk::ash::vk::Result::ERROR_DEVICE_LOST))
                    || format!("{e:#}").contains("device has been lost");
                let fault_addrs = if lost { vk.report_device_fault() } else { Vec::new() };
                if let Some(p) = st.presenter.as_mut() {
                    let s = p.stats();
                    let san = p.sanitizer_stats();
                    eprintln!(
                        "[hamlet-d3d12x] presenter-stats final f={} compiled_draws={} miss_draws={} miss_dispatches={} dispatches={} indirect_draws={} indirect_dispatches={} indirect_skipped={:?} mesh_draws={} mesh_skipped={:?} mesh_pso_plain={} sanitized={san:?} ring_full={} stores(stray, adopted)={:?} oob_stores={} mesh_pipelines_built={}",
                        frame.index,
                        s.compiled_draws,
                        s.pipeline_miss_draws,
                        s.pipeline_miss_dispatches,
                        s.gpu_dispatches,
                        s.indirect_draws,
                        s.indirect_dispatches,
                        s.indirect_skipped,
                        s.mesh_draws,
                        s.mesh_skipped,
                        s.mesh_pso_plain_draws,
                        san.2,
                        p.store_diag_stats(),
                        p.oob_store_stats(),
                        p.pipeline_cache_mut().built_len()
                    );
                    eprintln!(
                        "[hamlet-d3d12x] mirror-stats final f={} {}",
                        frame.index,
                        format_mirror_diag(p)
                    );
                    eprintln!("{}", p.sparse_va_stats().format_totals());
                    // Unfinished indirect work: its arguments live in title memory, readable now.
                    for w in p.report_gpu_markers() {
                        let Some(at) = w.find("args=0x") else { continue };
                        let hex: String = w[at + 7..].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                        let Ok(addr) = u64::from_str_radix(&hex, 16) else { continue };
                        let dw = crate::sys::try_read(addr as usize, 20)
                            .map(|b| b.chunks_exact(4).map(|c| format!("{:#x}", u32::from_le_bytes(c.try_into().unwrap()))).collect::<Vec<_>>().join(","))
                            .unwrap_or_else(|| "unreadable".into());
                        eprintln!("[hamlet-d3d12x]   indirect arguments at 0x{addr:x} now: [{dw}]");
                    }
                    if lost {
                        self.log_device_loss_scan(p);
                    }
                    for &a in &fault_addrs {
                        eprintln!("[hamlet-vk]   fault address 0x{a:x}: {}", p.describe_device_address(a));
                        for l in hamlet_vk::addr_binding::describe(a) {
                            eprintln!("[hamlet-vk]   binding {l}");
                        }
                        // Also as a guest alias: which host range the alias space gave this VA.
                        if let Some(h) = self.gpu.host_of_guest(a) {
                            eprintln!("[hamlet-vk]   fault address 0x{a:x} as a guest alias: host 0x{h:x}");
                        }
                    }
                    if hamlet_vk::addr_binding::enabled() {
                        eprintln!("[hamlet-vk] bound ranges by object type:");
                        for l in hamlet_vk::addr_binding::ranges_summary() {
                            eprintln!("[hamlet-vk] {l}");
                        }
                    }
                }
                st.failed = Some(format!("{e:#}"));
                let fast_exit = lost && exit_on_device_lost_enabled();
                self.gpu.set_vram_mirror_active(false);
                if !fast_exit
                    && let Some(p) = st.presenter.as_ref()
                {
                    crate::mirror_sync::flush_and_disarm_all_protections();
                    p.vram_mirror().destroy();
                }
                crate::mirror_sync::set_active_vram_mirror(None);
                *c.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()) = None;
                c.paged_tex_image_excludes.lock().unwrap_or_else(|e| e.into_inner()).clear();
                c.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()).clear();
                c.last_rebar_slab_count.store(0, Ordering::Relaxed);
                if fast_exit {
                    std::mem::forget(st.presenter.take());
                } else {
                    st.presenter = None;
                }
                c.signals.set_progress(None);
                if fast_exit {
                    drop(st);
                    self.exit_on_device_lost("present");
                }
            }
        }
        S_OK
    }

    /// Fail-fast exit on `VK_ERROR_DEVICE_LOST` when `HAMLET_EXIT_ON_DEVICE_LOST=1`: flushes
    /// stderr (and writes the D3D12 summary report if configured) and exits with
    /// [`DEVICE_LOST_EXIT_CODE`] (`77`). Caller must not hold `self.presentation.state`.
    fn exit_on_device_lost(&self, where_: &str) -> ! {
        use std::io::Write;
        eprintln!(
            "[hamlet-d3d12x] VK_ERROR_DEVICE_LOST in {where_}; HAMLET_EXIT_ON_DEVICE_LOST=1 -> flushing report and exiting with code {DEVICE_LOST_EXIT_CODE}"
        );
        if let Some(p) = crate::exports::report_path() {
            crate::trace::flush();
            let _ = self.write_combined_report(&p);
        }
        crate::services::xtrace_flush();
        let _ = std::io::stderr().flush();
        let _ = std::io::stdout().flush();
        std::process::exit(DEVICE_LOST_EXIT_CODE);
    }

    /// P5 counters (m6 p3c): signal / write queue, flush-submits, copies, textures, views.
    fn sync_stats_line(&self, s: &hamlet_vk::swapchain::PresenterStats) -> String {
        let c = &self.presentation;
        let st = &c.signals.stats;
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let (bc_promoted, bc_destroyed, bc_slots, bc_alive) = self.gpu.bc_stats();
        format!(
            "signals[imm={} def={} gpu={} wait={} age={} loss={}] writes[imm={} def={} gpu={} forced={} fences={}] flush_submits={} flush_failures={} copies[queued={} gpu={} cpu_exec={} fallback={} img={}/skip={}] bc[copies={} b2b={} skip={} promoted={} destroyed={} slots={} alive={}] blit_presents={} tex_redirtied={} null_views={} poison_roots={} adopt_refused_own={} cross_alloc_stops={} own_refusals={} ray_query_skipped={}",
            ld(&st.immediate),
            ld(&st.deferred),
            ld(&st.retired_by_gpu),
            ld(&st.forced_by_wait),
            ld(&st.forced_by_age),
            ld(&st.forced_by_loss),
            ld(&st.writes_immediate),
            ld(&st.writes_deferred),
            ld(&st.writes_retired_by_gpu),
            ld(&st.writes_forced),
            ld(&st.writes_to_fences),
            ld(&st.flush_submits),
            ld(&c.flush_failures),
            ld(&c.gpu_copies_queued),
            s.gpu_copies,
            ld(&c.cpu_copies_at_execute),
            s.copy_fallbacks,
            s.gpu_image_copies,
            s.image_copy_skipped,
            s.bc_copies,
            s.bc_to_bc_copies,
            s.bc_copy_skipped,
            bc_promoted,
            bc_destroyed,
            bc_slots,
            bc_alive,
            s.blit_presents,
            ld(&c.tex_redirtied),
            ld(&self.gpu.null_views_unresolved),
            ld(&self.gpu.poison_roots_unresolved),
            ld(&crate::sys::RUN_OWN_STOPS),
            ld(&crate::sys::RUN_CROSS_ALLOC_STOPS),
            hamlet_vk::own_ranges::refused(),
            ld(&c.ray_query_skipped),
        )
    }

    /// Upload sampled textures whose texels changed since their last upload (or were never
    /// uploaded) into their frontend bindless slots, before the frame that may sample them.
    ///
    /// Content checks walk the tracked set round-robin within [`TEXTURE_CHECK_BUDGET_BYTES`]
    /// per present, so a texture filled after its SRV was created (`CopyIntoSubresource`,
    /// `CopyBufferRegion`, `Map`, DirectStorage, GPU writes) shows up within a few frames.
    /// Textures that keep changing back off. The set's lock is not held while reading or
    /// uploading, so view creation on title threads never waits for the GPU.
    fn sync_paged_tex_image_excludes(
        &self,
        mirror: &hamlet_vk::VramMirrorPool,
        key: u64,
        new_segs: Vec<(u64, u64)>,
    ) {
        let mut map = self
            .presentation
            .paged_tex_image_excludes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.get(&key) == Some(&new_segs) {
            return;
        }
        if let Some(old_segs) = map.remove(&key) {
            for (va, len) in old_segs {
                mirror.unmark_image_excluded_range(va, len);
            }
        }
        if !new_segs.is_empty() {
            for &(va, len) in &new_segs {
                mirror.mark_image_excluded_range(va, len);
            }
            map.insert(key, new_segs);
        }
    }

    fn clear_paged_tex_image_excludes(&self, mirror: &hamlet_vk::VramMirrorPool, key: u64) {
        let old_segs = self
            .presentation
            .paged_tex_image_excludes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        if let Some(old_segs) = old_segs {
            for (va, len) in old_segs {
                mirror.unmark_image_excluded_range(va, len);
            }
        }
    }

    fn sync_sampled_textures(&self, p: &mut VkPresenter, vk: &hamlet_vk::VkContext, ph: &mut PhaseSample, round_robin: bool) {
        // Phase 4A: do NOT run periodic `evict_idle_unreferenced` against `descriptor_ranges`.
        // `descriptor_texture_indices()` only scans `ID3D12DescriptorHeap`s and cannot see
        // descriptors the title copied into its own GPU material tables; evicting mapped placed
        // views after `EVICT_IDLE_PRESENTS` destroyed 12k+ live scene textures in gameplay
        // (black posters/table patches and recycled-index texture corruption).
        //
        // Drain any emergency index-pressure evictions queued by `track_sampled`: default texture
        // first, then the index. The slot reset is queued and applied once no frame in flight reads it.
        let tex_mirror = p.vram_mirror();
        for (key, index) in self.gpu.take_evicted() {
            if tex_mirror.is_enabled() {
                self.clear_paged_tex_image_excludes(&tex_mirror, key);
            }
            let _ = p.reset_frontend_texture(index);
            self.gpu.release_texture_index(key, index);
        }
        let base_budget = upload_budget_bytes(self.presentation.proactive.is_3d_active());
        let has_budget_override = upload_budget_override_mib().is_some();
        let ema_us = self.presentation.tex_sync_ema_us.load(Ordering::Relaxed);
        let vram_ok_for_adaptive = if ema_us < ADAPTIVE_EMA_LIMIT_US
            && self.gpu.with_sampled(|s| s.dirty.len() + s.unmapped_dirty.len() > ADAPTIVE_DIRTY_THRESHOLD)
        {
            !under_vram_pressure(vk)
        } else {
            false
        };
        let (work, caps, unmapped_unload): (Vec<SampledTexture>, UploadCaps, Vec<(u64, u32)>) = self.gpu.with_sampled(|s| {
            // 0. Drain pure page unmaps before Step 1 (`s.dirty`): release fully unmapped paged
            //    textures without spending `DirtyCap` or Phase-1 read slots, and re-enqueue
            //    partially unmapped paged textures onto `s.dirty` (`via="Unmap"`).
            let unmapped_unload = drain_unmapped_dirty(s, &self.texsrc);
            let n = s.order.len();
            let mut out = Vec::new();
            let mut taken = std::collections::HashSet::new();
            // 1. Textures a write was seen for (same frame, whatever their back-off), prioritized
            //    by streaming tier (never-uploaded first, then paged upgrades, then other), within
            //    the per-present upload budget. The rest stay queued, unread, for the next present.
            let mut dirty = std::mem::take(&mut s.dirty);
            sort_dirty_keys(&mut dirty, &s.by_key);
            let caps = resolve_upload_caps(base_budget, has_budget_override, dirty.len(), ema_us, !vram_ok_for_adaptive);
            let mut cap = DirtyCap::with_caps(caps.budget, caps.max_total, caps.max_large);
            let mut rest = Vec::new();
            for key in dirty {
                let Some(t) = s.by_key.get_mut(&key) else { continue };
                if !t.dirty || taken.contains(&key) {
                    continue;
                }
                if t.gpu_owned {
                    t.dirty = false;
                    continue;
                }
                if !cap.take(t.bytes) {
                    rest.push(key);
                    continue;
                }
                taken.insert(key);
                t.dirty = false;
                out.push(t.clone());
            }
            let dirty_saturated = cap.is_saturated();
            rest.append(&mut s.dirty);
            s.dirty = rest;
            // 2. Small dynamic textures (CPU-filled atlases), on their own short back-off and
            //    byte budget, starting at a rotating position so none is starved.
            let mut dyn_keys: Vec<u64> = s.by_key.values().filter(|t| t.dynamic && !taken.contains(&t.key)).map(|t| t.key).collect();
            dyn_keys.sort_unstable();
            if !dyn_keys.is_empty() {
                let start = s.dyn_cursor % dyn_keys.len();
                dyn_keys.rotate_left(start);
            }
            // m6 p3la: atlases that changed within their last few checks (the ones being drawn
            // from right now) go first, every present, outside the rotating budget.
            let mut hot_budget = 0u64;
            for &key in &dyn_keys {
                let Some(t) = s.by_key.get_mut(&key) else { continue };
                if !dynamic_hot(t) || hot_budget >= DYNAMIC_HOT_BUDGET_BYTES {
                    continue;
                }
                t.skip = 0;
                taken.insert(key);
                hot_budget += t.bytes;
                out.push(t.clone());
            }
            let mut dyn_budget = 0u64;
            for key in dyn_keys {
                if taken.contains(&key) {
                    continue;
                }
                let Some(t) = s.by_key.get_mut(&key) else { continue };
                if t.skip > 0 {
                    if t.skip != u32::MAX {
                        t.skip -= 1;
                    }
                    continue;
                }
                if dyn_budget >= DYNAMIC_CHECK_BUDGET_BYTES {
                    break;
                }
                s.dyn_cursor = s.dyn_cursor.wrapping_add(1);
                taken.insert(key);
                dyn_budget += t.bytes;
                out.push(t.clone());
            }
            // 3. Round-robin over the rest within its own byte budget (m6 p3m11: sharing
            //    `budget` with Steps 1 and 2 let hot/dynamic textures hit 64 MiB and starve the
            //    round-robin to 0 iterations). Skipped on background flush submits or whenever
            //    Step 1 already saturated `DirtyCap` (avoiding wasted Phase-1 reads/hashes).
            if round_robin && !dirty_saturated {
                let mut visited = 0;
                let mut rr_budget = 0u64;
                while visited < n && rr_budget < TEXTURE_CHECK_BUDGET_BYTES && out.len() < TEXTURE_UPLOADS_PER_PRESENT * 4 {
                    s.cursor %= n;
                    let key = s.order[s.cursor];
                    s.cursor += 1;
                    visited += 1;
                    let Some(t) = s.by_key.get_mut(&key) else { continue };
                    if t.dynamic || taken.contains(&key) {
                        continue;
                    }
                    if t.skip > 0 {
                        if t.skip != u32::MAX {
                            t.skip -= 1;
                        }
                        continue;
                    }
                    rr_budget += t.bytes;
                    out.push(t.clone());
                }
            }
            (out, caps, unmapped_unload)
        });
        if !unmapped_unload.is_empty() {
            self.gpu.unmapped_released.fetch_add(unmapped_unload.len() as u64, Ordering::Relaxed);
            for (key, index) in unmapped_unload {
                if tex_mirror.is_enabled() {
                    self.clear_paged_tex_image_excludes(&tex_mirror, key);
                }
                let _ = p.reset_frontend_texture(index);
            }
        }
        if work.is_empty() {
            if round_robin {
                update_tex_sync_ema(&self.presentation.tex_sync_ema_us, 0);
            }
            return;
        }
        let sync_base_us = ph.tex_read_us + ph.tex_pack_us + ph.tex_upload_us;
        enum Outcome {
            Gone,
            Unreadable,
            Unchanged,
            /// Hash, packed bytes, the read bytes were all zero.
            Uploaded(u64, u64, bool),
            Failed,
            /// Changed but over this present's upload cap: checked again next present.
            Deferred,
        }
        let mut results: Vec<(u64, Outcome)> = Vec::with_capacity(work.len());
        // Phase 1 (parallel when batch meets count + byte thresholds): check liveness once
        // outside the worker pool (avoiding `reg.live` mutex contention), then gather/read texels
        // and content-hash in descending-size LPT order across the dedicated texture worker pool.
        enum ReadState {
            Gone,
            Unchanged,
            Unreadable,
            Changed { bytes: Vec<u8>, hash: u64 },
        }
        let t_read = Instant::now();
        let alive: Vec<bool> = work
            .iter()
            .map(|t| t.resource.is_none_or(|r| self.resource_state(r as *mut c_void).is_some()))
            .collect();
        let read_one = |i: usize, t: &SampledTexture| -> (ReadState, u64) {
            if !alive[i] {
                return (ReadState::Gone, 0);
            }
            if t.gpu_owned {
                return (ReadState::Unchanged, 0);
            }
            let gpu_dirty_overlap = !t.pages && tex_mirror.is_enabled() && tex_mirror.has_gpu_dirty_in_range(t.ptr, t.bytes);
            if let Some(prev) = t.uploaded_hash
                && !gpu_dirty_overlap
            {
                let stream_hash = if t.pages {
                    self.texsrc.hash_mapped(t.ptr, t.bytes)
                } else {
                    crate::texsrc::hash_host_range(t.ptr as usize, t.bytes as usize).or_else(|| self.texsrc.hash_mapped(t.ptr, t.bytes))
                };
                match stream_hash {
                    None => return (ReadState::Unreadable, 0),
                    Some(h) if h == prev => return (ReadState::Unchanged, t.bytes),
                    Some(_) => {}
                }
            }
            let read = if t.pages {
                self.texsrc.gather(t.ptr, t.bytes)
            } else {
                try_read_with_gpu_dirty_mirror(&tex_mirror, t.ptr, t.bytes, gpu_dirty_overlap)
                    .or_else(|| self.texsrc.gather(t.ptr, t.bytes))
            };
            let Some(bytes) = read else {
                return (ReadState::Unreadable, 0);
            };
            let nbytes = bytes.len() as u64;
            let h = content_hash(&bytes);
            if t.uploaded_hash == Some(h) {
                (ReadState::Unchanged, nbytes)
            } else {
                (ReadState::Changed { bytes, hash: h }, nbytes)
            }
        };
        let (read_count, read_planned_bytes) = work.iter().enumerate().fold((0usize, 0u64), |(c, b), (i, t)| {
            if alive[i] && !t.gpu_owned { (c + 1, b.saturating_add(t.bytes)) } else { (c, b) }
        });
        let workers = tex_worker_count();
        let mut read_states: Vec<(ReadState, u64)> = if should_parallelize_tex(read_count, read_planned_bytes, workers) {
            let mut order: Vec<usize> = (0..work.len()).collect();
            order.sort_unstable_by(|&a, &b| work[b].bytes.cmp(&work[a].bytes));
            let slots: Vec<Mutex<Option<(ReadState, u64)>>> = (0..work.len()).map(|_| Mutex::new(None)).collect();
            crate::bvh::parallel_run_tex(workers, order.len(), &|k| {
                let i = order[k];
                let r = read_one(i, &work[i]);
                *slots[i].lock().unwrap() = Some(r);
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        } else {
            work.iter().enumerate().map(|(i, t)| read_one(i, t)).collect()
        };
        ph.tex_read_us += us(t_read);

        // Phase 2 (sequential, deterministic): apply per-frame upload budget in exact `work` order
        // and collect the textures to pack/detile this frame.
        let mut uploads = 0usize;
        let mut large_uploads = 0usize;
        let mut upload_bytes = 0u64;
        let dump_tiled_on = dump_tiled_dir().is_some();
        let mut to_pack: Vec<(usize, Vec<u8>, u64)> = Vec::new();
        for (i, t) in work.iter().enumerate() {
            let (state, nbytes) = std::mem::replace(&mut read_states[i], (ReadState::Unchanged, 0));
            match state {
                ReadState::Gone => {
                    results.push((t.key, Outcome::Gone));
                }
                ReadState::Unchanged => {
                    if !t.gpu_owned {
                        ph.tex_checked += 1;
                        ph.tex_read_bytes += nbytes;
                        self.texsrc.checks_unchanged.fetch_add(1, Ordering::Relaxed);
                    }
                    results.push((t.key, Outcome::Unchanged));
                }
                ReadState::Unreadable => {
                    ph.tex_checked += 1;
                    self.texsrc.checks_unreadable.fetch_add(1, Ordering::Relaxed);
                    let nlog = self.texsrc.unreadable_logged.fetch_add(1, Ordering::Relaxed);
                    if nlog < 24 || nlog % 2000 == 0 {
                        let q = |a: u64| crate::sys::query_region(a as usize).map(|(s, p, ty, n)| format!("state={s:#x} protect={p:#x} type={ty:#x} region={n:#x}"));
                        let resv = crate::sys::gpu_only_reservation_of(t.ptr as usize);
                        let (lo, hi) = resv.map_or((t.ptr, t.ptr + t.bytes), |(b, l)| (b as u64, (b + l) as u64));
                        eprintln!(
                            "[hamlet-d3d12x] texture-map-context 0x{:x} resv={:x?} {}",
                            t.key,
                            resv,
                            self.texsrc.mapping_context(t.ptr, lo, hi)
                        );
                        eprintln!(
                            "[hamlet-d3d12x] texture 0x{:x} unreadable: ptr=0x{:x} bytes=0x{:x} pages={} ({}; {}x{}x{} m{}) start[{}] end[{}]",
                            t.key,
                            t.ptr,
                            t.bytes,
                            t.pages,
                            t.label,
                            t.width,
                            t.height,
                            t.layers,
                            t.mips,
                            q(t.ptr).unwrap_or_default(),
                            q(t.ptr + t.bytes.saturating_sub(1)).unwrap_or_default()
                        );
                    }
                    results.push((t.key, Outcome::Unreadable));
                }
                ReadState::Changed { bytes, hash } => {
                    ph.tex_checked += 1;
                    ph.tex_read_bytes += nbytes;
                    let large = t.bytes > SMALL_TEXTURE_BYTES;
                    if defer_upload_with_caps(t.bytes, uploads, large_uploads, upload_bytes, caps.budget, caps.max_total, caps.max_large) {
                        self.texsrc.checks_deferred.fetch_add(1, Ordering::Relaxed);
                        ph.tex_deferred += 1;
                        results.push((t.key, Outcome::Deferred));
                        continue;
                    }
                    uploads += 1;
                    large_uploads += large as usize;
                    upload_bytes += t.bytes;
                    crate::services::diag_log(|| {
                        let nonzero = bytes.iter().filter(|&&b| b != 0).count();
                        format!(
                            "tex-upload key={:#x} idx={} ptr={:#x} bytes={:#x} pages={} {}x{}x{} m{} fmt={} tiled={} nonzero={:#x} ({})",
                            t.key, t.index, t.ptr, t.bytes, t.pages, t.width, t.height, t.layers, t.mips, t.dxgi_format, t.plan.is_tiled(), nonzero, t.label
                        )
                    });
                    if dump_tiled_on && t.plan.is_tiled() && bytes.iter().any(|&b| b != 0) {
                        self.dump_tiled(t, &bytes);
                    }
                    to_pack.push((i, bytes, hash));
                }
            }
        }

        // Phase 3 (parallel when batch meets count + byte thresholds): GFX10 detiling & row
        // packing in descending-size LPT order, preserving exact `to_pack` order for upload.
        let t_pack = Instant::now();
        let pack_one = |(i, bytes, hash): (usize, Vec<u8>, u64)| -> (usize, u64, bool, Result<Vec<u8>, String>) {
            let t = &work[i];
            let all_zero = t.bytes <= DYNAMIC_TEXTURE_MAX_BYTES && bytes.iter().all(|&b| b == 0);
            let packed = t.plan.pack(&bytes);
            (i, hash, all_zero, packed)
        };
        let pack_planned_bytes: u64 = to_pack.iter().fold(0u64, |acc, (i, _, _)| acc.saturating_add(work[*i].bytes));
        let packed_items: Vec<(usize, u64, bool, Result<Vec<u8>, String>)> = if should_parallelize_tex(to_pack.len(), pack_planned_bytes, workers) {
            let mut order: Vec<usize> = (0..to_pack.len()).collect();
            order.sort_unstable_by(|&a, &b| work[to_pack[b].0].bytes.cmp(&work[to_pack[a].0].bytes));
            let items_in: Vec<Mutex<Option<(usize, Vec<u8>, u64)>>> = to_pack.into_iter().map(|x| Mutex::new(Some(x))).collect();
            let items_out: Vec<Mutex<Option<(usize, u64, bool, Result<Vec<u8>, String>)>>> = (0..items_in.len()).map(|_| Mutex::new(None)).collect();
            crate::bvh::parallel_run_tex(workers, order.len(), &|k| {
                let idx = order[k];
                if let Some(inp) = items_in[idx].lock().unwrap().take() {
                    let out = pack_one(inp);
                    *items_out[idx].lock().unwrap() = Some(out);
                }
            });
            items_out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        } else {
            to_pack.into_iter().map(pack_one).collect()
        };
        ph.tex_pack_us += us(t_pack);

        // Phase 4 (sequential): hand packed textures to the Vulkan bindless uploader.
        for (i, h, all_zero, packed) in packed_items {
            let t = &work[i];
            let packed = match packed {
                Ok(v) => v,
                Err(e) => {
                    self.texsrc.detile_errors.fetch_add(1, Ordering::Relaxed);
                    if self.presentation.texture_failures_logged.fetch_add(1, Ordering::Relaxed) < 16 {
                        eprintln!("[hamlet-d3d12x] texture 0x{:x} ({}) not packed: {e}", t.key, t.label);
                    }
                    let _ = p.reset_frontend_texture(t.index);
                    results.push((t.key, Outcome::Failed));
                    continue;
                }
            };
            let t_up = Instant::now();
            let dxgi = t.dxgi_format | if t.one_d { hamlet_vk::textures::DXGI_1D_FLAG } else { 0 };
            let packed_len = packed.len() as u64;
            let up = p.upload_frontend_texture_owned(vk, t.index, t.width, t.height, t.mips, t.layers, dxgi, packed);
            ph.tex_upload_us += us(t_up);
            ph.tex_uploads += 1;
            ph.tex_upload_bytes += packed_len;
            match up {
                Ok(()) => {
                    if tex_mirror.is_enabled() && t.pages {
                        let segs = self.texsrc.pool_segments(t.ptr, t.bytes).unwrap_or_default();
                        self.sync_paged_tex_image_excludes(&tex_mirror, t.key, segs);
                    }
                    results.push((t.key, Outcome::Uploaded(h, packed_len, all_zero)));
                }
                Err(e) => {
                    if self.presentation.texture_failures_logged.fetch_add(1, Ordering::Relaxed) < 16 {
                        eprintln!(
                            "[hamlet-d3d12x] texture 0x{:x} ({}x{}x{} m{} DXGI {}) not uploaded: {e:#}",
                            t.key, t.width, t.height, t.layers, t.mips, t.dxgi_format
                        );
                    }
                    let _ = p.reset_frontend_texture(t.index);
                    results.push((t.key, Outcome::Failed));
                }
            }
        }
        let sample_us = (ph.tex_read_us + ph.tex_pack_us + ph.tex_upload_us).saturating_sub(sync_base_us);
        if round_robin || sample_us > 0 {
            update_tex_sync_ema(&self.presentation.tex_sync_ema_us, sample_us);
        }
        let mut gone = Vec::new();
        let mut unload: Vec<(u64, u32)> = Vec::new();
        let mut redirtied = 0u64;
        let mut redo: Vec<u64> = Vec::new();
        let shape = |t: &SampledTexture| (t.ptr, t.width, t.height, t.dxgi_format, t.mips, t.layers, std::sync::Arc::as_ptr(&t.plan) as usize);
        let checked: HashMap<u64, _> = work.iter().map(|t| (t.key, shape(t))).collect();
        self.gpu.with_sampled(|s| {
            for (key, o) in results {
                let Some(t) = s.by_key.get_mut(&key) else { continue };
                if checked.get(&key) != Some(&shape(t)) {
                    continue; // re-registered with another shape meanwhile: check again
                }
                match o {
                    Outcome::Gone => gone.push((key, t.index)),
                    Outcome::Unreadable => {
                        t.failed = true;
                        // Park unreadable paged (`MEM_RESERVE` / unmapped sparse) textures until a
                        // `PageMappings` dirty mark resets `skip = 0`; exponentially back off
                        // non-paged unreadable textures (`6 -> 12 -> 24 -> 60`).
                        t.skip = if t.pages { u32::MAX } else { advance_unreadable_skip(&mut t.unreadable_streak) };
                        // m6 p3la: every page of a paged texture is unmapped (`ClearPageMappingsX`
                        // / a null remap): free its frontend image (the slot reads the default, as
                        // unmapped tiles do). Tracking and index stay: a new mapping marks it dirty
                        // and the next check uploads it again.
                        if t.pages && (t.uploaded_hash.is_some() || t.had_frontend_image) {
                            t.uploaded_hash = None;
                            t.uploads = 0;
                            t.unloaded = true;
                            t.had_frontend_image = false;
                            unload.push((key, t.index));
                        }
                    }
                    Outcome::Unchanged => {
                        t.failed = false;
                        t.unreadable_streak = 0;
                        // Unchanged again: hot dynamic atlases stay 0-latency for 3 checks, back
                        // off to DYNAMIC_COLD_MAX_SKIP, then demote to normal backoff at 30 checks.
                        t.skip = advance_unchanged_skip(&mut t.dynamic, &mut t.unchanged);
                    }
                    Outcome::Uploaded(h, n, zero) => {
                        t.uploaded_hash = Some(h);
                        t.uploads += 1;
                        t.unchanged = 0;
                        t.unreadable_streak = 0;
                        t.failed = false;
                        t.unloaded = false;
                        t.had_frontend_image = true;
                        // Non-paged small textures that are still empty or rewritten after their
                        // first upload are CPU-filled atlases (paged textures already notify via
                        // `PageMappings` dirty marks).
                        t.dynamic = !t.pages && t.bytes <= DYNAMIC_TEXTURE_MAX_BYTES && (zero || t.uploads >= 2);
                        // A large texture rewritten every few frames is checked less often.
                        t.skip = if t.uploads > 8 && !t.dynamic { 60 } else { 0 };
                        s.uploads += 1;
                        s.upload_bytes += n;
                    }
                    Outcome::Failed => {
                        t.failed = true;
                        t.had_frontend_image = false;
                        t.skip = 600;
                        s.upload_failures += 1;
                    }
                    Outcome::Deferred => {
                        // Keep it at the front of the next present's work (m6 p3c P3: a deferred
                        // dirty texture used to lose its mark and wait for the round-robin).
                        t.skip = 0;
                        if !t.dirty {
                            t.dirty = true;
                            redo.push(key);
                        }
                    }
                }
            }
            redirtied += redo.len() as u64;
            s.dirty.append(&mut redo);
            for (key, _) in &gone {
                s.remove_key(*key);
            }
        });
        self.presentation.tex_redirtied.fetch_add(redirtied, Ordering::Relaxed);
        self.gpu.unmapped_released.fetch_add(unload.len() as u64, Ordering::Relaxed);
        for (key, index) in unload {
            if tex_mirror.is_enabled() {
                self.clear_paged_tex_image_excludes(&tex_mirror, key);
            }
            let _ = p.reset_frontend_texture(index);
        }
        for (key, index) in gone {
            if tex_mirror.is_enabled() {
                self.clear_paged_tex_image_excludes(&tex_mirror, key);
            }
            let _ = p.reset_frontend_texture(index);
            // The slot shows the default texture again: its index can serve another texture.
            self.gpu.release_texture_index(key, index);
        }
    }

    /// Phase timers (`HAMLET_PRESENT_TIMING`): slow presents are logged with their breakdown;
    /// every 300 presents a p50 / p95 / max summary of the main phases.
    fn record_timing(&self, frame: u64, s: &PhaseSample) {
        let Some(slow_ms) = timing_config() else { return };
        let mut t = self.presentation.timing.lock().unwrap_or_else(|p| p.into_inner());
        let mut s = *s;
        let now = Instant::now();
        s.gap_us = t.last_end.map_or(0, |e| now.saturating_duration_since(e).as_micros() as u64).saturating_sub(s.total_us);
        t.last_end = Some(now);
        if (s.total_us >= slow_ms * 1000 || s.gap_us >= slow_ms * 1000) && t.slow_logged < 2000 {
            t.slow_logged += 1;
            eprintln!("[hamlet-d3d12x] present-slow f={frame} tid={} {}", present_thread_id(), phase_line(&s));
        }
        t.window.push(s);
        if t.window.len() >= 300 {
            let w = std::mem::take(&mut t.window);
            let stat = |f: &dyn Fn(&PhaseSample) -> u64| {
                let mut v: Vec<u64> = w.iter().map(f).collect();
                v.sort_unstable();
                let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize] as f64 / 1e3;
                format!("{:.1}/{:.1}/{:.1}", q(0.5), q(0.95), *v.last().unwrap() as f64 / 1e3)
            };
            eprintln!(
                "[hamlet-d3d12x] present-timing f={frame} p50/p95/max ms: gap={} total={} tex={} tex_read={} tex_hash={} tex_upload={} present_frame={} fence={} desc_wait={} prepare={} sparse={} record={} pipeline_build={} pipeline_wait={} present={}",
                stat(&|s| s.gap_us),
                stat(&|s| s.total_us),
                stat(&|s| s.textures_us),
                stat(&|s| s.tex_read_us),
                stat(&|s| s.tex_hash_us),
                stat(&|s| s.tex_upload_us),
                stat(&|s| s.present_frame_us),
                stat(&|s| s.vk.fence_wait_us),
                stat(&|s| s.vk.descriptor_wait_us),
                stat(&|s| s.vk.prepare_us),
                stat(&|s| s.vk.sparse_us),
                stat(&|s| s.vk.record_us),
                stat(&|s| s.vk.pipeline_build_us),
                stat(&|s| s.vk.pipeline_wait_us),
                stat(&|s| s.vk.present_us),
            );
        }
    }

    /// Diagnosis (`HAMLET_DUMP_TILED` = directory): the raw bytes of each GFX10-tiled texture at
    /// its latest non-zero upload (overwritten each time), as `<key>.bin` plus `<key>.txt` (desc, layers, mips, plan span), for
    /// offline layout scoring.
    fn dump_tiled(&self, t: &SampledTexture, raw: &[u8]) {
        let Some(dir) = dump_tiled_dir() else { return };
        if self.texsrc.tiled_dumps.fetch_add(1, Ordering::Relaxed) >= 4096 {
            return;
        }
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join(format!("{:016x}.bin", t.key)), raw);
        let _ = std::fs::write(
            dir.join(format!("{:016x}.txt", t.key)),
            format!(
                "{}\nfirst_mip_px={}x{} mips={} layers={} dxgi={} pages={} span={:#x}\n{:?}\n",
                t.label, t.width, t.height, t.mips, t.layers, t.dxgi_format, t.pages, t.bytes, t.plan
            ),
        );
    }

    /// `WaitFrameEventX` pacing: in live mode, hold each call to at least [`FRAME_INTERVAL`]
    /// after the previous one. A FIFO present that already blocked on VSync leaves nothing
    /// to wait for.
    pub(crate) fn pace_frame_event(&self) {
        if self.vk.is_none() {
            return;
        }
        let mut last = self.presentation.pacer.lock().unwrap();
        let now = Instant::now();
        *last = Some(match *last {
            Some(prev) if now < prev + FRAME_INTERVAL => {
                let due = prev + FRAME_INTERVAL;
                std::thread::sleep(due - now);
                due
            }
            // First call, or already late (e.g. VSync blocked): re-anchor, never burst.
            _ => now,
        });
    }

    /// Recompile or purge any queued shaders whose `compiled_sparse_va` disagrees with
    /// `actual_sparse` (e.g., unexpected runtime fallback inside `try_init_sparse`, or an
    /// in-flight `ProactiveCompiler` worker finishing across a mode transition).
    ///
    /// Drops `c.state.lock()` BEFORE calling `self.proxy_of`, `self.gpu.code_copy`, or
    /// `hamlet-spv` compilation, then re-acquires `c.state.lock()` to install reconciled entries
    /// (looping if any additional mismatched entry arrived while unlocked).
    fn reconcile_queued_shaders_for_mode<'a>(
        &'a self,
        mut st: std::sync::MutexGuard<'a, PresentState>,
        actual_sparse: bool,
        mut purge_stale_caches: bool,
    ) -> std::sync::MutexGuard<'a, PresentState> {
        let mut total_rebuilt_gfx = 0usize;
        let mut total_dropped_gfx = 0usize;
        let mut total_rebuilt_cs = 0usize;
        let mut total_dropped_cs = 0usize;
        let mut total_purged_reg = 0usize;
        let mut did_work = false;

        loop {
            let has_mismatch_gfx = st
                .pending_compiled
                .iter()
                .any(|p| p.compiled_sparse_va == Some(!actual_sparse));
            let has_mismatch_cs = st
                .pending_compute
                .iter()
                .any(|c| c.compiled_sparse_va == Some(!actual_sparse));
            if !purge_stale_caches && !has_mismatch_gfx && !has_mismatch_cs {
                break;
            }
            did_work = true;

            if purge_stale_caches {
                total_purged_reg += st.registered_compute.len();
                st.registered_compute.clear();
            }

            let mut mismatch_gfx = Vec::new();
            let mut keep_gfx = Vec::with_capacity(st.pending_compiled.len());
            for prog in st.pending_compiled.drain(..) {
                if prog.compiled_sparse_va == Some(!actual_sparse) {
                    mismatch_gfx.push(prog);
                } else {
                    keep_gfx.push(prog);
                }
            }
            st.pending_compiled = keep_gfx;

            let mut mismatch_cs = Vec::new();
            let mut keep_cs = Vec::with_capacity(st.pending_compute.len());
            for comp in st.pending_compute.drain(..) {
                if comp.compiled_sparse_va == Some(!actual_sparse) {
                    mismatch_cs.push(comp);
                } else {
                    keep_cs.push(comp);
                }
            }
            st.pending_compute = keep_cs;

            let do_purge = std::mem::take(&mut purge_stale_caches);
            // Release `c.state.lock()` before touching `proxy_of`, `gpu.code_copy`, or `hamlet-spv`!
            drop(st);

            if do_purge {
                let keep_variant = hamlet_spv::codegen_variant_for_sparse_va(actual_sparse);
                let _ = self.compile_cache.purge_other_variants(keep_variant);
                let _ = self.compute_cache.purge_other_variants(keep_variant);
            }

            let mut reconciled_gfx = Vec::with_capacity(mismatch_gfx.len());
            for mut prog in mismatch_gfx {
                let Some(o) = self.proxy_of(prog.pso as *const c_void, crate::proxy::iface::PIPELINE_STATE) else {
                    total_dropped_gfx += 1;
                    continue;
                };
                let crate::proxy::ProxyState::Pso(p) = &o.state else {
                    total_dropped_gfx += 1;
                    continue;
                };
                let Some(native) = &p.native else {
                    total_dropped_gfx += 1;
                    continue;
                };
                let vs_va = self.resolve_getpc_va(native.vs_uses_getpc, native.vs_host, native.vs_hash, || {
                    native.with_bytecode(|vs, _| self.gpu.code_copy(vs))
                });
                let ps_va = self.resolve_getpc_va(native.ps_uses_getpc, native.ps_host, native.ps_hash, || {
                    native.with_bytecode(|_, ps| self.gpu.code_copy(ps))
                });
                match self.compile_cache.get_or_compile_program(native, vs_va, ps_va, actual_sparse) {
                    Ok(crate::gpu::CompiledProgram { pair: (vs, fs), subgroup_size }) => {
                        prog.vs = vs;
                        prog.fs = fs;
                        prog.first = crate::gpu::first_stage(prog.first.is_mesh(), subgroup_size);
                        prog.compiled_sparse_va = Some(actual_sparse);
                        reconciled_gfx.push(prog);
                        total_rebuilt_gfx += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "[hamlet-d3d12x] dropping stale pre-attach graphics pso 0x{:x} after sparse-VA mode transition: {e}",
                            prog.pso
                        );
                        total_dropped_gfx += 1;
                    }
                }
            }

            let mut reconciled_cs = Vec::with_capacity(mismatch_cs.len());
            for mut comp in mismatch_cs {
                let Some(o) = self.proxy_of(comp.pso as *const c_void, crate::proxy::iface::PIPELINE_STATE) else {
                    total_dropped_cs += 1;
                    continue;
                };
                let crate::proxy::ProxyState::Pso(p) = &o.state else {
                    total_dropped_cs += 1;
                    continue;
                };
                let Some(native) = &p.compute else {
                    total_dropped_cs += 1;
                    continue;
                };
                let Some(regs) = native.regs() else {
                    total_dropped_cs += 1;
                    continue;
                };
                let code_va = self.resolve_getpc_va(native.cs_uses_getpc, native.cs_host, native.cs_hash, || {
                    native.with_blobs(|cs, _, _, _| self.gpu.code_copy(cs))
                });
                match self.compute_cache.get_or_compile_compute(native, &regs, code_va, actual_sparse) {
                    Ok(crate::gpu::CompiledCompute { spirv, subgroup_size }) => {
                        comp.spirv = spirv;
                        comp.wave = subgroup_size;
                        comp.compiled_sparse_va = Some(actual_sparse);
                        reconciled_cs.push(comp);
                        total_rebuilt_cs += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "[hamlet-d3d12x] dropping stale pre-attach compute pso 0x{:x} after sparse-VA mode transition: {e}",
                            comp.pso
                        );
                        total_dropped_cs += 1;
                    }
                }
            }

            st = self.presentation.state.lock().unwrap();
            st.pending_compiled.extend(reconciled_gfx);
            st.pending_compute.extend(reconciled_cs);
        }

        if did_work {
            eprintln!(
                "[hamlet-d3d12x] sparse-VA mode reconcile: gfx(rebuilt={total_rebuilt_gfx}, dropped={total_dropped_gfx}) cs(rebuilt={total_rebuilt_cs}, dropped={total_dropped_cs}, purged_reg={total_purged_reg})"
            );
        }
        st
    }

    /// Hook for the RDNA 2 -> SPIR-V graphics compiler: register a compiled VS+PS pair for
    /// the PSO proxy `pso`. Draws recorded with that PSO bound then run through it (see
    /// [`hamlet_vk::ShaderPipelineCache`] for the module contract).
    pub fn register_compiled_graphics_shaders(&self, pso: *mut c_void, vs_spirv: Vec<u32>, fs_spirv: Vec<u32>) {
        self.register_compiled_graphics_pipeline(pso, vs_spirv, fs_spirv, GraphicsState::default());
    }

    /// [`Self::register_compiled_graphics_shaders`] with the pipeline's blend / cull / depth
    /// state. Registration is deferred to the next `PresentX` (the presenter is not
    /// re-entrant while it blocks on VSync).
    pub fn register_compiled_graphics_pipeline(&self, pso: *mut c_void, vs_spirv: Vec<u32>, fs_spirv: Vec<u32>, state: GraphicsState) {
        self.register_compiled_program(pso as usize, Arc::new(vs_spirv), Arc::new(fs_spirv), state, hamlet_vk::FirstStage::Vertex, Vec::new(), None, None);
    }

    /// Register a compiled graphics or NGG program (by its `first` stage) whose modules are
    /// shared with the caller, with the passes recorded for it (deferred to the next `PresentX`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_compiled_program(
        &self,
        pso: usize,
        vs: Arc<Vec<u32>>,
        fs: Arc<Vec<u32>>,
        state: GraphicsState,
        first: hamlet_vk::FirstStage,
        variants: Vec<crate::recipes::Variant>,
        disk_key: Option<crate::spirv_disk::Key>,
        compiled_sparse_va: Option<bool>,
    ) {
        let mut st = self.presentation.state.lock().unwrap();
        st.pending_compiled.push(PendingProgram { pso, vs, fs, state, first, variants, disk_key, compiled_sparse_va });
    }

    /// Register a compiled NGG program (`MeshEXT` module, fragment module or empty) for the PSO
    /// proxy `pso` (deferred to the next `PresentX`). Mesh draws with that PSO bound run it, with
    /// the mesh stage requesting `ms_subgroup_size` (`hamlet_spv::CompiledShader::subgroup_size`).
    pub fn register_compiled_mesh_pipeline(&self, pso: *mut c_void, ms_spirv: Vec<u32>, fs_spirv: Vec<u32>, state: GraphicsState, ms_subgroup_size: u32) {
        let first = hamlet_vk::FirstStage::Mesh(crate::gpu::ngg_mesh_stage(ms_subgroup_size));
        self.register_compiled_program(pso as usize, Arc::new(ms_spirv), Arc::new(fs_spirv), state, first, Vec::new(), None, None);
    }

    /// Register a compiled compute program for the PSO proxy `pso` (deferred to the next
    /// `PresentX`, like graphics pipelines). Dispatches recorded with that PSO bound then run it.
    pub fn register_compiled_compute_pipeline(&self, pso: *mut c_void, spirv: Vec<u32>, local_x: u32, wave_size: u32) {
        self.register_compiled_compute_shared(pso as usize, Arc::new(spirv), local_x, wave_size);
    }

    /// [`Self::register_compiled_compute_pipeline`] with a module shared with the caller.
    pub(crate) fn register_compiled_compute_shared(&self, pso: usize, spirv: Arc<Vec<u32>>, local_x: u32, wave_size: u32) {
        self.register_compiled_compute_shared_with_key(pso, spirv, local_x, wave_size, None, None);
    }

    pub(crate) fn register_compiled_compute_shared_with_key(
        &self,
        pso: usize,
        spirv: Arc<Vec<u32>>,
        local_x: u32,
        wave_size: u32,
        disk_key: Option<crate::spirv_disk::Key>,
        compiled_sparse_va: Option<bool>,
    ) {
        let mut st = self.presentation.state.lock().unwrap();
        st.pending_compute.push(PendingCompute { pso, spirv, local_x, wave: wave_size, disk_key, compiled_sparse_va });
    }

    /// Present to `hwnd` instead of the process-wide window (`None` restores it).
    pub fn set_window_override(&self, window: Option<(*mut c_void, *mut c_void)>) {
        *self.presentation.window_override.lock().unwrap() = window.map(|(i, h)| (i as usize, h as usize));
    }

    fn window(&self) -> Option<(*mut c_void, *mut c_void)> {
        match *self.presentation.window_override.lock().unwrap() {
            Some((i, h)) => Some((i as *mut c_void, h as *mut c_void)),
            None => presentation_window(),
        }
    }

    /// Run `f` on the live presenter (e.g. a test's readback), if one is attached.
    pub fn with_presenter<R>(&self, f: impl FnOnce(&mut VkPresenter, &hamlet_vk::VkContext) -> R) -> Option<R> {
        let vk = self.vk.as_deref()?;
        let mut st = self.presentation.state.lock().unwrap();
        st.presenter.as_mut().map(|p| f(p, vk))
    }

    /// Commands recorded for the frame in progress (not yet presented).
    pub fn pending_frame_cmds(&self) -> Vec<RecordedCmd> {
        self.presentation.frame.lock().unwrap().cmds.clone()
    }

    pub fn presented_frames(&self) -> u64 {
        self.presentation.presented_frames.load(Ordering::Relaxed)
    }

    /// Vulkan validation-layer `(errors, warnings)` so far (`(0, 0)` without Vulkan).
    pub fn vvl_counts(&self) -> (u64, u64) {
        self.vk.as_ref().map_or((0, 0), |v| (v.validation.error_count(), v.validation.warning_count()))
    }

    pub fn presentation_report(&self) -> PresentationReport {
        let c = &self.presentation;
        // Snapshot scheduler stats before taking `c.state` so the two locks are never nested.
        let wait64_stats = c.wait64_sched.lock().unwrap_or_else(|e| e.into_inner()).stats();
        let st = c.state.lock().unwrap();
        let ps = st.presenter.as_ref().map(|p| p.stats()).unwrap_or_default();
        let (sampled_textures, texture_uploads, texture_upload_failures, texture_upload_bytes) =
            self.gpu.with_sampled(|s| (s.by_key.len() as u64, s.uploads, s.upload_failures, s.upload_bytes));
        let (texture_dirty_marks, dynamic_textures) = self.gpu.with_sampled(|s| {
            (s.dirty_by_via.iter().map(|(k, v)| (k.to_string(), *v)).collect(), s.by_key.values().filter(|t| t.dynamic).count() as u64)
        });
        let pm = &self.page_mappings;
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        PresentationReport {
            gpu_dispatches: ps.gpu_dispatches,
            skipped_dispatches: ps.skipped_dispatches,
            compute_compiles: ld(&self.compute_cache.compiles),
            compute_compile_failures: ld(&self.compute_cache.failures),
            compute_pipelines_built: st.presenter.as_ref().map_or(0, |p| p.compute_built_len() as u64),
            graphics_compiles: ld(&self.compile_cache.compiles),
            spirv_disk_hits: ld(&self.compile_cache.disk_hits) + ld(&self.compute_cache.disk_hits),
            storage_targets: st.presenter.as_ref().map_or(0, |p| p.storage_target_count() as u64),
            storage_failures: ld(&self.gpu.storage_failures),
            page_mapping_calls: ld(&pm.calls),
            page_mapping_mapped_pages: ld(&pm.mapped_pages),
            page_mapping_unmapped_pages: ld(&pm.unmapped_pages),
            page_mapping_unaliased_pages: ld(&pm.unaliased_pages),
            page_mapping_rejected: ld(&pm.rejected),
            page_remaps_replayed: ps.page_remaps,
            page_table_entries_remapped: ps.remapped_pages,
            page_mapping_virtual_mapped_pages: ld(&pm.virtual_mapped_pages),
            page_mapping_virtual_unmapped_pages: ld(&pm.virtual_unmapped_pages),
            virtual_region_addresses: ld(&self.gpu.virtual_resolved),
            pool_imports: ps.pool_imports,
            unresolved_remap_pages: ps.unresolved_remap_pages,
            indexed_draws: ps.indexed_draws,
            unindexed_fallbacks: ps.unindexed_fallbacks,
            unindexed_reasons: ps.unindexed_reasons,
            sampled_textures,
            texture_uploads,
            texture_upload_failures,
            texture_upload_bytes,
            texture_dirty_marks,
            dynamic_textures,
            pipeline_miss_draws: ps.pipeline_miss_draws,
            pipeline_miss_dispatches: ps.pipeline_miss_dispatches,
            indirect_draws: ps.indirect_draws,
            indirect_dispatches: ps.indirect_dispatches,
            indirect_skipped: ps.indirect_skipped,
            mesh_draws: ps.mesh_draws,
            mesh_skipped: ps.mesh_skipped,
            mesh_pso_plain_draws: ps.mesh_pso_plain_draws,
            mesh_direct_draws: ps.mesh_direct_draws,
            depth_bias_binds: ps.depth_bias_binds,
            depth_bounds_binds: ps.depth_bounds_binds,
            vs_only_draws: ps.vs_only_draws,
            vs_only_pipelines_built: st.presenter.as_ref().map_or(0, |p| p.vs_only_pipelines_built() as u64),
            sample_mask_suppressed_draws: ld(&c.sample_mask_suppressed_draws),
            force_early_z_draws: ps.force_early_z_draws,
            force_early_z_pipelines_built: st.presenter.as_ref().map_or(0, |p| p.force_early_z_built_len() as u64),
            occlusion_queries: ps.occlusion_queries,
            partial_rect_clears: ps.partial_rect_clears,
            ps_w32_disagreements: [
                ld(&crate::gpu::PS_W32_DISAGREEMENTS[0]),
                ld(&crate::gpu::PS_W32_DISAGREEMENTS[1]),
            ],
            indirect_sanitized: st.presenter.as_ref().map_or([0; 3], |p| {
                let (a, b, c) = p.sanitizer_stats();
                [a, b, c]
            }),
            stray_gpu_stores: st.presenter.as_ref().map_or(0, |p| p.store_diag_stats().0),
            adopted_gpu_stores: st.presenter.as_ref().map_or(0, |p| p.store_diag_stats().1),
            pipeline_cache_loaded_bytes: st.presenter.as_ref().map_or(0, |p| p.pipeline_cache_loaded_bytes() as u64),
            shader_modules_created: st.presenter.as_ref().map_or(0, |p| p.shader_modules_created()),
            screenshots: ps.screenshots,
            unresolved_gpu_addresses: self.gpu.unresolved.load(Ordering::Relaxed),
            adopted_memory_runs: self.gpu.adopted.load(Ordering::Relaxed),
            live: st.presenter.is_some(),
            window_attached: self.window().is_some(),
            present_calls: c.present_calls.load(Ordering::Relaxed),
            presented_frames: c.presented_frames.load(Ordering::Relaxed),
            skipped_frames: c.skipped_frames.load(Ordering::Relaxed),
            recorded_draws: c.recorded_draws.load(Ordering::Relaxed),
            gpu_draws: c.gpu_draws.load(Ordering::Relaxed),
            compiled_draws: c.compiled_draws.load(Ordering::Relaxed),
            dropped_cmds: c.dropped_cmds.load(Ordering::Relaxed),
            swapchain_extent: ps.extent,
            swapchain_images: ps.image_count,
            swapchain_recreations: ps.swapchain_recreations,
            fence_signals: {
                let s = &c.signals.stats;
                [ld(&s.immediate), ld(&s.deferred), ld(&s.retired_by_gpu), ld(&s.forced_by_wait), ld(&s.forced_by_age), ld(&s.forced_by_loss)]
            },
            fence_signals_held: c.signals.held(),
            pipe_writes: {
                let s = &c.signals.stats;
                [ld(&s.writes_immediate), ld(&s.writes_deferred), ld(&s.writes_retired_by_gpu), ld(&s.writes_forced), ld(&s.writes_to_fences)]
            },
            wait64_stats,
            flush_submits: ld(&c.signals.stats.flush_submits),
            presenter_flush_submits: ps.flush_submits,
            flush_failures: ld(&c.flush_failures),
            gpu_copies_queued: ld(&c.gpu_copies_queued),
            gpu_copies: ps.gpu_copies,
            cpu_copies_at_execute: ld(&c.cpu_copies_at_execute),
            copy_fallbacks: ps.copy_fallbacks,
            gpu_image_copies: ps.gpu_image_copies,
            image_copy_skipped: ps.image_copy_skipped,
            blit_presents: ps.blit_presents,
            tex_redirtied: ld(&c.tex_redirtied),
            null_views_unresolved: ld(&self.gpu.null_views_unresolved),
            poison_roots_unresolved: ld(&self.gpu.poison_roots_unresolved),
            adopt_refused_own: ld(&crate::sys::RUN_OWN_STOPS),
            adopt_cross_alloc_stops: ld(&crate::sys::RUN_CROSS_ALLOC_STOPS),
            own_range_refusals: hamlet_vk::own_ranges::refused(),
            cmdmem_gpu_stores: st.presenter.as_ref().map_or(0, |p| p.cmdmem_store_stats()),
            ray_query_skipped: ld(&c.ray_query_skipped),
            failure: st.failed.clone(),
        }
    }

    /// Destroy the presenter (waits for the GPU) and keep live presentation off afterwards.
    /// Called before the Vulkan device goes away.
    pub fn shutdown_presentation(&self) {
        // Stop and join proactive PSO compile workers BEFORE locking `c.state` (workers lock
        // `c.state` briefly to push compiled programs).
        self.presentation.proactive.shutdown();
        let w64 = {
            let mut sched = self.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
            let stats = sched.stats();
            // Fire attached pending `Queue::Signal`s and release their add-ref'd fence proxies.
            sched.clear_pending(self);
            stats
        };
        if w64[3] > 0 {
            eprintln!(
                "[hamlet-d3d12x] wait64_stats: deferred={} satisfied={} forced_drains={} segments={}",
                w64[0], w64[1], w64[2], w64[3]
            );
        }
        let mut st = self.presentation.state.lock().unwrap_or_else(|p| p.into_inner());
        st.failed.get_or_insert_with(|| "presentation shut down".to_string());
        if st.presenter.is_some() {
            // Title threads may outlive the presenter: leave no mirror protection armed.
            self.gpu.set_vram_mirror_active(false);
            crate::mirror_sync::flush_and_disarm_all_protections();
        }
        *self.presentation.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.presentation.paged_tex_image_excludes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        crate::bvh::clear_registered_evicted_hw_blas();
        self.presentation.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.presentation.last_rebar_slab_count.store(0, Ordering::Relaxed);
        let p = st.presenter.take();
        drop(st);
        drop(p);
        self.gpu.set_vram_mirror_active(false);
        self.gpu.set_sparse_va_active(false);
        crate::mirror_sync::set_active_vram_mirror(None);
        crate::mirror_sync::set_gpu_epoch_mode(false);
    }
}

#[cfg(test)]
mod p2_dynamic_tests {
    use super::*;

    #[test]
    fn dynamic_texture_demotes_after_unchanged_threshold() {
        let mut dynamic = true;
        let mut unchanged = 0u32;
        // First 3 unchanged checks keep skip == 0 (hot glyph atlas).
        for i in 1..4 {
            let skip = advance_unchanged_skip(&mut dynamic, &mut unchanged);
            assert!(dynamic, "still dynamic at unchanged={i}");
            assert_eq!(skip, 0, "hot skip at unchanged={i}");
        }
        // Checks 4..29 back off up to DYNAMIC_COLD_MAX_SKIP (4).
        for i in 4..DYNAMIC_DEMOTE_UNCHANGED {
            let skip = advance_unchanged_skip(&mut dynamic, &mut unchanged);
            assert!(dynamic, "still dynamic at unchanged={i}");
            assert!(skip > 0 && skip <= DYNAMIC_COLD_MAX_SKIP, "cold skip={skip} at unchanged={i}");
        }
        // Check 30 demotes `dynamic` to false and switches to UNCHANGED_MAX_SKIP (60).
        let skip = advance_unchanged_skip(&mut dynamic, &mut unchanged);
        assert!(!dynamic, "must demote at unchanged={DYNAMIC_DEMOTE_UNCHANGED}");
        assert_eq!(skip, UNCHANGED_MAX_SKIP);
    }

    #[test]
    fn submit_recorded_ex_respects_boundary_flag_and_trailing_compute_barrier() {
        let rt = D3D12XRuntime::new(false, None).unwrap();
        let disp = RecordedCmd::Dispatch { x: 1, y: 1, z: 1 };

        // Same-queue segment split with allow_boundary_barrier=false: no GpuBarrier injected.
        rt.submit_recorded_ex(&[disp.clone()], true);
        rt.submit_recorded_ex(&[disp.clone()], false);
        assert_eq!(
            rt.pending_frame_cmds().iter().filter(|c| matches!(c, RecordedCmd::GpuBarrier)).count(),
            0,
            "allow_boundary_barrier=false must not inject GpuBarrier"
        );

        // Trailing ComputeBarrier already flushes compute: no GpuBarrier upgrade even when true.
        rt.submit_recorded_ex(&[RecordedCmd::ComputeBarrier], true);
        rt.submit_recorded_ex(&[disp.clone()], true);
        assert_eq!(
            rt.pending_frame_cmds().iter().filter(|c| matches!(c, RecordedCmd::GpuBarrier)).count(),
            0,
            "trailing ComputeBarrier must not be upgraded to GpuBarrier"
        );

        // Unflushed dispatch with allow_boundary_barrier=true still injects GpuBarrier.
        rt.submit_recorded_ex(&[disp], true);
        assert_eq!(
            rt.pending_frame_cmds().iter().filter(|c| matches!(c, RecordedCmd::GpuBarrier)).count(),
            1,
            "unflushed dispatch with allow_boundary_barrier=true must inject GpuBarrier"
        );
    }

    #[test]
    fn proactive_queue_prioritizes_compute_and_throttles_in_3d() {
        let mut q = ProactiveQueue::default();
        q.graphics.push_back(0x100);
        q.compute.push_back(0x200);
        q.compute.push_back(0x201);
        q.graphics.push_back(0x101);

        // Compute PSOs pop before graphics.
        assert_eq!(q.pop_next(false), Some((0x200, true)));
        assert_eq!(q.pop_next(false), Some((0x201, true)));
        assert_eq!(q.running, 2);

        // Once 3D is active, running == PROACTIVE_3D_MAX_WORKERS (2) throttles further pops.
        assert_eq!(q.pop_next(true), None);
        // During loading (in_3d=false), up to PROACTIVE_LOAD_WORKERS (4) can run concurrently.
        assert_eq!(q.pop_next(false), Some((0x100, false)));
        assert_eq!(q.pop_next(false), Some((0x101, false)));
        assert_eq!(q.running, 4);
    }

    #[test]
    fn upload_budget_defaults_to_64_mib_and_honors_env_override() {
        assert_eq!(resolve_upload_budget_bytes(false, None, None), DEFAULT_UPLOAD_BUDGET_BYTES);
        assert_eq!(resolve_upload_budget_bytes(true, None, None), DEFAULT_3D_UPLOAD_BUDGET_BYTES);
        assert_eq!(DEFAULT_UPLOAD_BUDGET_BYTES, 64 << 20);
        assert_eq!(DEFAULT_3D_UPLOAD_BUDGET_BYTES, 64 << 20);
        // Explicit env overrides apply to both pre-3D and active 3D, with MIB taking precedence over MB.
        assert_eq!(resolve_upload_budget_bytes(true, Some(24), None), 24 << 20);
        assert_eq!(resolve_upload_budget_bytes(false, Some(12), None), 12 << 20);
        assert_eq!(resolve_upload_budget_bytes(true, None, Some(20)), 20 << 20);
        assert_eq!(resolve_upload_budget_bytes(true, Some(8), Some(20)), 8 << 20);
    }

    #[test]
    fn parallel_tex_threshold_keeps_small_batches_inline() {
        assert!(!should_parallelize_tex(16, 8 << 20, 1));
        assert!(!should_parallelize_tex(PARALLEL_TEX_MIN_COUNT - 1, 4 << 20, 4));
        assert!(!should_parallelize_tex(PARALLEL_TEX_MIN_COUNT, PARALLEL_TEX_MIN_BYTES - 1, 4));
        assert!(should_parallelize_tex(PARALLEL_TEX_MIN_COUNT, PARALLEL_TEX_MIN_BYTES, 2));
        assert!(should_parallelize_tex(12, 4 << 20, 8));
    }

    #[test]
    fn budget_deferral_bounds_3d_dirty_cap_without_starving_large_textures() {
        let budget = resolve_upload_budget_bytes(true, None, None);
        let mut cap = DirtyCap::new(budget);
        // 16 x 4 MiB fits the 64 MiB 3D budget; the 17th is deferred for the next present.
        for _ in 0..16 {
            assert!(cap.take(4 << 20));
        }
        assert!(!cap.take(4 << 20));
        assert!(defer_upload(4 << 20, 16, 16, 64 << 20, budget));
        // A single 80 MiB texture still uploads on its own frame so newly loaded textures never starve.
        let mut giant = DirtyCap::new(budget);
        assert!(giant.take(80 << 20));
        assert!(!giant.take(SMALL_TEXTURE_BYTES));
        assert!(!defer_upload(80 << 20, 0, 0, 0, budget));
        assert!(defer_upload(SMALL_TEXTURE_BYTES, 1, 1, 80 << 20, budget));
    }

    fn dummy_sampled(key: u64, ptr: u64, pages: bool, uploads: u32, failed: bool, last_touch: u64, index: u32) -> SampledTexture {
        SampledTexture {
            key,
            index,
            resource: None,
            ptr,
            pages,
            width: 64,
            height: 64,
            mips: 1,
            layers: 1,
            dxgi_format: 28,
            one_d: false,
            last_touch,
            row_pitch: 256,
            bytes: 2 * crate::texsrc::MAP_PAGE,
            plan: Arc::new(crate::texsrc::UploadPlan::Linear(Vec::new())),
            shape_sig: key,
            label: Arc::from("test"),
            uploaded_hash: (uploads > 0).then_some(0x1234),
            uploads,
            failed,
            skip: 0,
            unchanged: 0,
            unreadable_streak: 0,
            gpu_owned: false,
            dirty: true,
            dynamic: false,
            unloaded: false,
            had_frontend_image: uploads > 0,
        }
    }

    #[test]
    fn unmapped_dirty_separation_unloads_full_unmaps_and_redirties_partial_unmaps() {
        let texsrc = crate::texsrc::TexSourceState::default();
        let page = vec![0x5Au8; crate::texsrc::MAP_PAGE as usize];
        let mut s = crate::gpu::SampledTextures::default();

        // Key 1: paged, previously uploaded, fully unmapped -> unloaded immediately without entering s.dirty.
        let mut t1 = dummy_sampled(1, 0x1_0000_0000, true, 1, false, 10, 101);
        t1.dirty = true;
        s.insert(t1);
        // Key 2: paged, never uploaded, fully unmapped -> parked (skip=MAX) without unloading.
        let mut t2 = dummy_sampled(2, 0x1_0010_0000, true, 0, false, 10, 102);
        t2.dirty = false;
        s.insert(t2);
        // Key 3: paged, partially mapped (page 0 mapped, page 1 unmapped) -> re-enqueued to s.dirty (via="Unmap").
        let mut t3 = dummy_sampled(3, 0x1_0020_0000, true, 1, false, 10, 103);
        t3.dirty = false;
        s.insert(t3);
        texsrc.record_mapping(0x1_0020_0000, 1, Some(page.as_ptr() as u64), false);
        // Key 4: paged, unmap superseded (removed from unmapped_dirty_set) -> untouched by drain.
        let mut t4 = dummy_sampled(4, 0x1_0030_0000, true, 1, false, 10, 104);
        t4.dirty = true;
        s.insert(t4);

        s.unmapped_dirty.extend([1, 2, 3, 4]);
        s.unmapped_dirty_set.extend([1, 2, 3]); // 4 was removed by a later remap

        let unload = drain_unmapped_dirty(&mut s, &texsrc);
        assert_eq!(unload, vec![(1, 101)]);

        let e1 = &s.by_key[&1];
        assert_eq!(e1.skip, u32::MAX);
        assert!(!e1.dirty);
        assert_eq!(e1.uploaded_hash, None);
        assert_eq!(e1.uploads, 0);
        assert!(e1.unloaded);
        assert!(!e1.had_frontend_image);

        let e2 = &s.by_key[&2];
        assert_eq!(e2.skip, u32::MAX);
        assert!(!e2.unloaded);

        let e3 = &s.by_key[&3];
        assert!(e3.dirty);
        assert_eq!(e3.skip, 0);
        assert!(s.dirty.contains(&3));
        assert_eq!(s.dirty_by_via.get("Unmap"), Some(&1));

        let e4 = &s.by_key[&4];
        assert!(e4.dirty);
        assert_eq!(e4.uploads, 1);
        assert!(e4.had_frontend_image);
    }

    #[test]
    fn dirty_priority_sorts_by_tier_then_last_touch_desc() {
        let mut by_key = HashMap::new();
        // Tier 2: non-paged uploaded (last_touch=999) and failed never-uploaded (last_touch=500).
        by_key.insert(10, dummy_sampled(10, 0x1000, false, 2, false, 999, 10));
        by_key.insert(11, dummy_sampled(11, 0x2000, true, 0, true, 500, 11));
        // Tier 1: paged streaming upgrades (last_touch=50 and 150).
        by_key.insert(20, dummy_sampled(20, 0x3000, true, 1, false, 50, 20));
        by_key.insert(21, dummy_sampled(21, 0x4000, true, 3, false, 150, 21));
        // Tier 0: never uploaded and not failed (last_touch=20 and 80).
        by_key.insert(30, dummy_sampled(30, 0x5000, true, 0, false, 20, 30));
        by_key.insert(31, dummy_sampled(31, 0x6000, false, 0, false, 80, 31));

        let mut dirty = vec![10, 20, 999 /* missing */, 11, 30, 21, 31];
        sort_dirty_keys(&mut dirty, &by_key);
        assert_eq!(dirty, vec![31, 30, 21, 20, 10, 11]);
    }

    #[test]
    fn adaptive_upload_caps_scale_only_when_backlog_ema_and_vram_allow() {
        let base = DEFAULT_UPLOAD_BUDGET_BYTES;
        let def = UploadCaps { budget: base, max_total: MAX_TOTAL_UPLOADS_PER_PRESENT, max_large: TEXTURE_UPLOADS_PER_PRESENT };
        // At or below 512 dirty -> defaults.
        assert_eq!(resolve_upload_caps(base, false, 512, 4_000, false), def);
        // Backlog > 512, EMA < 12 ms, no VRAM pressure -> scaled up to 1024 / 384 / 96 MiB.
        assert_eq!(
            resolve_upload_caps(base, false, 513, 11_999, false),
            UploadCaps { budget: 96 << 20, max_total: 1024, max_large: 384 }
        );
        // EMA >= 12 ms -> defaults.
        assert_eq!(resolve_upload_caps(base, false, 1000, 12_000, false), def);
        // VRAM pressure -> defaults.
        assert_eq!(resolve_upload_caps(base, false, 1000, 4_000, true), def);
        // Explicit HAMLET_TEX_UPLOAD_BUDGET_MIB override is preserved even while counts scale.
        assert_eq!(
            resolve_upload_caps(32 << 20, true, 1000, 4_000, false),
            UploadCaps { budget: 32 << 20, max_total: 1024, max_large: 384 }
        );
        assert_eq!(
            resolve_upload_caps(128 << 20, true, 1000, 4_000, false),
            UploadCaps { budget: 128 << 20, max_total: 1024, max_large: 384 }
        );

        // Rolling EMA responds smoothly to samples.
        let ema = AtomicU64::new(0);
        assert_eq!(update_tex_sync_ema(&ema, 4_000), 4_000);
        assert_eq!(update_tex_sync_ema(&ema, 20_000), 8_000);
        assert_eq!(update_tex_sync_ema(&ema, 20_000), 11_000);
        assert_eq!(update_tex_sync_ema(&ema, 20_000), 13_250);

        // DirtyCap saturation reports accurately with adaptive caps: hitting max_large alone
        // does not saturate while total count and byte budget still admit small textures.
        let mut cap = DirtyCap::with_caps(96 << 20, 1024, 384);
        assert!(!cap.is_saturated());
        for _ in 0..384 {
            assert!(cap.take(SMALL_TEXTURE_BYTES + 1));
        }
        assert!(!cap.take(SMALL_TEXTURE_BYTES + 1));
        assert!(!cap.is_saturated(), "max_large alone must not block small textures or round-robin");
        assert!(cap.take(SMALL_TEXTURE_BYTES));
    }

    #[test]
    fn non_paged_unreadable_backs_off_exponentially_independently_of_unchanged() {
        let mut streak = 0u8;
        assert_eq!(advance_unreadable_skip(&mut streak), 6);
        assert_eq!(advance_unreadable_skip(&mut streak), 12);
        assert_eq!(advance_unreadable_skip(&mut streak), 24);
        assert_eq!(advance_unreadable_skip(&mut streak), UNCHANGED_MAX_SKIP);
        assert_eq!(advance_unreadable_skip(&mut streak), UNCHANGED_MAX_SKIP);
        // Independent from `unchanged`: resetting streak restarts backoff at 6.
        streak = 0;
        assert_eq!(advance_unreadable_skip(&mut streak), 6);
    }

    #[test]
    fn bound_extent_from_uses_tightest_registered_range_and_uav_queue_never_drops() {
        let gpu = crate::gpu::GpuMemory::default();
        gpu.set_vram_mirror_active(true);

        // Register a 1 MiB heap and a tighter 128 KiB placed resource inside it.
        let heap_base = 0x4000_0000u64;
        let res_base = heap_base + 0x2_0000;
        gpu.register_range(heap_base, 1 << 20);
        gpu.register_range(res_base, 128 << 10);

        // Inside the placed resource: returns remaining extent of the 128 KiB resource, NOT 1 MiB.
        assert_eq!(gpu.bound_extent_from(res_base), 128 << 10);
        assert_eq!(gpu.bound_extent_from(res_base + 0x1000), (128 << 10) - 0x1000);
        // Outside the placed resource but inside the heap: returns remaining extent of the heap.
        assert_eq!(gpu.bound_extent_from(heap_base + 0x1_0000), (1 << 20) - 0x1_0000);
        // Unmapped address falls back to 64 KiB.
        assert_eq!(gpu.bound_extent_from(0x7000_0000), hamlet_vk::page_table::GUEST_PAGE_SIZE);

        // Verify `note_gpu_uav_write_range` does not silently drop entries past 4096.
        for i in 0..5000u64 {
            gpu.note_gpu_uav_write_range(0x5000_0000 + i * 4096, 4096);
        }
        let drained = gpu.take_pending_gpu_uav_writes();
        assert_eq!(drained.len(), 5000, "UAV write queue must never silently drop entries past 4096");
    }

    #[test]
    fn try_read_with_gpu_dirty_mirror_reads_noaccess_vram_gpu_dirty_page() {
        let vk = hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .unwrap();
        let mirror = hamlet_vk::VramMirrorPool::new_with_config(
            &vk,
            hamlet_vk::VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        assert!(mirror.is_enabled());

        const P: usize = hamlet_vk::page_table::GUEST_PAGE_SIZE as usize;
        let alloc = crate::sys::HostAlloc::new(P).expect("HostAlloc 64K");
        let host_va = alloc.ptr() as u64;
        let canon_hp = host_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
        let mut init = vec![0x11u8; P];
        init[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        unsafe { std::ptr::copy_nonoverlapping(init.as_ptr(), alloc.ptr(), P) };

        let _ = mirror.mirror_full_host_pages(host_va, &init, &|_| vec![770]);
        // Simulate GPU overwrite of slice 0 in VRAM + PAGE_NOACCESS arming on slice 0.
        let mut gpu_slice0 = vec![0x99u8; 4096];
        gpu_slice0[0..4].copy_from_slice(&0xB16B_00B5u32.to_le_bytes());
        let _ = mirror.mirror_host_range(host_va, &gpu_slice0, &|_| vec![770], &|_| None);
        let dirty = mirror.mark_gpu_write_range(host_va, 4096);
        assert_eq!(dirty, vec![(canon_hp, 0x0001)]);
        crate::mirror_sync::arm_gpu_dirty_noaccess_for_pages(&dirty);

        // Plain `sys::try_read` returns None because slice 0 is PAGE_NOACCESS.
        assert!(crate::sys::try_read(host_va as usize, P).is_none());

        // `try_read_with_gpu_dirty_mirror` must succeed and return live GPU bytes!
        let got = try_read_with_gpu_dirty_mirror(&mirror, host_va, P as u64, true)
            .expect("GPU-dirty PAGE_NOACCESS texture must remain readable");
        assert_eq!(got.len(), P);
        assert_eq!(u32::from_le_bytes(got[0..4].try_into().unwrap()), 0xB16B_00B5);
        assert_eq!(got[4096], 0x11);

        crate::mirror_sync::disarm_all_for_canonical_page(canon_hp);
        mirror.destroy();
        vk.validation.assert_clean().unwrap();
    }
}
