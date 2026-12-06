//! Background pipeline compilation and the disk-backed `VkPipelineCache`.
//!
//! `vkCreateGraphicsPipelines` / `vkCreateComputePipelines` run on [`WORKERS`] worker threads
//! (lowest priority), never on the `PresentX` thread. Every build goes through one shared
//! `VkPipelineCache` created without `EXTERNALLY_SYNCHRONIZED`, so concurrent builds need no
//! host synchronisation. Shader modules are created once per distinct SPIR-V module and reused
//! by every pipeline that uses it ([`ModuleCache`]).
//!
//! The presenter submits a job the first time a pipeline key is needed and keeps recording; a
//! draw or dispatch whose pipeline is not ready after the frame's small wait budget is skipped
//! (see `swapchain.rs`). [`PipelineCompileMode::Sync`] waits without limit (tests,
//! `HAMLET_SYNC_PIPELINE_COMPILE=1`).
//!
//! ## Disk cache (`<cache root>\v1\pipeline_cache.bin`)
//! A 64-byte header (magic `HMLTCACH`, format 1, kind 2, vendor / device / driver version and
//! `pipelineCacheUUID` of the physical device, blob length), the `vkGetPipelineCacheData` blob
//! and a CRC-32 of the blob. A file whose header, CRC or the blob's own
//! `VkPipelineCacheHeaderVersionOne` does not match this device is ignored (and replaced on the
//! next save). Saves write `pipeline_cache.bin.tmp.<pid>` and rename it over the old file; they
//! run on a worker 5 s after the last finished build, and at shutdown / process exit
//! ([`flush_all_disk_caches`]). `HAMLET_PIPELINE_CACHE=0` turns the disk caches off. The root
//! is `HAMLET_CACHE_DIR`, else `<parent of HAMLET_PLS_DIR>\cache`.

use crate::pipeline::{self, FirstStage, GraphicsState, PassFormats};
use ash::vk;
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// Stack size for worker threads that call into the Vulkan driver's shader/PSO compiler
/// (`vkCreateComputePipelines` / `vkCreateGraphicsPipelines`): AMD's LLVM backend overflows
/// Windows' default 2 MiB thread stack when cold-compiling large compute shaders.
pub const COMPILER_WORKER_STACK_BYTES: usize = 16 << 20;

/// Default worker threads building pipelines (`HAMLET_COMPILE_WORKERS`, 1..=32). Measured in m6
/// p3a3 d12: NGG mesh pipelines take 1.4 to 2.6 s each in LLPC, so 4 workers left ~963 builds
/// queued 250 frames into 3D; the 9800X3D has 16 hardware threads.
pub const WORKERS: usize = 8;

/// Worker count: `HAMLET_COMPILE_WORKERS` or [`WORKERS`].
pub fn worker_count() -> usize {
    std::env::var("HAMLET_COMPILE_WORKERS").ok().and_then(|v| v.parse().ok()).unwrap_or(WORKERS).clamp(1, 32)
}

/// Default maximum concurrent non-urgent compile workers while live 3D frames are running
/// (`HAMLET_COMPILE_WORKERS_3D`, 1..=32).
pub const WORKERS_3D: usize = 2;

/// Live 3D non-urgent worker cap: `HAMLET_COMPILE_WORKERS_3D` or [`WORKERS_3D`].
pub fn worker_count_3d() -> usize {
    std::env::var("HAMLET_COMPILE_WORKERS_3D").ok().and_then(|v| v.parse().ok()).unwrap_or(WORKERS_3D).clamp(1, 32)
}
/// Default per-frame time the present thread may wait for pipelines (`HAMLET_PIPELINE_WAIT_MS`).
pub const DEFAULT_WAIT_MS: u64 = 4;
/// A mid-run checkpoint save is attempted this long after the last finished build once at
/// least [`SAVE_MIN_DIRTY`] pipelines compiled (clean exit always saves even a single build).
const SAVE_QUIET: Duration = Duration::from_secs(60);
const SAVE_MIN_DIRTY: u64 = 16;
/// While builds keep running (a large cold backlog), checkpoint at most this often once at
/// least [`SAVE_MIN_DIRTY_BUSY`] pipelines compiled so a multi-gigabyte cache rewrite never
/// stalls active gameplay every few seconds.
const SAVE_BUSY: Duration = Duration::from_secs(180);
const SAVE_MIN_DIRTY_BUSY: u64 = 64;

/// How `PresentX` treats a pipeline that is still being built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCompileMode {
    /// Wait until it is built (deterministic; tests and `HAMLET_SYNC_PIPELINE_COMPILE=1`).
    Sync,
    /// Wait at most this long per frame in total, then skip the work that needs it.
    Async { wait_per_frame: Duration },
}

static DEFAULT_MODE: Mutex<Option<PipelineCompileMode>> = Mutex::new(None);

/// Process-wide default for presenters created afterwards (overrides the environment).
pub fn set_default_compile_mode(mode: PipelineCompileMode) {
    *DEFAULT_MODE.lock().unwrap_or_else(|p| p.into_inner()) = Some(mode);
}

/// `HAMLET_SYNC_PIPELINE_COMPILE=1` → sync; else [`set_default_compile_mode`]; else async
/// with `HAMLET_PIPELINE_WAIT_MS` (default [`DEFAULT_WAIT_MS`]). Unit tests of this crate are sync.
pub fn default_compile_mode() -> PipelineCompileMode {
    if std::env::var("HAMLET_SYNC_PIPELINE_COMPILE").is_ok_and(|v| v == "1") {
        return PipelineCompileMode::Sync;
    }
    if let Some(m) = *DEFAULT_MODE.lock().unwrap_or_else(|p| p.into_inner()) {
        return m;
    }
    if cfg!(test) {
        return PipelineCompileMode::Sync;
    }
    let ms = std::env::var("HAMLET_PIPELINE_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_WAIT_MS);
    PipelineCompileMode::Async { wait_per_frame: Duration::from_millis(ms) }
}

/// `<root>\v1` of the disk caches (`None` = off: `HAMLET_PIPELINE_CACHE=0` or no root known).
pub fn cache_dir() -> Option<PathBuf> {
    if cfg!(test) || std::env::var("HAMLET_PIPELINE_CACHE").is_ok_and(|v| v == "0") {
        return None;
    }
    let root = match std::env::var_os("HAMLET_CACHE_DIR") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HAMLET_PLS_DIR")?).parent()?.join("cache"),
    };
    Some(root.join("v1"))
}

// ---------------------------------------------------------------------------------------------
// CRC-32 (IEEE 802.3, reflected), shared with the SPIR-V pack in hamlet-d3d12x.
// ---------------------------------------------------------------------------------------------

fn crc_table() -> &'static [u32; 256] {
    static T: OnceLock<[u32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    })
}

/// CRC-32 of `data` (the zlib / PNG polynomial; `crc32(b"123456789") == 0xCBF43926`).
pub fn crc32(data: &[u8]) -> u32 {
    let t = crc_table();
    !data.iter().fold(!0u32, |c, &b| t[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8))
}

/// Write `bytes` to `path` atomically: `<path>.tmp.<pid>`, flush, rename over `path`.
/// Write `parts` sequentially into a temp file beside `path`, sync, and atomically rename
/// without concatenating large blobs in memory.
pub fn atomic_write_parts(path: &std::path::Path, parts: &[&[u8]]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp.{}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    {
        let mut f = std::fs::File::create(&tmp)?;
        for part in parts {
            f.write_all(part)?;
        }
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

pub fn atomic_write(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    atomic_write_parts(path, &[bytes])
}

// ---------------------------------------------------------------------------------------------
// Pipeline-cache file
// ---------------------------------------------------------------------------------------------

const MAGIC: &[u8; 8] = b"HMLTCACH";
const FORMAT: u32 = 1;
const KIND_VK_CACHE: u32 = 2;
const HEADER: usize = 64;

/// The physical-device identity a cache file must match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub vendor: u32,
    pub device: u32,
    pub driver: u32,
    pub uuid: [u8; 16],
}

impl DeviceIdentity {
    pub fn of(props: &vk::PhysicalDeviceProperties) -> Self {
        Self { vendor: props.vendor_id, device: props.device_id, driver: props.driver_version, uuid: props.pipeline_cache_uuid }
    }
}

pub fn encode_cache_header(id: &DeviceIdentity, blob_len: usize) -> [u8; HEADER] {
    let mut hdr = [0u8; HEADER];
    hdr[0..8].copy_from_slice(MAGIC);
    hdr[8..12].copy_from_slice(&FORMAT.to_le_bytes());
    hdr[12..16].copy_from_slice(&KIND_VK_CACHE.to_le_bytes());
    hdr[24..28].copy_from_slice(&id.vendor.to_le_bytes());
    hdr[28..32].copy_from_slice(&id.device.to_le_bytes());
    hdr[32..36].copy_from_slice(&id.driver.to_le_bytes());
    hdr[40..56].copy_from_slice(&id.uuid);
    hdr[56..64].copy_from_slice(&(blob_len as u64).to_le_bytes());
    hdr
}

/// Header + blob + CRC.
pub fn encode_cache_file(id: &DeviceIdentity, blob: &[u8]) -> Vec<u8> {
    let hdr = encode_cache_header(id, blob.len());
    let mut out = Vec::with_capacity(HEADER + blob.len() + 4);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(blob);
    out.extend_from_slice(&crc32(blob).to_le_bytes());
    out
}

/// The blob of a cache file written for `id`, or why it is rejected.
pub fn decode_cache_file<'a>(id: &DeviceIdentity, file: &'a [u8]) -> Result<&'a [u8], &'static str> {
    if file.len() < HEADER + 4 || &file[..8] != MAGIC {
        return Err("not a cache file");
    }
    let u32_at = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap());
    if u32_at(8) != FORMAT || u32_at(12) != KIND_VK_CACHE {
        return Err("format or kind differs");
    }
    if u32_at(24) != id.vendor || u32_at(28) != id.device {
        return Err("other GPU");
    }
    if u32_at(32) != id.driver {
        return Err("other driver version");
    }
    if file[40..56] != id.uuid {
        return Err("pipeline-cache UUID differs");
    }
    let len = u64::from_le_bytes(file[56..64].try_into().unwrap()) as usize;
    if file.len() != HEADER + len + 4 {
        return Err("truncated");
    }
    let blob = &file[HEADER..HEADER + len];
    if crc32(blob) != u32_at(HEADER + len) {
        return Err("CRC mismatch");
    }
    // The driver blob's own VkPipelineCacheHeaderVersionOne.
    if blob.len() >= 32 {
        let b = |o: usize| u32::from_le_bytes(blob[o..o + 4].try_into().unwrap());
        if b(0) < 32 || b(4) != vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32 || b(8) != id.vendor || b(12) != id.device || blob[16..32] != id.uuid {
            return Err("driver blob header differs");
        }
    } else if !blob.is_empty() {
        return Err("driver blob too short");
    }
    Ok(blob)
}

/// The shared `VkPipelineCache` and where it is saved.
struct DiskCache {
    device: ash::Device,
    cache: std::sync::RwLock<vk::PipelineCache>,
    path: Option<PathBuf>,
    id: DeviceIdentity,
    /// Bytes loaded from disk at startup (> 0 means warm cache).
    loaded_bytes: usize,
    /// Builds finished since the last save that likely added new driver ISA to the cache.
    dirty: AtomicU64,
    /// Slow (`>= SLOW_SAVE_US`) gameplay builds finished since the last save, eligible for a
    /// quiet background checkpoint even when a warm cache was loaded.
    slow_dirty: AtomicU64,
    /// `true` while a `JobKind::Save` is queued or executing on a worker (cleared unconditionally
    /// when the job finishes so concurrent builds never latch checkpoints off).
    save_pending: AtomicBool,
    /// Total completed pipeline builds in this session.
    builds_done: AtomicU64,
    /// `true` once the large warm `VkPipelineCache` has been destroyed after startup prebuild
    /// drained and replaced by an empty delta cache (never overwrite the full warm file on disk).
    warm_released: AtomicBool,
    saving: Mutex<()>,
    destroyed: AtomicBool,
}

impl DiskCache {
    fn save(&self) {
        let Some(path) = &self.path else { return };
        let _g = self.saving.lock().unwrap_or_else(|p| p.into_inner());
        // Never overwrite the warm on-disk `pipeline_cache.bin` when diagnostic `HAMLET_PIPE_STATS=1`
        // is active or after the pool has been destroyed.
        if crate::pipe_stats_enabled()
            || self.destroyed.load(Ordering::Acquire)
            || self.dirty.swap(0, Ordering::AcqRel) == 0
        {
            return;
        }
        let saved_slow = self.slow_dirty.swap(0, Ordering::AcqRel);
        let restore_slow = || {
            if saved_slow > 0 {
                self.slow_dirty.fetch_add(saved_slow, Ordering::Relaxed);
            }
        };
        let t = Instant::now();
        let cache_guard = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let cache = *cache_guard;
        if cache == vk::PipelineCache::null() {
            restore_slow();
            return;
        }
        let merged = self.warm_released.load(Ordering::Acquire);
        let blob = if merged {
            // Opt-in low-RAM mode released the in-memory warm cache: merge the live delta cache
            // back into the existing on-disk warm blob so newly compiled gameplay pipelines
            // persist without ever clobbering the warm file with a tiny delta-only cache.
            let Ok(existing) = std::fs::read(path) else {
                eprintln!("[hamlet-vk] pipeline cache merge skipped: unable to read {}", path.display());
                restore_slow();
                return;
            };
            let Ok(warm_blob) = decode_cache_file(&self.id, &existing) else {
                eprintln!("[hamlet-vk] pipeline cache merge skipped: existing file invalid");
                restore_slow();
                return;
            };
            let info = vk::PipelineCacheCreateInfo::default().initial_data(warm_blob);
            let temp = match unsafe { self.device.create_pipeline_cache(&info, None) } {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("[hamlet-vk] pipeline cache merge skipped (create): {e}");
                    restore_slow();
                    return;
                }
            };
            let res = unsafe { self.device.merge_pipeline_caches(temp, &[cache]) }
                .and_then(|()| unsafe { self.device.get_pipeline_cache_data(temp) });
            unsafe { self.device.destroy_pipeline_cache(temp, None) };
            match res {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[hamlet-vk] pipeline cache merge failed: {e}");
                    restore_slow();
                    return;
                }
            }
        } else {
            match unsafe { self.device.get_pipeline_cache_data(cache) } {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[hamlet-vk] vkGetPipelineCacheData failed: {e}");
                    restore_slow();
                    return;
                }
            }
        };
        drop(cache_guard);
        let hdr = encode_cache_header(&self.id, blob.len());
        let crc = crc32(&blob).to_le_bytes();
        match atomic_write_parts(path, &[&hdr, &blob, &crc]) {
            Ok(()) => eprintln!(
                "[hamlet-vk] pipeline cache saved{}: {} KiB in {:.1} ms",
                if merged { " (merged)" } else { "" },
                blob.len() >> 10,
                t.elapsed().as_secs_f64() * 1e3
            ),
            Err(e) => {
                restore_slow();
                eprintln!("[hamlet-vk] pipeline cache not saved ({}): {e}", path.display());
            }
        }
    }

    /// Save any real cache misses, then destroy the large warm `VkPipelineCache` and replace it
    /// with a tiny empty delta cache to reclaim `~762 MiB` of AMD driver heap RAM (opt-in via
    /// `HAMLET_RELEASE_WARM_CACHE=1`; subsequent saves merge the delta back into disk).
    fn release_warm_cache(&self) {
        if self.loaded_bytes == 0 || self.warm_released.load(Ordering::Acquire) {
            return;
        }
        self.save();
        let _g = self.saving.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) || self.warm_released.swap(true, Ordering::AcqRel) {
            return;
        }
        let Ok(empty) = (unsafe { self.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }) else {
            self.warm_released.store(false, Ordering::Release);
            return;
        };
        let old = {
            let mut w = self.cache.write().unwrap_or_else(|p| p.into_inner());
            std::mem::replace(&mut *w, empty)
        };
        if old != vk::PipelineCache::null() {
            unsafe { self.device.destroy_pipeline_cache(old, None) };
        }
        eprintln!(
            "[hamlet-vk] released warm VkPipelineCache ({} KiB) after {} builds; switched to merge-on-save delta cache",
            self.loaded_bytes >> 10,
            self.builds_done.load(Ordering::Relaxed)
        );
    }
}

/// Whether the loaded warm `VkPipelineCache` should be released after startup prebuild drains.
/// Default is `false` (retain warm cache so combat / gameplay pipelines hit shared ISA fragments
/// and persist cleanly to `pipeline_cache.bin`); opt in on low-RAM hosts with
/// `HAMLET_RELEASE_WARM_CACHE=1` (overridden by `HAMLET_KEEP_WARM_CACHE=1` or `HAMLET_PREBUILD=0`).
pub(crate) fn parse_release_warm_cache(
    release_val: Option<&str>,
    keep_val: Option<&str>,
    prebuild_val: Option<&str>,
) -> bool {
    release_val.is_some_and(|v| v == "1")
        && !keep_val.is_some_and(|v| v == "1")
        && !prebuild_val.is_some_and(|v| v == "0")
}

/// Minimum single-pipeline compile time (µs) that justifies checkpointing a loaded warm cache
/// once the compile pool goes quiet, so multi-second newly discovered gameplay shaders are never
/// lost on abrupt exit.
const SLOW_SAVE_US: u64 = 2_000_000;
const SLOW_SAVE_QUIET: Duration = Duration::from_secs(5);
const SLOW_SAVE_COOLDOWN: Duration = Duration::from_secs(30);

/// Whether a finished pipeline build likely added new driver ISA to `VkPipelineCache`.
pub(crate) fn build_dirties_cache(loaded_bytes: usize, create_us: u64) -> bool {
    loaded_bytes == 0 || create_us >= 30_000
}

/// Whether a loaded warm cache should enqueue a background checkpoint for newly compiled slow
/// (`>= 2 s`) gameplay shaders once workers have gone quiet.
pub(crate) fn should_save_warm_slow(
    slow_dirty: u64,
    in_flight: usize,
    quiet_for: Option<Duration>,
    since_last_save: Duration,
    save_queued: bool,
) -> bool {
    slow_dirty > 0
        && !save_queued
        && in_flight == 0
        && quiet_for.is_some_and(|e| e >= SLOW_SAVE_QUIET)
        && since_last_save >= SLOW_SAVE_COOLDOWN
}

static SAVERS: Mutex<Vec<Weak<DiskCache>>> = Mutex::new(Vec::new());

/// Save every live pipeline cache now (process exit). Each save runs on a helper thread and is
/// given at most `timeout`, so a wedged driver cannot hold up the exit.
pub fn flush_all_disk_caches(timeout: Duration) {
    let live: Vec<Arc<DiskCache>> = SAVERS.lock().unwrap_or_else(|p| p.into_inner()).iter().filter_map(Weak::upgrade).collect();
    for c in live {
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("hamlet-pso-save".into()).spawn(move || {
            c.save();
            let _ = tx.send(());
        });
        let _ = rx.recv_timeout(timeout);
    }
}

// ---------------------------------------------------------------------------------------------
// Shader modules
// ---------------------------------------------------------------------------------------------

/// FNV-1a over the words, mixed with the length (module identity).
fn words_key(w: &[u32]) -> (u64, usize) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in w {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h, w.len())
}

/// One shared `VkShaderModule` and its users.
#[derive(Default)]
struct ModuleEntry {
    module: OnceLock<Result<vk::ShaderModule, String>>,
    /// Builds using the module right now (changed under the cache lock).
    in_use: AtomicU32,
    /// [`module_clock_ms`] when the last build using it finished.
    last_used_ms: AtomicU64,
}

type ModuleCell = Arc<ModuleEntry>;

/// One `VkShaderModule` per distinct SPIR-V module, created on first use (validation and
/// driver front-end work happen once per module, not once per pipeline), and destroyed once no
/// build has used it for [`module_idle_ms`] (m6 p3h: the driver keeps about 2.4 MiB of host
/// memory per live module; keeping all of them for the run held about 5.5 GiB).
#[derive(Default)]
struct ModuleCache {
    map: Mutex<HashMap<(u64, usize), ModuleCell>>,
    created: AtomicU64,
    destroyed: AtomicU64,
    last_sweep_ms: AtomicU64,
}

/// `HAMLET_MODULE_TRANSIENT=1` (m6 p3h experiment): every build creates its own modules and
/// destroys them once its pipeline exists.
pub fn modules_transient() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_MODULE_TRANSIENT").is_ok_and(|v| v == "1"))
}

/// `HAMLET_MODULE_IDLE_S` (default 5; 0 = keep every module for the run): how long a shared
/// module may sit unused before it is destroyed.
pub fn module_idle_ms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_MODULE_IDLE_S").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(5) * 1000)
}

fn module_clock_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// The modules one build uses: shared cells are released (and idle ones swept) on drop;
/// transient modules are destroyed.
struct ModuleUse<'a> {
    cache: &'a ModuleCache,
    device: &'a ash::Device,
    cells: Vec<ModuleCell>,
    transient: Vec<vk::ShaderModule>,
}

impl<'a> ModuleUse<'a> {
    fn new(cache: &'a ModuleCache, device: &'a ash::Device) -> Self {
        Self { cache, device, cells: Vec::new(), transient: Vec::new() }
    }

    /// The module for `words`, and whether this call created it.
    fn get(&mut self, words: &[u32]) -> (Result<vk::ShaderModule, String>, bool) {
        let device = self.device;
        if modules_transient() {
            self.cache.created.fetch_add(1, Ordering::Relaxed);
            let info = vk::ShaderModuleCreateInfo::default().code(words);
            return match unsafe { device.create_shader_module(&info, None) } {
                Ok(m) => {
                    self.transient.push(m);
                    (Ok(m), true)
                }
                Err(e) => (Err(format!("vkCreateShaderModule failed: {e}")), true),
            };
        }
        let cell = {
            let mut map = self.cache.map.lock().unwrap_or_else(|p| p.into_inner());
            let cell = map.entry(words_key(words)).or_default().clone();
            cell.in_use.fetch_add(1, Ordering::AcqRel);
            cell
        };
        let mut created = false;
        let r = cell
            .module
            .get_or_init(|| {
                created = true;
                self.cache.created.fetch_add(1, Ordering::Relaxed);
                let info = vk::ShaderModuleCreateInfo::default().code(words);
                unsafe { device.create_shader_module(&info, None) }.map_err(|e| format!("vkCreateShaderModule failed: {e}"))
            })
            .clone();
        self.cells.push(cell);
        (r, created)
    }
}

impl Drop for ModuleUse<'_> {
    fn drop(&mut self) {
        for m in self.transient.drain(..) {
            unsafe { self.device.destroy_shader_module(m, None) };
        }
        let now = module_clock_ms();
        if self.cells.is_empty() {
            return;
        }
        {
            let _map = self.cache.map.lock().unwrap_or_else(|p| p.into_inner());
            for c in self.cells.drain(..) {
                c.last_used_ms.store(now, Ordering::Release);
                c.in_use.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.cache.sweep(self.device, now);
    }
}

impl ModuleCache {
    /// Destroy modules no build has used for [`module_idle_ms`] (at most once a second).
    fn sweep(&self, device: &ash::Device, now: u64) {
        let idle = module_idle_ms();
        if idle == 0 {
            return;
        }
        let last = self.last_sweep_ms.load(Ordering::Relaxed);
        if now < last + 1000 || self.last_sweep_ms.compare_exchange(last, now, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            return;
        }
        let mut gone = Vec::new();
        self.map.lock().unwrap_or_else(|p| p.into_inner()).retain(|_, c| {
            let keep = c.in_use.load(Ordering::Acquire) > 0 || now < c.last_used_ms.load(Ordering::Acquire) + idle || c.module.get().is_none();
            if !keep {
                gone.push(c.clone());
            }
            keep
        });
        for c in gone {
            if let Some(Ok(m)) = c.module.get() {
                unsafe { device.destroy_shader_module(*m, None) };
                self.destroyed.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn destroy(&self, device: &ash::Device) {
        for (_, c) in self.map.lock().unwrap_or_else(|p| p.into_inner()).drain() {
            if let Some(Ok(m)) = c.module.get() {
                unsafe { device.destroy_shader_module(*m, None) };
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Jobs and workers
// ---------------------------------------------------------------------------------------------

/// One pipeline to build.
pub(crate) enum JobKind {
    Graphics {
        layout: vk::PipelineLayout,
        pass: PassFormats,
        topology: vk::PrimitiveTopology,
        vs: Arc<Vec<u32>>,
        fs: Arc<Vec<u32>>,
        gs: Option<Vec<u32>>,
        state: GraphicsState,
        /// `vs` is a `MeshEXT` module when this is a mesh stage; `fs` may be empty then.
        first: FirstStage,
        /// Inject `EarlyFragmentTests` into `fs` (`SetPixelShaderDepthForceZOrderX`, m6 p3m14a).
        force_early_z: bool,
        label: String,
    },
    Compute {
        layout: vk::PipelineLayout,
        spirv: Arc<Vec<u32>>,
        local_x: u32,
        wave: u32,
        label: String,
    },
    /// Save the disk cache (no result).
    Save,
    /// Release the warm `VkPipelineCache` after startup prebuild drains (no result).
    ReleaseWarmCache,
}

/// A finished build.
pub(crate) struct Done {
    pub ticket: u64,
    pub result: Result<vk::Pipeline, String>,
    /// Worker time: modules (validation + creation of the ones this build created) and the
    /// `vkCreate*Pipelines` call.
    pub module_us: u64,
    pub create_us: u64,
}

/// SPIR-V word threshold above which a pipeline build is classified as "heavy".
/// Giant 200k-350k-word shaders take 10-50 s each in the driver compiler; capping how many
/// workers can build them concurrently keeps fast-lane workers free for small/medium shaders
/// (tonemap, post-process, 4K blit, UI, geometry) so they never starve behind heavy builds.
const HEAVY_WORDS: usize = 80_000;

/// `HAMLET_COMPILE_PRIORITY=1`: build small pipelines first, at most `workers - 2` heavy ones at
/// a time. Off by default (m6 p3d): every run with it on (d11, d13, d14) lost the device in 3D,
/// none of the seven FIFO runs that reached 3D (d3, d5-d10) did.
fn compile_priority_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_COMPILE_PRIORITY").is_ok_and(|v| v == "1"))
}

fn job_words(job: &JobKind) -> usize {
    match job {
        JobKind::Save | JobKind::ReleaseWarmCache => 0,
        JobKind::Compute { spirv, .. } => spirv.len(),
        JobKind::Graphics { vs, fs, gs, .. } => vs.len() + fs.len() + gs.as_ref().map_or(0, Vec::len),
    }
}

fn job_is_save(job: &JobKind) -> bool {
    matches!(job, JobKind::Save | JobKind::ReleaseWarmCache)
}

/// Min-heap wrapper ordering `Save` first, then urgent blocking jobs, then smallest SPIR-V word count, then FIFO ticket.
struct PrioritizedJob {
    is_save: bool,
    urgent: bool,
    words: usize,
    ticket: u64,
    job: JobKind,
}

impl PrioritizedJob {
    fn new(ticket: u64, job: JobKind) -> Self {
        Self { is_save: job_is_save(&job), urgent: false, words: job_words(&job), ticket, job }
    }

    fn key(&self) -> (u8, u8, usize, u64) {
        (u8::from(!self.is_save), u8::from(!self.urgent), self.words, self.ticket)
    }
}

impl PartialEq for PrioritizedJob {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for PrioritizedJob {}

impl PartialOrd for PrioritizedJob {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrioritizedJob {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // BinaryHeap is a max-heap, so invert comparison to pop the smallest key first.
        other.key().cmp(&self.key())
    }
}

struct Queue {
    light: BinaryHeap<PrioritizedJob>,
    heavy: BinaryHeap<PrioritizedJob>,
    shutdown: bool,
    /// Total jobs taken by a worker and not finished yet.
    running: usize,
    /// Heavy jobs (`words >= HEAVY_WORDS`) currently running.
    running_heavy: usize,
    /// Maximum concurrent heavy jobs so fast-lane workers stay available for light jobs.
    max_heavy: usize,
    /// Smallest-first with the heavy cap (`HAMLET_COMPILE_PRIORITY=1`); FIFO otherwise.
    prioritize: bool,
    /// `true` once live 3D rendering has begun: caps non-urgent concurrency to `max_3d_workers`.
    in_3d: bool,
    /// Maximum concurrent workers for non-urgent jobs while `in_3d` is `true`.
    max_3d_workers: usize,
}

impl Queue {
    fn new(workers: usize) -> Self {
        Self::with_order(workers, compile_priority_enabled())
    }

    fn with_order(workers: usize, prioritize: bool) -> Self {
        let max_heavy = if workers <= 2 { 1 } else { workers - 2 };
        Self {
            light: BinaryHeap::new(),
            heavy: BinaryHeap::new(),
            shutdown: false,
            running: 0,
            running_heavy: 0,
            max_heavy,
            prioritize,
            in_3d: false,
            max_3d_workers: worker_count_3d(),
        }
    }

    fn push(&mut self, ticket: u64, job: JobKind) {
        self.push_with(ticket, job, false);
    }

    /// `low`: a build queued ahead of its first use (m6 p3g). In FIFO order such builds run
    /// after every build a draw or dispatch is waiting for, among themselves in submission
    /// order; [`Self::bump`] moves one up when its pipeline is needed.
    fn push_with(&mut self, ticket: u64, job: JobKind, low: bool) {
        let mut item = PrioritizedJob::new(ticket, job);
        if !self.prioritize {
            // FIFO (saves first): pipelines build in the order the title first used them.
            item.words = usize::from(low);
            self.light.push(item);
            return;
        }
        if !item.is_save && item.words >= HEAVY_WORDS {
            self.heavy.push(item);
        } else {
            self.light.push(item);
        }
    }

    fn pop_next(&mut self) -> Option<(u64, JobKind, bool)> {
        let throttled = self.in_3d && self.running >= self.max_3d_workers;
        if let Some(top) = self.light.peek() {
            if !throttled || top.is_save || top.urgent {
                if let Some(item) = self.light.pop() {
                    self.running += 1;
                    return Some((item.ticket, item.job, false));
                }
            }
        }
        if !throttled && self.running_heavy < self.max_heavy {
            if let Some(item) = self.heavy.pop() {
                self.running += 1;
                self.running_heavy += 1;
                return Some((item.ticket, item.job, true));
            }
        }
        None
    }

    /// Give a queued low-priority build the priority of a build that is needed now (FIFO
    /// order only; no-op when it already runs, finished, or was never low).
    fn bump(&mut self, ticket: u64) {
        if self.prioritize || !self.light.iter().any(|j| j.ticket == ticket && j.words != 0) {
            return;
        }
        let mut items = std::mem::take(&mut self.light).into_vec();
        for j in &mut items {
            if j.ticket == ticket {
                j.words = 0;
            }
        }
        self.light = BinaryHeap::from(items);
    }

    /// Promote a queued build that the presenter is actively blocking on ahead of every
    /// non-urgent queued build (both FIFO and prioritized modes; pulls from `heavy` if needed).
    fn bump_urgent(&mut self, ticket: u64) {
        if self.light.iter().any(|j| j.ticket == ticket && !j.urgent) {
            let mut items = std::mem::take(&mut self.light).into_vec();
            for j in &mut items {
                if j.ticket == ticket {
                    j.urgent = true;
                }
            }
            self.light = BinaryHeap::from(items);
            return;
        }
        if self.heavy.iter().any(|j| j.ticket == ticket) {
            let items = std::mem::take(&mut self.heavy).into_vec();
            let mut keep = Vec::with_capacity(items.len());
            for mut j in items {
                if j.ticket == ticket {
                    j.urgent = true;
                    self.light.push(j);
                } else {
                    keep.push(j);
                }
            }
            self.heavy = BinaryHeap::from(keep);
        }
    }

    fn clear(&mut self) {
        self.light.clear();
        self.heavy.clear();
    }

    fn in_flight(&self) -> usize {
        self.light.len() + self.heavy.len() + self.running
    }
}

struct Shared {
    queue: Mutex<Queue>,
    queue_cv: Condvar,
    done: Mutex<Vec<Done>>,
    done_cv: Condvar,
    modules: ModuleCache,
    disk: Arc<DiskCache>,
    last_done: Mutex<Option<Instant>>,
    pipe_exec: Option<ash::khr::pipeline_executable_properties::Device>,
}

/// Builds pipelines on [`WORKERS`] threads against one shared `VkPipelineCache`.
pub(crate) struct CompilePool {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    next_ticket: u64,
    device: ash::Device,
    /// Last time a save was queued.
    last_save: Instant,
    /// Bytes of the cache file loaded at creation (0 = cold).
    pub loaded_bytes: usize,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
}

impl CompilePool {
    /// Create the shared cache (seeded from disk when a valid file exists) and the workers.
    pub(crate) fn new(
        device: &ash::Device,
        id: DeviceIdentity,
        pipe_exec: Option<ash::khr::pipeline_executable_properties::Device>,
    ) -> anyhow::Result<Self> {
        let path = cache_dir().map(|d| d.join("pipeline_cache.bin"));
        let mut loaded_bytes: usize = 0;
        let cache = if crate::pipe_stats_enabled() {
            // Diagnostic `HAMLET_PIPE_STATS=1`: never load or mutate `pipeline_cache.bin`.
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?
        } else {
            let mut file_bytes: Vec<u8> = Vec::new();
            let mut initial_range: Option<std::ops::Range<usize>> = None;
            if let Some(p) = &path {
                if let Some(dir) = p.parent() {
                    // Temp files of earlier saves that never got renamed.
                    if let Ok(rd) = std::fs::read_dir(dir) {
                        for e in rd.flatten() {
                            if e.file_name().to_string_lossy().starts_with("pipeline_cache.bin.tmp.") {
                                let _ = std::fs::remove_file(e.path());
                            }
                        }
                    }
                }
                let t = Instant::now();
                match std::fs::read(p) {
                    Ok(bytes) => match decode_cache_file(&id, &bytes) {
                        Ok(blob) => {
                            let start = blob.as_ptr() as usize - bytes.as_ptr() as usize;
                            let len = blob.len();
                            initial_range = Some(start..start + len);
                            loaded_bytes = len;
                            file_bytes = bytes;
                            eprintln!(
                                "[hamlet-vk] pipeline cache loaded: {} KiB in {:.1} ms ({})",
                                len >> 10,
                                t.elapsed().as_secs_f64() * 1e3,
                                p.display()
                            );
                        }
                        Err(why) => eprintln!("[hamlet-vk] pipeline cache {} ignored: {why}", p.display()),
                    },
                    Err(_) => eprintln!("[hamlet-vk] pipeline cache cold (no {})", p.display()),
                }
            }
            let initial: &[u8] = initial_range.as_ref().map_or(&[], |r| &file_bytes[r.clone()]);
            let info = vk::PipelineCacheCreateInfo::default().initial_data(initial);
            match unsafe { device.create_pipeline_cache(&info, None) } {
                Ok(c) => c,
                Err(e) if !initial.is_empty() => {
                    eprintln!("[hamlet-vk] pipeline cache data rejected by the driver ({e}); starting empty");
                    loaded_bytes = 0;
                    unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?
                }
                Err(e) => return Err(e.into()),
            }
        };
        let disk = Arc::new(DiskCache {
            device: device.clone(),
            cache: std::sync::RwLock::new(cache),
            path,
            id,
            loaded_bytes,
            dirty: AtomicU64::new(0),
            slow_dirty: AtomicU64::new(0),
            save_pending: AtomicBool::new(false),
            builds_done: AtomicU64::new(0),
            warm_released: AtomicBool::new(false),
            saving: Mutex::new(()),
            destroyed: AtomicBool::new(false),
        });
        SAVERS.lock().unwrap_or_else(|p| p.into_inner()).push(Arc::downgrade(&disk));
        let n = worker_count();
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::new(n)),
            queue_cv: Condvar::new(),
            done: Mutex::new(Vec::new()),
            done_cv: Condvar::new(),
            modules: ModuleCache::default(),
            disk,
            last_done: Mutex::new(None),
            pipe_exec,
        });
        let mut workers = Vec::with_capacity(n);
        for i in 0..n {
            let sh = Arc::clone(&shared);
            let dev = device.clone();
            workers.push(
                std::thread::Builder::new()
                    .name(format!("hamlet-pso-{i}"))
                    .stack_size(COMPILER_WORKER_STACK_BYTES)
                    .spawn(move || worker(sh, dev))?,
            );
        }
        Ok(Self { shared, workers, next_ticket: 1, device: device.clone(), last_save: Instant::now(), loaded_bytes })
    }

    /// Queue a build; returns its ticket.
    pub(crate) fn submit(&mut self, job: JobKind) -> u64 {
        let t = self.next_ticket;
        self.next_ticket += 1;
        let mut q = self.shared.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.push(t, job);
        drop(q);
        self.shared.queue_cv.notify_one();
        t
    }

    /// Queue a build nothing waits for yet (see [`Queue::push_with`]); returns its ticket.
    pub(crate) fn submit_low(&mut self, job: JobKind) -> u64 {
        let t = self.next_ticket;
        self.next_ticket += 1;
        let mut q = self.shared.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.push_with(t, job, true);
        drop(q);
        self.shared.queue_cv.notify_one();
        t
    }

    /// A draw or dispatch now needs the pipeline of low-priority build `ticket`.
    pub(crate) fn bump(&self, ticket: u64) {
        self.shared.queue.lock().unwrap_or_else(|p| p.into_inner()).bump(ticket);
    }

    /// A blocking wait now needs `ticket` ahead of every non-urgent queued build.
    pub(crate) fn bump_urgent(&self, ticket: u64) {
        self.shared.queue.lock().unwrap_or_else(|p| p.into_inner()).bump_urgent(ticket);
        self.shared.queue_cv.notify_one();
    }

    /// Switch between full-concurrency pre-3D loading (`active == false`) and throttled live 3D
    /// background compilation (`active == true`, capping non-urgent work to `max_3d_workers`).
    pub fn set_3d_active(&self, active: bool) {
        let changed = {
            let mut q = self.shared.queue.lock().unwrap_or_else(|p| p.into_inner());
            if q.in_3d != active {
                q.in_3d = active;
                true
            } else {
                false
            }
        };
        if changed {
            self.shared.queue_cv.notify_all();
        }
    }

    /// Wait until `ticket` is finished (`None` = no limit) or `deadline` passes.
    pub(crate) fn wait(&self, ticket: u64, deadline: Option<Instant>) -> bool {
        let mut done = self.shared.done.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if done.iter().any(|d| d.ticket == ticket) {
                return true;
            }
            match deadline {
                None => done = self.shared.done_cv.wait(done).unwrap_or_else(|p| p.into_inner()),
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    done = self.shared.done_cv.wait_timeout(done, dl - now).unwrap_or_else(|p| p.into_inner()).0;
                }
            }
        }
    }

    /// Every finished build not collected yet.
    pub(crate) fn drain(&self) -> Vec<Done> {
        std::mem::take(&mut *self.shared.done.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// Jobs queued or running.
    pub(crate) fn in_flight(&self) -> usize {
        let q = self.shared.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.in_flight()
    }

    /// Shader modules created so far.
    pub(crate) fn modules_created(&self) -> u64 {
        self.shared.modules.created.load(Ordering::Relaxed)
    }

    /// Shared shader modules destroyed after sitting idle ([`module_idle_ms`]).
    pub(crate) fn modules_destroyed(&self) -> u64 {
        self.shared.modules.destroyed.load(Ordering::Relaxed)
    }

    /// Once per present: queue a mid-run checkpoint save only after a meaningful batch of
    /// builds finished (`SAVE_MIN_DIRTY` after `SAVE_QUIET`, or `SAVE_MIN_DIRTY_BUSY` after
    /// `SAVE_BUSY`). Clean exit (`shutdown` / `flush_all_disk_caches`) saves any remaining dirty
    /// builds regardless of count.
    pub(crate) fn maybe_save(&mut self) {
        static RELEASE_WARM: OnceLock<bool> = OnceLock::new();
        let release_warm = *RELEASE_WARM.get_or_init(|| {
            parse_release_warm_cache(
                std::env::var("HAMLET_RELEASE_WARM_CACHE").ok().as_deref(),
                std::env::var("HAMLET_KEEP_WARM_CACHE").ok().as_deref(),
                std::env::var("HAMLET_PREBUILD").ok().as_deref(),
            )
        });
        let quiet_for = self.shared.last_done.lock().unwrap_or_else(|p| p.into_inner()).map(|t| t.elapsed());
        // Warm cache is retained by default so combat / gameplay pipelines hit shared ISA
        // fragments and persist to `pipeline_cache.bin`; release only on explicit low-RAM opt-in.
        if release_warm
            && self.loaded_bytes > 0
            && !self.shared.disk.warm_released.load(Ordering::Relaxed)
            && self.shared.disk.builds_done.load(Ordering::Relaxed) >= 1200
            && self.in_flight() == 0
            && quiet_for.is_some_and(|e| e >= Duration::from_secs(15))
        {
            self.submit(JobKind::ReleaseWarmCache);
            return;
        }
        let dirty = self.shared.disk.dirty.load(Ordering::Relaxed);
        if self.shared.disk.path.is_none() || dirty == 0 {
            return;
        }
        let save_pending = self.shared.disk.save_pending.load(Ordering::Acquire);
        // When a large warm cache was loaded, skip checkpoints for small misses (deferring them
        // to clean shutdown), but checkpoint newly compiled slow (>= 2 s) gameplay shaders once
        // the pool goes quiet (debounced) so multi-second compiles are never lost on abrupt exit.
        if self.loaded_bytes > 0 {
            let slow_dirty = self.shared.disk.slow_dirty.load(Ordering::Relaxed);
            if should_save_warm_slow(slow_dirty, self.in_flight(), quiet_for, self.last_save.elapsed(), save_pending)
                && !self.shared.disk.save_pending.swap(true, Ordering::AcqRel)
            {
                self.last_save = Instant::now();
                self.submit(JobKind::Save);
            }
            return;
        }
        let quiet = quiet_for.is_some_and(|e| e >= SAVE_QUIET);
        if quiet && dirty >= SAVE_MIN_DIRTY && !save_pending && self.in_flight() == 0 {
            if !self.shared.disk.save_pending.swap(true, Ordering::AcqRel) {
                self.last_save = Instant::now();
                self.submit(JobKind::Save);
            }
        } else if dirty >= SAVE_MIN_DIRTY_BUSY && !save_pending && self.last_save.elapsed() >= SAVE_BUSY {
            // A large cold backlog never goes quiet: checkpoint periodically without stalling
            // steady-state gameplay on a few straggler shaders.
            if !self.shared.disk.save_pending.swap(true, Ordering::AcqRel) {
                self.last_save = Instant::now();
                self.submit(JobKind::Save);
            }
        }
    }

    /// Stop the workers (queued jobs are dropped), save the cache, destroy what the pool owns.
    /// Returns built pipelines nobody collected (the caller destroys them).
    pub(crate) fn shutdown(&mut self) -> Vec<vk::Pipeline> {
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(|p| p.into_inner());
            q.shutdown = true;
            q.clear();
        }
        self.shared.queue_cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        let left: Vec<vk::Pipeline> = self.drain().into_iter().filter_map(|d| d.result.ok()).collect();
        let disk = &self.shared.disk;
        disk.save();
        {
            let _g = disk.saving.lock().unwrap_or_else(|p| p.into_inner());
            if !disk.destroyed.swap(true, Ordering::AcqRel) {
                let c = {
                    let mut w = disk.cache.write().unwrap_or_else(|p| p.into_inner());
                    std::mem::replace(&mut *w, vk::PipelineCache::null())
                };
                if c != vk::PipelineCache::null() {
                    unsafe { self.device.destroy_pipeline_cache(c, None) };
                }
            }
        }
        self.shared.modules.destroy(&self.device);
        left
    }
}

impl Drop for CompilePool {
    fn drop(&mut self) {
        if !self.workers.is_empty() {
            for p in self.shutdown() {
                unsafe { self.device.destroy_pipeline(p, None) };
            }
        }
    }
}

fn worker(sh: Arc<Shared>, device: ash::Device) {
    #[cfg(windows)]
    unsafe {
        SetThreadPriority(GetCurrentThread(), -2); // THREAD_PRIORITY_LOWEST
    }
    loop {
        let (ticket, job, was_heavy) = {
            let mut q = sh.queue.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(j) = q.pop_next() {
                    break j;
                }
                q = sh.queue_cv.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        };
        let done = run_job(&sh, &device, ticket, job);
        {
            let mut q = sh.queue.lock().unwrap_or_else(|p| p.into_inner());
            q.running -= 1;
            let mut wake = false;
            if was_heavy {
                q.running_heavy -= 1;
                wake |= !q.heavy.is_empty();
            }
            if q.in_3d && q.running < q.max_3d_workers && (!q.light.is_empty() || !q.heavy.is_empty()) {
                wake = true;
            }
            if wake {
                sh.queue_cv.notify_one();
            }
        }
        if let Some(d) = done {
            sh.disk.builds_done.fetch_add(1, Ordering::Relaxed);
            // Against a warm on-disk pipeline cache, cache hits finish in ~0.5-5 ms and add
            // nothing new to `VkPipelineCache`. Only mark the cache dirty when starting cold or
            // when `vkCreate*Pipelines` actually spent >= 30 ms compiling new driver ISA, avoiding
            // spurious ~730 MiB / 4 s `vkGetPipelineCacheData` spikes during warm gameplay.
            if build_dirties_cache(sh.disk.loaded_bytes, d.create_us) {
                sh.disk.dirty.fetch_add(1, Ordering::Relaxed);
            }
            if d.create_us >= SLOW_SAVE_US {
                sh.disk.slow_dirty.fetch_add(1, Ordering::Relaxed);
            }
            *sh.last_done.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
            sh.done.lock().unwrap_or_else(|p| p.into_inner()).push(d);
            sh.done_cv.notify_all();
        }
    }
}

/// Builds slower than this are logged with their split.
const SLOW_BUILD_US: u64 = 1_000_000;

fn run_job(sh: &Shared, device: &ash::Device, ticket: u64, job: JobKind) -> Option<Done> {
    let us = |t: Instant| t.elapsed().as_micros() as u64;
    match job {
        JobKind::Save => {
            sh.disk.save();
            sh.disk.save_pending.store(false, Ordering::Release);
            None
        }
        JobKind::ReleaseWarmCache => {
            sh.disk.release_warm_cache();
            None
        }
        JobKind::Compute { layout, spirv, local_x, wave, label } => {
            let t = Instant::now();
            let mut tm = ModuleUse::new(&sh.modules, device);
            let (m, created) = tm.get(&spirv);
            let module_us = us(t);
            let t = Instant::now();
            let cache_guard = sh.disk.cache.read().unwrap_or_else(|p| p.into_inner());
            let result = m.and_then(|m| pipeline::create_compute_pipeline(device, *cache_guard, layout, m, local_x, wave).map_err(|e| format!("{e:#}")));
            drop(cache_guard);
            if let (Ok(pipe), Some(ext)) = (&result, &sh.pipe_exec) {
                crate::log_pipeline_executable_stats(ext, *pipe, &label);
            }
            let create_us = us(t);
            if module_us + create_us >= SLOW_BUILD_US {
                eprintln!(
                    "[hamlet-vk] slow compute pipeline {label}: module {:.1} ms ({} words, new={created}) create {:.1} ms",
                    module_us as f64 / 1e3,
                    spirv.len(),
                    create_us as f64 / 1e3
                );
            }
            Some(Done { ticket, result, module_us, create_us })
        }
        JobKind::Graphics { layout, pass, topology, vs, fs, gs, state, first, force_early_z, label } => {
            let t = Instant::now();
            let early_z = force_early_z || state.depth_before_shader;
            let dual_src = !fs.is_empty() && pipeline::dual_src_active(&state, &pass.colors, &fs);
            let retyped = if fs.is_empty() { None } else { pipeline::prepare_fragment_module(&fs, &pass.colors, early_z, dual_src) };
            let fs_words: &[u32] = retyped.as_deref().unwrap_or(&fs);
            let fs_wave32 = !fs_words.is_empty() && !pipeline::spirv_uses_subgroup_ops(fs_words);
            let mut tm = ModuleUse::new(&sh.modules, device);
            let (vm, vc) = tm.get(&vs);
            if let FirstStage::Mesh(mesh) = first {
                let fm = (!fs_words.is_empty()).then(|| tm.get(fs_words).0);
                let module_us = us(t);
                let t = Instant::now();
                let result = (|| {
                    let fm = match fm {
                        Some(r) => Some(r?),
                        None => None,
                    };
                    let cache_guard = sh.disk.cache.read().unwrap_or_else(|p| p.into_inner());
                    pipeline::create_mesh_pipeline(device, *cache_guard, layout, &pass, vm?, fm, &state, dual_src, pipeline::eds_enabled(), fs_wave32, mesh).map_err(|e| format!("{e:#}"))
                })();
                if let (Ok(pipe), Some(ext)) = (&result, &sh.pipe_exec) {
                    crate::log_pipeline_executable_stats(ext, *pipe, &format!("mesh:{label}"));
                }
                let create_us = us(t);
                if module_us + create_us >= SLOW_BUILD_US {
                    eprintln!(
                        "[hamlet-vk] slow mesh pipeline {label}: modules {:.1} ms (ms {} words new={vc}, fs {} words) create {:.1} ms",
                        module_us as f64 / 1e3,
                        vs.len(),
                        fs_words.len(),
                        create_us as f64 / 1e3
                    );
                }
                return Some(Done { ticket, result, module_us, create_us });
            }
            let (fm, fc) = if fs_words.is_empty() {
                (None, false)
            } else {
                let (r, c) = tm.get(fs_words);
                (Some(r), c)
            };
            let gm = gs.as_deref().map(|g| tm.get(g));
            let module_us = us(t);
            let t = Instant::now();
            let result = (|| {
                let fm = match fm {
                    Some(r) => Some(r?),
                    None => None,
                };
                let gm = match gm {
                    Some((r, _)) => Some(r?),
                    None => None,
                };
                let cache_guard = sh.disk.cache.read().unwrap_or_else(|p| p.into_inner());
                pipeline::create_graphics_pipeline(device, *cache_guard, layout, &pass, topology, vm?, fm, gm, &state, dual_src, pipeline::eds_enabled(), fs_wave32).map_err(|e| format!("{e:#}"))
            })();
            if let (Ok(pipe), Some(ext)) = (&result, &sh.pipe_exec) {
                crate::log_pipeline_executable_stats(ext, *pipe, &format!("gfx:{label}"));
            }
            let create_us = us(t);
            if module_us + create_us >= SLOW_BUILD_US {
                eprintln!(
                    "[hamlet-vk] slow graphics pipeline {label}: modules {:.1} ms (vs {} words new={vc}, fs {} words new={fc}) create {:.1} ms",
                    module_us as f64 / 1e3,
                    vs.len(),
                    fs_words.len(),
                    create_us as f64 / 1e3
                );
            }
            Some(Done { ticket, result, module_us, create_us })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_reference_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    fn id() -> DeviceIdentity {
        DeviceIdentity { vendor: 0x1002, device: 0x747e, driver: 0x0080_1234, uuid: [7; 16] }
    }

    fn blob(id: &DeviceIdentity) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&32u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&id.vendor.to_le_bytes());
        b.extend_from_slice(&id.device.to_le_bytes());
        b.extend_from_slice(&id.uuid);
        b.extend_from_slice(&[1, 2, 3, 4, 5]);
        b
    }

    #[test]
    fn cache_file_round_trips_and_rejects_other_devices() {
        let me = id();
        let b = blob(&me);
        let f = encode_cache_file(&me, &b);
        assert_eq!(decode_cache_file(&me, &f), Ok(&b[..]));
        let other_driver = DeviceIdentity { driver: me.driver + 1, ..me };
        assert_eq!(decode_cache_file(&other_driver, &f), Err("other driver version"));
        let other_uuid = DeviceIdentity { uuid: [8; 16], ..me };
        assert!(decode_cache_file(&other_uuid, &f).is_err());
        let mut torn = f.clone();
        torn.truncate(f.len() - 3);
        assert_eq!(decode_cache_file(&me, &torn), Err("truncated"));
        let mut flipped = f.clone();
        flipped[HEADER + 2] ^= 1;
        assert_eq!(decode_cache_file(&me, &flipped), Err("CRC mismatch"));
        // Blob header naming another device (CRC recomputed so only that check fails).
        let mut bad = b.clone();
        bad[8] ^= 1;
        assert_eq!(decode_cache_file(&me, &encode_cache_file(&me, &bad)), Err("driver blob header differs"));
        assert_eq!(decode_cache_file(&me, &encode_cache_file(&me, &[])), Ok(&[][..]));
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp_file() {
        let dir = std::env::temp_dir().join(format!("hamlet-cache-test-{}", std::process::id()));
        let p = dir.join("v1").join("pipeline_cache.bin");
        atomic_write(&p, b"one").unwrap();
        atomic_write(&p, b"two").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        let id = DeviceIdentity { vendor: 0x1002, device: 0x747e, driver: 1, uuid: [7; 16] };
        let blob = b"";
        let hdr = encode_cache_header(&id, blob.len());
        let crc = crc32(blob).to_le_bytes();
        atomic_write_parts(&p, &[&hdr, blob, &crc]).unwrap();
        assert_eq!(decode_cache_file(&id, &std::fs::read(&p).unwrap()), Ok(blob.as_slice()));
        let names: Vec<String> = std::fs::read_dir(p.parent().unwrap()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["pipeline_cache.bin".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn dummy_compute(words: usize, label: &str) -> JobKind {
        JobKind::Compute {
            layout: vk::PipelineLayout::null(),
            spirv: Arc::new(vec![0u32; words]),
            local_x: 64,
            wave: 64,
            label: label.to_string(),
        }
    }

    #[test]
    fn fifo_queue_keeps_submission_order_with_saves_first() {
        let mut q = Queue::with_order(4, false);
        q.push(1, dummy_compute(250_000, "huge1"));
        q.push(2, dummy_compute(2_000, "small"));
        q.push(3, dummy_compute(200_000, "huge2"));
        q.push(4, JobKind::Save);
        let order: Vec<(u64, bool)> = std::iter::from_fn(|| q.pop_next().map(|(t, _, h)| (t, h))).collect();
        assert_eq!(order, vec![(4, false), (1, false), (2, false), (3, false)]);
    }

    /// m6 p3g: builds queued ahead of their first use run after the ones a draw waits for, and
    /// a bumped one joins those at its own submission position.
    #[test]
    fn low_priority_builds_wait_behind_needed_ones_until_bumped() {
        let mut q = Queue::with_order(4, false);
        q.push_with(1, dummy_compute(10, "pre1"), true);
        q.push_with(2, dummy_compute(10, "pre2"), true);
        q.push(3, dummy_compute(250_000, "needed-now"));
        q.push_with(4, dummy_compute(10, "pre3"), true);
        q.push(5, JobKind::Save);
        q.bump(4);
        q.bump(4);
        q.bump(99);
        let order: Vec<u64> = std::iter::from_fn(|| q.pop_next().map(|(t, _, _)| t)).collect();
        assert_eq!(order, vec![5, 3, 4, 1, 2]);
        // With the smallest-first order the flag changes nothing.
        let mut p = Queue::with_order(4, true);
        p.push_with(1, dummy_compute(2_000, "pre"), true);
        p.push(2, dummy_compute(500, "needed"));
        p.bump(1);
        assert_eq!(std::iter::from_fn(|| p.pop_next().map(|(t, _, _)| t)).collect::<Vec<_>>(), vec![2, 1]);
    }

    #[test]
    fn queue_prioritizes_save_and_smallest_jobs_with_heavy_cap() {
        let mut q = Queue::with_order(4, true); // max_heavy = 2, reserving 2 fast-lane workers
        q.push(1, dummy_compute(250_000, "huge1"));
        q.push(2, dummy_compute(200_000, "huge2"));
        q.push(3, dummy_compute(180_000, "huge3"));
        q.push(4, dummy_compute(12_000, "med"));
        q.push(5, dummy_compute(2_000, "small"));
        q.push(6, JobKind::Save);

        // Save pops first, then smallest light jobs, then heavy jobs up to max_heavy.
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((6, false)));
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((5, false)));
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((4, false)));
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((3, true)));
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((2, true)));
        // Heavy cap reached (2 of 4 workers): third heavy job waits so fast lane stays free.
        assert!(q.pop_next().is_none());
        // A newly arriving light job immediately uses the fast lane.
        q.push(7, dummy_compute(500, "urgent_small"));
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((7, false)));
        // Once a heavy job finishes, the remaining heavy job can start.
        q.running_heavy -= 1;
        assert_eq!(q.pop_next().map(|(t, _, h)| (t, h)), Some((1, true)));
    }

    #[test]
    fn bump_urgent_promotes_blocking_jobs_ahead_of_normal_and_heavy_work() {
        // FIFO mode: Save first, then urgent blocking job ahead of both needed-now and prebuild jobs.
        let mut q = Queue::with_order(4, false);
        q.push(1, dummy_compute(10_000, "needed1"));
        q.push(2, dummy_compute(10_000, "needed2"));
        q.push_with(3, dummy_compute(10_000, "prebuild_cs"), true);
        q.push(4, JobKind::Save);
        q.bump_urgent(3);
        let order: Vec<u64> = std::iter::from_fn(|| q.pop_next().map(|(t, _, _)| t)).collect();
        assert_eq!(order, vec![4, 3, 1, 2]);

        // Priority mode: urgent promotes a heavy job out of `heavy` into `light`, ahead of small non-urgent jobs.
        let mut p = Queue::with_order(4, true);
        p.push(1, dummy_compute(200_000, "heavy_cs"));
        p.push(2, dummy_compute(500, "small_gfx"));
        p.push(3, JobKind::Save);
        p.bump_urgent(1);
        let order: Vec<(u64, bool)> = std::iter::from_fn(|| p.pop_next().map(|(t, _, h)| (t, h))).collect();
        assert_eq!(order, vec![(3, false), (1, false), (2, false)]);
    }

    #[test]
    fn warm_cache_is_retained_by_default_and_marks_new_gameplay_builds_dirty() {
        // Default: keep warm VkPipelineCache active across gameplay.
        assert!(!parse_release_warm_cache(None, None, None));
        assert!(!parse_release_warm_cache(Some("0"), None, None));
        // Explicit low-RAM opt-in releases warm cache (using merge-on-save for later deltas),
        // unless overridden by KEEP_WARM or PREBUILD=0.
        assert!(parse_release_warm_cache(Some("1"), None, None));
        assert!(!parse_release_warm_cache(Some("1"), Some("1"), None));
        assert!(!parse_release_warm_cache(Some("1"), None, Some("0")));

        // Cold cache marks every build dirty; warm cache ignores sub-30 ms cache hits and marks
        // genuine cold gameplay compiles (>= 30 ms) dirty for persistence.
        assert!(build_dirties_cache(0, 100));
        assert!(!build_dirties_cache(350 << 20, 4_000));
        assert!(build_dirties_cache(350 << 20, 30_000));
        assert!(build_dirties_cache(350 << 20, 3_255_600));
    }

    #[test]
    fn slow_gameplay_builds_checkpoint_warm_cache_after_quiet_cooldown() {
        let quiet = Some(Duration::from_secs(6));
        let cool = Duration::from_secs(35);
        assert!(!should_save_warm_slow(0, 0, quiet, cool, false));
        assert!(!should_save_warm_slow(1, 1, quiet, cool, false));
        assert!(!should_save_warm_slow(1, 0, Some(Duration::from_secs(2)), cool, false));
        assert!(!should_save_warm_slow(1, 0, quiet, Duration::from_secs(10), false));
        assert!(!should_save_warm_slow(1, 0, quiet, cool, true));
        assert!(should_save_warm_slow(1, 0, quiet, cool, false));

        // Simulating a concurrent 30 ms+ build finishing during a Save job: once the Save job
        // clears `save_pending`, a subsequent slow shader must still be eligible to checkpoint
        // even though `dirty` never dropped to 0 between presents.
        let save_pending = AtomicBool::new(false);
        assert!(!save_pending.swap(true, Ordering::AcqRel));
        assert!(!should_save_warm_slow(1, 0, quiet, cool, save_pending.load(Ordering::Acquire)));
        // Save finishes and unconditionally clears `save_pending`.
        save_pending.store(false, Ordering::Release);
        assert!(should_save_warm_slow(1, 0, quiet, cool, save_pending.load(Ordering::Acquire)));
    }

    #[test]
    fn in_3d_caps_non_urgent_concurrency_while_allowing_urgent_and_save() {
        // FIFO mode: while `in_3d` is true, at most `max_3d_workers` non-urgent builds may run,
        // while `Save` and `urgent` jobs still pop immediately.
        let mut q = Queue::with_order(8, false);
        q.max_3d_workers = 2;
        q.in_3d = true;
        q.push(1, dummy_compute(10_000, "bg1"));
        q.push(2, dummy_compute(10_000, "bg2"));
        q.push(3, dummy_compute(10_000, "bg3"));
        q.push(4, dummy_compute(10_000, "bg4"));

        assert_eq!(q.pop_next().map(|(t, _, _)| t), Some(1));
        assert_eq!(q.pop_next().map(|(t, _, _)| t), Some(2));
        assert_eq!(q.running, 2);
        // Non-urgent jobs wait once `running >= max_3d_workers`.
        assert!(q.pop_next().is_none());

        // `Save` bypasses the 3D throttle immediately.
        q.push(5, JobKind::Save);
        assert_eq!(q.pop_next().map(|(t, _, _)| t), Some(5));
        assert_eq!(q.running, 3);
        assert!(q.pop_next().is_none());

        // Bumping a queued job to urgent lets it pop immediately despite `running >= max_3d_workers`.
        q.bump_urgent(4);
        assert_eq!(q.pop_next().map(|(t, _, _)| t), Some(4));
        assert_eq!(q.running, 4);
        assert!(q.pop_next().is_none());

        // Once running drops below `max_3d_workers`, remaining non-urgent work resumes.
        q.running = 1;
        assert_eq!(q.pop_next().map(|(t, _, _)| t), Some(3));
        assert_eq!(q.running, 2);

        // Pre-3D (`in_3d == false`) uses full concurrency without capping at `max_3d_workers`.
        let mut pre = Queue::with_order(8, false);
        pre.max_3d_workers = 2;
        for t in 1..=4 {
            pre.push(t, dummy_compute(10_000, "pre"));
        }
        let popped: Vec<u64> = std::iter::from_fn(|| pre.pop_next().map(|(t, _, _)| t)).collect();
        assert_eq!(popped, vec![1, 2, 3, 4]);

        // Priority mode: heavy non-urgent work is also throttled by `in_3d`, while urgent promotion pops.
        let mut p = Queue::with_order(8, true);
        p.max_3d_workers = 2;
        p.in_3d = true;
        p.push(1, dummy_compute(500, "light1"));
        p.push(2, dummy_compute(500, "light2"));
        p.push(3, dummy_compute(200_000, "heavy1"));
        assert_eq!(p.pop_next().map(|(t, _, _)| t), Some(1));
        assert_eq!(p.pop_next().map(|(t, _, _)| t), Some(2));
        assert!(p.pop_next().is_none());
        p.bump_urgent(3);
        assert_eq!(p.pop_next().map(|(t, _, h)| (t, h)), Some((3, false)));
    }
}
