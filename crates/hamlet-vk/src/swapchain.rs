//! Win32 surface + swapchain presentation with a Vulkan 1.3/1.4 dynamic-rendering frame loop.
//!
//! [`VkPresenter`] replays one [`RecordedFrame`] per `present_frame` call:
//!
//! 1. wait for the frame slot's fence, acquire a swapchain image;
//! 2. create the images of render targets the frame names for the first time
//!    ([`RenderTargetPool`]) and initialise them (cleared, resting layout);
//! 3. replay the commands. While `SetRenderTargets` has targets bound, draws render into
//!    those images (one dynamic-rendering pass per target set, viewport in target pixels);
//!    otherwise they render into the swapchain image (legacy path, viewport scaled to the
//!    window). Draws with a compiled pipeline in the [`ShaderPipelineCache`] run the title's
//!    shaders with bindless set 1, the 112-byte [`AbiPushConstants`] and the guest page
//!    table; others are drawn as one tile of the draw-visualisation HUD (swapchain path only);
//! 4. with a `PresentSource`, blit that image to the swapchain image (scaled to the window);
//!    without one, finish the swapchain pass with the heartbeat bar;
//! 5. `-> PRESENT_SRC_KHR`, `vkQueueSubmit2`, `vkQueuePresentKHR`.
//!
//! Out-of-date / suboptimal swapchains are recreated; while the window is minimised (zero
//! client area) frames are skipped without touching the GPU.

use crate::compile_pool::{CompilePool, DeviceIdentity, Done, JobKind, PipelineCompileMode};
use crate::frame::{ABI_PUSH_CONSTANT_BYTES, AbiPushConstants, RecordedCmd, RecordedFrame, RenderTargetDesc};
use crate::host_mem::{HostMemoryImporter, host_visible_alloc};
use crate::page_table::{AliasRegion, GUEST_PAGE_SIZE, MidFrameSparseSplit, SparseVaStats, VkPageTable};
use crate::pipeline::{self, GraphicsState, InterfaceSlot, PassFormats};
use crate::targets::{RenderTargetPool, color_range, layout_sync_masks, shader_stages};
use crate::textures::BindlessResources;
use crate::timeline::GpuProgress;
use crate::vram_mirror::{VramMirrorConfig, VramMirrorPool};
use crate::{VkContext, spirv};
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Frames the CPU may record ahead of the GPU.
pub const FRAMES_IN_FLIGHT: usize = 2;
/// Upper bound of HUD tiles drawn per frame (further draws are counted but not drawn).
pub const MAX_HUD_DRAWS: usize = 4096;
/// Swapchain acquire timeout; a timed-out acquire skips the frame instead of hanging.
const ACQUIRE_TIMEOUT_NS: u64 = 1_000_000_000;
/// Frame-fence timeout; exceeding it is reported as an error (presentation then stops)
/// rather than blocking the title thread forever.
const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
/// D3D12 `D3D_PRIMITIVE_TOPOLOGY` 17: the console rectangle list.
pub const D3D_TOPOLOGY_RECT_LIST: u32 = 17;
/// Window messages dispatched per `present_frame` at most.
const MAX_PUMPED_MESSAGES: usize = 64;

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" {
    fn GetClientRect(hwnd: *mut c_void, rect: *mut Rect) -> i32;
    fn IsIconic(hwnd: *mut c_void) -> i32;
    fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
    fn PeekMessageW(msg: *mut [u64; 6], hwnd: *mut c_void, min: u32, max: u32, remove: u32) -> i32;
    fn TranslateMessage(msg: *const [u64; 6]) -> i32;
    fn DispatchMessageW(msg: *const [u64; 6]) -> isize;
    fn SetWindowTextW(hwnd: *mut c_void, text: *const u16) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(process: *mut c_void, base: *const c_void, buf: *mut c_void, len: usize, read: *mut usize) -> i32;
}

/// `n` dwords at host address `addr`, or `None` unless all are readable (never faults; trace
/// diagnostics only).
pub(crate) fn trace_read_u32s(addr: u64, n: usize) -> Option<Vec<u32>> {
    if addr == 0 || n == 0 {
        return None;
    }
    #[cfg(windows)]
    {
        let mut buf = vec![0u32; n];
        let mut read = 0usize;
        let ok = unsafe {
            ReadProcessMemory(GetCurrentProcess(), addr as *const c_void, buf.as_mut_ptr().cast(), n * 4, &mut read)
        };
        (ok != 0 && read == n * 4).then_some(buf)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// `HAMLET_TRACE_CMDS=1` with `HAMLET_TRACE_FRAME` (m6 p3h): every command of the frame
/// that changes targets or runs work, with its index (the `HAMLET_SNAP_CMDS` numbering).
/// Consecutive draws of one pipeline collapse into one line.
fn trace_cmd_list(frame: &RecordedFrame) {
    let fmt_t = |t: &RenderTargetDesc| format!("0x{:x}({}x{} f={}{})", t.key, t.width, t.height, t.dxgi_format, if t.slice > 0 { format!(" s{}", t.slice) } else { String::new() });
    let mut pso = 0usize;
    let mut cpso = 0usize;
    let mut gfx_id = 0u32;
    let mut cs_id = 0u32;
    let mut run: Option<(usize, usize, usize, u32, String)> = None; // first, last, pso, count, first draw text
    let flush = |run: &mut Option<(usize, usize, usize, u32, String)>| {
        if let Some((a, b, p, n, d)) = run.take() {
            eprintln!("[hamlet-vk]   cmd {a}..{b} draws={n} pso=0x{p:x} first={d}");
        }
    };
    for (i, c) in frame.cmds.iter().enumerate() {
        let draw = match c {
            RecordedCmd::DrawInstanced { vertex_count, instance_count, .. } => Some(format!("v{vertex_count}x{instance_count}")),
            RecordedCmd::DrawIndexedInstanced { index_count, instance_count, .. } => Some(format!("i{index_count}x{instance_count}")),
            RecordedCmd::DrawIndirect { max_count, indexed, .. } => Some(format!("indirect{} max={max_count}", if *indexed { "-indexed" } else { "" })),
            RecordedCmd::DrawMeshTasks { x, y, z } => Some(format!("mesh {x}x{y}x{z}")),
            RecordedCmd::DrawMeshTasksIndirect { max_count, .. } => Some(format!("mesh-indirect max={max_count}")),
            _ => None,
        };
        if let Some(d) = draw {
            match run.as_mut() {
                Some(r) if r.2 == pso => {
                    r.1 = i;
                    r.3 += 1;
                }
                _ => {
                    flush(&mut run);
                    run = Some((i, i, pso, 1, format!("{d} id={gfx_id}")));
                }
            }
            continue;
        }
        let line = match c {
            RecordedCmd::SetPipelineState(p) => {
                pso = *p;
                None
            }
            RecordedCmd::SetComputePipelineState(p) => {
                cpso = *p;
                None
            }
            RecordedCmd::SetGraphicsUserSgprs { shader_id, .. } => {
                gfx_id = *shader_id;
                None
            }
            RecordedCmd::SetComputeUserSgprs { shader_id, .. } => {
                cs_id = *shader_id;
                None
            }
            RecordedCmd::SetRenderTargets { colors, depth } => {
                Some(format!("targets colors=[{}] depth={}", colors.iter().map(fmt_t).collect::<Vec<_>>().join(", "), depth.as_ref().map_or("-".into(), fmt_t)))
            }
            RecordedCmd::ClearTarget { target, rgba_bits, rects } => Some(format!("clear {} bits=[{:#x},{:#x},{:#x},{:#x}] rects={}", fmt_t(target), rgba_bits[0], rgba_bits[1], rgba_bits[2], rgba_bits[3], rects.len())),
            RecordedCmd::ClearDepthStencil { target, flags, depth, stencil, rects } => Some(format!("clear-ds {} flags={flags} d={depth} s={stencil} rects={}", fmt_t(target), rects.len())),
            RecordedCmd::Dispatch { x, y, z } => Some(format!("dispatch cpso=0x{cpso:x} id={cs_id} groups={x}x{y}x{z}")),
            RecordedCmd::DispatchIndirect { max_count, .. } => Some(format!("dispatch-indirect cpso=0x{cpso:x} id={cs_id} max={max_count}")),
            RecordedCmd::CopyImage { src, dst, extent, .. } => Some(format!("copy-img {} -> {} ext={}x{}", fmt_t(src), fmt_t(dst), extent[0], extent[1])),
            RecordedCmd::CopyImageToBuffer { src, extent, dst_bytes, .. } => Some(format!("copy-img-to-buf {} ext={}x{} bytes={dst_bytes}", fmt_t(src), extent[0], extent[1])),
            RecordedCmd::CopyImageToBc { src, dst, dst_mip, extent, .. } => {
                Some(format!("copy-img-to-bc {} -> bc 0x{:x} mip{dst_mip} ext={}x{}", fmt_t(src), dst.key, extent[0], extent[1]))
            }
            RecordedCmd::CopyBcImage { src, dst, src_mip, dst_mip, .. } => Some(format!("copy-bc 0x{:x} m{src_mip} -> 0x{:x} m{dst_mip}", src.key, dst.key)),
            RecordedCmd::CopyBuffer { bytes, .. } => Some(format!("copy-buf bytes={bytes}")),
            RecordedCmd::PresentSource { target, src_rect } => Some(format!("present-source {} rect={src_rect:?}", fmt_t(target))),
            RecordedCmd::ClearRenderTarget { rgba } => Some(format!("clear-backbuffer rgba={rgba:?}")),
            RecordedCmd::RemapGuestPages { remaps, .. } => Some(format!("remap pages={}", remaps.len())),
            RecordedCmd::SyncDepthStorage { depth, to_storage } => Some(format!("sync-depth-storage 0x{depth:x} to_storage={to_storage}")),
            _ => None,
        };
        if let Some(l) = line {
            flush(&mut run);
            eprintln!("[hamlet-vk]   cmd {i} {l}");
        }
    }
    flush(&mut run);
}

/// Add one draw to the per-pass kind counters of `trace_frame_cmds` (layout documented there).
fn trace_draw_kind(c: &RecordedCmd, k: &mut [u64; 9]) {
    const MAX_RECORDS: u32 = 256;
    match *c {
        RecordedCmd::DrawInstanced { vertex_count, instance_count, .. } => {
            k[0] += 1;
            k[1] += u64::from(vertex_count) * u64::from(instance_count);
        }
        RecordedCmd::DrawIndexedInstanced { index_count, instance_count, .. } => {
            k[0] += 1;
            k[1] += u64::from(index_count) * u64::from(instance_count);
        }
        RecordedCmd::DrawMeshTasks { x, y, z } => {
            k[2] += 1;
            k[3] += u64::from(x) * u64::from(y) * u64::from(z);
        }
        RecordedCmd::DrawIndirect { args, max_count, stride, count_args, .. }
        | RecordedCmd::DrawMeshTasksIndirect { args, max_count, stride, count_args } => {
            let mesh = matches!(c, RecordedCmd::DrawMeshTasksIndirect { .. });
            k[if mesh { 6 } else { 4 }] += 1;
            let count = if count_args != 0 {
                match trace_read_u32s(count_args, 1) {
                    Some(v) => v[0].min(max_count),
                    None => {
                        k[8] += 1;
                        return;
                    }
                }
            } else {
                max_count
            };
            let mut sum = 0u64;
            for i in 0..count.min(MAX_RECORDS) {
                match trace_read_u32s(args + u64::from(i) * u64::from(stride), 3) {
                    Some(v) if mesh => sum += u64::from(v[0]) * u64::from(v[1]) * u64::from(v[2]),
                    Some(v) => sum += u64::from(v[0]) * u64::from(v[1]),
                    None => {
                        k[8] += 1;
                        return;
                    }
                }
            }
            k[if mesh { 7 } else { 5 }] += sum;
        }
        _ => {}
    }
}

/// Client-area size of `hwnd` (0x0 while minimised).
fn client_extent(hwnd: *mut c_void) -> vk::Extent2D {
    #[cfg(windows)]
    unsafe {
        if IsIconic(hwnd) != 0 {
            return vk::Extent2D::default();
        }
        let mut r = Rect::default();
        if GetClientRect(hwnd, &mut r) == 0 {
            return vk::Extent2D::default();
        }
        vk::Extent2D { width: (r.right - r.left).max(0) as u32, height: (r.bottom - r.top).max(0) as u32 }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd;
        vk::Extent2D::default()
    }
}

/// Non-blocking message pump for `hwnd`, only on the thread that created it (messages for
/// a window can only be retrieved there). Returns the number of messages dispatched. Thread
/// messages (`WM_QUIT`, ...) are left in the queue for the title's own loop.
pub fn pump_window_messages(hwnd: *mut c_void) -> usize {
    #[cfg(windows)]
    unsafe {
        if hwnd.is_null() || GetWindowThreadProcessId(hwnd, std::ptr::null_mut()) != GetCurrentThreadId() {
            return 0;
        }
        let mut msg = [0u64; 6];
        let mut n = 0;
        while n < MAX_PUMPED_MESSAGES && PeekMessageW(&mut msg, hwnd, 0, 0, 1 /* PM_REMOVE */) != 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            n += 1;
        }
        n
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd;
        0
    }
}

/// Set `hwnd`'s title from a helper thread. `SetWindowTextW` on a window another thread owns
/// sends `WM_SETTEXT` and waits until that thread pumps messages; the presenter usually runs on
/// a render thread the window's thread may itself be waiting for, so a direct call can block
/// the presenter for good. The helper applies only the newest pending title.
#[cfg(windows)]
fn set_window_title_async(hwnd: *mut c_void, title: &str) {
    use std::sync::mpsc;
    static TX: std::sync::OnceLock<Option<Mutex<mpsc::Sender<(usize, Vec<u16>)>>>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<(usize, Vec<u16>)>();
        std::thread::Builder::new()
            .name("hamlet-window-title".into())
            .spawn(move || {
                while let Ok(mut next) = rx.recv() {
                    while let Ok(newer) = rx.try_recv() {
                        next = newer;
                    }
                    unsafe { SetWindowTextW(next.0 as *mut c_void, next.1.as_ptr()) };
                }
            })
            .ok()
            .map(|_| Mutex::new(tx))
    });
    if let Some(tx) = tx {
        let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        let _ = tx.lock().unwrap().send((hwnd as usize, wide));
    }
}

/// Double independent 64-bit FNV-1a signature + word length for SPIR-V module deduplication.
fn spirv_sig(words: &[u32]) -> (u64, u64, usize) {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x1000_0000_01b3_9e37u64;
    for (i, &w) in words.iter().enumerate() {
        h1 = (h1 ^ w as u64).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2 ^ ((w as u64).rotate_left(((i & 31) as u32) + 1))).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    (h1, h2, words.len())
}

/// Lazy disk-backed reloader for a graphics / mesh SPIR-V pair when its weak `Arc` has been
/// dropped after initial compilation.
pub type SpirvPairReloader = Box<dyn Fn() -> Option<(Arc<Vec<u32>>, Arc<Vec<u32>>)> + Send + Sync>;

enum StoredPair {
    Strong(Arc<Vec<u32>>, Arc<Vec<u32>>),
    Weak {
        vs: std::sync::Weak<Vec<u32>>,
        fs: std::sync::Weak<Vec<u32>>,
        reload: SpirvPairReloader,
    },
}

impl StoredPair {
    fn load(&self) -> Option<(Arc<Vec<u32>>, Arc<Vec<u32>>)> {
        match self {
            Self::Strong(v, f) => Some((Arc::clone(v), Arc::clone(f))),
            Self::Weak { vs, fs, reload } => match (vs.upgrade(), fs.upgrade()) {
                (Some(v), Some(f)) => Some((v, f)),
                _ => reload(),
            },
        }
    }
}

/// One registered program: the SPIR-V pair (strong or weak+reloader), its fixed-function state,
/// and (lazily) the interface of the RECTLIST geometry stage it needs.
struct Program {
    pair: StoredPair,
    has_fs: bool,
    vs_sig: (u64, u64, usize),
    fs_sig: (u64, u64, usize),
    state: GraphicsState,
    gs_slots: Option<Result<Vec<InterfaceSlot>, String>>,
    /// `vs` is a `MeshEXT` module (NGG); `fs` may be empty (depth-only).
    mesh: bool,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    pso: usize,
    topology: vk::PrimitiveTopology,
    rect_list: bool,
    force_early_z: bool,
    pass: PassFormats,
}

/// Canonical static pipeline key used to deduplicate `VkPipeline`s across distinct D3D12 PSOs
/// whose only differences are Vulkan 1.3 EDS 1/2 dynamic states (cull, front-face, depth,
/// stencil, bias, bounds, rasterizer discard, topology within class).
#[derive(Clone, PartialEq, Eq, Hash)]
struct CompiledKey {
    vs_sig: (u64, u64, usize),
    fs_sig: (u64, u64, usize),
    state: GraphicsState,
    mesh: bool,
    topology: vk::PrimitiveTopology,
    rect_list: bool,
    early_z: bool,
    pass: PassFormats,
}

/// Result of asking a pipeline cache for a pipeline.
enum Lookup {
    Ready(vk::Pipeline),
    /// Being built on a worker (ticket).
    Pending(u64),
    /// No program, unsupported topology, or the build failed.
    Unavailable,
}

/// Compiled graphics pipelines keyed by the title's PSO pointer, primitive topology and the
/// attachment formats of the pass they are drawn in.
///
/// This is the hook for the RDNA 2 -> SPIR-V graphics compiler: register a VS+PS SPIR-V pair
/// per PSO with [`ShaderPipelineCache::insert_graphics`] (or
/// [`ShaderPipelineCache::insert_graphics_with_state`] to carry blend / cull / depth state)
/// and the presenter builds one `VkPipeline` per key on its compile pool the first time a draw
/// needs it ([`crate::compile_pool`]). Draws recorded while that PSO is bound then run through
/// it instead of the HUD. Topology 17 (RECTLIST) pipelines get the
/// [`pipeline::rect_list_geometry_shader`] stage.
///
/// Contract for registered modules: entry point `main`, no vertex-input bindings, outputs /
/// inputs at user locations are `vec4`s of f32, and the compiled pipeline layout: set 0
/// empty, set 1 the bindless arrays of [`BindlessResources`], one 112-byte
/// `VERTEX | FRAGMENT` push-constant range holding [`AbiPushConstants`].
#[derive(Default)]
pub struct ShaderPipelineCache {
    sources: HashMap<usize, Program>,
    /// Sole owner of every live compiled `VkPipeline`, keyed by canonical static state.
    compiled_pipelines: HashMap<CompiledKey, vk::Pipeline>,
    /// Canonical keys currently being built and their ticket.
    compiled_pending: HashMap<CompiledKey, u64>,
    /// Canonical keys whose build failed (each tried once).
    compiled_failed: HashSet<CompiledKey>,
    /// Non-owning fast lookup from per-PSO `PipelineKey` into `compiled_pipelines`.
    pipelines: HashMap<PipelineKey, vk::Pipeline>,
    /// Per-PSO keys waiting on a build ticket.
    pending: HashMap<PipelineKey, u64>,
    /// Every in-flight build ticket mapped to its canonical key.
    tickets: HashMap<u64, CompiledKey>,
    /// Stale pipelines retired before shutdown; destroyed with the rest once the GPU is idle.
    retired: Vec<vk::Pipeline>,
    failed: HashSet<PipelineKey>,
    /// Finished `vkCreateGraphicsPipelines` builds and their total worker time (µs), cumulative.
    pub builds: u64,
    pub build_us: u64,
    /// Distinct `(PSO, pass, topology)` lookups satisfied immediately by an already-built
    /// canonical EDS `VkPipeline` without submitting a new driver compile.
    pub dedup_hits: u64,
    /// Pipeline keys submitted since the last [`Self::take_new_keys`] (m6 p3g: the frontend
    /// logs them as recipe variants so a later run can build them before their first draw).
    new_keys: Vec<PipelineVariant>,
    /// Tickets of builds queued ahead of their first draw (low priority until a draw asks).
    low: HashSet<u64>,
}

/// One `(PSO, topology, RECTLIST, pass formats)` pipeline build request.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineVariant {
    pub pso: usize,
    pub topology: vk::PrimitiveTopology,
    pub rect_list: bool,
    pub pass: PassFormats,
}

impl ShaderPipelineCache {
    /// Keys whose build was submitted since the last call.
    pub fn take_new_keys(&mut self) -> Vec<PipelineVariant> {
        std::mem::take(&mut self.new_keys)
    }

    /// Register (or replace) the SPIR-V pair for `pso_key` with the default state
    /// (alpha blending, no culling, no depth test).
    pub fn insert_graphics(&mut self, pso_key: usize, vs_spirv: Vec<u32>, fs_spirv: Vec<u32>) {
        self.insert_graphics_with_state(pso_key, vs_spirv, fs_spirv, GraphicsState::default());
    }

    /// Register (or replace) the SPIR-V pair and fixed-function state for `pso_key`.
    pub fn insert_graphics_with_state(&mut self, pso_key: usize, vs_spirv: Vec<u32>, fs_spirv: Vec<u32>, state: GraphicsState) {
        let vs_sig = spirv_sig(&vs_spirv);
        let fs_sig = spirv_sig(&fs_spirv);
        let has_fs = !fs_spirv.is_empty();
        self.insert_program(
            pso_key,
            Program { pair: StoredPair::Strong(Arc::new(vs_spirv), Arc::new(fs_spirv)), has_fs, vs_sig, fs_sig, state, gs_slots: None, mesh: false },
        );
    }

    /// Register (or replace) a mesh pipeline for `pso_key`: a `MeshEXT` module and an optional
    /// fragment module (empty = no fragment stage, depth-only passes). Drawn by
    /// `RecordedCmd::DrawMeshTasks*`; the topology of the draw is ignored.
    pub fn insert_mesh_with_state(&mut self, pso_key: usize, ms_spirv: Vec<u32>, fs_spirv: Vec<u32>, state: GraphicsState) {
        let vs_sig = spirv_sig(&ms_spirv);
        let fs_sig = spirv_sig(&fs_spirv);
        let has_fs = !fs_spirv.is_empty();
        self.insert_program(
            pso_key,
            Program { pair: StoredPair::Strong(Arc::new(ms_spirv), Arc::new(fs_spirv)), has_fs, vs_sig, fs_sig, state, gs_slots: None, mesh: true },
        );
    }

    /// Fixed-function state registered for `pso_key` (trace output, m6 p3f).
    pub fn state_of(&self, pso_key: usize) -> Option<GraphicsState> {
        self.sources.get(&pso_key).map(|p| p.state)
    }

    /// Whether `pso_key` is a registered mesh pipeline.
    pub fn is_mesh(&self, pso_key: usize) -> bool {
        self.sources.get(&pso_key).is_some_and(|p| p.mesh)
    }

    /// Whether `pso_key` is a registered vertex-only (depth/stencil-only, no fragment stage)
    /// graphics pipeline.
    pub fn is_vs_only(&self, pso_key: usize) -> bool {
        self.sources.get(&pso_key).is_some_and(|p| !p.mesh && !p.has_fs)
    }

    /// Number of built `VkPipeline`s belonging to vertex-only graphics PSOs.
    pub fn vs_only_built_len(&self) -> usize {
        self.compiled_pipelines.keys().filter(|k| !k.mesh && k.fs_sig.2 == 0).count()
    }

    pub fn force_early_z_built_len(&self) -> usize {
        self.pipelines.keys().filter(|k| k.force_early_z).count()
    }

    /// Register (or replace) a program whose modules are shared with the caller (no copy):
    /// `mesh` = `vs` is a `MeshEXT` module.
    pub fn insert_shared(&mut self, pso_key: usize, vs: Arc<Vec<u32>>, fs: Arc<Vec<u32>>, state: GraphicsState, mesh: bool) {
        self.insert_shared_weak(pso_key, &vs, &fs, state, mesh, None);
    }

    /// Register (or replace) a program backed by weak `Arc`s + a lazy disk reloader when
    /// `reload` is `Some` (dropping ~1.5 GiB of resident SPIR-V once builds complete), or strong
    /// `Arc`s when `reload` is `None`.
    pub fn insert_shared_weak(
        &mut self,
        pso_key: usize,
        vs: &Arc<Vec<u32>>,
        fs: &Arc<Vec<u32>>,
        state: GraphicsState,
        mesh: bool,
        reload: Option<SpirvPairReloader>,
    ) {
        let vs_sig = spirv_sig(vs);
        let fs_sig = spirv_sig(fs);
        let has_fs = !fs.is_empty();
        let pair = match reload {
            Some(reload) => StoredPair::Weak { vs: Arc::downgrade(vs), fs: Arc::downgrade(fs), reload },
            None => StoredPair::Strong(Arc::clone(vs), Arc::clone(fs)),
        };
        self.insert_program(pso_key, Program { pair, has_fs, vs_sig, fs_sig, state, gs_slots: None, mesh });
    }

    fn insert_program(&mut self, pso_key: usize, prog: Program) {
        self.sources.insert(pso_key, prog);
        self.failed.retain(|k| k.pso != pso_key);
        self.pending.retain(|k, _| k.pso != pso_key);
        self.pipelines.retain(|k, _| k.pso != pso_key);
    }

    pub fn contains(&self, pso_key: usize) -> bool {
        self.sources.contains_key(&pso_key)
    }

    pub fn is_ready_any(&self, pso_key: usize) -> bool {
        self.pipelines.keys().any(|k| k.pso == pso_key)
    }

    /// Number of registered PSOs.
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Number of unique `VkPipeline`s built so far.
    pub fn built_len(&self) -> usize {
        self.compiled_pipelines.len()
    }

    /// Number of pipeline builds that failed (each canonical key is tried once).
    pub fn failed_len(&self) -> usize {
        self.compiled_failed.len()
    }

    /// Builds queued or running.
    pub fn pending_len(&self) -> usize {
        self.compiled_pending.len()
    }

    fn lookup(
        &mut self,
        pool: &mut CompilePool,
        layout: vk::PipelineLayout,
        pso: usize,
        d3d_topology: u32,
        caps: (bool, bool),
        pass: &PassFormats,
        force_early_z: bool,
    ) -> Lookup {
        let (mesh, has_fs) = self.sources.get(&pso).map_or((false, false), |p| (p.mesh, p.has_fs));
        let (topology, rect_list) = if mesh {
            (vk::PrimitiveTopology::TRIANGLE_LIST, false)
        } else {
            let Some(t) = compiled_topology(d3d_topology, caps.0, caps.1) else { return Lookup::Unavailable };
            t
        };
        let force_early_z = force_early_z && has_fs;
        self.lookup_key(pool, layout, PipelineKey { pso, topology, rect_list, force_early_z, pass: pass.clone() }, true)
    }

    /// [`Self::lookup`] for an explicit key; `log` records a newly submitted key in
    /// `new_keys` (off for builds replayed from the recipe log).
    fn lookup_key(&mut self, pool: &mut CompilePool, layout: vk::PipelineLayout, key: PipelineKey, log: bool) -> Lookup {
        let (pso, topology, rect_list, force_early_z) = (key.pso, key.topology, key.rect_list, key.force_early_z);
        if let Some(p) = self.pipelines.get(&key) {
            return Lookup::Ready(*p);
        }
        if self.failed.contains(&key) {
            return Lookup::Unavailable;
        }
        if let Some(&t) = self.pending.get(&key) {
            // A draw waits for a build that was queued ahead of use: move it up.
            if log && self.low.remove(&t) {
                pool.bump(t);
            }
            return Lookup::Pending(t);
        }
        let use_eds = pipeline::eds_enabled();
        let ckey = {
            let Some(prog) = self.sources.get(&pso) else { return Lookup::Unavailable };
            let cstate = if use_eds { pipeline::canonical_eds_state(&prog.state) } else { prog.state };
            let ctopo = if use_eds && !prog.mesh && !rect_list {
                pipeline::canonical_topology(topology)
            } else {
                topology
            };
            let early_z = prog.has_fs && (force_early_z || prog.state.depth_before_shader);
            CompiledKey {
                vs_sig: prog.vs_sig,
                fs_sig: prog.fs_sig,
                state: cstate,
                mesh: prog.mesh,
                topology: ctopo,
                rect_list,
                early_z,
                pass: key.pass.clone(),
            }
        };
        if let Some(&p) = self.compiled_pipelines.get(&ckey) {
            self.pipelines.insert(key, p);
            self.dedup_hits += 1;
            return Lookup::Ready(p);
        }
        if self.compiled_failed.contains(&ckey) {
            self.failed.insert(key);
            return Lookup::Unavailable;
        }
        if let Some(&t) = self.compiled_pending.get(&ckey) {
            self.pending.insert(key, t);
            if log && self.low.remove(&t) {
                pool.bump(t);
            }
            return Lookup::Pending(t);
        }
        let pass = &key.pass;
        let Some(prog) = self.sources.get_mut(&pso) else { return Lookup::Unavailable };
        let Some((vs, fs)) = prog.pair.load() else {
            static WARNED: std::sync::OnceLock<Mutex<HashSet<usize>>> = std::sync::OnceLock::new();
            if WARNED.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner()).insert(pso) {
                eprintln!("[hamlet-vk] weak SPIR-V reload failed for PSO 0x{pso:x}");
            }
            return Lookup::Unavailable;
        };
        if spirv_sig(&vs) != prog.vs_sig || spirv_sig(&fs) != prog.fs_sig {
            static SIG_WARNED: std::sync::OnceLock<Mutex<HashSet<usize>>> = std::sync::OnceLock::new();
            if SIG_WARNED.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner()).insert(pso) {
                eprintln!("[hamlet-vk] weak SPIR-V reload signature mismatch for PSO 0x{pso:x}");
            }
        }
        let gs = if rect_list {
            let slots = prog.gs_slots.get_or_insert_with(|| rect_list_slots(&vs, &fs).map_err(|e| format!("{e:#}")));
            match slots {
                Ok(s) => Some(pipeline::rect_list_geometry_shader(s)),
                Err(e) => {
                    eprintln!("[hamlet-vk] RECTLIST stage for PSO 0x{pso:x} unavailable: {e}");
                    self.compiled_failed.insert(ckey);
                    self.failed.insert(key);
                    return Lookup::Unavailable;
                }
            }
        } else {
            None
        };
        let job = JobKind::Graphics {
            layout,
            pass: pass.clone(),
            topology: ckey.topology,
            vs,
            fs,
            gs,
            state: ckey.state,
            mesh: prog.mesh,
            force_early_z: ckey.early_z,
            label: format!("pso=0x{pso:x} {:?} rect={rect_list} mesh={} earlyz={}", ckey.topology, prog.mesh, ckey.early_z),
        };
        let t = if log {
            if !force_early_z {
                // Record original topology so offline/non-EDS warm replays exact variants.
                self.new_keys.push(PipelineVariant { pso, topology, rect_list, pass: pass.clone() });
            }
            pool.submit(job)
        } else {
            let t = pool.submit_low(job);
            self.low.insert(t);
            t
        };
        self.compiled_pending.insert(ckey.clone(), t);
        self.tickets.insert(t, ckey);
        self.pending.insert(key, t);
        Lookup::Pending(t)
    }

    /// Take a finished build of this cache (`Err` hands back another cache's build).
    fn finish(&mut self, d: Done) -> Result<(), Done> {
        let Some(ckey) = self.tickets.remove(&d.ticket) else { return Err(d) };
        self.low.remove(&d.ticket);
        self.builds += 1;
        self.build_us += d.module_us + d.create_us;
        let current = self.compiled_pending.get(&ckey) == Some(&d.ticket);
        if current {
            self.compiled_pending.remove(&ckey);
        }
        let waiting: Vec<PipelineKey> = self
            .pending
            .iter()
            .filter_map(|(k, &t)| (t == d.ticket).then(|| k.clone()))
            .collect();
        for k in &waiting {
            self.pending.remove(k);
        }
        match d.result {
            Ok(p) if current => {
                self.compiled_pipelines.insert(ckey, p);
                for k in waiting {
                    self.pipelines.insert(k, p);
                }
            }
            Ok(p) => self.retired.push(p),
            Err(e) if current => {
                eprintln!("[hamlet-vk] compiled pipeline ({:?}, rect={}, mesh={}) failed: {e}", ckey.topology, ckey.rect_list, ckey.mesh);
                self.compiled_failed.insert(ckey);
                for k in waiting {
                    self.failed.insert(k);
                }
            }
            Err(_) => {}
        }
        Ok(())
    }

    fn destroy_pipelines(&mut self, device: &ash::Device) {
        self.pipelines.clear();
        for (_, p) in self.compiled_pipelines.drain() {
            unsafe { device.destroy_pipeline(p, None) };
        }
        for p in self.retired.drain(..) {
            unsafe { device.destroy_pipeline(p, None) };
        }
    }
}

/// Geometry-stage interface for a VS/FS pair: every VS output location, `Flat` where the
/// fragment input at that location is flat.
pub(crate) fn rect_list_slots(vs: &[u32], fs: &[u32]) -> Result<Vec<InterfaceSlot>> {
    let outs = pipeline::vertex_output_locations(vs)?;
    let ins = if fs.is_empty() { Vec::new() } else { pipeline::fragment_input_locations(fs)? };
    Ok(outs.into_iter().map(|(loc, _)| (loc, ins.iter().any(|&(l, f)| l == loc && f))).collect())
}

/// D3D_PRIMITIVE_TOPOLOGY -> Vulkan topology for the compiled path (`None` = HUD fallback).
/// 0 (undefined) is treated as a triangle list; point lists need `maintenance5` because
/// compiled vertex shaders do not write `PointSize`.
pub fn vk_topology(d3d: u32, maintenance5: bool) -> Option<vk::PrimitiveTopology> {
    Some(match d3d {
        0 | 4 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        1 if maintenance5 => vk::PrimitiveTopology::POINT_LIST,
        _ => return None,
    })
}

/// [`vk_topology`] plus RECTLIST: topology 17 draws triangles through the expansion
/// geometry stage (needs `geometryShader`). Returns `(input topology, rect_list)`.
pub fn compiled_topology(d3d: u32, maintenance5: bool, geometry_shader: bool) -> Option<(vk::PrimitiveTopology, bool)> {
    if d3d == D3D_TOPOLOGY_RECT_LIST {
        return geometry_shader.then_some((vk::PrimitiveTopology::TRIANGLE_LIST, true));
    }
    vk_topology(d3d, maintenance5).map(|t| (t, false))
}

/// Viewport limits of the physical device.
#[derive(Debug, Clone, Copy)]
pub struct ViewportLimits {
    pub max_dims: [u32; 2],
    pub bounds: [f32; 2],
}

impl Default for ViewportLimits {
    /// Spec minimums.
    fn default() -> Self {
        Self { max_dims: [4096, 4096], bounds: [-8192.0, 8191.0] }
    }
}

/// Largest right/bottom edge any viewport or scissor of the frame reaches: the size of the
/// render target the title is drawing into.
pub fn frame_reference_size(cmds: &[RecordedCmd]) -> (f32, f32) {
    let (mut w, mut h) = (0.0f32, 0.0f32);
    for c in cmds {
        match *c {
            RecordedCmd::SetViewport { x, y, w: vw, h: vh, .. } if (x + vw).is_finite() && (y + vh).is_finite() => {
                w = w.max(x + vw);
                h = h.max(y + vh);
            }
            RecordedCmd::SetScissor { right, bottom, .. } => {
                w = w.max(right as f32);
                h = h.max(bottom as f32);
            }
            _ => {}
        }
    }
    (w, h)
}

/// Per-axis factor shrinking a `reference`-sized target onto `extent` (1.0 when it fits).
pub fn viewport_scale(reference: (f32, f32), extent: vk::Extent2D) -> (f32, f32) {
    let axis = |r: f32, e: u32| if r > e as f32 && e > 0 { e as f32 / r } else { 1.0 };
    (axis(reference.0, extent.width), axis(reference.1, extent.height))
}

/// Vulkan viewport for a recorded D3D12 viewport `[x, y, w, h, min_depth, max_depth]`:
/// scaled by `scale`, clamped to the device limits, with a negative height so D3D12/Xbox
/// NDC (+Y up) maps 1:1 without shader edits. `None` or a degenerate viewport covers `extent`.
pub fn compiled_viewport(
    vp: Option<[f32; 6]>,
    scale: (f32, f32),
    extent: vk::Extent2D,
    limits: ViewportLimits,
) -> vk::Viewport {
    let depth = |d: f32, default: f32| if d.is_nan() { default } else { d.clamp(0.0, 1.0) };
    let full = [0.0, 0.0, extent.width as f32, extent.height as f32, 0.0, 1.0];
    let v = match vp {
        Some(v) if v[..4].iter().all(|f| f.is_finite()) && v[2] > 0.0 && v[3] > 0.0 => v,
        _ => full,
    };
    let [bmin, bmax] = limits.bounds;
    let w = (v[2] * scale.0).clamp(1.0, limits.max_dims[0] as f32);
    let h = (v[3] * scale.1).clamp(1.0, limits.max_dims[1] as f32);
    let x = (v[0] * scale.0).clamp(bmin, (bmax - w).max(bmin));
    let y = (v[1] * scale.1).clamp(bmin, (bmax - h).max(bmin));
    vk::Viewport { x, y: y + h, width: w, height: -h, min_depth: depth(v[4], 0.0), max_depth: depth(v[5], 1.0) }
}

/// Render-area extent for an attachmentless (UAV-only) graphics pass, where the title called
/// `OMSetRenderTargets(0, NULL, ..., NULL)` and rasterises directly into storage buffers/images
/// (e.g., coarse 3D light-cluster binning). Derived from the active viewport, else scissor,
/// else the swapchain extent.
pub fn attachmentless_extent(
    vp: Option<[f32; 6]>,
    sc: Option<[i32; 4]>,
    fallback: vk::Extent2D,
    limits: ViewportLimits,
) -> vk::Extent2D {
    let max_w = limits.max_dims[0].max(1);
    let max_h = limits.max_dims[1].max(1);
    if let Some(v) = vp
        && v[..4].iter().all(|f| f.is_finite())
        && v[2] > 0.0
        && v[3] > 0.0
    {
        let w = (v[0] + v[2]).ceil().clamp(1.0, max_w as f32) as u32;
        let h = (v[1] + v[3]).ceil().clamp(1.0, max_h as f32) as u32;
        return vk::Extent2D { width: w, height: h };
    }
    if let Some([l, t, r, b]) = sc
        && r > l
        && b > t
        && r > 0
        && b > 0
    {
        return vk::Extent2D {
            width: (r as u32).clamp(1, max_w),
            height: (b as u32).clamp(1, max_h),
        };
    }
    vk::Extent2D {
        width: fallback.width.clamp(1, max_w),
        height: fallback.height.clamp(1, max_h),
    }
}

/// `pixel_watch.json` `kind` of a command that writes targets.
fn watch_kind(c: &RecordedCmd) -> Option<&'static str> {
    Some(match c {
        RecordedCmd::DrawInstanced { .. } => "draw",
        RecordedCmd::DrawIndexedInstanced { .. } => "draw-indexed",
        RecordedCmd::DrawIndirect { .. } => "draw-indirect",
        RecordedCmd::DrawMeshTasks { .. } => "draw-mesh",
        RecordedCmd::DrawMeshTasksIndirect { .. } => "draw-mesh-indirect",
        RecordedCmd::Dispatch { .. } => "dispatch",
        RecordedCmd::DispatchIndirect { .. } => "dispatch-indirect",
        _ => return None,
    })
}

/// Commands that end a pass for `HAMLET_PIXEL_WATCH` (the set `HAMLET_SNAP_CMDS=passes` uses).
fn watch_boundary(c: &RecordedCmd) -> bool {
    matches!(
        c,
        RecordedCmd::SetRenderTargets { .. }
            | RecordedCmd::ClearTarget { .. }
            | RecordedCmd::ClearDepthStencil { .. }
            | RecordedCmd::Dispatch { .. }
            | RecordedCmd::DispatchIndirect { .. }
            | RecordedCmd::CopyImage { .. }
            | RecordedCmd::CopyImageToBuffer { .. }
            | RecordedCmd::PresentSource { .. }
    )
}

/// `HAMLET_COMPUTE_DIAG=0`: compute dispatches run without the diagnostics buffer.
fn compute_diag_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_COMPUTE_DIAG").is_ok_and(|v| v == "0"))
}

/// `HAMLET_MESH_DIAG=1`: mesh draws ask their program for the diagnostics report
/// (`markers::MeshDiagReport`; needs `HAMLET_GPU_MARKERS=1` for the buffer).
fn mesh_diag_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_MESH_DIAG").is_ok_and(|v| v == "1"))
}

/// Vulkan scissor for a recorded D3D12 rect `[left, top, right, bottom]`, scaled by `scale`
/// and clamped to `extent` (never negative). `None` covers `extent`.
pub fn compiled_scissor(sc: Option<[i32; 4]>, scale: (f32, f32), extent: vk::Extent2D) -> vk::Rect2D {
    let Some([l, t, r, b]) = sc else {
        return vk::Rect2D { offset: vk::Offset2D::default(), extent };
    };
    let lo = |v: i32, s: f32, e: u32| ((v.max(0) as f32 * s).floor() as u32).min(e);
    let hi = |v: i32, s: f32, e: u32, min: u32| ((v.max(0) as f32 * s).ceil() as u32).clamp(min, e);
    let x0 = lo(l, scale.0, extent.width);
    let y0 = lo(t, scale.1, extent.height);
    let x1 = hi(r, scale.0, extent.width, x0);
    let y1 = hi(b, scale.1, extent.height, y0);
    vk::Rect2D {
        offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 },
        extent: vk::Extent2D { width: x1 - x0, height: y1 - y0 },
    }
}

/// Depth aspect byte size per pixel for 2-step `D32S8 <-> D32` / `D16S8 <-> D16` copies.
fn depth_aspect_bytes(f: vk::Format) -> Option<u32> {
    Some(match f {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => 4,
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
        _ => return None,
    })
}

/// Byte size per texel for uncompressed colour formats supported by `vkCmdCopyImage`.
fn format_texel_bytes(f: vk::Format) -> Option<u32> {
    Some(match f {
        vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SINT
        | vk::Format::A8_UNORM_KHR => 1,
        vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT
        | vk::Format::B5G6R5_UNORM_PACK16
        | vk::Format::B5G5R5A1_UNORM_PACK16
        | vk::Format::B4G4R4A4_UNORM_PACK16 => 2,
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::R32_SFLOAT => 4,
        vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32_SFLOAT => 8,
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

/// `PresentX` source rectangle clamped to the image (`None` when empty).
pub fn present_src_rect(rect: [i32; 4], extent: vk::Extent2D) -> Option<[vk::Offset3D; 2]> {
    let [l, t, r, b] = rect;
    let (w, h) = (extent.width as i32, extent.height as i32);
    let (x0, y0, x1, y1) = if r > l && b > t { (l.clamp(0, w), t.clamp(0, h), r.clamp(0, w), b.clamp(0, h)) } else { (0, 0, w, h) };
    (x1 > x0 && y1 > y0).then_some([vk::Offset3D { x: x0, y: y0, z: 0 }, vk::Offset3D { x: x1, y: y1, z: 1 }])
}

/// DXGI index format -> Vulkan (`None` for anything but R16/R32_UINT).
fn vk_index_type(dxgi: u32) -> Option<(vk::IndexType, u64)> {
    match dxgi {
        42 => Some((vk::IndexType::UINT32, 4)),
        57 => Some((vk::IndexType::UINT16, 2)),
        _ => None,
    }
}

/// Where the last `present_frame` spent its time (µs), for the `PresentX` phase timers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FramePhases {
    pub fence_wait_us: u64,
    /// Wait for every frame in flight before queued descriptor changes.
    pub descriptor_wait_us: u64,
    pub prepare_us: u64,
    pub acquire_us: u64,
    /// Sparse VA bind planning and pre-frame `vkQueueBindSparse` submission.
    pub sparse_us: u64,
    /// Command recording, including pipeline builds and queued texture copies.
    pub record_us: u64,
    pub pipeline_build_us: u64,
    pub pipelines_built: u64,
    /// Texture copies recorded into this frame and their bytes.
    pub upload_copies: u64,
    pub upload_bytes: u64,
    pub submit_us: u64,
    pub present_us: u64,
    /// Time the present thread waited for pipeline builds (bounded per frame in async mode).
    pub pipeline_wait_us: u64,
    /// Draws / dispatches skipped because their pipeline was still being built.
    pub pipeline_misses: u64,
    /// Pipeline builds queued or running when recording finished.
    pub pipelines_in_flight: u64,
    /// Recording time spent in compiled dispatches (barriers, storage-image transitions,
    /// pipeline lookup, the dispatch), the dispatches recorded, and the storage-image layout
    /// transitions they recorded.
    pub dispatch_us: u64,
    pub dispatches: u64,
    pub storage_transitions: u64,
}

struct FrameSync {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    /// Per-slot overflow primary command buffers lazily allocated from `pool` only when a frame
    /// has a rare mid-frame sparse conflict split (reset automatically with `pool`).
    extra_cmds: Vec<vk::CommandBuffer>,
    image_available: vk::Semaphore,
    in_flight: vk::Fence,
}

/// Active sparse timeline and segment state threaded through [`VkPresenter::record`] for both
/// `present_frame` and `submit_offscreen`.
struct SparseSubmitState {
    splits: Vec<MidFrameSparseSplit>,
    next_split: usize,
    /// Consumed by segment 0 only (`None` for offscreen submits or after segment 0 submits).
    pending_image_available: Option<vk::Semaphore>,
    /// `sparse_timeline` `(semaphore, value)` waited on by the current graphics segment at `ALL_COMMANDS`.
    pending_sparse_wait: Option<(vk::Semaphore, u64)>,
    /// Current command buffer being recorded (starts as `frames[slot].cmd`).
    cur_cmd: vk::CommandBuffer,
    /// Whether any intermediate graphics segment was already submitted for this frame.
    had_mid_frame_split: bool,
}

/// Counters describing the presenter's lifetime so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresenterStats {
    /// `SyncDepthStorage` copies done / skipped (m6 p3i).
    pub depth_storage_syncs: [u64; 2],
    pub presented_frames: u64,
    pub skipped_frames: u64,
    pub swapchain_recreations: u64,
    /// Title draws executed on the GPU (HUD tiles + compiled-pipeline draws).
    pub gpu_draws: u64,
    /// Of those, draws that ran a compiled pipeline.
    pub compiled_draws: u64,
    /// Draws not executed (no compiled pipeline while a render target was bound, or legacy
    /// swapchain draws in a frame that presents a resolved source image).
    pub dropped_draws: u64,
    /// Frames whose swapchain image was a blit of a `PresentSource` image.
    pub blit_presents: u64,
    /// Compiled `DrawIndexedInstanced` draws that ran `vkCmdDrawIndexed` on the title's
    /// index buffer.
    pub indexed_draws: u64,
    /// Compiled indexed draws without a usable index buffer (drawn non-indexed).
    pub unindexed_fallbacks: u64,
    /// Of those: `[no index buffer bound, format not R16/R32_UINT, range past the view,
    /// address outside imported host memory]`.
    pub unindexed_reasons: [u64; 4],
    /// Frames written by `HAMLET_SCREENSHOT`.
    pub screenshots: u64,
    pub extent: (u32, u32),
    pub image_count: u32,
    /// `vkCmdDispatch` calls executed (compiled compute pipelines).
    pub gpu_dispatches: u64,
    /// Dispatches not executed: `[no compute PSO bound, no compiled program registered for it,
    /// pipeline build failed, zero-sized grid]`.
    pub skipped_dispatches: [u64; 4],
    /// `RemapGuestPages` commands replayed / page-table entries they rewrote.
    pub page_remaps: u64,
    pub remapped_pages: u64,
    /// Remapped pages whose pool page could not be imported (they read the zero page), and
    /// pool windows imported for remaps (m6 p3f).
    pub unresolved_remap_pages: u64,
    pub pool_imports: u64,
    /// Draws with zero instances or vertices (skipped, as on D3D12).
    pub empty_draws: u64,
    /// Draws / dispatches skipped because their pipeline was still being built on the
    /// compile pool (async mode only).
    pub pipeline_miss_draws: u64,
    pub pipeline_miss_dispatches: u64,
    /// `ExecuteIndirect` work executed: `vkCmdDraw[Indexed]Indirect[Count]` calls and
    /// `vkCmdDispatchIndirect` calls.
    pub indirect_draws: u64,
    pub indirect_dispatches: u64,
    /// `vkCmdDrawMeshTasks[Indirect[Count]]EXT` calls recorded.
    pub mesh_draws: u64,
    /// Of [`Self::mesh_draws`]: direct `DispatchMesh(x, y, z)` draws (`vkCmdDrawMeshTasksEXT`).
    pub mesh_direct_draws: u64,
    /// `vkCmdSetDepthBias` calls with a non-zero constant or slope factor (m6 p3m12).
    pub depth_bias_binds: u64,
    /// `vkCmdSetDepthBounds` calls: `[all, with bounds other than 0..1]` (m6 p3m12).
    pub depth_bounds_binds: [u64; 2],
    /// Compiled draws (direct + indirect) executed with a vertex-only (depth/stencil-only) PSO.
    pub vs_only_draws: u64,
    /// Compiled draws executed with `SetPixelShaderDepthForceZOrderX` early-Z enabled (m6 p3m14a).
    pub force_early_z_draws: u64,
    /// Occlusion queries: `[begun, resolved via vkCmdCopyQueryPoolResults, resolved empty/0, split across passes]` (m6 p3m14a).
    pub occlusion_queries: [u64; 4],
    /// Partial-rectangle clears executed via `vkCmdClearAttachments`: `[rtv, dsv]` (m6 p3m14a).
    pub partial_rect_clears: [u64; 2],
    /// Mesh draws skipped: `[no mesh pipeline for the PSO, arguments unusable, mesh off]`.
    pub mesh_skipped: [u64; 3],
    /// Non-mesh draws whose bound PSO is a mesh pipeline (skipped).
    pub mesh_pso_plain_draws: u64,
    /// `ExecuteIndirect` work skipped: `[argument buffer not in imported memory, count buffer
    /// unusable, no usable index buffer, unusable stride]`.
    pub indirect_skipped: [u64; 4],
    /// Open frames submitted without a present ([`VkPresenter::submit_offscreen`]).
    pub flush_submits: u64,
    /// `RecordedCmd::CopyBuffer` run as `vkCmdCopyBuffer` (count, bytes) / copied by the CPU at
    /// record time because a range was not imported.
    pub gpu_copies: u64,
    pub gpu_copy_bytes: u64,
    pub copy_fallbacks: u64,
    /// `RecordedCmd::CopyImage` run as `vkCmdCopyImage` / skipped (incompatible or out-of-range).
    pub gpu_image_copies: u64,
    pub image_copy_skipped: u64,
    /// m6 p3m4: UAV -> BC raw-block copies / BC -> BC copies run, and skipped (bad shape,
    /// format mismatch, missing image or scratch).
    pub bc_copies: u64,
    pub bc_to_bc_copies: u64,
    pub bc_copy_skipped: u64,
}

/// SPIR-V word threshold above which an uncached 3D compute PSO is treated as a multi-second
/// LLPC compile and allowed to use the per-frame async wait budget instead of freezing the window.
const HEAVY_COMPUTE_SPIRV_WORDS: usize = 150_000;

/// `HAMLET_ASYNC_COMPUTE_3D=0`: force 3D indirect / heavy compute dispatches to block until
/// compiled (default ON so unseen multi-second gameplay material shaders compile asynchronously
/// without freezing the window).
fn async_compute_3d_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("HAMLET_ASYNC_COMPUTE_3D").is_ok_and(|v| v == "0"))
}

/// Whether a compute dispatch may use the bounded per-frame async pipeline wait budget instead of
/// blocking indefinitely. Pre-3D startup/bake dispatches, sync-mode callers, direct compute
/// dispatches (which write persistent indirect-arg / culling / bake state), and ray-query setup
/// dispatches always block; only heavy (`>= 150k` words) non-ray-query indirect material-shading
/// dispatches in active 3D gameplay use the bounded async budget so unseen multi-second material
/// permutations never freeze the window.
pub(crate) fn compute_dispatch_allows_async(
    in_3d: bool,
    is_async_mode: bool,
    async_enabled: bool,
    is_indirect: bool,
    is_heavy: bool,
    uses_ray_query: bool,
) -> bool {
    in_3d && is_async_mode && async_enabled && is_indirect && is_heavy && !uses_ray_query
}

/// Compiled compute pipelines keyed by the title's PSO pointer (one `VkPipeline` each, built
/// on the compile pool at the first dispatch, against the compiled layout).
#[derive(Default)]
pub struct ComputePipelineCache {
    sources: HashMap<usize, ComputeProgram>,
    /// Compute PSOs whose SPIR-V declares `OpCapability RayQueryKHR` (persists after `sources` removal).
    ray_query_psos: HashSet<usize>,
    /// Compute PSOs whose SPIR-V exceeds [`HEAVY_COMPUTE_SPIRV_WORDS`] (multi-second LLPC builds).
    heavy_psos: HashSet<usize>,
    pipelines: HashMap<usize, vk::Pipeline>,
    pending: HashMap<usize, u64>,
    tickets: HashMap<u64, usize>,
    failed: HashSet<usize>,
    /// Tickets of builds queued at registration (low priority until a dispatch asks).
    low: HashSet<u64>,
    /// Finished compute pipeline builds and their total worker time (µs), cumulative.
    pub builds: u64,
    pub build_us: u64,
}

struct ComputeProgram {
    spirv: Arc<Vec<u32>>,
    local_x: u32,
    wave_size: u32,
}

impl ComputePipelineCache {
    /// Register the SPIR-V of `pso_key` (`local_x` = work-group X size, `wave_size` = 32 or 64).
    /// A re-registration with the same key keeps the pipeline already built.
    pub fn insert_compute(&mut self, pso_key: usize, spirv: Vec<u32>, local_x: u32, wave_size: u32) {
        self.insert_compute_shared(pso_key, Arc::new(spirv), local_x, wave_size);
    }

    /// [`Self::insert_compute`] with a module shared with the caller (no copy).
    pub fn insert_compute_shared(&mut self, pso_key: usize, spirv: Arc<Vec<u32>>, local_x: u32, wave_size: u32) {
        self.sources.entry(pso_key).or_insert_with(|| {
            if crate::hw_rt::spirv_uses_ray_query(&spirv) {
                self.ray_query_psos.insert(pso_key);
            }
            if spirv.len() >= HEAVY_COMPUTE_SPIRV_WORDS {
                self.heavy_psos.insert(pso_key);
            }
            ComputeProgram { spirv, local_x, wave_size }
        });
    }

    /// Whether `pso_key` was registered with a large SPIR-V module (`>= HEAVY_COMPUTE_SPIRV_WORDS`).
    pub fn is_heavy(&self, pso_key: usize) -> bool {
        self.heavy_psos.contains(&pso_key)
    }

    /// Whether `pso_key` was registered with a `SPV_KHR_ray_query` module (requires `rt_compiled_layout`).
    pub fn uses_ray_query(&self, pso_key: usize) -> bool {
        self.ray_query_psos.contains(&pso_key)
    }

    pub fn contains(&self, pso_key: usize) -> bool {
        self.sources.contains_key(&pso_key)
    }

    pub fn is_ready(&self, pso_key: usize) -> bool {
        self.pipelines.contains_key(&pso_key)
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    pub fn built_len(&self) -> usize {
        self.pipelines.len()
    }

    pub fn failed_len(&self) -> usize {
        self.failed.len()
    }

    /// `Err(1)` no program, `Err(2)` build failed.
    fn lookup(&mut self, pool: &mut CompilePool, layout: vk::PipelineLayout, pso: usize) -> Result<Lookup, usize> {
        self.lookup_with(pool, layout, pso, false)
    }

    /// `ahead`: queued at registration, before any dispatch needs it (low priority).
    fn lookup_with(&mut self, pool: &mut CompilePool, layout: vk::PipelineLayout, pso: usize, ahead: bool) -> Result<Lookup, usize> {
        if let Some(p) = self.pipelines.get(&pso) {
            return Ok(Lookup::Ready(*p));
        }
        if self.failed.contains(&pso) {
            return Err(2);
        }
        if let Some(&t) = self.pending.get(&pso) {
            if !ahead && self.low.remove(&t) {
                pool.bump(t);
            }
            return Ok(Lookup::Pending(t));
        }
        let prog = self.sources.get(&pso).ok_or(1usize)?;
        let job = JobKind::Compute {
            layout,
            spirv: Arc::clone(&prog.spirv),
            local_x: prog.local_x,
            wave: prog.wave_size,
            label: format!("pso=0x{pso:x}"),
        };
        let t = if ahead {
            let t = pool.submit_low(job);
            self.low.insert(t);
            t
        } else {
            pool.submit(job)
        };
        self.pending.insert(pso, t);
        self.tickets.insert(t, pso);
        Ok(Lookup::Pending(t))
    }

    fn finish(&mut self, d: Done) -> Result<(), Done> {
        let Some(pso) = self.tickets.remove(&d.ticket) else { return Err(d) };
        self.low.remove(&d.ticket);
        self.builds += 1;
        self.build_us += d.module_us + d.create_us;
        self.pending.remove(&pso);
        match d.result {
            Ok(p) => {
                self.pipelines.insert(pso, p);
            }
            Err(e) => {
                eprintln!("[hamlet-vk] compute pipeline for PSO 0x{pso:x} failed: {e}");
                self.failed.insert(pso);
            }
        }
        // Compute PSOs have a single VkPipeline; drop the source SPIR-V Arc now so multi-MiB
        // compute shaders are reclaimed immediately once built (or permanently failed).
        self.sources.remove(&pso);
        Ok(())
    }

    fn destroy_pipelines(&mut self, device: &ash::Device) {
        for (_, p) in self.pipelines.drain() {
            unsafe { device.destroy_pipeline(p, None) };
        }
    }
}

/// Push-constant stages of the compiled layout (one 112-byte range shared by every stage):
/// vertex, fragment, compute and (when the device has it) mesh.
pub fn abi_push_stages() -> vk::ShaderStageFlags {
    crate::compiled_stages()
}

/// A mesh draw waiting for its pass and pipeline.
enum MeshDraw {
    Direct([u32; 3]),
    /// Sanitized (or in-place) records `(buffer, offset, stride)`, the command count, the
    /// optional count buffer, and the title's argument address (markers).
    Indirect { src: (vk::Buffer, u64, u32), count: u32, count_buf: Option<(vk::Buffer, u64)>, args: u64 },
}

/// Number of generation-indexed occlusion `VkQueryPool`s (`8 > FRAMES_IN_FLIGHT = 2` so 3/4-frame
/// query rings resolving Frame `N-2` / `N-3` never get evicted and zero-filled before resolve).
const OCCLUSION_QUERY_RING: usize = 8;

/// Per-generation occlusion `VkQueryPool` capacity (`4096 >= 2460` title occlusion query heap size).
const OCCLUSION_QUERY_POOL_CAP: u32 = 4096;

/// `HAMLET_OCCLUSION_PASS_ALL`: diagnostic A/B switch for occlusion query resolves:
/// - `0` (default): normal hardware `vkCmdCopyQueryPoolResults`, `0` on empty/unrecorded slots.
/// - `1`: fill `1` (visible) instead of `0` on empty/unrecorded slots only.
/// - `2`: fill `1` (visible) for ALL resolved occlusion queries (bypassing `vkCmdCopyQueryPoolResults`).
fn occlusion_pass_all_mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("HAMLET_OCCLUSION_PASS_ALL").as_deref() {
        Ok("2") => 2,
        Ok("1") => 1,
        _ => 0,
    })
}

/// Lightweight per-work metadata recorded for `descriptor base 0x0` diagnosis (m6 p3m14a Part B.2).
#[derive(Clone, Debug)]
struct WorkMeta {
    work_n: u32,
    pso_label: String,
    groups: [u32; 3],
    sgprs: [u32; 16],
}

/// An open D3D12 occlusion query awaiting or currently running inside dynamic rendering passes.
#[derive(Clone, Debug)]
struct OpenOcclusionQuery {
    heap: u64,
    index: u32,
    precise: bool,
    vk_slots: Vec<u32>,
}

/// Generation-ring state tracking occlusion queries across [`OCCLUSION_QUERY_RING`] `VkQueryPool`s
/// so 3- or 4-frame query latency rings (`N-2`, `N-3`) survive until `ResolveQueryData`.
struct OcclusionQueryRing {
    frame_gen: u64,
    cur_pool: usize,
    slots_used: [u32; OCCLUSION_QUERY_RING],
    /// Completed `(heap, index) -> (pool_slot, vk_slots)` available for `ResolveQueryData`.
    completed: HashMap<(u64, u32), (usize, Vec<u32>)>,
    /// Per-pool flag set when a later frame resolves queries from `pool_slot != cur_pool`,
    /// so `pool_slot` emits a Sync2 barrier before `vkCmdResetQueryPool` when next reused.
    needs_barrier: [bool; OCCLUSION_QUERY_RING],
    open: Option<OpenOcclusionQuery>,
    active_vk_query: Option<u32>,
}

impl OcclusionQueryRing {
    fn new() -> Self {
        Self {
            frame_gen: 0,
            cur_pool: 0,
            slots_used: [0; OCCLUSION_QUERY_RING],
            completed: HashMap::new(),
            needs_barrier: [false; OCCLUSION_QUERY_RING],
            open: None,
            active_vk_query: None,
        }
    }

    /// Advance to the next ring slot at the start of a frame, evicting only entries from the
    /// slot being recycled (`OCCLUSION_QUERY_RING` frames old). Returns `(pool_slot, needs_barrier)`.
    fn begin_frame(&mut self) -> (usize, bool) {
        self.open = None;
        self.active_vk_query = None;
        let pool_slot = (self.frame_gen % OCCLUSION_QUERY_RING as u64) as usize;
        self.frame_gen = self.frame_gen.wrapping_add(1);
        self.cur_pool = pool_slot;
        self.completed.retain(|_, (s, _)| *s != pool_slot);
        let had_queries = self.slots_used[pool_slot] > 0;
        self.slots_used[pool_slot] = 0;
        let barrier = self.needs_barrier[pool_slot] || had_queries;
        self.needs_barrier[pool_slot] = false;
        (pool_slot, barrier)
    }

    /// Allocate one Vulkan query slot from the current generation's pool for the open D3D12 query.
    fn alloc_vk_slot(&mut self) -> Option<(usize, u32, bool)> {
        if self.active_vk_query.is_some() {
            return None;
        }
        let oq = self.open.as_mut()?;
        let used = self.slots_used[self.cur_pool];
        if used >= OCCLUSION_QUERY_POOL_CAP {
            return None;
        }
        self.slots_used[self.cur_pool] = used + 1;
        oq.vk_slots.push(used);
        self.active_vk_query = Some(used);
        Some((self.cur_pool, used, oq.precise))
    }

    fn take_active_vk_query(&mut self) -> Option<(usize, u32)> {
        self.active_vk_query.take().map(|q| (self.cur_pool, q))
    }

    fn begin_query(&mut self, heap: u64, index: u32, precise: bool) -> Option<(usize, u32)> {
        let ended = self.take_active_vk_query();
        if let Some(prev) = self.open.take() {
            self.completed.insert((prev.heap, prev.index), (self.cur_pool, prev.vk_slots));
        }
        self.open = Some(OpenOcclusionQuery { heap, index, precise, vk_slots: Vec::new() });
        ended
    }

    fn end_query(&mut self, heap: u64, index: u32) -> Option<(usize, u32)> {
        let ended = self.take_active_vk_query();
        if let Some(prev) = self.open.take() {
            let key = (prev.heap, prev.index);
            self.completed.insert(key, (self.cur_pool, prev.vk_slots));
            if key != (heap, index) {
                self.completed.insert((heap, index), (self.cur_pool, Vec::new()));
            }
        } else {
            self.completed.insert((heap, index), (self.cur_pool, Vec::new()));
        }
        ended
    }

    fn lookup_for_resolve(&mut self, heap: u64, index: u32) -> Option<(usize, u32, bool)> {
        let (q_slot, vk_slots) = self.completed.get(&(heap, index))?;
        let &q = vk_slots.last()?;
        let slot = *q_slot;
        let split = vk_slots.len() > 1;
        if slot != self.cur_pool && slot < OCCLUSION_QUERY_RING {
            self.needs_barrier[slot] = true;
        }
        Some((slot, q, split))
    }
}

/// Per-frame barrier & pass-transition counters (`HAMLET_BARRIER_STATS=1`).
#[derive(Default)]
struct BarrierStats {
    pass_transitions_batched: u64,
    pass_transitions_deferred_rebound: u64,
    pass_transitions_deferred_rested: u64,
    copy_buf_batches: u64,
    copy_buf_items: u64,
    copy_bc_batches: u64,
    copy_bc_items: u64,
    depth_sync_barriers: u64,
    noop_set_rt_skipped: u64,
}

fn barrier_stats_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_BARRIER_STATS").is_ok_and(|v| v == "1"))
}

/// Half-open `[a, a+alen)` and `[b, b+blen)` address range overlap test (overflow-safe).
fn ranges_overlap(a: u64, alen: u64, b: u64, blen: u64) -> bool {
    if alen == 0 || blen == 0 {
        return false;
    }
    a < b.saturating_add(blen) && b < a.saturating_add(alen)
}

/// Choose a swapchain present mode from `modes` respecting `HAMLET_PRESENT_MODE` / `HAMLET_VSYNC`.
/// Defaults to `FIFO` (vsync, guaranteed by spec). `HAMLET_PRESENT_MODE=mailbox|immediate|fifo`
/// or `HAMLET_VSYNC=0` prefers `MAILBOX`, falling back to `IMMEDIATE` then `FIFO`.
fn select_present_mode_from(
    modes: &[vk::PresentModeKHR],
    present_mode_env: Option<&str>,
    vsync_env: Option<&str>,
) -> Result<vk::PresentModeKHR> {
    let pref = present_mode_env.map(|s| s.trim().to_ascii_lowercase());
    let want = match pref.as_deref() {
        Some("mailbox") => Some(vk::PresentModeKHR::MAILBOX),
        Some("immediate") => Some(vk::PresentModeKHR::IMMEDIATE),
        Some("fifo") => Some(vk::PresentModeKHR::FIFO),
        Some("") | None => vsync_env.is_some_and(|v| v.trim() == "0").then_some(vk::PresentModeKHR::MAILBOX),
        Some(other) => {
            eprintln!("[hamlet-vk] unrecognized HAMLET_PRESENT_MODE={other:?}; falling back to HAMLET_VSYNC/FIFO");
            vsync_env.is_some_and(|v| v.trim() == "0").then_some(vk::PresentModeKHR::MAILBOX)
        }
    };
    if let Some(m) = want {
        if modes.contains(&m) {
            return Ok(m);
        }
        if m == vk::PresentModeKHR::MAILBOX && modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            return Ok(vk::PresentModeKHR::IMMEDIATE);
        }
    }
    if modes.contains(&vk::PresentModeKHR::FIFO) {
        return Ok(vk::PresentModeKHR::FIFO);
    }
    bail!("surface does not report FIFO present mode")
}

fn select_present_mode(modes: &[vk::PresentModeKHR]) -> Result<vk::PresentModeKHR> {
    let pm = std::env::var("HAMLET_PRESENT_MODE").ok();
    let vs = std::env::var("HAMLET_VSYNC").ok();
    select_present_mode_from(modes, pm.as_deref(), vs.as_deref())
}

/// The pass currently open in the frame command buffer.
#[derive(PartialEq)]
enum Active {
    None,
    Swapchain,
    Targets { colors: Vec<u64>, depth: Option<u64> },
    Attachmentless(vk::Extent2D),
}

/// `HAMLET_LAZY_TARGETS=0`: disable lazy depth-UAV stand-in and RT/DS target materialization
/// (enabled by default to avoid allocating multi-GiB VRAM for unused targets/stand-ins).
fn lazy_targets_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_LAZY_TARGETS").map(|v| v != "0").unwrap_or(true))
}

/// Depth/stencil UAV stand-in key check. `SyncDepthStorage` is only emitted around compute
/// dispatches (`Dispatch` / `ExecuteIndirect` Dispatch in `cmd.rs`); graphics stages write depth
/// through DSV attachments via `OMSetRenderTargets` and never sync depth UAV stand-ins, so
/// deferring stand-in allocation until `SyncDepthStorage` (or explicit target command) is sound.
fn is_depth_standin_key(key: u64) -> bool {
    key & (crate::frame::DEPTH_STORAGE_TAG | crate::frame::STENCIL_STORAGE_TAG) != 0
}

/// Metadata recorded for a render target or depth/stencil UAV stand-in whose Vulkan image
/// allocation is deferred until first actual GPU use in `prepare_targets` or colour-UAV bind.
struct DeferredTarget {
    desc: RenderTargetDesc,
    storage_slots: Vec<u32>,
    mip_aliases: Vec<(u32, u16, u16, u32)>,
    stencil_aliases: Vec<u32>,
    mip_uavs: Vec<(u16, u32)>,
}

/// High-bit tag identifying a [`crate::volumes::VolumePool`] resource in
/// `target_srv_owners` / `target_storage_owners` (disjoint from `DEPTH_STORAGE_TAG`,
/// `STENCIL_STORAGE_TAG`, `MIP_KEY_SHIFT`, and Windows user-mode pointers).
const VOLUME_OWNER_TAG: u64 = 1u64 << 63;

/// Kind of per-slot sampled descriptor reset queued for an idle `set1[slot]`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PendingSlotResetKind {
    /// Reset sampled bindings (2D, 2DArray, Cube) to 1x1 black `(0, 0, 0, 0)` (colour/stencil).
    SampledBlack,
    /// Reset sampled bindings (2D, 2DArray, Cube) to 1x1 white `(1, 1, 1, 1)` (depth).
    SampledWhite,
    /// Reset 1D and 1DArray sampled bindings to their default views.
    Volume1D,
    /// Reset 3D sampled binding to its default view.
    Volume3D,
}

/// Pending per-slot sampled descriptor reset applied ONLY to `set1[slot]` after `slot`'s fence
/// signals, eliminating in-flight descriptor-update races across `FRAMES_IN_FLIGHT` sets.
#[derive(Clone, Copy)]
struct PendingTargetSlotReset {
    slot: u32,
    kind: PendingSlotResetKind,
}

/// Pending storage-image descriptor reset applied only once `completed_epoch >= after_epoch`
/// (all frames that could have written the retired UAV have finished, and before `destroy_target`
/// runs at `after_epoch + 1`).
#[derive(Clone, Copy)]
struct PendingStorageSlotReset {
    slot: u32,
    after_epoch: u64,
}

/// Win32 swapchain presenter. Must be dropped before the [`VkContext`] it was created from.
pub struct VkPresenter {
    device: ash::Device,
    surface_fn: ash::khr::surface::Instance,
    swapchain_fn: ash::khr::swapchain::Device,
    physical_device: vk::PhysicalDevice,
    queue: Arc<Mutex<vk::Queue>>,
    hwnd: *mut c_void,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    /// One per swapchain image: reused only once that image is re-acquired.
    render_finished: Vec<vk::Semaphore>,
    frames: Vec<FrameSync>,
    slot: usize,
    layout: vk::PipelineLayout,
    hud_pipeline: vk::Pipeline,
    hud_format: vk::Format,
    cache: ShaderPipelineCache,
    compute: ComputePipelineCache,
    /// Storage (UAV) slots of target images: `target key -> storage index`.
    storage_targets: HashMap<u64, u32>,
    needs_recreate: bool,
    stats: PresenterStats,
    /// Layout of compiled pipelines: `[set0 empty, set1 bindless]` + 112-byte push range.
    compiled_layout: vk::PipelineLayout,
    bindless: Option<BindlessResources>,
    host_mem: HostMemoryImporter,
    viewport_limits: ViewportLimits,
    /// `maxComputeWorkGroupCount`.
    max_compute_groups: [u32; 3],
    has_maintenance5: bool,
    has_geometry_shader: bool,
    has_multi_draw_indirect: bool,
    has_draw_indirect_count: bool,
    has_occlusion_query_precise: bool,
    /// Swapchain images can be blit destinations (`PresentSource` path).
    swapchain_blit: bool,
    /// Swapchain images were created with `TRANSFER_SRC` (screenshots).
    swapchain_readback: bool,
    targets: RenderTargetPool,
    /// 3D images of the title's UAV-written volume textures (m6 p3g).
    volumes: crate::volumes::VolumePool,
    /// GPU-owned block-compressed sampled textures (m6 p3m4).
    bc: crate::bcimg::BcImagePool,
    page_table: Option<VkPageTable>,
    vram_mirror: Arc<VramMirrorPool>,
    /// Queued `(raw_host_page_64k, explicit_buffer)` demand-promotion requests flushed at the
    /// start of the next command buffer before draws/dispatches run.
    pending_mirror_promotions: Vec<(u64, bool)>,
    /// Queued `(guest_page, raw_host_page_64k)` host-import rebinds for pages detached from
    /// ReBAR/Spill because they were marked GPU-writable (flushed BEFORE `pending_mirror_promotions`
    /// and BEFORE any draws/dispatches/copies in the frame).
    pending_mirror_detaches: Vec<(u32, u64)>,
    /// Canonical `(canon_hp, gpu_written_4k_mask)` pages written by GPU commands in the most
    /// recently submitted frame, drained after `vkQueueSubmit2` so `mirror_sync` arms `PAGE_NOACCESS`.
    submitted_gpu_dirty_pages: Vec<(u64, u16)>,
    /// Canonical `(PhysicalPageKey, gpu_written_4k_mask)` writes resolved during in-progress
    /// command recording; committed to `VramMirrorPool` strictly after `vkQueueSubmit2` succeeds
    /// (inside `self.queue.lock()`) so unsubmitted or OOM-dropped frames never dirty pages early.
    pending_recording_gpu_writes: Vec<(crate::vram_mirror::PhysicalPageKey, u16)>,
    /// Frontend-queued GPU UAV write ranges `(host_va, len)` and high-window `(guest_va, len)`
    /// resolved into `pending_recording_gpu_writes` and baseline-snapshotted strictly BEFORE
    /// `vkQueueSubmit2` executes GPU work.
    pending_frame_uav_writes: Vec<(u64, u64)>,
    pending_frame_uav_guest_writes: Vec<(u64, u64)>,
    /// Pool for one-off transfers (readback).
    oneoff_pool: vk::CommandPool,
    blend_constants: [f32; 4],
    /// `HAMLET_SCREENSHOT` configuration (None = off, no extra work per frame).
    screenshot: Option<crate::screenshot::ScreenshotConfig>,
    /// Per-frame-slot screenshot readback retired once that slot's fence completes.
    slot_captures: Vec<Option<crate::screenshot::PendingCapture>>,
    /// Background BMP writer threads spawned by [`Self::retire_capture_slot`].
    capture_threads: Vec<std::thread::JoinHandle<()>>,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// Rolling 500 ms window for the live window title-bar FPS/draw/VVL readout.
    fps_window_start: std::time::Instant,
    fps_window_frames: u64,
    fps_window_draws: u64,
    /// Signalled with a new serial by every frame submission (D3D12 fence retirement).
    timeline: Option<Arc<crate::timeline::GpuTimeline>>,
    /// Dedicated timeline semaphore synchronizing `vk.sparse_queue` bind batches with graphics
    /// frame segments (ADR 0002).
    sparse_timeline: Option<Arc<crate::timeline::GpuTimeline>>,
    phases: FramePhases,
    /// `HAMLET_GPU_MARKERS=1` breadcrumbs (device-loss diagnosis).
    markers: Option<crate::markers::GpuMarkers>,
    /// Background pipeline builds and the shared (disk-backed) `VkPipelineCache`.
    pool: CompilePool,
    compile_mode: PipelineCompileMode,
    /// Pipeline wait left in this frame (`None` = unlimited, sync mode).
    wait_left: Option<Duration>,
    /// Storage targets are in `GENERAL` after a run of dispatches.
    storage_in_general: bool,
    /// Deferred target metadata (depth/stencil UAV stand-ins and pure RT/DS targets created via
    /// SRV/UAV view creation before any GPU command actually binds or syncs them). Zero VRAM is
    /// allocated until first actual use in `prepare_targets` or colour-UAV binding.
    deferred_targets: HashMap<u64, DeferredTarget>,
    /// Cumulative targets lazily materialized from `deferred_targets` (diagnostic).
    lazy_materialized: u64,
    /// Bindless sampled slot -> owning target key; guards retired/replaced resets so recycled
    /// sampled-texture or new-target slots are never clobbered.
    target_srv_owners: HashMap<u32, u64>,
    /// Bindless storage slot -> owning target key; guards deferred storage resets.
    target_storage_owners: HashMap<u32, u64>,
    /// Per-frame-slot sampled descriptor resets flushed ONLY onto idle `set1[slot]`.
    pending_slot_resets: [Vec<PendingTargetSlotReset>; FRAMES_IN_FLIGHT],
    /// Storage descriptor resets deferred until `completed_epoch >= after_epoch`.
    pending_storage_resets: Vec<PendingStorageSlotReset>,
    /// Volume storage descriptor resets `(slot, is_1d, after_epoch)` deferred until GPU idle.
    pending_volume_storage_resets: Vec<(u32, bool, u64)>,
    /// Released `ID3D12Resource*` base keys held until AFTER the current frame records & submits.
    pending_released_targets: Vec<u64>,
    /// Released volume `ID3D12Resource*` keys held until AFTER the current frame records & submits.
    pending_released_volumes: Vec<u64>,
    /// Target keys whose post-pass rest transition was deferred by [`Self::end_pass`];
    /// merged into the next [`Self::begin_targets`] barrier or flushed before non-pass consumers.
    deferred_rest: Vec<u64>,
    /// Per-frame barrier & pass-transition counters (`HAMLET_BARRIER_STATS=1`).
    barrier_stats: BarrierStats,
    /// `HAMLET_DUMP_TARGETS`: render-target readback at chosen frames (m6 p3d).
    target_dump: Option<crate::target_dump::TargetDumpConfig>,
    pending_dump: Option<crate::target_dump::PendingDump>,
    /// `HAMLET_PIXEL_WATCH` (m6 p3m6b): 1x1 texel copies after each pass of chosen frames.
    pixel_watch: Option<crate::pixel_watch::PixelWatch>,
    /// A watched frame was recorded and waits for its fence.
    pixel_watch_pending: bool,
    /// `HAMLET_PROBE_ARGS=1` (m6 p3i): indirect commands of the dump frame, printed with their
    /// GPU-written arguments once the frame's fence signals.
    probe_args: Vec<(String, u64, u32, u32)>,
    /// Index of the first presented frame with an indirect mesh draw (latched unconditionally
    /// so both `+N` diagnostic selectors and `graphics_pipeline`'s pre-3D/3D async switch work
    /// in live play as well as instrumented runs).
    first_3d_frame: Option<u64>,
    /// `ExecuteIndirect` argument sanitizer (`HAMLET_INDIRECT_SANITIZE=0` turns it off).
    sanitizer: Option<crate::sanitize::IndirectSanitizer>,
    /// Inline GPU compute BLAS + TLAS AABB refit pass (`HAMLET_GPU_BVH_REFIT=0` turns it off).
    bvh_refit: Option<crate::bvh_refit::BvhRefitPass>,
    /// Hardware `VK_KHR_acceleration_structure` + `SPV_KHR_ray_query` manager (`HAMLET_HW_RT=1`).
    hw_rt: Option<crate::hw_rt::HwRtManager>,
    /// Live on-screen performance telemetry HUD (`HAMLET_HUD=1` or F3 toggle).
    perf_hud: Option<crate::perf_hud::PerfHud>,
    /// Previous completed frame's CPU work time in ms (`prepare + record + submit`).
    last_frame_cpu_ms: f32,
    /// `VK_EXT_mesh_shader` entry points and limits (NGG draws).
    mesh_fn: Option<ash::ext::mesh_shader::Device>,
    /// The frame being recorded is a `HAMLET_TRACE_FRAME`: log every mesh draw's state.
    trace_draw_state: bool,
    /// Mesh draws whose descriptor tables were read back by the trace (capped).
    trace_mesh_memory: u32,
    mesh_limits: crate::sanitize::IndirectLimits,
    /// Per-frame-slot `DEVICE_LOCAL` scratch buffer for cross-format depth copies
    /// (`D32_SFLOAT_S8_UINT` <-> `D32_SFLOAT`, one per slot so frames in flight never collide).
    depth_copy_scratch: Vec<(vk::Buffer, vk::DeviceMemory, u64)>,
    /// Generation-ring occlusion `VkQueryPool`s (m6 p3m14a Z9 / m7v1 8-slot ring).
    query_pools: Vec<vk::QueryPool>,
    oq_ring: OcclusionQueryRing,
    /// Human-readable PSO labels (including shader hashes) for diagnostics (m6 p3m14a Part B.2).
    pso_labels: HashMap<usize, String>,
    /// Per-frame-slot work metadata for `descriptor base 0x0` diagnosis (m6 p3m14a Part B.2).
    work_meta: Vec<Vec<WorkMeta>>,
    /// Distinct `(pso_label, groups, zero_slots)` sites logged for `descriptor base 0x0` (max 16).
    oob_zero_logged: HashSet<(String, [u32; 3], String)>,
    /// `host_mem.total_imports()` as of the last successful `vkQueueSubmit2`, so any newly pinned
    /// `HOST_ALLOCATION_EXT` chunk (whether from `sync_guest_memory` or `import_remap_sources`)
    /// drains earlier in-flight slots before WDDM residency runs on the next submit.
    last_submitted_host_regions: u64,
    /// Page-table `(guest_page, expected_old_entry, new_entry)` overrides queued by
    /// [`Self::retire_host_ranges`] and flushed at the start of the next recorded command buffer
    /// in queue order (skipping entries already remapped by `sync_guest_memory`).
    pending_pt_nulls: Vec<(u32, u64, u64)>,
}

unsafe impl Send for VkPresenter {}

impl VkPresenter {
    /// Create a surface for `hwnd` and (if the window has a non-zero client area) its swapchain.
    pub fn new(vk: &VkContext, hinstance: *mut c_void, hwnd: *mut c_void) -> Result<Self> {
        Self::new_with_options(vk, hinstance, hwnd, None, None, None)
    }

    /// Create a [`VkPresenter`] with optional explicit [`VramMirrorConfig`], hardware sparse VA
    /// mode override, and `HAMLET_SPARSE_BIND_BUDGET` override (for deterministic Seam A tests
    /// without mutating process-wide environment variables).
    pub fn new_with_options(
        vk: &VkContext,
        hinstance: *mut c_void,
        hwnd: *mut c_void,
        mirror_cfg: Option<VramMirrorConfig>,
        request_sparse: Option<bool>,
        sparse_bind_budget: Option<usize>,
    ) -> Result<Self> {
        if !vk.presentation_enabled {
            bail!("VkContext was created without enable_presentation");
        }
        if hwnd.is_null() {
            bail!("null HWND");
        }
        let props = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) };
        let pool = CompilePool::new(
            &vk.device,
            DeviceIdentity::of(&props),
            vk.khr_pipeline_executable_properties.clone(),
        )
        .context("pipeline compile pool")?;
        let win32_fn = ash::khr::win32_surface::Instance::new(&vk.entry, &vk.instance);
        let surface_fn = ash::khr::surface::Instance::new(&vk.entry, &vk.instance);
        let swapchain_fn = ash::khr::swapchain::Device::new(&vk.instance, &vk.device);
        let qf = vk.queue_families.graphics_compute;
        if !unsafe { win32_fn.get_physical_device_win32_presentation_support(vk.physical_device, qf) } {
            bail!("queue family {qf} cannot present to Win32 surfaces");
        }
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance as vk::HINSTANCE)
            .hwnd(hwnd as vk::HWND);
        let surface =
            unsafe { win32_fn.create_win32_surface(&info, None) }.context("vkCreateWin32SurfaceKHR failed")?;

        let vram_mirror = match mirror_cfg {
            Some(cfg) => Arc::new(VramMirrorPool::new_with_config(vk, cfg)),
            None => Arc::new(VramMirrorPool::new(vk)),
        };

        let mut me = Self {
            device: vk.device.clone(),
            surface_fn,
            swapchain_fn,
            physical_device: vk.physical_device,
            queue: Arc::clone(&vk.graphics_queue),
            hwnd,
            surface,
            swapchain: vk::SwapchainKHR::null(),
            format: vk::SurfaceFormatKHR::default(),
            extent: vk::Extent2D::default(),
            images: Vec::new(),
            views: Vec::new(),
            render_finished: Vec::new(),
            frames: Vec::new(),
            slot: 0,
            layout: vk::PipelineLayout::null(),
            hud_pipeline: vk::Pipeline::null(),
            hud_format: vk::Format::UNDEFINED,
            cache: ShaderPipelineCache::default(),
            compute: ComputePipelineCache::default(),
            storage_targets: HashMap::new(),
            needs_recreate: true,
            stats: PresenterStats::default(),
            compiled_layout: vk::PipelineLayout::null(),
            bindless: None,
            host_mem: HostMemoryImporter::new(vk),
            viewport_limits: ViewportLimits::default(),
            max_compute_groups: [65535; 3],
            has_maintenance5: vk.caps.has_maintenance5,
            has_geometry_shader: vk.caps.has_geometry_shader,
            has_multi_draw_indirect: vk.caps.has_multi_draw_indirect,
            has_draw_indirect_count: vk.caps.has_draw_indirect_count,
            has_occlusion_query_precise: vk.caps.has_occlusion_query_precise,
            swapchain_blit: false,
            swapchain_readback: false,
            targets: RenderTargetPool::new(vk),
            volumes: crate::volumes::VolumePool::new(vk),
            bc: crate::bcimg::BcImagePool::new(vk),
            page_table: None,
            vram_mirror,
            pending_mirror_promotions: Vec::new(),
            pending_mirror_detaches: Vec::new(),
            submitted_gpu_dirty_pages: Vec::new(),
            pending_recording_gpu_writes: Vec::new(),
            pending_frame_uav_writes: Vec::new(),
            pending_frame_uav_guest_writes: Vec::new(),
            oneoff_pool: vk::CommandPool::null(),
            blend_constants: [1.0; 4],
            screenshot: crate::screenshot::ScreenshotConfig::from_env(),
            slot_captures: (0..FRAMES_IN_FLIGHT).map(|_| None).collect(),
            capture_threads: Vec::new(),
            memory_properties: vk.memory_properties,
            fps_window_start: std::time::Instant::now(),
            fps_window_frames: 0,
            fps_window_draws: 0,
            timeline: None,
            sparse_timeline: None,
            phases: FramePhases::default(),
            markers: None,
            pool,
            compile_mode: crate::compile_pool::default_compile_mode(),
            wait_left: None,
            storage_in_general: false,
            deferred_targets: HashMap::new(),
            lazy_materialized: 0,
            target_srv_owners: HashMap::new(),
            target_storage_owners: HashMap::new(),
            pending_slot_resets: std::array::from_fn(|_| Vec::new()),
            pending_storage_resets: Vec::new(),
            pending_volume_storage_resets: Vec::new(),
            pending_released_targets: Vec::new(),
            pending_released_volumes: Vec::new(),
            deferred_rest: Vec::new(),
            barrier_stats: BarrierStats::default(),
            target_dump: crate::target_dump::TargetDumpConfig::from_env(),
            pending_dump: None,
            pixel_watch: crate::pixel_watch::PixelWatchConfig::from_env().and_then(|c| {
                crate::pixel_watch::PixelWatch::new(vk, c, FRAMES_IN_FLIGHT)
                    .map_err(|e| eprintln!("[hamlet-vk] pixel watch off: {e:#}"))
                    .ok()
            }),
            pixel_watch_pending: false,
            probe_args: Vec::new(),
            first_3d_frame: None,
            sanitizer: None,
            bvh_refit: None,
            hw_rt: None,
            perf_hud: None,
            last_frame_cpu_ms: 0.0,
            mesh_fn: vk.ext_mesh_shader.clone(),
            trace_draw_state: false,
            trace_mesh_memory: 0,
            mesh_limits: crate::sanitize::IndirectLimits {
                lim: vk.caps.max_mesh_work_group_count,
                total: vk.caps.max_mesh_work_group_total_count,
            },
            depth_copy_scratch: vec![(vk::Buffer::null(), vk::DeviceMemory::null(), 0); FRAMES_IN_FLIGHT],
            query_pools: Vec::new(),
            oq_ring: OcclusionQueryRing::new(),
            pso_labels: HashMap::new(),
            work_meta: vec![Vec::new(); FRAMES_IN_FLIGHT],
            oob_zero_logged: HashSet::new(),
            last_submitted_host_regions: 0,
            pending_pt_nulls: Vec::new(),
        };
        // From here on `Drop` releases whatever was created.
        let supported =
            unsafe { me.surface_fn.get_physical_device_surface_support(vk.physical_device, qf, surface) }?;
        if !supported {
            bail!("queue family {qf} does not support presenting to this surface");
        }
        vk.set_object_name(surface, "hamlet.present.surface");
        me.create_frame_sync(vk)?;
        for i in 0..OCCLUSION_QUERY_RING {
            let qp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::OCCLUSION)
                .query_count(OCCLUSION_QUERY_POOL_CAP);
            let qp = unsafe { me.device.create_query_pool(&qp_info, None) }.context("occlusion query pool")?;
            vk.set_object_name(qp, &format!("hamlet.occlusion.queries.{i}"));
            me.query_pools.push(qp);
        }
        me.timeline = Some(Arc::new(crate::timeline::GpuTimeline::new(&me.device)?));
        if let Some(ref tl) = me.timeline {
            me.vram_mirror.set_gpu_timeline(Arc::clone(tl));
        }
        me.sparse_timeline = Some(Arc::new(crate::timeline::GpuTimeline::new(&me.device)?));
        me.markers = crate::markers::GpuMarkers::from_env(vk, FRAMES_IN_FLIGHT);
        me.perf_hud = Some(crate::perf_hud::PerfHud::new(vk, FRAMES_IN_FLIGHT));
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qf)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        me.oneoff_pool = unsafe { me.device.create_command_pool(&pool_info, None) }?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .size(spirv::HUD_PUSH_CONSTANT_BYTES)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        me.layout = unsafe { me.device.create_pipeline_layout(&layout_info, None) }?;

        let limits = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) }.limits;
        me.viewport_limits =
            ViewportLimits { max_dims: limits.max_viewport_dimensions, bounds: limits.viewport_bounds_range };
        me.max_compute_groups = limits.max_compute_work_group_count;
        me.bindless = match BindlessResources::new(vk) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("[hamlet-vk] bindless set 1 unavailable, compiled pipelines get no descriptors: {e:#}");
                None
            }
        };
        let pt_res = match request_sparse {
            Some(req) => VkPageTable::new_with_sparse_mode(vk, Some(&me.vram_mirror), req),
            None => VkPageTable::new_with_mirror(vk, &me.vram_mirror),
        };
        me.page_table = match pt_res {
            Ok(mut p) => {
                if sparse_bind_budget.is_some() {
                    p.set_sparse_bind_budget(sparse_bind_budget);
                }
                Some(p)
            }
            Err(e) => {
                eprintln!("[hamlet-vk] guest page table unavailable: {e:#}");
                None
            }
        };
        let set_layouts: Vec<vk::DescriptorSetLayout> =
            me.bindless.as_ref().map(|b| vec![b.set0_layout(), b.set1_layout()]).unwrap_or_default();
        let abi_ranges = [vk::PushConstantRange::default().stage_flags(abi_push_stages()).size(ABI_PUSH_CONSTANT_BYTES)];
        let compiled_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&abi_ranges);
        me.compiled_layout = unsafe { me.device.create_pipeline_layout(&compiled_info, None) }?;
        vk.set_object_name(me.compiled_layout, "hamlet.present.compiled_layout");
        if !std::env::var("HAMLET_INDIRECT_SANITIZE").is_ok_and(|v| v == "0") {
            me.sanitizer = match crate::sanitize::IndirectSanitizer::new(vk, me.compiled_layout, FRAMES_IN_FLIGHT) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[hamlet-vk] indirect sanitizer unavailable: {e:#}");
                    None
                }
            };
        }
        if crate::bvh_refit::gpu_bvh_refit_enabled() && me.page_table.is_some() {
            me.bvh_refit = match crate::bvh_refit::BvhRefitPass::new(vk, me.compiled_layout, FRAMES_IN_FLIGHT) {
                Ok(r) => Some(r),
                Err(e) => {
                    eprintln!("[hamlet-vk] gpu bvh refit unavailable: {e:#}");
                    None
                }
            };
        }
        crate::bvh_refit::set_gpu_bvh_refit_live(me.bvh_refit.is_some() && me.page_table.is_some());
        if crate::hw_rt::hw_rt_enabled() && vk.caps.has_ray_query {
            if let Some(b) = me.bindless.as_ref() {
                me.hw_rt = match crate::hw_rt::HwRtManager::new(
                    vk,
                    b.set1_layout(),
                    abi_push_stages(),
                    ABI_PUSH_CONSTANT_BYTES,
                ) {
                    Ok(h) => {
                        eprintln!("[hamlet-vk] HW RT enabled (VK_KHR_acceleration_structure + VK_KHR_ray_query)");
                        Some(h)
                    }
                    Err(e) => {
                        eprintln!("[hamlet-vk] HW RT unavailable: {e:#}");
                        None
                    }
                };
            }
        }
        if let Err(e) = me.targets.ensure_black_default(vk) {
            eprintln!("[hamlet-vk] black target default unavailable (falling back to bindless default): {e:#}");
        }
        if let Err(e) = me.targets.ensure_white_default(vk) {
            eprintln!("[hamlet-vk] white target default unavailable (falling back to bindless default): {e:#}");
        }
        me.recreate_swapchain()?;
        Ok(me)
    }

    fn create_frame_sync(&mut self, vk: &VkContext) -> Result<()> {
        for i in 0..FRAMES_IN_FLIGHT {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(vk.queue_families.graphics_compute)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            let pool = unsafe { self.device.create_command_pool(&pool_info, None) }?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = match unsafe { self.device.allocate_command_buffers(&alloc) } {
                Ok(c) => c[0],
                Err(e) => {
                    unsafe { self.device.destroy_command_pool(pool, None) };
                    return Err(e.into());
                }
            };
            let image_available = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let in_flight = unsafe { self.device.create_fence(&fence_info, None) }?;
            vk.set_object_name(cmd, &format!("hamlet.present.cmd[{i}]"));
            vk.set_object_name(image_available, &format!("hamlet.present.image_available[{i}]"));
            vk.set_object_name(in_flight, &format!("hamlet.present.in_flight[{i}]"));
            self.frames.push(FrameSync {
                pool,
                cmd,
                extra_cmds: Vec::new(),
                image_available,
                in_flight,
            });
        }
        Ok(())
    }

    /// `(records sanitized, records zeroed, commands skipped for a full ring)`.
    pub fn sanitizer_stats(&self) -> (u64, u64, u64) {
        self.sanitizer.as_ref().map_or((0, 0, 0), |s| (s.records, s.zeroed, s.ring_full))
    }

    /// Retire any `VK_EXT_external_memory_host` imports overlapping the unmapped/freed host
    /// `(base, len)` ranges, invalidate any mirrored BVH pages in those ranges, re-import
    /// surviving live sub-ranges for neighboring pages, and queue expected-old-guarded
    /// page-table updates (flushed in queue order at the start of the next command buffer).
    pub fn retire_host_ranges(&mut self, vk: &VkContext, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let is_sparse = self.page_table.as_ref().is_some_and(|pt| pt.is_sparse());
        let mut retired = Vec::new();
        for &(base, len) in ranges {
            if len == 0 {
                continue;
            }
            let detached = self.vram_mirror.invalidate_host_range(base, len);
            if !detached.is_empty()
                && let Some(pt) = self.page_table.as_mut()
            {
                if is_sparse {
                    for (gp, _) in detached {
                        pt.queue_sparse_bind(gp, None);
                    }
                } else {
                    let null_bda = pt.null_bda();
                    for (gp, _) in detached {
                        let old_entry = pt.entry(gp);
                        if self.vram_mirror.bda_in_pool(old_entry & !crate::page_table::ENTRY_TAGS) {
                            self.pending_pt_nulls.push((gp, old_entry, null_bda));
                        }
                    }
                }
            }
            let covering = self
                .page_table
                .as_ref()
                .map(|pt| pt.guest_pages_covering_host(base, len))
                .unwrap_or_default();
            for (first_page, count) in covering {
                self.vram_mirror.invalidate_pages(first_page, count);
                if let Some(h) = self.hw_rt.as_mut() {
                    h.invalidate_guest_pages(first_page, count);
                }
                if is_sparse && let Some(pt) = self.page_table.as_mut() {
                    for i in 0..count {
                        pt.queue_sparse_bind(first_page.saturating_add(i), None);
                    }
                }
            }
            retired.extend(self.host_mem.retire_overlapping(base, len));
        }
        if !is_sparse
            && !retired.is_empty()
            && let Some(pt) = self.page_table.as_ref()
        {
            let updates = pt.retire_host_windows(vk, &mut self.host_mem, Some(&self.vram_mirror), ranges, &retired);
            if let Some(h) = self.hw_rt.as_mut() {
                for &(gp, _, _) in &updates {
                    h.invalidate_guest_pages(gp, 1);
                }
            }
            self.pending_pt_nulls.extend(updates);
        }
    }

    /// Shared set of evicted `HwRt` BLAS guest VAs for frontend lazy rebuild coordination.
    pub fn hw_rt_evicted_gvas(&self) -> Option<Arc<std::sync::RwLock<std::collections::HashSet<u64>>>> {
        self.hw_rt.as_ref().map(|h| h.evicted_gvas_handle())
    }

    /// Exact `HwRt` VRAM/slab telemetry snapshot (if HW RT is enabled).
    pub fn hw_rt_mem_stats(&self) -> Option<crate::hw_rt::HwRtMemStats> {
        self.hw_rt.as_ref().map(|h| h.mem_stats())
    }

    /// Compact per-subsystem VRAM breakdown for periodic `mem-stats` and OOM diagnostics.
    pub fn vram_summary(&self) -> String {
        let mib = |b: u64| b >> 20;
        let tex = self.bindless.as_ref().map(|b| b.vram_breakdown()).unwrap_or_default();
        let cur_ep = self.targets.submit_epoch();
        let tgt = self.targets.vram_breakdown(cur_ep.saturating_sub(120));
        let bc_mib = mib(self.bc.vram_bytes());
        let vol_mib = mib(self.volumes.vram_bytes());
        let mirror_st = self.vram_mirror.stats();
        let mirror_live_mib = mib(mirror_st.rebar_live_pages * GUEST_PAGE_SIZE);
        let mirror_cap_mib = mib(mirror_st.rebar_committed_bytes);
        let spill_live_mib = mib(mirror_st.spill_live_pages * GUEST_PAGE_SIZE);
        let spill_mib = mib(mirror_st.spill_committed_bytes);
        let hw = self.hw_rt.as_ref().map(|h| h.mem_stats()).unwrap_or_default();
        let hw_mib = mib(hw.total_vram_bytes());
        let tex_total = mib(tex.pool_committed + tex.dedicated + tex.rebar_staging + tex.defaults);
        let tracked_total = tex_total + mib(tgt.total) + hw_mib + bc_mib + vol_mib + mirror_cap_mib;
        format!(
            "sum={}MiB tex={}MiB(pool={}/{}MiB s/l={}/{} ded={}MiB stg={}MiB def={}@{}MiB) rt={}MiB(c={} d={} st={} si={} idle={}MiB) hw_rt={}MiB(as={}/{}/{}MiB lf={}MiB sc={}MiB) bc={}MiB vol={}MiB mirror={}/{}MiB(spill={}/{}MiB st={}/{}/{}/{} dedup={} evict={}/{})",
            tracked_total,
            tex_total,
            mib(tex.pool_used),
            mib(tex.pool_committed),
            tex.pool_small_blocks,
            tex.pool_large_blocks,
            mib(tex.dedicated),
            mib(tex.rebar_staging),
            tex.deferred_count,
            mib(tex.deferred_bytes),
            mib(tgt.total),
            mib(tgt.color_rt),
            mib(tgt.depth),
            mib(tgt.storage),
            mib(tgt.standin),
            mib(tgt.idle_bytes),
            hw_mib,
            mib(hw.transient_as_vram_bytes),
            mib(hw.compact_as_vram_bytes),
            mib(hw.dynamic_as_vram_bytes),
            mib(hw.leaf_vram_bytes),
            mib(hw.scratch_vram_bytes),
            bc_mib,
            vol_mib,
            mirror_live_mib,
            mirror_cap_mib,
            spill_live_mib,
            spill_mib,
            mirror_st.owner_host_clean,
            mirror_st.owner_vram_clean,
            mirror_st.owner_vram_gpu_dirty,
            mirror_st.owner_pinned_host,
            mirror_st.image_dedup_skips,
            mirror_st.lru_evictions,
            mirror_st.lru_gpu_dirty_flushes,
        )
    }

    /// `(stores redirected to the write sink, stores into adopted title memory)` reported by
    /// compiled shaders (`HAMLET_GPU_MARKERS=1`).
    pub fn store_diag_stats(&self) -> (u64, u64) {
        self.markers.as_ref().map_or((0, 0), |m| (m.stray_stores, m.adopted_stores))
    }

    /// Buffer stores dropped by the compiled range check (`HAMLET_GPU_MARKERS=1`).
    pub fn oob_store_stats(&self) -> u64 {
        self.markers.as_ref().map_or(0, |m| m.oob_stores)
    }

    /// Compiled stores into the watched first alias region (`HAMLET_GPU_MARKERS=1`).
    pub fn cmdmem_store_stats(&self) -> u64 {
        self.markers.as_ref().map_or(0, |m| m.cmdmem_stores)
    }

    /// Number of forced-early-Z (`SetPixelShaderDepthForceZOrderX`) graphics/mesh pipelines built.
    pub fn force_early_z_built_len(&self) -> usize {
        self.cache.force_early_z_built_len()
    }

    /// Associate a human-readable hash label with a registered PSO pointer (m6 p3m14a Part B.2).
    pub fn set_pso_label(&mut self, pso: usize, label: String) {
        self.pso_labels.insert(pso, label);
    }

    /// Unified physical-page-keyed ReBAR VRAM mirror and native Vulkan **Spill Slab** pool.
    pub fn vram_mirror(&self) -> Arc<VramMirrorPool> {
        Arc::clone(&self.vram_mirror)
    }

    /// Queue low-space / private buffer 64 KiB host pages `(raw_host_page, explicit_buffer)` for
    /// demand promotion into ReBAR **Physical Mirror Page**s at the start of the next frame's
    /// command buffer. No-op when `HAMLET_VRAM_MIRROR=0`.
    pub fn queue_mirror_promotions(&mut self, pages: &[(u64, bool)]) {
        if !self.vram_mirror.is_enabled() || pages.is_empty() {
            return;
        }
        self.pending_mirror_promotions.extend_from_slice(pages);
    }

    /// Queue `(guest_page, raw_host_page_64k)` host-import rebinds for pages detached from
    /// ReBAR/Spill via `VramMirrorPool::mark_gpu_writable_range` so they rebind back to coherent
    /// `VkHostMemory` in stream order BEFORE any draws/dispatches/copies in the next command buffer.
    pub fn queue_mirror_detaches(&mut self, detached: &[(u32, u64)]) {
        if !self.vram_mirror.is_enabled() || detached.is_empty() {
            return;
        }
        self.pending_mirror_detaches.extend_from_slice(detached);
    }

    /// Queue frontend-tracked GPU UAV write ranges `(host_va, len)` and high-window
    /// `(guest_va, len)` so their pre-submit 64 KiB diff-writeback baselines are captured
    /// strictly BEFORE `vkQueueSubmit2` launches GPU work.
    pub fn queue_gpu_uav_writes(&mut self, host_ranges: &[(u64, u64)], guest_ranges: &[(u64, u64)]) {
        if !self.vram_mirror.is_enabled() {
            return;
        }
        self.pending_frame_uav_writes.extend_from_slice(host_ranges);
        self.pending_frame_uav_guest_writes.extend_from_slice(guest_ranges);
    }

    /// Resolve queued UAV write ranges into `pending_recording_gpu_writes` and capture exact
    /// pre-submit 64 KiB baselines strictly BEFORE `vkQueueSubmit2` executes GPU work.
    /// When `consume_uav_queues` is `false` (intermediate mid-frame sparse split segment), keeps
    /// the UAV range lists intact so the final segment also captures/commits any later writes.
    fn resolve_and_capture_gpu_write_baselines(&mut self, consume_uav_queues: bool) {
        if !self.vram_mirror.is_enabled() {
            self.pending_frame_uav_writes.clear();
            self.pending_frame_uav_guest_writes.clear();
            self.pending_recording_gpu_writes.clear();
            return;
        }
        if !self.pending_frame_uav_writes.is_empty() {
            if consume_uav_queues {
                for (va, len) in std::mem::take(&mut self.pending_frame_uav_writes) {
                    let pages = self.vram_mirror.resolve_gpu_write_range(va, len);
                    self.pending_recording_gpu_writes.extend(pages);
                }
            } else {
                for &(va, len) in &self.pending_frame_uav_writes {
                    let pages = self.vram_mirror.resolve_gpu_write_range(va, len);
                    self.pending_recording_gpu_writes.extend(pages);
                }
            }
        }
        if !self.pending_frame_uav_guest_writes.is_empty() {
            if consume_uav_queues {
                for (gva, len) in std::mem::take(&mut self.pending_frame_uav_guest_writes) {
                    let pages = self.vram_mirror.resolve_gpu_write_guest_range(gva, len);
                    self.pending_recording_gpu_writes.extend(pages);
                }
            } else {
                for &(gva, len) in &self.pending_frame_uav_guest_writes {
                    let pages = self.vram_mirror.resolve_gpu_write_guest_range(gva, len);
                    self.pending_recording_gpu_writes.extend(pages);
                }
            }
        }
        if !self.pending_recording_gpu_writes.is_empty() {
            self.vram_mirror
                .capture_gpu_write_baselines(&self.pending_recording_gpu_writes);
        }
    }

    /// Drain canonical `(canon_hp, gpu_written_4k_mask)` pages marked `VramGpuDirty` during the
    /// last submitted frame so the frontend can arm `PAGE_NOACCESS` on their title aliases.
    pub fn take_submitted_gpu_dirty_pages(&mut self) -> Vec<(u64, u16)> {
        if self.submitted_gpu_dirty_pages.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut self.submitted_gpu_dirty_pages)
    }

    fn commit_pending_gpu_writes_after_submit(&mut self) {
        if !self.pending_recording_gpu_writes.is_empty() {
            let writes = std::mem::take(&mut self.pending_recording_gpu_writes);
            let dirty = self.vram_mirror.commit_submitted_gpu_writes(&writes);
            if !dirty.is_empty() {
                self.submitted_gpu_dirty_pages.extend(dirty);
            }
        }
    }

    /// Record ONE end-of-frame Sync2 `ALL_COMMANDS (MEMORY_WRITE) -> HOST (HOST_READ)` barrier
    /// inside an existing frame command buffer whenever hardware sparse VA is active and this
    /// frame (or an earlier in-flight frame) may have GPU writes to `HOST_CACHED` **Spill Slab**
    /// pages. Once the frame retires (`completed_epoch >= producing_epoch`), CPU readbacks read
    /// directly from the Spill Slab with zero `vkQueueSubmit2`, zero `vkWaitForFences`, and zero
    /// `graphics_queue` lock stalls.
    fn maybe_emit_spill_host_read_barrier(&self, cmd: vk::CommandBuffer) {
        if self.vram_mirror.is_sparse_va_enabled()
            && (!self.pending_recording_gpu_writes.is_empty()
                || !self.pending_frame_uav_writes.is_empty()
                || !self.pending_frame_uav_guest_writes.is_empty()
                || self.vram_mirror.gpu_dirty_count() > 0)
        {
            let host_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            // SAFETY: caller invokes this while `cmd` is recording and outside any render pass
            // (immediately before `vkEndCommandBuffer`).
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&host_barrier),
                );
            }
        }
    }

    fn note_gpu_write_host(&mut self, host_va: u64, len: u64) {
        if !self.vram_mirror.is_enabled() || host_va == 0 || len == 0 {
            return;
        }
        let pages = self.vram_mirror.resolve_gpu_write_range(host_va, len);
        if !pages.is_empty() {
            self.pending_recording_gpu_writes.extend(pages);
            return;
        }
        // High-window reservation VA or direct guest VA (not in `CANON_RADIX`):
        // check direct guest-VA resolution first, then translate via synced page-table regions.
        if self.vram_mirror.resolve_guest_bda_range(host_va, len).is_some()
            || self
                .page_table
                .as_ref()
                .is_some_and(|pt| pt.resolve_sparse_guest_range(host_va, len).is_some())
        {
            self.note_gpu_write_guest(host_va, len);
            return;
        }
        if let Some(guest_va) = self
            .page_table
            .as_ref()
            .and_then(|pt| pt.host_range_to_guest(host_va, len).or_else(|| pt.host_to_guest(host_va)))
            && (self.vram_mirror.resolve_guest_bda_range(guest_va, len).is_some()
                || self
                    .page_table
                    .as_ref()
                    .is_some_and(|pt| pt.resolve_sparse_guest_range(guest_va, len).is_some()))
        {
            self.note_gpu_write_guest(guest_va, len);
        }
    }

    fn note_gpu_write_guest(&mut self, guest_va: u64, len: u64) {
        if self.vram_mirror.is_enabled() && guest_va != 0 && len != 0 {
            let pages = self.vram_mirror.resolve_gpu_write_guest_range(guest_va, len);
            self.pending_recording_gpu_writes.extend(pages);
        }
    }

    /// Register ReBAR VRAM slabs backing title physical-memory pools so `host_mem` resolves
    /// their host VAs directly to VRAM BDAs instead of importing via `VK_EXT_external_memory_host`.
    pub fn register_rebar_slabs(&mut self, slabs: &[crate::host_mem::RebarSlabDescriptor]) {
        for slab in slabs {
            self.host_mem.register_rebar_slab(slab);
        }
    }

    fn pso_label(&self, pso: usize) -> String {
        if let Some(s) = self.pso_labels.get(&pso) {
            return s.clone();
        }
        if let Some(h) = crate::pixel_watch::pso_hashes(pso) {
            if h.cs != 0 {
                return format!("cs={:016x}(0x{pso:x})", h.cs);
            }
            if h.ms != 0 {
                return format!("ms={:016x} ps={:016x}(0x{pso:x})", h.ms, h.ps);
            }
            if h.vs != 0 {
                return format!("vs={:016x} ps={:016x}(0x{pso:x})", h.vs, h.ps);
            }
        }
        format!("0x{pso:x}")
    }

    /// Drain `descriptor base 0x0` OOB store events recorded by `GpuMarkers` for the finished
    /// frame slot and log up to 16 distinct `(pso_hash, root/binding_slot, group_counts)` sites.
    fn drain_oob_zero_desc(&mut self, finished_slot: usize) {
        let events: Vec<(usize, u32, u32)> = match self.markers.as_mut() {
            Some(m) if !m.oob_zero_desc_events.is_empty() => std::mem::take(&mut m.oob_zero_desc_events),
            _ => return,
        };
        for (ev_slot, work_n, dropped) in events {
            if ev_slot != finished_slot {
                continue;
            }
            let Some(meta) = self.work_meta[ev_slot].iter().find(|w| w.work_n == work_n).cloned() else {
                continue;
            };
            // Inspect any root descriptor table pointers in user SGPRs for all-zero 16-byte buffer
            // descriptors (4 dwords = [0, 0, 0, 0]) so we identify the exact root/binding slot.
            let mut zero_slots = Vec::new();
            if let Some(pt) = self.page_table.as_ref() {
                for (si, &val) in meta.sgprs.iter().enumerate() {
                    if val < 0x10000 {
                        continue;
                    }
                    let Some(host) = pt.guest_to_host(val as u64) else { continue };
                    let mut zlist = Vec::new();
                    for slot_idx in 0..16u64 {
                        if let Some(dw) = trace_read_u32s(host + slot_idx * 16, 4) {
                            if dw == [0, 0, 0, 0] {
                                zlist.push(format!("{slot_idx}"));
                            }
                        }
                    }
                    if !zlist.is_empty() && zlist.len() < 16 {
                        zero_slots.push(format!("s{si}(g={val:#x}):slots[{}]", zlist.join(",")));
                    }
                }
            }
            let slots_str = if zero_slots.is_empty() { "none-in-sgprs".to_string() } else { zero_slots.join(" ") };
            let key = (meta.pso_label.clone(), meta.groups, slots_str.clone());
            if self.oob_zero_logged.len() < 16 && self.oob_zero_logged.insert(key) {
                let idx = self.oob_zero_logged.len();
                eprintln!(
                    "[hamlet-vk] oob-zero-desc distinct site #{idx}: pso={} groups={}x{}x{} zero_slots=[{slots_str}] sgprs={:x?} (dropped={dropped} work=#{work_n})",
                    meta.pso_label, meta.groups[0], meta.groups[1], meta.groups[2], meta.sgprs
                );
            }
        }
    }

    /// Begin a Vulkan occlusion query inside the currently active dynamic rendering pass if a
    /// D3D12 occlusion query is open and no Vulkan query is currently active.
    fn maybe_begin_occlusion_query(&mut self, cmd: vk::CommandBuffer, active: &Active) {
        if *active == Active::None {
            return;
        }
        let Some((pool_slot, used, precise)) = self.oq_ring.alloc_vk_slot() else { return };
        let Some(&pool) = self.query_pools.get(pool_slot) else { return };
        let flags = if precise && self.has_occlusion_query_precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        unsafe { self.device.cmd_begin_query(cmd, pool, used, flags) };
    }

    /// End the currently active Vulkan occlusion query (must run before `vkCmdEndRendering`).
    fn end_active_occlusion_query(&mut self, cmd: vk::CommandBuffer) {
        if let Some((pool_slot, q)) = self.oq_ring.take_active_vk_query() {
            if let Some(&pool) = self.query_pools.get(pool_slot) {
                unsafe { self.device.cmd_end_query(cmd, pool, q) };
            }
        }
    }

    /// Resolve `[addr .. addr + len)` against the `32 × 2 GiB` hardware **Sparse VA Chunk**
    /// array when sparse VA is active, returning `(chunk_buffer, in_chunk_offset, bda)` for any
    /// bound single-chunk span (including physically discontiguous ReBAR / **Spill Slab** tiles).
    fn resolve_sparse_range(&self, addr: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        let pt = self.page_table.as_ref().filter(|p| p.is_sparse())?;
        if let Some(gva) = pt.host_range_to_guest(addr, len)
            && let Some(hit) = pt.resolve_sparse_guest_range(gva, len)
        {
            return Some(hit);
        }
        pt.resolve_sparse_guest_range(addr, len)
    }

    /// Resolve a guest or host buffer span `[addr .. addr + len)` to `(vk::Buffer, offset, bda)`.
    /// Under hardware sparse VA, resolves single-chunk spans directly against the **Sparse VA Chunk**
    /// array so fixed-function index buffers, indirect args, `sanitize_indirect`, copies, and query
    /// resolves remain 100% coherent across physically discontiguous 64 KiB tiles.
    pub fn resolve_guest_buffer(&self, addr: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        self.resolve_gpu_bda_range(addr, len)
    }

    /// Resolve `[addr .. addr + len)` checking the hardware **Sparse VA Chunk** array first when
    /// active, then [`VramMirrorPool`] (ReBAR and Spill Slabs), `host_mem`, and high-window
    /// guest-VA resolution in `vram_mirror`, so indirect args, index buffers, query resolves, and
    /// image-to-buffer copies stay 100% coherent with GPU writes through the page table.
    fn resolve_gpu_bda_range(&self, addr: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        if let Some(hit) = self.resolve_sparse_range(addr, len) {
            return Some(hit);
        }
        if let Some(hit) = self.vram_mirror.resolve_bda_range(addr, len) {
            return Some(hit);
        }
        if let Some(hit) = self.host_mem.resolve_bda_range(addr, len) {
            return Some(hit);
        }
        self.vram_mirror.resolve_guest_bda_range(addr, len)
    }

    fn resolve_gpu_buffer_range(&self, addr: u64, len: u64) -> Option<(vk::Buffer, u64)> {
        self.resolve_gpu_buffer_range_with_mirror_flag(addr, len)
            .map(|(b, o, _)| (b, o))
    }

    /// Resolve `[addr .. addr + len)` to `(buffer, offset, wrote_to_mirror)` where
    /// `wrote_to_mirror == true` ONLY when the returned buffer is backed by [`VramMirrorPool`]
    /// (ReBAR/Spill or **Sparse VA Chunk** tiles) rather than `host_mem`.
    fn resolve_gpu_buffer_range_with_mirror_flag(&self, addr: u64, len: u64) -> Option<(vk::Buffer, u64, bool)> {
        if let Some((b, o, _)) = self.resolve_sparse_range(addr, len) {
            return Some((b, o, true));
        }
        if let Some((b, o, _)) = self.vram_mirror.resolve_bda_range(addr, len) {
            return Some((b, o, true));
        }
        if let Some((b, o)) = self.host_mem.resolve_buffer_range(addr, len) {
            return Some((b, o, false));
        }
        self.vram_mirror
            .resolve_guest_bda_range(addr, len)
            .map(|(b, o, _)| (b, o, true))
    }

    /// Resolve `num_queries` occlusion queries starting at `(heap, start_index)` into guest
    /// buffer at host VA `dst_host` (must be called outside any render pass).
    /// Returns `true` ONLY when the GPU write actually targeted a mirrored `VramMirrorPool` buffer.
    fn resolve_occlusion_queries(&mut self, cmd: vk::CommandBuffer, heap: u64, start_index: u32, num_queries: u32, dst_host: u64) -> bool {
        if num_queries == 0 {
            return false;
        }
        let byte_len = num_queries as u64 * 8;
        let Some((dst_buf, dst_off, wrote_to_mirror)) =
            self.resolve_gpu_buffer_range_with_mirror_flag(dst_host, byte_len).filter(|(_, o, _)| o % 4 == 0)
        else {
            return false;
        };
        let d = &self.device;
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre)) };
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        let pass_mode = occlusion_pass_all_mode();
        let fill_one = |off: u64| unsafe {
            d.cmd_fill_buffer(cmd, dst_buf, off, 4, 1);
            d.cmd_fill_buffer(cmd, dst_buf, off + 4, 4, 0);
        };
        let fill_fallback = |off: u64| unsafe {
            if pass_mode >= 1 {
                fill_one(off);
            } else {
                d.cmd_fill_buffer(cmd, dst_buf, off, 8, 0);
            }
        };
        for i in 0..num_queries {
            let off = dst_off + i as u64 * 8;
            match self.oq_ring.lookup_for_resolve(heap, start_index + i) {
                Some((q_slot, q, split)) => {
                    if split {
                        self.stats.occlusion_queries[3] += 1;
                    }
                    if pass_mode == 2 {
                        fill_one(off);
                        self.stats.occlusion_queries[1] += 1;
                    } else if let Some(&pool) = self.query_pools.get(q_slot) {
                        unsafe { d.cmd_copy_query_pool_results(cmd, pool, q, 1, dst_buf, off, 8, flags) };
                        self.stats.occlusion_queries[1] += 1;
                    } else {
                        fill_fallback(off);
                        self.stats.occlusion_queries[2] += 1;
                    }
                }
                None => {
                    fill_fallback(off);
                    self.stats.occlusion_queries[2] += 1;
                }
            }
        }
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post)) };
        wrote_to_mirror
    }

    /// Whether hardware acceleration structures are live (`HAMLET_HW_RT=1` with `VK_KHR_ray_query`).
    pub fn tlas_bound(&self) -> bool {
        self.hw_rt.is_some()
    }

    /// Device-loss diagnosis (m6 p3c §3.5.1): page-table entries that hold anything but the
    /// zero page, the sink or an imported window, imported windows that overlap Hamlet's own
    /// mappings, and the own mappings themselves.
    pub fn page_table_scan(&self) -> Vec<String> {
        let mut out = Vec::new();
        let Some(pt) = self.page_table.as_ref() else {
            out.push("page table scan: no page table".into());
            return out;
        };
        let (bad, n) = pt.scan_entries(&self.host_mem, Some(&self.vram_mirror), 64);
        out.push(format!("page table scan: {} of {n} entries hold an unexpected value (table bda 0x{:x}, zero page 0x{:x})", bad.len(), pt.table_bda(), pt.null_page_bda()));
        for (page, e) in bad {
            out.push(format!("  entry {page:#x} (guest 0x{:x}) = 0x{e:x}", (page as u64) << crate::page_table::GUEST_PAGE_SHIFT));
        }
        for l in self.host_mem.imports_overlapping_own() {
            out.push(format!("  {l}"));
        }
        for o in crate::own_ranges::snapshot() {
            out.push(format!("  own mapping {} host 0x{:x}+0x{:x}", o.name, o.base, o.len));
        }
        out.push(format!("  own-range refusals so far: {}", crate::own_ranges::refused()));
        out
    }

    /// GPU progress of frame submissions (shared with the frontend's fence retirement).
    pub fn gpu_timeline(&self) -> Option<Arc<crate::timeline::GpuTimeline>> {
        self.timeline.clone()
    }

    /// After a GPU page fault: what Hamlet knows about device address `addr` (imported host
    /// windows, staging buffers, the page table and its null page).
    pub fn describe_device_address(&self, addr: u64) -> String {
        if let Some(pt) = &self.page_table
            && let Some(t) = pt.describe_device_address(addr)
        {
            return t;
        }
        self.host_mem.describe_device_address(addr)
    }

    /// Log the GPU breadcrumbs (`HAMLET_GPU_MARKERS=1`), e.g. after a device loss; returns the
    /// descriptions of the work that started and did not finish.
    pub fn report_gpu_markers(&mut self) -> Vec<String> {
        self.markers.as_mut().map(|m| m.report()).unwrap_or_default()
    }

    /// Phase times of the last `present_frame`.
    pub fn frame_phases(&self) -> FramePhases {
        self.phases
    }

    /// Statistics so far.
    /// Whether hardware ray tracing (`VK_KHR_acceleration_structure` + `SPV_KHR_ray_query`) is active.
    pub fn hw_rt_active(&self) -> bool {
        self.hw_rt.is_some()
    }

    pub fn stats(&self) -> PresenterStats {
        self.stats
    }

    pub fn presented_frames(&self) -> u64 {
        self.stats.presented_frames
    }

    pub fn surface_format(&self) -> vk::Format {
        self.format.format
    }

    /// The compiled-pipeline hook (see [`ShaderPipelineCache`]).
    pub fn pipeline_cache_mut(&mut self) -> &mut ShaderPipelineCache {
        &mut self.cache
    }

    /// Number of built `VkPipeline`s belonging to vertex-only (depth/stencil-only) PSOs.
    pub fn vs_only_pipelines_built(&self) -> usize {
        self.cache.vs_only_built_len()
    }

    /// The compiled-compute hook (see [`ComputePipelineCache`]).
    pub fn compute_cache_mut(&mut self) -> &mut ComputePipelineCache {
        &mut self.compute
    }

    /// Create the image of colour target `desc` (if needed) and write it into storage slot
    /// `storage_index` of bindings 9 / 13, so a UAV of the resource writes the image draws
    /// render into and SRVs sample. Depth/stencil UAV stand-ins (`DEPTH_STORAGE_TAG` /
    /// `STENCIL_STORAGE_TAG`) are deferred until the first `SyncDepthStorage` actually uses them
    /// (unless `HAMLET_LAZY_TARGETS=0`). Fails when the image's format has no storage support.
    pub fn register_storage_target(&mut self, vk: &VkContext, desc: &RenderTargetDesc, storage_index: u32) -> Result<()> {
        self.intake_released_targets(Some(crate::targets::target_base_key(desc.key)));
        if lazy_targets_enabled()
            && is_depth_standin_key(desc.key)
            && self.targets.get(desc.key).is_none()
        {
            let key = desc.key;
            if storage_index != 0 {
                self.claim_target_storage_slot(storage_index, key);
            }
            let entry = self.defer_target_desc(vk, desc);
            if storage_index != 0 && !entry.storage_slots.contains(&storage_index) {
                entry.storage_slots.push(storage_index);
            }
            return Ok(());
        }
        self.materialize_target_with_deferred(vk, desc)?;
        self.bind_storage_slot_live(desc.key, storage_index)
    }

    fn bind_storage_slot_live(&mut self, key: u64, storage_index: u32) -> Result<()> {
        let t = self.targets.get(key).context("target just created")?;
        if !t.storage {
            bail!("format {:?} has no storage-image support", t.format);
        }
        let (view, array_view, a64_view, a64_array) =
            (t.storage_view, t.array_view, t.atomic64_view, t.atomic64_array_view);
        self.claim_target_storage_slot(storage_index, key);
        self.bindless_mut()?.write_storage_image(storage_index, view, array_view)?;
        self.bindless_mut()?.write_storage_image_atomic64(storage_index, a64_view, a64_array)?;
        self.storage_targets.insert(key, storage_index);
        Ok(())
    }

    /// Compute pipelines built so far.
    pub fn compute_built_len(&self) -> usize {
        self.compute.built_len()
    }

    /// Target images currently bound to storage slots.
    pub fn storage_target_count(&self) -> usize {
        self.storage_targets.len()
    }

    /// Pipeline layout every compiled pipeline is built against.
    pub fn compiled_pipeline_layout(&self) -> vk::PipelineLayout {
        self.compiled_layout
    }

    /// Bindless descriptor sets (absent when the device lacks descriptor indexing).
    pub fn bindless(&self) -> Option<&BindlessResources> {
        self.bindless.as_ref()
    }

    fn bindless_mut(&mut self) -> Result<&mut BindlessResources> {
        self.bindless.as_mut().context("bindless descriptor set 1 is unavailable on this device")
    }

    /// Upload a 2D texture into set 1 binding 1 (`MimgDim::D2`); returns its bindless index.
    /// See [`BindlessResources::upload_texture_2d`].
    pub fn upload_texture_2d(
        &mut self,
        vk: &VkContext,
        width: u32,
        height: u32,
        dxgi_format: u32,
        data: &[u8],
        row_pitch: u32,
    ) -> Result<u32> {
        self.bindless_mut()?.upload_texture_2d(vk, width, height, dxgi_format, data, row_pitch)
    }

    /// Upload a 2D texture into the frontend-owned bindless `index` (the index the frontend
    /// wrote into the resource's SRV slots). See [`BindlessResources::upload_frontend_texture_2d`].
    #[allow(clippy::too_many_arguments)]
    pub fn upload_frontend_texture_2d(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        dxgi_format: u32,
        data: &[u8],
        row_pitch: u32,
    ) -> Result<()> {
        self.release_non_target_srv_slot(index);
        self.bindless_mut()?.upload_frontend_texture_2d(vk, index, width, height, dxgi_format, data, row_pitch)
    }

    /// Point frontend `index` back at the default texture.
    /// Upload a mip chain of every array layer (tightly packed, mip-major) into frontend
    /// bindless `index` (bindings 1 and 5).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_frontend_texture(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        packed: &[u8],
    ) -> Result<()> {
        self.release_non_target_srv_slot(index);
        self.bindless_mut()?.upload_frontend_texture(vk, index, width, height, mips, layers, dxgi_format, packed)
    }

    /// Zero-copy owned-buffer variant of [`Self::upload_frontend_texture`].
    #[allow(clippy::too_many_arguments)]
    pub fn upload_frontend_texture_owned(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        packed: Vec<u8>,
    ) -> Result<()> {
        self.release_non_target_srv_slot(index);
        self.bindless_mut()?.upload_frontend_texture_owned(vk, index, width, height, mips, layers, dxgi_format, packed)
    }

    /// Create a title sampler (and its compare twin) at frontend sampler `index`.
    pub fn create_title_sampler(&mut self, vk: &VkContext, index: u32, desc: &crate::textures::SamplerDesc) -> Result<()> {
        self.bindless_mut()?.create_title_sampler(vk, index, desc)
    }

    pub fn reset_frontend_texture(&mut self, index: u32) -> Result<()> {
        self.release_non_target_srv_slot(index);
        self.bindless_mut()?.reset_frontend_slot(index)
    }

    /// Create a sampler in set 1 binding 16; returns its bindless index.
    pub fn create_sampler(&mut self, vk: &VkContext, linear: bool, clamp: bool) -> Result<u32> {
        self.bindless_mut()?.create_sampler(vk, linear, clamp)
    }

    /// Import host memory for BDA access; returns the device address of `host_ptr`.
    /// See [`HostMemoryImporter::import_region`].
    pub fn import_host_memory(&mut self, vk: &VkContext, host_ptr: *const u8, byte_len: usize) -> Result<u64> {
        self.host_mem.import_region(vk, host_ptr, byte_len)
    }

    pub fn host_memory(&self) -> &HostMemoryImporter {
        &self.host_mem
    }

    pub fn host_memory_mut(&mut self) -> &mut HostMemoryImporter {
        &mut self.host_mem
    }

    /// Compact summary of live/unique/retired host imports for periodic `mem-stats` logging.
    pub fn host_imports_summary(&self) -> String {
        self.host_mem.summary_line()
    }

    /// The guest page table (absent if it could not be created).
    pub fn page_table(&self) -> Option<&VkPageTable> {
        self.page_table.as_ref()
    }

    /// Mutable access to the guest page table (for Seam A sparse scheduling tests).
    pub fn page_table_mut(&mut self) -> Option<&mut VkPageTable> {
        self.page_table.as_mut()
    }

    /// `true` when this presenter's [`VkPageTable`] is running in hardware sparse VA (`32 × 2 GiB`
    /// **Sparse VA Chunk** array + 256-byte **Chunk Table**) mode.
    pub fn sparse_va_active(&self) -> bool {
        self.page_table.as_ref().is_some_and(|pt| pt.is_sparse())
    }

    /// Snapshot of hardware sparse VA telemetry (`SparseVaStats`).
    pub fn sparse_va_stats(&self) -> SparseVaStats {
        self.page_table
            .as_ref()
            .map(|pt| pt.sparse_va_stats(Some(&self.vram_mirror)))
            .unwrap_or_default()
    }

    /// Non-blocking `try_read` variant of [`Self::sparse_va_stats`] safe for crash/VEH logs.
    pub fn try_sparse_va_stats(&self) -> SparseVaStats {
        self.page_table
            .as_ref()
            .map(|pt| pt.try_sparse_va_stats(Some(&self.vram_mirror)))
            .unwrap_or_default()
    }

    /// Override `HAMLET_SPARSE_BIND_BUDGET` on the page table (`Some(0)` = unlimited).
    pub fn set_sparse_bind_budget(&mut self, budget: Option<usize>) {
        if let Some(pt) = self.page_table.as_mut() {
            pt.set_sparse_bind_budget(budget);
        }
    }

    /// Explicitly toggle 3D burst-pacing mode on the page table (used by Seam A tests).
    pub fn set_sparse_3d_active(&mut self, active: bool) {
        if let Some(pt) = self.page_table.as_mut() {
            pt.set_3d_active(active);
        }
    }

    /// Before recording `frame`: import the pool pages its page remaps name by host address
    /// ([`crate::frame::GuestPageRemap::src_host`]), so the recording can look their device
    /// addresses up (m6 p3f). Skipped in hardware sparse VA mode (zero external host imports).
    fn import_remap_sources(&mut self, vk: &VkContext, frame: &RecordedFrame) {
        if self.page_table.as_ref().is_some_and(|pt| pt.is_sparse()) {
            return;
        }
        for c in &frame.cmds {
            let RecordedCmd::RemapGuestPages { remaps, .. } = c else { continue };
            for r in remaps.iter().filter(|r| r.src_host != 0 && r.count != 0) {
                let len = if r.constant { GUEST_PAGE_SIZE } else { r.count as u64 * GUEST_PAGE_SIZE };
                let before = self.host_mem.region_count();
                self.host_mem.import_range_tiled(vk, r.src_host, len, "remap_pool");
                self.stats.pool_imports += (self.host_mem.region_count() - before) as u64;
            }
        }
    }

    /// Import and map every guest alias region not mapped yet (`regions` is the frontend's
    /// append-only [`crate::GuestAliasSpace::regions`]). Returns the number newly mapped.
    pub fn sync_guest_memory(&mut self, vk: &VkContext, regions: &[AliasRegion]) -> usize {
        match self.page_table.as_mut() {
            Some(pt) => pt.sync_with_mirror(vk, &mut self.host_mem, regions, Some(&self.vram_mirror)),
            None => 0,
        }
    }

    /// Record target `key` as the current owner of sampled bindless `slot` and cancel any
    /// queued stale resets targeting `slot`.
    fn claim_target_srv_slot(&mut self, slot: u32, key: u64) {
        if slot == 0 {
            return;
        }
        self.target_srv_owners.insert(slot, key);
        for list in &mut self.pending_slot_resets {
            list.retain(|r| r.slot != slot);
        }
    }

    /// Record target `key` as the current owner of storage bindless `slot` and cancel any
    /// queued stale storage resets targeting `slot`.
    fn claim_target_storage_slot(&mut self, slot: u32, key: u64) {
        if slot == 0 {
            return;
        }
        self.target_storage_owners.insert(slot, key);
        self.pending_storage_resets.retain(|r| r.slot != slot);
        self.pending_volume_storage_resets.retain(|&(s, _, _)| s != slot);
    }

    /// Non-target resource (sampled texture, BC image, volume, or explicit reset) took sampled
    /// bindless `slot`: drop target ownership and cancel any stale queued target reset so the
    /// recycled slot is never clobbered.
    fn release_non_target_srv_slot(&mut self, slot: u32) {
        if slot == 0 {
            return;
        }
        self.target_srv_owners.remove(&slot);
        for list in &mut self.pending_slot_resets {
            list.retain(|r| r.slot != slot);
        }
    }

    /// Queue a per-slot sampled descriptor reset for `slot` ONLY if `owner_key` still owns it,
    /// so every `set1[f]` is updated only after `f`'s fence retires (zero in-flight update hazard)
    /// and recycled slots are never clobbered.
    fn queue_sampled_slot_reset(&mut self, slot: u32, owner_key: u64, kind: PendingSlotResetKind) {
        if slot == 0 || self.target_srv_owners.get(&slot) != Some(&owner_key) {
            return;
        }
        self.target_srv_owners.remove(&slot);
        for list in &mut self.pending_slot_resets {
            list.retain(|r| r.slot != slot);
            list.push(PendingTargetSlotReset { slot, kind });
        }
    }

    /// Queue a deferred storage-slot reset for `slot` ONLY if `owner_key` still owns it;
    /// applied once `completed_epoch >= after_epoch` (all frames using `owner_key` finished,
    /// before `destroy_target` runs at `after_epoch + 1`).
    fn queue_storage_slot_reset(&mut self, slot: u32, owner_key: u64, after_epoch: u64) {
        if slot == 0 || self.target_storage_owners.get(&slot) != Some(&owner_key) {
            return;
        }
        self.target_storage_owners.remove(&slot);
        self.pending_storage_resets.retain(|r| r.slot != slot);
        self.pending_storage_resets.push(PendingStorageSlotReset { slot, after_epoch });
    }

    /// Queue per-slot 1x1 black `(0, 0, 0, 0)` writes for a newly deferred colour/stencil target
    /// SRV `slot` without touching any in-flight `set1[other]` copy.
    fn queue_deferred_black_slot(&mut self, vk: &VkContext, slot: u32, key: u64) {
        if slot == 0 {
            return;
        }
        if self.targets.black_default_views().is_none()
            && let Err(e) = self.targets.ensure_black_default(vk)
        {
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[hamlet-vk] black target default unavailable (falling back to white default): {e:#}");
            }
        }
        self.claim_target_srv_slot(slot, key);
        for list in &mut self.pending_slot_resets {
            list.push(PendingTargetSlotReset { slot, kind: PendingSlotResetKind::SampledBlack });
        }
    }

    /// Flush queued per-slot sampled resets onto the NOW-IDLE `set1[slot]` only, and apply any
    /// storage-slot resets whose `after_epoch <= completed_epoch`. Must be called only after
    /// `frames[slot].in_flight` has been waited (and after `self.targets.retire_slot(slot)` has
    /// updated `completed_epoch`).
    fn flush_pending_slot_resets_for_slot(&mut self, slot: usize) {
        let Some(resets) = self.pending_slot_resets.get_mut(slot).map(std::mem::take) else {
            return;
        };
        let black_views = self.targets.black_default_views();
        let white_views = self.targets.white_default_views();
        if !resets.is_empty()
            && let Some(b) = self.bindless.as_mut()
        {
            let set1 = b.sets_for_slot(slot)[1];
            let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(resets.len() * 3);
            let mut targets: Vec<(u32, u32)> = Vec::with_capacity(resets.len() * 3);
            let mut fallback_slots: Vec<u32> = Vec::new();
            let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            for r in resets {
                if !(crate::textures::FRONTEND_TEXTURE_INDEX_BASE..crate::textures::MAX_SAMPLED_IMAGES)
                    .contains(&r.slot)
                {
                    continue;
                }
                match r.kind {
                    PendingSlotResetKind::Volume1D => {
                        b.reset_volume_sampled_in_slot(slot, r.slot, true);
                        continue;
                    }
                    PendingSlotResetKind::Volume3D => {
                        b.reset_volume_sampled_in_slot(slot, r.slot, false);
                        continue;
                    }
                    PendingSlotResetKind::SampledBlack | PendingSlotResetKind::SampledWhite => {}
                }
                let views = match r.kind {
                    PendingSlotResetKind::SampledBlack => black_views,
                    PendingSlotResetKind::SampledWhite => white_views,
                    PendingSlotResetKind::Volume1D | PendingSlotResetKind::Volume3D => unreachable!(),
                };
                if let Some((v2d, v2da, vcube)) = views {
                    for (binding, view) in [
                        (crate::textures::SAMPLED_IMAGE_2D_BINDING, v2d),
                        (crate::textures::SAMPLED_IMAGE_2D_ARRAY_BINDING, v2da),
                        (crate::textures::SAMPLED_IMAGE_CUBE_BINDING, vcube),
                    ] {
                        targets.push((binding, r.slot));
                        image_infos.push(
                            vk::DescriptorImageInfo::default()
                                .image_view(view)
                                .image_layout(ro),
                        );
                    }
                } else {
                    fallback_slots.push(r.slot);
                }
            }
            if !targets.is_empty() {
                let writes: Vec<vk::WriteDescriptorSet<'_>> = targets
                    .iter()
                    .enumerate()
                    .map(|(i, &(binding, idx))| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set1)
                            .dst_binding(binding)
                            .dst_array_element(idx)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&image_infos[i..i + 1])
                    })
                    .collect();
                unsafe { self.device.update_descriptor_sets(&writes, &[]) };
            }
            for idx in fallback_slots {
                let _ = b.reset_frontend_slot(idx);
            }
        }
        if !self.pending_storage_resets.is_empty() {
            let done = self.targets.completed_epoch();
            let mut keep = Vec::with_capacity(self.pending_storage_resets.len());
            let mut due_slots = Vec::new();
            for r in std::mem::take(&mut self.pending_storage_resets) {
                if r.after_epoch <= done {
                    due_slots.push(r.slot);
                } else {
                    keep.push(r);
                }
            }
            self.pending_storage_resets = keep;
            if let Some(b) = self.bindless.as_ref() {
                for s in due_slots {
                    b.reset_storage_image(s);
                }
            }
        }
        if !self.pending_volume_storage_resets.is_empty() {
            let done = self.targets.completed_epoch();
            let mut keep = Vec::with_capacity(self.pending_volume_storage_resets.len());
            let mut due = Vec::new();
            for (slot, is_1d, after_epoch) in std::mem::take(&mut self.pending_volume_storage_resets) {
                if after_epoch <= done {
                    due.push((slot, is_1d));
                } else {
                    keep.push((slot, is_1d, after_epoch));
                }
            }
            self.pending_volume_storage_resets = keep;
            if let Some(b) = self.bindless.as_ref() {
                for (slot, is_1d) in due {
                    b.reset_volume_storage(slot, is_1d);
                }
            }
        }
    }

    /// Re-defer idle pure attachments and depth/stencil UAV stand-ins that have not been touched
    /// since `idle_cutoff_epoch` back into `deferred_targets` for epoch-safe VRAM reclamation.
    fn redefer_idle_targets(&mut self, vk: &VkContext, idle_cutoff_epoch: u64) {
        if !lazy_targets_enabled() {
            return;
        }
        let candidates = self.targets.idle_redeferrable_keys(idle_cutoff_epoch);
        for (k, desc) in candidates {
            // Skip stand-ins with per-mip/alias views we cannot reconstruct losslessly from `desc`.
            if let Some(t) = self.targets.get(k)
                && (!t.alias_slots.is_empty() || !t.storage_alias_slots.is_empty())
            {
                continue;
            }
            if let Some((slots, after_epoch)) = self.targets.retire_key(k) {
                self.deferred_rest.retain(|&dk| dk != k);
                let st_slot = self.storage_targets.remove(&k);
                if let Some(s) = st_slot {
                    self.queue_storage_slot_reset(s, k, after_epoch);
                }
                if slots.srv_index != 0 {
                    let kind = if slots.is_depth {
                        PendingSlotResetKind::SampledWhite
                    } else {
                        PendingSlotResetKind::SampledBlack
                    };
                    self.queue_sampled_slot_reset(slots.srv_index, k, kind);
                }
                let entry = self.defer_target_desc(vk, &desc);
                if let Some(s) = st_slot
                    && s != 0
                    && !entry.storage_slots.contains(&s)
                {
                    entry.storage_slots.push(s);
                }
            }
        }
    }

    /// Drain the global released-volume queue into `self.pending_released_volumes` without
    /// retiring yet. If `cancel_key` is `Some(k)`, removes `k` from `pending_released_volumes`
    /// because the title reallocated a new volume at the same `ID3D12Resource*` address.
    fn intake_released_volumes(&mut self, cancel_key: Option<u64>) {
        let keys = crate::volumes::take_released_volumes();
        if !keys.is_empty() {
            for k in keys {
                if !self.pending_released_volumes.contains(&k) {
                    self.pending_released_volumes.push(k);
                }
            }
        }
        if let Some(k) = cancel_key {
            self.pending_released_volumes.retain(|&p| p != k);
        }
    }

    /// Retire volumes whose backing `ID3D12Resource` was released AFTER the current frame has
    /// been recorded and submitted (`targets.note_submitted` already ran), queueing owner-checked
    /// per-slot sampled (`1D`/`1DArray` or `3D`) and epoch-deferred storage descriptor resets.
    fn drain_released_volumes_after_submit(&mut self) {
        self.intake_released_volumes(None);
        let keys = std::mem::take(&mut self.pending_released_volumes);
        if keys.is_empty() {
            return;
        }
        let after_epoch = self.targets.submit_epoch();
        for key in keys {
            if let Some(slots) = self.volumes.retire_key(key) {
                let owner = key | VOLUME_OWNER_TAG;
                let kind = if slots.is_1d {
                    PendingSlotResetKind::Volume1D
                } else {
                    PendingSlotResetKind::Volume3D
                };
                if slots.srv_index != 0 {
                    self.queue_sampled_slot_reset(slots.srv_index, owner, kind);
                }
                for s in slots.alias_slots {
                    if s != 0 {
                        self.queue_sampled_slot_reset(s, owner, kind);
                    }
                }
                if slots.storage_index != 0
                    && self.target_storage_owners.get(&slots.storage_index) == Some(&owner)
                {
                    self.target_storage_owners.remove(&slots.storage_index);
                    self.pending_volume_storage_resets
                        .retain(|&(s, is1d, _)| !(s == slots.storage_index && is1d == slots.is_1d));
                    self.pending_volume_storage_resets.push((slots.storage_index, slots.is_1d, after_epoch));
                }
            }
        }
    }

    /// Whether any Vulkan heap (or specifically `DEVICE_LOCAL` when `vram_only`) is at or above
    /// `pct`% of its reported WDDM memory budget.
    fn under_wddm_pressure(vk: &VkContext, pct: u64, vram_only: bool) -> bool {
        vk.query_memory_budget().iter().any(|&(usage, budget, flags)| {
            (!vram_only || flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                && budget > 0
                && usage.saturating_mul(100) >= budget.saturating_mul(pct)
        })
    }

    /// Record (or update) deferred metadata for `desc` without allocating a `VkImage`.
    fn defer_target_desc(&mut self, vk: &VkContext, desc: &RenderTargetDesc) -> &mut DeferredTarget {
        let key = desc.key;
        if desc.srv_index != 0 && !is_depth_standin_key(key) {
            if !desc.is_depth {
                self.queue_deferred_black_slot(vk, desc.srv_index, key);
            } else {
                self.claim_target_srv_slot(desc.srv_index, key);
            }
        }
        let entry = self.deferred_targets.entry(key).or_insert_with(|| DeferredTarget {
            desc: *desc,
            storage_slots: Vec::new(),
            mip_aliases: Vec::new(),
            stencil_aliases: Vec::new(),
            mip_uavs: Vec::new(),
        });
        let same_shape = entry.desc.width == desc.width
            && entry.desc.height == desc.height
            && entry.desc.dxgi_format == desc.dxgi_format
            && entry.desc.is_depth == desc.is_depth
            && entry.desc.array_size == desc.array_size
            && entry.desc.mips == desc.mips;
        if same_shape {
            if desc.srv_index != 0 {
                entry.desc.srv_index = desc.srv_index;
            }
        } else {
            let keep_srv = if desc.srv_index != 0 { desc.srv_index } else { entry.desc.srv_index };
            entry.desc = RenderTargetDesc { srv_index: keep_srv, ..*desc };
        }
        entry
    }

    /// Register `desc` for lazy materialization on first actual GPU use (`HAMLET_LAZY_TARGETS=1`,
    /// default) or materialize immediately when lazy targets are disabled or `desc.key` is
    /// already live.
    pub fn register_target(&mut self, vk: &VkContext, desc: &RenderTargetDesc) -> Result<()> {
        self.intake_released_targets(Some(crate::targets::target_base_key(desc.key)));
        if lazy_targets_enabled() && self.targets.get(desc.key).is_none() {
            let _ = self.defer_target_desc(vk, desc);
            return Ok(());
        }
        self.materialize_target_with_deferred(vk, desc)
    }

    /// Materialize a previously deferred target by `key`, if present in `deferred_targets`.
    fn materialize_deferred_key(&mut self, vk: &VkContext, key: u64) -> Result<bool> {
        let Some(deferred) = self.deferred_targets.remove(&key) else {
            return Ok(false);
        };
        self.lazy_materialized += 1;
        let desc = deferred.desc;
        self.materialize_target_now(vk, &desc)?;
        self.apply_deferred_bindings(deferred)?;
        Ok(true)
    }

    /// Ensure `desc` is backed by a live `VkImage`, merging and replaying any previously deferred
    /// bindings (SRV index, storage slots, format/mip/stencil aliases, per-mip UAVs).
    fn materialize_target_with_deferred(&mut self, vk: &VkContext, desc: &RenderTargetDesc) -> Result<()> {
        let deferred = self.deferred_targets.remove(&desc.key);
        let merged = match deferred.as_ref() {
            Some(def) => {
                self.lazy_materialized += 1;
                RenderTargetDesc {
                    srv_index: if desc.srv_index != 0 { desc.srv_index } else { def.desc.srv_index },
                    ..*desc
                }
            }
            None => *desc,
        };
        self.materialize_target_now(vk, &merged)?;
        if let Some(def) = deferred {
            self.apply_deferred_bindings(def)?;
        }
        Ok(())
    }

    fn apply_deferred_bindings(&mut self, deferred: DeferredTarget) -> Result<()> {
        let key = deferred.desc.key;
        for slot in deferred.storage_slots {
            if let Err(e) = self.bind_storage_slot_live(key, slot) {
                eprintln!("[hamlet-vk] deferred storage slot {slot} for target 0x{key:x} skipped: {e:#}");
            }
        }
        for (dxgi_format, first_mip, mip_count, srv_index) in deferred.mip_aliases {
            if let Ok((v2d, v2da, layout)) =
                self.targets.ensure_alias_view_mip(key, dxgi_format, first_mip, mip_count, srv_index)
                && srv_index != 0
            {
                self.claim_target_srv_slot(srv_index, key);
                let _ = self.bindless_mut().and_then(|b| {
                    b.write_frontend_texture_2d(srv_index, v2d, layout)?;
                    b.write_frontend_texture_2d_array(srv_index, v2da, layout)
                });
            }
        }
        for srv_index in deferred.stencil_aliases {
            if let Ok((v2d, v2da, layout)) = self.targets.ensure_stencil_view(key, srv_index)
                && srv_index != 0
            {
                self.claim_target_srv_slot(srv_index, key);
                let _ = self.bindless_mut().and_then(|b| {
                    b.write_frontend_texture_2d(srv_index, v2d, layout)?;
                    b.write_frontend_texture_2d_array(srv_index, v2da, layout)
                });
            }
        }
        for (mip, uav_slot) in deferred.mip_uavs {
            if let Ok((mv, layout)) = self.targets.ensure_mip_storage_view(key, mip, uav_slot)
                && uav_slot != 0
            {
                self.claim_target_srv_slot(uav_slot, key);
                self.claim_target_storage_slot(uav_slot, key);
                let _ = self.bindless_mut().and_then(|b| {
                    b.write_frontend_texture_2d(uav_slot, mv.srv_2d, layout)?;
                    b.write_frontend_texture_2d_array(uav_slot, mv.srv_2da, layout)?;
                    b.write_storage_image(uav_slot, mv.storage_2d, mv.storage_2da)?;
                    b.write_storage_image_atomic64(uav_slot, mv.atomic64_2d, mv.atomic64_2da)
                });
                self.storage_targets.entry(key).or_insert(uav_slot);
            }
        }
        Ok(())
    }

    /// Create the image of `desc` now and, for a sampled target, write it into its bindless slot.
    fn materialize_target_now(&mut self, vk: &VkContext, desc: &RenderTargetDesc) -> Result<()> {
        let after_epoch = self.targets.submit_epoch().max(self.targets.last_used_epoch(desc.key));
        let created = self.targets.ensure(vk, desc)?;
        for slot in self.targets.take_replaced_alias_slots() {
            let kind = if desc.is_depth {
                PendingSlotResetKind::SampledWhite
            } else {
                PendingSlotResetKind::SampledBlack
            };
            self.queue_sampled_slot_reset(slot, desc.key, kind);
        }
        for slot in self.targets.take_replaced_storage_alias_slots() {
            self.queue_sampled_slot_reset(slot, desc.key, PendingSlotResetKind::SampledBlack);
            self.queue_storage_slot_reset(slot, desc.key, after_epoch);
        }
        if created && desc.is_depth {
            // Depth SRV (prep H §2.2): the depth-aspect view, read in its resting layout.
            let (srv, srv_array, srv_cube, layout, sampled) = self
                .targets
                .get(desc.key)
                .map(|t| (t.srv_view(), t.srv_array_view, t.srv_cube_view, t.srv_layout(), t.depth_sampled))
                .context("target just created")?;
            if desc.srv_index != 0 && sampled {
                self.claim_target_srv_slot(desc.srv_index, desc.key);
                self.bindless_mut()?.write_frontend_texture_2d(desc.srv_index, srv, layout)?;
                self.bindless_mut()?.write_frontend_texture_2d_array(desc.srv_index, srv_array, layout)?;
                self.bindless_mut()?.write_frontend_texture_cube(desc.srv_index, srv_cube, layout)?;
            }
        } else if created {
            let (srv, srv_array, srv_cube, layout, view, array_view, a64_view, a64_array, storage) = self
                .targets
                .get(desc.key)
                .map(|t| (t.srv_view(), t.srv_array_view, t.srv_cube_view, t.srv_layout(), t.storage_view, t.array_view, t.atomic64_view, t.atomic64_array_view, t.storage))
                .context("target just created")?;
            if desc.srv_index != 0 {
                self.claim_target_srv_slot(desc.srv_index, desc.key);
                self.bindless_mut()?.write_frontend_texture_2d(desc.srv_index, srv, layout)?;
                // The same index sampled as a Texture2DArray (shadow cascades) or CubeArray.
                self.bindless_mut()?.write_frontend_texture_2d_array(desc.srv_index, srv_array, layout)?;
                self.bindless_mut()?.write_frontend_texture_cube(desc.srv_index, srv_cube, layout)?;
            }
            // A re-created image (same key, new shape) keeps its storage slot.
            if let Some(&slot) = self.storage_targets.get(&desc.key) {
                if storage {
                    self.claim_target_storage_slot(slot, desc.key);
                    self.bindless_mut()?.write_storage_image(slot, view, array_view)?;
                    self.bindless_mut()?.write_storage_image_atomic64(slot, a64_view, a64_array)?;
                } else {
                    self.storage_targets.remove(&desc.key);
                    self.queue_storage_slot_reset(slot, desc.key, after_epoch);
                }
            }
        }
        Ok(())
    }

    /// Retire every deferred and live target belonging to released `ID3D12Resource*` `base_key`:
    /// deferred entries are dropped immediately (0 VRAM), live images queue per-slot sampled and
    /// epoch-deferred storage descriptor resets (never mutating in-flight `set1` descriptors and
    /// verifying slot ownership) and move into `targets.retired` for destruction once all in-flight
    /// frames finish.
    pub fn retire_resource_targets(&mut self, base_key: u64) {
        let def_keys: Vec<u64> = self
            .deferred_targets
            .keys()
            .copied()
            .filter(|&k| crate::targets::target_base_key(k) == base_key)
            .collect();
        let def_after = self.targets.submit_epoch();
        for k in def_keys {
            if let Some(def) = self.deferred_targets.remove(&k) {
                if def.desc.srv_index != 0 {
                    let kind = if def.desc.is_depth {
                        PendingSlotResetKind::SampledWhite
                    } else {
                        PendingSlotResetKind::SampledBlack
                    };
                    self.queue_sampled_slot_reset(def.desc.srv_index, k, kind);
                }
                for &(_, _, _, slot) in &def.mip_aliases {
                    let kind = if def.desc.is_depth {
                        PendingSlotResetKind::SampledWhite
                    } else {
                        PendingSlotResetKind::SampledBlack
                    };
                    self.queue_sampled_slot_reset(slot, k, kind);
                }
                for &slot in &def.stencil_aliases {
                    self.queue_sampled_slot_reset(slot, k, PendingSlotResetKind::SampledBlack);
                }
                for &slot in &def.storage_slots {
                    self.queue_storage_slot_reset(slot, k, def_after);
                }
                for &(_, slot) in &def.mip_uavs {
                    self.queue_sampled_slot_reset(slot, k, PendingSlotResetKind::SampledBlack);
                    self.queue_storage_slot_reset(slot, k, def_after);
                }
            }
        }
        let retired = self.targets.retire_by_base_key(base_key);
        for (k, slots, after_epoch) in retired {
            self.deferred_rest.retain(|&dk| dk != k);
            if let Some(st_slot) = self.storage_targets.remove(&k) {
                self.queue_storage_slot_reset(st_slot, k, after_epoch);
            }
            if slots.srv_index != 0 {
                let kind = if slots.is_depth {
                    PendingSlotResetKind::SampledWhite
                } else {
                    PendingSlotResetKind::SampledBlack
                };
                self.queue_sampled_slot_reset(slots.srv_index, k, kind);
            }
            for s in slots.alias_slots {
                let kind = if slots.is_depth {
                    PendingSlotResetKind::SampledWhite
                } else {
                    PendingSlotResetKind::SampledBlack
                };
                self.queue_sampled_slot_reset(s, k, kind);
            }
            for s in slots.storage_alias_slots {
                self.queue_sampled_slot_reset(s, k, PendingSlotResetKind::SampledBlack);
                self.queue_storage_slot_reset(s, k, after_epoch);
            }
        }
    }

    /// Move newly released resource base keys from the frontend queue into
    /// `self.pending_released_targets` without retiring them before the current unrecorded frame
    /// finishes recording. When `cancel_base` is `Some(b)` (a brand-new resource is being
    /// registered at COM pointer `b`), cancel any prior pending release for `b` so the new
    /// resource is not retired after submission.
    fn intake_released_targets(&mut self, cancel_base: Option<u64>) {
        for base_key in crate::targets::take_released_targets() {
            if !self.pending_released_targets.contains(&base_key) {
                self.pending_released_targets.push(base_key);
            }
        }
        if let Some(b) = cancel_base {
            self.pending_released_targets.retain(|&k| k != b);
        }
    }

    /// Retire all pending released targets AFTER the current frame has been recorded and
    /// submitted (`targets.note_submitted` already ran), so a target used in frame N and released
    /// by the title before frame N's `present_frame` runs stays intact for frame N.
    fn drain_released_targets_after_submit(&mut self) {
        self.intake_released_targets(None);
        for base_key in std::mem::take(&mut self.pending_released_targets) {
            self.retire_resource_targets(base_key);
        }
    }

    /// Number of targets currently deferred (metadata only, zero VRAM allocated).
    pub fn deferred_target_count(&self) -> usize {
        self.deferred_targets.len()
    }

    /// m6 p3m4: create the GPU-owned BC image `desc` (if it does not exist) and bind it at
    /// frontend sampled slot `srv_index` (2D and 2D-array bindings), whether the SRV that owns
    /// the slot was created before or after the first copy into the image.
    pub fn register_bc_image(&mut self, vk: &VkContext, desc: &crate::frame::BcImageDesc, srv_index: u32) -> Result<()> {
        self.bc.ensure(vk, desc)?;
        let (v2d, v2da, vcube) = self.bc.get(desc.key).map(|i| (i.view, i.view_array, i.view_cube)).context("BC image just created")?;
        if srv_index != 0 {
            self.release_non_target_srv_slot(srv_index);
            let layout = crate::bcimg::BcImage::resting_layout();
            self.bindless_mut()?.claim_gpu_slot(srv_index);
            self.bindless_mut()?.write_frontend_texture_2d(srv_index, v2d, layout)?;
            self.bindless_mut()?.write_frontend_texture_2d_array(srv_index, v2da, layout)?;
            self.bindless_mut()?.write_frontend_texture_cube(srv_index, vcube, layout)?;
        }
        Ok(())
    }

    /// m6 p3m4: destroy GPU-owned BC image `key` once no frame in flight can use it (the
    /// frontend waits `FRAMES_IN_FLIGHT + 1` presents after the resource was destroyed and its
    /// slots were reset).
    pub fn retire_bc_image(&mut self, key: u64) -> bool {
        self.bc.destroy(key)
    }

    /// GPU-owned BC images alive.
    pub fn bc_image_count(&self) -> usize {
        self.bc.len()
    }

    /// Create (or re-shape) the 3D image of a volume texture and bind it at its sampled and
    /// storage indices (m6 p3g, [`crate::volumes`]).
    pub fn register_volume(&mut self, vk: &VkContext, desc: &crate::volumes::VolumeDesc) -> Result<()> {
        self.intake_released_volumes(Some(desc.key));
        let ensured = self.volumes.ensure(vk, desc)?;
        for slot in self.volumes.take_replaced_alias_slots() {
            let _ = self.bindless_mut().and_then(|b| b.reset_frontend_slot(slot));
        }
        if let Some(view) = ensured {
            let v = self.volumes.get(desc.key).context("volume just created")?;
            let (d, view_array, a64_view) = (v.desc, v.view_array, v.atomic64_view);
            let owner = desc.key | VOLUME_OWNER_TAG;
            if d.srv_index != 0 {
                self.claim_target_srv_slot(d.srv_index, owner);
            }
            if d.storage_index != 0 {
                self.claim_target_storage_slot(d.storage_index, owner);
            }
            if d.is_1d() {
                self.bindless_mut()?.write_image_1d(d.srv_index, d.storage_index, view, view_array)?;
            } else {
                self.bindless_mut()?.write_volume(d.srv_index, d.storage_index, view)?;
                self.bindless_mut()?.write_volume_atomic64(d.storage_index, a64_view)?;
            }
        }
        Ok(())
    }

    /// Create (or reuse) a `SAMPLED`-only format-reinterpreted alias view of 2D target `desc`
    /// in `dxgi_format` and bind it at frontend sampled slot `srv_index`. Ensures the parent
    /// target exists first so concurrent queuing from the title thread can never race.
    pub fn register_target_alias(
        &mut self,
        vk: &VkContext,
        desc: &RenderTargetDesc,
        dxgi_format: u32,
        srv_index: u32,
    ) -> Result<()> {
        self.register_target_mip_alias(vk, desc, dxgi_format, 0, 0, srv_index)
    }

    /// Create (or reuse) a `SAMPLED`-only format-reinterpreted and/or mip-subrange alias view of
    /// 2D target `desc` and bind it at frontend sampled slot `srv_index`. Deferred when `desc` is
    /// not yet materialized (unless `HAMLET_LAZY_TARGETS=0`).
    pub fn register_target_mip_alias(
        &mut self,
        vk: &VkContext,
        desc: &RenderTargetDesc,
        dxgi_format: u32,
        first_mip: u16,
        mip_count: u16,
        srv_index: u32,
    ) -> Result<()> {
        self.intake_released_targets(Some(crate::targets::target_base_key(desc.key)));
        if lazy_targets_enabled() && self.targets.get(desc.key).is_none() {
            if srv_index != 0 {
                if !desc.is_depth {
                    self.queue_deferred_black_slot(vk, srv_index, desc.key);
                } else {
                    self.claim_target_srv_slot(srv_index, desc.key);
                }
            }
            let entry = self.defer_target_desc(vk, desc);
            let spec = (dxgi_format, first_mip, mip_count, srv_index);
            if !entry.mip_aliases.contains(&spec) {
                entry.mip_aliases.push(spec);
            }
            return Ok(());
        }
        self.materialize_target_with_deferred(vk, desc)?;
        let (v2d, v2da, layout) = self.targets.ensure_alias_view_mip(desc.key, dxgi_format, first_mip, mip_count, srv_index)?;
        if srv_index != 0 {
            self.claim_target_srv_slot(srv_index, desc.key);
            self.bindless_mut()?.write_frontend_texture_2d(srv_index, v2d, layout)?;
            self.bindless_mut()?.write_frontend_texture_2d_array(srv_index, v2da, layout)?;
        }
        Ok(())
    }

    /// Create (or reuse) a `SAMPLED`-only stencil-aspect view of depth-stencil target `desc`
    /// (swizzled `ZERO/R/ZERO/ONE` so `.g` reads stencil `uint8`) and bind it at `srv_index`.
    /// Deferred when `desc` is not yet materialized (unless `HAMLET_LAZY_TARGETS=0`).
    pub fn register_target_stencil_alias(
        &mut self,
        vk: &VkContext,
        desc: &RenderTargetDesc,
        srv_index: u32,
    ) -> Result<()> {
        self.intake_released_targets(Some(crate::targets::target_base_key(desc.key)));
        if lazy_targets_enabled() && self.targets.get(desc.key).is_none() {
            if srv_index != 0 {
                self.queue_deferred_black_slot(vk, srv_index, desc.key);
            }
            let entry = self.defer_target_desc(vk, desc);
            if srv_index != 0 && !entry.stencil_aliases.contains(&srv_index) {
                entry.stencil_aliases.push(srv_index);
            }
            return Ok(());
        }
        self.materialize_target_with_deferred(vk, desc)?;
        let (v2d, v2da, layout) = self.targets.ensure_stencil_view(desc.key, srv_index)?;
        if srv_index != 0 {
            self.claim_target_srv_slot(srv_index, desc.key);
            self.bindless_mut()?.write_frontend_texture_2d(srv_index, v2d, layout)?;
            self.bindless_mut()?.write_frontend_texture_2d_array(srv_index, v2da, layout)?;
        }
        Ok(())
    }

    /// Create (or reuse) per-mip UAV views at `mip` of multi-mip target `desc` and bind both
    /// sampled and storage descriptor slots at `uav_slot`. Depth/stencil UAV stand-ins are
    /// deferred until the first `SyncDepthStorage` uses them.
    pub fn register_target_mip_uav(
        &mut self,
        vk: &VkContext,
        desc: &RenderTargetDesc,
        mip: u16,
        uav_slot: u32,
    ) -> Result<()> {
        self.intake_released_targets(Some(crate::targets::target_base_key(desc.key)));
        if lazy_targets_enabled()
            && is_depth_standin_key(desc.key)
            && self.targets.get(desc.key).is_none()
        {
            if uav_slot != 0 {
                self.claim_target_srv_slot(uav_slot, desc.key);
                self.claim_target_storage_slot(uav_slot, desc.key);
            }
            let entry = self.defer_target_desc(vk, desc);
            let spec = (mip, uav_slot);
            if uav_slot != 0 && !entry.mip_uavs.contains(&spec) {
                entry.mip_uavs.push(spec);
            }
            return Ok(());
        }
        self.materialize_target_with_deferred(vk, desc)?;
        let (mv, layout) = self.targets.ensure_mip_storage_view(desc.key, mip, uav_slot)?;
        if uav_slot != 0 {
            self.claim_target_srv_slot(uav_slot, desc.key);
            self.claim_target_storage_slot(uav_slot, desc.key);
            self.bindless_mut()?.write_frontend_texture_2d(uav_slot, mv.srv_2d, layout)?;
            self.bindless_mut()?.write_frontend_texture_2d_array(uav_slot, mv.srv_2da, layout)?;
            self.bindless_mut()?.write_storage_image(uav_slot, mv.storage_2d, mv.storage_2da)?;
            self.bindless_mut()?.write_storage_image_atomic64(uav_slot, mv.atomic64_2d, mv.atomic64_2da)?;
            // Track as a storage target even when mip 0 was never registered via
            // `register_storage_target` (e.g. mip 0 rendered/copied, mips 1..N UAV-written),
            // so compute dispatches always transition the image to `GENERAL`.
            self.storage_targets.entry(desc.key).or_insert(uav_slot);
        }
        Ok(())
    }

    /// Reset a retired UAV (sampled + storage) bindless slot back to defaults.
    pub fn reset_frontend_uav_slot(&mut self, slot: u32) -> Result<()> {
        self.release_non_target_srv_slot(slot);
        self.target_storage_owners.remove(&slot);
        self.pending_storage_resets.retain(|r| r.slot != slot);
        self.pending_volume_storage_resets.retain(|&(s, _, _)| s != slot);
        let b = self.bindless_mut()?;
        b.reset_frontend_slot(slot)?;
        b.reset_storage_image(slot);
        Ok(())
    }

    /// Create (or reuse) a `SAMPLED`-only format-reinterpreted alias view of 3D/1D volume `desc`
    /// in `dxgi_format` and bind it at frontend sampled slot `srv_index`. Ensures the parent
    /// volume exists first so concurrent queuing from the title thread can never race.
    pub fn register_volume_alias(
        &mut self,
        vk: &VkContext,
        desc: &crate::volumes::VolumeDesc,
        dxgi_format: u32,
        srv_index: u32,
    ) -> Result<()> {
        self.register_volume(vk, desc)?;
        let (view, view_array, is_1d) = self.volumes.ensure_alias_view(desc.key, dxgi_format, srv_index)?;
        if srv_index != 0 {
            self.claim_target_srv_slot(srv_index, desc.key | VOLUME_OWNER_TAG);
            if is_1d {
                self.bindless_mut()?.write_image_1d(srv_index, 0, view, view_array)?;
            } else {
                self.bindless_mut()?.write_volume(srv_index, 0, view)?;
            }
        }
        Ok(())
    }

    /// Texel data for the volume image of `key` (m6 p3j, [`crate::volumes::VolumePool::set_data`]).
    pub fn volume_data(&mut self, key: u64, data: &[u8]) -> Result<()> {
        self.volumes.set_data(key, data)
    }

    /// Volume images created so far.
    pub fn volume_count(&self) -> usize {
        self.volumes.len()
    }

    /// Number of target images created so far.
    pub fn target_count(&self) -> usize {
        self.targets.len()
    }

    /// Copy colour target `key` back to the host (waits for the GPU): `(width, height,
    /// tightly packed texels)` in the image's format.
    pub fn read_back_target(&mut self, vk: &VkContext, key: u64) -> Result<(u32, u32, Vec<u8>)> {
        unsafe { self.device.device_wait_idle() }?;
        let (image, extent, format, layout, range, rest) = {
            let t = self.targets.get(key).with_context(|| format!("no target image for key 0x{key:x}"))?;
            if t.is_depth() {
                bail!("depth readback is not supported");
            }
            (t.image, t.extent, t.format, t.layout, t.range(), t.resting_layout())
        };
        let texel = match format {
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
            vk::Format::R32G32B32A32_SFLOAT => 16,
            vk::Format::R8_UNORM => 1,
            vk::Format::R16_SFLOAT => 2,
            _ => 4,
        };
        let size = extent.width as u64 * extent.height as u64 * texel;
        let d = &self.device;
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&buf_info, None) }.context("vkCreateBuffer (readback)")?;
        let mut memory = vk::DeviceMemory::null();
        let mut cmd = vk::CommandBuffer::null();
        let res = (|| -> Result<Vec<u8>> {
            let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
            memory = host_visible_alloc(vk, d, reqs, false)?;
            unsafe { d.bind_buffer_memory(buffer, memory, 0) }?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.oneoff_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            cmd = unsafe { d.allocate_command_buffers(&alloc) }?[0];
            let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
                [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(rw)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(rw)
                    .old_layout(from)
                    .new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)]
            };
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let b = barrier(layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
                d.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region]);
                let back = if layout == vk::ImageLayout::UNDEFINED { rest } else { layout };
                let b = barrier(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, back);
                let host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b).memory_barriers(&host));
                d.end_command_buffer(cmd)?;
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd)?;
            let mut out = vec![0u8; size as usize];
            unsafe {
                let p = crate::own_ranges::map(d, memory, size, "readback")?;
                std::ptr::copy_nonoverlapping(p.cast::<u8>(), out.as_mut_ptr(), out.len());
                crate::own_ranges::unmap(d, memory);
            }
            Ok(out)
        })();
        unsafe {
            if cmd != vk::CommandBuffer::null() {
                d.free_command_buffers(self.oneoff_pool, &[cmd]);
            }
            d.destroy_buffer(buffer, None);
            if memory != vk::DeviceMemory::null() {
                d.free_memory(memory, None);
            }
        }
        if let Some(t) = self.targets.get_mut(key) {
            if t.layout == vk::ImageLayout::UNDEFINED {
                t.layout = rest;
            }
        }
        res.map(|v| (extent.width, extent.height, v))
    }

    /// Copy mip `mip` / layer `layer` of GPU-owned BC image `key` back to the host (waits for the
    /// GPU): `(blocks across, blocks down, raw blocks)`.
    pub fn read_back_bc(&mut self, vk: &VkContext, key: u64, mip: u32, layer: u32) -> Result<(u32, u32, Vec<u8>)> {
        unsafe { self.device.device_wait_idle() }?;
        let (image, desc, bb) = {
            let i = self.bc.get(key).with_context(|| format!("no BC image for key 0x{key:x}"))?;
            (i.image, i.desc, i.block_bytes)
        };
        if mip >= desc.mips || layer >= desc.layers {
            bail!("BC image 0x{key:x} has no mip {mip} / layer {layer}");
        }
        let (bw, bh) = crate::bcimg::mip_blocks(desc.width, desc.height, mip);
        let (mw, mh) = crate::bcimg::mip_dims(desc.width, desc.height, mip);
        let size = bw as u64 * bh as u64 * bb as u64;
        let d = self.device.clone();
        let buf_info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&buf_info, None) }.context("vkCreateBuffer (BC readback)")?;
        let mut memory = vk::DeviceMemory::null();
        let mut cmd = vk::CommandBuffer::null();
        let res = (|| -> Result<Vec<u8>> {
            let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
            memory = host_visible_alloc(vk, &d, reqs, false)?;
            unsafe { d.bind_buffer_memory(buffer, memory, 0) }?;
            let alloc = vk::CommandBufferAllocateInfo::default().command_pool(self.oneoff_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
            cmd = unsafe { d.allocate_command_buffers(&alloc) }?[0];
            unsafe { d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))? };
            // The image is idle: the sub-resource goes rest -> TRANSFER_SRC -> rest.
            self.bc.transition_sub(cmd, key, mip, layer, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, false);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: layer, layer_count: 1 })
                .image_extent(vk::Extent3D { width: mw, height: mh, depth: 1 });
            unsafe { d.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region]) };
            self.bc.transition_sub(cmd, key, mip, layer, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, true);
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            unsafe {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
                d.end_command_buffer(cmd)?;
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd)?;
            let mut out = vec![0u8; size as usize];
            unsafe {
                let p = crate::own_ranges::map(&d, memory, size, "readback")?;
                std::ptr::copy_nonoverlapping(p.cast::<u8>(), out.as_mut_ptr(), out.len());
                crate::own_ranges::unmap(&d, memory);
            }
            Ok(out)
        })();
        unsafe {
            if cmd != vk::CommandBuffer::null() {
                d.free_command_buffers(self.oneoff_pool, &[cmd]);
            }
            d.destroy_buffer(buffer, None);
            if memory != vk::DeviceMemory::null() {
                d.free_memory(memory, None);
            }
        }
        res.map(|v| (bw, bh, v))
    }

    fn destroy_swapchain_views(&mut self) {
        unsafe {
            for v in self.views.drain(..) {
                self.device.destroy_image_view(v, None);
            }
            for s in self.render_finished.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
        }
        self.images.clear();
    }

    /// (Re)create the swapchain for the window's current size. Returns `Ok(false)` when the
    /// window has no client area (minimised); the presenter then skips frames and retries.
    fn recreate_swapchain(&mut self) -> Result<bool> {
        let caps = unsafe {
            self.surface_fn.get_physical_device_surface_capabilities(self.physical_device, self.surface)
        }
        .context("vkGetPhysicalDeviceSurfaceCapabilitiesKHR (recreate) failed")?;
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            let e = client_extent(self.hwnd);
            vk::Extent2D {
                width: e.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: e.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            self.needs_recreate = true;
            return Ok(false);
        }

        unsafe { self.device.device_wait_idle() }.context("vkDeviceWaitIdle (recreate) failed")?;

        let formats = unsafe { self.surface_fn.get_physical_device_surface_formats(self.physical_device, self.surface) }
            .context("vkGetPhysicalDeviceSurfaceFormatsKHR (recreate) failed")?;
        let format = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .or_else(|| formats.first().copied())
            .context("surface reports no formats")?;
        let modes = unsafe {
            self.surface_fn.get_physical_device_surface_present_modes(self.physical_device, self.surface)
        }
        .context("vkGetPhysicalDeviceSurfacePresentModesKHR (recreate) failed")?;
        let present_mode = select_present_mode(&modes)?;
        if present_mode != vk::PresentModeKHR::FIFO {
            static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            LOGGED.get_or_init(|| {
                eprintln!("[hamlet-vk] swapchain present mode: {present_mode:?} (supported: {modes:?})");
            });
        }
        let mut image_count = caps.min_image_count.max(3);
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }
        let composite = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|c| caps.supported_composite_alpha.contains(*c))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let blit = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_DST);
        let mut usage = if blit {
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
        // Screenshots copy the presented image out; only requested when they are on.
        if self.screenshot.is_some() && caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        self.swapchain_readback = usage.contains(vk::ImageUsageFlags::TRANSFER_SRC);

        let old = self.swapchain;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);
        let new = unsafe { self.swapchain_fn.create_swapchain(&info, None) }.context("vkCreateSwapchainKHR failed")?;
        self.destroy_swapchain_views();
        if old != vk::SwapchainKHR::null() {
            unsafe { self.swapchain_fn.destroy_swapchain(old, None) };
            self.stats.swapchain_recreations += 1;
        }
        self.swapchain = new;
        self.format = format;
        self.extent = extent;
        self.swapchain_blit = blit;
        self.images = unsafe { self.swapchain_fn.get_swapchain_images(new) }.context("vkGetSwapchainImagesKHR (recreate) failed")?;
        for &image in &self.images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format.format)
                .subresource_range(color_range());
            self.views.push(unsafe { self.device.create_image_view(&view_info, None) }.context("vkCreateImageView (swapchain) failed")?);
            self.render_finished.push(
                unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                    .context("vkCreateSemaphore (render_finished) failed")?,
            );
        }
        if self.hud_format != format.format {
            if self.hud_pipeline != vk::Pipeline::null() {
                unsafe { self.device.destroy_pipeline(self.hud_pipeline, None) };
                self.hud_pipeline = vk::Pipeline::null();
            }
            let pass = PassFormats { colors: vec![format.format], depth: vk::Format::UNDEFINED };
            let mut hud_gs = GraphicsState::default();
            hud_gs.blend = crate::pipeline::BlendState {
                enable: true,
                src: 5, // SRC_ALPHA
                dst: 6, // INV_SRC_ALPHA
                op: 1,  // ADD
                src_alpha: 2, // ONE
                dst_alpha: 6, // INV_SRC_ALPHA
                op_alpha: 1,
                write_mask: 0xF,
            };
            self.hud_pipeline = pipeline::build_pipeline(
                &self.device,
                self.layout,
                &pass,
                vk::PrimitiveTopology::TRIANGLE_LIST,
                &spirv::hud_vertex_shader(),
                &spirv::hud_fragment_shader(),
                None,
                &hud_gs,
            )?;
            self.hud_format = format.format;
        }
        self.stats.extent = (extent.width, extent.height);
        self.stats.image_count = self.images.len() as u32;
        self.needs_recreate = false;
        Ok(true)
    }

    /// Ensure `depth_copy_scratch[self.slot]` holds at least `need` bytes (`DEVICE_LOCAL`).
    /// Called during `prepare_targets`, after `self.slot`'s fence has already signalled.
    fn ensure_depth_copy_scratch(&mut self, vk: &VkContext, need: u64) {
        if need == 0 || self.slot >= self.depth_copy_scratch.len() {
            return;
        }
        let aligned = (need + 4095) & !4095;
        let (old_buf, old_mem, old_cap) = self.depth_copy_scratch[self.slot];
        if old_buf != vk::Buffer::null() && old_cap >= aligned {
            return;
        }
        let d = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(aligned)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let Ok(buf) = (unsafe { d.create_buffer(&info, None) }) else { return };
        let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
        let Ok(ty) = vk.find_memory_type(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ) else {
            unsafe { d.destroy_buffer(buf, None) };
            return;
        };
        let Ok(mem) = (unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty),
                None,
            )
        }) else {
            unsafe { d.destroy_buffer(buf, None) };
            return;
        };
        if unsafe { d.bind_buffer_memory(buf, mem, 0) }.is_err() {
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            return;
        }
        if old_buf != vk::Buffer::null() {
            unsafe {
                d.destroy_buffer(old_buf, None);
                d.free_memory(old_mem, None);
            }
        }
        self.depth_copy_scratch[self.slot] = (buf, mem, aligned);
    }

    /// Create (and bindless-register) every target the frame names, before recording.
    fn prepare_targets(&mut self, vk: &VkContext, frame: &RecordedFrame) {
        let cur_epoch = self.targets.next_submit_epoch();
        let mut seen: HashSet<u64> = HashSet::new();
        let mut max_depth_scratch: u64 = 0;
        let mut bc_run_scratch: u64 = 0;
        const MAX_BC_BATCH_SCRATCH: u64 = 16 << 20;
        for c in &frame.cmds {
            if !matches!(c, RecordedCmd::CopyImageToBc { .. }) {
                bc_run_scratch = 0;
            }
            let descs: Vec<RenderTargetDesc> = match c {
                RecordedCmd::SetRenderTargets { colors, depth } => {
                    colors.iter().copied().filter(|c| c.key != 0).chain(*depth).collect()
                }
                RecordedCmd::ClearTarget { target, .. }
                | RecordedCmd::ClearDepthStencil { target, .. }
                | RecordedCmd::PresentSource { target, .. } => vec![*target],
                RecordedCmd::CopyImage { src, dst, extent, .. } => {
                    if src.is_depth && dst.is_depth && src.dxgi_format != dst.dxgi_format {
                        max_depth_scratch = max_depth_scratch.max(extent[0] as u64 * extent[1] as u64 * 4);
                    }
                    vec![*src, *dst]
                }
                RecordedCmd::CopyImageToBuffer { src, .. } => vec![*src],
                RecordedCmd::CopyImageToBc { src, dst, extent, .. } => {
                    if let Err(e) = self.bc.ensure(vk, dst) {
                        eprintln!("[hamlet-vk] BC image 0x{:x} unavailable: {e:#}", dst.key);
                    }
                    let bb = crate::textures::dxgi_texel_format(dst.dxgi_format).map_or(16, |f| f.block_bytes) as u64;
                    let item_bytes = extent[0] as u64 * extent[1] as u64 * bb;
                    max_depth_scratch = max_depth_scratch.max(item_bytes);
                    let aligned_next = ((bc_run_scratch + 15) & !15).saturating_add(item_bytes);
                    bc_run_scratch = aligned_next.min(MAX_BC_BATCH_SCRATCH);
                    max_depth_scratch = max_depth_scratch.max(bc_run_scratch);
                    vec![*src]
                }
                RecordedCmd::CopyBcImage { src, dst, .. } => {
                    for d in [src, dst] {
                        if let Err(e) = self.bc.ensure(vk, d) {
                            eprintln!("[hamlet-vk] BC image 0x{:x} unavailable: {e:#}", d.key);
                        }
                    }
                    continue;
                }
                RecordedCmd::SyncDepthStorage { depth, .. } => {
                    for k in [
                        *depth,
                        *depth | crate::frame::DEPTH_STORAGE_TAG,
                        *depth | crate::frame::STENCIL_STORAGE_TAG,
                    ] {
                        if let Err(e) = self.materialize_deferred_key(vk, k) {
                            eprintln!("[hamlet-vk] lazy depth stand-in 0x{k:x} unavailable: {e:#}");
                        }
                        if self.targets.get(k).is_some() {
                            self.targets.mark_used(k, cur_epoch);
                            self.targets.restore_priority_if_low(vk, k);
                        }
                    }
                    if let Some(t) = self.targets.get(*depth) {
                        let mut total = 0u64;
                        for m in 0..t.mips.max(1) {
                            let mw = (t.extent.width >> m).max(1) as u64;
                            let mh = (t.extent.height >> m).max(1) as u64;
                            total = (total + 3) & !3;
                            total += mw * mh * 4;
                        }
                        max_depth_scratch = max_depth_scratch.max(total);
                    }
                    continue;
                }
                _ => continue,
            };
            for d in descs {
                if d.key != 0 && seen.insert(d.key) {
                    if let Err(e) = self.materialize_target_with_deferred(vk, &d) {
                        eprintln!("[hamlet-vk] render target 0x{:x} unavailable: {e:#}", d.key);
                    }
                    if self.targets.get(d.key).is_some() {
                        self.targets.mark_used(d.key, cur_epoch);
                        self.targets.restore_priority_if_low(vk, d.key);
                    }
                }
            }
        }
        if max_depth_scratch > 0 {
            self.ensure_depth_copy_scratch(vk, max_depth_scratch);
        }
    }

    /// Drain pending sparse updates, plan pre-frame & rare mid-frame conflict-split batches,
    /// allocate any needed per-slot segment command buffers, and submit the pre-frame
    /// `vkQueueBindSparse` batch on `vk.sparse_queue` synchronized via `sparse_timeline`.
    fn prepare_frame_sparse_submit(
        &mut self,
        vk: &VkContext,
        frame: &RecordedFrame,
        cmd: vk::CommandBuffer,
        image_available: Option<vk::Semaphore>,
    ) -> Result<SparseSubmitState> {
        let mut state = SparseSubmitState {
            splits: Vec::new(),
            next_split: 0,
            pending_image_available: image_available,
            pending_sparse_wait: None,
            cur_cmd: cmd,
            had_mid_frame_split: false,
        };
        if !self.page_table.as_ref().is_some_and(|pt| pt.is_sparse()) {
            return Ok(state);
        }

        // Drain presenter-side pending queues into sparse bind updates before planning.
        let pending_nulls = std::mem::take(&mut self.pending_pt_nulls);
        let _pending_detaches = std::mem::take(&mut self.pending_mirror_detaches);
        let pending_promos = std::mem::take(&mut self.pending_mirror_promotions);
        if self.vram_mirror.is_enabled() {
            // Legacy PT update queue is unused in sparse mode; drain so it never grows unbounded.
            let _ = self.vram_mirror.take_pending_pt_updates();
        }

        let plan = {
            let pt = self.page_table.as_mut().unwrap();
            for (gp, _, _) in pending_nulls {
                pt.queue_sparse_bind(gp, None);
            }
            if !pending_promos.is_empty() {
                pt.promote_mirror_pages_sparse_with_importer(&pending_promos, &self.vram_mirror, Some(&self.host_mem));
            }
            pt.plan_frame_sparse_batches_with_importer(&frame.cmds, &self.vram_mirror, Some(&self.host_mem))
        };

        // Ensure `frames[slot].extra_cmds` has one primary command buffer per mid-frame split
        // (allocated from `frames[slot].pool` right after `reset_command_pool`).
        let need_extra = plan.mid_frame_splits.len();
        if need_extra > self.frames[self.slot].extra_cmds.len() {
            let add_n = (need_extra - self.frames[self.slot].extra_cmds.len()) as u32;
            let pool = self.frames[self.slot].pool;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(add_n);
            let newly = unsafe { self.device.allocate_command_buffers(&alloc) }
                .context("vkAllocateCommandBuffers (sparse split segments)")?;
            let slot_idx = self.slot;
            let base_idx = self.frames[slot_idx].extra_cmds.len();
            for (i, &cb) in newly.iter().enumerate() {
                vk.set_object_name(cb, &format!("hamlet.present.cmd[{slot_idx}].seg[{}]", base_idx + i + 1));
            }
            self.frames[slot_idx].extra_cmds.extend(newly);
        }

        if !plan.pre_frame.is_empty() {
            let wait_frame_tl = if plan.pre_frame.has_overwrite_or_unbind {
                self.timeline.as_ref().and_then(|t| {
                    let submitted = t.submitted();
                    (submitted > 0).then(|| t.semaphore().map(|sem| (sem, submitted))).flatten()
                })
            } else {
                None
            };
            let sig_sparse_tl = self.sparse_timeline.as_ref().and_then(|t| t.next_signal());
            let pt = self.page_table.as_mut().unwrap();
            pt.submit_coalesced_sparse_batch(
                vk,
                &plan.pre_frame,
                wait_frame_tl,
                sig_sparse_tl,
                vk::Fence::null(),
                false,
            )?;
            if let (Some(st), Some((_, serial))) = (self.sparse_timeline.as_ref(), sig_sparse_tl) {
                st.mark_submitted(serial);
            }
            state.pending_sparse_wait = sig_sparse_tl;
        }
        state.splits = plan.mid_frame_splits;
        Ok(state)
    }

    /// Execute one rare mid-frame conflict split: close and submit graphics segment `k` signaling
    /// `frame_timeline = T_k` (attaching `image_available` only if this is segment `0`), submit
    /// the coalesced mid-frame `vkQueueBindSparse` batch on `vk.sparse_queue` waiting on `T_k` and
    /// signaling `sparse_timeline = S_{k+1}`, and begin per-slot segment command buffer `k+1`.
    fn execute_mid_frame_sparse_split(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        split_idx: usize,
        state: &mut SparseSubmitState,
    ) -> Result<vk::CommandBuffer> {
        self.maybe_emit_spill_host_read_barrier(cmd);
        unsafe { self.device.end_command_buffer(cmd) }.context("vkEndCommandBuffer (sparse split segment)")?;

        let tl = self
            .timeline
            .as_ref()
            .cloned()
            .context("frame timeline missing during mid-frame sparse split")?;
        let (tl_sem, seg_serial) = tl
            .next_signal()
            .context("frame timeline destroyed during mid-frame sparse split")?;

        let mut waits: Vec<vk::SemaphoreSubmitInfo<'_>> = Vec::with_capacity(2);
        if let Some(img_sem) = state.pending_image_available.take() {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(img_sem)
                    .stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
            );
        }
        if let Some((sp_sem, sp_val)) = state.pending_sparse_wait.take() {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sp_sem)
                    .value(sp_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(tl_sem)
            .value(seg_serial)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&cmds)
            .signal_semaphore_infos(&signals)];
        self.resolve_and_capture_gpu_write_baselines(false);
        {
            let queue_arc = Arc::clone(&self.queue);
            let q = queue_arc.lock().unwrap_or_else(|p| p.into_inner());
            unsafe { self.device.queue_submit2(*q, &submit, vk::Fence::null()) }
                .context("vkQueueSubmit2 (mid-frame sparse split segment)")?;
            self.vram_mirror.on_submit_with_timeline(self.slot, Some(seg_serial));
            self.commit_pending_gpu_writes_after_submit();
        }
        tl.mark_submitted(seg_serial);

        let sig_sparse_tl = self.sparse_timeline.as_ref().and_then(|t| t.next_signal());
        let deferred_remaps = std::mem::take(&mut state.splits[split_idx].deferred_remaps);
        {
            let pt = self.page_table.as_mut().unwrap();
            pt.submit_coalesced_sparse_batch(
                vk,
                &state.splits[split_idx].batch,
                Some((tl_sem, seg_serial)),
                sig_sparse_tl,
                vk::Fence::null(),
                true,
            )?;
            if !deferred_remaps.is_empty() {
                // Apply deferred `VramMirrorPool` guest-alias updates right at the split boundary
                // (after segment `k` finished recording) so segment `k` observed pre-split mirror
                // aliases and segment `k+1` observes post-split mirror aliases.
                pt.apply_remap_mirror_aliases_with_importer(&deferred_remaps, &self.vram_mirror, Some(&self.host_mem));
                let extra = self.vram_mirror.take_pending_sparse_binds();
                for u in extra {
                    let target = u.binding.map(crate::page_table::SparsePageTarget::from);
                    if pt.sparse_bound_binding(u.guest_page) != target {
                        pt.queue_sparse_bind(u.guest_page, target);
                    }
                }
            }
        }
        if let (Some(st), Some((_, serial))) = (self.sparse_timeline.as_ref(), sig_sparse_tl) {
            st.mark_submitted(serial);
        }
        state.pending_sparse_wait = sig_sparse_tl;
        state.next_split = split_idx + 1;
        state.had_mid_frame_split = true;

        let next_cmd = self.frames[self.slot].extra_cmds[split_idx];
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { self.device.begin_command_buffer(next_cmd, &begin) }
            .context("vkBeginCommandBuffer (sparse split continuation)")?;
        state.cur_cmd = next_cmd;
        Ok(next_cmd)
    }

    /// Transition to 3D gameplay mode on the first indirect mesh draw, enabling async pipeline
    /// concurrency caps and hardware sparse VA cold-bind burst pacing before frame planning.
    fn maybe_enter_3d_mode(&mut self, frame: &RecordedFrame) {
        if self.first_3d_frame.is_none()
            // The anchor is the first *indirect* mesh draw, as it was while direct `DispatchMesh`
            // calls were dropped (before m6 p3m12): under validation the title issues a few direct
            // mesh draws ~200 frames before the scene's indirect ones (loading artwork on screen).
            && frame.cmds.iter().any(|c| matches!(c, RecordedCmd::DrawMeshTasksIndirect { .. }))
        {
            self.first_3d_frame = Some(frame.index);
            self.pool.set_3d_active(true);
            if let Some(pt) = self.page_table.as_mut() {
                pt.set_3d_active(true);
            }
            eprintln!("[hamlet-vk] first 3D frame (first indirect mesh draw): f={}", frame.index);
        }
    }

    /// Replay `frame` into the next swapchain image and present it (FIFO, so this paces to
    /// the display's refresh). Returns the total number of frames presented so far; a
    /// skipped frame (minimised window, out-of-date swapchain, acquire timeout) leaves the
    /// count unchanged. Pumps the window's messages first when called on its thread.
    pub fn present_frame(&mut self, vk: &VkContext, frame: &RecordedFrame) -> Result<u64> {
        pump_window_messages(self.hwnd);
        if (self.needs_recreate || self.swapchain == vk::SwapchainKHR::null()) && !self.recreate_swapchain()? {
            self.stats.skipped_frames += 1;
            return Ok(self.stats.presented_frames);
        }
        let us = |t: std::time::Instant| t.elapsed().as_micros() as u64;
        self.phases = FramePhases::default();
        self.pending_recording_gpu_writes.clear();
        let fs = &self.frames[self.slot];
        let (cmd, pool, image_available, in_flight) = (fs.cmd, fs.pool, fs.image_available, fs.in_flight);
        let t = std::time::Instant::now();
        match unsafe { self.device.wait_for_fences(&[in_flight], true, FENCE_TIMEOUT_NS) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => bail!("frame fence not signalled within 5 s (GPU hang?)"),
            Err(e) => bail!("vkWaitForFences failed: {e}"),
        }
        self.phases.fence_wait_us = us(t);
        // The frame that last used this slot has finished: its upload staging, retired BVH VRAM
        // slots, and any pending screenshot readback can now be safely retired without stalling.
        self.retire_capture_slot(self.slot);
        if let Some(b) = self.bindless.as_mut() {
            b.retire_slot(self.slot);
        }
        self.targets.retire_slot(self.slot);
        self.flush_pending_slot_resets_for_slot(self.slot);
        self.vram_mirror.on_slot_complete(self.slot);
        self.host_mem.retire_slot(self.slot);
        if let Some(h) = self.hw_rt.as_mut() {
            h.retire_slot(self.slot);
        }
        self.bc.tick_epoch();
        // Periodic VRAM maintenance (every ~30 presents): proactively trim empty texture blocks
        // above 85% VRAM budget (before WDDM silently pages over PCIe), demote cold render-target
        // priorities (`1.0 -> 0.1`), and re-defer idle pure attachments / depth stand-ins.
        if self.stats.presented_frames.is_multiple_of(30) {
            if Self::under_wddm_pressure(vk, 85, true)
                && let Some(b) = self.bindless.as_mut()
            {
                let _ = b.trim_idle_memory();
            }
            let cur_ep = self.targets.submit_epoch();
            if cur_ep > 120 {
                let _ = self.targets.update_memory_priorities(vk, cur_ep - 120);
            }
            if cur_ep > 180 {
                self.redefer_idle_targets(vk, cur_ep - 180);
            }
        }
        if let Some(m) = self.markers.as_mut() {
            m.begin_frame(self.slot);
        }
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.sample_gpu_timing(self.slot);
            hud.poll_hotkey();
        }
        self.drain_oob_zero_desc(self.slot);
        self.work_meta[self.slot].clear();
        if let Some(s) = self.sanitizer.as_mut() {
            s.begin_frame(self.slot);
        }
        if let Some(r) = self.bvh_refit.as_mut() {
            r.begin_frame(self.slot);
        }
        // Only stall on `others` when VVL strictly requires single-set descriptor sync
        // (`needs_cross_slot_wait()`) OR when WDDM reports genuine memory pressure (>= 92% of
        // heap budget) AND there is reclaimable retired/staging memory to free.
        let must_wait_desc = self.bindless.as_ref().is_some_and(|b| b.needs_cross_slot_wait());
        let pressure_drain = !must_wait_desc
            && Self::under_wddm_pressure(vk, 92, false)
            && (self.host_mem.has_retired()
                || self.targets.retired_len() > 0
                || self.bindless.as_ref().is_some_and(|b| b.pending_upload_count() >= 256));
        let heavy_upload_burst = must_wait_desc || pressure_drain;
        if heavy_upload_burst {
            let t = std::time::Instant::now();
            let others: Vec<vk::Fence> = self.frames.iter().enumerate().filter(|(i, _)| *i != self.slot).map(|(_, f)| f.in_flight).collect();
            if !others.is_empty() {
                match unsafe { self.device.wait_for_fences(&others, true, FENCE_TIMEOUT_NS) } {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => bail!("frame fences not signalled within 5 s (GPU hang?)"),
                    Err(e) => bail!("vkWaitForFences failed: {e}"),
                }
                if let Some(b) = self.bindless.as_mut() {
                    for s in 0..FRAMES_IN_FLIGHT {
                        if s != self.slot {
                            b.retire_slot(s);
                        }
                    }
                    if pressure_drain {
                        let _ = b.trim_idle_memory();
                    }
                }
                for s in 0..FRAMES_IN_FLIGHT {
                    if s != self.slot {
                        self.targets.retire_slot(s);
                        self.flush_pending_slot_resets_for_slot(s);
                        self.vram_mirror.on_slot_complete(s);
                        self.host_mem.retire_slot(s);
                        if let Some(h) = self.hw_rt.as_mut() {
                            h.retire_slot(s);
                        }
                    }
                }
            }
            self.phases.descriptor_wait_us = us(t);
        }
        let t = std::time::Instant::now();
        self.prepare_targets(vk, frame);
        self.phases.prepare_us = us(t);
        let t = std::time::Instant::now();

        let acquired = unsafe {
            self.swapchain_fn.acquire_next_image(self.swapchain, ACQUIRE_TIMEOUT_NS, image_available, vk::Fence::null())
        };
        let (index, suboptimal) = match acquired {
            Ok(r) => r,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_recreate = true;
                self.stats.skipped_frames += 1;
                return Ok(self.stats.presented_frames);
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                self.stats.skipped_frames += 1;
                return Ok(self.stats.presented_frames);
            }
            Err(e) => bail!("vkAcquireNextImageKHR failed: {e}"),
        };
        self.phases.acquire_us = us(t);
        let image = self.images[index as usize];
        let view = self.views[index as usize];
        let render_finished = self.render_finished[index as usize];

        self.maybe_enter_3d_mode(frame);

        unsafe {
            self.device.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).context("vkResetCommandPool (present) failed")?;
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cmd, &begin).context("vkBeginCommandBuffer (present) failed")?;
        }
        let t_sparse = std::time::Instant::now();
        let mut sparse_state = self.prepare_frame_sparse_submit(vk, frame, cmd, Some(image_available))?;
        self.phases.sparse_us = us(t_sparse);
        if let Some(m) = self.markers.as_ref() {
            m.reset_timestamps(cmd, self.slot);
        }
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.begin_gpu_timing(cmd, self.slot);
        }
        let t = std::time::Instant::now();
        let (b0, u0) = (self.cache.builds + self.compute.builds, self.cache.build_us + self.compute.build_us);
        self.collect_pipelines();
        self.pool.maybe_save();
        self.wait_left = match self.compile_mode {
            PipelineCompileMode::Sync => None,
            PipelineCompileMode::Async { wait_per_frame } => Some(wait_per_frame),
        };
        // Texture copies queued since the last frame run first, ahead of every draw.
        let mark = self.mark_start(cmd, || "texture-uploads + init".to_string());
        if let Some(b) = self.bindless.as_mut() {
            let (n, bytes) = b.record_pending_uploads(vk, cmd, self.slot);
            self.phases.upload_copies = n;
            self.phases.upload_bytes = bytes;
        }
        self.mark_finish(cmd, mark);
        self.import_remap_sources(vk, frame);
        let new_imports = self.host_mem.total_imports() > self.last_submitted_host_regions;
        self.record(vk, &mut sparse_state, Some((image, view)), frame)?;
        let final_cmd = sparse_state.cur_cmd;
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.end_gpu_timing(final_cmd, self.slot);
        }
        self.maybe_emit_spill_host_read_barrier(final_cmd);
        unsafe { self.device.end_command_buffer(final_cmd) }.context("vkEndCommandBuffer (present) failed")?;
        self.phases.record_us = us(t);
        self.collect_pipelines();
        self.phases.pipelines_built = self.cache.builds + self.compute.builds - b0;
        self.phases.pipelines_in_flight = self.pool.in_flight() as u64;
        self.phases.pipeline_build_us = self.cache.build_us + self.compute.build_us - u0;

        // Only drain earlier in-flight slots after new host imports when WDDM actually reports
        // high residency pressure (>= 92%), avoiding 170–190 ms pipeline-bubble stalls.
        if new_imports && !heavy_upload_burst && Self::under_wddm_pressure(vk, 92, false) {
            let t = std::time::Instant::now();
            let others: Vec<vk::Fence> = self.frames.iter().enumerate().filter(|(i, _)| *i != self.slot).map(|(_, f)| f.in_flight).collect();
            if !others.is_empty() && unsafe { self.device.wait_for_fences(&others, true, FENCE_TIMEOUT_NS) }.is_ok() {
                if let Some(b) = self.bindless.as_mut() {
                    for s in 0..FRAMES_IN_FLIGHT {
                        if s != self.slot {
                            b.retire_slot(s);
                        }
                    }
                    let _ = b.trim_idle_memory();
                }
                for s in 0..FRAMES_IN_FLIGHT {
                    if s != self.slot {
                        self.targets.retire_slot(s);
                        self.flush_pending_slot_resets_for_slot(s);
                        self.vram_mirror.on_slot_complete(s);
                        self.host_mem.retire_slot(s);
                        if let Some(h) = self.hw_rt.as_mut() {
                            h.retire_slot(s);
                        }
                    }
                }
            }
            self.phases.descriptor_wait_us += us(t);
        }

        let tl_signal = self.timeline.as_ref().and_then(|t| t.next_signal());
        let mut signals = vec![vk::SemaphoreSubmitInfo::default()
            .semaphore(render_finished)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        if let Some((sem, serial)) = tl_signal {
            signals.push(vk::SemaphoreSubmitInfo::default().semaphore(sem).value(serial).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let mut waits: Vec<vk::SemaphoreSubmitInfo<'_>> = Vec::with_capacity(2);
        if let Some(img_sem) = sparse_state.pending_image_available.take() {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(img_sem)
                    .stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
            );
        }
        if let Some((sp_sem, sp_val)) = sparse_state.pending_sparse_wait.take() {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sp_sem)
                    .value(sp_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(final_cmd)];
        let submits = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&cmds)
            .signal_semaphore_infos(&signals)];
        let wait_present = [render_finished];
        let swapchains = [self.swapchain];
        let indices = [index];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_present)
            .swapchains(&swapchains)
            .image_indices(&indices);
        self.resolve_and_capture_gpu_write_baselines(true);
        let (presented, oom_dropped) = {
            let queue_arc = Arc::clone(&self.queue);
            let q = queue_arc.lock().unwrap();
            let t = std::time::Instant::now();
            unsafe { self.device.reset_fences(&[in_flight]) }.context("vkResetFences (present) failed")?;
            let sub_res = unsafe { self.device.queue_submit2(*q, &submits, in_flight) };
            let mut oom_dropped = false;
            if sub_res == Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) {
                self.recover_submit_oom(vk, "present", *q, self.slot, !sparse_state.had_mid_frame_split, tl_signal)?;
                oom_dropped = true;
            } else {
                sub_res.context("vkQueueSubmit2 failed")?;
            }
            self.last_submitted_host_regions = self.host_mem.total_imports();
            self.phases.submit_us = us(t);
            self.last_frame_cpu_ms =
                (self.phases.prepare_us + self.phases.sparse_us + self.phases.record_us + self.phases.submit_us) as f32 / 1000.0;
            if let Some(b) = self.bindless.as_mut() {
                b.note_submitted(self.slot);
            }
            self.targets.note_submitted(self.slot);
            self.drain_released_targets_after_submit();
            self.drain_released_volumes_after_submit();
            self.vram_mirror
                .on_submit_with_timeline(self.slot, tl_signal.map(|(_, serial)| serial));
            if !oom_dropped {
                self.commit_pending_gpu_writes_after_submit();
            } else {
                self.vram_mirror
                    .discard_uncommitted_gpu_write_baselines(&self.pending_recording_gpu_writes);
                self.pending_recording_gpu_writes.clear();
            }
            self.host_mem.note_submitted(self.slot);
            if let Some(h) = self.hw_rt.as_mut() {
                h.note_submitted(self.slot);
            }
            if let (Some(t), Some((_, serial))) = (self.timeline.as_ref(), tl_signal) {
                t.mark_submitted(serial);
            }
            let r = if oom_dropped {
                self.needs_recreate = true;
                self.stats.skipped_frames += 1;
                Ok(true)
            } else {
                let t = std::time::Instant::now();
                let r = unsafe { self.swapchain_fn.queue_present(*q, &present) };
                self.phases.present_us = us(t);
                r
            };
            (r, oom_dropped)
        };
        self.slot = (self.slot + 1) % FRAMES_IN_FLIGHT;
        if !oom_dropped {
            if self.pending_dump.is_some() {
                self.finish_target_dump(in_flight);
            }
            if self.pixel_watch_pending {
                self.finish_pixel_watch(in_flight);
            }
        }
        match presented {
            Ok(sub) => {
                self.needs_recreate |= sub || suboptimal;
                self.stats.presented_frames += 1;
                self.update_fps_title(vk, frame.draw_count() as u64);
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_recreate = true;
                self.stats.skipped_frames += 1;
            }
            Err(e) => bail!("vkQueuePresentKHR failed: {e}"),
        }
        Ok(self.stats.presented_frames)
    }

    /// Flush-submit (m6 p3c P1.3): record `frame` and submit it with a timeline signal, without
    /// acquiring, blitting or presenting a swapchain image. The frontend calls this when the
    /// title waits on work it has not presented yet, so that work runs on the GPU instead of
    /// being reported finished. Uses the next frame slot like a present. `Ok(false)` when there
    /// is no timeline to retire the work with (nothing was submitted).
    pub fn submit_offscreen(&mut self, vk: &VkContext, frame: &RecordedFrame) -> Result<bool> {
        let Some(timeline) = self.timeline.clone() else { return Ok(false) };
        self.pending_recording_gpu_writes.clear();
        let fs = &self.frames[self.slot];
        let (cmd, pool, in_flight) = (fs.cmd, fs.pool, fs.in_flight);
        match unsafe { self.device.wait_for_fences(&[in_flight], true, FENCE_TIMEOUT_NS) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => bail!("frame fence not signalled within 5 s (GPU hang?)"),
            Err(e) => bail!("vkWaitForFences failed: {e}"),
        }
        self.retire_capture_slot(self.slot);
        if let Some(b) = self.bindless.as_mut() {
            b.retire_slot(self.slot);
        }
        self.targets.retire_slot(self.slot);
        self.flush_pending_slot_resets_for_slot(self.slot);
        self.vram_mirror.on_slot_complete(self.slot);
        self.host_mem.retire_slot(self.slot);
        if let Some(h) = self.hw_rt.as_mut() {
            h.retire_slot(self.slot);
        }
        if let Some(m) = self.markers.as_mut() {
            m.begin_frame(self.slot);
        }
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.sample_gpu_timing(self.slot);
        }
        self.drain_oob_zero_desc(self.slot);
        self.work_meta[self.slot].clear();
        if let Some(s) = self.sanitizer.as_mut() {
            s.begin_frame(self.slot);
        }
        if let Some(r) = self.bvh_refit.as_mut() {
            r.begin_frame(self.slot);
        }
        if self.bindless.as_ref().is_some_and(|b| b.needs_cross_slot_wait()) {
            let others: Vec<vk::Fence> = self.frames.iter().enumerate().filter(|(i, _)| *i != self.slot).map(|(_, f)| f.in_flight).collect();
            if !others.is_empty() {
                match unsafe { self.device.wait_for_fences(&others, true, FENCE_TIMEOUT_NS) } {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => bail!("frame fences not signalled within 5 s (GPU hang?)"),
                    Err(e) => bail!("vkWaitForFences failed: {e}"),
                }
                for s in 0..FRAMES_IN_FLIGHT {
                    if s != self.slot {
                        self.vram_mirror.on_slot_complete(s);
                    }
                }
            }
        }
        if timeline.semaphore().is_none() {
            return Ok(false);
        }
        self.prepare_targets(vk, frame);
        self.maybe_enter_3d_mode(frame);
        unsafe {
            self.device.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).context("vkResetCommandPool (flush) failed")?;
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cmd, &begin).context("vkBeginCommandBuffer (flush) failed")?;
        }
        let mut sparse_state = self.prepare_frame_sparse_submit(vk, frame, cmd, None)?;
        if let Some(m) = self.markers.as_ref() {
            m.reset_timestamps(cmd, self.slot);
        }
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.begin_offscreen_gpu_timing(cmd, self.slot);
        }
        self.collect_pipelines();
        self.wait_left = match self.compile_mode {
            PipelineCompileMode::Sync => None,
            PipelineCompileMode::Async { wait_per_frame } => Some(wait_per_frame),
        };
        let mark = self.mark_start(cmd, || "flush-submit texture-uploads + init".to_string());
        if let Some(b) = self.bindless.as_mut() {
            b.record_pending_uploads(vk, cmd, self.slot);
        }
        self.mark_finish(cmd, mark);
        self.import_remap_sources(vk, frame);
        self.record(vk, &mut sparse_state, None, frame)?;
        let final_cmd = sparse_state.cur_cmd;
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.end_gpu_timing(final_cmd, self.slot);
        }
        self.maybe_emit_spill_host_read_barrier(final_cmd);
        unsafe { self.device.end_command_buffer(final_cmd) }.context("vkEndCommandBuffer (flush) failed")?;
        self.collect_pipelines();
        if self.host_mem.total_imports() > self.last_submitted_host_regions && Self::under_wddm_pressure(vk, 92, false) {
            let others: Vec<vk::Fence> = self.frames.iter().enumerate().filter(|(i, _)| *i != self.slot).map(|(_, f)| f.in_flight).collect();
            if !others.is_empty() && unsafe { self.device.wait_for_fences(&others, true, FENCE_TIMEOUT_NS) }.is_ok() {
                if let Some(b) = self.bindless.as_mut() {
                    for s in 0..FRAMES_IN_FLIGHT {
                        if s != self.slot {
                            b.retire_slot(s);
                        }
                    }
                    let _ = b.trim_idle_memory();
                }
                for s in 0..FRAMES_IN_FLIGHT {
                    if s != self.slot {
                        self.targets.retire_slot(s);
                        self.flush_pending_slot_resets_for_slot(s);
                        self.vram_mirror.on_slot_complete(s);
                        self.host_mem.retire_slot(s);
                        if let Some(h) = self.hw_rt.as_mut() {
                            h.retire_slot(s);
                        }
                    }
                }
            }
        }
        let Some((sem, serial)) = timeline.next_signal() else { return Ok(false) };
        let mut waits: Vec<vk::SemaphoreSubmitInfo<'_>> = Vec::with_capacity(1);
        if let Some((sp_sem, sp_val)) = sparse_state.pending_sparse_wait.take() {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sp_sem)
                    .value(sp_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let signals = [vk::SemaphoreSubmitInfo::default().semaphore(sem).value(serial).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(final_cmd)];
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&cmds)
            .signal_semaphore_infos(&signals)];
        self.resolve_and_capture_gpu_write_baselines(true);
        {
            let queue_arc = Arc::clone(&self.queue);
            let q = queue_arc.lock().unwrap();
            unsafe { self.device.reset_fences(&[in_flight]) }.context("vkResetFences (flush) failed")?;
            let sub_res = unsafe { self.device.queue_submit2(*q, &submit, in_flight) };
            if sub_res == Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) {
                self.log_oom_telemetry(vk, "flush");
                let trimmed = self.trim_after_oom(*q);
                eprintln!("[hamlet-vk] vkQueueSubmit2 (flush) OOM; drained queue, trimmed {} MiB idle VRAM, retrying submit", trimmed >> 20);
                let retry = unsafe { self.device.queue_submit2(*q, &submit, in_flight) };
                if retry == Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) {
                    self.recover_submit_oom(vk, "flush-retry", *q, self.slot, false, Some((sem, serial)))?;
                } else {
                    retry.context("vkQueueSubmit2 (flush) failed (after OOM retry)")?;
                }
            } else {
                sub_res.context("vkQueueSubmit2 (flush) failed")?;
            }
            self.last_submitted_host_regions = self.host_mem.total_imports();
            if let Some(b) = self.bindless.as_mut() {
                b.note_submitted(self.slot);
            }
            self.targets.note_submitted(self.slot);
            self.drain_released_targets_after_submit();
            self.drain_released_volumes_after_submit();
            self.vram_mirror.on_submit_with_timeline(self.slot, Some(serial));
            self.commit_pending_gpu_writes_after_submit();
            self.host_mem.note_submitted(self.slot);
            if let Some(h) = self.hw_rt.as_mut() {
                h.note_submitted(self.slot);
            }
            timeline.mark_submitted(serial);
        }
        self.slot = (self.slot + 1) % FRAMES_IN_FLIGHT;
        self.stats.flush_submits += 1;
        Ok(true)
    }

    /// Log Vulkan heap budgets, host import residency/callers, and OS commit pressure on OOM.
    fn log_oom_telemetry(&self, vk: &VkContext, where_: &str) {
        let heaps: Vec<String> = vk
            .query_memory_budget()
            .iter()
            .enumerate()
            .map(|(i, (u, b, f))| {
                let kind = if f.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) { "vram" } else { "sys" };
                format!("h{i}({kind})={}/{}MiB", u >> 20, b >> 20)
            })
            .collect();
        let (blocks, peak, freed, suballoc, dedicated, rebar) =
            self.bindless.as_ref().map_or((0, 0, 0, 0, 0, false), |b| b.vram_pool_stats());
        let ms = self.vram_mirror.stats();
        let sys_commit = os_commit_summary();
        eprintln!(
            "[hamlet-vk] OOM({where_}): heaps=[{}] {sys_commit} vram={{{}}} host_imports={{{}}} vram_pool={{blocks={} peak={} freed={} sub={} ded={} rebar={}}} vram_mirror={{rebar_slabs={} ({}MiB) rebar_pages={} spill_slabs={} ({}MiB) spill_pages={}}}",
            heaps.join(" "),
            self.vram_summary(),
            self.host_mem.summary_line(),
            blocks,
            peak,
            freed,
            suballoc,
            dedicated,
            rebar,
            ms.rebar_slabs,
            ms.rebar_committed_bytes >> 20,
            ms.rebar_live_pages,
            ms.spill_slabs,
            ms.spill_committed_bytes >> 20,
            ms.spill_live_pages,
        );
    }

    /// Wait for the locked graphics queue to go idle, retire every deferred slot, release empty
    /// VRAM blocks, and trim command pools. Uses `vkQueueWaitIdle` (never `vkDeviceWaitIdle`,
    /// which requires externally synchronizing every queue on the device).
    fn trim_after_oom(&mut self, q: vk::Queue) -> u64 {
        let _ = unsafe { self.device.queue_wait_idle(q) };
        for s in 0..FRAMES_IN_FLIGHT {
            if let Some(b) = self.bindless.as_mut() {
                b.retire_slot(s);
            }
            self.targets.retire_slot(s);
            self.flush_pending_slot_resets_for_slot(s);
            self.vram_mirror.on_slot_complete(s);
            self.host_mem.retire_slot(s);
            if let Some(h) = self.hw_rt.as_mut() {
                h.retire_slot(s);
            }
        }
        if let Some(h) = self.hw_rt.as_mut() {
            h.retire_all_idle();
        }
        self.drain_released_targets_after_submit();
        self.drain_released_volumes_after_submit();
        let trimmed = self.bindless.as_mut().map_or(0, |b| b.trim_idle_memory());
        for f in &self.frames {
            unsafe { self.device.trim_command_pool(f.pool, vk::CommandPoolTrimFlags::empty()) };
        }
        if self.oneoff_pool != vk::CommandPool::null() {
            unsafe { self.device.trim_command_pool(self.oneoff_pool, vk::CommandPoolTrimFlags::empty()) };
        }
        trimmed
    }

    /// Non-fatal recovery for `vkQueueSubmit2` returning `ERROR_OUT_OF_DEVICE_MEMORY`:
    /// drains the queue, trims idle allocations, clears unwritten marker/query state for `slot`,
    /// recreates `image_available[slot]` when acquired for present (so the next acquire never sees
    /// a still-signaled semaphore), and ensures `frames[slot].in_flight` and `tl_signal` are
    /// signaled without permanently disabling presentation.
    fn recover_submit_oom(
        &mut self,
        vk: &VkContext,
        where_: &str,
        q: vk::Queue,
        slot: usize,
        recreate_acquire_sem: bool,
        tl_signal: Option<(vk::Semaphore, u64)>,
    ) -> Result<()> {
        self.log_oom_telemetry(vk, where_);
        if let Some(h) = self.hw_rt.as_mut() {
            h.abort_slot(slot);
        }
        let trimmed = self.trim_after_oom(q);
        // The dropped command buffer never ran on the GPU: discard any capture recorded into
        // `slot` and clear marker records so the next frame does not read unwritten data.
        if let Some(c) = self.slot_captures.get_mut(slot).and_then(Option::take) {
            unsafe {
                self.device.destroy_buffer(c.buffer, None);
                self.device.free_memory(c.memory, None);
            }
        }
        if let Some(m) = self.markers.as_mut() {
            m.begin_frame(slot);
        }
        if let Some(hud) = self.perf_hud.as_mut() {
            hud.clear_slot_written(slot);
        }
        if recreate_acquire_sem {
            let new_sem = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .context("vkCreateSemaphore (OOM acquire recovery) failed")?;
            let old_sem = std::mem::replace(&mut self.frames[slot].image_available, new_sem);
            unsafe { self.device.destroy_semaphore(old_sem, None) };
        }
        eprintln!(
            "[hamlet-vk] vkQueueSubmit2({where_}) OOM: drained queue, trimmed {} MiB idle VRAM, dropping frame without disabling presentation",
            trimmed >> 20
        );
        // Do not re-submit waiting on `image_available`: AMD's WDDM thunk can leave the
        // binary semaphore wedged after a failed submit. Try signaling `in_flight` (and timeline
        // semaphore if any) via an empty submit; if even that OOMs under WDDM residency pressure,
        // recreate `in_flight` in SIGNALED state and signal the timeline semaphore from the host
        // so the presenter stays alive and retries next frame.
        let in_flight = self.frames[slot].in_flight;
        let tl_only: Vec<vk::SemaphoreSubmitInfo> = tl_signal
            .map(|(sem, serial)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(serial)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .into_iter()
            .collect();
        let empty_submit = [vk::SubmitInfo2::default().signal_semaphore_infos(&tl_only)];
        match unsafe { self.device.queue_submit2(q, &empty_submit, in_flight) } {
            Ok(()) => Ok(()),
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                eprintln!(
                    "[hamlet-vk] vkQueueSubmit2({where_}) empty recovery ALSO returned OOM; recreating signaled fence + host-signaling timeline (presentation stays alive)"
                );
                let new_fence = unsafe {
                    self.device
                        .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
                }
                .context("vkCreateFence (OOM signaled recovery) failed")?;
                unsafe { self.device.destroy_fence(in_flight, None) };
                self.frames[slot].in_flight = new_fence;
                if let Some((sem, serial)) = tl_signal {
                    let info = vk::SemaphoreSignalInfo::default().semaphore(sem).value(serial);
                    if let Err(e) = unsafe { self.device.signal_semaphore(&info) } {
                        eprintln!("[hamlet-vk] vkSignalSemaphore (OOM recovery serial={serial}) failed: {e}");
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
                Ok(())
            }
            Err(e) => Err(e).context("vkQueueSubmit2 empty fence recovery failed"),
        }
    }

    /// Batched `RecordedCmd::CopyBuffer`: packs consecutive non-overlapping GPU-resolved copies
    /// starting at `start_ci` (up to `max_items`) between ONE `ALL_COMMANDS -> COPY` pre-barrier
    /// and ONE `COPY -> ALL_COMMANDS` post-barrier. Any range that is not imported (or overlaps
    /// itself) runs as a CPU `std::ptr::copy` fallback and is counted in `copy_fallbacks`.
    /// Returns `(consumed_cmds, ran_gpu_copy)`.
    fn record_copy_buffer_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        cmds: &[RecordedCmd],
        start_ci: usize,
        max_items: usize,
    ) -> (usize, bool) {
        let resolve_coherent = |pt: Option<&VkPageTable>,
                                mirror: &VramMirrorPool,
                                host_mem: &HostMemoryImporter,
                                addr: u64,
                                rem: u64|
         -> Option<(vk::Buffer, u64, u64)> {
            if let Some(pt) = pt.filter(|p| p.is_sparse()) {
                if let Some((gva, reg_rem)) = pt.host_to_guest_with_remaining(addr) {
                    let span = rem.min(reg_rem);
                    if let Some(hit) = pt.resolve_sparse_guest_prefix(gva, span) {
                        return Some(hit);
                    }
                }
                if let Some(hit) = pt.resolve_sparse_guest_prefix(addr, rem) {
                    return Some(hit);
                }
            }
            if let Some(hit) = mirror.resolve_buffer_prefix(addr, rem) {
                return Some(hit);
            }
            let unmirrored = mirror.unmirrored_prefix_len(addr, rem);
            if unmirrored == 0 {
                return None;
            }
            host_mem.resolve_buffer_prefix(addr, unmirrored)
        };

        let mut batch_chunks: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let mut batch_ranges: Vec<(u64, u64, u64)> = Vec::new();
        let mut batch_bytes = 0u64;
        let mut gpu_items = 0u64;
        let mut consumed = 0usize;

        while consumed < max_items && start_ci + consumed < cmds.len() {
            let RecordedCmd::CopyBuffer { src_host, dst_host, bytes } = cmds[start_ci + consumed] else {
                break;
            };
            if bytes == 0 {
                consumed += 1;
                continue;
            }
            let overlapping = ranges_overlap(src_host, bytes, dst_host, bytes);
            let mut item_chunks: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
            let mut covered = 0u64;
            if !overlapping {
                while covered < bytes {
                    let rem = bytes - covered;
                    let Some((sb, so, sa)) = resolve_coherent(
                        self.page_table.as_ref(),
                        &self.vram_mirror,
                        &self.host_mem,
                        src_host + covered,
                        rem,
                    ) else {
                        break;
                    };
                    let Some((db, doff, da)) = resolve_coherent(
                        self.page_table.as_ref(),
                        &self.vram_mirror,
                        &self.host_mem,
                        dst_host + covered,
                        rem,
                    ) else {
                        break;
                    };
                    let step = sa.min(da);
                    if self.page_table.as_ref().is_some_and(|pt| {
                        pt.is_sparse() && pt.sparse_chunk_ranges_physically_overlap(sb, so, step, db, doff, step)
                    }) {
                        // Intra-command SPARSE_ALIASED physical overlap: fall back to safe
                        // overlapping copy instead of issuing undefined `vkCmdCopyBuffer`.
                        covered = 0;
                        item_chunks.clear();
                        break;
                    }
                    item_chunks.push((sb, so, db, doff, step));
                    covered += step;
                }
            }
            if covered != bytes || item_chunks.is_empty() {
                if batch_chunks.is_empty() {
                    // SAFETY: the frontend checked both ranges against their resources' backing.
                    unsafe { std::ptr::copy(src_host as *const u8, dst_host as *mut u8, bytes as usize) };
                    self.stats.copy_fallbacks += 1;
                    consumed += 1;
                }
                break;
            }
            // Stop the batch before any RAW/WAR/WAW hazard (checked on guest VAs, resolved
            // VkBuffer subranges, and SPARSE_ALIASED physical tiles; RAR is safe and allowed).
            let va_hazard = batch_ranges.iter().any(|&(ps, pd, pb)| {
                ranges_overlap(pd, pb, src_host, bytes)
                    || ranges_overlap(ps, pb, dst_host, bytes)
                    || ranges_overlap(pd, pb, dst_host, bytes)
            });
            let pt_sparse = self.page_table.as_ref().filter(|p| p.is_sparse());
            let buf_hazard = !va_hazard
                && item_chunks.iter().any(|&(sb, so, db, doff, step)| {
                    batch_chunks.iter().any(|&(psb, pso, pdb, pdoff, pstep)| {
                        (pdb == sb && ranges_overlap(pdoff, pstep, so, step))
                            || (psb == db && ranges_overlap(pso, pstep, doff, step))
                            || (pdb == db && ranges_overlap(pdoff, pstep, doff, step))
                            || pt_sparse.is_some_and(|pt| {
                                pt.sparse_chunk_ranges_physically_overlap(pdb, pdoff, pstep, sb, so, step)
                                    || pt.sparse_chunk_ranges_physically_overlap(psb, pso, pstep, db, doff, step)
                                    || pt.sparse_chunk_ranges_physically_overlap(pdb, pdoff, pstep, db, doff, step)
                            })
                    })
                });
            if va_hazard || buf_hazard {
                break;
            }
            batch_ranges.push((src_host, dst_host, bytes));
            batch_chunks.extend(item_chunks);
            batch_bytes += bytes;
            gpu_items += 1;
            consumed += 1;
        }

        if !batch_chunks.is_empty() {
            let d = &self.device;
            let all = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(all)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(all)];
            unsafe {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
                for (sb, so, db, doff, step) in batch_chunks {
                    let region = [vk::BufferCopy { src_offset: so, dst_offset: doff, size: step }];
                    d.cmd_copy_buffer(cmd, sb, db, &region);
                }
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
            }
            self.stats.gpu_copies += gpu_items;
            self.stats.gpu_copy_bytes += batch_bytes;
            self.barrier_stats.copy_buf_batches += 1;
            self.barrier_stats.copy_buf_items += gpu_items;
            return (consumed.max(1), true);
        }
        (consumed.max(1), false)
    }

    /// `RecordedCmd::CopyImage`: GPU-ordered `vkCmdCopyImage` between two presenter-owned target
    /// images, with Sync2 barriers before and after and resting-layout restoration (m6 p3d).
    #[allow(clippy::too_many_arguments)]
    fn record_copy_image(
        &mut self,
        cmd: vk::CommandBuffer,
        src: &RenderTargetDesc,
        dst: &RenderTargetDesc,
        src_offset: [u32; 2],
        dst_offset: [u32; 2],
        extent: [u32; 2],
        src_layer: u16,
        dst_layer: u16,
    ) {
        let (Some(st), Some(dt)) = (self.targets.get(src.key), self.targets.get(dst.key)) else {
            self.stats.image_copy_skipped += 1;
            return;
        };
        let depth_2step = st.is_depth()
            && dt.is_depth()
            && st.format != dt.format
            && depth_aspect_bytes(st.format).is_some()
            && depth_aspect_bytes(st.format) == depth_aspect_bytes(dt.format);
        let format_ok = if st.is_depth() || dt.is_depth() {
            st.is_depth() && dt.is_depth() && ((st.format == dt.format && st.aspect == dt.aspect) || depth_2step)
        } else {
            st.aspect == dt.aspect
                && format_texel_bytes(st.format).is_some()
                && format_texel_bytes(st.format) == format_texel_bytes(dt.format)
        };
        if !st.transfer_src
            || !format_ok
            || src_layer as u32 >= st.layers
            || dst_layer as u32 >= dt.layers
            || src_offset[0] >= st.extent.width
            || src_offset[1] >= st.extent.height
            || dst_offset[0] >= dt.extent.width
            || dst_offset[1] >= dt.extent.height
        {
            self.stats.image_copy_skipped += 1;
            return;
        }
        let w = extent[0].min(st.extent.width - src_offset[0]).min(dt.extent.width - dst_offset[0]);
        let h = extent[1].min(st.extent.height - src_offset[1]).min(dt.extent.height - dst_offset[1]);
        if w == 0 || h == 0 || (src.key == dst.key && src_layer == dst_layer) {
            self.stats.image_copy_skipped += 1;
            return;
        }
        let (src_img, src_aspect, src_rest, src_fmt) = (st.image, st.aspect, st.resting_layout(), st.format);
        let (dst_img, dst_aspect, dst_rest) = (dt.image, dt.aspect, dt.resting_layout());
        if depth_2step {
            let bpp = depth_aspect_bytes(src_fmt).unwrap() as u64;
            let need = w as u64 * h as u64 * bpp;
            let (scratch, _, cap) = self.depth_copy_scratch.get(self.slot).copied().unwrap_or((vk::Buffer::null(), vk::DeviceMemory::null(), 0));
            if scratch == vk::Buffer::null() || cap < need {
                self.stats.image_copy_skipped += 1;
                return;
            }
            let d = &self.device;
            let mut img_pre = Vec::with_capacity(2);
            if let Some(b) = self.targets.get_mut(src.key).unwrap().transition_barrier(vk::ImageLayout::TRANSFER_SRC_OPTIMAL) {
                img_pre.push(b);
            }
            {
                let dt = self.targets.get_mut(dst.key).unwrap();
                if let Some(b) = dt.transition_barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL) {
                    img_pre.push(b);
                } else {
                    img_pre.push(dt.same_layout_barrier());
                }
            }
            let pre = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch)
                .offset(0)
                .size(need)];
            let mid = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch)
                .offset(0)
                .size(need)];
            let src_copy = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: src_layer as u32,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: src_offset[0] as i32, y: src_offset[1] as i32, z: 0 },
                image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
            }];
            let dst_copy = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: dst_layer as u32,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: dst_offset[0] as i32, y: dst_offset[1] as i32, z: 0 },
                image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
            }];
            unsafe {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&img_pre).buffer_memory_barriers(&pre),
                );
                d.cmd_copy_image_to_buffer(cmd, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, scratch, &src_copy);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&mid));
                d.cmd_copy_buffer_to_image(cmd, scratch, dst_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &dst_copy);
            }
            let mut img_post = Vec::with_capacity(2);
            if let Some(b) = self.targets.get_mut(src.key).unwrap().transition_barrier(src_rest) {
                img_post.push(b);
            }
            if let Some(b) = self.targets.get_mut(dst.key).unwrap().transition_barrier(dst_rest) {
                img_post.push(b);
            }
            if !img_post.is_empty() {
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_post)) };
            }
            self.stats.gpu_image_copies += 1;
            return;
        }
        let region = [vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: src_aspect,
                mip_level: 0,
                base_array_layer: src_layer as u32,
                layer_count: 1,
            },
            src_offset: vk::Offset3D { x: src_offset[0] as i32, y: src_offset[1] as i32, z: 0 },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: dst_aspect,
                mip_level: 0,
                base_array_layer: dst_layer as u32,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D { x: dst_offset[0] as i32, y: dst_offset[1] as i32, z: 0 },
            extent: vk::Extent3D { width: w, height: h, depth: 1 },
        }];
        let d = &self.device;
        if src.key != dst.key {
            let mut img_pre = Vec::with_capacity(2);
            if let Some(b) = self.targets.get_mut(src.key).unwrap().transition_barrier(vk::ImageLayout::TRANSFER_SRC_OPTIMAL) {
                img_pre.push(b);
            }
            {
                let dt = self.targets.get_mut(dst.key).unwrap();
                if let Some(b) = dt.transition_barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL) {
                    img_pre.push(b);
                } else {
                    img_pre.push(dt.same_layout_barrier());
                }
            }
            if !img_pre.is_empty() {
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_pre)) };
            }
            unsafe {
                d.cmd_copy_image(
                    cmd,
                    src_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            }
            let mut img_post = Vec::with_capacity(2);
            if let Some(b) = self.targets.get_mut(src.key).unwrap().transition_barrier(src_rest) {
                img_post.push(b);
            }
            if let Some(b) = self.targets.get_mut(dst.key).unwrap().transition_barrier(dst_rest) {
                img_post.push(b);
            }
            if !img_post.is_empty() {
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_post)) };
            }
        } else {
            let t = self.targets.get_mut(src.key).unwrap();
            let b = t.transition_barrier(vk::ImageLayout::GENERAL).unwrap_or_else(|| t.same_layout_barrier());
            unsafe {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&[b]));
                d.cmd_copy_image(cmd, src_img, vk::ImageLayout::GENERAL, dst_img, vk::ImageLayout::GENERAL, &region);
            }
            if src_rest == vk::ImageLayout::GENERAL {
                let t = self.targets.get(src.key).unwrap();
                let (dst_stage, _, dst_access) = layout_sync_masks(vk::ImageLayout::GENERAL, t.has_mesh);
                let post = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(t.image)
                    .subresource_range(t.range())];
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&post)) };
            } else {
                self.targets.get_mut(src.key).unwrap().transition(d, cmd, src_rest);
            }
        }
        self.stats.gpu_image_copies += 1;
    }

    /// Batched `RecordedCmd::CopyImageToBc`: packs consecutive raw-BC-block copies with disjoint
    /// destination `(bc_key, dst_mip, dst_layer)` subresources into the frame's scratch buffer,
    /// reducing `7*N` barriers to `3` narrow barriers (1 batched pre-barrier, 1 scratch mid-barrier,
    /// 1 batched post-barrier). Returns the number of commands consumed (>= 1).
    fn record_copy_image_to_bc_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        cmds: &[RecordedCmd],
        start_ci: usize,
        max_items: usize,
    ) -> usize {
        struct BcCopyItem {
            src_img: vk::Image,
            src_layout: vk::ImageLayout,
            bc_img: vk::Image,
            dst_range: vk::ImageSubresourceRange,
            src_copy: vk::BufferImageCopy,
            dst_copy: vk::BufferImageCopy,
        }

        let (scratch, _, cap) = self
            .depth_copy_scratch
            .get(self.slot)
            .copied()
            .unwrap_or((vk::Buffer::null(), vk::DeviceMemory::null(), 0));
        let mut items: Vec<BcCopyItem> = Vec::new();
        let mut unique_srcs: Vec<(u64, vk::ImageLayout, vk::ImageLayout)> = Vec::new();
        let mut dst_subs: HashSet<(u64, u32, u32)> = HashSet::new();
        let mut used_scratch = 0u64;
        let mut consumed = 0usize;

        while consumed < max_items && start_ci + consumed < cmds.len() {
            let RecordedCmd::CopyImageToBc { src, dst, src_offset, dst_offset, extent, src_layer, dst_mip, dst_layer } =
                &cmds[start_ci + consumed]
            else {
                break;
            };
            let (Some(st), Some(bi)) = (self.targets.get(src.key), self.bc.get(dst.key)) else {
                self.stats.bc_copy_skipped += 1;
                consumed += 1;
                continue;
            };
            let bb = bi.block_bytes;
            if st.is_depth()
                || !st.transfer_src
                || st.aspect != vk::ImageAspectFlags::COLOR
                || format_texel_bytes(st.format) != Some(bb)
                || *src_layer as u32 >= st.layers
                || *dst_mip >= bi.desc.mips
                || *dst_layer >= bi.desc.layers
                || src_offset[0] >= st.extent.width
                || src_offset[1] >= st.extent.height
                || dst_offset[0] % 4 != 0
                || dst_offset[1] % 4 != 0
            {
                self.stats.bc_copy_skipped += 1;
                consumed += 1;
                continue;
            }
            let (mw, mh) = crate::bcimg::mip_dims(bi.desc.width, bi.desc.height, *dst_mip);
            let (bw, bh) = crate::bcimg::mip_blocks(bi.desc.width, bi.desc.height, *dst_mip);
            let (dbx, dby) = (dst_offset[0] / 4, dst_offset[1] / 4);
            if dbx >= bw || dby >= bh {
                self.stats.bc_copy_skipped += 1;
                consumed += 1;
                continue;
            }
            let w = extent[0].min(st.extent.width - src_offset[0]).min(bw - dbx);
            let h = extent[1].min(st.extent.height - src_offset[1]).min(bh - dby);
            let need = w as u64 * h as u64 * bb as u64;
            if w == 0 || h == 0 || scratch == vk::Buffer::null() || cap < need {
                self.stats.bc_copy_skipped += 1;
                consumed += 1;
                continue;
            }
            let off = (used_scratch + 15) & !15;
            if off.saturating_add(need) > cap {
                if items.is_empty() {
                    self.stats.bc_copy_skipped += 1;
                    consumed += 1;
                    continue;
                }
                break;
            }
            let sub_key = (bi.desc.key, *dst_mip, *dst_layer);
            if dst_subs.contains(&sub_key) {
                break;
            }
            let tw = if dbx + w == bw { mw - dbx * 4 } else { w * 4 };
            let th = if dby + h == bh { mh - dby * 4 } else { h * 4 };
            let src_rest = st.resting_layout();
            let src_layout = if src_rest == vk::ImageLayout::GENERAL {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            };
            if !unique_srcs.iter().any(|&(k, _, _)| k == src.key) {
                unique_srcs.push((src.key, src_layout, src_rest));
            }
            dst_subs.insert(sub_key);
            items.push(BcCopyItem {
                src_img: st.image,
                src_layout,
                bc_img: bi.image,
                dst_range: bi.sub_range(*dst_mip, *dst_layer),
                src_copy: vk::BufferImageCopy {
                    buffer_offset: off,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: *src_layer as u32,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: src_offset[0] as i32, y: src_offset[1] as i32, z: 0 },
                    image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                },
                dst_copy: vk::BufferImageCopy {
                    buffer_offset: off,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: *dst_mip,
                        base_array_layer: *dst_layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: (dbx * 4) as i32, y: (dby * 4) as i32, z: 0 },
                    image_extent: vk::Extent3D { width: tw, height: th, depth: 1 },
                },
            });
            used_scratch = off + need;
            consumed += 1;
        }

        if items.is_empty() {
            return consumed.max(1);
        }

        let d = &self.device;
        let sh = shader_stages(self.targets.has_mesh());
        let bc_rest = crate::bcimg::BcImage::resting_layout();

        let mut img_pre = Vec::with_capacity(unique_srcs.len() + items.len());
        for &(skey, src_layout, _) in &unique_srcs {
            let t = self.targets.get_mut(skey).unwrap();
            if let Some(b) = t.transition_barrier(src_layout) {
                img_pre.push(b);
            } else if src_layout == vk::ImageLayout::GENERAL {
                let (src_stage, src_access, _) = layout_sync_masks(vk::ImageLayout::GENERAL, t.has_mesh);
                img_pre.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(t.image)
                        .subresource_range(t.range()),
                );
            }
        }
        for it in &items {
            img_pre.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(sh)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(bc_rest)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(it.bc_img)
                    .subresource_range(it.dst_range),
            );
        }
        let buf_pre = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch)
            .offset(0)
            .size(used_scratch)];
        let buf_mid = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch)
            .offset(0)
            .size(used_scratch)];

        unsafe {
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&img_pre)
                    .buffer_memory_barriers(&buf_pre),
            );
            for it in &items {
                d.cmd_copy_image_to_buffer(cmd, it.src_img, it.src_layout, scratch, &[it.src_copy]);
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&buf_mid));
            for it in &items {
                d.cmd_copy_buffer_to_image(cmd, scratch, it.bc_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[it.dst_copy]);
            }
        }

        let mut img_post = Vec::with_capacity(unique_srcs.len() + items.len());
        for it in &items {
            img_post.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(sh)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(bc_rest)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(it.bc_img)
                    .subresource_range(it.dst_range),
            );
        }
        for &(skey, src_layout, src_rest) in &unique_srcs {
            let t = self.targets.get_mut(skey).unwrap();
            if src_layout == vk::ImageLayout::GENERAL {
                let (dst_stage, _, dst_access) = layout_sync_masks(vk::ImageLayout::GENERAL, t.has_mesh);
                img_post.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst_access)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(t.image)
                        .subresource_range(t.range()),
                );
            } else if let Some(b) = t.transition_barrier(src_rest) {
                img_post.push(b);
            }
        }
        if !img_post.is_empty() {
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_post)) };
        }
        let n = items.len() as u64;
        self.stats.bc_copies += n;
        self.barrier_stats.copy_bc_batches += 1;
        self.barrier_stats.copy_bc_items += n;
        consumed.max(1)
    }

    /// m6 p3m4 `RecordedCmd::CopyBcImage`: whole-mip `vkCmdCopyImage` between GPU-owned BC
    /// images of one format (mip streaming copies of a texture whose texels were GPU-written).
    #[allow(clippy::too_many_arguments)]
    fn record_copy_bc_image(
        &mut self,
        cmd: vk::CommandBuffer,
        src: &crate::frame::BcImageDesc,
        dst: &crate::frame::BcImageDesc,
        src_mip: u32,
        dst_mip: u32,
        src_layer: u32,
        dst_layer: u32,
    ) {
        let (Some(si), Some(di)) = (self.bc.get(src.key), self.bc.get(dst.key)) else {
            self.stats.bc_copy_skipped += 1;
            return;
        };
        if si.format != di.format
            || src_mip >= si.desc.mips
            || dst_mip >= di.desc.mips
            || src_layer >= si.desc.layers
            || dst_layer >= di.desc.layers
            || (src.key == dst.key && src_mip == dst_mip && src_layer == dst_layer)
        {
            self.stats.bc_copy_skipped += 1;
            return;
        }
        let (sw, sh) = crate::bcimg::mip_dims(si.desc.width, si.desc.height, src_mip);
        let (dw, dh) = crate::bcimg::mip_dims(di.desc.width, di.desc.height, dst_mip);
        let (w, h) = (sw.min(dw), sh.min(dh));
        // Extents must be whole blocks or reach the edge of both mips.
        let ok = |v: u32, a: u32, b: u32| v % 4 == 0 || (v == a && v == b);
        if !ok(w, sw, dw) || !ok(h, sh, dh) {
            self.stats.bc_copy_skipped += 1;
            return;
        }
        let (simg, dimg) = (si.image, di.image);
        let sub = |mip, layer| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: layer, layer_count: 1 };
        let region = [vk::ImageCopy {
            src_subresource: sub(src_mip, src_layer),
            src_offset: vk::Offset3D::default(),
            dst_subresource: sub(dst_mip, dst_layer),
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D { width: w, height: h, depth: 1 },
        }];
        let d = self.device.clone();
        self.bc.transition_sub(cmd, src.key, src_mip, src_layer, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, false);
        self.bc.transition_sub(cmd, dst.key, dst_mip, dst_layer, vk::ImageLayout::TRANSFER_DST_OPTIMAL, false);
        unsafe { d.cmd_copy_image(cmd, simg, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dimg, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region) };
        self.bc.transition_sub(cmd, dst.key, dst_mip, dst_layer, vk::ImageLayout::TRANSFER_DST_OPTIMAL, true);
        self.bc.transition_sub(cmd, src.key, src_mip, src_layer, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, true);
        self.stats.bc_to_bc_copies += 1;
    }

    /// `RecordedCmd::SyncDepthStorage` (m6 p3i + p3m6): copy the depth aspect of target `depth`
    /// into its colour storage stand-in (`DEPTH_STORAGE_TAG`) and/or the stencil aspect into its
    /// `R8_UINT` stand-in (`STENCIL_STORAGE_TAG`), or back, through the per-slot scratch buffer
    /// (Vulkan copies between depth/stencil and colour images need a buffer in between).
    fn sync_depth_storage(&mut self, cmd: vk::CommandBuffer, depth: u64, to_storage: bool) {
        let d_skey = depth | crate::frame::DEPTH_STORAGE_TAG;
        let s_skey = depth | crate::frame::STENCIL_STORAGE_TAG;
        let has_d = self.targets.get(d_skey).is_some();
        let has_s = self.targets.get(s_skey).is_some();
        if !has_d && !has_s {
            self.stats.depth_storage_syncs[1] += 1;
            return;
        }
        if has_d {
            self.sync_aspect_storage(cmd, depth, d_skey, vk::ImageAspectFlags::DEPTH, to_storage);
        }
        if has_s {
            self.sync_aspect_storage(cmd, depth, s_skey, vk::ImageAspectFlags::STENCIL, to_storage);
        }
        for k in [depth, d_skey, s_skey] {
            if self.targets.get(k).is_some_and(|t| t.layout == t.resting_layout()) {
                self.deferred_rest.retain(|&dk| dk != k);
            }
        }
    }

    fn sync_aspect_storage(
        &mut self,
        cmd: vk::CommandBuffer,
        depth: u64,
        skey: u64,
        ds_aspect: vk::ImageAspectFlags,
        to_storage: bool,
    ) {
        let (Some(dt), Some(st)) = (self.targets.get(depth), self.targets.get(skey)) else {
            self.stats.depth_storage_syncs[1] += 1;
            return;
        };
        let bpp = if ds_aspect == vk::ImageAspectFlags::STENCIL {
            dt.aspect.contains(vk::ImageAspectFlags::STENCIL).then_some(1u32)
        } else {
            depth_aspect_bytes(dt.format)
        };
        if !dt.is_depth()
            || st.is_depth()
            || bpp.is_none()
            || bpp != format_texel_bytes(st.format)
            || dt.extent.width != st.extent.width
            || dt.extent.height != st.extent.height
            || dt.layout == vk::ImageLayout::UNDEFINED && to_storage
            || st.layout == vk::ImageLayout::UNDEFINED && !to_storage
        {
            self.stats.depth_storage_syncs[1] += 1;
            return;
        }
        let (w, h) = (dt.extent.width, dt.extent.height);
        let bpp = bpp.unwrap() as u64;
        let mips = dt.mips.min(st.mips).max(1);
        let align = 4u64.max(bpp);
        let mut mip_extents: Vec<(u32, u32, u32, u64)> = Vec::with_capacity(mips as usize);
        let mut total_need = 0u64;
        for m in 0..mips {
            let mw = (w >> m).max(1);
            let mh = (h >> m).max(1);
            let off = (total_need + align - 1) & !(align - 1);
            mip_extents.push((m, mw, mh, off));
            total_need = off + mw as u64 * mh as u64 * bpp;
        }
        let mip0_need = w as u64 * h as u64 * bpp;
        let (scratch, _, cap) = self.depth_copy_scratch.get(self.slot).copied().unwrap_or((vk::Buffer::null(), vk::DeviceMemory::null(), 0));
        if scratch == vk::Buffer::null() || cap < mip0_need {
            self.stats.depth_storage_syncs[1] += 1;
            return;
        }
        let (src_key, dst_key) = if to_storage { (depth, skey) } else { (skey, depth) };
        let src_aspect = if to_storage { ds_aspect } else { vk::ImageAspectFlags::COLOR };
        let dst_aspect = if to_storage { vk::ImageAspectFlags::COLOR } else { ds_aspect };
        let d = &self.device;
        let src_rest = self.targets.get(src_key).unwrap().resting_layout();
        let dst_rest = self.targets.get(dst_key).unwrap().resting_layout();
        let src_img = self.targets.get(src_key).unwrap().image;
        let dst_img = self.targets.get(dst_key).unwrap().image;
        // Batch src/dst layout transitions with the scratch pre-barrier into ONE narrow
        // `vkCmdPipelineBarrier2` (no `ALL_COMMANDS` drain).
        let mut img_pre = Vec::with_capacity(2);
        if let Some(b) = self.targets.get_mut(src_key).unwrap().transition_barrier(vk::ImageLayout::TRANSFER_SRC_OPTIMAL) {
            img_pre.push(b);
        }
        {
            let dt = self.targets.get_mut(dst_key).unwrap();
            if let Some(b) = dt.transition_barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL) {
                img_pre.push(b);
            } else {
                img_pre.push(dt.same_layout_barrier());
            }
        }
        let buf_barrier = |src_access: vk::AccessFlags2, dst_access: vk::AccessFlags2, size: u64| {
            [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch)
                .offset(0)
                .size(size)]
        };
        let make_region = |aspect: vk::ImageAspectFlags, m: u32, mw: u32, mh: u32, off: u64| vk::BufferImageCopy {
            buffer_offset: off,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: m, base_array_layer: 0, layer_count: 1 },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: mw, height: mh, depth: 1 },
        };
        if cap >= total_need {
            let pre = buf_barrier(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE, vk::AccessFlags2::TRANSFER_WRITE, total_need);
            let mid = buf_barrier(vk::AccessFlags2::TRANSFER_WRITE, vk::AccessFlags2::TRANSFER_READ, total_need);
            let src_regions: Vec<_> = mip_extents.iter().map(|&(m, mw, mh, off)| make_region(src_aspect, m, mw, mh, off)).collect();
            let dst_regions: Vec<_> = mip_extents.iter().map(|&(m, mw, mh, off)| make_region(dst_aspect, m, mw, mh, off)).collect();
            unsafe {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&img_pre).buffer_memory_barriers(&pre),
                );
                d.cmd_copy_image_to_buffer(cmd, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, scratch, &src_regions);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&mid));
                d.cmd_copy_buffer_to_image(cmd, scratch, dst_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &dst_regions);
            }
            self.barrier_stats.depth_sync_barriers += 2;
        } else {
            if !img_pre.is_empty() {
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_pre)) };
                self.barrier_stats.depth_sync_barriers += 1;
            }
            for &(m, mw, mh, _) in &mip_extents {
                let bytes = mw as u64 * mh as u64 * bpp;
                let pre = buf_barrier(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE, vk::AccessFlags2::TRANSFER_WRITE, bytes);
                let mid = buf_barrier(vk::AccessFlags2::TRANSFER_WRITE, vk::AccessFlags2::TRANSFER_READ, bytes);
                let src_r = [make_region(src_aspect, m, mw, mh, 0)];
                let dst_r = [make_region(dst_aspect, m, mw, mh, 0)];
                unsafe {
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre));
                    d.cmd_copy_image_to_buffer(cmd, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, scratch, &src_r);
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&mid));
                    d.cmd_copy_buffer_to_image(cmd, scratch, dst_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &dst_r);
                }
                self.barrier_stats.depth_sync_barriers += 2;
            }
        }
        let mut img_post = Vec::with_capacity(2);
        if let Some(b) = self.targets.get_mut(src_key).unwrap().transition_barrier(src_rest) {
            img_post.push(b);
        }
        if let Some(b) = self.targets.get_mut(dst_key).unwrap().transition_barrier(dst_rest) {
            img_post.push(b);
        }
        if !img_post.is_empty() {
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_post)) };
            self.barrier_stats.depth_sync_barriers += 1;
        }
        if (to_storage && dst_rest != vk::ImageLayout::GENERAL) || (!to_storage && src_rest != vk::ImageLayout::GENERAL) {
            self.storage_in_general = false;
        }
        self.stats.depth_storage_syncs[0] += 1;
    }

    /// `RecordedCmd::CopyImageToBuffer`: `vkCmdCopyImageToBuffer` from a presenter target into
    /// an imported host buffer (e.g. GPU exposure/luminance readback).
    /// Returns `true` ONLY when the GPU write actually targeted a mirrored `VramMirrorPool` buffer.
    #[allow(clippy::too_many_arguments)]
    fn record_copy_image_to_buffer(
        &mut self,
        cmd: vk::CommandBuffer,
        src: &RenderTargetDesc,
        src_offset: [u32; 2],
        extent: [u32; 2],
        src_layer: u16,
        dst_host: u64,
        dst_bytes: u64,
        row_texels: u32,
    ) -> bool {
        let Some(st) = self.targets.get(src.key) else {
            self.stats.image_copy_skipped += 1;
            return false;
        };
        let bpp = if st.is_depth() {
            depth_aspect_bytes(st.format)
        } else {
            format_texel_bytes(st.format)
        };
        let Some(bpp) = bpp else {
            self.stats.image_copy_skipped += 1;
            return false;
        };
        if !st.transfer_src
            || src_layer as u32 >= st.layers
            || src_offset[0] >= st.extent.width
            || src_offset[1] >= st.extent.height
        {
            self.stats.image_copy_skipped += 1;
            return false;
        }
        let w = extent[0].min(st.extent.width - src_offset[0]);
        let h = extent[1].min(st.extent.height - src_offset[1]);
        if w == 0 || h == 0 || (row_texels != 0 && row_texels < w) {
            self.stats.image_copy_skipped += 1;
            return false;
        }
        let Some((dst_buf, dst_off, wrote_to_mirror)) = self.resolve_gpu_buffer_range_with_mirror_flag(dst_host, dst_bytes) else {
            self.stats.image_copy_skipped += 1;
            return false;
        };
        // VUID-VkBufferImageCopy-bufferOffset-00193 / 00194: multiple of texel size and 4.
        let align = (bpp as u64).max(4);
        if dst_off % align != 0 {
            self.stats.image_copy_skipped += 1;
            return false;
        }
        let (src_img, src_rest) = (st.image, st.resting_layout());
        let copy_aspect = if st.is_depth() { vk::ImageAspectFlags::DEPTH } else { st.aspect };
        let region = [vk::BufferImageCopy {
            buffer_offset: dst_off,
            buffer_row_length: row_texels,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: copy_aspect,
                mip_level: 0,
                base_array_layer: src_layer as u32,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: src_offset[0] as i32, y: src_offset[1] as i32, z: 0 },
            image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
        }];
        let d = &self.device;
        let all = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(all)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(all)];
        self.targets.get_mut(src.key).unwrap().transition(d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            d.cmd_copy_image_to_buffer(cmd, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst_buf, &region);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
        self.targets.get_mut(src.key).unwrap().transition(d, cmd, src_rest);
        self.stats.gpu_image_copies += 1;
        wrote_to_mirror
    }

    fn update_fps_title(&mut self, vk: &VkContext, frame_draws: u64) {
        self.fps_window_frames += 1;
        self.fps_window_draws += frame_draws;
        let elapsed = self.fps_window_start.elapsed().as_secs_f64();
        if elapsed < 0.5 {
            return;
        }
        let fps = self.fps_window_frames as f64 / elapsed;
        let ms = if fps > 0.0 { 1000.0 / fps } else { 0.0 };
        let avg_draws = self.fps_window_draws / self.fps_window_frames.max(1);
        let vvl = vk.validation.error_count() + vk.validation.warning_count();
        let title = format!(
            "Hamlet | {fps:.1} FPS ({ms:.1} ms) | {avg_draws} draws/f | {}x{} | VVL {vvl}",
            self.extent.width, self.extent.height
        );
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            set_window_title_async(self.hwnd, &title);
        }
        #[cfg(not(windows))]
        let _ = title;
        self.fps_window_start = std::time::Instant::now();
        self.fps_window_frames = 0;
        self.fps_window_draws = 0;
    }

    /// How `PresentX` waits for pipeline builds (default: [`crate::compile_pool::default_compile_mode`]).
    pub fn set_pipeline_compile_mode(&mut self, mode: PipelineCompileMode) {
        self.compile_mode = mode;
    }

    pub fn pipeline_compile_mode(&self) -> PipelineCompileMode {
        self.compile_mode
    }

    /// Pipeline builds queued or running.
    pub fn pipelines_in_flight(&self) -> usize {
        self.pool.in_flight()
    }

    /// Bytes of the on-disk pipeline cache this presenter started from (0 = cold).
    pub fn pipeline_cache_loaded_bytes(&self) -> usize {
        self.pool.loaded_bytes
    }

    /// Shader modules the compile pool created (one per distinct SPIR-V module).
    pub fn shader_modules_created(&self) -> u64 {
        self.pool.modules_created()
    }

    /// Shared shader modules destroyed after sitting idle (m6 p3h).
    pub fn shader_modules_destroyed(&self) -> u64 {
        self.pool.modules_destroyed()
    }

    /// Block until every queued pipeline build has finished and been collected.
    pub fn wait_for_pipelines(&mut self) {
        while self.pool.in_flight() > 0 || !self.cache.pending.is_empty() || !self.compute.pending.is_empty() {
            let t = self.cache.pending.values().chain(self.compute.pending.values()).next().copied();
            match t {
                Some(t) => {
                    while !self.pool.wait(t, Some(Instant::now() + Duration::from_millis(50))) {
                        pump_window_messages(self.hwnd);
                    }
                }
                None => {
                    pump_window_messages(self.hwnd);
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            self.collect_pipelines();
        }
    }

    /// Hand every finished build to the cache that queued it.
    fn collect_pipelines(&mut self) {
        for d in self.pool.drain() {
            let d = match self.cache.finish(d) {
                Ok(()) => continue,
                Err(d) => d,
            };
            if let Err(d) = self.compute.finish(d)
                && let Ok(p) = d.result
            {
                unsafe { self.device.destroy_pipeline(p, None) };
            }
        }
    }

    /// Wait for build `ticket` within this frame's budget; `true` once it is collected.
    fn wait_pipeline(&mut self, ticket: u64) -> bool {
        let deadline = match self.wait_left {
            None => None,
            Some(left) if left.is_zero() => return false,
            Some(left) => Some(Instant::now() + left),
        };
        let t = Instant::now();
        let ok = self.pool.wait(ticket, deadline);
        let spent = t.elapsed();
        self.phases.pipeline_wait_us += spent.as_micros() as u64;
        if let Some(l) = self.wait_left.as_mut() {
            *l = l.saturating_sub(spent);
        }
        if ok {
            self.collect_pipelines();
        }
        ok
    }

    /// Wait without a frame-budget cap until `ticket` finishes, promoting it ahead of all
    /// non-urgent queued builds and pumping Win32 window messages every 50 ms so Windows never
    /// marks the window Not Responding during a multi-second compile.
    /// Invariant: the title's window procedure must not re-enter D3D12X/presenter state locks
    /// while a present is recording (same invariant as the top-of-`present_frame` message pump).
    fn wait_pipeline_blocking(&mut self, ticket: u64) -> bool {
        self.pool.bump_urgent(ticket);
        let t = Instant::now();
        let ok = loop {
            if self.pool.wait(ticket, Some(Instant::now() + Duration::from_millis(50))) {
                break true;
            }
            pump_window_messages(self.hwnd);
        };
        let spent = t.elapsed();
        self.phases.pipeline_wait_us += spent.as_micros() as u64;
        if let Some(l) = self.wait_left.as_mut() {
            *l = l.saturating_sub(spent);
        }
        if ok {
            self.collect_pipelines();
        }
        ok
    }

    /// Pipeline layout for compute PSO `pso` (`rt_compiled_layout` for `SPV_KHR_ray_query` shaders,
    /// `compiled_layout` for all others). Returns `None` if an RT shader is requested while HW RT is off.
    fn compute_layout_for(&self, pso: usize) -> Option<vk::PipelineLayout> {
        if self.compute.uses_ray_query(pso) {
            self.hw_rt.as_ref().map(|h| h.rt_compiled_layout)
        } else {
            Some(self.compiled_layout)
        }
    }

    /// Start building the compute pipeline of a registered PSO now instead of at its first
    /// dispatch (m6 p3g). `true` when a build was queued or the pipeline exists.
    pub fn prebuild_compute(&mut self, pso: usize) -> bool {
        let Some(layout) = self.compute_layout_for(pso) else { return false };
        matches!(self.compute.lookup_with(&mut self.pool, layout, pso, true), Ok(Lookup::Ready(_) | Lookup::Pending(_)))
    }

    /// Start building one recorded variant of a registered graphics / mesh PSO now instead of
    /// at its first draw (m6 p3g).
    pub fn prebuild_graphics(&mut self, v: PipelineVariant) -> bool {
        let layout = self.compiled_layout;
        let key = PipelineKey { pso: v.pso, topology: v.topology, rect_list: v.rect_list, force_early_z: false, pass: v.pass };
        matches!(self.cache.lookup_key(&mut self.pool, layout, key, false), Lookup::Ready(_) | Lookup::Pending(_))
    }

    /// The graphics pipeline of a draw: `Err(true)` = still building, `Err(false)` = none.
    /// Before the first 3D frame (`first_3d_frame.is_none()`), startup/bake draws block unless
    /// the caller explicitly configured a zero wait budget (m6 p3m17a); once 3D begins, draws
    /// stay bounded by `wait_left` so heavy NGG mesh builds never stall the frame.
    fn graphics_pipeline(&mut self, pso: usize, topology: u32, caps: (bool, bool), pass: &PassFormats, force_early_z: bool) -> Result<vk::Pipeline, bool> {
        let layout = self.compiled_layout;
        let pre3d_sync = self.first_3d_frame.is_none()
            && !matches!(self.compile_mode, PipelineCompileMode::Async { wait_per_frame } if wait_per_frame.is_zero());
        for attempt in 0..2 {
            match self.cache.lookup(&mut self.pool, layout, pso, topology, caps, pass, force_early_z) {
                Lookup::Ready(p) => return Ok(p),
                Lookup::Unavailable => return Err(false),
                Lookup::Pending(t) => {
                    let waited = if pre3d_sync { self.wait_pipeline_blocking(t) } else { self.wait_pipeline(t) };
                    if attempt == 1 || !waited {
                        return Err(true);
                    }
                }
            }
        }
        Err(true)
    }

    /// The compute pipeline of a dispatch: `Err(None)` = still building, `Err(Some(reason))`
    /// = skipped for `reason` (index into `skipped_dispatches`).
    /// Pre-3D startup/bake dispatches, direct compute dispatches, and ray-query shaders wait via
    /// [`Self::wait_pipeline_blocking`] so persistent GPU state (LUTs, indirect args, culling,
    /// light grids) is never poisoned; during active 3D gameplay, heavy (`>= 150k` words)
    /// non-ray-query indirect material-shading dispatches use the bounded [`Self::wait_pipeline`]
    /// budget so unseen multi-second LLPC builds compile asynchronously instead of freezing.
    fn compute_pipeline(&mut self, pso: usize, is_indirect: bool) -> Result<vk::Pipeline, Option<usize>> {
        let Some(layout) = self.compute_layout_for(pso) else { return Err(Some(2)) };
        let allow_async = compute_dispatch_allows_async(
            self.first_3d_frame.is_some(),
            matches!(self.compile_mode, PipelineCompileMode::Async { .. }),
            async_compute_3d_enabled(),
            is_indirect,
            self.compute.is_heavy(pso),
            self.compute.uses_ray_query(pso),
        );
        for attempt in 0..2 {
            match self.compute.lookup(&mut self.pool, layout, pso) {
                Ok(Lookup::Ready(p)) => return Ok(p),
                Ok(Lookup::Unavailable) => return Err(Some(2)),
                Ok(Lookup::Pending(t)) => {
                    let waited = if allow_async { self.wait_pipeline(t) } else { self.wait_pipeline_blocking(t) };
                    if attempt == 1 || !waited {
                        return Err(None);
                    }
                }
                Err(r) => return Err(Some(r)),
            }
        }
        Err(None)
    }

    /// Record one compiled dispatch (outside any rendering scope). Storage-slot target images
    /// are moved to `GENERAL` for it and back to rest afterwards; global Sync2 barriers order
    /// every earlier write before the dispatch and its writes before every later command.
    /// Returns `false` (and counts the reason) when nothing was dispatched.
    #[allow(clippy::too_many_arguments)]
    fn record_dispatch(
        &mut self,
        cmd: vk::CommandBuffer,
        pso: usize,
        abi: &mut AbiPushConstants,
        page_table_bda: u64,
        size: DispatchSize,
        bound: &mut vk::Pipeline,
        bound_layout: &mut vk::PipelineLayout,
        need_before_barrier: &mut bool,
        non_compute_dirty: &mut bool,
        compute_dirty: &mut bool,
        presanitized: Option<Option<(vk::Buffer, u64, u32)>>,
    ) -> bool {
        let t_dispatch = Instant::now();
        let r = self.record_dispatch_inner(cmd, pso, abi, page_table_bda, size, bound, bound_layout, need_before_barrier, non_compute_dirty, compute_dirty, presanitized);
        self.phases.dispatch_us += t_dispatch.elapsed().as_micros() as u64;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dispatch_inner(
        &mut self,
        cmd: vk::CommandBuffer,
        pso: usize,
        abi: &mut AbiPushConstants,
        page_table_bda: u64,
        size: DispatchSize,
        bound: &mut vk::Pipeline,
        bound_layout: &mut vk::PipelineLayout,
        need_before_barrier: &mut bool,
        non_compute_dirty: &mut bool,
        compute_dirty: &mut bool,
        presanitized: Option<Option<(vk::Buffer, u64, u32)>>,
    ) -> bool {
        if pso == 0 {
            self.stats.skipped_dispatches[0] += 1;
            return false;
        }
        if let DispatchSize::Groups(groups) = size
            && groups.contains(&0)
        {
            self.stats.skipped_dispatches[3] += 1;
            return false;
        }
        // Indirect: the argument range must lie in one imported buffer, 4-byte aligned.
        let indirect = match size {
            DispatchSize::Groups(_) => None,
            DispatchSize::Indirect { args, max_count, stride } => {
                let count = max_count.max(1);
                if count > 1 && (stride < 12 || stride % 4 != 0) {
                    self.stats.indirect_skipped[3] += 1;
                    return false;
                }
                let span = stride as u64 * (count - 1) as u64 + 12;
                match self.resolve_gpu_bda_range(args, span) {
                    Some((buf, off, bda)) if off % 4 == 0 => Some((buf, off, count, stride, bda, args)),
                    _ => {
                        if self.stats.indirect_skipped[0] < 4 {
                            eprintln!("[hamlet-vk] dispatch-indirect arguments 0x{args:x} (+{span}) are not in imported host memory");
                        }
                        self.stats.indirect_skipped[0] += 1;
                        return false;
                    }
                }
            }
        };
        let d = self.device.clone();
        let p = match self.compute_pipeline(pso, indirect.is_some()) {
            Ok(p) => p,
            Err(None) => {
                self.stats.pipeline_miss_dispatches += 1;
                self.phases.pipeline_misses += 1;
                return false;
            }
            Err(Some(reason)) => {
                self.stats.skipped_dispatches[reason.min(3)] += 1;
                return false;
            }
        };
        // Storage targets go to GENERAL once for a run of dispatches (one batched barrier) and
        // back to rest before the next draw ([`Self::rest_storage`]) or at frame end.
        if !self.storage_in_general {
            let keys: Vec<u64> = self.storage_targets.keys().copied().collect();
            self.phases.storage_transitions += self.targets.transition_many(cmd, &keys, Some(vk::ImageLayout::GENERAL));
            self.storage_in_general = true;
        }
        // GPU-written group counts: copied through the sanitizer (out-of-range records zeroed).
        let title_barriers = title_barriers_enabled();
        let need_label = self.markers.is_some()
            || (self.sanitizer.is_some() && indirect.is_some() && presanitized.is_none());
        let pso_lbl = if need_label { self.pso_label(pso) } else { String::new() };
        let mut sanitizer_handled_before = false;
        let indirect = match indirect {
            Some((buf, off, count, stride, bda, args_va)) => match (self.sanitizer.is_some(), presanitized) {
                (true, Some(Some((b, o, st)))) => Some((b, o, count, st)),
                (true, Some(None)) => {
                    self.stats.indirect_skipped[3] += 1;
                    return false;
                }
                (true, None) => {
                    // Per dimension the device limit; in total at most `MAX_INDIRECT_DISPATCH_GROUPS` (m6 p3a3
                    // d9: GPU-written `[0xf20, 0xf21, 0xf22]` passed the per-dimension check and hung the GPU).
                    let limits = crate::sanitize::IndirectLimits { lim: self.max_compute_groups, total: crate::sanitize::MAX_INDIRECT_DISPATCH_GROUPS };
                    let mark = self.mark_start(cmd, || format!("sanitize-dispatch pso={pso_lbl} bda=0x{bda:x} count={count} stride={stride}"));
                    let (slot, layout) = (self.slot, self.compiled_layout);
                    let need_san_before = !title_barriers || *need_before_barrier;
                    let r = self.sanitizer.as_mut().unwrap().record(cmd, layout, abi_push_stages(), slot, bda, args_va, pso_lbl.clone(), count, stride, crate::sanitize::IndirectKind::Dispatch, limits, mark, bound, need_san_before, !title_barriers || *non_compute_dirty);
                    if *bound_layout != self.compiled_layout {
                        *bound_layout = vk::PipelineLayout::null();
                    }
                    self.mark_finish(cmd, mark);
                    if need_san_before {
                        sanitizer_handled_before = true;
                        *need_before_barrier = false;
                        *non_compute_dirty = false;
                    }
                    match r {
                        Some((b, o, st)) => Some((b, o, count, st)),
                        None => {
                            self.stats.indirect_skipped[3] += 1;
                            return false;
                        }
                    }
                }
                (false, _) => Some((buf, off, count, stride)),
            },
            None => None,
        };
        self.phases.dispatches += 1;
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        // An indirect dispatch also reads its group counts (often written by an earlier dispatch).
        let (dst_stage, dst_access) = if indirect.is_some() {
            (vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT, rw | vk::AccessFlags2::INDIRECT_COMMAND_READ)
        } else {
            (vk::PipelineStageFlags2::COMPUTE_SHADER, rw)
        };
        let emit_before = if title_barriers {
            *need_before_barrier
        } else {
            !sanitizer_handled_before
        };
        let (src_stage, src_access) = if title_barriers && !*non_compute_dirty {
            (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_WRITE,
            )
        } else {
            (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE)
        };
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(rw)];
        if abi.page_table_bda == 0 {
            abi.page_table_bda = page_table_bda;
        }
        let is_rt = self.compute.uses_ray_query(pso) && self.hw_rt.is_some();
        let slot = self.slot;
        let (active_layout, tlas_table_bda) = if is_rt {
            let h = self.hw_rt.as_mut().unwrap();
            h.ensure_slot_inited(cmd, slot);
            (h.rt_compiled_layout, h.tlas_table_bda(slot))
        } else {
            (self.compiled_layout, 0)
        };
        if *bound_layout != active_layout {
            if let Some(b) = &self.bindless {
                let bsets = b.sets_for_slot(slot);
                let sets = if is_rt {
                    [self.hw_rt.as_ref().unwrap().set0_for_slot(slot), bsets[1]]
                } else {
                    bsets
                };
                unsafe {
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, active_layout, 0, &sets, &[]);
                }
            }
            *bound_layout = active_layout;
        }
        let max = self.max_compute_groups;
        unsafe {
            if emit_before {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
                *need_before_barrier = false;
                *non_compute_dirty = false;
            }
            if *bound != p {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p);
                *bound = p;
            }
            let mark = self.markers.as_mut().map(|m| {
                let n = m.start(cmd, slot, || match size {
                    DispatchSize::Groups([gx, gy, gz]) => format!("dispatch pso={pso_lbl} groups={gx}x{gy}x{gz} sgprs={:x?}", abi.user_sgprs),
                    DispatchSize::Indirect { args, max_count, .. } => format!("dispatch-indirect pso={pso_lbl} args=0x{args:x} count={max_count} sgprs={:x?}", abi.user_sgprs),
                });
                (n, m.diag_bda(slot))
            });
            if let Some((n, _)) = mark {
                let groups = match size {
                    DispatchSize::Groups(g) => g,
                    DispatchSize::Indirect { max_count, .. } => [max_count, 0, 0],
                };
                self.work_meta[slot].push(WorkMeta { work_n: n, pso_label: pso_lbl, groups, sgprs: abi.user_sgprs });
            }
            let mark = mark.map(|(n, diag)| {
                abi.shader_id = n;
                // `HAMLET_COMPUTE_DIAG=0`: compute work gets no diagnostics buffer (m6 p3f: the
                // out-of-range image counter took billions of contended atomics per frame).
                // `HAMLET_PIXEL_PRINTF` needs the buffer regardless (m6 p3m6b).
                abi.diag_bda = if compute_diag_enabled() || crate::markers::pixel_printf_enabled() { diag } else { 0 };
                n
            });
            let mut dispatch_abi = *abi;
            if is_rt {
                dispatch_abi.arg1_va = tlas_table_bda;
            }
            d.cmd_push_constants(cmd, active_layout, abi_push_stages(), 0, dispatch_abi.as_bytes());
            match (size, indirect) {
                (DispatchSize::Groups([gx, gy, gz]), _) => d.cmd_dispatch(cmd, gx.min(max[0]), gy.min(max[1]), gz.min(max[2])),
                (_, Some((buf, off, count, stride))) => {
                    for i in 0..count as u64 {
                        d.cmd_dispatch_indirect(cmd, buf, off + i * stride as u64);
                    }
                }
                _ => {}
            }
            if let (Some(m), Some(n)) = (self.markers.as_ref(), mark) {
                m.finish(cmd, slot, n);
            }
            if title_barriers {
                *compute_dirty = true;
            } else {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
            }
        }
        self.stats.gpu_dispatches += 1;
        if indirect.is_some() {
            self.stats.indirect_dispatches += 1;
        }
        true
    }

    /// Trace (m6 p3f): read the mesh draw's descriptor table (`s17`, 16-byte V#s at +32..+160)
    /// on the CPU through the alias regions, and the first dwords of each buffer they point to,
    /// with that guest page's page-table entry.
    fn trace_mesh_tables(&self, pso: usize, sgprs: &[u32; 16]) {
        let Some(pt) = self.page_table.as_ref() else { return };
        let g2h = |g: u64| pt.guest_to_host(g);
        let table = sgprs[1] as u64;
        let Some(th) = g2h(table) else {
            eprintln!("[hamlet-vk]   mesh-mem pso=0x{pso:x} table s17=0x{table:x}: not in any alias region");
            return;
        };
        for off in [32u64, 64, 96, 128, 160] {
            let Some(v) = trace_read_u32s(th + off, 4) else { continue };
            let base = v[0] as u64 | ((v[1] as u64 & 0xFFFF) << 32);
            let stride = (v[1] >> 16) & 0x3FFF;
            let page = (base >> 16) as u32;
            let entry = pt.entry(page);
            let null = entry & !7 == pt.null_page_bda();
            let host = g2h(base);
            let data = host.and_then(|h| trace_read_u32s(h, 8));
            let nz = host.and_then(|h| trace_read_u32s(h, 1024)).map(|d| d.iter().filter(|&&x| x != 0).count());
            eprintln!(
                "[hamlet-vk]   mesh-mem pso=0x{pso:x} table+{off}: V#={v:08x?} base=0x{base:x} stride={stride} records={} entry=0x{entry:x}{} host={host:x?} data={data:08x?} nonzero_of_1024={nz:?}",
                v[2],
                if null { " (NULL PAGE)" } else { "" }
            );
        }
    }

    /// One mesh draw inside the open pass (mesh pipeline and dynamic state bound).
    fn record_mesh_draw(&mut self, cmd: vk::CommandBuffer, pso: usize, abi: &mut AbiPushConstants, m: MeshDraw) {
        let Some(mf) = self.mesh_fn.clone() else { return };
        let d = self.device.clone();
        let slot = self.slot;
        let pso_lbl = if self.markers.is_some() { self.pso_label(pso) } else { String::new() };
        let mark = self.markers.as_mut().map(|mk| {
            let n = mk.start(cmd, slot, || match &m {
                MeshDraw::Direct([x, y, z]) => format!("draw-mesh pso={pso_lbl} groups={x}x{y}x{z} sgprs={:x?}", abi.user_sgprs),
                MeshDraw::Indirect { args, count, .. } => format!("draw-mesh-indirect pso={pso_lbl} args=0x{args:x} count={count} sgprs={:x?}", abi.user_sgprs),
            });
            (n, mk.diag_bda(slot))
        });
        let mark = mark.map(|(n, diag)| {
            abi.shader_id = n;
            // Bit 0 asks the mesh program for its diagnostics report (m6 p3f).
            abi.diag_bda = if diag != 0 && mesh_diag_enabled() { diag | 1 } else { diag };
            n
        });
        if matches!(m, MeshDraw::Direct(_)) {
            self.stats.mesh_direct_draws += 1;
        }
        unsafe {
            d.cmd_push_constants(cmd, self.compiled_layout, abi_push_stages(), 0, abi.as_bytes());
            match m {
                MeshDraw::Direct([x, y, z]) => mf.cmd_draw_mesh_tasks(cmd, x, y, z),
                MeshDraw::Indirect { src: (buf, off, stride), count, count_buf: None, .. } => {
                    mf.cmd_draw_mesh_tasks_indirect(cmd, buf, off, count, stride)
                }
                MeshDraw::Indirect { src: (buf, off, stride), count, count_buf: Some((cb, co)), .. } => {
                    mf.cmd_draw_mesh_tasks_indirect_count(cmd, buf, off, cb, co, count, stride)
                }
            }
        }
        if let (Some(mk), Some(n)) = (self.markers.as_ref(), mark) {
            mk.finish(cmd, slot, n);
        }
        // The flag must not leak into the next (non-mesh) work's push constants.
        abi.diag_bda &= !7;
        self.stats.mesh_draws += 1;
        self.stats.gpu_draws += 1;
        self.stats.compiled_draws += 1;
    }

    /// Pre-sanitize every `DrawIndirect` and `DrawMeshTasksIndirect` in the contiguous graphics
    /// run starting at `start_ci` (stopping at the first compute/copy/barrier/pass-change/remap/
    /// resolve command) in ONE batched compute pass outside `vkCmdBeginRendering`. Eliminates
    /// thousands of per-draw render-pass breaks and full-GPU pipeline drains per frame while
    /// preserving full argument sanitization.
    #[allow(clippy::too_many_arguments)]
    fn pre_sanitize_graphics_run(
        &mut self,
        cmd: vk::CommandBuffer,
        cmds: &[RecordedCmd],
        start_ci: usize,
        mut scan_pso: usize,
        mut scan_ib: Option<(u64, u32, u32)>,
        cur_bound: Option<&(Vec<RenderTargetDesc>, Option<RenderTargetDesc>)>,
        cur_bound_empty: bool,
        bound_compute: &mut vk::Pipeline,
        need_compute_barrier: &mut bool,
        non_compute_dirty: &mut bool,
        presanitized: &mut HashMap<usize, SanitizedSlot>,
    ) {
        if self.sanitizer.is_none() {
            indirect_read_barrier(&self.device, cmd);
            return;
        }
        let batch_allowed = presanitize_batch_enabled();
        let mut batch_open = false;
        let mut batch_mark: Option<u32> = None;
        let layout = self.compiled_layout;
        let slot = self.slot;
        let has_mdi = self.has_multi_draw_indirect;
        let has_mesh = self.mesh_fn.is_some();
        let mesh_limits = self.mesh_limits;
        for (offset, sc) in cmds[start_ci..].iter().enumerate() {
            if !batch_allowed && offset > 0 {
                break;
            }
            let idx = start_ci + offset;
            match sc {
                RecordedCmd::SetPipelineState(p) => scan_pso = *p,
                RecordedCmd::SetIndexBuffer { buffer_location, size_in_bytes, format } => {
                    scan_ib = (*buffer_location != 0).then_some((*buffer_location, *size_in_bytes, *format));
                }
                RecordedCmd::SetRenderTargets { colors, depth } => {
                    let same = if !colors.is_empty() || depth.is_some() {
                        !cur_bound_empty
                            && cur_bound.is_some_and(|(bc, bd)| bc == colors && bd == depth)
                    } else {
                        cur_bound_empty && cur_bound.is_none()
                    };
                    if !same {
                        break;
                    }
                }
                RecordedCmd::DrawIndirect { args, max_count, stride, indexed, .. } => {
                    let cmd_bytes: u32 = if *indexed { 20 } else { 16 };
                    let count = if has_mdi { (*max_count).max(1) } else { 1 };
                    let eff_stride = if count > 1 { *stride } else { (*stride).max(cmd_bytes) };
                    let span = eff_stride as u64 * (count - 1) as u64 + cmd_bytes as u64;
                    let resolved = self.resolve_gpu_bda_range(*args, span).filter(|(_, o, _)| o % 4 == 0);
                    let res = if let Some((_, _, bda)) = resolved {
                        if !batch_open {
                            batch_mark = self.mark_start(cmd, || format!("sanitize-graphics-batch ci={start_ci}"));
                            self.sanitizer.as_mut().unwrap().begin_batch(
                                cmd,
                                slot,
                                *need_compute_barrier,
                                *non_compute_dirty,
                            );
                            batch_open = true;
                            *need_compute_barrier = false;
                            *non_compute_dirty = false;
                        }
                        let total = match (*indexed, scan_ib) {
                            (true, Some((_, size, fmt))) => vk_index_type(fmt).map_or(u32::MAX, |(_, b)| (size as u64 / b) as u32),
                            _ => u32::MAX,
                        };
                        let kind = if *indexed { crate::sanitize::IndirectKind::DrawIndexed } else { crate::sanitize::IndirectKind::Draw };
                        let limits = crate::sanitize::IndirectLimits { lim: [1 << 26, 1 << 20, crate::sanitize::MAX_INDIRECT_DRAW_VERTICES], total };
                        let pso_lbl = self.pso_label(scan_pso);
                        let r = self.sanitizer.as_mut().unwrap().record_in_batch(
                            cmd,
                            layout,
                            abi_push_stages(),
                            slot,
                            bda,
                            *args,
                            pso_lbl,
                            count,
                            eff_stride,
                            kind,
                            limits,
                            None,
                            bound_compute,
                        );
                        match r {
                            Some((b, o, st)) => SanitizedSlot::Ready(b, o, st),
                            None => SanitizedSlot::RingFull,
                        }
                    } else {
                        SanitizedSlot::Unresolved
                    };
                    presanitized.insert(idx, res);
                }
                RecordedCmd::DrawMeshTasksIndirect { args, max_count, stride, .. } => {
                    if !has_mesh {
                        continue;
                    }
                    let count = (*max_count).max(1);
                    let span = *stride as u64 * (count - 1) as u64 + 12;
                    let resolved = self.resolve_gpu_bda_range(*args, span).filter(|(_, o, _)| o % 4 == 0);
                    let res = if let Some((_, _, bda)) = resolved {
                        if !batch_open {
                            batch_mark = self.mark_start(cmd, || format!("sanitize-graphics-batch ci={start_ci}"));
                            self.sanitizer.as_mut().unwrap().begin_batch(
                                cmd,
                                slot,
                                *need_compute_barrier,
                                *non_compute_dirty,
                            );
                            batch_open = true;
                            *need_compute_barrier = false;
                            *non_compute_dirty = false;
                        }
                        let pso_lbl = self.pso_label(scan_pso);
                        let r = self.sanitizer.as_mut().unwrap().record_in_batch(
                            cmd,
                            layout,
                            abi_push_stages(),
                            slot,
                            bda,
                            *args,
                            pso_lbl,
                            count,
                            *stride,
                            crate::sanitize::IndirectKind::Mesh,
                            mesh_limits,
                            None,
                            bound_compute,
                        );
                        match r {
                            Some((b, o, st)) => SanitizedSlot::Ready(b, o, st),
                            None => SanitizedSlot::RingFull,
                        }
                    } else {
                        SanitizedSlot::Unresolved
                    };
                    presanitized.insert(idx, res);
                }
                c if graphics_run_breaks(c) => break,
                _ => {}
            }
        }
        if batch_open {
            self.sanitizer.as_mut().unwrap().end_batch(cmd, layout, abi_push_stages(), slot, bound_compute);
            self.mark_finish(cmd, batch_mark);
        } else {
            indirect_read_barrier(&self.device, cmd);
        }
    }

    /// Pre-sanitize every `DispatchIndirect` in the upcoming barrier-free compute run in one
    /// batch (at most ONE before-barrier — narrow `COMPUTE -> COMPUTE` when `!non_compute_dirty`,
    /// else `ALL_COMMANDS -> COMPUTE`, or none if neither dirty flag is set — and ONE
    /// `COMPUTE -> DRAW_INDIRECT | COMPUTE` after-barrier), so consecutive indirect dispatches
    /// execute concurrently across all CUs instead of draining the GPU on every call.
    #[allow(clippy::too_many_arguments)]
    fn pre_sanitize_dispatch_run(
        &mut self,
        cmd: vk::CommandBuffer,
        cmds: &[RecordedCmd],
        start_ci: usize,
        mut scan_cpso: usize,
        bound_compute: &mut vk::Pipeline,
        need_compute_barrier: &mut bool,
        non_compute_dirty: &mut bool,
        presanitized: &mut HashMap<usize, Option<(vk::Buffer, u64, u32)>>,
    ) {
        if self.sanitizer.is_none() {
            return;
        }
        let mut batch_open = false;
        let mut batch_mark: Option<u32> = None;
        let layout = self.compiled_layout;
        let slot = self.slot;
        let limits = crate::sanitize::IndirectLimits {
            lim: self.max_compute_groups,
            total: crate::sanitize::MAX_INDIRECT_DISPATCH_GROUPS,
        };
        for (offset, sc) in cmds[start_ci..].iter().enumerate() {
            let idx = start_ci + offset;
            match sc {
                RecordedCmd::SetComputePipelineState(p) => scan_cpso = *p,
                RecordedCmd::DispatchIndirect { args, max_count, stride } => {
                    let count = (*max_count).max(1);
                    if scan_cpso == 0 || (count > 1 && (*stride < 12 || *stride % 4 != 0)) {
                        presanitized.insert(idx, None);
                        continue;
                    }
                    let span = *stride as u64 * (count - 1) as u64 + 12;
                    let Some((_, _, bda)) = self.resolve_gpu_bda_range(*args, span).filter(|(_, o, _)| o % 4 == 0) else {
                        presanitized.insert(idx, None);
                        continue;
                    };
                    if !batch_open {
                        batch_mark = self.mark_start(cmd, || format!("sanitize-dispatch-batch ci={start_ci}"));
                        self.sanitizer.as_mut().unwrap().begin_batch(
                            cmd,
                            slot,
                            *need_compute_barrier,
                            *non_compute_dirty,
                        );
                        batch_open = true;
                        *need_compute_barrier = false;
                        *non_compute_dirty = false;
                    }
                    let pso_lbl = self.pso_label(scan_cpso);
                    let r = self.sanitizer.as_mut().unwrap().record_in_batch(
                        cmd,
                        layout,
                        abi_push_stages(),
                        slot,
                        bda,
                        *args,
                        pso_lbl,
                        count,
                        *stride,
                        crate::sanitize::IndirectKind::Dispatch,
                        limits,
                        None,
                        bound_compute,
                    );
                    presanitized.insert(idx, r);
                }
                RecordedCmd::GpuBarrier
                | RecordedCmd::ComputeBarrier
                | RecordedCmd::DrawInstanced { .. }
                | RecordedCmd::DrawIndexedInstanced { .. }
                | RecordedCmd::DrawIndirect { .. }
                | RecordedCmd::DrawMeshTasks { .. }
                | RecordedCmd::DrawMeshTasksIndirect { .. }
                | RecordedCmd::CopyBuffer { .. }
                | RecordedCmd::CopyImage { .. }
                | RecordedCmd::CopyImageToBuffer { .. }
                | RecordedCmd::CopyImageToBc { .. }
                | RecordedCmd::CopyBcImage { .. }
                | RecordedCmd::ClearTarget { .. }
                | RecordedCmd::ClearDepthStencil { .. }
                | RecordedCmd::ClearRenderTarget { .. }
                | RecordedCmd::SyncDepthStorage { .. }
                | RecordedCmd::RemapGuestPages { .. }
                | RecordedCmd::UpdatePageTableEntries(_)
                | RecordedCmd::RefitBlasBatch(_)
                | RecordedCmd::RefitTlasBatch(_)
                | RecordedCmd::HwRtCopyBlas { .. }
                | RecordedCmd::HwRtBuildTlas(_)
                | RecordedCmd::ResolveQueryData { query_type: 0 | 1, .. } => break,
                _ => {}
            }
        }
        if batch_open {
            self.sanitizer.as_mut().unwrap().end_batch_dispatch(cmd, layout, abi_push_stages(), slot, bound_compute);
            self.mark_finish(cmd, batch_mark);
        }
    }

    /// One `ExecuteIndirect` draw inside the open pass (pipeline and dynamic state bound):
    /// `vkCmdDraw[Indexed]Indirect[Count]` straight from the title's argument buffer. The user
    /// SGPRs carry base vertex 0 (`s2`); the command's `firstVertex` / `vertexOffset` reach the
    /// compiled vertex shader through `VertexIndex`, so its fetch index is the same as on the
    /// console.
    #[allow(clippy::too_many_arguments)]
    fn record_draw_indirect(
        &mut self,
        cmd: vk::CommandBuffer,
        pso: usize,
        abi: &mut AbiPushConstants,
        index_buffer: Option<(u64, u32, u32)>,
        args: u64,
        max_count: u32,
        stride: u32,
        indexed: bool,
        count_args: u64,
        sanitized: Option<(vk::Buffer, u64, u32)>,
    ) {
        let d = self.device.clone();
        let cmd_bytes: u64 = if indexed { 20 } else { 16 };
        let count = if self.has_multi_draw_indirect { max_count.max(1) } else { 1 };
        if count > 1 && ((stride as u64) < cmd_bytes || stride % 4 != 0) {
            self.stats.indirect_skipped[3] += 1;
            return;
        }
        let span = stride as u64 * (count - 1) as u64 + cmd_bytes;
        let resolved = match sanitized {
            Some((b, o, st)) => Some((b, o, st)),
            None => self.resolve_gpu_buffer_range(args, span).filter(|(_, o)| o % 4 == 0).map(|(b, o)| (b, o, stride)),
        };
        let Some((buf, off, stride)) = resolved else {
            if self.stats.indirect_skipped[0] < 4 {
                eprintln!("[hamlet-vk] draw-indirect arguments 0x{args:x} (+{span}) are not in imported host memory");
            }
            self.stats.indirect_skipped[0] += 1;
            return;
        };
        let count_buf = if count_args == 0 {
            None
        } else {
            match self.resolve_gpu_buffer_range(count_args, 4).filter(|(_, o)| o % 4 == 0) {
                Some(b) if self.has_draw_indirect_count => Some(b),
                _ => {
                    self.stats.indirect_skipped[1] += 1;
                    return;
                }
            }
        };
        let ib = if indexed {
            let resolved = index_buffer.and_then(|(addr, size, fmt)| {
                let (ty, bytes) = vk_index_type(fmt)?;
                let (b, o) = self.resolve_gpu_buffer_range(addr, size as u64)?;
                (o % bytes == 0).then_some((b, o, ty))
            });
            match resolved {
                Some(r) => Some(r),
                None => {
                    self.stats.indirect_skipped[2] += 1;
                    return;
                }
            }
        } else {
            None
        };
        let slot = self.slot;
        let mark = self.markers.as_mut().map(|m| {
            let n = m.start(cmd, slot, || format!("draw-indirect pso=0x{pso:x} indexed={indexed} args=0x{args:x} count={count} sgprs={:x?}", abi.user_sgprs));
            (n, m.diag_bda(slot))
        });
        let mark = mark.map(|(n, diag)| {
            abi.shader_id = n;
            abi.diag_bda = diag;
            n
        });
        unsafe {
            d.cmd_push_constants(cmd, self.compiled_layout, abi_push_stages(), 0, abi.as_bytes());
            if let Some((b, o, ty)) = ib {
                d.cmd_bind_index_buffer(cmd, b, o, ty);
            }
            match (indexed, count_buf) {
                (false, None) => d.cmd_draw_indirect(cmd, buf, off, count, stride),
                (true, None) => d.cmd_draw_indexed_indirect(cmd, buf, off, count, stride),
                (false, Some((cb, co))) => d.cmd_draw_indirect_count(cmd, buf, off, cb, co, count, stride),
                (true, Some((cb, co))) => d.cmd_draw_indexed_indirect_count(cmd, buf, off, cb, co, count, stride),
            }
        }
        if let (Some(m), Some(n)) = (self.markers.as_ref(), mark) {
            m.finish(cmd, slot, n);
        }
        self.stats.indirect_draws += 1;
        self.stats.gpu_draws += 1;
        self.stats.compiled_draws += 1;
        if self.cache.is_vs_only(pso) {
            self.stats.vs_only_draws += 1;
        }
    }

    /// GPU marker around presenter-internal work (sanitizer passes, uploads, remaps, clears),
    /// so a device loss inside it is attributed (m6 p3b: b1 lost the device before the first
    /// marked draw of a frame). `None` without `HAMLET_GPU_MARKERS=1`.
    fn mark_start(&mut self, cmd: vk::CommandBuffer, desc: impl FnOnce() -> String) -> Option<u32> {
        let slot = self.slot;
        self.markers.as_mut().map(|m| m.start(cmd, slot, desc))
    }

    fn mark_finish(&self, cmd: vk::CommandBuffer, n: Option<u32>) {
        if let (Some(m), Some(n)) = (self.markers.as_ref(), n) {
            m.finish(cmd, self.slot, n);
        }
    }

    /// Storage targets left in `GENERAL` by dispatches go back to rest (one batched barrier),
    /// before a draw may sample them. Only called outside a rendering scope.
    fn rest_storage(&mut self, cmd: vk::CommandBuffer) {
        if std::mem::take(&mut self.storage_in_general) {
            let keys: Vec<u64> = self.storage_targets.keys().copied().collect();
            self.phases.storage_transitions += self.targets.transition_many(cmd, &keys, None);
        }
    }

    /// Flush any attachments whose post-pass rest transition was deferred by [`Self::end_pass`]
    /// in a single batched narrow `vkCmdPipelineBarrier2`. O(1) no-op when empty.
    fn flush_deferred_rest(&mut self, cmd: vk::CommandBuffer) {
        if self.deferred_rest.is_empty() {
            return;
        }
        let keys = std::mem::take(&mut self.deferred_rest);
        let n = self.targets.transition_many(cmd, &keys, None);
        if n > 0 {
            self.barrier_stats.pass_transitions_batched += 1;
            self.barrier_stats.pass_transitions_deferred_rested += n;
        }
    }

    /// Close the open pass (if any). Target passes defer their post-pass rest transitions into
    /// `self.deferred_rest` so [`Self::begin_targets`] can merge outgoing & incoming transitions
    /// into ONE narrow barrier (and keep rebound attachments in attachment-optimal layout without
    /// decompressing DCC/HTILE).
    fn end_pass(&mut self, cmd: vk::CommandBuffer, active: &mut Active) {
        if *active != Active::None {
            self.end_active_occlusion_query(cmd);
        }
        match std::mem::replace(active, Active::None) {
            Active::None => {}
            Active::Swapchain => unsafe { self.device.cmd_end_rendering(cmd) },
            Active::Targets { colors, depth } => {
                unsafe { self.device.cmd_end_rendering(cmd) };
                for &k in colors.iter().chain(depth.iter()) {
                    if k != 0 && !self.deferred_rest.contains(&k) {
                        self.deferred_rest.push(k);
                    }
                }
            }
            Active::Attachmentless(_) => unsafe {
                self.device.cmd_end_rendering(cmd);
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
            },
        }
    }

    /// Open a pass on the bound targets; `None` if any image is missing.
    /// Merges outgoing `deferred_rest` transitions and incoming attachment transitions into a
    /// single narrow `vkCmdPipelineBarrier2`, keeping rebound attachments in attachment-optimal
    /// layout with a SyncVal-safe same-layout attachment barrier.
    fn begin_targets(
        &mut self,
        cmd: vk::CommandBuffer,
        colors: &[RenderTargetDesc],
        depth: Option<&RenderTargetDesc>,
    ) -> Option<(Active, vk::Extent2D, PassFormats)> {
        let mut extent: Option<vk::Extent2D> = None;
        let mut fit = |e: vk::Extent2D| {
            extent = Some(match extent {
                Some(x) => vk::Extent2D { width: x.width.min(e.width), height: x.height.min(e.height) },
                None => e,
            })
        };
        let mut next_keys: Vec<u64> = Vec::with_capacity(colors.len() + usize::from(depth.is_some()));
        for c in colors {
            if c.key == 0 {
                continue;
            }
            let t = self.targets.get(c.key).filter(|t| !t.is_depth())?;
            fit(t.extent);
            if !next_keys.contains(&c.key) {
                next_keys.push(c.key);
            }
        }
        if let Some(dd) = depth {
            let t = self.targets.get(dd.key).filter(|t| t.is_depth())?;
            fit(t.extent);
            if !next_keys.contains(&dd.key) {
                next_keys.push(dd.key);
            }
        }
        let extent = extent?;

        let prev = std::mem::take(&mut self.deferred_rest);
        let mut barriers: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::with_capacity(prev.len() + next_keys.len());
        let mut handled_next: Vec<u64> = Vec::with_capacity(next_keys.len());
        for k in prev {
            let Some(t) = self.targets.get_mut(k) else { continue };
            if next_keys.contains(&k) {
                handled_next.push(k);
                let want = if t.is_depth() {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                };
                if t.layout == want {
                    barriers.push(t.same_layout_barrier());
                    self.barrier_stats.pass_transitions_deferred_rebound += 1;
                } else if let Some(b) = t.transition_barrier(want) {
                    barriers.push(b);
                }
            } else {
                let rest = t.resting_layout();
                if let Some(b) = t.transition_barrier(rest) {
                    barriers.push(b);
                    self.barrier_stats.pass_transitions_deferred_rested += 1;
                }
            }
        }
        for c in colors {
            if c.key == 0 || handled_next.contains(&c.key) {
                continue;
            }
            handled_next.push(c.key);
            let t = self.targets.get_mut(c.key).unwrap();
            let b = t
                .transition_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .unwrap_or_else(|| t.same_layout_barrier());
            barriers.push(b);
        }
        if let Some(dd) = depth
            && !handled_next.contains(&dd.key)
        {
            handled_next.push(dd.key);
            let t = self.targets.get_mut(dd.key).unwrap();
            let b = t
                .transition_barrier(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .unwrap_or_else(|| t.same_layout_barrier());
            barriers.push(b);
        }
        if !barriers.is_empty() {
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
            }
            self.barrier_stats.pass_transitions_batched += 1;
        }

        let mut color_infos = Vec::with_capacity(colors.len());
        let mut formats = Vec::with_capacity(colors.len());
        for c in colors {
            if c.key == 0 {
                formats.push(vk::Format::UNDEFINED);
                color_infos.push(vk::RenderingAttachmentInfo::default());
                continue;
            }
            let t = self.targets.get(c.key).unwrap();
            formats.push(t.format);
            color_infos.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(t.slice_view(c.slice))
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        let mut depth_info = None;
        let mut depth_format = vk::Format::UNDEFINED;
        if let Some(dd) = depth {
            let t = self.targets.get(dd.key).unwrap();
            depth_format = t.format;
            depth_info = Some(
                vk::RenderingAttachmentInfo::default()
                    .image_view(t.slice_view(dd.slice))
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
        let mut rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color_infos);
        let stencil_info = depth_info.filter(|_| pipeline::has_stencil(depth_format));
        if let Some(di) = depth_info.as_ref() {
            rendering = rendering.depth_attachment(di);
        }
        if let Some(si) = stencil_info.as_ref() {
            rendering = rendering.stencil_attachment(si);
        }
        unsafe { self.device.cmd_begin_rendering(cmd, &rendering) };
        let active = Active::Targets { colors: colors.iter().map(|c| c.key).collect(), depth: depth.map(|d| d.key) };
        Some((active, extent, PassFormats { colors: formats, depth: depth_format }))
    }

    /// Open the swapchain pass: cleared the first time in a frame, loaded afterwards.
    fn begin_swapchain(&self, cmd: vk::CommandBuffer, image: vk::Image, view: vk::ImageView, layout: &mut vk::ImageLayout, clear: [f32; 4]) {
        let first = *layout == vk::ImageLayout::UNDEFINED;
        if first {
            swapchain_barrier(&self.device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            *layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        }
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(if first { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: clear } })];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.extent };
        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachments);
        unsafe { self.device.cmd_begin_rendering(cmd, &rendering) };
    }

    /// Record `frame` into `cmd`. `swap` is the acquired swapchain image and view; `None` for
    /// a flush-submit ([`Self::submit_offscreen`]): draws that would go to the swapchain are
    /// dropped and nothing is presented.
    fn trace_frame_cmds(&self, frame: &RecordedFrame, present: Option<(RenderTargetDesc, [i32; 4])>) {
        let pkey = present.map(|(t, _)| t.key).unwrap_or(0);
        let mut interesting: HashSet<u64> = HashSet::new();
        if pkey != 0 {
            interesting.insert(pkey);
        }
        for c in &frame.cmds {
            if let RecordedCmd::CopyImage { src, dst, .. } = c {
                interesting.insert(src.key);
                interesting.insert(dst.key);
            }
        }
        eprintln!(
            "[hamlet-vk] trace-frame f={} cmds={} present={:?}",
            frame.index,
            frame.cmds.len(),
            present.map(|(t, r)| format!("key=0x{:x} {}x{} fmt={} rect={r:?}", t.key, t.width, t.height, t.dxgi_format))
        );
        let mut cur_pso = 0usize;
        let mut cur_cpso = 0usize;
        let mut cur_rt: Vec<RenderTargetDesc> = Vec::new();
        let mut cur_ds: Option<RenderTargetDesc> = None;
        let mut pass_draws = 0u32;
        let mut pass_psos: Vec<usize> = Vec::new();
        // Per pass (m6 p3e): [direct draws, their vertices x instances, mesh dispatches, their
        // groups, indirect draws, their vertices x instances, indirect mesh draws, their groups,
        // indirect commands whose host arguments could not be read]. Indirect values are the
        // host memory at record time (the GPU may still overwrite them this frame).
        let mut kinds = [0u64; 9];
        let flush_pass = |rt: &[RenderTargetDesc], ds: Option<RenderTargetDesc>, draws: u32, psos: &[usize], k: &[u64; 9]| {
            if draws == 0 {
                return;
            }
            // Depth-only passes (prepass, shadow cascades) count too (m6 p3e).
            let hit = rt.iter().any(|t| interesting.contains(&t.key) || (t.width >= 1920 && t.height >= 1080))
                || ds.is_some_and(|t| t.width >= 1024);
            if hit {
                let ready = psos.iter().filter(|p| self.cache.is_ready_any(**p)).count();
                let rts: Vec<String> = rt
                    .iter()
                    .map(|t| format!("0x{:x}({}x{} f={})", t.key, t.width, t.height, t.dxgi_format))
                    .collect();
                let dss = ds.map(|t| format!("0x{:x}({}x{} f={})", t.key, t.width, t.height, t.dxgi_format));
                let pstr: Vec<String> = psos
                    .iter()
                    .take(8)
                    .map(|p| format!("0x{p:x}({})", if self.cache.is_ready_any(*p) { "R" } else { "M" }))
                    .collect();
                eprintln!(
                    "[hamlet-vk]   rt-pass draws={draws} psos_ready={ready}/{} kinds=[direct {}/{} mesh {}/{} ind {}/{} mesh_ind {}/{} unread {}] colors=[{}] depth={dss:?} psos=[{}]",
                    psos.len(),
                    k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8],
                    rts.join(", "),
                    pstr.join(", ")
                );
            }
        };
        let mut disp_total = 0u32;
        let mut disp_miss = 0u32;
        let mut disp_miss_list: Vec<String> = Vec::new();
        for c in &frame.cmds {
            match c {
                RecordedCmd::SetPipelineState(p) => cur_pso = *p,
                RecordedCmd::SetComputePipelineState(p) => cur_cpso = *p,
                RecordedCmd::SetRenderTargets { colors, depth } => {
                    flush_pass(&cur_rt, cur_ds, pass_draws, &pass_psos, &kinds);
                    pass_draws = 0;
                    pass_psos.clear();
                    kinds = [0; 9];
                    cur_rt = colors.clone();
                    cur_ds = *depth;
                }
                RecordedCmd::ClearTarget { target, rgba_bits, .. } => {
                    flush_pass(&cur_rt, cur_ds, pass_draws, &pass_psos, &kinds);
                    pass_draws = 0;
                    pass_psos.clear();
                    kinds = [0; 9];
                    if interesting.contains(&target.key) || (target.width >= 1920 && target.height >= 1080) {
                        eprintln!(
                            "[hamlet-vk]   clear-rt key=0x{:x} {}x{} f={} bits=[{:#x},{:#x},{:#x},{:#x}]",
                            target.key, target.width, target.height, target.dxgi_format,
                            rgba_bits[0], rgba_bits[1], rgba_bits[2], rgba_bits[3]
                        );
                    }
                }
                RecordedCmd::CopyImage { src, dst, extent, src_layer, dst_layer, .. } => {
                    flush_pass(&cur_rt, cur_ds, pass_draws, &pass_psos, &kinds);
                    pass_draws = 0;
                    pass_psos.clear();
                    kinds = [0; 9];
                    eprintln!(
                        "[hamlet-vk]   copy-img src=0x{:x}({}x{} f={} d={} l={}) -> dst=0x{:x}({}x{} f={} d={} l={}) ext={}x{} to_present={}",
                        src.key, src.width, src.height, src.dxgi_format, src.is_depth, src_layer,
                        dst.key, dst.width, dst.height, dst.dxgi_format, dst.is_depth, dst_layer,
                        extent[0], extent[1], dst.key == pkey
                    );
                }
                RecordedCmd::DrawInstanced { .. }
                | RecordedCmd::DrawIndexedInstanced { .. }
                | RecordedCmd::DrawIndirect { .. }
                | RecordedCmd::DrawMeshTasks { .. }
                | RecordedCmd::DrawMeshTasksIndirect { .. } => {
                    pass_draws += 1;
                    if !pass_psos.contains(&cur_pso) {
                        pass_psos.push(cur_pso);
                    }
                    trace_draw_kind(c, &mut kinds);
                }
                RecordedCmd::Dispatch { x, y, z } => {
                    disp_total += 1;
                    if !self.compute.is_ready(cur_cpso) {
                        disp_miss += 1;
                        if disp_miss_list.len() < 16 {
                            disp_miss_list.push(format!("0x{cur_cpso:x}({x}x{y}x{z})"));
                        }
                    }
                }
                RecordedCmd::DispatchIndirect { .. } => {
                    disp_total += 1;
                    if !self.compute.is_ready(cur_cpso) {
                        disp_miss += 1;
                        if disp_miss_list.len() < 16 {
                            disp_miss_list.push(format!("0x{cur_cpso:x}(indirect)"));
                        }
                    }
                }
                _ => {}
            }
        }
        flush_pass(&cur_rt, cur_ds, pass_draws, &pass_psos, &kinds);
        eprintln!(
            "[hamlet-vk]   trace-frame dispatches total={disp_total} not_ready={disp_miss} sample_miss=[{}]",
            disp_miss_list.join(", ")
        );
    }

    /// Flush any coalesced `HwRtBuildBlasBatch` jobs in one parallel
    /// `vkCmdBuildAccelerationStructuresKHR` batch right before a BLAS consumer or frame end.
    #[allow(clippy::too_many_arguments)]
    fn flush_pending_hw_blas(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        active: &mut Active,
        pending: &mut Vec<&crate::hw_rt::HwBlasBuildJob>,
        pending_idx: &mut HashMap<u64, usize>,
        non_compute_dirty: &mut bool,
        indirect_barrier_valid: &mut bool,
    ) {
        if pending.is_empty() || self.hw_rt.is_none() {
            return;
        }
        self.end_pass(cmd, active);
        let n = pending.len();
        let mark = self.mark_start(cmd, || format!("hw-rt-blas jobs={n}"));
        let slot = self.slot;
        if let Err(e) = self.hw_rt.as_mut().unwrap().record_build_blas_batch(vk, cmd, slot, pending) {
            eprintln!("[hamlet-vk] ERROR: hw_rt BLAS batch failed: {e:#}");
        }
        self.mark_finish(cmd, mark);
        *non_compute_dirty = true;
        *indirect_barrier_valid = false;
        pending.clear();
        pending_idx.clear();
    }

    fn record(
        &mut self,
        vk: &VkContext,
        sparse_state: &mut SparseSubmitState,
        swap: Option<(vk::Image, vk::ImageView)>,
        frame: &RecordedFrame,
    ) -> Result<()> {
        let mut cmd = sparse_state.cur_cmd;
        let mut cur_blend_constants = self.blend_constants;
        let draws_before = self.stats.gpu_draws + self.stats.indirect_draws + self.stats.mesh_draws;
        let dispatches_before = self.stats.gpu_dispatches + self.stats.indirect_dispatches;
        let d = self.device.clone();
        let (image, view) = swap.unwrap_or((vk::Image::null(), vk::ImageView::null()));
        self.storage_in_general = false;
        self.deferred_rest.clear();
        self.barrier_stats = BarrierStats::default();
        unsafe {
            d.cmd_set_blend_constants(cmd, &cur_blend_constants);
            // D3D12's default stencil reference; `OMSetStencilRef` changes it per draw.
            d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
        }
        self.targets.init_fresh(cmd);
        self.volumes.init_fresh(cmd);
        self.bc.init_fresh(cmd);
        self.volumes.record_uploads(cmd);
        // Advance the 8-slot occlusion query generation ring outside any render pass (m7v1).
        let cur_slot = self.slot;
        let (oq_pool_slot, oq_needs_barrier) = self.oq_ring.begin_frame();
        if let Some(&qp) = self.query_pools.get(oq_pool_slot) {
            if oq_needs_barrier {
                let qb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&qb)) };
            }
            unsafe { d.cmd_reset_query_pool(cmd, qp, 0, OCCLUSION_QUERY_POOL_CAP) };
        }
        if let Some(b) = &self.bindless {
            let sets = b.sets_for_slot(cur_slot);
            unsafe {
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.compiled_layout, 0, &sets, &[]);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.compiled_layout, 0, &sets, &[]);
            }
        }
        let mut compute_pso = 0usize;
        let mut compute_abi = AbiPushConstants::default();
        let mut bound_compute = vk::Pipeline::null();
        let mut bound_compute_layout = self.compiled_layout;
        let present = frame.present_source().filter(|(t, _)| self.targets.get(t.key).is_some_and(|i| !i.is_depth()));
        if swap.is_some() {
            static TRACE_FRAME: std::sync::OnceLock<crate::target_dump::FrameSelection> = std::sync::OnceLock::new();
            let sel = TRACE_FRAME
                .get_or_init(|| crate::target_dump::FrameSelection::parse(&std::env::var("HAMLET_TRACE_FRAME").unwrap_or_default()));
            if let (Some(first), Some(n)) = (self.first_3d_frame, crate::exit_after_3d())
                && frame.index >= first + n
                && !crate::stop_requested()
            {
                let (blocks, peak_blocks, freed_blocks, suballoc, dedicated, rebar) =
                    self.bindless.as_ref().map_or((0, 0, 0, 0, 0, false), |b| b.vram_pool_stats());
                eprintln!(
                    "[hamlet-vk] Sprint1Totals: eds={} unique_gfx_pso={} dedup_hits={} vram_pool={{blocks={} peak={} freed={} suballoc={} dedicated={} rebar={}}} host_imports={{regions={} mib={} retired={} retired_mib={}}}",
                    pipeline::eds_enabled(),
                    self.cache.built_len(),
                    self.cache.dedup_hits,
                    blocks,
                    peak_blocks,
                    freed_blocks,
                    suballoc,
                    dedicated,
                    rebar,
                    self.host_mem.region_count(),
                    self.host_mem.imported_bytes() >> 20,
                    self.host_mem.retired_regions,
                    self.host_mem.retired_bytes >> 20
                );
                let ms = self.vram_mirror.stats();
                if ms.enabled || ms.rebar_slabs > 0 || ms.spill_slabs > 0 || ms.direct_writes > 0 {
                    eprintln!("{}", ms.format_totals());
                }
                if let Some(pt) = self.page_table.as_ref() {
                    eprintln!("{}", pt.sparse_va_stats(Some(&self.vram_mirror)).format_totals());
                }
                eprintln!("[hamlet-vk] HAMLET_EXIT_AFTER_3D={n}: frame {} reached, asking the run to stop", frame.index);
                crate::request_stop();
            }
            if crate::markers::pixel_printf_frames().is_some_and(|f| f.wants(frame.index, self.first_3d_frame))
                && let Some(m) = self.markers.as_mut()
            {
                m.tag_probe_frame(self.slot, frame.index);
            }
            if sel.wants(frame.index, self.first_3d_frame) {
                self.trace_frame_cmds(frame, present);
                if std::env::var("HAMLET_TRACE_CMDS").is_ok_and(|v| v == "1") {
                    trace_cmd_list(frame);
                }
                self.trace_draw_state = true;
            } else {
                self.trace_draw_state = false;
            }
        }
        let page_table_bda = self.page_table.as_ref().map_or(0, |p| p.table_bda());
        let clear = frame.last_clear().unwrap_or(FALLBACK_CLEAR);
        let sc_format = PassFormats { colors: vec![self.format.format], depth: vk::Format::UNDEFINED };
        let full_area = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.extent };
        let hud_viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let legacy_scale = viewport_scale(frame_reference_size(&frame.cmds), self.extent);
        let caps = (self.has_maintenance5, self.has_geometry_shader);

        let mut sc_layout = vk::ImageLayout::UNDEFINED;
        let mut active = Active::None;
        let mut pass_extent = self.extent;
        let mut pass_formats = sc_format.clone();
        let mut bound: Option<(Vec<RenderTargetDesc>, Option<RenderTargetDesc>)> = None;
        let mut bound_empty = false;
        let mut pso = 0usize;
        let mut topology = 0u32;
        let mut tile = 0usize;
        let mut bound_pipeline = vk::Pipeline::null();
        let mut vp_state: Option<[f32; 6]> = None;
        let mut sc_state: Option<[i32; 4]> = None;
        let mut index_buffer: Option<(u64, u32, u32)> = None;
        // `true` while the HUD's full-extent, unflipped viewport/scissor are current.
        let mut hud_mode = false;
        let mut dyn_dirty = true;
        let mut abi = AbiPushConstants::default();
        let total_draws = frame.draw_count().max(1);
        // m6 p3h: mid-frame snapshots of the filtered targets (`HAMLET_SNAP_CMDS`).
        let snap_frame = swap.is_some()
            && self.pending_dump.is_none()
            && self.target_dump.as_ref().is_some_and(|c| !c.snaps.is_empty() && c.wants(frame.index, self.first_3d_frame));
        let mut snap_items: Vec<crate::target_dump::DumpItem> = Vec::new();
        let mut snap_bytes = 0u64;
        // `HAMLET_SNAP_CMDS=passes`: the filtered colour targets of each pass that drew, taken
        // when the pass ends (the next target change, clear, dispatch or copy).
        let snap_passes = snap_frame && self.target_dump.as_ref().is_some_and(|c| c.snaps.passes);
        let snap_disps: Vec<[u32; 3]> = if snap_frame { self.target_dump.as_ref().map(|c| c.snaps.dispatches.clone()).unwrap_or_default() } else { Vec::new() };
        // `HAMLET_PIXEL_WATCH`: the watched frame records 1x1 texel copies after each pass.
        let watch_on = swap.is_some()
            && !self.pixel_watch_pending
            && self.pixel_watch.as_ref().is_some_and(|w| w.cfg.wants(frame.index, self.first_3d_frame));
        if watch_on {
            let ext = (self.extent.width, self.extent.height);
            let slot = self.slot;
            if let Some(w) = self.pixel_watch.as_mut() {
                let ext = w.cfg.ref_extent.unwrap_or(ext);
                w.begin(frame.index, slot, ext);
            }
        }
        // (command index, kind, pso) of the last draw of the open pass / the dispatch just recorded.
        let mut watch_pass: Option<(usize, &'static str, usize)> = None;
        let mut watch_disp: Option<(usize, &'static str, usize)> = None;
        let mut watch_aux: Option<(usize, &'static str, u64, &'static str)> = None;
        let watch_each_pso = watch_on && {
            static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *V.get_or_init(|| std::env::var("HAMLET_PIXEL_WATCH_EACH_PSO").is_ok_and(|v| v == "1"))
        };
        let mut pass_drew = false;
        let mut after_dispatch = false;
        // `HAMLET_SNAP_CMDS=bound`: colour targets bound so far in the snapshot frame.
        let snap_bound = snap_frame && self.target_dump.as_ref().is_some_and(|c| c.snaps.bound);
        let mut snap_seen: Vec<u64> = Vec::new();
        let mut snap_armed = self.target_dump.as_ref().is_none_or(|c| c.snaps.arm_depth.is_none() && c.snaps.arm_clear.is_none());
        // m6 p3i: `HAMLET_PROBE_ARGS=1` collects the dump frame's indirect commands.
        let probe_frame = swap.is_some()
            && self.pending_dump.is_none()
            && std::env::var("HAMLET_PROBE_ARGS").is_ok_and(|v| v == "1")
            && self.target_dump.as_ref().is_some_and(|c| c.wants(frame.index, self.first_3d_frame));
        if probe_frame {
            self.probe_args.clear();
        }
        let mut probe_sref = 0u32;
        // `RSSetDepthBiasX` values; applied after a pipeline with a dynamic bias is bound.
        let mut depth_bias = [0f32; 3];
        let mut depth_bias_dirty = true;
        // `OMSetDepthBounds[X]` values (m6 p3m12); the whole range until the title sets them.
        let mut depth_bounds = [0f32, 1.0];
        let mut depth_bounds_dirty = true;
        // `SetPixelShaderDepthForceZOrderX` (m6 p3m14a Z7): inject `EarlyFragmentTests`.
        let mut force_early_z = false;
        let eds_on = pipeline::eds_enabled();
        let mut eds_cache: Option<(usize, vk::Format, Option<vk::PrimitiveTopology>)> = None;
        let mut need_compute_barrier = true;
        let mut non_compute_dirty = true;
        let mut compute_dirty = false;
        let mut indirect_barrier_valid = false;
        let mut presanitized: HashMap<usize, SanitizedSlot> = HashMap::new();
        let mut presanitized_dispatch: HashMap<usize, Option<(vk::Buffer, u64, u32)>> = HashMap::new();
        let mut skip_next_depth_to_storage: HashSet<u64> = HashSet::new();
        // Coalesce consecutive CPU-extracted `HwRtBuildBlasBatch` commands into one parallel
        // `vkCmdBuildAccelerationStructuresKHR` call right before any BLAS consumer (`HwRtCopyBlas`,
        // `HwRtBuildTlas`, `RefitBlasBatch`, or frame end), eliminating per-BLAS barriers and
        // mid-frame render-pass splits during streaming bursts.
        let mut pending_hw_blas: Vec<&crate::hw_rt::HwBlasBuildJob> = Vec::new();
        let mut pending_hw_blas_idx: HashMap<u64, usize> = HashMap::new();
        let sparse_va_active = self.page_table.as_ref().is_some_and(|pt| pt.is_sparse());
        if !sparse_va_active {
            if !self.pending_pt_nulls.is_empty() {
                let pending = std::mem::take(&mut self.pending_pt_nulls);
                if let Some(pt) = self.page_table.as_mut() {
                    let filtered = pt.filter_expected_updates(&pending);
                    if !filtered.is_empty() {
                        pt.record_direct_updates(cmd, &filtered);
                    }
                }
            }
            if !self.pending_mirror_detaches.is_empty() && self.vram_mirror.is_enabled() {
                let detached = std::mem::take(&mut self.pending_mirror_detaches);
                if let Some(pt) = self.page_table.as_mut() {
                    let remaps: Vec<crate::frame::GuestPageRemap> = detached
                        .into_iter()
                        .filter_map(|(gp, raw_hp)| {
                            let gva = (gp as u64) << crate::page_table::GUEST_PAGE_SHIFT;
                            let host_va = pt
                                .guest_to_host(gva)
                                .filter(|&h| {
                                    self.host_mem
                                        .resolve_buffer_for_remap(h, crate::page_table::GUEST_PAGE_SIZE)
                                        .is_some()
                                })
                                .unwrap_or(raw_hp << crate::page_table::GUEST_PAGE_SHIFT);
                            (host_va != 0).then_some(crate::frame::GuestPageRemap {
                                dst_page: gp,
                                src_page: 0,
                                count: 1,
                                constant: false,
                                src_host: host_va,
                            })
                        })
                        .collect();
                    if !remaps.is_empty() {
                        pt.record_remaps_with_mirror(
                            cmd,
                            &remaps,
                            &|h, len| self.host_mem.resolve_buffer_for_remap(h, len),
                            &self.vram_mirror,
                        );
                    }
                }
            }
            if !self.pending_mirror_promotions.is_empty() && self.vram_mirror.is_enabled() {
                let pending = std::mem::take(&mut self.pending_mirror_promotions);
                if let Some(pt) = self.page_table.as_mut() {
                    let updates = self.vram_mirror.record_promote_pages_dma_ex(
                        cmd,
                        &pending,
                        &|hp| pt.synced_guest_pages_for_host_page(hp),
                        &|h, len| self.host_mem.resolve_buffer_for_remap(h, len),
                    );
                    if !updates.is_empty() {
                        pt.record_direct_updates_with_mirror(cmd, &updates, &self.vram_mirror);
                    }
                }
            }
            if self.vram_mirror.is_enabled() {
                let demotion_updates = self.vram_mirror.take_pending_pt_updates();
                if !demotion_updates.is_empty()
                    && let Some(pt) = self.page_table.as_mut()
                {
                    pt.record_direct_updates_with_mirror(cmd, &demotion_updates, &self.vram_mirror);
                }
            }
        }
        let mut skip_until_ci: usize = 0;
        for (ci, c) in frame.cmds.iter().enumerate() {
            if ci < skip_until_ci {
                continue;
            }
            if sparse_state.next_split < sparse_state.splits.len()
                && sparse_state.splits[sparse_state.next_split].split_before_ci == ci
            {
                let split_idx = sparse_state.next_split;
                self.flush_pending_hw_blas(
                    vk,
                    cmd,
                    &mut active,
                    &mut pending_hw_blas,
                    &mut pending_hw_blas_idx,
                    &mut non_compute_dirty,
                    &mut indirect_barrier_valid,
                );
                self.end_pass(cmd, &mut active);
                self.flush_deferred_rest(cmd);
                flush_compute_barrier(&d, cmd, &mut compute_dirty);
                cmd = self.execute_mid_frame_sparse_split(vk, cmd, split_idx, sparse_state)?;
                unsafe {
                    d.cmd_set_blend_constants(cmd, &cur_blend_constants);
                    d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, probe_sref & 0xFF);
                }
                if let Some(b) = &self.bindless {
                    let sets = b.sets_for_slot(cur_slot);
                    unsafe {
                        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.compiled_layout, 0, &sets, &[]);
                        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.compiled_layout, 0, &sets, &[]);
                    }
                }
                bound_pipeline = vk::Pipeline::null();
                bound_compute = vk::Pipeline::null();
                bound_compute_layout = self.compiled_layout;
                eds_cache = None;
                dyn_dirty = true;
                depth_bias_dirty = true;
                depth_bounds_dirty = true;
                hud_mode = false;
                indirect_barrier_valid = false;
                presanitized.clear();
                presanitized_dispatch.clear();
                need_compute_barrier = true;
                non_compute_dirty = true;
                compute_dirty = false;
            }
            if !snap_armed
                && let RecordedCmd::SetRenderTargets { depth: Some(t), .. } = c
                && self.target_dump.as_ref().and_then(|cfg| cfg.snaps.arm_depth) == Some(t.dxgi_format)
            {
                snap_armed = true;
            }
            if !snap_armed
                && let RecordedCmd::ClearTarget { target, .. } = c
                && self.target_dump.as_ref().and_then(|cfg| cfg.snaps.arm_clear) == Some(target.dxgi_format)
            {
                snap_armed = true;
            }
            let snap_frame = snap_frame && snap_armed;
            if snap_bound && let RecordedCmd::SetRenderTargets { colors, .. } = c {
                for t in colors.iter().filter(|t| t.key != 0) {
                    if !snap_seen.contains(&t.key) {
                        snap_seen.push(t.key);
                    }
                }
            }
            if after_dispatch {
                after_dispatch = false;
                self.end_pass(cmd, &mut active);
                self.snapshot_targets(cmd, ci, snap_bound.then_some(&snap_seen[..]), &mut snap_items, &mut snap_bytes);
            }
            if let RecordedCmd::Dispatch { x, y, z } = c
                && snap_armed
                && snap_disps.contains(&[*x, *y, *z])
            {
                after_dispatch = true;
            }
            let depth_bind = matches!(c, RecordedCmd::SetRenderTargets { depth: Some(t), .. }
                if self.target_dump.as_ref().is_some_and(|cfg| cfg.snaps.depth_binds.contains(&t.dxgi_format)));
            let pre_disp = snap_frame
                && matches!(c, RecordedCmd::Dispatch { x, y, z } if self.target_dump.as_ref().is_some_and(|cfg| cfg.snaps.pre_dispatches.contains(&[*x, *y, *z])));
            let depth_bind = depth_bind || pre_disp;
            if snap_frame && (depth_bind || self.target_dump.as_ref().is_some_and(|cfg| cfg.snaps.wants(ci))) {
                self.end_pass(cmd, &mut active);
                self.snapshot_targets(cmd, ci, snap_bound.then_some(&snap_seen[..]), &mut snap_items, &mut snap_bytes);
            }
            if snap_passes && snap_armed {
                let is_draw = matches!(
                    c,
                    RecordedCmd::DrawInstanced { .. }
                        | RecordedCmd::DrawIndexedInstanced { .. }
                        | RecordedCmd::DrawIndirect { .. }
                        | RecordedCmd::DrawMeshTasks { .. }
                        | RecordedCmd::DrawMeshTasksIndirect { .. }
                );
                let boundary = matches!(
                    c,
                    RecordedCmd::SetRenderTargets { .. }
                        | RecordedCmd::ClearTarget { .. }
                        | RecordedCmd::ClearDepthStencil { .. }
                        | RecordedCmd::Dispatch { .. }
                        | RecordedCmd::DispatchIndirect { .. }
                        | RecordedCmd::CopyImage { .. }
                        | RecordedCmd::CopyImageToBuffer { .. }
                        | RecordedCmd::PresentSource { .. }
                );
                if boundary && pass_drew {
                    pass_drew = false;
                    if let Some((colors, _)) = bound.clone() {
                        let keys: Vec<u64> = colors.iter().map(|t| t.key).collect();
                        self.end_pass(cmd, &mut active);
                        self.snapshot_targets(cmd, ci, Some(&keys), &mut snap_items, &mut snap_bytes);
                    }
                }
                pass_drew |= is_draw;
            }
            if watch_on {
                if let Some((wci, kind, wpso)) = watch_disp.take() {
                    self.end_pass(cmd, &mut active);
                    let keys = self.watch_filter_keys("uav");
                    self.watch_record(cmd, wci, kind, wpso, &keys);
                }
                if let Some((wci, kind, key, role)) = watch_aux.take() {
                    self.end_pass(cmd, &mut active);
                    self.watch_record(cmd, wci, kind, 0, &[(key, role.to_string())]);
                }
                let pso_boundary = watch_each_pso
                    && matches!(c, RecordedCmd::SetPipelineState(p) if watch_pass.is_some_and(|(_, _, wpso)| wpso != *p));
                if (watch_boundary(c) || pso_boundary)
                    && let Some((wci, kind, wpso)) = watch_pass.take()
                    && let Some((colors, depth)) = bound.clone()
                {
                    let mut keys: Vec<(u64, String)> = colors.iter().enumerate().filter(|(_, t)| t.key != 0).map(|(i, t)| (t.key, format!("rtv{i}"))).collect();
                    keys.extend(depth.iter().filter(|t| t.key != 0).map(|t| (t.key, "dsv".to_string())));
                    self.end_pass(cmd, &mut active);
                    self.watch_record(cmd, wci, kind, wpso, &keys);
                }
                match c {
                    RecordedCmd::Dispatch { .. } | RecordedCmd::DispatchIndirect { .. } => {
                        watch_disp = watch_kind(c).map(|k| (ci, k, compute_pso));
                    }
                    RecordedCmd::ClearTarget { target, .. } if target.key != 0 => {
                        watch_aux = Some((ci, "clear", target.key, "rtv0"));
                    }
                    RecordedCmd::CopyImage { dst, .. } if dst.key != 0 => {
                        watch_aux = Some((ci, "copy", dst.key, "dst"));
                    }
                    _ => {
                        if let Some(k) = watch_kind(c) {
                            watch_pass = Some((ci, k, pso));
                        }
                    }
                }
            }
            if probe_frame {
                match c {
                    RecordedCmd::DrawIndirect { args, max_count, stride, indexed, count_args } => self.probe_args.push((
                        format!("c{ci} draw{} pso=0x{pso:x} topo={topology} max={max_count} stride={stride} count_args=0x{count_args:x} vp={vp_state:?} sc={sc_state:?} sref={probe_sref} sgprs={:x?} state={:?}", if *indexed { "-indexed" } else { "" }, abi.user_sgprs, self.cache.state_of(pso)),
                        *args,
                        if *indexed { 5 } else { 4 },
                        (*max_count).min(4),
                    )),
                    RecordedCmd::DispatchIndirect { args, max_count, stride } => self.probe_args.push((
                        format!("c{ci} dispatch cpso=0x{compute_pso:x} max={max_count} stride={stride} sgprs={:x?}", compute_abi.user_sgprs),
                        *args,
                        3,
                        (*max_count).min(4),
                    )),
                    _ => {}
                }
            }
            let mut indirect: Option<(u64, u32, u32, bool, u64)> = None;
            let mut indirect_src: Option<(vk::Buffer, u64, u32)> = None;
            // Some((indirect args, max, count args)) or direct groups for a mesh draw.
            let mut mesh_draw: Option<MeshDraw> = None;
            let (verts, instances, first_vertex, first_instance, indexed_first) = match c {
                RecordedCmd::SetPipelineState(p) => {
                    pso = *p;
                    continue;
                }
                RecordedCmd::SetPrimitiveTopology(t) => {
                    topology = *t;
                    continue;
                }
                RecordedCmd::SetViewport { x, y, w, h, min_depth, max_depth } => {
                    vp_state = Some([*x, *y, *w, *h, *min_depth, *max_depth]);
                    dyn_dirty = true;
                    continue;
                }
                RecordedCmd::SetScissor { left, top, right, bottom } => {
                    sc_state = Some([*left, *top, *right, *bottom]);
                    dyn_dirty = true;
                    continue;
                }
                // Dynamic state of every compiled pipeline; valid inside or outside a pass.
                RecordedCmd::SetDepthBias { constant, clamp, slope } => {
                    depth_bias = [*constant, *clamp, *slope].map(|v| if v.is_finite() { v } else { 0.0 });
                    depth_bias_dirty = true;
                    continue;
                }
                RecordedCmd::SetDepthBounds { min, max } => {
                    depth_bounds = crate::pipeline::sanitize_depth_bounds(*min, *max);
                    depth_bounds_dirty = true;
                    continue;
                }
                RecordedCmd::SetForceEarlyZ(v) => {
                    force_early_z = *v;
                    continue;
                }
                RecordedCmd::BeginQuery { heap, query_type, index } => {
                    if *query_type == 0 || *query_type == 1 {
                        if let Some((pool_slot, q)) = self.oq_ring.begin_query(*heap, *index, *query_type == 0) {
                            if let Some(&pool) = self.query_pools.get(pool_slot) {
                                unsafe { self.device.cmd_end_query(cmd, pool, q) };
                            }
                        }
                        self.stats.occlusion_queries[0] += 1;
                        self.maybe_begin_occlusion_query(cmd, &active);
                    }
                    continue;
                }
                RecordedCmd::EndQuery { heap, query_type, index } => {
                    if *query_type == 0 || *query_type == 1 {
                        if let Some((pool_slot, q)) = self.oq_ring.end_query(*heap, *index) {
                            if let Some(&pool) = self.query_pools.get(pool_slot) {
                                unsafe { self.device.cmd_end_query(cmd, pool, q) };
                            }
                        }
                    }
                    continue;
                }
                RecordedCmd::ResolveQueryData { heap, query_type, start_index, num_queries, dst_host } => {
                    if *query_type == 0 || *query_type == 1 {
                        self.end_pass(cmd, &mut active);
                        flush_compute_barrier(&d, cmd, &mut compute_dirty);
                        if self.resolve_occlusion_queries(cmd, *heap, *start_index, *num_queries, *dst_host) {
                            self.note_gpu_write_host(*dst_host, (*num_queries as u64).saturating_mul(8));
                        }
                        need_compute_barrier = true;
                        non_compute_dirty = true;
                        indirect_barrier_valid = false;
                    }
                    continue;
                }
                RecordedCmd::SetStencilRef(r) => {
                    probe_sref = *r;
                    unsafe { d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, *r & 0xFF) };
                    continue;
                }
                RecordedCmd::SetBlendFactor(c) => {
                    let c = c.map(|v| if v.is_finite() { v } else { 0.0 });
                    cur_blend_constants = c;
                    unsafe { d.cmd_set_blend_constants(cmd, &c) };
                    continue;
                }
                RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: pt, shader_id } => {
                    abi.user_sgprs = *sgprs;
                    abi.page_table_bda = if *pt == 0 { page_table_bda } else { *pt };
                    abi.shader_id = *shader_id;
                    continue;
                }
                RecordedCmd::SetRenderTargets { colors, depth } => {
                    let (next_bound, next_empty) = if !colors.is_empty() || depth.is_some() {
                        (Some((colors.clone(), *depth)), false)
                    } else {
                        (None, true)
                    };
                    if next_bound == bound && next_empty == bound_empty {
                        self.barrier_stats.noop_set_rt_skipped += 1;
                    } else {
                        bound = next_bound;
                        bound_empty = next_empty;
                        indirect_barrier_valid = false;
                    }
                    continue;
                }
                RecordedCmd::SetIndexBuffer { buffer_location, size_in_bytes, format } => {
                    index_buffer = (*buffer_location != 0).then_some((*buffer_location, *size_in_bytes, *format));
                    continue;
                }
                RecordedCmd::ClearTarget { target, rgba_bits, rects } => {
                    self.end_pass(cmd, &mut active);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    let mark = self.mark_start(cmd, || format!("clear-rtv key=0x{:x} slice={} rects={}", target.key, target.slice, rects.len()));
                    if self.targets.clear_color(cmd, target.key, target.slice, *rgba_bits, rects) {
                        self.stats.partial_rect_clears[0] += 1;
                    }
                    if self.targets.get(target.key).is_some_and(|t| t.layout == t.resting_layout()) {
                        self.deferred_rest.retain(|&k| k != target.key);
                    }
                    self.mark_finish(cmd, mark);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    continue;
                }
                RecordedCmd::SyncDepthStorage { depth, to_storage } => {
                    if *to_storage && skip_next_depth_to_storage.remove(depth) {
                        continue;
                    }
                    if !*to_storage {
                        let coalesced = frame.cmds[ci + 1..].iter().find_map(|next| match next {
                            RecordedCmd::SyncDepthStorage { depth: d2, to_storage: true } if d2 == depth => Some(true),
                            RecordedCmd::SyncDepthStorage { depth: d2, .. } if d2 != depth => None,
                            RecordedCmd::SetComputePipelineState(_)
                            | RecordedCmd::SetComputeUserSgprs { .. }
                            | RecordedCmd::GpuBarrier
                            | RecordedCmd::ComputeBarrier
                            | RecordedCmd::SetPipelineState(_)
                            | RecordedCmd::SetGraphicsUserSgprs { .. }
                            | RecordedCmd::SetPrimitiveTopology(_)
                            | RecordedCmd::SetViewport { .. }
                            | RecordedCmd::SetScissor { .. }
                            | RecordedCmd::SetStencilRef(_)
                            | RecordedCmd::SetBlendFactor(_)
                            | RecordedCmd::SetDepthBias { .. }
                            | RecordedCmd::SetDepthBounds { .. }
                            | RecordedCmd::SetForceEarlyZ(_)
                            | RecordedCmd::SetIndexBuffer { .. }
                            | RecordedCmd::SetVertexBuffers { .. }
                            | RecordedCmd::SetRenderTargets { .. } => None,
                            _ => Some(false),
                        });
                        if coalesced == Some(true) {
                            skip_next_depth_to_storage.insert(*depth);
                            need_compute_barrier = true;
                            continue;
                        }
                    }
                    self.end_pass(cmd, &mut active);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    let mark = self.mark_start(cmd, || format!("sync-depth-storage key=0x{depth:x} to_storage={to_storage}"));
                    self.sync_depth_storage(cmd, *depth, *to_storage);
                    self.mark_finish(cmd, mark);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    continue;
                }
                RecordedCmd::ClearDepthStencil { target, flags, depth, stencil, rects } => {
                    self.end_pass(cmd, &mut active);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    let mark = self.mark_start(cmd, || format!("clear-dsv key=0x{:x} slice={} rects={}", target.key, target.slice, rects.len()));
                    if self.targets.clear_depth(cmd, target.key, target.slice, *flags, *depth, *stencil, rects) {
                        self.stats.partial_rect_clears[1] += 1;
                    }
                    if self.targets.get(target.key).is_some_and(|t| t.layout == t.resting_layout()) {
                        self.deferred_rest.retain(|&k| k != target.key);
                    }
                    self.mark_finish(cmd, mark);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    continue;
                }
                RecordedCmd::DrawInstanced { vertex_count, instance_count, start_vertex, start_instance } => {
                    (*vertex_count, *instance_count, *start_vertex, *start_instance, None)
                }
                RecordedCmd::DrawIndexedInstanced { index_count, instance_count, start_index, start_instance, .. } => {
                    (*index_count, *instance_count, 0, *start_instance, Some(*start_index))
                }
                RecordedCmd::SetComputePipelineState(p) => {
                    compute_pso = *p;
                    continue;
                }
                RecordedCmd::SetComputeUserSgprs { sgprs, page_table_bda: pt, shader_id } => {
                    compute_abi.user_sgprs = *sgprs;
                    compute_abi.page_table_bda = if *pt == 0 { page_table_bda } else { *pt };
                    compute_abi.shader_id = *shader_id;
                    continue;
                }
                RecordedCmd::GpuBarrier => {
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    continue;
                }
                RecordedCmd::ComputeBarrier => {
                    need_compute_barrier = true;
                    indirect_barrier_valid = false;
                    continue;
                }
                RecordedCmd::Dispatch { x, y, z } => {
                    if active != Active::None {
                        self.end_pass(cmd, &mut active);
                        need_compute_barrier = true;
                        non_compute_dirty = true;
                    }
                    self.flush_deferred_rest(cmd);
                    indirect_barrier_valid = false;
                    if self.record_dispatch(cmd, compute_pso, &mut compute_abi, page_table_bda, DispatchSize::Groups([*x, *y, *z]), &mut bound_compute, &mut bound_compute_layout, &mut need_compute_barrier, &mut non_compute_dirty, &mut compute_dirty, None) {
                        // The next draw re-binds its pipeline and dynamic state after the pass re-opens.
                        dyn_dirty = true;
                    }
                    continue;
                }
                RecordedCmd::DispatchIndirect { args, max_count, stride } => {
                    if active != Active::None {
                        self.end_pass(cmd, &mut active);
                        need_compute_barrier = true;
                        non_compute_dirty = true;
                    }
                    self.flush_deferred_rest(cmd);
                    indirect_barrier_valid = false;
                    let pre = if title_barriers_enabled() && self.sanitizer.is_some() {
                        if !presanitized_dispatch.contains_key(&ci) {
                            self.pre_sanitize_dispatch_run(
                                cmd,
                                &frame.cmds,
                                ci,
                                compute_pso,
                                &mut bound_compute,
                                &mut need_compute_barrier,
                                &mut non_compute_dirty,
                                &mut presanitized_dispatch,
                            );
                            if bound_compute_layout != self.compiled_layout {
                                bound_compute_layout = vk::PipelineLayout::null();
                            }
                        }
                        presanitized_dispatch.remove(&ci)
                    } else {
                        None
                    };
                    let size = DispatchSize::Indirect { args: *args, max_count: *max_count, stride: *stride };
                    if self.record_dispatch(cmd, compute_pso, &mut compute_abi, page_table_bda, size, &mut bound_compute, &mut bound_compute_layout, &mut need_compute_barrier, &mut non_compute_dirty, &mut compute_dirty, pre) {
                        dyn_dirty = true;
                    }
                    continue;
                }
                RecordedCmd::DrawIndirect { args, max_count, stride, indexed, count_args } => {
                    if !indirect_barrier_valid || (self.sanitizer.is_some() && !presanitized.contains_key(&ci)) {
                        self.end_pass(cmd, &mut active);
                        let flushed_compute = compute_dirty;
                        flush_compute_barrier(&d, cmd, &mut compute_dirty);
                        if flushed_compute && !non_compute_dirty {
                            need_compute_barrier = false;
                        }
                        self.pre_sanitize_graphics_run(
                            cmd,
                            &frame.cmds,
                            ci,
                            pso,
                            index_buffer,
                            bound.as_ref(),
                            bound_empty,
                            &mut bound_compute,
                            &mut need_compute_barrier,
                            &mut non_compute_dirty,
                            &mut presanitized,
                        );
                        if bound_compute_layout != self.compiled_layout {
                            bound_compute_layout = vk::PipelineLayout::null();
                        }
                        indirect_barrier_valid = presanitize_batch_enabled();
                    }
                    indirect = Some((*args, *max_count, *stride, *indexed, *count_args));
                    indirect_src = match presanitized.remove(&ci) {
                        Some(SanitizedSlot::Ready(b, o, st)) => Some((b, o, st)),
                        Some(SanitizedSlot::RingFull) => {
                            self.stats.indirect_skipped[3] += 1;
                            continue;
                        }
                        Some(SanitizedSlot::Unresolved) | None if self.sanitizer.is_some() => {
                            self.stats.indirect_skipped[0] += 1;
                            continue;
                        }
                        Some(SanitizedSlot::Unresolved) | None => None,
                    };
                    (1, 1, 0, 0, None)
                }
                RecordedCmd::DrawMeshTasksIndirect { args, max_count, stride, count_args } => {
                    if self.mesh_fn.is_none() {
                        self.stats.mesh_skipped[2] += 1;
                        continue;
                    }
                    if !indirect_barrier_valid || (self.sanitizer.is_some() && !presanitized.contains_key(&ci)) {
                        self.end_pass(cmd, &mut active);
                        let flushed_compute = compute_dirty;
                        flush_compute_barrier(&d, cmd, &mut compute_dirty);
                        if flushed_compute && !non_compute_dirty {
                            need_compute_barrier = false;
                        }
                        self.pre_sanitize_graphics_run(
                            cmd,
                            &frame.cmds,
                            ci,
                            pso,
                            index_buffer,
                            bound.as_ref(),
                            bound_empty,
                            &mut bound_compute,
                            &mut need_compute_barrier,
                            &mut non_compute_dirty,
                            &mut presanitized,
                        );
                        if bound_compute_layout != self.compiled_layout {
                            bound_compute_layout = vk::PipelineLayout::null();
                        }
                        indirect_barrier_valid = presanitize_batch_enabled();
                    }
                    let count = max_count.max(&1);
                    let src = if self.sanitizer.is_some() {
                        match presanitized.remove(&ci) {
                            Some(SanitizedSlot::Ready(b, o, st)) => Some((b, o, st)),
                            Some(SanitizedSlot::RingFull) => {
                                self.stats.indirect_skipped[3] += 1;
                                self.stats.mesh_skipped[1] += 1;
                                continue;
                            }
                            Some(SanitizedSlot::Unresolved) | None => None,
                        }
                    } else {
                        let span = *stride as u64 * (*count - 1) as u64 + 12;
                        self.resolve_gpu_bda_range(*args, span).filter(|(_, o, _)| o % 4 == 0).map(|(buf, off, _)| (buf, off, *stride))
                    };
                    let Some(src) = src else {
                        self.stats.mesh_skipped[1] += 1;
                        continue;
                    };
                    let count_buf = if *count_args == 0 {
                        None
                    } else {
                        match self.resolve_gpu_buffer_range(*count_args, 4).filter(|(_, o)| o % 4 == 0) {
                            Some(b) if self.has_draw_indirect_count => Some(b),
                            _ => {
                                self.stats.mesh_skipped[1] += 1;
                                continue;
                            }
                        }
                    };
                    mesh_draw = Some(MeshDraw::Indirect { src, count: *count, count_buf, args: *args });
                    (1, 1, 0, 0, None)
                }
                RecordedCmd::DrawMeshTasks { x, y, z } => {
                    if self.mesh_fn.is_none() {
                        self.stats.mesh_skipped[2] += 1;
                        continue;
                    }
                    let l = self.mesh_limits;
                    if [*x, *y, *z].contains(&0) {
                        self.stats.empty_draws += 1;
                        continue;
                    }
                    if *x > l.lim[0] || *y > l.lim[1] || *z > l.lim[2] || (*x as u64 * *y as u64 * *z as u64) > l.total as u64 {
                        self.stats.mesh_skipped[1] += 1;
                        continue;
                    }
                    mesh_draw = Some(MeshDraw::Direct([*x, *y, *z]));
                    (1, 1, 0, 0, None)
                }
                RecordedCmd::CopyBuffer { src_host, dst_host, bytes } => {
                    self.end_pass(cmd, &mut active);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    indirect_barrier_valid = false;
                    let (s, dd, n) = (*src_host, *dst_host, *bytes);
                    let max_items = if snap_frame || watch_on { 1 } else { usize::MAX };
                    let mark = self.mark_start(cmd, || format!("copy-buffer src=0x{s:x} dst=0x{dd:x} bytes=0x{n:x}"));
                    let (consumed, ran_gpu) = self.record_copy_buffer_batch(cmd, &frame.cmds, ci, max_items);
                    if ran_gpu && self.vram_mirror.is_enabled() {
                        for k in 0..consumed {
                            if let RecordedCmd::CopyBuffer { dst_host: dh, bytes: bn, .. } = frame.cmds[ci + k] {
                                self.note_gpu_write_host(dh, bn);
                            }
                        }
                    }
                    self.mark_finish(cmd, mark);
                    if !ran_gpu {
                        need_compute_barrier = true;
                        non_compute_dirty = true;
                    }
                    skip_until_ci = ci + consumed;
                    continue;
                }
                RecordedCmd::CopyImage { src, dst, src_offset, dst_offset, extent, src_layer, dst_layer } => {
                    self.end_pass(cmd, &mut active);
                    self.flush_deferred_rest(cmd);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    let (sk, dk, ext) = (src.key, dst.key, *extent);
                    let mark = self.mark_start(cmd, || format!("copy-image src=0x{sk:x} dst=0x{dk:x} {}x{}", ext[0], ext[1]));
                    self.record_copy_image(cmd, src, dst, *src_offset, *dst_offset, *extent, *src_layer, *dst_layer);
                    self.storage_in_general = false;
                    self.mark_finish(cmd, mark);
                    continue;
                }
                RecordedCmd::CopyImageToBuffer { src, src_offset, extent, src_layer, dst_host, dst_bytes, row_texels } => {
                    self.end_pass(cmd, &mut active);
                    self.flush_deferred_rest(cmd);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    let (sk, dh, ext) = (src.key, *dst_host, *extent);
                    let mark = self.mark_start(cmd, || format!("copy-i2b src=0x{sk:x} dst=0x{dh:x} {}x{}", ext[0], ext[1]));
                    if self.record_copy_image_to_buffer(cmd, src, *src_offset, *extent, *src_layer, *dst_host, *dst_bytes, *row_texels) {
                        self.note_gpu_write_host(*dst_host, *dst_bytes);
                    }
                    self.storage_in_general = false;
                    self.mark_finish(cmd, mark);
                    continue;
                }
                RecordedCmd::CopyImageToBc { src, dst, extent, .. } => {
                    self.end_pass(cmd, &mut active);
                    self.flush_deferred_rest(cmd);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    let (sk, dk, ext) = (src.key, dst.key, *extent);
                    let max_items = if snap_frame || watch_on { 1 } else { usize::MAX };
                    let mark = self.mark_start(cmd, || format!("copy-to-bc src=0x{sk:x} bc=0x{dk:x} {}x{}", ext[0], ext[1]));
                    let consumed = self.record_copy_image_to_bc_batch(cmd, &frame.cmds, ci, max_items);
                    self.storage_in_general = false;
                    self.mark_finish(cmd, mark);
                    skip_until_ci = ci + consumed;
                    continue;
                }
                RecordedCmd::CopyBcImage { src, dst, src_mip, dst_mip, src_layer, dst_layer } => {
                    self.end_pass(cmd, &mut active);
                    self.flush_deferred_rest(cmd);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    let (sk, dk) = (src.key, dst.key);
                    let mark = self.mark_start(cmd, || format!("copy-bc 0x{sk:x} -> 0x{dk:x}"));
                    self.record_copy_bc_image(cmd, src, dst, *src_mip, *dst_mip, *src_layer, *dst_layer);
                    self.storage_in_general = false;
                    self.mark_finish(cmd, mark);
                    continue;
                }
                RecordedCmd::RemapGuestPages { remaps, .. } => {
                    self.flush_pending_hw_blas(
                        vk,
                        cmd,
                        &mut active,
                        &mut pending_hw_blas,
                        &mut pending_hw_blas_idx,
                        &mut non_compute_dirty,
                        &mut indirect_barrier_valid,
                    );
                    if let Some(h) = self.hw_rt.as_mut() {
                        for r in remaps {
                            if r.count > 0 && r.src_page == 0 && r.src_host == 0 {
                                h.invalidate_guest_pages(r.dst_page, r.count);
                            }
                        }
                    }
                    if sparse_va_active {
                        if let Some(pt) = self.page_table.as_ref() {
                            self.stats.page_remaps += 1;
                            self.stats.remapped_pages = pt.remapped_pages();
                            self.stats.unresolved_remap_pages = pt.unresolved_remap_pages();
                        }
                        continue;
                    }
                    self.end_pass(cmd, &mut active);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    let n = remaps.len();
                    let mark = self.mark_start(cmd, || format!("page-remap runs={n}"));
                    if let Some(pt) = self.page_table.as_mut() {
                        let hm = &self.host_mem;
                        let vm = &self.vram_mirror;
                        self.stats.remapped_pages += pt.record_remaps_with_mirror(
                            cmd,
                            remaps,
                            &|h, len| hm.resolve_buffer_for_remap(h, len),
                            vm,
                        );
                        self.stats.page_remaps += 1;
                        self.stats.unresolved_remap_pages = pt.unresolved_remap_pages();
                    }
                    self.mark_finish(cmd, mark);
                    continue;
                }
                RecordedCmd::UpdatePageTableEntries(entries) => {
                    if sparse_va_active {
                        if let Some(pt) = self.page_table.as_ref() {
                            self.stats.remapped_pages = pt.remapped_pages();
                        }
                        continue;
                    }
                    self.end_pass(cmd, &mut active);
                    flush_compute_barrier(&d, cmd, &mut compute_dirty);
                    need_compute_barrier = true;
                    non_compute_dirty = true;
                    indirect_barrier_valid = false;
                    let n = entries.len();
                    let mark = self.mark_start(cmd, || format!("vram-mirror-map pages={n}"));
                    if let Some(pt) = self.page_table.as_mut() {
                        self.stats.remapped_pages += pt.record_direct_updates_with_mirror(cmd, entries, &self.vram_mirror);
                    }
                    self.mark_finish(cmd, mark);
                    continue;
                }
                RecordedCmd::RefitBlasBatch(jobs) => {
                    self.flush_pending_hw_blas(
                        vk,
                        cmd,
                        &mut active,
                        &mut pending_hw_blas,
                        &mut pending_hw_blas_idx,
                        &mut non_compute_dirty,
                        &mut indirect_barrier_valid,
                    );
                    self.end_pass(cmd, &mut active);
                    if self.bvh_refit.is_some()
                        && let Some(pt_params) = self.page_table.as_ref().map(|pt| pt.bvh_refit_params())
                    {
                        let n = jobs.len();
                        let mark = self.mark_start(cmd, || format!("bvh-refit-blas jobs={n}"));
                        let (layout, slot) = (self.compiled_layout, self.slot);
                        let hw_plan = if let Some(h) = self.hw_rt.as_mut() {
                            match h.prepare_refit_vert_targets(vk, cmd, slot, jobs) {
                                Ok(p) => Some(p),
                                Err(e) => {
                                    eprintln!("[hamlet-vk] ERROR: hw_rt refit vert prep failed: {e:#}");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let hw_targets = hw_plan.as_ref().map(|p| p.bvh_targets.as_slice());
                        match self.bvh_refit.as_mut().unwrap().record_blas_batch_with_hw_targets(
                            cmd,
                            layout,
                            abi_push_stages(),
                            slot,
                            pt_params,
                            jobs,
                            hw_targets,
                        ) {
                            Ok(true) => {
                                bound_compute = vk::Pipeline::null();
                                if bound_compute_layout != self.compiled_layout {
                                    bound_compute_layout = vk::PipelineLayout::null();
                                }
                                compute_dirty = false;
                                need_compute_barrier = non_compute_dirty;
                                indirect_barrier_valid = false;
                                if self.vram_mirror.is_enabled() {
                                    for j in jobs {
                                        if j.dst_gva != 0 {
                                            let leaf_bytes = (j.nleaf as u64).saturating_mul(64);
                                            if leaf_bytes > 0 {
                                                self.note_gpu_write_guest(j.dst_gva.saturating_add(j.leaf_off as u64), leaf_bytes);
                                            }
                                            let box_bytes = (j.nbox as u64).saturating_mul(128);
                                            if box_bytes > 0 {
                                                self.note_gpu_write_guest(j.dst_gva.saturating_add(j.int_off as u64), box_bytes);
                                            }
                                        }
                                    }
                                }
                                if let (Some(h), Some(plan)) = (self.hw_rt.as_mut(), hw_plan.as_ref())
                                    && plan.has_updates()
                                {
                                    if let Err(e) = h.record_refit_blas_updates(vk, cmd, slot, plan) {
                                        eprintln!("[hamlet-vk] ERROR: hw_rt BLAS GPU update failed: {e:#}");
                                    }
                                    non_compute_dirty = true;
                                }
                            }
                            Ok(false) => {
                                // Batch ran no compute work (e.g., all jobs invalid); preserve
                                // out-of-place dst_gva via copy fallback so TLASes do not miss.
                                if let Some(h) = self.hw_rt.as_mut() {
                                    for j in jobs {
                                        if j.dst_gva != j.src_gva {
                                            h.copy_blas(j.dst_gva, j.src_gva);
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[hamlet-vk] ERROR: gpu bvh blas refit failed (disabling live GPU refit): {e:#}");
                                crate::bvh_refit::set_gpu_bvh_refit_live(false);
                                if let Some(h) = self.hw_rt.as_mut() {
                                    for j in jobs {
                                        if j.dst_gva != j.src_gva {
                                            h.copy_blas(j.dst_gva, j.src_gva);
                                        }
                                    }
                                }
                            }
                        }
                        self.mark_finish(cmd, mark);
                    }
                    continue;
                }
                RecordedCmd::RefitTlasBatch(jobs) => {
                    self.end_pass(cmd, &mut active);
                    if self.bvh_refit.is_some()
                        && let Some(pt_params) = self.page_table.as_ref().map(|pt| pt.bvh_refit_params())
                    {
                        let n = jobs.len();
                        let mark = self.mark_start(cmd, || format!("bvh-refit-tlas jobs={n}"));
                        let (layout, slot) = (self.compiled_layout, self.slot);
                        match self.bvh_refit.as_mut().unwrap().record_tlas_batch(cmd, layout, abi_push_stages(), slot, pt_params, jobs) {
                            Ok(true) => {
                                bound_compute = vk::Pipeline::null();
                                if bound_compute_layout != self.compiled_layout {
                                    bound_compute_layout = vk::PipelineLayout::null();
                                }
                                compute_dirty = false;
                                need_compute_barrier = non_compute_dirty;
                                indirect_barrier_valid = false;
                                if self.vram_mirror.is_enabled() {
                                    for j in jobs {
                                        let box_bytes = (j.nbox as u64).saturating_mul(128);
                                        if j.tlas_gva != 0 && box_bytes > 0 {
                                            self.note_gpu_write_guest(j.tlas_gva.saturating_add(j.int_off as u64), box_bytes);
                                        }
                                    }
                                }
                            }
                            Ok(false) => {}
                            Err(e) => {
                                eprintln!("[hamlet-vk] ERROR: gpu bvh tlas refit failed (disabling live GPU refit): {e:#}");
                                crate::bvh_refit::set_gpu_bvh_refit_live(false);
                            }
                        }
                        self.mark_finish(cmd, mark);
                    }
                    continue;
                }
                RecordedCmd::HwRtBuildBlasBatch(jobs) => {
                    if self.hw_rt.is_some() {
                        for j in jobs {
                            // Never let an empty/no-op job overwrite an earlier real build of the same `dst_gva`.
                            if j.dst_gva == 0 || j.geoms.is_empty() {
                                continue;
                            }
                            if let Some(&pos) = pending_hw_blas_idx.get(&j.dst_gva) {
                                pending_hw_blas[pos] = j;
                            } else {
                                let pos = pending_hw_blas.len();
                                pending_hw_blas.push(j);
                                pending_hw_blas_idx.insert(j.dst_gva, pos);
                            }
                        }
                    }
                    continue;
                }
                RecordedCmd::HwRtCopyBlas { dst_gva, src_gva } => {
                    self.flush_pending_hw_blas(
                        vk,
                        cmd,
                        &mut active,
                        &mut pending_hw_blas,
                        &mut pending_hw_blas_idx,
                        &mut non_compute_dirty,
                        &mut indirect_barrier_valid,
                    );
                    if let Some(h) = self.hw_rt.as_mut() {
                        h.copy_blas(*dst_gva, *src_gva);
                    }
                    continue;
                }
                RecordedCmd::HwRtBuildTlas(job) => {
                    self.flush_pending_hw_blas(
                        vk,
                        cmd,
                        &mut active,
                        &mut pending_hw_blas,
                        &mut pending_hw_blas_idx,
                        &mut non_compute_dirty,
                        &mut indirect_barrier_valid,
                    );
                    self.end_pass(cmd, &mut active);
                    if self.hw_rt.is_some() {
                        let ninst = job.instances.len();
                        let gva = job.dst_gva;
                        let mark = self.mark_start(cmd, || format!("hw-rt-tlas gva=0x{gva:x} inst={ninst}"));
                        let slot = self.slot;
                        if let Err(e) = self.hw_rt.as_mut().unwrap().record_build_tlas(vk, cmd, slot, job) {
                            eprintln!("[hamlet-vk] ERROR: hw_rt TLAS build failed: {e:#}");
                        }
                        self.mark_finish(cmd, mark);
                        non_compute_dirty = true;
                        indirect_barrier_valid = false;
                    }
                    continue;
                }
                RecordedCmd::ClearRenderTarget { .. } => {
                    indirect_barrier_valid = false;
                    continue;
                }
                _ => continue,
            };
            // A zero-instance (culled / empty batch) or zero-vertex draw draws nothing on D3D12.
            if instances == 0 || verts == 0 {
                self.stats.empty_draws += 1;
                continue;
            }

            // m6 p3c §3.5.4: on the indirect path, name the pass begin, the storage transitions
            // and the pipeline bind as their own marked work, so a fault between the sanitizer and
            // the draw is attributed to one of them.
            let mark_setup = indirect.is_some() && self.markers.is_some();
            // Dispatches since the last draw left storage targets in GENERAL (no pass is open then).
            if compute_dirty {
                self.end_pass(cmd, &mut active);
                flush_compute_barrier(&d, cmd, &mut compute_dirty);
            }
            if self.storage_in_general && !bound_empty {
                self.end_pass(cmd, &mut active);
                let m = if mark_setup { self.mark_start(cmd, || "indirect-setup rest-storage".to_string()) } else { None };
                self.rest_storage(cmd);
                self.mark_finish(cmd, m);
            }
            // Which pass this draw renders into.
            let mut to_swapchain = true;
            if let Some((colors, depth)) = bound.clone() {
                let want = Active::Targets { colors: colors.iter().map(|c| c.key).collect(), depth: depth.map(|d| d.key) };
                if active != want {
                    self.end_pass(cmd, &mut active);
                    if mark_setup {
                        let keys: Vec<u64> = colors.iter().map(|c| c.key).chain(depth.map(|d| d.key)).collect();
                        let m = self.mark_start(cmd, || format!("indirect-setup begin-pass targets={keys:x?}"));
                        self.mark_finish(cmd, m);
                    }
                    if let Some((a, e, f)) = self.begin_targets(cmd, &colors, depth.as_ref()) {
                        active = a;
                        pass_extent = e;
                        pass_formats = f;
                        dyn_dirty = true;
                        hud_mode = false;
                    }
                }
                to_swapchain = active == Active::Swapchain || active == Active::None;
                if to_swapchain {
                    // A bound target without an image: the draw has nowhere to go.
                    self.stats.dropped_draws += 1;
                    continue;
                }
            } else if bound_empty {
                let extent = attachmentless_extent(vp_state, sc_state, self.extent, self.viewport_limits);
                let want = Active::Attachmentless(extent);
                if active != want {
                    self.end_pass(cmd, &mut active);
                    self.flush_deferred_rest(cmd);
                    if !self.storage_in_general {
                        let keys: Vec<u64> = self.storage_targets.keys().copied().collect();
                        self.phases.storage_transitions += self.targets.transition_many(cmd, &keys, Some(vk::ImageLayout::GENERAL));
                        self.storage_in_general = true;
                    }
                    let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
                    let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1);
                    unsafe { self.device.cmd_begin_rendering(cmd, &rendering) };
                    active = want;
                    pass_extent = extent;
                    pass_formats = PassFormats { colors: Vec::new(), depth: vk::Format::UNDEFINED };
                    dyn_dirty = true;
                    hud_mode = false;
                }
                to_swapchain = false;
            }
            if to_swapchain {
                if present.is_some() || swap.is_none() {
                    self.stats.dropped_draws += 1;
                    continue;
                }
                if active != Active::Swapchain {
                    self.end_pass(cmd, &mut active);
                    self.flush_deferred_rest(cmd);
                    self.begin_swapchain(cmd, image, view, &mut sc_layout, clear);
                    active = Active::Swapchain;
                    pass_extent = self.extent;
                    pass_formats = sc_format.clone();
                    dyn_dirty = true;
                    hud_mode = false;
                }
            }
            self.maybe_begin_occlusion_query(cmd, &active);
            let scale = if to_swapchain { legacy_scale } else { (1.0, 1.0) };

            let compiled = if pso != 0 && self.cache.contains(pso) {
                match self.graphics_pipeline(pso, topology, caps, &pass_formats, force_early_z) {
                    Ok(p) => Some(p),
                    Err(true) => {
                        // Still building: skip the draw this frame (picture catches up once ready).
                        self.stats.pipeline_miss_draws += 1;
                        self.phases.pipeline_misses += 1;
                        continue;
                    }
                    Err(false) => None,
                }
            } else {
                None
            };
            if let Some(p) = compiled {
                if verts == 0 {
                    continue;
                }
                non_compute_dirty = true;
                if force_early_z && !self.cache.is_vs_only(pso) {
                    self.stats.force_early_z_draws += 1;
                }
                if bound_pipeline != p {
                    unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p) };
                    bound_pipeline = p;
                    depth_bias_dirty = true;
                    depth_bounds_dirty = true;
                    eds_cache = None;
                }
                let is_mesh_pso = self.cache.is_mesh(pso);
                if eds_on {
                    let dyn_topo = if is_mesh_pso {
                        None
                    } else {
                        compiled_topology(topology, caps.0, caps.1).and_then(|(t, rect)| (!rect).then_some(t))
                    };
                    let want_eds = (pso, pass_formats.depth, dyn_topo);
                    if eds_cache != Some(want_eds) || depth_bias_dirty || depth_bounds_dirty || hud_mode {
                        let Some(st) = self.cache.state_of(pso) else {
                            self.stats.dropped_draws += 1;
                            continue;
                        };
                        unsafe {
                            pipeline::apply_eds_state(
                                &d,
                                cmd,
                                &st,
                                pass_formats.depth,
                                dyn_topo,
                                depth_bias,
                                depth_bounds,
                            );
                        }
                        if depth_bias_dirty && st.depth_bias && (depth_bias[0] != 0.0 || depth_bias[2] != 0.0) {
                            self.stats.depth_bias_binds += 1;
                        }
                        if depth_bounds_dirty && crate::pipeline::depth_bounds_on(&st) {
                            self.stats.depth_bounds_binds[0] += 1;
                            if depth_bounds != [0.0, 1.0] {
                                self.stats.depth_bounds_binds[1] += 1;
                            }
                        }
                        eds_cache = Some(want_eds);
                        depth_bias_dirty = false;
                        depth_bounds_dirty = false;
                    }
                } else if depth_bias_dirty || depth_bounds_dirty {
                    // Only legal for a pipeline that declares the dynamic state.
                    let st = self.cache.state_of(pso);
                    if depth_bias_dirty && st.is_some_and(|s| s.depth_bias) {
                        let clamp = if crate::pipeline::depth_bias_clamp_available() { depth_bias[1] } else { 0.0 };
                        unsafe { d.cmd_set_depth_bias(cmd, depth_bias[0], clamp, depth_bias[2]) };
                        if depth_bias[0] != 0.0 || depth_bias[2] != 0.0 {
                            self.stats.depth_bias_binds += 1;
                        }
                    }
                    if depth_bounds_dirty && st.is_some_and(|s| crate::pipeline::depth_bounds_on(&s)) {
                        unsafe { d.cmd_set_depth_bounds(cmd, depth_bounds[0], depth_bounds[1]) };
                        self.stats.depth_bounds_binds[0] += 1;
                        if depth_bounds != [0.0, 1.0] {
                            self.stats.depth_bounds_binds[1] += 1;
                        }
                    }
                    depth_bias_dirty = false;
                    depth_bounds_dirty = false;
                }
                if dyn_dirty || hud_mode {
                    let viewport = compiled_viewport(vp_state, scale, pass_extent, self.viewport_limits);
                    let scissor = compiled_scissor(sc_state, scale, pass_extent);
                    unsafe {
                        d.cmd_set_viewport(cmd, 0, &[viewport]);
                        d.cmd_set_scissor(cmd, 0, &[scissor]);
                    }
                    dyn_dirty = false;
                    hud_mode = false;
                }
                if abi.page_table_bda == 0 {
                    abi.page_table_bda = page_table_bda;
                }
                if let Some(m) = mesh_draw.take() {
                    if !is_mesh_pso {
                        self.stats.mesh_skipped[0] += 1;
                        continue;
                    }
                    if self.trace_draw_state {
                        let vp = compiled_viewport(vp_state, scale, pass_extent, self.viewport_limits);
                        let sc = compiled_scissor(sc_state, scale, pass_extent);
                        let st = self.cache.state_of(pso);
                        let what = match &m {
                            MeshDraw::Direct(g) => format!("direct {g:?}"),
                            MeshDraw::Indirect { args, count, .. } => format!("indirect args=0x{args:x} count={count}"),
                        };
                        eprintln!(
                            "[hamlet-vk]   mesh-draw pso=0x{pso:x} {what} pass={}x{} colors={:?} depth={:?} vp=[x {} y {} w {} h {} z {}..{}] (d3d {vp_state:?}) scissor=[{} {} {}x{}] (d3d {sc_state:?}) state={} sgprs={:x?}",
                            pass_extent.width, pass_extent.height, pass_formats.colors, pass_formats.depth,
                            vp.x, vp.y, vp.width, vp.height, vp.min_depth, vp.max_depth,
                            sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height,
                            st.map_or_else(|| "?".to_string(), |s| format!(
                                "cull={} ccw={} z={} zw={} zf={} zclip={} st={} blend0={}/{}/{}/{} wm={:x}",
                                s.cull_mode, s.front_counter_clockwise, s.depth_enable, s.depth_write, s.depth_func, s.depth_clip,
                                s.stencil_enable, s.blend.enable, s.blend.src, s.blend.dst, s.blend.op,
                                (0..8).map(|i| (s.blend_for(i).write_mask as u32 & 0xF) << (4 * i)).fold(0, |a, b| a | b)
                            )),
                            abi.user_sgprs
                        );
                    }
                    if self.trace_draw_state && self.trace_mesh_memory < 48 {
                        self.trace_mesh_memory += 1;
                        self.trace_mesh_tables(pso, &abi.user_sgprs);
                    }
                    self.record_mesh_draw(cmd, pso, &mut abi, m);
                    continue;
                }
                if is_mesh_pso {
                    // A VS-style draw with an NGG PSO bound: nothing to run it with.
                    self.stats.mesh_pso_plain_draws += 1;
                    continue;
                }
                if let Some((args, max_count, stride, indexed, count_args)) = indirect {
                    if mark_setup {
                        let m = self.mark_start(cmd, || format!("indirect-setup bound pso=0x{pso:x} pipeline={p:?}"));
                        self.mark_finish(cmd, m);
                    }
                    let sanitized = indirect_src.take();
                    self.record_draw_indirect(cmd, pso, &mut abi, index_buffer, args, max_count, stride, indexed, count_args, sanitized);
                    continue;
                }
                // Indexed: the title's index buffer is bound in place (its host range is imported
                // with INDEX_BUFFER usage). `vertexOffset` stays 0: the compiled vertex shader adds
                // the base vertex from s2 itself, exactly as for `DrawInstanced`'s start vertex.
                let ib = indexed_first.map(|first| {
                    let Some((addr, size, fmt)) = index_buffer else { return Err(0) };
                    let Some((ty, bytes)) = vk_index_type(fmt) else { return Err(1) };
                    let needed = (first as u64 + verts as u64) * bytes;
                    if needed > size as u64 {
                        return Err(2);
                    }
                    match self.resolve_gpu_buffer_range(addr, needed) {
                        Some((buf, off)) if off % bytes == 0 => Ok((buf, off, ty, first)),
                        _ => {
                            if self.stats.unindexed_reasons[3] < 4 {
                                eprintln!(
                                    "[hamlet-vk] index buffer 0x{addr:x} (+{needed} of {size} bytes, DXGI {fmt}) is not in imported host memory ({} regions)",
                                    self.host_mem.region_count()
                                );
                            }
                            Err(3)
                        }
                    }
                });
                let ib = match ib {
                    Some(Ok(b)) => {
                        self.stats.indexed_draws += 1;
                        Some(b)
                    }
                    Some(Err(reason)) => {
                        // No usable index buffer: drawn non-indexed (first `index_count` vertices).
                        self.stats.unindexed_fallbacks += 1;
                        self.stats.unindexed_reasons[reason] += 1;
                        None
                    }
                    None => None,
                };
                let slot = self.slot;
                let mark = self.markers.as_mut().map(|m| {
                    let n = m.start(cmd, slot, || format!("draw pso=0x{pso:x} verts={verts} instances={instances} indexed={} first={first_vertex} sgprs={:x?}", ib.is_some(), abi.user_sgprs));
                    (n, m.diag_bda(slot))
                });
                let mark = mark.map(|(n, diag)| {
                    abi.shader_id = n;
                    abi.diag_bda = diag;
                    n
                });
                unsafe {
                    d.cmd_push_constants(cmd, self.compiled_layout, abi_push_stages(), 0, abi.as_bytes());
                    match ib {
                        Some((buf, off, ty, first)) => {
                            d.cmd_bind_index_buffer(cmd, buf, off, ty);
                            d.cmd_draw_indexed(cmd, verts, instances, first, 0, first_instance);
                        }
                        None => d.cmd_draw(cmd, verts, instances, first_vertex, first_instance),
                    }
                }
                if let (Some(m), Some(n)) = (self.markers.as_ref(), mark) {
                    m.finish(cmd, slot, n);
                }
                self.stats.gpu_draws += 1;
                self.stats.compiled_draws += 1;
                if self.cache.is_vs_only(pso) {
                    self.stats.vs_only_draws += 1;
                }
                continue;
            }
            if indirect.is_some() || mesh_draw.is_some() {
                // No compiled pipeline: GPU-sourced counts cannot be shown as HUD tiles.
                if mesh_draw.is_some() {
                    self.stats.mesh_skipped[0] += 1;
                }
                self.stats.dropped_draws += 1;
                continue;
            }
            if !to_swapchain || tile >= MAX_HUD_DRAWS {
                if !to_swapchain {
                    self.stats.dropped_draws += 1;
                }
                continue;
            }
            if bound_pipeline != self.hud_pipeline {
                unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.hud_pipeline) };
                bound_pipeline = self.hud_pipeline;
                eds_cache = None;
            }
            if !hud_mode {
                unsafe {
                    d.cmd_set_viewport(cmd, 0, &[hud_viewport]);
                    d.cmd_set_scissor(cmd, 0, &[full_area]);
                }
                hud_mode = true;
            }
            let pc = hud_tile(tile, total_draws.min(MAX_HUD_DRAWS), verts, instances, pso);
            unsafe {
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, as_bytes(&pc));
                d.cmd_draw(cmd, 6, 1, 0, 0);
            }
            tile += 1;
            self.stats.gpu_draws += 1;
        }
        self.flush_pending_hw_blas(
            vk,
            cmd,
            &mut active,
            &mut pending_hw_blas,
            &mut pending_hw_blas_idx,
            &mut non_compute_dirty,
            &mut indirect_barrier_valid,
        );

        if swap.is_none() {
            // Flush-submit: no swapchain work at all.
            self.end_pass(cmd, &mut active);
            self.flush_deferred_rest(cmd);
            flush_compute_barrier(&d, cmd, &mut compute_dirty);
            self.targets.rest_all(cmd);
            self.storage_in_general = false;
            sparse_state.cur_cmd = cmd;
            return Ok(());
        }
        if let Some((src, rect)) = present.filter(|_| self.swapchain_blit) {
            self.end_pass(cmd, &mut active);
            self.flush_deferred_rest(cmd);
            flush_compute_barrier(&d, cmd, &mut compute_dirty);
            self.blit_to_swapchain(cmd, image, &mut sc_layout, src.key, rect);
            self.stats.blit_presents += 1;
        } else {
            // Heartbeat bar: sweeps once every 120 presented frames so liveness is visible.
            if active != Active::Swapchain {
                self.end_pass(cmd, &mut active);
                self.flush_deferred_rest(cmd);
                flush_compute_barrier(&d, cmd, &mut compute_dirty);
                self.begin_swapchain(cmd, image, view, &mut sc_layout, clear);
                active = Active::Swapchain;
            }
            unsafe {
                if bound_pipeline != self.hud_pipeline {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.hud_pipeline);
                }
                d.cmd_set_viewport(cmd, 0, &[hud_viewport]);
                d.cmd_set_scissor(cmd, 0, &[full_area]);
            }
            let t = (frame.index % 120) as f32 / 120.0;
            let pc = [-0.96, -0.97, -0.96 + 1.92 * t.max(0.01), -0.95, 0.92, 0.92, 0.95, 0.85];
            unsafe {
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, as_bytes(&pc));
                d.cmd_draw(cmd, 6, 1, 0, 0);
            }
            self.end_pass(cmd, &mut active);
        }
        if watch_on {
            self.end_pass(cmd, &mut active);
            if let Some((wci, kind, wpso)) = watch_disp.take() {
                let keys = self.watch_filter_keys("uav");
                self.watch_record(cmd, wci, kind, wpso, &keys);
            }
            if let Some((wci, kind, key, role)) = watch_aux.take() {
                self.watch_record(cmd, wci, kind, 0, &[(key, role.to_string())]);
            }
            if let Some((wci, kind, wpso)) = watch_pass.take()
                && let Some((colors, depth)) = bound.clone()
            {
                let mut keys: Vec<(u64, String)> = colors.iter().enumerate().filter(|(_, t)| t.key != 0).map(|(i, t)| (t.key, format!("rtv{i}"))).collect();
                keys.extend(depth.iter().filter(|t| t.key != 0).map(|t| (t.key, "dsv".to_string())));
                self.watch_record(cmd, wci, kind, wpso, &keys);
            }
            if let Some(w) = self.pixel_watch.as_mut() {
                w.end_frame(cmd);
                self.pixel_watch_pending = true;
            }
        }
        if swap.is_some() && self.pending_dump.is_none() && self.target_dump.as_ref().is_some_and(|c| c.wants(frame.index, self.first_3d_frame)) {
            self.record_target_dump(cmd, frame.index);
            if let Some(p) = self.pending_dump.as_mut() {
                eprintln!("[hamlet-vk] target dump f={}: {} mid-frame snapshots, {} MiB", frame.index, snap_items.len(), snap_bytes >> 20);
                p.items.extend(snap_items);
            }
        }
        self.flush_deferred_rest(cmd);
        self.targets.rest_all(cmd);
        self.storage_in_general = false;
        if barrier_stats_enabled()
            && (frame.index % 30 == 0 || self.first_3d_frame == Some(frame.index))
        {
            let bs = &self.barrier_stats;
            eprintln!(
                "[hamlet-vk] barrier-stats f={} pass_batched={} deferred_rebound={} deferred_rested={} copy_buf={}/{} copy_bc={}/{} depth_sync_b={} noop_rt={}",
                frame.index,
                bs.pass_transitions_batched,
                bs.pass_transitions_deferred_rebound,
                bs.pass_transitions_deferred_rested,
                bs.copy_buf_batches,
                bs.copy_buf_items,
                bs.copy_bc_batches,
                bs.copy_bc_items,
                bs.depth_sync_barriers,
                bs.noop_set_rt_skipped,
            );
        }
        if let Some(hud) = self.perf_hud.as_mut() {
            let draws_now = (self.stats.gpu_draws + self.stats.indirect_draws + self.stats.mesh_draws)
                .saturating_sub(draws_before) as u32;
            let disp_now = (self.stats.gpu_dispatches + self.stats.indirect_dispatches)
                .saturating_sub(dispatches_before) as u32;
            let cpu_ms = self.last_frame_cpu_ms;
            let (hw_rt_active, blas_count, tlas_count) = match self.hw_rt.as_ref() {
                Some(h) => (true, h.blas_count(), h.tlas_count()),
                None => (false, 0, 0),
            };
            let sample = crate::perf_hud::PerfHudSample {
                frame_index: frame.index,
                cpu_ms,
                draws: draws_now,
                dispatches: disp_now,
                hw_rt_active,
                blas_count,
                tlas_count,
                extent: self.extent,
            };
            hud.update_metrics(vk, &sample);
            hud.record_overlay(cmd, image, view, &mut sc_layout, self.hud_pipeline, self.layout, &sample);
        }
        if self.swapchain_readback && self.screenshot.as_ref().is_some_and(|s| s.wants_at(frame.index, self.first_3d_frame)) {
            self.record_capture(cmd, image, &mut sc_layout, frame.index);
        }
        swapchain_barrier(&d, cmd, image, sc_layout, vk::ImageLayout::PRESENT_SRC_KHR);
        sparse_state.cur_cmd = cmd;
        Ok(())
    }

    /// `HAMLET_SNAP_CMDS` (m6 p3h): copy every filtered target that holds defined contents
    /// into a host-visible buffer before command `ci`, and put it back in its layout.
    fn snapshot_targets(&mut self, cmd: vk::CommandBuffer, ci: usize, only: Option<&[u64]>, items: &mut Vec<crate::target_dump::DumpItem>, total: &mut u64) {
        self.flush_deferred_rest(cmd);
        let Some(cfg) = self.target_dump.clone() else { return };
        let d = self.device.clone();
        let mut keys = only.map_or_else(|| self.targets.keys(), |k| k.to_vec());
        keys.sort_unstable();
        keys.dedup();
        for k in keys {
            let Some(t) = self.targets.get(k) else { continue };
            if t.extent.width < cfg.min_width || t.extent.width > cfg.max_width || !t.transfer_src || t.layout == vk::ImageLayout::UNDEFINED {
                continue;
            }
            if !cfg.passes(k, t.desc.dxgi_format, t.format, t.extent.width, t.extent.height) {
                continue;
            }
            let Some(bpp) = crate::target_dump::copy_texel_bytes(t) else { continue };
            let bytes = t.extent.width as u64 * t.extent.height as u64 * bpp as u64;
            if *total + bytes > cfg.max_bytes {
                continue;
            }
            *total += bytes;
            let old = t.layout;
            self.targets.get_mut(k).unwrap().transition(&d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let t = self.targets.get(k).unwrap();
            match crate::target_dump::record_item(&d, &self.memory_properties, cmd, k, t, bpp) {
                Ok(mut it) => {
                    it.tag = format!("c{ci:05}_");
                    items.push(it);
                }
                Err(e) => eprintln!("[hamlet-vk] snapshot c{ci} key=0x{k:x}: {e:#}"),
            }
            self.targets.get_mut(k).unwrap().transition(&d, cmd, old);
        }
    }

    /// `HAMLET_DUMP_TARGETS`: copy every large target (end of frame `frame_index`) into
    /// host-visible buffers, written once the frame's fence signals.
    fn record_target_dump(&mut self, cmd: vk::CommandBuffer, frame_index: u64) {
        self.flush_deferred_rest(cmd);
        let Some(cfg) = self.target_dump.clone() else { return };
        let d = self.device.clone();
        let mut keys = self.targets.keys();
        keys.sort_unstable();
        let mut items = Vec::new();
        let mut total = 0u64;
        for k in keys {
            let Some(t) = self.targets.get(k) else { continue };
            if t.extent.width < cfg.min_width || t.extent.width > cfg.max_width || !t.transfer_src || t.layout == vk::ImageLayout::UNDEFINED || (cfg.depth_only && !t.is_depth()) {
                continue;
            }
            if !cfg.passes(k, t.desc.dxgi_format, t.format, t.extent.width, t.extent.height) {
                continue;
            }
            let Some(bpp) = crate::target_dump::copy_texel_bytes(t) else { continue };
            let mip_count = if cfg.dump_mips { t.mips.max(1) } else { 1 };
            let bytes = t.extent.width as u64 * t.extent.height as u64 * bpp as u64;
            if total + bytes > cfg.max_bytes {
                eprintln!("[hamlet-vk] target dump f={frame_index}: byte cap reached, key=0x{k:x} and later skipped");
                break;
            }
            self.targets.get_mut(k).unwrap().transition(&d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let t = self.targets.get(k).unwrap();
            if cfg.dump_mips {
                for mip in 0..mip_count {
                    let mw = (t.extent.width >> mip).max(1) as u64;
                    let mh = (t.extent.height >> mip).max(1) as u64;
                    let mbytes = mw * mh * bpp as u64;
                    if total + mbytes > cfg.max_bytes {
                        break;
                    }
                    total += mbytes;
                    match crate::target_dump::record_mip_item(&d, &self.memory_properties, cmd, k, t, bpp, mip) {
                        Ok(it) => items.push(it),
                        Err(e) => eprintln!("[hamlet-vk] target dump f={frame_index} key=0x{k:x} mip={mip}: {e:#}"),
                    }
                }
            } else {
                total += bytes;
                match crate::target_dump::record_item(&d, &self.memory_properties, cmd, k, t, bpp) {
                    Ok(it) => items.push(it),
                    Err(e) => eprintln!("[hamlet-vk] target dump f={frame_index} key=0x{k:x}: {e:#}"),
                }
            }
            if cfg.dump_stencil && t.is_depth() && t.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                let sbytes = t.extent.width as u64 * t.extent.height as u64;
                if total + sbytes <= cfg.max_bytes {
                    total += sbytes;
                    match crate::target_dump::record_stencil_item(&d, &self.memory_properties, cmd, k, t) {
                        Ok(it) => items.push(it),
                        Err(e) => eprintln!("[hamlet-vk] target stencil dump f={frame_index} key=0x{k:x}: {e:#}"),
                    }
                }
            }
        }
        // m6 p3i: `HAMLET_DUMP_VOLUMES=<w>x<h>x<d>[,..]`: whole volume images of those extents
        // (slices stacked: the file is `w x (h * d)`).
        let vol_ext: Vec<[u32; 3]> = std::env::var("HAMLET_DUMP_VOLUMES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|t| {
                let v: Vec<u32> = t.trim().split('x').filter_map(|x| x.parse().ok()).collect();
                (v.len() == 3).then(|| [v[0], v[1], v[2]])
            })
            .collect();
        if !vol_ext.is_empty() {
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre)) };
            for k in self.volumes.keys() {
                let Some(v) = self.volumes.get(k) else { continue };
                let (w, h, dep) = (v.desc.width, v.desc.height, v.desc.depth);
                if !vol_ext.contains(&[w, h, dep]) {
                    continue;
                }
                let Some(bpp) = format_texel_bytes(v.format) else { continue };
                let bytes = w as u64 * h as u64 * dep as u64 * bpp as u64;
                let info = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
                let Ok(buffer) = (unsafe { d.create_buffer(&info, None) }) else { continue };
                let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
                let props = &self.memory_properties;
                let ty = (0..props.memory_type_count).find(|&i| {
                    reqs.memory_type_bits & (1 << i) != 0
                        && props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                });
                let Some(ty) = ty else {
                    unsafe { d.destroy_buffer(buffer, None) };
                    continue;
                };
                let Ok(memory) = (unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty), None) }) else {
                    unsafe { d.destroy_buffer(buffer, None) };
                    continue;
                };
                if unsafe { d.bind_buffer_memory(buffer, memory, 0) }.is_err() {
                    unsafe {
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                    }
                    continue;
                }
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: dep });
                unsafe { d.cmd_copy_image_to_buffer(cmd, v.image, vk::ImageLayout::GENERAL, buffer, &[region]) };
                items.push(crate::target_dump::DumpItem { key: k, buffer, memory, bytes, width: w, height: h * dep, format: v.format, dxgi: v.desc.dxgi_format, tag: "vol_".into(), mip: None });
            }
        }
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host)) };
        eprintln!("[hamlet-vk] target dump f={frame_index}: {} targets, {} MiB recorded", items.len(), total >> 20);
        self.pending_dump = Some(crate::target_dump::PendingDump { frame: frame_index, items });
    }

    /// Targets (matching `HAMLET_PIXEL_WATCH_FILTER`; none without a filter) a dispatch may
    /// have written, as `(key, role)`.
    fn watch_filter_keys(&self, role: &str) -> Vec<(u64, String)> {
        let Some(w) = self.pixel_watch.as_ref() else { return Vec::new() };
        if w.cfg.filter.is_empty() {
            return Vec::new();
        }
        let mut keys = self.targets.keys();
        keys.sort_unstable();
        keys.into_iter().map(|k| (k, role.to_string())).collect()
    }

    /// Record the watched texels of `keys` after command `ci` (the open pass is already closed).
    fn watch_record(&mut self, cmd: vk::CommandBuffer, ci: usize, kind: &str, pso: usize, keys: &[(u64, String)]) {
        self.flush_deferred_rest(cmd);
        let seq = self.markers.as_ref().map(|m| m.next_work(self.slot).saturating_sub(1)).filter(|&n| n > 0);
        if let Some(w) = self.pixel_watch.as_mut() {
            w.record(cmd, &mut self.targets, ci, seq, kind, pso, keys);
        }
    }

    /// Write `pixel_watch.json` of the frame guarded by `fence` (waits for it).
    fn finish_pixel_watch(&mut self, fence: vk::Fence) {
        self.pixel_watch_pending = false;
        let Some(mut pw) = self.pixel_watch.take() else { return };
        if let Err(e) = unsafe { self.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) } {
            eprintln!("[hamlet-vk] pixel watch f={} failed: fence: {e}", pw.frame);
        } else {
            // `self.slot` already advanced: the recorded frame used the slot before it.
            let slot = (self.slot + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT;
            let markers = self.markers.as_ref();
            match pw.finish(&|n| markers.and_then(|m| m.work_text(slot, n))) {
                Ok(p) => eprintln!("[hamlet-vk] pixel watch f={} -> {} ({} entries, {} dropped)", pw.frame, p.display(), pw.entries.len(), pw.dropped),
                Err(e) => eprintln!("[hamlet-vk] pixel watch f={} failed: {e:#}", pw.frame),
            }
        }
        self.pixel_watch = Some(pw);
    }

    /// Write the target dump recorded into the frame guarded by `fence` (waits for it).
    fn finish_target_dump(&mut self, fence: vk::Fence) {
        let Some(dump) = self.pending_dump.take() else { return };
        let d = self.device.clone();
        if let Err(e) = unsafe { d.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) } {
            eprintln!("[hamlet-vk] target dump f={} failed: fence: {e}", dump.frame);
            self.pending_dump = Some(dump);
            return;
        }
        let frame = dump.frame;
        if let Some(cfg) = self.target_dump.as_ref() {
            crate::target_dump::finish(&d, cfg, dump);
        }
        for (desc, args, dwords, count) in std::mem::take(&mut self.probe_args) {
            let stride_words = desc.split("stride=").nth(1).and_then(|t| t.split(' ').next()).and_then(|t| t.parse::<u64>().ok()).unwrap_or(0) / 4;
            let vals: Vec<String> = (0..count.max(1) as u64)
                .map(|i| trace_read_u32s(args + i * stride_words * 4, dwords as usize).map_or("?".into(), |v| format!("{v:?}")))
                .collect();
            eprintln!("[hamlet-vk] probe-args f={frame} {desc} args=0x{args:x} gpu={}", vals.join(" "));
        }
    }

    /// Copy the finished swapchain image into a host-visible buffer (screenshot frame).
    fn record_capture(&mut self, cmd: vk::CommandBuffer, image: vk::Image, sc_layout: &mut vk::ImageLayout, frame_index: u64) {
        let d = self.device.clone();
        let size = self.extent.width as u64 * self.extent.height as u64 * 4;
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let Ok(buffer) = (unsafe { d.create_buffer(&buf_info, None) }) else {
            eprintln!("[hamlet-vk] screenshot: vkCreateBuffer failed");
            return;
        };
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let memory = match self.capture_alloc(reqs) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[hamlet-vk] screenshot: {e:#}");
                unsafe { d.destroy_buffer(buffer, None) };
                return;
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            eprintln!("[hamlet-vk] screenshot: vkBindBufferMemory failed: {e}");
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return;
        }
        swapchain_barrier(&d, cmd, image, *sc_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        *sc_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 });
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe {
            d.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region]);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        }
        let slot = self.slot;
        if let Some(old) = self.slot_captures.get_mut(slot).and_then(Option::take) {
            unsafe {
                d.destroy_buffer(old.buffer, None);
                d.free_memory(old.memory, None);
            }
        }
        if let Some(cell) = self.slot_captures.get_mut(slot) {
            *cell = Some(crate::screenshot::PendingCapture {
                buffer,
                memory,
                extent: (self.extent.width, self.extent.height),
                format: self.format.format,
                frame_index,
            });
        } else {
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
        }
    }

    fn capture_alloc(&self, reqs: vk::MemoryRequirements) -> Result<vk::DeviceMemory> {
        let props = &self.memory_properties;
        let ty = (0..props.memory_type_count)
            .find(|&i| {
                reqs.memory_type_bits & (1 << i) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .context("no host-visible coherent memory type for the screenshot buffer")?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty);
        unsafe { self.device.allocate_memory(&alloc, None) }.context("vkAllocateMemory (screenshot)")
    }

    /// Retire any screenshot readback previously recorded into `slot` (caller already waited on
    /// `slot`'s fence or `device_wait_idle()`). Maps, copies pixels, frees the Vulkan buffer and
    /// memory immediately, and offloads BMP encoding/disk I/O to a background thread.
    fn retire_capture_slot(&mut self, slot: usize) {
        self.capture_threads.retain(|h| !h.is_finished());
        let Some(c) = self.slot_captures.get_mut(slot).and_then(Option::take) else { return };
        let d = self.device.clone();
        let copy_res = (|| -> Result<(std::path::PathBuf, Vec<u8>)> {
            let (w, h) = c.extent;
            let mut px = vec![0u8; w as usize * h as usize * 4];
            unsafe {
                let p = crate::own_ranges::map(&d, c.memory, px.len() as u64, "screenshot")?;
                std::ptr::copy_nonoverlapping(p.cast::<u8>(), px.as_mut_ptr(), px.len());
                crate::own_ranges::unmap(&d, c.memory);
            }
            let cfg = self.screenshot.as_ref().context("screenshot config vanished")?;
            let path = cfg.path_for(c.frame_index);
            Ok((path, px))
        })();
        unsafe {
            d.destroy_buffer(c.buffer, None);
            d.free_memory(c.memory, None);
        }
        match copy_res {
            Ok((path, px)) => {
                self.stats.screenshots += 1;
                let (w, h) = c.extent;
                let fmt = c.format;
                let frame_index = c.frame_index;
                match std::thread::Builder::new()
                    .name(format!("hamlet-shot-{frame_index}"))
                    .spawn(move || match crate::screenshot::write_bmp(&path, w, h, fmt, &px) {
                        Ok(stats) => eprintln!("[hamlet-vk] screenshot frame {frame_index}: {stats} -> {}", path.display()),
                        Err(e) => eprintln!("[hamlet-vk] screenshot frame {frame_index} failed: {e:#}"),
                    }) {
                    Ok(handle) => self.capture_threads.push(handle),
                    Err(e) => eprintln!("[hamlet-vk] screenshot frame {frame_index} writer thread spawn failed: {e}"),
                }
            }
            Err(e) => eprintln!("[hamlet-vk] screenshot frame {} failed: {e:#}", c.frame_index),
        }
    }

    /// Blit colour target `key` (source rect `rect`) onto the whole swapchain image.
    fn blit_to_swapchain(&mut self, cmd: vk::CommandBuffer, image: vk::Image, sc_layout: &mut vk::ImageLayout, key: u64, rect: [i32; 4]) {
        self.flush_deferred_rest(cmd);
        let d = self.device.clone();
        let Some(t) = self.targets.get_mut(key) else { return };
        let Some(src) = present_src_rect(rect, t.extent) else { return };
        t.transition(&d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        swapchain_barrier(&d, cmd, image, *sc_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        *sc_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let dst = [
            vk::Offset3D::default(),
            vk::Offset3D { x: self.extent.width as i32, y: self.extent.height as i32, z: 1 },
        ];
        let region = vk::ImageBlit::default().src_subresource(layers).src_offsets(src).dst_subresource(layers).dst_offsets(dst);
        unsafe {
            d.cmd_blit_image(
                cmd,
                t.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
                vk::Filter::LINEAR,
            )
        };
        let rest = t.resting_layout();
        t.transition(&d, cmd, rest);
    }
}

/// Grid of one compiled dispatch.
#[derive(Clone, Copy)]
enum DispatchSize {
    Groups([u32; 3]),
    /// `ExecuteIndirect`: `max_count` group-count triples `stride` bytes apart at host `args`.
    Indirect { args: u64, max_count: u32, stride: u32 },
}

/// Result of pre-sanitizing one indirect graphics command before a render pass.
enum SanitizedSlot {
    Ready(vk::Buffer, u64, u32),
    Unresolved,
    RingFull,
}

/// `HAMLET_PRESANITIZE_BATCH=0` disables batching multiple indirect draws into one pre-pass
/// sanitizer batch (A/B toggle for intra-pass UAV -> indirect-argument writes).
fn presanitize_batch_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_PRESANITIZE_BATCH").is_ok_and(|v| v == "0"))
}

/// Commands that must stop [`VkPresenter::pre_sanitize_graphics_run`] so a later indirect draw
/// is never sanitized ahead of a barrier, compute/copy pass, clear, or render-target switch.
fn graphics_run_breaks(c: &RecordedCmd) -> bool {
    matches!(
        c,
        RecordedCmd::Dispatch { .. }
            | RecordedCmd::DispatchIndirect { .. }
            | RecordedCmd::CopyBuffer { .. }
            | RecordedCmd::CopyImage { .. }
            | RecordedCmd::CopyImageToBuffer { .. }
            | RecordedCmd::CopyImageToBc { .. }
            | RecordedCmd::CopyBcImage { .. }
            | RecordedCmd::SyncDepthStorage { .. }
            | RecordedCmd::RemapGuestPages { .. }
            | RecordedCmd::UpdatePageTableEntries(_)
            | RecordedCmd::RefitBlasBatch(_)
            | RecordedCmd::RefitTlasBatch(_)
            | RecordedCmd::HwRtCopyBlas { .. }
            | RecordedCmd::HwRtBuildTlas(_)
            | RecordedCmd::ResolveQueryData { query_type: 0 | 1, .. }
            | RecordedCmd::GpuBarrier
            | RecordedCmd::ComputeBarrier
            | RecordedCmd::SetRenderTargets { .. }
            | RecordedCmd::ClearTarget { .. }
            | RecordedCmd::ClearDepthStencil { .. }
            | RecordedCmd::ClearRenderTarget { .. }
    )
}

/// Whether compute dispatch barriers are driven by the title's D3D12 `Barrier` /
/// `ResourceBarrier` calls (default ON; `HAMLET_TITLE_BARRIERS=0` restores per-dispatch
/// `ALL_COMMANDS` drains).
fn title_barriers_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_TITLE_BARRIERS").map(|v| v != "0").unwrap_or(true))
}

/// Emit a single `COMPUTE -> ALL_COMMANDS` memory barrier if compute dispatches have written
/// since the last compute flush.
fn flush_compute_barrier(d: &ash::Device, cmd: vk::CommandBuffer, compute_dirty: &mut bool) {
    if !*compute_dirty {
        return;
    }
    *compute_dirty = false;
    let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(rw)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// Every earlier write (compute shaders filling argument buffers through their device address,
/// transfers) before the indirect-argument fetch of the next draw.
fn indirect_read_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
        .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// Build a narrow Sync2 swapchain-image layout transition barrier whose `UNDEFINED` source stage
/// matches `present_frame`'s `image_available` wait stage (`BLIT | COLOR_ATTACHMENT_OUTPUT`).
fn swapchain_barrier_info(
    image: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    let (src_stage, src_access) = match from {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::NONE,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::BLIT,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    };
    let (dst_stage, dst_access) = match to {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::BLIT,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::PRESENT_SRC_KHR => (
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    };
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range())
}

/// Narrow swapchain-image layout transition.
fn swapchain_barrier(d: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout) {
    let b = [swapchain_barrier_info(image, from, to)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// Dark slate, used when the title recorded no clear this frame.
pub const FALLBACK_CLEAR: [f32; 4] = [0.08, 0.10, 0.14, 1.0];

fn as_bytes(pc: &[f32; 8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(pc.as_ptr() as *const u8, size_of::<[f32; 8]>()) }
}

/// Push constants `{rect (x0,y0,x1,y1) in NDC, rgba}` for HUD tile `i` of `n`: tiles fill a
/// strip along the bottom of the window, height ~ log2(vertex count), colour keyed by PSO.
fn hud_tile(i: usize, n: usize, verts: u32, instances: u32, pso: usize) -> [f32; 8] {
    const COLS: usize = 64;
    let cols = n.clamp(1, COLS);
    let row = i / COLS;
    let col = i % COLS;
    let width = 1.92 / cols as f32;
    let x0 = -0.96 + col as f32 * width;
    let x1 = x0 + width * 0.85;
    let mag = ((verts.max(1) as f32).log2() / 20.0 + (instances.max(1) as f32).log2() / 40.0).clamp(0.05, 1.0);
    let base = 0.92 - row as f32 * 0.32;
    let y0 = base - 0.30 * mag;
    let h = (pso as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((pso as u64) >> 29);
    let ch = |s: u32| 0.35 + 0.65 * (((h >> s) & 0xFF) as f32 / 255.0);
    [x0, y0, x1, base, ch(8), ch(24), ch(40), 0.9]
}

#[cfg(windows)]
fn os_commit_summary() -> String {
    #[repr(C)]
    #[derive(Default)]
    struct PerfInfo {
        cb: u32,
        commit_total: usize,
        commit_limit: usize,
        commit_peak: usize,
        physical_total: usize,
        physical_available: usize,
        system_cache: usize,
        kernel_total: usize,
        kernel_paged: usize,
        kernel_nonpaged: usize,
        page_size: usize,
        handle_count: u32,
        process_count: u32,
        thread_count: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetPerformanceInfo(info: *mut PerfInfo, cb: u32) -> i32;
    }
    let mut p = PerfInfo { cb: size_of::<PerfInfo>() as u32, ..Default::default() };
    if unsafe { K32GetPerformanceInfo(&mut p, p.cb) } != 0 {
        let ps = p.page_size as u64;
        format!(
            "sys_commit={}/{}MiB phys_avail={}MiB",
            (p.commit_total as u64).saturating_mul(ps) >> 20,
            (p.commit_limit as u64).saturating_mul(ps) >> 20,
            (p.physical_available as u64).saturating_mul(ps) >> 20,
        )
    } else {
        "sys_commit=err".to_string()
    }
}

#[cfg(not(windows))]
fn os_commit_summary() -> String {
    "sys_commit=n/a".to_string()
}

impl Drop for VkPresenter {
    fn drop(&mut self) {
        crate::bvh_refit::set_gpu_bvh_refit_live(false);
        if self.cache.builds > 0 || self.cache.dedup_hits > 0 {
            let (blocks, peak_blocks, freed_blocks, suballoc, dedicated, rebar) =
                self.bindless.as_ref().map_or((0, 0, 0, 0, 0, false), |b| b.vram_pool_stats());
            eprintln!(
                "[hamlet-vk] Sprint1Totals: eds={} unique_gfx_pso={} dedup_hits={} vram_pool={{blocks={} peak={} freed={} suballoc={} dedicated={} rebar={}}} host_imports={{{}}}",
                pipeline::eds_enabled(),
                self.cache.built_len(),
                self.cache.dedup_hits,
                blocks,
                peak_blocks,
                freed_blocks,
                suballoc,
                dedicated,
                rebar,
                self.host_mem.summary_line()
            );
        }
        let ms = self.vram_mirror.stats();
        if ms.enabled || ms.rebar_slabs > 0 || ms.spill_slabs > 0 || ms.direct_writes > 0 {
            eprintln!("{}", ms.format_totals());
        }
        if let Some(pt) = self.page_table.as_ref() {
            eprintln!("{}", pt.sparse_va_stats(Some(&self.vram_mirror)).format_totals());
        }
        if let Some(h) = self.hw_rt.as_ref() {
            let s = h.stats;
            let m = h.mem_stats();
            eprintln!(
                "[hamlet-vk] HwRtTotals: blas_builds={} blas_rebuilds={} blas_copies={} tlas_builds={} tlas_reuses={} inst_resolved={} inst_missing={} as_slabs={}({}/{}/{}) leaf_slabs={} compacted={} saved_mib={} evict_unmap={} evict_idle={} vram_mib={} blas_calls={} blas_gpu_upd={} blas_gpu_skip={}",
                s.blas_builds,
                s.blas_rebuilds,
                s.blas_copies,
                s.tlas_builds,
                s.tlas_buf_reuses,
                s.tlas_instances_resolved,
                s.tlas_instances_missing_blas,
                s.as_slabs,
                m.transient_as_slabs,
                m.compact_as_slabs,
                m.dynamic_as_slabs,
                s.leaf_slabs,
                s.blas_compacted,
                s.compact_saved_bytes >> 20,
                s.blas_evicted_unmap,
                s.blas_evicted_idle,
                m.total_vram_bytes() >> 20,
                s.blas_build_calls,
                s.blas_gpu_updates,
                s.blas_gpu_update_skipped,
            );
        }
        eprintln!(
            "[hamlet-vk] TargetPoolTotals: live={} deferred={} lazy_mat={} retired_pending={} retired_freed={} vram_mib={}",
            self.targets.len(),
            self.deferred_targets.len(),
            self.lazy_materialized,
            self.targets.retired_len(),
            self.targets.retired_freed,
            self.targets.vram_bytes() >> 20,
        );
        // Destroy sparse VA chunk buffers before `vram_mirror.destroy()` frees their bound native
        // `VkDeviceMemory` slabs (preserves Vulkan teardown order under `Validation=1`).
        let _ = self.page_table.take();
        self.vram_mirror.destroy();
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(t) = self.timeline.take() {
                t.destroy();
            }
            if let Some(t) = self.sparse_timeline.take() {
                t.destroy();
            }
            for (b, m, _) in self.depth_copy_scratch.drain(..) {
                if b != vk::Buffer::null() {
                    self.device.destroy_buffer(b, None);
                }
                if m != vk::DeviceMemory::null() {
                    self.device.free_memory(m, None);
                }
            }
            if let Some(dump) = self.pending_dump.take() {
                crate::target_dump::abandon(&self.device, dump);
            }
            // Device is idle: flush any remaining per-slot screenshot readbacks so last-frame
            // captures are never dropped on exit, then join all background BMP writer threads.
            for s in 0..self.slot_captures.len() {
                self.retire_capture_slot(s);
            }
            for handle in self.capture_threads.drain(..) {
                let _ = handle.join();
            }
            for p in self.pool.shutdown() {
                self.device.destroy_pipeline(p, None);
            }
            self.volumes.destroy_all();
            self.cache.destroy_pipelines(&self.device);
            self.compute.destroy_pipelines(&self.device);
            if let Some(h) = self.hw_rt.take() {
                let s = h.stats;
                let m = h.mem_stats();
                eprintln!(
                    "[hamlet-vk] HwRtTotals(final): blas_builds={} blas_rebuilds={} blas_copies={} tlas_builds={} tlas_reuses={} inst_resolved={} inst_missing={} live_blas={} live_tlas={} as_slabs={}({}/{}/{}) leaf_slabs={} compacted={} saved_mib={} evict_unmap={} evict_idle={} vram_mib={} blas_calls={} blas_gpu_upd={} blas_gpu_skip={}",
                    s.blas_builds,
                    s.blas_rebuilds,
                    s.blas_copies,
                    s.tlas_builds,
                    s.tlas_buf_reuses,
                    s.tlas_instances_resolved,
                    s.tlas_instances_missing_blas,
                    h.blas_count(),
                    h.tlas_count(),
                    s.as_slabs,
                    m.transient_as_slabs,
                    m.compact_as_slabs,
                    m.dynamic_as_slabs,
                    s.leaf_slabs,
                    s.blas_compacted,
                    s.compact_saved_bytes >> 20,
                    s.blas_evicted_unmap,
                    s.blas_evicted_idle,
                    m.total_vram_bytes() >> 20,
                    s.blas_build_calls,
                    s.blas_gpu_updates,
                    s.blas_gpu_update_skipped,
                );
                drop(h);
            }
            drop(self.perf_hud.take());
            if self.hud_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.hud_pipeline, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                self.device.destroy_pipeline_layout(self.layout, None);
            }
            if self.compiled_layout != vk::PipelineLayout::null() {
                self.device.destroy_pipeline_layout(self.compiled_layout, None);
            }
            if self.oneoff_pool != vk::CommandPool::null() {
                self.device.destroy_command_pool(self.oneoff_pool, None);
            }
            for f in self.frames.drain(..) {
                self.device.destroy_fence(f.in_flight, None);
                self.device.destroy_semaphore(f.image_available, None);
                self.device.destroy_command_pool(f.pool, None);
            }
            for qp in self.query_pools.drain(..) {
                self.device.destroy_query_pool(qp, None);
            }
        }
        self.destroy_swapchain_views();
        unsafe {
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            }
            self.surface_fn.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod p0_p1_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn graphics_run_breaks_stops_on_barriers_clears_and_rt_switches() {
        assert!(graphics_run_breaks(&RecordedCmd::ComputeBarrier));
        assert!(graphics_run_breaks(&RecordedCmd::GpuBarrier));
        assert!(graphics_run_breaks(&RecordedCmd::SetRenderTargets { colors: Vec::new(), depth: None }));
        assert!(graphics_run_breaks(&RecordedCmd::ClearRenderTarget { rgba: [0.0; 4] }));
        assert!(graphics_run_breaks(&RecordedCmd::ClearTarget {
            target: crate::frame::RenderTargetDesc::default(),
            rgba_bits: [0; 4],
            rects: Vec::new(),
        }));
        assert!(graphics_run_breaks(&RecordedCmd::ClearDepthStencil {
            target: crate::frame::RenderTargetDesc::default(),
            flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        }));
        assert!(!graphics_run_breaks(&RecordedCmd::SetPipelineState(1)));
        assert!(!graphics_run_breaks(&RecordedCmd::SetIndexBuffer { buffer_location: 0, size_in_bytes: 0, format: 0 }));
        assert!(!graphics_run_breaks(&RecordedCmd::DrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }));
        assert!(!graphics_run_breaks(&RecordedCmd::DrawIndirect {
            args: 0x1000,
            max_count: 1,
            stride: 16,
            indexed: false,
            count_args: 0,
        }));
    }

    #[test]
    fn weak_graphics_program_drops_spirv_and_reloads_on_second_variant() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let props = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) };
        let mut pool = CompilePool::new(&vk.device, DeviceIdentity::of(&props), None).unwrap();
        let pcr = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 32,
        }];
        let layout = unsafe { vk.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None) }.unwrap();
        let vs_words = crate::spirv::hud_vertex_shader();
        let fs_words = crate::spirv::hud_fragment_shader();
        let vs_arc = Arc::new(vs_words.clone());
        let fs_arc = Arc::new(fs_words.clone());
        let vs_weak = Arc::downgrade(&vs_arc);
        let fs_weak = Arc::downgrade(&fs_arc);
        let reloads = Arc::new(AtomicUsize::new(0));
        let reloads_cb = Arc::clone(&reloads);
        let reload: SpirvPairReloader = Box::new(move || {
            reloads_cb.fetch_add(1, Ordering::Relaxed);
            Some((Arc::new(vs_words.clone()), Arc::new(fs_words.clone())))
        });

        let mut cache = ShaderPipelineCache::default();
        cache.insert_shared_weak(0x1234, &vs_arc, &fs_arc, GraphicsState::default(), false, Some(reload));
        drop(vs_arc);
        drop(fs_arc);
        assert_eq!(vs_weak.strong_count(), 0);
        assert_eq!(fs_weak.strong_count(), 0);

        let pass1 = PassFormats { colors: vec![vk::Format::B8G8R8A8_UNORM], depth: vk::Format::UNDEFINED };
        let key1 = PipelineKey { pso: 0x1234, topology: vk::PrimitiveTopology::TRIANGLE_LIST, rect_list: false, force_early_z: false, pass: pass1 };
        assert!(matches!(cache.lookup_key(&mut pool, layout, key1, true), Lookup::Pending(_)));
        assert_eq!(reloads.load(Ordering::Relaxed), 1);

        let pass2 = PassFormats { colors: vec![vk::Format::R16G16B16A16_SFLOAT], depth: vk::Format::UNDEFINED };
        let key2 = PipelineKey { pso: 0x1234, topology: vk::PrimitiveTopology::TRIANGLE_LIST, rect_list: false, force_early_z: false, pass: pass2 };
        assert!(matches!(cache.lookup_key(&mut pool, layout, key2, true), Lookup::Pending(_)));
        assert_eq!(reloads.load(Ordering::Relaxed), 2);

        for p in pool.shutdown() {
            unsafe { vk.device.destroy_pipeline(p, None) };
        }
        cache.destroy_pipelines(&vk.device);
        unsafe { vk.device.destroy_pipeline_layout(layout, None) };
    }

    #[test]
    fn occlusion_query_ring_retains_n_minus_2_3_and_exceeds_2048_capacity() {
        let mut ring = OcclusionQueryRing::new();
        // Record 4 consecutive frames on 4 separate heaps (matching the title's 4 occlusion heaps).
        for f in 0..4u64 {
            let (pool_slot, need_b) = ring.begin_frame();
            assert_eq!(pool_slot, f as usize);
            assert!(!need_b);
            let heap = 0x1000 + f * 0x100;
            ring.begin_query(heap, 7, true);
            let (alloc_pool, q_idx, precise) = ring.alloc_vk_slot().expect("slot available");
            assert_eq!((alloc_pool, q_idx, precise), (f as usize, 0, true));
            assert_eq!(ring.end_query(heap, 7), Some((f as usize, 0)));
        }
        // Frame 4: N-2 (heap 2), N-3 (heap 1), and N-4 (heap 0) MUST all still resolve cleanly!
        let (p4, _) = ring.begin_frame();
        assert_eq!(p4, 4);
        assert!(!ring.needs_barrier[0], "slot 0 has no cross-frame resolve barrier before lookup");
        assert!(!ring.needs_barrier[1], "slot 1 has no cross-frame resolve barrier before lookup");
        assert!(!ring.needs_barrier[2], "slot 2 has no cross-frame resolve barrier before lookup");
        assert_eq!(ring.lookup_for_resolve(0x1200, 7), Some((2, 0, false))); // N-2
        assert_eq!(ring.lookup_for_resolve(0x1100, 7), Some((1, 0, false))); // N-3
        assert_eq!(ring.lookup_for_resolve(0x1000, 7), Some((0, 0, false))); // N-4
        assert!(ring.needs_barrier[0], "cross-frame resolve of slot 0 must set needs_barrier[0]");
        assert!(ring.needs_barrier[1], "cross-frame resolve of slot 1 must set needs_barrier[1]");
        assert!(ring.needs_barrier[2], "cross-frame resolve of slot 2 must set needs_barrier[2]");
        // Record 2,460 queries (> old 2048 cap!) in a single frame and resolve index 2459.
        for i in 0..2460u32 {
            ring.begin_query(0x2000, i, true);
            let (ap, q, _) = ring.alloc_vk_slot().expect("capacity >= 2460");
            assert_eq!((ap, q), (4, i));
            ring.end_query(0x2000, i);
        }
        assert_eq!(ring.lookup_for_resolve(0x2000, 2459), Some((4, 2459, false)));
        // Advance frames 5, 6, 7 (slots 5, 6, 7): heap 0 (slot 0) is still retained at N-7.
        for _ in 5..8 {
            ring.begin_frame();
        }
        assert_eq!(ring.lookup_for_resolve(0x1000, 7), Some((0, 0, false)));
        // Frame 8 recycles slot 0: evicts slot 0 (N-8) and reports needs_barrier=true from cross-frame resolve!
        let (p8, need_b) = ring.begin_frame();
        assert_eq!(p8, 0);
        assert!(need_b, "cross-frame resolve of slot 0 must request reset barrier on reuse");
        assert_eq!(ring.lookup_for_resolve(0x1000, 7), None);
        // Meanwhile frame 4's index 2459 (slot 4, N-4) is still intact!
        assert_eq!(ring.lookup_for_resolve(0x2000, 2459), Some((4, 2459, false)));
    }

    #[test]
    fn ranges_overlap_and_present_mode_selection() {
        assert!(!ranges_overlap(0x1000, 0, 0x1000, 64));
        assert!(!ranges_overlap(0x1000, 64, 0x1040, 64));
        assert!(!ranges_overlap(0x1040, 64, 0x1000, 64));
        assert!(ranges_overlap(0x1000, 64, 0x103f, 16));
        assert!(ranges_overlap(u64::MAX - 8, 16, u64::MAX - 4, 8));

        let all = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE];
        assert_eq!(select_present_mode_from(&all, None, None).unwrap(), vk::PresentModeKHR::FIFO);
        assert_eq!(select_present_mode_from(&all, None, Some("0")).unwrap(), vk::PresentModeKHR::MAILBOX);
        assert_eq!(select_present_mode_from(&all, Some("immediate"), None).unwrap(), vk::PresentModeKHR::IMMEDIATE);
        assert_eq!(select_present_mode_from(&all, Some("mailbox"), None).unwrap(), vk::PresentModeKHR::MAILBOX);
        assert_eq!(select_present_mode_from(&all, Some("fifo"), Some("0")).unwrap(), vk::PresentModeKHR::FIFO);

        let no_mailbox = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE];
        assert_eq!(select_present_mode_from(&no_mailbox, None, Some("0")).unwrap(), vk::PresentModeKHR::IMMEDIATE);
        assert_eq!(select_present_mode_from(&no_mailbox, Some("mailbox"), None).unwrap(), vk::PresentModeKHR::IMMEDIATE);

        let fifo_only = [vk::PresentModeKHR::FIFO];
        assert_eq!(select_present_mode_from(&fifo_only, None, Some("0")).unwrap(), vk::PresentModeKHR::FIFO);
    }

    #[test]
    fn swapchain_barrier_uses_narrow_stages() {
        let img = vk::Image::null();
        let wait_mask = vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;

        let b_blit = swapchain_barrier_info(img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        assert_eq!(b_blit.src_stage_mask, wait_mask);
        assert_eq!(b_blit.src_access_mask, vk::AccessFlags2::NONE);
        assert_eq!(b_blit.dst_stage_mask, vk::PipelineStageFlags2::BLIT);
        assert_eq!(b_blit.dst_access_mask, vk::AccessFlags2::TRANSFER_WRITE);

        let b_present = swapchain_barrier_info(img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
        assert_eq!(b_present.src_stage_mask, vk::PipelineStageFlags2::BLIT);
        assert_eq!(b_present.src_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
        assert_eq!(b_present.dst_stage_mask, vk::PipelineStageFlags2::NONE);
        assert_eq!(b_present.dst_access_mask, vk::AccessFlags2::NONE);

        let b_cap = swapchain_barrier_info(img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(b_cap.src_stage_mask, vk::PipelineStageFlags2::BLIT);
        assert_eq!(b_cap.dst_stage_mask, vk::PipelineStageFlags2::COPY);
        assert_eq!(b_cap.dst_access_mask, vk::AccessFlags2::TRANSFER_READ);

        let b_cap_present = swapchain_barrier_info(img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
        assert_eq!(b_cap_present.src_stage_mask, vk::PipelineStageFlags2::COPY);
        assert_eq!(b_cap_present.src_access_mask, vk::AccessFlags2::NONE);
        assert_eq!(b_cap_present.dst_stage_mask, vk::PipelineStageFlags2::NONE);
    }

    #[cfg(windows)]
    #[test]
    fn vulkan_live_lazy_depth_standin_and_target_retirement() {
        use std::ptr::{null, null_mut};

        #[repr(C)]
        struct WndClassExW {
            cb_size: u32,
            style: u32,
            wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
            cls_extra: i32,
            wnd_extra: i32,
            instance: *mut c_void,
            icon: *mut c_void,
            cursor: *mut c_void,
            background: *mut c_void,
            menu_name: *const u16,
            class_name: *const u16,
            icon_sm: *mut c_void,
        }
        #[link(name = "user32")]
        unsafe extern "system" {
            fn RegisterClassExW(wc: *const WndClassExW) -> u16;
            fn CreateWindowExW(
                ex: u32, class: *const u16, title: *const u16, style: u32,
                x: i32, y: i32, w: i32, h: i32, parent: *mut c_void,
                menu: *mut c_void, inst: *mut c_void, param: *mut c_void,
            ) -> *mut c_void;
            fn DestroyWindow(hwnd: *mut c_void) -> i32;
            fn DefWindowProcW(hwnd: *mut c_void, msg: u32, w: usize, l: isize) -> isize;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        }
        unsafe extern "system" fn wnd_proc(h: *mut c_void, m: u32, w: usize, l: isize) -> isize {
            unsafe { DefWindowProcW(h, m, w, l) }
        }
        let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let hinst = unsafe { GetModuleHandleW(null()) };
        let class = wide("HamletP4B2LazyTargetTest");
        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: 0,
            wnd_proc,
            cls_extra: 0,
            wnd_extra: 0,
            instance: hinst,
            icon: null_mut(),
            cursor: null_mut(),
            background: null_mut(),
            menu_name: null(),
            class_name: class.as_ptr(),
            icon_sm: null_mut(),
        };
        let _ = unsafe { RegisterClassExW(&wc) };
        let title = wide("Hamlet P4B2 Lazy Targets");
        let hwnd = unsafe {
            CreateWindowExW(
                0, class.as_ptr(), title.as_ptr(), 0x00CF_0000,
                -2147483648i32, -2147483648i32, 256, 256,
                null_mut(), null_mut(), hinst, null_mut(),
            )
        };
        assert!(!hwnd.is_null(), "CreateWindowExW");

        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-P4B2-LazyTargets".into(),
            enable_presentation: true,
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = Arc::clone(&vk.validation);
        {
            let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("VkPresenter");
            let base_used = 0x9100_0000u64;
            let base_unused = 0x9200_0000u64;
            let depth_used = RenderTargetDesc {
                key: base_used,
                width: 64,
                height: 64,
                dxgi_format: 19,
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 80,
                is_depth: true,
                array_size: 1,
                slice: 0,
                mips: 2,
            };
            let standin_used = RenderTargetDesc {
                key: base_used | crate::frame::DEPTH_STORAGE_TAG,
                width: 64,
                height: 64,
                dxgi_format: 41,
                srv_index: 0,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 2,
            };
            let depth_unused = RenderTargetDesc {
                key: base_unused,
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 81,
                ..depth_used
            };
            let standin_unused = RenderTargetDesc {
                key: base_unused | crate::frame::DEPTH_STORAGE_TAG,
                ..standin_used
            };
            let color_unused = RenderTargetDesc {
                key: 0x9300_0000u64,
                width: 64,
                height: 64,
                dxgi_format: 28,
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 82,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 1,
            };

            // Register all 5: with lazy targets enabled, 0 VkImages should be allocated yet!
            presenter.register_target(&vk, &depth_used).unwrap();
            presenter
                .register_storage_target(&vk, &standin_used, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 83)
                .unwrap();
            presenter.register_target(&vk, &depth_unused).unwrap();
            presenter
                .register_storage_target(&vk, &standin_unused, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 84)
                .unwrap();
            presenter.register_target(&vk, &color_unused).unwrap();
            assert_eq!(presenter.target_count(), 0, "unused targets + depth stand-ins must allocate 0 VkImages");
            assert_eq!(presenter.deferred_target_count(), 5);

            // Frame 0 uses ONLY `depth_used` + its `SyncDepthStorage` stand-in -> only 2 materialize!
            let frame0 = RecordedFrame {
                index: 0,
                cmds: vec![
                    RecordedCmd::ClearDepthStencil { target: depth_used, flags: 3, depth: 0.5, stencil: 0, rects: Vec::new() },
                    RecordedCmd::SyncDepthStorage { depth: base_used, to_storage: true },
                    RecordedCmd::SyncDepthStorage { depth: base_used, to_storage: false },
                ],
                ..Default::default()
            };
            presenter.present_frame(&vk, &frame0).expect("present frame 0");
            assert_eq!(presenter.target_count(), 2, "only depth_used and its stand-in materialize on SyncDepthStorage");
            assert_eq!(presenter.deferred_target_count(), 3, "unused depth, stand-in, and color stay deferred");

            // Retire both `base_used` (live -> epoch-deferred) and `base_unused` (deferred -> dropped immediately).
            presenter.retire_resource_targets(base_used);
            presenter.retire_resource_targets(base_unused);
            assert_eq!(presenter.target_count(), 0);
            assert_eq!(presenter.deferred_target_count(), 1, "only color_unused remains deferred");
            assert_eq!(presenter.targets.retired_len(), 2, "live retired targets wait for FRAMES_IN_FLIGHT");

            // Advance `FRAMES_IN_FLIGHT` empty frames -> retired targets must be destroyed & freed.
            let empty = RecordedFrame::default();
            for i in 1..=(FRAMES_IN_FLIGHT as u64 + 1) {
                presenter.present_frame(&vk, &RecordedFrame { index: i, ..empty.clone() }).expect("present empty");
            }
            assert_eq!(presenter.targets.retired_len(), 0, "retired targets freed after FRAMES_IN_FLIGHT");
            assert_eq!(presenter.targets.retired_freed, 2);
            unsafe { vk.device.device_wait_idle().unwrap() };
        }
        unsafe { DestroyWindow(hwnd) };
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL/SyncVal errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL/SyncVal warnings: {msgs:?}");
    }

    #[cfg(windows)]
    #[test]
    fn vulkan_live_target_released_before_present_stays_intact_for_frame() {
        use std::ptr::{null, null_mut};

        #[repr(C)]
        struct WndClassExW {
            cb_size: u32,
            style: u32,
            wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
            cls_extra: i32,
            wnd_extra: i32,
            instance: *mut c_void,
            icon: *mut c_void,
            cursor: *mut c_void,
            background: *mut c_void,
            menu_name: *const u16,
            class_name: *const u16,
            icon_sm: *mut c_void,
        }
        #[link(name = "user32")]
        unsafe extern "system" {
            fn RegisterClassExW(wc: *const WndClassExW) -> u16;
            fn CreateWindowExW(
                ex: u32, class: *const u16, title: *const u16, style: u32,
                x: i32, y: i32, w: i32, h: i32, parent: *mut c_void,
                menu: *mut c_void, inst: *mut c_void, param: *mut c_void,
            ) -> *mut c_void;
            fn DestroyWindow(hwnd: *mut c_void) -> i32;
            fn DefWindowProcW(hwnd: *mut c_void, msg: u32, w: usize, l: isize) -> isize;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        }
        unsafe extern "system" fn wnd_proc(h: *mut c_void, m: u32, w: usize, l: isize) -> isize {
            unsafe { DefWindowProcW(h, m, w, l) }
        }
        let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let hinst = unsafe { GetModuleHandleW(null()) };
        let class = wide("HamletP4B2ReleaseBeforePresentTest");
        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: 0,
            wnd_proc,
            cls_extra: 0,
            wnd_extra: 0,
            instance: hinst,
            icon: null_mut(),
            cursor: null_mut(),
            background: null_mut(),
            menu_name: null(),
            class_name: class.as_ptr(),
            icon_sm: null_mut(),
        };
        let _ = unsafe { RegisterClassExW(&wc) };
        let title = wide("Hamlet P4B2 Release Before Present");
        let hwnd = unsafe {
            CreateWindowExW(
                0, class.as_ptr(), title.as_ptr(), 0x00CF_0000,
                -2147483648i32, -2147483648i32, 256, 256,
                null_mut(), null_mut(), hinst, null_mut(),
            )
        };
        assert!(!hwnd.is_null(), "CreateWindowExW");

        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-P4B2-ReleaseBeforePresent".into(),
            enable_presentation: true,
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = Arc::clone(&vk.validation);
        {
            let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("VkPresenter");
            let src_key = 0x9400_0000u64;
            let dst_key = 0x9500_0000u64;
            let reuse_key = 0x9600_0000u64;
            let depth_key = 0x9700_0000u64;
            let src_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 90;
            let depth_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 91;

            let src_desc = RenderTargetDesc {
                key: src_key,
                width: 16,
                height: 16,
                dxgi_format: 28, // R8G8B8A8_UNORM
                srv_index: src_slot,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            let dst_desc = RenderTargetDesc { key: dst_key, srv_index: 0, ..src_desc };
            let reuse_desc = RenderTargetDesc { key: reuse_key, srv_index: 0, ..src_desc };
            let depth_desc = RenderTargetDesc {
                key: depth_key,
                dxgi_format: 19,
                srv_index: depth_slot,
                is_depth: true,
                ..src_desc
            };

            // Frame 0: clear `src_desc` to solid green [0, 1, 0, 1], clear `depth_desc` and `reuse_desc`.
            let green = [0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()];
            let frame0 = RecordedFrame {
                index: 0,
                cmds: vec![
                    RecordedCmd::ClearTarget { target: src_desc, rgba_bits: green, rects: Vec::new() },
                    RecordedCmd::ClearTarget { target: reuse_desc, rgba_bits: green, rects: Vec::new() },
                    RecordedCmd::ClearDepthStencil { target: depth_desc, flags: 3, depth: 0.5, stencil: 0, rects: Vec::new() },
                ],
                ..Default::default()
            };
            presenter.present_frame(&vk, &frame0).expect("present frame 0");
            assert_eq!(presenter.target_count(), 3);

            // Simulate `ID3D12Resource::Release` of `src_key` and `depth_key` BEFORE Frame 1's
            // `present_frame` runs (e.g. title recorded Frame 1's copy from `src_key`, then
            // released the transient resource before calling `PresentX`).
            crate::targets::queue_released_target(src_key);
            crate::targets::queue_released_target(depth_key);
            // Also simulate COM pointer reuse: `reuse_key` is released and immediately re-registered.
            crate::targets::queue_released_target(reuse_key);
            presenter.register_target(&vk, &reuse_desc).expect("re-register reuse_key");

            // Frame 1 copies `src_desc` -> `dst_desc` (no clear of `src_desc`!).
            let frame1 = RecordedFrame {
                index: 1,
                cmds: vec![RecordedCmd::CopyImage {
                    src: src_desc,
                    dst: dst_desc,
                    src_offset: [0, 0],
                    dst_offset: [0, 0],
                    extent: [16, 16],
                    src_layer: 0,
                    dst_layer: 0,
                }],
                ..Default::default()
            };
            presenter.present_frame(&vk, &frame1).expect("present frame 1");

            // `src_desc` MUST have stayed intact throughout Frame 1 -> `dst_desc` readback is green!
            let (w, h, px) = presenter.read_back_target(&vk, dst_key).expect("read_back dst");
            assert_eq!((w, h), (16, 16));
            assert_eq!(&px[..4], &[0, 255, 0, 255], "src target must remain intact for frame 1 copy before post-submit retirement");

            // After Frame 1 submitted: `src_key` and `depth_key` are retired; `dst_key` and
            // re-registered `reuse_key` remain live!
            assert_eq!(presenter.target_count(), 2, "dst_key and cancelled reuse_key remain live");
            assert!(presenter.targets.get(src_key).is_none(), "src_key retired after frame 1 submit");
            assert!(presenter.targets.get(depth_key).is_none(), "depth_key retired after frame 1 submit");
            assert!(presenter.targets.get(reuse_key).is_some(), "re-registered reuse_key must not be retired");
            assert_eq!(presenter.targets.retired_len(), 2, "src_key + depth_key wait for FRAMES_IN_FLIGHT");

            // Depth SRV reset must be queued as `SampledWhite` (1.0), colour SRV as `SampledBlack` (0.0).
            assert!(
                presenter.pending_slot_resets.iter().all(|list| list.iter().any(|r| r.slot == depth_slot && r.kind == PendingSlotResetKind::SampledWhite)),
                "retired depth SRV must queue SampledWhite per-slot reset"
            );
            assert!(
                presenter.pending_slot_resets.iter().all(|list| list.iter().any(|r| r.slot == src_slot && r.kind == PendingSlotResetKind::SampledBlack)),
                "retired colour SRV must queue SampledBlack per-slot reset"
            );

            // Slot-ownership protection: recycling `src_slot` for a sampled texture cancels any
            // queued stale reset for `src_slot` so the new texture is never clobbered.
            let red_tex = [255u8, 0, 0, 255];
            presenter
                .upload_frontend_texture(&vk, src_slot, 1, 1, 1, 1, 28, &red_tex)
                .expect("recycle src_slot");
            assert!(
                presenter.pending_slot_resets.iter().all(|list| list.iter().all(|r| r.slot != src_slot)),
                "recycling slot for sampled texture must cancel queued target reset"
            );

            // Advance `FRAMES_IN_FLIGHT + 1` frames so both retired targets are destroyed safely.
            let empty = RecordedFrame::default();
            for i in 2..=(FRAMES_IN_FLIGHT as u64 + 2) {
                presenter.present_frame(&vk, &RecordedFrame { index: i, ..empty.clone() }).expect("present empty");
            }
            assert_eq!(presenter.targets.retired_len(), 0, "retired targets freed after FRAMES_IN_FLIGHT");
            assert_eq!(presenter.targets.retired_freed, 2);
            unsafe { vk.device.device_wait_idle().unwrap() };
        }
        unsafe { DestroyWindow(hwnd) };
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL/SyncVal errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL/SyncVal warnings: {msgs:?}");
    }

    #[test]
    fn compute_dispatch_async_gating_protects_startup_and_small_direct_work() {
        // Pre-3D startup/bake dispatches always block (never drop LUTs / startup state).
        assert!(!compute_dispatch_allows_async(false, true, true, true, true, false));
        // Sync compile mode (tests / HAMLET_SYNC_PIPELINE_COMPILE=1) always blocks.
        assert!(!compute_dispatch_allows_async(true, false, true, true, true, false));
        // Explicit opt-out (HAMLET_ASYNC_COMPUTE_3D=0) always blocks.
        assert!(!compute_dispatch_allows_async(true, true, false, true, true, false));
        // Direct compute dispatches (even heavy) and small indirect dispatches still block.
        assert!(!compute_dispatch_allows_async(true, true, true, false, false, false));
        assert!(!compute_dispatch_allows_async(true, true, true, false, true, false));
        assert!(!compute_dispatch_allows_async(true, true, true, true, false, false));
        // Ray-query shaders always block (light-range/setup buffers must not be skipped).
        assert!(!compute_dispatch_allows_async(true, true, true, true, true, true));
        // Only heavy (>= 150k word) non-ray-query 3D indirect material-shading dispatches use async budget.
        assert!(compute_dispatch_allows_async(true, true, true, true, true, false));
    }

    #[cfg(windows)]
    fn create_hidden_test_window(class_name: &str) -> (*mut c_void, *mut c_void) {
        use std::ptr::{null, null_mut};

        #[repr(C)]
        struct WndClassExW {
            cb_size: u32,
            style: u32,
            wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
            cls_extra: i32,
            wnd_extra: i32,
            instance: *mut c_void,
            icon: *mut c_void,
            cursor: *mut c_void,
            background: *mut c_void,
            menu_name: *const u16,
            class_name: *const u16,
            icon_sm: *mut c_void,
        }
        #[link(name = "user32")]
        unsafe extern "system" {
            fn RegisterClassExW(wc: *const WndClassExW) -> u16;
            fn CreateWindowExW(
                ex: u32,
                class: *const u16,
                title: *const u16,
                style: u32,
                x: i32,
                y: i32,
                w: i32,
                h: i32,
                parent: *mut c_void,
                menu: *mut c_void,
                instance: *mut c_void,
                param: *mut c_void,
            ) -> *mut c_void;
            fn DefWindowProcW(hwnd: *mut c_void, msg: u32, w: usize, l: isize) -> isize;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        }
        unsafe extern "system" fn wnd_proc(hwnd: *mut c_void, msg: u32, w: usize, l: isize) -> isize {
            unsafe { DefWindowProcW(hwnd, msg, w, l) }
        }

        let hinstance = unsafe { GetModuleHandleW(null()) };
        let class: Vec<u16> = class_name.encode_utf16().chain([0]).collect();
        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: 0,
            wnd_proc,
            cls_extra: 0,
            wnd_extra: 0,
            instance: hinstance,
            icon: null_mut(),
            cursor: null_mut(),
            background: null_mut(),
            menu_name: null(),
            class_name: class.as_ptr(),
            icon_sm: null_mut(),
        };
        unsafe { RegisterClassExW(&wc) };
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                class.as_ptr(),
                class.as_ptr(),
                0x00CF_0000,
                0,
                0,
                160,
                160,
                null_mut(),
                null_mut(),
                hinstance,
                null_mut(),
            )
        };
        assert!(!hwnd.is_null(), "CreateWindowExW failed");
        (hinstance, hwnd)
    }

    #[cfg(windows)]
    fn destroy_hidden_test_window(hwnd: *mut c_void) {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn DestroyWindow(hwnd: *mut c_void) -> i32;
        }
        unsafe { DestroyWindow(hwnd) };
    }

    /// Hand-assembled SPIR-V 1.6 compute shader using `AbiPushConstants` (`page_table_bda` at
    /// offset 0 = 256-byte **Chunk Table** BDA; `user_sgprs[0..2]` = `src_gva`; `user_sgprs[2..4]`
    /// = `dst_gva`): copies one `uvec4` from `src_gva` to `dst_gva` through the `32 × 2 GiB`
    /// hardware **Sparse VA Chunk** array.
    #[cfg(windows)]
    fn build_abi_chunk_copy_uvec4_spv() -> Vec<u32> {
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

        let mut out = vec![0x0723_0203u32, 0x0001_0600, 0, 120, 0];
        let mut emit = |op: u16, args: &[u32]| out.extend(w_op(op, args));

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
        emit(71, &[9, 6, 4]); // ArrayStride 4 on [u32; 28]
        emit(71, &[13, 2]); // Block on struct { u64 }
        emit(72, &[13, 0, 35, 0]);
        emit(71, &[15, 2]); // Block on struct { uvec4 }
        emit(72, &[15, 0, 35, 0]);

        // Types
        emit(19, &[2]); // void
        emit(33, &[3, 2]); // fn() -> void
        emit(21, &[5, 32, 0]); // u32
        emit(21, &[6, 64, 0]); // u64
        emit(23, &[7, 5, 4]); // uvec4
        emit(43, &[5, 8, 28]); // const u32 28
        emit(28, &[9, 5, 8]); // [u32; 28]
        emit(30, &[10, 9]); // struct { [u32; 28] }
        emit(32, &[11, 9, 10]); // ptr PushConstant %10
        emit(32, &[12, 9, 5]); // ptr PushConstant u32
        emit(30, &[13, 6]); // struct { u64 }
        emit(32, &[14, 5349, 13]); // ptr PSB struct { u64 }
        emit(30, &[15, 7]); // struct { uvec4 }
        emit(32, &[16, 5349, 15]); // ptr PSB struct { uvec4 }
        emit(32, &[17, 5349, 6]); // ptr PSB u64
        emit(32, &[18, 5349, 7]); // ptr PSB uvec4

        // Constants
        emit(43, &[5, 20, 0]); // 0u
        emit(43, &[5, 21, 1]); // 1u
        emit(43, &[5, 22, 3]); // 3u
        emit(43, &[5, 23, 12]); // 12u (user_sgprs[0])
        emit(43, &[5, 25, 13]); // 13u (user_sgprs[1])
        emit(43, &[5, 26, 14]); // 14u (user_sgprs[2])
        emit(43, &[5, 27, 15]); // 15u (user_sgprs[3])
        emit(43, &[5, 28, 31]); // 31u
        emit(43, &[5, 29, 0x7FFF_FFFF]); // mask
        emit(43, &[6, 30, 32, 0]); // 32u64

        // Global variable
        emit(59, &[11, 24, 9]); // %24 = var PushConstant

        // main()
        emit(54, &[2, 1, 0, 3]);
        emit(248, &[40]);

        // Load pt_bda = pc[0] | (u64(pc[1]) << 32)
        emit(65, &[12, 41, 24, 20, 20]);
        emit(61, &[5, 42, 41]); // pt_lo
        emit(65, &[12, 43, 24, 20, 21]);
        emit(61, &[5, 44, 43]); // pt_hi
        emit(113, &[6, 45, 42]);
        emit(113, &[6, 46, 44]);
        emit(196, &[6, 47, 46, 30]);
        emit(197, &[6, 48, 45, 47]); // %48 = pt_bda

        // Load src_lo = pc[12], src_hi = pc[13]
        emit(65, &[12, 50, 24, 20, 23]);
        emit(61, &[5, 51, 50]); // src_lo
        emit(65, &[12, 52, 24, 20, 25]);
        emit(61, &[5, 53, 52]); // src_hi

        // Translate src -> %62
        emit(196, &[5, 54, 53, 21]); // src_hi << 1
        emit(194, &[5, 55, 51, 28]); // src_lo >> 31
        emit(197, &[5, 56, 54, 55]); // src_chunk
        emit(196, &[5, 57, 56, 22]); // src_chunk << 3
        emit(113, &[6, 58, 57]);
        emit(128, &[6, 59, 48, 58]); // entry_addr
        emit(120, &[14, 60, 59]);
        emit(65, &[17, 61, 60, 20]);
        emit(61, &[6, 62, 61, 2, 8]); // src_chunk_base
        emit(199, &[5, 63, 51, 29]); // src_off
        emit(113, &[6, 64, 63]);
        emit(128, &[6, 65, 62, 64]); // src_bda
        emit(120, &[16, 66, 65]);
        emit(65, &[18, 67, 66, 20]);
        emit(61, &[7, 68, 67, 2, 4]); // %68 = uvec4 value

        // Load dst_lo = pc[14], dst_hi = pc[15]
        emit(65, &[12, 70, 24, 20, 26]);
        emit(61, &[5, 71, 70]); // dst_lo
        emit(65, &[12, 72, 24, 20, 27]);
        emit(61, &[5, 73, 72]); // dst_hi

        // Translate dst -> %85
        emit(196, &[5, 74, 73, 21]); // dst_hi << 1
        emit(194, &[5, 75, 71, 28]); // dst_lo >> 31
        emit(197, &[5, 76, 74, 75]); // dst_chunk
        emit(196, &[5, 77, 76, 22]); // dst_chunk << 3
        emit(113, &[6, 78, 77]);
        emit(128, &[6, 79, 48, 78]);
        emit(120, &[14, 80, 79]);
        emit(65, &[17, 81, 80, 20]);
        emit(61, &[6, 82, 81, 2, 8]); // dst_chunk_base
        emit(199, &[5, 83, 71, 29]); // dst_off
        emit(113, &[6, 84, 83]);
        emit(128, &[6, 85, 82, 84]); // dst_bda
        emit(120, &[16, 86, 85]);
        emit(65, &[18, 87, 86, 20]);
        emit(62, &[87, 68, 2, 4]); // OpStore Aligned 4

        emit(253, &[]);
        emit(56, &[]);
        out
    }

    #[cfg(windows)]
    #[test]
    fn vulkan_sparse_va_presenter_mid_frame_conflict_split_zero_syncval_and_burst_pacing() {
        use crate::page_table::{GUEST_PAGE_SHIFT, HIGH_FIRST, SparsePageTarget};
        use crate::vram_mirror::{PhysicalPageKey, VramMirrorConfig};

        let (hinstance, hwnd) = create_hidden_test_window("HamletSparseSplitTest");
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: true,
            ..Default::default()
        })
        .expect("VkContext");
        assert!(vk.caps.has_sparse_va, "RX 7800 XT must support hardware sparse VA");
        let validation = vk.validation.clone();
        {
            let mut presenter = VkPresenter::new_with_options(
                &vk,
                hinstance,
                hwnd,
                Some(VramMirrorConfig::enabled_with_caps(256 << 20, 256 << 20)),
                Some(true),
                Some(2), // deterministic budget=2 for burst-pacing check below
            )
            .expect("VkPresenter sparse");
            assert!(presenter.page_table().is_some_and(|pt| pt.is_sparse()));
            presenter.set_pipeline_compile_mode(PipelineCompileMode::Sync);

            const COPY_PSO: usize = 0x7100_0001;
            presenter
                .compute_cache_mut()
                .insert_compute(COPY_PSO, build_abi_chunk_copy_uvec4_spv(), 1, 32);

            let mirror = presenter.vram_mirror();
            let pat_a = [0xAAAA_0001u32, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004];
            let pat_b = [0xBBBB_0001u32, 0xBBBB_0002, 0xBBBB_0003, 0xBBBB_0004];
            let pat_c = [0xCCCC_0001u32, 0xCCCC_0002, 0xCCCC_0003, 0xCCCC_0004];
            let fill_words = |dst: &mut [u8], words: [u32; 4]| {
                dst.fill(0);
                for (i, w) in words.iter().enumerate() {
                    dst[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
                }
            };

            let b_a = mirror
                .ensure_native_backing_for_page(0x9000, &[], true, &|dst| {
                    fill_words(dst, pat_a);
                    true
                })
                .expect("backing A");
            let b_b = mirror
                .ensure_native_backing_for_page(0x9001, &[], true, &|dst| {
                    fill_words(dst, pat_b);
                    true
                })
                .expect("backing B");
            let b_c = mirror
                .ensure_native_backing_for_page(0x9002, &[], true, &|dst| {
                    fill_words(dst, pat_c);
                    true
                })
                .expect("backing C");
            let key_out = PhysicalPageKey(0x9010);
            let out_gp: u32 = HIGH_FIRST + 20;
            let _ = mirror
                .place_in_spill_slab(key_out, &vec![0u8; GUEST_PAGE_SIZE as usize], &[out_gp])
                .expect("output Spill Slab");
            let _ = mirror.take_pending_sparse_binds();
            let b_out = mirror.lookup_native_binding_by_key(key_out).unwrap();

            let dst_gp: u32 = HIGH_FIRST + 10;
            let dst_gva = (dst_gp as u64) << GUEST_PAGE_SHIFT;
            let out_gva = (out_gp as u64) << GUEST_PAGE_SHIFT;
            let make_sgprs = |src: u64, dst: u64| -> [u32; 16] {
                let mut s = [0u32; 16];
                s[0] = src as u32;
                s[1] = (src >> 32) as u32;
                s[2] = dst as u32;
                s[3] = (dst >> 32) as u32;
                s
            };

            // Frame 0 + 3 swapchain-wrap frames: initial pre-frame bind of `dst_gp -> A` and
            // `out_gp -> out` (0 splits) while saturating the WSI FIFO queue before the split.
            {
                let pt = presenter.page_table_mut().unwrap();
                pt.queue_sparse_bind(dst_gp, Some(SparsePageTarget::from(b_a)));
                pt.queue_sparse_bind(out_gp, Some(SparsePageTarget::from(b_out)));
            }
            for f in 0..4u64 {
                presenter
                    .present_frame(&vk, &RecordedFrame { index: f, cmds: Vec::new() })
                    .expect("present warmup frame");
            }
            assert_eq!(presenter.sparse_va_stats().bind_batches_mid_frame_split, 0);

            // Frame 1: TRUE mid-frame overwrite conflict under saturated WSI FIFO!
            //   Segment 0 reads `dst_gp` (must observe backing A) -> writes `out_gva + 0`.
            //   Mid-frame `UpdatePageTableEntries` rebinds `dst_gp -> B`.
            //   Segment 1 reads `dst_gp` (must observe backing B) -> writes `out_gva + 16`.
            let frame1 = RecordedFrame {
                index: 4,
                cmds: vec![
                    RecordedCmd::SetComputePipelineState(COPY_PSO),
                    RecordedCmd::SetComputeUserSgprs {
                        sgprs: make_sgprs(dst_gva, out_gva),
                        page_table_bda: 0,
                        shader_id: 1,
                    },
                    RecordedCmd::Dispatch { x: 256, y: 1, z: 1 },
                    RecordedCmd::UpdatePageTableEntries(vec![(dst_gp, b_b.bda)]),
                    RecordedCmd::SetComputeUserSgprs {
                        sgprs: make_sgprs(dst_gva, out_gva + 16),
                        page_table_bda: 0,
                        shader_id: 2,
                    },
                    RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
                ],
            };
            let wait_last_frame = |p: &VkPresenter| {
                let tl = p.gpu_timeline().expect("gpu_timeline");
                let s = tl.submitted();
                assert_eq!(tl.wait(s, Duration::from_secs(5)), Some(true));
            };
            presenter.present_frame(&vk, &frame1).expect("present frame 1 (conflict split)");
            wait_last_frame(&presenter);

            let st1 = presenter.sparse_va_stats();
            assert_eq!(
                st1.bind_batches_mid_frame_split, 1,
                "true mid-frame overwrite must trigger exactly 1 mid-frame sparse split"
            );
            let mut rb = [0u8; 32];
            assert!(mirror.overlay_mirrored_reads(key_out.0 << GUEST_PAGE_SHIFT, &mut rb));
            let seg0_words: [u32; 4] = [
                u32::from_le_bytes(rb[0..4].try_into().unwrap()),
                u32::from_le_bytes(rb[4..8].try_into().unwrap()),
                u32::from_le_bytes(rb[8..12].try_into().unwrap()),
                u32::from_le_bytes(rb[12..16].try_into().unwrap()),
            ];
            let seg1_words: [u32; 4] = [
                u32::from_le_bytes(rb[16..20].try_into().unwrap()),
                u32::from_le_bytes(rb[20..24].try_into().unwrap()),
                u32::from_le_bytes(rb[24..28].try_into().unwrap()),
                u32::from_le_bytes(rb[28..32].try_into().unwrap()),
            ];
            assert_eq!(seg0_words, pat_a, "segment 0 MUST observe backing A before split");
            assert_eq!(seg1_words, pat_b, "segment 1 MUST observe backing B after split");

            // Frame 2: non-conflicting post-consumer fresh bind `None -> Some(C)` hoists pre-frame
            // with ZERO additional splits!
            let fresh_gp: u32 = HIGH_FIRST + 30;
            let fresh_gva = (fresh_gp as u64) << GUEST_PAGE_SHIFT;
            let frame2 = RecordedFrame {
                index: 2,
                cmds: vec![
                    RecordedCmd::SetComputePipelineState(COPY_PSO),
                    RecordedCmd::SetComputeUserSgprs {
                        sgprs: make_sgprs(dst_gva, out_gva + 32),
                        page_table_bda: 0,
                        shader_id: 3,
                    },
                    RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
                    RecordedCmd::UpdatePageTableEntries(vec![(fresh_gp, b_c.bda)]),
                    RecordedCmd::SetComputeUserSgprs {
                        sgprs: make_sgprs(fresh_gva, out_gva + 48),
                        page_table_bda: 0,
                        shader_id: 4,
                    },
                    RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
                ],
            };
            presenter.present_frame(&vk, &frame2).expect("present frame 2 (hoisted fresh)");
            wait_last_frame(&presenter);
            assert_eq!(
                presenter.sparse_va_stats().bind_batches_mid_frame_split,
                1,
                "post-consumer pure fresh None->Some bind must hoist pre-frame with 0 new splits"
            );
            let mut rb2 = [0u8; 16];
            assert!(mirror.overlay_mirrored_reads((key_out.0 << GUEST_PAGE_SHIFT) + 48, &mut rb2));
            let fresh_words: [u32; 4] = [
                u32::from_le_bytes(rb2[0..4].try_into().unwrap()),
                u32::from_le_bytes(rb2[4..8].try_into().unwrap()),
                u32::from_le_bytes(rb2[8..12].try_into().unwrap()),
                u32::from_le_bytes(rb2[12..16].try_into().unwrap()),
            ];
            assert_eq!(fresh_words, pat_c, "hoisted fresh page must observe backing C");

            // Frame 3: 3D burst-pacing deferral of excess unreferenced cold binds while immediately
            // executing a cold bind referenced by Frame 3's CopyBuffer!
            presenter.set_sparse_3d_active(true);
            let ref_cold_gp: u32 = HIGH_FIRST + 48;
            {
                let pt = presenter.page_table_mut().unwrap();
                for i in 0u32..4 {
                    pt.queue_cold_sparse_bind(HIGH_FIRST + 40 + i * 2, Some(SparsePageTarget::from(b_a)));
                }
                pt.queue_cold_sparse_bind(ref_cold_gp, Some(SparsePageTarget::from(b_c)));
            }
            let frame3 = RecordedFrame {
                index: 3,
                cmds: vec![RecordedCmd::CopyBuffer {
                    src_host: (ref_cold_gp as u64) << GUEST_PAGE_SHIFT,
                    dst_host: out_gva + 64,
                    bytes: 16,
                }],
            };
            presenter.present_frame(&vk, &frame3).expect("present frame 3 (burst paced)");
            wait_last_frame(&presenter);
            let st3 = presenter.sparse_va_stats();
            assert_eq!(
                st3.paced_deferred_binds, 3,
                "budget=2 with 1 referenced cold bind + 4 unreferenced cold binds must defer 3"
            );
            let mut rb3 = [0u8; 16];
            assert!(mirror.overlay_mirrored_reads((key_out.0 << GUEST_PAGE_SHIFT) + 64, &mut rb3));
            let copied_words: [u32; 4] = [
                u32::from_le_bytes(rb3[0..4].try_into().unwrap()),
                u32::from_le_bytes(rb3[4..8].try_into().unwrap()),
                u32::from_le_bytes(rb3[8..12].try_into().unwrap()),
                u32::from_le_bytes(rb3[12..16].try_into().unwrap()),
            ];
            assert_eq!(copied_words, pat_c, "referenced cold bind must execute immediately for CopyBuffer");

            // Frame 4 via `submit_offscreen` also drains remaining paced binds cleanly.
            assert!(
                presenter
                    .submit_offscreen(&vk, &RecordedFrame { index: 4, cmds: Vec::new() })
                    .expect("submit_offscreen")
            );
            wait_last_frame(&presenter);
            assert_eq!(presenter.page_table().unwrap().pending_cold_sparse_bind_count(), 1);
            assert!(presenter.sparse_va_stats().format_totals().contains("mode=sparse"));
            unsafe { vk.device.device_wait_idle().unwrap() };
        }
        destroy_hidden_test_window(hwnd);
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL/SyncVal errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL/SyncVal warnings: {msgs:?}");
    }

    #[cfg(windows)]
    #[test]
    fn vulkan_sparse_va_direct_buffer_resolvers_copy_indirect_and_index_across_discontiguous_tiles() {
        use crate::page_table::{GUEST_PAGE_SHIFT, HIGH_FIRST, SPARSE_CHUNK_BYTES};
        use crate::vram_mirror::{MirrorBacking, PhysicalPageKey, VramMirrorConfig};

        let (hinstance, hwnd) = create_hidden_test_window("HamletSparseResolverTest");
        let vk = VkContext::new(&crate::VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: true,
            ..Default::default()
        })
        .expect("VkContext");
        assert!(vk.caps.has_sparse_va);
        let validation = vk.validation.clone();
        {
            let mut presenter = VkPresenter::new_with_options(
                &vk,
                hinstance,
                hwnd,
                Some(VramMirrorConfig::enabled_with_caps(256 << 20, 256 << 20)),
                Some(true),
                None,
            )
            .expect("VkPresenter sparse");
            assert!(presenter.page_table().is_some_and(|pt| pt.is_sparse()));
            presenter.set_pipeline_compile_mode(PipelineCompileMode::Sync);

            const GFX_PSO: usize = 0x7200_0001;
            presenter.pipeline_cache_mut().insert_graphics(
                GFX_PSO,
                crate::spirv::hud_vertex_shader(),
                crate::spirv::hud_fragment_shader(),
            );

            // Build TWO pairs of physically discontiguous tiles (ReBAR mem_type=2 adjacent to
            // Spill Slab mem_type=3) inside chunk 2:
            //   src pair: p0 (ReBAR) | p1 (Spill)
            //   dst pair: d0 (Spill) | d1 (ReBAR)
            let mirror = presenter.vram_mirror();
            let src_p0: u32 = HIGH_FIRST + 50;
            let src_p1: u32 = HIGH_FIRST + 51;
            let dst_p0: u32 = HIGH_FIRST + 60;
            let dst_p1: u32 = HIGH_FIRST + 61;

            // Place three physically discontiguous ReBAR | Spill 64 KiB page pairs inside chunk 2:
            //   - `src_p0` (ReBAR) | `src_p1` (Spill): 32B `CopyBuffer` payload at `0xFFF0..0x10010`
            //     and 24B `R32_UINT` index buffer (`[0,1,2,0,1,2]`) at `0xFFF4..0x1000C`
            //   - `dst_p0` (Spill) | `dst_p1` (ReBAR): 32B `CopyBuffer` destination across `0xFFF0..0x10010`
            //   - `ind_p0` (ReBAR) | `ind_p1` (Spill): 20B indexed indirect args at `0xFFF8..0x1000C`
            let ind_p0: u32 = HIGH_FIRST + 70;
            let ind_p1: u32 = HIGH_FIRST + 71;

            let mut src0_bytes = vec![0u8; GUEST_PAGE_SIZE as usize];
            let mut src1_bytes = vec![0u8; GUEST_PAGE_SIZE as usize];
            // CopyBuffer 32-byte payload straddling 0xFFF0..0x10010:
            //   0xFFF0..0xFFF4: magic word 0x1122_3344
            //   0xFFF4..0x10000: indices [0, 1, 2] (last 12 bytes of ReBAR p0)
            //   0x10000..0x1000C: indices [0, 1, 2] (first 12 bytes of Spill p1)
            //   0x1000C..0x10010: magic word 0x5566_7788
            src0_bytes[0xFFF0..0xFFF4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
            src0_bytes[0xFFF4..0xFFF8].copy_from_slice(&0u32.to_le_bytes());
            src0_bytes[0xFFF8..0xFFFC].copy_from_slice(&1u32.to_le_bytes());
            src0_bytes[0xFFFC..0x10000].copy_from_slice(&2u32.to_le_bytes());
            src1_bytes[0x0000..0x0004].copy_from_slice(&0u32.to_le_bytes());
            src1_bytes[0x0004..0x0008].copy_from_slice(&1u32.to_le_bytes());
            src1_bytes[0x0008..0x000C].copy_from_slice(&2u32.to_le_bytes());
            src1_bytes[0x000C..0x0010].copy_from_slice(&0x5566_7788u32.to_le_bytes());

            // Indirect args (20-byte VkDrawIndexedIndirectCommand) straddling ind_p0 (ReBAR) | ind_p1 (Spill)
            // at offset 0xFFF8..0x1000C:
            //   indexCount=6 (0xFFF8), instanceCount=1 (0xFFFC) in ReBAR ind_p0;
            //   firstIndex=0 (0x0000), vertexOffset=0 (0x0004), firstInstance=0 (0x0008) in Spill ind_p1.
            let mut ind0_bytes = vec![0u8; GUEST_PAGE_SIZE as usize];
            let mut ind1_bytes = vec![0u8; GUEST_PAGE_SIZE as usize];
            ind0_bytes[0xFFF8..0xFFFC].copy_from_slice(&6u32.to_le_bytes());
            ind0_bytes[0xFFFC..0x10000].copy_from_slice(&1u32.to_le_bytes());
            ind1_bytes[0x0000..0x000C].fill(0);

            let key_src0 = PhysicalPageKey(0xA000);
            let key_src1 = PhysicalPageKey(0xA001);
            let key_dst0 = PhysicalPageKey(0xA002);
            let key_dst1 = PhysicalPageKey(0xA003);
            let key_ind0 = PhysicalPageKey(0xA004);
            let key_ind1 = PhysicalPageKey(0xA005);

            let b_src0 = mirror
                .ensure_native_backing_for_page(key_src0.0, &[src_p0], true, &|dst| {
                    dst.copy_from_slice(&src0_bytes);
                    true
                })
                .expect("src_p0 ReBAR");
            assert_eq!(b_src0.backing, MirrorBacking::Rebar);
            let _ = mirror
                .place_in_spill_slab(key_src1, &src1_bytes, &[src_p1])
                .expect("src_p1 Spill");
            let b_src1 = mirror.lookup_native_binding_by_key(key_src1).unwrap();
            assert_eq!(b_src1.backing, MirrorBacking::Spill);
            assert_ne!(b_src0.memory, b_src1.memory, "src pair must be physically discontiguous");

            let _ = mirror
                .place_in_spill_slab(key_dst0, &vec![0u8; GUEST_PAGE_SIZE as usize], &[dst_p0])
                .expect("dst_p0 Spill");
            let b_dst0 = mirror.lookup_native_binding_by_key(key_dst0).unwrap();
            let b_dst1 = mirror
                .ensure_native_backing_for_page(key_dst1.0, &[dst_p1], true, &|dst| {
                    dst.fill(0);
                    true
                })
                .expect("dst_p1 ReBAR");
            assert_ne!(b_dst0.memory, b_dst1.memory, "dst pair must be physically discontiguous");

            let b_ind0 = mirror
                .ensure_native_backing_for_page(key_ind0.0, &[ind_p0], true, &|dst| {
                    dst.copy_from_slice(&ind0_bytes);
                    true
                })
                .expect("ind_p0 ReBAR");
            let _ = mirror
                .place_in_spill_slab(key_ind1, &ind1_bytes, &[ind_p1])
                .expect("ind_p1 Spill");
            let b_ind1 = mirror.lookup_native_binding_by_key(key_ind1).unwrap();
            assert_ne!(b_ind0.memory, b_ind1.memory, "indirect pair must be physically discontiguous");

            // Frame 0 commits all 6 sparse bindings via the presenter's pre-frame scheduler.
            presenter
                .present_frame(&vk, &RecordedFrame { index: 0, cmds: Vec::new() })
                .expect("present frame 0 bind");

            let copy_src_gva = ((src_p0 as u64) << GUEST_PAGE_SHIFT) + 0xFFF0;
            let copy_dst_gva = ((dst_p0 as u64) << GUEST_PAGE_SHIFT) + 0xFFF0;
            let ib_gva = ((src_p0 as u64) << GUEST_PAGE_SHIFT) + 0xFFF4;
            let ind_gva = ((ind_p0 as u64) << GUEST_PAGE_SHIFT) + 0xFFF8;

            // Verify direct resolver resolves physically discontiguous spans strictly via chunk 2!
            assert!(
                mirror.resolve_guest_bda_range(copy_src_gva, 32).is_none(),
                "VramMirrorPool alone cannot resolve across ReBAR + Spill slabs"
            );
            let chunk2_buf = presenter.page_table().unwrap().sparse_chunk_buffer(2).unwrap();
            let chunk2_bda = presenter.page_table().unwrap().sparse_chunk_bda(2).unwrap();
            assert_eq!(
                presenter.resolve_guest_buffer(copy_src_gva, 32),
                Some((
                    chunk2_buf,
                    copy_src_gva & (SPARSE_CHUNK_BYTES - 1),
                    chunk2_bda + (copy_src_gva & (SPARSE_CHUNK_BYTES - 1)),
                ))
            );
            assert_eq!(
                presenter.resolve_guest_buffer(ib_gva, 24),
                Some((
                    chunk2_buf,
                    ib_gva & (SPARSE_CHUNK_BYTES - 1),
                    chunk2_bda + (ib_gva & (SPARSE_CHUNK_BYTES - 1)),
                ))
            );
            assert_eq!(
                presenter.resolve_guest_buffer(ind_gva, 20),
                Some((
                    chunk2_buf,
                    ind_gva & (SPARSE_CHUNK_BYTES - 1),
                    chunk2_bda + (ind_gva & (SPARSE_CHUNK_BYTES - 1)),
                ))
            );

            // Frame 1 executes ALL THREE fixed-function commands across the physically discontiguous
            // 64 KiB ReBAR | Spill seams: CopyBuffer, DrawIndexedInstanced, and DrawIndirect (indexed)!
            let rt = RenderTargetDesc {
                key: 0x7200_1000,
                width: 64,
                height: 64,
                dxgi_format: 28,
                srv_index: 0,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            presenter.register_target(&vk, &rt).expect("register rt");
            let frame1 = RecordedFrame {
                index: 1,
                cmds: vec![
                    RecordedCmd::CopyBuffer {
                        src_host: copy_src_gva,
                        dst_host: copy_dst_gva,
                        bytes: 32,
                    },
                    RecordedCmd::ClearTarget { target: rt, rgba_bits: [0; 4], rects: Vec::new() },
                    RecordedCmd::SetRenderTargets { colors: vec![rt], depth: None },
                    RecordedCmd::SetPipelineState(GFX_PSO),
                    RecordedCmd::SetPrimitiveTopology(4), // TRIANGLE_LIST
                    RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 64.0, h: 64.0, min_depth: 0.0, max_depth: 1.0 },
                    RecordedCmd::SetScissor { left: 0, top: 0, right: 64, bottom: 64 },
                    RecordedCmd::SetIndexBuffer {
                        buffer_location: ib_gva,
                        size_in_bytes: 24,
                        format: 42, // DXGI_FORMAT_R32_UINT
                    },
                    RecordedCmd::DrawIndexedInstanced {
                        index_count: 6,
                        instance_count: 1,
                        start_index: 0,
                        base_vertex: 0,
                        start_instance: 0,
                    },
                    RecordedCmd::DrawIndirect {
                        args: ind_gva,
                        max_count: 1,
                        stride: 20,
                        indexed: true,
                        count_args: 0,
                    },
                ],
            };
            presenter.present_frame(&vk, &frame1).expect("present frame 1 discontiguous direct resolvers");
            unsafe { vk.device.device_wait_idle().unwrap() };

            let stats = presenter.stats();
            assert_eq!(stats.gpu_copies, 1, "discontiguous CopyBuffer must run on GPU via sparse chunk");
            assert_eq!(stats.copy_fallbacks, 0);
            assert_eq!(stats.indexed_draws, 1, "discontiguous index buffer must bind cleanly via sparse chunk");
            assert_eq!(stats.unindexed_fallbacks, 0);
            assert_eq!(stats.indirect_draws, 1, "discontiguous indirect args must sanitize + draw via sparse chunk");
            assert_eq!(stats.indirect_skipped, [0; 4]);

            // Independently verify all 32 bytes copied across Spill dst_p0 tail + ReBAR dst_p1 head!
            let mut dst0_tail = [0u8; 16];
            let mut dst1_head = [0u8; 16];
            assert!(mirror.overlay_mirrored_reads((key_dst0.0 << GUEST_PAGE_SHIFT) + 0xFFF0, &mut dst0_tail));
            assert!(mirror.overlay_mirrored_reads(key_dst1.0 << GUEST_PAGE_SHIFT, &mut dst1_head));
            assert_eq!(&dst0_tail, &src0_bytes[0xFFF0..0x10000]);
            assert_eq!(&dst1_head, &src1_bytes[0x0000..0x0010]);
        }
        destroy_hidden_test_window(hwnd);
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL/SyncVal errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL/SyncVal warnings: {msgs:?}");
    }

    #[test]
    fn retired_spill_readback_takes_zero_submit_fast_path_with_validation_on() {
        use crate::page_table::{GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, HIGH_FIRST};
        use crate::timeline::GpuProgress;
        use crate::vram_mirror::{MirrorBacking, PhysicalPageKey, VramMirrorConfig};

        let vk = VkContext::new(&crate::VkConfig {
            enable_presentation: true,
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext with Validation=1 + SyncVal ON");
        if !vk.caps.has_sparse_va || !VramMirrorPool::supports_sparse_va_with_flag(&vk, true) {
            return;
        }
        let validation = Arc::clone(&vk.validation);
        let (hinst, hwnd) = create_hidden_test_window("HamletRetiredSpillFastPathTest");
        {
            let mut presenter = VkPresenter::new_with_options(
                &vk,
                hinst,
                hwnd,
                Some(VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20)),
                Some(true),
                None,
            )
            .expect("VkPresenter (sparse VA mode)");
            assert!(presenter.sparse_va_active());
            let mirror = presenter.vram_mirror();

            // Allocate a ReBAR source page and a `gpu_write_excluded` Spill destination page.
            let src_gp = HIGH_FIRST + 4100;
            let dst_gp = HIGH_FIRST + 4101;
            let key_src = PhysicalPageKey(0x6100);
            let key_dst = PhysicalPageKey(0x6101);
            let mut src_v1 = vec![0u8; GUEST_PAGE_SIZE as usize];
            for (i, b) in src_v1[..64].iter_mut().enumerate() {
                *b = 0xA0u8.wrapping_add(i as u8);
            }
            let _ = mirror.mark_gpu_writable_range(key_dst.0 << GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE);
            let b_src = mirror
                .ensure_native_backing_for_page(key_src.0, &[src_gp], true, &|d| {
                    d.copy_from_slice(&src_v1);
                    true
                })
                .expect("ReBAR src page");
            let b_dst = mirror
                .ensure_native_backing_for_page(key_dst.0, &[dst_gp], false, &|d| {
                    d.fill(0x11);
                    true
                })
                .expect("Spill dst page");
            assert_eq!(b_src.backing, MirrorBacking::Rebar);
            assert_eq!(b_dst.backing, MirrorBacking::Spill);

            let src_gva = (src_gp as u64) << GUEST_PAGE_SHIFT;
            let dst_gva = (dst_gp as u64) << GUEST_PAGE_SHIFT;

            // Frame 1 (`present_frame`): GPU CopyBuffer writes 64 bytes into Spill `dst_gva`.
            // `present_frame` records the end-of-frame `ALL_COMMANDS -> HOST_READ` barrier before
            // `vkEndCommandBuffer`, submits Frame 1, and commits `key_dst` as `VramGpuDirty`.
            let frame1 = RecordedFrame {
                index: 1,
                cmds: vec![RecordedCmd::CopyBuffer {
                    src_host: src_gva,
                    dst_host: dst_gva,
                    bytes: 64,
                }],
            };
            presenter.present_frame(&vk, &frame1).expect("present frame 1");
            assert_eq!(
                mirror.page_owner_state(key_dst),
                Some(crate::vram_mirror::PageOwnerState::VramGpuDirty),
                "Spill dst page must be marked VramGpuDirty after CopyBuffer frame submit"
            );

            // Wait for Frame 1 on the GPU timeline (`vkWaitSemaphores` / `vkGetSemaphoreCounterValue`)
            // WITHOUT calling `on_slot_complete` yet — `readback_vram_gpu_dirty_page_with_copy`
            // polls `GpuTimeline::completed()`, advances `completed_epoch`, and takes the
            // zero-submit fast path (0 `vkQueueSubmit2`, 0 `vkWaitForFences`, 0 SyncVal hazards)!
            let tl = presenter.gpu_timeline().expect("gpu_timeline");
            assert_eq!(tl.wait(tl.submitted(), std::time::Duration::from_secs(5)), Some(true));

            assert_eq!(mirror.retired_spill_fast_readbacks(), 0);
            assert_eq!(mirror.sync_submit_readbacks(), 0);
            let mut got_v1 = [0u8; 64];
            let demoted1 = mirror
                .readback_vram_gpu_dirty_page_with_copy(key_dst, |staged, baseline, mask| {
                    assert_eq!(mask, 0x0001);
                    VramMirrorPool::for_each_diff_run(staged, baseline, mask, |off, bytes| {
                        let end = (off + bytes.len()).min(got_v1.len());
                        if off < end {
                            got_v1[off..end].copy_from_slice(&bytes[..end - off]);
                        }
                    });
                })
                .expect("retired Spill readback 1 must succeed");
            assert!(!demoted1);
            assert_eq!(&got_v1, &src_v1[..64], "zero-submit fast path must deliver bit-exact GPU bytes");
            assert_eq!(
                mirror.retired_spill_fast_readbacks(),
                1,
                "retired Spill readback after GpuTimeline completion must take zero-submit fast path"
            );
            assert_eq!(
                mirror.sync_submit_readbacks(),
                0,
                "retired Spill readback must NOT submit any sync readback command buffer"
            );

            // Frame 2 (`submit_offscreen`): overwrite src with new pattern, CopyBuffer -> Spill,
            // finish via `device_wait_idle` + `mark_completed_epoch`, and verify zero-submit fast path again!
            let mut src_v2 = vec![0u8; GUEST_PAGE_SIZE as usize];
            for (i, b) in src_v2[..64].iter_mut().enumerate() {
                *b = 0x50u8.wrapping_add(i as u8);
            }
            assert!(mirror.sync_tier2_dirty_page_from_slice(key_src, &src_v2));
            let frame2 = RecordedFrame {
                index: 2,
                cmds: vec![RecordedCmd::CopyBuffer {
                    src_host: src_gva,
                    dst_host: dst_gva,
                    bytes: 64,
                }],
            };
            assert!(presenter.submit_offscreen(&vk, &frame2).expect("submit_offscreen frame 2"));
            unsafe { vk.device.device_wait_idle().unwrap() };
            let ep2 = mirror.submitted_epoch();
            mirror.mark_completed_epoch(ep2);
            assert_eq!(mirror.completed_epoch(), ep2);

            let mut got_v2 = [0u8; 64];
            let demoted2 = mirror
                .readback_vram_gpu_dirty_page_with_copy(key_dst, |staged, baseline, mask| {
                    assert_eq!(mask, 0x0001);
                    VramMirrorPool::for_each_diff_run(staged, baseline, mask, |off, bytes| {
                        let end = (off + bytes.len()).min(got_v2.len());
                        if off < end {
                            got_v2[off..end].copy_from_slice(&bytes[..end - off]);
                        }
                    });
                })
                .expect("retired Spill readback 2 must succeed");
            assert!(!demoted2);
            assert_eq!(&got_v2, &src_v2[..64], "offscreen zero-submit fast path must deliver bit-exact GPU bytes");
            assert_eq!(mirror.retired_spill_fast_readbacks(), 2);
            assert_eq!(mirror.sync_submit_readbacks(), 0);

            // Part 3: Unretired / in-flight epoch (`snap_epoch > completed_epoch`) MUST fall back
            // cleanly to `sync_readback_slot_64k`!
            mirror.on_submit(0);
            assert!(mirror.mark_gpu_write_4k_slices(key_dst, 0x0001));
            let mut got_v3 = [0u8; 64];
            let demoted3 = mirror
                .readback_vram_gpu_dirty_page_with_copy(key_dst, |staged, _base, mask| {
                    assert_eq!(mask, 0x0001);
                    got_v3.copy_from_slice(&staged[..64]);
                })
                .expect("in-flight Spill fallback readback must succeed");
            assert!(!demoted3);
            assert_eq!(&got_v3, &src_v2[..64]);
            assert_eq!(mirror.retired_spill_fast_readbacks(), 2);
            assert_eq!(
                mirror.sync_submit_readbacks(),
                1,
                "in-flight epoch (snap_epoch > completed_epoch) must fall back to sync_readback_slot_64k"
            );
        }
        destroy_hidden_test_window(hwnd);
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL/SyncVal errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL/SyncVal warnings: {msgs:?}");
    }
}
