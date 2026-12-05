//! `HAMLET_PIXEL_WATCH`: 1x1 texel copies after each pass, written as `pixel_watch.json`
//! (schema `hamlet.pixel_watch/1`, read by `tools\frame_inspector.py --watch`).
//!
//! ```text
//! HAMLET_PIXEL_WATCH=<frame>:x1,y1;x2,y2[;...]   frame = N | +N (N frames after the first 3D frame)
//! HAMLET_PIXEL_WATCH_OUT=<path>                   default pixel_watch_f<frame>.json in the CWD
//! HAMLET_PIXEL_WATCH_FILTER=dxgi=10&2560x1440,... optional `HAMLET_DUMP_FILTER` grammar
//! HAMLET_PIXEL_WATCH_MAX=65536                    staging capacity in texels (default 65,536)
//! HAMLET_PIXEL_WATCH_REF=2560x1440                reference extent of x,y (default: the presenter / window extent)
//! ```
//!
//! `x,y` are in the reference extent (the presenter extent); a target of another extent is
//! sampled at the scaled texel. After every pass that drew (and, with a filter, every
//! dispatch) the bound colour / depth targets are transitioned to `TRANSFER_SRC`, one 1x1
//! region per watched pixel is copied into a per-frame-slot host-visible staging buffer, and
//! the layout is restored. Overflow is counted (`"dropped"`), never an error. Off unless the
//! variable is set: one `Option::is_none()` per command.

use crate::VkContext;
use crate::target_dump::{DumpFilter, FrameSelection, copy_texel_bytes};
use crate::targets::RenderTargetPool;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes reserved per sampled texel (the largest texel, `R32G32B32A32`; keeps `bufferOffset`
/// a multiple of the texel size and of 4).
pub const SLOT_BYTES: u64 = 16;
/// Default staging capacity in texels.
pub const DEFAULT_MAX_TEXELS: usize = 65_536;

// ---------------------------------------------------------------------------------------------
// Shader hashes by title PSO pointer, filled by `hamlet-d3d12x`.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PsoHashes {
    pub vs: u64,
    pub ps: u64,
    pub ms: u64,
    pub cs: u64,
}

static PSO_HASHES: Mutex<Option<HashMap<usize, PsoHashes>>> = Mutex::new(None);

/// Record the stage hashes of the title PSO `pso` (called when a native PSO is first seen).
pub fn register_pso(pso: usize, h: PsoHashes) {
    PSO_HASHES.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, h);
}

pub fn pso_hashes(pso: usize) -> Option<PsoHashes> {
    PSO_HASHES.lock().unwrap().as_ref()?.get(&pso).copied()
}

static SRV_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static UAV_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Count a descriptor fallback (`reason` naming a UAV -> `"uav-fallback"`, else `"srv-fallback"`);
/// attributed to the next recorded watch entry.
pub fn note_fallback(reason: &'static str) {
    if reason.contains("uav") {
        UAV_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    } else {
        SRV_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
}

fn take_hits() -> Vec<(&'static str, u64)> {
    vec![("srv-fallback", SRV_FALLBACKS.swap(0, Ordering::Relaxed)), ("uav-fallback", UAV_FALLBACKS.swap(0, Ordering::Relaxed))]
}

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PixelWatchConfig {
    pub frames: FrameSelection,
    pub pixels: Vec<(u32, u32)>,
    pub out: Option<PathBuf>,
    pub filter: Vec<Vec<DumpFilter>>,
    pub max_texels: usize,
    /// `HAMLET_PIXEL_WATCH_REF=WxH`: the extent `x,y` are given in (default: the presenter extent).
    pub ref_extent: Option<(u32, u32)>,
}

impl PixelWatchConfig {
    /// `+60:1280,720;640,360` -> (`+60`, `[(1280, 720), (640, 360)]`); `None` when malformed.
    pub fn parse(spec: &str) -> Option<(FrameSelection, Vec<(u32, u32)>)> {
        let (frame, pix) = spec.split_once(':')?;
        let frames = FrameSelection::parse(frame);
        if frames.is_empty() {
            return None;
        }
        let mut pixels = Vec::new();
        for p in pix.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let (x, y) = p.split_once(',')?;
            pixels.push((x.trim().parse().ok()?, y.trim().parse().ok()?));
        }
        (!pixels.is_empty()).then_some((frames, pixels))
    }

    pub fn from_env() -> Option<Self> {
        let spec = std::env::var("HAMLET_PIXEL_WATCH").ok().filter(|s| !s.trim().is_empty())?;
        let Some((frames, pixels)) = Self::parse(&spec) else {
            eprintln!("[hamlet-vk] pixel watch off: cannot parse HAMLET_PIXEL_WATCH={spec:?} (want <frame>:x,y[;x,y...], frame N or +N)");
            return None;
        };
        let out = std::env::var_os("HAMLET_PIXEL_WATCH_OUT").filter(|p| !p.is_empty()).map(PathBuf::from);
        let filter = DumpFilter::parse_groups(&std::env::var("HAMLET_PIXEL_WATCH_FILTER").unwrap_or_default());
        let max_texels = std::env::var("HAMLET_PIXEL_WATCH_MAX").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(DEFAULT_MAX_TEXELS);
        let ref_extent = std::env::var("HAMLET_PIXEL_WATCH_REF").ok().and_then(|v| parse_extent(&v));
        let cfg = Self { frames, pixels, out, filter, max_texels, ref_extent };
        eprintln!(
            "[hamlet-vk] pixel watch on: frames {:?} pixels {:?} filter {:?} capacity {} texels ref {:?} -> {}",
            cfg.frames,
            cfg.pixels,
            cfg.filter,
            cfg.max_texels,
            cfg.ref_extent,
            cfg.out.as_ref().map_or("pixel_watch_f<frame>.json".to_string(), |p| p.display().to_string())
        );
        Some(cfg)
    }

    pub fn wants(&self, frame: u64, first_3d: Option<u64>) -> bool {
        self.frames.wants(frame, first_3d)
    }

    pub fn passes(&self, key: u64, dxgi: u32, format: vk::Format, w: u32, h: u32) -> bool {
        self.filter.is_empty() || self.filter.iter().any(|g| g.iter().all(|f| f.matches(key, dxgi, format, w, h)))
    }

    /// Output path of `frame`'s file: `out` as given (a `_f<frame>` suffix before the
    /// extension when several frames are watched), else `pixel_watch_f<frame>.json`.
    pub fn out_path(&self, frame: u64) -> PathBuf {
        match &self.out {
            None => PathBuf::from(format!("pixel_watch_f{frame}.json")),
            Some(p) if self.frames.absolute.len() + self.frames.after_3d.len() <= 1 => p.clone(),
            Some(p) => {
                let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
                p.with_file_name(format!("{stem}_f{frame}{ext}"))
            }
        }
    }
}

/// `2560x1440` -> `(2560, 1440)`.
pub fn parse_extent(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.trim().split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// The texel of a `tw` x `th` target sampled for the watched pixel `(px, py)` of a
/// `ref_w` x `ref_h` reference extent (scaled, clamped to the target).
pub fn scale_pixel(px: u32, py: u32, (ref_w, ref_h): (u32, u32), (tw, th): (u32, u32)) -> (u32, u32) {
    let s = |p: u32, t: u32, r: u32| (p as u64 * t as u64 / r.max(1) as u64).min(t.saturating_sub(1) as u64) as u32;
    (s(px, tw, ref_w), s(py, th, ref_h))
}

// ---------------------------------------------------------------------------------------------
// Recorded samples
// ---------------------------------------------------------------------------------------------

/// One sampled texel: watched pixel index, sampled texel, staging offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    pub pixel: usize,
    pub tx: u32,
    pub ty: u32,
    pub offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSample {
    pub role: String,
    pub key: u64,
    pub vk_format: i32,
    pub dxgi: u32,
    pub extent: [u32; 2],
    pub bpp: u32,
    pub samples: Vec<Sample>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Entry {
    pub cmd: usize,
    pub seq: Option<u32>,
    pub kind: String,
    pub pso: usize,
    pub targets: Vec<TargetSample>,
    pub hits: Vec<(&'static str, u64)>,
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *const u8,
    capacity: u64,
}

/// One frame's recording state (staging is per frame slot).
pub struct PixelWatch {
    pub cfg: PixelWatchConfig,
    device: ash::Device,
    staging: Vec<Staging>,
    slot: usize,
    used: u64,
    pub dropped: u64,
    pub entries: Vec<Entry>,
    pub frame: u64,
    ref_extent: (u32, u32),
}

unsafe impl Send for PixelWatch {}

impl PixelWatch {
    /// One staging buffer per frame slot (`slots` = frames in flight): host visible and coherent,
    /// persistently mapped, so a watched frame never overwrites a copy still in flight.
    pub fn new(vk: &VkContext, cfg: PixelWatchConfig, slots: usize) -> Result<Self> {
        let d = vk.device.clone();
        let capacity = cfg.max_texels as u64 * SLOT_BYTES;
        let mut staging = Vec::new();
        for _ in 0..slots.max(1) {
            let info = vk::BufferCreateInfo::default().size(capacity).usage(vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { d.create_buffer(&info, None) }.context("pixel watch staging buffer")?;
            let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
            let memory = match crate::host_mem::host_visible_alloc(vk, &d, reqs, false) {
                Ok(m) => m,
                Err(e) => {
                    unsafe { d.destroy_buffer(buffer, None) };
                    return Err(e);
                }
            };
            let ptr = unsafe {
                if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                    bail!("pixel watch bind: {e}");
                }
                match crate::own_ranges::map(&d, memory, reqs.size, "pixel-watch") {
                    Ok(p) => p as *const u8,
                    Err(e) => {
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                        bail!("pixel watch map: {e}");
                    }
                }
            };
            staging.push(Staging { buffer, memory, ptr, capacity });
        }
        Ok(Self { cfg, device: d, staging, slot: 0, used: 0, dropped: 0, entries: Vec::new(), frame: 0, ref_extent: (1, 1) })
    }

    /// Start recording frame `frame` into frame slot `slot`.
    pub fn begin(&mut self, frame: u64, slot: usize, ref_extent: (u32, u32)) {
        self.frame = frame;
        self.slot = slot % self.staging.len();
        self.used = 0;
        self.dropped = 0;
        self.entries.clear();
        self.ref_extent = ref_extent;
        let _ = take_hits();
    }

    /// Reserve staging for `n` texels; `None` (and `dropped += n`) when it does not fit.
    pub fn alloc(&mut self, n: u64) -> Option<u64> {
        let cap = self.staging[self.slot].capacity;
        if self.used + n * SLOT_BYTES > cap {
            self.dropped += n;
            return None;
        }
        let o = self.used;
        self.used += n * SLOT_BYTES;
        Some(o)
    }

    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    /// Record the 1x1 copies of `keys` (`(key, role)`) after command `ci`. The caller has
    /// ended the open pass. Returns the number of copies recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        targets: &mut RenderTargetPool,
        ci: usize,
        seq: Option<u32>,
        kind: &str,
        pso: usize,
        keys: &[(u64, String)],
    ) -> usize {
        let d = self.device.clone();
        let mut entry = Entry { cmd: ci, seq, kind: kind.to_string(), pso, hits: take_hits(), ..Default::default() };
        let mut copies = 0;
        for (key, role) in keys {
            let Some(t) = targets.get(*key) else { continue };
            if !t.transfer_src || t.layout == vk::ImageLayout::UNDEFINED {
                continue;
            }
            if !self.cfg.passes(*key, t.desc.dxgi_format, t.format, t.extent.width, t.extent.height) {
                continue;
            }
            let Some(bpp) = copy_texel_bytes(t) else { continue };
            let Some(base) = self.alloc(self.cfg.pixels.len() as u64) else { continue };
            let (old, buffer) = (t.layout, self.staging[self.slot].buffer);
            targets.get_mut(*key).unwrap().transition(&d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let t = targets.get(*key).unwrap();
            let aspect = if t.is_depth() { vk::ImageAspectFlags::DEPTH } else { t.aspect };
            let ext = (t.extent.width, t.extent.height);
            let mut ts = TargetSample {
                role: role.clone(),
                key: *key,
                vk_format: t.format.as_raw(),
                dxgi: t.desc.dxgi_format,
                extent: [ext.0, ext.1],
                bpp,
                samples: Vec::new(),
            };
            let mut regions = Vec::with_capacity(self.cfg.pixels.len());
            for (i, &(px, py)) in self.cfg.pixels.iter().enumerate() {
                let (tx, ty) = scale_pixel(px, py, self.ref_extent, ext);
                let offset = base + i as u64 * SLOT_BYTES;
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                        .image_offset(vk::Offset3D { x: tx as i32, y: ty as i32, z: 0 })
                        .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 }),
                );
                ts.samples.push(Sample { pixel: i, tx, ty, offset });
                copies += 1;
            }
            if !regions.is_empty() {
                unsafe { d.cmd_copy_image_to_buffer(cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &regions) };
            }
            targets.get_mut(*key).unwrap().transition(&d, cmd, old);
            entry.targets.push(ts);
        }
        if !entry.targets.is_empty() {
            self.entries.push(entry);
        }
        copies
    }

    /// Once per frame after the last copy: make the transfer writes visible to the host read
    /// that follows the frame fence.
    pub fn end_frame(&mut self, cmd: vk::CommandBuffer) {
        if self.used == 0 {
            return;
        }
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host)) };
    }

    /// After the frame fence signalled: read the staging slot and write the JSON file
    /// (temp file + rename). `work_text(n)` names GPU work `n` (markers on).
    pub fn finish(&mut self, work_text: &dyn Fn(u32) -> Option<String>) -> Result<PathBuf> {
        let st = &self.staging[self.slot];
        let bytes: Vec<u8> = (0..self.used as usize).map(|i| unsafe { st.ptr.add(i).read_volatile() }).collect();
        let json = render_json(self.frame, self.ref_extent, &self.cfg.pixels, self.dropped, &self.entries, &bytes, work_text);
        let path = self.cfg.out_path(self.frame);
        if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| format!("rename to {}", path.display()))?;
        Ok(path)
    }
}

impl Drop for PixelWatch {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for s in self.staging.drain(..) {
                self.device.destroy_buffer(s.buffer, None);
                crate::own_ranges::free(&self.device, s.memory);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------------

fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

/// The `hamlet.pixel_watch/1` document (one entry per line). `bytes` = the staging contents
/// (`Sample::offset` indexes it); raw texels are little-endian lowercase hex.
pub fn render_json(
    frame: u64,
    ref_extent: (u32, u32),
    pixels: &[(u32, u32)],
    dropped: u64,
    entries: &[Entry],
    bytes: &[u8],
    work_text: &dyn Fn(u32) -> Option<String>,
) -> String {
    let mut o = String::new();
    o.push_str(&format!("{{\"schema\":\"hamlet.pixel_watch/1\",\"frame\":{frame},\"ref_extent\":[{},{}],\"dropped\":{dropped},\"pixels\":[", ref_extent.0, ref_extent.1));
    o.push_str(&pixels.iter().map(|(x, y)| format!("{{\"x\":{x},\"y\":{y}}}")).collect::<Vec<_>>().join(","));
    o.push_str("],\"entries\":[\n");
    for (ei, e) in entries.iter().enumerate() {
        let seq = e.seq.map_or("null".to_string(), |n| n.to_string());
        o.push_str(&format!("{{\"cmd\":{},\"seq\":{seq},\"when\":\"after\",\"kind\":\"{}\",\"pso\":\"0x{:x}\"", e.cmd, esc(&e.kind), e.pso));
        if let Some(h) = pso_hashes(e.pso) {
            let parts: Vec<String> = [("vs", h.vs), ("ps", h.ps), ("ms", h.ms), ("cs", h.cs)]
                .iter()
                .filter(|(_, v)| *v != 0)
                .map(|(k, v)| format!("\"{k}\":\"{v:016x}\""))
                .collect();
            o.push_str(&format!(",\"shaders\":{{{}}}", parts.join(",")));
        }
        if let Some(w) = e.seq.and_then(work_text) {
            o.push_str(&format!(",\"work\":\"{}\"", esc(&w)));
        }
        o.push_str(",\"targets\":[");
        for (ti, t) in e.targets.iter().enumerate() {
            if ti > 0 {
                o.push(',');
            }
            o.push_str(&format!(
                "{{\"role\":\"{}\",\"key\":\"0x{:x}\",\"vk_format\":{},\"dxgi\":{},\"extent\":[{},{}],\"texels\":[",
                esc(&t.role),
                t.key,
                t.vk_format,
                t.dxgi,
                t.extent[0],
                t.extent[1]
            ));
            for (si, s) in t.samples.iter().enumerate() {
                if si > 0 {
                    o.push(',');
                }
                let (px, py) = pixels[s.pixel];
                let raw: String = (0..t.bpp as u64)
                    .map(|i| bytes.get((s.offset + i) as usize).map_or("??".to_string(), |b| format!("{b:02x}")))
                    .collect();
                o.push_str(&format!("{{\"x\":{px},\"y\":{py},\"tx\":{},\"ty\":{},\"raw\":\"{raw}\"}}", s.tx, s.ty));
            }
            o.push_str("]}");
        }
        o.push_str("],\"hits\":{");
        o.push_str(&e.hits.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect::<Vec<_>>().join(","));
        o.push_str("}}");
        o.push_str(if ei + 1 < entries.len() { ",\n" } else { "\n" });
    }
    o.push_str("]}\n");
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_specs() {
        let (f, p) = PixelWatchConfig::parse("+60:1280,720;640,360").unwrap();
        assert_eq!((f.absolute.clone(), f.after_3d.clone()), (vec![], vec![60]));
        assert_eq!(p, vec![(1280, 720), (640, 360)]);
        let (f, p) = PixelWatchConfig::parse("2191:0,0").unwrap();
        assert_eq!((f.absolute.clone(), p), (vec![2191], vec![(0, 0)]));
        for bad in ["x", "", "+60", "+60:", "+60:1,2;x,3", "+60:5", "bogus:1,2"] {
            assert!(PixelWatchConfig::parse(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn reference_extent_parses() {
        assert_eq!(parse_extent("2560x1440"), Some((2560, 1440)));
        assert_eq!(parse_extent(" 1920 X 1080 "), Some((1920, 1080)));
        for bad in ["", "2560", "0x10", "ax1"] {
            assert!(parse_extent(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn pixel_scaling_and_clamp() {
        assert_eq!(scale_pixel(1280, 720, (2560, 1440), (1280, 720)), (640, 360));
        assert_eq!(scale_pixel(1280, 720, (2560, 1440), (2560, 1440)), (1280, 720));
        assert_eq!(scale_pixel(2559, 1439, (2560, 1440), (80, 45)), (79, 44));
        // Outside the reference extent: clamped to the last texel.
        assert_eq!(scale_pixel(9999, 9999, (2560, 1440), (64, 64)), (63, 63));
        assert_eq!(scale_pixel(5, 5, (0, 0), (4, 4)), (3, 3));
    }

    fn cfg(max: usize) -> PixelWatchConfig {
        PixelWatchConfig { frames: FrameSelection::parse("1"), pixels: vec![(1, 2), (3, 4)], out: None, filter: Vec::new(), max_texels: max, ref_extent: None }
    }

    #[test]
    fn out_paths() {
        let mut c = cfg(4);
        assert_eq!(c.out_path(7), PathBuf::from("pixel_watch_f7.json"));
        c.out = Some(PathBuf::from("a/w.json"));
        assert_eq!(c.out_path(7), PathBuf::from("a/w.json"));
        c.frames = FrameSelection::parse("1,+2");
        assert_eq!(c.out_path(7), PathBuf::from("a/w_f7.json"));
    }

    /// Slot arithmetic without a device: offsets are multiples of 16 and never pass the
    /// capacity; overflow is counted.
    #[test]
    fn staging_arithmetic_counts_overflow() {
        let (mut used, mut dropped, cap) = (0u64, 0u64, 5 * SLOT_BYTES);
        let mut alloc = |n: u64| {
            if used + n * SLOT_BYTES > cap {
                dropped += n;
                None
            } else {
                let o = used;
                used += n * SLOT_BYTES;
                Some(o)
            }
        };
        assert_eq!(alloc(2), Some(0));
        assert_eq!(alloc(2), Some(32));
        assert_eq!(alloc(2), None);
        assert_eq!(alloc(1), Some(64));
        assert_eq!(alloc(1), None);
        assert_eq!((used, dropped), (80, 3));
        assert!(used <= cap && used % SLOT_BYTES == 0);
    }

    fn golden_entry() -> (Vec<Entry>, Vec<u8>) {
        let mut bytes = vec![0u8; 32];
        bytes[..8].copy_from_slice(&[0x00, 0x3c, 0x00, 0x40, 0x00, 0x38, 0x00, 0x34]);
        bytes[16..20].copy_from_slice(&[0x00, 0x00, 0x80, 0x3e]);
        let rtv = TargetSample {
            role: "rtv0".into(),
            key: 0x2558ec01b20,
            vk_format: 97,
            dxgi: 10,
            extent: [1280, 720],
            bpp: 8,
            samples: vec![Sample { pixel: 0, tx: 640, ty: 360, offset: 0 }],
        };
        let dsv = TargetSample {
            role: "dsv".into(),
            key: 0x2558ec01c00,
            vk_format: 126,
            dxgi: 40,
            extent: [1280, 720],
            bpp: 4,
            samples: vec![Sample { pixel: 0, tx: 640, ty: 360, offset: 16 }],
        };
        (vec![Entry { cmd: 7761, seq: Some(12), kind: "draw-indexed".into(), pso: 0x258bddcc4a0, targets: vec![rtv, dsv], hits: vec![("srv-fallback", 2), ("uav-fallback", 0)] }], bytes)
    }

    #[test]
    fn json_matches_the_golden_file_and_the_inspector_schema() {
        let (entries, bytes) = golden_entry();
        register_pso(0x258bddcc4a0, PsoHashes { vs: 0x5dc15bee0b3a8ffb, ps: 0x0f48228dfb0b2e47, ms: 0, cs: 0 });
        let j = render_json(2191, (1280, 720), &[(1280, 720)], 3, &entries, &bytes, &|n| (n == 12).then(|| "draw \"x\"".to_string()));
        let golden = include_str!("../tests/data/pixel_watch_golden.json");
        assert_eq!(j, golden, "regenerate crates/hamlet-vk/tests/data/pixel_watch_golden.json if the schema changed on purpose");
        // The documented keys of `tools\frame_inspector.py` are all present.
        for k in [
            "\"schema\":\"hamlet.pixel_watch/1\"",
            "\"frame\":2191",
            "\"ref_extent\":[1280,720]",
            "\"pixels\":[{\"x\":1280,\"y\":720}]",
            "\"cmd\":7761",
            "\"seq\":12",
            "\"when\":\"after\"",
            "\"kind\":\"draw-indexed\"",
            "\"pso\":\"0x258bddcc4a0\"",
            "\"shaders\":{\"vs\":\"5dc15bee0b3a8ffb\",\"ps\":\"0f48228dfb0b2e47\"}",
            "\"role\":\"rtv0\"",
            "\"vk_format\":97",
            "\"raw\":\"003c004000380034\"",
            "\"raw\":\"0000803e\"",
            "\"hits\":{\"srv-fallback\":2,\"uav-fallback\":0}",
        ] {
            assert!(j.contains(k), "missing {k} in {j}");
        }
    }

    #[test]
    fn json_without_work_text_or_hashes() {
        let (mut entries, bytes) = golden_entry();
        entries[0].pso = 0x1; // never registered
        entries[0].seq = None;
        let j = render_json(1, (2, 2), &[(0, 0)], 0, &entries, &bytes, &|_| None);
        assert!(j.contains("\"seq\":null") && !j.contains("shaders") && !j.contains("\"work\""), "{j}");
        let empty = render_json(1, (2, 2), &[(0, 0)], 0, &[], &[], &|_| None);
        assert!(empty.ends_with("\"entries\":[\n]}\n"));
    }

    // -----------------------------------------------------------------------------------------
    // Live RX 7800 XT, VVL + Sync Validation ON.
    // -----------------------------------------------------------------------------------------
    #[test]
    fn pixel_watch_texel_copy_vvl_clean() {
        use crate::frame::RenderTargetDesc;
        use crate::{VkConfig, VkContext};
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-M6P3M6B-PixelWatch".into(), ..Default::default() }).expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        let out = std::env::temp_dir().join(format!("hamlet_pixel_watch_test_{}.json", std::process::id()));
        let mut pw_out = None;
        {
            let mut targets = RenderTargetPool::new(&vk);
            let desc = |key: u64, dxgi: u32, is_depth: bool, srv: u32| RenderTargetDesc {
                key,
                width: 64,
                height: 32,
                dxgi_format: dxgi,
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + srv,
                is_depth,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            assert!(targets.ensure(&vk, &desc(0x5000, 10, false, 40)).expect("rgba16f target")); // R16G16B16A16_FLOAT
            assert!(targets.ensure(&vk, &desc(0x5001, 40, true, 41)).expect("depth target")); // D32_FLOAT
            let cfg = PixelWatchConfig {
                frames: FrameSelection::parse("1"),
                pixels: vec![(10, 20), (63, 31), (1000, 1000)],
                out: Some(out.clone()),
                filter: Vec::new(),
                max_texels: 5,
                ref_extent: None,
            };
            let mut pw = PixelWatch::new(&vk, cfg, 2).expect("pixel watch");
            let d = &vk.device;
            unsafe {
                let cp = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None).unwrap();
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1)).unwrap()[0];
                // Two frames through the same slot pair, to exercise the per-slot staging reuse.
                for (frame, slot) in [(1u64, 0usize), (2, 1)] {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                    if frame == 1 {
                        targets.init_fresh(cmd);
                    }
                    targets.clear_color(cmd, 0x5000, 0, [1.0f32.to_bits(), 2.0f32.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits()], &[]);
                    targets.clear_depth(cmd, 0x5001, 0, 3, 0.25, 0, &[]);
                    pw.begin(frame, slot, (64, 32));
                    let keys = [(0x5000u64, "rtv0".to_string()), (0x5001u64, "dsv".to_string())];
                    // 3 pixels x 2 targets = 6 texels into a 5-texel buffer: the depth copy overflows.
                    let n = pw.record(cmd, &mut targets, 5, Some(1), "draw", 0xabc, &keys);
                    assert_eq!(n, 3, "colour copies recorded; depth dropped");
                    assert_eq!(pw.dropped, 3);
                    pw.end_frame(cmd);
                    targets.rest_all(cmd);
                    d.end_command_buffer(cmd).unwrap();
                    let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                    let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
                    {
                        let q = vk.graphics_queue.lock().unwrap();
                        d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
                    }
                    d.device_wait_idle().unwrap();
                    let p = pw.finish(&|_| None).expect("write json");
                    pw_out = Some(std::fs::read_to_string(&p).unwrap());
                    d.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
                }
                // Second pass over the same targets with enough capacity: colour + depth.
                pw.cfg.pixels = vec![(10, 20)];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                pw.begin(3, 0, (64, 32));
                let keys = [(0x5000u64, "rtv0".to_string()), (0x5001u64, "dsv".to_string())];
                assert_eq!(pw.record(cmd, &mut targets, 6, None, "dispatch", 0, &keys), 2);
                assert_eq!(pw.dropped, 0);
                pw.end_frame(cmd);
                targets.rest_all(cmd);
                d.end_command_buffer(cmd).unwrap();
                let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
                {
                    let q = vk.graphics_queue.lock().unwrap();
                    d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
                }
                d.device_wait_idle().unwrap();
                let p = pw.finish(&|_| None).expect("write json");
                let j = std::fs::read_to_string(&p).unwrap();
                assert!(j.contains("\"raw\":\"003c004000380034\""), "RGBA16F clear (1, 2, 0.5, 0.25): {j}");
                assert!(j.contains("\"raw\":\"0000803e\""), "D32 clear 0.25: {j}");
                d.destroy_command_pool(cp, None);
            }
            drop(pw);
        }
        let first = pw_out.expect("first json");
        assert!(first.contains("\"dropped\":3") && first.contains("\"tx\":63,\"ty\":31") && first.contains("\"x\":1000,\"y\":1000"), "{first}");
        assert!(first.contains("\"raw\":\"003c004000380034\""), "{first}");
        let _ = std::fs::remove_file(&out);
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }
}
