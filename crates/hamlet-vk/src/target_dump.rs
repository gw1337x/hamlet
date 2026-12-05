//! Opt-in render-target readback for diagnosing the frame chain (m6 p3d).
//!
//! `HAMLET_DUMP_TARGETS=<dir>` + `HAMLET_DUMP_TARGETS_FRAME=<N>[,<M>...]`: at the end of the
//! recorded frame `N` (after every pass, before the targets go back to their resting layouts)
//! each presenter-owned target at least `HAMLET_DUMP_TARGETS_MIN` (default 1280) pixels wide,
//! with a known texel size, is copied (layer 0, mip 0; depth aspect only for depth targets)
//! into a host-visible buffer. Once the frame's fence signals, every copy is written raw to
//! `<dir>/f<N>_<key>_<w>x<h>_vk<format>_dxgi<format>.raw` and summarised on stderr (bytes
//! that are not zero). Off unless the variable is set: no per-frame cost.
//!
//! A frame entry `+N` (m6 p3e) means `N` frames after the first recorded frame with a mesh
//! draw (the first 3D frame), whose index differs from run to run with cache warmth.

use crate::targets::TargetImage;
use anyhow::{Context, Result};
use ash::vk;
use std::path::PathBuf;

/// Frames picked by a `N[,+M,...]` list: absolute indices, or `+M` after the first 3D frame.
#[derive(Debug, Clone, Default)]
pub struct FrameSelection {
    pub absolute: Vec<u64>,
    pub after_3d: Vec<u64>,
}

impl FrameSelection {
    pub fn parse(s: &str) -> Self {
        let mut sel = Self::default();
        for t in s.split(',').map(str::trim) {
            if let Some(r) = t.strip_prefix('+') {
                sel.after_3d.extend(r.parse::<u64>().ok());
            } else {
                sel.absolute.extend(t.parse::<u64>().ok());
            }
        }
        sel.absolute.sort_unstable();
        sel.absolute.dedup();
        sel
    }

    pub fn is_empty(&self) -> bool {
        self.absolute.is_empty() && self.after_3d.is_empty()
    }

    /// `first_3d`: index of the first frame with a mesh draw, once seen.
    pub fn wants(&self, frame: u64, first_3d: Option<u64>) -> bool {
        self.absolute.binary_search(&frame).is_ok() || first_3d.is_some_and(|f| self.after_3d.iter().any(|&n| f + n == frame))
    }
}

#[derive(Debug, Clone)]
pub struct TargetDumpConfig {
    pub dir: PathBuf,
    pub frames: FrameSelection,
    pub min_width: u32,
    /// `HAMLET_DUMP_TARGETS_MAX`: skip targets wider than this (m6 p3f: a full dump with the
    /// 3840-wide targets took 28 s in one frame and tripped the title's 30 s watchdog).
    pub max_width: u32,
    /// Total readback bytes per dumped frame.
    pub max_bytes: u64,
    /// `HAMLET_DUMP_TARGETS_DEPTH=1`: depth targets only (fits small shadow maps under the cap).
    pub depth_only: bool,
    /// `HAMLET_DUMP_STENCIL=1`: also dump the `STENCIL` aspect (`u8`, `stencil_` tag) of depth-stencil targets.
    pub dump_stencil: bool,
    /// `HAMLET_DUMP_MIPS=1`: dump every mip `0..mips` of each matching target
    /// (`f<N>_<key>_mip<M>_<w>x<h>_vk<fmt>_dxgi<fmt>.raw`).
    pub dump_mips: bool,
    /// `HAMLET_DUMP_FILTER` (m6 p3h): only targets matching one of these terms are dumped
    /// (the 3 GiB cap and the key order otherwise hid the G-buffer albedo and HDR targets).
    pub filter: Vec<Vec<DumpFilter>>,
    /// `HAMLET_SNAP_CMDS` (m6 p3h): also copy the filtered targets *before* these command
    /// indices of the dump frame (`step=<k>`: before every k-th command), to find the first
    /// pass that writes a bad value. Files get a `c<index>_` tag.
    pub snaps: SnapSelection,
}

/// Command indices of the dump frame to snapshot before.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapSelection {
    pub list: Vec<usize>,
    pub step: usize,
    /// `passes`: after every pass that drew into a filtered colour target.
    pub passes: bool,
    /// `disp:<x>x<y>x<z>`: after every direct dispatch of that group count (every filtered
    /// target).
    pub dispatches: Vec<[u32; 3]>,
    /// `depth:<dxgi>` (m6 p3i): before every target change that binds a depth target of that
    /// DXGI format.
    pub depth_binds: Vec<u32>,
    /// `predisp:<x>x<y>x<z>` (m6 p3i): before every direct dispatch of that group count.
    pub pre_dispatches: Vec<[u32; 3]>,
    /// `after-depth:<dxgi>` (m6 p3i): no snapshot before the first target change that binds a
    /// depth target of that DXGI format (keeps the 3 GiB cap for the late passes).
    pub arm_depth: Option<u32>,
    /// `arm-clear:<dxgi>` (m6 p3k1): no snapshot before the first colour clear of a target of
    /// that DXGI format (arms late post-process chains).
    pub arm_clear: Option<u32>,
    /// `bound` (m6 p3lb): the dispatch / index snapshots take only the filtered targets that
    /// were bound as a colour target earlier in the frame (one HDR target instead of all nine).
    pub bound: bool,
}

impl SnapSelection {
    pub fn parse(s: &str) -> Self {
        let mut sel = Self::default();
        for t in s.split(',').map(str::trim) {
            if t == "passes" {
                sel.passes = true;
            } else if t == "bound" {
                sel.bound = true;
            } else if let Some(g) = t.strip_prefix("disp:") {
                let v: Vec<u32> = g.split('x').filter_map(|x| x.parse().ok()).collect();
                if v.len() == 3 {
                    sel.dispatches.push([v[0], v[1], v[2]]);
                }
            } else if let Some(g) = t.strip_prefix("arm-clear:") {
                sel.arm_clear = g.parse().ok();
            } else if let Some(g) = t.strip_prefix("after-depth:") {
                sel.arm_depth = g.parse().ok();
            } else if let Some(g) = t.strip_prefix("predisp:") {
                let v: Vec<u32> = g.split('x').filter_map(|x| x.parse().ok()).collect();
                if v.len() == 3 {
                    sel.pre_dispatches.push([v[0], v[1], v[2]]);
                }
            } else if let Some(g) = t.strip_prefix("depth:") {
                sel.depth_binds.extend(g.parse::<u32>().ok());
            } else if let Some(k) = t.strip_prefix("step=") {
                sel.step = k.parse().unwrap_or(0);
            } else if let Ok(i) = t.parse() {
                sel.list.push(i);
            }
        }
        sel.list.sort_unstable();
        sel.list.dedup();
        sel
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty() && self.step == 0 && !self.passes && self.dispatches.is_empty() && self.depth_binds.is_empty() && self.pre_dispatches.is_empty()
    }

    pub fn wants(&self, index: usize) -> bool {
        (self.step > 0 && index > 0 && index % self.step == 0) || self.list.binary_search(&index).is_ok()
    }
}

/// One `HAMLET_DUMP_FILTER` term: `dxgi=<n>` (DXGI format), `vk=<n>` (Vulkan format),
/// `key=<hex>`, `<w>x<h>` (extent). Groups are comma separated, terms in a group joined by
/// `&`; a target passes if every term of one group matches (`dxgi=10&2560x1440`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DumpFilter {
    Dxgi(u32),
    Vk(i32),
    Key(u64),
    Extent(u32, u32),
    /// `maxw=<n>` (m6 p3m8): targets at most `n` texels wide (small mask / grid images whose
    /// exact extent is not known before the run).
    MaxWidth(u32),
}

impl DumpFilter {
    /// `a&b,c` -> `[[a, b], [c]]` (unparsable terms dropped, empty groups dropped).
    pub fn parse_groups(s: &str) -> Vec<Vec<Self>> {
        s.split(',').map(|g| Self::parse_list(&g.replace('&', ","))).filter(|g| !g.is_empty()).collect()
    }

    pub fn parse_list(s: &str) -> Vec<Self> {
        s.split(',')
            .map(str::trim)
            .filter_map(|t| {
                if let Some(v) = t.strip_prefix("dxgi=") {
                    v.parse().ok().map(Self::Dxgi)
                } else if let Some(v) = t.strip_prefix("vk=") {
                    v.parse().ok().map(Self::Vk)
                } else if let Some(v) = t.strip_prefix("key=") {
                    u64::from_str_radix(v.trim_start_matches("0x"), 16).ok().map(Self::Key)
                } else if let Some(v) = t.strip_prefix("maxw=") {
                    v.parse().ok().map(Self::MaxWidth)
                } else {
                    let (w, h) = t.split_once('x')?;
                    Some(Self::Extent(w.parse().ok()?, h.parse().ok()?))
                }
            })
            .collect()
    }

    pub fn matches(&self, key: u64, dxgi: u32, vk_format: vk::Format, width: u32, height: u32) -> bool {
        match *self {
            Self::Dxgi(d) => d == dxgi,
            Self::Vk(v) => v == vk_format.as_raw(),
            Self::Key(k) => k == key,
            Self::Extent(w, h) => w == width && h == height,
            Self::MaxWidth(w) => width <= w,
        }
    }
}

impl TargetDumpConfig {
    pub fn from_env() -> Option<Self> {
        let dir = std::env::var_os("HAMLET_DUMP_TARGETS").filter(|p| !p.is_empty())?;
        let frames = FrameSelection::parse(&std::env::var("HAMLET_DUMP_TARGETS_FRAME").unwrap_or_default());
        let min_width = std::env::var("HAMLET_DUMP_TARGETS_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1280);
        let depth_only = std::env::var("HAMLET_DUMP_TARGETS_DEPTH").is_ok_and(|v| v == "1");
        let dump_stencil = std::env::var("HAMLET_DUMP_STENCIL").is_ok_and(|v| v == "1");
        let dump_mips = std::env::var("HAMLET_DUMP_MIPS").is_ok_and(|v| v == "1");
        let max_width = std::env::var("HAMLET_DUMP_TARGETS_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(u32::MAX);
        let filter = DumpFilter::parse_groups(&std::env::var("HAMLET_DUMP_FILTER").unwrap_or_default());
        let snaps = SnapSelection::parse(&std::env::var("HAMLET_SNAP_CMDS").unwrap_or_default());
        let cfg = Self { dir: PathBuf::from(dir), frames, min_width, max_width, max_bytes: 3 << 30, depth_only, dump_stencil, dump_mips, filter, snaps };
        eprintln!(
            "[hamlet-vk] target dump on: frames {:?} width {}..={}{}{}{} filter {:?} snaps {:?} -> {}",
            cfg.frames,
            cfg.min_width,
            cfg.max_width,
            if depth_only { " depth only" } else { "" },
            if dump_stencil { " +stencil" } else { "" },
            if dump_mips { " +mips" } else { "" },
            cfg.filter,
            cfg.snaps,
            cfg.dir.display()
        );
        Some(cfg)
    }

    pub fn wants(&self, frame: u64, first_3d: Option<u64>) -> bool {
        self.frames.wants(frame, first_3d)
    }

    /// `true` when the filter is empty or one of its terms matches.
    pub fn passes(&self, key: u64, dxgi: u32, vk_format: vk::Format, width: u32, height: u32) -> bool {
        self.filter.is_empty() || self.filter.iter().any(|g| g.iter().all(|f| f.matches(key, dxgi, vk_format, width, height)))
    }
}

#[cfg(test)]
mod frame_selection_tests {
    use super::FrameSelection;

    #[test]
    fn absolute_and_relative_entries() {
        let s = FrameSelection::parse("4600, +60,+120,x,4500");
        assert_eq!(s.absolute, vec![4500, 4600]);
        assert_eq!(s.after_3d, vec![60, 120]);
        assert!(s.wants(4600, None));
        assert!(!s.wants(2500, None));
        assert!(s.wants(2500, Some(2440)));
        assert!(s.wants(2560, Some(2440)));
        assert!(!s.wants(2501, Some(2440)));
        assert!(FrameSelection::parse("").is_empty());
    }

    #[test]
    fn dump_filter_terms() {
        use super::DumpFilter as F;
        let f = F::parse_list("dxgi=29, vk=97,key=0x1a2b,2560x1440,bogus");
        assert_eq!(f, vec![F::Dxgi(29), F::Vk(97), F::Key(0x1a2b), F::Extent(2560, 1440)]);
        assert!(f[0].matches(1, 29, ash::vk::Format::UNDEFINED, 1, 1));
        assert!(!f[0].matches(1, 28, ash::vk::Format::UNDEFINED, 1, 1));
        assert!(f[1].matches(1, 0, ash::vk::Format::R16G16B16A16_SFLOAT, 1, 1));
        assert!(f[2].matches(0x1a2b, 0, ash::vk::Format::UNDEFINED, 1, 1));
        assert!(f[3].matches(9, 0, ash::vk::Format::UNDEFINED, 2560, 1440));
        assert!(F::parse_list("").is_empty());
        assert_eq!(F::parse_groups("dxgi=10&2560x1440, key=ff,"), vec![vec![F::Dxgi(10), F::Extent(2560, 1440)], vec![F::Key(0xff)]]);
        let s = super::SnapSelection::parse("step=100, 7,3");
        assert_eq!((s.step, s.list.clone()), (100, vec![3, 7]));
        assert!(s.wants(200) && s.wants(7) && !s.wants(0) && !s.wants(150));
        assert!(super::SnapSelection::parse("passes").passes && !super::SnapSelection::parse("passes").is_empty());
        assert_eq!(super::SnapSelection::parse("disp:320x180x1,disp:bad").dispatches, vec![[320, 180, 1]]);
    }

    /// m6 p3m8: `maxw=<n>` passes every target at most `n` texels wide and combines with `&`.
    #[test]
    fn dump_filter_max_width_term() {
        use super::DumpFilter as F;
        let g = F::parse_groups("maxw=400&dxgi=42, dxgi=10&2560x1440, maxw=bad");
        assert_eq!(g, vec![vec![F::MaxWidth(400), F::Dxgi(42)], vec![F::Dxgi(10), F::Extent(2560, 1440)]]);
        let u = ash::vk::Format::UNDEFINED;
        let passes = |dxgi: u32, w: u32, h: u32| g.iter().any(|t| t.iter().all(|f| f.matches(1, dxgi, u, w, h)));
        assert!(passes(42, 20, 12) && passes(42, 400, 1));
        assert!(!passes(42, 401, 12) && !passes(41, 20, 12));
        assert!(passes(10, 2560, 1440) && !passes(10, 1280, 720));
    }
}

/// Bytes per texel of the copied aspect (`None`: compressed or not handled).
pub fn copy_texel_bytes(t: &TargetImage) -> Option<u32> {
    use vk::Format as F;
    if t.is_depth() {
        return match t.format {
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => Some(4),
            F::D16_UNORM | F::D16_UNORM_S8_UINT => Some(2),
            _ => None,
        };
    }
    Some(match t.format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::A8_UNORM_KHR => 1,
        F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT | F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT
        | F::R8G8_SINT | F::B5G6R5_UNORM_PACK16 | F::B5G5R5A1_UNORM_PACK16 | F::B4G4R4A4_UNORM_PACK16 => 2,
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::R8G8B8A8_SNORM | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB | F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 | F::A2R10G10B10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32 | F::E5B9G9R9_UFLOAT_PACK32 | F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT
        | F::R16G16_SINT | F::R16G16_SFLOAT | F::R32_UINT | F::R32_SINT | F::R32_SFLOAT => 4,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT
        | F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => 8,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

pub struct DumpItem {
    pub key: u64,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub dxgi: u32,
    /// File name tag (`c<index>_` for a mid-frame snapshot).
    pub tag: String,
    /// When `Some(m)`, encodes `_mip<m>` in the output filename (`HAMLET_DUMP_MIPS=1`).
    pub mip: Option<u32>,
}

/// Copies recorded into one frame, waiting for its fence.
pub struct PendingDump {
    pub frame: u64,
    pub items: Vec<DumpItem>,
}

/// Record the copy of `t` mip 0 (in `TRANSFER_SRC_OPTIMAL`) into a new host-visible buffer.
pub fn record_item(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    cmd: vk::CommandBuffer,
    key: u64,
    t: &TargetImage,
    bpp: u32,
) -> Result<DumpItem> {
    let aspect = if t.is_depth() { vk::ImageAspectFlags::DEPTH } else { t.aspect };
    record_aspect_item(device, props, cmd, key, t, aspect, bpp, 0, None, String::new())
}

/// Record the copy of `t` at `mip` (in `TRANSFER_SRC_OPTIMAL`) into a new host-visible buffer,
/// naming the output file with `_mip<mip>`.
pub fn record_mip_item(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    cmd: vk::CommandBuffer,
    key: u64,
    t: &TargetImage,
    bpp: u32,
    mip: u32,
) -> Result<DumpItem> {
    let aspect = if t.is_depth() { vk::ImageAspectFlags::DEPTH } else { t.aspect };
    record_aspect_item(device, props, cmd, key, t, aspect, bpp, mip, Some(mip), String::new())
}

/// Record the copy of `t`'s `STENCIL` aspect (`u8`, `stencil_` tag) into a host-visible buffer.
pub fn record_stencil_item(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    cmd: vk::CommandBuffer,
    key: u64,
    t: &TargetImage,
) -> Result<DumpItem> {
    record_aspect_item(device, props, cmd, key, t, vk::ImageAspectFlags::STENCIL, 1, 0, None, "stencil_".to_string())
}

#[allow(clippy::too_many_arguments)]
fn record_aspect_item(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    cmd: vk::CommandBuffer,
    key: u64,
    t: &TargetImage,
    aspect: vk::ImageAspectFlags,
    bpp: u32,
    mip_level: u32,
    mip_tag: Option<u32>,
    tag: String,
) -> Result<DumpItem> {
    let w = (t.extent.width >> mip_level).max(1);
    let h = (t.extent.height >> mip_level).max(1);
    let bytes = w as u64 * h as u64 * bpp as u64;
    let info = vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None) }.context("vkCreateBuffer (target dump)")?;
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let ty = (0..props.memory_type_count).find(|&i| {
        reqs.memory_type_bits & (1 << i) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
    });
    let Some(ty) = ty else {
        unsafe { device.destroy_buffer(buffer, None) };
        anyhow::bail!("no host-visible memory type for the target dump");
    };
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty);
    let memory = match unsafe { device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_buffer(buffer, None) };
            anyhow::bail!("vkAllocateMemory (target dump): {e}");
        }
    };
    if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        anyhow::bail!("vkBindBufferMemory (target dump): {e}");
    }
    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level, base_array_layer: 0, layer_count: 1 })
        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
    unsafe { device.cmd_copy_image_to_buffer(cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region]) };
    Ok(DumpItem { key, buffer, memory, bytes, width: w, height: h, format: t.format, dxgi: t.desc.dxgi_format, tag, mip: mip_tag })
}

/// Write every item of `dump` (its fence has signalled) and free the buffers.
pub fn finish(device: &ash::Device, cfg: &TargetDumpConfig, dump: PendingDump) {
    let _ = std::fs::create_dir_all(&cfg.dir);
    for it in dump.items {
        let res = (|| -> Result<(PathBuf, u64)> {
            let mut px = vec![0u8; it.bytes as usize];
            unsafe {
                let p = crate::own_ranges::map(device, it.memory, it.bytes, "target-dump")?;
                std::ptr::copy_nonoverlapping(p.cast::<u8>(), px.as_mut_ptr(), px.len());
                crate::own_ranges::unmap(device, it.memory);
            }
            let mip_part = it.mip.map_or(String::new(), |m| format!("_mip{m}"));
            let path = cfg.dir.join(format!(
                "f{}_{}{:x}{mip_part}_{}x{}_vk{}_dxgi{}.raw",
                dump.frame,
                it.tag,
                it.key,
                it.width,
                it.height,
                it.format.as_raw(),
                it.dxgi
            ));
            std::fs::write(&path, &px).with_context(|| format!("write {}", path.display()))?;
            Ok((path, px.iter().filter(|&&b| b != 0).count() as u64))
        })();
        unsafe {
            device.destroy_buffer(it.buffer, None);
            device.free_memory(it.memory, None);
        }
        match res {
            Ok((p, nz)) => eprintln!(
                "[hamlet-vk] target dump f={} key=0x{:x} {}x{} {:?}: {} of {} bytes non-zero -> {}",
                dump.frame,
                it.key,
                it.width,
                it.height,
                it.format,
                nz,
                it.bytes,
                p.display()
            ),
            Err(e) => eprintln!("[hamlet-vk] target dump f={} key=0x{:x} failed: {e:#}", dump.frame, it.key),
        }
    }
}

/// Free the buffers of a dump whose frame never finished.
pub fn abandon(device: &ash::Device, dump: PendingDump) {
    for it in dump.items {
        unsafe {
            device.destroy_buffer(it.buffer, None);
            device.free_memory(it.memory, None);
        }
    }
}
