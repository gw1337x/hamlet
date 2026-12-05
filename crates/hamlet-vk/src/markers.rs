//! `HAMLET_GPU_MARKERS=1`: GPU breadcrumbs for device-loss diagnosis.
//!
//! Before and after every compiled draw and dispatch the frame command buffer writes the
//! work's sequence number with `VK_AMD_buffer_marker` (top of pipe = started, bottom of pipe =
//! finished) into host-coherent memory, one pair per frame slot. When the device is lost the
//! presenter reads the pairs back and names the work that started but never finished.
//!
//! The same switch binds a small diagnostics buffer to every marked draw and dispatch
//! (`AbiPushConstants::diag_bda`, one 64-byte region per frame slot, `shader_id` = the work's
//! sequence number). Compiled shaders count image indices past their bindless array there
//! (`hamlet_spv` `DIAG_IMAGE_OOB_*`); each slot's report is read when its frame has finished.

use crate::VkContext;
use ash::vk;

pub struct GpuMarkers {
    device: ash::Device,
    marker: ash::amd::buffer_marker::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *const u32,
    /// Per frame slot: description of work `i` at index `i - 1`.
    work: Vec<Vec<String>>,
    /// Previous frame's work list per slot so a TDR reported after `begin_frame` still names `#n`.
    prev_work: Vec<Vec<String>>,
    diag_buffer: vk::Buffer,
    diag_memory: vk::DeviceMemory,
    diag_ptr: *mut u32,
    diag_bda: u64,
    /// Out-of-range image index reports logged so far (capped).
    oob_logged: u32,
    /// Stores redirected to the write sink (all frames) and reports logged.
    pub stray_stores: u64,
    stray_logged: u32,
    /// Stores into adopted title memory (all frames) and reports logged.
    pub adopted_stores: u64,
    adopted_logged: u32,
    adopted_big_logged: u32,
    /// Buffer stores dropped by the range check (all frames) and reports logged.
    pub oob_stores: u64,
    oob_store_logged: u32,
    /// `(slot, work_n, dropped_count)` for frame OOB store reports with `descriptor base 0x0` (m6 p3m14a Part B.2).
    pub oob_zero_desc_events: Vec<(usize, u32, u32)>,
    /// Stores into the watched first alias region (the title's command memory) and reports.
    pub cmdmem_stores: u64,
    cmdmem_logged: u32,
    /// Mesh diagnostics reports logged (capped).
    mesh_logged: u32,
    /// `HAMLET_PIXEL_PRINTF` reports logged (capped).
    probe_logged: u32,
    /// Lattice mode (m6 p3m9): the records of the slot just taken (they sit past the fixed
    /// diagnostics dwords), and per slot the index of a frame picked by
    /// `HAMLET_PIXEL_PRINTF_FRAME`.
    probe_big: Vec<u32>,
    probe_frame: Vec<Option<u64>>,
    /// Optional per-work GPU timestamp pools (`HAMLET_GPU_PROFILE=1`).
    ts_pools: Vec<vk::QueryPool>,
    ts_period_ns: f64,
    ts_logged: u32,
    ts_huge_logged: u32,
    /// Per profiled frame `(wall, busy)` ms (m6 p3h), summarised every 100 frames.
    ts_walls: Vec<(f64, f64)>,
}

const TS_MAX_ITEMS: u32 = 32768;
const TS_POOL_SIZE: u32 = TS_MAX_ITEMS * 2;

/// Bytes of one frame slot's diagnostics region (the mesh report sits at 128..256, m6 p3f; the
/// `HAMLET_PIXEL_PRINTF` probe records at 512..1024, m6 p3m6b).
pub const DIAG_SLOT_BYTES: u64 = 4608;
/// Dwords of one frame slot's diagnostics region.
const DIAG_SLOT_DWORDS: usize = (DIAG_SLOT_BYTES / 4) as usize;
/// `hamlet_spv` `mesh_diag::BASE`: the mesh diagnostics report (`HAMLET_MESH_DIAG=1`).
pub const DIAG_MESH_BASE: u64 = 128;

/// One slot's mesh diagnostics report (layout: `hamlet_spv` `mesh_diag`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MeshDiagReport {
    pub groups: u32,
    pub groups_no_prims: u32,
    pub sum_verts: u32,
    pub sum_prims: u32,
    pub verts_written: u32,
    pub verts_nan: u32,
    pub verts_w_le0: u32,
    pub verts_in_clip: u32,
    pub verts_clip_neg: u32,
    pub verts_missing: u32,
    pub prims_missing: u32,
    pub prims_degenerate: u32,
    /// First vertex with a non-zero position: work, x, y, z, w, `nv | np << 16`, workgroup.
    pub first_vtx: Option<(u32, [f32; 4], u32, u32)>,
    /// First vertex inside the clip volume: work, position.
    pub first_in_clip: Option<(u32, [f32; 4])>,
    /// First triangle: work, raw `exp prim` word, clamped indices.
    pub first_prim: Option<(u32, u32, [u32; 3])>,
    pub max_prims: u32,
    pub max_verts: u32,
    /// First invocation below the vertex count without a vertex export: work, index, lane,
    /// subgroup size, final CFG block, phases, iterations, EXEC, `nv | np << 16`.
    pub first_missing: Option<[u32; 15]>,
    /// Groups emitted empty because their `GS_ALLOC_REQ` word held no valid counts, and the
    /// work / `m0` of one of them.
    pub groups_bad_counts: u32,
    pub bad_counts_work: u32,
    pub bad_counts_m0: u32,
    /// First vertex with a NaN/Inf component: work, raw f32 bits `[x,y,z,w]`, `nv | np << 16`,
    /// workgroup id, invocation index.
    pub first_nan: Option<(u32, [u32; 4], u32, u32, u32)>,
}

/// Decode the mesh report from a slot's 64 diagnostics dwords (`None` when no group ran with
/// the report on).
pub fn decode_mesh_diag(dw: &[u32]) -> Option<MeshDiagReport> {
    let o = (DIAG_MESH_BASE / 4) as usize;
    let m = dw.get(o..o + 32)?;
    if m[0] == 0 {
        return None;
    }
    let miss = dw.get(o + 32..o + 48).filter(|x| x[0] != 0).map(|x| std::array::from_fn(|i| x[i + 1]));
    let f = |i: usize| f32::from_bits(m[i]);
    Some(MeshDiagReport {
        groups: m[0],
        groups_no_prims: m[1],
        sum_verts: m[2],
        sum_prims: m[3],
        verts_written: m[4],
        verts_nan: m[5],
        verts_w_le0: m[6],
        verts_in_clip: m[7],
        verts_clip_neg: m[8],
        verts_missing: m[9],
        prims_missing: m[10],
        prims_degenerate: m[11],
        first_vtx: (m[12] != 0).then(|| (m[13], [f(14), f(15), f(16), f(17)], m[18], m[19])),
        first_in_clip: (m[20] != 0).then(|| (m[21], [f(22), f(23), f(24), f(25)])),
        first_prim: (m[26] != 0).then(|| (m[27], m[28], [m[29] & 0x3FF, (m[29] >> 10) & 0x3FF, (m[29] >> 20) & 0x3FF])),
        max_prims: m[30],
        max_verts: m[31],
        first_missing: miss,
        groups_bad_counts: dw.get(o + 48).copied().unwrap_or(0),
        bad_counts_work: dw.get(o + 49).copied().unwrap_or(0),
        bad_counts_m0: dw.get(o + 50).copied().unwrap_or(0),
        first_nan: dw
            .get(o + 51..o + 60)
            .filter(|x| x[0] != 0)
            .map(|x| (x[1], [x[2], x[3], x[4], x[5]], x[6], x[7], x[8])),
    })
}
/// `hamlet_spv::emit::probe` layout (`HAMLET_PIXEL_PRINTF`): record counter, watched x / y, then
/// `PROBE_MAX_RECORDS` records of eight dwords (tag, a, b, c, d, pc bytes, aux, work number).
pub const PROBE_COUNT: u64 = 512;
pub const PROBE_X: u64 = 516;
pub const PROBE_Y: u64 = 520;
pub const PROBE_REC: u64 = 528;
pub const PROBE_REC_BYTES: u64 = 32;
pub const PROBE_MAX_RECORDS: u32 = 120;
const _: () = assert!(PROBE_REC + PROBE_MAX_RECORDS as u64 * PROBE_REC_BYTES <= DIAG_SLOT_BYTES);
/// `hamlet_spv::emit::probe::PROBE_LATTICE_MAX_RECORDS`: records kept in lattice mode
/// (`HAMLET_PIXEL_PRINTF=...@grid:PX,PY,OX,OY`, m6 p3m9).
pub const PROBE_LATTICE_MAX_RECORDS: u32 = 1_000_000;

/// `HAMLET_PIXEL_PRINTF` names a pixel lattice: the slots are sized for
/// [`PROBE_LATTICE_MAX_RECORDS`] records.
pub fn pixel_printf_lattice() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_PIXEL_PRINTF").is_ok_and(|v| v.contains("@grid:") || v.contains("@trace:")))
}

/// Bytes of one frame slot's diagnostics region for `lattice` mode or not (whole pages in
/// lattice mode).
pub fn diag_slot_bytes_for(lattice: bool) -> u64 {
    if lattice { (PROBE_REC + PROBE_LATTICE_MAX_RECORDS as u64 * PROBE_REC_BYTES).next_multiple_of(4096) } else { DIAG_SLOT_BYTES }
}

/// Bytes of one frame slot's diagnostics region in this process.
pub fn diag_slot_bytes() -> u64 {
    diag_slot_bytes_for(pixel_printf_lattice())
}

/// `HAMLET_PIXEL_PRINTF_FRAME=<N>[,+M...]` (m6 p3m9): only these frames' records are logged
/// (`+M` = after the first 3D frame, as `HAMLET_DUMP_TARGETS_FRAME`). `None` when unset.
pub fn pixel_printf_frames() -> Option<&'static crate::target_dump::FrameSelection> {
    static V: std::sync::OnceLock<Option<crate::target_dump::FrameSelection>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let v = std::env::var("HAMLET_PIXEL_PRINTF_FRAME").ok().filter(|v| !v.trim().is_empty())?;
        Some(crate::target_dump::FrameSelection::parse(&v)).filter(|s| !s.is_empty())
    })
    .as_ref()
}

/// One lattice-mode record's `pc` dword: `(pc bytes, cell x, cell y)`.
pub fn probe_pc_cell(pc: u32) -> (u32, u32, u32) {
    (pc & 0xF_FFFF, (pc >> 20) & 63, (pc >> 26) & 63)
}

/// Text of lattice-mode records (eight dwords each): one `rec` line per record with its
/// lattice cell, then one `work` line per work that recorded (`what(n)` describes work `n`).
pub fn format_lattice_records(frame: u64, slot: usize, count: u32, recs: &[u32], what: impl Fn(u32) -> String) -> String {
    use std::fmt::Write as _;
    let stride = (PROBE_REC_BYTES / 4) as usize;
    let mut out = format!("pixel-printf lattice frame {frame} slot {slot}: {count} record(s), {} kept\n", recs.len() / stride);
    let mut works = std::collections::BTreeSet::new();
    for (r, w) in recs.chunks_exact(stride).enumerate() {
        let (pc, cx, cy) = probe_pc_cell(w[5]);
        works.insert(w[7]);
        let _ = writeln!(out, "rec {r} tag={} cell={cx},{cy} pc=0x{pc:x} aux={} work={} [{:08x} {:08x} {:08x} {:08x}]", w[0], w[6], w[7], w[1], w[2], w[3], w[4]);
    }
    for n in works {
        let _ = writeln!(out, "work {n} {}", what(n));
    }
    out
}

/// `HAMLET_PIXEL_PRINTF` is set: the diagnostics buffer is created and bound for every
/// graphics and compute work even without `HAMLET_GPU_MARKERS=1` / the compute diag switch.
pub fn pixel_printf_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_PIXEL_PRINTF").is_ok_and(|v| !v.trim().is_empty()))
}

fn probe_tag_name(tag: u32) -> &'static str {
    match tag {
        1 => "entry s0..s3",
        4 => "entry s4..s7",
        2 => "image result",
        3 => "exit v0..v3",
        5 => "nan-birth dst,src0..2 (aux = x | y << 16)",
        6 => "export mrt (aux = n | compr << 8 | en << 16)",
        7 => "smem load (aux = sbase | dst << 8 | dwords << 16)",
        8 => "valu dst,src0..2 (aux = dst vgpr)",
        _ => "?",
    }
}

/// `hamlet_spv::DIAG_STRAY_STORE_COUNT` (then shader id, guest VA low / high).
pub const DIAG_STRAY_STORE_COUNT: u64 = 64;
/// `hamlet_spv::DIAG_ADOPTED_STORE_COUNT`: stores into adopted title memory (same layout).
pub const DIAG_ADOPTED_STORE_COUNT: u64 = 80;
/// `hamlet_spv::DIAG_OOB_STORE_COUNT`: buffer stores dropped by the range check.
pub const DIAG_OOB_STORE_COUNT: u64 = 96;
/// `hamlet_spv::DIAG_CMDMEM_STORE_COUNT`: stores into the watched first alias region.
pub const DIAG_CMDMEM_STORE_COUNT: u64 = 112;
/// `hamlet_spv::DIAG_IMAGE_OOB_COUNT` (u32 offsets count, shader, pc, index, binding follow).
pub const DIAG_IMAGE_OOB_COUNT: u64 = 32;

/// One slot's out-of-range image index report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageOobReport {
    pub count: u32,
    /// Sequence number of the first offending work in that frame slot.
    pub work: u32,
    pub pc: u32,
    pub index: u32,
    pub binding: u32,
}

/// `hamlet_spv::DIAG_CFG_GUARD_COUNT` (then shader id, CFG block).
pub const DIAG_CFG_GUARD_COUNT: u64 = 52;

/// One slot's CFG iteration-guard report: invocations stopped by the guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfgGuardReport {
    pub count: u32,
    pub work: u32,
    pub block: u32,
}

/// Decode one slot's guard report (`None` when no invocation hit the guard).
pub fn decode_cfg_guard(dw: &[u32; 32]) -> Option<CfgGuardReport> {
    let o = (DIAG_CFG_GUARD_COUNT / 4) as usize;
    (dw[o] != 0).then(|| CfgGuardReport { count: dw[o], work: dw[o + 1], block: dw[o + 2] })
}

/// Decode one slot's report from its 16 diagnostics dwords (`None` when nothing was hit).
pub fn decode_image_oob(dw: &[u32; 32]) -> Option<ImageOobReport> {
    let o = (DIAG_IMAGE_OOB_COUNT / 4) as usize;
    (dw[o] != 0).then(|| ImageOobReport { count: dw[o], work: dw[o + 1], pc: dw[o + 2], index: dw[o + 3], binding: dw[o + 4] })
}

unsafe impl Send for GpuMarkers {}

/// Bytes per frame slot (`[started, finished]` u32 + padding).
const SLOT_BYTES: u64 = 16;

impl GpuMarkers {
    pub fn from_env(vk: &VkContext, slots: usize) -> Option<Self> {
        let want_markers = std::env::var("HAMLET_GPU_MARKERS").is_ok_and(|v| v == "1") || pixel_printf_enabled();
        let want_profile = std::env::var("HAMLET_GPU_PROFILE").is_ok_and(|v| v == "1");
        if !want_markers && !want_profile {
            return None;
        }
        let marker = vk.amd_buffer_marker.clone()?;
        let d = vk.device.clone();
        let size = SLOT_BYTES * slots as u64;
        let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&info, None) }.ok()?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let Ok(memory) = crate::host_mem::host_visible_alloc(vk, &d, reqs, false) else {
            unsafe { d.destroy_buffer(buffer, None) };
            return None;
        };
        let ptr = unsafe {
            if d.bind_buffer_memory(buffer, memory, 0).is_err() {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return None;
            }
            match crate::own_ranges::map(&d, memory, reqs.size, "gpu-markers") {
                Ok(p) => {
                    std::ptr::write_bytes(p.cast::<u8>(), 0, size as usize);
                    p.cast::<u32>() as *const u32
                }
                Err(_) => {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                    return None;
                }
            }
        };
        let mut me = Self {
            device: d.clone(),
            marker,
            buffer,
            memory,
            ptr,
            work: vec![Vec::new(); slots],
            prev_work: vec![Vec::new(); slots],
            diag_buffer: vk::Buffer::null(),
            diag_memory: vk::DeviceMemory::null(),
            diag_ptr: std::ptr::null_mut(),
            diag_bda: 0,
            oob_logged: 0,
            stray_stores: 0,
            stray_logged: 0,
            adopted_stores: 0,
            adopted_logged: 0,
            adopted_big_logged: 0,
            oob_stores: 0,
            oob_store_logged: 0,
            oob_zero_desc_events: Vec::new(),
            cmdmem_stores: 0,
            cmdmem_logged: 0,
            mesh_logged: 0,
            probe_logged: 0,
            probe_big: Vec::new(),
            probe_frame: vec![None; slots],
            ts_pools: Vec::new(),
            ts_period_ns: 0.0,
            ts_logged: 0,
            ts_huge_logged: 0,
            ts_walls: Vec::new(),
        };
        if std::env::var("HAMLET_GPU_PROFILE").is_ok_and(|v| v == "1") {
            let props = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) };
            let period = props.limits.timestamp_period as f64;
            if period > 0.0 {
                let mut pools = Vec::with_capacity(slots);
                let qinfo = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(TS_POOL_SIZE);
                let mut ok = true;
                for _ in 0..slots {
                    match unsafe { d.create_query_pool(&qinfo, None) } {
                        Ok(qp) => pools.push(qp),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    me.ts_pools = pools;
                    me.ts_period_ns = period;
                    eprintln!("[hamlet-vk] GPU timestamp profiler on ({slots} pools x {TS_MAX_ITEMS} items, period={period:.2}ns)");
                } else {
                    for qp in pools {
                        unsafe { d.destroy_query_pool(qp, None) };
                    }
                }
            }
        }
        // The diagnostics buffer is optional: skip it in profile-only mode so shaders pay zero
        // diagnostic-atomic overhead while GPU timestamps measure production performance.
        if want_markers {
        let dsize = diag_slot_bytes() * slots as u64;
        let info = vk::BufferCreateInfo::default()
            .size(dsize)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Ok(b) = unsafe { d.create_buffer(&info, None) } {
            let reqs = unsafe { d.get_buffer_memory_requirements(b) };
            match crate::host_mem::host_visible_alloc(vk, &d, reqs, true) {
                Ok(m) => unsafe {
                    me.diag_buffer = b;
                    me.diag_memory = m;
                    if d.bind_buffer_memory(b, m, 0).is_ok() {
                        if let Ok(p) = crate::own_ranges::map(&d, m, reqs.size, "gpu-diag") {
                            std::ptr::write_bytes(p.cast::<u8>(), 0, dsize as usize);
                            me.diag_ptr = p.cast::<u32>();
                            me.diag_bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b));
                        }
                    }
                },
                Err(_) => unsafe { d.destroy_buffer(b, None) },
            }
        }
        }
        eprintln!("[hamlet-vk] GPU markers on ({slots} frame slots, diagnostics buffer {})", if me.diag_bda != 0 { "on" } else { "off" });
        Some(me)
    }

    /// Device address of `slot`'s diagnostics region (0 = none).
    pub fn diag_bda(&self, slot: usize) -> u64 {
        if self.diag_bda == 0 { 0 } else { self.diag_bda + slot as u64 * diag_slot_bytes() }
    }

    /// Read and clear `slot`'s diagnostics dwords (its frame must have finished).
    fn take_diag(&mut self, slot: usize) -> Option<[u32; DIAG_SLOT_DWORDS]> {
        if self.diag_ptr.is_null() || slot >= self.work.len() {
            return None;
        }
        let base = slot * (diag_slot_bytes() / 4) as usize;
        let dw: [u32; DIAG_SLOT_DWORDS] = std::array::from_fn(|i| unsafe { self.diag_ptr.add(base + i).read_volatile() });
        self.probe_big.clear();
        if pixel_printf_lattice() {
            // The lattice records run past the fixed dwords: copy and clear what was written.
            let kept = dw[(PROBE_COUNT / 4) as usize].min(PROBE_LATTICE_MAX_RECORDS) as usize;
            let (rec0, n) = ((PROBE_REC / 4) as usize, kept * (PROBE_REC_BYTES / 4) as usize);
            self.probe_big.extend((0..n).map(|i| unsafe { self.diag_ptr.add(base + rec0 + i).read_volatile() }));
            if n != 0 {
                unsafe { std::ptr::write_bytes(self.diag_ptr.add(base + rec0), 0, n) };
            }
        }
        if dw.iter().any(|&d| d != 0) {
            unsafe { std::ptr::write_bytes(self.diag_ptr.add(base), 0, DIAG_SLOT_DWORDS) };
        }
        Some(dw)
    }

    /// Log `slot`'s mesh report (`HAMLET_MESH_DIAG=1`), at most 400 lines per run.
    fn log_mesh_diag(&mut self, slot: usize, dw: &[u32]) {
        let Some(r) = decode_mesh_diag(dw) else { return };
        if self.mesh_logged >= 400 {
            return;
        }
        self.mesh_logged += 1;
        let what = |n: u32| self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
        eprintln!(
            "[hamlet-vk] mesh-diag slot {slot}: groups={} no_prims={} verts={} prims={} max_v={} max_p={} written={} nan={} w<=0={} in_clip={} clip_neg={} miss_v={} miss_p={} degen={}",
            r.groups, r.groups_no_prims, r.sum_verts, r.sum_prims, r.max_verts, r.max_prims, r.verts_written, r.verts_nan,
            r.verts_w_le0, r.verts_in_clip, r.verts_clip_neg, r.verts_missing, r.prims_missing, r.prims_degenerate
        );
        if let Some((n, p, counts, wg)) = r.first_vtx {
            eprintln!(
                "[hamlet-vk]   first vertex: work #{n} ({}) pos=({:e}, {:e}, {:e}, {:e}) nv={} np={} wg={wg}",
                what(n), p[0], p[1], p[2], p[3], counts & 0xFFFF, counts >> 16
            );
        }
        if let Some((n, p)) = r.first_in_clip {
            eprintln!("[hamlet-vk]   first in-clip vertex: work #{n} ({}) pos=({:e}, {:e}, {:e}, {:e})", what(n), p[0], p[1], p[2], p[3]);
        }
        if let Some(x) = r.first_missing {
            eprintln!(
                "[hamlet-vk]   first missing vertex: work #{} ({}) idx={} lane={} sg_size={} block=0x{:x} phases={} iters={} exec=0x{:08x}{:08x} nv={} np={} lds=[0x{:x}, 0x{:x}, 0x{:x}] s21=0x{:x} s25=0x{:x}",
                x[0], what(x[0]), x[1], x[2], x[3], x[4], x[5], x[6], x[8], x[7], x[9] & 0xFFFF, x[9] >> 16, x[10], x[11], x[12], x[13], x[14]
            );
        }
        if r.groups_bad_counts != 0 {
            eprintln!(
                "[hamlet-vk]   {} groups without valid counts (emitted empty): e.g. work #{} ({}) m0=0x{:08x}",
                r.groups_bad_counts,
                r.bad_counts_work,
                what(r.bad_counts_work),
                r.bad_counts_m0
            );
        }
        if let Some((n, raw, ix)) = r.first_prim {
            eprintln!("[hamlet-vk]   first triangle: work #{n} ({}) raw=0x{raw:08x} indices={ix:?}", what(n));
        }
        if let Some((n, bits, counts, wg, idx)) = r.first_nan {
            let fp: [f32; 4] = bits.map(f32::from_bits);
            eprintln!(
                "[hamlet-vk]   first NaN/Inf vertex: work #{n} ({}) pos=({:e}, {:e}, {:e}, {:e}) bits=[0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}] nv={} np={} wg={wg} idx={idx}",
                what(n), fp[0], fp[1], fp[2], fp[3], bits[0], bits[1], bits[2], bits[3], counts & 0xFFFF, counts >> 16
            );
        }
    }

    /// Log `slot`'s `HAMLET_PIXEL_PRINTF` records (at most 32 reports per run).
    fn log_pixel_printf(&mut self, slot: usize, dw: &[u32]) {
        let po = (PROBE_COUNT / 4) as usize;
        let Some(&count) = dw.get(po) else { return };
        // `HAMLET_PIXEL_PRINTF_SKIP=<n>`: do not print the first `n` reports (m6 p3m7b; the
        // first 3D frames of a cutscene are still fading in).
        static SKIP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let skip = *SKIP.get_or_init(|| std::env::var("HAMLET_PIXEL_PRINTF_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        let tagged = self.probe_frame.get_mut(slot).and_then(Option::take);
        if pixel_printf_frames().is_some() {
            // Frame-picked mode: only the tagged frames, no report cap.
            let Some(frame) = tagged else { return };
            if count == 0 {
                eprintln!("[hamlet-vk] pixel-printf frame {frame} slot {slot}: 0 records");
                return;
            }
            if pixel_printf_lattice() {
                self.write_lattice_records(slot, frame, count);
                return;
            }
            eprintln!("[hamlet-vk] pixel-printf frame {frame}:");
        } else {
            if count == 0 || self.probe_logged >= 32 + skip {
                return;
            }
            self.probe_logged += 1;
            if self.probe_logged <= skip {
                return;
            }
            if pixel_printf_lattice() {
                self.write_lattice_records(slot, self.probe_logged as u64, count);
                return;
            }
        }
        let (x, y) = (dw[po + 1], dw[po + 2]);
        let kept = count.min(PROBE_MAX_RECORDS);
        eprintln!("[hamlet-vk] pixel-printf ({x},{y}) slot {slot}: {count} record(s){}", if count > kept { format!(" ({} not kept)", count - kept) } else { String::new() });
        let rec0 = (PROBE_REC / 4) as usize;
        let stride = (PROBE_REC_BYTES / 4) as usize;
        for r in 0..kept as usize {
            let b = rec0 + r * stride;
            let Some(w) = dw.get(b..b + 8) else { break };
            let n = w[7];
            let what = self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
            eprintln!(
                "[hamlet-vk] pixel-printf   rec{r} {} pc=0x{:x} aux={} work #{n} ({what}) [{:08x} {:08x} {:08x} {:08x}] f32=[{:e} {:e} {:e} {:e}]",
                probe_tag_name(w[0]),
                w[5],
                w[6],
                w[1],
                w[2],
                w[3],
                w[4],
                f32::from_bits(w[1]),
                f32::from_bits(w[2]),
                f32::from_bits(w[3]),
                f32::from_bits(w[4])
            );
        }
    }

    /// Lattice mode: write the records just taken from `slot` to
    /// `<HAMLET_PIXEL_PRINTF_OUT>.f<frame>.txt` (stderr without the variable).
    fn write_lattice_records(&mut self, slot: usize, frame: u64, count: u32) {
        let work = &self.work[slot];
        let out = format_lattice_records(frame, slot, count, &self.probe_big, |n| work.get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into()));
        let kept = self.probe_big.len() / (PROBE_REC_BYTES / 4) as usize;
        match std::env::var_os("HAMLET_PIXEL_PRINTF_OUT").filter(|p| !p.is_empty()) {
            Some(p) => {
                let path = format!("{}.f{frame}.txt", p.to_string_lossy());
                match std::fs::write(&path, out) {
                    Ok(()) => eprintln!("[hamlet-vk] pixel-printf lattice frame {frame}: {count} record(s), {kept} kept -> {path}"),
                    Err(e) => eprintln!("[hamlet-vk] pixel-printf lattice frame {frame}: cannot write {path}: {e}"),
                }
            }
            None => eprint!("[hamlet-vk] {out}"),
        }
    }

    /// `frame` (recording in `slot`) is one of `HAMLET_PIXEL_PRINTF_FRAME`.
    pub fn tag_probe_frame(&mut self, slot: usize, frame: u64) {
        if let Some(t) = self.probe_frame.get_mut(slot) {
            *t = Some(frame);
        }
    }

    /// Description of work `n` (1-based) of `slot`'s current frame.
    pub fn work_text(&self, slot: usize, n: u32) -> Option<String> {
        self.work.get(slot)?.get((n as usize).checked_sub(1)?).cloned()
    }

    /// Log `slot`'s reports (if any) with the offending work's description; at most 64 lines.
    fn log_image_oob(&mut self, slot: usize) {
        let Some(dw_all) = self.take_diag(slot) else { return };
        self.log_mesh_diag(slot, &dw_all);
        self.log_pixel_printf(slot, &dw_all);
        let dw: [u32; 32] = dw_all[..32].try_into().unwrap();
        let (oob, guard) = (decode_image_oob(&dw), decode_cfg_guard(&dw));
        let oo = (DIAG_OOB_STORE_COUNT / 4) as usize;
        if dw[oo] != 0 {
            self.oob_stores += dw[oo] as u64;
            let n = dw[oo + 1];
            let desc_base = (dw[oo + 3] as u64) << 32 | dw[oo + 2] as u64;
            if desc_base == 0 {
                self.oob_zero_desc_events.push((slot, n, dw[oo]));
            }
            if self.oob_store_logged < 32 {
                self.oob_store_logged += 1;
                let what = self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
                eprintln!(
                    "[hamlet-vk] out-of-range buffer stores dropped: {} in a frame; first work #{n} ({what}) descriptor base 0x{:x}",
                    dw[oo], desc_base
                );
            }
        }
        let co = (DIAG_CMDMEM_STORE_COUNT / 4) as usize;
        if dw[co] != 0 {
            self.cmdmem_stores += dw[co] as u64;
            if self.cmdmem_logged < 64 {
                self.cmdmem_logged += 1;
                let n = dw[co + 1];
                let what = self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
                eprintln!(
                    "[hamlet-vk] GPU stores into the watched command-memory region: {} in a frame; first work #{n} ({what}) guest va 0x{:x}",
                    dw[co],
                    (dw[co + 3] as u64) << 32 | dw[co + 2] as u64
                );
            }
        }
        let ao = (DIAG_ADOPTED_STORE_COUNT / 4) as usize;
        if dw[ao] != 0 {
            self.adopted_stores += dw[ao] as u64;
            let big = dw[ao] >= 10_000_000 && self.adopted_big_logged < 8;
            if self.adopted_logged < 32 || big {
                if big {
                    self.adopted_big_logged += 1;
                } else {
                    self.adopted_logged += 1;
                }
                let n = dw[ao + 1];
                let what = self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
                eprintln!(
                    "[hamlet-vk] GPU stores into adopted title memory: {} in a frame; first work #{n} ({what}) guest va 0x{:x}",
                    dw[ao],
                    (dw[ao + 3] as u64) << 32 | dw[ao + 2] as u64
                );
            }
        }
        let so = (DIAG_STRAY_STORE_COUNT / 4) as usize;
        if dw[so] != 0 {
            self.stray_stores += dw[so] as u64;
            if self.stray_logged < 32 {
                self.stray_logged += 1;
                let n = dw[so + 1];
                let what = self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
                eprintln!(
                    "[hamlet-vk] stray GPU stores (guard / unmapped page -> write sink): {} in a frame; first work #{n} ({what}) guest va 0x{:x}",
                    dw[so],
                    (dw[so + 3] as u64) << 32 | dw[so + 2] as u64
                );
            }
        }
        if (oob.is_none() && guard.is_none()) || self.oob_logged >= 64 {
            return;
        }
        self.oob_logged += 1;
        let what = |n: u32| self.work[slot].get((n as usize).wrapping_sub(1)).cloned().unwrap_or_else(|| "?".into());
        if let Some(r) = oob {
            eprintln!(
                "[hamlet-vk] image index out of range: {} hits in a frame; first work #{} ({}) pc=0x{:x} index=0x{:x} ({}) binding {}",
                r.count,
                r.work,
                what(r.work),
                r.pc,
                r.index,
                r.index,
                r.binding
            );
        }
        if let Some(g) = guard {
            eprintln!(
                "[hamlet-vk] CFG iteration guard hit by {} invocations in a frame; first work #{} ({}) in block {}",
                g.count,
                g.work,
                what(g.work),
                g.block
            );
        }
    }

    /// A new frame starts recording in `slot` (its previous frame finished).
    pub fn begin_frame(&mut self, slot: usize) {
        self.log_timestamps(slot);
        self.log_image_oob(slot);
        if slot < self.work.len() {
            std::mem::swap(&mut self.prev_work[slot], &mut self.work[slot]);
            self.work[slot].clear();
        }
    }

    /// Reset timestamp queries for `slot` at the start of recording (outside any render pass).
    pub fn reset_timestamps(&self, cmd: vk::CommandBuffer, slot: usize) {
        if let Some(&qp) = self.ts_pools.get(slot) {
            unsafe { self.device.cmd_reset_query_pool(cmd, qp, 0, TS_POOL_SIZE) };
        }
    }

    fn log_timestamps(&mut self, slot: usize) {
        let Some(&qp) = self.ts_pools.get(slot) else { return };
        let n = self.work.get(slot).map_or(0, |w| w.len()).min(TS_MAX_ITEMS as usize);
        if n == 0 {
            return;
        }
        let mut raw = vec![[0u64; 2]; n * 2]; // [timestamp, availability] per query * 2 queries per item
        let res = unsafe {
            self.device.get_query_pool_results(
                qp,
                0,
                &mut raw,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        if res.is_err() {
            return;
        }
        let mut items: Vec<(f64, usize)> = Vec::new();
        let mut total_ms = 0.0f64;
        for i in 0..n {
            let [t0, a0] = raw[i * 2];
            let [t1, a1] = raw[i * 2 + 1];
            if a0 != 0 && a1 != 0 && t1 >= t0 {
                let ms = (t1 - t0) as f64 * self.ts_period_ns / 1e6;
                total_ms += ms;
                if ms >= 1.0 {
                    items.push((ms, i));
                }
            }
        }
        // m6 p3h: an item's begin stamp is TOP_OF_PIPE and its end BOTTOM_OF_PIPE, so items of
        // one pass overlap and `sum` counts the same GPU time many times (28 full-screen draws
        // of one pass read 116..184 ms each, +6.4 ms per draw). `wall` = last end - first
        // begin; `busy` = the union of the item intervals.
        let mut spans: Vec<(u64, u64)> = (0..n)
            .filter_map(|i| {
                let [t0, a0] = raw[i * 2];
                let [t1, a1] = raw[i * 2 + 1];
                (a0 != 0 && a1 != 0 && t1 >= t0).then_some((t0, t1))
            })
            .collect();
        spans.sort_unstable();
        let to_ms = |t: u64| t as f64 * self.ts_period_ns / 1e6;
        let wall_ms = match (spans.first(), spans.iter().map(|s| s.1).max()) {
            (Some(f), Some(e)) => to_ms(e - f.0),
            _ => 0.0,
        };
        let mut busy = 0u64;
        let mut cur: Option<(u64, u64)> = None;
        for &(a, b) in &spans {
            cur = match cur {
                Some((ca, cb)) if a <= cb => Some((ca, cb.max(b))),
                Some((ca, cb)) => {
                    busy += cb - ca;
                    Some((a, b))
                }
                None => Some((a, b)),
            };
        }
        if let Some((ca, cb)) = cur {
            busy += cb - ca;
        }
        let busy_ms = to_ms(busy);
        self.ts_walls.push((wall_ms, busy_ms));
        if self.ts_walls.len() >= 100 {
            let w = std::mem::take(&mut self.ts_walls);
            let q = |f: &dyn Fn(&(f64, f64)) -> f64| {
                let mut v: Vec<f64> = w.iter().map(f).collect();
                v.sort_by(f64::total_cmp);
                (v[v.len() / 2], v[v.len() - 1])
            };
            let (wm, wx) = q(&|x| x.0);
            let (bm, bx) = q(&|x| x.1);
            eprintln!("[hamlet-vk] GPU frame time over 100 frames: wall median {wm:.1} ms max {wx:.1} ms, busy median {bm:.1} ms max {bx:.1} ms");
        }
        if self.ts_logged >= 6 && self.ts_huge_logged >= 6 {
            return;
        }
        let is_huge = wall_ms >= 400.0;
        if is_huge {
            if self.ts_huge_logged >= 6 {
                return;
            }
            self.ts_huge_logged += 1;
        } else {
            if n < 1000 || wall_ms < 25.0 || self.ts_logged >= 6 {
                return;
            }
            self.ts_logged += 1;
        }
        items.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Incremental non-overlapping GPU time per work item in submission order: summing `inc`
        // across all items approximates `busy_ms` without overlap double-counting.
        let mut by_cat: std::collections::HashMap<&'static str, (f64, u32)> = std::collections::HashMap::new();
        let mut by_key: std::collections::HashMap<String, (f64, f64, u32)> = std::collections::HashMap::new();
        let mut high_water: u64 = 0;
        for i in 0..n {
            let [t0, a0] = raw[i * 2];
            let [t1, a1] = raw[i * 2 + 1];
            if a0 == 0 || a1 == 0 || t1 < t0 {
                continue;
            }
            let inc = t1.saturating_sub(high_water.max(t0));
            if t1 > high_water {
                high_water = t1;
            }
            let inc_ms = to_ms(inc);
            let span_ms = to_ms(t1 - t0);
            let desc = self.work[slot].get(i).map_or("?", |s| s.as_str());
            let mut parts = desc.split_whitespace();
            let verb = parts.next().unwrap_or("?");
            let cat: &'static str = match verb {
                "dispatch" => "dispatch",
                "dispatch-indirect" => "dispatch-indirect",
                "draw-mesh" | "draw-mesh-direct" | "draw-mesh-indirect" => "draw-mesh",
                "draw-indirect" => "draw-indirect",
                "draw" => "draw",
                v if v.starts_with("sanitize-") => "sanitize",
                "copy-buffer" | "copy-image" | "copy-i2b" | "copy-i2bc" | "copy-to-bc" | "copy-bc" => "copy",
                "clear-rtv" | "clear-dsv" | "clear-rt" => "clear",
                "remap" | "page-remap" | "sync-depth-storage" => "remap/sync",
                _ => "other",
            };
            let ce = by_cat.entry(cat).or_default();
            ce.0 += inc_ms;
            ce.1 += 1;
            let pso_tok = parts.find(|t| t.starts_with("pso=")).unwrap_or("");
            let key = if pso_tok.is_empty() { verb.to_string() } else { format!("{verb} {pso_tok}") };
            let ke = by_key.entry(key).or_default();
            ke.0 += inc_ms;
            ke.1 += span_ms;
            ke.2 += 1;
        }
        let mut cats: Vec<(&'static str, f64, u32)> = by_cat.into_iter().map(|(k, (ms, c))| (k, ms, c)).collect();
        cats.sort_by(|a, b| b.1.total_cmp(&a.1));
        let cat_str: Vec<String> = cats.iter().map(|(k, ms, c)| format!("{k}={ms:.1}ms({c})")).collect();
        eprintln!(
            "[hamlet-vk] GPU profile slot {slot}: sum={total_ms:.1}ms wall={wall_ms:.1}ms busy={busy_ms:.1}ms across {n}/{} work items | {}",
            self.work[slot].len(),
            cat_str.join(" ")
        );
        let mut keys: Vec<(String, f64, f64, u32)> = by_key.into_iter().map(|(k, (inc, sp, c))| (k, inc, sp, c)).collect();
        keys.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("[hamlet-vk]   top 20 PSOs by incremental GPU ms (non-overlapping):");
        for (k, inc_ms, span_ms, cnt) in keys.into_iter().take(20) {
            eprintln!("[hamlet-vk]   {inc_ms:8.2} ms  cnt={cnt:<5} avg={:5.2}ms  sum_span={span_ms:8.1}ms  {k}", inc_ms / cnt.max(1) as f64);
        }
        eprintln!("[hamlet-vk]   top {} single items by span ms:", items.len().min(10));
        for (ms, i) in items.into_iter().take(10) {
            let desc = self.work[slot].get(i).map_or("?", |s| s.as_str());
            let args = if ms >= 20.0 { args_now(desc) } else { String::new() };
            eprintln!("[hamlet-vk]   {ms:8.2} ms  #{} {desc}{args}", i + 1);
        }
    }

    /// Sequence number the next [`Self::start`] in `slot` will return.
    pub fn next_work(&self, slot: usize) -> u32 {
        self.work.get(slot).map_or(0, |w| w.len() as u32 + 1)
    }

    /// Mark the start of work described by `desc`; returns its sequence number.
    pub fn start(&mut self, cmd: vk::CommandBuffer, slot: usize, desc: impl FnOnce() -> String) -> u32 {
        let w = &mut self.work[slot];
        w.push(desc());
        let n = w.len() as u32;
        unsafe { self.marker.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, self.buffer, slot as u64 * SLOT_BYTES, n) };
        if n <= TS_MAX_ITEMS
            && let Some(&qp) = self.ts_pools.get(slot)
        {
            unsafe { self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, qp, (n - 1) * 2) };
        }
        n
    }

    /// Mark the end of work `n`.
    pub fn finish(&self, cmd: vk::CommandBuffer, slot: usize, n: u32) {
        unsafe { self.marker.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.buffer, slot as u64 * SLOT_BYTES + 4, n) };
        if n >= 1
            && n <= TS_MAX_ITEMS
            && let Some(&qp) = self.ts_pools.get(slot)
        {
            unsafe { self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, qp, (n - 1) * 2 + 1) };
        }
    }

    /// Log, per slot, the last work started and finished (after a device loss). Returns the
    /// descriptions of the unfinished work.
    pub fn report(&mut self) -> Vec<String> {
        let mut unfinished = Vec::new();
        for slot in 0..self.work.len() {
            self.log_image_oob(slot);
        }
        for (slot, w) in self.work.iter().enumerate() {
            let (started, finished) = unsafe { (self.ptr.add(slot * 4).read_volatile(), self.ptr.add(slot * 4 + 1).read_volatile()) };
            let pw = &self.prev_work[slot];
            let name = |n: u32| {
                if n == 0 {
                    "-".to_string()
                } else if let Some(s) = w.get(n as usize - 1) {
                    s.clone()
                } else if let Some(s) = pw.get(n as usize - 1) {
                    format!("[prev] {s}")
                } else {
                    "?".into()
                }
            };
            eprintln!(
                "[hamlet-vk] GPU markers slot {slot}: {} recorded, last started #{started} ({}), last finished #{finished} ({})",
                w.len(),
                name(started),
                name(finished)
            );
            if started > finished {
                for n in finished + 1..=started.min(finished + 8) {
                    eprintln!("[hamlet-vk]   unfinished #{n}: {}{}", name(n), args_now(&name(n)));
                    unfinished.push(name(n));
                }
            } else if started > 0 && (started as usize) < w.len() {
                // Everything started also finished: the fault lies in work recorded after the last
                // marker (unmarked commands, or the next marked work before its start marker landed).
                for n in started + 1..=(started + 2).min(w.len() as u32) {
                    eprintln!("[hamlet-vk]   next (not started) #{n}: {}", name(n));
                }
            }
        }
        unfinished
    }
}

impl Drop for GpuMarkers {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            crate::own_ranges::free(&self.device, self.memory);
            if self.diag_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.diag_buffer, None);
            }
            if self.diag_memory != vk::DeviceMemory::null() {
                crate::own_ranges::free(&self.device, self.diag_memory);
            }
            for &qp in &self.ts_pools {
                self.device.destroy_query_pool(qp, None);
            }
        }
    }
}

/// ` args_now=[..]` for a work label carrying `args=0x<host address>` (indirect draws and
/// dispatches): the five dwords at that address **now**, read without faulting. GPU work may
/// have rewritten them since the labelled command ran, and a sanitized command read a scratch
/// copy, so this shows the order of magnitude, not a proof of what the command saw (m6 p3g).
fn args_now(desc: &str) -> String {
    let Some(i) = desc.find("args=0x") else { return String::new() };
    let hex: String = desc[i + 7..].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    match u64::from_str_radix(&hex, 16).ok().and_then(|a| crate::swapchain::trace_read_u32s(a, 5)) {
        Some(v) => format!(" args_now={v:?}"),
        None => String::new(),
    }
}

#[cfg(test)]
mod p3m9_tests {
    use super::*;

    /// The lattice-mode slot holds every record and is whole pages; the default slot is unchanged.
    #[test]
    fn lattice_slot_holds_all_records() {
        assert_eq!(diag_slot_bytes_for(false), DIAG_SLOT_BYTES);
        let big = diag_slot_bytes_for(true);
        assert!(big >= PROBE_REC + PROBE_LATTICE_MAX_RECORDS as u64 * PROBE_REC_BYTES);
        assert_eq!(big % 4096, 0);
    }

    /// A record's `pc` dword splits into pc bytes and the lattice cell, and the report names
    /// each record's cell and every work that recorded once.
    #[test]
    fn lattice_records_format_with_cell_and_work() {
        assert_eq!(probe_pc_cell(0x1234 | 3 << 20 | 2 << 26), (0x1234, 3, 2));
        let recs = [
            3u32, 0x3f80_0000, 0, 0, 0x4000_0000, 0x2a4 | 4 << 20 | 1 << 26, 0, 7, //
            2, 1, 2, 3, 4, 0x78, 24, 9,
        ];
        let text = format_lattice_records(2118, 1, 5, &recs, |n| format!("draw #{n}"));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "pixel-printf lattice frame 2118 slot 1: 5 record(s), 2 kept");
        assert_eq!(lines[1], "rec 0 tag=3 cell=4,1 pc=0x2a4 aux=0 work=7 [3f800000 00000000 00000000 40000000]");
        assert_eq!(lines[2], "rec 1 tag=2 cell=0,0 pc=0x78 aux=24 work=9 [00000001 00000002 00000003 00000004]");
        assert_eq!(&lines[3..], ["work 7 draw #7", "work 9 draw #9"]);
    }

    /// Without `HAMLET_PIXEL_PRINTF_FRAME` no frame is picked (the report cap applies).
    #[test]
    fn frame_pick_is_off_without_the_variable() {
        if std::env::var_os("HAMLET_PIXEL_PRINTF_FRAME").is_none() {
            assert!(pixel_printf_frames().is_none());
        }
    }

    #[test]
    fn mesh_diag_decodes_first_nan_record() {
        let mut dw = vec![0u32; DIAG_SLOT_DWORDS];
        let o = (DIAG_MESH_BASE / 4) as usize;
        dw[o] = 1; // groups
        dw[o + 5] = 351; // verts_nan
        dw[o + 51] = 1; // FIRST_NAN claim
        dw[o + 52] = 354; // work id
        dw[o + 53] = 0x7fc0_0000; // NaN x
        dw[o + 54] = 0x7fc0_0000; // NaN y
        dw[o + 55] = 0x7fc0_0000; // NaN z
        dw[o + 56] = 0x3f80_0000; // w = 1.0
        dw[o + 57] = 64 | (124 << 16); // nv=64, np=124
        dw[o + 58] = 19; // wg
        dw[o + 59] = 7; // idx
        let r = decode_mesh_diag(&dw).expect("mesh diag");
        assert_eq!(r.verts_nan, 351);
        assert_eq!(
            r.first_nan,
            Some((354, [0x7fc0_0000, 0x7fc0_0000, 0x7fc0_0000, 0x3f80_0000], 64 | (124 << 16), 19, 7))
        );
    }
}
