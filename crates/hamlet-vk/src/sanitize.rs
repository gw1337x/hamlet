//! `ExecuteIndirect` argument sanitizer.
//!
//! Indirect arguments are usually written by earlier GPU work in the same frame. When that
//! work did not run on Hamlet (pipeline still building, unlowered shader) or ran differently,
//! the arguments can be stale or garbage; measured in m6 p3a3 `d1`: an `X_DISPATCH_L2` read
//! `[0xffff000a, 0xffff000b, 0xffff000e]` and hung the GPU. D3D12 caps a dispatch at 65,535
//! groups per dimension, so such a record has no valid meaning.
//!
//! Before every indirect dispatch / draw / mesh draw the presenter records a batched compute pass
//! (`shaders/sanitize_indirect.comp`) that copies the records into a per-frame-slot ReBAR scratch
//! ring and zeroes every record whose counts are out of range; the indirect command then reads
//! the scratch copy. Job descriptors are written sequentially into a persistently mapped per-slot
//! ReBAR job buffer so an entire barrier-free run of indirect commands executes in ONE compute
//! dispatch instead of one `vkCmdDispatch` per draw. The pass shares the compiled pipeline layout
//! (same push-constant range), so it disturbs no descriptor or push-constant state of the title's
//! pipelines. Zeroed records are counted in a small host-visible stats buffer and the first eight
//! of each frame are logged with their values.

use crate::VkContext;
use anyhow::{Context, Result};
use ash::vk;

const SPIRV_BYTES: &[u8] = include_bytes!("../shaders/sanitize_indirect.spv");

/// Bytes of one frame slot's scratch region (4 MiB fits a full 65,535-entry
/// `DrawIndexedIndirect` = 1.31 MiB 3x over; overflow chunks handle more).
const SLOT_BYTES: u64 = 4 * 1024 * 1024;
/// Bytes of one frame slot's host-visible stats report (`[0]` zeroed, `[1]` logged, 8 x 6 u32s).
const STATS_BYTES: u64 = 256;
const OVERFLOW_MIN_BYTES: u64 = 1024 * 1024;
/// Job descriptors pre-allocated per frame slot (16,384 x 64 B = 1 MiB per slot).
const MAX_BATCH_JOBS: usize = 16_384;
const JOB_SLOT_BYTES: u64 = (MAX_BATCH_JOBS * size_of::<SanitizeJob>()) as u64;
/// Multi-record commands with `count <= EXPAND_MULTI_MAX` expand into `count` consecutive
/// single-record jobs so they stay inside the single batched mode-0 dispatch; larger commands
/// flush pending mode-0 jobs and run a dedicated mode-1 dispatch.
const EXPAND_MULTI_MAX: u32 = 64;

/// Largest group count (x·y·z) an indirect dispatch may launch: 4 Mi groups, about 30 times a
/// 4K full-screen 8x8 dispatch. Larger GPU-written counts are zeroed.
pub const MAX_INDIRECT_DISPATCH_GROUPS: u32 = 1 << 22;

/// Largest total vertex/index count (`count * instance_count`) an indirect draw may launch:
/// 32 Mi vertices. Catches stale / garbage indirect draw buffers such as `[0x10001, 0x10001]`
/// (4.3 billion vertices) that pass per-field caps individually and otherwise TDR the GPU.
pub const MAX_INDIRECT_DRAW_VERTICES: u32 = 1 << 25;

/// What the records are (`kind` in the shader).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndirectKind {
    Dispatch,
    Mesh,
    Draw,
    DrawIndexed,
}

impl IndirectKind {
    /// Dwords per sanitized (packed) record.
    pub fn dwords(self) -> u32 {
        match self {
            IndirectKind::Dispatch | IndirectKind::Mesh => 3,
            IndirectKind::Draw => 4,
            IndirectKind::DrawIndexed => 5,
        }
    }

    fn code(self) -> u32 {
        match self {
            IndirectKind::Dispatch => 0,
            IndirectKind::Mesh => 1,
            IndirectKind::Draw => 2,
            IndirectKind::DrawIndexed => 3,
        }
    }
}

/// Limits a record is checked against (see the shader header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectLimits {
    pub lim: [u32; 3],
    pub total: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct SanitizeJob {
    src_bda: u64,
    dst_bda: u64,
    count: u32,
    stride_words: u32,
    kind: u32,
    lim0: u32,
    lim1: u32,
    lim2: u32,
    total: u32,
    tag: u32,
    _pad: [u32; 4],
}

const _: () = assert!(size_of::<SanitizeJob>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct Push {
    jobs_bda: u64,
    stats_bda: u64,
    job_offset: u32,
    job_count: u32,
    mode: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<Push>() == 32);

/// Metadata for one sanitized indirect command in a frame slot (m6 p3m14a Part B.2).
#[derive(Clone, Debug)]
struct SiteMeta {
    tag: u32,
    pso_label: String,
    kind: IndirectKind,
    args_va: u64,
    bda: u64,
    count: u32,
    stride: u32,
}

struct OverflowBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bda: u64,
    size: u64,
    cursor: u64,
}

struct JobOverflowBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut SanitizeJob,
    bda: u64,
    cap: usize,
    cursor: usize,
}

fn find_rebar_mem_type(vk: &VkContext, memory_type_bits: u32) -> Option<u32> {
    const MIN_REBAR_HEAP_BYTES: u64 = 1 << 30;
    if std::env::var("HAMLET_REBAR_PAGETABLE").is_ok_and(|v| v == "0") {
        return None;
    }
    let props = &vk.memory_properties;
    let need = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    for i in 0..props.memory_type_count as usize {
        let mt = props.memory_types[i];
        if (memory_type_bits & (1u32 << i)) != 0
            && mt.property_flags.contains(need)
            && props.memory_heaps[mt.heap_index as usize].size >= MIN_REBAR_HEAP_BYTES
        {
            return Some(i as u32);
        }
    }
    None
}

pub struct IndirectSanitizer {
    device: ash::Device,
    module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    /// Per-slot scratch ring in ReBAR VRAM (falling back to host-visible RAM); GPU-only.
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bda: u64,
    /// Per-slot 256-byte zeroed-record stats buffer in cached host-visible RAM.
    stats_buffer: vk::Buffer,
    stats_memory: vk::DeviceMemory,
    stats_ptr: *mut u8,
    stats_bda: u64,
    /// Per-slot persistently mapped ReBAR job-descriptor buffer (`MAX_BATCH_JOBS` per slot).
    jobs_buffer: vk::Buffer,
    jobs_memory: vk::DeviceMemory,
    jobs_ptr: *mut SanitizeJob,
    jobs_bda: u64,
    host_mem_type: u32,
    scratch_mem_type: u32,
    jobs_mem_type: u32,
    slots: usize,
    /// Next free byte of each slot's scratch ring.
    cursor: Vec<u64>,
    /// Per-slot overflow scratch chunks allocated on demand and freed in `begin_frame`.
    overflow: Vec<Vec<OverflowBuf>>,
    /// Next free job index in each slot's primary job buffer.
    job_cursor: Vec<usize>,
    /// Start index in the active job buffer of pending un-dispatched mode-0 jobs per slot.
    batch_start: Vec<usize>,
    /// Per-slot overflow job buffers allocated on demand if a frame exceeds `MAX_BATCH_JOBS`.
    job_overflow: Vec<Vec<JobOverflowBuf>>,
    /// Per-slot recorded site metadata so zeroed records can identify `(pso_hash, args_va)`.
    sites: Vec<Vec<SiteMeta>>,
    /// Distinct `(pso_label, kind)` sites already logged (bounded to 16).
    distinct_sites: std::collections::HashSet<(String, u32)>,
    /// Records sanitized / zeroed so far (all frames).
    pub records: u64,
    pub zeroed: u64,
    /// Commands that did not fit a slot's ring (left unsanitized: skipped by the caller).
    pub ring_full: u64,
    ring_full_logged: u32,
    logged: u32,
}

unsafe impl Send for IndirectSanitizer {}

impl IndirectSanitizer {
    pub fn new(vk: &VkContext, layout: vk::PipelineLayout, slots: usize) -> Result<Self> {
        let d = vk.device.clone();
        let words: Vec<u32> = SPIRV_BYTES.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .context("sanitizer shader module")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipeline = match unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) } {
            Ok(p) => p[0],
            Err((_, e)) => {
                unsafe { d.destroy_shader_module(module, None) };
                return Err(e).context("sanitizer pipeline");
            }
        };

        let mut me = Self {
            device: d.clone(),
            module,
            pipeline,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            bda: 0,
            stats_buffer: vk::Buffer::null(),
            stats_memory: vk::DeviceMemory::null(),
            stats_ptr: std::ptr::null_mut(),
            stats_bda: 0,
            jobs_buffer: vk::Buffer::null(),
            jobs_memory: vk::DeviceMemory::null(),
            jobs_ptr: std::ptr::null_mut(),
            jobs_bda: 0,
            host_mem_type: 0,
            scratch_mem_type: 0,
            jobs_mem_type: 0,
            slots,
            cursor: vec![0; slots],
            overflow: (0..slots).map(|_| Vec::new()).collect(),
            job_cursor: vec![0; slots],
            batch_start: vec![0; slots],
            job_overflow: (0..slots).map(|_| Vec::new()).collect(),
            sites: vec![Vec::new(); slots],
            distinct_sites: std::collections::HashSet::new(),
            records: 0,
            zeroed: 0,
            ring_full: 0,
            ring_full_logged: 0,
            logged: 0,
        };

        // 1. Scratch ring (4 MiB x slots) in ReBAR VRAM (host fallback), GPU-only (unmapped).
        let scratch_size = SLOT_BYTES * slots as u64;
        let scratch_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        me.buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(scratch_size).usage(scratch_usage), None) }?;
        let scratch_reqs = unsafe { d.get_buffer_memory_requirements(me.buffer) };
        me.host_mem_type = vk.find_memory_type(
            scratch_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        me.scratch_mem_type = vk
            .find_memory_type(
                scratch_reqs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
            .unwrap_or(me.host_mem_type);
        let (scratch_mem, _) = crate::host_mem::rebar_or_host_alloc(vk, &d, scratch_reqs, true)?;
        me.memory = scratch_mem;
        unsafe {
            d.bind_buffer_memory(me.buffer, me.memory, 0)?;
            me.bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(me.buffer));
        }

        // 2. Stats buffer (256 B x slots) in cached host-visible RAM for fast CPU readback.
        let stats_size = STATS_BYTES * slots as u64;
        let storage_usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        me.stats_buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(stats_size).usage(storage_usage), None) }?;
        let stats_reqs = unsafe { d.get_buffer_memory_requirements(me.stats_buffer) };
        me.stats_memory = crate::host_mem::host_visible_alloc(vk, &d, stats_reqs, true)?;
        unsafe {
            d.bind_buffer_memory(me.stats_buffer, me.stats_memory, 0)?;
            let p = crate::own_ranges::map(&d, me.stats_memory, stats_reqs.size, "indirect-sanitizer-stats")?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, stats_size as usize);
            me.stats_ptr = p.cast();
            me.stats_bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(me.stats_buffer));
        }

        // 3. Per-slot ReBAR job-descriptor ring (1 MiB x slots, persistently mapped).
        let jobs_size = JOB_SLOT_BYTES * slots as u64;
        me.jobs_buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(jobs_size).usage(storage_usage), None) }?;
        let jobs_reqs = unsafe { d.get_buffer_memory_requirements(me.jobs_buffer) };
        let (jobs_mem, jobs_rebar) = crate::host_mem::rebar_or_host_alloc(vk, &d, jobs_reqs, true)?;
        me.jobs_memory = jobs_mem;
        me.jobs_mem_type = if jobs_rebar {
            find_rebar_mem_type(vk, jobs_reqs.memory_type_bits).unwrap_or(me.host_mem_type)
        } else {
            me.host_mem_type
        };
        unsafe {
            d.bind_buffer_memory(me.jobs_buffer, me.jobs_memory, 0)?;
            let p = crate::own_ranges::map(&d, me.jobs_memory, jobs_reqs.size, "indirect-sanitizer-jobs")?;
            me.jobs_ptr = p.cast();
            me.jobs_bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(me.jobs_buffer));
        }

        vk.set_object_name(me.buffer, "hamlet.indirect_sanitizer.scratch");
        vk.set_object_name(me.stats_buffer, "hamlet.indirect_sanitizer.stats");
        vk.set_object_name(me.jobs_buffer, "hamlet.indirect_sanitizer.jobs");
        vk.set_object_name(me.pipeline, "hamlet.indirect_sanitizer");
        Ok(me)
    }

    fn stats_ptr(&self, slot: usize) -> *mut u32 {
        unsafe { self.stats_ptr.add(slot * STATS_BYTES as usize).cast() }
    }

    fn stats_bda(&self, slot: usize) -> u64 {
        self.stats_bda + slot as u64 * STATS_BYTES
    }

    fn active_job_buf(&self, slot: usize) -> (*mut SanitizeJob, u64, usize, usize) {
        if let Some(ov) = self.job_overflow[slot].last() {
            (ov.ptr, ov.bda, ov.cap, ov.cursor)
        } else {
            let base = slot * MAX_BATCH_JOBS;
            let ptr = unsafe { self.jobs_ptr.add(base) };
            let bda = self.jobs_bda + (base * size_of::<SanitizeJob>()) as u64;
            (ptr, bda, MAX_BATCH_JOBS, self.job_cursor[slot])
        }
    }

    fn set_active_job_cursor(&mut self, slot: usize, cursor: usize) {
        if let Some(ov) = self.job_overflow[slot].last_mut() {
            ov.cursor = cursor;
        } else {
            self.job_cursor[slot] = cursor;
        }
    }

    /// The frame that last used `slot` has finished: read its zeroed-record report, reset it.
    pub fn begin_frame(&mut self, slot: usize) {
        if slot >= self.slots {
            return;
        }
        let st = self.stats_ptr(slot);
        unsafe {
            let n = std::ptr::read_volatile(st);
            if n != 0 {
                self.zeroed += n as u64;
                let logged = std::ptr::read_volatile(st.add(1)).min(8);
                for k in 0..logged as usize {
                    let b = 2 + k * 6;
                    let w: Vec<u32> = (0..6).map(|j| std::ptr::read_volatile(st.add(b + j))).collect();
                    let meta = self.sites[slot].iter().find(|m| m.tag == w[0]);
                    let pso_label = meta.map_or_else(|| "?".to_string(), |m| m.pso_label.clone());
                    let is_new_site = self.distinct_sites.len() < 16 && self.distinct_sites.insert((pso_label.clone(), w[1]));
                    if is_new_site {
                        let idx = self.distinct_sites.len();
                        if let Some(m) = meta {
                            eprintln!(
                                "[hamlet-vk] indirect-sanitizer distinct site #{idx}: pso={} kind={}({:?}) args_va={:#x} bda={:#x} count={} stride={} values=[{:#x}, {:#x}, {:#x}, {:#x}] (tag #{}, {} zeroed in frame)",
                                m.pso_label, w[1], m.kind, m.args_va, m.bda, m.count, m.stride, w[2], w[3], w[4], w[5], w[0], n
                            );
                        } else {
                            eprintln!(
                                "[hamlet-vk] indirect-sanitizer distinct site #{idx}: pso=? kind={} values=[{:#x}, {:#x}, {:#x}, {:#x}] (tag #{}, {} zeroed in frame)",
                                w[1], w[2], w[3], w[4], w[5], w[0], n
                            );
                        }
                    } else if self.logged < 32 {
                        self.logged += 1;
                        if let Some(m) = meta {
                            eprintln!(
                                "[hamlet-vk] indirect-sanitizer zeroed tag #{} pso={} kind={}({:?}) args_va={:#x} bda={:#x} count={} stride={} values=[{:#x}, {:#x}, {:#x}, {:#x}] ({} zeroed in that frame)",
                                w[0], m.pso_label, w[1], m.kind, m.args_va, m.bda, m.count, m.stride, w[2], w[3], w[4], w[5], n
                            );
                        } else {
                            eprintln!(
                                "[hamlet-vk] indirect-sanitizer zeroed tag #{} pso=? kind={} values=[{:#x}, {:#x}, {:#x}, {:#x}] ({} zeroed in that frame)",
                                w[0], w[1], w[2], w[3], w[4], w[5], n
                            );
                        }
                    }
                }
            }
            std::ptr::write_bytes(st.cast::<u8>(), 0, STATS_BYTES as usize);
        }
        self.sites[slot].clear();
        self.cursor[slot] = 0;
        self.job_cursor[slot] = 0;
        self.batch_start[slot] = 0;
        for ov in self.overflow[slot].drain(..) {
            unsafe {
                self.device.destroy_buffer(ov.buffer, None);
                self.device.free_memory(ov.memory, None);
            }
        }
        for ov in self.job_overflow[slot].drain(..) {
            unsafe {
                self.device.destroy_buffer(ov.buffer, None);
                crate::own_ranges::free(&self.device, ov.memory);
            }
        }
    }

    /// Allocate `bytes` (16-byte aligned) in `slot`'s scratch ring, falling back to an on-demand
    /// overflow buffer freed on the next [`Self::begin_frame`]. Returns `(buffer, offset, bda)`.
    fn alloc_dst(&mut self, slot: usize, bytes: u64, pso_label: &str, count: u32, stride: u32) -> Option<(vk::Buffer, u64, u64)> {
        let off = self.cursor[slot];
        if off + bytes <= SLOT_BYTES {
            self.cursor[slot] = off + bytes;
            let base = slot as u64 * SLOT_BYTES;
            return Some((self.buffer, base + off, self.bda + base + off));
        }
        if let Some(ov) = self.overflow[slot].last_mut()
            && ov.cursor + bytes <= ov.size
        {
            let o = ov.cursor;
            ov.cursor += bytes;
            return Some((ov.buffer, o, ov.bda + o));
        }
        let alloc_size = bytes.max(OVERFLOW_MIN_BYTES);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = match unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(alloc_size).usage(usage), None) } {
            Ok(b) => b,
            Err(e) => {
                self.note_ring_full(pso_label, count, stride, bytes, format!("create_buffer failed: {e}"));
                return None;
            }
        };
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let try_alloc = |mem_type: u32| {
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type)
                .push_next(&mut flags);
            unsafe { self.device.allocate_memory(&info, None) }
        };
        let memory = match try_alloc(self.scratch_mem_type).or_else(|_| try_alloc(self.host_mem_type)) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                self.note_ring_full(pso_label, count, stride, bytes, format!("allocate_memory failed: {e}"));
                return None;
            }
        };
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            self.note_ring_full(pso_label, count, stride, bytes, format!("bind_buffer_memory failed: {e}"));
            return None;
        }
        let bda = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        self.overflow[slot].push(OverflowBuf { buffer, memory, bda, size: alloc_size, cursor: bytes });
        Some((buffer, 0, bda))
    }

    fn alloc_job_overflow(&mut self, slot: usize, min_jobs: usize, pso_label: &str, count: u32, stride: u32) -> bool {
        let cap = MAX_BATCH_JOBS.max(min_jobs);
        let alloc_size = (cap * size_of::<SanitizeJob>()) as u64;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = match unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(alloc_size).usage(usage), None) } {
            Ok(b) => b,
            Err(e) => {
                self.note_ring_full(pso_label, count, stride, alloc_size, format!("job overflow create_buffer failed: {e}"));
                return false;
            }
        };
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let try_alloc = |mem_type: u32| {
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type)
                .push_next(&mut flags);
            unsafe { self.device.allocate_memory(&info, None) }
        };
        let memory = match try_alloc(self.jobs_mem_type).or_else(|_| try_alloc(self.host_mem_type)) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                self.note_ring_full(pso_label, count, stride, alloc_size, format!("job overflow allocate_memory failed: {e}"));
                return false;
            }
        };
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            self.note_ring_full(pso_label, count, stride, alloc_size, format!("job overflow bind_buffer_memory failed: {e}"));
            return false;
        }
        let ptr = match unsafe { crate::own_ranges::map(&self.device, memory, reqs.size, "indirect-sanitizer-jobs-ov") } {
            Ok(p) => p.cast::<SanitizeJob>(),
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                    crate::own_ranges::free(&self.device, memory);
                }
                self.note_ring_full(pso_label, count, stride, alloc_size, format!("job overflow map failed: {e}"));
                return false;
            }
        };
        let bda = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        self.job_overflow[slot].push(JobOverflowBuf { buffer, memory, ptr, bda, cap, cursor: 0 });
        self.batch_start[slot] = 0;
        true
    }

    fn note_ring_full(&mut self, pso_label: &str, count: u32, stride: u32, bytes: u64, why: String) {
        self.ring_full += 1;
        if self.ring_full_logged < 8 {
            self.ring_full_logged += 1;
            eprintln!(
                "[hamlet-vk] indirect-sanitizer ring_full #{}: pso={pso_label} count={count} stride={stride} bytes={bytes} ({why})",
                self.ring_full_logged
            );
        }
    }

    /// Dispatch all pending single-record (`mode = 0`) jobs accumulated in `slot`'s active job
    /// buffer since `batch_start` in a single `vkCmdDispatch(count.div_ceil(64), 1, 1)`.
    fn flush_pending(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        bound_compute: &mut vk::Pipeline,
    ) {
        let (_, jobs_bda, _, cur) = self.active_job_buf(slot);
        let start = self.batch_start[slot];
        if cur <= start {
            return;
        }
        let job_count = (cur - start) as u32;
        self.batch_start[slot] = cur;
        let push = Push {
            jobs_bda,
            stats_bda: self.stats_bda(slot),
            job_offset: start as u32,
            job_count,
            mode: 0,
            _pad: 0,
        };
        let bytes_of = unsafe { std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), size_of::<Push>()) };
        unsafe {
            if *bound_compute != self.pipeline {
                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                *bound_compute = self.pipeline;
            }
            self.device.cmd_push_constants(cmd, layout, push_stages, 0, bytes_of);
            self.device.cmd_dispatch(cmd, job_count.div_ceil(64), 1, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_job_space(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        needed: usize,
        bound_compute: &mut vk::Pipeline,
        flush_before_overflow: bool,
        pso_label: &str,
        count: u32,
        stride: u32,
    ) -> bool {
        let (_, _, cap, cur) = self.active_job_buf(slot);
        if cur + needed <= cap {
            return true;
        }
        if flush_before_overflow {
            self.flush_pending(cmd, layout, push_stages, slot, bound_compute);
        }
        self.alloc_job_overflow(slot, needed, pso_label, count, stride)
    }

    /// Begin a batched pre-sanitization pass (ONE before-barrier for an entire run of indirect
    /// draws or dispatches). Uses narrow `COMPUTE -> COMPUTE` when `!non_compute_dirty` so
    /// consecutive compute phases avoid full-chip graphics/ROP drains. Jobs appended via
    /// [`Self::record_in_batch`] are dispatched in one compute dispatch by [`Self::end_batch`] /
    /// [`Self::end_batch_dispatch`].
    pub fn begin_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        need_before_barrier: bool,
        non_compute_dirty: bool,
    ) {
        if slot < self.slots {
            self.batch_start[slot] = self.active_job_buf(slot).3;
        }
        unsafe {
            if need_before_barrier || non_compute_dirty {
                let (src_stage, src_access) = if non_compute_dirty {
                    (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE)
                } else {
                    (
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_WRITE,
                    )
                };
                let before = [vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            }
        }
    }

    /// Queue one indirect command inside an open batch (between [`Self::begin_batch`] and
    /// [`Self::end_batch`] / [`Self::end_batch_dispatch`]). Allocates a disjoint slice of the
    /// scratch ring and appends [`SanitizeJob`] entries into the mapped ReBAR job buffer with
    /// zero per-draw `vkCmdDispatch` calls (flushing early only on job-buffer overflow or rare
    /// `count > 64` multi-record commands).
    #[allow(clippy::too_many_arguments)]
    pub fn record_in_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        src: u64,
        args_va: u64,
        pso_label: String,
        count: u32,
        stride: u32,
        kind: IndirectKind,
        limits: IndirectLimits,
        tag: Option<u32>,
        bound_compute: &mut vk::Pipeline,
    ) -> Option<(vk::Buffer, u64, u32)> {
        if slot >= self.slots || count == 0 || stride % 4 != 0 {
            return None;
        }
        let rec = kind.dwords() * 4;
        let bytes = (rec as u64 * count as u64).next_multiple_of(16);
        let src_stride_words = (stride / 4).max(kind.dwords());

        if count <= EXPAND_MULTI_MAX {
            if !self.ensure_job_space(
                cmd,
                layout,
                push_stages,
                slot,
                count as usize,
                bound_compute,
                true,
                &pso_label,
                count,
                stride,
            ) {
                return None;
            }
            let (dst_buf, dst_off, dst_bda) = self.alloc_dst(slot, bytes, &pso_label, count, stride)?;
            self.records += count as u64;
            let site_tag = tag.unwrap_or_else(|| 0x8000_0000 | (self.sites[slot].len() as u32 + 1));
            self.sites[slot].push(SiteMeta { tag: site_tag, pso_label, kind, args_va, bda: src, count, stride });
            let (ptr, _, _, cur) = self.active_job_buf(slot);
            let src_step = src_stride_words as u64 * 4;
            let dst_step = rec as u64;
            for i in 0..count {
                let job = SanitizeJob {
                    src_bda: src + i as u64 * src_step,
                    dst_bda: dst_bda + i as u64 * dst_step,
                    count: 1,
                    stride_words: src_stride_words,
                    kind: kind.code(),
                    lim0: limits.lim[0],
                    lim1: limits.lim[1],
                    lim2: limits.lim[2],
                    total: limits.total,
                    tag: site_tag,
                    _pad: [0; 4],
                };
                unsafe {
                    std::ptr::write(ptr.add(cur + i as usize), job);
                }
            }
            self.set_active_job_cursor(slot, cur + count as usize);
            Some((dst_buf, dst_off, rec))
        } else {
            // Rare huge multi-record indirect command: flush pending single-record jobs first,
            // then run a dedicated multi-record (`mode = 1`) dispatch for this one job.
            self.flush_pending(cmd, layout, push_stages, slot, bound_compute);
            if !self.ensure_job_space(
                cmd,
                layout,
                push_stages,
                slot,
                1,
                bound_compute,
                false,
                &pso_label,
                count,
                stride,
            ) {
                return None;
            }
            let (dst_buf, dst_off, dst_bda) = self.alloc_dst(slot, bytes, &pso_label, count, stride)?;
            self.records += count as u64;
            let site_tag = tag.unwrap_or_else(|| 0x8000_0000 | (self.sites[slot].len() as u32 + 1));
            self.sites[slot].push(SiteMeta { tag: site_tag, pso_label, kind, args_va, bda: src, count, stride });
            let (ptr, jobs_bda, _, cur) = self.active_job_buf(slot);
            let job = SanitizeJob {
                src_bda: src,
                dst_bda,
                count,
                stride_words: src_stride_words,
                kind: kind.code(),
                lim0: limits.lim[0],
                lim1: limits.lim[1],
                lim2: limits.lim[2],
                total: limits.total,
                tag: site_tag,
                _pad: [0; 4],
            };
            unsafe {
                std::ptr::write(ptr.add(cur), job);
            }
            self.set_active_job_cursor(slot, cur + 1);
            self.batch_start[slot] = cur + 1;
            let push = Push {
                jobs_bda,
                stats_bda: self.stats_bda(slot),
                job_offset: cur as u32,
                job_count: count,
                mode: 1,
                _pad: 0,
            };
            let bytes_of = unsafe { std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), size_of::<Push>()) };
            unsafe {
                if *bound_compute != self.pipeline {
                    self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                    *bound_compute = self.pipeline;
                }
                self.device.cmd_push_constants(cmd, layout, push_stages, 0, bytes_of);
                self.device.cmd_dispatch(cmd, count.div_ceil(64), 1, 1);
            }
            Some((dst_buf, dst_off, rec))
        }
    }

    /// Finish a batched pre-sanitization pass: dispatch all queued mode-0 jobs in ONE compute
    /// dispatch, then emit ONE barrier making all sanitized records and any prior compute/copy
    /// `count_args` visible to `DRAW_INDIRECT`.
    pub fn end_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        bound_compute: &mut vk::Pipeline,
    ) {
        if slot < self.slots {
            self.flush_pending(cmd, layout, push_stages, slot, bound_compute);
        }
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        unsafe {
            self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }

    /// Finish a batched `DispatchIndirect` pre-sanitization pass: dispatch all queued mode-0 jobs
    /// in ONE compute dispatch, then emit ONE barrier making all sanitized records visible to
    /// `DRAW_INDIRECT` and ordering the sanitizer's buffer reads before subsequent compute
    /// dispatches' writes.
    pub fn end_batch_dispatch(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        bound_compute: &mut vk::Pipeline,
    ) {
        if slot < self.slots {
            self.flush_pending(cmd, layout, push_stages, slot, bound_compute);
        }
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::INDIRECT_COMMAND_READ
                    | vk::AccessFlags2::MEMORY_READ
                    | vk::AccessFlags2::MEMORY_WRITE,
            )];
        unsafe {
            self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }

    /// Record a standalone sanitizer dispatch (e.g. for `DispatchIndirect` when title barriers
    /// are disabled). When `need_before_barrier` is false, skips the redundant
    /// `ALL_COMMANDS -> COMPUTE` drain.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        src: u64,
        args_va: u64,
        pso_label: String,
        count: u32,
        stride: u32,
        kind: IndirectKind,
        limits: IndirectLimits,
        tag: Option<u32>,
        bound_compute: &mut vk::Pipeline,
        need_before_barrier: bool,
        non_compute_dirty: bool,
    ) -> Option<(vk::Buffer, u64, u32)> {
        if slot >= self.slots || count == 0 || stride % 4 != 0 {
            return None;
        }
        let rec = kind.dwords() * 4;
        let bytes = (rec as u64 * count as u64).next_multiple_of(16);
        // Flush any open batch before reserving job space so overflow never drops queued jobs.
        self.flush_pending(cmd, layout, push_stages, slot, bound_compute);
        if !self.ensure_job_space(
            cmd,
            layout,
            push_stages,
            slot,
            1,
            bound_compute,
            true,
            &pso_label,
            count,
            stride,
        ) {
            return None;
        }
        let (dst_buf, dst_off, dst_bda) = self.alloc_dst(slot, bytes, &pso_label, count, stride)?;
        self.records += count as u64;
        let site_tag = tag.unwrap_or_else(|| 0x8000_0000 | (self.sites[slot].len() as u32 + 1));
        self.sites[slot].push(SiteMeta { tag: site_tag, pso_label, kind, args_va, bda: src, count, stride });
        let (ptr, jobs_bda, _, cur) = self.active_job_buf(slot);
        let job = SanitizeJob {
            src_bda: src,
            dst_bda,
            count,
            stride_words: (stride / 4).max(kind.dwords()),
            kind: kind.code(),
            lim0: limits.lim[0],
            lim1: limits.lim[1],
            lim2: limits.lim[2],
            total: limits.total,
            tag: site_tag,
            _pad: [0; 4],
        };
        unsafe {
            std::ptr::write(ptr.add(cur), job);
        }
        self.set_active_job_cursor(slot, cur + 1);
        self.batch_start[slot] = cur + 1;
        let push = Push {
            jobs_bda,
            stats_bda: self.stats_bda(slot),
            job_offset: cur as u32,
            job_count: count,
            mode: 1,
            _pad: 0,
        };
        let bytes_of = unsafe { std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), size_of::<Push>()) };
        let d = &self.device;
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        unsafe {
            if need_before_barrier {
                let (src_stage, src_access) = if non_compute_dirty {
                    (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE)
                } else {
                    (
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_WRITE,
                    )
                };
                let before = [vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            }
            if *bound_compute != self.pipeline {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                *bound_compute = self.pipeline;
            }
            d.cmd_push_constants(cmd, layout, push_stages, 0, bytes_of);
            d.cmd_dispatch(cmd, count.div_ceil(64), 1, 1);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
        Some((dst_buf, dst_off, rec))
    }
}

impl Drop for IndirectSanitizer {
    fn drop(&mut self) {
        unsafe {
            for slot in &mut self.overflow {
                for ov in slot.drain(..) {
                    self.device.destroy_buffer(ov.buffer, None);
                    self.device.free_memory(ov.memory, None);
                }
            }
            for slot in &mut self.job_overflow {
                for ov in slot.drain(..) {
                    self.device.destroy_buffer(ov.buffer, None);
                    crate::own_ranges::free(&self.device, ov.memory);
                }
            }
            if self.pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipeline, None);
            }
            if self.module != vk::ShaderModule::null() {
                self.device.destroy_shader_module(self.module, None);
            }
            if self.buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.memory, None);
            }
            if self.stats_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.stats_buffer, None);
            }
            crate::own_ranges::free(&self.device, self.stats_memory);
            if self.jobs_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.jobs_buffer, None);
            }
            crate::own_ranges::free(&self.device, self.jobs_memory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_fits_max_draw_indexed_indirect() {
        assert!(SLOT_BYTES >= (65_535u64 * 20).next_multiple_of(16));
    }

    #[test]
    fn gpu_struct_layouts_match_shader() {
        assert_eq!(size_of::<SanitizeJob>(), 64);
        assert_eq!(size_of::<Push>(), 32);
    }
}
