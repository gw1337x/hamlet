//! Inline Vulkan compute BLAS + TLAS AABB refit pass (`bvh_refit_leaves.comp` + `bvh_refit_boxes.comp`).
//!
//! Dynamic BLASes (`vtx_fmt` `2, 6, 10, 13, 16`; `idx_fmt` `0, 53 [meshlet|u16], 57, 39, 42`)
//! on `PERFORM_UPDATE` and Frame-0 `ALLOW_UPDATE` `vtx_fmt=6` GPU-skinned BLASes can be deformed
//! by GPU skinning compute dispatches in the same frame before RT shadow / GI passes traverse the
//! TLAS. Refitting them on the CPU during `ExecuteCommandLists` reads 1-2 frame stale/torn
//! vertices from host memory. This pass records inline compute dispatches at the exact
//! command-list position between GPU skinning and RT traversal, translating every guest VA through
//! `VkPageTable` so vertices are read from the exact Frame N GPU-skinned buffers and written
//! directly into ReBAR VRAM (`VramMirrorPool`) or host-imported pages with zero CPU stall.

use crate::VkContext;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const LEAVES_SPIRV: &[u8] = include_bytes!("../shaders/bvh_refit_leaves.spv");
const BOXES_SPIRV: &[u8] = include_bytes!("../shaders/bvh_refit_boxes.spv");

/// Per-frame-slot host-visible staging ring for job/geom descriptors (2 MiB fits ~16k jobs).
const SLOT_BYTES: u64 = 2 * 1024 * 1024;
const OVERFLOW_MIN_BYTES: u64 = 1024 * 1024;
const INITIAL_SCRATCH_BOXES: u32 = 65_536;

/// `true` only while a live `VkPresenter` owns BOTH an initialized `BvhRefitPass` AND an
/// initialized `VkPageTable`. Cleared on teardown or hard allocation failure so `bvh.rs` never
/// schedules GPU refits (or registers out-of-place `BUILT_BLAS_META`) that would silently drop.
static GPU_BVH_REFIT_LIVE: AtomicBool = AtomicBool::new(false);

/// `HAMLET_GPU_BVH_REFIT=0`: disable inline GPU compute BLAS+TLAS refit (falls back to CPU refit).
pub fn gpu_bvh_refit_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_GPU_BVH_REFIT").is_ok_and(|v| v == "0"))
}

/// Whether the active Vulkan presenter has both `BvhRefitPass` and `VkPageTable` ready to execute
/// inline GPU refit batches.
pub fn gpu_bvh_refit_live() -> bool {
    GPU_BVH_REFIT_LIVE.load(Ordering::Acquire)
}

/// Called by `VkPresenter` on initialization (and teardown / hard failure) to advertise whether
/// inline GPU BVH refit batches will actually execute.
pub fn set_gpu_bvh_refit_live(live: bool) {
    GPU_BVH_REFIT_LIVE.store(live, Ordering::Release);
}

/// Cached static meshlet table (`idx_fmt == 53`) shared by `Arc` across frames so `PERFORM_UPDATE`
/// refits never re-parse the index buffer on the CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshletGpuTable {
    pub tris_off: u32,
    pub vremap_off: u32,
    pub total_tris: u32,
    pub total_mverts: u32,
    /// `[first_tri, first_vert]` per meshlet (unwrapped 32-bit counters).
    pub entries: Vec<[u32; 2]>,
}

/// Per-geometry descriptor for one GPU-refitted BLAS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlasRefitGeom {
    pub vb_gva: u64,
    pub ib_gva: u64,
    pub xform_gva: u64,
    pub vb_stride: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub index_format: u32,
    pub vertex_format: u32,
    pub flags: u32,
    pub meshlet: Option<Arc<MeshletGpuTable>>,
}

/// One `BUILT_AS_MAGIC` BLAS scheduled for inline GPU compute refit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlasRefitJob {
    pub dst_gva: u64,
    pub src_gva: u64,
    pub leaf_off: u32,
    pub int_off: u32,
    pub parents_off: u32,
    pub nleaf: u32,
    pub nbox: u32,
    pub geoms: Vec<BlasRefitGeom>,
}

/// One `BUILT_AS_MAGIC` TLAS scheduled for inline GPU Box32 AABB refit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlasRefitJob {
    pub tlas_gva: u64,
    pub leaf_off: u32,
    pub int_off: u32,
    pub parents_off: u32,
    pub nbox: u32,
}

/// Shared validity predicate for [`BlasRefitJob`] used by both `BvhRefitPass` and `HwRtManager`.
/// `nbox == 0` is valid in HW-RT-only mode (leaf vertex extraction + HW BLAS update, no SW Box32 climb).
pub fn is_valid_blas_refit_job(j: &BlasRefitJob) -> bool {
    j.nleaf > 0 && j.dst_gva != 0 && j.src_gva != 0 && !j.geoms.is_empty()
}

/// Optional HW-RT vertex extraction target paired 1:1 with a [`BlasRefitJob`].
#[derive(Debug, Clone, Copy, Default)]
pub struct HwRefitJobTarget {
    pub hw_verts_bda: u64,
    pub hw_leaf_slots_bda: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuBlasJob {
    dst_gva: u64,
    src_gva: u64,
    leaf_off: u32,
    int_off: u32,
    parents_off: u32,
    nleaf: u32,
    nbox: u32,
    leaf_base: u32,
    box_base: u32,
    geom_base: u32,
    geom_count: u32,
    copy_base: u32,
    copy_words: u32,
    _pad: u32,
    hw_verts_bda: u64,
    hw_leaf_slots_bda: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuBlasGeom {
    vb_gva: u64,
    ib_gva: u64,
    xform_gva: u64,
    vb_stride: u32,
    vertex_count: u32,
    index_count: u32,
    index_format: u32,
    vertex_format: u32,
    flags: u32,
    meshlet_base: u32,
    meshlet_count: u32,
    meshlet_tris_off: u32,
    meshlet_vremap_off: u32,
    meshlet_total_mverts: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuBoxJob {
    as_gva: u64,
    leaf_off: u32,
    int_off: u32,
    parents_off: u32,
    nbox: u32,
    box_base: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PushLeaves {
    pt_bda: u64,
    null_bda: u64,
    sink_bda: u64,
    jobs_bda: u64,
    geoms_bda: u64,
    meshlets_bda: u64,
    job_count: u32,
    total_threads: u32,
    mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PushBoxes {
    pt_bda: u64,
    null_bda: u64,
    sink_bda: u64,
    jobs_bda: u64,
    counters_bda: u64,
    aabbs_bda: u64,
    job_count: u32,
    total_boxes: u32,
    is_tlas: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<GpuBlasJob>() == 80);
const _: () = assert!(size_of::<GpuBlasGeom>() == 72);
const _: () = assert!(size_of::<GpuBoxJob>() == 32);
const _: () = assert!(size_of::<PushLeaves>() == 64);
const _: () = assert!(size_of::<PushBoxes>() == 64);

struct OverflowStage {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    bda: u64,
    size: u64,
    cursor: u64,
}

struct ScratchSlot {
    counters_buf: vk::Buffer,
    counters_mem: vk::DeviceMemory,
    counters_bda: u64,
    aabbs_buf: vk::Buffer,
    aabbs_mem: vk::DeviceMemory,
    aabbs_bda: u64,
    capacity_boxes: u32,
}

pub struct BvhRefitPass {
    device: ash::Device,
    leaves_module: vk::ShaderModule,
    leaves_pipeline: vk::Pipeline,
    boxes_module: vk::ShaderModule,
    boxes_pipeline: vk::Pipeline,
    stage_buf: vk::Buffer,
    stage_mem: vk::DeviceMemory,
    stage_ptr: *mut u8,
    stage_bda: u64,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    shader_stages: vk::PipelineStageFlags2,
    slots: usize,
    cursor: Vec<u64>,
    overflow: Vec<Vec<OverflowStage>>,
    scratch: Vec<Option<ScratchSlot>>,
    retired_scratch: Vec<Vec<ScratchSlot>>,
    pub blas_batches: u64,
    pub blas_jobs: u64,
    pub blas_leaves: u64,
    pub blas_boxes: u64,
    pub oop_copies: u64,
    pub tlas_batches: u64,
    pub tlas_jobs: u64,
    pub tlas_boxes: u64,
    pub scratch_grows: u64,
}

// SAFETY: Vulkan handles and persistently mapped host staging pointers are owned exclusively by
// `BvhRefitPass` and accessed under the presenter's `&mut self`.
unsafe impl Send for BvhRefitPass {}

fn create_compute_pipeline(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
    label: &str,
) -> Result<(vk::ShaderModule, vk::Pipeline)> {
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        .with_context(|| format!("{label} shader module"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    let pipeline = match unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) } {
        Ok(p) => p[0],
        Err((_, e)) => {
            unsafe { d.destroy_shader_module(module, None) };
            return Err(e).with_context(|| format!("{label} pipeline"));
        }
    };
    Ok((module, pipeline))
}

fn find_mem_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    avoid: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let count = props.memory_type_count as usize;
    for i in 0..count {
        if (type_bits & (1u32 << i)) != 0 {
            let flags = props.memory_types[i].property_flags;
            if flags.contains(required) && !flags.intersects(avoid) {
                return Ok(i as u32);
            }
        }
    }
    for i in 0..count {
        if (type_bits & (1u32 << i)) != 0 {
            let flags = props.memory_types[i].property_flags;
            if flags.contains(required) {
                return Ok(i as u32);
            }
        }
    }
    bail!("no suitable memory type for bits=0x{type_bits:x}, required={required:?}")
}

fn alloc_device_bda_buffer(
    d: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory, u64)> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { d.create_buffer(&info, None) }?;
    let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
    let mem_type = match find_mem_type(props, reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())
        .or_else(|_| {
            find_mem_type(
                props,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
            )
        }) {
        Ok(mt) => mt,
        Err(e) => {
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(e);
        }
    };
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type)
        .push_next(&mut flags);
    let memory = match unsafe { d.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(e.into());
        }
    };
    if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
        }
        return Err(e.into());
    }
    let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    Ok((buffer, memory, bda))
}

fn destroy_scratch(d: &ash::Device, s: ScratchSlot) {
    unsafe {
        d.destroy_buffer(s.counters_buf, None);
        d.free_memory(s.counters_mem, None);
        d.destroy_buffer(s.aabbs_buf, None);
        d.free_memory(s.aabbs_mem, None);
    }
}

impl BvhRefitPass {
    pub fn new(vk: &VkContext, layout: vk::PipelineLayout, slots: usize) -> Result<Self> {
        let d = vk.device.clone();
        let (leaves_module, leaves_pipeline) = create_compute_pipeline(&d, layout, LEAVES_SPIRV, "bvh-refit-leaves")?;
        let (boxes_module, boxes_pipeline) = match create_compute_pipeline(&d, layout, BOXES_SPIRV, "bvh-refit-boxes") {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    d.destroy_pipeline(leaves_pipeline, None);
                    d.destroy_shader_module(leaves_module, None);
                }
                return Err(e);
            }
        };
        let stage_size = SLOT_BYTES * slots as u64;
        let stage_usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let stage_buf = match unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(stage_size).usage(stage_usage), None) } {
            Ok(b) => b,
            Err(e) => {
                unsafe {
                    d.destroy_pipeline(boxes_pipeline, None);
                    d.destroy_shader_module(boxes_module, None);
                    d.destroy_pipeline(leaves_pipeline, None);
                    d.destroy_shader_module(leaves_module, None);
                }
                return Err(e.into());
            }
        };
        let reqs = unsafe { d.get_buffer_memory_requirements(stage_buf) };
        let memory_properties = vk.memory_properties;
        let (stage_mem, _rebar) = match crate::host_mem::rebar_or_host_alloc(vk, &d, reqs, true) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    d.destroy_buffer(stage_buf, None);
                    d.destroy_pipeline(boxes_pipeline, None);
                    d.destroy_shader_module(boxes_module, None);
                    d.destroy_pipeline(leaves_pipeline, None);
                    d.destroy_shader_module(leaves_module, None);
                }
                return Err(e);
            }
        };
        let (stage_ptr, stage_bda) = match unsafe {
            d.bind_buffer_memory(stage_buf, stage_mem, 0)
                .and_then(|_| crate::own_ranges::map(&d, stage_mem, reqs.size, "bvh-refit-stage"))
        } {
            Ok(p) => {
                let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(stage_buf)) };
                (p.cast::<u8>(), bda)
            }
            Err(e) => {
                unsafe {
                    d.destroy_buffer(stage_buf, None);
                    crate::own_ranges::free(&d, stage_mem);
                    d.destroy_pipeline(boxes_pipeline, None);
                    d.destroy_shader_module(boxes_module, None);
                    d.destroy_pipeline(leaves_pipeline, None);
                    d.destroy_shader_module(leaves_module, None);
                }
                return Err(e.into());
            }
        };
        vk.set_object_name(leaves_pipeline, "hamlet.bvh_refit.leaves");
        vk.set_object_name(boxes_pipeline, "hamlet.bvh_refit.boxes");
        vk.set_object_name(stage_buf, "hamlet.bvh_refit.stage");
        let mut shader_stages = vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if vk.ext_mesh_shader.is_some() {
            shader_stages |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        let mut me = Self {
            device: d,
            leaves_module,
            leaves_pipeline,
            boxes_module,
            boxes_pipeline,
            stage_buf,
            stage_mem,
            stage_ptr,
            stage_bda,
            memory_properties,
            shader_stages,
            slots,
            cursor: vec![0; slots],
            overflow: (0..slots).map(|_| Vec::new()).collect(),
            scratch: (0..slots).map(|_| None).collect(),
            retired_scratch: (0..slots).map(|_| Vec::new()).collect(),
            blas_batches: 0,
            blas_jobs: 0,
            blas_leaves: 0,
            blas_boxes: 0,
            oop_copies: 0,
            tlas_batches: 0,
            tlas_jobs: 0,
            tlas_boxes: 0,
            scratch_grows: 0,
        };
        // Pre-reserve initial scratch buffers for all slots so normal batches never allocate on the
        // hot command-recording path (and any failure surfaces cleanly during initialization).
        for slot in 0..slots {
            me.ensure_scratch(slot, INITIAL_SCRATCH_BOXES)
                .with_context(|| format!("pre-reserve bvh-refit scratch slot {slot}"))?;
        }
        Ok(me)
    }

    /// Frame `slot`'s fence completed on the GPU: reset staging cursor and free retired chunks.
    pub fn begin_frame(&mut self, slot: usize) {
        if slot >= self.slots {
            return;
        }
        self.cursor[slot] = 0;
        for ov in self.overflow[slot].drain(..) {
            unsafe {
                self.device.destroy_buffer(ov.buffer, None);
                crate::own_ranges::free(&self.device, ov.memory);
            }
        }
        for old in self.retired_scratch[slot].drain(..) {
            destroy_scratch(&self.device, old);
        }
    }

    fn alloc_stage<T: Copy>(&mut self, slot: usize, data: &[T]) -> Result<u64> {
        let bytes = std::mem::size_of_val(data) as u64;
        if bytes == 0 {
            return Ok(0);
        }
        let aligned = bytes.next_multiple_of(16);
        let cur = self.cursor[slot];
        if cur.saturating_add(aligned) <= SLOT_BYTES {
            self.cursor[slot] = cur + aligned;
            let off = slot as u64 * SLOT_BYTES + cur;
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.stage_ptr.add(off as usize), bytes as usize);
            }
            return Ok(self.stage_bda + off);
        }
        if let Some(ov) = self.overflow[slot].last_mut()
            && ov.cursor.saturating_add(aligned) <= ov.size
        {
            let off = ov.cursor;
            ov.cursor += aligned;
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), ov.ptr.add(off as usize), bytes as usize);
            }
            return Ok(ov.bda + off);
        }
        let chunk_size = aligned.max(OVERFLOW_MIN_BYTES);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(chunk_size).usage(usage), None) }
            .context("bvh-refit overflow create_buffer")?;
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let host_mem_type = match find_mem_type(
            &self.memory_properties,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(mt) => mt,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(host_mem_type)
            .push_next(&mut flags);
        let memory = match unsafe { self.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e).context("bvh-refit overflow allocate_memory");
            }
        };
        let ptr = match unsafe {
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| crate::own_ranges::map(&self.device, memory, reqs.size, "bvh-refit-overflow"))
        } {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                    crate::own_ranges::free(&self.device, memory);
                }
                return Err(e).context("bvh-refit overflow bind/map");
            }
        };
        let bda = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), ptr, bytes as usize);
        }
        self.overflow[slot].push(OverflowStage {
            buffer,
            memory,
            ptr,
            bda,
            size: chunk_size,
            cursor: aligned,
        });
        Ok(bda)
    }

    fn ensure_scratch(&mut self, slot: usize, need_boxes: u32) -> Result<(vk::Buffer, u64, u64)> {
        if let Some(s) = self.scratch[slot].as_ref()
            && s.capacity_boxes >= need_boxes
        {
            return Ok((s.counters_buf, s.counters_bda, s.aabbs_bda));
        }
        let cap = need_boxes.next_power_of_two().max(INITIAL_SCRATCH_BOXES);
        let counters_bytes = cap as u64 * 4;
        let aabbs_bytes = cap as u64 * 24;
        let counters_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_DST;
        let aabbs_usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let (counters_buf, counters_mem, counters_bda) =
            alloc_device_bda_buffer(&self.device, &self.memory_properties, counters_bytes, counters_usage)
                .context("bvh-refit scratch counters")?;
        let (aabbs_buf, aabbs_mem, aabbs_bda) =
            match alloc_device_bda_buffer(&self.device, &self.memory_properties, aabbs_bytes, aabbs_usage) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(counters_buf, None);
                        self.device.free_memory(counters_mem, None);
                    }
                    return Err(e).context("bvh-refit scratch aabbs");
                }
            };
        if let Some(old) = self.scratch[slot].replace(ScratchSlot {
            counters_buf,
            counters_mem,
            counters_bda,
            aabbs_buf,
            aabbs_mem,
            aabbs_bda,
            capacity_boxes: cap,
        }) {
            self.retired_scratch[slot].push(old);
            self.scratch_grows += 1;
        }
        Ok((counters_buf, counters_bda, aabbs_bda))
    }

    /// Record Pass 1 (`bvh_refit_leaves`) + Pass 2 (`bvh_refit_boxes`, `is_tlas = 0`) for a batch
    /// of dynamic BLAS refit jobs. Self-contained with SyncVal-clean Sync2 barriers.
    ///
    /// Passing `pt.null_bda == 0` selects sparse **Chunk Table** translation (`pt.pt_bda` points to
    /// the 512-byte Dual **Chunk Table**, using `chunk_base_rw[32]` at `+0`); passing `pt.null_bda != 0` selects legacy 8 MiB
    /// per-64-KiB page-table translation. Callers should obtain `pt` from
    /// [`crate::VkPageTable::bvh_refit_params`].
    #[allow(clippy::too_many_arguments)]
    pub fn record_blas_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        pt: crate::page_table::BvhRefitPtParams,
        jobs: &[BlasRefitJob],
    ) -> Result<bool> {
        self.record_blas_batch_with_hw_targets(cmd, layout, push_stages, slot, pt, jobs, None)
    }

    /// Same as [`Self::record_blas_batch`], plus optional 1:1 per-job HW-RT vertex extraction
    /// targets so `bvh_refit_leaves` simultaneously emits flat float3 triangles for HW BLAS updates.
    #[allow(clippy::too_many_arguments)]
    pub fn record_blas_batch_with_hw_targets(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        pt: crate::page_table::BvhRefitPtParams,
        jobs: &[BlasRefitJob],
        hw_targets: Option<&[Option<HwRefitJobTarget>]>,
    ) -> Result<bool> {
        if jobs.is_empty() || slot >= self.slots || pt.pt_bda == 0 {
            return Ok(false);
        }
        let mut gpu_jobs = Vec::with_capacity(jobs.len());
        let mut gpu_geoms = Vec::new();
        let mut gpu_meshlets: Vec<[u32; 2]> = Vec::new();
        let mut gpu_boxes = Vec::with_capacity(jobs.len());
        let mut leaf_base = 0u32;
        let mut box_base = 0u32;
        let mut copy_base = 0u32;
        let mut oop_cnt = 0u64;

        for (ji, j) in jobs.iter().enumerate() {
            if !is_valid_blas_refit_job(j) {
                continue;
            }
            let hw_t = hw_targets.and_then(|t| t.get(ji)).and_then(|o| o.as_ref());
            let geom_base = gpu_geoms.len() as u32;
            for g in &j.geoms {
                let (m_base, m_cnt, m_tris_off, m_vremap_off, m_total_mverts, eff_icnt) = match g.meshlet.as_deref() {
                    Some(mt) if !mt.entries.is_empty() => {
                        let base = gpu_meshlets.len() as u32;
                        gpu_meshlets.extend_from_slice(&mt.entries);
                        (base, mt.entries.len() as u32, mt.tris_off, mt.vremap_off, mt.total_mverts, mt.total_tris)
                    }
                    _ => (0, 0, 0, 0, 0, g.index_count),
                };
                gpu_geoms.push(GpuBlasGeom {
                    vb_gva: g.vb_gva,
                    ib_gva: g.ib_gva,
                    xform_gva: g.xform_gva,
                    vb_stride: g.vb_stride,
                    vertex_count: g.vertex_count,
                    index_count: eff_icnt,
                    index_format: g.index_format,
                    vertex_format: g.vertex_format,
                    flags: g.flags,
                    meshlet_base: m_base,
                    meshlet_count: m_cnt,
                    meshlet_tris_off: m_tris_off,
                    meshlet_vremap_off: m_vremap_off,
                    meshlet_total_mverts: m_total_mverts,
                    _pad: 0,
                });
            }
            let copy_words = if j.src_gva != j.dst_gva {
                oop_cnt += 1;
                (j.leaf_off >> 2).saturating_add(j.nbox.saturating_mul(4))
            } else {
                0
            };
            gpu_jobs.push(GpuBlasJob {
                dst_gva: j.dst_gva,
                src_gva: j.src_gva,
                leaf_off: j.leaf_off,
                int_off: j.int_off,
                parents_off: j.parents_off,
                nleaf: j.nleaf,
                nbox: j.nbox,
                leaf_base,
                box_base,
                geom_base,
                geom_count: j.geoms.len() as u32,
                copy_base,
                copy_words,
                _pad: 0,
                hw_verts_bda: hw_t.map_or(0, |ht| ht.hw_verts_bda),
                hw_leaf_slots_bda: hw_t.map_or(0, |ht| ht.hw_leaf_slots_bda),
            });
            if j.nbox > 0 {
                gpu_boxes.push(GpuBoxJob {
                    as_gva: j.dst_gva,
                    leaf_off: j.leaf_off,
                    int_off: j.int_off,
                    parents_off: j.parents_off,
                    nbox: j.nbox,
                    box_base,
                    _pad: 0,
                });
            }
            leaf_base = leaf_base.saturating_add(j.nleaf);
            box_base = box_base.saturating_add(j.nbox);
            copy_base = copy_base.saturating_add(copy_words);
        }
        if gpu_jobs.is_empty() || leaf_base == 0 {
            return Ok(false);
        }
        let jobs_bda = self.alloc_stage(slot, &gpu_jobs)?;
        let geoms_bda = self.alloc_stage(slot, &gpu_geoms)?;
        let meshlets_bda = self.alloc_stage(slot, &gpu_meshlets)?;
        let box_pass = if box_base > 0 {
            let box_jobs_bda = self.alloc_stage(slot, &gpu_boxes)?;
            let (counters_buf, counters_bda, aabbs_bda) = self.ensure_scratch(slot, box_base)?;
            Some((box_jobs_bda, counters_buf, counters_bda, aabbs_bda))
        } else {
            None
        };

        let d = &self.device;
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(self.shader_stages | vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )];
        let mid = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(self.shader_stages | vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )];

        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            if let Some((_, counters_buf, _, _)) = box_pass {
                d.cmd_fill_buffer(cmd, counters_buf, 0, box_base as u64 * 4, 0);
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.leaves_pipeline);
            if copy_base > 0 {
                let pc_copy = PushLeaves {
                    pt_bda: pt.pt_bda,
                    null_bda: pt.null_bda,
                    sink_bda: pt.sink_bda,
                    jobs_bda,
                    geoms_bda,
                    meshlets_bda,
                    job_count: gpu_jobs.len() as u32,
                    total_threads: copy_base,
                    mode: 1,
                    _pad: 0,
                };
                let pc_bytes = std::slice::from_raw_parts((&pc_copy as *const PushLeaves).cast::<u8>(), size_of::<PushLeaves>());
                d.cmd_push_constants(cmd, layout, push_stages, 0, pc_bytes);
                d.cmd_dispatch(cmd, copy_base.div_ceil(64), 1, 1);
            }
            let pc_leaves = PushLeaves {
                pt_bda: pt.pt_bda,
                null_bda: pt.null_bda,
                sink_bda: pt.sink_bda,
                jobs_bda,
                geoms_bda,
                meshlets_bda,
                job_count: gpu_jobs.len() as u32,
                total_threads: leaf_base,
                mode: 0,
                _pad: 0,
            };
            let pc_bytes = std::slice::from_raw_parts((&pc_leaves as *const PushLeaves).cast::<u8>(), size_of::<PushLeaves>());
            d.cmd_push_constants(cmd, layout, push_stages, 0, pc_bytes);
            d.cmd_dispatch(cmd, leaf_base.div_ceil(64), 1, 1);

            if let Some((box_jobs_bda, _, counters_bda, aabbs_bda)) = box_pass {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mid));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.boxes_pipeline);
                let pc_boxes = PushBoxes {
                    pt_bda: pt.pt_bda,
                    null_bda: pt.null_bda,
                    sink_bda: pt.sink_bda,
                    jobs_bda: box_jobs_bda,
                    counters_bda,
                    aabbs_bda,
                    job_count: gpu_boxes.len() as u32,
                    total_boxes: box_base,
                    is_tlas: 0,
                    _pad: 0,
                };
                let pb_bytes = std::slice::from_raw_parts((&pc_boxes as *const PushBoxes).cast::<u8>(), size_of::<PushBoxes>());
                d.cmd_push_constants(cmd, layout, push_stages, 0, pb_bytes);
                d.cmd_dispatch(cmd, box_base.div_ceil(64), 1, 1);
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
        }

        self.blas_batches += 1;
        self.blas_jobs += gpu_jobs.len() as u64;
        self.blas_leaves += leaf_base as u64;
        self.blas_boxes += box_base as u64;
        self.oop_copies += oop_cnt;
        Ok(true)
    }

    /// Record bottom-up TLAS `Box32` AABB refit (`bvh_refit_boxes`, `is_tlas = 1`) so TLAS
    /// bounding boxes stay coherent with freshly GPU-refitted BLAS `hdr[+0x10..+0x28]`.
    ///
    /// Passing `pt.null_bda == 0` selects sparse **Chunk Table** translation (`pt.pt_bda` points to
    /// the 512-byte Dual **Chunk Table**, using `chunk_base_rw[32]` at `+0`); passing `pt.null_bda != 0` selects legacy 8 MiB
    /// per-64-KiB page-table translation. Callers should obtain `pt` from
    /// [`crate::VkPageTable::bvh_refit_params`].
    #[allow(clippy::too_many_arguments)]
    pub fn record_tlas_batch(
        &mut self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        push_stages: vk::ShaderStageFlags,
        slot: usize,
        pt: crate::page_table::BvhRefitPtParams,
        jobs: &[TlasRefitJob],
    ) -> Result<bool> {
        if jobs.is_empty() || slot >= self.slots || pt.pt_bda == 0 {
            return Ok(false);
        }
        let mut gpu_boxes = Vec::with_capacity(jobs.len());
        let mut box_base = 0u32;
        for j in jobs {
            if j.nbox == 0 || j.tlas_gva == 0 {
                continue;
            }
            gpu_boxes.push(GpuBoxJob {
                as_gva: j.tlas_gva,
                leaf_off: j.leaf_off,
                int_off: j.int_off,
                parents_off: j.parents_off,
                nbox: j.nbox,
                box_base,
                _pad: 0,
            });
            box_base = box_base.saturating_add(j.nbox);
        }
        if gpu_boxes.is_empty() || box_base == 0 {
            return Ok(false);
        }
        let box_jobs_bda = self.alloc_stage(slot, &gpu_boxes)?;
        let (counters_buf, counters_bda, aabbs_bda) = self.ensure_scratch(slot, box_base)?;

        let d = &self.device;
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(self.shader_stages | vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::TRANSFER_WRITE
                    | vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )];
        let after_fill = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(self.shader_stages | vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )];

        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            d.cmd_fill_buffer(cmd, counters_buf, 0, box_base as u64 * 4, 0);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after_fill));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.boxes_pipeline);
            let pc_boxes = PushBoxes {
                pt_bda: pt.pt_bda,
                null_bda: pt.null_bda,
                sink_bda: pt.sink_bda,
                jobs_bda: box_jobs_bda,
                counters_bda,
                aabbs_bda,
                job_count: gpu_boxes.len() as u32,
                total_boxes: box_base,
                is_tlas: 1,
                _pad: 0,
            };
            let pb_bytes = std::slice::from_raw_parts((&pc_boxes as *const PushBoxes).cast::<u8>(), size_of::<PushBoxes>());
            d.cmd_push_constants(cmd, layout, push_stages, 0, pb_bytes);
            d.cmd_dispatch(cmd, box_base.div_ceil(64), 1, 1);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
        }

        self.tlas_batches += 1;
        self.tlas_jobs += gpu_boxes.len() as u64;
        self.tlas_boxes += box_base as u64;
        Ok(true)
    }
}

impl Drop for BvhRefitPass {
    fn drop(&mut self) {
        set_gpu_bvh_refit_live(false);
        if self.blas_batches > 0 || self.tlas_batches > 0 {
            eprintln!(
                "[hamlet-vk] BvhRefitTotals: blas_batches={} blas_jobs={} leaves={} blas_boxes={} oop_copies={} tlas_batches={} tlas_jobs={} tlas_boxes={} scratch_grows={}",
                self.blas_batches,
                self.blas_jobs,
                self.blas_leaves,
                self.blas_boxes,
                self.oop_copies,
                self.tlas_batches,
                self.tlas_jobs,
                self.tlas_boxes,
                self.scratch_grows,
            );
        }
        unsafe {
            for slot in &mut self.overflow {
                for ov in slot.drain(..) {
                    self.device.destroy_buffer(ov.buffer, None);
                    crate::own_ranges::free(&self.device, ov.memory);
                }
            }
            for s in self.scratch.iter_mut().flatten() {
                self.device.destroy_buffer(s.counters_buf, None);
                self.device.free_memory(s.counters_mem, None);
                self.device.destroy_buffer(s.aabbs_buf, None);
                self.device.free_memory(s.aabbs_mem, None);
            }
            for slot in &mut self.retired_scratch {
                for old in slot.drain(..) {
                    destroy_scratch(&self.device, old);
                }
            }
            self.device.destroy_pipeline(self.boxes_pipeline, None);
            self.device.destroy_shader_module(self.boxes_module, None);
            self.device.destroy_pipeline(self.leaves_pipeline, None);
            self.device.destroy_shader_module(self.leaves_module, None);
            self.device.destroy_buffer(self.stage_buf, None);
            crate::own_ranges::free(&self.device, self.stage_mem);
        }
    }
}
