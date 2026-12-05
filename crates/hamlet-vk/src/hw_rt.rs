//! Clean-room Vulkan 1.4 Hardware Ray Tracing (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`)
//! BLAS/TLAS manager and per-frame TLAS lookup table (`HwTlasTable`).
//!
//! Design invariants:
//! - Strictly opt-in via `HAMLET_HW_RT=1` while validating parity (`hw_rt_enabled()`).
//! - Uses a dedicated `rt_compiled_layout` (Set 0 Binding 0 = `ACCELERATION_STRUCTURE_KHR[32]`,
//!   Set 1 = shared bindless set, 112 B `AbiPushConstants`) ONLY for pipelines that use
//!   `SPV_KHR_ray_query`, keeping `compiled_layout` and the warm pipeline cache 100% untouched
//!   for all non-RT shaders.
//! - Sub-allocates BLAS storage across 3 lifetime-segregated 32 MiB `DEVICE_LOCAL` slabs
//!   (`transient`, `compact`, `dynamic`) and `leaf_map` buffers from 16 MiB slabs to keep WDDM
//!   `VkDeviceMemory` allocation counts tiny while allowing empty slabs to return VRAM promptly.
//! - Updates `HwTlasTable` inline on the GPU via `vkCmdUpdateBuffer` right after
//!   `vkCmdBuildAccelerationStructuresKHR` so mid-frame TLAS rebuilds stay 100% stream-ordered.

use crate::VkContext;
use crate::bvh_refit::{BlasRefitJob, HwRefitJobTarget, is_valid_blas_refit_job};
use crate::swapchain::FRAMES_IN_FLIGHT;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock};

/// Number of `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` slots in Set 0 Binding 0.
/// Slot `0` always holds a valid dummy empty TLAS so unbound lookups stay VVL-clean.
pub const MAX_HW_TLAS_SLOTS: u32 = 32;

/// Open-addressed hash table capacity in `HwTlasTable` (power of two; 64 × 32 B = 2 KiB).
pub const HW_TLAS_TABLE_CAP: usize = 64;

/// Byte stride per flat triangle (`3 * [f32; 3] = 36 B`) in HW BLAS vertex buffers.
pub const HW_TRI_STRIDE_BYTES: u64 = 36;

/// `HAMLET_HW_RT=1`: enable hardware `VK_KHR_acceleration_structure` + `SPV_KHR_ray_query`.
pub fn hw_rt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_HW_RT").is_ok_and(|v| v == "1"))
}

/// Fast O(1) scan of a SPIR-V module header for `OpCapability RayQueryKHR` (opcode `17`, cap `4472`).
/// Capabilities always appear immediately after the 5-word SPIR-V header.
pub fn spirv_uses_ray_query(spirv: &[u32]) -> bool {
    const OP_CAPABILITY: u32 = 17;
    const CAP_RAY_QUERY_KHR: u32 = 4472;
    let mut i = 5usize;
    while i < spirv.len() {
        let w = spirv[i];
        let op = w & 0xFFFF;
        let len = (w >> 16) as usize;
        if len == 0 || i + len > spirv.len() {
            break;
        }
        if op != OP_CAPABILITY {
            break;
        }
        if len >= 2 && spirv[i + 1] == CAP_RAY_QUERY_KHR {
            return true;
        }
        i += len;
    }
    false
}

/// Create the Set 0 descriptor-set layout (`ACCELERATION_STRUCTURE_KHR[MAX_HW_TLAS_SLOTS]`) and
/// pipeline layout (`[rt_set0_layout, set1_layout]` + `push_bytes` push constants) shared by
/// both live `HwRtManager` and offline `Warmer`.
pub fn create_rt_layouts(
    vk: &VkContext,
    set1_layout: vk::DescriptorSetLayout,
    push_stages: vk::ShaderStageFlags,
    push_bytes: u32,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout)> {
    let d = &vk.device;
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        .descriptor_count(MAX_HW_TLAS_SLOTS)
        .stage_flags(push_stages)];
    let mut bflags = vk::DescriptorBindingFlags::PARTIALLY_BOUND;
    if vk.caps.has_as_update_after_bind {
        bflags |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    }
    let bflags_arr = [bflags];
    let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags_arr);
    let mut set0_ci = vk::DescriptorSetLayoutCreateInfo::default()
        .bindings(&binding)
        .push_next(&mut flags_info);
    if vk.caps.has_as_update_after_bind {
        set0_ci = set0_ci.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
    }
    let rt_set0_layout = unsafe { d.create_descriptor_set_layout(&set0_ci, None) }
        .context("vkCreateDescriptorSetLayout (hw_rt set 0)")?;
    vk.set_object_name(rt_set0_layout, "hamlet.hw_rt.set0_layout");

    let set_layouts = [rt_set0_layout, set1_layout];
    let pcr = [vk::PushConstantRange::default().stage_flags(push_stages).offset(0).size(push_bytes)];
    let pl_ci = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pcr);
    let rt_compiled_layout = match unsafe { d.create_pipeline_layout(&pl_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe { d.destroy_descriptor_set_layout(rt_set0_layout, None) };
            return Err(e).context("vkCreatePipelineLayout (hw_rt)");
        }
    };
    vk.set_object_name(rt_compiled_layout, "hamlet.hw_rt.compiled_layout");
    Ok((rt_set0_layout, rt_compiled_layout))
}

/// One triangle geometry inside a BLAS build job (flat float3 triangle triples, 3 verts/prim).
#[derive(Debug, Clone, PartialEq)]
pub struct HwBlasGeom {
    /// Flat float3 vertex triples (`vertices.len() == prim_count * 3`), in exact D3D12 primitive order.
    pub vertices: Vec<[f32; 3]>,
    /// `true` when `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` (`0x1`) is set.
    pub opaque: bool,
}

/// Recorded command payload to build (or rebuild) one hardware `VkAccelerationStructureKHR` BLAS
/// plus its `(geom_idx, prim_idx) -> guest (leaf_ptr | subtype)` map.
#[derive(Debug, Clone, PartialEq)]
pub struct HwBlasBuildJob {
    /// Guest virtual address of the destination BLAS (key in `HwRtManager`).
    pub dst_gva: u64,
    /// Guest byte span covered by this BLAS (used for 64 KiB guest-page invalidation; `0` defaults to `4096`).
    pub guest_bytes: u64,
    /// Per-geometry flat float3 triangle lists in exact D3D12 geometry order.
    pub geoms: Vec<HwBlasGeom>,
    /// Packed `leaf_map` words: `[num_geoms, geom_off[0..num_geoms], leaf_ptr_or_subtype...]`,
    /// where `leaf_map[leaf_map[1 + geom_idx] + prim_idx]` gives the exact guest triangle node pointer.
    pub leaf_map: Vec<u32>,
    /// Per-leaf inverse slot mapping `[slot_tri0, slot_tri1]` (`u32::MAX` = absent) for `allow_update`
    /// BLASes, telling `bvh_refit_leaves.comp` the exact flat HW triangle slot matching `leaf_map`.
    pub leaf_slots: Vec<[u32; 2]>,
    /// Whether `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE` was requested.
    pub allow_update: bool,
}

/// One active instance inside [`HwTlasBuildJob`], matching `bvh.rs::ResolvedInstance` order 1:1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HwTlasInstance {
    /// Row-major 3x4 object-to-world transform (identical layout to `VkTransformMatrixKHR`).
    pub transform: [f32; 12],
    /// Low 24 bits: `instanceCustomIndex`; high 8 bits: `mask`.
    pub id_and_mask: u32,
    /// Low 24 bits: `instanceShaderBindingTableRecordOffset`; high 8 bits: `VkGeometryInstanceFlagsKHR`.
    pub contrib_and_flags: u32,
    /// Guest virtual address of the referenced BLAS.
    pub blas_guest_va: u64,
}

/// Recorded command payload to build one hardware `VkAccelerationStructureKHR` TLAS and update
/// `HwTlasTable` inline at exact command-stream position.
#[derive(Debug, Clone, PartialEq)]
pub struct HwTlasBuildJob {
    /// Guest virtual address of the destination TLAS.
    pub dst_gva: u64,
    /// Guest byte span covered by this TLAS (used for 64 KiB guest-page invalidation; `0` defaults to `4096`).
    pub guest_bytes: u64,
    /// Guest byte offset of the first 128-byte `InstanceNode` in the guest TLAS (`tlas_va + 0x34`).
    pub leaf_off: u32,
    /// Active instances in the exact order written to guest memory (`vk_instance_id == ii`).
    pub instances: Vec<HwTlasInstance>,
}

/// GPU-side entry in the 64-entry open-addressed `HwTlasTable` (32 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HwTlasTableEntry {
    /// Key: guest TLAS VA (256-byte aligned; `0` = empty slot).
    pub guest_tlas_va: u64,
    /// GPU BDA of `u64[ninst]` mapping `vk_instance_id -> blas_leaf_map_bda`.
    pub blas_meta_bda: u64,
    /// Exact guest `leaf_off` (`inst_ptr = (tlas_leaf_off >> 3) + 16 * vk_instance_id + 6`).
    pub tlas_leaf_off: u32,
    /// Descriptor slot index (`0..MAX_HW_TLAS_SLOTS`) in Set 0 Binding 0.
    pub tlas_slot: u32,
    /// Active instance count.
    pub ninst: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<HwTlasTableEntry>() == 32);

const AS_SLAB_BYTES: u64 = 32 << 20;
const LEAF_SLAB_BYTES: u64 = 16 << 20;
const STAGING_CHUNK_BYTES: u64 = 16 << 20;
const INITIAL_SCRATCH_BYTES: u64 = 16 << 20;
const MAX_BATCH_SCRATCH_BYTES: u64 = 128 << 20;
/// Maximum recycled TLAS backing buffers retained in `tlas_buf_pool`.
const TLAS_BUF_POOL_CAP: usize = 8;
/// Maximum compacted-size queries queued per in-flight frame slot.
const COMPACT_QUERY_CAP: u32 = 4096;
/// Maximum static BLASes compacted/cloned per frame to keep copy work smooth across level loads.
const MAX_COMPACTIONS_PER_FRAME: usize = 256;
/// Maximum bytes copied per frame by `record_ready_compactions`.
const MAX_COMPACT_BYTES_PER_FRAME: u64 = 64 << 20;
/// Minimum uncompacted BLAS byte size routed through `transient_as_slabs` for compaction.
const MIN_COMPACT_ORIG_BYTES: u64 = 4096;
/// Default guest byte span used when a caller passes `guest_bytes == 0`.
const DEFAULT_GUEST_AS_BYTES: u64 = 4096;
/// Guest page shift (64 KiB pages, matching `page_table::GUEST_PAGE_SIZE`).
const GUEST_PAGE_SHIFT: u32 = crate::page_table::GUEST_PAGE_SHIFT;
/// Normal idle BLAS eviction age (in submit epochs without any live TLAS reference).
const IDLE_EVICT_EPOCHS_NORMAL: u64 = 300;
/// Under-pressure idle BLAS eviction age when HW RT VRAM exceeds `IDLE_EVICT_PRESSURE_BYTES`.
const IDLE_EVICT_EPOCHS_PRESSURE: u64 = 120;
/// HW RT VRAM threshold (`600 MiB`) above which idle BLAS eviction tightens to `120` epochs.
const IDLE_EVICT_PRESSURE_BYTES: u64 = 600 << 20;

#[inline]
fn gva_page_range(gva: u64, guest_bytes: u64) -> Option<std::ops::RangeInclusive<u32>> {
    if gva == 0 {
        return None;
    }
    let len = guest_bytes.max(1);
    let first = (gva >> GUEST_PAGE_SHIFT) as u32;
    let last = (gva.saturating_add(len - 1) >> GUEST_PAGE_SHIFT) as u32;
    Some(first..=last)
}

fn index_gva_pages(map: &mut HashMap<u32, Vec<u64>>, gva: u64, guest_bytes: u64) {
    let Some(range) = gva_page_range(gva, guest_bytes) else {
        return;
    };
    for p in range {
        let list = map.entry(p).or_default();
        if !list.contains(&gva) {
            list.push(gva);
        }
    }
}

fn unindex_gva_pages(map: &mut HashMap<u32, Vec<u64>>, gva: u64, guest_bytes: u64) {
    let Some(range) = gva_page_range(gva, guest_bytes) else {
        return;
    };
    for p in range {
        let mut remove_key = false;
        if let Some(list) = map.get_mut(&p) {
            if let Some(pos) = list.iter().position(|&x| x == gva) {
                list.swap_remove(pos);
            }
            remove_key = list.is_empty();
        }
        if remove_key {
            map.remove(&p);
        }
    }
}

/// Lifetime-segregated slab pool owning a hardware BLAS's AS storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AsSlabTier {
    /// Static BLASes queued for compaction/migration so transient build slabs drain completely to 0.
    Transient,
    /// Settled static BLASes (compacted/cloned from transient, plus `< 4096 B` static BLASes).
    Compact,
    /// `ALLOW_UPDATE` dynamic BLASes and GPU-refitted out-of-place updates.
    Dynamic,
}

/// `HAMLET_HW_RT_COMPACT=0`: disable static BLAS compaction (enabled by default).
fn hw_rt_compact_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_HW_RT_COMPACT").map(|v| v != "0").unwrap_or(true))
}

/// `DEVICE_LOCAL` sub-allocated slab for acceleration structures or `leaf_map` arrays, with a
/// coalescing free list so BLAS rebuilds reclaim VRAM instead of leaking unboundedly.
struct DeviceSlab {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bda: u64,
    size: u64,
    /// Exact `VkMemoryRequirements::size` allocated via `vkAllocateMemory`.
    alloc_size: u64,
    /// Sum of currently live sub-allocated byte ranges inside this slab.
    live_bytes: u64,
    cursor: u64,
    free_list: Vec<(u64, u64)>,
    live_allocs: usize,
}

impl DeviceSlab {
    fn new(
        vk: &VkContext,
        size: u64,
        usage: vk::BufferUsageFlags,
        name: &str,
    ) -> Result<Self> {
        let d = &vk.device;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&info, None) }.with_context(|| format!("vkCreateBuffer ({name})"))?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let mem_type = match vk.find_memory_type(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ) {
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
                return Err(e).with_context(|| format!("vkAllocateMemory ({name})"));
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(e).with_context(|| format!("vkBindBufferMemory ({name})"));
        }
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        vk.set_object_name(buffer, name);
        Ok(Self {
            buffer,
            memory,
            bda,
            size,
            alloc_size: reqs.size,
            live_bytes: 0,
            cursor: 0,
            free_list: Vec::new(),
            live_allocs: 0,
        })
    }

    fn alloc(&mut self, bytes: u64, align: u64) -> Option<(vk::Buffer, u64, u64)> {
        let a = align.max(16);
        let want = bytes.max(a);
        // First-fit from coalesced free list (aligned split).
        for i in 0..self.free_list.len() {
            let (f_off, f_len) = self.free_list[i];
            let aligned_off = f_off.next_multiple_of(a);
            let pad = aligned_off.saturating_sub(f_off);
            let need = pad.checked_add(want)?;
            if need <= f_len {
                let tail_off = aligned_off + want;
                let tail_len = (f_off + f_len) - tail_off;
                self.free_list.remove(i);
                if pad > 0 {
                    self.return_range(f_off, pad);
                }
                if tail_len > 0 {
                    self.return_range(tail_off, tail_len);
                }
                self.live_allocs += 1;
                self.live_bytes = self.live_bytes.saturating_add(want);
                return Some((self.buffer, aligned_off, self.bda + aligned_off));
            }
        }
        let off = self.cursor.next_multiple_of(a);
        let end = off.checked_add(want)?;
        if end > self.size {
            return None;
        }
        let pad = off.saturating_sub(self.cursor);
        if pad > 0 {
            self.return_range(self.cursor, pad);
        }
        self.cursor = end;
        self.live_allocs += 1;
        self.live_bytes = self.live_bytes.saturating_add(want);
        Some((self.buffer, off, self.bda + off))
    }

    fn free(&mut self, off: u64, len: u64) {
        if len == 0 {
            return;
        }
        debug_assert!(self.live_allocs > 0, "DeviceSlab::free underflow (double free)");
        self.live_allocs = self.live_allocs.saturating_sub(1);
        self.live_bytes = self.live_bytes.saturating_sub(len);
        self.return_range(off, len);
    }

    fn is_empty(&self) -> bool {
        self.live_allocs == 0
    }

    fn return_range(&mut self, off: u64, len: u64) {
        if len == 0 {
            return;
        }
        let pos = self.free_list.partition_point(|&(o, _)| o < off);
        self.free_list.insert(pos, (off, len));
        // Coalesce with next range.
        if pos + 1 < self.free_list.len() {
            let (o0, l0) = self.free_list[pos];
            let (o1, l1) = self.free_list[pos + 1];
            if o0 + l0 == o1 {
                self.free_list[pos] = (o0, l0 + l1);
                self.free_list.remove(pos + 1);
            }
        }
        // Coalesce with previous range.
        if pos > 0 {
            let (o0, l0) = self.free_list[pos - 1];
            let (o1, l1) = self.free_list[pos];
            if o0 + l0 == o1 {
                self.free_list[pos - 1] = (o0, l0 + l1);
                self.free_list.remove(pos);
            }
        }
        // Reclaim tail back into `cursor` when the last free block touches `cursor`.
        while let Some(&(o, l)) = self.free_list.last() {
            if o + l == self.cursor {
                self.cursor = o;
                self.free_list.pop();
            } else {
                break;
            }
        }
    }

    fn destroy(&mut self, d: &ash::Device) {
        unsafe {
            if self.buffer != vk::Buffer::null() {
                d.destroy_buffer(self.buffer, None);
                self.buffer = vk::Buffer::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                d.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
    }
}

/// Host-visible linear staging buffer chunk for one frame slot (vertices, instances, leaf maps).
struct StagingChunk {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    bda: u64,
    size: u64,
    cursor: u64,
}

unsafe impl Send for StagingChunk {}

impl StagingChunk {
    fn new(vk: &VkContext, size: u64, name: &'static str) -> Result<Self> {
        let d = &vk.device;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { d.create_buffer(&info, None) }.with_context(|| format!("vkCreateBuffer ({name})"))?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let (memory, _rebar) = match crate::host_mem::rebar_or_host_alloc(vk, d, reqs, true) {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| crate::own_ranges::map(d, memory, reqs.size, name))
        };
        let ptr = match mapped {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(e).with_context(|| format!("bind/map ({name})"));
            }
        };
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        vk.set_object_name(buffer, name);
        Ok(Self { buffer, memory, ptr, bda, size, cursor: 0 })
    }

    fn alloc(&mut self, bytes: u64, align: u64) -> Option<(vk::Buffer, u64, *mut u8, u64)> {
        let a = align.max(16);
        let off = self.cursor.next_multiple_of(a);
        let end = off.checked_add(bytes)?;
        if end > self.size {
            return None;
        }
        self.cursor = end;
        Some((self.buffer, off, unsafe { self.ptr.add(off as usize) }, self.bda + off))
    }

    fn reset(&mut self) {
        self.cursor = 0;
    }

    fn destroy(&mut self, d: &ash::Device) {
        unsafe {
            if self.buffer != vk::Buffer::null() {
                d.destroy_buffer(self.buffer, None);
                self.buffer = vk::Buffer::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                crate::own_ranges::free(d, self.memory);
                self.memory = vk::DeviceMemory::null();
            }
        }
    }
}

/// Ref-counted `DEVICE_LOCAL` `leaf_map` (+ optional `leaf_slots` inverse map) shared across
/// GPU-refitted versions of a BLAS.
struct HwLeafMap {
    bda: u64,
    /// Optional BDA of `uvec2[nleaf]` mapping guest leaf `li -> (slot_tri0, slot_tri1)` inside
    /// `refit_verts[slot]` (`0` when not uploaded). Packed into the same `slab_alloc` after `leaf_map`.
    leaf_slots_bda: u64,
    nleaf: u32,
    slab_alloc: Option<(usize, u64, u64)>,
}

/// Ref-counted live hardware BLAS + its `leaf_map` GPU address and reclaimable slab ranges.
/// Sharing via `Arc` makes `CopyAs` O(1) and lets `HwTlas` pin referenced BLASes across frames
/// so no BLAS is ever destroyed while a surviving TLAS still references its `as_bda`.
struct HwBlas {
    as_handle: vk::AccelerationStructureKHR,
    as_bda: u64,
    leaf_map: Arc<HwLeafMap>,
    /// Exact primitive count per HW opacity-group geometry for GPU-skinned `mode=UPDATE`.
    geom_prim_counts: Vec<u32>,
    /// Exact `OPAQUE` flag per HW opacity-group geometry for GPU-skinned `mode=UPDATE`.
    geom_opaque: Vec<bool>,
    /// Whether this BLAS was built with `VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR`.
    allow_update: bool,
    /// Slab allocation `(slab_idx, offset, size)` inside the pool named by `as_slab_tier`, or `None` if dedicated.
    as_slab_alloc: Option<(usize, u64, u64)>,
    /// Which lifetime-segregated slab tier owns `as_slab_alloc`.
    as_slab_tier: AsSlabTier,
    /// Optional dedicated `(buffer, memory, alloc_size)` for huge BLASes (> `AS_SLAB_BYTES`).
    dedicated: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
}

/// Per-GVA tracking metadata for a live hardware BLAS.
struct BlasEntry {
    blas: Arc<HwBlas>,
    guest_bytes: u64,
    last_used_epoch: u64,
    evict_stage1_epoch: Option<u64>,
}

/// A static BLAS whose compacted byte size was queried in `compact_query_pools[slot]` and awaits
/// readback once `slot` finishes on the GPU.
struct PendingCompactQuery {
    gva: u64,
    src_blas: Arc<HwBlas>,
    orig_bytes: u64,
    query_idx: u32,
}

/// A static BLAS whose compacted size has been read back and is ready for
/// `vkCmdCopyAccelerationStructureKHR` (`COMPACT` or `CLONE`) into `compact_as_slabs`.
struct ReadyCompact {
    gva: u64,
    src_blas: Arc<HwBlas>,
    orig_bytes: u64,
    dst_bytes: u64,
    mode: vk::CopyAccelerationStructureModeKHR,
}

/// One scheduled hardware BLAS update paired with a `bvh_refit_leaves` vertex-extraction slice.
struct HwRefitUpdateEntry {
    src_gva: u64,
    dst_gva: u64,
    hw_verts_bda: u64,
}

/// Prepared per-batch GPU vertex extraction plan passed between `HwRtManager` and `BvhRefitPass`.
pub struct HwRefitBatchPlan {
    /// 1:1 with the input `BlasRefitJob` slice; passed to `BvhRefitPass::record_blas_batch_with_hw_targets`.
    pub bvh_targets: Vec<Option<HwRefitJobTarget>>,
    updates: Vec<HwRefitUpdateEntry>,
}

impl HwRefitBatchPlan {
    pub fn has_updates(&self) -> bool {
        !self.updates.is_empty()
    }
}

/// Live hardware TLAS + its per-instance `blas_meta` BDA (both housed in one pooled `DEVICE_LOCAL`
/// buffer) + strong references to every BLAS it points at (preventing GPU UAF across frames).
struct HwTlas {
    as_handle: vk::AccelerationStructureKHR,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    buf_size: u64,
    /// Exact `VkMemoryRequirements::size` allocated for `memory`.
    alloc_size: u64,
    blas_meta_bda: u64,
    leaf_off: u32,
    ninst: u32,
    guest_bytes: u64,
    referenced_blases: Vec<Arc<HwBlas>>,
    /// Distinct guest BLAS VAs referenced by this TLAS (for `live_tlas_blas_counts`).
    referenced_blas_gvas: Vec<u64>,
}

impl HwTlas {
    fn destroy_handle_and_buffer(
        &self,
        d: &ash::Device,
        as_fn: &ash::khr::acceleration_structure::Device,
    ) {
        unsafe {
            as_fn.destroy_acceleration_structure(self.as_handle, None);
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

fn write_as_descriptors(
    d: &ash::Device,
    set: vk::DescriptorSet,
    first_elem: u32,
    handles: &[vk::AccelerationStructureKHR],
) {
    if handles.is_empty() {
        return;
    }
    let mut write_as = vk::WriteDescriptorSetAccelerationStructureKHR::default()
        .acceleration_structures(handles);
    let mut w = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .dst_array_element(first_elem)
        .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        .push_next(&mut write_as);
    w.descriptor_count = handles.len() as u32;
    unsafe { d.update_descriptor_sets(&[w], &[]) };
}

/// Cumulative counters for `HwRtManager` telemetry.
#[derive(Debug, Default, Clone, Copy)]
pub struct HwRtStats {
    pub blas_builds: u64,
    pub blas_build_calls: u64,
    pub blas_gpu_updates: u64,
    pub blas_gpu_update_skipped: u64,
    pub blas_rebuilds: u64,
    pub blas_copies: u64,
    pub blas_compacted: u64,
    pub compact_saved_bytes: u64,
    pub blas_evicted_unmap: u64,
    pub blas_evicted_idle: u64,
    pub tlas_builds: u64,
    pub tlas_buf_reuses: u64,
    pub tlas_instances_resolved: u64,
    pub tlas_instances_missing_blas: u64,
    pub as_slabs: usize,
    pub leaf_slabs: usize,
}

/// Exact `DEVICE_LOCAL` VRAM and host staging telemetry snapshot from [`HwRtManager::mem_stats`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HwRtMemStats {
    pub transient_as_slabs: usize,
    pub transient_as_vram_bytes: u64,
    pub transient_as_live_bytes: u64,
    pub compact_as_slabs: usize,
    pub compact_as_vram_bytes: u64,
    pub compact_as_live_bytes: u64,
    pub dynamic_as_slabs: usize,
    pub dynamic_as_vram_bytes: u64,
    pub dynamic_as_live_bytes: u64,
    pub leaf_slabs: usize,
    pub leaf_vram_bytes: u64,
    pub leaf_live_bytes: u64,
    pub dedicated_as_bytes: u64,
    pub tlas_vram_bytes: u64,
    pub scratch_vram_bytes: u64,
    pub refit_verts_vram_bytes: u64,
    pub tlas_table_vram_bytes: u64,
    pub staging_host_bytes: u64,
}

impl HwRtMemStats {
    /// Exact sum of all `DEVICE_LOCAL` `VkDeviceMemory` currently held by `HwRtManager`.
    pub fn total_vram_bytes(&self) -> u64 {
        self.transient_as_vram_bytes
            .saturating_add(self.compact_as_vram_bytes)
            .saturating_add(self.dynamic_as_vram_bytes)
            .saturating_add(self.leaf_vram_bytes)
            .saturating_add(self.dedicated_as_bytes)
            .saturating_add(self.tlas_vram_bytes)
            .saturating_add(self.scratch_vram_bytes)
            .saturating_add(self.refit_verts_vram_bytes)
            .saturating_add(self.tlas_table_vram_bytes)
    }
}

/// Manages Vulkan `VK_KHR_acceleration_structure` BLAS/TLAS resources, per-frame Set 0 TLAS
/// descriptor sets, `rt_compiled_layout`, and per-slot GPU-resident `HwTlasTable`s.
pub struct HwRtManager {
    device: ash::Device,
    as_fn: ash::khr::acceleration_structure::Device,
    scratch_align: u64,

    /// Set 0 layout with Binding 0 = `ACCELERATION_STRUCTURE_KHR[MAX_HW_TLAS_SLOTS]`.
    pub rt_set0_layout: vk::DescriptorSetLayout,
    /// Pipeline layout for lifted RT pipelines (`rt_set0_layout` + shared `set1_layout` + 112 B PC).
    pub rt_compiled_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,
    /// Per-frame-slot Set 0 descriptor sets (`FRAMES_IN_FLIGHT`).
    rt_set0: Vec<vk::DescriptorSet>,
    /// Next free TLAS descriptor slot (`1..MAX_HW_TLAS_SLOTS`) for each frame slot.
    next_tlas_slot: [u32; FRAMES_IN_FLIGHT],
    /// Whether `ensure_slot_inited` has seeded `rt_set0[slot]` and `tlas_table_bufs[slot]` this frame.
    slot_inited: [bool; FRAMES_IN_FLIGHT],

    /// Dummy empty TLAS bound at slot `0` (and any unused slots) so shaders never touch null AS.
    dummy_tlas: HwTlas,

    /// Per-frame-slot GPU-resident `HwTlasTable` (`HW_TLAS_TABLE_CAP * 32 B`), updated inline via `vkCmdUpdateBuffer`.
    tlas_table_bufs: Vec<vk::Buffer>,
    tlas_table_mems: Vec<vk::DeviceMemory>,
    tlas_table_bdas: Vec<u64>,
    tlas_table_vram_bytes: u64,
    /// CPU shadow of each slot's `HwTlasTable`.
    tlas_table_cpu: Vec<[HwTlasTableEntry; HW_TLAS_TABLE_CAP]>,

    /// Live `guest_blas_va -> BlasEntry`.
    blases: HashMap<u64, BlasEntry>,
    /// Live `guest_tlas_va -> Arc<HwTlas>` (persists across frames when a TLAS is not rebuilt every frame).
    latest_tlases: HashMap<u64, Arc<HwTlas>>,
    /// Reference count of live `latest_tlases` referencing each `blas_gva`.
    live_tlas_blas_counts: HashMap<u64, u32>,
    /// 64 KiB guest-page reverse index (`guest_page -> [blas_gva...]`) for `invalidate_guest_pages`.
    gpage_to_blases: HashMap<u32, Vec<u64>>,
    /// 64 KiB guest-page reverse index (`guest_page -> [tlas_gva...]`) for `invalidate_guest_pages`.
    gpage_to_tlases: HashMap<u32, Vec<u64>>,
    /// Shared set of evicted `blas_gva`s observed by `bvh.rs` for on-demand lazy rebuilds.
    evicted_gvas: Arc<RwLock<HashSet<u64>>>,
    /// 32 MiB slabs exclusively for static BLASes queued for compaction/migration (`keep_idle = 0` when drained).
    transient_as_slabs: Vec<Option<DeviceSlab>>,
    /// 32 MiB slabs for settled static BLASes (compacted/cloned from transient + `< 4096 B` static BLASes).
    compact_as_slabs: Vec<Option<DeviceSlab>>,
    /// 32 MiB slabs for `ALLOW_UPDATE` dynamic BLASes and GPU-refitted updates (`keep_idle = 1` while dynamic BLASes exist).
    dynamic_as_slabs: Vec<Option<DeviceSlab>>,
    /// 16 MiB slabs for per-BLAS `leaf_map` arrays (`TRANSFER_DST | STORAGE_BUFFER`).
    leaf_slabs: Vec<Option<DeviceSlab>>,
    /// Exact lifetime counter of `DEVICE_LOCAL` `VkDeviceMemory` held by all TLAS buffers (dummy + live + retired + pooled).
    tlas_vram_bytes: u64,
    /// Exact lifetime counter of `DEVICE_LOCAL` `VkDeviceMemory` held by oversized dedicated BLAS buffers.
    dedicated_as_bytes: u64,
    /// Per-slot query pools (`ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`) for static BLAS compaction.
    compact_query_pools: Vec<vk::QueryPool>,
    compact_query_used: [u32; FRAMES_IN_FLIGHT],
    compact_pending_query: Vec<Vec<PendingCompactQuery>>,
    pending_compact_queue: VecDeque<(u64, Arc<HwBlas>, u64)>,
    ready_compactions: VecDeque<ReadyCompact>,
    /// Per-slot pinned `Arc<HwBlas>` references (sources/targets of in-flight compaction copies & GPU refit UPDATE sources).
    slot_pinned_blases: Vec<Vec<Arc<HwBlas>>>,
    /// Per-slot rollback records `(gva, previous_uncompacted_blas, guest_bytes)` in case a frame is dropped on OOM.
    slot_compacted_rollbacks: Vec<Vec<(u64, Arc<HwBlas>, u64)>>,
    /// Per-frame-slot linear staging arenas (vertices, leaf_map uploads, TLAS instance descs, blas_meta arrays).
    staging: Vec<Vec<StagingChunk>>,
    /// Shared GPU build scratch buffer (`STORAGE_BUFFER | SHADER_DEVICE_ADDRESS`).
    scratch: Option<DeviceSlab>,
    /// Retired scratch slabs waiting for GPU completion.
    retired_scratch: VecDeque<(u64, DeviceSlab)>,
    /// Per-slot `DEVICE_LOCAL` flat float3 vertex extraction buffers for GPU-skinned BLAS updates.
    refit_verts: Vec<Option<DeviceSlab>>,
    /// Whether `refit_verts[slot]` has already been read by an AS build in this frame (needs WAR barrier before refill).
    refit_verts_used: [bool; FRAMES_IN_FLIGHT],
    /// Retired `refit_verts` slabs waiting for GPU completion.
    retired_refit_verts: VecDeque<(u64, DeviceSlab)>,

    /// Recycled `DEVICE_LOCAL` buffers `(buffer, memory, buf_size, alloc_size)` for TLAS `[as_storage | blas_meta]`.
    tlas_buf_pool: Vec<(vk::Buffer, vk::DeviceMemory, u64, u64)>,
    /// Deferred BLAS and TLAS destruction queues keyed by submit epoch.
    submit_epoch: u64,
    completed_epoch: u64,
    slot_epoch: [u64; FRAMES_IN_FLIGHT],
    retired_blases: VecDeque<(u64, HwBlas)>,
    retired_tlases: VecDeque<(u64, HwTlas)>,
    /// Per-slot pinned `Arc<HwTlas>` references kept alive until that slot finishes on the GPU.
    slot_pinned_tlases: Vec<Vec<Arc<HwTlas>>>,
    /// Guest VAs recorded into `slot` before submit (rolled back on `abort_slot` after OOM drop).
    slot_recorded_blases: Vec<Vec<u64>>,
    slot_recorded_tlases: Vec<Vec<u64>>,
    warned_tlas_slots_full: bool,
    warned_tlas_table_full: bool,

    pub stats: HwRtStats,
}

unsafe impl Send for HwRtManager {}

impl HwRtManager {
    /// Initialize hardware RT layouts, per-frame Set 0 descriptor sets, dummy TLAS, and `HwTlasTable`.
    /// Requires `vk.khr_acceleration_structure.is_some()`.
    pub fn new(
        vk: &VkContext,
        set1_layout: vk::DescriptorSetLayout,
        push_stages: vk::ShaderStageFlags,
        push_bytes: u32,
    ) -> Result<Self> {
        let Some(as_fn) = vk.khr_acceleration_structure.clone() else {
            bail!("HwRtManager requires VK_KHR_acceleration_structure");
        };
        if !vk.caps.has_as_update_after_bind {
            bail!("HwRtManager requires descriptorBindingAccelerationStructureUpdateAfterBind");
        }
        let d = vk.device.clone();

        let (rt_set0_layout, rt_compiled_layout) = create_rt_layouts(vk, set1_layout, push_stages, push_bytes)?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            descriptor_count: FRAMES_IN_FLIGHT as u32 * MAX_HW_TLAS_SLOTS,
        }];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        let desc_pool = match unsafe { d.create_descriptor_pool(&dp_ci, None) } {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    d.destroy_pipeline_layout(rt_compiled_layout, None);
                    d.destroy_descriptor_set_layout(rt_set0_layout, None);
                }
                return Err(e).context("vkCreateDescriptorPool (hw_rt)");
            }
        };
        let alloc_layouts = vec![rt_set0_layout; FRAMES_IN_FLIGHT];
        let rt_set0 = match unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&alloc_layouts),
            )
        } {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    d.destroy_descriptor_pool(desc_pool, None);
                    d.destroy_pipeline_layout(rt_compiled_layout, None);
                    d.destroy_descriptor_set_layout(rt_set0_layout, None);
                }
                return Err(e).context("vkAllocateDescriptorSets (hw_rt)");
            }
        };

        // Build a valid 0-instance dummy TLAS synchronously once so slot 0 is always valid.
        let dummy_tlas = match Self::create_empty_tlas(vk, &as_fn) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    d.destroy_descriptor_pool(desc_pool, None);
                    d.destroy_pipeline_layout(rt_compiled_layout, None);
                    d.destroy_descriptor_set_layout(rt_set0_layout, None);
                }
                return Err(e);
            }
        };

        // Point every slot of every frame's rt_set0 at `dummy_tlas`.
        let dummy_handles = [dummy_tlas.as_handle; MAX_HW_TLAS_SLOTS as usize];
        for &set in &rt_set0 {
            write_as_descriptors(&d, set, 0, &dummy_handles);
        }

        // Allocate per-slot GPU-resident HwTlasTables (64 × 32 B = 2 KiB each, DEVICE_LOCAL).
        let table_bytes = (HW_TLAS_TABLE_CAP * size_of::<HwTlasTableEntry>()) as u64;
        let mut tlas_table_bufs = Vec::with_capacity(FRAMES_IN_FLIGHT);
        let mut tlas_table_mems = Vec::with_capacity(FRAMES_IN_FLIGHT);
        let mut tlas_table_bdas = Vec::with_capacity(FRAMES_IN_FLIGHT);
        let mut tlas_table_vram_bytes = 0u64;
        for _ in 0..FRAMES_IN_FLIGHT {
            let slab = match DeviceSlab::new(
                vk,
                table_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                "hamlet.hw_rt.tlas_table",
            ) {
                Ok(s) => s,
                Err(e) => {
                    for (&b, &m) in tlas_table_bufs.iter().zip(tlas_table_mems.iter()) {
                        unsafe {
                            d.destroy_buffer(b, None);
                            d.free_memory(m, None);
                        }
                    }
                    dummy_tlas.destroy_handle_and_buffer(&d, &as_fn);
                    unsafe {
                        d.destroy_descriptor_pool(desc_pool, None);
                        d.destroy_pipeline_layout(rt_compiled_layout, None);
                        d.destroy_descriptor_set_layout(rt_set0_layout, None);
                    }
                    return Err(e);
                }
            };
            if let Err(e) = Self::zero_buffer_sync(vk, slab.buffer, table_bytes) {
                unsafe {
                    d.destroy_buffer(slab.buffer, None);
                    d.free_memory(slab.memory, None);
                    for (&b, &m) in tlas_table_bufs.iter().zip(tlas_table_mems.iter()) {
                        d.destroy_buffer(b, None);
                        d.free_memory(m, None);
                    }
                }
                dummy_tlas.destroy_handle_and_buffer(&d, &as_fn);
                unsafe {
                    d.destroy_descriptor_pool(desc_pool, None);
                    d.destroy_pipeline_layout(rt_compiled_layout, None);
                    d.destroy_descriptor_set_layout(rt_set0_layout, None);
                }
                return Err(e);
            }
            tlas_table_bufs.push(slab.buffer);
            tlas_table_mems.push(slab.memory);
            tlas_table_bdas.push(slab.bda);
            tlas_table_vram_bytes = tlas_table_vram_bytes.saturating_add(slab.alloc_size);
        }

        let mut compact_query_pools = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let qp_ci = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                .query_count(COMPACT_QUERY_CAP);
            match unsafe { d.create_query_pool(&qp_ci, None) } {
                Ok(qp) => compact_query_pools.push(qp),
                Err(e) => {
                    unsafe {
                        for qp in compact_query_pools {
                            d.destroy_query_pool(qp, None);
                        }
                        for (&b, &m) in tlas_table_bufs.iter().zip(tlas_table_mems.iter()) {
                            d.destroy_buffer(b, None);
                            d.free_memory(m, None);
                        }
                    }
                    dummy_tlas.destroy_handle_and_buffer(&d, &as_fn);
                    unsafe {
                        d.destroy_descriptor_pool(desc_pool, None);
                        d.destroy_pipeline_layout(rt_compiled_layout, None);
                        d.destroy_descriptor_set_layout(rt_set0_layout, None);
                    }
                    return Err(e).context("vkCreateQueryPool (hw_rt compact)");
                }
            }
        }

        let dummy_tlas_alloc = dummy_tlas.alloc_size;
        Ok(Self {
            device: d,
            as_fn,
            scratch_align: vk.min_as_scratch_offset_alignment.max(256),
            rt_set0_layout,
            rt_compiled_layout,
            desc_pool,
            rt_set0,
            next_tlas_slot: [1; FRAMES_IN_FLIGHT],
            slot_inited: [false; FRAMES_IN_FLIGHT],
            dummy_tlas,
            tlas_table_bufs,
            tlas_table_mems,
            tlas_table_bdas,
            tlas_table_vram_bytes,
            tlas_table_cpu: vec![[HwTlasTableEntry::default(); HW_TLAS_TABLE_CAP]; FRAMES_IN_FLIGHT],
            blases: HashMap::new(),
            latest_tlases: HashMap::new(),
            live_tlas_blas_counts: HashMap::new(),
            gpage_to_blases: HashMap::new(),
            gpage_to_tlases: HashMap::new(),
            evicted_gvas: Arc::new(RwLock::new(HashSet::new())),
            transient_as_slabs: Vec::new(),
            compact_as_slabs: Vec::new(),
            dynamic_as_slabs: Vec::new(),
            leaf_slabs: Vec::new(),
            tlas_vram_bytes: dummy_tlas_alloc,
            dedicated_as_bytes: 0,
            compact_query_pools,
            compact_query_used: [0; FRAMES_IN_FLIGHT],
            compact_pending_query: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            pending_compact_queue: VecDeque::new(),
            ready_compactions: VecDeque::new(),
            slot_pinned_blases: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            slot_compacted_rollbacks: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            staging: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            scratch: None,
            retired_scratch: VecDeque::new(),
            refit_verts: (0..FRAMES_IN_FLIGHT).map(|_| None).collect(),
            refit_verts_used: [false; FRAMES_IN_FLIGHT],
            retired_refit_verts: VecDeque::new(),
            tlas_buf_pool: Vec::new(),
            submit_epoch: 0,
            completed_epoch: 0,
            slot_epoch: [0; FRAMES_IN_FLIGHT],
            retired_blases: VecDeque::new(),
            retired_tlases: VecDeque::new(),
            slot_pinned_tlases: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            slot_recorded_blases: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            slot_recorded_tlases: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            warned_tlas_slots_full: false,
            warned_tlas_table_full: false,
            stats: HwRtStats::default(),
        })
    }

    fn zero_buffer_sync(vk: &VkContext, buf: vk::Buffer, size: u64) -> Result<()> {
        let d = &vk.device;
        let cp = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }?[0];
        let res = (|| -> Result<()> {
            unsafe {
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                d.cmd_fill_buffer(cmd, buf, 0, size, 0);
                d.end_command_buffer(cmd)?;
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd)
        })();
        unsafe { d.destroy_command_pool(cp, None) };
        res
    }

    fn create_empty_tlas(
        vk: &VkContext,
        as_fn: &ash::khr::acceleration_structure::Device,
    ) -> Result<HwTlas> {
        let d = &vk.device;
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: 0 }),
            });
        let geoms = [geom];
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            as_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[0],
                &mut sizes,
            );
        }
        let as_bytes = sizes.acceleration_structure_size.max(256);
        let mut backing = DeviceSlab::new(
            vk,
            as_bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            "hamlet.hw_rt.dummy_tlas",
        )?;
        let as_handle = match unsafe {
            as_fn.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(backing.buffer)
                    .offset(0)
                    .size(as_bytes)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        } {
            Ok(h) => h,
            Err(e) => {
                backing.destroy(d);
                return Err(e.into());
            }
        };
        let scratch_bytes = sizes.build_scratch_size.max(256);
        let mut scratch = match DeviceSlab::new(
            vk,
            scratch_bytes + vk.min_as_scratch_offset_alignment.max(256),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            "hamlet.hw_rt.dummy_scratch",
        ) {
            Ok(s) => s,
            Err(e) => {
                unsafe { as_fn.destroy_acceleration_structure(as_handle, None) };
                backing.destroy(d);
                return Err(e);
            }
        };
        let (_, _, scratch_bda) = match scratch
            .alloc(scratch_bytes, vk.min_as_scratch_offset_alignment.max(256))
            .context("dummy scratch alloc")
        {
            Ok(hit) => hit,
            Err(e) => {
                scratch.destroy(d);
                unsafe { as_fn.destroy_acceleration_structure(as_handle, None) };
                backing.destroy(d);
                return Err(e);
            }
        };

        let cp = match unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        } {
            Ok(p) => p,
            Err(e) => {
                scratch.destroy(d);
                unsafe { as_fn.destroy_acceleration_structure(as_handle, None) };
                backing.destroy(d);
                return Err(e.into());
            }
        };
        let cmd = match unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(v) => v[0],
            Err(e) => {
                unsafe { d.destroy_command_pool(cp, None) };
                scratch.destroy(d);
                unsafe { as_fn.destroy_acceleration_structure(as_handle, None) };
                backing.destroy(d);
                return Err(e.into());
            }
        };
        let build_res = (|| -> Result<()> {
            let b = build_info
                .dst_acceleration_structure(as_handle)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_bda });
            let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()];
            let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
            unsafe {
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                as_fn.cmd_build_acceleration_structures(cmd, &[b], &ranges);
                d.end_command_buffer(cmd)?;
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd)
        })();
        unsafe { d.destroy_command_pool(cp, None) };
        scratch.destroy(d);
        if let Err(e) = build_res {
            unsafe { as_fn.destroy_acceleration_structure(as_handle, None) };
            backing.destroy(d);
            return Err(e);
        }
        Ok(HwTlas {
            as_handle,
            buffer: backing.buffer,
            memory: backing.memory,
            buf_size: as_bytes,
            alloc_size: backing.alloc_size,
            blas_meta_bda: 0,
            leaf_off: 0,
            ninst: 0,
            guest_bytes: 0,
            referenced_blases: Vec::new(),
            referenced_blas_gvas: Vec::new(),
        })
    }

    /// GPU BDA of `slot`'s 64-entry `HwTlasTable` (passed in `AbiPushConstants::arg1_va` for RT shaders).
    pub fn tlas_table_bda(&self, slot: usize) -> u64 {
        self.tlas_table_bdas[slot % self.tlas_table_bdas.len()]
    }

    /// Per-frame-slot Set 0 descriptor set (`Binding 0 = tlas[0..MAX_HW_TLAS_SLOTS]`).
    pub fn set0_for_slot(&self, slot: usize) -> vk::DescriptorSet {
        self.rt_set0[slot % self.rt_set0.len()]
    }

    /// Number of live hardware BLAS entries currently tracked.
    pub fn blas_count(&self) -> usize {
        self.blases.len()
    }

    /// Number of live hardware TLAS entries currently tracked.
    pub fn tlas_count(&self) -> usize {
        self.latest_tlases.len()
    }

    /// Shared handle to the set of evicted `blas_gva`s for `bvh.rs` lazy on-demand rebuilds.
    pub fn evicted_gvas_handle(&self) -> Arc<RwLock<HashSet<u64>>> {
        Arc::clone(&self.evicted_gvas)
    }

    /// Clear `gva` from `evicted_gvas` once a fresh hardware BLAS build/copy has been issued.
    pub fn clear_evicted_gva(&self, gva: u64) {
        if gva == 0 {
            return;
        }
        let present = self.evicted_gvas.read().unwrap_or_else(|e| e.into_inner()).contains(&gva);
        if present {
            self.evicted_gvas.write().unwrap_or_else(|e| e.into_inner()).remove(&gva);
        }
    }

    /// Exact snapshot of all `DEVICE_LOCAL` VRAM and host staging memory currently held by `HwRtManager`.
    pub fn mem_stats(&self) -> HwRtMemStats {
        let sum_slabs = |pool: &[Option<DeviceSlab>]| -> (usize, u64, u64) {
            let mut cnt = 0usize;
            let mut vram = 0u64;
            let mut live = 0u64;
            for s in pool.iter().flatten() {
                cnt += 1;
                vram = vram.saturating_add(s.alloc_size);
                live = live.saturating_add(s.live_bytes);
            }
            (cnt, vram, live)
        };
        let (transient_as_slabs, transient_as_vram_bytes, transient_as_live_bytes) =
            sum_slabs(&self.transient_as_slabs);
        let (compact_as_slabs, compact_as_vram_bytes, compact_as_live_bytes) =
            sum_slabs(&self.compact_as_slabs);
        let (dynamic_as_slabs, dynamic_as_vram_bytes, dynamic_as_live_bytes) =
            sum_slabs(&self.dynamic_as_slabs);
        let (leaf_slabs, leaf_vram_bytes, leaf_live_bytes) = sum_slabs(&self.leaf_slabs);
        let scratch_vram_bytes = self
            .scratch
            .as_ref()
            .map_or(0u64, |s| s.alloc_size)
            .saturating_add(self.retired_scratch.iter().map(|(_, s)| s.alloc_size).sum::<u64>());
        let refit_verts_vram_bytes = self
            .refit_verts
            .iter()
            .flatten()
            .map(|s| s.alloc_size)
            .sum::<u64>()
            .saturating_add(self.retired_refit_verts.iter().map(|(_, s)| s.alloc_size).sum::<u64>());
        let staging_host_bytes = self
            .staging
            .iter()
            .flat_map(|v| v.iter())
            .map(|c| c.size)
            .sum::<u64>();
        HwRtMemStats {
            transient_as_slabs,
            transient_as_vram_bytes,
            transient_as_live_bytes,
            compact_as_slabs,
            compact_as_vram_bytes,
            compact_as_live_bytes,
            dynamic_as_slabs,
            dynamic_as_vram_bytes,
            dynamic_as_live_bytes,
            leaf_slabs,
            leaf_vram_bytes,
            leaf_live_bytes,
            dedicated_as_bytes: self.dedicated_as_bytes,
            tlas_vram_bytes: self.tlas_vram_bytes,
            scratch_vram_bytes,
            refit_verts_vram_bytes,
            tlas_table_vram_bytes: self.tlas_table_vram_bytes,
            staging_host_bytes,
        }
    }

    /// Invalidate all hardware BLASes and TLASes whose 64 KiB guest page span overlaps
    /// `[first_page .. first_page + count)`. Removed BLAS GVAs are recorded in `evicted_gvas`
    /// and all destroyed GPU resources are deferred via `submit_epoch + 1`.
    pub fn invalidate_guest_pages(&mut self, first_page: u32, count: u32) {
        if count == 0 {
            return;
        }
        let end_page = first_page.saturating_add(count);

        let mut tlas_gvas: Vec<u64> = Vec::new();
        if (count as usize) <= self.gpage_to_tlases.len() {
            for p in first_page..end_page {
                if let Some(v) = self.gpage_to_tlases.get(&p) {
                    tlas_gvas.extend_from_slice(v);
                }
            }
        } else {
            for (&p, v) in &self.gpage_to_tlases {
                if p >= first_page && p < end_page {
                    tlas_gvas.extend_from_slice(v);
                }
            }
        }
        tlas_gvas.sort_unstable();
        tlas_gvas.dedup();
        for gva in tlas_gvas {
            if let Some(old) = self.remove_latest_tlas(gva)
                && let Ok(owned) = Arc::try_unwrap(old)
            {
                self.retired_tlases.push_back((self.submit_epoch + 1, owned));
            }
        }

        let mut blas_gvas: Vec<u64> = Vec::new();
        if (count as usize) <= self.gpage_to_blases.len() {
            for p in first_page..end_page {
                if let Some(v) = self.gpage_to_blases.get(&p) {
                    blas_gvas.extend_from_slice(v);
                }
            }
        } else {
            for (&p, v) in &self.gpage_to_blases {
                if p >= first_page && p < end_page {
                    blas_gvas.extend_from_slice(v);
                }
            }
        }
        blas_gvas.sort_unstable();
        blas_gvas.dedup();
        if !blas_gvas.is_empty() {
            {
                let mut evicted = self.evicted_gvas.write().unwrap_or_else(|e| e.into_inner());
                for &gva in &blas_gvas {
                    evicted.insert(gva);
                }
            }
            for gva in blas_gvas {
                if let Some(entry) = self.remove_blas(gva) {
                    self.stats.blas_evicted_unmap += 1;
                    self.release_blas_arc(entry.blas, false);
                }
            }
        }
    }

    /// Drain all GPU-idle retired queues and pooled TLAS buffers after `vkQueueWaitIdle` (for
    /// `trim_after_oom`) and reclaim every empty `DeviceSlab`. Never advances `completed_epoch`
    /// past `submit_epoch` so resources retired during an unsubmitted / retried command buffer
    /// (stamped `submit_epoch + 1`) are never destroyed before that command buffer finishes.
    pub fn retire_all_idle(&mut self) {
        self.completed_epoch = self.completed_epoch.max(self.submit_epoch);
        let done = self.completed_epoch;
        self.run_stage2_idle_eviction();
        while self.retired_tlases.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, mut t)) = self.retired_tlases.pop_front() {
                for b_arc in t.referenced_blases.drain(..) {
                    if let Ok(owned_b) = Arc::try_unwrap(b_arc) {
                        self.destroy_blas(owned_b);
                    }
                }
                t.destroy_handle_and_buffer(&self.device, &self.as_fn);
                self.tlas_vram_bytes = self.tlas_vram_bytes.saturating_sub(t.alloc_size);
            }
        }
        for (buf, mem, _, alloc_size) in self.tlas_buf_pool.drain(..) {
            unsafe {
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
            }
            self.tlas_vram_bytes = self.tlas_vram_bytes.saturating_sub(alloc_size);
        }
        while self.retired_blases.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, b)) = self.retired_blases.pop_front() {
                self.destroy_blas(b);
            }
        }
        while self.retired_scratch.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, mut s)) = self.retired_scratch.pop_front() {
                s.destroy(&self.device);
            }
        }
        while self.retired_refit_verts.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, mut s)) = self.retired_refit_verts.pop_front() {
                s.destroy(&self.device);
            }
        }
        self.reclaim_empty_slabs();
    }

    /// Lazily seed `rt_set0[slot]` and `tlas_table_bufs[slot]` from any surviving cross-frame TLASes.
    /// Must be called before recording any TLAS build or RT compute dispatch in `cmd` for `slot`.
    pub fn ensure_slot_inited(&mut self, cmd: vk::CommandBuffer, slot: usize) {
        if self.slot_inited[slot] {
            return;
        }
        self.slot_inited[slot] = true;
        self.tlas_table_cpu[slot] = [HwTlasTableEntry::default(); HW_TLAS_TABLE_CAP];
        self.next_tlas_slot[slot] = 1;
        let mut existing: Vec<(u64, Arc<HwTlas>)> =
            self.latest_tlases.iter().map(|(&k, v)| (k, Arc::clone(v))).collect();
        existing.sort_unstable_by_key(|(gva, _)| *gva);
        for (gva, tlas) in existing {
            let tslot = self.next_tlas_slot[slot];
            if tslot >= MAX_HW_TLAS_SLOTS {
                if !self.warned_tlas_slots_full {
                    self.warned_tlas_slots_full = true;
                    eprintln!(
                        "[hamlet-vk] HW RT warning: live TLAS count exceeded MAX_HW_TLAS_SLOTS ({MAX_HW_TLAS_SLOTS}); extra TLASes skipped"
                    );
                }
                break;
            }
            let entry = HwTlasTableEntry {
                guest_tlas_va: gva,
                blas_meta_bda: tlas.blas_meta_bda,
                tlas_leaf_off: tlas.leaf_off,
                tlas_slot: tslot,
                ninst: tlas.ninst,
                _pad: 0,
            };
            if self.upsert_tlas_table_entry(slot, entry).is_none() {
                if !self.warned_tlas_table_full {
                    self.warned_tlas_table_full = true;
                    eprintln!(
                        "[hamlet-vk] HW RT warning: HwTlasTable ({HW_TLAS_TABLE_CAP} entries) full during slot seed"
                    );
                }
                break;
            }
            write_as_descriptors(&self.device, self.rt_set0[slot], tslot, &[tlas.as_handle]);
            self.slot_pinned_tlases[slot].push(tlas);
            self.next_tlas_slot[slot] = tslot + 1;
        }
        // Upload the entire 2 KiB initial table for this slot via `vkCmdUpdateBuffer`.
        let tbuf = self.tlas_table_bufs[slot];
        let pre = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(tbuf)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let post = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(tbuf)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre));
            let bytes = std::slice::from_raw_parts(
                self.tlas_table_cpu[slot].as_ptr().cast::<u8>(),
                HW_TLAS_TABLE_CAP * size_of::<HwTlasTableEntry>(),
            );
            self.device.cmd_update_buffer(cmd, tbuf, 0, bytes);
            self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&post));
        }
    }

    /// Record that `slot` has been submitted to the GPU queue, then run Stage 1 idle BLAS eviction.
    pub fn note_submitted(&mut self, slot: usize) {
        self.submit_epoch += 1;
        if let Some(se) = self.slot_epoch.get_mut(slot) {
            *se = self.submit_epoch;
        }
        self.slot_inited[slot] = false;
        if let Some(v) = self.slot_recorded_blases.get_mut(slot) {
            v.clear();
        }
        if let Some(v) = self.slot_recorded_tlases.get_mut(slot) {
            v.clear();
        }
        let rollbacks: Vec<(u64, Arc<HwBlas>, u64)> = self
            .slot_compacted_rollbacks
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for (_, src, _) in rollbacks {
            self.release_blas_arc(src, false);
        }
        self.run_stage1_idle_eviction();
    }

    fn run_stage1_idle_eviction(&mut self) {
        if self.blases.is_empty() {
            return;
        }
        let idle_epochs = if self.mem_stats().total_vram_bytes() > IDLE_EVICT_PRESSURE_BYTES {
            IDLE_EVICT_EPOCHS_PRESSURE
        } else {
            IDLE_EVICT_EPOCHS_NORMAL
        };
        let cur_epoch = self.submit_epoch;
        for (&gva, entry) in self.blases.iter_mut() {
            if entry.evict_stage1_epoch.is_some() {
                continue;
            }
            if self.live_tlas_blas_counts.get(&gva).copied().unwrap_or(0) == 0
                && cur_epoch.saturating_sub(entry.last_used_epoch) >= idle_epochs
            {
                entry.evict_stage1_epoch = Some(cur_epoch);
            }
        }
    }

    fn run_stage2_idle_eviction(&mut self) {
        // Wait `8` completed epochs past Stage 1 (covering `FRAMES_IN_FLIGHT` + any frontend
        // open-frame TLAS queue depth) before removing from `self.blases` and publishing to
        // `evicted_gvas`, so a still-resident BLAS referenced by an in-flight TLAS is simply
        // revived without forcing a redundant CPU rebuild.
        const STAGE2_GRACE_EPOCHS: u64 = 8;
        let done = self.completed_epoch;
        let mut stage2_evict: Vec<u64> = Vec::new();
        for (&gva, entry) in &self.blases {
            if let Some(s1) = entry.evict_stage1_epoch
                && done >= s1.saturating_add(STAGE2_GRACE_EPOCHS)
                && self.live_tlas_blas_counts.get(&gva).copied().unwrap_or(0) == 0
            {
                stage2_evict.push(gva);
            }
        }
        if !stage2_evict.is_empty() {
            let mut evicted = self.evicted_gvas.write().unwrap_or_else(|e| e.into_inner());
            for &gva in &stage2_evict {
                evicted.insert(gva);
            }
        }
        for gva in stage2_evict {
            if let Some(entry) = self.remove_blas(gva) {
                self.stats.blas_evicted_idle += 1;
                self.release_blas_arc(entry.blas, true);
            }
        }
    }

    /// Roll back any BLASes/TLASes recorded into `slot` whose command buffer was dropped on OOM
    /// before reaching the GPU, so subsequent TLAS builds never reference unbuilt AS handles.
    pub fn abort_slot(&mut self, slot: usize) {
        self.slot_inited[slot] = false;
        if let Some(used) = self.refit_verts_used.get_mut(slot) {
            *used = false;
        }
        if let Some(used) = self.compact_query_used.get_mut(slot) {
            *used = 0;
        }
        let pending_q: Vec<PendingCompactQuery> = self
            .compact_pending_query
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for q in pending_q {
            self.release_blas_arc(q.src_blas, false);
        }
        let pinned_b: Vec<Arc<HwBlas>> = self
            .slot_pinned_blases
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for arc in pinned_b {
            self.release_blas_arc(arc, false);
        }
        if let Some(pinned_t) = self.slot_pinned_tlases.get_mut(slot) {
            for arc in pinned_t.drain(..) {
                if let Ok(owned) = Arc::try_unwrap(arc) {
                    self.retired_tlases.push_back((self.submit_epoch + 1, owned));
                }
            }
        }
        let rec_blases: Vec<u64> = self
            .slot_recorded_blases
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for gva in rec_blases {
            if let Some(old) = self.remove_blas(gva) {
                self.release_blas_arc(old.blas, false);
            }
        }
        // Apply compaction rollbacks AFTER draining `slot_recorded_blases` so a BLAS compacted
        // and then rebuilt in the aborted command buffer restores its valid pre-compaction source.
        let rollbacks: Vec<(u64, Arc<HwBlas>, u64)> = self
            .slot_compacted_rollbacks
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for (gva, prev_src, guest_bytes) in rollbacks {
            // Skip restoring GVAs invalidated/evicted during the aborted frame.
            if self.evicted_gvas.read().unwrap_or_else(|e| e.into_inner()).contains(&gva) {
                self.release_blas_arc(prev_src, false);
                continue;
            }
            let replaced = self
                .blases
                .get_mut(&gva)
                .map(|entry| std::mem::replace(&mut entry.blas, Arc::clone(&prev_src)));
            if let Some(unbuilt) = replaced {
                self.release_blas_arc(prev_src, false);
                self.release_blas_arc(unbuilt, false);
            } else {
                let gb = if guest_bytes > 0 { guest_bytes } else { DEFAULT_GUEST_AS_BYTES };
                index_gva_pages(&mut self.gpage_to_blases, gva, gb);
                self.blases.insert(
                    gva,
                    BlasEntry {
                        blas: prev_src,
                        guest_bytes: gb,
                        last_used_epoch: self.submit_epoch,
                        evict_stage1_epoch: None,
                    },
                );
            }
        }
        let rec_tlases: Vec<u64> = self
            .slot_recorded_tlases
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for gva in rec_tlases {
            if let Some(old) = self.remove_latest_tlas(gva)
                && let Ok(owned) = Arc::try_unwrap(old)
            {
                self.retired_tlases.push_back((self.submit_epoch + 1, owned));
            }
        }
    }

    fn release_blas_arc(&mut self, arc: Arc<HwBlas>, gpu_idle: bool) {
        if let Ok(owned) = Arc::try_unwrap(arc) {
            if gpu_idle {
                self.destroy_blas(owned);
            } else {
                self.retired_blases.push_back((self.submit_epoch + 1, owned));
            }
        }
    }

    fn slab_pool_mut(&mut self, tier: AsSlabTier) -> &mut Vec<Option<DeviceSlab>> {
        match tier {
            AsSlabTier::Transient => &mut self.transient_as_slabs,
            AsSlabTier::Compact => &mut self.compact_as_slabs,
            AsSlabTier::Dynamic => &mut self.dynamic_as_slabs,
        }
    }

    fn find_live_gva_for_blas(&self, gva_hint: u64, target: &Arc<HwBlas>) -> Option<u64> {
        if self.blases.get(&gva_hint).is_some_and(|cur| Arc::ptr_eq(&cur.blas, target)) {
            return Some(gva_hint);
        }
        self.blases
            .iter()
            .find(|(_, cur)| Arc::ptr_eq(&cur.blas, target))
            .map(|(&gva, _)| gva)
    }

    fn remove_blas(&mut self, gva: u64) -> Option<BlasEntry> {
        let entry = self.blases.remove(&gva)?;
        unindex_gva_pages(&mut self.gpage_to_blases, gva, entry.guest_bytes);
        Some(entry)
    }

    fn insert_latest_tlas(&mut self, gva: u64, tlas: Arc<HwTlas>) {
        if let Some(old) = self.remove_latest_tlas(gva)
            && let Ok(owned) = Arc::try_unwrap(old)
        {
            self.retired_tlases.push_back((self.submit_epoch + 1, owned));
        }
        let next_epoch = self.submit_epoch.saturating_add(1);
        for &bgva in &tlas.referenced_blas_gvas {
            *self.live_tlas_blas_counts.entry(bgva).or_insert(0) += 1;
            let mut cleared = false;
            if let Some(entry) = self.blases.get_mut(&bgva) {
                entry.last_used_epoch = next_epoch;
                cleared = entry.evict_stage1_epoch.take().is_some();
            }
            if cleared {
                self.clear_evicted_gva(bgva);
            }
        }
        index_gva_pages(&mut self.gpage_to_tlases, gva, tlas.guest_bytes);
        self.latest_tlases.insert(gva, tlas);
    }

    fn remove_latest_tlas(&mut self, gva: u64) -> Option<Arc<HwTlas>> {
        let old = self.latest_tlases.remove(&gva)?;
        unindex_gva_pages(&mut self.gpage_to_tlases, gva, old.guest_bytes);
        for &bgva in &old.referenced_blas_gvas {
            let mut drop_key = false;
            if let Some(cnt) = self.live_tlas_blas_counts.get_mut(&bgva) {
                *cnt = cnt.saturating_sub(1);
                drop_key = *cnt == 0;
            }
            if drop_key {
                self.live_tlas_blas_counts.remove(&bgva);
                if let Some(entry) = self.blases.get_mut(&bgva) {
                    entry.last_used_epoch = entry.last_used_epoch.max(self.submit_epoch);
                }
            }
        }
        Some(old)
    }

    fn update_slab_stats(&mut self) {
        self.stats.as_slabs = self.transient_as_slabs.iter().filter(|s| s.is_some()).count()
            + self.compact_as_slabs.iter().filter(|s| s.is_some()).count()
            + self.dynamic_as_slabs.iter().filter(|s| s.is_some()).count();
        self.stats.leaf_slabs = self.leaf_slabs.iter().filter(|s| s.is_some()).count();
    }

    /// Free completely empty `DeviceSlab`s (`vkFreeMemory`) instead of retaining them forever.
    /// - `transient_as_slabs`: `keep_idle = 0` once compaction queues are empty so all empty
    ///   transient build slabs free immediately.
    /// - `compact_as_slabs`: `keep_idle = 0`.
    /// - `dynamic_as_slabs`: `keep_idle = 1` while any dynamic BLAS exists, `0` otherwise.
    /// - `leaf_slabs`: `keep_idle = 1` while any live BLAS exists, `0` otherwise.
    fn reclaim_empty_slabs(&mut self) {
        let transient_queues_empty = self.pending_compact_queue.is_empty()
            && self.ready_compactions.is_empty()
            && self.compact_pending_query.iter().all(Vec::is_empty);
        let keep_transient = usize::from(!transient_queues_empty);
        let has_dynamic = self
            .blases
            .values()
            .any(|e| e.blas.as_slab_tier == AsSlabTier::Dynamic || e.blas.allow_update);
        let keep_dynamic = usize::from(has_dynamic);
        let keep_leaf = usize::from(!self.blases.is_empty());
        let d = self.device.clone();
        let reclaim = |slabs: &mut Vec<Option<DeviceSlab>>, max_idle: usize| {
            let mut idle_kept = 0usize;
            for slot in slabs.iter_mut() {
                if slot.as_ref().is_some_and(DeviceSlab::is_empty) {
                    if idle_kept < max_idle {
                        idle_kept += 1;
                    } else if let Some(mut s) = slot.take() {
                        s.destroy(&d);
                    }
                }
            }
            while slabs.last().is_some_and(Option::is_none) {
                slabs.pop();
            }
        };
        reclaim(&mut self.transient_as_slabs, keep_transient);
        reclaim(&mut self.compact_as_slabs, 0);
        reclaim(&mut self.dynamic_as_slabs, keep_dynamic);
        reclaim(&mut self.leaf_slabs, keep_leaf);
        self.update_slab_stats();
    }

    fn destroy_blas(&mut self, b: HwBlas) {
        unsafe {
            self.as_fn.destroy_acceleration_structure(b.as_handle, None);
            if let Some((buf, mem, alloc_size)) = b.dedicated {
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
                self.dedicated_as_bytes = self.dedicated_as_bytes.saturating_sub(alloc_size);
            }
        }
        if let Some((idx, off, len)) = b.as_slab_alloc {
            let pool = self.slab_pool_mut(b.as_slab_tier);
            if let Some(Some(slab)) = pool.get_mut(idx) {
                slab.free(off, len);
            }
        }
        if let Ok(owned_lm) = Arc::try_unwrap(b.leaf_map)
            && let Some((idx, off, len)) = owned_lm.slab_alloc
            && let Some(Some(slab)) = self.leaf_slabs.get_mut(idx)
        {
            slab.free(off, len);
        }
    }

    /// Frame `slot` finished on the GPU: reset staging arenas, read back completed compaction
    /// size queries, drop per-slot pinned TLAS/BLAS refs, recycle retired TLAS buffers, reset
    /// descriptor slots, run Stage 2 idle BLAS eviction, destroy retired BLASes/scratch, and
    /// free empty `DeviceSlab`s.
    pub fn retire_slot(&mut self, slot: usize) {
        if let Some(&ep) = self.slot_epoch.get(slot) {
            self.completed_epoch = self.completed_epoch.max(ep);
        }
        self.slot_inited[slot] = false;
        if let Some(used) = self.refit_verts_used.get_mut(slot) {
            *used = false;
        }
        if let Some(chunks) = self.staging.get_mut(slot) {
            for c in chunks.iter_mut() {
                c.reset();
            }
            if chunks.len() > 1 {
                // Keep the LARGEST staging chunk (matching `textures.rs`) so big uploads don't
                // churn `vkAllocateMemory` every frame.
                chunks.sort_by_key(|c| std::cmp::Reverse(c.size));
                for mut c in chunks.drain(1..) {
                    c.destroy(&self.device);
                }
            }
        }
        // Harvest compacted-size queries recorded in this now-completed frame slot.
        // Every live transient static BLAS migrates to `compact_as_slabs` via `COMPACT`
        // (when `compacted_aligned < orig_bytes`) or `CLONE` (otherwise) so transient slabs
        // always drain completely to 0.
        let q_used = self.compact_query_used.get(slot).copied().unwrap_or(0) as usize;
        if let Some(u) = self.compact_query_used.get_mut(slot) {
            *u = 0;
        }
        let pending_q: Vec<PendingCompactQuery> = self
            .compact_pending_query
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        if !pending_q.is_empty() && q_used > 0 {
            let pool = self.compact_query_pools[slot];
            let mut raw = vec![[0u64; 2]; q_used];
            let ok = unsafe {
                self.device.get_query_pool_results(
                    pool,
                    0,
                    &mut raw,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
            }
            .is_ok();
            for q in pending_q {
                let live_gva = self.find_live_gva_for_blas(q.gva, &q.src_blas);
                if let Some(gva) = live_gva
                    && ok
                    && (q.query_idx as usize) < raw.len()
                {
                    let [compacted, avail] = raw[q.query_idx as usize];
                    if avail != 0 {
                        let compacted_aligned = compacted.max(256).next_multiple_of(256);
                        if compacted > 0 && compacted_aligned < q.orig_bytes {
                            self.ready_compactions.push_back(ReadyCompact {
                                gva,
                                src_blas: q.src_blas,
                                orig_bytes: q.orig_bytes,
                                dst_bytes: compacted_aligned,
                                mode: vk::CopyAccelerationStructureModeKHR::COMPACT,
                            });
                        } else {
                            self.ready_compactions.push_back(ReadyCompact {
                                gva,
                                src_blas: q.src_blas,
                                orig_bytes: q.orig_bytes,
                                dst_bytes: q.orig_bytes,
                                mode: vk::CopyAccelerationStructureModeKHR::CLONE,
                            });
                        }
                        continue;
                    }
                }
                self.release_blas_arc(q.src_blas, true);
            }
        } else {
            for q in pending_q {
                self.release_blas_arc(q.src_blas, true);
            }
        }
        let pinned_b: Vec<Arc<HwBlas>> = self
            .slot_pinned_blases
            .get_mut(slot)
            .map(|v| v.drain(..).collect())
            .unwrap_or_default();
        for arc in pinned_b {
            self.release_blas_arc(arc, true);
        }
        if let Some(pinned) = self.slot_pinned_tlases.get_mut(slot) {
            for arc in pinned.drain(..) {
                if let Ok(owned) = Arc::try_unwrap(arc) {
                    self.retired_tlases.push_back((self.completed_epoch, owned));
                }
            }
        }
        if let Some(next) = self.next_tlas_slot.get_mut(slot) {
            *next = 1;
        }
        // Reset descriptors 1..MAX_HW_TLAS_SLOTS of `rt_set0[slot]` back to `dummy_tlas`.
        if let Some(&set) = self.rt_set0.get(slot) {
            let dummies = [self.dummy_tlas.as_handle; (MAX_HW_TLAS_SLOTS - 1) as usize];
            write_as_descriptors(&self.device, set, 1, &dummies);
        }
        let done = self.completed_epoch;
        while self.retired_tlases.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, mut t)) = self.retired_tlases.pop_front() {
                // Any BLAS whose last reference was held by this finished TLAS is now safe to tear down.
                for b_arc in t.referenced_blases.drain(..) {
                    if let Ok(owned_b) = Arc::try_unwrap(b_arc) {
                        self.destroy_blas(owned_b);
                    }
                }
                unsafe { self.as_fn.destroy_acceleration_structure(t.as_handle, None) };
                if self.tlas_buf_pool.len() < TLAS_BUF_POOL_CAP {
                    self.tlas_buf_pool.push((t.buffer, t.memory, t.buf_size, t.alloc_size));
                } else {
                    unsafe {
                        self.device.destroy_buffer(t.buffer, None);
                        self.device.free_memory(t.memory, None);
                    }
                    self.tlas_vram_bytes = self.tlas_vram_bytes.saturating_sub(t.alloc_size);
                }
            }
        }
        while self.retired_blases.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, b)) = self.retired_blases.pop_front() {
                self.destroy_blas(b);
            }
        }
        self.run_stage2_idle_eviction();
        while self.retired_scratch.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, mut s)) = self.retired_scratch.pop_front() {
                s.destroy(&self.device);
            }
        }
        while self.retired_refit_verts.front().is_some_and(|(ep, _)| *ep <= done) {
            if let Some((_, mut s)) = self.retired_refit_verts.pop_front() {
                s.destroy(&self.device);
            }
        }
        self.reclaim_empty_slabs();
    }

    fn ensure_refit_verts(&mut self, vk: &VkContext, slot: usize, need_bytes: u64) -> Result<(vk::Buffer, u64)> {
        let need = need_bytes.max(4096).next_multiple_of(16);
        if let Some(s) = self.refit_verts[slot].as_ref()
            && s.size >= need
        {
            return Ok((s.buffer, s.bda));
        }
        let alloc_sz = (4 << 20).max(need.next_power_of_two());
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let s = DeviceSlab::new(vk, alloc_sz, usage, "hamlet.hw_rt.refit_verts")?;
        let ret = (s.buffer, s.bda);
        if let Some(old) = self.refit_verts[slot].replace(s) {
            self.retired_refit_verts.push_back((self.submit_epoch + 1, old));
        }
        self.refit_verts_used[slot] = false;
        Ok(ret)
    }

    /// Prepare per-job GPU vertex extraction slices inside `refit_verts[slot]` so `bvh_refit_leaves`
    /// can emit exact Frame N skinned triangles in exact `leaf_map` slot order alongside guest BVH4
    /// leaf refits.
    pub fn prepare_refit_vert_targets(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        slot: usize,
        jobs: &[BlasRefitJob],
    ) -> Result<HwRefitBatchPlan> {
        struct StagedRefit {
            job_idx: usize,
            src_gva: u64,
            dst_gva: u64,
            verts_off: u64,
            leaf_slots_bda: u64,
        }
        let mut bvh_targets: Vec<Option<HwRefitJobTarget>> = vec![None; jobs.len()];
        let mut staged: Vec<StagedRefit> = Vec::new();
        let mut fallback_copies: Vec<(u64, u64)> = Vec::new();
        let mut total_bytes = 0u64;

        for (ji, j) in jobs.iter().enumerate() {
            if !is_valid_blas_refit_job(j) {
                continue;
            }
            let Some(src_entry) = self.blases.get(&j.src_gva) else {
                self.stats.blas_gpu_update_skipped += 1;
                continue;
            };
            let src_blas = &src_entry.blas;
            if src_blas.leaf_map.leaf_slots_bda == 0 || src_blas.leaf_map.nleaf != j.nleaf {
                self.stats.blas_gpu_update_skipped += 1;
                if j.dst_gva != j.src_gva {
                    fallback_copies.push((j.dst_gva, j.src_gva));
                }
                continue;
            }
            let total_prims: u32 = src_blas.geom_prim_counts.iter().copied().sum();
            let slice_bytes = (total_prims as u64 * HW_TRI_STRIDE_BYTES).max(16).next_multiple_of(16);
            let verts_off = total_bytes;
            total_bytes = total_bytes.saturating_add(slice_bytes);
            staged.push(StagedRefit {
                job_idx: ji,
                src_gva: j.src_gva,
                dst_gva: j.dst_gva,
                verts_off,
                leaf_slots_bda: src_blas.leaf_map.leaf_slots_bda,
            });
        }
        for (dst_gva, src_gva) in fallback_copies {
            self.copy_blas(dst_gva, src_gva);
        }

        if staged.is_empty() {
            return Ok(HwRefitBatchPlan { bvh_targets, updates: Vec::new() });
        }

        let (vbuf, vbda) = self.ensure_refit_verts(vk, slot, total_bytes)?;
        let d = &vk.device;
        if self.refit_verts_used[slot] {
            // Guard against BOTH prior AS build reads (WAR) and prior compute BDA writes (WAW).
            let war_waw = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::CLEAR,
                )
                .src_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE
                        | vk::AccessFlags2::TRANSFER_WRITE,
                )
                .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&war_waw)) };
        }
        unsafe { d.cmd_fill_buffer(cmd, vbuf, 0, total_bytes.next_multiple_of(4), 0) };
        // Mark `refit_verts_used` immediately upon fill so any subsequent fill in the same frame
        // waits on both this fill and `bvh_refit_leaves` compute writes even if updates fail/skip.
        self.refit_verts_used[slot] = true;
        let fill_to_cs = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&fill_to_cs)) };

        let mut updates = Vec::with_capacity(staged.len());
        for s in staged {
            let hw_verts_bda = vbda + s.verts_off;
            bvh_targets[s.job_idx] = Some(HwRefitJobTarget {
                hw_verts_bda,
                hw_leaf_slots_bda: s.leaf_slots_bda,
            });
            updates.push(HwRefitUpdateEntry {
                src_gva: s.src_gva,
                dst_gva: s.dst_gva,
                hw_verts_bda,
            });
        }
        Ok(HwRefitBatchPlan { bvh_targets, updates })
    }

    /// Execute parallel batched hardware BLAS updates (`mode = UPDATE` for `ALLOW_UPDATE` BLASes,
    /// `mode = BUILD` fallback otherwise) directly from the GPU-extracted `refit_verts[slot]` buffer.
    pub fn record_refit_blas_updates(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        slot: usize,
        plan: &HwRefitBatchPlan,
    ) -> Result<()> {
        if plan.updates.is_empty() {
            return Ok(());
        }
        struct PreparedUpdate {
            dst_gva: u64,
            guest_bytes: u64,
            src_blas: Option<Arc<HwBlas>>,
            src_as_handle: vk::AccelerationStructureKHR,
            use_update_mode: bool,
            allow_update: bool,
            vk_geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
            ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
            build_flags: vk::BuildAccelerationStructureFlagsKHR,
            as_handle: vk::AccelerationStructureKHR,
            as_bda: u64,
            leaf_map: Arc<HwLeafMap>,
            geom_prim_counts: Vec<u32>,
            geom_opaque: Vec<bool>,
            as_slab_alloc: Option<(usize, u64, u64)>,
            dedicated: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
            scratch_off: u64,
        }

        let cleanup_prepared = |mgr: &mut Self, prepared: Vec<PreparedUpdate>| {
            for p in prepared {
                if let Some(sb) = p.src_blas {
                    mgr.release_blas_arc(sb, false);
                }
                mgr.destroy_blas(HwBlas {
                    as_handle: p.as_handle,
                    as_bda: p.as_bda,
                    leaf_map: p.leaf_map,
                    geom_prim_counts: p.geom_prim_counts,
                    geom_opaque: p.geom_opaque,
                    allow_update: p.allow_update,
                    as_slab_alloc: p.as_slab_alloc,
                    as_slab_tier: AsSlabTier::Dynamic,
                    dedicated: p.dedicated,
                });
            }
        };

        let d = &vk.device;
        // Make GPU-extracted (and zero-filled) `refit_verts` visible to AS builds.
        let cs_to_as = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
            )];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&cs_to_as)) };

        let flush_chunk = |mgr: &mut Self,
                           vk: &VkContext,
                           cmd: vk::CommandBuffer,
                           slot: usize,
                           chunk: &mut Vec<PreparedUpdate>,
                           chunk_scratch: &mut u64,
                           built_any: &mut bool|
         -> Result<()> {
            if chunk.is_empty() {
                return Ok(());
            }
            let d = &vk.device;
            let scratch_base = match mgr.ensure_scratch(vk, *chunk_scratch) {
                Ok(b) => b,
                Err(e) => {
                    let drained = std::mem::take(chunk);
                    *chunk_scratch = 0;
                    cleanup_prepared(mgr, drained);
                    return Err(e);
                }
            };
            if *built_any {
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )];
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
            }
            let build_infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = chunk
                .iter()
                .map(|p| {
                    let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(p.build_flags)
                        .mode(if p.use_update_mode {
                            vk::BuildAccelerationStructureModeKHR::UPDATE
                        } else {
                            vk::BuildAccelerationStructureModeKHR::BUILD
                        })
                        .dst_acceleration_structure(p.as_handle)
                        .geometries(&p.vk_geoms)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: scratch_base + p.scratch_off,
                        });
                    if p.use_update_mode {
                        info = info.src_acceleration_structure(p.src_as_handle);
                    }
                    info
                })
                .collect();
            let range_slices: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                chunk.iter().map(|p| p.ranges.as_slice()).collect();
            unsafe {
                mgr.as_fn.cmd_build_acceleration_structures(cmd, &build_infos, &range_slices);
            }
            *built_any = true;
            mgr.stats.blas_build_calls += 1;
            mgr.stats.blas_gpu_updates += chunk.len() as u64;

            for p in chunk.drain(..) {
                if p.use_update_mode
                    && let Some(src_blas) = p.src_blas
                {
                    // Pin `src_blas` for the entire frame so `src_as_handle` stays valid on the GPU
                    // even if `insert_blas` replaces `self.blases[dst_gva]` and another slot retires.
                    mgr.slot_pinned_blases[slot].push(src_blas);
                }
                mgr.insert_blas(
                    p.dst_gva,
                    Arc::new(HwBlas {
                        as_handle: p.as_handle,
                        as_bda: p.as_bda,
                        leaf_map: p.leaf_map,
                        geom_prim_counts: p.geom_prim_counts,
                        geom_opaque: p.geom_opaque,
                        allow_update: p.allow_update,
                        as_slab_alloc: p.as_slab_alloc,
                        as_slab_tier: AsSlabTier::Dynamic,
                        dedicated: p.dedicated,
                    }),
                    p.guest_bytes,
                );
                if let Some(rec) = mgr.slot_recorded_blases.get_mut(slot) {
                    rec.push(p.dst_gva);
                }
            }
            *chunk_scratch = 0;
            Ok(())
        };

        let align = self.scratch_align.max(16);
        let mut built_any = false;
        let mut chunk: Vec<PreparedUpdate> = Vec::with_capacity(plan.updates.len().min(64));
        let mut chunk_scratch = 0u64;

        let res: Result<()> = (|| {
            for u in &plan.updates {
                let Some((src_blas_arc, src_as_handle, allow_update, geom_prim_counts, geom_opaque, leaf_map, guest_bytes)) =
                    self.blases.get(&u.src_gva).map(|e| {
                        (
                            Arc::clone(&e.blas),
                            e.blas.as_handle,
                            e.blas.allow_update,
                            e.blas.geom_prim_counts.clone(),
                            e.blas.geom_opaque.clone(),
                            Arc::clone(&e.blas.leaf_map),
                            e.guest_bytes,
                        )
                    })
                else {
                    self.stats.blas_gpu_update_skipped += 1;
                    continue;
                };
                let mut cleared = false;
                if let Some(e) = self.blases.get_mut(&u.src_gva) {
                    e.last_used_epoch = self.submit_epoch.saturating_add(1);
                    cleared = e.evict_stage1_epoch.take().is_some();
                }
                if cleared {
                    self.clear_evicted_gva(u.src_gva);
                }
                let mut vk_geoms = Vec::with_capacity(geom_prim_counts.len());
                let mut ranges = Vec::with_capacity(geom_prim_counts.len());
                let mut prim_base = 0u64;
                for (gi, &prims) in geom_prim_counts.iter().enumerate() {
                    let vbda = u.hw_verts_bda + prim_base * HW_TRI_STRIDE_BYTES;
                    prim_base += prims as u64;
                    let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vk::Format::R32G32B32_SFLOAT)
                        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vbda })
                        .vertex_stride(12)
                        .max_vertex((prims * 3).saturating_sub(1))
                        .index_type(vk::IndexType::NONE_KHR);
                    let flags = if geom_opaque[gi] {
                        vk::GeometryFlagsKHR::OPAQUE
                    } else {
                        vk::GeometryFlagsKHR::empty()
                    };
                    vk_geoms.push(
                        vk::AccelerationStructureGeometryKHR::default()
                            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                            .flags(flags)
                            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri }),
                    );
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(prims));
                }

                let build_flags = if allow_update {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
                } else {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                };
                let size_query = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(build_flags)
                    .mode(if allow_update {
                        vk::BuildAccelerationStructureModeKHR::UPDATE
                    } else {
                        vk::BuildAccelerationStructureModeKHR::BUILD
                    })
                    .geometries(&vk_geoms);
                let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe {
                    self.as_fn.get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &size_query,
                        &geom_prim_counts,
                        &mut sizes,
                    );
                }
                let raw_scratch = if allow_update {
                    sizes.update_scratch_size
                } else {
                    sizes.build_scratch_size
                };
                let need_scratch = raw_scratch.max(256).next_multiple_of(align);
                if !chunk.is_empty() && chunk_scratch.saturating_add(need_scratch) > MAX_BATCH_SCRATCH_BYTES
                    && let Err(e) = flush_chunk(self, vk, cmd, slot, &mut chunk, &mut chunk_scratch, &mut built_any)
                {
                    self.release_blas_arc(src_blas_arc, false);
                    return Err(e);
                }

                let as_bytes = sizes.acceleration_structure_size.max(256);
                let (as_buf, as_off, as_slab_alloc, dedicated) =
                    match self.alloc_as_storage_tier(vk, AsSlabTier::Dynamic, as_bytes) {
                        Ok(hit) => hit,
                        Err(e) => {
                            self.release_blas_arc(src_blas_arc, false);
                            cleanup_prepared(self, chunk);
                            return Err(e);
                        }
                    };
                let as_handle = match unsafe {
                    self.as_fn.create_acceleration_structure(
                        &vk::AccelerationStructureCreateInfoKHR::default()
                            .buffer(as_buf)
                            .offset(as_off)
                            .size(as_bytes)
                            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                        None,
                    )
                } {
                    Ok(h) => h,
                    Err(e) => {
                        if let Some((idx, off, sz)) = as_slab_alloc
                            && let Some(Some(s)) = self.dynamic_as_slabs.get_mut(idx)
                        {
                            s.free(off, sz);
                        }
                        if let Some((buf, mem, alloc_sz)) = dedicated {
                            unsafe {
                                self.device.destroy_buffer(buf, None);
                                self.device.free_memory(mem, None);
                            }
                            self.dedicated_as_bytes = self.dedicated_as_bytes.saturating_sub(alloc_sz);
                        }
                        self.release_blas_arc(src_blas_arc, false);
                        cleanup_prepared(self, chunk);
                        return Err(e).context("vkCreateAccelerationStructureKHR (BLAS GPU update)");
                    }
                };
                let as_bda = unsafe {
                    self.as_fn.get_acceleration_structure_device_address(
                        &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(as_handle),
                    )
                };

                let src_blas_pin = if allow_update {
                    Some(src_blas_arc)
                } else {
                    self.release_blas_arc(src_blas_arc, false);
                    None
                };
                let scratch_off = chunk_scratch;
                chunk_scratch = chunk_scratch.saturating_add(need_scratch);
                chunk.push(PreparedUpdate {
                    dst_gva: u.dst_gva,
                    guest_bytes,
                    src_blas: src_blas_pin,
                    src_as_handle,
                    use_update_mode: allow_update,
                    allow_update,
                    vk_geoms,
                    ranges,
                    build_flags,
                    as_handle,
                    as_bda,
                    leaf_map,
                    geom_prim_counts,
                    geom_opaque,
                    as_slab_alloc,
                    dedicated,
                    scratch_off,
                });
            }
            flush_chunk(self, vk, cmd, slot, &mut chunk, &mut chunk_scratch, &mut built_any)
        })();

        // ALWAYS fence any already-recorded chunks even if a later chunk returned `Err`.
        if built_any {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                        | vk::AccessFlags2::SHADER_READ,
                )];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
        }
        res
    }

    fn alloc_staging(
        &mut self,
        vk: &VkContext,
        slot: usize,
        bytes: u64,
        align: u64,
    ) -> Result<(vk::Buffer, u64, *mut u8, u64)> {
        let chunks = &mut self.staging[slot];
        for c in chunks.iter_mut() {
            if let Some(hit) = c.alloc(bytes, align) {
                return Ok(hit);
            }
        }
        let chunk_sz = STAGING_CHUNK_BYTES.max(bytes.next_multiple_of(4096) + align);
        let mut c = StagingChunk::new(vk, chunk_sz, "hamlet.hw_rt.staging")?;
        let hit = c.alloc(bytes, align).context("fresh staging chunk alloc")?;
        chunks.push(c);
        Ok(hit)
    }

    fn ensure_scratch(&mut self, vk: &VkContext, need: u64) -> Result<u64> {
        let align = self.scratch_align.max(16);
        let need_aligned = need.max(256).next_multiple_of(align);
        if let Some(s) = self.scratch.as_mut() {
            let base = s.bda.next_multiple_of(align);
            let pad = base - s.bda;
            if pad.checked_add(need_aligned).is_some_and(|end| end <= s.size) {
                s.cursor = pad + need_aligned;
                return Ok(base);
            }
        }
        let new_sz = INITIAL_SCRATCH_BYTES.max((need_aligned + align).next_multiple_of(4 << 20));
        let mut s = DeviceSlab::new(vk, new_sz, vk::BufferUsageFlags::STORAGE_BUFFER, "hamlet.hw_rt.scratch")?;
        let base = s.bda.next_multiple_of(align);
        let pad = base - s.bda;
        s.cursor = pad + need_aligned;
        if let Some(old) = self.scratch.replace(s) {
            self.retired_scratch.push_back((self.submit_epoch + 1, old));
        }
        Ok(base)
    }

    fn alloc_tlas_buffer(
        &mut self,
        vk: &VkContext,
        need: u64,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, u64, u64, u64)> {
        let mut best: Option<(usize, u64)> = None;
        for (i, &(_, _, sz, _)) in self.tlas_buf_pool.iter().enumerate() {
            if sz >= need && best.is_none_or(|(_, bsz)| sz < bsz) {
                best = Some((i, sz));
            }
        }
        if let Some((idx, _)) = best {
            let (buf, mem, sz, alloc_size) = self.tlas_buf_pool.swap_remove(idx);
            let bda = unsafe {
                vk.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
            };
            self.stats.tlas_buf_reuses += 1;
            return Ok((buf, mem, sz, alloc_size, bda));
        }
        let alloc_sz = need.next_multiple_of(1 << 20).max(1 << 20);
        let d = &vk.device;
        let buf = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(alloc_sz)
                    .usage(
                        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                            | vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
        let mt = match vk.find_memory_type(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ) {
            Ok(mt) => mt,
            Err(e) => {
                unsafe { d.destroy_buffer(buf, None) };
                return Err(e);
            }
        };
        let mut aflags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = match unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mt)
                    .push_next(&mut aflags),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buf, None) };
                return Err(e.into());
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buf, mem, 0) } {
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            return Err(e.into());
        }
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        vk.set_object_name(buf, "hamlet.hw_rt.tlas_buf");
        self.tlas_vram_bytes = self.tlas_vram_bytes.saturating_add(reqs.size);
        Ok((buf, mem, alloc_sz, reqs.size, bda))
    }

    fn alloc_as_storage_from(
        slabs: &mut Vec<Option<DeviceSlab>>,
        vk: &VkContext,
        bytes: u64,
        slab_name: &str,
        ded_name: &str,
    ) -> Result<(
        vk::Buffer,
        u64,
        Option<(usize, u64, u64)>,
        Option<(vk::Buffer, vk::DeviceMemory, u64)>,
    )> {
        let align = 256u64;
        let alloc_bytes = bytes.max(align);
        if alloc_bytes > AS_SLAB_BYTES {
            let slab = DeviceSlab::new(
                vk,
                alloc_bytes.next_multiple_of(256),
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
                ded_name,
            )?;
            return Ok((slab.buffer, 0, None, Some((slab.buffer, slab.memory, slab.alloc_size))));
        }
        for (idx, slot) in slabs.iter_mut().enumerate() {
            if let Some(s) = slot.as_mut()
                && let Some((buf, off, _)) = s.alloc(alloc_bytes, align)
            {
                return Ok((buf, off, Some((idx, off, alloc_bytes)), None));
            }
        }
        let mut s = DeviceSlab::new(
            vk,
            AS_SLAB_BYTES,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            slab_name,
        )?;
        let (buf, off, _) = s.alloc(alloc_bytes, align).context("fresh as_slab alloc")?;
        let idx = if let Some(empty_idx) = slabs.iter().position(Option::is_none) {
            slabs[empty_idx] = Some(s);
            empty_idx
        } else {
            let i = slabs.len();
            slabs.push(Some(s));
            i
        };
        Ok((buf, off, Some((idx, off, alloc_bytes)), None))
    }

    fn alloc_as_storage_tier(
        &mut self,
        vk: &VkContext,
        tier: AsSlabTier,
        bytes: u64,
    ) -> Result<(
        vk::Buffer,
        u64,
        Option<(usize, u64, u64)>,
        Option<(vk::Buffer, vk::DeviceMemory, u64)>,
    )> {
        let (slab_name, ded_name) = match tier {
            AsSlabTier::Transient => ("hamlet.hw_rt.transient_as_slab", "hamlet.hw_rt.transient_as_ded"),
            AsSlabTier::Compact => ("hamlet.hw_rt.compact_as_slab", "hamlet.hw_rt.compact_as_ded"),
            AsSlabTier::Dynamic => ("hamlet.hw_rt.dynamic_as_slab", "hamlet.hw_rt.dynamic_as_ded"),
        };
        let pool = match tier {
            AsSlabTier::Transient => &mut self.transient_as_slabs,
            AsSlabTier::Compact => &mut self.compact_as_slabs,
            AsSlabTier::Dynamic => &mut self.dynamic_as_slabs,
        };
        let hit = Self::alloc_as_storage_from(pool, vk, bytes, slab_name, ded_name)?;
        if let Some((_, _, alloc_sz)) = hit.3 {
            self.dedicated_as_bytes = self.dedicated_as_bytes.saturating_add(alloc_sz);
        }
        self.update_slab_stats();
        Ok(hit)
    }

    fn alloc_leaf_storage(
        &mut self,
        vk: &VkContext,
        bytes: u64,
    ) -> Result<(vk::Buffer, u64, u64, (usize, u64, u64))> {
        let align = 16u64;
        let alloc_bytes = bytes.max(align);
        for (idx, slot) in self.leaf_slabs.iter_mut().enumerate() {
            if let Some(s) = slot.as_mut()
                && let Some((buf, off, bda)) = s.alloc(alloc_bytes, align)
            {
                return Ok((buf, off, bda, (idx, off, alloc_bytes)));
            }
        }
        let sz = LEAF_SLAB_BYTES.max(alloc_bytes.next_multiple_of(4096));
        let mut s = DeviceSlab::new(
            vk,
            sz,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            "hamlet.hw_rt.leaf_slab",
        )?;
        let (buf, off, bda) = s.alloc(alloc_bytes, align).context("fresh leaf_slab alloc")?;
        let idx = if let Some(empty_idx) = self.leaf_slabs.iter().position(Option::is_none) {
            self.leaf_slabs[empty_idx] = Some(s);
            empty_idx
        } else {
            let i = self.leaf_slabs.len();
            self.leaf_slabs.push(Some(s));
            i
        };
        self.update_slab_stats();
        Ok((buf, off, bda, (idx, off, alloc_bytes)))
    }

    /// Record `ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR` queries for recently built static BLASes
    /// into `compact_query_pools[slot]`. Callers must have already barriered the preceding BLAS
    /// builds (`ACCELERATION_STRUCTURE_WRITE_KHR -> ACCELERATION_STRUCTURE_READ_KHR`).
    fn record_pending_compact_queries(&mut self, cmd: vk::CommandBuffer, slot: usize) {
        if self.pending_compact_queue.is_empty() || !hw_rt_compact_enabled() {
            return;
        }
        let used = self.compact_query_used[slot];
        if used >= COMPACT_QUERY_CAP {
            return;
        }
        let max_batch = (COMPACT_QUERY_CAP - used) as usize;
        let mut handles: Vec<vk::AccelerationStructureKHR> = Vec::new();
        let mut entries: Vec<PendingCompactQuery> = Vec::new();
        while handles.len() < max_batch {
            let Some((gva, src_blas, orig_bytes)) = self.pending_compact_queue.pop_front() else {
                break;
            };
            let Some(live_gva) = self.find_live_gva_for_blas(gva, &src_blas) else {
                self.release_blas_arc(src_blas, false);
                continue;
            };
            let query_idx = used + handles.len() as u32;
            handles.push(src_blas.as_handle);
            entries.push(PendingCompactQuery { gva: live_gva, src_blas, orig_bytes, query_idx });
        }
        if handles.is_empty() {
            return;
        }
        let count = handles.len() as u32;
        let pool = self.compact_query_pools[slot];
        unsafe {
            self.device.cmd_reset_query_pool(cmd, pool, used, count);
            self.as_fn.cmd_write_acceleration_structures_properties(
                cmd,
                &handles,
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                pool,
                used,
            );
        }
        self.compact_query_used[slot] = used + count;
        self.compact_pending_query[slot].extend(entries);
    }

    /// Compact or clone up to [`MAX_COMPACTIONS_PER_FRAME`] (and [`MAX_COMPACT_BYTES_PER_FRAME`])
    /// static BLASes whose compacted sizes were read back in an earlier `retire_slot`, migrating
    /// them into `compact_as_slabs` and rewriting all `copy_blas` aliases so `transient_as_slabs`
    /// drain completely to 0.
    fn record_ready_compactions(&mut self, vk: &VkContext, cmd: vk::CommandBuffer, slot: usize) {
        if self.ready_compactions.is_empty() || !hw_rt_compact_enabled() {
            return;
        }
        let mut copied = 0usize;
        let mut bytes_copied = 0u64;
        while copied < MAX_COMPACTIONS_PER_FRAME {
            if let Some(front) = self.ready_compactions.front()
                && copied > 0
                && bytes_copied.saturating_add(front.dst_bytes) > MAX_COMPACT_BYTES_PER_FRAME
            {
                break;
            }
            let Some(item) = self.ready_compactions.pop_front() else {
                break;
            };
            // Find every live GVA (including `copy_blas` aliases) pointing at `item.src_blas`.
            // Fast path: when `Arc::strong_count == 2` (only `item.src_blas` + `self.blases[item.gva]`),
            // no `copy_blas` alias exists, avoiding an O(N) scan over all live BLASes.
            let mut aliased_gvas: Vec<u64> = Vec::new();
            let primary_matches = self
                .blases
                .get(&item.gva)
                .is_some_and(|cur| Arc::ptr_eq(&cur.blas, &item.src_blas));
            if primary_matches {
                aliased_gvas.push(item.gva);
            }
            if !primary_matches || Arc::strong_count(&item.src_blas) > 2 {
                for (&gva, entry) in &self.blases {
                    if gva != item.gva && Arc::ptr_eq(&entry.blas, &item.src_blas) {
                        aliased_gvas.push(gva);
                    }
                }
            }
            if aliased_gvas.is_empty() {
                self.release_blas_arc(item.src_blas, false);
                continue;
            }
            let (as_buf, as_off, as_slab_alloc, dedicated) =
                match self.alloc_as_storage_tier(vk, AsSlabTier::Compact, item.dst_bytes) {
                    Ok(hit) => hit,
                    Err(e) => {
                        eprintln!("[hamlet-vk] HwRt compact alloc failed ({} B): {e:#}", item.dst_bytes);
                        self.release_blas_arc(item.src_blas, false);
                        break;
                    }
                };
            let dst_handle = match unsafe {
                self.as_fn.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(as_buf)
                        .offset(as_off)
                        .size(item.dst_bytes)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            } {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("[hamlet-vk] HwRt compact vkCreateAccelerationStructureKHR failed: {e}");
                    if let Some((idx, off, sz)) = as_slab_alloc
                        && let Some(Some(s)) = self.compact_as_slabs.get_mut(idx)
                    {
                        s.free(off, sz);
                    }
                    if let Some((buf, mem, alloc_sz)) = dedicated {
                        unsafe {
                            self.device.destroy_buffer(buf, None);
                            self.device.free_memory(mem, None);
                        }
                        self.dedicated_as_bytes = self.dedicated_as_bytes.saturating_sub(alloc_sz);
                    }
                    self.release_blas_arc(item.src_blas, false);
                    break;
                }
            };
            let dst_bda = unsafe {
                self.as_fn.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(dst_handle),
                )
            };
            let copy_info = vk::CopyAccelerationStructureInfoKHR::default()
                .src(item.src_blas.as_handle)
                .dst(dst_handle)
                .mode(item.mode);
            unsafe {
                self.as_fn.cmd_copy_acceleration_structure(cmd, &copy_info);
            }
            let compacted = Arc::new(HwBlas {
                as_handle: dst_handle,
                as_bda: dst_bda,
                leaf_map: Arc::clone(&item.src_blas.leaf_map),
                geom_prim_counts: item.src_blas.geom_prim_counts.clone(),
                geom_opaque: item.src_blas.geom_opaque.clone(),
                allow_update: false,
                as_slab_alloc,
                as_slab_tier: AsSlabTier::Compact,
                dedicated,
            });
            // Swap `item.gva` and every `copy_blas` alias pointing at `item.src_blas`, recording
            // per-GVA OOM rollbacks so copied BLASes never pin uncompacted `transient_as_slabs`.
            for gva in aliased_gvas {
                if let Some(entry) = self.blases.get_mut(&gva) {
                    self.slot_compacted_rollbacks[slot].push((
                        gva,
                        Arc::clone(&item.src_blas),
                        entry.guest_bytes,
                    ));
                    entry.blas = Arc::clone(&compacted);
                }
            }
            // Pin both `src_blas` and `compacted` for the duration of `slot`'s GPU execution.
            self.slot_pinned_blases[slot].push(item.src_blas);
            self.slot_pinned_blases[slot].push(compacted);
            copied += 1;
            bytes_copied = bytes_copied.saturating_add(item.dst_bytes);
            self.stats.blas_compacted += 1;
            self.stats.compact_saved_bytes = self
                .stats
                .compact_saved_bytes
                .saturating_add(item.orig_bytes.saturating_sub(item.dst_bytes));
        }
        if copied > 0 {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                        | vk::AccessFlags2::SHADER_READ,
                )];
            unsafe {
                vk.device
                    .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            }
        }
    }

    fn insert_blas(&mut self, gva: u64, blas: Arc<HwBlas>, guest_bytes: u64) {
        let gb = if guest_bytes > 0 { guest_bytes } else { DEFAULT_GUEST_AS_BYTES };
        self.clear_evicted_gva(gva);
        if let Some(old) = self.remove_blas(gva) {
            self.stats.blas_rebuilds += 1;
            self.release_blas_arc(old.blas, false);
        }
        index_gva_pages(&mut self.gpage_to_blases, gva, gb);
        self.blases.insert(
            gva,
            BlasEntry {
                blas,
                guest_bytes: gb,
                last_used_epoch: self.submit_epoch.saturating_add(1),
                evict_stage1_epoch: None,
            },
        );
    }

    /// Share an existing hardware BLAS from `src_gva` to `dst_gva` (`CopyRaytracingAccelerationStructure`).
    pub fn copy_blas(&mut self, dst_gva: u64, src_gva: u64) {
        let src_info = self.blases.get(&src_gva).map(|e| (Arc::clone(&e.blas), e.guest_bytes));
        if let Some((src_blas, guest_bytes)) = src_info {
            let mut cleared = false;
            if let Some(e) = self.blases.get_mut(&src_gva) {
                e.last_used_epoch = self.submit_epoch.saturating_add(1);
                cleared = e.evict_stage1_epoch.take().is_some();
            }
            if cleared {
                self.clear_evicted_gva(src_gva);
            }
            self.insert_blas(dst_gva, src_blas, guest_bytes);
            self.stats.blas_copies += 1;
        }
    }

    /// Record hardware BLAS builds + `leaf_map` uploads into `cmd` for `slot`.
    ///
    /// Builds execute in parallel within a single `vkCmdBuildAccelerationStructuresKHR` call by
    /// sub-allocating disjoint `scratch_align`-aligned slices from the scratch slab (flushing into
    /// another chunk only if a huge burst exceeds `MAX_BATCH_SCRATCH_BYTES`).
    pub fn record_build_blas_batch(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        slot: usize,
        jobs: &[impl std::borrow::Borrow<HwBlasBuildJob>],
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        struct PreparedBlas {
            dst_gva: u64,
            guest_bytes: u64,
            vk_geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
            ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
            geom_prim_counts: Vec<u32>,
            geom_opaque: Vec<bool>,
            allow_update: bool,
            queue_compact: bool,
            as_slab_tier: AsSlabTier,
            build_flags: vk::BuildAccelerationStructureFlagsKHR,
            as_handle: vk::AccelerationStructureKHR,
            as_bda: u64,
            as_bytes: u64,
            leaf_map_bda: u64,
            leaf_slots_bda: u64,
            nleaf: u32,
            as_slab_alloc: Option<(usize, u64, u64)>,
            leaf_slab_alloc: (usize, u64, u64),
            dedicated: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
            leaf_copy: (vk::Buffer, u64, vk::Buffer, u64, u64),
            scratch_off: u64,
        }

        let cleanup_prepared = |mgr: &mut Self, prepared: Vec<PreparedBlas>| {
            for p in prepared {
                mgr.destroy_blas(HwBlas {
                    as_handle: p.as_handle,
                    as_bda: p.as_bda,
                    leaf_map: Arc::new(HwLeafMap {
                        bda: p.leaf_map_bda,
                        leaf_slots_bda: p.leaf_slots_bda,
                        nleaf: p.nleaf,
                        slab_alloc: Some(p.leaf_slab_alloc),
                    }),
                    geom_prim_counts: p.geom_prim_counts,
                    geom_opaque: p.geom_opaque,
                    allow_update: p.allow_update,
                    as_slab_alloc: p.as_slab_alloc,
                    as_slab_tier: p.as_slab_tier,
                    dedicated: p.dedicated,
                });
            }
        };

        let flush_chunk = |mgr: &mut Self,
                           vk: &VkContext,
                           cmd: vk::CommandBuffer,
                           slot: usize,
                           chunk: &mut Vec<PreparedBlas>,
                           chunk_scratch: &mut u64,
                           built_any: &mut bool|
         -> Result<()> {
            if chunk.is_empty() {
                return Ok(());
            }
            let d = &vk.device;
            let scratch_base = match mgr.ensure_scratch(vk, *chunk_scratch) {
                Ok(b) => b,
                Err(e) => {
                    let drained = std::mem::take(chunk);
                    *chunk_scratch = 0;
                    cleanup_prepared(mgr, drained);
                    return Err(e);
                }
            };
            // Barrier between previous chunk's scratch writes and this chunk's scratch reuse.
            if *built_any {
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )];
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
            }
            for p in chunk.iter() {
                let (src_buf, src_off, dst_buf, dst_off, bytes) = p.leaf_copy;
                unsafe {
                    d.cmd_copy_buffer(
                        cmd,
                        src_buf,
                        dst_buf,
                        &[vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size: bytes }],
                    );
                }
            }
            let build_infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = chunk
                .iter()
                .map(|p| {
                    vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(p.build_flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(p.as_handle)
                        .geometries(&p.vk_geoms)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: scratch_base + p.scratch_off,
                        })
                })
                .collect();
            let range_slices: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                chunk.iter().map(|p| p.ranges.as_slice()).collect();
            unsafe {
                mgr.as_fn.cmd_build_acceleration_structures(cmd, &build_infos, &range_slices);
            }
            *built_any = true;
            mgr.stats.blas_build_calls += 1;
            mgr.stats.blas_builds += chunk.len() as u64;

            for p in chunk.drain(..) {
                let blas_arc = Arc::new(HwBlas {
                    as_handle: p.as_handle,
                    as_bda: p.as_bda,
                    leaf_map: Arc::new(HwLeafMap {
                        bda: p.leaf_map_bda,
                        leaf_slots_bda: p.leaf_slots_bda,
                        nleaf: p.nleaf,
                        slab_alloc: Some(p.leaf_slab_alloc),
                    }),
                    geom_prim_counts: p.geom_prim_counts,
                    geom_opaque: p.geom_opaque,
                    allow_update: p.allow_update,
                    as_slab_alloc: p.as_slab_alloc,
                    as_slab_tier: p.as_slab_tier,
                    dedicated: p.dedicated,
                });
                if p.queue_compact {
                    mgr.pending_compact_queue
                        .push_back((p.dst_gva, Arc::clone(&blas_arc), p.as_bytes));
                }
                mgr.insert_blas(p.dst_gva, blas_arc, p.guest_bytes);
                if let Some(rec) = mgr.slot_recorded_blases.get_mut(slot) {
                    rec.push(p.dst_gva);
                }
            }
            *chunk_scratch = 0;
            Ok(())
        };

        let d = &vk.device;
        let align = self.scratch_align.max(16);
        let mut built_any = false;
        let mut chunk: Vec<PreparedBlas> = Vec::with_capacity(jobs.len().min(64));
        let mut chunk_scratch = 0u64;

        let res: Result<()> = (|| {
            for job in jobs {
                let job: &HwBlasBuildJob = job.borrow();
                if job.dst_gva == 0 || job.geoms.is_empty() {
                    continue;
                }
                // 1. Stage flat float3 vertices for every geometry and query AS + scratch sizes first.
                let mut vk_geoms = Vec::with_capacity(job.geoms.len());
                let mut prim_counts = Vec::with_capacity(job.geoms.len());
                let mut ranges = Vec::with_capacity(job.geoms.len());
                for g in &job.geoms {
                    let prims = (g.vertices.len() / 3) as u32;
                    let vbytes = (prims as u64 * HW_TRI_STRIDE_BYTES).max(16);
                    let (_, _, vptr, vbda) = match self.alloc_staging(vk, slot, vbytes, 16) {
                        Ok(hit) => hit,
                        Err(e) => {
                            cleanup_prepared(self, chunk);
                            return Err(e);
                        }
                    };
                    if prims > 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                g.vertices.as_ptr().cast::<u8>(),
                                vptr,
                                prims as usize * HW_TRI_STRIDE_BYTES as usize,
                            );
                        }
                    } else {
                        unsafe { std::ptr::write_bytes(vptr, 0, 16) };
                    }
                    let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vk::Format::R32G32B32_SFLOAT)
                        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vbda })
                        .vertex_stride(12)
                        .max_vertex((prims * 3).saturating_sub(1))
                        .index_type(vk::IndexType::NONE_KHR);
                    let flags = if g.opaque {
                        vk::GeometryFlagsKHR::OPAQUE
                    } else {
                        vk::GeometryFlagsKHR::empty()
                    };
                    vk_geoms.push(
                        vk::AccelerationStructureGeometryKHR::default()
                            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                            .flags(flags)
                            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri }),
                    );
                    prim_counts.push(prims);
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(prims));
                }

                let build_flags = if job.allow_update {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
                } else if hw_rt_compact_enabled() {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
                } else {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                };
                let size_query_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(build_flags)
                    .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                    .geometries(&vk_geoms);
                let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe {
                    self.as_fn.get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &size_query_info,
                        &prim_counts,
                        &mut sizes,
                    );
                }
                let need_scratch = sizes.build_scratch_size.max(256).next_multiple_of(align);
                if !chunk.is_empty() && chunk_scratch.saturating_add(need_scratch) > MAX_BATCH_SCRATCH_BYTES {
                    flush_chunk(self, vk, cmd, slot, &mut chunk, &mut chunk_scratch, &mut built_any)?;
                }

                // 2. Stage `leaf_map` (+ optional 8-byte-aligned `leaf_slots` inverse map) in ONE
                // `leaf_slabs` allocation so refits update exact leaf-order HW triangle slots.
                let map_bytes = (job.leaf_map.len().max(1) * 4) as u64;
                let slots_off = map_bytes.next_multiple_of(8);
                let slots_bytes = (job.leaf_slots.len() * 8) as u64;
                let leaf_bytes = if slots_bytes > 0 { slots_off + slots_bytes } else { map_bytes };
                let (l_src_buf, l_src_off, l_src_ptr, _) = match self.alloc_staging(vk, slot, leaf_bytes, 16) {
                    Ok(hit) => hit,
                    Err(e) => {
                        cleanup_prepared(self, chunk);
                        return Err(e);
                    }
                };
                if job.leaf_map.is_empty() {
                    unsafe { std::ptr::write_bytes(l_src_ptr, 0, 4) };
                } else {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            job.leaf_map.as_ptr().cast::<u8>(),
                            l_src_ptr,
                            job.leaf_map.len() * 4,
                        );
                    }
                }
                if slots_bytes > 0 {
                    if slots_off > map_bytes {
                        unsafe {
                            std::ptr::write_bytes(
                                l_src_ptr.add(map_bytes as usize),
                                0,
                                (slots_off - map_bytes) as usize,
                            );
                        }
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            job.leaf_slots.as_ptr().cast::<u8>(),
                            l_src_ptr.add(slots_off as usize),
                            slots_bytes as usize,
                        );
                    }
                }
                let (l_dst_buf, l_dst_off, leaf_map_bda, leaf_slab_alloc) =
                    match self.alloc_leaf_storage(vk, leaf_bytes) {
                        Ok(hit) => hit,
                        Err(e) => {
                            cleanup_prepared(self, chunk);
                            return Err(e);
                        }
                    };
                let leaf_slots_bda = if slots_bytes > 0 { leaf_map_bda + slots_off } else { 0 };

                let as_bytes = sizes.acceleration_structure_size.max(256);
                let queue_compact =
                    !job.allow_update && hw_rt_compact_enabled() && as_bytes >= MIN_COMPACT_ORIG_BYTES;
                let as_slab_tier = if job.allow_update {
                    AsSlabTier::Dynamic
                } else if queue_compact {
                    AsSlabTier::Transient
                } else {
                    AsSlabTier::Compact
                };
                let (as_buf, as_off, as_slab_alloc, dedicated) =
                    match self.alloc_as_storage_tier(vk, as_slab_tier, as_bytes) {
                        Ok(hit) => hit,
                        Err(e) => {
                            if let Some(Some(s)) = self.leaf_slabs.get_mut(leaf_slab_alloc.0) {
                                s.free(leaf_slab_alloc.1, leaf_slab_alloc.2);
                            }
                            cleanup_prepared(self, chunk);
                            return Err(e);
                        }
                    };
                let as_handle = match unsafe {
                    self.as_fn.create_acceleration_structure(
                        &vk::AccelerationStructureCreateInfoKHR::default()
                            .buffer(as_buf)
                            .offset(as_off)
                            .size(as_bytes)
                            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                        None,
                    )
                } {
                    Ok(h) => h,
                    Err(e) => {
                        if let Some((idx, off, sz)) = as_slab_alloc
                            && let Some(Some(s)) = self.slab_pool_mut(as_slab_tier).get_mut(idx)
                        {
                            s.free(off, sz);
                        }
                        if let Some((buf, mem, alloc_sz)) = dedicated {
                            unsafe {
                                self.device.destroy_buffer(buf, None);
                                self.device.free_memory(mem, None);
                            }
                            self.dedicated_as_bytes = self.dedicated_as_bytes.saturating_sub(alloc_sz);
                        }
                        if let Some(Some(s)) = self.leaf_slabs.get_mut(leaf_slab_alloc.0) {
                            s.free(leaf_slab_alloc.1, leaf_slab_alloc.2);
                        }
                        cleanup_prepared(self, chunk);
                        return Err(e).context("vkCreateAccelerationStructureKHR (BLAS)");
                    }
                };
                let as_bda = unsafe {
                    self.as_fn.get_acceleration_structure_device_address(
                        &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(as_handle),
                    )
                };

                let scratch_off = chunk_scratch;
                chunk_scratch = chunk_scratch.saturating_add(need_scratch);
                let geom_opaque: Vec<bool> = job.geoms.iter().map(|g| g.opaque).collect();
                let guest_bytes = if job.guest_bytes > 0 {
                    job.guest_bytes
                } else {
                    DEFAULT_GUEST_AS_BYTES
                };
                chunk.push(PreparedBlas {
                    dst_gva: job.dst_gva,
                    guest_bytes,
                    vk_geoms,
                    ranges,
                    geom_prim_counts: prim_counts,
                    geom_opaque,
                    allow_update: job.allow_update,
                    queue_compact,
                    as_slab_tier,
                    build_flags,
                    as_handle,
                    as_bda,
                    as_bytes,
                    leaf_map_bda,
                    leaf_slots_bda,
                    nleaf: job.leaf_slots.len() as u32,
                    as_slab_alloc,
                    leaf_slab_alloc,
                    dedicated,
                    leaf_copy: (l_src_buf, l_src_off, l_dst_buf, l_dst_off, leaf_bytes),
                    scratch_off,
                });
            }
            flush_chunk(self, vk, cmd, slot, &mut chunk, &mut chunk_scratch, &mut built_any)
        })();

        // ALWAYS fence any already-recorded chunks even if a later chunk returned `Err`.
        if built_any {
            // Make built BLASes and uploaded leaf_maps visible to subsequent TLAS builds & shaders.
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags2::COPY,
                )
                .src_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR | vk::AccessFlags2::TRANSFER_WRITE,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                        | vk::AccessFlags2::SHADER_READ,
                )];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
            self.record_pending_compact_queries(cmd, slot);
        }
        self.record_ready_compactions(vk, cmd, slot);
        res
    }

    /// Record a hardware TLAS build into `cmd` for `slot`, update `rt_set0[slot]` at a fresh
    /// descriptor slot, and update `HwTlasTable` inline via `vkCmdUpdateBuffer`.
    pub fn record_build_tlas(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        slot: usize,
        job: &HwTlasBuildJob,
    ) -> Result<()> {
        if job.dst_gva == 0 {
            return Ok(());
        }
        self.ensure_slot_inited(cmd, slot);
        self.record_ready_compactions(vk, cmd, slot);
        self.record_pending_compact_queries(cmd, slot);
        let tlas_slot = self.next_tlas_slot[slot];
        if tlas_slot >= MAX_HW_TLAS_SLOTS {
            if !self.warned_tlas_slots_full {
                self.warned_tlas_slots_full = true;
                eprintln!(
                    "[hamlet-vk] HW RT warning: TLAS build exceeded MAX_HW_TLAS_SLOTS ({MAX_HW_TLAS_SLOTS}) in frame slot {slot}"
                );
            }
            return Ok(());
        }
        if !self.has_tlas_table_slot(slot, job.dst_gva) {
            if !self.warned_tlas_table_full {
                self.warned_tlas_table_full = true;
                eprintln!(
                    "[hamlet-vk] HW RT warning: HwTlasTable ({HW_TLAS_TABLE_CAP} entries) full; skipping TLAS build"
                );
            }
            return Ok(());
        }
        let ninst = job.instances.len();
        let inst_bytes = (ninst.max(1) * size_of::<vk::AccelerationStructureInstanceKHR>()) as u64;
        let (_, _, inst_ptr, inst_bda) = self.alloc_staging(vk, slot, inst_bytes, 16)?;
        let meta_bytes = (ninst.max(1) * 8) as u64;
        let (m_src_buf, m_src_off, m_src_ptr, _) = self.alloc_staging(vk, slot, meta_bytes, 16)?;

        let vk_insts = unsafe {
            std::slice::from_raw_parts_mut(
                inst_ptr.cast::<vk::AccelerationStructureInstanceKHR>(),
                ninst.max(1),
            )
        };
        let meta_u64 = unsafe { std::slice::from_raw_parts_mut(m_src_ptr.cast::<u64>(), ninst.max(1)) };
        let mut referenced_blases: Vec<Arc<HwBlas>> = Vec::with_capacity(ninst.min(1024));
        let mut referenced_blas_gvas: Vec<u64> = Vec::with_capacity(ninst.min(1024));
        if ninst == 0 {
            vk_insts[0] = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: [0.0; 12] },
                instance_custom_index_and_mask: vk::Packed24_8::new(0, 0),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: 0 },
            };
            meta_u64[0] = 0;
        }
        for (i, inst) in job.instances.iter().enumerate() {
            let (as_bda, leaf_bda) = match self.blases.get(&inst.blas_guest_va) {
                Some(entry) => {
                    self.stats.tlas_instances_resolved += 1;
                    referenced_blases.push(Arc::clone(&entry.blas));
                    referenced_blas_gvas.push(inst.blas_guest_va);
                    (entry.blas.as_bda, entry.blas.leaf_map.bda)
                }
                None => {
                    self.stats.tlas_instances_missing_blas += 1;
                    (0, 0)
                }
            };
            let mask = if as_bda != 0 { (inst.id_and_mask >> 24) as u8 } else { 0 };
            let custom_id = inst.id_and_mask & 0x00FF_FFFF;
            let sbt_off = inst.contrib_and_flags & 0x00FF_FFFF;
            let flags = (inst.contrib_and_flags >> 24) as u8;
            vk_insts[i] = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: inst.transform },
                instance_custom_index_and_mask: vk::Packed24_8::new(custom_id, mask),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(sbt_off, flags),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: as_bda },
            };
            meta_u64[i] = leaf_bda;
        }
        referenced_blas_gvas.sort_unstable();
        referenced_blas_gvas.dedup();

        let geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: inst_bda }),
            })];
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geom);
        let prim_counts = [ninst as u32];
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.as_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut sizes,
            );
        }
        let as_bytes = sizes.acceleration_structure_size.max(256).next_multiple_of(256);
        let meta_off = as_bytes;
        let total_bytes = meta_off + meta_bytes;
        let (buf, mem, buf_size, alloc_size, buf_bda) = self.alloc_tlas_buffer(vk, total_bytes)?;
        let blas_meta_bda = buf_bda + meta_off;

        let as_handle = match unsafe {
            self.as_fn.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(buf)
                    .offset(0)
                    .size(as_bytes)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        } {
            Ok(h) => h,
            Err(e) => {
                if self.tlas_buf_pool.len() < TLAS_BUF_POOL_CAP {
                    self.tlas_buf_pool.push((buf, mem, buf_size, alloc_size));
                } else {
                    unsafe {
                        self.device.destroy_buffer(buf, None);
                        self.device.free_memory(mem, None);
                    }
                    self.tlas_vram_bytes = self.tlas_vram_bytes.saturating_sub(alloc_size);
                }
                return Err(e.into());
            }
        };
        let scratch_bda = match self.ensure_scratch(vk, sizes.build_scratch_size) {
            Ok(b) => b,
            Err(e) => {
                unsafe { self.as_fn.destroy_acceleration_structure(as_handle, None) };
                if self.tlas_buf_pool.len() < TLAS_BUF_POOL_CAP {
                    self.tlas_buf_pool.push((buf, mem, buf_size, alloc_size));
                } else {
                    unsafe {
                        self.device.destroy_buffer(buf, None);
                        self.device.free_memory(mem, None);
                    }
                    self.tlas_vram_bytes = self.tlas_vram_bytes.saturating_sub(alloc_size);
                }
                return Err(e);
            }
        };

        // Copy `blas_meta` array into the tail of this TLAS's pooled DEVICE_LOCAL buffer (zero slab leak).
        unsafe {
            vk.device.cmd_copy_buffer(
                cmd,
                m_src_buf,
                buf,
                &[vk::BufferCopy { src_offset: m_src_off, dst_offset: meta_off, size: meta_bytes }],
            );
        }

        // Write `as_handle` into `rt_set0[slot]` at `tlas_slot`.
        write_as_descriptors(&self.device, self.rt_set0[slot], tlas_slot, &[as_handle]);

        let b_info = build_info
            .dst_acceleration_structure(as_handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_bda });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(ninst as u32)];
        let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
        unsafe { self.as_fn.cmd_build_acceleration_structures(cmd, &[b_info], &ranges) };

        // Update `HwTlasTable` inline via `vkCmdUpdateBuffer` (keyed by open-addressed hash of `dst_gva`).
        let entry = HwTlasTableEntry {
            guest_tlas_va: job.dst_gva,
            blas_meta_bda,
            tlas_leaf_off: job.leaf_off,
            tlas_slot,
            ninst: ninst as u32,
            _pad: 0,
        };
        let Some(table_idx) = self.upsert_tlas_table_entry(slot, entry) else {
            unreachable!("has_tlas_table_slot verified room before TLAS build");
        };
        let tbuf = self.tlas_table_bufs[slot];
        let pre_upd = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(tbuf)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let d = &self.device;
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre_upd));
            let bytes = std::slice::from_raw_parts(
                (&entry as *const HwTlasTableEntry).cast::<u8>(),
                size_of::<HwTlasTableEntry>(),
            );
            d.cmd_update_buffer(
                cmd,
                tbuf,
                (table_idx * size_of::<HwTlasTableEntry>()) as u64,
                bytes,
            );
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::ALL_TRANSFER,
                )
                .src_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR | vk::AccessFlags2::TRANSFER_WRITE,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                        | vk::AccessFlags2::SHADER_READ,
                )];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
        }

        let tlas_guest_bytes = if job.guest_bytes > 0 {
            job.guest_bytes
        } else {
            DEFAULT_GUEST_AS_BYTES
        };
        let arc = Arc::new(HwTlas {
            as_handle,
            buffer: buf,
            memory: mem,
            buf_size,
            alloc_size,
            blas_meta_bda,
            leaf_off: job.leaf_off,
            ninst: ninst as u32,
            guest_bytes: tlas_guest_bytes,
            referenced_blases,
            referenced_blas_gvas,
        });
        self.insert_latest_tlas(job.dst_gva, Arc::clone(&arc));
        self.slot_pinned_tlases[slot].push(arc);
        if let Some(rec) = self.slot_recorded_tlases.get_mut(slot) {
            rec.push(job.dst_gva);
        }
        self.next_tlas_slot[slot] = tlas_slot + 1;
        self.stats.tlas_builds += 1;
        Ok(())
    }

    fn has_tlas_table_slot(&self, slot: usize, guest_tlas_va: u64) -> bool {
        let tbl = &self.tlas_table_cpu[slot];
        let mask = HW_TLAS_TABLE_CAP - 1;
        let mut idx = (((guest_tlas_va >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize & mask;
        for _ in 0..HW_TLAS_TABLE_CAP {
            let cur = tbl[idx].guest_tlas_va;
            if cur == 0 || cur == guest_tlas_va {
                return true;
            }
            idx = (idx + 1) & mask;
        }
        false
    }

    fn upsert_tlas_table_entry(&mut self, slot: usize, entry: HwTlasTableEntry) -> Option<usize> {
        let tbl = &mut self.tlas_table_cpu[slot];
        let mask = HW_TLAS_TABLE_CAP - 1;
        let mut idx = (((entry.guest_tlas_va >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize & mask;
        for _ in 0..HW_TLAS_TABLE_CAP {
            let cur = tbl[idx].guest_tlas_va;
            if cur == 0 || cur == entry.guest_tlas_va {
                tbl[idx] = entry;
                return Some(idx);
            }
            idx = (idx + 1) & mask;
        }
        None
    }
}

impl Drop for HwRtManager {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            // Tear down all TLASes FIRST so their `referenced_blases` arcs drop before BLAS cleanup.
            let mut blas_garbage: Vec<HwBlas> = Vec::new();
            let mut drain_tlas = |mut t: HwTlas| {
                for b_arc in t.referenced_blases.drain(..) {
                    if let Ok(owned_b) = Arc::try_unwrap(b_arc) {
                        blas_garbage.push(owned_b);
                    }
                }
                t.destroy_handle_and_buffer(&self.device, &self.as_fn);
            };
            for list in &mut self.slot_pinned_tlases {
                for arc in list.drain(..) {
                    if let Ok(t) = Arc::try_unwrap(arc) {
                        drain_tlas(t);
                    }
                }
            }
            for (_, arc) in self.latest_tlases.drain() {
                if let Ok(t) = Arc::try_unwrap(arc) {
                    drain_tlas(t);
                }
            }
            for (_, t) in self.retired_tlases.drain(..) {
                drain_tlas(t);
            }
            self.dummy_tlas.destroy_handle_and_buffer(&self.device, &self.as_fn);

            for (_, b, _) in self.pending_compact_queue.drain(..) {
                if let Ok(owned) = Arc::try_unwrap(b) {
                    blas_garbage.push(owned);
                }
            }
            for list in &mut self.compact_pending_query {
                for q in list.drain(..) {
                    if let Ok(owned) = Arc::try_unwrap(q.src_blas) {
                        blas_garbage.push(owned);
                    }
                }
            }
            for r in self.ready_compactions.drain(..) {
                if let Ok(owned) = Arc::try_unwrap(r.src_blas) {
                    blas_garbage.push(owned);
                }
            }
            for list in &mut self.slot_compacted_rollbacks {
                for (_, b, _) in list.drain(..) {
                    if let Ok(owned) = Arc::try_unwrap(b) {
                        blas_garbage.push(owned);
                    }
                }
            }
            for list in &mut self.slot_pinned_blases {
                for b in list.drain(..) {
                    if let Ok(owned) = Arc::try_unwrap(b) {
                        blas_garbage.push(owned);
                    }
                }
            }
            for (_, entry) in self.blases.drain() {
                if let Ok(owned) = Arc::try_unwrap(entry.blas) {
                    blas_garbage.push(owned);
                }
            }
            for (_, b) in self.retired_blases.drain(..) {
                blas_garbage.push(b);
            }
            for b in blas_garbage {
                self.as_fn.destroy_acceleration_structure(b.as_handle, None);
                if let Some((buf, mem, _)) = b.dedicated {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            for (buf, mem, _, _) in self.tlas_buf_pool.drain(..) {
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
            }

            for &buf in &self.tlas_table_bufs {
                self.device.destroy_buffer(buf, None);
            }
            for &mem in &self.tlas_table_mems {
                self.device.free_memory(mem, None);
            }

            if let Some(mut s) = self.scratch.take() {
                s.destroy(&self.device);
            }
            for (_, mut s) in self.retired_scratch.drain(..) {
                s.destroy(&self.device);
            }
            for rv in &mut self.refit_verts {
                if let Some(mut s) = rv.take() {
                    s.destroy(&self.device);
                }
            }
            for (_, mut s) in self.retired_refit_verts.drain(..) {
                s.destroy(&self.device);
            }
            for s in self.transient_as_slabs.iter_mut().flatten() {
                s.destroy(&self.device);
            }
            for s in self.compact_as_slabs.iter_mut().flatten() {
                s.destroy(&self.device);
            }
            for s in self.dynamic_as_slabs.iter_mut().flatten() {
                s.destroy(&self.device);
            }
            for s in self.leaf_slabs.iter_mut().flatten() {
                s.destroy(&self.device);
            }
            for qp in self.compact_query_pools.drain(..) {
                self.device.destroy_query_pool(qp, None);
            }
            for chunks in &mut self.staging {
                for c in chunks {
                    c.destroy(&self.device);
                }
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_pipeline_layout(self.rt_compiled_layout, None);
            self.device.destroy_descriptor_set_layout(self.rt_set0_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BindlessResources, VkConfig, VkContext};

    #[test]
    fn hw_rt_blas_tlas_build_and_copy_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        let blas_job = HwBlasBuildJob {
            dst_gva: 0x1000_0000,
            guest_bytes: 4096,
            geoms: vec![
                HwBlasGeom {
                    vertices: vec![[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]],
                    opaque: true,
                },
                HwBlasGeom {
                    vertices: vec![[-1.0, -1.0, 4.0], [1.0, -1.0, 4.0], [-1.0, 1.0, 4.0]],
                    opaque: false,
                },
            ],
            // num_geoms=2, geom_off=[3, 4], leaf_ptrs=[0x40|0, 0x48|1]
            leaf_map: vec![2, 3, 4, 0x40, 0x49],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x2000_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 42,
                    contrib_and_flags: 0,
                    blas_guest_va: 0x1000_0000,
                },
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 43,
                    contrib_and_flags: 0,
                    blas_guest_va: 0x1000_1000,
                },
            ],
        };

        let mut tlas_job2 = tlas_job.clone();
        tlas_job2.dst_gva = 0x2000_1000;

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[blas_job]).unwrap();
        mgr.copy_blas(0x1000_1000, 0x1000_0000);
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        // Second back-to-back TLAS build in the same command buffer (exercises shared scratch WAW barrier).
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job2).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        // Frame 2: rebuild tlas_job (recycles buffer after retire) and verify cross-frame seeding of tlas_job2.
        unsafe {
            vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        assert_eq!(mgr.stats.blas_builds, 1);
        assert_eq!(mgr.stats.blas_copies, 1);
        assert_eq!(mgr.stats.tlas_builds, 3);
        assert_eq!(mgr.stats.tlas_instances_resolved, 6);
        assert_eq!(mgr.stats.tlas_instances_missing_blas, 0);

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation.assert_clean().expect("VVL + SyncVal clean on HW RT BLAS+TLAS build");
    }

    /// Minimal clean-room SPIR-V 1.6 compute shader using `rt_compiled_layout` (Set 0 Binding 0 =
    /// `AccelerationStructureKHR[32]`, PushConstant = `[u64; 14]` where `[2] = out_bda`,
    /// `[3] = tlas_table_bda`, `[4] = tlas_gva`, `[5] = ray_ox_f32_bits`).
    /// Probes `HwTlasTable`, traces 1 ray `(ox, 0.25, 0.0) -> (0, 0, +1)` with `tmax=10.0`,
    /// rebuilds guest `inst_ptr` and `tri_ptr` via `leaf_map`, and writes 10 `u32` words to `out_bda`.
    fn build_hw_rt_parity_spirv() -> Vec<u32> {
        fn w_op(op: u16, words: &[u32]) -> Vec<u32> {
            let mut v = Vec::with_capacity(words.len() + 1);
            v.push((((words.len() + 1) as u32) << 16) | (op as u32));
            v.extend_from_slice(words);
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

        // Fixed IDs for crystal-clear hand-assembled SPIR-V 1.6 (validated by VVL).
        let mut out = vec![0x0723_0203u32, 0x0001_0600, 0, 128, 0];
        let mut emit = |op: u16, args: &[u32]| out.extend(w_op(op, args));

        // Capabilities & extensions
        emit(17, &[1]); // Shader
        emit(17, &[11]); // Int64
        emit(17, &[5347]); // PhysicalStorageBufferAddresses
        emit(17, &[4472]); // RayQueryKHR
        emit(10, &str_words("SPV_KHR_ray_query"));
        emit(14, &[5348, 1]); // OpMemoryModel PhysicalStorageBuffer64 GLSL450
        let mut ep = vec![5, 1]; // GLCompute, %main
        ep.extend(str_words("main"));
        ep.push(20); // %var_tlas_arr
        ep.push(24); // %var_pc
        emit(15, &ep);
        emit(16, &[1, 17, 1, 1, 1]); // ExecutionMode LocalSize 1 1 1

        // Decorations: PushConstant struct (%10) with [u64; 14] at offset 0; Block; ArrayStride 8
        emit(71, &[10, 2]); // Block
        emit(72, &[10, 0, 35, 0]); // MemberDecorate Offset 0
        emit(71, &[9, 6, 8]); // ArrayStride 8
        emit(71, &[20, 34, 0]); // DescriptorSet 0 on %var_tlas_arr
        emit(71, &[20, 33, 0]); // Binding 0 on %var_tlas_arr
        // Block wrapper structs for PSB u32 (%13) and u64 (%15)
        emit(71, &[13, 2]); // Block
        emit(72, &[13, 0, 35, 0]);
        emit(71, &[15, 2]); // Block
        emit(72, &[15, 0, 35, 0]);

        // Types
        emit(19, &[2]); // %2 = void
        emit(33, &[3, 2]); // %3 = fn() -> void
        emit(20, &[4]); // %4 = bool
        emit(21, &[5, 32, 0]); // %5 = u32
        emit(21, &[6, 64, 0]); // %6 = u64
        emit(22, &[7, 32]); // %7 = f32
        emit(23, &[8, 7, 3]); // %8 = vec3<f32>
        emit(23, &[25, 7, 2]); // %25 = vec2<f32>
        emit(43, &[5, 26, 14]); // %26 = const u32 14
        emit(28, &[9, 6, 26]); // %9 = [u64; 14]
        emit(30, &[10, 9]); // %10 = struct { [u64; 14] }
        emit(32, &[11, 9, 10]); // %11 = ptr PushConstant %10
        emit(32, &[12, 9, 6]); // %12 = ptr PushConstant u64
        emit(30, &[13, 5]); // %13 = struct { u32 }
        emit(32, &[14, 5349, 13]); // %14 = ptr PhysicalStorageBuffer %13
        emit(32, &[27, 5349, 5]); // %27 = ptr PhysicalStorageBuffer u32
        emit(30, &[15, 6]); // %15 = struct { u64 }
        emit(32, &[16, 5349, 15]); // %16 = ptr PhysicalStorageBuffer %15
        emit(32, &[28, 5349, 6]); // %28 = ptr PhysicalStorageBuffer u64
        emit(5341, &[17]); // %17 = OpTypeAccelerationStructureKHR
        emit(43, &[5, 29, MAX_HW_TLAS_SLOTS]); // %29 = const u32 32
        emit(28, &[18, 17, 29]); // %18 = [AccelStruct; 32]
        emit(32, &[19, 0, 18]); // %19 = ptr UniformConstant [AccelStruct; 32]
        emit(32, &[21, 0, 17]); // %21 = ptr UniformConstant AccelStruct
        emit(4472, &[22]); // %22 = OpTypeRayQueryKHR
        emit(32, &[23, 7, 22]); // %23 = ptr Function RayQueryKHR

        // Constants
        emit(43, &[5, 30, 0]); // %30 = 0u32
        emit(43, &[5, 31, 1]); // %31 = 1u32
        emit(43, &[5, 32, 2]); // %32 = 2u32
        emit(43, &[5, 33, 3]); // %33 = 3u32
        emit(43, &[5, 34, 4]); // %34 = 4u32
        emit(43, &[5, 35, 5]); // %35 = 5u32
        emit(43, &[5, 36, 6]); // %36 = 6u32
        emit(43, &[5, 37, 0xFF]); // %37 = 0xFFu32 (cull mask)
        emit(43, &[7, 38, 0.0f32.to_bits()]); // %38 = 0.0f
        emit(43, &[7, 39, 0.25f32.to_bits()]); // %39 = 0.25f
        emit(43, &[7, 40, 1.0f32.to_bits()]); // %40 = 1.0f
        emit(43, &[7, 41, 10.0f32.to_bits()]); // %41 = 10.0f
        emit(43, &[6, 42, 8, 0]); // %42 = 8u64
        emit(43, &[6, 43, 0x7F4A_7C15, 0x9E37_79B9]); // %43 = golden u64
        emit(43, &[6, 44, 58, 0]); // %44 = 58u64
        emit(43, &[6, 45, (HW_TLAS_TABLE_CAP - 1) as u32, 0]); // %45 = 63u64
        emit(43, &[6, 46, 5, 0]); // %46 = 5u64
        emit(43, &[6, 47, 16, 0]); // %47 = 16u64
        emit(43, &[6, 48, 20, 0]); // %48 = 20u64
        emit(43, &[6, 49, 24, 0]); // %49 = 24u64
        emit(43, &[6, 50, 2, 0]); // %50 = 2u64
        emit(43, &[6, 51, 3, 0]); // %51 = 3u64
        emit(43, &[6, 52, 4, 0]); // %52 = 4u64
        emit(43, &[5, 53, 0xFE]); // %53 = 0xFEu32
        emit(43, &[5, 54, 0xFF]); // %54 = 0xFFu32

        // Global variables
        emit(59, &[11, 24, 9]); // %24 = var PushConstant
        emit(59, &[19, 20, 0]); // %20 = var UniformConstant [AccelStruct; 32]

        // Function %1 = main
        emit(54, &[2, 1, 0, 3]);
        emit(248, &[60]); // Label %60
        emit(59, &[23, 61, 7]); // %61 = var Function RayQueryKHR

        // Load push constants: [2]=out_bda (%63), [3]=tbl_bda (%65), [4]=tlas_gva (%67), [5]=ox_bits (%69)
        emit(65, &[12, 62, 24, 30, 32]);
        emit(61, &[6, 63, 62]);
        emit(65, &[12, 64, 24, 30, 33]);
        emit(61, &[6, 65, 64]);
        emit(65, &[12, 66, 24, 30, 34]);
        emit(61, &[6, 67, 66]);
        emit(65, &[12, 68, 24, 30, 35]);
        emit(61, &[6, 69, 68]);

        // Direct hash slot in HwTlasTable (only 1 entry in table -> zero collision):
        // h = (((tlas_gva >> 8) * 0x9E37_79B9_7F4A_7C15) >> 58) & 63
        emit(194, &[6, 70, 67, 42]); // ShiftRightLogical
        emit(132, &[6, 71, 70, 43]); // IMul
        emit(194, &[6, 72, 71, 44]); // ShiftRightLogical
        emit(199, &[6, 73, 72, 45]); // BitwiseAnd
        emit(196, &[6, 74, 73, 46]); // ShiftLeftLogical << 5
        emit(128, &[6, 75, 65, 74]); // %75 = entry_addr

        // Load blas_meta_bda (+8 -> %78), leaf_off (+16 -> %81), tlas_slot (+20 -> %84), ninst (+24 -> %87)
        emit(128, &[6, 76, 75, 42]);
        emit(120, &[16, 77, 76]); // ConvertUToPtr
        emit(65, &[28, 79, 77, 30]);
        emit(61, &[6, 78, 79, 2, 8]); // Load Aligned 8

        emit(128, &[6, 80, 75, 47]);
        emit(120, &[14, 82, 80]);
        emit(65, &[27, 83, 82, 30]);
        emit(61, &[5, 81, 83, 2, 4]); // leaf_off

        emit(128, &[6, 85, 75, 48]);
        emit(120, &[14, 86, 85]);
        emit(65, &[27, 88, 86, 30]);
        emit(61, &[5, 84, 88, 2, 4]); // tlas_slot

        emit(128, &[6, 89, 75, 49]);
        emit(120, &[14, 90, 89]);
        emit(65, &[27, 91, 90, 30]);
        emit(61, &[5, 87, 91, 2, 4]); // ninst

        // Build origin = (f32(ox_bits), 0.25, 0.0), dir = (0.0, 0.0, 1.0)
        emit(113, &[5, 92, 69]); // UConvert u64 -> u32
        emit(124, &[7, 93, 92]); // Bitcast -> f32
        emit(80, &[8, 94, 93, 39, 38]); // origin
        emit(80, &[8, 95, 38, 38, 40]); // dir

        // Load accel = tlas_arr[tlas_slot] and run OpRayQueryInitializeKHR + Proceed loop
        emit(65, &[21, 96, 20, 84]);
        emit(61, &[17, 97, 96]);
        emit(4473, &[61, 97, 31, 37, 94, 38, 95, 41]); // flags=1 (OPAQUE), cull=0xFF, tmin=0, tmax=10
        emit(249, &[98]); // Branch %98 (loop head)
        emit(248, &[98]);
        emit(246, &[100, 99, 0]); // LoopMerge exit=%100 cont=%99
        emit(249, &[101]);
        emit(248, &[101]);
        emit(4477, &[4, 102, 61]); // OpRayQueryProceedKHR
        emit(250, &[102, 99, 100]);
        emit(248, &[99]);
        emit(249, &[98]);
        emit(248, &[100]);

        // Read committed outputs (scope = %31 = 1)
        emit(4479, &[5, 103, 61, 31]); // OpRayQueryGetIntersectionTypeKHR
        emit(6025, &[4, 104, 61, 31]); // OpRayQueryGetIntersectionFrontFaceKHR
        emit(169, &[5, 105, 104, 53, 54]); // hitkind = front ? 0xFE : 0xFF
        emit(6018, &[7, 106, 61, 31]); // OpRayQueryGetIntersectionTKHR
        emit(124, &[5, 107, 106]); // hit_t_bits
        emit(6024, &[25, 108, 61, 31]); // OpRayQueryGetIntersectionBarycentricsKHR
        emit(81, &[7, 109, 108, 0]); // u
        emit(81, &[7, 110, 108, 1]); // v
        emit(124, &[5, 111, 109]); // u_bits
        emit(124, &[5, 112, 110]); // v_bits
        emit(6020, &[5, 113, 61, 31]); // OpRayQueryGetIntersectionInstanceIdKHR
        emit(6022, &[5, 114, 61, 31]); // OpRayQueryGetIntersectionGeometryIndexKHR
        emit(6023, &[5, 115, 61, 31]); // OpRayQueryGetIntersectionPrimitiveIndexKHR

        // Rebuild guest inst_ptr = (leaf_off >> 3) + (vk_instance_id << 4) + 6
        emit(194, &[5, 116, 81, 33]);
        emit(196, &[5, 117, 113, 34]);
        emit(128, &[5, 118, 116, 117]);
        emit(128, &[5, 119, 118, 36]); // %119 = inst_ptr

        // Rebuild guest tri_ptr via blas_meta[vk_instance_id] -> leaf_map[leaf_map[1+gidx] + pidx]
        let mut next_id = 128u32;
        let mut nid = || {
            let id = next_id;
            next_id += 1;
            id
        };
        let id64 = nid();
        emit(113, &[6, id64, 113]);
        let moff = nid();
        emit(196, &[6, moff, id64, 51]); // << 3
        let maddr = nid();
        emit(128, &[6, maddr, 78, moff]);
        let mptr = nid();
        emit(120, &[16, mptr, maddr]);
        let mac = nid();
        emit(65, &[28, mac, mptr, 30]);
        let lm_bda = nid();
        emit(61, &[6, lm_bda, mac, 2, 8]);

        let g1 = nid();
        emit(128, &[5, g1, 114, 31]);
        let g1_64 = nid();
        emit(113, &[6, g1_64, g1]);
        let goff_b = nid();
        emit(196, &[6, goff_b, g1_64, 50]); // << 2
        let goff_a = nid();
        emit(128, &[6, goff_a, lm_bda, goff_b]);
        let gptr = nid();
        emit(120, &[14, gptr, goff_a]);
        let gac = nid();
        emit(65, &[27, gac, gptr, 30]);
        let geom_off = nid();
        emit(61, &[5, geom_off, gac, 2, 4]);

        let eidx = nid();
        emit(128, &[5, eidx, geom_off, 115]);
        let e64 = nid();
        emit(113, &[6, e64, eidx]);
        let eb = nid();
        emit(196, &[6, eb, e64, 50]);
        let ea = nid();
        emit(128, &[6, ea, lm_bda, eb]);
        let eptr = nid();
        emit(120, &[14, eptr, ea]);
        let eac = nid();
        emit(65, &[27, eac, eptr, 30]);
        let tri_ptr = nid();
        emit(61, &[5, tri_ptr, eac, 2, 4]);

        // Write 10 u32 outputs to out_bda[0..10]
        let results = [84, 81, 87, 103, 105, 107, 111, 112, 119, tri_ptr];
        for (idx, val_id) in results.into_iter().enumerate() {
            let off_c = nid();
            // Add offset = idx * 4 via u64 add chain using %52 (4u64)
            let addr = if idx == 0 {
                63
            } else {
                // Compute idx * 4 as u64: zext(idx) << 2 is not needed, just add previous addr + 4
                let prev_off = nid();
                // Re-use OpConstant for idx? No, OpConstant must be in global section! Use loop-free repeated add.
                let mut cur = 63u32;
                for _ in 0..idx {
                    let nxt = nid();
                    emit(128, &[6, nxt, cur, 52]);
                    cur = nxt;
                }
                let _ = (off_c, prev_off);
                cur
            };
            let ptr = nid();
            emit(120, &[14, ptr, addr]);
            let ac = nid();
            emit(65, &[27, ac, ptr, 30]);
            emit(62, &[ac, val_id, 2, 4]); // OpStore Aligned 4
        }

        emit(253, &[]); // OpReturn
        emit(56, &[]); // OpFunctionEnd
        out[3] = next_id;
        out
    }

    #[test]
    fn hw_rt_ray_query_facing_bary_and_leaf_map_parity_on_gpu() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        // Build compute pipeline using `mgr.rt_compiled_layout`.
        let spv = build_hw_rt_parity_spirv();
        let sm = unsafe {
            vk.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
        }
        .expect("create_shader_module");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(sm)
            .name(c"main");
        let pipe = unsafe {
            vk.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(mgr.rt_compiled_layout)],
                None,
            )
        }
        .expect("create_compute_pipelines")[0];
        unsafe { vk.device.destroy_shader_module(sm, None) };

        // Host-visible BDA output buffer for 2 rays (10 u32 each).
        let out_buf = unsafe {
            vk.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(256)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .unwrap();
        let reqs = unsafe { vk.device.get_buffer_memory_requirements(out_buf) };
        let mt = vk
            .find_memory_type(
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
            )
            .unwrap();
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let out_mem = unsafe {
            vk.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mt)
                    .push_next(&mut flags_info),
                None,
            )
        }
        .unwrap();
        unsafe { vk.device.bind_buffer_memory(out_buf, out_mem, 0).unwrap() };
        let out_ptr = unsafe {
            vk.device
                .map_memory(out_mem, 0, 256, vk::MemoryMapFlags::empty())
                .unwrap()
        } as *mut u32;
        let out_bda = unsafe {
            vk.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(out_buf))
        };

        // Triangle `(0,0,2), (0,2,2), (2,0,2)` is CLOCKWISE when viewed from `(0,0,0)` along `+Z`:
        //   e1=(0,2,0), e2=(2,0,0), p=cross((0,0,1),(2,0,0))=(0,2,0), t_den=dot(e1,p)=+4 > 0 -> FRONT (0xFE).
        // Hit at (0.25, 0.25, 2.0): u = 0.125 (along e1=(0,2,0)), v = 0.125 (along e2=(2,0,0)), t = 2.0.
        let blas_job = HwBlasBuildJob {
            dst_gva: 0x3000_0000,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 2.0], [0.0, 2.0, 2.0], [2.0, 0.0, 2.0]],
                opaque: true,
            }],
            // num_geoms=1, geom_off=[2], leaf_ptrs=[0x48]
            leaf_map: vec![1, 2, 0x48],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let tlas_gva = 0x4000_0000u64;
        let tlas_leaf_off = 0x180u32;
        let tlas_job = HwTlasBuildJob {
            dst_gva: tlas_gva,
            guest_bytes: 4096,
            leaf_off: tlas_leaf_off,
            instances: vec![
                // Instance 0: identity, flags=0 -> FRONT (0xFE)
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 42,
                    contrib_and_flags: 0,
                    blas_guest_va: 0x3000_0000,
                },
                // Instance 1: translated +5 in X and +3 in Z (t=5.0), flags=0x2 (TRIANGLE_FLIP_FACING) -> BACK (0xFF)
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.0],
                    id_and_mask: (0xFF << 24) | 43,
                    contrib_and_flags: 0x02 << 24,
                    blas_guest_va: 0x3000_0000,
                },
            ],
        };

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[blas_job]).unwrap();
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();

        let sets = [mgr.set0_for_slot(0), bindless.sets()[1]];
        unsafe {
            vk.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            vk.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                mgr.rt_compiled_layout,
                0,
                &sets,
                &[],
            );
            // Ray 0 (ox = 0.25 -> hits instance 0 at t=2.0, front-face 0xFE)
            let mut pc0 = [0u64; 14];
            pc0[2] = out_bda;
            pc0[3] = mgr.tlas_table_bda(0);
            pc0[4] = tlas_gva;
            pc0[5] = 0.25f32.to_bits() as u64;
            vk.device.cmd_push_constants(
                cmd,
                mgr.rt_compiled_layout,
                crate::compiled_stages(),
                0,
                std::slice::from_raw_parts(pc0.as_ptr().cast::<u8>(), 112),
            );
            vk.device.cmd_dispatch(cmd, 1, 1, 1);

            // Ray 1 (ox = 5.25 -> hits instance 1 at t=5.0, flipped back-face 0xFF)
            let mut pc1 = [0u64; 14];
            pc1[2] = out_bda + 64;
            pc1[3] = mgr.tlas_table_bda(0);
            pc1[4] = tlas_gva;
            pc1[5] = 5.25f32.to_bits() as u64;
            vk.device.cmd_push_constants(
                cmd,
                mgr.rt_compiled_layout,
                crate::compiled_stages(),
                0,
                std::slice::from_raw_parts(pc1.as_ptr().cast::<u8>(), 112),
            );
            vk.device.cmd_dispatch(cmd, 1, 1, 1);

            vk.device.end_command_buffer(cmd).unwrap();
        }
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        let r0 = unsafe { std::slice::from_raw_parts(out_ptr, 10) };
        let r1 = unsafe { std::slice::from_raw_parts(out_ptr.add(16), 10) };
        eprintln!(
            "[hw-rt-parity] ray0: slot={} leaf_off={:#x} ninst={} type={} hk={:#x} t={} u={} v={} inst_ptr={:#x} tri_ptr={:#x}",
            r0[0], r0[1], r0[2], r0[3], r0[4], f32::from_bits(r0[5]), f32::from_bits(r0[6]), f32::from_bits(r0[7]), r0[8], r0[9]
        );
        eprintln!(
            "[hw-rt-parity] ray1: slot={} leaf_off={:#x} ninst={} type={} hk={:#x} t={} u={} v={} inst_ptr={:#x} tri_ptr={:#x}",
            r1[0], r1[1], r1[2], r1[3], r1[4], f32::from_bits(r1[5]), f32::from_bits(r1[6]), f32::from_bits(r1[7]), r1[8], r1[9]
        );

        assert_eq!(r0[0], 1, "HwTlasTable slot");
        assert_eq!(r0[1], tlas_leaf_off, "HwTlasTable leaf_off");
        assert_eq!(r0[2], 2, "HwTlasTable ninst");
        assert_eq!(r0[3], 1, "ray0 committed triangle hit");
        assert_eq!(r0[4], 0xFE, "ray0 clockwise triangle must be FRONT_FACE (0xFE) matching RDNA2 t_den>0");
        assert!((f32::from_bits(r0[5]) - 2.0).abs() < 1e-4, "ray0 t=2.0");
        assert!((f32::from_bits(r0[6]) - 0.125).abs() < 1e-4, "ray0 bary u=0.125");
        assert!((f32::from_bits(r0[7]) - 0.125).abs() < 1e-4, "ray0 bary v=0.125");
        assert_eq!(r0[8], (tlas_leaf_off >> 3) + 6, "ray0 exact guest inst_ptr");
        assert_eq!(r0[9], 0x48, "ray0 exact guest tri_ptr via leaf_map");

        assert_eq!(r1[3], 1, "ray1 committed triangle hit");
        assert_eq!(r1[4], 0xFF, "ray1 flags=0x2 (TRIANGLE_FLIP_FACING) must flip to BACK_FACE (0xFF)");
        assert!((f32::from_bits(r1[5]) - 5.0).abs() < 1e-4, "ray1 t=5.0");
        assert_eq!(r1[8], (tlas_leaf_off >> 3) + 16 + 6, "ray1 exact guest inst_ptr");
        assert_eq!(r1[9], 0x48, "ray1 exact guest tri_ptr via leaf_map");

        unsafe {
            vk.device.unmap_memory(out_mem);
            vk.device.destroy_buffer(out_buf, None);
            vk.device.free_memory(out_mem, None);
            vk.device.destroy_pipeline(pipe, None);
            vk.device.destroy_command_pool(cp, None);
        }
        drop(mgr);
        drop(bindless);
        vk.validation.assert_clean().expect("VVL + SyncVal clean on live GPU OpRayQuery parity test");
    }

    #[test]
    fn hw_rt_blas_rebuild_reclaims_slab_and_tlas_pins_old_blas() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query || !vk.caps.has_as_update_after_bind {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        let blas_job = HwBlasBuildJob {
            dst_gva: 0x5000_0000,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x6000_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![HwTlasInstance {
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                id_and_mask: (0xFF << 24) | 1,
                contrib_and_flags: 0,
                blas_guest_va: 0x5000_0000,
            }],
        };

        // Frame 0: build BLAS + TLAS (TLAS pins BLAS v0).
        unsafe {
            vk.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            ).unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[blas_job.clone()]).unwrap();
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        // Rebuild the same BLAS 20 times WITHOUT rebuilding TLAS: TLAS still pins BLAS v0
        // (zero UAF), while v1..v19 are retired and reclaimed into slab 0's free list!
        for _ in 0..20 {
            unsafe {
                vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
                vk.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ).unwrap();
            }
            mgr.record_build_blas_batch(&vk, cmd, 0, &[blas_job.clone()]).unwrap();
            unsafe { vk.device.end_command_buffer(cmd).unwrap() };
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
            mgr.note_submitted(0);
            mgr.retire_slot(0);
        }
        assert_eq!(mgr.stats.as_slabs, 1, "reclaimed BLAS rebuilds must stay in 1 AS slab");
        assert_eq!(mgr.stats.leaf_slabs, 1, "reclaimed BLAS rebuilds must stay in 1 leaf slab");
        // Verify TLAS still holds a live strong ref to BLAS v0 (no premature destruction / UAF).
        let tlas_ref = mgr.latest_tlases.get(&0x6000_0000).unwrap();
        assert_eq!(tlas_ref.referenced_blases.len(), 1);
        assert_eq!(Arc::strong_count(&tlas_ref.referenced_blases[0]), 1);

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation.assert_clean().expect("VVL + SyncVal clean on BLAS slab reclamation + TLAS pinning");
    }

    #[test]
    fn hw_rt_parallel_blas_batch_build_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        let mut blas_jobs = Vec::new();
        let mut instances = Vec::new();
        for i in 0..16u64 {
            let gva = 0x7000_0000 + i * 0x10000;
            let x = i as f32 * 2.0;
            blas_jobs.push(HwBlasBuildJob {
                dst_gva: gva,
                guest_bytes: 4096,
                geoms: vec![HwBlasGeom {
                    vertices: vec![[x, 0.0, 1.0], [x, 1.0, 1.0], [x + 1.0, 0.0, 1.0]],
                    opaque: (i & 1) == 0,
                }],
                leaf_map: vec![1, 2, (0x40 + i as u32 * 0x10)],
                leaf_slots: Vec::new(),
                allow_update: (i & 3) == 0,
            });
            instances.push(HwTlasInstance {
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                id_and_mask: (0xFF << 24) | (i as u32),
                contrib_and_flags: 0,
                blas_guest_va: gva,
            });
        }
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x8000_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances,
        };

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &blas_jobs).unwrap();
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        assert_eq!(mgr.stats.blas_builds, 16);
        assert_eq!(mgr.stats.blas_build_calls, 1, "16 BLASes should build in 1 batched Vulkan call");
        assert_eq!(mgr.stats.tlas_instances_resolved, 16);
        assert_eq!(mgr.stats.tlas_instances_missing_blas, 0);

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation
            .assert_clean()
            .expect("VVL + SyncVal clean on parallel batched BLAS build");
    }

    #[test]
    fn hw_rt_gpu_skinned_blas_update_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        let blas_gva = 0x9000_0000u64;
        let blas_oop_dst = 0x9001_0000u64;
        let blas_static_gva = 0x9002_0000u64;
        let blas_job = HwBlasBuildJob {
            dst_gva: blas_gva,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: vec![[0, u32::MAX]],
            allow_update: true,
        };
        let blas_static_job = HwBlasBuildJob {
            dst_gva: blas_static_gva,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 2.0], [0.0, 1.0, 2.0], [1.0, 0.0, 2.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: vec![[0, u32::MAX]],
            allow_update: false,
        };
        let refit_job = BlasRefitJob {
            dst_gva: blas_gva,
            src_gva: blas_gva,
            leaf_off: 0x80,
            int_off: 0x100,
            parents_off: 0x40,
            nleaf: 1,
            nbox: 1,
            geoms: vec![crate::bvh_refit::BlasRefitGeom {
                vb_gva: 0x9100_0000,
                ib_gva: 0,
                xform_gva: 0,
                vb_stride: 12,
                vertex_count: 3,
                index_count: 3,
                index_format: 0,
                vertex_format: 6,
                flags: 1,
                meshlet: None,
            }],
        };
        let mut refit_oop_job = refit_job.clone();
        refit_oop_job.dst_gva = blas_oop_dst;
        let mut refit_static_job = refit_job.clone();
        refit_static_job.src_gva = blas_static_gva;
        refit_static_job.dst_gva = blas_static_gva;

        // Frame 0: initial ALLOW_UPDATE BLAS + non-updateable BLAS build.
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[blas_job, blas_static_job]).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        // Frames 1..=10: exercise in-place UPDATE, out-of-place UPDATE (`dst != src`), AND
        // `!allow_update` full-BUILD fallback under SyncVal + slab reclamation.
        for _ in 0..10 {
            unsafe {
                vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
            }
            let plan = mgr
                .prepare_refit_vert_targets(
                    &vk,
                    cmd,
                    0,
                    &[refit_job.clone(), refit_oop_job.clone(), refit_static_job.clone()],
                )
                .unwrap();
            assert!(plan.has_updates());
            mgr.record_refit_blas_updates(&vk, cmd, 0, &plan).unwrap();
            let tlas_job = HwTlasBuildJob {
                dst_gva: 0x9200_0000,
                guest_bytes: 4096,
                leaf_off: 0x80,
                instances: vec![
                    HwTlasInstance {
                        transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                        id_and_mask: (0xFF << 24) | 1,
                        contrib_and_flags: 0,
                        blas_guest_va: blas_gva,
                    },
                    HwTlasInstance {
                        transform: [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                        id_and_mask: (0xFF << 24) | 2,
                        contrib_and_flags: 0,
                        blas_guest_va: blas_oop_dst,
                    },
                    HwTlasInstance {
                        transform: [1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                        id_and_mask: (0xFF << 24) | 3,
                        contrib_and_flags: 0,
                        blas_guest_va: blas_static_gva,
                    },
                ],
            };
            mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
            unsafe { vk.device.end_command_buffer(cmd).unwrap() };
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
            mgr.note_submitted(0);
            mgr.retire_slot(0);
        }
        assert_eq!(mgr.stats.blas_gpu_updates, 30);
        assert_eq!(mgr.stats.blas_gpu_update_skipped, 0);
        assert_eq!(mgr.stats.tlas_instances_missing_blas, 0);
        assert_eq!(mgr.stats.as_slabs, 1, "GPU BLAS updates must reclaim AS slab slots");
        assert_eq!(mgr.stats.leaf_slabs, 1, "GPU BLAS updates must share leaf_map without reallocating");

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation
            .assert_clean()
            .expect("VVL + SyncVal clean on GPU-skinned BLAS hardware updates");
    }

    #[test]
    fn hw_rt_static_blas_compaction_and_empty_slab_free_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        // Build a 512-triangle static grid BLAS (> MIN_COMPACT_ORIG_BYTES) so compaction triggers.
        let mut verts = Vec::with_capacity(512 * 3);
        let mut leaf_map = Vec::with_capacity(512);
        for i in 0..512u32 {
            let x = (i % 32) as f32;
            let y = (i / 32) as f32;
            verts.push([x, y, 0.0]);
            verts.push([x + 0.8, y, 0.0]);
            verts.push([x, y + 0.8, 0.1]);
            leaf_map.push(i);
        }
        let blas_gva = 0x7100_0000u64;
        let blas_job = HwBlasBuildJob {
            dst_gva: blas_gva,
            guest_bytes: 65536,
            geoms: vec![HwBlasGeom { vertices: verts, opaque: true }],
            leaf_map,
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x7200_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![HwTlasInstance {
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                id_and_mask: (0xFF << 24) | 1,
                contrib_and_flags: 0,
                blas_guest_va: blas_gva,
            }],
        };

        // Frame 0: build static BLAS (issues compacted-size query) + TLAS; also allocate a 2nd
        // staging chunk to verify `retire_slot` shrinks surplus chunks back to 1.
        let _ = mgr.alloc_staging(&vk, 0, STAGING_CHUNK_BYTES, 16).unwrap();
        let _ = mgr.alloc_staging(&vk, 0, STAGING_CHUNK_BYTES, 16).unwrap();
        assert!(mgr.staging[0].len() >= 2);
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[blas_job]).unwrap();
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        let orig_bytes = mgr.blases.get(&blas_gva).unwrap().blas.as_slab_alloc.unwrap().2;
        mgr.retire_slot(0);
        assert_eq!(mgr.staging[0].len(), 1, "retire_slot must shrink surplus staging chunks back to 1");

        // Frame 1: `record_build_tlas` executes `cmd_copy_acceleration_structure(COMPACT|CLONE)`.
        unsafe {
            vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        // Static BLAS must have migrated to `compact_as_slabs` and drained `transient_as_slabs` to 0.
        let cur_blas = &mgr.blases.get(&blas_gva).unwrap().blas;
        assert_eq!(cur_blas.as_slab_tier, AsSlabTier::Compact);
        let settled_bytes = cur_blas.as_slab_alloc.unwrap().2;
        assert!(settled_bytes <= orig_bytes, "settled BLAS ({settled_bytes}) must not exceed original ({orig_bytes})");
        assert_eq!(mgr.mem_stats().transient_as_slabs, 0, "transient slab must drain to 0 after migration");

        // Drop all live BLASes/TLASes and retire: all empty `DeviceSlab`s must free to 0.
        let tlas_keys: Vec<u64> = mgr.latest_tlases.keys().copied().collect();
        for k in tlas_keys {
            if let Some(t_arc) = mgr.remove_latest_tlas(k)
                && let Ok(owned) = Arc::try_unwrap(t_arc)
            {
                mgr.retired_tlases.push_back((mgr.completed_epoch, owned));
            }
        }
        let blas_keys: Vec<u64> = mgr.blases.keys().copied().collect();
        for k in blas_keys {
            if let Some(entry) = mgr.remove_blas(k)
                && let Ok(owned) = Arc::try_unwrap(entry.blas)
            {
                mgr.retired_blases.push_back((mgr.completed_epoch, owned));
            }
        }
        mgr.retire_slot(0);
        assert_eq!(mgr.stats.as_slabs, 0, "all empty AS slabs must be freed when no BLASes remain");
        assert_eq!(mgr.stats.leaf_slabs, 0, "all empty leaf slabs must be freed when no BLASes remain");

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation
            .assert_clean()
            .expect("VVL + SyncVal clean on static BLAS compaction and empty slab freeing");
    }

    #[test]
    fn hw_rt_3tier_slab_draining_and_copy_blas_alias_compaction_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        let mut verts = Vec::with_capacity(512 * 3);
        let mut leaf_map = Vec::with_capacity(512);
        for i in 0..512u32 {
            let x = (i % 32) as f32;
            let y = (i / 32) as f32;
            verts.push([x, y, 0.0]);
            verts.push([x + 0.8, y, 0.0]);
            verts.push([x, y + 0.8, 0.1]);
            leaf_map.push(i);
        }
        let gva_static = 0x7300_0000u64;
        let gva_alias = 0x7310_0000u64;
        let gva_dyn = 0x7320_0000u64;
        let static_job = HwBlasBuildJob {
            dst_gva: gva_static,
            guest_bytes: 65536,
            geoms: vec![HwBlasGeom { vertices: verts, opaque: true }],
            leaf_map,
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let dyn_job = HwBlasBuildJob {
            dst_gva: gva_dyn,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: vec![[0, u32::MAX]],
            allow_update: true,
        };
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x7330_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 1,
                    contrib_and_flags: 0,
                    blas_guest_va: gva_static,
                },
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 2,
                    contrib_and_flags: 0,
                    blas_guest_va: gva_alias,
                },
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 3,
                    contrib_and_flags: 0,
                    blas_guest_va: gva_dyn,
                },
            ],
        };

        // Frame 0: build static (Transient) + dynamic (Dynamic), alias static via `copy_blas`, build TLAS.
        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[static_job, dyn_job]).unwrap();
        mgr.copy_blas(gva_alias, gva_static);
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        assert_eq!(mgr.blases.get(&gva_static).unwrap().blas.as_slab_tier, AsSlabTier::Transient);
        assert!(Arc::ptr_eq(
            &mgr.blases.get(&gva_static).unwrap().blas,
            &mgr.blases.get(&gva_alias).unwrap().blas
        ));
        assert_eq!(mgr.blases.get(&gva_dyn).unwrap().blas.as_slab_tier, AsSlabTier::Dynamic);
        let ms0 = mgr.mem_stats();
        assert_eq!(ms0.transient_as_slabs, 1);
        assert_eq!(ms0.dynamic_as_slabs, 1);
        assert!(ms0.total_vram_bytes() > 0);

        // Frame 1: compaction/migration runs for `gva_static` and must ALSO update `gva_alias`,
        // allowing `transient_as_slabs` to drain completely to 0!
        unsafe {
            vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        let b_static = &mgr.blases.get(&gva_static).unwrap().blas;
        let b_alias = &mgr.blases.get(&gva_alias).unwrap().blas;
        assert_eq!(b_static.as_slab_tier, AsSlabTier::Compact);
        assert_eq!(b_alias.as_slab_tier, AsSlabTier::Compact);
        assert!(Arc::ptr_eq(b_static, b_alias), "copy_blas alias must swap to compacted BLAS");
        let ms1 = mgr.mem_stats();
        assert_eq!(ms1.transient_as_slabs, 0, "transient_as_slabs must drain to 0 after alias swap");
        assert_eq!(ms1.transient_as_vram_bytes, 0);
        assert_eq!(ms1.compact_as_slabs, 1);
        assert_eq!(ms1.dynamic_as_slabs, 1);
        assert!(mgr.stats.blas_compacted >= 1);

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation
            .assert_clean()
            .expect("VVL + SyncVal clean on 3-tier slab draining and copy_blas alias compaction");
    }

    #[test]
    fn hw_rt_invalidate_guest_pages_and_mem_stats_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        // `gva_a` spans 2 guest 64 KiB pages (`0x7400` and `0x7401`); `gva_b` sits on `0x7410`.
        let gva_a = 0x7400_0000u64;
        let gva_b = 0x7410_0000u64;
        let tlas_gva = 0x7420_0000u64;
        let job_a = HwBlasBuildJob {
            dst_gva: gva_a,
            guest_bytes: 0x1_8000,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let job_b = HwBlasBuildJob {
            dst_gva: gva_b,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[2.0, 0.0, 1.0], [3.0, 0.0, 1.0], [2.0, 1.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let tlas_job = HwTlasBuildJob {
            dst_gva: tlas_gva,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 1,
                    contrib_and_flags: 0,
                    blas_guest_va: gva_a,
                },
                HwTlasInstance {
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    id_and_mask: (0xFF << 24) | 2,
                    contrib_and_flags: 0,
                    blas_guest_va: gva_b,
                },
            ],
        };

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[job_a, job_b]).unwrap();
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        let before = mgr.mem_stats();
        assert_eq!(before.compact_as_slabs, 1);
        assert!(before.compact_as_live_bytes > 0);
        assert!(before.leaf_live_bytes > 0);
        let expected_before = before.transient_as_vram_bytes
            + before.compact_as_vram_bytes
            + before.dynamic_as_vram_bytes
            + before.leaf_vram_bytes
            + before.dedicated_as_bytes
            + before.tlas_vram_bytes
            + before.scratch_vram_bytes
            + before.refit_verts_vram_bytes
            + before.tlas_table_vram_bytes;
        assert_eq!(before.total_vram_bytes(), expected_before);

        let evicted = mgr.evicted_gvas_handle();
        // Invalidate ONLY page `0x7401` (tail page of `gva_a`).
        mgr.invalidate_guest_pages(0x7401, 1);
        assert!(!mgr.blases.contains_key(&gva_a));
        assert!(mgr.blases.contains_key(&gva_b));
        assert!(mgr.latest_tlases.contains_key(&tlas_gva));
        assert!(evicted.read().unwrap().contains(&gva_a));
        assert!(!evicted.read().unwrap().contains(&gva_b));
        assert_eq!(mgr.stats.blas_evicted_unmap, 1);

        // Invalidate TLAS and `gva_b`: these retire at `submit_epoch + 1`, so `retire_all_idle()`
        // BEFORE submitting the next epoch must keep them alive (no UAF on flush-OOM retry).
        mgr.invalidate_guest_pages(0x7420, 1);
        mgr.invalidate_guest_pages(0x7410, 1);
        assert_eq!(mgr.blas_count(), 0);
        assert_eq!(mgr.tlas_count(), 0);
        assert_eq!(mgr.stats.blas_evicted_unmap, 2);
        mgr.retire_all_idle();
        assert_eq!(mgr.mem_stats().compact_as_slabs, 1);

        // Once that next epoch is submitted and the queue goes idle, `retire_all_idle()` drains all slabs.
        mgr.note_submitted(0);
        mgr.retire_all_idle();

        let after = mgr.mem_stats();
        assert_eq!(after.compact_as_slabs, 0);
        assert_eq!(after.transient_as_slabs, 0);
        assert_eq!(after.dynamic_as_slabs, 0);
        assert_eq!(after.leaf_slabs, 0);
        assert_eq!(after.dedicated_as_bytes, 0);
        assert_eq!(after.tlas_vram_bytes, mgr.dummy_tlas.alloc_size);
        assert!(after.total_vram_bytes() < before.total_vram_bytes());

        mgr.clear_evicted_gva(gva_a);
        assert!(!evicted.read().unwrap().contains(&gva_a));

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation
            .assert_clean()
            .expect("VVL + SyncVal clean on invalidate_guest_pages and mem_stats");
    }

    #[test]
    fn hw_rt_two_stage_idle_eviction_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        if !vk.caps.has_ray_query {
            return;
        }
        let bindless = BindlessResources::new(&vk).expect("bindless");
        let mut mgr = HwRtManager::new(
            &vk,
            bindless.set1_layout(),
            crate::compiled_stages(),
            crate::frame::ABI_PUSH_CONSTANT_BYTES,
        )
        .expect("HwRtManager::new");

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        let gva_live = 0x7500_0000u64;
        let gva_idle = 0x7501_0000u64;
        let job_live = HwBlasBuildJob {
            dst_gva: gva_live,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let job_idle = HwBlasBuildJob {
            dst_gva: gva_idle,
            guest_bytes: 4096,
            geoms: vec![HwBlasGeom {
                vertices: vec![[2.0, 0.0, 1.0], [3.0, 0.0, 1.0], [2.0, 1.0, 1.0]],
                opaque: true,
            }],
            leaf_map: vec![1, 2, 0x40],
            leaf_slots: Vec::new(),
            allow_update: false,
        };
        let tlas_job = HwTlasBuildJob {
            dst_gva: 0x7502_0000,
            guest_bytes: 4096,
            leaf_off: 0x80,
            instances: vec![HwTlasInstance {
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                id_and_mask: (0xFF << 24) | 1,
                contrib_and_flags: 0,
                blas_guest_va: gva_live,
            }],
        };

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        mgr.record_build_blas_batch(&vk, cmd, 0, &[job_live, job_idle]).unwrap();
        mgr.record_build_tlas(&vk, cmd, 0, &tlas_job).unwrap();
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };
        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        mgr.note_submitted(0);
        mgr.retire_slot(0);

        let evicted = mgr.evicted_gvas_handle();
        // Advance 299 idle epochs (submit_epoch = 300, delta = 299 < 300): neither BLAS staged yet.
        for _ in 0..(IDLE_EVICT_EPOCHS_NORMAL - 1) {
            mgr.note_submitted(0);
            mgr.retire_slot(0);
        }
        assert!(!evicted.read().unwrap().contains(&gva_idle));
        assert!(mgr.blases.contains_key(&gva_idle));

        // Epoch 301 (delta == 300): Stage 1 marks `evict_stage1_epoch` without yet publishing to
        // `evicted_gvas` (so a still-resident BLAS is revived on TLAS reuse without CPU rebuild).
        mgr.note_submitted(0);
        assert!(!evicted.read().unwrap().contains(&gva_idle));
        assert!(!evicted.read().unwrap().contains(&gva_live));
        assert_eq!(mgr.blases.get(&gva_idle).unwrap().evict_stage1_epoch, Some(mgr.submit_epoch));
        mgr.retire_slot(0);
        assert!(mgr.blases.contains_key(&gva_idle), "Stage 2 must wait until completed_epoch >= stage1 + 8");

        // Advance 7 more epochs (stage1 + 1 .. stage1 + 7): still kept alive.
        for _ in 0..7 {
            mgr.note_submitted(0);
            mgr.retire_slot(0);
            assert!(mgr.blases.contains_key(&gva_idle));
        }

        // Epoch stage1 + 8: Stage 2 evicts `gva_idle` and publishes it to `evicted_gvas`, while
        // `gva_live` remains pinned by the live TLAS.
        mgr.note_submitted(0);
        mgr.retire_slot(0);
        assert!(!mgr.blases.contains_key(&gva_idle), "Stage 2 must remove idle BLAS at stage1 + 8");
        assert!(evicted.read().unwrap().contains(&gva_idle), "Stage 2 must publish evicted GVA");
        assert!(!evicted.read().unwrap().contains(&gva_live));
        assert!(mgr.blases.contains_key(&gva_live), "TLAS-referenced BLAS must never be idle-evicted");
        assert_eq!(mgr.stats.blas_evicted_idle, 1);
        assert_eq!(mgr.blas_count(), 1);

        unsafe { vk.device.destroy_command_pool(cp, None) };
        drop(mgr);
        drop(bindless);
        vk.validation
            .assert_clean()
            .expect("VVL + SyncVal clean on two-stage idle BLAS eviction");
    }
}
