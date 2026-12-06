use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Re-exported so dependants can name `vk` types in the public API.
pub use ash;
pub mod addr_binding;
pub mod bcimg;
pub mod bvh_refit;
pub mod compile_pool;
pub mod frame;
pub mod host_mem;
pub mod hw_rt;
pub mod markers;
pub mod own_ranges;
pub mod page_table;
pub mod perf_hud;
pub mod pipeline;
pub mod pixel_watch;
pub mod sanitize;
pub mod screenshot;
pub mod spirv;
pub mod swapchain;
pub mod target_dump;
pub mod targets;
pub mod textures;
pub mod timeline;
pub mod volumes;
pub mod vram_mirror;
pub mod warm;

#[cfg(test)]
mod m5_tests;
#[cfg(test)]
mod subgroup_size_tests;
#[cfg(all(test, windows))]
mod section_view_tests;

pub use bvh_refit::{BlasRefitGeom, BlasRefitJob, MeshletGpuTable, TlasRefitJob};
pub use frame::{AbiPushConstants, BcImageDesc, DEPTH_STORAGE_TAG, STENCIL_STORAGE_TAG, MIP_KEY_SHIFT, mip_key, GuestPageRemap, RecordedCmd, RecordedFrame, RenderTargetDesc, VertexBufferView};
pub use page_table::{AliasRegion, BvhRefitPtParams, GuestAliasSpace, VkPageTable};
pub use vram_mirror::{
    AliasHostPagesResolver, CanonicalPageResolver, MirrorBacking, PageOwnerState, PhysicalPageKey,
    ReadbackTicket, VramMirrorConfig, VramMirrorPool, VramMirrorStats,
};
pub use pipeline::{BlendState, FirstStage, GraphicsState, MeshStage, StencilFace};
pub use host_mem::{HostMemoryImporter, RebarAlloc, RebarSlabDescriptor, RebarSlabPool};
pub use compile_pool::{PipelineCompileMode, flush_all_disk_caches, set_default_compile_mode};
pub use swapchain::{ComputePipelineCache, PipelineVariant, ShaderPipelineCache, SpirvPairReloader, VkPresenter};
pub use textures::{BindlessResources, SamplerDesc};
pub use timeline::{GpuProgress, GpuTimeline};
pub use volumes::VolumeDesc;

/// `HAMLET_VALIDATION=0`: run without the Khronos validation layer and sync validation (m6
/// p3g, a development switch for diagnostic and visual runs: the layer costs 100 to 300 ms of
/// CPU per 3D frame and seconds per large shader module). Validation is **on** by default and
/// for every other value; verification runs must leave it on.
pub fn validation_enabled() -> bool {
    !std::env::var("HAMLET_VALIDATION").is_ok_and(|v| v == "0")
}

fn parse_sparse_va_env(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        let t = v.trim();
        t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no")
    })
}

/// `HAMLET_SPARSE_VA` (default `1` / ON): enable the `32 × 2 GiB` hardware **Sparse VA Chunk**
/// array (RW + RO) and 512-byte Dual **Chunk Table** (Phase M7-V2 / M7-V2.5, ADR 0002). Set
/// `HAMLET_SPARSE_VA=0` (`false`/`off`/`no`) to revert cleanly to the legacy 8 MiB software 64 KiB
/// page table.
pub fn sparse_va_enabled() -> bool {
    parse_sparse_va_env(std::env::var("HAMLET_SPARSE_VA").ok().as_deref())
}

static STOP_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `HAMLET_EXIT_AFTER_3D=N` (m6 p3g, diagnosis): end the run `N` frames after the first frame
/// with a mesh draw, through the boot watchdog's normal exit path (reports and caches are
/// flushed). Lets a run collect its 3D measurements without staying in 3D for minutes.
pub fn exit_after_3d() -> Option<u64> {
    static V: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_EXIT_AFTER_3D").ok().and_then(|v| v.parse().ok()))
}

/// The presenter asked the run to end (see [`exit_after_3d`]).
pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(std::sync::atomic::Ordering::Acquire)
}

pub fn request_stop() {
    STOP_REQUESTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Configuration for creating a Hamlet Vulkan 1.4 context.
#[derive(Debug, Clone)]
pub struct VkConfig {
    pub app_name: String,
    pub enable_validation: bool,
    pub enable_sync_validation: bool,
    pub enable_descriptor_buffer: bool,
    pub enable_ray_query: bool,
    pub enable_mesh_shader: bool,
    pub preferred_gpu_index: usize,
    /// Enable `VK_KHR_surface` + `VK_KHR_win32_surface` (instance) and `VK_KHR_swapchain`
    /// (device) so a [`VkPresenter`] can be attached to a window. Off by default so the
    /// headless M1 paths keep their exact extension set.
    pub enable_presentation: bool,
    /// Enable `VK_KHR_pipeline_executable_properties` on this device regardless of
    /// `HAMLET_PIPE_STATS` (used by ISA-inspection tests).
    pub enable_pipeline_executable_properties: bool,
}

impl Default for VkConfig {
    fn default() -> Self {
        Self {
            app_name: "Hamlet".to_string(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_descriptor_buffer: true,
            enable_ray_query: true,
            enable_mesh_shader: true,
            preferred_gpu_index: 0,
            enable_presentation: false,
            enable_pipeline_executable_properties: false,
        }
    }
}

/// Live validation layer counters + captured messages.
#[derive(Debug, Default)]
pub struct ValidationStats {
    pub errors: AtomicU64,
    pub warnings: AtomicU64,
    pub messages: Mutex<Vec<String>>,
}

impl ValidationStats {
    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    pub fn warning_count(&self) -> u64 {
        self.warnings.load(Ordering::Relaxed)
    }

    pub fn snapshot_messages(&self) -> Vec<String> {
        self.messages.lock().unwrap().clone()
    }

    pub fn assert_clean(&self) -> Result<()> {
        let errs = self.error_count();
        let warns = self.warning_count();
        if errs > 0 || warns > 0 {
            let msgs = self.snapshot_messages().join("\n  ");
            bail!("Vulkan Validation failed: {errs} error(s), {warns} warning(s):\n  {msgs}");
        }
        Ok(())
    }
}

/// Queue families discovered on the physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFamilies {
    pub graphics_compute: u32,
    pub async_compute: u32,
    pub dma_transfer: u32,
    /// Queue family supporting `VK_QUEUE_SPARSE_BINDING_BIT` (prefers dedicated
    /// `dma_transfer`, falling back to dedicated `async_compute`, then `graphics_compute`).
    pub sparse_bind: u32,
}

/// Pure queue-family selector for Direct (`graphics_compute`), dedicated `async_compute`,
/// dedicated `dma_transfer`, and `sparse_bind` (`VK_QUEUE_SPARSE_BINDING_BIT`), returning
/// `(queue_families, has_sparse_queue)`.
fn select_queue_families(qf_props: &[vk::QueueFamilyProperties]) -> Result<(QueueFamilies, bool)> {
    let graphics_compute = qf_props
        .iter()
        .enumerate()
        .find(|(_, q)| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })
        .map(|(i, _)| i as u32)
        .ok_or_else(|| anyhow!("No Graphics+Compute queue family found"))?;

    let async_compute = qf_props
        .iter()
        .enumerate()
        .find(|(i, q)| {
            *i as u32 != graphics_compute
                && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        })
        .map(|(i, _)| i as u32)
        .unwrap_or(graphics_compute);

    let dma_transfer = qf_props
        .iter()
        .enumerate()
        .find(|(i, q)| {
            *i as u32 != graphics_compute
                && *i as u32 != async_compute
                && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && !q.queue_flags.contains(vk::QueueFlags::COMPUTE)
        })
        .map(|(i, _)| i as u32)
        .unwrap_or(graphics_compute);

    let has_sparse_bit = |qf: u32| {
        qf_props
            .get(qf as usize)
            .is_some_and(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
    };
    let sparse_bind_opt = if dma_transfer != graphics_compute && has_sparse_bit(dma_transfer) {
        Some(dma_transfer)
    } else if async_compute != graphics_compute && has_sparse_bit(async_compute) {
        Some(async_compute)
    } else if has_sparse_bit(graphics_compute) {
        Some(graphics_compute)
    } else {
        qf_props
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
            .map(|(i, _)| i as u32)
    };
    let has_sparse_queue = sparse_bind_opt.is_some();
    let sparse_bind = sparse_bind_opt.unwrap_or(graphics_compute);

    Ok((
        QueueFamilies {
            graphics_compute,
            async_compute,
            dma_transfer,
            sparse_bind,
        },
        has_sparse_queue,
    ))
}

/// Live hardware properties queried directly from GPU0.
#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub device_name: String,
    pub api_version: u32,
    pub driver_version: u32,
    pub timestamp_period_ns: f32,
    pub max_buffer_size: u64,
    pub max_memory_allocation_size: u64,
    pub min_imported_host_pointer_alignment: u64,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub default_subgroup_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub descriptor_buffer_offset_alignment: u64,
    pub storage_buffer_descriptor_size: usize,
    pub sampled_image_descriptor_size: usize,
    pub acceleration_structure_descriptor_size: usize,
    pub has_external_memory_host: bool,
    pub has_pageable_device_local_memory: bool,
    pub has_memory_budget: bool,
    pub has_descriptor_buffer: bool,
    pub has_ray_query: bool,
    /// `VK_KHR_acceleration_structure` `descriptorBindingAccelerationStructureUpdateAfterBind`.
    pub has_as_update_after_bind: bool,
    pub has_float_controls2: bool,
    pub has_buffer_marker: bool,
    /// Descriptor-indexing features required by the bindless set 1 layout were enabled
    /// (`descriptorBindingPartiallyBound` + sampled/storage image update-after-bind).
    pub has_bindless: bool,
    /// `textureCompressionBC` was enabled (BC1..BC7 images can be created).
    pub has_bc_textures: bool,
    /// `VK_KHR_maintenance5` was enabled (point-list pipelines need no `PointSize` write).
    pub has_maintenance5: bool,
    /// `geometryShader` was enabled (RECTLIST expansion).
    pub has_geometry_shader: bool,
    /// `descriptorBindingUpdateUnusedWhilePending` was enabled: bindless slots no pending
    /// frame uses may be written while that frame executes.
    pub has_update_unused_while_pending: bool,
    /// `samplerAnisotropy` was enabled.
    pub has_sampler_anisotropy: bool,
    /// Vulkan 1.2 `samplerFilterMinmax` was enabled (`VK_SAMPLER_REDUCTION_MODE_MIN`/`MAX`).
    pub has_sampler_filter_minmax: bool,
    /// Vulkan 1.2 `samplerMirrorClampToEdge` was enabled (`MIRROR_ONCE` address mode).
    pub has_sampler_mirror_clamp_to_edge: bool,
    /// `shaderStorageImageMultisample` was enabled (MSAA storage defaults).
    pub has_storage_image_multisample: bool,
    /// `multiDrawIndirect` + `drawIndirectFirstInstance` were enabled (`ExecuteIndirect`
    /// draws with more than one command / a non-zero first instance).
    pub has_multi_draw_indirect: bool,
    /// `drawIndirectCount` was enabled (`ExecuteIndirect` draws with a count buffer).
    pub has_draw_indirect_count: bool,
    /// `VK_EXT_mesh_shader` `meshShader` was enabled (RDNA 2 NGG shaders run as `MeshEXT`);
    /// also needs subgroup operations and a required subgroup size of 64 in the mesh stage.
    pub has_mesh_shader: bool,
    /// `maxMeshWorkGroupCount` / `maxMeshWorkGroupTotalCount`.
    pub max_mesh_work_group_count: [u32; 3],
    pub max_mesh_work_group_total_count: u32,
    /// `shaderClipDistance` was enabled.
    pub has_clip_distance: bool,
    /// `VK_EXT_shader_image_atomic_int64` `shaderImageInt64Atomics` was enabled (64-bit
    /// `R64_UINT` image atomics for `R32G32_*` UAVs).
    pub has_image_int64_atomics: bool,
    /// Core `occlusionQueryPrecise` feature was enabled (`VK_QUERY_CONTROL_PRECISE_BIT`).
    pub has_occlusion_query_precise: bool,
    /// `VK_KHR_pipeline_executable_properties` was enabled (`HAMLET_PIPE_STATS=1`).
    pub has_pipeline_executable_properties: bool,
    /// `requiredSubgroupSizeStages` includes `FRAGMENT` with `[min, max]` containing 32.
    pub has_fragment_subgroup32: bool,
    /// Of `MESH_EXT` and `COMPUTE`: the stages that can request `requiredSubgroupSize = 32`
    /// ([`required_subgroup32_stages`]; query with [`DeviceCaps::supports_required_subgroup32`]).
    pub required_subgroup32_stages: vk::ShaderStageFlags,
    /// Hardware sparse VA readiness (ADR 0002): `sparseBinding`, `sparseResidencyBuffer`,
    /// `sparseResidencyAliased`, `residencyNonResidentStrict`, `maxBufferSize >= 2 GiB`,
    /// `sparseAddressSpaceSize >= 64 GiB`, a `VK_QUEUE_SPARSE_BINDING_BIT` queue family, and
    /// `sparse_buffer_alignment == 65_536`.
    pub has_sparse_va: bool,
    /// `VkPhysicalDeviceLimits::sparseAddressSpaceSize` in bytes.
    pub sparse_address_space_size: u64,
    /// `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`.
    pub residency_non_resident_strict: bool,
    /// Alignment reported by `vkGetBufferMemoryRequirements` on a `2 GiB` sparse chunk buffer
    /// (`65_536` on RX 7800 XT; `0` when sparse VA pre-checks fail).
    pub sparse_buffer_alignment: u64,
    /// `memory_type_bits` reported by `vkGetBufferMemoryRequirements` on a `2 GiB` sparse chunk
    /// buffer (`0` when sparse VA pre-checks fail).
    pub sparse_buffer_memory_type_bits: u32,
}

impl DeviceCaps {
    /// Whether `stage` (`MESH_EXT` or `COMPUTE`) can request `requiredSubgroupSize = 32`: the
    /// device capability that gates Wave32 narrowing of that stage (M7-V3).
    pub fn supports_required_subgroup32(&self, stage: vk::ShaderStageFlags) -> bool {
        !stage.is_empty() && self.required_subgroup32_stages.contains(stage)
    }
}

/// Of `MESH_EXT` and `COMPUTE`, the stages that can run with `requiredSubgroupSize = 32`:
/// `subgroupSizeControl` is supported, the stage is in `requiredSubgroupSizeStages`, and 32 lies
/// in `[minSubgroupSize, maxSubgroupSize]` (VK_EXT_subgroup_size_control / Vulkan 1.3).
/// `MESH_EXT` also needs the mesh stage itself (`has_mesh_shader`).
pub fn required_subgroup32_stages(
    subgroup_size_control: bool,
    required_stages: vk::ShaderStageFlags,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    has_mesh_shader: bool,
) -> vk::ShaderStageFlags {
    if !subgroup_size_control || !(min_subgroup_size..=max_subgroup_size).contains(&32) {
        return vk::ShaderStageFlags::empty();
    }
    let mut candidates = vk::ShaderStageFlags::COMPUTE;
    if has_mesh_shader {
        candidates |= vk::ShaderStageFlags::MESH_EXT;
    }
    required_stages & candidates
}

static SPARSE_VA_FALLBACK_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Log the `HAMLET_SPARSE_VA=1` -> legacy PT fallback warning at most once per process.
pub fn log_sparse_va_fallback_once(has_sparse_va: bool, mirror_ok: bool) {
    if !SPARSE_VA_FALLBACK_LOGGED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        eprintln!(
            "[hamlet-vk] HAMLET_SPARSE_VA=1 falling back to legacy 8 MiB software PT (has_sparse_va={has_sparse_va}, vram_mirror={mirror_ok})"
        );
    }
}

static MESH_STAGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `HAMLET_PIPE_STATS=1`: enable `VK_KHR_pipeline_executable_properties` and log per-stage
/// VGPR/SGPR/LDS/scratch statistics on every built pipeline (diagnostic only; off by default
/// so driver pipeline caches stay 100% compatible).
pub fn pipe_stats_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_PIPE_STATS").is_ok_and(|v| v == "1"))
}

static PIPE_STATS_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `true` when `HAMLET_PIPE_STATS=1` AND the logical device enabled
/// `VK_KHR_pipeline_executable_properties`.
pub fn pipe_stats_active() -> bool {
    PIPE_STATS_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Optional directory (`HAMLET_DUMP_ISA_DIR`) to write `VK_KHR_pipeline_executable_properties`
/// internal representations (AMD RDNA 3 ISA disassembly) when `HAMLET_PIPE_STATS=1`.
pub fn dump_isa_dir() -> Option<&'static std::path::Path> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var("HAMLET_DUMP_ISA_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
    })
    .as_deref()
}

/// Capture all text internal representations (e.g., AMD LLPC GFX1101 ISA disassembly) for
/// `pipeline`, which must have been created with
/// `CAPTURE_STATISTICS_KHR | CAPTURE_INTERNAL_REPRESENTATIONS_KHR`.
/// Returns `(executable_name, representation_name, text)`.
pub fn capture_pipeline_executable_text_reps(
    ext: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    let Ok(execs) = (unsafe { ext.get_pipeline_executable_properties(&info) }) else {
        return out;
    };
    let fp = ext.fp();
    for (idx, ex) in execs.iter().enumerate() {
        let exec_name = ex.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let exec_info = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(idx as u32);
        let mut count = 0u32;
        let res0 = unsafe {
            (fp.get_pipeline_executable_internal_representations_khr)(
                ext.device(),
                &exec_info,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if res0 != vk::Result::SUCCESS || count == 0 {
            continue;
        }
        let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); count as usize];
        let res1 = unsafe {
            (fp.get_pipeline_executable_internal_representations_khr)(
                ext.device(),
                &exec_info,
                &mut count,
                reps.as_mut_ptr(),
            )
        };
        if res1 != vk::Result::SUCCESS && res1 != vk::Result::INCOMPLETE {
            continue;
        }
        let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
        for (rep, buf) in reps.iter_mut().zip(bufs.iter_mut()) {
            if !buf.is_empty() {
                rep.p_data = buf.as_mut_ptr() as *mut std::ffi::c_void;
            }
        }
        let res2 = unsafe {
            (fp.get_pipeline_executable_internal_representations_khr)(
                ext.device(),
                &exec_info,
                &mut count,
                reps.as_mut_ptr(),
            )
        };
        if res2 != vk::Result::SUCCESS && res2 != vk::Result::INCOMPLETE {
            continue;
        }
        for (rep, buf) in reps.iter().zip(bufs.iter()) {
            if rep.is_text == 0 || buf.is_empty() {
                continue;
            }
            let rname = rep.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            let raw = &buf[..rep.data_size.min(buf.len())];
            let trimmed = raw.strip_suffix(&[0]).unwrap_or(raw);
            out.push((exec_name.clone(), rname, String::from_utf8_lossy(trimmed).into_owned()));
        }
    }
    out
}

/// Format and log `VK_KHR_pipeline_executable_properties` statistics for `pipeline`.
pub fn log_pipeline_executable_stats(
    ext: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
    label: &str,
) {
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    let Ok(execs) = (unsafe { ext.get_pipeline_executable_properties(&info) }) else { return };
    for (idx, ex) in execs.iter().enumerate() {
        let exec_info = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(idx as u32);
        let Ok(stats) = (unsafe { ext.get_pipeline_executable_statistics(&exec_info) }) else {
            continue;
        };
        let name = ex.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let parts: Vec<String> = stats
            .iter()
            .map(|s| {
                let k = s.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                let v = unsafe {
                    match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => format!("{}", s.value.b32 != 0),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => format!("{}", s.value.i64),
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => format!("{}", s.value.u64),
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{:.2}", s.value.f64),
                        _ => "?".to_string(),
                    }
                };
                format!("{k}={v}")
            })
            .collect();
        eprintln!(
            "[hamlet-vk] pipe-stats {label} stage={:?} sg={} name=\"{name}\" [{}]",
            ex.stages,
            ex.subgroup_size,
            parts.join(", ")
        );
        if let Some(dir) = dump_isa_dir() {
            let _ = std::fs::create_dir_all(dir);
            let fp = ext.fp();
            let mut count = 0u32;
            let res0 = unsafe { (fp.get_pipeline_executable_internal_representations_khr)(ext.device(), &exec_info, &mut count, std::ptr::null_mut()) };
            if res0 == vk::Result::SUCCESS && count > 0 {
                let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); count as usize];
                let res1 = unsafe { (fp.get_pipeline_executable_internal_representations_khr)(ext.device(), &exec_info, &mut count, reps.as_mut_ptr()) };
                if res1 == vk::Result::SUCCESS || res1 == vk::Result::INCOMPLETE {
                    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
                    for (rep, buf) in reps.iter_mut().zip(bufs.iter_mut()) {
                        if !buf.is_empty() {
                            rep.p_data = buf.as_mut_ptr() as *mut std::ffi::c_void;
                        }
                    }
                    let res2 = unsafe { (fp.get_pipeline_executable_internal_representations_khr)(ext.device(), &exec_info, &mut count, reps.as_mut_ptr()) };
                    if res2 == vk::Result::SUCCESS || res2 == vk::Result::INCOMPLETE {
                        let safe_lbl: String = label.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
                        for (r_idx, (rep, buf)) in reps.iter().zip(bufs.iter()).enumerate() {
                            let rname = rep.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                            let safe_rn: String = rname.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
                            if !buf.is_empty() {
                                let ext_str = if rep.is_text != 0 { "txt" } else { "bin" };
                                let path = dir.join(format!("{safe_lbl}_e{idx}_r{r_idx}_{safe_rn}.{ext_str}"));
                                let raw = &buf[..rep.data_size.min(buf.len())];
                                let data = if rep.is_text != 0 {
                                    raw.strip_suffix(&[0]).unwrap_or(raw)
                                } else {
                                    raw
                                };
                                let _ = std::fs::write(&path, data);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The mesh stage is enabled on this process's device (set by [`VkContext::new`]).
pub fn mesh_stage_enabled() -> bool {
    MESH_STAGE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Stages of the compiled pipelines' push-constant range and bindless descriptor bindings:
/// vertex, fragment, compute and, when enabled, mesh.
pub fn compiled_stages() -> vk::ShaderStageFlags {
    let base = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
    if mesh_stage_enabled() { base | vk::ShaderStageFlags::MESH_EXT } else { base }
}

/// Owned Vulkan 1.4 instance, logical device, queues, and extension function tables.
pub struct VkContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub debug_utils: Option<ash::ext::debug_utils::Instance>,
    pub debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    /// `HAMLET_ADDR_BINDING=1`: the messenger receiving address-binding reports.
    binding_messenger: Option<vk::DebugUtilsMessengerEXT>,
    pub validation: Arc<ValidationStats>,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue_families: QueueFamilies,
    pub graphics_queue: Arc<Mutex<vk::Queue>>,
    pub compute_queue: Arc<Mutex<vk::Queue>>,
    pub transfer_queue: Arc<Mutex<vk::Queue>>,
    /// Dedicated (or shared-mutex aliased) `VK_QUEUE_SPARSE_BINDING_BIT` queue for
    /// `vkQueueBindSparse` updates.
    pub sparse_queue: Arc<Mutex<vk::Queue>>,
    pub min_as_scratch_offset_alignment: u64,
    pub caps: DeviceCaps,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub ext_external_memory_host: ash::ext::external_memory_host::Device,
    pub ext_pageable_device_local_memory: Option<ash::ext::pageable_device_local_memory::Device>,
    pub ext_descriptor_buffer: Option<ash::ext::descriptor_buffer::Device>,
    pub khr_acceleration_structure: Option<ash::khr::acceleration_structure::Device>,
    pub amd_buffer_marker: Option<ash::amd::buffer_marker::Device>,
    /// `VK_EXT_mesh_shader` (`vkCmdDrawMeshTasks*EXT`) when [`DeviceCaps::has_mesh_shader`].
    pub ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    /// `VK_EXT_device_fault` (with `HAMLET_GPU_MARKERS=1` only).
    pub ext_device_fault: Option<ash::ext::device_fault::Device>,
    /// `VK_KHR_pipeline_executable_properties` (with `HAMLET_PIPE_STATS=1` only).
    pub khr_pipeline_executable_properties: Option<ash::khr::pipeline_executable_properties::Device>,
    pub debug_utils_device: Option<ash::ext::debug_utils::Device>,
    /// `true` when the surface + swapchain extensions were enabled ([`VkConfig::enable_presentation`]).
    pub presentation_enabled: bool,
    // Keep raw pointer alive for debug callback until Drop destroys messenger.
    validation_user_data: *mut ValidationStats,
}

unsafe impl Send for VkContext {}
unsafe impl Sync for VkContext {}

unsafe extern "system" fn vk_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    msg_type: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if callback_data.is_null() || user_data.is_null() {
        return vk::FALSE;
    }
    let stats = unsafe { &*(user_data as *const ValidationStats) };
    let data = unsafe { &*callback_data };
    if msg_type.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) && unsafe { addr_binding::record(data) } {
        return vk::FALSE;
    }
    if !severity.intersects(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        return vk::FALSE;
    }
    let msg = if data.p_message.is_null() {
        "<null>".to_string()
    } else {
        unsafe { CStr::from_ptr(data.p_message) }
            .to_string_lossy()
            .into_owned()
    };
    let id_name = if data.p_message_id_name.is_null() {
        "UNKNOWN"
    } else {
        unsafe { CStr::from_ptr(data.p_message_id_name) }
            .to_str()
            .unwrap_or("UNKNOWN")
    };

    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        stats.errors.fetch_add(1, Ordering::Relaxed);
        let formatted = format!("[VVL ERROR][{msg_type:?}][{id_name}] {msg}");
        eprintln!("{formatted}");
        stats.messages.lock().unwrap().push(formatted);
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        // Ignore third-party Vulkan loader messages about unrelated system overlay layers (OBS/RTSS/Galaxy).
        if id_name == "Loader Message" {
            return vk::FALSE;
        }
        stats.warnings.fetch_add(1, Ordering::Relaxed);
        let formatted = format!("[VVL WARN][{msg_type:?}][{id_name}] {msg}");
        eprintln!("{formatted}");
        stats.messages.lock().unwrap().push(formatted);
    }
    vk::FALSE
}

impl VkContext {
    pub fn new(config: &VkConfig) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("failed to load vulkan-1.dll")?;

        let available_layers = unsafe { entry.enumerate_instance_layer_properties() }?;
        let has_layer = |name: &CStr| {
            available_layers.iter().any(|l| {
                let ln = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
                ln == name
            })
        };

        let available_inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        let has_inst_ext = |name: &CStr| {
            available_inst_exts.iter().any(|e| {
                let en = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                en == name
            })
        };

        let mut layers: Vec<*const i8> = Vec::new();
        let validation_layer = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
        let use_validation = config.enable_validation && has_layer(&validation_layer);
        if config.enable_validation && !use_validation {
            bail!("VK_LAYER_KHRONOS_validation requested but not installed");
        }
        if use_validation {
            layers.push(validation_layer.as_ptr());
        }

        let mut inst_exts: Vec<*const i8> = Vec::new();
        let gpu_markers = std::env::var("HAMLET_GPU_MARKERS").is_ok_and(|v| v == "1");
        // `HAMLET_ADDR_BINDING=1` (diagnosis): `VK_EXT_device_address_binding_report` events,
        // delivered through a debug-utils messenger created after the device.
        let addr_binding = std::env::var("HAMLET_ADDR_BINDING").is_ok_and(|v| v == "1");
        let use_debug_utils = (use_validation || addr_binding) && has_inst_ext(ash::ext::debug_utils::NAME);
        if use_debug_utils {
            inst_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if has_inst_ext(ash::khr::get_physical_device_properties2::NAME) {
            inst_exts.push(ash::khr::get_physical_device_properties2::NAME.as_ptr());
        }
        if config.enable_presentation {
            for name in [ash::khr::surface::NAME, ash::khr::win32_surface::NAME] {
                if !has_inst_ext(name) {
                    bail!("presentation requested but instance extension {name:?} is unavailable");
                }
                inst_exts.push(name.as_ptr());
            }
        }

        let app_name = CString::new(config.app_name.as_str())?;
        let engine_name = CString::new("Hamlet")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::make_api_version(0, 1, 4, 0));

        let validation = Arc::new(ValidationStats::default());
        let validation_user_data = Arc::as_ptr(&validation) as *mut ValidationStats;

        let mut debug_create_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(vk_debug_callback))
            .user_data(validation_user_data as *mut c_void);

        let sync_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_enables);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&inst_exts);

        if use_debug_utils {
            create_info = create_info.push_next(&mut debug_create_info);
        }
        if use_validation && config.enable_sync_validation {
            create_info = create_info.push_next(&mut validation_features);
        }

        let instance = unsafe { entry.create_instance(&create_info, None) }
            .context("vkCreateInstance failed")?;

        let (debug_utils, debug_messenger) = if use_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messenger = unsafe { loader.create_debug_utils_messenger(&debug_create_info, None) }
                .context("vkCreateDebugUtilsMessengerEXT failed")?;
            (Some(loader), Some(messenger))
        } else {
            (None, None)
        };

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .context("vkEnumeratePhysicalDevices failed")?;
        if physical_devices.is_empty() {
            bail!("No Vulkan physical devices found");
        }
        let physical_device = *physical_devices
            .get(config.preferred_gpu_index)
            .ok_or_else(|| anyhow!("GPU index {} out of range", config.preferred_gpu_index))?;

        let dev_exts_avail =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }?;
        let has_dev_ext = |name: &CStr| {
            dev_exts_avail.iter().any(|e| {
                let en = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                en == name
            })
        };

        // Query properties chain
        let mut host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut vk13_props = vk::PhysicalDeviceVulkan13Properties::default();
        let mut vk11_props = vk::PhysicalDeviceVulkan11Properties::default();
        let mut desc_buf_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();

        let has_external_memory_host = has_dev_ext(ash::ext::external_memory_host::NAME);
        let has_pageable = has_dev_ext(ash::ext::pageable_device_local_memory::NAME)
            && has_dev_ext(ash::ext::memory_priority::NAME);
        let has_memory_budget = has_dev_ext(ash::ext::memory_budget::NAME);
        let has_descriptor_buffer =
            config.enable_descriptor_buffer && has_dev_ext(ash::ext::descriptor_buffer::NAME);
        let has_ray_query = config.enable_ray_query
            && has_dev_ext(ash::khr::ray_query::NAME)
            && has_dev_ext(ash::khr::acceleration_structure::NAME)
            && has_dev_ext(ash::khr::deferred_host_operations::NAME);
        let has_float_controls2 = has_dev_ext(ash::khr::shader_float_controls2::NAME);
        let has_buffer_marker = has_dev_ext(ash::amd::buffer_marker::NAME);
        // `VK_EXT_device_fault` only with the device-loss breadcrumbs (`HAMLET_GPU_MARKERS=1`).
        let has_device_fault = gpu_markers && has_dev_ext(ash::ext::device_fault::NAME);
        // `VK_EXT_device_address_binding_report` (same switch, and only with the messenger).
        let has_binding_report = addr_binding && use_debug_utils && has_dev_ext(ash::ext::device_address_binding_report::NAME);
        let has_maintenance5_ext = has_dev_ext(ash::khr::maintenance5::NAME);
        let has_mesh_ext = config.enable_mesh_shader
            && !std::env::var("HAMLET_MESH").is_ok_and(|v| v == "0")
            && has_dev_ext(ash::ext::mesh_shader::NAME);

        // Fragment quad ops of the single-lane replica model (m6 prep K R6 / R7).
        let has_quad_control_ext = has_dev_ext(ash::khr::shader_quad_control::NAME)
            && has_dev_ext(ash::khr::shader_maximal_reconvergence::NAME);
        let has_image_int64_atomics_ext = has_dev_ext(ash::ext::shader_image_atomic_int64::NAME);
        let has_pipe_exec_ext = (config.enable_pipeline_executable_properties || pipe_stats_enabled())
            && has_dev_ext(ash::khr::pipeline_executable_properties::NAME);
        // Supported features, so optional ones are only enabled where the GPU reports them.
        let (sup_core, sup12, sup_subgroup_size_control, sup_maintenance5, sup_mesh, sup_quad, sup_image_int64_atomics, sup_pipe_exec, sup_as_uab) = {
            let mut sup12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut sup13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut sup_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
            let mut sup_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            let mut sup_qc = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
            let mut sup_mr = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
            let mut sup_i64_img = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
            let mut sup_pe = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
            let mut sup_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sup12).push_next(&mut sup13);
            if has_quad_control_ext {
                f2 = f2.push_next(&mut sup_qc).push_next(&mut sup_mr);
            }
            if has_maintenance5_ext {
                f2 = f2.push_next(&mut sup_m5);
            }
            if has_mesh_ext {
                f2 = f2.push_next(&mut sup_mesh);
            }
            if has_image_int64_atomics_ext {
                f2 = f2.push_next(&mut sup_i64_img);
            }
            if has_pipe_exec_ext {
                f2 = f2.push_next(&mut sup_pe);
            }
            if has_ray_query {
                f2 = f2.push_next(&mut sup_as);
            }
            unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            let core = f2.features;
            let quad = sup_qc.shader_quad_control == vk::TRUE && sup_mr.shader_maximal_reconvergence == vk::TRUE;
            (
                core,
                sup12,
                sup13.subgroup_size_control == vk::TRUE,
                sup_m5.maintenance5 == vk::TRUE,
                sup_mesh.mesh_shader == vk::TRUE,
                quad,
                sup_i64_img.shader_image_int64_atomics == vk::TRUE,
                sup_pe.pipeline_executable_info == vk::TRUE,
                sup_as.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE,
            )
        };
        let has_as_update_after_bind = has_ray_query && sup_as_uab;
        let has_image_int64_atomics = has_image_int64_atomics_ext && sup_image_int64_atomics;
        let has_pipeline_executable_properties = has_pipe_exec_ext && sup_pipe_exec;
        if pipe_stats_enabled() {
            PIPE_STATS_ACTIVE.store(has_pipeline_executable_properties, std::sync::atomic::Ordering::Relaxed);
        }
        let has_quad_control = has_quad_control_ext && sup_quad;
        if !has_quad_control {
            eprintln!("[hamlet-vk] shaderQuadControl / shaderMaximalReconvergence unavailable: quad-mode pixel shaders will fail to build");
        }
        let on = |b: vk::Bool32| b == vk::TRUE;
        let has_bindless = on(sup12.descriptor_indexing)
            && on(sup12.runtime_descriptor_array)
            && on(sup12.descriptor_binding_partially_bound)
            && on(sup12.descriptor_binding_sampled_image_update_after_bind)
            && on(sup12.descriptor_binding_storage_image_update_after_bind);
        let has_bc_textures = on(sup_core.texture_compression_bc);
        let has_maintenance5 = has_maintenance5_ext && sup_maintenance5;
        let has_geometry_shader = on(sup_core.geometry_shader);
        let has_update_unused_while_pending = has_bindless && on(sup12.descriptor_binding_update_unused_while_pending);

        if !has_external_memory_host {
            bail!("Required extension VK_EXT_external_memory_host is not supported on GPU0");
        }

        let base_props = {
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut host_mem_props)
                .push_next(&mut subgroup_props)
                .push_next(&mut vk13_props)
                .push_next(&mut vk11_props);
            if has_descriptor_buffer {
                props2 = props2.push_next(&mut desc_buf_props);
            }
            if has_ray_query {
                props2 = props2.push_next(&mut accel_props);
            }
            if has_mesh_ext {
                props2 = props2.push_next(&mut mesh_props);
            }
            unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
            props2.properties
        };
        let min_as_scratch_offset_alignment = if has_ray_query {
            (accel_props.min_acceleration_structure_scratch_offset_alignment as u64).max(16)
        } else {
            256
        };

        // The mesh lowering runs waves on subgroups of exactly 64 (ballots, EXEC masks).
        let has_mesh_shader = has_mesh_ext
            && sup_mesh
            && subgroup_props.supported_stages.contains(vk::ShaderStageFlags::MESH_EXT)
            && vk13_props.required_subgroup_size_stages.contains(vk::ShaderStageFlags::MESH_EXT)
            && vk13_props.max_subgroup_size >= 64
            && vk13_props.min_subgroup_size <= 64;
        if has_mesh_ext && !has_mesh_shader {
            eprintln!(
                "[hamlet-vk] VK_EXT_mesh_shader present but not usable (meshShader={sup_mesh}, subgroup stages {:?}, required-size stages {:?})",
                subgroup_props.supported_stages, vk13_props.required_subgroup_size_stages
            );
        }
        MESH_STAGE.store(has_mesh_shader, std::sync::atomic::Ordering::Relaxed);
        let has_frag_sub32 = vk13_props
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::FRAGMENT)
            && vk13_props.min_subgroup_size <= 32
            && vk13_props.max_subgroup_size >= 32;
        crate::pipeline::FRAGMENT_SUBGROUP32.store(has_frag_sub32, Ordering::Relaxed);
        eprintln!(
            "[hamlet-vk] fragment_wave32={has_frag_sub32} (HAMLET_PS_WAVE32!=0)"
        );
        let required_subgroup32_stages = required_subgroup32_stages(
            sup_subgroup_size_control,
            vk13_props.required_subgroup_size_stages,
            vk13_props.min_subgroup_size,
            vk13_props.max_subgroup_size,
            has_mesh_shader,
        );
        eprintln!(
            "[hamlet-vk] required subgroup size 32: mesh={} compute={} (subgroupSizeControl={sup_subgroup_size_control}, requiredSubgroupSizeStages={:?}, minSubgroupSize={}, maxSubgroupSize={})",
            required_subgroup32_stages.contains(vk::ShaderStageFlags::MESH_EXT),
            required_subgroup32_stages.contains(vk::ShaderStageFlags::COMPUTE),
            vk13_props.required_subgroup_size_stages,
            vk13_props.min_subgroup_size,
            vk13_props.max_subgroup_size,
        );
        crate::pipeline::DEPTH_CLAMP.store(on(sup_core.depth_clamp), std::sync::atomic::Ordering::Relaxed);
        crate::pipeline::DEPTH_BIAS_CLAMP.store(on(sup_core.depth_bias_clamp), std::sync::atomic::Ordering::Relaxed);
        crate::pipeline::DEPTH_BOUNDS.store(on(sup_core.depth_bounds), std::sync::atomic::Ordering::Relaxed);
        crate::pipeline::FILL_MODE_NON_SOLID.store(on(sup_core.fill_mode_non_solid), std::sync::atomic::Ordering::Relaxed);
        crate::pipeline::DUAL_SRC_BLEND.store(on(sup_core.dual_src_blend), std::sync::atomic::Ordering::Relaxed);
        let use_eds = !std::env::var("HAMLET_EDS").is_ok_and(|v| v == "0")
            && base_props.api_version >= vk::API_VERSION_1_3;
        crate::pipeline::EDS_ENABLED.store(use_eds, std::sync::atomic::Ordering::Relaxed);
        let device_name = unsafe { CStr::from_ptr(base_props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let has_sparse_binding = on(sup_core.sparse_binding);
        let has_sparse_residency_buffer = has_sparse_binding && on(sup_core.sparse_residency_buffer);
        let has_sparse_residency_aliased = has_sparse_binding && on(sup_core.sparse_residency_aliased);
        let residency_non_resident_strict =
            on(base_props.sparse_properties.residency_non_resident_strict);
        let sparse_address_space_size = base_props.limits.sparse_address_space_size;

        let mut caps = DeviceCaps {
            device_name,
            api_version: base_props.api_version,
            driver_version: base_props.driver_version,
            timestamp_period_ns: base_props.limits.timestamp_period,
            max_buffer_size: vk13_props.max_buffer_size,
            max_memory_allocation_size: vk11_props.max_memory_allocation_size,
            min_imported_host_pointer_alignment: host_mem_props.min_imported_host_pointer_alignment,
            min_subgroup_size: vk13_props.min_subgroup_size,
            max_subgroup_size: vk13_props.max_subgroup_size,
            default_subgroup_size: subgroup_props.subgroup_size,
            max_compute_shared_memory_size: base_props.limits.max_compute_shared_memory_size,
            descriptor_buffer_offset_alignment: desc_buf_props.descriptor_buffer_offset_alignment,
            storage_buffer_descriptor_size: desc_buf_props.storage_buffer_descriptor_size,
            sampled_image_descriptor_size: desc_buf_props.sampled_image_descriptor_size,
            acceleration_structure_descriptor_size: desc_buf_props
                .acceleration_structure_descriptor_size,
            has_external_memory_host,
            has_pageable_device_local_memory: has_pageable,
            has_memory_budget,
            has_descriptor_buffer,
            has_ray_query,
            has_as_update_after_bind,
            has_float_controls2,
            has_buffer_marker,
            has_bindless,
            has_bc_textures,
            has_maintenance5,
            has_geometry_shader,
            has_update_unused_while_pending,
            has_sampler_anisotropy: on(sup_core.sampler_anisotropy),
            has_sampler_filter_minmax: on(sup12.sampler_filter_minmax),
            has_sampler_mirror_clamp_to_edge: on(sup12.sampler_mirror_clamp_to_edge),
            has_storage_image_multisample: on(sup_core.shader_storage_image_multisample),
            has_multi_draw_indirect: on(sup_core.multi_draw_indirect) && on(sup_core.draw_indirect_first_instance),
            has_draw_indirect_count: on(sup12.draw_indirect_count),
            has_mesh_shader,
            max_mesh_work_group_count: mesh_props.max_mesh_work_group_count,
            max_mesh_work_group_total_count: mesh_props.max_mesh_work_group_total_count,
            has_clip_distance: on(sup_core.shader_clip_distance),
            has_image_int64_atomics,
            has_occlusion_query_precise: on(sup_core.occlusion_query_precise),
            has_pipeline_executable_properties,
            has_fragment_subgroup32: has_frag_sub32,
            required_subgroup32_stages,
            has_sparse_va: false,
            sparse_address_space_size,
            residency_non_resident_strict,
            sparse_buffer_alignment: 0,
            sparse_buffer_memory_type_bits: 0,
        };

        // Queue family selection: Direct (Graphics+Compute), Async Compute, DMA Transfer, Sparse Bind
        let qf_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let (queue_families, has_sparse_queue) = select_queue_families(&qf_props)?;
        let QueueFamilies {
            graphics_compute,
            async_compute,
            dma_transfer,
            sparse_bind,
        } = queue_families;

        let mut unique_families = vec![graphics_compute];
        if !unique_families.contains(&async_compute) {
            unique_families.push(async_compute);
        }
        if !unique_families.contains(&dma_transfer) {
            unique_families.push(dma_transfer);
        }
        if !unique_families.contains(&sparse_bind) {
            unique_families.push(sparse_bind);
        }
        let priorities = [1.0f32];
        let queue_create_infos: Vec<_> = unique_families
            .iter()
            .map(|&qf| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(qf)
                    .queue_priorities(&priorities)
            })
            .collect();

        // Build enabled device extensions list
        let mut dev_exts: Vec<*const i8> = vec![ash::ext::external_memory_host::NAME.as_ptr()];
        if has_pageable {
            dev_exts.push(ash::ext::memory_priority::NAME.as_ptr());
            dev_exts.push(ash::ext::pageable_device_local_memory::NAME.as_ptr());
        }
        if has_memory_budget {
            dev_exts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if has_descriptor_buffer {
            dev_exts.push(ash::ext::descriptor_buffer::NAME.as_ptr());
        }
        if has_ray_query {
            dev_exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
            dev_exts.push(ash::khr::ray_query::NAME.as_ptr());
            dev_exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
        }
        if has_float_controls2 {
            dev_exts.push(ash::khr::shader_float_controls2::NAME.as_ptr());
        }
        if has_buffer_marker {
            dev_exts.push(ash::amd::buffer_marker::NAME.as_ptr());
        }
        if has_device_fault {
            dev_exts.push(ash::ext::device_fault::NAME.as_ptr());
        }
        if has_binding_report {
            dev_exts.push(ash::ext::device_address_binding_report::NAME.as_ptr());
        }
        if has_maintenance5 {
            dev_exts.push(ash::khr::maintenance5::NAME.as_ptr());
        }
        if has_mesh_shader {
            dev_exts.push(ash::ext::mesh_shader::NAME.as_ptr());
        }
        if has_quad_control {
            dev_exts.push(ash::khr::shader_quad_control::NAME.as_ptr());
            dev_exts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        if has_image_int64_atomics {
            dev_exts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
        }
        if has_pipeline_executable_properties {
            dev_exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
        }
        if config.enable_presentation {
            if !has_dev_ext(ash::khr::swapchain::NAME) {
                bail!("presentation requested but VK_KHR_swapchain is unavailable on GPU0");
            }
            dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }

        // Feature chain
        // Optional core features used by compiled RDNA 2 graphics/compute pipelines.
        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_int16(on(sup_core.shader_int16))
            .texture_compression_bc(has_bc_textures)
            .shader_sampled_image_array_dynamic_indexing(on(
                sup_core.shader_sampled_image_array_dynamic_indexing,
            ))
            .shader_storage_image_array_dynamic_indexing(on(
                sup_core.shader_storage_image_array_dynamic_indexing,
            ))
            .shader_storage_image_read_without_format(on(
                sup_core.shader_storage_image_read_without_format,
            ))
            .shader_storage_image_write_without_format(on(
                sup_core.shader_storage_image_write_without_format,
            ))
            .shader_storage_image_multisample(on(sup_core.shader_storage_image_multisample))
            .shader_image_gather_extended(on(sup_core.shader_image_gather_extended))
            // `image_sample_*_cl` lowers to the SPIR-V `MinLod` operand.
            .shader_resource_min_lod(on(sup_core.shader_resource_min_lod))
            .image_cube_array(on(sup_core.image_cube_array))
            .vertex_pipeline_stores_and_atomics(on(sup_core.vertex_pipeline_stores_and_atomics))
            .fragment_stores_and_atomics(on(sup_core.fragment_stores_and_atomics))
            .independent_blend(on(sup_core.independent_blend))
            .dual_src_blend(on(sup_core.dual_src_blend))
            .sampler_anisotropy(on(sup_core.sampler_anisotropy))
            .multi_draw_indirect(on(sup_core.multi_draw_indirect))
            .draw_indirect_first_instance(on(sup_core.draw_indirect_first_instance))
            .geometry_shader(has_geometry_shader)
            .multi_viewport(on(sup_core.multi_viewport))
            .shader_clip_distance(on(sup_core.shader_clip_distance))
            // Prep H fixed-function state (depth clamp / bias clamp / bounds, wireframe).
            .depth_clamp(on(sup_core.depth_clamp))
            .depth_bias_clamp(on(sup_core.depth_bias_clamp))
            .depth_bounds(on(sup_core.depth_bounds))
            .fill_mode_non_solid(on(sup_core.fill_mode_non_solid))
            .occlusion_query_precise(on(sup_core.occlusion_query_precise))
            // Phase M7-V2: 32 × 2 GiB hardware sparse VA chunk array (ADR 0002).
            .sparse_binding(has_sparse_binding)
            .sparse_residency_buffer(has_sparse_residency_buffer)
            .sparse_residency_aliased(has_sparse_residency_aliased);
        // `BuiltIn BaseInstance` in vertex modules that read the instance id (m6 p3lb): the
        // hardware instance id excludes the first instance, Vulkan's `InstanceIndex` does not.
        let mut vk11_features = {
            let mut sup11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sup11);
            unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            if !on(sup11.shader_draw_parameters) {
                bail!("Required feature shaderDrawParameters is not supported on GPU0");
            }
            let spv_fast = std::env::var("HAMLET_SPV_FAST").map(|v| v != "0").unwrap_or(true);
            if spv_fast
                && (!on(sup_core.shader_int16)
                    || !on(sup12.shader_int8)
                    || !on(sup11.storage_buffer16_bit_access)
                    || !on(sup12.storage_buffer8_bit_access))
            {
                bail!(
                    "Required features shaderInt8 / shaderInt16 / storageBuffer8BitAccess / storageBuffer16BitAccess are not supported on GPU0 (set HAMLET_SPV_FAST=0 for atomic fallback)"
                );
            }
            vk::PhysicalDeviceVulkan11Features::default()
                .shader_draw_parameters(true)
                .storage_buffer16_bit_access(on(sup11.storage_buffer16_bit_access))
        };
        let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .scalar_block_layout(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .shader_storage_buffer_array_non_uniform_indexing(true)
            .descriptor_binding_partially_bound(on(sup12.descriptor_binding_partially_bound))
            .descriptor_binding_sampled_image_update_after_bind(on(
                sup12.descriptor_binding_sampled_image_update_after_bind,
            ))
            .descriptor_binding_storage_image_update_after_bind(on(
                sup12.descriptor_binding_storage_image_update_after_bind,
            ))
            .descriptor_binding_update_unused_while_pending(has_update_unused_while_pending)
            .shader_sampled_image_array_non_uniform_indexing(on(
                sup12.shader_sampled_image_array_non_uniform_indexing,
            ))
            .shader_storage_image_array_non_uniform_indexing(on(
                sup12.shader_storage_image_array_non_uniform_indexing,
            ))
            .shader_int8(on(sup12.shader_int8))
            .storage_buffer8_bit_access(on(sup12.storage_buffer8_bit_access))
            .draw_indirect_count(on(sup12.draw_indirect_count))
            .sampler_filter_minmax(on(sup12.sampler_filter_minmax))
            .sampler_mirror_clamp_to_edge(on(sup12.sampler_mirror_clamp_to_edge))
            .shader_output_layer(on(sup12.shader_output_layer))
            .shader_output_viewport_index(on(sup12.shader_output_viewport_index));
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true)
            .maintenance4(true)
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
        let mut mem_priority_features =
            vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        let mut pageable_features =
            vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default()
                .pageable_device_local_memory(true);
        let mut desc_buf_features =
            vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut accel_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true)
            .descriptor_binding_acceleration_structure_update_after_bind(has_as_update_after_bind);
        let mut ray_query_features =
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut float_controls2_features =
            vk::PhysicalDeviceShaderFloatControls2FeaturesKHR::default()
                .shader_float_controls2(true);
        let mut maintenance5_features =
            vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);

        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .features(core_features)
            .push_next(&mut vk11_features)
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features);
        if has_pageable {
            features2 = features2
                .push_next(&mut mem_priority_features)
                .push_next(&mut pageable_features);
        }
        if has_descriptor_buffer {
            features2 = features2.push_next(&mut desc_buf_features);
        }
        if has_ray_query {
            features2 = features2
                .push_next(&mut accel_features)
                .push_next(&mut ray_query_features);
        }
        if has_float_controls2 {
            features2 = features2.push_next(&mut float_controls2_features);
        }
        if has_maintenance5 {
            features2 = features2.push_next(&mut maintenance5_features);
        }
        let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if has_device_fault {
            features2 = features2.push_next(&mut fault_features);
        }
        let mut mesh_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);
        if has_mesh_shader {
            features2 = features2.push_next(&mut mesh_features);
        }
        let mut quad_features = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
        let mut reconv_features =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        if has_quad_control {
            features2 = features2.push_next(&mut quad_features).push_next(&mut reconv_features);
        }
        let mut binding_features = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default().report_address_binding(true);
        if has_binding_report {
            features2 = features2.push_next(&mut binding_features);
        }
        let mut image_int64_atomics_features =
            vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default().shader_image_int64_atomics(true);
        if has_image_int64_atomics {
            features2 = features2.push_next(&mut image_int64_atomics_features);
        }
        let mut pipe_exec_features =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        if has_pipeline_executable_properties {
            features2 = features2.push_next(&mut pipe_exec_features);
        }

        let dev_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut features2);

        let device = unsafe { instance.create_device(physical_device, &dev_create_info, None) }
            .context("vkCreateDevice failed")?;
        // Binding reports only reach a messenger that asks for them; creating it after the
        // device (which has the extension) keeps it separate from the validation messenger.
        let binding_messenger = match (&debug_utils, has_binding_report) {
            (Some(du), true) => {
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                            | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                    )
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
                    .pfn_user_callback(Some(vk_debug_callback))
                    .user_data(validation_user_data as *mut c_void);
                unsafe { du.create_debug_utils_messenger(&info, None) }.ok()
            }
            _ => None,
        };
        addr_binding::set_enabled(binding_messenger.is_some());
        if binding_messenger.is_some() {
            eprintln!("[hamlet-vk] VK_EXT_device_address_binding_report on");
        }

        let graphics_queue = Arc::new(Mutex::new(unsafe {
            device.get_device_queue(graphics_compute, 0)
        }));
        let compute_queue = if async_compute == graphics_compute {
            Arc::clone(&graphics_queue)
        } else {
            Arc::new(Mutex::new(unsafe {
                device.get_device_queue(async_compute, 0)
            }))
        };
        let transfer_queue = if dma_transfer == graphics_compute {
            Arc::clone(&graphics_queue)
        } else if dma_transfer == async_compute {
            Arc::clone(&compute_queue)
        } else {
            Arc::new(Mutex::new(unsafe {
                device.get_device_queue(dma_transfer, 0)
            }))
        };
        let sparse_queue = if sparse_bind == graphics_compute {
            Arc::clone(&graphics_queue)
        } else if sparse_bind == async_compute {
            Arc::clone(&compute_queue)
        } else if sparse_bind == dma_transfer {
            Arc::clone(&transfer_queue)
        } else {
            Arc::new(Mutex::new(unsafe {
                device.get_device_queue(sparse_bind, 0)
            }))
        };

        // Verify sparse buffer alignment (must match 64 KiB GUEST_PAGE_SIZE) against a probe
        // 2 GiB sparse buffer matching the real Sparse VA Chunk flags/usage (no memory bound).
        let sparse_caps_pre_align = has_sparse_binding
            && has_sparse_residency_buffer
            && has_sparse_residency_aliased
            && residency_non_resident_strict
            && vk13_props.max_buffer_size >= page_table::SPARSE_CHUNK_BYTES
            && sparse_address_space_size >= page_table::GUEST_SPACE_BYTES
            && has_sparse_queue;
        let (sparse_buffer_alignment, sparse_buffer_memory_type_bits) = if sparse_caps_pre_align {
            let probe_info = vk::BufferCreateInfo::default()
                .flags(
                    vk::BufferCreateFlags::SPARSE_BINDING
                        | vk::BufferCreateFlags::SPARSE_RESIDENCY
                        | vk::BufferCreateFlags::SPARSE_ALIASED,
                )
                .size(page_table::SPARSE_CHUNK_BYTES)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::INDIRECT_BUFFER,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            match unsafe { device.create_buffer(&probe_info, None) } {
                Ok(buf) => {
                    let req = unsafe { device.get_buffer_memory_requirements(buf) };
                    unsafe { device.destroy_buffer(buf, None) };
                    (req.alignment, req.memory_type_bits)
                }
                Err(err) => {
                    eprintln!("[hamlet-vk] sparse buffer alignment probe failed: {err:?}");
                    (0, 0)
                }
            }
        } else {
            (0, 0)
        };
        caps.sparse_buffer_alignment = sparse_buffer_alignment;
        caps.sparse_buffer_memory_type_bits = sparse_buffer_memory_type_bits;
        caps.has_sparse_va =
            sparse_caps_pre_align && sparse_buffer_alignment == page_table::GUEST_PAGE_SIZE;
        eprintln!(
            "[hamlet-vk] sparse_va_caps={} (strict={}, align={}, addr_space={} GiB, sparse_qf={}, HAMLET_SPARSE_VA={})",
            caps.has_sparse_va,
            caps.residency_non_resident_strict,
            caps.sparse_buffer_alignment,
            caps.sparse_address_space_size >> 30,
            queue_families.sparse_bind,
            sparse_va_enabled() as u8
        );

        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let ext_external_memory_host =
            ash::ext::external_memory_host::Device::new(&instance, &device);
        let ext_pageable_device_local_memory = has_pageable
            .then(|| ash::ext::pageable_device_local_memory::Device::new(&instance, &device));
        let ext_descriptor_buffer = has_descriptor_buffer
            .then(|| ash::ext::descriptor_buffer::Device::new(&instance, &device));
        let khr_acceleration_structure = has_ray_query
            .then(|| ash::khr::acceleration_structure::Device::new(&instance, &device));
        let ext_mesh_shader = has_mesh_shader.then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
        let amd_buffer_marker =
            has_buffer_marker.then(|| ash::amd::buffer_marker::Device::new(&instance, &device));
        let ext_device_fault = has_device_fault.then(|| ash::ext::device_fault::Device::new(&instance, &device));
        let khr_pipeline_executable_properties = has_pipeline_executable_properties
            .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
        if has_pipeline_executable_properties && pipe_stats_enabled() {
            eprintln!("[hamlet-vk] VK_KHR_pipeline_executable_properties enabled (HAMLET_PIPE_STATS=1)");
        }
        let debug_utils_device =
            use_debug_utils.then(|| ash::ext::debug_utils::Device::new(&instance, &device));

        Ok(Self {
            entry,
            instance,
            debug_utils,
            debug_messenger,
            binding_messenger,
            validation,
            physical_device,
            device,
            queue_families,
            graphics_queue,
            compute_queue,
            transfer_queue,
            sparse_queue,
            min_as_scratch_offset_alignment,
            caps,
            memory_properties,
            ext_external_memory_host,
            ext_pageable_device_local_memory,
            ext_descriptor_buffer,
            khr_acceleration_structure,
            amd_buffer_marker,
            ext_mesh_shader,
            ext_device_fault,
            khr_pipeline_executable_properties,
            debug_utils_device,
            presentation_enabled: config.enable_presentation,
            validation_user_data,
        })
    }

    /// Canonical hardware sparse VA activation predicate shared across `D3D12XRuntime`,
    /// `VkPageTable`, `VkPresenter`, and `hamlet-cli warm`.
    ///
    /// Returns `true` iff `requested`, the device passes all hardware sparse VA capability &
    /// alignment checks (`has_sparse_va`), AND `VramMirrorPool` can back sparse chunks with
    /// compatible native `VkDeviceMemory` (`Rebar` + `Spill`, per
    /// `VUID-VkBufferCreateInfo-pNext-00920`) given `mirror_enabled`.
    pub fn sparse_va_can_activate(&self, requested: bool, mirror_enabled: bool) -> bool {
        requested
            && self.caps.has_sparse_va
            && crate::vram_mirror::VramMirrorPool::supports_sparse_va_with_flag(self, mirror_enabled)
    }

    /// Evaluate the canonical hardware sparse VA activation predicate and log a fallback warning
    /// **at most once per process** when `requested && !active`.
    pub fn resolve_sparse_va_mode(&self, requested: bool, mirror_enabled: bool) -> bool {
        let mirror_ok =
            crate::vram_mirror::VramMirrorPool::supports_sparse_va_with_flag(self, mirror_enabled);
        let active = requested && self.caps.has_sparse_va && mirror_ok;
        if requested && !active {
            log_sparse_va_fallback_once(self.caps.has_sparse_va, mirror_ok);
        }
        active
    }

    /// `true` when hardware sparse VA should activate on this device under the current
    /// `HAMLET_SPARSE_VA` environment variable and `vram_mirror_enabled` flag.
    pub fn sparse_va_active(&self, vram_mirror_enabled: bool) -> bool {
        self.sparse_va_can_activate(sparse_va_enabled(), vram_mirror_enabled)
    }

    /// Find the first memory type matching `type_bits` and all `required` flags,
    /// preferring types that also avoid `avoid` flags.
    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        let count = self.memory_properties.memory_type_count as usize;
        // First pass: satisfy required and avoid.
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                let flags = self.memory_properties.memory_types[i].property_flags;
                if flags.contains(required) && !flags.intersects(avoid) {
                    return Ok(i as u32);
                }
            }
        }
        // Fallback: satisfy required only.
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                let flags = self.memory_properties.memory_types[i].property_flags;
                if flags.contains(required) {
                    return Ok(i as u32);
                }
            }
        }
        bail!("No suitable memory type for bits=0x{type_bits:x}, required={required:?}")
    }

    /// Query current heap usage and budget via `VK_EXT_memory_budget`.
    pub fn query_memory_budget(&self) -> Vec<(u64, u64, vk::MemoryHeapFlags)> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem_props = {
            let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.physical_device, &mut props2);
            }
            props2.memory_properties
        };
        let count = mem_props.memory_heap_count as usize;
        (0..count)
            .map(|i| {
                (
                    budget.heap_usage[i],
                    budget.heap_budget[i],
                    mem_props.memory_heaps[i].flags,
                )
            })
            .collect()
    }

    /// Format per-heap `(usage/budget MiB)` strings tagged with `DEVICE_LOCAL` vs `HOST` flags so
    /// VRAM and System RAM heaps are unambiguous in telemetry (`vk_heaps_mib`).
    pub fn format_memory_heaps_mib(&self) -> Vec<String> {
        self.query_memory_budget()
            .into_iter()
            .map(|(u, b, flags)| {
                let kind = if flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    "DEVICE_LOCAL"
                } else {
                    "HOST"
                };
                format!("{kind}:{}/{}", u >> 20, b >> 20)
            })
            .collect()
    }

    /// Create a compute shader stage explicitly requesting native hardware Wave64.
    pub fn compute_stage_wave64<'a>(
        module: vk::ShaderModule,
        entry_name: &'a CStr,
        subgroup_info: &'a mut vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'a>,
    ) -> vk::PipelineShaderStageCreateInfo<'a> {
        *subgroup_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(64);
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry_name)
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .push_next(subgroup_info)
    }

    /// Submit a single command buffer on the specified queue (externally synchronized via Mutex) and wait.
    pub fn submit_and_wait(&self, queue: &Mutex<vk::Queue>, cmd: vk::CommandBuffer) -> Result<()> {
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_info)];
        let res = {
            let q = queue.lock().unwrap();
            unsafe { self.device.queue_submit2(*q, &submit, fence) }
        };
        if let Err(e) = res {
            unsafe { self.device.destroy_fence(fence, None) };
            return Err(e.into());
        }
        let wait_res = unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) };
        unsafe { self.device.destroy_fence(fence, None) };
        wait_res.context("vkWaitForFences failed")?;
        Ok(())
    }

    /// Set a human-readable Vulkan debug object name when debug_utils is active.
    pub fn set_object_name<T: vk::Handle>(&self, handle: T, name: &str) {
        if let Some(ref du) = self.debug_utils_device {
            if let Ok(cname) = CString::new(name) {
                let info = vk::DebugUtilsObjectNameInfoEXT::default()
                    .object_handle(handle)
                    .object_name(&cname);
                let _ = unsafe { du.set_debug_utils_object_name(&info) };
            }
        }
    }
}

impl VkContext {
    /// After a device loss: the faulting addresses and vendor codes from `VK_EXT_device_fault`
    /// (one line each; nothing without the extension).
    pub fn report_device_fault(&self) -> Vec<u64> {
        let Some(f) = &self.ext_device_fault else { return Vec::new() };
        let get = f.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let r = unsafe { get(self.device.handle(), &mut counts, std::ptr::null_mut()) };
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            eprintln!("[hamlet-vk] device fault: query failed ({r:?})");
            return Vec::new();
        }
        let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: if addrs.is_empty() { std::ptr::null_mut() } else { addrs.as_mut_ptr() },
            p_vendor_infos: if vendors.is_empty() { std::ptr::null_mut() } else { vendors.as_mut_ptr() },
            ..Default::default()
        };
        let r = unsafe { get(self.device.handle(), &mut counts, &mut info) };
        let desc = info.description_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        eprintln!("[hamlet-vk] device fault ({r:?}): \"{desc}\" addresses={} vendor={}", counts.address_info_count, counts.vendor_info_count);
        for a in addrs.iter().take(counts.address_info_count as usize) {
            eprintln!("[hamlet-vk]   fault address {:?} 0x{:x} (precision 0x{:x})", a.address_type, a.reported_address, a.address_precision);
        }
        for v in vendors.iter().take(counts.vendor_info_count as usize) {
            let d = v.description_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            eprintln!("[hamlet-vk]   vendor \"{d}\" code=0x{:x} data=0x{:x}", v.vendor_fault_code, v.vendor_fault_data);
        }
        addrs.iter().take(counts.address_info_count as usize).map(|a| a.reported_address).collect()
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            if let (Some(du), Some(m)) = (&self.debug_utils, self.debug_messenger) {
                du.destroy_debug_utils_messenger(m, None);
            }
            if let (Some(du), Some(m)) = (&self.debug_utils, self.binding_messenger) {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
        let _ = self.validation_user_data;
    }
}

#[cfg(test)]
mod sparse_caps_tests {
    use super::*;

    #[test]
    fn parse_sparse_va_env_defaults_on_and_respects_falsy_values() {
        assert!(parse_sparse_va_env(None));
        assert!(parse_sparse_va_env(Some("")));
        assert!(parse_sparse_va_env(Some("1")));
        assert!(parse_sparse_va_env(Some(" 1 ")));
        assert!(parse_sparse_va_env(Some("true")));
        assert!(parse_sparse_va_env(Some("TRUE")));
        assert!(parse_sparse_va_env(Some("on")));
        assert!(parse_sparse_va_env(Some("ON")));
        assert!(!parse_sparse_va_env(Some("0")));
        assert!(!parse_sparse_va_env(Some(" 0 ")));
        assert!(!parse_sparse_va_env(Some("false")));
        assert!(!parse_sparse_va_env(Some("FALSE")));
        assert!(!parse_sparse_va_env(Some("off")));
        assert!(!parse_sparse_va_env(Some("OFF")));
        assert!(!parse_sparse_va_env(Some("no")));
        assert!(!parse_sparse_va_env(Some("NO")));
        if std::env::var_os("HAMLET_SPARSE_VA").is_none() {
            assert!(sparse_va_enabled(), "HAMLET_SPARSE_VA must default to true (1) when unset");
        }
    }

    #[test]
    fn select_queue_families_prefers_dedicated_dma_then_async_compute_then_graphics() {
        let qf = |flags: vk::QueueFlags| {
            vk::QueueFamilyProperties::default()
                .queue_flags(flags)
                .queue_count(1)
        };
        let g = vk::QueueFlags::GRAPHICS;
        let c = vk::QueueFlags::COMPUTE;
        let t = vk::QueueFlags::TRANSFER;
        let s = vk::QueueFlags::SPARSE_BINDING;

        // 1. RX 7800 XT topology: QF0 G|C|T|S, QF1 C|T|S, QF2 T|S -> prefers QF2 (dma_transfer).
        let (fams, has_sparse) =
            select_queue_families(&[qf(g | c | t | s), qf(c | t | s), qf(t | s)]).unwrap();
        assert!(has_sparse);
        assert_eq!(fams.graphics_compute, 0);
        assert_eq!(fams.async_compute, 1);
        assert_eq!(fams.dma_transfer, 2);
        assert_eq!(fams.sparse_bind, 2);

        // 2. No dedicated DMA transfer family (`dma_transfer` collapses to QF0), dedicated async
        //    compute on QF1 with SPARSE_BINDING -> MUST pick QF1, not QF0.
        let (fams, has_sparse) =
            select_queue_families(&[qf(g | c | t | s), qf(c | t | s)]).unwrap();
        assert!(has_sparse);
        assert_eq!(fams.dma_transfer, 0);
        assert_eq!(fams.async_compute, 1);
        assert_eq!(fams.sparse_bind, 1);

        // 3. Dedicated DMA lacks SPARSE_BINDING, dedicated async compute lacks SPARSE_BINDING,
        //    QF0 supports SPARSE_BINDING -> falls back to QF0.
        let (fams, has_sparse) =
            select_queue_families(&[qf(g | c | t | s), qf(c | t), qf(t)]).unwrap();
        assert!(has_sparse);
        assert_eq!(fams.sparse_bind, 0);

        // 4. Dedicated sparse-only family on QF2 when G/C/T families lack SPARSE_BINDING.
        let (fams, has_sparse) =
            select_queue_families(&[qf(g | c | t), qf(c | t), qf(s)]).unwrap();
        assert!(has_sparse);
        assert_eq!(fams.sparse_bind, 2);

        // 5. No SPARSE_BINDING anywhere -> has_sparse == false, sparse_bind safely defaults to QF0.
        let (fams, has_sparse) = select_queue_families(&[qf(g | c | t), qf(c | t)]).unwrap();
        assert!(!has_sparse);
        assert_eq!(fams.sparse_bind, 0);
    }

    #[test]
    fn vk_context_sparse_va_caps_and_dedicated_queue_validation_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext::new with Validation=1 + SyncVal ON");

        assert!(vk.caps.has_sparse_va, "RX 7800 XT must report has_sparse_va == true");
        assert!(
            vk.caps.residency_non_resident_strict,
            "residencyNonResidentStrict must be true"
        );
        assert!(
            vk.caps.max_buffer_size >= page_table::SPARSE_CHUNK_BYTES,
            "max_buffer_size ({}) must be >= 2 GiB",
            vk.caps.max_buffer_size
        );
        assert!(
            vk.caps.sparse_address_space_size >= page_table::GUEST_SPACE_BYTES,
            "sparse_address_space_size ({}) must be >= 64 GiB",
            vk.caps.sparse_address_space_size
        );
        assert_eq!(
            vk.caps.sparse_buffer_alignment,
            page_table::GUEST_PAGE_SIZE,
            "sparse buffer alignment must equal 64 KiB GUEST_PAGE_SIZE"
        );

        let qf_props = unsafe {
            vk.instance
                .get_physical_device_queue_family_properties(vk.physical_device)
        };
        let sparse_qf = vk.queue_families.sparse_bind;
        assert!(
            qf_props[sparse_qf as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING),
            "selected sparse_bind QF {sparse_qf} must support SPARSE_BINDING"
        );
        if vk.queue_families.dma_transfer != vk.queue_families.graphics_compute
            && qf_props[vk.queue_families.dma_transfer as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING)
        {
            assert_eq!(
                sparse_qf, vk.queue_families.dma_transfer,
                "sparse_bind must prefer dedicated dma_transfer when it supports SPARSE_BINDING"
            );
        } else if vk.queue_families.async_compute != vk.queue_families.graphics_compute
            && qf_props[vk.queue_families.async_compute as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING)
        {
            assert_eq!(
                sparse_qf, vk.queue_families.async_compute,
                "sparse_bind must prefer dedicated async_compute before graphics_compute"
            );
        }

        // Shared queue roles must share the exact same Arc<Mutex<vk::Queue>>.
        if sparse_qf == vk.queue_families.dma_transfer {
            assert!(Arc::ptr_eq(&vk.sparse_queue, &vk.transfer_queue));
        } else if sparse_qf == vk.queue_families.async_compute {
            assert!(Arc::ptr_eq(&vk.sparse_queue, &vk.compute_queue));
        } else if sparse_qf == vk.queue_families.graphics_compute {
            assert!(Arc::ptr_eq(&vk.sparse_queue, &vk.graphics_queue));
        }

        // Must never activate sparse VA when VramMirrorPool is disabled (VUID-00920 guard).
        assert!(!vk.sparse_va_active(false));
        assert_eq!(vk.sparse_va_active(true), sparse_va_enabled());

        vk.validation.assert_clean().unwrap();
    }
}
