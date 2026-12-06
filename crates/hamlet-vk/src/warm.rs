//! Offline pipeline warm-up (m6 p3g, `hamlet-cli warm`): build recorded pipelines into the
//! disk `VkPipelineCache` without the title running.
//!
//! A [`Warmer`] owns a headless device created like the runtime's (same extensions and
//! features, validation off), the runtime's compiled-pipeline layout (bindless sets 0 / 1 and
//! the ABI push-constant range) and one `VkPipelineCache` seeded from
//! `<cache root>\v1\pipeline_cache.bin`. [`Warmer::build`] creates one pipeline through the
//! same functions the compile pool uses ([`crate::pipeline`]), so the driver sees the same
//! create-infos as a live run and stores what that run will look up; the pipeline and its
//! modules are destroyed at once (only the cache entry is wanted). `build` may be called from
//! several threads: the cache is created without `EXTERNALLY_SYNCHRONIZED`.

use crate::compile_pool::{DeviceIdentity, atomic_write_parts, crc32, decode_cache_file, encode_cache_header};
use crate::pipeline::{self, FirstStage, GraphicsState, PassFormats};
use crate::{BindlessResources, VkConfig, VkContext};
use anyhow::{Context, Result};
use ash::vk;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// One pipeline to build.
pub enum WarmJob<'a> {
    Compute {
        spirv: &'a [u32],
        local_x: u32,
        /// `requiredSubgroupSize` of the compiled artifact (0 = don't care).
        wave: u32,
    },
    Graphics {
        /// Vertex module, or the `MeshEXT` module when `first` is a mesh stage.
        vs: &'a [u32],
        /// Fragment module (may be empty for a depth-only mesh pipeline).
        fs: &'a [u32],
        state: GraphicsState,
        first: FirstStage,
        topology: vk::PrimitiveTopology,
        rect_list: bool,
        pass: &'a PassFormats,
    },
}

/// Milliseconds spent creating the modules and in `vkCreate*Pipelines`.
#[derive(Debug, Clone, Copy, Default)]
pub struct WarmTiming {
    pub module_ms: f64,
    pub create_ms: f64,
}

/// Headless device + layout + pipeline cache. Fields drop in declaration order: the bindless
/// sets go before the device.
pub struct Warmer {
    bindless: BindlessResources,
    layout: vk::PipelineLayout,
    rt_set0_layout: Option<vk::DescriptorSetLayout>,
    rt_layout: Option<vk::PipelineLayout>,
    cache: vk::PipelineCache,
    id: DeviceIdentity,
    path: PathBuf,
    /// Bytes of the cache file loaded at creation (0 = cold).
    pub loaded_bytes: usize,
    vk: VkContext,
}

// SAFETY: `build` and `save` only use the `ash::Device` (thread-safe handle table) and the
// layout / cache handles; Vulkan allows concurrent pipeline creation against a cache created
// without `EXTERNALLY_SYNCHRONIZED`, and `vkGetPipelineCacheData` is internally synchronized
// with it. Nothing else of the context is touched after `new`.
unsafe impl Sync for Warmer {}
unsafe impl Send for Warmer {}

impl Warmer {
    /// `cache_file` = `<cache root>\v1\pipeline_cache.bin` (loaded when valid for this device).
    pub fn new(cache_file: &Path) -> Result<Self> {
        let vk = VkContext::new(&VkConfig {
            app_name: "Hamlet-D3D12X".to_string(),
            enable_presentation: true,
            enable_validation: false,
            enable_sync_validation: false,
            ..Default::default()
        })
        .context("Vulkan device")?;
        let props = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) };
        let id = DeviceIdentity::of(&props);
        let bindless = BindlessResources::new(&vk).context("bindless sets")?;
        let sets = [bindless.set0_layout(), bindless.set1_layout()];
        let ranges = [vk::PushConstantRange::default().stage_flags(crate::swapchain::abi_push_stages()).size(crate::frame::ABI_PUSH_CONSTANT_BYTES)];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges);
        let layout = unsafe { vk.device.create_pipeline_layout(&info, None) }?;
        let (rt_set0_layout, rt_layout) = if vk.caps.has_ray_query && vk.caps.has_as_update_after_bind {
            let (s0, pl) = crate::hw_rt::create_rt_layouts(
                &vk,
                bindless.set1_layout(),
                crate::swapchain::abi_push_stages(),
                crate::frame::ABI_PUSH_CONSTANT_BYTES,
            )
            .context("create_rt_layouts (warm)")?;
            (Some(s0), Some(pl))
        } else {
            (None, None)
        };
        let mut loaded_bytes: usize = 0;
        let cache = if crate::pipe_stats_enabled() {
            unsafe { vk.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?
        } else {
            let mut file_bytes: Vec<u8> = Vec::new();
            let mut initial_range: Option<std::ops::Range<usize>> = None;
            match std::fs::read(cache_file) {
                Ok(bytes) => match decode_cache_file(&id, &bytes) {
                    Ok(blob) => {
                        let start = blob.as_ptr() as usize - bytes.as_ptr() as usize;
                        let len = blob.len();
                        initial_range = Some(start..start + len);
                        loaded_bytes = len;
                        file_bytes = bytes;
                    }
                    Err(why) => eprintln!("[hamlet-vk] warm: pipeline cache {} ignored: {why}", cache_file.display()),
                },
                Err(_) => eprintln!("[hamlet-vk] warm: pipeline cache cold (no {})", cache_file.display()),
            }
            let initial: &[u8] = initial_range.as_ref().map_or(&[], |r| &file_bytes[r.clone()]);
            match unsafe { vk.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(initial), None) } {
                Ok(c) => c,
                Err(e) if !initial.is_empty() => {
                    eprintln!("[hamlet-vk] warm: pipeline cache data rejected by the driver ({e}); starting empty");
                    loaded_bytes = 0;
                    unsafe { vk.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?
                }
                Err(e) => return Err(e.into()),
            }
        };
        Ok(Self { bindless, layout, rt_set0_layout, rt_layout, cache, id, path: cache_file.to_path_buf(), loaded_bytes, vk })
    }

    pub fn device_name(&self) -> &str {
        &self.vk.caps.device_name
    }

    /// Whether the device runs mesh pipelines (NGG programs).
    pub fn mesh_supported(&self) -> bool {
        self.vk.caps.has_mesh_shader
    }

    /// Whether hardware sparse VA is active for this device + current `HAMLET_SPARSE_VA` /
    /// `HAMLET_VRAM_MIRROR` environment, using the canonical [`crate::VkContext::resolve_sparse_va_mode`]
    /// predicate shared with `D3D12XRuntime` and `VkPageTable`.
    pub fn sparse_va_active(&self) -> bool {
        self.vk.resolve_sparse_va_mode(crate::sparse_va_enabled(), crate::VramMirrorPool::env_enabled())
    }

    /// Whether compute pipelines can require subgroup size 32 (M7-V3 Wave32 Narrowing).
    pub fn compute_subgroup32_supported(&self) -> bool {
        self.vk.caps.supports_required_subgroup32(vk::ShaderStageFlags::COMPUTE)
    }

    fn module(&self, words: &[u32]) -> Result<vk::ShaderModule> {
        unsafe { self.vk.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.context("vkCreateShaderModule failed")
    }

    /// Build one pipeline into the cache and destroy it.
    pub fn build(&self, job: WarmJob<'_>) -> Result<WarmTiming> {
        self.build_labeled(job, "")
    }

    /// Build one pipeline into the cache, optionally logging `VK_KHR_pipeline_executable_properties`
    /// statistics under `label` when `HAMLET_PIPE_STATS=1`, and destroy it.
    pub fn build_labeled(&self, job: WarmJob<'_>, label: &str) -> Result<WarmTiming> {
        let d = &self.vk.device;
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        let mut modules: Vec<vk::ShaderModule> = Vec::new();
        let t = Instant::now();
        let mut module_ms = 0.0;
        let result: Result<(vk::Pipeline, f64)> = (|| match job {
            WarmJob::Compute { spirv, local_x, wave } => {
                let m = self.module(spirv)?;
                modules.push(m);
                module_ms = ms(t);
                let t = Instant::now();
                let layout = if crate::hw_rt::spirv_uses_ray_query(spirv) {
                    self.rt_layout.context("cannot warm RayQuery shader without rt_layout")?
                } else {
                    self.layout
                };
                let p = pipeline::create_compute_pipeline(d, self.cache, layout, m, local_x, wave)?;
                Ok((p, ms(t)))
            }
            WarmJob::Graphics { vs, fs, state, first, topology, rect_list, pass } => {
                let dual_src = !fs.is_empty() && pipeline::dual_src_active(&state, &pass.colors, fs);
                let retyped = if fs.is_empty() {
                    None
                } else {
                    pipeline::prepare_fragment_module(fs, &pass.colors, state.depth_before_shader, dual_src)
                };
                let fs_words: &[u32] = retyped.as_deref().unwrap_or(fs);
                let fs_wave32 = !fs_words.is_empty() && !pipeline::spirv_uses_subgroup_ops(fs_words);
                let vm = self.module(vs)?;
                modules.push(vm);
                if let FirstStage::Mesh(mesh) = first {
                    let fm = if fs_words.is_empty() {
                        None
                    } else {
                        let m = self.module(fs_words)?;
                        modules.push(m);
                        Some(m)
                    };
                    module_ms = ms(t);
                    let t = Instant::now();
                    let p = pipeline::create_mesh_pipeline(d, self.cache, self.layout, pass, vm, fm, &state, dual_src, pipeline::eds_enabled(), fs_wave32, mesh)?;
                    return Ok((p, ms(t)));
                }
                let fm = if fs_words.is_empty() {
                    None
                } else {
                    let m = self.module(fs_words)?;
                    modules.push(m);
                    Some(m)
                };
                let gm = if rect_list {
                    let slots = crate::swapchain::rect_list_slots(vs, fs)?;
                    let m = self.module(&pipeline::rect_list_geometry_shader(&slots))?;
                    modules.push(m);
                    Some(m)
                } else {
                    None
                };
                module_ms = ms(t);
                let t = Instant::now();
                let p = pipeline::create_graphics_pipeline(d, self.cache, self.layout, pass, topology, vm, fm, gm, &state, dual_src, pipeline::eds_enabled(), fs_wave32)?;
                Ok((p, ms(t)))
            }
        })();
        for m in modules {
            unsafe { d.destroy_shader_module(m, None) };
        }
        let (p, create_ms) = result?;
        if let Some(ext) = &self.vk.khr_pipeline_executable_properties {
            crate::log_pipeline_executable_stats(ext, p, label);
        }
        unsafe { d.destroy_pipeline(p, None) };
        Ok(WarmTiming { module_ms, create_ms })
    }

    /// Write the cache file (atomically, streaming without duplicating the blob); returns the blob size in bytes.
    pub fn save(&self) -> Result<usize> {
        if crate::pipe_stats_enabled() {
            return Ok(0);
        }
        let blob = unsafe { self.vk.device.get_pipeline_cache_data(self.cache) }.context("vkGetPipelineCacheData")?;
        let hdr = encode_cache_header(&self.id, blob.len());
        let crc = crc32(&blob).to_le_bytes();
        atomic_write_parts(&self.path, &[&hdr, &blob, &crc]).with_context(|| format!("writing {}", self.path.display()))?;
        Ok(blob.len())
    }
}

impl Drop for Warmer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk.device.device_wait_idle();
            self.vk.device.destroy_pipeline_cache(self.cache, None);
            if let Some(rl) = self.rt_layout {
                self.vk.device.destroy_pipeline_layout(rl, None);
            }
            if let Some(s0) = self.rt_set0_layout {
                self.vk.device.destroy_descriptor_set_layout(s0, None);
            }
            self.vk.device.destroy_pipeline_layout(self.layout, None);
        }
        let _ = &self.bindless;
    }
}
