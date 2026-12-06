//! Hamlet D3D12.X frontend: clean-room COM proxies for the title's D3D12.X device and
//! companion services, with shader capture and per-call telemetry.
//!
//! * [`proxy`] — shared object layout, vtable builders, layout/ABI notes.
//! * [`device`], [`cmd`], [`resource`], [`pso`] — D3D12 interfaces.
//! * [`services`] — XG, DirectStorage and GameInput startup proxies.
//! * [`exports`] — global runtime + C-ABI entry points for `hamlet-hle` import thunks.
//! * [`vk_bridge`] — recorded command stream -> Vulkan swapchain presentation.
//! * [`trace`] — opt-in draw forensics (`HAMLET_TRACE_DRAWS=<path.json>`, off by default).

pub mod bvh;
pub mod callring;
pub mod capture;
pub mod cmd;
pub mod com;
pub mod device;
pub mod native_compile;
pub mod warm;
pub mod dxgi;
pub mod exports;
pub mod fetch;
pub mod gfx10_tiling;
pub mod gpu;
pub mod hwstate;
pub mod input;
pub mod mirror_sync;
pub mod pagetrack;
pub mod proxy;
pub mod pso;
pub mod recipes;
pub mod resource;
pub mod services;
pub mod signals;
pub mod spirv_disk;
pub mod sys;
pub mod texsrc;
pub mod trace;
pub mod vk_bridge;
pub mod volsrc;

use anyhow::Result;
use capture::{CapturedStage, ShaderCaptureReport, ShaderCaptureSink};
use com::{CallTelemetry, CallTelemetrySnapshot, ComputePipelineStateDesc, Guid, HResult, IUnknownVtbl};
use hamlet_vk::{VkConfig, VkContext};
use proxy::{FallbackSlotHit, ObjectCounts, ProxyRegistry, ProxyState};
use serde::Serialize;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Top-level D3D12.X-on-Vulkan-1.4 runtime (COM proxies + shader capture + telemetry).
///
/// Field order matters for teardown: [`Drop`] destroys the presenter first, then `reg` drops all
/// resource/heap proxies before `rebar_pool` releases ReBAR slabs and the last `Arc<VkContext>`.
pub struct D3D12XRuntime {
    pub vk: Option<Arc<VkContext>>,
    pub telemetry: CallTelemetry,
    pub shaders: ShaderCaptureSink,
    next_obj_id: AtomicU64,
    pub(crate) reg: ProxyRegistry,
    /// ReBAR `DEVICE_LOCAL` VRAM slab pool backing GPU-only `DEFAULT` buffers and buffer-only heaps.
    pub(crate) rebar_pool: Option<Arc<hamlet_vk::host_mem::RebarSlabPool>>,
    pub(crate) presentation: vk_bridge::Presentation,
    /// Guest aliases, vertex-buffer blocks and frontend texture indices.
    pub(crate) gpu: gpu::GpuMemory,
    /// Native VS/PS pairs compiled to SPIR-V, by code hash.
    pub(crate) compile_cache: gpu::CompileCache,
    /// Native compute shaders compiled to SPIR-V, by code hash and dispatch registers.
    pub(crate) compute_cache: gpu::ComputeCompileCache,
    /// `CopyPageMappings*X` / `ClearPageMappingsX` totals.
    pub(crate) page_mappings: cmd::PageMappingStats,
    /// CPU view of page-mapped (reserved) resources and SRV fallback diagnostics.
    pub(crate) texsrc: texsrc::TexSourceState,
}

impl Drop for D3D12XRuntime {
    fn drop(&mut self) {
        bvh::dump_trace_summary();
        // The swapchain, surface and pipelines must go before the VkDevice / VkInstance.
        self.shutdown_presentation();
        // Held fence signals reference proxies this runtime owns: release them while it lives.
        self.presentation.signals.shutdown();
    }
}

/// Combined JSON report written by [`D3D12XRuntime::write_combined_report`].
#[derive(Serialize)]
pub struct CombinedReport {
    pub schema: &'static str,
    pub initialized: bool,
    pub telemetry: CallTelemetrySnapshot,
    pub unimplemented_slot_hits: Vec<FallbackSlotHit>,
    pub objects: BTreeMap<String, ObjectCounts>,
    pub shaders: ShaderCaptureReport,
    /// Frames presented to the window through Vulkan.
    pub presented_frames: u64,
    pub vvl_errors: u64,
    pub vvl_warnings: u64,
    /// `false` when the run had `HAMLET_VALIDATION=0` (the two counts above then say nothing).
    pub validation_enabled: bool,
    pub presentation: vk_bridge::PresentationReport,
    /// Phase 2C texture / DirectStorage / input diagnostics.
    pub textures: texsrc::TextureReport,
    /// Buffer views by `(format, stride, kind)`, most frequent first (m6 p3g).
    pub buffer_views: Vec<String>,
    /// Pipeline builds queued at registration (before their first use) and pass variants
    /// appended to the recipe log this run (m6 p3g).
    pub pipeline_prebuilds: u64,
    pub recipe_variants_noted: u64,
    /// Fixed-function state the title asked for, by value (m6 p3m12, [`hwstate`]).
    pub hw_state_census: BTreeMap<String, u64>,
}

impl D3D12XRuntime {
    /// Create a runtime. Pass `init_vulkan = true` to bring up the live Vulkan 1.4 device
    /// (with surface + swapchain extensions, so `PresentX` can present to the title's window).
    pub fn new(init_vulkan: bool, shader_dump_dir: Option<PathBuf>) -> Result<Self> {
        let vk = if init_vulkan {
            // `HAMLET_VALIDATION=0` turns the validation layer off (development runs only).
            let validation = hamlet_vk::validation_enabled();
            Some(Arc::new(VkContext::new(&VkConfig {
                app_name: "Hamlet-D3D12X".to_string(),
                enable_presentation: true,
                enable_validation: validation,
                enable_sync_validation: validation,
                ..Default::default()
            })?))
        } else {
            None
        };
        let rebar_pool = vk.as_ref().map(|v| Arc::new(hamlet_vk::host_mem::RebarSlabPool::new(v)));
        let gpu = gpu::GpuMemory::default();
        if let Some(v) = vk.as_ref() {
            // Synchronize shader compilation (`hamlet-spv`) + disk cache keys across ALL threads
            // BEFORE any PSO compiles or `ProactiveCompiler` spawns, using the canonical shared
            // activation predicate (`HAMLET_SPARSE_VA && has_sparse_va && mirror_supports_sparse_va`).
            let sparse_active = vk_bridge::resolve_and_sync_sparse_va_mode(
                v,
                Some(&gpu),
                hamlet_vk::sparse_va_enabled(),
                hamlet_vk::VramMirrorPool::env_enabled(),
            );
            vk_bridge::sync_narrow_wave32_capability(
                v.caps.supports_required_subgroup32(hamlet_vk::ash::vk::ShaderStageFlags::COMPUTE),
            );
            // Under hardware sparse VA, enable GPU-writable / UAV tracking immediately before
            // Frame 1 resources are created (refined to exact `mirror.is_enabled()` on presenter
            // attach); leave `HAMLET_SPARSE_VA=0` 100% identical to M7-V1.
            if sparse_active {
                gpu.set_vram_mirror_active(true);
            }
        }
        // Unit tests compare pipeline output on the same frame: build pipelines synchronously.
        #[cfg(test)]
        hamlet_vk::set_default_compile_mode(hamlet_vk::PipelineCompileMode::Sync);
        Ok(Self {
            vk,
            telemetry: CallTelemetry::default(),
            shaders: ShaderCaptureSink::new(shader_dump_dir),
            next_obj_id: AtomicU64::new(1),
            reg: ProxyRegistry::default(),
            rebar_pool,
            presentation: vk_bridge::Presentation::default(),
            gpu,
            compile_cache: gpu::CompileCache::default(),
            compute_cache: gpu::ComputeCompileCache::default(),
            page_mappings: cmd::PageMappingStats::default(),
            texsrc: texsrc::TexSourceState::default(),
        })
    }

    pub fn alloc_id(&self) -> u64 {
        self.next_obj_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Create a new COM `ID3D12Device` proxy (caller owns one reference).
    pub fn create_device_com(&self) -> *mut c_void {
        self.telemetry.record("D3D12CreateDevice");
        self.new_device()
    }

    fn new_device(&self) -> *mut c_void {
        self.new_proxy(
            proxy::iface::DEVICE,
            "ID3D12Device",
            device::DEVICE_VTBL.as_ptr(),
            std::ptr::null_mut(),
            ProxyState::Device,
        )
    }

    /// The runtime-wide device used by the exported creation entry points. The runtime
    /// keeps one reference for its whole lifetime, so the pointer never dangles.
    pub fn primary_device(&self) -> *mut c_void {
        let mut g = self.reg.primary_device.lock().unwrap();
        if *g == 0 {
            *g = self.new_device() as usize;
        }
        *g as *mut c_void
    }

    /// Capture a compute PSO descriptor through the D3D12.X frontend (no parent device).
    pub fn create_compute_pso(&self, desc: &ComputePipelineStateDesc) -> *mut c_void {
        self.create_compute_pso_for_device(std::ptr::null_mut(), desc)
    }

    pub(crate) fn create_compute_pso_for_device(&self, device: *mut c_void, desc: &ComputePipelineStateDesc) -> *mut c_void {
        self.telemetry.record("ID3D12Device::CreateComputePipelineState");
        let stages = unsafe { self.capture_bytecode(CapturedStage::Compute, &desc.cs) }
            .map(|h| vec![(CapturedStage::Compute, h)])
            .unwrap_or_default();
        self.new_pso_proxy(
            device,
            pso::PsoState::new("Compute", stages, desc.p_root_signature as usize),
        )
    }

    pub fn telemetry_snapshot(&self) -> CallTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub fn shader_report(&self) -> ShaderCaptureReport {
        self.shaders.report()
    }

    /// Created / destroyed / live counts per interface kind.
    pub fn object_counts(&self) -> BTreeMap<String, ObjectCounts> {
        self.reg.object_counts()
    }

    /// Calls that landed on unimplemented (logged) vtable slots.
    pub fn unimplemented_slot_hits(&self) -> Vec<FallbackSlotHit> {
        self.reg.fallback_hits()
    }

    pub fn combined_report(&self) -> CombinedReport {
        let (vvl_errors, vvl_warnings) = self.vvl_counts();
        CombinedReport {
            schema: "hamlet-d3d12x-report/1",
            initialized: true,
            telemetry: self.telemetry_snapshot(),
            unimplemented_slot_hits: self.unimplemented_slot_hits(),
            objects: self.object_counts(),
            shaders: self.shader_report(),
            presented_frames: self.presented_frames(),
            vvl_errors,
            vvl_warnings,
            validation_enabled: hamlet_vk::validation_enabled(),
            presentation: self.presentation_report(),
            textures: self.texture_report(),
            buffer_views: device::buffer_view_census(),
            pipeline_prebuilds: recipes::PREBUILDS.load(Ordering::Relaxed),
            recipe_variants_noted: recipes::VARIANTS_NOTED.load(Ordering::Relaxed),
            hw_state_census: hwstate::snapshot(),
        }
    }

    pub fn write_combined_report(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&self.combined_report()).map_err(std::io::Error::other)?;
        std::fs::write(path, json)
    }
}

/// Crash-path description of a host address (GPU alias / range / adopted run / texture).
pub fn describe_host_addr(addr: u64) -> Option<String> {
    global_runtime_opt().map(|rt| rt.gpu.describe_host(addr))
}

/// Process-global runtime, if initialised (used by `hamlet-hle`'s crash path).
pub fn global_runtime_opt() -> Option<&'static D3D12XRuntime> {
    exports::global_runtime()
}

/// Lock-safe crash-time `mirror_diag={...}` logging helper called from `hamlet-hle`'s VEH handler.
pub use vk_bridge::log_mirror_diag_on_crash;

/// Typed view of `ID3D12Device` slots 0..11 (the full table has 96 slots; see
/// [`device::DEVICE_VTBL`]).
#[repr(C)]
pub struct DeviceComVtbl {
    pub unknown: IUnknownVtbl,
    // Slot 3..6: ID3D12Object (GetPrivateData, SetPrivateData, SetPrivateDataInterface, SetName)
    pub get_private_data: unsafe extern "system" fn(*mut c_void) -> HResult,
    pub set_private_data: unsafe extern "system" fn(*mut c_void) -> HResult,
    pub set_private_data_interface: unsafe extern "system" fn(*mut c_void) -> HResult,
    pub set_name: unsafe extern "system" fn(*mut c_void, *const u16) -> HResult,
    // Slot 7: GetNodeCount
    pub get_node_count: unsafe extern "system" fn(*mut c_void) -> u32,
    // Slot 8: CreateCommandQueue
    pub create_command_queue:
        unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult,
    // Slot 9: CreateCommandAllocator
    pub create_command_allocator:
        unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult,
    // Slot 10: CreateGraphicsPipelineState
    pub create_graphics_pso:
        unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult,
    // Slot 11: CreateComputePipelineState
    pub create_compute_pso: unsafe extern "system" fn(
        *mut c_void,
        *const ComputePipelineStateDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult,
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod present_tests;
#[cfg(test)]
mod wire_tests;
#[cfg(test)]
mod compute_tests;
#[cfg(test)]
mod p2c_tests;
#[cfg(test)]
mod p2d_tests;
#[cfg(test)]
mod signal_tests;
#[cfg(test)]
mod p3c_tests;
#[cfg(test)]
mod p2g_tests;
#[cfg(test)]
mod p3a1_tests;
#[cfg(test)]
mod p3a2_tests;
#[cfg(test)]
mod p3a3_tests;
#[cfg(test)]
mod p3b_tests;
#[cfg(test)]
mod p3g_tests;
#[cfg(test)]
mod p3j_tests;
#[cfg(test)]
mod p3la_tests;
#[cfg(test)]
mod p3lb_tests;
#[cfg(test)]
mod p3m3_tests;
#[cfg(test)]
mod p3m4_tests;
#[cfg(test)]
mod p3m6b_tests;
#[cfg(test)]
mod p3m7b_tests;
#[cfg(test)]
mod p3m10_tests;
#[cfg(test)]
mod p3m11_tests;
#[cfg(test)]
mod p3m12_tests;
#[cfg(test)]
mod p3m13a_tests;
#[cfg(test)]
mod p3m13b_tests;
#[cfg(test)]
mod p3m14a_tests;
#[cfg(test)]
mod p3m14c_tests;
#[cfg(test)]
mod p3m15a_tests;
#[cfg(test)]
mod p3m15b_tests;
#[cfg(test)]
mod p3m16_tests;
#[cfg(test)]
mod p3m17a_tests;
#[cfg(test)]
mod p3m17b_tests;
#[cfg(test)]
mod direct_mesh_export_tests;
#[cfg(test)]
mod sparse_va_e2e_tests;
#[cfg(test)]
mod m7v3_subgroup_tests;
#[cfg(test)]
mod m7v3_narrow_tests;
