//! Process-global runtime and the C-ABI entry points `hamlet-hle` binds to the title's
//! imports. All entry points are `extern "system"` (Win64: `rcx, rdx, r8, r9`, stack).
//!
//! Signatures of console-only imports (`D3D12XboxCreateDevice`, XG, DirectStorage-X,
//! GameInput, the BVH builder) were provided by the milestone brief and have not been
//! verified against the title's call sites; the telemetry report records every call.

use crate::com::*;
use crate::proxy::{self, hand_out, null_out};
use crate::D3D12XRuntime;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static GLOBAL: OnceLock<D3D12XRuntime> = OnceLock::new();
static REPORT_PATH: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Remember the `--d3d12-report` path so fail-fast paths (such as
/// `HAMLET_EXIT_ON_DEVICE_LOST=1`) can flush the summary JSON before exiting.
pub fn set_report_path(path: Option<PathBuf>) {
    *REPORT_PATH.lock().unwrap_or_else(|p| p.into_inner()) = path;
}

/// Configured `--d3d12-report` path, if any.
pub fn report_path() -> Option<PathBuf> {
    REPORT_PATH.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// Initialise the process-global runtime. Idempotent: a second call keeps the first runtime.
pub fn init_global_runtime(init_vulkan: bool, shader_dump_dir: Option<PathBuf>) -> anyhow::Result<()> {
    if GLOBAL.get().is_some() {
        return Ok(());
    }
    let rt = D3D12XRuntime::new(init_vulkan, shader_dump_dir)?;
    let _ = GLOBAL.set(rt);
    Ok(())
}

pub fn global_runtime() -> Option<&'static D3D12XRuntime> {
    GLOBAL.get()
}

/// Attach the title's top-level window (`hinstance`, `hwnd`). The Vulkan presenter binds to
/// it lazily on the next `PresentX` when the runtime runs with Vulkan.
pub fn set_presentation_window(hinstance: *mut c_void, hwnd: *mut c_void) {
    crate::vk_bridge::set_presentation_window(hinstance, hwnd);
}

/// Tear down the global runtime's presenter (waits for the GPU). The global runtime itself
/// lives for the whole process; call this before process exit for a clean Vulkan shutdown.
pub fn shutdown_global_presentation() {
    if let Some(rt) = GLOBAL.get() {
        rt.shutdown_presentation();
    }
}

/// Save the on-disk pipeline caches now (process exit without a presenter teardown). Each
/// save gets at most `timeout_ms`; the presentation lock is not taken, so a blocked present
/// cannot hold this up.
pub fn flush_pipeline_caches(timeout_ms: u64) {
    hamlet_vk::flush_all_disk_caches(std::time::Duration::from_millis(timeout_ms));
}

/// Global runtime, created on first use without Vulkan if nothing initialised it yet, so an
/// import called before `init_global_runtime` still gets valid objects.
pub(crate) fn rt() -> &'static D3D12XRuntime {
    GLOBAL.get_or_init(|| D3D12XRuntime::new(false, None).expect("headless runtime cannot fail"))
}

/// Write the combined telemetry + object + shader-capture JSON report of the global runtime.
pub fn flush_global_reports(report_path: &Path) -> std::io::Result<()> {
    match GLOBAL.get() {
        Some(rt) => {
            crate::trace::flush();
            crate::bvh::dump_trace_summary();
            rt.write_combined_report(report_path)
        }
        None => {
            if let Some(parent) = report_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(report_path, "{\n  \"schema\": \"hamlet-d3d12x-report/1\",\n  \"initialized\": false\n}\n")
        }
    }
}

/// `D3D12XboxCreateDevice(pAdapter, pParameters, riid, ppDevice)` — verified 4-arg Xbox Series X|S
/// signature; returns the process-wide device (one extra reference per call).
pub unsafe extern "system" fn d3d12_xbox_create_device(
    _adapter: *mut c_void,
    _params: *const c_void,
    _riid: *const Guid,
    pp_device: *mut *mut c_void,
) -> HResult {
    rt().telemetry.record("D3D12XboxCreateDevice");
    unsafe { give_primary_device(pp_device) }
}

unsafe fn give_primary_device(pp_device: *mut *mut c_void) -> HResult {
    if pp_device.is_null() {
        return S_FALSE;
    }
    let dev = rt().primary_device();
    unsafe {
        proxy::com_add_ref(dev);
        *pp_device = dev;
    }
    S_OK
}

/// `D3D12CreateDevice(pAdapter, MinimumFeatureLevel, riid, ppDevice)` — the public desktop
/// signature (4 arguments), sharing the process-wide device.
pub unsafe extern "system" fn d3d12_create_device(
    _adapter: *mut c_void,
    _min_feature_level: u32,
    _riid: *const Guid,
    pp_device: *mut *mut c_void,
) -> HResult {
    rt().telemetry.record("D3D12CreateDevice");
    unsafe { give_primary_device(pp_device) }
}

/// `D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION` (32 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VirtualMemoryConfigurationX {
    pub flags: u32,
    pub page_table_4mb_pages: u32,
    pub fb_preserve_bytes: u32,
    pub _pad: u32,
    pub min_valid_gpu_va: u64,
    pub max_valid_gpu_va: u64,
}

/// `D3D12ConfigureVirtualMemoryX(pVMConfiguration)` — populates the valid Win64 user VA range.
pub unsafe extern "system" fn d3d12_configure_virtual_memory_x(params: *mut c_void) -> HResult {
    rt().telemetry.record("D3D12ConfigureVirtualMemoryX");
    if proxy::plausible_ptr(params as *mut VirtualMemoryConfigurationX) {
        let cfg = unsafe { &mut *(params as *mut VirtualMemoryConfigurationX) };
        cfg.min_valid_gpu_va = 0x0000_0000_0001_0000;
        cfg.max_valid_gpu_va = 0x0000_7FFF_FFFF_0000;
    }
    S_OK
}

/// Magic prefix of the serialized root-signature blobs this runtime produces.
pub const ROOT_SIGNATURE_BLOB_MAGIC: &[u8; 8] = crate::gpu::ROOT_BLOB_MAGIC;

/// Hamlet's blob: header plus the parameter list (type, 32-bit value count, register,
/// space, visibility), parsed back by `CreateRootSignature` ([`crate::gpu::parse_root_blob`]).
fn root_signature_blob(version: u32, d: Option<&RootSignatureDescPrefix>) -> Vec<u8> {
    let Some(d) = d else { return crate::gpu::root_blob(version, 0, 0, &[]) };
    let params = unsafe { crate::gpu::read_root_params(d.p_parameters as *const u8, d.num_parameters) };
    crate::gpu::root_blob(version, d.num_static_samplers, d.flags, &params)
}

/// `desc` is the title's `D3D12_ROOT_SIGNATURE_DESC` / `_DESC1` (same 40-byte header).
unsafe fn finish_serialize(
    version: u32,
    desc: Option<&RootSignatureDescPrefix>,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HResult {
    unsafe { null_out(pp_error_blob) };
    if pp_blob.is_null() {
        return E_POINTER;
    }
    let bytes = root_signature_blob(version, desc);
    // The blob's heap buffer moves into the proxy, so this address is what the title
    // later passes to `CreateRootSignature`.
    let blob_data = bytes.as_ptr() as usize;
    if let (Some(t), Some(d)) = (crate::trace::on(), desc) {
        t.rootsig_serialized(blob_data, crate::trace::root_signature_desc_json(version, d));
    }
    unsafe { hand_out(rt().create_blob(bytes), pp_blob) }
}

/// `D3D12SerializeRootSignature(desc, version, ppBlob, ppErrorBlob)` — returns a real
/// `ID3DBlob` (`GetBufferPointer` / `GetBufferSize` valid).
pub unsafe extern "system" fn d3d12_serialize_root_signature(
    desc: *const c_void,
    version: u32,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HResult {
    rt().telemetry.record("D3D12SerializeRootSignature");
    let d = (!desc.is_null()).then(|| unsafe { &*(desc as *const RootSignatureDescPrefix) });
    unsafe { finish_serialize(version, d, pp_blob, pp_error_blob) }
}

/// `D3D12SerializeVersionedRootSignature(desc, ppBlob, ppErrorBlob)` — public signature has
/// no separate version argument; the version is the first field of the desc.
pub unsafe extern "system" fn d3d12_serialize_versioned_root_signature(
    desc: *const c_void,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HResult {
    rt().telemetry.record("D3D12SerializeVersionedRootSignature");
    let (ver, d) = if desc.is_null() {
        (0, None)
    } else {
        let v = unsafe { &*(desc as *const VersionedRootSignatureDesc) };
        (v.version, Some(&v.desc))
    };
    unsafe { finish_serialize(ver, d, pp_blob, pp_error_blob) }
}

/// `XGCreateTextureComputer(const XG_RESOURCE_DESC* desc, XGTextureAddressComputer** ppComputer)`
/// (`XG_RESOURCE_DESC` is byte-identical to 56-byte `D3D12_RESOURCE_DESC`).
pub unsafe extern "system" fn xg_create_texture_computer(desc: *const c_void, pp_computer: *mut *mut c_void) -> HResult {
    let d = if proxy::plausible_ptr(desc as *const ResourceDesc) {
        unsafe { *(desc as *const ResourceDesc) }
    } else {
        ResourceDesc::default()
    };
    let c = rt().create_texture_computer(d);
    if pp_computer.is_null() {
        unsafe { proxy::com_release(c) };
        return E_POINTER;
    }
    unsafe { *pp_computer = c };
    S_OK
}

/// Verified 3-arg `XGSuggestSwizzleMode(const XG_RESOURCE_DESC* desc, flags, XG_TEXTURE_LAYOUT* outLayout)`
/// (H6 audit fix: writes `0x100` linear layout encoding and returns `S_OK`).
pub unsafe extern "system" fn xg_suggest_swizzle_mode(
    _desc: *const c_void,
    _flags: u32,
    out_layout: *mut u32,
) -> HResult {
    rt().telemetry.record("XGSuggestSwizzleMode");
    if proxy::plausible_ptr(out_layout) {
        unsafe { *out_layout = 0x100 }; // linear swizzle layout encoding
    }
    S_OK
}

/// `DStorageGetFactory(riid, ppFactory)`
pub unsafe extern "system" fn dstorage_get_factory(_riid: *const Guid, pp_factory: *mut *mut c_void) -> HResult {
    let f = rt().create_dstorage_factory();
    if pp_factory.is_null() {
        unsafe { proxy::com_release(f) };
        return E_POINTER;
    }
    unsafe { *pp_factory = f };
    S_OK
}

/// `GameInputCreate(ppGameInput)`
pub unsafe extern "system" fn game_input_create(pp_game_input: *mut *mut c_void) -> HResult {
    let g = rt().create_game_input();
    if pp_game_input.is_null() {
        unsafe { proxy::com_release(g) };
        return E_POINTER;
    }
    unsafe { *pp_game_input = g };
    S_OK
}

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)` (`??0XboxBvhBuilder@@QEAA@...`).
/// The title owns the object's storage; an MSVC x64 constructor hands `this` (`rcx`) back in
/// `rax`, and callers use that return value as the constructed object.
pub unsafe extern "system" fn bvh_builder_construct(this: *mut c_void, device: *mut c_void, flag: u8) -> *mut c_void {
    unsafe { crate::bvh::bvh_construct(this, device, flag) }
}

/// `XboxBvhBuilder::~XboxBvhBuilder()` (`??1XboxBvhBuilder@@QEAA@XZ`): nothing to release.
pub unsafe extern "system" fn bvh_builder_destruct(this: *mut c_void) {
    unsafe { crate::bvh::bvh_destruct(this) }
}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(inputs, streamDesc, info)`
/// (C++ member: `rcx = this`).
pub unsafe extern "system" fn bvh_builder_get_prebuild_info(
    this: *mut c_void,
    inputs: *const c_void,
    stream_desc: *const c_void,
    out_info: *mut c_void,
) {
    unsafe { crate::bvh::bvh_get_prebuild_info(this, inputs, stream_desc, out_info) }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(cmdList6, count, batchedDescs2)`.
pub unsafe extern "system" fn bvh_builder_build_batched_2x(
    this: *mut c_void,
    cmd_list: *mut c_void,
    count: u32,
    batched_descs2: *const c_void,
) {
    unsafe { crate::bvh::bvh_build_batched_2x(this, cmd_list, count, batched_descs2) }
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(cmdList8, count, buildDescs, ptrs)`.
pub unsafe extern "system" fn bvh_builder_rehydrate_batched_2x(
    this: *mut c_void,
    cmd_list: *mut c_void,
    count: u32,
    build_descs: *const c_void,
    ptrs: *const u64,
) -> HResult {
    unsafe { crate::bvh::bvh_rehydrate_batched_2x(this, cmd_list, count, build_descs, ptrs) }
}

/// `XboxBvhBuilder::Set64BitMortonCodes(bool)`.
pub unsafe extern "system" fn bvh_builder_set_64bit_morton_codes(this: *mut c_void, enable: u8) {
    unsafe { crate::bvh::bvh_set_64bit_morton_codes(this, enable) }
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure(cmdList4, dst, src, mode)`.
pub unsafe extern "system" fn bvh_builder_copy_as(
    this: *mut c_void,
    cmd_list: *mut c_void,
    dst: u64,
    src: u64,
    mode: u32,
) {
    unsafe { crate::bvh::bvh_copy_acceleration_structure(this, cmd_list, dst, src, mode) }
}
