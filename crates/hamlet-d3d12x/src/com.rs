use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use serde::Serialize;

pub type HResult = i32;
pub const S_OK: HResult = 0;
pub const E_NOTIMPL: HResult = 0x8000_4001u32 as i32;
pub const E_NOINTERFACE: HResult = 0x8000_4002u32 as i32;
pub const E_INVALIDARG: HResult = 0x8007_0057u32 as i32;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// Thread-safe D3D12.X COM call telemetry tracker.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CallTelemetrySnapshot {
    pub call_counts: BTreeMap<String, u64>,
    pub first_seen_order: Vec<String>,
}

#[derive(Default)]
pub struct CallTelemetry {
    inner: Mutex<CallTelemetrySnapshot>,
}

impl CallTelemetry {
    pub fn record(&self, method: &str) {
        let mut guard = self.inner.lock().unwrap();
        let is_first = {
            let entry = guard.call_counts.entry(method.to_string()).or_insert(0);
            *entry += 1;
            *entry == 1
        };
        if is_first {
            guard.first_seen_order.push(method.to_string());
        }
    }

    pub fn snapshot(&self) -> CallTelemetrySnapshot {
        self.inner.lock().unwrap().clone()
    }
}

/// Clean-room COM / `IGraphicsUnknown` header shared by every Hamlet D3D12.X object.
///
/// Layout matches verified Xbox Series X|S inline object headers (16-byte aligned):
/// - `+0x00`: `vtbl` (`m_pFunction`)
/// - `+0x08`: `flags` (`m_PrivateDataPresent:1 | m_DisableCollectiveRefCount:1 | ...`)
/// - `+0x0C`: `ref_count` (`m_RefCount`, shared with inline AddRef/Release)
/// - `+0x10..+0x570`: zeroed title-visible inline prefix (`0x560` bytes -> total `0x570 >= 0x568`
///   `sizeof(ID3D12GraphicsCommandList)` so unconditional inline writes like `SetPipelineState`
///   at `+0x544..+0x564` and `SetPredication` at `+0x143` stay safely inside the proxy;
///   keeping `+0x18..+0x40` zero forces all putter-gated command-list methods out-of-line;
///   for `ID3D12Device`, `+0x18` is set to `1` (`OutOfLineFlags_Common`);
///   for `ID3D12CommandQueue` & `ID3D12GraphicsCommandList`, `+0x10` is set to `m_Type`).
#[repr(C, align(16))]
pub struct ComHeader<V> {
    pub vtbl: *const V,
    pub flags: AtomicU32,
    pub ref_count: AtomicU32,
    pub inline_fields: [u64; 172],
    pub object_id: u64,
    pub runtime: *const crate::D3D12XRuntime,
}

impl<V> ComHeader<V> {
    pub fn new(vtbl: *const V, object_id: u64, runtime: *const crate::D3D12XRuntime) -> Self {
        Self {
            vtbl,
            flags: AtomicU32::new(0),
            ref_count: AtomicU32::new(1),
            inline_fields: [0; 172],
            object_id,
            runtime,
        }
    }

    pub fn add_ref(&self) -> u32 {
        self.ref_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn release(&self) -> u32 {
        self.ref_count
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1)
    }
}

/// Minimal `IUnknown` vtable prefix (slots 0..2).
#[repr(C)]
pub struct IUnknownVtbl {
    pub query_interface:
        unsafe extern "system" fn(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> HResult,
    pub add_ref: unsafe extern "system" fn(this: *mut c_void) -> u32,
    pub release: unsafe extern "system" fn(this: *mut c_void) -> u32,
}

/// Clean-room shader bytecode descriptor (`D3D12_SHADER_BYTECODE`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ShaderBytecode {
    pub p_shader_bytecode: *const u8,
    pub bytecode_length: usize,
}

/// Clean-room compute PSO descriptor (`D3D12_COMPUTE_PIPELINE_STATE_DESC` prefix).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ComputePipelineStateDesc {
    pub p_root_signature: *mut c_void,
    pub cs: ShaderBytecode,
    pub node_mask: u32,
}

pub const S_FALSE: HResult = 1;
pub const E_FAIL: HResult = 0x8000_4005u32 as i32;
pub const E_POINTER: HResult = 0x8000_4003u32 as i32;
pub const E_OUTOFMEMORY: HResult = 0x8007_000Eu32 as i32;
pub const DXGI_ERROR_NOT_FOUND: HResult = 0x887A_0002u32 as i32;
pub const DXGI_ERROR_UNSUPPORTED: HResult = 0x887A_0004u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)`.
pub const E_FILE_NOT_FOUND: HResult = 0x8007_0002u32 as i32;

impl Guid {
    /// Registry-style `{xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx}` text form.
    pub fn to_braced_string(&self) -> String {
        let d = &self.data4;
        format!(
            "{{{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}}}",
            self.data1, self.data2, self.data3, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
        )
    }
}

/// Raw COM vtable of `N` slots. Every slot holds a real function pointer (no NULL slots).
#[repr(C)]
pub struct RawVtbl<const N: usize>(pub [*const (); N]);

unsafe impl<const N: usize> Sync for RawVtbl<N> {}
unsafe impl<const N: usize> Send for RawVtbl<N> {}

impl<const N: usize> RawVtbl<N> {
    pub const LEN: usize = N;
    pub fn as_ptr(&'static self) -> *const c_void {
        self as *const Self as *const c_void
    }
    pub fn slots(&self) -> &[*const (); N] {
        &self.0
    }
}

// ---------------------------------------------------------------------------------------------
// Clean-room x64 layouts of the public D3D12 structures the proxies read or write.
// Offsets/sizes follow the public Windows SDK `d3d12.h` ABI (natural C alignment).
// ---------------------------------------------------------------------------------------------

/// `D3D12_COMMAND_QUEUE_DESC` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct CommandQueueDesc {
    pub list_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

/// `D3D12_DESCRIPTOR_HEAP_DESC` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct DescriptorHeapDesc {
    pub heap_type: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub node_mask: u32,
}

pub const DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
pub const DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;
pub const DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
pub const DESCRIPTOR_HEAP_TYPE_DSV: u32 = 3;

/// `DXGI_SAMPLE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct SampleDesc {
    pub count: u32,
    pub quality: u32,
}

/// `D3D12_RESOURCE_DESC` (56 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: SampleDesc,
    pub layout: u32,
    pub flags: u32,
}

/// `D3D12_RESOURCE_DESC1` (64 bytes): flattened fields of `ResourceDesc` + `SamplerFeedbackMipRegion`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceDesc1 {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: SampleDesc,
    pub layout: u32,
    pub flags: u32,
    pub sampler_feedback_mip_region: [u32; 3],
}

impl ResourceDesc1 {
    pub fn base(&self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_desc: self.sample_desc,
            layout: self.layout,
            flags: self.flags,
        }
    }

    pub fn from_base(b: ResourceDesc) -> Self {
        Self {
            dimension: b.dimension,
            alignment: b.alignment,
            width: b.width,
            height: b.height,
            depth_or_array_size: b.depth_or_array_size,
            mip_levels: b.mip_levels,
            format: b.format,
            sample_desc: b.sample_desc,
            layout: b.layout,
            flags: b.flags,
            sampler_feedback_mip_region: [0; 3],
        }
    }
}

pub const RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
pub const RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;
pub const RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
/// `D3D12_RESOURCE_FLAGS`.
pub const RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub const RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
pub const RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;

/// `D3D12_HEAP_PROPERTIES` (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct HeapProperties {
    pub heap_type: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

/// `D3D12_HEAP_DESC` (48 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct HeapDesc {
    pub size_in_bytes: u64,
    pub properties: HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResourceAllocationInfo {
    pub size_in_bytes: u64,
    pub alignment: u64,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO1` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceAllocationInfo1 {
    pub offset: u64,
    pub alignment: u64,
    pub size_in_bytes: u64,
}

/// `D3D12_SUBRESOURCE_FOOTPRINT` (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` (32 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: SubresourceFootprint,
}

/// `D3D12_RANGE`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Range {
    pub begin: usize,
    pub end: usize,
}

/// Prefix of `D3D12_GRAPHICS_PIPELINE_STATE_DESC`: root signature + the five classic stages.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GraphicsPipelineStateDescPrefix {
    pub p_root_signature: *mut c_void,
    pub vs: ShaderBytecode,
    pub ps: ShaderBytecode,
    pub ds: ShaderBytecode,
    pub hs: ShaderBytecode,
    pub gs: ShaderBytecode,
}

/// `D3D12_PIPELINE_STATE_STREAM_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PipelineStateStreamDesc {
    pub size_in_bytes: usize,
    pub p_pipeline_state_subobject_stream: *mut c_void,
}

/// Common prefix of `D3D12_ROOT_SIGNATURE_DESC` / `_DESC1` / `_DESC2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RootSignatureDescPrefix {
    pub num_parameters: u32,
    pub p_parameters: *const c_void,
    pub num_static_samplers: u32,
    pub p_static_samplers: *const c_void,
    pub flags: u32,
}

/// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`: version + union (all members share the prefix above).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VersionedRootSignatureDesc {
    pub version: u32,
    pub desc: RootSignatureDescPrefix,
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConstantBufferViewDesc {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
}

/// Prefix of `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BuildRaytracingInputsPrefix {
    pub as_type: u32,
    pub flags: u32,
    pub num_descs: u32,
    pub descs_layout: u32,
    pub p_descs: *const c_void,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RaytracingPrebuildInfo {
    pub result_data_max_size_in_bytes: u64,
    pub scratch_data_size_in_bytes: u64,
    pub update_scratch_data_size_in_bytes: u64,
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn public_d3d12_struct_layouts_match_x64_abi() {
        assert_eq!(size_of::<ResourceDesc>(), 56);
        assert_eq!(offset_of!(ResourceDesc, width), 16);
        assert_eq!(offset_of!(ResourceDesc, format), 32);
        assert_eq!(offset_of!(ResourceDesc, flags), 48);
        assert_eq!(size_of::<ResourceDesc1>(), 64);
        assert_eq!(size_of::<HeapProperties>(), 20);
        assert_eq!(size_of::<HeapDesc>(), 48);
        assert_eq!(offset_of!(HeapDesc, alignment), 32);
        assert_eq!(size_of::<PlacedSubresourceFootprint>(), 32);
        assert_eq!(size_of::<CommandQueueDesc>(), 16);
        assert_eq!(size_of::<DescriptorHeapDesc>(), 16);
        assert_eq!(size_of::<GraphicsPipelineStateDescPrefix>(), 88);
        assert_eq!(size_of::<ComputePipelineStateDesc>(), 32);
        assert_eq!(size_of::<RootSignatureDescPrefix>(), 40);
        assert_eq!(std::mem::offset_of!(VersionedRootSignatureDesc, desc), 8);
        assert_eq!(size_of::<RaytracingPrebuildInfo>(), 24);
    }
}
