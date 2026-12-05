//! Shared COM proxy machinery: the one object layout every Hamlet D3D12.X proxy uses,
//! the generic `IUnknown` / `ID3D12Object` / `ID3D12DeviceChild` slot implementations,
//! the per-slot logging fallbacks that guarantee no vtable slot is ever NULL, and the
//! per-runtime object registry used to validate pointers handed back by the title.
//!
//! ## Vtable layout source
//! Slot orders follow the public desktop Windows SDK `d3d12.h` interface inheritance
//! chains (`ID3D12Device` .. `ID3D12Device11`, `ID3D12GraphicsCommandList` ..
//! `ID3D12GraphicsCommandList10`, ...). Whether the title's `d3d12_x` interfaces use the
//! same order has NOT been verified; every slot without an implementation records
//! `"<Interface>::slot_<N>"` so any divergence shows up in the telemetry report.
//!
//! ## MSVC x64 struct-return ABI (member functions)
//! For a non-static C++ member function MSVC returns every user-defined struct through a
//! hidden pointer, regardless of size: `rcx = this`, `rdx = return buffer`, the declared
//! arguments follow in `r8`, `r9`, stack, and `rax` must hold the return-buffer pointer
//! on return. This applies even to 8-byte structs such as `D3D12_CPU_DESCRIPTOR_HANDLE`,
//! and is why the public C bindings in `d3d12.h` declare e.g.
//! `GetCPUDescriptorHandleForHeapStart(This, D3D12_CPU_DESCRIPTOR_HANDLE *RetVal)`.
//! Every struct-returning slot here (`GetDesc`, `Get{CPU,GPU}DescriptorHandleForHeapStart`,
//! `GetResourceAllocationInfo*`, `GetCustomHeapProperties`, `GetAdapterLuid`, ...) is
//! therefore declared as `fn(this, out: *mut T, args...) -> *mut T`. Plain scalar returns
//! (`UINT64` such as `GetGPUVirtualAddress` / `GetCompletedValue`) come back in `rax`.

use crate::com::{ComHeader, DXGI_ERROR_NOT_FOUND, E_INVALIDARG, E_POINTER, Guid, HResult, S_FALSE, S_OK};
use crate::D3D12XRuntime;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// Interface families (index into [`IFACE_NAMES`] / [`method_names`]).
pub mod iface {
    pub const DEVICE: usize = 0;
    pub const COMMAND_QUEUE: usize = 1;
    pub const COMMAND_ALLOCATOR: usize = 2;
    pub const COMMAND_LIST: usize = 3;
    pub const RESOURCE: usize = 4;
    pub const DESCRIPTOR_HEAP: usize = 5;
    pub const FENCE: usize = 6;
    pub const BLOB: usize = 7;
    pub const HEAP: usize = 8;
    pub const PIPELINE_STATE: usize = 9;
    pub const DEVICE_CHILD: usize = 10;
    pub const XG_TEXTURE_COMPUTER: usize = 11;
    pub const DSTORAGE_FACTORY: usize = 12;
    pub const DSTORAGE_QUEUE: usize = 13;
    pub const DSTORAGE_FILE: usize = 14;
    pub const DSTORAGE_STATUS_ARRAY: usize = 15;
    pub const GAME_INPUT: usize = 16;
    pub const GENERIC_UNKNOWN: usize = 17;
    pub const GAME_INPUT_DEVICE: usize = 18;
    pub const GAME_INPUT_READING: usize = 19;
}

pub const IFACE_NAMES: [&str; 20] = [
    "ID3D12Device",
    "ID3D12CommandQueue",
    "ID3D12CommandAllocator",
    "ID3D12GraphicsCommandList",
    "ID3D12Resource",
    "ID3D12DescriptorHeap",
    "ID3D12Fence",
    "ID3DBlob",
    "ID3D12Heap",
    "ID3D12PipelineState",
    "ID3D12DeviceChild",
    "XGTextureAddressComputer",
    "IDStorageFactoryX",
    "IDStorageQueueX",
    "IDStorageFileX",
    "IDStorageStatusArrayX",
    "IGameInput",
    "IUnknown",
    "IGameInputDevice",
    "IGameInputReading",
];

const UNKNOWN_M: [&str; 3] = ["QueryInterface", "AddRef", "Release"];
const OBJECT_M: [&str; 4] = ["GetPrivateData", "SetPrivateData", "SetPrivateDataInterface", "SetName"];

macro_rules! names {
    ($($s:literal),* $(,)?) => { &[$($s),*] };
}

/// Xbox Series X|S `D3D12Device11_Function_Table` method names by slot beyond `ID3D12Object` (0..6).
static DEVICE_M: &[&str] = names![
    // 7..43: ID3D12Device base (matches desktop)
    "GetNodeCount", "CreateCommandQueue", "CreateCommandAllocator", "CreateGraphicsPipelineState",
    "CreateComputePipelineState", "CreateCommandList", "CheckFeatureSupport", "CreateDescriptorHeap",
    "GetDescriptorHandleIncrementSize", "CreateRootSignature", "CreateConstantBufferView",
    "CreateShaderResourceView", "CreateUnorderedAccessView", "CreateRenderTargetView",
    "CreateDepthStencilView", "CreateSampler", "CopyDescriptors", "CopyDescriptorsSimple",
    "GetResourceAllocationInfo", "GetCustomHeapProperties", "CreateCommittedResource", "CreateHeap",
    "CreatePlacedResource", "CreateReservedResource", "CreateSharedHandle", "OpenSharedHandle",
    "OpenSharedHandleByName", "MakeResident", "Evict", "CreateFence", "GetDeviceRemovedReason",
    "GetCopyableFootprints", "CreateQueryHeap", "SetStablePowerState", "CreateCommandSignature",
    "GetResourceTiling", "GetAdapterLuid",
    // 44..82: Xbox ID3D12Device extensions
    "CreatePlacedResourceX", "CreateComponentPlacedResourceX", "CreatePlacedShaderResourceViewX",
    "CreatePlacedUnorderedAccessViewX", "CreateCommandQueueX", "SetDriverHintX", "SetHangCallbacksX",
    "ReportGpuHangX", "SetDebugFlagsX", "GetDebugFlagsX", "SetDebugCallbackX",
    "CreateDerivedGraphicsPipelineStateX", "SerializeGraphicsPipelineStateX", "DeserializeGraphicsPipelineStateX",
    "EnableManualGraphicsTLBInvalidationX", "GetDefaultMSAAParametersX", "CreateGraphicsPipelineStateX",
    "CreateSamplerX", "CreateComputePipelineStateX", "CreateDerivedComputePipelineStateX",
    "RegisterCustomFenceLocationX", "UnregisterCustomFenceLocationX", "SerializeComputePipelineStateX",
    "DeserializeComputePipelineStateX", "GetGpuHardwareConfigurationX", "SetDebugErrorFilterX",
    "CreatePlacedRawShaderResourceViewX", "CreatePlacedRawUnorderedAccessViewX", "SetGpuMemoryPriorityX",
    "CreateCommandListX", "RegisterPagePoolX", "UnregisterPagePoolX", "CreateCommittedResourceX",
    "CreateComponentPlacedResourceX1", "SetFrameIntervalX", "ScheduleFrameEventX", "WaitFrameEventX",
    "GetFrameStatisticsX", "CreateCounterSetX",
    // 83..85: ID3D12Device1
    "CreatePipelineLibrary", "SetEventOnMultipleFenceCompletion", "SetResidencyPriority",
    // 86: ID3D12Device2
    "CreatePipelineState",
    // 87..89: ID3D12Device3
    "OpenExistingHeapFromAddress", "OpenExistingHeapFromFileMapping", "EnqueueMakeResident",
    // 90..95: ID3D12Device4
    "CreateCommandList1", "CreateProtectedResourceSession", "CreateCommittedResource1", "CreateHeap1",
    "CreateReservedResource1", "GetResourceAllocationInfo1",
    // 96..104: ID3D12Device5
    "CreateLifetimeTracker", "RemoveDevice", "EnumerateMetaCommands", "EnumerateMetaCommandParameters",
    "CreateMetaCommand", "CreateStateObject", "GetRaytracingAccelerationStructurePrebuildInfo",
    "CheckDriverMatchingIdentifier", "StoreDXRStateObjectDescX_DeprecatedUnused",
    // 105: ID3D12Device6
    "SetBackgroundProcessingMode",
    // 106..107: ID3D12Device7
    "AddToStateObject", "CreateProtectedResourceSession1",
    // 108..123: ID3D12Device8 + Xbox X methods
    "GetResourceAllocationInfo2", "CreateCommittedResource2", "CreatePlacedResource1",
    "CreateSamplerFeedbackUnorderedAccessViewX", "GetCopyableFootprints1", "CreateMinMipShaderResourceViewX",
    "SerializeStateObjectX", "DeserializeStateObjectX", "GetRaytracingAccelerationStructurePrebuildInfoX",
    "GetShaderResourceViewPRTLODIndexX", "SetShaderResourceViewPRTLODIndexX", "AddBlobToGpuHangDumpX",
    "RegisterPagePool2X", "SetShaderRecompileCallbackX", "SetCompileTimeShaderPdbPathX", "XboxReserved1",
    // 124..126: ID3D12Device9
    "CreateCommandQueue1", "CreateShaderCacheSession", "ShaderCacheControl",
    // 127..129: ID3D12Device10
    "CreateCommittedResource3", "CreatePlacedResource2", "CreateReservedResource2",
    // 130..138: ID3D12Device11
    "CreateSampler2", "EnableLiveDebuggingX", "ReportGpuHaltX", "CreatePlacedResourceX1",
    "CreateComponentPlacedResourceX2", "IsLiveDebugServerActiveX", "RehydrateRaytracingAccelerationStructureX",
    "ValidateAccelerationStructureBuildDescCrc32X", "QueryBVHStatsCPUX",
];

static QUEUE_M: &[&str] = names![
    "GetDevice", "UpdateTileMappings", "CopyTileMappings", "ExecuteCommandLists", "SetMarker",
    "BeginEvent", "EndEvent", "InsertGpuMarker", "InsertTimingMarker", "Signal", "Wait",
    "GetTimestampFrequency", "GetClockCalibration", "PIXGpuCaptureNextFrame", "PIXGpuBeginCapture",
    "PIXGpuEndCapture", "SuspendX", "ResumeX", "SignalX", "InvalidateGraphicsTLBX", "KickoffX",
    "GetDesc", "CopyPageMappingsX", "ClearPageMappingsX", "CopyPageMappingsBatchX", "PresentX",
    "SetHDRToneMapperX", "Signal2X", "ExecuteCommandLists2X", "EnableLiveDebuggingX", "WaitX",
];

static ALLOC_M: &[&str] = names!["GetDevice", "Reset", "SetAllocatorCallbackX"];

static CMDLIST_M: &[&str] = names![
    // 7..27
    "GetDevice", "GetType", "Close", "Reset", "ClearState", "DrawInstanced", "DrawIndexedInstanced",
    "Dispatch", "CopyBufferRegion", "CopyTextureRegion", "CopyResource", "CopyTiles",
    "ResolveSubresource", "IASetPrimitiveTopology", "RSSetViewports", "RSSetScissorRects",
    "OMSetBlendFactor", "OMSetStencilRef", "SetPipelineState", "ResourceBarrier", "ExecuteBundle",
    // 28..31 (Xbox puts Query/Predication before SetDescriptorHeaps)
    "BeginQuery", "EndQuery", "ResolveQueryData", "SetPredication",
    // 32..61
    "SetDescriptorHeaps", "SetComputeRootSignature", "SetGraphicsRootSignature",
    "SetComputeRootDescriptorTable", "SetGraphicsRootDescriptorTable", "SetComputeRoot32BitConstant",
    "SetGraphicsRoot32BitConstant", "SetComputeRoot32BitConstants", "SetGraphicsRoot32BitConstants",
    "SetComputeRootConstantBufferView", "SetGraphicsRootConstantBufferView",
    "SetComputeRootShaderResourceView", "SetGraphicsRootShaderResourceView",
    "SetComputeRootUnorderedAccessView", "SetGraphicsRootUnorderedAccessView", "IASetIndexBuffer",
    "IASetVertexBuffers", "SOSetTargets", "OMSetRenderTargets", "ClearDepthStencilView",
    "ClearRenderTargetView", "ClearUnorderedAccessViewUint", "ClearUnorderedAccessViewFloat",
    "DiscardResource", "SetMarker", "BeginEvent", "EndEvent", "InsertGpuMarker", "InsertTimingMarker",
    "ExecuteIndirect",
    // 62..106: Xbox GraphicsCommandList extensions
    "CopyMemoryToMemoryX", "FillMemoryWith32BitValueX", "FillMemoryWith64BitValueX",
    "FillMemoryWith128BitValueX", "SetOcclusionQueryControlX", "SetPerfectOcclusionQueriesX",
    "SetHiStencilControlX", "FlushPipelineX", "OMSetDepthBoundsX", "Write32BitValueBottomOfPipeX",
    "Write64BitValueBottomOfPipeX", "Wait32BitValueX", "Wait64BitValueX", "SetPixelShaderDepthForceZOrderX",
    "ExecuteIndirectBundleX", "SetupOrderedAppendCounterX", "WriteGDSX", "ReadGDSX", "DispatchX",
    "SetHiStencilStateX", "RSSetMSAAParametersX", "DrawIndexedX", "NopX", "CopyTextureRegionX",
    "CopyResourceX", "Deprecated_SetPredicationBufferX", "Deprecated_AdvancePredicationX",
    "ExecuteCommandListsX", "Write32BitValueTopOfPipeX", "Write64BitValueTopOfPipeX",
    "Write32BitValueBottomOfShaderX", "GetExecutionCommandSizeX", "CloseBundleX", "KickoffX",
    "RSSetDepthBiasX", "SetGraphicsShaderLimitsX", "SetComputeShaderLimitsX",
    "SetResourceCompressionStateX", "DispatchMeshX", "DriverHintX", "StartCountersX",
    "SampleCountersX", "StopCountersX", "SetDeferredPrimitiveBatchBinningX", "DeferredPrimitiveBreakBatchX",
    // 107..149: GraphicsCommandList1..8
    "AtomicCopyBufferUINT", "AtomicCopyBufferUINT64", "OMSetDepthBounds", "SetSamplePositions",
    "ResolveSubresourceRegion", "SetViewInstanceMask", "WriteBufferImmediate", "SetProtectedResourceSession",
    "BeginRenderPass", "EndRenderPass", "InitializeMetaCommand", "ExecuteMetaCommand",
    "BuildRaytracingAccelerationStructure", "EmitRaytracingAccelerationStructurePostbuildInfo",
    "CopyRaytracingAccelerationStructure", "SetPipelineState1", "DispatchRays", "CpuValidateResultX",
    "BuildRaytracingAccelerationStructureFromCanonicalBVH", "RSSetShadingRate", "RSSetShadingRateImage",
    "RSSetShadingRateX", "DispatchMesh", "BuildRaytracingAccelerationStructureBatchedX",
    "SyncTopOfPipeX", "SyncBottomOfPipeX", "BuildRaytracingAccelerationStructureBatched2X",
    "DispatchRaysX", "PrefetchMemoryX", "PrefetchPipelineStateX", "Write32BitValueBottomOfPipe2X",
    "Write64BitValueBottomOfPipe2X", "ResetX", "ResourceBarrierX", "SetShaderScratchSpaceX",
    "OMSetSampleMaskX", "WritePRTLODStatisticsX", "EnableLiveDebuggingX",
    "SetComputeShaderLaunchParametersX", "Barrier", "OMSetFrontAndBackStencilRef",
    "AllocateFromCommandAllocatorX", "RehydrateRaytracingAccelerationStructureBatchedX",
];

static RESOURCE_M: &[&str] = names![
    "GetDevice", "Map", "Unmap", "GetDesc", "GetGPUVirtualAddress", "WriteToSubresource",
    "ReadFromSubresource", "GetHeapProperties", "GetPlacementDescX", "GetValidationFlagsX",
    "SetValidationFlagsX", "GetProtectedResourceSession", "GetDesc1",
];
static DESC_HEAP_M: &[&str] = names![
    "GetDevice", "GetDesc", "GetCPUDescriptorHandleForHeapStart", "GetGPUDescriptorHandleForHeapStart",
    "GetSamplerBorderColorTableX",
];
static FENCE_M: &[&str] = names![
    "GetDevice", "GetCompletedValue", "SetEventOnCompletion", "Signal", "GetCreationFlags", "GetGpuAddressX",
];
static HEAP_M: &[&str] = names!["GetDevice", "GetDesc", "GetProtectedResourceSession", "GetGpuAddressX"];
static PSO_M: &[&str] = names![
    "GetDevice", "GetCachedBlob", "GetGraphicsDesc", "GetComputeDesc", "GetInformationX",
    "SetOptionX", "PatchShadersX",
];
static CHILD_M: &[&str] = names!["GetDevice"];
static BLOB_M: &[&str] = names!["GetBufferPointer", "GetBufferSize"];
static XG_M: &[&str] = names![
    "AddRef", "Release", "GetResourceLayout", "GetResourceSizeBytes", "GetResourceBaseAlignmentBytes",
    "GetMipLevelOffsetBytes", "GetTexelElementOffsetBytes", "GetTexelCoordinate", "CopyIntoSubresource",
    "CopyFromSubresource", "GetResourceTiling", "GetTextureViewDescriptor", "IsTiledResource",
    "GetSwizzlePatternInfo",
];
static DS_FACTORY_M: &[&str] = names![
    "CreateQueue", "OpenFile", "CreateStatusArray", "SetCpuAffinity", "SetDebugFlags",
    "SetStagingBufferSize", "GetStats", "CreateQueue1",
];
static DS_QUEUE_M: &[&str] = names![
    "EnqueueRequest", "EnqueueStatus", "EnqueueSignal", "Submit", "CancelRequestsWithTag", "Close",
    "GetErrorEvent", "RetrieveErrorRecord", "Query", "EnqueueSetEvent",
];
static DS_FILE_M: &[&str] = names!["Close", "GetHandle"];
static DS_STATUS_M: &[&str] = names!["IsComplete", "GetHResult"];
static GAME_INPUT_M: &[&str] = names![
    "GetCurrentTimestamp", "GetCurrentReading", "GetNextReading", "GetPreviousReading",
    "GetTemporalReading", "RegisterReadingCallback", "RegisterDeviceCallback",
    "RegisterSystemButtonCallback", "RegisterKeyboardLayoutCallback", "StopCallback",
    "UnregisterCallback", "CreateDispatcher", "CreateAggregateDevice", "FindDeviceFromId",
    "FindDeviceFromObject", "FindDeviceFromPlatformHandle", "FindDeviceFromPlatformString",
    "EnableOemDeviceSupport", "SetFocusPolicy",
];
/// `IGameInputDevice` from slot 3 (GameInput.h).
static GAME_INPUT_DEVICE_M: &[&str] = names![
    "GetDeviceInfo", "GetDeviceStatus", "GetBatteryState", "CreateForceFeedbackEffect",
    "IsForceFeedbackMotorPoweredOn", "SetForceFeedbackMotorGain", "SetHapticMotorState",
    "SetRumbleState", "SetInputSynchronizationState", "SendInputSynchronizationHint", "PowerOff",
    "CreateRawDeviceReport", "GetRawDeviceFeature", "SetRawDeviceFeature", "SendRawDeviceOutput",
    "SendRawDeviceOutputWithResponse", "ExecuteRawDeviceIoControl", "AcquireExclusiveRawDeviceAccess",
    "ReleaseExclusiveRawDeviceAccess",
];
/// `IGameInputReading` from slot 3 (GameInput.h).
static GAME_INPUT_READING_M: &[&str] = names![
    "GetInputKind", "GetSequenceNumber", "GetTimestamp", "GetDevice", "GetRawReport",
    "GetControllerAxisCount", "GetControllerAxisState", "GetControllerButtonCount",
    "GetControllerButtonState", "GetControllerSwitchCount", "GetControllerSwitchState",
    "GetKeyCount", "GetKeyState", "GetMouseState", "GetTouchCount", "GetTouchState",
    "GetMotionState", "GetArcadeStickState", "GetFlightStickState", "GetGamepadState",
    "GetRacingWheelState", "GetUiNavigationState",
];

/// Verified Xbox Series X|S method name for `slot` of interface family `iface` (if known).
pub fn method_name(iface_idx: usize, slot: usize) -> Option<&'static str> {
    if iface_idx == iface::XG_TEXTURE_COMPUTER {
        return XG_M.get(slot).copied();
    }
    if slot < 3 {
        return Some(UNKNOWN_M[slot]);
    }
    let d3d12_object = matches!(
        iface_idx,
        iface::DEVICE
            | iface::COMMAND_QUEUE
            | iface::COMMAND_ALLOCATOR
            | iface::COMMAND_LIST
            | iface::RESOURCE
            | iface::DESCRIPTOR_HEAP
            | iface::FENCE
            | iface::HEAP
            | iface::PIPELINE_STATE
            | iface::DEVICE_CHILD
    );
    let base = if d3d12_object {
        if slot < 7 {
            return Some(OBJECT_M[slot - 3]);
        }
        7
    } else {
        3
    };
    let table: &[&str] = match iface_idx {
        iface::DEVICE => DEVICE_M,
        iface::COMMAND_QUEUE => QUEUE_M,
        iface::COMMAND_ALLOCATOR => ALLOC_M,
        iface::COMMAND_LIST => CMDLIST_M,
        iface::RESOURCE => RESOURCE_M,
        iface::DESCRIPTOR_HEAP => DESC_HEAP_M,
        iface::FENCE => FENCE_M,
        iface::HEAP => HEAP_M,
        iface::PIPELINE_STATE => PSO_M,
        iface::DEVICE_CHILD => CHILD_M,
        iface::BLOB => BLOB_M,
        iface::XG_TEXTURE_COMPUTER => XG_M,
        iface::DSTORAGE_FACTORY => DS_FACTORY_M,
        iface::DSTORAGE_QUEUE => DS_QUEUE_M,
        iface::DSTORAGE_FILE => DS_FILE_M,
        iface::DSTORAGE_STATUS_ARRAY => DS_STATUS_M,
        iface::GAME_INPUT => GAME_INPUT_M,
        iface::GAME_INPUT_DEVICE => GAME_INPUT_DEVICE_M,
        iface::GAME_INPUT_READING => GAME_INPUT_READING_M,
        _ => &[],
    };
    table.get(slot - base).copied()
}

// ---------------------------------------------------------------------------------------------
// Object layout
// ---------------------------------------------------------------------------------------------

pub enum PrivateEntry {
    Data(Vec<u8>),
    Iface(*mut c_void),
}

/// Per-interface state carried by a proxy.
pub enum ProxyState {
    None,
    Device,
    Queue(crate::cmd::QueueState),
    Allocator { list_type: u32 },
    CommandList(crate::cmd::CommandListState),
    Resource(crate::resource::ResourceState),
    Heap(crate::resource::HeapState),
    DescriptorHeap(crate::resource::DescriptorHeapState),
    Fence(crate::resource::FenceState),
    Blob(Vec<u8>),
    Pso(crate::pso::PsoState),
    /// `layout` is the parameter list when the blob is one of Hamlet's (see [`crate::gpu`]).
    RootSignature { bytes: Vec<u8>, layout: Option<crate::gpu::RootLayout> },
    /// `ID3D12QueryHeap`: `D3D12_QUERY_HEAP_TYPE` and slot count (m6 p3m14a Z9).
    QueryHeap { heap_type: u32, count: u32 },
    Service(crate::services::ServiceState),
}

/// Every Hamlet D3D12.X proxy uses this layout; `header.vtbl` is the COM vtable pointer.
#[repr(C)]
pub struct ProxyObject {
    pub header: ComHeader<c_void>,
    pub iface: usize,
    pub kind: &'static str,
    /// Parent device (AddRef'd), or null.
    pub device: *mut c_void,
    pub name: Mutex<Option<String>>,
    pub private: Mutex<Vec<(Guid, PrivateEntry)>>,
    pub state: ProxyState,
}

impl Drop for ProxyObject {
    fn drop(&mut self) {
        if let Ok(list) = self.private.get_mut() {
            for (_, e) in list.drain(..) {
                if let PrivateEntry::Iface(p) = e {
                    unsafe { com_release(p) };
                }
            }
        }
        if !self.device.is_null() {
            unsafe { com_release(self.device) };
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ObjectCounts {
    pub created: u64,
    pub destroyed: u64,
    pub live: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FallbackSlotHit {
    pub interface: String,
    pub slot: usize,
    /// Public desktop-header method name at this slot (layout unverified for the title).
    pub desktop_header_method: Option<&'static str>,
    pub calls: u64,
}

/// Per-runtime registry of live proxies and bookkeeping that spans objects.
pub struct ProxyRegistry {
    live: Mutex<HashMap<usize, usize>>,
    counts: Mutex<BTreeMap<&'static str, ObjectCounts>>,
    fallback_hits: Mutex<BTreeMap<(String, usize, usize), u64>>,
    descriptor_ranges: RwLock<Vec<(usize, usize)>>,
    shared_handles: Mutex<HashMap<usize, usize>>,
    next_handle: AtomicU64,
    next_reserved_va: AtomicU64,
    pub(crate) primary_device: Mutex<usize>,
}

impl Default for ProxyRegistry {
    fn default() -> Self {
        Self {
            live: Mutex::new(HashMap::new()),
            counts: Mutex::new(BTreeMap::new()),
            fallback_hits: Mutex::new(BTreeMap::new()),
            descriptor_ranges: RwLock::new(Vec::new()),
            shared_handles: Mutex::new(HashMap::new()),
            next_handle: AtomicU64::new(0x4000),
            // Reserved resources get GPU VAs above the 47-bit user range: unique, aligned, and
            // non-canonical for the CPU so an accidental CPU dereference faults loudly.
            next_reserved_va: AtomicU64::new(0x0001_0000_0000_0000),
            primary_device: Mutex::new(0),
        }
    }
}

impl ProxyRegistry {
    pub fn iface_of(&self, ptr: *const c_void) -> Option<usize> {
        if ptr.is_null() {
            return None;
        }
        self.live.lock().unwrap().get(&(ptr as usize)).copied()
    }

    /// Every live proxy of one interface family (diagnostics only: this walks the registry).
    pub(crate) fn live_of(&self, iface_idx: usize) -> Vec<usize> {
        self.live.lock().unwrap().iter().filter(|e| *e.1 == iface_idx).map(|e| *e.0).collect()
    }

    pub fn object_counts(&self) -> BTreeMap<String, ObjectCounts> {
        self.counts.lock().unwrap().iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    pub fn fallback_hits(&self) -> Vec<FallbackSlotHit> {
        self.fallback_hits
            .lock()
            .unwrap()
            .iter()
            .map(|((kind, fam, slot), calls)| FallbackSlotHit {
                interface: kind.clone(),
                slot: *slot,
                desktop_header_method: method_name(*fam, *slot),
                calls: *calls,
            })
            .collect()
    }

    pub fn register_descriptor_range(&self, start: usize, len: usize) {
        self.descriptor_ranges.write().unwrap().push((start, start + len));
    }

    /// m6 p3la: frontend texture indices held by any SRV / UAV descriptor record
    /// (`[index, _, _, tag]`, 32-byte slots) in a live descriptor heap: views the title can
    /// still bind. Heaps are Hamlet allocations, read under the range lock (no heap is freed
    /// meanwhile). Other heap types may add stray values, which only keeps more views.
    pub fn descriptor_texture_indices(&self) -> HashSet<u32> {
        let mut out = HashSet::new();
        let ranges = self.descriptor_ranges.read().unwrap();
        for &(s, e) in ranges.iter() {
            let mut a = s;
            while a + 32 <= e {
                // SAFETY: `[s, e)` is a live heap allocation (unregistered before it is freed).
                let (index, tag) = unsafe { (std::ptr::read_unaligned(a as *const u64), std::ptr::read_unaligned((a + 24) as *const u64)) };
                if tag == crate::device::DESC_TAG_SRV as u64 || tag == crate::device::DESC_TAG_UAV as u64 {
                    out.insert(index as u32);
                }
                a += 32;
            }
        }
        out
    }

    pub fn unregister_descriptor_range(&self, start: usize) {
        self.descriptor_ranges.write().unwrap().retain(|r| r.0 != start);
    }

    fn range_contains(ranges: &[(usize, usize)], addr: usize, len: usize) -> bool {
        if addr == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(len) else { return false };
        ranges.iter().any(|&(s, e)| addr >= s && end <= e)
    }

    /// `true` if `[addr, addr+len)` lies inside one live descriptor heap allocation.
    pub fn descriptor_range_valid(&self, addr: usize, len: usize) -> bool {
        let ranges = self.descriptor_ranges.read().unwrap();
        Self::range_contains(&ranges, addr, len)
    }

    /// Run `f` while holding the descriptor-range read lock if `[addr, addr+len)` lies inside
    /// a live descriptor heap, preventing concurrent heap teardown during the memory access.
    pub fn with_valid_descriptor_range<R>(&self, addr: usize, len: usize, f: impl FnOnce() -> R) -> Option<R> {
        let ranges = self.descriptor_ranges.read().unwrap();
        Self::range_contains(&ranges, addr, len).then(f)
    }

    /// Run `f` while holding the descriptor-range read lock if both `[dst, dst+len)` and
    /// `[src, src+len)` lie inside live descriptor heaps.
    pub fn with_valid_descriptor_pair<R>(&self, dst: usize, src: usize, len: usize, f: impl FnOnce() -> R) -> Option<R> {
        let ranges = self.descriptor_ranges.read().unwrap();
        (Self::range_contains(&ranges, dst, len) && Self::range_contains(&ranges, src, len)).then(f)
    }

    pub fn alloc_reserved_va(&self, size: u64) -> u64 {
        let size = size.max(1).div_ceil(0x10000) * 0x10000;
        self.next_reserved_va.fetch_add(size, Ordering::Relaxed)
    }

    pub fn new_shared_handle(&self, object: *mut c_void) -> usize {
        let h = self.next_handle.fetch_add(4, Ordering::Relaxed) as usize;
        self.shared_handles.lock().unwrap().insert(h, object as usize);
        h
    }

    pub fn shared_handle_object(&self, h: usize) -> Option<*mut c_void> {
        self.shared_handles.lock().unwrap().get(&h).map(|&p| p as *mut c_void)
    }

    fn note_fallback(&self, kind: &str, fam: usize, slot: usize) {
        *self.fallback_hits.lock().unwrap().entry((kind.to_string(), fam, slot)).or_insert(0) += 1;
    }
}

impl D3D12XRuntime {
    /// Allocate a proxy. `device` (if non-null, must be a live proxy) is AddRef'd and
    /// released when the proxy is destroyed.
    pub(crate) fn new_proxy(
        &self,
        iface_idx: usize,
        kind: &'static str,
        vtbl: *const c_void,
        device: *mut c_void,
        state: ProxyState,
    ) -> *mut c_void {
        if !device.is_null() {
            unsafe { com_add_ref(device) };
        }
        let mut header = ComHeader::new(vtbl, self.alloc_id(), self as *const _);
        // Set Xbox Series X|S inline object fields:
        // - ID3D12Device: +0x10 = m_NullConstantBufferAddress, +0x18 = m_OutOfLineFlags (1 = always call out-of-line)
        // - ID3D12CommandQueue: +0x10 = m_Type (D3D12_COMMAND_LIST_TYPE)
        // - ID3D12GraphicsCommandList: +0x10 = m_Type (m_Putter at +0x18..+0x40 stays 0 -> out-of-line)
        match &state {
            ProxyState::Device => {
                header.inline_fields[1] = 1; // OutOfLineFlags_Common = 0x1
            }
            ProxyState::Queue(q) => {
                header.inline_fields[0] = q.desc.list_type as u64;
            }
            ProxyState::CommandList(c) => {
                header.inline_fields[0] = c.list_type as u64;
            }
            _ => {}
        }
        let obj = Box::new(ProxyObject {
            header,
            iface: iface_idx,
            kind,
            device,
            name: Mutex::new(None),
            private: Mutex::new(Vec::new()),
            state,
        });
        let p = Box::into_raw(obj) as *mut c_void;
        self.reg.live.lock().unwrap().insert(p as usize, iface_idx);
        let mut c = self.reg.counts.lock().unwrap();
        let e = c.entry(kind).or_default();
        e.created += 1;
        e.live += 1;
        p
    }

    /// Resolve a pointer the title passed in as one of our live proxies of family `iface_idx`.
    pub(crate) fn proxy_of<'a>(&self, ptr: *const c_void, iface_idx: usize) -> Option<&'a ProxyObject> {
        (self.reg.iface_of(ptr) == Some(iface_idx)).then(|| unsafe { &*(ptr as *const ProxyObject) })
    }

    /// Resolve any live proxy regardless of family.
    pub(crate) fn any_proxy<'a>(&self, ptr: *const c_void) -> Option<&'a ProxyObject> {
        self.reg.iface_of(ptr).map(|_| unsafe { &*(ptr as *const ProxyObject) })
    }
}

unsafe fn destroy(this: *mut c_void) {
    let o = unsafe { &*(this as *const ProxyObject) };
    let rt = unsafe { &*o.header.runtime };
    rt.reg.live.lock().unwrap().remove(&(this as usize));
    match o.state {
        ProxyState::DescriptorHeap(ref d) => {
            rt.reg.unregister_descriptor_range(d.mem.ptr() as usize);
            rt.gpu.unregister_range(d.mem.ptr() as u64, d.mem.len() as u64);
        }
        ProxyState::Heap(ref h) => rt.gpu.unregister_range(h.mem.ptr() as u64, h.mem.len() as u64),
        ProxyState::Resource(ref r) => {
            if r.backing.cpu().is_some() {
                rt.gpu.unregister_range(r.gpu_va, r.size);
                rt.gpu.unregister_texture(r.gpu_va, this as usize);
            }
            rt.gpu.unregister_target_base(r.gpu_va, this as u64);
            let has_target_flags = r.desc.flags
                & (crate::com::RESOURCE_FLAG_ALLOW_RENDER_TARGET
                    | crate::com::RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                    | crate::com::RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                != 0;
            if has_target_flags || r.desc.dimension == crate::com::RESOURCE_DIMENSION_TEXTURE2D {
                crate::device::forget_depth_storage(this as u64);
                hamlet_vk::targets::queue_released_target(this as u64);
            }
            if r.desc.dimension == crate::com::RESOURCE_DIMENSION_TEXTURE3D
                || (r.desc.dimension == crate::com::RESOURCE_DIMENSION_TEXTURE1D
                    && (r.desc.flags & crate::com::RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0)
            {
                hamlet_vk::volumes::queue_released_volume(this as u64);
            }
            rt.gpu.bc_destroy(this as u64);
        }
        ProxyState::Service(crate::services::ServiceState::DsFile { .. }) => {
            crate::services::chunk_cache_forget(this as usize);
        }
        _ => {}
    }
    {
        let mut c = rt.reg.counts.lock().unwrap();
        let e = c.entry(o.kind).or_default();
        e.destroyed += 1;
        e.live = e.live.saturating_sub(1);
    }
    drop(unsafe { Box::from_raw(this as *mut ProxyObject) });
}

// ---------------------------------------------------------------------------------------------
// Helpers used by every interface module
// ---------------------------------------------------------------------------------------------

/// # Safety
/// `this` must be a live [`ProxyObject`].
pub unsafe fn obj<'a>(this: *mut c_void) -> &'a ProxyObject {
    unsafe { &*(this as *const ProxyObject) }
}

/// # Safety
/// `this` must be a live [`ProxyObject`].
pub unsafe fn rt<'a>(this: *mut c_void) -> &'a D3D12XRuntime {
    unsafe { &*obj(this).header.runtime }
}

/// Record `"<kind>::<method>"` in the owning runtime's telemetry.
///
/// # Safety
/// `this` must be a live [`ProxyObject`].
pub unsafe fn rec(this: *mut c_void, method: &str) {
    let o = unsafe { obj(this) };
    unsafe { &*o.header.runtime }.telemetry.record(&format!("{}::{}", o.kind, method));
    crate::callring::push(o.kind, method, this as u64);
    if let Some(t) = crate::trace::on() {
        t.call(o, method);
    }
}

/// AddRef any COM pointer through its own vtable.
///
/// # Safety
/// `p` must be null or a valid COM object.
pub unsafe fn com_add_ref(p: *mut c_void) -> u32 {
    if p.is_null() {
        return 0;
    }
    unsafe {
        let vt = *(p as *const *const crate::com::IUnknownVtbl);
        ((*vt).add_ref)(p)
    }
}

/// Release any COM pointer through its own vtable.
///
/// # Safety
/// `p` must be null or a valid COM object.
pub unsafe fn com_release(p: *mut c_void) -> u32 {
    if p.is_null() {
        return 0;
    }
    unsafe {
        let vt = *(p as *const *const crate::com::IUnknownVtbl);
        ((*vt).release)(p)
    }
}

/// Hand a freshly created proxy to a `void** ppv` out-parameter. A null `ppv` follows the
/// D3D12 "validate only" convention: the object is released and `S_FALSE` returned.
///
/// # Safety
/// `ppv` must be null or writable; `p` a live proxy holding one reference.
pub unsafe fn hand_out(p: *mut c_void, ppv: *mut *mut c_void) -> HResult {
    if ppv.is_null() {
        unsafe { com_release(p) };
        return S_FALSE;
    }
    unsafe { *ppv = p };
    S_OK
}

/// Write a null to an optional out-pointer.
///
/// # Safety
/// `ppv` must be null or writable.
pub unsafe fn null_out(ppv: *mut *mut c_void) {
    if !ppv.is_null() {
        unsafe { *ppv = std::ptr::null_mut() };
    }
}

/// Decode a NUL-terminated UTF-16 string (bounded to 1024 units).
///
/// # Safety
/// `s` must be null or point to a NUL-terminated UTF-16 string.
pub unsafe fn wide_to_string(s: *const u16) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < 1024 && unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    Some(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(s, len) }))
}

/// Pointers below this are treated as "not a pointer" by provisional (unverified-layout)
/// implementations before they write through them.
pub const MIN_PLAUSIBLE_PTR: usize = 0x10000;

pub fn plausible_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_PLAUSIBLE_PTR && (p as usize) % std::mem::align_of::<T>().max(1) == 0
}

// ---------------------------------------------------------------------------------------------
// Generic slots
// ---------------------------------------------------------------------------------------------

pub unsafe extern "system" fn proxy_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> HResult {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        rec(this, "QueryInterface");
        if !riid.is_null() {
            let g = *riid;
            rec(this, &format!("QueryInterface{}", g.to_braced_string()));
            if obj(this).iface == iface::DEVICE && crate::dxgi::is_dxgi_device_iid(&g) {
                let dxgi_dev = rt(this).create_dxgi_device(this);
                *out = dxgi_dev;
                return S_OK;
            }
        }
        com_add_ref(this);
        *out = this;
    }
    S_OK
}

pub unsafe extern "system" fn proxy_add_ref(this: *mut c_void) -> u32 {
    unsafe {
        rec(this, "AddRef");
        obj(this).header.add_ref()
    }
}

pub unsafe extern "system" fn proxy_release(this: *mut c_void) -> u32 {
    unsafe {
        rec(this, "Release");
        let rem = obj(this).header.release();
        if rem == 0 {
            destroy(this);
        }
        rem
    }
}

unsafe extern "system" fn obj_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    p_size: *mut u32,
    p_data: *mut c_void,
) -> HResult {
    unsafe { rec(this, "GetPrivateData") };
    if guid.is_null() || p_size.is_null() {
        return E_INVALIDARG;
    }
    let o = unsafe { obj(this) };
    let g = unsafe { *guid };
    let list = o.private.lock().unwrap();
    let Some((_, e)) = list.iter().find(|(k, _)| *k == g) else {
        unsafe { *p_size = 0 };
        return DXGI_ERROR_NOT_FOUND;
    };
    let (bytes, iface): (&[u8], *mut c_void) = match e {
        PrivateEntry::Data(v) => (v.as_slice(), std::ptr::null_mut()),
        PrivateEntry::Iface(p) => (&[], *p),
    };
    let need = if iface.is_null() { bytes.len() } else { 8 } as u32;
    if p_data.is_null() {
        unsafe { *p_size = need };
        return S_OK;
    }
    if unsafe { *p_size } < need {
        unsafe { *p_size = need };
        return crate::com::E_FAIL;
    }
    unsafe {
        if iface.is_null() {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p_data as *mut u8, bytes.len());
        } else {
            com_add_ref(iface);
            *(p_data as *mut *mut c_void) = iface;
        }
        *p_size = need;
    }
    S_OK
}

unsafe extern "system" fn obj_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    size: u32,
    p_data: *const c_void,
) -> HResult {
    unsafe { rec(this, "SetPrivateData") };
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let g = unsafe { *guid };
    let mut list = unsafe { obj(this) }.private.lock().unwrap();
    if let Some(pos) = list.iter().position(|(k, _)| *k == g) {
        if let (_, PrivateEntry::Iface(p)) = list.remove(pos) {
            unsafe { com_release(p) };
        }
    }
    if !p_data.is_null() && size > 0 {
        let v = unsafe { std::slice::from_raw_parts(p_data as *const u8, size as usize) }.to_vec();
        list.push((g, PrivateEntry::Data(v)));
    }
    S_OK
}

unsafe extern "system" fn obj_set_private_data_interface(
    this: *mut c_void,
    guid: *const Guid,
    unk: *mut c_void,
) -> HResult {
    unsafe { rec(this, "SetPrivateDataInterface") };
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let g = unsafe { *guid };
    let mut list = unsafe { obj(this) }.private.lock().unwrap();
    if let Some(pos) = list.iter().position(|(k, _)| *k == g) {
        if let (_, PrivateEntry::Iface(p)) = list.remove(pos) {
            unsafe { com_release(p) };
        }
    }
    if !unk.is_null() {
        unsafe { com_add_ref(unk) };
        list.push((g, PrivateEntry::Iface(unk)));
    }
    S_OK
}

unsafe extern "system" fn obj_set_name(this: *mut c_void, name: *const u16) -> HResult {
    unsafe {
        rec(this, "SetName");
        *obj(this).name.lock().unwrap() = wide_to_string(name);
    }
    S_OK
}

unsafe extern "system" fn child_get_device(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "GetDevice") };
    if ppv.is_null() {
        return E_POINTER;
    }
    let dev = unsafe { obj(this) }.device;
    if dev.is_null() {
        unsafe { *ppv = std::ptr::null_mut() };
        return crate::com::E_NOINTERFACE;
    }
    unsafe { proxy_qi(dev, riid, ppv) }
}

/// Shared body of every unimplemented slot: records `"<kind>::slot_<N>"`, returns `S_OK`.
///
/// # Safety
/// `this` must be null or a live proxy.
pub unsafe fn slot_fallback(fam: usize, slot: usize, this: *mut c_void) -> HResult {
    if this.is_null() {
        return S_OK;
    }
    let o = unsafe { obj(this) };
    let rt = unsafe { &*o.header.runtime };
    rt.telemetry.record(&format!("{}::slot_{}", o.kind, slot));
    crate::callring::push(o.kind, method_name(fam, slot).unwrap_or("slot_?"), this as u64);
    rt.reg.note_fallback(o.kind, fam, slot);
    S_OK
}

/// Shared body of "log-only" slots: records `"<kind>::<PublicMethodName>"`, returns `S_OK`.
/// `regs` are the raw `rdx`, `r8`, `r9` of the call, kept only by the opt-in draw trace.
///
/// # Safety
/// `this` must be null or a live proxy.
pub unsafe fn slot_named(fam: usize, slot: usize, this: *mut c_void, regs: [usize; 3]) -> HResult {
    if this.is_null() {
        return S_OK;
    }
    match method_name(fam, slot) {
        Some(m) => unsafe { rec(this, m) },
        None => return unsafe { slot_fallback(fam, slot, this) },
    }
    crate::callring::amend_args(regs.map(|r| r as u64));
    if let Some(t) = crate::trace::on() {
        t.named_args(unsafe { obj(this) }, regs);
    }
    S_OK
}

/// Defines a family-specific fallback trampoline generic over the slot index, so that
/// `name::<N>` is a distinct function per slot (e.g. `device_unimpl_slot::<44>`).
macro_rules! define_fallback {
    ($name:ident, $named:ident, $fam:expr) => {
        pub unsafe extern "system" fn $name<const N: usize>(this: *mut ::std::ffi::c_void) -> $crate::com::HResult {
            unsafe { $crate::proxy::slot_fallback($fam, N, this) }
        }
        // The three extra integer parameters are whatever `rdx`, `r8`, `r9` held; reading
        // them is harmless on Win64 for a slot the title calls with fewer arguments.
        #[allow(dead_code)]
        pub unsafe extern "system" fn $named<const N: usize>(
            this: *mut ::std::ffi::c_void,
            a1: usize,
            a2: usize,
            a3: usize,
        ) -> $crate::com::HResult {
            unsafe { $crate::proxy::slot_named($fam, N, this, [a1, a2, a3]) }
        }
    };
}
pub(crate) use define_fallback;

/// `[f::<0>, f::<1>, ... f::<N-1>]` as raw slot pointers, for the table sizes used here.
macro_rules! fallback_slots {
    ($f:ident; $($n:literal)*) => { [$($f::<$n> as *const (),)*] };
    ($f:ident, 6) => { $crate::proxy::fallback_slots!($f; 0 1 2 3 4 5) };
    ($f:ident, 17) => { $crate::proxy::fallback_slots!($f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16) };
    ($f:ident, 24) => { $crate::proxy::fallback_slots!($f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23) };
    ($f:ident, 25) => { $crate::proxy::fallback_slots!($f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24) };
    ($f:ident, 32) => { $crate::proxy::fallback_slots!($f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31) };
    ($f:ident, 33) => { $crate::proxy::fallback_slots!($f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32) };
    ($f:ident, 40) => { $crate::proxy::fallback_slots!($f;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39) };
    ($f:ident, 96) => { $crate::proxy::fallback_slots!($f;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
        64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95) };
    ($f:ident, 140) => { $crate::proxy::fallback_slots!($f;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
        64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
        96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119
        120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139) };
    ($f:ident, 152) => { $crate::proxy::fallback_slots!($f;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
        64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
        96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119
        120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139
        140 141 142 143 144 145 146 147 148 149 150 151) };
}
pub(crate) use fallback_slots;

/// Install `IUnknown` (0..2).
pub const fn fill_unknown<const N: usize>(t: &mut [*const (); N]) {
    t[0] = proxy_qi as *const ();
    t[1] = proxy_add_ref as *const ();
    t[2] = proxy_release as *const ();
}

/// Install `IUnknown` + `ID3D12Object` (0..6).
pub const fn fill_object<const N: usize>(t: &mut [*const (); N]) {
    fill_unknown(t);
    t[3] = obj_get_private_data as *const ();
    t[4] = obj_set_private_data as *const ();
    t[5] = obj_set_private_data_interface as *const ();
    t[6] = obj_set_name as *const ();
}

/// Install `IUnknown` + `ID3D12Object` + `ID3D12DeviceChild::GetDevice` (0..7).
pub const fn fill_device_child<const N: usize>(t: &mut [*const (); N]) {
    fill_object(t);
    t[7] = child_get_device as *const ();
}
