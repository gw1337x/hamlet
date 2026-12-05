//! End-to-end tests that drive the proxies purely through their COM vtables, the way the
//! title does.

use super::*;
use crate::com::*;
use crate::exports::*;
use crate::proxy::iface;
use hamlet_rdna::kernels;
use std::ffi::c_void;
use std::ptr::null_mut;

/// Fetch vtable slot `idx` of a COM object as function type `F`.
unsafe fn vfn<F: Copy>(obj: *mut c_void, idx: usize) -> F {
    unsafe {
        let vt = *(obj as *const *const *const ());
        let p = *vt.add(idx);
        assert!(!p.is_null(), "slot {idx} is NULL");
        std::mem::transmute_copy::<*const (), F>(&p)
    }
}

unsafe fn release(p: *mut c_void) -> u32 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(p, 2)(p) }
}

type FnThis = unsafe extern "system" fn(*mut c_void) -> HResult;
type FnCreate3 = unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult;

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bc(b: &[u8]) -> ShaderBytecode {
    ShaderBytecode { p_shader_bytecode: b.as_ptr(), bytecode_length: b.len() }
}

fn buffer_desc(width: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: RESOURCE_DIMENSION_BUFFER,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 1, // ROW_MAJOR
        ..Default::default()
    }
}

fn tex2d_desc(w: u64, h: u32, mips: u16, format: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        width: w,
        height: h,
        depth_or_array_size: 1,
        mip_levels: mips,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..Default::default()
    }
}

#[test]
fn com_device_captures_and_decodes_compute_pso() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let dev_ptr = rt.create_device_com();
    let bytes = words_to_bytes(&kernels::kernel_wave64_ops());
    let desc = ComputePipelineStateDesc { p_root_signature: null_mut(), cs: bc(&bytes), node_mask: 0 };
    let mut pso_ptr: *mut c_void = null_mut();
    unsafe {
        let vtbl = *(dev_ptr as *const *const DeviceComVtbl);
        let hr = ((*vtbl).create_compute_pso)(dev_ptr, &desc, &Guid::default(), &mut pso_ptr);
        assert_eq!(hr, S_OK);
        assert!(!pso_ptr.is_null());
        let pso_vtbl = *(pso_ptr as *const *const IUnknownVtbl);
        ((*pso_vtbl).release)(pso_ptr);
        assert_eq!(((*vtbl).unknown.release)(dev_ptr), 0);
    }
    let report = rt.shader_report();
    assert_eq!(report.unique_shaders, 1);
    assert!(report.shaders[0].raw_rdna_decoded_insts.unwrap() >= 10);
    let tel = rt.telemetry_snapshot();
    assert_eq!(tel.call_counts["D3D12CreateDevice"], 1);
    assert_eq!(tel.call_counts["ID3D12Device::CreateComputePipelineState"], 1);
    assert!(rt.object_counts().values().all(|c| c.live == 0));
}

#[test]
fn every_vtable_slot_is_non_null() {
    fn check<const N: usize>(name: &str, t: &RawVtbl<N>) {
        for (i, p) in t.slots().iter().enumerate() {
            assert!(!p.is_null(), "{name} slot {i} is NULL");
        }
    }
    check("device", &device::DEVICE_VTBL);
    check("queue", &cmd::QUEUE_VTBL);
    check("allocator", &cmd::ALLOCATOR_VTBL);
    check("command list", &cmd::COMMAND_LIST_VTBL);
    check("resource", &resource::RESOURCE_VTBL);
    check("heap", &resource::HEAP_VTBL);
    check("descriptor heap", &resource::DESCRIPTOR_HEAP_VTBL);
    check("fence", &resource::FENCE_VTBL);
    check("blob", &resource::BLOB_VTBL);
    check("pso", &pso::PSO_VTBL);
    check("child", &pso::DEVICE_CHILD_VTBL);
    check("xg", &services::XG_VTBL);
    check("dstorage factory", &services::DS_FACTORY_VTBL);
    check("dstorage queue", &services::DS_QUEUE_VTBL);
    check("dstorage file", &services::DS_FILE_VTBL);
    check("dstorage status", &services::DS_STATUS_VTBL);
    check("game input", &services::GAME_INPUT_VTBL);
    check("game input device", &services::GAME_INPUT_DEVICE_VTBL);
    check("game input reading", &services::GAME_INPUT_READING_VTBL);
    check("generic", &services::GENERIC_VTBL);
    // GameInput.h slot map.
    assert_eq!(proxy::method_name(iface::GAME_INPUT, 9), Some("RegisterDeviceCallback"));
    assert_eq!(proxy::method_name(iface::GAME_INPUT, 13), Some("UnregisterCallback"));
    assert_eq!(proxy::method_name(iface::GAME_INPUT_DEVICE, 3), Some("GetDeviceInfo"));
    assert_eq!(proxy::method_name(iface::GAME_INPUT_READING, 22), Some("GetGamepadState"));
    assert_eq!(proxy::method_name(iface::GAME_INPUT_READING, 24), Some("GetUiNavigationState"));
    assert_eq!(device::DEVICE_VTBL.slots().len(), 140);
    assert_eq!(cmd::COMMAND_LIST_VTBL.slots().len(), 152);
    assert_eq!(cmd::QUEUE_VTBL.slots().len(), 40);
    assert_eq!(resource::RESOURCE_VTBL.slots().len(), 25);
    assert_eq!(resource::BLOB_VTBL.slots().len(), 6);
    // Spot-check the verified Xbox Series X|S slot map.
    assert_eq!(proxy::method_name(iface::DEVICE, 36), Some("CreateFence"));
    assert_eq!(proxy::method_name(iface::DEVICE, 44), Some("CreatePlacedResourceX"));
    assert_eq!(proxy::method_name(iface::DEVICE, 86), Some("CreatePipelineState"));
    assert_eq!(proxy::method_name(iface::DEVICE, 90), Some("CreateCommandList1"));
    assert_eq!(proxy::method_name(iface::DEVICE, 130), Some("CreateSampler2"));
    assert_eq!(proxy::method_name(iface::COMMAND_LIST, 52), Some("ClearRenderTargetView"));
    assert_eq!(proxy::method_name(iface::COMMAND_LIST, 129), Some("DispatchMesh"));
    assert_eq!(proxy::method_name(iface::COMMAND_QUEUE, 16), Some("Signal"));
    assert_eq!(proxy::method_name(iface::COMMAND_QUEUE, 28), Some("GetDesc"));
    assert_eq!(proxy::method_name(iface::COMMAND_QUEUE, 32), Some("PresentX"));
    assert_eq!(proxy::method_name(iface::RESOURCE, 11), Some("GetGPUVirtualAddress"));
    assert_eq!(proxy::method_name(iface::XG_TEXTURE_COMPUTER, 2), Some("GetResourceLayout"));
}

/// Tests that go through the exported entry points share the process-wide runtime; its live
/// object counts are asserted, so they run one at a time (a fence held by one test made
/// another's `ID3D12Fence leaked` check fail, 1 of 3 full runs in m6 p3a2).
pub(crate) fn global_runtime_tests() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// The milestone's end-to-end path, entirely through the exported entry point and vtables.
#[test]
fn exported_device_full_frame_path() {
    let _serial = global_runtime_tests();
    unsafe {
        let mut dev: *mut c_void = null_mut();
        assert_eq!(d3d12_xbox_create_device(null_mut(), std::ptr::null(), &Guid::default(), &mut dev), S_OK);
        assert!(!dev.is_null());
        // Verify Xbox inline ID3D12Device::m_OutOfLineFlags == 1 at offset +0x18.
        assert_eq!(*(dev as *const u8).add(0x18), 1);
        let mut dev2: *mut c_void = null_mut();
        assert_eq!(d3d12_create_device(null_mut(), 0xc200, &Guid::default(), &mut dev2), S_OK);
        assert_eq!(dev, dev2, "process-wide device");
        release(dev2);
        let rt = global_runtime().expect("global runtime");

        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(dev, 7)(dev), 1);

        // Queue (8) + GetDesc (28) + timestamp frequency (18) + clock calibration (19).
        let qdesc = CommandQueueDesc { list_type: 0, priority: 0, flags: 0, node_mask: 0 };
        let mut q = null_mut();
        assert_eq!(vfn::<FnCreate3>(dev, 8)(dev, &qdesc as *const _ as _, &Guid::default(), &mut q), S_OK);
        let mut qd = CommandQueueDesc { list_type: 99, ..Default::default() };
        let r = vfn::<unsafe extern "system" fn(*mut c_void, *mut CommandQueueDesc) -> *mut CommandQueueDesc>(q, 28)(q, &mut qd);
        assert_eq!(r, &mut qd as *mut _);
        assert_eq!(qd.list_type, 0);
        let mut freq = 0u64;
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut u64) -> HResult>(q, 18)(q, &mut freq), S_OK);
        assert_eq!(freq, 100_000_000);
        let (mut g, mut c) = (0u64, 0u64);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut u64, *mut u64) -> HResult>(q, 19)(q, &mut g, &mut c), S_OK);
        assert!(c > 0);

        // Allocator (9) + Reset (8).
        let mut alloc = null_mut();
        let create_alloc = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult>(dev, 9);
        assert_eq!(create_alloc(dev, 0, &Guid::default(), &mut alloc), S_OK);
        assert_eq!(vfn::<FnThis>(alloc, 8)(alloc), S_OK);

        // Command list (12).
        let mut list = null_mut();
        let create_list = vfn::<
            unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult,
        >(dev, 12);
        assert_eq!(create_list(dev, 0, 0, alloc, null_mut(), &Guid::default(), &mut list), S_OK);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(list, 8)(list), 0);

        // Committed upload buffers (27): Map + write + GPU VA + Unmap.
        let create_committed = vfn::<
            unsafe extern "system" fn(
                *mut c_void,
                *const HeapProperties,
                u32,
                *const ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> HResult,
        >(dev, 27);
        let upload = HeapProperties { heap_type: 2, ..Default::default() };
        let bdesc = buffer_desc(4096);
        let (mut src, mut dst) = (null_mut(), null_mut());
        assert_eq!(create_committed(dev, &upload, 0, &bdesc, 0, std::ptr::null(), &Guid::default(), &mut src), S_OK);
        assert_eq!(create_committed(dev, &upload, 0, &bdesc, 0, std::ptr::null(), &Guid::default(), &mut dst), S_OK);
        let map = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Range, *mut *mut c_void) -> HResult>(src, 8);
        let unmap = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Range)>(src, 9);
        let gpu_va = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(src, 11);
        let mut p: *mut c_void = null_mut();
        assert_eq!(map(src, 0, std::ptr::null(), &mut p), S_OK);
        assert!(!p.is_null());
        for i in 0..4096usize {
            *(p as *mut u8).add(i) = (i % 251) as u8;
        }
        let va = gpu_va(src);
        assert_ne!(va, 0);
        assert_eq!(va % 65536, 0);
        assert_eq!(va, p as u64, "GPU VA is the host backing address");
        assert_ne!(gpu_va(dst), va);
        unmap(src, 0, std::ptr::null());
        let mut rd = ResourceDesc::default();
        vfn::<unsafe extern "system" fn(*mut c_void, *mut ResourceDesc) -> *mut ResourceDesc>(src, 10)(src, &mut rd);
        assert_eq!(rd.width, 4096);
        assert_eq!(rd.dimension, RESOURCE_DIMENSION_BUFFER);

        // Record: draw, dispatch, buffer copy, barrier, close.
        vfn::<unsafe extern "system" fn(*mut c_void, u32)>(list, 20)(list, 4);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(list, 12)(list, 3, 1, 0, 0);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32)>(list, 14)(list, 8, 8, 1);
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64)>(list, 15)(list, dst, 16, src, 0, 1000);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const c_void)>(list, 26)(list, 1, std::ptr::null());
        vfn::<unsafe extern "system" fn(*mut c_void, u64, *const [f32; 4], u32, *const c_void)>(list, 52)(
            list,
            0,
            &[0.0; 4],
            0,
            std::ptr::null(),
        );
        vfn::<unsafe extern "system" fn(*mut c_void, u64, u32, f32, u8, u32, *const c_void)>(list, 51)(
            list,
            0,
            1,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        assert_eq!(vfn::<FnThis>(list, 9)(list), S_OK);
        let mut dp: *mut c_void = null_mut();
        assert_eq!(map(dst, 0, std::ptr::null(), &mut dp), S_OK);
        // m6 p3c P2: a recorded copy runs when the list executes, not at record time.
        assert!(std::slice::from_raw_parts((dp as *const u8).add(16), 1000).iter().all(|b| *b == 0), "not copied at record time");
        unmap(dst, 0, std::ptr::null());

        // ExecuteCommandLists (10).
        let lists = [list];
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(q, 10)(q, 1, lists.as_ptr());
        assert_eq!(map(dst, 0, std::ptr::null(), &mut dp), S_OK);
        let copied = std::slice::from_raw_parts((dp as *const u8).add(16), 1000);
        assert!(copied.iter().enumerate().all(|(i, b)| *b == (i % 251) as u8), "CopyBufferRegion moved bytes (headless: CPU at execute)");
        unmap(dst, 0, std::ptr::null());

        // Fence (36): Signal / GetCompletedValue / queue Signal / SetEventOnCompletion.
        let mut fence = null_mut();
        let create_fence = vfn::<unsafe extern "system" fn(*mut c_void, u64, u32, *const Guid, *mut *mut c_void) -> HResult>(dev, 36);
        assert_eq!(create_fence(dev, 0, 0, &Guid::default(), &mut fence), S_OK);
        let completed = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(fence, 8);
        assert_eq!(completed(fence), 0);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, u64) -> HResult>(fence, 10)(fence, 5), S_OK);
        assert_eq!(completed(fence), 5);
        let q_signal = vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HResult>(q, 16);
        assert_eq!(q_signal(q, fence, 7), S_OK);
        assert_eq!(completed(fence), 7);
        let ev = sys::create_event(true);
        let seoc = vfn::<unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> HResult>(fence, 9);
        assert_eq!(seoc(fence, 9, ev), S_OK);
        if !ev.is_null() {
            assert!(!sys::event_is_signalled(ev));
        }
        assert_eq!(q_signal(q, fence, 9), S_OK);
        if !ev.is_null() {
            assert!(sys::event_is_signalled(ev), "event fired once the fence reached 9");
            sys::close_handle(ev);
        }

        // Compute PSO (11) + graphics PSO (10) + stream PSO (86).
        let cs = words_to_bytes(&kernels::kernel_wave64_ops());
        let vs = words_to_bytes(&kernels::kernel_divergent_exec());
        let ps = words_to_bytes(&kernels::kernel_lds_reduction());
        let ms = words_to_bytes(&kernels::kernel_scalar_carry64());
        let cdesc = ComputePipelineStateDesc { p_root_signature: null_mut(), cs: bc(&cs), node_mask: 0 };
        let mut cpso = null_mut();
        assert_eq!(vfn::<FnCreate3>(dev, 11)(dev, &cdesc as *const _ as _, &Guid::default(), &mut cpso), S_OK);
        let empty = ShaderBytecode { p_shader_bytecode: std::ptr::null(), bytecode_length: 0 };
        let gdesc = GraphicsPipelineStateDescPrefix {
            p_root_signature: null_mut(),
            vs: bc(&vs),
            ps: bc(&ps),
            ds: empty,
            hs: empty,
            gs: empty,
        };
        let mut gpso = null_mut();
        assert_eq!(vfn::<FnCreate3>(dev, 10)(dev, &gdesc as *const _ as _, &Guid::default(), &mut gpso), S_OK);

        #[repr(C, align(8))]
        struct Sub<T> {
            ty: u32,
            inner: T,
        }
        #[repr(C)]
        struct Stream {
            root: Sub<usize>,
            topo: Sub<u32>,
            ms: Sub<ShaderBytecode>,
            ps: Sub<ShaderBytecode>,
        }
        let stream = Stream {
            root: Sub { ty: 0, inner: 0 },
            topo: Sub { ty: 14, inner: 3 },
            ms: Sub { ty: 24, inner: bc(&ms) },
            ps: Sub { ty: 2, inner: bc(&ps) },
        };
        let sdesc = PipelineStateStreamDesc {
            size_in_bytes: size_of::<Stream>(),
            p_pipeline_state_subobject_stream: &stream as *const _ as *mut c_void,
        };
        let mut spso = null_mut();
        assert_eq!(vfn::<FnCreate3>(dev, 86)(dev, &sdesc as *const _ as _, &Guid::default(), &mut spso), S_OK);
        let mut cached = null_mut();
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HResult>(spso, 8)(spso, &mut cached), S_OK);
        assert!(vfn::<unsafe extern "system" fn(*mut c_void) -> usize>(cached, 4)(cached) > 0);
        release(cached);

        // Descriptor heap (14): Xbox free-function handle getters return u64 directly in RAX.
        let hdesc = DescriptorHeapDesc { heap_type: DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, num_descriptors: 8, flags: 1, node_mask: 0 };
        let mut heap = null_mut();
        assert_eq!(vfn::<FnCreate3>(dev, 14)(dev, &hdesc as *const _ as _, &Guid::default(), &mut heap), S_OK);
        let cpu = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(heap, 9)(heap);
        let gpu = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(heap, 10)(heap);
        assert!(cpu != 0 && gpu != 0 && cpu % 32 == 0);
        let inc = vfn::<unsafe extern "system" fn(*mut c_void, u32) -> u32>(dev, 15);
        assert_eq!((inc(dev, 0), inc(dev, 1), inc(dev, 2), inc(dev, 3)), (32, 16, 112, 128));
        let cbv = ConstantBufferViewDesc { buffer_location: va, size_in_bytes: 256 };
        vfn::<unsafe extern "system" fn(*mut c_void, *const ConstantBufferViewDesc, u64)>(dev, 17)(dev, &cbv, cpu + 32);
        // Native GFX10 CBV (section 7.4): guest base | 16 << 48, size in 16-byte units with
        // the format word; bookkeeping (host address, tag) in bytes 16..31.
        let slot1 = *((cpu + 32) as *const [u64; 4]);
        let guest = slot1[0] & 0xFFFF_FFFF_FFFF;
        assert!(guest != 0 && guest < 1 << 32, "CBV base is a guest alias below 4 GiB: 0x{guest:x}");
        assert_eq!(slot1[0] >> 48, 16);
        assert_eq!(slot1[1], (256 / 16) | (0x0002_403Cu64 << 32));
        assert_eq!((slot1[2], slot1[3]), (va, device::DESC_TAG_CBV as u64));
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32, u64)>(dev, 18)(dev, src, std::ptr::null(), cpu + 64);
        let srv = *((cpu + 64) as *const [u64; 4]);
        assert_eq!((srv[2], srv[3]), (src as u64, device::DESC_TAG_SRV as u64));
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32)>(dev, 24)(dev, 1, cpu + 96, cpu + 32, 0);
        assert_eq!(*((cpu + 96) as *const [u64; 4]), slot1);
        // A handle outside every heap is ignored, not written.
        let mut outside = [0u8; 64];
        vfn::<unsafe extern "system" fn(*mut c_void, *const ConstantBufferViewDesc, u64)>(dev, 17)(dev, &cbv, outside.as_mut_ptr() as u64);
        assert!(outside.iter().all(|b| *b == 0));

        // GetResourceAllocationInfo (25, free-function value return).
        let tdesc = tex2d_desc(1024, 1024, 1, 28);
        let get_ai = vfn::<
            unsafe extern "system" fn(*mut c_void, u32, u32, *const ResourceDesc) -> ResourceAllocationInfo,
        >(dev, 25);
        let ai = get_ai(dev, 0, 1, &tdesc);
        assert!(ai.size_in_bytes >= 4 * 1024 * 1024 && ai.size_in_bytes % ai.alignment == 0 && ai.alignment == 65536);

        // CheckFeatureSupport (13) + GetDeviceRemovedReason (37).
        let mut opts5 = [0u32; 3];
        let cfs = vfn::<unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> HResult>(dev, 13);
        assert_eq!(cfs(dev, 27, opts5.as_mut_ptr() as _, 12), S_OK);
        assert_eq!(opts5[2], device::RAYTRACING_TIER_1_1);
        assert_eq!(vfn::<FnThis>(dev, 37)(dev), S_OK);

        // An unimplemented slot beyond the 139 Xbox methods is logged and returns S_OK.
        assert_eq!(vfn::<FnThis>(dev, 139)(dev), S_OK);

        // Tear down.
        for o in [heap, spso, gpso, cpso, fence, src, dst, list, alloc, q] {
            release(o);
        }
        release(dev); // the runtime still holds its own reference to the device

        let shaders = rt.shader_report();
        assert!(shaders.unique_shaders >= 4);
        let compute = shaders
            .shaders
            .iter()
            .find(|s| s.stage == CapturedStage::Compute && s.byte_len == cs.len())
            .expect("compute shader captured");
        assert!(compute.raw_rdna_decoded_insts.unwrap() >= 10);
        for stage in [CapturedStage::Vertex, CapturedStage::Pixel, CapturedStage::Mesh] {
            assert!(shaders.shaders.iter().any(|s| s.stage == stage), "{stage:?} captured");
        }

        let tel = rt.telemetry_snapshot().call_counts;
        for m in [
            "D3D12XboxCreateDevice",
            "ID3D12Device::GetNodeCount",
            "ID3D12Device::CreateCommandQueue",
            "ID3D12Device::CreateCommandAllocator",
            "ID3D12Device::CreateCommandList",
            "ID3D12Device::CreateCommittedResource",
            "ID3D12Device::CreateFence",
            "ID3D12Device::CreateComputePipelineState",
            "ID3D12Device::CreateGraphicsPipelineState",
            "ID3D12Device::CreatePipelineState",
            "ID3D12Device::CreateDescriptorHeap",
            "ID3D12Device::CheckFeatureSupport(feature=27)",
            "ID3D12Device::slot_139",
            "ID3D12Resource::Map",
            "ID3D12Resource::Unmap",
            "ID3D12Resource::GetGPUVirtualAddress",
            "ID3D12Fence::Signal",
            "ID3D12Fence::GetCompletedValue",
            "ID3D12Fence::SetEventOnCompletion",
            "ID3D12CommandQueue::Signal",
            "ID3D12CommandQueue::ExecuteCommandLists",
            "ID3D12GraphicsCommandList::DrawInstanced",
            "ID3D12GraphicsCommandList::Dispatch",
            "ID3D12GraphicsCommandList::CopyBufferRegion",
            "ID3D12GraphicsCommandList::ClearRenderTargetView",
            "ID3D12GraphicsCommandList::ClearDepthStencilView",
            "ID3D12GraphicsCommandList::Close",
            "ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart",
            "ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart",
            "ID3D12CommandAllocator::Reset",
        ] {
            assert!(tel.get(m).copied().unwrap_or(0) >= 1, "telemetry missing {m}");
        }
        assert!(rt.unimplemented_slot_hits().iter().any(|h| h.interface == "ID3D12Device" && h.slot == 139));

        let counts = rt.object_counts();
        for kind in ["ID3D12Resource", "ID3D12CommandQueue", "ID3D12GraphicsCommandList", "ID3D12Fence", "ID3D12DescriptorHeap", "ID3D12PipelineState"] {
            assert_eq!(counts[kind].live, 0, "{kind} leaked");
        }
        assert_eq!(counts["ID3D12Device"].live, 1, "only the runtime's own device reference remains");

        let report = std::env::temp_dir().join(format!("hamlet-d3d12x-m3-{}.json", std::process::id()));
        flush_global_reports(&report).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
        assert!(v["telemetry"]["call_counts"]["ID3D12Device::CreateFence"].as_u64().unwrap() >= 1);
        assert!(v["shaders"]["unique_shaders"].as_u64().unwrap() >= 4);
        assert!(v["unimplemented_slot_hits"].as_array().unwrap().iter().any(|h| h["slot"] == 139));
        let _ = std::fs::remove_file(report);
    }
}

#[test]
fn exported_services_return_valid_com_objects() {
    let _serial = global_runtime_tests();
    unsafe {
        assert_eq!(d3d12_configure_virtual_memory_x(std::ptr::null_mut()), S_OK);

        // Root-signature serialization -> real ID3DBlob.
        let rs = RootSignatureDescPrefix {
            num_parameters: 3,
            p_parameters: std::ptr::null(),
            num_static_samplers: 1,
            p_static_samplers: std::ptr::null(),
            flags: 1,
        };
        let (mut blob, mut err) = (null_mut(), 0x1234 as *mut c_void);
        assert_eq!(d3d12_serialize_root_signature(&rs as *const _ as _, 1, &mut blob, &mut err), S_OK);
        assert!(err.is_null());
        let ptr = vfn::<unsafe extern "system" fn(*mut c_void) -> *mut c_void>(blob, 3)(blob);
        let len = vfn::<unsafe extern "system" fn(*mut c_void) -> usize>(blob, 4)(blob);
        assert!(!ptr.is_null() && len >= 8);
        assert_eq!(std::slice::from_raw_parts(ptr as *const u8, 8), ROOT_SIGNATURE_BLOB_MAGIC);
        let vrs = VersionedRootSignatureDesc { version: 2, desc: rs };
        let mut vblob = null_mut();
        assert_eq!(d3d12_serialize_versioned_root_signature(&vrs as *const _ as _, &mut vblob, null_mut()), S_OK);
        assert!(vfn::<unsafe extern "system" fn(*mut c_void) -> usize>(vblob, 4)(vblob) >= 8);

        // The blob feeds CreateRootSignature on the device.
        let mut dev = null_mut();
        assert_eq!(d3d12_xbox_create_device(null_mut(), std::ptr::null(), &Guid::default(), &mut dev), S_OK);
        let mut root = null_mut();
        let create_rs = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const c_void, usize, *const Guid, *mut *mut c_void) -> HResult>(dev, 16);
        assert_eq!(create_rs(dev, 0, ptr, len, &Guid::default(), &mut root), S_OK);
        let mut back = null_mut();
        assert_eq!(
            vfn::<unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult>(root, 7)(
                root,
                &Guid::default(),
                &mut back
            ),
            S_OK
        );
        assert_eq!(back, dev, "GetDevice returns the parent");
        release(back);
        release(root);
        release(blob);
        release(vblob);

        // XG texture computer (non-IUnknown: slot 0=AddRef, 1=Release, 2=GetResourceLayout, 4=BaseAlign).
        let xd = tex2d_desc(1920, 1080, 1, 28);
        let mut xg = null_mut();
        assert_eq!(xg_create_texture_computer(&xd as *const _ as _, &mut xg), S_OK);
        let mut layout = vec![0xAAu8; services::XG_RESOURCE_LAYOUT_SIZE];
        let get_layout = vfn::<unsafe extern "system" fn(*mut c_void, *mut u8) -> HResult>(xg, 2);
        assert_eq!(get_layout(xg, layout.as_mut_ptr()), S_OK);
        let size_bytes = u64::from_le_bytes(layout[0..8].try_into().unwrap());
        let base_align = u64::from_le_bytes(layout[8..16].try_into().unwrap());
        let row_pitch = u32::from_le_bytes(layout[0x18 + 0x38 + 0x1C..0x18 + 0x38 + 0x20].try_into().unwrap());
        assert!(size_bytes >= 1920 * 1080 * 4);
        assert_eq!(size_bytes % base_align, 0);
        assert_eq!(row_pitch, 7680);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(xg, 4)(xg), 65536);
        assert_eq!(get_layout(xg, 8 as *mut _), E_INVALIDARG, "implausible pointer is not written");
        assert_eq!(vfn::<FnThis>(xg, 17)(xg), S_OK);
        let mut swz = 0u32;
        assert_eq!(xg_suggest_swizzle_mode(&xd as *const _ as _, 0, &mut swz), S_OK);
        assert_eq!(swz, 0x100);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(xg, 1)(xg), 0);

        // DirectStorage factory -> queue / file / status array / codec.
        let mut f = null_mut();
        assert_eq!(dstorage_get_factory(&Guid::default(), &mut f), S_OK);
        let mut dq = null_mut();
        assert_eq!(vfn::<FnCreate3>(f, 3)(f, std::ptr::null(), &Guid::default(), &mut dq), S_OK);
        let manifest: Vec<u16> = concat!(env!("CARGO_MANIFEST_DIR"), "\\Cargo.toml").encode_utf16().chain([0]).collect();
        let mut file = null_mut();
        let open = vfn::<unsafe extern "system" fn(*mut c_void, *const u16, *const Guid, *mut *mut c_void) -> HResult>(f, 4);
        assert_eq!(open(f, manifest.as_ptr(), &Guid::default(), &mut file), S_OK);
        let h = vfn::<unsafe extern "system" fn(*mut c_void) -> *mut c_void>(file, 4)(file);
        if cfg!(windows) {
            assert!(!h.is_null() && h != services::INVALID_HANDLE_VALUE, "GetHandle returns a real handle");
        }
        crate::sys::close_handle(h);
        let missing: Vec<u16> = "no\\such\\file.bin\0".encode_utf16().collect();
        let mut nofile = 0x1 as *mut c_void;
        assert_eq!(open(f, missing.as_ptr(), &Guid::default(), &mut nofile), E_FILE_NOT_FOUND);
        assert!(nofile.is_null());
        let mut status = null_mut();
        let create_status = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const i8, *const Guid, *mut *mut c_void) -> HResult>(f, 5);
        assert_eq!(create_status(f, 4, std::ptr::null(), &Guid::default(), &mut status), S_OK);
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, u32)>(dq, 4)(dq, status, 0);
        vfn::<unsafe extern "system" fn(*mut c_void)>(dq, 6)(dq);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, u32) -> u8>(status, 3)(status, 0), 1);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, u32) -> HResult>(status, 4)(status, 0), S_OK);
        let mut fence = null_mut();
        let create_fence = vfn::<unsafe extern "system" fn(*mut c_void, u64, u32, *const Guid, *mut *mut c_void) -> HResult>(dev, 36);
        assert_eq!(create_fence(dev, 0, 0, &Guid::default(), &mut fence), S_OK);
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, u64)>(dq, 5)(dq, fence, 42);
        vfn::<unsafe extern "system" fn(*mut c_void)>(dq, 6)(dq);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(fence, 8)(fence), 42);
        let err_ev = vfn::<unsafe extern "system" fn(*mut c_void) -> *mut c_void>(dq, 9)(dq);
        if cfg!(windows) {
            assert!(!err_ev.is_null());
        }
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(f, 9)(f, null_mut());
        let mut dq1 = null_mut();
        assert_eq!(vfn::<FnCreate3>(f, 10)(f, std::ptr::null(), &Guid::default(), &mut dq1), S_OK);
        for o in [dq1, fence, status, file, dq, f, dev] {
            release(o);
        }

        // GameInput: one connected gamepad, readings served, device callback fired.
        let mut gi = null_mut();
        assert_eq!(game_input_create(&mut gi), S_OK);
        assert!(vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(gi, 3)(gi) > 0);
        let gcr = vfn::<unsafe extern "system" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> HResult>(gi, 4);
        let mut reading = 0x1 as *mut c_void;
        assert_eq!(gcr(gi, 0x10 /* keyboard */, null_mut(), &mut reading), services::GAMEINPUT_E_READING_NOT_FOUND);
        assert!(reading.is_null());
        assert_eq!(gcr(gi, 0x0004_0000 /* gamepad */, null_mut(), &mut reading), S_OK);
        assert!(!reading.is_null());
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(reading, 3)(reading), services::GAME_INPUT_PAD_KINDS);
        let seq = vfn::<unsafe extern "system" fn(*mut c_void, u32) -> u64>(reading, 4)(reading, 0x0004_0000);
        assert!(seq >= 1);
        let mut pad = crate::input::GamepadState { buttons: 0xDEAD, ..Default::default() };
        assert!(vfn::<unsafe extern "system" fn(*mut c_void, *mut crate::input::GamepadState) -> bool>(reading, 22)(reading, &mut pad));
        assert_eq!(pad.buttons & !0x3FFF, 0, "only GameInputGamepadButtons bits");
        let mut dev_of_reading = null_mut();
        vfn::<unsafe extern "system" fn(*mut c_void, *mut *mut c_void)>(reading, 6)(reading, &mut dev_of_reading);
        assert!(!dev_of_reading.is_null());
        let info = vfn::<unsafe extern "system" fn(*mut c_void) -> *const u8>(dev_of_reading, 3)(dev_of_reading);
        let info = std::slice::from_raw_parts(info, services::GAME_INPUT_DEVICE_INFO_BYTES);
        assert_eq!(u16::from_le_bytes([info[4], info[5]]), 0x045E, "vendorId");
        assert_eq!(u32::from_le_bytes(info[104..108].try_into().unwrap()), services::GAME_INPUT_PAD_KINDS, "supportedInput");
        assert_ne!(u64::from_le_bytes(info[256..264].try_into().unwrap()), 0, "gamepadInfo");
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(dev_of_reading, 4)(dev_of_reading), services::GAME_INPUT_PAD_STATUS);
        // GetNextReading after the current one: nothing newer unless the state changed.
        let gnr = vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, *mut *mut c_void) -> HResult>(gi, 5);
        let mut next = 0x1 as *mut c_void;
        let hr = gnr(gi, reading, 0x0004_0000, null_mut(), &mut next);
        assert!(hr == services::GAMEINPUT_E_READING_NOT_FOUND || (hr == S_OK && !next.is_null()));
        if hr == S_OK {
            release(next);
        }
        release(dev_of_reading);
        release(reading);

        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static LAST: std::sync::Mutex<(u64, usize, u32, u32)> = std::sync::Mutex::new((0, 0, 0, 0));
        unsafe extern "system" fn on_device(token: u64, ctx: *mut c_void, dev: *mut c_void, _ts: u64, cur: u32, prev: u32) {
            CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert!(!dev.is_null());
            *LAST.lock().unwrap() = (token, ctx as usize, cur, prev);
        }
        let mut token = 0u64;
        let reg = vfn::<
            unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, *mut c_void, *mut u64) -> HResult,
        >(gi, 9);
        assert_eq!(reg(gi, null_mut(), 0, 0, 0, null_mut(), null_mut(), &mut token), S_OK);
        assert_ne!(token, 0);
        // Blocking enumeration of gamepads: the callback runs before the call returns.
        let cb = on_device as *mut c_void;
        assert_eq!(reg(gi, null_mut(), 0x0004_0000, 0x1, 2, 0x1234 as *mut c_void, cb, &mut token), S_OK);
        assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(*LAST.lock().unwrap(), (token, 0x1234, services::GAME_INPUT_PAD_STATUS, 0));
        // A keyboard-only filter is not told about the gamepad.
        assert_eq!(reg(gi, null_mut(), 0x10, 0x1, 2, null_mut(), cb, &mut token), S_OK);
        assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(vfn::<unsafe extern "system" fn(*mut c_void, u64, u64) -> bool>(gi, 13)(gi, token, 0));
        let mut disp = null_mut();
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HResult>(gi, 14)(gi, &mut disp), S_OK);
        release(disp);
        release(gi);

        // BVH builder prebuild info.
        let mut pi = RaytracingPrebuildInfo::default();
        bvh_builder_get_prebuild_info(null_mut(), std::ptr::null(), std::ptr::null(), &mut pi as *mut _ as _);
        assert_eq!(pi.result_data_max_size_in_bytes, 64 * 1024);
        assert_eq!(pi.scratch_data_size_in_bytes, 64 * 1024);

        let rt = global_runtime().unwrap();
        let tel = rt.telemetry_snapshot().call_counts;
        for m in [
            "D3D12SerializeRootSignature",
            "D3D12SerializeVersionedRootSignature",
            "ID3DBlob::GetBufferPointer",
            "XGCreateTextureComputer",
            "XGTextureAddressComputer::GetResourceLayout",
            "XGTextureAddressComputer::slot_17",
            "DStorageGetFactory",
            "IDStorageFactoryX::OpenFile",
            "IDStorageQueueX::EnqueueSignal",
            "IDStorageQueueX::Submit",
            "IDStorageFactoryX::GetStats",
            "GameInputCreate",
            "IGameInput::GetCurrentReading",
            "XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo",
        ] {
            assert!(tel.get(m).copied().unwrap_or(0) >= 1, "telemetry missing {m}");
        }
        let counts = rt.object_counts();
        for kind in [
            "ID3DBlob",
            "XGTextureAddressComputer",
            "IDStorageQueueX",
            "IDStorageFileX",
            "IGameInput",
            "IGameInputDevice",
            "IGameInputReading",
            "ID3D12RootSignature",
        ] {
            assert_eq!(counts[kind].live, 0, "{kind} leaked");
        }
    }
}

#[test]
fn resources_heaps_footprints_and_object_slots() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let dev = rt.create_device_com();
    unsafe {
        // Placed resources alias their heap.
        let hdesc = HeapDesc { size_in_bytes: 4 << 20, properties: HeapProperties { heap_type: 2, ..Default::default() }, alignment: 0, flags: 0 };
        let mut heap = null_mut();
        assert_eq!(vfn::<FnCreate3>(dev, 28)(dev, &hdesc as *const _ as _, &Guid::default(), &mut heap), S_OK);
        let create_placed = vfn::<
            unsafe extern "system" fn(*mut c_void, *mut c_void, u64, *const ResourceDesc, u32, *const c_void, *const Guid, *mut *mut c_void) -> HResult,
        >(dev, 29);
        let bd = buffer_desc(65536);
        let (mut a, mut b) = (null_mut(), null_mut());
        assert_eq!(create_placed(dev, heap, 0, &bd, 0, std::ptr::null(), &Guid::default(), &mut a), S_OK);
        assert_eq!(create_placed(dev, heap, 65536, &bd, 0, std::ptr::null(), &Guid::default(), &mut b), S_OK);
        let va = |r: *mut c_void| vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(r, 11)(r);
        assert_eq!(va(b) - va(a), 65536);
        let mut bad = null_mut();
        assert_eq!(create_placed(dev, heap, 8 << 20, &bd, 0, std::ptr::null(), &Guid::default(), &mut bad), E_INVALIDARG);
        assert!(bad.is_null());
        let mut hp = HeapProperties::default();
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut HeapProperties, *mut u32) -> HResult>(a, 14)(a, &mut hp, null_mut()), S_OK);
        assert_eq!(hp.heap_type, 2);
        release(heap); // resources keep the heap alive
        let mut p = null_mut();
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Range, *mut *mut c_void) -> HResult>(b, 8)(b, 0, std::ptr::null(), &mut p), S_OK);
        *(p as *mut u32) = 0xDEAD_BEEF;
        release(a);
        release(b);

        // Reserved resources: unique high VA, no CPU mapping.
        let create_reserved = vfn::<
            unsafe extern "system" fn(*mut c_void, *const ResourceDesc, u32, *const c_void, *const Guid, *mut *mut c_void) -> HResult,
        >(dev, 30);
        let big = tex2d_desc(16384, 16384, 0, 98);
        let mut res = null_mut();
        assert_eq!(create_reserved(dev, &big, 0, std::ptr::null(), &Guid::default(), &mut res), S_OK);
        assert!(va(res) >= 0x0001_0000_0000_0000);
        let mut mp = 0x1 as *mut c_void;
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Range, *mut *mut c_void) -> HResult>(res, 8)(res, 0, std::ptr::null(), &mut mp), E_INVALIDARG);
        assert!(mp.is_null());
        release(res);

        // Copyable footprints for a mipped BC7 texture.
        let t = tex2d_desc(256, 256, 0, 98);
        let n = resource::subresource_count(&t);
        assert_eq!(n, 9);
        let mut layouts = vec![PlacedSubresourceFootprint::default(); n as usize];
        let mut rows = vec![0u32; n as usize];
        let mut row_sizes = vec![0u64; n as usize];
        let mut total = 0u64;
        let gcf = vfn::<
            unsafe extern "system" fn(*mut c_void, *const ResourceDesc, u32, u32, u64, *mut PlacedSubresourceFootprint, *mut u32, *mut u64, *mut u64),
        >(dev, 38);
        gcf(dev, &t, 0, n, 0, layouts.as_mut_ptr(), rows.as_mut_ptr(), row_sizes.as_mut_ptr(), &mut total);
        assert_eq!(rows[0], 64);
        assert_eq!(row_sizes[0], 64 * 16);
        assert_eq!(layouts[0].footprint.row_pitch, 1024);
        assert!(layouts.iter().all(|l| l.offset % 512 == 0 && l.footprint.row_pitch % 256 == 0));
        assert!(total >= 256 * 256);
        gcf(dev, &t, 5, 10, 0, null_mut(), null_mut(), null_mut(), &mut total);
        assert_eq!(total, u64::MAX, "out-of-range subresources rejected");

        // ID3D12Object slots: private data round trip, SetName, QueryInterface GUID logging.
        let g = Guid { data1: 0x1234_5678, data2: 1, data3: 2, data4: [1, 2, 3, 4, 5, 6, 7, 8] };
        let payload = [9u8, 8, 7, 6];
        let set_pd = vfn::<unsafe extern "system" fn(*mut c_void, *const Guid, u32, *const c_void) -> HResult>(dev, 4);
        assert_eq!(set_pd(dev, &g, 4, payload.as_ptr() as _), S_OK);
        let get_pd = vfn::<unsafe extern "system" fn(*mut c_void, *const Guid, *mut u32, *mut c_void) -> HResult>(dev, 3);
        let mut size = 0u32;
        assert_eq!(get_pd(dev, &g, &mut size, null_mut()), S_OK);
        assert_eq!(size, 4);
        let mut back = [0u8; 4];
        assert_eq!(get_pd(dev, &g, &mut size, back.as_mut_ptr() as _), S_OK);
        assert_eq!(back, payload);
        let other = Guid::default();
        assert_eq!(get_pd(dev, &other, &mut size, null_mut()), DXGI_ERROR_NOT_FOUND);
        let name: Vec<u16> = "MainDevice\0".encode_utf16().collect();
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *const u16) -> HResult>(dev, 6)(dev, name.as_ptr()), S_OK);
        let mut qi = null_mut();
        assert_eq!(
            vfn::<unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult>(dev, 0)(
                dev,
                &g,
                &mut qi
            ),
            S_OK
        );
        assert_eq!(qi, dev);
        release(qi);

        // GetCustomHeapProperties (26, value return) and GetAdapterLuid (43, u64 in RAX).
        let chp = vfn::<unsafe extern "system" fn(*mut c_void, u32, u32) -> HeapProperties>(dev, 26)(dev, 0, 2);
        assert_eq!((chp.heap_type, chp.cpu_page_property, chp.memory_pool_preference), (4, 2, 1));
        let luid = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(dev, 43)(dev);
        assert_ne!(luid, 0);

        // Ray-tracing prebuild info through the device (102).
        let mut pi = RaytracingPrebuildInfo::default();
        vfn::<unsafe extern "system" fn(*mut c_void, *const c_void, *mut RaytracingPrebuildInfo)>(dev, 102)(dev, std::ptr::null(), &mut pi);
        assert_eq!(pi.scratch_data_size_in_bytes, 64 * 1024);

        assert_eq!(release(dev), 0);
    }
    let tel = rt.telemetry_snapshot().call_counts;
    let qi_key = "ID3D12Device::QueryInterface{12345678-0001-0002-0102-030405060708}";
    assert_eq!(tel.get(qi_key).copied(), Some(1));
    assert!(rt.object_counts().values().all(|c| c.live == 0), "{:?}", rt.object_counts());
}

#[test]
fn dstorage_requests_read_real_bytes() {
    let _serial = global_runtime_tests();
    use services::{DsRequestRaw, DS_E_FILE_CLOSED, DS_E_HANDLE_EOF, INVALID_HANDLE_VALUE};
    use std::io::Write;
    type FnEnqueue = unsafe extern "system" fn(*mut c_void, *const DsRequestRaw);
    type FnStatus = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
    type FnSignal = unsafe extern "system" fn(*mut c_void, *mut c_void, u64);
    type FnVoid = unsafe extern "system" fn(*mut c_void);
    const MEMORY_SOURCE: u64 = 1 << 22;
    const ZLIB: u64 = 1;

    assert_eq!(std::mem::size_of::<DsRequestRaw>(), 72);
    assert_eq!(std::mem::offset_of!(DsRequestRaw, destination_size), 24);
    assert_eq!(std::mem::offset_of!(DsRequestRaw, source), 32);
    assert_eq!(std::mem::offset_of!(DsRequestRaw, file_offset), 40);
    assert_eq!(std::mem::offset_of!(DsRequestRaw, source_size), 48);
    assert_eq!(std::mem::offset_of!(DsRequestRaw, cancellation_tag), 56);
    assert_eq!(std::mem::offset_of!(DsRequestRaw, name), 64);

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "\\Cargo.toml");
    let expected = std::fs::read(path).unwrap();
    let len = expected.len() as u32;
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let dev = rt.create_device_com();
    let f = rt.create_dstorage_factory();
    unsafe {
        let mut dq = null_mut();
        assert_eq!(vfn::<FnCreate3>(f, 3)(f, std::ptr::null(), &Guid::default(), &mut dq), S_OK);
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        let mut file = null_mut();
        let open = vfn::<unsafe extern "system" fn(*mut c_void, *const u16, *const Guid, *mut *mut c_void) -> HResult>(f, 4);
        assert_eq!(open(f, wide.as_ptr(), &Guid::default(), &mut file), S_OK);
        let mut status = null_mut();
        let create_status = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const i8, *const Guid, *mut *mut c_void) -> HResult>(f, 5);
        assert_eq!(create_status(f, 8, std::ptr::null(), &Guid::default(), &mut status), S_OK);
        let mut fence = null_mut();
        let create_fence = vfn::<unsafe extern "system" fn(*mut c_void, u64, u32, *const Guid, *mut *mut c_void) -> HResult>(dev, 36);
        assert_eq!(create_fence(dev, 0, 0, &Guid::default(), &mut fence), S_OK);

        let get_handle = vfn::<unsafe extern "system" fn(*mut c_void) -> *mut c_void>(file, 4);
        let enqueue = vfn::<FnEnqueue>(dq, 3);
        let enqueue_status = vfn::<FnStatus>(dq, 4);
        let enqueue_signal = vfn::<FnSignal>(dq, 5);
        let submit = vfn::<FnVoid>(dq, 6);
        let is_complete = vfn::<unsafe extern "system" fn(*mut c_void, u32) -> u8>(status, 3);
        let get_hr = vfn::<unsafe extern "system" fn(*mut c_void, u32) -> HResult>(status, 4);
        let completed = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(fence, 8);

        // GetHandle: a caller-owned duplicate of the open file.
        let h = get_handle(file);
        assert!(!h.is_null());
        #[cfg(windows)]
        {
            use std::os::windows::io::FromRawHandle;
            assert_ne!(h, INVALID_HANDLE_VALUE);
            let dup = std::fs::File::from_raw_handle(h);
            assert_eq!(dup.metadata().unwrap().len(), len as u64, "handle names the real file");
        }

        // Whole-file read -> status -> fence; nothing happens before Submit.
        let mut dst = vec![0xAAu8; len as usize + 16];
        let file_req = |off: u64, size: u32, dst: *mut u8, dst_size: u32| DsRequestRaw {
            destination: dst as u64,
            destination_size: dst_size,
            source: file as u64,
            file_offset: off,
            source_size: size,
            ..Default::default()
        };
        enqueue(dq, &file_req(0, len, dst.as_mut_ptr(), len));
        enqueue_status(dq, status, 0);
        enqueue_signal(dq, fence, 7);
        assert_eq!(is_complete(status, 0), 0);
        assert_eq!(completed(fence), 0);
        assert!(dst.iter().all(|&b| b == 0xAA), "no I/O before Submit");
        submit(dq);
        assert_eq!(&dst[..len as usize], &expected[..], "exact file bytes");
        assert!(dst[len as usize..].iter().all(|&b| b == 0xAA), "no write past the destination size");
        assert_eq!(is_complete(status, 0), 1);
        assert_eq!(get_hr(status, 0), S_OK);
        assert_eq!(completed(fence), 7);

        // Offset read, memory copy, and zlib / raw-deflate inflation share one status entry.
        let mut part = [0u8; 20];
        enqueue(dq, &file_req(10, 20, part.as_mut_ptr(), 20));
        let src = b"memory-to-memory payload".repeat(9);
        let mut copy = vec![0u8; src.len()];
        enqueue(
            dq,
            &DsRequestRaw {
                options: MEMORY_SOURCE,
                destination: copy.as_mut_ptr() as u64,
                destination_size: copy.len() as u32,
                source: src.as_ptr() as u64,
                source_size: src.len() as u32,
                ..Default::default()
            },
        );
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&expected).unwrap();
        let zdata = z.finish().unwrap();
        let mut d = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        d.write_all(&src).unwrap();
        let ddata = d.finish().unwrap();
        let mut zout = vec![0u8; expected.len()];
        let mut dout = vec![0u8; src.len()];
        for (data, out) in [(&zdata, &mut zout), (&ddata, &mut dout)] {
            enqueue(
                dq,
                &DsRequestRaw {
                    options: MEMORY_SOURCE | ZLIB,
                    destination: out.as_mut_ptr() as u64,
                    destination_size: out.len() as u32,
                    source: data.as_ptr() as u64,
                    source_size: data.len() as u32,
                    ..Default::default()
                },
            );
        }
        enqueue_status(dq, status, 1);
        submit(dq);
        assert_eq!(get_hr(status, 1), S_OK);
        assert_eq!(&part[..], &expected[10..30]);
        assert_eq!(copy, src);
        assert_eq!(zout, expected, "zlib-wrapped inflate");
        assert_eq!(dout, src, "raw-deflate inflate");

        // Failures land on the covering entry only; the next entry starts clean.
        let mut tail = [0u8; 64];
        enqueue(dq, &file_req(len as u64 - 8, 64, tail.as_mut_ptr(), 64));
        enqueue_status(dq, status, 2);
        enqueue(dq, &file_req(0, 8, tail.as_mut_ptr(), 8));
        enqueue_status(dq, status, 3);
        let mut bc = [0xEEu8; 16];
        enqueue(dq, &DsRequestRaw { options: 7 << 1, ..file_req(0, 16, bc.as_mut_ptr(), 16) });
        enqueue_status(dq, status, 4);
        enqueue(dq, &file_req(0, 16, bc.as_mut_ptr(), 16));
        let foreign = DsRequestRaw { source: status as u64, ..file_req(0, 16, bc.as_mut_ptr(), 16) };
        enqueue(dq, &foreign);
        enqueue_status(dq, status, 5);
        submit(dq);
        assert_eq!(get_hr(status, 2), DS_E_HANDLE_EOF);
        assert_eq!(get_hr(status, 3), S_OK);
        assert_eq!(&tail[..8], &expected[..8]);
        assert_eq!(get_hr(status, 4), S_OK, "BCPack completes with a placeholder");
        assert_eq!(get_hr(status, 5), E_INVALIDARG, "a non-file source pointer is rejected");
        assert_eq!(&bc[..], &expected[..16], "the plain read after the placeholder overwrote it");

        // Close: no handle, and queued reads fail instead of touching the file.
        enqueue(dq, &file_req(0, 16, bc.as_mut_ptr(), 16));
        enqueue_status(dq, status, 6);
        vfn::<FnVoid>(file, 3)(file);
        assert_eq!(get_handle(file), INVALID_HANDLE_VALUE);
        submit(dq);
        assert_eq!(get_hr(status, 6), DS_E_FILE_CLOSED);

        // A request still pending when the queue dies releases its file reference.
        enqueue(dq, &file_req(0, 16, bc.as_mut_ptr(), 16));
        for o in [fence, status, file, dq, f, dev] {
            release(o);
        }
    }
    let tel = rt.telemetry_snapshot().call_counts;
    for m in [
        "IDStorageFileX::GetHandle",
        "IDStorageFileX::GetHandle(closed)",
        "IDStorageQueueX::EnqueueRequest(file)",
        "IDStorageQueueX::EnqueueRequest(memory)",
        "IDStorageQueueX::EnqueueRequest(memory-zlib)",
        "IDStorageQueueX::EnqueueRequest(file-bcpack7)",
        "IDStorageQueueX::Submit(bcpack-placeholder-neutral-fill)",
        "IDStorageQueueX::EnqueueRequest(foreign-file)",
    ] {
        assert!(tel.get(m).copied().unwrap_or(0) >= 1, "telemetry missing {m}");
    }
    assert!(rt.object_counts().values().all(|c| c.live == 0), "{:?}", rt.object_counts());
}

/// Fake physical-page store for the DirectStorage page tests: handle -> 64 KiB page.
static FAKE_PAGES: std::sync::Mutex<Vec<(u64, Vec<u8>)>> = std::sync::Mutex::new(Vec::new());

fn fake_page_write(page: u64, offset: usize, data: &[u8]) -> bool {
    let mut g = FAKE_PAGES.lock().unwrap();
    match g.iter_mut().find(|(h, _)| *h == page) {
        Some((_, bytes)) if offset + data.len() <= bytes.len() => {
            bytes[offset..offset + data.len()].copy_from_slice(data);
            true
        }
        _ => false,
    }
}

fn fake_page_read(page: u64, offset: usize, out: &mut [u8]) -> bool {
    let g = FAKE_PAGES.lock().unwrap();
    match g.iter().find(|(h, _)| *h == page) {
        Some((_, bytes)) if offset + out.len() <= bytes.len() => {
            out.copy_from_slice(&bytes[offset..offset + out.len()]);
            true
        }
        _ => false,
    }
}

#[test]
fn dstorage_physical_page_destinations_span_pages() {
    let _serial = global_runtime_tests();
    use services::{DsRequestRaw, PhysicalPageAccessor, PHYSICAL_PAGE_BYTES};
    use std::io::Write;
    type FnEnqueue = unsafe extern "system" fn(*mut c_void, *const DsRequestRaw);
    type FnStatus = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
    type FnVoid = unsafe extern "system" fn(*mut c_void);
    const ZLIB: u64 = 1;
    const DST_PAGES: u64 = 1 << 21;
    const MEMORY_SOURCE: u64 = 1 << 22;
    const SRC_PAGES: u64 = 1 << 23;

    // Three non-adjacent handles, as a title page table holds them.
    let handles = [0x0000_1001_0000_0007u64, 0x0000_1001_0000_0002, 0x0000_1002_0000_0000];
    {
        let mut g = FAKE_PAGES.lock().unwrap();
        g.clear();
        for h in handles {
            g.push((h, vec![0x5Au8; PHYSICAL_PAGE_BYTES]));
        }
    }
    services::set_physical_page_accessor(Some(PhysicalPageAccessor { write: fake_page_write, read: fake_page_read }));

    let rt = D3D12XRuntime::new(false, None).unwrap();
    let f = rt.create_dstorage_factory();
    // 70 000 bytes starting 0xFF00 into the first page: 0x100 bytes there, one full page, the rest
    // in the third page.
    let page_offset = 0xFF00usize;
    let payload: Vec<u8> = (0..70_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(&payload).unwrap();
    let zdata = z.finish().unwrap();
    unsafe {
        let mut dq = null_mut();
        assert_eq!(vfn::<FnCreate3>(f, 3)(f, std::ptr::null(), &Guid::default(), &mut dq), S_OK);
        let mut status = null_mut();
        let create_status = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const i8, *const Guid, *mut *mut c_void) -> HResult>(f, 5);
        assert_eq!(create_status(f, 4, std::ptr::null(), &Guid::default(), &mut status), S_OK);
        let enqueue = vfn::<FnEnqueue>(dq, 3);
        let enqueue_status = vfn::<FnStatus>(dq, 4);
        let submit = vfn::<FnVoid>(dq, 6);
        let get_hr = vfn::<unsafe extern "system" fn(*mut c_void, u32) -> HResult>(status, 4);

        // Plain memory -> pages.
        enqueue(
            dq,
            &DsRequestRaw {
                options: MEMORY_SOURCE | DST_PAGES,
                destination: handles.as_ptr() as u64,
                destination_page_offset: page_offset as u64,
                destination_size: payload.len() as u32,
                source: payload.as_ptr() as u64,
                source_size: payload.len() as u32,
                ..Default::default()
            },
        );
        enqueue_status(dq, status, 0);
        submit(dq);
        assert_eq!(get_hr(status, 0), S_OK);
        let gather = || {
            let g = FAKE_PAGES.lock().unwrap();
            let page = |h: u64| g.iter().find(|(x, _)| *x == h).unwrap().1.clone();
            let mut all = page(handles[0]);
            all.extend(page(handles[1]));
            all.extend(page(handles[2]));
            all
        };
        let all = gather();
        assert!(all[..page_offset].iter().all(|&b| b == 0x5A), "bytes before the page offset untouched");
        assert_eq!(&all[page_offset..page_offset + payload.len()], &payload[..], "exact bytes across three pages");
        assert!(all[page_offset + payload.len()..].iter().all(|&b| b == 0x5A), "nothing past the destination size");

        // zlib memory -> pages, then pages -> memory reads it back.
        for (_, bytes) in FAKE_PAGES.lock().unwrap().iter_mut() {
            bytes.fill(0);
        }
        enqueue(
            dq,
            &DsRequestRaw {
                options: MEMORY_SOURCE | ZLIB | DST_PAGES,
                destination: handles.as_ptr() as u64,
                destination_page_offset: page_offset as u64,
                destination_size: payload.len() as u32,
                source: zdata.as_ptr() as u64,
                source_size: zdata.len() as u32,
                ..Default::default()
            },
        );
        let mut back = vec![0u8; payload.len()];
        enqueue(
            dq,
            &DsRequestRaw {
                options: MEMORY_SOURCE | SRC_PAGES,
                destination: back.as_mut_ptr() as u64,
                destination_size: back.len() as u32,
                source: handles.as_ptr() as u64,
                file_offset: page_offset as u64,
                source_size: back.len() as u32,
                ..Default::default()
            },
        );
        enqueue_status(dq, status, 1);
        submit(dq);
        assert_eq!(get_hr(status, 1), S_OK);
        assert_eq!(&gather()[page_offset..page_offset + payload.len()], &payload[..], "inflated across pages");
        assert_eq!(back, payload, "physical-page source gathers the same bytes");

        // An unknown page handle fails the covering status entry.
        let bad = [0xDEAD_0000u64; 2];
        enqueue(
            dq,
            &DsRequestRaw {
                options: MEMORY_SOURCE | DST_PAGES,
                destination: bad.as_ptr() as u64,
                destination_size: 16,
                source: payload.as_ptr() as u64,
                source_size: 16,
                ..Default::default()
            },
        );
        enqueue_status(dq, status, 2);
        submit(dq);
        assert_eq!(get_hr(status, 2), services::DS_E_UNKNOWN_PHYSICAL_PAGE);
        for o in [status, dq, f] {
            release(o);
        }
    }
    services::set_physical_page_accessor(None);
    let tel = rt.telemetry_snapshot().call_counts;
    for m in [
        "IDStorageQueueX::EnqueueRequest(memory->physical-pages)",
        "IDStorageQueueX::EnqueueRequest(memory-zlib->physical-pages)",
        "IDStorageQueueX::EnqueueRequest(physical-pages)",
        "IDStorageQueueX::Submit(physical-pages-written)",
    ] {
        assert!(tel.get(m).copied().unwrap_or(0) >= 1, "telemetry missing {m}: {tel:?}");
    }
}

#[test]
fn dstorage_inflate_handles_framing_and_short_streams() {
    let _serial = global_runtime_tests();
    use services::inflate_into;
    use std::io::Write;
    let data = b"short-stream payload ".repeat(40);
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(&data).unwrap();
    let zdata = z.finish().unwrap();
    // A destination larger than the stream: Ok with the real length, rest untouched.
    let mut out = vec![0xCCu8; data.len() + 100];
    let r = inflate_into(&zdata, &mut out).unwrap();
    assert_eq!(r.len, data.len());
    assert!(!r.raw_fallback);
    assert_eq!(&out[..data.len()], &data[..]);
    assert!(out[data.len()..].iter().all(|&b| b == 0xCC));
    // A destination smaller than the stream is an error, not a silent truncation.
    let mut small = vec![0u8; data.len() - 1];
    assert_eq!(inflate_into(&zdata, &mut small), Err(services::DS_E_INSUFFICIENT_BUFFER));
    // Corrupt data is reported as invalid.
    let mut out2 = vec![0u8; 64];
    assert_eq!(inflate_into(&[0x78, 0x9c, 0xff, 0xff, 0xff, 0xff], &mut out2), Err(services::DS_E_INVALID_DATA));
}

#[test]
fn bvh_builder_constructor_returns_this() {
    let mut storage = [0u64; 32];
    let this = storage.as_mut_ptr() as *mut c_void;
    let ret = unsafe { bvh_builder_construct(this, null_mut(), 1) };
    assert_eq!(ret, this, "MSVC constructors return `this` in RAX");
    unsafe { bvh_builder_destruct(this) };
}
#[test]
fn xg_texel_element_offsets_follow_the_reported_layout() {
    type FnTexel = unsafe extern "system" fn(*mut c_void, u32, u32, u64, u32, u32, u32, *mut u32) -> u64;
    type FnMip = unsafe extern "system" fn(*mut c_void, u32, u32) -> u64;
    // 128x4 R16G16B16A16_FLOAT (8 bytes per texel), 2 mips, 3 array slices.
    let mut desc = tex2d_desc(128, 4, 2, 10);
    desc.depth_or_array_size = 3;
    let mut xg = null_mut();
    unsafe {
        assert_eq!(xg_create_texture_computer(&desc as *const _ as _, &mut xg), S_OK);
        let texel = vfn::<FnTexel>(xg, 6);
        let mip_off = vfn::<FnMip>(xg, 5);
        let mut bit = 0xFFu32;
        assert_eq!(texel(xg, 0, 0, 0, 0, 0, 0, &mut bit), 0);
        assert_eq!(bit, 0);
        let row = texel(xg, 0, 0, 0, 1, 0, 0, null_mut());
        assert!(row >= 128 * 8, "one row of mip 0 is at least 1 KiB");
        assert_eq!(texel(xg, 0, 0, 5, 2, 0, 0, null_mut()), 2 * row + 5 * 8);
        let slice1 = texel(xg, 0, 0, 0, 0, 1, 0, null_mut());
        assert!(slice1 >= 4 * row, "array slice 1 follows slice 0");
        assert_eq!(texel(xg, 0, 1, 0, 0, 0, 0, null_mut()), mip_off(xg, 0, 1), "mip 1 starts at its mip offset");
        // XGTextureAddressComputer is not IUnknown: Release is slot 1.
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(xg, 1)(xg), 0);
    }
}

/// m6 p3i: depth-UAV stand-in formats and the pixel-input cache salt.
#[test]
fn depth_uav_stand_in_formats_and_ps_input_salt() {
    use crate::device::depth_storage_format as f;
    assert_eq!(f(118, 0), Some(57), "D16_UNORM_S8_UINT, unknown view: R16_UINT");
    assert_eq!(f(118, 56), Some(56), "the view's R16_UNORM");
    assert_eq!(f(40, 0), Some(41), "D32_FLOAT: R32_FLOAT");
    assert_eq!(f(118, 41), None, "texel size mismatch");
    assert_eq!(f(28, 0), None, "not a depth format");
    assert_eq!(crate::gpu::effective_ps_input_ena(0), 0x2);
    assert_eq!(crate::gpu::ps_input_salt(0), 0);
    assert_eq!(crate::gpu::ps_input_salt(0x2), 0, "default programs keep their cache keys");
    assert_ne!(crate::gpu::ps_input_salt(0x8080), 0);
    assert_ne!(crate::gpu::ps_input_salt(0x8080), crate::gpu::ps_input_salt(0x8002));
}