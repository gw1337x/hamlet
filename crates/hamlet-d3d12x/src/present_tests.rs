//! Command-stream recording and live Vulkan presentation tests, driven through the COM
//! vtables the way the title drives them.

use super::*;
use crate::com::*;
use hamlet_vk::RecordedCmd;
use std::ffi::c_void;
use std::ptr::null_mut;

pub(crate) unsafe fn vfn<F: Copy>(obj: *mut c_void, idx: usize) -> F {
    unsafe {
        let vt = *(obj as *const *const *const ());
        let p = *vt.add(idx);
        assert!(!p.is_null(), "slot {idx} is NULL");
        std::mem::transmute_copy::<*const (), F>(&p)
    }
}

pub(crate) unsafe fn release(p: *mut c_void) -> u32 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(p, 2)(p) }
}

pub(crate) type FnCreate3 = unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult;
type FnCreateList =
    unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult;

/// Device, direct queue, allocator and an open direct command list.
pub(crate) struct Objects {
    pub dev: *mut c_void,
    pub queue: *mut c_void,
    pub alloc: *mut c_void,
    pub list: *mut c_void,
}

impl Objects {
    pub(crate) unsafe fn new(rt: &D3D12XRuntime) -> Self {
        unsafe {
            let dev = rt.create_device_com();
            let qdesc = CommandQueueDesc { list_type: 0, priority: 0, flags: 0, node_mask: 0 };
            let mut queue = null_mut();
            assert_eq!(vfn::<FnCreate3>(dev, 8)(dev, &qdesc as *const _ as _, &Guid::default(), &mut queue), S_OK);
            let mut alloc = null_mut();
            let create_alloc =
                vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult>(dev, 9);
            assert_eq!(create_alloc(dev, 0, &Guid::default(), &mut alloc), S_OK);
            let mut list = null_mut();
            assert_eq!(vfn::<FnCreateList>(dev, 12)(dev, 0, 0, alloc, null_mut(), &Guid::default(), &mut list), S_OK);
            Self { dev, queue, alloc, list }
        }
    }

    /// Record clear + viewport + scissor + topology + one triangle draw, close, execute.
    pub(crate) unsafe fn record_and_execute(&self, frame: usize, rgba: [f32; 4]) {
        let l = self.list;
        unsafe {
            if frame > 0 {
                assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(l, 10)(l, self.alloc, null_mut()), S_OK);
            }
            vfn::<unsafe extern "system" fn(*mut c_void, u64, *const [f32; 4], u32, *const c_void)>(l, 52)(l, 0, &rgba, 0, std::ptr::null());
            let vp = cmd::Viewport { x: 0.0, y: 0.0, w: 640.0, h: 360.0, min_depth: 0.0, max_depth: 1.0 };
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const cmd::Viewport)>(l, 21)(l, 1, &vp);
            let sc = cmd::Rect { left: 0, top: 0, right: 640, bottom: 360 };
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const cmd::Rect)>(l, 22)(l, 1, &sc);
            vfn::<unsafe extern "system" fn(*mut c_void, u32)>(l, 20)(l, 4);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(l, 9)(l), S_OK);
            let lists = [l];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(self.queue, 10)(self.queue, 1, lists.as_ptr());
        }
    }

    pub(crate) unsafe fn present(&self) -> HResult {
        unsafe {
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const c_void, *const c_void) -> HResult>(self.queue, 32)(
                self.queue,
                1,
                std::ptr::null(),
                std::ptr::null(),
            )
        }
    }

    pub(crate) unsafe fn release_all(self) {
        unsafe {
            for o in [self.list, self.alloc, self.queue] {
                release(o);
            }
            assert_eq!(release(self.dev), 0);
        }
    }
}

#[test]
fn command_lists_record_replayable_stream() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let vbs = [cmd::VertexBufferView { buffer_location: 0x1_0000, size_in_bytes: 96, stride_in_bytes: 32 }];
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, *const cmd::VertexBufferView)>(o.list, 48)(o.list, 0, 1, vbs.as_ptr());
        let ib = cmd::IndexBufferView { buffer_location: 0x2_0000, size_in_bytes: 12, format: 42 };
        vfn::<unsafe extern "system" fn(*mut c_void, *const cmd::IndexBufferView)>(o.list, 47)(o.list, &ib);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32)>(o.list, 13)(o.list, 6, 2, 0, -1, 0);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32)>(o.list, 14)(o.list, 4, 2, 1);
        o.record_and_execute(0, [0.1, 0.25, 0.6, 1.0]);

        let cmds = rt.pending_frame_cmds();
        assert_eq!(
            cmds,
            vec![
                RecordedCmd::SetVertexBuffers { start_slot: 0, views: vbs.to_vec() },
                RecordedCmd::SetIndexBuffer { buffer_location: 0x2_0000, size_in_bytes: 12, format: 42 },
                RecordedCmd::DrawIndexedInstanced { index_count: 6, instance_count: 2, start_index: 0, base_vertex: -1, start_instance: 0 },
                // No native compute PSO bound: the presenter must not run an earlier pipeline.
                RecordedCmd::SetComputePipelineState(0),
                RecordedCmd::Dispatch { x: 4, y: 2, z: 1 },
                RecordedCmd::ClearRenderTarget { rgba: [0.1, 0.25, 0.6, 1.0] },
                RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 640.0, h: 360.0, min_depth: 0.0, max_depth: 1.0 },
                RecordedCmd::SetScissor { left: 0, top: 0, right: 640, bottom: 360 },
                RecordedCmd::SetPrimitiveTopology(4),
                RecordedCmd::DrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
            ]
        );
        // A bogus colour pointer is ignored, not dereferenced.
        vfn::<unsafe extern "system" fn(*mut c_void, u64, *const [f32; 4], u32, *const c_void)>(o.list, 52)(o.list, 0, 0x10 as *const _, 0, std::ptr::null());

        // Reset clears the list; PresentX drains the frame (headless: nothing presented).
        o.record_and_execute(1, [1.0, 0.0, 0.0, 1.0]);
        let list_cmds = match &proxy::obj(o.list).state {
            proxy::ProxyState::CommandList(c) => c.recorded(),
            _ => unreachable!(),
        };
        assert_eq!(list_cmds.len(), 5, "Reset cleared the previous recording");
        assert_eq!(rt.pending_frame_cmds().len(), 10 + 5);
        assert_eq!(o.present(), S_OK);
        assert!(rt.pending_frame_cmds().is_empty());
        let rep = rt.presentation_report();
        assert_eq!((rep.present_calls, rep.presented_frames, rep.recorded_draws), (1, 0, 3));
        assert!(!rep.live);
        o.release_all();
    }
    let tel = rt.telemetry_snapshot().call_counts;
    assert_eq!(tel["ID3D12CommandQueue::PresentX"], 1);
    assert_eq!(tel["ID3D12GraphicsCommandList::IASetVertexBuffers"], 1);
    assert!(rt.unimplemented_slot_hits().is_empty());
}

#[cfg(windows)]
pub(crate) mod win32 {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct WndClassExW {
        pub cb_size: u32,
        pub style: u32,
        pub wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        pub cls_extra: i32,
        pub wnd_extra: i32,
        pub instance: *mut c_void,
        pub icon: *mut c_void,
        pub cursor: *mut c_void,
        pub background: *mut c_void,
        pub menu_name: *const u16,
        pub class_name: *const u16,
        pub icon_sm: *mut c_void,
    }

    pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    pub const WS_VISIBLE: u32 = 0x1000_0000;
    pub const CW_USEDEFAULT: i32 = i32::MIN;
    pub const PM_REMOVE: u32 = 1;

    #[link(name = "user32")]
    unsafe extern "system" {
        pub fn RegisterClassExW(c: *const WndClassExW) -> u16;
        pub fn UnregisterClassW(name: *const u16, inst: *mut c_void) -> i32;
        pub fn CreateWindowExW(
            ex: u32,
            class: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: *mut c_void,
            menu: *mut c_void,
            inst: *mut c_void,
            param: *mut c_void,
        ) -> *mut c_void;
        pub fn DestroyWindow(h: *mut c_void) -> i32;
        pub fn DefWindowProcW(h: *mut c_void, m: u32, w: usize, l: isize) -> isize;
        pub fn PeekMessageW(msg: *mut [u64; 6], h: *mut c_void, min: u32, max: u32, remove: u32) -> i32;
        pub fn TranslateMessage(msg: *const [u64; 6]) -> i32;
        pub fn DispatchMessageW(msg: *const [u64; 6]) -> isize;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }

    pub unsafe extern "system" fn wnd_proc(h: *mut c_void, m: u32, w: usize, l: isize) -> isize {
        unsafe { DefWindowProcW(h, m, w, l) }
    }

    pub fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn pump() {
        let mut msg = [0u64; 6];
        unsafe {
            while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

/// Live GPU test: real Win32 window, Vulkan 1.4 swapchain, 5 presented frames, VVL +
/// synchronization validation clean through teardown.
#[cfg(windows)]
#[test]
fn vulkan_live_present_zero_vvl_errors() {
    use win32::*;
    let class = wide("HamletPresentTest");
    let title = wide("Hamlet present test");
    let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
    let wc = WndClassExW {
        cb_size: size_of::<WndClassExW>() as u32,
        style: 0,
        wnd_proc,
        cls_extra: 0,
        wnd_extra: 0,
        instance: hinst,
        icon: null_mut(),
        cursor: null_mut(),
        background: null_mut(),
        menu_name: std::ptr::null(),
        class_name: class.as_ptr(),
        icon_sm: null_mut(),
    };
    assert_ne!(unsafe { RegisterClassExW(&wc) }, 0, "RegisterClassExW");
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            640,
            360,
            null_mut(),
            null_mut(),
            hinst,
            null_mut(),
        )
    };
    assert!(!hwnd.is_null(), "CreateWindowExW");
    pump();

    let rt = D3D12XRuntime::new(true, None).expect("Vulkan runtime with presentation");
    let validation = std::sync::Arc::clone(&rt.vk.as_ref().unwrap().validation);
    exports::set_presentation_window(hinst, hwnd);
    unsafe {
        let o = Objects::new(&rt);
        for frame in 0..5 {
            o.record_and_execute(frame, [0.1, 0.25, 0.6, 1.0]);
            assert_eq!(o.present(), S_OK);
            pump();
        }
        o.release_all();
    }
    let rep = rt.presentation_report();
    eprintln!("presentation report: {rep:?}");
    assert!(rep.live, "presenter attached: {:?}", rep.failure);
    assert_eq!(rt.presented_frames(), 5);
    assert_eq!((rep.recorded_draws, rep.gpu_draws), (5, 5));
    let report = rt.combined_report();
    assert_eq!(report.presented_frames, 5);
    drop(rt);
    exports::set_presentation_window(null_mut(), null_mut());
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Milestone 5 Track 3B: the title's three intro draws with its real RDNA 2 shaders
// ---------------------------------------------------------------------------------------------

pub(crate) mod intro {
    use super::*;
    use crate::pso::{DeserializeGraphicsPsoX, DeserializeShaderX};

    pub const W: u32 = 3840;
    pub const H: u32 = 2160;
    /// Draw 2's constant-buffer colour at CBV offset 0x20 (the capture holds zeros there).
    pub const TEST_COLOR: [f32; 4] = [0.25, 0.75, 0.5, 1.0];
    pub const EXPECT: [u8; 4] = [64, 191, 128, 255];

    pub fn shader(name: &str) -> Vec<u8> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../captures/m5_intro_shaders").join(name);
        std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    }

    pub type FnCreateCommitted = unsafe extern "system" fn(
        *mut c_void,
        *const HeapProperties,
        u32,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    pub type FnPlacedX =
        unsafe extern "system" fn(*mut c_void, u64, *const ResourceDesc, u32, *const c_void, *const Guid, *mut *mut c_void) -> HResult;
    pub type FnView = unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32, u64);
    pub type FnCbv = unsafe extern "system" fn(*mut c_void, *const ConstantBufferViewDesc, u64);
    pub type FnPlacedRawSrv = unsafe extern "system" fn(*mut c_void, *const ResourceDesc, *const u8, u64);
    pub type FnRootSig = unsafe extern "system" fn(*mut c_void, u32, *const c_void, usize, *const Guid, *mut *mut c_void) -> HResult;
    pub type FnDerived =
        unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const u8, *const Guid, *mut *mut c_void) -> HResult;

    pub fn tex2d(w: u32, h: u32, format: u32, flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: w as u64,
            height: h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags,
        }
    }

    pub fn buffer(bytes: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            layout: 1,
            flags: 0,
        }
    }

    pub unsafe fn committed(dev: *mut c_void, desc: &ResourceDesc) -> *mut c_void {
        let props = HeapProperties { heap_type: 1, cpu_page_property: 0, memory_pool_preference: 0, creation_node_mask: 1, visible_node_mask: 1 };
        let mut r = null_mut();
        let f = unsafe { vfn::<FnCreateCommitted>(dev, 27) };
        assert_eq!(unsafe { f(dev, &props, 0, desc, 0, std::ptr::null(), &Guid::default(), &mut r) }, S_OK);
        r
    }

    pub unsafe fn heap(dev: *mut c_void, ty: u32, n: u32, flags: u32) -> (*mut c_void, u64) {
        let d = DescriptorHeapDesc { heap_type: ty, num_descriptors: n, flags, node_mask: 0 };
        let mut h = null_mut();
        unsafe {
            assert_eq!(vfn::<FnCreate3>(dev, 14)(dev, &d as *const _ as _, &Guid::default(), &mut h), S_OK);
            (h, vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(h, 9)(h))
        }
    }

    /// `D3D12SerializeVersionedRootSignature` (version 1.1) -> `CreateRootSignature`.
    pub unsafe fn root_signature(dev: *mut c_void, params: &[[u8; 32]], flags: u32) -> *mut c_void {
        let desc = VersionedRootSignatureDesc {
            version: 2,
            desc: RootSignatureDescPrefix {
                num_parameters: params.len() as u32,
                p_parameters: params.as_ptr() as *const c_void,
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags,
            },
        };
        let mut blob = null_mut();
        unsafe {
            assert_eq!(exports::d3d12_serialize_versioned_root_signature(&desc as *const _ as _, &mut blob, null_mut()), S_OK);
            let ptr = vfn::<unsafe extern "system" fn(*mut c_void) -> *const c_void>(blob, 3)(blob);
            let len = vfn::<unsafe extern "system" fn(*mut c_void) -> usize>(blob, 4)(blob);
            let mut rs = null_mut();
            assert_eq!(vfn::<FnRootSig>(dev, 16)(dev, 0, ptr, len, &Guid::default(), &mut rs), S_OK);
            release(blob);
            rs
        }
    }

    pub fn root_param(words: [(usize, u64); 4]) -> [u8; 32] {
        let mut p = [0u8; 32];
        for (off, v) in words {
            p[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        p
    }

    pub unsafe fn deserialize(dev: *mut c_void, rs: *mut c_void, packet: &[u8], vs: &[u8], ps: &[u8]) -> *mut c_void {
        let sh = |b: &[u8]| DeserializeShaderX { p_gpu_instructions: b.as_ptr(), gpu_instructions_size: b.len(), p_meta_data: std::ptr::null(), meta_data_size: 0 };
        let none = DeserializeShaderX { p_gpu_instructions: std::ptr::null(), gpu_instructions_size: 0, p_meta_data: std::ptr::null(), meta_data_size: 0 };
        let d = DeserializeGraphicsPsoX {
            p_root_signature: rs,
            p_packet: packet.as_ptr() as *mut c_void,
            packet_size: packet.len(),
            p_meta_data: null_mut(),
            meta_data_size: 0,
            ps: sh(ps),
            vs: sh(vs),
            gs: none,
            es: none,
            hs: none,
            ls: none,
            fs: none,
        };
        let mut p = null_mut();
        unsafe { assert_eq!(vfn::<FnCreate3>(dev, 57)(dev, &d as *const _ as _, &Guid::default(), &mut p), S_OK) };
        p
    }

    pub fn put<T: Copy>(base: u64, off: u64, v: &[T]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (base + off) as *mut T, v.len()) };
    }

    /// One 24-byte intro vertex: position, packed colour, uv.
    pub fn vertex(pos: [f32; 3], rgba: u32, uv: [f32; 2]) -> [u32; 6] {
        [pos[0].to_bits(), pos[1].to_bits(), pos[2].to_bits(), rgba, uv[0].to_bits(), uv[1].to_bits()]
    }
}

/// Live RX 7800 XT proof: the title's three intro draws, with its six real RDNA 2 shaders
/// (section 5 of `m5_intro_draw_spec.md`) compiled by `hamlet-spv`, driven through the
/// D3D12.X COM interfaces exactly as list B of section 1 drives them: draw 1 (triangle list,
/// root SRV stream) and draw 2 (RECTLIST, descriptor table -> CBV colour at +0x20 set to a
/// non-zero test colour) into the offscreen 3840x2160 target with the depth target bound,
/// draw 3 (RECTLIST, table -> raw SRV + offscreen SRV + CBV) into the backbuffer, `PresentX`
/// of the backbuffer. Every backbuffer and offscreen pixel must read back as the test colour.
#[cfg(windows)]
#[test]
fn m5_real_intro_shaders_render_non_black_proof() {
    use intro::*;
    use win32::*;

    let class = wide("HamletIntroProof");
    let title = wide("Hamlet intro shader proof");
    let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
    let wc = WndClassExW {
        cb_size: size_of::<WndClassExW>() as u32,
        style: 0,
        wnd_proc,
        cls_extra: 0,
        wnd_extra: 0,
        instance: hinst,
        icon: null_mut(),
        cursor: null_mut(),
        background: null_mut(),
        menu_name: std::ptr::null(),
        class_name: class.as_ptr(),
        icon_sm: null_mut(),
    };
    assert_ne!(unsafe { RegisterClassExW(&wc) }, 0, "RegisterClassExW");
    let hwnd = unsafe {
        CreateWindowExW(0, class.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, 960, 540, null_mut(), null_mut(), hinst, null_mut())
    };
    assert!(!hwnd.is_null(), "CreateWindowExW");
    pump();

    let vs = [shader("Vertex_d1_VS_Clear.bin"), shader("Vertex_d2_66479e9f045dd1aa.bin"), shader("Vertex_d3_1493f104502f79e8.bin")];
    let ps = [shader("Pixel_d1_PS_Clear.bin"), shader("Pixel_d2_c4ec50ad3da88a5a.bin"), shader("Pixel_d3_f961cb1ad25eb42f.bin")];
    for (i, (v, p)) in vs.iter().zip(&ps).enumerate() {
        eprintln!("draw {}: VS {} B fnv {:016x}, PS {} B fnv {:016x}", i + 1, v.len(), gpu::fnv1a64(v), p.len(), gpu::fnv1a64(p));
        let (vsp, psp) = gpu::compile_native_pair(v, p).unwrap_or_else(|e| panic!("draw {} shaders: {e}", i + 1));
        hamlet_spv::validate_spirv(&vsp).unwrap_or_else(|e| panic!("draw {} VS spirv-val: {e}", i + 1));
        hamlet_spv::validate_spirv(&psp).unwrap_or_else(|e| panic!("draw {} PS spirv-val: {e}", i + 1));
    }

    let rt = D3D12XRuntime::new(true, None).expect("Vulkan runtime with presentation");
    let validation = std::sync::Arc::clone(&rt.vk.as_ref().unwrap().validation);
    rt.set_window_override(Some((hinst, hwnd)));
    const FRAMES: u64 = 3;
    let frame_dwords: Vec<u64>;
    unsafe {
        let o = Objects::new(&rt);
        let dev = o.dev;

        // Transient slab placed over host memory the "title" owns (CreatePlacedResourceX).
        let slab_mem = sys::HostAlloc::new(0x20000).unwrap();
        let s = slab_mem.ptr() as u64;
        let mut slab = null_mut();
        assert_eq!(vfn::<FnPlacedX>(dev, 44)(dev, s, &buffer(0x20000), 0, std::ptr::null(), &Guid::default(), &mut slab), S_OK);
        // Records the bottom-of-pipe writes land in.
        let records = sys::HostAlloc::new(0x1000).unwrap();
        let d = records.ptr() as u64;

        let offscreen = committed(dev, &tex2d(W, H, 28, 0x1));
        let depth = committed(dev, &tex2d(W, H, 19, 0x2));
        let backbuffer = committed(dev, &tex2d(W, H, 28, 0x5));

        let (rtv_heap, rtv) = heap(dev, 2, 16, 0);
        let (dsv_heap, dsv) = heap(dev, 3, 8, 0);
        let (big_heap, big) = heap(dev, 0, 128, 1);
        let (staging_heap, staging) = heap(dev, 0, 3128, 0);
        let rtv_desc = [28u32, 4, 0, 0, 0, 0];
        vfn::<FnView>(dev, 20)(dev, offscreen, rtv_desc.as_ptr(), rtv + 14 * 112);
        vfn::<FnView>(dev, 20)(dev, backbuffer, rtv_desc.as_ptr(), rtv);
        let dsv_desc = [20u32, 3, 0, 0, 0, 0];
        vfn::<FnView>(dev, 21)(dev, depth, dsv_desc.as_ptr(), dsv + 5 * 128);
        // CreateShaderResourceView(offscreen, {28, TEXTURE2D, 0x1688, mip 0, 1 mip}) -> heap 0 slot 98.
        let srv_desc = [28u32, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        vfn::<FnView>(dev, 18)(dev, offscreen, srv_desc.as_ptr(), big + 98 * 32);
        let srv_slot = *((big + 98 * 32) as *const [u32; 8]);
        assert!(srv_slot[0] >= hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE, "offscreen SRV names its image: {srv_slot:x?}");

        // RS-1: one root SRV (t0, space 3). RS-2: one table with one volatile CBV range (b27, space 1).
        let rs1 = root_signature(dev, &[root_param([(0, 3), (8, 0 | (3 << 32)), (16, 0), (24, 0)])], 0);
        let ranges = [2u32, 1, 27, 1, 1, u32::MAX];
        let rs2 = root_signature(dev, &[root_param([(0, 0), (8, 1), (16, ranges.as_ptr() as u64), (24, 0)])], 1);

        // PSOs: deserialized raw code; PSO-2 derived from PSO-2b with RASTERIZER (cull back,
        // front counter-clockwise) and BLEND (off) overrides, as the title does.
        let mut packet3 = vec![0u8; 388];
        packet3[0xD0..0xD4].copy_from_slice(&0xe501_0501u32.to_le_bytes());
        let mut packet2b = vec![0u8; 388];
        packet2b[0xD0..0xD4].copy_from_slice(&0xe504_0504u32.to_le_bytes());
        let pso1 = deserialize(dev, rs1, &[0u8; 388], &vs[0], &ps[0]);
        let pso2b = deserialize(dev, rs2, &packet2b, &vs[1], &ps[1]);
        let pso3 = deserialize(dev, rs2, &packet3, &vs[2], &ps[2]);
        let mut derived = vec![0u8; 2 * 332];
        derived[0..4].copy_from_slice(&1u32.to_le_bytes());
        for (off, v) in [(4usize, 3u32), (8, 3), (12, 1), (28, 1)] {
            derived[off..off + 4].copy_from_slice(&v.to_le_bytes()); // FillMode SOLID, CullMode BACK, FrontCCW, DepthClip
        }
        derived[332..336].copy_from_slice(&2u32.to_le_bytes());
        let rt0 = 332 + 4 + 8;
        for (off, v) in [(0usize, 0u32), (8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1), (32, 4)] {
            derived[rt0 + off..rt0 + off + 4].copy_from_slice(&v.to_le_bytes());
        }
        derived[rt0 + 36] = 0xF;
        let mut pso2 = null_mut();
        assert_eq!(vfn::<FnDerived>(dev, 55)(dev, pso2b, 2, derived.as_ptr(), &Guid::default(), &mut pso2), S_OK);

        // Draw 1 stream at S + 0x1FF80: two headers, then (pos3, colour4) x 3, stride 28.
        put(s, 0x1FF80, &[0x8e3u32, 0, 0, 0xee4]);
        let clear_vert = |p: [f32; 3]| [p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0];
        put(s, 0x1FF90, &clear_vert([-1.0, 1.0, 0.0]));
        put(s, 0x1FFAC, &clear_vert([-1.0, -3.0, 0.0]));
        put(s, 0x1FFC8, &clear_vert([3.0, 1.0, 0.0]));
        // Draw 2: 96-byte CB (test colour at +0x20) and its vertices.
        put(s, 0x1FF20, &[0.0f32; 24]);
        put(s, 0x1FF40, &TEST_COLOR);
        put(s, 0x1EF30, &[vertex([-1.0, 1.0, 0.0], !0, [0.0, 0.0]), vertex([-1.0, -1.0, 0.0], !0, [0.0, 1.0]), vertex([1.0, -1.0, 0.0], !0, [1.0, 1.0])]);
        // Draw 3: two identity matrices (raw SRV), 480-byte CB with P at +0x160, vertices in pixels.
        let ident: [f32; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
        put(s, 0x1DE20, &ident);
        put(s, 0x1DE60, &ident);
        put(s, 0x1DC40, &[0.0f32; 120]);
        let p = [2.0 / W as f32, 0.0, 0.0, 0.0, 0.0, -2.0 / H as f32, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0];
        put(s, 0x1DC40 + 0x160, &p);
        put(s, 0x1DF10, &[vertex([0.0, 0.0, 0.0], !0, [0.0, 0.0]), vertex([0.0, H as f32, 0.0], !0, [0.0, 1.0]), vertex([W as f32, H as f32, 0.0], !0, [1.0, 1.0])]);

        // The three per-frame staging views (section 7.2) ...
        vfn::<FnCbv>(dev, 17)(dev, &ConstantBufferViewDesc { buffer_location: s + 0x1FF20, size_in_bytes: 96 }, staging + 15 * 32);
        let mut raw = [0u8; 64];
        raw[0..4].copy_from_slice(&39u32.to_le_bytes());
        raw[4..8].copy_from_slice(&1u32.to_le_bytes());
        raw[8..12].copy_from_slice(&0x1688u32.to_le_bytes());
        raw[24..28].copy_from_slice(&32u32.to_le_bytes());
        raw[32..36].copy_from_slice(&1u32.to_le_bytes());
        raw[40..48].copy_from_slice(&(s + 0x1DE20).to_le_bytes());
        raw[48..52].copy_from_slice(&22u32.to_le_bytes());
        vfn::<FnPlacedRawSrv>(dev, 70)(dev, &buffer(128), raw.as_ptr(), staging + 690 * 32);
        vfn::<FnCbv>(dev, 17)(dev, &ConstantBufferViewDesc { buffer_location: s + 0x1DC40, size_in_bytes: 480 }, staging + 18 * 32);
        // ... copied by the title itself into the transient tables.
        put(s, 0x1EF00, &*((staging + 15 * 32) as *const [u8; 32]));
        put(s, 0x1DEA0, &*((staging + 690 * 32) as *const [u8; 32]));
        put(s, 0x1DEC0, &*((big + 98 * 32) as *const [u8; 32]));
        put(s, 0x1DEE0, &*((staging + 18 * 32) as *const [u8; 32]));

        let l = o.list;
        type F2 = unsafe extern "system" fn(*mut c_void, u32);
        type FPtr = unsafe extern "system" fn(*mut c_void, *mut c_void);
        type FRoot = unsafe extern "system" fn(*mut c_void, u32, u64);
        type FOm = unsafe extern "system" fn(*mut c_void, u32, *const u64, i32, *const u64);
        type FVb = unsafe extern "system" fn(*mut c_void, u32, u32, *const cmd::VertexBufferView);
        type FW32 = unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32);
        type FW64 = unsafe extern "system" fn(*mut c_void, u64, u64, u32, u32);
        let off_rtv = rtv + 14 * 112;
        let bb_rtv = rtv;
        let ds = dsv + 5 * 128;
        let present = |res: *mut c_void| {
            let resources = [res];
            let src_rect = [0i32, 0, W as i32, H as i32];
            let mut plane = [0u8; 72];
            plane[8..12].copy_from_slice(&1u32.to_le_bytes());
            plane[0x10..0x18].copy_from_slice(&(resources.as_ptr() as u64).to_le_bytes());
            plane[0x18..0x20].copy_from_slice(&(src_rect.as_ptr() as u64).to_le_bytes());
            let present_params = [0u8; 32];
            let hr = vfn::<unsafe extern "system" fn(*mut c_void, u32, *const c_void, *const c_void) -> HResult>(o.queue, 32)(
                o.queue,
                1,
                plane.as_ptr() as *const c_void,
                present_params.as_ptr() as *const c_void,
            );
            assert_eq!(hr, S_OK);
            pump();
        };
        let read = |key: *mut c_void| rt.with_presenter(|p, vk| p.read_back_target(vk, key as u64)).expect("presenter attached").expect("readback");

        // Control frame: draw 1 alone must turn the (zero-initialised) offscreen target into
        // opaque black (section 9's first check).
        {
            vfn::<FPtr>(l, 25)(l, pso1);
            vfn::<FPtr>(l, 34)(l, rs1);
            vfn::<F2>(l, 20)(l, 4);
            vfn::<FOm>(l, 50)(l, 1, &off_rtv, 0, &ds);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const cmd::Rect)>(l, 22)(l, 1, &cmd::Rect { left: 0, top: 0, right: W as i32, bottom: H as i32 });
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const cmd::Viewport)>(l, 21)(l, 1, &cmd::Viewport { x: 0.0, y: 0.0, w: W as f32, h: H as f32, min_depth: 0.0, max_depth: 1.0 });
            vfn::<FRoot>(l, 44)(l, 0, s + 0x1FF80);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(l, 9)(l), S_OK);
            let lists = [l];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(o.queue, 10)(o.queue, 1, lists.as_ptr());
            present(offscreen);
            let (_, _, px) = read(offscreen);
            let not_black = px.chunks_exact(4).filter(|t| *t != [0, 0, 0, 255]).count();
            eprintln!("control (draw 1 only): offscreen pixel 0 = {:?}, {not_black} pixels differ from [0, 0, 0, 255]", &px[0..4]);
            assert_eq!(not_black, 0, "draw 1 (VS_Clear / PS_Clear) clears the offscreen target to opaque black");
        }

        let mut dwords = Vec::new();
        for frame in 0..FRAMES {
            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(l, 10)(l, o.alloc, null_mut()), S_OK);
            let heaps = [big_heap, staging_heap];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(l, 32)(l, 1, heaps.as_ptr());
            vfn::<FW32>(l, 71)(l, d + frame * 0x48, frame as u32 + 1, 0, 0);
            vfn::<FW64>(l, 72)(l, d + 0x800 + frame * 8, 0xA5A5_0000_0000_0000 | frame, 0, 0);
            vfn::<unsafe extern "system" fn(*mut c_void, u64, *const [f32; 4], u32, *const c_void)>(l, 52)(l, bb_rtv, &[0.0; 4], 0, std::ptr::null());
            vfn::<F2>(l, 20)(l, 4);
            vfn::<FPtr>(l, 25)(l, pso1);
            vfn::<FPtr>(l, 34)(l, rs1);
            vfn::<FOm>(l, 50)(l, 1, &off_rtv, 0, &ds);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const cmd::Rect)>(l, 22)(l, 1, &cmd::Rect { left: 0, top: 0, right: W as i32, bottom: H as i32 });
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const cmd::Viewport)>(l, 21)(l, 1, &cmd::Viewport { x: 0.0, y: 0.0, w: W as f32, h: H as f32, min_depth: 0.0, max_depth: 1.0 });
            vfn::<FRoot>(l, 44)(l, 0, s + 0x1FF80);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
            vfn::<F2>(l, 20)(l, 17);
            vfn::<FPtr>(l, 25)(l, pso2);
            vfn::<FPtr>(l, 34)(l, rs2);
            let vb2 = cmd::VertexBufferView { buffer_location: s + 0x1EF30, size_in_bytes: 4080, stride_in_bytes: 24 };
            vfn::<FVb>(l, 48)(l, 0, 1, &vb2);
            vfn::<FOm>(l, 50)(l, 1, &off_rtv, 0, &ds);
            vfn::<FRoot>(l, 36)(l, 0, s + 0x1EF00);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
            vfn::<FPtr>(l, 25)(l, pso3);
            vfn::<FPtr>(l, 34)(l, rs2);
            let vb3 = cmd::VertexBufferView { buffer_location: s + 0x1DF10, size_in_bytes: 4080, stride_in_bytes: 24 };
            vfn::<FVb>(l, 48)(l, 0, 1, &vb3);
            vfn::<FOm>(l, 50)(l, 1, &bb_rtv, 0, std::ptr::null());
            vfn::<FRoot>(l, 36)(l, 0, s + 0x1DEA0);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(l, 9)(l), S_OK);

            if frame == 0 {
                // What the list recorded for the draws: SGPRs before each, start vertex 0.
                let cmds = match &proxy::obj(l).state {
                    proxy::ProxyState::CommandList(c) => c.recorded(),
                    _ => unreachable!(),
                };
                let sgprs: Vec<[u32; 16]> = cmds
                    .iter()
                    .filter_map(|c| match c {
                        RecordedCmd::SetGraphicsUserSgprs { sgprs, .. } => Some(*sgprs),
                        _ => None,
                    })
                    .collect();
                assert_eq!(sgprs.len(), 3, "one SGPR block per draw");
                for (i, sg) in sgprs.iter().enumerate() {
                    eprintln!("draw {} user SGPRs: {:08x?}", i + 1, sg);
                    assert!(sg[0] != 0 && sg[1] == 0, "VB block below 4 GiB");
                    assert!(sg[8] != 0 && (sg[8] as u64) < (1 << 32));
                }
                assert_eq!(sgprs[0][9], 0, "root SRV guest alias fits 32 bits");
                assert_eq!(sgprs[1][8] as u64 + 0x30, rt.gpu.guest_va(s + 0x1EF30), "table handle -> slab alias");
            }

            let lists = [l];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(o.queue, 10)(o.queue, 1, lists.as_ptr());

            // PresentX(1 plane: the backbuffer, source rect = whole target).
            present(backbuffer);
            // Bottom-of-pipe writes land once the GPU finished the frame (m6 p3c P1), not at
            // ExecuteCommandLists.
            let w64 = (d + 0x800 + frame * 8) as *const u64;
            let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while w64.read_volatile() != 0xA5A5_0000_0000_0000 | frame && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            dwords.push(((d + frame * 0x48) as *const u32).read_volatile() as u64);
            assert_eq!(w64.read_volatile(), 0xA5A5_0000_0000_0000 | frame, "Write64BitValueBottomOfPipeX");
        }
        frame_dwords = dwords;

        let rep = rt.presentation_report();
        eprintln!("presentation report: {rep:?}");
        assert!(rep.live, "presenter attached: {:?}", rep.failure);
        assert_eq!(rep.presented_frames, FRAMES + 1);
        assert_eq!(rep.compiled_draws, 1 + 3 * FRAMES, "every draw ran the title's compiled shaders");
        let (pstats, failures, regions) = rt
            .with_presenter(|p, _| (p.stats(), p.pipeline_cache_mut().failed_len(), p.page_table().map(|t| t.mapped_pages())))
            .unwrap();
        eprintln!("presenter stats: {pstats:?}; pipeline failures {failures}; mapped guest pages {regions:?}");
        assert_eq!(pstats.blit_presents, FRAMES + 1, "PresentX blitted its plane-0 resource");
        assert_eq!(pstats.dropped_draws, 0);
        assert_eq!(failures, 0);

        let check = |name: &str, key: *mut c_void| {
            let (w, h, px) = read(key);
            assert_eq!((w, h), (W, H));
            let mut bad = 0usize;
            let mut first_bad = None;
            for (i, t) in px.chunks_exact(4).enumerate() {
                if t.iter().zip(EXPECT).any(|(a, b)| a.abs_diff(b) > 2) {
                    bad += 1;
                    first_bad.get_or_insert((i % W as usize, i / W as usize, [t[0], t[1], t[2], t[3]]));
                }
            }
            let at = |x: usize, y: usize| {
                let o = (y * W as usize + x) * 4;
                [px[o], px[o + 1], px[o + 2], px[o + 3]]
            };
            eprintln!(
                "{name}: corners {:?} {:?} {:?} {:?}, centre {:?}; {bad} of {} pixels outside {EXPECT:?} +-2 (first {first_bad:?})",
                at(0, 0),
                at(W as usize - 1, 0),
                at(0, H as usize - 1),
                at(W as usize - 1, H as usize - 1),
                at(W as usize / 2, H as usize / 2),
                px.len() / 4
            );
            assert_eq!(bad, 0, "{name}");
        };
        check("offscreen (draws 1+2)", offscreen);
        check("backbuffer (draw 3)", backbuffer);

        for obj in [pso1, pso2b, pso2, pso3, rs1, rs2, slab, offscreen, depth, backbuffer, rtv_heap, dsv_heap, big_heap, staging_heap] {
            release(obj);
        }
        o.release_all();
        drop(slab_mem);
        drop(records);
    }
    assert_eq!(frame_dwords, (1..=FRAMES).collect::<Vec<_>>(), "Write32BitValueBottomOfPipeX stored each frame number");
    assert!(rt.unimplemented_slot_hits().is_empty(), "{:?}", rt.unimplemented_slot_hits());
    drop(rt);
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    eprintln!("vvl_errors={errors} vvl_warnings={warnings}");
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}
