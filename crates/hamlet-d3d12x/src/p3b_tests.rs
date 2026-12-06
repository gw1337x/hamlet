//! Milestone 6 phase 3B tests: packet fixed-function state (depth, stencil, cull, clip,
//! per-MRT blend), full D3D12 desc decoders, and a live presenter run with depth SRVs, array
//! targets rendered by slice, slice-only clears, the dynamic stencil reference and storage
//! targets resting in `GENERAL`, under VVL with sync validation (0 / 0).

use crate::gpu;
use hamlet_rdna::kernels::{NggTriangle, kernel_flat_param_ps, kernel_ngg_triangle};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn put(p: &mut [u8], at: usize, v: u32) {
    p[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn vs_ps_packet_state_decodes_depth_stencil_cull_clip_and_mrt_blend() {
    let mut p = vec![0u8; 388];
    put(&mut p, 0x78, 0x0000_00F7); // CB_TARGET_MASK: RT0 RGB, RT1 RGBA
    put(&mut p, 0x9C, 0x0008_0000 | 3 << 26); // ZCLIP near + far disabled
    put(&mut p, 0xA0, 0x0020_1a42); // CULL_BACK, FACE 0 (CCW front)
    put(&mut p, 0xB8, 0x0070_07e7); // stencil on, Z on, write, ZFUNC 6, back-face stencil, funcs ALWAYS
    put(&mut p, 0xBC, 0x0003_0030); // front: zpass REPLACE; back: zpass REPLACE
    put(&mut p, 0xC0, 0x01ff_f000); // read mask 0xF0, write mask 0xFF
    put(&mut p, 0xD0, 0x8000_0000);
    put(&mut p, 0xD4, 0x4000_0504); // RT1: blend on, SRC_ALPHA / INV_SRC_ALPHA
    let s = gpu::deserialized_state(&p);
    assert_eq!((s.cull_mode, s.front_counter_clockwise), (3, true));
    assert!(s.depth_enable && s.depth_write && !s.depth_clip);
    assert_eq!(s.depth_func, 7, "AMD 6 GEQUAL = D3D12 7");
    assert!(s.stencil_enable);
    assert_eq!((s.stencil_read_mask, s.stencil_write_mask), (0xF0, 0xFF));
    assert_eq!((s.stencil_front.pass, s.stencil_front.fail, s.stencil_front.func), (3, 1, 8));
    assert_eq!(s.stencil_back.pass, 3);
    assert!(s.independent_blend);
    assert_eq!(s.blend.write_mask, 0x7);
    assert!(!s.blend.enable);
    let rt1 = s.blend_for(1);
    assert!(rt1.enable && rt1.write_mask == 0xF && (rt1.src, rt1.dst) == (5, 6), "{rt1:?}");
    assert_eq!(s.blend_for(2).write_mask, 0, "RT2 is masked off");
}

#[test]
fn d3d12_desc_decoders_read_stencil_clip_and_independent_blend() {
    let mut st = hamlet_vk::GraphicsState::default();
    // D3D12_DEPTH_STENCIL_DESC: depth on, write all, LESS; stencil on, masks 0x0F / 0xF0,
    // front {KEEP, INCR_SAT, REPLACE, EQUAL}, back {ZERO, KEEP, INVERT, ALWAYS}.
    let mut ds = vec![0u8; 52];
    for (o, v) in [(0, 1), (4, 1), (8, 2), (12, 1), (20, 1), (24, 4), (28, 3), (32, 3), (36, 2), (40, 1), (44, 6), (48, 8)] {
        put(&mut ds, o, v);
    }
    ds[16] = 0x0F;
    ds[17] = 0xF0;
    gpu::apply_depth_stencil(&mut st, &ds);
    assert!(st.stencil_enable && st.stencil_read_mask == 0x0F && st.stencil_write_mask == 0xF0);
    assert_eq!((st.stencil_front.depth_fail, st.stencil_front.pass, st.stencil_front.func), (4, 3, 3));
    assert_eq!((st.stencil_back.fail, st.stencil_back.pass), (2, 6));
    // D3D12_RASTERIZER_DESC with DepthClipEnable = FALSE.
    let mut rs = vec![0u8; 44];
    put(&mut rs, 4, 3);
    gpu::apply_rasterizer(&mut st, &rs);
    assert!(!st.depth_clip);
    // D3D12_BLEND_DESC with IndependentBlendEnable and RT1 additive.
    let mut bd = vec![0u8; 328];
    put(&mut bd, 4, 1);
    for (o, v) in [(8, 0), (48, 1), (56, 2), (60, 2), (64, 1), (68, 2), (72, 2), (76, 1)] {
        put(&mut bd, o, v);
    }
    bd[8 + 36] = 0xF;
    bd[48 + 36] = 0x3;
    gpu::apply_blend_desc(&mut st, &bd);
    assert!(st.independent_blend && !st.blend.enable);
    let rt1 = st.blend_for(1);
    assert!(rt1.enable && rt1.src == 2 && rt1.dst == 2 && rt1.write_mask == 0x3, "{rt1:?}");
}

/// Live: a 3-layer colour target (storage-capable RGBA8, so it rests in `GENERAL`) and a
/// 2-layer D32S8 depth target with SRVs; slice 0 is cleared blue, the mesh triangle renders
/// into slice 2 with depth + stencil (dynamic reference), slice 0 must stay blue. Depth SRV
/// and 2D-array descriptors are written; VVL (sync validation on) must report 0 / 0.
#[test]
fn vulkan_live_depth_srv_array_slices_and_stencil_ref() {
    use crate::present_tests::win32::*;
    use hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE;
    use hamlet_vk::{RecordedCmd, RecordedFrame, RenderTargetDesc, StencilFace, VkConfig, VkContext, VkPresenter};
    use std::ptr::null_mut;

    let class = wide("HamletP3bTest");
    let title = wide("Hamlet p3b test");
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
        CreateWindowExW(0, class.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, 320, 200, null_mut(), null_mut(), hinst, null_mut())
    };
    assert!(!hwnd.is_null(), "CreateWindowExW");
    pump();

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-P3B".into(), enable_presentation: true, ..Default::default() }).expect("Vulkan context");
    let validation = std::sync::Arc::clone(&vk.validation);
    let gs = bytes(&kernel_ngg_triangle(NggTriangle { params: 1, clip: true }));
    let ps = bytes(&kernel_flat_param_ps());
    let (ms, fs) = gpu::compile_native_mesh_at(&gs, &ps, gpu::NGG_DEFAULT_RSRC, None, None).expect("compile NGG program");

    let align = vk.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let layout = std::alloc::Layout::from_size_align(align, align).unwrap();
    let host = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!host.is_null());
    let args = unsafe { host.add(64) };
    unsafe { std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr(), args.cast::<u32>(), 3) };

    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");
    presenter.set_pipeline_compile_mode(hamlet_vk::PipelineCompileMode::Sync);
    presenter.import_host_memory(&vk, host, align).expect("import");
    const PSO: usize = 0x5000_3b3b;
    let replace = StencilFace { fail: 1, depth_fail: 1, pass: 3, func: 8 };
    let state = hamlet_vk::GraphicsState {
        blend: hamlet_vk::BlendState::OPAQUE,
        cull_mode: 1,
        depth_enable: true,
        depth_write: true,
        depth_func: 8,
        depth_clip: false,
        stencil_enable: true,
        stencil_front: replace,
        stencil_back: replace,
        ..Default::default()
    };
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO, ms, fs, state, crate::gpu::NGG_MESH);
    let color = RenderTargetDesc {
        key: 0x7b7b,
        width: 64,
        height: 64,
        dxgi_format: 28,
        srv_index: FRONTEND_TEXTURE_INDEX_BASE + 11,
        is_depth: false,
        array_size: 3,
        slice: 0,
        mips: 1,
    };
    let depth = RenderTargetDesc { key: 0x7c7c, dxgi_format: 20, srv_index: FRONTEND_TEXTURE_INDEX_BASE + 12, is_depth: true, array_size: 2, ..color };
    presenter.register_target(&vk, &color).expect("colour target");
    presenter.register_target(&vk, &depth).expect("depth target");
    let (c2, d1) = (RenderTargetDesc { slice: 2, ..color }, RenderTargetDesc { slice: 1, ..depth });
    let mut sgprs = [0u32; 16];
    sgprs[0] = 1.0f32.to_bits();
    let frame = |index: u64| RecordedFrame {
        index,
        cmds: vec![
            RecordedCmd::ClearTarget { target: color, rgba_bits: [0.0f32, 0.0, 1.0, 1.0].map(f32::to_bits), rects: Vec::new() },
            RecordedCmd::ClearTarget { target: c2, rgba_bits: [0.0f32, 0.0, 0.0, 1.0].map(f32::to_bits), rects: Vec::new() },
            RecordedCmd::ClearDepthStencil { target: d1, flags: 3, depth: 1.0, stencil: 0, rects: Vec::new() },
            RecordedCmd::SetRenderTargets { colors: vec![c2], depth: Some(d1) },
            RecordedCmd::SetStencilRef(7),
            RecordedCmd::SetBlendFactor([0.5; 4]),
            RecordedCmd::SetPipelineState(PSO),
            RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 64.0, h: 64.0, min_depth: 0.0, max_depth: 1.0 },
            RecordedCmd::SetScissor { left: 0, top: 0, right: 64, bottom: 64 },
            RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
            RecordedCmd::DrawMeshTasksIndirect { args: args as u64, max_count: 1, stride: 12, count_args: 0 },
            RecordedCmd::SetRenderTargets { colors: vec![], depth: None },
        ],
    };
    for i in 0..3 {
        presenter.present_frame(&vk, &frame(i)).expect("present_frame");
        pump();
    }
    let stats = presenter.stats();
    assert_eq!(stats.mesh_draws, 3, "{stats:?}");
    // Layer 0 was only cleared: the draw went to slice 2.
    let (w, h, px) = presenter.read_back_target(&vk, color.key).expect("readback");
    assert_eq!((w, h), (64, 64));
    assert!(px.chunks_exact(4).all(|p| p == [0, 0, 255, 255]), "slice 0 must keep its clear colour");

    drop(presenter);
    drop(vk);
    unsafe { std::alloc::dealloc(host, layout) };
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}
