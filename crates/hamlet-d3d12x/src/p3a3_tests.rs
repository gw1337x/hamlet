//! Milestone 6 phase 3A-3 tests: NGG programs as mesh pipelines, mesh user-SGPR packing, NGG
//! packet state, and a live RX 7800 XT `vkCmdDrawMeshTasksIndirectEXT` render with readback.

use crate::cmd::{DescriptorHeapBases, pack_mesh_user_sgprs};
use crate::gpu::{self, RootLayout};
use hamlet_rdna::kernels::{NggTriangle, kernel_flat_param_ps, kernel_ngg_triangle};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Measured NGG root (m6 p3a1 4.3): tables s16, s17, s18, root SRV s19:s20, 2 constants s21,
/// s22, resource heap s23, sampler heap s24 = push slots 0..8.
#[test]
fn mesh_user_sgprs_follow_the_measured_ngg_root() {
    let layout = RootLayout::from_params(&[(0, 1, 0, 0, 0), (0, 1, 0, 0, 0), (0, 1, 0, 0, 0), (3, 2, 4, 3, 0), (1, 2, 500, 0, 0)], 0xC00);
    let root = [0x1b81_1900, 0x197a0, 0x19440, 0, 0, 0x1000_0093, 0x31c_2f60];
    let heaps = DescriptorHeapBases { resources: 0x1ae1_0000, samplers: 0x1d41_0000 };
    let s = pack_mesh_user_sgprs(&root, Some(&layout), heaps);
    assert_eq!(&s[..9], &[0x1b81_1900, 0x197a0, 0x19440, 0, 0, 0x1000_0093, 0x31c_2f60, 0x1ae1_0000, 0x1d41_0000]);
    assert!(s[9..].iter().all(|&v| v == 0));
}

/// NGG packet state at the shifted offsets (VS/PS block + 0x54, as every NGG packet logged in
/// m6 p3c / p3e / p3f has it): back-face culling, counter-clockwise front, Z on + write,
/// GREATER_EQUAL (reverse Z), stencil on with REPLACE on pass, blend off.
#[test]
fn ngg_packet_state_reads_shifted_registers() {
    let mut p = vec![0u8; 488];
    let put = |p: &mut Vec<u8>, o: usize, v: u32| p[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut p, 0xCC, 0x000f_ffff);
    put(&mut p, 0xF0, 0x0008_0000);
    put(&mut p, 0xF4, 0x0020_1a42);
    put(&mut p, 0x10C, 0x0070_07e7);
    put(&mut p, 0x110, 0x0003_0030);
    put(&mut p, 0x114, 0x01ff_ff00);
    put(&mut p, 0x118, 0x01ff_ff00);
    put(&mut p, 0x124, 0x8000_0000);
    let s = gpu::ngg_state(&p);
    assert_eq!((s.cull_mode, s.front_counter_clockwise, s.depth_clip), (3, true, true));
    assert_eq!((s.depth_enable, s.depth_write, s.depth_func), (true, true, 7));
    assert_eq!((s.stencil_enable, s.stencil_front.pass, s.stencil_front.func, s.stencil_write_mask), (true, 3, 8, 0xff));
    assert!(!s.blend.enable);
    // The shadow variant: no culling, `005005e7`.
    put(&mut p, 0xF4, 0x0020_1a40);
    put(&mut p, 0x10C, 0x0050_05e7);
    let s = gpu::ngg_state(&p);
    assert_eq!((s.cull_mode, s.depth_enable, s.depth_write, s.depth_func), (1, true, true, 7));
}

/// An NGG program compiles to a `MeshEXT` module plus fragment module, and a Geometry-only
/// program to a mesh module with no fragment module.
#[test]
fn ngg_programs_compile_with_and_without_pixel_shader() {
    let gs = bytes(&kernel_ngg_triangle(NggTriangle { params: 1, clip: false }));
    let ps = bytes(&kernel_flat_param_ps());
    let (m, f) = gpu::compile_native_mesh_at(&gs, &ps, gpu::NGG_DEFAULT_RSRC, None, None).expect("mesh + ps");
    hamlet_spv::validate_spirv(&m).unwrap();
    hamlet_spv::validate_spirv(&f).unwrap();
    let (m, f) = gpu::compile_native_mesh_at(&gs, &[], gpu::NGG_DEFAULT_RSRC, None, None).expect("mesh only");
    hamlet_spv::validate_spirv(&m).unwrap();
    assert!(f.is_empty());
}

/// Live RX 7800 XT: the hand-assembled RDNA 2 NGG shader (2 x wave64, 3 barrier sites,
/// `GS_ALLOC_REQ`, buffered exports) runs as a `MeshEXT` pipeline through
/// `vkCmdDrawMeshTasksIndirectEXT` with its group count read on the GPU from host memory
/// (through the indirect sanitizer). It draws a full-screen triangle whose colour is
/// `(s16, 0.5, 0, s16)`; s16 = 1.0 comes from the mesh user slot 0. The render target is read
/// back and must be orange everywhere; VVL (sync validation on) must report 0 / 0.
#[cfg(windows)]
#[test]
fn vulkan_live_ngg_mesh_draw_indirect_renders() {
    use crate::present_tests::win32::*;
    use hamlet_vk::{RecordedCmd, RecordedFrame, RenderTargetDesc, VkConfig, VkContext, VkPresenter};
    use std::ptr::null_mut;

    let class = wide("HamletMeshTest");
    let title = wide("Hamlet mesh test");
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

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-Mesh".into(), enable_presentation: true, ..Default::default() }).expect("Vulkan context");
    assert!(vk.caps.has_mesh_shader, "VK_EXT_mesh_shader must be usable on this GPU");
    let validation = std::sync::Arc::clone(&vk.validation);
    let gs = bytes(&kernel_ngg_triangle(NggTriangle { params: 1, clip: true }));
    let ps = bytes(&kernel_flat_param_ps());
    let (ms, fs) = gpu::compile_native_mesh_at(&gs, &ps, gpu::NGG_DEFAULT_RSRC, None, None).expect("compile NGG program");

    // Group counts {1, 1, 1} in imported host memory (page aligned, one page).
    let align = vk.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let layout = std::alloc::Layout::from_size_align(align, align).unwrap();
    let host = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!host.is_null());
    let args = unsafe { host.add(64) };
    unsafe { std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr(), args.cast::<u32>(), 3) };

    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");
    presenter.set_pipeline_compile_mode(hamlet_vk::PipelineCompileMode::Sync);
    presenter.import_host_memory(&vk, host, align).expect("import");
    const PSO: usize = 0x5000_4e47;
    let state = hamlet_vk::GraphicsState { blend: hamlet_vk::BlendState::OPAQUE, cull_mode: 1, ..Default::default() };
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO, ms, fs, state, crate::gpu::NGG_MESH);
    assert!(presenter.pipeline_cache_mut().is_mesh(PSO));
    let target = RenderTargetDesc { key: 0x7a7a, width: 64, height: 64, dxgi_format: 28, srv_index: 0, is_depth: false, ..Default::default() };
    presenter.register_target(&vk, &target).expect("target");
    let mut sgprs = [0u32; 16];
    sgprs[0] = 1.0f32.to_bits();
    let frame = |index: u64| RecordedFrame {
        index,
        cmds: vec![
            RecordedCmd::SetRenderTargets { colors: vec![target], depth: None },
            RecordedCmd::ClearTarget { target, rgba_bits: [0.0f32, 0.0, 0.0, 1.0].map(f32::to_bits), rects: Vec::new() },
            RecordedCmd::SetPipelineState(PSO),
            RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 64.0, h: 64.0, min_depth: 0.0, max_depth: 1.0 },
            RecordedCmd::SetScissor { left: 0, top: 0, right: 64, bottom: 64 },
            RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
            RecordedCmd::DrawMeshTasksIndirect { args: args as u64, max_count: 1, stride: 12, count_args: 0 },
        ],
    };
    for i in 0..2 {
        presenter.present_frame(&vk, &frame(i)).expect("present_frame");
        pump();
    }
    let stats = presenter.stats();
    eprintln!("presenter stats: {stats:?}");
    assert_eq!(stats.mesh_draws, 2, "{stats:?}");
    assert_eq!(stats.mesh_skipped, [0; 3]);
    let (w, h, px) = presenter.read_back_target(&vk, target.key).expect("readback");
    assert_eq!((w, h), (64, 64));
    let at = |x: usize, y: usize| &px[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
    let lit = (0..64 * 64).filter(|&i| px[i * 4] > 200).count();
    eprintln!("centre pixel {:?}, lit {lit} of 4096", at(32, 32));
    for (x, y) in [(1, 1), (32, 32), (62, 62), (5, 60), (60, 5)] {
        let p = at(x, y);
        assert!(p[0] > 240 && (100..160).contains(&p[1]) && p[2] < 16, "pixel ({x},{y}) = {p:?}");
    }
    assert_eq!(lit, 4096, "the full-screen triangle covers the target");
    assert_eq!(presenter.sanitizer_stats().1, 0, "valid group counts are not zeroed");

    // A garbage group count (the m6 p3a3 d1 hang shape) is zeroed by the sanitizer: no draw.
    unsafe { std::ptr::copy_nonoverlapping([0xffff_000au32, 0xffff_000b, 0xffff_000e].as_ptr(), args.cast::<u32>(), 3) };
    // Stats of a frame slot are read when the slot is reused: two more frames cycle both.
    for i in 2..6 {
        presenter.present_frame(&vk, &frame(i)).expect("present_frame garbage");
        pump();
    }
    let (_, _, px) = presenter.read_back_target(&vk, target.key).expect("readback");
    assert!(px.chunks_exact(4).all(|p| p[0] == 0), "zeroed command must not draw");
    assert!(presenter.sanitizer_stats().1 >= 1, "{:?}", presenter.sanitizer_stats());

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

/// Live RX 7800 XT (m6 p3m5): a mesh-paired pixel shader reading `s8` (slot 0), `s15` (slot 7,
/// resource heap), and `s16` (slot 8, sampler heap) via `pack_mesh_user_sgprs` must receive the
/// exact push-constant user slots `[0, 7, 8]` rather than `[8, 15, unseeded]`, with 0/0 VVL.
#[cfg(windows)]
#[test]
fn vulkan_live_ngg_mesh_ps_reads_user_sgprs_from_s8() {
    use crate::present_tests::win32::*;
    use hamlet_rdna::enc::RdnaAssembler;
    use hamlet_rdna::{ExpTarget, Inst, Operand, VectorAlu1Op};
    use hamlet_vk::{RecordedCmd, RecordedFrame, RenderTargetDesc, VkConfig, VkContext, VkPresenter};
    use std::ptr::null_mut;

    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::Sgpr(8));
    a.vop1(VectorAlu1Op::MovB32, 1, Operand::Sgpr(15));
    a.vop1(VectorAlu1Op::MovB32, 2, Operand::Sgpr(16));
    a.vop1(VectorAlu1Op::MovB32, 3, Operand::InlineFloat(1.0f32.to_bits()));
    a.inst(Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, vsrc: [0, 1, 2, 3], compr: false, done: true, vm: true });
    a.s_endpgm();
    let ps = bytes(&a.finish());
    let gs = bytes(&kernel_ngg_triangle(NggTriangle { params: 0, clip: false }));
    let (ms, fs) = gpu::compile_native_mesh_at(&gs, &ps, gpu::NGG_DEFAULT_RSRC, None, None).expect("compile mesh+ps");
    hamlet_spv::validate_spirv(&ms).unwrap();
    hamlet_spv::validate_spirv(&fs).unwrap();

    let class = wide("HamletMeshPsSgprTest");
    let title = wide("Hamlet mesh PS SGPR test");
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

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-MeshPsSgpr".into(), enable_presentation: true, ..Default::default() }).expect("Vulkan context");
    assert!(vk.caps.has_mesh_shader);
    let validation = std::sync::Arc::clone(&vk.validation);

    let align = vk.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let layout = std::alloc::Layout::from_size_align(align, align).unwrap();
    let host = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!host.is_null());
    let args = unsafe { host.add(64) };
    unsafe { std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr(), args.cast::<u32>(), 3) };

    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");
    presenter.set_pipeline_compile_mode(hamlet_vk::PipelineCompileMode::Sync);
    presenter.import_host_memory(&vk, host, align).expect("import");
    const PSO: usize = 0x5000_5338;
    let state = hamlet_vk::GraphicsState { blend: hamlet_vk::BlendState::OPAQUE, cull_mode: 1, ..Default::default() };
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO, ms, fs, state, crate::gpu::NGG_MESH);
    let target = RenderTargetDesc { key: 0x7a7b, width: 64, height: 64, dxgi_format: 28, srv_index: 0, is_depth: false, ..Default::default() };
    presenter.register_target(&vk, &target).expect("target");

    let mut sgprs = [0u32; 16];
    sgprs[0] = 0.25f32.to_bits(); // -> PS s8
    sgprs[7] = 0.50f32.to_bits(); // -> PS s15 (resource heap slot)
    sgprs[8] = 0.75f32.to_bits(); // -> PS s16 (sampler heap slot)
    for i in 0..2 {
        let frame = RecordedFrame {
            index: i,
            cmds: vec![
                RecordedCmd::SetRenderTargets { colors: vec![target], depth: None },
                RecordedCmd::ClearTarget { target, rgba_bits: [0.0f32, 0.0, 0.0, 1.0].map(f32::to_bits), rects: Vec::new() },
                RecordedCmd::SetPipelineState(PSO),
                RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 64.0, h: 64.0, min_depth: 0.0, max_depth: 1.0 },
                RecordedCmd::SetScissor { left: 0, top: 0, right: 64, bottom: 64 },
                RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
                RecordedCmd::DrawMeshTasksIndirect { args: args as u64, max_count: 1, stride: 12, count_args: 0 },
            ],
        };
        presenter.present_frame(&vk, &frame).expect("present_frame");
        pump();
    }

    let (w, h, px) = presenter.read_back_target(&vk, target.key).expect("readback");
    assert_eq!((w, h), (64, 64));
    for (x, y) in [(1, 1), (32, 32), (62, 62)] {
        let p = &px[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
        assert!(
            (62..=66).contains(&p[0]) && (126..=130).contains(&p[1]) && (189..=193).contains(&p[2]) && p[3] == 255,
            "pixel ({x},{y}) = {p:?}, expected ~(64, 128, 191, 255)"
        );
    }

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
