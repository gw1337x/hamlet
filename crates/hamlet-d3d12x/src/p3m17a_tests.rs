//! Milestone 6 Phase 3M-17A tests:
//! - Compute dispatches always block on pipeline compilation (`wait_pipeline_blocking`) and are
//!   never dropped even under `PipelineCompileMode::Async { wait_per_frame: Duration::ZERO }`.
//! - Pre-3D startup/bake graphics draws (`first_3d_frame == None`) also block under a non-zero
//!   async frame wait budget (`wait_per_frame > 0`), while `Duration::ZERO` still preserves the
//!   explicit async-skip behaviour verified by `hamlet_vk::m5_tests`.
//! - All generated test shaders pass `spirv-val --target-env vulkan1.4`, and the live RX 7800 XT
//!   SyncVal test passes with `0` VVL errors and `0` VVL warnings.

use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{ExpTarget, Inst, Operand, VectorAlu1Op};
use hamlet_spv::{compile_rdna_to_spirv, validate_spirv};

fn minimal_compute_spirv() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.s_endpgm();
    let words = a.finish();
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false)),
        use_page_table: true,
        local_size: [64, 1, 1],
        ..Default::default()
    };
    let c = compile_rdna_to_spirv(&words, &opts).expect("compile compute");
    validate_spirv(&c.spirv).expect("spirv-val compute");
    c.spirv
}

fn minimal_vs_ps_spirv() -> (Vec<u32>, Vec<u32>) {
    let mut vs = RdnaAssembler::new();
    vs.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineFloat(0.0f32.to_bits()));
    vs.vop1(VectorAlu1Op::MovB32, 1, Operand::InlineFloat(1.0f32.to_bits()));
    vs.inst(Inst::Exp {
        target: ExpTarget::Pos(0),
        en: 0xF,
        vsrc: [0, 0, 0, 1],
        compr: false,
        done: true,
        vm: false,
    });
    vs.s_endpgm();
    let vs_opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Vertex, 0, 16 << 1, false)),
        use_page_table: true,
        ..Default::default()
    };
    let vs_c = compile_rdna_to_spirv(&vs.finish(), &vs_opts).expect("compile vs");
    validate_spirv(&vs_c.spirv).expect("spirv-val vs");

    let mut ps = RdnaAssembler::new();
    ps.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineFloat(1.0f32.to_bits()));
    ps.inst(Inst::Exp {
        target: ExpTarget::Mrt(0),
        en: 0xF,
        vsrc: [0, 0, 0, 0],
        compr: false,
        done: true,
        vm: true,
    });
    ps.s_endpgm();
    let ps_opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false)),
        use_page_table: true,
        ..Default::default()
    };
    let ps_c = compile_rdna_to_spirv(&ps.finish(), &ps_opts).expect("compile ps");
    validate_spirv(&ps_c.spirv).expect("spirv-val ps");
    (vs_c.spirv, ps_c.spirv)
}

#[cfg(windows)]
#[test]
fn compute_and_pre3d_draws_never_drop_on_async_compile_zero_vvl() {
    use hamlet_vk::{PipelineCompileMode, RecordedCmd, RecordedFrame, VkConfig, VkContext, VkPresenter};
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::time::Duration;

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        cls_extra: i32,
        wnd_extra: i32,
        instance: *mut c_void,
        icon: *mut c_void,
        cursor: *mut c_void,
        background: *mut c_void,
        menu_name: *const u16,
        class_name: *const u16,
        icon_sm: *mut c_void,
    }
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn RegisterClassExW(wc: *const WndClassExW) -> u16;
        fn UnregisterClassW(name: *const u16, hinst: *mut c_void) -> i32;
        fn CreateWindowExW(
            ex: u32,
            cls: *const u16,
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
        fn DestroyWindow(hwnd: *mut c_void) -> i32;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize;
        fn PeekMessageW(msg: *mut [u64; 6], hwnd: *mut c_void, min: u32, max: u32, remove: u32) -> i32;
        fn TranslateMessage(msg: *const [u64; 6]) -> i32;
        fn DispatchMessageW(msg: *const [u64; 6]) -> isize;
    }
    unsafe extern "system" fn wnd_proc(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize {
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let pump = || {
        let mut msg = [0u64; 6];
        while unsafe { PeekMessageW(&mut msg, null_mut(), 0, 0, 1) } != 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    };

    let cs = minimal_compute_spirv();
    let (vs, ps) = minimal_vs_ps_spirv();

    let class = wide("HamletP3m17aTest");
    let title = wide("Hamlet P3M-17A Test");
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
            0x00CF_0000 | 0x1000_0000,
            i32::MIN,
            i32::MIN,
            256,
            256,
            null_mut(),
            null_mut(),
            hinst,
            null_mut(),
        )
    };
    assert!(!hwnd.is_null(), "CreateWindowExW");
    pump();

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-P3M17A".to_string(),
        enable_presentation: true,
        enable_validation: true,
        enable_sync_validation: true,
        ..Default::default()
    })
    .expect("VkContext with presentation + SyncVal");
    let validation = std::sync::Arc::clone(&vk.validation);

    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("VkPresenter");

    // 1. Even with zero async wait budget, a newly registered compute dispatch MUST block and run.
    const CS_PSO: usize = 0x717A_0001;
    presenter.set_pipeline_compile_mode(PipelineCompileMode::Async { wait_per_frame: Duration::ZERO });
    presenter.compute_cache_mut().insert_compute(CS_PSO, cs, 64, 64);
    let f0 = RecordedFrame {
        index: 0,
        cmds: vec![
            RecordedCmd::SetComputePipelineState(CS_PSO),
            RecordedCmd::SetComputeUserSgprs { sgprs: [0; 16], page_table_bda: 0, shader_id: 1 },
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
        ],
    };
    presenter.present_frame(&vk, &f0).expect("present compute frame");
    pump();
    let s0 = presenter.stats();
    assert_eq!(s0.pipeline_miss_dispatches, 0, "compute dispatch must never drop on async timeout: {s0:?}");
    assert_eq!(s0.gpu_dispatches, 1, "compute dispatch must execute: {s0:?}");
    assert_eq!(s0.skipped_dispatches, [0, 0, 0, 0]);

    // 2. With a real non-zero async wait budget before first 3D, a startup graphics draw blocks and runs.
    const GFX_PSO: usize = 0x717A_0002;
    presenter.set_pipeline_compile_mode(PipelineCompileMode::Async { wait_per_frame: Duration::from_millis(4) });
    presenter.pipeline_cache_mut().insert_graphics(GFX_PSO, vs, ps);
    let f1 = RecordedFrame {
        index: 1,
        cmds: vec![
            RecordedCmd::SetPipelineState(GFX_PSO),
            RecordedCmd::SetPrimitiveTopology(4),
            RecordedCmd::SetGraphicsUserSgprs { sgprs: [0; 16], page_table_bda: 0, shader_id: 2 },
            RecordedCmd::DrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
        ],
    };
    presenter.present_frame(&vk, &f1).expect("present pre-3D draw frame");
    pump();
    let s1 = presenter.stats();
    assert_eq!(s1.pipeline_miss_draws, 0, "pre-3D startup draw must not drop: {s1:?}");
    assert_eq!(s1.compiled_draws, 1, "pre-3D startup draw must execute: {s1:?}");

    drop(presenter);
    drop(vk);
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    assert_eq!(
        (validation.error_count(), validation.warning_count()),
        (0, 0),
        "VVL messages:\n{}",
        validation.snapshot_messages().join("\n")
    );
}
