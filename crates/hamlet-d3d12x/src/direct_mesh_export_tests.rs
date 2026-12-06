//! M7-V3 ticket 05: Direct Mesh Export parity on the RX 7800 XT. The same NGG program is
//! compiled with the staged lowering (M7-V2) and with direct export, both are drawn into
//! `R32G32B32A32_SFLOAT` offscreen targets through the runtime presenter (VVL + Sync
//! Validation on), and the read-back images must be bit-identical. The parameter colours are
//! flat-shaded from each triangle's provoking vertex, so the images expose vertex positions,
//! clip distances, triangle indices (including the `verts - 1` clamp), cull flags, unexported
//! (zero-filled) slots, dropped exports above the counts and the parameter values.
//!
//! Misc `Layer` / `ViewportIndex` (review finding 1): the presenter draws one layer through one
//! viewport, so a non-zero per-primitive value cannot be observed through the built-ins. The
//! `misc-layer-viewport-probe` case therefore reads them back through a probe. Both mesh modules
//! (staged and direct) get the same rewrite: the `BuiltIn Layer` / `BuiltIn ViewportIndex`
//! decorations of the per-primitive outputs become user `Location`s [`PROBE_LAYER_LOC`] /
//! [`PROBE_VIEWPORT_LOC`]. The rewrite changes only a decoration, so the emitted resolution code
//! is the code under test. A flat fragment shader then writes `(layer, viewport, 0, 1)`. The
//! kernel gives triangle `tid` layer `tid & 3` and viewport `(tid >> 2) & 3`, so a direct module
//! that dropped or misrouted the epilogue resolution (or left the zero-fill in place) draws a
//! different image.

use crate::gpu::{NGG_DEFAULT_RSRC, NGG_LDS_BYTES, compile_native_mesh_at};
use hamlet_ir::{CompileOptions, MESH_LOCAL_SIZE, MeshExportPlan, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::kernels::{AllocPrefix, NggParity, kernel_ngg_parity};
use hamlet_rdna::{ExpTarget, Inst, InterpOp, Operand, VectorAlu2Op};
use std::collections::BTreeMap;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Pixel shader: `mrt0 = sum of attr<a>` over `attrs`, each read flat (`v_interp_mov_f32 p0`).
fn sum_params_ps(attrs: &[u8]) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for (i, &attr) in attrs.iter().enumerate() {
        let base = if i == 0 { 0 } else { 4 };
        for c in 0..4u8 {
            a.inst(Inst::Vintrp { op: InterpOp::MovF32, vdst: base + c, vsrc: 2, attr, attrchan: c });
        }
        if i > 0 {
            for c in 0..4u8 {
                a.vop2(VectorAlu2Op::AddF32, c, Operand::Vgpr(4 + c), c);
            }
        }
    }
    a.inst(Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, vsrc: [0, 1, 2, 3], compr: false, done: true, vm: true });
    a.s_endpgm();
    a.finish()
}

/// User `Location`s the probe gives the per-primitive `Layer` / `ViewportIndex` outputs (above
/// every parameter location the kernels use).
const PROBE_LAYER_LOC: u32 = 30;
const PROBE_VIEWPORT_LOC: u32 = 31;

/// SPIR-V instruction words.
fn spv_op(op: u16, operands: &[u32]) -> Vec<u32> {
    let mut w = vec![((operands.len() as u32 + 1) << 16) | u32::from(op)];
    w.extend_from_slice(operands);
    w
}

/// A NUL-terminated SPIR-V literal string.
fn spv_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.resize(s.len() / 4 * 4 + 4, 0);
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The probe rewrite of a mesh module: `OpDecorate %v BuiltIn Layer` / `BuiltIn ViewportIndex`
/// become `OpDecorate %v Location PROBE_*_LOC` (same length, in place). Panics unless both are
/// present.
fn misc_probe_module(spirv: &[u32]) -> Vec<u32> {
    const OP_DECORATE: u32 = 71;
    const DEC_BUILTIN: u32 = 11;
    const DEC_LOCATION: u32 = 30;
    const BUILTIN_LAYER: u32 = 9;
    const BUILTIN_VIEWPORT_INDEX: u32 = 10;
    let mut out = spirv.to_vec();
    let mut found = [false; 2];
    let mut i = 5;
    while i < out.len() {
        let n = (out[i] >> 16) as usize;
        if out[i] == (4 << 16) | OP_DECORATE && out[i + 2] == DEC_BUILTIN {
            let slot = match out[i + 3] {
                BUILTIN_LAYER => Some((0, PROBE_LAYER_LOC)),
                BUILTIN_VIEWPORT_INDEX => Some((1, PROBE_VIEWPORT_LOC)),
                _ => None,
            };
            if let Some((k, loc)) = slot {
                out[i + 2] = DEC_LOCATION;
                out[i + 3] = loc;
                found[k] = true;
            }
        }
        i += n.max(1);
    }
    assert_eq!(found, [true, true], "mesh module declares per-primitive Layer and ViewportIndex");
    out
}

/// Probe fragment shader: `mrt0 = (float(layer), float(viewport), 0, 1)` from the flat
/// per-primitive inputs at [`PROBE_LAYER_LOC`] / [`PROBE_VIEWPORT_LOC`].
fn misc_probe_fs() -> Vec<u32> {
    let (main, void, fn_ty, u32_ty, f32_ty, v4, ptr_in, ptr_out, in_layer, in_vp, out, f0, f1, label) =
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    let (layer, vp, layer_f, vp_f, color) = (15, 16, 17, 18, 19);
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 20, 0];
    for i in [
        spv_op(17, &[1]),    // Capability Shader
        spv_op(17, &[5283]), // Capability MeshShadingEXT
        spv_op(10, &spv_str("SPV_EXT_mesh_shader")),
        spv_op(14, &[0, 1]), // Logical GLSL450
        spv_op(15, &[&[4, main][..], &spv_str("main"), &[in_layer, in_vp, out]].concat()),
        spv_op(16, &[main, 7]), // OriginUpperLeft
    ] {
        w.extend(i);
    }
    for (var, loc) in [(in_layer, PROBE_LAYER_LOC), (in_vp, PROBE_VIEWPORT_LOC)] {
        w.extend(spv_op(71, &[var, 30, loc]));
        w.extend(spv_op(71, &[var, 14])); // Flat
        w.extend(spv_op(71, &[var, 5271])); // PerPrimitiveEXT
    }
    w.extend(spv_op(71, &[out, 30, 0]));
    for i in [
        spv_op(19, &[void]),
        spv_op(33, &[fn_ty, void]),
        spv_op(21, &[u32_ty, 32, 0]),
        spv_op(22, &[f32_ty, 32]),
        spv_op(23, &[v4, f32_ty, 4]),
        spv_op(32, &[ptr_in, 1, u32_ty]),
        spv_op(32, &[ptr_out, 3, v4]),
        spv_op(59, &[ptr_in, in_layer, 1]),
        spv_op(59, &[ptr_in, in_vp, 1]),
        spv_op(59, &[ptr_out, out, 3]),
        spv_op(43, &[f32_ty, f0, 0]),
        spv_op(43, &[f32_ty, f1, 1.0f32.to_bits()]),
        spv_op(54, &[void, main, 0, fn_ty]),
        spv_op(248, &[label]),
        spv_op(61, &[u32_ty, layer, in_layer]),
        spv_op(61, &[u32_ty, vp, in_vp]),
        spv_op(112, &[f32_ty, layer_f, layer]),
        spv_op(112, &[f32_ty, vp_f, vp]),
        spv_op(80, &[v4, color, layer_f, vp_f, f0, f1]),
        spv_op(62, &[out, color]),
        spv_op(253, &[]),
        spv_op(56, &[]),
    ] {
        w.extend(i);
    }
    w
}

/// Mesh phase drivers `(name, fast codegen, legacy CFG)`: linear phases, the structured phase
/// loop, and the legacy `OpSwitch` state machine.
const DRIVERS: [(&str, bool, bool); 3] = [("linear", true, false), ("loop", false, false), ("legacy", true, true)];

/// The mesh module as `compile_native_mesh_at` builds it, with explicit packed-`f16` params,
/// for one phase driver.
fn compile_mesh(gs: &[u32], f16_params: &BTreeMap<u8, Option<u8>>, direct: bool, (_, fast, legacy): (&str, bool, bool)) -> (Vec<u32>, Option<MeshExportPlan>) {
    let opts = CompileOptions {
        local_size: [MESH_LOCAL_SIZE, 1, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, NGG_DEFAULT_RSRC.0, NGG_DEFAULT_RSRC.1, false)),
        use_page_table: true,
        lds_bytes: NGG_LDS_BYTES,
        f16_params: f16_params.clone(),
        ..Default::default()
    };
    hamlet_spv::set_direct_mesh_export_override(Some(direct));
    hamlet_spv::set_spv_opt_override(Some(fast), None);
    hamlet_spv::set_legacy_override(Some(legacy), None);
    let c = hamlet_spv::compile_rdna_to_spirv(gs, &opts);
    hamlet_spv::set_direct_mesh_export_override(None);
    hamlet_spv::set_spv_opt_override(None, None);
    hamlet_spv::set_legacy_override(None, None);
    let c = c.unwrap_or_else(|e| panic!("mesh compile (direct {direct}): {e}"));
    hamlet_spv::validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val (direct {direct}): {e}"));
    (c.spirv, c.mesh_export_plan)
}

struct Case {
    name: &'static str,
    kernel: NggParity,
    /// Parameters the pixel shader sums.
    ps_attrs: Vec<u8>,
    f16_params: BTreeMap<u8, Option<u8>>,
    /// User SGPR `s17` (non-zero ends every wave before the first barrier).
    s17: u32,
    /// The group must draw nothing (m6 p3f count rules).
    empty: bool,
    /// Draw through the misc layer / viewport probe (see the module docs).
    misc_probe: bool,
}

fn cases() -> Vec<Case> {
    let base = NggParity::default();
    let case = |name, kernel, empty| Case { name, kernel, ps_attrs: vec![0], f16_params: BTreeMap::new(), s17: 0, empty, misc_probe: false };
    let mut v = vec![
        case("wave0-hoisted-alloc", base, false),
        case("wave0-branch-alloc", NggParity { hoisted_alloc: false, ..base }, false),
        case("multi-barrier", NggParity { extra_barriers: 2, ..base }, false),
        case("clip-distance-implied-w", NggParity { clip: true, pos_w: false, ..base }, false),
        case("misc-layer-viewport", NggParity { misc: true, ..base }, false),
        case("counts-over-128", NggParity { verts: 200, ..base }, true),
        case("no-vertices-no-triangles", NggParity { verts: 0, prims: 50, ..base }, true),
        case("unexported-slots", NggParity { vert_lanes: 70, prim_lanes: 50, ..base }, false),
        case("exports-above-counts-dropped", NggParity { verts: 100, prims: 40, ..base }, false),
        case("live-sgpr-prefix", NggParity { alloc_prefix: AllocPrefix::LiveSgprs, ..base }, false),
        case("every-prefix-op", NggParity { alloc_prefix: AllocPrefix::Arith, verts: 100, prims: 40, ..base }, false),
        case("m0-before-barrier", NggParity { alloc_prefix: AllocPrefix::M0BeforeBarrier, ..base }, false),
        case("all-waves-end-after-alloc", NggParity { end_after_alloc_waves: 0b11, ..base }, true),
        case("wave1-ends-after-alloc", NggParity { end_after_alloc_waves: 0b10, ..base }, false),
    ];
    v.push(Case {
        name: "compr-partial-en",
        kernel: NggParity { params: 2, compr_param: true, partial_en: true, ..base },
        ps_attrs: vec![0, 1, 2],
        f16_params: BTreeMap::new(),
        s17: 0,
        empty: false,
        misc_probe: false,
    });
    v.push(Case {
        name: "packed-f16",
        kernel: NggParity { params: 1, ..base },
        ps_attrs: vec![0, 16],
        f16_params: BTreeMap::from([(0, Some(16))]),
        s17: 0,
        empty: false,
        misc_probe: false,
    });
    v.push(Case {
        name: "all-waves-finish-early",
        kernel: NggParity { end_if_s17: true, ..base },
        ps_attrs: vec![0],
        f16_params: BTreeMap::new(),
        s17: 1,
        empty: true,
        misc_probe: false,
    });
    v.push(Case { misc_probe: true, ..case("misc-layer-viewport-probe", NggParity { misc: true, misc_nonzero: true, ..base }, false) });
    v
}

#[cfg(windows)]
#[test]
fn vulkan_live_direct_mesh_export_matches_staged() {
    use crate::present_tests::win32::*;
    use hamlet_vk::{RecordedCmd, RecordedFrame, RenderTargetDesc, VkConfig, VkContext, VkPresenter};
    use std::ptr::null_mut;

    let class = wide("HamletDirectMeshTest");
    let title = wide("Hamlet direct mesh export test");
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

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-DirectMesh".into(), enable_presentation: true, ..Default::default() }).expect("Vulkan context");
    assert!(vk.caps.has_mesh_shader, "VK_EXT_mesh_shader must be usable on this GPU");
    let validation = std::sync::Arc::clone(&vk.validation);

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
    let state = hamlet_vk::GraphicsState { blend: hamlet_vk::BlendState::OPAQUE, cull_mode: 1, ..Default::default() };
    const W: u32 = 64;

    let mut frame_index = 0u64;
    let mut draws = 0u64;
    let mut slot = 0usize;
    let cases = cases();
    for (c, driver) in cases.iter().flat_map(|c| DRIVERS.map(|d| (c, d))) {
        let gs = kernel_ngg_parity(c.kernel);
        let fs = if c.misc_probe {
            let fs = misc_probe_fs();
            hamlet_spv::validate_spirv(&fs).unwrap_or_else(|e| panic!("probe fragment shader: {e}"));
            fs
        } else {
            compile_native_mesh_at(&bytes(&gs), &bytes(&sum_params_ps(&c.ps_attrs)), NGG_DEFAULT_RSRC, None, None).expect("pixel shader").1
        };
        let mut images = Vec::new();
        for direct in [false, true] {
            let (ms, plan) = compile_mesh(&gs, &c.f16_params, direct, driver);
            assert!(matches!(plan, Some(MeshExportPlan::Direct { .. })), "{}: {plan:?}", c.name);
            let ms = if c.misc_probe {
                let ms = misc_probe_module(&ms);
                hamlet_spv::validate_spirv(&ms).unwrap_or_else(|e| panic!("{} probe module (direct {direct}): {e}", c.name));
                ms
            } else {
                ms
            };
            slot += 1;
            let pso = 0x5000_0000 + slot;
            presenter.pipeline_cache_mut().insert_mesh_with_state(pso, ms, fs.clone(), state, crate::gpu::NGG_MESH);
            let target = RenderTargetDesc {
                key: 0x7d00 + slot as u64,
                width: W,
                height: W,
                dxgi_format: 2,
                srv_index: 0,
                is_depth: false,
                ..Default::default()
            };
            presenter.register_target(&vk, &target).expect("target");
            let mut sgprs = [0u32; 16];
            sgprs[1] = c.s17;
            let frame = RecordedFrame {
                index: frame_index,
                cmds: vec![
                    RecordedCmd::SetRenderTargets { colors: vec![target], depth: None },
                    RecordedCmd::ClearTarget { target, rgba_bits: [0.0f32, 0.0, 0.0, 0.0].map(f32::to_bits), rects: Vec::new() },
                    RecordedCmd::SetPipelineState(pso),
                    RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: W as f32, h: W as f32, min_depth: 0.0, max_depth: 1.0 },
                    RecordedCmd::SetScissor { left: 0, top: 0, right: W as i32, bottom: W as i32 },
                    RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
                    RecordedCmd::DrawMeshTasksIndirect { args: args as u64, max_count: 1, stride: 12, count_args: 0 },
                ],
            };
            frame_index += 1;
            presenter.present_frame(&vk, &frame).expect("present_frame");
            pump();
            draws += 1;
            let (w, h, px) = presenter.read_back_target(&vk, target.key).expect("readback");
            assert_eq!((w, h, px.len()), (W, W, (W * W * 16) as usize), "{}", c.name);
            images.push(px);
        }
        let name = format!("{}/{}", c.name, driver.0);
        let lit = images[0].chunks_exact(16).filter(|p| p.iter().any(|&b| b != 0)).count();
        eprintln!("{name}: {lit} of {} pixels drawn", W * W);
        if c.empty {
            assert_eq!(lit, 0, "{name}: the group must be empty");
        } else {
            assert!(lit > 0, "{name}: the staged reference drew nothing");
        }
        if c.misc_probe {
            // Non-vacuous: the staged reference shows every layer and viewport value 0..=3.
            let mut seen = [[false; 4]; 2];
            for p in images[0].chunks_exact(16).filter(|p| p[12..16] == 1.0f32.to_le_bytes()) {
                for (k, ch) in [&p[0..4], &p[4..8]].into_iter().enumerate() {
                    let v = f32::from_le_bytes(ch.try_into().unwrap());
                    assert!(v.fract() == 0.0 && (0.0..4.0).contains(&v), "{name}: probe value {v}");
                    seen[k][v as usize] = true;
                }
            }
            assert_eq!(seen, [[true; 4]; 2], "{name}: staged probe must show layers / viewports 0..=3");
        }
        let first_diff = images[0].iter().zip(&images[1]).position(|(a, b)| a != b);
        assert_eq!(first_diff, None, "{name}: direct image differs from staged at byte {first_diff:?}");
    }
    let stats = presenter.stats();
    assert_eq!(stats.mesh_draws, draws, "{stats:?}");
    assert_eq!(stats.mesh_skipped, [0; 3]);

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

/// Offline LLPC statistics for the hot Mesh GS, staged (M7-V2) vs direct: builds each mesh
/// pipeline (with a pixel shader reading every parameter, so no output is dead) through
/// `hamlet_vk::warm::Warmer` into an in-memory pipeline cache (nothing is written to disk) and
/// logs `VK_KHR_pipeline_executable_properties`. Run explicitly:
/// `HAMLET_PIPE_STATS=1 cargo test -p hamlet-d3d12x direct_mesh_export_hot_set_llpc_stats -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: needs HAMLET_PIPE_STATS=1, the corpus and the GPU"]
fn direct_mesh_export_hot_set_llpc_stats() {
    use hamlet_vk::pipeline::PassFormats;
    use hamlet_vk::warm::{WarmJob, Warmer};
    assert!(hamlet_vk::pipe_stats_enabled(), "set HAMLET_PIPE_STATS=1");
    let dir = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m6p3a1\shaders");
    let cache = std::env::temp_dir().join("hamlet-m7v3-05-no-such-cache.bin");
    let warmer = Warmer::new(&cache).expect("warmer");
    assert!(warmer.mesh_supported());
    let pass = PassFormats { colors: vec![hamlet_vk::ash::vk::Format::R8G8B8A8_UNORM], depth: hamlet_vk::ash::vk::Format::UNDEFINED };
    for hash in ["bd395566537897bc", "162af6a475f5649d", "5ef77f6f0ce1c9fd"] {
        let raw = std::fs::read(dir.join(format!("Geometry_{hash}.bin"))).expect("hot-set blob");
        let gs: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let prog = hamlet_rdna::decode_program(&gs).expect("decode");
        let mut params: Vec<u8> = prog
            .instructions
            .iter()
            .filter_map(|d| match d.op {
                Inst::Exp { target: ExpTarget::Param(n), .. } => Some(n),
                _ => None,
            })
            .collect();
        params.sort_unstable();
        params.dedup();
        let (_, fs) = compile_native_mesh_at(&raw, &bytes(&sum_params_ps(&params)), NGG_DEFAULT_RSRC, Some(0x1000_0000), None).expect("ps");
        for direct in [false, true] {
            let opts = CompileOptions {
                local_size: [MESH_LOCAL_SIZE, 1, 1],
                abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, NGG_DEFAULT_RSRC.0, NGG_DEFAULT_RSRC.1, false)),
                use_page_table: true,
                lds_bytes: NGG_LDS_BYTES,
                code_va: Some(0x1000_0000),
                ..Default::default()
            };
            hamlet_spv::set_direct_mesh_export_override(Some(direct));
            let c = hamlet_spv::compile_rdna_to_spirv(&gs, &opts);
            hamlet_spv::set_direct_mesh_export_override(None);
            let c = c.expect("mesh compile");
            let label = format!("{hash}-{}", if direct { "direct" } else { "staged" });
            eprintln!("{label}: plan {:?}, {} SPIR-V words, params {params:?}", c.mesh_export_plan, c.spirv.len());
            let job = WarmJob::Graphics {
                vs: &c.spirv,
                fs: &fs,
                state: hamlet_vk::GraphicsState::default(),
                first: hamlet_vk::FirstStage::Mesh(crate::gpu::ngg_mesh_stage(c.subgroup_size)),
                topology: hamlet_vk::ash::vk::PrimitiveTopology::TRIANGLE_LIST,
                rect_list: false,
                pass: &pass,
            };
            let t = warmer.build_labeled(job, &label).expect("pipeline");
            eprintln!("{label}: create {:.1} ms", t.create_ms);
        }
    }
}
