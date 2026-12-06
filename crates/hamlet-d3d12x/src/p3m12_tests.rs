//! Milestone 6 phase 3M-12 regression tests (zero-recompile P0 sweep):
//!
//! 1. direct `ID3D12GraphicsCommandList6::DispatchMesh` (slot 129) records a mesh draw;
//! 2. depth bias from D3D12 rasterizer descs (dynamic `vkCmdSetDepthBias` values per PSO);
//! 3. depth bounds: the enable from `DB_DEPTH_CONTROL` / `D3D12_DEPTH_STENCIL_DESC1`,
//!    `OMSetDepthBounds` (slot 109) and `OMSetDepthBoundsX` (slot 70);
//! 4. `XGTextureAddressComputer::CopyFromSubresource` (slot 9);
//!
//! plus the recipe-key compatibility of the widened `GraphicsState` and one live RX 7800 XT
//! run of targets 1 to 3 under VVL with synchronization validation (0 errors / 0 warnings).

use super::*;
use crate::cmd::{depth_bounds_valid, depth_bounds_x_args, RawArgs};
use crate::com::*;
use crate::gpu::{self, NativeProgram};
use crate::present_tests::{Objects, release, vfn};
use crate::pso::PsoState;
use hamlet_rdna::kernels::{NggTriangle, kernel_flat_param_ps, kernel_ngg_triangle};
use hamlet_vk::{BlendState, GraphicsState, RecordedCmd};
use std::ffi::c_void;
use std::ptr::null_mut;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn put(p: &mut [u8], at: usize, v: u32) {
    p[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn recorded(list: *mut c_void) -> Vec<RecordedCmd> {
    match unsafe { &proxy::obj(list).state } {
        proxy::ProxyState::CommandList(c) => c.recorded(),
        _ => unreachable!(),
    }
}

type FnSetPso = unsafe extern "system" fn(*mut c_void, *mut c_void);
type FnBounds = unsafe extern "system" fn(*mut c_void, f32, f32);
type FnDispatchMesh = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
type FnXgCopyInto = unsafe extern "system" fn(*mut c_void, *mut u8, u32, u32, *const u8, u32, u32) -> HResult;
/// The measured `CopyFromSubresource` shape: destination, plane, subresource, 0, source, pitches.
type FnXgCopyFrom = unsafe extern "system" fn(*mut c_void, *mut u8, u32, u32, u64, *const u8, u32, u32) -> HResult;

// ---------------------------------------------------------------------------------------------
// GraphicsState: the new field must not change what earlier runs recorded
// ---------------------------------------------------------------------------------------------

/// The `Debug` text of a state is part of its recipe key. A state without depth bounds must
/// print exactly what the derived `Debug` printed before the field existed.
#[test]
fn graphics_state_debug_text_is_unchanged_without_depth_bounds() {
    let s = GraphicsState::default();
    let blend = format!("{:?}", s.blend);
    let face = format!("{:?}", s.stencil_front);
    let expect = format!(
        "GraphicsState {{ blend: {blend}, mrt_blend: [{}], independent_blend: false, cull_mode: 1, front_counter_clockwise: false, depth_enable: false, depth_write: false, depth_func: 8, depth_clip: true, stencil_enable: false, stencil_read_mask: 255, stencil_write_mask: 255, stencil_front: {face}, stencil_back: {face}, depth_bias: false }}",
        vec![blend.clone(); 7].join(", ")
    );
    assert_eq!(format!("{s:?}"), expect);
    let with = GraphicsState { depth_bounds: true, ..s };
    assert_eq!(format!("{with:?}"), expect.replace("depth_bias: false }", "depth_bias: false, depth_bounds: true }"));
    assert_ne!(with, s);
}

#[test]
fn graphics_state_bytes_keep_depth_bounds_in_a_spare_bit() {
    let plain = GraphicsState { depth_clip: true, depth_bias: true, ..Default::default() };
    assert_eq!(plain.to_bytes()[70], 0b011, "bytes of states without depth bounds are unchanged");
    for (clip, bias) in [(false, false), (true, false), (false, true), (true, true)] {
        let s = GraphicsState { depth_clip: clip, depth_bias: bias, depth_bounds: true, ..Default::default() };
        assert_eq!(s.to_bytes()[70] & 4, 4);
        assert_eq!(GraphicsState::from_bytes(&s.to_bytes()), Some(s));
        let without = GraphicsState { depth_bounds: false, ..s };
        assert_ne!(s.to_bytes(), without.to_bytes());
        assert_eq!(GraphicsState::from_bytes(&without.to_bytes()), Some(without));
    }
}

/// Every graphics program the warm cache recorded keeps its key (skipped when the cache of the
/// development machine is not present).
#[test]
fn recorded_recipe_keys_still_match() {
    let dir = std::env::var("HAMLET_P3M12_RECIPES").unwrap_or_else(|_| r"D:\gw\hamlet\runtime-data\m6p3h\cache\v1\pipelines.bin".into());
    let Ok(file) = std::fs::read(&dir) else {
        eprintln!("recorded_recipe_keys_still_match: {dir} not present, skipped");
        return;
    };
    let (recipes, _) = crate::recipes::decode_pipelines(&file).expect("pipelines.bin header");
    assert!(!recipes.programs.is_empty());
    // Keys are FNV-1a over `kind, vs hash, ps hash, Debug text of the state[, salt]`
    // (`recipes::graphics_key`). Programs recorded before m6 p3lb were keyed with the state text
    // of that time, which had no `depth_bias` field; they are told apart here, not required to
    // match the current text.
    let fnv = |parts: &[&[u8]]| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for p in parts {
            for &b in *p {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            h = (h ^ 0xFF).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    let (mut current, mut pre_p3lb, mut wrong) = (0, 0, 0);
    for g in recipes.programs.values() {
        let mut n = NativeProgram::new(Vec::new(), Vec::new(), g.state);
        (n.vs_hash, n.ps_hash, n.mesh, n.ps_input_ena, n.ps_wave32, n.ps_col_format, n.ps_mask_export) = (g.vs_hash, g.ps_hash, g.mesh, g.ps_input_ena, g.ps_wave32, g.ps_col_format, g.ps_mask_export);
        // The depth bias a PSO binds is not part of its key.
        let biased = n.clone().with_desc_bias(Some([-16.0, 0.0, 1.5]));
        assert_eq!(crate::recipes::graphics_key(&n), crate::recipes::graphics_key(&biased));
        let old_text = format!("{:?}", g.state).replace(", depth_bias: false }", " }");
        let kind: &[u8] = if g.mesh { b"M" } else { b"G" };
        let salt = gpu::ps_input_salt(g.ps_input_ena).to_le_bytes();
        let (vs, ps) = (g.vs_hash.to_le_bytes(), g.ps_hash.to_le_bytes());
        let old_keys = [fnv(&[kind, &vs, &ps, old_text.as_bytes()]), fnv(&[kind, &vs, &ps, old_text.as_bytes(), &salt])];
        if crate::recipes::graphics_key(&n) == g.key {
            current += 1;
        } else if old_keys.contains(&g.key) {
            pre_p3lb += 1;
        } else {
            wrong += 1;
        }
    }
    eprintln!(
        "recorded_recipe_keys_still_match: {} programs: {current} match the current key, {pre_p3lb} carry a pre-p3lb key, {wrong} match neither",
        recipes.programs.len()
    );
    assert!(current > 0, "no recorded program matches the current key text");
    assert_eq!(wrong, 0, "recipe keys of recorded programs changed");
}

// ---------------------------------------------------------------------------------------------
// Target 2: depth bias from rasterizer descs
// ---------------------------------------------------------------------------------------------

fn rasterizer_desc(bias: i32, clamp: f32, slope: f32) -> Vec<u8> {
    let mut r = vec![0u8; 44];
    put(&mut r, 0, 3); // FILL_SOLID
    put(&mut r, 4, 3); // CULL_BACK
    put(&mut r, 12, bias as u32);
    put(&mut r, 16, clamp.to_bits());
    put(&mut r, 20, slope.to_bits());
    put(&mut r, 24, 1);
    r
}

#[test]
fn rasterizer_desc_depth_bias_is_read_and_enables_the_dynamic_bias() {
    assert_eq!(gpu::rasterizer_depth_bias(&rasterizer_desc(-100, -0.01, 1.75)), Some([-100.0, -0.01, 1.75]));
    assert_eq!(gpu::rasterizer_depth_bias(&rasterizer_desc(0, 0.0, 0.0)), Some([0.0; 3]));
    assert_eq!(gpu::rasterizer_depth_bias(&rasterizer_desc(7, f32::NAN, f32::INFINITY)), Some([7.0, 0.0, 0.0]), "non-finite fields count as 0");
    assert_eq!(gpu::rasterizer_depth_bias(&rasterizer_desc(i32::MAX, 0.0, 0.0)), None, "implausible constant");
    assert_eq!(gpu::rasterizer_depth_bias(&rasterizer_desc(1, 0.0, 1.0e9)), None, "implausible slope");
    assert_eq!(gpu::rasterizer_depth_bias(&rasterizer_desc(1, 0.0, 0.0)[..20]), None, "short desc");

    let mut st = GraphicsState::default();
    gpu::apply_rasterizer(&mut st, &rasterizer_desc(0, 0.0, 0.0));
    assert!(!st.depth_bias && st.cull_mode == 3 && st.depth_clip);
    gpu::apply_rasterizer(&mut st, &rasterizer_desc(0, 0.0, 2.0));
    assert!(st.depth_bias, "slope-only bias");
    gpu::apply_rasterizer(&mut st, &rasterizer_desc(-5, 0.0, 0.0));
    assert!(st.depth_bias, "constant-only bias");
    gpu::apply_rasterizer(&mut st, &rasterizer_desc(0, 0.5, 0.0));
    assert!(!st.depth_bias, "a clamp alone biases nothing; a later desc turns the bias off again");
}

/// A derived PSO takes the bias (state bit and values) of its rasterizer desc. Its depth-stencil
/// desc is the 52-byte form: whatever follows it is not a depth-bounds enable.
#[test]
fn derived_descs_carry_depth_bias_and_depth_bounds() {
    let typed = |ty: u32, body: &[u8]| {
        let mut b = vec![0u8; 332];
        put(&mut b, 0, ty);
        b[4..4 + body.len()].copy_from_slice(body);
        b
    };
    let mut prog = NativeProgram::new(Vec::new(), Vec::new(), GraphicsState::default());
    assert_eq!(prog.desc_bias, None);
    crate::device::apply_derived_override(&mut prog, &typed(1, &rasterizer_desc(-250, -0.5, 3.0)));
    assert_eq!(prog.desc_bias, Some([-250.0, -0.5, 3.0]));
    assert!(prog.state.depth_bias && prog.state.cull_mode == 3);
    // Depth-stencil desc: depth on, GREATER_EQUAL; the dword after its 52 bytes holds 1 (the
    // title leaves that memory unset, and in one desc of run d1 it was 1).
    let mut ds = vec![0u8; 56];
    for (o, v) in [(0, 1), (4, 0), (8, 7), (20, 1), (24, 1), (28, 1), (32, 8), (36, 1), (40, 1), (44, 1), (48, 8), (52, 1)] {
        put(&mut ds, o, v);
    }
    prog.state.depth_bounds = true; // from the source PSO's packet
    crate::device::apply_derived_override(&mut prog, &typed(0, &ds));
    assert!(prog.state.depth_enable && !prog.state.depth_write && prog.state.depth_func == 7);
    assert!(prog.state.depth_bounds, "a derived depth-stencil desc neither sets nor clears depth bounds");
    prog.state.depth_bounds = false;
    crate::device::apply_derived_override(&mut prog, &typed(0, &ds));
    assert!(!prog.state.depth_bounds, "the dword after the desc is not an enable");
    assert_eq!(prog.desc_bias, Some([-250.0, -0.5, 3.0]), "a depth-stencil desc leaves the bias alone");
    let before = prog.state;
    crate::device::apply_derived_override(&mut prog, &typed(3, &0xFFFF_FFFFu32.to_le_bytes()));
    assert_eq!(prog.state, before, "a sample-mask desc changes no pipeline state");
    // A later rasterizer desc without bias ends it.
    crate::device::apply_derived_override(&mut prog, &typed(1, &rasterizer_desc(0, 0.0, 0.0)));
    assert_eq!(prog.desc_bias, Some([0.0; 3]));
    assert!(!prog.state.depth_bias);
    // An unknown desc type (e.g. type 6) changes nothing and is counted with its first dwords.
    let before = prog.state;
    crate::device::apply_derived_override(&mut prog, &typed(6, &[0x11, 0, 0, 0, 0x22, 0, 0, 0]));
    assert_eq!(prog.state, before);
    let census = crate::hwstate::snapshot();
    assert!(census.keys().any(|k| k == "derived rasterizer-desc fill=3 cull=3 bias=-250 clamp=-0.5 slope=3"), "{census:?}");
    assert!(census.contains_key("derived depth-stencil-desc depth=1 write=0 func=7 stencil=0"), "{census:?}");
    assert!(census.contains_key("derived unknown-type 6 first dwords [0x11, 0x22, 0x0, 0x0]"), "{census:?}");
}

// ---------------------------------------------------------------------------------------------
// Target 3: depth bounds
// ---------------------------------------------------------------------------------------------

#[test]
fn depth_bounds_enable_comes_from_the_packet_bit_and_the_desc1_field() {
    // `DB_DEPTH_CONTROL` bit 3 at +0xB8 (VS/PS packets) and +0x10C (NGG packets).
    let mut p = vec![0u8; 388];
    put(&mut p, 0xB8, 0x0070_07e7);
    assert!(!gpu::deserialized_state(&p).depth_bounds);
    put(&mut p, 0xB8, 0x0070_07e7 | 8);
    let s = gpu::deserialized_state(&p);
    assert!(s.depth_bounds && s.depth_enable && s.depth_write && s.depth_func == 7, "the other fields of the register are unchanged");
    let mut n = vec![0u8; 488];
    put(&mut n, 0x10C, 0x0050_05e7 | 8);
    assert!(gpu::ngg_state(&n).depth_bounds);
    put(&mut n, 0x10C, 0x0050_05e7);
    assert!(!gpu::ngg_state(&n).depth_bounds);

    // `D3D12_DEPTH_STENCIL_DESC` (52 bytes) has no bounds field: the state keeps its value.
    let mut st = GraphicsState { depth_bounds: true, ..Default::default() };
    gpu::apply_depth_stencil(&mut st, &vec![0u8; 52]);
    assert!(st.depth_bounds);
    // `_DESC1`: `DepthBoundsTestEnable` @52, and only a BOOL 1 enables.
    let mut d = vec![0u8; 56];
    gpu::apply_depth_stencil(&mut st, &d);
    assert!(!st.depth_bounds);
    put(&mut d, 52, 1);
    gpu::apply_depth_stencil(&mut st, &d);
    assert!(st.depth_bounds);
    put(&mut d, 52, 1.0f32.to_bits());
    gpu::apply_depth_stencil(&mut st, &d);
    assert!(!st.depth_bounds, "a value that is not a BOOL is not an enable");
}

#[test]
fn depth_bounds_values_are_validated_and_clamped() {
    assert!(depth_bounds_valid(0.0, 1.0) && depth_bounds_valid(0.25, 0.25) && depth_bounds_valid(0.1, 0.9));
    for (min, max) in [(0.6, 0.5), (-0.1, 0.5), (0.0, 1.5), (f32::NAN, 1.0), (0.0, f32::INFINITY)] {
        assert!(!depth_bounds_valid(min, max), "({min}, {max})");
    }
    assert_eq!(depth_bounds_x_args(&RawArgs { ints: [7, 8, 9], floats: [0.125, 0.75, 99.0] }), (0.125, 0.75));
    assert_eq!(hamlet_vk::pipeline::sanitize_depth_bounds(-1.0, 2.0), [0.0, 1.0]);
    assert_eq!(hamlet_vk::pipeline::sanitize_depth_bounds(f32::NAN, f32::NAN), [0.0, 1.0]);
    assert_eq!(hamlet_vk::pipeline::sanitize_depth_bounds(0.25, 0.5), [0.25, 0.5]);
}

/// Through the COM vtable: slots 109 and 70 record the bounds (slot 70 through its register
/// stub), invalid bounds are dropped, and binding a PSO records the depth bias of its desc.
#[test]
fn command_list_records_depth_bounds_and_pso_depth_bias() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let l = o.list;
        let narrowed = |l: *mut c_void| match &proxy::obj(l).state {
            proxy::ProxyState::CommandList(c) => c.bounds_narrowed.load(std::sync::atomic::Ordering::Relaxed),
            _ => unreachable!(),
        };
        vfn::<FnBounds>(l, 109)(l, 0.25, 0.75);
        assert!(narrowed(l));
        vfn::<FnBounds>(l, 70)(l, 0.5, 1.0);
        vfn::<FnBounds>(l, 70)(l, 0.9, 0.1); // min > max: dropped
        vfn::<FnBounds>(l, 109)(l, f32::NAN, 1.0); // dropped
        assert!(narrowed(l), "a dropped call leaves the bounds as they were");
        vfn::<FnBounds>(l, 70)(l, 0.0, 1.0);
        assert!(!narrowed(l), "the whole range ends the narrowed state");
        assert_eq!(
            recorded(l),
            vec![
                RecordedCmd::SetDepthBounds { min: 0.25, max: 0.75 },
                RecordedCmd::SetDepthBounds { min: 0.5, max: 1.0 },
                RecordedCmd::SetDepthBounds { min: 0.0, max: 1.0 },
            ]
        );

        // PSOs with and without a rasterizer-desc bias.
        let pso_of = |bias: Option<[f32; 3]>| {
            let state = GraphicsState { depth_bias: bias.is_some_and(|b| b[0] != 0.0 || b[2] != 0.0), ..Default::default() };
            let native = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], state).with_desc_bias(bias);
            rt.new_pso_proxy(o.dev, PsoState::new("DerivedGraphicsX", Vec::new(), 0).with_native(Some(native)))
        };
        let (biased, zero, none) = (pso_of(Some([-100.0, -0.25, 1.5])), pso_of(Some([0.0; 3])), pso_of(None));
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(l, 10)(l, o.alloc, null_mut()), S_OK);
        let set = vfn::<FnSetPso>(l, 25);
        set(l, zero); // no bias live: nothing to reset
        set(l, biased);
        set(l, none); // a packet PSO keeps what is set
        set(l, zero); // ends the bias
        set(l, zero); // already ended
        assert_eq!(
            recorded(l),
            vec![
                RecordedCmd::SetPipelineState(zero as usize),
                RecordedCmd::SetPipelineState(biased as usize),
                RecordedCmd::SetDepthBias { constant: -100.0, clamp: -0.25, slope: 1.5 },
                RecordedCmd::SetPipelineState(none as usize),
                RecordedCmd::SetPipelineState(zero as usize),
                RecordedCmd::SetDepthBias { constant: 0.0, clamp: 0.0, slope: 0.0 },
                RecordedCmd::SetPipelineState(zero as usize),
            ]
        );
        for p in [biased, zero, none] {
            release(p);
        }
        o.release_all();
    }
    let tel = rt.telemetry_snapshot().call_counts;
    assert_eq!(tel["ID3D12GraphicsCommandList::OMSetDepthBounds"], 2);
    assert_eq!(tel["ID3D12GraphicsCommandList::OMSetDepthBoundsX"], 3);
    assert!(rt.unimplemented_slot_hits().is_empty());
}

// ---------------------------------------------------------------------------------------------
// Target 1: direct DispatchMesh (frontend part; the draw itself is in the live test)
// ---------------------------------------------------------------------------------------------

/// Slot 129 has a handler: with no PSO, or a PSO that is not an NGG program, the call is
/// counted and skipped by name (never a silent `S_OK` fallback).
#[test]
fn dispatch_mesh_without_a_mesh_pso_is_skipped_by_name() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let l = o.list;
        vfn::<FnDispatchMesh>(l, 129)(l, 1, 1, 1);
        let plain = rt.new_pso_proxy(o.dev, PsoState::new("Graphics", Vec::new(), 0).with_native(Some(NativeProgram::new(vec![0; 4], vec![0; 4], GraphicsState::default()))));
        vfn::<FnSetPso>(l, 25)(l, plain);
        vfn::<FnDispatchMesh>(l, 129)(l, 2, 1, 1);
        assert!(!recorded(l).iter().any(|c| matches!(c, RecordedCmd::DrawMeshTasks { .. })));
        release(plain);
        o.release_all();
    }
    let tel = rt.telemetry_snapshot().call_counts;
    assert_eq!(tel["ID3D12GraphicsCommandList::DispatchMesh"], 2);
    // Without a Vulkan device in this process the mesh stage is off; with one (another test's)
    // the two calls are skipped for their own reasons.
    let off = tel.get("ID3D12GraphicsCommandList::DispatchMesh(skipped:off)").copied().unwrap_or(0);
    let no_pso = tel.get("ID3D12GraphicsCommandList::DispatchMesh(skipped:no-pso)").copied().unwrap_or(0);
    let no_ngg = tel.get("ID3D12GraphicsCommandList::DispatchMesh(skipped:no-ngg-program)").copied().unwrap_or(0);
    assert_eq!(off + no_pso + no_ngg, 2, "{tel:?}");
    assert!(no_pso <= 1 && no_ngg <= 1);
    assert!(rt.unimplemented_slot_hits().is_empty(), "slot 129 is implemented");
    assert_eq!(crate::cmd::MeshSkip::NoPso.name(false), "ExecuteIndirect(skipped:DISPATCH_MESH-no-pso)", "the indirect path keeps its telemetry names");
}

// ---------------------------------------------------------------------------------------------
// Target 4: XGTextureAddressComputer::CopyFromSubresource
// ---------------------------------------------------------------------------------------------

fn tex_desc(dimension: u32, w: u64, h: u32, d: u16, mips: u16, format: u32, layout: u32) -> ResourceDesc {
    ResourceDesc { dimension, width: w, height: h, depth_or_array_size: d, mip_levels: mips, format, sample_desc: SampleDesc { count: 1, quality: 0 }, layout, ..Default::default() }
}

/// Linear layout through the COM vtable: what `CopyIntoSubresource` stores,
/// `CopyFromSubresource` returns, for a mip of an array slice and with a padded row pitch.
#[test]
fn xg_copy_from_subresource_returns_what_copy_into_stored() {
    let desc = tex_desc(RESOURCE_DIMENSION_TEXTURE2D, 16, 8, 3, 2, 28, 0);
    let mut xg = null_mut();
    unsafe {
        assert_eq!(crate::exports::xg_create_texture_computer(&desc as *const _ as _, &mut xg), S_OK);
        let size = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(xg, 3)(xg) as usize;
        let mut resource = vec![0xEEu8; size];
        // Subresource 5 = mip 1 of slice 2 (8 x 4 texels, 4 bytes each), source rows 40 bytes apart.
        let (w, h, src_pitch) = (8usize * 4, 4usize, 40usize);
        let mut src = vec![0u8; src_pitch * h];
        for y in 0..h {
            for x in 0..w {
                src[y * src_pitch + x] = (1 + y * 37 + x * 3) as u8;
            }
        }
        assert_eq!(vfn::<FnXgCopyInto>(xg, 8)(xg, resource.as_mut_ptr(), 0, 5, src.as_ptr(), src_pitch as u32, 0), S_OK);
        // Read back tight (pitch 0) and with a 48-byte pitch; bytes between rows stay untouched.
        let mut tight = vec![0x55u8; w * h];
        assert_eq!(vfn::<FnXgCopyFrom>(xg, 9)(xg, tight.as_mut_ptr(), 0, 5, 0, resource.as_ptr(), 0, 0), S_OK);
        let mut padded = vec![0x55u8; 48 * h];
        assert_eq!(vfn::<FnXgCopyFrom>(xg, 9)(xg, padded.as_mut_ptr(), 0, 5, 0, resource.as_ptr(), 48, 0), S_OK);
        for y in 0..h {
            assert_eq!(&tight[y * w..(y + 1) * w], &src[y * src_pitch..y * src_pitch + w], "row {y}");
            assert_eq!(&padded[y * 48..y * 48 + w], &src[y * src_pitch..y * src_pitch + w], "padded row {y}");
            assert!(padded[y * 48 + w..(y + 1) * 48].iter().all(|&b| b == 0x55), "row padding untouched");
        }
        // Another subresource of the same resource was never written: it reads the fill.
        let mut other = vec![0u8; 16 * 4 * 8];
        assert_eq!(vfn::<FnXgCopyFrom>(xg, 9)(xg, other.as_mut_ptr(), 0, 0, 0, resource.as_ptr(), 0, 0), S_OK);
        assert!(other.iter().all(|&b| b == 0xEE));
        // A subresource past the resource, a null source and a fourth argument other than 0
        // all fail and write nothing.
        let mut untouched = vec![0x11u8; 64];
        let from = vfn::<FnXgCopyFrom>(xg, 9);
        assert_eq!(from(xg, untouched.as_mut_ptr(), 0, 99, 0, resource.as_ptr(), 0, 0), E_FAIL);
        assert_eq!(from(xg, untouched.as_mut_ptr(), 0, 0, 0, std::ptr::null(), 0, 0), E_FAIL);
        assert_eq!(from(xg, untouched.as_mut_ptr(), 0, 5, 1, resource.as_ptr(), 0, 0), E_FAIL);
        assert!(untouched.iter().all(|&b| b == 0x11));
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(xg, 1)(xg), 0);
    }
}

/// GFX10 swizzled 2D array (`0x10A`): `CopyFromSubresource` detiles with the plan the
/// sampled-texture reader uses, so both see the same texels.
#[test]
fn xg_subresource_rows_detile_swizzled_2d_like_the_texture_reader() {
    use crate::gfx10_tiling as g;
    use crate::texsrc::{SrvView, UploadPlan, plan_texture};
    let desc = tex_desc(RESOURCE_DIMENSION_TEXTURE2D, 512, 512, 2, 2, 28, 0x10A);
    let whole = plan_texture(&desc, Some(SrvView::whole(&desc)), u64::MAX, true).expect("plan");
    let UploadPlan::Tiled { eq, subs } = &whole.plan else { panic!("not tiled") };
    let mut raw = vec![0u8; whole.plan.span() as usize];
    // Tile a distinct pattern into every subresource (plan order: mip-major, then slice).
    let mut expect = Vec::new();
    for (i, s) in subs.iter().enumerate() {
        let n = (s.place.w * s.place.h * eq.bpe()) as usize;
        let rows: Vec<u8> = (0..n).map(|k| (k as u32).wrapping_mul(2654435761).wrapping_add(i as u32 * 97).to_le_bytes()[1]).collect();
        g::tile_mip(&rows, eq, &s.place, &mut raw[s.offset as usize..]).expect("tile");
        expect.push(rows);
    }
    let read = |off: u64, len: u64| raw.get(off as usize..(off + len) as usize).map(<[u8]>::to_vec);
    // Subresource index = mip + slice * mips; plan index = mip * slices + slice.
    for (mip, slice) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
        let got = crate::services::xg_subresource_rows(&desc, mip + slice * 2, &read).expect("rows");
        let want = &expect[(mip * 2 + slice) as usize];
        assert_eq!(got.source, "gfx10-swizzled");
        assert_eq!((got.row_bytes, got.rows, got.depth), ((512usize >> mip) * 4, 512usize >> mip, 1));
        assert!(got.data == *want, "mip {mip} slice {slice} differs");
    }
    // The reader's own packing of the whole resource is the same bytes in plan order.
    assert!(whole.plan.pack(&raw).unwrap() == expect.concat());
    assert_eq!(crate::services::xg_subresource_rows(&desc, 4, &read).unwrap_err(), "subresource-out-of-range");
    // A source that cannot be read is an error, not zeros.
    assert_eq!(crate::services::xg_subresource_rows(&desc, 0, &|_, _| None).unwrap_err(), "source-unreadable");
    // An unknown tiled layout is refused.
    let odd = ResourceDesc { layout: 0x10B, ..desc };
    assert_eq!(crate::services::xg_subresource_rows(&odd, 0, &read).unwrap_err(), "layout-unsupported");
    let buffer = tex_desc(RESOURCE_DIMENSION_BUFFER, 4096, 1, 1, 1, 0, 0);
    assert_eq!(crate::services::xg_subresource_rows(&buffer, 0, &read).unwrap_err(), "not-a-texture");
}

/// `0x105` 3D texture (the colour-table shape, 17^3 of 8-byte texels): mip 0 comes back in
/// `x`, `y`, `z` order; `xg_store_rows` then lays it out at the caller's pitches.
#[test]
fn xg_subresource_rows_detile_swizzled_3d_and_store_with_pitches() {
    let desc = tex_desc(RESOURCE_DIMENSION_TEXTURE3D, 17, 17, 17, 1, 10, 0x105);
    let mut raw = vec![0u8; 27 * 4096];
    for z in 0..17usize {
        for y in 0..17usize {
            for x in 0..17usize {
                let o = crate::volsrc::swizzled_4k_offset(&desc, 8, x, y, z).unwrap();
                raw[o..o + 8].copy_from_slice(&[x as u8, 0xA0, y as u8, 0xB0, z as u8, 0xC0, 1, 0]);
            }
        }
    }
    let read = |off: u64, len: u64| raw.get(off as usize..(off + len) as usize).map(<[u8]>::to_vec);
    let rows = crate::services::xg_subresource_rows(&desc, 0, &read).expect("rows");
    assert_eq!((rows.source, rows.row_bytes, rows.rows, rows.depth), ("gfx10-swizzled-3d", 17 * 8, 17, 17));
    let texel = |x: usize, y: usize, z: usize| &rows.data[((z * 17 + y) * 17 + x) * 8..][..8];
    assert_eq!(texel(0, 0, 0), [0, 0xA0, 0, 0xB0, 0, 0xC0, 1, 0]);
    assert_eq!(texel(16, 3, 9), [16, 0xA0, 3, 0xB0, 9, 0xC0, 1, 0]);
    assert_eq!(crate::services::xg_subresource_rows(&desc, 1, &read).unwrap_err(), "subresource-out-of-range");

    // Row pitch 160 (136 used), slice pitch 4096 (17 rows = 2720 used).
    let mut dst = vec![0x33u8; 4096 * 17];
    let wrote = crate::services::xg_store_rows(&rows, 160, 4096, &mut |off, b| {
        dst[off as usize..off as usize + b.len()].copy_from_slice(b);
        true
    });
    assert_eq!(wrote, Some(17 * 17 * 136));
    assert_eq!(&dst[9 * 4096 + 3 * 160 + 16 * 8..][..8], texel(16, 3, 9));
    assert!(dst[136..160].iter().all(|&b| b == 0x33) && dst[17 * 160..4096].iter().all(|&b| b == 0x33));
    // A destination that refuses a write reports failure.
    assert_eq!(crate::services::xg_store_rows(&rows, 0, 0, &mut |_, _| false), None);
}

/// The argument shape measured in run d1: destination in `rdx`, a zero fourth argument, the
/// source in the second stack slot, then the pitches. 32-bit slots carry undefined upper halves.
#[test]
fn copy_from_arguments_follow_the_measured_call_shape() {
    use crate::services::{CopyFromArgs, decode_copy_from};
    let junk = 0x0000_024e_0000_0000u64;
    let raw = [0x24e_0f91_d130, junk, junk | 3, junk, 0x24e_1cc8_7000, junk | 0x100, junk | 0x2000];
    assert_eq!(
        decode_copy_from(&raw),
        Ok(CopyFromArgs { linear: 0x24e_0f91_d130, tiled: 0x24e_1cc8_7000, plane: 0, subresource: 3, row_pitch: 0x100, slice_pitch: 0x2000 })
    );
    assert_eq!(decode_copy_from(&[0x24e_0f91_d130, 0, 0, 1, 0x24e_1cc8_7000, 0x100, 0]), Err("unknown-fourth-argument"));
    assert_eq!(decode_copy_from(&[0x24e_0f91_d130, 0, 0, 0, 0, 0x100, 0]), Err("bad-pointer"));
    assert_eq!(decode_copy_from(&[0x800, 0, 0, 0, 0x24e_1cc8_7000, 0x100, 0]), Err("bad-pointer"));
}

/// A `0x105` 3D texture filled through `CopyIntoSubresource` is stored swizzled (the layout the
/// sampled-volume reader detiles) and `CopyFromSubresource` returns the caller's texels.
#[test]
fn xg_copy_into_stores_swizzled_volumes_and_copy_from_reads_them_back() {
    let desc = tex_desc(RESOURCE_DIMENSION_TEXTURE3D, 32, 32, 32, 1, 28, 0x105);
    let mut xg = null_mut();
    unsafe {
        assert_eq!(crate::exports::xg_create_texture_computer(&desc as *const _ as _, &mut xg), S_OK);
        // 32^3 texels of 4 bytes: 16 x 8 x 8 texels per 4 KiB block, 2 x 4 x 4 blocks.
        let mut resource = vec![0xEEu8; 32 * 4096];
        let (row_pitch, slice_pitch) = (32usize * 4 + 16, (32usize * 4 + 16) * 32 + 64);
        let mut src = vec![0u8; slice_pitch * 32];
        for z in 0..32usize {
            for y in 0..32usize {
                for x in 0..32usize {
                    src[z * slice_pitch + y * row_pitch + x * 4..][..4].copy_from_slice(&[x as u8, y as u8, z as u8, 0xFF]);
                }
            }
        }
        assert_eq!(vfn::<FnXgCopyInto>(xg, 8)(xg, resource.as_mut_ptr(), 0, 0, src.as_ptr(), row_pitch as u32, slice_pitch as u32), S_OK);
        for (x, y, z) in [(0usize, 0usize, 0usize), (1, 0, 0), (0, 1, 0), (0, 0, 1), (17, 5, 30), (31, 31, 31)] {
            let o = crate::volsrc::swizzled_4k_offset(&desc, 4, x, y, z).unwrap();
            assert_eq!(&resource[o..o + 4], [x as u8, y as u8, z as u8, 0xFF], "texel ({x}, {y}, {z}) at its swizzled offset");
        }
        assert!(!resource.contains(&0xEE), "every texel of the 32 blocks was stored");
        // The volume reader and CopyFromSubresource both return the linear texels.
        let linear = crate::volsrc::volume_linear(&resource, &desc).expect("detile");
        assert_eq!(&linear[((30 * 32 + 5) * 32 + 17) * 4..][..4], [17, 5, 30, 0xFF]);
        let mut back = vec![0u8; 32 * 32 * 32 * 4];
        assert_eq!(vfn::<FnXgCopyFrom>(xg, 9)(xg, back.as_mut_ptr(), 0, 0, 0, resource.as_ptr(), 0, 0), S_OK);
        assert!(back == linear);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(xg, 1)(xg), 0);
    }
}

// ---------------------------------------------------------------------------------------------
// Live RX 7800 XT: direct DispatchMesh, depth bounds and depth bias (VVL + SyncVal 0 / 0)
// ---------------------------------------------------------------------------------------------

/// Three phases on one device, each read back from its target:
///
/// 1. `DispatchMesh(1, 1, 1)` called through command-list slot 129 on an NGG PSO: the recorded
///    stream replayed by the presenter covers the target (`vkCmdDrawMeshTasksEXT`).
/// 2. Depth bounds: the depth buffer holds 0.25. Bounds `0.5..1` reject every pixel, bounds
///    `0..0.3` and the default range draw, and a pipeline without the test ignores the bounds.
/// 3. Depth bias: a second triangle at the same depth under `LESS` is rejected with bias 0 and
///    drawn with a negative bias.
#[cfg(windows)]
#[test]
fn vulkan_live_direct_dispatch_mesh_depth_bounds_and_depth_bias() {
    use crate::present_tests::win32::*;
    use hamlet_vk::{RecordedFrame, RenderTargetDesc, VkConfig, VkContext, VkPresenter};

    let class = wide("HamletP3m12Test");
    let title = wide("Hamlet p3m12 test");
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

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-P3M12".into(), enable_presentation: true, enable_validation: true, enable_sync_validation: true, ..Default::default() })
        .expect("Vulkan context");
    assert!(vk.caps.has_mesh_shader, "VK_EXT_mesh_shader must be usable on this GPU");
    assert!(hamlet_vk::pipeline::DEPTH_BOUNDS.load(std::sync::atomic::Ordering::Relaxed), "depthBounds must be enabled on this GPU");
    let validation = std::sync::Arc::clone(&vk.validation);
    let gs = bytes(&kernel_ngg_triangle(NggTriangle { params: 1, clip: true }));
    let ps = bytes(&kernel_flat_param_ps());
    let (ms, fs) = gpu::compile_native_mesh_at(&gs, &ps, gpu::NGG_DEFAULT_RSRC, None, None).expect("compile NGG program");

    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");
    presenter.set_pipeline_compile_mode(hamlet_vk::PipelineCompileMode::Sync);
    let color = |key: u64| RenderTargetDesc { key, width: 64, height: 64, dxgi_format: 28, srv_index: 0, is_depth: false, ..Default::default() };
    let (target_a, target_b, target_c) = (color(0x12a0), color(0x12b0), color(0x12c0));
    let depth = RenderTargetDesc { key: 0x12d0, dxgi_format: 40, is_depth: true, ..target_a };
    for t in [&target_a, &target_b, &target_c, &depth] {
        presenter.register_target(&vk, t).expect("target");
    }
    let view = [
        RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 64.0, h: 64.0, min_depth: 0.0, max_depth: 1.0 },
        RecordedCmd::SetScissor { left: 0, top: 0, right: 64, bottom: 64 },
    ];
    let black = [0.0f32, 0.0, 0.0, 1.0].map(f32::to_bits);
    let red = |v: f32| {
        let mut sgprs = [0u32; 16];
        sgprs[0] = v.to_bits();
        RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 }
    };
    let mut index = 0u64;
    let mut run = |presenter: &mut VkPresenter, cmds: &[RecordedCmd], key: u64| -> Vec<u8> {
        for _ in 0..2 {
            presenter.present_frame(&vk, &RecordedFrame { index, cmds: cmds.to_vec() }).expect("present_frame");
            index += 1;
            pump();
        }
        let (w, h, px) = presenter.read_back_target(&vk, key).expect("readback");
        assert_eq!((w, h), (64, 64));
        px
    };
    // The triangle's colour is (s16, 0.5, 0, s16): green 0.5 marks a drawn pixel.
    let drawn = |px: &[u8]| px.chunks_exact(4).filter(|p| (100..160).contains(&p[1])).count();

    // ---- phase 1: DispatchMesh through the COM vtable -------------------------------------
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let base = GraphicsState { blend: BlendState::OPAQUE, cull_mode: 1, ..Default::default() };
    let o = unsafe { Objects::new(&rt) };
    let (pso, stream) = unsafe {
        let native = NativeProgram::new_mesh(gs.clone(), ps.clone(), base, gpu::NGG_DEFAULT_RSRC);
        let pso = rt.new_pso_proxy(o.dev, PsoState::new("DeserializedGraphicsX", Vec::new(), 0).with_native(Some(native)));
        vfn::<FnSetPso>(o.list, 25)(o.list, pso);
        vfn::<FnDispatchMesh>(o.list, 129)(o.list, 1, 1, 1);
        let stream = recorded(o.list);
        (pso as usize, stream)
    };
    assert!(
        matches!(stream.as_slice(), [RecordedCmd::SetPipelineState(p), RecordedCmd::SetGraphicsUserSgprs { .. }, RecordedCmd::DrawMeshTasks { x: 1, y: 1, z: 1 }] if *p == pso),
        "{stream:?}"
    );
    let tel = rt.telemetry_snapshot().call_counts;
    assert_eq!(tel["ID3D12GraphicsCommandList::DispatchMesh(recorded)"], 1, "{tel:?}");
    presenter.pipeline_cache_mut().insert_mesh_with_state(pso, ms.clone(), fs.clone(), base, crate::gpu::NGG_MESH);
    let mut cmds = vec![RecordedCmd::SetRenderTargets { colors: vec![target_a], depth: None }, RecordedCmd::ClearTarget { target: target_a, rgba_bits: black, rects: Vec::new() }];
    cmds.extend_from_slice(&view);
    cmds.extend(stream);
    let px = run(&mut presenter, &cmds, target_a.key);
    assert_eq!(drawn(&px), 4096, "the direct mesh draw covers the target");
    // Zero groups draw nothing; counts past the device limits are skipped, not sent.
    for groups in [[0u32, 1, 1], [0x10_0000, 0x10_0000, 0x10_0000]] {
        let n = cmds.len();
        cmds[n - 1] = RecordedCmd::DrawMeshTasks { x: groups[0], y: groups[1], z: groups[2] };
        assert_eq!(drawn(&run(&mut presenter, &cmds, target_a.key)), 0, "groups {groups:?}");
    }

    // ---- phase 2: depth bounds -------------------------------------------------------------
    const PSO_BOUNDS: usize = 0x5012_b001;
    const PSO_PLAIN: usize = 0x5012_b002;
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO_BOUNDS, ms.clone(), fs.clone(), GraphicsState { depth_bounds: true, ..base }, crate::gpu::NGG_MESH);
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO_PLAIN, ms.clone(), fs.clone(), base, crate::gpu::NGG_MESH);
    let bounds_frame = |pso: usize, bounds: Option<(f32, f32)>| {
        let mut c = vec![
            RecordedCmd::ClearTarget { target: target_b, rgba_bits: black, rects: Vec::new() },
            RecordedCmd::ClearDepthStencil { target: depth, flags: 1, depth: 0.25, stencil: 0, rects: Vec::new() },
            RecordedCmd::SetRenderTargets { colors: vec![target_b], depth: Some(depth) },
            RecordedCmd::SetPipelineState(pso),
        ];
        c.extend_from_slice(&view);
        c.push(red(1.0));
        if let Some((min, max)) = bounds {
            c.push(RecordedCmd::SetDepthBounds { min, max });
        }
        c.push(RecordedCmd::DrawMeshTasks { x: 1, y: 1, z: 1 });
        c.push(RecordedCmd::SetRenderTargets { colors: vec![], depth: None });
        c
    };
    assert_eq!(drawn(&run(&mut presenter, &bounds_frame(PSO_BOUNDS, Some((0.5, 1.0))), target_b.key)), 0, "depth 0.25 is outside 0.5..1: every pixel rejected");
    assert_eq!(drawn(&run(&mut presenter, &bounds_frame(PSO_BOUNDS, Some((0.0, 0.3))), target_b.key)), 4096, "depth 0.25 is inside 0..0.3");
    assert_eq!(drawn(&run(&mut presenter, &bounds_frame(PSO_BOUNDS, None), target_b.key)), 4096, "bounds default to the whole range");
    assert_eq!(drawn(&run(&mut presenter, &bounds_frame(PSO_PLAIN, Some((0.5, 1.0))), target_b.key)), 4096, "a pipeline without the test ignores the bounds");

    // ---- phase 3: depth bias ---------------------------------------------------------------
    const PSO_FILL: usize = 0x5012_c001;
    const PSO_LESS: usize = 0x5012_c002;
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO_FILL, ms.clone(), fs.clone(), GraphicsState { depth_enable: true, depth_write: true, depth_func: 8, ..base }, crate::gpu::NGG_MESH);
    presenter.pipeline_cache_mut().insert_mesh_with_state(PSO_LESS, ms, fs, GraphicsState { depth_enable: true, depth_write: false, depth_func: 2, depth_bias: true, ..base }, crate::gpu::NGG_MESH);
    let bias_frame = |constant: f32, clamp: f32| {
        let mut c = vec![
            RecordedCmd::ClearTarget { target: target_c, rgba_bits: black, rects: Vec::new() },
            RecordedCmd::ClearDepthStencil { target: depth, flags: 1, depth: 1.0, stencil: 0, rects: Vec::new() },
            RecordedCmd::SetRenderTargets { colors: vec![target_c], depth: Some(depth) },
        ];
        c.extend_from_slice(&view);
        // The triangle at depth 0.5, red 1.0, writing depth.
        c.extend([RecordedCmd::SetPipelineState(PSO_FILL), red(1.0), RecordedCmd::DrawMeshTasks { x: 1, y: 1, z: 1 }]);
        // The same triangle again, red 0.25, under LESS with the bias.
        c.extend([RecordedCmd::SetPipelineState(PSO_LESS), RecordedCmd::SetDepthBias { constant, clamp, slope: 0.0 }, red(0.25), RecordedCmd::DrawMeshTasks { x: 1, y: 1, z: 1 }]);
        c.push(RecordedCmd::SetRenderTargets { colors: vec![], depth: None });
        c
    };
    let reds = |px: &[u8]| (px.chunks_exact(4).filter(|p| p[0] > 240).count(), px.chunks_exact(4).filter(|p| (60..70).contains(&p[0])).count());
    assert_eq!(reds(&run(&mut presenter, &bias_frame(0.0, 0.0), target_c.key)), (4096, 0), "equal depth fails LESS without a bias");
    assert_eq!(reds(&run(&mut presenter, &bias_frame(-1000.0, 0.0), target_c.key)), (0, 4096), "a negative bias passes LESS");
    assert_eq!(reds(&run(&mut presenter, &bias_frame(1000.0, 0.0), target_c.key)), (4096, 0), "a positive bias still fails");
    // `depthBiasClamp`: the triangle (depth 0.5) against a depth buffer of 0.4 under LESS. One
    // bias unit of a D32_FLOAT primitive at 0.5 is 2^-24, so -3,355,443 units move it to 0.3
    // (drawn); clamped to -0.05 it stays at 0.45 (rejected).
    let clamp_frame = |clamp: f32| {
        let mut c = vec![
            RecordedCmd::ClearTarget { target: target_c, rgba_bits: black, rects: Vec::new() },
            RecordedCmd::ClearDepthStencil { target: depth, flags: 1, depth: 0.4, stencil: 0, rects: Vec::new() },
            RecordedCmd::SetRenderTargets { colors: vec![target_c], depth: Some(depth) },
        ];
        c.extend_from_slice(&view);
        c.extend([RecordedCmd::SetPipelineState(PSO_LESS), RecordedCmd::SetDepthBias { constant: -3_355_443.0, clamp, slope: 0.0 }, red(0.25), RecordedCmd::DrawMeshTasks { x: 1, y: 1, z: 1 }]);
        c.push(RecordedCmd::SetRenderTargets { colors: vec![], depth: None });
        c
    };
    assert_eq!(drawn(&run(&mut presenter, &clamp_frame(0.0), target_c.key)), 4096, "0.3 passes LESS against 0.4");
    assert_eq!(drawn(&run(&mut presenter, &clamp_frame(-0.05), target_c.key)), 0, "the clamp keeps the depth at 0.45");

    // Stats of a frame slot are read when the slot is reused: cycle both slots once more.
    run(&mut presenter, &bias_frame(-1000.0, 0.0), target_c.key);
    let stats = presenter.stats();
    eprintln!("presenter stats: mesh_draws={} direct={} skipped={:?} empty={} depth_bias={} depth_bounds={:?}", stats.mesh_draws, stats.mesh_direct_draws, stats.mesh_skipped, stats.empty_draws, stats.depth_bias_binds, stats.depth_bounds_binds);
    assert_eq!(stats.mesh_direct_draws, stats.mesh_draws, "every mesh draw of this test is a direct one");
    assert!(stats.mesh_direct_draws >= 2 + 4 * 2 + 4 * 4, "{stats:?}");
    assert_eq!(stats.mesh_skipped, [0, 2, 0], "only the over-limit group counts were skipped");
    assert!(stats.empty_draws >= 2);
    assert!(stats.depth_bounds_binds[0] >= 6 && stats.depth_bounds_binds[1] >= 4, "{:?}", stats.depth_bounds_binds);
    assert!(stats.depth_bias_binds >= 6, "{}", stats.depth_bias_binds);

    drop(presenter);
    drop(vk);
    unsafe {
        release(pso as *mut c_void);
        o.release_all();
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}
