//! Milestone 5 track 1 tests: ABI push constants, viewport/scissor mapping, bindless set 1,
//! host-memory BDA import, and a live compiled-pipeline draw with VVL + sync validation.

use crate::frame::{ABI_PUSH_CONSTANT_BYTES, AbiPushConstants, RecordedCmd, RecordedFrame};
use crate::host_mem::aligned_window;
use crate::spirv::Module;
use crate::spirv::tests::spirv_val;
use crate::swapchain::{ViewportLimits, compiled_scissor, compiled_viewport, frame_reference_size, viewport_scale, vk_topology};
use crate::textures::{dxgi_texel_format, pack_rows};
use ash::vk;
use std::mem::offset_of;

// ---------------------------------------------------------------- SPIR-V constants

const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_U_CONVERT: u16 = 113;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_I_ADD: u16 = 128;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const ADDRESSING_LOGICAL: u32 = 0;
const ADDRESSING_PSB64: u32 = 5348;
const MEMORY_GLSL450: u32 = 1;
const MODEL_VERTEX: u32 = 0;
const MODEL_FRAGMENT: u32 = 4;
const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PSB: u32 = 5349;
const MEM_ALIGNED: u32 = 0x2;

/// Types, constants and the [`AbiPushConstants`] block shared by both test shaders.
struct Common {
    t_void: u32,
    t_fn: u32,
    t_f32: u32,
    t_u32: u32,
    t_u64: u32,
    t_v2: u32,
    t_v4: u32,
    p_pc_u32: u32,
    var_pc: u32,
    c: [u32; 4],
    c8: u32,
    c32: u32,
}

fn common(m: &mut Module) -> Common {
    let t_void = m.id();
    let t_fn = m.id();
    let t_f32 = m.id();
    let t_u32 = m.id();
    let t_u64 = m.id();
    let t_v2 = m.id();
    let t_v4 = m.id();
    let t_sgprs = m.id();
    let t_pc = m.id();
    let p_pc = m.id();
    let var_pc = m.id();
    let p_pc_u32 = m.id();
    let c = [m.id(), m.id(), m.id(), m.id()];
    let c8 = m.id();
    let c16 = m.id();
    let c32 = m.id();

    m.global(OP_TYPE_VOID, &[t_void]);
    m.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    m.global(OP_TYPE_FLOAT, &[t_f32, 32]);
    m.global(OP_TYPE_INT, &[t_u32, 32, 0]);
    m.global(OP_TYPE_INT, &[t_u64, 64, 0]);
    m.global(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    m.global(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    for (i, id) in c.iter().enumerate() {
        m.global(OP_CONSTANT, &[t_u32, *id, i as u32]);
    }
    m.global(OP_CONSTANT, &[t_u32, c8, 8]);
    m.global(OP_CONSTANT, &[t_u32, c16, 16]);
    m.global(OP_CONSTANT, &[t_u32, c32, 32]);
    m.global(OP_TYPE_ARRAY, &[t_sgprs, t_u32, c16]);
    m.ann(OP_DECORATE, &[t_sgprs, DEC_ARRAY_STRIDE, 4]);
    // { u64 page_table_bda, diag_bda, arg0_va, arg1_va; u32 param0, param1, shader_id, flags; u32 user_sgprs[16] }
    m.global(OP_TYPE_STRUCT, &[t_pc, t_u64, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32, t_sgprs]);
    m.ann(OP_DECORATE, &[t_pc, DEC_BLOCK]);
    for (i, off) in [0u32, 8, 16, 24, 32, 36, 40, 44, 48].into_iter().enumerate() {
        m.ann(OP_MEMBER_DECORATE, &[t_pc, i as u32, DEC_OFFSET, off]);
    }
    m.global(OP_TYPE_POINTER, &[p_pc, SC_PUSH_CONSTANT, t_pc]);
    m.global(OP_VARIABLE, &[p_pc, var_pc, SC_PUSH_CONSTANT]);
    m.global(OP_TYPE_POINTER, &[p_pc_u32, SC_PUSH_CONSTANT, t_u32]);
    Common { t_void, t_fn, t_f32, t_u32, t_u64, t_v2, t_v4, p_pc_u32, var_pc, c, c8, c32 }
}

/// Load `user_sgprs[i]` from the push constants.
fn load_sgpr(m: &mut Module, k: &Common, i: usize) -> u32 {
    let ptr = m.id();
    m.code(OP_ACCESS_CHAIN, &[k.p_pc_u32, ptr, k.var_pc, k.c8, k.c[i]]);
    let v = m.id();
    m.code(OP_LOAD, &[k.t_u32, v, ptr]);
    v
}

/// VS: vertex `i` = two `vec4`s at `BDA(user_sgprs[0..2]) + 32 * i`:
/// `(pos.x, pos.y, u, v)` and `rgba`. Outputs `Position`, uv (loc 0), colour (loc 1).
fn abi_vertex_shader() -> Vec<u32> {
    let mut m = Module::new();
    let main = m.id();
    m.pre(OP_CAPABILITY, &[CAP_SHADER]);
    m.pre(OP_CAPABILITY, &[CAP_INT64]);
    m.pre(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    m.pre(OP_MEMORY_MODEL, &[ADDRESSING_PSB64, MEMORY_GLSL450]);
    let k = common(&mut m);
    let t_rta = m.id();
    let t_vb = m.id();
    let p_vb = m.id();
    let p_psb_v4 = m.id();
    let p_in_u32 = m.id();
    let p_out_v4 = m.id();
    let p_out_v2 = m.id();
    let v_vid = m.id();
    let v_pos = m.id();
    let v_uv = m.id();
    let v_col = m.id();
    let f0 = m.id();
    let f1 = m.id();
    m.entry_point(MODEL_VERTEX, main, &[k.var_pc, v_vid, v_pos, v_uv, v_col]);

    m.ann(OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, 16]);
    m.ann(OP_DECORATE, &[t_vb, DEC_BLOCK]);
    m.ann(OP_MEMBER_DECORATE, &[t_vb, 0, DEC_OFFSET, 0]);
    m.ann(OP_MEMBER_DECORATE, &[t_vb, 0, DEC_NON_WRITABLE]);
    m.ann(OP_DECORATE, &[v_vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    m.ann(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    m.ann(OP_DECORATE, &[v_uv, DEC_LOCATION, 0]);
    m.ann(OP_DECORATE, &[v_col, DEC_LOCATION, 1]);

    m.global(OP_TYPE_RUNTIME_ARRAY, &[t_rta, k.t_v4]);
    m.global(OP_TYPE_STRUCT, &[t_vb, t_rta]);
    m.global(OP_TYPE_POINTER, &[p_vb, SC_PSB, t_vb]);
    m.global(OP_TYPE_POINTER, &[p_psb_v4, SC_PSB, k.t_v4]);
    m.global(OP_TYPE_POINTER, &[p_in_u32, SC_INPUT, k.t_u32]);
    m.global(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, k.t_v4]);
    m.global(OP_TYPE_POINTER, &[p_out_v2, SC_OUTPUT, k.t_v2]);
    m.global(OP_VARIABLE, &[p_in_u32, v_vid, SC_INPUT]);
    m.global(OP_VARIABLE, &[p_out_v4, v_pos, SC_OUTPUT]);
    m.global(OP_VARIABLE, &[p_out_v2, v_uv, SC_OUTPUT]);
    m.global(OP_VARIABLE, &[p_out_v4, v_col, SC_OUTPUT]);
    m.global(OP_CONSTANT, &[k.t_f32, f0, 0.0f32.to_bits()]);
    m.global(OP_CONSTANT, &[k.t_f32, f1, 1.0f32.to_bits()]);

    let label = m.id();
    m.code(OP_FUNCTION, &[k.t_void, main, 0, k.t_fn]);
    m.code(OP_LABEL, &[label]);
    let vid = m.id();
    m.code(OP_LOAD, &[k.t_u32, vid, v_vid]);
    let lo = load_sgpr(&mut m, &k, 0);
    let hi = load_sgpr(&mut m, &k, 1);
    let lo64 = m.id();
    m.code(OP_U_CONVERT, &[k.t_u64, lo64, lo]);
    let hi64 = m.id();
    m.code(OP_U_CONVERT, &[k.t_u64, hi64, hi]);
    let hi_sh = m.id();
    m.code(OP_SHIFT_LEFT_LOGICAL, &[k.t_u64, hi_sh, hi64, k.c32]);
    let addr = m.id();
    m.code(OP_BITWISE_OR, &[k.t_u64, addr, lo64, hi_sh]);
    let vb = m.id();
    m.code(OP_CONVERT_U_TO_PTR, &[p_vb, vb, addr]);
    let i0 = m.id();
    m.code(OP_I_MUL, &[k.t_u32, i0, vid, k.c[2]]);
    let i1 = m.id();
    m.code(OP_I_ADD, &[k.t_u32, i1, i0, k.c[1]]);
    let fetch = |m: &mut Module, idx: u32| {
        let p = m.id();
        m.code(OP_ACCESS_CHAIN, &[p_psb_v4, p, vb, k.c[0], idx]);
        let v = m.id();
        m.code(OP_LOAD, &[k.t_v4, v, p, MEM_ALIGNED, 16]);
        v
    };
    let e0 = fetch(&mut m, i0);
    let e1 = fetch(&mut m, i1);
    let comp: Vec<u32> = (0..4)
        .map(|i| {
            let r = m.id();
            m.code(OP_COMPOSITE_EXTRACT, &[k.t_f32, r, e0, i]);
            r
        })
        .collect();
    let pos = m.id();
    m.code(OP_COMPOSITE_CONSTRUCT, &[k.t_v4, pos, comp[0], comp[1], f0, f1]);
    m.code(OP_STORE, &[v_pos, pos]);
    let uv = m.id();
    m.code(OP_COMPOSITE_CONSTRUCT, &[k.t_v2, uv, comp[2], comp[3]]);
    m.code(OP_STORE, &[v_uv, uv]);
    m.code(OP_STORE, &[v_col, e1]);
    m.code(OP_RETURN, &[]);
    m.code(OP_FUNCTION_END, &[]);
    m.finish()
}

/// PS: `texture(tex2d[user_sgprs[2]], samplers[user_sgprs[3]], uv) * colour`, with the
/// texture array at set 1 binding 1 and the sampler array at set 1 binding 16.
fn abi_fragment_shader() -> Vec<u32> {
    let mut m = Module::new();
    let main = m.id();
    m.pre(OP_CAPABILITY, &[CAP_SHADER]);
    m.pre(OP_CAPABILITY, &[CAP_INT64]);
    m.pre(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    m.pre(OP_CAPABILITY, &[CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING]);
    m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    let k = common(&mut m);
    let t_img = m.id();
    let t_rta_img = m.id();
    let p_rta_img = m.id();
    let p_img = m.id();
    let var_tex = m.id();
    let t_smp = m.id();
    let t_rta_smp = m.id();
    let p_rta_smp = m.id();
    let p_smp = m.id();
    let var_smp = m.id();
    let t_simg = m.id();
    let p_in_v2 = m.id();
    let p_in_v4 = m.id();
    let p_out_v4 = m.id();
    let v_uv = m.id();
    let v_col = m.id();
    let v_out = m.id();
    m.entry_point(MODEL_FRAGMENT, main, &[k.var_pc, var_tex, var_smp, v_uv, v_col, v_out]);
    m.pre(OP_EXECUTION_MODE, &[main, MODE_ORIGIN_UPPER_LEFT]);

    m.ann(OP_DECORATE, &[var_tex, DEC_DESCRIPTOR_SET, 1]);
    m.ann(OP_DECORATE, &[var_tex, DEC_BINDING, 1]);
    m.ann(OP_DECORATE, &[var_smp, DEC_DESCRIPTOR_SET, 1]);
    m.ann(OP_DECORATE, &[var_smp, DEC_BINDING, 16]);
    m.ann(OP_DECORATE, &[v_uv, DEC_LOCATION, 0]);
    m.ann(OP_DECORATE, &[v_col, DEC_LOCATION, 1]);
    m.ann(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);

    // OpTypeImage %f32 2D depth=0 arrayed=0 ms=0 sampled=1 Unknown
    m.global(OP_TYPE_IMAGE, &[t_img, k.t_f32, 1, 0, 0, 0, 1, 0]);
    m.global(OP_TYPE_RUNTIME_ARRAY, &[t_rta_img, t_img]);
    m.global(OP_TYPE_POINTER, &[p_rta_img, SC_UNIFORM_CONSTANT, t_rta_img]);
    m.global(OP_TYPE_POINTER, &[p_img, SC_UNIFORM_CONSTANT, t_img]);
    m.global(OP_VARIABLE, &[p_rta_img, var_tex, SC_UNIFORM_CONSTANT]);
    m.global(OP_TYPE_SAMPLER, &[t_smp]);
    m.global(OP_TYPE_RUNTIME_ARRAY, &[t_rta_smp, t_smp]);
    m.global(OP_TYPE_POINTER, &[p_rta_smp, SC_UNIFORM_CONSTANT, t_rta_smp]);
    m.global(OP_TYPE_POINTER, &[p_smp, SC_UNIFORM_CONSTANT, t_smp]);
    m.global(OP_VARIABLE, &[p_rta_smp, var_smp, SC_UNIFORM_CONSTANT]);
    m.global(OP_TYPE_SAMPLED_IMAGE, &[t_simg, t_img]);
    m.global(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, k.t_v2]);
    m.global(OP_TYPE_POINTER, &[p_in_v4, SC_INPUT, k.t_v4]);
    m.global(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, k.t_v4]);
    m.global(OP_VARIABLE, &[p_in_v2, v_uv, SC_INPUT]);
    m.global(OP_VARIABLE, &[p_in_v4, v_col, SC_INPUT]);
    m.global(OP_VARIABLE, &[p_out_v4, v_out, SC_OUTPUT]);

    let label = m.id();
    m.code(OP_FUNCTION, &[k.t_void, main, 0, k.t_fn]);
    m.code(OP_LABEL, &[label]);
    let ti = load_sgpr(&mut m, &k, 2);
    let si = load_sgpr(&mut m, &k, 3);
    let ip = m.id();
    m.code(OP_ACCESS_CHAIN, &[p_img, ip, var_tex, ti]);
    let img = m.id();
    m.code(OP_LOAD, &[t_img, img, ip]);
    let sp = m.id();
    m.code(OP_ACCESS_CHAIN, &[p_smp, sp, var_smp, si]);
    let smp = m.id();
    m.code(OP_LOAD, &[t_smp, smp, sp]);
    let simg = m.id();
    m.code(OP_SAMPLED_IMAGE, &[t_simg, simg, img, smp]);
    let uv = m.id();
    m.code(OP_LOAD, &[k.t_v2, uv, v_uv]);
    let texel = m.id();
    m.code(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[k.t_v4, texel, simg, uv]);
    let col = m.id();
    m.code(OP_LOAD, &[k.t_v4, col, v_col]);
    let out = m.id();
    m.code(OP_F_MUL, &[k.t_v4, out, texel, col]);
    m.code(OP_STORE, &[v_out, out]);
    m.code(OP_RETURN, &[]);
    m.code(OP_FUNCTION_END, &[]);
    m.finish()
}

// ---------------------------------------------------------------- pure tests

#[test]
fn abi_push_constants_layout_matches_hamlet_spv() {
    assert_eq!(size_of::<AbiPushConstants>(), 112);
    assert_eq!(ABI_PUSH_CONSTANT_BYTES, 112);
    assert_eq!(offset_of!(AbiPushConstants, page_table_bda), 0);
    assert_eq!(offset_of!(AbiPushConstants, diag_bda), 8);
    assert_eq!(offset_of!(AbiPushConstants, arg0_va), 16);
    assert_eq!(offset_of!(AbiPushConstants, arg1_va), 24);
    assert_eq!(offset_of!(AbiPushConstants, param0), 32);
    assert_eq!(offset_of!(AbiPushConstants, param1), 36);
    assert_eq!(offset_of!(AbiPushConstants, shader_id), 40);
    assert_eq!(offset_of!(AbiPushConstants, flags), 44);
    assert_eq!(offset_of!(AbiPushConstants, user_sgprs), 48);
    let mut pc = AbiPushConstants::default();
    pc.user_sgprs[15] = 0xA1B2_C3D4;
    assert_eq!(&pc.as_bytes()[108..112], &0xA1B2_C3D4u32.to_le_bytes());
}

#[test]
fn abi_test_shaders_are_valid_spirv_1_6() {
    let vs = abi_vertex_shader();
    let fs = abi_fragment_shader();
    for w in [&vs, &fs] {
        assert_eq!(w[0], 0x0723_0203);
        assert_eq!(w[1], 0x0001_0600);
    }
    spirv_val("abi-vs", &vs);
    spirv_val("abi-fs", &fs);
}

#[test]
fn viewport_is_flipped_and_scaled_to_the_swapchain() {
    let extent = vk::Extent2D { width: 1904, height: 1041 };
    let limits = ViewportLimits { max_dims: [16384, 16384], bounds: [-32768.0, 32767.0] };
    let cmds = [
        RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 3840.0, h: 2160.0, min_depth: 0.0, max_depth: 1.0 },
        RecordedCmd::SetScissor { left: 0, top: 0, right: 3840, bottom: 2160 },
    ];
    let reference = frame_reference_size(&cmds);
    assert_eq!(reference, (3840.0, 2160.0));
    let scale = viewport_scale(reference, extent);
    let vp = compiled_viewport(Some([0.0, 0.0, 3840.0, 2160.0, 0.0, 1.0]), scale, extent, limits);
    assert!((vp.width - 1904.0).abs() < 1e-3 && (vp.height + 1041.0).abs() < 1e-3, "{vp:?}");
    assert!((vp.y - 1041.0).abs() < 1e-3 && vp.x == 0.0, "{vp:?}");
    assert_eq!((vp.min_depth, vp.max_depth), (0.0, 1.0));
    let sc = compiled_scissor(Some([0, 0, 3840, 2160]), scale, extent);
    assert_eq!((sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height), (0, 0, 1904, 1041));

    // Quarter viewport of the 4K target lands in the matching quarter of the window.
    let q = compiled_viewport(Some([1920.0, 1080.0, 1920.0, 1080.0, 0.0, 1.0]), scale, extent, limits);
    assert!((q.x - 952.0).abs() < 1e-3 && (q.width - 952.0).abs() < 1e-3, "{q:?}");
    assert!((q.y - 1041.0).abs() < 1e-3 && (q.height + 520.5).abs() < 1e-3, "{q:?}");

    // A target that fits is not scaled; bad depth and negative / oversized scissors are clamped.
    let fit = viewport_scale((640.0, 360.0), extent);
    assert_eq!(fit, (1.0, 1.0));
    let v = compiled_viewport(Some([0.0, 0.0, 640.0, 360.0, -1.0, f32::NAN]), fit, extent, limits);
    assert_eq!((v.y, v.height, v.min_depth, v.max_depth), (360.0, -360.0, 0.0, 1.0));
    let s = compiled_scissor(Some([-20, -5, 5000, 5000]), fit, extent);
    assert_eq!((s.offset.x, s.offset.y, s.extent.width, s.extent.height), (0, 0, 1904, 1041));
    let inv = compiled_scissor(Some([100, 100, 50, 50]), fit, extent);
    assert_eq!((inv.extent.width, inv.extent.height), (0, 0));

    // No / degenerate viewport covers the whole window, flipped.
    let none = compiled_viewport(None, fit, extent, limits);
    assert_eq!((none.x, none.y, none.width, none.height), (0.0, 1041.0, 1904.0, -1041.0));
    let zero = compiled_viewport(Some([0.0, 0.0, 0.0, 10.0, 0.0, 1.0]), fit, extent, limits);
    assert_eq!(zero.width, 1904.0);
}

#[test]
fn d3d_topologies_map_to_vulkan() {
    assert_eq!(vk_topology(0, false), Some(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert_eq!(vk_topology(4, false), Some(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert_eq!(vk_topology(5, false), Some(vk::PrimitiveTopology::TRIANGLE_STRIP));
    assert_eq!(vk_topology(2, false), Some(vk::PrimitiveTopology::LINE_LIST));
    assert_eq!(vk_topology(3, false), Some(vk::PrimitiveTopology::LINE_STRIP));
    assert_eq!(vk_topology(1, true), Some(vk::PrimitiveTopology::POINT_LIST));
    assert_eq!(vk_topology(1, false), None);
    assert_eq!(vk_topology(33, true), None);
}

#[test]
fn dxgi_formats_and_row_packing() {
    let expect = [
        (28, vk::Format::R8G8B8A8_UNORM),
        (29, vk::Format::R8G8B8A8_SRGB),
        (87, vk::Format::B8G8R8A8_UNORM),
        (91, vk::Format::B8G8R8A8_SRGB),
        (10, vk::Format::R16G16B16A16_SFLOAT),
        (2, vk::Format::R32G32B32A32_SFLOAT),
        (61, vk::Format::R8_UNORM),
        (71, vk::Format::BC1_RGBA_UNORM_BLOCK),
        (72, vk::Format::BC1_RGBA_SRGB_BLOCK),
        (77, vk::Format::BC3_UNORM_BLOCK),
        (78, vk::Format::BC3_SRGB_BLOCK),
        (80, vk::Format::BC4_UNORM_BLOCK),
        (83, vk::Format::BC5_UNORM_BLOCK),
        (98, vk::Format::BC7_UNORM_BLOCK),
        (99, vk::Format::BC7_SRGB_BLOCK),
    ];
    for (dxgi, f) in expect {
        assert_eq!(dxgi_texel_format(dxgi).map(|t| t.vk), Some(f), "DXGI {dxgi}");
    }
    assert!(dxgi_texel_format(0).is_none());

    let rgba = dxgi_texel_format(28).unwrap();
    let padded: Vec<u8> = (0..24).collect();
    assert_eq!(pack_rows(rgba, 2, 2, &padded, 16).unwrap(), [&padded[0..8], &padded[16..24]].concat());
    assert!(pack_rows(rgba, 2, 2, &padded[..20], 16).is_err());
    let bc1 = dxgi_texel_format(71).unwrap();
    // 6x6 BC1 = 2x2 blocks of 8 bytes, tight.
    assert_eq!(pack_rows(bc1, 6, 6, &[7u8; 32], 0).unwrap().len(), 32);
}

#[test]
fn host_import_window_alignment() {
    assert_eq!(aligned_window(0x1_0100, 0x60, 0x1000), (0x1_0000, 0x1000));
    assert_eq!(aligned_window(0x1_0FF0, 0x20, 0x1000), (0x1_0000, 0x2000));
    assert_eq!(aligned_window(0x2_0000, 0x1000, 0x1000), (0x2_0000, 0x1000));
}

// ---------------------------------------------------------------- live GPU test

#[cfg(windows)]
#[allow(non_snake_case, clippy::upper_case_acronyms)]
mod win32 {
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

/// Live RX 7800 XT test: a compiled VS+PS pair using the exact 112-byte ABI push constants
/// fetches vertices from imported host memory through BDA and samples a bindless texture
/// with a bindless sampler; 3 frames presented, VVL + sync validation clean through Drop.
#[cfg(windows)]
#[test]
fn compiled_pipeline_bda_and_bindless_texture_zero_vvl() {
    use crate::{VkConfig, VkContext, VkPresenter};
    use std::ptr::null_mut;
    use win32::*;

    let vs = abi_vertex_shader();
    let fs = abi_fragment_shader();
    spirv_val("abi-vs-live", &vs);
    spirv_val("abi-fs-live", &fs);

    let class = wide("HamletM5VkTest");
    let title = wide("Hamlet M5 compiled pipeline test");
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

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-M5-VK".to_string(),
        enable_presentation: true,
        enable_validation: true,
        enable_sync_validation: true,
        ..Default::default()
    })
    .expect("Vulkan context with presentation + validation");
    let validation = std::sync::Arc::clone(&vk.validation);
    eprintln!(
        "device: {} bindless={} bc={} maintenance5={} host-import-align={}",
        vk.caps.device_name,
        vk.caps.has_bindless,
        vk.caps.has_bc_textures,
        vk.caps.has_maintenance5,
        vk.caps.min_imported_host_pointer_alignment
    );

    // Host allocation (page aligned, whole pages) holding the vertex stream at +256.
    let align = (vk.caps.min_imported_host_pointer_alignment.max(4096)) as usize;
    let layout = std::alloc::Layout::from_size_align(align, align).unwrap();
    let host = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!host.is_null());
    // (pos.x, pos.y, u, v), (r, g, b, a) per vertex; D3D NDC (+Y up).
    let verts: [[f32; 8]; 3] = [
        [-0.8, -0.8, 0.0, 1.0, 1.0, 0.2, 0.2, 1.0],
        [0.8, -0.8, 1.0, 1.0, 0.2, 1.0, 0.2, 1.0],
        [0.0, 0.8, 0.5, 0.0, 0.2, 0.2, 1.0, 1.0],
    ];
    let vb_ptr = unsafe { host.add(256) };
    unsafe { std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vb_ptr, size_of_val(&verts)) };

    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");
    assert!(presenter.bindless().is_some(), "bindless set 1 must be available on this GPU");
    let bda = presenter.import_host_memory(&vk, vb_ptr, size_of_val(&verts)).expect("import host memory");
    assert_ne!(bda, 0);
    assert_eq!(presenter.import_host_memory(&vk, vb_ptr, size_of_val(&verts)).unwrap(), bda, "cached import");
    assert_eq!(presenter.host_memory().region_count(), 1);
    assert_eq!(presenter.host_memory().resolve_bda(vb_ptr as u64), Some(bda));
    assert_eq!(presenter.host_memory().resolve_bda(host as u64), Some(bda - 256));
    assert_eq!(presenter.host_memory().resolve_bda(host as u64 + align as u64), None);
    let staged = presenter.host_memory_mut().upload_staging_buffer(&vk, &[1, 2, 3, 4]).expect("staging buffer");
    assert_ne!(staged, 0);

    // 2x2 RGBA8 checker, rows 16 bytes apart (8 bytes of padding per row).
    let mut texels = [0u8; 32];
    texels[0..8].copy_from_slice(&[255, 255, 255, 255, 64, 64, 64, 255]);
    texels[16..24].copy_from_slice(&[64, 64, 64, 255, 255, 255, 255, 255]);
    let tex = presenter.upload_texture_2d(&vk, 2, 2, 28, &texels, 16).expect("texture upload");
    let smp = presenter.create_sampler(&vk, false, true).expect("sampler");
    assert!(tex >= 1 && smp >= 1, "slot 0 holds the defaults (tex={tex}, smp={smp})");

    const PSO: usize = 0x5000_1234;
    let (vs_again, fs_again) = (vs.clone(), fs.clone());
    presenter.pipeline_cache_mut().insert_graphics(PSO, vs, fs);

    let mut sgprs = [0u32; 16];
    sgprs[0] = bda as u32;
    sgprs[1] = (bda >> 32) as u32;
    sgprs[2] = tex;
    sgprs[3] = smp;
    for i in 0..3u64 {
        let frame = RecordedFrame {
            index: i,
            cmds: vec![
                RecordedCmd::ClearRenderTarget { rgba: [0.05, 0.05, 0.08, 1.0] },
                RecordedCmd::SetPipelineState(PSO),
                RecordedCmd::SetPrimitiveTopology(4),
                RecordedCmd::SetViewport { x: 0.0, y: 0.0, w: 3840.0, h: 2160.0, min_depth: 0.0, max_depth: 1.0 },
                RecordedCmd::SetScissor { left: 0, top: 0, right: 3840, bottom: 2160 },
                RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
                RecordedCmd::DrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
            ],
        };
        presenter.present_frame(&vk, &frame).expect("present_frame");
        pump();
    }
    let stats = presenter.stats();
    eprintln!("presenter stats: {stats:?}");
    assert_eq!(stats.presented_frames, 3);
    assert_eq!(stats.gpu_draws, 3);
    assert_eq!(presenter.pipeline_cache_mut().built_len(), 1, "draws ran through the compiled pipeline");

    // EDS canonical deduplication (M7 Ticket 02): when EDS is active, a second PSO with identical
    // SPIR-V and static blend state but different dynamic state (cull / depth / stencil / topology
    // within class) reuses the first VkPipeline immediately without triggering a new compile.
    presenter.set_pipeline_compile_mode(crate::PipelineCompileMode::Async { wait_per_frame: std::time::Duration::ZERO });
    let mut next_frame_idx = 3u64;
    let mut expected_compiled = 3u64;
    if crate::pipeline::eds_enabled() {
        const PSO_DEDUP: usize = 0x5000_2345;
        let mut dedup_state = crate::pipeline::GraphicsState::default();
        dedup_state.cull_mode = 2;
        dedup_state.front_counter_clockwise = true;
        dedup_state.depth_enable = true;
        presenter.pipeline_cache_mut().insert_graphics_with_state(PSO_DEDUP, vs_again.clone(), fs_again.clone(), dedup_state);
        let dedup_frame = RecordedFrame {
            index: next_frame_idx,
            cmds: vec![
                RecordedCmd::SetPipelineState(PSO_DEDUP),
                RecordedCmd::SetPrimitiveTopology(5), // TRIANGLE_STRIP (same class as TRIANGLE_LIST)
                RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
                RecordedCmd::DrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
            ],
        };
        presenter.present_frame(&vk, &dedup_frame).expect("present_frame eds dedup hit");
        pump();
        next_frame_idx += 1;
        expected_compiled += 1;
        let s = presenter.stats();
        assert_eq!((s.pipeline_miss_draws, s.compiled_draws), (0, expected_compiled), "EDS dedup hit must not miss: {s:?}");
        assert_eq!(presenter.pipeline_cache_mut().built_len(), 1);
        assert_eq!(presenter.pipeline_cache_mut().dedup_hits, 1);
    }

    // Async compile (phase 3A-2): a PSO with distinct static blend state needs a new VkPipeline;
    // with no wait budget its first draw is skipped, then drawn once the worker finishes.
    const PSO2: usize = 0x5000_5678;
    let mut state2 = crate::pipeline::GraphicsState::default();
    state2.blend = crate::pipeline::BlendState::OPAQUE;
    presenter.pipeline_cache_mut().insert_graphics_with_state(PSO2, vs_again.clone(), fs_again.clone(), state2);
    let frame2 = |index: u64| RecordedFrame {
        index,
        cmds: vec![
            RecordedCmd::SetPipelineState(PSO2),
            RecordedCmd::SetPrimitiveTopology(4),
            RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 1 },
            RecordedCmd::DrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
        ],
    };
    presenter.present_frame(&vk, &frame2(next_frame_idx)).expect("present_frame async miss");
    pump();
    let s = presenter.stats();
    assert_eq!((s.pipeline_miss_draws, s.compiled_draws), (1, expected_compiled), "first async frame skips the draw: {s:?}");
    presenter.wait_for_pipelines();
    assert_eq!(presenter.pipelines_in_flight(), 0);
    presenter.present_frame(&vk, &frame2(next_frame_idx + 1)).expect("present_frame async hit");
    pump();
    let s = presenter.stats();
    assert_eq!((s.pipeline_miss_draws, s.compiled_draws), (1, expected_compiled + 1), "drawn once built: {s:?}");
    assert_eq!(presenter.pipeline_cache_mut().built_len(), 2);
    assert_eq!(presenter.shader_modules_created(), 2, "one VS and one FS module, shared by both pipelines");

    drop(presenter);
    drop(vk);
    unsafe { std::alloc::dealloc(host, layout) };
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    eprintln!("vvl_errors={errors} vvl_warnings={warnings}");
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}

// ---------------------------------------------------------------- Track 3B wiring

mod wire {
    use super::*;
    use crate::page_table::{GUEST_PAGE_SIZE, GUEST_PAGES, GuestAliasSpace};
    use crate::pipeline::{fragment_input_locations, rect_list_geometry_shader, rect_list_strip, vertex_output_locations};
    use crate::swapchain::{compiled_topology, present_src_rect};
    use crate::targets::vk_target_format;

    #[test]
    fn rect_list_geometry_shader_is_valid_spirv() {
        for (name, slots) in [
            ("gs-none", vec![]),
            ("gs-two", vec![(0, false), (1, false)]),
            ("gs-flat", vec![(0, true), (3, false)]),
        ] {
            let gs = rect_list_geometry_shader(&slots);
            assert_eq!((gs[0], gs[1]), (0x0723_0203, 0x0001_0600));
            spirv_val(name, &gs);
        }
    }

    #[test]
    fn rect_list_strip_covers_both_intro_rectangles() {
        // Draw 2 (NDC) and draw 3 (pixels) vertex positions from the capture.
        let d2 = [[-1.0, 1.0, 0.0, 1.0], [-1.0, -1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0]];
        let s = rect_list_strip(d2);
        assert_eq!(s[3], [1.0, 1.0, 0.0, 1.0], "fourth corner v0 + v2 - v1");
        assert_eq!([s[0], s[1], s[2]], [d2[1], d2[2], d2[0]]);
        let d3 = [[0.0, 0.0, 0.0, 1.0], [0.0, 2160.0, 0.0, 1.0], [3840.0, 2160.0, 0.0, 1.0]];
        assert_eq!(rect_list_strip(d3)[3], [3840.0, 0.0, 0.0, 1.0]);
        // Both strip triangles keep the winding of the input triangle.
        let area = |a: [f32; 4], b: [f32; 4], c: [f32; 4]| (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        let base = area(d2[0], d2[1], d2[2]);
        assert!(base * area(s[0], s[1], s[2]) > 0.0);
        assert!(base * area(s[2], s[1], s[3]) > 0.0, "odd strip triangle (v[n+1], v[n], v[n+2])");
    }

    /// m6 p3i: the deferred-lighting tile VS sends `(x0, y0), (x0, y1), (x1, y0)` (right angle
    /// at v0); the fourth corner is `(x1, y1)`, not `v0 + v2 - v1` (which left half tiles).
    #[test]
    fn rect_list_strip_finds_the_right_angle_at_v0() {
        let t = [[-1.0, 1.0, 0.0, 1.0], [-1.0, 0.8222, 0.0, 1.0], [-0.9, 1.0, 0.0, 1.0]];
        let s = rect_list_strip(t);
        assert_eq!(s[0], t[0]);
        assert!((s[3][0] + 0.9).abs() < 1e-6 && (s[3][1] - 0.8222).abs() < 1e-6, "{:?}", s[3]);
        let area = |a: [f32; 4], b: [f32; 4], c: [f32; 4]| (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        let base = area(t[0], t[1], t[2]);
        assert!(base * area(s[0], s[1], s[2]) > 0.0 && base * area(s[2], s[1], s[3]) > 0.0);
        // Right angle at v2.
        let u = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]];
        assert_eq!(rect_list_strip(u)[3], [1.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn interface_locations_reject_non_vec4_and_find_flat_inputs() {
        // The ABI test VS writes a vec2 at location 0: no RECTLIST stage can be generated.
        assert!(vertex_output_locations(&abi_vertex_shader()).is_err());
        let fs_in = fragment_input_locations(&abi_fragment_shader());
        assert!(fs_in.is_err(), "vec2 uv input");
        let gs = rect_list_geometry_shader(&[(0, true), (2, false)]);
        assert_eq!(vertex_output_locations(&gs).unwrap(), vec![(0, true), (2, false)]);
    }

    #[test]
    fn guest_alias_space_maps_host_ranges_below_4gib() {
        let mut s = GuestAliasSpace::new();
        let slab = 0x0000_0157_D100_0000u64;
        let len = 182_452_224u64;
        let g = s.alias(slab, len).unwrap();
        // m6 p3a3: the first 16 MiB (guard pages) are never handed out.
        assert_eq!(g, crate::page_table::GUARD_PAGES as u64 * GUEST_PAGE_SIZE, "guard pages stay unmapped");
        assert_eq!(s.translate(slab + 0x1EF00), Some(g + 0x1EF00));
        assert!(s.translate(slab + 0x1EF00).unwrap() < 1 << 32);
        assert_eq!(s.translate(slab + len), None);
        assert_eq!(s.alias(slab + 0x1000, 0x100), Some(g + 0x1000), "inside an existing region");
        assert_eq!(s.regions().len(), 1);
        let other = s.alias(0x7FF0_0000_0000, 100).unwrap();
        assert_eq!(other % GUEST_PAGE_SIZE, 0);
        assert!(other >= g + len);
        assert_eq!(s.regions()[1].page_count(), 1);
        assert!(s.alias(1 << 40, (GUEST_PAGES as u64) * GUEST_PAGE_SIZE).is_none(), "exhausted space");
        assert_eq!(s.alias(0, 16), None);
    }

    #[test]
    fn guest_alias_space_translate_range_and_alias_reject_split_regions() {
        let mut s = GuestAliasSpace::new();
        let a = 0x0000_0200_0000_0000u64;
        let b = 0x0000_0300_0000_0000u64;
        let ga = s.alias(a, 0x10000).unwrap();
        let gb = s.alias(b, 0x10000).unwrap();
        let gc = s.alias(a + 0x20000, 0x10000).unwrap();
        assert_eq!(gb, ga + 0x10000);
        assert_eq!(gc, ga + 0x20000);

        // Even though translate(a) == ga and translate(a + 0x2ffff) == ga + 0x2ffff, the middle
        // page belongs to unrelated host `b`, so translate_range and alias MUST NOT reuse `ga`.
        assert_eq!(s.translate_range(a, 0x30000), None);
        let g_full = s.alias(a, 0x30000).unwrap();
        assert_ne!(g_full, ga);
        assert_eq!(g_full, gc + 0x10000);
        assert_eq!(s.translate_range(a, 0x30000), Some(g_full));
        assert_eq!(s.translate_range(a + 0x0ff00, 0x10000), Some(g_full + 0x0ff00));
    }

    /// m6 p3f: a reserved, GPU-only host range gets one virtual region in the high window; it
    /// costs no low-space page and translates like any other region.
    #[test]
    fn virtual_regions_live_in_the_high_window() {
        use crate::page_table::{HIGH_FIRST, TABLE_PAGES};
        let mut s = GuestAliasSpace::new();
        let low_free = s.free_pages();
        let (resv, len) = (0x0000_0215_47DC_0000u64, 24u64 << 30);
        let g = s.alias_virtual(resv, len).unwrap();
        assert_eq!(g, (HIGH_FIRST as u64) << 16);
        assert_eq!(s.free_pages(), low_free, "no low-space page used");
        assert_eq!(s.free_high_pages(), TABLE_PAGES - HIGH_FIRST - (len >> 16) as u32);
        assert_eq!(s.alias_virtual(resv, len), Some(g), "idempotent");
        assert_eq!(s.regions().len(), 1);
        assert!(s.regions()[0].virtual_only);
        let inside = resv + 0x4_4312_3450;
        assert_eq!(s.translate(inside), Some(g + 0x4_4312_3450));
        assert_eq!(s.virtual_region_of(inside).map(|r| r.host_base), Some(resv));
        assert_eq!(s.translate(resv + len), None);
        // A committed region elsewhere still goes to the low space.
        let low = s.alias(0x7FF0_0000_0000, 0x10000).unwrap();
        assert!(low < 1 << 32 && s.virtual_region_of(0x7FF0_0000_0000).is_none());
        // A second reservation follows the first; one that does not fit is refused.
        assert_eq!(s.alias_virtual(0x300_0000_0000, 24 << 30), Some(g + len));
        assert_eq!(s.alias_virtual(0x400_0000_0000, 24 << 30), None, "high window full");
        assert_eq!(s.alias_virtual(resv + 0x1000, 0x10000), None, "not page aligned");
    }

    /// m6 p3f: the import window of a pool page is its chunk clipped to committed memory.
    #[test]
    fn pool_window_is_the_committed_part_of_the_chunk() {
        use crate::host_mem::pool_window;
        let chunk = 1u64 << 20;
        let mem = vec![0u8; 3 << 20];
        let base = mem.as_ptr() as u64;
        // A page in the middle of the allocation: the whole chunk around it is committed.
        let host = (base + (1 << 20)).next_multiple_of(chunk) + 0x3000;
        let (lo, hi) = pool_window(host, 0x1000, chunk);
        assert!(lo <= host && hi >= host + 0x1000);
        assert_eq!((lo % 0x1000, hi % 0x1000), (0, 0));
        if cfg!(windows) {
            assert_eq!((lo, hi), (host / chunk * chunk, host / chunk * chunk + chunk));
        }
        // A range that crosses a chunk boundary is returned as is.
        let edge = host / chunk * chunk + chunk - 0x800;
        assert_eq!(pool_window(edge, 0x1000, chunk), (edge, edge + 0x1000));
        // An unmapped address: the exact range (the import then fails cleanly).
        assert_eq!(pool_window(0x1000, 0x1000, chunk), (0x1000, 0x2000));
    }

    #[test]
    fn topologies_formats_and_present_rects() {
        assert_eq!(compiled_topology(17, false, true), Some((vk::PrimitiveTopology::TRIANGLE_LIST, true)));
        assert_eq!(compiled_topology(17, false, false), None);
        assert_eq!(compiled_topology(4, false, true), Some((vk::PrimitiveTopology::TRIANGLE_LIST, false)));
        assert_eq!(vk_target_format(28, false), Some(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(vk_target_format(19, true), Some(vk::Format::D32_SFLOAT_S8_UINT));
        assert_eq!(vk_target_format(20, true), Some(vk::Format::D32_SFLOAT_S8_UINT));
        assert_eq!(vk_target_format(71, false), None, "BC formats are not render targets");
        // The twelve render-target formats the front-end creates.
        for (dxgi, f) in [
            (3, vk::Format::R32G32B32A32_UINT),
            (17, vk::Format::R32G32_UINT),
            (35, vk::Format::R16G16_UNORM),
            (36, vk::Format::R16G16_UINT),
            (42, vk::Format::R32_UINT),
            (49, vk::Format::R8G8_UNORM),
            (50, vk::Format::R8G8_UINT),
            (56, vk::Format::R16_UNORM),
            (57, vk::Format::R16_UINT),
            (62, vk::Format::R8_UINT),
            (65, vk::Format::A8_UNORM_KHR),
            (115, vk::Format::A4R4G4B4_UNORM_PACK16),
        ] {
            assert_eq!(vk_target_format(dxgi, false), Some(f), "DXGI {dxgi}");
        }
        use crate::targets::target_format_candidates;
        assert_eq!(target_format_candidates(65, false), vec![vk::Format::A8_UNORM_KHR, vk::Format::R8_UNORM]);
        assert_eq!(target_format_candidates(115, false), vec![vk::Format::A4R4G4B4_UNORM_PACK16, vk::Format::R8G8B8A8_UNORM]);
        assert_eq!(target_format_candidates(42, false), vec![vk::Format::R32_UINT]);
        assert!(target_format_candidates(71, false).is_empty());
        let a8 = crate::textures::texel_swizzle(65);
        assert_eq!((a8.r, a8.a), (vk::ComponentSwizzle::ZERO, vk::ComponentSwizzle::R));
        assert_eq!(crate::textures::dxgi_texel_format(65).map(|t| t.vk), Some(vk::Format::R8_UNORM));
        let e = vk::Extent2D { width: 3840, height: 2160 };
        let r = present_src_rect([0, 0, 3840, 2160], e).unwrap();
        assert_eq!((r[1].x, r[1].y), (3840, 2160));
        let r = present_src_rect([0, 0, 0, 0], e).unwrap();
        assert_eq!((r[1].x, r[1].y), (3840, 2160), "empty rect = whole image");
        let r = present_src_rect([-5, 10, 9999, 20], e).unwrap();
        assert_eq!((r[0].x, r[0].y, r[1].x, r[1].y), (0, 10, 3840, 20));
    }

    /// Live RX 7800 XT test (VVL + sync validation on): a 2560x1440 `DXGI_FORMAT_R32G32_UINT`
    /// render target gets a mutable `R64_UINT` atomic twin at `slot + ATOMIC64_STORAGE_OFFSET`
    /// (`VK_EXT_shader_image_atomic_int64`). Running 64-bit `OpImageTexelPointer` + `OpAtomicUMax`
    /// at `(1000, 500)` and on the default OOB slot (`2048`) succeeds with 0 faults and 0 VVL errors.
    #[test]
    fn vulkan_live_image_atomic64_r32g32_uint() {
        let vk = crate::VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-Atomic64".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: false,
            ..Default::default()
        })
        .expect("VkContext");
        assert!(vk.caps.has_image_int64_atomics, "RX 7800 XT supports VK_EXT_shader_image_atomic_int64");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = crate::BindlessResources::new(&vk).expect("bindless");
            let mut pool = crate::targets::RenderTargetPool::new(&vk);
            let desc = crate::RenderTargetDesc {
                key: 0x1700,
                width: 2560,
                height: 1440,
                dxgi_format: 17,
                is_depth: false,
                srv_index: 0,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            pool.ensure(&vk, &desc).expect("ensure R32G32_UINT");
            let t = pool.get(0x1700).unwrap();
            assert_eq!(t.format, vk::Format::R32G32_UINT);
            assert!(t.storage);
            assert_ne!(t.atomic64_view, vk::ImageView::null(), "R32G32_UINT target gets R64_UINT atomic twin");
            bindless.write_storage_image(1, t.storage_view, t.array_view).expect("write storage 1");
            bindless
                .write_storage_image_atomic64(1, t.atomic64_view, t.atomic64_array_view)
                .expect("write atomic64 1");

            // Compute shader: OpTypeImage %ulong 2D ... R64ui, binding 9, set 1;
            // OpImageTexelPointer + OpAtomicUMax %ulong at (x, y) on slot pushed via push constants.
            let mut m = Module::new();
            let t_void = m.id(); m.global(OP_TYPE_VOID, &[t_void]);
            let t_fn = m.id(); m.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            let t_u32 = m.id(); m.global(OP_TYPE_INT, &[t_u32, 32, 0]);
            let t_u64 = m.id(); m.global(OP_TYPE_INT, &[t_u64, 64, 0]);
            let t_v2u = m.id(); m.global(OP_TYPE_VECTOR, &[t_v2u, t_u32, 2]);
            let t_img = m.id(); m.global(OP_TYPE_IMAGE, &[t_img, t_u64, 1, 0, 0, 0, 2, 40]); // 2D, storage, R64ui
            let t_arr = m.id(); m.global(OP_TYPE_RUNTIME_ARRAY, &[t_arr, t_img]);
            let p_arr = m.id(); m.global(OP_TYPE_POINTER, &[p_arr, SC_UNIFORM_CONSTANT, t_arr]);
            let p_img = m.id(); m.global(OP_TYPE_POINTER, &[p_img, SC_UNIFORM_CONSTANT, t_img]);
            let p_tex = m.id(); m.global(OP_TYPE_POINTER, &[p_tex, 11, t_u64]); // Image = 11
            let t_pc = m.id(); m.global(OP_TYPE_STRUCT, &[t_pc, t_u32, t_u32, t_u32]);
            let p_pc = m.id(); m.global(OP_TYPE_POINTER, &[p_pc, SC_PUSH_CONSTANT, t_pc]);
            let p_pc_u = m.id(); m.global(OP_TYPE_POINTER, &[p_pc_u, SC_PUSH_CONSTANT, t_u32]);
            let v_img = m.id(); m.global(OP_VARIABLE, &[p_arr, v_img, SC_UNIFORM_CONSTANT]);
            let v_pc = m.id(); m.global(OP_VARIABLE, &[p_pc, v_pc, SC_PUSH_CONSTANT]);
            let c0 = m.id(); m.global(OP_CONSTANT, &[t_u32, c0, 0]);
            let c1 = m.id(); m.global(OP_CONSTANT, &[t_u32, c1, 1]);
            let c2 = m.id(); m.global(OP_CONSTANT, &[t_u32, c2, 2]);
            let cval = m.id(); m.global(OP_CONSTANT, &[t_u64, cval, 0x2001_a100, 0x1a26_2d01]);
            let main = m.id();
            m.pre(OP_CAPABILITY, &[CAP_SHADER]);
            m.pre(OP_CAPABILITY, &[CAP_INT64]);
            m.pre(OP_CAPABILITY, &[12]); // Int64Atomics
            m.pre(OP_CAPABILITY, &[5016]); // Int64ImageEXT
            m.pre(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
            m.pre(OP_CAPABILITY, &[31]); // StorageImageArrayDynamicIndexing
            let mut ext_words: Vec<u32> = Vec::new();
            let mut ext_bytes = b"SPV_EXT_shader_image_int64\0".to_vec();
            while ext_bytes.len() % 4 != 0 { ext_bytes.push(0); }
            for ch in ext_bytes.chunks_exact(4) {
                ext_words.push(u32::from_le_bytes(ch.try_into().unwrap()));
            }
            m.pre(10, &ext_words); // OpExtension
            m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            m.entry_point(5, main, &[v_img, v_pc]); // GLCompute = 5
            m.pre(OP_EXECUTION_MODE, &[main, 17, 1, 1, 1]); // LocalSize = 17
            m.ann(OP_DECORATE, &[t_pc, DEC_BLOCK]);
            m.ann(OP_MEMBER_DECORATE, &[t_pc, 0, DEC_OFFSET, 0]);
            m.ann(OP_MEMBER_DECORATE, &[t_pc, 1, DEC_OFFSET, 4]);
            m.ann(OP_MEMBER_DECORATE, &[t_pc, 2, DEC_OFFSET, 8]);
            m.ann(OP_DECORATE, &[v_img, DEC_DESCRIPTOR_SET, 1]);
            m.ann(OP_DECORATE, &[v_img, DEC_BINDING, 9]);
            m.code(OP_FUNCTION, &[t_void, main, 0, t_fn]);
            let lbl = m.id(); m.code(OP_LABEL, &[lbl]);
            let ps = m.id(); m.code(OP_ACCESS_CHAIN, &[p_pc_u, ps, v_pc, c0]);
            let slot = m.id(); m.code(OP_LOAD, &[t_u32, slot, ps]);
            let px = m.id(); m.code(OP_ACCESS_CHAIN, &[p_pc_u, px, v_pc, c1]);
            let x = m.id(); m.code(OP_LOAD, &[t_u32, x, px]);
            let py = m.id(); m.code(OP_ACCESS_CHAIN, &[p_pc_u, py, v_pc, c2]);
            let y = m.id(); m.code(OP_LOAD, &[t_u32, y, py]);
            let xy = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v2u, xy, x, y]);
            let ip = m.id(); m.code(OP_ACCESS_CHAIN, &[p_img, ip, v_img, slot]);
            let tp = m.id(); m.code(60, &[p_tex, tp, ip, xy, c0]); // OpImageTexelPointer = 60
            let old = m.id(); m.code(239, &[t_u64, old, tp, c1, c0, cval]); // OpAtomicUMax = 239
            m.code(OP_RETURN, &[]);
            m.code(OP_FUNCTION_END, &[]);
            let words = m.finish();
            spirv_val("atomic64_r64ui", &words);

            let d = &vk.device;
            let sm = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.unwrap();
            let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 12 }];
            let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&pcr), None) }.unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
            let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) }.unwrap()[0];
            let cp = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None) }.unwrap();
            let off = crate::textures::ATOMIC64_STORAGE_OFFSET;
            for (slot_val, x_val, y_val) in [(off + 1, 0, 0), (off + 1, 1000, 500), (off, 0, 0)] {
                let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];
                unsafe {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                    if let Some(t) = pool.get_mut(0x1700) {
                        t.transition(d, cmd, vk::ImageLayout::GENERAL);
                    }
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    let sets = bindless.sets();
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
                    let pc = [slot_val, x_val, y_val];
                    let bytes = std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), 12);
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                    d.end_command_buffer(cmd).unwrap();
                }
                vk.submit_and_wait(&vk.graphics_queue, cmd).expect("64-bit atomic dispatch must succeed");
                unsafe { d.free_command_buffers(cp, &[cmd]) };
            }
            unsafe {
                d.destroy_command_pool(cp, None);
                d.destroy_pipeline(pipe, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_shader_module(sm, None);
            }
        }
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL errors on 64-bit R64_UINT image atomics");
        assert_eq!(validation.warning_count(), 0, "0 VVL warnings on 64-bit R64_UINT image atomics");
    }

    /// Live RX 7800 XT test (VVL + sync validation on): execute `OpImageFetch` and
    /// `OpImageGather` (component 1 = `.g`, `OpTypeImage(f32)` matching `hamlet-spv`) on
    /// `ensure_stencil_view` of `D16_UNORM_S8_UINT` (`dxgi=118`) and `D32_SFLOAT_S8_UINT`
    /// (`dxgi=19`) cleared to `stencil = 5`, reading back the raw bits via `R32G32B32A32_UINT`
    /// storage image.
    #[test]
    fn vulkan_live_stencil_gather_and_fetch() {
        let vk = crate::VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-StencilGather".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: false,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = crate::BindlessResources::new(&vk).expect("bindless");
            let mut pool = crate::targets::RenderTargetPool::new(&vk);
            let s118_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 10;
            let s19_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 11;
            let out_slot = 5u32;

            for (key, dxgi, s_slot, stencil_val) in [(0x5118u64, 118u32, s118_slot, 5u8), (0x5019u64, 19u32, s19_slot, 7u8)] {
                let d = crate::RenderTargetDesc {
                    key,
                    width: 64,
                    height: 64,
                    dxgi_format: dxgi,
                    is_depth: true,
                    srv_index: s_slot + 100,
                    array_size: 1,
                    slice: 0,
                    mips: 1,
                };
                pool.ensure(&vk, &d).expect("ensure depth-stencil");
                let (v2d, v2da, layout) = pool.ensure_stencil_view(key, s_slot).expect("stencil view");
                bindless.write_frontend_texture_2d(s_slot, v2d, layout).unwrap();
                bindless.write_frontend_texture_2d_array(s_slot, v2da, layout).unwrap();
                let _ = stencil_val;
            }
            let out_desc = crate::RenderTargetDesc {
                key: 0x5200,
                width: 4,
                height: 1,
                dxgi_format: 3, // R32G32B32A32_UINT
                is_depth: false,
                srv_index: out_slot,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            pool.ensure(&vk, &out_desc).expect("ensure output");
            let ot = pool.get(0x5200).unwrap();
            bindless.write_storage_image(out_slot, ot.storage_view, ot.array_view).unwrap();

            // SPIR-V compute shader:
            //   img = sampled_images[slot] (set 1, binding 1, OpTypeImage f32 2D)
            //   smp = samplers[0] (set 1, binding 16)
            //   f = OpImageFetch img (4, 4) Lod 0 -> store to out[0]
            //   g = OpImageGather (OpSampledImage img smp) (0.5, 0.5) component=1 -> store to out[1]
            let mut m = Module::new();
            let t_void = m.id(); m.global(OP_TYPE_VOID, &[t_void]);
            let t_fn = m.id(); m.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            let t_u32 = m.id(); m.global(OP_TYPE_INT, &[t_u32, 32, 0]);
            let t_i32 = m.id(); m.global(OP_TYPE_INT, &[t_i32, 32, 1]);
            let t_f32 = m.id(); m.global(OP_TYPE_FLOAT, &[t_f32, 32]);
            let t_v2f = m.id(); m.global(OP_TYPE_VECTOR, &[t_v2f, t_f32, 2]);
            let t_v2i = m.id(); m.global(OP_TYPE_VECTOR, &[t_v2i, t_i32, 2]);
            let t_v4f = m.id(); m.global(OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
            let t_v4u = m.id(); m.global(OP_TYPE_VECTOR, &[t_v4u, t_u32, 4]);
            let t_simg = m.id(); m.global(OP_TYPE_IMAGE, &[t_simg, t_f32, 1, 0, 0, 0, 1, 0]); // 2D sampled f32
            let t_sarr = m.id(); m.global(OP_TYPE_RUNTIME_ARRAY, &[t_sarr, t_simg]);
            let p_sarr = m.id(); m.global(OP_TYPE_POINTER, &[p_sarr, SC_UNIFORM_CONSTANT, t_sarr]);
            let p_simg = m.id(); m.global(OP_TYPE_POINTER, &[p_simg, SC_UNIFORM_CONSTANT, t_simg]);
            let t_smp = m.id(); m.global(OP_TYPE_SAMPLER, &[t_smp]);
            let t_smparr = m.id(); m.global(OP_TYPE_RUNTIME_ARRAY, &[t_smparr, t_smp]);
            let p_smparr = m.id(); m.global(OP_TYPE_POINTER, &[p_smparr, SC_UNIFORM_CONSTANT, t_smparr]);
            let p_smp = m.id(); m.global(OP_TYPE_POINTER, &[p_smp, SC_UNIFORM_CONSTANT, t_smp]);
            let t_comb = m.id(); m.global(OP_TYPE_SAMPLED_IMAGE, &[t_comb, t_simg]);
            let t_uimg = m.id(); m.global(OP_TYPE_IMAGE, &[t_uimg, t_f32, 1, 0, 0, 0, 2, 0]); // 2D storage Unknown f32
            let t_uarr = m.id(); m.global(OP_TYPE_RUNTIME_ARRAY, &[t_uarr, t_uimg]);
            let p_uarr = m.id(); m.global(OP_TYPE_POINTER, &[p_uarr, SC_UNIFORM_CONSTANT, t_uarr]);
            let p_uimg = m.id(); m.global(OP_TYPE_POINTER, &[p_uimg, SC_UNIFORM_CONSTANT, t_uimg]);
            let t_pc = m.id(); m.global(OP_TYPE_STRUCT, &[t_pc, t_u32, t_u32]);
            let p_pc = m.id(); m.global(OP_TYPE_POINTER, &[p_pc, SC_PUSH_CONSTANT, t_pc]);
            let p_pc_u = m.id(); m.global(OP_TYPE_POINTER, &[p_pc_u, SC_PUSH_CONSTANT, t_u32]);
            let v_simg = m.id(); m.global(OP_VARIABLE, &[p_sarr, v_simg, SC_UNIFORM_CONSTANT]);
            let v_smp = m.id(); m.global(OP_VARIABLE, &[p_smparr, v_smp, SC_UNIFORM_CONSTANT]);
            let v_uimg = m.id(); m.global(OP_VARIABLE, &[p_uarr, v_uimg, SC_UNIFORM_CONSTANT]);
            let v_pc = m.id(); m.global(OP_VARIABLE, &[p_pc, v_pc, SC_PUSH_CONSTANT]);
            let c0u = m.id(); m.global(OP_CONSTANT, &[t_u32, c0u, 0]);
            let c1u = m.id(); m.global(OP_CONSTANT, &[t_u32, c1u, 1]);
            let c0i = m.id(); m.global(OP_CONSTANT, &[t_i32, c0i, 0]);
            let c1i = m.id(); m.global(OP_CONSTANT, &[t_i32, c1i, 1]);
            let c4i = m.id(); m.global(OP_CONSTANT, &[t_i32, c4i, 4]);
            let chalf = m.id(); m.global(OP_CONSTANT, &[t_f32, chalf, 0.5f32.to_bits()]);
            let main = m.id();
            m.pre(OP_CAPABILITY, &[CAP_SHADER]);
            m.pre(OP_CAPABILITY, &[56]); // StorageImageWriteWithoutFormat
            m.pre(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
            m.pre(OP_CAPABILITY, &[CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING]);
            m.pre(OP_CAPABILITY, &[31]); // StorageImageArrayDynamicIndexing
            m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            m.entry_point(5, main, &[v_simg, v_smp, v_uimg, v_pc]);
            m.pre(OP_EXECUTION_MODE, &[main, 17, 1, 1, 1]);
            m.ann(OP_DECORATE, &[t_pc, DEC_BLOCK]);
            m.ann(OP_MEMBER_DECORATE, &[t_pc, 0, DEC_OFFSET, 0]);
            m.ann(OP_MEMBER_DECORATE, &[t_pc, 1, DEC_OFFSET, 4]);
            m.ann(OP_DECORATE, &[v_simg, DEC_DESCRIPTOR_SET, 1]);
            m.ann(OP_DECORATE, &[v_simg, DEC_BINDING, 1]);
            m.ann(OP_DECORATE, &[v_smp, DEC_DESCRIPTOR_SET, 1]);
            m.ann(OP_DECORATE, &[v_smp, DEC_BINDING, 16]);
            m.ann(OP_DECORATE, &[v_uimg, DEC_DESCRIPTOR_SET, 1]);
            m.ann(OP_DECORATE, &[v_uimg, DEC_BINDING, 9]);
            m.code(OP_FUNCTION, &[t_void, main, 0, t_fn]);
            let lbl = m.id(); m.code(OP_LABEL, &[lbl]);
            let ps0 = m.id(); m.code(OP_ACCESS_CHAIN, &[p_pc_u, ps0, v_pc, c0u]);
            let slot = m.id(); m.code(OP_LOAD, &[t_u32, slot, ps0]);
            let ps1 = m.id(); m.code(OP_ACCESS_CHAIN, &[p_pc_u, ps1, v_pc, c1u]);
            let oslot = m.id(); m.code(OP_LOAD, &[t_u32, oslot, ps1]);
            let ip = m.id(); m.code(OP_ACCESS_CHAIN, &[p_simg, ip, v_simg, slot]);
            let img = m.id(); m.code(OP_LOAD, &[t_simg, img, ip]);
            let sp = m.id(); m.code(OP_ACCESS_CHAIN, &[p_smp, sp, v_smp, c0u]);
            let smp = m.id(); m.code(OP_LOAD, &[t_smp, smp, sp]);
            let comb = m.id(); m.code(OP_SAMPLED_IMAGE, &[t_comb, comb, img, smp]);
            let coord_i = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v2i, coord_i, c4i, c4i]);
            let fetched = m.id(); m.code(95, &[t_v4f, fetched, img, coord_i, 0x2, c0i]); // OpImageFetch Lod=0
            let uv = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v2f, uv, chalf, chalf]);
            let gathered = m.id(); m.code(96, &[t_v4f, gathered, comb, uv, c1i]); // OpImageGather component=1
            let up = m.id(); m.code(OP_ACCESS_CHAIN, &[p_uimg, up, v_uimg, oslot]);
            let uimg = m.id(); m.code(OP_LOAD, &[t_uimg, uimg, up]);
            let dst0 = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v2i, dst0, c0i, c0i]);
            let dst1 = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v2i, dst1, c1i, c0i]);
            m.code(99, &[uimg, dst0, fetched]); // OpImageWrite
            m.code(99, &[uimg, dst1, gathered]); // OpImageWrite
            let _ = t_v4u;
            m.code(OP_RETURN, &[]);
            m.code(OP_FUNCTION_END, &[]);
            let words = m.finish();
            spirv_val("stencil_gather_fetch", &words);

            let d = &vk.device;
            let sm = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.unwrap();
            let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 8 }];
            let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&pcr), None) }.unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
            let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) }.unwrap()[0];
            let cp = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None) }.unwrap();

            let readback_buf = unsafe {
                d.create_buffer(
                    &vk::BufferCreateInfo::default().size(64).usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
            }
            .unwrap();
            let req = unsafe { d.get_buffer_memory_requirements(readback_buf) };
            let mty = vk
                .find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let readback_mem = unsafe {
                d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mty), None)
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(readback_buf, readback_mem, 0).unwrap() };
            let mapped = unsafe { d.map_memory(readback_mem, 0, 64, vk::MemoryMapFlags::empty()).unwrap() } as *const u32;

            for (key, s_slot, stencil_val, name) in [(0x5118u64, s118_slot, 5u8, "D16S8"), (0x5019u64, s19_slot, 7u8, "D32S8")] {
                let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];
                unsafe {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                    pool.init_fresh(cmd);
                    pool.clear_depth(cmd, key, 0, 3, 0.5, stencil_val, &[]);
                    pool.rest_all(cmd);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    let sets = bindless.sets();
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
                    let pc = [s_slot, out_slot];
                    let bytes = std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), 8);
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                    pool.get_mut(0x5200).unwrap().transition(d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    let reg = [vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D { width: 4, height: 1, depth: 1 },
                    }];
                    d.cmd_copy_image_to_buffer(cmd, pool.get(0x5200).unwrap().image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback_buf, &reg);
                    pool.rest_all(cmd);
                    d.end_command_buffer(cmd).unwrap();
                }
                vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap_or_else(|e| panic!("{name} stencil gather/fetch failed: {e:#}"));
                let dwords = unsafe { std::slice::from_raw_parts(mapped, 8) };
                eprintln!("[stencil-live] {name} (clear={stencil_val}): fetch={:#x?} gather={:#x?}", &dwords[0..4], &dwords[4..8]);
                unsafe { d.free_command_buffers(cp, &[cmd]) };
            }
            unsafe {
                d.unmap_memory(readback_mem);
                d.destroy_buffer(readback_buf, None);
                d.free_memory(readback_mem, None);
                d.destroy_command_pool(cp, None);
                d.destroy_pipeline(pipe, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_shader_module(sm, None);
            }
        }
        let msgs = validation.snapshot_messages();
        if !msgs.is_empty() {
            eprintln!("[stencil-live] VVL messages:\n{}", msgs.join("\n"));
        }
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL errors on stencil gather/fetch");
    }

    /// Live RX 7800 XT test (VVL + sync validation on): `default_storage` (slot 0, backing D3D12
    /// null/OOB UAVs) uses `R32_UINT` so 32-bit `R32ui` `OpImageTexelPointer + OpAtomicOr`
    /// completes cleanly without faulting/hanging the GPU, and multi-mip `R32_UINT` UAVs work
    /// at both mip 0 and mip 1.
    #[test]
    fn vulkan_live_default_storage_atomic_or_r32ui() {
        let vk = crate::VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-DefaultAtomicOr".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: false,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = crate::BindlessResources::new(&vk).expect("bindless");
            let mut pool = crate::targets::RenderTargetPool::new(&vk);
            let desc = crate::RenderTargetDesc {
                key: 0x6200,
                width: 64,
                height: 64,
                dxgi_format: 42, // R32_UINT
                is_depth: false,
                srv_index: 10,
                array_size: 1,
                slice: 0,
                mips: 4,
            };
            pool.ensure(&vk, &desc).unwrap();
            let t = pool.get(0x6200).unwrap();
            bindless.write_storage_image(10, t.storage_view, t.array_view).unwrap();
            let (mv, _) = pool.ensure_mip_storage_view(0x6200, 1, 11).unwrap();
            bindless.write_storage_image(11, mv.storage_2d, mv.storage_2da).unwrap();

            let mut m = Module::new();
            let t_void = m.id(); m.global(OP_TYPE_VOID, &[t_void]);
            let t_fn = m.id(); m.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            let t_u32 = m.id(); m.global(OP_TYPE_INT, &[t_u32, 32, 0]);
            let t_v2u = m.id(); m.global(OP_TYPE_VECTOR, &[t_v2u, t_u32, 2]);
            let t_img = m.id(); m.global(OP_TYPE_IMAGE, &[t_img, t_u32, 1, 0, 0, 0, 2, 33]); // 2D storage R32ui
            let t_arr = m.id(); m.global(OP_TYPE_RUNTIME_ARRAY, &[t_arr, t_img]);
            let p_arr = m.id(); m.global(OP_TYPE_POINTER, &[p_arr, SC_UNIFORM_CONSTANT, t_arr]);
            let p_img = m.id(); m.global(OP_TYPE_POINTER, &[p_img, SC_UNIFORM_CONSTANT, t_img]);
            let p_tex = m.id(); m.global(OP_TYPE_POINTER, &[p_tex, 11, t_u32]); // Image = 11
            let t_pc = m.id(); m.global(OP_TYPE_STRUCT, &[t_pc, t_u32]);
            let p_pc = m.id(); m.global(OP_TYPE_POINTER, &[p_pc, SC_PUSH_CONSTANT, t_pc]);
            let p_pc_u = m.id(); m.global(OP_TYPE_POINTER, &[p_pc_u, SC_PUSH_CONSTANT, t_u32]);
            let v_img = m.id(); m.global(OP_VARIABLE, &[p_arr, v_img, SC_UNIFORM_CONSTANT]);
            let v_pc = m.id(); m.global(OP_VARIABLE, &[p_pc, v_pc, SC_PUSH_CONSTANT]);
            let c0 = m.id(); m.global(OP_CONSTANT, &[t_u32, c0, 0]);
            let c1 = m.id(); m.global(OP_CONSTANT, &[t_u32, c1, 1]);
            let cval = m.id(); m.global(OP_CONSTANT, &[t_u32, cval, 0x55]);
            let main = m.id();
            m.pre(OP_CAPABILITY, &[CAP_SHADER]);
            m.pre(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
            m.pre(OP_CAPABILITY, &[31]); // StorageImageArrayDynamicIndexing
            m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            m.entry_point(5, main, &[v_img, v_pc]);
            m.pre(OP_EXECUTION_MODE, &[main, 17, 1, 1, 1]);
            m.ann(OP_DECORATE, &[t_pc, DEC_BLOCK]);
            m.ann(OP_MEMBER_DECORATE, &[t_pc, 0, DEC_OFFSET, 0]);
            m.ann(OP_DECORATE, &[v_img, DEC_DESCRIPTOR_SET, 1]);
            m.ann(OP_DECORATE, &[v_img, DEC_BINDING, 9]);
            m.code(OP_FUNCTION, &[t_void, main, 0, t_fn]);
            let lbl = m.id(); m.code(OP_LABEL, &[lbl]);
            let ps = m.id(); m.code(OP_ACCESS_CHAIN, &[p_pc_u, ps, v_pc, c0]);
            let slot = m.id(); m.code(OP_LOAD, &[t_u32, slot, ps]);
            let xy = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v2u, xy, c0, c0]);
            let ip = m.id(); m.code(OP_ACCESS_CHAIN, &[p_img, ip, v_img, slot]);
            let tp = m.id(); m.code(60, &[p_tex, tp, ip, xy, c0]); // OpImageTexelPointer
            let old = m.id(); m.code(242, &[t_u32, old, tp, c1, c0, cval]); // OpAtomicOr
            m.code(OP_RETURN, &[]);
            m.code(OP_FUNCTION_END, &[]);
            let words = m.finish();
            spirv_val("default_storage_atomic_or", &words);

            let d = &vk.device;
            let sm = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.unwrap();
            let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 }];
            let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&pcr), None) }.unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
            let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) }.unwrap()[0];
            let cp = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None) }.unwrap();
            for slot_val in [10u32, 11u32, 0u32] {
                let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];
                unsafe {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                    pool.init_fresh(cmd);
                    pool.rest_all(cmd);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    let sets = bindless.sets();
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
                    let bytes = slot_val.to_le_bytes();
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                    d.end_command_buffer(cmd).unwrap();
                }
                vk.submit_and_wait(&vk.graphics_queue, cmd).expect("atomic-or dispatch");
                unsafe { d.free_command_buffers(cp, &[cmd]) };
            }
            unsafe {
                d.destroy_command_pool(cp, None);
                d.destroy_pipeline(pipe, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_shader_module(sm, None);
            }
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL errors on default-storage R32_UINT atomic-or: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL warnings on default-storage R32_UINT atomic-or: {msgs:?}");
    }

    /// Live RX 7800 XT Vulkan 1.4 proof (m6 p3m13b, Target 3): a vertex-only (depth/stencil-only,
    /// no fragment stage) graphics pipeline renders depth & stencil, respects dynamic
    /// `VK_DYNAMIC_STATE_DEPTH_BOUNDS` (pass inside range, reject outside range), and validates
    /// with 0 VVL errors and 0 VVL warnings under SyncVal — both in a depth-only dynamic rendering
    /// pass (`colorAttachmentCount = 0`) and in a pass with a bound color attachment (`colorAttachmentCount = 1`).
    #[test]
    fn vulkan_live_vertex_only_depth_stencil_and_depth_bounds() {
        let vk = crate::VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-VsOnlyDepthBounds".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: false,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            // Minimal vertex shader: full-screen triangle at Z = push_constant.user_sgprs[0] (bitcast f32),
            // also writing `Output Location(0)` to ensure VVL is clean even when VS exports an attribute
            // with no fragment shader attached.
            let mut m = Module::new();
            let k = common(&mut m);
            let t_i32 = m.id(); m.global(OP_TYPE_INT, &[t_i32, 32, 1]);
            let p_in_i32 = m.id(); m.global(OP_TYPE_POINTER, &[p_in_i32, SC_INPUT, t_i32]);
            let p_out_v4 = m.id(); m.global(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, k.t_v4]);
            let v_vi = m.id(); m.global(OP_VARIABLE, &[p_in_i32, v_vi, SC_INPUT]);
            let v_pos = m.id(); m.global(OP_VARIABLE, &[p_out_v4, v_pos, SC_OUTPUT]);
            let v_attr = m.id(); m.global(OP_VARIABLE, &[p_out_v4, v_attr, SC_OUTPUT]);
            let c_neg1 = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_neg1, (-1.0f32).to_bits()]);
            let c_pos3 = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_pos3, 3.0f32.to_bits()]);
            let c_one = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_one, 1.0f32.to_bits()]);
            let c_zero = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_zero, 0.0f32.to_bits()]);
            let c_i1 = m.id(); m.global(OP_CONSTANT, &[t_i32, c_i1, 1]);
            let c_i2 = m.id(); m.global(OP_CONSTANT, &[t_i32, c_i2, 2]);
            let t_bool = m.id(); m.global(20, &[t_bool]); // OpTypeBool
            let main = m.id();
            m.pre(OP_CAPABILITY, &[CAP_SHADER]);
            m.pre(OP_CAPABILITY, &[CAP_INT64]);
            m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            m.entry_point(MODEL_VERTEX, main, &[v_vi, v_pos, v_attr, k.var_pc]);
            m.ann(OP_DECORATE, &[v_vi, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
            m.ann(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);
            m.ann(OP_DECORATE, &[v_attr, DEC_LOCATION, 0]);
            m.code(OP_FUNCTION, &[k.t_void, main, 0, k.t_fn]);
            let lbl = m.id(); m.code(OP_LABEL, &[lbl]);
            let vi = m.id(); m.code(OP_LOAD, &[t_i32, vi, v_vi]);
            let is1 = m.id(); m.code(170, &[t_bool, is1, vi, c_i1]); // OpIEqual
            let is2 = m.id(); m.code(170, &[t_bool, is2, vi, c_i2]);
            let x = m.id(); m.code(169, &[k.t_f32, x, is1, c_pos3, c_neg1]); // OpSelect
            let y = m.id(); m.code(169, &[k.t_f32, y, is2, c_pos3, c_neg1]);
            let z_u32 = load_sgpr(&mut m, &k, 0);
            let z = m.id(); m.code(124, &[k.t_f32, z, z_u32]); // OpBitcast
            let pos = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[k.t_v4, pos, x, y, z, c_one]);
            m.code(OP_STORE, &[v_pos, pos]);
            let attr = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[k.t_v4, attr, c_zero, c_zero, c_zero, c_one]);
            m.code(OP_STORE, &[v_attr, attr]);
            m.code(OP_RETURN, &[]);
            m.code(OP_FUNCTION_END, &[]);
            let vs_words = m.finish();
            spirv_val("vs_only_depth_bounds", &vs_words);

            let d = &vk.device;
            let bindless = crate::BindlessResources::new(&vk).expect("bindless");
            let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
            let pcr = [vk::PushConstantRange::default().stage_flags(crate::swapchain::abi_push_stages()).size(ABI_PUSH_CONSTANT_BYTES)];
            let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&pcr), None) }.unwrap();

            let mut state = crate::pipeline::GraphicsState {
                cull_mode: 1,
                depth_enable: true,
                depth_write: true,
                depth_func: 8, // ALWAYS
                stencil_enable: true,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                stencil_front: crate::pipeline::StencilFace { fail: 1, depth_fail: 1, pass: 3, func: 8 }, // REPLACE, ALWAYS
                stencil_back: crate::pipeline::StencilFace { fail: 1, depth_fail: 1, pass: 3, func: 8 },
                depth_bounds: true,
                ..Default::default()
            };
            state.blend = crate::pipeline::BlendState::OPAQUE;

            // Create both a depth-only pipeline (`colors = []`) and a color+depth pipeline (`colors = [R8G8B8A8_UNORM]`).
            let pass_depth_only = crate::pipeline::PassFormats { colors: Vec::new(), depth: vk::Format::D32_SFLOAT_S8_UINT };
            let pass_with_color = crate::pipeline::PassFormats { colors: vec![vk::Format::R8G8B8A8_UNORM], depth: vk::Format::D32_SFLOAT_S8_UINT };
            let pipe_depth_only = crate::pipeline::build_pipeline(d, layout, &pass_depth_only, vk::PrimitiveTopology::TRIANGLE_LIST, &vs_words, &[], None, &state)
                .expect("build VS-only depth-only pipeline");
            let pipe_with_color = crate::pipeline::build_pipeline(d, layout, &pass_with_color, vk::PrimitiveTopology::TRIANGLE_LIST, &vs_words, &[], None, &state)
                .expect("build VS-only color+depth pipeline");

            let mut pool = crate::targets::RenderTargetPool::new(&vk);
            let ds_key = 0xD501u64;
            let rt_key = 0xC001u64;
            pool.ensure(&vk, &crate::RenderTargetDesc { key: ds_key, width: 16, height: 16, dxgi_format: 20, is_depth: true, srv_index: 500, array_size: 1, slice: 0, mips: 1 }).unwrap();
            pool.ensure(&vk, &crate::RenderTargetDesc { key: rt_key, width: 16, height: 16, dxgi_format: 28, is_depth: false, srv_index: 501, array_size: 1, slice: 0, mips: 1 }).unwrap();

            // Host-visible readback buffer (depth 16x16x4 B = 1024 B + stencil 16x16x1 B = 256 B).
            let rb_buf = unsafe {
                d.create_buffer(&vk::BufferCreateInfo::default().size(2048).usage(vk::BufferUsageFlags::TRANSFER_DST), None)
            }
            .unwrap();
            let req = unsafe { d.get_buffer_memory_requirements(rb_buf) };
            let mty = vk
                .find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let rb_mem = unsafe {
                d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mty), None)
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(rb_buf, rb_mem, 0).unwrap() };

            let cp = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None) }.unwrap();
            let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];

            let extent = vk::Extent2D { width: 16, height: 16 };
            let vp = [vk::Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }];
            let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent }];

            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                pool.init_fresh(cmd);
                let ds_img = pool.get(ds_key).unwrap().image;
                let ds_view = pool.get(ds_key).unwrap().view;
                let rt_img = pool.get(rt_key).unwrap().image;
                let rt_view = pool.get(rt_key).unwrap().view;

                // Transition depth -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL, color -> COLOR_ATTACHMENT_OPTIMAL.
                let bars = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL).new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        .image(ds_img)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::GENERAL).new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .image(rt_img)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
                ];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&bars));

                // Pass 1 (depth-only): clear depth=0.5, stencil=0; draw z=0.25 with depth bounds [0.4, 0.6] -> PASSES -> depth=0.25, stencil=0x5A.
                let da1 = vk::RenderingAttachmentInfo::default()
                    .image_view(ds_view).image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.5, stencil: 0 } });
                let ri1 = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).depth_attachment(&da1).stencil_attachment(&da1);
                d.cmd_begin_rendering(cmd, &ri1);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe_depth_only);
                d.cmd_set_viewport(cmd, 0, &vp);
                d.cmd_set_scissor(cmd, 0, &sc);
                d.cmd_set_blend_constants(cmd, &[0.0; 4]);
                d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0x5A);
                d.cmd_set_depth_bounds(cmd, 0.4, 0.6);
                let mut abi1 = AbiPushConstants::default();
                abi1.user_sgprs[0] = 0.25f32.to_bits();
                d.cmd_push_constants(cmd, layout, crate::swapchain::abi_push_stages(), 0, abi1.as_bytes());
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);

                // Sync depth between passes.
                let mid = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS).src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                    .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL).new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .image(ds_img)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&mid));

                // Pass 2 (with color attachment bound): load depth/stencil; draw z=0.80 with narrowed bounds [0.6, 0.9] -> REJECTED (existing depth 0.25 outside [0.6, 0.9])!
                let ca2 = [vk::RenderingAttachmentInfo::default()
                    .image_view(rt_view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                let da2 = vk::RenderingAttachmentInfo::default()
                    .image_view(ds_view).image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
                let ri2 = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&ca2).depth_attachment(&da2).stencil_attachment(&da2);
                d.cmd_begin_rendering(cmd, &ri2);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe_with_color);
                d.cmd_set_viewport(cmd, 0, &vp);
                d.cmd_set_scissor(cmd, 0, &sc);
                d.cmd_set_blend_constants(cmd, &[0.0; 4]);
                d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xA5);
                d.cmd_set_depth_bounds(cmd, 0.6, 0.9);
                let mut abi2 = AbiPushConstants::default();
                abi2.user_sgprs[0] = 0.80f32.to_bits();
                d.cmd_push_constants(cmd, layout, crate::swapchain::abi_push_stages(), 0, abi2.as_bytes());
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);

                // Copy depth & stencil to readback buffer.
                let to_src = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS).src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL).new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(ds_img)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
                let copy_d = [vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                let copy_s = [vk::BufferImageCopy::default()
                    .buffer_offset(1024)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                d.cmd_copy_image_to_buffer(cmd, ds_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &copy_d);
                d.cmd_copy_image_to_buffer(cmd, ds_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &copy_s);
                d.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).expect("submit VS-only depth/stencil test");

            let ptr = unsafe { d.map_memory(rb_mem, 0, 2048, vk::MemoryMapFlags::empty()) }.unwrap() as *const u8;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, 2048) }.to_vec();
            unsafe { d.unmap_memory(rb_mem) };

            let center_depth = f32::from_le_bytes(bytes[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4].try_into().unwrap());
            let center_stencil = bytes[1024 + 8 * 16 + 8];
            assert!((center_depth - 0.25).abs() < 1e-4, "expected depth=0.25 (pass 1 passed, pass 2 rejected by depth bounds), got {center_depth}");
            assert_eq!(center_stencil, 0x5A, "expected stencil=0x5A (pass 1 passed, pass 2 rejected by depth bounds), got {center_stencil:#x}");

            unsafe {
                d.free_command_buffers(cp, &[cmd]);
                d.destroy_command_pool(cp, None);
                d.destroy_pipeline(pipe_depth_only, None);
                d.destroy_pipeline(pipe_with_color, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_buffer(rb_buf, None);
                d.free_memory(rb_mem, None);
            }
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL errors on VS-only depth/stencil + depth bounds: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL warnings on VS-only depth/stencil + depth bounds: {msgs:?}");
    }

    /// Z7 (m6 p3m14a): `inject_early_fragment_tests` inserts `OpExecutionMode <entry> EarlyFragmentTests`,
    /// validates cleanly with `spirv-val --target-env vulkan1.4`, avoids duplicate insertion, and
    /// skips modules that already declare `DepthReplacing`.
    #[test]
    fn inject_early_fragment_tests_spirv_val() {
        // Minimal valid fragment shader exporting Location 0.
        let make_fs = |depth_replacing: bool| -> Vec<u32> {
            let mut m = Module::new();
            let t_void = m.id(); m.global(OP_TYPE_VOID, &[t_void]);
            let t_fn = m.id(); m.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            let t_f32 = m.id(); m.global(OP_TYPE_FLOAT, &[t_f32, 32]);
            let t_v4 = m.id(); m.global(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
            let p_out = m.id(); m.global(OP_TYPE_POINTER, &[p_out, SC_OUTPUT, t_v4]);
            let v_out = m.id(); m.global(OP_VARIABLE, &[p_out, v_out, SC_OUTPUT]);
            let c1 = m.id(); m.global(OP_CONSTANT, &[t_f32, c1, 1.0f32.to_bits()]);
            let main = m.id();
            m.pre(OP_CAPABILITY, &[CAP_SHADER]);
            m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            m.entry_point(MODEL_FRAGMENT, main, &[v_out]);
            m.pre(OP_EXECUTION_MODE, &[main, MODE_ORIGIN_UPPER_LEFT]);
            if depth_replacing {
                m.pre(OP_EXECUTION_MODE, &[main, 12]); // DepthReplacing
            }
            m.ann(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);
            m.code(OP_FUNCTION, &[t_void, main, 0, t_fn]);
            let lbl = m.id(); m.code(OP_LABEL, &[lbl]);
            let col = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[t_v4, col, c1, c1, c1, c1]);
            m.code(OP_STORE, &[v_out, col]);
            m.code(OP_RETURN, &[]);
            m.code(OP_FUNCTION_END, &[]);
            m.finish()
        };

        let fs = make_fs(false);
        spirv_val("fs_base_before_earlyz", &fs);
        let patched = crate::pipeline::inject_early_fragment_tests(&fs).expect("should inject EarlyFragmentTests");
        assert_eq!(patched.len(), fs.len() + 3);
        spirv_val("fs_injected_earlyz", &patched);
        // Second pass must NOT duplicate the execution mode.
        assert!(crate::pipeline::inject_early_fragment_tests(&patched).is_none());

        // DepthReplacing module must NOT be patched (incompatible in Vulkan 1.4 SPIR-V).
        let fs_depth = make_fs(true);
        assert!(crate::pipeline::inject_early_fragment_tests(&fs_depth).is_none());
    }

    /// Z9 (m6 p3m14a): Live RX 7800 XT Vulkan 1.4 VVL + SyncVal test proving real occlusion
    /// queries (`VkQueryPool(OCCLUSION)`, `vkCmdResetQueryPool` outside pass, `vkCmdBeginQuery` /
    /// `vkCmdEndQuery` inside dynamic rendering, `vkCmdCopyQueryPoolResults` with 64-bit wait +
    /// Sync2 barriers) write exact passing pixel count (`256`) on a drawn 16x16 quad and `0` on
    /// a depth-rejected quad, with 0 VVL errors and 0 VVL warnings.
    #[test]
    fn vulkan_live_occlusion_query_drawn_vs_depth_rejected() {
        let vk = crate::VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-OcclusionQuery".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: false,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            // Fullscreen triangle VS with Z from push_constant.user_sgprs[0].
            let mut m = Module::new();
            let k = common(&mut m);
            let t_i32 = m.id(); m.global(OP_TYPE_INT, &[t_i32, 32, 1]);
            let p_in_i32 = m.id(); m.global(OP_TYPE_POINTER, &[p_in_i32, SC_INPUT, t_i32]);
            let p_out_v4 = m.id(); m.global(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, k.t_v4]);
            let v_vi = m.id(); m.global(OP_VARIABLE, &[p_in_i32, v_vi, SC_INPUT]);
            let v_pos = m.id(); m.global(OP_VARIABLE, &[p_out_v4, v_pos, SC_OUTPUT]);
            let c_neg1 = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_neg1, (-1.0f32).to_bits()]);
            let c_pos3 = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_pos3, 3.0f32.to_bits()]);
            let c_one = m.id(); m.global(OP_CONSTANT, &[k.t_f32, c_one, 1.0f32.to_bits()]);
            let c_i1 = m.id(); m.global(OP_CONSTANT, &[t_i32, c_i1, 1]);
            let c_i2 = m.id(); m.global(OP_CONSTANT, &[t_i32, c_i2, 2]);
            let t_bool = m.id(); m.global(20, &[t_bool]);
            let main = m.id();
            m.pre(OP_CAPABILITY, &[CAP_SHADER]);
            m.pre(OP_CAPABILITY, &[CAP_INT64]);
            m.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            m.entry_point(MODEL_VERTEX, main, &[v_vi, v_pos, k.var_pc]);
            m.ann(OP_DECORATE, &[v_vi, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
            m.ann(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);
            m.code(OP_FUNCTION, &[k.t_void, main, 0, k.t_fn]);
            let lbl = m.id(); m.code(OP_LABEL, &[lbl]);
            let vi = m.id(); m.code(OP_LOAD, &[t_i32, vi, v_vi]);
            let is1 = m.id(); m.code(170, &[t_bool, is1, vi, c_i1]);
            let is2 = m.id(); m.code(170, &[t_bool, is2, vi, c_i2]);
            let x = m.id(); m.code(169, &[k.t_f32, x, is1, c_pos3, c_neg1]);
            let y = m.id(); m.code(169, &[k.t_f32, y, is2, c_pos3, c_neg1]);
            let z_u32 = load_sgpr(&mut m, &k, 0);
            let z = m.id(); m.code(124, &[k.t_f32, z, z_u32]);
            let pos = m.id(); m.code(OP_COMPOSITE_CONSTRUCT, &[k.t_v4, pos, x, y, z, c_one]);
            m.code(OP_STORE, &[v_pos, pos]);
            m.code(OP_RETURN, &[]);
            m.code(OP_FUNCTION_END, &[]);
            let vs_words = m.finish();
            spirv_val("occ_vs", &vs_words);

            let mut fm = Module::new();
            let t_void = fm.id(); fm.global(OP_TYPE_VOID, &[t_void]);
            let t_fn = fm.id(); fm.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
            let t_f32 = fm.id(); fm.global(OP_TYPE_FLOAT, &[t_f32, 32]);
            let t_v4 = fm.id(); fm.global(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
            let p_out = fm.id(); fm.global(OP_TYPE_POINTER, &[p_out, SC_OUTPUT, t_v4]);
            let v_out = fm.id(); fm.global(OP_VARIABLE, &[p_out, v_out, SC_OUTPUT]);
            let c1 = fm.id(); fm.global(OP_CONSTANT, &[t_f32, c1, 1.0f32.to_bits()]);
            let fmain = fm.id();
            fm.pre(OP_CAPABILITY, &[CAP_SHADER]);
            fm.pre(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
            fm.entry_point(MODEL_FRAGMENT, fmain, &[v_out]);
            fm.pre(OP_EXECUTION_MODE, &[fmain, MODE_ORIGIN_UPPER_LEFT]);
            fm.ann(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);
            fm.code(OP_FUNCTION, &[t_void, fmain, 0, t_fn]);
            let flbl = fm.id(); fm.code(OP_LABEL, &[flbl]);
            let col = fm.id(); fm.code(OP_COMPOSITE_CONSTRUCT, &[t_v4, col, c1, c1, c1, c1]);
            fm.code(OP_STORE, &[v_out, col]);
            fm.code(OP_RETURN, &[]);
            fm.code(OP_FUNCTION_END, &[]);
            let fs_words = fm.finish();
            spirv_val("occ_fs", &fs_words);

            let d = &vk.device;
            let bindless = crate::BindlessResources::new(&vk).expect("bindless");
            let set_layouts = [bindless.set0_layout(), bindless.set1_layout()];
            let pcr = [vk::PushConstantRange::default().stage_flags(crate::swapchain::abi_push_stages()).size(ABI_PUSH_CONSTANT_BYTES)];
            let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&pcr), None) }.unwrap();

            let mut state = crate::pipeline::GraphicsState {
                cull_mode: 1,
                depth_enable: true,
                depth_write: true,
                depth_func: 2, // LESS
                ..Default::default()
            };
            state.blend = crate::pipeline::BlendState::OPAQUE;
            let pass = crate::pipeline::PassFormats { colors: vec![vk::Format::R8G8B8A8_UNORM], depth: vk::Format::D32_SFLOAT_S8_UINT };
            let pipe = crate::pipeline::build_pipeline(d, layout, &pass, vk::PrimitiveTopology::TRIANGLE_LIST, &vs_words, &fs_words, None, &state)
                .expect("build occlusion pipeline");

            let mut pool = crate::targets::RenderTargetPool::new(&vk);
            let (rt_key, ds_key) = (0xA101u64, 0xA102u64);
            pool.ensure(&vk, &crate::RenderTargetDesc { key: rt_key, width: 16, height: 16, dxgi_format: 28, is_depth: false, srv_index: 510, array_size: 1, slice: 0, mips: 1 }).unwrap();
            pool.ensure(&vk, &crate::RenderTargetDesc { key: ds_key, width: 16, height: 16, dxgi_format: 20, is_depth: true, srv_index: 511, array_size: 1, slice: 0, mips: 1 }).unwrap();

            let qpool = unsafe {
                d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::OCCLUSION).query_count(4), None)
            }
            .unwrap();
            let dst_buf = unsafe {
                d.create_buffer(&vk::BufferCreateInfo::default().size(64).usage(vk::BufferUsageFlags::TRANSFER_DST), None)
            }
            .unwrap();
            let req = unsafe { d.get_buffer_memory_requirements(dst_buf) };
            let mty = vk
                .find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let dst_mem = unsafe {
                d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mty), None)
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(dst_buf, dst_mem, 0).unwrap() };

            let cp = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None) }.unwrap();
            let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];
            let extent = vk::Extent2D { width: 16, height: 16 };
            let vp = [vk::Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }];
            let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent }];
            let qflags = if vk.caps.has_occlusion_query_precise { vk::QueryControlFlags::PRECISE } else { vk::QueryControlFlags::empty() };

            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                pool.init_fresh(cmd);
                // Reset query pool OUTSIDE render pass.
                d.cmd_reset_query_pool(cmd, qpool, 0, 4);
                pool.clear_color(cmd, rt_key, 0, [0; 4], &[]);
                pool.clear_depth(cmd, ds_key, 0, 3, 0.5, 0, &[]);

                pool.get_mut(rt_key).unwrap().transition(d, cmd, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                pool.get_mut(ds_key).unwrap().transition(d, cmd, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(pool.get(rt_key).unwrap().view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let da = vk::RenderingAttachmentInfo::default()
                    .image_view(pool.get(ds_key).unwrap().view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let ri = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&ca).depth_attachment(&da).stencil_attachment(&da);
                d.cmd_begin_rendering(cmd, &ri);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_set_viewport(cmd, 0, &vp);
                d.cmd_set_scissor(cmd, 0, &sc);
                d.cmd_set_blend_constants(cmd, &[0.0; 4]);
                d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);

                // Query 0: quad at z = 0.25 (< 0.5) -> all 16*16 = 256 pixels pass and write depth 0.25.
                d.cmd_begin_query(cmd, qpool, 0, qflags);
                let mut abi0 = AbiPushConstants::default();
                abi0.user_sgprs[0] = 0.25f32.to_bits();
                d.cmd_push_constants(cmd, layout, crate::swapchain::abi_push_stages(), 0, abi0.as_bytes());
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_query(cmd, qpool, 0);

                // Query 1: quad at z = 0.80 (> 0.25) -> all pixels depth-rejected -> 0 passing pixels.
                d.cmd_begin_query(cmd, qpool, 1, qflags);
                let mut abi1 = AbiPushConstants::default();
                abi1.user_sgprs[0] = 0.80f32.to_bits();
                d.cmd_push_constants(cmd, layout, crate::swapchain::abi_push_stages(), 0, abi1.as_bytes());
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_query(cmd, qpool, 1);

                d.cmd_end_rendering(cmd);

                // Resolve queries outside render pass with Sync2 barrier.
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
                d.cmd_copy_query_pool_results(
                    cmd,
                    qpool,
                    0,
                    2,
                    dst_buf,
                    0,
                    8,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
                d.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).expect("submit occlusion query test");

            let ptr = unsafe { d.map_memory(dst_mem, 0, 16, vk::MemoryMapFlags::empty()) }.unwrap() as *const u64;
            let res = unsafe { [std::ptr::read_volatile(ptr), std::ptr::read_volatile(ptr.add(1))] };
            unsafe { d.unmap_memory(dst_mem) };
            assert!(res[0] > 0, "expected non-zero passing pixel count on drawn quad, got {}", res[0]);
            if vk.caps.has_occlusion_query_precise {
                assert_eq!(res[0], 256, "expected exact 16x16=256 samples passed with PRECISE, got {}", res[0]);
            }
            assert_eq!(res[1], 0, "expected 0 passing pixels on depth-rejected quad, got {}", res[1]);

            unsafe {
                d.free_command_buffers(cp, &[cmd]);
                d.destroy_command_pool(cp, None);
                d.destroy_query_pool(qpool, None);
                d.destroy_pipeline(pipe, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_buffer(dst_buf, None);
                d.free_memory(dst_mem, None);
            }
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL errors on occlusion query test: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL warnings on occlusion query test: {msgs:?}");
    }

    /// Z13 (m6 p3m14a): Live RX 7800 XT Vulkan 1.4 VVL + SyncVal test proving partial-rect
    /// `RenderTargetPool::clear_color` and `clear_depth` clear ONLY the specified sub-rectangle
    /// `[4, 4, 12, 12]` while preserving pixels outside it, with 0 VVL errors and 0 VVL warnings.
    #[test]
    fn vulkan_live_partial_rect_clear_color_and_depth() {
        let vk = crate::VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-PartialRectClear".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_presentation: false,
            ..Default::default()
        })
        .expect("VkContext");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let d = &vk.device;
            let mut pool = crate::targets::RenderTargetPool::new(&vk);
            let (rt_key, ds_key) = (0xB201u64, 0xB202u64);
            pool.ensure(&vk, &crate::RenderTargetDesc { key: rt_key, width: 16, height: 16, dxgi_format: 28, is_depth: false, srv_index: 520, array_size: 1, slice: 0, mips: 1 }).unwrap();
            pool.ensure(&vk, &crate::RenderTargetDesc { key: ds_key, width: 16, height: 16, dxgi_format: 20, is_depth: true, srv_index: 521, array_size: 1, slice: 0, mips: 1 }).unwrap();

            // Readback buffer: 1024 B RGBA8 + 1024 B D32F + 256 B S8 = 2304 B.
            let rb_buf = unsafe {
                d.create_buffer(&vk::BufferCreateInfo::default().size(4096).usage(vk::BufferUsageFlags::TRANSFER_DST), None)
            }
            .unwrap();
            let req = unsafe { d.get_buffer_memory_requirements(rb_buf) };
            let mty = vk
                .find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let rb_mem = unsafe {
                d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mty), None)
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(rb_buf, rb_mem, 0).unwrap() };

            let cp = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None) }.unwrap();
            let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];

            let red = [1.0f32, 0.0, 0.0, 1.0].map(f32::to_bits);
            let green = [0.0f32, 1.0, 0.0, 1.0].map(f32::to_bits);
            let sub_rect = [[4i32, 4, 12, 12]];

            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                pool.init_fresh(cmd);
                // Full clears first.
                assert!(!pool.clear_color(cmd, rt_key, 0, red, &[]));
                assert!(!pool.clear_depth(cmd, ds_key, 0, 3, 0.25, 0x11, &[]));
                // Partial-rect clears over [4..12, 4..12].
                assert!(pool.clear_color(cmd, rt_key, 0, green, &sub_rect));
                assert!(pool.clear_depth(cmd, ds_key, 0, 3, 0.75, 0x77, &sub_rect));

                pool.get_mut(rt_key).unwrap().transition(d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                pool.get_mut(ds_key).unwrap().transition(d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let copy_c = [vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                let copy_d = [vk::BufferImageCopy::default()
                    .buffer_offset(1024)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                let copy_s = [vk::BufferImageCopy::default()
                    .buffer_offset(2048)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                d.cmd_copy_image_to_buffer(cmd, pool.get(rt_key).unwrap().image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &copy_c);
                d.cmd_copy_image_to_buffer(cmd, pool.get(ds_key).unwrap().image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &copy_d);
                d.cmd_copy_image_to_buffer(cmd, pool.get(ds_key).unwrap().image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &copy_s);
                d.end_command_buffer(cmd).unwrap();
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd).expect("submit partial-rect clear test");

            let ptr = unsafe { d.map_memory(rb_mem, 0, 2304, vk::MemoryMapFlags::empty()) }.unwrap() as *const u8;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, 2304) }.to_vec();
            unsafe { d.unmap_memory(rb_mem) };

            let px_out = &bytes[(1 * 16 + 1) * 4..(1 * 16 + 1) * 4 + 4];
            let px_in = &bytes[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
            assert_eq!(px_out, &[255, 0, 0, 255], "outside rect should stay red");
            assert_eq!(px_in, &[0, 255, 0, 255], "inside rect should be cleared to green");

            let d_out = f32::from_le_bytes(bytes[1024 + (1 * 16 + 1) * 4..1024 + (1 * 16 + 1) * 4 + 4].try_into().unwrap());
            let d_in = f32::from_le_bytes(bytes[1024 + (8 * 16 + 8) * 4..1024 + (8 * 16 + 8) * 4 + 4].try_into().unwrap());
            assert!((d_out - 0.25).abs() < 1e-4, "outside rect depth should stay 0.25, got {d_out}");
            assert!((d_in - 0.75).abs() < 1e-4, "inside rect depth should be cleared to 0.75, got {d_in}");

            assert_eq!(bytes[2048 + 1 * 16 + 1], 0x11, "outside rect stencil should stay 0x11");
            assert_eq!(bytes[2048 + 8 * 16 + 8], 0x77, "inside rect stencil should be cleared to 0x77");

            unsafe {
                d.free_command_buffers(cp, &[cmd]);
                d.destroy_command_pool(cp, None);
                d.destroy_buffer(rb_buf, None);
                d.free_memory(rb_mem, None);
            }
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL errors on partial-rect clear test: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL warnings on partial-rect clear test: {msgs:?}");
    }

    #[test]
    fn register_target_mip_uav_tracks_storage_target_and_multimip_depth_sync() {
        use super::win32::*;
        use crate::{RenderTargetDesc, VkConfig, VkContext, VkPresenter};
        use std::ptr::{null, null_mut};

        let hinst = unsafe { GetModuleHandleW(null()) };
        let class = wide("HamletM7V2MipUavTest");
        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: 0,
            wnd_proc,
            cls_extra: 0,
            wnd_extra: 0,
            instance: hinst,
            icon: null_mut(),
            cursor: null_mut(),
            background: null_mut(),
            menu_name: null(),
            class_name: class.as_ptr(),
            icon_sm: null_mut(),
        };
        assert_ne!(unsafe { RegisterClassExW(&wc) }, 0, "RegisterClassExW");
        let title = wide("Hamlet M7V2 MipUAV");
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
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
            app_name: "Hamlet-M7V2-MipUav".to_string(),
            enable_presentation: true,
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");

            // 1. Registering ONLY mip 1 via `register_target_mip_uav` must still track the target
            //    in `storage_targets` so compute dispatches transition it to `GENERAL`.
            let mip_only = RenderTargetDesc {
                key: 0x7001,
                width: 64,
                height: 64,
                dxgi_format: 41, // R32_FLOAT
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 50,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 4,
            };
            assert_eq!(presenter.storage_target_count(), 0);
            presenter
                .register_target_mip_uav(&vk, &mip_only, 1, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 51)
                .expect("register_target_mip_uav");
            assert_eq!(presenter.storage_target_count(), 1, "mip-only UAV must be tracked in storage_targets");

            // 2. Multi-mip depth target (mips=4) + DEPTH_STORAGE_TAG stand-in (mips=4) synced both ways.
            let depth_key = 0x7010u64;
            let depth_desc = RenderTargetDesc {
                key: depth_key,
                width: 64,
                height: 64,
                dxgi_format: 19, // R32G8X24_TYPELESS / D32_SFLOAT_S8_UINT
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 52,
                is_depth: true,
                array_size: 1,
                slice: 0,
                mips: 4,
            };
            let storage_desc = RenderTargetDesc {
                key: depth_key | crate::DEPTH_STORAGE_TAG,
                width: 64,
                height: 64,
                dxgi_format: 41, // R32_FLOAT
                srv_index: 0,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 4,
            };
            presenter.register_target(&vk, &depth_desc).expect("depth target");
            presenter
                .register_storage_target(&vk, &storage_desc, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 53)
                .expect("depth storage stand-in");
            presenter
                .register_target_mip_uav(&vk, &storage_desc, 1, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 54)
                .expect("depth storage mip 1 UAV");

            let frame = RecordedFrame {
                cmds: vec![
                    RecordedCmd::ClearDepthStencil { target: depth_desc, flags: 3, depth: 0.5, stencil: 0, rects: Vec::new() },
                    RecordedCmd::SyncDepthStorage { depth: depth_key, to_storage: true },
                    RecordedCmd::SyncDepthStorage { depth: depth_key, to_storage: false },
                ],
                ..Default::default()
            };
            let presented = presenter.present_frame(&vk, &frame).expect("present multi-mip SyncDepthStorage");
            assert_eq!(presented, 1);
            unsafe { vk.device.device_wait_idle().unwrap() };
        }
        unsafe { DestroyWindow(hwnd) };
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "0 VVL/SyncVal errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "0 VVL/SyncVal warnings: {msgs:?}");
    }
}
