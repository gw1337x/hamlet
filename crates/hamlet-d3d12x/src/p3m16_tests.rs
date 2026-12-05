//! Milestone 6 Phase 3M-16 unit tests:
//! - Target 1: `Vop3Interp` packed-`2x f16` `Param(n)` producer unpacking (`VS` and `MeshEXT`),
//!   collision-free overflow `Location` assignment (`compute_f16_params`), `attrchan >= 2`
//!   fragment interpolation, and `spirv-val --target-env vulkan1.4` verification.
//! - Target 2: GFX10 pipeline packet decoding (`SPI_SHADER_COL_FORMAT == 0`, `CB_COLOR_CONTROL`
//!   `MODE == 0` / `ROP3 == 0xAA`, `CB_SHADER_MASK == 0`, `DB_DEPTH_CONTROL` bit 31,
//!   `PA_SU_SC_MODE_CNTL` `cull-both` & `POLY_MODE`, `PA_CL_CLIP_CNTL` `DX_RASTERIZATION_KILL`,
//!   AMD blend factors 15..=20) and `GraphicsState` serialization round-trip.
//! - Target 3: `Rehydrate` 2048-leaf SoA chunking (`stride = 0x20000`), 64-node interior band
//!   chunking (`stride = 64 * node_sz`), non-zero `[23:0]` interior node headers, and exact
//!   idempotency guard.

use crate::bvh::{
    BVH_INVALID_NODE, CachedGeom, DEHYDRATED_BLAS_MAGIC, GeomDescSnapshot,
    compute_parents_base_off, rehydrate_blas_slice_with_trailer,
};
use crate::gpu::{blend_from_packet_at, deserialized_state, ngg_state};
use crate::native_compile::{compile_native_mesh_at, compile_native_pair_at};
use crate::services::RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
use hamlet_ir::compute_f16_params;
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{
    ExpTarget, Inst, InterpOp, Operand, ScalarAlu1Op, ScalarDst, SoppHintOp, VectorAlu1Op,
    Vop3InterpOp,
};
use hamlet_spv::validate_spirv;
use hamlet_vk::{BlendState, GraphicsState};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn assemble_bytes(insts: Vec<Inst>) -> Vec<u8> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish().into_iter().flat_map(u32::to_le_bytes).collect()
}

fn assemble_words(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

/// Collect `(storage_class, location)` pairs for interface variables in a SPIR-V module.
fn spirv_locations(words: &[u32]) -> BTreeMap<u32, BTreeSet<u32>> {
    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const DEC_LOCATION: u32 = 30;
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut var_loc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_VARIABLE && len >= 4 {
            var_sc.insert(words[i + 2], words[i + 3]);
        } else if op == OP_DECORATE && len >= 4 && words[i + 2] == DEC_LOCATION {
            var_loc.insert(words[i + 1], words[i + 3]);
        }
        i += len.max(1);
    }
    let mut out: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for (id, loc) in var_loc {
        if let Some(&sc) = var_sc.get(&id) {
            out.entry(sc).or_default().insert(loc);
        }
    }
    out
}

/// Return true if SPIR-V module invokes `GLSL.std.450` `UnpackHalf2x16` (ext inst 58).
fn has_unpack_half_2x16(words: &[u32]) -> bool {
    const OP_EXT_INST: u16 = 12;
    const GLSL_UNPACK_HALF_2X16: u32 = 62;
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_EXT_INST && len >= 5 && words[i + 4] == GLSL_UNPACK_HALF_2X16 {
            return true;
        }
        i += len.max(1);
    }
    false
}

fn make_vop3_interp_ps_insts(attr: u8, include_hi: bool) -> Vec<Inst> {
    let mut insts = Vec::new();
    let max_ch = if include_hi { 4 } else { 2 };
    for ch in 0..max_ch {
        for &high in &[false, true] {
            let tmp = 10 + ch * 2 + u8::from(high);
            let dst = 2 + ch;
            insts.push(Inst::Vop3Interp {
                op: Vop3InterpOp::P1llF16,
                vdst: tmp,
                attr,
                attrchan: ch,
                high,
                src: Operand::Vgpr(0),
                src2: Operand::Vgpr(0),
                clamp: false,
                abs_mask: 0,
                neg_mask: 0,
                op_sel: 0,
            });
            insts.push(Inst::Vop3Interp {
                op: Vop3InterpOp::P2F16,
                vdst: dst,
                attr,
                attrchan: ch,
                high,
                src: Operand::Vgpr(1),
                src2: Operand::Vgpr(tmp),
                clamp: false,
                abs_mask: 0,
                neg_mask: 0,
                op_sel: if high { 8 } else { 0 },
            });
        }
    }
    insts.push(Inst::Exp {
        target: ExpTarget::Mrt(0),
        en: 0xF,
        compr: true,
        done: true,
        vm: false,
        vsrc: [2, if include_hi { 4 } else { 3 }, 0, 0],
    });
    insts
}

// ---------------------------------------------------------------------------------------------
// Target 1: Vop3Interp packed-f16 Param(n) exports & collision-free Location assignment
// ---------------------------------------------------------------------------------------------

#[test]
fn t1_compute_f16_params_collision_avoidance() {
    // Low-only attr (attrchan 0..1): needs no overflow Location (`None`).
    let vs_lo = assemble_words(vec![
        Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: false, vm: false, vsrc: [0, 1, 2, 3] },
        Inst::Exp { target: ExpTarget::Param(5), en: 0x3, compr: false, done: true, vm: false, vsrc: [4, 5, 0, 0] },
    ]);
    let ps_lo = assemble_words(make_vop3_interp_ps_insts(5, false));
    let m_lo = compute_f16_params(&vs_lo, &ps_lo);
    assert_eq!(m_lo.get(&5), Some(&None));

    // Full 4-channel attr (attrchan 0..3): prefers 16 + attr = 21 when free.
    let ps_hi = assemble_words(make_vop3_interp_ps_insts(5, true));
    let m_hi = compute_f16_params(&vs_lo, &ps_hi);
    assert_eq!(m_hi.get(&5), Some(&Some(21)));

    // Collision case: PS has f32 attr=20 and packed-f16 attr=4 with attrchan >= 2
    // (16 + 4 = 20 is occupied by f32 attr=20); producer also exports Param(16).
    let vs_col = assemble_words(vec![
        Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: false, vm: false, vsrc: [0, 1, 2, 3] },
        Inst::Exp { target: ExpTarget::Param(4), en: 0xF, compr: false, done: false, vm: false, vsrc: [4, 5, 6, 7] },
        Inst::Exp { target: ExpTarget::Param(16), en: 0xF, compr: false, done: false, vm: false, vsrc: [4, 5, 6, 7] },
        Inst::Exp { target: ExpTarget::Param(20), en: 0xF, compr: false, done: true, vm: false, vsrc: [4, 5, 6, 7] },
    ]);
    let mut ps_col_insts = make_vop3_interp_ps_insts(4, true);
    ps_col_insts.insert(
        0,
        Inst::Vintrp { op: InterpOp::P1F32, vdst: 20, vsrc: 0, attr: 20, attrchan: 0 },
    );
    let ps_col = assemble_words(ps_col_insts);
    let m_col = compute_f16_params(&vs_col, &ps_col);
    let hi_loc = m_col.get(&4).copied().flatten().expect("must assign collision-free hi location");
    assert_ne!(hi_loc, 4);
    assert_ne!(hi_loc, 16);
    assert_ne!(hi_loc, 20);
    assert!(hi_loc < 32);
}

#[test]
fn t1_vop3_interp_vs_and_mesh_pairs_spirv_val() {
    const SC_INPUT: u32 = 1;
    const SC_OUTPUT: u32 = 3;

    let ps_bytes = assemble_bytes(make_vop3_interp_ps_insts(5, true));

    // --- Vertex + Pixel pair ---
    let vs_bytes = assemble_bytes(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x3F80_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 4, src0: Operand::Literal(0x3C00_3800) }, // (0.5h, 1.0h)
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 5, src0: Operand::Literal(0x4000_BC00) }, // (-1.0h, 2.0h)
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 6, src0: Operand::Literal(0x4200_4400) }, // (4.0h, 3.0h)
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 7, src0: Operand::Literal(0x0000_3C00) }, // (1.0h, 0.0h)
        Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: false, vm: false, vsrc: [1, 1, 1, 1] },
        Inst::Exp { target: ExpTarget::Param(5), en: 0xF, compr: false, done: true, vm: false, vsrc: [4, 5, 6, 7] },
    ]);
    let (vs_spv, ps_spv) = compile_native_pair_at(&vs_bytes, &ps_bytes, None, None).expect("compile VS+PS");
    validate_spirv(&vs_spv).expect("spirv-val VS");
    validate_spirv(&ps_spv).expect("spirv-val PS");
    assert!(has_unpack_half_2x16(&vs_spv), "VS must unpack packed-f16 Param(5) via UnpackHalf2x16");
    let vs_out = spirv_locations(&vs_spv).remove(&SC_OUTPUT).unwrap_or_default();
    let ps_in = spirv_locations(&ps_spv).remove(&SC_INPUT).unwrap_or_default();
    assert!(vs_out.contains(&5) && vs_out.contains(&21), "VS out={vs_out:?}");
    assert!(ps_in.contains(&5) && ps_in.contains(&21), "PS in={ps_in:?}");

    // --- Mesh + Pixel pair ---
    let gs_bytes = assemble_bytes(vec![
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::M0, src0: Operand::Literal(0x1003) }, // m0 = 3 verts, 1 prim
        Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 }, // GS_ALLOC_REQ
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x3F80_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::Literal(0x0002_0400) }, // prim (0, 1, 2)
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 4, src0: Operand::Literal(0x3C00_3800) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 5, src0: Operand::Literal(0x4000_BC00) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 6, src0: Operand::Literal(0x4200_4400) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 7, src0: Operand::Literal(0x0000_3C00) },
        Inst::Exp { target: ExpTarget::Prim, en: 0x1, compr: false, done: false, vm: false, vsrc: [2, 0, 0, 0] },
        Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: false, vm: false, vsrc: [1, 1, 1, 1] },
        Inst::Exp { target: ExpTarget::Param(5), en: 0xF, compr: false, done: true, vm: false, vsrc: [4, 5, 6, 7] },
    ]);
    let (ms_spv, mps_spv) = compile_native_mesh_at(&gs_bytes, &ps_bytes, (0, 0), None, None).expect("compile Mesh+PS");
    validate_spirv(&ms_spv).expect("spirv-val Mesh");
    validate_spirv(&mps_spv).expect("spirv-val Mesh PS");
    assert!(has_unpack_half_2x16(&ms_spv), "Mesh must unpack packed-f16 Param(5) via UnpackHalf2x16");
    let ms_out = spirv_locations(&ms_spv).remove(&SC_OUTPUT).unwrap_or_default();
    let mps_in = spirv_locations(&mps_spv).remove(&SC_INPUT).unwrap_or_default();
    assert!(ms_out.contains(&5) && ms_out.contains(&21), "Mesh out={ms_out:?}");
    assert!(mps_in.contains(&5) && mps_in.contains(&21), "Mesh PS in={mps_in:?}");

    // If the cached glass forward Mesh+PS pair is available locally, validate it end-to-end too.
    let code_dir = Path::new(r"D:\gw\hamlet\runtime-data\m6p3h\cache\v1\code");
    let gs_path = code_dir.join("1dfa88c71c4de814.bin");
    let ps_path = code_dir.join("4fe96df2d65449cc.bin");
    if let (Ok(gs_real), Ok(ps_real)) = (std::fs::read(&gs_path), std::fs::read(&ps_path)) {
        let (ms_real, ps_real_spv) =
            compile_native_mesh_at(&gs_real, &ps_real, (0, 0), None, None).expect("compile real Mesh+PS");
        validate_spirv(&ms_real).expect("spirv-val real Mesh 1dfa88c71c4de814");
        validate_spirv(&ps_real_spv).expect("spirv-val real PS 4fe96df2d65449cc");
        assert!(has_unpack_half_2x16(&ms_real));
        let real_out = spirv_locations(&ms_real).remove(&SC_OUTPUT).unwrap_or_default();
        let real_in = spirv_locations(&ps_real_spv).remove(&SC_INPUT).unwrap_or_default();
        assert!(real_in.is_subset(&real_out), "PS inputs {real_in:?} must be subset of MS outputs {real_out:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// Target 2: GFX10 pipeline packet decoding & GraphicsState round-trip
// ---------------------------------------------------------------------------------------------

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u24_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off] = (v & 0xFF) as u8;
    buf[off + 1] = ((v >> 8) & 0xFF) as u8;
    buf[off + 2] = ((v >> 16) & 0xFF) as u8;
}

fn put_f32(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn make_real_vs_packet() -> Vec<u8> {
    let mut pkt = vec![0u8; 388];
    put_u32(&mut pkt, 0x00, 0x4005_D808); // real PM4 header
    put_u32(&mut pkt, 0x70, 0x0000_0004); // SPI_SHADER_COL_FORMAT = FP16_ABGR on RT0
    put_u32(&mut pkt, 0x78, 0x0000_000F); // CB_TARGET_MASK = RT0 RGBA
    put_u32(&mut pkt, 0x7C, 0x00CC_0010); // CB_COLOR_CONTROL = CB_NORMAL, COPY
    put_u32(&mut pkt, 0xCC, 0xFFFF_FFFF); // CB_SHADER_MASK = all
    put_u32(&mut pkt, 0xD0, 0x8000_0000); // CB_BLEND0_CONTROL = opaque
    pkt
}

#[test]
fn t2_gfx10_packet_color_suppress_raster_and_blend_factors() {
    // 1. SPI_SHADER_COL_FORMAT == 0 zeroes colour write mask even with CB_TARGET_MASK = 0xF,
    //    CB_COLOR_CONTROL = 0x00CC0010, CB_SHADER_MASK = 0xFFFFFFFF (exact occlusion/UAV packet).
    let mut p_col0 = make_real_vs_packet();
    put_u32(&mut p_col0, 0x70, 0);
    let s_col0 = deserialized_state(&p_col0);
    assert_eq!(s_col0.blend.write_mask, 0);

    // Same on NGG (+0x54 shift): SPI_SHADER_COL_FORMAT @ +0xC4.
    let mut p_ngg0 = vec![0u8; 464];
    put_u32(&mut p_ngg0, 0x00, 0x4005_D808);
    put_u32(&mut p_ngg0, 0xC4, 0);
    put_u32(&mut p_ngg0, 0xCC, 0xF);
    put_u32(&mut p_ngg0, 0xD0, 0x00CC_0010);
    put_u32(&mut p_ngg0, 0x120, 0xFFFF_FFFF);
    assert_eq!(ngg_state(&p_ngg0).blend.write_mask, 0);

    // 2. Non-zero compacted SPI_SHADER_COL_FORMAT = 0x44 with sparse CB_TARGET_MASK = 0x0F0F
    //    MUST preserve RT0 and RT2 write masks (never nibble-AND compacted col_fmt with tmask).
    let mut p_sparse = make_real_vs_packet();
    put_u32(&mut p_sparse, 0x70, 0x0000_0044);
    put_u32(&mut p_sparse, 0x78, 0x0000_0F0F);
    let s_sparse = deserialized_state(&p_sparse);
    assert_eq!(s_sparse.blend.write_mask, 0xF);
    assert_eq!(s_sparse.mrt_blend[0].write_mask, 0x0);
    assert_eq!(s_sparse.mrt_blend[1].write_mask, 0xF);

    // 3. CB_COLOR_CONTROL MODE == 0 (CB_DISABLE) or ROP3 == 0xAA (NOOP) zeroes write mask.
    let mut p_cb0 = make_real_vs_packet();
    put_u32(&mut p_cb0, 0x7C, 0x00CC_0000); // MODE = 0
    assert_eq!(deserialized_state(&p_cb0).blend.write_mask, 0);
    let mut p_rop = make_real_vs_packet();
    put_u32(&mut p_rop, 0x7C, 0x00AA_0010); // ROP3 = 0xAA (NOOP)
    assert_eq!(deserialized_state(&p_rop).blend.write_mask, 0);

    // 4. CB_SHADER_MASK == 0 on real packet zeroes write mask.
    let mut p_sm0 = make_real_vs_packet();
    put_u32(&mut p_sm0, 0xCC, 0);
    assert_eq!(deserialized_state(&p_sm0).blend.write_mask, 0);

    // 5. DB_DEPTH_CONTROL bit 31 (without bit 30) zeroes write mask; bit 30+31 keeps it.
    let mut p_db31 = make_real_vs_packet();
    put_u32(&mut p_db31, 0xB8, (1 << 31) | 0x62);
    assert_eq!(deserialized_state(&p_db31).blend.write_mask, 0);
    let mut p_db3031 = make_real_vs_packet();
    put_u32(&mut p_db3031, 0xB8, (1 << 31) | (1 << 30) | 0x62);
    assert_eq!(deserialized_state(&p_db3031).blend.write_mask, 0xF);

    // 6. PA_SU_SC_MODE_CNTL: cull == 3 -> FRONT_AND_BACK (4); POLY_MODE -> LINE (1) / POINT (2).
    let mut p_su = make_real_vs_packet();
    put_u32(&mut p_su, 0xA0, 3 | (1 << 3) | (1 << 5)); // cull=3, POLY_MODE=1, FRONT_PTYPE=1 (LINE)
    let s_su = deserialized_state(&p_su);
    assert_eq!(s_su.cull_mode, 4);
    assert_eq!(s_su.polygon_mode, 1);
    put_u32(&mut p_su, 0xA0, (1 << 3) | (0 << 5)); // POLY_MODE=1, FRONT_PTYPE=0 (POINT)
    assert_eq!(deserialized_state(&p_su).polygon_mode, 2);

    // 7. PA_CL_CLIP_CNTL bit 22 (DX_RASTERIZATION_KILL) -> rasterizer_discard = true.
    let mut p_kill = make_real_vs_packet();
    put_u32(&mut p_kill, 0x9C, 1 << 22);
    assert!(deserialized_state(&p_kill).rasterizer_discard);

    // 8. AMD blend factors 15..=20 -> D3D12 16..=21.
    for (amd, want_d3d) in [(15u32, 16u8), (16, 17), (17, 18), (18, 19), (19, 20), (20, 21)] {
        let mut p = vec![0u8; 0xE0];
        let w = (1u32 << 30) | amd | (amd << 8);
        put_u32(&mut p, 0xD0, w);
        let b = blend_from_packet_at(&p, 0xD0).unwrap();
        assert_eq!(b.src, want_d3d, "AMD blend factor {amd}");
        assert_eq!(b.dst, want_d3d, "AMD blend factor {amd}");
    }

    // 9. GraphicsState::to_bytes / from_bytes round-trip and default compatibility.
    let def_bytes = GraphicsState::default().to_bytes();
    assert_eq!(def_bytes[70] & 0x38, 0, "default polygon_mode/rasterizer_discard bits must be 0");
    assert_eq!(GraphicsState::from_bytes(&def_bytes), Some(GraphicsState::default()));

    let custom = GraphicsState {
        blend: BlendState { write_mask: 0, ..BlendState::OPAQUE },
        cull_mode: 4,
        polygon_mode: 2,
        rasterizer_discard: true,
        ..GraphicsState::default()
    };
    let rt = GraphicsState::from_bytes(&custom.to_bytes());
    assert_eq!(rt, Some(custom));

    // 10. DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER (bit 12 at +0x68 VS/PS, +0xBC NGG),
    //     guarded against KILL_ENABLE (bit 6, 0x40) so discard shaders don't write depth early.
    let mut p_dbs = make_real_vs_packet();
    assert!(!deserialized_state(&p_dbs).depth_before_shader);
    put_u32(&mut p_dbs, 0x68, 0x1010); // Z_ORDER=1 | DEPTH_BEFORE_SHADER (no KILL)
    assert!(deserialized_state(&p_dbs).depth_before_shader);
    put_u32(&mut p_dbs, 0x68, 0x1050); // Z_ORDER=1 | KILL_ENABLE | DEPTH_BEFORE_SHADER
    assert!(!deserialized_state(&p_dbs).depth_before_shader);

    let mut ngg_dbs = vec![0u8; 464];
    put_u32(&mut ngg_dbs, 0, 0xC000_0000);
    assert!(!ngg_state(&ngg_dbs).depth_before_shader);
    put_u32(&mut ngg_dbs, 0xBC, 1 << 12);
    assert!(ngg_state(&ngg_dbs).depth_before_shader);
    put_u32(&mut ngg_dbs, 0xBC, (1 << 12) | 0x40);
    assert!(!ngg_state(&ngg_dbs).depth_before_shader);
}

// ---------------------------------------------------------------------------------------------
// Target 3: Rehydrate 2048-leaf chunking, 64-node interior chunking & non-zero [23:0] headers
// ---------------------------------------------------------------------------------------------

fn make_unit_tri_geom(num_tris: usize) -> Vec<CachedGeom> {
    let mut vb = Vec::with_capacity(num_tris * 3 * 12);
    let mut ib = Vec::with_capacity(num_tris * 3 * 4);
    for t in 0..num_tris {
        let x0 = t as f32;
        let pts = [[x0, 0.0f32, 0.0], [x0 + 0.5, 0.0, 0.0], [x0, 1.0, 0.0]];
        for p in pts {
            for c in p {
                vb.extend_from_slice(&c.to_le_bytes());
            }
        }
        let base = (t * 3) as u32;
        for k in 0..3u32 {
            ib.extend_from_slice(&(base + k).to_le_bytes());
        }
    }
    vec![CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            flags: 1,
            transform_3x4: 0,
            index_format: 42, // R32_UINT
            vertex_format: 6, // R32G32B32_FLOAT
            index_count: (num_tris * 3) as u32,
            vertex_count: (num_tris * 3) as u32,
            index_buffer: 0,
            vertex_buffer: 0,
            vertex_stride: 12,
        },
        ib,
        vb,
        12,
        None,
        None,
    )]
}

#[test]
fn t3_rehydrate_chunked_leaves_chunked_interior_and_nonzero_hdr_metadata() {
    // --- Sub-case A: 2048-leaf SoA chunking (nleaf = 2227 -> 2048 @ +0x00000 + 179 @ +0x20000) ---
    let nleaf = 2227usize;
    let geoms_a = make_unit_tri_geom(nleaf);
    let leaf_off = 0x400usize;
    let int_off = leaf_off + nleaf * 64;
    let total_bytes = int_off + 64; // minimal single Box16 interior node (fallback path is fine here)
    let parents_off = compute_parents_base_off(leaf_off as u32, int_off as u32);
    let mut buf_a = vec![0u8; total_bytes];
    put_u32(&mut buf_a, 0x00, DEHYDRATED_BLAS_MAGIC);
    put_u32(&mut buf_a, 0x04, (total_bytes / 64) as u32);
    put_u32(&mut buf_a, 0x0C, nleaf as u32);
    for (i, &v) in [0.0f32, 0.0, 0.0, (nleaf - 1) as f32 + 0.5, 1.0, 0.0].iter().enumerate() {
        put_f32(&mut buf_a, 0x10 + i * 4, v);
    }
    put_u32(&mut buf_a, 0x28, int_off as u32);
    put_u32(&mut buf_a, 0x30, (((int_off >> 6) as u32) << 3) | 4);
    put_u32(&mut buf_a, 0x34, leaf_off as u32);
    put_u32(&mut buf_a, 0x38, parents_off);
    put_u32(&mut buf_a, 0x3C, 0x8080_8080);

    // Write chunk 0 (2048 leaves at leaf_off) and chunk 1 (179 leaves at leaf_off + 0x20000).
    let mut start = 0usize;
    while start < nleaf {
        let m = (nleaf - start).min(2048);
        let cbase = leaf_off + start * 64;
        for j in 0..m {
            let i = start + j;
            put_u24_le(&mut buf_a, cbase + 3 * j, 0);
            buf_a[cbase + 3 * m + j] = 0x01; // unpaired + opaque
            put_u24_le(&mut buf_a, cbase + 4 * m + 3 * j, i as u32);
        }
        start += m;
    }

    let out_a = rehydrate_blas_slice_with_trailer(&mut buf_a, None, &geoms_a).expect("chunked leaf rehydrate");
    assert!(!out_a.already_hydrated);
    assert_eq!(out_a.leaf_count, nleaf as u32);
    assert_eq!(out_a.zero_fallback_leaves, 0, "all 2227 chunked leaves must decode cleanly");
    assert!(out_a.aabb_max_err < 1e-3, "aabb_max_err={}", out_a.aabb_max_err);

    // --- Sub-case B: 64-node chunked Box32 interior band + non-zero [23:0] headers + idempotency ---
    // 70 Box32 level-0 nodes (2 chunks: 64 @ +0x0000, 6 @ +0x2000), each holding 2 leaves = 140 leaves;
    // 18 Box32 level-1 nodes (each holding <= 4 level-0 nodes);
    // 5 Box32 level-2 nodes; 2 Box32 level-3 nodes; 1 Box16 root with non-zero [23:0] header!
    let nleaf_b = 140usize;
    let geoms_b = make_unit_tri_geom(nleaf_b);
    let leaf_off_b = 0x200usize;
    let int_off_b = leaf_off_b + nleaf_b * 64; // 0x2500
    let b0_off = 0usize;
    let b0_sz = 70 * 128; // 0x2300 (spans 64-node chunk boundary at 0x2000!)
    let b1_off = b0_off + b0_sz;
    let b1_sz = 18 * 128;
    let b2_off = b1_off + b1_sz;
    let b2_sz = 5 * 128;
    let b3_off = b2_off + b2_sz;
    let b3_sz = 2 * 128;
    let root_rel = b3_off + b3_sz;
    let int_total = root_rel + 64;
    let total_b = int_off_b + int_total;
    let parents_b = compute_parents_base_off(leaf_off_b as u32, int_off_b as u32);

    let leaf_ptr = |i: usize| -> u32 { ((((leaf_off_b + i * 64) >> 6) as u32) << 3) | 0 };
    let b32_ptr = |rel: usize| -> u32 { ((((int_off_b + rel) >> 6) as u32) << 3) | 5 };
    let root_ptr = ((((int_off_b + root_rel) >> 6) as u32) << 3) | 4;

    let mut buf_b = vec![0u8; total_b];
    put_u32(&mut buf_b, 0x00, DEHYDRATED_BLAS_MAGIC);
    put_u32(&mut buf_b, 0x04, (total_b / 64) as u32);
    put_u32(&mut buf_b, 0x0C, nleaf_b as u32);
    for (i, &v) in [0.0f32, 0.0, 0.0, (nleaf_b - 1) as f32 + 0.5, 1.0, 0.0].iter().enumerate() {
        put_f32(&mut buf_b, 0x10 + i * 4, v);
    }
    put_u32(&mut buf_b, 0x28, int_off_b as u32);
    put_u32(&mut buf_b, 0x30, root_ptr);
    put_u32(&mut buf_b, 0x34, leaf_off_b as u32);
    put_u32(&mut buf_b, 0x38, parents_b);
    put_u32(&mut buf_b, 0x3C, 0x8080_8080);

    // Leaves
    for i in 0..nleaf_b {
        put_u24_le(&mut buf_b, leaf_off_b + 3 * i, 0);
        buf_b[leaf_off_b + 3 * nleaf_b + i] = 0x01;
        put_u24_le(&mut buf_b, leaf_off_b + 4 * nleaf_b + 3 * i, i as u32);
    }

    // Helper to write a 64-node chunked SoA interior band with realistic non-zero [23:0] metadata.
    let write_soa_band = |buf: &mut [u8], band_abs: usize, node_sz: usize, children_per_node: &[Vec<u32>], meta: u32| {
        let mut s = 0usize;
        while s < children_per_node.len() {
            let m = (children_per_node.len() - s).min(64);
            let cbase = band_abs + s * node_sz;
            let mut pcur = cbase + m * 4;
            for j in 0..m {
                let kids = &children_per_node[s + j];
                put_u32(buf, cbase + j * 4, ((kids.len() as u32) << 24) | (meta & 0x00FF_FFFF));
                for &k in kids {
                    put_u32(buf, pcur, k);
                    pcur += 4;
                }
            }
            s += m;
        }
    };

    // Level 0: 70 Box32 nodes (chunk 0 = 64 nodes, chunk 1 = 6 nodes) with non-zero metadata 0x00D00F80.
    let l0: Vec<Vec<u32>> = (0..70).map(|i| vec![leaf_ptr(2 * i), leaf_ptr(2 * i + 1)]).collect();
    write_soa_band(&mut buf_b, int_off_b + b0_off, 128, &l0, 0x00D0_0F80);

    // Level 1: 18 Box32 nodes referencing level 0.
    let l1: Vec<Vec<u32>> = (0..18)
        .map(|i| ((i * 4)..((i * 4 + 4).min(70))).map(|k| b32_ptr(b0_off + k * 128)).collect())
        .collect();
    write_soa_band(&mut buf_b, int_off_b + b1_off, 128, &l1, 0x0000_F000);

    // Level 2: 5 Box32 nodes referencing level 1.
    let l2: Vec<Vec<u32>> = (0..5)
        .map(|i| ((i * 4)..((i * 4 + 4).min(18))).map(|k| b32_ptr(b1_off + k * 128)).collect())
        .collect();
    write_soa_band(&mut buf_b, int_off_b + b2_off, 128, &l2, 0x0003_7000);

    // Level 3: 2 Box32 nodes referencing level 2.
    let l3: Vec<Vec<u32>> = vec![
        (0..4).map(|k| b32_ptr(b2_off + k * 128)).collect(),
        vec![b32_ptr(b2_off + 4 * 128)],
    ];
    write_soa_band(&mut buf_b, int_off_b + b3_off, 128, &l3, 0x0003_6000);

    // Level 4: 1 Box16 root referencing level 3, ALSO carrying non-zero [23:0] metadata!
    // Crucial check: idempotency guard must NOT misclassify `0x0203_7000` (child_count=2, non-zero low bits)
    // as an already-hydrated node pointer!
    let l4 = vec![vec![b32_ptr(b3_off), b32_ptr(b3_off + 128)]];
    write_soa_band(&mut buf_b, int_off_b + root_rel, 64, &l4, 0x0003_7000);

    // 64-byte trailer for depth = 5 -> 11 offsets right-aligned before +60.
    let mut trailer = [0u8; 64];
    let offs = [
        b0_off as u32,
        b1_off as u32, // lvl 0 Box32=[b0..b1), Box16=empty
        b1_off as u32,
        b2_off as u32, // lvl 1 Box32=[b1..b2), Box16=empty
        b2_off as u32,
        b3_off as u32, // lvl 2 Box32=[b2..b3), Box16=empty
        b3_off as u32,
        root_rel as u32, // lvl 3 Box32=[b3..root), Box16=empty
        root_rel as u32,
        root_rel as u32, // lvl 4 Box32=empty, Box16=[root..int_total)
        int_total as u32,
    ];
    let start_off = 64 - (offs.len() + 1) * 4;
    for (k, &v) in offs.iter().enumerate() {
        put_u32(&mut trailer, start_off + k * 4, v);
    }
    put_u32(&mut trailer, 60, 5);

    let out_b = rehydrate_blas_slice_with_trailer(&mut buf_b, Some(&trailer), &geoms_b).expect("chunked interior rehydrate");
    assert!(!out_b.already_hydrated, "non-zero [23:0] root header must NOT trigger false idempotency");
    assert!(out_b.soa_unpacked, "64-node chunked interior band + non-zero metadata must unpack cleanly");
    assert_eq!(out_b.leaf_count, nleaf_b as u32);
    assert_eq!(out_b.zero_fallback_leaves, 0);
    assert_eq!(out_b.interior_box32, 70 + 18 + 5 + 2);
    assert_eq!(out_b.interior_box16, 1);
    assert!(out_b.aabb_max_err < 1e-3, "aabb_max_err={}", out_b.aabb_max_err);

    // Verify chunk 1 node #64 (index 64 in level 0) actually has leaf 128 and leaf 129 hydrated!
    let n64_abs = int_off_b + b0_off + 64 * 128;
    let got_c0 = u32::from_le_bytes(buf_b[n64_abs..n64_abs + 4].try_into().unwrap());
    let got_c1 = u32::from_le_bytes(buf_b[n64_abs + 4..n64_abs + 8].try_into().unwrap());
    let got_c2 = u32::from_le_bytes(buf_b[n64_abs + 8..n64_abs + 12].try_into().unwrap());
    assert_eq!(got_c0, leaf_ptr(128));
    assert_eq!(got_c1, leaf_ptr(129));
    assert_eq!(got_c2, BVH_INVALID_NODE);

    // Second call on hydrated buffer must be idempotent!
    let out_b2 = rehydrate_blas_slice_with_trailer(&mut buf_b, Some(&trailer), &geoms_b).expect("idempotent second call");
    assert!(out_b2.already_hydrated);
}
