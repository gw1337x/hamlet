//! Batch 2 (`crates/hamlet-spv/`) compiler tests:
//! - P0-1: `s_barrier` memory semantics (`0x0948`) and `glc` atomic Device AcquireRelease semantics.
//! - P0-3: Native `SampledCubeArray` (binding 3) for sampled Cube ops + D2Array routing for Cube
//!   load/store/atomic ops + real cached CubeArray shaders (`bfb8e8e9d0d63b37`, `ce94764b8ab42169`).
//! - P0-4 & P1-1: Mesh `CullPrimitiveEXT` (bit 31) and `pos1` misc `Layer`/`ViewportIndex`.
//! - P1-5: `MTBUF` and `MUBUF *_d16` out-of-range zero-fill.
//! - P2-1: Single-translate `uvec4` BVH node fetch with cached entry `val_zero_page`.
//! - P2-2: Single-translate `uvec4` multi-dword stores (`Global` and `Mubuf`).

use crate::emit::ResourceKind;
use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, set_legacy_override, validate_spirv};
use hamlet_ir::{CompileOptions, MESH_LOCAL_SIZE, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::kernels::{NggTriangle, kernel_ngg_triangle};
use hamlet_rdna::*;
use std::collections::HashMap;
use std::path::Path;

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn assemble(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

fn compute_opts() -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false)),
        use_page_table: true,
        lds_bytes: 32 * 1024,
        ..Default::default()
    }
}

fn pixel_opts() -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false).with_ps_input_ena(0x2);
    CompileOptions { abi: Some(abi), use_page_table: true, ..Default::default() }
}

fn mesh_opts() -> CompileOptions {
    CompileOptions {
        local_size: [MESH_LOCAL_SIZE, 1, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, 0x022c_0343, 0x0009_0022, false)),
        use_page_table: true,
        lds_bytes: 16 * 1024,
        ..Default::default()
    }
}

fn spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        out.push(((words[i] & 0xFFFF) as u16, words[i + 1..i + len].to_vec()));
        i += len.max(1);
    }
    out
}

fn u32_consts(insts: &[(u16, Vec<u32>)]) -> HashMap<u32, u32> {
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect()
}

fn mimg(op: MimgOp, dim: MimgDim, vdata: u8, dmask: u8, glc: bool) -> Inst {
    let mut vaddr = [0u8; 13];
    vaddr[0] = 1;
    Inst::Mimg(MimgInst {
        op,
        vdata,
        vaddr,
        nsa_dwords: 0,
        srsrc: 40,
        ssamp: 48,
        dmask,
        dim,
        unrm: matches!(op, MimgOp::Load | MimgOp::LoadMip | MimgOp::Store | MimgOp::AtomicAdd | MimgOp::AtomicCmpswap),
        glc,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    })
}

fn mubuf_atomic(op: MubufAtomicOp, vdata: u8, glc: bool) -> Inst {
    Inst::MubufAtomic {
        op,
        vdata,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc,
        slc: false,
        dlc: false,
    }
}

#[test]
fn p0_1_barrier_and_glc_atomics_semantics_validate() {
    // 1. Barrier emits SEM_ACQUIRE_RELEASE_BARRIER (0x0948).
    let barrier_spv = compile_rdna_to_spirv(&assemble(vec![Inst::Barrier]), &compute_opts())
        .expect("barrier compile")
        .spirv;
    validate_spirv(&barrier_spv).expect("barrier spirv-val");
    let insts = spv_insts(&barrier_spv);
    let consts = u32_consts(&insts);
    let barrier_sems: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
        .filter_map(|(_, ops)| consts.get(&ops[2]).copied())
        .collect();
    assert!(
        barrier_sems.contains(&SEM_ACQUIRE_RELEASE_BARRIER),
        "expected SEM_ACQUIRE_RELEASE_BARRIER (0x{SEM_ACQUIRE_RELEASE_BARRIER:x}), got {barrier_sems:x?}"
    );

    // 2. Buffer atomics (32-bit and 64-bit, Add / Cmpswap / Inc) with glc=true vs glc=false.
    for glc in [false, true] {
        let words = assemble(vec![
            mubuf_atomic(MubufAtomicOp::Add, 2, glc),
            mubuf_atomic(MubufAtomicOp::Cmpswap, 4, glc),
            mubuf_atomic(MubufAtomicOp::Inc, 6, glc),
        ]);
        let c = compile_rdna_to_spirv(&words, &compute_opts()).expect("mubuf atomic compile");
        validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("mubuf atomic glc={glc} spirv-val:\n{e}"));
        let insts = spv_insts(&c.spirv);
        let consts = u32_consts(&insts);
        let want_eq = if glc { SEM_ACQUIRE_RELEASE_UNIFORM } else { SEM_NONE };
        let want_uneq = if glc { SEM_ACQUIRE_UNIFORM } else { SEM_NONE };
        let add_sems: Vec<u32> = insts
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
            .filter_map(|(_, ops)| consts.get(&ops[4]).copied())
            .collect();
        assert!(add_sems.contains(&want_eq), "glc={glc}: add sems {add_sems:x?}");
        let cas_sems: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE)
            .filter_map(|(_, ops)| Some((*consts.get(&ops[4])?, *consts.get(&ops[5])?)))
            .collect();
        assert!(cas_sems.contains(&(want_eq, want_uneq)), "glc={glc}: cas sems {cas_sems:x?}");
    }

    // 3. Image atomics (32-bit and 64-bit) with glc=true vs glc=false.
    for glc in [false, true] {
        let words = assemble(vec![
            mimg(MimgOp::AtomicAdd, MimgDim::D2, 4, 0x1, glc),
            mimg(MimgOp::AtomicCmpswap, MimgDim::D2, 8, 0x3, glc),
            mimg(MimgOp::AtomicAdd, MimgDim::D2, 12, 0x3, glc),
            mimg(MimgOp::AtomicCmpswap, MimgDim::D2, 16, 0xF, glc),
        ]);
        let c = compile_rdna_to_spirv(&words, &compute_opts()).expect("image atomic compile");
        validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("image atomic glc={glc} spirv-val:\n{e}"));
        let insts = spv_insts(&c.spirv);
        let consts = u32_consts(&insts);
        let want_eq = if glc { SEM_ACQUIRE_RELEASE_IMAGE } else { SEM_NONE };
        let want_uneq = if glc { SEM_ACQUIRE_IMAGE } else { SEM_NONE };
        let add_sems: Vec<u32> = insts
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
            .filter_map(|(_, ops)| consts.get(&ops[4]).copied())
            .collect();
        assert!(add_sems.contains(&want_eq), "img glc={glc}: add sems {add_sems:x?}");
        let cas_sems: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE)
            .filter_map(|(_, ops)| Some((*consts.get(&ops[4])?, *consts.get(&ops[5])?)))
            .collect();
        assert!(cas_sems.contains(&(want_eq, want_uneq)), "img glc={glc}: cas sems {cas_sems:x?}");
    }
}

#[test]
fn p0_3_cube_array_sampled_and_storage_routing_validate() {
    // Sampled Cube ops in compute (explicit LOD, explicit gradients, gather, resinfo).
    let sampled_cs = compile_rdna_to_spirv(
        &assemble(vec![
            mimg(MimgOp::SampleLz, MimgDim::Cube, 8, 0xF, false),
            mimg(MimgOp::SampleL, MimgDim::Cube, 12, 0xF, false),
            mimg(MimgOp::SampleD, MimgDim::Cube, 16, 0xF, false),
            mimg(MimgOp::Gather4Lz, MimgDim::Cube, 20, 0x1, false),
            mimg(MimgOp::GetResinfo, MimgDim::Cube, 24, 0xF, false),
        ]),
        &compute_opts(),
    )
    .expect("sampled cube compute compile");
    validate_spirv(&sampled_cs.spirv).expect("sampled cube compute spirv-val");
    let insts = spv_insts(&sampled_cs.spirv);
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_SAMPLED_CUBE_ARRAY),
        "expected SampledCubeArray capability"
    );
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.len() >= 8 && ops[2] == DIM_CUBE && ops[4] == 1 && ops[6] == 1),
        "expected OpTypeImage %float Cube 0 1 0 1 Unknown"
    );
    assert!(
        sampled_cs.resources.iter().any(|r| r.kind == ResourceKind::SampledImage && r.dim == Some(MimgDim::Cube) && r.binding == 3),
        "expected Cube sampled binding 3: {:?}",
        sampled_cs.resources
    );

    // Sampled Cube ops in fragment (implicit LOD, explicit gradients, GetLod).
    let sampled_ps = compile_rdna_to_spirv(
        &assemble(vec![
            mimg(MimgOp::Sample, MimgDim::Cube, 8, 0xF, false),
            mimg(MimgOp::SampleD, MimgDim::Cube, 12, 0xF, false),
            mimg(MimgOp::GetLod, MimgDim::Cube, 16, 0x3, false),
        ]),
        &pixel_opts(),
    )
    .expect("sampled cube fragment compile");
    validate_spirv(&sampled_ps.spirv).expect("sampled cube fragment spirv-val");

    // Non-sampled Cube ops (Load, LoadMip, Store, AtomicAdd) route to D2Array (bindings 5 & 13).
    let nonsampled = compile_rdna_to_spirv(
        &assemble(vec![
            mimg(MimgOp::Load, MimgDim::Cube, 8, 0xF, false),
            mimg(MimgOp::LoadMip, MimgDim::Cube, 12, 0xF, false),
            mimg(MimgOp::Store, MimgDim::Cube, 16, 0xF, false),
            mimg(MimgOp::AtomicAdd, MimgDim::Cube, 20, 0x1, true),
        ]),
        &compute_opts(),
    )
    .expect("non-sampled cube compile");
    validate_spirv(&nonsampled.spirv).expect("non-sampled cube spirv-val");
    assert!(
        nonsampled.resources.iter().all(|r| r.dim != Some(MimgDim::Cube)),
        "non-sampled Cube ops must route to D2Array, got {:?}",
        nonsampled.resources
    );
    assert!(nonsampled.resources.iter().any(|r| r.kind == ResourceKind::SampledImage && r.dim == Some(MimgDim::D2Array) && r.binding == 5));
    assert!(nonsampled.resources.iter().any(|r| r.kind == ResourceKind::StorageImage && r.dim == Some(MimgDim::D2Array) && r.binding == 13));
}

#[test]
fn p0_3_real_cached_cubearray_shaders_validate() {
    let dir = Path::new(r"D:\gw\hamlet\runtime-data\m7v2\cache-m7v2\v1\code");
    for hash in ["bfb8e8e9d0d63b37", "ce94764b8ab42169"] {
        let path = dir.join(format!("{hash}.bin"));
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("{} not present; skipping", path.display());
            continue;
        };
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let decoded = decode_program(&words).unwrap_or_else(|e| panic!("{hash}: decode failed: {e}"));
        let has_exp = decoded.instructions.iter().any(|d| matches!(d.op, Inst::Exp { .. }));
        let opts = if has_exp {
            let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false).with_ps_input_ena(0x2);
            CompileOptions { abi: Some(abi), use_page_table: true, code_va: Some(0x1000_0000), ..Default::default() }
        } else {
            CompileOptions {
                abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, (16 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (2 << 11), false)),
                use_page_table: true,
                lds_bytes: 32 * 1024,
                code_va: Some(0x1000_0000),
                local_size: [8, 8, 1],
                ..Default::default()
            }
        };
        let compiled = compile_rdna_to_spirv(&words, &opts)
            .unwrap_or_else(|e| panic!("{hash} compile failed: {e}"));
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("{hash} spirv-val failed:\n{e}"));
        let insts = spv_insts(&compiled.spirv);
        assert!(
            insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_SAMPLED_CUBE_ARRAY),
            "{hash}: expected SampledCubeArray capability"
        );
        assert!(
            compiled.resources.iter().any(|r| r.kind == ResourceKind::SampledImage && r.dim == Some(MimgDim::Cube) && r.binding == 3),
            "{hash}: expected Cube binding 3"
        );
    }
}

#[test]
fn p0_4_and_p1_1_mesh_cull_primitive_and_pos1_layer_viewport_validate() {
    // 1. Standard NGG mesh shader declares BuiltIn CullPrimitiveEXT + PerPrimitiveEXT.
    let base = compile_rdna_to_spirv(&kernel_ngg_triangle(NggTriangle { params: 0, clip: false }), &mesh_opts())
        .expect("base mesh compile");
    validate_spirv(&base.spirv).expect("base mesh spirv-val");
    let insts = spv_insts(&base.spirv);
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == BUILTIN_CULL_PRIMITIVE_EXT),
        "expected BuiltIn CullPrimitiveEXT"
    );
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_DECORATE && ops.len() >= 2 && ops[1] == DEC_PER_PRIMITIVE_EXT),
        "expected PerPrimitiveEXT"
    );

    // 2. NGG mesh shader with pos1 misc vector (en=0x4 Layer, en=0x8 Viewport, en=0xC both).
    for (en, want_layer, want_vp) in [(0x4u8, true, false), (0x8u8, false, true), (0xCu8, true, true)] {
        let mut a = RdnaAssembler::new();
        // Minimal NGG: GS_ALLOC_REQ (m0 = 3 verts, 1 prim), barrier, exp prim, exp pos0, exp pos1.
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal(3 | (1 << 12)));
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        a.inst(Inst::Barrier);
        a.vop1(VectorAlu1Op::MovB32, 0, Operand::Literal(0 | (1 << 10) | (2 << 20)));
        a.inst(Inst::Exp { target: ExpTarget::Prim, en: 0x1, compr: false, done: false, vm: false, vsrc: [0, 0, 0, 0] });
        a.vop1(VectorAlu1Op::MovB32, 1, Operand::InlineFloat(1.0f32.to_bits()));
        a.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: false, vm: false, vsrc: [1, 1, 1, 1] });
        a.vop1(VectorAlu1Op::MovB32, 2, Operand::InlineInt(3)); // Layer = 3
        a.vop1(VectorAlu1Op::MovB32, 3, Operand::InlineInt(1)); // ViewportIndex = 1
        a.inst(Inst::Exp { target: ExpTarget::Pos(1), en, compr: false, done: true, vm: false, vsrc: [0, 0, 2, 3] });
        a.s_endpgm();
        let compiled = compile_rdna_to_spirv(&a.finish(), &mesh_opts())
            .unwrap_or_else(|e| panic!("pos1 en={en:#x} compile failed: {e}"));
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("pos1 en={en:#x} spirv-val failed:\n{e}"));
        let insts = spv_insts(&compiled.spirv);
        // Startup barrier + 1 phase barrier + epilogue barrier = 3 uniform workgroup barriers
        // (linear phase mode eliminates the outer phase loop).
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_CONTROL_BARRIER).count(),
            3,
            "pos1 en={en:#x}: linear-phase mesh must emit 3 uniform OpControlBarrier ops"
        );
        assert!(
            !insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_CLIP_DISTANCE),
            "pos1 en={en:#x}: must not declare ClipDistance"
        );
        let has_layer = insts.iter().any(|(op, ops)| *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == BUILTIN_LAYER);
        let has_vp = insts.iter().any(|(op, ops)| *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == BUILTIN_VIEWPORT_INDEX);
        assert_eq!(has_layer, want_layer, "pos1 en={en:#x}: Layer built-in mismatch");
        assert_eq!(has_vp, want_vp, "pos1 en={en:#x}: ViewportIndex built-in mismatch");
        if want_vp {
            assert!(
                insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_MULTI_VIEWPORT),
                "pos1 en={en:#x}: expected MultiViewport capability"
            );
        }
    }
}

#[test]
fn p1_5_mtbuf_and_mubuf_d16_oob_zero_fill_validate() {
    let words = assemble(vec![
        Inst::Mtbuf {
            op: MtbufOp::LoadFormatXyzw,
            vdata: 4,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            format: 0x16,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
        Inst::Mtbuf {
            op: MtbufOp::LoadFormatX,
            vdata: 8,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            format: 0x16,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
        Inst::Mubuf {
            op: MubufOp::LoadFormatD16X,
            vdata: 12,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
        Inst::Mubuf {
            op: MubufOp::LoadFormatD16Xyzw,
            vdata: 14,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
    ]);
    let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("mtbuf/d16 compile");
    validate_spirv(&compiled.spirv).expect("mtbuf/d16 spirv-val");
}

#[test]
fn p2_1_bvh_single_translate_uvec4_helper_validate() {
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Mimg(MimgInst {
        op: MimgOp::Bvh64IntersectRay,
        vdata: 20,
        vaddr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0],
        nsa_dwords: 3,
        srsrc: 4,
        ssamp: 0,
        dmask: 0xF,
        dim: MimgDim::D1,
        unrm: false,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    }));
    a.s_endpgm();
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11) | (16 << 15),
            true,
        )),
        use_page_table: true,
        code_va: Some(0x1000_0000),
        local_size: [8, 4, 1],
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&a.finish(), &opts).expect("bvh64 compile");
    validate_spirv(&compiled.spirv).expect("bvh64 spirv-val");
    let insts = spv_insts(&compiled.spirv);
    // Extract the helper function body (first OpFunction..OpFunctionEnd, before main).
    let fn_start = insts.iter().position(|(op, _)| *op == OP_FUNCTION).expect("helper fn");
    let fn_end = insts[fn_start..].iter().position(|(op, _)| *op == OP_FUNCTION_END).expect("fn end") + fn_start;
    let helper = &insts[fn_start..=fn_end];
    // Helper takes 11 params (pt_bda, zero_page, node_addr, node_type, is_invalid, box_sort_en,
    // box_heuristic, ray_extent, origin: v3f32, dir: v3f32, inv_dir: v3f32).
    let param_count = helper.iter().filter(|(op, _)| *op == OP_FUNCTION_PARAMETER).count();
    assert_eq!(param_count, 11, "expected 11 params including p_zero_page");
    // Helper uses at most 2 page-table 8-byte aligned loads (node_page + conditional Box32 high page).
    let pt_loads = helper
        .iter()
        .filter(|(op, ops)| *op == OP_LOAD && ops.len() >= 5 && ops[3] == MEM_OP_ALIGNED && ops[4] == 8)
        .count();
    assert_eq!(pt_loads, 2, "expected 2 page-table u64 loads in bvh helper (node_page + Box32 straddle)");
}

#[test]
fn p2_2_mubuf_and_global_multi_dword_store_uvec4_validate() {
    // Legacy software PT `store_page_base` / `legacy_bda` page-table load reduction invariant.
    let _legacy_pt = crate::SparseVaGuard::set(false);
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreDwordx4,
        vdata: 12,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 16, None, 0);
    a.s_endpgm();
    let words = a.finish();

    set_legacy_override(Some(false), Some(false));
    let fast = compile_rdna_to_spirv(&words, &compute_opts()).expect("fast store compile");
    set_legacy_override(Some(false), Some(true));
    let legacy = compile_rdna_to_spirv(&words, &compute_opts()).expect("legacy store compile");
    set_legacy_override(None, None);

    validate_spirv(&fast.spirv).expect("fast store spirv-val");
    validate_spirv(&legacy.spirv).expect("legacy store spirv-val");

    let count_u64_loads = |w: &[u32]| {
        spv_insts(w)
            .into_iter()
            .filter(|(op, ops)| *op == OP_LOAD && ops.len() >= 5 && ops[3] == MEM_OP_ALIGNED && ops[4] == 8)
            .count()
    };
    // With hoisted `null`/`sink` page-table entries (`spv_fast_enabled`), each `store_page_base`
    // emits 1 aligned-8 load instead of 3, so each StoreDwordx4 saves 2 aligned-8 loads (2 vs 4)
    // -> 2 instructions save 4 total (and 16 fewer than unhoisted).
    assert_eq!(count_u64_loads(&legacy.spirv) - count_u64_loads(&fast.spirv), 4);
}

#[test]
fn spv_fast_and_no_diag_shrinks_and_validates_with_spirv_val() {
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadDwordx4,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.vop2(VectorAlu2Op::AddF32, 8, Operand::Vgpr(4), 5);
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreDwordx4,
        vdata: 8,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 16,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.s_endpgm();
    let words = a.finish();

    crate::set_spv_opt_override(Some(false), Some(true));
    let baseline = compile_rdna_to_spirv(&words, &compute_opts()).expect("baseline compile");
    crate::set_spv_opt_override(Some(true), Some(false));
    let fast_nod = compile_rdna_to_spirv(&words, &compute_opts()).expect("fast no-diag compile");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&baseline.spirv).expect("baseline spirv-val");
    validate_spirv(&fast_nod.spirv).expect("fast no-diag spirv-val");
    assert!(
        fast_nod.spirv.len() < baseline.spirv.len(),
        "fast no-diag ({}) should be smaller than baseline ({})",
        fast_nod.spirv.len(),
        baseline.spirv.len()
    );
    let atomics = spv_insts(&fast_nod.spirv)
        .into_iter()
        .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
        .count();
    assert_eq!(atomics, 0, "spv_diag=false must emit zero diagnostic OP_ATOMIC_I_ADD");
}

#[test]
fn inst_writes_exec_catches_all_exec_writers_including_sdwa_and_dpp() {
    use crate::emit::inst_writes_exec;
    use hamlet_rdna::{
        DppCtrl, DppInst, DppOp, SdwaDstUnused, SdwaInst, SdwaOp, SdwaSel, SdwaSrc, VcmpOp,
        VcmpPred, VcmpType, VectorAlu1Op, VectorAlu3Op,
    };

    let cmpx = VcmpOp { pred: VcmpPred::Lt, ty: VcmpType::F32, cmpx: true };
    let cmp_no_x = VcmpOp { pred: VcmpPred::Lt, ty: VcmpType::F32, cmpx: false };
    let dummy_sdwa_src = SdwaSrc { operand: Operand::Vgpr(0), sel: SdwaSel::Dword, sext: false, abs: false, neg: false };

    // SDWA v_cmpx -> writes EXEC
    assert!(inst_writes_exec(&Inst::Sdwa(SdwaInst {
        op: SdwaOp::Vopc(cmpx),
        vdst: 0,
        sdst: ScalarDst::VccLo,
        src0: dummy_sdwa_src,
        src1: Some(dummy_sdwa_src),
        dst_sel: SdwaSel::Dword,
        dst_unused: SdwaDstUnused::Pad,
        clamp: false,
        omod: 0,
    })));
    // SDWA v_cmp with explicit sdst = ExecLo -> writes EXEC
    assert!(inst_writes_exec(&Inst::Sdwa(SdwaInst {
        op: SdwaOp::Vopc(cmp_no_x),
        vdst: 0,
        sdst: ScalarDst::ExecLo,
        src0: dummy_sdwa_src,
        src1: Some(dummy_sdwa_src),
        dst_sel: SdwaSel::Dword,
        dst_unused: SdwaDstUnused::Pad,
        clamp: false,
        omod: 0,
    })));
    // SDWA v_cmp writing VCC only -> does not write EXEC
    assert!(!inst_writes_exec(&Inst::Sdwa(SdwaInst {
        op: SdwaOp::Vopc(cmp_no_x),
        vdst: 0,
        sdst: ScalarDst::VccLo,
        src0: dummy_sdwa_src,
        src1: Some(dummy_sdwa_src),
        dst_sel: SdwaSel::Dword,
        dst_unused: SdwaDstUnused::Pad,
        clamp: false,
        omod: 0,
    })));
    // DPP v_cmpx -> writes EXEC
    assert!(inst_writes_exec(&Inst::Dpp(DppInst {
        op: DppOp::Vopc(cmpx),
        vdst: 0,
        vsrc0: 0,
        vsrc1: Some(1),
        ctrl: DppCtrl::Dpp16 { dpp_ctrl: 0, fi: false, bound_ctrl: false, bank_mask: 0xF, row_mask: 0xF },
        src0_abs: false,
        src0_neg: false,
        src1_abs: false,
        src1_neg: false,
    })));
    // v_readfirstlane_b32 exec_lo, v0 -> writes EXEC
    assert!(inst_writes_exec(&Inst::Vop1 {
        op: VectorAlu1Op::ReadFirstLaneB32,
        vdst: 126,
        src0: Operand::Vgpr(0),
    }));
    // v_readlane_b32 exec_hi, v0, 0 -> writes EXEC
    assert!(inst_writes_exec(&Inst::Vop3 {
        op: VectorAlu3Op::ReadLaneB32,
        vdst: 127,
        src0: Operand::Vgpr(0),
        src1: Operand::InlineInt(0),
        src2: Operand::InlineInt(0),
        clamp: false,
        abs_mask: 0,
        neg_mask: 0,
    }));
    // Ordinary VGPR write to v126 -> does NOT write EXEC
    assert!(!inst_writes_exec(&Inst::Vop1 {
        op: VectorAlu1Op::MovB32,
        vdst: 126,
        src0: Operand::Vgpr(0),
    }));
}

#[test]
fn spv_fast_exec_cache_paths_validate_wave64_wave32_single_lane_and_quad() {
    // Wave64 compute with s_and_saveexec_b64
    let mut a64 = RdnaAssembler::new();
    a64.sop1(ScalarAlu1Op::AndSaveExecB64, ScalarDst::Sgpr(4), Operand::VccLo);
    a64.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    a64.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, s(4));
    a64.s_endpgm();
    let w64 = a64.finish();

    // Wave32 compute with s_and_saveexec_b32
    let mut a32 = RdnaAssembler::new();
    a32.sop1(ScalarAlu1Op::AndSaveExecB32, ScalarDst::Sgpr(4), Operand::VccLo);
    a32.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    a32.sop1(ScalarAlu1Op::MovB32, ScalarDst::ExecLo, s(4));
    a32.s_endpgm();
    let w32 = a32.finish();

    // Single-lane Pixel shader with s_and_saveexec_b32
    let mut aps = RdnaAssembler::new();
    aps.sop1(ScalarAlu1Op::AndSaveExecB32, ScalarDst::Sgpr(4), Operand::VccLo);
    aps.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    aps.sop1(ScalarAlu1Op::MovB32, ScalarDst::ExecLo, s(4));
    aps.s_endpgm();
    let wps = aps.finish();

    // Quad-mode Pixel shader (s_wqm_b32 triggers quad_mode)
    let mut aquad = RdnaAssembler::new();
    aquad.sop1(ScalarAlu1Op::WqmB32, ScalarDst::ExecLo, Operand::ExecLo);
    aquad.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    aquad.s_endpgm();
    let wquad = aquad.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let m64 = compile_rdna_to_spirv(&w64, &compute_opts()).expect("w64 compile");
    let opts32 = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true)),
        local_size: [32, 1, 1],
        use_page_table: true,
        lds_bytes: 32 * 1024,
        ..Default::default()
    };
    let m32 = compile_rdna_to_spirv(&w32, &opts32).expect("w32 compile");
    let opts_ps = pixel_opts();
    let mps = compile_rdna_to_spirv(&wps, &opts_ps).expect("ps compile");
    let mquad = compile_rdna_to_spirv(&wquad, &opts_ps).expect("quad compile");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&m64.spirv).expect("w64 spirv-val");
    validate_spirv(&m32.spirv).expect("w32 spirv-val");
    validate_spirv(&mps.spirv).expect("ps spirv-val");
    validate_spirv(&mquad.spirv).expect("quad spirv-val");
}

#[test]
fn spv_fast_lane_coalescing_and_buffer_bounds_validate() {
    // 1) Coalesced `if (lane_active)` run bridging `s_waitcnt` with multiple VALU + MUBUF ops.
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    a.sop1(ScalarAlu1Op::AndSaveExecB32, ScalarDst::Sgpr(4), Operand::VccLo);
    a.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    a.inst(Inst::WaitCnt(0));
    a.vop2(VectorAlu2Op::MulF32, 3, Operand::Vgpr(2), 1);
    a.vop2(VectorAlu2Op::AddF32, 4, Operand::Vgpr(3), 2);
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadDword,
        vdata: 5,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: false,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::ExecLo, s(4));
    a.s_endpgm();
    let words = a.finish();

    let opts32 = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true)),
        local_size: [32, 1, 1],
        use_page_table: true,
        lds_bytes: 32 * 1024,
        ..Default::default()
    };
    crate::set_spv_opt_override(Some(false), Some(false));
    let slow = compile_rdna_to_spirv(&words, &opts32).expect("slow compile");
    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("fast compile");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&slow.spirv).expect("slow spirv-val");
    validate_spirv(&fast.spirv).expect("fast spirv-val");
    let count_op = |spv: &[u32], op: u16| spv_insts(spv).into_iter().filter(|(o, _)| *o == op).count();
    assert!(
        count_op(&fast.spirv, OP_SELECT) < count_op(&slow.spirv, OP_SELECT),
        "coalesced lane_active run should emit fewer OP_SELECT ({}) than per-VALU masking ({})",
        count_op(&fast.spirv, OP_SELECT),
        count_op(&slow.spirv, OP_SELECT),
    );

    // 2) Constant OOB_SELECT=2 (disabled) in s11 with exec_always_active skips OOB branch.
    let mut b = RdnaAssembler::new();
    b.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8), s(0));
    b.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(9), s(1));
    b.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(10), s(2));
    b.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(11), Operand::Literal(0x2000_0000));
    b.inst(Inst::Mubuf {
        op: MubufOp::LoadDword,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    b.s_endpgm();
    let b_words = b.finish();
    crate::set_spv_opt_override(Some(true), Some(false));
    let bm = compile_rdna_to_spirv(&b_words, &opts32).expect("const oob2 compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&bm.spirv).expect("const oob2 spirv-val");
    assert_eq!(count_op(&bm.spirv, OP_SELECTION_MERGE), 0, "OOB_SELECT=2 + exec_always_active should emit zero OOB branches");

    // 3) Multi-block structured loop with back-edge modifying EXEC: verifies fixed-point
    //    `compute_exec_unmodified_entry`, unconditional block 0 / loop header, and coalesced runs.
    let mut c = RdnaAssembler::new();
    // Block 0 (entry, EXEC unmodified): plain VALU before loop
    c.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    c.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(4), Operand::InlineInt(4));
    c.label("loop");
    // Block 1 (loop header, EXEC modified on back-edge from this block)
    c.sop1(ScalarAlu1Op::AndSaveExecB32, ScalarDst::Sgpr(5), Operand::VccLo);
    c.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(2), 1);
    c.vop2(VectorAlu2Op::MulF32, 3, Operand::Vgpr(2), 1);
    c.sop1(ScalarAlu1Op::MovB32, ScalarDst::ExecLo, s(5));
    c.sop2(ScalarAlu2Op::SubU32, ScalarDst::Sgpr(4), s(4), Operand::InlineInt(1));
    c.sopc(CmpOp::Gt, false, s(4), Operand::InlineInt(0));
    c.s_branch(BranchCond::Scc1, "loop");
    c.s_endpgm();
    let c_words = c.finish();
    crate::set_spv_opt_override(Some(true), Some(false));
    let cm = compile_rdna_to_spirv(&c_words, &opts32).expect("structured loop compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&cm.spirv).expect("structured loop spirv-val");
}

#[test]
fn phase3g_codegen_optimizations_validate() {
    let count_op = |spv: &[u32], op: u16| spv_insts(spv).into_iter().filter(|(o, _)| *o == op).count();
    let has_cap = |spv: &[u32], cap: u32| {
        spv_insts(spv)
            .into_iter()
            .any(|(o, ops)| o == OP_CAPABILITY && ops.first() == Some(&cap))
    };
    let has_member_dec = |spv: &[u32], dec: u32| {
        spv_insts(spv)
            .into_iter()
            .any(|(o, ops)| o == OP_MEMBER_DECORATE && ops.get(2) == Some(&dec))
    };

    let opts64 = compute_opts();

    // 1) ReadFirstLaneB32 (unmodified EXEC -> BroadcastFirst, modified EXEC -> Broadcast) +
    //    ReadLaneB32 (Broadcast) + Smem NonWritable & BroadcastFirst + outlined straddle helpers.
    let mut a = RdnaAssembler::new();
    // Unmodified EXEC prefix: ReadFirstLaneB32 -> BroadcastFirst
    a.vop1(VectorAlu1Op::ReadFirstLaneB32, 6, Operand::Vgpr(0));
    // ReadLaneB32 with scalar lane -> Broadcast
    a.inst(Inst::Vop3 {
        op: VectorAlu3Op::ReadLaneB32,
        vdst: 7,
        src0: Operand::Vgpr(1),
        src1: Operand::Sgpr(6),
        src2: Operand::InlineInt(0),
        clamp: false,
        abs_mask: 0,
        neg_mask: 0,
    });
    // Multi-dword Smem load (!glc -> NonWritable, straddle helper outlined)
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(8),
        sbase: 0,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    // Modify EXEC, then ReadFirstLaneB32 -> Broadcast (not BroadcastFirst)
    a.sop1(ScalarAlu1Op::AndSaveExecB64, ScalarDst::Sgpr(12), Operand::VccLo);
    a.vop1(VectorAlu1Op::ReadFirstLaneB32, 14, Operand::Vgpr(2));
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, s(12));
    // Native 8-bit and 16-bit sub-dword global stores
    a.global_mem(GlobalMemOp::StoreByte, 0, 0, 2, Some(0), 0);
    a.global_mem(GlobalMemOp::StoreShort, 0, 0, 3, Some(0), 2);
    // Multi-dword global store -> outlined straddle store helper
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 0, 4, Some(0), 16);
    a.s_endpgm();
    let words = a.finish();

    // Part 1 verifies legacy software-PT outlined straddle helpers and slow sub-dword atomic fallback.
    let (fast, slow) = {
        let _legacy_pt = crate::SparseVaGuard::set(false);
        crate::set_spv_opt_override(Some(true), Some(false));
        let fast = compile_rdna_to_spirv(&words, &opts64).expect("p3g fast compile");
        crate::set_spv_opt_override(Some(false), Some(false));
        let slow = compile_rdna_to_spirv(&words, &opts64).expect("p3g slow compile");
        crate::set_spv_opt_override(None, None);
        (fast, slow)
    };

    validate_spirv(&fast.spirv).expect("p3g fast spirv-val");
    validate_spirv(&slow.spirv).expect("p3g slow spirv-val");

    assert_eq!(count_op(&fast.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE), 0, "fast must use Broadcast/BroadcastFirst instead of Shuffle");
    assert!(count_op(&fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 3, "expected BroadcastFirst for unmodified ReadFirstLane + Smem addr");
    assert_eq!(count_op(&fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST), 2, "expected Broadcast for ReadLane + modified-EXEC ReadFirstLane");
    assert!(count_op(&slow.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE) >= 3, "slow fallback must retain Shuffle");

    assert!(has_member_dec(&fast.spirv, DEC_NON_WRITABLE), "fast must decorate page-table / RO Smem NonWritable");
    assert!(has_cap(&fast.spirv, CAP_STORAGE_BUFFER_8BIT_ACCESS), "fast StoreByte/StoreShort must require 8-bit PSB access");
    assert!(has_cap(&fast.spirv, CAP_STORAGE_BUFFER_16BIT_ACCESS), "fast StoreShort must require 16-bit PSB access");
    assert_eq!(count_op(&fast.spirv, OP_ATOMIC_AND), 0, "fast sub-dword stores must emit 0 atomic CAS");
    assert_eq!(count_op(&fast.spirv, OP_ATOMIC_OR), 0, "fast sub-dword stores must emit 0 atomic CAS");
    assert!(count_op(&slow.spirv, OP_ATOMIC_AND) >= 3, "slow sub-dword stores must retain atomic fallback");

    // Phase 4B-2: straddle helpers use FunctionControl = 0 (inlineable, zero forced ABI call
    // frames / scratch spills) while still keeping SPIR-V compact via shared module helpers.
    let dont_inline_fns = spv_insts(&fast.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_FUNCTION && ops.get(2) == Some(&FUNC_CTRL_DONT_INLINE))
        .count();
    assert_eq!(dont_inline_fns, 0, "straddle helpers must not carry FUNC_CTRL_DONT_INLINE");
    let total_fns = count_op(&fast.spirv, OP_FUNCTION);
    assert!(total_fns >= 3, "expected main + straddle load helper + straddle store helper, got {total_fns}");

    // 2) Mesh Workgroup LDS export buffers capped at <= 32 KiB with automatic Function fallback.
    let mut m = RdnaAssembler::new();
    m.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
    m.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    for p in 0..12u8 {
        m.inst(Inst::Exp { target: ExpTarget::Param(p), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    }
    m.s_endpgm();
    let m_words = m.finish();
    let m_opts = mesh_opts();
    crate::set_spv_opt_override(Some(true), Some(false));
    let mesh_fast = compile_rdna_to_spirv(&m_words, &m_opts).expect("p3g mesh fast compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&mesh_fast.spirv).expect("p3g mesh fast spirv-val");

    // With 13 buffers (pos + 12 params, 2 KiB each = 26 KiB) and 0 shader LDS (`!ir.uses_lds`),
    // all 13 fit within the 32 KiB `maxMeshSharedMemorySize` cap: var_alloc + var_votes + 13 = 15.
    let wg_vars_no_lds = spv_insts(&mesh_fast.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
        .count();
    assert_eq!(wg_vars_no_lds, 15, "all 13 export buffers fit in <= 32 KiB Workgroup LDS without shader LDS");
    assert!(
        count_op(&mesh_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 1,
        "mesh fast_codegen must wrap wave-uniform values in BroadcastFirst"
    );

    // Regression test (H1): `ExpTarget::Pos(1)` with `en == 0` when `clip == 0` must not emit
    // `OpStore %0` against an unallocated `buf_clip`.
    let mut m_pos1_empty = RdnaAssembler::new();
    m_pos1_empty.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
    m_pos1_empty.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    m_pos1_empty.inst(Inst::Exp { target: ExpTarget::Pos(1), en: 0x0, vsrc: [0, 0, 0, 0], done: true, compr: false, vm: false });
    m_pos1_empty.s_endpgm();
    let m_pos1_words = m_pos1_empty.finish();
    crate::set_spv_opt_override(Some(true), Some(false));
    let mesh_pos1 = compile_rdna_to_spirv(&m_pos1_words, &m_opts).expect("p3g mesh pos1 en=0 compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&mesh_pos1.spirv).expect("p3g mesh pos1 en=0 spirv-val");

    // Test overflow with LDS too.
    let mut m_lds = RdnaAssembler::new();
    m_lds.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
    m_lds.inst(Inst::Ds { op: DsOp::WriteB32, vdst: 0, addr: 0, data0: 0, offset0: 0, offset1: 0 });
    m_lds.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    for p in 0..12u8 {
        m_lds.inst(Inst::Exp { target: ExpTarget::Param(p), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    }
    m_lds.s_endpgm();
    let m_lds_words = m_lds.finish();
    crate::set_spv_opt_override(Some(true), Some(false));
    let mesh_overflow = compile_rdna_to_spirv(&m_lds_words, &m_opts).expect("p3g mesh overflow compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&mesh_overflow.spirv).expect("p3g mesh overflow spirv-val");
    // Static constant LDS address `v0 = 0; ds_write_b32 offset:0` tightens shader LDS from
    // 16 KiB -> 64 B, so all 13 export buffers fit in <= 32 KiB Workgroup LDS:
    // var_alloc + var_votes + var_lds + 13 export arrays = 16.
    let wg_vars = spv_insts(&mesh_overflow.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
        .count();
    assert_eq!(wg_vars, 16, "tight 64 B static mesh LDS fits all 13 export buffers in <= 32 KiB");

    // Dynamic LDS address (uninitialized v1) keeps full 16 KiB shader LDS + 256 B control words,
    // leaving 16,128 B -> 7 buffers (14 KiB) in Workgroup LDS and 6 buffers spilled to Function vars
    // (total 10 Workgroup vars).
    let mut m_lds_dyn = RdnaAssembler::new();
    m_lds_dyn.inst(Inst::Ds { op: DsOp::WriteB32, vdst: 0, addr: 1, data0: 0, offset0: 0, offset1: 0 });
    m_lds_dyn.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    for p in 0..12u8 {
        m_lds_dyn.inst(Inst::Exp { target: ExpTarget::Param(p), en: 0xF, vsrc: [0, 0, 0, 0], done: false, compr: false, vm: false });
    }
    m_lds_dyn.s_endpgm();
    let m_lds_dyn_words = m_lds_dyn.finish();
    crate::set_spv_opt_override(Some(true), Some(false));
    let mesh_dyn_overflow = compile_rdna_to_spirv(&m_lds_dyn_words, &m_opts).expect("p3g mesh dyn overflow compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&mesh_dyn_overflow.spirv).expect("p3g mesh dyn overflow spirv-val");
    let wg_vars_dyn = spv_insts(&mesh_dyn_overflow.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
        .count();
    assert_eq!(wg_vars_dyn, 10, "dynamic 16 KiB mesh LDS must cap at <= 32 KiB and spill overflow to Function vars");

    // 3) Structured multi-block compute shader wraps `var_pc_block` in `BroadcastFirst`.
    let mut s_mb = RdnaAssembler::new();
    s_mb.sopc(CmpOp::Eq, false, s(0), Operand::InlineInt(0));
    s_mb.s_branch(BranchCond::Scc1, "done");
    s_mb.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 1);
    s_mb.label("done");
    s_mb.s_endpgm();
    let s_mb_words = s_mb.finish();
    crate::set_spv_opt_override(Some(true), Some(false));
    let mb_fast = compile_rdna_to_spirv(&s_mb_words, &opts64).expect("p3g multi-block fast");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&mb_fast.spirv).expect("p3g multi-block fast spirv-val");
    assert!(
        count_op(&mb_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 1,
        "structured multi-block next_is() must wrap var_pc_block in BroadcastFirst"
    );
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    spv_insts(words).into_iter().filter(|(op, _)| *op == opcode).count()
}

#[test]
fn p3h_page_table_and_straddle_32bit_math() {
    // Smem LoadDwordx4 + Global StoreDwordx4 under legacy software PT (`HAMLET_SPARSE_VA=0`):
    // fast_codegen must lower page_base, store_page_base, fits, and straddle checks using 32-bit
    // unsigned compares (zero 64-bit OpULessThan / OpULessThanEqual / OpUGreaterThanEqual).
    let _legacy_pt = crate::SparseVaGuard::set(false);
    let words = assemble(vec![
        Inst::Smem {
            op: SmemOp::LoadDwordx4,
            sdst: ScalarDst::Sgpr(8),
            sbase: 0,
            soffset: None,
            offset: 0,
            glc: false,
            dlc: false,
        },
        Inst::Global {
            op: GlobalMemOp::StoreDwordx4,
            vdst: 0,
            vaddr: 0,
            vdata: 4,
            saddr: Some(0),
            offset: 0,
        },
    ]);
    let opts = compute_opts();
    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts).expect("p3h 32-bit pt fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let slow = compile_rdna_to_spirv(&words, &opts).expect("p3h 32-bit pt slow");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&fast.spirv).expect("p3h fast spirv-val");
    validate_spirv(&slow.spirv).expect("p3h slow spirv-val");

    let count_u64_ucmp = |spv: &[u32]| -> usize {
        let mut ty_of_id: HashMap<u32, u32> = HashMap::new();
        let mut u64_ty = 0u32;
        for (op, ops) in spv_insts(spv) {
            if op == OP_TYPE_INT && ops.len() >= 3 && ops[1] == 64 && ops[2] == 0 {
                u64_ty = ops[0];
            } else if matches!(
                op,
                OP_CONSTANT
                    | OP_LOAD
                    | OP_SHIFT_RIGHT_LOGICAL
                    | OP_SHIFT_LEFT_LOGICAL
                    | OP_BITWISE_AND
                    | OP_BITWISE_OR
                    | OP_I_ADD
                    | OP_I_SUB
                    | OP_SELECT
                    | OP_U_CONVERT
                    | OP_FUNCTION_PARAMETER
                    | OP_PHI
            ) && ops.len() >= 2
            {
                ty_of_id.insert(ops[1], ops[0]);
            }
        }
        assert_ne!(u64_ty, 0);
        spv_insts(spv)
            .into_iter()
            .filter(|(op, ops)| {
                matches!(
                    *op,
                    OP_U_LESS_THAN
                        | OP_U_LESS_THAN_EQUAL
                        | OP_U_GREATER_THAN
                        | OP_U_GREATER_THAN_EQUAL
                ) && ops.len() >= 4
                    && (ty_of_id.get(&ops[2]) == Some(&u64_ty)
                        || ty_of_id.get(&ops[3]) == Some(&u64_ty))
            })
            .count()
    };
    assert_eq!(
        count_u64_ucmp(&fast.spirv),
        0,
        "fast_codegen page_base/store_page_base/straddle must emit 0 64-bit unsigned compares"
    );
    assert!(
        count_u64_ucmp(&slow.spirv) >= 6,
        "HAMLET_SPV_FAST=0 fallback should retain legacy 64-bit compares"
    );
}

#[test]
fn p3h_wave32_inverse_ballot_and_wave64_half_select() {
    let words = assemble(vec![
        Inst::Sop1 {
            op: ScalarAlu1Op::AndSaveExecB32,
            sdst: ScalarDst::Sgpr(4),
            src0: Operand::Sgpr(0),
        },
        Inst::Vopc {
            cmp: CmpOp::Lt,
            is_float: false,
            signed: false,
            dst: ScalarDst::VccLo,
            src0: Operand::Vgpr(0),
            src1: Operand::InlineInt(8),
        },
        Inst::Vop2 {
            op: VectorAlu2Op::CndmaskB32,
            vdst: 1,
            src0: Operand::InlineInt(1),
            vsrc1: 0,
        },
    ]);
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));
    let mut opts64 = compute_opts();
    opts64.local_size = [64, 1, 1];
    opts64.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false));

    crate::set_spv_opt_override(Some(true), Some(false));
    let w32_fast = compile_rdna_to_spirv(&words, &opts32).expect("p3h w32 fast");
    let w64_fast = compile_rdna_to_spirv(&words, &opts64).expect("p3h w64 fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let w32_slow = compile_rdna_to_spirv(&words, &opts32).expect("p3h w32 slow");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&w32_fast.spirv).expect("p3h w32 fast spirv-val");
    validate_spirv(&w64_fast.spirv).expect("p3h w64 fast spirv-val");
    validate_spirv(&w32_slow.spirv).expect("p3h w32 slow spirv-val");

    assert!(
        count_op(&w32_fast.spirv, OP_GROUP_NON_UNIFORM_INVERSE_BALLOT) >= 2,
        "Wave32 fast_codegen must use OpGroupNonUniformInverseBallot for lane_bit/EXEC"
    );
    assert_eq!(
        count_op(&w32_slow.spirv, OP_GROUP_NON_UNIFORM_INVERSE_BALLOT),
        0,
        "HAMLET_SPV_FAST=0 must not emit OpGroupNonUniformInverseBallot"
    );
    assert_eq!(
        count_op(&w64_fast.spirv, OP_GROUP_NON_UNIFORM_INVERSE_BALLOT),
        0,
        "Wave64 must use 32-bit half-select instead of OpGroupNonUniformInverseBallot"
    );
}

#[test]
fn p3h_spill_only_vgpr_promotion_and_negative_taint() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    // v10 is touched exclusively by constant-lane WritelaneB32 / ReadLaneB32 -> promoted.
    let pure_spill = assemble(vec![
        Inst::Vop3 {
            op: VectorAlu3Op::WritelaneB32,
            vdst: 10,
            src0: Operand::Sgpr(0),
            src1: Operand::InlineInt(3),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst: 4,
            src0: Operand::Vgpr(10),
            src1: Operand::InlineInt(3),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
    ]);
    // Same shader, but v10 is also used by a VALU op -> tainted, must NOT promote.
    let tainted_spill = assemble(vec![
        Inst::Vop2 {
            op: VectorAlu2Op::AddF32,
            vdst: 10,
            src0: Operand::Vgpr(0),
            vsrc1: 10,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::WritelaneB32,
            vdst: 10,
            src0: Operand::Sgpr(0),
            src1: Operand::InlineInt(3),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst: 4,
            src0: Operand::Vgpr(10),
            src1: Operand::InlineInt(3),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
    ]);

    crate::set_spv_opt_override(Some(true), Some(false));
    let pure_fast = compile_rdna_to_spirv(&pure_spill, &opts32).expect("p3h pure spill fast");
    let taint_fast = compile_rdna_to_spirv(&tainted_spill, &opts32).expect("p3h tainted spill fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let pure_slow = compile_rdna_to_spirv(&pure_spill, &opts32).expect("p3h pure spill slow");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&pure_fast.spirv).expect("p3h pure_fast spirv-val");
    validate_spirv(&taint_fast.spirv).expect("p3h taint_fast spirv-val");
    validate_spirv(&pure_slow.spirv).expect("p3h pure_slow spirv-val");

    assert_eq!(
        count_op(&pure_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST)
            + count_op(&pure_fast.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE),
        0,
        "spill-only VGPR v10 must be promoted to scalar Function shadow"
    );
    assert!(
        count_op(&pure_slow.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE) >= 1,
        "HAMLET_SPV_FAST=0 must keep subgroup shuffle"
    );
    assert!(
        count_op(&taint_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST) >= 1,
        "VGPR with any non-spill use must stay tainted and use Broadcast"
    );
}

#[test]
fn p3h_mimg_descriptor_uniformity_and_typed_fast_path() {
    let words = assemble(vec![
        mimg(MimgOp::SampleL, MimgDim::D2, 4, 0xF, false),
        Inst::Mubuf {
            op: MubufOp::LoadFormatXyzw,
            vdata: 8,
            vaddr: 0,
            srsrc: 12,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: false,
            idxen: true,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
        Inst::Mubuf {
            op: MubufOp::StoreFormatXyzw,
            vdata: 8,
            vaddr: 0,
            srsrc: 12,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: false,
            idxen: true,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
    ]);
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("p3h mimg+typed fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let slow = compile_rdna_to_spirv(&words, &opts32).expect("p3h mimg+typed slow");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&fast.spirv).expect("p3h mimg+typed fast spirv-val");
    validate_spirv(&slow.spirv).expect("p3h mimg+typed slow spirv-val");

    assert!(
        count_op(&fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 4,
        "Mimg image/sampler indices and typed descriptor d3 must use BroadcastFirst under fast_codegen"
    );
    assert_eq!(
        count_op(&slow.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
        0,
        "HAMLET_SPV_FAST=0 must not emit BroadcastFirst"
    );
    // Positive check for typed fast-path selection branches (`fast` adds a fast load branch and
    // a fast store encode-skip branch compared to `slow`).
    assert!(
        count_op(&fast.spirv, OP_SELECTION_MERGE) >= count_op(&slow.spirv, OP_SELECTION_MERGE) + 2,
        "fast_codegen must emit the raw/W32 fast-path selection branches for LoadFormat and StoreFormat"
    );

    // Negative check for d16 typed forms + positive check for atomic64_image_slot_index BroadcastFirst.
    let d16_and_a64 = assemble(vec![
        mimg(MimgOp::AtomicAdd, MimgDim::D2, 4, 0x3, true),
        Inst::Mubuf {
            op: MubufOp::LoadFormatD16Xyzw,
            vdata: 8,
            vaddr: 0,
            srsrc: 12,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: false,
            idxen: true,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
        Inst::Mubuf {
            op: MubufOp::StoreFormatD16Xyzw,
            vdata: 8,
            vaddr: 0,
            srsrc: 12,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: false,
            idxen: true,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        },
    ]);
    crate::set_spv_opt_override(Some(true), Some(false));
    let d16_fast = compile_rdna_to_spirv(&d16_and_a64, &opts32).expect("p3h d16+a64 fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let d16_slow = compile_rdna_to_spirv(&d16_and_a64, &opts32).expect("p3h d16+a64 slow");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&d16_fast.spirv).expect("p3h d16+a64 fast spirv-val");
    validate_spirv(&d16_slow.spirv).expect("p3h d16+a64 slow spirv-val");
    assert!(
        count_op(&d16_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 3,
        "atomic64_image_slot_index and d16 typed d3 must use BroadcastFirst"
    );
    // Phase 4B-2: d16 typed forms call shared per-module typed helpers + single-lookup
    // `store_page_entry_with_run` (no inline 100-insn decode/encode bloat).
    assert!(
        count_op(&d16_fast.spirv, OP_FUNCTION) >= 3,
        "d16 typed forms must share per-module typed helpers"
    );
}

#[test]
fn p3h_32bit_page_math_equivalence_and_edge_cases() {
    use crate::emit::{
        GUEST_HIGH_FIRST, GUEST_TABLE_PAGES, STORE_GUARD_PAGES, STORE_HIGH_GUARD_FIRST,
    };

    let page_idx_old = |va: u64| -> u64 {
        let raw = va >> 16;
        if raw < GUEST_TABLE_PAGES as u64 { raw } else { 0 }
    };
    let page_idx_new = |va: u64| -> u64 {
        let lo = va as u32;
        let hi = (va >> 32) as u32;
        let in_space = hi < (GUEST_TABLE_PAGES >> 16);
        let raw = (lo >> 16) | (hi << 16);
        let idx = if in_space { raw } else { 0 };
        ((idx << 3) as u64) >> 3
    };
    let store_mapped_old = |va: u64| -> (bool, u64) {
        let raw = va >> 16;
        let in_low = raw < STORE_HIGH_GUARD_FIRST as u64 && raw >= STORE_GUARD_PAGES as u64;
        let in_high = raw >= GUEST_HIGH_FIRST as u64 && raw < GUEST_TABLE_PAGES as u64;
        let mapped = in_low || in_high;
        (mapped, if mapped { raw } else { 0 })
    };
    let store_mapped_new = |va: u64| -> (bool, u64) {
        let lo = va as u32;
        let hi = (va >> 32) as u32;
        let lo_page = lo >> 16;
        let in_low = hi == 0
            && lo_page.wrapping_sub(STORE_GUARD_PAGES)
                < (STORE_HIGH_GUARD_FIRST - STORE_GUARD_PAGES);
        let in_high = hi.wrapping_sub(1) < ((GUEST_TABLE_PAGES >> 16) - 1);
        let mapped = in_low || in_high;
        let raw = lo_page | (hi << 16);
        let idx = if mapped { raw } else { 0 };
        (mapped, ((idx << 3) as u64) >> 3)
    };

    let boundary_vas = [
        0u64,
        0xFFFF,
        0x00FF_FFFF,
        0x0100_0000,
        0xEFFF_FFFF,
        0xF000_0000,
        0xFFFF_FFF8,
        0xFFFF_FFFF,
        0x0001_0000_0000,
        0x0001_0000_FF80,
        0x0001_0000_FF81,
        0x000F_FFFF_0000,
        0x000F_FFFF_FFF9,
        0x000F_FFFF_FFFF,
        0x0010_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    for va in boundary_vas {
        assert_eq!(page_idx_new(va), page_idx_old(va), "page_base mismatch for {va:#x}");
        assert_eq!(
            store_mapped_new(va),
            store_mapped_old(va),
            "store_page_base mismatch for {va:#x}"
        );
        for n in [2u32, 3, 4, 8, 16] {
            let off64 = va & 0xFFFF;
            let off32 = (va as u32) & 0xFFFF;
            assert_eq!(
                off32 <= 0x1_0000 - 4 * n,
                off64 <= 0x1_0000 - 4 * n as u64,
                "fits mismatch va={va:#x} n={n}"
            );
            for k in 0..n {
                let in_lo_old = (off64 + 4 * (k as u64)) < 0x1_0000;
                let in_lo_new = if k == 0 { true } else { off32 < 0x1_0000 - 4 * k };
                assert_eq!(in_lo_new, in_lo_old, "in_lo mismatch va={va:#x} n={n} k={k}");
                let in_page_old = va.wrapping_add(4 * k as u64) & 0xFFFF;
                let in_page_new = (off32.wrapping_add(4 * k) & 0xFFFF) as u64;
                assert_eq!(in_page_new, in_page_old, "in_page mismatch va={va:#x} n={n} k={k}");
            }
        }
    }

    // Partial-wave promotion: spill-only VGPR with both in-range (< 8) and OOB (>= 8) lanes.
    let mut pw_opts = compute_opts();
    pw_opts.local_size = [8, 1, 1];
    pw_opts.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));
    let pw_words = assemble(vec![
        Inst::Vop3 {
            op: VectorAlu3Op::WritelaneB32,
            vdst: 40,
            src0: Operand::Sgpr(0),
            src1: Operand::InlineInt(3),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::WritelaneB32,
            vdst: 40,
            src0: Operand::Sgpr(1),
            src1: Operand::InlineInt(15),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst: 4,
            src0: Operand::Vgpr(40),
            src1: Operand::InlineInt(3),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst: 5,
            src0: Operand::Vgpr(40),
            src1: Operand::InlineInt(15),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
    ]);
    crate::set_spv_opt_override(Some(true), Some(false));
    let pw_fast = compile_rdna_to_spirv(&pw_words, &pw_opts).expect("p3h partial-wave spill promo");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&pw_fast.spirv).expect("p3h partial-wave spill promo spirv-val");
    assert_eq!(
        count_op(&pw_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST)
            + count_op(&pw_fast.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE),
        0,
        "partial-wave spill-only VGPR with in-range + OOB lanes must promote all slots"
    );

    // Mesh ABI v5 protection: v5 is ABI-seeded in Mesh and must NOT be promoted.
    let mesh_v5 = assemble(vec![
        Inst::Vop3 {
            op: VectorAlu3Op::WritelaneB32,
            vdst: 5,
            src0: Operand::Sgpr(8),
            src1: Operand::InlineInt(2),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst: 9,
            src0: Operand::Vgpr(5),
            src1: Operand::InlineInt(2),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
    ]);
    crate::set_spv_opt_override(Some(true), Some(false));
    let mesh_fast = compile_rdna_to_spirv(&mesh_v5, &mesh_opts()).expect("p3h mesh v5");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&mesh_fast.spirv).expect("p3h mesh v5 spirv-val");
    assert!(
        count_op(&mesh_fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST) >= 1,
        "Mesh ABI-seeded v5 must never be promoted as a spill-only VGPR"
    );

    // Wave64 fast_codegen lane_bit must emit zero 64-bit OpShiftRightLogical.
    let w64_words = assemble(vec![
        Inst::Sop1 {
            op: ScalarAlu1Op::AndSaveExecB64,
            sdst: ScalarDst::Sgpr(4),
            src0: Operand::Sgpr(0),
        },
        Inst::Vopc {
            cmp: CmpOp::Lt,
            is_float: false,
            signed: false,
            dst: ScalarDst::VccLo,
            src0: Operand::Vgpr(0),
            src1: Operand::InlineInt(8),
        },
        Inst::Vop2 {
            op: VectorAlu2Op::CndmaskB32,
            vdst: 1,
            src0: Operand::InlineInt(1),
            vsrc1: 0,
        },
    ]);
    let mut opts64 = compute_opts();
    opts64.local_size = [64, 1, 1];
    opts64.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false));
    crate::set_spv_opt_override(Some(true), Some(false));
    let w64_fast = compile_rdna_to_spirv(&w64_words, &opts64).expect("p3h w64 no-64-shr");
    let px_fast = compile_rdna_to_spirv(&w64_words, &pixel_opts()).expect("p3h pixel lane_bit");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&w64_fast.spirv).expect("p3h w64 no-64-shr spirv-val");
    validate_spirv(&px_fast.spirv).expect("p3h pixel lane_bit spirv-val");
    // Only u64_hi() uses 64-bit OpShiftRightLogical (by 32); lane_bit itself must not shift by lane_id.
    let count_nonconst_u64_shr = |spv: &[u32]| -> usize {
        let mut u64_ty = 0u32;
        let mut consts: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (op, ops) in spv_insts(spv) {
            if op == OP_TYPE_INT && ops.len() >= 3 && ops[1] == 64 && ops[2] == 0 {
                u64_ty = ops[0];
            } else if op == OP_CONSTANT && ops.len() >= 2 {
                consts.insert(ops[1]);
            }
        }
        spv_insts(spv)
            .into_iter()
            .filter(|(op, ops)| {
                *op == OP_SHIFT_RIGHT_LOGICAL
                    && ops.len() >= 4
                    && ops[0] == u64_ty
                    && !consts.contains(&ops[3])
            })
            .count()
    };
    assert_eq!(
        count_nonconst_u64_shr(&w64_fast.spirv),
        0,
        "Wave64 fast_codegen lane_bit must emit zero variable 64-bit shifts"
    );
    assert_eq!(
        count_nonconst_u64_shr(&px_fast.spirv),
        0,
        "single-lane pixel lane_bit must emit zero variable 64-bit shifts"
    );
}

#[test]
fn p4b2_smem_burst_loop_hoist_mubuf_cluster_and_sub_dword_load_validate() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    // 1. Consecutive + non-adjacent Smem burst + loop-invariant Smem + Mubuf load cluster + sub-dword loads.
    let mut a = RdnaAssembler::new();
    // Consecutive 4-load Smem burst on s[0:1].
    for (k, sdst) in [16u8, 20, 24, 28].into_iter().enumerate() {
        a.inst(Inst::Smem {
            op: SmemOp::LoadDwordx4,
            sdst: ScalarDst::Sgpr(sdst),
            sbase: 0,
            soffset: None,
            offset: (k as i32) * 16,
            glc: false,
            dlc: false,
        });
    }
    // Intervening ALU that does not touch s[0:1], then another load from s[0:1] (reuses BB span).
    a.vop2(VectorAlu2Op::AddF32, 2, Operand::Vgpr(0), 0);
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx2,
        sdst: ScalarDst::Sgpr(32),
        sbase: 0,
        soffset: None,
        offset: 64,
        glc: false,
        dlc: false,
    });
    // Loop with loop-invariant s[2:3] Smem load.
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(40), Operand::InlineInt(4));
    a.label("p4b2_loop");
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(44),
        sbase: 2,
        soffset: Some(Operand::Sgpr(40)),
        offset: 0,
        glc: false,
        dlc: false,
    });
    a.sop2(ScalarAlu2Op::SubU32, ScalarDst::Sgpr(40), Operand::Sgpr(40), Operand::InlineInt(1));
    a.sopc(CmpOp::Gt, false, Operand::Sgpr(40), Operand::InlineInt(0));
    a.s_branch(BranchCond::Scc1, "p4b2_loop");

    // Consecutive Mubuf raw load cluster on s[8:11] + vaddr v0.
    for (k, vdata) in [4u8, 8, 12].into_iter().enumerate() {
        a.inst(Inst::Mubuf {
            op: MubufOp::LoadDwordx4,
            vdata,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: (k as u16) * 16,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        });
    }
    // Native 8-bit and 16-bit sub-dword loads.
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadUbyte,
        vdata: 20,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadSshort,
        vdata: 21,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 2,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.s_endpgm();
    let words = a.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("p4b2 mem fast compile");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&fast.spirv).expect("p4b2 mem fast spirv-val");
    let has_cap = |spv: &[u32], cap: u32| {
        spv_insts(spv)
            .into_iter()
            .any(|(o, ops)| o == OP_CAPABILITY && ops.first() == Some(&cap))
    };
    assert!(
        has_cap(&fast.spirv, CAP_STORAGE_BUFFER_8BIT_ACCESS)
            && has_cap(&fast.spirv, CAP_STORAGE_BUFFER_16BIT_ACCESS),
        "fast load_sub_dword must use native 8-bit and 16-bit PSB loads"
    );
    let dont_inline = spv_insts(&fast.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_FUNCTION && ops.get(2) == Some(&FUNC_CTRL_DONT_INLINE))
        .count();
    assert_eq!(dont_inline, 0, "Phase 4B-2 must emit 0 FUNC_CTRL_DONT_INLINE functions");
}

#[test]
fn p4b2_wave32_u32_masks_high_sgpr_spill_promo_and_def_assigned_init() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    // Wave32 shader touching 92 static SGPRs (> old static 84 cap!), pure spill-only v20,
    // VCC_LO + independent VCC_HI (`s107`), Vopc, Cndmask, and SaveExecB32.
    let mut insts = Vec::new();
    for s in 4..96u8 {
        insts.push(Inst::Sop1 {
            op: ScalarAlu1Op::MovB32,
            sdst: ScalarDst::Sgpr(s),
            src0: Operand::InlineInt(1),
        });
    }
    insts.extend([
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::VccHi, src0: Operand::Literal(0xCAFE_BABE) },
        Inst::Vopc {
            cmp: CmpOp::Lt,
            is_float: false,
            signed: false,
            dst: ScalarDst::VccLo,
            src0: Operand::Vgpr(0),
            src1: Operand::InlineInt(16),
        },
        Inst::Vop2 { op: VectorAlu2Op::CndmaskB32, vdst: 1, src0: Operand::InlineInt(0), vsrc1: 0 },
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(4), src0: Operand::VccLo },
        Inst::Sop2 { op: ScalarAlu2Op::AddU32, sdst: ScalarDst::Sgpr(5), src0: Operand::VccHi, src1: Operand::InlineInt(1) },
        Inst::Vop3 {
            op: VectorAlu3Op::WritelaneB32,
            vdst: 20,
            src0: Operand::Sgpr(5),
            src1: Operand::InlineInt(2),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst: 6,
            src0: Operand::Vgpr(20),
            src1: Operand::InlineInt(2),
            src2: Operand::InlineInt(0),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
    ]);
    let words = assemble(insts);

    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("p4b2 wave32 fast compile");
    crate::set_spv_opt_override(Some(false), Some(false));
    let slow = compile_rdna_to_spirv(&words, &opts32).expect("p4b2 wave32 slow compile");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&fast.spirv).expect("p4b2 wave32 fast spirv-val");
    validate_spirv(&slow.spirv).expect("p4b2 wave32 slow spirv-val");

    // Pure Wave32 masks emit 0 OpUConvert (no u32 <-> u64 EXEC/VCC round-trips).
    assert_eq!(
        count_op(&fast.spirv, OP_U_CONVERT),
        0,
        "native Wave32 u32 EXEC/VCC masks must emit 0 OpUConvert"
    );
    // High-SGPR shader (92 SGPRs > old 84 budget) still promotes pure spill-only v20!
    assert_eq!(
        count_op(&fast.spirv, OP_GROUP_NON_UNIFORM_BROADCAST)
            + count_op(&fast.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE),
        0,
        "liveness-aware spill promo must promote pure spill-only v20 even with 92 static SGPRs"
    );
    // Definite-assignment init elides ~90 dead entry zero-stores.
    assert!(
        count_op(&fast.spirv, OP_STORE) + 60 < count_op(&slow.spirv, OP_STORE),
        "definite-assignment init must elide dead entry zero-stores (fast={} slow={})",
        count_op(&fast.spirv, OP_STORE),
        count_op(&slow.spirv, OP_STORE)
    );
}

#[test]
fn p4b2_top_uber_shader_validates_and_shrinks() {
    // Phase 4B-2 legacy software PT loop-hoist / PT-load reduction baseline check.
    let _legacy_pt = crate::SparseVaGuard::set(false);
    let path = std::path::Path::new(
        r"D:\gw\hamlet\runtime-data\m7v2\cache-m7v2-p3h\v1\code\8acadea604899f80.bin",
    );
    if !path.exists() {
        return;
    }
    let bytes = std::fs::read(path).expect("read 8acadea604899f80.bin");
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));
    crate::set_spv_opt_override(Some(true), Some(false));
    let compiled = compile_rdna_to_spirv(&words, &opts32).expect("compile 8acadea604899f80");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&compiled.spirv).expect("spirv-val 8acadea604899f80");

    let n_words = compiled.spirv.len();
    let n_uconv = count_op(&compiled.spirv, OP_U_CONVERT);
    let n_br = count_op(&compiled.spirv, OP_BRANCH_CONDITIONAL);
    let n_sel = count_op(&compiled.spirv, OP_SELECT);
    let n_bf = count_op(&compiled.spirv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST);
    let n_bc = count_op(&compiled.spirv, OP_GROUP_NON_UNIFORM_BROADCAST);
    let n_pt_loads = spv_insts(&compiled.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_LOAD && ops.len() >= 5 && ops[3] == MEM_OP_ALIGNED && ops[4] == 8)
        .count();
    let n_dont_inline = spv_insts(&compiled.spirv)
        .into_iter()
        .filter(|(o, ops)| *o == OP_FUNCTION && ops.get(2) == Some(&FUNC_CTRL_DONT_INLINE))
        .count();
    eprintln!(
        "[p4b2-uber] 8acadea604899f80: words={n_words} (p3h=1100984) pt_loads={n_pt_loads} (p3h=1315) uconv={n_uconv} (p3h=23314) br={n_br} (p3h=3657) sel={n_sel} (p3h=11603) bf={n_bf} (p3h=3278) bc={n_bc} (p3h=739) dont_inline={n_dont_inline}"
    );
    assert_eq!(n_dont_inline, 0);
    assert!(n_words < 975_000, "expected >= 125k SPIR-V word reduction vs 1.10M p3h baseline, got {n_words}");
    assert!(n_pt_loads < 920, "expected >= 30% PT-load cut vs 1,315 p3h baseline, got {n_pt_loads}");
    assert!(n_uconv < 11_000, "expected > 50% Wave32 OpUConvert cut vs 23,314 p3h baseline, got {n_uconv}");
}

#[test]
fn p4b2_def_assigned_preserves_entry_zero_init_for_partial_rmw_and_cross_lane_ops() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    // Count distinct Function-scoped u32 variables zero-stored in `main`'s entry block
    // (`OpStore <var> <const_u32_0>` before the first terminator).
    let entry_zero_store_vars = |spv: &[u32]| -> usize {
        let insts = spv_insts(spv);
        let mut main_fn = 0u32;
        let mut ty_u32 = 0u32;
        let mut ptr_fn_u32 = 0u32;
        let mut zero_u32_consts = std::collections::HashSet::new();
        let mut fn_u32_vars = std::collections::HashSet::new();
        for &(op, ref ops) in &insts {
            if op == OP_ENTRY_POINT && ops.len() >= 2 {
                main_fn = ops[1];
            } else if op == OP_TYPE_INT && ops.len() >= 3 && ops[1] == 32 && ops[2] == 0 {
                ty_u32 = ops[0];
            } else if op == OP_TYPE_POINTER
                && ops.len() >= 3
                && ops[1] == SC_FUNCTION
                && ops[2] == ty_u32
            {
                ptr_fn_u32 = ops[0];
            } else if op == OP_CONSTANT && ops.len() >= 3 && ops[0] == ty_u32 && ops[2] == 0 {
                zero_u32_consts.insert(ops[1]);
            }
        }
        let mut in_main = false;
        let mut in_entry = false;
        let mut stored = std::collections::HashSet::new();
        for &(op, ref ops) in &insts {
            if op == OP_FUNCTION && ops.len() >= 2 && ops[1] == main_fn {
                in_main = true;
                continue;
            }
            if !in_main {
                continue;
            }
            if op == OP_LABEL {
                if !in_entry {
                    in_entry = true;
                } else {
                    break;
                }
                continue;
            }
            if op == OP_FUNCTION_END {
                break;
            }
            if !in_entry {
                continue;
            }
            if op == OP_VARIABLE && ops.len() >= 3 && ops[0] == ptr_fn_u32 && ops[2] == SC_FUNCTION {
                fn_u32_vars.insert(ops[1]);
            } else if op == OP_STORE
                && ops.len() >= 2
                && fn_u32_vars.contains(&ops[0])
                && zero_u32_consts.contains(&ops[1])
            {
                stored.insert(ops[0]);
            } else if matches!(
                op,
                OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_RETURN_VALUE
            ) {
                break;
            }
        }
        stored.len()
    };

    let compile_fast = |label: &str, insts: Vec<Inst>| -> usize {
        let words = assemble(insts);
        crate::set_spv_opt_override(Some(true), Some(false));
        let fast = compile_rdna_to_spirv(&words, &opts32)
            .unwrap_or_else(|e| panic!("{label} fast compile: {e}"));
        crate::set_spv_opt_override(None, None);
        validate_spirv(&fast.spirv).unwrap_or_else(|e| panic!("{label} fast spirv-val: {e}"));
        entry_zero_store_vars(&fast.spirv)
    };

    // Baseline empty shader (only EXEC/VCC/SCC/etc. machinery).
    let base = compile_fast("empty baseline", vec![]);

    // Controls: full unconditional SGPR / VGPR overwrite MUST elide entry zero-init (`== base`).
    // Use s20 (above 16 ABI user SGPRs) and v10 (above ABI v0).
    let c_smov = compile_fast(
        "control s_mov_b32",
        vec![Inst::Sop1 {
            op: ScalarAlu1Op::MovB32,
            sdst: ScalarDst::Sgpr(20),
            src0: Operand::InlineInt(1),
        }],
    );
    assert_eq!(c_smov, base, "control s_mov_b32 must elide s20 entry zero-init (got {c_smov}, base={base})");

    let c_vmov = compile_fast(
        "control v_mov_b32",
        vec![Inst::Vop1 {
            op: VectorAlu1Op::MovB32,
            vdst: 10,
            src0: Operand::InlineInt(1),
        }],
    );
    assert_eq!(c_vmov, base, "control v_mov_b32 must elide v10 entry zero-init (got {c_vmov}, base={base})");

    // Control touching v0 + full overwrite of v10 (`v_mov_b32 v10, v0`): v10 entry zero-init is elided.
    let base_v0 = compile_fast(
        "control v_mov_b32 from v0",
        vec![Inst::Vop1 {
            op: VectorAlu1Op::MovB32,
            vdst: 10,
            src0: Operand::Vgpr(0),
        }],
    );

    // Conditional / RMW SGPR ops must KEEP entry zero-init on s20 (`base + 1`).
    for (label, op) in [
        ("s_cmov_b32", ScalarAlu1Op::CmovB32),
        ("s_bitset1_b32", ScalarAlu1Op::Bitset1B32),
    ] {
        let got = compile_fast(
            label,
            vec![Inst::Sop1 {
                op,
                sdst: ScalarDst::Sgpr(20),
                src0: Operand::InlineInt(1),
            }],
        );
        assert_eq!(got, base + 1, "{label} must keep entry zero-init on s20 (got={got} base={base})");
    }

    // Partial / 16-bit-preserving / RMW VGPR ops must KEEP entry zero-init on v10 (`base_v0 + 1`).
    let partial_vgpr_cases: Vec<(&str, Vec<Inst>)> = vec![
        (
            "v_cvt_f16_f32",
            vec![Inst::Vop1 {
                op: VectorAlu1Op::CvtF16F32,
                vdst: 10,
                src0: Operand::Vgpr(0),
            }],
        ),
        (
            "v_swap_b32",
            vec![Inst::Vop1 {
                op: VectorAlu1Op::SwapB32,
                vdst: 10,
                src0: Operand::Vgpr(0),
            }],
        ),
        (
            "v_fma_mixlo_f16",
            vec![Inst::Vop3p {
                op: Vop3pOp::FmaMixloF16,
                vdst: 10,
                src0: Operand::Vgpr(0),
                src1: Operand::Vgpr(0),
                src2: Operand::Vgpr(0),
                clamp: false,
                op_sel: 0,
                op_sel_hi: 0,
                neg_lo: 0,
                neg_hi: 0,
            }],
        ),
    ];
    for (label, insts) in partial_vgpr_cases {
        let got = compile_fast(label, insts);
        assert_eq!(
            got,
            base_v0 + 1,
            "{label} must keep entry zero-init on v10 (got={got} base_v0={base_v0})"
        );
    }

    // D16 MUBUF load preserves upper 16 bits of vdata, unlike full-dword MUBUF load (`+1` zero-init).
    let mubuf_full = compile_fast(
        "control buffer_load_dword",
        vec![Inst::Mubuf {
            op: MubufOp::LoadDword,
            vdata: 10,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        }],
    );
    let mubuf_d16 = compile_fast(
        "buffer_load_format_d16_x",
        vec![Inst::Mubuf {
            op: MubufOp::LoadFormatD16X,
            vdata: 10,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: 0,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        }],
    );
    assert_eq!(
        mubuf_d16,
        mubuf_full + 1,
        "buffer_load_format_d16_x must keep entry zero-init on v10 (d16={mubuf_d16} full={mubuf_full})"
    );

    // Cross-lane DS ops (`ds_bpermute_b32` reading `data0` and `ds_swizzle_b32` reading `addr`):
    // EVEN WHEN `v10` is unconditionally written by `v_mov_b32 v10, v0` in block 0, inactive lanes
    // can be read by the cross-lane shuffle, so `v10` MUST retain entry zero-init!
    // Both `v10` (cross-lane read) and `v11` (DS dst) keep entry zero-init -> `base_v0 + 2`.
    let got_bp = compile_fast(
        "ds_bpermute_b32",
        vec![
            Inst::Vop1 {
                op: VectorAlu1Op::MovB32,
                vdst: 10,
                src0: Operand::Vgpr(0),
            },
            Inst::Ds {
                op: DsOp::BpermuteB32,
                vdst: 11,
                addr: 0,
                data0: 10,
                offset0: 0,
                offset1: 0,
            },
        ],
    );
    assert_eq!(
        got_bp,
        base_v0 + 2,
        "ds_bpermute_b32 data0 (v10) must keep entry zero-init even after v_mov_b32 (got={got_bp} base_v0={base_v0})"
    );

    let got_sw = compile_fast(
        "ds_swizzle_b32",
        vec![
            Inst::Vop1 {
                op: VectorAlu1Op::MovB32,
                vdst: 10,
                src0: Operand::Vgpr(0),
            },
            Inst::Ds {
                op: DsOp::SwizzleB32,
                vdst: 11,
                addr: 10,
                data0: 0,
                offset0: 0,
                offset1: 0,
            },
        ],
    );
    assert_eq!(
        got_sw,
        base_v0 + 2,
        "ds_swizzle_b32 addr (v10) must keep entry zero-init even after v_mov_b32 (got={got_sw} base_v0={base_v0})"
    );
}

#[test]
fn p4c3_ssa_forwarding_dual_f32_cache_and_const_bitcast_elision() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    let mut a = RdnaAssembler::new();
    // Long FP32 chain on v1..v4 starting from v0 + inline/literal float constants, ending in a store.
    a.vop1(VectorAlu1Op::CvtF32U32, 1, Operand::Vgpr(0));
    a.vop2(VectorAlu2Op::MulF32, 2, Operand::InlineFloat(0x3F00_0000), 1); // 0.5 * v1
    a.vop2(VectorAlu2Op::AddF32, 3, Operand::InlineFloat(0x3F80_0000), 2); // 1.0 + v2
    a.vop2(VectorAlu2Op::FmacF32, 3, Operand::Vgpr(1), 2);
    a.inst(Inst::Vop2K {
        op: Vop2KOp::FmaakF32,
        vdst: 4,
        src0: Operand::Vgpr(3),
        vsrc1: 2,
        k: 0x4000_0000, // 2.0f
    });
    a.vop3(VectorAlu3Op::FmaF32, 1, Operand::Vgpr(4), Operand::Vgpr(3), Operand::Vgpr(2));
    a.vop2(VectorAlu2Op::MinF32, 2, Operand::Vgpr(1), 4);
    a.vop2(VectorAlu2Op::MaxF32, 3, Operand::Vgpr(2), 1);
    a.vop1(VectorAlu1Op::RcpF32, 4, Operand::Vgpr(3));
    a.vop2(VectorAlu2Op::MulF32, 1, Operand::Vgpr(4), 3);
    a.vop1(VectorAlu1Op::CvtU32F32, 2, Operand::Vgpr(1));
    // Store v2 so it is observed (otherwise dead-store elision drops all dead VGPRs!).
    a.inst(Inst::Global {
        op: GlobalMemOp::StoreDword,
        vdst: 0,
        vaddr: 0,
        vdata: 2,
        saddr: Some(0),
        offset: 0,
    });
    a.s_endpgm();
    let words = a.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("p4c3 ssa fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let slow = compile_rdna_to_spirv(&words, &opts32).expect("p4c3 ssa slow");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&fast.spirv).expect("p4c3 ssa fast spirv-val");
    validate_spirv(&slow.spirv).expect("p4c3 ssa slow spirv-val");

    let fast_bc = count_op(&fast.spirv, OP_BITCAST);
    let slow_bc = count_op(&slow.spirv, OP_BITCAST);
    let fast_ld = count_op(&fast.spirv, OP_LOAD);
    let slow_ld = count_op(&slow.spirv, OP_LOAD);
    let fast_st = count_op(&fast.spirv, OP_STORE);
    let slow_st = count_op(&slow.spirv, OP_STORE);
    assert!(
        fast_bc <= 4 && fast_bc * 4 < slow_bc,
        "dual f32/u32 SSA cache must eliminate nearly all FP32 bitcasts (fast={fast_bc}, slow={slow_bc})"
    );
    assert!(
        fast_ld + 10 < slow_ld,
        "intra-BB SSA forwarding must cut OpLoad drastically (fast={fast_ld}, slow={slow_ld})"
    );
    assert!(
        fast_st + 8 < slow_st,
        "intra-BB SSA forwarding must cut OpStore drastically (fast={fast_st}, slow={slow_st})"
    );
}

#[test]
fn p4c3_var_scc_bool_and_dead_scc_elision() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    let mut a = RdnaAssembler::new();
    // Chain of SALU ops whose SCC writes are all dead except the final `s_cmp_eq_u32` feeding `s_cbranch_scc1`.
    a.sop2(ScalarAlu2Op::AddU32, ScalarDst::Sgpr(10), Operand::Sgpr(0), Operand::InlineInt(1));
    a.sop2(ScalarAlu2Op::SubI32, ScalarDst::Sgpr(11), Operand::Sgpr(10), Operand::InlineInt(2));
    a.sop2(ScalarAlu2Op::AndB32, ScalarDst::Sgpr(12), Operand::Sgpr(11), Operand::InlineInt(7));
    a.sop2(ScalarAlu2Op::Lshl1AddU32, ScalarDst::Sgpr(13), Operand::Sgpr(12), Operand::Sgpr(10));
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(10), Operand::InlineInt(0)); // DEAD compare!
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(13), Operand::InlineInt(42)); // LIVE compare
    a.s_branch(BranchCond::Scc1, "done");
    a.vop2(VectorAlu2Op::AddNcU32, 1, Operand::Sgpr(13), 0);
    a.label("done");
    a.s_endpgm();
    let words = a.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("p4c3 scc fast");
    crate::set_spv_opt_override(Some(false), Some(false));
    let slow = compile_rdna_to_spirv(&words, &opts32).expect("p4c3 scc slow");
    crate::set_spv_opt_override(None, None);

    validate_spirv(&fast.spirv).expect("p4c3 scc fast spirv-val");
    validate_spirv(&slow.spirv).expect("p4c3 scc slow spirv-val");

    let fast_sel = count_op(&fast.spirv, OP_SELECT);
    let slow_sel = count_op(&slow.spirv, OP_SELECT);
    // In fast mode, var_scc is ty_bool and all 5 dead SCC writes are completely skipped (only the
    // branch target OpSelect remains, vs 6+ OpSelects in slow mode).
    assert!(
        fast_sel + 4 < slow_sel,
        "ty_bool var_scc + dead-SCC elision must eliminate SCC OpSelects (fast={fast_sel}, slow={slow_sel})"
    );
}

#[test]
fn p4c3_exec_full_reconvergence_and_salu_hoisting() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    let mut a = RdnaAssembler::new();
    // 1. Diverge via `s_and_saveexec_b32 s10, vcc`, run two 4-op VALU bursts separated by an
    //    independent SALU op `s_add_u32 s12, s0, 1` (hoisted ahead -> 1 coalesced `if (lane_active)`),
    //    then reconverge via `s_or_b32 exec_lo, exec_lo, s10` so post-reconvergence VALU needs
    //    ZERO `if (lane_active)` and ZERO `OpSelect`!
    a.inst(Inst::Vopc {
        cmp: CmpOp::Gt,
        is_float: false,
        signed: false,
        dst: ScalarDst::VccLo,
        src0: Operand::Vgpr(0),
        src1: Operand::InlineInt(0),
    });
    a.sop1(ScalarAlu1Op::AndSaveExecB32, ScalarDst::Sgpr(10), Operand::VccLo);
    // 4 pure VALU ops
    for k in 1..=4u8 {
        a.vop2(VectorAlu2Op::AddNcU32, k, Operand::Vgpr(0), k - 1);
    }
    // Independent pure SALU op (does not clobber any SGPR read by the 4 VALU ops!)
    a.sop2(ScalarAlu2Op::AddU32, ScalarDst::Sgpr(12), Operand::Sgpr(0), Operand::InlineInt(1));
    // 4 more pure VALU ops reading s12 (merged with the first 4 into ONE 8-op `if (lane_active)`!)
    for k in 5..=8u8 {
        a.vop2(VectorAlu2Op::AddNcU32, k, Operand::Sgpr(12), k - 1);
    }
    // Reconverge EXEC back to full wave!
    a.sop2(ScalarAlu2Op::OrB32, ScalarDst::ExecLo, Operand::ExecLo, Operand::Sgpr(10));
    // Post-reconvergence: 8 pure VALU ops that must run unmasked (0 `if (lane_active)`, 0 `OpSelect`).
    for k in 9..=16u8 {
        a.vop2(VectorAlu2Op::AddNcU32, k, Operand::Vgpr(k - 1), k - 2);
    }
    a.s_endpgm();
    let words = a.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let fast = compile_rdna_to_spirv(&words, &opts32).expect("p4c3 reconv fast");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&fast.spirv).expect("p4c3 reconv fast spirv-val");

    let n_br = count_op(&fast.spirv, OP_BRANCH_CONDITIONAL);
    // Exactly ONE `if (lane_active)` branch for the entire shader (two 4-op runs merged via SALU
    // hoisting, and post-reconvergence run needs 0 branches!).
    assert_eq!(
        n_br, 1,
        "expected exactly 1 OpBranchConditional after SALU hoisting + EXEC reconvergence, got {n_br}"
    );
}

#[test]
fn p4c3_branchless_mubuf_load_and_coalesced_smem_labels() {
    let mut opts32 = compute_opts();
    opts32.local_size = [32, 1, 1];
    opts32.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));

    // A. Standalone raw 1-dword Mubuf LoadDword -> 0 branches / 0 extra labels!
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadDword,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.vop2(VectorAlu2Op::AddF32, 5, Operand::Vgpr(4), 4);
    a.s_endpgm();
    let words_m = a.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let m_fast = compile_rdna_to_spirv(&words_m, &opts32).expect("p4c3 mubuf fast");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&m_fast.spirv).expect("p4c3 mubuf fast spirv-val");
    assert_eq!(
        count_op(&m_fast.spirv, OP_BRANCH_CONDITIONAL),
        0,
        "standalone raw 1-dword Mubuf LoadDword must be 0-branch fault-free"
    );
    assert_eq!(
        count_op(&m_fast.spirv, OP_LABEL),
        1,
        "standalone raw 1-dword Mubuf LoadDword must emit only the entry OpLabel"
    );

    // B. 4 non-adjacent read-only (!glc) Smem loads sharing s[0:1] separated by VALU ops ->
    //    coalesced into ONE `if (fits)` diamond at the anchor (1 branch, not 4!) under legacy PT.
    let _legacy_pt = crate::SparseVaGuard::set(false);
    let mut b = RdnaAssembler::new();
    for (k, sdst) in [16u8, 20, 24, 28].into_iter().enumerate() {
        b.inst(Inst::Smem {
            op: SmemOp::LoadDwordx4,
            sdst: ScalarDst::Sgpr(sdst),
            sbase: 0,
            soffset: None,
            offset: (k as i32) * 16,
            glc: false,
            dlc: false,
        });
        b.vop2(VectorAlu2Op::AddF32, 2 + k as u8, Operand::Sgpr(sdst), 0);
    }
    b.s_endpgm();
    let words_s = b.finish();

    crate::set_spv_opt_override(Some(true), Some(false));
    let s_fast = compile_rdna_to_spirv(&words_s, &opts32).expect("p4c3 smem fast");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&s_fast.spirv).expect("p4c3 smem fast spirv-val");
    // Count `OP_BRANCH_CONDITIONAL` inside `main` only (outlined straddle loop helper has its own
    // loop branch).
    let main_id = spv_insts(&s_fast.spirv)
        .into_iter()
        .find_map(|(o, ops)| (o == OP_ENTRY_POINT).then(|| ops[1]))
        .expect("entry point");
    let mut in_main = false;
    let mut main_branches = 0usize;
    for (o, ops) in spv_insts(&s_fast.spirv) {
        if o == OP_FUNCTION {
            in_main = ops.get(1) == Some(&main_id);
        } else if o == OP_FUNCTION_END {
            in_main = false;
        } else if in_main && o == OP_BRANCH_CONDITIONAL {
            main_branches += 1;
        }
    }
    assert_eq!(
        main_branches,
        1,
        "4 non-adjacent read-only Smem loads must coalesce into 1 `if (fits)` diamond in main"
    );
}

#[test]
fn p4c3_target_shaders_metrics_and_validation() {
    // Phase 4C-3 legacy software PT word/label regression guard (sparse VA corpus shrink metrics
    // live in `sparse_va_tests::sparse_va_hot_benchmark_corpus_shaders_validate_and_shrink_spirv`).
    let _legacy_pt = crate::SparseVaGuard::set(false);
    let dir = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m7v2\cache-m7v2-p3h\v1\code");
    let targets = [
        ("8acadea604899f80", ShaderStage::Compute, [32, 1, 1]),
        ("cc3f6347de3e5187", ShaderStage::Compute, [32, 1, 1]),
        ("5ef77f6f0ce1c9fd", ShaderStage::Mesh, [128, 1, 1]),
    ];
    for (hash, stage, local_size) in targets {
        let path = dir.join(format!("{hash}.bin"));
        if !path.exists() {
            eprintln!("[p4c3-metrics] skipping {hash}: {} not present", path.display());
            continue;
        }
        let bytes = std::fs::read(&path).expect("read target shader");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut opts = compute_opts();
        opts.local_size = local_size;
        opts.abi = Some(ShaderAbi::from_pgm_rsrc(stage, 0, 16 << 1, stage != ShaderStage::Mesh));
        crate::set_spv_opt_override(Some(true), Some(false));
        let compiled = compile_rdna_to_spirv(&words, &opts).expect("compile target");
        crate::set_spv_opt_override(None, None);
        validate_spirv(&compiled.spirv).expect("spirv-val target");
        let n_words = compiled.spirv.len();
        let n_ld = count_op(&compiled.spirv, OP_LOAD);
        let n_st = count_op(&compiled.spirv, OP_STORE);
        let n_bc = count_op(&compiled.spirv, OP_BITCAST);
        let n_sel = count_op(&compiled.spirv, OP_SELECT);
        let n_lbl = count_op(&compiled.spirv, OP_LABEL);
        let n_br = count_op(&compiled.spirv, OP_BRANCH_CONDITIONAL);
        eprintln!(
            "[p4c3-metrics] {hash} ({stage:?}, {} rdna, {} bbs): words={n_words} load={n_ld} store={n_st} bitcast={n_bc} select={n_sel} label={n_lbl} br={n_br}",
            compiled.rdna_instruction_count, compiled.block_count
        );
        match hash {
            "8acadea604899f80" => {
                assert!(n_words < 700_000, "8acadea604899f80 words regressed: {n_words}");
                assert!(n_lbl < 5_100, "8acadea604899f80 labels regressed: {n_lbl}");
            }
            "cc3f6347de3e5187" => {
                assert!(n_words < 85_000, "cc3f6347de3e5187 words regressed: {n_words}");
                assert!(n_lbl < 660, "cc3f6347de3e5187 labels regressed: {n_lbl}");
            }
            "5ef77f6f0ce1c9fd" => {
                assert!(n_words < 155_000, "5ef77f6f0ce1c9fd words regressed: {n_words}");
                assert!(n_lbl < 980, "5ef77f6f0ce1c9fd labels regressed: {n_lbl}");
            }
            _ => {}
        }
    }
}

#[test]
fn p4c3_review_regression_guards_validate() {
    use hamlet_rdna::{Inst, Operand, Vop3InterpOp};
    // 1. Vop3Interp::P2F16 reading an SGPR (`s5`) must mark `s5` live across blocks.
    let interp_inst = Inst::Vop3Interp {
        op: Vop3InterpOp::P2F16,
        vdst: 0,
        attr: 0,
        attrchan: 0,
        high: false,
        src: Operand::Vgpr(0),
        src2: Operand::Sgpr(5),
        clamp: false,
        op_sel: 0,
        abs_mask: 0,
        neg_mask: 0,
    };
    assert_ne!(
        crate::emit::inst_read_sgpr_mask(&interp_inst) & (1u128 << 5),
        0,
        "Vop3Interp src2 SGPR must be included in inst_read_sgpr_mask"
    );

    // 2. Standalone 1-dword Smem load emits 0 OpBranchConditional diamonds (4B-aligned never straddles).
    let smem1: Vec<u32> = vec![
        // s_load_dword s4, s[0:1], 0x10 (RDNA2 SMEM: op=0, sbase=0, sdata=4, offset=0x10)
        0xF400_0100, 0x0000_0010,
        // s_endpgm
        0xBF81_0000,
    ];
    let mut opts = compute_opts();
    opts.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true));
    crate::set_spv_opt_override(Some(true), Some(false));
    let s1 = compile_rdna_to_spirv(&smem1, &opts).expect("compile 1-dword smem");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&s1.spirv).expect("spirv-val 1-dword smem");
    assert_eq!(count_op(&s1.spirv, OP_BRANCH_CONDITIONAL), 0, "standalone 1-dword Smem must emit 0 branches");

    // 3. Wave64 + cross-block EXEC reconvergence + dead-store elision + CndmaskB32 with neg_mask bit-exactness.
    let w64_words: Vec<u32> = vec![
        // v_add_f32 v1, v0, v0 (VOP2: op=3, vdst=1, vsrc1=0, src0=v0=0x100)
        0x0602_0100,
        // v_cndmask_b32_e64 v2, -v1, v0, vcc (VOP3: op=0x101, vdst=2, neg=1 -> bit 29 of word1, src0=v1=0x101, src1=v0=0x100, src2=vcc_lo=0x6a)
        0xD501_0002, 0x201A_8201 | 0x101,
        // s_and_saveexec_b64 s[2:3], vcc (SOP1: op=0x24, sdst=2, ssrc0=0x6a)
        0xBE82_246A,
        // s_cbranch_scc0 +1 (SOPP: op=4, imm=1)
        0xBF84_0001,
        // s_mov_b64 exec, s[2:3] (SOP1: op=0x04, sdst=0x7e, ssrc0=2)
        0xBEFE_0402,
        // v_add_f32 v3, v2, v0
        0x0606_0102,
        // s_endpgm
        0xBF81_0000,
    ];
    let mut w64_opts = compute_opts();
    w64_opts.abi = Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false));
    crate::set_spv_opt_override(Some(true), Some(false));
    let w64 = compile_rdna_to_spirv(&w64_words, &w64_opts).expect("compile w64 review guard");
    crate::set_spv_opt_override(None, None);
    validate_spirv(&w64.spirv).expect("spirv-val w64 review guard");
}
