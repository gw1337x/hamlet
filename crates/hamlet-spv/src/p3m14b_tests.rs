//! Milestone 6 phase 3M-14B compiler tests:
//! - C4: `SPI_SHADER_COL_FORMAT` (`UNORM16`, `SNORM16`, `UINT16`, `SINT16` `compr` exports & `32_AR`),
//!   plus byte-identical preservation for default/`FP16` shaders.
//! - C5: `mrtz` `BuiltIn SampleMask` export when `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8) is set.

use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{
    CompileOptions, SPI_SHADER_32_AR, SPI_SHADER_FP16_ABGR, SPI_SHADER_SINT16_ABGR,
    SPI_SHADER_SNORM16_ABGR, SPI_SHADER_UINT16_ABGR, SPI_SHADER_UNORM16_ABGR, ShaderAbi,
    ShaderStage,
};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn assemble(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

fn pixel_opts(col_format: u32, mask_export: bool) -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false)
        .with_ps_input_ena(0x2)
        .with_ps_col_format(col_format)
        .with_ps_mask_export(mask_export);
    CompileOptions { abi: Some(abi), use_page_table: true, ..Default::default() }
}

fn has_opcode(words: &[u32], want: u16) -> bool {
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if (words[i] & 0xFFFF) as u16 == want {
            return true;
        }
        i += len;
    }
    false
}

fn has_builtin_decoration(words: &[u32], builtin: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_DECORATE && len >= 4 && words[i + 2] == DEC_BUILTIN && words[i + 3] == builtin {
            return true;
        }
        i += len;
    }
    false
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_EXECUTION_MODE && len >= 3 && words[i + 2] == mode {
            return true;
        }
        i += len;
    }
    false
}

#[test]
fn c4_spi_shader_col_format_compr_and_32ar_spirv_val() {
    // Compressed MRT0 export (`compr: true`, `en: 0xF` -> v0={r,g}, v1={b,a}).
    let compr_ps = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal(0xFFFF_8000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x7FFF_0001) },
        Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, compr: true, done: true, vm: false, vsrc: [0, 1, 0, 0] },
    ]);

    // Default (`0`) and explicit `FP16_ABGR` (`4`) must be 100% byte-identical.
    let c_def = compile_rdna_to_spirv(&compr_ps, &pixel_opts(0, false)).expect("compile default fp16");
    let c_fp16 = compile_rdna_to_spirv(&compr_ps, &pixel_opts(SPI_SHADER_FP16_ABGR as u32, false)).expect("compile fp16");
    validate_spirv(&c_def.spirv).expect("spirv-val default fp16");
    assert_eq!(c_def.spirv, c_fp16.spirv, "FP16_ABGR must stay byte-identical to default");

    // UNORM16 (5): uses OpConvertUToF + OpFDiv, NOT UnpackHalf2x16.
    let c_unorm16 = compile_rdna_to_spirv(&compr_ps, &pixel_opts(SPI_SHADER_UNORM16_ABGR as u32, false)).expect("compile unorm16");
    validate_spirv(&c_unorm16.spirv).expect("spirv-val unorm16");
    assert!(has_opcode(&c_unorm16.spirv, OP_CONVERT_U_TO_F));
    assert!(has_opcode(&c_unorm16.spirv, OP_F_DIV));
    assert_ne!(c_unorm16.spirv, c_def.spirv);

    // SNORM16 (6): uses OpShiftRightArithmetic + OpConvertSToF + OpFDiv.
    let c_snorm16 = compile_rdna_to_spirv(&compr_ps, &pixel_opts(SPI_SHADER_SNORM16_ABGR as u32, false)).expect("compile snorm16");
    validate_spirv(&c_snorm16.spirv).expect("spirv-val snorm16");
    assert!(has_opcode(&c_snorm16.spirv, OP_SHIFT_RIGHT_ARITHMETIC));
    assert!(has_opcode(&c_snorm16.spirv, OP_CONVERT_S_TO_F));
    assert!(has_opcode(&c_snorm16.spirv, OP_F_DIV));

    // UINT16 (7): unpacks u16 via mask/shr and bitcasts directly to f32 (no float divide).
    let c_uint16 = compile_rdna_to_spirv(&compr_ps, &pixel_opts(SPI_SHADER_UINT16_ABGR as u32, false)).expect("compile uint16");
    validate_spirv(&c_uint16.spirv).expect("spirv-val uint16");
    assert!(!has_opcode(&c_uint16.spirv, OP_F_DIV));
    assert!(has_opcode(&c_uint16.spirv, OP_BITCAST));
    assert_ne!(c_uint16.spirv, c_def.spirv);

    // SINT16 (8): sign-extends i16 via OpShiftRightArithmetic and bitcasts directly to f32.
    let c_sint16 = compile_rdna_to_spirv(&compr_ps, &pixel_opts(SPI_SHADER_SINT16_ABGR as u32, false)).expect("compile sint16");
    validate_spirv(&c_sint16.spirv).expect("spirv-val sint16");
    assert!(has_opcode(&c_sint16.spirv, OP_SHIFT_RIGHT_ARITHMETIC));
    assert!(!has_opcode(&c_sint16.spirv, OP_F_DIV));

    // 32_AR (3): non-compressed export places src1 into alpha (component 3) instead of green.
    let ar_ps = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal(0x3F80_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x3F00_0000) },
        Inst::Exp { target: ExpTarget::Mrt(0), en: 0x3, compr: false, done: true, vm: false, vsrc: [0, 1, 0, 0] },
    ]);
    let c_gr = compile_rdna_to_spirv(&ar_ps, &pixel_opts(0, false)).expect("compile 32_gr");
    let c_ar = compile_rdna_to_spirv(&ar_ps, &pixel_opts(SPI_SHADER_32_AR as u32, false)).expect("compile 32_ar");
    validate_spirv(&c_ar.spirv).expect("spirv-val 32_ar");
    assert_ne!(c_ar.spirv, c_gr.spirv, "32_AR must place src1 in alpha instead of green");
}

#[test]
fn c5_mrtz_sample_mask_export_spirv_val() {
    // 1) Depth + SampleMask export (`en = 0x5` = X | Z).
    let ps_both = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal(0x3F00_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::Literal(0x0000_0001) },
        Inst::Exp { target: ExpTarget::MrtZ, en: 0x5, compr: false, done: true, vm: false, vsrc: [0, 0, 2, 0] },
    ]);
    let c_off = compile_rdna_to_spirv(&ps_both, &pixel_opts(0, false)).expect("compile mrtz mask off");
    validate_spirv(&c_off.spirv).expect("spirv-val mrtz mask off");
    assert!(has_builtin_decoration(&c_off.spirv, BUILTIN_FRAG_DEPTH));
    assert!(!has_builtin_decoration(&c_off.spirv, BUILTIN_SAMPLE_MASK));

    let c_on = compile_rdna_to_spirv(&ps_both, &pixel_opts(0, true)).expect("compile mrtz mask on");
    validate_spirv(&c_on.spirv).expect("spirv-val mrtz mask on");
    assert!(has_builtin_decoration(&c_on.spirv, BUILTIN_FRAG_DEPTH));
    assert!(has_builtin_decoration(&c_on.spirv, BUILTIN_SAMPLE_MASK));
    assert!(has_exec_mode(&c_on.spirv, EXEC_MODE_DEPTH_REPLACING));

    // 2) SampleMask-only `mrtz` (`en = 0x4` = Z only): declares SampleMask, omits FragDepth & DepthReplacing.
    let ps_mask_only = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::Literal(0x0000_0001) },
        Inst::Exp { target: ExpTarget::MrtZ, en: 0x4, compr: false, done: true, vm: false, vsrc: [0, 0, 2, 0] },
    ]);
    let c_mask_only = compile_rdna_to_spirv(&ps_mask_only, &pixel_opts(0, true)).expect("compile mrtz mask only");
    validate_spirv(&c_mask_only.spirv).expect("spirv-val mrtz mask only");
    assert!(has_builtin_decoration(&c_mask_only.spirv, BUILTIN_SAMPLE_MASK));
    assert!(!has_builtin_decoration(&c_mask_only.spirv, BUILTIN_FRAG_DEPTH));
    assert!(!has_exec_mode(&c_mask_only.spirv, EXEC_MODE_DEPTH_REPLACING));

    // 3) Depth-only `mrtz` (`en = 0x1`) even with `MASK_EXPORT_ENABLE = true`: does NOT emit
    // uninitialized `SampleMask` output (matches real PS `c1ebdd2317825392`).
    let ps_depth_only = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal(0x3F00_0000) },
        Inst::Exp { target: ExpTarget::MrtZ, en: 0x1, compr: false, done: true, vm: false, vsrc: [0, 0, 0, 0] },
    ]);
    let c_depth_only = compile_rdna_to_spirv(&ps_depth_only, &pixel_opts(0, true)).expect("compile mrtz depth only");
    validate_spirv(&c_depth_only.spirv).expect("spirv-val mrtz depth only");
    assert!(has_builtin_decoration(&c_depth_only.spirv, BUILTIN_FRAG_DEPTH));
    assert!(!has_builtin_decoration(&c_depth_only.spirv, BUILTIN_SAMPLE_MASK));
}

fn count_opcode(words: &[u32], want: u16) -> usize {
    let mut n = 0;
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if (words[i] & 0xFFFF) as u16 == want {
            n += 1;
        }
        i += len;
    }
    n
}

fn compute_opts() -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false);
    CompileOptions { abi: Some(abi), use_page_table: true, ..Default::default() }
}

/// `MimgOp::Gather4L` and `Gather4LO` (explicit LOD) must NOT emit `OpImageGather` (which always
/// gathers mip 0 in SPIR-V); they lower via `OpImageQueryLevels` + `OpImageQuerySizeLod` + 4x
/// `OpImageFetch` with `Lod`, and pass `spirv-val --target-env vulkan1.4`.
#[test]
fn gather4_explicit_lod_lowers_via_mip_fetches_and_validates() {
    // 1. Gather4L (D2, dmask=1, vaddr=[u, v, lod])
    let gather_l = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal(0x3F00_0000) }, // u = 0.5
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x3F00_0000) }, // v = 0.5
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::Literal(0x4080_0000) }, // lod = 4.0
        Inst::Mimg(MimgInst {
            op: MimgOp::Gather4L,
            dim: MimgDim::D2,
            dmask: 0x1,
            unrm: false,
            glc: false,
            slc: false,
            dlc: false,
            r128: false,
            a16: false,
            d16: false,
            lwe: false,
            tfe: false,
            vdata: 4,
            vaddr: [0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            srsrc: 8,
            ssamp: 4,
            nsa_dwords: 0,
        }),
    ]);
    let c_l = compile_rdna_to_spirv(&gather_l, &compute_opts()).expect("compile Gather4L");
    validate_spirv(&c_l.spirv).expect("spirv-val Gather4L");
    assert!(has_opcode(&c_l.spirv, OP_IMAGE_QUERY_LEVELS), "Gather4L must query mip levels");
    assert!(has_opcode(&c_l.spirv, OP_IMAGE_QUERY_SIZE_LOD), "Gather4L must query mip size");
    assert_eq!(count_opcode(&c_l.spirv, OP_IMAGE_FETCH), 4, "Gather4L must emit 4 mip fetches");
    assert!(!has_opcode(&c_l.spirv, OP_IMAGE_GATHER), "Gather4L must not emit mip-0 OpImageGather");

    // 2. Gather4LO (D2, dmask=1, nsa_dwords=1, vaddr=[offset(+2,+2), u, v, lod])
    let gather_lo = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal((2u32 << 8) | 2u32) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x3F00_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::Literal(0x3F00_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 3, src0: Operand::Literal(0x40A0_0000) }, // lod = 5.0
        Inst::Mimg(MimgInst {
            op: MimgOp::Gather4LO,
            dim: MimgDim::D2,
            dmask: 0x1,
            unrm: false,
            glc: false,
            slc: false,
            dlc: false,
            r128: false,
            a16: false,
            d16: false,
            lwe: false,
            tfe: false,
            vdata: 4,
            vaddr: [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            srsrc: 8,
            ssamp: 4,
            nsa_dwords: 1,
        }),
    ]);
    let c_lo = compile_rdna_to_spirv(&gather_lo, &compute_opts()).expect("compile Gather4LO");
    validate_spirv(&c_lo.spirv).expect("spirv-val Gather4LO");
    assert!(has_opcode(&c_lo.spirv, OP_IMAGE_QUERY_LEVELS), "Gather4LO must query mip levels");
    assert!(has_opcode(&c_lo.spirv, OP_IMAGE_QUERY_SIZE_LOD), "Gather4LO must query mip size");
    assert_eq!(count_opcode(&c_lo.spirv, OP_IMAGE_FETCH), 4, "Gather4LO must emit 4 mip fetches");
    assert!(!has_opcode(&c_lo.spirv, OP_IMAGE_GATHER), "Gather4LO must not emit mip-0 OpImageGather");

    // 3. Gather4L on D2Array (dmask=2, vaddr=[u, v, layer, lod])
    let gather_arr = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: Operand::Literal(0x3E80_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::Literal(0x3E80_0000) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::Literal(0x3F80_0000) }, // layer = 1.0
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 3, src0: Operand::Literal(0x4000_0000) }, // lod = 2.0
        Inst::Mimg(MimgInst {
            op: MimgOp::Gather4L,
            dim: MimgDim::D2Array,
            dmask: 0x2,
            unrm: false,
            glc: false,
            slc: false,
            dlc: false,
            r128: false,
            a16: false,
            d16: false,
            lwe: false,
            tfe: false,
            vdata: 4,
            vaddr: [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            srsrc: 8,
            ssamp: 4,
            nsa_dwords: 0,
        }),
    ]);
    let c_arr = compile_rdna_to_spirv(&gather_arr, &compute_opts()).expect("compile Gather4L D2Array");
    validate_spirv(&c_arr.spirv).expect("spirv-val Gather4L D2Array");
    assert_eq!(count_opcode(&c_arr.spirv, OP_IMAGE_FETCH), 4);
}
