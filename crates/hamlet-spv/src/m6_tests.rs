//! Milestone 6 phase 2B lowering tests: every new form compiles to SPIR-V 1.6 that passes
//! `spirv-val --target-env vulkan1.4`, with structural checks on the emitted opcodes, plus
//! the dumped title corpus when it is present on this machine.

use crate::spv_defs::*;
use crate::{CompiledShader, SpvError, compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

fn assemble(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

fn compute() -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false)),
        use_page_table: true,
        lds_bytes: 65_536,
        ..Default::default()
    }
}

fn graphics(stage: ShaderStage) -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(stage, 0, 16 << 1, false);
    CompileOptions {
        abi: Some(if stage == ShaderStage::Pixel {
            abi.with_ps_input_ena(0x2)
        } else {
            abi
        }),
        use_page_table: true,
        ..Default::default()
    }
}

fn compile_and_validate(name: &str, insts: Vec<Inst>, opts: &CompileOptions) -> CompiledShader {
    let words = assemble(insts);
    let compiled = compile_rdna_to_spirv(&words, opts)
        .unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
    validate_spirv(&compiled.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
    compiled
}

fn spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        out.push(((words[i] & 0xFFFF) as u16, &words[i + 1..i + len]));
        i += len;
    }
    out
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    spv_insts(words).iter().filter(|(op, _)| *op == opcode).count()
}

/// Id of the 32-bit `OpConstant` holding `value`.
fn const_u32_id(words: &[u32], value: u32) -> Option<u32> {
    spv_insts(words)
        .iter()
        .find(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3 && ops[2] == value)
        .map(|(_, ops)| ops[1])
}

/// `OpBitFieldInsert` with constant `offset` / `count` operands.
fn has_bfi(words: &[u32], offset: u32, count: u32) -> bool {
    let (Some(o), Some(c)) = (const_u32_id(words, offset), const_u32_id(words, count)) else {
        return false;
    };
    spv_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_BIT_FIELD_INSERT && ops[4] == o && ops[5] == c)
}

fn vop3(op: VectorAlu3Op, vdst: u8, src0: Operand, src1: Operand, src2: Operand) -> Inst {
    Inst::Vop3 {
        op,
        vdst,
        src0,
        src1,
        src2,
        clamp: false,
        abs_mask: 0,
        neg_mask: 0,
    }
}

fn op_sel(op_sel: u8, inst: Inst) -> Inst {
    Inst::Vop3OpSel {
        op_sel,
        inst: Box::new(inst),
    }
}

#[test]
fn vop3_op_sel_and_16bit_ops_validate() {
    use VectorAlu3Op::*;
    let z = Operand::InlineInt(0);
    // v_mad_u32_u16 op_sel:[1,0,0,0]: high(v1) * low(v2) + v3, a 32-bit result.
    let c = compile_and_validate(
        "v_mad_u32_u16 op_sel",
        vec![op_sel(1, vop3(MadU32U16, 5, v(1), v(2), v(3)))],
        &compute(),
    );
    assert!(count_op(&c.spirv, OP_I_MUL) >= 1);
    assert!(count_op(&c.spirv, OP_SHIFT_RIGHT_LOGICAL) >= 1, "high half read");
    // v_add_nc_u16 op_sel:[0,0,1]: result into v5[31:16], low half preserved.
    let c = compile_and_validate(
        "v_add_nc_u16 dst hi",
        vec![op_sel(8, vop3(AddNcU16, 5, v(1), v(2), z))],
        &compute(),
    );
    assert!(has_bfi(&c.spirv, 16, 16), "16-bit result inserted at bit 16");
    // Without op_sel the result goes to [15:0] and the high half is preserved.
    let c = compile_and_validate(
        "v_add_nc_u16 dst lo",
        vec![vop3(AddNcU16, 5, v(1), v(2), z)],
        &compute(),
    );
    assert!(has_bfi(&c.spirv, 0, 16));
    // v_pack_b32_f16 op_sel:[1,1,0]: {hi(v2), hi(v1)} -> 32 bits.
    let c = compile_and_validate(
        "v_pack_b32_f16",
        vec![op_sel(3, vop3(PackB32F16, 5, v(1), v(2), z))],
        &compute(),
    );
    assert!(has_bfi(&c.spirv, 16, 16));
    // Every other 16-bit VOP3 op, plain and with every op_sel bit.
    for op in [
        SubNcU16, MulLoU16, LshrrevB16, AshrrevI16, MaxU16, MaxI16, MinU16, MinI16, AddNcI16,
        SubNcI16, LshlrevB16, CvtPknormI16F16, CvtPknormU16F16, MadU16, MadI16, MadI32I16,
        FmaF16, Min3F16, Min3I16, Min3U16, Max3F16, Max3I16, Max3U16, Med3F16, Med3I16,
        Med3U16, DivFixupF16,
    ] {
        compile_and_validate(
            &format!("{op:?}"),
            vec![
                vop3(op, 5, v(1), v(2), v(3)),
                op_sel(0xF, vop3(op, 6, v(1), v(2), v(3))),
            ],
            &compute(),
        );
    }
    // Clamp on 16-bit integer ops saturates; on f16 ops it clamps to [0, 1].
    let clamped = |op| Inst::Vop3 {
        op,
        vdst: 5,
        src0: v(1),
        src1: v(2),
        src2: v(3),
        clamp: true,
        abs_mask: 0,
        neg_mask: 0,
    };
    compile_and_validate(
        "16-bit clamps",
        vec![clamped(AddNcU16), clamped(SubNcI16), clamped(MadU32U16), clamped(FmaF16)],
        &compute(),
    );
}

#[test]
fn f16_vop1_vop2_and_packed_math_validate() {
    use VectorAlu1Op as V1;
    use VectorAlu2Op as V2;
    let mut insts = Vec::new();
    for op in [
        V1::CvtF16U16,
        V1::CvtF16I16,
        V1::CvtU16F16,
        V1::CvtI16F16,
        V1::RcpF16,
        V1::SqrtF16,
        V1::RsqF16,
        V1::LogF16,
        V1::ExpF16,
        V1::FrexpMantF16,
        V1::FrexpExpI16F16,
        V1::FloorF16,
        V1::CeilF16,
        V1::TruncF16,
        V1::RndneF16,
        V1::FractF16,
        V1::SinF16,
        V1::CosF16,
        V1::SatPkU8I16,
        V1::CvtNormI16F16,
        V1::CvtNormU16F16,
        V1::CvtOffF32I4,
        V1::FfbhI32,
        V1::FrexpExpI32F32,
        V1::FrexpMantF32,
    ] {
        insts.push(Inst::Vop1 {
            op,
            vdst: 5,
            src0: v(1),
        });
    }
    for op in [
        V2::AddF16,
        V2::SubF16,
        V2::SubrevF16,
        V2::MulF16,
        V2::FmacF16,
        V2::MaxF16,
        V2::MinF16,
        V2::LdexpF16,
        V2::PkFmacF16,
    ] {
        insts.push(Inst::Vop2 {
            op,
            vdst: 6,
            src0: v(1),
            vsrc1: 2,
        });
        // VOP3 form with f16 abs / neg / clamp, and an inline float constant (f16 bits).
        insts.push(Inst::Vop3Vop2 {
            op,
            vdst: 7,
            src0: Operand::InlineFloat(1.0f32.to_bits()),
            src1: v(2),
            src2: v(7),
            clamp: op != V2::LdexpF16,
            abs_mask: 2 * u8::from(op != V2::LdexpF16 && op != V2::PkFmacF16),
            neg_mask: u8::from(op != V2::PkFmacF16),
        });
    }
    insts.push(Inst::Vop2K {
        op: Vop2KOp::FmamkF16,
        vdst: 8,
        src0: v(1),
        vsrc1: 2,
        k: 0x3C00,
    });
    for op in [
        Vop3pOp::PkMadI16,
        Vop3pOp::PkMulLoU16,
        Vop3pOp::PkAddI16,
        Vop3pOp::PkSubI16,
        Vop3pOp::PkLshlrevB16,
        Vop3pOp::PkLshrrevB16,
        Vop3pOp::PkAshrrevI16,
        Vop3pOp::PkMaxI16,
        Vop3pOp::PkMinI16,
        Vop3pOp::PkMadU16,
        Vop3pOp::PkAddU16,
        Vop3pOp::PkSubU16,
        Vop3pOp::PkMaxU16,
        Vop3pOp::PkMinU16,
        Vop3pOp::PkFmaF16,
        Vop3pOp::PkAddF16,
        Vop3pOp::PkMulF16,
        Vop3pOp::PkMinF16,
        Vop3pOp::PkMaxF16,
    ] {
        insts.push(Inst::Vop3p {
            op,
            vdst: 9,
            src0: v(1),
            src1: v(2),
            src2: v(3),
            clamp: false,
            op_sel: 0b001,
            op_sel_hi: 0b110,
            neg_lo: if op.is_float() { 0b010 } else { 0 },
            neg_hi: 0,
        });
    }
    let c = compile_and_validate("f16 VOP1 / VOP2 / VOP3P", insts, &compute());
    assert!(count_op(&c.spirv, OP_BIT_FIELD_INSERT) >= 19, "packed halves merged");
}

#[test]
fn lds_family_validates() {
    use DsOp::*;
    let ds = |op, vdst, data0, off: u16| Inst::Ds {
        op,
        vdst,
        addr: 1,
        data0,
        offset0: off as u8,
        offset1: (off >> 8) as u8,
    };
    let ds2 = |op, vdst, o0, o1| Inst::Ds2 {
        op,
        vdst,
        addr: 1,
        data0: 2,
        data1: 4,
        offset0: o0,
        offset1: o1,
    };
    let c = compile_and_validate(
        "DS family",
        vec![
            ds(WriteB64, 0, 2, 8),
            ds(WriteB96, 0, 2, 16),
            ds(WriteB128, 0, 2, 0x1000),
            ds(ReadB64, 10, 0, 8),
            ds(ReadB96, 12, 0, 16),
            ds(ReadB128, 16, 0, 0x1000),
            ds(MaxI32, 0, 2, 0),
            ds(MinU32, 0, 2, 4),
            ds(MaxU32, 0, 2, 4),
            ds(AndB32, 0, 2, 4),
            ds(OrB32, 0, 2, 4),
            ds(SubRtnU32, 20, 2, 4),
            ds(WrxchgRtnB32, 21, 2, 4),
            ds(WriteB16, 0, 2, 2),
            ds(ReadU16, 22, 0, 2),
            ds(ReadU16D16, 23, 0, 2),
            ds(ReadU16D16Hi, 24, 0, 2),
            ds(Append, 25, 0, 4),
            ds2(Ds2Op::Write2St64B32, 0, 1, 2),
            ds2(Ds2Op::Read2St64B32, 26, 1, 2),
            ds2(Ds2Op::Write2B64, 0, 3, 4),
            ds2(Ds2Op::Write2St64B64, 0, 1, 2),
            ds2(Ds2Op::Read2B64, 28, 1, 2),
            ds2(Ds2Op::CmpstRtnB32, 32, 0, 0),
        ],
        &compute(),
    );
    for opcode in [
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_I_SUB,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
    ] {
        assert!(count_op(&c.spirv, opcode) >= 1, "missing opcode {opcode}");
    }
    // ds_cmpst: Value = data1 (new), Comparator = data0 (compare). data0 is read first, so
    // its load has the smaller id.
    let cas = spv_insts(&c.spirv)
        .into_iter()
        .find(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE)
        .map(|(_, ops)| ops.to_vec())
        .unwrap();
    assert!(cas[6] > cas[7], "value (data1) loaded after comparator (data0)");
    assert_eq!(c.lds_bytes, 65_536, "64 KiB LDS accepted");
    // 64 KiB + 1 is rejected.
    let too_big = CompileOptions {
        lds_bytes: 65_537,
        ..compute()
    };
    assert!(matches!(
        compile_rdna_to_spirv(&assemble(vec![ds(WriteB64, 0, 2, 0)]), &too_big),
        Err(SpvError::Ir(_))
    ));
}

fn atomic(op: MubufAtomicOp, glc: bool) -> Inst {
    Inst::MubufAtomic {
        op,
        vdata: 2,
        vaddr: 1,
        srsrc: 4,
        soffset: None,
        offset: 16,
        offen: true,
        idxen: false,
        glc,
        slc: false,
        dlc: false,
    }
}

#[test]
fn buffer_atomics_and_d16_formats_validate() {
    use MubufAtomicOp::*;
    let all: Vec<Inst> = [Swap, Cmpswap, Add, Sub, Smin, Umin, Smax, Umax, And, Or, Xor, Inc, Dec]
        .into_iter()
        .map(|op| atomic(op, true))
        .collect();
    let c = compile_and_validate("buffer atomics", all, &compute());
    assert!(count_op(&c.spirv, OP_ATOMIC_COMPARE_EXCHANGE) >= 3, "cmpswap + inc/dec loops");
    assert!(count_op(&c.spirv, OP_LOOP_MERGE) >= 2);
    // glc = 0 must not write vdata.
    let stores = |glc| {
        let c = compile_and_validate("atomic glc", vec![atomic(Add, glc)], &compute());
        count_op(&c.spirv, OP_STORE)
    };
    assert_eq!(stores(true), stores(false) + 1);
    let fmt = |op| Inst::Mubuf {
        op,
        vdata: 2,
        vaddr: 1,
        srsrc: 4,
        soffset: None,
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    };
    use MubufOp::*;
    compile_and_validate(
        "d16 / store_format",
        vec![
            fmt(StoreFormatD16X),
            fmt(StoreFormatD16Xy),
            fmt(StoreFormatD16Xyz),
            fmt(StoreFormatD16Xyzw),
            fmt(LoadFormatD16X),
            fmt(LoadFormatD16Xyzw),
            fmt(StoreFormatX),
            fmt(StoreFormatXyzw),
        ],
        &compute(),
    );
}

fn dpp(op: DppOp, vdst: u8, ctrl: DppCtrl) -> Inst {
    Inst::Dpp(DppInst {
        op,
        vdst,
        vsrc0: 1,
        vsrc1: Some(2),
        ctrl,
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
    })
}

fn dpp16(dpp_ctrl: u16) -> DppCtrl {
    DppCtrl::Dpp16 {
        dpp_ctrl,
        fi: false,
        bound_ctrl: true,
        bank_mask: 0xF,
        row_mask: 0x5,
    }
}

#[test]
fn dpp_and_sdwa_forms_validate() {
    let gt = VcmpOp::from_opcode(0x04).unwrap(); // v_cmp_gt_f32
    let class16 = VcmpOp::from_opcode(0x8F).unwrap(); // v_cmp_class_f16
    let add_f32 = DppOp::Vop2(VectorAlu2Op::AddF32);
    let c = compile_and_validate(
        "DPP",
        vec![
            dpp(add_f32, 5, DppCtrl::Dpp8 { lane_sel: 0x05_3977, fi: false }),
            dpp(add_f32, 6, dpp16(0x153)), // row_share:3
            dpp(add_f32, 7, dpp16(0x165)), // row_xmask:5
            dpp(DppOp::Vopc(gt), 0, dpp16(0x4E)),
            dpp(DppOp::Carry(VectorCarryOp::AddCoCiU32), 8, dpp16(0x1B)),
            dpp(DppOp::Vop2(VectorAlu2Op::CndmaskB32), 9, dpp16(0x111)),
            dpp(DppOp::Vop2(VectorAlu2Op::AddF16), 10, dpp16(0xB1)),
        ],
        &compute(),
    );
    assert!(count_op(&c.spirv, OP_GROUP_NON_UNIFORM_SHUFFLE) >= 7);
    let src = |operand, sel| SdwaSrc {
        operand,
        sel,
        sext: false,
        neg: false,
        abs: false,
    };
    let sdwa = |op, vdst, sel0, sel1| {
        Inst::Sdwa(SdwaInst {
            op,
            vdst,
            sdst: ScalarDst::VccLo,
            src0: src(v(1), sel0),
            src1: Some(src(v(2), sel1)),
            dst_sel: SdwaSel::Word1,
            dst_unused: SdwaDstUnused::Preserve,
            clamp: false,
            omod: 0,
        })
    };
    compile_and_validate(
        "SDWA",
        vec![
            sdwa(SdwaOp::Vopc(class16), 0, SdwaSel::Word1, SdwaSel::Dword),
            sdwa(SdwaOp::Vopc(gt), 0, SdwaSel::Byte2, SdwaSel::Word0),
            sdwa(SdwaOp::Vop2(VectorAlu2Op::CndmaskB32), 5, SdwaSel::Word1, SdwaSel::Word0),
            sdwa(SdwaOp::Vop2(VectorAlu2Op::MulF16), 6, SdwaSel::Word1, SdwaSel::Word0),
            sdwa(SdwaOp::Vop1(VectorAlu1Op::CvtF16F32), 7, SdwaSel::Dword, SdwaSel::Dword),
            sdwa(SdwaOp::Carry(VectorCarryOp::AddCoCiU32), 8, SdwaSel::Byte0, SdwaSel::Word0),
        ],
        &compute(),
    );
}

fn image(op: MimgOp, dim: MimgDim, vdata: u8, dmask: u8, a16: bool, d16: bool) -> Inst {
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
        unrm: op == MimgOp::Load,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16,
        d16,
    })
}

#[test]
fn image_forms_validate() {
    use MimgOp::*;
    // The live per-frame shader's form: image_load D2 unrm dmask 0x3 a16.
    let c = compile_and_validate(
        "image_load a16",
        vec![image(Load, MimgDim::D2, 8, 0x3, true, false)],
        &compute(),
    );
    assert_eq!(count_op(&c.spirv, OP_IMAGE_FETCH), 1);
    compile_and_validate(
        "image forms",
        vec![
            image(LoadMip, MimgDim::D2Array, 8, 0xF, true, true),
            image(Store, MimgDim::D2, 8, 0xF, true, true),
            image(SampleLz, MimgDim::D2, 8, 0xF, true, false),
            image(SampleL, MimgDim::D3, 8, 0x1, true, false),
            image(SampleB, MimgDim::D2, 8, 0x7, true, true),
            image(SampleC, MimgDim::D2, 8, 0x1, true, false),
            image(SampleD, MimgDim::D2, 8, 0xF, true, false),
            image(Gather4LzO, MimgDim::D2, 8, 0x1, false, false),
            image(Gather4CO, MimgDim::D2Array, 8, 0x1, false, false),
            image(GetResinfo, MimgDim::D2, 8, 0xF, false, false),
            image(GetResinfo, MimgDim::Cube, 12, 0xF, false, false),
        ],
        &compute(),
    );
    // LOD clamps: MinLod with implicit LOD / gradients (fragment), max(lod, clamp) otherwise.
    let c = compile_and_validate(
        "image_sample_cl / _d_cl / _b_cl / _l with clamp (fragment)",
        vec![
            image(SampleDCl, MimgDim::D2, 8, 0xF, false, false),
            image(SampleCl, MimgDim::D2Array, 8, 0xF, false, false),
            image(SampleBCl, MimgDim::D2, 8, 0xF, true, false),
            image(SampleCCl, MimgDim::D2, 8, 0x1, false, false),
        ],
        &graphics(ShaderStage::Pixel),
    );
    assert!(c.spirv.windows(2).any(|w| w == [(2u32 << 16) | OP_CAPABILITY as u32, CAP_MIN_LOD]), "MinLod capability");
    compile_and_validate("image_sample_d_cl (compute: explicit gradients)", vec![image(SampleDCl, MimgDim::D2, 8, 0xF, false, false)], &compute());
    let c = compile_and_validate(
        "image_get_lod (fragment)",
        vec![image(GetLod, MimgDim::D2, 8, 0x3, false, false)],
        &graphics(ShaderStage::Pixel),
    );
    assert_eq!(count_op(&c.spirv, OP_IMAGE_QUERY_LOD), 1);
}

#[test]
fn scalar_and_misc_forms_validate() {
    compile_and_validate(
        "s_setreg_imm32 MODE / flat scratch, s_bitreplicate, s_flbit_i32_b64, writelane",
        vec![
            Inst::SetregImm32 {
                simm16: 0x1901,
                imm: 0,
            },
            Inst::SetregImm32 {
                simm16: 0xF814,
                imm: 0x1234,
            },
            Inst::Sop1 {
                op: ScalarAlu1Op::BitreplicateB64B32,
                sdst: ScalarDst::Sgpr(20),
                src0: s(4),
            },
            Inst::Sop1 {
                op: ScalarAlu1Op::FlbitI32B64,
                sdst: ScalarDst::Sgpr(22),
                src0: s(4),
            },
            vop3(VectorAlu3Op::WritelaneB32, 3, s(4), s(5), Operand::InlineInt(0)),
            vop3(VectorAlu3Op::CubeidF32, 4, v(0), v(1), v(2)),
            vop3(VectorAlu3Op::CubemaF32, 5, v(0), v(1), v(2)),
            vop3(VectorAlu3Op::SadU8, 6, v(0), v(1), v(2)),
            vop3(VectorAlu3Op::CvtPkU8F32, 7, v(0), v(1), v(2)),
        ],
        &compute(),
    );
    // s_getpc_b64 compiles once the runtime supplies the code VA.
    let words = assemble(vec![Inst::Sop1 {
        op: ScalarAlu1Op::GetPcB64,
        sdst: ScalarDst::Sgpr(28),
        src0: Operand::InlineInt(0),
    }]);
    assert!(compile_rdna_to_spirv(&words, &compute()).is_err());
    let with_va = CompileOptions {
        code_va: Some(0x1_2345_6000),
        ..compute()
    };
    let c = compile_rdna_to_spirv(&words, &with_va).unwrap();
    validate_spirv(&c.spirv).unwrap();
}

#[test]
fn f16_interpolation_validates_in_a_pixel_shader() {
    let interp = |op, vdst, src2, op_sel| Inst::Vop3Interp {
        op,
        vdst,
        attr: 1,
        attrchan: 0,
        high: true,
        src: v(0),
        src2,
        clamp: false,
        abs_mask: 0,
        neg_mask: 0,
        op_sel,
    };
    compile_and_validate(
        "v_interp_p1ll_f16 + v_interp_p2_f16",
        vec![
            interp(Vop3InterpOp::P1llF16, 4, s(0), 0),
            interp(Vop3InterpOp::P2F16, 5, v(4), 8),
        ],
        &graphics(ShaderStage::Pixel),
    );
}

/// The dumped per-frame compute shaders of the title (when the phase 2B dump is on this
/// machine) compile and validate with the measured dispatch ABI.
#[test]
fn dispatched_title_compute_shaders_compile_and_validate() {
    let dir = std::env::var("HAMLET_M6_SHADERS")
        .unwrap_or_else(|_| r"D:\gw\hamlet\runtime-data\m6p2b\shaders".to_string());
    // 6 user SGPRs, TGID X/Y/Z, work-item ids xy (`COMPUTE_PGM_RSRC2 = 0xb8c`).
    let opts = CompileOptions {
        local_size: [8, 8, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0x402c_0349, 0xb8c, false)),
        use_page_table: true,
        ..Default::default()
    };
    for hash in ["311b9e5fc666d0b5", "653c7925b72dcca4", "69d96b2f7aca596f"] {
        let path = std::path::Path::new(&dir).join(format!("Compute_{hash}.bin"));
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("{} not present; skipping", path.display());
            continue;
        };
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let c = compile_rdna_to_spirv(&words, &opts)
            .unwrap_or_else(|e| panic!("{hash} failed to compile: {e}"));
        validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("{hash} failed spirv-val:\n{e}"));
    }
}
