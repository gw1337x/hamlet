//! Milestone 6 phase 2B decode goldens. Every word pair is copied from the upstream LLVM
//! `llvm/test/MC/AMDGPU/gfx10_asm_{vop3,ds,mubuf,sop,dpp16,dpp8}.s` tests (the `// GFX10:`
//! encodings) unless marked **derived** (built from bitfields those words confirm). Each
//! golden must decode to the expected instruction and re-encode bit-exactly.

use crate::enc::encode_inst;
use crate::*;

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

/// Decode `words` (one instruction), compare, and re-encode.
fn rt(words: &[u32], expected: Inst) {
    let (inst, len) = decode_inst(words, 0)
        .unwrap_or_else(|e| panic!("{words:08x?} failed to decode: {e}"));
    assert_eq!(inst, expected, "decode of {words:08x?}");
    assert_eq!(len, words.len(), "length of {words:08x?}");
    assert_eq!(encode_inst(&expected), words, "re-encode of {expected:?}");
}

fn vop3(op: VectorAlu3Op, src0: Operand, src1: Operand, src2: Operand) -> Inst {
    Inst::Vop3 {
        op,
        vdst: 5,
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
fn vop3_op_sel_and_16bit_ops() {
    use VectorAlu3Op::*;
    let z = Operand::InlineInt(0);
    let mad = |op| vop3(op, v(1), v(2), v(3));
    let two = |op| vop3(op, v(1), v(2), z);
    rt(&[0xD773_0005, 0x040E_0501], mad(MadU32U16));
    rt(&[0xD773_0805, 0x040E_0501], op_sel(1, mad(MadU32U16)));
    rt(&[0xD773_1005, 0x040E_0501], op_sel(2, mad(MadU32U16)));
    rt(&[0xD773_2005, 0x040E_0501], op_sel(4, mad(MadU32U16)));
    rt(&[0xD773_4005, 0x040E_0501], op_sel(8, mad(MadU32U16)));
    rt(&[0xD773_7805, 0x040E_0501], op_sel(0xF, mad(MadU32U16)));
    rt(&[0xD775_0005, 0x040E_0501], mad(MadI32I16));
    rt(&[0xD775_0805, 0x040E_0501], op_sel(1, mad(MadI32I16)));
    rt(&[0xD740_0005, 0x040E_0480], vop3(MadU16, z, v(2), v(3)));
    rt(&[0xD740_4005, 0x040E_0501], op_sel(8, mad(MadU16)));
    rt(&[0xD75E_4005, 0x040E_0501], op_sel(8, mad(MadI16)));
    rt(&[0xD711_0005, 0x0202_0501], two(PackB32F16));
    rt(&[0xD711_0805, 0x0202_0501], op_sel(1, two(PackB32F16)));
    rt(&[0xD711_1005, 0x0202_0501], op_sel(2, two(PackB32F16)));
    // op_sel:[0,0,1] on a 2-source op is the destination bit (bit 14).
    rt(&[0xD711_4005, 0x0202_0501], op_sel(8, two(PackB32F16)));
    rt(&[0xD711_5805, 0x0202_0501], op_sel(0xB, two(PackB32F16)));
    rt(&[0xD703_0005, 0x0202_0501], two(AddNcU16));
    rt(&[0xD703_0805, 0x0202_0501], op_sel(1, two(AddNcU16)));
    rt(&[0xD703_4005, 0x0202_0501], op_sel(8, two(AddNcU16)));
    rt(&[0xD703_5805, 0x0202_0501], op_sel(0xB, two(AddNcU16)));
    rt(&[0xD704_0005, 0x0202_0501], two(SubNcU16));
    rt(&[0xD705_0005, 0x0202_0501], two(MulLoU16));
    rt(&[0xD707_0005, 0x0202_0501], two(LshrrevB16));
    rt(&[0xD709_0005, 0x0202_0501], two(MaxU16));
    rt(&[0xD70B_0005, 0x0202_0501], two(MinU16));
    rt(&[0xD714_0005, 0x0202_0501], two(LshlrevB16));
    rt(&[0xD74B_0005, 0x040E_0501], mad(FmaF16));
    // derived: v_fma_f16 op_sel:[1,0,0,0] (LLVM's lines are FIXME-commented).
    rt(&[0xD74B_0805, 0x040E_0501], op_sel(1, mad(FmaF16)));
    rt(&[0xD757_0005, 0x040E_0501], mad(Med3F16));
    rt(&[0xD757_0805, 0x040E_0501], op_sel(1, mad(Med3F16)));
    rt(&[0xD757_7805, 0x040E_0501], op_sel(0xF, mad(Med3F16)));
    rt(&[0xD754_0005, 0x040E_0501], mad(Max3F16));
    rt(&[0xD751_0005, 0x040E_0501], mad(Min3F16));
    // v_alignbit_b32 op_sel:[1]: the hardware meaning is not in the sources read: rejected
    // with its own census key.
    assert!(matches!(
        decode_inst(&[0xD54E_0805, 0x040E_0501], 0),
        Err(DecodeError::UnsupportedModifierOp { opcode: 0x14E, .. })
    ));
    // derived: v_cvt_f32_f16_e64 v5, v1 op_sel:[1,0] (0x180 + 0x0b; unused sources encoded as inline 0).
    rt(
        &[0xD58B_0805, 0x0201_0101],
        op_sel(
            1,
            Inst::Vop3Vop1 {
                op: VectorAlu1Op::CvtF32F16,
                vdst: 5,
                src0: v(1),
                clamp: false,
                abs: false,
                neg: false,
            },
        ),
    );
}

fn ds(op: DsOp, vdst: u8, addr: u8, data0: u8, offset0: u8, offset1: u8) -> Inst {
    Inst::Ds {
        op,
        vdst,
        addr,
        data0,
        offset0,
        offset1,
    }
}

fn ds2(op: Ds2Op, vdst: u8, addr: u8, data0: u8, data1: u8, o0: u8, o1: u8) -> Inst {
    Inst::Ds2 {
        op,
        vdst,
        addr,
        data0,
        data1,
        offset0: o0,
        offset1: o1,
    }
}

#[test]
fn ds_family() {
    use DsOp::*;
    rt(&[0xDB7C_0000, 0x0000_0201], ds(WriteB128, 0, 1, 2, 0, 0));
    rt(&[0xDB7C_0004, 0x0000_0201], ds(WriteB128, 0, 1, 2, 4, 0));
    rt(&[0xDBFC_0000, 0x0500_0001], ds(ReadB128, 5, 1, 0, 0, 0));
    rt(&[0xDBFC_0004, 0x0500_0001], ds(ReadB128, 5, 1, 0, 4, 0));
    rt(&[0xDB78_0000, 0x0000_0201], ds(WriteB96, 0, 1, 2, 0, 0));
    rt(&[0xDBF8_0000, 0x0500_0001], ds(ReadB96, 5, 1, 0, 0, 0));
    rt(&[0xD934_0000, 0x0000_0201], ds(WriteB64, 0, 1, 2, 0, 0));
    rt(&[0xD9D8_0000, 0x0500_0001], ds(ReadB64, 5, 1, 0, 0, 0));
    rt(&[0xD9D8_0004, 0x0500_0001], ds(ReadB64, 5, 1, 0, 4, 0));
    rt(
        &[0xD938_FF7F, 0x0003_0201],
        ds2(Ds2Op::Write2B64, 0, 1, 2, 3, 127, 255),
    );
    rt(
        &[0xD93C_FF7F, 0x0003_0201],
        ds2(Ds2Op::Write2St64B64, 0, 1, 2, 3, 127, 255),
    );
    rt(
        &[0xD9DC_FF7F, 0x0500_0001],
        ds2(Ds2Op::Read2B64, 5, 1, 0, 0, 127, 255),
    );
    rt(
        &[0xD83C_0000, 0x0002_0100],
        ds2(Ds2Op::Write2St64B32, 0, 0, 1, 2, 0, 0),
    );
    rt(
        &[0xD83C_007B, 0x0002_0100],
        ds2(Ds2Op::Write2St64B32, 0, 0, 1, 2, 123, 0),
    );
    rt(
        &[0xD8E0_FF7F, 0x0500_0001],
        ds2(Ds2Op::Read2St64B32, 5, 1, 0, 0, 127, 255),
    );
    rt(&[0xD8B4_0000, 0x0000_0201], ds(WrxchgRtnB32, 0, 1, 2, 0, 0));
    rt(&[0xD8B4_1234, 0x0000_0201], ds(WrxchgRtnB32, 0, 1, 2, 0x34, 0x12));
    // ds_cmpst_rtn_b32 v5, v1, v2, v3: data0 = compare value, data1 = new value.
    rt(
        &[0xD8C0_0000, 0x0503_0201],
        ds2(Ds2Op::CmpstRtnB32, 5, 1, 2, 3, 0, 0),
    );
    rt(&[0xD884_0000, 0x0000_0201], ds(SubRtnU32, 0, 1, 2, 0, 0));
    rt(&[0xD818_0000, 0x0000_0100], ds(MaxI32, 0, 0, 1, 0, 0));
    rt(&[0xD81C_0000, 0x0000_0100], ds(MinU32, 0, 0, 1, 0, 0));
    rt(&[0xD820_0000, 0x0000_0100], ds(MaxU32, 0, 0, 1, 0, 0));
    rt(&[0xD824_0000, 0x0000_0100], ds(AndB32, 0, 0, 1, 0, 0));
    rt(&[0xD828_0000, 0x0000_0100], ds(OrB32, 0, 0, 1, 0, 0));
    rt(&[0xD828_1234, 0x0000_0100], ds(OrB32, 0, 0, 1, 0x34, 0x12));
    rt(&[0xD87C_0000, 0x0000_0100], ds(WriteB16, 0, 0, 1, 0, 0));
    rt(&[0xD8F0_0000, 0x0500_0001], ds(ReadU16, 5, 1, 0, 0, 0));
    rt(&[0xDA98_0000, 0x0500_0001], ds(ReadU16D16, 5, 1, 0, 0, 0));
    rt(&[0xDA9C_0000, 0x0500_0001], ds(ReadU16D16Hi, 5, 1, 0, 0, 0));
    rt(&[0xD8F8_0000, 0x0500_0000], ds(Append, 5, 0, 0, 0, 0));
    rt(&[0xD8F8_0004, 0x0500_0000], ds(Append, 5, 0, 0, 4, 0));
    // Unchanged forms still decode.
    rt(&[0xD800_0000, 0x0000_0100], ds(AddU32, 0, 0, 1, 0, 0));
    rt(&[0xD834_0000, 0x0000_0100], ds(WriteB32, 0, 0, 1, 0, 0));
    // GDS (bit 17) on an LDS op is rejected with the opcode in the key.
    assert!(matches!(
        decode_inst(&[0xD8FA_0000, 0x0500_0000], 0),
        Err(DecodeError::UnsupportedModifierOp { opcode: 0x3E, .. })
    ));
}

fn atomic(op: MubufAtomicOp, vdata: u8, offen: bool, glc: bool) -> Inst {
    Inst::MubufAtomic {
        op,
        vdata,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::Sgpr(3)),
        offset: 4095,
        offen,
        idxen: false,
        glc,
        slc: false,
        dlc: false,
    }
}

#[test]
fn mubuf_atomics_and_d16_formats() {
    use MubufAtomicOp::*;
    rt(&[0xE0C8_0FFF, 0x0302_FF00], atomic(Add, 255, false, false));
    rt(&[0xE0C8_1FFF, 0x0302_0500], atomic(Add, 5, true, false));
    rt(&[0xE0C8_4FFF, 0x0302_0500], atomic(Add, 5, false, true));
    rt(&[0xE0C4_1FFF, 0x0302_0500], atomic(Cmpswap, 5, true, false));
    rt(&[0xE0C4_4FFF, 0x0302_0500], atomic(Cmpswap, 5, false, true));
    for (w0, op) in [
        (0xE0C0_1FFF, Swap),
        (0xE0CC_1FFF, Sub),
        (0xE0D4_1FFF, Smin),
        (0xE0D8_1FFF, Umin),
        (0xE0DC_1FFF, Smax),
        (0xE0E0_1FFF, Umax),
        (0xE0E4_1FFF, And),
        (0xE0E8_1FFF, Or),
        (0xE0EC_1FFF, Xor),
        (0xE0F0_1FFF, Inc),
        (0xE0F4_1FFF, Dec),
    ] {
        rt(&[w0, 0x0302_0500], atomic(op, 5, true, false));
    }
    assert_eq!(MubufAtomicOp::Cmpswap.data_dwords(), 2);
    let d16 = |op| Inst::Mubuf {
        op,
        vdata: 1,
        vaddr: 0,
        srsrc: 4,
        soffset: Some(Operand::Sgpr(1)),
        offset: 0,
        offen: false,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    };
    use MubufOp::*;
    rt(&[0xE210_0000, 0x0101_0100], d16(StoreFormatD16X));
    rt(&[0xE214_0000, 0x0101_0100], d16(StoreFormatD16Xy));
    rt(&[0xE21C_0000, 0x0101_0100], d16(StoreFormatD16Xyzw));
    rt(&[0xE200_0000, 0x0101_0100], d16(LoadFormatD16X));
    rt(&[0xE20C_0000, 0x0101_0100], d16(LoadFormatD16Xyzw));
    assert_eq!(
        [StoreFormatD16X, StoreFormatD16Xy, StoreFormatD16Xyz, StoreFormatD16Xyzw]
            .map(|o| o.data_dwords()),
        [1, 1, 2, 2]
    );
    assert!(StoreFormatD16Xyzw.is_d16() && !StoreFormatD16Xyzw.is_load());
}

#[test]
fn setreg_imm32() {
    rt(
        &[0xBA80_1234, 0x1121_3141],
        Inst::SetregImm32 {
            simm16: 0x1234,
            imm: 0x1121_3141,
        },
    );
    assert_eq!(Inst::hwreg_fields(0x1234), (52, 8, 3));
    rt(
        &[0xBA80_C1D1, 0x1121_3141],
        Inst::SetregImm32 {
            simm16: 0xC1D1,
            imm: 0x1121_3141,
        },
    );
    assert_eq!(Inst::hwreg_fields(0xC1D1), (17, 7, 25));
    assert_eq!(instruction_dwords(&[0xBA80_1234, 0x1121_3141], 0), Some(2));
}

#[test]
fn carry_and_compare_dpp() {
    let dpp16_rev = DppCtrl::Dpp16 {
        dpp_ctrl: 0x1B,
        fi: false,
        bound_ctrl: false,
        bank_mask: 0,
        row_mask: 0,
    };
    let dpp = |op, vdst, vsrc0, vsrc1, ctrl| {
        Inst::Dpp(DppInst {
            op,
            vdst,
            vsrc0,
            vsrc1: Some(vsrc1),
            ctrl,
            src0_neg: false,
            src0_abs: false,
            src1_neg: false,
            src1_abs: false,
        })
    };
    rt(
        &[0x500A_04FA, 0x0000_1B01],
        dpp(DppOp::Carry(VectorCarryOp::AddCoCiU32), 5, 1, 2, dpp16_rev),
    );
    rt(
        &[0x520A_04FA, 0x0000_1B01],
        dpp(DppOp::Carry(VectorCarryOp::SubCoCiU32), 5, 1, 2, dpp16_rev),
    );
    rt(
        &[0x5000_00E9, 0x0539_7700],
        dpp(
            DppOp::Carry(VectorCarryOp::AddCoCiU32),
            0,
            0,
            0,
            DppCtrl::Dpp8 {
                lane_sel: 0x05_3977,
                fi: false,
            },
        ),
    );
    // v_mov_b32_dpp v5, v1 dpp8:[0,1,2,3,4,5,6,7]: identity lane selects.
    let (mov, _) = decode_inst(&[0x7E0A_02E9, 0xFAC6_8801], 0).unwrap();
    let Inst::Dpp(d) = mov else {
        panic!("not DPP: {mov:?}")
    };
    assert_eq!(d.vsrc0, 1);
    assert!((0..64).all(|lane| d.source_lane(lane) == Some(lane)));
    // derived: v_cmp_gt_f32_dpp v1, v2 quad_perm:[3,2,1,0] (no LLVM gfx10 VOPC DPP line).
    let gt = VcmpOp::from_opcode(0x04).unwrap();
    rt(
        &[0x7C08_04FA, 0x0000_1B01],
        dpp(DppOp::Vopc(gt), 0, 1, 2, dpp16_rev),
    );
}

#[test]
fn interp_f16_and_modifier_keys() {
    // derived: v_interp_p2_f16 v5, v1, attr2.y, v3 (VOP3Interpe: attr[5:0], chan[7:6],
    // high[8] in the src0 field, the barycentric in src1, the p1 result in src2).
    rt(
        &[0xD75A_0005, 0x040E_0242],
        Inst::Vop3Interp {
            op: Vop3InterpOp::P2F16,
            vdst: 5,
            attr: 2,
            attrchan: 1,
            high: false,
            src: v(1),
            src2: v(3),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
            op_sel: 0,
        },
    );
    // f16 VOP2 in VOP3 form accepts abs / neg / clamp (v_add_f16_e64 v5, -v1, |v2| clamp).
    let (i, _) = decode_inst(&[0xD532_8205, 0x2002_0501], 0).unwrap();
    assert!(matches!(
        i,
        Inst::Vop3Vop2 {
            op: VectorAlu2Op::AddF16,
            clamp: true,
            abs_mask: 2,
            neg_mask: 1,
            ..
        }
    ));
    // v_add_nc_u32 clamp = unsigned saturation, accepted.
    let (i, _) = decode_inst(&[0xD525_8005, 0x0002_0501], 0).unwrap();
    assert!(matches!(
        i,
        Inst::Vop3Vop2 {
            op: VectorAlu2Op::AddNcU32,
            clamp: true,
            ..
        }
    ));
}

#[test]
fn decode_program_stops_at_the_final_endpgm() {
    // s_endpgm, then a data word that is not a valid instruction.
    let words = [0xBF81_0000, 0xFFFF_FFFF];
    let p = decode_program(&words).unwrap();
    assert_eq!(p.instructions.len(), 1);
    // A forward branch past an early s_endpgm keeps decoding.
    let words = [
        0xBF85_0001, // s_cbranch_scc1 +1
        0xBF81_0000, // early s_endpgm
        0xBF81_0000, // final s_endpgm
        0xFFFF_FFFF, // data
    ];
    let p = decode_program(&words).unwrap();
    assert_eq!(p.instructions.len(), 3);
}
