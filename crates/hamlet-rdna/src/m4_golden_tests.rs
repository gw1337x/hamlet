//! Milestone 4 golden tests: the 64-bit VALU forms (MADK literals, SDWA, DPP, VOP3P), typed
//! buffer loads, general vector compares and the opcodes real title shaders need.
//!
//! Every machine word below was emitted by the console shader compiler and observed in the
//! captured shader corpus; the expected decodings follow the upstream LLVM `AMDGPU` TableGen
//! encodings (`VOP_SDWA9Ae`, `VOP_DPPe`, `VOP3Pe_gfx10`, `MTBUF_Real_gfx10`, `VOP2_MADK`,
//! `VOPC_Real_gfx10`, `SOP1/SOP2/SOPC_Real_gfx10`). None of them is produced by the encoder.

use crate::enc::encode_inst;
use crate::*;

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

fn f(x: f32) -> Operand {
    Operand::InlineFloat(x.to_bits())
}

fn sdwa_src(operand: Operand, sel: SdwaSel) -> SdwaSrc {
    SdwaSrc {
        operand,
        sel,
        sext: false,
        neg: false,
        abs: false,
    }
}

/// `(assembly, machine words, expected instruction, re-encodes bit-exactly)`.
/// The encoder writes the canonical inline-zero into unused VOP3 source fields where the
/// console compiler leaves them 0, so those forms round-trip without being bit-exact.
fn cases() -> Vec<(&'static str, Vec<u32>, Inst, bool)> {
    vec![
        (
            "v_fmamk_f32 v15, v8, 0x3d93dd98, v15",
            vec![0x581E_1F08, 0x3D93_DD98],
            Inst::Vop2K {
                op: Vop2KOp::FmamkF32,
                vdst: 15,
                src0: v(8),
                vsrc1: 15,
                k: 0x3D93_DD98,
            },
            true,
        ),
        (
            "v_fmaak_f32 v7, -2.0, v7, 3.0",
            vec![0x5A0E_0EF5, 0x4040_0000],
            Inst::Vop2K {
                op: Vop2KOp::FmaakF32,
                vdst: 7,
                src0: f(-2.0),
                vsrc1: 7,
                k: 3.0f32.to_bits(),
            },
            true,
        ),
        (
            "v_cvt_pkrtz_f16_f32 v1, v1, v2",
            vec![0x5E02_0501],
            Inst::Vop2 {
                op: VectorAlu2Op::CvtPkrtzF16F32,
                vdst: 1,
                src0: v(1),
                vsrc1: 2,
            },
            true,
        ),
        (
            "v_cvt_pkrtz_f16_f32_e64 v10, v10, 1.0",
            vec![0xD52F_000A, 0x0001_E50A],
            Inst::Vop3Vop2 {
                op: VectorAlu2Op::CvtPkrtzF16F32,
                vdst: 10,
                src0: v(10),
                src1: f(1.0),
                src2: Operand::InlineInt(0),
                clamp: false,
                abs_mask: 0,
                neg_mask: 0,
            },
            false,
        ),
        (
            "v_cvt_f32_u32_sdwa v0, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0",
            vec![0x7E00_0CF9, 0x0004_0602],
            Inst::Sdwa(SdwaInst {
                op: SdwaOp::Vop1(VectorAlu1Op::CvtF32U32),
                vdst: 0,
                sdst: ScalarDst::Null,
                src0: sdwa_src(v(2), SdwaSel::Word0),
                src1: None,
                dst_sel: SdwaSel::Dword,
                dst_unused: SdwaDstUnused::Pad,
                clamp: false,
                omod: 0,
            }),
            true,
        ),
        (
            "v_and_b32_sdwa v8, 63, v2 dst_sel:DWORD src0_sel:DWORD src1_sel:WORD_0",
            vec![0x3610_04F9, 0x0486_06BF],
            Inst::Sdwa(SdwaInst {
                op: SdwaOp::Vop2(VectorAlu2Op::AndB32),
                vdst: 8,
                sdst: ScalarDst::Null,
                src0: sdwa_src(Operand::InlineInt(63), SdwaSel::Dword),
                src1: Some(sdwa_src(v(2), SdwaSel::Word0)),
                dst_sel: SdwaSel::Dword,
                dst_unused: SdwaDstUnused::Pad,
                clamp: false,
                omod: 0,
            }),
            true,
        ),
        (
            "v_add_f32_dpp v8, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1",
            vec![0x0610_02FA, 0xFF08_B101],
            Inst::Dpp(DppInst {
                op: DppOp::Vop2(VectorAlu2Op::AddF32),
                vdst: 8,
                vsrc0: 1,
                vsrc1: Some(1),
                ctrl: DppCtrl::Dpp16 {
                    dpp_ctrl: 0xB1,
                    fi: false,
                    bound_ctrl: true,
                    bank_mask: 0xF,
                    row_mask: 0xF,
                },
                src0_neg: false,
                src0_abs: false,
                src1_neg: false,
                src1_abs: false,
            }),
            true,
        ),
        (
            "v_add_f32_dpp v8, v1, v8 row_rr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            vec![0x0610_10FA, 0xFF09_2801],
            Inst::Dpp(DppInst {
                op: DppOp::Vop2(VectorAlu2Op::AddF32),
                vdst: 8,
                vsrc0: 1,
                vsrc1: Some(8),
                ctrl: DppCtrl::Dpp16 {
                    dpp_ctrl: 0x128,
                    fi: false,
                    bound_ctrl: true,
                    bank_mask: 0xF,
                    row_mask: 0xF,
                },
                src0_neg: false,
                src0_abs: false,
                src1_neg: false,
                src1_abs: false,
            }),
            true,
        ),
        (
            "v_fma_mixlo_f16 v13, v14, v10, -0 op_sel_hi:[0,0,1]",
            vec![0xCC21_400D, 0x8202_150E],
            Inst::Vop3p {
                op: Vop3pOp::FmaMixloF16,
                vdst: 13,
                src0: v(14),
                src1: v(10),
                src2: Operand::InlineInt(0),
                clamp: false,
                op_sel: 0,
                op_sel_hi: 0b100,
                neg_lo: 0b100,
                neg_hi: 0,
            },
            true,
        ),
        (
            "v_fma_mixhi_f16 v11, v5, v10, v3",
            vec![0xCC22_000B, 0x040E_1505],
            Inst::Vop3p {
                op: Vop3pOp::FmaMixhiF16,
                vdst: 11,
                src0: v(5),
                src1: v(10),
                src2: v(3),
                clamp: false,
                op_sel: 0,
                op_sel_hi: 0,
                neg_lo: 0,
                neg_hi: 0,
            },
            true,
        ),
        (
            "tbuffer_load_format_xyzw v4, v0, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UNORM] idxen",
            vec![0xE9C3_2000, 0x8003_0400],
            Inst::Mtbuf {
                op: MtbufOp::LoadFormatXyzw,
                vdata: 4,
                vaddr: 0,
                srsrc: 12,
                soffset: Some(Operand::InlineInt(0)),
                offset: 0,
                format: 56,
                offen: false,
                idxen: true,
                glc: false,
                slc: false,
                dlc: false,
                tfe: false,
            },
            true,
        ),
        (
            "tbuffer_load_format_x v1, v0, s[12:15], 0 format:[BUF_FMT_8_UNORM] idxen",
            vec![0xE808_2000, 0x8003_0100],
            Inst::Mtbuf {
                op: MtbufOp::LoadFormatX,
                vdata: 1,
                vaddr: 0,
                srsrc: 12,
                soffset: Some(Operand::InlineInt(0)),
                offset: 0,
                format: 1,
                offen: false,
                idxen: true,
                glc: false,
                slc: false,
                dlc: false,
                tfe: false,
            },
            true,
        ),
        (
            "buffer_load_format_x v7, off, s[8:11], 0",
            vec![0xE000_0000, 0x8002_0700],
            Inst::Mubuf {
                op: MubufOp::LoadFormatX,
                vdata: 7,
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
            },
            true,
        ),
        (
            "v_lshrrev_b64 v[0:1], 0, v[4:5]",
            vec![0xD700_0000, 0x0002_0880],
            Inst::Vop3 {
                op: VectorAlu3Op::LshrrevB64,
                vdst: 0,
                src0: Operand::InlineInt(0),
                src1: v(4),
                src2: s(0),
                clamp: false,
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_min3_f32 v14, v9, v10, v8",
            vec![0xD551_000E, 0x0422_1509],
            Inst::Vop3 {
                op: VectorAlu3Op::Min3F32,
                vdst: 14,
                src0: v(9),
                src1: v(10),
                src2: v(8),
                clamp: false,
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_max3_f32 v9, v9, v10, v8",
            vec![0xD554_0009, 0x0422_1509],
            Inst::Vop3 {
                op: VectorAlu3Op::Max3F32,
                vdst: 9,
                src0: v(9),
                src1: v(10),
                src2: v(8),
                clamp: false,
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_cmp_nge_f32 vcc, s20, v3",
            vec![0x7C12_0614],
            Inst::Vcmp {
                op: VcmpOp {
                    pred: VcmpPred::Nge,
                    ty: VcmpType::F32,
                    cmpx: false,
                },
                dst: ScalarDst::VccLo,
                src0: s(20),
                src1: v(3),
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_cmpx_nge_f32 1.0, v10",
            vec![0x7C32_14F2],
            Inst::Vcmp {
                op: VcmpOp {
                    pred: VcmpPred::Nge,
                    ty: VcmpType::F32,
                    cmpx: true,
                },
                dst: ScalarDst::ExecLo,
                src0: f(1.0),
                src1: v(10),
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_cmpx_eq_i32 v19, v3",
            vec![0x7D24_0713],
            Inst::Vcmp {
                op: VcmpOp {
                    pred: VcmpPred::Eq,
                    ty: VcmpType::I32,
                    cmpx: true,
                },
                dst: ScalarDst::ExecLo,
                src0: v(19),
                src1: v(3),
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_cmp_class_f16 vcc, 0x7c01, v12",
            vec![0x7D1E_18FF, 0x0000_7C01],
            Inst::Vcmp {
                op: VcmpOp {
                    pred: VcmpPred::Class,
                    ty: VcmpType::F16,
                    cmpx: false,
                },
                dst: ScalarDst::VccLo,
                src0: Operand::Literal(0x7C01),
                src1: v(12),
                abs_mask: 0,
                neg_mask: 0,
            },
            true,
        ),
        (
            "v_cmp_ge_f32_e64 vcc, 1.0, |v0|",
            vec![0xD406_026A, 0x0002_00F2],
            Inst::Vcmp {
                op: VcmpOp {
                    pred: VcmpPred::Ge,
                    ty: VcmpType::F32,
                    cmpx: false,
                },
                dst: ScalarDst::VccLo,
                src0: f(1.0),
                src1: v(0),
                abs_mask: 0b10,
                neg_mask: 0,
            },
            true,
        ),
        (
            "s_wqm_b64 exec, exec",
            vec![0xBEFE_0A7E],
            Inst::Sop1 {
                op: ScalarAlu1Op::WqmB64,
                sdst: ScalarDst::ExecLo,
                src0: Operand::ExecLo,
            },
            true,
        ),
        (
            "s_mov_b32 s22, scc",
            vec![0xBE96_03FD],
            Inst::Sop1 {
                op: ScalarAlu1Op::MovB32,
                sdst: ScalarDst::Sgpr(22),
                src0: Operand::Scc,
            },
            true,
        ),
        (
            "s_bitcmp0_b32 s29, 2",
            vec![0xBF0C_821D],
            Inst::SopcExt {
                op: ScalarCmpExtOp::Bitcmp0B32,
                src0: s(29),
                src1: Operand::InlineInt(2),
            },
            true,
        ),
        (
            "s_bitcmp1_b32 s11, 3",
            vec![0xBF0D_830B],
            Inst::SopcExt {
                op: ScalarCmpExtOp::Bitcmp1B32,
                src0: s(11),
                src1: Operand::InlineInt(3),
            },
            true,
        ),
        (
            "s_bfm_b64 s[20:21], 2, 54",
            vec![0x9294_B682],
            Inst::Sop2 {
                op: ScalarAlu2Op::BfmB64,
                sdst: ScalarDst::Sgpr(20),
                src0: Operand::InlineInt(2),
                src1: Operand::InlineInt(54),
            },
            true,
        ),
        (
            "s_pack_ll_b32_b16 s10, s12, 0",
            vec![0x990A_800C],
            Inst::Sop2 {
                op: ScalarAlu2Op::PackLlB32B16,
                sdst: ScalarDst::Sgpr(10),
                src0: s(12),
                src1: Operand::InlineInt(0),
            },
            true,
        ),
        (
            "s_pack_hh_b32_b16 s19, s12, 0",
            vec![0x9A13_800C],
            Inst::Sop2 {
                op: ScalarAlu2Op::PackHhB32B16,
                sdst: ScalarDst::Sgpr(19),
                src0: s(12),
                src1: Operand::InlineInt(0),
            },
            true,
        ),
        (
            "v_swap_b32 v7, v11",
            vec![0x7E0E_CB0B],
            Inst::Vop1 {
                op: VectorAlu1Op::SwapB32,
                vdst: 7,
                src0: v(11),
            },
            true,
        ),
        (
            "v_floor_f32_e64 v3, v3 div:2",
            vec![0xD5A4_0003, 0x1800_0103],
            Inst::Vop3Omod {
                omod: 3,
                inst: Box::new(Inst::Vop3Vop1 {
                    op: VectorAlu1Op::FloorF32,
                    vdst: 3,
                    src0: v(3),
                    clamp: false,
                    abs: false,
                    neg: false,
                }),
            },
            false,
        ),
        (
            "v_sub_f32_e64 v4, 1.0, v5 mul:2",
            vec![0xD504_0004, 0x0802_0AF2],
            Inst::Vop3Omod {
                omod: 1,
                inst: Box::new(Inst::Vop3Vop2 {
                    op: VectorAlu2Op::SubF32,
                    vdst: 4,
                    src0: f(1.0),
                    src1: v(5),
                    src2: Operand::InlineInt(0),
                    clamp: false,
                    abs_mask: 0,
                    neg_mask: 0,
                }),
            },
            false,
        ),
        (
            "v_nop marker (shader header, literal payload)",
            vec![0xD580_0000, 0x03FE_0100, 0x0000_0AC0],
            Inst::Vop3Nop {
                w0_low: 0,
                w1: 0x03FE_0100,
                literal: Some(0xAC0),
            },
            true,
        ),
        (
            "v_nop marker (shader header, hash payload)",
            vec![0xD580_010E, 0x03FF_59CF, 0x06ED_C53A],
            Inst::Vop3Nop {
                w0_low: 0x010E,
                w1: 0x03FF_59CF,
                literal: Some(0x06ED_C53A),
            },
            true,
        ),
    ]
}

#[test]
fn real_shader_words_decode_exactly() {
    for (asm, words, expected, _) in cases() {
        let (inst, len) =
            decode_inst(&words, 0).unwrap_or_else(|e| panic!("`{asm}` failed to decode: {e}"));
        assert_eq!(inst, expected, "`{asm}` decoded to the wrong instruction");
        assert_eq!(len, words.len(), "`{asm}` decoded with the wrong length");
        assert_eq!(
            instruction_dwords(&words, 0),
            Some(words.len()),
            "`{asm}` format-level length mismatch"
        );
    }
}

#[test]
fn encoder_roundtrips_milestone4_forms() {
    for (asm, words, expected, exact) in cases() {
        let encoded = encode_inst(&expected);
        let (inst, len) = decode_inst(&encoded, 0)
            .unwrap_or_else(|e| panic!("re-encoded `{asm}` failed to decode: {e}"));
        assert_eq!(inst, expected, "`{asm}` did not survive encode -> decode");
        assert_eq!(len, encoded.len());
        if exact {
            assert_eq!(encoded, words, "`{asm}` is not bit-exact");
        }
    }
}

#[test]
fn madk_literal_is_shared_with_a_literal_src0() {
    // v_fmaak_f32 v5, 0x11213141, v2, 0x11213141: src0 selects the literal (255) and K is the
    // same dword, so the instruction is two dwords, not three.
    let words = [0x5A0A_04FF, 0x1121_3141, 0xBF81_0000];
    assert_eq!(instruction_dwords(&words, 0), Some(2));
    let (inst, len) = decode_inst(&words, 0).unwrap();
    assert_eq!(len, 2);
    assert_eq!(
        inst,
        Inst::Vop2K {
            op: Vop2KOp::FmaakF32,
            vdst: 5,
            src0: Operand::Literal(0x1121_3141),
            vsrc1: 2,
            k: 0x1121_3141,
        }
    );
    assert_eq!(encode_inst(&inst), words[..2]);
    // A truncated MADK instruction is an error, never a one-dword guess.
    assert!(matches!(
        decode_inst(&[0x581E_1F08], 0),
        Err(DecodeError::UnexpectedEof { .. })
    ));
}

#[test]
fn sdwa_scalar_sources_and_reserved_fields() {
    // The scalar-space bit (S0) flips the meaning of the 8-bit source code.
    let Inst::Sdwa(i) = decode_inst(&[0x3610_04F9, 0x0486_06BF], 0).unwrap().0 else {
        panic!("not SDWA");
    };
    assert_eq!(i.src0.operand, Operand::InlineInt(63));
    let Inst::Sdwa(i) = decode_inst(&[0x3610_04F9, 0x0406_06BF], 0).unwrap().0 else {
        panic!("not SDWA");
    };
    assert_eq!(i.src0.operand, Operand::Vgpr(0xBF));
    // src0_sel = 7 is reserved.
    assert!(matches!(
        decode_inst(&[0x7E00_0CF9, 0x0007_0602], 0),
        Err(DecodeError::UnsupportedModifier { .. })
    ));
    // dst_unused = 3 is reserved.
    assert!(matches!(
        decode_inst(&[0x7E00_0CF9, 0x0004_1E02], 0),
        Err(DecodeError::UnsupportedModifier { .. })
    ));
    // Sub-dword field geometry.
    assert_eq!(SdwaSel::Byte2.field(), (16, 8));
    assert_eq!(SdwaSel::Word1.field(), (16, 16));
    assert_eq!(SdwaSel::Dword.field(), (0, 32));
}

#[test]
fn vector_compare_opcode_space_roundtrips() {
    let mut defined = 0;
    for opcode in 0..=0xFFu32 {
        if let Some(op) = VcmpOp::from_opcode(opcode) {
            assert_eq!(op.opcode(), opcode, "{op:?}");
            defined += 1;
        }
    }
    // 16 f32 + 16 f64 + 16 f16 + 8 each of i32/i64/u32/u64 + 6 each of i16/u16 + 3 class,
    // each with a cmpx twin.
    assert_eq!(defined, 2 * (16 + 16 + 16 + 4 * 8 + 2 * 6 + 3));
    // Spot checks against the LLVM VOPC_Real_gfx10 table.
    let op = |o: u32| VcmpOp::from_opcode(o).unwrap();
    assert_eq!((op(0x09).pred, op(0x09).ty), (VcmpPred::Nge, VcmpType::F32));
    assert_eq!(
        (op(0x8F).pred, op(0x8F).ty),
        (VcmpPred::Class, VcmpType::F16)
    );
    assert_eq!((op(0x8A).pred, op(0x8A).ty), (VcmpPred::Eq, VcmpType::I16));
    assert_eq!((op(0xA9).pred, op(0xA9).ty), (VcmpPred::Lt, VcmpType::U16));
    assert_eq!((op(0xC8).pred, op(0xC8).ty), (VcmpPred::F, VcmpType::F16));
    assert_eq!((op(0xEF).pred, op(0xEF).ty), (VcmpPred::Tru, VcmpType::F16));
    assert!(op(0x92).cmpx && op(0x92).ty == VcmpType::I32);
    assert!(VcmpOp::from_opcode(0x40).is_none());
    // The plain f32 / i32 / u32 compares keep decoding to the compact `Inst::Vopc`.
    assert!(matches!(
        decode_inst(&[0x7C02_0501], 0).unwrap().0,
        Inst::Vopc {
            cmp: CmpOp::Lt,
            is_float: true,
            ..
        }
    ));
}

#[test]
fn dpp_source_lane_mapping() {
    let dpp = |dpp_ctrl: u16| DppInst {
        op: DppOp::Vop1(VectorAlu1Op::MovB32),
        vdst: 0,
        vsrc0: 0,
        vsrc1: None,
        ctrl: DppCtrl::Dpp16 {
            dpp_ctrl,
            fi: false,
            bound_ctrl: false,
            bank_mask: 0xF,
            row_mask: 0xF,
        },
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
    };
    // quad_perm:[1,0,3,2] swaps horizontal neighbours inside every quad.
    let swap = dpp(0xB1);
    assert_eq!(
        (0..8)
            .map(|l| swap.source_lane(l).unwrap())
            .collect::<Vec<_>>(),
        vec![1, 0, 3, 2, 5, 4, 7, 6]
    );
    // row_sr:1 reads the previous lane and runs off the start of each 16-lane row.
    let sr1 = dpp(0x111);
    assert_eq!(sr1.source_lane(0), None);
    assert_eq!(sr1.source_lane(5), Some(4));
    assert_eq!(sr1.source_lane(16), None);
    assert_eq!(sr1.source_lane(17), Some(16));
    // row_sl:15 only has a source for lane 0 of a row.
    let sl15 = dpp(0x10F);
    assert_eq!(sl15.source_lane(32), Some(47));
    assert_eq!(sl15.source_lane(33), None);
    // row_rr:8 swaps the two halves of a row; row_mirror reverses it.
    assert_eq!(dpp(0x128).source_lane(3), Some(11));
    assert_eq!(dpp(0x128).source_lane(27), Some(19));
    assert_eq!(dpp(0x140).source_lane(18), Some(29));
    assert_eq!(dpp(0x141).source_lane(9), Some(14));
    // DPP8: lane i of each 8-lane group reads lane sel[i].
    let reverse: u32 = (0..8).map(|i| (7 - i) << (3 * i)).sum();
    let dpp8 = DppInst {
        ctrl: DppCtrl::Dpp8 {
            lane_sel: reverse,
            fi: true,
        },
        ..dpp(0)
    };
    assert_eq!(dpp8.source_lane(0), Some(7));
    assert_eq!(dpp8.source_lane(13), Some(10));
    // Encode -> decode keeps the DPP8 selectors and the fetch-inactive source code.
    let inst = Inst::Dpp(dpp8);
    let words = encode_inst(&inst);
    assert_eq!(words[0] & 0x1FF, 0xEA);
    assert_eq!(decode_inst(&words, 0).unwrap(), (inst, 2));
}

#[test]
fn buffer_formats_and_typed_load_accounting() {
    let fmt = |n: u8| BufFormat::from_gfx10(n).unwrap();
    assert_eq!(fmt(56).bits, [8, 8, 8, 8]);
    assert_eq!(fmt(56).numeric, BufNumeric::Unorm);
    assert_eq!(fmt(56).bytes(), 4);
    assert_eq!((fmt(1).components, fmt(1).numeric), (1, BufNumeric::Unorm));
    assert_eq!((fmt(5).components, fmt(5).numeric), (1, BufNumeric::Uint));
    assert_eq!((fmt(14).components, fmt(14).bytes()), (2, 2));
    assert_eq!(fmt(13).numeric, BufNumeric::Float);
    assert_eq!(
        (fmt(22).bits, fmt(22).numeric),
        ([32, 0, 0, 0], BufNumeric::Float)
    );
    assert_eq!((fmt(74).components, fmt(74).bytes()), (3, 12));
    assert_eq!((fmt(77).components, fmt(77).bytes()), (4, 16));
    // Packed formats are named most-significant field first: 2_10_10_10 keeps x in the low
    // 10 bits, 10_11_11 is R11G11B10.
    assert_eq!(fmt(50).bits, [10, 10, 10, 2]);
    assert_eq!(fmt(36).bits, [11, 11, 10, 0]);
    assert_eq!(fmt(36).numeric, BufNumeric::Float);
    assert!(BufFormat::from_gfx10(0).is_none());
    assert!(BufFormat::from_gfx10(78).is_none());

    assert_eq!(MtbufOp::LoadFormatXyz.components(), 3);
    assert_eq!(MtbufOp::LoadFormatXyz.data_dwords(), 3);
    assert_eq!(MtbufOp::LoadFormatD16Xyz.data_dwords(), 2);
    assert!(MtbufOp::LoadFormatD16Xyz.is_load() && MtbufOp::LoadFormatD16Xyz.is_d16());
    assert!(!MtbufOp::StoreFormatXy.is_load());
    // The d16 opcode bit lives in the second dword.
    let inst = Inst::Mtbuf {
        op: MtbufOp::LoadFormatD16Xy,
        vdata: 3,
        vaddr: 9,
        srsrc: 20,
        soffset: None,
        offset: 0x7FF,
        format: 29,
        offen: true,
        idxen: true,
        glc: true,
        slc: true,
        dlc: true,
        tfe: false,
    };
    let words = encode_inst(&inst);
    assert_eq!((words[1] >> 21) & 1, 1);
    assert_eq!(decode_inst(&words, 0).unwrap(), (inst, 2));
}

#[test]
fn image_sample_family_address_accounting() {
    let base = MimgInst {
        op: MimgOp::Sample,
        vdata: 0,
        vaddr: [0; 13],
        nsa_dwords: 0,
        srsrc: 0,
        ssamp: 0,
        dmask: 0xF,
        dim: MimgDim::D2,
        unrm: false,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    };
    let dwords = |op: MimgOp, dim: MimgDim| MimgInst { op, dim, ..base }.address_dwords();
    assert_eq!(dwords(MimgOp::Sample, MimgDim::D2), 2);
    assert_eq!(dwords(MimgOp::SampleLz, MimgDim::D2Array), 3);
    assert_eq!(dwords(MimgOp::SampleL, MimgDim::D2), 3);
    assert_eq!(dwords(MimgOp::SampleCLz, MimgDim::D2), 3);
    assert_eq!(dwords(MimgOp::SampleCBClO, MimgDim::D2), 6); // offset, bias, zcmp, s, t, clamp
    assert_eq!(dwords(MimgOp::SampleD, MimgDim::D3), 9);
    assert_eq!(dwords(MimgOp::SampleCoarseDCl, MimgDim::D2), 7);
    assert_eq!(dwords(MimgOp::Gather4Lz, MimgDim::D2), 2);
    assert_eq!(dwords(MimgOp::Gather4CLzO, MimgDim::D2Array), 5);
    assert_eq!(dwords(MimgOp::LoadMip, MimgDim::D2), 3);
    assert_eq!(dwords(MimgOp::GetLod, MimgDim::D2), 2);
    assert_eq!(dwords(MimgOp::GetResinfo, MimgDim::Cube), 1);
    // Gathers always return four texels; the suffix decomposition matches the opcode.
    let gather = MimgInst {
        op: MimgOp::Gather4Lz,
        dmask: 1,
        ..base
    };
    assert_eq!(gather.data_dwords(), 4);
    let mods = MimgOp::SampleCBClO.sample_mods().unwrap();
    assert!(mods.compare && mods.bias && mods.lod_clamp && mods.offset && !mods.gather);
    assert!(MimgOp::Gather4Lz.sample_mods().unwrap().lod_zero);
    assert!(MimgOp::Load.sample_mods().is_none() && !MimgOp::Load.uses_sampler());
    assert!(MimgOp::GetLod.uses_sampler());
    // image_gather4_lz v[8:11], v[4:5], s[24:31], s[12:15] dmask:0x1 dim:2D (title word).
    let (inst, len) = decode_inst(&[0xF11C_0108, 0x0066_0404], 0).unwrap();
    assert_eq!(len, 2);
    let Inst::Mimg(m) = inst else {
        panic!("not MIMG")
    };
    assert_eq!((m.op, m.dim, m.dmask), (MimgOp::Gather4Lz, MimgDim::D2, 1));
    assert_eq!((m.vdata, m.srsrc, m.ssamp), (4, 24, 12));
    assert_eq!(m.address_registers(), vec![4, 5]);
}

/// Every raw shader of the live capture (when present on this machine) decodes: the census
/// must report at least 99% of instructions, every branch must land on an instruction
/// boundary, and every shader must end at its final `s_endpgm`.
#[test]
fn live_capture_corpus_decodes_at_least_99_percent() {
    let dir = std::env::var("HAMLET_SHADER_CORPUS")
        .unwrap_or_else(|_| r"D:\gw\hamlet\captures\m3_shaders_live".to_string());
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("shader corpus {dir} not present; skipping");
        return;
    };
    let (mut files, mut decoded, mut unsupported, mut bad_branches, mut unterminated) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.extension().is_none_or(|x| x != "bin") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        if bytes.starts_with(b"DXBC") {
            continue;
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let census = census_program(&words);
        files += 1;
        decoded += census.instructions;
        unsupported += census.unsupported_instructions;
        if !matches!(census.end, CensusEnd::EndPgm { .. }) {
            unterminated += 1;
        }
        // Branch targets are the strongest desync detector: a wrong instruction length
        // anywhere before a branch moves its target off the instruction grid.
        if let Ok(prog) = decode_program(&words[..census.dwords_scanned]) {
            let starts: std::collections::BTreeSet<u32> =
                prog.instructions.iter().map(|i| i.pc_bytes).collect();
            for d in &prog.instructions {
                if let Inst::Branch { rel_dwords, .. } = d.op {
                    let target = (d.pc_bytes + d.size_bytes) as i64 + 4 * rel_dwords as i64;
                    if !starts.contains(&(target as u32)) {
                        bad_branches += 1;
                    }
                }
            }
        }
    }
    if files == 0 {
        eprintln!("shader corpus {dir} holds no raw shaders; skipping");
        return;
    }
    let coverage = 100.0 * decoded as f64 / (decoded + unsupported) as f64;
    eprintln!(
        "corpus: {files} shaders, {decoded} / {} instructions decoded ({coverage:.4}%)",
        decoded + unsupported
    );
    assert!(coverage >= 99.0, "decode coverage {coverage:.4}% < 99%");
    assert_eq!(bad_branches, 0, "branches off the instruction grid");
    assert_eq!(unterminated, 0, "shaders that did not end at s_endpgm");
}
