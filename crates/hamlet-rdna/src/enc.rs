use crate::{
    BranchCond, CmpOp, DppCtrl, DppInst, DppOp, DsOp, GlobalMemOp, Inst, MimgInst, Operand,
    ScalarAlu1Op, ScalarAlu2Op, ScalarDst, SdwaInst, SdwaOp, SdwaSrc, VectorAlu1Op, VectorAlu2Op,
    VectorAlu3Op,
};

/// Clean-room RDNA 2 (`gfx1030`) machine-code assembler for unit tests and Milestone kernels.
#[derive(Default)]
pub struct RdnaAssembler {
    words: Vec<u32>,
    labels: std::collections::HashMap<String, usize>,
    fixups: Vec<(usize, String)>,
}

/// VOP3 encoding of an unused source operand (inline constant `0`), as emitted by LLVM.
const VOP3_UNUSED_SRC: u16 = 128;

fn encode_operand(op: Operand) -> (u16, Option<u32>) {
    match op {
        Operand::Sgpr(s) => (s as u16, None),
        Operand::Vgpr(v) => (256 + v as u16, None),
        Operand::VccLo => (106, None),
        Operand::VccHi => (107, None),
        Operand::M0 => (124, None),
        Operand::ExecLo => (126, None),
        Operand::ExecHi => (127, None),
        Operand::InlineInt(i) if (0..=64).contains(&i) => ((128 + i) as u16, None),
        Operand::InlineInt(i) if (-16..=-1).contains(&i) => ((192 - i) as u16, None),
        Operand::InlineInt(i) => (255, Some(i as u32)),
        Operand::InlineFloat(bits) => match bits {
            b if b == 0.5f32.to_bits() => (240, None),
            b if b == (-0.5f32).to_bits() => (241, None),
            b if b == 1.0f32.to_bits() => (242, None),
            b if b == (-1.0f32).to_bits() => (243, None),
            b if b == 2.0f32.to_bits() => (244, None),
            b if b == (-2.0f32).to_bits() => (245, None),
            b if b == 4.0f32.to_bits() => (246, None),
            b if b == (-4.0f32).to_bits() => (247, None),
            b if b == 0.15915494f32.to_bits() => (248, None),
            b => (255, Some(b)),
        },
        Operand::Literal(lit) => (255, Some(lit)),
        Operand::Null => (125, None),
        Operand::VccZ => (251, None),
        Operand::ExecZ => (252, None),
        Operand::Scc => (253, None),
    }
}

/// SDWA source as `(8-bit code, scalar-space flag)`; VGPRs use the plain register number.
fn sdwa_src_code(src: &SdwaSrc) -> (u32, u32) {
    match src.operand {
        Operand::Vgpr(v) => (v as u32, 0),
        other => {
            let (code, lit) = encode_operand(other);
            assert!(
                lit.is_none() && code < 256,
                "SDWA sources cannot be literals"
            );
            (code as u32, 1)
        }
    }
}

fn sdwa_src_bits(src: &SdwaSrc, shift: u32) -> u32 {
    let (_, scalar) = sdwa_src_code(src);
    (src.sel.to_bits() << shift)
        | ((src.sext as u32) << (shift + 3))
        | ((src.neg as u32) << (shift + 4))
        | ((src.abs as u32) << (shift + 5))
        | (scalar << (shift + 7))
}

fn encode_sdwa(i: &SdwaInst) -> Vec<u32> {
    let src1_code = i.src1.as_ref().map_or(0, |s| sdwa_src_code(s).0);
    let w0 = match i.op {
        SdwaOp::Vop1(op) => (0x3F << 25) | ((i.vdst as u32) << 17) | (op.opcode() << 9) | 0xF9,
        SdwaOp::Vop2(op) => (op.opcode() << 25) | ((i.vdst as u32) << 17) | (src1_code << 9) | 0xF9,
        SdwaOp::Vopc(op) => (0x3E << 25) | (op.opcode() << 17) | (src1_code << 9) | 0xF9,
        SdwaOp::Carry(op) => {
            ((op.opcode() - 0x100) << 25) | ((i.vdst as u32) << 17) | (src1_code << 9) | 0xF9
        }
    };
    let mut w1 = sdwa_src_code(&i.src0).0 | sdwa_src_bits(&i.src0, 16);
    if let Some(src1) = &i.src1 {
        w1 |= sdwa_src_bits(src1, 24);
    }
    match i.op {
        SdwaOp::Vopc(op) => {
            if !op.cmpx && i.sdst != ScalarDst::VccLo {
                w1 |= (1 << 15) | ((i.sdst.to_code() as u32 & 0x7F) << 8);
            }
        }
        _ => {
            w1 |= (i.dst_sel.to_bits() << 8)
                | ((i.dst_unused as u32) << 11)
                | ((i.clamp as u32) << 13)
                | ((i.omod as u32 & 3) << 14);
        }
    }
    vec![w0, w1]
}

fn encode_dpp(i: &DppInst) -> Vec<u32> {
    let (code, ctrl_bits) = match i.ctrl {
        DppCtrl::Dpp16 {
            dpp_ctrl,
            fi,
            bound_ctrl,
            bank_mask,
            row_mask,
        } => (
            0xFAu32,
            ((dpp_ctrl as u32 & 0x1FF) << 8)
                | ((fi as u32) << 18)
                | ((bound_ctrl as u32) << 19)
                | ((i.src0_neg as u32) << 20)
                | ((i.src0_abs as u32) << 21)
                | ((i.src1_neg as u32) << 22)
                | ((i.src1_abs as u32) << 23)
                | ((bank_mask as u32 & 0xF) << 24)
                | ((row_mask as u32 & 0xF) << 28),
        ),
        DppCtrl::Dpp8 { lane_sel, fi } => (if fi { 0xEA } else { 0xE9 }, lane_sel << 8),
    };
    let w0 = match i.op {
        DppOp::Vop1(op) => (0x3F << 25) | ((i.vdst as u32) << 17) | (op.opcode() << 9) | code,
        DppOp::Vop2(op) => {
            (op.opcode() << 25)
                | ((i.vdst as u32) << 17)
                | ((i.vsrc1.unwrap_or(0) as u32) << 9)
                | code
        }
        DppOp::Carry(op) => {
            ((op.opcode() - 0x100) << 25)
                | ((i.vdst as u32) << 17)
                | ((i.vsrc1.unwrap_or(0) as u32) << 9)
                | code
        }
        DppOp::Vopc(op) => {
            (0x3E << 25) | (op.opcode() << 17) | ((i.vsrc1.unwrap_or(0) as u32) << 9) | code
        }
    };
    vec![w0, ctrl_bits | i.vsrc0 as u32]
}

/// Encode operands sharing the single trailing literal dword of an instruction.
fn encode_operands<const N: usize>(ops: [Operand; N]) -> ([u16; N], Option<u32>) {
    let mut codes = [0u16; N];
    let mut lit: Option<u32> = None;
    for (code, op) in codes.iter_mut().zip(ops) {
        let (c, l) = encode_operand(op);
        *code = c;
        if let Some(l) = l {
            assert!(
                lit.is_none_or(|prev| prev == l),
                "RDNA 2 instructions support at most one distinct literal"
            );
            lit = Some(l);
        }
    }
    (codes, lit)
}

fn sopp(opcode: u32, simm16: u16) -> u32 {
    (0x17F << 23) | (opcode << 16) | simm16 as u32
}

fn vop3_w0(opcode: u32, vdst: u8, bits_14_8: u32, clamp: bool) -> u32 {
    (0x35 << 26) | (opcode << 16) | ((clamp as u32) << 15) | (bits_14_8 << 8) | vdst as u32
}

fn vop3_w1(codes: [u16; 3], neg_mask: u8) -> u32 {
    ((neg_mask as u32 & 7) << 29)
        | ((codes[2] as u32) << 18)
        | ((codes[1] as u32) << 9)
        | codes[0] as u32
}

fn with_literal(mut words: Vec<u32>, lit: Option<u32>) -> Vec<u32> {
    words.extend(lit);
    words
}

fn branch_opcode(cond: BranchCond) -> u32 {
    match cond {
        BranchCond::Always => 0x02,
        BranchCond::Scc0 => 0x04,
        BranchCond::Scc1 => 0x05,
        BranchCond::VccZ => 0x06,
        BranchCond::VccNz => 0x07,
        BranchCond::ExecZ => 0x08,
        BranchCond::ExecNz => 0x09,
    }
}

fn sopc_opcode(cmp: CmpOp, signed: bool) -> u32 {
    match (cmp, signed) {
        (CmpOp::Eq, true) => 0x00,
        (CmpOp::Lg | CmpOp::Ne, true) => 0x01,
        (CmpOp::Gt, true) => 0x02,
        (CmpOp::Ge, true) => 0x03,
        (CmpOp::Lt, true) => 0x04,
        (CmpOp::Le, true) => 0x05,
        (CmpOp::Eq, false) => 0x06,
        (CmpOp::Lg | CmpOp::Ne, false) => 0x07,
        (CmpOp::Gt, false) => 0x08,
        (CmpOp::Ge, false) => 0x09,
        (CmpOp::Lt, false) => 0x0A,
        (CmpOp::Le, false) => 0x0B,
    }
}

fn soffset_code(op: Option<Operand>) -> u32 {
    match op {
        None => 125,
        Some(o) => {
            let (c, lit) = encode_operand(o);
            assert!(lit.is_none(), "scalar offsets cannot use a literal");
            c as u32
        }
    }
}

fn encode_mimg(m: &MimgInst) -> Vec<u32> {
    let op = m.op.opcode();
    let w0 = (0x3C << 26)
        | ((m.slc as u32) << 25)
        | ((op & 0x7F) << 18)
        | ((m.lwe as u32) << 17)
        | ((m.tfe as u32) << 16)
        | ((m.r128 as u32) << 15)
        | ((m.glc as u32) << 13)
        | ((m.unrm as u32) << 12)
        | ((m.dmask as u32 & 0xF) << 8)
        | ((m.dlc as u32) << 7)
        | (m.dim.to_bits() << 3)
        | ((m.nsa_dwords as u32 & 3) << 1)
        | (op >> 7);
    let w1 = ((m.d16 as u32) << 31)
        | ((m.a16 as u32) << 30)
        | (((m.ssamp as u32 / 4) & 0x1F) << 21)
        | (((m.srsrc as u32 / 4) & 0x1F) << 16)
        | ((m.vdata as u32) << 8)
        | m.vaddr[0] as u32;
    let mut words = vec![w0, w1];
    for d in 0..m.nsa_dwords as usize {
        let b = &m.vaddr[1 + 4 * d..5 + 4 * d];
        words.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    words
}

/// Encode any decodable [`Inst`] into `gfx1030` machine words (inverse of [`crate::decode_inst`]).
///
/// # Panics
/// If an instruction needs two different literal values, or a scalar offset uses a literal
/// (both are unencodable on RDNA 2).
pub fn encode_inst(inst: &Inst) -> Vec<u32> {
    match *inst {
        Inst::Nop => vec![sopp(0x00, 0)],
        Inst::EndPgm => vec![sopp(0x01, 0)],
        Inst::Barrier => vec![sopp(0x0A, 0)],
        Inst::WaitCnt(imm) => vec![sopp(0x0C, imm)],
        Inst::CodeEnd => vec![sopp(0x1F, 0)],
        Inst::SoppHint { op, simm16 } => vec![sopp(op.opcode(), simm16)],
        Inst::Branch { cond, rel_dwords } => vec![sopp(branch_opcode(cond), rel_dwords as u16)],
        Inst::Sop1 { op, sdst, src0 } => {
            let (dst_w, src_w) = op.widths();
            let dst = if dst_w == 0 { 0 } else { sdst.to_code() as u32 };
            let ([c0], lit) = if src_w == 0 {
                ([0], None)
            } else {
                encode_operands([src0])
            };
            assert!(c0 < 256, "SOP1 src0 cannot be a VGPR");
            with_literal(
                vec![(0x17D << 23) | (dst << 16) | (op.opcode() << 8) | c0 as u32],
                lit,
            )
        }
        Inst::Sop2 {
            op,
            sdst,
            src0,
            src1,
        } => {
            let ([c0, c1], lit) = encode_operands([src0, src1]);
            assert!(c0 < 256 && c1 < 256, "SOP2 operands cannot be VGPRs");
            with_literal(
                vec![
                    (0b10 << 30)
                        | (op.opcode() << 23)
                        | ((sdst.to_code() as u32) << 16)
                        | ((c1 as u32) << 8)
                        | c0 as u32,
                ],
                lit,
            )
        }
        Inst::SopkMovI32 { sdst, simm16 } => {
            vec![(0xB << 28) | ((sdst.to_code() as u32) << 16) | simm16 as u16 as u32]
        }
        Inst::Sopk { op, sdst, simm16 } => vec![
            (0xB << 28)
                | (op.opcode() << 23)
                | ((sdst.to_code() as u32) << 16)
                | simm16 as u16 as u32,
        ],
        Inst::Sopc {
            cmp,
            signed,
            src0,
            src1,
        } => {
            let ([c0, c1], lit) = encode_operands([src0, src1]);
            assert!(c0 < 256 && c1 < 256, "SOPC operands cannot be VGPRs");
            with_literal(
                vec![
                    (0x17E << 23)
                        | (sopc_opcode(cmp, signed) << 16)
                        | ((c1 as u32) << 8)
                        | c0 as u32,
                ],
                lit,
            )
        }
        Inst::Vop1 { op, vdst, src0 } => {
            let ([c0], lit) = encode_operands([src0]);
            with_literal(
                vec![(0x3F << 25) | ((vdst as u32) << 17) | (op.opcode() << 9) | c0 as u32],
                lit,
            )
        }
        Inst::Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
        } => {
            let ([c0], lit) = encode_operands([src0]);
            with_literal(
                vec![
                    (op.opcode() << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | c0 as u32,
                ],
                lit,
            )
        }
        Inst::Vop3 {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            abs_mask,
            neg_mask,
        } => {
            let (codes, lit) = encode_operands([src0, src1, src2]);
            with_literal(
                vec![
                    vop3_w0(op.opcode(), vdst, abs_mask as u32 & 7, clamp),
                    vop3_w1(codes, neg_mask),
                ],
                lit,
            )
        }
        Inst::Vop3Vop1 {
            op,
            vdst,
            src0,
            clamp,
            abs,
            neg,
        } => {
            let ([c0], lit) = encode_operands([src0]);
            with_literal(
                vec![
                    vop3_w0(0x180 + op.opcode(), vdst, abs as u32, clamp),
                    vop3_w1([c0, VOP3_UNUSED_SRC, VOP3_UNUSED_SRC], neg as u8),
                ],
                lit,
            )
        }
        Inst::Vop3Vop2 {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            abs_mask,
            neg_mask,
        } => {
            let ([c0, c1, c2], lit) = if op == VectorAlu2Op::CndmaskB32 {
                encode_operands([src0, src1, src2])
            } else {
                let ([c0, c1], lit) = encode_operands([src0, src1]);
                ([c0, c1, VOP3_UNUSED_SRC], lit)
            };
            with_literal(
                vec![
                    vop3_w0(0x100 + op.opcode(), vdst, abs_mask as u32 & 7, clamp),
                    vop3_w1([c0, c1, c2], neg_mask),
                ],
                lit,
            )
        }
        Inst::VopCarry {
            op,
            vdst,
            sdst,
            src0,
            src1,
            carry_in,
        } => {
            let e32_vsrc1 = match src1 {
                Operand::Vgpr(v) => Some(v),
                _ => None,
            };
            match (e32_vsrc1, carry_in) {
                (Some(vsrc1), Some(Operand::VccLo))
                    if sdst == ScalarDst::VccLo && op.has_carry_in() =>
                {
                    let ([c0], lit) = encode_operands([src0]);
                    with_literal(
                        vec![
                            ((op.opcode() - 0x100) << 25)
                                | ((vdst as u32) << 17)
                                | ((vsrc1 as u32) << 9)
                                | c0 as u32,
                        ],
                        lit,
                    )
                }
                _ => {
                    let ([c0, c1, c2], lit) = match carry_in {
                        Some(ci) => encode_operands([src0, src1, ci]),
                        None => {
                            let ([c0, c1], lit) = encode_operands([src0, src1]);
                            ([c0, c1, VOP3_UNUSED_SRC], lit)
                        }
                    };
                    with_literal(
                        vec![
                            vop3_w0(op.opcode(), vdst, sdst.to_code() as u32 & 0x7F, false),
                            vop3_w1([c0, c1, c2], 0),
                        ],
                        lit,
                    )
                }
            }
        }
        Inst::Permlane {
            op,
            vdst,
            src0,
            src1,
            src2,
            fi,
            bound_ctrl,
        } => {
            let (codes, lit) = encode_operands([src0, src1, src2]);
            let op_sel = (fi as u32) | ((bound_ctrl as u32) << 1);
            with_literal(
                vec![
                    vop3_w0(op.opcode(), vdst, op_sel << 3, false),
                    vop3_w1(codes, 0),
                ],
                lit,
            )
        }
        Inst::Vopc {
            cmp,
            is_float,
            signed,
            dst,
            src0,
            src1,
        } => {
            let opcode = encode_vopc_opcode(cmp, is_float, signed);
            match (dst, src1) {
                (ScalarDst::VccLo, Operand::Vgpr(vsrc1)) => {
                    let ([c0], lit) = encode_operands([src0]);
                    with_literal(
                        vec![(0x3E << 25) | (opcode << 17) | ((vsrc1 as u32) << 9) | c0 as u32],
                        lit,
                    )
                }
                _ => {
                    let ([c0, c1], lit) = encode_operands([src0, src1]);
                    with_literal(
                        vec![
                            (0x35 << 26) | (opcode << 16) | dst.to_code() as u32,
                            ((c1 as u32) << 9) | c0 as u32,
                        ],
                        lit,
                    )
                }
            }
        }
        Inst::Global {
            op,
            vdst,
            vaddr,
            vdata,
            saddr,
            offset,
        } => {
            let seg = 2u32; // GLOBAL
            let w0 =
                (0x37 << 26) | (op.opcode() << 18) | (seg << 14) | ((offset as u16 as u32) & 0xFFF);
            let saddr_bits = saddr.unwrap_or(0x7F) as u32;
            let w1 = ((vdst as u32) << 24)
                | ((saddr_bits & 0x7F) << 16)
                | ((vdata as u32) << 8)
                | vaddr as u32;
            vec![w0, w1]
        }
        Inst::Ds {
            op,
            vdst,
            addr,
            data0,
            offset0,
            offset1,
        } => vec![
            (0x36 << 26) | (op.opcode() << 18) | ((offset1 as u32) << 8) | offset0 as u32,
            ((vdst as u32) << 24) | ((data0 as u32) << 8) | addr as u32,
        ],
        Inst::Ds2 {
            op,
            vdst,
            addr,
            data0,
            data1,
            offset0,
            offset1,
        } => vec![
            (0x36 << 26) | (op.opcode() << 18) | ((offset1 as u32) << 8) | offset0 as u32,
            ((vdst as u32) << 24) | ((data1 as u32) << 16) | ((data0 as u32) << 8) | addr as u32,
        ],
        Inst::ImageBvh64IntersectRay { vdst, vaddr, srsrc } => {
            // MIMG 8-bit opcode 0xE7: bit 7 in w0[0], bits [6:0] = 0x67 in w0[24:18]
            let opcode = 0xE7u32;
            vec![
                (0x3C << 26) | ((opcode & 0x7F) << 18) | (0xF << 8) | ((opcode >> 7) & 1),
                (((srsrc & 0x1F) as u32) << 16) | ((vdst as u32) << 8) | vaddr as u32,
            ]
        }
        Inst::Mimg(ref m) => encode_mimg(m),
        Inst::Smem {
            op,
            sdst,
            sbase,
            soffset,
            offset,
            glc,
            dlc,
        } => vec![
            (0x3D << 26)
                | (op.opcode() << 18)
                | ((glc as u32) << 16)
                | ((dlc as u32) << 14)
                | ((sdst.to_code() as u32 & 0x7F) << 6)
                | ((sbase as u32 >> 1) & 0x3F),
            (soffset_code(soffset) << 25) | (offset as u32 & 0x1F_FFFF),
        ],
        Inst::Mubuf {
            op,
            vdata,
            vaddr,
            srsrc,
            soffset,
            offset,
            offen,
            idxen,
            glc,
            slc,
            dlc,
            tfe,
        } => {
            let opc = op.opcode();
            vec![
                (0x38 << 26)
                    | ((opc >> 7) << 25)
                    | ((opc & 0x7F) << 18)
                    | ((dlc as u32) << 15)
                    | ((glc as u32) << 14)
                    | ((idxen as u32) << 13)
                    | ((offen as u32) << 12)
                    | (offset as u32 & 0xFFF),
                (soffset_code(soffset) << 24)
                    | ((tfe as u32) << 23)
                    | ((slc as u32) << 22)
                    | (((srsrc as u32 / 4) & 0x1F) << 16)
                    | ((vdata as u32) << 8)
                    | vaddr as u32,
            ]
        }
        Inst::Exp {
            target,
            en,
            vsrc,
            compr,
            done,
            vm,
        } => vec![
            (0x3E << 26)
                | ((vm as u32) << 12)
                | ((done as u32) << 11)
                | ((compr as u32) << 10)
                | ((target.to_code() as u32 & 0x3F) << 4)
                | (en as u32 & 0xF),
            u32::from_le_bytes(vsrc),
        ],
        Inst::Vintrp {
            op,
            vdst,
            vsrc,
            attr,
            attrchan,
        } => vec![
            (0x32 << 26)
                | ((vdst as u32) << 18)
                | (op.opcode() << 16)
                | ((attr as u32 & 0x3F) << 10)
                | ((attrchan as u32 & 3) << 8)
                | vsrc as u32,
        ],
        Inst::Vop3Nop {
            w0_low,
            w1,
            literal,
        } => with_literal(
            vec![(0x35 << 26) | (0x180 << 16) | w0_low as u32, w1],
            literal,
        ),
        Inst::SopcExt { op, src0, src1 } => {
            let ([c0, c1], lit) = encode_operands([src0, src1]);
            assert!(c0 < 256 && c1 < 256, "SOPC operands cannot be VGPRs");
            with_literal(
                vec![(0x17E << 23) | (op.opcode() << 16) | ((c1 as u32) << 8) | c0 as u32],
                lit,
            )
        }
        Inst::Vop2K {
            op,
            vdst,
            src0,
            vsrc1,
            k,
        } => {
            let (c0, lit) = encode_operand(src0);
            assert!(
                lit.is_none_or(|l| l == k),
                "a literal src0 of a MADK op must equal K"
            );
            vec![
                (op.opcode() << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | c0 as u32,
                k,
            ]
        }
        Inst::Vcmp {
            op,
            dst,
            src0,
            src1,
            abs_mask,
            neg_mask,
        } => {
            let e32_dst = if op.cmpx {
                ScalarDst::ExecLo
            } else {
                ScalarDst::VccLo
            };
            match src1 {
                Operand::Vgpr(vsrc1) if dst == e32_dst && abs_mask == 0 && neg_mask == 0 => {
                    let ([c0], lit) = encode_operands([src0]);
                    with_literal(
                        vec![
                            (0x3E << 25) | (op.opcode() << 17) | ((vsrc1 as u32) << 9) | c0 as u32,
                        ],
                        lit,
                    )
                }
                _ => {
                    let ([c0, c1], lit) = encode_operands([src0, src1]);
                    with_literal(
                        vec![
                            vop3_w0(op.opcode(), dst.to_code(), abs_mask as u32 & 7, false),
                            vop3_w1([c0, c1, 0], neg_mask),
                        ],
                        lit,
                    )
                }
            }
        }
        Inst::Vop3Omod { omod, ref inst } => {
            let mut words = encode_inst(inst);
            assert!(words.len() >= 2, "omod requires a VOP3-encoded instruction");
            words[1] |= (omod as u32 & 3) << 27;
            words
        }
        Inst::Sdwa(ref i) => encode_sdwa(i),
        Inst::Dpp(ref i) => encode_dpp(i),
        Inst::Vop3OpSel { op_sel, ref inst } => {
            let mut words = encode_inst(inst);
            assert!(words.len() >= 2, "op_sel requires a VOP3-encoded instruction");
            words[0] |= (op_sel as u32 & 0xF) << 11;
            words
        }
        Inst::MubufAtomic {
            op,
            vdata,
            vaddr,
            srsrc,
            soffset,
            offset,
            offen,
            idxen,
            glc,
            slc,
            dlc,
        } => {
            let opc = op.opcode();
            vec![
                (0x38 << 26)
                    | ((opc >> 7) << 25)
                    | ((opc & 0x7F) << 18)
                    | ((dlc as u32) << 15)
                    | ((glc as u32) << 14)
                    | ((idxen as u32) << 13)
                    | ((offen as u32) << 12)
                    | (offset as u32 & 0xFFF),
                (soffset_code(soffset) << 24)
                    | ((slc as u32) << 22)
                    | (((srsrc as u32 / 4) & 0x1F) << 16)
                    | ((vdata as u32) << 8)
                    | vaddr as u32,
            ]
        }
        Inst::SetregImm32 { simm16, imm } => vec![(0xB << 28) | (0x15 << 23) | simm16 as u32, imm],
        Inst::Vop3Interp {
            op,
            vdst,
            attr,
            attrchan,
            high,
            src,
            src2,
            clamp,
            abs_mask,
            neg_mask,
            op_sel,
        } => {
            let ([c1, c2], lit) = encode_operands([src, src2]);
            let c0 = (attr as u16 & 0x3F) | ((attrchan as u16 & 3) << 6) | ((high as u16) << 8);
            with_literal(
                vec![
                    vop3_w0(
                        op.opcode(),
                        vdst,
                        (abs_mask as u32 & 7) | ((op_sel as u32 & 0xF) << 3),
                        clamp,
                    ),
                    vop3_w1([c0, c1, c2], neg_mask),
                ],
                lit,
            )
        }
        Inst::Vop3p {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            op_sel,
            op_sel_hi,
            neg_lo,
            neg_hi,
        } => {
            let ([c0, c1, c2], lit) = if op.src_count() == 3 {
                encode_operands([src0, src1, src2])
            } else {
                let ([c0, c1], lit) = encode_operands([src0, src1]);
                ([c0, c1, VOP3_UNUSED_SRC], lit)
            };
            with_literal(
                vec![
                    (0x198 << 23)
                        | (op.opcode() << 16)
                        | ((clamp as u32) << 15)
                        | (((op_sel_hi as u32 >> 2) & 1) << 14)
                        | ((op_sel as u32 & 7) << 11)
                        | ((neg_hi as u32 & 7) << 8)
                        | vdst as u32,
                    ((neg_lo as u32 & 7) << 29)
                        | ((op_sel_hi as u32 & 3) << 27)
                        | ((c2 as u32) << 18)
                        | ((c1 as u32) << 9)
                        | c0 as u32,
                ],
                lit,
            )
        }
        Inst::Mtbuf {
            op,
            vdata,
            vaddr,
            srsrc,
            soffset,
            offset,
            format,
            offen,
            idxen,
            glc,
            slc,
            dlc,
            tfe,
        } => {
            let opc = op.opcode();
            vec![
                (0x3A << 26)
                    | ((format as u32 & 0x7F) << 19)
                    | ((opc & 7) << 16)
                    | ((dlc as u32) << 15)
                    | ((glc as u32) << 14)
                    | ((idxen as u32) << 13)
                    | ((offen as u32) << 12)
                    | (offset as u32 & 0xFFF),
                (soffset_code(soffset) << 24)
                    | ((tfe as u32) << 23)
                    | ((slc as u32) << 22)
                    | ((opc >> 3) << 21)
                    | (((srsrc as u32 / 4) & 0x1F) << 16)
                    | ((vdata as u32) << 8)
                    | vaddr as u32,
            ]
        }
    }
}

impl RdnaAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn label(&mut self, name: &str) {
        self.labels.insert(name.to_string(), self.words.len());
    }

    pub fn finish(mut self) -> Vec<u32> {
        for (idx, target) in self.fixups {
            let target_word = *self
                .labels
                .get(&target)
                .unwrap_or_else(|| panic!("undefined label '{target}'"));
            // RDNA 2 SOPP branch offset is relative to PC after the branch instruction (idx + 1).
            let rel = (target_word as isize) - ((idx + 1) as isize);
            let simm16 = (rel as i16) as u16;
            self.words[idx] = (self.words[idx] & 0xFFFF_0000) | (simm16 as u32);
        }
        self.words
    }

    /// Append any decodable instruction (see [`encode_inst`]).
    pub fn inst(&mut self, inst: Inst) {
        self.words.extend(encode_inst(&inst));
    }

    pub fn s_nop(&mut self) {
        self.inst(Inst::Nop);
    }

    pub fn s_endpgm(&mut self) {
        self.inst(Inst::EndPgm);
    }

    pub fn s_code_end(&mut self) {
        self.inst(Inst::CodeEnd);
    }

    pub fn s_barrier(&mut self) {
        self.inst(Inst::Barrier);
    }

    pub fn s_waitcnt(&mut self, imm: u16) {
        self.inst(Inst::WaitCnt(imm));
    }

    pub fn s_branch(&mut self, cond: BranchCond, label: &str) {
        let idx = self.words.len();
        self.inst(Inst::Branch {
            cond,
            rel_dwords: 0,
        });
        self.fixups.push((idx, label.to_string()));
    }

    pub fn sop1(&mut self, op: ScalarAlu1Op, sdst: ScalarDst, src0: Operand) {
        self.inst(Inst::Sop1 { op, sdst, src0 });
    }

    pub fn sop2(&mut self, op: ScalarAlu2Op, sdst: ScalarDst, src0: Operand, src1: Operand) {
        self.inst(Inst::Sop2 {
            op,
            sdst,
            src0,
            src1,
        });
    }

    pub fn sopk_mov_i32(&mut self, sdst: ScalarDst, simm16: i16) {
        self.inst(Inst::SopkMovI32 { sdst, simm16 });
    }

    pub fn sopc(&mut self, cmp: CmpOp, signed: bool, src0: Operand, src1: Operand) {
        self.inst(Inst::Sopc {
            cmp,
            signed,
            src0,
            src1,
        });
    }

    pub fn vop1(&mut self, op: VectorAlu1Op, vdst: u8, src0: Operand) {
        self.inst(Inst::Vop1 { op, vdst, src0 });
    }

    pub fn vop2(&mut self, op: VectorAlu2Op, vdst: u8, src0: Operand, vsrc1: u8) {
        self.inst(Inst::Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
        });
    }

    pub fn vopc(&mut self, cmp: CmpOp, is_float: bool, signed: bool, src0: Operand, vsrc1: u8) {
        self.inst(Inst::Vopc {
            cmp,
            is_float,
            signed,
            dst: ScalarDst::VccLo,
            src0,
            src1: Operand::Vgpr(vsrc1),
        });
    }

    /// VOP3-encoded compare (always the 64-bit form, even when `sdst` is VCC).
    pub fn vopc_vop3(
        &mut self,
        cmp: CmpOp,
        is_float: bool,
        signed: bool,
        sdst: ScalarDst,
        src0: Operand,
        src1: Operand,
    ) {
        let opcode = encode_vopc_opcode(cmp, is_float, signed);
        let ([c0, c1], lit) = encode_operands([src0, src1]);
        self.words
            .push((0x35 << 26) | (opcode << 16) | (sdst.to_code() as u32));
        self.words.push(((c1 as u32) << 9) | (c0 as u32));
        self.words.extend(lit);
    }

    pub fn vop3(
        &mut self,
        op: VectorAlu3Op,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
    ) {
        self.inst(Inst::Vop3 {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        });
    }

    pub fn global_mem(
        &mut self,
        op: GlobalMemOp,
        vdst: u8,
        vaddr: u8,
        vdata: u8,
        saddr: Option<u8>,
        offset: i16,
    ) {
        self.inst(Inst::Global {
            op,
            vdst,
            vaddr,
            vdata,
            saddr,
            offset,
        });
    }

    pub fn ds(&mut self, op: DsOp, vdst: u8, addr: u8, data0: u8, offset0: u8, offset1: u8) {
        self.inst(Inst::Ds {
            op,
            vdst,
            addr,
            data0,
            offset0,
            offset1,
        });
    }

    pub fn image_bvh64_intersect_ray(&mut self, vdst: u8, vaddr: u8, srsrc: u8) {
        self.inst(Inst::ImageBvh64IntersectRay { vdst, vaddr, srsrc });
    }
}

fn encode_vopc_opcode(cmp: CmpOp, is_float: bool, signed: bool) -> u32 {
    match (is_float, signed, cmp) {
        (true, _, CmpOp::Lt) => 0x01,
        (true, _, CmpOp::Eq) => 0x02,
        (true, _, CmpOp::Le) => 0x03,
        (true, _, CmpOp::Gt) => 0x04,
        (true, _, CmpOp::Lg) => 0x05,
        (true, _, CmpOp::Ge) => 0x06,
        (true, _, CmpOp::Ne) => 0x0D,
        (false, true, CmpOp::Lt) => 0x81,
        (false, true, CmpOp::Eq) => 0x82,
        (false, true, CmpOp::Le) => 0x83,
        (false, true, CmpOp::Gt) => 0x84,
        (false, true, CmpOp::Lg | CmpOp::Ne) => 0x85,
        (false, true, CmpOp::Ge) => 0x86,
        (false, false, CmpOp::Lt) => 0xC1,
        (false, false, CmpOp::Eq) => 0xC2,
        (false, false, CmpOp::Le) => 0xC3,
        (false, false, CmpOp::Gt) => 0xC4,
        (false, false, CmpOp::Lg | CmpOp::Ne) => 0xC5,
        (false, false, CmpOp::Ge) => 0xC6,
    }
}
