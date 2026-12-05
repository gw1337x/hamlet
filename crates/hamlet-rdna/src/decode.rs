//! `gfx1030` decoder. Bitfield layouts follow the LLVM `*_Real_gfx10` / `*e_gfx10` encoding
//! classes (see the per-family comments).

use crate::{
    BranchCond, CmpOp, DecodeError, DecodedInst, DppCtrl, DppInst, DppOp, Ds2Op, DsOp, ExpTarget,
    GlobalMemOp, Inst, InterpOp, MimgDim, MimgInst, MimgOp, MtbufOp, MubufAtomicOp, MubufOp,
    Operand, PermlaneOp, Program, ScalarAlu1Op, ScalarAlu2Op, ScalarCmpExtOp, ScalarDst,
    ScalarKOp, SdwaDstUnused, SdwaInst, SdwaOp, SdwaSel, SdwaSrc, SmemOp, SoppHintOp, VcmpOp,
    VectorAlu1Op, VectorAlu2Op, VectorAlu3Op, VectorCarryOp, Vop2KOp, Vop3InterpOp, Vop3pOp,
};

/// Top-level instruction encodings distinguished by the leading opcode bits of dword 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Encoding {
    Sopp,
    Sop1,
    Sopc,
    Sopk,
    Sop2,
    Vop1,
    Vopc,
    Vop2,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Flat,
    Mubuf,
    Mtbuf,
    Mimg,
    Smem,
    Exp,
}

pub(crate) fn encoding_of(w0: u32) -> Option<Encoding> {
    Some(match w0 >> 23 {
        0x17F => Encoding::Sopp,
        0x17D => Encoding::Sop1,
        0x17E => Encoding::Sopc,
        _ if (w0 >> 28) == 0xB => Encoding::Sopk,
        _ if (w0 >> 30) == 0b10 => Encoding::Sop2,
        _ if (w0 >> 25) == 0x3F => Encoding::Vop1,
        _ if (w0 >> 25) == 0x3E => Encoding::Vopc,
        _ if (w0 >> 31) == 0 => Encoding::Vop2,
        _ => match w0 >> 26 {
            0x32 => Encoding::Vintrp,
            0x33 => Encoding::Vop3p,
            0x35 => Encoding::Vop3,
            0x36 => Encoding::Ds,
            0x37 => Encoding::Flat,
            0x38 => Encoding::Mubuf,
            0x3A => Encoding::Mtbuf,
            0x3C => Encoding::Mimg,
            0x3D => Encoding::Smem,
            0x3E => Encoding::Exp,
            _ => return None,
        },
    })
}

/// Encoded length in dwords of the instruction at `offset`, derived only from format-level
/// fields (literal / DPP / SDWA / NSA dwords). Works for opcodes this crate cannot decode,
/// which lets the census resynchronise past them. `None` = unknown encoding or truncated.
pub fn instruction_dwords(words: &[u32], offset: usize) -> Option<usize> {
    let w0 = *words.get(offset)?;
    let lit = |code: u32| usize::from(code == 255);
    let n = match encoding_of(w0)? {
        Encoding::Sopp => 1,
        Encoding::Sop1 => 1 + lit(w0 & 0xFF),
        Encoding::Sopc | Encoding::Sop2 => {
            1 + usize::from((w0 & 0xFF) == 255 || ((w0 >> 8) & 0xFF) == 255)
        }
        // s_setreg_imm32_b32 (SOPK_Real64 0x15) carries a 32-bit immediate.
        Encoding::Sopk => 1 + usize::from(((w0 >> 23) & 0x1F) == 0x15),
        Encoding::Vop1 | Encoding::Vopc | Encoding::Vop2 => {
            let src0 = w0 & 0x1FF;
            // 0xE9/0xEA = DPP8 (FI 0/1), 0xF9 = SDWA, 0xFA = DPP16: one extra control dword.
            let ext = matches!(src0, 0xE9 | 0xEA | 0xF9 | 0xFA);
            // VOP2 *MADK/*FMAK forms (madmk/madak/fmamk/fmaak f32 & f16) always carry the K
            // dword; a literal src0 shares it (RDNA 2 instructions have one literal at most).
            let madk = encoding_of(w0) == Some(Encoding::Vop2)
                && matches!((w0 >> 25) & 0x3F, 0x20 | 0x21 | 0x2C | 0x2D | 0x37 | 0x38);
            1 + usize::from(src0 == 255 || ext || madk)
        }
        Encoding::Vop3 | Encoding::Vop3p => {
            let w1 = *words.get(offset + 1)?;
            let any_lit =
                (w1 & 0x1FF) == 255 || ((w1 >> 9) & 0x1FF) == 255 || ((w1 >> 18) & 0x1FF) == 255;
            2 + usize::from(any_lit)
        }
        Encoding::Vintrp => 1,
        Encoding::Ds
        | Encoding::Flat
        | Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Smem
        | Encoding::Exp => 2,
        Encoding::Mimg => 2 + ((w0 >> 1) & 3) as usize,
    };
    (offset + n <= words.len()).then_some(n)
}

struct Reader<'a> {
    words: &'a [u32],
    start: usize,
    pos: usize,
}

impl Reader<'_> {
    fn next(&mut self) -> Result<u32, DecodeError> {
        let w = *self
            .words
            .get(self.pos)
            .ok_or(DecodeError::UnexpectedEof { offset: self.pos })?;
        self.pos += 1;
        Ok(w)
    }

    /// Consume the trailing 32-bit literal if any of `codes` selects it.
    fn literal_for(&mut self, codes: &[u16]) -> Result<Option<u32>, DecodeError> {
        if codes.iter().any(|&c| Operand::is_literal_code(c)) {
            self.next().map(Some)
        } else {
            Ok(None)
        }
    }

    fn unsupported(&self, family: &'static str, opcode: u32) -> DecodeError {
        DecodeError::UnsupportedOpcode {
            offset: self.start,
            family,
            opcode,
        }
    }

    fn modifier(&self, detail: &'static str) -> DecodeError {
        DecodeError::UnsupportedModifier {
            offset: self.start,
            detail,
        }
    }

    fn modifier_op(&self, detail: &'static str, opcode: u32) -> DecodeError {
        DecodeError::UnsupportedModifierOp {
            offset: self.start,
            detail,
            opcode,
        }
    }

    fn operand(&self, code: u32, literal: Option<u32>) -> Result<Operand, DecodeError> {
        Operand::from_code(self.start, code as u16, literal)
    }

    /// Scalar offset operand of SMEM/MUBUF: `null` (125) means "no register offset".
    fn soffset(&self, code: u32) -> Result<Option<Operand>, DecodeError> {
        match code {
            125 => Ok(None),
            255 => Err(DecodeError::UnsupportedOperand {
                offset: self.start,
                code: 255,
            }),
            c => self.operand(c, None).map(Some),
        }
    }
}

/// Decode one instruction at `offset`, returning it and its length in dwords.
pub fn decode_inst(words: &[u32], offset: usize) -> Result<(Inst, usize), DecodeError> {
    let mut r = Reader {
        words,
        start: offset,
        pos: offset,
    };
    let w0 = r.next()?;
    let enc = encoding_of(w0).ok_or(DecodeError::UnsupportedEncoding { offset, word: w0 })?;
    let inst = match enc {
        Encoding::Sopp => decode_sopp(&r, w0)?,
        Encoding::Sop1 => decode_sop1(&mut r, w0)?,
        Encoding::Sopc => decode_sopc(&mut r, w0)?,
        Encoding::Sopk => decode_sopk(&mut r, w0)?,
        Encoding::Sop2 => decode_sop2(&mut r, w0)?,
        Encoding::Vop1 => decode_vop1(&mut r, w0)?,
        Encoding::Vopc => decode_vopc(&mut r, w0)?,
        Encoding::Vop2 => decode_vop2(&mut r, w0)?,
        Encoding::Vop3 => decode_vop3(&mut r, w0)?,
        Encoding::Vintrp => decode_vintrp(&r, w0)?,
        Encoding::Ds => decode_ds(&mut r, w0)?,
        Encoding::Flat => decode_flat(&mut r, w0)?,
        Encoding::Mubuf => decode_mubuf(&mut r, w0)?,
        Encoding::Mimg => decode_mimg(&mut r, w0)?,
        Encoding::Smem => decode_smem(&mut r, w0)?,
        Encoding::Exp => decode_exp(&mut r, w0)?,
        Encoding::Vop3p => decode_vop3p(&mut r, w0)?,
        Encoding::Mtbuf => decode_mtbuf(&mut r, w0)?,
    };
    Ok((inst, r.pos - offset))
}

/// Decode a raw RDNA 2 (`gfx1030`) machine-code stream into structured instructions.
/// Decoding stops at the first `s_code_end` (trailing padding emitted after a program), or
/// at an `s_endpgm` that no earlier forward branch jumps past (the same end rule as
/// [`crate::census_program`]: words after the final `s_endpgm` are data or padding).
pub fn decode_program(words: &[u32]) -> Result<Program, DecodeError> {
    let mut instructions = Vec::new();
    let mut i = 0usize;
    let mut furthest_target_dw = 0usize;
    while i < words.len() {
        let (op, len) = decode_inst(words, i)?;
        if op == Inst::CodeEnd {
            break;
        }
        let next = i + len;
        if let Inst::Branch { rel_dwords, .. } = op {
            let target = next as i64 + rel_dwords as i64;
            if target > 0 {
                furthest_target_dw = furthest_target_dw.max(target as usize);
            }
        }
        let last = op == Inst::EndPgm && furthest_target_dw < next;
        instructions.push(DecodedInst {
            pc_bytes: (i * 4) as u32,
            size_bytes: (len * 4) as u32,
            op,
        });
        if last {
            break;
        }
        i = next;
    }
    Ok(Program { instructions })
}

// SOPP_Real_32: simm16[15:0], op[22:16], 0b101111111[31:23]
fn decode_sopp(r: &Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 16) & 0x7F;
    let simm16 = (w0 & 0xFFFF) as i16;
    let branch = |cond| Inst::Branch {
        cond,
        rel_dwords: simm16,
    };
    Ok(match opcode {
        0x00 => Inst::Nop,
        0x01 => Inst::EndPgm,
        0x02 => branch(BranchCond::Always),
        0x04 => branch(BranchCond::Scc0),
        0x05 => branch(BranchCond::Scc1),
        0x06 => branch(BranchCond::VccZ),
        0x07 => branch(BranchCond::VccNz),
        0x08 => branch(BranchCond::ExecZ),
        0x09 => branch(BranchCond::ExecNz),
        0x0A => Inst::Barrier,
        0x0C => Inst::WaitCnt(simm16 as u16),
        0x1F => Inst::CodeEnd,
        _ => match SoppHintOp::from_opcode(opcode) {
            Some(op) => Inst::SoppHint {
                op,
                simm16: simm16 as u16,
            },
            None => return Err(r.unsupported("SOPP", opcode)),
        },
    })
}

// SOP1_Real: ssrc0[7:0], op[15:8], sdst[22:16], 0b101111101[31:23]
fn decode_sop1(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 8) & 0xFF;
    let op = ScalarAlu1Op::from_opcode(opcode).ok_or(r.unsupported("SOP1", opcode))?;
    let (dst_w, src_w) = op.widths();
    let sdst = if dst_w == 0 {
        ScalarDst::Null
    } else {
        ScalarDst::from_code(r.start, ((w0 >> 16) & 0x7F) as u8)?
    };
    let src0 = if src_w == 0 {
        Operand::InlineInt(0)
    } else {
        let code = w0 & 0xFF;
        let lit = r.literal_for(&[code as u16])?;
        r.operand(code, lit)?
    };
    Ok(Inst::Sop1 { op, sdst, src0 })
}

// SOPC_Real: ssrc0[7:0], ssrc1[15:8], op[22:16], 0b101111110[31:23]
fn decode_sopc(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 16) & 0x7F;
    let c1 = (w0 >> 8) & 0xFF;
    let c0 = w0 & 0xFF;
    let lit = r.literal_for(&[c0 as u16, c1 as u16])?;
    let src0 = r.operand(c0, lit)?;
    let src1 = r.operand(c1, lit)?;
    let (cmp, signed) = match opcode {
        0x00 => (CmpOp::Eq, true),
        0x01 => (CmpOp::Ne, true),
        0x02 => (CmpOp::Gt, true),
        0x03 => (CmpOp::Ge, true),
        0x04 => (CmpOp::Lt, true),
        0x05 => (CmpOp::Le, true),
        0x06 => (CmpOp::Eq, false),
        0x07 => (CmpOp::Ne, false),
        0x08 => (CmpOp::Gt, false),
        0x09 => (CmpOp::Ge, false),
        0x0A => (CmpOp::Lt, false),
        0x0B => (CmpOp::Le, false),
        _ => {
            let op = ScalarCmpExtOp::from_opcode(opcode).ok_or(r.unsupported("SOPC", opcode))?;
            return Ok(Inst::SopcExt { op, src0, src1 });
        }
    };
    Ok(Inst::Sopc {
        cmp,
        signed,
        src0,
        src1,
    })
}

// SOPK_Real32: simm16[15:0], sdst[22:16], op[27:23], 0b1011[31:28]
fn decode_sopk(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 23) & 0x1F;
    // SOPK_Real64 s_setreg_imm32_b32: simm16 = hwreg(id, offset, size), then the 32-bit
    // immediate; the sdst field is unused.
    if opcode == 0x15 {
        let imm = r.next()?;
        return Ok(Inst::SetregImm32 {
            simm16: (w0 & 0xFFFF) as u16,
            imm,
        });
    }
    let sdst = ScalarDst::from_code(r.start, ((w0 >> 16) & 0x7F) as u8)?;
    let simm16 = (w0 & 0xFFFF) as i16;
    if opcode == 0x00 {
        return Ok(Inst::SopkMovI32 { sdst, simm16 });
    }
    let op = ScalarKOp::from_opcode(opcode).ok_or(r.unsupported("SOPK", opcode))?;
    Ok(Inst::Sopk { op, sdst, simm16 })
}

// SOP2_Real32: ssrc0[7:0], ssrc1[15:8], sdst[22:16], op[29:23], 0b10[31:30]
fn decode_sop2(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 23) & 0x7F;
    let sdst = ScalarDst::from_code(r.start, ((w0 >> 16) & 0x7F) as u8)?;
    let c1 = (w0 >> 8) & 0xFF;
    let c0 = w0 & 0xFF;
    let lit = r.literal_for(&[c0 as u16, c1 as u16])?;
    let src0 = r.operand(c0, lit)?;
    let src1 = r.operand(c1, lit)?;
    let op = ScalarAlu2Op::from_opcode(opcode).ok_or(r.unsupported("SOP2", opcode))?;
    Ok(Inst::Sop2 {
        op,
        sdst,
        src0,
        src1,
    })
}

// VOP1e: src0[8:0], op[16:9], vdst[24:17], 0b0111111[31:25]
fn decode_vop1(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let vdst = ((w0 >> 17) & 0xFF) as u8;
    let opcode = (w0 >> 9) & 0xFF;
    let c0 = w0 & 0x1FF;
    let op = VectorAlu1Op::from_opcode(opcode);
    match c0 {
        SRC_SDWA => {
            let op = op.ok_or(r.unsupported("VOP1", opcode))?;
            return decode_sdwa(r, SdwaOp::Vop1(op), vdst, None);
        }
        SRC_DPP16 | SRC_DPP8 | SRC_DPP8_FI => {
            let op = op.ok_or(r.unsupported("VOP1", opcode))?;
            return decode_dpp(r, DppOp::Vop1(op), vdst, None, c0);
        }
        _ => {}
    }
    let lit = r.literal_for(&[c0 as u16])?;
    let src0 = r.operand(c0, lit)?;
    let op = op.ok_or(r.unsupported("VOP1", opcode))?;
    Ok(Inst::Vop1 { op, vdst, src0 })
}

/// 9-bit `src0` codes selecting an extended VOP1/VOP2/VOPC form with a control dword.
const SRC_DPP8: u32 = 0xE9;
const SRC_DPP8_FI: u32 = 0xEA;
const SRC_SDWA: u32 = 0xF9;
const SRC_DPP16: u32 = 0xFA;

// VOP_SDWA9Ae / VOP_SDWA9Be control dword (w1):
//   src0[7:0], dst_sel[10:8], dst_unused[12:11], clamp[13], omod[15:14]   (VOP1 / VOP2)
//   src0[7:0], sdst[14:8], sd[15]                                         (VOPC)
//   src0_sel[18:16], src0_sext[19], src0_neg[20], src0_abs[21], s0[23],
//   src1_sel[26:24], src1_sext[27], src1_neg[28], src1_abs[29], s1[31]
// `s0`/`s1` = 1 selects the scalar operand space (SGPR / constant) instead of a VGPR.
fn decode_sdwa(
    r: &mut Reader,
    op: SdwaOp,
    vdst: u8,
    vsrc1: Option<u8>,
) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let src = |r: &Reader, code: u32, scalar: bool, shift: u32| -> Result<SdwaSrc, DecodeError> {
        let operand = if scalar {
            if code == 255 {
                return Err(DecodeError::UnsupportedOperand {
                    offset: r.start,
                    code: 255,
                });
            }
            r.operand(code, None)?
        } else {
            Operand::Vgpr(code as u8)
        };
        Ok(SdwaSrc {
            operand,
            sel: SdwaSel::from_bits(w1 >> shift).ok_or(r.modifier("SDWA reserved select"))?,
            sext: ((w1 >> (shift + 3)) & 1) != 0,
            neg: ((w1 >> (shift + 4)) & 1) != 0,
            abs: ((w1 >> (shift + 5)) & 1) != 0,
        })
    };
    let src0 = src(r, w1 & 0xFF, ((w1 >> 23) & 1) != 0, 16)?;
    let src1 = match vsrc1 {
        Some(code) => Some(src(r, code as u32, ((w1 >> 31) & 1) != 0, 24)?),
        None => None,
    };
    if let SdwaOp::Vopc(cmp) = op {
        let sdst = if cmp.cmpx {
            ScalarDst::ExecLo
        } else if ((w1 >> 15) & 1) != 0 {
            ScalarDst::from_code(r.start, ((w1 >> 8) & 0x7F) as u8)?
        } else {
            ScalarDst::VccLo
        };
        return Ok(Inst::Sdwa(SdwaInst {
            op,
            vdst: 0,
            sdst,
            src0,
            src1,
            dst_sel: SdwaSel::Dword,
            dst_unused: SdwaDstUnused::Pad,
            clamp: false,
            omod: 0,
        }));
    }
    let dst_unused = match (w1 >> 11) & 3 {
        0 => SdwaDstUnused::Pad,
        1 => SdwaDstUnused::Sext,
        2 => SdwaDstUnused::Preserve,
        _ => return Err(r.modifier("SDWA reserved dst_unused")),
    };
    Ok(Inst::Sdwa(SdwaInst {
        op,
        vdst,
        sdst: ScalarDst::Null,
        src0,
        src1,
        dst_sel: SdwaSel::from_bits(w1 >> 8).ok_or(r.modifier("SDWA reserved select"))?,
        dst_unused,
        clamp: ((w1 >> 13) & 1) != 0,
        omod: ((w1 >> 14) & 3) as u8,
    }))
}

// VOP_DPPe (DPP16) control dword: src0[7:0], dpp_ctrl[16:8], fi[18], bound_ctrl[19],
//   src0_neg[20], src0_abs[21], src1_neg[22], src1_abs[23], bank_mask[27:24], row_mask[31:28]
// VOP_DPP8e control dword: src0[7:0], lane_sel[31:8] (8 x 3 bits); FI is the 0xEA src0 code.
fn decode_dpp(
    r: &mut Reader,
    op: DppOp,
    vdst: u8,
    vsrc1: Option<u8>,
    code: u32,
) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let bit = |n: u32| ((w1 >> n) & 1) != 0;
    let dpp16 = code == SRC_DPP16;
    let ctrl = if dpp16 {
        DppCtrl::Dpp16 {
            dpp_ctrl: ((w1 >> 8) & 0x1FF) as u16,
            fi: bit(18),
            bound_ctrl: bit(19),
            bank_mask: ((w1 >> 24) & 0xF) as u8,
            row_mask: ((w1 >> 28) & 0xF) as u8,
        }
    } else {
        DppCtrl::Dpp8 {
            lane_sel: w1 >> 8,
            fi: code == SRC_DPP8_FI,
        }
    };
    Ok(Inst::Dpp(DppInst {
        op,
        vdst,
        vsrc0: (w1 & 0xFF) as u8,
        vsrc1,
        ctrl,
        src0_neg: dpp16 && bit(20),
        src0_abs: dpp16 && bit(21),
        src1_neg: dpp16 && bit(22),
        src1_abs: dpp16 && bit(23),
    }))
}

// VOPCe: src0[8:0], vsrc1[16:9], op[24:17], 0b0111110[31:25]
fn decode_vopc(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 17) & 0xFF;
    let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
    let c0 = w0 & 0x1FF;
    let op = VcmpOp::from_opcode(opcode);
    if c0 == SRC_SDWA {
        let op = op.ok_or(r.unsupported("VOPC", opcode))?;
        return decode_sdwa(r, SdwaOp::Vopc(op), 0, Some(vsrc1));
    }
    if matches!(c0, SRC_DPP16 | SRC_DPP8 | SRC_DPP8_FI) {
        let op = op.ok_or(r.unsupported("VOPC", opcode))?;
        return decode_dpp(r, DppOp::Vopc(op), 0, Some(vsrc1), c0);
    }
    let lit = r.literal_for(&[c0 as u16])?;
    let src0 = r.operand(c0, lit)?;
    let op = op.ok_or(r.unsupported("VOPC", opcode))?;
    Ok(vcmp_inst(
        op,
        ScalarDst::VccLo,
        src0,
        Operand::Vgpr(vsrc1),
        0,
        0,
    ))
}

/// Build the legacy [`Inst::Vopc`] when the compare fits it, [`Inst::Vcmp`] otherwise.
fn vcmp_inst(
    op: VcmpOp,
    dst: ScalarDst,
    src0: Operand,
    src1: Operand,
    abs_mask: u8,
    neg_mask: u8,
) -> Inst {
    match op.legacy() {
        Some((cmp, is_float, signed)) if abs_mask == 0 && neg_mask == 0 => Inst::Vopc {
            cmp,
            is_float,
            signed,
            dst,
            src0,
            src1,
        },
        _ => Inst::Vcmp {
            op,
            // GFX10 `v_cmpx_*` has no mask destination: it ANDs the result into EXEC.
            dst: if op.cmpx { ScalarDst::ExecLo } else { dst },
            src0,
            src1,
            abs_mask,
            neg_mask,
        },
    }
}

// VOP2e: src0[8:0], vsrc1[16:9], vdst[24:17], op[30:25], 0[31]
fn decode_vop2(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 25) & 0x3F;
    let vdst = ((w0 >> 17) & 0xFF) as u8;
    let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
    let c0 = w0 & 0x1FF;
    // VOP2_MADK: the K dword is mandatory; a literal src0 shares it.
    if let Some(op) = Vop2KOp::from_opcode(opcode) {
        if matches!(c0, SRC_SDWA | SRC_DPP16 | SRC_DPP8 | SRC_DPP8_FI) {
            return Err(DecodeError::UnsupportedOperand {
                offset: r.start,
                code: c0 as u16,
            });
        }
        let k = r.next()?;
        return Ok(Inst::Vop2K {
            op,
            vdst,
            src0: r.operand(c0, Some(k))?,
            vsrc1,
            k,
        });
    }
    let carry = VectorCarryOp::from_opcode(0x100 + opcode);
    match c0 {
        SRC_SDWA => {
            let op = match carry {
                Some(c) => SdwaOp::Carry(c),
                None => SdwaOp::Vop2(
                    VectorAlu2Op::from_opcode(opcode).ok_or(r.unsupported("VOP2", opcode))?,
                ),
            };
            return decode_sdwa(r, op, vdst, Some(vsrc1));
        }
        SRC_DPP16 | SRC_DPP8 | SRC_DPP8_FI => {
            let op = match carry {
                Some(c) => DppOp::Carry(c),
                None => DppOp::Vop2(
                    VectorAlu2Op::from_opcode(opcode).ok_or(r.unsupported("VOP2", opcode))?,
                ),
            };
            return decode_dpp(r, op, vdst, Some(vsrc1), c0);
        }
        _ => {}
    }
    let lit = r.literal_for(&[c0 as u16])?;
    let src0 = r.operand(c0, lit)?;
    // VOP2be (v_*_co_ci_u32_e32): implicit VCC carry-in and carry-out.
    if let Some(op) = VectorCarryOp::from_opcode(0x100 + opcode) {
        return Ok(Inst::VopCarry {
            op,
            vdst,
            sdst: ScalarDst::VccLo,
            src0,
            src1: Operand::Vgpr(vsrc1),
            carry_in: Some(Operand::VccLo),
        });
    }
    let op = VectorAlu2Op::from_opcode(opcode).ok_or(r.unsupported("VOP2", opcode))?;
    Ok(Inst::Vop2 {
        op,
        vdst,
        src0,
        vsrc1,
    })
}

// VOP3e_gfx10 / VOP3be_gfx10:
//   w0: vdst[7:0], abs[10:8] | sdst[14:8] (VOP3B), op_sel[14:11], clamp[15], op[25:16], 0x35[31:26]
//   w1: src0[8:0], src1[17:9], src2[26:18], omod[28:27], neg[31:29]
fn decode_vop3(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let opcode = (w0 >> 16) & 0x3FF;
    let omod = ((w1 >> 27) & 0x3) as u8;
    let codes = [w1 & 0x1FF, (w1 >> 9) & 0x1FF, (w1 >> 18) & 0x1FF];

    // `v_nop` in the VOP3 encoding: every field is a don't-care, which console toolchains
    // use to embed metadata (shader hash / size markers). Only the format-level literal
    // rule applies. The canonical all-defaults form stays a plain `Vop3Vop1 { op: Nop }`.
    if opcode == 0x180 {
        let canonical = (w0 & 0xFFFF) == 0
            && (w1 >> 27) == 0
            && codes[1] != 255
            && codes[2] != 255
            && Operand::from_code(r.start, codes[0] as u16, Some(0)).is_ok();
        if !canonical {
            let literal = r.literal_for(&codes.map(|c| c as u16))?;
            return Ok(Inst::Vop3Nop {
                w0_low: (w0 & 0xFFFF) as u16,
                w1,
                literal,
            });
        }
    }

    let inst = decode_vop3_body(r, w0, w1, codes)?;
    if omod == 0 {
        return Ok(inst);
    }
    // Output modifiers scale a float result; they are meaningless on integer ops.
    let inner = match &inst {
        Inst::Vop3OpSel { inst, .. } => inst.as_ref(),
        other => other,
    };
    let float_result = match inner {
        Inst::Vop3 { op, .. } => op.is_f32(),
        Inst::Vop3Vop2 { op, .. } => op.is_f32() && *op != VectorAlu2Op::CvtPkrtzF16F32,
        Inst::Vop3Vop1 { op, .. } => op.has_f32_dst(),
        _ => false,
    };
    if !float_result {
        return Err(r.modifier("VOP3 omod on non-float result"));
    }
    Ok(Inst::Vop3Omod {
        omod,
        inst: Box::new(inst),
    })
}

fn decode_vop3_body(
    r: &mut Reader,
    w0: u32,
    w1: u32,
    codes: [u32; 3],
) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 16) & 0x3FF;
    let clamp = ((w0 >> 15) & 1) != 0;
    let vdst = (w0 & 0xFF) as u8;
    let neg_mask = ((w1 >> 29) & 0x7) as u8;
    let omod = (w1 >> 27) & 0x3;

    // VOP3B: bits [14:8] are the carry-out SGPR, not abs/op_sel.
    if let Some(op) = VectorCarryOp::from_opcode(opcode) {
        if clamp || neg_mask != 0 || omod != 0 {
            return Err(r.modifier("VOP3B carry-op modifiers"));
        }
        let n = if op.has_carry_in() { 3 } else { 2 };
        let lit = r.literal_for(&codes[..n].iter().map(|&c| c as u16).collect::<Vec<_>>())?;
        let sdst = ScalarDst::from_code(r.start, ((w0 >> 8) & 0x7F) as u8)?;
        let src0 = r.operand(codes[0], lit)?;
        let src1 = r.operand(codes[1], lit)?;
        let carry_in = if op.has_carry_in() {
            Some(r.operand(codes[2], lit)?)
        } else {
            None
        };
        return Ok(Inst::VopCarry {
            op,
            vdst,
            sdst,
            src0,
            src1,
            carry_in,
        });
    }

    let op_sel = (w0 >> 11) & 0xF;
    let abs_mask = ((w0 >> 8) & 0x7) as u8;
    if let Some(op) = PermlaneOp::from_opcode(opcode) {
        // op_sel[0] = FI, op_sel[1] = BOUND_CTRL (VOP3OpSel_Real_gfx10 permlane profile).
        if (op_sel & 0xC) != 0 || clamp || abs_mask != 0 || neg_mask != 0 || omod != 0 {
            return Err(r.modifier("v_permlane modifiers"));
        }
        let lit = r.literal_for(&codes.map(|c| c as u16))?;
        return Ok(Inst::Permlane {
            op,
            vdst,
            src0: r.operand(codes[0], lit)?,
            src1: r.operand(codes[1], lit)?,
            src2: r.operand(codes[2], lit)?,
            fi: (op_sel & 1) != 0,
            bound_ctrl: (op_sel & 2) != 0,
        });
    }
    // VOP3 interpolation from packed f16 attributes (VOP3Interpe_gfx10):
    //   w1: attr[5:0], attrchan[7:6], high[8], src0[17:9] (barycentric), src2[26:18]
    if let Some(op) = Vop3InterpOp::from_opcode(opcode) {
        if omod != 0 {
            return Err(r.modifier_op("VOP3 interp omod", opcode));
        }
        let lit = r.literal_for(&[codes[1] as u16, codes[2] as u16])?;
        // `p1ll` has no second operand; the field is kept so the word re-encodes exactly.
        let src2 = r.operand(codes[2], lit)?;
        return Ok(Inst::Vop3Interp {
            op,
            vdst,
            attr: (w1 & 0x3F) as u8,
            attrchan: ((w1 >> 6) & 3) as u8,
            high: ((w1 >> 8) & 1) != 0,
            src: r.operand(codes[1], lit)?,
            src2,
            clamp,
            abs_mask,
            neg_mask,
            op_sel: op_sel as u8,
        });
    }

    let inst = decode_vop3_plain(r, w0, w1, codes)?;
    if op_sel == 0 {
        return Ok(inst);
    }
    use VectorAlu1Op as V1;
    let takes = match &inst {
        Inst::Vop3 { op, .. } => op.takes_op_sel(),
        Inst::Vop3Vop2 { op, .. } => op.is_f16(),
        Inst::Vop3Vop1 { op, .. } => op.is_f16() || matches!(op, V1::CvtF32F16 | V1::CvtF16F32),
        _ => false,
    };
    if !takes {
        return Err(r.modifier_op("VOP3 op_sel", opcode));
    }
    Ok(Inst::Vop3OpSel {
        op_sel: op_sel as u8,
        inst: Box::new(inst),
    })
}

/// VOP3 / VOP3-encoded VOPC / VOP2 / VOP1 bodies (`op_sel` is handled by the caller).
fn decode_vop3_plain(
    r: &mut Reader,
    w0: u32,
    w1: u32,
    codes: [u32; 3],
) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 16) & 0x3FF;
    let clamp = ((w0 >> 15) & 1) != 0;
    let vdst = (w0 & 0xFF) as u8;
    let neg_mask = ((w1 >> 29) & 0x7) as u8;
    let omod = (w1 >> 27) & 0x3;
    let abs_mask = ((w0 >> 8) & 0x7) as u8;
    match opcode {
        0x000..=0x0FF => {
            let lit = r.literal_for(&codes.map(|c| c as u16))?;
            let src0 = r.operand(codes[0], lit)?;
            let src1 = r.operand(codes[1], lit)?;
            r.operand(codes[2], lit)?;
            let op = VcmpOp::from_opcode(opcode).ok_or(DecodeError::UnsupportedOpcode {
                offset: r.start,
                family: "VOPC",
                opcode,
            })?;
            // `clamp` on a compare means "signal on quiet NaN"; abs/neg only exist for
            // float compares, and compares have no output modifier.
            if clamp
                || omod != 0
                || ((abs_mask | neg_mask) & 0x4) != 0
                || ((abs_mask | neg_mask) != 0 && !op.ty.is_float())
            {
                return Err(r.modifier("VOPC-in-VOP3 modifiers"));
            }
            Ok(vcmp_inst(
                op,
                if op.cmpx {
                    ScalarDst::ExecLo
                } else {
                    ScalarDst::from_code(r.start, vdst)?
                },
                src0,
                src1,
                abs_mask,
                neg_mask,
            ))
        }
        0x100..=0x13F => {
            let op =
                VectorAlu2Op::from_opcode(opcode - 0x100).ok_or(r.unsupported("VOP3", opcode))?;
            let is_cnd = op == VectorAlu2Op::CndmaskB32;
            let n = if is_cnd { 3 } else { 2 };
            let lit = r.literal_for(&codes[..n].iter().map(|&c| c as u16).collect::<Vec<_>>())?;
            if ((abs_mask | neg_mask) & 0x4) != 0 {
                return Err(r.modifier("VOP3 modifier on VOP2 src2"));
            }
            if (abs_mask | neg_mask) != 0 && !(op.is_f32() || op.is_f16() || is_cnd) {
                return Err(r.modifier_op("VOP3 abs/neg on integer VOP2 op", opcode));
            }
            // On the unsigned add / sub ops `clamp` saturates (unsigned overflow -> max / 0).
            let int_clamp = matches!(
                op,
                VectorAlu2Op::AddNcU32 | VectorAlu2Op::SubNcU32 | VectorAlu2Op::SubrevNcU32
            );
            if clamp && !(op.is_f32() || op.is_f16() || int_clamp) {
                return Err(r.modifier_op("VOP3 clamp on integer VOP2 op", opcode));
            }
            let src2 = match op {
                VectorAlu2Op::CndmaskB32 => r.operand(codes[2], lit)?,
                op if op.is_accumulate() => Operand::Vgpr(vdst),
                _ => Operand::InlineInt(0),
            };
            Ok(Inst::Vop3Vop2 {
                op,
                vdst,
                src0: r.operand(codes[0], lit)?,
                src1: r.operand(codes[1], lit)?,
                src2,
                clamp,
                abs_mask,
                neg_mask,
            })
        }
        0x180..=0x1FF => {
            let op = VectorAlu1Op::from_opcode(opcode - 0x180)
                .filter(|&op| op != VectorAlu1Op::ReadFirstLaneB32)
                .ok_or(r.unsupported("VOP3", opcode))?;
            let lit = r.literal_for(&[codes[0] as u16])?;
            if ((abs_mask | neg_mask) & !1) != 0 {
                return Err(r.modifier("VOP3 modifier on unused VOP1 source"));
            }
            let (abs, neg) = (abs_mask != 0, neg_mask != 0);
            let f16_src = op.is_f16() || op == VectorAlu1Op::CvtF32F16;
            if (abs || neg) && !(op.has_f32_src() || f16_src) {
                return Err(r.modifier_op("VOP3 abs/neg on non-float VOP1 source", opcode));
            }
            let f16_dst = op.is_f16() || op == VectorAlu1Op::CvtF16F32;
            if clamp && !(op.has_f32_dst() || f16_dst) {
                return Err(r.modifier_op("VOP3 clamp on non-float VOP1 result", opcode));
            }
            Ok(Inst::Vop3Vop1 {
                op,
                vdst,
                src0: r.operand(codes[0], lit)?,
                clamp,
                abs,
                neg,
            })
        }
        _ => {
            let op = VectorAlu3Op::from_opcode(opcode).ok_or(r.unsupported("VOP3", opcode))?;
            let lit = r.literal_for(&codes.map(|c| c as u16))?;
            let float = op.is_f32() || op.is_f16();
            let int_clamp = clamp && op.is_16bit_int();
            if !float && ((clamp && !int_clamp) || abs_mask != 0 || neg_mask != 0) {
                return Err(r.modifier_op("VOP3 modifiers on integer op", opcode));
            }
            Ok(Inst::Vop3 {
                op,
                vdst,
                src0: r.operand(codes[0], lit)?,
                src1: r.operand(codes[1], lit)?,
                src2: r.operand(codes[2], lit)?,
                clamp,
                abs_mask,
                neg_mask,
            })
        }
    }
}

// VINTRPe: vsrc[7:0], attrchan[9:8], attr[15:10], op[17:16], vdst[25:18], 0x32[31:26]
fn decode_vintrp(r: &Reader, w0: u32) -> Result<Inst, DecodeError> {
    let opcode = (w0 >> 16) & 0x3;
    let op = InterpOp::from_opcode(opcode).ok_or(r.unsupported("VINTRP", opcode))?;
    Ok(Inst::Vintrp {
        op,
        vdst: ((w0 >> 18) & 0xFF) as u8,
        vsrc: (w0 & 0xFF) as u8,
        attr: ((w0 >> 10) & 0x3F) as u8,
        attrchan: ((w0 >> 8) & 0x3) as u8,
    })
}

// DS_Real_gfx10: offset0[7:0], offset1[15:8], gds[17], op[25:18], 0x36[31:26]
//   w1: addr[7:0], data0[15:8], data1[23:16], vdst[31:24]
fn decode_ds(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let opcode = (w0 >> 18) & 0xFF;
    // GDS redirects memory ops to the global data share; cross-lane ops (`has_gds = 0` in
    // LLVM: bpermute / swizzle) never touch memory, so the bit is irrelevant for them.
    let gds = ((w0 >> 17) & 1) != 0;
    let offset1 = ((w0 >> 8) & 0xFF) as u8;
    let offset0 = (w0 & 0xFF) as u8;
    let vdst = ((w1 >> 24) & 0xFF) as u8;
    let data1 = ((w1 >> 16) & 0xFF) as u8;
    let data0 = ((w1 >> 8) & 0xFF) as u8;
    let addr = (w1 & 0xFF) as u8;
    if let Some(op) = DsOp::from_opcode(opcode) {
        if gds && op.uses_lds() {
            return Err(r.modifier_op("DS gds", opcode));
        }
        return Ok(Inst::Ds {
            op,
            vdst,
            addr,
            data0,
            offset0,
            offset1,
        });
    }
    let op = Ds2Op::from_opcode(opcode).ok_or(r.unsupported("DS", opcode))?;
    if gds {
        return Err(r.modifier_op("DS gds", opcode));
    }
    Ok(Inst::Ds2 {
        op,
        vdst,
        addr,
        data0,
        data1,
        offset0,
        offset1,
    })
}

// FLAT_Real_gfx10: offset[11:0], dlc[12], lds[13], seg[15:14], glc[16], slc[17], op[24:18]
//   w1: vaddr[7:0], data[15:8], saddr[22:16], nv[23], vdst[31:24]
fn decode_flat(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let seg = (w0 >> 14) & 0x3;
    if seg != 2 {
        return Err(r.unsupported("FLAT_NON_GLOBAL", seg));
    }
    if ((w0 >> 13) & 1) != 0 {
        return Err(r.modifier("GLOBAL lds"));
    }
    let opcode = (w0 >> 18) & 0x7F;
    let raw_off = (w0 & 0xFFF) as i16;
    let offset = if (raw_off & 0x800) != 0 {
        raw_off | !0xFFF
    } else {
        raw_off
    };
    let saddr_raw = ((w1 >> 16) & 0x7F) as u8;
    // In GFX10 GLOBAL, 0x7F (off) and 0x7D (null) both indicate 64-bit VGPR address mode.
    let saddr = (saddr_raw != 0x7F && saddr_raw != 0x7D).then_some(saddr_raw);
    let op = GlobalMemOp::from_opcode(opcode).ok_or(r.unsupported("GLOBAL", opcode))?;
    Ok(Inst::Global {
        op,
        vdst: ((w1 >> 24) & 0xFF) as u8,
        vaddr: (w1 & 0xFF) as u8,
        vdata: ((w1 >> 8) & 0xFF) as u8,
        saddr,
        offset,
    })
}

// MUBUF_Real_gfx10: offset[11:0], offen[12], idxen[13], glc[14], dlc[15], lds[16],
//   op[24:18] + op[7] at [25], 0x38[31:26]
//   w1: vaddr[7:0], vdata[15:8], srsrc[20:16] (>>2), slc[22], tfe[23], soffset[31:24]
fn decode_mubuf(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let opcode = ((w0 >> 18) & 0x7F) | (((w0 >> 25) & 1) << 7);
    if ((w0 >> 16) & 1) != 0 {
        return Err(r.modifier("MUBUF lds"));
    }
    if let Some(op) = MubufAtomicOp::from_opcode(opcode) {
        if ((w1 >> 23) & 1) != 0 {
            return Err(r.modifier_op("MUBUF atomic tfe", opcode));
        }
        return Ok(Inst::MubufAtomic {
            op,
            vdata: ((w1 >> 8) & 0xFF) as u8,
            vaddr: (w1 & 0xFF) as u8,
            srsrc: (((w1 >> 16) & 0x1F) * 4) as u8,
            soffset: r.soffset((w1 >> 24) & 0xFF)?,
            offset: (w0 & 0xFFF) as u16,
            offen: ((w0 >> 12) & 1) != 0,
            idxen: ((w0 >> 13) & 1) != 0,
            glc: ((w0 >> 14) & 1) != 0,
            slc: ((w1 >> 22) & 1) != 0,
            dlc: ((w0 >> 15) & 1) != 0,
        });
    }
    let op = MubufOp::from_opcode(opcode).ok_or(r.unsupported("MUBUF", opcode))?;
    Ok(Inst::Mubuf {
        op,
        vdata: ((w1 >> 8) & 0xFF) as u8,
        vaddr: (w1 & 0xFF) as u8,
        srsrc: (((w1 >> 16) & 0x1F) * 4) as u8,
        soffset: r.soffset((w1 >> 24) & 0xFF)?,
        offset: (w0 & 0xFFF) as u16,
        offen: ((w0 >> 12) & 1) != 0,
        idxen: ((w0 >> 13) & 1) != 0,
        glc: ((w0 >> 14) & 1) != 0,
        slc: ((w1 >> 22) & 1) != 0,
        dlc: ((w0 >> 15) & 1) != 0,
        tfe: ((w1 >> 23) & 1) != 0,
    })
}

// MIMGe_gfx10: op[7] at [0], nsa[2:1], dim[5:3], dlc[7], dmask[11:8], unorm[12], glc[13],
//   r128[15], tfe[16], lwe[17], op[6:0] at [24:18], slc[25], 0x3c[31:26]
//   w1: vaddr0[7:0], vdata[15:8], srsrc[20:16] (>>2), ssamp[25:21] (>>2), a16[30], d16[31]
//   followed by `nsa` dwords of packed 8-bit address VGPRs.
fn decode_mimg(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let opcode = ((w0 & 1) << 7) | ((w0 >> 18) & 0x7F);
    let nsa_dwords = ((w0 >> 1) & 3) as u8;
    let mut vaddr = [0u8; 13];
    vaddr[0] = (w1 & 0xFF) as u8;
    for d in 0..nsa_dwords as usize {
        let w = r.next()?;
        for b in 0..4 {
            vaddr[1 + d * 4 + b] = ((w >> (8 * b)) & 0xFF) as u8;
        }
    }
    let a16 = ((w1 >> 30) & 1) != 0;
    let srsrc_field = ((w1 >> 16) & 0x1F) as u8;
    let op = MimgOp::from_opcode(opcode).ok_or(r.unsupported("MIMG", opcode))?;
    if op == MimgOp::Bvh64IntersectRay && nsa_dwords == 0 && !a16 {
        return Ok(Inst::ImageBvh64IntersectRay {
            vdst: ((w1 >> 8) & 0xFF) as u8,
            vaddr: vaddr[0],
            srsrc: srsrc_field,
        });
    }
    Ok(Inst::Mimg(MimgInst {
        op,
        vdata: ((w1 >> 8) & 0xFF) as u8,
        vaddr,
        nsa_dwords,
        srsrc: srsrc_field * 4,
        ssamp: (((w1 >> 21) & 0x1F) * 4) as u8,
        dmask: ((w0 >> 8) & 0xF) as u8,
        dim: MimgDim::from_bits(w0 >> 3),
        unrm: ((w0 >> 12) & 1) != 0,
        glc: ((w0 >> 13) & 1) != 0,
        slc: ((w0 >> 25) & 1) != 0,
        dlc: ((w0 >> 7) & 1) != 0,
        r128: ((w0 >> 15) & 1) != 0,
        tfe: ((w0 >> 16) & 1) != 0,
        lwe: ((w0 >> 17) & 1) != 0,
        a16,
        d16: ((w1 >> 31) & 1) != 0,
    }))
}

// SMEM_Real_gfx10: sbase[5:0] (>>1), sdst[12:6], dlc[14], glc[16], op[25:18], 0x3d[31:26]
//   w1: offset[20:0] (signed), soffset[31:25] (null = immediate-only)
fn decode_smem(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let opcode = (w0 >> 18) & 0xFF;
    let op = SmemOp::from_opcode(opcode).ok_or(r.unsupported("SMEM", opcode))?;
    let raw = (w1 & 0x1F_FFFF) as i32;
    Ok(Inst::Smem {
        op,
        sdst: ScalarDst::from_code(r.start, ((w0 >> 6) & 0x7F) as u8)?,
        sbase: ((w0 & 0x3F) << 1) as u8,
        soffset: r.soffset((w1 >> 25) & 0x7F)?,
        offset: (raw << 11) >> 11,
        glc: ((w0 >> 16) & 1) != 0,
        dlc: ((w0 >> 14) & 1) != 0,
    })
}

// EXPe_ComprVM: en[3:0], tgt[9:4], compr[10], done[11], vm[12], 0x3e[31:26]
//   w1: vsrc0[7:0], vsrc1[15:8], vsrc2[23:16], vsrc3[31:24]
fn decode_exp(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    Ok(Inst::Exp {
        target: ExpTarget::from_code(r.start, ((w0 >> 4) & 0x3F) as u8)?,
        en: (w0 & 0xF) as u8,
        vsrc: w1.to_le_bytes(),
        compr: ((w0 >> 10) & 1) != 0,
        done: ((w0 >> 11) & 1) != 0,
        vm: ((w0 >> 12) & 1) != 0,
    })
}

// VOP3Pe_gfx10:
//   w0: vdst[7:0], neg_hi[10:8], op_sel[13:11], op_sel_hi(2)[14], clamp[15], op[22:16],
//       0x198[31:23]
//   w1: src0[8:0], src1[17:9], src2[26:18], op_sel_hi(0)[27], op_sel_hi(1)[28], neg[31:29]
fn decode_vop3p(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    if ((w0 >> 23) & 0x7) != 0 {
        return Err(DecodeError::UnsupportedEncoding {
            offset: r.start,
            word: w0,
        });
    }
    let opcode = (w0 >> 16) & 0x7F;
    let codes = [w1 & 0x1FF, (w1 >> 9) & 0x1FF, (w1 >> 18) & 0x1FF];
    let lit = r.literal_for(&codes.map(|c| c as u16))?;
    let op = Vop3pOp::from_opcode(opcode).ok_or(r.unsupported("VOP3P", opcode))?;
    let src2 = if op.src_count() == 3 {
        r.operand(codes[2], lit)?
    } else {
        Operand::InlineInt(0)
    };
    Ok(Inst::Vop3p {
        op,
        vdst: (w0 & 0xFF) as u8,
        src0: r.operand(codes[0], lit)?,
        src1: r.operand(codes[1], lit)?,
        src2,
        clamp: ((w0 >> 15) & 1) != 0,
        op_sel: ((w0 >> 11) & 0x7) as u8,
        op_sel_hi: (((w1 >> 27) & 0x3) | (((w0 >> 14) & 1) << 2)) as u8,
        neg_lo: ((w1 >> 29) & 0x7) as u8,
        neg_hi: ((w0 >> 8) & 0x7) as u8,
    })
}

// MTBUF_Real_gfx10: offset[11:0], offen[12], idxen[13], glc[14], dlc[15], op[2:0] at [18:16],
//   format[25:19], 0x3a[31:26]
//   w1: vaddr[7:0], vdata[15:8], srsrc[20:16] (>>2), op[3] at [21], slc[22], tfe[23],
//       soffset[31:24]
fn decode_mtbuf(r: &mut Reader, w0: u32) -> Result<Inst, DecodeError> {
    let w1 = r.next()?;
    let opcode = ((w0 >> 16) & 0x7) | (((w1 >> 21) & 1) << 3);
    let op = MtbufOp::from_opcode(opcode).ok_or(r.unsupported("MTBUF", opcode))?;
    Ok(Inst::Mtbuf {
        op,
        vdata: ((w1 >> 8) & 0xFF) as u8,
        vaddr: (w1 & 0xFF) as u8,
        srsrc: (((w1 >> 16) & 0x1F) * 4) as u8,
        soffset: r.soffset((w1 >> 24) & 0xFF)?,
        offset: (w0 & 0xFFF) as u16,
        format: ((w0 >> 19) & 0x7F) as u8,
        offen: ((w0 >> 12) & 1) != 0,
        idxen: ((w0 >> 13) & 1) != 0,
        glc: ((w0 >> 14) & 1) != 0,
        slc: ((w1 >> 22) & 1) != 0,
        dlc: ((w0 >> 15) & 1) != 0,
        tfe: ((w1 >> 23) & 1) != 0,
    })
}
