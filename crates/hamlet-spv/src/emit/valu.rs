//! Milestone 4 scalar / vector ALU lowering: the opcodes, operand forms and modifiers real
//! title shaders use beyond the Milestone 2 kernel set (`v_fmamk/fmaak`, VOP3 `omod`,
//! VOP3P `v_fma_mix*`, SDWA, DPP, general vector compares, `s_wqm`, bit tests, ...).
//!
//! Every instruction that was added to the decoder for Milestone 4 is routed through
//! [`SpvBuilder::emit_inst_ext`]; anything without a lowering returns
//! `EmitError::UnimplementedInstruction` instead of reaching the legacy helpers.

use super::*;
use hamlet_rdna::{
    DppCtrl, DppInst, DppOp, ScalarCmpExtOp, SdwaDstUnused, SdwaInst, SdwaOp, SdwaSel, SdwaSrc,
    VcmpOp, VcmpPred, VcmpType, Vop3pOp,
};

fn legacy_sop1(op: ScalarAlu1Op) -> bool {
    use ScalarAlu1Op::*;
    matches!(
        op,
        MovB32
            | MovB64
            | NotB64
            | Bcnt1I32B64
            | AndSaveExecB64
            | OrSaveExecB64
            | NotB32
            | CmovB32
            | CmovB64
            | Bcnt1I32B32
            | Ff1I32B32
            | Ff1I32B64
            | FlbitI32B32
            | BrevB32
            | SextI32I16
            | AbsI32
            | AndN2SaveExecB64
            | XorSaveExecB64
            | GetPcB64
            | SetPcB64
            | SwapPcB64
    )
}

fn legacy_sop2(op: ScalarAlu2Op) -> bool {
    use ScalarAlu2Op::*;
    !matches!(
        op,
        NandB32
            | NorB32
            | XnorB32
            | BfmB64
            | BfeU64
            | BfeI64
            | AbsdiffI32
            | Lshl1AddU32
            | Lshl2AddU32
            | Lshl3AddU32
            | Lshl4AddU32
            | PackLlB32B16
            | PackLhB32B16
            | PackHhB32B16
    )
}

fn legacy_vop1(op: VectorAlu1Op) -> bool {
    use VectorAlu1Op::*;
    matches!(
        op,
        MovB32
            | CvtF32I32
            | CvtF32U32
            | CvtU32F32
            | CvtI32F32
            | RcpF32
            | SqrtF32
            | ReadFirstLaneB32
            | Nop
            | NotB32
            | BfrevB32
            | FfbhU32
            | FfblB32
            | FractF32
            | FloorF32
            | CeilF32
            | TruncF32
            | RndneF32
            | ExpF32
            | LogF32
            | RsqF32
            | SinF32
            | CosF32
            | CvtF32F16
            | CvtF16F32
            | CvtF32Ubyte0
            | CvtF32Ubyte1
            | CvtF32Ubyte2
            | CvtF32Ubyte3
    )
}

fn legacy_vop2(op: VectorAlu2Op) -> bool {
    use VectorAlu2Op::*;
    !matches!(
        op,
        MacLegacyF32
            | MacF32
            | MulHiI32I24
            | MulHiU32U24
            | XnorB32
            | CvtPkrtzF16F32
            | AddF16
            | SubF16
            | SubrevF16
            | MulF16
            | FmacF16
            | MaxF16
            | MinF16
            | LdexpF16
            | PkFmacF16
    )
}

fn legacy_vop3(op: VectorAlu3Op) -> bool {
    use VectorAlu3Op::*;
    matches!(
        op,
        FmaF32
            | Med3F32
            | MulLoU32
            | LshlAddU32
            | MbcntLoU32B32
            | MbcntHiU32B32
            | ReadLaneB32
            | BfeU32
            | BfeI32
            | BfiB32
            | AlignbitB32
            | AlignbyteB32
            | MulHiU32
            | MulHiI32
            | Add3U32
            | LshlOrB32
            | AndOrB32
            | Or3B32
            | PermB32
    )
}

impl SpvBuilder {
    /// Lower `inst_ref` if it is a Milestone 4 form. Returns `Ok(false)` when the
    /// instruction belongs to the legacy lowering in `emit_inst`.
    pub(super) fn emit_inst_ext(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
    ) -> Result<bool, EmitError> {
        match *inst_ref {
            Inst::Sop1 { op, sdst, src0 } if !legacy_sop1(op) => {
                self.emit_sop1_m4(pc_bytes, inst_ref, op, sdst, src0)?
            }
            Inst::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } if !legacy_sop2(op) => self.emit_sop2_m4(pc_bytes, inst_ref, op, sdst, src0, src1)?,
            Inst::Sopk { op, sdst, simm16 } if op.cmpk().is_some() => {
                if !self.skip_dead_scc {
                    let (cmp, signed) = op.cmpk().expect("checked by the guard");
                    let a = self.read_sdst_u32(sdst);
                    let imm = if signed {
                        simm16 as i32 as u32
                    } else {
                        simm16 as u16 as u32
                    };
                    let b = self.const_u32(imm);
                    let r = self.op2(cmp_int_opcode(cmp, signed), self.ty_bool, a, b);
                    self.set_scc_from_bool(r);
                }
            }
            Inst::SopcExt { op, src0, src1 } => {
                if !self.skip_dead_scc {
                    self.emit_sopc_ext(op, src0, src1);
                }
            }
            Inst::Vop1 { op, vdst, src0 } if !legacy_vop1(op) => {
                self.emit_vop1_m4(pc_bytes, inst_ref, op, vdst, src0, false, false, false, 0)?
            }
            Inst::Vop3Vop1 {
                op,
                vdst,
                src0,
                clamp,
                abs,
                neg,
            } if !legacy_vop1(op) => {
                self.emit_vop1_m4(pc_bytes, inst_ref, op, vdst, src0, clamp, abs, neg, 0)?
            }
            Inst::Vop2 {
                op,
                vdst,
                src0,
                vsrc1,
            } if !legacy_vop2(op) => {
                if op == VectorAlu2Op::MacF32 {
                    let fa = self.read_operand_f32(src0);
                    let fb = self.read_vgpr_f32(vsrc1);
                    let fd = self.read_vgpr_f32(vdst);
                    let p = self.op2(OP_F_MUL, self.ty_f32, fa, fb);
                    let fr = self.op2(OP_F_ADD, self.ty_f32, p, fd);
                    self.emit_fp_verify(fr, pc_bytes);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else {
                    let a = self.read_operand_u32(src0);
                    let b = self.read_vgpr(vsrc1);
                    let r = self.valu2_m4(pc_bytes, inst_ref, op, a, b, vdst)?;
                    self.write_vgpr_masked(vdst, r);
                }
            }
            Inst::Vop3Vop2 {
                op,
                vdst,
                src0,
                src1,
                clamp,
                abs_mask,
                neg_mask,
                ..
            } if !legacy_vop2(op) => {
                if op == VectorAlu2Op::MacF32 {
                    let fa = self.f32_src(src0, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let fb = self.f32_src(src1, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let fd = self.read_vgpr_f32(vdst);
                    let p = self.op2(OP_F_MUL, self.ty_f32, fa, fb);
                    let fr = self.op2(OP_F_ADD, self.ty_f32, p, fd);
                    self.emit_fp_verify(fr, pc_bytes);
                    let fr = self.finish_f32(fr, 0, clamp);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else {
                    let raw_a = self.read_operand_u32(src0);
                    let a = self.apply_bit_mods(raw_a, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let raw_b = self.read_operand_u32(src1);
                    let b = self.apply_bit_mods(raw_b, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let r = self.valu2_m4(pc_bytes, inst_ref, op, a, b, vdst)?;
                    let r = if clamp { self.clamp_f32_bits(r) } else { r };
                    self.write_vgpr_masked(vdst, r);
                }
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
            } if !legacy_vop3(op) => self.emit_vop3_m4(
                pc_bytes, inst_ref, op, vdst, src0, src1, src2, clamp, abs_mask, neg_mask, 0,
            )?,
            Inst::Vop2K {
                op,
                vdst,
                src0,
                vsrc1,
                k,
            } => {
                if op.is_f16() {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                let fa = self.read_operand_f32(src0);
                let fb = self.read_vgpr_f32(vsrc1);
                let fk = self.const_f32_bits(k);
                // *mk: src0 * K + src1; *ak: src0 * src1 + K
                let (m, addend) = if op.k_is_multiplier() {
                    (fk, fb)
                } else {
                    (fb, fk)
                };
                let fr = if op.is_fused() {
                    self.glsl(self.ty_f32, GLSL_FMA, &[fa, m, addend])
                } else {
                    let p = self.op2(OP_F_MUL, self.ty_f32, fa, m);
                    self.op2(OP_F_ADD, self.ty_f32, p, addend)
                };
                self.emit_fp_verify(fr, pc_bytes);
                self.write_vgpr_f32_masked(vdst, fr);
            }
            Inst::Vcmp {
                op,
                dst,
                src0,
                src1,
                abs_mask,
                neg_mask,
            } => self.emit_vcmp(pc_bytes, inst_ref, op, dst, src0, src1, abs_mask, neg_mask)?,
            Inst::Vop3Omod { omod, ref inst } => {
                self.emit_vop3_omod(pc_bytes, inst_ref, omod, inst)?
            }
            Inst::Sdwa(ref i) => self.emit_sdwa(pc_bytes, inst_ref, i)?,
            Inst::Dpp(ref i) => self.emit_dpp(pc_bytes, inst_ref, i)?,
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
            } => self.emit_vop3p(
                pc_bytes,
                inst_ref,
                op,
                vdst,
                [src0, src1, src2],
                clamp,
                [op_sel, op_sel_hi, neg_lo, neg_hi],
            )?,
            Inst::Vintrp {
                op,
                vdst,
                vsrc,
                attr,
                attrchan,
            } => self.emit_vintrp(pc_bytes, inst_ref, op, vdst, vsrc, attr, attrchan)?,
            Inst::Exp {
                target,
                en,
                vsrc,
                compr,
                vm,
                ..
            } => self.emit_exp(pc_bytes, inst_ref, target, en, vsrc, compr, vm)?,
            Inst::Mubuf { .. } | Inst::Mtbuf { .. } => self.emit_buffer_op(pc_bytes, inst_ref)?,
            Inst::Mimg(ref m) => self.emit_mimg(pc_bytes, inst_ref, m)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ------------------------------------------------------------------------------------
    // Scalar ALU
    // ------------------------------------------------------------------------------------

    /// Whole-quad mode of a 64-bit lane mask: every quad with a live lane becomes 0xF.
    fn wqm64(&mut self, mask: u32) -> u32 {
        if self.single_lane {
            // R7: with helpers off in EXEC, WQM re-enables a lane whose quad has a live lane.
            // Otherwise a one-lane wave has no helper lanes.
            return if self.quad_mode { self.quad_any_bit0(mask) } else { mask };
        }
        let mut any = mask;
        for k in 1..4u64 {
            let c = self.const_u64(k);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, mask, c);
            any = self.op2(OP_BITWISE_OR, self.ty_u64, any, sh);
        }
        let ones = self.const_u64(0x1111_1111_1111_1111);
        let quads = self.op2(OP_BITWISE_AND, self.ty_u64, any, ones);
        let c15 = self.const_u64(15);
        self.op2(OP_I_MUL, self.ty_u64, quads, c15)
    }

    /// Whole-quad mode of a 32-bit lane mask half: every 4-bit quad with a live lane becomes 0xF.
    fn wqm32(&mut self, mask: u32) -> u32 {
        let mut any = mask;
        for k in 1..4u32 {
            let c = self.const_u32(k);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, mask, c);
            any = self.op2(OP_BITWISE_OR, self.ty_u32, any, sh);
        }
        let ones = self.const_u32(0x1111_1111);
        let quads = self.op2(OP_BITWISE_AND, self.ty_u32, any, ones);
        let c15 = self.const_u32(15);
        self.op2(OP_I_MUL, self.ty_u32, quads, c15)
    }

    fn emit_sop1_m4(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: ScalarAlu1Op,
        sdst: ScalarDst,
        src0: Operand,
    ) -> Result<(), EmitError> {
        use ScalarAlu1Op::*;
        match op {
            WqmB64 | WqmB32 => {
                if op == WqmB64 && self.split_u32_masks() && !self.wave32 && !self.single_lane {
                    let (lo, hi) = self.read_scalar64_pair(src0);
                    let r_lo = self.wqm32(lo);
                    let r_hi = self.wqm32(hi);
                    self.write_scalar64_pair(sdst, r_lo, r_hi);
                    self.set_scc_nonzero_pair(r_lo, r_hi);
                } else if op == WqmB32 && self.split_u32_masks() && !self.single_lane {
                    let lo = self.read_operand_u32(src0);
                    let r32 = self.wqm32(lo);
                    self.write_sdst_u32(sdst, r32);
                    if !self.skip_dead_scc {
                        let nz = self.u32_nonzero(r32);
                        self.set_scc_from_bool(nz);
                    }
                } else {
                    let r = if op == WqmB64 {
                        let m = self.read_operand_u64(src0);
                        let r = self.wqm64(m);
                        self.write_sdst_u64(sdst, r);
                        r
                    } else {
                        let lo = self.read_operand_u32(src0);
                        let m = self.zext64(lo);
                        let r = self.wqm64(m);
                        let r32 = self.u64_lo(r);
                        self.write_sdst_u32(sdst, r32);
                        self.zext64(r32)
                    };
                    self.set_scc_nonzero_u64(r);
                }
            }
            BrevB64 => {
                if self.split_u32_masks() && !self.wave32 {
                    let (lo, hi) = self.read_scalar64_pair(src0);
                    let rlo = self.op1(OP_BIT_REVERSE, self.ty_u32, hi);
                    let rhi = self.op1(OP_BIT_REVERSE, self.ty_u32, lo);
                    self.write_scalar64_pair(sdst, rlo, rhi);
                } else {
                    let v = self.read_operand_u64(src0);
                    let lo = self.u64_lo(v);
                    let hi = self.u64_hi(v);
                    let rlo = self.op1(OP_BIT_REVERSE, self.ty_u32, hi);
                    let rhi = self.op1(OP_BIT_REVERSE, self.ty_u32, lo);
                    let r = self.pack_u64(rlo, rhi);
                    self.write_sdst_u64(sdst, r);
                }
            }
            Bcnt0I32B32 => {
                let a = self.read_operand_u32(src0);
                let na = self.op1(OP_NOT, self.ty_u32, a);
                let r = self.op1(OP_BIT_COUNT, self.ty_u32, na);
                self.write_sdst_u32(sdst, r);
                if !self.skip_dead_scc {
                    let nz = self.u32_nonzero(r);
                    self.set_scc_from_bool(nz);
                }
            }
            Ff0I32B32 => {
                let a = self.read_operand_u32(src0);
                let na = self.op1(OP_NOT, self.ty_u32, a);
                let r = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[na]);
                self.write_sdst_u32(sdst, r);
            }
            SextI32I8 => {
                let a = self.read_operand_u32(src0);
                let c24 = self.const_u32(24);
                let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, a, c24);
                let r = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c24);
                self.write_sdst_u32(sdst, r);
            }
            Bitset0B32 | Bitset1B32 => {
                let a = self.read_operand_u32(src0);
                let idx = self.u32_and_const(a, 31);
                let c1 = self.const_u32(1);
                let bit = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, idx);
                let old = self.read_sdst_u32(sdst);
                let r = if op == Bitset1B32 {
                    self.op2(OP_BITWISE_OR, self.ty_u32, old, bit)
                } else {
                    let inv = self.op1(OP_NOT, self.ty_u32, bit);
                    self.op2(OP_BITWISE_AND, self.ty_u32, old, inv)
                };
                self.write_sdst_u32(sdst, r);
            }
            BitreplicateB64B32 => {
                // Bit i of S0 -> bits 2i and 2i + 1 of D (SCC unchanged).
                let s = self.read_operand_u32(src0);
                let mut x = self.zext64(s);
                for (sh, mask) in [
                    (16u64, 0x0000_FFFF_0000_FFFFu64),
                    (8, 0x00FF_00FF_00FF_00FF),
                    (4, 0x0F0F_0F0F_0F0F_0F0F),
                    (2, 0x3333_3333_3333_3333),
                    (1, 0x5555_5555_5555_5555),
                ] {
                    let c = self.const_u64(sh);
                    let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, x, c);
                    let or = self.op2(OP_BITWISE_OR, self.ty_u64, x, up);
                    let m = self.const_u64(mask);
                    x = self.op2(OP_BITWISE_AND, self.ty_u64, or, m);
                }
                let c1 = self.const_u64(1);
                let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, x, c1);
                let r = self.op2(OP_BITWISE_OR, self.ty_u64, x, up);
                self.write_sdst_u64(sdst, r);
            }
            FlbitI32B64 => {
                // Leading zeros of the 64-bit source; -1 for zero.
                let (lo, hi) = if self.split_u32_masks() && !self.wave32 {
                    self.read_scalar64_pair(src0)
                } else {
                    let v = self.read_operand_u64(src0);
                    (self.u64_lo(v), self.u64_hi(v))
                };
                let msb_hi = self.glsl(self.ty_u32, GLSL_FIND_UMSB, &[hi]);
                let msb_lo = self.glsl(self.ty_u32, GLSL_FIND_UMSB, &[lo]);
                let c31 = self.const_u32(31);
                let c63 = self.const_u32(63);
                let n_hi = self.op2(OP_I_SUB, self.ty_u32, c31, msb_hi);
                let n_lo = self.op2(OP_I_SUB, self.ty_u32, c63, msb_lo);
                let c0 = self.const_u32(0);
                let hi_set = self.op2(OP_I_NOT_EQUAL, self.ty_bool, hi, c0);
                let lo_set = self.op2(OP_I_NOT_EQUAL, self.ty_bool, lo, c0);
                let neg1 = self.const_u32(u32::MAX);
                let t = self.select(self.ty_u32, lo_set, n_lo, neg1);
                let r = self.select(self.ty_u32, hi_set, n_hi, t);
                self.write_sdst_u32(sdst, r);
            }
            _ if op.is_saveexec() => {
                // saveexec: D = EXEC; EXEC = f(S0, EXEC).  wrexec: EXEC = D = f(S0, EXEC).
                let b32 = op.is_exec_b32();
                if self.u32_masks() {
                    let old = self.load_exec_u32();
                    let src = self.read_operand_u32(src0);
                    let not32 = |b: &mut Self, x: u32| b.op1(OP_NOT, b.ty_u32, x);
                    let new = match op {
                        AndSaveExecB32 => self.op2(OP_BITWISE_AND, self.ty_u32, src, old),
                        OrSaveExecB32 => self.op2(OP_BITWISE_OR, self.ty_u32, src, old),
                        XorSaveExecB32 => self.op2(OP_BITWISE_XOR, self.ty_u32, src, old),
                        AndN2SaveExecB32 | AndN2WrExecB64 | AndN2WrExecB32 => {
                            let n = not32(self, old);
                            self.op2(OP_BITWISE_AND, self.ty_u32, src, n)
                        }
                        OrN2SaveExecB64 | OrN2SaveExecB32 => {
                            let n = not32(self, old);
                            self.op2(OP_BITWISE_OR, self.ty_u32, src, n)
                        }
                        NandSaveExecB64 | NandSaveExecB32 => {
                            let t = self.op2(OP_BITWISE_AND, self.ty_u32, src, old);
                            not32(self, t)
                        }
                        NorSaveExecB64 | NorSaveExecB32 => {
                            let t = self.op2(OP_BITWISE_OR, self.ty_u32, src, old);
                            not32(self, t)
                        }
                        XnorSaveExecB64 | XnorSaveExecB32 => {
                            let t = self.op2(OP_BITWISE_XOR, self.ty_u32, src, old);
                            not32(self, t)
                        }
                        AndN1SaveExecB64 | AndN1SaveExecB32 | AndN1WrExecB64 | AndN1WrExecB32 => {
                            let n = not32(self, src);
                            self.op2(OP_BITWISE_AND, self.ty_u32, n, old)
                        }
                        OrN1SaveExecB64 | OrN1SaveExecB32 => {
                            let n = not32(self, src);
                            self.op2(OP_BITWISE_OR, self.ty_u32, n, old)
                        }
                        _ => return Err(unimplemented(pc_bytes, inst_ref)),
                    };
                    let saved = if op.is_wrexec() { new } else { old };
                    if b32 {
                        self.write_sdst_u32(sdst, saved);
                    } else {
                        match sdst {
                            ScalarDst::Sgpr(s) => {
                                let c0 = self.const_u32(0);
                                self.write_sgpr(s, saved);
                                self.write_sgpr(s + 1, c0);
                            }
                            ScalarDst::VccLo => {
                                let c0 = self.const_u32(0);
                                self.store_var(self.var_vcc, saved);
                                self.store_var(self.var_vcc_hi, c0);
                            }
                            _ => self.write_sdst_u32(sdst, saved),
                        }
                    }
                    self.set_exec_u32(new);
                    if !self.skip_dead_scc {
                        let nz = self.u32_nonzero(new);
                        self.set_scc_from_bool(nz);
                    }
                    return Ok(());
                }
                if self.split_u32_masks() && !self.wave32 {
                    let not32 = |b: &mut Self, x: u32| b.op1(OP_NOT, b.ty_u32, x);
                    let apply32 = |b: &mut Self, src: u32, old: u32| -> Result<u32, EmitError> {
                        Ok(match op {
                            AndSaveExecB32 => b.op2(OP_BITWISE_AND, b.ty_u32, src, old),
                            OrSaveExecB32 => b.op2(OP_BITWISE_OR, b.ty_u32, src, old),
                            XorSaveExecB32 => b.op2(OP_BITWISE_XOR, b.ty_u32, src, old),
                            AndN2SaveExecB32 | AndN2WrExecB64 | AndN2WrExecB32 => {
                                let n = not32(b, old);
                                b.op2(OP_BITWISE_AND, b.ty_u32, src, n)
                            }
                            OrN2SaveExecB64 | OrN2SaveExecB32 => {
                                let n = not32(b, old);
                                b.op2(OP_BITWISE_OR, b.ty_u32, src, n)
                            }
                            NandSaveExecB64 | NandSaveExecB32 => {
                                let t = b.op2(OP_BITWISE_AND, b.ty_u32, src, old);
                                not32(b, t)
                            }
                            NorSaveExecB64 | NorSaveExecB32 => {
                                let t = b.op2(OP_BITWISE_OR, b.ty_u32, src, old);
                                not32(b, t)
                            }
                            XnorSaveExecB64 | XnorSaveExecB32 => {
                                let t = b.op2(OP_BITWISE_XOR, b.ty_u32, src, old);
                                not32(b, t)
                            }
                            AndN1SaveExecB64 | AndN1SaveExecB32 | AndN1WrExecB64 | AndN1WrExecB32 => {
                                let n = not32(b, src);
                                b.op2(OP_BITWISE_AND, b.ty_u32, n, old)
                            }
                            OrN1SaveExecB64 | OrN1SaveExecB32 => {
                                let n = not32(b, src);
                                b.op2(OP_BITWISE_OR, b.ty_u32, n, old)
                            }
                            _ => return Err(unimplemented(pc_bytes, inst_ref)),
                        })
                    };
                    if b32 {
                        let old = self.load_exec_u32();
                        let src = self.read_operand_u32(src0);
                        let new_lo = apply32(self, src, old)?;
                        let saved = if op.is_wrexec() { new_lo } else { old };
                        self.write_sdst_u32(sdst, saved);
                        self.set_exec_u32(new_lo);
                        if !self.skip_dead_scc {
                            let nz = self.u32_nonzero(new_lo);
                            self.set_scc_from_bool(nz);
                        }
                    } else {
                        let (old_lo, old_hi) = self.load_exec_pair();
                        let (src_lo, src_hi) = self.read_scalar64_pair(src0);
                        let new_lo = apply32(self, src_lo, old_lo)?;
                        let new_hi = apply32(self, src_hi, old_hi)?;
                        let (saved_lo, saved_hi) = if op.is_wrexec() {
                            (new_lo, new_hi)
                        } else {
                            (old_lo, old_hi)
                        };
                        self.write_scalar64_pair(sdst, saved_lo, saved_hi);
                        self.set_exec_pair(new_lo, new_hi);
                        self.set_scc_nonzero_pair(new_lo, new_hi);
                    }
                    return Ok(());
                }
                let (old, src) = if b32 {
                    let lo = self.load_exec_u32();
                    let s = self.read_operand_u32(src0);
                    (self.zext64(lo), self.zext64(s))
                } else {
                    (self.load_exec_effective(), self.read_operand_u64(src0))
                };
                let not = |b: &mut Self, x: u32| b.op1(OP_NOT, b.ty_u64, x);
                let new = match op {
                    AndSaveExecB32 => self.op2(OP_BITWISE_AND, self.ty_u64, src, old),
                    OrSaveExecB32 => self.op2(OP_BITWISE_OR, self.ty_u64, src, old),
                    XorSaveExecB32 => self.op2(OP_BITWISE_XOR, self.ty_u64, src, old),
                    AndN2SaveExecB32 | AndN2WrExecB64 | AndN2WrExecB32 => {
                        let n = not(self, old);
                        self.op2(OP_BITWISE_AND, self.ty_u64, src, n)
                    }
                    OrN2SaveExecB64 | OrN2SaveExecB32 => {
                        let n = not(self, old);
                        self.op2(OP_BITWISE_OR, self.ty_u64, src, n)
                    }
                    NandSaveExecB64 | NandSaveExecB32 => {
                        let t = self.op2(OP_BITWISE_AND, self.ty_u64, src, old);
                        not(self, t)
                    }
                    NorSaveExecB64 | NorSaveExecB32 => {
                        let t = self.op2(OP_BITWISE_OR, self.ty_u64, src, old);
                        not(self, t)
                    }
                    XnorSaveExecB64 | XnorSaveExecB32 => {
                        let t = self.op2(OP_BITWISE_XOR, self.ty_u64, src, old);
                        not(self, t)
                    }
                    AndN1SaveExecB64 | AndN1SaveExecB32 | AndN1WrExecB64 | AndN1WrExecB32 => {
                        let n = not(self, src);
                        self.op2(OP_BITWISE_AND, self.ty_u64, n, old)
                    }
                    OrN1SaveExecB64 | OrN1SaveExecB32 => {
                        let n = not(self, src);
                        self.op2(OP_BITWISE_OR, self.ty_u64, n, old)
                    }
                    _ => return Err(unimplemented(pc_bytes, inst_ref)),
                };
                let new = if b32 {
                    let lo = self.u64_lo(new);
                    self.zext64(lo)
                } else {
                    self.mask_exec_for_wave(new)
                };
                let saved = if op.is_wrexec() { new } else { old };
                if b32 {
                    let lo = self.u64_lo(saved);
                    self.write_sdst_u32(sdst, lo);
                } else {
                    self.write_sdst_u64(sdst, saved);
                }
                self.set_exec(new);
                self.set_scc_nonzero_u64(new);
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        }
        Ok(())
    }

    fn emit_sop2_m4(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: ScalarAlu2Op,
        sdst: ScalarDst,
        src0: Operand,
        src1: Operand,
    ) -> Result<(), EmitError> {
        use ScalarAlu2Op::*;
        if op == BfmB64 {
            // ((1 << S0[5:0]) - 1) << S1[5:0]
            let a = self.read_operand_u32(src0);
            let b = self.read_operand_u32(src1);
            let w = self.u32_and_const(a, 63);
            let w64 = self.zext64(w);
            let c1 = self.const_u64(1);
            let bit = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, c1, w64);
            let m = self.op2(OP_I_SUB, self.ty_u64, bit, c1);
            let off = self.u32_and_const(b, 63);
            let off64 = self.zext64(off);
            let r = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, m, off64);
            self.write_sdst_u64(sdst, r);
            return Ok(());
        }
        let a = self.read_operand_u32(src0);
        let b = self.read_operand_u32(src1);
        let (r, scc): (u32, Option<u32>) = match op {
            NandB32 | NorB32 | XnorB32 => {
                let opcode = match op {
                    NandB32 => OP_BITWISE_AND,
                    NorB32 => OP_BITWISE_OR,
                    _ => OP_BITWISE_XOR,
                };
                let t = self.op2(opcode, self.ty_u32, a, b);
                let r = self.op1(OP_NOT, self.ty_u32, t);
                let c = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                (r, c)
            }
            AbsdiffI32 => {
                let d = self.op2(OP_I_SUB, self.ty_u32, a, b);
                let r = self.glsl(self.ty_u32, GLSL_SABS, &[d]);
                let c = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                (r, c)
            }
            Lshl1AddU32 | Lshl2AddU32 | Lshl3AddU32 | Lshl4AddU32 => {
                let n = match op {
                    Lshl1AddU32 => 1,
                    Lshl2AddU32 => 2,
                    Lshl3AddU32 => 3,
                    _ => 4,
                };
                if self.skip_dead_scc {
                    let cn = self.const_u32(n as u32);
                    let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, a, cn);
                    let sum = self.op2(OP_I_ADD, self.ty_u32, sh, b);
                    (sum, None)
                } else {
                    // 64-bit sum so SCC is the unsigned carry-out.
                    let a64 = self.zext64(a);
                    let b64 = self.zext64(b);
                    let cn = self.const_u64(n);
                    let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, a64, cn);
                    let sum = self.op2(OP_I_ADD, self.ty_u64, sh, b64);
                    let hi = self.u64_hi(sum);
                    (self.u64_lo(sum), Some(self.u32_nonzero(hi)))
                }
            }
            PackLlB32B16 | PackLhB32B16 | PackHhB32B16 => {
                // D = { S1 half, S0 half }
                let c16 = self.const_u32(16);
                let lo = if op == PackHhB32B16 {
                    self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, a, c16)
                } else {
                    self.u32_and_const(a, 0xFFFF)
                };
                let hi = if op == PackLlB32B16 {
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b, c16)
                } else {
                    self.u32_and_const(b, 0xFFFF_0000)
                };
                (self.op2(OP_BITWISE_OR, self.ty_u32, hi, lo), None)
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        self.write_sdst_u32(sdst, r);
        if let Some(cond) = scc {
            self.set_scc_from_bool(cond);
        }
        Ok(())
    }

    fn emit_sopc_ext(&mut self, op: ScalarCmpExtOp, src0: Operand, src1: Operand) {
        use ScalarCmpExtOp::*;
        let cond = match op {
            Bitcmp0B32 | Bitcmp1B32 => {
                let a = self.read_operand_u32(src0);
                let b = self.read_operand_u32(src1);
                let idx = self.u32_and_const(b, 31);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, a, idx);
                let bit = self.u32_and_const(sh, 1);
                let set = self.u32_nonzero(bit);
                if op == Bitcmp1B32 {
                    set
                } else {
                    self.op1(OP_LOGICAL_NOT, self.ty_bool, set)
                }
            }
            Bitcmp0B64 | Bitcmp1B64 => {
                if self.split_u32_masks() && !self.wave32 {
                    let (a_lo, a_hi) = self.read_scalar64_pair(src0);
                    let b = self.read_operand_u32(src1);
                    let idx = self.u32_and_const(b, 63);
                    let c32 = self.const_u32(32);
                    let in_hi = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, idx, c32);
                    let word = self.select(self.ty_u32, in_hi, a_hi, a_lo);
                    let sh_amt = self.u32_and_const(idx, 31);
                    let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, word, sh_amt);
                    let bit = self.u32_and_const(sh, 1);
                    let set = self.u32_nonzero(bit);
                    if op == Bitcmp1B64 {
                        set
                    } else {
                        self.op1(OP_LOGICAL_NOT, self.ty_bool, set)
                    }
                } else {
                    let a = self.read_operand_u64(src0);
                    let b = self.read_operand_u32(src1);
                    let idx = self.u32_and_const(b, 63);
                    let idx64 = self.zext64(idx);
                    let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, a, idx64);
                    let lo = self.u64_lo(sh);
                    let bit = self.u32_and_const(lo, 1);
                    let set = self.u32_nonzero(bit);
                    if op == Bitcmp1B64 {
                        set
                    } else {
                        self.op1(OP_LOGICAL_NOT, self.ty_bool, set)
                    }
                }
            }
            CmpEqU64 | CmpLgU64 => {
                if self.split_u32_masks() && !self.wave32 {
                    let (a_lo, a_hi) = self.read_scalar64_pair(src0);
                    let (b_lo, b_hi) = self.read_scalar64_pair(src1);
                    if op == CmpEqU64 {
                        let eq_lo = self.op2(OP_I_EQUAL, self.ty_bool, a_lo, b_lo);
                        let eq_hi = self.op2(OP_I_EQUAL, self.ty_bool, a_hi, b_hi);
                        self.op2(OP_LOGICAL_AND, self.ty_bool, eq_lo, eq_hi)
                    } else {
                        let ne_lo = self.op2(OP_I_NOT_EQUAL, self.ty_bool, a_lo, b_lo);
                        let ne_hi = self.op2(OP_I_NOT_EQUAL, self.ty_bool, a_hi, b_hi);
                        self.op2(OP_LOGICAL_OR, self.ty_bool, ne_lo, ne_hi)
                    }
                } else {
                    let a = self.read_operand_u64(src0);
                    let b = self.read_operand_u64(src1);
                    let opcode = if op == CmpEqU64 {
                        OP_I_EQUAL
                    } else {
                        OP_I_NOT_EQUAL
                    };
                    self.op2(opcode, self.ty_bool, a, b)
                }
            }
        };
        self.set_scc_from_bool(cond);
    }

    // ------------------------------------------------------------------------------------
    // Vector ALU: new one / two / three source opcodes
    // ------------------------------------------------------------------------------------

    /// VOP3 output modifier on an `f32` result held as raw bits.
    fn apply_omod_bits(&mut self, bits: u32, omod: u8) -> u32 {
        let scale = match omod & 3 {
            1 => 2.0,
            2 => 4.0,
            3 => 0.5,
            _ => return bits,
        };
        let f = self.bitcast_f32(bits);
        let c = self.const_f32(scale);
        let r = self.op2(OP_F_MUL, self.ty_f32, f, c);
        self.bitcast_u32(r)
    }

    /// `omod` then `clamp`, in hardware order.
    pub(super) fn finish_f32_bits(&mut self, bits: u32, omod: u8, clamp: bool) -> u32 {
        let r = self.apply_omod_bits(bits, omod);
        if clamp { self.clamp_f32_bits(r) } else { r }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vop1_m4(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VectorAlu1Op,
        vdst: u8,
        src0: Operand,
        clamp: bool,
        abs: bool,
        neg: bool,
        omod: u8,
    ) -> Result<(), EmitError> {
        use VectorAlu1Op::*;
        if op == SwapB32 {
            let Operand::Vgpr(other) = src0 else {
                return Err(unimplemented(pc_bytes, inst_ref));
            };
            let a = self.read_vgpr(vdst);
            let b = self.read_vgpr(other);
            self.write_vgpr_masked(vdst, b);
            self.write_vgpr_masked(other, a);
            return Ok(());
        }
        let raw = self.read_operand_u32(src0);
        let a = self.apply_bit_mods(raw, abs, neg);
        let r = match op {
            RcpIflagF32 => self.valu1(RcpF32, a, vdst, pc_bytes),
            CvtRpiI32F32 | CvtFlrI32F32 => {
                // floor(x + 0.5) / floor(x), then the saturating f32 -> i32 conversion.
                let f = self.bitcast_f32(a);
                let f = if op == CvtRpiI32F32 {
                    let half = self.const_f32(0.5);
                    self.op2(OP_F_ADD, self.ty_f32, f, half)
                } else {
                    f
                };
                let fl = self.glsl(self.ty_f32, GLSL_FLOOR, &[f]);
                let bits = self.bitcast_u32(fl);
                self.valu1(CvtI32F32, bits, vdst, pc_bytes)
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        let r = self.finish_f32_bits(r, omod, clamp);
        self.write_vgpr_masked(vdst, r);
        Ok(())
    }

    /// `f32 -> f16` with round-toward-zero (PackHalf2x16 rounds to nearest: step the
    /// magnitude back by one ulp when it grew).
    fn f32_to_f16_rtz(&mut self, f: u32) -> u32 {
        let f0 = self.const_f32(0.0);
        let v2 = self.id();
        self.body
            .push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v2f32, v2, f, f0]));
        let packed = self.glsl(self.ty_u32, GLSL_PACK_HALF_2X16, &[v2]);
        let h = self.u32_and_const(packed, 0xFFFF);
        let back2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[h]);
        let back = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, back, back2, 0]));
        let abs_back = self.glsl(self.ty_f32, GLSL_FABS, &[back]);
        let abs_f = self.glsl(self.ty_f32, GLSL_FABS, &[f]);
        let grew = self.op2(OP_F_ORD_GREATER_THAN, self.ty_bool, abs_back, abs_f);
        let c1 = self.const_u32(1);
        let less = self.op2(OP_I_SUB, self.ty_u32, h, c1);
        self.select(self.ty_u32, grew, less, h)
    }

    /// New two-source VALU opcodes (`a` = src0, `b` = src1, raw bits after input modifiers).
    fn valu2_m4(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VectorAlu2Op,
        a: u32,
        b: u32,
        vdst: u8,
    ) -> Result<u32, EmitError> {
        use VectorAlu2Op::*;
        Ok(match op {
            MacF32 => {
                // Unfused multiply-accumulate into the tied destination.
                let fa = self.bitcast_f32(a);
                let fb = self.bitcast_f32(b);
                let old = self.read_vgpr(vdst);
                let fd = self.bitcast_f32(old);
                let p = self.op2(OP_F_MUL, self.ty_f32, fa, fb);
                let fr = self.op2(OP_F_ADD, self.ty_f32, p, fd);
                self.emit_fp_verify(fr, pc_bytes);
                self.bitcast_u32(fr)
            }
            MulHiU32U24 => {
                let a24 = self.u32_and_const(a, 0x00FF_FFFF);
                let b24 = self.u32_and_const(b, 0x00FF_FFFF);
                self.mul_hi(a24, b24, false)
            }
            MulHiI32I24 => {
                let c8 = self.const_u32(8);
                let au = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, a, c8);
                let a24 = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, au, c8);
                let bu = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b, c8);
                let b24 = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, bu, c8);
                self.mul_hi(a24, b24, true)
            }
            XnorB32 => {
                let t = self.op2(OP_BITWISE_XOR, self.ty_u32, a, b);
                self.op1(OP_NOT, self.ty_u32, t)
            }
            CvtPkrtzF16F32 => {
                // { f16(src1), f16(src0) }
                let fa = self.bitcast_f32(a);
                let fb = self.bitcast_f32(b);
                let lo = self.f32_to_f16_rtz(fa);
                let hi = self.f32_to_f16_rtz(fb);
                let c16 = self.const_u32(16);
                let hi_sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, hi, c16);
                self.op2(OP_BITWISE_OR, self.ty_u32, hi_sh, lo)
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        })
    }

    pub(super) fn f32_src(&mut self, op: Operand, abs: bool, neg: bool) -> u32 {
        let f = self.read_operand_f32(op);
        self.apply_fp_mods(f, abs, neg)
    }

    /// 64-bit VGPR-pair / scalar operand (inline integers sign-extend).
    fn read_vsrc_u64(&mut self, op: Operand) -> u32 {
        match op {
            Operand::Vgpr(v) => {
                let lo = self.read_vgpr(v);
                let hi = self.read_vgpr(v.wrapping_add(1));
                self.pack_u64(lo, hi)
            }
            other => self.read_operand_u64(other),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vop3_m4(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VectorAlu3Op,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
        clamp: bool,
        abs_mask: u8,
        neg_mask: u8,
        omod: u8,
    ) -> Result<(), EmitError> {
        use VectorAlu3Op::*;
        if op.is_shift64() {
            let amount = self.read_operand_u32(src0);
            let val = self.read_vsrc_u64(src1);
            let sh = self.u32_and_const(amount, 63);
            let sh64 = self.zext64(sh);
            let opcode = match op {
                LshlrevB64 => OP_SHIFT_LEFT_LOGICAL,
                LshrrevB64 => OP_SHIFT_RIGHT_LOGICAL,
                _ => OP_SHIFT_RIGHT_ARITHMETIC,
            };
            let r = self.op2(opcode, self.ty_u64, val, sh64);
            let lo = self.u64_lo(r);
            let hi = self.u64_hi(r);
            self.write_vgpr_masked(vdst, lo);
            self.write_vgpr_masked(vdst.wrapping_add(1), hi);
            return Ok(());
        }
        let abs = |k: u8| abs_mask & (1 << k) != 0;
        let neg = |k: u8| neg_mask & (1 << k) != 0;
        let float3 = matches!(op, FmaF32 | Med3F32 | MadF32 | Min3F32 | Max3F32);
        if float3 {
            let fa = self.f32_src(src0, abs(0), neg(0));
            let fb = self.f32_src(src1, abs(1), neg(1));
            let fc = self.f32_src(src2, abs(2), neg(2));
            let fr = match op {
                FmaF32 => self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fc]),
                MadF32 => {
                    let p = self.op2(OP_F_MUL, self.ty_f32, fa, fb);
                    self.op2(OP_F_ADD, self.ty_f32, p, fc)
                }
                Min3F32 => {
                    let t = self.glsl(self.ty_f32, GLSL_NMIN, &[fa, fb]);
                    self.glsl(self.ty_f32, GLSL_NMIN, &[t, fc])
                }
                Max3F32 => {
                    let t = self.glsl(self.ty_f32, GLSL_NMAX, &[fa, fb]);
                    self.glsl(self.ty_f32, GLSL_NMAX, &[t, fc])
                }
                _ => {
                    // med3 = max(min(a, b), min(max(a, b), c))
                    let mn = self.glsl(self.ty_f32, GLSL_NMIN, &[fa, fb]);
                    let mx = self.glsl(self.ty_f32, GLSL_NMAX, &[fa, fb]);
                    let t = self.glsl(self.ty_f32, GLSL_NMIN, &[mx, fc]);
                    self.glsl(self.ty_f32, GLSL_NMAX, &[mn, t])
                }
            };
            let fr = self.finish_f32(fr, omod, clamp);
            if self.opts.verify_fp {
                self.emit_fp_verify(fr, pc_bytes);
            }
            self.write_vgpr_f32_masked(vdst, fr);
            return Ok(());
        }
        if op == LdexpF32 {
            let fa = self.f32_src(src0, abs(0), neg(0));
            let e = self.read_operand_u32(src1);
            let fr = self.glsl(self.ty_f32, GLSL_LDEXP, &[fa, e]);
            let fr = self.finish_f32(fr, omod, clamp);
            self.write_vgpr_f32_masked(vdst, fr);
            return Ok(());
        }
        if abs_mask != 0 || neg_mask != 0 || clamp || omod != 0 {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let a = self.read_operand_u32(src0);
        let b = self.read_operand_u32(src1);
        let c = self.read_operand_u32(src2);
        let minmax3 = |s: &mut Self, lo: u32, hi: u32| {
            // (min3, max3, med3) via the two-operand GLSL min / max `lo` / `hi`.
            let mn_ab = s.glsl(s.ty_u32, lo, &[a, b]);
            let mx_ab = s.glsl(s.ty_u32, hi, &[a, b]);
            let min3 = s.glsl(s.ty_u32, lo, &[mn_ab, c]);
            let max3 = s.glsl(s.ty_u32, hi, &[mx_ab, c]);
            let t = s.glsl(s.ty_u32, lo, &[mx_ab, c]);
            let med3 = s.glsl(s.ty_u32, hi, &[mn_ab, t]);
            (min3, max3, med3)
        };
        let sext24 = |s: &mut Self, x: u32| {
            let c8 = s.const_u32(8);
            let up = s.op2(OP_SHIFT_LEFT_LOGICAL, s.ty_u32, x, c8);
            s.op2(OP_SHIFT_RIGHT_ARITHMETIC, s.ty_u32, up, c8)
        };
        let r = match op {
            Min3I32 => minmax3(self, GLSL_SMIN, GLSL_SMAX).0,
            Max3I32 => minmax3(self, GLSL_SMIN, GLSL_SMAX).1,
            Med3I32 => minmax3(self, GLSL_SMIN, GLSL_SMAX).2,
            Min3U32 => minmax3(self, GLSL_UMIN, GLSL_UMAX).0,
            Max3U32 => minmax3(self, GLSL_UMIN, GLSL_UMAX).1,
            Med3U32 => minmax3(self, GLSL_UMIN, GLSL_UMAX).2,
            MadU32U24 => {
                let a24 = self.u32_and_const(a, 0x00FF_FFFF);
                let b24 = self.u32_and_const(b, 0x00FF_FFFF);
                let p = self.op2(OP_I_MUL, self.ty_u32, a24, b24);
                self.op2(OP_I_ADD, self.ty_u32, p, c)
            }
            MadI32I24 => {
                let a24 = sext24(self, a);
                let b24 = sext24(self, b);
                let p = self.op2(OP_I_MUL, self.ty_u32, a24, b24);
                self.op2(OP_I_ADD, self.ty_u32, p, c)
            }
            Xor3B32 => {
                let t = self.op2(OP_BITWISE_XOR, self.ty_u32, a, b);
                self.op2(OP_BITWISE_XOR, self.ty_u32, t, c)
            }
            XadU32 => {
                let t = self.op2(OP_BITWISE_XOR, self.ty_u32, a, b);
                self.op2(OP_I_ADD, self.ty_u32, t, c)
            }
            AddLshlU32 => {
                let t = self.op2(OP_I_ADD, self.ty_u32, a, b);
                let sh = self.u32_and_const(c, 31);
                self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, t, sh)
            }
            BfmB32 => {
                let c1 = self.const_u32(1);
                let w = self.u32_and_const(a, 31);
                let bit = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, w);
                let m = self.op2(OP_I_SUB, self.ty_u32, bit, c1);
                let off = self.u32_and_const(b, 31);
                self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, m, off)
            }
            BcntU32B32 => {
                let n = self.op1(OP_BIT_COUNT, self.ty_u32, a);
                self.op2(OP_I_ADD, self.ty_u32, n, b)
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        self.write_vgpr_masked(vdst, r);
        Ok(())
    }

    /// A VOP3 float instruction with an output modifier.
    fn emit_vop3_omod(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        omod: u8,
        inner: &Inst,
    ) -> Result<(), EmitError> {
        match *inner {
            Inst::Vop3Vop1 {
                op,
                vdst,
                src0,
                clamp,
                abs,
                neg,
            } => {
                if !legacy_vop1(op) {
                    return self
                        .emit_vop1_m4(pc_bytes, inst_ref, op, vdst, src0, clamp, abs, neg, omod);
                }
                if matches!(op, VectorAlu1Op::Nop | VectorAlu1Op::ReadFirstLaneB32) {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                self.emit_vop1_typed(op, vdst, src0, abs, neg, omod, clamp, pc_bytes);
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
                if legacy_vop2(op) && op.is_f32() {
                    let fa = self.f32_src(src0, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let fb = self.f32_src(src1, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let fr = self.valu2_f32(op, fa, fb, vdst, pc_bytes);
                    let fr = self.finish_f32(fr, omod, clamp);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else if op == VectorAlu2Op::MacF32 {
                    let fa = self.f32_src(src0, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let fb = self.f32_src(src1, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let fd = self.read_vgpr_f32(vdst);
                    let p = self.op2(OP_F_MUL, self.ty_f32, fa, fb);
                    let fr = self.op2(OP_F_ADD, self.ty_f32, p, fd);
                    let fr = self.finish_f32(fr, omod, clamp);
                    self.emit_fp_verify(fr, pc_bytes);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else {
                    let raw_a = self.read_operand_u32(src0);
                    let a = self.apply_bit_mods(raw_a, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let raw_b = self.read_operand_u32(src1);
                    let b = self.apply_bit_mods(raw_b, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let r = if legacy_vop2(op) {
                        self.valu2(op, a, b, vdst, src2, pc_bytes)
                    } else {
                        self.valu2_m4(pc_bytes, inst_ref, op, a, b, vdst)?
                    };
                    let r = self.finish_f32_bits(r, omod, clamp);
                    self.write_vgpr_masked(vdst, r);
                }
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
            } => self.emit_vop3_m4(
                pc_bytes, inst_ref, op, vdst, src0, src1, src2, clamp, abs_mask, neg_mask, omod,
            )?,
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------
    // Vector compares
    // ------------------------------------------------------------------------------------

    /// `v_cmp_class_f32`-style test: is the class of `bits` (a raw `f32`) selected by `mask`?
    /// Class bits: 0 sNaN, 1 qNaN, 2 -Inf, 3 -Normal, 4 -Denormal, 5 -0, 6 +0, 7 +Denormal,
    /// 8 +Normal, 9 +Inf.
    /// A compare source value; inline float constants of `f16` compares are their f16 bits.
    fn cmp_src_value(&mut self, op: Operand, ty: VcmpType) -> u32 {
        match (op, ty) {
            (Operand::InlineFloat(bits), VcmpType::F16) => {
                let h = f32::from_bits(bits);
                // f16 encodings of the inline constants (0.5, 1, 2, 4, 1/(2*pi) and negatives).
                let mag = match h.abs() {
                    x if x == 0.5 => 0x3800,
                    x if x == 1.0 => 0x3C00,
                    x if x == 2.0 => 0x4000,
                    x if x == 4.0 => 0x4400,
                    _ => 0x3118,
                };
                let sign = if h.is_sign_negative() { 0x8000 } else { 0 };
                self.const_u32(mag | sign)
            }
            _ => self.read_operand_u32(op),
        }
    }

    pub(super) fn fp_class_test_f32(&mut self, bits: u32, mask: u32) -> u32 {
        let exp = self.u32_and_const(bits, 0x7F80_0000);
        let man = self.u32_and_const(bits, 0x007F_FFFF);
        let c_exp_all = self.const_u32(0x7F80_0000);
        let c0 = self.const_u32(0);
        let exp_all = self.op2(OP_I_EQUAL, self.ty_bool, exp, c_exp_all);
        let exp_zero = self.op2(OP_I_EQUAL, self.ty_bool, exp, c0);
        let man_zero = self.op2(OP_I_EQUAL, self.ty_bool, man, c0);
        let quiet_bit = self.u32_and_const(bits, 0x0040_0000);
        let quiet = self.u32_nonzero(quiet_bit);
        let sign_bit = self.u32_and_const(bits, 0x8000_0000);
        let negative = self.u32_nonzero(sign_bit);
        // Class index for a positive value, mirrored for negatives.
        let pick = |s: &mut Self, neg_idx: u32, pos_idx: u32| {
            let n = s.const_u32(neg_idx);
            let p = s.const_u32(pos_idx);
            s.select(s.ty_u32, negative, n, p)
        };
        let normal = pick(self, 3, 8);
        let denorm = pick(self, 4, 7);
        let zero = pick(self, 5, 6);
        let inf = pick(self, 2, 9);
        let c_snan = self.const_u32(0);
        let c_qnan = self.const_u32(1);
        let nan = self.select(self.ty_u32, quiet, c_qnan, c_snan);
        let small = self.select(self.ty_u32, man_zero, zero, denorm);
        let big = self.select(self.ty_u32, man_zero, inf, nan);
        let idx = self.select(self.ty_u32, exp_zero, small, normal);
        let idx = self.select(self.ty_u32, exp_all, big, idx);
        let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, mask, idx);
        let bit = self.u32_and_const(sh, 1);
        self.u32_nonzero(bit)
    }

    /// Class index of a constant `f16` bit pattern.
    fn f16_class_index(h: u16) -> u32 {
        let negative = h & 0x8000 != 0;
        let exp = (h >> 10) & 0x1F;
        let man = h & 0x3FF;
        let pick = |neg_idx, pos_idx| if negative { neg_idx } else { pos_idx };
        match (exp, man) {
            (0x1F, 0) => pick(2, 9),
            (0x1F, m) => u32::from(m & 0x200 != 0),
            (0, 0) => pick(5, 6),
            (0, _) => pick(4, 7),
            _ => pick(3, 8),
        }
    }

    /// Scalar compare result for one lane of a general vector compare.
    fn vcmp_lane_result(
        &mut self,
        op: VcmpOp,
        src0: Operand,
        src1: Operand,
        abs_mask: u8,
        neg_mask: u8,
    ) -> Option<u32> {
        use VcmpPred::*;
        if op.pred == Class {
            let mask = self.read_operand_u32(src1);
            return match op.ty {
                VcmpType::F32 => {
                    let raw = self.read_operand_u32(src0);
                    let bits = self.apply_bit_mods(raw, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    Some(self.fp_class_test_f32(bits, mask))
                }
                VcmpType::F16 => {
                    // Only a compile-time-constant source is classified (the idiom real
                    // shaders use to test one bit of a per-lane mask).
                    let h = match src0 {
                        Operand::Literal(l) => l as u16,
                        Operand::InlineInt(i) => i as u16,
                        _ => return None,
                    };
                    let mut h = h;
                    if abs_mask & 1 != 0 {
                        h &= 0x7FFF;
                    }
                    if neg_mask & 1 != 0 {
                        h ^= 0x8000;
                    }
                    let idx = self.const_u32(Self::f16_class_index(h));
                    let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, mask, idx);
                    let bit = self.u32_and_const(sh, 1);
                    Some(self.u32_nonzero(bit))
                }
                _ => None,
            };
        }
        match op.ty {
            VcmpType::F32 => {
                let fa = self.f32_src(src0, abs_mask & 1 != 0, neg_mask & 1 != 0);
                let fb = self.f32_src(src1, abs_mask & 2 != 0, neg_mask & 2 != 0);
                let cmp = |s: &mut Self, opcode: u16| s.op2(opcode, s.ty_bool, fa, fb);
                Some(match op.pred {
                    F => self.const_false,
                    Tru => self.const_true,
                    Lt => cmp(self, OP_F_ORD_LESS_THAN),
                    Eq => cmp(self, OP_F_ORD_EQUAL),
                    Le => cmp(self, OP_F_ORD_LESS_THAN_EQUAL),
                    Gt => cmp(self, OP_F_ORD_GREATER_THAN),
                    Lg => cmp(self, OP_F_ORD_NOT_EQUAL),
                    Ge => cmp(self, OP_F_ORD_GREATER_THAN_EQUAL),
                    Nge => cmp(self, OP_F_UNORD_LESS_THAN),
                    Nlg => cmp(self, OP_F_UNORD_EQUAL),
                    Ngt => cmp(self, OP_F_UNORD_LESS_THAN_EQUAL),
                    Nle => cmp(self, OP_F_UNORD_GREATER_THAN),
                    Neq => cmp(self, OP_F_UNORD_NOT_EQUAL),
                    Nlt => cmp(self, OP_F_UNORD_GREATER_THAN_EQUAL),
                    O | U => {
                        let na = self.op1(OP_IS_NAN, self.ty_bool, fa);
                        let nb = self.op1(OP_IS_NAN, self.ty_bool, fb);
                        let unordered = self.op2(OP_LOGICAL_OR, self.ty_bool, na, nb);
                        if op.pred == U {
                            unordered
                        } else {
                            self.op1(OP_LOGICAL_NOT, self.ty_bool, unordered)
                        }
                    }
                    Class => unreachable!("handled above"),
                })
            }
            VcmpType::I32 | VcmpType::U32 => {
                if abs_mask != 0 || neg_mask != 0 {
                    return None;
                }
                let a = self.read_operand_u32(src0);
                let b = self.read_operand_u32(src1);
                let signed = op.ty == VcmpType::I32;
                let cmp = match op.pred {
                    F => return Some(self.const_false),
                    Tru => return Some(self.const_true),
                    Lt => CmpOp::Lt,
                    Eq => CmpOp::Eq,
                    Le => CmpOp::Le,
                    Gt => CmpOp::Gt,
                    Lg => CmpOp::Ne,
                    Ge => CmpOp::Ge,
                    _ => return None,
                };
                Some(self.op2(cmp_int_opcode(cmp, signed), self.ty_bool, a, b))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vcmp(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VcmpOp,
        dst: ScalarDst,
        src0: Operand,
        src1: Operand,
        abs_mask: u8,
        neg_mask: u8,
    ) -> Result<(), EmitError> {
        let result = match self.vcmp_lane_result(op, src0, src1, abs_mask, neg_mask) {
            Some(r) => r,
            None if op.ty.dwords() == 1 => {
                // 16-bit types and non-constant f16 classes: compare the register values.
                let a = self.cmp_src_value(src0, op.ty);
                let b = if op.pred == VcmpPred::Class {
                    self.read_operand_u32(src1)
                } else {
                    self.cmp_src_value(src1, op.ty)
                };
                match self.vcmp_values(op, a, b, abs_mask, neg_mask) {
                    Some(r) => r,
                    None => return Err(unimplemented(pc_bytes, inst_ref)),
                }
            }
            None if matches!(op.ty, VcmpType::I64 | VcmpType::U64)
                && abs_mask == 0
                && neg_mask == 0 =>
            {
                let a = self.read_vsrc_u64(src0);
                let b = self.read_vsrc_u64(src1);
                let signed = op.ty == VcmpType::I64;
                let cmp = match op.pred {
                    VcmpPred::F => None,
                    VcmpPred::Tru => None,
                    VcmpPred::Lt => Some(CmpOp::Lt),
                    VcmpPred::Eq => Some(CmpOp::Eq),
                    VcmpPred::Le => Some(CmpOp::Le),
                    VcmpPred::Gt => Some(CmpOp::Gt),
                    VcmpPred::Lg => Some(CmpOp::Ne),
                    VcmpPred::Ge => Some(CmpOp::Ge),
                    _ => return Err(unimplemented(pc_bytes, inst_ref)),
                };
                match cmp {
                    Some(c) => self.op2(cmp_int_opcode(c, signed), self.ty_bool, a, b),
                    None if op.pred == VcmpPred::Tru => self.const_true,
                    None => self.const_false,
                }
            }
            None => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        self.write_cmp_mask(op.cmpx, dst, result);
        Ok(())
    }

    /// Ballot `result` over the active lanes into `dst`, or AND it into EXEC for `cmpx`.
    fn write_cmp_mask(&mut self, cmpx: bool, dst: ScalarDst, result: u32) {
        let active = self.emit_lane_active();
        let pred = self.op2(OP_LOGICAL_AND, self.ty_bool, active, result);
        if self.u32_masks() {
            let mask32 = self.ballot_mask_u32(pred);
            if cmpx {
                self.set_exec_u32(mask32);
            } else {
                self.write_sdst_u32(dst, mask32);
            }
            return;
        }
        if self.split_u32_masks() {
            let (lo, hi) = self.ballot_mask_pair(pred);
            if cmpx {
                // The ballot already excludes inactive lanes, so it is the new EXEC.
                self.set_exec_pair(lo, hi);
            } else {
                self.write_scalar64_pair(dst, lo, hi);
            }
            return;
        }
        let mask = self.ballot_mask(pred);
        if cmpx {
            // The ballot already excludes inactive lanes, so it is the new EXEC.
            self.set_exec(mask);
        } else {
            self.write_lane_mask(dst, mask);
        }
    }

    // ------------------------------------------------------------------------------------
    // SDWA
    // ------------------------------------------------------------------------------------

    /// Selected sub-dword field of an SDWA source, zero- or sign-extended to 32 bits.
    fn sdwa_src_value(&mut self, src: &SdwaSrc) -> u32 {
        let raw = self.read_operand_u32(src.operand);
        let (offset, width) = src.sel.field();
        let v = if src.sel == SdwaSel::Dword {
            raw
        } else if src.sext {
            let c_up = self.const_u32(32 - offset - width);
            let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, c_up);
            let c_dn = self.const_u32(32 - width);
            self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c_dn)
        } else {
            let c_off = self.const_u32(offset);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c_off);
            self.u32_and_const(sh, (1u32 << width) - 1)
        };
        self.apply_bit_mods(v, src.abs, src.neg)
    }

    fn emit_sdwa(&mut self, pc_bytes: u32, inst_ref: &Inst, i: &SdwaInst) -> Result<(), EmitError> {
        // f16-typed ops take their float modifiers on bit 15 of the selected field.
        let f16_op = match i.op {
            SdwaOp::Vop1(op) => op.is_f16() || op == VectorAlu1Op::CvtF32F16,
            SdwaOp::Vop2(op) => op.is_f16(),
            SdwaOp::Vopc(op) => op.ty == VcmpType::F16,
            SdwaOp::Carry(_) => false,
        };
        let float_mod_on_field = |s: &SdwaSrc| (s.abs || s.neg) && s.sel != SdwaSel::Dword;
        if !f16_op
            && (float_mod_on_field(&i.src0) || i.src1.as_ref().is_some_and(float_mod_on_field))
        {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        // Selected fields without modifiers (inline float constants of f16 ops are f16 bits).
        let field = |b: &mut Self, s: &SdwaSrc| -> u32 {
            if f16_op && matches!(s.operand, Operand::InlineFloat(_)) {
                return b.cmp_src_value(s.operand, VcmpType::F16);
            }
            b.sdwa_src_value(&SdwaSrc {
                abs: false,
                neg: false,
                ..*s
            })
        };
        let a_raw = field(self, &i.src0);
        let b_raw = i.src1.as_ref().map(|s| field(self, s));
        let with_mods = |b: &mut Self, v: u32, s: &SdwaSrc| {
            if f16_op {
                b.f16_mods(v, s.abs, s.neg)
            } else {
                b.apply_bit_mods(v, s.abs, s.neg)
            }
        };

        if let SdwaOp::Vopc(op) = i.op {
            let (Some(src1), Some(b)) = (i.src1, b_raw) else {
                return Err(unimplemented(pc_bytes, inst_ref));
            };
            let abs = u8::from(i.src0.abs) | (u8::from(src1.abs) << 1);
            let neg = u8::from(i.src0.neg) | (u8::from(src1.neg) << 1);
            let Some(result) = self.vcmp_values(op, a_raw, b, abs, neg) else {
                return Err(unimplemented(pc_bytes, inst_ref));
            };
            self.write_cmp_mask(op.cmpx, i.sdst, result);
            return Ok(());
        }

        let a = with_mods(self, a_raw, &i.src0);
        let b = match (&i.src1, b_raw) {
            (Some(s), Some(v)) => Some(with_mods(self, v, s)),
            _ => None,
        };
        // (result, result is 16 bits wide)
        let (r, res16) = match (i.op, b) {
            (SdwaOp::Vop1(op), _) if f16_op || op == VectorAlu1Op::CvtF16F32 => {
                if i.omod != 0 {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                self.f16_vop1_values(pc_bytes, inst_ref, op, a, i.vdst, i.clamp)?
            }
            (SdwaOp::Vop1(op), _) => {
                if !legacy_vop1(op) || matches!(op, VectorAlu1Op::Nop | VectorAlu1Op::ReadFirstLaneB32)
                {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                let r = self.valu1(op, a, i.vdst, pc_bytes);
                if op.has_f32_dst() {
                    (self.finish_f32_bits(r, i.omod, i.clamp), false)
                } else if i.omod != 0 || i.clamp {
                    return Err(unimplemented(pc_bytes, inst_ref));
                } else {
                    (r, false)
                }
            }
            (SdwaOp::Vop2(op), Some(b)) if op.is_f16() => {
                if i.omod != 0 {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                let r = self.f16_vop2_values(pc_bytes, inst_ref, op, a, b, i.vdst, i.clamp)?;
                (r, true)
            }
            (SdwaOp::Vop2(VectorAlu2Op::CndmaskB32), Some(b)) => {
                if i.omod != 0 || i.clamp {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                let bit = self.emit_lane_mask_bit(Operand::VccLo);
                (self.select(self.ty_u32, bit, b, a), false)
            }
            (SdwaOp::Vop2(op), Some(b)) => {
                let r = if legacy_vop2(op) {
                    self.valu2(op, a, b, i.vdst, Operand::VccLo, pc_bytes)
                } else {
                    self.valu2_m4(pc_bytes, inst_ref, op, a, b, i.vdst)?
                };
                if op.is_f32() && op != VectorAlu2Op::CvtPkrtzF16F32 {
                    (self.finish_f32_bits(r, i.omod, i.clamp), false)
                } else if i.omod != 0 || i.clamp {
                    return Err(unimplemented(pc_bytes, inst_ref));
                } else {
                    (r, false)
                }
            }
            (SdwaOp::Carry(op), Some(b)) => {
                if i.omod != 0 || i.clamp {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                let ci = if op.has_carry_in() {
                    self.vcc_lane_u32()
                } else {
                    self.const_u32(0)
                };
                let (r, co) = self.carry_values(op, a, b, ci);
                self.write_vcc_from(co);
                (r, false)
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        // Place the result into the selected destination field.
        let (offset, width) = i.dst_sel.field();
        let out = if i.dst_sel == SdwaSel::Dword {
            if res16 {
                // gfx10 16-bit results keep the destination's high half.
                let old = self.read_vgpr(i.vdst);
                self.bfi(old, r, 0, 16)
            } else {
                r
            }
        } else {
            let field_mask = ((1u64 << width) - 1) as u32;
            let low = self.u32_and_const(r, field_mask);
            let c_off = self.const_u32(offset);
            let placed = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, low, c_off);
            match i.dst_unused {
                SdwaDstUnused::Pad => placed,
                SdwaDstUnused::Preserve => {
                    let old = self.read_vgpr(i.vdst);
                    let keep = self.u32_and_const(old, !(field_mask << offset));
                    self.op2(OP_BITWISE_OR, self.ty_u32, keep, placed)
                }
                SdwaDstUnused::Sext => {
                    // Sign-extend the field upwards; bits below it are zero.
                    let c_up = self.const_u32(32 - width);
                    let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, low, c_up);
                    let c_dn = self.const_u32(32 - width - offset);
                    self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c_dn)
                }
            }
        };
        self.write_vgpr_masked(i.vdst, out);
        Ok(())
    }

    // ------------------------------------------------------------------------------------
    // DPP (compute waves only: graphics stages have a single lane)
    // ------------------------------------------------------------------------------------

    fn emit_dpp(&mut self, pc_bytes: u32, inst_ref: &Inst, i: &DppInst) -> Result<(), EmitError> {
        let (fi, bound_ctrl, bank_mask, row_mask, dpp16) = match i.ctrl {
            DppCtrl::Dpp16 {
                dpp_ctrl,
                fi,
                bound_ctrl,
                bank_mask,
                row_mask,
            } => (fi, bound_ctrl, bank_mask, row_mask, Some(dpp_ctrl)),
            DppCtrl::Dpp8 { fi, .. } => (fi, false, 0xF, 0xF, None),
        };
        if self.single_lane {
            // Only fragment quads have neighbours, and only `quad_perm` stays inside one.
            // Lane 0 of row 0 / bank 0 is the write-enable for every pixel of the quad.
            let Some(dpp_ctrl) = dpp16 else {
                return Err(unimplemented(pc_bytes, inst_ref));
            };
            if row_mask & 1 == 0 || bank_mask & 1 == 0 {
                return Err(unimplemented(pc_bytes, inst_ref));
            }
            let _ = (fi, bound_ctrl);
            let src_val = self.read_vgpr(i.vsrc0);
            let quad = dpp_ctrl <= 0xFF;
            // R1 / R2: an in-row permutation or a wave-reduction `quad_perm` of an idempotent
            // combine (`Min*`, `Max*`, `OrB32`, `AndB32`) reads the replica's own value.
            // Checked before R6 even in fragment shaders: DXC emits `0xB1`/`0x4E` quad_perm
            // steps for `WaveActiveMin`/`Max`/`BitOr`/`BitAnd` inside divergent `Branch ExecZ`
            // blocks where inactive quad-mates skipped writing the reduction identity into
            // `vsrc0`; issuing `OpGroupNonUniformQuadSwap` there reads stale VGPRs from
            // inactive quad-mates (undefined per Vulkan spec; e.g. f32 bits -> huge light
            // loop bound -> GPU TDR). Real quad ops (`MovB32`, `SubF32`, ...) still take R6.
            if (quad || super::stage::is_in_row_permutation(dpp_ctrl)) && super::stage::is_idempotent_dpp(i.op) {
                return self.dpp_finish(pc_bytes, inst_ref, i, src_val, None);
            }
            if quad && self.stage == ShaderStage::Pixel {
                // R6: real quad operations (bit-exact for any payload type).
                let a = self.quad_perm_value(src_val, dpp_ctrl as u32);
                return self.dpp_finish(pc_bytes, inst_ref, i, a, None);
            }
            return Err(EmitError::UnimplementedInstruction {
                pc_bytes,
                inst: format!("single-lane DPP ctrl {dpp_ctrl:#x} on a non-idempotent op: {inst_ref:?}"),
            });
        }
        let lane = self.val_lane_id;
        let in_row = self.u32_and_const(lane, 15);
        let row = self.u32_and_const(lane, !15u32);
        // (source lane, in-bounds predicate if it can fail)
        let (src_lane, in_bounds): (u32, Option<u32>) = match (i.ctrl, dpp16) {
            (DppCtrl::Dpp8 { lane_sel, .. }, _) => {
                // lane i reads lane (i & ~7) | sel[i & 7]
                let in8 = self.u32_and_const(lane, 7);
                let c3 = self.const_u32(3);
                let sh = self.op2(OP_I_MUL, self.ty_u32, in8, c3);
                let c_sel = self.const_u32(lane_sel & 0xFF_FFFF);
                let s = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, c_sel, sh);
                let sel = self.u32_and_const(s, 7);
                let base = self.u32_and_const(lane, !7u32);
                (self.op2(OP_BITWISE_OR, self.ty_u32, base, sel), None)
            }
            (_, Some(dpp_ctrl)) => {
                let n = dpp_ctrl as u32 & 15;
                match dpp_ctrl {
                    0x000..=0x0FF => {
                        let q = self.u32_and_const(lane, 3);
                        let c1 = self.const_u32(1);
                        let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, q, c1);
                        let c_perm = self.const_u32(dpp_ctrl as u32);
                        let sel_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, c_perm, sh);
                        let sel = self.u32_and_const(sel_sh, 3);
                        let quad = self.u32_and_const(lane, !3u32);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, quad, sel), None)
                    }
                    0x101..=0x10F => {
                        // row_shl: lane i reads lane i + n
                        let cn = self.const_u32(n);
                        let pos = self.op2(OP_I_ADD, self.ty_u32, in_row, cn);
                        let c16 = self.const_u32(16);
                        let ok = self.op2(OP_U_LESS_THAN, self.ty_bool, pos, c16);
                        let wrapped = self.u32_and_const(pos, 15);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, row, wrapped), Some(ok))
                    }
                    0x111..=0x11F => {
                        // row_shr: lane i reads lane i - n
                        let cn = self.const_u32(n);
                        let ok = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, in_row, cn);
                        let pos = self.op2(OP_I_SUB, self.ty_u32, in_row, cn);
                        let wrapped = self.u32_and_const(pos, 15);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, row, wrapped), Some(ok))
                    }
                    0x121..=0x12F => {
                        // row_ror: lane i reads lane (i - n) mod 16
                        let c = self.const_u32(16 - n);
                        let pos = self.op2(OP_I_ADD, self.ty_u32, in_row, c);
                        let wrapped = self.u32_and_const(pos, 15);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, row, wrapped), None)
                    }
                    0x140 => {
                        let c15 = self.const_u32(15);
                        let pos = self.op2(OP_I_SUB, self.ty_u32, c15, in_row);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, row, pos), None)
                    }
                    0x141 => {
                        let half = self.u32_and_const(lane, !7u32);
                        let in_half = self.u32_and_const(lane, 7);
                        let c7 = self.const_u32(7);
                        let pos = self.op2(OP_I_SUB, self.ty_u32, c7, in_half);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, half, pos), None)
                    }
                    0x150..=0x15F => {
                        // row_share: every lane of the row reads lane n of the row
                        let cn = self.const_u32(n);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, row, cn), None)
                    }
                    0x160..=0x16F => {
                        // row_xmask: lane i reads lane i ^ n of the row
                        let cn = self.const_u32(n);
                        let x = self.op2(OP_BITWISE_XOR, self.ty_u32, in_row, cn);
                        (self.op2(OP_BITWISE_OR, self.ty_u32, row, x), None)
                    }
                    // Wave-level shifts / rotates and broadcasts are GFX8/9 controls.
                    _ => return Err(unimplemented(pc_bytes, inst_ref)),
                }
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };

        // The shuffle runs in uniform control flow so disabled lanes still supply data.
        let src_val = self.read_vgpr(i.vsrc0);
        let shuffled = self.shuffle(src_val, src_lane);
        let mut valid = in_bounds;
        if !fi {
            // Without fetch-inactive the source lane must be enabled in EXEC.
            let live = if self.u32_masks() {
                let exec32 = self.load_exec_u32();
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, exec32, src_lane);
                let bit = self.u32_and_const(sh, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            } else if self.split_u32_masks() {
                let (lo, hi) = self.load_exec_pair();
                let c32 = self.const_u32(32);
                let in_hi = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, src_lane, c32);
                let word = self.select(self.ty_u32, in_hi, hi, lo);
                let bit_pos = self.u32_and_const(src_lane, 31);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, word, bit_pos);
                let bit = self.u32_and_const(sh, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            } else {
                let exec = self.load_exec_u64();
                let src64 = self.zext64(src_lane);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, exec, src64);
                let c1 = self.const_u64(1);
                let bit = self.op2(OP_BITWISE_AND, self.ty_u64, sh, c1);
                let c0 = self.const_u64(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            };
            valid = Some(match valid {
                Some(v) => self.op2(OP_LOGICAL_AND, self.ty_bool, v, live),
                None => live,
            });
        }
        // An invalid source reads 0 with bound_ctrl (DPP8: always), otherwise the lane is
        // not written.
        let zero_fill = bound_ctrl || dpp16.is_none();
        let a = match valid {
            Some(v) => {
                let c0 = self.const_u32(0);
                self.select(self.ty_u32, v, shuffled, c0)
            }
            None => shuffled,
        };

        // Per-lane write enable: row / bank masks and source validity.
        let mut enable: Option<u32> = None;
        let and = |s: &mut Self, acc: Option<u32>, cond: u32| {
            Some(match acc {
                Some(prev) => s.op2(OP_LOGICAL_AND, s.ty_bool, prev, cond),
                None => cond,
            })
        };
        if row_mask != 0xF {
            let c4 = self.const_u32(4);
            let r_idx = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lane, c4);
            let r_idx = self.u32_and_const(r_idx, 3);
            let c_mask = self.const_u32(row_mask as u32);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, c_mask, r_idx);
            let bit = self.u32_and_const(sh, 1);
            let on = self.u32_nonzero(bit);
            enable = and(self, enable, on);
        }
        if bank_mask != 0xF {
            let c2 = self.const_u32(2);
            let b_idx = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lane, c2);
            let b_idx = self.u32_and_const(b_idx, 3);
            let c_mask = self.const_u32(bank_mask as u32);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, c_mask, b_idx);
            let bit = self.u32_and_const(sh, 1);
            let on = self.u32_nonzero(bit);
            enable = and(self, enable, on);
        }
        if let (Some(v), false) = (valid, zero_fill) {
            enable = and(self, enable, v);
        }
        self.dpp_finish(pc_bytes, inst_ref, i, a, enable)
    }

    /// Apply the DPP instruction's operation to the permuted `src0` value `a_raw` (before
    /// source modifiers) and write its result where `enable` (if any) holds.
    fn dpp_finish(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        i: &DppInst,
        a_raw: u32,
        enable: Option<u32>,
    ) -> Result<(), EmitError> {
        match i.op {
            DppOp::Vopc(op) => {
                let Some(vsrc1) = i.vsrc1 else {
                    return Err(unimplemented(pc_bytes, inst_ref));
                };
                let b = self.read_vgpr(vsrc1);
                let abs = u8::from(i.src0_abs) | (u8::from(i.src1_abs) << 1);
                let neg = u8::from(i.src0_neg) | (u8::from(i.src1_neg) << 1);
                let Some(res) = self.vcmp_values(op, a_raw, b, abs, neg) else {
                    return Err(unimplemented(pc_bytes, inst_ref));
                };
                // A write-disabled lane contributes 0 to the compare mask.
                let res = match enable {
                    Some(en) => self.op2(OP_LOGICAL_AND, self.ty_bool, res, en),
                    None => res,
                };
                self.write_cmp_mask(op.cmpx, ScalarDst::VccLo, res);
                return Ok(());
            }
            DppOp::Carry(op) => {
                let Some(vsrc1) = i.vsrc1 else {
                    return Err(unimplemented(pc_bytes, inst_ref));
                };
                if i.src0_abs || i.src0_neg || i.src1_abs || i.src1_neg {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                let b = self.read_vgpr(vsrc1);
                let ci = if op.has_carry_in() {
                    self.vcc_lane_u32()
                } else {
                    self.const_u32(0)
                };
                let (r, co) = self.carry_values(op, a_raw, b, ci);
                let (out, co) = match enable {
                    Some(en) => {
                        let old = self.read_vgpr(i.vdst);
                        let o = self.select(self.ty_u32, en, r, old);
                        (o, self.op2(OP_LOGICAL_AND, self.ty_bool, co, en))
                    }
                    None => (r, co),
                };
                self.write_vcc_from(co);
                self.write_vgpr_masked(i.vdst, out);
                return Ok(());
            }
            _ => {}
        }
        let f16 = match i.op {
            DppOp::Vop1(op) => op.is_f16() || op == VectorAlu1Op::CvtF32F16,
            DppOp::Vop2(op) => op.is_f16(),
            _ => false,
        };
        let a = if f16 {
            self.f16_mods(a_raw, i.src0_abs, i.src0_neg)
        } else {
            self.apply_bit_mods(a_raw, i.src0_abs, i.src0_neg)
        };
        let r = self.dpp_alu(pc_bytes, inst_ref, i, a, f16)?;
        let out = match enable {
            Some(en) => {
                let old = self.read_vgpr(i.vdst);
                self.select(self.ty_u32, en, r, old)
            }
            None => r,
        };
        self.write_vgpr_masked(i.vdst, out);
        Ok(())
    }

    /// The VOP1 / VOP2 operation of a DPP instruction, given its permuted source `a`.
    fn dpp_alu(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        i: &DppInst,
        a: u32,
        f16: bool,
    ) -> Result<u32, EmitError> {
        match (i.op, i.vsrc1) {
            (DppOp::Vop1(op), _) if f16 || op == VectorAlu1Op::CvtF16F32 => {
                let (r, res16) = self.f16_vop1_values(pc_bytes, inst_ref, op, a, i.vdst, false)?;
                Ok(if res16 {
                    let old = self.read_vgpr(i.vdst);
                    self.bfi(old, r, 0, 16)
                } else {
                    r
                })
            }
            (DppOp::Vop1(op), _) => {
                if !legacy_vop1(op)
                    || matches!(op, VectorAlu1Op::Nop | VectorAlu1Op::ReadFirstLaneB32)
                {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                Ok(self.valu1(op, a, i.vdst, pc_bytes))
            }
            (DppOp::Vop2(op), Some(vsrc1)) => {
                let raw_b = self.read_vgpr(vsrc1);
                let b = if f16 {
                    self.f16_mods(raw_b, i.src1_abs, i.src1_neg)
                } else {
                    self.apply_bit_mods(raw_b, i.src1_abs, i.src1_neg)
                };
                if f16 {
                    let r = self.f16_vop2_values(pc_bytes, inst_ref, op, a, b, i.vdst, false)?;
                    let old = self.read_vgpr(i.vdst);
                    return Ok(self.bfi(old, r, 0, 16));
                }
                if op == VectorAlu2Op::CndmaskB32 {
                    let bit = self.emit_lane_mask_bit(Operand::VccLo);
                    return Ok(self.select(self.ty_u32, bit, b, a));
                }
                if legacy_vop2(op) {
                    Ok(self.valu2(op, a, b, i.vdst, Operand::VccLo, pc_bytes))
                } else {
                    self.valu2_m4(pc_bytes, inst_ref, op, a, b, i.vdst)
                }
            }
            _ => Err(unimplemented(pc_bytes, inst_ref)),
        }
    }

    // ------------------------------------------------------------------------------------
    // VOP3P
    // ------------------------------------------------------------------------------------

    /// `v_fma_mix_f32` / `v_fma_mixlo_f16` / `v_fma_mixhi_f16`. `mods` is
    /// `[op_sel, op_sel_hi, neg_lo, neg_hi]`: for these ops `op_sel_hi[i]` marks source `i`
    /// as `f16` (taken from the half named by `op_sel[i]`), `neg_lo[i]` negates it and
    /// `neg_hi[i]` takes its absolute value.
    #[allow(clippy::too_many_arguments)]
    fn emit_vop3p(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: Vop3pOp,
        vdst: u8,
        srcs: [Operand; 3],
        clamp: bool,
        mods: [u8; 4],
    ) -> Result<(), EmitError> {
        if !op.is_fma_mix() {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let [op_sel, op_sel_hi, neg, abs] = mods;
        let mut f = [0u32; 3];
        for (k, slot) in f.iter_mut().enumerate() {
            let bit = 1u8 << k;
            let val = if op_sel_hi & bit != 0 {
                // f16 source: UnpackHalf2x16 component 0 = low half, 1 = high half.
                let raw = self.read_operand_u32(srcs[k]);
                let v2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[raw]);
                let r = self.id();
                self.body.push(inst(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_f32, r, v2, u32::from(op_sel & bit != 0)],
                ));
                r
            } else {
                if op_sel & bit != 0 {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                self.read_operand_f32(srcs[k])
            };
            *slot = self.apply_fp_mods(val, abs & bit != 0, neg & bit != 0);
        }
        let mut fr = self.glsl(self.ty_f32, GLSL_FMA, &[f[0], f[1], f[2]]);
        if clamp {
            let c0 = self.const_f32(0.0);
            let c1 = self.const_f32(1.0);
            fr = self.glsl(self.ty_f32, GLSL_NCLAMP, &[fr, c0, c1]);
        }
        self.emit_fp_verify(fr, pc_bytes);
        if op == Vop3pOp::FmaMixF32 {
            self.write_vgpr_f32_masked(vdst, fr);
            return Ok(());
        }
        let out = {
            let f0 = self.const_f32(0.0);
            let v2 = self.id();
            self.body
                .push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v2f32, v2, fr, f0]));
            let packed = self.glsl(self.ty_u32, GLSL_PACK_HALF_2X16, &[v2]);
            let h = self.u32_and_const(packed, 0xFFFF);
            let old = self.read_vgpr(vdst);
            if op == Vop3pOp::FmaMixloF16 {
                let keep = self.u32_and_const(old, 0xFFFF_0000);
                self.op2(OP_BITWISE_OR, self.ty_u32, keep, h)
            } else {
                let keep = self.u32_and_const(old, 0x0000_FFFF);
                let c16 = self.const_u32(16);
                let hi = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, h, c16);
                self.op2(OP_BITWISE_OR, self.ty_u32, keep, hi)
            }
        };
        self.write_vgpr_masked(vdst, out);
        Ok(())
    }
}
