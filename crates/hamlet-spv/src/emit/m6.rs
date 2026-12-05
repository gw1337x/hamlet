//! Milestone 6 phase 2B lowerings: VOP3 `op_sel` and the 16-bit VALU (f16 math through
//! `f32` with one rounding back to `f16`, no `Float16` / `Int16` capability), packed
//! `v_pk_*` math, the remaining f16 / bit-manipulation VOP1 ops, the full DS set (64/96/128-bit
//! accesses, two-address strides, atomics, `ds_append`), buffer atomics and `d16` buffer
//! formats.
//!
//! All register values stay `u32`. gfx10 16-bit results preserve the other half of `vdst`.

use super::*;
use hamlet_rdna::{Ds2Op, MubufAtomicOp, Vop2KOp, Vop3pOp};

/// The four VOP3 source/destination forms a 16-bit lowering can come from.
#[derive(Clone, Copy)]
enum Alu16 {
    V1(VectorAlu1Op),
    V2(VectorAlu2Op),
    V3(VectorAlu3Op),
    V2k(Vop2KOp, u32),
}

/// A 16-bit-capable VALU instruction, flattened.
struct Alu16Inst {
    op: Alu16,
    vdst: u8,
    srcs: [Operand; 3],
    clamp: bool,
    abs: u8,
    neg: u8,
}

fn flatten16(inst: &Inst) -> Option<Alu16Inst> {
    let zero = Operand::InlineInt(0);
    Some(match *inst {
        Inst::Vop1 { op, vdst, src0 } => Alu16Inst {
            op: Alu16::V1(op),
            vdst,
            srcs: [src0, zero, zero],
            clamp: false,
            abs: 0,
            neg: 0,
        },
        Inst::Vop3Vop1 {
            op,
            vdst,
            src0,
            clamp,
            abs,
            neg,
        } => Alu16Inst {
            op: Alu16::V1(op),
            vdst,
            srcs: [src0, zero, zero],
            clamp,
            abs: u8::from(abs),
            neg: u8::from(neg),
        },
        Inst::Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
        } => Alu16Inst {
            op: Alu16::V2(op),
            vdst,
            srcs: [src0, Operand::Vgpr(vsrc1), zero],
            clamp: false,
            abs: 0,
            neg: 0,
        },
        Inst::Vop3Vop2 {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            abs_mask,
            neg_mask,
        } => Alu16Inst {
            op: Alu16::V2(op),
            vdst,
            srcs: [src0, src1, src2],
            clamp,
            abs: abs_mask,
            neg: neg_mask,
        },
        Inst::Vop3 {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            abs_mask,
            neg_mask,
        } => Alu16Inst {
            op: Alu16::V3(op),
            vdst,
            srcs: [src0, src1, src2],
            clamp,
            abs: abs_mask,
            neg: neg_mask,
        },
        Inst::Vop2K {
            op,
            vdst,
            src0,
            vsrc1,
            k,
        } => Alu16Inst {
            op: Alu16::V2k(op, k),
            vdst,
            srcs: [src0, Operand::Vgpr(vsrc1), zero],
            clamp: false,
            abs: 0,
            neg: 0,
        },
        _ => return None,
    })
}

/// Is `inst` routed through the 16-bit lowering (with `op_sel == 0`)?
fn is_alu16(inst: &Inst) -> bool {
    use VectorAlu1Op as V1;
    match *inst {
        Inst::Vop1 { op, .. } => op.is_f16() || vop1_m6_32(op),
        Inst::Vop3Vop1 {
            op,
            clamp,
            abs,
            neg,
            ..
        } => {
            op.is_f16()
                || vop1_m6_32(op)
                || (op == V1::CvtF32F16 && (abs || neg))
                || (op == V1::CvtF16F32 && clamp)
        }
        Inst::Vop2 { op, .. } | Inst::Vop3Vop2 { op, .. } => op.is_f16(),
        Inst::Vop3 { op, .. } => op.takes_op_sel() || vop3_m6_32(op),
        Inst::Vop2K { op, .. } => op.is_f16(),
        _ => false,
    }
}

/// 32-bit VOP1 ops lowered here (no 16-bit operand).
fn vop1_m6_32(op: VectorAlu1Op) -> bool {
    use VectorAlu1Op::*;
    matches!(op, CvtOffF32I4 | FfbhI32 | FrexpExpI32F32 | FrexpMantF32 | SatPkU8I16)
}

/// 32-bit VOP3 ops lowered here.
fn vop3_m6_32(op: VectorAlu3Op) -> bool {
    use VectorAlu3Op::*;
    matches!(
        op,
        WritelaneB32
            | CubeidF32
            | CubescF32
            | CubetcF32
            | CubemaF32
            | DivFixupF32
            | LerpU8
            | SadU8
            | SadHiU8
            | SadU16
            | SadU32
            | CvtPkU8F32
            | CvtPknormI16F32
            | CvtPknormU16F32
            | CvtPkU16U32
            | CvtPkI16I32
            | MadLegacyF32
            | MullitF32
    )
}

/// f16 operand classes of a source: `F` = f16 (abs/neg flip the f16 sign), `H` = 16-bit
/// integer, `W` = full 32-bit value (f32 modifiers), `N` = unused.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Src {
    F,
    H,
    W,
    Wf,
    N,
}

/// `(source classes, result is 16 bits)` of a 16-bit-capable op.
fn shape16(op: Alu16) -> ([Src; 3], bool) {
    use Src::*;
    use VectorAlu1Op as V1;
    use VectorAlu2Op as V2;
    use VectorAlu3Op as V3;
    match op {
        Alu16::V1(o) => match o {
            V1::CvtF32F16 => ([F, N, N], false),
            V1::CvtF16F32 => ([Wf, N, N], true),
            V1::CvtF16U16 | V1::CvtF16I16 | V1::SatPkU8I16 => ([H, N, N], true),
            V1::CvtOffF32I4 | V1::FfbhI32 => ([W, N, N], false),
            V1::FrexpExpI32F32 | V1::FrexpMantF32 => ([Wf, N, N], false),
            _ => ([F, N, N], true),
        },
        Alu16::V2(o) => match o {
            V2::LdexpF16 => ([F, H, N], true),
            V2::PkFmacF16 => ([W, W, N], false),
            _ => ([F, F, N], true),
        },
        Alu16::V2k(..) => ([F, F, N], true),
        Alu16::V3(o) => match o {
            V3::PackB32F16 | V3::CvtPknormI16F16 | V3::CvtPknormU16F16 => ([F, F, N], false),
            V3::FmaF16 | V3::Min3F16 | V3::Max3F16 | V3::Med3F16 | V3::DivFixupF16 => {
                ([F, F, F], true)
            }
            V3::MadU32U16 | V3::MadI32I16 => ([H, H, W], false),
            V3::MadU16 | V3::MadI16 => ([H, H, H], true),
            V3::Min3I16 | V3::Min3U16 | V3::Max3I16 | V3::Max3U16 | V3::Med3I16 | V3::Med3U16 => {
                ([H, H, H], true)
            }
            o if o.is_16bit_int() => ([H, H, N], true),
            V3::WritelaneB32 => ([W, W, N], false),
            V3::CubeidF32
            | V3::CubescF32
            | V3::CubetcF32
            | V3::CubemaF32
            | V3::DivFixupF32
            | V3::MadLegacyF32
            | V3::MullitF32 => ([Wf, Wf, Wf], false),
            V3::CvtPkU8F32 => ([Wf, W, W], false),
            V3::CvtPknormI16F32 | V3::CvtPknormU16F32 => ([Wf, Wf, N], false),
            _ => ([W, W, W], false),
        },
    }
}

/// `f16` bit pattern of an `f32` constant (round to nearest even), as RDNA 2 does for
/// inline float constants of 16-bit operands.
fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && (r & 1) != 0) {
            r += 1;
        }
        return sign | r as u16;
    }
    let rem = man & 0x1FFF;
    let mut r = ((e as u32) << 10) | (man >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) != 0) {
        r += 1;
    }
    sign | r as u16
}

impl SpvBuilder {
    /// Lower `inst_ref` if it is a phase 2B form; `Ok(false)` hands it to the older paths.
    pub(super) fn emit_inst_m6(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
    ) -> Result<bool, EmitError> {
        match *inst_ref {
            Inst::Vop3OpSel { op_sel, ref inst } => {
                self.emit_alu16(pc_bytes, inst_ref, inst, op_sel, 0)?
            }
            Inst::Vop3Omod { omod, ref inst } => match **inst {
                Inst::Vop3OpSel { op_sel, ref inst } => {
                    self.emit_alu16(pc_bytes, inst_ref, inst, op_sel, omod)?
                }
                ref inner if is_alu16(inner) => {
                    self.emit_alu16(pc_bytes, inst_ref, inner, 0, omod)?
                }
                _ => return Ok(false),
            },
            ref i if is_alu16(i) => self.emit_alu16(pc_bytes, inst_ref, i, 0, 0)?,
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
            } if !op.is_fma_mix() => self.emit_vop3p_packed(
                pc_bytes,
                inst_ref,
                op,
                vdst,
                [src0, src1, src2],
                clamp,
                [op_sel, op_sel_hi, neg_lo, neg_hi],
            )?,
            Inst::Ds {
                op,
                vdst,
                addr,
                data0,
                offset0,
                offset1,
            } if !matches!(
                op,
                DsOp::WriteB32
                    | DsOp::ReadB32
                    | DsOp::AddU32
                    | DsOp::AddRtnU32
                    | DsOp::BpermuteB32
                    | DsOp::SwizzleB32
            ) =>
            {
                let off = ((offset1 as u32) << 8) | offset0 as u32;
                self.emit_ds_m6(op, vdst, addr, data0, off)
            }
            Inst::Ds2 {
                op: Ds2Op::CmpstRtnB32,
                vdst,
                addr,
                data0,
                data1,
                offset0,
                offset1,
            } => {
                let off = ((offset1 as u32) << 8) | offset0 as u32;
                self.emit_ds_cmpst(vdst, addr, data0, data1, off);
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
                ..
            } => self.emit_mubuf_atomic(op, vdata, vaddr, srsrc, soffset, offset, offen, idxen, glc),
            Inst::Vop3Interp {
                op,
                vdst,
                attr,
                attrchan,
                high,
                src2,
                clamp,
                op_sel,
                ..
            } => self.emit_vop3_interp(
                pc_bytes, inst_ref, op, vdst, attr, attrchan, high, src2, clamp, op_sel,
            )?,
            // SPIR-V has no run-time float-mode register: the shader keeps the module's
            // float controls (recorded as a fidelity gap, not an error).
            Inst::SetregImm32 { simm16, .. } => {
                // 1 = MODE (float round / denorm modes); 20 / 21 = FLAT_SCR_LO / HI (the
                // flat-scratch base: no instruction Hamlet lowers addresses scratch).
                let (id, _, _) = Inst::hwreg_fields(simm16);
                if !matches!(id, 1 | 20 | 21) {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
            }
            Inst::Vop3Vop2 {
                op:
                    op @ (VectorAlu2Op::AddNcU32 | VectorAlu2Op::SubNcU32 | VectorAlu2Op::SubrevNcU32),
                vdst,
                src0,
                src1,
                clamp: true,
                abs_mask: 0,
                neg_mask: 0,
                ..
            } => {
                let a = self.read_operand_u32(src0);
                let b = self.read_operand_u32(src1);
                let r = self.add_sub_u32_sat(op, a, b);
                self.write_vgpr_masked(vdst, r);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ------------------------------------------------------------------------------------
    // 16-bit helpers
    // ------------------------------------------------------------------------------------

    pub(super) fn f16_to_f32(&mut self, x: u32) -> u32 {
        let v2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[x]);
        let r = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, r, v2, 0]));
        r
    }

    /// `f32` -> `f16` bits in `[15:0]` (upper half zero), round to nearest even.
    pub(super) fn f32_to_f16(&mut self, f: u32) -> u32 {
        let f0 = self.const_f32(0.0);
        let v2 = self.id();
        self.body
            .push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v2f32, v2, f, f0]));
        let packed = self.glsl(self.ty_u32, GLSL_PACK_HALF_2X16, &[v2]);
        self.u32_and_const(packed, 0xFFFF)
    }

    pub(super) fn bfi(&mut self, base: u32, ins: u32, offset: u32, count: u32) -> u32 {
        let o = self.const_u32(offset);
        let c = self.const_u32(count);
        let r = self.id();
        self.body.push(inst(
            OP_BIT_FIELD_INSERT,
            &[self.ty_u32, r, base, ins, o, c],
        ));
        r
    }

    pub(super) fn bfx(&mut self, v: u32, offset: u32, count: u32, signed: bool) -> u32 {
        let o = self.const_u32(offset);
        let c = self.const_u32(count);
        let r = self.id();
        let opcode = if signed {
            OP_BIT_FIELD_S_EXTRACT
        } else {
            OP_BIT_FIELD_U_EXTRACT
        };
        self.body.push(inst(opcode, &[self.ty_u32, r, v, o, c]));
        r
    }

    /// Dynamic-offset variant of [`Self::bfx`] (`offset` is an id).
    fn bfx_dyn(&mut self, v: u32, offset: u32, count: u32, signed: bool) -> u32 {
        let c = self.const_u32(count);
        let r = self.id();
        let opcode = if signed {
            OP_BIT_FIELD_S_EXTRACT
        } else {
            OP_BIT_FIELD_U_EXTRACT
        };
        self.body.push(inst(opcode, &[self.ty_u32, r, v, offset, c]));
        r
    }

    /// 16-bit source value in bits `[15:0]` (upper bits unspecified for `F` / `H`).
    /// Inline float constants of f16 operands are the f16 encoding of the constant.
    fn read_src16(&mut self, op: Operand, hi: bool, class: Src) -> u32 {
        if class == Src::F
            && let Operand::InlineFloat(bits) = op
        {
            return self.const_u32(f32_to_f16_bits(f32::from_bits(bits)) as u32);
        }
        let raw = self.read_operand_u32(op);
        if hi && matches!(class, Src::F | Src::H) {
            let c16 = self.const_u32(16);
            self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c16)
        } else {
            raw
        }
    }

    /// f16 source modifiers on the low half.
    pub(super) fn f16_mods(&mut self, v: u32, abs: bool, neg: bool) -> u32 {
        let v = if abs {
            self.u32_and_const(v, 0xFFFF_7FFF)
        } else {
            v
        };
        if neg {
            let c = self.const_u32(0x8000);
            self.op2(OP_BITWISE_XOR, self.ty_u32, v, c)
        } else {
            v
        }
    }

    fn u16_of(&mut self, v: u32) -> u32 {
        self.u32_and_const(v, 0xFFFF)
    }

    fn i16_of(&mut self, v: u32) -> u32 {
        self.bfx(v, 0, 16, true)
    }

    fn fclamp01(&mut self, f: u32) -> u32 {
        let c0 = self.const_f32(0.0);
        let c1 = self.const_f32(1.0);
        self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, c0, c1])
    }

    /// f32 result `f` -> f16 bits, with VOP3 `omod` / `clamp` applied first.
    fn finish_f16(&mut self, f: u32, omod: u8, clamp: bool) -> u32 {
        let f = match omod & 3 {
            0 => f,
            m => {
                let s = self.const_f32([1.0, 2.0, 4.0, 0.5][m as usize]);
                self.op2(OP_F_MUL, self.ty_f32, f, s)
            }
        };
        let f = if clamp { self.fclamp01(f) } else { f };
        self.f32_to_f16(f)
    }

    fn med3(&mut self, ty: u32, lo: u32, hi: u32, a: u32, b: u32, c: u32) -> u32 {
        let mn = self.glsl(ty, lo, &[a, b]);
        let mx = self.glsl(ty, hi, &[a, b]);
        let t = self.glsl(ty, lo, &[mx, c]);
        self.glsl(ty, hi, &[mn, t])
    }

    /// `round(clamp(f, lo, 1) * scale)` as a 16-bit two's-complement field.
    fn norm16(&mut self, f: u32, signed: bool) -> u32 {
        let lo = self.const_f32(if signed { -1.0 } else { 0.0 });
        let one = self.const_f32(1.0);
        let c = self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, lo, one]);
        let s = self.const_f32(if signed { 32767.0 } else { 65535.0 });
        let m = self.op2(OP_F_MUL, self.ty_f32, c, s);
        let r = self.glsl(self.ty_f32, GLSL_ROUND_EVEN, &[m]);
        let i = if signed {
            self.op1(OP_CONVERT_F_TO_S, self.ty_u32, r)
        } else {
            self.op1(OP_CONVERT_F_TO_U, self.ty_u32, r)
        };
        self.u32_and_const(i, 0xFFFF)
    }

    /// Saturating `f32` -> 16-bit integer conversion (NaN -> 0).
    fn f32_to_int16_sat(&mut self, f: u32, signed: bool) -> u32 {
        let (lo, hi) = if signed {
            (-32768.0, 32767.0)
        } else {
            (0.0, 65535.0)
        };
        let clo = self.const_f32(lo);
        let chi = self.const_f32(hi);
        let c = self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, clo, chi]);
        let i = if signed {
            self.op1(OP_CONVERT_F_TO_S, self.ty_u32, c)
        } else {
            self.op1(OP_CONVERT_F_TO_U, self.ty_u32, c)
        };
        let nan = self.op1(OP_IS_NAN, self.ty_bool, f);
        let z = self.const_u32(0);
        let r = self.select(self.ty_u32, nan, z, i);
        self.u32_and_const(r, 0xFFFF)
    }

    /// `v_frexp_mant_f32` (`exp = false`) / `v_frexp_exp_i32_f32` (`exp = true`) on raw
    /// `f32` bits. Zero, Inf and NaN give `x` (mantissa) and `0` (exponent).
    fn frexp_f32(&mut self, bits: u32, exp: bool) -> u32 {
        let f = self.bitcast_f32(bits);
        let e_field = self.bfx(bits, 23, 8, false);
        let c0 = self.const_u32(0);
        let denorm = self.op2(OP_I_EQUAL, self.ty_bool, e_field, c0);
        // Scale denormals into the normal range first (exact).
        let scale = self.const_f32(4_294_967_296.0);
        let scaled = self.op2(OP_F_MUL, self.ty_f32, f, scale);
        let sbits = self.bitcast_u32(scaled);
        let nb = self.select(self.ty_u32, denorm, sbits, bits);
        let ne = self.bfx(nb, 23, 8, false);
        let inf = self.op1(OP_IS_INF, self.ty_bool, f);
        let nan = self.op1(OP_IS_NAN, self.ty_bool, f);
        let special0 = self.op2(OP_LOGICAL_OR, self.ty_bool, inf, nan);
        let zero_f = self.const_f32(0.0);
        let is_zero = self.op2(OP_F_ORD_EQUAL, self.ty_bool, f, zero_f);
        let special = self.op2(OP_LOGICAL_OR, self.ty_bool, special0, is_zero);
        if exp {
            let c126 = self.const_u32(126);
            let e = self.op2(OP_I_SUB, self.ty_u32, ne, c126);
            let c32 = self.const_u32(32);
            let e_dn = self.op2(OP_I_SUB, self.ty_u32, e, c32);
            let e = self.select(self.ty_u32, denorm, e_dn, e);
            self.select(self.ty_u32, special, c0, e)
        } else {
            let keep = self.u32_and_const(nb, 0x807F_FFFF);
            let c = self.const_u32(0x3F00_0000);
            let m = self.op2(OP_BITWISE_OR, self.ty_u32, keep, c);
            self.select(self.ty_u32, special, bits, m)
        }
    }

    /// `v_div_fixup_f32` on `f32` values: `q` = quotient, `d` = denominator, `n` = numerator.
    fn div_fixup(&mut self, q: u32, d: u32, n: u32) -> u32 {
        let nan_d = self.op1(OP_IS_NAN, self.ty_bool, d);
        let nan_n = self.op1(OP_IS_NAN, self.ty_bool, n);
        let inf_d = self.op1(OP_IS_INF, self.ty_bool, d);
        let inf_n = self.op1(OP_IS_INF, self.ty_bool, n);
        let z = self.const_f32(0.0);
        let zero_d = self.op2(OP_F_ORD_EQUAL, self.ty_bool, d, z);
        let zero_n = self.op2(OP_F_ORD_EQUAL, self.ty_bool, n, z);
        let db = self.bitcast_u32(d);
        let nb = self.bitcast_u32(n);
        let sx = self.op2(OP_BITWISE_XOR, self.ty_u32, db, nb);
        let sign = self.u32_and_const(sx, 0x8000_0000);
        let inf_bits = self.const_u32(0x7F80_0000);
        let sinf = self.op2(OP_BITWISE_OR, self.ty_u32, sign, inf_bits);
        let signed_inf = self.bitcast_f32(sinf);
        let signed_zero = self.bitcast_f32(sign);
        let qnan = self.const_f32(f32::from_bits(0x7FC0_0000));
        let any_nan = self.op2(OP_LOGICAL_OR, self.ty_bool, nan_d, nan_n);
        let zz = self.op2(OP_LOGICAL_AND, self.ty_bool, zero_d, zero_n);
        let ii = self.op2(OP_LOGICAL_AND, self.ty_bool, inf_d, inf_n);
        let invalid0 = self.op2(OP_LOGICAL_OR, self.ty_bool, any_nan, zz);
        let invalid = self.op2(OP_LOGICAL_OR, self.ty_bool, invalid0, ii);
        let to_inf = self.op2(OP_LOGICAL_OR, self.ty_bool, zero_d, inf_n);
        let to_zero = self.op2(OP_LOGICAL_OR, self.ty_bool, inf_d, zero_n);
        let r = self.select(self.ty_f32, to_zero, signed_zero, q);
        let r = self.select(self.ty_f32, to_inf, signed_inf, r);
        self.select(self.ty_f32, invalid, qnan, r)
    }

    /// One `f32` operation of a VOP1 f16 op (`a` = `f32` value).
    fn f16_vop1_f32(&mut self, op: VectorAlu1Op, a: u32, vdst: u8, pc_bytes: u32) -> u32 {
        use VectorAlu1Op::*;
        let base = match op {
            RcpF16 => RcpF32,
            SqrtF16 => SqrtF32,
            RsqF16 => RsqF32,
            LogF16 => LogF32,
            ExpF16 => ExpF32,
            FloorF16 => FloorF32,
            CeilF16 => CeilF32,
            TruncF16 => TruncF32,
            RndneF16 => RndneF32,
            FractF16 => FractF32,
            SinF16 => SinF32,
            CosF16 => CosF32,
            _ => unreachable!("not a unary f16 math op"),
        };
        let bits = self.bitcast_u32(a);
        let r = self.valu1(base, bits, vdst, pc_bytes);
        self.bitcast_f32(r)
    }

    // ------------------------------------------------------------------------------------
    // 16-bit / op_sel VALU
    // ------------------------------------------------------------------------------------

    /// Lower a VOP1 / VOP2 / VOP3 instruction with 16-bit operands (`op_sel` bit `k` <
    /// 3 = source `k` high half, bit 3 = 16-bit result into `vdst[31:16]`), or one of the
    /// 32-bit ops this module adds.
    fn emit_alu16(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        inner: &Inst,
        op_sel: u8,
        omod: u8,
    ) -> Result<(), EmitError> {
        use VectorAlu1Op as V1;

        use VectorAlu3Op as V3;
        let Some(i) = flatten16(inner) else {
            return Err(unimplemented(pc_bytes, inst_ref));
        };
        let (classes, res16) = shape16(i.op);
        if let Alu16::V3(VectorAlu3Op::WritelaneB32) = i.op {
            // v_writelane_b32 vdst, s0, lane: only lane `s1 & 63` is written, ignoring EXEC.
            let val = self.read_operand_u32(i.srcs[0]);
            if let Some(shadow) = self.spill_shadow(i.vdst, i.srcs[1]) {
                // Single-lane spill slot (R5): lane k >= 1 lives in its own shadow.
                self.store_var(shadow, val);
                return Ok(());
            }
            let lane = self.read_operand_u32(i.srcs[1]);
            let sel = self.u32_and_const(lane, if self.wave32 { 31 } else { 63 });
            let me = self.op2(OP_I_EQUAL, self.ty_bool, self.val_lane_id, sel);
            let old = self.read_vgpr(i.vdst);
            let r = self.select(self.ty_u32, me, val, old);
            // Not `set_vgpr_direct`: one lane only, so the replica shadows stay as they are.
            if let Some(&var) = self.vgpr_vars.get(&i.vdst) {
                self.store_var(var, r);
            }
            return Ok(());
        }
        // Read every source before any write (vdst may alias a source).
        let mut v = [0u32; 3];
        for k in 0..3 {
            let class = classes[k];
            if class == Src::N {
                continue;
            }
            let hi = op_sel & (1 << k) != 0;
            let raw = self.read_src16(i.srcs[k], hi, class);
            let (abs, neg) = (i.abs & (1 << k) != 0, i.neg & (1 << k) != 0);
            v[k] = match class {
                Src::F => self.f16_mods(raw, abs, neg),
                Src::Wf => self.apply_bit_mods(raw, abs, neg),
                _ => {
                    if abs || neg {
                        return Err(unimplemented(pc_bytes, inst_ref));
                    }
                    raw
                }
            };
        }
        let float_dst = match i.op {
            Alu16::V1(o) => o.is_f16() && !matches!(o, V1::CvtU16F16 | V1::CvtI16F16
                | V1::FrexpExpI16F16 | V1::CvtNormI16F16 | V1::CvtNormU16F16 | V1::SatPkU8I16)
                || o == V1::CvtF16F32
                || o == V1::CvtF32F16
                || o == V1::CvtOffF32I4
                || o == V1::FrexpMantF32,
            Alu16::V2(_) | Alu16::V2k(..) => true,
            Alu16::V3(o) => o.is_f16() && o != V3::PackB32F16 && o != V3::CvtPknormI16F16
                && o != V3::CvtPknormU16F16
                || o.is_f32(),
        };
        if (omod != 0 || i.clamp) && !float_dst && !matches!(i.op, Alu16::V3(o) if o.is_16bit_int())
        {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let r = self.alu16_compute(pc_bytes, inst_ref, &i, v, op_sel, omod)?;
        if res16 {
            let old = self.read_vgpr(i.vdst);
            let merged = self.bfi(old, r, if op_sel & 8 != 0 { 16 } else { 0 }, 16);
            self.write_vgpr_masked(i.vdst, merged);
        } else {
            self.write_vgpr_masked(i.vdst, r);
        }
        Ok(())
    }

    /// The arithmetic of a 16-bit-capable op on source values  (after half selects and
    /// modifiers). 16-bit results come back in bits `[15:0]`.
    fn alu16_compute(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        i: &Alu16Inst,
        v: [u32; 3],
        op_sel: u8,
        omod: u8,
    ) -> Result<u32, EmitError> {
        use VectorAlu1Op as V1;
        use VectorAlu2Op as V2;
        let f = |s: &mut Self, x: u32| s.f16_to_f32(x);
        Ok(match i.op {
            Alu16::V1(op) => match op {
                V1::CvtF32F16 => {
                    let x = f(self, v[0]);
                    let b = self.bitcast_u32(x);
                    self.finish_f32_bits(b, omod, i.clamp)
                }
                V1::CvtF16F32 => {
                    let x = self.bitcast_f32(v[0]);
                    self.finish_f16(x, omod, i.clamp)
                }
                V1::CvtF16U16 | V1::CvtF16I16 => {
                    let x = if op == V1::CvtF16I16 {
                        let s = self.i16_of(v[0]);
                        self.op1(OP_CONVERT_S_TO_F, self.ty_f32, s)
                    } else {
                        let u = self.u16_of(v[0]);
                        self.op1(OP_CONVERT_U_TO_F, self.ty_f32, u)
                    };
                    self.finish_f16(x, omod, i.clamp)
                }
                V1::CvtU16F16 | V1::CvtI16F16 => {
                    let x = f(self, v[0]);
                    self.f32_to_int16_sat(x, op == V1::CvtI16F16)
                }
                V1::CvtNormI16F16 | V1::CvtNormU16F16 => {
                    let x = f(self, v[0]);
                    self.norm16(x, op == V1::CvtNormI16F16)
                }
                V1::FrexpMantF16 | V1::FrexpExpI16F16 => {
                    let x = f(self, v[0]);
                    let bits = self.bitcast_u32(x);
                    if op == V1::FrexpMantF16 {
                        let m = self.frexp_f32(bits, false);
                        let mf = self.bitcast_f32(m);
                        self.finish_f16(mf, omod, i.clamp)
                    } else {
                        let e = self.frexp_f32(bits, true);
                        self.u32_and_const(e, 0xFFFF)
                    }
                }
                V1::SatPkU8I16 => {
                    let lo = self.i16_of(v[0]);
                    let hi = self.bfx(v[0], 16, 16, true);
                    let c0 = self.const_u32(0);
                    let c255 = self.const_u32(255);
                    let lo = self.glsl(self.ty_u32, GLSL_SCLAMP, &[lo, c0, c255]);
                    let hi = self.glsl(self.ty_u32, GLSL_SCLAMP, &[hi, c0, c255]);
                    self.bfi(lo, hi, 8, 8)
                }
                V1::CvtOffF32I4 => {
                    let n = self.bfx(v[0], 0, 4, true);
                    let fl = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, n);
                    let s = self.const_f32(0.0625);
                    let m = self.op2(OP_F_MUL, self.ty_f32, fl, s);
                    let b = self.bitcast_u32(m);
                    self.finish_f32_bits(b, omod, i.clamp)
                }
                V1::FfbhI32 => {
                    let msb = self.glsl(self.ty_u32, GLSL_FIND_SMSB, &[v[0]]);
                    let neg1 = self.const_u32(u32::MAX);
                    let none = self.op2(OP_I_EQUAL, self.ty_bool, msb, neg1);
                    let c31 = self.const_u32(31);
                    let pos = self.op2(OP_I_SUB, self.ty_u32, c31, msb);
                    self.select(self.ty_u32, none, neg1, pos)
                }
                V1::FrexpExpI32F32 => self.frexp_f32(v[0], true),
                V1::FrexpMantF32 => {
                    let m = self.frexp_f32(v[0], false);
                    self.finish_f32_bits(m, omod, i.clamp)
                }
                _ if op.is_f16() => {
                    let x = f(self, v[0]);
                    let y = self.f16_vop1_f32(op, x, i.vdst, pc_bytes);
                    self.finish_f16(y, omod, i.clamp)
                }
                _ => return Err(unimplemented(pc_bytes, inst_ref)),
            },
            Alu16::V2(op) => {
                if op == V2::PkFmacF16 {
                    let d = self.read_vgpr(i.vdst);
                    let mut halves = [0u32; 2];
                    for (h, slot) in halves.iter_mut().enumerate() {
                        let sh = 16 * h as u32;
                        let a = self.bfx(v[0], sh, 16, false);
                        let b = self.bfx(v[1], sh, 16, false);
                        let c = self.bfx(d, sh, 16, false);
                        let (fa, fb, fc) = (f(self, a), f(self, b), f(self, c));
                        let r = self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fc]);
                        *slot = self.finish_f16(r, 0, i.clamp);
                    }
                    self.bfi(halves[0], halves[1], 16, 16)
                } else {
                    let fa = f(self, v[0]);
                    let y = match op {
                        V2::LdexpF16 => {
                            let e = self.i16_of(v[1]);
                            self.glsl(self.ty_f32, GLSL_LDEXP, &[fa, e])
                        }
                        V2::FmacF16 => {
                            let fb = f(self, v[1]);
                            let d = self.read_vgpr(i.vdst);
                            let hi = op_sel & 8 != 0;
                            let dh = if hi { self.bfx(d, 16, 16, false) } else { d };
                            let fd = f(self, dh);
                            self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fd])
                        }
                        _ => {
                            let fb = f(self, v[1]);
                            match op {
                                V2::AddF16 => self.op2(OP_F_ADD, self.ty_f32, fa, fb),
                                V2::SubF16 => self.op2(OP_F_SUB, self.ty_f32, fa, fb),
                                V2::SubrevF16 => self.op2(OP_F_SUB, self.ty_f32, fb, fa),
                                V2::MulF16 => self.op2(OP_F_MUL, self.ty_f32, fa, fb),
                                V2::MaxF16 => self.glsl(self.ty_f32, GLSL_NMAX, &[fa, fb]),
                                V2::MinF16 => self.glsl(self.ty_f32, GLSL_NMIN, &[fa, fb]),
                                _ => return Err(unimplemented(pc_bytes, inst_ref)),
                            }
                        }
                    };
                    self.finish_f16(y, omod, i.clamp)
                }
            }
            Alu16::V2k(op, k) => {
                let fa = f(self, v[0]);
                let fb = f(self, v[1]);
                let kk = self.const_u32(k & 0xFFFF);
                let fk = f(self, kk);
                let y = if op.k_is_multiplier() {
                    self.glsl(self.ty_f32, GLSL_FMA, &[fa, fk, fb])
                } else {
                    self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fk])
                };
                self.finish_f16(y, 0, false)
            }
            Alu16::V3(op) => self.alu16_vop3(pc_bytes, inst_ref, op, &i, v, omod)?,
        })
    }

    fn alu16_vop3(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VectorAlu3Op,
        i: &Alu16Inst,
        v: [u32; 3],
        omod: u8,
    ) -> Result<u32, EmitError> {
        use VectorAlu3Op::*;
        let clamp = i.clamp;
        Ok(match op {
            PackB32F16 => {
                let lo = self.u16_of(v[0]);
                self.bfi(lo, v[1], 16, 16)
            }
            CvtPknormI16F16 | CvtPknormU16F16 => {
                let s = op == CvtPknormI16F16;
                let fa = self.f16_to_f32(v[0]);
                let fb = self.f16_to_f32(v[1]);
                let lo = self.norm16(fa, s);
                let hi = self.norm16(fb, s);
                self.bfi(lo, hi, 16, 16)
            }
            FmaF16 | Min3F16 | Max3F16 | Med3F16 | DivFixupF16 => {
                let fa = self.f16_to_f32(v[0]);
                let fb = self.f16_to_f32(v[1]);
                let fc = self.f16_to_f32(v[2]);
                let y = match op {
                    FmaF16 => self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fc]),
                    Min3F16 => {
                        let t = self.glsl(self.ty_f32, GLSL_NMIN, &[fa, fb]);
                        self.glsl(self.ty_f32, GLSL_NMIN, &[t, fc])
                    }
                    Max3F16 => {
                        let t = self.glsl(self.ty_f32, GLSL_NMAX, &[fa, fb]);
                        self.glsl(self.ty_f32, GLSL_NMAX, &[t, fc])
                    }
                    Med3F16 => self.med3(self.ty_f32, GLSL_NMIN, GLSL_NMAX, fa, fb, fc),
                    _ => self.div_fixup(fa, fb, fc),
                };
                self.finish_f16(y, omod, clamp)
            }
            MadU32U16 | MadI32I16 => {
                let s = op == MadI32I16;
                let (a, b) = if s {
                    (self.i16_of(v[0]), self.i16_of(v[1]))
                } else {
                    (self.u16_of(v[0]), self.u16_of(v[1]))
                };
                let p = self.op2(OP_I_MUL, self.ty_u32, a, b);
                if !clamp {
                    self.op2(OP_I_ADD, self.ty_u32, p, v[2])
                } else {
                    // Saturate the 33-bit sum.
                    let conv = if s { OP_S_CONVERT } else { OP_U_CONVERT };
                    let p64 = self.op1(conv, self.ty_u64, p);
                    let c64 = self.op1(conv, self.ty_u64, v[2]);
                    let sum = self.op2(OP_I_ADD, self.ty_u64, p64, c64);
                    let r = if s {
                        let lo = self.const_u64(i32::MIN as i64 as u64);
                        let hi = self.const_u64(i32::MAX as u64);
                        self.glsl(self.ty_u64, GLSL_SCLAMP, &[sum, lo, hi])
                    } else {
                        let hi = self.const_u64(u32::MAX as u64);
                        self.glsl(self.ty_u64, GLSL_UMIN, &[sum, hi])
                    };
                    self.u64_lo(r)
                }
            }
            MadU16 | MadI16 => {
                let s = op == MadI16;
                let (a, b, c) = if s {
                    (self.i16_of(v[0]), self.i16_of(v[1]), self.i16_of(v[2]))
                } else {
                    (self.u16_of(v[0]), self.u16_of(v[1]), self.u16_of(v[2]))
                };
                let p = self.op2(OP_I_MUL, self.ty_u32, a, b);
                let r = self.op2(OP_I_ADD, self.ty_u32, p, c);
                self.sat16(r, s, clamp, false)
            }
            AddNcU16 | SubNcU16 | MulLoU16 | AddNcI16 | SubNcI16 => {
                let s = matches!(op, AddNcI16 | SubNcI16);
                let (a, b) = if s {
                    (self.i16_of(v[0]), self.i16_of(v[1]))
                } else {
                    (self.u16_of(v[0]), self.u16_of(v[1]))
                };
                let r = match op {
                    AddNcU16 | AddNcI16 => self.op2(OP_I_ADD, self.ty_u32, a, b),
                    SubNcU16 | SubNcI16 => self.op2(OP_I_SUB, self.ty_u32, a, b),
                    _ => self.op2(OP_I_MUL, self.ty_u32, a, b),
                };
                self.sat16(r, s, clamp, matches!(op, SubNcU16 | SubNcI16))
            }
            LshlrevB16 | LshrrevB16 | AshrrevI16 => {
                let sh = self.u32_and_const(v[0], 15);
                match op {
                    LshlrevB16 => {
                        let r = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, v[1], sh);
                        self.u16_of(r)
                    }
                    LshrrevB16 => {
                        let b = self.u16_of(v[1]);
                        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, b, sh)
                    }
                    _ => {
                        let b = self.i16_of(v[1]);
                        let r = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, b, sh);
                        self.u16_of(r)
                    }
                }
            }
            MaxU16 | MinU16 | MaxI16 | MinI16 => {
                let s = matches!(op, MaxI16 | MinI16);
                let (a, b) = if s {
                    (self.i16_of(v[0]), self.i16_of(v[1]))
                } else {
                    (self.u16_of(v[0]), self.u16_of(v[1]))
                };
                let g = match op {
                    MaxU16 => GLSL_UMAX,
                    MinU16 => GLSL_UMIN,
                    MaxI16 => GLSL_SMAX,
                    _ => GLSL_SMIN,
                };
                let r = self.glsl(self.ty_u32, g, &[a, b]);
                self.u16_of(r)
            }
            Min3I16 | Min3U16 | Max3I16 | Max3U16 | Med3I16 | Med3U16 => {
                let s = matches!(op, Min3I16 | Max3I16 | Med3I16);
                let (a, b, c) = if s {
                    (self.i16_of(v[0]), self.i16_of(v[1]), self.i16_of(v[2]))
                } else {
                    (self.u16_of(v[0]), self.u16_of(v[1]), self.u16_of(v[2]))
                };
                let (lo, hi) = if s {
                    (GLSL_SMIN, GLSL_SMAX)
                } else {
                    (GLSL_UMIN, GLSL_UMAX)
                };
                let r = match op {
                    Min3I16 | Min3U16 => {
                        let t = self.glsl(self.ty_u32, lo, &[a, b]);
                        self.glsl(self.ty_u32, lo, &[t, c])
                    }
                    Max3I16 | Max3U16 => {
                        let t = self.glsl(self.ty_u32, hi, &[a, b]);
                        self.glsl(self.ty_u32, hi, &[t, c])
                    }
                    _ => self.med3(self.ty_u32, lo, hi, a, b, c),
                };
                self.u16_of(r)
            }

            CubeidF32 | CubescF32 | CubetcF32 | CubemaF32 => {
                let (x, y, z) = (
                    self.bitcast_f32(v[0]),
                    self.bitcast_f32(v[1]),
                    self.bitcast_f32(v[2]),
                );
                let r = self.cube(op, x, y, z);
                let b = self.bitcast_u32(r);
                self.finish_f32_bits(b, omod, clamp)
            }
            DivFixupF32 => {
                let (q, d, n) = (
                    self.bitcast_f32(v[0]),
                    self.bitcast_f32(v[1]),
                    self.bitcast_f32(v[2]),
                );
                let r = self.div_fixup(q, d, n);
                let b = self.bitcast_u32(r);
                self.finish_f32_bits(b, omod, clamp)
            }
            MadLegacyF32 | MullitF32 => {
                // Legacy multiply: 0 * anything (incl. Inf / NaN) = 0.
                let (a, b, c) = (
                    self.bitcast_f32(v[0]),
                    self.bitcast_f32(v[1]),
                    self.bitcast_f32(v[2]),
                );
                let z = self.const_f32(0.0);
                let za = self.op2(OP_F_ORD_EQUAL, self.ty_bool, a, z);
                let zb = self.op2(OP_F_ORD_EQUAL, self.ty_bool, b, z);
                let zz = self.op2(OP_LOGICAL_OR, self.ty_bool, za, zb);
                let p = self.op2(OP_F_MUL, self.ty_f32, a, b);
                let p = self.select(self.ty_f32, zz, z, p);
                let r = if op == MadLegacyF32 {
                    self.op2(OP_F_ADD, self.ty_f32, p, c)
                } else {
                    p
                };
                let bits = self.bitcast_u32(r);
                self.finish_f32_bits(bits, omod, clamp)
            }
            LerpU8 => {
                // Per byte: (a + b + (c & 1)) >> 1 with c's low bit of each byte as rounding.
                let mut acc = self.const_u32(0);
                for byte in 0..4u32 {
                    let a = self.bfx(v[0], 8 * byte, 8, false);
                    let b = self.bfx(v[1], 8 * byte, 8, false);
                    let r = self.bfx(v[2], 8 * byte, 1, false);
                    let s = self.op2(OP_I_ADD, self.ty_u32, a, b);
                    let s = self.op2(OP_I_ADD, self.ty_u32, s, r);
                    let c1 = self.const_u32(1);
                    let h = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, s, c1);
                    acc = self.bfi(acc, h, 8 * byte, 8);
                }
                acc
            }
            SadU8 | SadHiU8 | SadU16 | SadU32 => {
                let (n, w) = match op {
                    SadU8 | SadHiU8 => (4u32, 8u32),
                    SadU16 => (2, 16),
                    _ => (1, 32),
                };
                let mut sum = self.const_u32(0);
                for k in 0..n {
                    let (a, b) = if w == 32 {
                        (v[0], v[1])
                    } else {
                        (self.bfx(v[0], k * w, w, false), self.bfx(v[1], k * w, w, false))
                    };
                    let mx = self.glsl(self.ty_u32, GLSL_UMAX, &[a, b]);
                    let mn = self.glsl(self.ty_u32, GLSL_UMIN, &[a, b]);
                    let d = self.op2(OP_I_SUB, self.ty_u32, mx, mn);
                    sum = self.op2(OP_I_ADD, self.ty_u32, sum, d);
                }
                let sum = if op == SadHiU8 {
                    let c16 = self.const_u32(16);
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, sum, c16)
                } else {
                    sum
                };
                self.op2(OP_I_ADD, self.ty_u32, sum, v[2])
            }
            CvtPkU8F32 => {
                // Byte `s1 & 3` of `s2` = u8(round(s0)).
                let x = self.bitcast_f32(v[0]);
                let c0 = self.const_f32(0.0);
                let c255 = self.const_f32(255.0);
                let cl = self.glsl(self.ty_f32, GLSL_NCLAMP, &[x, c0, c255]);
                let rn = self.glsl(self.ty_f32, GLSL_ROUND_EVEN, &[cl]);
                let b = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, rn);
                let sel = self.u32_and_const(v[1], 3);
                let c3 = self.const_u32(3);
                let off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, sel, c3);
                let c8 = self.const_u32(8);
                let r = self.id();
                self.body.push(inst(
                    OP_BIT_FIELD_INSERT,
                    &[self.ty_u32, r, v[2], b, off, c8],
                ));
                r
            }
            CvtPknormI16F32 | CvtPknormU16F32 => {
                let s = op == CvtPknormI16F32;
                let fa = self.bitcast_f32(v[0]);
                let fb = self.bitcast_f32(v[1]);
                let lo = self.norm16(fa, s);
                let hi = self.norm16(fb, s);
                self.bfi(lo, hi, 16, 16)
            }
            CvtPkU16U32 => {
                let c = self.const_u32(0xFFFF);
                let lo = self.glsl(self.ty_u32, GLSL_UMIN, &[v[0], c]);
                let hi = self.glsl(self.ty_u32, GLSL_UMIN, &[v[1], c]);
                self.bfi(lo, hi, 16, 16)
            }
            CvtPkI16I32 => {
                let lo_c = self.const_u32(-32768i32 as u32);
                let hi_c = self.const_u32(32767);
                let lo = self.glsl(self.ty_u32, GLSL_SCLAMP, &[v[0], lo_c, hi_c]);
                let hi = self.glsl(self.ty_u32, GLSL_SCLAMP, &[v[1], lo_c, hi_c]);
                let lo = self.u16_of(lo);
                self.bfi(lo, hi, 16, 16)
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        })
    }

    /// 16-bit integer result computed exactly in 32 bits: wrap, or saturate when `clamp`
    /// (signed range; unsigned: a negative difference (`sub`) is 0, anything else is capped).
    fn sat16(&mut self, r: u32, signed: bool, clamp: bool, sub: bool) -> u32 {
        if !clamp {
            return self.u16_of(r);
        }
        let r = if signed {
            let lo = self.const_u32(-32768i32 as u32);
            let hi = self.const_u32(32767);
            self.glsl(self.ty_u32, GLSL_SCLAMP, &[r, lo, hi])
        } else if sub {
            let c0 = self.const_u32(0);
            let neg = self.op2(OP_S_LESS_THAN, self.ty_bool, r, c0);
            self.select(self.ty_u32, neg, c0, r)
        } else {
            let hi = self.const_u32(0xFFFF);
            self.glsl(self.ty_u32, GLSL_UMIN, &[r, hi])
        };
        self.u16_of(r)
    }

    /// `v_cube{id,sc,tc,ma}_f32` (major axis selection: z, then y, then x).
    fn cube(&mut self, op: VectorAlu3Op, x: u32, y: u32, z: u32) -> u32 {
        use VectorAlu3Op::*;
        let ax = self.glsl(self.ty_f32, GLSL_FABS, &[x]);
        let ay = self.glsl(self.ty_f32, GLSL_FABS, &[y]);
        let az = self.glsl(self.ty_f32, GLSL_FABS, &[z]);
        let zmaj0 = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, az, ax);
        let zmaj1 = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, az, ay);
        let zmaj = self.op2(OP_LOGICAL_AND, self.ty_bool, zmaj0, zmaj1);
        let ymaj = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, ay, ax);
        let z0 = self.const_f32(0.0);
        let zneg = self.op2(OP_F_ORD_LESS_THAN, self.ty_bool, z, z0);
        let yneg = self.op2(OP_F_ORD_LESS_THAN, self.ty_bool, y, z0);
        let xneg = self.op2(OP_F_ORD_LESS_THAN, self.ty_bool, x, z0);
        let nx = self.op1(OP_F_NEGATE, self.ty_f32, x);
        let nz = self.op1(OP_F_NEGATE, self.ty_f32, z);
        let ny = self.op1(OP_F_NEGATE, self.ty_f32, y);
        let sel3 = |s: &mut Self, zv: u32, yv: u32, xv: u32| {
            let t = s.select(s.ty_f32, ymaj, yv, xv);
            s.select(s.ty_f32, zmaj, zv, t)
        };
        match op {
            CubeidF32 => {
                let pick = |s: &mut Self, cond: u32, a: f32, b: f32| {
                    let ca = s.const_f32(a);
                    let cb = s.const_f32(b);
                    s.select(s.ty_f32, cond, ca, cb)
                };
                let fz = pick(self, zneg, 5.0, 4.0);
                let fy = pick(self, yneg, 3.0, 2.0);
                let fx = pick(self, xneg, 1.0, 0.0);
                sel3(self, fz, fy, fx)
            }
            CubemaF32 => {
                let two = self.const_f32(2.0);
                let mz = self.op2(OP_F_MUL, self.ty_f32, two, z);
                let my = self.op2(OP_F_MUL, self.ty_f32, two, y);
                let mx = self.op2(OP_F_MUL, self.ty_f32, two, x);
                sel3(self, mz, my, mx)
            }
            CubescF32 => {
                // z major: z<0 ? -x : x; y major: x; x major: x<0 ? z : -z
                let sz = self.select(self.ty_f32, zneg, nx, x);
                let sx = self.select(self.ty_f32, xneg, z, nz);
                sel3(self, sz, x, sx)
            }
            _ => {
                // tc: z major: -y; y major: y<0 ? -z : z; x major: -y
                let ty = self.select(self.ty_f32, yneg, nz, z);
                sel3(self, ny, ty, ny)
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // VOP3P packed math
    // ------------------------------------------------------------------------------------

    /// Half `hi` of a packed source; inline constants are used for both halves.
    fn packed_half(&mut self, op: Operand, raw: u32, hi: bool, float: bool) -> u32 {
        match op {
            Operand::InlineFloat(bits) if float => {
                self.const_u32(f32_to_f16_bits(f32::from_bits(bits)) as u32)
            }
            Operand::InlineInt(i) => self.const_u32(i as u32 & 0xFFFF),
            Operand::InlineFloat(bits) => self.const_u32(bits & 0xFFFF),
            _ => {
                if hi {
                    self.bfx(raw, 16, 16, false)
                } else {
                    self.u16_of(raw)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vop3p_packed(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: Vop3pOp,
        vdst: u8,
        srcs: [Operand; 3],
        clamp: bool,
        mods: [u8; 4],
    ) -> Result<(), EmitError> {
        use Vop3pOp::*;
        let [op_sel, op_sel_hi, neg_lo, neg_hi] = mods;
        let n = op.src_count() as usize;
        let float = op.is_float();
        if !float && (neg_lo | neg_hi) != 0 {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let mut raw = [0u32; 3];
        for k in 0..n {
            raw[k] = self.read_operand_u32(srcs[k]);
        }
        let mut res = [0u32; 2];
        for (j, slot) in res.iter_mut().enumerate() {
            let (sel, negm) = if j == 0 {
                (op_sel, neg_lo)
            } else {
                (op_sel_hi, neg_hi)
            };
            let mut h = [0u32; 3];
            for k in 0..n {
                let half = self.packed_half(srcs[k], raw[k], sel & (1 << k) != 0, float);
                h[k] = if float {
                    self.f16_mods(half, false, negm & (1 << k) != 0)
                } else {
                    half
                };
            }
            *slot = if float {
                let fa = self.f16_to_f32(h[0]);
                let fb = self.f16_to_f32(h[1]);
                let y = match op {
                    PkFmaF16 => {
                        let fc = self.f16_to_f32(h[2]);
                        self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fc])
                    }
                    PkAddF16 => self.op2(OP_F_ADD, self.ty_f32, fa, fb),
                    PkMulF16 => self.op2(OP_F_MUL, self.ty_f32, fa, fb),
                    PkMinF16 => self.glsl(self.ty_f32, GLSL_NMIN, &[fa, fb]),
                    _ => self.glsl(self.ty_f32, GLSL_NMAX, &[fa, fb]),
                };
                self.finish_f16(y, 0, clamp)
            } else {
                let signed = matches!(
                    op,
                    PkMadI16 | PkAddI16 | PkSubI16 | PkAshrrevI16 | PkMaxI16 | PkMinI16
                );
                let ext = |s: &mut Self, x: u32| if signed { s.i16_of(x) } else { x };
                let a = ext(self, h[0]);
                let b = ext(self, h[1]);
                let r = match op {
                    PkMadI16 | PkMadU16 => {
                        let c = ext(self, h[2]);
                        let p = self.op2(OP_I_MUL, self.ty_u32, a, b);
                        self.op2(OP_I_ADD, self.ty_u32, p, c)
                    }
                    PkMulLoU16 => self.op2(OP_I_MUL, self.ty_u32, a, b),
                    PkAddI16 | PkAddU16 => self.op2(OP_I_ADD, self.ty_u32, a, b),
                    PkSubI16 | PkSubU16 => self.op2(OP_I_SUB, self.ty_u32, a, b),
                    PkLshlrevB16 | PkLshrrevB16 | PkAshrrevI16 => {
                        let sh = self.u32_and_const(h[0], 15);
                        let opc = match op {
                            PkLshlrevB16 => OP_SHIFT_LEFT_LOGICAL,
                            PkLshrrevB16 => OP_SHIFT_RIGHT_LOGICAL,
                            _ => OP_SHIFT_RIGHT_ARITHMETIC,
                        };
                        self.op2(opc, self.ty_u32, b, sh)
                    }
                    PkMaxI16 => self.glsl(self.ty_u32, GLSL_SMAX, &[a, b]),
                    PkMinI16 => self.glsl(self.ty_u32, GLSL_SMIN, &[a, b]),
                    PkMaxU16 => self.glsl(self.ty_u32, GLSL_UMAX, &[a, b]),
                    PkMinU16 => self.glsl(self.ty_u32, GLSL_UMIN, &[a, b]),
                    _ => return Err(unimplemented(pc_bytes, inst_ref)),
                };
                let sat = clamp && matches!(op, PkAddI16 | PkSubI16 | PkAddU16 | PkSubU16 | PkMadI16 | PkMadU16);
                if clamp && !sat {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
                self.sat16(r, signed, sat, matches!(op, PkSubI16 | PkSubU16))
            };
        }
        let r = self.bfi(res[0], res[1], 16, 16);
        self.write_vgpr_masked(vdst, r);
        Ok(())
    }

    // ------------------------------------------------------------------------------------
    // LDS
    // ------------------------------------------------------------------------------------

    /// Dword index of `v[addr] + off` (bytes).
    fn lds_dword_index(&mut self, base: u32, off: u32) -> u32 {
        let byte = if off != 0 {
            let c = self.const_u32(off);
            self.op2(OP_I_ADD, self.ty_u32, base, c)
        } else {
            base
        };
        let c2 = self.const_u32(2);
        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, byte, c2)
    }

    /// Open the `active && dw_idx < lds_dwords` branch: returns `(ptr, lbl_oob, lbl_merge)`.
    /// The caller emits the in-bounds body, then calls [`Self::lds_branch_end`].
    fn lds_branch_begin(&mut self, dw_idx: u32) -> (u32, u32, u32) {
        let active = self.emit_lane_active();
        let c_max = self.const_u32(self.lds_dwords);
        let in_bounds = self.op2(OP_U_LESS_THAN, self.ty_bool, dw_idx, c_max);
        let do_lds = self.op2(OP_LOGICAL_AND, self.ty_bool, active, in_bounds);
        let lbl_do = self.id();
        let lbl_oob = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[do_lds, lbl_do, lbl_oob]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_wg_u32, ptr, self.var_lds, dw_idx],
        ));
        (ptr, lbl_oob, lbl_merge)
    }

    /// Close the LDS branch; an out-of-bounds active lane gets `0` in `oob_dst`.
    fn lds_branch_end(&mut self, lbl_oob: u32, lbl_merge: u32, oob_dst: Option<u8>) {
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_oob]));
        if let Some(d) = oob_dst {
            let c0 = self.const_u32(0);
            self.write_vgpr_masked(d, c0);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    fn atomic_wg(&mut self, opcode: u16, ptr: u32, val: u32) -> u32 {
        let c_wg = self.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.const_u32(SEM_NONE);
        let r = self.id();
        self.body
            .push(inst(opcode, &[self.ty_u32, r, ptr, c_wg, c_sem, val]));
        r
    }

    fn set_vgpr_direct(&mut self, v: u8, val: u32) {
        if let Some(&var) = self.vgpr_vars.get(&v) {
            self.store_var(var, val);
            self.replicate_to_shadows(v, var);
        }
    }

    fn emit_ds_m6(&mut self, op: DsOp, vdst: u8, addr: u8, data0: u8, off: u32) {
        use DsOp::*;
        if op == Append {
            self.emit_ds_append(vdst, off);
            return;
        }
        let base = self.read_vgpr(addr);
        // Every data register is read before any write.
        let data: Vec<u32> = (0..op.data_dwords())
            .map(|k| self.read_vgpr(data0.wrapping_add(k)))
            .collect();
        match op {
            MaxI32 | MinU32 | MaxU32 | AndB32 | OrB32 | SubRtnU32 | WrxchgRtnB32 => {
                let dw = self.lds_dword_index(base, off);
                let (ptr, oob, merge) = self.lds_branch_begin(dw);
                let opcode = match op {
                    MaxI32 => OP_ATOMIC_S_MAX,
                    MinU32 => OP_ATOMIC_U_MIN,
                    MaxU32 => OP_ATOMIC_U_MAX,
                    AndB32 => OP_ATOMIC_AND,
                    OrB32 => OP_ATOMIC_OR,
                    SubRtnU32 => OP_ATOMIC_I_SUB,
                    _ => OP_ATOMIC_EXCHANGE,
                };
                let old = self.atomic_wg(opcode, ptr, data[0]);
                let rtn = op.rtn_dwords() != 0;
                if rtn {
                    self.set_vgpr_direct(vdst, old);
                }
                self.lds_branch_end(oob, merge, rtn.then_some(vdst));
            }
            WriteB64 | WriteB96 | WriteB128 => {
                for (k, &d) in data.iter().enumerate() {
                    let dw = self.lds_dword_index(base, off + 4 * k as u32);
                    self.lds_access(dw, Some(d), None);
                }
            }
            ReadB64 | ReadB96 | ReadB128 => {
                let idx: Vec<u32> = (0..op.rtn_dwords() as u32)
                    .map(|k| self.lds_dword_index(base, off + 4 * k))
                    .collect();
                for (k, dw) in idx.into_iter().enumerate() {
                    self.lds_access(dw, None, Some(vdst.wrapping_add(k as u8)));
                }
            }
            WriteB16 => {
                let byte = {
                    let c = self.const_u32(off);
                    self.op2(OP_I_ADD, self.ty_u32, base, c)
                };
                let c2 = self.const_u32(2);
                let dw = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, byte, c2);
                let b2 = self.u32_and_const(byte, 2);
                let c3 = self.const_u32(3);
                let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b2, c3);
                let lo = self.u16_of(data[0]);
                let val = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, lo, sh);
                let m = self.const_u32(0xFFFF);
                let ms = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, m, sh);
                let keep = self.op1(OP_NOT, self.ty_u32, ms);
                let (ptr, oob, merge) = self.lds_branch_begin(dw);
                // Two lanes may write the two halves of one dword: clear, then set.
                self.atomic_wg(OP_ATOMIC_AND, ptr, keep);
                self.atomic_wg(OP_ATOMIC_OR, ptr, val);
                self.lds_branch_end(oob, merge, None);
            }
            ReadU16 | ReadU16D16 | ReadU16D16Hi => {
                let byte = {
                    let c = self.const_u32(off);
                    self.op2(OP_I_ADD, self.ty_u32, base, c)
                };
                let c2 = self.const_u32(2);
                let dw = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, byte, c2);
                let b2 = self.u32_and_const(byte, 2);
                let c3 = self.const_u32(3);
                let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b2, c3);
                let old = self.read_vgpr(vdst);
                let (ptr, oob, merge) = self.lds_branch_begin(dw);
                let word = self.op1(OP_LOAD, self.ty_u32, ptr);
                let v = self.bfx_dyn(word, sh, 16, false);
                let out = match op {
                    ReadU16 => v,
                    ReadU16D16 => self.bfi(old, v, 0, 16),
                    _ => self.bfi(old, v, 16, 16),
                };
                self.set_vgpr_direct(vdst, out);
                self.body.push(inst(OP_BRANCH, &[merge]));
                self.body.push(inst(OP_LABEL, &[oob]));
                // Out of bounds reads 0 (into the loaded half only for d16).
                let z = self.const_u32(0);
                let oob_val = match op {
                    ReadU16 => z,
                    ReadU16D16 => self.bfi(old, z, 0, 16),
                    _ => self.bfi(old, z, 16, 16),
                };
                self.write_vgpr_masked(vdst, oob_val);
                self.body.push(inst(OP_BRANCH, &[merge]));
                self.body.push(inst(OP_LABEL, &[merge]));
            }
            _ => unreachable!("legacy DS op {op:?} routed to m6"),
        }
    }

    /// `ds_append` (LDS form): one atomic add of `popcount(EXEC)` by the first active lane;
    /// every active lane gets the old counter value.
    fn emit_ds_append(&mut self, vdst: u8, off: u32) {
        let n = if self.u32_masks() {
            let lo = self.load_exec_u32();
            self.op1(OP_BIT_COUNT, self.ty_u32, lo)
        } else {
            let exec = self.load_exec_u64();
            let lo = self.u64_lo(exec);
            let hi = self.u64_hi(exec);
            let nlo = self.op1(OP_BIT_COUNT, self.ty_u32, lo);
            let nhi = self.op1(OP_BIT_COUNT, self.ty_u32, hi);
            self.op2(OP_I_ADD, self.ty_u32, nlo, nhi)
        };
        let m0 = self.load_var_u32(self.var_m0);
        let base = self.u32_and_const(m0, 0xFFFF);
        let dw = self.lds_dword_index(base, off);
        let tmp = self.alloc_func_u32();
        let z = self.const_u32(0);
        self.store_var(tmp, z);
        let active = self.emit_lane_active();
        // First active lane of the wave.
        let pred = active;
        let mask = self.ballot_mask(pred);
        let first = if self.single_lane {
            self.const_u32(0)
        } else {
            let mlo = self.u64_lo(mask);
            let mhi = self.u64_hi(mask);
            let flo = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[mlo]);
            let fhi = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[mhi]);
            let c32 = self.const_u32(32);
            let fhi32 = self.op2(OP_I_ADD, self.ty_u32, fhi, c32);
            let c0 = self.const_u32(0);
            let lo_empty = self.op2(OP_I_EQUAL, self.ty_bool, mlo, c0);
            self.select(self.ty_u32, lo_empty, fhi32, flo)
        };
        let is_first = self.op2(OP_I_EQUAL, self.ty_bool, self.val_lane_id, first);
        let c_max = self.const_u32(self.lds_dwords);
        let in_bounds = self.op2(OP_U_LESS_THAN, self.ty_bool, dw, c_max);
        let go0 = self.op2(OP_LOGICAL_AND, self.ty_bool, is_first, active);
        let go = self.op2(OP_LOGICAL_AND, self.ty_bool, go0, in_bounds);
        let lbl_do = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_wg_u32, ptr, self.var_lds, dw],
        ));
        let old = self.atomic_wg(OP_ATOMIC_I_ADD, ptr, n);
        self.store_var(tmp, old);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let mine = self.load_var_u32(tmp);
        let val = if self.single_lane {
            mine
        } else {
            self.shuffle(mine, first)
        };
        self.write_vgpr_masked(vdst, val);
    }

    /// `ds_cmpst_rtn_b32`: `M = (M == data0) ? data1 : M`, old value -> `vdst`.
    fn emit_ds_cmpst(&mut self, vdst: u8, addr: u8, data0: u8, data1: u8, off: u32) {
        let base = self.read_vgpr(addr);
        let cmp = self.read_vgpr(data0);
        let src = self.read_vgpr(data1);
        let dw = self.lds_dword_index(base, off);
        let (ptr, oob, merge) = self.lds_branch_begin(dw);
        let c_wg = self.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.const_u32(SEM_NONE);
        let old = self.id();
        self.body.push(inst(
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[self.ty_u32, old, ptr, c_wg, c_sem, c_sem, src, cmp],
        ));
        self.set_vgpr_direct(vdst, old);
        self.lds_branch_end(oob, merge, Some(vdst));
    }

    /// Two-address DS ops with their stride and slot width.
    pub(super) fn emit_ds2_m6(
        &mut self,
        op: Ds2Op,
        vdst: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        offset0: u8,
        offset1: u8,
    ) {
        let base = self.read_vgpr(addr);
        let w = op.slot_dwords();
        let stride = op.stride_bytes();
        let data: Option<Vec<u32>> = op.is_write().then(|| {
            let mut d = Vec::new();
            for slot in [data0, data1] {
                for k in 0..w {
                    d.push(self.read_vgpr(slot.wrapping_add(k)));
                }
            }
            d
        });
        let mut idx = Vec::new();
        for off in [offset0, offset1] {
            for k in 0..w as u32 {
                let dw = self.lds_dword_index(base, off as u32 * stride + 4 * k);
                idx.push(dw);
            }
        }
        for (n, dw) in idx.into_iter().enumerate() {
            match &data {
                Some(d) => self.lds_access(dw, Some(d[n]), None),
                None => self.lds_access(dw, None, Some(vdst.wrapping_add(n as u8))),
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // Buffer atomics and d16 formats
    // ------------------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_mubuf_atomic(
        &mut self,
        op: MubufAtomicOp,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: Option<Operand>,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
    ) {
        let data = self.read_vgpr(vdata);
        let cmp = (op == MubufAtomicOp::Cmpswap).then(|| self.read_vgpr(vdata.wrapping_add(1)));
        let addr = self.buffer_address(srsrc, soffset, offset, offen, idxen, vaddr);
        let active = self.emit_lane_active();
        // Out-of-range atomics are dropped like stores (see `buffer_in_range`).
        let in_range = self.buffer_in_range(srsrc, offset, offen, idxen, vaddr);
        if self.emit_diag {
            let out = self.op1(OP_LOGICAL_NOT, self.ty_bool, in_range);
            let oob_active = self.op2(OP_LOGICAL_AND, self.ty_bool, active, out);
            let base = self.buffer_desc_base(srsrc);
            self.report_stray_store(oob_active, base, mem::DIAG_OOB_STORE_COUNT);
        }
        let active = if self.exec_always_active {
            in_range
        } else {
            self.op2(OP_LOGICAL_AND, self.ty_bool, active, in_range)
        };
        let lbl_do = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let host = if self.sparse_va {
            self.translate_sparse_va_sized(addr, 4)
        } else {
            self.translate_guest_va_store(addr)
        };
        let ptr = self.psb_u32_ptr(host);
        let (sem_eq, sem_uneq) = if glc {
            (SEM_ACQUIRE_RELEASE_UNIFORM, SEM_ACQUIRE_UNIFORM)
        } else {
            (SEM_NONE, SEM_NONE)
        };
        let old = self.atomic_device(op, ptr, data, cmp, sem_eq, sem_uneq);
        if glc {
            self.set_vgpr_direct(vdata, old);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// One device-scope 32-bit atomic on a `PhysicalStorageBuffer` or `Image` pointer.
    pub(super) fn atomic_device(
        &mut self,
        op: MubufAtomicOp,
        ptr: u32,
        data: u32,
        cmp: Option<u32>,
        sem_eq: u32,
        sem_uneq: u32,
    ) -> u32 {
        use MubufAtomicOp::*;
        let dev = self.const_u32(SCOPE_DEVICE);
        let c_sem_eq = self.const_u32(sem_eq);
        let c_sem_uneq = self.const_u32(sem_uneq);
        let r = self.id();
        let opcode = match op {
            Swap => OP_ATOMIC_EXCHANGE,
            Add => OP_ATOMIC_I_ADD,
            Sub => OP_ATOMIC_I_SUB,
            Smin => OP_ATOMIC_S_MIN,
            Umin => OP_ATOMIC_U_MIN,
            Smax => OP_ATOMIC_S_MAX,
            Umax => OP_ATOMIC_U_MAX,
            And => OP_ATOMIC_AND,
            Or => OP_ATOMIC_OR,
            Xor => OP_ATOMIC_XOR,
            Cmpswap => {
                let cmp = cmp.expect("cmpswap reads vdata + 1");
                self.body.push(inst(
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[self.ty_u32, r, ptr, dev, c_sem_eq, c_sem_uneq, data, cmp],
                ));
                return r;
            }
            Inc | Dec => return self.atomic_wrap_loop(op, ptr, data, sem_eq, sem_uneq),
        };
        self.body
            .push(inst(opcode, &[self.ty_u32, r, ptr, dev, c_sem_eq, data]));
        r
    }

    /// One device-scope 64-bit atomic on an `R64ui` storage-image texel pointer.
    pub(super) fn atomic_device_u64(
        &mut self,
        op: MubufAtomicOp,
        ptr: u32,
        data: u32,
        cmp: Option<u32>,
        sem_eq: u32,
        sem_uneq: u32,
    ) -> u32 {
        use MubufAtomicOp::*;
        let dev = self.const_u32(SCOPE_DEVICE);
        let c_sem_eq = self.const_u32(sem_eq);
        let c_sem_uneq = self.const_u32(sem_uneq);
        let r = self.id();
        let opcode = match op {
            Swap => OP_ATOMIC_EXCHANGE,
            Add => OP_ATOMIC_I_ADD,
            Sub => OP_ATOMIC_I_SUB,
            Smin => OP_ATOMIC_S_MIN,
            Umin => OP_ATOMIC_U_MIN,
            Smax => OP_ATOMIC_S_MAX,
            Umax => OP_ATOMIC_U_MAX,
            And => OP_ATOMIC_AND,
            Or => OP_ATOMIC_OR,
            Xor => OP_ATOMIC_XOR,
            Cmpswap => {
                let cmp = cmp.expect("64-bit cmpswap reads vdata + 2..4");
                self.body.push(inst(
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[self.ty_u64, r, ptr, dev, c_sem_eq, c_sem_uneq, data, cmp],
                ));
                return r;
            }
            Inc | Dec => unreachable!("image_atomic inc/dec rejected in emit_image_atomic"),
        };
        self.body
            .push(inst(opcode, &[self.ty_u64, r, ptr, dev, c_sem_eq, data]));
        r
    }

    /// `buffer_atomic_inc` / `_dec` (wrap against `data`) as a compare-exchange loop.
    fn atomic_wrap_loop(
        &mut self,
        op: MubufAtomicOp,
        ptr: u32,
        data: u32,
        sem_eq: u32,
        sem_uneq: u32,
    ) -> u32 {
        let dev = self.const_u32(SCOPE_DEVICE);
        let c_sem_eq = self.const_u32(sem_eq);
        let c_sem_uneq = self.const_u32(sem_uneq);
        let var_old = self.alloc_func_u32();
        let first = self.id();
        let mem_ops = self.guest_psb_load_mem_ops();
        self.body.push(inst(
            OP_LOAD,
            &[self.ty_u32, first, ptr, mem_ops, 4],
        ));
        self.store_var(var_old, first);
        let lbl_header = self.id();
        let lbl_body = self.id();
        let lbl_continue = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_BRANCH, &[lbl_header]));
        self.body.push(inst(OP_LABEL, &[lbl_header]));
        self.body
            .push(inst(OP_LOOP_MERGE, &[lbl_merge, lbl_continue, 0]));
        self.body.push(inst(OP_BRANCH, &[lbl_body]));
        self.body.push(inst(OP_LABEL, &[lbl_body]));
        let old = self.load_var_u32(var_old);
        let c1 = self.const_u32(1);
        let c0 = self.const_u32(0);
        let new = if op == MubufAtomicOp::Inc {
            let ge = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, old, data);
            let inc = self.op2(OP_I_ADD, self.ty_u32, old, c1);
            self.select(self.ty_u32, ge, c0, inc)
        } else {
            let z = self.op2(OP_I_EQUAL, self.ty_bool, old, c0);
            let gt = self.op2(OP_U_GREATER_THAN, self.ty_bool, old, data);
            let wrap = self.op2(OP_LOGICAL_OR, self.ty_bool, z, gt);
            let dec = self.op2(OP_I_SUB, self.ty_u32, old, c1);
            self.select(self.ty_u32, wrap, data, dec)
        };
        let seen = self.id();
        self.body.push(inst(
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[self.ty_u32, seen, ptr, dev, c_sem_eq, c_sem_uneq, new, old],
        ));
        let done = self.op2(OP_I_EQUAL, self.ty_bool, seen, old);
        self.store_var(var_old, seen);
        self.body.push(inst(OP_BRANCH, &[lbl_continue]));
        self.body.push(inst(OP_LABEL, &[lbl_continue]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[done, lbl_merge, lbl_header]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        self.load_var_u32(var_old)
    }
}

// ----------------------------------------------------------------------------------------
// Value-based helpers shared with the SDWA / DPP lowerings
// ----------------------------------------------------------------------------------------

impl SpvBuilder {
    /// `res16` (bits `[15:0]`) of an f16 VOP2 op on source values (SDWA / DPP forms);
    /// `None` when `op` is not an f16 op this module lowers.
    pub(super) fn f16_vop2_values(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VectorAlu2Op,
        a: u32,
        b: u32,
        vdst: u8,
        clamp: bool,
    ) -> Result<u32, EmitError> {
        if !op.is_f16() || op == VectorAlu2Op::PkFmacF16 {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let i = Alu16Inst {
            op: Alu16::V2(op),
            vdst,
            srcs: [Operand::InlineInt(0); 3],
            clamp,
            abs: 0,
            neg: 0,
        };
        self.alu16_compute(pc_bytes, inst_ref, &i, [a, b, 0], 0, 0)
    }

    /// Result of an f16 / 16-bit VOP1 op on a source value: `(value, is_16_bit)`.
    pub(super) fn f16_vop1_values(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: VectorAlu1Op,
        a: u32,
        vdst: u8,
        clamp: bool,
    ) -> Result<(u32, bool), EmitError> {
        let (_, res16) = shape16(Alu16::V1(op));
        let lowered = op.is_f16()
            || vop1_m6_32(op)
            || matches!(op, VectorAlu1Op::CvtF16F32 | VectorAlu1Op::CvtF32F16);
        if !lowered {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let i = Alu16Inst {
            op: Alu16::V1(op),
            vdst,
            srcs: [Operand::InlineInt(0); 3],
            clamp,
            abs: 0,
            neg: 0,
        };
        let r = self.alu16_compute(pc_bytes, inst_ref, &i, [a, 0, 0], 0, 0)?;
        Ok((r, res16))
    }

    /// Floating-point class test of a raw `f16` (bits `[15:0]`) against `mask`.
    fn fp_class_test_f16(&mut self, bits: u32, mask: u32) -> u32 {
        let exp = self.u32_and_const(bits, 0x7C00);
        let man = self.u32_and_const(bits, 0x03FF);
        let c_exp_all = self.const_u32(0x7C00);
        let c0 = self.const_u32(0);
        let exp_all = self.op2(OP_I_EQUAL, self.ty_bool, exp, c_exp_all);
        let exp_zero = self.op2(OP_I_EQUAL, self.ty_bool, exp, c0);
        let man_zero = self.op2(OP_I_EQUAL, self.ty_bool, man, c0);
        let quiet_bit = self.u32_and_const(bits, 0x0200);
        let quiet = self.u32_nonzero(quiet_bit);
        let sign_bit = self.u32_and_const(bits, 0x8000);
        let negative = self.u32_nonzero(sign_bit);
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

    /// Per-lane result of a vector compare on raw source values (`a`, `b` as read from
    /// the registers; 16-bit types use bits `[15:0]`). `abs` / `neg` are the float source
    /// modifier masks. `None` for types this helper does not model (64-bit).
    pub(super) fn vcmp_values(
        &mut self,
        op: hamlet_rdna::VcmpOp,
        a: u32,
        b: u32,
        abs: u8,
        neg: u8,
    ) -> Option<u32> {
        use hamlet_rdna::{VcmpPred::*, VcmpType};
        match op.ty {
            VcmpType::F32 | VcmpType::F16 => {
                let half = op.ty == VcmpType::F16;
                let m = |s: &mut Self, x: u32, k: u8| {
                    let (ab, ng) = (abs & (1 << k) != 0, neg & (1 << k) != 0);
                    if half {
                        s.f16_mods(x, ab, ng)
                    } else {
                        s.apply_bit_mods(x, ab, ng)
                    }
                };
                let a = m(self, a, 0);
                if op.pred == Class {
                    return Some(if half {
                        self.fp_class_test_f16(a, b)
                    } else {
                        self.fp_class_test_f32(a, b)
                    });
                }
                let b = m(self, b, 1);
                let (fa, fb) = if half {
                    (self.f16_to_f32(a), self.f16_to_f32(b))
                } else {
                    (self.bitcast_f32(a), self.bitcast_f32(b))
                };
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
                        let un = self.op2(OP_LOGICAL_OR, self.ty_bool, na, nb);
                        if op.pred == U {
                            un
                        } else {
                            self.op1(OP_LOGICAL_NOT, self.ty_bool, un)
                        }
                    }
                    Class => unreachable!("handled above"),
                })
            }
            VcmpType::I32 | VcmpType::U32 | VcmpType::I16 | VcmpType::U16 => {
                if abs != 0 || neg != 0 {
                    return None;
                }
                let signed = op.ty.is_signed();
                let (a, b) = match op.ty {
                    VcmpType::I16 => (self.i16_of(a), self.i16_of(b)),
                    VcmpType::U16 => (self.u16_of(a), self.u16_of(b)),
                    _ => (a, b),
                };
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

    /// Carry-chain arithmetic on values: `(result, carry/borrow out)`.
    pub(super) fn carry_values(
        &mut self,
        op: VectorCarryOp,
        a: u32,
        b: u32,
        ci: u32,
    ) -> (u32, u32) {
        let a64 = self.zext64(a);
        let b64 = self.zext64(b);
        let ci64 = self.zext64(ci);
        match op {
            VectorCarryOp::AddCoU32 | VectorCarryOp::AddCoCiU32 => {
                let ab = self.op2(OP_I_ADD, self.ty_u64, a64, b64);
                let sum = self.op2(OP_I_ADD, self.ty_u64, ab, ci64);
                let r = self.u64_lo(sum);
                let hi = self.u64_hi(sum);
                (r, self.u32_nonzero(hi))
            }
            VectorCarryOp::SubCoU32 | VectorCarryOp::SubCoCiU32 => {
                let t = self.op2(OP_I_SUB, self.ty_u32, a, b);
                let r = self.op2(OP_I_SUB, self.ty_u32, t, ci);
                let need = self.op2(OP_I_ADD, self.ty_u64, b64, ci64);
                (r, self.op2(OP_U_GREATER_THAN, self.ty_bool, need, a64))
            }
            VectorCarryOp::SubrevCoU32 | VectorCarryOp::SubrevCoCiU32 => {
                let t = self.op2(OP_I_SUB, self.ty_u32, b, a);
                let r = self.op2(OP_I_SUB, self.ty_u32, t, ci);
                let need = self.op2(OP_I_ADD, self.ty_u64, a64, ci64);
                (r, self.op2(OP_U_GREATER_THAN, self.ty_bool, need, b64))
            }
        }
    }

    /// This lane's VCC bit as `0` / `1`.
    pub(super) fn vcc_lane_u32(&mut self) -> u32 {
        let bit = self.emit_lane_mask_bit(Operand::VccLo);
        let c1 = self.const_u32(1);
        let c0 = self.const_u32(0);
        self.select(self.ty_u32, bit, c1, c0)
    }

    /// `VCC = ballot(active && pred)` (carry-out / compare mask of the e32 / DPP / SDWA forms).
    pub(super) fn write_vcc_from(&mut self, pred: u32) {
        let active = self.emit_lane_active();
        let p = self.op2(OP_LOGICAL_AND, self.ty_bool, active, pred);
        self.emit_ballot_to_dst(ScalarDst::VccLo, p);
    }

    /// `v_add_nc_u32` / `v_sub_nc_u32` / `v_subrev_nc_u32` with `clamp` (unsigned saturation).
    pub(super) fn add_sub_u32_sat(&mut self, op: VectorAlu2Op, a: u32, b: u32) -> u32 {
        let a64 = self.zext64(a);
        let b64 = self.zext64(b);
        match op {
            VectorAlu2Op::AddNcU32 => {
                let s = self.op2(OP_I_ADD, self.ty_u64, a64, b64);
                let m = self.const_u64(u32::MAX as u64);
                let c = self.glsl(self.ty_u64, GLSL_UMIN, &[s, m]);
                self.u64_lo(c)
            }
            _ => {
                let (x, y) = if op == VectorAlu2Op::SubNcU32 { (a, b) } else { (b, a) };
                let lt = self.op2(OP_U_LESS_THAN, self.ty_bool, x, y);
                let d = self.op2(OP_I_SUB, self.ty_u32, x, y);
                let z = self.const_u32(0);
                self.select(self.ty_u32, lt, z, d)
            }
        }
    }
}