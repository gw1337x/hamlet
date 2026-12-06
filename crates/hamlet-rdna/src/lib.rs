//! Clean-room RDNA 2 (`gfx1030`) machine-code model: structured instruction types, decoder,
//! encoder ([`enc::RdnaAssembler`]) and a tolerant shader census ([`census_program`]).
//!
//! Milestone 4 extends the model to everything real title shaders use: the 64-bit VALU forms
//! (`VOP2_MADK` literals, SDWA, DPP16 / DPP8, VOP3P), VOP3 output modifiers, the full
//! vector-compare opcode space, typed buffer loads (MTBUF) and the complete MIMG sample /
//! gather family.
//!
//! Every opcode number and bitfield in this crate is taken from the upstream LLVM `AMDGPU`
//! TableGen `*_Real_gfx10` definitions (`SOPInstructions.td`, `SMInstructions.td`,
//! `VOP1/2/3Instructions.td`, `DSInstructions.td`, `FLATInstructions.td`, `BUFInstructions.td`,
//! `MIMGInstructions.td`, `EXPInstructions.td`, `SIInstrFormats.td`) and cross-checked against
//! the LLVM MC `gfx10` encoding tests.

pub mod census;
mod decode;
pub mod enc;
pub mod kernels;
mod opcodes;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod m4_golden_tests;
#[cfg(test)]
mod m6_golden_tests;

pub use census::{CensusEnd, CensusFailure, InstFamily, ShaderCensus, census_program};
pub use decode::{decode_inst, decode_program, instruction_dwords};

use std::fmt;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DecodeError {
    #[error("unexpected end of instruction stream at dword {offset}")]
    UnexpectedEof { offset: usize },
    #[error("unsupported RDNA 2 encoding 0x{word:08x} at dword {offset}")]
    UnsupportedEncoding { offset: usize, word: u32 },
    #[error("unsupported opcode {family} 0x{opcode:x} at dword {offset}")]
    UnsupportedOpcode {
        offset: usize,
        family: &'static str,
        opcode: u32,
    },
    #[error("unsupported operand code {code} at dword {offset}")]
    UnsupportedOperand { offset: usize, code: u16 },
    #[error("unsupported VOP3 modifier ({detail}) at dword {offset}")]
    UnsupportedModifier { offset: usize, detail: &'static str },
    /// A modifier rejected for one specific opcode (the census key carries the opcode).
    #[error("unsupported modifier ({detail}, op 0x{opcode:x}) at dword {offset}")]
    UnsupportedModifierOp {
        offset: usize,
        detail: &'static str,
        opcode: u32,
    },
}

/// RDNA 2 (`gfx1030`) source operand (9-bit encoding for VALU, 8-bit for SALU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    Sgpr(u8),
    Vgpr(u8),
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    M0,
    InlineInt(i32),
    InlineFloat(u32), // raw f32 bits
    Literal(u32),
    /// `null` (code 125): reads as zero.
    Null,
    /// `vccz` (code 251): 1 when VCC is all zero.
    VccZ,
    /// `execz` (code 252): 1 when EXEC is all zero.
    ExecZ,
    /// `scc` (code 253): the scalar condition code as 0 / 1.
    Scc,
}

impl Operand {
    pub fn from_code(offset: usize, code: u16, literal: Option<u32>) -> Result<Self, DecodeError> {
        Ok(match code {
            0..=105 => Operand::Sgpr(code as u8),
            106 => Operand::VccLo,
            107 => Operand::VccHi,
            124 => Operand::M0,
            125 => Operand::Null,
            126 => Operand::ExecLo,
            127 => Operand::ExecHi,
            128..=192 => Operand::InlineInt((code as i32) - 128),
            193..=208 => Operand::InlineInt(-((code as i32) - 192)),
            240 => Operand::InlineFloat(0.5f32.to_bits()),
            241 => Operand::InlineFloat((-0.5f32).to_bits()),
            242 => Operand::InlineFloat(1.0f32.to_bits()),
            243 => Operand::InlineFloat((-1.0f32).to_bits()),
            244 => Operand::InlineFloat(2.0f32.to_bits()),
            245 => Operand::InlineFloat((-2.0f32).to_bits()),
            246 => Operand::InlineFloat(4.0f32.to_bits()),
            247 => Operand::InlineFloat((-4.0f32).to_bits()),
            248 => Operand::InlineFloat((0.15915494f32).to_bits()),
            251 => Operand::VccZ,
            252 => Operand::ExecZ,
            253 => Operand::Scc,
            255 => Operand::Literal(literal.unwrap_or(0)),
            256..=511 => Operand::Vgpr((code - 256) as u8),
            other => {
                return Err(DecodeError::UnsupportedOperand {
                    offset,
                    code: other,
                });
            }
        })
    }

    pub fn is_literal_code(code: u16) -> bool {
        code == 255
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Operand::Sgpr(s) => write!(f, "s{s}"),
            Operand::Vgpr(v) => write!(f, "v{v}"),
            Operand::VccLo => write!(f, "vcc_lo"),
            Operand::VccHi => write!(f, "vcc_hi"),
            Operand::ExecLo => write!(f, "exec_lo"),
            Operand::ExecHi => write!(f, "exec_hi"),
            Operand::M0 => write!(f, "m0"),
            Operand::InlineInt(i) => write!(f, "{i}"),
            Operand::InlineFloat(bits) => write!(f, "{}", f32::from_bits(bits)),
            Operand::Literal(lit) => write!(f, "0x{lit:08x}"),
            Operand::Null => write!(f, "null"),
            Operand::VccZ => write!(f, "vccz"),
            Operand::ExecZ => write!(f, "execz"),
            Operand::Scc => write!(f, "scc"),
        }
    }
}

/// Scalar destination register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarDst {
    Sgpr(u8),
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    M0,
    Null,
}

impl ScalarDst {
    pub fn from_code(offset: usize, code: u8) -> Result<Self, DecodeError> {
        Ok(match code {
            0..=105 => ScalarDst::Sgpr(code),
            106 => ScalarDst::VccLo,
            107 => ScalarDst::VccHi,
            124 => ScalarDst::M0,
            125 => ScalarDst::Null,
            126 => ScalarDst::ExecLo,
            127 => ScalarDst::ExecHi,
            other => {
                return Err(DecodeError::UnsupportedOperand {
                    offset,
                    code: other as u16,
                });
            }
        })
    }

    pub const fn to_code(self) -> u8 {
        match self {
            ScalarDst::Sgpr(s) => s,
            ScalarDst::VccLo => 106,
            ScalarDst::VccHi => 107,
            ScalarDst::M0 => 124,
            ScalarDst::Null => 125,
            ScalarDst::ExecLo => 126,
            ScalarDst::ExecHi => 127,
        }
    }
}

impl fmt::Display for ScalarDst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ScalarDst::Sgpr(s) => write!(f, "s{s}"),
            ScalarDst::VccLo => write!(f, "vcc_lo"),
            ScalarDst::VccHi => write!(f, "vcc_hi"),
            ScalarDst::ExecLo => write!(f, "exec_lo"),
            ScalarDst::ExecHi => write!(f, "exec_hi"),
            ScalarDst::M0 => write!(f, "m0"),
            ScalarDst::Null => write!(f, "null"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Eq,
    Le,
    Gt,
    /// Ordered not-equal (`v_cmp_lg_f32`, `0x05`) or integer not-equal (`s_cmp_lg_*`, `v_cmp_ne_*`).
    Lg,
    /// Unordered not-equal (`v_cmp_neq_f32`, `0x0D`) or integer not-equal.
    Ne,
    Ge,
}

/// SOP2 opcodes (`SOP2_Real_gfx10`, 7-bit field `w0[29:23]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarAlu2Op {
    AddU32,
    SubU32,
    AddI32,
    SubI32,
    AddcU32,
    AndB32,
    AndB64,
    OrB32,
    OrB64,
    XorB32,
    XorB64,
    LshlB32,
    LshrB32,
    AshrI32,
    MulI32,
    CselectB32,
    CselectB64,
    SubbU32,
    MinI32,
    MinU32,
    MaxI32,
    MaxU32,
    Andn2B32,
    Andn2B64,
    Orn2B32,
    Orn2B64,
    NandB64,
    NorB64,
    XnorB64,
    LshlB64,
    LshrB64,
    AshrI64,
    BfeU32,
    BfeI32,
    BfmB32,
    MulHiU32,
    MulHiI32,
    NandB32,
    NorB32,
    XnorB32,
    BfmB64,
    BfeU64,
    BfeI64,
    AbsdiffI32,
    Lshl1AddU32,
    Lshl2AddU32,
    Lshl3AddU32,
    Lshl4AddU32,
    PackLlB32B16,
    PackLhB32B16,
    PackHhB32B16,
}

impl ScalarAlu2Op {
    /// Register widths in dwords: `(sdst, ssrc0, ssrc1)`.
    pub fn widths(self) -> (u8, u8, u8) {
        use ScalarAlu2Op::*;
        match self {
            AndB64 | OrB64 | XorB64 | CselectB64 | Andn2B64 | Orn2B64 | NandB64 | NorB64
            | XnorB64 => (2, 2, 2),
            LshlB64 | LshrB64 | AshrI64 | BfeU64 | BfeI64 => (2, 2, 1),
            BfmB64 => (2, 1, 1),
            _ => (1, 1, 1),
        }
    }
}

/// SOP1 opcodes (`SOP1_Real_gfx10`, 8-bit field `w0[15:8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarAlu1Op {
    MovB32,
    MovB64,
    NotB64,
    Bcnt1I32B64,
    AndSaveExecB64,
    OrSaveExecB64,
    NotB32,
    CmovB32,
    CmovB64,
    Bcnt1I32B32,
    Ff1I32B32,
    Ff1I32B64,
    FlbitI32B32,
    /// `s_brev_b32` (bit reverse).
    BrevB32,
    SextI32I16,
    AbsI32,
    AndN2SaveExecB64,
    XorSaveExecB64,
    GetPcB64,
    SetPcB64,
    SwapPcB64,
    /// `s_wqm_b32/b64`: whole-quad mode (a quad is enabled when any of its 4 lanes is).
    WqmB32,
    WqmB64,
    BrevB64,
    Bcnt0I32B32,
    Bcnt0I32B64,
    Ff0I32B32,
    Ff0I32B64,
    FlbitI32B64,
    FlbitI32,
    FlbitI32I64,
    SextI32I8,
    Bitset0B32,
    Bitset0B64,
    Bitset1B32,
    Bitset1B64,
    OrN2SaveExecB64,
    NandSaveExecB64,
    NorSaveExecB64,
    XnorSaveExecB64,
    QuadmaskB32,
    QuadmaskB64,
    AndN1SaveExecB64,
    OrN1SaveExecB64,
    AndN1WrExecB64,
    AndN2WrExecB64,
    BitreplicateB64B32,
    AndSaveExecB32,
    OrSaveExecB32,
    XorSaveExecB32,
    AndN2SaveExecB32,
    OrN2SaveExecB32,
    NandSaveExecB32,
    NorSaveExecB32,
    XnorSaveExecB32,
    AndN1SaveExecB32,
    OrN1SaveExecB32,
    AndN1WrExecB32,
    AndN2WrExecB32,
}

impl ScalarAlu1Op {
    /// Register widths in dwords: `(sdst, ssrc0)`; `0` means the field is unused.
    pub fn widths(self) -> (u8, u8) {
        use ScalarAlu1Op::*;
        match self {
            MovB64 | NotB64 | CmovB64 | AndSaveExecB64 | OrSaveExecB64 | AndN2SaveExecB64
            | XorSaveExecB64 | SwapPcB64 | WqmB64 | BrevB64 | OrN2SaveExecB64 | NandSaveExecB64
            | NorSaveExecB64 | XnorSaveExecB64 | QuadmaskB64 | AndN1SaveExecB64
            | OrN1SaveExecB64 | AndN1WrExecB64 | AndN2WrExecB64 => (2, 2),
            Bcnt1I32B64 | Ff1I32B64 | Bcnt0I32B64 | Ff0I32B64 | FlbitI32B64 | FlbitI32I64 => (1, 2),
            Bitset0B64 | Bitset1B64 | BitreplicateB64B32 => (2, 1),
            GetPcB64 => (2, 0),
            SetPcB64 => (0, 2),
            _ => (1, 1),
        }
    }

    pub fn is_saveexec(self) -> bool {
        use ScalarAlu1Op::*;
        matches!(
            self,
            AndSaveExecB64
                | OrSaveExecB64
                | AndN2SaveExecB64
                | XorSaveExecB64
                | OrN2SaveExecB64
                | NandSaveExecB64
                | NorSaveExecB64
                | XnorSaveExecB64
                | AndN1SaveExecB64
                | OrN1SaveExecB64
                | AndN1WrExecB64
                | AndN2WrExecB64
                | AndSaveExecB32
                | OrSaveExecB32
                | XorSaveExecB32
                | AndN2SaveExecB32
                | OrN2SaveExecB32
                | NandSaveExecB32
                | NorSaveExecB32
                | XnorSaveExecB32
                | AndN1SaveExecB32
                | OrN1SaveExecB32
                | AndN1WrExecB32
                | AndN2WrExecB32
        )
    }

    /// `*_wrexec`: the result is written to both `sdst` and EXEC (the old EXEC is not saved).
    pub fn is_wrexec(self) -> bool {
        use ScalarAlu1Op::*;
        matches!(
            self,
            AndN1WrExecB64 | AndN2WrExecB64 | AndN1WrExecB32 | AndN2WrExecB32
        )
    }

    /// 32-bit lane-mask form of a saveexec / wrexec op (wave32 code).
    pub fn is_exec_b32(self) -> bool {
        use ScalarAlu1Op::*;
        matches!(
            self,
            AndSaveExecB32
                | OrSaveExecB32
                | XorSaveExecB32
                | AndN2SaveExecB32
                | OrN2SaveExecB32
                | NandSaveExecB32
                | NorSaveExecB32
                | XnorSaveExecB32
                | AndN1SaveExecB32
                | OrN1SaveExecB32
                | AndN1WrExecB32
                | AndN2WrExecB32
        )
    }
}

/// SOPK opcodes beyond `s_movk_i32` (`SOPK_Real32_gfx10`, 5-bit field `w0[27:23]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarKOp {
    CmovkI32,
    AddkI32,
    MulkI32,
    /// `s_waitcnt_vscnt sreg, simm16` (the `sdst` field names the source register).
    WaitcntVscnt,
    WaitcntVmcnt,
    WaitcntLgkmcnt,
    CmpkEqI32,
    CmpkLgI32,
    CmpkGtI32,
    CmpkGeI32,
    CmpkLtI32,
    CmpkLeI32,
    CmpkEqU32,
    CmpkLgU32,
    CmpkGtU32,
    CmpkGeU32,
    CmpkLtU32,
    CmpkLeU32,
}

impl ScalarKOp {
    pub fn is_waitcnt(self) -> bool {
        matches!(
            self,
            ScalarKOp::WaitcntVscnt | ScalarKOp::WaitcntVmcnt | ScalarKOp::WaitcntLgkmcnt
        )
    }

    /// `s_cmpk_*`: `(cmp, signed)`; the `sdst` field names the compared register.
    pub fn cmpk(self) -> Option<(CmpOp, bool)> {
        use ScalarKOp::*;
        Some(match self {
            CmpkEqI32 => (CmpOp::Eq, true),
            CmpkLgI32 => (CmpOp::Lg, true),
            CmpkGtI32 => (CmpOp::Gt, true),
            CmpkGeI32 => (CmpOp::Ge, true),
            CmpkLtI32 => (CmpOp::Lt, true),
            CmpkLeI32 => (CmpOp::Le, true),
            CmpkEqU32 => (CmpOp::Eq, false),
            CmpkLgU32 => (CmpOp::Lg, false),
            CmpkGtU32 => (CmpOp::Gt, false),
            CmpkGeU32 => (CmpOp::Ge, false),
            CmpkLtU32 => (CmpOp::Lt, false),
            CmpkLeU32 => (CmpOp::Le, false),
            _ => return None,
        })
    }
}

/// SOPP scheduling hints that carry no architectural state change for translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoppHintOp {
    Sleep,
    SetPrio,
    InstPrefetch,
    Clause,
    WaitcntDepctr,
    Wakeup,
    SendMsg,
    IcacheInv,
    IncPerfLevel,
    DecPerfLevel,
    TtraceData,
    RoundMode,
    DenormMode,
    TtraceDataImm,
}

/// SOPC opcodes beyond the 32-bit integer compares of [`Inst::Sopc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarCmpExtOp {
    /// `s_bitcmp0_b32`: SCC = bit `src1[4:0]` of `src0` is 0.
    Bitcmp0B32,
    Bitcmp1B32,
    Bitcmp0B64,
    Bitcmp1B64,
    CmpEqU64,
    CmpLgU64,
}

impl ScalarCmpExtOp {
    /// Register widths in dwords: `(ssrc0, ssrc1)`.
    pub fn widths(self) -> (u8, u8) {
        use ScalarCmpExtOp::*;
        match self {
            Bitcmp0B32 | Bitcmp1B32 => (1, 1),
            Bitcmp0B64 | Bitcmp1B64 => (2, 1),
            CmpEqU64 | CmpLgU64 => (2, 2),
        }
    }
}

/// VOP1 opcodes (`VOP1_Real_gfx10`; VOP3 form is `0x180 + op`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorAlu1Op {
    MovB32,
    CvtF32I32,
    CvtF32U32,
    CvtU32F32,
    CvtI32F32,
    RcpF32,
    SqrtF32,
    ReadFirstLaneB32,
    Nop,
    NotB32,
    BfrevB32,
    FfbhU32,
    FfblB32,
    FractF32,
    FloorF32,
    CeilF32,
    TruncF32,
    RndneF32,
    ExpF32,
    LogF32,
    RsqF32,
    SinF32,
    CosF32,
    CvtF32F16,
    CvtF16F32,
    CvtF32Ubyte0,
    CvtF32Ubyte1,
    CvtF32Ubyte2,
    CvtF32Ubyte3,
    CvtRpiI32F32,
    CvtFlrI32F32,
    CvtOffF32I4,
    RcpIflagF32,
    FfbhI32,
    FrexpExpI32F32,
    FrexpMantF32,
    /// `v_swap_b32`: exchanges `vdst` and the `src0` VGPR.
    SwapB32,
    CvtF16U16,
    CvtF16I16,
    CvtU16F16,
    CvtI16F16,
    RcpF16,
    SqrtF16,
    RsqF16,
    LogF16,
    ExpF16,
    FrexpMantF16,
    FrexpExpI16F16,
    FloorF16,
    CeilF16,
    TruncF16,
    RndneF16,
    FractF16,
    SinF16,
    CosF16,
    SatPkU8I16,
    CvtNormI16F16,
    CvtNormU16F16,
}

impl VectorAlu1Op {
    /// Source is interpreted as `f32` (VOP3 `abs`/`neg` input modifiers are meaningful).
    pub fn has_f32_src(self) -> bool {
        use VectorAlu1Op::*;
        matches!(
            self,
            CvtU32F32
                | CvtI32F32
                | RcpF32
                | SqrtF32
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
                | CvtF16F32
                | CvtRpiI32F32
                | CvtFlrI32F32
                | RcpIflagF32
                | FrexpExpI32F32
                | FrexpMantF32
        )
    }

    /// Operates on the low 16 bits as `f16` (source, result, or both).
    pub fn is_f16(self) -> bool {
        use VectorAlu1Op::*;
        matches!(
            self,
            CvtF16U16
                | CvtF16I16
                | CvtU16F16
                | CvtI16F16
                | RcpF16
                | SqrtF16
                | RsqF16
                | LogF16
                | ExpF16
                | FrexpMantF16
                | FrexpExpI16F16
                | FloorF16
                | CeilF16
                | TruncF16
                | RndneF16
                | FractF16
                | SinF16
                | CosF16
                | CvtNormI16F16
                | CvtNormU16F16
        )
    }

    /// Result is an `f32` (VOP3 `clamp` output modifier is meaningful).
    pub fn has_f32_dst(self) -> bool {
        use VectorAlu1Op::*;
        matches!(
            self,
            CvtF32I32
                | CvtF32U32
                | RcpF32
                | SqrtF32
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
                | CvtF32Ubyte0
                | CvtF32Ubyte1
                | CvtF32Ubyte2
                | CvtF32Ubyte3
                | CvtOffF32I4
                | RcpIflagF32
                | FrexpMantF32
        )
    }

    pub fn uses_fp(self) -> bool {
        self.has_f32_src() || self.has_f32_dst() || self.is_f16()
    }
}

/// VOP2 opcodes (`VOP2_Real_gfx10`; VOP3 form is `0x100 + op`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorAlu2Op {
    AddF32,
    SubF32,
    MulF32,
    FmacF32,
    MinF32,
    MaxF32,
    AddNcU32,
    SubNcU32,
    AndB32,
    OrB32,
    XorB32,
    LshlrevB32,
    LshrrevB32,
    AshrrevI32,
    CndmaskB32,
    SubrevF32,
    MulLegacyF32,
    MulU32U24,
    MulI32I24,
    MinI32,
    MaxI32,
    MinU32,
    MaxU32,
    SubrevNcU32,
    MacLegacyF32,
    MacF32,
    MulHiI32I24,
    MulHiU32U24,
    XnorB32,
    /// `v_cvt_pkrtz_f16_f32`: `{f16(src1), f16(src0)}` rounded toward zero.
    CvtPkrtzF16F32,
    AddF16,
    SubF16,
    SubrevF16,
    MulF16,
    FmacF16,
    MaxF16,
    MinF16,
    LdexpF16,
    PkFmacF16,
}

impl VectorAlu2Op {
    pub fn is_f32(self) -> bool {
        use VectorAlu2Op::*;
        matches!(
            self,
            AddF32
                | SubF32
                | SubrevF32
                | MulF32
                | MulLegacyF32
                | FmacF32
                | MinF32
                | MaxF32
                | MacLegacyF32
                | MacF32
                | CvtPkrtzF16F32
        )
    }

    pub fn is_f16(self) -> bool {
        use VectorAlu2Op::*;
        matches!(
            self,
            AddF16 | SubF16 | SubrevF16 | MulF16 | FmacF16 | MaxF16 | MinF16 | LdexpF16 | PkFmacF16
        )
    }

    /// Multiply-accumulate forms whose third source is the tied destination `v[vdst]`.
    pub fn is_accumulate(self) -> bool {
        use VectorAlu2Op::*;
        matches!(self, FmacF32 | MacF32 | MacLegacyF32 | FmacF16 | PkFmacF16)
    }
}

/// VOP2 forms with a mandatory 32-bit constant `K` (`VOP2_MADK`): always two dwords.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vop2KOp {
    /// `vdst = src0 * K + vsrc1` (unfused).
    MadmkF32,
    /// `vdst = src0 * vsrc1 + K` (unfused).
    MadakF32,
    /// `vdst = fma(src0, K, vsrc1)`.
    FmamkF32,
    /// `vdst = fma(src0, vsrc1, K)`.
    FmaakF32,
    FmamkF16,
    FmaakF16,
}

impl Vop2KOp {
    /// `K` is the multiplier (`*mk`) rather than the addend (`*ak`).
    pub fn k_is_multiplier(self) -> bool {
        matches!(
            self,
            Vop2KOp::MadmkF32 | Vop2KOp::FmamkF32 | Vop2KOp::FmamkF16
        )
    }

    pub fn is_f16(self) -> bool {
        matches!(self, Vop2KOp::FmamkF16 | Vop2KOp::FmaakF16)
    }

    pub fn is_fused(self) -> bool {
        !matches!(self, Vop2KOp::MadmkF32 | Vop2KOp::MadakF32)
    }
}

/// VOP3-only opcodes (10-bit `w0[25:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorAlu3Op {
    FmaF32,
    Med3F32,
    MulLoU32,
    LshlAddU32,
    MbcntLoU32B32,
    MbcntHiU32B32,
    ReadLaneB32,
    BfeU32,
    BfeI32,
    BfiB32,
    AlignbitB32,
    AlignbyteB32,
    MulHiU32,
    MulHiI32,
    Add3U32,
    LshlOrB32,
    AndOrB32,
    Or3B32,
    PermB32,
    MadLegacyF32,
    MadF32,
    MadI32I24,
    MadU32U24,
    CubeidF32,
    CubescF32,
    CubetcF32,
    CubemaF32,
    LerpU8,
    MullitF32,
    Min3F32,
    Min3I32,
    Min3U32,
    Max3F32,
    Max3I32,
    Max3U32,
    Med3I32,
    Med3U32,
    SadU8,
    SadHiU8,
    SadU16,
    SadU32,
    CvtPkU8F32,
    DivFixupF32,
    Xor3B32,
    /// 64-bit shifts: `vdst`/`src1` span two VGPRs, `src0` is the shift amount.
    LshlrevB64,
    LshrrevB64,
    AshrrevI64,
    XadU32,
    AddLshlU32,
    /// `v_writelane_b32 vdst, ssrc0, lane (ssrc1)`.
    WritelaneB32,
    LdexpF32,
    BfmB32,
    BcntU32B32,
    CvtPknormI16F32,
    CvtPknormU16F32,
    CvtPkU16U32,
    CvtPkI16I32,
    // 16-bit VOP3-only ops (`VOP3OpSel_Real_gfx10`): sources read bits [15:0] (or [31:16]
    // with `op_sel`), 16-bit results preserve the other half of `vdst` on gfx10.
    AddNcU16,
    SubNcU16,
    MulLoU16,
    LshrrevB16,
    AshrrevI16,
    MaxU16,
    MaxI16,
    MinU16,
    MinI16,
    AddNcI16,
    SubNcI16,
    LshlrevB16,
    /// `D[15:0] = S0.f16`, `D[31:16] = S1.f16`.
    PackB32F16,
    CvtPknormI16F16,
    CvtPknormU16F16,
    MadU16,
    MadI16,
    /// `D.u32 = S0.u16 * S1.u16 + S2.u32`.
    MadU32U16,
    /// `D.i32 = S0.i16 * S1.i16 + S2.i32`.
    MadI32I16,
    FmaF16,
    Min3F16,
    Min3I16,
    Min3U16,
    Max3F16,
    Max3I16,
    Max3U16,
    Med3F16,
    Med3I16,
    Med3U16,
    DivFixupF16,
}

impl VectorAlu3Op {
    /// `f16` float op: `abs` / `neg` / `clamp` / `op_sel` are meaningful.
    pub fn is_f16(self) -> bool {
        use VectorAlu3Op::*;
        matches!(
            self,
            PackB32F16
                | CvtPknormI16F16
                | CvtPknormU16F16
                | FmaF16
                | Min3F16
                | Max3F16
                | Med3F16
                | DivFixupF16
        )
    }

    /// 16-bit integer op (16-bit sources; `clamp` saturates, `abs` / `neg` do not exist).
    pub fn is_16bit_int(self) -> bool {
        use VectorAlu3Op::*;
        matches!(
            self,
            AddNcU16
                | SubNcU16
                | MulLoU16
                | LshrrevB16
                | AshrrevI16
                | MaxU16
                | MaxI16
                | MinU16
                | MinI16
                | AddNcI16
                | SubNcI16
                | LshlrevB16
                | MadU16
                | MadI16
                | MadU32U16
                | MadI32I16
                | Min3I16
                | Min3U16
                | Max3I16
                | Max3U16
                | Med3I16
                | Med3U16
        )
    }

    /// Accepts a non-zero VOP3 `op_sel` (16-bit source / destination half selects).
    pub fn takes_op_sel(self) -> bool {
        self.is_f16() || self.is_16bit_int()
    }

    /// The result is 32 bits wide (`op_sel[3]` has no effect).
    pub fn has_32bit_result(self) -> bool {
        use VectorAlu3Op::*;
        !self.takes_op_sel()
            || matches!(
                self,
                PackB32F16 | CvtPknormI16F16 | CvtPknormU16F16 | MadU32U16 | MadI32I16
            )
    }

    /// Float op: VOP3 `abs`/`neg`/`clamp`/`omod` modifiers are meaningful.
    pub fn is_f32(self) -> bool {
        use VectorAlu3Op::*;
        matches!(
            self,
            FmaF32
                | Med3F32
                | MadLegacyF32
                | MadF32
                | CubeidF32
                | CubescF32
                | CubetcF32
                | CubemaF32
                | MullitF32
                | Min3F32
                | Max3F32
                | DivFixupF32
                | LdexpF32
                | CvtPkU8F32
                | CvtPknormI16F32
                | CvtPknormU16F32
        )
    }

    /// 64-bit shift (`vdst` and `src1` are VGPR pairs).
    pub fn is_shift64(self) -> bool {
        use VectorAlu3Op::*;
        matches!(self, LshlrevB64 | LshrrevB64 | AshrrevI64)
    }
}

/// VOP3P opcodes (`VOP3P_Real_gfx10`, 7-bit field `w0[22:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vop3pOp {
    PkMadI16,
    PkMulLoU16,
    PkAddI16,
    PkSubI16,
    PkLshlrevB16,
    PkLshrrevB16,
    PkAshrrevI16,
    PkMaxI16,
    PkMinI16,
    PkMadU16,
    PkAddU16,
    PkSubU16,
    PkMaxU16,
    PkMinU16,
    PkFmaF16,
    PkAddF16,
    PkMulF16,
    PkMinF16,
    PkMaxF16,
    /// `v_fma_mix_f32`: `f32` result of `fma(a, b, c)` with per-source `f32`/`f16` selection.
    FmaMixF32,
    /// `v_fma_mixlo_f16`: `f16` result written to `vdst[15:0]` (upper half preserved).
    FmaMixloF16,
    /// `v_fma_mixhi_f16`: `f16` result written to `vdst[31:16]` (lower half preserved).
    FmaMixhiF16,
}

impl Vop3pOp {
    pub fn src_count(self) -> u8 {
        use Vop3pOp::*;
        match self {
            PkMadI16 | PkMadU16 | PkFmaF16 | FmaMixF32 | FmaMixloF16 | FmaMixhiF16 => 3,
            _ => 2,
        }
    }

    pub fn is_fma_mix(self) -> bool {
        matches!(
            self,
            Vop3pOp::FmaMixF32 | Vop3pOp::FmaMixloF16 | Vop3pOp::FmaMixhiF16
        )
    }

    pub fn is_float(self) -> bool {
        use Vop3pOp::*;
        matches!(self, PkFmaF16 | PkAddF16 | PkMulF16 | PkMinF16 | PkMaxF16) || self.is_fma_mix()
    }
}

/// Operand type of a vector compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcmpType {
    F16,
    F32,
    F64,
    I16,
    I32,
    I64,
    U16,
    U32,
    U64,
}

impl VcmpType {
    pub fn is_float(self) -> bool {
        matches!(self, VcmpType::F16 | VcmpType::F32 | VcmpType::F64)
    }

    pub fn is_signed(self) -> bool {
        matches!(self, VcmpType::I16 | VcmpType::I32 | VcmpType::I64)
    }

    /// Operand width in dwords.
    pub fn dwords(self) -> u8 {
        match self {
            VcmpType::F64 | VcmpType::I64 | VcmpType::U64 => 2,
            _ => 1,
        }
    }
}

/// Vector compare predicate. Float compares use all 16 orderings; integer compares use
/// `F, Lt, Eq, Le, Gt, Lg (= ne), Ge, Tru`. `Class` is `v_cmp_class_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcmpPred {
    F,
    Lt,
    Eq,
    Le,
    Gt,
    Lg,
    Ge,
    O,
    U,
    Nge,
    Nlg,
    Ngt,
    Nle,
    Neq,
    Nlt,
    Tru,
    Class,
}

impl VcmpPred {
    const FLOAT: [VcmpPred; 16] = [
        VcmpPred::F,
        VcmpPred::Lt,
        VcmpPred::Eq,
        VcmpPred::Le,
        VcmpPred::Gt,
        VcmpPred::Lg,
        VcmpPred::Ge,
        VcmpPred::O,
        VcmpPred::U,
        VcmpPred::Nge,
        VcmpPred::Nlg,
        VcmpPred::Ngt,
        VcmpPred::Nle,
        VcmpPred::Neq,
        VcmpPred::Nlt,
        VcmpPred::Tru,
    ];
    const INT: [VcmpPred; 8] = [
        VcmpPred::F,
        VcmpPred::Lt,
        VcmpPred::Eq,
        VcmpPred::Le,
        VcmpPred::Gt,
        VcmpPred::Lg,
        VcmpPred::Ge,
        VcmpPred::Tru,
    ];
}

/// Fully general vector compare (`VOPC_Real_gfx10` 8-bit opcode space).
///
/// GFX10 `v_cmpx_*` (`cmpx`) writes only EXEC: `EXEC &= result`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VcmpOp {
    pub pred: VcmpPred,
    pub ty: VcmpType,
    pub cmpx: bool,
}

impl VcmpOp {
    pub fn from_opcode(opcode: u32) -> Option<Self> {
        use VcmpType::*;
        if opcode > 0xFF {
            return None;
        }
        let cmpx = (opcode & 0x10) != 0;
        let base = opcode & !0x10;
        let row = base >> 4;
        let lo = (base & 0xF) as usize;
        let (pred, ty) = match (row, lo) {
            (0x0, _) => (VcmpPred::FLOAT[lo], F32),
            (0x2, _) => (VcmpPred::FLOAT[lo], F64),
            (0x8, 0..=7) => (VcmpPred::INT[lo], I32),
            (0xA, 0..=7) => (VcmpPred::INT[lo], I64),
            (0xC, 0..=7) => (VcmpPred::INT[lo], U32),
            (0xE, 0..=7) => (VcmpPred::INT[lo], U64),
            (0x8, 8) => (VcmpPred::Class, F32),
            (0xA, 8) => (VcmpPred::Class, F64),
            (0x8, 15) => (VcmpPred::Class, F16),
            (0x8, 9..=14) => (VcmpPred::INT[lo - 8], I16),
            (0xA, 9..=14) => (VcmpPred::INT[lo - 8], U16),
            (0xC, _) => (VcmpPred::FLOAT[lo - 8], F16),
            (0xE, _) => (VcmpPred::FLOAT[lo], F16),
            _ => return None,
        };
        Some(VcmpOp { pred, ty, cmpx })
    }

    pub fn opcode(self) -> u32 {
        use VcmpType::*;
        let fidx = || {
            VcmpPred::FLOAT
                .iter()
                .position(|&p| p == self.pred)
                .expect("float compare predicate") as u32
        };
        let iidx = || {
            VcmpPred::INT
                .iter()
                .position(|&p| p == self.pred)
                .expect("integer compare predicate") as u32
        };
        let base = match (self.ty, self.pred) {
            (F32, VcmpPred::Class) => 0x88,
            (F64, VcmpPred::Class) => 0xA8,
            (F16, VcmpPred::Class) => 0x8F,
            (F32, _) => fidx(),
            (F64, _) => 0x20 + fidx(),
            (F16, _) => {
                let i = fidx();
                if i < 8 { 0xC8 + i } else { 0xE0 + i }
            }
            (I32, _) => 0x80 + iidx(),
            (I64, _) => 0xA0 + iidx(),
            (U32, _) => 0xC0 + iidx(),
            (U64, _) => 0xE0 + iidx(),
            (I16, _) => 0x88 + iidx(),
            (U16, _) => 0xA8 + iidx(),
        };
        base | if self.cmpx { 0x10 } else { 0 }
    }

    /// The `(cmp, is_float, signed)` triple of the legacy [`Inst::Vopc`] subset, if this
    /// compare belongs to it.
    pub fn legacy(self) -> Option<(CmpOp, bool, bool)> {
        if self.cmpx {
            return None;
        }
        let float = self.ty == VcmpType::F32;
        if !float && !matches!(self.ty, VcmpType::I32 | VcmpType::U32) {
            return None;
        }
        let cmp = match self.pred {
            VcmpPred::Lt => CmpOp::Lt,
            VcmpPred::Eq => CmpOp::Eq,
            VcmpPred::Le => CmpOp::Le,
            VcmpPred::Gt => CmpOp::Gt,
            VcmpPred::Lg if float => CmpOp::Lg,
            VcmpPred::Lg => CmpOp::Ne,
            VcmpPred::Ge => CmpOp::Ge,
            VcmpPred::Neq if float => CmpOp::Ne,
            _ => return None,
        };
        Some((cmp, float, self.ty != VcmpType::U32))
    }
}

/// SDWA sub-dword selector (`SdwaSel` in LLVM `SIDefines.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdwaSel {
    Byte0,
    Byte1,
    Byte2,
    Byte3,
    Word0,
    Word1,
    Dword,
}

impl SdwaSel {
    pub fn from_bits(bits: u32) -> Option<Self> {
        Some(match bits & 7 {
            0 => SdwaSel::Byte0,
            1 => SdwaSel::Byte1,
            2 => SdwaSel::Byte2,
            3 => SdwaSel::Byte3,
            4 => SdwaSel::Word0,
            5 => SdwaSel::Word1,
            6 => SdwaSel::Dword,
            _ => return None,
        })
    }

    pub fn to_bits(self) -> u32 {
        self as u32
    }

    /// `(bit offset, bit width)` of the selected field.
    pub fn field(self) -> (u32, u32) {
        match self {
            SdwaSel::Byte0 => (0, 8),
            SdwaSel::Byte1 => (8, 8),
            SdwaSel::Byte2 => (16, 8),
            SdwaSel::Byte3 => (24, 8),
            SdwaSel::Word0 => (0, 16),
            SdwaSel::Word1 => (16, 16),
            SdwaSel::Dword => (0, 32),
        }
    }
}

/// What happens to the destination bits outside `dst_sel` (`DstUnused`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdwaDstUnused {
    Pad,
    Sext,
    Preserve,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdwaOp {
    Vop1(VectorAlu1Op),
    Vop2(VectorAlu2Op),
    Vopc(VcmpOp),
    /// `v_*_co_ci_u32_sdwa`: implicit VCC carry-in / carry-out.
    Carry(VectorCarryOp),
}

/// One SDWA source: operand, sub-dword select and input modifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdwaSrc {
    pub operand: Operand,
    pub sel: SdwaSel,
    /// Sign-extend the selected field (integer ops).
    pub sext: bool,
    pub neg: bool,
    pub abs: bool,
}

/// `VOP1/VOP2/VOPC` with sub-dword addressing (`VOP_SDWA9Ae` / `VOP_SDWA9Be`, src0 = `0xF9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdwaInst {
    pub op: SdwaOp,
    /// Destination VGPR (VOP1 / VOP2).
    pub vdst: u8,
    /// Destination mask register (VOPC; VCC unless the explicit-`sdst` bit is set).
    pub sdst: ScalarDst,
    pub src0: SdwaSrc,
    pub src1: Option<SdwaSrc>,
    pub dst_sel: SdwaSel,
    pub dst_unused: SdwaDstUnused,
    pub clamp: bool,
    pub omod: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DppOp {
    Vop1(VectorAlu1Op),
    Vop2(VectorAlu2Op),
    /// VOPC with a DPP `src0`: the result goes to VCC (EXEC for `cmpx`); `vdst` is unused.
    Vopc(VcmpOp),
    /// `v_{add,sub,subrev}_co_ci_u32` (VOP2 `0x28..0x2a`): implicit VCC carry-in / carry-out.
    Carry(VectorCarryOp),
}

/// Data-parallel-primitive lane selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DppCtrl {
    /// `VOP_DPPe` (src0 = `0xFA`): 9-bit `dpp_ctrl` (`DppCtrl` in LLVM `SIDefines.h`).
    Dpp16 {
        dpp_ctrl: u16,
        fi: bool,
        bound_ctrl: bool,
        bank_mask: u8,
        row_mask: u8,
    },
    /// `VOP_DPP8e` (src0 = `0xE9` / `0xEA` with fetch-inactive): 8 x 3-bit lane selects.
    Dpp8 { lane_sel: u32, fi: bool },
}

/// `VOP1/VOP2` whose first source is read from another lane of the same row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DppInst {
    pub op: DppOp,
    pub vdst: u8,
    /// The permuted source VGPR.
    pub vsrc0: u8,
    /// Second (same-lane) source of VOP2 ops.
    pub vsrc1: Option<u8>,
    pub ctrl: DppCtrl,
    pub src0_neg: bool,
    pub src0_abs: bool,
    pub src1_neg: bool,
    pub src1_abs: bool,
}

impl DppInst {
    /// Source lane (within the wave) feeding `lane`, or `None` when it is out of bounds
    /// (or the control is a wave-level shift this helper does not model).
    /// Rows are 16 lanes; `quad_perm` / `row_*` never cross a row.
    pub fn source_lane(&self, lane: u32) -> Option<u32> {
        let row = lane & !15;
        let i = lane & 15;
        match self.ctrl {
            DppCtrl::Dpp8 { lane_sel, .. } => {
                let sel = (lane_sel >> (3 * (lane & 7))) & 7;
                Some((lane & !7) | sel)
            }
            DppCtrl::Dpp16 { dpp_ctrl, .. } => {
                let n = dpp_ctrl as u32 & 15;
                match dpp_ctrl {
                    0x000..=0x0FF => {
                        let sel = (dpp_ctrl as u32 >> (2 * (lane & 3))) & 3;
                        Some((lane & !3) | sel)
                    }
                    0x101..=0x10F => (i + n < 16).then_some(row | (i + n)),
                    0x111..=0x11F => (i >= n).then(|| row | (i - n)),
                    0x121..=0x12F => Some(row | ((i + 16 - n) & 15)),
                    0x140 => Some(row | (15 - i)),
                    0x141 => Some(row | (i & 8) | (7 - (i & 7))),
                    _ => None,
                }
            }
        }
    }
}

/// Carry-chain VALU ops: VOP3B (`sdst` carry-out in `w0[14:8]`) or the VOP2 `vcc` form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorCarryOp {
    AddCoU32,
    SubCoU32,
    SubrevCoU32,
    AddCoCiU32,
    SubCoCiU32,
    SubrevCoCiU32,
}

impl VectorCarryOp {
    pub fn has_carry_in(self) -> bool {
        matches!(
            self,
            VectorCarryOp::AddCoCiU32 | VectorCarryOp::SubCoCiU32 | VectorCarryOp::SubrevCoCiU32
        )
    }
}

/// `v_permlane16_b32` / `v_permlanex16_b32` (VOP3 `0x377` / `0x378`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermlaneOp {
    Permlane16B32,
    Permlanex16B32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchCond {
    Always,
    Scc0,
    Scc1,
    VccZ,
    VccNz,
    ExecZ,
    ExecNz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalMemOp {
    LoadDword,
    LoadDwordx2,
    LoadDwordx4,
    StoreDword,
    StoreDwordx2,
    StoreDwordx4,
    LoadUbyte,
    LoadSbyte,
    LoadUshort,
    LoadSshort,
    LoadDwordx3,
    StoreByte,
    StoreShort,
    StoreDwordx3,
}

impl GlobalMemOp {
    pub fn is_load(self) -> bool {
        use GlobalMemOp::*;
        matches!(
            self,
            LoadDword
                | LoadDwordx2
                | LoadDwordx3
                | LoadDwordx4
                | LoadUbyte
                | LoadSbyte
                | LoadUshort
                | LoadSshort
        )
    }

    /// Number of data VGPRs read (store) or written (load).
    pub fn data_dwords(self) -> u8 {
        use GlobalMemOp::*;
        match self {
            LoadDwordx2 | StoreDwordx2 => 2,
            LoadDwordx3 | StoreDwordx3 => 3,
            LoadDwordx4 | StoreDwordx4 => 4,
            _ => 1,
        }
    }

    /// Bytes accessed for sub-dword ops (`1` or `2`), `None` for full-dword ops.
    pub fn sub_dword_bytes(self) -> Option<u8> {
        use GlobalMemOp::*;
        match self {
            LoadUbyte | LoadSbyte | StoreByte => Some(1),
            LoadUshort | LoadSshort | StoreShort => Some(2),
            _ => None,
        }
    }
}

/// Single-address DS ops: one byte address `v[addr] + offset1:offset0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsOp {
    WriteB32,
    ReadB32,
    AddU32,
    BpermuteB32,
    AddRtnU32,
    /// `ds_swizzle_b32`: the 16-bit pattern is `offset1:offset0`.
    SwizzleB32,
    MaxI32,
    MinU32,
    MaxU32,
    AndB32,
    OrB32,
    /// 16-bit store of `data0[15:0]`.
    WriteB16,
    SubRtnU32,
    WrxchgRtnB32,
    /// Zero-extended 16-bit load.
    ReadU16,
    /// `ds_read_u16_d16`: 16-bit load into `vdst[15:0]`, upper half preserved.
    ReadU16D16,
    /// `ds_read_u16_d16_hi`: 16-bit load into `vdst[31:16]`, lower half preserved.
    ReadU16D16Hi,
    /// `ds_append`: per-wave counter at `M0.base + offset`, incremented by the number of
    /// active lanes; every active lane receives the old value. `addr` is unused.
    Append,
    WriteB64,
    ReadB64,
    WriteB96,
    ReadB96,
    WriteB128,
    ReadB128,
}

impl DsOp {
    /// Dwords read from `data0..` (stores and atomics).
    pub fn data_dwords(self) -> u8 {
        use DsOp::*;
        match self {
            WriteB32 | AddU32 | AddRtnU32 | MaxI32 | MinU32 | MaxU32 | AndB32 | OrB32
            | WriteB16 | SubRtnU32 | WrxchgRtnB32 | BpermuteB32 => 1,
            WriteB64 => 2,
            WriteB96 => 3,
            WriteB128 => 4,
            _ => 0,
        }
    }

    /// Dwords written to `vdst..` (loads and returning atomics).
    pub fn rtn_dwords(self) -> u8 {
        use DsOp::*;
        match self {
            ReadB32 | AddRtnU32 | SubRtnU32 | WrxchgRtnB32 | ReadU16 | ReadU16D16
            | ReadU16D16Hi | Append | BpermuteB32 | SwizzleB32 => 1,
            ReadB64 => 2,
            ReadB96 => 3,
            ReadB128 => 4,
            _ => 0,
        }
    }

    /// Reads the `addr` VGPR (`ds_append` addresses through M0 only).
    pub fn uses_addr(self) -> bool {
        self != DsOp::Append
    }

    /// Touches LDS memory (`ds_swizzle` / `ds_bpermute` are cross-lane only).
    pub fn uses_lds(self) -> bool {
        !matches!(self, DsOp::SwizzleB32 | DsOp::BpermuteB32)
    }
}

/// Two-address DS ops (`offset0` / `offset1` scaled by [`Ds2Op::stride_bytes`]), plus
/// `ds_cmpst_rtn_b32`, which shares the `data0` / `data1` shape but takes one 16-bit byte
/// offset `offset1:offset0` (`data0` = compare value, `data1` = new value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ds2Op {
    Write2B32,
    Read2B32,
    Write2St64B32,
    Read2St64B32,
    Write2B64,
    Write2St64B64,
    Read2B64,
    CmpstRtnB32,
}

impl Ds2Op {
    /// Byte stride of `offset0` / `offset1` (`0` for `ds_cmpst_rtn_b32`).
    pub fn stride_bytes(self) -> u32 {
        use Ds2Op::*;
        match self {
            Write2B32 | Read2B32 => 4,
            Write2St64B32 | Read2St64B32 => 256,
            Write2B64 | Read2B64 => 8,
            Write2St64B64 => 512,
            CmpstRtnB32 => 0,
        }
    }

    /// Dwords per address slot.
    pub fn slot_dwords(self) -> u8 {
        use Ds2Op::*;
        match self {
            Write2B64 | Write2St64B64 | Read2B64 => 2,
            _ => 1,
        }
    }

    pub fn is_write(self) -> bool {
        use Ds2Op::*;
        matches!(self, Write2B32 | Write2St64B32 | Write2B64 | Write2St64B64)
    }

    pub fn is_read(self) -> bool {
        use Ds2Op::*;
        matches!(self, Read2B32 | Read2St64B32 | Read2B64)
    }
}

/// Scalar memory loads (`SMEM_Real_gfx10`, `w0[31:26] == 0b111101`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmemOp {
    LoadDword,
    LoadDwordx2,
    LoadDwordx4,
    LoadDwordx8,
    LoadDwordx16,
    BufferLoadDword,
    BufferLoadDwordx2,
    BufferLoadDwordx4,
    BufferLoadDwordx8,
    BufferLoadDwordx16,
}

impl SmemOp {
    pub fn dwords(self) -> u8 {
        use SmemOp::*;
        match self {
            LoadDword | BufferLoadDword => 1,
            LoadDwordx2 | BufferLoadDwordx2 => 2,
            LoadDwordx4 | BufferLoadDwordx4 => 4,
            LoadDwordx8 | BufferLoadDwordx8 => 8,
            LoadDwordx16 | BufferLoadDwordx16 => 16,
        }
    }

    /// `s_buffer_load_*` takes a 128-bit buffer descriptor in `sbase..sbase+4`.
    pub fn is_buffer(self) -> bool {
        use SmemOp::*;
        matches!(
            self,
            BufferLoadDword
                | BufferLoadDwordx2
                | BufferLoadDwordx4
                | BufferLoadDwordx8
                | BufferLoadDwordx16
        )
    }
}

/// Untyped buffer ops (`MUBUF_Real_gfx10`, `w0[31:26] == 0b111000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MubufOp {
    LoadDword,
    LoadDwordx2,
    LoadDwordx3,
    LoadDwordx4,
    StoreDword,
    StoreDwordx2,
    StoreDwordx3,
    StoreDwordx4,
    /// `buffer_load_format_*`: the element format comes from the buffer descriptor.
    LoadFormatX,
    LoadFormatXy,
    LoadFormatXyz,
    LoadFormatXyzw,
    StoreFormatX,
    StoreFormatXy,
    StoreFormatXyz,
    StoreFormatXyzw,
    LoadUbyte,
    LoadSbyte,
    LoadUshort,
    LoadSshort,
    StoreByte,
    StoreShort,
    /// `buffer_{load,store}_format_d16_*`: 16-bit components, two per VGPR.
    LoadFormatD16X,
    LoadFormatD16Xy,
    LoadFormatD16Xyz,
    LoadFormatD16Xyzw,
    StoreFormatD16X,
    StoreFormatD16Xy,
    StoreFormatD16Xyz,
    StoreFormatD16Xyzw,
}

impl MubufOp {
    pub fn is_load(self) -> bool {
        use MubufOp::*;
        matches!(
            self,
            LoadDword
                | LoadDwordx2
                | LoadDwordx3
                | LoadDwordx4
                | LoadFormatX
                | LoadFormatXy
                | LoadFormatXyz
                | LoadFormatXyzw
                | LoadUbyte
                | LoadSbyte
                | LoadUshort
                | LoadSshort
                | LoadFormatD16X
                | LoadFormatD16Xy
                | LoadFormatD16Xyz
                | LoadFormatD16Xyzw
        )
    }

    pub fn data_dwords(self) -> u8 {
        use MubufOp::*;
        match self {
            LoadDwordx2 | StoreDwordx2 | LoadFormatXy | StoreFormatXy => 2,
            LoadDwordx3 | StoreDwordx3 | LoadFormatXyz | StoreFormatXyz => 3,
            LoadDwordx4 | StoreDwordx4 | LoadFormatXyzw | StoreFormatXyzw => 4,
            LoadFormatD16Xyz | StoreFormatD16Xyz | LoadFormatD16Xyzw | StoreFormatD16Xyzw => 2,
            _ => 1,
        }
    }

    /// Typed access through the descriptor's format (`buffer_*_format_*`).
    pub fn is_format(self) -> bool {
        use MubufOp::*;
        matches!(
            self,
            LoadFormatX
                | LoadFormatXy
                | LoadFormatXyz
                | LoadFormatXyzw
                | StoreFormatX
                | StoreFormatXy
                | StoreFormatXyz
                | StoreFormatXyzw
        ) || self.is_d16()
    }

    /// 16-bit-component format access (`*_format_d16_*`).
    pub fn is_d16(self) -> bool {
        (0x80..=0x87).contains(&self.opcode())
    }

    /// Components of a format op (`x` = 1 .. `xyzw` = 4); `0` for untyped ops.
    pub fn format_components(self) -> u8 {
        if self.is_format() {
            (self.opcode() & 3) as u8 + 1
        } else {
            0
        }
    }

    /// `(bytes, sign-extend)` for sub-dword ops.
    pub fn sub_dword(self) -> Option<(u8, bool)> {
        use MubufOp::*;
        match self {
            LoadUbyte | StoreByte => Some((1, false)),
            LoadSbyte => Some((1, true)),
            LoadUshort | StoreShort => Some((2, false)),
            LoadSshort => Some((2, true)),
            _ => None,
        }
    }
}

/// Untyped 32-bit buffer atomics (`MUBUF_Real_Atomics_gfx10` / `_gfx6_gfx7_gfx10`, `0x30..0x3d`).
/// With `glc = 1` the pre-op memory value is returned in `vdata`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MubufAtomicOp {
    Swap,
    /// `vdata` = new value, `vdata + 1` = compare value; returns the old value in `vdata`.
    Cmpswap,
    Add,
    Sub,
    Smin,
    Umin,
    Smax,
    Umax,
    And,
    Or,
    Xor,
    Inc,
    Dec,
}

impl MubufAtomicOp {
    /// Data VGPRs read.
    pub fn data_dwords(self) -> u8 {
        if self == MubufAtomicOp::Cmpswap { 2 } else { 1 }
    }
}

/// Typed buffer ops (`MTBUF_Real_gfx10`, `w0[31:26] == 0b111010`); the element format is
/// the instruction's 7-bit `format` field (GFX10 unified `BUF_FMT_*` numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtbufOp {
    LoadFormatX,
    LoadFormatXy,
    LoadFormatXyz,
    LoadFormatXyzw,
    StoreFormatX,
    StoreFormatXy,
    StoreFormatXyz,
    StoreFormatXyzw,
    LoadFormatD16X,
    LoadFormatD16Xy,
    LoadFormatD16Xyz,
    LoadFormatD16Xyzw,
    StoreFormatD16X,
    StoreFormatD16Xy,
    StoreFormatD16Xyz,
    StoreFormatD16Xyzw,
}

impl MtbufOp {
    pub fn is_load(self) -> bool {
        (self.opcode() & 4) == 0
    }

    pub fn is_d16(self) -> bool {
        (self.opcode() & 8) != 0
    }

    /// Number of components read or written.
    pub fn components(self) -> u8 {
        (self.opcode() & 3) as u8 + 1
    }

    /// Data VGPRs (D16 packs two components per register).
    pub fn data_dwords(self) -> u8 {
        if self.is_d16() {
            self.components().div_ceil(2)
        } else {
            self.components()
        }
    }
}

/// Numeric interpretation of a buffer element component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufNumeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// Decoded GFX10 unified buffer format (`BUF_FMT_*`): component bit widths in memory order
/// (x first, starting at bit 0) and the numeric type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufFormat {
    pub bits: [u8; 4],
    pub components: u8,
    pub numeric: BufNumeric,
}

impl BufFormat {
    /// Decode the 7-bit GFX10 `format` field; `None` for `INVALID` / reserved values.
    pub fn from_gfx10(format: u8) -> Option<Self> {
        use BufNumeric::*;
        const SIX: [BufNumeric; 6] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
        const SEVEN: [BufNumeric; 7] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
        let f = |bits: [u8; 4], components: u8, numeric| {
            Some(BufFormat {
                bits,
                components,
                numeric,
            })
        };
        let k = format as usize;
        match format {
            1..=6 => f([8, 0, 0, 0], 1, SIX[k - 1]),
            7..=13 => f([16, 0, 0, 0], 1, SEVEN[k - 7]),
            14..=19 => f([8, 8, 0, 0], 2, SIX[k - 14]),
            20 => f([32, 0, 0, 0], 1, Uint),
            21 => f([32, 0, 0, 0], 1, Sint),
            22 => f([32, 0, 0, 0], 1, Float),
            23..=29 => f([16, 16, 0, 0], 2, SEVEN[k - 23]),
            // Packed formats are named most-significant field first.
            30..=36 => f([11, 11, 10, 0], 3, SEVEN[k - 30]), // 10_11_11
            37..=43 => f([10, 11, 11, 0], 3, SEVEN[k - 37]), // 11_11_10
            44..=49 => f([2, 10, 10, 10], 4, SIX[k - 44]),   // 10_10_10_2
            50..=55 => f([10, 10, 10, 2], 4, SIX[k - 50]),   // 2_10_10_10
            56..=61 => f([8, 8, 8, 8], 4, SIX[k - 56]),
            62 => f([32, 32, 0, 0], 2, Uint),
            63 => f([32, 32, 0, 0], 2, Sint),
            64 => f([32, 32, 0, 0], 2, Float),
            65..=71 => f([16, 16, 16, 16], 4, SEVEN[k - 65]),
            72 => f([32, 32, 32, 0], 3, Uint),
            73 => f([32, 32, 32, 0], 3, Sint),
            74 => f([32, 32, 32, 0], 3, Float),
            75 => f([32, 32, 32, 32], 4, Uint),
            76 => f([32, 32, 32, 32], 4, Sint),
            77 => f([32, 32, 32, 32], 4, Float),
            _ => None,
        }
    }

    /// Total element size in bytes.
    pub fn bytes(&self) -> u32 {
        self.bits.iter().map(|&b| b as u32).sum::<u32>() / 8
    }
}

/// Image ops (`MIMG` gfx10 opcode column of `mimgopc<>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MimgOp {
    Load,
    LoadMip,
    LoadPck,
    LoadPckSgn,
    LoadMipPck,
    LoadMipPckSgn,
    Store,
    StoreMip,
    StorePck,
    StoreMipPck,
    GetResinfo,
    AtomicSwap,
    AtomicCmpswap,
    AtomicAdd,
    AtomicSub,
    AtomicSmin,
    AtomicUmin,
    AtomicSmax,
    AtomicUmax,
    AtomicAnd,
    AtomicOr,
    AtomicXor,
    AtomicInc,
    AtomicDec,
    Sample,
    SampleCl,
    SampleD,
    SampleDCl,
    SampleL,
    SampleB,
    SampleBCl,
    SampleLz,
    SampleC,
    SampleCCl,
    SampleCD,
    SampleCDCl,
    SampleCL,
    SampleCB,
    SampleCBCl,
    SampleCLz,
    SampleO,
    SampleClO,
    SampleDO,
    SampleDClO,
    SampleLO,
    SampleBO,
    SampleBClO,
    SampleLzO,
    SampleCO,
    SampleCClO,
    SampleCDO,
    SampleCDClO,
    SampleCLO,
    SampleCBO,
    SampleCBClO,
    SampleCLzO,
    Gather4,
    Gather4Cl,
    Gather4L,
    Gather4B,
    Gather4BCl,
    Gather4Lz,
    Gather4C,
    Gather4CCl,
    Gather4CL,
    Gather4CB,
    Gather4CBCl,
    Gather4CLz,
    Gather4O,
    Gather4ClO,
    Gather4LO,
    Gather4BO,
    Gather4BClO,
    Gather4LzO,
    Gather4CO,
    Gather4CClO,
    Gather4CLO,
    Gather4CBO,
    Gather4CBClO,
    Gather4CLzO,
    GetLod,
    SampleCoarseD,
    SampleCoarseDCl,
    SampleCCoarseD,
    SampleCCoarseDCl,
    SampleCoarseDO,
    SampleCoarseDClO,
    SampleCCoarseDO,
    SampleCCoarseDClO,
    MsaaLoad,
    BvhIntersectRay,
    Bvh64IntersectRay,
}

/// Addressing / filtering modifiers of the `image_sample*` / `image_gather4*` family, as
/// encoded in the opcode suffixes (`_c`, `_o`, `_b`, `_l`, `_lz`, `_d`, `_cd`, `_cl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SampleMods {
    pub gather: bool,
    /// `_c`: depth-compare reference operand.
    pub compare: bool,
    /// `_o`: packed texel offset operand.
    pub offset: bool,
    /// `_b`: LOD bias operand.
    pub bias: bool,
    /// `_l`: explicit LOD operand.
    pub lod: bool,
    /// `_lz`: LOD forced to zero (no operand).
    pub lod_zero: bool,
    /// `_d` / `_cd`: explicit gradients.
    pub grad: bool,
    /// `_cl`: LOD clamp operand.
    pub lod_clamp: bool,
}

impl MimgOp {
    pub fn is_store(self) -> bool {
        use MimgOp::*;
        matches!(self, Store | StoreMip | StorePck | StoreMipPck)
    }

    pub fn is_atomic(self) -> bool {
        (0x0F..=0x1C).contains(&self.opcode())
    }

    /// Sampler-less texel fetch (`image_load*`, `image_msaa_load`).
    pub fn is_load(self) -> bool {
        use MimgOp::*;
        matches!(
            self,
            Load | LoadMip | LoadPck | LoadPckSgn | LoadMipPck | LoadMipPckSgn | MsaaLoad
        )
    }

    /// Takes a trailing mip-level address operand.
    pub fn has_mip(self) -> bool {
        use MimgOp::*;
        matches!(
            self,
            LoadMip | LoadMipPck | LoadMipPckSgn | StoreMip | StoreMipPck
        )
    }

    /// Modifiers of a sample / gather op (`None` for every other MIMG op).
    pub fn sample_mods(self) -> Option<SampleMods> {
        let op = self.opcode();
        match op {
            0x20..=0x5F => {
                let l = op & 7;
                Some(SampleMods {
                    gather: op >= 0x40,
                    compare: (op & 8) != 0,
                    offset: (op & 0x10) != 0,
                    bias: l == 5 || l == 6,
                    lod: l == 4,
                    lod_zero: l == 7,
                    grad: l == 2 || l == 3,
                    lod_clamp: l == 1 || l == 3 || l == 6,
                })
            }
            0x68..=0x6F => Some(SampleMods {
                gather: false,
                compare: (op & 2) != 0,
                offset: (op & 4) != 0,
                grad: true,
                lod_clamp: (op & 1) != 0,
                ..SampleMods::default()
            }),
            _ => None,
        }
    }

    pub fn uses_sampler(self) -> bool {
        self.sample_mods().is_some() || self == MimgOp::GetLod
    }

    pub fn is_bvh(self) -> bool {
        matches!(self, MimgOp::BvhIntersectRay | MimgOp::Bvh64IntersectRay)
    }
}

/// MIMG `dim` field (`SQ_RSRC_IMG_*`, `w0[5:3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MimgDim {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    D2Msaa,
    D2MsaaArray,
}

impl MimgDim {
    pub fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => MimgDim::D1,
            1 => MimgDim::D2,
            2 => MimgDim::D3,
            3 => MimgDim::Cube,
            4 => MimgDim::D1Array,
            5 => MimgDim::D2Array,
            6 => MimgDim::D2Msaa,
            _ => MimgDim::D2MsaaArray,
        }
    }

    pub fn to_bits(self) -> u32 {
        match self {
            MimgDim::D1 => 0,
            MimgDim::D2 => 1,
            MimgDim::D3 => 2,
            MimgDim::Cube => 3,
            MimgDim::D1Array => 4,
            MimgDim::D2Array => 5,
            MimgDim::D2Msaa => 6,
            MimgDim::D2MsaaArray => 7,
        }
    }

    /// Coordinate count including array slice / MSAA fragment index.
    pub fn coord_count(self) -> u8 {
        match self {
            MimgDim::D1 => 1,
            MimgDim::D2 | MimgDim::D1Array => 2,
            MimgDim::D3 | MimgDim::Cube | MimgDim::D2Array | MimgDim::D2Msaa => 3,
            MimgDim::D2MsaaArray => 4,
        }
    }

    /// Per-direction gradient component count for `image_sample_d`.
    pub fn gradient_count(self) -> u8 {
        match self {
            MimgDim::D1 | MimgDim::D1Array => 1,
            // Cube: derivatives of the face coordinates (s, t) only, as the hardware takes them
            // after `v_cube*` (the face index has none).
            MimgDim::D2 | MimgDim::D2Array | MimgDim::D2Msaa | MimgDim::D2MsaaArray | MimgDim::Cube => 2,
            MimgDim::D3 => 3,
        }
    }
}

/// Fully decoded MIMG instruction (gfx10 layout, including NSA address dwords).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MimgInst {
    pub op: MimgOp,
    pub vdata: u8,
    /// `vaddr0` followed by the raw NSA address bytes (`4 * nsa_dwords` entries are meaningful).
    pub vaddr: [u8; 13],
    /// Number of extra non-sequential-address dwords (`w0[2:1]`); `0` = contiguous `vaddr`.
    pub nsa_dwords: u8,
    /// First SGPR of the resource descriptor (`srsrc` field * 4).
    pub srsrc: u8,
    /// First SGPR of the sampler descriptor (`ssamp` field * 4).
    pub ssamp: u8,
    pub dmask: u8,
    pub dim: MimgDim,
    pub unrm: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    pub r128: bool,
    pub tfe: bool,
    pub lwe: bool,
    pub a16: bool,
    pub d16: bool,
}

impl MimgInst {
    /// Number of address dwords this op consumes for its `dim` / `a16` setting.
    pub fn address_dwords(&self) -> u8 {
        let coords = self.dim.coord_count();
        // (values packed as 16-bit under a16, unpacked 32-bit extras)
        let (packed, extra32): (u8, u8) = if let Some(m) = self.op.sample_mods() {
            // Under a16 each gradient direction packs two 16-bit values per dword.
            let grads = match (m.grad, self.a16) {
                (false, _) => 0,
                (true, false) => 2 * self.dim.gradient_count(),
                (true, true) => 2 * self.dim.gradient_count().div_ceil(2),
            };
            (
                coords + u8::from(m.lod) + u8::from(m.lod_clamp),
                u8::from(m.offset) + u8::from(m.bias) + u8::from(m.compare) + grads,
            )
        } else {
            match self.op {
                MimgOp::GetResinfo => (1, 0),
                MimgOp::BvhIntersectRay => return if self.a16 { 8 } else { 11 },
                MimgOp::Bvh64IntersectRay => return if self.a16 { 9 } else { 12 },
                op => (coords + u8::from(op.has_mip()), 0),
            }
        };
        let packed = if self.a16 { packed.div_ceil(2) } else { packed };
        packed + extra32
    }

    /// Address VGPRs in order (NSA list or a contiguous range from `vaddr[0]`).
    pub fn address_registers(&self) -> Vec<u8> {
        let n = self.address_dwords() as usize;
        if self.nsa_dwords == 0 {
            (0..n)
                .map(|k| self.vaddr[0].wrapping_add(k as u8))
                .collect()
        } else {
            let avail = 1 + 4 * self.nsa_dwords as usize;
            self.vaddr[..n.min(avail)].to_vec()
        }
    }

    /// Data VGPRs written (loads/samples) or read (stores).
    pub fn data_dwords(&self) -> u8 {
        let gather = self.op.sample_mods().is_some_and(|m| m.gather);
        let base = if self.op.is_bvh() || gather {
            4
        } else {
            (self.dmask.count_ones() as u8).max(1)
        };
        let base = if self.d16 && !self.op.is_bvh() {
            base.div_ceil(2)
        } else {
            base
        };
        base + u8::from(self.tfe || self.lwe)
    }
}

/// Export target (`ET_*` in LLVM `SIDefines.h`, pre-GFX11 numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpTarget {
    Mrt(u8),
    MrtZ,
    Null,
    Pos(u8),
    Prim,
    Param(u8),
}

impl ExpTarget {
    pub fn from_code(offset: usize, code: u8) -> Result<Self, DecodeError> {
        Ok(match code {
            0..=7 => ExpTarget::Mrt(code),
            8 => ExpTarget::MrtZ,
            9 => ExpTarget::Null,
            12..=16 => ExpTarget::Pos(code - 12),
            20 => ExpTarget::Prim,
            32..=63 => ExpTarget::Param(code - 32),
            other => {
                return Err(DecodeError::UnsupportedOpcode {
                    offset,
                    family: "EXP target",
                    opcode: other as u32,
                });
            }
        })
    }

    pub fn to_code(self) -> u8 {
        match self {
            ExpTarget::Mrt(n) => n,
            ExpTarget::MrtZ => 8,
            ExpTarget::Null => 9,
            ExpTarget::Pos(n) => 12 + n,
            ExpTarget::Prim => 20,
            ExpTarget::Param(n) => 32 + n,
        }
    }
}

/// VINTRP ops (`VINTRPe` `w0[17:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpOp {
    P1F32,
    P2F32,
    MovF32,
}

/// Decoded RDNA 2 instruction with its byte PC and encoded byte length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInst {
    pub pc_bytes: u32,
    pub size_bytes: u32,
    pub op: Inst,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inst {
    Nop,
    EndPgm,
    WaitCnt(u16),
    Barrier,
    Branch {
        cond: BranchCond,
        rel_dwords: i16,
    },
    Sop1 {
        op: ScalarAlu1Op,
        sdst: ScalarDst,
        src0: Operand,
    },
    Sop2 {
        op: ScalarAlu2Op,
        sdst: ScalarDst,
        src0: Operand,
        src1: Operand,
    },
    SopkMovI32 {
        sdst: ScalarDst,
        simm16: i16,
    },
    Sopc {
        cmp: CmpOp,
        signed: bool,
        src0: Operand,
        src1: Operand,
    },
    Vop1 {
        op: VectorAlu1Op,
        vdst: u8,
        src0: Operand,
    },
    Vop2 {
        op: VectorAlu2Op,
        vdst: u8,
        src0: Operand,
        vsrc1: u8,
    },
    Vop3 {
        op: VectorAlu3Op,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
        clamp: bool,
        abs_mask: u8,
        neg_mask: u8,
    },
    Vopc {
        cmp: CmpOp,
        is_float: bool,
        signed: bool,
        dst: ScalarDst, // VCC by default in VOPC, or explicit SGPR pair in VOP3-encoded VOPC
        src0: Operand,
        src1: Operand,
    },
    Global {
        op: GlobalMemOp,
        vdst: u8,
        vaddr: u8,
        vdata: u8,
        saddr: Option<u8>, // None when saddr == 0x7F (64-bit VGPR address)
        offset: i16,
    },
    Ds {
        op: DsOp,
        vdst: u8,
        addr: u8,
        data0: u8,
        offset0: u8,
        offset1: u8,
    },
    /// RDNA 2 `image_bvh64_intersect_ray` (MIMG `0xE7`, contiguous 32-bit address form).
    /// Convention for clean-room lowering to `VK_KHR_ray_query`:
    /// - `vaddr..vaddr+8` holds `(ox, oy, oz, tmin, dx, dy, dz, tmax)` as 8 f32 VGPRs
    /// - `vdst..vdst+5` receives `(hit_flag_u32, hit_t_f32, prim_id_u32, bary_u_f32, bary_v_f32)`
    /// - `srsrc` is the raw 5-bit descriptor field (SGPR quad index).
    ImageBvh64IntersectRay {
        vdst: u8,
        vaddr: u8,
        srsrc: u8,
    },
    /// `s_code_end` padding; [`decode_program`] stops at the first one.
    CodeEnd,
    SoppHint {
        op: SoppHintOp,
        simm16: u16,
    },
    Sopk {
        op: ScalarKOp,
        sdst: ScalarDst,
        simm16: i16,
    },
    /// VOP1 op in the VOP3 encoding (`0x180 + op`): only `src0` modifiers exist.
    Vop3Vop1 {
        op: VectorAlu1Op,
        vdst: u8,
        src0: Operand,
        clamp: bool,
        abs: bool,
        neg: bool,
    },
    /// VOP2 op in the VOP3 encoding (`0x100 + op`). `src2` is the lane-mask selector of
    /// `v_cndmask_b32` (SGPR pair / VCC) or the tied accumulator `v[vdst]` of `v_fmac_f32`.
    Vop3Vop2 {
        op: VectorAlu2Op,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
        clamp: bool,
        abs_mask: u8,
        neg_mask: u8,
    },
    /// Carry-chain op; `sdst` receives the per-lane carry/borrow mask.
    VopCarry {
        op: VectorCarryOp,
        vdst: u8,
        sdst: ScalarDst,
        src0: Operand,
        src1: Operand,
        carry_in: Option<Operand>,
    },
    Permlane {
        op: PermlaneOp,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
        /// `op_sel[0]`: fetch-inactive (read source lanes even when disabled in EXEC).
        fi: bool,
        /// `op_sel[1]`: write 0 instead of keeping `vdst` when the source lane is invalid.
        bound_ctrl: bool,
    },
    Smem {
        op: SmemOp,
        sdst: ScalarDst,
        /// First SGPR of the 64-bit base address (or 128-bit buffer descriptor).
        sbase: u8,
        /// `None` when `soffset` is `null` (immediate-only form).
        soffset: Option<Operand>,
        /// Signed 21-bit byte offset.
        offset: i32,
        glc: bool,
        dlc: bool,
    },
    Mubuf {
        op: MubufOp,
        vdata: u8,
        vaddr: u8,
        /// First SGPR of the 128-bit buffer descriptor (`srsrc` field * 4).
        srsrc: u8,
        soffset: Option<Operand>,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        slc: bool,
        dlc: bool,
        tfe: bool,
    },
    Mimg(MimgInst),
    Exp {
        target: ExpTarget,
        en: u8,
        vsrc: [u8; 4],
        compr: bool,
        done: bool,
        vm: bool,
    },
    /// `v_interp_*_f32`; for `MovF32` the `vsrc` field selects the parameter (`p10`/`p20`/`p0`).
    Vintrp {
        op: InterpOp,
        vdst: u8,
        vsrc: u8,
        attr: u8,
        attrchan: u8,
    },
    Ds2 {
        op: Ds2Op,
        vdst: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        offset0: u8,
        offset1: u8,
    },
    /// VOP3-encoded `v_nop` whose unused fields carry toolchain metadata (the shader
    /// header markers of console-compiled shaders). `w0_low` is `w0[15:0]`; `literal` is
    /// the trailing dword present when any source field selects a literal.
    Vop3Nop {
        w0_low: u16,
        w1: u32,
        literal: Option<u32>,
    },
    /// SOPC bit tests and 64-bit compares.
    SopcExt {
        op: ScalarCmpExtOp,
        src0: Operand,
        src1: Operand,
    },
    /// `v_madmk/madak/fmamk/fmaak` with the mandatory constant `k`.
    Vop2K {
        op: Vop2KOp,
        vdst: u8,
        src0: Operand,
        vsrc1: u8,
        k: u32,
    },
    /// Vector compare outside the legacy [`Inst::Vopc`] subset (extra predicates, 16/64-bit
    /// types, `v_cmp_class_*`, `v_cmpx_*`, or VOP3 `abs`/`neg` source modifiers).
    /// For `cmpx` the destination is EXEC and `dst` is `ScalarDst::ExecLo`.
    Vcmp {
        op: VcmpOp,
        dst: ScalarDst,
        src0: Operand,
        src1: Operand,
        abs_mask: u8,
        neg_mask: u8,
    },
    /// A VOP3 float instruction with a non-zero output modifier: the result is multiplied
    /// by 2 (`omod` 1), 4 (`omod` 2) or 0.5 (`omod` 3) before `clamp`.
    Vop3Omod {
        omod: u8,
        inst: Box<Inst>,
    },
    Sdwa(SdwaInst),
    Dpp(DppInst),
    /// Packed 16-bit / mixed-precision VALU (`VOP3Pe_gfx10`). Bit `i` of each mask refers
    /// to source `i`: `op_sel` picks the half feeding the low result lane, `op_sel_hi` the
    /// half feeding the high lane (for `v_fma_mix*`: `op_sel_hi[i]` = source is `f16`,
    /// `op_sel[i]` = which half); `neg_lo` / `neg_hi` negate per result lane (for
    /// `v_fma_mix*`: `neg_lo` = negate, `neg_hi` = absolute value).
    Vop3p {
        op: Vop3pOp,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
        clamp: bool,
        op_sel: u8,
        op_sel_hi: u8,
        neg_lo: u8,
        neg_hi: u8,
    },
    Mtbuf {
        op: MtbufOp,
        vdata: u8,
        vaddr: u8,
        /// First SGPR of the 128-bit buffer descriptor (`srsrc` field * 4).
        srsrc: u8,
        soffset: Option<Operand>,
        offset: u16,
        /// GFX10 unified buffer format (see [`BufFormat::from_gfx10`]).
        format: u8,
        offen: bool,
        idxen: bool,
        glc: bool,
        slc: bool,
        dlc: bool,
        tfe: bool,
    },
    /// A VOP3 instruction with a non-zero `op_sel`: bit 0..2 = source 0..2 reads its high
    /// half, bit 3 = a 16-bit result goes to `vdst[31:16]` (the other half is preserved).
    Vop3OpSel {
        op_sel: u8,
        inst: Box<Inst>,
    },
    /// Untyped buffer atomic (`buffer_atomic_*`); `glc` = return the pre-op value.
    MubufAtomic {
        op: MubufAtomicOp,
        vdata: u8,
        vaddr: u8,
        /// First SGPR of the 128-bit buffer descriptor (`srsrc` field * 4).
        srsrc: u8,
        soffset: Option<Operand>,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        slc: bool,
        dlc: bool,
    },
    /// `s_setreg_imm32_b32 hwreg(id, offset, size), imm`.
    SetregImm32 {
        /// Raw `hwreg` field: `id[5:0]`, `offset[10:6]`, `size - 1` in `[15:11]`.
        simm16: u16,
        imm: u32,
    },
    /// `v_interp_p1ll_f16` / `v_interp_p1lv_f16` / `v_interp_p2_f16` (VOP3 interpolation
    /// from packed-`f16` attribute data). `src` is the barycentric (`i` or `j`) VGPR; for
    /// `p1lv` / `p2`, `src2` is the second operand (the `p1` result for `p2`); for `p1ll`
    /// it is the unused raw field.
    Vop3Interp {
        op: Vop3InterpOp,
        vdst: u8,
        attr: u8,
        attrchan: u8,
        /// Use the high 16 bits of the attribute (`high`).
        high: bool,
        src: Operand,
        src2: Operand,
        clamp: bool,
        abs_mask: u8,
        neg_mask: u8,
        /// `op_sel` of the VOP3 word (bit 3 = 16-bit result into `vdst[31:16]`).
        op_sel: u8,
    },
}

/// VOP3 `f16` interpolation ops (`VOP3Interp_Real_gfx10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vop3InterpOp {
    /// `0x342`: `D.f32 = P10.f16 * S.f32 + P0.f16`.
    P1llF16,
    /// `0x343`: `D.f32 = P10.f16 * S.f32 + S2.f16` (S2 = P0 from LDS).
    P1lvF16,
    /// `0x35a`: `D.f16 = P20.f16 * S.f32 + S2.f32`.
    P2F16,
}

impl Vop3InterpOp {
    pub fn opcode(self) -> u32 {
        match self {
            Vop3InterpOp::P1llF16 => 0x342,
            Vop3InterpOp::P1lvF16 => 0x343,
            Vop3InterpOp::P2F16 => 0x35A,
        }
    }

    pub fn from_opcode(opcode: u32) -> Option<Self> {
        match opcode {
            0x342 => Some(Vop3InterpOp::P1llF16),
            0x343 => Some(Vop3InterpOp::P1lvF16),
            0x35A => Some(Vop3InterpOp::P2F16),
            _ => None,
        }
    }
}

impl Inst {
    /// `s_setreg_imm32_b32` fields `(id, offset, size)`.
    pub fn hwreg_fields(simm16: u16) -> (u8, u8, u8) {
        (
            (simm16 & 0x3F) as u8,
            ((simm16 >> 6) & 0x1F) as u8,
            ((simm16 >> 11) & 0x1F) as u8 + 1,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Program {
    pub instructions: Vec<DecodedInst>,
}

impl Program {
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        for inst in &self.instructions {
            out.push_str(&format!("{:04x}: {:?}\n", inst.pc_bytes, inst.op));
        }
        out
    }
}
