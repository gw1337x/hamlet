//! Tolerant shader census: profiles a raw shader stream without ever panicking, so a shader
//! interceptor can measure which encodings/opcodes real title shaders need.

use crate::decode::{Encoding, encoding_of};
use crate::{DecodeError, Inst, VectorCarryOp, decode_inst, instruction_dwords};
use std::collections::BTreeMap;

/// Encoding family of an instruction, as seen in the raw machine code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InstFamily {
    Sopp,
    Sop1,
    Sop2,
    Sopk,
    Sopc,
    Smem,
    Vop1,
    Vop2,
    Vopc,
    Vop3,
    Vop3b,
    Vop3p,
    Vintrp,
    Ds,
    Flat,
    Mubuf,
    Mtbuf,
    Mimg,
    Exp,
}

impl InstFamily {
    /// Family of the instruction at `offset` (VOP3B is split from VOP3 by opcode).
    fn of(words: &[u32], offset: usize) -> Option<Self> {
        let w0 = *words.get(offset)?;
        Some(match encoding_of(w0)? {
            Encoding::Sopp => InstFamily::Sopp,
            Encoding::Sop1 => InstFamily::Sop1,
            Encoding::Sopc => InstFamily::Sopc,
            Encoding::Sopk => InstFamily::Sopk,
            Encoding::Sop2 => InstFamily::Sop2,
            Encoding::Vop1 => InstFamily::Vop1,
            Encoding::Vopc => InstFamily::Vopc,
            Encoding::Vop2 => InstFamily::Vop2,
            Encoding::Vop3 if VectorCarryOp::from_opcode((w0 >> 16) & 0x3FF).is_some() => {
                InstFamily::Vop3b
            }
            Encoding::Vop3 => InstFamily::Vop3,
            Encoding::Vop3p => InstFamily::Vop3p,
            Encoding::Vintrp => InstFamily::Vintrp,
            Encoding::Ds => InstFamily::Ds,
            Encoding::Flat => InstFamily::Flat,
            Encoding::Mubuf => InstFamily::Mubuf,
            Encoding::Mtbuf => InstFamily::Mtbuf,
            Encoding::Mimg => InstFamily::Mimg,
            Encoding::Smem => InstFamily::Smem,
            Encoding::Exp => InstFamily::Exp,
        })
    }
}

/// First instruction the decoder could not represent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CensusFailure {
    pub offset_dwords: usize,
    pub word: u32,
    pub error: DecodeError,
}

/// Why the census stopped scanning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CensusEnd {
    /// Final `s_endpgm` (no forward branch targets beyond it).
    EndPgm { pc_bytes: u32 },
    /// `s_code_end` padding.
    CodeEnd { pc_bytes: u32 },
    /// Ran off the end of the buffer without a terminator.
    EndOfStream,
    /// An instruction's length could not be determined (unknown encoding or truncated).
    Desync { offset_dwords: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderCensus {
    pub dwords_scanned: usize,
    /// Successfully decoded instructions.
    pub instructions: usize,
    /// Successfully decoded instructions per encoding family.
    pub family_counts: BTreeMap<InstFamily, usize>,
    /// Instructions skipped because the decoder does not support them.
    pub unsupported_instructions: usize,
    /// Histogram of unsupported instruction kinds (e.g. `"VOP3 0x176"`).
    pub unsupported_kinds: BTreeMap<String, usize>,
    pub first_unsupported: Option<CensusFailure>,
    pub end: CensusEnd,
}

impl ShaderCensus {
    pub fn is_fully_supported(&self) -> bool {
        self.unsupported_instructions == 0
            && matches!(
                self.end,
                CensusEnd::EndPgm { .. } | CensusEnd::CodeEnd { .. }
            )
    }
}

fn kind_of(error: &DecodeError, family: Option<InstFamily>) -> String {
    match error {
        DecodeError::UnsupportedOpcode { family, opcode, .. } => format!("{family} 0x{opcode:x}"),
        DecodeError::UnsupportedOperand { code, .. } => match family {
            Some(f) => format!("{f:?} operand {code}"),
            None => format!("operand {code}"),
        },
        DecodeError::UnsupportedModifier { detail, .. } => format!("modifier: {detail}"),
        DecodeError::UnsupportedModifierOp { detail, opcode, .. } => {
            format!("modifier: {detail} 0x{opcode:x}")
        }
        DecodeError::UnsupportedEncoding { word, .. } => match family {
            Some(f) => format!("{f:?} encoding"),
            None => format!("encoding 0x{:02x}", word >> 26),
        },
        DecodeError::UnexpectedEof { .. } => "truncated".to_string(),
    }
}

/// Decode a shader stream gracefully, counting every decoded family and recording the first
/// unsupported instruction. Unsupported instructions whose length is still known from their
/// format are skipped so the scan stays in sync. Scanning stops at `s_code_end`, or at an
/// `s_endpgm` with no pending forward branch target past it (early-exit `s_endpgm`s inside
/// branches do not end the scan).
pub fn census_program(words: &[u32]) -> ShaderCensus {
    let mut census = ShaderCensus {
        dwords_scanned: 0,
        instructions: 0,
        family_counts: BTreeMap::new(),
        unsupported_instructions: 0,
        unsupported_kinds: BTreeMap::new(),
        first_unsupported: None,
        end: CensusEnd::EndOfStream,
    };
    let mut furthest_target_dw = 0usize;
    let mut i = 0usize;
    while i < words.len() {
        let family = InstFamily::of(words, i);
        match decode_inst(words, i) {
            Ok((inst, len)) => {
                let next = i + len;
                census.dwords_scanned = next;
                if inst == Inst::CodeEnd {
                    census.end = CensusEnd::CodeEnd {
                        pc_bytes: (i * 4) as u32,
                    };
                    return census;
                }
                census.instructions += 1;
                if let Some(f) = family {
                    *census.family_counts.entry(f).or_default() += 1;
                }
                if let Inst::Branch { rel_dwords, .. } = inst {
                    let target = next as i64 + rel_dwords as i64;
                    if target > 0 {
                        furthest_target_dw = furthest_target_dw.max(target as usize);
                    }
                }
                if inst == Inst::EndPgm && furthest_target_dw < next {
                    census.end = CensusEnd::EndPgm {
                        pc_bytes: (i * 4) as u32,
                    };
                    return census;
                }
                i = next;
            }
            Err(error) => {
                census.unsupported_instructions += 1;
                *census
                    .unsupported_kinds
                    .entry(kind_of(&error, family))
                    .or_default() += 1;
                if census.first_unsupported.is_none() {
                    census.first_unsupported = Some(CensusFailure {
                        offset_dwords: i,
                        word: words[i],
                        error,
                    });
                }
                match instruction_dwords(words, i) {
                    Some(len) => {
                        i += len;
                        census.dwords_scanned = i;
                    }
                    None => {
                        census.end = CensusEnd::Desync { offset_dwords: i };
                        return census;
                    }
                }
            }
        }
    }
    census
}
