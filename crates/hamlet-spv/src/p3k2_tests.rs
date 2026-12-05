//! Milestone 6 phase 3K-2: the thread-group info SGPR carries the index of the invocation's
//! wave. Compute programs with more threads than one wave add it to `v_mbcnt_lo` for the flat
//! thread index that fills their LDS tile (wave64: `s_and_b32 s, info, 0xfc0`; wave32:
//! `s_bfe_u32 s, info, {offset 20, width 5}` then `<< 5`).

use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

/// `PGM_RSRC2`: 6 user SGPRs, TGID X/Y, TG_SIZE -> the info word is in s8.
const RSRC2: u32 = (6 << 1) | (1 << 7) | (1 << 8) | (1 << 10);

fn module(wave32: bool, local_size: [u32; 3]) -> Vec<u32> {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, RSRC2, wave32);
    assert_eq!(abi.workgroup_info_sgpr(), Some(8));
    let mut a = RdnaAssembler::new();
    a.sop2(ScalarAlu2Op::AndB32, ScalarDst::Sgpr(9), Operand::Sgpr(8), Operand::Literal(0xfc0));
    a.s_endpgm();
    let opts = CompileOptions { abi: Some(abi), local_size, use_page_table: true, ..Default::default() };
    let c = compile_rdna_to_spirv(&a.finish(), &opts).expect("compile");
    validate_spirv(&c.spirv).expect("spirv-val");
    c.spirv
}

/// Values of the 32-bit `OpConstant`s of a module.
fn constants(words: &[u32]) -> Vec<u32> {
    let (mut i, mut out) = (5, Vec::new());
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if (words[i] & 0xFFFF) as u16 == OP_CONSTANT && wc == 4 {
            out.push(words[i + 3]);
        }
        i += wc.max(1);
    }
    out
}

#[test]
fn wave64_group_gets_its_wave_index_at_bit_6() {
    // 16x16 threads = 4 waves of 64: linear id >> 6, masked to 6 bits, at bit 6.
    let c = constants(&module(false, [16, 16, 1]));
    assert!(c.contains(&(0x8000_0000 | 4)) && c.contains(&4), "first-wave flag and wave count");
    assert!(c.contains(&6) && c.contains(&0x3F), "wave index field [11:6]: {c:x?}");
    assert!(!c.contains(&20), "no wave32 field in a wave64 program");
}

#[test]
fn wave32_group_gets_its_wave_index_at_bit_20() {
    // 8x8 threads = 2 waves of 32: linear id >> 5, masked to 5 bits, at bit 20.
    let c = constants(&module(true, [8, 8, 1]));
    assert!(c.contains(&(0x8000_0000 | 2)) && c.contains(&2), "first-wave flag and wave count");
    assert!(c.contains(&5) && c.contains(&0x1F) && c.contains(&20), "wave index field [24:20]: {c:x?}");
}
