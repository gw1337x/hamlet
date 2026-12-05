//! Milestone 6 phase 3M-13B compiler tests:
//! 1. Explicit hardware `SPI_PS_IN_CONTROL.PS_W32_EN` overrides the single-lane pixel heuristic
//!    in both directions (mixed-width PS forced to Wave32, Wave32-only PS forced to Wave64) and
//!    reports exact disagreements while leaving stream PSOs (`explicit_wave32: None`) on the
//!    heuristic fallback.
//! 2. `_b64` `saveexec`/`wrexec` inside a Wave32 compute module masks `EXEC` to 32 bits so
//!    `sdst + 1` receives 0 cleanly and `EXEC_HI` / `SCC` never pick up upper-half garbage.

use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn assemble(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

fn pixel_opts(explicit_wave32: Option<bool>) -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false)
        .with_ps_input_ena(0x2)
        .with_explicit_wave32(explicit_wave32);
    CompileOptions { abi: Some(abi), use_page_table: true, ..Default::default() }
}

#[test]
fn explicit_ps_w32_en_overrides_heuristic_both_ways() {
    // Mixed-width pixel shader: has both `_b32` and `_b64` saveexec ops -> old heuristic
    // classifies it as Wave64 (`false`).
    let mixed = assemble(vec![
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(20), src0: Operand::InlineInt(1) },
        Inst::Sop1 { op: ScalarAlu1Op::OrSaveExecB64, sdst: ScalarDst::Sgpr(22), src0: Operand::InlineInt(1) },
        Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, compr: false, done: true, vm: false, vsrc: [0, 0, 0, 0] },
    ]);

    // Stream PSO (`explicit_wave32: None`): keeps legacy heuristic (Wave64), no disagreement.
    let c_heur = compile_rdna_to_spirv(&mixed, &pixel_opts(None)).expect("compile mixed heuristic");
    validate_spirv(&c_heur.spirv).expect("spirv-val mixed heuristic");
    assert!(!c_heur.wave32);
    assert_eq!(c_heur.ps_w32_disagreement, None);

    // Hardware packet says `PS_W32_EN = 1`: flips to Wave32 and reports disagreement `(true, false)`.
    let c_w32 = compile_rdna_to_spirv(&mixed, &pixel_opts(Some(true))).expect("compile mixed hw w32");
    validate_spirv(&c_w32.spirv).expect("spirv-val mixed hw w32");
    assert!(c_w32.wave32);
    assert_eq!(c_w32.ps_w32_disagreement, Some((true, false)));

    // Wave32-only pixel shader: heuristic returns `true`; hardware packet `PS_W32_EN = 0` forces Wave64.
    let b32_only = assemble(vec![
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(20), src0: Operand::InlineInt(1) },
        Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, compr: false, done: true, vm: false, vsrc: [0, 0, 0, 0] },
    ]);
    let c_w64 = compile_rdna_to_spirv(&b32_only, &pixel_opts(Some(false))).expect("compile b32 hw w64");
    validate_spirv(&c_w64.spirv).expect("spirv-val b32 hw w64");
    assert!(!c_w64.wave32);
    assert_eq!(c_w64.ps_w32_disagreement, Some((false, true)));
}

#[test]
fn wave32_b64_saveexec_masks_exec_and_zeroes_upper_sgpr() {
    // Compute shader in Wave32 mode containing `_b64` saveexec ops (as observed in 29 Wave32
    // compute shaders in the corpus). Must validate under Vulkan 1.4 and keep upper SGPR / EXEC_HI zero.
    let words = assemble(vec![
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::Sgpr(10), src0: Operand::Literal(0x1111_2222) },
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::Sgpr(11), src0: Operand::Literal(0xDEAD_BEEF) },
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::Sgpr(12), src0: Operand::Literal(0x00FF_00FF) },
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::Sgpr(13), src0: Operand::Literal(0xFFFF_FFFF) },
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB64, sdst: ScalarDst::Sgpr(10), src0: Operand::Sgpr(12) },
        Inst::Sop1 { op: ScalarAlu1Op::OrSaveExecB64, sdst: ScalarDst::Sgpr(14), src0: Operand::InlineInt(-1) },
        Inst::Sop1 { op: ScalarAlu1Op::XorSaveExecB64, sdst: ScalarDst::Sgpr(16), src0: Operand::InlineInt(-1) },
        Inst::Sop1 { op: ScalarAlu1Op::NandSaveExecB64, sdst: ScalarDst::Sgpr(18), src0: Operand::InlineInt(-1) },
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(20), src0: Operand::InlineInt(-1) },
    ]);
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 6 << 1, true);
    let opts = CompileOptions { local_size: [32, 1, 1], abi: Some(abi), use_page_table: true, ..Default::default() };
    let c = compile_rdna_to_spirv(&words, &opts).expect("compile wave32 + b64 saveexec");
    assert!(c.wave32);
    validate_spirv(&c.spirv).expect("spirv-val wave32 + b64 saveexec");

    // In Wave32, `mask_exec_for_wave` zero-extends the low 32 bits (`OpUConvert` u64 -> u32 -> u64)
    // before writing `sdst` / `sdst + 1` and before storing `var_exec`. Verify `OpUConvert` is present.
    const OP_U_CONVERT: u16 = 113;
    let mut uconverts = 0usize;
    let mut i = 5;
    while i < c.spirv.len() {
        let len = (c.spirv[i] >> 16) as usize;
        if (c.spirv[i] & 0xFFFF) as u16 == OP_U_CONVERT {
            uconverts += 1;
        }
        i += len;
    }
    // 4 `_b64` saveexec ops x (load_exec_effective + mask_exec_for_wave) + 1 `_b32` op -> plenty of u32/u64 conversions.
    assert!(uconverts >= 16, "expected wave32 32-bit EXEC masking conversions, got {uconverts}");
}
