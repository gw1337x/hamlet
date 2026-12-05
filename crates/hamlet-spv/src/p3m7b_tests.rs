//! Milestone 6 phase 3M-7B: the module's 32-bit float denormal mode follows the wave's
//! `FLOAT_MODE` (`PGM_RSRC1[19:12]`), and the `HAMLET_PIXEL_PRINTF=<hash>@nan` probe.
//!
//! Every module used to be `DenormPreserve 32`. The title's shaders run with `f32` denormals
//! flushed (`FLOAT_MODE` `0xC0` / `0xCC`), and its screen-space scattering pixel shader guards
//! `rcp(weight sum)` with `sum == 0`: a sum that underflowed to a denormal passed the guard,
//! `rcp` returned +Inf and the HDR target got NaN / Inf texels.

use crate::emit::probe::*;
use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ProbeSpec, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

/// `v_mov_b32 v0, s0; v_add_f32 v1, v0, v0; v_mul_f32 v2, v1, v1; s_endpgm`.
fn fp_words() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::Sgpr(0));
    a.vop2(VectorAlu2Op::AddF32, 1, Operand::Vgpr(0), 0);
    a.vop2(VectorAlu2Op::MulF32, 2, Operand::Vgpr(1), 1);
    a.s_endpgm();
    a.finish()
}

/// The same float work exported from a pixel shader.
fn fp_ps_words() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineFloat(0.5f32.to_bits()));
    a.vop2(VectorAlu2Op::AddF32, 1, Operand::Vgpr(0), 0);
    a.inst(Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, vsrc: [1, 1, 1, 1], compr: false, done: true, vm: true });
    a.s_endpgm();
    a.finish()
}

fn cs_opts(float_mode: u32, probe: Option<ProbeSpec>) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, float_mode << 12, 6 << 1, false)),
        use_page_table: true,
        local_size: [8, 8, 1],
        probe,
        ..Default::default()
    }
}

fn compile(name: &str, words: &[u32], opts: &CompileOptions) -> Vec<u32> {
    let c = compile_rdna_to_spirv(words, opts).unwrap_or_else(|e| panic!("compile {name}: {e}"));
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val {name}:\n{e}"));
    c.spirv
}

/// Operands (after the entry point id) of every `OpExecutionMode`, and every `OpCapability`.
fn modes_and_caps(words: &[u32]) -> (Vec<Vec<u32>>, Vec<u32>) {
    let (mut i, mut modes, mut caps) = (5, Vec::new(), Vec::new());
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        match (words[i] & 0xFFFF) as u16 {
            OP_EXECUTION_MODE => modes.push(words[i + 2..i + wc].to_vec()),
            OP_CAPABILITY => caps.push(words[i + 1]),
            _ => {}
        }
        i += wc.max(1);
    }
    (modes, caps)
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    let (mut i, mut n) = (5, 0);
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        n += usize::from((words[i] & 0xFFFF) as u16 == opcode);
        i += wc.max(1);
    }
    n
}

fn constants32(words: &[u32]) -> Vec<u32> {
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

fn assert_flush(name: &str, words: &[u32]) {
    let (modes, caps) = modes_and_caps(words);
    assert!(modes.contains(&vec![EXEC_MODE_DENORM_FLUSH_TO_ZERO, 32]), "{name}: DenormFlushToZero 32 missing: {modes:?}");
    assert!(!modes.iter().any(|m| m[0] == EXEC_MODE_DENORM_PRESERVE), "{name}: DenormPreserve still set: {modes:?}");
    assert!(caps.contains(&CAP_DENORM_FLUSH_TO_ZERO) && !caps.contains(&CAP_DENORM_PRESERVE), "{name}: capabilities {caps:?}");
}

fn assert_preserve(name: &str, words: &[u32]) {
    let (modes, caps) = modes_and_caps(words);
    assert!(modes.contains(&vec![EXEC_MODE_DENORM_PRESERVE, 32]), "{name}: DenormPreserve 32 missing: {modes:?}");
    assert!(!modes.iter().any(|m| m[0] == EXEC_MODE_DENORM_FLUSH_TO_ZERO), "{name}: DenormFlushToZero set: {modes:?}");
    assert!(caps.contains(&CAP_DENORM_PRESERVE) && !caps.contains(&CAP_DENORM_FLUSH_TO_ZERO), "{name}: capabilities {caps:?}");
}

#[test]
fn float_mode_with_f32_flush_emits_denorm_flush_to_zero() {
    // 0x00: the mode graphics stages are compiled with; 0xC0 / 0xCC: the title's packets
    // (f32 flush in + out, f16 / f64 preserve); 0x10 / 0x20: flush out / flush in only.
    for fm in [0x00u32, 0xC0, 0xCC, 0x10, 0x20] {
        assert_flush(&format!("cs FLOAT_MODE {fm:#x}"), &compile("cs", &fp_words(), &cs_opts(fm, None)));
    }
}

#[test]
fn float_mode_with_f32_preserve_keeps_denorm_preserve() {
    for fm in [0x30u32, 0xF0] {
        assert_preserve(&format!("cs FLOAT_MODE {fm:#x}"), &compile("cs", &fp_words(), &cs_opts(fm, None)));
    }
    // No ABI (Milestone 1 kernels): unchanged.
    assert_preserve("no abi", &compile("m1", &fp_words(), &CompileOptions::default()));
}

#[test]
fn pixel_stage_with_the_graphics_abi_flushes_f32_denormals() {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false);
    assert_eq!(abi.float_mode.denorm_f32, 0);
    let opts = CompileOptions { abi: Some(abi), use_page_table: true, ..Default::default() };
    assert_flush("ps", &compile("ps", &fp_ps_words(), &opts));
}

#[test]
fn the_two_denorm_modes_differ_in_the_mode_and_capability_words_only() {
    let flush = compile("flush", &fp_words(), &cs_opts(0xC0, None));
    let keep = compile("keep", &fp_words(), &cs_opts(0xF0, None));
    assert_eq!(flush.len(), keep.len());
    let diff: Vec<(u32, u32)> = flush.iter().zip(&keep).filter(|(a, b)| a != b).map(|(a, b)| (*a, *b)).collect();
    assert_eq!(diff, vec![(CAP_DENORM_FLUSH_TO_ZERO, CAP_DENORM_PRESERVE), (EXEC_MODE_DENORM_FLUSH_TO_ZERO, EXEC_MODE_DENORM_PRESERVE)]);
}

#[test]
fn nan_birth_probe_records_once_per_float_valu_instruction() {
    let nan = Some(ProbeSpec { x: PROBE_NAN, y: PROBE_NAN });
    let off = compile("cs off", &fp_words(), &cs_opts(0xC0, None));
    let on = compile("cs nan", &fp_words(), &cs_opts(0xC0, nan));
    assert_ne!(off, on);
    // v_add_f32 and v_mul_f32 are watched; v_mov_b32 is not a float operation. No entry / exit records.
    assert_eq!(count_op(&on, OP_ATOMIC_I_ADD) - count_op(&off, OP_ATOMIC_I_ADD), 2);
    let c = constants32(&on);
    assert!(c.contains(&PROBE_TAG_NAN) && c.contains(&0x7f80_0000), "tag and exponent mask");
    // Pixel stage: the record's aux packs FragCoord.
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false);
    let ps_off = compile("ps off", &fp_ps_words(), &CompileOptions { abi: Some(abi), use_page_table: true, ..Default::default() });
    let ps_on = compile("ps nan", &fp_ps_words(), &CompileOptions { abi: Some(abi), use_page_table: true, probe: nan, ..Default::default() });
    assert_eq!(count_op(&ps_on, OP_ATOMIC_I_ADD) - count_op(&ps_off, OP_ATOMIC_I_ADD), 1);
}
