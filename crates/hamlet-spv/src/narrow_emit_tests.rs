//! M7-V3 ticket 06: **Wave32 Narrowing** emission (`Narrowed64on32`, compute only).
//!
//! - `HAMLET_NARROW_WAVE32` is requested by default (ticket 08), has a thread-local override and
//!   sets `codegen_variant()` bit 7.
//! - Flag on: mesh modules and every program the verifier rejects (or guest Wave32) lower
//!   exactly as with the flag off; accepted guest Wave64 compute lowers narrowed, passes
//!   `spirv-val --target-env vulkan1.4` and requests subgroup size 32.

use super::wave_geometry_tests::{CORPUS_DIR, CodegenPins, HOT_SET, M7_V2_GOLDEN, fnv1a64, hot_set_opts};
use super::*;
use hamlet_ir::{CompileOptions, NarrowVerdict, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;
use std::path::Path;

const CC3F: &str = "Compute_cc3f6347de3e5187.bin";

fn compute_opts(wave32: bool) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (2 << 1) | (1 << 7) | (1 << 10) | (1 << 11) | (16 << 15),
            wave32,
        )),
        use_page_table: true,
        local_size: [64, 1, 1],
        lds_bytes: 8192,
        ..Default::default()
    }
}

fn assemble(build: impl FnOnce(&mut RdnaAssembler)) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    build(&mut a);
    a.s_endpgm();
    a.finish()
}

fn compile_with(words: &[u32], opts: &CompileOptions, narrow: bool) -> CompiledShader {
    let _g = NarrowWave32Guard::set(narrow);
    let c = compile_rdna_to_spirv(words, opts).expect("compile");
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val (narrow {narrow}): {e}"));
    c
}

/// Guest Wave64 compute the verifier accepts: a saveexec if, an `EXECZ` loop exit and an LDS
/// exchange, storing per-lane results through `s[0:1]`.
fn accepted_kernel() -> Vec<u32> {
    assemble(|a| {
        a.vop3(VectorAlu3Op::MadU32U24, 2, Operand::Vgpr(1), Operand::InlineInt(8), Operand::Vgpr(0));
        a.vop2(VectorAlu2Op::LshlrevB32, 3, Operand::InlineInt(2), 2);
        a.vop1(VectorAlu1Op::MovB32, 10, Operand::InlineInt(0));
        a.vopc(CmpOp::Gt, false, false, Operand::InlineInt(40), 2);
        a.sop1(ScalarAlu1Op::AndSaveExecB64, ScalarDst::Sgpr(10), Operand::VccLo);
        a.s_branch(BranchCond::ExecZ, "join");
        a.vop2(VectorAlu2Op::AddNcU32, 10, Operand::InlineInt(1), 10);
        a.label("join");
        a.sop2(ScalarAlu2Op::OrB64, ScalarDst::ExecLo, Operand::ExecLo, Operand::Sgpr(10));
        a.ds(DsOp::WriteB32, 0, 3, 10, 0, 0);
        a.s_barrier();
        a.ds(DsOp::ReadB32, 11, 3, 0, 4, 0);
        a.vop2(VectorAlu2Op::AddNcU32, 10, Operand::Vgpr(11), 10);
        a.global_mem(GlobalMemOp::StoreDword, 0, 3, 10, Some(0), 0);
    })
}

/// `v_readfirstlane` of a varying VGPR: rejected (`ReadFirstLane`).
fn rejected_kernel() -> Vec<u32> {
    assemble(|a| {
        a.vop1(VectorAlu1Op::ReadFirstLaneB32, 20, Operand::Vgpr(0));
        a.vop1(VectorAlu1Op::MovB32, 1, Operand::Sgpr(20));
        a.global_mem(GlobalMemOp::StoreDword, 0, 0, 1, Some(0), 0);
    })
}

#[test]
fn narrow_flag_is_requested_by_default_and_owns_variant_bit_7() {
    // The environment and device-capability resolution is covered in a child process by
    // `default_on_tests` (the capability is process-wide, so it is not set here).
    set_narrow_wave32_override(None);
    if std::env::var_os("HAMLET_NARROW_WAVE32").is_none() {
        assert!(narrow_wave32_requested(), "on unless HAMLET_NARROW_WAVE32=0");
    }
    let off = {
        let _g = NarrowWave32Guard::set(false);
        codegen_variant_for_sparse_va(false)
    };
    let on = {
        let _g = NarrowWave32Guard::set(true);
        assert!(narrow_wave32_enabled());
        codegen_variant_for_sparse_va(false)
    };
    assert_eq!(off & (1 << 7), 0);
    assert_eq!(on, off | (1 << 7), "narrowing flips exactly bit 7");
    assert_eq!(on >> 8, CODEGEN_EPOCH, "the epoch stays above bit 7");
    // The guard restores the previous override.
    {
        let _outer = NarrowWave32Guard::set(true);
        {
            let _inner = NarrowWave32Guard::set(false);
            assert!(!narrow_wave32_enabled());
        }
        assert!(narrow_wave32_enabled());
    }
}

#[test]
fn accepted_wave64_compute_lowers_narrowed_with_subgroup_size_32() {
    let words = accepted_kernel();
    let opts = compute_opts(false);
    for sparse in [false, true] {
        for fast in [true, false] {
            let _va = SparseVaGuard::set(sparse);
            set_spv_opt_override(Some(fast), Some(false));
            let wide = compile_with(&words, &opts, false);
            let narrow = compile_with(&words, &opts, true);
            set_spv_opt_override(None, None);
            assert_eq!(wide.narrow_wave32.as_ref().map(|r| r.verdict), Some(NarrowVerdict::Ok));
            assert!(!wide.narrowed && wide.subgroup_size == 64, "flag off: Wave64");
            assert!(narrow.narrowed, "sparse {sparse} fast {fast}: accepted program narrows");
            assert_eq!(narrow.subgroup_size, 32);
            assert!(!narrow.wave32, "lane masks stay guest Wave64 pairs");
            assert_ne!(wide.spirv, narrow.spirv);
        }
    }
}

#[test]
fn flag_on_leaves_rejected_and_guest_wave32_compute_unchanged() {
    for (words, wave32) in [(rejected_kernel(), false), (accepted_kernel(), true)] {
        let mut opts = compute_opts(wave32);
        opts.local_size = if wave32 { [32, 1, 1] } else { [64, 1, 1] };
        let off = compile_with(&words, &opts, false);
        let on = compile_with(&words, &opts, true);
        assert!(!on.narrowed);
        assert_eq!(on.subgroup_size, off.subgroup_size);
        assert_eq!(on.spirv, off.spirv, "wave32 {wave32}: flag on must not change the module");
    }
}

/// Mesh never narrows (spec A5) and guest Wave32 compute is not applicable: with the flag on
/// those hot-set modules are bit-identical to the M7-V2 goldens; `cc3f6347` narrows.
#[test]
fn flag_on_narrows_only_the_hot_wave64_compute() {
    let dir = Path::new(CORPUS_DIR);
    if !dir.exists() {
        eprintln!("[narrow-emit] skipping: shader corpus {CORPUS_DIR} not present");
        return;
    }
    let _pins = CodegenPins::live();
    for (file, stage, wave32) in HOT_SET {
        let bytes = std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let opts = hot_set_opts(stage, wave32);
        for sparse in [false, true] {
            for fast in [true, false] {
                let _va = SparseVaGuard::set(sparse);
                set_spv_opt_override(Some(fast), Some(false));
                let c = compile_with(&words, &opts, true);
                let golden = M7_V2_GOLDEN
                    .iter()
                    .find(|g| g.0 == file && g.1 == sparse && g.2 == fast)
                    .map(|g| (g.3, g.4))
                    .expect("golden entry");
                let got = (c.spirv.len(), fnv1a64(&c.spirv));
                if file == CC3F {
                    assert_eq!(c.narrow_wave32.as_ref().map(|r| r.verdict), Some(NarrowVerdict::Ok));
                    assert!(c.narrowed, "{file} sparse {sparse} fast {fast}: narrowed");
                    assert_eq!(c.subgroup_size, 32);
                    assert_ne!(got, golden, "{file}: the narrowed module differs from Wave64");
                } else {
                    assert!(!c.narrowed, "{file}: never narrowed");
                    let want = if stage == ShaderStage::Mesh { 64 } else { 32 };
                    assert_eq!(c.subgroup_size, want, "{file}: subgroup size");
                    assert_eq!(got, golden, "{file} sparse {sparse} fast {fast}: flag on changed the module");
                }
            }
        }
    }
}
