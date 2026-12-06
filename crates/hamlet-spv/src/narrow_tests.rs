//! M7-V3 ticket 04: the compile result carries the Static Wave32 Narrowing verdict for guest
//! Wave64 mesh / compute programs only.

use crate::{CompiledShader, compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, NarrowRule, NarrowVerdict, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn compile(insts: Vec<Inst>, wave32: bool) -> CompiledShader {
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, wave32)),
        use_page_table: true,
        lds_bytes: 65_536,
        ..Default::default()
    };
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    let c = compile_rdna_to_spirv(&a.finish(), &opts).expect("compile");
    validate_spirv(&c.spirv).expect("spirv-val");
    c
}

fn readfirstlane_of_varying() -> Vec<Inst> {
    vec![Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst: 20, src0: Operand::Vgpr(0) }]
}

#[test]
fn wave64_compute_result_carries_the_verdict() {
    let ok = compile(vec![], false);
    assert_eq!(ok.narrow_wave32.map(|r| r.verdict), Some(NarrowVerdict::Ok));

    let bad = compile(readfirstlane_of_varying(), false);
    assert_eq!(
        bad.narrow_wave32.map(|r| r.verdict),
        Some(NarrowVerdict::Reject { rule: NarrowRule::ReadFirstLane, pc: 0 })
    );
}

#[test]
fn guest_wave32_result_has_no_verdict() {
    assert_eq!(compile(readfirstlane_of_varying(), true).narrow_wave32, None);
}
