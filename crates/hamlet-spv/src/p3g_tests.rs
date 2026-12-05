//! Milestone 6 phase 3G: typed buffer views. `buffer_{load,store}_format_*` (and the `d16`
//! forms) decode the element format from the descriptor's format word at run time.

use crate::emit::*;
use crate::spv_defs::*;
use crate::{CompiledShader, compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn compute() -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false)),
        use_page_table: true,
        lds_bytes: 65_536,
        ..Default::default()
    }
}

fn compile(name: &str, insts: Vec<Inst>) -> CompiledShader {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    let c = compile_rdna_to_spirv(&a.finish(), &compute()).unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
    c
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

fn fmt(op: MubufOp) -> Inst {
    Inst::Mubuf { op, vdata: 2, vaddr: 1, srsrc: 4, soffset: None, offset: 0, offen: false, idxen: true, glc: false, slc: false, dlc: false, tfe: false }
}

#[test]
fn format_word_fields_and_element_sizes() {
    // R32_UINT, R16_UINT, R8_UNORM, R16G16B16A16_FLOAT, R32G32B32_FLOAT, 10:10:10:2, 11:11:10.
    assert_eq!(typed_buffer_word(TYPED_W32, 1, TYPED_UINT), 0x82);
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_W32, 1, TYPED_UINT)), Some(4));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_W16, 1, TYPED_UINT)), Some(2));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_W8, 1, TYPED_UNORM)), Some(1));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_W16, 4, TYPED_FLOAT)), Some(8));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_W32, 3, TYPED_FLOAT)), Some(12));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_W32, 4, TYPED_SINT)), Some(16));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_PACKED, 4, TYPED_UNORM)), Some(4));
    assert_eq!(typed_buffer_bytes(typed_buffer_word(TYPED_PACKED, 3, TYPED_FLOAT)), Some(4));
    // No valid bit: a raw / structured view (and the CBV format word 0x0002403C).
    assert_eq!(typed_buffer_bytes(0), None);
    assert_eq!(typed_buffer_bytes(0x0002_403C), None);
    let w = typed_buffer_word(TYPED_W16, 2, TYPED_SNORM);
    assert_eq!((w & 3, (w >> 2) & 3, (w >> 4) & 7, w & TYPED_VALID), (TYPED_W16, 1, TYPED_SNORM, TYPED_VALID));
}

/// Every format op lowers to a valid module that reads the descriptor's format word.
#[test]
fn every_format_op_compiles_and_validates() {
    use MubufOp::*;
    for (name, op) in [
        ("load x", LoadFormatX),
        ("load xy", LoadFormatXy),
        ("load xyz", LoadFormatXyz),
        ("load xyzw", LoadFormatXyzw),
        ("load d16 x", LoadFormatD16X),
        ("load d16 xy", LoadFormatD16Xy),
        ("load d16 xyz", LoadFormatD16Xyz),
        ("load d16 xyzw", LoadFormatD16Xyzw),
    ] {
        let c = compile(name, vec![fmt(op)]);
        // Float decode (half and small-float unpack) and normalized reciprocal multiplies are
        // present (zero expensive OP_F_DIV); a load has no atomics.
        assert_eq!(count_op(&c.spirv, OP_F_DIV), 0, "{name}: typed_decode uses reciprocal FMul, not FDiv");
        assert!(count_op(&c.spirv, OP_F_MUL) >= 2 * op.format_components() as usize, "{name}: unorm + snorm per component");
        assert_eq!(count_op(&c.spirv, OP_ATOMIC_AND), 0, "{name}");
    }
    for (name, op) in [
        ("store x", StoreFormatX),
        ("store xy", StoreFormatXy),
        ("store xyz", StoreFormatXyz),
        ("store xyzw", StoreFormatXyzw),
        ("store d16 x", StoreFormatD16X),
        ("store d16 xy", StoreFormatD16Xy),
        ("store d16 xyz", StoreFormatD16Xyz),
        ("store d16 xyzw", StoreFormatD16Xyzw),
    ] {
        // Default fast_codegen=true uses native 8-bit / 16-bit PSB stores (zero atomic CAS).
        let c = compile(name, vec![fmt(op)]);
        assert_eq!(count_op(&c.spirv, OP_ATOMIC_AND), 0, "{name} fast");
        assert_eq!(count_op(&c.spirv, OP_ATOMIC_OR), 0, "{name} fast");
        // Fallback fast_codegen=false retains the legacy masked atomic AND + OR narrow store.
        crate::set_spv_opt_override(Some(false), None);
        let c_slow = compile(&format!("{name} slow"), vec![fmt(op)]);
        crate::set_spv_opt_override(None, None);
        assert_eq!(count_op(&c_slow.spirv, OP_ATOMIC_AND), 1, "{name} slow");
        assert_eq!(count_op(&c_slow.spirv, OP_ATOMIC_OR), 1, "{name} slow");
    }
}

/// The title's pattern (CS `99a295282dde2e7e`): a count read with `buffer_load_format_x` feeds
/// a loop bound. The load must be indexed by the descriptor's stride and decoded per its
/// format; the module still validates with the loop around it.
#[test]
fn format_load_feeding_a_loop_bound_validates() {
    let mut a = RdnaAssembler::new();
    a.inst(fmt(MubufOp::LoadFormatX));
    a.vop2(VectorAlu2Op::AddNcU32, 3, Operand::InlineInt(31), 2);
    a.vop2(VectorAlu2Op::LshrrevB32, 3, Operand::InlineInt(5), 3);
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(34), Operand::InlineInt(0));
    a.label("loop");
    a.inst(fmt(MubufOp::StoreFormatXyzw));
    a.sop2(ScalarAlu2Op::AddU32, ScalarDst::Sgpr(34), Operand::Sgpr(34), Operand::InlineInt(1));
    a.sopc(CmpOp::Ge, false, Operand::Sgpr(34), Operand::InlineInt(8));
    a.s_branch(BranchCond::Scc0, "loop");
    a.s_endpgm();
    let c = compile_rdna_to_spirv(&a.finish(), &compute()).expect("compile");
    validate_spirv(&c.spirv).expect("spirv-val");
    assert!(count_op(&c.spirv, OP_LOOP_MERGE) >= 1);
}
