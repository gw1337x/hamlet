//! Milestone 6 phase 3B (prep K) lowering tests: the single-lane replica model for the
//! full-wave scalarisation reduction (row DPP, permlane, readlane), SGPR-spill shadows, real
//! fragment quad operations and static long branches. Every module must pass
//! `spirv-val --target-env vulkan1.4`.

use crate::spv_defs::*;
use crate::{CompiledShader, SpvError, compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

fn assemble(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

fn graphics(stage: ShaderStage) -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(stage, 0, 16 << 1, false);
    CompileOptions {
        abi: Some(if stage == ShaderStage::Pixel { abi.with_ps_input_ena(0x2) } else { abi }),
        use_page_table: true,
        ..Default::default()
    }
}

fn compile(insts: Vec<Inst>, opts: &CompileOptions) -> Result<CompiledShader, SpvError> {
    compile_rdna_to_spirv(&assemble(insts), opts)
}

fn compile_and_validate(name: &str, insts: Vec<Inst>, opts: &CompileOptions) -> CompiledShader {
    let c = compile(insts, opts).unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
    c
}

fn spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        out.push(((words[i] & 0xFFFF) as u16, &words[i + 1..i + len]));
        i += len;
    }
    out
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    spv_insts(words).iter().filter(|(op, _)| *op == opcode).count()
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    spv_insts(words).iter().any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1) == Some(&mode))
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    spv_insts(words).iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == cap)
}

fn function_vars(words: &[u32]) -> usize {
    let insts = spv_insts(words);
    let main_id = insts
        .iter()
        .find_map(|(op, ops)| (*op == OP_ENTRY_POINT).then(|| ops[1]))
        .expect("entry point");
    let mut in_main = false;
    let mut count = 0usize;
    for (op, ops) in insts {
        if op == OP_FUNCTION {
            in_main = ops.get(1) == Some(&main_id);
        } else if op == OP_FUNCTION_END {
            in_main = false;
        } else if in_main && op == OP_VARIABLE && ops.get(2) == Some(&SC_FUNCTION) {
            count += 1;
        }
    }
    count
}

fn dpp(op: VectorAlu2Op, t: u8, dpp_ctrl: u16) -> Inst {
    Inst::Dpp(DppInst {
        op: DppOp::Vop2(op),
        vdst: t,
        vsrc0: t,
        vsrc1: Some(t),
        ctrl: DppCtrl::Dpp16 { dpp_ctrl, fi: true, bound_ctrl: false, bank_mask: 0xF, row_mask: 0xF },
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
    })
}

fn vop3(op: VectorAlu3Op, vdst: u8, src0: Operand, src1: Operand, src2: Operand) -> Inst {
    Inst::Vop3 { op, vdst, src0, src1, src2, clamp: false, abs_mask: 0, neg_mask: 0 }
}

/// The measured idiom (prep K §1.3, wave64 form): WWM, identity select, quad_perm `0xB1` /
/// `0x4E`, `row_half_mirror`, `row_mirror`, `v_permlanex16`, combine, readlane 63.
fn reduction(op: VectorAlu2Op, ident: i32) -> Vec<Inst> {
    let (t, u, x) = (20u8, 21u8, 5u8);
    vec![
        Inst::Sop1 { op: ScalarAlu1Op::OrSaveExecB64, sdst: ScalarDst::Sgpr(10), src0: Operand::InlineInt(-1) },
        Inst::Vop3Vop2 {
            op: VectorAlu2Op::CndmaskB32,
            vdst: t,
            src0: Operand::InlineInt(ident),
            src1: v(x),
            src2: s(10),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        },
        dpp(op, t, 0xB1),
        dpp(op, t, 0x4E),
        dpp(op, t, 0x141),
        dpp(op, t, 0x140),
        Inst::Permlane { op: PermlaneOp::Permlanex16B32, vdst: u, src0: v(t), src1: Operand::InlineInt(0), src2: Operand::InlineInt(0), fi: false, bound_ctrl: false },
        Inst::Vop2 { op, vdst: t, src0: v(t), vsrc1: u },
        Inst::Sop1 { op: ScalarAlu1Op::MovB64, sdst: ScalarDst::ExecLo, src0: s(10) },
        vop3(VectorAlu3Op::ReadLaneB32, 12, v(t), Operand::InlineInt(63), Operand::Null),
    ]
}

#[test]
fn pixel_wave_reductions_lower_with_replicas() {
    for (op, ident) in [(VectorAlu2Op::MinU32, -1), (VectorAlu2Op::MaxU32, 0), (VectorAlu2Op::OrB32, 0)] {
        let c = compile_and_validate(&format!("PS reduction {op:?}"), reduction(op, ident), &graphics(ShaderStage::Pixel));
        let w = &c.spirv;
        // R1 / R2 / R3: all steps of an idempotent wave reduction (including `0xB1`/`0x4E`
        // `quad_perm`) read the replica's own value so divergent `Branch ExecZ` blocks never
        // read stale VGPRs from inactive quad-mates via `OpGroupNonUniformQuadSwap`.
        assert_eq!(count_op(w, OP_GROUP_NON_UNIFORM_QUAD_SWAP), 0, "{op:?}: no divergent-unsafe quad swaps");
        assert_eq!(count_op(w, OP_DPDX_FINE), 0, "{op:?}: no derivative emulation");
        assert!(!has_exec_mode(w, EXEC_MODE_REQUIRE_FULL_QUADS_KHR), "{op:?}: no quad_mode for wave-only reduction");
        assert_eq!(count_op(w, OP_GROUP_NON_UNIFORM_SHUFFLE), 0, "{op:?}");
    }
}

#[test]
fn vertex_quad_perm_reduction_is_a_replica_read() {
    // R2: no quads in a vertex shader (the VS `38bf6403874f37b8` form).
    let c = compile_and_validate("VS reduction", reduction(VectorAlu2Op::MinU32, -1), &graphics(ShaderStage::Vertex));
    assert_eq!(count_op(&c.spirv, OP_GROUP_NON_UNIFORM_QUAD_SWAP), 0);
    assert!(!has_exec_mode(&c.spirv, EXEC_MODE_REQUIRE_FULL_QUADS_KHR));
}

#[test]
fn non_idempotent_row_dpp_and_unpaired_permlane_stay_rejected() {
    let ps = graphics(ShaderStage::Pixel);
    let add = compile(vec![dpp(VectorAlu2Op::AddNcU32, 20, 0x141)], &ps);
    assert!(matches!(add, Err(SpvError::UnimplementedInstruction { .. })), "{add:?}");
    // A permlane whose result is not combined with its source right away.
    let lone = vec![
        Inst::Permlane { op: PermlaneOp::Permlanex16B32, vdst: 21, src0: v(20), src1: Operand::InlineInt(0), src2: Operand::InlineInt(0), fi: false, bound_ctrl: false },
        Inst::Vop2 { op: VectorAlu2Op::AddNcU32, vdst: 20, src0: v(20), vsrc1: 21 },
    ];
    assert!(matches!(compile(lone, &ps), Err(SpvError::UnimplementedInstruction { .. })));
}

#[test]
fn pixel_quad_broadcast_and_general_perms_validate() {
    let mov = |ctrl: u16| {
        Inst::Dpp(DppInst {
            op: DppOp::Vop1(VectorAlu1Op::MovB32),
            vdst: 6,
            vsrc0: 5,
            vsrc1: None,
            ctrl: DppCtrl::Dpp16 { dpp_ctrl: ctrl, fi: false, bound_ctrl: true, bank_mask: 0xF, row_mask: 0xF },
            src0_neg: false,
            src0_abs: false,
            src1_neg: false,
            src1_abs: false,
        })
    };
    // [1,1,1,1] broadcast, [3,2,1,0] diagonal swap, [0,0,2,2] general.
    let c = compile_and_validate("PS quad perms", vec![mov(0x55), mov(0x1B), mov(0xA0)], &graphics(ShaderStage::Pixel));
    assert_eq!(count_op(&c.spirv, OP_GROUP_NON_UNIFORM_QUAD_SWAP), 1);
    assert!(count_op(&c.spirv, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST) >= 5, "1 broadcast + 4 for the general perm");
    assert!(has_cap(&c.spirv, CAP_GROUP_NON_UNIFORM_QUAD) && has_cap(&c.spirv, CAP_QUAD_CONTROL_KHR));
}

#[test]
fn pixel_wqm_is_a_quad_any_with_helper_exec() {
    let c = compile_and_validate(
        "PS wqm",
        vec![
            Inst::Sop1 { op: ScalarAlu1Op::WqmB64, sdst: ScalarDst::ExecLo, src0: Operand::ExecLo },
            Inst::Dpp(DppInst {
                op: DppOp::Vop1(VectorAlu1Op::MovB32),
                vdst: 6,
                vsrc0: 5,
                vsrc1: None,
                ctrl: DppCtrl::Dpp16 { dpp_ctrl: 0xB1, fi: false, bound_ctrl: true, bank_mask: 0xF, row_mask: 0xF },
                src0_neg: false,
                src0_abs: false,
                src1_neg: false,
                src1_abs: false,
            }),
        ],
        &graphics(ShaderStage::Pixel),
    );
    // R7: EXEC starts from HelperInvocation and s_wqm is a quad-any.
    assert_eq!(count_op(&c.spirv, OP_GROUP_NON_UNIFORM_QUAD_ANY_KHR), 1);
    assert!(spv_insts(&c.spirv).iter().any(|(op, ops)| *op == OP_DECORATE && ops.get(2) == Some(&BUILTIN_HELPER_INVOCATION)));
}

#[test]
fn sgpr_spill_lanes_get_their_own_shadows() {
    // LLVM's SGPR-to-VGPR-lane spill: lanes 0..2 of v40, restored in another order.
    let spill = |k1: i32, k2: i32| {
        vec![
            vop3(VectorAlu3Op::WritelaneB32, 40, s(4), Operand::InlineInt(0), Operand::Null),
            vop3(VectorAlu3Op::WritelaneB32, 40, s(5), Operand::InlineInt(k1), Operand::Null),
            vop3(VectorAlu3Op::WritelaneB32, 40, s(6), Operand::InlineInt(k2), Operand::Null),
            vop3(VectorAlu3Op::ReadLaneB32, 7, v(40), Operand::InlineInt(k2), Operand::Null),
            vop3(VectorAlu3Op::ReadLaneB32, 8, v(40), Operand::InlineInt(k1), Operand::Null),
            vop3(VectorAlu3Op::ReadLaneB32, 9, v(40), Operand::InlineInt(0), Operand::Null),
        ]
    };
    let ps = graphics(ShaderStage::Pixel);
    let with = compile_and_validate("PS spill lanes 1/2", spill(1, 2), &ps);
    let without = compile_and_validate("PS spill lanes 0/0", spill(0, 0), &ps);
    // Two shadows (v40 lane 1, lane 2); lane 0 is the invocation's own value.
    assert_eq!(function_vars(&with.spirv), function_vars(&without.spirv) + 2);
}

#[test]
fn static_long_branches_become_jumps() {
    // getpc at 0, s_add lit (8 B) at 4, s_addc at 12, s_setpc at 16, a skipped mov at 20,
    // target s_endpgm at 24 = getpc + 4 + 20.
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, false)),
        use_page_table: true,
        code_va: Some(0x1000_0000),
        ..Default::default()
    };
    let insts = vec![
        Inst::Sop1 { op: ScalarAlu1Op::GetPcB64, sdst: ScalarDst::Sgpr(20), src0: Operand::Null },
        Inst::Sop2 { op: ScalarAlu2Op::AddU32, sdst: ScalarDst::Sgpr(20), src0: s(20), src1: Operand::Literal(20) },
        Inst::Sop2 { op: ScalarAlu2Op::AddcU32, sdst: ScalarDst::Sgpr(21), src0: s(21), src1: Operand::InlineInt(0) },
        Inst::Sop1 { op: ScalarAlu1Op::SetPcB64, sdst: ScalarDst::Null, src0: s(20) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 3, src0: Operand::InlineInt(1) },
    ];
    let words = assemble(insts);
    let prog = decode_program(&words).expect("decode");
    let ir = hamlet_ir::lower_program(&prog, &opts).expect("lower");
    let jump = ir.blocks.iter().find(|b| b.insts.last().is_some_and(|d| matches!(d.op, Inst::Branch { cond: BranchCond::Always, .. }))).expect("a jump block");
    let target = ir.blocks.iter().find(|b| Some(b.id) == jump.branch_target).expect("target block");
    assert_eq!(target.start_pc, 24);
    assert_eq!(jump.fallthrough, None);
    let c = compile_rdna_to_spirv(&words, &opts).expect("compile");
    validate_spirv(&c.spirv).expect("spirv-val");
    // An unmatched (indirect) s_setpc is still rejected.
    let indirect = vec![Inst::Sop1 { op: ScalarAlu1Op::SetPcB64, sdst: ScalarDst::Null, src0: s(4) }];
    assert!(compile(indirect, &opts).is_err());
}

#[test]
fn sgpr_106_107_alias_vcc_in_smem_readlane_and_wave32() {
    // RDNA 2 Wave32 uses vcc_hi (s107) as a general-purpose SGPR and s[104:107] as a
    // 4-dword SMEM/MUBUF descriptor spanning s104, s105, vcc_lo (s106), vcc_hi (s107).
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true)),
        use_page_table: true,
        local_size: [32, 1, 1],
        ..Default::default()
    };
    let with_vcc = compile_and_validate(
        "CS wave32 s104..107 / vcc alias",
        vec![
            Inst::Smem {
                op: SmemOp::BufferLoadDwordx4,
                sdst: ScalarDst::Sgpr(104),
                sbase: 104,
                soffset: None,
                offset: 0,
                glc: false,
                dlc: false,
            },
            Inst::Vop1 {
                op: VectorAlu1Op::ReadFirstLaneB32,
                vdst: 106,
                src0: v(0),
            },
            vop3(VectorAlu3Op::ReadLaneB32, 107, v(0), Operand::InlineInt(7), Operand::Null),
            // Writing VccLo must not destroy VccHi; VccHi is then read back.
            Inst::Sop2 {
                op: ScalarAlu2Op::AndB32,
                sdst: ScalarDst::VccLo,
                src0: Operand::VccLo,
                src1: Operand::InlineInt(1),
            },
            Inst::Sop2 {
                op: ScalarAlu2Op::AddU32,
                sdst: ScalarDst::VccHi,
                src0: Operand::VccLo,
                src1: Operand::VccHi,
            },
            Inst::Branch { cond: BranchCond::VccZ, rel_dwords: 2 },
            Inst::Mubuf {
                op: MubufOp::LoadFormatX,
                vdata: 1,
                vaddr: 0,
                srsrc: 104,
                soffset: Some(Operand::InlineInt(0)),
                offset: 0,
                offen: false,
                idxen: true,
                glc: false,
                slc: false,
                dlc: false,
                tfe: false,
            },
        ],
        &opts,
    );
    // Baseline using only s104..105 + explicit VccLo/VccHi must have the exact same number
    // of Function variables — s106/s107 must NOT allocate separate sgpr_vars.
    let baseline = compile_and_validate(
        "CS wave32 s104..105 baseline",
        vec![
            Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::Sgpr(104), src0: Operand::InlineInt(0) },
            Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::Sgpr(105), src0: Operand::InlineInt(0) },
            Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::VccLo, src0: Operand::InlineInt(0) },
            Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::VccHi, src0: Operand::InlineInt(0) },
            Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: v(0) },
            Inst::Branch { cond: BranchCond::VccZ, rel_dwords: 1 },
            Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: Operand::InlineInt(1) },
        ],
        &opts,
    );
    assert_eq!(function_vars(&with_vcc.spirv), function_vars(&baseline.spirv));
}

#[test]
fn wave32_partial_wave_exec_and_spill_shadows() {
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, true)),
        use_page_table: true,
        local_size: [8, 1, 1],
        ..Default::default()
    };
    let make = |lane: i32| {
        vec![
            // Give v40 a regular VALU write so it is not promoted as a spill-only VGPR; this
            // specifically tests the partial-wave `k >= total` shadow path for OOB lanes.
            Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 40, src0: v(0) },
            vop3(VectorAlu3Op::WritelaneB32, 40, s(4), Operand::InlineInt(lane), Operand::Null),
            vop3(VectorAlu3Op::ReadLaneB32, 7, v(40), Operand::InlineInt(lane), Operand::Null),
        ]
    };
    let live = compile_and_validate("CS partial wave32 live lane 3", make(3), &opts);
    let spilled = compile_and_validate("CS partial wave32 OOB lane 15", make(15), &opts);
    // Partial-wave compute initializes EXEC via subgroup ballot(true).
    assert!(count_op(&live.spirv, OP_GROUP_NON_UNIFORM_BALLOT) >= 1);
    // Lane 15 >= 8 active threads allocates a shadow variable; lane 3 uses the VGPR directly.
    assert_eq!(function_vars(&spilled.spirv), function_vars(&live.spirv) + 1);
}
