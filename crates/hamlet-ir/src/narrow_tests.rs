//! Synthetic Wave64 programs for [`can_narrow_wave32`]: one accept and one reject case per rule.
//! Every instruction is 4 bytes, so instruction `i` sits at pc `4 * i`.

use super::*;
use crate::{CompileOptions, lower_program};
use hamlet_rdna::{
    BranchCond, CmpOp, DecodedInst, DppCtrl, DppInst, DppOp, DsOp, Inst, Operand, PermlaneOp,
    Program, ScalarAlu1Op as S1, ScalarAlu2Op as S2, ScalarDst, SoppHintOp, VcmpOp, VcmpPred,
    VcmpType, VectorAlu1Op as V1, VectorAlu2Op as V2, VectorAlu3Op as V3,
};

fn abi(stage: ShaderStage) -> ShaderAbi {
    // Compute: 6 user SGPRs, TGID X/Y/Z, work-item ids x/y/z.
    let rsrc2 = if stage == ShaderStage::Compute {
        (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (2 << 11)
    } else {
        0
    };
    ShaderAbi::from_pgm_rsrc(stage, 0, rsrc2, false)
}

fn verdict_for(stage: ShaderStage, insts: Vec<Inst>) -> NarrowVerdict {
    report_for(stage, insts).verdict
}

fn report_for(stage: ShaderStage, insts: Vec<Inst>) -> NarrowReport {
    let instructions = insts
        .into_iter()
        .enumerate()
        .map(|(i, op)| DecodedInst { pc_bytes: 4 * i as u32, size_bytes: 4, op })
        .collect();
    let a = abi(stage);
    let ir = lower_program(
        &Program { instructions },
        &CompileOptions { abi: Some(a), lds_bytes: 1024, ..Default::default() },
    )
    .expect("lower");
    narrow_wave32_report(&ir, &a)
}

fn compute(insts: Vec<Inst>) -> NarrowVerdict {
    verdict_for(ShaderStage::Compute, insts)
}

fn mesh(insts: Vec<Inst>) -> NarrowVerdict {
    verdict_for(ShaderStage::Mesh, insts)
}

fn reject(rule: NarrowRule, pc: u32) -> NarrowVerdict {
    NarrowVerdict::Reject { rule, pc }
}

// ---- instruction shorthands ----

fn sop1(op: S1, sdst: ScalarDst, src0: Operand) -> Inst {
    Inst::Sop1 { op, sdst, src0 }
}
fn sop2(op: S2, sdst: ScalarDst, src0: Operand, src1: Operand) -> Inst {
    Inst::Sop2 { op, sdst, src0, src1 }
}
fn vop1(op: V1, vdst: u8, src0: Operand) -> Inst {
    Inst::Vop1 { op, vdst, src0 }
}
fn vop3(op: V3, vdst: u8, src0: Operand, src1: Operand, src2: Operand) -> Inst {
    Inst::Vop3 { op, vdst, src0, src1, src2, clamp: false, abs_mask: 0, neg_mask: 0 }
}
/// `v_cmp_gt_u32 dst, src0, src1` (legacy VOPC).
fn vcmp_gt(dst: ScalarDst, src0: Operand, src1: Operand) -> Inst {
    Inst::Vopc { cmp: CmpOp::Gt, is_float: false, signed: false, dst, src0, src1 }
}
fn cmpx_eq(src0: Operand, src1: Operand) -> Inst {
    Inst::Vcmp {
        op: VcmpOp { pred: VcmpPred::Eq, ty: VcmpType::U32, cmpx: true },
        dst: ScalarDst::ExecLo,
        src0,
        src1,
        abs_mask: 0,
        neg_mask: 0,
    }
}
fn br(cond: BranchCond, rel_dwords: i16) -> Inst {
    Inst::Branch { cond, rel_dwords }
}
fn ds(op: DsOp, vdst: u8, addr: u8, data0: u8) -> Inst {
    Inst::Ds { op, vdst, addr, data0, offset0: 0, offset1: 0 }
}
fn dpp(dpp_ctrl: u16) -> Inst {
    Inst::Dpp(DppInst {
        op: DppOp::Vop1(V1::MovB32),
        vdst: 2,
        vsrc0: 1,
        vsrc1: None,
        ctrl: DppCtrl::Dpp16 { dpp_ctrl, fi: false, bound_ctrl: true, bank_mask: 0xF, row_mask: 0xF },
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
    })
}
fn global_store(vaddr: u8, vdata: u8) -> Inst {
    Inst::Global {
        op: hamlet_rdna::GlobalMemOp::StoreDword,
        vdst: 0,
        vaddr,
        vdata,
        saddr: Some(0),
        offset: 0,
    }
}
fn sendmsg(simm16: u16) -> Inst {
    Inst::SoppHint { op: SoppHintOp::SendMsg, simm16 }
}
const S: fn(u8) -> Operand = Operand::Sgpr;
const V: fn(u8) -> Operand = Operand::Vgpr;
const VCC: ScalarDst = ScalarDst::VccLo;
const EXEC: ScalarDst = ScalarDst::ExecLo;
fn sd(n: u8) -> ScalarDst {
    ScalarDst::Sgpr(n)
}
fn imm(i: i32) -> Operand {
    Operand::InlineInt(i)
}

// ---- rule 20: lane-separable LaneMask consumers ----

#[test]
fn lane_separable_mask_flow_is_accepted() {
    // if (v0 > v1) { v2 = v1 ? v3 : v4 (cndmask on vcc) } with saveexec / restore.
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),                              // 0x00
        sop2(S2::AndB64, sd(10), Operand::VccLo, Operand::ExecLo), // 0x04
        sop1(S1::AndSaveExecB64, sd(12), S(10)),               // 0x08
        br(BranchCond::ExecZ, 2),                              // 0x0c -> 0x18
        vcmp_gt(sd(14), V(3), V(4)),                           // 0x10
        Inst::Vop3Vop2 {
            op: V2::CndmaskB32,
            vdst: 2,
            src0: V(3),
            src1: V(4),
            src2: S(14),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        }, // 0x14
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)), // 0x18
        Inst::EndPgm,                                  // 0x1c
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn shift_of_a_lane_mask_is_rejected() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop2(S2::LshrB64, sd(10), Operand::VccLo, imm(1)), // 0x04
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::LaneMaskConsumer, 0x04));
}

#[test]
fn bcnt_of_exec_is_rejected() {
    let v = compute(vec![
        sop1(S1::Bcnt1I32B64, sd(4), Operand::ExecLo), // 0x00
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::LaneMaskConsumer, 0x00));
}

#[test]
fn moving_a_mask_into_vgpr_data_is_rejected() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        vop1(V1::MovB32, 2, Operand::VccLo), // 0x04
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::LaneMaskConsumer, 0x04));
}

#[test]
fn cselect_of_masks_needs_a_uniform_scc() {
    // Uniform SCC (s_cmp of user SGPRs): accepted.
    let ok = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        Inst::Sopc { cmp: CmpOp::Eq, signed: false, src0: S(0), src1: S(1) },
        sop2(S2::CselectB64, EXEC, Operand::VccLo, Operand::ExecLo),
        Inst::EndPgm,
    ]);
    assert_eq!(ok, NarrowVerdict::Ok);
    // SCC from a mask reduction (HalfReduced) selecting masks into EXEC: rejected.
    let bad = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop2(S2::AndB64, sd(10), Operand::VccLo, Operand::ExecLo), // SCC = vcc & exec != 0
        sop2(S2::CselectB64, EXEC, Operand::VccLo, S(10)),          // 0x08
        Inst::EndPgm,
    ]);
    assert_eq!(bad, reject(NarrowRule::HalfReducedConsumer, 0x08));
}

// ---- rule 21: HalfReduced branches ----

#[test]
fn execz_skip_of_a_region_with_dead_scalar_defs_is_accepted() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),                   // 0x00
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo), // 0x04
        br(BranchCond::ExecZ, 2),                   // 0x08 -> 0x14
        sop1(S1::MovB32, sd(20), imm(5)),           // 0x0c: s20 dead after the join
        vop1(V1::MovB32, 2, S(20)),                 // 0x10
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)), // 0x14
        sop1(S1::MovB32, sd(20), imm(1)),           // 0x18: kills s20
        vop1(V1::MovB32, 3, S(20)),                 // 0x1c
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn execz_skip_of_a_live_out_scalar_def_is_rejected() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo),
        br(BranchCond::ExecZ, 1),                   // 0x08 -> 0x10
        sop1(S1::MovB32, sd(20), imm(5)),           // 0x0c: s20 live at the join
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)), // 0x10
        vop1(V1::MovB32, 3, S(20)),                 // 0x14
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::SkippedRegionScalarDef, 0x0c));
}

#[test]
fn execz_skip_of_a_barrier_is_rejected() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo),
        br(BranchCond::ExecZ, 1), // 0x08 -> 0x10
        Inst::Barrier,            // 0x0c
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)),
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::SkippedRegionSideEffect, 0x0c));
}

#[test]
fn execz_skip_of_an_exec_widening_write_is_rejected() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo),
        br(BranchCond::ExecZ, 1),            // 0x08 -> 0x10
        sop1(S1::MovB64, EXEC, imm(-1)),     // 0x0c: re-enables lanes inside the skipped region
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)),
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::SkippedRegionExecWrite, 0x0c));
}

#[test]
fn nested_if_else_inside_a_skipped_region_keeps_exec_zero() {
    // Outer if (execz skip) containing an inner if/else built from the saved mask.
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),                           // 0x00
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo),   // 0x04
        br(BranchCond::ExecZ, 5),                           // 0x08 -> 0x20
        vcmp_gt(sd(14), V(2), V(3)),                        // 0x0c
        sop1(S1::AndSaveExecB64, sd(16), S(14)),            // 0x10: inner then
        sop2(S2::Andn2B64, EXEC, S(16), Operand::ExecLo),   // 0x14: inner else = saved & ~exec
        sop1(S1::MovB64, EXEC, S(16)),                      // 0x18: inner restore
        vop1(V1::MovB32, 4, V(5)),                          // 0x1c
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)),      // 0x20
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn vccz_branch_on_a_lane_mask_is_rejected() {
    // vccz on a per-lane VCC: one half can skip a region whose lanes are active.
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        br(BranchCond::VccZ, 1), // 0x04
        global_store(2, 3),
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::HalfReducedBranch, 0x04));
}

#[test]
fn uniform_vccz_branch_is_accepted() {
    // s_cselect_b64 vcc, -1, 0 under a uniform SCC (the materialised uniform boolean idiom).
    let v = compute(vec![
        Inst::Sopc { cmp: CmpOp::Eq, signed: false, src0: S(0), src1: imm(0) },
        sop2(S2::CselectB64, VCC, imm(-1), imm(0)),
        br(BranchCond::VccZ, 1),
        Inst::Barrier,
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

// ---- rule 22: v_readfirstlane ----

#[test]
fn readfirstlane_of_a_uniform_vgpr_under_full_exec_is_accepted() {
    let v = compute(vec![
        vop1(V1::CvtF32U32, 1, S(2)),        // full EXEC at launch: v1 uniform
        vop1(V1::RcpF32, 1, V(1)),
        vop1(V1::ReadFirstLaneB32, 20, V(1)),
        Inst::Smem {
            op: hamlet_rdna::SmemOp::LoadDword,
            sdst: sd(30),
            sbase: 0,
            soffset: Some(S(20)),
            offset: 0,
            glc: false,
            dlc: false,
        },
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn readfirstlane_of_a_varying_vgpr_is_rejected() {
    let v = compute(vec![
        vop1(V1::ReadFirstLaneB32, 20, V(0)), // 0x00: v0 = work-item id
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::ReadFirstLane, 0x00));
}

#[test]
fn readfirstlane_of_a_value_written_under_partial_exec_is_rejected() {
    // The hot mesh prologue shape: a uniform value written by one lane only.
    let v = compute(vec![
        sop1(S1::MovB64, EXEC, imm(1)),      // lane 0 only
        vop1(V1::MovB32, 5, S(2)),           // v5 written in lane 0 only
        sop1(S1::MovB64, EXEC, imm(-1)),
        vop1(V1::ReadFirstLaneB32, 10, V(5)), // 0x0c
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::ReadFirstLane, 0x0c));
}

fn waterfall(body: Vec<Inst>) -> Vec<Inst> {
    let mut p = vec![
        sop1(S1::MovB64, sd(46), Operand::ExecLo), // 0x00 saved exec
        sop1(S1::MovB64, sd(52), Operand::ExecLo), // 0x04 remaining lanes
        vop1(V1::ReadFirstLaneB32, 21, V(54)),     // 0x08 loop header
        cmpx_eq(S(21), V(54)),                     // 0x0c
        sop2(S2::LshlB32, sd(21), S(21), imm(5)),  // 0x10
        Inst::Smem {
            op: hamlet_rdna::SmemOp::LoadDwordx4,
            sdst: sd(56),
            sbase: 44,
            soffset: Some(S(21)),
            offset: 0,
            glc: false,
            dlc: false,
        }, // 0x14
    ];
    let n_body = body.len() as i16;
    p.extend(body);
    p.push(sop1(S1::AndN2WrExecB64, sd(52), S(52))); // remaining &= ~processed
    p.push(br(BranchCond::Scc1, -(6 + n_body))); // back to 0x08
    p.push(sop1(S1::MovB64, EXEC, S(46)));
    p.push(sop1(S1::MovB64, sd(52), Operand::ExecLo)); // kills s52
    p.push(Inst::EndPgm);
    p
}

#[test]
fn readfirstlane_waterfall_is_accepted() {
    let v = compute(waterfall(vec![Inst::Mubuf {
        op: hamlet_rdna::MubufOp::LoadDword,
        vdata: 33,
        vaddr: 24,
        srsrc: 56,
        soffset: Some(imm(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    }]));
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn waterfall_body_with_a_store_is_rejected() {
    // 0x18 is the first body instruction.
    let v = compute(waterfall(vec![global_store(24, 33)]));
    assert_eq!(v, reject(NarrowRule::Waterfall, 0x18));
}

// ---- rule 23: v_readlane / v_writelane ----

#[test]
fn readlane_of_a_uniform_vgpr_is_accepted() {
    let v = compute(vec![
        vop1(V1::MovB32, 7, S(3)), // uniform under full EXEC
        vop3(V3::ReadLaneB32, 20, V(7), imm(40), S(0)),
        vop3(V3::WritelaneB32, 8, S(20), imm(3), S(0)),
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn readlane_of_a_varying_vgpr_is_rejected() {
    let v = compute(vec![
        vop3(V3::ReadLaneB32, 20, V(0), imm(40), S(0)), // 0x00
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::ReadLane, 0x00));
}

#[test]
fn writelane_of_a_non_uniform_sgpr_is_rejected() {
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop2(S2::AndB64, sd(10), Operand::VccLo, Operand::ExecLo), // SCC HalfReduced
        sop2(S2::CselectB32, sd(20), imm(1), imm(0)),               // s20 HalfReduced
        vop3(V3::WritelaneB32, 8, S(20), imm(3), S(0)),             // 0x0c
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::WriteLane, 0x0c));
}

// ---- rule 24: v_mbcnt ----

#[test]
fn mbcnt_lane_id_idiom_is_accepted() {
    let v = compute(vec![
        vop3(V3::MbcntLoU32B32, 0, imm(-1), imm(0), S(0)),
        vop3(V3::MbcntHiU32B32, 0, imm(-1), V(0), S(0)),
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn mbcnt_over_a_dynamic_mask_is_rejected() {
    let v = compute(vec![
        vop3(V3::MbcntLoU32B32, 0, Operand::ExecLo, imm(0), S(0)), // 0x00
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::Mbcnt, 0x00));
}

// ---- rule 25: cross-lane data movement ----

#[test]
fn row_dpp_permlanex16_and_swizzle_are_accepted() {
    let v = compute(vec![
        dpp(0x1B),  // quad_perm
        dpp(0x111), // row_shr:1
        dpp(0x150), // row_share:0
        dpp(0x160), // row_xmask:0
        Inst::Permlane {
            op: PermlaneOp::Permlanex16B32,
            vdst: 3,
            src0: V(1),
            src1: S(0),
            src2: S(1),
            fi: false,
            bound_ctrl: false,
        },
        Inst::Ds { op: DsOp::SwizzleB32, vdst: 4, addr: 1, data0: 0, offset0: 0x1F, offset1: 0x80 },
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn wave_level_dpp_is_rejected() {
    let v = compute(vec![dpp(0x142) /* row_bcast:15 */, Inst::EndPgm]);
    assert_eq!(v, reject(NarrowRule::CrossHalfLane, 0x00));
}

#[test]
fn ds_bpermute_is_rejected() {
    let v = compute(vec![ds(DsOp::BpermuteB32, 2, 0, 1), Inst::EndPgm]);
    assert_eq!(v, reject(NarrowRule::CrossHalfLane, 0x00));
}

#[test]
fn ds_append_is_rejected() {
    let v = compute(vec![ds(DsOp::Append, 2, 0, 0), Inst::EndPgm]);
    assert_eq!(v, reject(NarrowRule::DsAppend, 0x00));
}

// ---- LDS ordering (intra-wave LDS exchange becomes a cross-subgroup race) ----

#[test]
fn barrier_separated_lds_exchange_is_accepted() {
    let v = compute(vec![
        ds(DsOp::WriteB32, 0, 0, 1),
        Inst::Barrier,
        ds(DsOp::ReadB32, 2, 3, 0),
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn lds_read_after_write_without_a_barrier_is_rejected() {
    let v = compute(vec![
        ds(DsOp::WriteB32, 0, 0, 1),
        ds(DsOp::ReadB32, 2, 3, 0), // 0x04
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::LdsOrdering, 0x04));
}

// ---- rules 26 / 27: scalar side effects ----

#[test]
fn gs_alloc_req_with_uniform_m0_is_accepted() {
    let v = mesh(vec![
        sop1(S1::MovB32, ScalarDst::M0, S(17)),
        sendmsg(9),
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

#[test]
fn gs_alloc_req_with_non_uniform_m0_is_rejected() {
    let v = mesh(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop2(S2::AndB64, sd(10), Operand::VccLo, Operand::ExecLo),
        sop2(S2::CselectB32, ScalarDst::M0, imm(1), imm(0)),
        sendmsg(9), // 0x0c
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::GsAllocM0, 0x0c));
}

#[test]
fn other_sendmsg_is_rejected() {
    let v = compute(vec![sendmsg(3), Inst::EndPgm]);
    assert_eq!(v, reject(NarrowRule::SendMsg, 0x00));
}

// ---- rule 28: unclassified opcodes ----

#[test]
fn unclassified_opcode_is_rejected() {
    // Wave32 saveexec form inside a guest Wave64 program.
    let v = compute(vec![sop1(S1::AndSaveExecB32, sd(4), S(6)), Inst::EndPgm]);
    assert_eq!(v, reject(NarrowRule::Unclassified, 0x00));
}

#[test]
fn guest_wave32_and_graphics_programs_are_not_applicable() {
    let a = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 0, true);
    let prog = Program { instructions: vec![DecodedInst { pc_bytes: 0, size_bytes: 4, op: Inst::EndPgm }] };
    let ir = lower_program(&prog, &CompileOptions { abi: Some(a), ..Default::default() }).unwrap();
    assert_eq!(can_narrow_wave32(&ir, &a), reject(NarrowRule::NotApplicable, 0));
    let px = abi(ShaderStage::Pixel);
    assert_eq!(can_narrow_wave32(&ir, &px), reject(NarrowRule::NotApplicable, 0));
}

#[test]
fn report_lists_every_violation_with_the_earliest_as_verdict() {
    let insts = vec![
        vop1(V1::ReadFirstLaneB32, 20, V(0)),            // 0x00
        vop3(V3::ReadLaneB32, 21, V(0), imm(1), S(0)),   // 0x04
        Inst::EndPgm,
    ];
    let instructions = insts
        .into_iter()
        .enumerate()
        .map(|(i, op)| DecodedInst { pc_bytes: 4 * i as u32, size_bytes: 4, op })
        .collect();
    let a = abi(ShaderStage::Compute);
    let ir = lower_program(&Program { instructions }, &CompileOptions { abi: Some(a), ..Default::default() })
        .unwrap();
    let r = narrow_wave32_report(&ir, &a);
    assert_eq!(r.verdict, reject(NarrowRule::ReadFirstLane, 0x00));
    assert_eq!(
        r.violations,
        vec![
            NarrowViolation { rule: NarrowRule::ReadFirstLane, pc: 0x00 },
            NarrowViolation { rule: NarrowRule::ReadLane, pc: 0x04 },
        ]
    );
}

// ---- review regressions and extra shapes ----

#[test]
fn skipped_def_of_a_64_bit_shift_source_high_half_is_rejected() {
    // v_lshlrev_b64 reads s[2:3]: the s3 def in the skipped region is live at the join.
    let v = compute(vec![
        vcmp_gt(VCC, V(0), V(1)),
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo),
        br(BranchCond::ExecZ, 1),                      // 0x08 -> 0x10
        sop1(S1::MovB32, sd(3), imm(7)),               // 0x0c
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)), // 0x10
        vop3(V3::LshlrevB64, 4, imm(1), S(2), Operand::InlineInt(0)),
        Inst::EndPgm,
    ]);
    assert_eq!(v, reject(NarrowRule::SkippedRegionScalarDef, 0x0c));
}

/// `v_readfirstlane` + `v_cmp_eq` + `s_and_saveexec_b64` waterfall closed by
/// `s_xor_b64 exec, exec, s[48:49]`; `extra` sits in the body at 0x14.
fn saveexec_waterfall(extra: Inst) -> Vec<Inst> {
    vec![
        vop1(V1::MovB32, 60, imm(0)),                  // 0x00
        vop1(V1::ReadFirstLaneB32, 21, V(54)),         // 0x04 loop header
        Inst::Vcmp {
            op: VcmpOp { pred: VcmpPred::Eq, ty: VcmpType::U32, cmpx: false },
            dst: VCC,
            src0: S(21),
            src1: V(54),
            abs_mask: 0,
            neg_mask: 0,
        }, // 0x08
        sop1(S1::AndSaveExecB64, sd(48), Operand::VccLo), // 0x0c
        vop1(V1::MovB32, 60, imm(1)),                  // 0x10
        extra,                                         // 0x14
        sop2(S2::XorB64, EXEC, Operand::ExecLo, S(48)), // 0x18
        br(BranchCond::ExecNz, -7),                    // 0x1c -> 0x04
        Inst::EndPgm,
    ]
}

#[test]
fn saveexec_waterfall_is_accepted() {
    assert_eq!(compute(saveexec_waterfall(vop1(V1::MovB32, 61, imm(2)))), NarrowVerdict::Ok);
}

#[test]
fn waterfall_body_clobbering_the_saved_mask_is_rejected() {
    let v = compute(saveexec_waterfall(sop1(S1::MovB64, sd(48), Operand::ExecLo)));
    assert_eq!(v, reject(NarrowRule::Waterfall, 0x14));
}

#[test]
fn waterfall_whose_remaining_mask_is_not_a_copy_of_exec_is_rejected() {
    let mut p = waterfall(vec![]);
    p[1] = sop1(S1::MovB64, sd(52), imm(0)); // remaining lanes start empty
    assert_eq!(compute(p), reject(NarrowRule::Waterfall, 0x08));
}

#[test]
fn loop_with_a_guarded_exec_exit_is_accepted() {
    let v = compute(vec![
        sop1(S1::MovB64, sd(10), Operand::ExecLo),      // 0x00
        vop1(V1::NotB32, 0, V(0)),                      // 0x04 loop header
        vcmp_gt(VCC, V(0), V(1)),                       // 0x08
        sop2(S2::Andn2B64, EXEC, Operand::ExecLo, Operand::VccLo), // 0x0c lanes leave
        br(BranchCond::ExecNz, -4),                     // 0x10 -> 0x04
        sop1(S1::MovB64, EXEC, S(10)),                  // 0x14
        Inst::EndPgm,
    ]);
    assert_eq!(v, NarrowVerdict::Ok);
}

/// A guarded `HalfReduced` value copied to s5, optionally followed by an `EXEC` write that may
/// enable lanes, then branched on at 0x14.
fn guard_then_branch(widen: bool) -> Vec<Inst> {
    vec![
        vcmp_gt(VCC, V(0), V(1)),                                   // 0x00
        sop2(S2::AndB64, EXEC, Operand::ExecLo, Operand::VccLo),    // 0x04 SCC: EXEC != 0
        sop2(S2::CselectB32, sd(5), imm(1), imm(0)),                // 0x08
        if widen { sop1(S1::MovB64, EXEC, imm(-1)) } else { vop1(V1::MovB32, 2, imm(0)) }, // 0x0c
        sop2(S2::AndB32, sd(6), S(5), S(5)),                        // 0x10
        br(BranchCond::Scc1, 0),                                    // 0x14
        Inst::EndPgm,
    ]
}

#[test]
fn branch_on_a_guarded_copy_of_an_exec_test_is_accepted() {
    assert_eq!(compute(guard_then_branch(false)), NarrowVerdict::Ok);
}

#[test]
fn exec_widening_write_drops_the_guard() {
    assert_eq!(compute(guard_then_branch(true)), reject(NarrowRule::HalfReducedBranch, 0x14));
}

#[test]
fn zero_tests_of_lane_masks_are_listed_for_emission() {
    let r = report_for(
        ShaderStage::Compute,
        vec![
            vcmp_gt(VCC, V(0), V(1)),                                // 0x00
            sop2(S2::AndB64, EXEC, Operand::ExecLo, Operand::VccLo), // 0x04 SCC: EXEC != 0
            Inst::SopcExt { op: hamlet_rdna::ScalarCmpExtOp::CmpLgU64, src0: Operand::ExecLo, src1: imm(0) }, // 0x08
            br(BranchCond::Scc0, 0),                                 // 0x0c
            sop2(S2::AndB64, sd(8), S(2), imm(-1)),                  // 0x10 uniform: full test
            Inst::EndPgm,
        ],
    );
    assert_eq!(r.verdict, NarrowVerdict::Ok);
    assert_eq!(r.masked_zero_tests, [0x04, 0x08].into());
}

// ---- spec A5 R1: EXEC-masked liveness at a skipped region's exit ----

/// If-region defining the mask s[20:21] at 0x0c; the join block reads it through `masked` at
/// 0x10 (before the `EXEC` restore at 0x14 when `masked_first`, after it otherwise).
fn r1_join(masked: Inst, masked_first: bool) -> Vec<Inst> {
    let restore = sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12));
    let (a, b) = if masked_first { (masked, restore) } else { (restore, masked) };
    vec![
        vcmp_gt(VCC, V(0), V(1)),                         // 0x00
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo), // 0x04
        br(BranchCond::ExecZ, 1),                         // 0x08 -> 0x10
        vcmp_gt(sd(20), V(2), V(3)),                      // 0x0c: region def of s[20:21]
        a,                                                // 0x10
        b,                                                // 0x14
        Inst::Vop3Vop2 {
            op: V2::CndmaskB32,
            vdst: 4,
            src0: V(5),
            src1: V(6),
            src2: S(20),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        }, // 0x18
        Inst::EndPgm,
    ]
}

#[test]
fn r1_exec_masked_reads_before_the_restore_are_not_live() {
    let x = Operand::ExecLo;
    for masked in [
        sop2(S2::AndB64, sd(20), S(20), x),
        sop2(S2::AndB64, sd(20), x, S(20)),
        sop2(S2::NandB64, sd(20), S(20), x),
        sop2(S2::Andn2B64, sd(20), x, S(20)),
    ] {
        assert_eq!(compute(r1_join(masked.clone(), true)), NarrowVerdict::Ok, "{masked:?}");
    }
}

#[test]
fn r1_reads_not_masked_by_a_zero_exec_stay_live() {
    let x = Operand::ExecLo;
    // `s20 & ~exec` and `s20 | exec` depend on s20 while the own EXEC is zero.
    for masked in [sop2(S2::Andn2B64, sd(20), S(20), x), sop2(S2::OrB64, sd(20), S(20), x)] {
        assert_eq!(
            compute(r1_join(masked.clone(), true)),
            reject(NarrowRule::SkippedRegionScalarDef, 0x0c),
            "{masked:?}"
        );
    }
    // A masked read after the widening restore is an ordinary use.
    assert_eq!(
        compute(r1_join(sop2(S2::AndB64, sd(20), S(20), x), false)),
        reject(NarrowRule::SkippedRegionScalarDef, 0x0c)
    );
}

/// Region 1 (0x08..0x10) defines s[42:43]. After its join a second if (branch at 0x1c, `cond`)
/// redefines s[42:43] on its fall-through; the masked read at 0x24 is reached from 0x1c's taken
/// edge without a redefinition.
fn r1_two_ifs(cond: BranchCond) -> Vec<Inst> {
    vec![
        vcmp_gt(VCC, V(0), V(1)),                                // 0x00
        sop1(S1::AndSaveExecB64, sd(12), Operand::VccLo),        // 0x04
        br(BranchCond::ExecZ, 1),                                // 0x08 -> 0x10
        vcmp_gt(sd(42), V(2), V(3)),                             // 0x0c: region 1 def
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(12)),           // 0x10: join 1, widening
        vcmp_gt(VCC, V(4), V(5)),                                // 0x14
        sop1(S1::AndSaveExecB64, sd(14), Operand::VccLo),        // 0x18
        br(cond, 1),                                             // 0x1c -> 0x24
        vcmp_gt(sd(42), V(6), V(7)),                             // 0x20
        sop2(S2::AndB64, sd(42), S(42), Operand::ExecLo),        // 0x24
        sop2(S2::OrB64, EXEC, Operand::ExecLo, S(14)),           // 0x28
        Inst::Vop3Vop2 {
            op: V2::CndmaskB32,
            vdst: 8,
            src0: V(9),
            src1: V(10),
            src2: S(42),
            clamp: false,
            abs_mask: 0,
            neg_mask: 0,
        }, // 0x2c
        Inst::EndPgm,
    ]
}

#[test]
fn r1_masked_read_on_an_execz_taken_path_is_not_live() {
    // The taken edge of `s_cbranch_execz` is only taken with the own EXEC zero.
    assert_eq!(compute(r1_two_ifs(BranchCond::ExecZ)), NarrowVerdict::Ok);
}

#[test]
fn r1_masked_read_on_an_execnz_taken_path_stays_live() {
    // The taken edge of `s_cbranch_execnz` runs with live lanes: the read at 0x24 is a use.
    assert_eq!(compute(r1_two_ifs(BranchCond::ExecNz)), reject(NarrowRule::SkippedRegionScalarDef, 0x0c));
}

// ---- spec A5 R2: zero tests of a mask must-copied into EXEC ----

/// cc3f6347's remaining-lanes latch: the loop head 0x08 copies s[38:39] into EXEC, the latch
/// 0x14/0x18 zero-tests the updated s[38:39] through SCC. `head_reads_exec` puts a vector op
/// before the copy; `exit_reads_exec` reads EXEC at the exit before it is restored.
fn r2_latch(head_reads_exec: bool, exit_reads_exec: bool) -> Vec<Inst> {
    let copy = sop1(S1::MovB64, EXEC, S(38));
    let work = Inst::Vop2 { op: V2::AddNcU32, vdst: 1, src0: imm(1), vsrc1: 1 };
    let (h0, h1) = if head_reads_exec { (work, copy) } else { (copy, work) };
    let restore = sop1(S1::MovB64, EXEC, S(18));
    let read = vop1(V1::MovB32, 5, V(6));
    let (x0, x1) = if exit_reads_exec { (read, restore) } else { (restore, read) };
    vec![
        sop1(S1::MovB64, sd(38), Operand::ExecLo),           // 0x00 remaining lanes
        sop1(S1::MovB64, sd(18), Operand::ExecLo),           // 0x04 saved
        h0,                                                  // 0x08 loop head
        h1,                                                  // 0x0c
        cmpx_eq(V(0), V(1)),                                 // 0x10
        sop2(S2::Andn2B64, sd(38), S(38), Operand::ExecLo),  // 0x14 SCC = remaining != 0
        br(BranchCond::Scc1, -5),                            // 0x18 -> 0x08
        x0,                                                  // 0x1c
        x1,                                                  // 0x20
        Inst::EndPgm,
    ]
}

#[test]
fn r2_remaining_lanes_latch_copied_into_exec_is_accepted() {
    let r = report_for(ShaderStage::Compute, r2_latch(false, false));
    assert_eq!(r.verdict, NarrowVerdict::Ok);
    assert!(r.masked_zero_tests.contains(&0x14));
}

#[test]
fn r2_latch_whose_target_reads_exec_before_the_copy_is_rejected() {
    assert_eq!(compute(r2_latch(true, false)), reject(NarrowRule::HalfReducedBranch, 0x18));
}

#[test]
fn r2_exit_reading_exec_before_restoring_it_is_rejected() {
    // The half that leaves the loop early keeps its own last-iteration EXEC.
    assert_eq!(compute(r2_latch(false, true)), reject(NarrowRule::SkippedRegionScalarDef, 0x08));
}

/// `if (any(v0 > v1))` on SCC of `s_and_b64 s[10:11], vcc, exec`: the nonzero side (0x18) copies
/// the mask into EXEC; the zero side 0x10 is inside the region and runs `zero_side`.
fn r2_diamond(zero_side: Inst) -> Vec<Inst> {
    vec![
        sop1(S1::MovB64, sd(12), Operand::ExecLo),             // 0x00
        vcmp_gt(VCC, V(0), V(1)),                              // 0x04
        sop2(S2::AndB64, sd(10), Operand::VccLo, Operand::ExecLo), // 0x08
        br(BranchCond::Scc1, 2),                               // 0x0c -> 0x18
        zero_side,                                             // 0x10
        br(BranchCond::Always, 2),                             // 0x14 -> 0x20
        sop1(S1::MovB64, EXEC, S(10)),                         // 0x18
        global_store(2, 4),                                    // 0x1c
        sop1(S1::MovB64, EXEC, S(12)),                         // 0x20
        Inst::EndPgm,
    ]
}

#[test]
fn r2_zero_side_that_also_copies_the_mask_is_accepted() {
    assert_eq!(compute(r2_diamond(sop1(S1::MovB64, EXEC, S(10)))), NarrowVerdict::Ok);
}

#[test]
fn r2_zero_side_running_with_live_lanes_is_rejected() {
    // An any-lane test that is not copied into EXEC on both sides keeps the existing rule.
    assert_eq!(compute(r2_diamond(global_store(2, 3))), reject(NarrowRule::HalfReducedBranch, 0x0c));
}

