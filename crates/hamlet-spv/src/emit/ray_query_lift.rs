//! Clean-room structural lifter from RDNA 2 `Bvh64IntersectRay` traversal loops to hardware
//! Vulkan `SPV_KHR_ray_query` (`OpRayQueryInitializeKHR` / `OpRayQueryProceedKHR`).
//!
//! Design invariants:
//! - Strictly opt-in behind `crate::hw_rt_lift_enabled()` (`HAMLET_HW_RT=1`). When off (or for
//!   any shader without `MimgOp::Bvh64IntersectRay`), emitted SPIR-V is 100% byte-identical.
//! - Matches the console DXC RDNA 2 inline-RayQuery loop template structurally (no shader hashes
//!   or hardcoded register numbers):
//!   1. `PureOpaque` (e.g. shadow/occlusion rays with `OPAQUE | TERMINATE_ON_FIRST_HIT`).
//!   2. `InlineBackface` (NO_OPAQUE back-face commit + front-face min-t accumulator).
//!   3. `BranchedCallback` (any-hit candidate callback block — ALU material-record checks AND
//!      texture alpha-test waterfall loops — re-emitted verbatim inside a subgroup-synchronized
//!      `OpRayQueryProceedKHR` loop).
//! - Rebuilds exact guest `inst_ptr = (tlas_leaf_off >> 3) + 16 * vk_instance_id + 6` and exact
//!   guest `tri_ptr` via `HwTlasTable` (`arg1_va`) + per-BLAS `leaf_map` so all post-loop guest
//!   code reading guest `InstanceNode` / `Triangle` memory runs bit-for-bit untouched.

use super::*;
use hamlet_ir::IrModule;
use hamlet_rdna::{DecodedInst, MimgOp, VcmpPred, VcmpType};
use std::collections::{HashMap, HashSet};

/// Number of TLAS descriptor slots in Set 0 Binding 0 (must match `hamlet_vk::hw_rt::MAX_HW_TLAS_SLOTS`).
pub(super) const HW_TLAS_ARRAY_SLOTS: u32 = 32;
/// Open-addressed hash table capacity in `HwTlasTable` (must match `hamlet_vk::hw_rt::HW_TLAS_TABLE_CAP`).
const HW_TLAS_TABLE_CAP: u32 = 64;
/// Synthetic sentinel block ID marking the end of a re-emitted callback CFG slice.
const CB_DONE_BLOCK: u32 = 0xFFFF_FFFE;
/// Max iterations for an inner callback mini-dispatcher (waterfall loops iterate <= 32/64 times).
const CB_MAX_ITERS: u32 = 4096;

/// Vulkan `RayFlags` bit definitions (`SPV_KHR_ray_query`).
const RF_OPAQUE: u32 = 0x01;
const RF_NO_OPAQUE: u32 = 0x02;
const RF_TERMINATE_ON_FIRST_HIT: u32 = 0x04;
const RF_CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const RF_CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
const RF_CULL_NON_OPAQUE: u32 = 0x80;

/// Source register for a ray origin or direction component at loop entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RaySource {
    Vgpr(u8),
    Sgpr(u8),
}

/// One basic block cloned from a `BranchedCallback` region before the traversal loop is pruned.
#[derive(Debug, Clone)]
pub(super) struct CallbackBlock {
    pub orig_id: u32,
    pub insts: Vec<DecodedInst>,
    pub fallthrough: Option<u32>,
    pub branch_target: Option<u32>,
}

/// Mapping of committed-hit output VGPRs written when `OpRayQueryGetIntersectionTypeKHR(Committed) == 1`.
#[derive(Debug, Clone, Default)]
pub(super) struct CommittedOutputs {
    pub v_t: Option<u8>,
    pub v_hitkind: Option<u8>,
    pub v_tri: Option<u8>,
    pub v_inst: Option<u8>,
    pub v_u: Option<u8>,
    pub v_v: Option<u8>,
}

/// Candidate VGPRs populated before invoking a cloned guest `BranchedCallback`.
#[derive(Debug, Clone, Default)]
pub(super) struct CandidateInputs {
    pub v_t: Option<u8>,
    pub v_hitkind: Option<u8>,
    pub v_tri: Option<u8>,
    pub v_inst: Option<u8>,
    pub v_u: Option<u8>,
    pub v_v: Option<u8>,
}

#[derive(Debug, Clone)]
pub(super) enum LoopKind {
    /// No candidate callback (`OPAQUE | TERMINATE_ON_FIRST_HIT`).
    PureOpaque {
        outputs: CommittedOutputs,
    },
    /// Back-face-only commit + front-face `min(v_min_front_t, t_cand)` accumulator (`NO_OPAQUE`).
    InlineBackface {
        v_min_front_t: u8,
        outputs: CommittedOutputs,
    },
    /// Arbitrary guest candidate callback CFG slice re-emitted inside `OpRayQueryProceedKHR`.
    BranchedCallback {
        cb_entry_block: u32,
        cb_blocks: Vec<CallbackBlock>,
        inputs: CandidateInputs,
        outputs: CommittedOutputs,
        accept_mask: ScalarDst,
        /// `true`: confirm when `accept_mask` bit == 1 (`src1 == v_t_cand`).
        /// `false`: confirm when `accept_mask` bit == 0 (`src0 == v_t_cand`).
        accept_when_one: bool,
        /// Optional candidate `inst_ptr` SGPR (wave-uniform inside a `Bvh32` waterfall iteration).
        s_inst_ptr: Option<u8>,
        /// Optional candidate 64-bit `(inst_ptr >> 3) << 6` SGPR pair (`Bvh32` callbacks).
        s_inst_off_lo: Option<u8>,
        /// When `true`, partition candidate lanes by `cand_inst_ptr` so wave-uniform SGPRs and
        /// `ReadFirstLaneB32` inside `Bvh32` callbacks see identical `inst_ptr` across all active lanes.
        waterfall_by_inst: bool,
    },
}

#[derive(Debug, Clone)]
pub(super) struct LiftedBvh64Loop {
    /// Entry block that replaces the entire loop (`pop_block`, target of the pre-loop unconditional branch).
    pub entry_block: u32,
    /// First block immediately after the loop back-edge.
    pub exit_block: u32,
    /// Dead blocks inside `[loop_head_bb ..= back_edge_bb]` (excluding `entry_block`) to clear on rewrite.
    pub dead_blocks: Vec<u32>,

    pub tlas_sgpr_lo: u8,
    pub tlas_sgpr_hi: u8,
    /// When `true` (`Bvh32`), `tlas_sgpr_lo` holds `(tlas_va >> 8) as u32` (40-bit VA).
    pub tlas_is_shr8: bool,

    pub v_tmax: u8,
    /// Optional VGPR holding `tmin` (`None` means `0.0`).
    pub v_tmin: Option<u8>,
    pub ray_origin: [RaySource; 3],
    pub ray_dir: [RaySource; 3],

    pub ray_flags: u32,
    pub cull_mask: u32,
    pub kind: LoopKind,
}

fn operand_imm_u32(op: Operand) -> Option<u32> {
    match op {
        Operand::InlineInt(i) => Some(i as u32),
        Operand::InlineFloat(bits) => Some(bits),
        Operand::Literal(lit) => Some(lit),
        Operand::Null => Some(0),
        _ => None,
    }
}

fn operand_vgpr(op: Operand) -> Option<u8> {
    match op {
        Operand::Vgpr(v) => Some(v),
        _ => None,
    }
}

fn operand_sgpr(op: Operand) -> Option<u8> {
    match op {
        Operand::Sgpr(s) => Some(s),
        _ => None,
    }
}

fn operand_to_scalar_dst(op: Operand) -> Option<ScalarDst> {
    match op {
        Operand::Sgpr(s) => Some(ScalarDst::Sgpr(s)),
        Operand::VccLo => Some(ScalarDst::VccLo),
        Operand::VccHi => Some(ScalarDst::VccHi),
        Operand::ExecLo => Some(ScalarDst::ExecLo),
        Operand::ExecHi => Some(ScalarDst::ExecHi),
        _ => None,
    }
}

/// Decode a `Vop2::CndmaskB32` or `Vop3Vop2::CndmaskB32` into `(vdst, src0, src1, cond_dst)`.
fn decode_cndmask(inst: &Inst) -> Option<(u8, Operand, Operand, ScalarDst)> {
    match *inst {
        Inst::Vop2 {
            op: VectorAlu2Op::CndmaskB32,
            vdst,
            src0,
            vsrc1,
        } => Some((vdst, src0, Operand::Vgpr(vsrc1), ScalarDst::VccLo)),
        Inst::Vop3Vop2 {
            op: VectorAlu2Op::CndmaskB32,
            vdst,
            src0,
            src1,
            src2,
            ..
        } => {
            let cond = operand_to_scalar_dst(src2).unwrap_or(ScalarDst::VccLo);
            Some((vdst, src0, src1, cond))
        }
        _ => None,
    }
}

/// Scan `ir` for every `MimgOp::Bvh64IntersectRay` traversal loop matching the RDNA 2 inline-RayQuery
/// template. Returns all cleanly matched loops (unmatched loops are left for software fallback).
pub(super) fn analyze_bvh64_loops(ir: &IrModule) -> Vec<LiftedBvh64Loop> {
    if !crate::hw_rt_lift_enabled() {
        return Vec::new();
    }
    // Flatten instructions with their `(block_id, pc_bytes, &DecodedInst)` for linear structural matching.
    let mut flat: Vec<(u32, &DecodedInst)> = Vec::new();
    let mut pc_to_bb: HashMap<u32, u32> = HashMap::new();
    for bb in &ir.blocks {
        pc_to_bb.insert(bb.start_pc, bb.id);
        for d in &bb.insts {
            flat.push((bb.id, d));
        }
    }
    if !flat.iter().any(|(_, d)| matches!(&d.op, Inst::Mimg(m) if m.op == MimgOp::Bvh64IntersectRay)) {
        return Vec::new();
    }

    // Collect backward `Branch { cond: Scc1 }` edges as `(target_pc, branch_pc, target_bb, branch_bb)`.
    let mut back_edges: Vec<(u32, u32, u32, u32)> = Vec::new();
    for bb in &ir.blocks {
        if let (Some(last), Some(target_bb)) = (bb.insts.last(), bb.branch_target)
            && matches!(last.op, Inst::Branch { cond: BranchCond::Scc1, .. })
        {
            let target_pc = ir.blocks[target_bb as usize].start_pc;
            if target_pc < last.pc_bytes {
                back_edges.push((target_pc, last.pc_bytes, target_bb, bb.id));
            }
        }
    }

    let mut out = Vec::new();
    let mut claimed_blocks: HashSet<u32> = HashSet::new();

    for (site_idx, &(_site_bb, site_d)) in flat.iter().enumerate() {
        let Inst::Mimg(m) = &site_d.op else { continue };
        if m.op != MimgOp::Bvh64IntersectRay {
            continue;
        }
        let regs = m.address_registers();
        if regs.len() < 9 {
            continue;
        }
        let site_pc = site_d.pc_bytes;

        // Innermost enclosing backward Scc1 loop.
        let Some(&(loop_head_pc, back_pc, loop_head_bb, back_bb)) = back_edges
            .iter()
            .filter(|&&(t_pc, b_pc, _, _)| t_pc <= site_pc && site_pc <= b_pc)
            .min_by_key(|&&(t_pc, b_pc, _, _)| b_pc - t_pc)
        else {
            continue;
        };

        // Entry block is either:
        //  (a) `loop_head_bb`'s immediate fallthrough (`pop_pc`), targeted by a pre-loop
        //      unconditional `Branch Always` (possibly separated from `loop_head_bb` by alignment Nops), OR
        //  (b) `loop_head_bb` itself for a single-entry natural loop (pre-loop falls straight into
        //      `loop_head_bb` and `loop_head_bb` begins with the `Vcmp Ge ExecLo, 0, v_node` pop guard).
        let entry_bb = if let Some(ft) = ir.blocks[loop_head_bb as usize].fallthrough
            && ft > loop_head_bb
            && ft <= back_bb
            && ir.blocks[..loop_head_bb as usize].iter().rev().take(4).any(|b| {
                b.branch_target == Some(ft)
                    && b.insts
                        .last()
                        .is_some_and(|d| matches!(d.op, Inst::Branch { cond: BranchCond::Always, .. }))
            })
        {
            ft
        } else if loop_head_bb > 0
            && ir.blocks[(loop_head_bb - 1) as usize].fallthrough == Some(loop_head_bb)
            && ir.blocks[loop_head_bb as usize].insts.iter().any(|d| {
                matches!(
                    d.op,
                    Inst::Vcmp { op, dst: ScalarDst::ExecLo, src0, .. }
                    if op.cmpx && op.pred == VcmpPred::Ge && op.ty == VcmpType::I32 && operand_imm_u32(src0) == Some(0)
                )
            })
        {
            loop_head_bb
        } else {
            continue;
        };
        let Some(exit_bb) = ir.blocks[back_bb as usize].fallthrough else {
            continue;
        };
        if (loop_head_bb..=back_bb).any(|b| claimed_blocks.contains(&b)) {
            continue;
        }

        // Slice instructions after `Bvh64IntersectRay` up to `back_pc`.
        let after_start = site_idx + 1;
        let after_end = flat.partition_point(|(_, d)| d.pc_bytes <= back_pc);
        let after = &flat[after_start..after_end];

        // Find instance block: `Vcmp Eq I32 cmpx=true dst=ExecLo src0=6` .. `Vcmp Gt U32 cmpx=true dst=ExecLo src0=4`.
        let Some(inst_start) = after.iter().position(|(_, d)| {
            matches!(
                d.op,
                Inst::Vcmp { op, dst: ScalarDst::ExecLo, src0, .. }
                if op.cmpx && op.pred == VcmpPred::Eq && op.ty == VcmpType::I32 && operand_imm_u32(src0) == Some(6)
            )
        }) else {
            continue;
        };
        let Some(tri_rel) = after[inst_start..].iter().position(|(_, d)| {
            matches!(
                d.op,
                Inst::Vcmp { op, dst: ScalarDst::ExecLo, src0, .. }
                if op.cmpx && op.pred == VcmpPred::Gt && op.ty == VcmpType::U32 && operand_imm_u32(src0) == Some(4)
            )
        }) else {
            continue;
        };
        let tri_start = inst_start + tri_rel;
        let inst_blk = &after[inst_start..tri_start];

        // Find end of triangle block: `Vop2.AndB32 src0=14`.
        let Some(tri_len) = after[tri_start..].iter().position(|(_, d)| {
            matches!(
                d.op,
                Inst::Vop2 { op: VectorAlu2Op::AndB32, src0, .. }
                if operand_imm_u32(src0) == Some(14)
            )
        }) else {
            continue;
        };
        let tri_blk = &after[tri_start..tri_start + tri_len];

        // 1. Extract `(tlas_sgpr_lo, tlas_sgpr_hi)` right before `Global.LoadDwordx3 offset=64` in `inst_blk`.
        let Some(gload64_idx) = inst_blk.iter().position(|(_, d)| {
            matches!(d.op, Inst::Global { op: GlobalMemOp::LoadDwordx3, offset: 64, .. })
        }) else {
            continue;
        };
        let mut tlas_lo: Option<u8> = None;
        let mut tlas_hi: Option<u8> = None;
        for (_, d) in &inst_blk[gload64_idx.saturating_sub(8)..gload64_idx] {
            match d.op {
                Inst::VopCarry { op: VectorCarryOp::AddCoU32, src0, .. } => {
                    if let Some(s) = operand_sgpr(src0) {
                        tlas_lo = Some(s);
                    }
                }
                Inst::Vop1 { op: VectorAlu1Op::MovB32, src0, .. } => {
                    if let Some(s) = operand_sgpr(src0) {
                        tlas_hi = Some(s);
                    }
                }
                _ => {}
            }
        }
        let (tlas_sgpr_lo, tlas_sgpr_hi) = match (tlas_lo, tlas_hi) {
            (Some(lo), Some(hi)) => (lo, hi),
            (None, Some(hi)) if hi > 0 => (hi - 1, hi),
            (Some(lo), None) => (lo, lo + 1),
            _ => continue,
        };

        // 2. Extract 8-bit `cull_mask` from the first ~14 instructions of `inst_blk`.
        let mut cull_mask: Option<u32> = None;
        for (idx, (_, d)) in inst_blk.iter().take(16).enumerate() {
            match d.op {
                Inst::Vop2 { op: VectorAlu2Op::AndB32, src0, .. } => {
                    if let Some(imm) = operand_imm_u32(src0)
                        && (imm & 0x00FF_FFFF) == 0
                        && imm != 0
                    {
                        cull_mask = Some(imm >> 24);
                        break;
                    }
                }
                Inst::Vop2 { op: VectorAlu2Op::LshrrevB32, vdst, src0, .. } => {
                    if let Some(sh) = operand_imm_u32(src0)
                        && (24..=31).contains(&sh)
                    {
                        // Confirm the shifted bit is masked to a single bit (`AndB32` with `1` or
                        // a `0/1` `CndmaskB32` result) within the next 4 instructions.
                        let single_bit_and = inst_blk[idx + 1..].iter().take(4).any(|(_, nd)| {
                            matches!(
                                nd.op,
                                Inst::Vop2 { op: VectorAlu2Op::AndB32, vsrc1, .. } if vsrc1 == vdst
                            ) || matches!(
                                nd.op,
                                Inst::Vop2 { op: VectorAlu2Op::AndB32, src0: ns0, .. } if operand_vgpr(ns0) == Some(vdst)
                            )
                        });
                        if single_bit_and {
                            cull_mask = Some(1u32 << (sh - 24));
                            break;
                        }
                    }
                }
                Inst::Vopc { cmp: CmpOp::Lt, src0, .. }
                    if operand_imm_u32(src0) == Some(0x00FF_FFFF) =>
                {
                    cull_mask = Some(0xFF);
                    break;
                }
                _ => {}
            }
        }
        let Some(cull_mask) = cull_mask else { continue };

        // 3. Extract `ray_flags` from `inst_blk` + `tri_blk`.
        let has_xor1 = inst_blk.iter().any(|(_, d)| {
            matches!(d.op, Inst::Vop2 { op: VectorAlu2Op::XorB32, src0, .. } if operand_imm_u32(src0) == Some(1))
        });
        let has_sub0_negate = inst_blk.iter().any(|(_, d)| {
            matches!(d.op, Inst::Vop2 { op: VectorAlu2Op::SubNcU32, src0, .. } if operand_imm_u32(src0) == Some(0))
        });
        let has_no_opaque = inst_blk.iter().any(|(_, d)| {
            matches!(
                d.op,
                Inst::Vop3 { op: VectorAlu3Op::BfiB32, src0, src1, .. }
                if operand_imm_u32(src0) == Some(60) && operand_imm_u32(src1) == Some(32)
            )
        });
        let has_opq_test = tri_blk.iter().any(|(_, d)| {
            matches!(
                d.op,
                Inst::Vop3 { op: VectorAlu3Op::AndOrB32, src0, .. }
                if operand_imm_u32(src0) == Some(1)
            )
        });
        let has_terminate = tri_blk.iter().any(|(_, d)| {
            decode_cndmask(&d.op).is_some_and(|(_, s0, s1, _)| {
                operand_imm_u32(s0) == Some(0) && operand_imm_u32(s1) == Some(3)
            })
        });

        let mut ray_flags = 0u32;
        if !has_opq_test {
            ray_flags |= RF_OPAQUE;
        } else if has_no_opaque {
            ray_flags |= RF_NO_OPAQUE;
        }
        if has_terminate {
            ray_flags |= RF_TERMINATE_ON_FIRST_HIT;
        }
        if has_xor1 {
            ray_flags |= if has_sub0_negate {
                RF_CULL_FRONT_FACING_TRIANGLES
            } else {
                RF_CULL_BACK_FACING_TRIANGLES
            };
        }

        let v_tmax = regs[2];
        let v_ox = regs[3];
        let v_oy = regs[4];
        let v_oz = regs[5];
        let v_dx = regs[6];
        let v_dy = regs[7];
        let v_dz = regs[8];

        // 4. Classify triangle block into `PureOpaque`, `InlineBackface`, or `BranchedCallback`.
        let kind = if !has_opq_test {
            // PureOpaque: find `CndmaskB32 vdst=v_tmax` and the non-zero hit-flag CndmaskB32.
            let mut outputs = CommittedOutputs { v_t: Some(v_tmax), ..Default::default() };
            // The commit Cndmasks appear right after `Vopc Ge F32 src1=v_tmax`.
            if let Some(ge_pos) = tri_blk.iter().position(|(_, d)| {
                matches!(d.op, Inst::Vopc { cmp: CmpOp::Ge, is_float: true, src1, .. } if operand_vgpr(src1) == Some(v_tmax))
            }) {
                for (_, d) in &tri_blk[ge_pos + 1..] {
                    if let Some((vdst, s0, s1, _)) = decode_cndmask(&d.op) {
                        if vdst == v_tmax || (operand_imm_u32(s0) == Some(0) && operand_imm_u32(s1) == Some(3)) {
                            continue;
                        }
                        // Remaining Cndmask updates the hit-indicator VGPR (e.g. `v12 = cndmask(v7, v12)`).
                        if operand_vgpr(s1) == Some(vdst) || operand_vgpr(s0) == Some(vdst) {
                            outputs.v_tri = Some(vdst);
                        }
                    }
                }
            }
            LoopKind::PureOpaque { outputs }
        } else if let Some(cb_cmp_pos) = tri_blk.iter().position(|(_, d)| {
            matches!(
                d.op,
                Inst::Vcmp { op, dst: ScalarDst::ExecLo, src0, .. }
                if op.cmpx && op.pred == VcmpPred::Lg && op.ty == VcmpType::I32 && operand_imm_u32(src0) == Some(1)
            )
        }) {
            // BranchedCallback: `cb_cmp_pos` is `Vcmp Lg ExecLo, 1, v_opq`, next inst is `Branch ExecZ -> opq_pc`.
            let Some((br_bb, br_d)) = tri_blk.get(cb_cmp_pos + 1) else { continue };
            if !matches!(br_d.op, Inst::Branch { cond: BranchCond::ExecZ, .. }) {
                continue;
            }
            let Some(opq_bb) = ir.blocks[*br_bb as usize].branch_target else { continue };
            let opq_pc = ir.blocks[opq_bb as usize].start_pc;
            let Some(&(cb_start_bb, cb_start_d)) = tri_blk.get(cb_cmp_pos + 2) else { continue };
            let cb_start_pc = cb_start_d.pc_bytes;
            if cb_start_pc >= opq_pc {
                continue;
            }

            // Extract pre-callback candidate registers from `tri_blk[..cb_cmp_pos]` and callback header:
            // - `v_t_cand`: `src0` of `Vopc Ge F32 src1=v_tmax`
            let v_t_cand = tri_blk[..cb_cmp_pos].iter().find_map(|(_, d)| {
                if let Inst::Vopc { cmp: CmpOp::Ge, is_float: true, src0, src1, .. } = d.op
                    && operand_vgpr(src1) == Some(v_tmax)
                {
                    operand_vgpr(src0)
                } else {
                    None
                }
            });
            // - `v_u_cand`, `v_v_cand`: the two `Vop2.MulF32` right after `BfeU32 src1=4 src2=2`
            let bfe4_pos = tri_blk[..cb_cmp_pos].iter().position(|(_, d)| {
                matches!(
                    d.op,
                    Inst::Vop3 { op: VectorAlu3Op::BfeU32, src1, src2, .. }
                    if operand_imm_u32(src1) == Some(4) && operand_imm_u32(src2) == Some(2)
                )
            });
            let mut uv_cands = Vec::new();
            if let Some(p) = bfe4_pos {
                for (_, d) in &tri_blk[p + 1..cb_cmp_pos] {
                    if let Inst::Vop2 { op: VectorAlu2Op::MulF32, vdst, .. } = d.op {
                        uv_cands.push(vdst);
                        if uv_cands.len() == 2 {
                            break;
                        }
                    }
                }
            }
            let v_u_cand = uv_cands.first().copied();
            let v_v_cand = uv_cands.get(1).copied();
            // - `v_hitkind_cand`: last `Vop2.XorB32` before `cb_cmp_pos`
            let v_hitkind_cand = tri_blk[..cb_cmp_pos].iter().rev().find_map(|(_, d)| {
                if let Inst::Vop2 { op: VectorAlu2Op::XorB32, vdst, .. } = d.op {
                    Some(vdst)
                } else {
                    None
                }
            });
            // - `v_inst_cand`, `v_tri_cand`: from callback's opening `LshrrevB32 src0=3` and `MinU32`
            let cb_slice: Vec<(u32, &DecodedInst)> = tri_blk[cb_cmp_pos + 2..]
                .iter()
                .copied()
                .take_while(|(_, d)| d.pc_bytes < opq_pc)
                .collect();
            let v_inst_cand = cb_slice.iter().take(6).find_map(|(_, d)| {
                if let Inst::Vop2 { op: VectorAlu2Op::LshrrevB32, src0, vsrc1, .. } = d.op
                    && operand_imm_u32(src0) == Some(3)
                {
                    Some(vsrc1)
                } else {
                    None
                }
            });
            let v_tri_cand = cb_slice.iter().take(16).find_map(|(_, d)| {
                if let Inst::Vop2 { op: VectorAlu2Op::MinU32, src0, vsrc1, .. } = d.op
                    && operand_vgpr(src0) == v_inst_cand
                {
                    Some(vsrc1)
                } else {
                    None
                }
            });

            // Collect trailing `CndmaskB32` commit instructions right before `opq_pc`.
            let mut commit_cnds: Vec<(u32, u8, Operand, Operand, ScalarDst)> = Vec::new();
            for &(_, d) in cb_slice.iter().rev() {
                if let Some((vdst, s0, s1, cond)) = decode_cndmask(&d.op) {
                    commit_cnds.push((d.pc_bytes, vdst, s0, s1, cond));
                } else {
                    break;
                }
            }
            commit_cnds.reverse();
            if commit_cnds.is_empty() {
                continue;
            }
            let commit_start_pc = commit_cnds[0].0;
            let mut accept_mask = commit_cnds[0].4;
            let mut accept_when_one = true;
            let mut outputs = CommittedOutputs::default();
            for &(_, vdst, s0, s1, cond) in &commit_cnds {
                // Determine which operand is the candidate and which is the old committed value.
                let cand_v = if operand_vgpr(s0) == Some(vdst) {
                    accept_mask = cond;
                    accept_when_one = true;
                    operand_vgpr(s1)
                } else if operand_vgpr(s1) == Some(vdst) {
                    accept_mask = cond;
                    accept_when_one = false;
                    operand_vgpr(s0)
                } else {
                    None
                };
                let Some(cv) = cand_v else { continue };
                if Some(cv) == v_t_cand {
                    outputs.v_t = Some(vdst);
                } else if Some(cv) == v_hitkind_cand {
                    outputs.v_hitkind = Some(vdst);
                } else if Some(cv) == v_tri_cand {
                    outputs.v_tri = Some(vdst);
                } else if Some(cv) == v_inst_cand {
                    outputs.v_inst = Some(vdst);
                } else if Some(cv) == v_u_cand {
                    outputs.v_u = Some(vdst);
                } else if Some(cv) == v_v_cand {
                    outputs.v_v = Some(vdst);
                }
            }
            if outputs.v_t.is_none() {
                outputs.v_t = Some(v_tmax);
            }

            // Clone callback blocks `[cb_start_bb .. opq_bb)`, truncating the final block before `commit_start_pc`.
            let mut cb_blocks = Vec::new();
            for bid in cb_start_bb..opq_bb {
                let bb = &ir.blocks[bid as usize];
                if bb.start_pc >= commit_start_pc {
                    continue;
                }
                let contains_commit = bb.insts.iter().any(|d| d.pc_bytes >= commit_start_pc);
                let remap_target = |t: Option<u32>| -> Option<u32> {
                    t.map(|tb| {
                        let tpc = ir.blocks[tb as usize].start_pc;
                        if tpc >= commit_start_pc || tb >= opq_bb {
                            CB_DONE_BLOCK
                        } else {
                            tb
                        }
                    })
                };
                if contains_commit {
                    let sliced: Vec<DecodedInst> = bb
                        .insts
                        .iter()
                        .take_while(|d| d.pc_bytes < commit_start_pc)
                        .cloned()
                        .collect();
                    cb_blocks.push(CallbackBlock {
                        orig_id: bid,
                        insts: sliced,
                        fallthrough: Some(CB_DONE_BLOCK),
                        branch_target: None,
                    });
                } else {
                    cb_blocks.push(CallbackBlock {
                        orig_id: bid,
                        insts: bb.insts.clone(),
                        fallthrough: remap_target(bb.fallthrough),
                        branch_target: remap_target(bb.branch_target),
                    });
                }
            }
            if cb_blocks.is_empty() {
                continue;
            }
            LoopKind::BranchedCallback {
                cb_entry_block: cb_start_bb,
                cb_blocks,
                inputs: CandidateInputs {
                    v_t: v_t_cand,
                    v_hitkind: v_hitkind_cand,
                    v_tri: v_tri_cand,
                    v_inst: v_inst_cand,
                    v_u: v_u_cand,
                    v_v: v_v_cand,
                },
                outputs,
                accept_mask,
                accept_when_one,
                s_inst_ptr: None,
                s_inst_off_lo: None,
                waterfall_by_inst: false,
            }
        } else {
            // InlineBackface (`sig=5db7d5b3`: fdf L4-5, efd1 L8, dfb2 L8, 7d5f L7).
            // Verify `Vop2.MinF32` + `Vopc Eq src0=0xfe` + 3 trailing `CndmaskB32`s.
            let Some((min_dst, min_src)) = tri_blk.iter().find_map(|(_, d)| {
                if let Inst::Vop2 { op: VectorAlu2Op::MinF32, vdst, src0, .. } = d.op {
                    operand_vgpr(src0).map(|s| (vdst, s))
                } else {
                    None
                }
            }) else {
                continue;
            };
            let has_fe_cmp = tri_blk.iter().any(|(_, d)| {
                matches!(d.op, Inst::Vopc { cmp: CmpOp::Eq, src0, .. } if operand_imm_u32(src0) == Some(0xFE))
            });
            if !has_fe_cmp {
                continue;
            }
            let mut outputs = CommittedOutputs { v_t: Some(v_tmax), ..Default::default() };
            let mut cnds = Vec::new();
            for (_, d) in &tri_blk[..] {
                if let Some((vdst, s0, s1, _)) = decode_cndmask(&d.op) {
                    cnds.push((vdst, s0, s1));
                }
            }
            // The last 3 CndmaskB32s update `(v_tmax, v_tri_out, v_min_front_t)` in any order.
            for &(vdst, _s0, s1) in cnds.iter().rev().take(3) {
                if vdst == v_tmax {
                    continue;
                }
                if vdst == min_src && operand_vgpr(s1) == Some(min_dst) {
                    continue;
                }
                if operand_vgpr(s1) == Some(vdst) {
                    outputs.v_tri = Some(vdst);
                }
            }
            LoopKind::InlineBackface {
                v_min_front_t: min_src,
                outputs,
            }
        };

        let mut dead_blocks = Vec::new();
        for b in loop_head_bb..=back_bb {
            claimed_blocks.insert(b);
            if b != entry_bb {
                dead_blocks.push(b);
            }
        }
        let _ = loop_head_pc;
        out.push(LiftedBvh64Loop {
            entry_block: entry_bb,
            exit_block: exit_bb,
            dead_blocks,
            tlas_sgpr_lo,
            tlas_sgpr_hi,
            tlas_is_shr8: false,
            v_tmax,
            v_tmin: None,
            ray_origin: [RaySource::Vgpr(v_ox), RaySource::Vgpr(v_oy), RaySource::Vgpr(v_oz)],
            ray_dir: [RaySource::Vgpr(v_dx), RaySource::Vgpr(v_dy), RaySource::Vgpr(v_dz)],
            ray_flags,
            cull_mask,
            kind,
        });
    }
    out
}

/// Analyze both `Bvh64IntersectRay` and two-level `BvhIntersectRay` (32-bit) traversal loops.
pub(super) fn analyze_bvh_loops(ir: &IrModule) -> Vec<LiftedBvh64Loop> {
    if !crate::hw_rt_lift_enabled() {
        return Vec::new();
    }
    let mut out = analyze_bvh64_loops(ir);
    let mut claimed: HashSet<u32> = HashSet::new();
    for lp in &out {
        claimed.insert(lp.entry_block);
        for &db in &lp.dead_blocks {
            claimed.insert(db);
        }
    }
    for lp in analyze_bvh32_loops(ir) {
        if !claimed.contains(&lp.entry_block) && lp.dead_blocks.iter().all(|b| !claimed.contains(b)) {
            claimed.insert(lp.entry_block);
            for &db in &lp.dead_blocks {
                claimed.insert(db);
            }
            out.push(lp);
        }
    }
    out
}

/// Scan `ir` for two-level `MimgOp::BvhIntersectRay` (32-bit) wave-coherent TLAS + per-lane BLAS
/// traversal loops matching the DXC/RDNA 2 inline-RayQuery template.
fn analyze_bvh32_loops(ir: &IrModule) -> Vec<LiftedBvh64Loop> {
    let mut flat: Vec<(u32, &DecodedInst)> = Vec::new();
    let mut pc_to_bb: HashMap<u32, u32> = HashMap::new();
    for bb in &ir.blocks {
        pc_to_bb.insert(bb.start_pc, bb.id);
        for d in &bb.insts {
            flat.push((bb.id, d));
        }
    }
    let bvh32_sites: Vec<usize> = flat
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, d))| {
            matches!(&d.op, Inst::Mimg(m) if m.op == MimgOp::BvhIntersectRay).then_some(idx)
        })
        .collect();
    if bvh32_sites.len() < 2 {
        return Vec::new();
    }

    // Collect backward `Branch { cond: Scc0 }` (outer TLAS loop) and `Branch { cond: Scc1 }` (inner BLAS loop).
    let mut scc0_back: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut scc1_back: Vec<(u32, u32, u32, u32)> = Vec::new();
    for bb in &ir.blocks {
        if let (Some(last), Some(target_bb)) = (bb.insts.last(), bb.branch_target) {
            let target_pc = ir.blocks[target_bb as usize].start_pc;
            if target_pc < last.pc_bytes {
                match last.op {
                    Inst::Branch { cond: BranchCond::Scc0, .. } => {
                        scc0_back.push((target_pc, last.pc_bytes, target_bb, bb.id));
                    }
                    Inst::Branch { cond: BranchCond::Scc1, .. } => {
                        scc1_back.push((target_pc, last.pc_bytes, target_bb, bb.id));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut out = Vec::new();
    let mut claimed_blocks: HashSet<u32> = HashSet::new();
    let mut site_pos = 0usize;

    while site_pos + 1 < bvh32_sites.len() {
        let outer_idx = bvh32_sites[site_pos];
        let inner_idx = bvh32_sites[site_pos + 1];
        let outer_pc = flat[outer_idx].1.pc_bytes;
        let inner_pc = flat[inner_idx].1.pc_bytes;

        // Find the innermost `outer_head_bb` targeted by `Branch { Scc0 }` back-edges enclosing BOTH
        // `outer_pc` and `inner_pc`.
        let Some(outer_head_bb) = scc0_back
            .iter()
            .filter(|&&(t_pc, b_pc, _, _)| t_pc <= outer_pc && inner_pc <= b_pc)
            .max_by_key(|&&(t_pc, _, _, _)| t_pc)
            .map(|&(_, _, t_bb, _)| t_bb)
        else {
            site_pos += 1;
            continue;
        };
        let outer_head_pc = ir.blocks[outer_head_bb as usize].start_pc;

        // Find the LAST `Branch { Scc0 }` back-edge jumping to `outer_head_bb`.
        let Some((outer_back_pc, outer_back_bb)) = scc0_back
            .iter()
            .filter(|&&(_, _, t_bb, _)| t_bb == outer_head_bb)
            .map(|&(_, b_pc, _, b_bb)| (b_pc, b_bb))
            .max_by_key(|&(_, b_bb)| b_bb)
        else {
            site_pos += 1;
            continue;
        };

        // Ensure no 3rd Bvh32 site lies inside this outer loop.
        if site_pos + 2 < bvh32_sites.len() && flat[bvh32_sites[site_pos + 2]].1.pc_bytes <= outer_back_pc {
            site_pos += 1;
            continue;
        }

        // Determine `exit_bb` and the exact end of dead loop blocks (preserving any empty-TLAS `skip_target`
        // block that sits between `last_back_ft`'s `Branch Always -> exit_bb` and `exit_bb`).
        let Some(last_back_ft) = ir.blocks[outer_back_bb as usize].fallthrough else {
            site_pos += 1;
            continue;
        };
        let (exit_bb, last_dead_bb) = if let Some(last_inst) = ir.blocks[last_back_ft as usize].insts.last()
            && matches!(last_inst.op, Inst::Branch { cond: BranchCond::Always, .. })
            && let Some(target_bb) = ir.blocks[last_back_ft as usize].branch_target
        {
            (target_bb, last_back_ft)
        } else {
            (last_back_ft, outer_back_bb)
        };
        if (outer_head_bb..=last_dead_bb).any(|b| claimed_blocks.contains(&b)) {
            site_pos += 1;
            continue;
        }

        // Inner BLAS loop back-edge (`Branch { Scc1 }`) enclosing `inner_pc` inside the outer loop.
        let Some(&(_inner_head_pc, inner_back_pc, _inner_head_bb, _inner_back_bb)) = scc1_back
            .iter()
            .filter(|&&(t_pc, b_pc, _, _)| t_pc > outer_pc && t_pc <= inner_pc && inner_pc <= b_pc && b_pc <= outer_back_pc)
            .min_by_key(|&&(t_pc, b_pc, _, _)| b_pc - t_pc)
        else {
            site_pos += 1;
            continue;
        };

        let Inst::Mimg(outer_m) = &flat[outer_idx].1.op else {
            site_pos += 1;
            continue;
        };
        let outer_regs = outer_m.address_registers();
        if outer_regs.len() < 8 {
            site_pos += 1;
            continue;
        }
        let v_tmax = outer_regs[1];

        // Slice instructions from `outer_head_pc` up to `outer_idx` to resolve `tlas_shr8`, `s_inst_ptr`,
        // and any wave-uniform SGPR moves into ray origin/dir VGPRs.
        let head_flat_idx = flat.partition_point(|(_, d)| d.pc_bytes < outer_head_pc);
        let pre_outer = &flat[head_flat_idx..outer_idx];

        let Some(tlas_sgpr_lo) = pre_outer.iter().rev().find_map(|(_, d)| {
            if let Inst::Sop1 {
                op: ScalarAlu1Op::MovB32,
                sdst: ScalarDst::Sgpr(dst),
                src0: Operand::Sgpr(s),
            } = d.op
                && dst == outer_m.srsrc
            {
                Some(s)
            } else {
                None
            }
        }) else {
            site_pos += 1;
            continue;
        };
        let s_inst_ptr = pre_outer.iter().rev().find_map(|(_, d)| {
            if let Inst::Vop1 {
                op: VectorAlu1Op::MovB32,
                vdst,
                src0: Operand::Sgpr(s),
            } = d.op
                && vdst == outer_regs[0]
            {
                Some(s)
            } else {
                None
            }
        });

        let resolve_ray_src = |vreg: u8| -> RaySource {
            for (_, d) in pre_outer.iter().rev() {
                if let Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst, src0 } = d.op
                    && vdst == vreg
                {
                    if let Some(s) = operand_sgpr(src0) {
                        return RaySource::Sgpr(s);
                    }
                    if let Some(v) = operand_vgpr(src0) {
                        return RaySource::Vgpr(v);
                    }
                }
            }
            RaySource::Vgpr(vreg)
        };
        let ray_origin = [
            resolve_ray_src(outer_regs[2]),
            resolve_ray_src(outer_regs[3]),
            resolve_ray_src(outer_regs[4]),
        ];
        let ray_dir = [
            resolve_ray_src(outer_regs[5]),
            resolve_ray_src(outer_regs[6]),
            resolve_ray_src(outer_regs[7]),
        ];

        // Between `outer_idx` and `inner_idx`: extract `s_inst_off_lo`, `cull_mask`, and facing cull flag.
        let mid = &flat[(outer_idx + 1)..inner_idx];

        // Find `s_inst_off_lo` = `(s_inst_ptr >> 3) << 6` (64-bit SGPR pair used by Bvh32 callbacks).
        let s_inst_off_lo = s_inst_ptr.and_then(|sip| {
            let mut tmp_s: Option<u8> = None;
            for (_, d) in mid.iter().take(24) {
                if let Inst::Sop2 {
                    op: ScalarAlu2Op::LshrB32,
                    sdst: ScalarDst::Sgpr(dst),
                    src0: Operand::Sgpr(s0),
                    src1,
                } = d.op
                    && s0 == sip
                    && operand_imm_u32(src1) == Some(3)
                {
                    tmp_s = Some(dst);
                } else if let Some(ts) = tmp_s
                    && let Inst::Sop2 {
                        op: ScalarAlu2Op::LshlB64,
                        sdst: ScalarDst::Sgpr(dst),
                        src0: Operand::Sgpr(s0),
                        src1,
                    } = d.op
                    && s0 == ts
                    && operand_imm_u32(src1) == Some(6)
                {
                    return Some(dst);
                }
            }
            None
        });

        // Locate the instance-mask check block right after `Branch { VccNz }` following `WritelaneB32 #14`.
        let inst_mask_start = mid
            .iter()
            .position(|(_, d)| matches!(d.op, Inst::Branch { cond: BranchCond::VccNz, .. }))
            .and_then(|_| {
                // Find the `WritelaneB32 #14` immediately preceding the instance-check `Branch VccNz`.
                mid.windows(2).position(|w| {
                    matches!(
                        w[0].1.op,
                        Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, src1, .. }
                        if operand_imm_u32(src1) == Some(14)
                    ) && matches!(w[1].1.op, Inst::Branch { cond: BranchCond::VccNz, .. })
                })
            })
            .map(|p| p + 2);
        let Some(im_start) = inst_mask_start else {
            site_pos += 1;
            continue;
        };
        let im_end = mid[im_start..]
            .iter()
            .position(|(_, d)| matches!(d.op, Inst::Branch { cond: BranchCond::Scc1, .. }))
            .map(|rel| im_start + rel)
            .unwrap_or((im_start + 14).min(mid.len()));
        let im_slice = &mid[im_start..im_end];

        let mut cull_mask: Option<u32> = None;
        for (k, (_, d)) in im_slice.iter().enumerate() {
            match d.op {
                Inst::Sop2 { op: ScalarAlu2Op::AndB32, src0, src1, .. } => {
                    let imm = operand_imm_u32(src0).or_else(|| operand_imm_u32(src1));
                    if let Some(m) = imm
                        && (m & 0xFF00_0000) != 0
                        && (m & 0x00FF_FFFF) == 0
                    {
                        cull_mask = Some(m >> 24);
                        break;
                    }
                }
                Inst::Sop2 {
                    op: ScalarAlu2Op::LshrB32,
                    sdst: ScalarDst::Sgpr(dst),
                    src1,
                    ..
                } => {
                    if let Some(sh) = operand_imm_u32(src1)
                        && (24..=31).contains(&sh)
                    {
                        let has_and1 = im_slice[k + 1..im_slice.len().min(k + 4)].iter().any(|(_, nd)| {
                            matches!(
                                nd.op,
                                Inst::Sop2 { op: ScalarAlu2Op::AndB32, src0: a0, src1: a1, .. }
                                if (operand_sgpr(a0) == Some(dst) && operand_imm_u32(a1) == Some(1))
                                    || (operand_sgpr(a1) == Some(dst) && operand_imm_u32(a0) == Some(1))
                            )
                        });
                        if has_and1 {
                            cull_mask = Some(1u32 << (sh - 24));
                            break;
                        }
                    }
                }
                Inst::Sop1 {
                    op: ScalarAlu1Op::BrevB32,
                    sdst: ScalarDst::Sgpr(dst),
                    src0,
                } if operand_imm_u32(src0) == Some((-4i32) as u32) => {
                    let lt_rel = im_slice[k + 1..im_slice.len().min(k + 4)].iter().position(|(_, nd)| {
                        matches!(
                            nd.op,
                            Inst::Sopc { cmp: CmpOp::Lt, signed: false, src0, .. }
                            if operand_sgpr(src0) == Some(dst)
                        )
                    });
                    if let Some(rel) = lt_rel {
                        let csel_ok = im_slice.get(k + 1 + rel + 1).is_some_and(|(_, cd)| {
                            matches!(
                                cd.op,
                                Inst::Sop2 { op: ScalarAlu2Op::CselectB32, src0: Operand::ExecLo, src1, .. }
                                if operand_imm_u32(src1) == Some(0)
                            )
                        });
                        if csel_ok {
                            cull_mask = Some(0xC0);
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        let Some(cull_mask) = cull_mask else {
            site_pos += 1;
            continue;
        };

        // Facing cull factor from `Vop2 { MulI32I24, v_cull, #k, v_cull }` immediately following
        // the `Vop3Vop2 { MulI32I24, v_cull, .. }` instance-flag calculation in `mid`.
        let mut ray_flags = 0u32;
        let mid_tail = &mid[mid.len().saturating_sub(60)..];
        if let Some(k_cull) = mid_tail.iter().enumerate().rev().find_map(|(i, (_, d))| {
            if let Inst::Vop2 {
                op: VectorAlu2Op::MulI32I24,
                vdst,
                src0,
                vsrc1,
            } = d.op
                && vdst == vsrc1
                && mid_tail[i.saturating_sub(6)..i].iter().any(|(_, pd)| {
                    matches!(
                        pd.op,
                        Inst::Vop3Vop2 { op: VectorAlu2Op::MulI32I24, vdst: pvd, .. } if pvd == vdst
                    )
                })
            {
                operand_imm_u32(src0)
            } else {
                None
            }
        }) {
            if k_cull == 1 {
                ray_flags |= RF_CULL_BACK_FACING_TRIANGLES;
            } else if k_cull == (-1i32) as u32 {
                ray_flags |= RF_CULL_FRONT_FACING_TRIANGLES;
            }
        }

        // Analyze triangle-hit block after `inner_idx` up to `inner_back_pc`.
        let inner_end_flat = flat.partition_point(|(_, d)| d.pc_bytes <= inner_back_pc);
        let after_inner = &flat[(inner_idx + 1)..inner_end_flat];

        // Find `RcpF32` -> `MulF32/MulLegacyF32` computing `v_t_cand`, followed by `tmin` and `tmax` compares.
        let Some(rcp_pos) = after_inner.iter().position(|(_, d)| {
            matches!(d.op, Inst::Vop1 { op: VectorAlu1Op::RcpF32, .. })
        }) else {
            site_pos += 1;
            continue;
        };
        let rcp_vdst = match after_inner[rcp_pos].1.op {
            Inst::Vop1 { vdst, .. } => vdst,
            _ => unreachable!(),
        };
        let Some((mul_rel, v_t_cand)) = after_inner[rcp_pos + 1..after_inner.len().min(rcp_pos + 12)]
            .iter()
            .enumerate()
            .find_map(|(i, (_, d))| match d.op {
                Inst::Vop2 {
                    op: VectorAlu2Op::MulF32 | VectorAlu2Op::MulLegacyF32,
                    vdst,
                    src0,
                    vsrc1,
                } if operand_vgpr(src0) == Some(rcp_vdst) || vsrc1 == rcp_vdst => Some((i, vdst)),
                _ => None,
            })
        else {
            site_pos += 1;
            continue;
        };
        let t_check_start = rcp_pos + 1 + mul_rel + 1;
        let t_check_slice = &after_inner[t_check_start..after_inner.len().min(t_check_start + 16)];

        let mut v_tmin: Option<u8> = None;
        let mut saw_tmin = false;
        let mut tmax_cmp_rel: Option<usize> = None;
        for (i, (_, d)) in t_check_slice.iter().enumerate() {
            if let Inst::Vopc { cmp, is_float: true, src0, src1, .. } = d.op {
                if cmp == CmpOp::Le && operand_imm_u32(src0) == Some(0) && operand_vgpr(src1) == Some(v_t_cand) {
                    saw_tmin = true;
                    v_tmin = None;
                } else if cmp == CmpOp::Ge && operand_vgpr(src0) == Some(v_t_cand) {
                    if let Some(vt) = operand_vgpr(src1) {
                        saw_tmin = true;
                        v_tmin = Some(vt);
                    }
                } else if cmp == CmpOp::Lt && operand_vgpr(src0) == Some(v_t_cand) && operand_vgpr(src1) == Some(v_tmax) {
                    tmax_cmp_rel = Some(i);
                }
            }
        }
        let Some(tmax_rel) = tmax_cmp_rel else {
            site_pos += 1;
            continue;
        };
        if !saw_tmin {
            site_pos += 1;
            continue;
        }
        let after_tmax = &after_inner[(t_check_start + tmax_rel + 1)..];

        // Check whether a pre-hit `BfeU32 #4, #2` opaque gate precedes `RcpF32` (`CULL_NON_OPAQUE`,
        // e.g. `3c3315fa` P1 and `3e8b0691` P1).
        let pre_rcp_slice = &after_inner[rcp_pos.saturating_sub(24)..rcp_pos];
        let pre_hit_cull_non_opaque = pre_rcp_slice.iter().any(|(_, d)| {
            matches!(
                d.op,
                Inst::Vop3 { op: VectorAlu3Op::BfeU32, src1, src2, .. }
                if operand_imm_u32(src1) == Some(4) && operand_imm_u32(src2) == Some(2)
            )
        });

        // Check whether a post-hit `BfeU32 #4, #2` + `Vcmp Lg ExecLo, #1` + `Branch ExecZ -> skip_cb_bb`
        // opens a non-opaque candidate callback (e.g. `116fd375`, `3031904c`, `3c3315fa` P2-5, `3e8b0691` P2-3).
        let post_cb_gate = after_tmax.iter().take(24).position(|(_, d)| {
            matches!(
                d.op,
                Inst::Vop3 { op: VectorAlu3Op::BfeU32, src1, src2, .. }
                if operand_imm_u32(src1) == Some(4) && operand_imm_u32(src2) == Some(2)
            )
        });

        let kind = if let Some(cb_gate_rel) = post_cb_gate {
            // BranchedCallback: find `Branch { ExecZ } -> skip_cb_bb` right after `Vcmp Lg #1`.
            let Some((br_rel, br_bb)) = after_tmax[cb_gate_rel..after_tmax.len().min(cb_gate_rel + 12)]
                .iter()
                .enumerate()
                .find_map(|(i, (bb_id, d))| {
                    matches!(d.op, Inst::Branch { cond: BranchCond::ExecZ, .. }).then_some((cb_gate_rel + i, *bb_id))
                })
            else {
                site_pos += 1;
                continue;
            };
            let Some(cb_start_bb) = ir.blocks[br_bb as usize].fallthrough else {
                site_pos += 1;
                continue;
            };
            let Some(skip_cb_bb) = ir.blocks[br_bb as usize].branch_target else {
                site_pos += 1;
                continue;
            };
            if skip_cb_bb <= cb_start_bb {
                site_pos += 1;
                continue;
            }
            let skip_cb_pc = ir.blocks[skip_cb_bb as usize].start_pc;
            let cb_slice_start = t_check_start + tmax_rel + 1 + br_rel + 1;
            let cb_slice_end = after_inner.partition_point(|(_, d)| d.pc_bytes < skip_cb_pc);
            if cb_slice_end <= cb_slice_start {
                site_pos += 1;
                continue;
            }
            let cb_flat = &after_inner[cb_slice_start..cb_slice_end];

            // Find the commit `CndmaskB32 v_status, #3, #0, acc_dst` at the tail of the callback.
            let Some((status_rel, acc_dst)) = cb_flat.iter().enumerate().rev().take(8).find_map(|(i, (_, d))| {
                let (_, s0, s1, cond) = decode_cndmask(&d.op)?;
                if operand_imm_u32(s0) == Some(3) && operand_imm_u32(s1) == Some(0) {
                    Some((i, cond))
                } else {
                    None
                }
            }) else {
                site_pos += 1;
                continue;
            };
            ray_flags |= RF_TERMINATE_ON_FIRST_HIT;

            let commit_start_pc = cb_flat[status_rel].1.pc_bytes;
            let mut outputs = CommittedOutputs { v_t: Some(v_tmax), ..Default::default() };
            let mut inputs = CandidateInputs { v_t: Some(v_t_cand), ..Default::default() };

            // Decode the 2–3 trailing `CndmaskB32`s after `status_rel`:
            // - `CndmaskB32 _, v_out_t, v_t_cand`
            // - `CndmaskB32 _, v_out_inst, s_inst_ptr` (optional)
            // - `CndmaskB32 _, v_out_tri, v_tri_cand`
            for (_, d) in &cb_flat[status_rel + 1..] {
                let Some((_, s0, s1, _)) = decode_cndmask(&d.op) else {
                    continue;
                };
                if operand_vgpr(s1) == Some(v_t_cand) {
                    if let Some(vt) = operand_vgpr(s0) {
                        outputs.v_t = Some(vt);
                    }
                } else if let Some(sip) = s_inst_ptr
                    && operand_sgpr(s1) == Some(sip)
                {
                    if let Some(vi) = operand_vgpr(s0) {
                        outputs.v_inst = Some(vi);
                    }
                } else if let (Some(v_out_tri), Some(v_tri_cand)) = (operand_vgpr(s0), operand_vgpr(s1)) {
                    outputs.v_tri = Some(v_out_tri);
                    inputs.v_tri = Some(v_tri_cand);
                }
            }
            if inputs.v_tri.is_none() || outputs.v_tri.is_none() {
                site_pos += 1;
                continue;
            }

            // Clone callback blocks `[cb_start_bb .. skip_cb_bb)`, truncating before `commit_start_pc`.
            let mut cb_blocks = Vec::new();
            for bid in cb_start_bb..skip_cb_bb {
                let bb = &ir.blocks[bid as usize];
                if bb.start_pc >= commit_start_pc {
                    continue;
                }
                let contains_commit = bb.insts.iter().any(|d| d.pc_bytes >= commit_start_pc);
                let remap_target = |t: Option<u32>| -> Option<u32> {
                    t.map(|tb| {
                        let tpc = ir.blocks[tb as usize].start_pc;
                        if tpc >= commit_start_pc || tb >= skip_cb_bb {
                            CB_DONE_BLOCK
                        } else {
                            tb
                        }
                    })
                };
                if contains_commit {
                    let sliced: Vec<DecodedInst> = bb
                        .insts
                        .iter()
                        .take_while(|d| d.pc_bytes < commit_start_pc)
                        .cloned()
                        .collect();
                    cb_blocks.push(CallbackBlock {
                        orig_id: bid,
                        insts: sliced,
                        fallthrough: Some(CB_DONE_BLOCK),
                        branch_target: None,
                    });
                } else {
                    cb_blocks.push(CallbackBlock {
                        orig_id: bid,
                        insts: bb.insts.clone(),
                        fallthrough: remap_target(bb.fallthrough),
                        branch_target: remap_target(bb.branch_target),
                    });
                }
            }
            if cb_blocks.is_empty() {
                site_pos += 1;
                continue;
            }
            LoopKind::BranchedCallback {
                cb_entry_block: cb_start_bb,
                cb_blocks,
                inputs,
                outputs,
                accept_mask: acc_dst,
                accept_when_one: true,
                s_inst_ptr,
                s_inst_off_lo,
                waterfall_by_inst: true,
            }
        } else {
            // PureOpaque (either `RF_CULL_NON_OPAQUE` when `pre_hit_cull_non_opaque` or `RF_OPAQUE` otherwise).
            ray_flags |= if pre_hit_cull_non_opaque {
                RF_CULL_NON_OPAQUE
            } else {
                RF_OPAQUE
            };
            let mut outputs = CommittedOutputs { v_t: Some(v_tmax), ..Default::default() };
            for (_, d) in after_tmax.iter().take(10) {
                if matches!(d.op, Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst: ScalarDst::ExecLo, .. }) {
                    break;
                }
                let Some((vdst, s0, s1, _)) = decode_cndmask(&d.op) else {
                    continue;
                };
                if operand_imm_u32(s0) == Some(3) && operand_imm_u32(s1) == Some(0) {
                    ray_flags |= RF_TERMINATE_ON_FIRST_HIT;
                } else if vdst == v_tmax && operand_vgpr(s1) == Some(v_t_cand) {
                    outputs.v_t = Some(v_tmax);
                } else if operand_vgpr(s0) == Some(vdst) && operand_vgpr(s1).is_some() {
                    outputs.v_tri = Some(vdst);
                }
            }
            LoopKind::PureOpaque { outputs }
        };

        let mut dead_blocks = Vec::new();
        for b in outer_head_bb..=last_dead_bb {
            claimed_blocks.insert(b);
            if b != outer_head_bb {
                dead_blocks.push(b);
            }
        }
        out.push(LiftedBvh64Loop {
            entry_block: outer_head_bb,
            exit_block: exit_bb,
            dead_blocks,
            tlas_sgpr_lo,
            tlas_sgpr_hi: 0,
            tlas_is_shr8: true,
            v_tmax,
            v_tmin,
            ray_origin,
            ray_dir,
            ray_flags,
            cull_mask,
            kind,
        });
        site_pos += 2;
    }
    out
}

/// Rewrite a cloned `IrModule` so each lifted `Bvh64` loop collapses to a single synthetic
/// `entry_block -> exit_block` edge and all replaced traversal blocks become dead/unreachable.
/// Preserves original block IDs so every branch target across the shader remains valid.
pub(super) fn rewrite_ir_for_lifted_loops(ir: &IrModule, loops: &[LiftedBvh64Loop]) -> IrModule {
    let mut out = ir.clone();
    for lp in loops {
        let eb = &mut out.blocks[lp.entry_block as usize];
        eb.insts.clear();
        eb.fallthrough = Some(lp.exit_block);
        eb.branch_target = None;
        for &db in &lp.dead_blocks {
            let b = &mut out.blocks[db as usize];
            b.insts.clear();
            b.fallthrough = None;
            b.branch_target = None;
        }
    }
    out
}

/// Emit `HwTlasTable` lookup + `OpRayQueryInitializeKHR` + `OpRayQueryProceedKHR` loop +
/// committed hit writeback for one [`LiftedBvh64Loop`], then set `var_pc_block = exit_block`.
impl SpvBuilder {
    pub(super) fn emit_lifted_bvh64_loop(&mut self, lp: &LiftedBvh64Loop) -> Result<(), EmitError> {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c0_64 = self.const_u64(0);
        let f0 = self.const_f32(0.0);

        // Save incoming EXEC mask; only active lanes run the ray query.
        let saved_exec = self.load_exec_u64();
        let lane_active = self.lane_bit(saved_exec);

        // 1. Lookup `tlas_va` in `HwTlasTable` (`arg1_va`, push-constant field 3).
        let tlas_va = if lp.tlas_is_shr8 {
            let shr8_lo = self.read_sgpr(lp.tlas_sgpr_lo);
            let shr8_64 = self.zext64(shr8_lo);
            let c8_64 = self.const_u64(8);
            self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, shr8_64, c8_64)
        } else {
            let tlas_lo = self.read_sgpr(lp.tlas_sgpr_lo);
            let tlas_hi = self.read_sgpr(lp.tlas_sgpr_hi);
            self.pack_u64(tlas_lo, tlas_hi)
        };
        let table_bda = self.load_pc_u64(3);

        let (tlas_slot, tlas_leaf_off, blas_meta_bda, tlas_ninst) =
            self.emit_hw_tlas_table_lookup(table_bda, tlas_va);

        // Validate lane & ray (`tmin`/`tmax` non-NaN, `tmax > max(tmin, 0.0)`).
        let tlas_ok0 = self.op2(OP_I_NOT_EQUAL, self.ty_bool, tlas_slot, c0);
        let tlas_ok1 = self.op2(OP_I_NOT_EQUAL, self.ty_bool, tlas_ninst, c0);
        let tlas_ok = self.op2(OP_LOGICAL_AND, self.ty_bool, tlas_ok0, tlas_ok1);

        // World-space origin & direction + NaN validation (Vulkan requires non-NaN ray origin/dir/tmin/tmax).
        let ox_u = self.read_ray_src(lp.ray_origin[0]);
        let oy_u = self.read_ray_src(lp.ray_origin[1]);
        let oz_u = self.read_ray_src(lp.ray_origin[2]);
        let ox = self.bitcast_f32(ox_u);
        let oy = self.bitcast_f32(oy_u);
        let oz = self.bitcast_f32(oz_u);
        let origin = self.id();
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v3f32, origin, ox, oy, oz]));

        let dx_u = self.read_ray_src(lp.ray_dir[0]);
        let dy_u = self.read_ray_src(lp.ray_dir[1]);
        let dz_u = self.read_ray_src(lp.ray_dir[2]);
        let dx = self.bitcast_f32(dx_u);
        let dy = self.bitcast_f32(dy_u);
        let dz = self.bitcast_f32(dz_u);
        let dir = self.id();
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v3f32, dir, dx, dy, dz]));

        let ox_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, ox, ox);
        let oy_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, oy, oy);
        let oz_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, oz, oz);
        let dx_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, dx, dx);
        let dy_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, dy, dy);
        let dz_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, dz, dz);
        let o_ok0 = self.op2(OP_LOGICAL_AND, self.ty_bool, ox_ok, oy_ok);
        let o_ok = self.op2(OP_LOGICAL_AND, self.ty_bool, o_ok0, oz_ok);
        let d_ok0 = self.op2(OP_LOGICAL_AND, self.ty_bool, dx_ok, dy_ok);
        let d_ok = self.op2(OP_LOGICAL_AND, self.ty_bool, d_ok0, dz_ok);
        let ray_not_nan = self.op2(OP_LOGICAL_AND, self.ty_bool, o_ok, d_ok);

        let tmax_u32 = self.read_vgpr(lp.v_tmax);
        let tmax_f32 = self.bitcast_f32(tmax_u32);
        let (tmin_f32, range_ok) = if let Some(vtmin) = lp.v_tmin {
            let tmin_u32 = self.read_vgpr(vtmin);
            let tmin_raw = self.bitcast_f32(tmin_u32);
            let tmin_not_nan = self.op2(OP_F_ORD_EQUAL, self.ty_bool, tmin_raw, tmin_raw);
            let tmin_neg = self.op2(OP_F_ORD_LESS_THAN, self.ty_bool, tmin_raw, f0);
            let tmin_clamped = self.select(self.ty_f32, tmin_neg, f0, tmin_raw);
            let gt_tmin = self.op2(OP_F_ORD_GREATER_THAN, self.ty_bool, tmax_f32, tmin_clamped);
            (tmin_clamped, self.op2(OP_LOGICAL_AND, self.ty_bool, tmin_not_nan, gt_tmin))
        } else {
            (f0, self.op2(OP_F_ORD_GREATER_THAN, self.ty_bool, tmax_f32, f0))
        };
        let lane_ok0 = self.op2(OP_LOGICAL_AND, self.ty_bool, lane_active, tlas_ok);
        let lane_ok1 = self.op2(OP_LOGICAL_AND, self.ty_bool, lane_ok0, range_ok);
        let lane_ok = self.op2(OP_LOGICAL_AND, self.ty_bool, lane_ok1, ray_not_nan);

        // Clamp `tlas_slot` to `0..HW_TLAS_ARRAY_SLOTS-1` (slot 0 is always a valid dummy TLAS).
        let c_max_slot = self.const_u32(HW_TLAS_ARRAY_SLOTS - 1);
        let slot_clamped = self.id();
        self.body.push(inst(
            OP_EXT_INST,
            &[self.ty_u32, slot_clamped, self.glsl_ext, GLSL_UMIN, tlas_slot, c_max_slot],
        ));

        // 2. Initialize `var_rq` on valid lanes.
        let lbl_init_do = self.id();
        let lbl_init_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_init_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[lane_ok, lbl_init_do, lbl_init_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_init_do]));
        {
            let p_accel = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.ty_ptr_uc_accel, p_accel, self.var_tlas_arr, slot_clamped],
            ));
            let accel = self.id();
            self.body.push(inst(OP_LOAD, &[self.ty_accel, accel, p_accel]));
            let c_flags = self.const_u32(lp.ray_flags);
            let c_mask = self.const_u32(lp.cull_mask);
            self.body.push(inst(
                OP_RAY_QUERY_INITIALIZE_KHR,
                &[self.var_rq, accel, c_flags, c_mask, origin, tmin_f32, dir, tmax_f32],
            ));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_init_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_init_merge]));

        // 3. `OpRayQueryProceedKHR` loop (tracked per-lane with `var_rq_alive` so no lane ever
        // calls `OpRayQueryProceedKHR` again after it returns `false`).
        let alive_init = self.select(self.ty_u32, lane_ok, c1, c0);
        self.store_var(self.var_rq_alive, alive_init);
        self.store_var(self.var_rq_cand, c0);

        let lbl_head = self.id();
        let lbl_body = self.id();
        let lbl_cont = self.id();
        let lbl_exit = self.id();
        self.body.push(inst(OP_BRANCH, &[lbl_head]));
        self.body.push(inst(OP_LABEL, &[lbl_head]));
        self.body.push(inst(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]));
        self.body.push(inst(OP_BRANCH, &[lbl_body]));
        self.body.push(inst(OP_LABEL, &[lbl_body]));

        // Step active lanes forward by one `OpRayQueryProceedKHR`.
        let cur_alive = self.load_var_u32(self.var_rq_alive);
        let is_alive = self.op2(OP_I_NOT_EQUAL, self.ty_bool, cur_alive, c0);
        self.store_var(self.var_rq_cand, c0);

        let lbl_proc_do = self.id();
        let lbl_proc_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_proc_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[is_alive, lbl_proc_do, lbl_proc_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_proc_do]));
        {
            let proceeded = self.id();
            self.body.push(inst(OP_RAY_QUERY_PROCEED_KHR, &[self.ty_bool, proceeded, self.var_rq]));
            let p_u32 = self.select(self.ty_u32, proceeded, c1, c0);
            self.store_var(self.var_rq_alive, p_u32);
            self.store_var(self.var_rq_cand, p_u32);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_proc_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_proc_merge]));

        let cand_u32 = self.load_var_u32(self.var_rq_cand);
        let has_cand = self.op2(OP_I_NOT_EQUAL, self.ty_bool, cand_u32, c0);
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let any_cand = self.id();
        self.body.push(inst(OP_GROUP_NON_UNIFORM_ANY, &[self.ty_bool, any_cand, c_sg, has_cand]));

        // Exit proceed loop when no lane in the subgroup yielded a candidate.
        let lbl_handle = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_handle, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[any_cand, lbl_handle, lbl_exit]));
        self.body.push(inst(OP_LABEL, &[lbl_handle]));

        // Handle candidate intersections according to `lp.kind`.
        match &lp.kind {
            LoopKind::PureOpaque { .. } => {
                // Hardware handles opaque triangles internally; nothing to confirm.
            }
            LoopKind::InlineBackface { v_min_front_t, .. } => {
                let lbl_do = self.id();
                let lbl_m = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_m, 0]));
                self.body.push(inst(OP_BRANCH_CONDITIONAL, &[has_cand, lbl_do, lbl_m]));
                self.body.push(inst(OP_LABEL, &[lbl_do]));
                {
                    let c_cand_scope = self.const_u32(0); // RayQueryCandidateIntersectionKHR
                    let itype = self.id();
                    self.body.push(inst(
                        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                        &[self.ty_u32, itype, self.var_rq, c_cand_scope],
                    ));
                    let is_tri = self.op2(OP_I_EQUAL, self.ty_bool, itype, c0);
                    let lbl_tri = self.id();
                    let lbl_tm = self.id();
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_tm, 0]));
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[is_tri, lbl_tri, lbl_tm]));
                    self.body.push(inst(OP_LABEL, &[lbl_tri]));
                    {
                        let front = self.id();
                        self.body.push(inst(
                            OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                            &[self.ty_bool, front, self.var_rq, c0],
                        ));
                        let lbl_front = self.id();
                        let lbl_back = self.id();
                        let lbl_fbm = self.id();
                        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_fbm, 0]));
                        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[front, lbl_front, lbl_back]));
                        self.body.push(inst(OP_LABEL, &[lbl_front]));
                        {
                            let t_c = self.id();
                            self.body.push(inst(
                                OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                                &[self.ty_f32, t_c, self.var_rq, c0],
                            ));
                            let cur_u = self.read_vgpr(*v_min_front_t);
                            let cur_f = self.bitcast_f32(cur_u);
                            let mn = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_f32, mn, self.glsl_ext, GLSL_NMIN, cur_f, t_c],
                            ));
                            let mn_u = self.bitcast_u32(mn);
                            self.write_vgpr_unconditional(*v_min_front_t, mn_u);
                        }
                        self.body.push(inst(OP_BRANCH, &[lbl_fbm]));
                        self.body.push(inst(OP_LABEL, &[lbl_back]));
                        {
                            self.body.push(inst(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[self.var_rq]));
                        }
                        self.body.push(inst(OP_BRANCH, &[lbl_fbm]));
                        self.body.push(inst(OP_LABEL, &[lbl_fbm]));
                    }
                    self.body.push(inst(OP_BRANCH, &[lbl_tm]));
                    self.body.push(inst(OP_LABEL, &[lbl_tm]));
                }
                self.body.push(inst(OP_BRANCH, &[lbl_m]));
                self.body.push(inst(OP_LABEL, &[lbl_m]));
            }
            LoopKind::BranchedCallback {
                cb_entry_block,
                cb_blocks,
                inputs,
                accept_mask,
                accept_when_one,
                s_inst_ptr,
                s_inst_off_lo,
                waterfall_by_inst,
                ..
            } => {
                // Check which lanes have a triangle candidate (`type == 0`).
                self.store_var(self.var_rq_tri, c0);
                let lbl_chk = self.id();
                let lbl_chkm = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_chkm, 0]));
                self.body.push(inst(OP_BRANCH_CONDITIONAL, &[has_cand, lbl_chk, lbl_chkm]));
                self.body.push(inst(OP_LABEL, &[lbl_chk]));
                {
                    let c_cand_scope = self.const_u32(0);
                    let itype = self.id();
                    self.body.push(inst(
                        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                        &[self.ty_u32, itype, self.var_rq, c_cand_scope],
                    ));
                    let is_t = self.op2(OP_I_EQUAL, self.ty_bool, itype, c0);
                    let t_u = self.select(self.ty_u32, is_t, c1, c0);
                    self.store_var(self.var_rq_tri, t_u);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_chkm]));
                self.body.push(inst(OP_LABEL, &[lbl_chkm]));

                let tri_u = self.load_var_u32(self.var_rq_tri);
                let is_tri = self.op2(OP_I_NOT_EQUAL, self.ty_bool, tri_u, c0);
                let cand_mask = self.ballot_mask(is_tri);
                let has_any_tri = self.op2(OP_I_NOT_EQUAL, self.ty_bool, cand_mask, c0_64);

                let lbl_cb_do = self.id();
                let lbl_cb_merge = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_cb_merge, 0]));
                self.body.push(inst(OP_BRANCH_CONDITIONAL, &[has_any_tri, lbl_cb_do, lbl_cb_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_cb_do]));
                {
                    // Populate candidate VGPRs (and `var_rq_inst_ptr` if waterfalling) for lanes where `is_tri` is true.
                    if *waterfall_by_inst {
                        self.store_var(self.var_rq_inst_ptr, c0);
                    }
                    let lbl_pop = self.id();
                    let lbl_popm = self.id();
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_popm, 0]));
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[is_tri, lbl_pop, lbl_popm]));
                    self.body.push(inst(OP_LABEL, &[lbl_pop]));
                    {
                        self.emit_load_rq_hit_into_vgprs(
                            false,
                            tlas_leaf_off,
                            blas_meta_bda,
                            inputs.v_t,
                            inputs.v_hitkind,
                            inputs.v_tri,
                            inputs.v_inst,
                            inputs.v_u,
                            inputs.v_v,
                        );
                        if *waterfall_by_inst {
                            let c_cand_scope = self.const_u32(0);
                            let vk_inst_id = self.id();
                            self.body.push(inst(
                                OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                                &[self.ty_u32, vk_inst_id, self.var_rq, c_cand_scope],
                            ));
                            let c3 = self.const_u32(3);
                            let c4 = self.const_u32(4);
                            let c6 = self.const_u32(6);
                            let base_ptr = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, tlas_leaf_off, c3);
                            let inst_off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, vk_inst_id, c4);
                            let sum0 = self.op2(OP_I_ADD, self.ty_u32, base_ptr, inst_off);
                            let inst_ptr = self.op2(OP_I_ADD, self.ty_u32, sum0, c6);
                            self.store_var(self.var_rq_inst_ptr, inst_ptr);
                        }
                    }
                    self.body.push(inst(OP_BRANCH, &[lbl_popm]));
                    self.body.push(inst(OP_LABEL, &[lbl_popm]));

                    if *waterfall_by_inst {
                        // Partition candidate lanes by `cand_inst_ptr` so `s_inst_ptr`, `s_inst_off_lo:hi`,
                        // and `ReadFirstLaneB32` inside `Bvh32` callbacks are 100% wave-uniform.
                        self.store_var(self.var_rq_wf_rem, cand_mask);
                        let lbl_wfh = self.id();
                        let lbl_wfb = self.id();
                        let lbl_wfc = self.id();
                        let lbl_wfe = self.id();
                        self.body.push(inst(OP_BRANCH, &[lbl_wfh]));
                        self.body.push(inst(OP_LABEL, &[lbl_wfh]));
                        self.body.push(inst(OP_LOOP_MERGE, &[lbl_wfe, lbl_wfc, 0]));
                        self.body.push(inst(OP_BRANCH, &[lbl_wfb]));
                        self.body.push(inst(OP_LABEL, &[lbl_wfb]));
                        {
                            let rem = self.load_var_u64(self.var_rq_wf_rem);
                            let has_rem = self.op2(OP_I_NOT_EQUAL, self.ty_bool, rem, c0_64);
                            let lbl_wf_step = self.id();
                            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_wf_step, 0]));
                            self.body.push(inst(OP_BRANCH_CONDITIONAL, &[has_rem, lbl_wf_step, lbl_wfe]));
                            self.body.push(inst(OP_LABEL, &[lbl_wf_step]));

                            let lo = self.u64_lo(rem);
                            let lo_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, lo, c0);
                            let lsb_lo = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_u32, lsb_lo, self.glsl_ext, GLSL_FIND_ILSB, lo],
                            ));
                            let leader_lane = if self.wave32 {
                                self.select(self.ty_u32, lo_nz, lsb_lo, c0)
                            } else {
                                let hi = self.u64_hi(rem);
                                let c32 = self.const_u32(32);
                                let hi_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, hi, c0);
                                let lsb_hi = self.id();
                                self.body.push(inst(
                                    OP_EXT_INST,
                                    &[self.ty_u32, lsb_hi, self.glsl_ext, GLSL_FIND_ILSB, hi],
                                ));
                                let hi_lane_raw = self.op2(OP_I_ADD, self.ty_u32, lsb_hi, c32);
                                let hi_lane = self.select(self.ty_u32, hi_nz, hi_lane_raw, c0);
                                self.select(self.ty_u32, lo_nz, lsb_lo, hi_lane)
                            };
                            let my_inst = self.load_var_u32(self.var_rq_inst_ptr);
                            let leader_inst = self.id();
                            self.body.push(inst(
                                OP_GROUP_NON_UNIFORM_SHUFFLE,
                                &[self.ty_u32, leader_inst, c_sg, my_inst, leader_lane],
                            ));
                            let in_rem = self.lane_bit(rem);
                            let same_inst = self.op2(OP_I_EQUAL, self.ty_bool, my_inst, leader_inst);
                            let lane_this = self.op2(OP_LOGICAL_AND, self.ty_bool, in_rem, same_inst);
                            let this_mask = self.ballot_mask(lane_this);
                            let not_this = self.op1(OP_NOT, self.ty_u64, this_mask);
                            let next_rem = self.op2(OP_BITWISE_AND, self.ty_u64, rem, not_this);
                            self.store_var(self.var_rq_wf_rem, next_rem);

                            if let Some(sip) = *s_inst_ptr {
                                self.write_sgpr(sip, leader_inst);
                            }
                            if let Some(soff) = *s_inst_off_lo {
                                let c3 = self.const_u32(3);
                                let c6_64 = self.const_u64(6);
                                let chunk = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, leader_inst, c3);
                                let chunk64 = self.zext64(chunk);
                                let off64 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, chunk64, c6_64);
                                let off_lo = self.u64_lo(off64);
                                let off_hi = self.u64_hi(off64);
                                self.write_sgpr(soff, off_lo);
                                self.write_sgpr(soff + 1, off_hi);
                            }

                            self.set_exec(this_mask);
                            self.emit_callback_sub_cfg(*cb_entry_block, cb_blocks)?;

                            let acc_u64 = self.read_lane_mask_dst(*accept_mask);
                            let lane_bit_set = self.lane_bit(acc_u64);
                            let lane_acc = if *accept_when_one {
                                lane_bit_set
                            } else {
                                self.op1(OP_LOGICAL_NOT, self.ty_bool, lane_bit_set)
                            };
                            let do_confirm = self.op2(OP_LOGICAL_AND, self.ty_bool, lane_this, lane_acc);
                            let lbl_cf = self.id();
                            let lbl_cfm = self.id();
                            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_cfm, 0]));
                            self.body.push(inst(OP_BRANCH_CONDITIONAL, &[do_confirm, lbl_cf, lbl_cfm]));
                            self.body.push(inst(OP_LABEL, &[lbl_cf]));
                            {
                                self.body.push(inst(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[self.var_rq]));
                            }
                            self.body.push(inst(OP_BRANCH, &[lbl_cfm]));
                            self.body.push(inst(OP_LABEL, &[lbl_cfm]));
                        }
                        self.body.push(inst(OP_BRANCH, &[lbl_wfc]));
                        self.body.push(inst(OP_LABEL, &[lbl_wfc]));
                        self.body.push(inst(OP_BRANCH, &[lbl_wfh]));
                        self.body.push(inst(OP_LABEL, &[lbl_wfe]));
                    } else {
                        // Set guest EXEC = `cand_mask` and execute the cloned guest callback CFG slice.
                        self.set_exec(cand_mask);
                        self.emit_callback_sub_cfg(*cb_entry_block, cb_blocks)?;

                        // Read accept bit for this lane from `accept_mask` (`VccLo` or `Sgpr(k)`).
                        let acc_u64 = self.read_lane_mask_dst(*accept_mask);
                        let lane_bit_set = self.lane_bit(acc_u64);
                        let lane_acc = if *accept_when_one {
                            lane_bit_set
                        } else {
                            self.op1(OP_LOGICAL_NOT, self.ty_bool, lane_bit_set)
                        };
                        let do_confirm = self.op2(OP_LOGICAL_AND, self.ty_bool, is_tri, lane_acc);
                        let lbl_cf = self.id();
                        let lbl_cfm = self.id();
                        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_cfm, 0]));
                        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[do_confirm, lbl_cf, lbl_cfm]));
                        self.body.push(inst(OP_LABEL, &[lbl_cf]));
                        {
                            self.body.push(inst(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[self.var_rq]));
                        }
                        self.body.push(inst(OP_BRANCH, &[lbl_cfm]));
                        self.body.push(inst(OP_LABEL, &[lbl_cfm]));
                    }
                }
                self.body.push(inst(OP_BRANCH, &[lbl_cb_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_cb_merge]));
            }
        }

        self.body.push(inst(OP_BRANCH, &[lbl_cont]));
        self.body.push(inst(OP_LABEL, &[lbl_cont]));
        self.body.push(inst(OP_BRANCH, &[lbl_head]));
        self.body.push(inst(OP_LABEL, &[lbl_exit]));

        // 4. Restore guest EXEC = `saved_exec` and commit final intersection outputs on active lanes.
        self.set_exec(saved_exec);
        let outputs = match &lp.kind {
            LoopKind::PureOpaque { outputs }
            | LoopKind::InlineBackface { outputs, .. }
            | LoopKind::BranchedCallback { outputs, .. } => outputs,
        };
        let lbl_comm_lane = self.id();
        let lbl_comm_done = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_comm_done, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[lane_ok, lbl_comm_lane, lbl_comm_done]));
        self.body.push(inst(OP_LABEL, &[lbl_comm_lane]));
        {
            let c_comm_scope = self.const_u32(1); // RayQueryCommittedIntersectionKHR
            let itype = self.id();
            self.body.push(inst(
                OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                &[self.ty_u32, itype, self.var_rq, c_comm_scope],
            ));
            let is_hit = self.op2(OP_I_EQUAL, self.ty_bool, itype, c1); // 1 = Triangle
            let lbl_hit = self.id();
            let lbl_hm = self.id();
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_hm, 0]));
            self.body.push(inst(OP_BRANCH_CONDITIONAL, &[is_hit, lbl_hit, lbl_hm]));
            self.body.push(inst(OP_LABEL, &[lbl_hit]));
            {
                self.emit_load_rq_hit_into_vgprs(
                    true,
                    tlas_leaf_off,
                    blas_meta_bda,
                    outputs.v_t,
                    outputs.v_hitkind,
                    outputs.v_tri,
                    outputs.v_inst,
                    outputs.v_u,
                    outputs.v_v,
                );
            }
            self.body.push(inst(OP_BRANCH, &[lbl_hm]));
            self.body.push(inst(OP_LABEL, &[lbl_hm]));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_comm_done]));
        self.body.push(inst(OP_LABEL, &[lbl_comm_done]));

        // Advance outer CFG directly to `exit_block`.
        let c_exit = self.const_u32(lp.exit_block);
        self.store_var(self.var_pc_block, c_exit);
        Ok(())
    }

    /// Lazily emit a shared module-level helper for the open-addressed 64-entry `HwTlasTable`
    /// hash lookup: `fn(table_bda: u64, tlas_va: u64) -> struct { u32, u32, u64, u32 }`.
    /// Returns `(fn_id, ty_ret_struct)` with `FunctionControl = 0`.
    fn get_or_create_hw_tlas_lookup_fn(&mut self) -> (u32, u32) {
        if let Some(entry) = self.hw_tlas_lookup_fn {
            return entry;
        }
        let ty_ret = self.id();
        self.types_consts.push(inst(
            OP_TYPE_STRUCT,
            &[ty_ret, self.ty_u32, self.ty_u32, self.ty_u64, self.ty_u32],
        ));
        let ty_fn = self.get_or_create_fn_type(ty_ret, &[self.ty_u64, self.ty_u64]);
        let fn_id = self.id();
        let p_table_bda = self.id();
        let p_tlas_va = self.id();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let var_slot = self.alloc_func_u32();
        let var_leaf_off = self.alloc_func_u32();
        let var_meta_bda = self.alloc_func_u64();
        let var_ninst = self.alloc_func_u32();
        let var_probe = self.alloc_func_u32();

        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c0_64 = self.const_u64(0);
        let c8_64 = self.const_u64(8);
        let c16_64 = self.const_u64(16);
        let c20_64 = self.const_u64(20);
        let c24_64 = self.const_u64(24);
        let c5_64 = self.const_u64(5);
        let c58_64 = self.const_u64(58);
        let c_mask_64 = self.const_u64((HW_TLAS_TABLE_CAP - 1) as u64);
        let c_mul_64 = self.const_u64(0x9E37_79B9_7F4A_7C15);
        let c_cap = self.const_u32(HW_TLAS_TABLE_CAP);

        self.store_var(var_slot, c0);
        self.store_var(var_leaf_off, c0);
        self.store_var(var_meta_bda, c0_64);
        self.store_var(var_ninst, c0);

        let tbl_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, p_table_bda, c0_64);
        let va_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, p_tlas_va, c0_64);
        let can_probe = self.op2(OP_LOGICAL_AND, self.ty_bool, tbl_nz, va_nz);

        let lbl_do = self.id();
        let lbl_done = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_done, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[can_probe, lbl_do, lbl_done]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        {
            let va_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, p_tlas_va, c8_64);
            let prod = self.op2(OP_I_MUL, self.ty_u64, va_sh, c_mul_64);
            let h_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, prod, c58_64);
            let h0 = self.op2(OP_BITWISE_AND, self.ty_u64, h_sh, c_mask_64);

            self.store_var(var_probe, c0);
            let lbl_lh = self.id();
            let lbl_lb = self.id();
            let lbl_lc = self.id();
            let lbl_le = self.id();
            self.body.push(inst(OP_BRANCH, &[lbl_lh]));
            self.body.push(inst(OP_LABEL, &[lbl_lh]));
            self.body.push(inst(OP_LOOP_MERGE, &[lbl_le, lbl_lc, 0]));
            self.body.push(inst(OP_BRANCH, &[lbl_lb]));
            self.body.push(inst(OP_LABEL, &[lbl_lb]));
            {
                let p = self.load_var_u32(var_probe);
                let in_rng = self.op2(OP_U_LESS_THAN, self.ty_bool, p, c_cap);
                let lbl_step = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_step, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[in_rng, lbl_step, lbl_le]));
                self.body.push(inst(OP_LABEL, &[lbl_step]));

                let p64 = self.zext64(p);
                let sum = self.op2(OP_I_ADD, self.ty_u64, h0, p64);
                let idx = self.op2(OP_BITWISE_AND, self.ty_u64, sum, c_mask_64);
                let byte_off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, idx, c5_64);
                let entry_addr = self.op2(OP_I_ADD, self.ty_u64, p_table_bda, byte_off);
                let key = self.load_psb_u64(entry_addr);

                let is_hit = self.op2(OP_I_EQUAL, self.ty_bool, key, p_tlas_va);
                let lbl_hit = self.id();
                let lbl_miss_chk = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_miss_chk, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[is_hit, lbl_hit, lbl_miss_chk]));

                self.body.push(inst(OP_LABEL, &[lbl_hit]));
                {
                    let a_meta = self.op2(OP_I_ADD, self.ty_u64, entry_addr, c8_64);
                    let a_leaf = self.op2(OP_I_ADD, self.ty_u64, entry_addr, c16_64);
                    let a_slot = self.op2(OP_I_ADD, self.ty_u64, entry_addr, c20_64);
                    let a_ninst = self.op2(OP_I_ADD, self.ty_u64, entry_addr, c24_64);
                    let meta = self.load_psb_u64(a_meta);
                    let leaf = self.load_psb_u32(a_leaf);
                    let slot = self.load_psb_u32(a_slot);
                    let ninst = self.load_psb_u32(a_ninst);
                    self.store_var(var_meta_bda, meta);
                    self.store_var(var_leaf_off, leaf);
                    self.store_var(var_slot, slot);
                    self.store_var(var_ninst, ninst);
                    self.body.push(inst(OP_BRANCH, &[lbl_le]));
                }

                self.body.push(inst(OP_LABEL, &[lbl_miss_chk]));
                let is_empty = self.op2(OP_I_EQUAL, self.ty_bool, key, c0_64);
                let lbl_next_p = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_next_p, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[is_empty, lbl_le, lbl_next_p]));
                self.body.push(inst(OP_LABEL, &[lbl_next_p]));
                self.body.push(inst(OP_BRANCH, &[lbl_lc]));
            }
            self.body.push(inst(OP_LABEL, &[lbl_lc]));
            let p_cur = self.load_var_u32(var_probe);
            let p_nxt = self.op2(OP_I_ADD, self.ty_u32, p_cur, c1);
            self.store_var(var_probe, p_nxt);
            self.body.push(inst(OP_BRANCH, &[lbl_lh]));
            self.body.push(inst(OP_LABEL, &[lbl_le]));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_done]));
        self.body.push(inst(OP_LABEL, &[lbl_done]));

        let r_slot = self.load_var_u32(var_slot);
        let r_leaf = self.load_var_u32(var_leaf_off);
        let r_meta = self.load_var_u64(var_meta_bda);
        let r_ninst = self.load_var_u32(var_ninst);
        let res = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[ty_ret, res, r_slot, r_leaf, r_meta, r_ninst],
        ));
        self.body.push(inst(OP_RETURN_VALUE, &[res]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 12);
        fn_insts.push(inst(OP_FUNCTION, &[ty_ret, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_table_bda]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_tlas_va]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.resume_ssa_for_helper(saved_ssa);

        self.hw_tlas_lookup_fn = Some((fn_id, ty_ret));
        (fn_id, ty_ret)
    }

    /// Open-addressed 64-entry hash lookup in `HwTlasTable` (`table_bda`, 32 B/entry) matching
    /// `hamlet_vk::hw_rt::HwRtManager::upsert_tlas_table_entry`.
    /// Returns `(tlas_slot, tlas_leaf_off, blas_meta_bda, ninst)` (all 0 on miss).
    fn emit_hw_tlas_table_lookup(&mut self, table_bda: u32, tlas_va: u32) -> (u32, u32, u32, u32) {
        let (fn_id, ty_ret) = self.get_or_create_hw_tlas_lookup_fn();
        let res = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[ty_ret, res, fn_id, table_bda, tlas_va],
        ));
        let slot = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, slot, res, 0]));
        let leaf_off = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, leaf_off, res, 1]));
        let meta_bda = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u64, meta_bda, res, 2]));
        let ninst = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, ninst, res, 3]));
        (slot, leaf_off, meta_bda, ninst)
    }

    /// Lazily emit a shared module-level helper for the 3-level `blas_meta -> leaf_map` lookup:
    /// `fn(blas_meta_bda: u64, vk_inst_id: u32, gidx: u32, pidx: u32) -> u32` (`FunctionControl = 0`).
    fn get_or_create_hw_leaf_map_lookup_fn(&mut self) -> u32 {
        if let Some(fn_id) = self.hw_leaf_map_lookup_fn {
            return fn_id;
        }
        let ty_fn = self.get_or_create_fn_type(
            self.ty_u32,
            &[self.ty_u64, self.ty_u32, self.ty_u32, self.ty_u32],
        );
        let fn_id = self.id();
        let p_meta_bda = self.id();
        let p_inst_id = self.id();
        let p_gidx = self.id();
        let p_pidx = self.id();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let var_tri_ptr = self.alloc_func_u32();
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c0_64 = self.const_u64(0);
        let c2_64 = self.const_u64(2);
        let c3_64 = self.const_u64(3);

        self.store_var(var_tri_ptr, c0);
        let meta_ok = self.op2(OP_I_NOT_EQUAL, self.ty_bool, p_meta_bda, c0_64);
        let lbl_m_do = self.id();
        let lbl_m_done = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_m_done, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[meta_ok, lbl_m_do, lbl_m_done]));
        self.body.push(inst(OP_LABEL, &[lbl_m_do]));
        {
            let id64 = self.zext64(p_inst_id);
            let meta_off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, id64, c3_64);
            let meta_addr = self.op2(OP_I_ADD, self.ty_u64, p_meta_bda, meta_off);
            let leaf_map_bda = self.load_psb_u64(meta_addr);
            let lm_ok = self.op2(OP_I_NOT_EQUAL, self.ty_bool, leaf_map_bda, c0_64);
            let lbl_lm_do = self.id();
            let lbl_lm_done = self.id();
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_lm_done, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[lm_ok, lbl_lm_do, lbl_lm_done]));
            self.body.push(inst(OP_LABEL, &[lbl_lm_do]));
            {
                let g1 = self.op2(OP_I_ADD, self.ty_u32, p_gidx, c1);
                let g1_64 = self.zext64(g1);
                let g_off_b = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, g1_64, c2_64);
                let g_off_a = self.op2(OP_I_ADD, self.ty_u64, leaf_map_bda, g_off_b);
                let geom_off = self.load_psb_u32(g_off_a);

                let elem_idx = self.op2(OP_I_ADD, self.ty_u32, geom_off, p_pidx);
                let elem64 = self.zext64(elem_idx);
                let elem_b = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, elem64, c2_64);
                let elem_a = self.op2(OP_I_ADD, self.ty_u64, leaf_map_bda, elem_b);
                let tri_ptr = self.load_psb_u32(elem_a);
                self.store_var(var_tri_ptr, tri_ptr);
            }
            self.body.push(inst(OP_BRANCH, &[lbl_lm_done]));
            self.body.push(inst(OP_LABEL, &[lbl_lm_done]));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_m_done]));
        self.body.push(inst(OP_LABEL, &[lbl_m_done]));

        let tp = self.load_var_u32(var_tri_ptr);
        self.body.push(inst(OP_RETURN_VALUE, &[tp]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 10);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_u32, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_meta_bda]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_inst_id]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_gidx]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_pidx]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.resume_ssa_for_helper(saved_ssa);

        self.hw_leaf_map_lookup_fn = Some(fn_id);
        fn_id
    }

    /// Read candidate (`committed = false`) or committed (`committed = true`) Vulkan intersection
    /// fields, rebuild exact guest `inst_ptr` and `tri_ptr`, and write requested VGPRs unconditionally
    /// (caller already guarded execution on the hitting lane).
    #[allow(clippy::too_many_arguments)]
    fn emit_load_rq_hit_into_vgprs(
        &mut self,
        committed: bool,
        tlas_leaf_off: u32,
        blas_meta_bda: u32,
        v_t: Option<u8>,
        v_hitkind: Option<u8>,
        v_tri: Option<u8>,
        v_inst: Option<u8>,
        v_u: Option<u8>,
        v_v: Option<u8>,
    ) {
        let scope_id = self.const_u32(if committed { 1 } else { 0 });
        if let Some(vt) = v_t {
            let tf = self.id();
            self.body.push(inst(
                OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                &[self.ty_f32, tf, self.var_rq, scope_id],
            ));
            let tu = self.bitcast_u32(tf);
            self.write_vgpr_unconditional(vt, tu);
        }
        if let Some(vh) = v_hitkind {
            let front = self.id();
            self.body.push(inst(
                OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                &[self.ty_bool, front, self.var_rq, scope_id],
            ));
            let c_fe = self.const_u32(0xFE);
            let c_ff = self.const_u32(0xFF);
            let hk = self.select(self.ty_u32, front, c_fe, c_ff);
            self.write_vgpr_unconditional(vh, hk);
        }
        if v_u.is_some() || v_v.is_some() {
            let bary = self.id();
            self.body.push(inst(
                OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                &[self.ty_v2f32, bary, self.var_rq, scope_id],
            ));
            if let Some(vu) = v_u {
                let bu = self.id();
                self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, bu, bary, 0]));
                let bu_u = self.bitcast_u32(bu);
                self.write_vgpr_unconditional(vu, bu_u);
            }
            if let Some(vv) = v_v {
                let bv = self.id();
                self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, bv, bary, 1]));
                let bv_u = self.bitcast_u32(bv);
                self.write_vgpr_unconditional(vv, bv_u);
            }
        }
        if v_inst.is_some() || v_tri.is_some() {
            let vk_inst_id = self.id();
            self.body.push(inst(
                OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                &[self.ty_u32, vk_inst_id, self.var_rq, scope_id],
            ));
            if let Some(vi) = v_inst {
                let c3 = self.const_u32(3);
                let c4 = self.const_u32(4);
                let c6 = self.const_u32(6);
                let base_ptr = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, tlas_leaf_off, c3);
                let inst_off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, vk_inst_id, c4);
                let sum0 = self.op2(OP_I_ADD, self.ty_u32, base_ptr, inst_off);
                let inst_ptr = self.op2(OP_I_ADD, self.ty_u32, sum0, c6);
                self.write_vgpr_unconditional(vi, inst_ptr);
            }
            if let Some(vtr) = v_tri {
                let gidx = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                    &[self.ty_u32, gidx, self.var_rq, scope_id],
                ));
                let pidx = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                    &[self.ty_u32, pidx, self.var_rq, scope_id],
                ));
                let fn_id = self.get_or_create_hw_leaf_map_lookup_fn();
                let tp = self.id();
                self.body.push(inst(
                    OP_FUNCTION_CALL,
                    &[self.ty_u32, tp, fn_id, blas_meta_bda, vk_inst_id, gidx, pidx],
                ));
                self.write_vgpr_unconditional(vtr, tp);
            }
        }
    }

    /// Execute a cloned guest callback CFG slice via a bounded local `OpSwitch` loop over ONLY
    /// `cb_blocks`, preserving and restoring the outer `var_pc_block`.
    fn emit_callback_sub_cfg(
        &mut self,
        entry_bb: u32,
        cb_blocks: &[CallbackBlock],
    ) -> Result<(), EmitError> {
        let saved_pc = self.load_var_u32(self.var_pc_block);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c_done = self.const_u32(CB_DONE_BLOCK);
        let c_max = self.const_u32(CB_MAX_ITERS);
        let c_entry = self.const_u32(entry_bb);

        self.store_var(self.var_pc_block, c_entry);
        self.store_var(self.var_rq_cb_iter, c0);

        let lbl_head = self.id();
        let lbl_body = self.id();
        let lbl_cont = self.id();
        let lbl_exit = self.id();
        let lbl_sw_merge = self.id();
        let lbl_default = self.id();
        let bb_labels: Vec<u32> = (0..cb_blocks.len()).map(|_| self.id()).collect();

        self.body.push(inst(OP_BRANCH, &[lbl_head]));
        self.body.push(inst(OP_LABEL, &[lbl_head]));
        self.body.push(inst(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]));
        self.body.push(inst(OP_BRANCH, &[lbl_body]));
        self.body.push(inst(OP_LABEL, &[lbl_body]));

        let pc = self.load_var_u32(self.var_pc_block);
        let it = self.load_var_u32(self.var_rq_cb_iter);
        let not_done = self.op2(OP_I_NOT_EQUAL, self.ty_bool, pc, c_done);
        let in_cap = self.op2(OP_U_LESS_THAN, self.ty_bool, it, c_max);
        let keep = self.op2(OP_LOGICAL_AND, self.ty_bool, not_done, in_cap);
        let lbl_disp = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_disp, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[keep, lbl_disp, lbl_exit]));
        self.body.push(inst(OP_LABEL, &[lbl_disp]));

        let it1 = self.op2(OP_I_ADD, self.ty_u32, it, c1);
        self.store_var(self.var_rq_cb_iter, it1);

        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_sw_merge, 0]));
        let mut sw_ops = vec![pc, lbl_default];
        for (i, cb) in cb_blocks.iter().enumerate() {
            sw_ops.push(cb.orig_id);
            sw_ops.push(bb_labels[i]);
        }
        self.body.push(inst(OP_SWITCH, &sw_ops));

        self.body.push(inst(OP_LABEL, &[lbl_default]));
        self.store_var(self.var_pc_block, c_done);
        self.body.push(inst(OP_BRANCH, &[lbl_sw_merge]));

        let prev_in_cb = self.in_lifted_callback;
        self.in_lifted_callback = true;
        let emit_res: Result<(), EmitError> = (|| {
            for (i, cb) in cb_blocks.iter().enumerate() {
                self.body.push(inst(OP_LABEL, &[bb_labels[i]]));
                self.sgpr_consts = self
                    .block_sgpr_consts
                    .get(cb.orig_id as usize)
                    .cloned()
                    .unwrap_or_default();
                let mut terminated = false;
                for d in &cb.insts {
                    if matches!(d.op, Inst::Branch { .. } | Inst::EndPgm) {
                        terminated = true;
                    }
                    self.emit_inst(d.pc_bytes, &d.op, cb.fallthrough, cb.branch_target, true)?;
                }
                if !terminated {
                    let c_next = self.const_u32(cb.fallthrough.unwrap_or(CB_DONE_BLOCK));
                    self.store_var(self.var_pc_block, c_next);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_sw_merge]));
            }
            Ok(())
        })();
        self.in_lifted_callback = prev_in_cb;
        emit_res?;
        self.sgpr_consts.clear();

        self.body.push(inst(OP_LABEL, &[lbl_sw_merge]));
        self.body.push(inst(OP_BRANCH, &[lbl_cont]));
        self.body.push(inst(OP_LABEL, &[lbl_cont]));
        self.body.push(inst(OP_BRANCH, &[lbl_head]));
        self.body.push(inst(OP_LABEL, &[lbl_exit]));

        self.store_var(self.var_pc_block, saved_pc);
        Ok(())
    }

    fn read_ray_src(&mut self, src: RaySource) -> u32 {
        match src {
            RaySource::Vgpr(v) => self.read_vgpr(v),
            RaySource::Sgpr(s) => self.read_sgpr(s),
        }
    }

    fn write_vgpr_unconditional(&mut self, v: u8, val: u32) {
        if let Some(&var) = self.vgpr_vars.get(&v) {
            self.store_var(var, val);
            self.replicate_to_shadows(v, var);
        }
    }

    fn read_lane_mask_dst(&mut self, dst: ScalarDst) -> u32 {
        match dst {
            ScalarDst::VccLo => self.load_vcc_u64(),
            ScalarDst::ExecLo => self.load_exec_u64(),
            ScalarDst::Sgpr(s) => {
                let lo = self.read_sgpr(s);
                let hi = if self.wave32 { self.const_u32(0) } else { self.read_sgpr(s + 1) };
                self.pack_u64(lo, hi)
            }
            _ => self.const_u64(0),
        }
    }
}
