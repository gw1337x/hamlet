//! `MeshExportPlan`: whether a guest Mesh GS may use **Direct Mesh Export** (M7-V3 spec,
//! Decision 3).
//!
//! The mesh lowering runs every guest `s_barrier` at one workgroup-uniform site per phase
//! (`hamlet-spv` `emit/mesh.rs`), so a guest instruction reached after `n` barriers on its
//! path executes in workgroup **phase** `n`, whichever wave runs it. Direct export is safe when
//! the allocation (`s_sendmsg GS_ALLOC_REQ`, which carries the vertex / primitive counts that
//! `OpSetMeshOutputsEXT` needs) completes in a phase strictly before every export:
//!
//! 1. at least one `GS_ALLOC_REQ` and at least one vertex / parameter export (`exp pos*` /
//!    `param*`) exist;
//! 2. every `GS_ALLOC_REQ` and every `exp pos*` / `param*` / `prim` site has a statically known
//!    phase (the same barrier count on every path);
//! 3. `max(phase(GS_ALLOC_REQ)) = k < min(phase(exp))`;
//! 4. no `GS_ALLOC_REQ` sits inside a loop.
//!
//! This is a workgroup property, not CFG dominance: it accepts the common "only guest wave 0
//! sends `GS_ALLOC_REQ`" pattern, where the allocation sits under a wave-id branch. Blocks not
//! reachable from the entry never execute and are ignored.
//!
//! **Alloc hoist (spec amendment A1).** The title sends `GS_ALLOC_REQ` right after a barrier,
//! in the same phase as the exports, from counts it already held before that barrier. A
//! `GS_ALLOC_REQ` in a block `B` at phase `p` counts as completing in phase `p - 1` when `B`
//! has exactly one reachable predecessor `P`, `P` ends in `s_barrier` and falls straight
//! through to `B`, and every instruction of `B` before the `s_sendmsg` is strictly pure 32-bit
//! register / literal SALU ([`is_pure_alloc_prefix_op`]). The wave that runs `P`'s barrier
//! then always runs the prefix and the allocation next, from registers that do not change
//! across the barrier, so the direct emitter can evaluate `m0` and publish the allocation word
//! just before that barrier ([`alloc_hoists`]). Criteria 2 to 4 apply to the adjusted phase.
//! The hoist applies only to a module with exactly one reachable `GS_ALLOC_REQ`, so a hoisted
//! site never shares its phase with a second site sent by another wave.

use crate::IrModule;
use hamlet_rdna::{DecodedInst, ExpTarget, Inst, Operand, ScalarAlu1Op, ScalarAlu2Op, ScalarDst, SoppHintOp};
use std::fmt;

/// `s_sendmsg` message id (`simm16[3:0]`) of `GS_ALLOC_REQ` (RDNA 2 ISA, `SENDMSG`).
pub const SENDMSG_GS_ALLOC_REQ: u16 = 9;

/// `inst` is `s_sendmsg GS_ALLOC_REQ` (the mesh lowering's only lowered message).
pub fn is_gs_alloc_req(inst: &Inst) -> bool {
    matches!(inst, Inst::SoppHint { op: SoppHintOp::SendMsg, simm16 } if simm16 & 0xF == SENDMSG_GS_ALLOC_REQ)
}

/// `inst` is an export that may reach a `MeshEXT` output: `exp pos<n>` (conservatively including
/// `pos2`/`pos3`, which the lowering drops today), `param<n>` or `prim`. `exp null` is not.
pub fn is_mesh_output_export(inst: &Inst) -> bool {
    matches!(inst, Inst::Exp { target: ExpTarget::Pos(_) | ExpTarget::Param(_) | ExpTarget::Prim, .. })
}

/// `src` of a hoistable alloc prefix: an SGPR, `m0`, or a constant.
fn is_pure_prefix_src(src: Operand) -> bool {
    matches!(
        src,
        Operand::Sgpr(_) | Operand::M0 | Operand::InlineInt(_) | Operand::InlineFloat(_) | Operand::Literal(_) | Operand::Null
    )
}

/// `sdst` of a hoistable alloc prefix: an SGPR, `m0` or `null`.
fn is_pure_prefix_dst(dst: ScalarDst) -> bool {
    matches!(dst, ScalarDst::Sgpr(_) | ScalarDst::M0 | ScalarDst::Null)
}

/// Binary operation of an [`AllocPrefixOp`] (32-bit, wrapping; shift counts use bits 4:0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocPrefixBinOp {
    /// `s_add_u32` / `s_add_i32` (the `SCC` result is not part of the value).
    Add,
    /// `s_sub_u32` / `s_sub_i32`.
    Sub,
    And,
    Or,
    Xor,
    /// `s_lshl_b32`.
    Shl,
    /// `s_lshr_b32`.
    Lshr,
    /// `s_ashr_i32`.
    Ashr,
    /// `s_mul_i32`.
    Mul,
}

/// One instruction of a hoistable alloc prefix (spec amendment A1), classified. This is the
/// single list of accepted ops: [`is_pure_alloc_prefix_op`] is `alloc_prefix_op(..).is_some()`,
/// and the direct emitter (`hamlet-spv` `emit/mesh.rs`) evaluates the prefix by matching this enum
/// exhaustively, so an op cannot be accepted here without an evaluation there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocPrefixOp {
    /// `s_mov_b32 dst, src`.
    Mov { dst: ScalarDst, src: Operand },
    /// `s_not_b32 dst, src`.
    Not { dst: ScalarDst, src: Operand },
    /// `s_movk_i32 dst, simm16` (sign-extended).
    MovK { dst: ScalarDst, imm: i16 },
    /// `dst = a op b`.
    Bin { op: AllocPrefixBinOp, dst: ScalarDst, a: Operand, b: Operand },
    /// `s_cmp_*`: its only effect is `SCC`, which no op of the set reads.
    Cmp,
}

/// Classify `inst` as an op that may precede a hoisted `GS_ALLOC_REQ` in its block (spec
/// amendment A1): strictly pure 32-bit SALU over SGPRs, `m0` and constants, whose result depends
/// only on its operands: `s_mov_b32`, `s_not_b32`, `s_movk_i32`, `s_add/sub_{u,i}32`,
/// `s_and/or/xor_b32`, `s_lshl/lshr_b32`, `s_ashr_i32`, `s_mul_i32`, and `s_cmp_*`. No `SCC`,
/// `EXEC`, `VCC` or VGPR operand, no 64-bit op, no memory, `s_waitcnt`, branch, `s_getpc` or VALU
/// (`v_readfirstlane` included).
pub fn alloc_prefix_op(inst: &Inst) -> Option<AllocPrefixOp> {
    let op = match *inst {
        Inst::Sop1 { op: ScalarAlu1Op::MovB32, sdst, src0 } => AllocPrefixOp::Mov { dst: sdst, src: src0 },
        Inst::Sop1 { op: ScalarAlu1Op::NotB32, sdst, src0 } => AllocPrefixOp::Not { dst: sdst, src: src0 },
        Inst::Sop2 { op, sdst, src0, src1 } => {
            let op = match op {
                ScalarAlu2Op::AddU32 | ScalarAlu2Op::AddI32 => AllocPrefixBinOp::Add,
                ScalarAlu2Op::SubU32 | ScalarAlu2Op::SubI32 => AllocPrefixBinOp::Sub,
                ScalarAlu2Op::AndB32 => AllocPrefixBinOp::And,
                ScalarAlu2Op::OrB32 => AllocPrefixBinOp::Or,
                ScalarAlu2Op::XorB32 => AllocPrefixBinOp::Xor,
                ScalarAlu2Op::LshlB32 => AllocPrefixBinOp::Shl,
                ScalarAlu2Op::LshrB32 => AllocPrefixBinOp::Lshr,
                ScalarAlu2Op::AshrI32 => AllocPrefixBinOp::Ashr,
                ScalarAlu2Op::MulI32 => AllocPrefixBinOp::Mul,
                _ => return None,
            };
            AllocPrefixOp::Bin { op, dst: sdst, a: src0, b: src1 }
        }
        Inst::SopkMovI32 { sdst, simm16 } => AllocPrefixOp::MovK { dst: sdst, imm: simm16 },
        Inst::Sopc { src0, src1, .. } => {
            return (is_pure_prefix_src(src0) && is_pure_prefix_src(src1)).then_some(AllocPrefixOp::Cmp);
        }
        _ => return None,
    };
    let pure = match op {
        AllocPrefixOp::Mov { dst, src } | AllocPrefixOp::Not { dst, src } => is_pure_prefix_dst(dst) && is_pure_prefix_src(src),
        AllocPrefixOp::MovK { dst, .. } => is_pure_prefix_dst(dst),
        AllocPrefixOp::Bin { dst, a, b, .. } => is_pure_prefix_dst(dst) && is_pure_prefix_src(a) && is_pure_prefix_src(b),
        AllocPrefixOp::Cmp => true,
    };
    pure.then_some(op)
}

/// `inst` may precede a hoisted `GS_ALLOC_REQ` in its block: [`alloc_prefix_op`] accepts it.
pub fn is_pure_alloc_prefix_op(inst: &Inst) -> bool {
    alloc_prefix_op(inst).is_some()
}

/// A `GS_ALLOC_REQ` that the plan counts one phase early (spec amendment A1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocHoist {
    /// Guest byte offset of the `s_barrier` that ends the alloc block's only predecessor.
    pub barrier_pc: u32,
    /// Guest byte offset of the `s_sendmsg GS_ALLOC_REQ`.
    pub alloc_pc: u32,
    /// The alloc block's instructions before the `s_sendmsg` (all [`is_pure_alloc_prefix_op`]).
    pub prefix: Vec<DecodedInst>,
}

/// Reachable predecessors of every block.
fn reachable_preds(ir: &IrModule, phases: &[BarrierPhase]) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); ir.blocks.len()];
    for b in 0..ir.blocks.len() {
        if phases[b] == BarrierPhase::Unreached {
            continue;
        }
        for s in successors(ir, b) {
            if !preds[s].contains(&b) {
                preds[s].push(b);
            }
        }
    }
    preds
}

/// The A1 hoist of the `GS_ALLOC_REQ` at instruction `i` of block `b`, if it qualifies.
fn alloc_hoist_at(ir: &IrModule, preds: &[Vec<usize>], b: usize, i: usize) -> Option<AllocHoist> {
    let &[p] = preds[b].as_slice() else {
        return None;
    };
    let pb = &ir.blocks[p];
    let barrier = pb.insts.last().filter(|d| matches!(d.op, Inst::Barrier))?;
    if pb.fallthrough != Some(b as u32) || pb.branch_target.is_some() {
        return None;
    }
    let bb = &ir.blocks[b];
    let prefix = &bb.insts[..i];
    prefix.iter().all(|d| is_pure_alloc_prefix_op(&d.op)).then(|| AllocHoist {
        barrier_pc: barrier.pc_bytes,
        alloc_pc: bb.insts[i].pc_bytes,
        prefix: prefix.to_vec(),
    })
}

/// Every reachable `GS_ALLOC_REQ` that qualifies for the A1 hoist, in block order. The direct
/// emitter publishes each one's allocation word at its `barrier_pc`. Empty unless the module holds
/// exactly one reachable `GS_ALLOC_REQ`: a hoisted site could otherwise share its adjusted phase
/// with another site sent by a different wave, which the staged lowering orders (the later
/// phase's word wins) but direct mode would race.
pub fn alloc_hoists(ir: &IrModule) -> Vec<AllocHoist> {
    let phases = barrier_phases(ir);
    hoists(ir, &phases, &reachable_preds(ir, &phases))
}

fn hoists(ir: &IrModule, phases: &[BarrierPhase], preds: &[Vec<usize>]) -> Vec<AllocHoist> {
    let mut sites = ir
        .blocks
        .iter()
        .enumerate()
        .filter(|&(b, _)| phases[b] != BarrierPhase::Unreached)
        .flat_map(|(b, bb)| bb.insts.iter().enumerate().filter(|(_, d)| is_gs_alloc_req(&d.op)).map(move |(i, _)| (b, i)));
    match (sites.next(), sites.next()) {
        (Some((b, i)), None) => alloc_hoist_at(ir, preds, b, i).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Barrier count from the program entry to the start of a basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierPhase {
    /// Not reachable from the entry block.
    Unreached,
    /// Every path from the entry executes exactly this many `s_barrier`s.
    Known(u32),
    /// Different paths reach the block with different barrier counts.
    Unknown,
}

impl BarrierPhase {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (Self::Known(a), Self::Known(b)) if a == b => self,
            _ => Self::Unknown,
        }
    }

    fn advance(self, barriers: u32) -> Self {
        match self {
            Self::Known(n) => n.checked_add(barriers).map_or(Self::Unknown, Self::Known),
            other => other,
        }
    }
}

/// Why a Mesh GS keeps the staged (Workgroup-buffered) export lowering. Program counters are
/// guest byte offsets of the offending instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedReason {
    /// No reachable `s_sendmsg GS_ALLOC_REQ`.
    NoAlloc,
    /// No reachable `exp pos*` / `param*` (a primitive export alone does not count).
    NoExport,
    /// A `GS_ALLOC_REQ` sits inside a CFG cycle.
    AllocInLoop { pc: u32 },
    /// The barrier phase at this `GS_ALLOC_REQ` or `exp` is not statically fixed.
    UnknownPhase { pc: u32 },
    /// An export runs in or before the last allocation phase.
    ExportBeforeAllocPhase { alloc_pc: u32, alloc_phase: u32, export_pc: u32, export_phase: u32 },
}

impl StagedReason {
    /// Variant name, the census `staged_by_reason` key.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::NoAlloc => "NoAlloc",
            Self::NoExport => "NoExport",
            Self::AllocInLoop { .. } => "AllocInLoop",
            Self::UnknownPhase { .. } => "UnknownPhase",
            Self::ExportBeforeAllocPhase { .. } => "ExportBeforeAllocPhase",
        }
    }
}

impl fmt::Display for StagedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoAlloc | Self::NoExport => f.write_str(self.kind()),
            Self::AllocInLoop { pc } | Self::UnknownPhase { pc } => write!(f, "{} @0x{pc:x}", self.kind()),
            Self::ExportBeforeAllocPhase { alloc_pc, alloc_phase, export_pc, export_phase } => write!(
                f,
                "{} alloc @0x{alloc_pc:x} phase {alloc_phase}, exp @0x{export_pc:x} phase {export_phase}",
                self.kind()
            ),
        }
    }
}

/// Export lowering verdict for one Mesh GS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshExportPlan {
    /// Every `GS_ALLOC_REQ` completes by the end of phase `alloc_phase`; every export runs in a
    /// later phase.
    Direct { alloc_phase: u32 },
    /// Keep the staged lowering.
    Staged(StagedReason),
}

impl fmt::Display for MeshExportPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Direct { alloc_phase } => write!(f, "Direct alloc_phase {alloc_phase}"),
            Self::Staged(r) => write!(f, "Staged {r}"),
        }
    }
}

fn successors(ir: &IrModule, b: usize) -> impl Iterator<Item = usize> + use<> {
    ir.blocks[b].successors(ir.blocks.len())
}

fn barriers_in(insts: &[hamlet_rdna::DecodedInst]) -> u32 {
    insts.iter().filter(|d| matches!(d.op, Inst::Barrier)).count() as u32
}

/// The barrier phase at the start of every basic block (index = block id), by a forward
/// dataflow from block 0 at `Known(0)`. A block reached with different counts is `Unknown`,
/// which also covers any block of a cycle that contains a barrier.
pub fn barrier_phases(ir: &IrModule) -> Vec<BarrierPhase> {
    let n = ir.blocks.len();
    let mut phase = vec![BarrierPhase::Unreached; n];
    if n == 0 {
        return phase;
    }
    phase[0] = BarrierPhase::Known(0);
    // Each block's value only moves down Unreached -> Known -> Unknown, so this terminates.
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let out = phase[b].advance(barriers_in(&ir.blocks[b].insts));
        for s in successors(ir, b) {
            let merged = phase[s].meet(out);
            if merged != phase[s] {
                phase[s] = merged;
                work.push(s);
            }
        }
    }
    phase
}

/// Blocks that lie on a CFG cycle (a non-trivial strongly connected component or a self edge),
/// by iterative Tarjan.
fn blocks_in_cycles(ir: &IrModule) -> Vec<bool> {
    let n = ir.blocks.len();
    let succ: Vec<Vec<usize>> = (0..n).map(|b| successors(ir, b).collect()).collect();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut in_cycle = vec![false; n];
    let mut next_index = 0usize;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        // (node, next successor position)
        let mut call = vec![(root, 0usize)];
        index[root] = next_index;
        low[root] = next_index;
        next_index += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some(&(v, pos)) = call.last() {
            if let Some(&w) = succ[v].get(pos) {
                if let Some(top) = call.last_mut() {
                    top.1 += 1;
                }
                if index[w] == usize::MAX {
                    index[w] = next_index;
                    low[w] = next_index;
                    next_index += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            call.pop();
            if let Some(&(parent, _)) = call.last() {
                low[parent] = low[parent].min(low[v]);
            }
            if low[v] == index[v] {
                let mut scc = Vec::new();
                loop {
                    let w = stack.pop().expect("Tarjan stack holds the SCC root");
                    on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                let cyclic = scc.len() > 1 || succ[v].contains(&v);
                for w in scc {
                    in_cycle[w] = cyclic;
                }
            }
        }
    }
    in_cycle
}

/// Decide the export lowering for a lowered Mesh GS (see the module docs for the criterion).
pub fn mesh_export_plan(ir: &IrModule) -> MeshExportPlan {
    let phases = barrier_phases(ir);
    let in_cycle = blocks_in_cycles(ir);
    let hoisted = hoists(ir, &phases, &reachable_preds(ir, &phases));
    // Every reachable site in block order: allocs as (pc, phase it completes in, block lies on
    // a cycle), exports as (pc, phase at the instruction).
    let mut allocs: Vec<(u32, BarrierPhase, bool)> = Vec::new();
    let mut exports: Vec<(u32, BarrierPhase)> = Vec::new();
    let mut vertex_export = false;
    for (b, bb) in ir.blocks.iter().enumerate() {
        if phases[b] == BarrierPhase::Unreached {
            continue;
        }
        let mut at = phases[b];
        for d in &bb.insts {
            if matches!(d.op, Inst::Barrier) {
                at = at.advance(1);
            } else if is_gs_alloc_req(&d.op) {
                // A1: the block's entry phase is `Known(n + 1)` (its only predecessor ends in a
                // barrier) and its prefix holds no barrier, so `at` is `Known(n + 1)` here.
                let hoisted = hoisted.iter().any(|h| h.alloc_pc == d.pc_bytes);
                let done = match at {
                    BarrierPhase::Known(n) if hoisted && n > 0 => BarrierPhase::Known(n - 1),
                    _ => at,
                };
                allocs.push((d.pc_bytes, done, in_cycle[b]));
            } else if is_mesh_output_export(&d.op) {
                vertex_export |= !matches!(d.op, Inst::Exp { target: ExpTarget::Prim, .. });
                exports.push((d.pc_bytes, at));
            }
        }
    }
    if allocs.is_empty() {
        return MeshExportPlan::Staged(StagedReason::NoAlloc);
    }
    if !vertex_export {
        return MeshExportPlan::Staged(StagedReason::NoExport);
    }
    if let Some(&(pc, _, _)) = allocs.iter().find(|a| a.2) {
        return MeshExportPlan::Staged(StagedReason::AllocInLoop { pc });
    }
    let known = |p: BarrierPhase| match p {
        BarrierPhase::Known(n) => Some(n),
        _ => None,
    };
    let mut last_alloc: Option<(u32, u32)> = None; // (pc, phase)
    for &(pc, p, _) in &allocs {
        let Some(n) = known(p) else {
            return MeshExportPlan::Staged(StagedReason::UnknownPhase { pc });
        };
        if last_alloc.is_none_or(|(_, k)| n > k) {
            last_alloc = Some((pc, n));
        }
    }
    let mut first_export: Option<(u32, u32)> = None;
    for &(pc, p) in &exports {
        let Some(n) = known(p) else {
            return MeshExportPlan::Staged(StagedReason::UnknownPhase { pc });
        };
        if first_export.is_none_or(|(_, m)| n < m) {
            first_export = Some((pc, n));
        }
    }
    let (alloc_pc, alloc_phase) = last_alloc.expect("allocs is non-empty");
    let (export_pc, export_phase) = first_export.expect("exports is non-empty");
    if export_phase <= alloc_phase {
        return MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
            alloc_pc,
            alloc_phase,
            export_pc,
            export_phase,
        });
    }
    MeshExportPlan::Direct { alloc_phase }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileOptions, ShaderAbi, ShaderStage, lower_program};
    use hamlet_rdna::enc::RdnaAssembler;
    use hamlet_rdna::{
        BranchCond, CmpOp, Operand, ScalarAlu1Op, ScalarAlu2Op, ScalarDst, VectorAlu1Op, decode_program, kernels,
    };

    /// Lower `words` the way the compile census lowers a Mesh GS.
    fn lower_mesh(words: &[u32]) -> IrModule {
        let opts = CompileOptions {
            local_size: [crate::MESH_LOCAL_SIZE, 1, 1],
            abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, 0x022c_0343, 0x0009_0022, false)),
            ..Default::default()
        };
        lower_program(&decode_program(words).unwrap(), &opts).unwrap()
    }

    fn gs_alloc_req(a: &mut RdnaAssembler) {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal((1 << 12) | 3));
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
    }

    fn exp_pos0(a: &mut RdnaAssembler) {
        a.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 1, 2, 3], compr: false, done: true, vm: false });
    }

    #[test]
    fn alloc_then_barrier_then_export_is_direct() {
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        assert_eq!(mesh_export_plan(&lower_mesh(&a.finish())), MeshExportPlan::Direct { alloc_phase: 0 });
    }

    /// Guest byte offset of the `nth` instruction matching `pred`.
    fn pc_of(words: &[u32], nth: usize, pred: impl Fn(&Inst) -> bool) -> u32 {
        decode_program(words).unwrap().instructions.iter().filter(|d| pred(&d.op)).nth(nth).unwrap().pc_bytes
    }

    fn plan(words: &[u32]) -> MeshExportPlan {
        mesh_export_plan(&lower_mesh(words))
    }

    fn scc_branch(a: &mut RdnaAssembler, label: &str) {
        a.sopc(CmpOp::Eq, false, Operand::Sgpr(11), Operand::InlineInt(0));
        a.s_branch(BranchCond::Scc0, label);
    }

    #[test]
    fn wave0_only_alloc_under_wave_id_branch_is_direct() {
        // One barrier on each side of the wave-id branch, then a barrier, then `GS_ALLOC_REQ`
        // from wave 0 only, then a barrier, then the exports: allocation in phase 2.
        let words = kernels::kernel_ngg_triangle(kernels::NggTriangle { params: 1, clip: true });
        assert_eq!(plan(&words), MeshExportPlan::Direct { alloc_phase: 2 });
    }

    #[test]
    fn export_in_the_alloc_phase_is_staged() {
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(
            plan(&words),
            MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
                alloc_pc: 8,
                alloc_phase: 0,
                export_pc: 12,
                export_phase: 0,
            })
        );
    }

    #[test]
    fn barrier_inside_a_loop_makes_the_export_phase_unknown() {
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        a.label("top");
        a.s_barrier();
        scc_branch(&mut a, "top");
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        let pc = pc_of(&words, 0, |i| matches!(i, Inst::Exp { .. }));
        assert_eq!(plan(&words), MeshExportPlan::Staged(StagedReason::UnknownPhase { pc }));
    }

    #[test]
    fn paths_with_different_barrier_counts_make_the_phase_unknown() {
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        scc_branch(&mut a, "join");
        a.s_barrier();
        a.label("join");
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        let pc = pc_of(&words, 0, |i| matches!(i, Inst::Exp { .. }));
        assert_eq!(plan(&words), MeshExportPlan::Staged(StagedReason::UnknownPhase { pc }));

        // The same divergence before the allocation names the `GS_ALLOC_REQ`.
        let mut a = RdnaAssembler::new();
        scc_branch(&mut a, "join");
        a.s_barrier();
        a.label("join");
        gs_alloc_req(&mut a);
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        let pc = pc_of(&words, 0, is_gs_alloc_req);
        assert_eq!(plan(&words), MeshExportPlan::Staged(StagedReason::UnknownPhase { pc }));
    }

    #[test]
    fn alloc_in_a_loop_is_staged() {
        // No barrier in the loop, so every phase is known; the cycle alone rejects.
        let mut a = RdnaAssembler::new();
        a.label("top");
        gs_alloc_req(&mut a);
        scc_branch(&mut a, "top");
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        let pc = pc_of(&words, 0, is_gs_alloc_req);
        assert_eq!(plan(&words), MeshExportPlan::Staged(StagedReason::AllocInLoop { pc }));
    }

    #[test]
    fn no_alloc_and_no_export_are_staged() {
        let mut a = RdnaAssembler::new();
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        assert_eq!(plan(&a.finish()), MeshExportPlan::Staged(StagedReason::NoAlloc));

        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        a.inst(Inst::Exp { target: ExpTarget::Null, en: 0, vsrc: [0; 4], compr: false, done: true, vm: false });
        a.s_endpgm();
        assert_eq!(plan(&a.finish()), MeshExportPlan::Staged(StagedReason::NoExport));
    }

    #[test]
    fn unreachable_sites_are_ignored() {
        // A dead export skipped by an unconditional branch, placed before the barrier, never runs
        // (a linear scan would see it in the allocation phase).
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_branch(BranchCond::Always, "live");
        exp_pos0(&mut a);
        a.label("live");
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        assert_eq!(plan(&a.finish()), MeshExportPlan::Direct { alloc_phase: 0 });
    }

    #[test]
    fn the_latest_alloc_and_the_earliest_export_decide() {
        // Allocations in phases 0 and 1, export in phase 1: the later allocation rejects (a VALU
        // op keeps it from hoisting across the barrier, spec A1).
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
        gs_alloc_req(&mut a);
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(
            plan(&words),
            MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
                alloc_pc: pc_of(&words, 1, is_gs_alloc_req),
                alloc_phase: 1,
                export_pc: pc_of(&words, 0, |i| matches!(i, Inst::Exp { .. })),
                export_phase: 1,
            })
        );

        // A primitive export in the allocation phase rejects even when every vertex export is
        // later.
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.inst(Inst::Exp { target: ExpTarget::Prim, en: 1, vsrc: [0; 4], compr: false, done: true, vm: false });
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(
            plan(&words),
            MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
                alloc_pc: 8,
                alloc_phase: 0,
                export_pc: pc_of(&words, 0, |i| matches!(i, Inst::Exp { target: ExpTarget::Prim, .. })),
                export_phase: 0,
            })
        );
    }

    #[test]
    fn a_primitive_export_alone_is_no_export() {
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        a.inst(Inst::Exp { target: ExpTarget::Prim, en: 1, vsrc: [0; 4], compr: false, done: true, vm: false });
        a.s_endpgm();
        assert_eq!(plan(&a.finish()), MeshExportPlan::Staged(StagedReason::NoExport));
    }

    #[test]
    fn barrier_phases_per_block() {
        // b0: branch | b1: barrier | b2 (join): differing counts, jumps over | b3: dead barrier |
        // b4: end, reached only from the unknown join.
        let mut a = RdnaAssembler::new();
        scc_branch(&mut a, "join");
        a.s_barrier();
        a.label("join");
        a.s_branch(BranchCond::Always, "end");
        a.s_barrier();
        a.label("end");
        a.s_endpgm();
        let ir = lower_mesh(&a.finish());
        assert_eq!(
            barrier_phases(&ir),
            [
                BarrierPhase::Known(0),
                BarrierPhase::Known(0),
                BarrierPhase::Unknown,
                BarrierPhase::Unreached,
                BarrierPhase::Unknown
            ]
        );
    }

    /// The title's shape (ticket 03 census, spec A1): every wave runs a barrier, guest wave 0
    /// runs a second barrier and then computes `m0` with `prefix` and sends `GS_ALLOC_REQ`, the
    /// other waves run their second barrier at another site, and everyone exports in the phase
    /// after the second barrier (phase 2).
    fn title_shape(prefix: impl FnOnce(&mut RdnaAssembler)) -> Vec<u32> {
        let mut a = RdnaAssembler::new();
        a.s_barrier();
        scc_branch(&mut a, "other");
        a.s_barrier();
        prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        a.s_branch(BranchCond::Always, "join");
        a.label("other");
        a.s_barrier();
        a.label("join");
        exp_pos0(&mut a);
        a.s_endpgm();
        a.finish()
    }

    /// `s_lshl_b32 s8, s21, 12 ; s_or_b32 m0, s8, s10` (the title's alloc prefix).
    fn title_prefix(a: &mut RdnaAssembler) {
        a.sop2(ScalarAlu2Op::LshlB32, ScalarDst::Sgpr(8), Operand::Sgpr(21), Operand::InlineInt(12));
        a.sop2(ScalarAlu2Op::OrB32, ScalarDst::M0, Operand::Sgpr(8), Operand::Sgpr(10));
    }

    fn not_hoisted(words: &[u32]) -> MeshExportPlan {
        MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
            alloc_pc: pc_of(words, 0, is_gs_alloc_req),
            alloc_phase: 2,
            export_pc: pc_of(words, 0, |i| matches!(i, Inst::Exp { .. })),
            export_phase: 2,
        })
    }

    #[test]
    fn alloc_right_after_a_fallthrough_barrier_hoists_into_the_previous_phase() {
        let words = title_shape(title_prefix);
        assert_eq!(plan(&words), MeshExportPlan::Direct { alloc_phase: 1 });
        let hoists = alloc_hoists(&lower_mesh(&words));
        assert_eq!(hoists.len(), 1);
        let h = &hoists[0];
        assert_eq!(h.barrier_pc, pc_of(&words, 1, |i| matches!(i, Inst::Barrier)));
        assert_eq!(h.alloc_pc, pc_of(&words, 0, is_gs_alloc_req));
        assert_eq!(h.prefix.len(), 2);
        assert!(matches!(h.prefix[1].op, Inst::Sop2 { op: ScalarAlu2Op::OrB32, sdst: ScalarDst::M0, .. }));

        // No prefix at all, and every accepted op class: SOP1 / SOPK move / SOPC / SOP2.
        assert_eq!(plan(&title_shape(|_| {})), MeshExportPlan::Direct { alloc_phase: 1 });
        let words = title_shape(|a| {
            a.sopk_mov_i32(ScalarDst::Sgpr(9), 3);
            a.sop1(ScalarAlu1Op::NotB32, ScalarDst::Sgpr(7), Operand::Sgpr(9));
            a.sopc(CmpOp::Eq, false, Operand::Sgpr(7), Operand::InlineInt(0));
            a.sop2(ScalarAlu2Op::MulI32, ScalarDst::Sgpr(7), Operand::Sgpr(9), Operand::Literal(0x1001));
            a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Sgpr(7));
        });
        assert_eq!(plan(&words), MeshExportPlan::Direct { alloc_phase: 1 });
        assert_eq!(alloc_hoists(&lower_mesh(&words))[0].prefix.len(), 5);
    }

    #[test]
    fn an_impure_prefix_does_not_hoist() {
        // (`s_waitcnt` / `s_nop` never reach the IR, so they cannot block a hoist.)
        let impure: [(&str, fn(&mut RdnaAssembler)); 8] = [
            ("smem", |a| {
                a.inst(Inst::Smem {
                    op: hamlet_rdna::SmemOp::LoadDword,
                    sdst: ScalarDst::Sgpr(8),
                    sbase: 0,
                    soffset: None,
                    offset: 0,
                    glc: false,
                    dlc: false,
                })
            }),
            ("valu", |a| a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0))),
            ("readfirstlane", |a| a.vop1(VectorAlu1Op::ReadFirstLaneB32, 8, Operand::Vgpr(0))),
            ("lds", |a| a.ds(hamlet_rdna::DsOp::ReadB32, 6, 0, 0, 8, 0)),
            ("getpc", |a| a.sop1(ScalarAlu1Op::GetPcB64, ScalarDst::Sgpr(8), Operand::Null)),
            ("scc read", |a| a.sop2(ScalarAlu2Op::CselectB32, ScalarDst::Sgpr(8), Operand::Sgpr(21), Operand::Sgpr(10))),
            ("exec read", |a| a.sop2(ScalarAlu2Op::OrB32, ScalarDst::Sgpr(8), Operand::ExecLo, Operand::Sgpr(10))),
            ("64-bit", |a| a.sop1(ScalarAlu1Op::MovB64, ScalarDst::Sgpr(8), Operand::Sgpr(20))),
        ];
        for (name, op) in impure {
            let words = title_shape(|a| {
                op(a);
                title_prefix(a);
            });
            assert_eq!(plan(&words), not_hoisted(&words), "{name}");
            assert!(alloc_hoists(&lower_mesh(&words)).is_empty(), "{name}");
        }
    }

    #[test]
    fn an_alloc_block_with_several_predecessors_does_not_hoist() {
        // Wave 0's barrier falls through to the alloc block, which other waves also reach by a
        // branch after their own barrier: same phase on both edges, but two predecessors.
        let mut a = RdnaAssembler::new();
        a.s_barrier();
        scc_branch(&mut a, "other");
        a.s_barrier();
        a.s_branch(BranchCond::Always, "alloc");
        a.label("other");
        a.s_barrier();
        a.label("alloc");
        title_prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(plan(&words), not_hoisted(&words));
    }

    #[test]
    fn a_branch_into_the_alloc_block_does_not_hoist() {
        // The only predecessor reaches the alloc block by `s_branch` after the barrier block.
        let mut a = RdnaAssembler::new();
        a.s_barrier();
        a.s_barrier();
        a.s_branch(BranchCond::Always, "alloc");
        exp_pos0(&mut a);
        a.label("alloc");
        title_prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(
            plan(&words),
            MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
                alloc_pc: pc_of(&words, 0, is_gs_alloc_req),
                alloc_phase: 2,
                export_pc: pc_of(&words, 1, |i| matches!(i, Inst::Exp { .. })),
                export_phase: 2,
            })
        );

        // An unreachable branch into the block does not count as a predecessor.
        let mut a = RdnaAssembler::new();
        a.s_barrier();
        a.s_branch(BranchCond::Always, "live");
        a.s_branch(BranchCond::Always, "alloc");
        a.label("live");
        a.s_barrier();
        a.label("alloc");
        title_prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        exp_pos0(&mut a);
        a.s_endpgm();
        assert_eq!(plan(&a.finish()), MeshExportPlan::Direct { alloc_phase: 1 });
    }

    #[test]
    fn a_module_with_several_allocs_does_not_hoist() {
        // Two allocation sites: hoisting the second into phase 0 would let it race the first in
        // direct mode, so neither hoists and the later one completes in phase 1.
        let mut a = RdnaAssembler::new();
        gs_alloc_req(&mut a);
        a.s_barrier();
        title_prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(plan(&words), MeshExportPlan::Direct { alloc_phase: 1 });
        assert!(alloc_hoists(&lower_mesh(&words)).is_empty());
    }

    #[test]
    fn hoisting_keeps_the_other_criteria() {
        // An export in the hoisted phase itself still rejects (alloc phase 2 - 1 = 1).
        let mut a = RdnaAssembler::new();
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_barrier();
        title_prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        a.s_barrier();
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        assert_eq!(
            plan(&words),
            MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase {
                alloc_pc: pc_of(&words, 0, is_gs_alloc_req),
                alloc_phase: 1,
                export_pc: pc_of(&words, 0, |i| matches!(i, Inst::Exp { .. })),
                export_phase: 1,
            })
        );

        // A hoistable alloc inside a loop is still `AllocInLoop`.
        let mut a = RdnaAssembler::new();
        a.label("top");
        a.s_barrier();
        title_prefix(&mut a);
        a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
        scc_branch(&mut a, "top");
        exp_pos0(&mut a);
        a.s_endpgm();
        let words = a.finish();
        let pc = pc_of(&words, 0, is_gs_alloc_req);
        assert_eq!(plan(&words), MeshExportPlan::Staged(StagedReason::AllocInLoop { pc }));
    }

    #[test]
    fn reasons_print_kind_and_offending_instruction() {
        let r = StagedReason::ExportBeforeAllocPhase { alloc_pc: 8, alloc_phase: 0, export_pc: 0x1c, export_phase: 0 };
        assert_eq!(r.kind(), "ExportBeforeAllocPhase");
        assert_eq!(
            MeshExportPlan::Staged(r).to_string(),
            "Staged ExportBeforeAllocPhase alloc @0x8 phase 0, exp @0x1c phase 0"
        );
        assert_eq!(MeshExportPlan::Staged(StagedReason::UnknownPhase { pc: 0x40 }).to_string(), "Staged UnknownPhase @0x40");
        assert_eq!(MeshExportPlan::Direct { alloc_phase: 2 }.to_string(), "Direct alloc_phase 2");
    }
}
