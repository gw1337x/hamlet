//! Static Wave32 Narrowing verifier (`can_narrow_wave32`, M7-V3 spec Decision 5, stories 18-28).
//!
//! A guest Wave64 mesh / compute program may run on 32-lane subgroups, one guest half-wave per
//! subgroup, only if no half ever depends on the other half's lanes. Each half runs the whole
//! program with its own copy of the scalar state. The verifier proves that, for every program
//! point both halves reach in step with the guest wave, every value a half can observe equals
//! the guest's value, and that the points where a half leaves that lockstep are invisible.
//!
//! # Abstract domain
//! Forward dataflow to fixpoint over the IR basic-block CFG.
//! - Scalar locations (`s0..s105`, `vcc`, `m0`, `exec`, `scc`, each 32-bit half separately):
//!   [`Uniform`](SKind::Uniform) (equal in both halves and to the guest) <
//!   [`LaneMask`](SKind::Mask) (bit `i` depends only on lane `i`; a half's own 32 bits equal the
//!   guest's, the other half's bits are unspecified) <
//!   [`HalfReduced`](SKind::Reduced) (half-uniform, may differ from the guest).
//!   A `HalfReduced` value carries a *guard* flag: it can differ from the guest only while the
//!   half's own `EXEC` bits are all zero (a zero test of `EXEC` itself, kept across `EXEC`
//!   writes that only clear lanes). A `LaneMask` half also records which 32 lanes it holds
//!   (`lo` / `hi`) so a misaligned pair is never accepted.
//! - VGPRs: `Uniform` (the same value in every lane of the wave, active or not) < `Varying`
//!   (per-lane, equal to the guest lane by lane). A VALU result is `Uniform` only when every
//!   source is `Uniform` and `EXEC` is known to be full.
//!
//! # Emission contract (ticket 06)
//! - A zero test of a 64-bit value (`EXECZ`/`VCCZ` conditions and operands, the SCC of a 64-bit
//!   SALU result, `s_cmp_{eq,lg}_u64` against zero) is evaluated over the subgroup's own 32 bits
//!   when its operand is `LaneMask`, and over all 64 bits otherwise. The pcs of the masked ones
//!   are listed in [`NarrowReport::masked_zero_tests`].
//! - `v_readlane` / `v_readfirstlane` of a `Uniform` VGPR may read any lane of the own subgroup.
//! - Inside an accepted waterfall loop (see below), `v_readfirstlane` reads the first active lane
//!   of the own subgroup. When the own subgroup has no active lane, it reads the subgroup's lane 0
//!   (the hardware reads lane 0 when `EXEC` is zero), which always exists. The loop makes the value
//!   unobservable: the empty half's `v_cmpx` leaves `EXEC` zero, the latch exits after one pass and
//!   no loop scalar def is live at the exit. It may still feed a scalar load (an address in
//!   bounds of what lane 0 holds; guest addresses are translated and bounded besides). The
//!   `hamlet-d3d12x` parity kernel `waterfall_empty_half` covers this case.
//! - `v_writelane` of lane `L` writes only in the subgroup that owns guest lane `L`, at lane
//!   `L mod 32`.
//! - DPP `row_mask` / `bank_mask` and row-relative controls index rows by guest lane id
//!   (`lane >> 4` over the guest's 64 lanes), not by the subgroup-local lane.
//! - `v_mbcnt_lo/hi` over all-ones count the guest lanes below the current one, as in the guest.
//!
//! # Rules
//! See [`NarrowRule`]; any instruction form not classified here rejects as
//! [`NarrowRule::Unclassified`]. Three program-level rules complement the per-instruction ones:
//! - **HalfReduced branches**: a branch on a guarded `HalfReduced` condition is accepted when the
//!   region between it and its immediate post-dominator defines no scalar location live at the
//!   post-dominator (`EXEC` excepted), has no `s_barrier` / `s_sendmsg` / `s_setreg` /
//!   `v_writelane`, and every `EXEC` write in it provably keeps a skipped half's lanes off. In that
//!   case the two directions differ only while the half's lanes are all inactive.
//!   - **R1 (EXEC-masked liveness, spec A5)**: "live at the post-dominator" is measured for a half
//!     whose own `EXEC` is zero there. While it stays zero, reads that `s_and` / `s_nand` /
//!     `s_andn2 d, exec, x` / `s_and(n1)_saveexec` combine with `EXEC` give the same own bits
//!     whatever the operand holds, so they are not uses; the first `EXEC` write that may enable
//!     lanes ends that state. The taken edge of `s_cbranch_execz` (and the fall-through of
//!     `s_cbranch_execnz`) enters it on every path, also outside a region.
//!   - **R2 (must-copy-into-EXEC zero tests, spec A5)**: an `SCC` / `VCCZ` zero test of a
//!     `LaneMask` `M` is guarded when, on every path from its nonzero side, `s_mov_b64 exec, M`
//!     comes before any `EXEC` read or write and before any write of `M`. Other reads of `M`
//!     before the copy are allowed; spec A5's "before any other use" is narrower than needed. Such
//!     a read is checked by the ordinary rules, and a lane-mask read sees the half's own bits,
//!     which equal the guest's. The diverging half sees its own `M`
//!     zero while the guest goes to the nonzero side, where the guest's copy turns the half's lanes
//!     off. The half's zero side must either be the post-dominator itself (the half runs nothing
//!     in the region; its own `EXEC` is then unknown, so `EXEC` must be dead there and liveness is
//!     the ordinary one) or copy `M` into `EXEC` the same way. The region's `EXEC` writes are
//!     checked from the fact "own `M` is zero".
//! - **Waterfall loops**: `v_readfirstlane sX, vY` followed by `v_cmpx_eq exec, sX, vY` (or
//!   `v_cmp_eq` + `s_and_saveexec_b64`) at the head of a single-latch loop that retires the
//!   processed lanes from a remaining-lanes mask. Each lane is then processed with `sX = vY[lane]`
//!   whatever the iteration order, so the loop is accepted when its body writes no memory, does
//!   no cross-lane operation, does not write `EXEC` or `vY`, carries no scalar state across
//!   iterations other than the remaining-lanes mask, and leaves no scalar def live at the exit.
//! - **LDS ordering**: two LDS accesses (at least one a write) with no `s_barrier` between them
//!   reject. One guest wave used to order them; two subgroups do not.
//!
//! Scalar memory stores / atomics, `ds_permute`, `ds_consume`, `ds_ordered_count`, GWS and GDS have
//! no `hamlet_rdna::Inst` form (they fail decode, so such programs never compile); the rules that
//! name them are vacuous here.
//!
//! Assumption (documented in the M7-V3 notes): guest code does not rely on the order of global
//! memory accesses made by different lanes of one wave without a barrier.

use crate::{BasicBlock, IrModule, ShaderAbi, ShaderStage};
use hamlet_rdna::{
    BranchCond, DecodedInst, DppCtrl, DppOp, Ds2Op, DsOp, Inst, Operand, ScalarAlu1Op as S1,
    ScalarAlu2Op as S2, ScalarCmpExtOp, ScalarDst, ScalarKOp, SdwaOp, SoppHintOp, VcmpPred,
    VcmpType, VectorAlu1Op as V1, VectorAlu2Op as V2, VectorAlu3Op as V3,
};
use std::collections::BTreeSet;
use std::fmt;

/// The rule a rejected instruction broke.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NarrowRule {
    /// Not a guest Wave64 mesh or compute program (`pc` is 0).
    NotApplicable,
    /// An instruction form this verifier does not classify (story 28).
    Unclassified,
    /// A `LaneMask` value reaches a consumer that is not lane-separable: shifts, adds, bit counts,
    /// bit scans, bit-field extracts, single-bit tests, moves into VGPR data, descriptors, or a
    /// misaligned 64-bit pair (story 20).
    LaneMaskConsumer,
    /// A `HalfReduced` value reaches anything but a branch condition (VALU data, an address or
    /// descriptor, `EXEC`, a lane mask operand, a lane select).
    HalfReducedConsumer,
    /// A branch on a `HalfReduced` condition that is neither a zero test of `EXEC` nor (R2) of a
    /// mask copied into `EXEC` on its nonzero side (story 21).
    HalfReducedBranch,
    /// The region skipped by a `HalfReduced` branch defines a scalar location live at its exit.
    SkippedRegionScalarDef,
    /// The region skipped by a `HalfReduced` branch has `s_barrier`, `s_sendmsg`, `s_setreg` or
    /// `v_writelane`.
    SkippedRegionSideEffect,
    /// The region skipped by a `HalfReduced` branch writes `EXEC` in a way that may enable lanes.
    SkippedRegionExecWrite,
    /// `v_readfirstlane` of a non-`Uniform` value outside an accepted waterfall (story 22).
    ReadFirstLane,
    /// `v_readlane` of a non-`Uniform` VGPR or with a non-`Uniform` lane select (story 23).
    ReadLane,
    /// `v_writelane` of a non-`Uniform` SGPR or with a non-`Uniform` lane select (story 23).
    WriteLane,
    /// `v_mbcnt_lo/hi` over a mask other than the constant all-ones (story 24).
    Mbcnt,
    /// DPP wave shifts / broadcasts or `ds_bpermute` (story 25).
    CrossHalfLane,
    /// `ds_append` (story 25).
    DsAppend,
    /// `s_sendmsg GS_ALLOC_REQ` with a non-`Uniform` `m0` (story 27).
    GsAllocM0,
    /// Any other `s_sendmsg` (story 26).
    SendMsg,
    /// A recognised waterfall loop breaks one of the waterfall conditions (story 22).
    Waterfall,
    /// LDS accesses not separated by `s_barrier` (one wave used to order them).
    LdsOrdering,
}

impl NarrowRule {
    pub fn as_str(self) -> &'static str {
        use NarrowRule::*;
        match self {
            NotApplicable => "NotApplicable",
            Unclassified => "Unclassified",
            LaneMaskConsumer => "LaneMaskConsumer",
            HalfReducedConsumer => "HalfReducedConsumer",
            HalfReducedBranch => "HalfReducedBranch",
            SkippedRegionScalarDef => "SkippedRegionScalarDef",
            SkippedRegionSideEffect => "SkippedRegionSideEffect",
            SkippedRegionExecWrite => "SkippedRegionExecWrite",
            ReadFirstLane => "ReadFirstLane",
            ReadLane => "ReadLane",
            WriteLane => "WriteLane",
            Mbcnt => "Mbcnt",
            CrossHalfLane => "CrossHalfLane",
            DsAppend => "DsAppend",
            GsAllocM0 => "GsAllocM0",
            SendMsg => "SendMsg",
            Waterfall => "Waterfall",
            LdsOrdering => "LdsOrdering",
        }
    }
}

impl fmt::Display for NarrowRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verdict of [`can_narrow_wave32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowVerdict {
    Ok,
    /// `pc` is the byte offset of the offending instruction.
    Reject { rule: NarrowRule, pc: u32 },
}

impl fmt::Display for NarrowVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NarrowVerdict::Ok => f.write_str("ok"),
            NarrowVerdict::Reject { rule, pc } => write!(f, "{rule}@0x{pc:x}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct NarrowViolation {
    pub rule: NarrowRule,
    pub pc: u32,
}

/// Full verifier result: the verdict is the violation with the lowest pc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NarrowReport {
    pub verdict: NarrowVerdict,
    /// Every violation, sorted by pc then rule, without duplicates.
    pub violations: Vec<NarrowViolation>,
    /// Zero tests whose 64-bit operand is a `LaneMask` (evaluated over the own half when
    /// narrowed; see the module docs).
    pub masked_zero_tests: BTreeSet<u32>,
}

/// Whether a guest Wave64 mesh / compute program can run as two 32-lane subgroups per wave.
pub fn can_narrow_wave32(ir: &IrModule, abi: &ShaderAbi) -> NarrowVerdict {
    narrow_wave32_report(ir, abi).verdict
}

/// [`can_narrow_wave32`] with every violation and the masked zero-test sites.
pub fn narrow_wave32_report(ir: &IrModule, abi: &ShaderAbi) -> NarrowReport {
    let wave64_multi_lane = matches!(abi.stage, ShaderStage::Compute | ShaderStage::Mesh)
        && !abi.explicit_wave32.unwrap_or(abi.wave32);
    if !wave64_multi_lane || ir.blocks.is_empty() {
        return NarrowReport {
            verdict: NarrowVerdict::Reject { rule: NarrowRule::NotApplicable, pc: 0 },
            violations: vec![NarrowViolation { rule: NarrowRule::NotApplicable, pc: 0 }],
            masked_zero_tests: BTreeSet::new(),
        };
    }
    Verifier::new(ir, abi.stage).run()
}

// ---------------------------------------------------------------------------------------------
// Scalar locations: the 8-bit operand codes (`s0..s105` = 0..105, vcc 106/107, m0 124,
// exec 126/127) plus SCC at 253.

const VCC_LO: u8 = ScalarDst::VccLo.to_code();
const VCC_HI: u8 = ScalarDst::VccHi.to_code();
const M0: u8 = ScalarDst::M0.to_code();
const EXEC_LO: u8 = ScalarDst::ExecLo.to_code();
const EXEC_HI: u8 = ScalarDst::ExecHi.to_code();
const SCC: u8 = 253;
const SGPR_COUNT: u8 = 106;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct LocSet([u64; 4]);

impl LocSet {
    fn insert(&mut self, l: u8) {
        self.0[(l >> 6) as usize] |= 1 << (l & 63);
    }
    fn contains(&self, l: u8) -> bool {
        self.0[(l >> 6) as usize] & (1 << (l & 63)) != 0
    }
    fn remove(&mut self, l: u8) {
        self.0[(l >> 6) as usize] &= !(1 << (l & 63));
    }
    fn union(&mut self, o: &LocSet) -> bool {
        let mut changed = false;
        for i in 0..4 {
            let n = self.0[i] | o.0[i];
            changed |= n != self.0[i];
            self.0[i] = n;
        }
        changed
    }
    fn minus(&mut self, o: &LocSet) {
        for i in 0..4 {
            self.0[i] &= !o.0[i];
        }
    }
    fn intersects(&self, o: &LocSet) -> Option<u8> {
        (0..=255u8).find(|&l| self.contains(l) && o.contains(l))
    }
}

/// Location codes of a scalar destination (`None` for `null`).
fn dst_loc(d: ScalarDst) -> Option<u8> {
    match d {
        ScalarDst::Null => None,
        d => Some(d.to_code()),
    }
}

/// Location of a 32-bit scalar source operand (`None` for constants and VGPRs).
fn src_loc(o: Operand) -> Option<u8> {
    Some(match o {
        Operand::Sgpr(s) => s,
        Operand::VccLo => VCC_LO,
        Operand::VccHi => VCC_HI,
        Operand::ExecLo => EXEC_LO,
        Operand::ExecHi => EXEC_HI,
        Operand::M0 => M0,
        Operand::Scc => SCC,
        _ => return None,
    })
}

/// Locations a scalar operand of `dwords` registers reads (`ExecZ`/`VccZ` read their pair).
fn src_locs(o: Operand, dwords: u8, out: &mut LocSet) {
    match o {
        Operand::ExecZ => {
            out.insert(EXEC_LO);
            out.insert(EXEC_HI);
        }
        Operand::VccZ => {
            out.insert(VCC_LO);
            out.insert(VCC_HI);
        }
        o => {
            if let Some(l) = src_loc(o) {
                for k in 0..dwords.max(1) {
                    out.insert(l.wrapping_add(k));
                }
            }
        }
    }
}

fn dst_locs(d: ScalarDst, dwords: u8, out: &mut LocSet) {
    if let Some(l) = dst_loc(d) {
        for k in 0..dwords.max(1) {
            out.insert(l.wrapping_add(k));
        }
    }
}

fn range_locs(base: u8, n: u8, out: &mut LocSet) {
    for k in 0..n {
        out.insert(base.wrapping_add(k));
    }
}

fn sop1_writes_scc(op: S1) -> bool {
    use S1::*;
    op.is_saveexec()
        || matches!(
            op,
            NotB32 | NotB64 | WqmB32 | WqmB64 | Bcnt0I32B32 | Bcnt0I32B64 | Bcnt1I32B32 | Bcnt1I32B64
                | QuadmaskB32 | QuadmaskB64 | AbsI32
        )
}

fn sop2_writes_scc(op: S2) -> bool {
    use S2::*;
    !matches!(
        op,
        MulI32 | CselectB32 | CselectB64 | BfmB32 | BfmB64 | MulHiU32 | MulHiI32 | PackLlB32B16
            | PackLhB32B16 | PackHhB32B16
    )
}

fn sop2_reads_scc(op: S2) -> bool {
    matches!(op, S2::AddcU32 | S2::SubbU32 | S2::CselectB32 | S2::CselectB64)
}

/// Scalar locations read and (must-)written by one instruction. Vector instructions read
/// `EXEC`. Over-approximated reads only make more locations live (more rejections).
fn scalar_rw(inst: &Inst, defs: &mut LocSet, uses: &mut LocSet) {
    let vector = |uses: &mut LocSet| {
        uses.insert(EXEC_LO);
        uses.insert(EXEC_HI);
    };
    match *inst {
        Inst::Sop1 { op, sdst, src0 } => {
            let (dw, sw) = op.widths();
            src_locs(src0, sw, uses);
            if matches!(op, S1::CmovB32 | S1::CmovB64) {
                uses.insert(SCC);
                dst_locs(sdst, dw, uses);
            }
            if matches!(op, S1::Bitset0B32 | S1::Bitset1B32 | S1::Bitset0B64 | S1::Bitset1B64) {
                dst_locs(sdst, dw, uses);
            }
            if op.is_saveexec() {
                uses.insert(EXEC_LO);
                uses.insert(EXEC_HI);
                defs.insert(EXEC_LO);
                defs.insert(EXEC_HI);
            }
            if dw > 0 {
                dst_locs(sdst, dw, defs);
            }
            if sop1_writes_scc(op) {
                defs.insert(SCC);
            }
        }
        Inst::Sop2 { op, sdst, src0, src1 } => {
            let (dw, w0, w1) = op.widths();
            src_locs(src0, w0, uses);
            src_locs(src1, w1, uses);
            if sop2_reads_scc(op) {
                uses.insert(SCC);
            }
            dst_locs(sdst, dw, defs);
            if sop2_writes_scc(op) {
                defs.insert(SCC);
            }
        }
        Inst::SopkMovI32 { sdst, .. } => dst_locs(sdst, 1, defs),
        Inst::Sopk { op, sdst, .. } => {
            if op.is_waitcnt() {
                return;
            }
            if op.cmpk().is_some() {
                dst_locs(sdst, 1, uses);
                defs.insert(SCC);
            } else {
                dst_locs(sdst, 1, uses);
                if op == ScalarKOp::CmovkI32 {
                    uses.insert(SCC);
                }
                dst_locs(sdst, 1, defs);
                if op == ScalarKOp::AddkI32 {
                    defs.insert(SCC);
                }
            }
        }
        Inst::Sopc { src0, src1, .. } => {
            src_locs(src0, 1, uses);
            src_locs(src1, 1, uses);
            defs.insert(SCC);
        }
        Inst::SopcExt { op, src0, src1 } => {
            let (w0, w1) = op.widths();
            src_locs(src0, w0, uses);
            src_locs(src1, w1, uses);
            defs.insert(SCC);
        }
        Inst::Branch { cond, .. } => match cond {
            BranchCond::Always => {}
            BranchCond::Scc0 | BranchCond::Scc1 => uses.insert(SCC),
            BranchCond::VccZ | BranchCond::VccNz => {
                uses.insert(VCC_LO);
                uses.insert(VCC_HI);
            }
            BranchCond::ExecZ | BranchCond::ExecNz => {
                uses.insert(EXEC_LO);
                uses.insert(EXEC_HI);
            }
        },
        Inst::Smem { op, sdst, sbase, soffset, .. } => {
            range_locs(sbase, if op.is_buffer() { 4 } else { 2 }, uses);
            if let Some(o) = soffset {
                src_locs(o, 1, uses);
            }
            dst_locs(sdst, op.dwords(), defs);
        }
        Inst::SoppHint { op: SoppHintOp::SendMsg, .. } => uses.insert(M0),
        Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            if op == V1::ReadFirstLaneB32 {
                defs.insert(vdst);
            }
        }
        Inst::Vop2 { op, src0, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            if op == V2::CndmaskB32 {
                uses.insert(VCC_LO);
                uses.insert(VCC_HI);
            }
        }
        Inst::Vop3Vop2 { op, src0, src1, src2, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            src_locs(src1, 1, uses);
            src_locs(src2, if op == V2::CndmaskB32 { 2 } else { 1 }, uses);
        }
        Inst::Vop3 { op, vdst, src0, src1, src2, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            src_locs(src1, if op.is_shift64() { 2 } else { 1 }, uses);
            src_locs(src2, 1, uses);
            if op == V3::ReadLaneB32 {
                defs.insert(vdst);
            }
        }
        Inst::Vop2K { src0, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
        }
        Inst::Vop3p { src0, src1, src2, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            src_locs(src1, 1, uses);
            src_locs(src2, 1, uses);
        }
        Inst::VopCarry { sdst, src0, src1, carry_in, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            src_locs(src1, 1, uses);
            if let Some(c) = carry_in {
                src_locs(c, 2, uses);
            }
            dst_locs(sdst, 2, defs);
        }
        Inst::Permlane { src0, src1, src2, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            src_locs(src1, 1, uses);
            src_locs(src2, 1, uses);
        }
        Inst::Vopc { dst, src0, src1, .. } => {
            vector(uses);
            src_locs(src0, 1, uses);
            src_locs(src1, 1, uses);
            dst_locs(dst, 2, defs);
        }
        Inst::Vcmp { op, dst, src0, src1, .. } => {
            vector(uses);
            src_locs(src0, op.ty.dwords(), uses);
            src_locs(src1, op.ty.dwords(), uses);
            dst_locs(dst, 2, defs);
        }
        Inst::Sdwa(ref i) => {
            vector(uses);
            src_locs(i.src0.operand, 1, uses);
            if let Some(s) = &i.src1 {
                src_locs(s.operand, 1, uses);
            }
            match i.op {
                SdwaOp::Vopc(op) => dst_locs(if op.cmpx { ScalarDst::ExecLo } else { i.sdst }, 2, defs),
                SdwaOp::Carry(_) => {
                    uses.insert(VCC_LO);
                    uses.insert(VCC_HI);
                    defs.insert(VCC_LO);
                    defs.insert(VCC_HI);
                }
                SdwaOp::Vop2(V2::CndmaskB32) => {
                    uses.insert(VCC_LO);
                    uses.insert(VCC_HI);
                }
                _ => {}
            }
        }
        Inst::Dpp(ref i) => {
            vector(uses);
            match i.op {
                DppOp::Vopc(op) => dst_locs(if op.cmpx { ScalarDst::ExecLo } else { ScalarDst::VccLo }, 2, defs),
                DppOp::Carry(_) => {
                    uses.insert(VCC_LO);
                    uses.insert(VCC_HI);
                    defs.insert(VCC_LO);
                    defs.insert(VCC_HI);
                }
                DppOp::Vop2(V2::CndmaskB32) => {
                    uses.insert(VCC_LO);
                    uses.insert(VCC_HI);
                }
                _ => {}
            }
        }
        Inst::Global { saddr, .. } => {
            vector(uses);
            if let Some(s) = saddr {
                range_locs(s, 2, uses);
            }
        }
        Inst::Mubuf { srsrc, soffset, .. }
        | Inst::Mtbuf { srsrc, soffset, .. }
        | Inst::MubufAtomic { srsrc, soffset, .. } => {
            vector(uses);
            range_locs(srsrc, 4, uses);
            if let Some(o) = soffset {
                src_locs(o, 1, uses);
            }
        }
        Inst::Mimg(ref m) => {
            vector(uses);
            range_locs(m.srsrc, if m.op.is_bvh() || m.r128 { 4 } else { 8 }, uses);
            if m.op.uses_sampler() {
                range_locs(m.ssamp, 4, uses);
            }
        }
        Inst::ImageBvh64IntersectRay { srsrc, .. } => {
            vector(uses);
            range_locs(srsrc.wrapping_mul(4), 4, uses);
        }
        Inst::Ds { op, .. } => {
            vector(uses);
            if op == DsOp::Append {
                uses.insert(M0);
            }
        }
        Inst::Ds2 { .. } | Inst::Exp { .. } | Inst::Vintrp { .. } => vector(uses),
        Inst::Vop3Interp { src, src2, .. } => {
            vector(uses);
            uses.insert(M0);
            src_locs(src, 1, uses);
            src_locs(src2, 1, uses);
        }
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => scalar_rw(inst, defs, uses),
        Inst::Nop
        | Inst::EndPgm
        | Inst::CodeEnd
        | Inst::WaitCnt(_)
        | Inst::Barrier
        | Inst::SoppHint { .. }
        | Inst::Vop3Nop { .. }
        | Inst::SetregImm32 { .. } => {}
    }
}

/// VGPRs an instruction may write (over-approximated: extra entries only lose `Uniform` facts).
fn vgpr_defs(inst: &Inst, out: &mut Vec<u8>) {
    let range = |out: &mut Vec<u8>, base: u8, n: u8| out.extend((0..n).map(|k| base.wrapping_add(k)));
    match *inst {
        Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => match op {
            V1::Nop | V1::ReadFirstLaneB32 => {}
            V1::SwapB32 => {
                out.push(vdst);
                if let Operand::Vgpr(v) = src0 {
                    out.push(v);
                }
            }
            _ => out.push(vdst),
        },
        Inst::Vop2 { vdst, .. }
        | Inst::Vop2K { vdst, .. }
        | Inst::Vop3Vop2 { vdst, .. }
        | Inst::Vop3p { vdst, .. }
        | Inst::Vintrp { vdst, .. }
        | Inst::Vop3Interp { vdst, .. }
        | Inst::Permlane { vdst, .. }
        | Inst::VopCarry { vdst, .. } => out.push(vdst),
        Inst::Vop3 { op, vdst, .. } => match op {
            V3::ReadLaneB32 => {}
            op if op.is_shift64() => range(out, vdst, 2),
            _ => out.push(vdst),
        },
        Inst::Sdwa(ref i) => {
            if !matches!(i.op, SdwaOp::Vopc(_)) {
                out.push(i.vdst);
            }
        }
        Inst::Dpp(ref i) => {
            if !matches!(i.op, DppOp::Vopc(_)) {
                out.push(i.vdst);
            }
        }
        Inst::Global { op, vdst, .. } => {
            if op.is_load() {
                range(out, vdst, op.data_dwords());
            }
        }
        Inst::Mubuf { op, vdata, tfe, .. } => {
            if op.is_load() {
                range(out, vdata, op.data_dwords() + u8::from(tfe));
            }
        }
        Inst::Mtbuf { op, vdata, tfe, .. } => {
            if op.is_load() {
                range(out, vdata, op.data_dwords() + u8::from(tfe));
            }
        }
        Inst::MubufAtomic { op, vdata, glc, .. } => {
            if glc {
                range(out, vdata, op.data_dwords());
            }
        }
        Inst::Mimg(ref m) => {
            if !m.op.is_store() {
                range(out, m.vdata, m.data_dwords());
            }
        }
        Inst::ImageBvh64IntersectRay { vdst, .. } => range(out, vdst, 5),
        Inst::Ds { op, vdst, .. } => range(out, vdst, op.rtn_dwords()),
        Inst::Ds2 { op, vdst, .. } => {
            let n = if op.is_read() {
                2 * op.slot_dwords()
            } else if op == Ds2Op::CmpstRtnB32 {
                1
            } else {
                0
            };
            range(out, vdst, n);
        }
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => vgpr_defs(inst, out),
        _ => {}
    }
}

/// LDS memory effects `(reads, writes)` of one instruction.
fn lds_effect(inst: &Inst) -> (bool, bool) {
    match *inst {
        Inst::Ds { op, .. } => {
            use DsOp::*;
            match op {
                SwizzleB32 | BpermuteB32 => (false, false),
                WriteB32 | WriteB16 | WriteB64 | WriteB96 | WriteB128 => (false, true),
                ReadB32 | ReadU16 | ReadU16D16 | ReadU16D16Hi | ReadB64 | ReadB96 | ReadB128 => {
                    (true, false)
                }
                AddU32 | AddRtnU32 | MaxI32 | MinU32 | MaxU32 | AndB32 | OrB32 | SubRtnU32
                | WrxchgRtnB32 | Append => (true, true),
            }
        }
        Inst::Ds2 { op, .. } => {
            if op.is_read() {
                (true, false)
            } else if op.is_write() {
                (false, true)
            } else {
                (true, true)
            }
        }
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => lds_effect(inst),
        _ => (false, false),
    }
}

/// Memory writes / atomics / exports (forbidden in a waterfall body).
fn writes_memory(inst: &Inst) -> bool {
    match *inst {
        Inst::Global { op, .. } => !op.is_load(),
        Inst::Mubuf { op, .. } => !op.is_load(),
        Inst::Mtbuf { op, .. } => !op.is_load(),
        Inst::MubufAtomic { .. } | Inst::Exp { .. } => true,
        Inst::Mimg(ref m) => m.op.is_store() || m.op.is_atomic(),
        Inst::Ds { .. } | Inst::Ds2 { .. } => lds_effect(inst).1,
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => writes_memory(inst),
        _ => false,
    }
}

/// Cross-lane VALU (forbidden in a waterfall body).
fn is_cross_lane(inst: &Inst) -> bool {
    match *inst {
        Inst::Dpp(_) | Inst::Permlane { .. } => true,
        Inst::Ds { op, .. } => matches!(op, DsOp::SwizzleB32 | DsOp::BpermuteB32),
        Inst::Vop1 { op: V1::ReadFirstLaneB32, .. } | Inst::Vop3Vop1 { op: V1::ReadFirstLaneB32, .. } => true,
        Inst::Vop3 { op, .. } => matches!(op, V3::ReadLaneB32 | V3::WritelaneB32),
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => is_cross_lane(inst),
        _ => false,
    }
}

/// `s_barrier`, `s_sendmsg`, `s_setreg`, `v_writelane` (writes a lane regardless of `EXEC`).
fn is_scalar_side_effect(inst: &Inst) -> bool {
    match *inst {
        Inst::Barrier | Inst::SetregImm32 { .. } | Inst::SoppHint { op: SoppHintOp::SendMsg, .. } => true,
        Inst::Vop3 { op: V3::WritelaneB32, .. } => true,
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => is_scalar_side_effect(inst),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Lattice

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SKind {
    Uniform,
    /// `hi` = this 32-bit location holds lanes 32..63 of a mask.
    Mask { hi: bool },
    /// `guard` = may differ from the guest only while the half's own `EXEC` is zero.
    Reduced { guard: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SVal {
    kind: SKind,
    /// All bits set (for masks: every existing lane).
    full: bool,
}

const UNIFORM: SVal = SVal { kind: SKind::Uniform, full: false };
const BAD: SVal = SVal { kind: SKind::Reduced { guard: false }, full: false };

impl SVal {
    fn reduced(guard: bool) -> SVal {
        SVal { kind: SKind::Reduced { guard }, full: false }
    }
    fn mask(hi: bool, full: bool) -> SVal {
        SVal { kind: SKind::Mask { hi }, full }
    }
    fn join(self, o: SVal) -> SVal {
        use SKind::*;
        let kind = match (self.kind, o.kind) {
            (Uniform, Uniform) => Uniform,
            (Uniform, Mask { hi }) | (Mask { hi }, Uniform) => Mask { hi },
            (Mask { hi: a }, Mask { hi: b }) if a == b => Mask { hi: a },
            (Mask { .. }, Mask { .. }) => Reduced { guard: false },
            (Uniform, Reduced { guard }) | (Reduced { guard }, Uniform) => Reduced { guard },
            (Reduced { guard: a }, Reduced { guard: b }) => Reduced { guard: a && b },
            (Mask { .. }, Reduced { .. }) | (Reduced { .. }, Mask { .. }) => Reduced { guard: false },
        };
        SVal { kind, full: self.full && o.full && !matches!(kind, Reduced { .. }) }
    }
}

/// A 64-bit value read from a location pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pair {
    Uniform { full: bool },
    Mask { full: bool },
    Reduced { guard: bool },
    /// Misaligned mask halves.
    Bad,
}

impl Pair {
    fn of(lo: SVal, hi: SVal) -> Pair {
        use SKind::*;
        match (lo.kind, hi.kind) {
            (Reduced { guard: a }, Reduced { guard: b }) => Pair::Reduced { guard: a && b },
            (Reduced { guard }, Uniform) | (Uniform, Reduced { guard }) => Pair::Reduced { guard },
            (Reduced { .. }, _) | (_, Reduced { .. }) => Pair::Reduced { guard: false },
            (Uniform, Uniform) => Pair::Uniform { full: lo.full && hi.full },
            (Mask { hi: false } | Uniform, Mask { hi: true } | Uniform) => Pair::Mask { full: lo.full && hi.full },
            _ => Pair::Bad,
        }
    }

    fn halves(self) -> (SVal, SVal) {
        match self {
            Pair::Uniform { full } => (SVal { kind: SKind::Uniform, full }, SVal { kind: SKind::Uniform, full }),
            Pair::Mask { full } => (SVal::mask(false, full), SVal::mask(true, full)),
            Pair::Reduced { guard } => (SVal::reduced(guard), SVal::reduced(guard)),
            Pair::Bad => (BAD, BAD),
        }
    }

    fn full(self) -> bool {
        matches!(self, Pair::Uniform { full: true } | Pair::Mask { full: true })
    }

    /// Lane-separable combination of mask operands (bitwise ops, selects under a uniform SCC).
    fn join(self, o: Pair) -> Pair {
        match (self, o) {
            (Pair::Bad, _) | (_, Pair::Bad) => Pair::Bad,
            (Pair::Reduced { guard: a }, Pair::Reduced { guard: b }) => Pair::Reduced { guard: a && b },
            (Pair::Reduced { guard }, Pair::Uniform { .. }) | (Pair::Uniform { .. }, Pair::Reduced { guard }) => {
                Pair::Reduced { guard }
            }
            (Pair::Reduced { .. }, _) | (_, Pair::Reduced { .. }) => Pair::Reduced { guard: false },
            (Pair::Uniform { .. }, Pair::Uniform { .. }) => Pair::Uniform { full: false },
            _ => Pair::Mask { full: false },
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct State {
    s: [SVal; 256],
    /// VGPR is `Uniform`.
    v: [bool; 256],
}

impl State {
    fn entry() -> State {
        let mut s = [UNIFORM; 256];
        // Launch EXEC: every existing lane, per-lane in the narrowed view.
        s[EXEC_LO as usize] = SVal::mask(false, true);
        s[EXEC_HI as usize] = SVal::mask(true, true);
        State { s, v: [false; 256] }
    }

    fn join_from(&mut self, o: &State) -> bool {
        let mut changed = false;
        for i in 0..256 {
            let j = self.s[i].join(o.s[i]);
            changed |= j != self.s[i];
            self.s[i] = j;
            let u = self.v[i] && o.v[i];
            changed |= u != self.v[i];
            self.v[i] = u;
        }
        changed
    }

    fn get(&self, l: u8) -> SVal {
        self.s[l as usize]
    }

    fn pair(&self, lo: u8) -> Pair {
        if lo >= SGPR_COUNT - 1 && lo != VCC_LO && lo != EXEC_LO && lo < SGPR_COUNT {
            return Pair::Bad;
        }
        Pair::of(self.get(lo), self.get(lo.wrapping_add(1)))
    }

    fn exec_full(&self) -> bool {
        self.pair(EXEC_LO).full()
    }
}

// ---------------------------------------------------------------------------------------------
// CFG helpers

struct Cfg {
    succ: Vec<Vec<usize>>,
    pred: Vec<Vec<usize>>,
}

impl Cfg {
    fn new(blocks: &[BasicBlock]) -> Cfg {
        let n = blocks.len();
        let mut succ = vec![Vec::new(); n];
        let mut pred = vec![Vec::new(); n];
        for (i, b) in blocks.iter().enumerate() {
            for t in b.successors(n) {
                succ[i].push(t);
                pred[t].push(i);
            }
        }
        Cfg { succ, pred }
    }
}

/// Bitset over block indices.
#[derive(Clone, PartialEq, Eq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(n: usize, all: bool) -> Bits {
        let mut b = Bits(vec![if all { !0 } else { 0 }; n.div_ceil(64)]);
        if all && n % 64 != 0 {
            let last = b.0.len() - 1;
            b.0[last] = (1u64 << (n % 64)) - 1;
        }
        b
    }
    fn set(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }
    fn get(&self, i: usize) -> bool {
        self.0[i / 64] & (1 << (i % 64)) != 0
    }
    fn and(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a &= *b;
        }
    }
    fn count(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
}

/// Immediate post-dominator of each block (`None` = the virtual exit, or no path to an exit).
fn immediate_post_dominators(cfg: &Cfg) -> Vec<Option<usize>> {
    let n = cfg.succ.len();
    let exit = n; // virtual exit node
    let mut pdom: Vec<Bits> = (0..=n).map(|_| Bits::new(n + 1, true)).collect();
    pdom[exit] = Bits::new(n + 1, false);
    pdom[exit].set(exit);
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut acc = Bits::new(n + 1, true);
            if cfg.succ[b].is_empty() {
                acc.and(&pdom[exit]);
            } else {
                for &s in &cfg.succ[b] {
                    acc.and(&pdom[s]);
                }
            }
            acc.set(b);
            if acc != pdom[b] {
                pdom[b] = acc;
                changed = true;
            }
        }
    }
    // Blocks with a path to an exit (the rest keep the full initial set).
    let mut reaches_exit = vec![false; n];
    let mut work: Vec<usize> = (0..n).filter(|&b| cfg.succ[b].is_empty()).collect();
    while let Some(b) = work.pop() {
        if !reaches_exit[b] {
            reaches_exit[b] = true;
            work.extend(cfg.pred[b].iter().copied().filter(|&p| !reaches_exit[p]));
        }
    }
    let counts: Vec<u32> = pdom.iter().map(Bits::count).collect();
    (0..n)
        .map(|b| {
            if !reaches_exit[b] {
                return None; // no path to an exit
            }
            let want = counts[b] - 1;
            (0..n).find(|&d| d != b && pdom[b].get(d) && counts[d] == want)
        })
        .collect()
}

/// Dominator sets (forward).
fn dominators(cfg: &Cfg) -> Vec<Bits> {
    let n = cfg.succ.len();
    let mut dom: Vec<Bits> = (0..n).map(|_| Bits::new(n, true)).collect();
    dom[0] = Bits::new(n, false);
    dom[0].set(0);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut acc = Bits::new(n, true);
            if cfg.pred[b].is_empty() {
                acc = Bits::new(n, false);
            }
            for &p in &cfg.pred[b] {
                acc.and(&dom[p]);
            }
            acc.set(b);
            if acc != dom[b] {
                dom[b] = acc;
                changed = true;
            }
        }
    }
    dom
}

/// Blocks reachable from `b`'s successors without entering `stop`.
fn region(cfg: &Cfg, b: usize, stop: Option<usize>) -> Vec<bool> {
    let mut inr = vec![false; cfg.succ.len()];
    let mut work: Vec<usize> = cfg.succ[b].iter().copied().filter(|&s| Some(s) != stop).collect();
    while let Some(x) = work.pop() {
        if inr[x] {
            continue;
        }
        inr[x] = true;
        for &s in &cfg.succ[x] {
            if Some(s) != stop && !inr[s] {
                work.push(s);
            }
        }
    }
    inr
}

/// Live-in scalar locations of each block.
fn liveness(blocks: &[BasicBlock], cfg: &Cfg) -> Vec<LocSet> {
    let n = blocks.len();
    let mut live_in = vec![LocSet::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut live = LocSet::default();
            for &s in &cfg.succ[b] {
                live.union(&live_in[s]);
            }
            for d in blocks[b].insts.iter().rev() {
                let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                scalar_rw(&d.op, &mut defs, &mut uses);
                live.minus(&defs);
                live.union(&uses);
            }
            if live != live_in[b] {
                live_in[b] = live;
                changed = true;
            }
        }
    }
    live_in
}

/// R1: the 64-bit operand whose value cannot change the instruction's own-half result while the
/// own `EXEC` is zero (`x & exec`, `~(x & exec)`, `exec & ~x`, `s_and(n1)_saveexec x`).
fn exec_masked_operand(inst: &Inst) -> Option<Operand> {
    let not_exec = |o: Operand| (o != Operand::ExecLo).then_some(o);
    match *inst {
        Inst::Sop2 { op: S2::AndB64 | S2::NandB64, src0, src1, .. } => {
            if src1 == Operand::ExecLo {
                not_exec(src0)
            } else if src0 == Operand::ExecLo {
                not_exec(src1)
            } else {
                None
            }
        }
        Inst::Sop2 { op: S2::Andn2B64, src0: Operand::ExecLo, src1, .. } => not_exec(src1),
        Inst::Sop1 { op: S1::AndSaveExecB64 | S1::AndN1SaveExecB64 | S1::AndN1WrExecB64, src0, .. } => not_exec(src0),
        _ => None,
    }
}

/// An `EXEC` write that may enable lanes of a half whose own `EXEC` is zero (R1). The ones that
/// cannot: `exec &= x`, `exec &= ~x`, `s_and(n1)_saveexec`, `exec = 0`, and compares into `EXEC`
/// (inactive lanes write 0).
fn widens_exec(inst: &Inst) -> bool {
    let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
    scalar_rw(inst, &mut defs, &mut uses);
    if !defs.contains(EXEC_LO) && !defs.contains(EXEC_HI) {
        return false;
    }
    let keeps_zero = match *inst {
        Inst::Sop2 { op: S2::AndB64, sdst: ScalarDst::ExecLo, src0, src1 } => {
            src0 == Operand::ExecLo || src1 == Operand::ExecLo
        }
        Inst::Sop2 { op: S2::Andn2B64, sdst: ScalarDst::ExecLo, src0: Operand::ExecLo, .. } => true,
        Inst::Sop1 { op: S1::AndSaveExecB64 | S1::AndN1SaveExecB64 | S1::AndN1WrExecB64, sdst, .. } => {
            !matches!(sdst, ScalarDst::ExecLo | ScalarDst::ExecHi)
        }
        Inst::Sop1 { op: S1::MovB64, sdst: ScalarDst::ExecLo, src0 } => {
            matches!(src0, Operand::InlineInt(0) | Operand::Literal(0))
        }
        Inst::Vopc { .. } | Inst::Vcmp { .. } => true,
        Inst::Sdwa(ref i) => matches!(i.op, SdwaOp::Vopc(_)),
        Inst::Dpp(ref i) => matches!(i.op, DppOp::Vopc(_)),
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => return widens_exec(inst),
        _ => false,
    };
    !keeps_zero
}

/// Base location of a 64-bit SGPR / `VCC` pair operand.
fn pair_operand_loc(o: Operand) -> Option<u8> {
    match o {
        Operand::Sgpr(n) if n + 1 < SGPR_COUNT => Some(n),
        Operand::VccLo => Some(VCC_LO),
        _ => None,
    }
}

/// Live-in scalar locations of each block for a half arriving in step with the guest (`.0`) and
/// for a half arriving with its own `EXEC` zero (`.1`): the R1 refinement of [`liveness`].
fn exec_masked_liveness(blocks: &[BasicBlock]) -> (Vec<LocSet>, Vec<LocSet>) {
    let n = blocks.len();
    let mut ln = vec![LocSet::default(); n];
    let mut lz = vec![LocSet::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            for zero in [false, true] {
                let live = exec_masked_live_in(&blocks[b], zero, &ln, &lz);
                let slot = if zero { &mut lz[b] } else { &mut ln[b] };
                if live != *slot {
                    *slot = live;
                    changed = true;
                }
            }
        }
    }
    (ln, lz)
}

fn exec_masked_live_in(blk: &BasicBlock, zero: bool, ln: &[LocSet], lz: &[LocSet]) -> LocSet {
    let n = ln.len();
    // The mode each instruction runs in: zero until the first EXEC write that may enable lanes.
    let mut modes = Vec::with_capacity(blk.insts.len());
    let mut z = zero;
    for d in &blk.insts {
        modes.push(z);
        if z && widens_exec(&d.op) {
            z = false;
        }
    }
    let target = blk.branch_target.map(|t| t as usize).filter(|&t| t < n);
    let fall = blk.fallthrough.map(|t| t as usize).filter(|&t| t < n);
    let cond = match blk.insts.last().map(|d| &d.op) {
        Some(Inst::Branch { cond, .. }) => Some(*cond),
        _ => None,
    };
    // (successor, the edge is only taken with the own EXEC zero).
    let mut edges: Vec<(usize, bool)> = Vec::with_capacity(2);
    let (zero_edge, other_edge) = match cond {
        Some(BranchCond::ExecZ) => (target, fall),
        Some(BranchCond::ExecNz) => (fall, target),
        _ => (None, None),
    };
    if matches!(cond, Some(BranchCond::ExecZ | BranchCond::ExecNz)) {
        edges.extend(zero_edge.map(|t| (t, true)));
        // A half with its own EXEC zero never takes the other edge.
        if !z {
            edges.extend(other_edge.map(|t| (t, false)));
        }
    } else {
        edges.extend([target, fall].into_iter().flatten().map(|t| (t, z)));
    }
    let mut live = LocSet::default();
    for (t, zero_edge) in edges {
        live.union(if zero_edge { &lz[t] } else { &ln[t] });
    }
    for (d, &zm) in blk.insts.iter().zip(&modes).rev() {
        let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
        scalar_rw(&d.op, &mut defs, &mut uses);
        if zm && let Some(l) = exec_masked_operand(&d.op).and_then(pair_operand_loc) {
            uses.remove(l);
            uses.remove(l + 1);
        }
        live.minus(&defs);
        live.union(&uses);
    }
    live
}

// ---------------------------------------------------------------------------------------------
// Waterfall recognition

struct Waterfall {
    rfl_pc: u32,
    backedge_pc: u32,
}

fn vop1_rfl(inst: &Inst) -> Option<(u8, u8)> {
    match *inst {
        Inst::Vop1 { op: V1::ReadFirstLaneB32, vdst, src0: Operand::Vgpr(v) }
        | Inst::Vop3Vop1 { op: V1::ReadFirstLaneB32, vdst, src0: Operand::Vgpr(v), clamp: false, abs: false, neg: false }
            if vdst < SGPR_COUNT =>
        {
            Some((vdst, v))
        }
        _ => None,
    }
}

/// `{a, b} == {Sgpr(s), Vgpr(v)}`.
fn same_pair(a: Operand, b: Operand, s: u8, v: u8) -> bool {
    (a == Operand::Sgpr(s) && b == Operand::Vgpr(v)) || (a == Operand::Vgpr(v) && b == Operand::Sgpr(s))
}

/// Integer-equality compare of `sX` and `vY`: `Some(dst)`.
fn eq_compare(inst: &Inst, s: u8, v: u8) -> Option<(ScalarDst, bool)> {
    match *inst {
        Inst::Vcmp { op, dst, src0, src1, abs_mask: 0, neg_mask: 0 }
            if op.pred == VcmpPred::Eq && matches!(op.ty, VcmpType::I32 | VcmpType::U32) && same_pair(src0, src1, s, v) =>
        {
            Some((dst, op.cmpx))
        }
        Inst::Vopc { cmp: hamlet_rdna::CmpOp::Eq, is_float: false, dst, src0, src1, .. } if same_pair(src0, src1, s, v) => {
            Some((dst, false))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// The verifier

/// Why a `HalfReduced` branch may be skipped by one half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Guard {
    /// The half that leaves lockstep has its own `EXEC` zero at the branch.
    ExecZero,
    /// R2: zero test of the mask pair at `m`, copied into `EXEC` on the nonzero side.
    /// `zero_side_exits`: the zero side is the post-dominator itself.
    MustCopy { m: u8, zero_side_exits: bool },
}

struct Verifier<'a> {
    ir: &'a IrModule,
    stage: ShaderStage,
    cfg: Cfg,
    /// Standard liveness (waterfall checks).
    live_in: Vec<LocSet>,
    /// R1 liveness for a half in step with the guest / with its own `EXEC` zero.
    live_step: Vec<LocSet>,
    live_zero: Vec<LocSet>,
    ipdom: Vec<Option<usize>>,
    waterfall_rfl: BTreeSet<u32>,
    waterfall_backedge: BTreeSet<u32>,
    violations: BTreeSet<NarrowViolation>,
    masked: BTreeSet<u32>,
    /// Checks enabled (final pass over the fixpoint states).
    check: bool,
    /// Guarded `HalfReduced` branches found in the final pass (block indices).
    guarded_branches: Vec<(usize, Guard)>,
    /// Block the final pass is stepping through.
    cur_block: usize,
}

impl<'a> Verifier<'a> {
    fn new(ir: &'a IrModule, stage: ShaderStage) -> Self {
        let cfg = Cfg::new(&ir.blocks);
        let live_in = liveness(&ir.blocks, &cfg);
        let (live_step, live_zero) = exec_masked_liveness(&ir.blocks);
        let ipdom = immediate_post_dominators(&cfg);
        Verifier {
            ir,
            stage,
            cfg,
            live_in,
            live_step,
            live_zero,
            ipdom,
            waterfall_rfl: BTreeSet::new(),
            waterfall_backedge: BTreeSet::new(),
            violations: BTreeSet::new(),
            masked: BTreeSet::new(),
            check: false,
            guarded_branches: Vec::new(),
            cur_block: 0,
        }
    }

    fn reject(&mut self, rule: NarrowRule, pc: u32) {
        if self.check {
            self.violations.insert(NarrowViolation { rule, pc });
        }
    }

    fn run(mut self) -> NarrowReport {
        self.find_waterfalls();
        let n = self.ir.blocks.len();
        let mut ins: Vec<Option<State>> = vec![None; n];
        ins[0] = Some(State::entry());
        let mut work: Vec<usize> = vec![0];
        let mut queued = vec![false; n];
        queued[0] = true;
        while let Some(b) = work.pop() {
            queued[b] = false;
            let mut st = ins[b].clone().expect("queued block has a state");
            for d in &self.ir.blocks[b].insts {
                self.step(&mut st, d);
            }
            for &s in &self.cfg.succ[b].clone() {
                let changed = match &mut ins[s] {
                    None => {
                        ins[s] = Some(st.clone());
                        true
                    }
                    Some(cur) => cur.join_from(&st),
                };
                if changed && !queued[s] {
                    queued[s] = true;
                    work.push(s);
                }
            }
        }
        // Final pass with checks on the fixpoint states.
        self.check = true;
        for (b, st) in ins.iter().enumerate() {
            let Some(st) = st else { continue }; // unreachable
            let mut st = st.clone();
            self.cur_block = b;
            for d in &self.ir.blocks[b].insts {
                self.step(&mut st, d);
            }
        }
        for (b, guard) in std::mem::take(&mut self.guarded_branches) {
            self.check_region(b, guard);
        }
        self.check_lds_ordering(&ins);
        let violations: Vec<NarrowViolation> = {
            let mut v: Vec<_> = self.violations.into_iter().collect();
            v.sort_by_key(|x| (x.pc, x.rule));
            v
        };
        let verdict = violations
            .first()
            .map_or(NarrowVerdict::Ok, |v| NarrowVerdict::Reject { rule: v.rule, pc: v.pc });
        NarrowReport { verdict, violations, masked_zero_tests: self.masked }
    }

    // ---- transfer -----------------------------------------------------------------------------

    /// Class of a 32-bit scalar operand.
    fn scalar(&mut self, st: &State, o: Operand, pc: u32) -> SVal {
        match o {
            Operand::ExecZ => self.zero_test(st.pair(EXEC_LO), true, pc),
            Operand::VccZ => self.zero_test(st.pair(VCC_LO), false, pc),
            Operand::InlineInt(-1) | Operand::Literal(0xFFFF_FFFF) => SVal { kind: SKind::Uniform, full: true },
            o => src_loc(o).map_or(UNIFORM, |l| st.get(l)),
        }
    }

    /// Class of a 64-bit scalar operand (`None` = malformed pair operand).
    fn scalar_pair(&self, st: &State, o: Operand) -> Option<Pair> {
        Some(match o {
            Operand::Sgpr(n) if n + 1 < SGPR_COUNT => st.pair(n),
            Operand::VccLo => st.pair(VCC_LO),
            Operand::ExecLo => st.pair(EXEC_LO),
            Operand::InlineInt(-1) => Pair::Uniform { full: true },
            Operand::InlineInt(_) | Operand::InlineFloat(_) | Operand::Literal(_) | Operand::Null => {
                Pair::Uniform { full: false }
            }
            _ => return None,
        })
    }

    fn zero_test(&mut self, p: Pair, of_exec: bool, pc: u32) -> SVal {
        match p {
            Pair::Uniform { .. } => UNIFORM,
            Pair::Mask { .. } => {
                if self.check {
                    self.masked.insert(pc);
                }
                SVal::reduced(of_exec)
            }
            Pair::Reduced { guard } => SVal::reduced(guard),
            Pair::Bad => BAD,
        }
    }

    /// A 32-bit scalar used as plain data (SALU arithmetic): masks reject, `HalfReduced`
    /// propagates.
    fn data32(&mut self, st: &State, o: Operand, pc: u32) -> SVal {
        let v = self.scalar(st, o, pc);
        if matches!(v.kind, SKind::Mask { .. }) {
            self.reject(NarrowRule::LaneMaskConsumer, pc);
            return BAD;
        }
        v
    }

    /// A scalar consumed by a VALU / memory instruction: must be `Uniform`.
    fn need_uniform(&mut self, v: SVal, pc: u32) {
        match v.kind {
            SKind::Uniform => {}
            SKind::Mask { .. } => self.reject(NarrowRule::LaneMaskConsumer, pc),
            SKind::Reduced { .. } => self.reject(NarrowRule::HalfReducedConsumer, pc),
        }
    }

    fn need_uniform_op(&mut self, st: &State, o: Operand, pc: u32) {
        let v = self.scalar(st, o, pc);
        self.need_uniform(v, pc);
    }

    fn need_uniform_range(&mut self, st: &State, base: u8, n: u8, pc: u32) {
        for k in 0..n {
            let v = st.get(base.wrapping_add(k));
            self.need_uniform(v, pc);
        }
    }

    /// A 64-bit lane-mask operand (`v_cndmask` selector, carry-in): `Uniform` or `LaneMask`.
    fn need_mask(&mut self, p: Option<Pair>, pc: u32) {
        match p {
            Some(Pair::Uniform { .. } | Pair::Mask { .. }) => {}
            Some(Pair::Reduced { .. }) => self.reject(NarrowRule::HalfReducedConsumer, pc),
            Some(Pair::Bad) => self.reject(NarrowRule::LaneMaskConsumer, pc),
            None => self.reject(NarrowRule::Unclassified, pc),
        }
    }

    /// Combine plain-data scalar classes (no masks): `HalfReduced` dominates.
    fn combine(vals: &[SVal]) -> SVal {
        let mut out = UNIFORM;
        for v in vals {
            out = match (out.kind, v.kind) {
                (_, SKind::Mask { .. }) => BAD,
                (SKind::Reduced { guard: a }, SKind::Reduced { guard: b }) => SVal::reduced(a && b),
                (SKind::Reduced { guard }, _) | (_, SKind::Reduced { guard }) => SVal::reduced(guard),
                _ => UNIFORM,
            };
        }
        out
    }

    fn write32(&mut self, st: &mut State, d: ScalarDst, v: SVal, pc: u32) {
        let Some(l) = dst_loc(d) else { return };
        st.s[l as usize] = v;
        if l == EXEC_LO || l == EXEC_HI {
            self.exec_written(st, false, pc);
        }
    }

    fn write_loc(st: &mut State, l: u8, v: SVal) {
        st.s[l as usize] = v;
    }

    /// Write a 64-bit value; a malformed destination rejects as `Unclassified`.
    fn write_pair(&mut self, st: &mut State, d: ScalarDst, p: Pair, narrowing: bool, pc: u32) {
        let lo = match d {
            ScalarDst::Null => return,
            ScalarDst::Sgpr(n) if n + 1 < SGPR_COUNT => n,
            ScalarDst::VccLo => VCC_LO,
            ScalarDst::ExecLo => EXEC_LO,
            _ => {
                self.reject(NarrowRule::Unclassified, pc);
                return;
            }
        };
        let (a, b) = p.halves();
        st.s[lo as usize] = a;
        st.s[lo as usize + 1] = b;
        if lo == EXEC_LO {
            self.exec_written(st, narrowing, pc);
        }
    }

    /// After an `EXEC` write: a write that may enable lanes drops every guard, and `EXEC` must
    /// stay a valid lane mask.
    fn exec_written(&mut self, st: &mut State, narrowing: bool, pc: u32) {
        if !narrowing {
            for v in st.s.iter_mut() {
                if let SKind::Reduced { guard: true } = v.kind {
                    v.kind = SKind::Reduced { guard: false };
                }
            }
        }
        match st.pair(EXEC_LO) {
            Pair::Uniform { .. } | Pair::Mask { .. } => {}
            Pair::Reduced { .. } => self.reject(NarrowRule::HalfReducedConsumer, pc),
            Pair::Bad => self.reject(NarrowRule::LaneMaskConsumer, pc),
        }
    }

    fn set_scc(st: &mut State, v: SVal) {
        st.s[SCC as usize] = SVal { full: false, ..v };
    }

    fn write_vgprs_varying(st: &mut State, inst: &Inst) {
        let mut defs = Vec::new();
        vgpr_defs(inst, &mut defs);
        for v in defs {
            st.v[v as usize] = false;
        }
    }

    fn step(&mut self, st: &mut State, d: &DecodedInst) {
        let pc = d.pc_bytes;
        let inst = &d.op;
        match *inst {
            Inst::Nop | Inst::WaitCnt(_) | Inst::Vop3Nop { .. } | Inst::EndPgm | Inst::CodeEnd => {}
            Inst::Barrier | Inst::SetregImm32 { .. } => {}
            Inst::SoppHint { op: SoppHintOp::SendMsg, .. } => {
                if self.stage == ShaderStage::Mesh && crate::is_gs_alloc_req(inst) {
                    if st.get(M0).kind != SKind::Uniform {
                        self.reject(NarrowRule::GsAllocM0, pc);
                    }
                } else {
                    self.reject(NarrowRule::SendMsg, pc);
                }
            }
            Inst::SoppHint { op, .. } => {
                use SoppHintOp::*;
                match op {
                    // Handled above.
                    SendMsg => {}
                    // Wave-local scheduling / mode hints with immediate operands.
                    Sleep | SetPrio | InstPrefetch | Clause | WaitcntDepctr | Wakeup | IcacheInv
                    | IncPerfLevel | DecPerfLevel | TtraceData | RoundMode | DenormMode
                    | TtraceDataImm => {}
                }
            }
            Inst::Branch { cond, .. } => self.branch(st, cond, pc),
            Inst::Sop1 { op, sdst, src0 } => self.sop1(st, op, sdst, src0, pc),
            Inst::Sop2 { op, sdst, src0, src1 } => self.sop2(st, op, sdst, src0, src1, pc),
            Inst::SopkMovI32 { sdst, .. } => self.write32(st, sdst, UNIFORM, pc),
            Inst::Sopk { op, sdst, .. } => {
                if op.is_waitcnt() {
                    return;
                }
                let cur = dst_loc(sdst).map_or(UNIFORM, |l| st.get(l));
                if matches!(cur.kind, SKind::Mask { .. }) {
                    self.reject(NarrowRule::LaneMaskConsumer, pc);
                }
                let cur = Self::combine(&[cur]);
                if op.cmpk().is_some() {
                    Self::set_scc(st, cur);
                } else {
                    let v = if op == ScalarKOp::CmovkI32 { Self::combine(&[cur, st.get(SCC)]) } else { cur };
                    self.write32(st, sdst, v, pc);
                    if op == ScalarKOp::AddkI32 {
                        Self::set_scc(st, v);
                    }
                }
            }
            Inst::Sopc { src0, src1, .. } => {
                let a = self.data32(st, src0, pc);
                let b = self.data32(st, src1, pc);
                Self::set_scc(st, Self::combine(&[a, b]));
            }
            Inst::SopcExt { op, src0, src1 } => self.sopc_ext(st, op, src0, src1, pc),
            Inst::Smem { op, sdst, sbase, soffset, .. } => {
                self.need_uniform_range(st, sbase, if op.is_buffer() { 4 } else { 2 }, pc);
                if let Some(o) = soffset {
                    self.need_uniform_op(st, o, pc);
                }
                if let Some(l) = dst_loc(sdst) {
                    for k in 0..op.dwords() {
                        Self::write_loc(st, l.wrapping_add(k), UNIFORM);
                    }
                    if (EXEC_LO..=EXEC_HI).contains(&l) || (l..l.wrapping_add(op.dwords())).contains(&EXEC_LO) {
                        self.exec_written(st, false, pc);
                    }
                }
            }
            Inst::Vintrp { .. } | Inst::Vop3Interp { .. } => self.reject(NarrowRule::Unclassified, pc),
            _ => self.vector(st, inst, pc),
        }
    }

    fn branch(&mut self, st: &State, cond: BranchCond, pc: u32) {
        let c = match cond {
            BranchCond::Always => return,
            BranchCond::Scc0 | BranchCond::Scc1 => st.get(SCC),
            BranchCond::VccZ | BranchCond::VccNz => self.zero_test(st.pair(VCC_LO), false, pc),
            BranchCond::ExecZ | BranchCond::ExecNz => self.zero_test(st.pair(EXEC_LO), true, pc),
        };
        match c.kind {
            SKind::Uniform => {}
            _ if self.waterfall_backedge.contains(&pc) => {}
            SKind::Reduced { guard: true } => {
                if self.check {
                    self.guarded_branches.push((self.cur_block, Guard::ExecZero));
                }
            }
            _ => {
                if self.check {
                    match self.must_copy_guard(st, cond, pc) {
                        Some(g) => self.guarded_branches.push((self.cur_block, g)),
                        None => self.reject(NarrowRule::HalfReducedBranch, pc),
                    }
                }
            }
        }
    }

    /// R2: the branch at `pc` (last instruction of the current block) zero-tests a `LaneMask`
    /// pair `M` that is copied into `EXEC` on its nonzero side (see the module docs).
    fn must_copy_guard(&self, st: &State, cond: BranchCond, pc: u32) -> Option<Guard> {
        let b = self.cur_block;
        let blk = &self.ir.blocks[b];
        let at = blk.insts.iter().position(|d| d.pc_bytes == pc)?;
        // (M, the branch is taken when M is nonzero)
        let (m, taken_on_nonzero) = match cond {
            BranchCond::VccZ => (VCC_LO, false),
            BranchCond::VccNz => (VCC_LO, true),
            BranchCond::Scc0 | BranchCond::Scc1 => {
                let (j, m, scc_nonzero) = blk.insts[..at].iter().enumerate().rev().find_map(|(j, d)| {
                    let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                    scalar_rw(&d.op, &mut defs, &mut uses);
                    defs.contains(SCC).then(|| scc_zero_test(&d.op).map(|(m, nz)| (j, m, nz)))
                })??;
                // M unchanged between the test and the branch.
                let rewritten = blk.insts[j + 1..at].iter().any(|d| {
                    let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                    scalar_rw(&d.op, &mut defs, &mut uses);
                    defs.contains(m) || defs.contains(m + 1)
                });
                if rewritten {
                    return None;
                }
                (m, (cond == BranchCond::Scc1) == scc_nonzero)
            }
            BranchCond::Always | BranchCond::ExecZ | BranchCond::ExecNz => return None,
        };
        if !matches!(st.pair(m), Pair::Mask { .. }) {
            return None;
        }
        let target = blk.branch_target? as usize;
        let fall = blk.fallthrough? as usize;
        let (nonzero, zero) = if taken_on_nonzero { (target, fall) } else { (fall, target) };
        if !self.copies_into_exec(nonzero, m) {
            return None;
        }
        let zero_side_exits = self.ipdom[b] == Some(zero);
        if !zero_side_exits && !self.copies_into_exec(zero, m) {
            return None;
        }
        Some(Guard::MustCopy { m, zero_side_exits })
    }

    /// Every path from block `start` runs `s_mov_b64 exec, M` before any other `EXEC` access and
    /// before any write of `M` (R2; reads of `M` before the copy are allowed, see the module docs).
    fn copies_into_exec(&self, start: usize, m: u8) -> bool {
        // 0 = unvisited, 1 = on the current path, 2 = every path copies.
        let mut mark = vec![0u8; self.ir.blocks.len()];
        let mut stack: Vec<(usize, usize)> = Vec::new(); // (block, next successor index)
        let enter = |b: usize, mark: &mut Vec<u8>| -> Option<bool> {
            // Some(true): copied in this block; Some(false): fails; None: continue to successors.
            match mark[b] {
                1 => return Some(false), // a cycle with no copy
                2 => return Some(true),
                _ => {}
            }
            for d in &self.ir.blocks[b].insts {
                if let Inst::Sop1 { op: S1::MovB64, sdst: ScalarDst::ExecLo, src0 } = d.op
                    && pair_operand_loc(src0) == Some(m)
                {
                    mark[b] = 2;
                    return Some(true);
                }
                let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                scalar_rw(&d.op, &mut defs, &mut uses);
                let exec = |s: &LocSet| s.contains(EXEC_LO) || s.contains(EXEC_HI);
                if exec(&defs) || exec(&uses) || defs.contains(m) || defs.contains(m + 1) {
                    return Some(false);
                }
            }
            if self.cfg.succ[b].is_empty() {
                return Some(false);
            }
            mark[b] = 1;
            None
        };
        match enter(start, &mut mark) {
            Some(r) => return r,
            None => stack.push((start, 0)),
        }
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            let Some(&s) = self.cfg.succ[b].get(*i) else {
                mark[b] = 2;
                stack.pop();
                continue;
            };
            *i += 1;
            match enter(s, &mut mark) {
                Some(true) => {}
                Some(false) => return false,
                None => stack.push((s, 0)),
            }
        }
        true
    }

    fn sop1(&mut self, st: &mut State, op: S1, sdst: ScalarDst, src0: Operand, pc: u32) {
        use S1::*;
        if op.is_saveexec() {
            if op.is_exec_b32() {
                self.reject(NarrowRule::Unclassified, pc);
                return;
            }
            let src = self.scalar_pair(st, src0);
            self.need_mask(src, pc);
            let src = src.unwrap_or(Pair::Bad);
            let old = st.pair(EXEC_LO);
            let new = old.join(src);
            let narrowing = matches!(op, AndSaveExecB64 | AndN1SaveExecB64 | AndN1WrExecB64);
            if !op.is_wrexec() {
                self.write_pair(st, sdst, old, false, pc);
            }
            self.write_pair(st, ScalarDst::ExecLo, new, narrowing, pc);
            if op.is_wrexec() {
                self.write_pair(st, sdst, new, false, pc);
            }
            let scc = self.zero_test(st.pair(EXEC_LO), true, pc);
            Self::set_scc(st, scc);
            return;
        }
        match op {
            MovB32 => {
                let v = self.scalar(st, src0, pc);
                self.write32(st, sdst, v, pc);
            }
            MovB64 => {
                let Some(p) = self.scalar_pair(st, src0) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                self.write_pair(st, sdst, p, false, pc);
            }
            NotB64 | WqmB64 => {
                let Some(p) = self.scalar_pair(st, src0) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                if p == Pair::Bad {
                    self.reject(NarrowRule::LaneMaskConsumer, pc);
                }
                let r = match p {
                    Pair::Uniform { full } => Pair::Uniform { full: op == WqmB64 && full },
                    Pair::Mask { full } => Pair::Mask { full: op == WqmB64 && full },
                    p => p,
                };
                self.write_pair(st, sdst, r, false, pc);
                let scc = self.zero_test(r, false, pc);
                Self::set_scc(st, scc);
            }
            CmovB64 => {
                let p = self.scalar_pair(st, src0);
                let cur = match sdst {
                    ScalarDst::Sgpr(n) if n + 1 < SGPR_COUNT => Some(st.pair(n)),
                    ScalarDst::VccLo => Some(st.pair(VCC_LO)),
                    ScalarDst::ExecLo => Some(st.pair(EXEC_LO)),
                    _ => None,
                };
                let (Some(p), Some(cur)) = (p, cur) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                let r = self.select_pair(st.get(SCC), p, cur);
                self.write_pair(st, sdst, r, false, pc);
            }
            Bcnt0I32B64 | Bcnt1I32B64 | Ff0I32B64 | Ff1I32B64 | FlbitI32B64 | FlbitI32I64 | BrevB64
            | QuadmaskB64 | Bitset0B64 | Bitset1B64 => {
                let Some(p) = self.scalar_pair(st, src0) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                let mut v = match p {
                    Pair::Uniform { .. } => UNIFORM,
                    Pair::Reduced { guard } => SVal::reduced(guard),
                    Pair::Mask { .. } | Pair::Bad => {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                        BAD
                    }
                };
                if matches!(op, Bitset0B64 | Bitset1B64) {
                    // Reads and partially rewrites the destination pair.
                    let cur = match sdst {
                        ScalarDst::Sgpr(n) if n + 1 < SGPR_COUNT => st.pair(n),
                        _ => Pair::Bad,
                    };
                    if matches!(cur, Pair::Mask { .. } | Pair::Bad) {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                    }
                    let c = match cur {
                        Pair::Uniform { .. } => UNIFORM,
                        Pair::Reduced { guard } => SVal::reduced(guard),
                        _ => BAD,
                    };
                    v = Self::combine(&[v, c]);
                }
                let (dw, _) = op.widths();
                if dw == 2 {
                    let p = match v.kind {
                        SKind::Uniform => Pair::Uniform { full: false },
                        SKind::Reduced { guard } => Pair::Reduced { guard },
                        SKind::Mask { .. } => Pair::Bad,
                    };
                    self.write_pair(st, sdst, p, false, pc);
                } else {
                    self.write32(st, sdst, v, pc);
                }
                if sop1_writes_scc(op) {
                    Self::set_scc(st, v);
                }
            }
            GetPcB64 => self.write_pair(st, sdst, Pair::Uniform { full: false }, false, pc),
            SetPcB64 | SwapPcB64 => self.reject(NarrowRule::Unclassified, pc),
            BitreplicateB64B32 => {
                let v = self.data32(st, src0, pc);
                let p = match v.kind {
                    SKind::Reduced { guard } => Pair::Reduced { guard },
                    _ => Pair::Uniform { full: false },
                };
                self.write_pair(st, sdst, p, false, pc);
            }
            NotB32 => {
                // Lane-separable on a 32-bit mask half.
                let v = self.scalar(st, src0, pc);
                let r = match v.kind {
                    SKind::Mask { hi } => SVal::mask(hi, false),
                    _ => SVal { full: false, ..v },
                };
                self.write32(st, sdst, r, pc);
                Self::set_scc(st, if matches!(r.kind, SKind::Mask { .. }) { BAD } else { r });
            }
            CmovB32 => {
                let a = self.scalar(st, src0, pc);
                let cur = dst_loc(sdst).map_or(UNIFORM, |l| st.get(l));
                let r = self.select32(st.get(SCC), a, cur, pc);
                self.write32(st, sdst, r, pc);
            }
            Bcnt0I32B32 | Bcnt1I32B32 | Ff0I32B32 | Ff1I32B32 | FlbitI32B32 | FlbitI32 | BrevB32
            | SextI32I16 | SextI32I8 | AbsI32 | WqmB32 | QuadmaskB32 | Bitset0B32 | Bitset1B32 => {
                let mut v = self.data32(st, src0, pc);
                if matches!(op, Bitset0B32 | Bitset1B32) {
                    let cur = dst_loc(sdst).map_or(UNIFORM, |l| st.get(l));
                    if matches!(cur.kind, SKind::Mask { .. }) {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                    }
                    v = Self::combine(&[v, cur]);
                }
                let v = Self::combine(&[v]);
                self.write32(st, sdst, v, pc);
                if sop1_writes_scc(op) {
                    Self::set_scc(st, v);
                }
            }
            _ => self.reject(NarrowRule::Unclassified, pc),
        }
    }

    /// `scc ? a : b` for 64-bit values.
    fn select_pair(&mut self, scc: SVal, a: Pair, b: Pair) -> Pair {
        match scc.kind {
            SKind::Uniform => {
                let j = a.join(b);
                match (a, b, j) {
                    (Pair::Uniform { full: fa }, Pair::Uniform { full: fb }, _) => Pair::Uniform { full: fa && fb },
                    (_, _, Pair::Mask { .. }) => Pair::Mask { full: a.full() && b.full() },
                    _ => j,
                }
            }
            SKind::Reduced { guard } => match a.join(b) {
                Pair::Uniform { .. } => Pair::Reduced { guard },
                Pair::Reduced { guard: g } => Pair::Reduced { guard: guard && g },
                _ => Pair::Reduced { guard: false },
            },
            SKind::Mask { .. } => Pair::Bad,
        }
    }

    /// `scc ? a : b` for 32-bit values (mask halves pass through under a uniform SCC).
    fn select32(&mut self, scc: SVal, a: SVal, b: SVal, pc: u32) -> SVal {
        match scc.kind {
            SKind::Uniform => match (a.kind, b.kind) {
                (SKind::Mask { hi: x }, SKind::Mask { hi: y }) if x != y => {
                    self.reject(NarrowRule::LaneMaskConsumer, pc);
                    BAD
                }
                _ => {
                    let j = a.join(b);
                    SVal { full: a.full && b.full && !matches!(j.kind, SKind::Reduced { .. }), ..j }
                }
            },
            SKind::Reduced { guard } => match Self::combine(&[a, b]) {
                SVal { kind: SKind::Uniform, .. } => SVal::reduced(guard),
                SVal { kind: SKind::Reduced { guard: g }, .. } => SVal::reduced(guard && g),
                _ => BAD,
            },
            SKind::Mask { .. } => BAD,
        }
    }

    fn sop2(&mut self, st: &mut State, op: S2, sdst: ScalarDst, src0: Operand, src1: Operand, pc: u32) {
        use S2::*;
        match op {
            AndB64 | OrB64 | XorB64 | Andn2B64 | Orn2B64 | NandB64 | NorB64 | XnorB64 => {
                let (Some(a), Some(b)) = (self.scalar_pair(st, src0), self.scalar_pair(st, src1)) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                if a == Pair::Bad || b == Pair::Bad {
                    self.reject(NarrowRule::LaneMaskConsumer, pc);
                }
                let mut r = a.join(b);
                // Known all-ones results.
                let full = match op {
                    AndB64 => a.full() && b.full(),
                    OrB64 => a.full() || b.full(),
                    Orn2B64 => a.full(),
                    _ => false,
                };
                r = match r {
                    Pair::Uniform { .. } => Pair::Uniform { full },
                    Pair::Mask { .. } => Pair::Mask { full },
                    r => r,
                };
                let narrowing = sdst == ScalarDst::ExecLo
                    && match op {
                        AndB64 => src0 == Operand::ExecLo || src1 == Operand::ExecLo,
                        Andn2B64 => src0 == Operand::ExecLo,
                        _ => false,
                    };
                self.write_pair(st, sdst, r, narrowing, pc);
                let of_exec = sdst == ScalarDst::ExecLo;
                let scc = self.zero_test(r, of_exec, pc);
                Self::set_scc(st, scc);
            }
            CselectB64 => {
                let (Some(a), Some(b)) = (self.scalar_pair(st, src0), self.scalar_pair(st, src1)) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                if a == Pair::Bad || b == Pair::Bad {
                    self.reject(NarrowRule::LaneMaskConsumer, pc);
                }
                let r = self.select_pair(st.get(SCC), a, b);
                self.write_pair(st, sdst, r, false, pc);
            }
            LshlB64 | LshrB64 | AshrI64 | BfeU64 | BfeI64 => {
                let Some(a) = self.scalar_pair(st, src0) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                let b = self.data32(st, src1, pc);
                let av = match a {
                    Pair::Uniform { .. } => UNIFORM,
                    Pair::Reduced { guard } => SVal::reduced(guard),
                    Pair::Mask { .. } | Pair::Bad => {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                        BAD
                    }
                };
                let v = Self::combine(&[av, b]);
                let p = match v.kind {
                    SKind::Uniform => Pair::Uniform { full: false },
                    SKind::Reduced { guard } => Pair::Reduced { guard },
                    SKind::Mask { .. } => Pair::Bad,
                };
                self.write_pair(st, sdst, p, false, pc);
                Self::set_scc(st, v);
            }
            BfmB64 => {
                let a = self.data32(st, src0, pc);
                let b = self.data32(st, src1, pc);
                let v = Self::combine(&[a, b]);
                let p = match v.kind {
                    SKind::Reduced { guard } => Pair::Reduced { guard },
                    _ => Pair::Uniform { full: false },
                };
                self.write_pair(st, sdst, p, false, pc);
            }
            AndB32 | OrB32 | XorB32 | Andn2B32 | Orn2B32 | NandB32 | NorB32 | XnorB32 => {
                // Lane-separable on 32-bit mask halves of the same lanes.
                let a = self.scalar(st, src0, pc);
                let b = self.scalar(st, src1, pc);
                let r = match (a.kind, b.kind) {
                    (SKind::Mask { hi: x }, SKind::Mask { hi: y }) if x != y => {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                        BAD
                    }
                    (SKind::Mask { hi }, SKind::Mask { .. } | SKind::Uniform)
                    | (SKind::Uniform, SKind::Mask { hi }) => SVal::mask(hi, false),
                    (SKind::Mask { .. }, SKind::Reduced { .. }) | (SKind::Reduced { .. }, SKind::Mask { .. }) => BAD,
                    _ => {
                        let full = match op {
                            AndB32 => a.full && b.full,
                            OrB32 => a.full || b.full,
                            _ => false,
                        };
                        SVal { full, ..Self::combine(&[a, b]) }
                    }
                };
                self.write32(st, sdst, r, pc);
                // A zero test of a single mask half is not an own-half test for both halves.
                Self::set_scc(st, if matches!(r.kind, SKind::Mask { .. }) { BAD } else { r });
            }
            CselectB32 => {
                let a = self.scalar(st, src0, pc);
                let b = self.scalar(st, src1, pc);
                let r = self.select32(st.get(SCC), a, b, pc);
                self.write32(st, sdst, r, pc);
            }
            AddU32 | SubU32 | AddI32 | SubI32 | AddcU32 | LshlB32 | LshrB32 | AshrI32 | MulI32
            | SubbU32 | MinI32 | MinU32 | MaxI32 | MaxU32 | BfeU32 | BfeI32 | BfmB32 | MulHiU32
            | MulHiI32 | AbsdiffI32 | Lshl1AddU32 | Lshl2AddU32 | Lshl3AddU32 | Lshl4AddU32
            | PackLlB32B16 | PackLhB32B16 | PackHhB32B16 => {
                let a = self.data32(st, src0, pc);
                let b = self.data32(st, src1, pc);
                let mut parts = vec![a, b];
                if sop2_reads_scc(op) {
                    parts.push(st.get(SCC));
                }
                let v = Self::combine(&parts);
                self.write32(st, sdst, v, pc);
                if sop2_writes_scc(op) {
                    Self::set_scc(st, v);
                }
            }
        }
    }

    fn sopc_ext(&mut self, st: &mut State, op: ScalarCmpExtOp, src0: Operand, src1: Operand, pc: u32) {
        use ScalarCmpExtOp::*;
        let v = match op {
            Bitcmp0B32 | Bitcmp1B32 => {
                let a = self.data32(st, src0, pc);
                let b = self.data32(st, src1, pc);
                Self::combine(&[a, b])
            }
            Bitcmp0B64 | Bitcmp1B64 => {
                let b = self.data32(st, src1, pc);
                let a = match self.scalar_pair(st, src0) {
                    Some(Pair::Uniform { .. }) => UNIFORM,
                    Some(Pair::Reduced { guard }) => SVal::reduced(guard),
                    Some(_) => {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                        BAD
                    }
                    None => {
                        self.reject(NarrowRule::Unclassified, pc);
                        BAD
                    }
                };
                Self::combine(&[a, b])
            }
            CmpEqU64 | CmpLgU64 => {
                let (Some(a), Some(b)) = (self.scalar_pair(st, src0), self.scalar_pair(st, src1)) else {
                    self.reject(NarrowRule::Unclassified, pc);
                    return;
                };
                let is_zero = |o: Operand| matches!(o, Operand::InlineInt(0) | Operand::Null | Operand::Literal(0));
                match (a, b) {
                    (Pair::Mask { .. }, _) if is_zero(src1) => self.zero_test(a, src0 == Operand::ExecLo, pc),
                    (_, Pair::Mask { .. }) if is_zero(src0) => self.zero_test(b, src1 == Operand::ExecLo, pc),
                    (Pair::Mask { .. } | Pair::Bad, _) | (_, Pair::Mask { .. } | Pair::Bad) => {
                        self.reject(NarrowRule::LaneMaskConsumer, pc);
                        BAD
                    }
                    (Pair::Reduced { guard: x }, Pair::Reduced { guard: y }) => SVal::reduced(x && y),
                    (Pair::Reduced { guard }, _) | (_, Pair::Reduced { guard }) => SVal::reduced(guard),
                    _ => UNIFORM,
                }
            }
        };
        Self::set_scc(st, v);
    }

    /// Scalar operand of a VALU op used as per-lane data.
    fn valu_src(&mut self, st: &State, o: Operand, pc: u32) -> bool {
        match o {
            Operand::Vgpr(v) => st.v[v as usize],
            o => {
                self.need_uniform_op(st, o, pc);
                true
            }
        }
    }

    /// 64-bit VALU data source (`f64` / `i64` compares).
    fn valu_src64(&mut self, st: &State, o: Operand, pc: u32) -> bool {
        match o {
            Operand::Vgpr(v) => st.v[v as usize] && st.v[v.wrapping_add(1) as usize],
            o => {
                match self.scalar_pair(st, o) {
                    Some(Pair::Uniform { .. }) => {}
                    Some(Pair::Reduced { .. }) => self.reject(NarrowRule::HalfReducedConsumer, pc),
                    Some(_) => self.reject(NarrowRule::LaneMaskConsumer, pc),
                    None => self.need_uniform_op(st, o, pc),
                }
                true
            }
        }
    }

    fn write_mask_dst(&mut self, st: &mut State, d: ScalarDst, narrowing: bool, pc: u32) {
        self.write_pair(st, d, Pair::Mask { full: false }, narrowing, pc);
    }

    fn vector(&mut self, st: &mut State, inst: &Inst, pc: u32) {
        // `Some(true)` = the single written VGPR is Uniform if every source is.
        let mut uniform_result: Option<bool> = None;
        match *inst {
            Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => match op {
                V1::Nop => return,
                V1::ReadFirstLaneB32 => {
                    let ok = match src0 {
                        Operand::Vgpr(v) => st.v[v as usize] || self.waterfall_rfl.contains(&pc),
                        o => {
                            let v = self.scalar(st, o, pc);
                            v.kind == SKind::Uniform
                        }
                    };
                    if !ok {
                        self.reject(NarrowRule::ReadFirstLane, pc);
                    }
                    let v = if ok { UNIFORM } else { BAD };
                    self.write32(st, ScalarDst::from_code(0, vdst).unwrap_or(ScalarDst::Null), v, pc);
                    return;
                }
                V1::SwapB32 => {
                    self.valu_src(st, src0, pc);
                }
                op => {
                    let u = self.valu_src(st, src0, pc);
                    uniform_result = Some(u && v1_per_lane(op) == Some(true));
                }
            },
            Inst::Vop2 { op, src0, vsrc1, .. } => {
                let a = self.valu_src(st, src0, pc);
                if op == V2::CndmaskB32 {
                    let p = Some(st.pair(VCC_LO));
                    self.need_mask(p, pc);
                } else {
                    uniform_result = Some(a && st.v[vsrc1 as usize] && v2_per_lane(op) == Some(true));
                }
            }
            Inst::Vop3Vop2 { op, src0, src1, src2, .. } => {
                let a = self.valu_src(st, src0, pc);
                let b = self.valu_src(st, src1, pc);
                if op == V2::CndmaskB32 {
                    let p = self.scalar_pair(st, src2);
                    self.need_mask(p, pc);
                } else if op.is_accumulate() {
                    self.valu_src(st, src2, pc);
                } else {
                    uniform_result = Some(a && b && v2_per_lane(op) == Some(true));
                }
            }
            Inst::Vop3 { op, vdst, src0, src1, src2, .. } => match op {
                V3::ReadLaneB32 => {
                    let ok_src = matches!(src0, Operand::Vgpr(v) if st.v[v as usize]);
                    let sel = self.scalar(st, src1, pc);
                    if !ok_src || sel.kind != SKind::Uniform {
                        self.reject(NarrowRule::ReadLane, pc);
                    }
                    let v = if ok_src && sel.kind == SKind::Uniform { UNIFORM } else { BAD };
                    self.write32(st, ScalarDst::from_code(0, vdst).unwrap_or(ScalarDst::Null), v, pc);
                    return;
                }
                V3::WritelaneB32 => {
                    let val = self.scalar(st, src0, pc);
                    let sel = self.scalar(st, src1, pc);
                    if src_loc(src0).is_none() && !matches!(src0, Operand::InlineInt(_) | Operand::InlineFloat(_) | Operand::Literal(_))
                        || val.kind != SKind::Uniform
                        || sel.kind != SKind::Uniform
                    {
                        self.reject(NarrowRule::WriteLane, pc);
                    }
                }
                V3::MbcntLoU32B32 | V3::MbcntHiU32B32 => {
                    if !matches!(src0, Operand::InlineInt(-1) | Operand::Literal(0xFFFF_FFFF)) {
                        self.reject(NarrowRule::Mbcnt, pc);
                    }
                    self.valu_src(st, src1, pc);
                }
                V3::LshlrevB64 | V3::LshrrevB64 | V3::AshrrevI64 => {
                    self.valu_src(st, src0, pc);
                    self.valu_src64(st, src1, pc);
                }
                op => {
                    let (three, uniform) = v3_per_lane(op);
                    let a = self.valu_src(st, src0, pc);
                    let b = self.valu_src(st, src1, pc);
                    let c = !three || self.valu_src(st, src2, pc);
                    uniform_result =
                        Some(a && b && c && uniform && op.has_32bit_result() && !op.takes_op_sel());
                }
            },
            Inst::Vop2K { op, src0, vsrc1, .. } => {
                use hamlet_rdna::Vop2KOp::*;
                let a = self.valu_src(st, src0, pc);
                let full = match op {
                    MadmkF32 | MadakF32 | FmamkF32 | FmaakF32 => true,
                    FmamkF16 | FmaakF16 => false,
                };
                uniform_result = Some(a && st.v[vsrc1 as usize] && full);
            }
            Inst::Vop3p { op, src0, src1, src2, .. } => {
                use hamlet_rdna::Vop3pOp::*;
                self.valu_src(st, src0, pc);
                self.valu_src(st, src1, pc);
                let three = match op {
                    PkMadI16 | PkMadU16 | PkFmaF16 | FmaMixF32 | FmaMixloF16 | FmaMixhiF16 => true,
                    PkMulLoU16 | PkAddI16 | PkSubI16 | PkLshlrevB16 | PkLshrrevB16 | PkAshrrevI16
                    | PkMaxI16 | PkMinI16 | PkAddU16 | PkSubU16 | PkMaxU16 | PkMinU16 | PkAddF16
                    | PkMulF16 | PkMinF16 | PkMaxF16 => false,
                };
                if three {
                    self.valu_src(st, src2, pc);
                }
            }
            Inst::VopCarry { sdst, src0, src1, carry_in, .. } => {
                self.valu_src(st, src0, pc);
                self.valu_src(st, src1, pc);
                if let Some(c) = carry_in {
                    let p = self.scalar_pair(st, c);
                    self.need_mask(p, pc);
                }
                self.write_mask_dst(st, sdst, false, pc);
            }
            Inst::Permlane { src0, src1, src2, .. } => {
                self.valu_src(st, src0, pc);
                for o in [src1, src2] {
                    self.need_uniform_op(st, o, pc);
                }
            }
            Inst::Vopc { dst, src0, src1, .. } => {
                self.valu_src(st, src0, pc);
                self.valu_src(st, src1, pc);
                let narrowing = dst == ScalarDst::ExecLo;
                self.write_mask_dst(st, dst, narrowing, pc);
            }
            Inst::Vcmp { op, dst, src0, src1, .. } => {
                if op.ty.dwords() == 2 {
                    self.valu_src64(st, src0, pc);
                    self.valu_src64(st, src1, pc);
                } else {
                    self.valu_src(st, src0, pc);
                    self.valu_src(st, src1, pc);
                }
                let dst = if op.cmpx { ScalarDst::ExecLo } else { dst };
                self.write_mask_dst(st, dst, dst == ScalarDst::ExecLo, pc);
            }
            Inst::Sdwa(ref i) => {
                self.valu_src(st, i.src0.operand, pc);
                if let Some(s) = &i.src1 {
                    self.valu_src(st, s.operand, pc);
                }
                match i.op {
                    SdwaOp::Vopc(op) => {
                        let dst = if op.cmpx { ScalarDst::ExecLo } else { i.sdst };
                        self.write_mask_dst(st, dst, dst == ScalarDst::ExecLo, pc);
                    }
                    SdwaOp::Carry(_) => {
                        let p = Some(st.pair(VCC_LO));
                        self.need_mask(p, pc);
                        self.write_mask_dst(st, ScalarDst::VccLo, false, pc);
                    }
                    SdwaOp::Vop2(V2::CndmaskB32) => {
                        let p = Some(st.pair(VCC_LO));
                        self.need_mask(p, pc);
                    }
                    SdwaOp::Vop1(op) => {
                        if v1_per_lane(op).is_none() {
                            self.reject(NarrowRule::Unclassified, pc);
                        }
                    }
                    SdwaOp::Vop2(op) => {
                        if v2_per_lane(op).is_none() {
                            self.reject(NarrowRule::Unclassified, pc);
                        }
                    }
                }
            }
            Inst::Dpp(ref i) => {
                let row_local = match i.ctrl {
                    DppCtrl::Dpp8 { .. } => true,
                    DppCtrl::Dpp16 { dpp_ctrl, .. } => matches!(
                        dpp_ctrl,
                        0x000..=0x0FF | 0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x15F | 0x160..=0x16F
                    ),
                };
                if !row_local {
                    self.reject(NarrowRule::CrossHalfLane, pc);
                }
                match i.op {
                    DppOp::Vopc(op) => {
                        let dst = if op.cmpx { ScalarDst::ExecLo } else { ScalarDst::VccLo };
                        self.write_mask_dst(st, dst, dst == ScalarDst::ExecLo, pc);
                    }
                    DppOp::Carry(_) => {
                        let p = Some(st.pair(VCC_LO));
                        self.need_mask(p, pc);
                        self.write_mask_dst(st, ScalarDst::VccLo, false, pc);
                    }
                    DppOp::Vop2(V2::CndmaskB32) => {
                        let p = Some(st.pair(VCC_LO));
                        self.need_mask(p, pc);
                    }
                    DppOp::Vop1(op) => {
                        if v1_per_lane(op).is_none() {
                            self.reject(NarrowRule::Unclassified, pc);
                        }
                    }
                    DppOp::Vop2(op) => {
                        if v2_per_lane(op).is_none() {
                            self.reject(NarrowRule::Unclassified, pc);
                        }
                    }
                }
            }
            // Memory instructions: every op is a per-lane access (or a per-lane image / BVH query)
            // whose only wave-level inputs are the scalar address / descriptor operands checked
            // here; LDS ordering is checked separately.
            Inst::Global { saddr, .. } => {
                if let Some(s) = saddr {
                    self.need_uniform_range(st, s, 2, pc);
                }
            }
            Inst::Mubuf { srsrc, soffset, .. }
            | Inst::Mtbuf { srsrc, soffset, .. }
            | Inst::MubufAtomic { srsrc, soffset, .. } => {
                self.need_uniform_range(st, srsrc, 4, pc);
                if let Some(o) = soffset {
                    self.need_uniform_op(st, o, pc);
                }
            }
            Inst::Mimg(ref m) => {
                self.need_uniform_range(st, m.srsrc, if m.op.is_bvh() || m.r128 { 4 } else { 8 }, pc);
                if m.op.uses_sampler() {
                    self.need_uniform_range(st, m.ssamp, 4, pc);
                }
            }
            Inst::ImageBvh64IntersectRay { srsrc, .. } => {
                self.need_uniform_range(st, srsrc.wrapping_mul(4), 4, pc);
            }
            Inst::Ds { op, .. } => {
                use DsOp::*;
                match op {
                    BpermuteB32 => self.reject(NarrowRule::CrossHalfLane, pc),
                    Append => self.reject(NarrowRule::DsAppend, pc),
                    // `ds_swizzle` never crosses a 32-lane group.
                    SwizzleB32 => {}
                    WriteB32 | ReadB32 | AddU32 | AddRtnU32 | MaxI32 | MinU32 | MaxU32 | AndB32
                    | OrB32 | WriteB16 | SubRtnU32 | WrxchgRtnB32 | ReadU16 | ReadU16D16
                    | ReadU16D16Hi | WriteB64 | ReadB64 | WriteB96 | ReadB96 | WriteB128 | ReadB128 => {}
                }
            }
            Inst::Ds2 { .. } | Inst::Exp { .. } => {}
            Inst::Vop3Omod { inst: ref inner, .. } | Inst::Vop3OpSel { inst: ref inner, .. } => {
                // Same operands as the inner form; modifiers never make a result uniform.
                self.vector(st, inner, pc);
                Self::write_vgprs_varying(st, inner);
                return;
            }
            _ => {
                self.reject(NarrowRule::Unclassified, pc);
                return;
            }
        }
        let exec_full = st.exec_full();
        let mut defs = Vec::new();
        vgpr_defs(inst, &mut defs);
        match (uniform_result, defs.as_slice()) {
            (Some(true), [v]) if exec_full => st.v[*v as usize] = true,
            _ => {
                for v in defs {
                    st.v[v as usize] = false;
                }
            }
        }
    }

    // ---- HalfReduced branch regions -------------------------------------------------------

    fn check_region(&mut self, b: usize, guard: Guard) {
        let stop = self.ipdom[b];
        let inr = region(&self.cfg, b, stop);
        // The half that skipped the region reaches the post-dominator with its own EXEC zero (R1),
        // except a must-copy branch's half that falls straight to it: its own EXEC is the one at
        // the branch, so it is compared like any other location.
        let exec_free = !matches!(guard, Guard::MustCopy { zero_side_exits: true, .. });
        let live_exit = match stop {
            None => LocSet::default(),
            Some(s) if exec_free => self.live_zero[s],
            Some(s) => self.live_step[s],
        };
        let blocks = &self.ir.blocks;
        let mut found: Vec<NarrowViolation> = Vec::new();
        for (i, blk) in blocks.iter().enumerate() {
            if !inr[i] {
                continue;
            }
            for d in &blk.insts {
                if is_scalar_side_effect(&d.op) {
                    found.push(NarrowViolation { rule: NarrowRule::SkippedRegionSideEffect, pc: d.pc_bytes });
                }
                let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                scalar_rw(&d.op, &mut defs, &mut uses);
                if exec_free {
                    defs.remove(EXEC_LO);
                    defs.remove(EXEC_HI);
                }
                if defs.intersects(&live_exit).is_some() {
                    found.push(NarrowViolation { rule: NarrowRule::SkippedRegionScalarDef, pc: d.pc_bytes });
                }
            }
        }
        found.extend(self.exec_zero_violations(b, &inr, guard));
        for v in found {
            self.violations.insert(v);
        }
    }

    /// Every `EXEC` write inside the region must keep the skipped half's `EXEC` zero.
    fn exec_zero_violations(&self, b: usize, inr: &[bool], guard: Guard) -> Vec<NarrowViolation> {
        let blocks = &self.ir.blocks;
        let mut entry = LocSet::default();
        match guard {
            Guard::ExecZero => {
                // Entry facts: EXEC and its must-copies at the end of the branch block.
                entry.insert(EXEC_LO);
                entry.insert(EXEC_HI);
                for d in &blocks[b].insts {
                    let mut z = entry;
                    zero_step(&mut z, &d.op, true);
                    entry = z;
                }
                entry.insert(EXEC_LO);
                entry.insert(EXEC_HI);
            }
            // R2: the half's own M is zero.
            Guard::MustCopy { m, .. } => {
                entry.insert(m);
                entry.insert(m + 1);
            }
        }
        let n = blocks.len();
        let mut ins: Vec<Option<LocSet>> = vec![None; n];
        let mut work = Vec::new();
        for &s in &self.cfg.succ[b] {
            if inr[s] {
                ins[s] = Some(entry);
                work.push(s);
            }
        }
        let mut out = Vec::new();
        // Facts only shrink (intersection at joins), so this terminates.
        while let Some(x) = work.pop() {
            let mut z = ins[x].expect("queued");
            for d in &blocks[x].insts {
                zero_step(&mut z, &d.op, false);
            }
            for &s in &self.cfg.succ[x] {
                if !inr[s] {
                    continue;
                }
                let changed = match &mut ins[s] {
                    None => {
                        ins[s] = Some(z);
                        true
                    }
                    Some(cur) => {
                        let mut m = *cur;
                        for i in 0..4 {
                            m.0[i] &= z.0[i];
                        }
                        let ch = m != *cur;
                        *cur = m;
                        ch
                    }
                };
                if changed {
                    work.push(s);
                }
            }
        }
        for (i, blk) in blocks.iter().enumerate() {
            let Some(mut z) = ins[i] else { continue };
            for d in &blk.insts {
                let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                scalar_rw(&d.op, &mut defs, &mut uses);
                zero_step(&mut z, &d.op, false);
                if (defs.contains(EXEC_LO) || defs.contains(EXEC_HI)) && !(z.contains(EXEC_LO) && z.contains(EXEC_HI)) {
                    out.push(NarrowViolation { rule: NarrowRule::SkippedRegionExecWrite, pc: d.pc_bytes });
                }
            }
        }
        out
    }

    // ---- waterfall loops ------------------------------------------------------------------

    fn find_waterfalls(&mut self) {
        let blocks = &self.ir.blocks;
        let candidates: Vec<usize> = (0..blocks.len())
            .filter(|&h| blocks[h].insts.first().is_some_and(|d| vop1_rfl(&d.op).is_some()))
            .collect();
        if candidates.is_empty() {
            return;
        }
        let dom = dominators(&self.cfg);
        let mut found = Vec::new();
        let mut errors = Vec::new();
        for h in candidates {
            if let Some(w) = self.waterfall_at(h, &dom, &mut errors) {
                found.push(w);
            }
        }
        for w in found {
            self.waterfall_rfl.insert(w.rfl_pc);
            self.waterfall_backedge.insert(w.backedge_pc);
        }
        self.violations.extend(errors);
    }

    /// Recognise a waterfall loop headed by block `h`. A recognised idiom whose loop breaks a
    /// waterfall condition is still returned (so the rest of the analysis treats it as one) and
    /// its violations are pushed to `errors`.
    fn waterfall_at(&self, h: usize, dom: &[Bits], errors: &mut Vec<NarrowViolation>) -> Option<Waterfall> {
        let blocks = &self.ir.blocks;
        let hb = &blocks[h];
        let rfl = &hb.insts[0];
        let (sx, vy) = vop1_rfl(&rfl.op)?;
        let cmp = hb.insts.get(1)?;
        let (cmp_dst, cmpx) = eq_compare(&cmp.op, sx, vy)?;
        let mut idiom: BTreeSet<u32> = [rfl.pc_bytes, cmp.pc_bytes].into();
        // Pre-GFX10 form: v_cmp_eq d, sX, vY; s_and_saveexec_b64 sS, d.
        let mut saved: Option<u8> = None;
        if !cmpx {
            let se = hb.insts.get(2)?;
            let Inst::Sop1 { op: S1::AndSaveExecB64, sdst: ScalarDst::Sgpr(s), src0 } = se.op else { return None };
            let cmp_src = match cmp_dst {
                ScalarDst::VccLo => Operand::VccLo,
                ScalarDst::Sgpr(n) => Operand::Sgpr(n),
                _ => return None,
            };
            if src0 != cmp_src {
                return None;
            }
            saved = Some(s);
            idiom.insert(se.pc_bytes);
        } else if cmp_dst != ScalarDst::ExecLo {
            return None;
        }
        // Single back-edge latch -> h.
        let latches: Vec<usize> = self.cfg.pred[h].iter().copied().filter(|&p| dom[p].get(h)).collect();
        let [t] = latches.as_slice() else { return None };
        let t = *t;
        let tb = &blocks[t];
        let br = tb.insts.last()?;
        let Inst::Branch { cond, .. } = br.op else { return None };
        if tb.branch_target != Some(h as u32) {
            return None;
        }
        // Natural loop body.
        let n = blocks.len();
        let mut in_loop = vec![false; n];
        in_loop[h] = true;
        let mut work = vec![t];
        while let Some(x) = work.pop() {
            if in_loop[x] {
                continue;
            }
            in_loop[x] = true;
            work.extend(self.cfg.pred[x].iter().copied());
        }
        // Remaining-lanes update right before the back-edge.
        let upd = tb.insts.iter().rev().nth(1)?;
        let mut remaining: Option<u8> = None;
        match (upd.op.clone(), cond, saved) {
            (Inst::Sop1 { op: S1::AndN2WrExecB64, sdst: ScalarDst::Sgpr(r), src0: Operand::Sgpr(r2) }, BranchCond::Scc1, None)
                if r == r2 =>
            {
                remaining = Some(r);
            }
            (Inst::Sop2 { op: S2::XorB64, sdst: ScalarDst::ExecLo, src0, src1 }, BranchCond::ExecNz | BranchCond::Scc1, Some(s))
                if same_exec_pair(src0, src1, s) => {}
            (Inst::Sop2 { op: S2::Andn2B64, sdst: ScalarDst::ExecLo, src0: Operand::Sgpr(s2), src1: Operand::ExecLo }, BranchCond::ExecNz | BranchCond::Scc1, Some(s))
                if s2 == s => {}
            _ => return None,
        }
        idiom.insert(upd.pc_bytes);
        idiom.insert(br.pc_bytes);
        // Remaining-lanes form: the mask must start as a copy of EXEC on every entry edge, or
        // lanes outside it are processed only when they match the first lane's value.
        if let Some(r) = remaining {
            let entries: Vec<usize> = self.cfg.pred[h].iter().copied().filter(|&p| p != t).collect();
            let copied = !entries.is_empty()
                && entries.iter().all(|&p| {
                    let c = exec_copies_at_end(&blocks[p]);
                    c.contains(r) && c.contains(r + 1)
                });
            if !copied {
                errors.push(NarrowViolation { rule: NarrowRule::Waterfall, pc: rfl.pc_bytes });
            }
        }
        // Single exit: only the latch leaves the loop.
        for (i, blk) in blocks.iter().enumerate() {
            if !in_loop[i] {
                continue;
            }
            for &s in &self.cfg.succ[i] {
                if !in_loop[s] && i != t {
                    errors.push(NarrowViolation { rule: NarrowRule::Waterfall, pc: blk.insts.last().map_or(blk.start_pc, |d| d.pc_bytes) });
                }
            }
        }
        let exit = tb.fallthrough.map(|f| f as usize).filter(|&f| !in_loop[f]);
        let live_exit = exit.map_or(LocSet::default(), |x| self.live_in[x]);
        let mut loop_defs = LocSet::default();
        for (i, blk) in blocks.iter().enumerate() {
            if !in_loop[i] {
                continue;
            }
            for d in &blk.insts {
                let pc = d.pc_bytes;
                let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                scalar_rw(&d.op, &mut defs, &mut uses);
                let mut vdefs = Vec::new();
                vgpr_defs(&d.op, &mut vdefs);
                let is_idiom = idiom.contains(&pc);
                let bad = (!is_idiom && (defs.contains(EXEC_LO) || defs.contains(EXEC_HI)))
                    || writes_memory(&d.op)
                    || is_scalar_side_effect(&d.op)
                    || matches!(d.op, Inst::EndPgm | Inst::CodeEnd)
                    || (!is_idiom && is_cross_lane(&d.op))
                    || vdefs.contains(&vy)
                    || remaining.is_some_and(|r| !is_idiom && (defs.contains(r) || defs.contains(r + 1)))
                    || saved.is_some_and(|s| !is_idiom && (defs.contains(s) || defs.contains(s + 1)));
                if bad {
                    errors.push(NarrowViolation { rule: NarrowRule::Waterfall, pc });
                }
                let mut exit_defs = defs;
                exit_defs.remove(EXEC_LO);
                exit_defs.remove(EXEC_HI);
                if exit_defs.intersects(&live_exit).is_some() {
                    errors.push(NarrowViolation { rule: NarrowRule::Waterfall, pc });
                }
                loop_defs.union(&defs);
            }
        }
        // Loop-carried scalar state: only EXEC and the remaining-lanes mask.
        let mut carried = self.live_in[h];
        carried.remove(EXEC_LO);
        carried.remove(EXEC_HI);
        if let Some(r) = remaining {
            carried.remove(r);
            carried.remove(r + 1);
        }
        if let Some(l) = carried.intersects(&loop_defs) {
            let pc = blocks
                .iter()
                .enumerate()
                .filter(|(i, _)| in_loop[*i])
                .flat_map(|(_, b)| b.insts.iter())
                .find(|d| {
                    let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
                    scalar_rw(&d.op, &mut defs, &mut uses);
                    defs.contains(l)
                })
                .map_or(rfl.pc_bytes, |d| d.pc_bytes);
            errors.push(NarrowViolation { rule: NarrowRule::Waterfall, pc });
        }
        Some(Waterfall { rfl_pc: rfl.pc_bytes, backedge_pc: br.pc_bytes })
    }

    // ---- LDS ordering ----------------------------------------------------------------------

    fn check_lds_ordering(&mut self, reach: &[Option<State>]) {
        let blocks = &self.ir.blocks;
        if !blocks.iter().flat_map(|b| &b.insts).any(|d| lds_effect(&d.op) != (false, false)) {
            return;
        }
        let n = blocks.len();
        // (an LDS read, an LDS write) may have happened since the last barrier.
        let mut ins: Vec<Option<(bool, bool)>> = vec![None; n];
        ins[0] = Some((false, false));
        let mut work = vec![0usize];
        while let Some(b) = work.pop() {
            let mut f = ins[b].expect("queued");
            for d in &blocks[b].insts {
                f = lds_step(f, &d.op);
            }
            for &s in &self.cfg.succ[b] {
                let changed = match &mut ins[s] {
                    None => {
                        ins[s] = Some(f);
                        true
                    }
                    Some(cur) => {
                        let m = (cur.0 || f.0, cur.1 || f.1);
                        let ch = m != *cur;
                        *cur = m;
                        ch
                    }
                };
                if changed {
                    work.push(s);
                }
            }
        }
        for b in 0..n {
            let (Some(mut f), Some(_)) = (ins[b], &reach[b]) else { continue };
            for d in &blocks[b].insts {
                let (r, w) = lds_effect(&d.op);
                if (w && (f.0 || f.1)) || (r && f.1) {
                    self.violations.insert(NarrowViolation { rule: NarrowRule::LdsOrdering, pc: d.pc_bytes });
                }
                f = lds_step(f, &d.op);
            }
        }
    }
}

/// R2: an `SCC` write that zero-tests a 64-bit pair: `(pair, SCC = pair != 0)`.
fn scc_zero_test(inst: &Inst) -> Option<(u8, bool)> {
    let dst = |d: ScalarDst| match d {
        ScalarDst::Sgpr(n) if n + 1 < SGPR_COUNT => Some(n),
        ScalarDst::VccLo => Some(VCC_LO),
        _ => None,
    };
    let is_zero = |o: Operand| matches!(o, Operand::InlineInt(0) | Operand::Literal(0));
    match *inst {
        Inst::Sop2 {
            op: S2::AndB64 | S2::OrB64 | S2::XorB64 | S2::Andn2B64 | S2::Orn2B64 | S2::NandB64 | S2::NorB64 | S2::XnorB64,
            sdst,
            ..
        }
        | Inst::Sop1 { op: S1::NotB64 | S1::WqmB64, sdst, .. } => Some((dst(sdst)?, true)),
        Inst::SopcExt { op: op @ (ScalarCmpExtOp::CmpLgU64 | ScalarCmpExtOp::CmpEqU64), src0, src1 } => {
            let m = if is_zero(src1) {
                pair_operand_loc(src0)?
            } else if is_zero(src0) {
                pair_operand_loc(src1)?
            } else {
                return None;
            };
            Some((m, op == ScalarCmpExtOp::CmpLgU64))
        }
        _ => None,
    }
}

fn lds_step(f: (bool, bool), inst: &Inst) -> (bool, bool) {
    if matches!(inst, Inst::Barrier) {
        return (false, false);
    }
    let (r, w) = lds_effect(inst);
    (f.0 || r, f.1 || w)
}

/// `{a, b} == {exec, s}` as 64-bit operands.
fn same_exec_pair(a: Operand, b: Operand, s: u8) -> bool {
    (a == Operand::ExecLo && b == Operand::Sgpr(s)) || (a == Operand::Sgpr(s) && b == Operand::ExecLo)
}

/// Location pairs holding a copy of `EXEC` at the end of `block` (copies made in it).
fn exec_copies_at_end(block: &BasicBlock) -> LocSet {
    let mut z = LocSet::default();
    z.insert(EXEC_LO);
    z.insert(EXEC_HI);
    for d in &block.insts {
        zero_step(&mut z, &d.op, true);
    }
    z
}

/// Bitwise-op "own lanes known zero" transfer for the skipped-region check. `head` = the
/// branch block itself (tracks must-copies of `EXEC` instead of zero facts: the incoming state
/// holds only `EXEC`).
fn zero_step(z: &mut LocSet, inst: &Inst, head: bool) {
    let exec_z = z.contains(EXEC_LO) && z.contains(EXEC_HI);
    let pair_loc = |o: Operand| -> Option<u8> {
        match o {
            Operand::Sgpr(n) => Some(n),
            Operand::VccLo => Some(VCC_LO),
            Operand::ExecLo => Some(EXEC_LO),
            _ => None,
        }
    };
    let pz = |z: &LocSet, o: Operand| -> bool {
        match o {
            Operand::InlineInt(0) | Operand::Null | Operand::Literal(0) => true,
            o => pair_loc(o).is_some_and(|l| z.contains(l) && z.contains(l.wrapping_add(1))),
        }
    };
    let dst_pair = |d: ScalarDst| -> Option<u8> {
        match d {
            ScalarDst::Sgpr(n) => Some(n),
            ScalarDst::VccLo => Some(VCC_LO),
            ScalarDst::ExecLo => Some(EXEC_LO),
            _ => None,
        }
    };
    let set = |z: &mut LocSet, d: Option<u8>, v: bool| {
        if let Some(l) = d {
            for k in [l, l.wrapping_add(1)] {
                if v {
                    z.insert(k);
                } else {
                    z.remove(k);
                }
            }
        }
    };
    let (mut defs, mut uses) = (LocSet::default(), LocSet::default());
    scalar_rw(inst, &mut defs, &mut uses);
    let before = *z;
    // Default: every written location loses its fact.
    z.minus(&defs);
    if head {
        // Must-copies of EXEC: any EXEC write resets them, the writer's own copy survives.
        if defs.contains(EXEC_LO) || defs.contains(EXEC_HI) {
            *z = LocSet::default();
            z.insert(EXEC_LO);
            z.insert(EXEC_HI);
            if let Inst::Sop1 { op, sdst, .. } = *inst
                && op.is_wrexec()
            {
                set(z, dst_pair(sdst), true);
            }
        } else if let Inst::Sop1 { op: S1::MovB64, sdst, src0: Operand::ExecLo } = *inst {
            set(z, dst_pair(sdst), true);
        }
        return;
    }
    match *inst {
        Inst::Vopc { dst, .. } => set(z, dst_pair(dst), exec_z),
        Inst::Vcmp { op, dst, .. } => set(z, dst_pair(if op.cmpx { ScalarDst::ExecLo } else { dst }), exec_z),
        Inst::Sdwa(ref i) => {
            if let SdwaOp::Vopc(op) = i.op {
                set(z, dst_pair(if op.cmpx { ScalarDst::ExecLo } else { i.sdst }), exec_z);
            }
        }
        Inst::Dpp(ref i) => {
            if let DppOp::Vopc(op) = i.op {
                set(z, dst_pair(if op.cmpx { ScalarDst::ExecLo } else { ScalarDst::VccLo }), exec_z);
            }
        }
        Inst::Sop1 { op, sdst, src0 } => {
            use S1::*;
            let s = pz(&before, src0);
            if op.is_saveexec() && !op.is_exec_b32() {
                let new_exec = match op {
                    AndSaveExecB64 => s || exec_z,
                    AndN2SaveExecB64 | AndN2WrExecB64 => s,
                    OrSaveExecB64 | XorSaveExecB64 => s && exec_z,
                    AndN1SaveExecB64 | AndN1WrExecB64 => exec_z,
                    _ => false,
                };
                if op.is_wrexec() {
                    set(z, dst_pair(sdst), new_exec);
                } else {
                    set(z, dst_pair(sdst), exec_z);
                }
                set(z, Some(EXEC_LO), new_exec);
            } else if matches!(op, MovB64 | WqmB64) {
                set(z, dst_pair(sdst), s);
            } else if op == CmovB64 {
                let cur = dst_pair(sdst).is_some_and(|l| before.contains(l) && before.contains(l + 1));
                set(z, dst_pair(sdst), s && cur);
            }
        }
        Inst::Sop2 { op, sdst, src0, src1 } => {
            use S2::*;
            let (a, b) = (pz(&before, src0), pz(&before, src1));
            let v = match op {
                AndB64 => Some(a || b),
                OrB64 | XorB64 | CselectB64 => Some(a && b),
                Andn2B64 => Some(a),
                _ => None,
            };
            if let Some(v) = v {
                set(z, dst_pair(sdst), v);
            }
        }
        _ => {}
    }
}

/// VOP1 opcode class: `Some(full)` = lane `i` of the result depends only on lane `i` of the
/// source (`full`: a full 32-bit result, so a `Uniform` source gives a `Uniform` result);
/// `None` = handled specially (`v_nop`, `v_readfirstlane`, `v_swap`).
fn v1_per_lane(op: V1) -> Option<bool> {
    use V1::*;
    match op {
        Nop | ReadFirstLaneB32 | SwapB32 => None,
        MovB32 | CvtF32I32 | CvtF32U32 | CvtU32F32 | CvtI32F32 | RcpF32 | SqrtF32 | NotB32
        | BfrevB32 | FfbhU32 | FfblB32 | FractF32 | FloorF32 | CeilF32 | TruncF32 | RndneF32
        | ExpF32 | LogF32 | RsqF32 | SinF32 | CosF32 | CvtF32Ubyte0 | CvtF32Ubyte1 | CvtF32Ubyte2
        | CvtF32Ubyte3 | CvtRpiI32F32 | CvtFlrI32F32 | CvtOffF32I4 | RcpIflagF32 | FfbhI32
        | FrexpExpI32F32 | FrexpMantF32 => Some(true),
        CvtF32F16 | CvtF16F32 | CvtF16U16 | CvtF16I16 | CvtU16F16 | CvtI16F16 | RcpF16 | SqrtF16
        | RsqF16 | LogF16 | ExpF16 | FrexpMantF16 | FrexpExpI16F16 | FloorF16 | CeilF16 | TruncF16
        | RndneF16 | FractF16 | SinF16 | CosF16 | SatPkU8I16 | CvtNormI16F16 | CvtNormU16F16 => {
            Some(false)
        }
    }
}

/// VOP2 opcode class, as [`v1_per_lane`]; `None` = `v_cndmask` (lane-mask selector).
/// Accumulating ops also read `vdst`, so they never give a `Uniform` result.
fn v2_per_lane(op: V2) -> Option<bool> {
    use V2::*;
    match op {
        CndmaskB32 => None,
        AddF32 | SubF32 | MulF32 | MinF32 | MaxF32 | AddNcU32 | SubNcU32 | AndB32 | OrB32 | XorB32
        | LshlrevB32 | LshrrevB32 | AshrrevI32 | SubrevF32 | MulLegacyF32 | MulU32U24 | MulI32I24
        | MinI32 | MaxI32 | MinU32 | MaxU32 | SubrevNcU32 | MulHiI32I24 | MulHiU32U24 | XnorB32 => {
            Some(true)
        }
        FmacF32 | MacLegacyF32 | MacF32 | CvtPkrtzF16F32 | AddF16 | SubF16 | SubrevF16 | MulF16
        | FmacF16 | MaxF16 | MinF16 | LdexpF16 | PkFmacF16 => Some(false),
    }
}

/// Per-lane VOP3-only opcode class: `(three_sources, full)`. `v_readlane`, `v_writelane`,
/// `v_mbcnt_*` and the 64-bit shifts are handled before this is consulted.
fn v3_per_lane(op: V3) -> (bool, bool) {
    use V3::*;
    match op {
        ReadLaneB32 | WritelaneB32 | MbcntLoU32B32 | MbcntHiU32B32 | LshlrevB64 | LshrrevB64
        | AshrrevI64 => (true, false),
        MulLoU32 | MulHiU32 | MulHiI32 | LdexpF32 | BfmB32 | BcntU32B32 | CvtPknormI16F32
        | CvtPknormU16F32 | CvtPkU16U32 | CvtPkI16I32 => (false, true),
        AddNcU16 | SubNcU16 | MulLoU16 | LshrrevB16 | AshrrevI16 | MaxU16 | MaxI16 | MinU16
        | MinI16 | AddNcI16 | SubNcI16 | LshlrevB16 | PackB32F16 | CvtPknormI16F16
        | CvtPknormU16F16 => (false, false),
        FmaF32 | Med3F32 | LshlAddU32 | BfeU32 | BfeI32 | BfiB32 | AlignbitB32 | AlignbyteB32
        | Add3U32 | LshlOrB32 | AndOrB32 | Or3B32 | PermB32 | MadLegacyF32 | MadF32 | MadI32I24
        | MadU32U24 | CubeidF32 | CubescF32 | CubetcF32 | CubemaF32 | LerpU8 | MullitF32
        | Min3F32 | Min3I32 | Min3U32 | Max3F32 | Max3I32 | Max3U32 | Med3I32 | Med3U32 | SadU8
        | SadHiU8 | SadU16 | SadU32 | CvtPkU8F32 | DivFixupF32 | Xor3B32 | XadU32
        | AddLshlU32 => (true, true),
        MadU16 | MadI16 | MadU32U16 | MadI32I16 | FmaF16 | Min3F16 | Min3I16 | Min3U16 | Max3F16
        | Max3I16 | Max3U16 | Med3F16 | Med3I16 | Med3U16 | DivFixupF16 => (true, false),
    }
}

#[cfg(test)]
#[path = "narrow_tests.rs"]
mod tests;
