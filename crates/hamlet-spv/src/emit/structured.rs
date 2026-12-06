//! Structured lowering of multi-block modules (`m7_3d_perf_opt_spec.md` section 1.4).
//!
//! The region tree from [`crate::cfg::analyze`] is emitted as a **guarded chain**: one Function
//! variable `next` (the block to run, `var_pc_block`, [`SENTINEL_DONE`] after `s_endpgm`), and
//! per block `if (next == k) { body; next = successor }` in topological order. A natural loop
//! becomes `OpLoopMerge` around the guarded chain of its body; its continue block takes the back
//! edge when `next` is the header again, and leaves otherwise, so a loop exit (even out of
//! several loops) just sets `next` and the chain after the loop picks it up. No `OpSwitch`, and
//! the iteration guard counts loop iterations on back edges only (shared counter, the same
//! [`MAX_CFG_ITERS`] limit and `report_cfg_guard` diagnostics as the state machine).
//!
//! Mesh shaders partition into linear workgroup-uniform barrier phases whenever every
//! `s_barrier` sits strictly outside loops at the end of a non-branching top-level block
//! (`partition_mesh_linear_phases`), eliminating the outer `OpLoopMerge` phase loop and enabling
//! all structured CFG optimizations; otherwise they fall back to the outer phase loop where a
//! block ending at `s_barrier` sets `at_barrier`, every guard requires `at_barrier == 0`, and
//! the next phase restarts the chain at `next`.

use super::*;
use crate::cfg::{Node, Structure};

/// `next` after `s_endpgm` (matches no block).
pub(super) const SENTINEL_DONE: u32 = 0xFFFF_FFFF;
/// Iteration guard: loop iterations (structured) or block transitions (state machine).
pub(super) const MAX_CFG_ITERS: u32 = 1_000_000;
/// The same guard for the mesh stage (m6 p3f): loop iterations per invocation. The loops of the
/// title's NGG programs are per-lane work lists (at most one iteration per lane of the group);
/// with garbage inputs a runaway loop must end well before the 2 s GPU timeout (every warm 3D
/// run of p3e / early p3f reset the GPU inside a mesh draw).
pub(super) const MAX_MESH_CFG_ITERS: u32 = 4_096;

impl SpvBuilder {
    /// Iteration guard of this stage.
    pub(super) fn max_cfg_iters(&self) -> u32 {
        if self.stage == ShaderStage::Mesh { MAX_MESH_CFG_ITERS } else { MAX_CFG_ITERS }
    }

    pub(super) fn emit_structured(
        &mut self,
        ir: &IrModule,
        s: &Structure,
        var_iter_guard: u32,
    ) -> Result<(), EmitError> {
        let c0 = self.const_u32(0);
        self.store_var(self.var_pc_block, c0);
        self.store_var(var_iter_guard, c0);
        self.var_iter_guard = var_iter_guard;
        let mesh = self.stage == ShaderStage::Mesh;
        let mesh_phases = if mesh && self.fast_codegen {
            partition_mesh_linear_phases(ir, &s.root)
        } else {
            None
        };
        let linear_mesh = mesh_phases.is_some();
        self.mesh_linear_phases = linear_mesh;

        let outer_loop = if mesh && !linear_mesh {
            let (lbl_outer_head, lbl_outer_body, lbl_outer_cont, lbl_outer_exit) =
                (self.id(), self.id(), self.id(), self.id());
            self.body.push(inst(OP_BRANCH, &[lbl_outer_head]));
            self.body.push(inst(OP_LABEL, &[lbl_outer_head]));
            self.body
                .push(inst(OP_LOOP_MERGE, &[lbl_outer_exit, lbl_outer_cont, 0]));
            self.body.push(inst(OP_BRANCH, &[lbl_outer_body]));
            self.body.push(inst(OP_LABEL, &[lbl_outer_body]));
            self.store_var(self.mesh.at_barrier, c0);
            Some((lbl_outer_head, lbl_outer_cont, lbl_outer_exit))
        } else {
            None
        };

        let exec_full_entry = if self.fast_codegen
            && !self.exec_always_active
            && !self.quad_mode
            && self.opts.probe.is_none()
        {
            compute_exec_full_entry(ir, self.geom.guest_wave32(), &self.lifted_bvh64_by_block)
        } else {
            vec![ExecFullState::bottom(); ir.blocks.len()]
        };

        let bb_live_outs: Option<Vec<BbLiveOut>> =
            if self.fast_codegen && self.opts.probe.is_none() {
                let live_scc = compute_live_scc(ir);
                // Mesh epilogue diagnostics read s21 and s25 after the CFG exits.
                let mesh_exit_sgpr = if mesh && self.emit_diag {
                    (1u128 << 21) | (1u128 << 25)
                } else {
                    0
                };
                let (live_sgpr, _) = stage::compute_live_sgprs(ir, self.geom.guest_wave32(), mesh_exit_sgpr);
                let mut shadow_mask = [0u64; 4];
                for &(v, _) in self.spill_shadows.keys() {
                    shadow_mask[(v >> 6) as usize] |= 1u64 << (v & 63);
                }
                let live_vgpr = (!mesh || linear_mesh).then(|| {
                    let mut lv = compute_live_vgprs(
                        ir,
                        &exec_full_entry,
                        self.geom.guest_wave32(),
                        self.exec_always_active,
                    );
                    if shadow_mask != [0; 4] {
                        for mask in &mut lv {
                            for w in 0..4 {
                                mask[w] |= shadow_mask[w];
                            }
                        }
                    }
                    lv
                });
                let reaches_lifted = compute_reaches_lifted(ir, &self.lifted_bvh64_by_block);
                Some(
                    (0..ir.blocks.len())
                        .map(|b| {
                            if reaches_lifted[b] {
                                BbLiveOut {
                                    scc: true,
                                    sgpr: u128::MAX,
                                    vgpr: live_vgpr.as_ref().map(|_| [u64::MAX; 4]),
                                }
                            } else {
                                BbLiveOut {
                                    scc: live_scc[b],
                                    sgpr: live_sgpr[b],
                                    vgpr: live_vgpr.as_ref().map(|v| v[b]),
                                }
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };

        let pred_counts = compute_pred_counts(ir);
        if let Some(phases) = mesh_phases {
            let c_wg = self.const_u32(SCOPE_WORKGROUP);
            let c_sem_bar = self.const_u32(SEM_ACQUIRE_RELEASE_BARRIER);
            for (p, phase_nodes) in phases.iter().enumerate() {
                let uncond_first = (p == 0
                    && matches!(phase_nodes.first(), Some(Node::Block(0) | Node::Loop { header: 0, .. })))
                .then_some(0u32);
                let res = self.emit_nodes(
                    ir,
                    phase_nodes,
                    &exec_full_entry,
                    bb_live_outs.as_deref(),
                    &pred_counts,
                    uncond_first,
                );
                if let Err(e) = res {
                    self.mesh_linear_phases = false;
                    return Err(e);
                }
                if p + 1 < phases.len() {
                    self.body
                        .push(inst(OP_CONTROL_BARRIER, &[c_wg, c_wg, c_sem_bar]));
                    // Direct Mesh Export: outputs are set right after the barrier that ends
                    // phase `k` (`emit/mesh.rs`).
                    if self.direct_mesh_alloc_phase() == Some(p as u32) {
                        self.emit_direct_mesh_setup();
                    }
                }
            }
            // Final workgroup-uniform barrier before `emit_mesh_epilogue` so `var_alloc`
            // (`GS_ALLOC_REQ`) and `wg_layer`/`wg_viewport` writes are visible across waves.
            self.body
                .push(inst(OP_CONTROL_BARRIER, &[c_wg, c_wg, c_sem_bar]));
            // No barrier ends phase `k` inside the chain: set the outputs after the final one.
            if self.direct_mesh_alloc_phase().is_some_and(|k| k as usize + 1 >= phases.len()) {
                self.emit_direct_mesh_setup();
            }
        } else {
            let uncond_first = (!mesh
                && self.fast_codegen
                && matches!(s.root.first(), Some(Node::Block(0) | Node::Loop { header: 0, .. })))
            .then_some(0u32);
            let res = self.emit_nodes(
                ir,
                &s.root,
                &exec_full_entry,
                bb_live_outs.as_deref(),
                &pred_counts,
                uncond_first,
            );
            if let Err(e) = res {
                self.mesh_linear_phases = false;
                return Err(e);
            }

            if let Some((lbl_outer_head, lbl_outer_cont, lbl_outer_exit)) = outer_loop {
                // Reconverged: vote, run the phase barrier, then another phase or the epilogue.
                let c_done = self.const_u32(SENTINEL_DONE);
                let c_max_it = self.const_u32(self.max_cfg_iters());
                let pc_raw = self.load_var_u32(self.var_pc_block);
                let pc = self.subgroup_broadcast_first_u32(pc_raw);
                let it = self.load_var_u32(var_iter_guard);
                let pc_done = self.op2(OP_I_EQUAL, self.ty_bool, pc, c_done);
                let timed_out = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, it, c_max_it);
                let done = self.op2(OP_LOGICAL_OR, self.ty_bool, pc_done, timed_out);
                let not_done = self.op1(OP_LOGICAL_NOT, self.ty_bool, done);
                let leave = self.emit_phase_vote(not_done);
                self.emit_direct_mesh_setup_after_vote(leave);
                let lbl_stay = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_stay, 0]));
                self.body.push(inst(
                    OP_BRANCH_CONDITIONAL,
                    &[leave, lbl_outer_exit, lbl_stay],
                ));
                self.body.push(inst(OP_LABEL, &[lbl_stay]));
                self.body.push(inst(OP_BRANCH, &[lbl_outer_cont]));
                self.body.push(inst(OP_LABEL, &[lbl_outer_cont]));
                self.body.push(inst(OP_BRANCH, &[lbl_outer_head]));
                self.body.push(inst(OP_LABEL, &[lbl_outer_exit]));
            }
        }
        self.mesh_linear_phases = false;
        if s.loops > 0 || (mesh && !linear_mesh) {
            self.report_cfg_guard(var_iter_guard, self.max_cfg_iters());
        }
        if mesh {
            self.emit_mesh_epilogue();
        }
        self.body.push(inst(OP_RETURN, &[]));
        Ok(())
    }

    /// `next == k` (and, for mesh, not stopped at a barrier).
    /// Under `fast_codegen` in multi-lane stages, `var_pc_block` (and `at_barrier`) are
    /// guaranteed wave-uniform in RDNA 2 hardware (every wave has a single scalar PC and
    /// `s_barrier` is wave-wide), so `BroadcastFirst` proves uniformity to the backend and keeps
    /// block-guard branches scalar (`s_cmp_eq_u32` + `s_cbranch_scc0`) instead of divergent
    /// `v_cmpx_eq_u32` + `s_and_saveexec`.
    fn next_is(&mut self, k: u32) -> u32 {
        let next_raw = self.load_var_u32(self.var_pc_block);
        let next = self.subgroup_broadcast_first_u32(next_raw);
        let ck = self.const_u32(k);
        let eq = self.op2(OP_I_EQUAL, self.ty_bool, next, ck);
        if self.stage == ShaderStage::Mesh && !self.mesh_linear_phases {
            let b_raw = self.load_var_u32(self.mesh.at_barrier);
            let b = self.subgroup_broadcast_first_u32(b_raw);
            let c0 = self.const_u32(0);
            let free = self.op2(OP_I_EQUAL, self.ty_bool, b, c0);
            self.op2(OP_LOGICAL_AND, self.ty_bool, eq, free)
        } else {
            eq
        }
    }

    fn open_if(&mut self, cond: u32) -> u32 {
        let (lbl_do, lbl_merge) = (self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[cond, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        lbl_merge
    }

    fn close_if(&mut self, lbl_merge: u32) {
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    fn emit_nodes(
        &mut self,
        ir: &IrModule,
        nodes: &[Node],
        exec_full_entry: &[ExecFullState],
        bb_live_outs: Option<&[BbLiveOut]>,
        pred_counts: &[u32],
        uncond_first_block: Option<u32>,
    ) -> Result<(), EmitError> {
        let linear_cfg = self.stage != ShaderStage::Mesh || self.mesh_linear_phases;
        let mut known_next = if linear_cfg && self.fast_codegen {
            uncond_first_block
        } else {
            None
        };
        let mut idx = 0usize;
        while idx < nodes.len() {
            match &nodes[idx] {
                Node::Block(k) => {
                    let k0 = *k;
                    let skip_guard = linear_cfg && known_next == Some(k0);
                    let lbl_merge = if skip_guard {
                        0
                    } else {
                        let cond = self.next_is(k0);
                        self.open_if(cond)
                    };
                    let next_known = if let Some(lp) = self.lifted_bvh64_by_block.get(&k0).cloned() {
                        self.emit_lifted_bvh64_loop(&lp)?;
                        idx += 1;
                        None
                    } else {
                        // Emit `k0` and greedily chain any immediately-following single-predecessor
                        // unconditional fallthrough blocks right inside this same guard, eliding
                        // intermediate `var_pc_block` stores and `next_is(k)` BroadcastFirst checks.
                        let mut cur_k = k0;
                        loop {
                            let bb = &ir.blocks[cur_k as usize];
                            self.sgpr_consts = self.block_sgpr_consts[cur_k as usize].clone();
                            let entry_exec = exec_full_entry
                                .get(cur_k as usize)
                                .copied()
                                .unwrap_or_else(ExecFullState::bottom);
                            let live_out = bb_live_outs.and_then(|v| v.get(cur_k as usize).copied());
                            let terminated_pc = self.emit_block_insts(bb, true, entry_exec, live_out)?;
                            idx += 1;

                            let has_barrier = self.stage == ShaderStage::Mesh
                                && bb.insts.iter().any(|d| matches!(d.op, Inst::Barrier));
                            let can_chain = self.fast_codegen
                                && linear_cfg
                                && !has_barrier
                                && !terminated_pc
                                && bb.branch_target.is_none()
                                && bb.fallthrough.is_some_and(|next_k| {
                                    next_k != 0
                                        && pred_counts.get(next_k as usize).copied() == Some(1)
                                        && !self.lifted_bvh64_by_block.contains_key(&next_k)
                                        && matches!(nodes.get(idx), Some(Node::Block(nk)) if *nk == next_k)
                                });
                            if can_chain {
                                cur_k = bb.fallthrough.unwrap();
                                continue;
                            }
                            if !terminated_pc {
                                let c_next = self.const_u32(bb.fallthrough.unwrap_or(SENTINEL_DONE));
                                self.store_var(self.var_pc_block, c_next);
                            }
                            break if skip_guard && self.fast_codegen && !has_barrier && !terminated_pc {
                                bb.fallthrough.filter(|_| bb.branch_target.is_none())
                            } else {
                                None
                            };
                        }
                    };
                    if lbl_merge != 0 {
                        self.close_if(lbl_merge);
                    }
                    // The block may not have run: its constants do not hold after the merge.
                    self.sgpr_consts.clear();
                    known_next = next_known;
                }
                Node::Loop { header, body } => {
                    let skip_guard = linear_cfg && known_next == Some(*header);
                    // In linear CFG mode (non-mesh or linear-phase mesh) a reducible loop is only
                    // entered at its header.
                    let guard = if !linear_cfg || skip_guard {
                        None
                    } else {
                        let cond = self.next_is(*header);
                        Some(self.open_if(cond))
                    };
                    // Preheader hoisting: translate loop-invariant `Smem`, `Mubuf`, and `Global`
                    // bases ONCE before entering `lbl_head` so accesses inside the loop execute
                    // 0 PT lookups whenever `avail_bytes` covers their offset.
                    let saved_hoisted = self.loop_smem_bases.clone();
                    let saved_mubuf = self.loop_mubuf_bases.clone();
                    let saved_global = self.loop_global_bases.clone();
                    if self.fast_codegen
                        && self.opts.use_page_table
                        && !self.sparse_va
                        && !crate::legacy_bda()
                        && linear_cfg
                        && self.opts.probe.is_none()
                    {
                        self.hoist_loop_bases(ir, body);
                    }
                    let (lbl_head, lbl_body, lbl_cont, lbl_exit) =
                        (self.id(), self.id(), self.id(), self.id());
                    self.body.push(inst(OP_BRANCH, &[lbl_head]));
                    self.body.push(inst(OP_LABEL, &[lbl_head]));
                    self.body.push(inst(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]));
                    self.body.push(inst(OP_BRANCH, &[lbl_body]));
                    self.body.push(inst(OP_LABEL, &[lbl_body]));
                    // In linear CFG mode, the loop entry guard and continue back-edge both require
                    // `next == header`, so the header block always runs unconditionally at the top
                    // of every iteration.
                    let hdr_uncond = (linear_cfg && self.fast_codegen).then_some(*header);
                    let body_res = self.emit_nodes(
                        ir,
                        body,
                        exec_full_entry,
                        bb_live_outs,
                        pred_counts,
                        hdr_uncond,
                    );
                    self.loop_smem_bases = saved_hoisted;
                    self.loop_mubuf_bases = saved_mubuf;
                    self.loop_global_bases = saved_global;
                    body_res?;
                    self.body.push(inst(OP_BRANCH, &[lbl_cont]));

                    // Continue block: back edge when `next` is the header again, counted.
                    self.body.push(inst(OP_LABEL, &[lbl_cont]));
                    let again = self.next_is(*header);
                    let it = self.load_var_u32(self.var_iter_guard);
                    let c1 = self.const_u32(1);
                    let it1 = self.op2(OP_I_ADD, self.ty_u32, it, c1);
                    let it_new = self.select(self.ty_u32, again, it1, it);
                    self.store_var(self.var_iter_guard, it_new);
                    let c_max = self.const_u32(self.max_cfg_iters());
                    let below = self.op2(OP_U_LESS_THAN, self.ty_bool, it, c_max);
                    let go = self.op2(OP_LOGICAL_AND, self.ty_bool, again, below);
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_head, lbl_exit]));
                    self.body.push(inst(OP_LABEL, &[lbl_exit]));
                    self.sgpr_consts.clear();
                    if let Some(m) = guard {
                        self.close_if(m);
                    }
                    // Always clear `known_next` after a loop: the anti-TDR `iter_guard` timeout
                    // may exit while `var_pc_block` is still `*header`.
                    known_next = None;
                    idx += 1;
                }
            }
        }
        Ok(())
    }

    fn hoist_loop_bases(&mut self, ir: &IrModule, body: &[Node]) {
        const MAX_HOIST_SMEM: usize = 6;
        const MAX_HOIST_MUBUF: usize = 2;
        const MAX_HOIST_GLOBAL: usize = 2;
        let mut blocks = Vec::new();
        collect_node_blocks(body, &mut blocks);
        if blocks.iter().any(|b| self.lifted_bvh64_by_block.contains_key(b)) {
            return;
        }
        let mut written = [false; 106];
        for &b in &blocks {
            for d in &ir.blocks[b as usize].insts {
                mark_written_sgprs(&mut written, &d.op, self.geom.guest_wave32());
            }
        }
        let mut smem_counts: BTreeMap<(bool, u8), usize> = BTreeMap::new();
        let mut mubuf_counts: BTreeMap<u8, usize> = BTreeMap::new();
        let mut global_counts: BTreeMap<u8, usize> = BTreeMap::new();
        for &b in &blocks {
            for d in &ir.blocks[b as usize].insts {
                match d.op {
                    Inst::Smem { op, sdst: ScalarDst::Sgpr(_), sbase, offset, .. }
                        if offset >= 0 && (offset & 3) == 0 =>
                    {
                        let is_buf = op.is_buffer();
                        if self.loop_smem_bases.contains_key(&(is_buf, sbase)) {
                            continue;
                        }
                        let regs = if is_buf { 4 } else { 2 };
                        let invariant = (0..regs).all(|r| {
                            let s = sbase.wrapping_add(r) as usize;
                            s < written.len() && !written[s]
                        });
                        if invariant {
                            *smem_counts.entry((is_buf, sbase)).or_insert(0) += 1;
                        }
                    }
                    Inst::Mubuf { op, srsrc, tfe, .. } if !op.is_format() && !tfe => {
                        if self.loop_mubuf_bases.contains_key(&srsrc)
                            || (srsrc as usize) + 3 >= written.len()
                        {
                            continue;
                        }
                        let invariant = (0..4usize).all(|r| !written[srsrc as usize + r]);
                        if invariant {
                            *mubuf_counts.entry(srsrc).or_insert(0) += 1;
                        }
                    }
                    Inst::Global { saddr: Some(saddr), .. } => {
                        if self.loop_global_bases.contains_key(&saddr)
                            || (saddr as usize) + 1 >= written.len()
                        {
                            continue;
                        }
                        if !written[saddr as usize] && !written[saddr as usize + 1] {
                            *global_counts.entry(saddr).or_insert(0) += 1;
                        }
                    }
                    _ => {}
                }
            }
        }

        if !smem_counts.is_empty() {
            let mut ranked: Vec<((bool, u8), usize)> = smem_counts.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for ((is_buf, sbase), _) in ranked.into_iter().take(MAX_HOIST_SMEM) {
                let raw_base = self.smem_raw_base_uniform(is_buf, sbase);
                let (lo_page, avail_bytes, off32) = self.page_entry_with_run(raw_base);
                let off64 = self.zext64(off32);
                let host_base = self.op2(OP_I_ADD, self.ty_u64, lo_page, off64);
                self.loop_smem_bases.insert(
                    (is_buf, sbase),
                    HoistedSmemBase { raw_base, host_base, avail_bytes },
                );
            }
        }

        let mut mubuf_ranked: Vec<(u8, usize)> = mubuf_counts
            .into_iter()
            .filter(|&(_, count)| count >= 2)
            .collect();
        if !mubuf_ranked.is_empty() {
            mubuf_ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let c16 = self.const_u32(16);
            let c28 = self.const_u32(28);
            for (srsrc, _) in mubuf_ranked.into_iter().take(MAX_HOIST_MUBUF) {
                let (raw_base, host_base, avail_bytes) =
                    if let Some(&h) = self.loop_smem_bases.get(&(true, srsrc)) {
                        (h.raw_base, h.host_base, h.avail_bytes)
                    } else {
                        let raw_base = self.smem_raw_base_uniform(true, srsrc);
                        let (lo_page, avail_bytes, off32) = self.page_entry_with_run(raw_base);
                        let off64 = self.zext64(off32);
                        let host_base = self.op2(OP_I_ADD, self.ty_u64, lo_page, off64);
                        (raw_base, host_base, avail_bytes)
                    };
                let d1_raw = self.read_sgpr(srsrc + 1);
                let d2_raw = self.read_sgpr(srsrc + 2);
                let d3_raw = self.read_sgpr(srsrc + 3);
                let d1 = self.subgroup_broadcast_first_u32(d1_raw);
                let num_records = self.subgroup_broadcast_first_u32(d2_raw);
                let d3 = self.subgroup_broadcast_first_u32(d3_raw);
                let st_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d1, c16);
                let stride = self.u32_and_const(st_sh, 0x3FFF);
                let sel_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d3, c28);
                let oob_sel = self.u32_and_const(sel_sh, 3);
                self.loop_mubuf_bases.insert(
                    srsrc,
                    HoistedMubufBase {
                        raw_base,
                        host_base,
                        avail_bytes,
                        stride,
                        num_records,
                        oob_sel,
                    },
                );
            }
        }

        let mut global_ranked: Vec<(u8, usize)> = global_counts
            .into_iter()
            .filter(|&(_, count)| count >= 2)
            .collect();
        if !global_ranked.is_empty() {
            global_ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (saddr, _) in global_ranked.into_iter().take(MAX_HOIST_GLOBAL) {
                let entry = if let Some(&h) = self.loop_smem_bases.get(&(false, saddr)) {
                    h
                } else {
                    let raw_base = self.smem_raw_base_uniform(false, saddr);
                    let (lo_page, avail_bytes, off32) = self.page_entry_with_run(raw_base);
                    let off64 = self.zext64(off32);
                    let host_base = self.op2(OP_I_ADD, self.ty_u64, lo_page, off64);
                    HoistedSmemBase { raw_base, host_base, avail_bytes }
                };
                self.loop_global_bases.insert(saddr, entry);
            }
        }
    }
}

fn node_contains_barrier(ir: &IrModule, node: &Node) -> bool {
    match node {
        Node::Block(b) => ir
            .blocks
            .get(*b as usize)
            .is_some_and(|bb| bb.insts.iter().any(|d| matches!(d.op, Inst::Barrier))),
        Node::Loop { body, .. } => body.iter().any(|child| node_contains_barrier(ir, child)),
    }
}

/// Partition a Mesh shader's top-level region tree `root` into linear workgroup-uniform barrier
/// phases (`phases[0]`, barrier, `phases[1]`, barrier, ...), eliminating the outer `OpLoopMerge`
/// phase loop whenever every `s_barrier` sits strictly outside loops at the end of a non-branching
/// top-level block. Returns `None` to fall back to the legacy outer phase loop if any invariant
/// does not hold.
fn partition_mesh_linear_phases(ir: &IrModule, root: &[Node]) -> Option<Vec<Vec<Node>>> {
    if root.is_empty() {
        return None;
    }
    let mut is_barrier_top = vec![false; root.len()];
    for (i, node) in root.iter().enumerate() {
        match node {
            Node::Loop { .. } => {
                if node_contains_barrier(ir, node) {
                    return None;
                }
            }
            Node::Block(b) => {
                let bb = ir.blocks.get(*b as usize)?;
                let mut bar_idx = None;
                for (j, d) in bb.insts.iter().enumerate() {
                    if matches!(d.op, Inst::Barrier) {
                        if bar_idx.is_some() {
                            return None;
                        }
                        bar_idx = Some(j);
                    }
                }
                if let Some(j) = bar_idx {
                    let trailing_ok = bb.insts[j + 1..].iter().all(|d| match d.op {
                        Inst::Nop | Inst::WaitCnt(_) => true,
                        Inst::SoppHint { op, .. } => op != hamlet_rdna::SoppHintOp::SendMsg,
                        _ => false,
                    });
                    if !trailing_ok || bb.branch_target.is_some() {
                        return None;
                    }
                    is_barrier_top[i] = true;
                }
            }
        }
    }

    let mut block_to_top_idx: HashMap<u32, usize> = HashMap::new();
    let mut node_blocks: Vec<Vec<u32>> = Vec::with_capacity(root.len());
    for (i, node) in root.iter().enumerate() {
        let mut bs = Vec::new();
        collect_node_blocks(std::slice::from_ref(node), &mut bs);
        for &b in &bs {
            block_to_top_idx.insert(b, i);
        }
        node_blocks.push(bs);
    }

    let mut phase = vec![0usize; root.len()];
    for i in 0..root.len() {
        let delta = usize::from(is_barrier_top[i]);
        for &b in &node_blocks[i] {
            let bb = ir.blocks.get(b as usize)?;
            for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                let &top_idx = block_to_top_idx.get(&t)?;
                if top_idx == i {
                    if matches!(root[i], Node::Block(_)) {
                        return None;
                    }
                    continue;
                }
                if top_idx < i {
                    return None;
                }
                phase[top_idx] = phase[top_idx].max(phase[i] + delta);
            }
        }
    }

    // Verify phase monotonicity and topological ordering across every outgoing edge.
    for i in 0..root.len() {
        for &b in &node_blocks[i] {
            let bb = ir.blocks.get(b as usize)?;
            for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                let &top_idx = block_to_top_idx.get(&t)?;
                if is_barrier_top[i] {
                    if phase[top_idx] <= phase[i] {
                        return None;
                    }
                } else if top_idx != i
                    && (phase[top_idx] < phase[i] || (phase[top_idx] == phase[i] && top_idx <= i))
                {
                    return None;
                }
            }
        }
    }

    let max_phase = phase.iter().copied().max().unwrap_or(0);
    let mut phases: Vec<Vec<Node>> = vec![Vec::new(); max_phase + 1];
    for (i, node) in root.iter().enumerate() {
        phases[phase[i]].push(node.clone());
    }
    Some(phases)
}

/// Backward reachability over `ir.blocks`: `reaches[b]` is `true` iff block `b` is a lifted
/// HW-RT block or can reach one along one or more CFG edges.
fn compute_reaches_lifted(
    ir: &IrModule,
    lifted: &HashMap<u32, ray_query_lift::LiftedBvh64Loop>,
) -> Vec<bool> {
    let n = ir.blocks.len();
    let mut reaches = vec![false; n];
    if lifted.is_empty() || n == 0 {
        return reaches;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, bb) in ir.blocks.iter().enumerate() {
        for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
            let v = t as usize;
            if v < n {
                preds[v].push(u);
            }
        }
    }
    let mut work = Vec::new();
    for &b in lifted.keys() {
        let bu = b as usize;
        if bu < n && !reaches[bu] {
            reaches[bu] = true;
            work.push(bu);
        }
    }
    while let Some(v) = work.pop() {
        for &u in &preds[v] {
            if !reaches[u] {
                reaches[u] = true;
                work.push(u);
            }
        }
    }
    reaches
}

fn collect_node_blocks(nodes: &[Node], out: &mut Vec<u32>) {
    for nd in nodes {
        match nd {
            Node::Block(k) => out.push(*k),
            Node::Loop { body, .. } => collect_node_blocks(body, out),
        }
    }
}

/// Count CFG predecessors for every block `0..ir.blocks.len()`.
fn compute_pred_counts(ir: &IrModule) -> Vec<u32> {
    let mut preds = vec![0u32; ir.blocks.len()];
    for bb in &ir.blocks {
        let mut targets = [None, None];
        let mut n = 0;
        for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
            if !targets[..n].contains(&Some(t)) {
                targets[n] = Some(t);
                n += 1;
            }
        }
        for t in targets[..n].iter().flatten() {
            if let Some(slot) = preds.get_mut(*t as usize) {
                *slot = slot.saturating_add(1);
            }
        }
    }
    preds
}

/// Forward dataflow state proving when `EXEC` holds the full initial launch mask (every
/// launched invocation active) and which SGPRs / `VCC` currently hold a saved copy of that
/// full mask (for RDNA 2 `s_*_saveexec` -> `s_mov exec`/`s_or exec, exec, s_saved` reconvergence).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ExecFullState {
    pub(super) exec_is_full: bool,
    /// Bit `s` (`0..106`) is 1 iff SGPR `s` (or pair `(s, s+1)` in Wave64) provably holds `EXEC_FULL`.
    pub(super) sgpr_holds_full: u128,
    /// True iff `VCC` (`vcc_lo` in Wave32, 64-bit `VCC` in Wave64) provably holds `EXEC_FULL`.
    pub(super) vcc_holds_full: bool,
}

impl ExecFullState {
    pub(super) const fn entry_full() -> Self {
        Self { exec_is_full: true, sgpr_holds_full: 0, vcc_holds_full: false }
    }

    pub(super) const fn bottom() -> Self {
        Self { exec_is_full: false, sgpr_holds_full: 0, vcc_holds_full: false }
    }

    fn meet(self, other: Self) -> Self {
        Self {
            exec_is_full: self.exec_is_full && other.exec_is_full,
            sgpr_holds_full: self.sgpr_holds_full & other.sgpr_holds_full,
            vcc_holds_full: self.vcc_holds_full && other.vcc_holds_full,
        }
    }
}

fn operand_holds_full(st: ExecFullState, op: Operand, is_b32: bool, wave32: bool) -> bool {
    if !wave32 && is_b32 {
        return false;
    }
    match op {
        Operand::ExecLo => st.exec_is_full,
        Operand::VccLo => st.vcc_holds_full,
        Operand::Sgpr(s) if (wave32 && s < 106) || (!wave32 && s < 105) => {
            ((st.sgpr_holds_full >> s) & 1) != 0
        }
        _ => false,
    }
}

fn dst_writes_vcc(dst: ScalarDst, wave32: bool) -> bool {
    match dst {
        ScalarDst::VccLo => true,
        ScalarDst::VccHi => !wave32,
        _ => false,
    }
}

fn inst_writes_vcc_mask(op: &Inst, wave32: bool) -> bool {
    match *op {
        Inst::Sop1 { sdst, .. }
        | Inst::Sop2 { sdst, .. }
        | Inst::SopkMovI32 { sdst, .. }
        | Inst::Sopk { sdst, .. }
        | Inst::VopCarry { sdst, .. }
        | Inst::Smem { sdst, .. } => dst_writes_vcc(sdst, wave32),
        Inst::Vopc { dst, .. } | Inst::Vcmp { dst, .. } => dst_writes_vcc(dst, wave32),
        Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, vdst, .. } => {
            vdst == 106 || (!wave32 && vdst == 107)
        }
        Inst::Sdwa(ref i) if matches!(i.op, hamlet_rdna::SdwaOp::Vopc(_)) => {
            dst_writes_vcc(i.sdst, wave32)
        }
        Inst::Dpp(ref i) if matches!(i.op, hamlet_rdna::DppOp::Vopc(_)) => true,
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => {
            inst_writes_vcc_mask(inst, wave32)
        }
        _ => false,
    }
}

/// Transfer function for `ExecFullState` across one RDNA 2 instruction.
pub(super) fn step_exec_full_state(st: ExecFullState, op: &Inst, wave32: bool) -> ExecFullState {
    // Pre-kill queries against old `st`.
    let mut new_exec = st.exec_is_full;
    let mut set_sgpr: Option<u8> = None;
    let mut set_vcc_full = false;

    match *op {
        Inst::Sop1 { op: sop, sdst, src0 } => match sop {
            ScalarAlu1Op::MovB32 | ScalarAlu1Op::MovB64 => {
                let is_b32 = sop == ScalarAlu1Op::MovB32;
                let full = operand_holds_full(st, src0, is_b32, wave32);
                match sdst {
                    ScalarDst::ExecLo => new_exec = full,
                    ScalarDst::ExecHi => {
                        if !wave32 {
                            new_exec = false;
                        }
                    }
                    ScalarDst::Sgpr(s) if full && ((wave32 && s < 106) || (!wave32 && s < 105)) => {
                        set_sgpr = Some(s);
                    }
                    ScalarDst::VccLo if full => set_vcc_full = true,
                    _ => {}
                }
            }
            ScalarAlu1Op::AndSaveExecB64
            | ScalarAlu1Op::OrSaveExecB64
            | ScalarAlu1Op::AndN2SaveExecB64
            | ScalarAlu1Op::XorSaveExecB64 => {
                if st.exec_is_full {
                    match sdst {
                        ScalarDst::Sgpr(s) if (wave32 && s < 106) || (!wave32 && s < 105) => {
                            set_sgpr = Some(s);
                        }
                        ScalarDst::VccLo => set_vcc_full = true,
                        _ => {}
                    }
                }
                new_exec = sop == ScalarAlu1Op::OrSaveExecB64 && st.exec_is_full;
            }
            _ if sop.is_saveexec() => {
                let is_b32 = sop.is_exec_b32();
                let width_ok = wave32 || !is_b32;
                let saved_full = !sop.is_wrexec() && st.exec_is_full && width_ok;
                if saved_full {
                    match sdst {
                        ScalarDst::Sgpr(s) if (wave32 && s < 106) || (!wave32 && s < 105) => {
                            set_sgpr = Some(s);
                        }
                        ScalarDst::VccLo => set_vcc_full = true,
                        _ => {}
                    }
                }
                new_exec = matches!(
                    sop,
                    ScalarAlu1Op::OrSaveExecB32 | ScalarAlu1Op::OrSaveExecB64
                ) && st.exec_is_full
                    && width_ok;
            }
            _ => {
                if inst_writes_exec(op) {
                    new_exec = false;
                }
            }
        },
        Inst::Sop2 { op: sop, sdst: ScalarDst::ExecLo, src0, src1 }
            if matches!(sop, ScalarAlu2Op::OrB32 | ScalarAlu2Op::OrB64) =>
        {
            let is_b32 = sop == ScalarAlu2Op::OrB32;
            new_exec = operand_holds_full(st, src0, is_b32, wave32)
                || operand_holds_full(st, src1, is_b32, wave32);
        }
        Inst::Sop2 { op: sop, sdst: ScalarDst::Sgpr(s), src0, src1 }
            if matches!(sop, ScalarAlu2Op::OrB32 | ScalarAlu2Op::OrB64) =>
        {
            let is_b32 = sop == ScalarAlu2Op::OrB32;
            if ((wave32 && s < 106) || (!wave32 && s < 105))
                && (operand_holds_full(st, src0, is_b32, wave32)
                    || operand_holds_full(st, src1, is_b32, wave32))
            {
                set_sgpr = Some(s);
            }
        }
        Inst::Sop2 { op: sop, sdst: ScalarDst::VccLo, src0, src1 }
            if matches!(sop, ScalarAlu2Op::OrB32 | ScalarAlu2Op::OrB64) =>
        {
            let is_b32 = sop == ScalarAlu2Op::OrB32;
            if operand_holds_full(st, src0, is_b32, wave32)
                || operand_holds_full(st, src1, is_b32, wave32)
            {
                set_vcc_full = true;
            }
        }
        _ => {
            if inst_writes_exec(op) {
                // In Wave32, writes to EXEC_HI alone are hardware no-ops.
                let exec_hi_only = wave32
                    && matches!(
                        *op,
                        Inst::Sop1 { sdst: ScalarDst::ExecHi, .. }
                            | Inst::Sop2 { sdst: ScalarDst::ExecHi, .. }
                            | Inst::SopkMovI32 { sdst: ScalarDst::ExecHi, .. }
                            | Inst::Sopk { sdst: ScalarDst::ExecHi, .. }
                            | Inst::Smem { sdst: ScalarDst::ExecHi, .. }
                            | Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst: 127, .. }
                            | Inst::Vop3Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst: 127, .. }
                            | Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, vdst: 127, .. }
                    );
                if !exec_hi_only {
                    new_exec = false;
                }
            }
        }
    }

    // Kill overwritten SGPRs (and in Wave64, also kill `w - 1` because writing `s+1` clobbers pair `(s, s+1)`).
    let mut new_sgpr = st.sgpr_holds_full;
    let mut written = [false; 106];
    mark_written_sgprs(&mut written, op, wave32);
    for (w, &is_w) in written.iter().enumerate() {
        if is_w {
            new_sgpr &= !(1u128 << w);
            if !wave32 && w > 0 {
                new_sgpr &= !(1u128 << (w - 1));
            }
        }
    }
    if let Some(s) = set_sgpr {
        new_sgpr |= 1u128 << s;
    }

    let new_vcc = if set_vcc_full {
        true
    } else if inst_writes_vcc_mask(op, wave32) {
        false
    } else {
        st.vcc_holds_full
    };

    ExecFullState {
        exec_is_full: new_exec,
        sgpr_holds_full: new_sgpr,
        vcc_holds_full: new_vcc,
    }
}

/// Forward fixed-point over `ir.blocks` tracking full-EXEC and full-holding SGPR/VCC copies
/// across `s_*_saveexec` -> `s_mov exec` / `s_or exec, exec, s_saved` reconvergence.
/// Lifted HW-RT blocks (`lifted`) are treated conservatively as `ExecFullState::bottom()` on
/// both entry and exit so arbitrary callback execution never falsely assumes full `EXEC`.
pub(super) fn compute_exec_full_entry(
    ir: &IrModule,
    wave32: bool,
    lifted: &HashMap<u32, ray_query_lift::LiftedBvh64Loop>,
) -> Vec<ExecFullState> {
    let n = ir.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut entry: Vec<Option<ExecFullState>> = vec![None; n];
    entry[0] = Some(if lifted.contains_key(&0) {
        ExecFullState::bottom()
    } else {
        ExecFullState::entry_full()
    });
    let mut worklist = vec![0usize];
    while let Some(u) = worklist.pop() {
        let Some(mut st) = entry[u] else {
            continue;
        };
        let bb = &ir.blocks[u];
        if lifted.contains_key(&(u as u32)) {
            st = ExecFullState::bottom();
        } else {
            for d in &bb.insts {
                st = step_exec_full_state(st, &d.op, wave32);
            }
        }
        for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
            let v = t as usize;
            if v >= n {
                continue;
            }
            let incoming = if lifted.contains_key(&t) {
                ExecFullState::bottom()
            } else {
                st
            };
            let next = match entry[v] {
                None => incoming,
                Some(prev) => prev.meet(incoming),
            };
            if entry[v] != Some(next) {
                entry[v] = Some(next);
                worklist.push(v);
            }
        }
    }
    entry
        .into_iter()
        .map(|o| o.unwrap_or_else(ExecFullState::bottom))
        .collect()
}
