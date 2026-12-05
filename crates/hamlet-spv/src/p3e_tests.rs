//! Milestone 6 phase 3E: structured CFG lowering (classes A to D, mesh phases) and the
//! one-lookup multi-dword loads. Every module must pass `spirv-val --target-env vulkan1.4`.

use crate::cfg::{self, CfgClass, Node};
use crate::spv_defs::*;
use crate::{CompiledShader, compile_rdna_to_spirv, set_legacy_override, validate_spirv};
use hamlet_ir::{BasicBlock, CompileOptions, MESH_LOCAL_SIZE, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn sd(n: u8) -> ScalarDst {
    ScalarDst::Sgpr(n)
}

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn int(i: i32) -> Operand {
    Operand::InlineInt(i)
}

fn compute() -> CompileOptions {
    // 6 user SGPRs, TGID_X/Y/Z, TIDIG xyz (the census compute ABI).
    let rsrc2 = (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (2 << 11);
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, rsrc2, false)),
        use_page_table: true,
        ..Default::default()
    }
}

fn pixel() -> CompileOptions {
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false);
    CompileOptions { abi: Some(abi.with_ps_input_ena(0x2)), use_page_table: true, ..Default::default() }
}

fn mesh() -> CompileOptions {
    CompileOptions {
        local_size: [MESH_LOCAL_SIZE, 1, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, 0x022c_0343, 0x0009_0022, false)),
        use_page_table: true,
        lds_bytes: 16 * 1024,
        ..Default::default()
    }
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    let mut n = 0;
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        n += usize::from((words[i] & 0xFFFF) as u16 == opcode);
        i += len.max(1);
    }
    n
}

/// Compile with the given legacy switches (`cfg`, `bda`) and validate.
fn build(name: &str, words: &[u32], opts: &CompileOptions, legacy_cfg: bool, legacy_bda: bool) -> CompiledShader {
    set_legacy_override(Some(legacy_cfg), Some(legacy_bda));
    let c = compile_rdna_to_spirv(words, opts);
    set_legacy_override(None, None);
    let c = c.unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
    c
}

/// Structured and legacy forms of one program: both valid, the structured one without
/// `OpSwitch`, the legacy one with it.
fn both(name: &str, words: &[u32], opts: &CompileOptions, class: CfgClass, loops: usize) -> CompiledShader {
    let new = build(name, words, opts, false, false);
    assert_eq!(new.cfg_class, class, "{name}: class");
    let old = build(&format!("{name} (legacy)"), words, opts, true, true);
    if class == CfgClass::Single {
        assert_eq!(count_op(&new.spirv, OP_SWITCH), 0, "{name}");
    } else {
        assert_eq!(count_op(&old.spirv, OP_SWITCH), 1, "{name}: legacy keeps the state machine");
    }
    if class != CfgClass::Irreducible {
        assert_eq!(count_op(&new.spirv, OP_SWITCH), 0, "{name}: no OpSwitch");
        let mesh_loop = usize::from(opts.abi.is_some_and(|a| a.stage == ShaderStage::Mesh));
        assert_eq!(count_op(&new.spirv, OP_LOOP_MERGE), loops + mesh_loop, "{name}: loop constructs");
    } else {
        assert_eq!(count_op(&new.spirv, OP_SWITCH), 1, "{name}: class D keeps the state machine");
    }
    new
}

fn store_result(a: &mut RdnaAssembler, src: u8) {
    // global_store_dword v[0:1] (address from s[0:1] via v0/v1), data in a VGPR.
    a.vop1(VectorAlu1Op::MovB32, 2, s(src));
    a.vop1(VectorAlu1Op::MovB32, 0, s(0));
    a.vop1(VectorAlu1Op::MovB32, 1, s(1));
    a.global_mem(GlobalMemOp::StoreDword, 0, 0, 2, None, 0);
}

#[test]
fn class_a_single_block() {
    let mut a = RdnaAssembler::new();
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(2), int(5));
    store_result(&mut a, 8);
    a.s_endpgm();
    both("class-a", &a.finish(), &compute(), CfgClass::Single, 0);
}

#[test]
fn class_b_diamond() {
    let mut a = RdnaAssembler::new();
    a.sopc(CmpOp::Eq, false, s(2), int(0));
    a.s_branch(BranchCond::Scc1, "else");
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(2), int(1));
    a.s_branch(BranchCond::Always, "join");
    a.label("else");
    a.sopk_mov_i32(sd(8), 7);
    a.label("join");
    store_result(&mut a, 8);
    a.s_endpgm();
    let words = a.finish();
    let c = both("class-b-diamond", &words, &compute(), CfgClass::Acyclic, 0);
    // No loop: no iteration-guard report (its atomic is the only one beyond the store's).
    let looped = {
        let mut b = RdnaAssembler::new();
        b.sopk_mov_i32(sd(8), 0);
        b.label("l");
        b.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), int(1));
        b.sopc(CmpOp::Lt, false, s(8), s(2));
        b.s_branch(BranchCond::Scc1, "l");
        store_result(&mut b, 8);
        b.s_endpgm();
        build("loop", &b.finish(), &compute(), false, false)
    };
    assert_eq!(count_op(&looped.spirv, OP_ATOMIC_I_ADD), count_op(&c.spirv, OP_ATOMIC_I_ADD) + 1);
}

#[test]
fn class_b_multi_exit_early_return() {
    let mut a = RdnaAssembler::new();
    a.sopc(CmpOp::Eq, false, s(2), int(0));
    a.s_branch(BranchCond::Scc1, "out");
    a.sopc(CmpOp::Eq, false, s(3), int(1));
    a.s_branch(BranchCond::Scc0, "b2");
    store_result(&mut a, 2);
    a.s_endpgm();
    a.label("b2");
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(3), int(2));
    a.s_branch(BranchCond::ExecZ, "out");
    store_result(&mut a, 8);
    a.label("out");
    a.s_endpgm();
    both("class-b-multi-exit", &a.finish(), &compute(), CfgClass::Acyclic, 0);
}

#[test]
fn class_c_single_loop() {
    let mut a = RdnaAssembler::new();
    a.sopk_mov_i32(sd(8), 0);
    a.label("loop");
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), int(1));
    a.sopc(CmpOp::Lt, false, s(8), s(2));
    a.s_branch(BranchCond::Scc1, "loop");
    store_result(&mut a, 8);
    a.s_endpgm();
    let c = both("class-c-loop", &a.finish(), &compute(), CfgClass::Loops, 1);
    // Loop guard: counter limit and the report atomic.
    assert!(count_op(&c.spirv, OP_ATOMIC_I_ADD) >= 1, "report_cfg_guard emitted");
}

#[test]
fn class_c_nested_loops_and_early_exit() {
    let mut a = RdnaAssembler::new();
    a.sopk_mov_i32(sd(8), 0);
    a.label("outer");
    a.sopk_mov_i32(sd(9), 0);
    a.label("inner");
    a.sop2(ScalarAlu2Op::AddU32, sd(9), s(9), int(1));
    // Early exit out of both loops.
    a.sopc(CmpOp::Eq, false, s(9), s(4));
    a.s_branch(BranchCond::Scc1, "done");
    a.sopc(CmpOp::Lt, false, s(9), s(3));
    a.s_branch(BranchCond::Scc1, "inner");
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), int(1));
    a.sopc(CmpOp::Lt, false, s(8), s(2));
    a.s_branch(BranchCond::Scc1, "outer");
    a.label("done");
    store_result(&mut a, 8);
    a.s_endpgm();
    let words = a.finish();
    let c = both("class-c-nested", &words, &compute(), CfgClass::Loops, 2);
    let ir = hamlet_ir::lower_program(&decode_program(&words).unwrap(), &compute()).unwrap();
    let st = cfg::analyze(&ir.blocks);
    assert_eq!((st.loops, st.max_depth), (2, 2));
    assert!(c.spirv.len() > 5);
}

#[test]
fn class_c_pixel_loop_with_kill() {
    // A pixel loop around an export: the kill branch (OpTerminateInvocation) sits inside a
    // guarded block of a loop construct.
    let mut a = RdnaAssembler::new();
    a.sopk_mov_i32(sd(20), 0);
    a.label("l");
    a.sop2(ScalarAlu2Op::AddU32, sd(20), s(20), int(1));
    a.sopc(CmpOp::Lt, false, s(20), int(3));
    a.s_branch(BranchCond::Scc1, "l");
    a.vop1(VectorAlu1Op::MovB32, 0, s(20));
    a.inst(Inst::Exp {
        target: ExpTarget::Mrt(0),
        en: 0xF,
        compr: false,
        done: true,
        vm: true,
        vsrc: [0, 0, 0, 0],
    });
    a.s_endpgm();
    both("class-c-pixel", &a.finish(), &pixel(), CfgClass::Loops, 1);
}

#[test]
fn class_d_irreducible_falls_back() {
    let mut a = RdnaAssembler::new();
    a.sopc(CmpOp::Eq, false, s(2), int(0));
    a.s_branch(BranchCond::Scc1, "b");
    a.label("a");
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), int(1));
    a.sopc(CmpOp::Lt, false, s(8), int(10));
    a.s_branch(BranchCond::Scc1, "b");
    a.s_branch(BranchCond::Always, "end");
    a.label("b");
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), int(2));
    a.sopc(CmpOp::Lt, false, s(8), int(20));
    a.s_branch(BranchCond::Scc1, "a");
    a.label("end");
    store_result(&mut a, 8);
    a.s_endpgm();
    both("class-d", &a.finish(), &compute(), CfgClass::Irreducible, 0);
}

#[test]
fn mesh_phase_loop_with_barrier_in_loop() {
    // A barrier inside a loop: the phase loop resumes the chain inside the loop body.
    let mut a = RdnaAssembler::new();
    a.sopk_mov_i32(sd(20), 0);
    a.label("l");
    a.sop2(ScalarAlu2Op::AddU32, sd(20), s(20), int(1));
    a.s_barrier();
    a.sopc(CmpOp::Lt, false, s(20), int(3));
    a.s_branch(BranchCond::Scc1, "l");
    a.s_endpgm();
    let c = both("mesh-loop", &a.finish(), &mesh(), CfgClass::Loops, 1);
    // The phase barrier stays the only barrier site besides the startup one.
    assert_eq!(count_op(&c.spirv, OP_CONTROL_BARRIER), 2);
    assert_eq!(count_op(&c.spirv, OP_SET_MESH_OUTPUTS_EXT), 1);
}

#[test]
fn mesh_ngg_triangle_structured() {
    use hamlet_rdna::kernels::{NggTriangle, kernel_ngg_triangle};
    let words = kernel_ngg_triangle(NggTriangle { params: 2, clip: true });
    let c = build("ngg", &words, &mesh(), false, false);
    assert_eq!(count_op(&c.spirv, OP_SWITCH), 0);
    // Linear barrier phase mode eliminates the outer phase loop (`OP_LOOP_MERGE == 0`) and emits
    // startup + 3 phase barriers + epilogue barrier = 5 uniform workgroup barriers.
    assert_eq!(count_op(&c.spirv, OP_LOOP_MERGE), 0);
    assert_eq!(count_op(&c.spirv, OP_CONTROL_BARRIER), 5);
}

// ---------------------------------------------------------------------------------------------
// Region order: simulate the guarded chain against direct execution on random graphs.
// ---------------------------------------------------------------------------------------------

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

const DONE: u32 = u32::MAX;
const STEPS: usize = 400;

/// Successor chosen on the `visit`-th execution of `b` (deterministic).
fn decide(b: &BasicBlock, visit: u32) -> u32 {
    let h = (b.id as u64 * 0x9e37_79b9 + visit as u64 * 0x85eb_ca6b).wrapping_mul(0xc2b2_ae35) >> 7;
    match (b.branch_target, b.fallthrough) {
        (Some(t), Some(f)) => {
            if h % 3 == 0 {
                f
            } else {
                t
            }
        }
        (Some(t), None) => t,
        (None, Some(f)) => f,
        (None, None) => DONE,
    }
}

fn direct(blocks: &[BasicBlock]) -> Vec<u32> {
    let mut visits = vec![0u32; blocks.len()];
    let mut trace = Vec::new();
    let mut cur = 0u32;
    while cur != DONE && trace.len() < STEPS {
        trace.push(cur);
        let b = &blocks[cur as usize];
        cur = decide(b, visits[cur as usize]);
        visits[b.id as usize] += 1;
    }
    trace
}

fn node_entry(nd: &Node) -> u32 {
    match *nd {
        Node::Block(k) => k,
        Node::Loop { header, .. } => header,
    }
}

fn chain(
    blocks: &[BasicBlock],
    nodes: &[Node],
    next: &mut u32,
    visits: &mut [u32],
    trace: &mut Vec<u32>,
    uncond_first: Option<u32>,
) {
    let mut known_next = uncond_first;
    for nd in nodes {
        if trace.len() >= STEPS {
            return;
        }
        let entry = node_entry(nd);
        let skip_guard = known_next == Some(entry);
        match nd {
            Node::Block(k) => {
                if skip_guard || *next == *k {
                    trace.push(*k);
                    let b = &blocks[*k as usize];
                    *next = decide(b, visits[*k as usize]);
                    visits[*k as usize] += 1;
                    known_next = if skip_guard {
                        b.fallthrough.filter(|_| b.branch_target.is_none())
                    } else {
                        None
                    };
                } else {
                    known_next = None;
                }
            }
            Node::Loop { header, body } => {
                if !skip_guard && *next != *header {
                    known_next = None;
                    continue;
                }
                loop {
                    chain(blocks, body, next, visits, trace, Some(*header));
                    if *next != *header || trace.len() >= STEPS {
                        break;
                    }
                }
                known_next = None;
            }
        }
    }
}

fn random_graph(rng: &mut Lcg, n: usize, back_edges: bool) -> Vec<BasicBlock> {
    (0..n)
        .map(|i| {
            let last = i + 1 == n;
            let fall = (!last).then(|| (i + 1) as u32);
            let r = rng.next();
            let target = if last || r % 4 == 0 {
                None
            } else if back_edges && r % 3 == 0 {
                Some((rng.next() % (i as u64 + 1)) as u32)
            } else {
                Some((i as u64 + 1 + rng.next() % (n - i) as u64).min(n as u64 - 1) as u32)
            };
            let uncond = target.is_some() && r % 5 == 0;
            let fallthrough = if uncond { None } else { fall };
            let insts = if fallthrough.is_some() && target.is_some() {
                vec![DecodedInst {
                    pc_bytes: 4 * i as u32,
                    size_bytes: 4,
                    op: Inst::Branch { cond: BranchCond::Scc1, rel_dwords: 0 },
                }]
            } else {
                Vec::new()
            };
            BasicBlock {
                id: i as u32,
                start_pc: 4 * i as u32,
                insts,
                fallthrough,
                branch_target: target,
            }
        })
        .collect()
}

#[test]
fn guarded_chain_matches_direct_execution() {
    let mut rng = Lcg(0x5eed);
    let mut by_class = [0usize; 4];
    for case in 0..4000 {
        let n = 2 + (rng.next() % 24) as usize;
        let blocks = random_graph(&mut rng, n, case % 4 != 0);
        let st = cfg::analyze(&blocks);
        by_class[st.class as usize] += 1;
        if st.class == CfgClass::Irreducible {
            continue;
        }
        let want = direct(&blocks);

        let mut next = 0u32;
        let mut visits = vec![0u32; n];
        let mut got = Vec::new();
        let uncond = st.root.first().is_some_and(|nd| node_entry(nd) == 0).then_some(0);
        chain(&blocks, &st.root, &mut next, &mut visits, &mut got, uncond);
        assert_eq!(got, want, "case {case}: {blocks:?}\n{:?}", st.root);
        if want.len() < STEPS {
            assert_eq!(next, DONE, "case {case}: chain ends after the last block");
        }
    }
    assert!(by_class[CfgClass::Acyclic as usize] > 100 && by_class[CfgClass::Loops as usize] > 100, "{by_class:?}");
    assert!(by_class[CfgClass::Irreducible as usize] > 0, "{by_class:?}");
}

// ---------------------------------------------------------------------------------------------
// One-lookup multi-dword loads (spec section 1.5).
// ---------------------------------------------------------------------------------------------

/// Page-table (u64) loads in a module: `OpLoad` whose result type is the u64 type. Counted by
/// the u64 pointer type id of the PSB entry loads (every table read uses `Aligned 8`).
fn aligned8_loads(words: &[u32]) -> usize {
    let mut n = 0;
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_LOAD && len == 6 && words[i + 4] == MEM_OP_ALIGNED && words[i + 5] == 8 {
            n += 1;
        }
        i += len.max(1);
    }
    n
}

fn smem_x(op: SmemOp, dst: u8) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Smem { op, sdst: sd(dst), sbase: 0, soffset: None, offset: 0x24, glc: false, dlc: false });
    store_result(&mut a, dst + 1);
    a.s_endpgm();
    a.finish()
}

#[test]
fn smem_multi_dword_two_lookups_and_uvec4() {
    // Legacy software PT two-lookup / straddle phi invariant (`HAMLET_SPARSE_VA=0`).
    let _legacy_pt = crate::SparseVaGuard::set(false);
    for (op, n) in [(SmemOp::LoadDwordx2, 2usize), (SmemOp::LoadDwordx4, 4), (SmemOp::LoadDwordx8, 8), (SmemOp::LoadDwordx16, 16)] {
        let words = smem_x(op, 20);
        let new = build(&format!("{op:?}"), &words, &compute(), false, false);
        let old = build(&format!("{op:?} legacy"), &words, &compute(), false, true);
        // Table loads: 2 for the instruction vs n (the store adds 3 in both forms).
        assert_eq!(aligned8_loads(&old.spirv) - aligned8_loads(&new.spirv), n - 2, "{op:?}");
        assert_eq!(count_op(&new.spirv, OP_PHI), n, "{op:?}: one phi per dword");
        let v4 = n / 4;
        let v4_loads = {
            let mut c = 0;
            let mut i = 5;
            let w = &new.spirv;
            while i < w.len() {
                let len = (w[i] >> 16) as usize;
                if (w[i] & 0xFFFF) as u16 == OP_COMPOSITE_EXTRACT {
                    c += 1;
                }
                i += len.max(1);
            }
            c
        };
        assert!(v4_loads >= 4 * v4, "{op:?}: {v4} uvec4 loads");
        assert_eq!(count_op(&old.spirv, OP_PHI), 0);
    }
}

#[test]
fn buffer_and_global_multi_dword_loads_validate() {
    // Legacy software PT `CONTIG_RUN` coalescing & straddle phi invariant (`HAMLET_SPARSE_VA=0`).
    let _legacy_pt = crate::SparseVaGuard::set(false);
    let mut a = RdnaAssembler::new();
    // s[8:11] = buffer descriptor from user SGPRs; v0 offset.
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, sd(8 + k), s(k));
    }
    for (op, vdata) in [(MubufOp::LoadDwordx2, 10u8), (MubufOp::LoadDwordx3, 14), (MubufOp::LoadDwordx4, 20)] {
        a.inst(Inst::Mubuf {
            op,
            vdata,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(int(0)),
            offset: 4,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        });
    }
    a.global_mem(GlobalMemOp::LoadDwordx4, 30, 2, 0, Some(0), 8);
    a.global_mem(GlobalMemOp::LoadDwordx2, 36, 2, 0, None, -4);
    a.vop1(VectorAlu1Op::MovB32, 0, s(0));
    a.vop1(VectorAlu1Op::MovB32, 1, s(1));
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 0, 20, None, 0);
    a.s_endpgm();
    let words = a.finish();
    let new = build("mubuf-global", &words, &compute(), false, false);
    let old = build("mubuf-global legacy", &words, &compute(), false, true);
    // Loads: 3 consecutive Mubuf loads (x2 + x3 + x4) coalesce into 1 fast-path `CONTIG_RUN`
    // lookup (saving 2 dynamic PT lookups on the fast path; static slow-path fallback keeps
    // per-load translation), plus Global x4/x2 + Store x4 -> 8 fewer static 8-byte PT loads
    // (19 legacy vs 11 new: 4 fast-path + 3 fallback helpers + 3 straddle-load + 1 straddle-store).
    assert_eq!(aligned8_loads(&old.spirv) - aligned8_loads(&new.spirv), 8);
    // Global x4 (4 phis) + Global x2 (2 phis) = 6 OpPhis; the 3 coalesced Mubuf loads write
    // VGPRs inside the single cluster fast/slow branches with zero-branch fallback helpers.
    assert_eq!(count_op(&new.spirv, OP_PHI), 6);
}

/// CPU model of the address rule (`load_guest_dwords`) against per-dword translation over the
/// page edges: aligned, unaligned, straddling, the last alias page and outside the space.
#[test]
fn two_lookup_address_rule_is_exact() {
    let table = |page: u64| -> u64 {
        // Odd pages unmapped (zero page at 0x1000_0000), the rest at distinct host bases.
        if page >= 1 << 20 || page % 2 == 1 { 0x1000_0000 } else { 0x4_0000_0000 + page * 0x2_0000 }
    };
    let translate = |va: u64| table(if (va >> 16) < (1 << 20) { va >> 16 } else { 0 }) + (va & 0xFFFF);
    let mut checked = 0;
    for n in [2u64, 3, 4, 8, 16] {
        for page in [0u64, 1, 2, 0xFFFE, 0xFFFF, 0x1_0000, 0xF_FFFE, 0xF_FFFF, 0x10_0000] {
            for off in [0u64, 4, 2, 0xFFC0, 0xFFF0 - 4 * n, 0x1_0000 - 4 * n, 0x1_0000 - 4 * n + 4, 0xFFFE, 0xFFFC] {
                let va = (page << 16) + off;
                let lo = translate(va) - (va & 0xFFFF);
                let last = va + 4 * (n - 1);
                let hi = translate(last) - (last & 0xFFFF);
                let o = va & 0xFFFF;
                let fits = o <= 0x1_0000 - 4 * n;
                for k in 0..n {
                    let want = translate(va + 4 * k);
                    let got = if fits {
                        lo + o + 4 * k
                    } else {
                        (if o + 4 * k < 0x1_0000 { lo } else { hi }) + ((va + 4 * k) & 0xFFFF)
                    };
                    assert_eq!(got, want, "n={n} va={va:#x} k={k}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000);
}
