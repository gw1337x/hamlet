//! M7-V3 ticket 05: Direct Mesh Export (spec Decision 4 + amendments A1 to A3) at the public
//! compile seam. Module-level invariants only: one static `OpSetMeshOutputsEXT`, no barrier
//! beyond the staged lowering's, every `Output` store behind the outputs-set guard, the
//! Workgroup budget, `spirv-val`, and bit-identical staged SPIR-V whenever direct export does
//! not apply. Runtime behaviour (counts, zero-fill, dropped exports) is the `hamlet-d3d12x` GPU
//! parity test. Flag off against the pre-M7-V3 emitter is
//! `wave_geometry_tests::wave_geometry_hot_set_spirv_is_bit_identical_to_m7_v2`.

use crate::mesh_tests::{mesh_opts, spv_insts};
use crate::spv_defs::*;
use crate::{
    CompiledShader, DirectMeshExportGuard, SparseVaGuard, codegen_variant_for_sparse_va, compile_rdna_to_spirv,
    set_hw_rt_override, set_legacy_override, set_spv_opt_override, validate_spirv,
};
use hamlet_ir::{CompileOptions, MeshExportPlan, StagedReason};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::kernels::{AllocPrefix, NggParity, NggTriangle, kernel_ngg_parity, kernel_ngg_triangle};
use hamlet_rdna::{ExpTarget, Inst, Operand, ScalarAlu1Op, ScalarDst, SoppHintOp, VectorAlu1Op};
use std::collections::{HashMap, HashSet};

/// Fast codegen (linear phases when possible) and legacy-CFG overrides for one scope.
struct LoweringGuard;

impl LoweringGuard {
    /// Diagnostics codegen follows the default (on under `cfg(test)`).
    fn set(fast: bool, legacy_cfg: bool) -> Self {
        Self::with_diag(fast, legacy_cfg, None)
    }

    /// Also pins the diagnostics codegen (`HAMLET_SPV_DIAG` / `HAMLET_MESH_DIAG`).
    fn with_diag(fast: bool, legacy_cfg: bool, diag: Option<bool>) -> Self {
        set_spv_opt_override(Some(fast), diag);
        set_legacy_override(Some(legacy_cfg), None);
        Self
    }
}

/// `HAMLET_HW_RT=1` (the live configuration) for one scope.
struct HwRtGuard;

impl HwRtGuard {
    fn set() -> Self {
        set_hw_rt_override(Some(true));
        Self
    }
}

impl Drop for HwRtGuard {
    fn drop(&mut self) {
        set_hw_rt_override(None);
    }
}

impl Drop for LoweringGuard {
    fn drop(&mut self) {
        set_spv_opt_override(None, None);
        set_legacy_override(None, None);
    }
}

fn compile(words: &[u32], opts: &CompileOptions, direct: bool) -> CompiledShader {
    let _g = DirectMeshExportGuard::set(direct);
    compile_rdna_to_spirv(words, opts).unwrap_or_else(|e| panic!("compile (direct {direct}): {e}"))
}

/// The three phase drivers: linear phases (fast codegen), the structured phase loop, and the
/// legacy `OpSwitch` state machine.
const DRIVERS: [(&str, bool, bool); 3] = [("linear", true, false), ("loop", false, false), ("legacy", true, true)];

/// Direct-plan parity kernels (the same shapes as the GPU test).
fn direct_cases() -> Vec<(&'static str, Vec<u32>, CompileOptions)> {
    let base = NggParity::default();
    let mut f16 = mesh_opts(None);
    f16.f16_params.insert(0, Some(16));
    vec![
        ("hoisted", kernel_ngg_parity(base), mesh_opts(None)),
        ("wave0-branch", kernel_ngg_parity(NggParity { hoisted_alloc: false, ..base }), mesh_opts(None)),
        ("multi-barrier", kernel_ngg_parity(NggParity { extra_barriers: 2, ..base }), mesh_opts(None)),
        ("clip-implied-w", kernel_ngg_parity(NggParity { clip: true, pos_w: false, ..base }), mesh_opts(None)),
        (
            "params-compr-partial",
            kernel_ngg_parity(NggParity { params: 3, compr_param: true, partial_en: true, ..base }),
            mesh_opts(None),
        ),
        ("packed-f16", kernel_ngg_parity(NggParity { params: 2, ..base }), f16),
        ("misc", kernel_ngg_parity(NggParity { misc: true, ..base }), mesh_opts(None)),
        ("counts-over-128", kernel_ngg_parity(NggParity { verts: 200, ..base }), mesh_opts(None)),
        ("partial-lanes", kernel_ngg_parity(NggParity { vert_lanes: 70, prim_lanes: 50, ..base }), mesh_opts(None)),
        ("end-early", kernel_ngg_parity(NggParity { end_if_s17: true, ..base }), mesh_opts(None)),
        ("live-sgpr-prefix", kernel_ngg_parity(NggParity { alloc_prefix: AllocPrefix::LiveSgprs, ..base }), mesh_opts(None)),
        ("every-prefix-op", kernel_ngg_parity(NggParity { alloc_prefix: AllocPrefix::Arith, ..base }), mesh_opts(None)),
        ("m0-before-barrier", kernel_ngg_parity(NggParity { alloc_prefix: AllocPrefix::M0BeforeBarrier, ..base }), mesh_opts(None)),
        ("end-after-alloc", kernel_ngg_parity(NggParity { end_after_alloc_waves: 0b10, ..base }), mesh_opts(None)),
        ("ngg-triangle", kernel_ngg_triangle(NggTriangle { params: 2, clip: true }), mesh_opts(None)),
    ]
}

/// Byte size of every type id (scalars, vectors, arrays, structs).
fn type_sizes(insts: &[(u16, Vec<u32>)]) -> HashMap<u32, u64> {
    let consts: HashMap<u32, u64> =
        insts.iter().filter(|(o, ops)| *o == OP_CONSTANT && ops.len() == 3).map(|(_, ops)| (ops[1], ops[2] as u64)).collect();
    let mut size = HashMap::new();
    for (o, ops) in insts {
        let s = match *o {
            OP_TYPE_INT | OP_TYPE_FLOAT => ops[1] as u64 / 8,
            OP_TYPE_BOOL => 4,
            OP_TYPE_VECTOR => size[&ops[1]] * ops[2] as u64,
            OP_TYPE_ARRAY => size[&ops[1]] * consts[&ops[2]],
            OP_TYPE_STRUCT => ops[1..].iter().map(|t| size[t]).sum(),
            _ => continue,
        };
        size.insert(ops[0], s);
    }
    size
}

/// Workgroup variables as `(bytes, pointee type)`.
fn workgroup_vars(insts: &[(u16, Vec<u32>)]) -> Vec<(u64, u32)> {
    let size = type_sizes(insts);
    let ptr: HashMap<u32, u32> = insts
        .iter()
        .filter(|(o, ops)| *o == OP_TYPE_POINTER && ops[1] == SC_WORKGROUP)
        .map(|(_, ops)| (ops[0], ops[2]))
        .collect();
    insts
        .iter()
        .filter(|(o, ops)| *o == OP_VARIABLE && ops.len() >= 3 && ops[2] == SC_WORKGROUP)
        .map(|(_, ops)| (size[&ptr[&ops[0]]], ptr[&ops[0]]))
        .collect()
}

/// `[vec4<f32>; 128]` types (the staged per-attribute buffers).
fn vec4_x128_types(insts: &[(u16, Vec<u32>)]) -> HashSet<u32> {
    let consts: HashMap<u32, u32> =
        insts.iter().filter(|(o, ops)| *o == OP_CONSTANT && ops.len() == 3).map(|(_, ops)| (ops[1], ops[2])).collect();
    let vec4: HashSet<u32> = insts.iter().filter(|(o, ops)| *o == OP_TYPE_VECTOR && ops[2] == 4).map(|(_, ops)| ops[0]).collect();
    insts
        .iter()
        .filter(|(o, ops)| *o == OP_TYPE_ARRAY && vec4.contains(&ops[1]) && consts.get(&ops[2]) == Some(&128))
        .map(|(_, ops)| ops[0])
        .collect()
}

/// Every store to an `Output` variable sits behind the true edge of a branch on
/// `idx < count`, where `count` is the count of the store's kind: `nv` (operand 0 of
/// `OpSetMeshOutputsEXT`) for a per-vertex output, `np` (operand 1) for a per-primitive one
/// (`PerPrimitiveEXT` or `PrimitiveTriangleIndicesEXT`). `count` is either the
/// `OpSetMeshOutputsEXT` operand itself, and the store is dominated by that site, or a load of a
/// Function variable that only ever holds 0 or that operand (so the store is unreachable before
/// the site). A vertex store guarded by `np`, or a primitive store guarded by `nv`, fails.
fn check_output_stores_guarded(name: &str, insts: &[(u16, Vec<u32>)]) {
    // Blocks of the (single) function.
    let mut blocks: Vec<(u32, Vec<usize>)> = Vec::new(); // (label, instruction indices)
    for (i, (o, ops)) in insts.iter().enumerate() {
        if *o == OP_LABEL {
            blocks.push((ops[0], Vec::new()));
        } else if let Some(b) = blocks.last_mut()
            && *o != OP_FUNCTION_END
        {
            b.1.push(i);
        }
    }
    let index: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.0, i)).collect();
    let n = blocks.len();
    let mut succ = vec![Vec::new(); n];
    for (b, (_, body)) in blocks.iter().enumerate() {
        let &last = body.last().expect("block has a terminator");
        let (o, ops) = &insts[last];
        let targets: Vec<u32> = match *o {
            OP_BRANCH => vec![ops[0]],
            OP_BRANCH_CONDITIONAL => vec![ops[1], ops[2]],
            OP_SWITCH => std::iter::once(ops[1]).chain(ops[2..].chunks(2).map(|c| c[1])).collect(),
            _ => vec![],
        };
        succ[b] = targets.iter().map(|t| index[t]).collect();
    }
    let mut preds = vec![Vec::new(); n];
    for (b, ss) in succ.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    // Iterative dominators (block 0 = entry).
    let all: HashSet<usize> = (0..n).collect();
    let mut dom: Vec<HashSet<usize>> = (0..n).map(|b| if b == 0 { HashSet::from([0]) } else { all.clone() }).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut d = preds[b].iter().map(|&p| dom[p].clone()).reduce(|a, x| a.intersection(&x).copied().collect()).unwrap_or_default();
            d.insert(b);
            if d != dom[b] {
                dom[b] = d;
                changed = true;
            }
        }
    }

    let (set_i, set_ops) = insts.iter().enumerate().find(|(_, (o, _))| *o == OP_SET_MESH_OUTPUTS_EXT).map(|(i, (_, ops))| (i, ops)).unwrap();
    let set_block = blocks.iter().position(|b| b.1.contains(&set_i)).unwrap();
    let zero: HashSet<u32> =
        insts.iter().filter(|(o, ops)| *o == OP_CONSTANT && ops.len() == 3 && ops[2] == 0).map(|(_, ops)| ops[1]).collect();
    // Per kind (0 = vertex / `nv`, 1 = primitive / `np`): the `OpSetMeshOutputsEXT` operand, the
    // Function variables that store it, and the `idx < count` guards (whether `count` is the
    // operand itself or a load of such a variable).
    let mut guards: [HashMap<u32, bool>; 2] = Default::default();
    for (kind, kind_guards) in guards.iter_mut().enumerate() {
        let count = set_ops[kind];
        let vars: HashSet<u32> = insts.iter().filter(|(o, ops)| *o == OP_STORE && ops[1] == count).map(|(_, ops)| ops[0]).collect();
        for (o, ops) in insts {
            if *o == OP_STORE && vars.contains(&ops[0]) {
                assert!(ops[1] == count || zero.contains(&ops[1]), "{name}: count variable %{} written with %{}", ops[0], ops[1]);
            }
        }
        let loads: HashSet<u32> = insts.iter().filter(|(o, ops)| *o == OP_LOAD && vars.contains(&ops[2])).map(|(_, ops)| ops[1]).collect();
        for (o, ops) in insts {
            if *o == OP_U_LESS_THAN && (ops[3] == count || loads.contains(&ops[3])) {
                kind_guards.insert(ops[1], ops[3] == count);
            }
        }
    }

    let output: HashSet<u32> =
        insts.iter().filter(|(o, ops)| *o == OP_VARIABLE && ops.len() >= 3 && ops[2] == SC_OUTPUT).map(|(_, ops)| ops[1]).collect();
    let per_primitive: HashSet<u32> = insts
        .iter()
        .filter(|(o, ops)| {
            *o == OP_DECORATE
                && (ops[1..] == [DEC_PER_PRIMITIVE_EXT] || ops[1..] == [DEC_BUILTIN, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT])
        })
        .map(|(_, ops)| ops[0])
        .filter(|v| output.contains(v))
        .collect();
    // Output pointer -> kind (access chains inherit their base's kind).
    let mut kind_of: HashMap<u32, usize> = output.iter().map(|&v| (v, usize::from(per_primitive.contains(&v)))).collect();
    for (o, ops) in insts {
        if *o == OP_ACCESS_CHAIN
            && let Some(&k) = kind_of.get(&ops[2])
        {
            kind_of.insert(ops[1], k);
        }
    }
    let mut stores = [0; 2];
    for (b, (_, body)) in blocks.iter().enumerate() {
        for &i in body {
            let (o, ops) = &insts[i];
            let Some(&kind) = (*o == OP_STORE).then(|| kind_of.get(&ops[0])).flatten() else {
                continue;
            };
            stores[kind] += 1;
            let after_set = dom[b].contains(&set_block) && (b != set_block || i > set_i);
            let guarded = dom[b].iter().any(|&h| {
                let (o, ops) = &insts[*blocks[h].1.last().unwrap()];
                *o == OP_BRANCH_CONDITIONAL
                    && dom[b].contains(&index[&ops[1]])
                    && guards[kind].get(&ops[0]).is_some_and(|&direct_operand| after_set || !direct_operand)
            });
            let count = ["nv", "np"][kind];
            assert!(guarded, "{name}: Output store (instruction {i}) not behind `idx < {count}` after the outputs are set");
        }
    }
    assert!(stores[0] > 0 && stores[1] > 0, "{name}: vertex / primitive Output stores {stores:?}");
}

/// Hamlet-declared Workgroup bytes (every Workgroup variable except the guest LDS array).
fn hamlet_workgroup_bytes(c: &CompiledShader, insts: &[(u16, Vec<u32>)]) -> u64 {
    let guest = if c.uses_lds { ((c.lds_bytes / 4).max(16) * 4) as u64 } else { 0 };
    workgroup_vars(insts).iter().map(|v| v.0).sum::<u64>() - guest
}

#[test]
fn direct_modules_hold_the_mesh_export_invariants() {
    let mut checked = 0;
    for ((driver, fast, legacy), diag) in DRIVERS.into_iter().flat_map(|d| [(d, false), (d, true)]) {
        let _l = LoweringGuard::with_diag(fast, legacy, Some(diag));
        for (case, words, opts) in direct_cases() {
            let name = format!("{case}/{driver}{}", if diag { "/diag" } else { "" });
            let staged = compile(&words, &opts, false);
            let direct = compile(&words, &opts, true);
            assert!(matches!(direct.mesh_export_plan, Some(MeshExportPlan::Direct { .. })), "{name}: {:?}", direct.mesh_export_plan);
            assert_ne!(staged.spirv, direct.spirv, "{name}: direct lowering not used");
            validate_spirv(&direct.spirv).unwrap_or_else(|e| panic!("{name}: spirv-val:\n{e}"));
            let insts = spv_insts(&direct.spirv);
            let s_insts = spv_insts(&staged.spirv);
            let count = |is: &[(u16, Vec<u32>)], op: u16| is.iter().filter(|(o, _)| *o == op).count();
            assert_eq!(count(&insts, OP_SET_MESH_OUTPUTS_EXT), 1, "{name}: OpSetMeshOutputsEXT");
            // A3: no barrier beyond the staged lowering's for the same shader.
            assert_eq!(count(&insts, OP_CONTROL_BARRIER), count(&s_insts, OP_CONTROL_BARRIER), "{name}: OpControlBarrier");
            check_output_stores_guarded(&name, &insts);
            // No `[vec4; 128]` staging array, and the Hamlet Workgroup budget.
            let v4 = vec4_x128_types(&insts);
            assert!(workgroup_vars(&insts).iter().all(|(_, t)| !v4.contains(t)), "{name}: staging array in direct mode");
            let misc = case == "misc";
            let budget = if misc { 512 + 2 * 512 } else { 512 };
            let bytes = hamlet_workgroup_bytes(&direct, &insts);
            assert!(bytes <= budget, "{name}: {bytes} Hamlet Workgroup bytes");
            checked += 1;
        }
    }
    assert_eq!(checked, 2 * 3 * direct_cases().len());
}

/// The title's hot-set mesh shaders (captured `m6p3a1` corpus; skipped when absent) lower in
/// direct mode under every driver and sparse-VA mode: spirv-val clean, one guarded
/// `OpSetMeshOutputsEXT`, no extra barrier and no `[vec4; 128]` staging array.
#[test]
fn hot_set_mesh_shaders_lower_in_direct_mode() {
    use crate::wave_geometry_tests::{CORPUS_DIR, hot_set_opts};
    let dir = std::path::Path::new(CORPUS_DIR);
    if !dir.exists() {
        eprintln!("[direct-mesh] skipping: shader corpus {CORPUS_DIR} not present");
        return;
    }
    let _rt = HwRtGuard::set();
    let opts = hot_set_opts(hamlet_ir::ShaderStage::Mesh, false);
    for hash in ["bd395566537897bc", "162af6a475f5649d", "5ef77f6f0ce1c9fd"] {
        let bytes = std::fs::read(dir.join(format!("Geometry_{hash}.bin"))).expect("hot-set shader");
        let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        for sparse in [false, true] {
            let _va = SparseVaGuard::set(sparse);
            for (driver, fast, legacy) in DRIVERS {
                let _l = LoweringGuard::set(fast, legacy);
                let name = format!("{hash}/sparse{}/{driver}", sparse as u8);
                let staged = compile(&words, &opts, false);
                let direct = compile(&words, &opts, true);
                assert_eq!(direct.mesh_export_plan, Some(MeshExportPlan::Direct { alloc_phase: 2 }), "{name}");
                validate_spirv(&direct.spirv).unwrap_or_else(|e| panic!("{name}: spirv-val:
{e}"));
                let (si, di) = (spv_insts(&staged.spirv), spv_insts(&direct.spirv));
                let count = |is: &[(u16, Vec<u32>)], op: u16| is.iter().filter(|(o, _)| *o == op).count();
                assert_eq!(count(&di, OP_SET_MESH_OUTPUTS_EXT), 1, "{name}: OpSetMeshOutputsEXT");
                assert_eq!(count(&di, OP_CONTROL_BARRIER), count(&si, OP_CONTROL_BARRIER), "{name}: OpControlBarrier");
                check_output_stores_guarded(&name, &di);
                let v4 = vec4_x128_types(&di);
                assert!(workgroup_vars(&di).iter().all(|(_, t)| !v4.contains(t)), "{name}: staging array in direct mode");
                let (sb, db) = (hamlet_workgroup_bytes(&staged, &si), hamlet_workgroup_bytes(&direct, &di));
                assert!(db <= 512, "{name}: {db} Hamlet Workgroup bytes");
                eprintln!(
                    "[direct-mesh] {name}: Hamlet Workgroup {sb} -> {db} B, words {} -> {}",
                    staged.spirv.len(),
                    direct.spirv.len()
                );
            }
        }
    }
}

/// Under fast codegen the staged lowering keeps its `[vec4; 128]` Workgroup buffers (2 KiB per
/// attribute), and direct export removes them: `pos` + `clip` + 3 params = 10 KiB.
#[test]
fn direct_export_drops_the_staged_workgroup_buffers() {
    let _l = LoweringGuard::set(true, false);
    let words = kernel_ngg_parity(NggParity { clip: true, params: 3, ..NggParity::default() });
    let opts = mesh_opts(None);
    let staged = compile(&words, &opts, false);
    let direct = compile(&words, &opts, true);
    let (si, di) = (spv_insts(&staged.spirv), spv_insts(&direct.spirv));
    assert_eq!(hamlet_workgroup_bytes(&staged, &si) - hamlet_workgroup_bytes(&direct, &di), 5 * 2048);
    assert_eq!(hamlet_workgroup_bytes(&direct, &di), 16, "alloc word + 3 vote words");
}

/// A program that runs straight to its exports in the allocation phase (no barrier).
fn staged_export_in_alloc_phase() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal((1 << 12) | 3));
    a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
    a.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 1, 2, 3], compr: false, done: false, vm: false });
    a.inst(Inst::Exp { target: ExpTarget::Prim, en: 0x1, vsrc: [4, 0, 0, 0], compr: false, done: true, vm: false });
    a.s_endpgm();
    a.finish()
}

/// The title's shape with a VALU op before the alloc, so A1 does not hoist it.
fn staged_unhoistable_title_shape() -> Vec<u32> {
    use hamlet_rdna::{BranchCond, CmpOp};
    let mut a = RdnaAssembler::new();
    a.s_barrier();
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(11), Operand::InlineInt(0));
    a.s_branch(BranchCond::Scc0, "other");
    a.s_barrier();
    a.vop1(VectorAlu1Op::MovB32, 20, Operand::InlineInt(0));
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal((1 << 12) | 3));
    a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
    a.s_branch(BranchCond::Always, "join");
    a.label("other");
    a.s_barrier();
    a.label("join");
    a.inst(Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, vsrc: [0, 1, 2, 3], compr: false, done: false, vm: false });
    a.inst(Inst::Exp { target: ExpTarget::Prim, en: 0x1, vsrc: [4, 0, 0, 0], compr: false, done: true, vm: false });
    a.s_endpgm();
    a.finish()
}

#[test]
fn staged_plans_keep_the_staged_lowering_bit_for_bit() {
    let unhoistable = staged_unhoistable_title_shape();
    let cases = [("export-in-alloc-phase", staged_export_in_alloc_phase()), ("unhoistable-prefix", unhoistable)];
    for (driver, fast, legacy) in DRIVERS {
        let _l = LoweringGuard::set(fast, legacy);
        for (case, words) in &cases {
            let opts = mesh_opts(None);
            let off = compile(words, &opts, false);
            let on = compile(words, &opts, true);
            assert!(
                matches!(on.mesh_export_plan, Some(MeshExportPlan::Staged(StagedReason::ExportBeforeAllocPhase { .. }))),
                "{case}/{driver}: {:?}",
                on.mesh_export_plan
            );
            assert_eq!(on.spirv, off.spirv, "{case}/{driver}: flag on changed a staged module");
        }
    }
}

#[test]
fn codegen_variant_separates_direct_mesh_export_with_epoch_7() {
    let off = {
        let _g = DirectMeshExportGuard::set(false);
        codegen_variant_for_sparse_va(true)
    };
    let on = {
        let _g = DirectMeshExportGuard::set(true);
        codegen_variant_for_sparse_va(true)
    };
    assert_eq!(off ^ on, 1 << 6, "direct mesh export occupies bit 6 only");
    assert_eq!(on >> 8, 7, "CODEGEN_EPOCH");
}
