//! Phase M7-V2 (Ticket 04) Seam B tests: hardware sparse VA (`32 × 2 GiB` **Sparse VA Chunk**
//! array + 256-byte **Chunk Table**) SPIR-V lowering, cache epoch isolation, `spirv-val`
//! cleanliness, and structural invariants.

use super::*;
use crate::emit::{GUEST_TABLE_PAGES, TYPED_FLOAT, TYPED_W16, typed_buffer_word};
use crate::spv_defs::*;
use hamlet_ir::{CompileOptions, MESH_LOCAL_SIZE, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::kernels::{self, NggTriangle, kernel_ngg_triangle};
use hamlet_rdna::{
    BranchCond, CmpOp, GlobalMemOp, Inst, MimgDim, MimgInst, MimgOp, MtbufOp, MubufAtomicOp,
    MubufOp, Operand, ScalarAlu1Op, ScalarAlu2Op, ScalarDst, SmemOp, VectorAlu2Op,
};
use std::collections::HashMap;
use std::path::Path;

struct SpvOptGuard;

impl SpvOptGuard {
    fn set(fast: Option<bool>, diag: Option<bool>) -> Self {
        set_spv_opt_override(fast, diag);
        Self
    }
}

impl Drop for SpvOptGuard {
    fn drop(&mut self) {
        set_spv_opt_override(None, None);
    }
}

struct LegacyOverrideGuard;

impl LegacyOverrideGuard {
    fn set(cfg: Option<bool>, bda: Option<bool>) -> Self {
        set_legacy_override(cfg, bda);
        Self
    }
}

impl Drop for LegacyOverrideGuard {
    fn drop(&mut self) {
        set_legacy_override(None, None);
    }
}

/// Returns true if a SPIR-V function parameter-type signature matches one of the legacy
/// software page-table cold helpers that sparse VA must never emit:
/// - `[u64, u64]` = `guest_load_fn` / `fallback_load_fn`
/// - `[u64, u64, u64]` = `straddle_load_fn`
/// - `[u64, u64, u64, u32, u64]` = `hoisted_load_*_fn`
/// - `[u64, u64, u64, u64, ...]` = `straddle_store_fn` / `hoisted_store_*_fn` /
///   9-param `typed_store_straddle_fn`
fn is_cold_pt_helper(sig: &[u32], ty_u32: u32, ty_u64: u32) -> bool {
    sig == [ty_u64, ty_u64]
        || sig == [ty_u64, ty_u64, ty_u64]
        || sig == [ty_u64, ty_u64, ty_u64, ty_u32, ty_u64]
        || (sig.len() >= 4 && sig[0..4] == [ty_u64, ty_u64, ty_u64, ty_u64])
}

/// Assert that a SPIR-V module emits zero legacy software page-table cold helper functions.
fn assert_zero_cold_pt_helpers(words: &[u32], ctx: &str) {
    let (_, _, ty_u32, ty_u64) = spv_int_consts(words);
    let insts = spv_insts(words);
    let mut in_fn = false;
    let mut cur_sig: Vec<u32> = Vec::new();
    let mut fn_sigs: Vec<Vec<u32>> = Vec::new();
    for &(op, ops) in &insts {
        if op == OP_FUNCTION {
            in_fn = true;
            cur_sig.clear();
        } else if op == OP_FUNCTION_PARAMETER && in_fn {
            cur_sig.push(ops[0]);
        } else if op == OP_FUNCTION_END && in_fn {
            in_fn = false;
            fn_sigs.push(std::mem::take(&mut cur_sig));
        }
    }
    for sig in &fn_sigs {
        assert!(
            !is_cold_pt_helper(sig, ty_u32, ty_u64),
            "{ctx}: sparse module must emit 0 cold PT helpers, found sig={sig:?}"
        );
    }
}

fn s(r: u8) -> Operand {
    Operand::Sgpr(r)
}

fn compute_opts() -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11) | (16 << 15),
            true,
        )),
        use_page_table: true,
        code_va: Some(0x1000_0000),
        local_size: [8, 4, 1],
        ..Default::default()
    }
}

/// Decode a SPIR-V word stream into `(opcode, operands)` pairs.
fn spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(len >= 1 && i + len <= words.len());
        out.push((op, &words[i + 1..i + len]));
        i += len;
    }
    out
}

/// Collect `OpConstant` values for 32-bit and 64-bit integer constants in a SPIR-V module.
fn spv_int_consts(words: &[u32]) -> (HashMap<u32, u32>, HashMap<u32, u64>, u32, u32) {
    let mut ty_u32 = 0u32;
    let mut ty_u64 = 0u32;
    let mut c32 = HashMap::new();
    let mut c64 = HashMap::new();
    for (op, ops) in spv_insts(words) {
        if op == OP_TYPE_INT && ops.len() == 3 && ops[2] == 0 {
            if ops[1] == 32 {
                ty_u32 = ops[0];
            } else if ops[1] == 64 {
                ty_u64 = ops[0];
            }
        } else if op == OP_CONSTANT {
            if ops[0] == ty_u32 && ops.len() == 3 {
                c32.insert(ops[1], ops[2]);
            } else if ops[0] == ty_u64 && ops.len() == 4 {
                c64.insert(ops[1], (ops[2] as u64) | ((ops[3] as u64) << 32));
            }
        }
    }
    (c32, c64, ty_u32, ty_u64)
}

fn has_u64_struct_non_writable(words: &[u32]) -> bool {
    let insts = spv_insts(words);
    let ty_u64 = insts
        .iter()
        .find_map(|&(op, ops)| {
            (op == OP_TYPE_INT && ops.len() == 3 && ops[1] == 64 && ops[2] == 0).then(|| ops[0])
        })
        .unwrap_or(0);
    let u64_structs: Vec<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| {
            (op == OP_TYPE_STRUCT && ops.len() == 2 && ops[1] == ty_u64).then(|| ops[0])
        })
        .collect();
    insts.iter().any(|&(op, ops)| {
        op == OP_MEMBER_DECORATE
            && ops.len() >= 3
            && u64_structs.contains(&ops[0])
            && ops[1] == 0
            && ops[2] == DEC_NON_WRITABLE
    })
}

/// Assert the core structural invariants of a sparse VA SPIR-V module:
/// - No `null`/`sink` entry-hoist constants (`GUEST_TABLE_PAGES * 8` or `(GUEST_TABLE_PAGES + 1) * 8`)
/// - No 64-bit `OpULessThan` compares (pure 32-bit SALU translation)
/// - `u64` Chunk Table wrapper struct is decorated `NonWritable`
/// - Uses `0x7FFF_FFFF` 2 GiB chunk-offset mask and `16u` upper-32 clamp bound (when any memory access exists)
fn assert_sparse_structural_invariants(words: &[u32], expect_mem_access: bool) {
    let insts = spv_insts(words);
    let (c32, c64, _, ty_u64) = spv_int_consts(words);

    let sink_off = GUEST_TABLE_PAGES as u64 * 8;
    let null_off = (GUEST_TABLE_PAGES as u64 + 1) * 8;
    assert!(
        !c64.values().any(|&v| v == sink_off || v == null_off),
        "sparse VA module must emit 0 null/sink page-table offset constants ({sink_off:#x}/{null_off:#x})"
    );

    assert!(
        has_u64_struct_non_writable(words),
        "sparse VA Chunk Table u64 wrapper struct must be decorated NonWritable"
    );

    // Check 0 64-bit OpULessThan compares (all translation bounds are 32-bit SALU).
    let mut id_ty: HashMap<u32, u32> = HashMap::new();
    for &(op, ops) in &insts {
        match op {
            OP_CONSTANT
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_BITCAST
            | OP_U_CONVERT
            | OP_I_ADD
            | OP_I_SUB
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_SHIFT_LEFT_LOGICAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SELECT
            | OP_LOAD
            | OP_PHI
            | OP_FUNCTION_PARAMETER => {
                if ops.len() >= 2 {
                    id_ty.insert(ops[1], ops[0]);
                }
            }
            _ => {}
        }
    }
    let u64_ult = insts
        .iter()
        .filter(|&&(op, ops)| {
            op == OP_U_LESS_THAN
                && ops.len() == 4
                && id_ty.get(&ops[2]).copied() == Some(ty_u64)
        })
        .count();
    assert_eq!(
        u64_ult, 0,
        "sparse VA translation must emit 0 64-bit OpULessThan compares"
    );

    if expect_mem_access {
        assert!(
            c32.values().any(|&v| v == 0x7FFF_FFFF),
            "sparse VA translation must mask in-chunk offset with 0x7FFF_FFFF (2 GiB)"
        );
        assert!(
            c32.values().any(|&v| v == 16),
            "sparse VA translation must clamp hi32 < 16u (64 GiB)"
        );
        let c0_ids: Vec<u32> = c32.iter().filter_map(|(&id, &v)| (v == 0).then_some(id)).collect();
        let c16_ids: Vec<u32> = c32.iter().filter_map(|(&id, &v)| (v == 16).then_some(id)).collect();
        let c_mask_ids: Vec<u32> = c32
            .iter()
            .filter_map(|(&id, &v)| (v == 0x7FFF_FFFF).then_some(id))
            .collect();
        let masked_off_ids: Vec<u32> = insts
            .iter()
            .filter_map(|&(op, ops)| {
                (op == OP_BITWISE_AND
                    && ops.len() == 4
                    && (c_mask_ids.contains(&ops[2]) || c_mask_ids.contains(&ops[3])))
                    .then(|| ops[1])
            })
            .collect();
        let lt16_ids: Vec<u32> = insts
            .iter()
            .filter_map(|&(op, ops)| {
                (op == OP_U_LESS_THAN && ops.len() == 4 && c16_ids.contains(&ops[3]))
                    .then(|| ops[1])
            })
            .collect();
        // For multi-byte accesses (`translate_sparse_va_sized` / `translate_sparse_va_dyn_sized`),
        // `in_bounds = (hi32 < 16u) && (raw_off32 <= max_off)`; for 1-byte accesses, `in_bounds`
        // is `hi32 < 16u` directly.
        let mut valid_preds: Vec<u32> = lt16_ids.clone();
        for &(op, ops) in &insts {
            if op == OP_LOGICAL_AND
                && ops.len() == 4
                && (lt16_ids.contains(&ops[2]) || lt16_ids.contains(&ops[3]))
            {
                valid_preds.push(ops[1]);
            }
        }
        // Identify every sparse-VA `in_bounds` predicate feeding `select(in_bounds, lo32 & 0x7FFF_FFFF, 0u)`.
        let sparse_in_bounds_ids: Vec<u32> = insts
            .iter()
            .filter_map(|&(op, ops)| {
                (op == OP_SELECT
                    && ops.len() == 5
                    && valid_preds.contains(&ops[2])
                    && masked_off_ids.contains(&ops[3])
                    && c0_ids.contains(&ops[4]))
                    .then(|| ops[2])
            })
            .collect();
        assert!(
            !sparse_in_bounds_ids.is_empty(),
            "sparse VA translation must emit `select(in_bounds, lo32 & 0x7FFF_FFFF, 0u)` OOB/tail offset clamp"
        );
        // Every such `in_bounds` predicate must ALSO clamp `chunk_idx` to 0 (`>= 2` zero-clamping selects per site).
        for &pred in &sparse_in_bounds_ids {
            let zero_selects = insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_SELECT && ops.len() == 5 && ops[2] == pred && c0_ids.contains(&ops[4])
                })
                .count();
            assert!(
                zero_selects >= 2,
                "sparse VA predicate %{pred} must clamp both chunk_idx and chunk_off32 to 0 on OOB/chunk-tail overrun"
            );
        }
    }
}

#[test]
fn sparse_va_flag_override_and_codegen_variant_isolation() {
    set_sparse_va_override(None);
    set_sparse_va_runtime_mode(None);
    if std::env::var_os("HAMLET_SPARSE_VA").is_none() {
        assert!(
            sparse_va_enabled(),
            "HAMLET_SPARSE_VA must default to true (1) when unset"
        );
    }
    assert!(parse_sparse_va_env(None));
    assert!(parse_sparse_va_env(Some("")));
    assert!(parse_sparse_va_env(Some("1")));
    assert!(parse_sparse_va_env(Some("true")));
    assert!(parse_sparse_va_env(Some("ON")));
    assert!(!parse_sparse_va_env(Some("0")));
    assert!(!parse_sparse_va_env(Some(" 0 ")));
    assert!(!parse_sparse_va_env(Some("false")));
    assert!(!parse_sparse_va_env(Some("FALSE")));
    assert!(!parse_sparse_va_env(Some("off")));
    assert!(!parse_sparse_va_env(Some("OFF")));
    assert!(!parse_sparse_va_env(Some("no")));
    assert!(!parse_sparse_va_env(Some("NO")));

    let v_legacy = {
        let _g = SparseVaGuard::set(false);
        assert!(!sparse_va_enabled());
        codegen_variant()
    };
    let v_sparse = {
        let _g = SparseVaGuard::set(true);
        assert!(sparse_va_enabled());
        codegen_variant()
    };

    assert_ne!(
        v_legacy, v_sparse,
        "codegen_variant() must separate legacy PT and sparse VA SPIR-V caches"
    );
    assert_eq!(
        v_sparse ^ v_legacy,
        1u64 << 5,
        "sparse_va_enabled() must occupy bit 5 of codegen_variant()"
    );
    assert_eq!(
        v_legacy >> 8,
        6,
        "CODEGEN_EPOCH must be bumped from 5 to 6"
    );
    assert_eq!(
        v_sparse >> 8,
        6,
        "CODEGEN_EPOCH must be 6 in sparse mode too"
    );
}

#[test]
fn sparse_va_core_loads_stores_and_sub_dword_emit_zero_helpers_and_validate() {
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    // SMEM multi-dword load
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(12),
        sbase: 8,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    // Raw MUBUF multi-dword load + store
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadDwordx4,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreDwordx4,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 16,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    // GLOBAL multi-dword load + store
    a.global_mem(GlobalMemOp::LoadDwordx4, 8, 2, 0, None, 0);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 8, None, 16);
    // 1B and 2B sub-dword loads & stores
    a.global_mem(GlobalMemOp::LoadUbyte, 12, 2, 0, None, 32);
    a.global_mem(GlobalMemOp::LoadSshort, 13, 2, 0, None, 34);
    a.global_mem(GlobalMemOp::StoreByte, 0, 2, 12, None, 36);
    a.global_mem(GlobalMemOp::StoreShort, 0, 2, 13, None, 38);
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("sparse compile");
    validate_spirv(&compiled.spirv).expect("sparse spirv-val");

    let fn_count = spv_insts(&compiled.spirv)
        .iter()
        .filter(|&&(op, _)| op == OP_FUNCTION)
        .count();
    assert_eq!(
        fn_count, 1,
        "sparse VA core loads/stores/sub-dword must emit only `main` (0 cold straddle/fallback/guest_load helpers)"
    );
    assert_sparse_structural_invariants(&compiled.spirv, true);
}

#[test]
fn sparse_va_skips_loop_and_bb_pt_hoisting_diamonds_and_helpers() {
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(12), s(0));
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(13), s(1));
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(20), Operand::InlineInt(4));

    a.label("sparse_loop");
    for (i, dst) in [24u8, 28, 32].into_iter().enumerate() {
        a.inst(Inst::Smem {
            op: SmemOp::LoadDwordx4,
            sdst: ScalarDst::Sgpr(dst),
            sbase: 8,
            soffset: None,
            offset: (i as i32) * 16,
            glc: false,
            dlc: false,
        });
    }
    for (off, vdst) in [(0u16, 4u8), (16u16, 8u8)] {
        a.inst(Inst::Mubuf {
            op: MubufOp::LoadDwordx4,
            vdata: vdst,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: off,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        });
    }
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreDwordx4,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 32,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.global_mem(GlobalMemOp::LoadDwordx4, 12, 0, 0, Some(12), 0);
    a.global_mem(GlobalMemOp::LoadUbyte, 16, 0, 0, Some(12), 16);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 0, 12, Some(12), 32);
    a.global_mem(GlobalMemOp::StoreByte, 0, 0, 16, Some(12), 48);

    a.sop2(ScalarAlu2Op::SubU32, ScalarDst::Sgpr(20), s(20), Operand::InlineInt(1));
    a.s_branch(BranchCond::Scc1, "sparse_loop");
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    let _opt = SpvOptGuard::set(Some(true), Some(false));
    let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("sparse loop compile");
    validate_spirv(&compiled.spirv).expect("sparse loop spirv-val");

    let fn_count = spv_insts(&compiled.spirv)
        .iter()
        .filter(|&&(op, _)| op == OP_FUNCTION)
        .count();
    assert_eq!(
        fn_count, 1,
        "sparse VA loop/BB must emit 0 hoisted_*/fallback_*/straddle_*/guest_load_* helpers"
    );
    assert_sparse_structural_invariants(&compiled.spirv, true);
}

#[test]
fn sparse_va_typed_buffer_store_omits_pt_straddle_and_null_sink() {
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreFormatXyzw,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    let _opt = SpvOptGuard::set(Some(true), Some(false));
    let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("sparse typed store");
    validate_spirv(&compiled.spirv).expect("sparse typed store spirv-val");

    assert_zero_cold_pt_helpers(&compiled.spirv, "typed_buffer_store");
    assert_sparse_structural_invariants(&compiled.spirv, true);
}

#[test]
fn sparse_va_sw_bvh64_uses_single_chunk_table_lookup_and_no_prologue_zero_load() {
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Mimg(MimgInst {
        op: MimgOp::Bvh64IntersectRay,
        vdata: 20,
        vaddr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0],
        nsa_dwords: 3,
        srsrc: 4,
        ssamp: 0,
        dmask: 0xF,
        dim: MimgDim::D1,
        unrm: false,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    }));
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("sparse bvh64 compile");
    validate_spirv(&compiled.spirv).expect("sparse bvh64 spirv-val");

    let insts = spv_insts(&compiled.spirv);
    let fn_starts: Vec<usize> = insts
        .iter()
        .enumerate()
        .filter_map(|(i, &(op, _))| (op == OP_FUNCTION).then_some(i))
        .collect();
    assert_eq!(fn_starts.len(), 2, "expected exactly 1 BVH helper + main");
    let helper_end = insts[fn_starts[0]..]
        .iter()
        .position(|&(op, _)| op == OP_FUNCTION_END)
        .unwrap()
        + fn_starts[0];
    let main_end = insts[fn_starts[1]..]
        .iter()
        .position(|&(op, _)| op == OP_FUNCTION_END)
        .unwrap()
        + fn_starts[1];
    let helper = &insts[fn_starts[0]..=helper_end];
    let main_fn = &insts[fn_starts[1]..=main_end];

    // Entry block (before the first `if (bad)` branch) must perform 0 loads: `translate_sparse_va`
    // is emitted inside `lbl_valid` so invalid/null node pointers skip Chunk Table loads.
    let first_branch_idx = helper
        .iter()
        .position(|&(op, _)| op == OP_BRANCH_CONDITIONAL)
        .expect("BVH helper must branch on invalid node guard");
    let entry_loads = helper[..first_branch_idx]
        .iter()
        .filter(|&&(op, _)| op == OP_LOAD)
        .count();
    assert_eq!(
        entry_loads, 0,
        "sparse VA BVH64 helper must not speculatively load Chunk Table before `if (bad)`"
    );

    let (c32, _, _, _) = spv_int_consts(&compiled.spirv);
    assert!(
        c32.values().any(|&v| v == 0x7FFF_FFC0),
        "sparse VA BVH64 helper must guard Box32 2 GiB chunk-boundary straddle at 0x7FFF_FFC0"
    );

    let helper_u64_loads = helper
        .iter()
        .filter(|&&(op, ops)| op == OP_LOAD && ops.len() >= 5 && ops[3] == MEM_OP_ALIGNED && ops[4] == 8)
        .count();
    assert_eq!(
        helper_u64_loads, 2,
        "sparse VA BVH64 helper must emit 2 Chunk Table u64 loads (lbl_valid base + cold Box32 0x7FFF_FFC0 straddle)"
    );
    let main_u64_loads = main_fn
        .iter()
        .filter(|&&(op, ops)| op == OP_LOAD && ops.len() >= 5 && ops[3] == MEM_OP_ALIGNED && ops[4] == 8)
        .count();
    assert_eq!(
        main_u64_loads, 0,
        "sparse VA main prologue must emit 0 val_zero_page/null/sink u64 loads"
    );
    assert_sparse_structural_invariants(&compiled.spirv, true);
}

#[test]
fn sparse_va_address_math_matches_32x2gib_spec_including_oob_clamp() {
    let spec_translate = |va: u64| -> (u32, u32) {
        const SIXTY_FOUR_GIB: u64 = 32 * (1u64 << 31);
        if va < SIXTY_FOUR_GIB {
            ((va >> 31) as u32, (va & 0x7FFF_FFFF) as u32)
        } else {
            (0, 0)
        }
    };
    let salu_translate = |va: u64| -> (u32, u32) {
        let lo32 = va as u32;
        let hi32 = (va >> 32) as u32;
        let in_space = hi32 < 16;
        let raw_chunk = (hi32 << 1) | (lo32 >> 31);
        let chunk_idx = if in_space { raw_chunk } else { 0 };
        let chunk_off = if in_space { lo32 & 0x7FFF_FFFF } else { 0 };
        (chunk_idx, chunk_off)
    };

    let cases: &[u64] = &[
        0x0,
        0x100_0000,
        0x7FFF_FFFC,
        0x7FFF_FFFF,
        0x8000_0000,
        0xEFFF_FFFC,
        0xF000_0000,
        0xFFFF_FFFC,
        0x1_0000_0000,
        0x1_8000_0000,
        0x7_FFFF_FFF0,
        0xF_8000_0000,
        0xF_FFFF_FFFC,
        0xF_FFFF_FFFF,
        0x10_0000_0000,
        0x10_0000_1234,
        0x10_8000_0000,
        0xFFFF_FFFF_FFFF_FFFC,
        u64::MAX,
    ];
    for &va in cases {
        assert_eq!(
            salu_translate(va),
            spec_translate(va),
            "translate_sparse_va mismatch for guest_va={va:#x}"
        );
    }
    assert_eq!(salu_translate(1u64 << 36), (0, 0));
    assert_eq!(salu_translate((1u64 << 36) + 0x1234_5678), (0, 0));
    assert_eq!(salu_translate(u64::MAX), (0, 0));
}

#[test]
fn sparse_va_atomics_mtbuf_and_typed_loads_validate_with_zero_pt_helpers() {
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    for (op, glc, off) in [
        (MubufAtomicOp::Add, false, 0u16),
        (MubufAtomicOp::Swap, true, 4u16),
        (MubufAtomicOp::Cmpswap, true, 8u16),
    ] {
        a.inst(Inst::MubufAtomic {
            op,
            vdata: 4,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: off,
            offen: true,
            idxen: false,
            glc,
            slc: false,
            dlc: false,
        });
    }
    for (fmt, off) in [(1u8, 16u16), (4u8, 20u16), (14u8, 32u16)] {
        a.inst(Inst::Mtbuf {
            op: MtbufOp::LoadFormatXyzw,
            vdata: 8,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: off,
            format: fmt,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        });
    }
    for (op, off) in [
        (MubufOp::LoadUbyte, 48u16),
        (MubufOp::LoadSbyte, 49u16),
        (MubufOp::LoadUshort, 50u16),
        (MubufOp::LoadSshort, 52u16),
        (MubufOp::StoreByte, 54u16),
        (MubufOp::StoreShort, 56u16),
        (MubufOp::LoadFormatXyzw, 64u16),
        (MubufOp::LoadFormatD16Xyzw, 80u16),
        (MubufOp::StoreFormatD16Xyzw, 96u16),
    ] {
        a.inst(Inst::Mubuf {
            op,
            vdata: 12,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: off,
            offen: true,
            idxen: false,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        });
    }
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("sparse atomics/mtbuf compile");
    validate_spirv(&compiled.spirv).expect("sparse atomics/mtbuf spirv-val");
    assert_zero_cold_pt_helpers(&compiled.spirv, "atomics_mtbuf_typed_loads");
    assert_sparse_structural_invariants(&compiled.spirv, true);
}

#[test]
fn sparse_va_structured_cfg_divergent_exec_mesh_and_m1_kernels_validate() {
    let _g = SparseVaGuard::set(true);

    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    a.inst(Inst::Vopc {
        cmp: CmpOp::Lt,
        is_float: false,
        signed: false,
        dst: ScalarDst::VccLo,
        src0: Operand::Vgpr(0),
        src1: Operand::Vgpr(1),
    });
    a.sop1(ScalarAlu1Op::AndSaveExecB64, ScalarDst::Sgpr(16), Operand::VccLo);
    a.s_branch(BranchCond::ExecZ, "skip_branch");
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadDwordx4,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.vop2(VectorAlu2Op::AddF32, 4, Operand::Vgpr(4), 5);
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreDwordx4,
        vdata: 4,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 16,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.label("skip_branch");
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, s(16));
    a.s_endpgm();
    let cfg_compiled = compile_rdna_to_spirv(&a.finish(), &compute_opts()).expect("sparse cfg compile");
    validate_spirv(&cfg_compiled.spirv).expect("sparse cfg spirv-val");
    assert_eq!(
        spv_insts(&cfg_compiled.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION).count(),
        1,
        "divergent CFG sparse shader must emit 0 cold PT helper functions"
    );
    assert_sparse_structural_invariants(&cfg_compiled.spirv, true);

    let mesh_words = kernel_ngg_triangle(NggTriangle { params: 0, clip: false });
    let mesh_opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, 0, 0, true)),
        use_page_table: true,
        local_size: [MESH_LOCAL_SIZE, 1, 1],
        ..Default::default()
    };
    let mesh_compiled = compile_rdna_to_spirv(&mesh_words, &mesh_opts).expect("sparse mesh compile");
    validate_spirv(&mesh_compiled.spirv).expect("sparse mesh spirv-val");
    assert_eq!(
        spv_insts(&mesh_compiled.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION).count(),
        1,
        "MeshEXT sparse shader must emit 0 cold PT helper functions"
    );

    for (name, words) in [
        ("uma_pointer_chase", kernels::kernel_uma_pointer_chase()),
        ("ray_query_bvh", kernels::kernel_ray_query_bvh()),
    ] {
        let opts = CompileOptions { use_page_table: true, ..Default::default() };
        let c = compile_rdna_to_spirv(&words, &opts)
            .unwrap_or_else(|e| panic!("sparse {name} compile failed: {e}"));
        validate_spirv(&c.spirv)
            .unwrap_or_else(|e| panic!("sparse {name} spirv-val failed:\n{e}"));
        assert_sparse_structural_invariants(&c.spirv, true);
    }

    let mut b = RdnaAssembler::new();
    for k in 0..4u8 {
        b.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    b.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(12),
        sbase: 8,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    b.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 4, None, 0);
    b.global_mem(GlobalMemOp::LoadUbyte, 8, 2, 0, None, 16);
    b.global_mem(GlobalMemOp::StoreShort, 0, 2, 8, None, 18);
    b.s_endpgm();
    let slow_sparse = {
        let _opt = SpvOptGuard::set(Some(false), Some(false));
        compile_rdna_to_spirv(&b.finish(), &compute_opts()).expect("slow+sparse compile")
    };
    validate_spirv(&slow_sparse.spirv).expect("slow+sparse spirv-val");
    assert_eq!(
        spv_insts(&slow_sparse.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION).count(),
        1,
        "HAMLET_SPV_FAST=0 + sparse_va=true must emit 0 cold PT helpers"
    );
    assert_sparse_structural_invariants(&slow_sparse.spirv, true);
}

#[test]
fn sparse_va_hot_benchmark_corpus_shaders_validate_and_shrink_spirv() {
    let dir = Path::new(r"D:\gw\hamlet\runtime-data\m6p3a1\shaders");
    if !dir.exists() {
        return;
    }
    let cases = [
        ("Geometry_bd395566537897bc.bin", ShaderStage::Mesh),
        ("Geometry_162af6a475f5649d.bin", ShaderStage::Mesh),
        ("Geometry_5ef77f6f0ce1c9fd.bin", ShaderStage::Mesh),
        ("Compute_7db624aede309c96.bin", ShaderStage::Compute),
        ("Compute_8acadea604899f80.bin", ShaderStage::Compute),
        ("Compute_cc3f6347de3e5187.bin", ShaderStage::Compute),
        ("Compute_efd137c8056c2482.bin", ShaderStage::Compute),
    ];

    for (file, stage) in cases {
        let path = dir.join(file);
        if !path.exists() {
            continue;
        }
        let bytes = std::fs::read(&path).expect("read shader bin");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let opts = match stage {
            ShaderStage::Mesh => CompileOptions {
                abi: Some(ShaderAbi::from_pgm_rsrc(
                    ShaderStage::Mesh,
                    0,
                    (16 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11),
                    false,
                )),
                use_page_table: true,
                local_size: [MESH_LOCAL_SIZE, 1, 1],
                code_va: Some(0x1000_0000),
                ..Default::default()
            },
            ShaderStage::Compute => CompileOptions {
                abi: Some(ShaderAbi::from_pgm_rsrc(
                    ShaderStage::Compute,
                    0xC0 << 12,
                    (16 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11) | (16 << 15),
                    false,
                )),
                use_page_table: true,
                local_size: [64, 1, 1],
                code_va: Some(0x1000_0000),
                ..Default::default()
            },
            _ => unreachable!(),
        };

        let (legacy, sparse) = {
            let _opt = SpvOptGuard::set(Some(true), Some(false));
            let legacy = {
                let _g = SparseVaGuard::set(false);
                compile_rdna_to_spirv(&words, &opts)
                    .unwrap_or_else(|e| panic!("legacy compile {file}: {e}"))
            };
            let sparse = {
                let _g = SparseVaGuard::set(true);
                compile_rdna_to_spirv(&words, &opts)
                    .unwrap_or_else(|e| panic!("sparse compile {file}: {e}"))
            };
            (legacy, sparse)
        };

        validate_spirv(&sparse.spirv)
            .unwrap_or_else(|e| panic!("sparse spirv-val failed for {file}:\n{e}"));
        assert_sparse_structural_invariants(&sparse.spirv, true);

        let legacy_fns = spv_insts(&legacy.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION).count();
        let sparse_fns = spv_insts(&sparse.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION).count();
        let legacy_calls = spv_insts(&legacy.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION_CALL).count();
        let sparse_calls = spv_insts(&sparse.spirv).iter().filter(|&&(op, _)| op == OP_FUNCTION_CALL).count();
        let legacy_merges = spv_insts(&legacy.spirv).iter().filter(|&&(op, _)| op == OP_SELECTION_MERGE).count();
        let sparse_merges = spv_insts(&sparse.spirv).iter().filter(|&&(op, _)| op == OP_SELECTION_MERGE).count();
        assert!(
            sparse_fns < legacy_fns,
            "{file}: sparse module should eliminate cold PT helper functions (fns {legacy_fns} -> {sparse_fns})"
        );
        assert!(
            sparse_calls < legacy_calls,
            "{file}: sparse module should eliminate cold PT helper calls (calls {legacy_calls} -> {sparse_calls})"
        );
        assert!(
            sparse_merges < legacy_merges,
            "{file}: sparse module should eliminate PT hoisting/straddle SelectionMerge diamonds (merges {legacy_merges} -> {sparse_merges})"
        );
        assert_zero_cold_pt_helpers(&sparse.spirv, file);
        eprintln!(
            "[sparse-va-corpus] {file}: words {} -> {} ({:+.1}%), fns {} -> {}, calls {} -> {}, merges {} -> {}",
            legacy.spirv.len(),
            sparse.spirv.len(),
            (sparse.spirv.len() as f64 / legacy.spirv.len() as f64 - 1.0) * 100.0,
            legacy_fns,
            sparse_fns,
            legacy_calls,
            sparse_calls,
            legacy_merges,
            sparse_merges,
        );
    }
}

#[test]
fn sparse_va_sized_translation_and_chunk_safe_typed_loads() {
    // 1. CPU model of `translate_sparse_va_sized(guest_va, access_bytes)`:
    //    any access whose tail crosses `k * 2 GiB` (`raw_off32 > 0x8000_0000 - access_bytes`) or
    //    lies at/above `64 GiB` clamps to `(chunk = 0, off = 0)` inside the unbound low guard band.
    let salu_translate_sized = |va: u64, access_bytes: u32| -> (u32, u32) {
        let lo32 = va as u32;
        let hi32 = (va >> 32) as u32;
        let in_space = hi32 < 16;
        let raw_off32 = lo32 & 0x7FFF_FFFF;
        let fits_chunk = access_bytes <= 1 || raw_off32 <= (0x8000_0000u32 - access_bytes);
        let in_bounds = in_space && fits_chunk;
        let raw_chunk = (hi32 << 1) | (lo32 >> 31);
        let chunk_idx = if in_bounds { raw_chunk } else { 0 };
        let chunk_off = if in_bounds { raw_off32 } else { 0 };
        (chunk_idx, chunk_off)
    };

    for access_bytes in [1u32, 2, 3, 4, 8, 12, 16] {
        let max_valid_off = 0x8000_0000u64 - access_bytes as u64;
        for chunk in [0u64, 1, 2, 31] {
            let chunk_base = chunk << 31;
            let last_fit = chunk_base + max_valid_off;
            assert_eq!(
                salu_translate_sized(last_fit, access_bytes),
                (chunk as u32, max_valid_off as u32),
                "last fitting offset must stay in chunk {chunk} for access_bytes={access_bytes}"
            );
            if access_bytes > 1 {
                for overrun in 1..access_bytes as u64 {
                    let va = last_fit + overrun;
                    assert_eq!(
                        salu_translate_sized(va, access_bytes),
                        (0, 0),
                        "chunk-tail overrun va={va:#x} (bytes={access_bytes}) must clamp to (0, 0)"
                    );
                }
            }
        }
        assert_eq!(salu_translate_sized(1u64 << 36, access_bytes), (0, 0));
        assert_eq!(salu_translate_sized(u64::MAX, access_bytes), (0, 0));
    }

    // 2. SPIR-V structural & `spirv-val` check for `translate_sparse_va_sized` on multi-byte raw
    //    loads/stores, sub-dword loads/stores, atomics, and dynamic typed-buffer stores, PLUS
    //    `load_guest_dwords_chunk_safe` across all 4 typed-load sites (const-format, dynamic fast
    //    path, typed_load_slow_fn, and `!fast_codegen`).
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    // Const-format descriptor `s[12..15]` with `R16G16B16A16_FLOAT` (`elem_bytes = 8`,
    // `need_dw = 2` -> `load_typed_dwords_const` slow path loads `need_dw + 1 = 3` dwords ->
    // `max_off = 0x7FFF_FFF4`).
    for k in 0..3u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(12 + k), s(k));
    }
    let const_d3 = typed_buffer_word(TYPED_W16, 4, TYPED_FLOAT);
    a.sop1(
        ScalarAlu1Op::MovB32,
        ScalarDst::Sgpr(15),
        Operand::Literal(const_d3),
    );
    // Const-format typed load (`load_typed_dwords_const` -> `need_dw + 1 = 3` -> `max_off = 0x7FFF_FFF4`)
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadFormatXyzw,
        vdata: 4,
        vaddr: 0,
        srsrc: 12,
        soffset: Some(Operand::InlineInt(0)),
        offset: 0,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    // Dynamic-format typed load (`emit_mubuf_load_format` fast path `n = 4` -> `0x7FFF_FFF0` +
    // `get_or_create_typed_load_slow_fn` `n + 1 = 5` -> `0x7FFF_FFEC` + per-dword `0x7FFF_FFFC`)
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadFormatXyzw,
        vdata: 8,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 16,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    // Dynamic-format typed store (`translate_sparse_va_dyn_sized`: `0x8000_0000 - bytes`)
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreFormatXyzw,
        vdata: 8,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 32,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    // 2-byte sub-dword load & store (`0x7FFF_FFFE`) and 4-byte atomic (`0x7FFF_FFFC`)
    a.global_mem(GlobalMemOp::LoadUshort, 12, 2, 0, None, 48);
    a.global_mem(GlobalMemOp::StoreShort, 0, 2, 12, None, 50);
    a.inst(Inst::MubufAtomic {
        op: MubufAtomicOp::Add,
        vdata: 12,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 52,
        offen: true,
        idxen: false,
        glc: true,
        slc: false,
        dlc: false,
    });
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    for fast in [true, false] {
        let _opt = SpvOptGuard::set(Some(fast), Some(false));
        let compiled = compile_rdna_to_spirv(&words, &compute_opts())
            .unwrap_or_else(|e| panic!("chunk-safe typed compile (fast={fast}): {e}"));
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("chunk-safe typed spirv-val (fast={fast}):\n{e}"));
        assert_zero_cold_pt_helpers(&compiled.spirv, if fast { "typed_fast" } else { "typed_slow" });
        assert_sparse_structural_invariants(&compiled.spirv, true);

        let (c32, _, _, _) = spv_int_consts(&compiled.spirv);
        assert!(
            c32.values().any(|&v| v == 0x7FFF_FFFC),
            "fast={fast}: expected 4-byte chunk-tail bound 0x7FFF_FFFC (atomics & chunk-safe per-dword fallback)"
        );
        assert!(
            c32.values().any(|&v| v == 0x7FFF_FFEC),
            "fast={fast}: expected 5-dword chunk-safe typed load bound 0x7FFF_FFEC (n + 1 = 5)"
        );
        if fast {
            assert!(
                c32.values().any(|&v| v == 0x7FFF_FFF4),
                "fast=true: expected 3-dword chunk-safe const-typed load bound 0x7FFF_FFF4 (need_dw + 1 = 3)"
            );
            assert!(
                c32.values().any(|&v| v == 0x7FFF_FFF0),
                "fast=true: expected 4-dword chunk-safe typed load bound 0x7FFF_FFF0"
            );
            assert!(
                c32.values().any(|&v| v == 0x7FFF_FFFE),
                "fast=true: expected 2-byte sub-dword chunk-tail bound 0x7FFF_FFFE"
            );
            assert!(
                c32.values().any(|&v| v == 0x8000_0000),
                "fast=true: expected 2 GiB chunk size 0x8000_0000 for dynamic typed-store size clamp"
            );
        }
    }
}

#[test]
fn sparse_va_bvh_box32_straddle_and_non_speculative_translation() {
    let _g = SparseVaGuard::set(true);
    let _opt = SpvOptGuard::set(Some(true), Some(false));

    for (name, op) in [
        ("bvh64", MimgOp::Bvh64IntersectRay),
        ("bvh32", MimgOp::BvhIntersectRay),
    ] {
        let mut a = RdnaAssembler::new();
        a.inst(Inst::Mimg(MimgInst {
            op,
            vdata: 20,
            vaddr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0],
            nsa_dwords: 3,
            srsrc: 4,
            ssamp: 0,
            dmask: 0xF,
            dim: MimgDim::D1,
            unrm: false,
            glc: false,
            slc: false,
            dlc: false,
            r128: false,
            tfe: false,
            lwe: false,
            a16: false,
            d16: false,
        }));
        a.s_endpgm();
        let compiled = compile_rdna_to_spirv(&a.finish(), &compute_opts())
            .unwrap_or_else(|e| panic!("sparse {name} compile: {e}"));
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("sparse {name} spirv-val:\n{e}"));
        assert_zero_cold_pt_helpers(&compiled.spirv, name);
        assert_sparse_structural_invariants(&compiled.spirv, true);

        let insts = spv_insts(&compiled.spirv);
        let (c32, _, _, _) = spv_int_consts(&compiled.spirv);
        let fn_start = insts.iter().position(|&(op, _)| op == OP_FUNCTION).unwrap();
        let fn_end = insts[fn_start..]
            .iter()
            .position(|&(op, _)| op == OP_FUNCTION_END)
            .unwrap()
            + fn_start;
        let helper = &insts[fn_start..=fn_end];
        let first_br = helper
            .iter()
            .position(|&(op, _)| op == OP_BRANCH_CONDITIONAL)
            .unwrap();
        assert_eq!(
            helper[..first_br].iter().filter(|&&(op, _)| op == OP_LOAD).count(),
            0,
            "{name}: BVH helper entry block must not speculatively load Chunk Table before `if (bad)`"
        );
        let c_straddle_ids: Vec<u32> = c32
            .iter()
            .filter_map(|(&id, &v)| (v == 0x7FFF_FFC0).then_some(id))
            .collect();
        let has_box32_straddle_cmp = helper.iter().any(|&(op, ops)| {
            op == OP_I_NOT_EQUAL
                && ops.len() == 4
                && (c_straddle_ids.contains(&ops[2]) || c_straddle_ids.contains(&ops[3]))
        });
        assert!(
            has_box32_straddle_cmp,
            "{name}: Box32 path must check `(lo32 & 0x7FFF_FFFF) != 0x7FFF_FFC0` before `host_base + 64`"
        );
    }
}

#[test]
fn sparse_va_atomic_inc_dec_legacy_bda_and_diag_modes_validate() {
    let mut a = RdnaAssembler::new();
    for k in 0..4u8 {
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8 + k), s(k));
    }
    for (op, glc, off) in [
        (MubufAtomicOp::Inc, false, 0u16),
        (MubufAtomicOp::Inc, true, 4u16),
        (MubufAtomicOp::Dec, false, 8u16),
        (MubufAtomicOp::Dec, true, 12u16),
    ] {
        a.inst(Inst::MubufAtomic {
            op,
            vdata: 4,
            vaddr: 0,
            srsrc: 8,
            soffset: Some(Operand::InlineInt(0)),
            offset: off,
            offen: true,
            idxen: false,
            glc,
            slc: false,
            dlc: false,
        });
    }
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(12),
        sbase: 8,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadDwordx4,
        vdata: 8,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 16,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreDwordx4,
        vdata: 8,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 32,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.global_mem(GlobalMemOp::LoadDwordx4, 12, 2, 0, None, 0);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 12, None, 16);
    a.global_mem(GlobalMemOp::LoadUshort, 16, 2, 0, None, 32);
    a.global_mem(GlobalMemOp::StoreShort, 0, 2, 16, None, 34);
    a.inst(Inst::Mubuf {
        op: MubufOp::LoadFormatXyzw,
        vdata: 20,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 48,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.inst(Inst::Mubuf {
        op: MubufOp::StoreFormatXyzw,
        vdata: 20,
        vaddr: 0,
        srsrc: 8,
        soffset: Some(Operand::InlineInt(0)),
        offset: 64,
        offen: true,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    });
    a.s_endpgm();
    let words = a.finish();

    let _g = SparseVaGuard::set(true);
    for (label, legacy_bda, diag) in [
        ("default", false, false),
        ("legacy_bda", true, false),
        ("spv_diag", false, true),
        ("legacy_bda+spv_diag", true, true),
    ] {
        let _leg = LegacyOverrideGuard::set(None, Some(legacy_bda));
        let _opt = SpvOptGuard::set(Some(true), Some(diag));
        let compiled = compile_rdna_to_spirv(&words, &compute_opts())
            .unwrap_or_else(|e| panic!("sparse {label} compile: {e}"));
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("sparse {label} spirv-val:\n{e}"));
        assert_zero_cold_pt_helpers(&compiled.spirv, label);
        assert_sparse_structural_invariants(&compiled.spirv, true);
    }
}

/// Phase M7-V2.5 (Ticket 03): verifies that in sparse VA mode:
/// - Non-GLC SMEM loads (`ro = true`) index the read-only Zero-Slab-backed chunk table at
///   `page_table_bda + 256 + (chunk_idx << 3)` and emit `OpLoad` WITHOUT `NonPrivatePointer`
///   (restoring K$-cached scalar `s_load_*` on GFX1101).
/// - GLC SMEM loads (`glc = true`, `ro = false`) and VMEM loads (`global_load_*`) index the
///   read-write PRT chunk table at `page_table_bda + (chunk_idx << 3)` and keep
///   `NonPrivatePointer` (so unbound VMEM pages return 0 via PRT without faulting).
#[test]
fn sparse_va_smem_ro_uses_ro_chunk_table_and_omits_non_private_pointer() {
    let compile_one = |a: RdnaAssembler| -> Vec<u32> {
        let words = a.finish();
        let _g = SparseVaGuard::set(true);
        let compiled = compile_rdna_to_spirv(&words, &compute_opts()).expect("sparse compile");
        validate_spirv(&compiled.spirv).expect("sparse spirv-val");
        assert_zero_cold_pt_helpers(&compiled.spirv, "smem_ro");
        assert_sparse_structural_invariants(&compiled.spirv, true);
        compiled.spirv
    };

    // Helper: count OpLoad instructions on u32/uvec4 PhysicalStorageBuffer pointers with/without
    // `MEM_OP_NON_PRIVATE_POINTER`.
    let count_psb_data_loads = |words: &[u32]| -> (usize, usize) {
        let insts = spv_insts(words);
        let mut ty_u64 = 0u32;
        for &(op, ops) in &insts {
            if op == OP_TYPE_INT && ops.len() == 3 && ops[1] == 64 && ops[2] == 0 {
                ty_u64 = ops[0];
            }
        }
        let mut psb_u64_ptrs = std::collections::HashSet::new();
        let mut psb_data_ptrs = std::collections::HashSet::new();
        let mut struct_elem: HashMap<u32, u32> = HashMap::new();
        for &(op, ops) in &insts {
            if op == OP_TYPE_STRUCT && ops.len() == 2 {
                struct_elem.insert(ops[0], ops[1]);
            }
        }
        for &(op, ops) in &insts {
            if op == OP_TYPE_POINTER && ops.len() == 3 && ops[1] == SC_PHYSICAL_STORAGE_BUFFER {
                if struct_elem.get(&ops[2]).copied() == Some(ty_u64) {
                    psb_u64_ptrs.insert(ops[0]);
                } else if struct_elem.contains_key(&ops[2]) {
                    psb_data_ptrs.insert(ops[0]);
                }
            }
        }
        let mut id_ty: HashMap<u32, u32> = HashMap::new();
        for &(op, ops) in &insts {
            if (op == OP_CONVERT_U_TO_PTR || op == OP_ACCESS_CHAIN) && ops.len() >= 2 {
                id_ty.insert(ops[1], ops[0]);
            }
        }
        let mut with_npp = 0usize;
        let mut without_npp = 0usize;
        for &(op, ops) in &insts {
            if op == OP_LOAD && ops.len() >= 4 {
                let ptr_id = ops[2];
                let ptr_ty = id_ty.get(&ptr_id).copied().unwrap_or(0);
                // Skip chunk table u64 loads; check data loads (access chain into PSB data struct).
                let is_data_load = psb_data_ptrs.contains(&ptr_ty)
                    || (!psb_u64_ptrs.contains(&ptr_ty) && {
                        // AccessChain returns a pointer to the struct's member (u32/uvec2/uvec4)
                        // in PhysicalStorageBuffer storage class.
                        insts.iter().any(|&(top, tops)| {
                            top == OP_TYPE_POINTER
                                && tops.len() == 3
                                && tops[0] == ptr_ty
                                && tops[1] == SC_PHYSICAL_STORAGE_BUFFER
                                && tops[2] != ty_u64
                        })
                    });
                if is_data_load {
                    let mem_ops = ops[3];
                    if (mem_ops & MEM_OP_NON_PRIVATE_POINTER) != 0 {
                        with_npp += 1;
                    } else {
                        without_npp += 1;
                    }
                }
            }
        }
        (without_npp, with_npp)
    };

    // 1. Non-GLC SMEM load (`s_load_dwordx4`): must use RO chunk table (+256) and 0 NonPrivatePointer.
    let mut a_ro = RdnaAssembler::new();
    a_ro.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(8),
        sbase: 0,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    a_ro.s_endpgm();
    let spv_ro = compile_one(a_ro);
    let (c32_ro, _, _, _) = spv_int_consts(&spv_ro);
    assert!(
        c32_ro.values().any(|&v| v == 256),
        "non-GLC SMEM sparse load must index RO chunk table at page_table_bda + 256"
    );
    let (ro_without_npp, ro_with_npp) = count_psb_data_loads(&spv_ro);
    assert!(
        ro_without_npp >= 1 && ro_with_npp == 0,
        "non-GLC SMEM sparse load must omit NonPrivatePointer for K$-cached s_load_* (without={ro_without_npp}, with={ro_with_npp})"
    );

    // 2. GLC SMEM load (`s_load_dwordx4 glc`): must stay on RW chunk table with NonPrivatePointer.
    let mut a_glc = RdnaAssembler::new();
    a_glc.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(8),
        sbase: 0,
        soffset: None,
        offset: 0,
        glc: true,
        dlc: false,
    });
    a_glc.s_endpgm();
    let spv_glc = compile_one(a_glc);
    let (c32_glc, _, _, _) = spv_int_consts(&spv_glc);
    assert!(
        !c32_glc.values().any(|&v| v == 256),
        "GLC SMEM sparse load must use RW chunk table (+0), not RO (+256)"
    );
    let (glc_without_npp, glc_with_npp) = count_psb_data_loads(&spv_glc);
    assert!(
        glc_with_npp >= 1 && glc_without_npp == 0,
        "GLC SMEM sparse load must keep NonPrivatePointer (without={glc_without_npp}, with={glc_with_npp})"
    );

    // 3. VMEM global_load_dwordx4: must stay on RW chunk table with NonPrivatePointer.
    let mut a_vmem = RdnaAssembler::new();
    a_vmem.global_mem(GlobalMemOp::LoadDwordx4, 4, 0, 0, None, 0);
    a_vmem.s_endpgm();
    let spv_vmem = compile_one(a_vmem);
    let (vmem_without_npp, vmem_with_npp) = count_psb_data_loads(&spv_vmem);
    assert!(
        vmem_with_npp >= 1 && vmem_without_npp == 0,
        "VMEM global_load_dwordx4 must keep NonPrivatePointer (without={vmem_without_npp}, with={vmem_with_npp})"
    );
}
