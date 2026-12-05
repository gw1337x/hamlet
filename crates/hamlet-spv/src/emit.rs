mod bvh;
mod m6;
mod mem;
mod mesh;
pub mod probe; // @probe
mod ray_query_lift;
mod stage;
mod structured;
mod typed;
mod valu;

pub use mem::{
    ATOMIC64_STORAGE_OFFSET, COMPARE_SAMPLER_OFFSET, DIAG_IMAGE_OOB_BINDING, DIAG_IMAGE_OOB_COUNT,
    DIAG_IMAGE_OOB_INDEX, DIAG_IMAGE_OOB_PC, DIAG_CFG_GUARD_BLOCK, DIAG_CFG_GUARD_COUNT,
    DIAG_CFG_GUARD_SHADER, DIAG_IMAGE_OOB_SHADER, INLINE_SAMPLER_SLOT, RESOURCE_DESCRIPTOR_SET,
    ResourceBinding, ResourceKind, SAMPLED_IMAGE_ARRAY_SLOTS, SAMPLER_ARRAY_SLOTS, SAMPLER_BINDING,
    STORAGE_IMAGE_ARRAY_SLOTS, DIAG_STRAY_STORE_COUNT, DIAG_STRAY_STORE_SHADER,
    DIAG_STRAY_STORE_VA_LO, DIAG_STRAY_STORE_VA_HI, STORE_GUARD_PAGES, STORE_HIGH_GUARD_FIRST,
    DIAG_ADOPTED_STORE_COUNT, DIAG_OOB_STORE_COUNT, GUEST_HIGH_FIRST, GUEST_TABLE_PAGES,
    DIAG_CMDMEM_STORE_COUNT,
};
pub use typed::{
    TYPED_FLOAT, TYPED_PACKED, TYPED_SINT, TYPED_SNORM, TYPED_UINT, TYPED_UNORM, TYPED_VALID, TYPED_W8, TYPED_W16,
    TYPED_W32, typed_buffer_bytes, typed_buffer_word,
};

use crate::spv_defs::*;
use hamlet_ir::{CompileOptions, IrModule, ShaderAbi, ShaderStage};
use hamlet_rdna::{
    BranchCond, CmpOp, Ds2Op, DsOp, GlobalMemOp, Inst, Operand, PermlaneOp, ScalarAlu1Op,
    ScalarAlu2Op, ScalarDst, ScalarKOp, SmemOp, VectorAlu1Op, VectorAlu2Op, VectorAlu3Op,
    VectorCarryOp,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Why a decoded program cannot (yet) be lowered to SPIR-V.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitError {
    /// Valid RDNA 2 instruction whose lowering is not implemented (PC-relative control
    /// flow, cross-lane ops in single-lane graphics stages, rarely used opcodes).
    UnimplementedInstruction { pc_bytes: u32, inst: String },
    /// The instruction set and the shader stage do not fit together (kept for API
    /// compatibility; every stage is emitted since Milestone 4).
    UnsupportedStage(ShaderStage),
}

/// First push-constant member holding user SGPR 0 when a hardware ABI is in use.
const PC_USER_SGPR_MEMBER: u32 = 8;

/// Loop-preheader hoisted `Smem` base translation (`(is_buffer, sbase) -> HoistedSmemBase`).
#[derive(Clone, Copy)]
pub(super) struct HoistedSmemBase {
    /// Unmasked uniform guest base address (`u64` SSA id).
    pub(super) raw_base: u32,
    /// Translated host BDA at `raw_base` (`lo_page + (raw_base & 0xFFFF)`, `u64` SSA id).
    pub(super) host_base: u32,
    /// Guaranteed contiguous bytes from `raw_base` (`((run + 1) << 16) - (raw_base & 0xFFFF)`, `u32`).
    pub(super) avail_bytes: u32,
}

/// Loop-preheader hoisted `Mubuf` base translation (`srsrc -> HoistedMubufBase`).
#[derive(Clone, Copy)]
pub(super) struct HoistedMubufBase {
    pub raw_base: u32,
    pub host_base: u32,
    pub avail_bytes: u32,
    pub stride: u32,
    pub num_records: u32,
    pub oob_sel: u32,
}

/// Intra-BB hoisted `Smem` span shared across non-adjacent `Smem` loads with identical base+soff.
#[derive(Clone, Copy)]
struct BbSmemSpan {
    anchor_va: u32,
    anchor_host: u32,
    min_off: i32,
    fits: u32,
}

/// Member load prefetched inside a coalesced read-only `bb_smem_plan` anchor's single `if (fits)`.
#[derive(Clone, Copy)]
struct SmemPrefetchMember {
    idx: usize,
    offset: i32,
    dwords: u32,
}

/// Per-instruction plan produced by pre-scanning a basic block for shared-base `Smem` segments.
#[derive(Clone)]
enum SmemSegPlan {
    Anchor {
        seg_id: usize,
        min_off: i32,
        span_bytes: u32,
        members: Vec<SmemPrefetchMember>,
    },
    Member { seg_id: usize },
}

/// Intra-BB SSA register cache slot keyed by SPIR-V `OpVariable` ID.
/// For `ty_u32` register variables (VGPRs/SGPRs), `u32_id` and `f32_id` lazily cache both
/// bitwise representations so FP32 VALU chains run with zero `OpLoad`/`OpStore`/`OpBitcast`.
/// For `ty_u64`/`ty_bool` variables, `u32_id` holds the value in its native type and `f32_id` is `None`.
#[derive(Clone, Copy, Default)]
struct SsaSlot {
    u32_id: Option<u32>,
    f32_id: Option<u32>,
    dirty: bool,
}

/// Per-block exit liveness for BB-exit dead-store elision and intra-BB dead-SCC skipping.
#[derive(Clone, Copy)]
pub(super) struct BbLiveOut {
    pub(super) scc: bool,
    pub(super) sgpr: u128,
    pub(super) vgpr: Option<[u64; 4]>,
}

/// Snapshot of intra-BB SSA state saved while emitting an outlined module-level helper function.
pub(super) struct SavedSsaState {
    ssa_active: bool,
    ssa_body_start: usize,
    ssa_vars: HashMap<u32, SsaSlot>,
    ssa_dirty_order: Vec<u32>,
    bb_u32_to_f32: HashMap<u32, u32>,
    bb_f32_to_u32: HashMap<u32, u32>,
}

struct SpvBuilder {
    next_id: u32,
    capabilities: Vec<Vec<u32>>,
    extensions: Vec<Vec<u32>>,
    ext_imports: Vec<Vec<u32>>,
    memory_model: Vec<u32>,
    entry_points: Vec<Vec<u32>>,
    exec_modes: Vec<Vec<u32>>,
    annotations: Vec<Vec<u32>>,
    types_consts: Vec<Vec<u32>>,
    func_vars: Vec<Vec<u32>>,
    body: Vec<Vec<u32>>,
    bvh_helper_fn: Option<u32>,
    /// Outlined cold page-straddle load helpers keyed by `(ro, dwords)` -> `(fn_id, ty_arr)`.
    straddle_load_fns: HashMap<(bool, u32), (u32, u32)>,
    /// Outlined cold full-translation load helpers keyed by `(ro, dwords)` -> `(fn_id, ty_arr)`.
    /// Called from the cold `!fits` branch of hoisted/clustered `Smem` and `Mubuf` loads so the
    /// slow path adds 0 nested branches and 0 duplicate `page_entry_with_run` logic inline.
    fallback_load_fns: HashMap<(bool, u32), (u32, u32)>,
    /// Outlined multi-dword guest load helpers (`(ro, n)` -> `(fn_id, ty_arr)`):
    /// `fn(pt_bda: u64, va: u64) -> [u32; n]` (`FunctionControl = 0`, inlineable) so multi-dword
    /// loads emit 0 `OpLabel`s in `main` and keep intra-BB SSA active across them.
    guest_load_fns: HashMap<(bool, u32), (u32, u32)>,
    /// Outlined cold page-straddle store helpers keyed by `dwords` -> `fn_id`.
    straddle_store_fns: HashMap<u32, u32>,
    /// Outlined typed-buffer load slow helpers keyed by `(components, d16)` -> `(fn_id, ty_arr)`.
    typed_load_fns: HashMap<(u32, bool), (u32, u32)>,
    /// Outlined typed-buffer encode helpers keyed by `(components, d16)` -> `(fn_id, ty_arr)`.
    typed_encode_fns: HashMap<(u32, bool), (u32, u32)>,
    /// Outlined cold typed-buffer store straddle helper `fn(pt, null, sink, addr, bytes, e0..e3)`.
    typed_store_straddle_fn: Option<u32>,
    /// Outlined HW-RT `HwTlasTable` hash probe helper `(fn_id, ty_ret_struct)`.
    hw_tlas_lookup_fn: Option<(u32, u32)>,
    /// Outlined HW-RT 3-level `leaf_map` triangle-pointer lookup helper `fn_id`.
    hw_leaf_map_lookup_fn: Option<u32>,
    /// True when `structured.rs` lowers a mesh shader as linear phase blocks with uniform
    /// `OpControlBarrier` between phases (instead of the `at_barrier` phase loop).
    mesh_linear_phases: bool,
    /// Loop-preheader hoisted `Smem` base translations active in the current `Node::Loop` body.
    loop_smem_bases: HashMap<(bool, u8), HoistedSmemBase>,
    /// Loop-preheader hoisted `Mubuf` base translations active in the current `Node::Loop` body.
    loop_mubuf_bases: HashMap<u8, HoistedMubufBase>,
    /// Loop-preheader hoisted `Global` base translations active in the current `Node::Loop` body.
    loop_global_bases: HashMap<u8, HoistedSmemBase>,
    /// Intra-BB hoisted `Smem` spans active during the current `emit_block_insts` call.
    bb_smem_live: HashMap<usize, BbSmemSpan>,
    /// Active per-instruction `Smem` segment plan for the current basic block.
    bb_smem_plan: HashMap<usize, SmemSegPlan>,
    /// Prefetched read-only `Smem` member SSA values (`inst_idx -> Vec<u32>`) loaded inside their
    /// anchor's single `if (fits)` diamond and written to `sdst` with 0 labels when reached.
    bb_smem_prefetched: HashMap<usize, Vec<u32>>,
    /// Current instruction index inside `emit_block_insts` (for `bb_smem_plan` lookup).
    cur_inst_idx: Option<usize>,
    /// Deduplicated `OpTypeFunction` cache `(ret_ty, param_tys) -> ty_fn` (SPIR-V forbids
    /// duplicate non-aggregate `OpTypeFunction` declarations).
    fn_types: HashMap<(u32, Vec<u32>), u32>,
    helper_fns: Vec<Vec<Vec<u32>>>,

    // Core IDs
    glsl_ext: u32,
    ty_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ty_f32: u32,
    ty_v2f32: u32,
    ty_v3u32: u32,
    ty_v3f32: u32,
    ty_v4u32: u32,
    ty_fn_void: u32,

    ty_ptr_func_bool: u32,
    ty_ptr_func_u32: u32,
    ty_ptr_func_u64: u32,
    ty_ptr_input_u32: u32,
    ty_ptr_input_v3u32: u32,
    ty_ptr_pc_struct: u32,
    ty_ptr_pc_u32: u32,
    ty_ptr_pc_u64: u32,
    ty_ptr_psb_u32_struct: u32,
    ty_ptr_psb_ro_u32_struct: u32,
    ty_ptr_psb_u32: u32,
    ty_ptr_psb_u64_struct: u32,
    ty_ptr_psb_u64: u32,
    /// `PhysicalStorageBuffer` pointer to `uvec4` (128-bit loads, m6 p3e).
    ty_ptr_psb_v4u32: u32,
    ty_ptr_psb_ro_v4u32_struct: u32,
    /// Lazy `uvec2` `PhysicalStorageBuffer` types for 64-bit direct dwordx2/dwordx3 loads.
    ty_v2u32: u32,
    ty_ptr_psb_v2u32: u32,
    ty_ptr_psb_ro_v2u32_struct: u32,
    // Lazy 8-bit / 16-bit PhysicalStorageBuffer types for native sub-dword stores (Phase 3G).
    ty_u8: u32,
    ty_ptr_psb_u8_struct: u32,
    ty_ptr_psb_u8: u32,
    ty_u16: u32,
    ty_ptr_psb_u16_struct: u32,
    ty_ptr_psb_u16: u32,
    ty_ptr_wg_u32: u32,

    // Optional RayQuery types/vars
    ty_accel: u32,
    ty_ptr_uc_accel: u32,
    ty_ray_query: u32,
    ty_ptr_func_rq: u32,
    var_tlas: u32,
    /// Lifted HW RT (`HAMLET_HW_RT=1`): Set 0 Binding 0 `[AccelerationStructureKHR; 32]`.
    var_tlas_arr: u32,
    var_rq: u32,
    var_rq_alive: u32,
    var_rq_cand: u32,
    var_rq_tri: u32,
    var_rq_cb_iter: u32,
    var_rq_inst_ptr: u32,
    var_rq_wf_rem: u32,
    /// Map `entry_block_id -> LiftedBvh64Loop` when `HAMLET_HW_RT=1` matched `Bvh64`/`Bvh32` loops.
    lifted_bvh64_by_block: HashMap<u32, ray_query_lift::LiftedBvh64Loop>,

    // Globals
    var_wg_id: u32,
    var_lid: u32,
    var_sg_size: u32,
    var_sg_lid: u32,
    var_pc: u32,
    var_lds: u32,
    lds_dwords: u32,

    // Register & state Function variables
    sgpr_vars: BTreeMap<u8, u32>,
    /// SGPRs whose value is a compile-time constant at the current emission point: seeded at
    /// each basic-block entry from [`Self::block_sgpr_consts`], updated by constant scalar moves,
    /// and dropped by any other write.
    sgpr_consts: BTreeMap<u8, u32>,
    /// Per-block entry SGPR constants computed by forward dataflow over the CFG.
    block_sgpr_consts: Vec<BTreeMap<u8, u32>>,
    /// True while emitting a cloned guest callback inside a lifted `Bvh64` loop (`ray_query_lift.rs`).
    in_lifted_callback: bool,
    vgpr_vars: BTreeMap<u8, u32>,
    var_exec: u32,
    /// When `split_u32_masks() && !wave32`, `var_exec` holds `exec_lo` (`ty_u32`) and
    /// `var_exec_hi` holds `exec_hi` (`ty_u32`).
    var_exec_hi: u32,
    /// Cached `((exec >> lane_id) & 1) != 0` boolean updated only when `var_exec` changes.
    var_lane_active: u32,
    /// True when `!quad_mode`, no lifted BVH64 loop, and no instruction in the shader writes EXEC.
    exec_always_active: bool,
    var_vcc: u32,
    /// When `split_u32_masks()` is true (`fast_codegen`), `var_vcc` holds `vcc_lo` (`ty_u32`)
    /// and `var_vcc_hi` holds `vcc_hi` (`s107`, `ty_u32`).
    var_vcc_hi: u32,
    var_scc: u32,
    var_m0: u32,
    var_pc_block: u32,
    /// Iteration guard counter of a multi-block module.
    var_iter_guard: u32,
    /// Control-flow class of the module being emitted.
    cfg_class: crate::cfg::CfgClass,

    // Loaded invariants at entry of main
    val_lane_id: u32,
    /// Precomputed `1u << (val_lane_id & 31)` for Wave64 32-bit `lane_bit` tests.
    val_lane_bit_mask: u32,
    /// Precomputed `val_lane_id >= 32` for Wave64 32-bit `lane_bit` tests.
    val_lane_in_hi: u32,
    val_wg_x: u32,
    val_page_table_bda: u32,
    val_zero_page: u32,
    val_null_page_bda: u32,
    val_sink_page_bda: u32,
    val_diag_bda: u32,
    val_shader_id: u32,
    fast_codegen: bool,
    emit_diag: bool,
    /// True when `opts.use_page_table && crate::sparse_va_enabled()`: lower guest buffer
    /// addresses through the 512-byte Dual **Chunk Table** (`32 × 2 GiB` hardware **Sparse VA
    /// Chunk** RW + RO arrays) instead of the 8 MiB per-64-KiB software page table.
    sparse_va: bool,
    // @probe-begin
    /// `HAMLET_PIXEL_PRINTF`: "this invocation is the probed one" (bool id), set at entry.
    probe_m: Option<u32>,
    /// NaN-birth mode: the float sources of the VALU instruction being lowered.
    probe_src: Option<[u32; 3]>,
    /// Lattice mode: the probed pixel's cell bits for a record's `pc` dword.
    probe_cell: Option<u32>,
    // @probe-end

    // Constant caches
    const_true: u32,
    const_false: u32,
    consts_u32: HashMap<u32, u32>,
    consts_u64: HashMap<u64, u32>,
    consts_f32: HashMap<u32, u32>,
    /// Reverse maps of `consts_u32`/`consts_f32` (`id -> raw 32-bit pattern`) for 0-instruction
    /// constant bitcast elision (`bitcast_f32(const_u32(b)) == const_f32_bits(b)`).
    const_u32_bits: HashMap<u32, u32>,
    const_f32_bits: HashMap<u32, u32>,

    // Intra-BB SSA forwarding + dual (u32, f32) register cache + intra-BB bitcast dedup
    ssa_active: bool,
    ssa_body_start: usize,
    ssa_vars: HashMap<u32, SsaSlot>,
    ssa_dirty_order: Vec<u32>,
    bb_u32_to_f32: HashMap<u32, u32>,
    bb_f32_to_u32: HashMap<u32, u32>,
    /// Reverse maps (`var_id -> reg`) for BB-exit dead-store elision.
    var_to_sgpr: HashMap<u32, u8>,
    var_to_vgpr: HashMap<u32, u8>,
    /// True while lowering an instruction whose SCC output is provably dead (elides SCC ops/stores).
    skip_dead_scc: bool,

    opts: CompileOptions,
    use_float_controls2: bool,
    /// Lane masks are single SGPRs (`ShaderAbi::wave32`).
    wave32: bool,
    /// When `ShaderAbi::explicit_wave32` disagreed with the single-lane code heuristic:
    /// `Some((hw_wave32, heuristic_wave32))`.
    ps_w32_disagreement: Option<(bool, bool)>,

    stage: ShaderStage,
    /// Graphics stages run one lane per invocation (lane 0, EXEC = 1); cross-lane mask
    /// builders collapse to that lane instead of using subgroup operations.
    single_lane: bool,
    /// Single-lane replica model / partial-wave / spill-only VGPR shadows: `(vgpr, lane) -> Function var`.
    spill_shadows: BTreeMap<(u8, u32), u32>,
    /// Multi-lane spill-only VGPRs promoted entirely into `spill_shadows` (no VGPR var needed).
    spill_only_vgprs: BTreeSet<u8>,
    /// Permlane sites (pc bytes) lowered as a self copy: they feed an idempotent combine (R3).
    permlane_self: BTreeSet<u32>,
    /// Pixel module with `quad_perm` DPP: real quad ops, helper-off EXEC, quad-any WQM (R6/R7).
    quad_mode: bool,
    /// Module-scope variables referenced by the entry point (SPIR-V 1.4+ interface list).
    interface: Vec<u32>,
    /// Capabilities already declared.
    caps: BTreeSet<u32>,
    /// Extensions already declared.
    exts: BTreeSet<&'static str>,
    gfx: stage::GfxState,
    res: mem::ResourceState,
    mesh: mesh::MeshState,
}

fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let len = (operands.len() + 1) as u32;
    let mut v = Vec::with_capacity(len as usize);
    v.push((len << 16) | (opcode as u32));
    v.extend_from_slice(operands);
    v
}

impl SpvBuilder {
    fn new_with_lifted(
        ir: &IrModule,
        orig_ir: &IrModule,
        opts: &CompileOptions,
        lifted: Vec<ray_query_lift::LiftedBvh64Loop>,
    ) -> Self {
        let use_fc2 = opts.enable_float_controls2 && ir.uses_fp_ops;
        let lifted_map: HashMap<u32, ray_query_lift::LiftedBvh64Loop> =
            lifted.into_iter().map(|lp| (lp.entry_block, lp)).collect();
        let wave32 = opts.abi.is_some_and(|a| a.explicit_wave32.unwrap_or(a.wave32));
        let pre_consts = if !lifted_map.is_empty() {
            compute_block_sgpr_consts(orig_ir, wave32)
        } else {
            Vec::new()
        };
        let mut b = Self {
            next_id: 1,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            annotations: Vec::new(),
            types_consts: Vec::new(),
            func_vars: Vec::new(),
            body: Vec::new(),
            bvh_helper_fn: None,
            straddle_load_fns: HashMap::new(),
            fallback_load_fns: HashMap::new(),
            guest_load_fns: HashMap::new(),
            straddle_store_fns: HashMap::new(),
            typed_load_fns: HashMap::new(),
            typed_encode_fns: HashMap::new(),
            typed_store_straddle_fn: None,
            hw_tlas_lookup_fn: None,
            hw_leaf_map_lookup_fn: None,
            mesh_linear_phases: false,
            loop_smem_bases: HashMap::new(),
            loop_mubuf_bases: HashMap::new(),
            loop_global_bases: HashMap::new(),
            bb_smem_live: HashMap::new(),
            bb_smem_plan: HashMap::new(),
            bb_smem_prefetched: HashMap::new(),
            cur_inst_idx: None,
            fn_types: HashMap::new(),
            helper_fns: Vec::new(),
            glsl_ext: 0,
            ty_void: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_u64: 0,
            ty_f32: 0,
            ty_v2f32: 0,
            ty_v3u32: 0,
            ty_v3f32: 0,
            ty_v4u32: 0,
            ty_fn_void: 0,
            ty_ptr_func_bool: 0,
            ty_ptr_func_u32: 0,
            ty_ptr_func_u64: 0,
            ty_ptr_input_u32: 0,
            ty_ptr_input_v3u32: 0,
            ty_ptr_pc_struct: 0,
            ty_ptr_pc_u32: 0,
            ty_ptr_pc_u64: 0,
            ty_ptr_psb_u32_struct: 0,
            ty_ptr_psb_ro_u32_struct: 0,
            ty_ptr_psb_u32: 0,
            ty_ptr_psb_v4u32: 0,
            ty_ptr_psb_ro_v4u32_struct: 0,
            ty_v2u32: 0,
            ty_ptr_psb_v2u32: 0,
            ty_ptr_psb_ro_v2u32_struct: 0,
            ty_u8: 0,
            ty_ptr_psb_u8_struct: 0,
            ty_ptr_psb_u8: 0,
            ty_u16: 0,
            ty_ptr_psb_u16_struct: 0,
            ty_ptr_psb_u16: 0,
            ty_ptr_psb_u64_struct: 0,
            ty_ptr_psb_u64: 0,
            ty_ptr_wg_u32: 0,
            ty_accel: 0,
            ty_ptr_uc_accel: 0,
            ty_ray_query: 0,
            ty_ptr_func_rq: 0,
            var_tlas: 0,
            var_tlas_arr: 0,
            var_rq: 0,
            var_rq_alive: 0,
            var_rq_cand: 0,
            var_rq_tri: 0,
            var_rq_cb_iter: 0,
            var_rq_inst_ptr: 0,
            var_rq_wf_rem: 0,
            lifted_bvh64_by_block: lifted_map,
            var_wg_id: 0,
            var_lid: 0,
            var_sg_size: 0,
            var_sg_lid: 0,
            var_pc: 0,
            var_lds: 0,
            lds_dwords: 0,
            sgpr_vars: BTreeMap::new(),
            sgpr_consts: BTreeMap::new(),
            block_sgpr_consts: pre_consts,
            in_lifted_callback: false,
            vgpr_vars: BTreeMap::new(),
            var_exec: 0,
            var_exec_hi: 0,
            var_lane_active: 0,
            exec_always_active: false,
            var_vcc: 0,
            var_vcc_hi: 0,
            var_scc: 0,
            var_m0: 0,
            var_pc_block: 0,
            var_iter_guard: 0,
            cfg_class: crate::cfg::CfgClass::Single,
            val_lane_id: 0,
            val_lane_bit_mask: 0,
            val_lane_in_hi: 0,
            val_wg_x: 0,
            val_page_table_bda: 0,
            val_zero_page: 0,
            val_null_page_bda: 0,
            val_sink_page_bda: 0,
            val_diag_bda: 0,
            val_shader_id: 0,
            fast_codegen: crate::spv_fast_enabled(),
            emit_diag: crate::spv_diag_enabled(),
            sparse_va: opts.use_page_table && opts.sparse_va.unwrap_or_else(crate::sparse_va_enabled),
            probe_m: None, // @probe
            probe_src: None, // @probe
            probe_cell: None, // @probe
            const_true: 0,
            const_false: 0,
            consts_u32: HashMap::new(),
            consts_u64: HashMap::new(),
            consts_f32: HashMap::new(),
            const_u32_bits: HashMap::new(),
            const_f32_bits: HashMap::new(),
            ssa_active: false,
            ssa_body_start: 0,
            ssa_vars: HashMap::new(),
            ssa_dirty_order: Vec::new(),
            bb_u32_to_f32: HashMap::new(),
            bb_f32_to_u32: HashMap::new(),
            var_to_sgpr: HashMap::new(),
            var_to_vgpr: HashMap::new(),
            skip_dead_scc: false,
            opts: opts.clone(),
            use_float_controls2: use_fc2,
            wave32: opts.abi.is_some_and(|a| a.explicit_wave32.unwrap_or(a.wave32)),
            ps_w32_disagreement: None,
            stage: opts.abi.map_or(ShaderStage::Compute, |a| a.stage),
            single_lane: opts.abi.is_some_and(|a| !a.stage.is_multi_lane()),
            spill_shadows: BTreeMap::new(),
            spill_only_vgprs: BTreeSet::new(),
            permlane_self: BTreeSet::new(),
            quad_mode: false,
            interface: Vec::new(),
            caps: BTreeSet::new(),
            exts: BTreeSet::new(),
            gfx: stage::GfxState::default(),
            res: mem::ResourceState::default(),
            mesh: mesh::MeshState::default(),
        };
        b.init_header_and_types(ir);
        b
    }

    fn id(&mut self) -> u32 {
        let r = self.next_id;
        self.next_id += 1;
        r
    }

    pub(super) fn get_or_create_fn_type(&mut self, ret: u32, params: &[u32]) -> u32 {
        let key = (ret, params.to_vec());
        if let Some(&ty) = self.fn_types.get(&key) {
            return ty;
        }
        let ty = self.id();
        let mut ops = Vec::with_capacity(2 + params.len());
        ops.push(ty);
        ops.push(ret);
        ops.extend_from_slice(params);
        self.types_consts.push(inst(OP_TYPE_FUNCTION, &ops));
        self.fn_types.insert(key, ty);
        ty
    }

    /// Declare a capability once.
    fn require_cap(&mut self, cap: u32) {
        if self.caps.insert(cap) {
            self.capabilities.push(inst(OP_CAPABILITY, &[cap]));
        }
    }

    /// Declare an extension once.
    fn require_ext(&mut self, name: &'static str) {
        if self.exts.insert(name) {
            self.extensions
                .push(inst(OP_EXTENSION, &encode_string(name)));
        }
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.consts_u32.get(&val) {
            return id;
        }
        let id = self.id();
        self.types_consts
            .push(inst(OP_CONSTANT, &[self.ty_u32, id, val]));
        self.consts_u32.insert(val, id);
        self.const_u32_bits.insert(id, val);
        id
    }

    fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.consts_u64.get(&val) {
            return id;
        }
        let id = self.id();
        let lo = (val & 0xFFFF_FFFF) as u32;
        let hi = (val >> 32) as u32;
        self.types_consts
            .push(inst(OP_CONSTANT, &[self.ty_u64, id, lo, hi]));
        self.consts_u64.insert(val, id);
        id
    }

    fn const_f32_bits(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.consts_f32.get(&bits) {
            return id;
        }
        let id = self.id();
        self.types_consts
            .push(inst(OP_CONSTANT, &[self.ty_f32, id, bits]));
        self.consts_f32.insert(bits, id);
        self.const_f32_bits.insert(id, bits);
        id
    }

    fn const_f32(&mut self, val: f32) -> u32 {
        self.const_f32_bits(val.to_bits())
    }

    fn init_header_and_types(&mut self, ir: &IrModule) {
        // Capabilities (subgroup operations only exist in the wave-per-subgroup compute model)
        let mut caps = vec![CAP_SHADER, CAP_INT64];
        if !self.single_lane {
            caps.extend([
                CAP_GROUP_NON_UNIFORM,
                CAP_GROUP_NON_UNIFORM_BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            ]);
        }
        caps.extend([
            CAP_VULKAN_MEMORY_MODEL,
            CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
            CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        ]);
        for cap in caps {
            self.require_cap(cap);
        }
        if self.use_float_controls2 {
            self.require_cap(if self.flush_denorm_f32() { CAP_DENORM_FLUSH_TO_ZERO } else { CAP_DENORM_PRESERVE });
            self.require_cap(CAP_FLOAT_CONTROLS_2);
            self.require_ext("SPV_KHR_float_controls2");
        }
        let has_hw_rt_lift = !self.lifted_bvh64_by_block.is_empty();
        if uses_vulkan_ray_query(ir) || has_hw_rt_lift {
            self.require_cap(CAP_RAY_QUERY_KHR);
            self.require_ext("SPV_KHR_ray_query");
        }
        if has_hw_rt_lift {
            self.require_cap(CAP_GROUP_NON_UNIFORM_VOTE);
        }

        // GLSL.std.450 import
        self.glsl_ext = self.id();
        let mut glsl_ops = vec![self.glsl_ext];
        glsl_ops.extend(encode_string("GLSL.std.450"));
        self.ext_imports.push(inst(OP_EXT_INST_IMPORT, &glsl_ops));

        self.memory_model = inst(
            OP_MEMORY_MODEL,
            &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_VULKAN],
        );

        // Scalar & vector types
        self.ty_void = self.id();
        self.types_consts.push(inst(OP_TYPE_VOID, &[self.ty_void]));

        self.ty_bool = self.id();
        self.types_consts.push(inst(OP_TYPE_BOOL, &[self.ty_bool]));

        self.ty_u32 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_INT, &[self.ty_u32, 32, 0]));

        self.ty_u64 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_INT, &[self.ty_u64, 64, 0]));

        self.ty_f32 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_FLOAT, &[self.ty_f32, 32]));

        self.ty_v2f32 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_VECTOR, &[self.ty_v2f32, self.ty_f32, 2]));

        self.ty_v3u32 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_VECTOR, &[self.ty_v3u32, self.ty_u32, 3]));

        self.ty_v3f32 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_VECTOR, &[self.ty_v3f32, self.ty_f32, 3]));

        self.ty_v4u32 = self.id();
        self.types_consts
            .push(inst(OP_TYPE_VECTOR, &[self.ty_v4u32, self.ty_u32, 4]));

        self.ty_fn_void = self.id();
        self.types_consts
            .push(inst(OP_TYPE_FUNCTION, &[self.ty_fn_void, self.ty_void]));

        self.const_true = self.id();
        self.types_consts
            .push(inst(OP_CONSTANT_TRUE, &[self.ty_bool, self.const_true]));
        self.const_false = self.id();
        self.types_consts
            .push(inst(OP_CONSTANT_FALSE, &[self.ty_bool, self.const_false]));

        // Pointer types
        if self.fast_codegen {
            self.ty_ptr_func_bool = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[self.ty_ptr_func_bool, SC_FUNCTION, self.ty_bool],
            ));
        }
        self.ty_ptr_func_u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_func_u32, SC_FUNCTION, self.ty_u32],
        ));
        self.ty_ptr_func_u64 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_func_u64, SC_FUNCTION, self.ty_u64],
        ));
        self.ty_ptr_input_u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_input_u32, SC_INPUT, self.ty_u32],
        ));
        self.ty_ptr_input_v3u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_input_v3u32, SC_INPUT, self.ty_v3u32],
        ));

        // Push constant struct (48 bytes):
        // 0: u64 page_table_bda, 1: u64 diag_bda, 2: u64 arg0_va, 3: u64 arg1_va,
        // 4: u32 param0, 5: u32 param1, 6: u32 shader_id, 7: u32 flags
        // With a hardware ABI, 16 user-SGPR dwords follow at offset 48 (`AbiPushConstants`).
        let user_sgpr_members = if self.opts.abi.is_some() {
            hamlet_ir::MAX_ABI_USER_SGPRS as u32
        } else {
            0
        };
        let ty_pc_struct = self.id();
        let mut pc_members = vec![
            ty_pc_struct,
            self.ty_u64,
            self.ty_u64,
            self.ty_u64,
            self.ty_u64,
            self.ty_u32,
            self.ty_u32,
            self.ty_u32,
            self.ty_u32,
        ];
        pc_members.extend((0..user_sgpr_members).map(|_| self.ty_u32));
        self.types_consts.push(inst(OP_TYPE_STRUCT, &pc_members));
        self.annotations
            .push(inst(OP_DECORATE, &[ty_pc_struct, DEC_BLOCK]));
        let user_offsets = (0..user_sgpr_members).map(|i| 48 + 4 * i);
        for (idx, off) in [0u32, 8, 16, 24, 32, 36, 40, 44]
            .into_iter()
            .chain(user_offsets)
            .enumerate()
        {
            self.annotations.push(inst(
                OP_MEMBER_DECORATE,
                &[ty_pc_struct, idx as u32, DEC_OFFSET, off],
            ));
        }
        self.ty_ptr_pc_struct = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_pc_struct, SC_PUSH_CONSTANT, ty_pc_struct],
        ));
        self.ty_ptr_pc_u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_pc_u32, SC_PUSH_CONSTANT, self.ty_u32],
        ));
        self.ty_ptr_pc_u64 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_pc_u64, SC_PUSH_CONSTANT, self.ty_u64],
        ));

        // PhysicalStorageBuffer wrapper structs (required Block decoration in Vulkan SPIR-V)
        let ty_psb_u32_struct = self.id();
        self.types_consts
            .push(inst(OP_TYPE_STRUCT, &[ty_psb_u32_struct, self.ty_u32]));
        self.annotations
            .push(inst(OP_DECORATE, &[ty_psb_u32_struct, DEC_BLOCK]));
        self.annotations.push(inst(
            OP_MEMBER_DECORATE,
            &[ty_psb_u32_struct, 0, DEC_OFFSET, 0],
        ));
        self.ty_ptr_psb_u32_struct = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[
                self.ty_ptr_psb_u32_struct,
                SC_PHYSICAL_STORAGE_BUFFER,
                ty_psb_u32_struct,
            ],
        ));
        self.ty_ptr_psb_u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_u32, SC_PHYSICAL_STORAGE_BUFFER, self.ty_u32],
        ));

        let ty_psb_u64_struct = self.id();
        self.types_consts
            .push(inst(OP_TYPE_STRUCT, &[ty_psb_u64_struct, self.ty_u64]));
        self.annotations
            .push(inst(OP_DECORATE, &[ty_psb_u64_struct, DEC_BLOCK]));
        self.annotations.push(inst(
            OP_MEMBER_DECORATE,
            &[ty_psb_u64_struct, 0, DEC_OFFSET, 0],
        ));
        if self.fast_codegen || self.sparse_va {
            // `ty_psb_u64_struct` is exclusively used for read-only page-table, Chunk Table,
            // and TLAS-table loads (`load_psb_u64`); marking member 0 `NonWritable` lets the
            // backend keep uniform lookups in scalar `SMEM` (`s_load_b64`) even after stores.
            self.annotations.push(inst(
                OP_MEMBER_DECORATE,
                &[ty_psb_u64_struct, 0, DEC_NON_WRITABLE],
            ));
        }
        self.ty_ptr_psb_u64_struct = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[
                self.ty_ptr_psb_u64_struct,
                SC_PHYSICAL_STORAGE_BUFFER,
                ty_psb_u64_struct,
            ],
        ));
        self.ty_ptr_psb_u64 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_u64, SC_PHYSICAL_STORAGE_BUFFER, self.ty_u64],
        ));
        self.ty_ptr_psb_v4u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_v4u32, SC_PHYSICAL_STORAGE_BUFFER, self.ty_v4u32],
        ));
        if self.fast_codegen {
            // Read-only PhysicalStorageBuffer wrappers for non-GLC `Smem` (`s_load` /
            // `s_buffer_load`), which read through RDNA 2's read-only scalar K$ cache and cannot
            // alias shader stores without cache invalidation.
            let ty_psb_ro_u32_struct = self.id();
            self.types_consts
                .push(inst(OP_TYPE_STRUCT, &[ty_psb_ro_u32_struct, self.ty_u32]));
            self.annotations
                .push(inst(OP_DECORATE, &[ty_psb_ro_u32_struct, DEC_BLOCK]));
            self.annotations.push(inst(
                OP_MEMBER_DECORATE,
                &[ty_psb_ro_u32_struct, 0, DEC_OFFSET, 0],
            ));
            self.annotations.push(inst(
                OP_MEMBER_DECORATE,
                &[ty_psb_ro_u32_struct, 0, DEC_NON_WRITABLE],
            ));
            self.ty_ptr_psb_ro_u32_struct = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[
                    self.ty_ptr_psb_ro_u32_struct,
                    SC_PHYSICAL_STORAGE_BUFFER,
                    ty_psb_ro_u32_struct,
                ],
            ));

            let ty_psb_ro_v4u32_struct = self.id();
            self.types_consts
                .push(inst(OP_TYPE_STRUCT, &[ty_psb_ro_v4u32_struct, self.ty_v4u32]));
            self.annotations
                .push(inst(OP_DECORATE, &[ty_psb_ro_v4u32_struct, DEC_BLOCK]));
            self.annotations.push(inst(
                OP_MEMBER_DECORATE,
                &[ty_psb_ro_v4u32_struct, 0, DEC_OFFSET, 0],
            ));
            self.annotations.push(inst(
                OP_MEMBER_DECORATE,
                &[ty_psb_ro_v4u32_struct, 0, DEC_NON_WRITABLE],
            ));
            self.ty_ptr_psb_ro_v4u32_struct = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[
                    self.ty_ptr_psb_ro_v4u32_struct,
                    SC_PHYSICAL_STORAGE_BUFFER,
                    ty_psb_ro_v4u32_struct,
                ],
            ));
        }

        // Builtin Input globals
        if self.stage.is_multi_lane() {
            self.var_wg_id = self.id();
            self.types_consts.push(inst(
                OP_VARIABLE,
                &[self.ty_ptr_input_v3u32, self.var_wg_id, SC_INPUT],
            ));
            self.annotations.push(inst(
                OP_DECORATE,
                &[self.var_wg_id, DEC_BUILTIN, BUILTIN_WORKGROUP_ID],
            ));

            self.var_lid = self.id();
            self.types_consts.push(inst(
                OP_VARIABLE,
                &[self.ty_ptr_input_v3u32, self.var_lid, SC_INPUT],
            ));
            self.annotations.push(inst(
                OP_DECORATE,
                &[self.var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID],
            ));

            self.var_sg_size = self.id();
            self.types_consts.push(inst(
                OP_VARIABLE,
                &[self.ty_ptr_input_u32, self.var_sg_size, SC_INPUT],
            ));
            self.annotations.push(inst(
                OP_DECORATE,
                &[self.var_sg_size, DEC_BUILTIN, BUILTIN_SUBGROUP_SIZE],
            ));

            self.var_sg_lid = self.id();
            self.types_consts.push(inst(
                OP_VARIABLE,
                &[self.ty_ptr_input_u32, self.var_sg_lid, SC_INPUT],
            ));
            self.annotations.push(inst(
                OP_DECORATE,
                &[
                    self.var_sg_lid,
                    DEC_BUILTIN,
                    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
                ],
            ));
            self.interface.extend([
                self.var_wg_id,
                self.var_lid,
                self.var_sg_size,
                self.var_sg_lid,
            ]);
            if self.stage == ShaderStage::Mesh {
                self.init_mesh_io(ir);
            }
        } else {
            self.init_graphics_io(ir);
        }

        // Push constant global
        self.var_pc = self.id();
        self.types_consts.push(inst(
            OP_VARIABLE,
            &[self.ty_ptr_pc_struct, self.var_pc, SC_PUSH_CONSTANT],
        ));
        self.interface.push(self.var_pc);

        // Optional LDS Workgroup array
        if ir.uses_lds && self.stage.is_multi_lane() {
            let min_dwords = if self.stage == ShaderStage::Mesh { 16 } else { 256 };
            let dwords = (ir.lds_bytes / 4).max(min_dwords);
            self.lds_dwords = dwords;
            let c_len = self.const_u32(dwords);
            let ty_arr = self.id();
            self.types_consts
                .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c_len]));
            let ty_ptr_wg_arr = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[ty_ptr_wg_arr, SC_WORKGROUP, ty_arr],
            ));
            self.ty_ptr_wg_u32 = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[self.ty_ptr_wg_u32, SC_WORKGROUP, self.ty_u32],
            ));
            self.var_lds = self.id();
            self.types_consts.push(inst(
                OP_VARIABLE,
                &[ty_ptr_wg_arr, self.var_lds, SC_WORKGROUP],
            ));
            self.interface.push(self.var_lds);
        }

        // Optional AccelerationStructureKHR & RayQueryKHR
        let has_hw_rt_lift = !self.lifted_bvh64_by_block.is_empty();
        if uses_vulkan_ray_query(ir) || has_hw_rt_lift {
            self.ty_accel = self.id();
            self.types_consts
                .push(inst(OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[self.ty_accel]));
            self.ty_ptr_uc_accel = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[self.ty_ptr_uc_accel, SC_UNIFORM_CONSTANT, self.ty_accel],
            ));
            if has_hw_rt_lift {
                let c_slots = self.const_u32(ray_query_lift::HW_TLAS_ARRAY_SLOTS);
                let ty_accel_arr = self.id();
                self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_accel_arr, self.ty_accel, c_slots]));
                let ty_ptr_uc_accel_arr = self.id();
                self.types_consts.push(inst(
                    OP_TYPE_POINTER,
                    &[ty_ptr_uc_accel_arr, SC_UNIFORM_CONSTANT, ty_accel_arr],
                ));
                self.var_tlas_arr = self.id();
                self.types_consts.push(inst(
                    OP_VARIABLE,
                    &[ty_ptr_uc_accel_arr, self.var_tlas_arr, SC_UNIFORM_CONSTANT],
                ));
                self.annotations
                    .push(inst(OP_DECORATE, &[self.var_tlas_arr, DEC_DESCRIPTOR_SET, 0]));
                self.annotations
                    .push(inst(OP_DECORATE, &[self.var_tlas_arr, DEC_BINDING, 0]));
                self.interface.push(self.var_tlas_arr);
            } else {
                self.var_tlas = self.id();
                self.types_consts.push(inst(
                    OP_VARIABLE,
                    &[self.ty_ptr_uc_accel, self.var_tlas, SC_UNIFORM_CONSTANT],
                ));
                self.annotations
                    .push(inst(OP_DECORATE, &[self.var_tlas, DEC_DESCRIPTOR_SET, 0]));
                self.annotations
                    .push(inst(OP_DECORATE, &[self.var_tlas, DEC_BINDING, 0]));
                self.interface.push(self.var_tlas);
            }

            self.ty_ray_query = self.id();
            self.types_consts
                .push(inst(OP_TYPE_RAY_QUERY_KHR, &[self.ty_ray_query]));
            self.ty_ptr_func_rq = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[self.ty_ptr_func_rq, SC_FUNCTION, self.ty_ray_query],
            ));
        }
    }

    fn alloc_func_bool(&mut self) -> u32 {
        let v = self.id();
        self.func_vars
            .push(inst(OP_VARIABLE, &[self.ty_ptr_func_bool, v, SC_FUNCTION]));
        v
    }

    fn alloc_func_u32(&mut self) -> u32 {
        let v = self.id();
        self.func_vars
            .push(inst(OP_VARIABLE, &[self.ty_ptr_func_u32, v, SC_FUNCTION]));
        v
    }

    fn alloc_func_u64(&mut self) -> u32 {
        let v = self.id();
        self.func_vars
            .push(inst(OP_VARIABLE, &[self.ty_ptr_func_u64, v, SC_FUNCTION]));
        v
    }

    fn load_var_bool(&mut self, var: u32) -> u32 {
        if self.ssa_active {
            if let Some(slot) = self.ssa_vars.get(&var)
                && let Some(id) = slot.u32_id
            {
                return id;
            }
            let r = self.id();
            self.body.push(inst(OP_LOAD, &[self.ty_bool, r, var]));
            self.ssa_vars
                .insert(var, SsaSlot { u32_id: Some(r), f32_id: None, dirty: false });
            return r;
        }
        let r = self.id();
        self.body.push(inst(OP_LOAD, &[self.ty_bool, r, var]));
        r
    }

    fn load_var_u32(&mut self, var: u32) -> u32 {
        if self.ssa_active {
            if let Some(&slot) = self.ssa_vars.get(&var) {
                if let Some(id) = slot.u32_id {
                    return id;
                }
                if let Some(fid) = slot.f32_id {
                    let uid = self.bitcast_u32(fid);
                    if let Some(s) = self.ssa_vars.get_mut(&var) {
                        s.u32_id = Some(uid);
                    }
                    return uid;
                }
            }
            let r = self.id();
            self.body.push(inst(OP_LOAD, &[self.ty_u32, r, var]));
            self.ssa_vars
                .insert(var, SsaSlot { u32_id: Some(r), f32_id: None, dirty: false });
            return r;
        }
        let r = self.id();
        self.body.push(inst(OP_LOAD, &[self.ty_u32, r, var]));
        r
    }

    fn load_var_f32(&mut self, var: u32) -> u32 {
        if self.ssa_active {
            if let Some(&slot) = self.ssa_vars.get(&var) {
                if let Some(fid) = slot.f32_id {
                    return fid;
                }
                if let Some(uid) = slot.u32_id {
                    let fid = self.bitcast_f32(uid);
                    if let Some(s) = self.ssa_vars.get_mut(&var) {
                        s.f32_id = Some(fid);
                    }
                    return fid;
                }
            }
            let uid = self.load_var_u32(var);
            let fid = self.bitcast_f32(uid);
            if let Some(s) = self.ssa_vars.get_mut(&var) {
                s.f32_id = Some(fid);
            }
            return fid;
        }
        let u = self.load_var_u32(var);
        self.bitcast_f32(u)
    }

    fn load_var_u64(&mut self, var: u32) -> u32 {
        if self.ssa_active {
            if let Some(slot) = self.ssa_vars.get(&var)
                && let Some(id) = slot.u32_id
            {
                return id;
            }
            let r = self.id();
            self.body.push(inst(OP_LOAD, &[self.ty_u64, r, var]));
            self.ssa_vars
                .insert(var, SsaSlot { u32_id: Some(r), f32_id: None, dirty: false });
            return r;
        }
        let r = self.id();
        self.body.push(inst(OP_LOAD, &[self.ty_u64, r, var]));
        r
    }

    fn store_var(&mut self, var: u32, val: u32) {
        if self.ssa_active {
            let entry = self.ssa_vars.entry(var).or_default();
            let was_dirty = entry.dirty;
            entry.u32_id = Some(val);
            entry.f32_id = None;
            entry.dirty = true;
            if !was_dirty {
                self.ssa_dirty_order.push(var);
            }
            return;
        }
        self.body.push(inst(OP_STORE, &[var, val]));
    }

    fn store_var_f32(&mut self, var: u32, fval: u32) {
        if self.ssa_active {
            let entry = self.ssa_vars.entry(var).or_default();
            let was_dirty = entry.dirty;
            entry.u32_id = None;
            entry.f32_id = Some(fval);
            entry.dirty = true;
            if !was_dirty {
                self.ssa_dirty_order.push(var);
            }
            return;
        }
        let u = self.bitcast_u32(fval);
        self.body.push(inst(OP_STORE, &[var, u]));
    }

    /// Activate intra-BB SSA forwarding over a provably branch-free straight-line segment.
    fn enable_ssa(&mut self) {
        debug_assert!(!self.ssa_active, "enable_ssa called while ssa_active is already true");
        self.res.clear_bb_cse();
        self.ssa_active = true;
        self.ssa_body_start = self.body.len();
    }

    /// Flush all dirty SSA register slots in deterministic insertion order and clear all
    /// intra-BB SSA + bitcast dedup caches. Machine-checked invariant: asserts no `OP_LABEL`
    /// was pushed to `self.body` while `ssa_active` was true.
    fn flush_and_invalidate_ssa(&mut self) {
        self.flush_and_invalidate_ssa_with_live(None);
    }

    /// Flush dirty SSA register slots, eliding stores (and `bitcast_u32`) for any register
    /// provably dead at basic-block exit when `live_out` is `Some`.
    fn flush_and_invalidate_ssa_with_live(&mut self, live_out: Option<BbLiveOut>) {
        self.res.clear_bb_cse();
        if !self.ssa_active {
            debug_assert!(self.ssa_vars.is_empty() && self.ssa_dirty_order.is_empty());
            return;
        }
        debug_assert!(
            !self.body[self.ssa_body_start..]
                .iter()
                .any(|w| (w[0] & 0xFFFF) == OP_LABEL as u32),
            "SSA soundness violation: OP_LABEL emitted while ssa_active=true"
        );
        self.ssa_active = false;
        let dirty_vars = std::mem::take(&mut self.ssa_dirty_order);
        for var in dirty_vars {
            let Some(&slot) = self.ssa_vars.get(&var) else {
                continue;
            };
            if !slot.dirty {
                continue;
            }
            if let Some(live) = live_out {
                if var == self.var_scc && !live.scc {
                    continue;
                }
                if let Some(&s) = self.var_to_sgpr.get(&var)
                    && ((live.sgpr >> s) & 1) == 0
                {
                    continue;
                }
                if let Some(live_v) = live.vgpr
                    && let Some(&v) = self.var_to_vgpr.get(&var)
                    && !bitset256_test(&live_v, v)
                {
                    continue;
                }
            }
            let val = if let Some(u) = slot.u32_id {
                u
            } else {
                let f = slot.f32_id.expect("dirty SsaSlot must hold u32_id or f32_id");
                if let Some(&u) = self.bb_f32_to_u32.get(&f) {
                    u
                } else {
                    self.bitcast_u32(f)
                }
            };
            self.body.push(inst(OP_STORE, &[var, val]));
        }
        self.ssa_vars.clear();
        self.bb_u32_to_f32.clear();
        self.bb_f32_to_u32.clear();
    }

    /// Discard any active SSA state on error return paths.
    fn abort_ssa(&mut self) {
        self.ssa_active = false;
        self.ssa_vars.clear();
        self.ssa_dirty_order.clear();
        self.bb_u32_to_f32.clear();
        self.bb_f32_to_u32.clear();
        self.res.clear_bb_cse();
    }

    /// Suspend caller SSA state while building an outlined module-level helper function.
    pub(super) fn suspend_ssa_for_helper(&mut self) -> SavedSsaState {
        self.res.clear_bb_cse();
        let saved = SavedSsaState {
            ssa_active: self.ssa_active,
            ssa_body_start: self.ssa_body_start,
            ssa_vars: std::mem::take(&mut self.ssa_vars),
            ssa_dirty_order: std::mem::take(&mut self.ssa_dirty_order),
            bb_u32_to_f32: std::mem::take(&mut self.bb_u32_to_f32),
            bb_f32_to_u32: std::mem::take(&mut self.bb_f32_to_u32),
        };
        self.ssa_active = false;
        self.ssa_body_start = 0;
        saved
    }

    /// Restore caller SSA state after emitting an outlined helper function.
    pub(super) fn resume_ssa_for_helper(&mut self, saved: SavedSsaState) {
        self.res.clear_bb_cse();
        self.ssa_active = saved.ssa_active;
        self.ssa_body_start = saved.ssa_body_start;
        self.ssa_vars = saved.ssa_vars;
        self.ssa_dirty_order = saved.ssa_dirty_order;
        self.bb_u32_to_f32 = saved.bb_u32_to_f32;
        self.bb_f32_to_u32 = saved.bb_f32_to_u32;
    }

    fn load_pc_u64(&mut self, field_idx: u32) -> u32 {
        let c_idx = self.const_u32(field_idx);
        let ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_pc_u64, ptr, self.var_pc, c_idx],
        ));
        let val = self.id();
        self.body.push(inst(OP_LOAD, &[self.ty_u64, val, ptr]));
        val
    }

    fn load_pc_u32(&mut self, field_idx: u32) -> u32 {
        let c_idx = self.const_u32(field_idx);
        let ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_pc_u32, ptr, self.var_pc, c_idx],
        ));
        let val = self.id();
        self.body.push(inst(OP_LOAD, &[self.ty_u32, val, ptr]));
        val
    }

    fn u64_lo(&mut self, v64: u32) -> u32 {
        let r = self.id();
        self.body.push(inst(OP_U_CONVERT, &[self.ty_u32, r, v64]));
        r
    }

    fn u64_hi(&mut self, v64: u32) -> u32 {
        let c32 = self.const_u64(32);
        let shifted = self.id();
        self.body.push(inst(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, shifted, v64, c32],
        ));
        self.u64_lo(shifted)
    }

    fn pack_u64(&mut self, lo: u32, hi: u32) -> u32 {
        let lo64 = self.id();
        self.body.push(inst(OP_U_CONVERT, &[self.ty_u64, lo64, lo]));
        let hi64 = self.id();
        self.body.push(inst(OP_U_CONVERT, &[self.ty_u64, hi64, hi]));
        let c32 = self.const_u64(32);
        let hi_sh = self.id();
        self.body.push(inst(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u64, hi_sh, hi64, c32],
        ));
        let r = self.id();
        self.body
            .push(inst(OP_BITWISE_OR, &[self.ty_u64, r, lo64, hi_sh]));
        r
    }

    /// 32-bit float denormal mode of the module (m6 p3m7b): the wave's `FLOAT_MODE`
    /// (`PGM_RSRC1[19:12]`) flushes `f32` denormals unless its `f32` field is 3 (preserve).
    /// The title's graphics packets carry `0xC0` / `0xCC` (flush in + out; measured on every
    /// logged PSO packet) and the graphics ABI is built with `FLOAT_MODE = 0`, so those modules
    /// are `DenormFlushToZero 32`. Its screen-space scattering PS relies on it: a weight sum
    /// that underflows must compare equal to 0, else `rcp(denormal)` = +Inf reaches the target
    /// as NaN. Without an ABI (Milestone 1 kernels) the mode stays `DenormPreserve 32`.
    fn flush_denorm_f32(&self) -> bool {
        self.opts.abi.is_some_and(|a| a.float_mode.denorm_f32 != 3)
    }

    fn bitcast_f32(&mut self, u: u32) -> u32 {
        if self.fast_codegen {
            if let Some(&bits) = self.const_u32_bits.get(&u) {
                return self.const_f32_bits(bits);
            }
            if self.ssa_active
                && let Some(&f) = self.bb_u32_to_f32.get(&u)
            {
                return f;
            }
        }
        let r = self.id();
        self.body.push(inst(OP_BITCAST, &[self.ty_f32, r, u]));
        if self.ssa_active {
            self.bb_u32_to_f32.insert(u, r);
            self.bb_f32_to_u32.entry(r).or_insert(u);
        }
        r
    }

    fn bitcast_u32(&mut self, f: u32) -> u32 {
        if self.fast_codegen {
            if let Some(&bits) = self.const_f32_bits.get(&f) {
                return self.const_u32(bits);
            }
            if self.ssa_active
                && let Some(&u) = self.bb_f32_to_u32.get(&f)
            {
                return u;
            }
        }
        let r = self.id();
        self.body.push(inst(OP_BITCAST, &[self.ty_u32, r, f]));
        if self.ssa_active {
            self.bb_f32_to_u32.insert(f, r);
            self.bb_u32_to_f32.entry(r).or_insert(f);
        }
        r
    }

    fn read_sgpr(&mut self, s: u8) -> u32 {
        match s {
            106 => self.read_operand_u32(Operand::VccLo),
            107 => self.read_operand_u32(Operand::VccHi),
            124 => self.read_operand_u32(Operand::M0),
            125 => self.const_u32(0),
            126 => self.read_operand_u32(Operand::ExecLo),
            127 => self.read_operand_u32(Operand::ExecHi),
            _ => {
                let var = *self
                    .sgpr_vars
                    .get(&s)
                    .unwrap_or_else(|| panic!("untracked SGPR s{s}"));
                self.load_var_u32(var)
            }
        }
    }

    /// Prove subgroup uniformity of a `u32` value via `OpGroupNonUniformBroadcastFirst` under
    /// `fast_codegen` in multi-lane stages (Compute and Mesh) outside lifted RT callbacks.
    /// Returns `val` unchanged otherwise.
    pub(super) fn subgroup_broadcast_first_u32(&mut self, val: u32) -> u32 {
        if self.fast_codegen && !self.single_lane && !self.in_lifted_callback {
            self.require_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
            let c_sg = self.const_u32(SCOPE_SUBGROUP);
            let r = self.id();
            self.body.push(inst(
                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                &[self.ty_u32, r, c_sg, val],
            ));
            r
        } else {
            val
        }
    }

    fn write_sgpr(&mut self, s: u8, val: u32) {
        // Every write invalidates the tracked constant; `emit_inst` records it again after
        // a constant move.
        self.sgpr_consts.remove(&s);
        match s {
            106 => self.write_sdst_u32(ScalarDst::VccLo, val),
            107 => self.write_sdst_u32(ScalarDst::VccHi, val),
            124 => self.write_sdst_u32(ScalarDst::M0, val),
            125 => {}
            126 => self.write_sdst_u32(ScalarDst::ExecLo, val),
            127 => self.write_sdst_u32(ScalarDst::ExecHi, val),
            _ => {
                if let Some(&var) = self.sgpr_vars.get(&s) {
                    self.store_var(var, val);
                }
            }
        }
    }

    fn read_vgpr(&mut self, v: u8) -> u32 {
        let var = *self
            .vgpr_vars
            .get(&v)
            .unwrap_or_else(|| panic!("untracked VGPR v{v}"));
        self.load_var_u32(var)
    }

    pub(super) fn read_vgpr_f32(&mut self, v: u8) -> u32 {
        let var = *self
            .vgpr_vars
            .get(&v)
            .unwrap_or_else(|| panic!("untracked VGPR v{v}"));
        self.load_var_f32(var)
    }

    pub(super) fn read_operand_f32(&mut self, op: Operand) -> u32 {
        match op {
            Operand::Vgpr(v) => self.read_vgpr_f32(v),
            Operand::Sgpr(s) if s < 106 => {
                let var = *self
                    .sgpr_vars
                    .get(&s)
                    .unwrap_or_else(|| panic!("untracked SGPR s{s}"));
                self.load_var_f32(var)
            }
            Operand::InlineFloat(bits) | Operand::Literal(bits) => self.const_f32_bits(bits),
            Operand::InlineInt(i) => self.const_f32_bits(i as u32),
            Operand::Null => self.const_f32_bits(0),
            other => {
                let u = self.read_operand_u32(other);
                self.bitcast_f32(u)
            }
        }
    }

    fn operand_has_f32_only(&self, op: Operand) -> bool {
        let var = match op {
            Operand::Vgpr(v) => self.vgpr_vars.get(&v).copied(),
            Operand::Sgpr(s) if s < 106 => self.sgpr_vars.get(&s).copied(),
            _ => None,
        };
        var.and_then(|v| self.ssa_vars.get(&v))
            .is_some_and(|s| s.u32_id.is_none() && s.f32_id.is_some())
    }

    fn operand_prefers_f32(&self, op: Operand) -> bool {
        match op {
            Operand::InlineFloat(_) | Operand::Literal(_) | Operand::InlineInt(_) | Operand::Null => {
                true
            }
            Operand::Vgpr(v) => self
                .vgpr_vars
                .get(&v)
                .and_then(|id| self.ssa_vars.get(id))
                .is_some_and(|s| s.f32_id.is_some()),
            Operand::Sgpr(s) if s < 106 => self
                .sgpr_vars
                .get(&s)
                .and_then(|id| self.ssa_vars.get(id))
                .is_some_and(|s| s.f32_id.is_some()),
            _ => false,
        }
    }

    /// True when `var_exec` and `var_vcc` are stored natively as `ty_u32` (with `var_vcc_hi`
    /// holding `s107` separately), eliminating thousands of `u32 <-> u64` `OpUConvert` ops in Wave32.
    #[inline]
    pub(super) fn u32_masks(&self) -> bool {
        self.fast_codegen && self.wave32
    }

    /// True when `EXEC` and `VCC` are stored as split `ty_u32` Function variables
    /// (`var_exec` + `var_exec_hi` when `!wave32`, `var_vcc` + `var_vcc_hi`), eliminating
    /// `u32 <-> u64` `OpUConvert` round-trips in both Wave32 and Wave64.
    #[inline]
    pub(super) fn split_u32_masks(&self) -> bool {
        self.fast_codegen
    }

    /// Compute `((exec >> lane_id) & 1) != 0` from a 64-bit mask.
    fn compute_lane_active_from_exec(&mut self, exec: u32) -> u32 {
        self.lane_bit(exec)
    }

    /// Load the low 32 bits of `EXEC` (`ty_u32`) natively without `u64` conversion.
    pub(super) fn load_exec_u32(&mut self) -> u32 {
        if self.split_u32_masks() {
            self.load_var_u32(self.var_exec)
        } else {
            let v = self.load_var_u64(self.var_exec);
            self.u64_lo(v)
        }
    }

    /// Load `EXEC` as a `(lo, hi)` `ty_u32` pair with zero `OpUConvert` under `split_u32_masks()`.
    pub(super) fn load_exec_pair(&mut self) -> (u32, u32) {
        if self.split_u32_masks() {
            let lo = self.load_var_u32(self.var_exec);
            let hi = if self.wave32 {
                self.const_u32(0)
            } else {
                self.load_var_u32(self.var_exec_hi)
            };
            (lo, hi)
        } else {
            let v = self.load_var_u64(self.var_exec);
            let lo = self.u64_lo(v);
            let hi = if self.wave32 {
                self.const_u32(0)
            } else {
                self.u64_hi(v)
            };
            (lo, hi)
        }
    }

    /// Load `EXEC` as `ty_u64` (zero-extending in Wave32 `split_u32_masks` mode).
    pub(super) fn load_exec_u64(&mut self) -> u32 {
        if self.split_u32_masks() {
            let lo = self.load_var_u32(self.var_exec);
            if self.wave32 {
                self.zext64(lo)
            } else {
                let hi = self.load_var_u32(self.var_exec_hi);
                self.pack_u64(lo, hi)
            }
        } else {
            self.load_var_u64(self.var_exec)
        }
    }

    /// Load `vcc_lo` (`ty_u32`) natively without `u64` conversion.
    pub(super) fn load_vcc_u32(&mut self) -> u32 {
        if self.split_u32_masks() {
            self.load_var_u32(self.var_vcc)
        } else {
            let v = self.load_var_u64(self.var_vcc);
            self.u64_lo(v)
        }
    }

    /// Load `VCC` as a `(lo, hi)` `ty_u32` pair with zero `OpUConvert` under `split_u32_masks()`.
    pub(super) fn load_vcc_pair(&mut self) -> (u32, u32) {
        if self.split_u32_masks() {
            (
                self.load_var_u32(self.var_vcc),
                self.load_var_u32(self.var_vcc_hi),
            )
        } else {
            let v = self.load_var_u64(self.var_vcc);
            (self.u64_lo(v), self.u64_hi(v))
        }
    }

    /// Load full 64-bit `VCC` (`{vcc_hi, vcc_lo}`).
    pub(super) fn load_vcc_u64(&mut self) -> u32 {
        if self.split_u32_masks() {
            let lo = self.load_var_u32(self.var_vcc);
            let hi = self.load_var_u32(self.var_vcc_hi);
            self.pack_u64(lo, hi)
        } else {
            self.load_var_u64(self.var_vcc)
        }
    }

    /// Write `var_exec` (and `var_exec_hi` in Wave64) natively from `(lo, hi)` `ty_u32` halves
    /// and keep `var_lane_active` in sync with zero `OpUConvert`.
    pub(super) fn set_exec_pair(&mut self, lo: u32, hi: u32) {
        assert!(!self.exec_always_active, "set_exec_pair called on exec_always_active shader");
        if self.split_u32_masks() {
            self.store_var(self.var_exec, lo);
            if !self.wave32 {
                self.store_var(self.var_exec_hi, hi);
            }
            if self.var_lane_active != 0 {
                let active = if self.wave32 {
                    self.lane_bit_u32(lo)
                } else {
                    self.lane_bit_pair(lo, hi)
                };
                self.store_var(self.var_lane_active, active);
            }
        } else {
            let packed = if self.wave32 {
                let c0 = self.const_u32(0);
                self.pack_u64(lo, c0)
            } else {
                self.pack_u64(lo, hi)
            };
            self.set_exec(packed);
        }
    }

    /// Write `var_exec` natively from a 32-bit mask (zero-extending upper 32 bits) and keep
    /// `var_lane_active` in sync.
    pub(super) fn set_exec_u32(&mut self, new_lo: u32) {
        assert!(!self.exec_always_active, "set_exec_u32 called on exec_always_active shader");
        if self.u32_masks() {
            self.store_var(self.var_exec, new_lo);
            if self.var_lane_active != 0 {
                let active = self.lane_bit_u32(new_lo);
                self.store_var(self.var_lane_active, active);
            }
        } else if self.split_u32_masks() {
            let zero = self.const_u32(0);
            self.set_exec_pair(new_lo, zero);
        } else {
            let zero = self.const_u32(0);
            let packed = self.pack_u64(new_lo, zero);
            self.set_exec(packed);
        }
    }

    /// Write `var_exec` (from a `ty_u64` value) and keep `var_lane_active` synchronized.
    pub(super) fn set_exec(&mut self, new_exec: u32) {
        assert!(!self.exec_always_active, "set_exec called on exec_always_active shader");
        if self.u32_masks() {
            let lo = self.u64_lo(new_exec);
            self.set_exec_u32(lo);
            return;
        }
        if self.split_u32_masks() {
            let lo = self.u64_lo(new_exec);
            let hi = self.u64_hi(new_exec);
            self.set_exec_pair(lo, hi);
            return;
        }
        self.store_var(self.var_exec, new_exec);
        if self.var_lane_active != 0 {
            let active = self.compute_lane_active_from_exec(new_exec);
            self.store_var(self.var_lane_active, active);
        }
    }

    /// Evaluate whether the current lane is active in `EXEC`.
    fn emit_lane_active(&mut self) -> u32 {
        if self.exec_always_active {
            return self.const_true;
        }
        if self.var_lane_active != 0 {
            return self.load_var_bool(self.var_lane_active);
        }
        if self.u32_masks() {
            let exec32 = self.load_var_u32(self.var_exec);
            self.lane_bit_u32(exec32)
        } else if self.split_u32_masks() {
            let (lo, hi) = self.load_exec_pair();
            self.lane_bit_pair(lo, hi)
        } else {
            let exec = self.load_var_u64(self.var_exec);
            self.compute_lane_active_from_exec(exec)
        }
    }

    /// Masked VGPR write respecting RDNA 2 `EXEC` per-lane mask.
    fn write_vgpr_masked(&mut self, v: u8, new_val: u32) {
        let Some(&var) = self.vgpr_vars.get(&v) else {
            return;
        };
        if self.exec_always_active {
            self.store_var(var, new_val);
            self.replicate_to_shadows(v, var);
            return;
        }
        let active = self.emit_lane_active();
        let old_val = self.load_var_u32(var);
        let sel = self.id();
        self.body.push(inst(
            OP_SELECT,
            &[self.ty_u32, sel, active, new_val, old_val],
        ));
        self.store_var(var, sel);
        self.replicate_to_shadows(v, var);
    }

    /// Masked `f32` VGPR write keeping the intra-BB register slot in `ty_f32` (0 `OpBitcast`).
    pub(super) fn write_vgpr_f32_masked(&mut self, v: u8, new_fval: u32) {
        let Some(&var) = self.vgpr_vars.get(&v) else {
            return;
        };
        if !self.ssa_active {
            let u = self.bitcast_u32(new_fval);
            self.write_vgpr_masked(v, u);
            return;
        }
        if self.exec_always_active {
            self.store_var_f32(var, new_fval);
            self.replicate_to_shadows(v, var);
            return;
        }
        let active = self.emit_lane_active();
        let old_fval = self.load_var_f32(var);
        let sel = self.select(self.ty_f32, active, new_fval, old_fval);
        self.store_var_f32(var, sel);
        self.replicate_to_shadows(v, var);
    }

    /// Apply VOP3 `omod` and `clamp` directly on a `ty_f32` SSA value (0 `OpBitcast`).
    pub(super) fn finish_f32(&mut self, mut f: u32, omod: u8, clamp: bool) -> u32 {
        let scale = match omod & 3 {
            1 => Some(2.0f32),
            2 => Some(4.0f32),
            3 => Some(0.5f32),
            _ => None,
        };
        if let Some(s) = scale {
            let c = self.const_f32(s);
            f = self.op2(OP_F_MUL, self.ty_f32, f, c);
        }
        if clamp {
            let c0 = self.const_f32(0.0);
            let c1 = self.const_f32(1.0);
            f = self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, c0, c1]);
        }
        f
    }

    fn read_operand_u32(&mut self, op: Operand) -> u32 {
        match op {
            Operand::Sgpr(s) => self.read_sgpr(s),
            Operand::Vgpr(v) => self.read_vgpr(v),
            Operand::VccLo => self.load_vcc_u32(),
            Operand::VccHi => {
                if self.split_u32_masks() {
                    self.load_var_u32(self.var_vcc_hi)
                } else {
                    let v = self.load_var_u64(self.var_vcc);
                    self.u64_hi(v)
                }
            }
            Operand::ExecLo => self.load_exec_u32(),
            Operand::ExecHi => {
                if self.u32_masks() {
                    // RDNA 2 Wave32 hardware hardwires `EXEC_HI` to 0 (reads 0, writes ignored).
                    self.const_u32(0)
                } else if self.split_u32_masks() {
                    self.load_var_u32(self.var_exec_hi)
                } else {
                    let v = self.load_var_u64(self.var_exec);
                    self.u64_hi(v)
                }
            }
            Operand::M0 => self.load_var_u32(self.var_m0),
            Operand::InlineInt(i) => self.const_u32(i as u32),
            Operand::InlineFloat(bits) => self.const_u32(bits),
            Operand::Literal(lit) => self.const_u32(lit),
            Operand::Null => self.const_u32(0),
            Operand::Scc => self.scc_as_u32(),
            Operand::VccZ | Operand::ExecZ => {
                let zero = if self.wave32 {
                    let lo = if op == Operand::VccZ {
                        self.load_vcc_u32()
                    } else {
                        self.load_exec_u32()
                    };
                    let c0 = self.const_u32(0);
                    self.op2(OP_I_EQUAL, self.ty_bool, lo, c0)
                } else if self.split_u32_masks() {
                    let (lo, hi) = if op == Operand::VccZ {
                        self.load_vcc_pair()
                    } else {
                        self.load_exec_pair()
                    };
                    let both = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
                    let c0 = self.const_u32(0);
                    self.op2(OP_I_EQUAL, self.ty_bool, both, c0)
                } else {
                    let mask = if op == Operand::VccZ {
                        self.load_vcc_u64()
                    } else {
                        self.load_exec_u64()
                    };
                    let c0_64 = self.const_u64(0);
                    self.op2(OP_I_EQUAL, self.ty_bool, mask, c0_64)
                };
                let c1 = self.const_u32(1);
                let c0 = self.const_u32(0);
                self.select(self.ty_u32, zero, c1, c0)
            }
        }
    }

    /// Read a 64-bit scalar operand directly as a `(lo, hi)` `ty_u32` pair with zero `OpUConvert`.
    pub(super) fn read_scalar64_pair(&mut self, src: Operand) -> (u32, u32) {
        match src {
            Operand::Sgpr(s) => (self.read_sgpr(s), self.read_sgpr(s + 1)),
            Operand::VccLo => self.load_vcc_pair(),
            Operand::ExecLo => self.load_exec_pair(),
            Operand::InlineInt(i) => {
                let v = i as i64 as u64;
                (self.const_u32(v as u32), self.const_u32((v >> 32) as u32))
            }
            Operand::Literal(l) => (self.const_u32(l), self.const_u32(0)),
            _ => (self.read_operand_u32(src), self.const_u32(0)),
        }
    }

    fn read_operand_u64(&mut self, op: Operand) -> u32 {
        match op {
            Operand::Sgpr(s) => {
                let lo = self.read_sgpr(s);
                let hi = self.read_sgpr(s + 1);
                self.pack_u64(lo, hi)
            }
            Operand::VccLo => self.load_vcc_u64(),
            Operand::ExecLo => self.load_exec_u64(),
            Operand::InlineInt(i) => self.const_u64(i as i64 as u64),
            Operand::Literal(l) => self.const_u64(l as u64),
            _ => {
                let lo = self.read_operand_u32(op);
                let zero = self.const_u32(0);
                self.pack_u64(lo, zero)
            }
        }
    }

    fn write_sdst_u32(&mut self, dst: ScalarDst, val: u32) {
        match dst {
            ScalarDst::Sgpr(s) => self.write_sgpr(s, val),
            ScalarDst::VccLo => {
                // Always preserve `vcc_hi` (`s107`): in RDNA 2 Wave32, the shader compiler
                // allocates `vcc_hi` as an independent general-purpose 32-bit SGPR, while
                // `BranchCond::VccZ/VccNz` and `Operand::VccZ` inspect only `vcc_lo`.
                if self.split_u32_masks() {
                    self.store_var(self.var_vcc, val);
                } else {
                    let cur = self.load_var_u64(self.var_vcc);
                    let hi = self.u64_hi(cur);
                    let packed = self.pack_u64(val, hi);
                    self.store_var(self.var_vcc, packed);
                }
            }
            ScalarDst::VccHi => {
                if self.split_u32_masks() {
                    self.store_var(self.var_vcc_hi, val);
                } else {
                    let cur = self.load_var_u64(self.var_vcc);
                    let lo = self.u64_lo(cur);
                    let packed = self.pack_u64(lo, val);
                    self.store_var(self.var_vcc, packed);
                }
            }
            ScalarDst::ExecLo => {
                if self.u32_masks() {
                    self.set_exec_u32(val);
                } else if self.split_u32_masks() {
                    let hi = self.load_var_u32(self.var_exec_hi);
                    self.set_exec_pair(val, hi);
                } else {
                    let hi = if self.wave32 {
                        self.const_u32(0)
                    } else {
                        let cur = self.load_var_u64(self.var_exec);
                        self.u64_hi(cur)
                    };
                    let packed = self.pack_u64(val, hi);
                    self.set_exec(packed);
                }
            }
            ScalarDst::ExecHi => {
                // RDNA 2 Wave32 hardware hardwires `EXEC_HI` to 0; writes to `EXEC_HI` are no-ops.
                if self.u32_masks() {
                    // no-op
                } else if self.split_u32_masks() {
                    let lo = self.load_var_u32(self.var_exec);
                    self.set_exec_pair(lo, val);
                } else if !self.wave32 {
                    let cur = self.load_var_u64(self.var_exec);
                    let lo = self.u64_lo(cur);
                    let packed = self.pack_u64(lo, val);
                    self.set_exec(packed);
                }
            }
            ScalarDst::M0 => self.store_var(self.var_m0, val),
            ScalarDst::Null => {}
        }
    }

    /// Write a 64-bit scalar destination directly from `(lo, hi)` `ty_u32` halves with zero `OpUConvert`.
    pub(super) fn write_scalar64_pair(&mut self, dst: ScalarDst, lo: u32, hi: u32) {
        match dst {
            ScalarDst::Sgpr(s) => {
                self.write_sgpr(s, lo);
                self.write_sgpr(s + 1, hi);
            }
            ScalarDst::VccLo => {
                if self.split_u32_masks() {
                    self.store_var(self.var_vcc, lo);
                    self.store_var(self.var_vcc_hi, hi);
                } else {
                    let v64 = self.pack_u64(lo, hi);
                    self.store_var(self.var_vcc, v64);
                }
            }
            ScalarDst::ExecLo => self.set_exec_pair(lo, hi),
            ScalarDst::Null => {}
            _ => self.write_sdst_u32(dst, lo),
        }
    }

    fn write_sdst_u64(&mut self, dst: ScalarDst, val64: u32) {
        match dst {
            ScalarDst::Sgpr(s) => {
                let lo = self.u64_lo(val64);
                let hi = self.u64_hi(val64);
                self.write_sgpr(s, lo);
                self.write_sgpr(s + 1, hi);
            }
            ScalarDst::VccLo => {
                if self.split_u32_masks() {
                    let lo = self.u64_lo(val64);
                    let hi = self.u64_hi(val64);
                    self.store_var(self.var_vcc, lo);
                    self.store_var(self.var_vcc_hi, hi);
                } else {
                    self.store_var(self.var_vcc, val64);
                }
            }
            ScalarDst::ExecLo => self.set_exec(val64),
            ScalarDst::Null => {}
            _ => {
                let lo = self.u64_lo(val64);
                self.write_sdst_u32(dst, lo);
            }
        }
    }

    /// True when `var_scc` is stored natively as `ty_bool` (avoiding thousands of
    /// `OpSelect(u32, cond, 1, 0)` + `OpINotEqual` conversions on SALU/branch pairs).
    #[inline]
    fn scc_is_bool(&self) -> bool {
        self.fast_codegen
    }

    fn scc_as_u32(&mut self) -> u32 {
        if self.scc_is_bool() {
            let b = self.load_var_bool(self.var_scc);
            let c1 = self.const_u32(1);
            let c0 = self.const_u32(0);
            self.select(self.ty_u32, b, c1, c0)
        } else {
            self.load_var_u32(self.var_scc)
        }
    }

    fn set_scc_from_bool(&mut self, cond: u32) {
        if self.skip_dead_scc {
            return;
        }
        if self.scc_is_bool() {
            self.store_var(self.var_scc, cond);
            return;
        }
        let c1 = self.const_u32(1);
        let c0 = self.const_u32(0);
        let sel = self.id();
        self.body
            .push(inst(OP_SELECT, &[self.ty_u32, sel, cond, c1, c0]));
        self.store_var(self.var_scc, sel);
    }

    fn set_scc_nonzero_u64(&mut self, val64: u32) {
        if self.skip_dead_scc {
            return;
        }
        let c0 = self.const_u64(0);
        let nz = self.id();
        self.body
            .push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, nz, val64, c0]));
        self.set_scc_from_bool(nz);
    }

    pub(super) fn set_scc_nonzero_pair(&mut self, lo: u32, hi: u32) {
        if self.skip_dead_scc {
            return;
        }
        let both = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
        let nz = self.u32_nonzero(both);
        self.set_scc_from_bool(nz);
    }

    /// Memory operand mask for guest `PhysicalStorageBuffer` loads.
    ///
    /// - When `sparse_va && ro`: the pointer was translated through the permanently-resident RO
    ///   **Sparse VA Chunk** array (`chunk_base_ro[32]` at `page_table_bda + 256`, backed by the
    ///   16 MiB all-zero `DEVICE_LOCAL` slab on unmapped/guard/poison pages), so omitting
    ///   `NonPrivatePointer` and marking `NonWritable` restores K$-cached GFX1101 scalar
    ///   `s_load_*` with zero risk of unbound-PRT faults.
    /// - When `sparse_va && !ro`: the pointer targets `chunk_base_rw[32]` (`VK_NULL_HANDLE` on
    ///   unbound PRT pages), so `NonPrivatePointer` (`0x20`) keeps AMD LLPC on L1$-cached VMEM
    ///   `global_load_*` with hardware `residencyNonResidentStrict` zero-return.
    #[inline]
    pub(super) fn guest_psb_load_mem_ops_mode(&self, ro: bool) -> u32 {
        if self.sparse_va && !ro {
            MEM_OP_ALIGNED | MEM_OP_NON_PRIVATE_POINTER
        } else {
            MEM_OP_ALIGNED
        }
    }

    #[inline]
    pub(super) fn guest_psb_load_mem_ops(&self) -> u32 {
        self.guest_psb_load_mem_ops_mode(false)
    }

    fn load_psb_u32(&mut self, addr64: u32) -> u32 {
        self.load_psb_u32_mode(addr64, false)
    }

    fn load_psb_u32_mode(&mut self, addr64: u32, ro: bool) -> u32 {
        let p_ty = if ro && self.ty_ptr_psb_ro_u32_struct != 0 {
            self.ty_ptr_psb_ro_u32_struct
        } else {
            self.ty_ptr_psb_u32_struct
        };
        let p_struct = self.id();
        self.body
            .push(inst(OP_CONVERT_U_TO_PTR, &[p_ty, p_struct, addr64]));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u32, p_elem, p_struct, c0],
        ));
        let val = self.id();
        let mem_ops = self.guest_psb_load_mem_ops_mode(ro);
        self.body.push(inst(
            OP_LOAD,
            &[self.ty_u32, val, p_elem, mem_ops, 4],
        ));
        val
    }

    fn load_psb_v4u32_mode(&mut self, addr64: u32, ro: bool) -> u32 {
        let p_elem = if ro && self.ty_ptr_psb_ro_v4u32_struct != 0 {
            let p_struct = self.id();
            self.body.push(inst(
                OP_CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_ro_v4u32_struct, p_struct, addr64],
            ));
            let c0 = self.const_u32(0);
            let p = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.ty_ptr_psb_v4u32, p, p_struct, c0],
            ));
            p
        } else {
            let p = self.id();
            self.body.push(inst(
                OP_CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_v4u32, p, addr64],
            ));
            p
        };
        let v = self.id();
        let mem_ops = self.guest_psb_load_mem_ops_mode(ro);
        self.body
            .push(inst(OP_LOAD, &[self.ty_v4u32, v, p_elem, mem_ops, 4]));
        v
    }

    fn ensure_psb_v2u32_types(&mut self) {
        if self.ty_ptr_psb_v2u32 != 0 {
            return;
        }
        let ty_v2u32 = self.vec_type(self.ty_u32, 2);
        self.ty_v2u32 = ty_v2u32;
        self.ty_ptr_psb_v2u32 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_v2u32, SC_PHYSICAL_STORAGE_BUFFER, ty_v2u32],
        ));
        if self.fast_codegen {
            let ty_s = self.id();
            self.types_consts.push(inst(OP_TYPE_STRUCT, &[ty_s, ty_v2u32]));
            self.annotations.push(inst(OP_DECORATE, &[ty_s, DEC_BLOCK]));
            self.annotations
                .push(inst(OP_MEMBER_DECORATE, &[ty_s, 0, DEC_OFFSET, 0]));
            self.annotations
                .push(inst(OP_MEMBER_DECORATE, &[ty_s, 0, DEC_NON_WRITABLE]));
            self.ty_ptr_psb_ro_v2u32_struct = self.id();
            self.types_consts.push(inst(
                OP_TYPE_POINTER,
                &[self.ty_ptr_psb_ro_v2u32_struct, SC_PHYSICAL_STORAGE_BUFFER, ty_s],
            ));
        }
    }

    fn load_psb_v2u32_mode(&mut self, addr64: u32, ro: bool) -> u32 {
        self.ensure_psb_v2u32_types();
        let p_elem = if ro && self.ty_ptr_psb_ro_v2u32_struct != 0 {
            let p_struct = self.id();
            self.body.push(inst(
                OP_CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_ro_v2u32_struct, p_struct, addr64],
            ));
            let c0 = self.const_u32(0);
            let p = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.ty_ptr_psb_v2u32, p, p_struct, c0],
            ));
            p
        } else {
            let p = self.id();
            self.body.push(inst(
                OP_CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_v2u32, p, addr64],
            ));
            p
        };
        let v = self.id();
        let mem_ops = self.guest_psb_load_mem_ops_mode(ro);
        self.body
            .push(inst(OP_LOAD, &[self.ty_v2u32, v, p_elem, mem_ops, 4]));
        v
    }

    fn ensure_psb_u8_types(&mut self) {
        if self.ty_u8 != 0 {
            return;
        }
        self.require_cap(CAP_INT8);
        self.require_cap(CAP_STORAGE_BUFFER_8BIT_ACCESS);
        self.ty_u8 = self.id();
        self.types_consts.push(inst(OP_TYPE_INT, &[self.ty_u8, 8, 0]));
        let ty_s = self.id();
        self.types_consts.push(inst(OP_TYPE_STRUCT, &[ty_s, self.ty_u8]));
        self.annotations.push(inst(OP_DECORATE, &[ty_s, DEC_BLOCK]));
        self.annotations.push(inst(OP_MEMBER_DECORATE, &[ty_s, 0, DEC_OFFSET, 0]));
        self.ty_ptr_psb_u8_struct = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_u8_struct, SC_PHYSICAL_STORAGE_BUFFER, ty_s],
        ));
        self.ty_ptr_psb_u8 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_u8, SC_PHYSICAL_STORAGE_BUFFER, self.ty_u8],
        ));
    }

    fn ensure_psb_u16_types(&mut self) {
        if self.ty_u16 != 0 {
            return;
        }
        self.require_cap(CAP_INT16);
        self.require_cap(CAP_STORAGE_BUFFER_16BIT_ACCESS);
        self.ty_u16 = self.id();
        self.types_consts.push(inst(OP_TYPE_INT, &[self.ty_u16, 16, 0]));
        let ty_s = self.id();
        self.types_consts.push(inst(OP_TYPE_STRUCT, &[ty_s, self.ty_u16]));
        self.annotations.push(inst(OP_DECORATE, &[ty_s, DEC_BLOCK]));
        self.annotations.push(inst(OP_MEMBER_DECORATE, &[ty_s, 0, DEC_OFFSET, 0]));
        self.ty_ptr_psb_u16_struct = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_u16_struct, SC_PHYSICAL_STORAGE_BUFFER, ty_s],
        ));
        self.ty_ptr_psb_u16 = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[self.ty_ptr_psb_u16, SC_PHYSICAL_STORAGE_BUFFER, self.ty_u16],
        ));
    }

    pub(super) fn store_psb_u8(&mut self, addr64: u32, val_u32: u32) {
        self.ensure_psb_u8_types();
        let v8 = self.op1(OP_U_CONVERT, self.ty_u8, val_u32);
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u8_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u8, p_elem, p_struct, c0],
        ));
        self.body.push(inst(OP_STORE, &[p_elem, v8, MEM_OP_ALIGNED, 1]));
    }

    pub(super) fn store_psb_u16(&mut self, addr64: u32, val_u32: u32) {
        self.ensure_psb_u16_types();
        let v16 = self.op1(OP_U_CONVERT, self.ty_u16, val_u32);
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u16_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u16, p_elem, p_struct, c0],
        ));
        self.body.push(inst(OP_STORE, &[p_elem, v16, MEM_OP_ALIGNED, 2]));
    }

    pub(super) fn load_psb_u8(&mut self, addr64: u32) -> u32 {
        self.ensure_psb_u8_types();
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u8_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u8, p_elem, p_struct, c0],
        ));
        let v8 = self.id();
        let mem_ops = self.guest_psb_load_mem_ops();
        self.body.push(inst(OP_LOAD, &[self.ty_u8, v8, p_elem, mem_ops, 1]));
        self.op1(OP_U_CONVERT, self.ty_u32, v8)
    }

    pub(super) fn load_psb_u16(&mut self, addr64: u32) -> u32 {
        self.ensure_psb_u16_types();
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u16_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u16, p_elem, p_struct, c0],
        ));
        let v16 = self.id();
        let mem_ops = self.guest_psb_load_mem_ops();
        self.body.push(inst(OP_LOAD, &[self.ty_u16, v16, p_elem, mem_ops, 2]));
        self.op1(OP_U_CONVERT, self.ty_u32, v16)
    }

    fn load_psb_u64(&mut self, addr64: u32) -> u32 {
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u64_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u64, p_elem, p_struct, c0],
        ));
        let val = self.id();
        self.body.push(inst(
            OP_LOAD,
            &[self.ty_u64, val, p_elem, MEM_OP_ALIGNED, 8],
        ));
        val
    }

    fn store_psb_u32(&mut self, addr64: u32, val_u32: u32) {
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u32_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u32, p_elem, p_struct, c0],
        ));
        self.body
            .push(inst(OP_STORE, &[p_elem, val_u32, MEM_OP_ALIGNED, 4]));
    }

    /// Host BDA of the 64 KiB guest page holding `guest_va` (one page-table load; an address
    /// outside the alias space reads entry 0, the zero page). Requires `use_page_table`.
    /// Load the raw 64-bit page-table entry for `guest_va` (returns `(raw_entry, off32)`).
    /// Out-of-space addresses read entry 0 (the zero page, whose `CONTIG_RUN == 0`).
    fn load_page_entry_raw(&mut self, guest_va: u32) -> (u32, u32) {
        debug_assert!(
            !self.sparse_va,
            "sparse VA must not emit legacy software page-table lookups"
        );
        let (pt_off, off32) = if self.fast_codegen {
            // RDNA 3 SALU lacks 64-bit unsigned `<`: use exact 32-bit math so uniform addresses
            // stay in 1-cycle SALU ops and never spill into `v_cmp_lt_u64_e64` + 2-SGPR masks.
            const _: () = assert!(
                mem::GUEST_TABLE_PAGES & 0xFFFF == 0
                    && mem::GUEST_TABLE_PAGES > 0
                    && mem::GUEST_TABLE_PAGES <= (1 << 29)
            );
            let lo32 = self.u64_lo(guest_va);
            let hi32 = self.u64_hi(guest_va);
            let c_hi_lim = self.const_u32(mem::GUEST_TABLE_PAGES >> 16);
            let in_space = self.op2(OP_U_LESS_THAN, self.ty_bool, hi32, c_hi_lim);
            let c16 = self.const_u32(16);
            let lo_page = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lo32, c16);
            let hi_page = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, hi32, c16);
            let raw_idx = self.op2(OP_BITWISE_OR, self.ty_u32, lo_page, hi_page);
            let c0 = self.const_u32(0);
            let page_idx = self.select(self.ty_u32, in_space, raw_idx, c0);
            let c3 = self.const_u32(3);
            let pt_off32 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, page_idx, c3);
            let off32 = self.u32_and_const(lo32, 0xFFFF);
            (self.zext64(pt_off32), off32)
        } else {
            let c16 = self.const_u64(16);
            let raw_idx = self.id();
            self.body.push(inst(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.ty_u64, raw_idx, guest_va, c16],
            ));
            let pages = self.const_u64(mem::GUEST_TABLE_PAGES as u64);
            let in_space = self.id();
            self.body.push(inst(OP_U_LESS_THAN, &[self.ty_bool, in_space, raw_idx, pages]));
            let c0 = self.const_u64(0);
            let page_idx = self.id();
            self.body.push(inst(OP_SELECT, &[self.ty_u64, page_idx, in_space, raw_idx, c0]));
            let c3 = self.const_u64(3);
            let pt_off = self.id();
            self.body.push(inst(
                OP_SHIFT_LEFT_LOGICAL,
                &[self.ty_u64, pt_off, page_idx, c3],
            ));
            let lo32 = self.u64_lo(guest_va);
            let off32 = self.u32_and_const(lo32, 0xFFFF);
            (pt_off, off32)
        };
        let pt_entry_addr = self.id();
        self.body.push(inst(
            OP_I_ADD,
            &[self.ty_u64, pt_entry_addr, self.val_page_table_bda, pt_off],
        ));
        let raw_entry = self.load_psb_u64(pt_entry_addr);
        (raw_entry, off32)
    }

    /// Decode `(base_bda, avail_bytes_u32, off32)` from a raw page-table entry and in-page offset.
    /// Bits `[1:0]` hold `ADOPTED_TAG`/`CMDMEM_TAG`; bits `[63:58]` hold the 6-bit `CONTIG_RUN`
    /// (`0..=63`, up to 4 MiB contiguous span). `avail_bytes = ((run + 1) << 16) - off32`.
    pub(super) fn decode_page_entry_with_run(&mut self, raw_entry: u32, off32: u32) -> (u32, u32) {
        const PAGE_ENTRY_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_FFFC;
        let addr_mask = self.const_u64(PAGE_ENTRY_ADDR_MASK);
        let base = self.op2(OP_BITWISE_AND, self.ty_u64, raw_entry, addr_mask);
        let raw_hi = self.u64_hi(raw_entry);
        let c26 = self.const_u32(26);
        let run32 = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw_hi, c26);
        let c1 = self.const_u32(1);
        let pages = self.op2(OP_I_ADD, self.ty_u32, run32, c1);
        let c16 = self.const_u32(16);
        let span_bytes = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, pages, c16);
        let avail_bytes = self.op2(OP_I_SUB, self.ty_u32, span_bytes, off32);
        (base, avail_bytes)
    }

    /// Look up `guest_va` and return `(page_bda, avail_bytes_u32, off32)`.
    pub(super) fn page_entry_with_run(&mut self, guest_va: u32) -> (u32, u32, u32) {
        let (raw_entry, off32) = self.load_page_entry_raw(guest_va);
        let (base, avail_bytes) = self.decode_page_entry_with_run(raw_entry, off32);
        (base, avail_bytes, off32)
    }

    fn page_base(&mut self, guest_va: u32) -> u32 {
        const PAGE_ENTRY_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_FFFC;
        let (raw_entry, _) = self.load_page_entry_raw(guest_va);
        // Bits [1:0] are `ADOPTED_TAG`/`CMDMEM_TAG`; bits [63:58] are `CONTIG_RUN`.
        let addr_mask = self.const_u64(PAGE_ENTRY_ADDR_MASK);
        self.op2(OP_BITWISE_AND, self.ty_u64, raw_entry, addr_mask)
    }

    /// Shared branchless 32-bit SALU **Chunk Table** translation (`32 × 2 GiB` hardware
    /// **Sparse VA Chunk** array). When `ro == true`, indexes `chunk_base_ro[0..32]` at
    /// `page_table_bda + 256` (where every unmapped/guard/poison page is permanently bound to the
    /// 16 MiB all-zero `DEVICE_LOCAL` slab, enabling K$-cached GFX1101 scalar SMEM `s_load_*`
    /// without PRT faults); when `ro == false`, indexes `chunk_base_rw[0..32]` at `page_table_bda`.
    fn translate_sparse_va_with_max_off_mode(
        &mut self,
        guest_va: u32,
        max_off: Option<u32>,
        ro: bool,
    ) -> u32 {
        const _: () = assert!(mem::GUEST_TABLE_PAGES == (32 << 15));
        let lo32 = self.u64_lo(guest_va);
        let hi32 = self.u64_hi(guest_va);
        let c16 = self.const_u32(16);
        let in_space = self.op2(OP_U_LESS_THAN, self.ty_bool, hi32, c16);
        let raw_off32 = self.u32_and_const(lo32, 0x7FFF_FFFF);
        let in_bounds = if let Some(max_off) = max_off {
            let fits_chunk = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, raw_off32, max_off);
            self.op2(OP_LOGICAL_AND, self.ty_bool, in_space, fits_chunk)
        } else {
            in_space
        };
        let c1 = self.const_u32(1);
        let c31 = self.const_u32(31);
        let hi_sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, hi32, c1);
        let lo_bit = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lo32, c31);
        let raw_chunk = self.op2(OP_BITWISE_OR, self.ty_u32, hi_sh, lo_bit);
        let c0 = self.const_u32(0);
        let chunk_idx = self.select(self.ty_u32, in_bounds, raw_chunk, c0);
        let chunk_off32 = self.select(self.ty_u32, in_bounds, raw_off32, c0);
        let c3 = self.const_u32(3);
        let base_off32 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, chunk_idx, c3);
        let table_off32 = if ro {
            let c256 = self.const_u32(256);
            self.op2(OP_I_ADD, self.ty_u32, base_off32, c256)
        } else {
            base_off32
        };
        let table_off = self.zext64(table_off32);
        let entry_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_page_table_bda, table_off);
        let chunk_base = self.load_psb_u64(entry_addr);
        let chunk_off = self.zext64(chunk_off32);
        self.op2(OP_I_ADD, self.ty_u64, chunk_base, chunk_off)
    }

    fn translate_sparse_va_with_max_off(&mut self, guest_va: u32, max_off: Option<u32>) -> u32 {
        self.translate_sparse_va_with_max_off_mode(guest_va, max_off, false)
    }

    /// Translate a 64-bit guest VA through the 512-byte **Chunk Table** for an access of
    /// `access_bytes` bytes (`1..=0x8000_0000`), choosing `chunk_base_ro` when `ro == true`.
    pub(super) fn translate_sparse_va_sized_mode(
        &mut self,
        guest_va: u32,
        access_bytes: u32,
        ro: bool,
    ) -> u32 {
        debug_assert!((1..=0x8000_0000).contains(&access_bytes));
        let max_off = (access_bytes > 1).then(|| self.const_u32(0x8000_0000u32 - access_bytes));
        self.translate_sparse_va_with_max_off_mode(guest_va, max_off, ro)
    }

    /// Translate a 64-bit guest VA through the RW **Chunk Table** for an access of
    /// `access_bytes` bytes (`1..=0x8000_0000`).
    pub(super) fn translate_sparse_va_sized(&mut self, guest_va: u32, access_bytes: u32) -> u32 {
        self.translate_sparse_va_sized_mode(guest_va, access_bytes, false)
    }

    /// Dynamic-width variant of [`Self::translate_sparse_va_sized`] where `access_bytes_id` is a
    /// runtime `u32` byte count (`0..=16`, e.g. dynamic typed-buffer stores).
    pub(super) fn translate_sparse_va_dyn_sized(
        &mut self,
        guest_va: u32,
        access_bytes_id: u32,
    ) -> u32 {
        let c_chunk = self.const_u32(0x8000_0000);
        let max_off = self.op2(OP_I_SUB, self.ty_u32, c_chunk, access_bytes_id);
        self.translate_sparse_va_with_max_off(guest_va, Some(max_off))
    }

    /// Translate a 64-bit guest VA through the 512-byte Dual **Chunk Table** (`chunk_base_rw`) for
    /// a 1-byte (or pre-proven in-chunk) access.
    pub(super) fn translate_sparse_va(&mut self, guest_va: u32) -> u32 {
        self.translate_sparse_va_sized(guest_va, 1)
    }

    /// Translate a 64-bit guest VA through the GPU BDA page table (or 512-byte Dual **Chunk
    /// Table** when `sparse_va` is active) if `use_page_table` is enabled.
    fn translate_guest_va(&mut self, guest_va: u32) -> u32 {
        if !self.opts.use_page_table {
            return guest_va;
        }
        if self.sparse_va {
            return self.translate_sparse_va(guest_va);
        }
        let page_bda = self.page_base(guest_va);
        let in_page = if self.fast_codegen {
            let lo32 = self.u64_lo(guest_va);
            let in_page32 = self.u32_and_const(lo32, 0xFFFF);
            self.zext64(in_page32)
        } else {
            let mask = self.const_u64(0xFFFF);
            let ip = self.id();
            self.body.push(inst(
                OP_BITWISE_AND,
                &[self.ty_u64, ip, guest_va, mask],
            ));
            ip
        };
        let host_bda = self.id();
        self.body
            .push(inst(OP_I_ADD, &[self.ty_u64, host_bda, page_bda, in_page]));
        host_bda
    }

    /// Lazily emit a module-level helper function for the cold page-straddling `n`-dword load
    /// path: `fn(pt_bda: u64, va: u64, lo: u64) -> [u32; n]`. Passing the already-translated `lo`
    /// avoids a redundant `page_base(va)` lookup in both outlined and inlined backend codegen.
    fn get_or_create_straddle_load_fn(&mut self, ro: bool, n: u32) -> (u32, u32) {
        if let Some(&entry) = self.straddle_load_fns.get(&(ro, n)) {
            return entry;
        }
        let c_n = self.const_u32(n);
        let ty_arr = self.id();
        self.types_consts
            .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c_n]));
        let ty_fn = self.get_or_create_fn_type(ty_arr, &[self.ty_u64, self.ty_u64, self.ty_u64]);
        let fn_id = self.id();
        let p_pt_bda = self.id();
        let p_va = self.id();
        let p_lo = self.id();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        self.val_page_table_bda = p_pt_bda;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let lo = p_lo;
        let c_last = self.const_u64(4 * (n as u64 - 1));
        let last = self.op2(OP_I_ADD, self.ty_u64, p_va, c_last);
        let hi = self.page_base(last);
        let lo32 = self.u64_lo(p_va);
        let off32 = self.u32_and_const(lo32, 0xFFFF);
        if n == 2 {
            // Exact for both straddling (`hi == next_page`, `(off32 + 4) & 0xFFFF == off32 + 4 - 0x10000`)
            // and non-straddling (`hi == lo`, `(off32 + 4) & 0xFFFF == off32 + 4`) with zero compares/selects.
            let in_page0 = self.zext64(off32);
            let host0 = self.op2(OP_I_ADD, self.ty_u64, lo, in_page0);
            let v0 = self.load_psb_u32_mode(host0, ro);
            let c4 = self.const_u32(4);
            let off1 = self.op2(OP_I_ADD, self.ty_u32, off32, c4);
            let in_page1_32 = self.u32_and_const(off1, 0xFFFF);
            let in_page1 = self.zext64(in_page1_32);
            let host1 = self.op2(OP_I_ADD, self.ty_u64, hi, in_page1);
            let v1 = self.load_psb_u32_mode(host1, ro);
            let arr = self.id();
            self.body
                .push(inst(OP_COMPOSITE_CONSTRUCT, &[ty_arr, arr, v0, v1]));
            self.body.push(inst(OP_RETURN_VALUE, &[arr]));
        } else {
            // Loop-free straight-line straddle for `n >= 3`: avoids inlining hundreds of
            // `OpLoopMerge` loops + dynamic-index `var_arr` allocas into `main`, which causes
            // LLVM's LoopUnroll/SROA to take minutes per large material shader.
            let mut elems = Vec::with_capacity(n as usize);
            let c_page = self.const_u32(0x1_0000);
            for k in 0..n {
                let host = if k == 0 {
                    let in_page = self.zext64(off32);
                    self.op2(OP_I_ADD, self.ty_u64, lo, in_page)
                } else if k == n - 1 {
                    // `hi = page_base(va + 4*(n-1))` is always the exact page of the last dword.
                    let c_k = self.const_u32(4 * k);
                    let off_k = self.op2(OP_I_ADD, self.ty_u32, off32, c_k);
                    let in_page32 = self.u32_and_const(off_k, 0xFFFF);
                    let in_page = self.zext64(in_page32);
                    self.op2(OP_I_ADD, self.ty_u64, hi, in_page)
                } else {
                    let c_k = self.const_u32(4 * k);
                    let off_k = self.op2(OP_I_ADD, self.ty_u32, off32, c_k);
                    let in_lo = self.op2(OP_U_LESS_THAN, self.ty_bool, off_k, c_page);
                    let page = self.select(self.ty_u64, in_lo, lo, hi);
                    let in_page32 = self.u32_and_const(off_k, 0xFFFF);
                    let in_page = self.zext64(in_page32);
                    self.op2(OP_I_ADD, self.ty_u64, page, in_page)
                };
                elems.push(self.load_psb_u32_mode(host, ro));
            }
            let arr = self.id();
            let mut ops = vec![ty_arr, arr];
            ops.extend_from_slice(&elems);
            self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &ops));
            self.body.push(inst(OP_RETURN_VALUE, &[arr]));
        }

        let mut fn_insts = Vec::with_capacity(self.body.len() + 7);
        // FunctionControl = 0 (inlineable): avoids forcing AMDGPU ABI call-frame scratch spills
        // (`s_swappc_b64` + caller-save VGPR spills) while keeping SPIR-V compact.
        fn_insts.push(inst(
            OP_FUNCTION,
            &[ty_arr, fn_id, 0, ty_fn],
        ));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt_bda]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_va]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_lo]));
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
        self.val_page_table_bda = saved_pt;
        self.resume_ssa_for_helper(saved_ssa);

        self.straddle_load_fns.insert((ro, n), (fn_id, ty_arr));
        (fn_id, ty_arr)
    }

    fn call_straddle_load(&mut self, va: u32, lo: u32, n: u32, ro: bool) -> Vec<u32> {
        let (fn_id, ty_arr) = self.get_or_create_straddle_load_fn(ro, n);
        let res = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[ty_arr, res, fn_id, self.val_page_table_bda, va, lo],
        ));
        let mut out = Vec::with_capacity(n as usize);
        for k in 0..n {
            let e = self.id();
            self.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, res, k]));
            out.push(e);
        }
        out
    }

    /// Lazily emit a shared module helper for the cold fallback of hoisted/clustered `Smem` and
    /// `Mubuf` loads: `fn(pt_bda: u64, va: u64) -> [u32; n]` (or `u32` when `n == 1`).
    /// Keeps the cold `!fits` branch to a single `OpFunctionCall` with zero nested CFG diamonds.
    pub(super) fn call_fallback_load_dwords(&mut self, va: u32, n: u32, ro: bool) -> Vec<u32> {
        let (fn_id, ret_ty) = if let Some(&entry) = self.fallback_load_fns.get(&(ro, n)) {
            entry
        } else {
            let (ret_ty, straddle_fn) = if n == 1 {
                (self.ty_u32, 0)
            } else {
                let (s_fn, s_ty_arr) = self.get_or_create_straddle_load_fn(ro, n);
                (s_ty_arr, s_fn)
            };
            let ty_fn = self.get_or_create_fn_type(ret_ty, &[self.ty_u64, self.ty_u64]);
            let fn_id = self.id();
            let p_pt = self.id();
            let p_va = self.id();
            let lbl_entry = self.id();

            let saved_ssa = self.suspend_ssa_for_helper();
            let saved_body = std::mem::take(&mut self.body);
            let saved_fvars = std::mem::take(&mut self.func_vars);
            let saved_pt = self.val_page_table_bda;
            self.val_page_table_bda = p_pt;

            self.body.push(inst(OP_LABEL, &[lbl_entry]));
            // Zero-branch exact cold fallback: AMD LLPC inlines all SPIR-V helper functions in
            // compute shaders, so calling `load_guest_dwords_mode` here would duplicate an inner
            // `if (fits)` diamond + fast-path loads at every cold `!fits` site. Instead, emit a
            // single-block 1-page (`n == 1`) or compact 2-page (`n >= 2`) helper call directly.
            let ret_val = if n == 1 {
                debug_assert!(!self.sparse_va, "legacy PT fallback helper must never run in sparse VA mode");
                let addr = self.translate_guest_va(p_va);
                self.load_psb_u32_mode(addr, ro && !self.sparse_va)
            } else {
                let lo = self.page_base(p_va);
                let r = self.id();
                self.body.push(inst(
                    OP_FUNCTION_CALL,
                    &[ret_ty, r, straddle_fn, self.val_page_table_bda, p_va, lo],
                ));
                r
            };
            self.body.push(inst(OP_RETURN_VALUE, &[ret_val]));

            let mut fn_insts = Vec::with_capacity(self.body.len() + 6);
            fn_insts.push(inst(OP_FUNCTION, &[ret_ty, fn_id, 0, ty_fn]));
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_va]));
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
            self.val_page_table_bda = saved_pt;
            self.resume_ssa_for_helper(saved_ssa);

            self.fallback_load_fns.insert((ro, n), (fn_id, ret_ty));
            (fn_id, ret_ty)
        };
        let res = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[ret_ty, res, fn_id, self.val_page_table_bda, va],
        ));
        if n == 1 {
            vec![res]
        } else {
            let mut out = Vec::with_capacity(n as usize);
            for k in 0..n {
                let e = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, res, k]));
                out.push(e);
            }
            out
        }
    }

    /// Lazily emit a module-level helper function for the cold page-straddling `n`-dword store
    /// path (non-diagnostic mode only): `fn(pt_bda, null_bda, sink_bda, va, lo, v0..vn-1) -> void`.
    fn get_or_create_straddle_store_fn(&mut self, n: u32) -> u32 {
        if let Some(&fn_id) = self.straddle_store_fns.get(&n) {
            return fn_id;
        }
        let mut params = vec![self.ty_u64, self.ty_u64, self.ty_u64, self.ty_u64, self.ty_u64];
        for _ in 0..n {
            params.push(self.ty_u32);
        }
        let ty_fn = self.get_or_create_fn_type(self.ty_void, &params);
        let fn_id = self.id();
        let p_pt = self.id();
        let p_null = self.id();
        let p_sink = self.id();
        let p_va = self.id();
        let p_lo = self.id();
        let p_vals: Vec<u32> = (0..n).map(|_| self.id()).collect();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        let saved_null = self.val_null_page_bda;
        let saved_sink = self.val_sink_page_bda;
        self.val_page_table_bda = p_pt;
        self.val_null_page_bda = p_null;
        self.val_sink_page_bda = p_sink;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let lo = p_lo;
        let c_last = self.const_u64(4 * (n as u64 - 1));
        let last = self.op2(OP_I_ADD, self.ty_u64, p_va, c_last);
        let hi = self.store_page_base(last);
        let lo32 = self.u64_lo(p_va);
        let off32 = self.u32_and_const(lo32, 0xFFFF);
        if n == 2 {
            // Exact for both straddling and non-straddling stores with zero compares/selects.
            let in_page0 = self.zext64(off32);
            let host0 = self.op2(OP_I_ADD, self.ty_u64, lo, in_page0);
            self.store_psb_u32(host0, p_vals[0]);
            let c4 = self.const_u32(4);
            let off1 = self.op2(OP_I_ADD, self.ty_u32, off32, c4);
            let in_page1_32 = self.u32_and_const(off1, 0xFFFF);
            let in_page1 = self.zext64(in_page1_32);
            let host1 = self.op2(OP_I_ADD, self.ty_u64, hi, in_page1);
            self.store_psb_u32(host1, p_vals[1]);
        } else {
            // Loop-free straight-line straddle store for `n >= 3` (avoids inlining loops/allocas).
            let c_page = self.const_u32(0x1_0000);
            for (k, &val) in p_vals.iter().enumerate() {
                let k = k as u32;
                let host = if k == 0 {
                    let in_page = self.zext64(off32);
                    self.op2(OP_I_ADD, self.ty_u64, lo, in_page)
                } else if k == n - 1 {
                    // `hi = store_page_base(va + 4*(n-1))` is always the exact page of the last dword.
                    let c_k = self.const_u32(4 * k);
                    let off_k = self.op2(OP_I_ADD, self.ty_u32, off32, c_k);
                    let in_page32 = self.u32_and_const(off_k, 0xFFFF);
                    let in_page = self.zext64(in_page32);
                    self.op2(OP_I_ADD, self.ty_u64, hi, in_page)
                } else {
                    let c_k = self.const_u32(4 * k);
                    let off_k = self.op2(OP_I_ADD, self.ty_u32, off32, c_k);
                    let in_lo = self.op2(OP_U_LESS_THAN, self.ty_bool, off_k, c_page);
                    let page = self.select(self.ty_u64, in_lo, lo, hi);
                    let in_page32 = self.u32_and_const(off_k, 0xFFFF);
                    let in_page = self.zext64(in_page32);
                    self.op2(OP_I_ADD, self.ty_u64, page, in_page)
                };
                self.store_psb_u32(host, val);
            }
        }
        self.body.push(inst(OP_RETURN, &[]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 9 + n as usize);
        fn_insts.push(inst(
            OP_FUNCTION,
            &[self.ty_void, fn_id, 0, ty_fn],
        ));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_null]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_sink]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_va]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_lo]));
        for &pv in &p_vals {
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, pv]));
        }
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
        self.val_page_table_bda = saved_pt;
        self.val_null_page_bda = saved_null;
        self.val_sink_page_bda = saved_sink;
        self.resume_ssa_for_helper(saved_ssa);

        self.straddle_store_fns.insert(n, fn_id);
        fn_id
    }

    /// Load `n` consecutive dwords starting at `va`. With the 64 KiB page table (`!legacy_bda`),
    /// two lookups (the page of the first and of the last dword) give every dword's host
    /// address exactly: dword `k` is in the first page when `(va & 0xFFFF) + 4k < 0x10000`.
    /// The common case (no dword leaves the first page, uniform for scalar loads) runs one
    /// lookup and loads `uvec4`s from one host pointer; only the rare straddling case reads the
    /// second page's entry and loads per dword. Unmapped pages and addresses outside the alias
    /// space read the zero page, as [`Self::translate_guest_va`] does. `HAMLET_LEGACY_BDA=1` (or
    /// a single dword) keeps one lookup per dword.
    fn load_guest_dwords(&mut self, va: u32, n: u32) -> Vec<u32> {
        self.load_guest_dwords_mode(va, n, false)
    }

    /// Load `n` consecutive dwords directly from a contiguous host BDA `base` using 128-bit
    /// `uvec4` loads, 64-bit `uvec2` loads, and a scalar `u32` tail.
    pub(super) fn load_psb_dwords_direct_mode(&mut self, base: u32, n: u32, ro: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(n as usize);
        let mut k = 0;
        while k < n {
            let addr = if k == 0 {
                base
            } else {
                let c = self.const_u64(4 * k as u64);
                self.op2(OP_I_ADD, self.ty_u64, base, c)
            };
            if n - k >= 4 {
                let v = self.load_psb_v4u32_mode(addr, ro);
                for j in 0..4 {
                    let e = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, v, j]));
                    out.push(e);
                }
                k += 4;
            } else if n - k >= 2 {
                let v = self.load_psb_v2u32_mode(addr, ro);
                for j in 0..2 {
                    let e = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, v, j]));
                    out.push(e);
                }
                k += 2;
            } else {
                out.push(self.load_psb_u32_mode(addr, ro));
                k += 1;
            }
        }
        out
    }

    /// Lazily emit an inlineable (`FunctionControl = 0`) module helper for multi-dword guest
    /// loads (`n >= 2`, page-table fast path): `fn(pt_bda: u64, va: u64) -> [u32; n]`.
    /// Eliminates per-call `if (fits)` 3-label CFG diamonds from `main` while keeping intra-BB
    /// SSA forwarding unbroken across standalone `Smem`/`Mubuf`/`Global` multi-dword loads.
    fn get_or_create_guest_load_fn(&mut self, ro: bool, n: u32) -> (u32, u32) {
        if let Some(&entry) = self.guest_load_fns.get(&(ro, n)) {
            return entry;
        }
        let c_n = self.const_u32(n);
        let ty_arr = self.id();
        self.types_consts
            .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c_n]));
        let ty_fn = self.get_or_create_fn_type(ty_arr, &[self.ty_u64, self.ty_u64]);
        let fn_id = self.id();
        let p_pt = self.id();
        let p_va = self.id();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        self.val_page_table_bda = p_pt;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let lo = self.page_base(p_va);
        let lo32 = self.u64_lo(p_va);
        let off32 = self.u32_and_const(lo32, 0xFFFF);
        let c_fit = self.const_u32(0x1_0000 - 4 * n);
        let fits = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, off32, c_fit);
        let off = self.zext64(off32);

        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let base = self.op2(OP_I_ADD, self.ty_u64, lo, off);
        let fast = self.load_psb_dwords_direct_mode(base, n, ro);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let slow = self.call_straddle_load(p_va, lo, n, ro);
        let pred_slow = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let mut vals = Vec::with_capacity(n as usize);
        for (fv, sv) in fast.into_iter().zip(slow) {
            let r = self.id();
            self.body
                .push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, pred_slow]));
            vals.push(r);
        }
        let arr = self.id();
        let mut ops = vec![ty_arr, arr];
        ops.extend_from_slice(&vals);
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &ops));
        self.body.push(inst(OP_RETURN_VALUE, &[arr]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 6);
        fn_insts.push(inst(OP_FUNCTION, &[ty_arr, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_va]));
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
        self.val_page_table_bda = saved_pt;
        self.resume_ssa_for_helper(saved_ssa);

        self.guest_load_fns.insert((ro, n), (fn_id, ty_arr));
        (fn_id, ty_arr)
    }

    fn call_guest_load_dwords(&mut self, va: u32, n: u32, ro: bool) -> Vec<u32> {
        let (fn_id, ty_arr) = self.get_or_create_guest_load_fn(ro, n);
        let res = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[ty_arr, res, fn_id, self.val_page_table_bda, va],
        ));
        let mut out = Vec::with_capacity(n as usize);
        for k in 0..n {
            let e = self.id();
            self.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, res, k]));
            out.push(e);
        }
        out
    }

    /// Load `count` consecutive 4-byte-aligned dwords starting at `aligned_va` without
    /// overrunning a `2 GiB` **Sparse VA Chunk** boundary when typed-buffer decoders synthesize
    /// multi-dword over-reads past a valid buffer ending at `k * 2 GiB`.
    ///
    /// When `sparse_va && count > 1`: keeps the fast contiguous `load_psb_dwords_direct_mode`
    /// path whenever `(lo32 & 0x7FFF_FFFF) <= 0x8000_0000 - 4 * count`, and on the cold chunk-tail
    /// branch translates each 4-byte-aligned dword individually via
    /// [`Self::translate_sparse_va_sized`]`(..., 4)` so valid leading dwords (e.g. at
    /// `0x7FFF_FFFC`) are preserved rather than zeroed while trailing over-read dwords stay
    /// strictly inside their own chunk (or clamp to the low guard band past `64 GiB`).
    pub(super) fn load_guest_dwords_chunk_safe(&mut self, aligned_va: u32, count: u32) -> Vec<u32> {
        debug_assert!((1..=16).contains(&count));
        if !self.sparse_va || count <= 1 {
            return self.load_guest_dwords(aligned_va, count);
        }
        let lo32 = self.u64_lo(aligned_va);
        let raw_off32 = self.u32_and_const(lo32, 0x7FFF_FFFF);
        let max_off = self.const_u32(0x8000_0000u32 - 4 * count);
        let fits = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, raw_off32, max_off);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        // `fits` guarantees `raw_off32 + 4 * count <= 0x8000_0000` inside the chunk (and OOB
        // `>= 64 GiB` clamps to `chunk_base[0] + 0` inside the 16 MiB unbound low guard band).
        let base = self.translate_sparse_va(aligned_va);
        let fast = self.load_psb_dwords_direct_mode(base, count, false);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let mut slow = Vec::with_capacity(count as usize);
        for k in 0..count {
            let va_k = if k == 0 {
                aligned_va
            } else {
                let c = self.const_u64(4 * k as u64);
                self.op2(OP_I_ADD, self.ty_u64, aligned_va, c)
            };
            let host_k = self.translate_sparse_va_sized(va_k, 4);
            slow.push(self.load_psb_u32(host_k));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let mut out = Vec::with_capacity(count as usize);
        for (fv, sv) in fast.into_iter().zip(slow) {
            let r = self.id();
            self.body
                .push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, lbl_slow]));
            out.push(r);
        }
        out
    }

    fn load_guest_dwords_mode(&mut self, va: u32, n: u32, ro: bool) -> Vec<u32> {
        debug_assert!((1..=16).contains(&n));
        if self.sparse_va {
            let base = self.translate_sparse_va_sized_mode(va, n * 4, ro);
            return self.load_psb_dwords_direct_mode(base, n, ro);
        }
        if n == 1 || !self.opts.use_page_table || crate::legacy_bda() {
            let mut vals = Vec::with_capacity(n as usize);
            for k in 0..n {
                let elem = if k == 0 {
                    va
                } else {
                    let c = self.const_u64(4 * k as u64);
                    self.op2(OP_I_ADD, self.ty_u64, va, c)
                };
                let host = self.translate_guest_va(elem);
                vals.push(self.load_psb_u32_mode(host, ro && !self.sparse_va));
            }
            return vals;
        }
        if self.fast_codegen {
            return self.call_guest_load_dwords(va, n, ro);
        }
        let (lo, off, fits) = if self.fast_codegen {
            let lo = self.page_base(va);
            let lo32 = self.u64_lo(va);
            let off32 = self.u32_and_const(lo32, 0xFFFF);
            let c_fit = self.const_u32(0x1_0000 - 4 * n);
            let fits = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, off32, c_fit);
            (lo, self.zext64(off32), fits)
        } else {
            let lo = self.page_base(va);
            let mask = self.const_u64(0xFFFF);
            let off = self.op2(OP_BITWISE_AND, self.ty_u64, va, mask);
            let c_fit = self.const_u64(0x1_0000 - 4 * n as u64);
            let fits = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, off, c_fit);
            (lo, off, fits)
        };
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        // Fast path: one contiguous span, `uvec4` loads plus single dwords for the tail.
        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let base = self.op2(OP_I_ADD, self.ty_u64, lo, off);
        let fast = self.load_psb_dwords_direct_mode(base, n, ro);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        // Straddling path: each dword from the page it is in (outlined under `fast_codegen`).
        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let slow = if self.fast_codegen {
            self.call_straddle_load(va, lo, n, ro)
        } else {
            let mask = self.const_u64(0xFFFF);
            let c_last = self.const_u64(4 * (n as u64 - 1));
            let last = self.op2(OP_I_ADD, self.ty_u64, va, c_last);
            let hi = self.page_base(last);
            let mut s = Vec::with_capacity(n as usize);
            let c_page = self.const_u64(0x1_0000);
            for k in 0..n {
                let (elem, off_k) = if k == 0 {
                    (va, off)
                } else {
                    let c = self.const_u64(4 * k as u64);
                    (self.op2(OP_I_ADD, self.ty_u64, va, c), self.op2(OP_I_ADD, self.ty_u64, off, c))
                };
                let in_lo = self.op2(OP_U_LESS_THAN, self.ty_bool, off_k, c_page);
                let page = self.select(self.ty_u64, in_lo, lo, hi);
                let in_page = self.op2(OP_BITWISE_AND, self.ty_u64, elem, mask);
                let host = self.op2(OP_I_ADD, self.ty_u64, page, in_page);
                s.push(self.load_psb_u32_mode(host, ro));
            }
            s
        };
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let mut vals = Vec::with_capacity(n as usize);
        for (f, sl) in fast.into_iter().zip(slow) {
            let r = self.id();
            self.body.push(inst(OP_PHI, &[self.ty_u32, r, f, lbl_fast, sl, lbl_slow]));
            vals.push(r);
        }
        vals
    }

    /// Store `vals` (`1..=16` dwords) to guest `va`, `va + 4`, ... with one `store_page_base`
    /// lookup (and `uvec4` stores for 4-dword chunks) when all dwords stay within one 64 KiB
    /// guest page, and a second `store_page_base` lookup for the tail page on the rare
    /// page-straddling path. Falls back to per-dword translation when `HAMLET_LEGACY_BDA=1`.
    pub(super) fn store_guest_dwords(&mut self, va: u32, vals: &[u32]) {
        let n = vals.len() as u32;
        if n == 0 {
            return;
        }
        if self.sparse_va {
            let base = self.translate_sparse_va_sized(va, n * 4);
            self.store_psb_dwords_direct(base, vals);
            return;
        }
        if n == 1 || !self.opts.use_page_table || crate::legacy_bda() {
            for (k, &val) in vals.iter().enumerate() {
                let elem = if k == 0 {
                    va
                } else {
                    let c = self.const_u64(4 * k as u64);
                    self.op2(OP_I_ADD, self.ty_u64, va, c)
                };
                let host = self.translate_guest_va_store(elem);
                self.store_psb_u32(host, val);
            }
            return;
        }
        let (lo, off, off32_opt, fits) = if self.fast_codegen {
            let lo = self.store_page_base(va);
            let lo32 = self.u64_lo(va);
            let off32 = self.u32_and_const(lo32, 0xFFFF);
            let c_fit = self.const_u32(0x1_0000 - 4 * n);
            let fits = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, off32, c_fit);
            (lo, self.zext64(off32), Some(off32), fits)
        } else {
            let lo = self.store_page_base(va);
            let mask = self.const_u64(0xFFFF);
            let off = self.op2(OP_BITWISE_AND, self.ty_u64, va, mask);
            let c_fit = self.const_u64(0x1_0000 - 4 * n as u64);
            let fits = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, off, c_fit);
            (lo, off, None, fits)
        };
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        // Fast path: one page, `uvec4` stores for 4-dword chunks + scalar tail.
        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let base = self.op2(OP_I_ADD, self.ty_u64, lo, off);
        self.store_psb_dwords_direct(base, vals);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        // Page-straddling slow path: outlined under `fast_codegen` when diagnostics are off and
        // `null`/`sink` entries are hoisted; otherwise inline.
        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        if self.fast_codegen && !self.emit_diag && self.val_null_page_bda != 0 && self.val_sink_page_bda != 0 {
            let fn_id = self.get_or_create_straddle_store_fn(n);
            let call_res = self.id();
            let mut ops = vec![
                self.ty_void,
                call_res,
                fn_id,
                self.val_page_table_bda,
                self.val_null_page_bda,
                self.val_sink_page_bda,
                va,
                lo,
            ];
            ops.extend_from_slice(vals);
            self.body.push(inst(OP_FUNCTION_CALL, &ops));
        } else if let Some(off32) = off32_opt {
            let c_last = self.const_u64(4 * (n as u64 - 1));
            let last = self.op2(OP_I_ADD, self.ty_u64, va, c_last);
            let hi = self.store_page_base(last);
            for (k, &val) in vals.iter().enumerate() {
                let k = k as u32;
                let host = if k == 0 {
                    let in_page = self.zext64(off32);
                    self.op2(OP_I_ADD, self.ty_u64, lo, in_page)
                } else {
                    let c_lim = self.const_u32(0x1_0000 - 4 * k);
                    let in_lo = self.op2(OP_U_LESS_THAN, self.ty_bool, off32, c_lim);
                    let page = self.select(self.ty_u64, in_lo, lo, hi);
                    let c_k = self.const_u32(4 * k);
                    let off_k = self.op2(OP_I_ADD, self.ty_u32, off32, c_k);
                    let in_page32 = self.u32_and_const(off_k, 0xFFFF);
                    let in_page = self.zext64(in_page32);
                    self.op2(OP_I_ADD, self.ty_u64, page, in_page)
                };
                self.store_psb_u32(host, val);
            }
        } else {
            let mask = self.const_u64(0xFFFF);
            let c_last = self.const_u64(4 * (n as u64 - 1));
            let last = self.op2(OP_I_ADD, self.ty_u64, va, c_last);
            let hi = self.store_page_base(last);
            let c_page = self.const_u64(0x1_0000);
            for (k, &val) in vals.iter().enumerate() {
                let (elem, off_k) = if k == 0 {
                    (va, off)
                } else {
                    let c = self.const_u64(4 * k as u64);
                    (self.op2(OP_I_ADD, self.ty_u64, va, c), self.op2(OP_I_ADD, self.ty_u64, off, c))
                };
                let in_lo = self.op2(OP_U_LESS_THAN, self.ty_bool, off_k, c_page);
                let page = self.select(self.ty_u64, in_lo, lo, hi);
                let in_page = self.op2(OP_BITWISE_AND, self.ty_u64, elem, mask);
                let host = self.op2(OP_I_ADD, self.ty_u64, page, in_page);
                self.store_psb_u32(host, val);
            }
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// Host base address of the 64 KiB page containing `guest_va` for a store (or atomic):
    /// a guest page below [`mem::STORE_GUARD_PAGES`], in the poison window (from
    /// [`mem::STORE_HIGH_GUARD_FIRST`]), outside the alias space, or mapped to the zero page
    /// resolves to the write sink (`table[GUEST_TABLE_PAGES]`) instead, so a store through a
    /// descriptor the frontend could not resolve (base 0) can neither reach the first aliased
    /// title region nor dirty the shared zero page. When the diagnostics buffer is bound, an
    /// active lane counts such stores at [`mem::DIAG_STRAY_STORE_COUNT`] (m6 p3a3).
    /// Store-guarded page lookup returning `(base_bda, avail_bytes_u32, off32)`.
    /// Stray / unmapped / guard-band pages resolve to `sink` with `run = 0` (`avail_bytes = 64K - off32`)
    /// so a stray multi-dword store can never overrun the 64 KiB write sink.
    pub(super) fn store_page_entry_with_run(&mut self, guest_va: u32) -> (u32, u32, u32) {
        let (base, raw_entry, stray, off32) = self.store_page_base_inner(guest_va);
        let raw_hi = self.u64_hi(raw_entry);
        let c26 = self.const_u32(26);
        let raw_run = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw_hi, c26);
        let c0 = self.const_u32(0);
        let run32 = self.select(self.ty_u32, stray, c0, raw_run);
        let c1 = self.const_u32(1);
        let pages = self.op2(OP_I_ADD, self.ty_u32, run32, c1);
        let c16 = self.const_u32(16);
        let span_bytes = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, pages, c16);
        let avail_bytes = self.op2(OP_I_SUB, self.ty_u32, span_bytes, off32);
        (base, avail_bytes, off32)
    }

    fn store_page_base(&mut self, guest_va: u32) -> u32 {
        self.store_page_base_inner(guest_va).0
    }

    fn store_page_base_inner(&mut self, guest_va: u32) -> (u32, u32, u32, u32) {
        debug_assert!(
            !self.sparse_va,
            "sparse VA must not emit legacy software store page-table lookups"
        );
        const PAGE_ENTRY_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_FFFC;
        let (mapped_idx, pt_off, off32) = if self.fast_codegen {
            // Exact 32-bit range check equivalent to:
            //   in_low  = STORE_GUARD_PAGES <= raw_idx < STORE_HIGH_GUARD_FIRST
            //   in_high = GUEST_HIGH_FIRST  <= raw_idx < GUEST_TABLE_PAGES
            const _: () = assert!(
                mem::STORE_GUARD_PAGES < mem::STORE_HIGH_GUARD_FIRST
                    && mem::STORE_HIGH_GUARD_FIRST < mem::GUEST_HIGH_FIRST
                    && mem::GUEST_HIGH_FIRST == 0x1_0000
                    && mem::GUEST_TABLE_PAGES & 0xFFFF == 0
                    && mem::GUEST_TABLE_PAGES > mem::GUEST_HIGH_FIRST
                    && mem::GUEST_TABLE_PAGES <= (1 << 29)
            );
            let lo32 = self.u64_lo(guest_va);
            let hi32 = self.u64_hi(guest_va);
            let c16 = self.const_u32(16);
            let lo_page = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lo32, c16);
            let c0 = self.const_u32(0);
            let hi_is_zero = self.op2(OP_I_EQUAL, self.ty_bool, hi32, c0);
            let c_guard = self.const_u32(mem::STORE_GUARD_PAGES);
            let c_low_span = self.const_u32(mem::STORE_HIGH_GUARD_FIRST - mem::STORE_GUARD_PAGES);
            let lo_adj = self.op2(OP_I_SUB, self.ty_u32, lo_page, c_guard);
            let lo_in_band = self.op2(OP_U_LESS_THAN, self.ty_bool, lo_adj, c_low_span);
            let in_low = self.op2(OP_LOGICAL_AND, self.ty_bool, hi_is_zero, lo_in_band);
            let c1 = self.const_u32(1);
            let c_hi_span = self.const_u32((mem::GUEST_TABLE_PAGES >> 16) - 1);
            let hi_adj = self.op2(OP_I_SUB, self.ty_u32, hi32, c1);
            let in_high = self.op2(OP_U_LESS_THAN, self.ty_bool, hi_adj, c_hi_span);
            let mapped_idx = self.op2(OP_LOGICAL_OR, self.ty_bool, in_low, in_high);
            let hi_page = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, hi32, c16);
            let raw_idx = self.op2(OP_BITWISE_OR, self.ty_u32, lo_page, hi_page);
            let page_idx = self.select(self.ty_u32, mapped_idx, raw_idx, c0);
            let c3 = self.const_u32(3);
            let pt_off32 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, page_idx, c3);
            let off32 = self.u32_and_const(lo32, 0xFFFF);
            (mapped_idx, self.zext64(pt_off32), off32)
        } else {
            let c16 = self.const_u64(16);
            let raw_idx = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, guest_va, c16);
            let guard = self.const_u64(mem::STORE_GUARD_PAGES as u64);
            let pages = self.const_u64(mem::STORE_HIGH_GUARD_FIRST as u64);
            let in_space = self.op2(OP_U_LESS_THAN, self.ty_bool, raw_idx, pages);
            let above_guard = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, raw_idx, guard);
            let in_low = self.op2(OP_LOGICAL_AND, self.ty_bool, in_space, above_guard);
            // The high window (virtual regions, m6 p3f) takes stores too.
            let high_first = self.const_u64(mem::GUEST_HIGH_FIRST as u64);
            let table_pages = self.const_u64(mem::GUEST_TABLE_PAGES as u64);
            let ge_high = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, raw_idx, high_first);
            let lt_end = self.op2(OP_U_LESS_THAN, self.ty_bool, raw_idx, table_pages);
            let in_high = self.op2(OP_LOGICAL_AND, self.ty_bool, ge_high, lt_end);
            let mapped_idx = self.op2(OP_LOGICAL_OR, self.ty_bool, in_low, in_high);
            let c0 = self.const_u64(0);
            let page_idx = self.select(self.ty_u64, mapped_idx, raw_idx, c0);
            let c3 = self.const_u64(3);
            let pt_off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, page_idx, c3);
            let lo32 = self.u64_lo(guest_va);
            let off32 = self.u32_and_const(lo32, 0xFFFF);
            (mapped_idx, pt_off, off32)
        };
        let entry_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_page_table_bda, pt_off);
        let raw_entry = self.load_psb_u64(entry_addr);
        let addr_mask = self.const_u64(PAGE_ENTRY_ADDR_MASK);
        let entry = self.op2(OP_BITWISE_AND, self.ty_u64, raw_entry, addr_mask);
        let null_entry = if self.val_null_page_bda != 0 {
            self.val_null_page_bda
        } else {
            let c_null = self.const_u64((mem::GUEST_TABLE_PAGES as u64 + 1) * 8);
            let null_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_page_table_bda, c_null);
            self.load_psb_u64(null_addr)
        };
        let sink = if self.val_sink_page_bda != 0 {
            self.val_sink_page_bda
        } else {
            let c_sink = self.const_u64(mem::GUEST_TABLE_PAGES as u64 * 8);
            let sink_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_page_table_bda, c_sink);
            self.load_psb_u64(sink_addr)
        };
        let is_null = self.op2(OP_I_EQUAL, self.ty_bool, entry, null_entry);
        let not_mapped = self.op1(OP_LOGICAL_NOT, self.ty_bool, mapped_idx);
        let stray = self.op2(OP_LOGICAL_OR, self.ty_bool, is_null, not_mapped);
        if self.emit_diag {
            let c1_64 = self.const_u64(1);
            let tag = self.op2(OP_BITWISE_AND, self.ty_u64, raw_entry, c1_64);
            let c0_64 = self.const_u64(0);
            let adopted = self.op2(OP_I_NOT_EQUAL, self.ty_bool, tag, c0_64);
            let c2_64 = self.const_u64(2);
            let cmd_tag = self.op2(OP_BITWISE_AND, self.ty_u64, raw_entry, c2_64);
            let cmdmem = self.op2(OP_I_NOT_EQUAL, self.ty_bool, cmd_tag, c0_64);
            self.report_stray_store(stray, guest_va, mem::DIAG_STRAY_STORE_COUNT);
            let not_stray = self.op1(OP_LOGICAL_NOT, self.ty_bool, stray);
            let adopted_hit = self.op2(OP_LOGICAL_AND, self.ty_bool, adopted, not_stray);
            self.report_stray_store(adopted_hit, guest_va, mem::DIAG_ADOPTED_STORE_COUNT);
            let cmdmem_hit = self.op2(OP_LOGICAL_AND, self.ty_bool, cmdmem, not_stray);
            self.report_stray_store(cmdmem_hit, guest_va, mem::DIAG_CMDMEM_STORE_COUNT);
        }
        let base = self.select(self.ty_u64, stray, sink, entry);
        (base, raw_entry, stray, off32)
    }

    /// [`Self::translate_guest_va`] for a store (or atomic), using [`Self::store_page_base`]
    /// (or [`Self::translate_sparse_va`] when hardware sparse VA is active).
    fn translate_guest_va_store(&mut self, guest_va: u32) -> u32 {
        if !self.opts.use_page_table {
            return guest_va;
        }
        if self.sparse_va {
            return self.translate_sparse_va(guest_va);
        }
        let base = self.store_page_base(guest_va);
        let in_page = if self.fast_codegen {
            let lo32 = self.u64_lo(guest_va);
            let in_page32 = self.u32_and_const(lo32, 0xFFFF);
            self.zext64(in_page32)
        } else {
            let mask = self.const_u64(0xFFFF);
            self.op2(OP_BITWISE_AND, self.ty_u64, guest_va, mask)
        };
        self.op2(OP_I_ADD, self.ty_u64, base, in_page)
    }

    /// After the CFG loop: an invocation that stopped on the iteration guard (not on
    /// `s_endpgm`) counts itself at [`mem::DIAG_CFG_GUARD_COUNT`] and the first one stores its
    /// shader id and the block it was in, when the diagnostics buffer is bound.
    fn report_cfg_guard(&mut self, var_iter_guard: u32, max_iters: u32) {
        if !self.emit_diag {
            return;
        }
        let it = self.load_var_u32(var_iter_guard);
        let c_max = self.const_u32(max_iters);
        let hit = self.op2(OP_U_GREATER_THAN, self.ty_bool, it, c_max);
        let c0_64 = self.const_u64(0);
        let has_diag = self.op2(OP_I_NOT_EQUAL, self.ty_bool, self.val_diag_bda, c0_64);
        let trig = self.op2(OP_LOGICAL_AND, self.ty_bool, hit, has_diag);
        let lbl_hit = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[trig, lbl_hit, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_hit]));
        let c_cnt = self.const_u64(mem::DIAG_CFG_GUARD_COUNT);
        let cnt_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_cnt);
        let p_cnt = self.psb_u32_ptr(cnt_addr);
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let c1 = self.const_u32(1);
        let prev = self.id();
        self.body.push(inst(OP_ATOMIC_I_ADD, &[self.ty_u32, prev, p_cnt, c_dev, c_sem, c1]));
        let c0 = self.const_u32(0);
        let first = self.op2(OP_I_EQUAL, self.ty_bool, prev, c0);
        let lbl_first = self.id();
        let lbl_after = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_after, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[first, lbl_first, lbl_after]));
        self.body.push(inst(OP_LABEL, &[lbl_first]));
        let block = self.load_var_u32(self.var_pc_block);
        for (off, val) in [(mem::DIAG_CFG_GUARD_SHADER, self.val_shader_id), (mem::DIAG_CFG_GUARD_BLOCK, block)] {
            let c_off = self.const_u64(off);
            let addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_off);
            self.store_psb_u32(addr, val);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_after]));
        self.body.push(inst(OP_LABEL, &[lbl_after]));
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// `--verify-fp` NaN/Inf watchdog check emitted after FP ops when `opts.verify_fp == true`.
    fn emit_fp_verify(&mut self, val_f32: u32, pc_bytes: u32) {
        if !self.opts.verify_fp {
            return;
        }
        let active = self.emit_lane_active();
        let is_nan = self.id();
        self.body
            .push(inst(OP_IS_NAN, &[self.ty_bool, is_nan, val_f32]));
        let is_inf = self.id();
        self.body
            .push(inst(OP_IS_INF, &[self.ty_bool, is_inf, val_f32]));
        let bad = self.id();
        self.body
            .push(inst(OP_LOGICAL_OR, &[self.ty_bool, bad, is_nan, is_inf]));
        let c0_64 = self.const_u64(0);
        let has_diag = self.id();
        self.body.push(inst(
            OP_I_NOT_EQUAL,
            &[self.ty_bool, has_diag, self.val_diag_bda, c0_64],
        ));
        let trig0 = self.id();
        self.body
            .push(inst(OP_LOGICAL_AND, &[self.ty_bool, trig0, active, bad]));
        let trig = self.id();
        self.body
            .push(inst(OP_LOGICAL_AND, &[self.ty_bool, trig, trig0, has_diag]));

        let lbl_hit = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[trig, lbl_hit, lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_hit]));
        // Atomic increment error_count at diag_bda + 0
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u32_struct, p_struct, self.val_diag_bda],
        ));
        let c0 = self.const_u32(0);
        let p_cnt = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u32, p_cnt, p_struct, c0],
        ));
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let c1 = self.const_u32(1);
        let prev = self.id();
        self.body.push(inst(
            OP_ATOMIC_I_ADD,
            &[self.ty_u32, prev, p_cnt, c_dev, c_sem, c1],
        ));

        let is_first = self.id();
        self.body
            .push(inst(OP_I_EQUAL, &[self.ty_bool, is_first, prev, c0]));
        let lbl_first = self.id();
        let lbl_after_first = self.id();
        self.body
            .push(inst(OP_SELECTION_MERGE, &[lbl_after_first, 0]));
        self.body.push(inst(
            OP_BRANCH_CONDITIONAL,
            &[is_first, lbl_first, lbl_after_first],
        ));

        self.body.push(inst(OP_LABEL, &[lbl_first]));
        let c2 = self.const_u32(2);
        let kind = self.id();
        self.body
            .push(inst(OP_SELECT, &[self.ty_u32, kind, is_nan, c1, c2]));
        let bits = self.bitcast_u32(val_f32);
        let c_pc = self.const_u32(pc_bytes);
        let fields = [
            (4u64, kind),
            (8u64, self.val_shader_id),
            (12u64, c_pc),
            (16u64, self.val_lane_id),
            (20u64, self.val_wg_x),
            (24u64, bits),
        ];
        for (off, val) in fields {
            let c_off = self.const_u64(off);
            let addr = self.id();
            self.body.push(inst(
                OP_I_ADD,
                &[self.ty_u64, addr, self.val_diag_bda, c_off],
            ));
            self.store_psb_u32(addr, val);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_after_first]));

        self.body.push(inst(OP_LABEL, &[lbl_after_first]));
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// `(first SGPR, dwords)` that an unconditional scalar instruction with compile-time
    /// constant inputs leaves in SGPRs, evaluated before the instruction is emitted. Covers
    /// the forms compilers build immediate descriptors from: `s_movk_i32`, `s_mov_b32`,
    /// `s_mov_b64` and the bit-field masks `s_bfm_b32` / `s_bfm_b64`.
    fn const_scalar_move(&self, inst_ref: &Inst) -> Option<(u8, Vec<u32>)> {
        eval_const_scalar_move(|s| self.sgpr_consts.get(&s).copied(), inst_ref)
    }

    /// The `N` SGPRs starting at `first`, when all of them hold compile-time constants.
    fn const_sgpr_words<const N: usize>(&self, first: u8) -> Option<[u32; N]> {
        let mut words = [0u32; N];
        for (k, w) in words.iter_mut().enumerate() {
            *w = *self.sgpr_consts.get(&first.checked_add(k as u8)?)?;
        }
        Some(words)
    }

    /// Emit one instruction and keep the SGPR constant tracking current.
    fn emit_inst(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        block_fallthrough: Option<u32>,
        block_branch_target: Option<u32>,
        is_multi_block: bool,
    ) -> Result<(), EmitError> {
        let const_move = self.const_scalar_move(inst_ref);
        self.probe_before(pc_bytes, inst_ref); // @probe
        self.emit_inst_untracked(
            pc_bytes,
            inst_ref,
            block_fallthrough,
            block_branch_target,
            is_multi_block,
        )?;
        self.probe_after(pc_bytes, inst_ref); // @probe
        if let Some((first, words)) = const_move {
            for (k, w) in words.into_iter().enumerate() {
                if let Some(s) = first.checked_add(k as u8) {
                    if s < 106 {
                        self.sgpr_consts.insert(s, w);
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_inst_untracked(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        block_fallthrough: Option<u32>,
        block_branch_target: Option<u32>,
        is_multi_block: bool,
    ) -> Result<(), EmitError> {
        const SENTINEL_DONE: u32 = 0xFFFF_FFFF;
        if !self.is_lowerable(inst_ref) {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        if self.emit_inst_m6(pc_bytes, inst_ref)? {
            return Ok(());
        }
        if self.emit_inst_ext(pc_bytes, inst_ref)? {
            return Ok(());
        }
        match *inst_ref {
            // Forms only m6 lowers (it returned Ok(false) for this variant).
            Inst::Vop3OpSel { .. }
            | Inst::MubufAtomic { .. }
            | Inst::SetregImm32 { .. }
            | Inst::Vop3Interp { .. } => return Err(unimplemented(pc_bytes, inst_ref)),
            Inst::SoppHint { op: hamlet_rdna::SoppHintOp::SendMsg, simm16 } if self.stage == ShaderStage::Mesh => {
                self.emit_mesh_sendmsg(pc_bytes, inst_ref, simm16)?;
            }
            Inst::Nop | Inst::WaitCnt(_) | Inst::SoppHint { .. } | Inst::Vop3Nop { .. } => {}
            Inst::EndPgm | Inst::CodeEnd => {
                if is_multi_block {
                    let c_done = self.const_u32(SENTINEL_DONE);
                    self.store_var(self.var_pc_block, c_done);
                }
            }
            Inst::Barrier if self.stage == ShaderStage::Mesh => {
                // Ends its block (IR); when `mesh_linear_phases` is false the phase loop runs
                // the barrier (see `emit/mesh.rs`), otherwise `structured.rs` emits uniform
                // `OpControlBarrier` between phases.
                if !self.mesh_linear_phases {
                    let c1 = self.const_u32(1);
                    self.store_var(self.mesh.at_barrier, c1);
                }
            }
            Inst::Barrier => {
                let c_wg = self.const_u32(SCOPE_WORKGROUP);
                let c_sem = self.const_u32(SEM_ACQUIRE_RELEASE_BARRIER);
                self.body
                    .push(inst(OP_CONTROL_BARRIER, &[c_wg, c_wg, c_sem]));
            }
            Inst::Branch { cond, .. } => {
                if !is_multi_block {
                    return Ok(());
                }
                let target_id = block_branch_target.unwrap_or(SENTINEL_DONE);
                let fall_id = block_fallthrough.unwrap_or(SENTINEL_DONE);
                let c_target = self.const_u32(target_id);
                let c_fall = self.const_u32(fall_id);
                let next_pc = if matches!(cond, BranchCond::Always) {
                    c_target
                } else {
                    let p = self.eval_branch_cond(cond);
                    self.select(self.ty_u32, p, c_target, c_fall)
                };
                self.store_var(self.var_pc_block, next_pc);
            }
            Inst::SopkMovI32 { sdst, simm16 } => {
                let c = self.const_u32(simm16 as i32 as u32);
                self.write_sdst_u32(sdst, c);
            }
            Inst::Sop1 { op, sdst, src0 } => match op {
                ScalarAlu1Op::MovB32 => {
                    let v = self.read_operand_u32(src0);
                    self.write_sdst_u32(sdst, v);
                }
                ScalarAlu1Op::MovB64 => {
                    if self.split_u32_masks() && !self.wave32 {
                        let (lo, hi) = self.read_scalar64_pair(src0);
                        self.write_scalar64_pair(sdst, lo, hi);
                    } else {
                        let v = self.read_operand_u64(src0);
                        self.write_sdst_u64(sdst, v);
                    }
                }
                ScalarAlu1Op::NotB64 => {
                    if self.split_u32_masks() && !self.wave32 {
                        let (lo, hi) = self.read_scalar64_pair(src0);
                        let rlo = self.op1(OP_NOT, self.ty_u32, lo);
                        let rhi = self.op1(OP_NOT, self.ty_u32, hi);
                        self.write_scalar64_pair(sdst, rlo, rhi);
                        self.set_scc_nonzero_pair(rlo, rhi);
                    } else {
                        let v = self.read_operand_u64(src0);
                        let r = self.id();
                        self.body.push(inst(OP_NOT, &[self.ty_u64, r, v]));
                        self.write_sdst_u64(sdst, r);
                        self.set_scc_nonzero_u64(r);
                    }
                }
                ScalarAlu1Op::Bcnt1I32B64 => {
                    let (lo, hi) = if self.split_u32_masks() && !self.wave32 {
                        self.read_scalar64_pair(src0)
                    } else {
                        let v = self.read_operand_u64(src0);
                        (self.u64_lo(v), self.u64_hi(v))
                    };
                    let c_lo = self.id();
                    self.body.push(inst(OP_BIT_COUNT, &[self.ty_u32, c_lo, lo]));
                    let c_hi = self.id();
                    self.body.push(inst(OP_BIT_COUNT, &[self.ty_u32, c_hi, hi]));
                    let sum = self.id();
                    self.body
                        .push(inst(OP_I_ADD, &[self.ty_u32, sum, c_lo, c_hi]));
                    self.write_sdst_u32(sdst, sum);
                    if !self.skip_dead_scc {
                        let c0 = self.const_u32(0);
                        let nz = self.id();
                        self.body
                            .push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, nz, sum, c0]));
                        self.set_scc_from_bool(nz);
                    }
                }
                ScalarAlu1Op::AndSaveExecB64 => {
                    if self.split_u32_masks() && !self.wave32 {
                        let (old_lo, old_hi) = self.load_exec_pair();
                        let (m_lo, m_hi) = self.read_scalar64_pair(src0);
                        self.write_scalar64_pair(sdst, old_lo, old_hi);
                        let new_lo = self.op2(OP_BITWISE_AND, self.ty_u32, old_lo, m_lo);
                        let new_hi = self.op2(OP_BITWISE_AND, self.ty_u32, old_hi, m_hi);
                        self.set_exec_pair(new_lo, new_hi);
                        self.set_scc_nonzero_pair(new_lo, new_hi);
                    } else {
                        let old_exec = self.load_exec_effective();
                        let mask = self.read_operand_u64(src0);
                        self.write_sdst_u64(sdst, old_exec);
                        let new_exec = self.id();
                        self.body.push(inst(
                            OP_BITWISE_AND,
                            &[self.ty_u64, new_exec, old_exec, mask],
                        ));
                        let new_exec = self.mask_exec_for_wave(new_exec);
                        self.set_exec(new_exec);
                        self.set_scc_nonzero_u64(new_exec);
                    }
                }
                ScalarAlu1Op::OrSaveExecB64 => {
                    if self.split_u32_masks() && !self.wave32 {
                        let (old_lo, old_hi) = self.load_exec_pair();
                        let (m_lo, m_hi) = self.read_scalar64_pair(src0);
                        self.write_scalar64_pair(sdst, old_lo, old_hi);
                        let new_lo = self.op2(OP_BITWISE_OR, self.ty_u32, old_lo, m_lo);
                        let new_hi = self.op2(OP_BITWISE_OR, self.ty_u32, old_hi, m_hi);
                        self.set_exec_pair(new_lo, new_hi);
                        self.set_scc_nonzero_pair(new_lo, new_hi);
                    } else {
                        let old_exec = self.load_exec_effective();
                        let mask = self.read_operand_u64(src0);
                        self.write_sdst_u64(sdst, old_exec);
                        let new_exec = self.id();
                        self.body.push(inst(
                            OP_BITWISE_OR,
                            &[self.ty_u64, new_exec, old_exec, mask],
                        ));
                        let new_exec = self.mask_exec_for_wave(new_exec);
                        self.set_exec(new_exec);
                        self.set_scc_nonzero_u64(new_exec);
                    }
                }
                _ => self.emit_sop1_ext(pc_bytes, op, sdst, src0)?,
            },
            Inst::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } => match op {
                ScalarAlu2Op::AndB64 | ScalarAlu2Op::OrB64 | ScalarAlu2Op::XorB64 => {
                    let spv_op = match op {
                        ScalarAlu2Op::AndB64 => OP_BITWISE_AND,
                        ScalarAlu2Op::OrB64 => OP_BITWISE_OR,
                        ScalarAlu2Op::XorB64 => OP_BITWISE_XOR,
                        _ => unreachable!(),
                    };
                    if self.split_u32_masks() && !self.wave32 {
                        let (a_lo, a_hi) = self.read_scalar64_pair(src0);
                        let (b_lo, b_hi) = self.read_scalar64_pair(src1);
                        let r_lo = self.op2(spv_op, self.ty_u32, a_lo, b_lo);
                        let r_hi = self.op2(spv_op, self.ty_u32, a_hi, b_hi);
                        self.write_scalar64_pair(sdst, r_lo, r_hi);
                        self.set_scc_nonzero_pair(r_lo, r_hi);
                    } else {
                        let a = self.read_operand_u64(src0);
                        let b = self.read_operand_u64(src1);
                        let r = self.id();
                        self.body.push(inst(spv_op, &[self.ty_u64, r, a, b]));
                        self.write_sdst_u64(sdst, r);
                        self.set_scc_nonzero_u64(r);
                    }
                }
                ScalarAlu2Op::CselectB64 => {
                    if self.split_u32_masks() && !self.wave32 {
                        let (a_lo, a_hi) = self.read_scalar64_pair(src0);
                        let (b_lo, b_hi) = self.read_scalar64_pair(src1);
                        let p = self.scc_is_set();
                        let r_lo = self.select(self.ty_u32, p, a_lo, b_lo);
                        let r_hi = self.select(self.ty_u32, p, a_hi, b_hi);
                        self.write_scalar64_pair(sdst, r_lo, r_hi);
                    } else {
                        let a = self.read_operand_u64(src0);
                        let b = self.read_operand_u64(src1);
                        let p = self.scc_is_set();
                        let r = self.id();
                        self.body.push(inst(OP_SELECT, &[self.ty_u64, r, p, a, b]));
                        self.write_sdst_u64(sdst, r);
                    }
                }
                ScalarAlu2Op::CselectB32 => {
                    let a = self.read_operand_u32(src0);
                    let b = self.read_operand_u32(src1);
                    let p = self.scc_is_set();
                    let r = self.id();
                    self.body.push(inst(OP_SELECT, &[self.ty_u32, r, p, a, b]));
                    self.write_sdst_u32(sdst, r);
                }
                ScalarAlu2Op::SubbU32
                | ScalarAlu2Op::MinI32
                | ScalarAlu2Op::MinU32
                | ScalarAlu2Op::MaxI32
                | ScalarAlu2Op::MaxU32
                | ScalarAlu2Op::Andn2B32
                | ScalarAlu2Op::Andn2B64
                | ScalarAlu2Op::Orn2B32
                | ScalarAlu2Op::Orn2B64
                | ScalarAlu2Op::NandB64
                | ScalarAlu2Op::NorB64
                | ScalarAlu2Op::XnorB64
                | ScalarAlu2Op::LshlB64
                | ScalarAlu2Op::LshrB64
                | ScalarAlu2Op::AshrI64
                | ScalarAlu2Op::BfeU32
                | ScalarAlu2Op::BfeI32
                | ScalarAlu2Op::BfmB32
                | ScalarAlu2Op::MulHiU32
                | ScalarAlu2Op::MulHiI32 => self.emit_sop2_ext(op, sdst, src0, src1),
                _ => {
                    let a = self.read_operand_u32(src0);
                    let b = self.read_operand_u32(src1);
                    let (r, scc_bool): (u32, Option<u32>) = match op {
                        ScalarAlu2Op::AddU32 => {
                            let r = self.id();
                            self.body.push(inst(OP_I_ADD, &[self.ty_u32, r, a, b]));
                            let carry = if self.skip_dead_scc {
                                None
                            } else {
                                // Unsigned carry-out: (a + b) < a
                                let carry = self.id();
                                self.body
                                    .push(inst(OP_U_LESS_THAN, &[self.ty_bool, carry, r, a]));
                                Some(carry)
                            };
                            (r, carry)
                        }
                        ScalarAlu2Op::AddcU32 => {
                            let scc = self.scc_as_u32();
                            let t = self.id();
                            self.body.push(inst(OP_I_ADD, &[self.ty_u32, t, a, b]));
                            let r = self.id();
                            self.body.push(inst(OP_I_ADD, &[self.ty_u32, r, t, scc]));
                            let carry = if self.skip_dead_scc {
                                None
                            } else {
                                let c1 = self.id();
                                self.body
                                    .push(inst(OP_U_LESS_THAN, &[self.ty_bool, c1, t, a]));
                                let c2 = self.id();
                                self.body
                                    .push(inst(OP_U_LESS_THAN, &[self.ty_bool, c2, r, t]));
                                let carry = self.id();
                                self.body
                                    .push(inst(OP_LOGICAL_OR, &[self.ty_bool, carry, c1, c2]));
                                Some(carry)
                            };
                            (r, carry)
                        }
                        ScalarAlu2Op::SubU32 => {
                            let r = self.id();
                            self.body.push(inst(OP_I_SUB, &[self.ty_u32, r, a, b]));
                            let borrow = if self.skip_dead_scc {
                                None
                            } else {
                                // Unsigned borrow: b > a
                                let borrow = self.id();
                                self.body
                                    .push(inst(OP_U_GREATER_THAN, &[self.ty_bool, borrow, b, a]));
                                Some(borrow)
                            };
                            (r, borrow)
                        }
                        ScalarAlu2Op::AddI32 => {
                            let r = self.id();
                            self.body.push(inst(OP_I_ADD, &[self.ty_u32, r, a, b]));
                            let cond = if self.skip_dead_scc {
                                None
                            } else {
                                // Signed overflow: ((a ^ r) & (b ^ r)) >> 31 != 0
                                let xa = self.id();
                                self.body
                                    .push(inst(OP_BITWISE_XOR, &[self.ty_u32, xa, a, r]));
                                let xb = self.id();
                                self.body
                                    .push(inst(OP_BITWISE_XOR, &[self.ty_u32, xb, b, r]));
                                let ov = self.id();
                                self.body
                                    .push(inst(OP_BITWISE_AND, &[self.ty_u32, ov, xa, xb]));
                                let c31 = self.const_u32(31);
                                let bit = self.id();
                                self.body
                                    .push(inst(OP_SHIFT_RIGHT_LOGICAL, &[self.ty_u32, bit, ov, c31]));
                                let c0 = self.const_u32(0);
                                let cond = self.id();
                                self.body
                                    .push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, cond, bit, c0]));
                                Some(cond)
                            };
                            (r, cond)
                        }
                        ScalarAlu2Op::SubI32 => {
                            let r = self.id();
                            self.body.push(inst(OP_I_SUB, &[self.ty_u32, r, a, b]));
                            let cond = if self.skip_dead_scc {
                                None
                            } else {
                                // Signed overflow: ((a ^ b) & (a ^ r)) >> 31 != 0
                                let xab = self.id();
                                self.body
                                    .push(inst(OP_BITWISE_XOR, &[self.ty_u32, xab, a, b]));
                                let xar = self.id();
                                self.body
                                    .push(inst(OP_BITWISE_XOR, &[self.ty_u32, xar, a, r]));
                                let ov = self.id();
                                self.body
                                    .push(inst(OP_BITWISE_AND, &[self.ty_u32, ov, xab, xar]));
                                let c31 = self.const_u32(31);
                                let bit = self.id();
                                self.body
                                    .push(inst(OP_SHIFT_RIGHT_LOGICAL, &[self.ty_u32, bit, ov, c31]));
                                let c0 = self.const_u32(0);
                                let cond = self.id();
                                self.body
                                    .push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, cond, bit, c0]));
                                Some(cond)
                            };
                            (r, cond)
                        }
                        ScalarAlu2Op::MulI32 => {
                            // Hardware s_mul_i32 does NOT modify SCC!
                            let r = self.id();
                            self.body.push(inst(OP_I_MUL, &[self.ty_u32, r, a, b]));
                            (r, None)
                        }
                        ScalarAlu2Op::AndB32 => {
                            let r = self.id();
                            self.body
                                .push(inst(OP_BITWISE_AND, &[self.ty_u32, r, a, b]));
                            let nz = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                            (r, nz)
                        }
                        ScalarAlu2Op::OrB32 => {
                            let r = self.id();
                            self.body.push(inst(OP_BITWISE_OR, &[self.ty_u32, r, a, b]));
                            let nz = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                            (r, nz)
                        }
                        ScalarAlu2Op::XorB32 => {
                            let r = self.id();
                            self.body
                                .push(inst(OP_BITWISE_XOR, &[self.ty_u32, r, a, b]));
                            let nz = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                            (r, nz)
                        }
                        ScalarAlu2Op::LshlB32 => {
                            let c31 = self.const_u32(31);
                            let sh = self.id();
                            self.body
                                .push(inst(OP_BITWISE_AND, &[self.ty_u32, sh, b, c31]));
                            let r = self.id();
                            self.body
                                .push(inst(OP_SHIFT_LEFT_LOGICAL, &[self.ty_u32, r, a, sh]));
                            let nz = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                            (r, nz)
                        }
                        ScalarAlu2Op::LshrB32 => {
                            let c31 = self.const_u32(31);
                            let sh = self.id();
                            self.body
                                .push(inst(OP_BITWISE_AND, &[self.ty_u32, sh, b, c31]));
                            let r = self.id();
                            self.body
                                .push(inst(OP_SHIFT_RIGHT_LOGICAL, &[self.ty_u32, r, a, sh]));
                            let nz = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                            (r, nz)
                        }
                        ScalarAlu2Op::AshrI32 => {
                            let c31 = self.const_u32(31);
                            let sh = self.id();
                            self.body
                                .push(inst(OP_BITWISE_AND, &[self.ty_u32, sh, b, c31]));
                            let r = self.id();
                            self.body
                                .push(inst(OP_SHIFT_RIGHT_ARITHMETIC, &[self.ty_u32, r, a, sh]));
                            let nz = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                            (r, nz)
                        }
                        _ => unreachable!(),
                    };
                    self.write_sdst_u32(sdst, r);
                    if let Some(scc_cond) = scc_bool {
                        self.set_scc_from_bool(scc_cond);
                    }
                }
            },
            Inst::Sopc {
                cmp,
                signed,
                src0,
                src1,
            } => {
                if !self.skip_dead_scc {
                    let a = self.read_operand_u32(src0);
                    let b = self.read_operand_u32(src1);
                    let spv_op = cmp_int_opcode(cmp, signed);
                    let cond = self.id();
                    self.body.push(inst(spv_op, &[self.ty_bool, cond, a, b]));
                    self.set_scc_from_bool(cond);
                }
            }
            Inst::Vop1 { op, vdst, src0 } => match op {
                VectorAlu1Op::Nop => {}
                VectorAlu1Op::ReadFirstLaneB32 => {
                    let val = self.read_operand_u32(src0);
                    let c_sg = self.const_u32(SCOPE_SUBGROUP);
                    let res = if self.fast_codegen
                        && !self.single_lane
                        && !self.in_lifted_callback
                        && self.exec_always_active
                    {
                        // EXEC is guaranteed unmodified from its initial launch mask, so the
                        // lowest active invocation matches `OpGroupNonUniformBroadcastFirst`
                        // (lowers to a single `v_readfirstlane_b32` with an SGPR result).
                        let r = self.id();
                        self.body.push(inst(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            &[self.ty_u32, r, c_sg, val],
                        ));
                        r
                    } else {
                        // Exact lowest active lane in EXEC via FindILsb, guarding EXEC == 0 -> lane 0
                        let lo = self.load_exec_u32();
                        let c0 = self.const_u32(0);
                        let lo_nz = self.id();
                        self.body
                            .push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, lo_nz, lo, c0]));
                        let lsb_lo = self.id();
                        self.body.push(inst(
                            OP_EXT_INST,
                            &[self.ty_u32, lsb_lo, self.glsl_ext, GLSL_FIND_ILSB, lo],
                        ));
                        let first_lane = if self.wave32 {
                            let sel = self.id();
                            self.body.push(inst(
                                OP_SELECT,
                                &[self.ty_u32, sel, lo_nz, lsb_lo, c0],
                            ));
                            sel
                        } else {
                            let hi = if self.split_u32_masks() {
                                self.load_var_u32(self.var_exec_hi)
                            } else {
                                let exec = self.load_exec_u64();
                                self.u64_hi(exec)
                            };
                            let c32 = self.const_u32(32);
                            let hi_nz = self.id();
                            self.body
                                .push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, hi_nz, hi, c0]));
                            let lsb_hi = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_u32, lsb_hi, self.glsl_ext, GLSL_FIND_ILSB, hi],
                            ));
                            let hi_lane_raw = self.id();
                            self.body
                                .push(inst(OP_I_ADD, &[self.ty_u32, hi_lane_raw, lsb_hi, c32]));
                            let hi_lane = self.id();
                            self.body.push(inst(
                                OP_SELECT,
                                &[self.ty_u32, hi_lane, hi_nz, hi_lane_raw, c0],
                            ));
                            let sel = self.id();
                            self.body.push(inst(
                                OP_SELECT,
                                &[self.ty_u32, sel, lo_nz, lsb_lo, hi_lane],
                            ));
                            sel
                        };
                        // `first_lane` is computed purely from wave-uniform `EXEC` outside lifted
                        // RT callbacks, so `OpGroupNonUniformBroadcast` preserves subgroup
                        // uniformity (lowering to `v_readlane_b32 sDst, vVal, sFirstLane`).
                        let op_bc = if self.fast_codegen
                            && !self.single_lane
                            && !self.in_lifted_callback
                        {
                            OP_GROUP_NON_UNIFORM_BROADCAST
                        } else {
                            OP_GROUP_NON_UNIFORM_SHUFFLE
                        };
                        let r = self.id();
                        self.body.push(inst(
                            op_bc,
                            &[self.ty_u32, r, c_sg, val, first_lane],
                        ));
                        r
                    };
                    self.write_sgpr(vdst, res);
                }
                _ => {
                    self.emit_vop1_typed(op, vdst, src0, false, false, 0, false, pc_bytes);
                }
            },
            Inst::Vop3Vop1 {
                op,
                vdst,
                src0,
                clamp,
                abs,
                neg,
            } => {
                if op != VectorAlu1Op::Nop {
                    self.emit_vop1_typed(op, vdst, src0, abs, neg, 0, clamp, pc_bytes);
                }
            }
            Inst::Vop2 {
                op,
                vdst,
                src0,
                vsrc1,
            } => {
                if op.is_f32() {
                    let fa = self.read_operand_f32(src0);
                    let fb = self.read_vgpr_f32(vsrc1);
                    let fr = self.valu2_f32(op, fa, fb, vdst, pc_bytes);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else if op == VectorAlu2Op::CndmaskB32
                    && self.ssa_active
                    && self.operand_prefers_f32(src0)
                    && self.operand_prefers_f32(Operand::Vgpr(vsrc1))
                    && (self.operand_has_f32_only(src0)
                        || self.operand_has_f32_only(Operand::Vgpr(vsrc1)))
                {
                    let fa = self.read_operand_f32(src0);
                    let fb = self.read_vgpr_f32(vsrc1);
                    let cond = self.emit_lane_mask_bit(Operand::VccLo);
                    let fr = self.select(self.ty_f32, cond, fb, fa);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else {
                    let a = self.read_operand_u32(src0);
                    let b = self.read_vgpr(vsrc1);
                    let r = self.valu2(op, a, b, vdst, Operand::VccLo, pc_bytes);
                    self.write_vgpr_masked(vdst, r);
                }
            }
            Inst::Vop3Vop2 {
                op,
                vdst,
                src0,
                src1,
                src2,
                clamp,
                abs_mask,
                neg_mask,
            } => {
                if op.is_f32() {
                    let fa = self.f32_src(src0, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let fb = self.f32_src(src1, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let fr = self.valu2_f32(op, fa, fb, vdst, pc_bytes);
                    let fr = self.finish_f32(fr, 0, clamp);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else if op == VectorAlu2Op::CndmaskB32
                    && !clamp
                    && (abs_mask & 3) == 0
                    && (neg_mask & 3) == 0
                    && self.ssa_active
                    && self.operand_prefers_f32(src0)
                    && self.operand_prefers_f32(src1)
                    && (self.operand_has_f32_only(src0) || self.operand_has_f32_only(src1))
                {
                    let fa = self.read_operand_f32(src0);
                    let fb = self.read_operand_f32(src1);
                    let cond = self.emit_lane_mask_bit(src2);
                    let fr = self.select(self.ty_f32, cond, fb, fa);
                    self.write_vgpr_f32_masked(vdst, fr);
                } else {
                    let raw_a = self.read_operand_u32(src0);
                    let a = self.apply_bit_mods(raw_a, abs_mask & 1 != 0, neg_mask & 1 != 0);
                    let raw_b = self.read_operand_u32(src1);
                    let b = self.apply_bit_mods(raw_b, abs_mask & 2 != 0, neg_mask & 2 != 0);
                    let r = self.valu2(op, a, b, vdst, src2, pc_bytes);
                    let r = if clamp { self.clamp_f32_bits(r) } else { r };
                    self.write_vgpr_masked(vdst, r);
                }
            }
            Inst::Vop3 {
                op,
                vdst,
                src0,
                src1,
                src2,
                clamp,
                abs_mask,
                neg_mask,
            } => {
                if op == VectorAlu3Op::ReadLaneB32
                    && let Operand::Vgpr(n) = src0
                    && let Some(shadow) = self.spill_shadow(n, src1)
                {
                    // R5 / partial-wave / spill-only VGPR: restore directly from scalar shadow.
                    let r = self.load_var_u32(shadow);
                    self.write_sgpr(vdst, r);
                    return Ok(());
                }
                if matches!(op, VectorAlu3Op::FmaF32 | VectorAlu3Op::Med3F32) {
                    let fa = self.f32_src(src0, (abs_mask & 1) != 0, (neg_mask & 1) != 0);
                    let fb = self.f32_src(src1, (abs_mask & 2) != 0, (neg_mask & 2) != 0);
                    let fc = self.f32_src(src2, (abs_mask & 4) != 0, (neg_mask & 4) != 0);
                    let fr = match op {
                        VectorAlu3Op::FmaF32 => {
                            let r = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_f32, r, self.glsl_ext, GLSL_FMA, fa, fb, fc],
                            ));
                            r
                        }
                        VectorAlu3Op::Med3F32 => {
                            let mn_ab = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_f32, mn_ab, self.glsl_ext, GLSL_NMIN, fa, fb],
                            ));
                            let mx_ab = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_f32, mx_ab, self.glsl_ext, GLSL_NMAX, fa, fb],
                            ));
                            let t = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_f32, t, self.glsl_ext, GLSL_NMIN, mx_ab, fc],
                            ));
                            let r = self.id();
                            self.body.push(inst(
                                OP_EXT_INST,
                                &[self.ty_f32, r, self.glsl_ext, GLSL_NMAX, mn_ab, t],
                            ));
                            r
                        }
                        _ => unreachable!(),
                    };
                    let fr = self.finish_f32(fr, 0, clamp);
                    self.emit_fp_verify(fr, pc_bytes);
                    self.write_vgpr_f32_masked(vdst, fr);
                    return Ok(());
                }
                let a = self.read_operand_u32(src0);
                let b = self.read_operand_u32(src1);
                let c = self.read_operand_u32(src2);
                match op {
                    VectorAlu3Op::ReadLaneB32 => {
                        let c_mask = self.const_u32(if self.wave32 { 31 } else { 63 });
                        let lane = self.id();
                        self.body
                            .push(inst(OP_BITWISE_AND, &[self.ty_u32, lane, b, c_mask]));
                        let c_sg = self.const_u32(SCOPE_SUBGROUP);
                        let op_bc = if self.fast_codegen
                            && !self.single_lane
                            && !self.in_lifted_callback
                            && !matches!(src1, Operand::Vgpr(_))
                        {
                            OP_GROUP_NON_UNIFORM_BROADCAST
                        } else {
                            OP_GROUP_NON_UNIFORM_SHUFFLE
                        };
                        let res = self.id();
                        self.body.push(inst(
                            op_bc,
                            &[self.ty_u32, res, c_sg, a, lane],
                        ));
                        self.write_sgpr(vdst, res);
                    }
                    VectorAlu3Op::MulLoU32 => {
                        let r = self.id();
                        self.body.push(inst(OP_I_MUL, &[self.ty_u32, r, a, b]));
                        self.write_vgpr_masked(vdst, r);
                    }
                    VectorAlu3Op::LshlAddU32 => {
                        let c31 = self.const_u32(31);
                        let sh = self.id();
                        self.body
                            .push(inst(OP_BITWISE_AND, &[self.ty_u32, sh, b, c31]));
                        let s = self.id();
                        self.body
                            .push(inst(OP_SHIFT_LEFT_LOGICAL, &[self.ty_u32, s, a, sh]));
                        let r = self.id();
                        self.body.push(inst(OP_I_ADD, &[self.ty_u32, r, s, c]));
                        self.write_vgpr_masked(vdst, r);
                    }
                    VectorAlu3Op::MbcntLoU32B32 => {
                        // lane < 32 ? bitcount(a & ((1u << lane) - 1)) + b : bitcount(a) + b
                        let c32 = self.const_u32(32);
                        let lt32 = self.id();
                        self.body.push(inst(
                            OP_U_LESS_THAN,
                            &[self.ty_bool, lt32, self.val_lane_id, c32],
                        ));
                        let c1 = self.const_u32(1);
                        let c31 = self.const_u32(31);
                        let safe_lane = self.id();
                        self.body.push(inst(
                            OP_BITWISE_AND,
                            &[self.ty_u32, safe_lane, self.val_lane_id, c31],
                        ));
                        let bit = self.id();
                        self.body.push(inst(
                            OP_SHIFT_LEFT_LOGICAL,
                            &[self.ty_u32, bit, c1, safe_lane],
                        ));
                        let low_mask = self.id();
                        self.body
                            .push(inst(OP_I_SUB, &[self.ty_u32, low_mask, bit, c1]));
                        let c_all = self.const_u32(0xFFFF_FFFF);
                        let eff_mask = self.id();
                        self.body.push(inst(
                            OP_SELECT,
                            &[self.ty_u32, eff_mask, lt32, low_mask, c_all],
                        ));
                        let masked = self.id();
                        self.body
                            .push(inst(OP_BITWISE_AND, &[self.ty_u32, masked, a, eff_mask]));
                        let cnt = self.id();
                        self.body
                            .push(inst(OP_BIT_COUNT, &[self.ty_u32, cnt, masked]));
                        let r = self.id();
                        self.body.push(inst(OP_I_ADD, &[self.ty_u32, r, cnt, b]));
                        self.write_vgpr_masked(vdst, r);
                    }
                    VectorAlu3Op::MbcntHiU32B32 => {
                        // lane >= 32 ? bitcount(a & ((1u << (lane - 32)) - 1)) + b : b
                        let c32 = self.const_u32(32);
                        let ge32 = self.id();
                        self.body.push(inst(
                            OP_U_GREATER_THAN_EQUAL,
                            &[self.ty_bool, ge32, self.val_lane_id, c32],
                        ));
                        let c1 = self.const_u32(1);
                        let c0 = self.const_u32(0);
                        let c31 = self.const_u32(31);
                        let hi_lane = self.id();
                        self.body.push(inst(
                            OP_BITWISE_AND,
                            &[self.ty_u32, hi_lane, self.val_lane_id, c31],
                        ));
                        let bit = self.id();
                        self.body.push(inst(
                            OP_SHIFT_LEFT_LOGICAL,
                            &[self.ty_u32, bit, c1, hi_lane],
                        ));
                        let hi_mask = self.id();
                        self.body
                            .push(inst(OP_I_SUB, &[self.ty_u32, hi_mask, bit, c1]));
                        let eff_mask = self.id();
                        self.body
                            .push(inst(OP_SELECT, &[self.ty_u32, eff_mask, ge32, hi_mask, c0]));
                        let masked = self.id();
                        self.body
                            .push(inst(OP_BITWISE_AND, &[self.ty_u32, masked, a, eff_mask]));
                        let cnt = self.id();
                        self.body
                            .push(inst(OP_BIT_COUNT, &[self.ty_u32, cnt, masked]));
                        let r = self.id();
                        self.body.push(inst(OP_I_ADD, &[self.ty_u32, r, cnt, b]));
                        self.write_vgpr_masked(vdst, r);
                    }
                    VectorAlu3Op::FmaF32 | VectorAlu3Op::Med3F32 => {
                        unreachable!("handled on typed f32 path above");
                    }
                    _ => {
                        let r = self.valu3_int(op, a, b, c);
                        self.write_vgpr_masked(vdst, r);
                    }
                }
            }
            Inst::Vopc {
                cmp,
                is_float,
                signed,
                dst,
                src0,
                src1,
            } => {
                let cmp_res = if is_float {
                    let fa = self.read_operand_f32(src0);
                    let fb = self.read_operand_f32(src1);
                    let spv_op = match cmp {
                        CmpOp::Lt => OP_F_ORD_LESS_THAN,
                        CmpOp::Eq => OP_F_ORD_EQUAL,
                        CmpOp::Le => OP_F_ORD_LESS_THAN_EQUAL,
                        CmpOp::Gt => OP_F_ORD_GREATER_THAN,
                        CmpOp::Lg => OP_F_ORD_NOT_EQUAL,
                        CmpOp::Ne => OP_F_UNORD_NOT_EQUAL,
                        CmpOp::Ge => OP_F_ORD_GREATER_THAN_EQUAL,
                    };
                    let r = self.id();
                    self.body.push(inst(spv_op, &[self.ty_bool, r, fa, fb]));
                    r
                } else {
                    let a = self.read_operand_u32(src0);
                    let b = self.read_operand_u32(src1);
                    let spv_op = cmp_int_opcode(cmp, signed);
                    let r = self.id();
                    self.body.push(inst(spv_op, &[self.ty_bool, r, a, b]));
                    r
                };
                let active = self.emit_lane_active();
                let pred = self.id();
                self.body
                    .push(inst(OP_LOGICAL_AND, &[self.ty_bool, pred, active, cmp_res]));
                self.emit_ballot_to_dst(dst, pred);
            }
            Inst::Global {
                op,
                vdst,
                vaddr,
                vdata,
                saddr,
                offset,
            } => {
                self.emit_global(op, vdst, vaddr, vdata, saddr, offset);
            }
            Inst::Ds {
                op,
                vdst,
                addr,
                data0,
                offset0,
                offset1,
            } => {
                // Full 16-bit byte offset for single-offset DS ops (offset1:offset0)
                let imm_off = ((offset1 as u32) << 8) | (offset0 as u32);
                if op == DsOp::SwizzleB32 {
                    return self.emit_ds_swizzle(pc_bytes, inst_ref, vdst, addr, imm_off);
                }
                let base_byte = self.read_vgpr(addr);
                let eff_byte = if imm_off != 0 {
                    let c_off = self.const_u32(imm_off);
                    let r = self.id();
                    self.body
                        .push(inst(OP_I_ADD, &[self.ty_u32, r, base_byte, c_off]));
                    r
                } else {
                    base_byte
                };
                let c2 = self.const_u32(2);
                let dw_idx = self.id();
                self.body.push(inst(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.ty_u32, dw_idx, eff_byte, c2],
                ));

                if matches!(op, DsOp::BpermuteB32) {
                    // Must execute OpGroupNonUniformShuffle in uniform control flow (outside EXEC branch)
                    // so inactive lanes still supply their VGPR data; mask target lane with & 63.
                    let val = self.read_vgpr(data0);
                    let c63 = self.const_u32(63);
                    let lane = self.id();
                    self.body
                        .push(inst(OP_BITWISE_AND, &[self.ty_u32, lane, dw_idx, c63]));
                    let c_sg = self.const_u32(SCOPE_SUBGROUP);
                    let res = self.id();
                    self.body.push(inst(
                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                        &[self.ty_u32, res, c_sg, val, lane],
                    ));
                    self.write_vgpr_masked(vdst, res);
                    return Ok(());
                }

                // Bounds-checked LDS access: active && (dw_idx < lds_dwords)
                let active = self.emit_lane_active();
                let c_max = self.const_u32(self.lds_dwords);
                let in_bounds = self.id();
                self.body.push(inst(
                    OP_U_LESS_THAN,
                    &[self.ty_bool, in_bounds, dw_idx, c_max],
                ));
                let do_lds = self.id();
                self.body.push(inst(
                    OP_LOGICAL_AND,
                    &[self.ty_bool, do_lds, active, in_bounds],
                ));

                let lbl_do = self.id();
                let lbl_oob = self.id();
                let lbl_merge = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[do_lds, lbl_do, lbl_oob]));

                self.body.push(inst(OP_LABEL, &[lbl_do]));
                let ptr = self.id();
                self.body.push(inst(
                    OP_ACCESS_CHAIN,
                    &[self.ty_ptr_wg_u32, ptr, self.var_lds, dw_idx],
                ));

                match op {
                    DsOp::WriteB32 => {
                        let val = self.read_vgpr(data0);
                        self.body.push(inst(OP_STORE, &[ptr, val]));
                    }
                    DsOp::ReadB32 => {
                        let val = self.id();
                        self.body.push(inst(OP_LOAD, &[self.ty_u32, val, ptr]));
                        let var = self.vgpr_vars[&vdst];
                        self.store_var(var, val);
                    }
                    DsOp::AddU32 => {
                        // Hardware ds_add_u32 has NO return value (does NOT clobber vdst!)
                        let val = self.read_vgpr(data0);
                        let c_wg = self.const_u32(SCOPE_WORKGROUP);
                        let c_sem = self.const_u32(SEM_NONE);
                        let _prev = self.id();
                        self.body.push(inst(
                            OP_ATOMIC_I_ADD,
                            &[self.ty_u32, _prev, ptr, c_wg, c_sem, val],
                        ));
                    }
                    DsOp::AddRtnU32 => {
                        let val = self.read_vgpr(data0);
                        let c_wg = self.const_u32(SCOPE_WORKGROUP);
                        let c_sem = self.const_u32(SEM_NONE);
                        let prev = self.id();
                        self.body.push(inst(
                            OP_ATOMIC_I_ADD,
                            &[self.ty_u32, prev, ptr, c_wg, c_sem, val],
                        ));
                        let var = self.vgpr_vars[&vdst];
                        self.store_var(var, prev);
                    }
                    _ => unreachable!("DS op {op:?} is lowered elsewhere"),
                }
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_oob]));
                if matches!(op, DsOp::ReadB32 | DsOp::AddRtnU32) {
                    // AMD hardware returns 0 for active-lane OOB LDS read
                    let c0 = self.const_u32(0);
                    self.write_vgpr_masked(vdst, c0);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_merge]));
            }
            Inst::ImageBvh64IntersectRay { vdst, vaddr, .. } => {
                let active = self.emit_lane_active();
                let lbl_do = self.id();
                let lbl_merge = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_do]));

                let v_ox = self.read_vgpr(vaddr);
                let ox = self.bitcast_f32(v_ox);
                let v_oy = self.read_vgpr(vaddr + 1);
                let oy = self.bitcast_f32(v_oy);
                let v_oz = self.read_vgpr(vaddr + 2);
                let oz = self.bitcast_f32(v_oz);
                let v_tmin = self.read_vgpr(vaddr + 3);
                let tmin = self.bitcast_f32(v_tmin);
                let v_dx = self.read_vgpr(vaddr + 4);
                let dx = self.bitcast_f32(v_dx);
                let v_dy = self.read_vgpr(vaddr + 5);
                let dy = self.bitcast_f32(v_dy);
                let v_dz = self.read_vgpr(vaddr + 6);
                let dz = self.bitcast_f32(v_dz);
                let v_tmax = self.read_vgpr(vaddr + 7);
                let tmax = self.bitcast_f32(v_tmax);

                // Sanitize ray parameters (Vulkan requires non-negative tmin <= tmax, no NaNs/Infs)
                let f0 = self.const_f32(0.0);
                let safe_tmin = self.id();
                self.body.push(inst(
                    OP_EXT_INST,
                    &[self.ty_f32, safe_tmin, self.glsl_ext, GLSL_NMAX, tmin, f0],
                ));
                let safe_tmax = self.id();
                self.body.push(inst(
                    OP_EXT_INST,
                    &[
                        self.ty_f32,
                        safe_tmax,
                        self.glsl_ext,
                        GLSL_NMAX,
                        tmax,
                        safe_tmin,
                    ],
                ));

                let origin = self.id();
                self.body.push(inst(
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.ty_v3f32, origin, ox, oy, oz],
                ));
                let dir = self.id();
                self.body.push(inst(
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.ty_v3f32, dir, dx, dy, dz],
                ));
                let accel = self.id();
                self.body
                    .push(inst(OP_LOAD, &[self.ty_accel, accel, self.var_tlas]));

                let c_flags = self.const_u32(0); // RayFlagsNone (OPAQUE geometry commits automatically)
                let c_mask = self.const_u32(0xFF);
                self.body.push(inst(
                    OP_RAY_QUERY_INITIALIZE_KHR,
                    &[
                        self.var_rq,
                        accel,
                        c_flags,
                        c_mask,
                        origin,
                        safe_tmin,
                        dir,
                        safe_tmax,
                    ],
                ));

                // while (rayQueryProceedKHR(rq)) {}
                let rq_head = self.id();
                let rq_body = self.id();
                let rq_cont = self.id();
                let rq_exit = self.id();
                self.body.push(inst(OP_BRANCH, &[rq_head]));
                self.body.push(inst(OP_LABEL, &[rq_head]));
                self.body.push(inst(OP_LOOP_MERGE, &[rq_exit, rq_cont, 0]));
                self.body.push(inst(OP_BRANCH, &[rq_body]));
                self.body.push(inst(OP_LABEL, &[rq_body]));
                let cont = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_PROCEED_KHR,
                    &[self.ty_bool, cont, self.var_rq],
                ));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[cont, rq_cont, rq_exit]));
                self.body.push(inst(OP_LABEL, &[rq_cont]));
                self.body.push(inst(OP_BRANCH, &[rq_head]));
                self.body.push(inst(OP_LABEL, &[rq_exit]));

                // Check committed intersection (1 = RayQueryCommittedIntersectionKHR, 1 = Triangle)
                let c1 = self.const_u32(1);
                let c0 = self.const_u32(0);
                let itype = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                    &[self.ty_u32, itype, self.var_rq, c1],
                ));
                let is_hit = self.id();
                self.body
                    .push(inst(OP_I_EQUAL, &[self.ty_bool, is_hit, itype, c1]));

                let lbl_hit = self.id();
                let lbl_miss = self.id();
                let lbl_rq_done = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_rq_done, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[is_hit, lbl_hit, lbl_miss]));

                self.body.push(inst(OP_LABEL, &[lbl_hit]));
                let hit_t = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                    &[self.ty_f32, hit_t, self.var_rq, c1],
                ));
                let hit_t_u32 = self.bitcast_u32(hit_t);
                let prim_id = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                    &[self.ty_u32, prim_id, self.var_rq, c1],
                ));
                let bary = self.id();
                self.body.push(inst(
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    &[self.ty_v2f32, bary, self.var_rq, c1],
                ));
                let bu = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, bu, bary, 0]));
                let bv = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, bv, bary, 1]));
                let bu_u32 = self.bitcast_u32(bu);
                let bv_u32 = self.bitcast_u32(bv);
                self.store_var(self.vgpr_vars[&vdst], c1);
                self.store_var(self.vgpr_vars[&(vdst + 1)], hit_t_u32);
                self.store_var(self.vgpr_vars[&(vdst + 2)], prim_id);
                self.store_var(self.vgpr_vars[&(vdst + 3)], bu_u32);
                self.store_var(self.vgpr_vars[&(vdst + 4)], bv_u32);
                self.body.push(inst(OP_BRANCH, &[lbl_rq_done]));

                self.body.push(inst(OP_LABEL, &[lbl_miss]));
                for k in 0..5u8 {
                    self.store_var(self.vgpr_vars[&(vdst + k)], c0);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_rq_done]));

                self.body.push(inst(OP_LABEL, &[lbl_rq_done]));
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_merge]));
            }
            Inst::Sopk { op, sdst, simm16 } => self.emit_sopk(op, sdst, simm16),
            Inst::VopCarry {
                op,
                vdst,
                sdst,
                src0,
                src1,
                carry_in,
            } => self.emit_vop_carry(op, vdst, sdst, src0, src1, carry_in),
            Inst::Permlane {
                op,
                vdst,
                src0,
                src1,
                src2,
                fi,
                bound_ctrl,
            } => {
                if self.single_lane {
                    // R3: only a permlane feeding an idempotent combine (replica = own value).
                    if !self.permlane_self.contains(&pc_bytes) {
                        return Err(EmitError::UnimplementedInstruction {
                            pc_bytes,
                            inst: format!("single-lane permlane not feeding an idempotent combine: {inst_ref:?}"),
                        });
                    }
                    let val = self.read_operand_u32(src0);
                    self.write_vgpr_masked(vdst, val);
                } else {
                    self.emit_permlane(op, vdst, src0, src1, src2, fi, bound_ctrl)
                }
            }
            Inst::Smem {
                op,
                sdst,
                sbase,
                soffset,
                offset,
                glc,
                ..
            } => self.emit_smem(pc_bytes, inst_ref, op, sdst, sbase, soffset, offset, glc)?,
            Inst::Ds2 {
                op,
                vdst,
                addr,
                data0,
                data1,
                offset0,
                offset1,
            } => self.emit_ds2(op, vdst, addr, data0, data1, offset0, offset1),
            // Everything else is lowered by `emit_inst_ext` (Milestone 4 forms).
            Inst::Mubuf { .. }
            | Inst::Mtbuf { .. }
            | Inst::Mimg(_)
            | Inst::Exp { .. }
            | Inst::Vintrp { .. }
            | Inst::SopcExt { .. }
            | Inst::Vop2K { .. }
            | Inst::Vcmp { .. }
            | Inst::Vop3Omod { .. }
            | Inst::Sdwa(_)
            | Inst::Dpp(_)
            | Inst::Vop3p { .. } => {
                return Err(unimplemented(pc_bytes, inst_ref));
            }
        }
        Ok(())
    }
    // ----------------------------------------------------------------------------------------
    // Milestone 2 helpers
    // ----------------------------------------------------------------------------------------

    fn op1(&mut self, opcode: u16, ty: u32, a: u32) -> u32 {
        let r = self.id();
        self.body.push(inst(opcode, &[ty, r, a]));
        r
    }

    fn op2(&mut self, opcode: u16, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        self.body.push(inst(opcode, &[ty, r, a, b]));
        r
    }

    fn select(&mut self, ty: u32, cond: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        self.body.push(inst(OP_SELECT, &[ty, r, cond, a, b]));
        r
    }

    fn glsl(&mut self, ty: u32, glsl_op: u32, args: &[u32]) -> u32 {
        let r = self.id();
        let mut ops = vec![ty, r, self.glsl_ext, glsl_op];
        ops.extend_from_slice(args);
        self.body.push(inst(OP_EXT_INST, &ops));
        r
    }

    fn u32_and_const(&mut self, a: u32, mask: u32) -> u32 {
        let c = self.const_u32(mask);
        self.op2(OP_BITWISE_AND, self.ty_u32, a, c)
    }

    fn u32_nonzero(&mut self, a: u32) -> u32 {
        let c0 = self.const_u32(0);
        self.op2(OP_I_NOT_EQUAL, self.ty_bool, a, c0)
    }

    fn zext64(&mut self, a: u32) -> u32 {
        self.op1(OP_U_CONVERT, self.ty_u64, a)
    }

    /// Bitwise VOP3 `abs` / `neg` source modifiers on raw 32-bit (`f32`) data.
    fn apply_bit_mods(&mut self, val: u32, abs: bool, neg: bool) -> u32 {
        let mut r = val;
        if abs {
            r = self.u32_and_const(r, 0x7FFF_FFFF);
        }
        if neg {
            let c = self.const_u32(0x8000_0000);
            r = self.op2(OP_BITWISE_XOR, self.ty_u32, r, c);
        }
        r
    }

    /// VOP3 `clamp` on an `f32` result held as raw bits.
    fn clamp_f32_bits(&mut self, bits: u32) -> u32 {
        let f = self.bitcast_f32(bits);
        let c0 = self.const_f32(0.0);
        let c1 = self.const_f32(1.0);
        let cl = self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, c0, c1]);
        self.bitcast_u32(cl)
    }

    /// Mask a 64-bit EXEC value to the active wave width: in Wave32 mode, hardware `EXEC_HI`
    /// is hardwired to 0, so `_b64` `saveexec`/`wrexec` writes 0 cleanly to `sdst + 1` and
    /// never pollutes `EXEC_HI` or `SCC` with upper bits.
    fn mask_exec_for_wave(&mut self, mask64: u32) -> u32 {
        if self.wave32 {
            let lo = self.u64_lo(mask64);
            self.zext64(lo)
        } else {
            mask64
        }
    }

    fn load_exec_effective(&mut self) -> u32 {
        let exec = self.load_exec_u64();
        self.mask_exec_for_wave(exec)
    }

    /// Lane mask operand (SGPR pair / VCC / EXEC in wave64, a single SGPR in wave32).
    fn read_lane_mask(&mut self, op: Operand) -> u32 {
        if self.wave32 {
            let lo = self.read_operand_u32(op);
            self.zext64(lo)
        } else {
            self.read_operand_u64(op)
        }
    }

    fn write_lane_mask(&mut self, dst: ScalarDst, mask64: u32) {
        if self.wave32 {
            let lo = self.u64_lo(mask64);
            self.write_sdst_u32(dst, lo);
        } else {
            self.write_sdst_u64(dst, mask64);
        }
    }

    /// Pure 32-bit lane-bit test for Wave32 masks (`((mask32 >> lane_id) & 1) != 0`), avoiding
    /// all `u64` / `OpUConvert` round-trips.
    pub(super) fn lane_bit_u32(&mut self, mask32: u32) -> u32 {
        if self.fast_codegen && self.single_lane {
            let bit = self.u32_and_const(mask32, 1);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
        } else if self.fast_codegen && self.lifted_bvh64_by_block.is_empty() {
            self.require_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
            let c0 = self.const_u32(0);
            let vec = self.id();
            self.body.push(inst(
                OP_COMPOSITE_CONSTRUCT,
                &[self.ty_v4u32, vec, mask32, c0, c0, c0],
            ));
            let c_sg = self.const_u32(SCOPE_SUBGROUP);
            let r = self.id();
            self.body.push(inst(
                OP_GROUP_NON_UNIFORM_INVERSE_BALLOT,
                &[self.ty_bool, r, c_sg, vec],
            ));
            r
        } else {
            let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, mask32, self.val_lane_id);
            let bit = self.u32_and_const(shifted, 1);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
        }
    }

    /// Test this lane's bit in lane-mask operand `op` (pure `ty_u32` in `split_u32_masks()`).
    pub(super) fn emit_lane_mask_bit(&mut self, op: Operand) -> u32 {
        if self.u32_masks() {
            let m32 = self.read_operand_u32(op);
            self.lane_bit_u32(m32)
        } else if self.split_u32_masks() {
            let (lo, hi) = self.read_scalar64_pair(op);
            self.lane_bit_pair(lo, hi)
        } else {
            let m64 = self.read_lane_mask(op);
            self.lane_bit(m64)
        }
    }

    /// Whether this invocation's bit is set in a 64-bit lane mask given as `(lo, hi)` `ty_u32`
    /// halves, with zero `u64` / `OpUConvert` round-trips.
    pub(super) fn lane_bit_pair(&mut self, lo: u32, hi: u32) -> u32 {
        if self.fast_codegen && self.single_lane {
            let bit = self.u32_and_const(lo, 1);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
        } else if self.wave32 {
            self.lane_bit_u32(lo)
        } else if self.fast_codegen && self.val_lane_bit_mask != 0 {
            let word = self.select(self.ty_u32, self.val_lane_in_hi, hi, lo);
            let masked = self.op2(OP_BITWISE_AND, self.ty_u32, word, self.val_lane_bit_mask);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, masked, c0)
        } else {
            let mask64 = self.pack_u64(lo, hi);
            self.lane_bit(mask64)
        }
    }

    /// 32-bit ballot of `pred` over the subgroup (low dword only, zero `pack_u64`/`OpUConvert`).
    pub(super) fn ballot_mask_u32(&mut self, pred: u32) -> u32 {
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let ballot = self.id();
        self.body.push(inst(
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[self.ty_v4u32, ballot, c_sg, pred],
        ));
        let lo = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, lo, ballot, 0]));
        lo
    }

    /// 64-bit ballot of `pred` over the subgroup returned as `(lo, hi)` `ty_u32` halves
    /// (upper 32 bits zero in wave32), with zero `OpUConvert`.
    pub(super) fn ballot_mask_pair(&mut self, pred: u32) -> (u32, u32) {
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let ballot = self.id();
        self.body.push(inst(
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[self.ty_v4u32, ballot, c_sg, pred],
        ));
        let lo = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, lo, ballot, 0]));
        let hi = if self.wave32 {
            self.const_u32(0)
        } else {
            let h = self.id();
            self.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, h, ballot, 1]));
            h
        };
        (lo, hi)
    }

    /// Ballot `pred` across the subgroup and write the lane mask to `dst` (pure `ty_u32` in
    /// `split_u32_masks()`, zero `pack_u64`/`OpUConvert`).
    pub(super) fn emit_ballot_to_dst(&mut self, dst: ScalarDst, pred: u32) {
        if self.u32_masks() {
            let m32 = self.ballot_mask_u32(pred);
            self.write_sdst_u32(dst, m32);
        } else if self.split_u32_masks() {
            let (lo, hi) = self.ballot_mask_pair(pred);
            self.write_scalar64_pair(dst, lo, hi);
        } else {
            let m64 = self.ballot_mask(pred);
            self.write_lane_mask(dst, m64);
        }
    }

    /// Whether this invocation's bit is set in a 64-bit lane mask.
    ///
    /// Under `fast_codegen`:
    /// - Single-lane graphics stages test bit 0 of the low dword directly.
    /// - Wave32 multi-lane stages without lifted HW-RT loops use `OpGroupNonUniformInverseBallot`
    ///   (subgroup-uniform mask, eliminating VALU shifts and 64-bit compares); shaders with lifted
    ///   HW-RT loops fall back to an exact per-lane 32-bit shift since callback/post-loop masks
    ///   can diverge across invocations.
    /// - Wave64 multi-lane stages select the low/high 32-bit half using the entry-hoisted
    ///   `val_lane_in_hi` / `val_lane_bit_mask` pair (pure 32-bit VALU, avoiding both
    ///   `v_lshrrev_b64` and LLPC's Wave64 `InverseBallot` divergence).
    fn lane_bit(&mut self, mask64: u32) -> u32 {
        if self.fast_codegen && self.single_lane {
            let lo = self.u64_lo(mask64);
            let bit = self.u32_and_const(lo, 1);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
        } else if self.fast_codegen && self.wave32 && self.lifted_bvh64_by_block.is_empty() {
            self.require_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
            let lo = self.u64_lo(mask64);
            let c0 = self.const_u32(0);
            let vec = self.id();
            self.body.push(inst(
                OP_COMPOSITE_CONSTRUCT,
                &[self.ty_v4u32, vec, lo, c0, c0, c0],
            ));
            let c_sg = self.const_u32(SCOPE_SUBGROUP);
            let r = self.id();
            self.body.push(inst(
                OP_GROUP_NON_UNIFORM_INVERSE_BALLOT,
                &[self.ty_bool, r, c_sg, vec],
            ));
            r
        } else if self.fast_codegen && self.wave32 {
            let lo = self.u64_lo(mask64);
            let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lo, self.val_lane_id);
            let bit = self.u32_and_const(shifted, 1);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
        } else if self.fast_codegen && self.val_lane_bit_mask != 0 {
            let lo = self.u64_lo(mask64);
            let hi = self.u64_hi(mask64);
            let word = self.select(self.ty_u32, self.val_lane_in_hi, hi, lo);
            let masked = self.op2(OP_BITWISE_AND, self.ty_u32, word, self.val_lane_bit_mask);
            let c0 = self.const_u32(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, masked, c0)
        } else {
            let lane64 = self.zext64(self.val_lane_id);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, mask64, lane64);
            let c1 = self.const_u64(1);
            let bit = self.op2(OP_BITWISE_AND, self.ty_u64, sh, c1);
            let c0 = self.const_u64(0);
            self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
        }
    }

    /// 64-bit ballot of `pred` over the subgroup (upper 32 bits zero in wave32).
    fn ballot_mask(&mut self, pred: u32) -> u32 {
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let ballot = self.id();
        self.body.push(inst(
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[self.ty_v4u32, ballot, c_sg, pred],
        ));
        let lo = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, lo, ballot, 0]));
        let hi = if self.wave32 {
            self.const_u32(0)
        } else {
            let h = self.id();
            self.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, h, ballot, 1]));
            h
        };
        self.pack_u64(lo, hi)
    }

    fn shuffle(&mut self, val: u32, lane: u32) -> u32 {
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let r = self.id();
        self.body.push(inst(
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            &[self.ty_u32, r, c_sg, val, lane],
        ));
        r
    }

    fn sdst_operand(dst: ScalarDst) -> Option<Operand> {
        Some(match dst {
            ScalarDst::Sgpr(s) => Operand::Sgpr(s),
            ScalarDst::VccLo => Operand::VccLo,
            ScalarDst::VccHi => Operand::VccHi,
            ScalarDst::ExecLo => Operand::ExecLo,
            ScalarDst::ExecHi => Operand::ExecHi,
            ScalarDst::M0 => Operand::M0,
            ScalarDst::Null => return None,
        })
    }

    /// Current value of a scalar destination (for read-modify-write SALU ops).
    fn read_sdst_u32(&mut self, dst: ScalarDst) -> u32 {
        match Self::sdst_operand(dst) {
            Some(o) => self.read_operand_u32(o),
            None => self.const_u32(0),
        }
    }

    fn read_sdst_u64(&mut self, dst: ScalarDst) -> u32 {
        match Self::sdst_operand(dst) {
            Some(o) => self.read_operand_u64(o),
            None => self.const_u64(0),
        }
    }

    fn read_sdst_pair(&mut self, dst: ScalarDst) -> (u32, u32) {
        match Self::sdst_operand(dst) {
            Some(o) => self.read_scalar64_pair(o),
            None => (self.const_u32(0), self.const_u32(0)),
        }
    }

    fn scc_is_set(&mut self) -> u32 {
        if self.scc_is_bool() {
            self.load_var_bool(self.var_scc)
        } else {
            let scc = self.load_var_u32(self.var_scc);
            self.u32_nonzero(scc)
        }
    }

    /// Bitfield extract with hardware semantics: `width == 0` gives 0; `offset + width >= 32`
    /// returns the (arithmetically, for `signed`) shifted source.
    fn bfe(&mut self, a: u32, offset: u32, width: u32, signed: bool) -> u32 {
        let off = self.u32_and_const(offset, 31);
        let c32 = self.const_u32(32);
        let w = self.glsl(self.ty_u32, GLSL_UMIN, &[width, c32]);
        let r = if signed {
            let shifted = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, a, off);
            let inv = self.op2(OP_I_SUB, self.ty_u32, c32, w);
            let inv = self.u32_and_const(inv, 31);
            let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, shifted, inv);
            self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, inv)
        } else {
            let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, a, off);
            let w_sh = self.u32_and_const(w, 31);
            let c1 = self.const_u32(1);
            let bit = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, w_sh);
            let m = self.op2(OP_I_SUB, self.ty_u32, bit, c1);
            let full = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, w, c32);
            let all = self.const_u32(u32::MAX);
            let mask = self.select(self.ty_u32, full, all, m);
            self.op2(OP_BITWISE_AND, self.ty_u32, shifted, mask)
        };
        let c0 = self.const_u32(0);
        let zero_w = self.op2(OP_I_EQUAL, self.ty_bool, w, c0);
        self.select(self.ty_u32, zero_w, c0, r)
    }

    /// High 32 bits of the 64-bit product.
    fn mul_hi(&mut self, a: u32, b: u32, signed: bool) -> u32 {
        let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
        let a64 = self.op1(conv, self.ty_u64, a);
        let b64 = self.op1(conv, self.ty_u64, b);
        let p = self.op2(OP_I_MUL, self.ty_u64, a64, b64);
        self.u64_hi(p)
    }

    /// `x == 0 ? -1 : 31 - findUMsb(x)` (count of leading zeros, `-1` for zero).
    fn leading_zeros_or_neg1(&mut self, a: u32) -> u32 {
        let msb = self.glsl(self.ty_u32, GLSL_FIND_UMSB, &[a]);
        let c31 = self.const_u32(31);
        let clz = self.op2(OP_I_SUB, self.ty_u32, c31, msb);
        let nz = self.u32_nonzero(a);
        let neg1 = self.const_u32(u32::MAX);
        self.select(self.ty_u32, nz, clz, neg1)
    }

    fn psb_u32_ptr(&mut self, addr64: u32) -> u32 {
        let p_struct = self.id();
        self.body.push(inst(
            OP_CONVERT_U_TO_PTR,
            &[self.ty_ptr_psb_u32_struct, p_struct, addr64],
        ));
        let c0 = self.const_u32(0);
        let p_elem = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_psb_u32, p_elem, p_struct, c0],
        ));
        p_elem
    }

    /// Byte `j` of `guest_va`: `(dword-aligned host address, bit shift within the dword)`.
    fn sub_dword_lane(&mut self, guest_va: u32, j: u32, store: bool) -> (u32, u32) {
        let byte_va = if j == 0 {
            guest_va
        } else {
            let cj = self.const_u64(j as u64);
            self.op2(OP_I_ADD, self.ty_u64, guest_va, cj)
        };
        let mask = self.const_u64(!3u64);
        let aligned = self.op2(OP_BITWISE_AND, self.ty_u64, byte_va, mask);
        let host = if store { self.translate_guest_va_store(aligned) } else { self.translate_guest_va(aligned) };
        let lo = self.u64_lo(byte_va);
        let in_dw = self.u32_and_const(lo, 3);
        let c3 = self.const_u32(3);
        let shift = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, in_dw, c3);
        (host, shift)
    }

    /// Byte-granular global load. Under `fast_codegen`, emits native 8-bit / 16-bit
    /// `PhysicalStorageBuffer` loads with a single page-table lookup (using `CONTIG_RUN` on
    /// multi-byte unaligned loads) instead of per-byte `translate_guest_va` + dword shift.
    fn load_sub_dword(&mut self, guest_va: u32, bytes: u8, signed: bool) -> u32 {
        let mut acc = if self.fast_codegen {
            if bytes == 1 {
                let host = self.translate_guest_va(guest_va);
                self.load_psb_u8(host)
            } else if bytes == 2 {
                let (h0, fits_opt) = if self.sparse_va {
                    (self.translate_sparse_va_sized(guest_va, 2), None)
                } else if self.opts.use_page_table {
                    let (lo, avail_bytes, off32) = self.page_entry_with_run(guest_va);
                    let off64 = self.zext64(off32);
                    let h0 = self.op2(OP_I_ADD, self.ty_u64, lo, off64);
                    let c2 = self.const_u32(2);
                    let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, avail_bytes, c2);
                    (h0, Some(fits))
                } else {
                    (guest_va, None)
                };
                let lo32 = self.u64_lo(guest_va);
                let odd = self.u32_and_const(lo32, 1);
                let c0 = self.const_u32(0);
                let even = self.op2(OP_I_EQUAL, self.ty_bool, odd, c0);
                let (lbl_even, lbl_odd, lbl_merge) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[even, lbl_even, lbl_odd]));
                self.body.push(inst(OP_LABEL, &[lbl_even]));
                let v_even = self.load_psb_u16(h0);
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_odd]));
                let b0 = self.load_psb_u8(h0);
                let c1_64 = self.const_u64(1);
                let b1 = if let Some(fits) = fits_opt {
                    let (lbl_c, lbl_s, lbl_m) = (self.id(), self.id(), self.id());
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_m, 0]));
                    self.body
                        .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_c, lbl_s]));
                    self.body.push(inst(OP_LABEL, &[lbl_c]));
                    let h1_fast = self.op2(OP_I_ADD, self.ty_u64, h0, c1_64);
                    let vb_fast = self.load_psb_u8(h1_fast);
                    self.body.push(inst(OP_BRANCH, &[lbl_m]));
                    self.body.push(inst(OP_LABEL, &[lbl_s]));
                    let va1 = self.op2(OP_I_ADD, self.ty_u64, guest_va, c1_64);
                    let h1_slow = self.translate_guest_va(va1);
                    let vb_slow = self.load_psb_u8(h1_slow);
                    self.body.push(inst(OP_BRANCH, &[lbl_m]));
                    self.body.push(inst(OP_LABEL, &[lbl_m]));
                    let p = self.id();
                    self.body
                        .push(inst(OP_PHI, &[self.ty_u32, p, vb_fast, lbl_c, vb_slow, lbl_s]));
                    p
                } else {
                    let h1 = self.op2(OP_I_ADD, self.ty_u64, h0, c1_64);
                    self.load_psb_u8(h1)
                };
                let c8 = self.const_u32(8);
                let hi_sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b1, c8);
                let v_odd = self.op2(OP_BITWISE_OR, self.ty_u32, b0, hi_sh);
                let pred_odd = self.current_block_label();
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_merge]));
                let r = self.id();
                self.body.push(inst(
                    OP_PHI,
                    &[self.ty_u32, r, v_even, lbl_even, v_odd, pred_odd],
                ));
                r
            } else if self.opts.use_page_table && !self.sparse_va {
                let (lo, avail_bytes, off32) = self.page_entry_with_run(guest_va);
                let off64 = self.zext64(off32);
                let base = self.op2(OP_I_ADD, self.ty_u64, lo, off64);
                let c_need = self.const_u32(bytes as u32);
                let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, avail_bytes, c_need);
                let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

                self.body.push(inst(OP_LABEL, &[lbl_fast]));
                let mut v_fast = self.const_u32(0);
                for j in 0..bytes as u32 {
                    let addr = if j == 0 {
                        base
                    } else {
                        let cj = self.const_u64(j as u64);
                        self.op2(OP_I_ADD, self.ty_u64, base, cj)
                    };
                    let byte = self.load_psb_u8(addr);
                    let placed = if j == 0 {
                        byte
                    } else {
                        let c = self.const_u32(8 * j);
                        self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, byte, c)
                    };
                    v_fast = if j == 0 {
                        placed
                    } else {
                        self.op2(OP_BITWISE_OR, self.ty_u32, v_fast, placed)
                    };
                }
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_slow]));
                let mut v_slow = self.const_u32(0);
                for j in 0..bytes as u32 {
                    let va_j = if j == 0 {
                        guest_va
                    } else {
                        let cj = self.const_u64(j as u64);
                        self.op2(OP_I_ADD, self.ty_u64, guest_va, cj)
                    };
                    let host = self.translate_guest_va(va_j);
                    let byte = self.load_psb_u8(host);
                    let placed = if j == 0 {
                        byte
                    } else {
                        let c = self.const_u32(8 * j);
                        self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, byte, c)
                    };
                    v_slow = if j == 0 {
                        placed
                    } else {
                        self.op2(OP_BITWISE_OR, self.ty_u32, v_slow, placed)
                    };
                }
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_merge]));
                let r = self.id();
                self.body.push(inst(
                    OP_PHI,
                    &[self.ty_u32, r, v_fast, lbl_fast, v_slow, lbl_slow],
                ));
                r
            } else {
                let base = if self.sparse_va {
                    self.translate_sparse_va_sized(guest_va, bytes as u32)
                } else {
                    guest_va
                };
                let mut v = self.const_u32(0);
                for j in 0..bytes as u32 {
                    let addr = if j == 0 {
                        base
                    } else {
                        let cj = self.const_u64(j as u64);
                        self.op2(OP_I_ADD, self.ty_u64, base, cj)
                    };
                    let byte = self.load_psb_u8(addr);
                    let placed = if j == 0 {
                        byte
                    } else {
                        let c = self.const_u32(8 * j);
                        self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, byte, c)
                    };
                    v = if j == 0 {
                        placed
                    } else {
                        self.op2(OP_BITWISE_OR, self.ty_u32, v, placed)
                    };
                }
                v
            }
        } else {
            let mut acc = self.const_u32(0);
            for j in 0..bytes as u32 {
                let (host, shift) = self.sub_dword_lane(guest_va, j, false);
                let dw = self.load_psb_u32(host);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, dw, shift);
                let byte = self.u32_and_const(sh, 0xFF);
                let placed = if j == 0 {
                    byte
                } else {
                    let c = self.const_u32(8 * j);
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, byte, c)
                };
                acc = self.op2(OP_BITWISE_OR, self.ty_u32, acc, placed);
            }
            acc
        };
        if signed {
            let c = self.const_u32(32 - 8 * bytes as u32);
            let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, acc, c);
            acc = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c);
        }
        acc
    }

    /// Byte-granular global store. Under `fast_codegen`, emits native 8-bit / 16-bit
    /// `PhysicalStorageBuffer` stores (`global_store_b8` / `global_store_b16`) instead of
    /// per-byte atomic AND/OR CAS spin loops, while handling odd addresses and 64 KiB page
    /// straddles cleanly.
    pub(super) fn store_sub_dword(&mut self, guest_va: u32, bytes: u8, val: u32) {
        if self.fast_codegen {
            if bytes == 1 {
                let host = self.translate_guest_va_store(guest_va);
                self.store_psb_u8(host, val);
                return;
            }
            if bytes == 2 {
                // Hoist `h0` before the alignment check (even addresses can never be `0xFFFF`, so
                // an even address is guaranteed to fit inside the same 64 KiB page; under sparse
                // VA `translate_sparse_va_sized(..., 2)` clamps odd `0x7FFF_FFFF` chunk-tail
                // stray stores to `chunk_base[0] + 0` so `h0 + 1` never overruns `chunk_buffer[c]`).
                let h0 = if self.sparse_va {
                    self.translate_sparse_va_sized(guest_va, 2)
                } else {
                    self.translate_guest_va_store(guest_va)
                };
                let lo = self.u64_lo(guest_va);
                let odd = self.u32_and_const(lo, 1);
                let c0 = self.const_u32(0);
                let even = self.op2(OP_I_EQUAL, self.ty_bool, odd, c0);
                let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[even, lbl_fast, lbl_slow]));
                self.body.push(inst(OP_LABEL, &[lbl_fast]));
                self.store_psb_u16(h0, val);
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_slow]));
                self.store_psb_u8(h0, val);
                let c1 = self.const_u64(1);
                let h1 = if self.sparse_va {
                    self.op2(OP_I_ADD, self.ty_u64, h0, c1)
                } else {
                    let va1 = self.op2(OP_I_ADD, self.ty_u64, guest_va, c1);
                    self.translate_guest_va_store(va1)
                };
                let c8 = self.const_u32(8);
                let hi_byte = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, val, c8);
                self.store_psb_u8(h1, hi_byte);
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_merge]));
                return;
            }
            if self.sparse_va {
                let base = self.translate_sparse_va_sized(guest_va, bytes as u32);
                for j in 0..bytes as u32 {
                    let host = if j == 0 {
                        base
                    } else {
                        let cj = self.const_u64(j as u64);
                        self.op2(OP_I_ADD, self.ty_u64, base, cj)
                    };
                    let byte_val = if j == 0 {
                        val
                    } else {
                        let cs = self.const_u32(8 * j);
                        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, val, cs)
                    };
                    self.store_psb_u8(host, byte_val);
                }
                return;
            }
            for j in 0..bytes as u32 {
                let va_j = if j == 0 {
                    guest_va
                } else {
                    let cj = self.const_u64(j as u64);
                    self.op2(OP_I_ADD, self.ty_u64, guest_va, cj)
                };
                let byte_val = if j == 0 {
                    val
                } else {
                    let cs = self.const_u32(8 * j);
                    self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, val, cs)
                };
                let host = self.translate_guest_va_store(va_j);
                self.store_psb_u8(host, byte_val);
            }
            return;
        }
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        for j in 0..bytes as u32 {
            let (host, shift) = self.sub_dword_lane(guest_va, j, true);
            let ptr = self.psb_u32_ptr(host);
            let byte = if j == 0 {
                self.u32_and_const(val, 0xFF)
            } else {
                let c = self.const_u32(8 * j);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, val, c);
                self.u32_and_const(sh, 0xFF)
            };
            let cff = self.const_u32(0xFF);
            let lane_mask = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, cff, shift);
            let keep = self.op1(OP_NOT, self.ty_u32, lane_mask);
            let placed = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, byte, shift);
            let _old_and = self.id();
            self.body.push(inst(
                OP_ATOMIC_AND,
                &[self.ty_u32, _old_and, ptr, c_dev, c_sem, keep],
            ));
            let _old_or = self.id();
            self.body.push(inst(
                OP_ATOMIC_OR,
                &[self.ty_u32, _old_or, ptr, c_dev, c_sem, placed],
            ));
        }
    }

    /// Typed `f32 -> f32` VOP1 semantics (no bitcast round-trips).
    fn valu1_f32(&mut self, op: VectorAlu1Op, f: u32, pc_bytes: u32) -> Option<u32> {
        let float_unary = |op: VectorAlu1Op| match op {
            VectorAlu1Op::FractF32 => Some(GLSL_FRACT),
            VectorAlu1Op::FloorF32 => Some(GLSL_FLOOR),
            VectorAlu1Op::CeilF32 => Some(GLSL_CEIL),
            VectorAlu1Op::TruncF32 => Some(GLSL_TRUNC),
            VectorAlu1Op::RndneF32 => Some(GLSL_ROUND_EVEN),
            VectorAlu1Op::ExpF32 => Some(GLSL_EXP2),
            VectorAlu1Op::LogF32 => Some(GLSL_LOG2),
            VectorAlu1Op::RsqF32 => Some(GLSL_INVERSE_SQRT),
            VectorAlu1Op::SinF32 => Some(GLSL_SIN),
            VectorAlu1Op::CosF32 => Some(GLSL_COS),
            _ => None,
        };
        if let Some(glsl_op) = float_unary(op) {
            // v_sin/v_cos take their argument in revolutions.
            let arg = if matches!(op, VectorAlu1Op::SinF32 | VectorAlu1Op::CosF32) {
                let two_pi = self.const_f32(std::f32::consts::TAU);
                self.op2(OP_F_MUL, self.ty_f32, f, two_pi)
            } else {
                f
            };
            let mut r = self.glsl(self.ty_f32, glsl_op, &[arg]);
            if op == VectorAlu1Op::FractF32 {
                // Hardware fract never returns 1.0: clamp to the largest float below 1.0
                // (NaN fails the ordered compare and propagates).
                let below_one = self.const_f32(f32::from_bits(0x3F7F_FFFF));
                let ge = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, r, below_one);
                r = self.select(self.ty_f32, ge, below_one, r);
            }
            self.emit_fp_verify(r, pc_bytes);
            return Some(r);
        }
        match op {
            VectorAlu1Op::RcpF32 => {
                let c1 = self.const_f32(1.0);
                let r = self.id();
                self.body.push(inst(OP_F_DIV, &[self.ty_f32, r, c1, f]));
                self.emit_fp_verify(r, pc_bytes);
                Some(r)
            }
            VectorAlu1Op::SqrtF32 => {
                let r = self.id();
                self.body.push(inst(
                    OP_EXT_INST,
                    &[self.ty_f32, r, self.glsl_ext, GLSL_SQRT, f],
                ));
                self.emit_fp_verify(r, pc_bytes);
                Some(r)
            }
            _ => None,
        }
    }

    /// Typed `u32 -> f32` VOP1 conversions returning a `ty_f32` SSA id directly.
    fn valu1_to_f32(&mut self, op: VectorAlu1Op, a: u32) -> Option<u32> {
        match op {
            VectorAlu1Op::CvtF32I32 => {
                let f = self.id();
                self.body.push(inst(OP_CONVERT_S_TO_F, &[self.ty_f32, f, a]));
                Some(f)
            }
            VectorAlu1Op::CvtF32U32 => {
                let f = self.id();
                self.body.push(inst(OP_CONVERT_U_TO_F, &[self.ty_f32, f, a]));
                Some(f)
            }
            VectorAlu1Op::CvtF32F16 => {
                let v2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[a]);
                let f = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, v2, 0]));
                Some(f)
            }
            VectorAlu1Op::CvtF32Ubyte0
            | VectorAlu1Op::CvtF32Ubyte1
            | VectorAlu1Op::CvtF32Ubyte2
            | VectorAlu1Op::CvtF32Ubyte3 => {
                let n = match op {
                    VectorAlu1Op::CvtF32Ubyte0 => 0,
                    VectorAlu1Op::CvtF32Ubyte1 => 1,
                    VectorAlu1Op::CvtF32Ubyte2 => 2,
                    _ => 3,
                };
                let c = self.const_u32(8 * n);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, a, c);
                let byte = self.u32_and_const(sh, 0xFF);
                Some(self.op1(OP_CONVERT_U_TO_F, self.ty_f32, byte))
            }
            _ => None,
        }
    }

    /// Typed `f32 -> u32` VOP1 conversions consuming a `ty_f32` SSA id directly.
    fn valu1_from_f32(&mut self, op: VectorAlu1Op, f: u32, vdst: u8) -> Option<u32> {
        match op {
            VectorAlu1Op::CvtU32F32 => {
                // Saturating NaN->0 conversion matching RDNA 2 v_cvt_u32_f32
                let f0 = self.const_f32(0.0);
                let fmax = self.const_f32(4_294_967_040.0); // largest f32 < 2^32
                let is_nan = self.id();
                self.body.push(inst(OP_IS_NAN, &[self.ty_bool, is_nan, f]));
                let is_le0 = self.id();
                self.body.push(inst(
                    OP_F_ORD_LESS_THAN_EQUAL,
                    &[self.ty_bool, is_le0, f, f0],
                ));
                let is_ge_max = self.id();
                self.body.push(inst(
                    OP_F_ORD_GREATER_THAN_EQUAL,
                    &[self.ty_bool, is_ge_max, f, fmax],
                ));
                let safe_f = self.id();
                self.body.push(inst(
                    OP_EXT_INST,
                    &[self.ty_f32, safe_f, self.glsl_ext, GLSL_NCLAMP, f, f0, fmax],
                ));
                let cvt = self.id();
                self.body
                    .push(inst(OP_CONVERT_F_TO_U, &[self.ty_u32, cvt, safe_f]));
                let c0 = self.const_u32(0);
                let cmax = self.const_u32(u32::MAX);
                let t1 = self.id();
                self.body
                    .push(inst(OP_SELECT, &[self.ty_u32, t1, is_ge_max, cmax, cvt]));
                let z_cond = self.id();
                self.body
                    .push(inst(OP_LOGICAL_OR, &[self.ty_bool, z_cond, is_nan, is_le0]));
                let u = self.id();
                self.body
                    .push(inst(OP_SELECT, &[self.ty_u32, u, z_cond, c0, t1]));
                Some(u)
            }
            VectorAlu1Op::CvtI32F32 => {
                // Saturating NaN->0 conversion matching RDNA 2 v_cvt_i32_f32
                let fmin = self.const_f32(-2_147_483_648.0);
                let fmax = self.const_f32(2_147_483_520.0);
                let is_nan = self.id();
                self.body.push(inst(OP_IS_NAN, &[self.ty_bool, is_nan, f]));
                let is_le_min = self.id();
                self.body.push(inst(
                    OP_F_ORD_LESS_THAN_EQUAL,
                    &[self.ty_bool, is_le_min, f, fmin],
                ));
                let is_ge_max = self.id();
                self.body.push(inst(
                    OP_F_ORD_GREATER_THAN_EQUAL,
                    &[self.ty_bool, is_ge_max, f, fmax],
                ));
                let safe_f = self.id();
                self.body.push(inst(
                    OP_EXT_INST,
                    &[
                        self.ty_f32,
                        safe_f,
                        self.glsl_ext,
                        GLSL_NCLAMP,
                        f,
                        fmin,
                        fmax,
                    ],
                ));
                let cvt = self.id();
                self.body
                    .push(inst(OP_CONVERT_F_TO_S, &[self.ty_u32, cvt, safe_f]));
                let c0 = self.const_u32(0);
                let cmin = self.const_u32(i32::MIN as u32);
                let cmax = self.const_u32(i32::MAX as u32);
                let t1 = self.id();
                self.body
                    .push(inst(OP_SELECT, &[self.ty_u32, t1, is_ge_max, cmax, cvt]));
                let t2 = self.id();
                self.body
                    .push(inst(OP_SELECT, &[self.ty_u32, t2, is_le_min, cmin, t1]));
                let u = self.id();
                self.body
                    .push(inst(OP_SELECT, &[self.ty_u32, u, is_nan, c0, t2]));
                Some(u)
            }
            VectorAlu1Op::CvtF16F32 => {
                // GFX10 16-bit results preserve the destination's high half.
                let f0 = self.const_f32(0.0);
                let v2 = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v2f32, v2, f, f0]));
                let packed = self.glsl(self.ty_u32, GLSL_PACK_HALF_2X16, &[v2]);
                let lo = self.u32_and_const(packed, 0xFFFF);
                let old = self.read_vgpr(vdst);
                let hi = self.u32_and_const(old, 0xFFFF_0000);
                Some(self.op2(OP_BITWISE_OR, self.ty_u32, hi, lo))
            }
            _ => None,
        }
    }

    /// Emit a legacy VOP1 / VOP3-VOP1 instruction keeping FP32 producers/consumers in `ty_f32`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_vop1_typed(
        &mut self,
        op: VectorAlu1Op,
        vdst: u8,
        src0: Operand,
        abs: bool,
        neg: bool,
        omod: u8,
        clamp: bool,
        pc_bytes: u32,
    ) {
        if op == VectorAlu1Op::MovB32
            && !abs
            && !neg
            && omod == 0
            && !clamp
            && self.ssa_active
            && let Operand::Vgpr(vs) = src0
            && let Some(&vvar) = self.vgpr_vars.get(&vs)
            && let Some(&slot) = self.ssa_vars.get(&vvar)
            && slot.u32_id.is_none()
            && let Some(fid) = slot.f32_id
        {
            self.write_vgpr_f32_masked(vdst, fid);
            return;
        }
        if matches!(
            op,
            VectorAlu1Op::FractF32
                | VectorAlu1Op::FloorF32
                | VectorAlu1Op::CeilF32
                | VectorAlu1Op::TruncF32
                | VectorAlu1Op::RndneF32
                | VectorAlu1Op::ExpF32
                | VectorAlu1Op::LogF32
                | VectorAlu1Op::RsqF32
                | VectorAlu1Op::SinF32
                | VectorAlu1Op::CosF32
                | VectorAlu1Op::RcpF32
                | VectorAlu1Op::SqrtF32
        ) {
            let fa = self.f32_src(src0, abs, neg);
            let fr = self.valu1_f32(op, fa, pc_bytes).expect("f32 op");
            let fr = self.finish_f32(fr, omod, clamp);
            self.write_vgpr_f32_masked(vdst, fr);
            return;
        }
        if matches!(
            op,
            VectorAlu1Op::CvtF32I32
                | VectorAlu1Op::CvtF32U32
                | VectorAlu1Op::CvtF32F16
                | VectorAlu1Op::CvtF32Ubyte0
                | VectorAlu1Op::CvtF32Ubyte1
                | VectorAlu1Op::CvtF32Ubyte2
                | VectorAlu1Op::CvtF32Ubyte3
        ) {
            let raw = self.read_operand_u32(src0);
            let a = self.apply_bit_mods(raw, abs, neg);
            let fr = self.valu1_to_f32(op, a).expect("u32->f32 op");
            let fr = self.finish_f32(fr, omod, clamp);
            self.write_vgpr_f32_masked(vdst, fr);
            return;
        }
        if matches!(
            op,
            VectorAlu1Op::CvtU32F32 | VectorAlu1Op::CvtI32F32 | VectorAlu1Op::CvtF16F32
        ) {
            let fa = self.f32_src(src0, abs, neg);
            let r = self.valu1_from_f32(op, fa, vdst).expect("f32->u32 op");
            let r = if omod != 0 || clamp {
                self.finish_f32_bits(r, omod, clamp)
            } else {
                r
            };
            self.write_vgpr_masked(vdst, r);
            return;
        }
        let raw = self.read_operand_u32(src0);
        let a = self.apply_bit_mods(raw, abs, neg);
        let r = self.valu1(op, a, vdst, pc_bytes);
        let r = if omod != 0 || clamp {
            self.finish_f32_bits(r, omod, clamp)
        } else {
            r
        };
        self.write_vgpr_masked(vdst, r);
    }

    /// Shared VOP1 semantics for the VOP1 and VOP3 encodings (`a` = raw 32-bit source).
    fn valu1(&mut self, op: VectorAlu1Op, a: u32, vdst: u8, pc_bytes: u32) -> u32 {
        if matches!(
            op,
            VectorAlu1Op::FractF32
                | VectorAlu1Op::FloorF32
                | VectorAlu1Op::CeilF32
                | VectorAlu1Op::TruncF32
                | VectorAlu1Op::RndneF32
                | VectorAlu1Op::ExpF32
                | VectorAlu1Op::LogF32
                | VectorAlu1Op::RsqF32
                | VectorAlu1Op::SinF32
                | VectorAlu1Op::CosF32
                | VectorAlu1Op::RcpF32
                | VectorAlu1Op::SqrtF32
        ) {
            let f = self.bitcast_f32(a);
            let r = self.valu1_f32(op, f, pc_bytes).expect("f32 op");
            return self.bitcast_u32(r);
        }
        if let Some(f) = self.valu1_to_f32(op, a) {
            return self.bitcast_u32(f);
        }
        if matches!(
            op,
            VectorAlu1Op::CvtU32F32 | VectorAlu1Op::CvtI32F32 | VectorAlu1Op::CvtF16F32
        ) {
            let f = self.bitcast_f32(a);
            return self.valu1_from_f32(op, f, vdst).expect("f32->u32 op");
        }
        match op {
            VectorAlu1Op::MovB32 => a,
            VectorAlu1Op::NotB32 => self.op1(OP_NOT, self.ty_u32, a),
            VectorAlu1Op::BfrevB32 => self.op1(OP_BIT_REVERSE, self.ty_u32, a),
            VectorAlu1Op::FfbhU32 => self.leading_zeros_or_neg1(a),
            // findILsb(0) == -1, matching v_ffbl_b32's 0xFFFFFFFF for a zero source.
            VectorAlu1Op::FfblB32 => self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[a]),
            other => unreachable!("{other:?} is lowered by the caller"),
        }
    }

    /// Typed `f32` VOP2 semantics (`op.is_f32()`), consuming and returning `ty_f32` SSA ids.
    pub(super) fn valu2_f32(
        &mut self,
        op: VectorAlu2Op,
        fa: u32,
        fb: u32,
        vdst: u8,
        pc_bytes: u32,
    ) -> u32 {
        let fr = match op {
            VectorAlu2Op::AddF32 => self.op2(OP_F_ADD, self.ty_f32, fa, fb),
            VectorAlu2Op::SubF32 => self.op2(OP_F_SUB, self.ty_f32, fa, fb),
            VectorAlu2Op::SubrevF32 => self.op2(OP_F_SUB, self.ty_f32, fb, fa),
            VectorAlu2Op::MulF32 => self.op2(OP_F_MUL, self.ty_f32, fa, fb),
            VectorAlu2Op::MulLegacyF32 => {
                // DX9 rule: 0 * anything (incl. Inf/NaN) = +0.
                let p = self.op2(OP_F_MUL, self.ty_f32, fa, fb);
                let f0 = self.const_f32(0.0);
                let az = self.op2(OP_F_ORD_EQUAL, self.ty_bool, fa, f0);
                let bz = self.op2(OP_F_ORD_EQUAL, self.ty_bool, fb, f0);
                let any = self.op2(OP_LOGICAL_OR, self.ty_bool, az, bz);
                self.select(self.ty_f32, any, f0, p)
            }
            VectorAlu2Op::FmacF32 => {
                let fd = self.read_vgpr_f32(vdst);
                self.glsl(self.ty_f32, GLSL_FMA, &[fa, fb, fd])
            }
            VectorAlu2Op::MinF32 => self.glsl(self.ty_f32, GLSL_NMIN, &[fa, fb]),
            VectorAlu2Op::MaxF32 => self.glsl(self.ty_f32, GLSL_NMAX, &[fa, fb]),
            other => unreachable!("{other:?} is not an f32 op"),
        };
        self.emit_fp_verify(fr, pc_bytes);
        fr
    }

    /// Shared VOP2 semantics for the VOP2 and VOP3 encodings. `mask` is the lane-mask
    /// selector of `v_cndmask_b32` (VCC in the VOP2 form).
    fn valu2(
        &mut self,
        op: VectorAlu2Op,
        a: u32,
        b: u32,
        vdst: u8,
        mask: Operand,
        pc_bytes: u32,
    ) -> u32 {
        if op.is_f32() {
            let fa = self.bitcast_f32(a);
            let fb = self.bitcast_f32(b);
            let fr = self.valu2_f32(op, fa, fb, vdst, pc_bytes);
            return self.bitcast_u32(fr);
        }
        let shift = |b: &mut Self, opcode, amount: u32, val: u32| {
            let sh = b.u32_and_const(amount, 31);
            b.op2(opcode, b.ty_u32, val, sh)
        };
        match op {
            VectorAlu2Op::AddNcU32 => self.op2(OP_I_ADD, self.ty_u32, a, b),
            VectorAlu2Op::SubNcU32 => self.op2(OP_I_SUB, self.ty_u32, a, b),
            VectorAlu2Op::SubrevNcU32 => self.op2(OP_I_SUB, self.ty_u32, b, a),
            VectorAlu2Op::AndB32 => self.op2(OP_BITWISE_AND, self.ty_u32, a, b),
            VectorAlu2Op::OrB32 => self.op2(OP_BITWISE_OR, self.ty_u32, a, b),
            VectorAlu2Op::XorB32 => self.op2(OP_BITWISE_XOR, self.ty_u32, a, b),
            // v_*rev_b32: dst = src1 <op> (src0 & 31)
            VectorAlu2Op::LshlrevB32 => shift(self, OP_SHIFT_LEFT_LOGICAL, a, b),
            VectorAlu2Op::LshrrevB32 => shift(self, OP_SHIFT_RIGHT_LOGICAL, a, b),
            VectorAlu2Op::AshrrevI32 => shift(self, OP_SHIFT_RIGHT_ARITHMETIC, a, b),
            VectorAlu2Op::MinI32 => self.glsl(self.ty_u32, GLSL_SMIN, &[a, b]),
            VectorAlu2Op::MaxI32 => self.glsl(self.ty_u32, GLSL_SMAX, &[a, b]),
            VectorAlu2Op::MinU32 => self.glsl(self.ty_u32, GLSL_UMIN, &[a, b]),
            VectorAlu2Op::MaxU32 => self.glsl(self.ty_u32, GLSL_UMAX, &[a, b]),
            VectorAlu2Op::MulU32U24 => {
                let a24 = self.u32_and_const(a, 0x00FF_FFFF);
                let b24 = self.u32_and_const(b, 0x00FF_FFFF);
                self.op2(OP_I_MUL, self.ty_u32, a24, b24)
            }
            VectorAlu2Op::MulI32I24 => {
                let c8 = self.const_u32(8);
                let au = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, a, c8);
                let a24 = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, au, c8);
                let bu = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b, c8);
                let b24 = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, bu, c8);
                self.op2(OP_I_MUL, self.ty_u32, a24, b24)
            }
            VectorAlu2Op::CndmaskB32 => {
                // RDNA 2 v_cndmask_b32: mask_bit ? src1 : src0
                let cond = self.emit_lane_mask_bit(mask);
                self.select(self.ty_u32, cond, b, a)
            }
            other => unreachable!("{other:?} is an f32 op"),
        }
    }

    /// Integer VOP3-only ops added in Milestone 2.
    fn valu3_int(&mut self, op: VectorAlu3Op, a: u32, b: u32, c: u32) -> u32 {
        match op {
            VectorAlu3Op::BfeU32 | VectorAlu3Op::BfeI32 => {
                let w = self.u32_and_const(c, 31);
                self.bfe(a, b, w, op == VectorAlu3Op::BfeI32)
            }
            VectorAlu3Op::BfiB32 => {
                let ab = self.op2(OP_BITWISE_AND, self.ty_u32, a, b);
                let na = self.op1(OP_NOT, self.ty_u32, a);
                let nac = self.op2(OP_BITWISE_AND, self.ty_u32, na, c);
                self.op2(OP_BITWISE_OR, self.ty_u32, ab, nac)
            }
            VectorAlu3Op::AlignbitB32 | VectorAlu3Op::AlignbyteB32 => {
                // ({src0, src1} >> shift)[31:0]
                let wide = self.pack_u64(b, a);
                let sh = if op == VectorAlu3Op::AlignbitB32 {
                    self.u32_and_const(c, 31)
                } else {
                    let bytes = self.u32_and_const(c, 3);
                    let c3 = self.const_u32(3);
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, bytes, c3)
                };
                let sh64 = self.zext64(sh);
                let r = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, wide, sh64);
                self.u64_lo(r)
            }
            VectorAlu3Op::MulHiU32 => self.mul_hi(a, b, false),
            VectorAlu3Op::MulHiI32 => self.mul_hi(a, b, true),
            VectorAlu3Op::Add3U32 => {
                let t = self.op2(OP_I_ADD, self.ty_u32, a, b);
                self.op2(OP_I_ADD, self.ty_u32, t, c)
            }
            VectorAlu3Op::LshlOrB32 => {
                let sh = self.u32_and_const(b, 31);
                let t = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, a, sh);
                self.op2(OP_BITWISE_OR, self.ty_u32, t, c)
            }
            VectorAlu3Op::AndOrB32 => {
                let t = self.op2(OP_BITWISE_AND, self.ty_u32, a, b);
                self.op2(OP_BITWISE_OR, self.ty_u32, t, c)
            }
            VectorAlu3Op::Or3B32 => {
                let t = self.op2(OP_BITWISE_OR, self.ty_u32, a, b);
                self.op2(OP_BITWISE_OR, self.ty_u32, t, c)
            }
            VectorAlu3Op::PermB32 => self.perm_b32(a, b, c),
            other => unreachable!("{other:?} is lowered inline"),
        }
    }

    /// `v_perm_b32`: each result byte selects from `{src0, src1}` by the matching `src2` byte
    /// (0-7 = byte, 8-11 = sign-replicate of bits 15/31/47/63, 12 = 0x00, >= 13 = 0xFF).
    fn perm_b32(&mut self, a: u32, b: u32, sel_word: u32) -> u32 {
        let data = self.pack_u64(b, a);
        let c0 = self.const_u32(0);
        let cff = self.const_u32(0xFF);
        let sign_of = |s: &mut Self, src: u32, bit: u32| {
            let c = s.const_u32(bit);
            let sh = s.op2(OP_SHIFT_RIGHT_LOGICAL, s.ty_u32, src, c);
            let one = s.u32_and_const(sh, 1);
            let set = s.u32_nonzero(one);
            s.select(s.ty_u32, set, cff, c0)
        };
        let signs = [
            sign_of(self, b, 15),
            sign_of(self, b, 31),
            sign_of(self, a, 15),
            sign_of(self, a, 31),
        ];
        let mut acc = c0;
        for i in 0..4u32 {
            let c_i = self.const_u32(8 * i);
            let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, sel_word, c_i);
            let sel = self.u32_and_const(sh, 0xFF);
            let idx = self.u32_and_const(sel, 7);
            let c3 = self.const_u32(3);
            let bit_off = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, idx, c3);
            let off64 = self.zext64(bit_off);
            let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, data, off64);
            let lo = self.u64_lo(shifted);
            let mut byte = self.u32_and_const(lo, 0xFF);
            // Evaluate from the highest selector class downwards.
            let c13 = self.const_u32(13);
            let ge13 = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, sel, c13);
            let c12 = self.const_u32(12);
            let is12 = self.op2(OP_I_EQUAL, self.ty_bool, sel, c12);
            let c8 = self.const_u32(8);
            let ge8 = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, sel, c8);
            let mut sign_byte = signs[3];
            for (k, &s) in signs.iter().enumerate().take(3).rev() {
                let ck = self.const_u32(8 + k as u32);
                let is_k = self.op2(OP_I_EQUAL, self.ty_bool, sel, ck);
                sign_byte = self.select(self.ty_u32, is_k, s, sign_byte);
            }
            byte = self.select(self.ty_u32, ge8, sign_byte, byte);
            byte = self.select(self.ty_u32, is12, c0, byte);
            byte = self.select(self.ty_u32, ge13, cff, byte);
            let placed = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, byte, c_i);
            acc = self.op2(OP_BITWISE_OR, self.ty_u32, acc, placed);
        }
        acc
    }

    fn emit_sop1_ext(
        &mut self,
        pc_bytes: u32,
        op: ScalarAlu1Op,
        sdst: ScalarDst,
        src0: Operand,
    ) -> Result<(), EmitError> {
        match op {
            ScalarAlu1Op::NotB32 => {
                let a = self.read_operand_u32(src0);
                let r = self.op1(OP_NOT, self.ty_u32, a);
                self.write_sdst_u32(sdst, r);
                if !self.skip_dead_scc {
                    let nz = self.u32_nonzero(r);
                    self.set_scc_from_bool(nz);
                }
            }
            ScalarAlu1Op::CmovB32 => {
                let a = self.read_operand_u32(src0);
                let old = self.read_sdst_u32(sdst);
                let scc = self.scc_is_set();
                let r = self.select(self.ty_u32, scc, a, old);
                self.write_sdst_u32(sdst, r);
            }
            ScalarAlu1Op::CmovB64 => {
                if self.split_u32_masks() && !self.wave32 {
                    let (a_lo, a_hi) = self.read_scalar64_pair(src0);
                    let (old_lo, old_hi) = self.read_sdst_pair(sdst);
                    let scc = self.scc_is_set();
                    let r_lo = self.select(self.ty_u32, scc, a_lo, old_lo);
                    let r_hi = self.select(self.ty_u32, scc, a_hi, old_hi);
                    self.write_scalar64_pair(sdst, r_lo, r_hi);
                } else {
                    let a = self.read_operand_u64(src0);
                    let old = self.read_sdst_u64(sdst);
                    let scc = self.scc_is_set();
                    let r = self.select(self.ty_u64, scc, a, old);
                    self.write_sdst_u64(sdst, r);
                }
            }
            ScalarAlu1Op::Bcnt1I32B32 => {
                let a = self.read_operand_u32(src0);
                let r = self.op1(OP_BIT_COUNT, self.ty_u32, a);
                self.write_sdst_u32(sdst, r);
                if !self.skip_dead_scc {
                    let nz = self.u32_nonzero(r);
                    self.set_scc_from_bool(nz);
                }
            }
            ScalarAlu1Op::Ff1I32B32 => {
                let a = self.read_operand_u32(src0);
                let r = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[a]);
                self.write_sdst_u32(sdst, r);
            }
            ScalarAlu1Op::Ff1I32B64 => {
                let (lo, hi) = if self.split_u32_masks() && !self.wave32 {
                    self.read_scalar64_pair(src0)
                } else {
                    let v = self.read_operand_u64(src0);
                    (self.u64_lo(v), self.u64_hi(v))
                };
                let lsb_lo = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[lo]);
                let lsb_hi = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[hi]);
                let c32 = self.const_u32(32);
                let hi_pos = self.op2(OP_I_ADD, self.ty_u32, lsb_hi, c32);
                let neg1 = self.const_u32(u32::MAX);
                let hi_nz = self.u32_nonzero(hi);
                let hi_res = self.select(self.ty_u32, hi_nz, hi_pos, neg1);
                let lo_nz = self.u32_nonzero(lo);
                let r = self.select(self.ty_u32, lo_nz, lsb_lo, hi_res);
                self.write_sdst_u32(sdst, r);
            }
            ScalarAlu1Op::FlbitI32B32 => {
                let a = self.read_operand_u32(src0);
                let r = self.leading_zeros_or_neg1(a);
                self.write_sdst_u32(sdst, r);
            }
            ScalarAlu1Op::BrevB32 => {
                let a = self.read_operand_u32(src0);
                let r = self.op1(OP_BIT_REVERSE, self.ty_u32, a);
                self.write_sdst_u32(sdst, r);
            }
            ScalarAlu1Op::SextI32I16 => {
                let a = self.read_operand_u32(src0);
                let c16 = self.const_u32(16);
                let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, a, c16);
                let r = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c16);
                self.write_sdst_u32(sdst, r);
            }
            ScalarAlu1Op::AbsI32 => {
                let a = self.read_operand_u32(src0);
                let r = self.glsl(self.ty_u32, GLSL_SABS, &[a]);
                self.write_sdst_u32(sdst, r);
                if !self.skip_dead_scc {
                    let nz = self.u32_nonzero(r);
                    self.set_scc_from_bool(nz);
                }
            }
            ScalarAlu1Op::AndN2SaveExecB64 | ScalarAlu1Op::XorSaveExecB64 => {
                if self.split_u32_masks() && !self.wave32 {
                    let (old_lo, old_hi) = self.load_exec_pair();
                    let (src_lo, src_hi) = self.read_scalar64_pair(src0);
                    self.write_scalar64_pair(sdst, old_lo, old_hi);
                    let (new_lo, new_hi) = if op == ScalarAlu1Op::AndN2SaveExecB64 {
                        // EXEC = S0 & ~EXEC
                        let inv_lo = self.op1(OP_NOT, self.ty_u32, old_lo);
                        let inv_hi = self.op1(OP_NOT, self.ty_u32, old_hi);
                        (
                            self.op2(OP_BITWISE_AND, self.ty_u32, src_lo, inv_lo),
                            self.op2(OP_BITWISE_AND, self.ty_u32, src_hi, inv_hi),
                        )
                    } else {
                        (
                            self.op2(OP_BITWISE_XOR, self.ty_u32, src_lo, old_lo),
                            self.op2(OP_BITWISE_XOR, self.ty_u32, src_hi, old_hi),
                        )
                    };
                    self.set_exec_pair(new_lo, new_hi);
                    self.set_scc_nonzero_pair(new_lo, new_hi);
                } else {
                    let old_exec = self.load_exec_effective();
                    let src = self.read_operand_u64(src0);
                    self.write_sdst_u64(sdst, old_exec);
                    let new_exec = if op == ScalarAlu1Op::AndN2SaveExecB64 {
                        // EXEC = S0 & ~EXEC
                        let inv = self.op1(OP_NOT, self.ty_u64, old_exec);
                        self.op2(OP_BITWISE_AND, self.ty_u64, src, inv)
                    } else {
                        self.op2(OP_BITWISE_XOR, self.ty_u64, src, old_exec)
                    };
                    let new_exec = self.mask_exec_for_wave(new_exec);
                    self.set_exec(new_exec);
                    self.set_scc_nonzero_u64(new_exec);
                }
            }
            // s_getpc_b64 = guest VA of the next instruction; it needs the shader's code VA
            // (`CompileOptions::code_va`), which only the runtime knows.
            ScalarAlu1Op::GetPcB64 if self.opts.code_va.is_some() => {
                let va = self.opts.code_va.unwrap_or(0) + pc_bytes as u64 + 4;
                if self.split_u32_masks() && !self.wave32 {
                    let lo = self.const_u32(va as u32);
                    let hi = self.const_u32((va >> 32) as u32);
                    self.write_scalar64_pair(sdst, lo, hi);
                } else {
                    let c = self.const_u64(va);
                    self.write_sdst_u64(sdst, c);
                }
            }
            ScalarAlu1Op::GetPcB64 | ScalarAlu1Op::SetPcB64 | ScalarAlu1Op::SwapPcB64 => {
                // PC-relative / indirect control flow cannot be expressed in the structured
                // block state machine.
                return Err(unimplemented(pc_bytes, &Inst::Sop1 { op, sdst, src0 }));
            }
            other => unreachable!("{other:?} is lowered inline"),
        }
        Ok(())
    }

    fn emit_sop2_ext(&mut self, op: ScalarAlu2Op, sdst: ScalarDst, src0: Operand, src1: Operand) {
        use ScalarAlu2Op::*;
        match op {
            Andn2B64 | Orn2B64 | NandB64 | NorB64 | XnorB64 => {
                if self.split_u32_masks() && !self.wave32 {
                    let (a_lo, a_hi) = self.read_scalar64_pair(src0);
                    let (b_lo, b_hi) = self.read_scalar64_pair(src1);
                    let apply = |s: &mut Self, a: u32, b: u32| match op {
                        Andn2B64 => {
                            let nb = s.op1(OP_NOT, s.ty_u32, b);
                            s.op2(OP_BITWISE_AND, s.ty_u32, a, nb)
                        }
                        Orn2B64 => {
                            let nb = s.op1(OP_NOT, s.ty_u32, b);
                            s.op2(OP_BITWISE_OR, s.ty_u32, a, nb)
                        }
                        NandB64 => {
                            let t = s.op2(OP_BITWISE_AND, s.ty_u32, a, b);
                            s.op1(OP_NOT, s.ty_u32, t)
                        }
                        NorB64 => {
                            let t = s.op2(OP_BITWISE_OR, s.ty_u32, a, b);
                            s.op1(OP_NOT, s.ty_u32, t)
                        }
                        _ => {
                            let t = s.op2(OP_BITWISE_XOR, s.ty_u32, a, b);
                            s.op1(OP_NOT, s.ty_u32, t)
                        }
                    };
                    let r_lo = apply(self, a_lo, b_lo);
                    let r_hi = apply(self, a_hi, b_hi);
                    self.write_scalar64_pair(sdst, r_lo, r_hi);
                    self.set_scc_nonzero_pair(r_lo, r_hi);
                } else {
                    let a = self.read_operand_u64(src0);
                    let b = self.read_operand_u64(src1);
                    let r = match op {
                        Andn2B64 => {
                            let nb = self.op1(OP_NOT, self.ty_u64, b);
                            self.op2(OP_BITWISE_AND, self.ty_u64, a, nb)
                        }
                        Orn2B64 => {
                            let nb = self.op1(OP_NOT, self.ty_u64, b);
                            self.op2(OP_BITWISE_OR, self.ty_u64, a, nb)
                        }
                        NandB64 => {
                            let t = self.op2(OP_BITWISE_AND, self.ty_u64, a, b);
                            self.op1(OP_NOT, self.ty_u64, t)
                        }
                        NorB64 => {
                            let t = self.op2(OP_BITWISE_OR, self.ty_u64, a, b);
                            self.op1(OP_NOT, self.ty_u64, t)
                        }
                        _ => {
                            let t = self.op2(OP_BITWISE_XOR, self.ty_u64, a, b);
                            self.op1(OP_NOT, self.ty_u64, t)
                        }
                    };
                    self.write_sdst_u64(sdst, r);
                    self.set_scc_nonzero_u64(r);
                }
            }
            LshlB64 | LshrB64 | AshrI64 => {
                let a = self.read_operand_u64(src0);
                let b = self.read_operand_u32(src1);
                let sh = self.u32_and_const(b, 63);
                let sh64 = self.zext64(sh);
                let opcode = match op {
                    LshlB64 => OP_SHIFT_LEFT_LOGICAL,
                    LshrB64 => OP_SHIFT_RIGHT_LOGICAL,
                    _ => OP_SHIFT_RIGHT_ARITHMETIC,
                };
                let r = self.op2(opcode, self.ty_u64, a, sh64);
                self.write_sdst_u64(sdst, r);
                self.set_scc_nonzero_u64(r);
            }
            _ => {
                let a = self.read_operand_u32(src0);
                let b = self.read_operand_u32(src1);
                let (r, scc): (u32, Option<u32>) = match op {
                    SubbU32 => {
                        // D = S0 - S1 - SCC; SCC = borrow (S1 + SCC > S0, 64-bit compare)
                        let scc = self.scc_as_u32();
                        let t = self.op2(OP_I_SUB, self.ty_u32, a, b);
                        let r = self.op2(OP_I_SUB, self.ty_u32, t, scc);
                        let borrow = if self.skip_dead_scc {
                            None
                        } else {
                            let a64 = self.zext64(a);
                            let b64 = self.zext64(b);
                            let s64 = self.zext64(scc);
                            let need = self.op2(OP_I_ADD, self.ty_u64, b64, s64);
                            Some(self.op2(OP_U_GREATER_THAN, self.ty_bool, need, a64))
                        };
                        (r, borrow)
                    }
                    // SCC = 1 when S0 is the selected value.
                    MinI32 => {
                        let r = self.glsl(self.ty_u32, GLSL_SMIN, &[a, b]);
                        let c = (!self.skip_dead_scc).then(|| self.op2(OP_S_LESS_THAN, self.ty_bool, a, b));
                        (r, c)
                    }
                    MinU32 => {
                        let r = self.glsl(self.ty_u32, GLSL_UMIN, &[a, b]);
                        let c = (!self.skip_dead_scc).then(|| self.op2(OP_U_LESS_THAN, self.ty_bool, a, b));
                        (r, c)
                    }
                    MaxI32 => {
                        let r = self.glsl(self.ty_u32, GLSL_SMAX, &[a, b]);
                        let c = (!self.skip_dead_scc).then(|| self.op2(OP_S_GREATER_THAN, self.ty_bool, a, b));
                        (r, c)
                    }
                    MaxU32 => {
                        let r = self.glsl(self.ty_u32, GLSL_UMAX, &[a, b]);
                        let c = (!self.skip_dead_scc).then(|| self.op2(OP_U_GREATER_THAN, self.ty_bool, a, b));
                        (r, c)
                    }
                    Andn2B32 | Orn2B32 => {
                        let nb = self.op1(OP_NOT, self.ty_u32, b);
                        let opcode = if op == Andn2B32 {
                            OP_BITWISE_AND
                        } else {
                            OP_BITWISE_OR
                        };
                        let r = self.op2(opcode, self.ty_u32, a, nb);
                        let c = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                        (r, c)
                    }
                    BfeU32 | BfeI32 => {
                        // S1[4:0] = offset, S1[22:16] = width
                        let c16 = self.const_u32(16);
                        let wsh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, b, c16);
                        let w = self.u32_and_const(wsh, 0x7F);
                        let r = self.bfe(a, b, w, op == BfeI32);
                        let c = (!self.skip_dead_scc).then(|| self.u32_nonzero(r));
                        (r, c)
                    }
                    BfmB32 => {
                        let c1 = self.const_u32(1);
                        let w = self.u32_and_const(a, 31);
                        let bit = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, w);
                        let m = self.op2(OP_I_SUB, self.ty_u32, bit, c1);
                        let off = self.u32_and_const(b, 31);
                        (self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, m, off), None)
                    }
                    MulHiU32 => (self.mul_hi(a, b, false), None),
                    MulHiI32 => (self.mul_hi(a, b, true), None),
                    other => unreachable!("{other:?} is lowered inline"),
                };
                self.write_sdst_u32(sdst, r);
                if let Some(cond) = scc {
                    self.set_scc_from_bool(cond);
                }
            }
        }
    }

    fn emit_sopk(&mut self, op: ScalarKOp, sdst: ScalarDst, simm16: i16) {
        let imm = self.const_u32(simm16 as i32 as u32);
        match op {
            ScalarKOp::CmovkI32 => {
                let old = self.read_sdst_u32(sdst);
                let scc = self.scc_is_set();
                let r = self.select(self.ty_u32, scc, imm, old);
                self.write_sdst_u32(sdst, r);
            }
            ScalarKOp::AddkI32 => {
                // D = D + sext(imm16); SCC = signed overflow
                let old = self.read_sdst_u32(sdst);
                let r = self.op2(OP_I_ADD, self.ty_u32, old, imm);
                self.write_sdst_u32(sdst, r);
                if !self.skip_dead_scc {
                    let xa = self.op2(OP_BITWISE_XOR, self.ty_u32, old, r);
                    let xb = self.op2(OP_BITWISE_XOR, self.ty_u32, imm, r);
                    let ov = self.op2(OP_BITWISE_AND, self.ty_u32, xa, xb);
                    let c31 = self.const_u32(31);
                    let bit = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, ov, c31);
                    let cond = self.u32_nonzero(bit);
                    self.set_scc_from_bool(cond);
                }
            }
            ScalarKOp::MulkI32 => {
                let old = self.read_sdst_u32(sdst);
                let r = self.op2(OP_I_MUL, self.ty_u32, old, imm);
                self.write_sdst_u32(sdst, r);
            }
            ScalarKOp::WaitcntVscnt | ScalarKOp::WaitcntVmcnt | ScalarKOp::WaitcntLgkmcnt => {}
            other => unreachable!("{other:?} is lowered by emit_inst_ext"),
        }
    }

    /// Carry-chain ops: 32-bit result per lane plus a 64-lane carry/borrow ballot in `sdst`.
    fn emit_vop_carry(
        &mut self,
        op: VectorCarryOp,
        vdst: u8,
        sdst: ScalarDst,
        src0: Operand,
        src1: Operand,
        carry_in: Option<Operand>,
    ) {
        let a = self.read_operand_u32(src0);
        let b = self.read_operand_u32(src1);
        let ci = match carry_in {
            Some(o) => {
                let bit = self.emit_lane_mask_bit(o);
                let c1 = self.const_u32(1);
                let c0 = self.const_u32(0);
                self.select(self.ty_u32, bit, c1, c0)
            }
            None => self.const_u32(0),
        };
        let a64 = self.zext64(a);
        let b64 = self.zext64(b);
        let ci64 = self.zext64(ci);
        let (r, carry) = match op {
            VectorCarryOp::AddCoU32 | VectorCarryOp::AddCoCiU32 => {
                let ab = self.op2(OP_I_ADD, self.ty_u64, a64, b64);
                let sum = self.op2(OP_I_ADD, self.ty_u64, ab, ci64);
                let r = self.u64_lo(sum);
                let hi = self.u64_hi(sum);
                (r, self.u32_nonzero(hi))
            }
            VectorCarryOp::SubCoU32 | VectorCarryOp::SubCoCiU32 => {
                let t = self.op2(OP_I_SUB, self.ty_u32, a, b);
                let r = self.op2(OP_I_SUB, self.ty_u32, t, ci);
                let need = self.op2(OP_I_ADD, self.ty_u64, b64, ci64);
                (r, self.op2(OP_U_GREATER_THAN, self.ty_bool, need, a64))
            }
            VectorCarryOp::SubrevCoU32 | VectorCarryOp::SubrevCoCiU32 => {
                let t = self.op2(OP_I_SUB, self.ty_u32, b, a);
                let r = self.op2(OP_I_SUB, self.ty_u32, t, ci);
                let need = self.op2(OP_I_ADD, self.ty_u64, a64, ci64);
                (r, self.op2(OP_U_GREATER_THAN, self.ty_bool, need, b64))
            }
        };
        // Inactive lanes contribute 0 to the carry mask.
        let active = self.emit_lane_active();
        let pred = self.op2(OP_LOGICAL_AND, self.ty_bool, active, carry);
        self.emit_ballot_to_dst(sdst, pred);
        self.write_vgpr_masked(vdst, r);
    }

    /// `v_permlane16_b32` / `v_permlanex16_b32`: per 16-lane row, lane `i` reads
    /// `src0[row + sel(i)]` (x16: from the other row of each 32-lane half), where `sel(i)` is
    /// nibble `i` of `{src2, src1}`.
    #[allow(clippy::too_many_arguments)]
    fn emit_permlane(
        &mut self,
        op: PermlaneOp,
        vdst: u8,
        src0: Operand,
        src1: Operand,
        src2: Operand,
        fi: bool,
        bound_ctrl: bool,
    ) {
        let val = self.read_operand_u32(src0);
        let sel_lo = self.read_operand_u32(src1);
        let sel_hi = self.read_operand_u32(src2);
        let lane = self.val_lane_id;
        let i = self.u32_and_const(lane, 15);
        let c8 = self.const_u32(8);
        let upper = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, i, c8);
        let word = self.select(self.ty_u32, upper, sel_hi, sel_lo);
        let i7 = self.u32_and_const(i, 7);
        let c2 = self.const_u32(2);
        let nib_shift = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, i7, c2);
        let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, word, nib_shift);
        let sel = self.u32_and_const(shifted, 0xF);
        let row = self.u32_and_const(lane, !15u32);
        let row = if op == PermlaneOp::Permlanex16B32 {
            let c16 = self.const_u32(16);
            self.op2(OP_BITWISE_XOR, self.ty_u32, row, c16)
        } else {
            row
        };
        let src_lane = self.op2(OP_BITWISE_OR, self.ty_u32, row, sel);
        let shuffled = self.shuffle(val, src_lane);
        let r = if fi {
            shuffled
        } else {
            let src_active = if self.u32_masks() {
                let exec32 = self.load_exec_u32();
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, exec32, src_lane);
                let bit = self.u32_and_const(sh, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            } else if self.split_u32_masks() {
                let (lo, hi) = self.load_exec_pair();
                let c32 = self.const_u32(32);
                let in_hi = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, src_lane, c32);
                let word = self.select(self.ty_u32, in_hi, hi, lo);
                let bit_pos = self.u32_and_const(src_lane, 31);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, word, bit_pos);
                let bit = self.u32_and_const(sh, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            } else {
                let exec = self.load_exec_u64();
                let src64 = self.zext64(src_lane);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, exec, src64);
                let c1 = self.const_u64(1);
                let bit = self.op2(OP_BITWISE_AND, self.ty_u64, sh, c1);
                let c0 = self.const_u64(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            };
            let fallback = if bound_ctrl {
                self.const_u32(0)
            } else {
                self.read_vgpr(vdst)
            };
            self.select(self.ty_u32, src_active, shuffled, fallback)
        };
        self.write_vgpr_masked(vdst, r);
    }

    /// Compute the uniform 64-bit guest base address for a `Smem` load (`s_load_*` or `s_buffer_load_*`).
    pub(super) fn smem_raw_base_uniform(&mut self, is_buffer: bool, sbase: u8) -> u32 {
        let base = if is_buffer {
            self.buffer_desc_base(sbase)
        } else {
            let lo = self.read_sgpr(sbase);
            let hi = self.read_sgpr(sbase.wrapping_add(1));
            self.pack_u64(lo, hi)
        };
        if self.fast_codegen && !self.single_lane && !self.in_lifted_callback {
            let lo = self.u64_lo(base);
            let hi = self.u64_hi(base);
            let u_lo = self.subgroup_broadcast_first_u32(lo);
            let u_hi = self.subgroup_broadcast_first_u32(hi);
            self.pack_u64(u_lo, u_hi)
        } else {
            base
        }
    }

    fn write_smem_dst(&mut self, sdst: ScalarDst, n: u32, vals: Vec<u32>) {
        match sdst {
            ScalarDst::Sgpr(s) => {
                for (k, v) in vals.into_iter().enumerate() {
                    self.write_sgpr(s.wrapping_add(k as u8), v);
                }
            }
            _ if n == 1 => self.write_sdst_u32(sdst, vals[0]),
            _ => {
                if self.split_u32_masks() {
                    self.write_scalar64_pair(sdst, vals[0], vals[1]);
                } else {
                    let v64 = self.pack_u64(vals[0], vals[1]);
                    self.write_sdst_u64(sdst, v64);
                }
            }
        }
    }

    /// `s_load_dword{,x2,x4,x8,x16}` through `PhysicalStorageBuffer64` (page-table translated
    /// when `use_page_table` is set, reusing loop-preheader or intra-BB hoisted translations
    /// whenever available). Scalar loads ignore EXEC.
    #[allow(clippy::too_many_arguments)]
    fn emit_smem(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: SmemOp,
        sdst: ScalarDst,
        sbase: u8,
        soffset: Option<Operand>,
        offset: i32,
        glc: bool,
    ) -> Result<(), EmitError> {
        let n = op.dwords() as u32;
        // One dword can go to any scalar destination (M0 / VCC / EXEC halves); two only to
        // the VCC / EXEC pairs.
        let wide_special =
            (matches!(sdst, ScalarDst::VccLo | ScalarDst::ExecLo) && n <= 2) || n == 1;
        if !(matches!(sdst, ScalarDst::Sgpr(_) | ScalarDst::Null) || wide_special) {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        if sdst == ScalarDst::Null {
            return Ok(());
        }
        // Fast path 0: member already prefetched in its anchor's single `if (fits)` diamond
        // (0 labels, 0 PT lookups, keeps intra-BB SSA active).
        if let Some(inst_idx) = self.cur_inst_idx
            && let Some(vals) = self.bb_smem_prefetched.remove(&inst_idx)
        {
            self.write_smem_dst(sdst, n, vals);
            return Ok(());
        }
        let ro = self.fast_codegen && !glc;

        // Fast path 1: loop-preheader hoisted `sbase` translation (0 page-table lookups in loop!).
        // Skip for standalone 1-dword loads (`n == 1`): 4B-aligned single dwords never straddle
        // 64 KiB pages, so falling through to 0-label `load_guest_dwords_mode(addr, 1, ro)` avoids
        // a 3-label `if (fits)` diamond and keeps intra-BB SSA active.
        if self.fast_codegen
            && self.opts.use_page_table
            && !crate::legacy_bda()
            && n > 1
            && offset >= 0
            && (offset & 3) == 0
            && let Some(&hoisted) = self.loop_smem_bases.get(&(op.is_buffer(), sbase))
        {
            let const_soff = match soffset {
                None | Some(Operand::Null) => Some(0u32),
                Some(Operand::InlineInt(v)) if v >= 0 => Some(v as u32),
                Some(Operand::Literal(v)) => Some(v),
                _ => None,
            };
            if let Some(so_c) = const_soff {
                let total_off = (offset as u64).saturating_add(so_c as u64);
                let end_bytes = total_off.saturating_add(4 * n as u64);
                if end_bytes <= 0x40_0000 {
                    let c_end = self.const_u32(end_bytes as u32);
                    let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, hoisted.avail_bytes, c_end);
                    let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

                    self.body.push(inst(OP_LABEL, &[lbl_fast]));
                    let host_unaligned = if total_off == 0 {
                        hoisted.host_base
                    } else {
                        let c = self.const_u64(total_off);
                        self.op2(OP_I_ADD, self.ty_u64, hoisted.host_base, c)
                    };
                    let align = self.const_u64(!3u64);
                    let host = self.op2(OP_BITWISE_AND, self.ty_u64, host_unaligned, align);
                    let fast_vals = self.load_psb_dwords_direct_mode(host, n, ro);
                    self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                    self.body.push(inst(OP_LABEL, &[lbl_slow]));
                    let va_unaligned = if total_off == 0 {
                        hoisted.raw_base
                    } else {
                        let c = self.const_u64(total_off);
                        self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, c)
                    };
                    let va = self.op2(OP_BITWISE_AND, self.ty_u64, va_unaligned, align);
                    let slow_vals = self.call_fallback_load_dwords(va, n, ro);
                    let pred_slow = self.current_block_label();
                    self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                    self.body.push(inst(OP_LABEL, &[lbl_merge]));
                    let mut vals = Vec::with_capacity(n as usize);
                    for (fv, sv) in fast_vals.into_iter().zip(slow_vals) {
                        let r = self.id();
                        self.body.push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, pred_slow]));
                        vals.push(r);
                    }
                    self.write_smem_dst(sdst, n, vals);
                    return Ok(());
                }
            } else if let Some(o) = soffset
                && (offset as u32) <= 0x10_0000
            {
                let mut so = self.read_operand_u32(o);
                if !self.single_lane && !self.in_lifted_callback {
                    so = self.subgroup_broadcast_first_u32(so);
                }
                let c_lim = self.const_u32(0x40_0000 - offset as u32 - 4 * n);
                let no_wrap = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, so, c_lim);
                let delta32 = if offset == 0 {
                    so
                } else {
                    let c_o = self.const_u32(offset as u32);
                    self.op2(OP_I_ADD, self.ty_u32, so, c_o)
                };
                let c_4n = self.const_u32(4 * n);
                let end32 = self.op2(OP_I_ADD, self.ty_u32, delta32, c_4n);
                let in_span = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, hoisted.avail_bytes, end32);
                let fits = self.op2(OP_LOGICAL_AND, self.ty_bool, no_wrap, in_span);
                let align = self.const_u64(!3u64);

                let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body.push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

                self.body.push(inst(OP_LABEL, &[lbl_fast]));
                let delta64 = self.zext64(delta32);
                let host_un = self.op2(OP_I_ADD, self.ty_u64, hoisted.host_base, delta64);
                let host = self.op2(OP_BITWISE_AND, self.ty_u64, host_un, align);
                let fast_vals = self.load_psb_dwords_direct_mode(host, n, ro);
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_slow]));
                let so64 = self.zext64(so);
                let c_off = self.const_u64(offset as i64 as u64);
                let va0 = self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, c_off);
                let va1 = self.op2(OP_I_ADD, self.ty_u64, va0, so64);
                let va = self.op2(OP_BITWISE_AND, self.ty_u64, va1, align);
                let slow_vals = self.call_fallback_load_dwords(va, n, ro);
                let pred_slow = self.current_block_label();
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_merge]));
                let mut vals = Vec::with_capacity(n as usize);
                for (fv, sv) in fast_vals.into_iter().zip(slow_vals) {
                    let r = self.id();
                    self.body.push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, pred_slow]));
                    vals.push(r);
                }
                self.write_smem_dst(sdst, n, vals);
                return Ok(());
            }
        }

        // Fast path 2: intra-BB shared-base `Smem` segment plan (hoists 1 PT lookup + 1 `if (fits)`
        // diamond at the Anchor, prefetching all safe read-only `!glc` members into `OpPhi` values
        // so later non-adjacent members emit 0 labels).
        if let Some(inst_idx) = self.cur_inst_idx
            && let Some(plan) = self.bb_smem_plan.get(&inst_idx).cloned()
        {
            let (span_entry, prefetch_members) = match plan {
                SmemSegPlan::Anchor { seg_id, min_off, span_bytes, members } => {
                    let mut anchor_va = self.smem_raw_base_uniform(op.is_buffer(), sbase);
                    if let Some(o) = soffset {
                        let mut so = self.read_operand_u32(o);
                        if !self.single_lane && !self.in_lifted_callback {
                            so = self.subgroup_broadcast_first_u32(so);
                        }
                        let so64 = self.zext64(so);
                        anchor_va = self.op2(OP_I_ADD, self.ty_u64, anchor_va, so64);
                    }
                    let align = self.const_u64(!3u64);
                    anchor_va = self.op2(OP_BITWISE_AND, self.ty_u64, anchor_va, align);
                    if min_off != 0 {
                        let c_min = self.const_u64(min_off as i64 as u64);
                        anchor_va = self.op2(OP_I_ADD, self.ty_u64, anchor_va, c_min);
                    }
                    let (lo_page, avail_bytes, off32) = self.page_entry_with_run(anchor_va);
                    let off64 = self.zext64(off32);
                    let anchor_host = self.op2(OP_I_ADD, self.ty_u64, lo_page, off64);
                    let c_span = self.const_u32(span_bytes);
                    let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, avail_bytes, c_span);
                    let entry = BbSmemSpan { anchor_va, anchor_host, min_off, fits };
                    self.bb_smem_live.insert(seg_id, entry);
                    (Some(entry), members)
                }
                SmemSegPlan::Member { seg_id } => {
                    (self.bb_smem_live.get(&seg_id).copied(), Vec::new())
                }
            };
            if let Some(sp) = span_entry {
                let delta = (offset as i64 - sp.min_off as i64) as u64;
                let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body.push(inst(OP_BRANCH_CONDITIONAL, &[sp.fits, lbl_fast, lbl_slow]));

                self.body.push(inst(OP_LABEL, &[lbl_fast]));
                let host = if delta == 0 {
                    sp.anchor_host
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, sp.anchor_host, c_d)
                };
                let fast_vals = self.load_psb_dwords_direct_mode(host, n, ro);
                let mut fast_extra: Vec<Vec<u32>> = Vec::with_capacity(prefetch_members.len());
                for m in &prefetch_members {
                    let md = (m.offset as i64 - sp.min_off as i64) as u64;
                    let mhost = if md == 0 {
                        sp.anchor_host
                    } else {
                        let c_d = self.const_u64(md);
                        self.op2(OP_I_ADD, self.ty_u64, sp.anchor_host, c_d)
                    };
                    fast_extra.push(self.load_psb_dwords_direct_mode(mhost, m.dwords, true));
                }
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_slow]));
                let va = if delta == 0 {
                    sp.anchor_va
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, sp.anchor_va, c_d)
                };
                let slow_vals = self.call_fallback_load_dwords(va, n, ro);
                let mut slow_extra: Vec<Vec<u32>> = Vec::with_capacity(prefetch_members.len());
                for m in &prefetch_members {
                    let md = (m.offset as i64 - sp.min_off as i64) as u64;
                    let mva = if md == 0 {
                        sp.anchor_va
                    } else {
                        let c_d = self.const_u64(md);
                        self.op2(OP_I_ADD, self.ty_u64, sp.anchor_va, c_d)
                    };
                    slow_extra.push(self.call_fallback_load_dwords(mva, m.dwords, true));
                }
                let pred_slow = self.current_block_label();
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));

                self.body.push(inst(OP_LABEL, &[lbl_merge]));
                let mut vals = Vec::with_capacity(n as usize);
                for (fv, sv) in fast_vals.into_iter().zip(slow_vals) {
                    let r = self.id();
                    self.body.push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, pred_slow]));
                    vals.push(r);
                }
                for (m, (fvs, svs)) in prefetch_members
                    .iter()
                    .zip(fast_extra.into_iter().zip(slow_extra))
                {
                    let mut mvals = Vec::with_capacity(m.dwords as usize);
                    for (fv, sv) in fvs.into_iter().zip(svs) {
                        let r = self.id();
                        self.body.push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, pred_slow]));
                        mvals.push(r);
                    }
                    self.bb_smem_prefetched.insert(m.idx, mvals);
                }
                self.write_smem_dst(sdst, n, vals);
                return Ok(());
            }
        }

        let base = if op.is_buffer() {
            // s_buffer_load_*: base address from the 128-bit buffer descriptor.
            self.buffer_desc_base(sbase)
        } else {
            let lo = self.read_sgpr(sbase);
            let hi = self.read_sgpr(sbase.wrapping_add(1));
            self.pack_u64(lo, hi)
        };
        let c_off = self.const_u64(offset as i64 as u64);
        let mut addr = self.op2(OP_I_ADD, self.ty_u64, base, c_off);
        if let Some(o) = soffset {
            let so = self.read_operand_u32(o);
            let so64 = self.zext64(so);
            addr = self.op2(OP_I_ADD, self.ty_u64, addr, so64);
        }
        let align = self.const_u64(!3u64);
        let mut addr = self.op2(OP_BITWISE_AND, self.ty_u64, addr, align);
        if self.fast_codegen && !self.single_lane && !self.in_lifted_callback {
            // Hardware `s_load_*` / `s_buffer_load_*` addresses are derived purely from SGPRs
            // and are wave-uniform; proving uniformity keeps both the page-table lookup and
            // payload load in the scalar unit (`s_load_b64` + `s_load_b128/b256`) instead of
            // falling back to 64-lane `global_load_*`.
            let lo = self.u64_lo(addr);
            let hi = self.u64_hi(addr);
            let u_lo = self.subgroup_broadcast_first_u32(lo);
            let u_hi = self.subgroup_broadcast_first_u32(hi);
            addr = self.pack_u64(u_lo, u_hi);
        }
        let vals = self.load_guest_dwords_mode(addr, n, ro);
        self.write_smem_dst(sdst, n, vals);
        Ok(())
    }

    /// Bounds-checked LDS dword access (store when `store_val` is set, else load into `load_dst`).
    fn lds_access(&mut self, dw_idx: u32, store_val: Option<u32>, load_dst: Option<u8>) {
        let active = self.emit_lane_active();
        let c_max = self.const_u32(self.lds_dwords);
        let in_bounds = self.op2(OP_U_LESS_THAN, self.ty_bool, dw_idx, c_max);
        let do_lds = self.op2(OP_LOGICAL_AND, self.ty_bool, active, in_bounds);
        let lbl_do = self.id();
        let lbl_oob = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[do_lds, lbl_do, lbl_oob]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_wg_u32, ptr, self.var_lds, dw_idx],
        ));
        if let Some(v) = store_val {
            self.body.push(inst(OP_STORE, &[ptr, v]));
        }
        if let Some(d) = load_dst {
            let val = self.id();
            self.body.push(inst(OP_LOAD, &[self.ty_u32, val, ptr]));
            if let Some(&var) = self.vgpr_vars.get(&d) {
                self.store_var(var, val);
            }
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_oob]));
        if let Some(d) = load_dst {
            // AMD hardware returns 0 for active-lane OOB LDS reads.
            let c0 = self.const_u32(0);
            self.write_vgpr_masked(d, c0);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ds2(
        &mut self,
        op: Ds2Op,
        vdst: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        offset0: u8,
        offset1: u8,
    ) {
        // Strided / 64-bit forms share one lowering (`m6::emit_ds2_m6`).
        self.emit_ds2_m6(op, vdst, addr, data0, data1, offset0, offset1);

    }

    /// `ds_swizzle_b32` bitmask-perm (`offset[15] == 0`) and quad-perm (`offset[15:8] == 0x80`)
    /// modes; the swizzled value comes from the `addr` VGPR.
    fn emit_ds_swizzle(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        vdst: u8,
        src: u8,
        pattern: u32,
    ) -> Result<(), EmitError> {
        let lane = self.val_lane_id;
        let src_lane = if pattern & 0x8000 == 0 {
            let and_mask = pattern & 0x1F;
            let or_mask = (pattern >> 5) & 0x1F;
            let xor_mask = (pattern >> 10) & 0x1F;
            let j = self.u32_and_const(lane, 0x1F);
            let anded = self.u32_and_const(j, and_mask);
            let c_or = self.const_u32(or_mask);
            let ored = self.op2(OP_BITWISE_OR, self.ty_u32, anded, c_or);
            let c_xor = self.const_u32(xor_mask);
            let x = self.op2(OP_BITWISE_XOR, self.ty_u32, ored, c_xor);
            let group = self.u32_and_const(lane, !0x1Fu32);
            self.op2(OP_BITWISE_OR, self.ty_u32, group, x)
        } else if pattern & 0xFF00 == 0x8000 {
            let q = self.u32_and_const(lane, 3);
            let c1 = self.const_u32(1);
            let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, q, c1);
            let c_pat = self.const_u32(pattern & 0xFF);
            let sel_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, c_pat, sh);
            let sel = self.u32_and_const(sel_sh, 3);
            let quad = self.u32_and_const(lane, !3u32);
            self.op2(OP_BITWISE_OR, self.ty_u32, quad, sel)
        } else {
            // FFT / rotate swizzle modes are not modelled.
            return Err(unimplemented(pc_bytes, inst_ref));
        };
        let val = self.read_vgpr(src);
        let r = self.shuffle(val, src_lane);
        self.write_vgpr_masked(vdst, r);
        Ok(())
    }

    /// Hardware-ABI register seeding from `ShaderAbi` (user SGPRs from push constants, then
    /// work-group ids / info, then work-item ids in `v0..v2`).
    fn seed_hardware_abi(&mut self, abi: &ShaderAbi, wg_vec: u32, lid_vec: u32) {
        for i in 0..abi.user_sgpr_count {
            let v = self.load_pc_u32(PC_USER_SGPR_MEMBER + i as u32);
            self.write_sgpr(i, v);
        }
        let extract = |b: &mut Self, vec: u32, k: u32| {
            let r = b.id();
            b.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[b.ty_u32, r, vec, k]));
            r
        };
        for dim in 0..3 {
            if let Some(s) = abi.workgroup_id_sgpr(dim) {
                let id = extract(self, wg_vec, dim as u32);
                self.write_sgpr(s, id);
            }
        }
        if let Some(s) = abi.workgroup_info_sgpr() {
            // {first_wave[31], index of this wave in the group, waves_in_group[5:0]}.
            // The wave index sits where the title's programs extract it (m6 p3k2, read off
            // their code): wave64 programs mask [11:6] (`s_and_b32 s, info, 0xfc0`, the
            // index times 64), wave32 programs take [24:20] (`s_bfe_u32` offset 20 width 5,
            // then `<< 5`). They add `v_mbcnt_lo` to it for the flat thread index that fills
            // the LDS tile; with the field left 0 every wave filled the entries of wave 0.
            let [lx, ly, lz] = self.opts.local_size;
            let waves = (lx * ly * lz).div_ceil(abi.wave_size()) & 0x3F;
            let x = extract(self, lid_vec, 0);
            let y = extract(self, lid_vec, 1);
            let z = extract(self, lid_vec, 2);
            let c_lx = self.const_u32(lx);
            let c_lxy = self.const_u32(lx * ly);
            let yo = self.op2(OP_I_MUL, self.ty_u32, y, c_lx);
            let zo = self.op2(OP_I_MUL, self.ty_u32, z, c_lxy);
            let xy = self.op2(OP_I_ADD, self.ty_u32, x, yo);
            let linear = self.op2(OP_I_ADD, self.ty_u32, xy, zo);
            let c_ws = self.const_u32(abi.wave_size());
            let first = self.op2(OP_U_LESS_THAN, self.ty_bool, linear, c_ws);
            let c_first = self.const_u32(0x8000_0000 | waves);
            let c_rest = self.const_u32(waves);
            let base = self.select(self.ty_u32, first, c_first, c_rest);
            let (field_shift, field_mask) = if abi.wave32 { (20, 0x1F) } else { (6, 0x3F) };
            let c_log = self.const_u32(abi.wave_size().trailing_zeros());
            let wave = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, linear, c_log);
            let wave = self.u32_and_const(wave, field_mask);
            let c_shift = self.const_u32(field_shift);
            let field = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, wave, c_shift);
            let info = self.op2(OP_BITWISE_OR, self.ty_u32, base, field);
            self.write_sgpr(s, info);
        }
        for k in 0..abi.workitem_id_vgprs() {
            let id = extract(self, lid_vec, k as u32);
            self.store_var(self.vgpr_vars[&k], id);
        }
    }

    fn apply_fp_mods(&mut self, val: u32, abs: bool, neg: bool) -> u32 {
        let mut r = val;
        if abs {
            let t = self.id();
            self.body.push(inst(
                OP_EXT_INST,
                &[self.ty_f32, t, self.glsl_ext, GLSL_FABS, r],
            ));
            r = t;
        }
        if neg {
            let t = self.id();
            self.body.push(inst(OP_F_NEGATE, &[self.ty_f32, t, r]));
            r = t;
        }
        r
    }

    fn emit_main(&mut self, ir: &IrModule) -> Result<(), EmitError> {
        let fn_main = self.id();
        self.scan_single_lane(ir);

        // ExecutionModes (the EntryPoint is emitted last, once every interface variable
        // created while lowering the body is known)
        match self.stage {
            ShaderStage::Compute => self.exec_modes.push(inst(
                OP_EXECUTION_MODE,
                &[
                    fn_main,
                    EXEC_MODE_LOCAL_SIZE,
                    self.opts.local_size[0],
                    self.opts.local_size[1],
                    self.opts.local_size[2],
                ],
            )),
            ShaderStage::Pixel => {
                self.exec_modes.push(inst(
                    OP_EXECUTION_MODE,
                    &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT],
                ));
                if self.quad_mode {
                    for mode in [
                        EXEC_MODE_REQUIRE_FULL_QUADS_KHR,
                        EXEC_MODE_QUAD_DERIVATIVES_KHR,
                        EXEC_MODE_MAXIMALLY_RECONVERGES_KHR,
                    ] {
                        self.exec_modes.push(inst(OP_EXECUTION_MODE, &[fn_main, mode]));
                    }
                }
                if ir.graphics.mrtz_depth {
                    self.exec_modes.push(inst(
                        OP_EXECUTION_MODE,
                        &[fn_main, EXEC_MODE_DEPTH_REPLACING],
                    ));
                }
            }
            ShaderStage::Vertex => {}
            ShaderStage::Mesh => {
                let n = hamlet_ir::MESH_LOCAL_SIZE;
                for ops in [
                    vec![fn_main, EXEC_MODE_LOCAL_SIZE, n, 1, 1],
                    vec![fn_main, EXEC_MODE_OUTPUT_VERTICES, n],
                    vec![fn_main, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, n],
                    vec![fn_main, EXEC_MODE_OUTPUT_TRIANGLES_EXT],
                ] {
                    self.exec_modes.push(inst(OP_EXECUTION_MODE, &ops));
                }
            }
        }
        if self.use_float_controls2 {
            let c_fp_mode_none = self.const_u32(0);
            self.exec_modes.push(inst(
                OP_EXECUTION_MODE,
                &[fn_main, if self.flush_denorm_f32() { EXEC_MODE_DENORM_FLUSH_TO_ZERO } else { EXEC_MODE_DENORM_PRESERVE }, 32],
            ));
            self.exec_modes.push(inst(
                OP_EXECUTION_MODE_ID,
                &[
                    fn_main,
                    EXEC_MODE_FP_FAST_MATH_DEFAULT,
                    self.ty_f32,
                    c_fp_mode_none,
                ],
            ));
        }

        // Allocate Function variables (must precede all non-variable instructions in entry block).
        // SGPR indices >= 106 alias hardware registers (106/107 = VCC, 124 = M0, 125 = NULL,
        // 126/127 = EXEC) which live in `var_vcc`/`var_m0`/`var_exec` below.
        for &s in &ir.used_sgprs {
            if s >= 106 {
                continue;
            }
            let v = self.alloc_func_u32();
            self.sgpr_vars.insert(s, v);
            self.var_to_sgpr.insert(v, s);
        }
        for &vreg in &ir.used_vgprs {
            if self.spill_only_vgprs.contains(&vreg) {
                continue;
            }
            let v = self.alloc_func_u32();
            self.vgpr_vars.insert(vreg, v);
            self.var_to_vgpr.insert(v, vreg);
        }
        if self.split_u32_masks() {
            self.var_exec = self.alloc_func_u32();
            if !self.wave32 {
                self.var_exec_hi = self.alloc_func_u32();
            }
        } else {
            self.var_exec = self.alloc_func_u64();
        }
        let has_hw_rt_lift = !self.lifted_bvh64_by_block.is_empty();
        self.exec_always_active = self.fast_codegen
            && !self.quad_mode
            && !has_hw_rt_lift
            && !shader_writes_exec(ir);
        if self.fast_codegen && !self.exec_always_active {
            self.var_lane_active = self.alloc_func_bool();
        }
        if self.split_u32_masks() {
            self.var_vcc = self.alloc_func_u32();
            self.var_vcc_hi = self.alloc_func_u32();
        } else {
            self.var_vcc = self.alloc_func_u64();
        }
        self.var_scc = if self.scc_is_bool() {
            self.alloc_func_bool()
        } else {
            self.alloc_func_u32()
        };
        self.var_m0 = self.alloc_func_u32();
        // The mesh stage always runs the state machine: its barriers end blocks (phase loop).
        let is_multi_block = ir.blocks.len() > 1 || self.stage == ShaderStage::Mesh;
        let var_iter_guard = if is_multi_block {
            self.var_pc_block = self.alloc_func_u32();
            self.alloc_func_u32()
        } else {
            0
        };
        if uses_vulkan_ray_query(ir) || has_hw_rt_lift {
            let rq = self.id();
            self.func_vars
                .push(inst(OP_VARIABLE, &[self.ty_ptr_func_rq, rq, SC_FUNCTION]));
            self.var_rq = rq;
        }
        if has_hw_rt_lift {
            self.var_rq_alive = self.alloc_func_u32();
            self.var_rq_cand = self.alloc_func_u32();
            self.var_rq_tri = self.alloc_func_u32();
            self.var_rq_cb_iter = self.alloc_func_u32();
            self.var_rq_inst_ptr = self.alloc_func_u32();
            self.var_rq_wf_rem = self.alloc_func_u64();
        }

        // Emit entry block initialization
        let lbl_entry = self.id();
        let c0 = self.const_u32(0);
        let c0_64 = self.const_u64(0);
        let c_all_lanes = self.const_u64(if self.single_lane {
            1
        } else if self.wave32 {
            0xFFFF_FFFF
        } else {
            u64::MAX
        });

        // Forward definite-assignment pass: omit entry zero-init for SGPRs, promoted spill
        // shadows, and unconditionally-overwritten VGPRs provably written before first read on
        // every reachable path (shrinks entry live-in register ranges across large CFGs).
        let def_assigned = if self.fast_codegen
            && !has_hw_rt_lift
            && self.opts.probe.is_none()
        {
            compute_def_assigned_entry(
                ir,
                self.wave32,
                self.exec_always_active,
                &self.spill_only_vgprs,
            )
        } else {
            DefAssignedEntry::default()
        };
        let sgprs: Vec<(u8, u32)> = self.sgpr_vars.iter().map(|(&s, &v)| (s, v)).collect();
        for (s, v) in sgprs {
            if !def_assigned.sgpr(s) {
                self.store_var(v, c0);
            }
        }
        let vgprs: Vec<(u8, u32)> = self.vgpr_vars.iter().map(|(&r, &v)| (r, v)).collect();
        for (r, v) in vgprs {
            if !def_assigned.vgpr(r) {
                self.store_var(v, c0);
            }
        }
        self.init_spill_shadows(&def_assigned.spill_slots);
        // R7: a quad-mode fragment starts with helpers disabled, as the hardware does.
        // Multi-lane compute starts with the subgroup's real active-lane mask (so partial waves
        // such as [1, 1, 1] or [16, 1, 1] do not set non-existent EXEC bits).
        let (exec0, exec0_hi) = if self.u32_masks() {
            let lo = if self.quad_mode {
                let e64 = self.pixel_initial_exec();
                self.u64_lo(e64)
            } else if self.stage == ShaderStage::Compute {
                let t = self.const_true;
                self.ballot_mask_u32(t)
            } else {
                self.const_u32(if self.single_lane { 1 } else { 0xFFFF_FFFF })
            };
            (lo, 0)
        } else if self.split_u32_masks() {
            if self.quad_mode {
                let e64 = self.pixel_initial_exec();
                (self.u64_lo(e64), c0)
            } else if self.stage == ShaderStage::Compute {
                let t = self.const_true;
                self.ballot_mask_pair(t)
            } else {
                let lo = self.const_u32(if self.single_lane { 1 } else { u32::MAX });
                let hi = self.const_u32(if self.single_lane { 0 } else { u32::MAX });
                (lo, hi)
            }
        } else if self.quad_mode {
            (self.pixel_initial_exec(), 0)
        } else if self.stage == ShaderStage::Compute {
            let t = self.const_true;
            (self.ballot_mask(t), 0)
        } else {
            (c_all_lanes, 0)
        };
        self.store_var(self.var_exec, exec0);
        if self.split_u32_masks() && !self.wave32 {
            self.store_var(self.var_exec_hi, exec0_hi);
        }
        if self.split_u32_masks() {
            self.store_var(self.var_vcc, c0);
            self.store_var(self.var_vcc_hi, c0);
        } else {
            self.store_var(self.var_vcc, c0_64);
        }
        if self.scc_is_bool() {
            self.store_var(self.var_scc, self.const_false);
        } else {
            self.store_var(self.var_scc, c0);
        }
        self.store_var(self.var_m0, c0);

        // Load builtins
        let (mut wg_vec, mut lid_vec, mut lid_x, mut sg_size) = (0, 0, 0, 0);
        if self.stage.is_multi_lane() {
            wg_vec = self.id();
            self.body
                .push(inst(OP_LOAD, &[self.ty_v3u32, wg_vec, self.var_wg_id]));
            self.val_wg_x = self.id();
            self.body.push(inst(
                OP_COMPOSITE_EXTRACT,
                &[self.ty_u32, self.val_wg_x, wg_vec, 0],
            ));

            lid_vec = self.id();
            self.body
                .push(inst(OP_LOAD, &[self.ty_v3u32, lid_vec, self.var_lid]));
            lid_x = self.id();
            self.body.push(inst(
                OP_COMPOSITE_EXTRACT,
                &[self.ty_u32, lid_x, lid_vec, 0],
            ));

            sg_size = self.id();
            self.body
                .push(inst(OP_LOAD, &[self.ty_u32, sg_size, self.var_sg_size]));

            self.val_lane_id = self.id();
            self.body.push(inst(
                OP_LOAD,
                &[self.ty_u32, self.val_lane_id, self.var_sg_lid],
            ));
            if self.fast_codegen && !self.wave32 {
                let c1 = self.const_u32(1);
                let c32 = self.const_u32(32);
                let bit_pos = self.u32_and_const(self.val_lane_id, 31);
                self.val_lane_bit_mask =
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, bit_pos);
                self.val_lane_in_hi =
                    self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, self.val_lane_id, c32);
            }
        } else {
            // One lane per vertex / fragment invocation.
            self.val_lane_id = c0;
            self.val_wg_x = c0;
        }
        if self.var_lane_active != 0 {
            if self.quad_mode {
                let a0 = if self.u32_masks() {
                    self.lane_bit_u32(exec0)
                } else if self.split_u32_masks() {
                    self.lane_bit_pair(exec0, exec0_hi)
                } else {
                    self.compute_lane_active_from_exec(exec0)
                };
                self.store_var(self.var_lane_active, a0);
            } else {
                self.store_var(self.var_lane_active, self.const_true);
            }
        }

        // Load push constants
        self.val_page_table_bda = self.load_pc_u64(0);
        self.val_diag_bda = self.load_pc_u64(1);
        self.val_shader_id = self.load_pc_u32(6);
        let has_bvh = ir
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|d| matches!(&d.op, Inst::Mimg(m) if m.op.is_bvh())));
        if self.opts.use_page_table && !self.sparse_va && has_bvh {
            // Entry 0 of the page table always holds the host BDA of the zero page; cache once
            // per invocation so BVH traversal loops never reload `pt[0]` on each ray step.
            let raw_zero = self.load_psb_u64(self.val_page_table_bda);
            let addr_mask = self.const_u64(0x0000_FFFF_FFFF_FFFC);
            self.val_zero_page = self.op2(OP_BITWISE_AND, self.ty_u64, raw_zero, addr_mask);
        }
        if self.fast_codegen
            && self.opts.use_page_table
            && !self.sparse_va
            && shader_has_mem_stores(ir)
        {
            // Hoist write-sink (`pt[GUEST_TABLE_PAGES]`) and null-page (`pt[GUEST_TABLE_PAGES + 1]`)
            // entries once at shader entry instead of reloading them on every buffer/global store,
            // defensively masking with `0x0000_FFFF_FFFF_FFFC` to strip any tag/run bits.
            let addr_mask = self.const_u64(0x0000_FFFF_FFFF_FFFC);
            let c_sink = self.const_u64(mem::GUEST_TABLE_PAGES as u64 * 8);
            let sink_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_page_table_bda, c_sink);
            let raw_sink = self.load_psb_u64(sink_addr);
            self.val_sink_page_bda = self.op2(OP_BITWISE_AND, self.ty_u64, raw_sink, addr_mask);
            let c_null = self.const_u64((mem::GUEST_TABLE_PAGES as u64 + 1) * 8);
            let null_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_page_table_bda, c_null);
            let raw_null = self.load_psb_u64(null_addr);
            self.val_null_page_bda = self.op2(OP_BITWISE_AND, self.ty_u64, raw_null, addr_mask);
        }

        if self.stage == ShaderStage::Mesh {
            self.seed_mesh_abi(wg_vec, lid_vec);
        } else if let Some(abi) = self.opts.abi.filter(|a| a.stage != ShaderStage::Compute) {
            self.seed_graphics_abi(&abi);
        } else if let Some(abi) = self.opts.abi {
            self.seed_hardware_abi(&abi, wg_vec, lid_vec);
        } else {
            let arg0_va = self.load_pc_u64(2);
            let arg1_va = self.load_pc_u64(3);
            let param0 = self.load_pc_u32(4);
            let param1 = self.load_pc_u32(5);

            // Seed ABI registers: s0..s1=arg0_va, s2..s3=arg1_va, s4=param0, s5=param1, s6=wg_x, s7=sg_size, v0=lid_x
            let a0_lo = self.u64_lo(arg0_va);
            let a0_hi = self.u64_hi(arg0_va);
            let a1_lo = self.u64_lo(arg1_va);
            let a1_hi = self.u64_hi(arg1_va);
            self.write_sgpr(0, a0_lo);
            self.write_sgpr(1, a0_hi);
            self.write_sgpr(2, a1_lo);
            self.write_sgpr(3, a1_hi);
            self.write_sgpr(4, param0);
            self.write_sgpr(5, param1);
            self.write_sgpr(6, self.val_wg_x);
            self.write_sgpr(7, sg_size);
            self.store_var(self.vgpr_vars[&0], lid_x);
        }

        self.probe_begin(wg_vec, lid_vec); // @probe
        if self.block_sgpr_consts.is_empty() {
            self.block_sgpr_consts = compute_block_sgpr_consts(ir, self.wave32);
        }
        let structure = crate::cfg::analyze(&ir.blocks);
        self.cfg_class = structure.class;
        if !is_multi_block {
            // Fast path: straight-line single-block shader
            let bb = &ir.blocks[0];
            let entry_exec = if self.fast_codegen
                && !self.quad_mode
                && !has_hw_rt_lift
                && self.opts.probe.is_none()
            {
                structured::ExecFullState::entry_full()
            } else {
                structured::ExecFullState::bottom()
            };
            let live_out = if self.fast_codegen && self.opts.probe.is_none() && !has_hw_rt_lift {
                let mut shadow_mask = [0u64; 4];
                for &(v, _) in self.spill_shadows.keys() {
                    bitset256_set(&mut shadow_mask, v);
                }
                Some(BbLiveOut {
                    scc: false,
                    sgpr: 0,
                    vgpr: (self.stage != ShaderStage::Mesh).then_some(shadow_mask),
                })
            } else {
                None
            };
            self.emit_block_insts(bb, false, entry_exec, live_out)?;
            self.body.push(inst(OP_RETURN, &[]));
        } else if !crate::legacy_cfg() && structure.class != crate::cfg::CfgClass::Irreducible {
            // Classes A to C (and mesh phases): guarded chain + natural loops (`emit/structured.rs`).
            self.emit_structured(ir, &structure, var_iter_guard)?;
        } else {
            // Class D (or `HAMLET_LEGACY_CFG=1`): state-machine loop with anti-TDR iteration guard
            use structured::SENTINEL_DONE;
            self.store_var(self.var_pc_block, c0);
            self.store_var(var_iter_guard, c0);

            let lbl_loop_head = self.id();
            let lbl_loop_body = self.id();
            let lbl_not_done = self.id();
            let lbl_default = self.id();
            let lbl_switch_merge = self.id();
            let lbl_loop_cont = self.id();
            let lbl_loop_exit = self.id();
            let bb_labels: Vec<u32> = (0..ir.blocks.len()).map(|_| self.id()).collect();
            let mesh = self.stage == ShaderStage::Mesh;
            let (lbl_outer_head, lbl_outer_body, lbl_outer_cont, lbl_outer_exit) = (self.id(), self.id(), self.id(), self.id());
            if mesh {
                self.body.push(inst(OP_BRANCH, &[lbl_outer_head]));
                self.body.push(inst(OP_LABEL, &[lbl_outer_head]));
                self.body.push(inst(OP_LOOP_MERGE, &[lbl_outer_exit, lbl_outer_cont, 0]));
                self.body.push(inst(OP_BRANCH, &[lbl_outer_body]));
                self.body.push(inst(OP_LABEL, &[lbl_outer_body]));
                self.store_var(self.mesh.at_barrier, c0);
            }

            self.body.push(inst(OP_BRANCH, &[lbl_loop_head]));
            self.body.push(inst(OP_LABEL, &[lbl_loop_head]));
            self.body
                .push(inst(OP_LOOP_MERGE, &[lbl_loop_exit, lbl_loop_cont, 0]));
            self.body.push(inst(OP_BRANCH, &[lbl_loop_body]));

            self.body.push(inst(OP_LABEL, &[lbl_loop_body]));
            let cur_pc = self.load_var_u32(self.var_pc_block);
            let cur_it = self.load_var_u32(var_iter_guard);
            let c1_it = self.const_u32(1);
            let next_it = self.id();
            self.body
                .push(inst(OP_I_ADD, &[self.ty_u32, next_it, cur_it, c1_it]));
            self.store_var(var_iter_guard, next_it);
            let c_max_it = self.const_u32(self.max_cfg_iters());
            let timed_out = self.id();
            self.body.push(inst(
                OP_U_GREATER_THAN_EQUAL,
                &[self.ty_bool, timed_out, cur_it, c_max_it],
            ));
            let c_done = self.const_u32(SENTINEL_DONE);
            let pc_done = self.id();
            self.body
                .push(inst(OP_I_EQUAL, &[self.ty_bool, pc_done, cur_pc, c_done]));
            let is_done = self.id();
            self.body.push(inst(
                OP_LOGICAL_OR,
                &[self.ty_bool, is_done, pc_done, timed_out],
            ));
            let is_done = if mesh {
                let b = self.load_var_u32(self.mesh.at_barrier);
                let at = self.op2(OP_I_NOT_EQUAL, self.ty_bool, b, c0);
                self.op2(OP_LOGICAL_OR, self.ty_bool, is_done, at)
            } else {
                is_done
            };
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_not_done, 0]));
            self.body.push(inst(
                OP_BRANCH_CONDITIONAL,
                &[is_done, lbl_loop_exit, lbl_not_done],
            ));

            self.body.push(inst(OP_LABEL, &[lbl_not_done]));
            self.body
                .push(inst(OP_SELECTION_MERGE, &[lbl_switch_merge, 0]));
            let mut sw_ops = vec![cur_pc, lbl_default];
            for (idx, &lbl) in bb_labels.iter().enumerate() {
                sw_ops.push(idx as u32);
                sw_ops.push(lbl);
            }
            self.body.push(inst(OP_SWITCH, &sw_ops));

            self.body.push(inst(OP_LABEL, &[lbl_default]));
            self.store_var(self.var_pc_block, c_done);
            self.body.push(inst(OP_BRANCH, &[lbl_switch_merge]));

            for (idx, bb) in ir.blocks.iter().enumerate() {
                self.body.push(inst(OP_LABEL, &[bb_labels[idx]]));
                if let Some(lp) = self.lifted_bvh64_by_block.get(&(idx as u32)).cloned() {
                    self.emit_lifted_bvh64_loop(&lp)?;
                } else {
                    self.sgpr_consts = self.block_sgpr_consts[idx].clone();
                    let mut terminated_pc = false;
                    for d in &bb.insts {
                        if matches!(d.op, Inst::Branch { .. } | Inst::EndPgm) {
                            terminated_pc = true;
                        }
                        self.emit_inst(d.pc_bytes, &d.op, bb.fallthrough, bb.branch_target, true)?;
                    }
                    if !terminated_pc {
                        let next = bb.fallthrough.unwrap_or(SENTINEL_DONE);
                        let c_next = self.const_u32(next);
                        self.store_var(self.var_pc_block, c_next);
                    }
                }
                self.body.push(inst(OP_BRANCH, &[lbl_switch_merge]));
            }

            self.body.push(inst(OP_LABEL, &[lbl_switch_merge]));
            self.body.push(inst(OP_BRANCH, &[lbl_loop_cont]));

            self.body.push(inst(OP_LABEL, &[lbl_loop_cont]));
            self.body.push(inst(OP_BRANCH, &[lbl_loop_head]));

            self.body.push(inst(OP_LABEL, &[lbl_loop_exit]));
            if mesh {
                // Reconverged: vote, run the phase barrier, then another phase or the epilogue.
                let pc = self.load_var_u32(self.var_pc_block);
                let it = self.load_var_u32(var_iter_guard);
                let pc_done = self.op2(OP_I_EQUAL, self.ty_bool, pc, c_done);
                let timed_out = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, it, c_max_it);
                let done = self.op2(OP_LOGICAL_OR, self.ty_bool, pc_done, timed_out);
                let not_done = self.op1(OP_LOGICAL_NOT, self.ty_bool, done);
                let leave = self.emit_phase_vote(not_done);
                let lbl_stay = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_stay, 0]));
                self.body.push(inst(OP_BRANCH_CONDITIONAL, &[leave, lbl_outer_exit, lbl_stay]));
                self.body.push(inst(OP_LABEL, &[lbl_stay]));
                self.body.push(inst(OP_BRANCH, &[lbl_outer_cont]));
                self.body.push(inst(OP_LABEL, &[lbl_outer_cont]));
                self.body.push(inst(OP_BRANCH, &[lbl_outer_head]));
                self.body.push(inst(OP_LABEL, &[lbl_outer_exit]));
            }
            self.report_cfg_guard(var_iter_guard, self.max_cfg_iters());
            if mesh {
                self.emit_mesh_epilogue();
            }
            self.body.push(inst(OP_RETURN, &[]));
        }

        if self.single_lane {
            self.rewrite_single_lane();
        }

        // EntryPoint: every module-scope variable the function references.
        let model = match self.stage {
            ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
            ShaderStage::Vertex => EXEC_MODEL_VERTEX,
            ShaderStage::Pixel => EXEC_MODEL_FRAGMENT,
            ShaderStage::Mesh => EXEC_MODEL_MESH_EXT,
        };
        let mut ep_ops = vec![model, fn_main];
        ep_ops.extend(encode_string("main"));
        ep_ops.extend_from_slice(&self.interface);
        self.entry_points.push(inst(OP_ENTRY_POINT, &ep_ops));

        // Assemble final function wrapper around func_vars + body
        let mut full_fn = Vec::new();
        full_fn.push(inst(
            OP_FUNCTION,
            &[self.ty_void, fn_main, 0, self.ty_fn_void],
        ));
        full_fn.push(inst(OP_LABEL, &[lbl_entry]));
        full_fn.append(&mut self.func_vars);
        full_fn.append(&mut self.body);
        full_fn.push(inst(OP_FUNCTION_END, &[]));
        self.body = full_fn;
        Ok(())
    }

    fn finish(self) -> Vec<u32> {
        let mut words = Vec::with_capacity(2048);
        words.extend_from_slice(&[
            SPIRV_MAGIC,
            SPIRV_VERSION_1_6,
            HAMLET_GENERATOR_ID,
            self.next_id,
            0,
        ]);
        for i in self.capabilities {
            words.extend_from_slice(&i);
        }
        for i in self.extensions {
            words.extend_from_slice(&i);
        }
        for i in self.ext_imports {
            words.extend_from_slice(&i);
        }
        words.extend_from_slice(&self.memory_model);
        for i in self.entry_points {
            words.extend_from_slice(&i);
        }
        for i in self.exec_modes {
            words.extend_from_slice(&i);
        }
        for i in self.annotations {
            words.extend_from_slice(&i);
        }
        for i in self.types_consts {
            words.extend_from_slice(&i);
        }
        for f in self.helper_fns {
            for i in f {
                words.extend_from_slice(&i);
            }
        }
        for i in self.body {
            words.extend_from_slice(&i);
        }
        words
    }
}

/// `true` when `ir` uses the legacy Milestone 1 `Inst::ImageBvh64IntersectRay` form that
/// lowers to `SPV_KHR_ray_query`. Hardware single-node `MimgOp::Bvh*IntersectRay` lowers to
/// BDA loads + SPIR-V math and does not require `RayQueryKHR` or a Vulkan TLAS.
pub(crate) fn uses_vulkan_ray_query(ir: &IrModule) -> bool {
    ir.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|d| matches!(d.op, Inst::ImageBvh64IntersectRay { .. }))
    })
}

fn cmp_int_opcode(cmp: CmpOp, signed: bool) -> u16 {
    match (cmp, signed) {
        (CmpOp::Eq, _) => OP_I_EQUAL,
        (CmpOp::Lg | CmpOp::Ne, _) => OP_I_NOT_EQUAL,
        (CmpOp::Lt, true) => OP_S_LESS_THAN,
        (CmpOp::Le, true) => OP_S_LESS_THAN_EQUAL,
        (CmpOp::Gt, true) => OP_S_GREATER_THAN,
        (CmpOp::Ge, true) => OP_S_GREATER_THAN_EQUAL,
        (CmpOp::Lt, false) => OP_U_LESS_THAN,
        (CmpOp::Le, false) => OP_U_LESS_THAN_EQUAL,
        (CmpOp::Gt, false) => OP_U_GREATER_THAN,
        (CmpOp::Ge, false) => OP_U_GREATER_THAN_EQUAL,
    }
}

fn unimplemented(pc_bytes: u32, inst: &Inst) -> EmitError {
    EmitError::UnimplementedInstruction {
        pc_bytes,
        inst: format!("{inst:?}"),
    }
}

/// Emit a SPIR-V 1.6 module for the stage named by `opts.abi` (compute when absent), or
/// report the first instruction that cannot be lowered.
pub fn try_emit_module(ir: &IrModule, opts: &CompileOptions) -> Result<Vec<u32>, EmitError> {
    try_emit_module_with_resources(ir, opts).map(|(words, _)| words)
}

/// [`try_emit_module`] plus the descriptor bindings the module declares.
pub fn try_emit_module_with_resources(
    ir: &IrModule,
    opts: &CompileOptions,
) -> Result<(Vec<u32>, Vec<ResourceBinding>), EmitError> {
    try_emit_module_full(ir, opts).map(|m| (m.spirv, m.resources))
}

/// Everything [`try_emit_module_full`] produces for one shader.
#[derive(Debug, Clone)]
pub struct EmittedModule {
    pub spirv: Vec<u32>,
    /// Descriptor bindings the module declares.
    pub resources: Vec<ResourceBinding>,
    /// Immediate sampler descriptors the shader samples with (see
    /// [`INLINE_SAMPLER_SLOT`]), in order of first use, without duplicates.
    pub inline_samplers: Vec<[u32; 4]>,
    /// Control-flow class of the module (`cfg.rs`).
    pub cfg_class: crate::cfg::CfgClass,
    /// Effective wave-32 mode used to lower the module.
    pub wave32: bool,
    /// Disagreement between hardware `explicit_wave32` and the single-lane code heuristic:
    /// `Some((hw_wave32, heuristic_wave32))`.
    pub ps_w32_disagreement: Option<(bool, bool)>,
    /// Whether the emitted module uses `SPV_KHR_ray_query` (either legacy M1 or lifted `Bvh64`).
    pub uses_ray_query: bool,
}

/// [`try_emit_module_with_resources`] plus the immediate samplers the shader uses.
pub fn try_emit_module_full(
    ir: &IrModule,
    opts: &CompileOptions,
) -> Result<EmittedModule, EmitError> {
    let lifted = if opts.abi.map_or(ShaderStage::Compute, |a| a.stage) == ShaderStage::Compute {
        ray_query_lift::analyze_bvh_loops(ir)
    } else {
        Vec::new()
    };
    let rewritten_ir;
    let active_ir: &IrModule = if lifted.is_empty() {
        ir
    } else {
        rewritten_ir = ray_query_lift::rewrite_ir_for_lifted_loops(ir, &lifted);
        &rewritten_ir
    };
    let mut b = SpvBuilder::new_with_lifted(active_ir, ir, opts, lifted);
    b.emit_main(active_ir)?;
    let resources = b.res.bindings();
    let inline_samplers = b.res.inline_samplers();
    let cfg_class = b.cfg_class;
    let wave32 = b.wave32;
    let ps_w32_disagreement = b.ps_w32_disagreement;
    let uses_ray_query = uses_vulkan_ray_query(active_ir) || !b.lifted_bvh64_by_block.is_empty();
    Ok(EmittedModule {
        spirv: b.finish(),
        resources,
        inline_samplers,
        cfg_class,
        wave32,
        ps_w32_disagreement,
        uses_ray_query,
    })
}

/// Milestone 1 entry point.
///
/// # Panics
/// If the module contains an instruction [`try_emit_module`] rejects; use
/// [`crate::compile_rdna_to_spirv`] or [`try_emit_module`] for untrusted shaders.
pub fn emit_module(ir: &IrModule, opts: &CompileOptions) -> Vec<u32> {
    try_emit_module(ir, opts).unwrap_or_else(|e| panic!("SPIR-V emission failed: {e:?}"))
}

fn eval_const_operand_u32(get: &impl Fn(u8) -> Option<u32>, op: Operand) -> Option<u32> {
    match op {
        Operand::Sgpr(s) => get(s),
        Operand::InlineInt(i) => Some(i as u32),
        Operand::InlineFloat(bits) => Some(bits),
        Operand::Literal(lit) => Some(lit),
        Operand::Null => Some(0),
        _ => None,
    }
}

fn eval_const_operand_u64(get: &impl Fn(u8) -> Option<u32>, op: Operand) -> Option<u64> {
    match op {
        Operand::Sgpr(s) => {
            let lo = get(s)?;
            let hi = get(s.checked_add(1)?)?;
            Some(lo as u64 | (hi as u64) << 32)
        }
        Operand::InlineInt(i) => Some(i as i64 as u64),
        Operand::Literal(lit) => Some(lit as u64),
        Operand::InlineFloat(bits) => Some(bits as u64),
        Operand::Null => Some(0),
        _ => None,
    }
}

fn eval_const_scalar_move(get: impl Fn(u8) -> Option<u32>, inst_ref: &Inst) -> Option<(u8, Vec<u32>)> {
    match *inst_ref {
        Inst::Sop2 {
            op: ScalarAlu2Op::BfmB32,
            sdst: ScalarDst::Sgpr(s),
            src0,
            src1,
        } => {
            let width = eval_const_operand_u32(&get, src0)? & 31;
            let offset = eval_const_operand_u32(&get, src1)? & 31;
            Some((s, vec![((1u32 << width) - 1) << offset]))
        }
        Inst::Sop2 {
            op: ScalarAlu2Op::BfmB64,
            sdst: ScalarDst::Sgpr(s),
            src0,
            src1,
        } => {
            let width = eval_const_operand_u32(&get, src0)? & 63;
            let offset = eval_const_operand_u32(&get, src1)? & 63;
            let v = ((1u64 << width) - 1) << offset;
            Some((s, vec![v as u32, (v >> 32) as u32]))
        }
        Inst::SopkMovI32 {
            sdst: ScalarDst::Sgpr(s),
            simm16,
        } => Some((s, vec![simm16 as i32 as u32])),
        Inst::Sop1 {
            op: ScalarAlu1Op::MovB32,
            sdst: ScalarDst::Sgpr(s),
            src0,
        } => Some((s, vec![eval_const_operand_u32(&get, src0)?])),
        Inst::Sop1 {
            op: ScalarAlu1Op::MovB64,
            sdst: ScalarDst::Sgpr(s),
            src0,
        } => {
            let v = eval_const_operand_u64(&get, src0)?;
            Some((s, vec![v as u32, (v >> 32) as u32]))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SgprLattice {
    Top,
    Const(u32),
    Bottom,
}

fn kill_sgpr_range(state: &mut [SgprLattice; 106], base: u8, count: u8) {
    for k in 0..count {
        if let Some(s) = base.checked_add(k) {
            if (s as usize) < state.len() {
                state[s as usize] = SgprLattice::Bottom;
            }
        }
    }
}

fn kill_sdst(state: &mut [SgprLattice; 106], dst: ScalarDst, count: u8) {
    if let ScalarDst::Sgpr(s) = dst {
        kill_sgpr_range(state, s, count);
    }
}

fn kill_written_sgprs(state: &mut [SgprLattice; 106], inst_ref: &Inst, wave32: bool) {
    let mask_w = if wave32 { 1 } else { 2 };
    match *inst_ref {
        Inst::Sop1 { op, sdst, .. } => kill_sdst(state, sdst, op.widths().0),
        Inst::Sop2 { op, sdst, .. } => kill_sdst(state, sdst, op.widths().0),
        Inst::SopkMovI32 { sdst, .. } => kill_sdst(state, sdst, 1),
        Inst::Sopk { op, sdst, .. } if !op.is_waitcnt() => kill_sdst(state, sdst, 1),
        Inst::Smem { op, sdst, .. } => kill_sdst(state, sdst, op.dwords()),
        Inst::Vop1 {
            op: VectorAlu1Op::ReadFirstLaneB32,
            vdst,
            ..
        }
        | Inst::Vop3Vop1 {
            op: VectorAlu1Op::ReadFirstLaneB32,
            vdst,
            ..
        } => kill_sgpr_range(state, vdst, 1),
        Inst::Vop3 {
            op: VectorAlu3Op::ReadLaneB32,
            vdst,
            ..
        } => kill_sgpr_range(state, vdst, 1),
        Inst::VopCarry { sdst, .. } => kill_sdst(state, sdst, mask_w),
        Inst::Vopc { dst, .. } => kill_sdst(state, dst, mask_w),
        Inst::Vcmp { dst, .. } => kill_sdst(state, dst, mask_w),
        Inst::Sdwa(ref i) if matches!(i.op, hamlet_rdna::SdwaOp::Vopc(_)) => {
            kill_sdst(state, i.sdst, mask_w)
        }
        Inst::Vop3OpSel { ref inst, .. } | Inst::Vop3Omod { ref inst, .. } => {
            kill_written_sgprs(state, inst, wave32)
        }
        _ => {}
    }
}

/// Forward dataflow constant propagation over `ir.blocks` for `s0..s105`.
/// Preserves compile-time inline sampler descriptors across branches and loops while
/// conservatively dropping any SGPR overwritten or joined with a different value.
fn compute_block_sgpr_consts(ir: &IrModule, wave32: bool) -> Vec<BTreeMap<u8, u32>> {
    let n = ir.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut in_state = vec![[SgprLattice::Top; 106]; n];
    let mut visited = vec![false; n];
    in_state[0] = [SgprLattice::Bottom; 106];
    visited[0] = true;

    let meet = |a: SgprLattice, b: SgprLattice| match (a, b) {
        (SgprLattice::Top, x) | (x, SgprLattice::Top) => x,
        (SgprLattice::Const(x), SgprLattice::Const(y)) if x == y => SgprLattice::Const(x),
        _ => SgprLattice::Bottom,
    };

    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..n {
            if !visited[b] {
                continue;
            }
            let mut st = in_state[b];
            for d in &ir.blocks[b].insts {
                let cm = eval_const_scalar_move(
                    |s| match st.get(s as usize).copied() {
                        Some(SgprLattice::Const(v)) => Some(v),
                        _ => None,
                    },
                    &d.op,
                );
                kill_written_sgprs(&mut st, &d.op, wave32);
                if let Some((first, words)) = cm {
                    for (k, w) in words.into_iter().enumerate() {
                        if let Some(s) = first.checked_add(k as u8) {
                            if (s as usize) < st.len() {
                                st[s as usize] = SgprLattice::Const(w);
                            }
                        }
                    }
                }
            }
            let bb = &ir.blocks[b];
            for succ in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                let si = succ as usize;
                if si >= n {
                    continue;
                }
                if !visited[si] {
                    visited[si] = true;
                    in_state[si] = st;
                    changed = true;
                } else {
                    for s in 0..106 {
                        let m = meet(in_state[si][s], st[s]);
                        if m != in_state[si][s] {
                            in_state[si][s] = m;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    in_state
        .into_iter()
        .map(|st| {
            let mut map = BTreeMap::new();
            for (s, v) in st.into_iter().enumerate() {
                if let SgprLattice::Const(c) = v {
                    map.insert(s as u8, c);
                }
            }
            map
        })
        .collect()
}

/// Cache migration classifier: returns `(across_block_inline, non_zero_inline_slot)` for `ir`.
/// `across_block_inline` is true when any `MIMG` sampler instruction uses an inline sampler
/// defined in an earlier basic block (missed by intra-block tracking).
/// `non_zero_inline_slot` is true when any compile-time inline sampler decodes to slot `1..=3`.
pub fn sampler_fix_impact(ir: &IrModule) -> (bool, bool) {
    let w32 = stage::detect_single_lane_wave32(ir);
    let block_in = compute_block_sgpr_consts(ir, w32);
    let mut across_block = false;
    let mut non_zero_slot = false;
    let get4 = |st: &[SgprLattice; 106], base: u8| -> Option<[u32; 4]> {
        let mut w = [0u32; 4];
        for (k, slot) in w.iter_mut().enumerate() {
            let s = base.checked_add(k as u8)? as usize;
            match *st.get(s)? {
                SgprLattice::Const(v) => *slot = v,
                _ => return None,
            }
        }
        Some(w)
    };
    let step = |st: &mut [SgprLattice; 106], op: &Inst| {
        let cm = eval_const_scalar_move(
            |s| match st.get(s as usize).copied() {
                Some(SgprLattice::Const(v)) => Some(v),
                _ => None,
            },
            op,
        );
        kill_written_sgprs(st, op, w32);
        if let Some((first, words)) = cm {
            for (k, w) in words.into_iter().enumerate() {
                if let Some(s) = first.checked_add(k as u8) {
                    if (s as usize) < st.len() {
                        st[s as usize] = SgprLattice::Const(w);
                    }
                }
            }
        }
    };
    for (b, bb) in ir.blocks.iter().enumerate() {
        let mut cfg = [SgprLattice::Bottom; 106];
        for (&s, &v) in &block_in[b] {
            cfg[s as usize] = SgprLattice::Const(v);
        }
        let mut intra = [SgprLattice::Bottom; 106];
        for d in &bb.insts {
            if let Inst::Mimg(ref m) = d.op {
                if m.op.uses_sampler() {
                    if let Some(words) = get4(&cfg, m.ssamp) {
                        if get4(&intra, m.ssamp).is_none() {
                            across_block = true;
                        }
                        if mem::inline_sampler_slot(words) != INLINE_SAMPLER_SLOT {
                            non_zero_slot = true;
                        }
                    }
                }
            }
            step(&mut cfg, &d.op);
            step(&mut intra, &d.op);
        }
    }
    (across_block, non_zero_slot)
}

/// Cache migration classifier: `true` when `ir` contains any 64-bit `image_atomic_*`
/// (`dmask == 0x3`, or `dmask == 0xF` for `AtomicCmpswap`).
pub fn has_image_atomic64(ir: &IrModule) -> bool {
    ir.blocks.iter().any(|bb| {
        bb.insts.iter().any(|d| match d.op {
            Inst::Mimg(ref m) if m.op.is_atomic() && !m.tfe && !m.lwe && !m.d16 => {
                if m.op == hamlet_rdna::MimgOp::AtomicCmpswap {
                    m.dmask == 0xF
                } else {
                    m.dmask == 0x3
                }
            }
            _ => false,
        })
    })
}

impl SpvBuilder {
    /// True when `op` emits zero SPIR-V instructions (safe to bridge inside a coalesced
    /// `if (lane_active)` run).
    fn is_noop_inst(&self, op: &Inst) -> bool {
        match op {
            Inst::Nop | Inst::WaitCnt(_) | Inst::Vop3Nop { .. } => true,
            Inst::SoppHint { .. } => self.stage != ShaderStage::Mesh,
            _ => false,
        }
    }

    /// True if any VGPR in `[base, base + count)` has a spill shadow (`emit/stage.rs`).
    /// Excluded conservatively from coalesced `if (lane_active)` runs so single-lane spill-shadow
    /// replication stays identical to the uncoalesced path.
    fn vgpr_range_has_spill_shadow(&self, base: u8, count: u8) -> bool {
        if self.spill_shadows.is_empty() {
            return false;
        }
        for k in 0..count {
            let v = base.wrapping_add(k);
            if self.spill_shadows.range((v, 0)..=(v, u32::MAX)).next().is_some() {
                return true;
            }
        }
        false
    }

    /// True when `op` is a pure per-lane instruction (no EXEC/VCC/SCC/SGPR writes, no subgroup or
    /// wave-wide ops, no implicit-LOD quad derivatives, no barriers/branches, no spill-shadowed
    /// VGPR dst). Safe to execute unmasked inside a coalesced `if (lane_active) { ... }` block.
    fn is_pure_lane_masked_inst(&self, op: &Inst) -> bool {
        match op {
            Inst::Vop1 { op, vdst, src0 } => {
                !matches!(op, VectorAlu1Op::ReadFirstLaneB32)
                    && !self.vgpr_range_has_spill_shadow(*vdst, 2)
                    && !(matches!(op, VectorAlu1Op::SwapB32)
                        && matches!(src0, Operand::Vgpr(s) if self.vgpr_range_has_spill_shadow(*s, 1)))
            }
            Inst::Vop3Vop1 { op, vdst, src0, .. } => {
                !matches!(op, VectorAlu1Op::ReadFirstLaneB32)
                    && !self.vgpr_range_has_spill_shadow(*vdst, 2)
                    && !(matches!(op, VectorAlu1Op::SwapB32)
                        && matches!(src0, Operand::Vgpr(s) if self.vgpr_range_has_spill_shadow(*s, 1)))
            }
            Inst::Vop2 { vdst, .. }
            | Inst::Vop2K { vdst, .. }
            | Inst::Vop3Vop2 { vdst, .. }
            | Inst::Vop3p { vdst, .. } => !self.vgpr_range_has_spill_shadow(*vdst, 2),
            Inst::Vop3 { op, vdst, .. } => {
                !matches!(op, VectorAlu3Op::ReadLaneB32 | VectorAlu3Op::WritelaneB32)
                    && !self.vgpr_range_has_spill_shadow(*vdst, 2)
            }
            Inst::Vop3Omod { inst, .. } | Inst::Vop3OpSel { inst, .. } => {
                self.is_pure_lane_masked_inst(inst)
            }
            Inst::Sdwa(i) => {
                (matches!(i.op, hamlet_rdna::SdwaOp::Vop1(op) if op != VectorAlu1Op::ReadFirstLaneB32)
                    || matches!(i.op, hamlet_rdna::SdwaOp::Vop2(_)))
                    && !self.vgpr_range_has_spill_shadow(i.vdst, 2)
            }
            Inst::Mubuf { vdata, .. }
            | Inst::Mtbuf { vdata, .. }
            | Inst::MubufAtomic { vdata, .. } => !self.vgpr_range_has_spill_shadow(*vdata, 4),
            Inst::Global { vdst, .. } => !self.vgpr_range_has_spill_shadow(*vdst, 4),
            Inst::Mimg(m) => {
                if m.op.is_bvh() || self.vgpr_range_has_spill_shadow(m.vdata, 4) {
                    return false;
                }
                if self.stage != ShaderStage::Pixel {
                    return true;
                }
                m.op.is_load()
                    || m.op.is_store()
                    || m.op.is_atomic()
                    || m.op == hamlet_rdna::MimgOp::GetResinfo
                    || m.op
                        .sample_mods()
                        .is_some_and(|sm| sm.lod || sm.lod_zero || sm.grad || sm.gather)
            }
            _ => false,
        }
    }

    /// True if `op` would emit its own per-instruction `if (active)` branch when `exec_always_active`
    /// is false, so coalescing even a 1-instruction run is a strict win.
    fn inst_has_own_active_branch(&self, op: &Inst) -> bool {
        match op {
            Inst::Mubuf { op, tfe, .. } => !self.is_branchless_mubuf_load(*op, *tfe),
            Inst::Mtbuf { .. } | Inst::MubufAtomic { .. } | Inst::Global { .. } => true,
            Inst::Mimg(m) => m.op.is_store() || m.op.is_atomic(),
            _ => false,
        }
    }

    /// Evaluate a scalar branch condition to a `ty_bool` SSA value (`true` iff branch taken ->
    /// `branch_target`).
    fn eval_branch_cond(&mut self, cond: BranchCond) -> u32 {
        match cond {
            BranchCond::Always => self.const_true,
            BranchCond::Scc0 | BranchCond::Scc1 => {
                let scc = self.scc_is_set();
                if matches!(cond, BranchCond::Scc0) {
                    self.op1(OP_LOGICAL_NOT, self.ty_bool, scc)
                } else {
                    scc
                }
            }
            BranchCond::VccZ | BranchCond::VccNz | BranchCond::ExecZ | BranchCond::ExecNz => {
                let is_vcc = matches!(cond, BranchCond::VccZ | BranchCond::VccNz);
                let op_cmp = if matches!(cond, BranchCond::VccZ | BranchCond::ExecZ) {
                    OP_I_EQUAL
                } else {
                    OP_I_NOT_EQUAL
                };
                if self.wave32 {
                    let lo = if is_vcc {
                        self.load_vcc_u32()
                    } else {
                        self.load_exec_u32()
                    };
                    let c0 = self.const_u32(0);
                    self.op2(op_cmp, self.ty_bool, lo, c0)
                } else if self.split_u32_masks() {
                    let (lo, hi) = if is_vcc {
                        self.load_vcc_pair()
                    } else {
                        self.load_exec_pair()
                    };
                    let both = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
                    let c0 = self.const_u32(0);
                    self.op2(op_cmp, self.ty_bool, both, c0)
                } else {
                    let mask = if is_vcc {
                        self.load_vcc_u64()
                    } else {
                        self.load_exec_u64()
                    };
                    let c0 = self.const_u64(0);
                    self.op2(op_cmp, self.ty_bool, mask, c0)
                }
            }
        }
    }

    /// Emit all instructions of basic block `bb`, returning `true` if the block explicitly wrote
    /// `var_pc_block` via `Branch` or `EndPgm`.
    ///
    /// In `fast_codegen` mode (non-probe):
    /// 1. Pre-scans `bb` for non-adjacent shared-base read-only `Smem` segments (`bb_smem_plan`),
    ///    hoisting 1 PT lookup + 1 `if (fits)` diamond at the anchor and prefetching all members.
    /// 2. Coalesces consecutive shared-base `Smem` bursts and consecutive raw/structured `Mubuf`
    ///    load bursts under ONE PT lookup + ONE `CONTIG_RUN` span check.
    /// 3. Tracks `ExecFullState` intra-BB (from `entry_exec_state` across `s_mov exec` /
    ///    `s_or exec, exec, s_saved` reconvergence), running full-EXEC sections with
    ///    `exec_always_active = true` (zero `if (lane_active)`, zero `OpSelect`).
    /// 4. Outside full-EXEC (non-quad), coalesces runs of `>= 6` pure per-lane instructions
    ///    (or `>= 1` branchy op) inside one `if (lane_active)` block, safely hoisting independent
    ///    pure non-EXEC SALU ops ahead of the block to merge adjacent VALU runs.
    pub(super) fn emit_block_insts(
        &mut self,
        bb: &hamlet_ir::BasicBlock,
        is_multi_block: bool,
        entry_exec_state: structured::ExecFullState,
        live_out: Option<BbLiveOut>,
    ) -> Result<bool, EmitError> {
        let do_mem_hoist = self.fast_codegen
            && self.opts.use_page_table
            && !self.sparse_va
            && !crate::legacy_bda()
            && self.opts.probe.is_none();
        let saved_plan = std::mem::take(&mut self.bb_smem_plan);
        let saved_live = std::mem::take(&mut self.bb_smem_live);
        let saved_prefetched = std::mem::take(&mut self.bb_smem_prefetched);
        let saved_idx = self.cur_inst_idx.take();
        if do_mem_hoist {
            self.bb_smem_plan = plan_bb_smem_segments(&bb.insts, self.wave32, &self.loop_smem_bases);
        }
        let res = self.emit_block_insts_inner(
            bb,
            is_multi_block,
            entry_exec_state,
            do_mem_hoist,
            live_out,
        );
        self.skip_dead_scc = false;
        self.bb_smem_plan = saved_plan;
        self.bb_smem_live = saved_live;
        self.bb_smem_prefetched = saved_prefetched;
        self.cur_inst_idx = saved_idx;
        res
    }

    /// True when emitting `op` at `inst_idx` may push one or more `OP_LABEL` instructions into
    /// `self.body` (requiring intra-BB SSA to flush and invalidate before executing `op`).
    fn inst_may_emit_label(&self, op: &Inst, inst_idx: usize) -> bool {
        let pt_outlined = self.fast_codegen && self.opts.use_page_table && !crate::legacy_bda();
        match op {
            Inst::Smem { op: sop, sdst, sbase, .. } => {
                if *sdst == ScalarDst::Null || self.bb_smem_prefetched.contains_key(&inst_idx) {
                    return false;
                }
                if self.bb_smem_plan.contains_key(&inst_idx) {
                    return true;
                }
                // Standalone 1-dword Smem loads emit 0 labels; standalone multi-dword Smem loads
                // outside loop-hoisted bases use `call_guest_load_dwords` (0 labels in `main`).
                if sop.dwords() == 1
                    || self.sparse_va
                    || (pt_outlined && !self.loop_smem_bases.contains_key(&(sop.is_buffer(), *sbase)))
                {
                    return false;
                }
                true
            }
            Inst::Mubuf { op: mop, tfe, .. } => {
                if self.is_branchless_mubuf_load(*mop, *tfe) {
                    return false;
                }
                !(pt_outlined
                    && self.exec_always_active
                    && !*tfe
                    && mop.is_load()
                    && !mop.is_format()
                    && mop.sub_dword().is_none())
            }
            Inst::Global { op: gop, .. } => {
                if self.sparse_va && self.exec_always_active {
                    return match gop.sub_dword_bytes() {
                        None => false,
                        Some(1) | Some(3) => !self.fast_codegen,
                        Some(_) => true,
                    };
                }
                !(pt_outlined
                    && self.exec_always_active
                    && gop.is_load()
                    && gop.sub_dword_bytes().is_none())
            }
            Inst::Mtbuf { .. }
            | Inst::MubufAtomic { .. }
            | Inst::Ds2 { .. }
            | Inst::ImageBvh64IntersectRay { .. }
            | Inst::Exp { .. }
            | Inst::Barrier => true,
            Inst::Ds { op, .. } => !matches!(op, DsOp::BpermuteB32 | DsOp::SwizzleB32),
            Inst::Mimg(m) => {
                self.emit_diag || m.op.is_store() || m.op.is_atomic() || m.op.is_bvh()
            }
            Inst::SoppHint { op: hamlet_rdna::SoppHintOp::SendMsg, .. } => {
                self.stage == ShaderStage::Mesh
            }
            Inst::Sop1 { .. }
            | Inst::Sop2 { .. }
            | Inst::Sopc { .. }
            | Inst::SopcExt { .. }
            | Inst::Sopk { .. }
            | Inst::SopkMovI32 { .. }
            | Inst::Vop1 { .. }
            | Inst::Vop3Vop1 { .. }
            | Inst::Vop2 { .. }
            | Inst::Vop2K { .. }
            | Inst::Vop3Vop2 { .. }
            | Inst::Vop3 { .. }
            | Inst::Vop3p { .. }
            | Inst::Vop3Omod { .. }
            | Inst::Vop3OpSel { .. }
            | Inst::VopCarry { .. }
            | Inst::Vopc { .. }
            | Inst::Vcmp { .. }
            | Inst::Sdwa(_)
            | Inst::Dpp(_)
            | Inst::Permlane { .. }
            | Inst::Vintrp { .. }
            | Inst::Vop3Interp { .. }
            | Inst::SetregImm32 { .. }
            | Inst::Branch { .. }
            | Inst::EndPgm
            | Inst::CodeEnd
            | Inst::Nop
            | Inst::WaitCnt(_)
            | Inst::SoppHint { .. }
            | Inst::Vop3Nop { .. } => false,
        }
    }

    fn emit_block_insts_inner(
        &mut self,
        bb: &hamlet_ir::BasicBlock,
        is_multi_block: bool,
        entry_exec_state: structured::ExecFullState,
        do_mem_hoist: bool,
        live_out: Option<BbLiveOut>,
    ) -> Result<bool, EmitError> {
        let ssa_eligible = self.fast_codegen
            && self.opts.probe.is_none()
            && !self.opts.verify_fp
            && !self.in_lifted_callback;
        let can_coalesce = self.fast_codegen
            && !self.exec_always_active
            && !self.quad_mode
            && self.opts.probe.is_none();
        let insts = &bb.insts;
        let scc_live_after: Option<Vec<bool>> = live_out.map(|lo| {
            let mut live = lo.scc;
            let mut v = vec![false; insts.len()];
            for idx in (0..insts.len()).rev() {
                v[idx] = live;
                if inst_writes_scc(&insts[idx].op) {
                    live = false;
                }
                if inst_reads_scc(&insts[idx].op) {
                    live = true;
                }
            }
            v
        });
        let scc_dead_at = |idx: usize| -> bool {
            scc_live_after.as_ref().is_some_and(|v| !v[idx])
        };
        if !can_coalesce {
            let mut terminated_pc = false;
            let mut i = 0usize;
            if ssa_eligible {
                self.enable_ssa();
            }
            while i < insts.len() {
                if do_mem_hoist {
                    if !self.bb_smem_prefetched.contains_key(&i)
                        && let Some((adv, burst)) =
                            try_collect_smem_burst(i, &insts[i..], &self.bb_smem_prefetched)
                    {
                        self.flush_and_invalidate_ssa();
                        self.emit_smem_burst(i, adv, &burst);
                        if ssa_eligible {
                            self.enable_ssa();
                        }
                        i += adv;
                        continue;
                    }
                    if let Some((adv, mkey, mloads)) = try_collect_mubuf_load_cluster(&insts[i..]) {
                        self.flush_and_invalidate_ssa();
                        self.emit_mubuf_load_cluster(mkey.srsrc, mkey.soffset, mkey.offen, mkey.idxen, mkey.vaddr, &mloads);
                        if ssa_eligible {
                            self.enable_ssa();
                        }
                        i += adv;
                        continue;
                    }
                }
                let d = &insts[i];
                let may_branch = self.inst_may_emit_label(&d.op, i);
                if may_branch {
                    self.flush_and_invalidate_ssa();
                }
                if matches!(d.op, Inst::Branch { .. } | Inst::EndPgm) {
                    terminated_pc = true;
                }
                self.cur_inst_idx = Some(i);
                self.skip_dead_scc = scc_dead_at(i);
                let r = self.emit_inst(d.pc_bytes, &d.op, bb.fallthrough, bb.branch_target, is_multi_block);
                self.skip_dead_scc = false;
                if r.is_err() {
                    self.abort_ssa();
                    return r.map(|()| terminated_pc);
                }
                if may_branch && ssa_eligible {
                    self.enable_ssa();
                }
                i += 1;
            }
            self.flush_and_invalidate_ssa_with_live(live_out);
            return Ok(terminated_pc);
        }

        let mut terminated_pc = false;
        let mut exec_state = entry_exec_state;
        let mut i = 0usize;
        if ssa_eligible {
            self.enable_ssa();
        }
        while i < insts.len() {
            if exec_state.exec_is_full {
                if do_mem_hoist
                    && !self.bb_smem_prefetched.contains_key(&i)
                    && let Some((adv, burst)) =
                        try_collect_smem_burst(i, &insts[i..], &self.bb_smem_prefetched)
                {
                    self.flush_and_invalidate_ssa();
                    self.emit_smem_burst(i, adv, &burst);
                    for k in i..i + adv {
                        exec_state = structured::step_exec_full_state(exec_state, &insts[k].op, self.wave32);
                    }
                    if ssa_eligible {
                        self.enable_ssa();
                    }
                    i += adv;
                    continue;
                }
                if do_mem_hoist && let Some((adv, mkey, mloads)) = try_collect_mubuf_load_cluster(&insts[i..]) {
                    self.flush_and_invalidate_ssa();
                    let saved = self.exec_always_active;
                    self.exec_always_active = true;
                    self.emit_mubuf_load_cluster(mkey.srsrc, mkey.soffset, mkey.offen, mkey.idxen, mkey.vaddr, &mloads);
                    self.exec_always_active = saved;
                    for k in i..i + adv {
                        exec_state = structured::step_exec_full_state(exec_state, &insts[k].op, self.wave32);
                    }
                    if ssa_eligible {
                        self.enable_ssa();
                    }
                    i += adv;
                    continue;
                }
                let d = &insts[i];
                if !inst_writes_exec(&d.op) {
                    let saved = self.exec_always_active;
                    self.exec_always_active = true;
                    let may_branch = self.inst_may_emit_label(&d.op, i);
                    if may_branch {
                        self.flush_and_invalidate_ssa();
                    }
                    if matches!(d.op, Inst::Branch { .. } | Inst::EndPgm) {
                        terminated_pc = true;
                    }
                    self.cur_inst_idx = Some(i);
                    self.skip_dead_scc = scc_dead_at(i);
                    let r = self.emit_inst(d.pc_bytes, &d.op, bb.fallthrough, bb.branch_target, is_multi_block);
                    self.skip_dead_scc = false;
                    self.exec_always_active = saved;
                    if r.is_err() {
                        self.abort_ssa();
                        return r.map(|()| terminated_pc);
                    }
                    exec_state = structured::step_exec_full_state(exec_state, &d.op, self.wave32);
                    if may_branch && ssa_eligible {
                        self.enable_ssa();
                    }
                    i += 1;
                    continue;
                }
                // `d.op` writes EXEC: emit normally below with `exec_always_active = false`,
                // then update `exec_state` (which may stay full or drop to non-full).
            }

            if do_mem_hoist
                && !self.bb_smem_prefetched.contains_key(&i)
                && let Some((adv, burst)) =
                    try_collect_smem_burst(i, &insts[i..], &self.bb_smem_prefetched)
            {
                self.flush_and_invalidate_ssa();
                self.emit_smem_burst(i, adv, &burst);
                for k in i..i + adv {
                    exec_state = structured::step_exec_full_state(exec_state, &insts[k].op, self.wave32);
                }
                if ssa_eligible {
                    self.enable_ssa();
                }
                i += adv;
                continue;
            }

            if !exec_state.exec_is_full && self.is_pure_lane_masked_inst(&insts[i].op) {
                // Scan pure lane-masked run, optionally bridging independent pure non-EXEC SALU
                // instructions that can be safely hoisted ahead of the `if (lane_active)` block
                // to merge adjacent VALU runs.
                let mut valu_indices: Vec<usize> = vec![i];
                let mut hoisted_salu: Vec<usize> = Vec::new();
                let mut pending_salu: Vec<usize> = Vec::new();
                let mut valu_read_sgprs = inst_read_sgpr_mask(&insts[i].op);
                let mut valu_reads_scc = inst_reads_scc(&insts[i].op);
                let mut pure_cnt = 1usize;
                let mut has_branchy = self.inst_has_own_active_branch(&insts[i].op);
                let mut end = i + 1;
                let mut committed_end = end;
                while end < insts.len() {
                    let op = &insts[end].op;
                    if self.is_pure_lane_masked_inst(op) {
                        if !pending_salu.is_empty() {
                            hoisted_salu.extend(pending_salu.drain(..));
                        }
                        valu_indices.push(end);
                        valu_read_sgprs |= inst_read_sgpr_mask(op);
                        valu_reads_scc |= inst_reads_scc(op);
                        pure_cnt += 1;
                        has_branchy |= self.inst_has_own_active_branch(op);
                        end += 1;
                        committed_end = end;
                    } else if self.is_noop_inst(op) {
                        end += 1;
                    } else if !valu_reads_scc && is_hoistable_pure_salu(op, valu_read_sgprs, self.wave32) {
                        pending_salu.push(end);
                        end += 1;
                    } else {
                        break;
                    }
                }
                let run_end = committed_end;
                if pure_cnt >= 6 || has_branchy {
                    // Emit any hoisted independent pure SALU ops BEFORE `if (lane_active)` in
                    // their original relative order (keeping SSA active across them).
                    for &sidx in &hoisted_salu {
                        let sd = &insts[sidx];
                        self.cur_inst_idx = Some(sidx);
                        self.skip_dead_scc = scc_dead_at(sidx);
                        let r = self.emit_inst(sd.pc_bytes, &sd.op, bb.fallthrough, bb.branch_target, is_multi_block);
                        self.skip_dead_scc = false;
                        if r.is_err() {
                            self.abort_ssa();
                            return r.map(|()| terminated_pc);
                        }
                        exec_state = structured::step_exec_full_state(exec_state, &sd.op, self.wave32);
                    }
                    let active = self.emit_lane_active();
                    self.flush_and_invalidate_ssa();
                    let lbl_do = self.id();
                    let lbl_merge = self.id();
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
                    self.body.push(inst(OP_LABEL, &[lbl_do]));
                    let saved = self.exec_always_active;
                    self.exec_always_active = true;
                    if ssa_eligible {
                        self.enable_ssa();
                    }
                    let mut vi = 0usize;
                    while vi < valu_indices.len() {
                        let j = valu_indices[vi];
                        // Try MUBUF load clustering when the next indices are contiguous in `insts`.
                        if do_mem_hoist
                            && let Some((adv, mkey, mloads)) =
                                try_collect_mubuf_load_cluster(&insts[j..run_end])
                            && hoisted_salu.iter().all(|&s| s < j || s >= j + adv)
                        {
                            self.flush_and_invalidate_ssa();
                            self.emit_mubuf_load_cluster(
                                mkey.srsrc,
                                mkey.soffset,
                                mkey.offen,
                                mkey.idxen,
                                mkey.vaddr,
                                &mloads,
                            );
                            if ssa_eligible {
                                self.enable_ssa();
                            }
                            while vi < valu_indices.len() && valu_indices[vi] < j + adv {
                                vi += 1;
                            }
                            continue;
                        }
                        let d = &insts[j];
                        let may_branch = self.inst_may_emit_label(&d.op, j);
                        if may_branch {
                            self.flush_and_invalidate_ssa();
                        }
                        self.cur_inst_idx = Some(j);
                        let r = self.emit_inst(d.pc_bytes, &d.op, bb.fallthrough, bb.branch_target, is_multi_block);
                        exec_state = structured::step_exec_full_state(exec_state, &d.op, self.wave32);
                        if r.is_err() {
                            self.exec_always_active = saved;
                            self.abort_ssa();
                            return r.map(|()| terminated_pc);
                        }
                        if may_branch && ssa_eligible {
                            self.enable_ssa();
                        }
                        vi += 1;
                    }
                    // If this coalesced block reaches BB exit (no remaining non-noop insts),
                    // dead registers at BB exit can skip flushing right here too.
                    let at_bb_exit = insts[run_end..].iter().all(|d| self.is_noop_inst(&d.op));
                    self.flush_and_invalidate_ssa_with_live(if at_bb_exit { live_out } else { None });
                    self.exec_always_active = saved;
                    self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                    self.body.push(inst(OP_LABEL, &[lbl_merge]));
                    if ssa_eligible {
                        self.enable_ssa();
                    }
                    i = run_end;
                    continue;
                }
            }

            let d = &insts[i];
            let may_branch = self.inst_may_emit_label(&d.op, i);
            if may_branch {
                self.flush_and_invalidate_ssa();
            }
            if matches!(d.op, Inst::Branch { .. } | Inst::EndPgm) {
                terminated_pc = true;
            }
            self.cur_inst_idx = Some(i);
            self.skip_dead_scc = scc_dead_at(i);
            let r = self.emit_inst(d.pc_bytes, &d.op, bb.fallthrough, bb.branch_target, is_multi_block);
            self.skip_dead_scc = false;
            if r.is_err() {
                self.abort_ssa();
                return r.map(|()| terminated_pc);
            }
            exec_state = structured::step_exec_full_state(exec_state, &d.op, self.wave32);
            if may_branch && ssa_eligible {
                self.enable_ssa();
            }
            i += 1;
        }
        self.flush_and_invalidate_ssa_with_live(live_out);
        Ok(terminated_pc)
    }

    /// Emit a consecutive burst of `>= 2` shared-base `Smem` loads under ONE page-table lookup
    /// (or ZERO when reusing a loop-preheader / BB-hoisted base) and ONE `CONTIG_RUN` span check.
    /// If `first_idx` is also a `bb_smem_plan` Anchor, prefetches all remaining non-adjacent
    /// read-only members (`m.idx >= first_idx + adv`) inside the SAME `if (fits)` diamond!
    fn emit_smem_burst(&mut self, first_idx: usize, adv: usize, burst: &SmemBurst) {
        let ro = self.fast_codegen && !burst.glc;
        let burst_min = burst.items.iter().map(|it| it.offset).min().unwrap();
        let burst_max_end = burst
            .items
            .iter()
            .map(|it| (it.offset as i64 - burst_min as i64) as u64 + 4 * it.dwords as u64)
            .max()
            .unwrap() as u32;

        // Check whether a loop-preheader hoisted base covers the entire burst with 0 PT lookups.
        let mut prefetch_extra: Vec<SmemPrefetchMember> = Vec::new();
        let (anchor_va, anchor_host, anchor_min_off, fits) = if let SmemSoffKey::Const(so_c) = burst.soff
            && burst_min >= 0
            && let Some(&hoisted) = self.loop_smem_bases.get(&(burst.is_buffer, burst.sbase))
            && let end_from_base = (burst_min as u64) + (so_c as u64) + (burst_max_end as u64)
            && end_from_base <= 0x40_0000
        {
            let base_off = (burst_min as u64) + (so_c as u64);
            let align = self.const_u64(!3u64);
            let va_un = if base_off == 0 {
                hoisted.raw_base
            } else {
                let c = self.const_u64(base_off);
                self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, c)
            };
            let host_un = if base_off == 0 {
                hoisted.host_base
            } else {
                let c = self.const_u64(base_off);
                self.op2(OP_I_ADD, self.ty_u64, hoisted.host_base, c)
            };
            let anchor_va = self.op2(OP_BITWISE_AND, self.ty_u64, va_un, align);
            let anchor_host = self.op2(OP_BITWISE_AND, self.ty_u64, host_un, align);
            let c_end = self.const_u32(end_from_base as u32);
            let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, hoisted.avail_bytes, c_end);
            (anchor_va, anchor_host, burst_min, fits)
        } else if let Some(SmemSegPlan::Member { seg_id }) = self.bb_smem_plan.get(&first_idx)
            && let Some(&sp) = self.bb_smem_live.get(seg_id)
        {
            debug_assert!(
                burst.items.iter().all(|it| it.offset >= sp.min_off),
                "Smem burst member offset below hoisted segment anchor min_off"
            );
            (sp.anchor_va, sp.anchor_host, sp.min_off, sp.fits)
        } else {
            // If `first_idx` is a segment Anchor, hoist the full segment span so later non-adjacent
            // loads in the same BB are prefetched inside this single `if (fits)` diamond.
            let (hoist_min, hoist_span, store_seg) = match self.bb_smem_plan.get(&first_idx).cloned() {
                Some(SmemSegPlan::Anchor { seg_id, min_off, span_bytes, members }) => {
                    for m in members {
                        if m.idx >= first_idx + adv {
                            prefetch_extra.push(m);
                        }
                    }
                    (min_off, span_bytes, Some(seg_id))
                }
                _ => (burst_min, burst_max_end, None),
            };
            let mut anchor_va = self.smem_raw_base_uniform(burst.is_buffer, burst.sbase);
            match burst.soff {
                SmemSoffKey::Const(0) => {}
                SmemSoffKey::Const(c) => {
                    let c64 = self.const_u64(c as u64);
                    anchor_va = self.op2(OP_I_ADD, self.ty_u64, anchor_va, c64);
                }
                SmemSoffKey::Sgpr(s) => {
                    let mut so = self.read_sgpr(s);
                    if !self.single_lane && !self.in_lifted_callback {
                        so = self.subgroup_broadcast_first_u32(so);
                    }
                    let so64 = self.zext64(so);
                    anchor_va = self.op2(OP_I_ADD, self.ty_u64, anchor_va, so64);
                }
            }
            let align = self.const_u64(!3u64);
            anchor_va = self.op2(OP_BITWISE_AND, self.ty_u64, anchor_va, align);
            if hoist_min != 0 {
                let c_min = self.const_u64(hoist_min as i64 as u64);
                anchor_va = self.op2(OP_I_ADD, self.ty_u64, anchor_va, c_min);
            }
            let (lo_page, avail_bytes, off32) = self.page_entry_with_run(anchor_va);
            let off64 = self.zext64(off32);
            let anchor_host = self.op2(OP_I_ADD, self.ty_u64, lo_page, off64);
            let c_span = self.const_u32(hoist_span);
            let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, avail_bytes, c_span);
            if let Some(seg_id) = store_seg {
                self.bb_smem_live.insert(
                    seg_id,
                    BbSmemSpan { anchor_va, anchor_host, min_off: hoist_min, fits },
                );
            }
            (anchor_va, anchor_host, hoist_min, fits)
        };

        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        // Fast branch: straight-line contiguous BDA loads for the entire burst + prefetched members.
        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        for item in &burst.items {
            let delta = (item.offset as i64 - anchor_min_off as i64) as u64;
            let host = if delta == 0 {
                anchor_host
            } else {
                let c = self.const_u64(delta);
                self.op2(OP_I_ADD, self.ty_u64, anchor_host, c)
            };
            let vals = self.load_psb_dwords_direct_mode(host, item.dwords, ro);
            for (k, v) in vals.into_iter().enumerate() {
                self.write_sgpr(item.sdst.wrapping_add(k as u8), v);
            }
        }
        let mut fast_extra: Vec<Vec<u32>> = Vec::with_capacity(prefetch_extra.len());
        for m in &prefetch_extra {
            let delta = (m.offset as i64 - anchor_min_off as i64) as u64;
            let host = if delta == 0 {
                anchor_host
            } else {
                let c = self.const_u64(delta);
                self.op2(OP_I_ADD, self.ty_u64, anchor_host, c)
            };
            fast_extra.push(self.load_psb_dwords_direct_mode(host, m.dwords, true));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        // Slow branch: cold fallback per load.
        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        for item in &burst.items {
            let delta = (item.offset as i64 - anchor_min_off as i64) as u64;
            let va = if delta == 0 {
                anchor_va
            } else {
                let c = self.const_u64(delta);
                self.op2(OP_I_ADD, self.ty_u64, anchor_va, c)
            };
            let vals = self.call_fallback_load_dwords(va, item.dwords, ro);
            for (k, v) in vals.into_iter().enumerate() {
                self.write_sgpr(item.sdst.wrapping_add(k as u8), v);
            }
        }
        let mut slow_extra: Vec<Vec<u32>> = Vec::with_capacity(prefetch_extra.len());
        for m in &prefetch_extra {
            let delta = (m.offset as i64 - anchor_min_off as i64) as u64;
            let va = if delta == 0 {
                anchor_va
            } else {
                let c = self.const_u64(delta);
                self.op2(OP_I_ADD, self.ty_u64, anchor_va, c)
            };
            slow_extra.push(self.call_fallback_load_dwords(va, m.dwords, true));
        }
        let pred_slow = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        for (m, (fvs, svs)) in prefetch_extra
            .iter()
            .zip(fast_extra.into_iter().zip(slow_extra))
        {
            let mut mvals = Vec::with_capacity(m.dwords as usize);
            for (fv, sv) in fvs.into_iter().zip(svs) {
                let r = self.id();
                self.body.push(inst(OP_PHI, &[self.ty_u32, r, fv, lbl_fast, sv, pred_slow]));
                mvals.push(r);
            }
            self.bb_smem_prefetched.insert(m.idx, mvals);
        }
    }
}

/// True if `op` is a pure non-EXEC SALU instruction that can be safely hoisted ahead of a
/// preceding pure lane-masked VALU run (`valu_read_sgprs` = SGPRs read by that VALU run).
fn is_hoistable_pure_salu(op: &Inst, valu_read_sgprs: u128, wave32: bool) -> bool {
    if inst_writes_exec(op) {
        return false;
    }
    let bad_op = |o: Operand| {
        matches!(
            o,
            Operand::VccLo
                | Operand::VccHi
                | Operand::VccZ
                | Operand::ExecLo
                | Operand::ExecHi
                | Operand::ExecZ
                | Operand::M0
        )
    };
    let bad_dst = |d: ScalarDst| {
        matches!(
            d,
            ScalarDst::VccLo
                | ScalarDst::VccHi
                | ScalarDst::ExecLo
                | ScalarDst::ExecHi
                | ScalarDst::M0
        )
    };
    match *op {
        Inst::Sop1 { op: sop, sdst, src0 } => {
            if matches!(
                sop,
                ScalarAlu1Op::GetPcB64 | ScalarAlu1Op::SetPcB64 | ScalarAlu1Op::SwapPcB64
            ) || bad_dst(sdst)
                || bad_op(src0)
            {
                return false;
            }
        }
        Inst::Sop2 { sdst, src0, src1, .. } => {
            if bad_dst(sdst) || bad_op(src0) || bad_op(src1) {
                return false;
            }
        }
        Inst::Sopc { src0, src1, .. } | Inst::SopcExt { src0, src1, .. } => {
            if bad_op(src0) || bad_op(src1) {
                return false;
            }
        }
        Inst::Sopk { op: kop, sdst, .. } => {
            if kop.is_waitcnt() || bad_dst(sdst) {
                return false;
            }
        }
        Inst::SopkMovI32 { sdst, .. } => {
            if bad_dst(sdst) {
                return false;
            }
        }
        _ => return false,
    }
    let mut written = [false; 106];
    mark_written_sgprs(&mut written, op, wave32);
    for (s, &w) in written.iter().enumerate() {
        if w && ((valu_read_sgprs >> s) & 1) != 0 {
            return false;
        }
    }
    true
}

/// True if `op` may store to global/buffer/image memory, execute an atomic/barrier/export, or
/// issue a `glc` scalar load (preventing read-only `Smem` prefetch hoisting across it).
fn inst_may_write_mem_or_barrier(op: &Inst) -> bool {
    match op {
        Inst::Barrier | Inst::MubufAtomic { .. } | Inst::Exp { .. } => true,
        Inst::Mubuf { op, .. } => !op.is_load(),
        Inst::Mtbuf { op, .. } => !op.is_load(),
        Inst::Global { op, .. } => !op.is_load(),
        Inst::Mimg(m) => m.op.is_store() || m.op.is_atomic(),
        Inst::Smem { glc, .. } => *glc,
        _ => false,
    }
}

/// Normalized `Smem` `soffset` key for shared-base clustering and BB segment hoisting.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SmemSoffKey {
    Const(u32),
    Sgpr(u8),
}

fn smem_soff_key(soffset: Option<Operand>) -> Option<SmemSoffKey> {
    match soffset {
        None | Some(Operand::Null) => Some(SmemSoffKey::Const(0)),
        Some(Operand::InlineInt(v)) if v >= 0 => Some(SmemSoffKey::Const(v as u32)),
        Some(Operand::Literal(v)) => Some(SmemSoffKey::Const(v)),
        Some(Operand::Sgpr(s)) if s < 106 => Some(SmemSoffKey::Sgpr(s)),
        _ => None,
    }
}

struct SmemBurstItem {
    sdst: u8,
    offset: i32,
    dwords: u32,
}

struct SmemBurst {
    is_buffer: bool,
    sbase: u8,
    soff: SmemSoffKey,
    glc: bool,
    items: Vec<SmemBurstItem>,
}

fn sdst_overlaps_smem_key(sdst: u8, dwords: u32, is_buffer: bool, sbase: u8, soff: SmemSoffKey) -> bool {
    let base_regs = if is_buffer { 4u16 } else { 2u16 };
    let d_lo = sdst as u16;
    let d_hi = d_lo + dwords as u16;
    let b_lo = sbase as u16;
    let b_hi = b_lo + base_regs;
    if d_lo < b_hi && b_lo < d_hi {
        return true;
    }
    if let SmemSoffKey::Sgpr(s) = soff {
        let su = s as u16;
        if su >= d_lo && su < d_hi {
            return true;
        }
    }
    false
}

/// Mark every SGPR (`0..106`) potentially written by `inst_ref`.
pub(super) fn mark_written_sgprs(written: &mut [bool; 106], inst_ref: &Inst, wave32: bool) {
    let mut mark_range = |first: u8, count: u8| {
        for k in 0..count {
            let s = first.wrapping_add(k) as usize;
            if s < written.len() {
                written[s] = true;
            }
        }
    };
    let mask_w = if wave32 { 1 } else { 2 };
    match *inst_ref {
        Inst::Sop1 { op, sdst: ScalarDst::Sgpr(s), .. } => mark_range(s, op.widths().0),
        Inst::Sop2 { op, sdst: ScalarDst::Sgpr(s), .. } => mark_range(s, op.widths().0),
        Inst::SopkMovI32 { sdst: ScalarDst::Sgpr(s), .. } => mark_range(s, 1),
        Inst::Sopk { op, sdst: ScalarDst::Sgpr(s), .. } if !op.is_waitcnt() => mark_range(s, 1),
        Inst::Smem { op, sdst: ScalarDst::Sgpr(s), .. } => mark_range(s, op.dwords()),
        Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, vdst, .. } => mark_range(vdst, 1),
        Inst::VopCarry { sdst: ScalarDst::Sgpr(s), .. }
        | Inst::Vopc { dst: ScalarDst::Sgpr(s), .. }
        | Inst::Vcmp { dst: ScalarDst::Sgpr(s), .. } => mark_range(s, mask_w),
        Inst::Sdwa(ref i) if matches!(i.op, hamlet_rdna::SdwaOp::Vopc(_)) => {
            if let ScalarDst::Sgpr(s) = i.sdst {
                mark_range(s, mask_w);
            }
        }
        Inst::Vop3OpSel { ref inst, .. } | Inst::Vop3Omod { ref inst, .. } => {
            mark_written_sgprs(written, inst, wave32);
        }
        _ => {}
    }
}

/// Pre-scan a basic block for multi-load read-only (`!glc`) `Smem` segments sharing
/// `(is_buffer, sbase, soff)` with no intervening memory store/atomic/barrier or `sbase`/`soff`
/// clobber, so the anchor hoists ONE PT lookup + ONE `if (fits)` diamond and prefetches every
/// member into `OpPhi` SSA values (eliminating per-member 3-label diamonds).
fn plan_bb_smem_segments(
    insts: &[hamlet_rdna::DecodedInst],
    wave32: bool,
    loop_hoisted: &HashMap<(bool, u8), HoistedSmemBase>,
) -> HashMap<usize, SmemSegPlan> {
    type Key = (bool, u8, SmemSoffKey);
    struct ActiveSeg {
        seg_id: usize,
        items: Vec<SmemPrefetchMember>,
        multi_dword_cnt: usize,
        total_dwords: u32,
        min_off: i32,
        max_end: i64,
    }
    let mut active: HashMap<Key, ActiveSeg> = HashMap::new();
    let mut plan: HashMap<usize, SmemSegPlan> = HashMap::new();
    let mut next_seg_id = 0usize;

    let flush_seg = |seg: ActiveSeg, plan: &mut HashMap<usize, SmemSegPlan>| {
        // Coalesce `>= 3` loads (or `>= 2` multi-dword loads, which saves both a PT load and a
        // 3-label diamond even for a pair).
        if seg.items.len() >= 3 || (seg.items.len() >= 2 && seg.multi_dword_cnt >= 2) {
            let span = seg.max_end - seg.min_off as i64;
            if span > 0 && span <= 0x3F_0000 {
                let anchor_idx = seg.items[0].idx;
                let members = seg.items[1..].to_vec();
                for m in &members {
                    plan.insert(m.idx, SmemSegPlan::Member { seg_id: seg.seg_id });
                }
                plan.insert(
                    anchor_idx,
                    SmemSegPlan::Anchor {
                        seg_id: seg.seg_id,
                        min_off: seg.min_off,
                        span_bytes: span as u32,
                        members,
                    },
                );
            }
        }
    };

    for (idx, d) in insts.iter().enumerate() {
        // Never prefetch read-only Smem loads across a memory store, atomic, barrier, or `glc`.
        if inst_may_write_mem_or_barrier(&d.op) {
            for (_, seg) in active.drain() {
                flush_seg(seg, &mut plan);
            }
            continue;
        }
        if let Inst::Smem { op, sdst: ScalarDst::Sgpr(_), sbase, soffset, offset, glc: false, .. } = d.op
            && (offset & 3) == 0
            && (sbase as u16) + if op.is_buffer() { 4 } else { 2 } <= 106
            && !loop_hoisted.contains_key(&(op.is_buffer(), sbase))
            && let Some(soff) = smem_soff_key(soffset)
        {
            let key = (op.is_buffer(), sbase, soff);
            let dwords = op.dwords() as u32;
            let end_i64 = offset as i64 + 4 * dwords as i64;
            let item = SmemPrefetchMember { idx, offset, dwords };
            let is_multi = usize::from(dwords > 1);
            match active.get_mut(&key) {
                Some(seg) => {
                    let new_min = seg.min_off.min(offset);
                    let new_max = seg.max_end.max(end_i64);
                    // Cap prefetch distance and live prefetched dwords so hoisting does not drag
                    // excessive live SGPRs across huge basic blocks (avoiding SGPR->VGPR spills).
                    let within_window = idx.saturating_sub(seg.items[0].idx) <= 64
                        && seg.total_dwords + dwords <= 16;
                    if new_max - new_min as i64 <= 0x3F_0000 && within_window {
                        seg.items.push(item);
                        seg.multi_dword_cnt += is_multi;
                        seg.total_dwords += dwords;
                        seg.min_off = new_min;
                        seg.max_end = new_max;
                    } else {
                        let old = active.remove(&key).unwrap();
                        flush_seg(old, &mut plan);
                        let seg_id = next_seg_id;
                        next_seg_id += 1;
                        active.insert(
                            key,
                            ActiveSeg {
                                seg_id,
                                items: vec![item],
                                multi_dword_cnt: is_multi,
                                total_dwords: dwords,
                                min_off: offset,
                                max_end: end_i64,
                            },
                        );
                    }
                }
                None => {
                    let seg_id = next_seg_id;
                    next_seg_id += 1;
                    active.insert(
                        key,
                        ActiveSeg {
                            seg_id,
                            items: vec![item],
                            multi_dword_cnt: is_multi,
                            total_dwords: dwords,
                            min_off: offset,
                            max_end: end_i64,
                        },
                    );
                }
            }
        }
        // Invalidate any active segment whose `sbase` or `soff` SGPR is written by `d.op`.
        let mut written = [false; 106];
        mark_written_sgprs(&mut written, &d.op, wave32);
        let invalidated: Vec<Key> = active
            .keys()
            .copied()
            .filter(|&(is_buf, sbase, soff)| {
                let regs = if is_buf { 4 } else { 2 };
                let base_hit = (0..regs).any(|k| {
                    let s = sbase.wrapping_add(k) as usize;
                    s < written.len() && written[s]
                });
                let soff_hit = matches!(soff, SmemSoffKey::Sgpr(s) if (s as usize) < written.len() && written[s as usize]);
                base_hit || soff_hit
            })
            .collect();
        for k in invalidated {
            if let Some(seg) = active.remove(&k) {
                flush_seg(seg, &mut plan);
            }
        }
    }
    for (_, seg) in active {
        flush_seg(seg, &mut plan);
    }
    plan
}

/// Try to collect `>= 2` consecutive shared-base `Smem` loads starting at `insts[0]`
/// (bridging `Nop`/`WaitCnt`/`SoppHint`), stopping before any already-prefetched load.
/// Returns `(instructions_consumed, SmemBurst)`.
fn try_collect_smem_burst(
    first_idx: usize,
    insts: &[hamlet_rdna::DecodedInst],
    prefetched: &HashMap<usize, Vec<u32>>,
) -> Option<(usize, SmemBurst)> {
    let Inst::Smem { op, sdst: ScalarDst::Sgpr(sdst0), sbase, soffset, offset, glc, .. } = insts.first()?.op else {
        return None;
    };
    if (offset & 3) != 0 || (sbase as u16) + if op.is_buffer() { 4 } else { 2 } > 106 {
        return None;
    }
    let soff = smem_soff_key(soffset)?;
    let is_buffer = op.is_buffer();
    let dwords0 = op.dwords() as u32;
    let mut items = vec![SmemBurstItem { sdst: sdst0, offset, dwords: dwords0 }];
    if sdst_overlaps_smem_key(sdst0, dwords0, is_buffer, sbase, soff) {
        return None;
    }
    let mut min_off = offset;
    let mut max_end = offset as i64 + 4 * dwords0 as i64;
    let mut end = 1usize;
    let mut last_real = 1usize;
    while end < insts.len() {
        if prefetched.contains_key(&(first_idx + end)) {
            break;
        }
        match insts[end].op {
            Inst::Nop | Inst::WaitCnt(_) | Inst::SoppHint { .. } | Inst::Vop3Nop { .. } => {
                end += 1;
            }
            Inst::Smem {
                op: op2,
                sdst: ScalarDst::Sgpr(sdst2),
                sbase: sbase2,
                soffset: soffset2,
                offset: offset2,
                glc: glc2,
                ..
            } if op2.is_buffer() == is_buffer
                && sbase2 == sbase
                && glc2 == glc
                && (offset2 & 3) == 0
                && smem_soff_key(soffset2) == Some(soff) =>
            {
                let dw2 = op2.dwords() as u32;
                let new_min = min_off.min(offset2);
                let new_max = max_end.max(offset2 as i64 + 4 * dw2 as i64);
                if new_max - new_min as i64 > 0x3F_0000 {
                    break;
                }
                min_off = new_min;
                max_end = new_max;
                items.push(SmemBurstItem { sdst: sdst2, offset: offset2, dwords: dw2 });
                end += 1;
                last_real = end;
                if sdst_overlaps_smem_key(sdst2, dw2, is_buffer, sbase, soff) {
                    break;
                }
            }
            _ => break,
        }
    }
    if items.len() < 2 {
        return None;
    }
    Some((last_real, SmemBurst { is_buffer, sbase, soff, glc, items }))
}

struct MubufClusterKey {
    srsrc: u8,
    soffset: Option<Operand>,
    offen: bool,
    idxen: bool,
    vaddr: u8,
}

fn vdata_overlaps_vaddr(vdata: u8, dwords: u8, offen: bool, idxen: bool, vaddr: u8) -> bool {
    let addr_regs = u8::from(offen) + u8::from(idxen);
    if addr_regs == 0 {
        return false;
    }
    let d_lo = vdata as u16;
    let d_hi = d_lo + dwords as u16;
    let a_lo = vaddr as u16;
    let a_hi = a_lo + addr_regs as u16;
    d_lo < a_hi && a_lo < d_hi
}

/// Try to collect `>= 2` consecutive raw/structured `MUBUF` dword loads sharing identical
/// `(srsrc, soffset, offen, idxen, vaddr)` (bridging `Nop`/`WaitCnt`/`SoppHint`).
fn try_collect_mubuf_load_cluster(
    insts: &[hamlet_rdna::DecodedInst],
) -> Option<(usize, MubufClusterKey, Vec<(hamlet_rdna::MubufOp, u8, u16)>)> {
    let Inst::Mubuf { op, vdata, vaddr, srsrc, soffset, offset, offen, idxen, tfe, .. } = insts.first()?.op else {
        return None;
    };
    if tfe || !op.is_load() || op.is_format() || op.sub_dword().is_some() {
        return None;
    }
    let dw0 = op.data_dwords();
    if vdata_overlaps_vaddr(vdata, dw0, offen, idxen, vaddr) {
        return None;
    }
    let mut loads = vec![(op, vdata, offset)];
    let mut min_off = offset as u32;
    let mut max_end = offset as u32 + 4 * dw0 as u32;
    let mut end = 1usize;
    let mut last_real = 1usize;
    while end < insts.len() {
        match insts[end].op {
            Inst::Nop | Inst::WaitCnt(_) | Inst::SoppHint { .. } | Inst::Vop3Nop { .. } => {
                end += 1;
            }
            Inst::Mubuf {
                op: op2,
                vdata: vdata2,
                vaddr: vaddr2,
                srsrc: srsrc2,
                soffset: soffset2,
                offset: offset2,
                offen: offen2,
                idxen: idxen2,
                tfe: tfe2,
                ..
            } if !tfe2
                && op2.is_load()
                && !op2.is_format()
                && op2.sub_dword().is_none()
                && srsrc2 == srsrc
                && soffset2 == soffset
                && offen2 == offen
                && idxen2 == idxen
                && (!offen && !idxen || vaddr2 == vaddr) =>
            {
                let dw2 = op2.data_dwords();
                let new_min = min_off.min(offset2 as u32);
                let new_max = max_end.max(offset2 as u32 + 4 * dw2 as u32);
                if new_max - new_min > 0x3F_0000 {
                    break;
                }
                min_off = new_min;
                max_end = new_max;
                loads.push((op2, vdata2, offset2));
                end += 1;
                last_real = end;
                if vdata_overlaps_vaddr(vdata2, dw2, offen, idxen, vaddr) {
                    break;
                }
            }
            _ => break,
        }
    }
    if loads.len() < 2 {
        return None;
    }
    Some((
        last_real,
        MubufClusterKey { srsrc, soffset, offen, idxen, vaddr },
        loads,
    ))
}

fn writes_exec_dst(dst: ScalarDst) -> bool {
    matches!(dst, ScalarDst::ExecLo | ScalarDst::ExecHi)
}

pub(crate) fn inst_writes_exec(op: &Inst) -> bool {
    match op {
        Inst::Sop1 { op, sdst, .. } => {
            writes_exec_dst(*sdst) || op.is_saveexec() || op.is_wrexec()
        }
        Inst::Sop2 { sdst, .. }
        | Inst::SopkMovI32 { sdst, .. }
        | Inst::Sopk { sdst, .. }
        | Inst::VopCarry { sdst, .. }
        | Inst::Smem { sdst, .. } => writes_exec_dst(*sdst),
        Inst::Vopc { dst, .. } => writes_exec_dst(*dst),
        Inst::Vcmp { op, dst, .. } => op.cmpx || writes_exec_dst(*dst),
        Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, vdst, .. } => *vdst == 126 || *vdst == 127,
        Inst::Sdwa(i) => matches!(
            i.op,
            hamlet_rdna::SdwaOp::Vopc(op) if op.cmpx || writes_exec_dst(i.sdst)
        ),
        Inst::Dpp(i) => matches!(i.op, hamlet_rdna::DppOp::Vopc(op) if op.cmpx),
        Inst::Vop3Omod { inst, .. } | Inst::Vop3OpSel { inst, .. } => inst_writes_exec(inst),
        Inst::Vop1 { .. }
        | Inst::Vop3Vop1 { .. }
        | Inst::Vop3 { .. }
        | Inst::Nop
        | Inst::EndPgm
        | Inst::WaitCnt(_)
        | Inst::Barrier
        | Inst::Branch { .. }
        | Inst::Sopc { .. }
        | Inst::SopcExt { .. }
        | Inst::Vop2 { .. }
        | Inst::Vop2K { .. }
        | Inst::Vop3Vop2 { .. }
        | Inst::Vop3p { .. }
        | Inst::Permlane { .. }
        | Inst::Global { .. }
        | Inst::Ds { .. }
        | Inst::Ds2 { .. }
        | Inst::ImageBvh64IntersectRay { .. }
        | Inst::CodeEnd
        | Inst::SoppHint { .. }
        | Inst::Mubuf { .. }
        | Inst::Mtbuf { .. }
        | Inst::MubufAtomic { .. }
        | Inst::Mimg(_)
        | Inst::Exp { .. }
        | Inst::Vintrp { .. }
        | Inst::Vop3Nop { .. }
        | Inst::SetregImm32 { .. }
        | Inst::Vop3Interp { .. } => false,
    }
}

/// Conservative check: `true` if any instruction in `ir` can modify `EXEC`.
fn shader_writes_exec(ir: &IrModule) -> bool {
    ir.blocks.iter().any(|bb| bb.insts.iter().any(|d| inst_writes_exec(&d.op)))
}

/// `true` if any instruction in `ir` can emit a guest memory store or atomic through
/// [`SpvBuilder::store_page_base`], so entry hoisting of `null`/`sink` page-table entries pays off.
/// (If a store path is not pre-detected here, `store_page_base` falls back to inline loads.)
fn shader_has_mem_stores(ir: &IrModule) -> bool {
    ir.blocks.iter().any(|bb| {
        bb.insts.iter().any(|d| match &d.op {
            Inst::Mubuf { op, .. } => !op.is_load(),
            Inst::Mtbuf { op, .. } => !op.is_load(),
            Inst::Global { op, .. } => !op.is_load(),
            Inst::MubufAtomic { .. } => true,
            _ => false,
        })
    })
}

/// Registers provably written before first read on all reachable paths from block 0 (safe to
/// omit entry zero-initialization, shrinking live-in register ranges across large CFGs).
#[derive(Default)]
struct DefAssignedEntry {
    sgpr_mask: u128,
    vgpr_mask: [u64; 4],
    spill_slots: BTreeSet<(u8, u32)>,
}

impl DefAssignedEntry {
    fn sgpr(&self, s: u8) -> bool {
        (s as u32) < 106 && ((self.sgpr_mask >> s) & 1) != 0
    }

    fn vgpr(&self, v: u8) -> bool {
        ((self.vgpr_mask[(v >> 6) as usize] >> (v & 63)) & 1) != 0
    }
}

fn sgpr_bit_range(base: u8, count: u8) -> u128 {
    let mut m = 0u128;
    for k in 0..count {
        let s = base.wrapping_add(k);
        if s < 106 {
            m |= 1u128 << s;
        }
    }
    m
}

fn operand_read_sgpr_mask(op: Operand, width: u8) -> u128 {
    if let Operand::Sgpr(s) = op {
        sgpr_bit_range(s, width)
    } else {
        0
    }
}

/// `true` if `Sop1` conditionally writes or read-modify-writes `sdst` (so `sdst` is also read
/// and NOT unconditionally overwritten).
fn sop1_is_conditional_or_rmw(op: ScalarAlu1Op) -> bool {
    matches!(
        op,
        ScalarAlu1Op::CmovB32
            | ScalarAlu1Op::CmovB64
            | ScalarAlu1Op::Bitset0B32
            | ScalarAlu1Op::Bitset0B64
            | ScalarAlu1Op::Bitset1B32
            | ScalarAlu1Op::Bitset1B64
    )
}

/// Conservative bitmask of SGPRs (`0..106`) potentially read by `inst_ref`.
/// Exhaustive over all `Inst` variants so no SGPR-reading instruction is silently missed.
pub(super) fn inst_read_sgpr_mask(inst_ref: &Inst) -> u128 {
    match *inst_ref {
        Inst::Sop1 { op, sdst, src0 } => {
            let mut r = operand_read_sgpr_mask(src0, op.widths().1.max(1));
            if sop1_is_conditional_or_rmw(op)
                && let ScalarDst::Sgpr(s) = sdst
            {
                r |= sgpr_bit_range(s, op.widths().0.max(1));
            }
            r
        }
        Inst::Sop2 { op, src0, src1, .. } => {
            operand_read_sgpr_mask(src0, op.widths().1.max(1))
                | operand_read_sgpr_mask(src1, op.widths().2.max(1))
        }
        Inst::Sopc { src0, src1, .. } => {
            operand_read_sgpr_mask(src0, 1) | operand_read_sgpr_mask(src1, 1)
        }
        Inst::SopcExt { src0, src1, .. } => {
            operand_read_sgpr_mask(src0, 2) | operand_read_sgpr_mask(src1, 2)
        }
        Inst::Sopk { sdst: ScalarDst::Sgpr(s), .. } => sgpr_bit_range(s, 1),
        Inst::Sopk { .. } | Inst::SopkMovI32 { .. } => 0,
        Inst::Smem { op, sbase, soffset, .. } => {
            sgpr_bit_range(sbase, if op.is_buffer() { 4 } else { 2 })
                | soffset.map_or(0, |o| operand_read_sgpr_mask(o, 1))
        }
        Inst::Mubuf { srsrc, soffset, .. }
        | Inst::Mtbuf { srsrc, soffset, .. }
        | Inst::MubufAtomic { srsrc, soffset, .. } => {
            sgpr_bit_range(srsrc, 4) | soffset.map_or(0, |o| operand_read_sgpr_mask(o, 1))
        }
        Inst::Mimg(ref m) => {
            let mut r = sgpr_bit_range(m.srsrc, 8);
            if m.op.uses_sampler() {
                r |= sgpr_bit_range(m.ssamp, 4);
            }
            r
        }
        Inst::Global { saddr, .. } => saddr.map_or(0, |s| sgpr_bit_range(s, 2)),
        Inst::Vop1 { src0, .. } | Inst::Vop3Vop1 { src0, .. } => operand_read_sgpr_mask(src0, 2),
        Inst::Vop2 { src0, .. } | Inst::Vop2K { src0, .. } => operand_read_sgpr_mask(src0, 2),
        Inst::Vop3Vop2 { src0, src1, src2, .. } => {
            operand_read_sgpr_mask(src0, 2)
                | operand_read_sgpr_mask(src1, 2)
                | operand_read_sgpr_mask(src2, 2)
        }
        Inst::Vop3 { src0, src1, src2, .. } | Inst::Vop3p { src0, src1, src2, .. } => {
            operand_read_sgpr_mask(src0, 2)
                | operand_read_sgpr_mask(src1, 2)
                | operand_read_sgpr_mask(src2, 2)
        }
        Inst::Vopc { src0, .. } => operand_read_sgpr_mask(src0, 2),
        Inst::Vcmp { src0, src1, .. } => {
            operand_read_sgpr_mask(src0, 2) | operand_read_sgpr_mask(src1, 2)
        }
        Inst::VopCarry { src0, src1, carry_in, .. } => {
            operand_read_sgpr_mask(src0, 1)
                | operand_read_sgpr_mask(src1, 1)
                | carry_in.map_or(0, |o| operand_read_sgpr_mask(o, 2))
        }
        Inst::Permlane { src0, src1, src2, .. } => {
            operand_read_sgpr_mask(src0, 1)
                | operand_read_sgpr_mask(src1, 1)
                | operand_read_sgpr_mask(src2, 1)
        }
        Inst::Sdwa(ref i) => {
            operand_read_sgpr_mask(i.src0.operand, 1)
                | i.src1.map_or(0, |s| operand_read_sgpr_mask(s.operand, 1))
        }
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => {
            inst_read_sgpr_mask(inst)
        }
        Inst::Vop3Interp { src, src2, .. } => {
            operand_read_sgpr_mask(src, 1) | operand_read_sgpr_mask(src2, 1)
        }
        Inst::ImageBvh64IntersectRay { .. } => sgpr_bit_range(0, 106),
        Inst::Nop
        | Inst::EndPgm
        | Inst::WaitCnt(_)
        | Inst::Barrier
        | Inst::Branch { .. }
        | Inst::Ds { .. }
        | Inst::Ds2 { .. }
        | Inst::CodeEnd
        | Inst::SoppHint { .. }
        | Inst::Exp { .. }
        | Inst::Vintrp { .. }
        | Inst::Vop3Nop { .. }
        | Inst::SetregImm32 { .. }
        | Inst::Dpp(_) => 0,
    }
}

/// Bitmask of SGPRs (`0..106`) unconditionally written by `inst_ref`.
pub(super) fn inst_must_write_sgpr_mask(inst_ref: &Inst, wave32: bool) -> u128 {
    let mask_w = if wave32 { 1 } else { 2 };
    match *inst_ref {
        Inst::Sop1 { op, sdst: ScalarDst::Sgpr(s), .. } if !sop1_is_conditional_or_rmw(op) => {
            sgpr_bit_range(s, op.widths().0)
        }
        Inst::Sop2 { op, sdst: ScalarDst::Sgpr(s), .. } => sgpr_bit_range(s, op.widths().0),
        Inst::SopkMovI32 { sdst: ScalarDst::Sgpr(s), .. } => sgpr_bit_range(s, 1),
        Inst::Smem { op, sdst: ScalarDst::Sgpr(s), .. } => sgpr_bit_range(s, op.dwords()),
        Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, vdst, .. }
        | Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, vdst, .. } => sgpr_bit_range(vdst, 1),
        Inst::VopCarry { sdst: ScalarDst::Sgpr(s), .. }
        | Inst::Vopc { dst: ScalarDst::Sgpr(s), .. } => sgpr_bit_range(s, mask_w),
        Inst::Vcmp { op, dst: ScalarDst::Sgpr(s), .. } if !op.cmpx => sgpr_bit_range(s, mask_w),
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => {
            inst_must_write_sgpr_mask(inst, wave32)
        }
        _ => 0,
    }
}

/// `true` if `op` produces a 16-bit result (preserving the other 16-bit half of `vdst`).
fn vop1_is_partial_or_rmw(op: VectorAlu1Op) -> bool {
    use VectorAlu1Op::*;
    matches!(
        op,
        Nop | ReadFirstLaneB32
            | SwapB32
            | CvtF16F32
            | CvtF16U16
            | CvtF16I16
            | SatPkU8I16
    ) || (op.is_f16() && op != CvtF32F16)
}

fn vop2_is_partial_or_rmw(op: VectorAlu2Op) -> bool {
    use VectorAlu2Op::*;
    op.is_f16()
        || matches!(
            op,
            FmacF32 | MacF32 | MacLegacyF32 | FmacF16 | PkFmacF16 | LdexpF16
        )
}

fn vop3_is_partial_or_rmw(op: VectorAlu3Op) -> bool {
    use VectorAlu3Op::*;
    matches!(op, ReadLaneB32 | WritelaneB32)
        || (op.is_f16() && !matches!(op, PackB32F16 | CvtPknormI16F16 | CvtPknormU16F16))
        || (op.is_16bit_int() && !matches!(op, MadU32U16 | MadI32I16))
}

/// Mark VGPRs unconditionally overwritten in full by `inst_ref` (when active), without reading them.
fn inst_must_overwrite_vgpr_bits(inst_ref: &Inst) -> [u64; 4] {
    let mut m = [0u64; 4];
    let set = |m: &mut [u64; 4], v: u8| {
        m[(v >> 6) as usize] |= 1u64 << (v & 63);
    };
    let set_range = |m: &mut [u64; 4], base: u8, n: u8| {
        for k in 0..n {
            set(m, base.wrapping_add(k));
        }
    };
    match *inst_ref {
        Inst::Vop1 { op, vdst, .. } | Inst::Vop3Vop1 { op, vdst, .. }
            if !vop1_is_partial_or_rmw(op) =>
        {
            set(&mut m, vdst);
        }
        Inst::Vop2 { op, vdst, .. } if !vop2_is_partial_or_rmw(op) => set(&mut m, vdst),
        Inst::Vop2K { op, vdst, .. }
            if !matches!(op, hamlet_rdna::Vop2KOp::FmaakF16 | hamlet_rdna::Vop2KOp::FmamkF16) =>
        {
            set(&mut m, vdst);
        }
        Inst::Vop3Vop2 { op, vdst, .. } if !vop2_is_partial_or_rmw(op) => set(&mut m, vdst),
        Inst::Vop3 { op, vdst, .. } if !vop3_is_partial_or_rmw(op) => {
            set_range(&mut m, vdst, if op.is_shift64() { 2 } else { 1 });
        }
        Inst::Vop3p { op, vdst, .. }
            if !matches!(op, hamlet_rdna::Vop3pOp::FmaMixloF16 | hamlet_rdna::Vop3pOp::FmaMixhiF16) =>
        {
            set(&mut m, vdst);
        }
        Inst::VopCarry { vdst, .. } => set(&mut m, vdst),
        Inst::Mubuf { op, vdata, tfe, .. } if op.is_load() && !tfe && !op.is_d16() => {
            set_range(&mut m, vdata, op.data_dwords());
        }
        Inst::Mtbuf { op, vdata, tfe, .. } if op.is_load() && !tfe && !op.is_d16() => {
            set_range(&mut m, vdata, op.components());
        }
        Inst::Vop3Omod { ref inst, .. } => return inst_must_overwrite_vgpr_bits(inst),
        _ => {}
    }
    m
}

/// Conservative check for instructions that read a VGPR across lanes (so inactive lanes matter).
fn mark_cross_lane_read_vgprs(inst_ref: &Inst, out: &mut [bool; 256]) {
    match *inst_ref {
        Inst::Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, src0: Operand::Vgpr(v), .. }
        | Inst::Vop3Vop1 { op: VectorAlu1Op::ReadFirstLaneB32, src0: Operand::Vgpr(v), .. }
        | Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, src0: Operand::Vgpr(v), .. }
        | Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, src0: Operand::Vgpr(v), .. } => {
            out[v as usize] = true;
        }
        Inst::Permlane { src0: Operand::Vgpr(v), .. } => {
            out[v as usize] = true;
        }
        Inst::Dpp(ref i) => {
            out[i.vsrc0 as usize] = true;
        }
        Inst::Ds { op: hamlet_rdna::DsOp::BpermuteB32, data0, .. } => {
            out[data0 as usize] = true;
        }
        Inst::Ds { op: hamlet_rdna::DsOp::SwizzleB32, addr, .. } => {
            out[addr as usize] = true;
        }
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => {
            mark_cross_lane_read_vgprs(inst, out);
        }
        _ => {}
    }
}

fn bitset256_test(m: &[u64; 4], v: u8) -> bool {
    ((m[(v >> 6) as usize] >> (v & 63)) & 1) != 0
}

fn bitset256_set(m: &mut [u64; 4], v: u8) {
    m[(v >> 6) as usize] |= 1u64 << (v & 63);
}

fn compute_def_assigned_entry(
    ir: &IrModule,
    wave32: bool,
    exec_always_active: bool,
    spill_only_vgprs: &BTreeSet<u8>,
) -> DefAssignedEntry {
    let n = ir.blocks.len();
    if n == 0 {
        return DefAssignedEntry::default();
    }
    let all_sgprs = sgpr_bit_range(0, 106);

    // 1. Reachability from block 0.
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        let bb = &ir.blocks[u];
        for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
            let v = t as usize;
            if v < n && !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }

    // 2. SGPR forward must-define dataflow (`in_def[b]` = SGPRs written on all paths to `b`).
    let mut blk_gen_s = vec![0u128; n];
    for (b, bb) in ir.blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        let mut g = 0u128;
        for d in &bb.insts {
            g |= inst_must_write_sgpr_mask(&d.op, wave32);
        }
        blk_gen_s[b] = g;
    }
    let mut in_def_s = vec![all_sgprs; n];
    in_def_s[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for u in 0..n {
            if !reachable[u] {
                continue;
            }
            let out_u = in_def_s[u] | blk_gen_s[u];
            let bb = &ir.blocks[u];
            for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                let v = t as usize;
                if v < n && v != 0 {
                    let next = in_def_s[v] & out_u;
                    if next != in_def_s[v] {
                        in_def_s[v] = next;
                        changed = true;
                    }
                }
            }
        }
    }
    let mut needs_init_s = 0u128;
    for (b, bb) in ir.blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        let mut def = in_def_s[b];
        for d in &bb.insts {
            let read = inst_read_sgpr_mask(&d.op);
            needs_init_s |= read & !def;
            def |= inst_must_write_sgpr_mask(&d.op, wave32);
        }
    }
    let sgpr_mask = all_sgprs & !needs_init_s;

    // 3. Promoted spill-slot forward must-define dataflow (WritelaneB32 ignores EXEC).
    let mut spill_slots = BTreeSet::new();
    if !spill_only_vgprs.is_empty() {
        let mut slot_list: Vec<(u8, u32)> = Vec::new();
        let mut slot_idx: HashMap<(u8, u32), usize> = HashMap::new();
        let lane_mask = if wave32 { 31 } else { 63 };
        let const_k = |op: Operand| -> Option<u32> {
            match op {
                Operand::InlineInt(i) => Some(i as u32 & lane_mask),
                Operand::Literal(l) => Some(l & lane_mask),
                _ => None,
            }
        };
        for bb in &ir.blocks {
            for d in &bb.insts {
                match d.op {
                    Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, vdst, src1, .. }
                        if spill_only_vgprs.contains(&vdst) =>
                    {
                        if let Some(k) = const_k(src1) {
                            slot_idx.entry((vdst, k)).or_insert_with(|| {
                                let id = slot_list.len();
                                slot_list.push((vdst, k));
                                id
                            });
                        }
                    }
                    Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, src0: Operand::Vgpr(v), src1, .. }
                        if spill_only_vgprs.contains(&v) =>
                    {
                        if let Some(k) = const_k(src1) {
                            slot_idx.entry((v, k)).or_insert_with(|| {
                                let id = slot_list.len();
                                slot_list.push((v, k));
                                id
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        if !slot_list.is_empty() && slot_list.len() <= 128 {
            let all_slots = if slot_list.len() == 128 {
                u128::MAX
            } else {
                (1u128 << slot_list.len()) - 1
            };
            let mut blk_gen = vec![0u128; n];
            for (b, bb) in ir.blocks.iter().enumerate() {
                if !reachable[b] {
                    continue;
                }
                let mut g = 0u128;
                for d in &bb.insts {
                    if let Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, vdst, src1, .. } = d.op
                        && let Some(k) = const_k(src1)
                        && let Some(&id) = slot_idx.get(&(vdst, k))
                    {
                        g |= 1u128 << id;
                    }
                }
                blk_gen[b] = g;
            }
            let mut in_def = vec![all_slots; n];
            in_def[0] = 0;
            let mut ch = true;
            while ch {
                ch = false;
                for u in 0..n {
                    if !reachable[u] {
                        continue;
                    }
                    let out_u = in_def[u] | blk_gen[u];
                    let bb = &ir.blocks[u];
                    for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                        let v = t as usize;
                        if v < n && v != 0 {
                            let next = in_def[v] & out_u;
                            if next != in_def[v] {
                                in_def[v] = next;
                                ch = true;
                            }
                        }
                    }
                }
            }
            let mut needs_init = 0u128;
            for (b, bb) in ir.blocks.iter().enumerate() {
                if !reachable[b] {
                    continue;
                }
                let mut def = in_def[b];
                for d in &bb.insts {
                    match d.op {
                        Inst::Vop3 { op: VectorAlu3Op::ReadLaneB32, src0: Operand::Vgpr(v), src1, .. } => {
                            if let Some(k) = const_k(src1)
                                && let Some(&id) = slot_idx.get(&(v, k))
                                && ((def >> id) & 1) == 0
                            {
                                needs_init |= 1u128 << id;
                            }
                        }
                        Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, vdst, src1, .. } => {
                            if let Some(k) = const_k(src1)
                                && let Some(&id) = slot_idx.get(&(vdst, k))
                            {
                                def |= 1u128 << id;
                            }
                        }
                        _ => {}
                    }
                }
            }
            for (id, &slot) in slot_list.iter().enumerate() {
                if ((needs_init >> id) & 1) == 0 {
                    spill_slots.insert(slot);
                }
            }
        }
    }

    // 4. VGPR definite-assignment (two 100%-sound cases):
    //    (a) When `exec_always_active`, global forward must-overwrite over all reachable blocks.
    //    (b) Always: single-block local VGPRs never read cross-lane, written unconditionally before
    //        first read in that block with no `inst_writes_exec` between first write and last read.
    let mut cross_lane = [false; 256];
    for bb in &ir.blocks {
        for d in &bb.insts {
            mark_cross_lane_read_vgprs(&d.op, &mut cross_lane);
        }
    }
    let mut vgpr_mask = [0u64; 4];
    if exec_always_active {
        let mut blk_gen_v = vec![[0u64; 4]; n];
        for (b, bb) in ir.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for d in &bb.insts {
                let w = inst_must_overwrite_vgpr_bits(&d.op);
                for k in 0..4 {
                    blk_gen_v[b][k] |= w[k];
                }
            }
        }
        let mut in_def_v = vec![[u64::MAX; 4]; n];
        in_def_v[0] = [0u64; 4];
        let mut ch = true;
        while ch {
            ch = false;
            for u in 0..n {
                if !reachable[u] {
                    continue;
                }
                let mut out_u = [0u64; 4];
                for k in 0..4 {
                    out_u[k] = in_def_v[u][k] | blk_gen_v[u][k];
                }
                let bb = &ir.blocks[u];
                for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                    let v = t as usize;
                    if v < n && v != 0 {
                        for k in 0..4 {
                            let next = in_def_v[v][k] & out_u[k];
                            if next != in_def_v[v][k] {
                                in_def_v[v][k] = next;
                                ch = true;
                            }
                        }
                    }
                }
            }
        }
        let mut needs_init_v = [0u64; 4];
        for (b, bb) in ir.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            let mut def = in_def_v[b];
            for d in &bb.insts {
                let w = inst_must_overwrite_vgpr_bits(&d.op);
                let used = hamlet_ir::inst_used_vgprs(&d.op);
                for v in used {
                    // Conservative: any VGPR touched by `d.op` that is NOT purely overwritten is read.
                    let purely_overwritten = bitset256_test(&w, v) && !inst_reads_vgpr_conservative(&d.op, v);
                    if !purely_overwritten && !bitset256_test(&def, v) {
                        bitset256_set(&mut needs_init_v, v);
                    }
                }
                for k in 0..4 {
                    def[k] |= w[k];
                }
            }
        }
        for k in 0..4 {
            vgpr_mask[k] = !needs_init_v[k];
        }
        for (v, &is_xlane) in cross_lane.iter().enumerate() {
            if is_xlane {
                vgpr_mask[v >> 6] &= !(1u64 << (v & 63));
            }
        }
    } else {
        // Count how many blocks reference each VGPR; for VGPRs confined to a single block,
        // verify write-before-read with zero `EXEC` modification while live.
        let mut block_owner: [Option<usize>; 256] = [None; 256];
        let mut multi_block = [false; 256];
        for (b, bb) in ir.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for d in &bb.insts {
                for v in hamlet_ir::inst_used_vgprs(&d.op) {
                    match block_owner[v as usize] {
                        None => block_owner[v as usize] = Some(b),
                        Some(prev) if prev != b => multi_block[v as usize] = true,
                        _ => {}
                    }
                }
            }
        }
        for &v in &ir.used_vgprs {
            if cross_lane[v as usize] || multi_block[v as usize] {
                continue;
            }
            let Some(b) = block_owner[v as usize] else {
                bitset256_set(&mut vgpr_mask, v);
                continue;
            };
            let mut defined = false;
            let mut ok = true;
            for d in &ir.blocks[b].insts {
                let used = hamlet_ir::inst_used_vgprs(&d.op).contains(&v);
                if used {
                    let w = inst_must_overwrite_vgpr_bits(&d.op);
                    let purely_overwritten = bitset256_test(&w, v) && !inst_reads_vgpr_conservative(&d.op, v);
                    if !purely_overwritten && !defined {
                        ok = false;
                        break;
                    }
                    if bitset256_test(&w, v) {
                        defined = true;
                    }
                }
                if inst_writes_exec(&d.op) {
                    // An EXEC change could widen active lanes after `v` was written, invalidating
                    // definite assignment for subsequent reads in this block.
                    defined = false;
                }
            }
            if ok {
                bitset256_set(&mut vgpr_mask, v);
            }
        }
    }

    DefAssignedEntry { sgpr_mask, vgpr_mask, spill_slots }
}

/// Conservative check: `true` if `inst_ref` may read VGPR `reg` (even if it also writes `reg`).
fn inst_reads_vgpr_conservative(inst_ref: &Inst, reg: u8) -> bool {
    let src = |o: Operand| matches!(o, Operand::Vgpr(v) if v == reg || v.wrapping_add(1) == reg);
    let within = |base: u8, n: u8| reg >= base && reg.wrapping_sub(base) < n;
    match *inst_ref {
        Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => {
            src(src0) || (vop1_is_partial_or_rmw(op) && vdst == reg)
        }
        Inst::Vop2 { op, vdst, src0, vsrc1 } => {
            vsrc1 == reg || src(src0) || (vop2_is_partial_or_rmw(op) && vdst == reg)
        }
        Inst::Vop2K { op, vdst, src0, vsrc1, .. } => {
            vsrc1 == reg
                || src(src0)
                || (matches!(op, hamlet_rdna::Vop2KOp::FmaakF16 | hamlet_rdna::Vop2KOp::FmamkF16)
                    && vdst == reg)
        }
        Inst::Vop3Vop2 { op, vdst, src0, src1, src2, .. } => {
            src(src0) || src(src1) || src(src2) || (vop2_is_partial_or_rmw(op) && vdst == reg)
        }
        Inst::Vop3 { op, vdst, src0, src1, src2, .. } => {
            matches!(op, VectorAlu3Op::ReadLaneB32 | VectorAlu3Op::WritelaneB32)
                || src(src0)
                || src(src1)
                || src(src2)
                || (vop3_is_partial_or_rmw(op) && vdst == reg)
        }
        Inst::Vop3p { op, vdst, src0, src1, src2, .. } => {
            src(src0)
                || src(src1)
                || src(src2)
                || (matches!(op, hamlet_rdna::Vop3pOp::FmaMixloF16 | hamlet_rdna::Vop3pOp::FmaMixhiF16)
                    && vdst == reg)
        }
        Inst::VopCarry { src0, src1, .. } => src(src0) || src(src1),
        Inst::Mubuf { op, vdata, vaddr, offen, idxen, .. } if op.is_load() => {
            within(vaddr, u8::from(offen) + u8::from(idxen))
                || (op.is_d16() && within(vdata, op.data_dwords()))
        }
        Inst::Mtbuf { op, vdata, vaddr, offen, idxen, .. } if op.is_load() => {
            within(vaddr, u8::from(offen) + u8::from(idxen))
                || (op.is_d16() && within(vdata, op.components()))
        }
        Inst::Vop3Omod { ref inst, .. } => inst_reads_vgpr_conservative(inst, reg),
        _ => true,
    }
}

fn operand_reads_scc(op: Operand) -> bool {
    matches!(op, Operand::Scc)
}

/// Conservative check: `true` if `inst_ref` may read `SCC`.
pub(super) fn inst_reads_scc(inst_ref: &Inst) -> bool {
    match *inst_ref {
        Inst::Branch { cond: BranchCond::Scc0 | BranchCond::Scc1, .. } => true,
        Inst::Sop1 { op, src0, .. } => {
            matches!(op, ScalarAlu1Op::CmovB32 | ScalarAlu1Op::CmovB64) || operand_reads_scc(src0)
        }
        Inst::Sop2 { op, src0, src1, .. } => {
            matches!(
                op,
                ScalarAlu2Op::AddcU32
                    | ScalarAlu2Op::SubbU32
                    | ScalarAlu2Op::CselectB32
                    | ScalarAlu2Op::CselectB64
            ) || operand_reads_scc(src0)
                || operand_reads_scc(src1)
        }
        Inst::Sopk { op: ScalarKOp::CmovkI32, .. } => true,
        Inst::Sopc { src0, src1, .. } | Inst::SopcExt { src0, src1, .. } => {
            operand_reads_scc(src0) || operand_reads_scc(src1)
        }
        Inst::Smem { soffset, .. }
        | Inst::Mubuf { soffset, .. }
        | Inst::Mtbuf { soffset, .. }
        | Inst::MubufAtomic { soffset, .. } => soffset.is_some_and(operand_reads_scc),
        Inst::Vop1 { src0, .. }
        | Inst::Vop3Vop1 { src0, .. }
        | Inst::Vop2 { src0, .. }
        | Inst::Vop2K { src0, .. }
        | Inst::Vopc { src0, .. } => operand_reads_scc(src0),
        Inst::Vop3Vop2 { src0, src1, src2, .. }
        | Inst::Vop3 { src0, src1, src2, .. }
        | Inst::Vop3p { src0, src1, src2, .. }
        | Inst::Permlane { src0, src1, src2, .. } => {
            operand_reads_scc(src0) || operand_reads_scc(src1) || operand_reads_scc(src2)
        }
        Inst::Vcmp { src0, src1, .. } => operand_reads_scc(src0) || operand_reads_scc(src1),
        Inst::VopCarry { src0, src1, carry_in, .. } => {
            operand_reads_scc(src0)
                || operand_reads_scc(src1)
                || carry_in.is_some_and(operand_reads_scc)
        }
        Inst::Sdwa(ref i) => {
            operand_reads_scc(i.src0.operand)
                || i.src1.is_some_and(|s| operand_reads_scc(s.operand))
        }
        Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => {
            inst_reads_scc(inst)
        }
        Inst::Vop3Interp { src, src2, .. } => operand_reads_scc(src) || operand_reads_scc(src2),
        Inst::Nop
        | Inst::EndPgm
        | Inst::CodeEnd
        | Inst::WaitCnt(_)
        | Inst::Barrier
        | Inst::Branch { .. }
        | Inst::SopkMovI32 { .. }
        | Inst::Sopk { .. }
        | Inst::Mimg(_)
        | Inst::Global { .. }
        | Inst::Ds { .. }
        | Inst::Ds2 { .. }
        | Inst::ImageBvh64IntersectRay { .. }
        | Inst::SoppHint { .. }
        | Inst::Exp { .. }
        | Inst::Vintrp { .. }
        | Inst::Dpp(_)
        | Inst::Vop3Nop { .. }
        | Inst::SetregImm32 { .. } => false,
    }
}

/// Must-write check: `true` iff `inst_ref` unconditionally overwrites `SCC`.
pub(super) fn inst_writes_scc(inst_ref: &Inst) -> bool {
    use ScalarAlu1Op as S1;
    use ScalarAlu2Op as S2;
    match *inst_ref {
        Inst::Sopc { .. } | Inst::SopcExt { .. } => true,
        Inst::Sopk { op, .. } => op == ScalarKOp::AddkI32 || op.cmpk().is_some(),
        Inst::Sop1 { op, .. } => {
            op.is_saveexec()
                || matches!(
                    op,
                    S1::NotB64
                        | S1::Bcnt1I32B64
                        | S1::AndSaveExecB64
                        | S1::OrSaveExecB64
                        | S1::NotB32
                        | S1::Bcnt1I32B32
                        | S1::AbsI32
                        | S1::AndN2SaveExecB64
                        | S1::XorSaveExecB64
                        | S1::WqmB64
                        | S1::WqmB32
                        | S1::Bcnt0I32B32
                )
        }
        Inst::Sop2 { op, .. } => matches!(
            op,
            S2::AndB64
                | S2::OrB64
                | S2::XorB64
                | S2::AddU32
                | S2::AddcU32
                | S2::SubU32
                | S2::AddI32
                | S2::SubI32
                | S2::AndB32
                | S2::OrB32
                | S2::XorB32
                | S2::LshlB32
                | S2::LshrB32
                | S2::AshrI32
                | S2::Andn2B64
                | S2::Orn2B64
                | S2::NandB64
                | S2::NorB64
                | S2::XnorB64
                | S2::LshlB64
                | S2::LshrB64
                | S2::AshrI64
                | S2::SubbU32
                | S2::MinI32
                | S2::MinU32
                | S2::MaxI32
                | S2::MaxU32
                | S2::Andn2B32
                | S2::Orn2B32
                | S2::BfeU32
                | S2::BfeI32
                | S2::NandB32
                | S2::NorB32
                | S2::XnorB32
                | S2::AbsdiffI32
                | S2::Lshl1AddU32
                | S2::Lshl2AddU32
                | S2::Lshl3AddU32
                | S2::Lshl4AddU32
        ),
        _ => false,
    }
}

/// Backward liveness over `ir.blocks` for `SCC`: `live_out[b]` is `true` if any path leaving
/// block `b` may read `SCC` before overwriting it.
pub(super) fn compute_live_scc(ir: &IrModule) -> Vec<bool> {
    let n = ir.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut use_b = vec![false; n];
    let mut def_b = vec![false; n];
    for (b, bb) in ir.blocks.iter().enumerate() {
        let mut u = false;
        let mut df = false;
        for d in &bb.insts {
            if !df && inst_reads_scc(&d.op) {
                u = true;
            }
            if inst_writes_scc(&d.op) {
                df = true;
            }
        }
        use_b[b] = u;
        def_b[b] = df;
    }
    let mut live_in = vec![false; n];
    let mut live_out = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let bb = &ir.blocks[b];
            let mut out = false;
            for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                if (t as usize) < n && live_in[t as usize] {
                    out = true;
                }
            }
            let inp = use_b[b] || (out && !def_b[b]);
            if out != live_out[b] || inp != live_in[b] {
                live_out[b] = out;
                live_in[b] = inp;
                changed = true;
            }
        }
    }
    live_out
}

/// Conservative bitset of VGPRs (`v0..v255`) potentially read by `inst_ref`.
fn inst_read_vgpr_bits(inst_ref: &Inst) -> [u64; 4] {
    let mut m = [0u64; 4];
    let set = |m: &mut [u64; 4], v: u8| bitset256_set(m, v);
    let set_range = |m: &mut [u64; 4], base: u8, n: u8| {
        for k in 0..n {
            bitset256_set(m, base.wrapping_add(k));
        }
    };
    let set_op = |m: &mut [u64; 4], op: Operand, width: u8| {
        if let Operand::Vgpr(v) = op {
            set_range(m, v, width);
        }
    };
    match *inst_ref {
        Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => {
            set_op(&mut m, src0, 2);
            if vop1_is_partial_or_rmw(op) {
                set(&mut m, vdst);
            }
        }
        Inst::Vop2 { op, vdst, src0, vsrc1 } => {
            set(&mut m, vsrc1);
            set_op(&mut m, src0, 2);
            if vop2_is_partial_or_rmw(op) {
                set(&mut m, vdst);
            }
        }
        Inst::Vop2K { op, vdst, src0, vsrc1, .. } => {
            set(&mut m, vsrc1);
            set_op(&mut m, src0, 2);
            if op.is_f16() {
                set(&mut m, vdst);
            }
        }
        Inst::Vop3Vop2 { op, vdst, src0, src1, src2, .. } => {
            set_op(&mut m, src0, 2);
            set_op(&mut m, src1, 2);
            set_op(&mut m, src2, 2);
            if vop2_is_partial_or_rmw(op) {
                set(&mut m, vdst);
            }
        }
        Inst::Vop3 { op, vdst, src0, src1, src2, .. } => {
            set_op(&mut m, src0, 2);
            set_op(&mut m, src1, 2);
            set_op(&mut m, src2, 2);
            if vop3_is_partial_or_rmw(op) {
                set(&mut m, vdst);
            }
        }
        Inst::Vop3p { op, vdst, src0, src1, src2, .. } => {
            set_op(&mut m, src0, 2);
            set_op(&mut m, src1, 2);
            set_op(&mut m, src2, 2);
            if matches!(
                op,
                hamlet_rdna::Vop3pOp::FmaMixloF16 | hamlet_rdna::Vop3pOp::FmaMixhiF16
            ) {
                set(&mut m, vdst);
            }
        }
        Inst::VopCarry { src0, src1, .. } => {
            set_op(&mut m, src0, 1);
            set_op(&mut m, src1, 1);
        }
        Inst::Vopc { src0, src1, .. } | Inst::Vcmp { src0, src1, .. } => {
            set_op(&mut m, src0, 2);
            set_op(&mut m, src1, 2);
        }
        Inst::Permlane { vdst, src0, src1, src2, .. } => {
            set(&mut m, vdst);
            set_op(&mut m, src0, 1);
            set_op(&mut m, src1, 1);
            set_op(&mut m, src2, 1);
        }
        Inst::Sdwa(ref i) => {
            set(&mut m, i.vdst);
            set_op(&mut m, i.src0.operand, 1);
            if let Some(s1) = i.src1 {
                set_op(&mut m, s1.operand, 1);
            }
        }
        Inst::Dpp(ref i) => {
            set(&mut m, i.vdst);
            set(&mut m, i.vsrc0);
            if let Some(s1) = i.vsrc1 {
                set(&mut m, s1);
            }
        }
        Inst::Mubuf { op, vdata, vaddr, offen, idxen, .. } => {
            set_range(&mut m, vaddr, u8::from(offen) + u8::from(idxen));
            if !op.is_load() || op.is_d16() || op.is_format() {
                set_range(&mut m, vdata, op.data_dwords().max(4));
            }
        }
        Inst::Mtbuf { op, vdata, vaddr, offen, idxen, .. } => {
            set_range(&mut m, vaddr, u8::from(offen) + u8::from(idxen));
            if !op.is_load() || op.is_d16() {
                set_range(&mut m, vdata, op.components().max(4));
            }
        }
        Inst::MubufAtomic { vdata, vaddr, offen, idxen, .. } => {
            set_range(&mut m, vaddr, u8::from(offen) + u8::from(idxen));
            set_range(&mut m, vdata, 2);
        }
        Inst::Global { op, vaddr, vdata, saddr, .. } => {
            set_range(&mut m, vaddr, if saddr.is_some() { 1 } else { 2 });
            if !op.is_load() {
                set_range(&mut m, vdata, op.data_dwords().max(1));
            }
        }
        Inst::Ds { vdst, addr, data0, .. } => {
            set(&mut m, addr);
            set_range(&mut m, data0, 4);
            set_range(&mut m, vdst, 4);
        }
        Inst::Ds2 { vdst, addr, data0, data1, .. } => {
            set(&mut m, addr);
            set_range(&mut m, data0, 2);
            set_range(&mut m, data1, 2);
            set_range(&mut m, vdst, 4);
        }
        Inst::Mimg(ref mi) => {
            for r in mi.address_registers() {
                set(&mut m, r);
            }
            if mi.op.is_store() || mi.op.is_atomic() || mi.op.is_bvh() || mi.d16 {
                set_range(&mut m, mi.vdata, 8);
            }
        }
        Inst::Exp { vsrc, .. } => {
            for r in vsrc {
                set(&mut m, r);
            }
        }
        Inst::Vintrp { vdst, vsrc, .. } => {
            set(&mut m, vdst);
            set(&mut m, vsrc);
        }
        Inst::Vop3Interp { vdst, src, src2, .. } => {
            set(&mut m, vdst);
            set_op(&mut m, src, 1);
            set_op(&mut m, src2, 1);
        }
        Inst::Vop3Omod { ref inst, .. } => return inst_read_vgpr_bits(inst),
        Inst::Vop3OpSel { ref inst, .. } => {
            // op_sel can preserve half of vdst; conservatively mark vdst read as well.
            let mut sub = inst_read_vgpr_bits(inst);
            let ow = inst_must_overwrite_vgpr_bits(inst);
            for k in 0..4 {
                sub[k] |= ow[k];
            }
            return sub;
        }
        Inst::ImageBvh64IntersectRay { .. } => return [u64::MAX; 4],
        Inst::Nop
        | Inst::EndPgm
        | Inst::CodeEnd
        | Inst::WaitCnt(_)
        | Inst::Barrier
        | Inst::Branch { .. }
        | Inst::Sop1 { .. }
        | Inst::Sop2 { .. }
        | Inst::Sopc { .. }
        | Inst::SopcExt { .. }
        | Inst::Sopk { .. }
        | Inst::SopkMovI32 { .. }
        | Inst::Smem { .. }
        | Inst::SoppHint { .. }
        | Inst::Vop3Nop { .. }
        | Inst::SetregImm32 { .. } => {}
    }
    m
}

/// Conservative backward VGPR liveness over `ir.blocks`.
/// Only kills (`def`) VGPRs unconditionally overwritten while `EXEC` is guaranteed full.
fn compute_live_vgprs(
    ir: &IrModule,
    exec_full_entry: &[structured::ExecFullState],
    wave32: bool,
    exec_always_active: bool,
) -> Vec<[u64; 4]> {
    let n = ir.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut use_b = vec![[0u64; 4]; n];
    let mut def_b = vec![[0u64; 4]; n];
    for (b, bb) in ir.blocks.iter().enumerate() {
        let mut u = [0u64; 4];
        let mut df = [0u64; 4];
        let mut exec_st = if exec_always_active {
            structured::ExecFullState::entry_full()
        } else {
            exec_full_entry
                .get(b)
                .copied()
                .unwrap_or_else(structured::ExecFullState::bottom)
        };
        for d in &bb.insts {
            let r = inst_read_vgpr_bits(&d.op);
            for k in 0..4 {
                u[k] |= r[k] & !df[k];
            }
            if exec_always_active || (exec_st.exec_is_full && !inst_writes_exec(&d.op)) {
                let ow = inst_must_overwrite_vgpr_bits(&d.op);
                for k in 0..4 {
                    df[k] |= ow[k] & !r[k];
                }
            }
            if !exec_always_active {
                exec_st = structured::step_exec_full_state(exec_st, &d.op, wave32);
            }
        }
        use_b[b] = u;
        def_b[b] = df;
    }
    let mut live_in = vec![[0u64; 4]; n];
    let mut live_out = vec![[0u64; 4]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let bb = &ir.blocks[b];
            let mut out = [0u64; 4];
            for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                if (t as usize) < n {
                    for k in 0..4 {
                        out[k] |= live_in[t as usize][k];
                    }
                }
            }
            let mut inp = [0u64; 4];
            for k in 0..4 {
                inp[k] = use_b[b][k] | (out[k] & !def_b[b][k]);
            }
            if out != live_out[b] || inp != live_in[b] {
                live_out[b] = out;
                live_in[b] = inp;
                changed = true;
            }
        }
    }
    live_out
}
