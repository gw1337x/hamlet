mod abi;
mod mesh_plan;
mod narrow;

pub use mesh_plan::{
    AllocHoist, AllocPrefixBinOp, AllocPrefixOp, BarrierPhase, MeshExportPlan, SENDMSG_GS_ALLOC_REQ,
    StagedReason, alloc_hoists, alloc_prefix_op, barrier_phases, is_gs_alloc_req,
    is_mesh_output_export, is_pure_alloc_prefix_op, mesh_export_plan,
};

pub use abi::{
    FloatMode, MAX_ABI_USER_SGPRS, MESH_LDS_LIMIT_BYTES, MESH_LOCAL_SIZE, MESH_PS_USER_SGPR_BASE,
    MESH_USER_SGPR_BASE, PsInput, SPI_SHADER_32_ABGR, SPI_SHADER_32_AR, SPI_SHADER_32_GR,
    SPI_SHADER_32_R, SPI_SHADER_FP16_ABGR, SPI_SHADER_SINT16_ABGR, SPI_SHADER_SNORM16_ABGR,
    SPI_SHADER_UINT16_ABGR, SPI_SHADER_UNORM16_ABGR, SPI_SHADER_ZERO, ShaderAbi, ShaderStage,
    col_format_needs_special_export,
};
pub use narrow::{
    NarrowReport, NarrowRule, NarrowVerdict, NarrowViolation, can_narrow_wave32, narrow_wave32_report,
};

use hamlet_rdna::{DecodedInst, ExpTarget, Inst, InterpOp, Operand, Program, ScalarDst};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("empty RDNA program")]
    EmptyProgram,
    #[error("branch target byte offset 0x{target:x} does not match any instruction boundary")]
    InvalidBranchTarget { target: u32 },
    #[error("LDS allocation {bytes} bytes exceeds the RDNA 2 work-group limit (65536 bytes)")]
    LdsExceedsLimit { bytes: u32 },
    #[error("unsupported shader ABI: {detail}")]
    UnsupportedAbi { detail: &'static str },
}

/// RDNA 2 LDS per work-group (and the target GPU's `maxComputeSharedMemorySize`).
pub const LDS_LIMIT_BYTES: u32 = 65_536;

/// Exact 48-byte push constant layout shared between Hamlet runtime and SPIR-V compute shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ComputePushConstants {
    pub page_table_bda: u64, // offset 0
    pub diag_bda: u64,       // offset 8
    pub arg0_va: u64,        // offset 16 (initial s0..s1)
    pub arg1_va: u64,        // offset 24 (initial s2..s3)
    pub param0: u32,         // offset 32 (initial s4)
    pub param1: u32,         // offset 36 (initial s5)
    pub shader_id: u32,      // offset 40
    pub flags: u32,          // offset 44 (bit 0 = use_page_table)
}

/// 112-byte push constant layout used when [`CompileOptions::abi`] is set: the M1 header
/// followed by the raw user-SGPR values (`COMPUTE_USER_DATA_*`), seeded into
/// `s0..s[user_sgpr_count - 1]`. The M1 `arg*`/`param*` fields are ignored in this mode.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AbiPushConstants {
    pub header: ComputePushConstants,          // offset 0
    pub user_sgprs: [u32; MAX_ABI_USER_SGPRS], // offset 48
}

// @probe-begin
/// `HAMLET_PIXEL_PRINTF` probe target: the pixel (pixel stage, `FragCoord.xy`) or dispatch
/// thread (compute stage, `workgroup * local_size + local id`) whose registers the emitted
/// module records into the diagnostics buffer. `None` in [`CompileOptions::probe`] emits
/// byte-identical SPIR-V to a build without the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProbeSpec {
    pub x: u32,
    pub y: u32,
}

// @probe-end
/// Compilation options controlling codegen features and instrumentation.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub local_size: [u32; 3],
    pub use_page_table: bool,
    pub verify_fp: bool,
    pub enable_float_controls2: bool,
    pub shader_id: u32,
    pub lds_bytes: u32,
    /// Hardware shader ABI decoded from `PGM_RSRC1/2`. `None` = fixed Milestone 1 ABI
    /// (`s0..s5` from push constants, `s6` = workgroup X, `s7` = subgroup size, `v0` = local X).
    pub abi: Option<ShaderAbi>,
    /// Guest virtual address of the shader's first instruction. Needed by `s_getpc_b64`
    /// (PC-relative constant tables after `s_endpgm`); `None` = unknown, and such shaders
    /// fail to compile instead of reading a wrong address.
    pub code_va: Option<u64>,
    // @probe-begin
    /// `HAMLET_PIXEL_PRINTF`: record this pixel / thread's registers (`None` = no probe code).
    pub probe: Option<ProbeSpec>,
    // @probe-end
    /// Packed `2x f16` parameter slots shared between VS/MS producer and PS consumer (m6 p3m16).
    /// Entry `param -> hi_loc`:
    /// - `Param(param)` channels `0..=1` unpack 2x `f16` each into `Location(param)` (`vec4<f32>`).
    /// - When `hi_loc == Some(loc)`, channels `2..=3` unpack 2x `f16` each into `Location(loc)`.
    /// Empty for programs without `Vop3Interp` (keeps emitted SPIR-V byte-identical).
    pub f16_params: BTreeMap<u8, Option<u8>>,
    /// Optional explicit per-compile sparse VA mode snapshot (`None` = inherit process/thread
    /// `hamlet_spv::sparse_va_enabled()`, `Some(b)` = pin this compile job to sparse VA = `b` so
    /// concurrent runtime mode switches cannot split a compile or cache entry across modes).
    pub sparse_va: Option<bool>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            local_size: [64, 1, 1],
            use_page_table: false,
            verify_fp: false,
            enable_float_controls2: true,
            shader_id: 0,
            lds_bytes: 0,
            abi: None,
            code_va: None,
            probe: None, // @probe
            f16_params: BTreeMap::new(),
            sparse_va: None,
        }
    }
}

/// A basic block in the reconstructed control-flow graph.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: u32,
    pub start_pc: u32,
    pub insts: Vec<DecodedInst>,
    /// Fallthrough basic block ID if block doesn't end with EndPgm or unconditional branch.
    pub fallthrough: Option<u32>,
    /// Branch target basic block ID if block ends with a branch instruction.
    pub branch_target: Option<u32>,
}

impl BasicBlock {
    /// Distinct successor block indices below `n_blocks`: the fall-through, then the branch
    /// target (`.rev()` gives branch target first). The one CFG edge rule shared by every
    /// analysis (`mesh_plan`, `narrow`, `hamlet-spv` structuring).
    pub fn successors(&self, n_blocks: usize) -> impl DoubleEndedIterator<Item = usize> + use<> {
        let fall = self.fallthrough.map(|t| t as usize).filter(|&t| t < n_blocks);
        let target = self.branch_target.map(|t| t as usize).filter(|&t| t < n_blocks && Some(t) != fall);
        [fall, target].into_iter().flatten()
    }
}

/// Analyzed and lowered intermediate representation ready for SPIR-V 1.6 emission.
#[derive(Debug, Clone)]
pub struct IrModule {
    pub blocks: Vec<BasicBlock>,
    pub used_sgprs: BTreeSet<u8>,
    pub used_vgprs: BTreeSet<u8>,
    pub uses_lds: bool,
    pub lds_bytes: u32,
    pub uses_ray_query: bool,
    pub uses_fp_ops: bool,
    pub uses_exec_mask: bool,
    pub instruction_count: usize,
    /// Graphics interface gathered from `VINTRP` / `EXP` (empty for compute programs).
    pub graphics: GraphicsIo,
    /// Descriptor-based image access (`MIMG` other than BVH intersection).
    pub uses_images: bool,
    /// Buffer-descriptor access (`s_buffer_load_*`, `MUBUF`, `MTBUF`).
    pub uses_buffer_descriptors: bool,
    /// Vertex stage: the instance id the wave is launched with (`v1` / `v3`) may be read
    /// ([`vgpr_live_in`]); `false` when both registers are only scratch.
    pub reads_instance_id: bool,
}

/// Stage interface of a graphics shader, as referenced by its `VINTRP` and `EXP`
/// instructions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphicsIo {
    /// Pixel-shader attributes read by `v_interp_*` (`attr` -> usage). An attribute is
    /// flat-shaded when it is only ever read through `v_interp_mov_f32`.
    pub ps_attrs: BTreeMap<u8, PsAttrUse>,
    /// `exp param<n>` targets (vertex outputs).
    pub params: BTreeSet<u8>,
    /// `exp mrt<n>` targets (fragment colour outputs).
    pub mrts: BTreeSet<u8>,
    /// `exp pos<n>` targets (`pos0` = clip-space position).
    pub pos: BTreeSet<u8>,
    /// `exp mrtz` (depth / stencil / sample-mask export).
    pub mrtz: bool,
    /// `exp mrtz` with X (`en` bit 0) enabled — exports `BuiltIn FragDepth`.
    pub mrtz_depth: bool,
    /// `exp mrtz` with Z (`en` bit 2) enabled — exports `BuiltIn SampleMask` when
    /// `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` is set.
    pub mrtz_mask: bool,
    /// Some export carries the valid-mask (`vm`) flag: lanes disabled in EXEC at that
    /// export discard their fragment.
    pub uses_valid_mask: bool,
}

/// How a pixel shader reads one interpolated attribute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PsAttrUse {
    /// Read through `v_interp_p1_f32` / `v_interp_p2_f32` / `v_interp_*_f16`.
    pub interpolated: bool,
    /// Read through `v_interp_mov_f32` (provoking-vertex value).
    pub mov: bool,
    /// Bit `c` set = channel `c` is read (`0..4` for f32; low-pair packed components for f16).
    pub channels: u8,
    /// Read through `Vop3Interp` (`v_interp_*_f16`) on `attrchan` `0` or `1`.
    pub f16_lo: bool,
    /// Read through `Vop3Interp` (`v_interp_*_f16`) on `attrchan` `2` or `3`.
    pub f16_hi: bool,
}

impl PsAttrUse {
    pub fn is_flat(&self) -> bool {
        self.mov && !self.interpolated
    }

    pub fn is_f16(&self) -> bool {
        self.f16_lo || self.f16_hi
    }
}

/// Assign a collision-free overflow `Location` for channels `2..=3` of packed-`f16` `attr`.
/// Prefers `16 + attr` (when `< 32` and unused), then scans `16..32`, then `0..16`.
pub fn pick_f16_hi_location(attr: u8, occupied: &mut BTreeSet<u8>) -> Option<u8> {
    let preferred = attr.checked_add(16).filter(|&l| l < 32 && !occupied.contains(&l));
    let loc = preferred
        .or_else(|| (16u8..32).find(|l| !occupied.contains(l)))
        .or_else(|| (0u8..16).find(|l| !occupied.contains(l)))?;
    occupied.insert(loc);
    Some(loc)
}

/// Compute the packed-`f16` parameter-to-Location map shared between a VS/MS producer and its PS
/// consumer (m6 p3m16). Returns an empty map when the PS contains no `Vop3Interp` instructions.
pub fn compute_f16_params(producer_words: &[u32], ps_words: &[u32]) -> BTreeMap<u8, Option<u8>> {
    let Ok(ps_prog) = hamlet_rdna::decode_program(ps_words) else {
        return BTreeMap::new();
    };
    let mut f16_attrs: BTreeMap<u8, bool> = BTreeMap::new(); // attr -> needs_hi (attrchan >= 2)
    let mut occupied: BTreeSet<u8> = BTreeSet::new();
    for d in &ps_prog.instructions {
        match d.op {
            Inst::Vop3Interp { attr, attrchan, .. } => {
                occupied.insert(attr);
                let hi = f16_attrs.entry(attr).or_insert(false);
                if attrchan >= 2 {
                    *hi = true;
                }
            }
            Inst::Vintrp { attr, .. } => {
                occupied.insert(attr);
            }
            _ => {}
        }
    }
    if f16_attrs.is_empty() {
        return BTreeMap::new();
    }
    if let Ok(prod_prog) = hamlet_rdna::decode_program(producer_words) {
        for d in &prod_prog.instructions {
            if let Inst::Exp { target: ExpTarget::Param(n), .. } = d.op {
                occupied.insert(n);
            }
        }
    }
    let mut out = BTreeMap::new();
    for (attr, needs_hi) in f16_attrs {
        let hi_loc = if needs_hi {
            pick_f16_hi_location(attr, &mut occupied)
        } else {
            None
        };
        out.insert(attr, hi_loc);
    }
    out
}

/// Instructions with no architectural effect after translation (memory ordering is handled
/// by the SPIR-V Vulkan memory model; scheduling hints and metadata markers have no SPIR-V
/// equivalent).
fn is_droppable(op: &Inst) -> bool {
    use hamlet_rdna::{SoppHintOp, VectorAlu1Op};
    match op {
        // `s_sendmsg` is kept: `GS_ALLOC_REQ` carries the mesh output counts.
        Inst::SoppHint { op: SoppHintOp::SendMsg, .. } => false,
        Inst::Nop | Inst::WaitCnt(_) | Inst::SoppHint { .. } | Inst::Vop3Nop { .. } => true,
        Inst::Sopk { op, .. } => op.is_waitcnt(),
        Inst::Vop1 { op, .. } | Inst::Vop3Vop1 { op, .. } => *op == VectorAlu1Op::Nop,
        _ => false,
    }
}

fn ends_program(op: &Inst) -> bool {
    matches!(op, Inst::EndPgm | Inst::CodeEnd)
}

/// Lower a decoded RDNA 2 program into a validated CFG + register-usage IR module.
pub fn lower_program(program: &Program, opts: &CompileOptions) -> Result<IrModule, IrError> {
    if program.instructions.is_empty() {
        return Err(IrError::EmptyProgram);
    }

    // Map instruction byte PC -> index
    let mut pc_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, inst) in program.instructions.iter().enumerate() {
        pc_to_idx.insert(inst.pc_bytes, idx);
    }

    let mesh_stage = opts.abi.as_ref().is_some_and(|a| a.stage == ShaderStage::Mesh);
    // Static long branches (`s_getpc; s_add/sub lit; s_addc/subb 0; s_setpc`): setpc index ->
    // target instruction index. They become unconditional branches.
    let long_branches = find_long_branches(program, &pc_to_idx);
    // Find all basic block leader indices
    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    leaders.insert(0);

    for (idx, inst) in program.instructions.iter().enumerate() {
        if let Some(&target_idx) = long_branches.get(&idx) {
            leaders.insert(target_idx);
            if idx + 1 < program.instructions.len() {
                leaders.insert(idx + 1);
            }
            continue;
        }
        match inst.op {
            Inst::Branch { rel_dwords, .. } => {
                let next_pc = inst.pc_bytes + inst.size_bytes;
                let target_pc = (next_pc as i64 + (rel_dwords as i64) * 4) as u32;
                let target_idx = *pc_to_idx
                    .get(&target_pc)
                    .ok_or(IrError::InvalidBranchTarget { target: target_pc })?;
                leaders.insert(target_idx);
                if idx + 1 < program.instructions.len() {
                    leaders.insert(idx + 1);
                }
            }
            ref op if ends_program(op) && idx + 1 < program.instructions.len() => {
                leaders.insert(idx + 1);
            }
            // Mesh stage: every barrier ends its block (the emitter runs barriers at one site).
            Inst::Barrier if mesh_stage && idx + 1 < program.instructions.len() => {
                leaders.insert(idx + 1);
            }
            _ => {}
        }
    }

    let leader_list: Vec<usize> = leaders.into_iter().collect();
    let mut idx_to_block: BTreeMap<usize, u32> = BTreeMap::new();
    for (bb_id, &start_idx) in leader_list.iter().enumerate() {
        idx_to_block.insert(start_idx, bb_id as u32);
    }

    let mut usage = Usage::default();
    match &opts.abi {
        // Pre-seed M1 ABI registers (s0..s7, v0)
        None => {
            usage.sgprs.extend(0..8u8);
            usage.vgprs.insert(0);
        }
        Some(abi) if abi.stage == ShaderStage::Mesh => {
            // s3 = wave id in [27:24], user data from s16, v5 = group * 128 (spec 2.2).
            if abi.user_sgpr_count as usize > 8 + MAX_ABI_USER_SGPRS {
                return Err(IrError::UnsupportedAbi {
                    detail: "more than 24 mesh user SGPRs",
                });
            }
            usage.sgprs.insert(3);
            usage.vgprs.insert(5);
        }
        Some(abi) => {
            if abi.user_sgpr_count as usize > MAX_ABI_USER_SGPRS {
                return Err(IrError::UnsupportedAbi {
                    detail: "more than 16 user SGPRs",
                });
            }
            if abi.user_sgpr_base == 0 {
                usage.sgprs.extend(0..abi.system_sgpr_end());
            }
            usage.vgprs.extend(0..abi.workitem_id_vgprs());
        }
    }

    let mut blocks = Vec::with_capacity(leader_list.len());
    for (bb_id, &start_idx) in leader_list.iter().enumerate() {
        let end_idx = leader_list
            .get(bb_id + 1)
            .copied()
            .unwrap_or(program.instructions.len());
        let slice = &program.instructions[start_idx..end_idx];

        let mut kept = Vec::with_capacity(slice.len());
        for (k, d) in slice.iter().enumerate() {
            if long_branches.contains_key(&(start_idx + k)) {
                // The emitter branches to the block target; the displacement is not used.
                kept.push(DecodedInst {
                    op: Inst::Branch { cond: hamlet_rdna::BranchCond::Always, rel_dwords: 0 },
                    ..d.clone()
                });
                continue;
            }
            usage.collect(&d.op);
            if !is_droppable(&d.op) {
                kept.push(d.clone());
            }
        }

        let last_op = slice.last().map(|d| &d.op);
        let long_target = long_branches.get(&(end_idx - 1)).filter(|_| !slice.is_empty());
        let (fallthrough, branch_target) = match last_op {
            _ if long_target.is_some() => (None, Some(idx_to_block[long_target.unwrap()])),
            Some(op) if ends_program(op) => (None, None),
            Some(Inst::Branch { cond, rel_dwords }) => {
                let last = slice.last().unwrap();
                let next_pc = last.pc_bytes + last.size_bytes;
                let target_pc = (next_pc as i64 + (*rel_dwords as i64) * 4) as u32;
                let target_idx = pc_to_idx[&target_pc];
                let target_bb = idx_to_block[&target_idx];
                let fall = if matches!(cond, hamlet_rdna::BranchCond::Always) {
                    None
                } else if end_idx < program.instructions.len() {
                    Some(idx_to_block[&end_idx])
                } else {
                    None
                };
                (fall, Some(target_bb))
            }
            _ => {
                let fall = if end_idx < program.instructions.len() {
                    Some(idx_to_block[&end_idx])
                } else {
                    None
                };
                (fall, None)
            }
        };

        blocks.push(BasicBlock {
            id: bb_id as u32,
            start_pc: slice[0].pc_bytes,
            insts: kept,
            fallthrough,
            branch_target,
        });
    }

    let lds_bytes = if usage.uses_lds {
        let abi_lds = opts.abi.as_ref().map_or(0, |a| a.lds_bytes);
        let mesh = opts.abi.as_ref().is_some_and(|a| a.stage == ShaderStage::Mesh);
        if mesh {
            // Mesh workgroup memory is capped by the device (32 KiB), not by the CU's 64 KiB.
            // When every LDS access in the mesh shader has a statically-known constant VGPR
            // address, tighten `lds_bytes` to the 64-byte-aligned static reach instead of
            // allocating the conservative 16 KiB `NGG_LDS_BYTES` default.
            if let Some(reach) = static_mesh_lds_reach(&blocks).filter(|&r| r > 0) {
                let rounded = reach.saturating_add(63) & !63;
                rounded.max(64).min(MESH_LDS_LIMIT_BYTES)
            } else {
                opts.lds_bytes.max(abi_lds).max(1024).min(MESH_LDS_LIMIT_BYTES)
            }
        } else {
            let b = opts.lds_bytes.max(abi_lds).max(1024);
            if b > LDS_LIMIT_BYTES {
                return Err(IrError::LdsExceedsLimit { bytes: b });
            }
            b
        }
    } else {
        0
    };

    Ok(IrModule {
        blocks,
        used_sgprs: usage.sgprs,
        used_vgprs: usage.vgprs,
        uses_lds: usage.uses_lds,
        lds_bytes,
        uses_ray_query: usage.uses_ray_query,
        uses_fp_ops: usage.uses_fp_ops,
        uses_exec_mask: usage.uses_exec_mask,
        instruction_count: program.instructions.len(),
        graphics: usage.graphics,
        uses_images: usage.uses_images,
        uses_buffer_descriptors: usage.uses_buffer_descriptors,
        reads_instance_id: opts.abi.as_ref().is_some_and(|a| a.stage == ShaderStage::Vertex)
            && (vgpr_live_in(program, 1) || vgpr_live_in(program, 3)),
    })
}

/// Conservatively compute the maximum LDS byte reach (`base + offset + access_bytes`) across all
/// LDS-touching `DS` / `DS2` instructions in `blocks` when every such access uses a block-local
/// compile-time-constant VGPR base address. Returns `None` on any dynamic/unknown address,
/// `ds_append`, overflow, or if no LDS-touching DS instruction is present.
fn static_mesh_lds_reach(blocks: &[BasicBlock]) -> Option<u32> {
    use hamlet_rdna::{
        DppOp, Ds2Op, DsOp, ScalarAlu1Op, SdwaOp, VectorAlu1Op, VectorAlu3Op,
    };

    fn clear_range(v_const: &mut [Option<u32>; 256], base: u8, count: u8) {
        for k in 0..count {
            v_const[base.wrapping_add(k) as usize] = None;
        }
    }

    fn const_src_val(v_const: &[Option<u32>; 256], op: Operand) -> Option<u32> {
        match op {
            Operand::InlineInt(i) => Some(i as u32),
            Operand::Literal(l) => Some(l),
            Operand::InlineFloat(bits) => Some(bits),
            Operand::Null => Some(0),
            Operand::Vgpr(v) => v_const[v as usize],
            _ => None,
        }
    }

    fn clear_non_const_writes(v_const: &mut [Option<u32>; 256], inst: &Inst) {
        match *inst {
            Inst::Nop
            | Inst::EndPgm
            | Inst::CodeEnd
            | Inst::WaitCnt(_)
            | Inst::Barrier
            | Inst::Branch { .. }
            | Inst::SoppHint { .. }
            | Inst::Vop3Nop { .. }
            | Inst::SetregImm32 { .. }
            | Inst::Sopc { .. }
            | Inst::SopcExt { .. }
            | Inst::Exp { .. } => {}
            Inst::Sop1 { op, sdst, .. } => {
                // Narrowing `s_and_saveexec_*` only turns lanes off; any other EXEC write can
                // activate lanes whose VGPRs were not written by prior `v_mov`s in this block.
                let pure_narrow = matches!(
                    op,
                    ScalarAlu1Op::AndSaveExecB32 | ScalarAlu1Op::AndSaveExecB64
                );
                if !pure_narrow
                    && (op.is_saveexec() || matches!(sdst, ScalarDst::ExecLo | ScalarDst::ExecHi))
                {
                    *v_const = [None; 256];
                }
            }
            Inst::Sop2 { sdst, .. }
            | Inst::SopkMovI32 { sdst, .. }
            | Inst::Smem { sdst, .. } => {
                if matches!(sdst, ScalarDst::ExecLo | ScalarDst::ExecHi) {
                    *v_const = [None; 256];
                }
            }
            Inst::Sopk { op, sdst, .. } => {
                if !op.is_waitcnt() && matches!(sdst, ScalarDst::ExecLo | ScalarDst::ExecHi) {
                    *v_const = [None; 256];
                }
            }
            Inst::Vopc { dst, .. } => {
                if matches!(dst, ScalarDst::ExecLo | ScalarDst::ExecHi) {
                    *v_const = [None; 256];
                }
            }
            Inst::Vcmp { op, dst, .. } => {
                if !op.cmpx && matches!(dst, ScalarDst::ExecLo | ScalarDst::ExecHi) {
                    *v_const = [None; 256];
                }
            }
            Inst::Vop1 { op, vdst, src0 } => match op {
                VectorAlu1Op::Nop => {}
                VectorAlu1Op::ReadFirstLaneB32 => {
                    if vdst == 126 || vdst == 127 {
                        *v_const = [None; 256];
                    }
                }
                VectorAlu1Op::SwapB32 => {
                    v_const[vdst as usize] = None;
                    if let Operand::Vgpr(s) = src0 {
                        v_const[s as usize] = None;
                    }
                }
                _ => v_const[vdst as usize] = None,
            },
            Inst::Vop3Vop1 { op, vdst, src0, .. } => match op {
                VectorAlu1Op::Nop => {}
                VectorAlu1Op::ReadFirstLaneB32 => {
                    if vdst == 126 || vdst == 127 {
                        *v_const = [None; 256];
                    }
                }
                VectorAlu1Op::SwapB32 => {
                    v_const[vdst as usize] = None;
                    if let Operand::Vgpr(s) = src0 {
                        v_const[s as usize] = None;
                    }
                }
                _ => v_const[vdst as usize] = None,
            },
            Inst::Vop2 { vdst, .. }
            | Inst::Vop2K { vdst, .. }
            | Inst::Vop3Vop2 { vdst, .. }
            | Inst::Vop3p { vdst, .. }
            | Inst::Permlane { vdst, .. }
            | Inst::Vintrp { vdst, .. }
            | Inst::Vop3Interp { vdst, .. } => {
                v_const[vdst as usize] = None;
            }
            Inst::Vop3 { op, vdst, .. } => {
                if op == VectorAlu3Op::ReadLaneB32 {
                    if vdst == 126 || vdst == 127 {
                        *v_const = [None; 256];
                    }
                } else {
                    clear_range(v_const, vdst, if op.is_shift64() { 2 } else { 1 });
                }
            }
            Inst::VopCarry { vdst, sdst, .. } => {
                v_const[vdst as usize] = None;
                if matches!(sdst, ScalarDst::ExecLo | ScalarDst::ExecHi) {
                    *v_const = [None; 256];
                }
            }
            Inst::Vop3Omod { ref inst, .. } | Inst::Vop3OpSel { ref inst, .. } => {
                clear_non_const_writes(v_const, inst);
            }
            Inst::Sdwa(ref i) => match i.op {
                SdwaOp::Vopc(op) => {
                    if !op.cmpx && matches!(i.sdst, ScalarDst::ExecLo | ScalarDst::ExecHi) {
                        *v_const = [None; 256];
                    }
                }
                SdwaOp::Vop1(_) | SdwaOp::Vop2(_) | SdwaOp::Carry(_) => {
                    v_const[i.vdst as usize] = None;
                }
            },
            Inst::Dpp(ref i) => {
                if !matches!(i.op, DppOp::Vopc(_)) {
                    v_const[i.vdst as usize] = None;
                }
            }
            Inst::Global { op, vdst, .. } => {
                if op.is_load() {
                    clear_range(v_const, vdst, op.data_dwords());
                }
            }
            Inst::Mubuf { op, vdata, tfe, .. } => {
                if op.is_load() {
                    clear_range(v_const, vdata, op.data_dwords() + u8::from(tfe));
                }
            }
            Inst::Mtbuf { op, vdata, tfe, .. } => {
                if op.is_load() {
                    clear_range(v_const, vdata, op.data_dwords() + u8::from(tfe));
                }
            }
            Inst::MubufAtomic { op, vdata, glc, .. } => {
                if glc {
                    clear_range(v_const, vdata, op.data_dwords());
                }
            }
            Inst::Mimg(ref m) => {
                if !m.op.is_store() {
                    clear_range(v_const, m.vdata, m.data_dwords());
                }
            }
            Inst::ImageBvh64IntersectRay { vdst, .. } => {
                clear_range(v_const, vdst, 5);
            }
            Inst::Ds { op, vdst, .. } => {
                clear_range(v_const, vdst, op.rtn_dwords());
            }
            Inst::Ds2 { op, vdst, .. } => {
                let rtn = if op.is_read() {
                    2 * op.slot_dwords()
                } else if op == Ds2Op::CmpstRtnB32 {
                    1
                } else {
                    0
                };
                clear_range(v_const, vdst, rtn);
            }
        }
    }

    let mut max_reach = 0u32;
    for bb in blocks {
        let mut v_const: [Option<u32>; 256] = [None; 256];
        for d in &bb.insts {
            match d.op {
                Inst::Vop1 {
                    op: VectorAlu1Op::MovB32,
                    vdst,
                    src0,
                }
                | Inst::Vop3Vop1 {
                    op: VectorAlu1Op::MovB32,
                    vdst,
                    src0,
                    clamp: false,
                    abs: false,
                    neg: false,
                } => {
                    v_const[vdst as usize] = const_src_val(&v_const, src0);
                }
                Inst::Ds {
                    op,
                    vdst,
                    addr,
                    offset0,
                    offset1,
                    ..
                } => {
                    if op.uses_lds() {
                        if op == DsOp::Append {
                            return None;
                        }
                        let base = v_const[addr as usize]?;
                        let imm_off = ((offset1 as u32) << 8) | (offset0 as u32);
                        let width: u32 = match op {
                            DsOp::WriteB16
                            | DsOp::ReadU16
                            | DsOp::ReadU16D16
                            | DsOp::ReadU16D16Hi => 2,
                            DsOp::WriteB32
                            | DsOp::ReadB32
                            | DsOp::AddU32
                            | DsOp::AddRtnU32
                            | DsOp::MaxI32
                            | DsOp::MinU32
                            | DsOp::MaxU32
                            | DsOp::AndB32
                            | DsOp::OrB32
                            | DsOp::SubRtnU32
                            | DsOp::WrxchgRtnB32 => 4,
                            DsOp::WriteB64 | DsOp::ReadB64 => 8,
                            DsOp::WriteB96 | DsOp::ReadB96 => 12,
                            DsOp::WriteB128 | DsOp::ReadB128 => 16,
                            DsOp::SwizzleB32 | DsOp::BpermuteB32 | DsOp::Append => return None,
                        };
                        let end_off = imm_off.checked_add(width)?;
                        max_reach = max_reach.max(base.checked_add(end_off)?);
                    }
                    clear_range(&mut v_const, vdst, op.rtn_dwords());
                }
                Inst::Ds2 {
                    op,
                    vdst,
                    addr,
                    offset0,
                    offset1,
                    ..
                } => {
                    let base = v_const[addr as usize]?;
                    let end_off = match op {
                        Ds2Op::CmpstRtnB32 => {
                            let imm_off = ((offset1 as u32) << 8) | (offset0 as u32);
                            imm_off.checked_add(4)?
                        }
                        Ds2Op::Write2B32
                        | Ds2Op::Read2B32
                        | Ds2Op::Write2St64B32
                        | Ds2Op::Read2St64B32
                        | Ds2Op::Write2B64
                        | Ds2Op::Write2St64B64
                        | Ds2Op::Read2B64 => {
                            let stride = op.stride_bytes();
                            let slot_bytes = (op.slot_dwords() as u32) * 4;
                            let off0 = (offset0 as u32).checked_mul(stride)?;
                            let off1 = (offset1 as u32).checked_mul(stride)?;
                            off0.max(off1).checked_add(slot_bytes)?
                        }
                    };
                    max_reach = max_reach.max(base.checked_add(end_off)?);
                    let rtn = if op.is_read() {
                        2 * op.slot_dwords()
                    } else if op == Ds2Op::CmpstRtnB32 {
                        1
                    } else {
                        0
                    };
                    clear_range(&mut v_const, vdst, rtn);
                }
                _ => clear_non_const_writes(&mut v_const, &d.op),
            }
        }
    }
    (max_reach > 0).then_some(max_reach)
}

/// Every VGPR read or written by `inst`, using the same [`Usage`] table that builds
/// [`IrModule::used_vgprs`].
pub fn inst_used_vgprs(inst: &Inst) -> BTreeSet<u8> {
    let mut u = Usage::default();
    u.collect(inst);
    u.vgprs
}

/// Whether the value `v<reg>` holds when the program starts may be read.
///
/// Conservative in the "read" direction: the scan follows the instructions in program order
/// and stops at the first one that touches the register. `false` only when that one is a plain
/// overwrite ([`overwrites_vgpr`]) in the straight-line code before the first branch, or when
/// nothing touches the register at all.
pub fn vgpr_live_in(program: &Program, reg: u8) -> bool {
    let touches = |op: &Inst| {
        let mut u = Usage::default();
        u.collect(op);
        u.vgprs.contains(&reg)
    };
    for (i, d) in program.instructions.iter().enumerate() {
        if matches!(d.op, Inst::Branch { .. }) {
            // Past a branch program order is no longer execution order.
            return program.instructions[i..].iter().any(|d| touches(&d.op));
        }
        if touches(&d.op) {
            return !overwrites_vgpr(&d.op, reg);
        }
    }
    false
}

/// `inst` writes `v<reg>` in full without reading it. Instruction kinds not listed count as
/// reads.
fn overwrites_vgpr(inst: &Inst, reg: u8) -> bool {
    use hamlet_rdna::{VectorAlu1Op, VectorAlu2Op, VectorAlu3Op};
    // A source operand (1 or 2 registers wide) that covers the register.
    let src = |o: Operand| matches!(o, Operand::Vgpr(v) if v == reg || v.wrapping_add(1) == reg);
    let within = |base: u8, n: u8| reg >= base && reg - base < n;
    // `v_fmac` / `v_mac` accumulate into their destination.
    let accumulates = |op: VectorAlu2Op| {
        matches!(
            op,
            VectorAlu2Op::FmacF32 | VectorAlu2Op::MacF32 | VectorAlu2Op::MacLegacyF32 | VectorAlu2Op::FmacF16 | VectorAlu2Op::PkFmacF16
        )
    };
    match *inst {
        Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => {
            !matches!(op, VectorAlu1Op::Nop | VectorAlu1Op::ReadFirstLaneB32) && vdst == reg && !src(src0)
        }
        Inst::Vop2 { op, vdst, src0, vsrc1 } => vdst == reg && vsrc1 != reg && !src(src0) && !accumulates(op),
        Inst::Vop3Vop2 { op, vdst, src0, src1, src2, .. } => {
            vdst == reg && !src(src0) && !src(src1) && !src(src2) && !accumulates(op)
        }
        Inst::Vop3 { op, vdst, src0, src1, src2, .. } => {
            op != VectorAlu3Op::ReadLaneB32
                && within(vdst, if op.is_shift64() { 2 } else { 1 })
                && !src(src0)
                && !src(src1)
                && !src(src2)
        }
        Inst::Mubuf { op, vdata, vaddr, offen, idxen, tfe, .. } => {
            op.is_load() && within(vdata, op.data_dwords() + u8::from(tfe)) && !within(vaddr, u8::from(offen) + u8::from(idxen))
        }
        _ => false,
    }
}

/// Static long branches (m6 prep K §3.3): `s_getpc_b64 s[N:N+1]; s_{add,sub}_u32 sN, sN, lit;
/// s_{addc,subb}_u32 sN+1, sN+1, 0; s_setpc_b64 s[N:N+1]`, target = getpc pc + 4 ± lit, which
/// must be an instruction start. Returns setpc index -> target index. Any other `s_setpc_b64`
/// stays unsupported (the emitter rejects it).
fn find_long_branches(program: &Program, pc_to_idx: &BTreeMap<u32, usize>) -> BTreeMap<usize, usize> {
    use hamlet_rdna::{ScalarAlu1Op as S1, ScalarAlu2Op as S2};
    let ins = &program.instructions;
    let mut out = BTreeMap::new();
    for idx in 3..ins.len() {
        let Inst::Sop1 { op: S1::SetPcB64, src0: Operand::Sgpr(n), .. } = ins[idx].op else { continue };
        let Inst::Sop1 { op: S1::GetPcB64, sdst: ScalarDst::Sgpr(g), .. } = ins[idx - 3].op else { continue };
        let Inst::Sop2 { op: add, sdst: ScalarDst::Sgpr(lo), src0: Operand::Sgpr(lo_s), src1: Operand::Literal(lit) } = ins[idx - 2].op
        else {
            continue;
        };
        let Inst::Sop2 { op: carry, sdst: ScalarDst::Sgpr(hi), src0: Operand::Sgpr(hi_s), src1: Operand::InlineInt(0) } =
            ins[idx - 1].op
        else {
            continue;
        };
        let forward = match (add, carry) {
            (S2::AddU32, S2::AddcU32) => true,
            (S2::SubU32, S2::SubbU32) => false,
            _ => continue,
        };
        if g != n || lo != n || lo_s != n || hi != n + 1 || hi_s != n + 1 {
            continue;
        }
        let base = ins[idx - 3].pc_bytes as i64 + 4;
        let target = if forward { base + lit as i64 } else { base - lit as i64 };
        if let Some(&t) = u32::try_from(target).ok().and_then(|t| pc_to_idx.get(&t)) {
            out.insert(idx, t);
        }
    }
    out
}

/// Register and feature usage gathered across every decoded instruction.
#[derive(Default)]
struct Usage {
    sgprs: BTreeSet<u8>,
    vgprs: BTreeSet<u8>,
    uses_lds: bool,
    uses_ray_query: bool,
    uses_fp_ops: bool,
    uses_exec_mask: bool,
    graphics: GraphicsIo,
    uses_images: bool,
    uses_buffer_descriptors: bool,
}

impl Usage {
    fn sgpr_range(&mut self, base: u8, count: u8) {
        self.sgprs
            .extend((0..count).map(|k| base.saturating_add(k)));
    }

    fn vgpr_range(&mut self, base: u8, count: u8) {
        self.vgprs
            .extend((0..count).map(|k| base.saturating_add(k)));
    }

    /// Mark a source operand spanning `dwords` registers (1 or 2).
    fn operand(&mut self, op: Operand, dwords: u8) {
        match op {
            Operand::Sgpr(s) => self.sgpr_range(s, dwords),
            Operand::Vgpr(v) => self.vgpr_range(v, dwords),
            _ => {}
        }
    }

    /// Mark a scalar destination spanning `dwords` registers.
    fn sdst(&mut self, dst: ScalarDst, dwords: u8) {
        match dst {
            ScalarDst::Sgpr(s) => self.sgpr_range(s, dwords),
            ScalarDst::ExecLo | ScalarDst::ExecHi => self.uses_exec_mask = true,
            _ => {}
        }
    }

    fn collect(&mut self, inst: &Inst) {
        use hamlet_rdna::{Ds2Op, DsOp, VectorAlu1Op, VectorAlu3Op};
        match *inst {
            Inst::Sop1 { op, sdst, src0 } => {
                let (dst_w, src_w) = op.widths();
                if op.is_saveexec() {
                    self.uses_exec_mask = true;
                }
                self.sdst(sdst, dst_w);
                self.operand(src0, src_w);
            }
            Inst::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } => {
                let (dst_w, s0_w, s1_w) = op.widths();
                self.sdst(sdst, dst_w);
                self.operand(src0, s0_w);
                self.operand(src1, s1_w);
            }
            Inst::SopkMovI32 { sdst, .. } => self.sdst(sdst, 1),
            Inst::Sopk { op, sdst, .. } => {
                if !op.is_waitcnt() {
                    self.sdst(sdst, 1);
                }
            }
            Inst::Sopc { src0, src1, .. } => {
                self.operand(src0, 1);
                self.operand(src1, 1);
            }
            Inst::Vop1 { op, vdst, src0 } | Inst::Vop3Vop1 { op, vdst, src0, .. } => {
                match op {
                    VectorAlu1Op::Nop => return,
                    VectorAlu1Op::ReadFirstLaneB32 => {
                        self.sgprs.insert(vdst);
                    }
                    _ => {
                        self.vgprs.insert(vdst);
                    }
                }
                if op.uses_fp() {
                    self.uses_fp_ops = true;
                }
                self.operand(src0, 1);
            }
            Inst::Vop2 {
                op,
                vdst,
                src0,
                vsrc1,
            } => {
                self.vgprs.insert(vdst);
                self.vgprs.insert(vsrc1);
                self.operand(src0, 1);
                if op.is_f32() || op.is_f16() {
                    self.uses_fp_ops = true;
                }
            }
            Inst::Vop3Vop2 {
                op,
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                self.vgprs.insert(vdst);
                self.operand(src0, 1);
                self.operand(src1, 1);
                // v_cndmask_b32 lane mask is an SGPR pair in wave64; v_fmac's src2 is v[vdst].
                let cnd = op == hamlet_rdna::VectorAlu2Op::CndmaskB32;
                self.operand(src2, if cnd { 2 } else { 1 });
                if op.is_f32() || op.is_f16() {
                    self.uses_fp_ops = true;
                }
            }
            Inst::Vop3 {
                op,
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                let wide = if op.is_shift64() { 2 } else { 1 };
                if op == VectorAlu3Op::ReadLaneB32 {
                    self.sgprs.insert(vdst);
                } else {
                    self.vgpr_range(vdst, wide);
                }
                if op.is_f32() || op.is_f16() {
                    self.uses_fp_ops = true;
                }
                self.operand(src0, 1);
                self.operand(src1, wide);
                self.operand(src2, 1);
            }
            Inst::VopCarry {
                vdst,
                sdst,
                src0,
                src1,
                carry_in,
                ..
            } => {
                self.vgprs.insert(vdst);
                self.sdst(sdst, 2);
                self.operand(src0, 1);
                self.operand(src1, 1);
                if let Some(ci) = carry_in {
                    self.operand(ci, 2);
                }
            }
            Inst::Permlane {
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                self.vgprs.insert(vdst);
                self.operand(src0, 1);
                self.operand(src1, 1);
                self.operand(src2, 1);
            }
            Inst::Vopc {
                is_float,
                dst,
                src0,
                src1,
                ..
            } => {
                if is_float {
                    self.uses_fp_ops = true;
                }
                self.sdst(dst, 2);
                self.operand(src0, 1);
                self.operand(src1, 1);
            }
            Inst::Global {
                op,
                vdst,
                vaddr,
                vdata,
                saddr,
                ..
            } => {
                if let Some(s) = saddr {
                    self.sgpr_range(s, 2);
                    self.vgprs.insert(vaddr);
                } else {
                    self.vgpr_range(vaddr, 2);
                }
                let base = if op.is_load() { vdst } else { vdata };
                self.vgpr_range(base, op.data_dwords());
            }
            Inst::Ds {
                op,
                vdst,
                addr,
                data0,
                ..
            } => {
                // ds_swizzle / ds_bpermute are cross-lane ops and never touch LDS memory.
                if op.uses_lds() {
                    self.uses_lds = true;
                }
                if op.uses_addr() {
                    self.vgprs.insert(addr);
                }
                self.vgpr_range(data0, op.data_dwords());
                self.vgpr_range(vdst, op.rtn_dwords());
                if op == DsOp::Append {
                    // M0 (base) is always tracked as its own variable.
                    self.uses_exec_mask = true;
                }
            }
            Inst::Ds2 {
                op,
                vdst,
                addr,
                data0,
                data1,
                ..
            } => {
                self.uses_lds = true;
                self.vgprs.insert(addr);
                let w = op.slot_dwords();
                if op.is_write() {
                    self.vgpr_range(data0, w);
                    self.vgpr_range(data1, w);
                } else if op.is_read() {
                    self.vgpr_range(vdst, 2 * w);
                } else {
                    // ds_cmpst_rtn_b32: compare value, new value, old value returned.
                    debug_assert_eq!(op, Ds2Op::CmpstRtnB32);
                    self.vgprs.insert(data0);
                    self.vgprs.insert(data1);
                    self.vgprs.insert(vdst);
                }
            }
            Inst::MubufAtomic {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offen,
                idxen,
                ..
            } => {
                self.uses_buffer_descriptors = true;
                self.vgpr_range(vdata, op.data_dwords());
                self.vgpr_range(vaddr, u8::from(offen) + u8::from(idxen));
                self.sgpr_range(srsrc, 4);
                if let Some(o) = soffset {
                    self.operand(o, 1);
                }
            }
            Inst::Vop3OpSel { ref inst, .. } => self.collect(inst),
            Inst::SetregImm32 { .. } => {}
            Inst::Vop3Interp {
                vdst,
                src,
                src2,
                op,
                attr,
                attrchan,
                high,
                ..
            } => {
                self.uses_fp_ops = true;
                self.vgprs.insert(vdst);
                // Packed-f16 attribute data: each of the 4 attribute dwords (`attrchan` 0..3)
                // holds two f16 lanes (`high = false` low 16 bits, `high = true` high 16 bits).
                let use_ = self.graphics.ps_attrs.entry(attr).or_default();
                use_.channels |= 1 << ((2 * (attrchan & 1) + u8::from(high)) & 3);
                if attrchan < 2 {
                    use_.f16_lo = true;
                } else {
                    use_.f16_hi = true;
                }
                use_.interpolated = true;
                self.operand(src, 1);
                if op != hamlet_rdna::Vop3InterpOp::P1llF16 {
                    self.operand(src2, 1);
                }
            }
            Inst::ImageBvh64IntersectRay { vdst, vaddr, .. } => {
                self.uses_ray_query = true;
                self.vgpr_range(vaddr, 8);
                self.vgpr_range(vdst, 5);
            }
            Inst::Smem {
                op,
                sdst,
                sbase,
                soffset,
                ..
            } => {
                self.sgpr_range(sbase, if op.is_buffer() { 4 } else { 2 });
                if op.is_buffer() {
                    self.uses_buffer_descriptors = true;
                }
                if let Some(o) = soffset {
                    self.operand(o, 1);
                }
                self.sdst(sdst, op.dwords());
            }
            Inst::Mubuf {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offen,
                idxen,
                tfe,
                ..
            } => {
                self.uses_buffer_descriptors = true;
                self.vgpr_range(vdata, op.data_dwords() + u8::from(tfe && op.is_load()));
                self.vgpr_range(vaddr, u8::from(offen) + u8::from(idxen));
                self.sgpr_range(srsrc, 4);
                if let Some(o) = soffset {
                    self.operand(o, 1);
                }
            }
            Inst::Mtbuf {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offen,
                idxen,
                tfe,
                ..
            } => {
                self.uses_buffer_descriptors = true;
                self.uses_fp_ops = true;
                self.vgpr_range(vdata, op.data_dwords() + u8::from(tfe && op.is_load()));
                self.vgpr_range(vaddr, u8::from(offen) + u8::from(idxen));
                self.sgpr_range(srsrc, 4);
                if let Some(o) = soffset {
                    self.operand(o, 1);
                }
            }
            Inst::Mimg(ref m) => {
                if m.op.is_bvh() {
                    self.uses_ray_query = true;
                    self.uses_fp_ops = true;
                } else {
                    self.uses_images = true;
                    self.uses_fp_ops = true;
                }
                self.vgpr_range(m.vdata, m.data_dwords());
                self.vgprs.extend(m.address_registers());
                let rsrc_dwords = if m.op.is_bvh() || m.r128 { 4 } else { 8 };
                self.sgpr_range(m.srsrc, rsrc_dwords);
                if m.op.uses_sampler() {
                    self.sgpr_range(m.ssamp, 4);
                }
            }
            Inst::Exp {
                target,
                en,
                vsrc,
                compr,
                vm,
                ..
            } => {
                self.uses_fp_ops = true;
                if compr {
                    // Packed f16 pairs: components 0-1 live in vsrc0, 2-3 in vsrc1.
                    if en & 0x3 != 0 {
                        self.vgprs.insert(vsrc[0]);
                    }
                    if en & 0xC != 0 {
                        self.vgprs.insert(vsrc[1]);
                    }
                } else {
                    for (k, &v) in vsrc.iter().enumerate() {
                        if (en >> k) & 1 != 0 {
                            self.vgprs.insert(v);
                        }
                    }
                }
                self.uses_exec_mask = true;
                self.graphics.uses_valid_mask |= vm;
                match target {
                    ExpTarget::Mrt(n) => {
                        self.graphics.mrts.insert(n);
                    }
                    ExpTarget::MrtZ => {
                        self.graphics.mrtz = true;
                        self.graphics.mrtz_depth |= en & 1 != 0;
                        self.graphics.mrtz_mask |= en & 4 != 0;
                    }
                    ExpTarget::Pos(n) => {
                        self.graphics.pos.insert(n);
                    }
                    ExpTarget::Param(n) => {
                        self.graphics.params.insert(n);
                    }
                    ExpTarget::Null | ExpTarget::Prim => {}
                }
            }
            Inst::Vintrp {
                op,
                vdst,
                vsrc,
                attr,
                attrchan,
            } => {
                self.uses_fp_ops = true;
                self.vgprs.insert(vdst);
                let use_ = self.graphics.ps_attrs.entry(attr).or_default();
                use_.channels |= 1 << (attrchan & 3);
                if op == InterpOp::MovF32 {
                    use_.mov = true;
                } else {
                    use_.interpolated = true;
                    self.vgprs.insert(vsrc);
                }
            }
            Inst::Vop3Nop { .. } => {}
            Inst::SopcExt { op, src0, src1 } => {
                let (w0, w1) = op.widths();
                self.operand(src0, w0);
                self.operand(src1, w1);
            }
            Inst::Vop2K {
                vdst, src0, vsrc1, ..
            } => {
                self.uses_fp_ops = true;
                self.vgprs.insert(vdst);
                self.vgprs.insert(vsrc1);
                self.operand(src0, 1);
            }
            Inst::Vcmp {
                op,
                dst,
                src0,
                src1,
                ..
            } => {
                if op.ty.is_float() {
                    self.uses_fp_ops = true;
                }
                if op.cmpx {
                    self.uses_exec_mask = true;
                }
                self.sdst(dst, 2);
                self.operand(src0, op.ty.dwords());
                self.operand(src1, op.ty.dwords());
            }
            Inst::Vop3Omod { ref inst, .. } => self.collect(inst),
            Inst::Sdwa(ref i) => {
                use hamlet_rdna::SdwaOp;
                match i.op {
                    SdwaOp::Vop1(op) => {
                        self.vgprs.insert(i.vdst);
                        if op.uses_fp() {
                            self.uses_fp_ops = true;
                        }
                    }
                    SdwaOp::Vop2(op) => {
                        self.vgprs.insert(i.vdst);
                        if op.is_f32() || op.is_f16() {
                            self.uses_fp_ops = true;
                        }
                    }
                    SdwaOp::Carry(_) => {
                        self.vgprs.insert(i.vdst);
                    }
                    SdwaOp::Vopc(op) => {
                        if op.ty.is_float() {
                            self.uses_fp_ops = true;
                        }
                        if op.cmpx {
                            self.uses_exec_mask = true;
                        }
                        self.sdst(i.sdst, 2);
                    }
                }
                self.operand(i.src0.operand, 1);
                if let Some(src1) = &i.src1 {
                    self.operand(src1.operand, 1);
                }
            }
            Inst::Dpp(ref i) => {
                use hamlet_rdna::DppOp;
                self.uses_exec_mask = true;
                // A DPP compare writes a lane mask (VCC / EXEC), not `vdst`.
                if !matches!(i.op, DppOp::Vopc(_)) {
                    self.vgprs.insert(i.vdst);
                }
                self.vgprs.insert(i.vsrc0);
                if let Some(v) = i.vsrc1 {
                    self.vgprs.insert(v);
                }
                let fp = match i.op {
                    DppOp::Vop1(op) => op.uses_fp(),
                    DppOp::Vop2(op) => op.is_f32() || op.is_f16(),
                    DppOp::Vopc(op) => op.ty.is_float(),
                    DppOp::Carry(_) => false,
                };
                if fp {
                    self.uses_fp_ops = true;
                }
                if let DppOp::Vopc(op) = i.op
                    && op.cmpx
                {
                    self.uses_exec_mask = true;
                }
            }
            Inst::Vop3p {
                op,
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                if op.is_float() {
                    self.uses_fp_ops = true;
                }
                self.vgprs.insert(vdst);
                self.operand(src0, 1);
                self.operand(src1, 1);
                if op.src_count() == 3 {
                    self.operand(src2, 1);
                }
            }
            Inst::Nop
            | Inst::EndPgm
            | Inst::CodeEnd
            | Inst::WaitCnt(_)
            | Inst::SoppHint { .. }
            | Inst::Barrier
            | Inst::Branch { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hamlet_rdna::decode_program;

    fn lower(words: &[u32], opts: &CompileOptions) -> IrModule {
        lower_program(&decode_program(words).unwrap(), opts).unwrap()
    }

    #[test]
    fn tracks_registers_of_every_milestone2_family() {
        // Raw LLVM gfx10 encodings (see hamlet-rdna golden tests).
        let words = [
            0xF410_1F41,
            0x0000_0000, // s_load_dwordx16 null, s[2:3], s0
            0xF408_0501,
            0x0000_0000, // s_load_dwordx4 s[20:23], s[2:3], s0
            0xE030_0FFF,
            0x0302_0500, // buffer_load_dword v5, off, s[8:11], s3
            0xF19C_9F07,
            0x0003_2732,
            0x1011_172E,
            0x1314_150F,
            0x002A_2825, // bvh64 NSA
            0xD528_0C05,
            0x001A_0501, // v_add_co_ci_u32_e64 v5, s[12:13], v1, v2, s[6:7]
            0xF800_010F,
            0x0102_0304, // exp pos4, v4, v3, v2, v1
            0xC828_8300, // v_interp_p1_f32 v10, v0, attr32.w
            0xD8DC_FF7F,
            0xFE00_0001, // ds_read2_b32 v[254:255], v1
            0xBF9F_0000, // s_code_end
        ];
        let ir = lower(&words, &CompileOptions::default());
        let s: Vec<u8> = ir.used_sgprs.iter().copied().collect();
        for reg in [2, 3, 0, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 6, 7] {
            assert!(s.contains(&reg), "missing s{reg}: {s:?}");
        }
        for reg in [
            5, 1, 2, 39, 40, 41, 42, 50, 46, 23, 17, 16, 15, 21, 20, 19, 37, 42, 4, 3, 10, 0, 254,
            255,
        ] {
            assert!(ir.used_vgprs.contains(&reg), "missing v{reg}");
        }
        assert!(ir.uses_ray_query && ir.uses_lds && ir.uses_fp_ops);
        // s_code_end is never part of the decoded program.
        assert_eq!(ir.instruction_count, 8);
    }

    #[test]
    fn hardware_abi_preseeds_system_registers_and_lds() {
        let words = [0xD880_0000, 0x0000_0201, 0xBF81_0000]; // ds_add_rtn_u32 v0, v1, v2
        let rsrc2 = (6 << 1) | (1 << 7) | (1 << 9) | (1 << 11) | (16 << 15);
        let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, rsrc2, false);
        let ir = lower(
            &words,
            &CompileOptions {
                abi: Some(abi),
                ..Default::default()
            },
        );
        assert_eq!(
            ir.used_sgprs.iter().copied().collect::<Vec<_>>(),
            (0..8).collect::<Vec<_>>()
        );
        assert!(ir.used_vgprs.contains(&1) && ir.used_vgprs.contains(&2));
        assert_eq!(ir.lds_bytes, 8192);

        let too_many = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 17 << 1, false);
        let err = lower_program(
            &decode_program(&words).unwrap(),
            &CompileOptions {
                abi: Some(too_many),
                ..Default::default()
            },
        );
        assert!(matches!(err, Err(IrError::UnsupportedAbi { .. })));
    }

    #[test]
    fn hints_and_waitcnts_are_dropped_from_blocks() {
        let words = [
            0xBFA1_0000, // s_clause
            0xBD7F_1234, // s_waitcnt_lgkmcnt exec_hi, 0x1234
            0x7E00_0000, // v_nop
            0xBF81_0000, // s_endpgm
        ];
        let ir = lower(&words, &CompileOptions::default());
        assert_eq!(ir.blocks.len(), 1);
        assert_eq!(ir.blocks[0].insts.len(), 1);
        assert_eq!(ir.instruction_count, 4);
    }
    // @probe-begin
    #[test]
    fn default_options_carry_no_probe() {
        assert!(CompileOptions::default().probe.is_none());
        assert_eq!(ProbeSpec { x: 1, y: 2 }, ProbeSpec { x: 1, y: 2 });
    }
    // @probe-end

    #[test]
    fn static_mesh_lds_reach_tightens_constant_addr_and_keeps_dynamic_fallback() {
        use hamlet_rdna::{DsOp, VectorAlu1Op, VectorAlu2Op};

        let mesh_opts = CompileOptions {
            lds_bytes: 16_384,
            abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, 0, 0, false)),
            ..Default::default()
        };

        // (a) Static constant VGPR address: v_mov v0, 0; ds_write_b32 v0, v1 offset:8;
        //     ds_read_b32 v2, v0 offset:4 -> max reach 12 B -> rounded up to 64 B.
        let static_prog = Program {
            instructions: vec![
                DecodedInst {
                    pc_bytes: 0,
                    size_bytes: 4,
                    op: Inst::Vop1 {
                        op: VectorAlu1Op::MovB32,
                        vdst: 0,
                        src0: Operand::InlineInt(0),
                    },
                },
                DecodedInst {
                    pc_bytes: 4,
                    size_bytes: 8,
                    op: Inst::Ds {
                        op: DsOp::WriteB32,
                        vdst: 0,
                        addr: 0,
                        data0: 1,
                        offset0: 8,
                        offset1: 0,
                    },
                },
                DecodedInst {
                    pc_bytes: 12,
                    size_bytes: 8,
                    op: Inst::Ds {
                        op: DsOp::ReadB32,
                        vdst: 2,
                        addr: 0,
                        data0: 0,
                        offset0: 4,
                        offset1: 0,
                    },
                },
                DecodedInst {
                    pc_bytes: 20,
                    size_bytes: 4,
                    op: Inst::EndPgm,
                },
            ],
        };
        let static_ir = lower_program(&static_prog, &mesh_opts).unwrap();
        assert!(static_ir.uses_lds);
        assert_eq!(static_ir.lds_bytes, 64);

        // (b) Dynamic (uninitialized) VGPR address -> falls back to opts.lds_bytes (16384).
        let dynamic_uninit_prog = Program {
            instructions: vec![
                DecodedInst {
                    pc_bytes: 0,
                    size_bytes: 8,
                    op: Inst::Ds {
                        op: DsOp::ReadB32,
                        vdst: 2,
                        addr: 0,
                        data0: 0,
                        offset0: 4,
                        offset1: 0,
                    },
                },
                DecodedInst {
                    pc_bytes: 8,
                    size_bytes: 4,
                    op: Inst::EndPgm,
                },
            ],
        };
        let dyn_ir = lower_program(&dynamic_uninit_prog, &mesh_opts).unwrap();
        assert!(dyn_ir.uses_lds);
        assert_eq!(dyn_ir.lds_bytes, 16_384);

        // (c) Clobbered (computed) VGPR address -> falls back to opts.lds_bytes (16384).
        let computed_prog = Program {
            instructions: vec![
                DecodedInst {
                    pc_bytes: 0,
                    size_bytes: 4,
                    op: Inst::Vop1 {
                        op: VectorAlu1Op::MovB32,
                        vdst: 0,
                        src0: Operand::InlineInt(0),
                    },
                },
                DecodedInst {
                    pc_bytes: 4,
                    size_bytes: 4,
                    op: Inst::Vop2 {
                        op: VectorAlu2Op::AddNcU32,
                        vdst: 0,
                        src0: Operand::Vgpr(5),
                        vsrc1: 0,
                    },
                },
                DecodedInst {
                    pc_bytes: 8,
                    size_bytes: 8,
                    op: Inst::Ds {
                        op: DsOp::WriteB32,
                        vdst: 0,
                        addr: 0,
                        data0: 1,
                        offset0: 0,
                        offset1: 0,
                    },
                },
                DecodedInst {
                    pc_bytes: 16,
                    size_bytes: 4,
                    op: Inst::EndPgm,
                },
            ],
        };
        let computed_ir = lower_program(&computed_prog, &mesh_opts).unwrap();
        assert!(computed_ir.uses_lds);
        assert_eq!(computed_ir.lds_bytes, 16_384);
    }
}
