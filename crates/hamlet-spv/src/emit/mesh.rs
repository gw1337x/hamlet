//! RDNA 2 NGG primitive shaders as `MeshEXT` (`m6_ngg_geometry_spec.md` section 5).
//!
//! Model: one workgroup of 128 invocations = 2 x wave64, lane `L` of wave `W` is invocation
//! `64·W + L` (= `LocalInvocationId.x`; the pipeline requires full subgroups of 64). The wave
//! state machine is the compute one (EXEC / VCC / ballots on the subgroup) with four changes:
//!
//! * **Exports are buffered.** `exp pos0` / `pos1` (clip distances) / `param<n>` / `prim` store
//!   into Function variables of the exporting invocation and set a flag. After the program ends
//!   the epilogue issues one uniform `OpSetMeshOutputsEXT` with the counts the program sent in
//!   `GS_ALLOC_REQ`, then each invocation writes its vertex `idx < verts` and its triangle
//!   `idx < prims` (indices `[8:0] / [18:10] / [28:20]`, each clamped to `verts - 1`).
//!   Every output below the counts is written, exported or not (m6 p3f): an invocation that
//!   exported nothing writes position `(0, 0, 0, 0)` / triangle `(0, 0, 0)`, which rasterize
//!   nothing. Counts that are not counts (a field above the group size of 128, e.g. from the
//!   negative counts the title computes for a group past its last meshlet when GPU-written
//!   draw data is stale) give an empty group. Before that, such a group declared 128 vertices
//!   and 128 triangles and wrote none of them; the draw holding the only such group of run
//!   `h1` never finished and the device was lost.
//! * **`s_sendmsg GS_ALLOC_REQ`** (message 9) stores `m0` (`prims << 12 | verts`) into a
//!   Workgroup word, from lane 0 of the sending wave.
//! * **Barriers run at one site.** The title executes `s_barrier` at different static sites per
//!   wave. Lowering each to an inline `OpControlBarrier` inside the block switch would put a
//!   barrier in non-uniform control flow. Instead the IR ends a basic block at every barrier, the
//!   inner state machine leaves its loop when it reaches one (`at_barrier`), and an outer phase
//!   loop executes the only `OpControlBarrier` of the module. Whether to run another phase is
//!   decided from a Workgroup counter of invocations not yet done, read right after the barrier,
//!   so the decision (and every barrier) is workgroup-uniform even if the waves executed
//!   different numbers of barriers. Counters rotate over three words (see `emit_phase_vote`).
//! * **Registers at launch:** `s3 = wave id << 24`, `v5 = WorkgroupId.x · 128 + idx`, user
//!   data `s16 + j` from push-constant user slot `j` (`MESH_USER_SGPR_BASE`).
//!
//! **Direct Mesh Export** (M7-V3 spec Decision 4 + amendments A2 / A3; `HAMLET_DIRECT_MESH_EXPORT`,
//! default on, and a `Direct { alloc_phase: k }` [`hamlet_ir::mesh_export_plan`]) replaces the
//! buffering:
//!
//! * **Set outputs once, uniformly** ([`SpvBuilder::emit_direct_mesh_setup`]). Right after the
//!   barrier that ends phase `k`, the allocation word is read, sanitized exactly as the staged
//!   epilogue does, and the module's single static `OpSetMeshOutputsEXT` runs; `nv` / `np` /
//!   `m0` go to uniform Function variables and `outputs_set` is raised. On the phase loop the
//!   site sits after the vote under `!outputs_set && (phase == k + 1 || leave)` (the `leave` arm
//!   covers groups whose waves all finish earlier); on the linear-phases path it follows the
//!   barrier between phase `k` and `k + 1` unconditionally (the final barrier if there is none).
//! * **Zero-fill:** right after it, invocation `idx < nv` writes position `(0, 0, 0, 0)`, zero
//!   clip distances and zero parameters to vertex `idx`, and `idx < np` writes triangle
//!   `(0, 0, 0)`, cull `false` and layer / viewport 0. Later exports overwrite in program order.
//! * **Exports** of an active lane store straight to the `MeshEXT` outputs at `idx`, guarded by
//!   `idx < nv` (vertex targets) or `idx < np` (`prim`), with `nv` / `np` read from the Function
//!   variables, which hold 0 until the setup ran (so every `Output` store is behind the setup).
//!   `prim` indices are clamped to `nv - 1` at export time. Component assembly is unchanged.
//! * **Hoisted allocs (A2):** for a `GS_ALLOC_REQ` the plan counts one phase early
//!   ([`hamlet_ir::alloc_hoists`]), the guest `s_barrier` before it evaluates the pure SALU
//!   prefix into fresh SSA values (no SGPR / `m0` / `SCC` write) and publishes the word from
//!   guest lane 0 ([`SpvBuilder::emit_alloc_word_store`], the same store as `s_sendmsg`), so it
//!   is visible right after that barrier without an extra barrier. The real `s_sendmsg` of a
//!   hoisted site then stores nothing (it would write the same value after the read).
//! * Misc `Layer` / `ViewportIndex` keep their per-vertex Workgroup words and the per-primitive
//!   resolution in the epilogue, from the raw `exp prim` word kept in a Function variable (as
//!   the staged lowering does). Mesh `Output` variables must not be read
//!   (VUID-StandaloneSpirv-MeshEXT-07107), so under diagnostics codegen (`emit_diag`) `buf_pos` /
//!   `buf_clip` become Function shadows of the written position / clip distances, which
//!   `HAMLET_MESH_DIAG` reads. No `[vec4; 128]` staging exists.
//! * No barrier is added (A3): the phase loop keeps its single `OpControlBarrier`, the
//!   linear-phases path its one barrier per guest phase plus the final one.

use super::*;
use hamlet_ir::{AllocPrefixBinOp, AllocPrefixOp, MESH_LOCAL_SIZE, MESH_USER_SGPR_BASE, MeshExportPlan};
use hamlet_rdna::{DecodedInst, ExpTarget};
use std::collections::HashSet;

/// Outer phases at most (a uniform guard: the title needs 3 barriers + 2).
pub(super) const MAX_MESH_PHASES: u32 = 64;

/// One per-vertex `vec4` export buffer: either a Workgroup LDS `[vec4; 128]` array (frees 4 VGPRs
/// per attribute across the outer phase loop, zero extra barriers because invocation `idx` exclusively
/// reads/writes its own slot `idx`) or a Function `vec4` variable fallback.
#[derive(Default, Clone, Copy)]
struct MeshBuf {
    var: u32,
    is_wg: bool,
}

#[derive(Default)]
pub(super) struct MeshState {
    pub ty_v4f32: u32,
    ty_ptr_func_v4f32: u32,
    ty_ptr_wg_v4f32: u32,
    ty_ptr_out_v4f32: u32,
    ty_ptr_out_f32: u32,
    ty_ptr_out_v3u32: u32,
    ty_ptr_out_bool: u32,
    ty_ptr_out_u32: u32,
    /// `PerVertex` output array (`Position` [+ `ClipDistance[clip]`]).
    var_verts: u32,
    clip: u32,
    misc_layer: bool,
    misc_viewport: bool,
    var_prim_idx: u32,
    var_prim_cull: u32,
    var_prim_layer: u32,
    var_prim_viewport: u32,
    wg_layer: u32,
    wg_viewport: u32,
    out_params: BTreeMap<u8, u32>,
    /// Per-vertex output arrays for channels `2..=3` of packed-`f16` parameters (`m6 p3m16`).
    out_params_hi: BTreeMap<u8, u32>,
    /// Workgroup words: allocation `m0`, phase counters `[3]`.
    var_alloc: u32,
    var_votes: u32,
    ty_ptr_wg_word: u32,
    // Per-vertex export buffers (Workgroup LDS `[vec4; 128]` when `fast_codegen` and within LDS
    // budget, else Function `vec4` variables).
    buf_pos: MeshBuf,
    buf_clip: MeshBuf,
    buf_params: BTreeMap<u8, MeshBuf>,
    buf_params_hi: BTreeMap<u8, MeshBuf>,
    buf_prim: u32,
    did_vtx: u32,
    did_prim: u32,
    pub at_barrier: u32,
    pub phase: u32,
    /// `LocalInvocationId.x` (the output index), loaded at entry.
    pub idx: u32,
    /// `bool`: the host asked for the mesh diagnostics report (`diag_bda` bit 0, m6 p3f).
    diag_on: u32,
    /// Direct Mesh Export lowering (see the module docs); `None` = staged.
    direct: Option<DirectExport>,
}

/// State of the Direct Mesh Export lowering of one module.
#[derive(Default)]
struct DirectExport {
    /// The plan's `alloc_phase` `k`: outputs are set after the barrier that ends phase `k`.
    alloc_phase: u32,
    /// Guest `s_barrier` pc -> the hoisted alloc prefix to evaluate and publish there (A2).
    publish_at: HashMap<u32, Vec<DecodedInst>>,
    /// `s_sendmsg GS_ALLOC_REQ` pcs whose word was already published at the barrier.
    hoisted_allocs: HashSet<u32>,
    /// Function `u32` variables: setup ran, sanitized vertex / primitive counts, raw `m0`.
    outputs_set: u32,
    nv: u32,
    np: u32,
    m0: u32,
}

/// Mesh diagnostics report (`HAMLET_MESH_DIAG=1`, m6 p3f), u32 offsets from the frame slot's
/// `diag_bda`, written only when the host sets bit 0 of `diag_bda` on a mesh draw:
/// groups, groups with 0 primitives, sum of vertex / primitive counts, vertices written,
/// with NaN / Inf, with `w <= 0`, inside the clip volume, with a negative clip distance,
/// vertex / primitive slots below the count that the program never exported, degenerate
/// triangles; then three "first" records claimed by compare-exchange (first vertex with a
/// non-zero position, first vertex inside the clip volume, first triangle) and the largest
/// counts seen.
pub mod mesh_diag {
    pub const BASE: u64 = 128;
    pub const GROUPS: u64 = BASE;
    pub const GROUPS_NO_PRIMS: u64 = BASE + 4;
    pub const SUM_VERTS: u64 = BASE + 8;
    pub const SUM_PRIMS: u64 = BASE + 12;
    pub const VERTS_WRITTEN: u64 = BASE + 16;
    pub const VERTS_NAN: u64 = BASE + 20;
    pub const VERTS_W_LE0: u64 = BASE + 24;
    pub const VERTS_IN_CLIP: u64 = BASE + 28;
    pub const VERTS_CLIP_NEG: u64 = BASE + 32;
    pub const VERTS_MISSING: u64 = BASE + 36;
    pub const PRIMS_MISSING: u64 = BASE + 40;
    pub const PRIMS_DEGENERATE: u64 = BASE + 44;
    /// Claim word, then work id, x, y, z, w (f32 bits), `nv | np << 16`, workgroup id.
    pub const FIRST_VTX: u64 = BASE + 48;
    /// Claim word, then work id, x, y, z, w.
    pub const FIRST_IN_CLIP: u64 = BASE + 80;
    /// Claim word, then work id, raw `exp prim` word, clamped indices `i0 | i1 << 10 | i2 << 20`.
    pub const FIRST_PRIM: u64 = BASE + 104;
    pub const MAX_PRIMS: u64 = BASE + 120;
    pub const MAX_VERTS: u64 = BASE + 124;
    /// Claim word, then for the first invocation below the vertex count that exported no
    /// vertex: work id, output index, subgroup lane, subgroup size, final CFG block, phases
    /// run, iteration count, EXEC low / high, `nv | np << 16`.
    pub const FIRST_MISSING: u64 = BASE + 128;
    /// Groups whose `GS_ALLOC_REQ` word held a count above the group size (emitted empty), then
    /// the work id and `m0` of one of them.
    pub const GROUPS_BAD_COUNTS: u64 = BASE + 192;
    pub const BAD_COUNTS_WORK: u64 = BASE + 196;
    pub const BAD_COUNTS_M0: u64 = BASE + 200;
    /// Claim word, then for the first vertex with a NaN/Inf component: work id, x, y, z, w
    /// (f32 bits), `nv | np << 16`, workgroup id, invocation index (bytes 332..368).
    pub const FIRST_NAN: u64 = BASE + 204;
}

/// Classify `exp pos1` exports in a mesh shader: `(clip_count, misc_layer, misc_viewport)`.
/// When only Z (`en & 4`) and/or W (`en & 8`) are exported without X/Y, `pos1` carries the
/// RDNA 2 `VS_OUT_MISC_VEC_ENA` vector (`Z[10:0]` = `Layer`, `W[3:0]` = `ViewportIndex`).
/// Otherwise `pos1` carries `ClipDistance[0..clip]`.
fn pos1_layout(ir: &IrModule) -> (u32, bool, bool) {
    let mut en_mask = 0u8;
    for b in &ir.blocks {
        for d in &b.insts {
            if let Inst::Exp { target: ExpTarget::Pos(1), en, .. } = &d.op {
                en_mask |= *en & 0xF;
            }
        }
    }
    if en_mask == 0 {
        return (0, false, false);
    }
    if (en_mask & 0x3) == 0 && (en_mask & 0xC) != 0 {
        return (0, (en_mask & 0x4) != 0, (en_mask & 0x8) != 0);
    }
    let clip = (8 - en_mask.leading_zeros()).min(4);
    (clip, false, false)
}

impl SpvBuilder {
    /// Declare the mesh interface: per-vertex built-ins, `param<n>` arrays, triangle indices
    /// and the Workgroup words of the lowering.
    pub(super) fn init_mesh_io(&mut self, ir: &IrModule) {
        self.require_cap(CAP_MESH_SHADING_EXT);
        self.require_ext("SPV_EXT_mesh_shader");
        let n = self.const_u32(MESH_LOCAL_SIZE);
        let ty_v4f32 = self.vec_type(self.ty_f32, 4);
        self.mesh.ty_v4f32 = ty_v4f32;
        self.mesh.ty_ptr_func_v4f32 = self.ptr_type(SC_FUNCTION, ty_v4f32);
        self.mesh.ty_ptr_wg_v4f32 = self.ptr_type(SC_WORKGROUP, ty_v4f32);
        self.mesh.ty_ptr_out_v4f32 = self.ptr_type(SC_OUTPUT, ty_v4f32);
        self.mesh.ty_ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.ty_f32);
        self.mesh.ty_ptr_out_v3u32 = self.ptr_type(SC_OUTPUT, self.ty_v3u32);
        self.mesh.ty_ptr_out_bool = self.ptr_type(SC_OUTPUT, self.ty_bool);
        self.mesh.ty_ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.ty_u32);

        // gl_MeshPerVertexEXT-like block.
        let (clip, misc_layer, misc_viewport) = pos1_layout(ir);
        self.mesh.clip = clip;
        self.mesh.misc_layer = misc_layer;
        self.mesh.misc_viewport = misc_viewport;
        let ty_block = self.id();
        if clip > 0 {
            self.require_cap(CAP_CLIP_DISTANCE);
            let c_clip = self.const_u32(clip);
            let ty_clip = self.id();
            self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_clip, self.ty_f32, c_clip]));
            self.types_consts.push(inst(OP_TYPE_STRUCT, &[ty_block, ty_v4f32, ty_clip]));
            self.annotations.push(inst(OP_MEMBER_DECORATE, &[ty_block, 1, DEC_BUILTIN, BUILTIN_CLIP_DISTANCE]));
        } else {
            self.types_consts.push(inst(OP_TYPE_STRUCT, &[ty_block, ty_v4f32]));
        }
        self.annotations.push(inst(OP_MEMBER_DECORATE, &[ty_block, 0, DEC_BUILTIN, BUILTIN_POSITION]));
        self.annotations.push(inst(OP_DECORATE, &[ty_block, DEC_BLOCK]));
        let ty_verts = self.id();
        self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_verts, ty_block, n]));
        let ptr = self.ptr_type(SC_OUTPUT, ty_verts);
        let var = self.id();
        self.types_consts.push(inst(OP_VARIABLE, &[ptr, var, SC_OUTPUT]));
        self.interface.push(var);
        self.mesh.var_verts = var;

        // Per-vertex attributes.
        let ty_arr_v4 = self.id();
        self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_arr_v4, ty_v4f32, n]));
        let ptr_arr_v4 = self.ptr_type(SC_OUTPUT, ty_arr_v4);
        for &p in &ir.graphics.params {
            let var = self.id();
            self.types_consts.push(inst(OP_VARIABLE, &[ptr_arr_v4, var, SC_OUTPUT]));
            self.decorate(var, &[DEC_LOCATION, p as u32]);
            self.interface.push(var);
            self.mesh.out_params.insert(p, var);
            if let Some(&Some(hi_loc)) = self.opts.f16_params.get(&p) {
                let hi_var = self.id();
                self.types_consts.push(inst(OP_VARIABLE, &[ptr_arr_v4, hi_var, SC_OUTPUT]));
                self.decorate(hi_var, &[DEC_LOCATION, hi_loc as u32]);
                self.interface.push(hi_var);
                self.mesh.out_params_hi.insert(p, hi_var);
            }
        }

        // Triangle indices.
        let ty_arr_u3 = self.id();
        self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_arr_u3, self.ty_v3u32, n]));
        let ptr_arr_u3 = self.ptr_type(SC_OUTPUT, ty_arr_u3);
        let var = self.id();
        self.types_consts.push(inst(OP_VARIABLE, &[ptr_arr_u3, var, SC_OUTPUT]));
        self.decorate(var, &[DEC_BUILTIN, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT]);
        self.interface.push(var);
        self.mesh.var_prim_idx = var;

        // Per-primitive cull flag (NGG null-primitive bit 31).
        let ty_arr_bool = self.id();
        self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_arr_bool, self.ty_bool, n]));
        let ptr_arr_bool = self.ptr_type(SC_OUTPUT, ty_arr_bool);
        let var = self.id();
        self.types_consts.push(inst(OP_VARIABLE, &[ptr_arr_bool, var, SC_OUTPUT]));
        self.decorate(var, &[DEC_BUILTIN, BUILTIN_CULL_PRIMITIVE_EXT]);
        self.decorate(var, &[DEC_PER_PRIMITIVE_EXT]);
        self.interface.push(var);
        self.mesh.var_prim_cull = var;

        // Per-primitive Layer / ViewportIndex when `pos1` carries the RDNA2 misc vector.
        if misc_layer || misc_viewport {
            let ty_arr_u32 = self.id();
            self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_arr_u32, self.ty_u32, n]));
            let ptr_out_arr_u32 = self.ptr_type(SC_OUTPUT, ty_arr_u32);
            let ptr_wg_arr_u32 = self.ptr_type(SC_WORKGROUP, ty_arr_u32);
            if misc_layer {
                let var = self.id();
                self.types_consts.push(inst(OP_VARIABLE, &[ptr_out_arr_u32, var, SC_OUTPUT]));
                self.decorate(var, &[DEC_BUILTIN, BUILTIN_LAYER]);
                self.decorate(var, &[DEC_PER_PRIMITIVE_EXT]);
                self.interface.push(var);
                self.mesh.var_prim_layer = var;
                let wg = self.id();
                self.types_consts.push(inst(OP_VARIABLE, &[ptr_wg_arr_u32, wg, SC_WORKGROUP]));
                self.interface.push(wg);
                self.mesh.wg_layer = wg;
            }
            if misc_viewport {
                self.require_cap(CAP_MULTI_VIEWPORT);
                let var = self.id();
                self.types_consts.push(inst(OP_VARIABLE, &[ptr_out_arr_u32, var, SC_OUTPUT]));
                self.decorate(var, &[DEC_BUILTIN, BUILTIN_VIEWPORT_INDEX]);
                self.decorate(var, &[DEC_PER_PRIMITIVE_EXT]);
                self.interface.push(var);
                self.mesh.var_prim_viewport = var;
                let wg = self.id();
                self.types_consts.push(inst(OP_VARIABLE, &[ptr_wg_arr_u32, wg, SC_WORKGROUP]));
                self.interface.push(wg);
                self.mesh.wg_viewport = wg;
            }
        }

        // Workgroup words.
        let ptr_wg_u32 = self.ptr_type(SC_WORKGROUP, self.ty_u32);
        self.mesh.ty_ptr_wg_word = ptr_wg_u32;
        let var = self.id();
        self.types_consts.push(inst(OP_VARIABLE, &[ptr_wg_u32, var, SC_WORKGROUP]));
        self.interface.push(var);
        self.mesh.var_alloc = var;
        let c3 = self.const_u32(3);
        let ty_votes = self.id();
        self.types_consts.push(inst(OP_TYPE_ARRAY, &[ty_votes, self.ty_u32, c3]));
        let ptr_votes = self.ptr_type(SC_WORKGROUP, ty_votes);
        let var = self.id();
        self.types_consts.push(inst(OP_VARIABLE, &[ptr_votes, var, SC_WORKGROUP]));
        self.interface.push(var);
        self.mesh.var_votes = var;

        // Direct Mesh Export: no per-vertex staging buffers (see the module docs).
        if crate::direct_mesh_export_enabled()
            && let MeshExportPlan::Direct { alloc_phase } = hamlet_ir::mesh_export_plan(ir)
        {
            let mut d = DirectExport { alloc_phase, ..Default::default() };
            for h in hamlet_ir::alloc_hoists(ir) {
                d.hoisted_allocs.insert(h.alloc_pc);
                d.publish_at.insert(h.barrier_pc, h.prefix);
            }
            d.outputs_set = self.alloc_func_u32();
            d.nv = self.alloc_func_u32();
            d.np = self.alloc_func_u32();
            d.m0 = self.alloc_func_u32();
            self.mesh.direct = Some(d);
            if self.emit_diag {
                // Function shadows of the written position / clip for the diagnostics report.
                let ty = self.mesh.ty_ptr_func_v4f32;
                let shadow = |b: &mut Self| {
                    let v = b.id();
                    b.func_vars.push(inst(OP_VARIABLE, &[ty, v, SC_FUNCTION]));
                    MeshBuf { var: v, is_wg: false }
                };
                self.mesh.buf_pos = shadow(self);
                if clip > 0 {
                    self.mesh.buf_clip = shadow(self);
                }
            }
            self.mesh.buf_prim = self.alloc_func_u32();
            self.mesh.did_vtx = self.alloc_func_u32();
            self.mesh.did_prim = self.alloc_func_u32();
            self.mesh.at_barrier = self.alloc_func_u32();
            self.mesh.phase = self.alloc_func_u32();
            return;
        }

        // Per-vertex export buffers: place in Workgroup LDS (`[vec4; 128]` = 2 KiB each) under
        // `fast_codegen` up to the 32 KiB `maxMeshSharedMemorySize` device limit (also keeping
        // <= 32 KiB per workgroup for 2x mesh CU occupancy on 64 KiB LDS CUs), with automatic
        // Function-variable fallback for any overflow. Each invocation `idx` exclusively writes
        // and reads slot `idx`, so no additional workgroup barriers are required.
        let ptr_wg_arr_v4 = if self.fast_codegen {
            Some(self.ptr_type(SC_WORKGROUP, ty_arr_v4))
        } else {
            None
        };
        let slot_bytes: u32 = MESH_LOCAL_SIZE * 16;
        const MAX_MESH_LDS_BYTES: u32 = 32 * 1024;
        let shader_lds_bytes = if ir.uses_lds {
            (ir.lds_bytes / 4).max(16) * 4
        } else {
            0
        };
        let mut lds_used: u32 = shader_lds_bytes
            + 256
            + if misc_layer { MESH_LOCAL_SIZE * 4 } else { 0 }
            + if misc_viewport { MESH_LOCAL_SIZE * 4 } else { 0 };
        let mut alloc_buf = |b: &mut Self| -> MeshBuf {
            if let Some(p_wg) = ptr_wg_arr_v4
                && lds_used.saturating_add(slot_bytes) <= MAX_MESH_LDS_BYTES
            {
                lds_used += slot_bytes;
                let v = b.id();
                b.types_consts.push(inst(OP_VARIABLE, &[p_wg, v, SC_WORKGROUP]));
                b.interface.push(v);
                return MeshBuf { var: v, is_wg: true };
            }
            let v = b.id();
            b.func_vars.push(inst(OP_VARIABLE, &[b.mesh.ty_ptr_func_v4f32, v, SC_FUNCTION]));
            MeshBuf { var: v, is_wg: false }
        };
        self.mesh.buf_pos = alloc_buf(self);
        if clip > 0 || !self.fast_codegen {
            self.mesh.buf_clip = alloc_buf(self);
        }
        let params: Vec<u8> = ir.graphics.params.iter().copied().collect();
        for p in params {
            let v = alloc_buf(self);
            self.mesh.buf_params.insert(p, v);
            if self.mesh.out_params_hi.contains_key(&p) {
                let hv = alloc_buf(self);
                self.mesh.buf_params_hi.insert(p, hv);
            }
        }
        self.mesh.buf_prim = self.alloc_func_u32();
        self.mesh.did_vtx = self.alloc_func_u32();
        self.mesh.did_prim = self.alloc_func_u32();
        self.mesh.at_barrier = self.alloc_func_u32();
        self.mesh.phase = self.alloc_func_u32();
    }

    fn store_mesh_buf(&mut self, buf: MeshBuf, val: u32) {
        if buf.var == 0 {
            return;
        }
        if buf.is_wg {
            let p = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.mesh.ty_ptr_wg_v4f32, p, buf.var, self.mesh.idx],
            ));
            self.body.push(inst(OP_STORE, &[p, val]));
        } else {
            self.body.push(inst(OP_STORE, &[buf.var, val]));
        }
    }

    fn load_mesh_buf(&mut self, buf: MeshBuf) -> u32 {
        if buf.is_wg {
            let p = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.mesh.ty_ptr_wg_v4f32, p, buf.var, self.mesh.idx],
            ));
            self.op1(OP_LOAD, self.mesh.ty_v4f32, p)
        } else {
            self.op1(OP_LOAD, self.mesh.ty_v4f32, buf.var)
        }
    }

    fn vote_ptr(&mut self, index: u32) -> u32 {
        let p = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_wg_word, p, self.mesh.var_votes, index]));
        p
    }

    fn atomic_store_wg(&mut self, ptr: u32, val: u32) {
        let c_wg = self.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.const_u32(SEM_NONE);
        self.body.push(inst(OP_ATOMIC_STORE, &[ptr, c_wg, c_sem, val]));
    }

    fn atomic_load_wg(&mut self, ptr: u32) -> u32 {
        let c_wg = self.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.const_u32(SEM_NONE);
        let r = self.id();
        self.body.push(inst(OP_ATOMIC_LOAD, &[self.ty_u32, r, ptr, c_wg, c_sem]));
        r
    }

    /// Launch registers and the lowering's own state (see the module docs).
    pub(super) fn seed_mesh_abi(&mut self, wg_vec: u32, lid_vec: u32) {
        let c0 = self.const_u32(0);
        // Bit 0 of `diag_bda` = mesh report requested; the address itself is 8-aligned.
        let raw = self.val_diag_bda;
        let c1_64 = self.const_u64(1);
        let bit = self.op2(OP_BITWISE_AND, self.ty_u64, raw, c1_64);
        let c0_64 = self.const_u64(0);
        self.mesh.diag_on = self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0_64);
        let mask = self.const_u64(!7u64);
        self.val_diag_bda = self.op2(OP_BITWISE_AND, self.ty_u64, raw, mask);
        let idx = self.id();
        self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, idx, lid_vec, 0]));
        self.mesh.idx = idx;
        for j in 0..hamlet_ir::MAX_ABI_USER_SGPRS as u8 {
            let s = MESH_USER_SGPR_BASE + j;
            if self.sgpr_vars.contains_key(&s) {
                let v = self.load_pc_u32(PC_USER_SGPR_MEMBER + j as u32);
                self.write_sgpr(s, v);
            }
        }
        if self.sgpr_vars.contains_key(&3) {
            let c6 = self.const_u32(6);
            let wave_raw = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, idx, c6);
            // Mesh pipelines require full subgroups of 64 over 128 invocations, so `idx >> 6` is
            // identical across all 64 lanes of each wave (0 for wave 0, 1 for wave 1).
            // `BroadcastFirst` proves subgroup uniformity to the backend so `s3`, `var_pc_block`,
            // and all downstream SGPRs / `s_load`s stay scalar instead of becoming divergent VGPRs.
            let wave = self.subgroup_broadcast_first_u32(wave_raw);
            let c24 = self.const_u32(24);
            let s3 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, wave, c24);
            self.write_sgpr(3, s3);
        }
        if let Some(&v5) = self.vgpr_vars.get(&5) {
            let wx = self.id();
            self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, wx, wg_vec, 0]));
            let c7 = self.const_u32(7);
            let base = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, wx, c7);
            let val = self.op2(OP_BITWISE_OR, self.ty_u32, base, idx);
            self.store_var(v5, val);
        }
        let zero4 = {
            let z = self.const_f32(0.0);
            let v = self.id();
            self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.mesh.ty_v4f32, v, z, z, z, z]));
            v
        };
        let bufs: Vec<MeshBuf> = [self.mesh.buf_pos, self.mesh.buf_clip]
            .into_iter()
            .filter(|b| b.var != 0)
            .chain(self.mesh.buf_params.values().copied())
            .chain(self.mesh.buf_params_hi.values().copied())
            .collect();
        for b in bufs {
            self.store_mesh_buf(b, zero4);
        }
        for v in [self.mesh.buf_prim, self.mesh.did_vtx, self.mesh.did_prim, self.mesh.at_barrier, self.mesh.phase] {
            self.store_var(v, c0);
        }
        if let Some(d) = &self.mesh.direct {
            // `nv = np = 0` until the setup ran: the export guards drop every earlier store.
            for v in [d.outputs_set, d.nv, d.np, d.m0] {
                self.store_var(v, c0);
            }
        }
        if self.mesh.misc_layer {
            let p = self.id();
            self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_wg_word, p, self.mesh.wg_layer, idx]));
            self.body.push(inst(OP_STORE, &[p, c0]));
        }
        if self.mesh.misc_viewport {
            let p = self.id();
            self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_wg_word, p, self.mesh.wg_viewport, idx]));
            self.body.push(inst(OP_STORE, &[p, c0]));
        }
        // Invocation 0 zeroes the Workgroup words. A startup barrier (workgroup-uniform: the
        // prologue runs before the state machine) orders the zeroing before any wave's first
        // phase vote; without it wave 1 could add into `votes[0]` before wave 0 clears it.
        let first = self.op2(OP_I_EQUAL, self.ty_bool, idx, c0);
        let lbl_init = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[first, lbl_init, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_init]));
        let alloc = self.mesh.var_alloc;
        self.atomic_store_wg(alloc, c0);
        for k in 0..3 {
            let ck = self.const_u32(k);
            let p = self.vote_ptr(ck);
            self.atomic_store_wg(p, c0);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let c_wg = self.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.const_u32(SEM_ACQUIRE_RELEASE_WORKGROUP);
        self.body.push(inst(OP_CONTROL_BARRIER, &[c_wg, c_wg, c_sem]));
    }

    /// `s_sendmsg` in the mesh stage: `GS_ALLOC_REQ` (9) records `m0`; nothing else is lowered.
    pub(super) fn emit_mesh_sendmsg(&mut self, pc_bytes: u32, inst_ref: &Inst, simm16: u16) -> Result<(), EmitError> {
        if simm16 & 0xF != 9 {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        if self.mesh.direct.as_ref().is_some_and(|d| d.hoisted_allocs.contains(&pc_bytes)) {
            // Direct export already published this word at the barrier before (A2).
            return Ok(());
        }
        let m0 = self.load_var_u32(self.var_m0);
        self.emit_alloc_word_store(m0);
        Ok(())
    }

    /// Store the allocation word `m0` (`prims << 12 | verts`) into the Workgroup word, from guest
    /// lane 0 of the executing wave: the `s_sendmsg GS_ALLOC_REQ` store and the direct-mode
    /// publication of a hoisted alloc (A2) share it. Wave32 narrowing (ticket 07) changes which
    /// lane is guest lane 0 only through `val_lane_id`.
    pub(super) fn emit_alloc_word_store(&mut self, m0: u32) {
        let c0 = self.const_u32(0);
        let lane0 = self.op2(OP_I_EQUAL, self.ty_bool, self.val_lane_id, c0);
        let lbl_do = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[lane0, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let alloc = self.mesh.var_alloc;
        self.atomic_store_wg(alloc, m0);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// Guest `s_barrier` in the mesh stage, direct mode: if a hoisted `GS_ALLOC_REQ` follows
    /// this barrier (A2), evaluate its SALU prefix into fresh SSA values and publish the word
    /// now, so it is visible right after the phase barrier. No guest register is written.
    pub(super) fn emit_hoisted_alloc_publish(&mut self, pc_bytes: u32) -> Result<(), EmitError> {
        let Some(prefix) = self.mesh.direct.as_ref().and_then(|d| d.publish_at.get(&pc_bytes)).cloned() else {
            return Ok(());
        };
        let m0 = self.eval_alloc_prefix(&prefix)?;
        self.emit_alloc_word_store(m0);
        Ok(())
    }

    /// The `m0` value at the end of `prefix` (instructions accepted by
    /// [`hamlet_ir::is_pure_alloc_prefix_op`]), computed as SSA values from the current guest
    /// registers without writing any of them. `SCC` is never read by these ops, so `s_cmp_*`
    /// contributes nothing.
    fn eval_alloc_prefix(&mut self, prefix: &[DecodedInst]) -> Result<u32, EmitError> {
        // Register written by the prefix (its `ScalarDst` code: `s<n>` or `m0`) -> its new value.
        let m0 = ScalarDst::M0.to_code();
        let mut defs: HashMap<u8, u32> = HashMap::new();
        let src = |b: &mut Self, defs: &HashMap<u8, u32>, op: Operand| match op {
            Operand::Sgpr(n) => defs.get(&n).copied().unwrap_or_else(|| b.read_sgpr(n)),
            Operand::M0 => defs.get(&m0).copied().unwrap_or_else(|| b.load_var_u32(b.var_m0)),
            other => b.read_operand_u32(other),
        };
        for d in prefix {
            // `hamlet_ir::alloc_prefix_op` is the one list of hoistable ops; every variant is
            // evaluated here.
            let Some(op) = hamlet_ir::alloc_prefix_op(&d.op) else {
                return Err(unimplemented(d.pc_bytes, &d.op));
            };
            let (sdst, val) = match op {
                AllocPrefixOp::Mov { dst, src: s } => (dst, src(self, &defs, s)),
                AllocPrefixOp::Not { dst, src: s } => {
                    let a = src(self, &defs, s);
                    (dst, self.op1(OP_NOT, self.ty_u32, a))
                }
                AllocPrefixOp::MovK { dst, imm } => (dst, self.const_u32(imm as i32 as u32)),
                AllocPrefixOp::Bin { op, dst, a, b } => {
                    let a = src(self, &defs, a);
                    let b = src(self, &defs, b);
                    let shift = |bld: &mut Self, opc: u16| {
                        let sh = bld.u32_and_const(b, 31);
                        bld.op2(opc, bld.ty_u32, a, sh)
                    };
                    let v = match op {
                        AllocPrefixBinOp::Add => self.op2(OP_I_ADD, self.ty_u32, a, b),
                        AllocPrefixBinOp::Sub => self.op2(OP_I_SUB, self.ty_u32, a, b),
                        AllocPrefixBinOp::And => self.op2(OP_BITWISE_AND, self.ty_u32, a, b),
                        AllocPrefixBinOp::Or => self.op2(OP_BITWISE_OR, self.ty_u32, a, b),
                        AllocPrefixBinOp::Xor => self.op2(OP_BITWISE_XOR, self.ty_u32, a, b),
                        AllocPrefixBinOp::Shl => shift(self, OP_SHIFT_LEFT_LOGICAL),
                        AllocPrefixBinOp::Lshr => shift(self, OP_SHIFT_RIGHT_LOGICAL),
                        AllocPrefixBinOp::Ashr => shift(self, OP_SHIFT_RIGHT_ARITHMETIC),
                        AllocPrefixBinOp::Mul => self.op2(OP_I_MUL, self.ty_u32, a, b),
                    };
                    (dst, v)
                }
                AllocPrefixOp::Cmp => continue,
            };
            if matches!(sdst, ScalarDst::Sgpr(_) | ScalarDst::M0) {
                defs.insert(sdst.to_code(), val);
            }
        }
        Ok(defs.get(&m0).copied().unwrap_or_else(|| self.load_var_u32(self.var_m0)))
    }

    /// `exp` in the mesh stage: buffer the export of an active lane (see the module docs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_mesh_exp(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        target: ExpTarget,
        en: u8,
        vsrc: [u8; 4],
        compr: bool,
    ) -> Result<(), EmitError> {
        match target {
            ExpTarget::Pos(0) | ExpTarget::Pos(1) | ExpTarget::Param(_) | ExpTarget::Prim => {}
            // Point size / layer / viewport (`pos1` misc) and `pos2/3`: never written by the corpus.
            ExpTarget::Pos(_) | ExpTarget::Null => return Ok(()),
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        }
        // `pos1` with `en == 0` writes neither clip distances nor misc layer/viewport; skip it
        // rather than storing into an unallocated `buf_clip`.
        if target == ExpTarget::Pos(1) && self.mesh.clip == 0 && !self.mesh.misc_layer && !self.mesh.misc_viewport {
            return Ok(());
        }
        let active = self.emit_lane_active();
        let lbl_do = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        if self.mesh.direct.is_some() {
            self.emit_direct_mesh_exp(target, en, vsrc, compr);
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
            return Ok(());
        }
        let c1 = self.const_u32(1);
        match target {
            ExpTarget::Prim => {
                let raw = self.read_vgpr(vsrc[0]);
                self.store_var(self.mesh.buf_prim, raw);
                self.store_var(self.mesh.did_prim, c1);
            }
            ExpTarget::Pos(1) if self.mesh.misc_layer || self.mesh.misc_viewport => {
                self.store_misc_words(en, vsrc);
            }
            ExpTarget::Param(n) if !compr && self.opts.f16_params.contains_key(&n) => {
                if (en & 0x3) != 0 || en == 0 {
                    let lo = self.unpack_packed_f16_param_pair(en, vsrc, false);
                    let vec = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[self.mesh.ty_v4f32, vec, lo[0], lo[1], lo[2], lo[3]],
                    ));
                    let buf = self.mesh.buf_params[&n];
                    self.store_mesh_buf(buf, vec);
                }
                if (en & 0xC) != 0
                    && let Some(&hi_buf) = self.mesh.buf_params_hi.get(&n)
                {
                    let hi = self.unpack_packed_f16_param_pair(en, vsrc, true);
                    let vec = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[self.mesh.ty_v4f32, vec, hi[0], hi[1], hi[2], hi[3]],
                    ));
                    self.store_mesh_buf(hi_buf, vec);
                }
            }
            _ => {
                let vec = self.mesh_export_vec4(target, en, vsrc, compr);
                let buf = match target {
                    ExpTarget::Pos(0) => {
                        self.store_var(self.mesh.did_vtx, c1);
                        self.mesh.buf_pos
                    }
                    ExpTarget::Pos(_) => self.mesh.buf_clip,
                    ExpTarget::Param(n) => self.mesh.buf_params[&n],
                    _ => unreachable!(),
                };
                self.store_mesh_buf(buf, vec);
            }
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        Ok(())
    }

    /// The `vec4` of an `exp pos*` / `param*` (not packed-`f16`): `export_components`, with
    /// `pos0` forced to `w = 1.0` when `en & 8` is clear.
    fn mesh_export_vec4(&mut self, target: ExpTarget, en: u8, vsrc: [u8; 4], compr: bool) -> u32 {
        let mut comps = self.export_components(en, vsrc, compr);
        if target == ExpTarget::Pos(0) && en & 0x8 == 0 {
            comps[3] = self.const_f32(1.0);
        }
        let vec = self.id();
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.mesh.ty_v4f32, vec, comps[0], comps[1], comps[2], comps[3]]));
        vec
    }

    /// `exp pos1` carrying the misc vector: this vertex's Workgroup layer / viewport words.
    fn store_misc_words(&mut self, en: u8, vsrc: [u8; 4]) {
        if self.mesh.misc_layer && (en & 0x4) != 0 {
            let raw_z = self.read_vgpr(vsrc[2]);
            let layer = self.u32_and_const(raw_z, 0x7FF);
            let p = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.mesh.ty_ptr_wg_word, p, self.mesh.wg_layer, self.mesh.idx],
            ));
            self.body.push(inst(OP_STORE, &[p, layer]));
        }
        if self.mesh.misc_viewport && (en & 0x8) != 0 {
            let raw_w = self.read_vgpr(vsrc[3]);
            let vp = self.u32_and_const(raw_w, 0xF);
            let p = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[self.mesh.ty_ptr_wg_word, p, self.mesh.wg_viewport, self.mesh.idx],
            ));
            self.body.push(inst(OP_STORE, &[p, vp]));
        }
    }

    /// Direct-mode body of an `exp` (inside the active-lane guard): store straight to the
    /// `MeshEXT` outputs at `idx`, behind `idx < nv` / `idx < np` (see the module docs).
    fn emit_direct_mesh_exp(&mut self, target: ExpTarget, en: u8, vsrc: [u8; 4], compr: bool) {
        let Some((nv_var, np_var)) = self.mesh.direct.as_ref().map(|d| (d.nv, d.np)) else {
            return;
        };
        let c1 = self.const_u32(1);
        let idx = self.mesh.idx;
        match target {
            ExpTarget::Prim => {
                let raw = self.read_vgpr(vsrc[0]);
                self.store_var(self.mesh.buf_prim, raw);
                self.store_var(self.mesh.did_prim, c1);
                let np = self.load_var_u32(np_var);
                let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, np);
                let m = self.begin_if(inb);
                let nv = self.load_var_u32(nv_var);
                let ix = self.clamp_triangle(raw, nv);
                self.store_triangle(ix, raw);
                self.end_if(m);
            }
            ExpTarget::Pos(1) if self.mesh.misc_layer || self.mesh.misc_viewport => {
                self.store_misc_words(en, vsrc);
            }
            _ => {
                if target == ExpTarget::Pos(0) {
                    self.store_var(self.mesh.did_vtx, c1);
                }
                let nv = self.load_var_u32(nv_var);
                let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, nv);
                let m = self.begin_if(inb);
                match target {
                    ExpTarget::Param(n) if !compr && self.opts.f16_params.contains_key(&n) => {
                        if (en & 0x3) != 0 || en == 0 {
                            let lo = self.unpack_packed_f16_param_pair(en, vsrc, false);
                            let vec = self.id();
                            self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.mesh.ty_v4f32, vec, lo[0], lo[1], lo[2], lo[3]]));
                            let out = self.mesh.out_params[&n];
                            self.store_out_v4(out, vec);
                        }
                        if (en & 0xC) != 0
                            && let Some(&hi_out) = self.mesh.out_params_hi.get(&n)
                        {
                            let hi = self.unpack_packed_f16_param_pair(en, vsrc, true);
                            let vec = self.id();
                            self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.mesh.ty_v4f32, vec, hi[0], hi[1], hi[2], hi[3]]));
                            self.store_out_v4(hi_out, vec);
                        }
                    }
                    ExpTarget::Pos(0) => {
                        let vec = self.mesh_export_vec4(target, en, vsrc, compr);
                        let c0 = self.const_u32(0);
                        let p = self.id();
                        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_v4f32, p, self.mesh.var_verts, idx, c0]));
                        self.body.push(inst(OP_STORE, &[p, vec]));
                        self.store_mesh_buf(self.mesh.buf_pos, vec);
                    }
                    ExpTarget::Pos(_) => {
                        // Clip distances: the staged epilogue writes the first `clip` channels.
                        let vec = self.mesh_export_vec4(target, en, vsrc, compr);
                        for k in 0..self.mesh.clip {
                            let f = self.id();
                            self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, vec, k]));
                            self.store_clip(k, f);
                        }
                        self.store_mesh_buf(self.mesh.buf_clip, vec);
                    }
                    ExpTarget::Param(n) => {
                        let vec = self.mesh_export_vec4(target, en, vsrc, compr);
                        let out = self.mesh.out_params[&n];
                        self.store_out_v4(out, vec);
                    }
                    _ => unreachable!("emit_mesh_exp filters the export targets"),
                }
                self.end_if(m);
            }
        }
    }

    /// `out[idx] = val` for a per-vertex `vec4` output array.
    fn store_out_v4(&mut self, out: u32, val: u32) {
        let p = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_v4f32, p, out, self.mesh.idx]));
        self.body.push(inst(OP_STORE, &[p, val]));
    }

    /// `ClipDistance[k]` of vertex `idx` = `val`.
    fn store_clip(&mut self, k: u32, val: u32) {
        let c1 = self.const_u32(1);
        let ck = self.const_u32(k);
        let p = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_f32, p, self.mesh.var_verts, self.mesh.idx, c1, ck]));
        self.body.push(inst(OP_STORE, &[p, val]));
    }

    /// Triangle `idx`: indices `ix` and the cull flag from bit 31 of the raw `exp prim` word.
    fn store_triangle(&mut self, ix: [u32; 3], raw: u32) {
        let idx = self.mesh.idx;
        let tri = self.id();
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.ty_v3u32, tri, ix[0], ix[1], ix[2]]));
        let p = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_v3u32, p, self.mesh.var_prim_idx, idx]));
        self.body.push(inst(OP_STORE, &[p, tri]));
        // NGG null-primitive bit 31 -> `CullPrimitiveEXT`.
        let c0 = self.const_u32(0);
        let c31 = self.const_u32(31);
        let null_bit = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c31);
        let cull = self.op2(OP_I_NOT_EQUAL, self.ty_bool, null_bit, c0);
        let pc = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_bool, pc, self.mesh.var_prim_cull, idx]));
        self.body.push(inst(OP_STORE, &[pc, cull]));
    }

    /// Triangle indices `[8:0] / [18:10] / [28:20]` of `raw`, each clamped to `nv - 1` (0 when
    /// `nv == 0`).
    fn clamp_triangle(&mut self, raw: u32, nv: u32) -> [u32; 3] {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let nvm1 = self.op2(OP_I_SUB, self.ty_u32, nv, c1);
        let any_v = self.op2(OP_U_GREATER_THAN, self.ty_bool, nv, c0);
        let maxi = self.select(self.ty_u32, any_v, nvm1, c0);
        let mut ix = [0u32; 3];
        for (k, shift) in [0u32, 10, 20].into_iter().enumerate() {
            let sh = if shift == 0 {
                raw
            } else {
                let cs = self.const_u32(shift);
                self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, cs)
            };
            let i = self.u32_and_const(sh, 0x1FF);
            ix[k] = self.glsl(self.ty_u32, GLSL_UMIN, &[i, maxi]);
        }
        ix
    }

    /// Sanitized counts of the allocation word `m0`: `(nv, np, counts_ok)`. A field above the
    /// group size is not a count, so the group is empty; no vertices means no triangles.
    fn sanitize_mesh_counts(&mut self, m0: u32) -> (u32, u32, u32) {
        let c128 = self.const_u32(MESH_LOCAL_SIZE);
        let vmask = self.u32_and_const(m0, 0xFFF);
        let c12 = self.const_u32(12);
        let hi = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, m0, c12);
        let pmask = self.u32_and_const(hi, 0xFFF);
        let c0 = self.const_u32(0);
        let v_ok = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, vmask, c128);
        let p_ok = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, pmask, c128);
        let counts_ok = self.op2(OP_LOGICAL_AND, self.ty_bool, v_ok, p_ok);
        let nv = self.select(self.ty_u32, counts_ok, vmask, c0);
        let any_v = self.op2(OP_I_NOT_EQUAL, self.ty_bool, nv, c0);
        let p_use = self.op2(OP_LOGICAL_AND, self.ty_bool, counts_ok, any_v);
        let np = self.select(self.ty_u32, p_use, pmask, c0);
        (nv, np, counts_ok)
    }

    /// Direct mode, phase loop, right after [`Self::emit_phase_vote`]: run
    /// [`Self::emit_direct_mesh_setup`] once, when phase `k + 1` starts or the loop is left
    /// earlier. Every operand is workgroup-uniform. No-op for the staged lowering.
    pub(super) fn emit_direct_mesh_setup_after_vote(&mut self, leave: u32) {
        let Some((k, outputs_set)) = self.mesh.direct.as_ref().map(|d| (d.alloc_phase, d.outputs_set)) else {
            return;
        };
        let c0 = self.const_u32(0);
        let set_raw = self.load_var_u32(outputs_set);
        let set = self.subgroup_broadcast_first_u32(set_raw);
        let not_set = self.op2(OP_I_EQUAL, self.ty_bool, set, c0);
        let phase_raw = self.load_var_u32(self.mesh.phase);
        let phase = self.subgroup_broadcast_first_u32(phase_raw);
        let c_next = self.const_u32(k + 1);
        let at = self.op2(OP_I_EQUAL, self.ty_bool, phase, c_next);
        let go = self.op2(OP_LOGICAL_OR, self.ty_bool, at, leave);
        let cond = self.op2(OP_LOGICAL_AND, self.ty_bool, not_set, go);
        let m = self.begin_if(cond);
        self.emit_direct_mesh_setup();
        self.end_if(m);
    }

    /// The direct plan's `alloc_phase` `k` (`None` = staged lowering).
    pub(super) fn direct_mesh_alloc_phase(&self) -> Option<u32> {
        self.mesh.direct.as_ref().map(|d| d.alloc_phase)
    }

    /// Direct mode: read the allocation word (after a barrier), sanitize it, issue the module's
    /// single `OpSetMeshOutputsEXT`, record the counts, and zero-fill this invocation's slots
    /// below them (see the module docs). Must run in workgroup-uniform control flow, once.
    pub(super) fn emit_direct_mesh_setup(&mut self) {
        let Some((outputs_set, nv_var, np_var, m0_var)) =
            self.mesh.direct.as_ref().map(|d| (d.outputs_set, d.nv, d.np, d.m0))
        else {
            return;
        };
        let alloc = self.mesh.var_alloc;
        let m0_raw = self.atomic_load_wg(alloc);
        let m0 = self.subgroup_broadcast_first_u32(m0_raw);
        let (nv, np, _) = self.sanitize_mesh_counts(m0);
        self.body.push(inst(OP_SET_MESH_OUTPUTS_EXT, &[nv, np]));
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        self.store_var(nv_var, nv);
        self.store_var(np_var, np);
        self.store_var(m0_var, m0);
        self.store_var(outputs_set, c1);

        let idx = self.mesh.idx;
        let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, nv);
        let m = self.begin_if(inb);
        let f0 = self.const_f32(0.0);
        let zero4 = self.id();
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[self.mesh.ty_v4f32, zero4, f0, f0, f0, f0]));
        let p = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_v4f32, p, self.mesh.var_verts, idx, c0]));
        self.body.push(inst(OP_STORE, &[p, zero4]));
        for k in 0..self.mesh.clip {
            self.store_clip(k, f0);
        }
        let outs: Vec<u32> = self.mesh.out_params.values().chain(self.mesh.out_params_hi.values()).copied().collect();
        for out in outs {
            self.store_out_v4(out, zero4);
        }
        self.end_if(m);

        let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, np);
        let m = self.begin_if(inb);
        self.store_triangle([c0; 3], c0);
        for out in [self.mesh.var_prim_layer, self.mesh.var_prim_viewport] {
            if out != 0 {
                let p = self.id();
                self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_u32, p, out, idx]));
                self.body.push(inst(OP_STORE, &[p, c0]));
            }
        }
        self.end_if(m);
    }

    /// After the inner state machine stopped (at a barrier, done, or on the guard): count this
    /// invocation if it is not done, run the phase barrier, and decide uniformly whether to run
    /// another phase. Returns the `bool` "leave the phase loop".
    ///
    /// Phase `p` (0-based): counters are incremented at the end of phase `p` in word `p % 3`,
    /// read after the barrier that starts phase `p + 1`, and word `(p + 2) % 3` is reset by
    /// invocation 0 after that barrier; the barriers order every reset before the next increment
    /// of the same word and after its last read.
    pub(super) fn emit_phase_vote(&mut self, not_done: u32) -> u32 {
        let phase = self.load_var_u32(self.mesh.phase);
        let c3 = self.const_u32(3);
        let slot = self.op2(OP_U_MOD, self.ty_u32, phase, c3);
        let lbl_inc = self.id();
        let lbl_inc_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_inc_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[not_done, lbl_inc, lbl_inc_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_inc]));
        let p = self.vote_ptr(slot);
        let c_wg = self.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.const_u32(SEM_NONE);
        let c1 = self.const_u32(1);
        let old = self.id();
        self.body.push(inst(OP_ATOMIC_I_ADD, &[self.ty_u32, old, p, c_wg, c_sem, c1]));
        self.body.push(inst(OP_BRANCH, &[lbl_inc_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_inc_merge]));

        // The module's only barrier.
        let c_sem_bar = self.const_u32(SEM_ACQUIRE_RELEASE_BARRIER);
        self.body.push(inst(OP_CONTROL_BARRIER, &[c_wg, c_wg, c_sem_bar]));

        let p = self.vote_ptr(slot);
        let pending_raw = self.atomic_load_wg(p);
        let pending = self.subgroup_broadcast_first_u32(pending_raw);
        let c0 = self.const_u32(0);
        let first = self.op2(OP_I_EQUAL, self.ty_bool, self.mesh.idx, c0);
        let lbl_reset = self.id();
        let lbl_reset_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_reset_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[first, lbl_reset, lbl_reset_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_reset]));
        let c2 = self.const_u32(2);
        let p2 = self.op2(OP_I_ADD, self.ty_u32, phase, c2);
        let s2 = self.op2(OP_U_MOD, self.ty_u32, p2, c3);
        let rp = self.vote_ptr(s2);
        self.atomic_store_wg(rp, c0);
        self.body.push(inst(OP_BRANCH, &[lbl_reset_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_reset_merge]));

        let next = self.op2(OP_I_ADD, self.ty_u32, phase, c1);
        self.store_var(self.mesh.phase, next);
        let none = self.op2(OP_I_EQUAL, self.ty_bool, pending, c0);
        let c_max = self.const_u32(MAX_MESH_PHASES);
        let over = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, next, c_max);
        self.op2(OP_LOGICAL_OR, self.ty_bool, none, over)
    }

    /// `diag_bda + off` as a `u32` PhysicalStorageBuffer pointer.
    fn diag_ptr(&mut self, off: u64) -> u32 {
        let c = self.const_u64(off);
        let a = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c);
        self.psb_u32_ptr(a)
    }

    /// Open `if (cond) {`; returns the merge label for [`Self::end_if`].
    fn begin_if(&mut self, cond: u32) -> u32 {
        let lbl_do = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[cond, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        lbl_merge
    }

    fn end_if(&mut self, lbl_merge: u32) {
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// Device-scope atomic `op` of `val` at `diag_bda + off`.
    fn diag_atomic(&mut self, op: u16, off: u64, val: u32) {
        let p = self.diag_ptr(off);
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let r = self.id();
        self.body.push(inst(op, &[self.ty_u32, r, p, c_dev, c_sem, val]));
    }

    /// `if (diag_on && cond) count += 1` at `off`.
    fn diag_count_if(&mut self, cond: u32, off: u64) {
        let on = self.op2(OP_LOGICAL_AND, self.ty_bool, self.mesh.diag_on, cond);
        self.diag_count_if_on(on, off);
    }

    /// Inside a block already gated on `diag_on`: `if (cond) count += 1`.
    fn diag_count_if_on(&mut self, cond: u32, off: u64) {
        let m = self.begin_if(cond);
        let c1 = self.const_u32(1);
        self.diag_atomic(OP_ATOMIC_I_ADD, off, c1);
        self.end_if(m);
    }

    /// Inside a block gated on `diag_on`: if `cond`, claim the record at `off`
    /// (compare-exchange 0 -> 1) and, if this invocation won, store `vals` after the claim word.
    fn diag_claim_if_on(&mut self, cond: u32, off: u64, vals: &[u32]) {
        let m = self.begin_if(cond);
        let p = self.diag_ptr(off);
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let old = self.id();
        self.body.push(inst(OP_ATOMIC_COMPARE_EXCHANGE, &[self.ty_u32, old, p, c_dev, c_sem, c_sem, c1, c0]));
        let won = self.op2(OP_I_EQUAL, self.ty_bool, old, c0);
        let m2 = self.begin_if(won);
        for (k, &v) in vals.iter().enumerate() {
            let c = self.const_u64(off + 4 + 4 * k as u64);
            let a = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c);
            self.store_psb_u32(a, v);
        }
        self.end_if(m2);
        self.end_if(m);
    }

    /// Per-vertex diagnostics (see [`mesh_diag`]): `has` = exported, `inb` = below the count,
    /// `wv` = both.
    fn emit_mesh_vertex_diag(&mut self, has: u32, inb: u32, wv: u32, nv: u32, np: u32) {
        if !self.emit_diag {
            return;
        }
        let nhas = self.op1(OP_LOGICAL_NOT, self.ty_bool, has);
        let miss = self.op2(OP_LOGICAL_AND, self.ty_bool, nhas, inb);
        self.diag_count_if(miss, mesh_diag::VERTS_MISSING);
        {
            let on = self.op2(OP_LOGICAL_AND, self.ty_bool, self.mesh.diag_on, miss);
            let m = self.begin_if(on);
            let sid = self.val_shader_id;
            let idx = self.mesh.idx;
            let lane = self.val_lane_id;
            let sg = if self.var_sg_size != 0 { self.load_var_u32(self.var_sg_size) } else { self.const_u32(0) };
            let pc = self.load_var_u32(self.var_pc_block);
            let ph = self.load_var_u32(self.mesh.phase);
            let it = if self.var_iter_guard != 0 { self.load_var_u32(self.var_iter_guard) } else { self.const_u32(0) };
            let exec = self.load_exec_u64();
            let lo = self.u64_lo(exec);
            let hi = self.u64_hi(exec);
            let c16 = self.const_u32(16);
            let nph = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, np, c16);
            let counts = self.op2(OP_BITWISE_OR, self.ty_u32, nv, nph);
            let mut lds = [0u32; 3];
            for (k, l) in lds.iter_mut().enumerate() {
                *l = if self.var_lds != 0 {
                    let ck = self.const_u32(k as u32);
                    let p = self.id();
                    self.body.push(inst(OP_ACCESS_CHAIN, &[self.ty_ptr_wg_u32, p, self.var_lds, ck]));
                    self.op1(OP_LOAD, self.ty_u32, p)
                } else {
                    self.const_u32(0xDEAD)
                };
            }
            let sg21 = if self.sgpr_vars.contains_key(&21) { self.read_sgpr(21) } else { self.const_u32(0xDEAD) };
            let sg25 = if self.sgpr_vars.contains_key(&25) { self.read_sgpr(25) } else { self.const_u32(0xDEAD) };
            let t = self.op2(OP_I_EQUAL, self.ty_bool, idx, idx);
            self.diag_claim_if_on(t, mesh_diag::FIRST_MISSING, &[sid, idx, lane, sg, pc, ph, it, lo, hi, counts, lds[0], lds[1], lds[2], sg21, sg25]);
            self.end_if(m);
        }
        let on = self.op2(OP_LOGICAL_AND, self.ty_bool, self.mesh.diag_on, wv);
        let m = self.begin_if(on);
        let c1 = self.const_u32(1);
        self.diag_atomic(OP_ATOMIC_I_ADD, mesh_diag::VERTS_WRITTEN, c1);
        let pos = self.load_mesh_buf(self.mesh.buf_pos);
        let mut c = [0u32; 4];
        for (k, ck) in c.iter_mut().enumerate() {
            let f = self.id();
            self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, pos, k as u32]));
            *ck = f;
        }
        let f0 = self.const_f32(0.0);
        let mut bad = 0u32;
        let mut nz = 0u32;
        for (k, &f) in c.iter().enumerate() {
            let n = self.op1(OP_IS_NAN, self.ty_bool, f);
            let i = self.op1(OP_IS_INF, self.ty_bool, f);
            let b = self.op2(OP_LOGICAL_OR, self.ty_bool, n, i);
            let z = self.op2(OP_F_UNORD_NOT_EQUAL, self.ty_bool, f, f0);
            if k == 0 {
                bad = b;
                nz = z;
            } else {
                bad = self.op2(OP_LOGICAL_OR, self.ty_bool, bad, b);
                nz = self.op2(OP_LOGICAL_OR, self.ty_bool, nz, z);
            }
        }
        self.diag_count_if_on(bad, mesh_diag::VERTS_NAN);
        let w = c[3];
        let wle0 = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, w, f0);
        self.diag_count_if_on(wle0, mesh_diag::VERTS_W_LE0);
        let ax = self.glsl(self.ty_f32, GLSL_FABS, &[c[0]]);
        let ay = self.glsl(self.ty_f32, GLSL_FABS, &[c[1]]);
        let in_x = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, ax, w);
        let in_y = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, ay, w);
        let z_lo = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, c[2], f0);
        let z_hi = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, c[2], w);
        let wpos = self.op2(OP_F_ORD_GREATER_THAN, self.ty_bool, w, f0);
        let a = self.op2(OP_LOGICAL_AND, self.ty_bool, in_x, in_y);
        let b = self.op2(OP_LOGICAL_AND, self.ty_bool, z_lo, z_hi);
        let ab = self.op2(OP_LOGICAL_AND, self.ty_bool, a, b);
        let inclip = self.op2(OP_LOGICAL_AND, self.ty_bool, ab, wpos);
        self.diag_count_if_on(inclip, mesh_diag::VERTS_IN_CLIP);
        if self.mesh.clip > 0 {
            let clip = self.load_mesh_buf(self.mesh.buf_clip);
            let mut neg = 0u32;
            for k in 0..self.mesh.clip {
                let f = self.id();
                self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, clip, k]));
                let l = self.op2(OP_F_ORD_LESS_THAN, self.ty_bool, f, f0);
                neg = if k == 0 { l } else { self.op2(OP_LOGICAL_OR, self.ty_bool, neg, l) };
            }
            self.diag_count_if_on(neg, mesh_diag::VERTS_CLIP_NEG);
        }
        let bits: Vec<u32> = c.iter().map(|&f| self.bitcast_u32(f)).collect();
        let c16 = self.const_u32(16);
        let nph = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, np, c16);
        let counts = self.op2(OP_BITWISE_OR, self.ty_u32, nv, nph);
        let sid = self.val_shader_id;
        let wg = self.val_wg_x;
        self.diag_claim_if_on(nz, mesh_diag::FIRST_VTX, &[sid, bits[0], bits[1], bits[2], bits[3], counts, wg]);
        self.diag_claim_if_on(inclip, mesh_diag::FIRST_IN_CLIP, &[sid, bits[0], bits[1], bits[2], bits[3]]);
        let idx = self.mesh.idx;
        self.diag_claim_if_on(bad, mesh_diag::FIRST_NAN, &[sid, bits[0], bits[1], bits[2], bits[3], counts, wg, idx]);
        self.end_if(m);
    }

    /// The uniform epilogue: `OpSetMeshOutputsEXT`, then this invocation's vertex and triangle
    /// (staged), or the misc layer / viewport resolution and diagnostics (direct).
    pub(super) fn emit_mesh_epilogue(&mut self) {
        if self.mesh.direct.is_some() {
            self.emit_direct_mesh_epilogue();
            return;
        }
        let alloc = self.mesh.var_alloc;
        let m0_raw = self.atomic_load_wg(alloc);
        let m0 = self.subgroup_broadcast_first_u32(m0_raw);
        let (nv, np, counts_ok) = self.sanitize_mesh_counts(m0);
        self.body.push(inst(OP_SET_MESH_OUTPUTS_EXT, &[nv, np]));
        let c0 = self.const_u32(0);
        let idx = self.mesh.idx;
        self.emit_mesh_group_diag(m0, counts_ok, nv, np);

        // Vertex.
        let did = self.load_var_u32(self.mesh.did_vtx);
        let has = self.op2(OP_I_NOT_EQUAL, self.ty_bool, did, c0);
        let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, nv);
        let wv = self.op2(OP_LOGICAL_AND, self.ty_bool, has, inb);
        self.emit_mesh_vertex_diag(has, inb, wv, nv, np);
        let lbl_v = self.id();
        let lbl_vm = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_vm, 0]));
        // Every vertex below the count is written: one that was never exported gets the
        // zero-initialized buffers (position `(0, 0, 0, 0)`).
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[inb, lbl_v, lbl_vm]));
        self.body.push(inst(OP_LABEL, &[lbl_v]));
        let pos = self.load_mesh_buf(self.mesh.buf_pos);
        let p = self.id();
        self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_v4f32, p, self.mesh.var_verts, idx, c0]));
        self.body.push(inst(OP_STORE, &[p, pos]));
        if self.mesh.clip > 0 {
            let clip = self.load_mesh_buf(self.mesh.buf_clip);
            for k in 0..self.mesh.clip {
                let f = self.id();
                self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, clip, k]));
                self.store_clip(k, f);
            }
        }
        let params: Vec<(u32, MeshBuf)> = self
            .mesh
            .out_params
            .iter()
            .map(|(n, &v)| (v, self.mesh.buf_params[n]))
            .chain(self.mesh.out_params_hi.iter().map(|(n, &v)| (v, self.mesh.buf_params_hi[n])))
            .collect();
        for (out, buf) in params {
            let v = self.load_mesh_buf(buf);
            self.store_out_v4(out, v);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_vm]));
        self.body.push(inst(OP_LABEL, &[lbl_vm]));

        // Triangle.
        let did = self.load_var_u32(self.mesh.did_prim);
        let has = self.op2(OP_I_NOT_EQUAL, self.ty_bool, did, c0);
        let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, np);
        let wp = self.op2(OP_LOGICAL_AND, self.ty_bool, has, inb);
        let lbl_p = self.id();
        let lbl_pm = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_pm, 0]));
        // Every triangle below the count is written: one that was never exported gets the
        // zero-initialized word (`(0, 0, 0)`, degenerate).
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[inb, lbl_p, lbl_pm]));
        self.body.push(inst(OP_LABEL, &[lbl_p]));
        let raw = self.load_var_u32(self.mesh.buf_prim);
        let ix = self.clamp_triangle(raw, nv);
        self.store_triangle(ix, raw);
        self.emit_misc_prim_resolve(ix[0]);
        self.emit_mesh_triangle_diag(wp, ix, raw);
        self.body.push(inst(OP_BRANCH, &[lbl_pm]));
        self.body.push(inst(OP_LABEL, &[lbl_pm]));
        self.emit_mesh_prims_missing_diag(np);
    }

    /// Direct-mode epilogue (after the last phase barrier): the outputs are already written, so
    /// only the per-primitive misc layer / viewport (from other vertices' Workgroup words) and
    /// the diagnostics remain, both from Function copies of what this invocation wrote.
    fn emit_direct_mesh_epilogue(&mut self) {
        let Some((nv_var, np_var, m0_var)) = self.mesh.direct.as_ref().map(|d| (d.nv, d.np, d.m0)) else {
            return;
        };
        let c0 = self.const_u32(0);
        let idx = self.mesh.idx;
        let nv = self.load_var_u32(nv_var);
        let np = self.load_var_u32(np_var);
        if self.emit_diag {
            let m0 = self.load_var_u32(m0_var);
            let (_, _, counts_ok) = self.sanitize_mesh_counts(m0);
            self.emit_mesh_group_diag(m0, counts_ok, nv, np);
            let did = self.load_var_u32(self.mesh.did_vtx);
            let has = self.op2(OP_I_NOT_EQUAL, self.ty_bool, did, c0);
            let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, nv);
            let wv = self.op2(OP_LOGICAL_AND, self.ty_bool, has, inb);
            self.emit_mesh_vertex_diag(has, inb, wv, nv, np);
        }
        if self.mesh.misc_layer || self.mesh.misc_viewport || self.emit_diag {
            let did = self.load_var_u32(self.mesh.did_prim);
            let has = self.op2(OP_I_NOT_EQUAL, self.ty_bool, did, c0);
            let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, idx, np);
            let wp = self.op2(OP_LOGICAL_AND, self.ty_bool, has, inb);
            let m = self.begin_if(inb);
            // The same indices the export stored (0 when the triangle was not exported).
            let raw = self.load_var_u32(self.mesh.buf_prim);
            let ix = self.clamp_triangle(raw, nv);
            self.emit_misc_prim_resolve(ix[0]);
            self.emit_mesh_triangle_diag(wp, ix, raw);
            self.end_if(m);
        }
        self.emit_mesh_prims_missing_diag(np);
    }

    /// Diagnostics (m6 p3f) per group, from invocation 0: bad counts (with `m0`), then the
    /// group / count sums.
    fn emit_mesh_group_diag(&mut self, m0: u32, counts_ok: u32, nv: u32, np: u32) {
        if !self.emit_diag {
            return;
        }
        let c0 = self.const_u32(0);
        let idx = self.mesh.idx;
        {
            let first = self.op2(OP_I_EQUAL, self.ty_bool, idx, c0);
            let bad = self.op1(OP_LOGICAL_NOT, self.ty_bool, counts_ok);
            let on = self.op2(OP_LOGICAL_AND, self.ty_bool, self.mesh.diag_on, first);
            let on = self.op2(OP_LOGICAL_AND, self.ty_bool, on, bad);
            let m = self.begin_if(on);
            let c1 = self.const_u32(1);
            self.diag_atomic(OP_ATOMIC_I_ADD, mesh_diag::GROUPS_BAD_COUNTS, c1);
            let sid = self.val_shader_id;
            for (off, v) in [(mesh_diag::BAD_COUNTS_WORK, sid), (mesh_diag::BAD_COUNTS_M0, m0)] {
                let c = self.const_u64(off);
                let a = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c);
                self.store_psb_u32(a, v);
            }
            self.end_if(m);
        }
        let first = self.op2(OP_I_EQUAL, self.ty_bool, idx, c0);
        let on = self.op2(OP_LOGICAL_AND, self.ty_bool, self.mesh.diag_on, first);
        let m = self.begin_if(on);
        let c1 = self.const_u32(1);
        self.diag_atomic(OP_ATOMIC_I_ADD, mesh_diag::GROUPS, c1);
        self.diag_atomic(OP_ATOMIC_I_ADD, mesh_diag::SUM_VERTS, nv);
        self.diag_atomic(OP_ATOMIC_I_ADD, mesh_diag::SUM_PRIMS, np);
        self.diag_atomic(OP_ATOMIC_U_MAX, mesh_diag::MAX_PRIMS, np);
        self.diag_atomic(OP_ATOMIC_U_MAX, mesh_diag::MAX_VERTS, nv);
        let none = self.op2(OP_I_EQUAL, self.ty_bool, np, c0);
        let no = self.select(self.ty_u32, none, c1, c0);
        self.diag_atomic(OP_ATOMIC_I_ADD, mesh_diag::GROUPS_NO_PRIMS, no);
        self.end_if(m);
    }

    /// Per-primitive `Layer` / `ViewportIndex` of triangle `idx` from the Workgroup words of
    /// its first vertex `ix0` (needs a barrier after every vertex's `exp pos1`).
    fn emit_misc_prim_resolve(&mut self, ix0: u32) {
        let idx = self.mesh.idx;
        for (on, wg, out) in [
            (self.mesh.misc_layer, self.mesh.wg_layer, self.mesh.var_prim_layer),
            (self.mesh.misc_viewport, self.mesh.wg_viewport, self.mesh.var_prim_viewport),
        ] {
            if !on {
                continue;
            }
            let src = self.id();
            self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_wg_word, src, wg, ix0]));
            let val = self.op1(OP_LOAD, self.ty_u32, src);
            let dst = self.id();
            self.body.push(inst(OP_ACCESS_CHAIN, &[self.mesh.ty_ptr_out_u32, dst, out, idx]));
            self.body.push(inst(OP_STORE, &[dst, val]));
        }
    }

    /// Triangle diagnostics (exported triangles only, `wp`): degenerate count and the first
    /// triangle record.
    fn emit_mesh_triangle_diag(&mut self, wp: u32, ix: [u32; 3], raw: u32) {
        if !self.emit_diag {
            return;
        }
        let c0 = self.const_u32(0);
        let on = self.op2(OP_LOGICAL_AND, self.ty_bool, self.mesh.diag_on, wp);
        let m = self.begin_if(on);
        let e01 = self.op2(OP_I_EQUAL, self.ty_bool, ix[0], ix[1]);
        let e12 = self.op2(OP_I_EQUAL, self.ty_bool, ix[1], ix[2]);
        let e02 = self.op2(OP_I_EQUAL, self.ty_bool, ix[0], ix[2]);
        let a = self.op2(OP_LOGICAL_OR, self.ty_bool, e01, e12);
        let degen = self.op2(OP_LOGICAL_OR, self.ty_bool, a, e02);
        self.diag_count_if_on(degen, mesh_diag::PRIMS_DEGENERATE);
        let c10 = self.const_u32(10);
        let c20 = self.const_u32(20);
        let i1 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, ix[1], c10);
        let i2 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, ix[2], c20);
        let pk = self.op2(OP_BITWISE_OR, self.ty_u32, ix[0], i1);
        let pk = self.op2(OP_BITWISE_OR, self.ty_u32, pk, i2);
        let any = self.op2(OP_I_EQUAL, self.ty_bool, c0, c0);
        let sid = self.val_shader_id;
        self.diag_claim_if_on(any, mesh_diag::FIRST_PRIM, &[sid, raw, pk]);
        self.end_if(m);
    }

    /// Triangle slots below the count that the program never exported.
    fn emit_mesh_prims_missing_diag(&mut self, np: u32) {
        if !self.emit_diag {
            return;
        }
        let c0 = self.const_u32(0);
        let did = self.load_var_u32(self.mesh.did_prim);
        let none = self.op2(OP_I_EQUAL, self.ty_bool, did, c0);
        let inb = self.op2(OP_U_LESS_THAN, self.ty_bool, self.mesh.idx, np);
        let miss = self.op2(OP_LOGICAL_AND, self.ty_bool, none, inb);
        self.diag_count_if(miss, mesh_diag::PRIMS_MISSING);
    }
}
