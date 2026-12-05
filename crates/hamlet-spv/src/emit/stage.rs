//! Graphics-stage plumbing: Vertex / Fragment interface variables, hardware ABI seeding,
//! `VINTRP` and `EXP` lowering, and the single-lane rewrite of cross-lane mask builders.
//!
//! Graphics model: one RDNA 2 lane per SPIR-V invocation (lane 0, EXEC = 1).
//! - `v_interp_p1_f32` loads the interpolated `Input Location(attr)` component and
//!   `v_interp_p2_f32` is the identity (the barycentric multiply-add is done by the host
//!   rasterizer); `v_interp_mov_f32 p0` reads the same location, declared `Flat` when the
//!   attribute is only ever read that way.
//! - `exp pos0` writes `BuiltIn Position`, `exp param<n>` writes `Output Location(n)`,
//!   `exp mrt<n>` writes `Output Location(n)`, `exp mrtz` writes `BuiltIn FragDepth`.
//!   `compr` exports unpack two `f16` pairs. A fragment export with the valid-mask flag
//!   terminates the invocation when its lane is disabled in EXEC (pixel kill).

use super::*;
use hamlet_ir::PsInput;
use hamlet_rdna::{DppCtrl, DppOp, ExpTarget, InterpOp};

/// Interface variables of a graphics stage (ids are `0` until declared).
#[derive(Default)]
pub(super) struct GfxState {
    ty_i32: u32,
    ty_v4f32: u32,
    var_vertex_index: u32,
    var_instance_index: u32,
    /// `BuiltIn BaseInstance`, declared only when the program reads the instance id it is
    /// launched with (`IrModule::reads_instance_id`).
    var_base_instance: u32,
    var_position: u32,
    var_frag_coord: u32,
    var_front_facing: u32,
    var_frag_depth: u32,
    /// `BuiltIn SampleMask` (`Output Array(u32, 1)`), declared only when `exp mrtz` writes Z
    /// (`en & 4 != 0`) and `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` is set (m6 p3m14b C5).
    var_sample_mask: u32,
    /// Fragment inputs by attribute number (`Location(attr)`).
    in_attrs: BTreeMap<u8, u32>,
    /// Fragment inputs for channels `2..=3` of packed-`f16` attributes (`Vop3Interp`, m6 p3m16).
    in_attrs_hi: BTreeMap<u8, u32>,
    /// Vertex outputs by `param` number (`Location(param)`).
    out_params: BTreeMap<u8, u32>,
    /// Vertex outputs for channels `2..=3` of packed-`f16` parameters (`m6 p3m16`).
    out_params_hi: BTreeMap<u8, u32>,
    /// Fragment colour outputs by `mrt` number.
    out_mrts: BTreeMap<u8, u32>,
}

impl SpvBuilder {
    pub(super) fn decorate(&mut self, target: u32, decoration: &[u32]) {
        let mut ops = vec![target];
        ops.extend_from_slice(decoration);
        self.annotations.push(inst(OP_DECORATE, &ops));
    }

    /// Declare an interface variable of `ty` in `storage_class` and add it to the entry
    /// point interface.
    fn interface_var(&mut self, storage_class: u32, ty: u32, decoration: &[u32]) -> u32 {
        let ptr = self.ptr_type(storage_class, ty);
        let var = self.id();
        self.types_consts
            .push(inst(OP_VARIABLE, &[ptr, var, storage_class]));
        self.decorate(var, decoration);
        self.interface.push(var);
        var
    }

    /// Declare the stage interface gathered by the IR (`GraphicsIo`).
    pub(super) fn init_graphics_io(&mut self, ir: &IrModule) {
        let ty_v4f32 = self.vec_type(self.ty_f32, 4);
        self.gfx.ty_v4f32 = ty_v4f32;
        match self.stage {
            ShaderStage::Vertex => {
                let ty_i32 = self.id();
                self.types_consts.push(inst(OP_TYPE_INT, &[ty_i32, 32, 1]));
                self.gfx.ty_i32 = ty_i32;
                self.gfx.var_vertex_index =
                    self.interface_var(SC_INPUT, ty_i32, &[DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
                self.gfx.var_instance_index =
                    self.interface_var(SC_INPUT, ty_i32, &[DEC_BUILTIN, BUILTIN_INSTANCE_INDEX]);
                // Programs that never read the instance id keep their module unchanged.
                if ir.reads_instance_id {
                    self.require_cap(CAP_DRAW_PARAMETERS);
                    self.gfx.var_base_instance =
                        self.interface_var(SC_INPUT, ty_i32, &[DEC_BUILTIN, BUILTIN_BASE_INSTANCE]);
                }
                self.gfx.var_position =
                    self.interface_var(SC_OUTPUT, ty_v4f32, &[DEC_BUILTIN, BUILTIN_POSITION]);
                for &n in &ir.graphics.params {
                    let var = self.interface_var(SC_OUTPUT, ty_v4f32, &[DEC_LOCATION, n as u32]);
                    self.gfx.out_params.insert(n, var);
                    if let Some(&Some(hi_loc)) = self.opts.f16_params.get(&n) {
                        let hi_var =
                            self.interface_var(SC_OUTPUT, ty_v4f32, &[DEC_LOCATION, hi_loc as u32]);
                        self.gfx.out_params_hi.insert(n, hi_var);
                    }
                }
            }
            ShaderStage::Pixel => {
                let mut occupied: BTreeSet<u8> = ir.graphics.ps_attrs.keys().copied().collect();
                occupied.extend(self.opts.f16_params.values().flatten().copied());
                for (&attr, usage) in &ir.graphics.ps_attrs {
                    let var = self.interface_var(SC_INPUT, ty_v4f32, &[DEC_LOCATION, attr as u32]);
                    if usage.is_flat() {
                        self.decorate(var, &[DEC_FLAT]);
                    }
                    self.gfx.in_attrs.insert(attr, var);
                    if usage.f16_hi {
                        let hi_loc = self
                            .opts
                            .f16_params
                            .get(&attr)
                            .copied()
                            .flatten()
                            .or_else(|| hamlet_ir::pick_f16_hi_location(attr, &mut occupied));
                        if let Some(hi_loc) = hi_loc {
                            let hi_var = self.interface_var(
                                SC_INPUT,
                                ty_v4f32,
                                &[DEC_LOCATION, hi_loc as u32],
                            );
                            if usage.is_flat() {
                                self.decorate(hi_var, &[DEC_FLAT]);
                            }
                            self.gfx.in_attrs_hi.insert(attr, hi_var);
                        }
                    }
                }
                for &n in &ir.graphics.mrts {
                    let var = self.interface_var(SC_OUTPUT, ty_v4f32, &[DEC_LOCATION, n as u32]);
                    self.gfx.out_mrts.insert(n, var);
                }
                if ir.graphics.mrtz_depth {
                    self.gfx.var_frag_depth = self.interface_var(
                        SC_OUTPUT,
                        self.ty_f32,
                        &[DEC_BUILTIN, BUILTIN_FRAG_DEPTH],
                    );
                }
                if ir.graphics.mrtz_mask && self.opts.abi.is_some_and(|a| a.ps_mask_export) {
                    let c1 = self.const_u32(1);
                    let ty_arr = self.id();
                    self.types_consts
                        .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c1]));
                    self.gfx.var_sample_mask = self.interface_var(
                        SC_OUTPUT,
                        ty_arr,
                        &[DEC_BUILTIN, BUILTIN_SAMPLE_MASK],
                    );
                }
                let layout = self
                    .opts
                    .abi
                    .map(|a| a.ps_input_layout())
                    .unwrap_or_default();
                let wants = |inputs: &[PsInput]| layout.iter().any(|(i, _)| inputs.contains(i));
                if wants(&[
                    PsInput::PosX,
                    PsInput::PosY,
                    PsInput::PosZ,
                    PsInput::PosW,
                    PsInput::PosFixedPt,
                ]) {
                    self.gfx.var_frag_coord =
                        self.interface_var(SC_INPUT, ty_v4f32, &[DEC_BUILTIN, BUILTIN_FRAG_COORD]);
                }
                if wants(&[PsInput::FrontFace]) {
                    self.gfx.var_front_facing = self.interface_var(
                        SC_INPUT,
                        self.ty_bool,
                        &[DEC_BUILTIN, BUILTIN_FRONT_FACING],
                    );
                }
            }
            ShaderStage::Compute | ShaderStage::Mesh => {}
        }
    }

    /// `BuiltIn FragCoord`, declared on first use (pixel stage only).
    pub(super) fn frag_coord_var(&mut self) -> u32 {
        if self.gfx.var_frag_coord == 0 {
            let ty_v4f32 = self.gfx.ty_v4f32;
            self.gfx.var_frag_coord =
                self.interface_var(SC_INPUT, ty_v4f32, &[DEC_BUILTIN, BUILTIN_FRAG_COORD]);
        }
        self.gfx.var_frag_coord
    }

    fn seed_vgpr(&mut self, v: u8, val: u32) {
        if let Some(&var) = self.vgpr_vars.get(&v) {
            self.store_var(var, val);
        }
    }

    /// Seed the registers a graphics wave is launched with: user SGPRs from the push
    /// constants, `v0` = vertex index and `v1` / `v3` = instance id (vertex), and the
    /// `SPI_PS_INPUT_ENA` system values (pixel). Barycentric inputs stay zero: the host
    /// rasterizer interpolates attributes, so `v_interp_*` never consumes them.
    pub(super) fn seed_graphics_abi(&mut self, abi: &ShaderAbi) {
        let user = (abi.user_sgpr_count as usize).min(hamlet_ir::MAX_ABI_USER_SGPRS) as u8;
        let base = abi.user_sgpr_base;
        for j in 0..user {
            let s = base.saturating_add(j);
            if self.sgpr_vars.contains_key(&s) {
                let v = self.load_pc_u32(PC_USER_SGPR_MEMBER + j as u32);
                self.write_sgpr(s, v);
            }
        }
        match abi.stage {
            ShaderStage::Vertex => {
                let ty_i32 = self.gfx.ty_i32;
                if self.vgpr_vars.contains_key(&0) {
                    let vi = self.op1(OP_LOAD, ty_i32, self.gfx.var_vertex_index);
                    let u = self.bitcast_u32(vi);
                    self.seed_vgpr(0, u);
                }
                if self.vgpr_vars.contains_key(&1) || self.vgpr_vars.contains_key(&3) {
                    // The hardware instance id counts from 0 for every draw (as D3D's
                    // `SV_InstanceID`); Vulkan's `InstanceIndex` starts at `firstInstance`.
                    let mut ii = self.op1(OP_LOAD, ty_i32, self.gfx.var_instance_index);
                    if self.gfx.var_base_instance != 0 {
                        let base = self.op1(OP_LOAD, ty_i32, self.gfx.var_base_instance);
                        ii = self.op2(OP_I_SUB, ty_i32, ii, base);
                    }
                    let u = self.bitcast_u32(ii);
                    self.seed_vgpr(1, u);
                    self.seed_vgpr(3, u);
                }
                let zero_vars: Vec<u32> = self
                    .opts
                    .f16_params
                    .keys()
                    .filter_map(|n| self.gfx.out_params.get(n).copied())
                    .chain(self.gfx.out_params_hi.values().copied())
                    .collect();
                if !zero_vars.is_empty() {
                    let z = self.const_f32(0.0);
                    let zero4 = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[self.gfx.ty_v4f32, zero4, z, z, z, z],
                    ));
                    for var in zero_vars {
                        self.body.push(inst(OP_STORE, &[var, zero4]));
                    }
                }
            }
            ShaderStage::Pixel => {
                let layout = abi.ps_input_layout();
                let frag_coord = if self.gfx.var_frag_coord != 0 {
                    self.op1(OP_LOAD, self.gfx.ty_v4f32, self.gfx.var_frag_coord)
                } else {
                    0
                };
                let comp = |b: &mut Self, k: u32| {
                    let r = b.id();
                    b.body
                        .push(inst(OP_COMPOSITE_EXTRACT, &[b.ty_f32, r, frag_coord, k]));
                    r
                };
                for (input, vgpr) in layout {
                    let val = match input {
                        PsInput::PosX => {
                            let f = comp(self, 0);
                            self.bitcast_u32(f)
                        }
                        PsInput::PosY => {
                            let f = comp(self, 1);
                            self.bitcast_u32(f)
                        }
                        PsInput::PosZ => {
                            let f = comp(self, 2);
                            self.bitcast_u32(f)
                        }
                        PsInput::PosW => {
                            // The hardware supplies W; FragCoord.w is 1 / W.
                            let f = comp(self, 3);
                            let c1 = self.const_f32(1.0);
                            let w = self.op2(OP_F_DIV, self.ty_f32, c1, f);
                            self.bitcast_u32(w)
                        }
                        PsInput::PosFixedPt => {
                            let x = comp(self, 0);
                            let y = comp(self, 1);
                            let xi = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, x);
                            let yi = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, y);
                            let c16 = self.const_u32(16);
                            let yh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, yi, c16);
                            let xl = self.u32_and_const(xi, 0xFFFF);
                            self.op2(OP_BITWISE_OR, self.ty_u32, yh, xl)
                        }
                        PsInput::FrontFace => {
                            let ff = self.op1(OP_LOAD, self.ty_bool, self.gfx.var_front_facing);
                            let all = self.const_u32(u32::MAX);
                            let c0 = self.const_u32(0);
                            self.select(self.ty_u32, ff, all, c0)
                        }
                        PsInput::SampleCoverage => self.const_u32(1),
                        _ => continue,
                    };
                    self.seed_vgpr(vgpr, val);
                }
            }
            ShaderStage::Compute | ShaderStage::Mesh => {}
        }
    }

    /// `v_interp_p1_f32` / `v_interp_p2_f32` / `v_interp_mov_f32`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_vintrp(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: InterpOp,
        vdst: u8,
        vsrc: u8,
        attr: u8,
        attrchan: u8,
    ) -> Result<(), EmitError> {
        let Some(&var) = self.gfx.in_attrs.get(&attr) else {
            // VINTRP outside a pixel shader.
            return Err(unimplemented(pc_bytes, inst_ref));
        };
        match op {
            // The host rasterizer already applied both barycentric terms in P1.
            InterpOp::P2F32 => {}
            InterpOp::P1F32 | InterpOp::MovF32 => {
                let bits = if op == InterpOp::MovF32 && vsrc != 2 {
                    // p10 / p20 (vertex deltas) are not observable through an interpolated
                    // or flat input.
                    self.const_u32(0)
                } else {
                    let vec = self.op1(OP_LOAD, self.gfx.ty_v4f32, var);
                    let f = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_f32, f, vec, (attrchan & 3) as u32],
                    ));
                    self.bitcast_u32(f)
                };
                self.write_vgpr_masked(vdst, bits);
            }
        }
        Ok(())
    }

    /// `v_interp_p1ll_f16` / `v_interp_p1lv_f16` / `v_interp_p2_f16`. The host rasterizer
    /// interpolates the unpacked `f32` attribute lanes (`attrchan 0..1` in `Location(attr)` and
    /// `attrchan 2..3` in `in_attrs_hi[attr]`), so `p1*` loads the exact interpolated `f32` lane
    /// and `p2` rounds its `src2` (the `p1` result) to `f16` into the selected half of `vdst`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_vop3_interp(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        op: hamlet_rdna::Vop3InterpOp,
        vdst: u8,
        attr: u8,
        attrchan: u8,
        high: bool,
        src2: Operand,
        clamp: bool,
        op_sel: u8,
    ) -> Result<(), EmitError> {
        use hamlet_rdna::Vop3InterpOp;
        let var = if attrchan >= 2 {
            let Some(&v) = self.gfx.in_attrs_hi.get(&attr) else {
                return Err(unimplemented(pc_bytes, inst_ref));
            };
            v
        } else {
            let Some(&v) = self.gfx.in_attrs.get(&attr) else {
                return Err(unimplemented(pc_bytes, inst_ref));
            };
            v
        };
        match op {
            Vop3InterpOp::P1llF16 | Vop3InterpOp::P1lvF16 => {
                let comp = (2 * (attrchan as u32 & 1) + u32::from(high)) & 3;
                let vec = self.op1(OP_LOAD, self.gfx.ty_v4f32, var);
                let f = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, vec, comp]));
                let f = if clamp {
                    let c0 = self.const_f32(0.0);
                    let c1 = self.const_f32(1.0);
                    self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, c0, c1])
                } else {
                    f
                };
                let bits = self.bitcast_u32(f);
                self.write_vgpr_masked(vdst, bits);
            }
            Vop3InterpOp::P2F16 => {
                let raw = self.read_operand_u32(src2);
                let f = self.bitcast_f32(raw);
                let f = if clamp {
                    let c0 = self.const_f32(0.0);
                    let c1 = self.const_f32(1.0);
                    self.glsl(self.ty_f32, GLSL_NCLAMP, &[f, c0, c1])
                } else {
                    f
                };
                let h = self.f32_to_f16(f);
                let old = self.read_vgpr(vdst);
                let merged = self.bfi(old, h, if op_sel & 8 != 0 { 16 } else { 0 }, 16);
                self.write_vgpr_masked(vdst, merged);
            }
        }
        Ok(())
    }

    /// Unpack two packed `2x f16` parameter dwords (`vsrc[0..2]` when `!high_pair`, `vsrc[2..4]`
    /// when `high_pair`) into four `f32` components via `GLSL_UNPACK_HALF_2X16` (m6 p3m16).
    /// Disabled channels (`(en >> ch) & 1 == 0`) yield `0.0` without reading `vsrc[ch]`.
    pub(super) fn unpack_packed_f16_param_pair(
        &mut self,
        en: u8,
        vsrc: [u8; 4],
        high_pair: bool,
    ) -> [u32; 4] {
        let zero = self.const_f32(0.0);
        let mut comps = [zero; 4];
        let base_ch = if high_pair { 2usize } else { 0usize };
        for pair in 0..2usize {
            let ch = base_ch + pair;
            if (en >> ch) & 1 == 0 {
                continue;
            }
            let raw = self.read_vgpr(vsrc[ch]);
            let v2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[raw]);
            for half in 0..2usize {
                let f = self.id();
                self.body.push(inst(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_f32, f, v2, half as u32],
                ));
                comps[2 * pair + half] = f;
            }
        }
        comps
    }

    /// The four export components as `f32` values (`0.0` for disabled components), using default
    /// `FP16_ABGR` unpacking for `compr` and identity mapping for non-`compr`.
    pub(super) fn export_components(&mut self, en: u8, vsrc: [u8; 4], compr: bool) -> [u32; 4] {
        self.export_components_fmt(en, vsrc, compr, 0)
    }

    /// Export components honouring AMD `SPI_SHADER_COL_FORMAT` nibble `col_fmt` (m6 p3m14b C4):
    /// - `compr` + `UNORM16` (5): unpack 2x `u16` / `65535.0`
    /// - `compr` + `SNORM16` (6): unpack 2x `i16` / `32767.0` clamped `[-1.0, 1.0]`
    /// - `compr` + `UINT16` (7): unpack 2x zero-extended `u16` bitcast to `f32`
    /// - `compr` + `SINT16` (8): unpack 2x sign-extended `i16` bitcast to `f32`
    /// - `compr` + `FP16` (4) / `0` / other: existing `GLSL_UNPACK_HALF_2X16` (byte-identical)
    /// - non-`compr` + `32_AR` (3): `(src0, 0.0, 0.0, src1)` (alpha in second source)
    /// - non-`compr` + other: direct `bitcast_f32` per enabled component (byte-identical)
    pub(super) fn export_components_fmt(
        &mut self,
        en: u8,
        vsrc: [u8; 4],
        compr: bool,
        col_fmt: u8,
    ) -> [u32; 4] {
        use hamlet_ir::{
            SPI_SHADER_32_AR, SPI_SHADER_SINT16_ABGR, SPI_SHADER_SNORM16_ABGR,
            SPI_SHADER_UINT16_ABGR, SPI_SHADER_UNORM16_ABGR,
        };
        let zero = self.const_f32(0.0);
        let mut comps = [zero; 4];
        if compr {
            match col_fmt {
                SPI_SHADER_UNORM16_ABGR
                | SPI_SHADER_SNORM16_ABGR
                | SPI_SHADER_UINT16_ABGR
                | SPI_SHADER_SINT16_ABGR => {
                    let c16 = self.const_u32(16);
                    for (pair, &reg) in vsrc.iter().enumerate().take(2) {
                        if (en >> (2 * pair)) & 0x3 == 0 {
                            continue;
                        }
                        let raw = self.read_vgpr(reg);
                        for half in 0..2usize {
                            let k = 2 * pair + half;
                            if (en >> k) & 1 == 0 {
                                continue;
                            }
                            comps[k] = match col_fmt {
                                SPI_SHADER_UNORM16_ABGR => {
                                    let lane = if half == 0 {
                                        self.u32_and_const(raw, 0xFFFF)
                                    } else {
                                        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c16)
                                    };
                                    let f = self.op1(OP_CONVERT_U_TO_F, self.ty_f32, lane);
                                    let scale = self.const_f32(65535.0);
                                    self.op2(OP_F_DIV, self.ty_f32, f, scale)
                                }
                                SPI_SHADER_SNORM16_ABGR => {
                                    let lane = if half == 0 {
                                        let shl =
                                            self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, c16);
                                        self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, shl, c16)
                                    } else {
                                        self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, raw, c16)
                                    };
                                    let f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, lane);
                                    let scale = self.const_f32(32767.0);
                                    let q = self.op2(OP_F_DIV, self.ty_f32, f, scale);
                                    let lo = self.const_f32(-1.0);
                                    let hi = self.const_f32(1.0);
                                    self.glsl(self.ty_f32, GLSL_NCLAMP, &[q, lo, hi])
                                }
                                SPI_SHADER_UINT16_ABGR => {
                                    let lane = if half == 0 {
                                        self.u32_and_const(raw, 0xFFFF)
                                    } else {
                                        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c16)
                                    };
                                    self.bitcast_f32(lane)
                                }
                                SPI_SHADER_SINT16_ABGR => {
                                    let lane = if half == 0 {
                                        let shl =
                                            self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, c16);
                                        self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, shl, c16)
                                    } else {
                                        self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, raw, c16)
                                    };
                                    self.bitcast_f32(lane)
                                }
                                _ => unreachable!(),
                            };
                        }
                    }
                }
                _ => {
                    // vsrc0 = {f16 y, f16 x}, vsrc1 = {f16 w, f16 z}
                    for (pair, &reg) in vsrc.iter().enumerate().take(2) {
                        if (en >> (2 * pair)) & 0x3 == 0 {
                            continue;
                        }
                        let raw = self.read_vgpr(reg);
                        let v2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[raw]);
                        for half in 0..2usize {
                            let k = 2 * pair + half;
                            if (en >> k) & 1 != 0 {
                                let f = self.id();
                                self.body.push(inst(
                                    OP_COMPOSITE_EXTRACT,
                                    &[self.ty_f32, f, v2, half as u32],
                                ));
                                comps[k] = f;
                            }
                        }
                    }
                }
            }
        } else if col_fmt == SPI_SHADER_32_AR {
            if en & 1 != 0 {
                let raw = self.read_vgpr(vsrc[0]);
                comps[0] = self.bitcast_f32(raw);
            }
            if en & 2 != 0 {
                let raw = self.read_vgpr(vsrc[1]);
                comps[3] = self.bitcast_f32(raw);
            } else if en & 8 != 0 {
                let raw = self.read_vgpr(vsrc[3]);
                comps[3] = self.bitcast_f32(raw);
            }
        } else {
            for (k, comp) in comps.iter_mut().enumerate() {
                if (en >> k) & 1 != 0 {
                    let raw = self.read_vgpr(vsrc[k]);
                    *comp = self.bitcast_f32(raw);
                }
            }
        }
        comps
    }

    /// `exp <target>, ...`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_exp(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        target: ExpTarget,
        en: u8,
        vsrc: [u8; 4],
        compr: bool,
        vm: bool,
    ) -> Result<(), EmitError> {
        if self.stage == ShaderStage::Mesh {
            return self.emit_mesh_exp(pc_bytes, inst_ref, target, en, vsrc, compr);
        }
        let ty_v4f32 = self.gfx.ty_v4f32;
        let col_fmt = match (self.stage, target) {
            (ShaderStage::Pixel, ExpTarget::Mrt(n)) => {
                self.opts.abi.map_or(0, |a| a.mrt_col_format(n))
            }
            _ => 0,
        };
        // (variable, is the mrtz depth/sample-mask export)
        let dest: Option<(u32, bool)> = match (self.stage, target) {
            (ShaderStage::Vertex, ExpTarget::Pos(0)) => Some((self.gfx.var_position, false)),
            // pos1.. carry point size / clip distances / layer; `prim` is NGG-only.
            (ShaderStage::Vertex, ExpTarget::Pos(_) | ExpTarget::Prim) => None,
            (ShaderStage::Vertex, ExpTarget::Param(n)) => Some((self.gfx.out_params[&n], false)),
            (ShaderStage::Pixel, ExpTarget::Mrt(n)) => Some((self.gfx.out_mrts[&n], false)),
            (ShaderStage::Pixel, ExpTarget::MrtZ) => {
                if self.gfx.var_frag_depth != 0 || self.gfx.var_sample_mask != 0 {
                    Some((self.gfx.var_frag_depth, true))
                } else {
                    None
                }
            }
            (ShaderStage::Vertex | ShaderStage::Pixel, ExpTarget::Null) => None,
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        let kill = vm && self.stage == ShaderStage::Pixel;
        if dest.is_none() && !kill {
            return Ok(());
        }

        let active = self.emit_lane_active();
        let lbl_do = self.id();
        let lbl_kill = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(
            OP_BRANCH_CONDITIONAL,
            &[active, lbl_do, if kill { lbl_kill } else { lbl_merge }],
        ));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        if let Some((var, depth)) = dest {
            if self.stage == ShaderStage::Vertex
                && let ExpTarget::Param(n) = target
                && !compr
                && self.opts.f16_params.contains_key(&n)
            {
                if (en & 0x3) != 0 || en == 0 {
                    let lo = self.unpack_packed_f16_param_pair(en, vsrc, false);
                    let vec = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[ty_v4f32, vec, lo[0], lo[1], lo[2], lo[3]],
                    ));
                    self.body.push(inst(OP_STORE, &[var, vec]));
                }
                if (en & 0xC) != 0
                    && let Some(&hi_var) = self.gfx.out_params_hi.get(&n)
                {
                    let hi = self.unpack_packed_f16_param_pair(en, vsrc, true);
                    let vec = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[ty_v4f32, vec, hi[0], hi[1], hi[2], hi[3]],
                    ));
                    self.body.push(inst(OP_STORE, &[hi_var, vec]));
                }
            } else {
                let mut comps = self.export_components_fmt(en, vsrc, compr, col_fmt);
                if depth {
                    // mrtz: X (bit 0) = FragDepth; Z (bit 2) = SampleMask[0] when MASK_EXPORT_ENABLE.
                    if var != 0 && en & 1 != 0 {
                        self.body.push(inst(OP_STORE, &[var, comps[0]]));
                    }
                    if self.gfx.var_sample_mask != 0 && en & 4 != 0 {
                        let mask = self.bitcast_u32(comps[2]);
                        let c0 = self.const_u32(0);
                        let ptr_u32 = self.ptr_type(SC_OUTPUT, self.ty_u32);
                        let elem = self.id();
                        self.body.push(inst(
                            OP_ACCESS_CHAIN,
                            &[ptr_u32, elem, self.gfx.var_sample_mask, c0],
                        ));
                        self.body.push(inst(OP_STORE, &[elem, mask]));
                    }
                } else {
                    if self.stage == ShaderStage::Vertex
                        && target == ExpTarget::Pos(0)
                        && en & 0x8 == 0
                    {
                        comps[3] = self.const_f32(1.0);
                    }
                    let vec = self.id();
                    self.body.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[ty_v4f32, vec, comps[0], comps[1], comps[2], comps[3]],
                    ));
                    self.body.push(inst(OP_STORE, &[var, vec]));
                }
            }
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        if kill {
            self.body.push(inst(OP_LABEL, &[lbl_kill]));
            self.body.push(inst(OP_TERMINATE_INVOCATION, &[]));
        }
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        Ok(())
    }

    /// Single-lane stages: a subgroup ballot is the invocation's own predicate in bit 0 and
    /// a shuffle reads the invocation's own value.
    pub(super) fn rewrite_single_lane(&mut self) {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let body = std::mem::take(&mut self.body);
        let mut out = Vec::with_capacity(body.len());
        for words in body {
            match (words[0] & 0xFFFF) as u16 {
                OP_GROUP_NON_UNIFORM_SHUFFLE => {
                    // [ty, result, scope, value, lane]
                    out.push(inst(OP_COPY_OBJECT, &[words[1], words[2], words[4]]));
                }
                OP_GROUP_NON_UNIFORM_BALLOT => {
                    // [ty_v4u32, result, scope, predicate]
                    let bit = self.id();
                    out.push(inst(OP_SELECT, &[self.ty_u32, bit, words[4], c1, c0]));
                    out.push(inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[words[1], words[2], bit, c0, c0, c0],
                    ));
                }
                _ => out.push(words),
            }
        }
        self.body = out;
    }

    /// Whether `inst` has a lowering in the current stage. Graphics stages have no
    /// neighbouring lanes, no work-group barrier and no LDS. A permlane is lowered only
    /// where the pre-pass proved its result feeds an idempotent combine (rule R3).
    pub(super) fn is_lowerable(&self, inst: &Inst) -> bool {
        if !self.single_lane {
            return true;
        }
        !matches!(inst, Inst::Barrier | Inst::Ds { .. } | Inst::Ds2 { .. })
    }

    // ------------------------------------------------------------------------------------
    // Single-lane replica model (m6 prep K, `m6_pixel_dpp_and_swappc_spec.md` §2)
    //
    // A single-lane invocation is lane `L` of a wave whose other lanes are replicas of it.
    // Row DPP / permlane reads of an idempotent combine (min / max / and / or) then read the
    // invocation's own value: the result equals a legal hardware execution where the other
    // lanes hold the identity (R1-R3). SGPR spills through `v_writelane` / `v_readlane`
    // with a constant lane >= 1 keep one Function shadow per `(vgpr, lane)` (R5). Pixel
    // `quad_perm` uses real quad operations (R6) with the hardware's initial EXEC (helpers
    // off) and `s_wqm` as a quad-any (R7).
    // ------------------------------------------------------------------------------------

    /// Pre-pass over the decoded program: for single-lane stages, collect spill slots,
    /// permlane self-combines, and quad-mode usage; for multi-lane stages, collect partial-wave
    /// out-of-range spill slots (`k >= total_threads`) and (under `fast_codegen` outside lifted
    /// RT callbacks/probes) promote dedicated spill-only VGPRs whose every reference is a
    /// constant-lane `v_writelane_b32` / `v_readlane_b32` into scalar `Function` variables.
    pub(super) fn scan_single_lane(&mut self, ir: &IrModule) {
        if !self.single_lane {
            let wave = if self.wave32 { 32 } else { 64 };
            if self.stage == ShaderStage::Compute {
                let [lx, ly, lz] = self.opts.local_size;
                let total = lx.saturating_mul(ly).saturating_mul(lz);
                if total > 0 && total < wave {
                    for bb in &ir.blocks {
                        for d in &bb.insts {
                            if let Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, vdst, src1, .. } = d.op
                                && let Some(k) = const_lane(src1).filter(|&k| k >= total)
                            {
                                self.spill_shadows.entry((vdst, k)).or_insert(0);
                            }
                        }
                    }
                }
            }
            if self.fast_codegen
                && self.lifted_bvh64_by_block.is_empty()
                && self.opts.probe.is_none()
            {
                let mut tainted = [false; 256];
                // Never promote ABI-seeded VGPRs so launch values stay intact.
                match self.stage {
                    ShaderStage::Compute => {
                        let n = self.opts.abi.map(|a| a.workitem_id_vgprs()).unwrap_or(1);
                        for k in 0..n {
                            tainted[k as usize] = true;
                        }
                    }
                    ShaderStage::Mesh => {
                        tainted[5] = true;
                    }
                    ShaderStage::Vertex | ShaderStage::Pixel => {}
                }
                let mut candidate_slots: BTreeSet<(u8, u32)> = BTreeSet::new();
                let mut slot_weight: BTreeMap<u8, usize> = BTreeMap::new();
                // Identify blocks participating in back-edge loops so hot loop spill VGPRs rank first.
                let mut in_loop = vec![false; ir.blocks.len()];
                for (b, bb) in ir.blocks.iter().enumerate() {
                    for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                        let tu = t as usize;
                        if tu <= b && tu < ir.blocks.len() {
                            for slot in &mut in_loop[tu..=b] {
                                *slot = true;
                            }
                        }
                    }
                }
                for (b, bb) in ir.blocks.iter().enumerate() {
                    let w = if in_loop[b] { 8usize } else { 1usize };
                    for d in &bb.insts {
                        match d.op {
                            Inst::Vop3 {
                                op: VectorAlu3Op::WritelaneB32,
                                vdst,
                                src0,
                                src1,
                                ..
                            } if !matches!(src0, Operand::Vgpr(_)) => {
                                if let Some(k) = const_lane(src1).filter(|&k| k < wave) {
                                    candidate_slots.insert((vdst, k));
                                    *slot_weight.entry(vdst).or_insert(0) += w;
                                } else {
                                    tainted[vdst as usize] = true;
                                }
                            }
                            Inst::Vop3 {
                                op: VectorAlu3Op::ReadLaneB32,
                                src0: Operand::Vgpr(v),
                                src1,
                                ..
                            } => {
                                if let Some(k) = const_lane(src1).filter(|&k| k < wave) {
                                    candidate_slots.insert((v, k));
                                    *slot_weight.entry(v).or_insert(0) += w;
                                } else {
                                    tainted[v as usize] = true;
                                }
                            }
                            _ => {
                                for v in hamlet_ir::inst_used_vgprs(&d.op) {
                                    tainted[v as usize] = true;
                                }
                            }
                        }
                    }
                }
                // Liveness-aware, loop-prioritized spill-only VGPR promotion:
                // Cap promoted slots so `peak_live_sgprs + promoted_slots <= 104` (and <= 64
                // total), leaving headroom inside RDNA's 106-SGPR file while still unlocking
                // promotion on high-static-SGPR uber-shaders whose peak simultaneous SGPR
                // pressure is lower than `ir.used_sgprs.len()`.
                const MAX_PROMOTED_SPILL_SLOTS: usize = 64;
                const PEAK_SGPR_HARD_CAP: usize = 104;
                let peak_live_sgprs = compute_peak_live_sgprs(ir, self.wave32);
                let mut per_vgpr: BTreeMap<u8, Vec<u32>> = BTreeMap::new();
                for (v, k) in candidate_slots {
                    if !tainted[v as usize] {
                        per_vgpr.entry(v).or_default().push(k);
                    }
                }
                let mut ranked: Vec<(u8, Vec<u32>, usize)> = per_vgpr
                    .into_iter()
                    .map(|(v, lanes)| {
                        let w = slot_weight.get(&v).copied().unwrap_or(0);
                        (v, lanes, w)
                    })
                    .collect();
                ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                let slot_cap = PEAK_SGPR_HARD_CAP
                    .saturating_sub(peak_live_sgprs)
                    .min(MAX_PROMOTED_SPILL_SLOTS);
                let mut promoted_slots = 0usize;
                for (v, lanes, _) in ranked {
                    if promoted_slots + lanes.len() <= slot_cap {
                        promoted_slots += lanes.len();
                        self.spill_only_vgprs.insert(v);
                        for k in lanes {
                            self.spill_shadows.entry((v, k)).or_insert(0);
                        }
                    }
                }
            }
            let keys: Vec<(u8, u32)> = self.spill_shadows.keys().copied().collect();
            for key in keys {
                let var = self.alloc_func_u32();
                self.spill_shadows.insert(key, var);
            }
            return;
        }
        let heuristic = detect_single_lane_wave32(ir);
        if let Some(hw_w32) = self.opts.abi.and_then(|a| a.explicit_wave32) {
            self.wave32 = hw_w32;
            if hw_w32 != heuristic {
                self.ps_w32_disagreement = Some((hw_w32, heuristic));
            }
        } else if !self.wave32 && heuristic {
            self.wave32 = true;
        }
        for bb in &ir.blocks {
            for (j, d) in bb.insts.iter().enumerate() {
                match d.op {
                    Inst::Vop3 { op: VectorAlu3Op::WritelaneB32, vdst, src1, .. } => {
                        if let Some(k) = const_lane(src1).filter(|&k| k >= 1) {
                            self.spill_shadows.entry((vdst, k)).or_insert(0);
                        }
                    }
                    Inst::Permlane { vdst: u, src0: Operand::Vgpr(t), .. } => {
                        if bb.insts.get(j + 1).is_some_and(|n| is_idempotent_combine(&n.op, t, u)) {
                            self.permlane_self.insert(d.pc_bytes);
                        }
                    }
                    Inst::Dpp(ref dpp) if self.stage == ShaderStage::Pixel => {
                        if let DppCtrl::Dpp16 { dpp_ctrl: 0..=0xFF, .. } = dpp.ctrl
                            && !is_idempotent_dpp(dpp.op)
                        {
                            self.quad_mode = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        let keys: Vec<(u8, u32)> = self.spill_shadows.keys().copied().collect();
        for key in keys {
            let var = self.alloc_func_u32();
            self.spill_shadows.insert(key, var);
        }
        if self.quad_mode {
            self.require_cap(CAP_GROUP_NON_UNIFORM);
            self.require_cap(CAP_GROUP_NON_UNIFORM_QUAD);
            self.require_cap(CAP_QUAD_CONTROL_KHR);
            self.require_ext("SPV_KHR_quad_control");
            self.require_ext("SPV_KHR_maximal_reconvergence");
        }
    }

    /// Zero the spill shadows at entry (skipping promoted slots proven definitely assigned
    /// before first read on every reachable path).
    pub(super) fn init_spill_shadows(&mut self, skip: &BTreeSet<(u8, u32)>) {
        let c0 = self.const_u32(0);
        let entries: Vec<((u8, u32), u32)> =
            self.spill_shadows.iter().map(|(&k, &v)| (k, v)).collect();
        for (key, var) in entries {
            if !skip.contains(&key) {
                self.store_var(var, c0);
            }
        }
    }

    /// Replica rule: a write of every lane of `v` also sets its spill shadows (single-lane only).
    pub(super) fn replicate_to_shadows(&mut self, v: u8, var: u32) {
        if !self.single_lane || self.spill_shadows.is_empty() {
            return;
        }
        let shadows: Vec<u32> = self.spill_shadows.range((v, 0)..=(v, u32::MAX)).map(|(_, &s)| s).collect();
        if shadows.is_empty() {
            return;
        }
        let val = self.load_var_u32(var);
        for s in shadows {
            self.store_var(s, val);
        }
    }

    /// The shadow of spill slot `(vgpr, lane)` (R5), if the program writes that slot.
    pub(super) fn spill_shadow(&self, v: u8, lane_op: Operand) -> Option<u32> {
        let k = const_lane(lane_op)?;
        self.spill_shadows.get(&(v, k)).copied()
    }

    /// R6: fragment `quad_perm` source through quad operations (bit-exact for any type).
    pub(super) fn quad_perm_value(&mut self, val: u32, perm: u32) -> u32 {
        let sel = |k: u32| (perm >> (2 * k)) & 3;
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let swap = |b: &mut Self, dir: u32| {
            let c_dir = b.const_u32(dir);
            let r = b.id();
            b.body.push(inst(OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[b.ty_u32, r, c_sg, val, c_dir]));
            r
        };
        let bcast = |b: &mut Self, idx: u32| {
            let c_idx = b.const_u32(idx);
            let r = b.id();
            b.body.push(inst(OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, &[b.ty_u32, r, c_sg, val, c_idx]));
            r
        };
        match perm & 0xFF {
            0xE4 => val,     // [0,1,2,3]: identity
            0xB1 => swap(self, 0), // [1,0,3,2]: horizontal
            0x4E => swap(self, 1), // [2,3,0,1]: vertical
            0x1B => swap(self, 2), // [3,2,1,0]: diagonal
            p if sel(0) == sel(1) && sel(1) == sel(2) && sel(2) == sel(3) => bcast(self, p & 3),
            _ => {
                // General permutation: four broadcasts, then pick by this invocation's quad
                // index (FragCoord parity, bit 0 = x, bit 1 = y).
                let vals: Vec<u32> = (0..4).map(|k| bcast(self, k)).collect();
                let q = self.quad_index();
                let c1 = self.const_u32(1);
                let sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, q, c1);
                let c_perm = self.const_u32(perm & 0xFF);
                let s = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, c_perm, sh);
                let src = self.u32_and_const(s, 3);
                let mut r = vals[0];
                for (k, &v) in vals.iter().enumerate().skip(1) {
                    let ck = self.const_u32(k as u32);
                    let is_k = self.op2(OP_I_EQUAL, self.ty_bool, src, ck);
                    r = self.select(self.ty_u32, is_k, v, r);
                }
                r
            }
        }
    }

    /// This fragment's lane within its 2x2 quad (bit 0 = x parity, bit 1 = y parity).
    fn quad_index(&mut self) -> u32 {
        let var = self.frag_coord_var();
        let coord = self.op1(OP_LOAD, self.gfx.ty_v4f32, var);
        let parity = |b: &mut Self, k: u32| {
            let f = b.id();
            b.body.push(inst(OP_COMPOSITE_EXTRACT, &[b.ty_f32, f, coord, k]));
            let i = b.op1(OP_CONVERT_F_TO_U, b.ty_u32, f);
            b.u32_and_const(i, 1)
        };
        let px = parity(self, 0);
        let py = parity(self, 1);
        let c1 = self.const_u32(1);
        let py2 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, py, c1);
        self.op2(OP_BITWISE_OR, self.ty_u32, px, py2)
    }

    /// R7: initial EXEC of a quad-mode fragment invocation: 0 for helpers, 1 otherwise.
    pub(super) fn pixel_initial_exec(&mut self) -> u32 {
        let var = self.interface_var(SC_INPUT, self.ty_bool, &[DEC_BUILTIN, BUILTIN_HELPER_INVOCATION]);
        // With the Vulkan memory model, HelperInvocation is read with a Volatile load (the
        // Volatile decoration is banned there).
        let helper = self.id();
        self.body.push(inst(OP_LOAD, &[self.ty_bool, helper, var, MEM_ACCESS_VOLATILE]));
        let c0 = self.const_u64(0);
        let c1 = self.const_u64(1);
        self.select(self.ty_u64, helper, c0, c1)
    }

    /// R7: `s_wqm` of a single-lane mask: bit 0 = any quad-mate has bit 0 set.
    pub(super) fn quad_any_bit0(&mut self, mask: u32) -> u32 {
        let c1 = self.const_u64(1);
        let b = self.op2(OP_BITWISE_AND, self.ty_u64, mask, c1);
        let c0 = self.const_u64(0);
        let on = self.op2(OP_I_NOT_EQUAL, self.ty_bool, b, c0);
        let any = self.id();
        self.body.push(inst(OP_GROUP_NON_UNIFORM_QUAD_ANY_KHR, &[self.ty_bool, any, on]));
        let c_hi = self.const_u64(!1u64);
        let hi = self.op2(OP_BITWISE_AND, self.ty_u64, mask, c_hi);
        let bit = self.select(self.ty_u64, any, c1, c0);
        self.op2(OP_BITWISE_OR, self.ty_u64, hi, bit)
    }
}

/// A constant lane operand (`& 63`, as the hardware masks it).
fn const_lane(op: Operand) -> Option<u32> {
    match op {
        Operand::InlineInt(i) => Some(i as u32 & 63),
        Operand::Literal(l) => Some(l & 63),
        _ => None,
    }
}

/// Backward liveness over `ir.blocks` returning `(live_out_sgpr, peak_live_sgpr_count)` (`s0..s105`).
/// `exit_live` is OR'd into every block's `live_out` (used for Mesh epilogue diagnostic SGPRs).
pub(super) fn compute_live_sgprs(ir: &IrModule, wave32: bool, exit_live: u128) -> (Vec<u128>, usize) {
    let n = ir.blocks.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut use_b = vec![0u128; n];
    let mut def_b = vec![0u128; n];
    for (b, bb) in ir.blocks.iter().enumerate() {
        let mut u = 0u128;
        let mut df = 0u128;
        for d in &bb.insts {
            let r = inst_read_sgpr_mask(&d.op);
            u |= r & !df;
            df |= inst_must_write_sgpr_mask(&d.op, wave32);
        }
        use_b[b] = u;
        def_b[b] = df;
    }
    let mut live_in = vec![0u128; n];
    let mut live_out = vec![0u128; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let bb = &ir.blocks[b];
            let mut out = exit_live;
            for t in [bb.fallthrough, bb.branch_target].into_iter().flatten() {
                if (t as usize) < n {
                    out |= live_in[t as usize];
                }
            }
            let inp = use_b[b] | (out & !def_b[b]);
            if out != live_out[b] || inp != live_in[b] {
                live_out[b] = out;
                live_in[b] = inp;
                changed = true;
            }
        }
    }
    let mut peak = 0usize;
    for (b, bb) in ir.blocks.iter().enumerate() {
        let mut live = live_out[b];
        peak = peak.max(live.count_ones() as usize);
        for d in bb.insts.iter().rev() {
            live &= !inst_must_write_sgpr_mask(&d.op, wave32);
            live |= inst_read_sgpr_mask(&d.op);
            peak = peak.max(live.count_ones() as usize);
        }
    }
    (live_out, peak)
}

/// Backward liveness over `ir.blocks` returning peak simultaneously-live SGPR count (`s0..s105`).
fn compute_peak_live_sgprs(ir: &IrModule, wave32: bool) -> usize {
    compute_live_sgprs(ir, wave32, 0).1
}

/// `op` is `vT = min/max/and/or(vT, vU)` (either operand order, no modifiers).
fn is_idempotent_combine(op: &Inst, t: u8, u: u8) -> bool {
    use VectorAlu2Op::*;
    let idem = |o: VectorAlu2Op| matches!(o, MinU32 | MaxU32 | MinI32 | MaxI32 | MinF32 | MaxF32 | OrB32 | AndB32);
    let pair = |a: Operand, b: Operand| {
        (a == Operand::Vgpr(t) && b == Operand::Vgpr(u)) || (a == Operand::Vgpr(u) && b == Operand::Vgpr(t))
    };
    match *op {
        Inst::Vop2 { op, vdst, src0, vsrc1 } => idem(op) && vdst == t && pair(src0, Operand::Vgpr(vsrc1)),
        Inst::Vop3Vop2 { op, vdst, src0, src1, clamp: false, abs_mask: 0, neg_mask: 0, .. } => {
            idem(op) && vdst == t && pair(src0, src1)
        }
        _ => false,
    }
}

/// Row DPP controls that permute within the row without leaving it (R1).
pub(super) fn is_in_row_permutation(dpp_ctrl: u16) -> bool {
    matches!(dpp_ctrl, 0x140 | 0x141 | 0x121..=0x12F | 0x150..=0x15F | 0x160..=0x16F)
}

/// DPP ops whose replicated-lane result is exact (R1 / R2).
pub(super) fn is_idempotent_dpp(op: DppOp) -> bool {
    use VectorAlu2Op::*;
    matches!(op, DppOp::Vop2(MinU32 | MaxU32 | MinI32 | MaxI32 | MinF32 | MaxF32 | OrB32 | AndB32))
}

/// Detect RDNA 2 Wave32 graphics (VS/PS) programs from their instructions when the PSO
/// does not supply a wave-size bit (`ShaderAbi::wave32 == false`).
///
/// In Wave32, lane masks (`v_cmp_*`, `v_add_co_ci_u32`, `s_*_saveexec_b32`, `s_wqm_b32`,
/// `s_*_b32 exec_lo`) occupy a single 32-bit SGPR; writing a 64-bit mask to `(dst, dst+1)`
/// clobbers `dst + 1` (e.g. a live loop-exit bitmask, saved `exec_lo`, or material offset)
/// or `vcc_hi` (`s107`).
pub(super) fn detect_single_lane_wave32(ir: &IrModule) -> bool {
    let mut has_w32 = false;
    let mut has_w64 = false;
    for bb in &ir.blocks {
        for d in &bb.insts {
            match d.op {
                Inst::Sop1 { op, sdst, src0 } => {
                    if op.is_exec_b32() || op == ScalarAlu1Op::WqmB32 {
                        has_w32 = true;
                    } else if op.is_saveexec() || op == ScalarAlu1Op::WqmB64 {
                        has_w64 = true;
                    } else {
                        let (dw, sw) = op.widths();
                        if sdst == ScalarDst::ExecLo {
                            if dw == 1 {
                                has_w32 = true;
                            } else if dw == 2 {
                                has_w64 = true;
                            }
                        }
                        if src0 == Operand::ExecLo {
                            if sw == 1 {
                                has_w32 = true;
                            } else if sw == 2 {
                                has_w64 = true;
                            }
                        }
                    }
                }
                Inst::Sop2 { op, sdst, src0, src1 } => {
                    let (dw, s0w, s1w) = op.widths();
                    if sdst == ScalarDst::ExecLo {
                        if dw == 1 {
                            has_w32 = true;
                        } else if dw == 2 {
                            has_w64 = true;
                        }
                    }
                    if src0 == Operand::ExecLo {
                        if s0w == 1 {
                            has_w32 = true;
                        } else if s0w == 2 {
                            has_w64 = true;
                        }
                    }
                    if src1 == Operand::ExecLo {
                        if s1w == 1 {
                            has_w32 = true;
                        } else if s1w == 2 {
                            has_w64 = true;
                        }
                    }
                    // 32-bit bitwise mask combine on `vcc_lo` (Wave64 uses `*_b64`).
                    if matches!(
                        op,
                        ScalarAlu2Op::AndB32
                            | ScalarAlu2Op::OrB32
                            | ScalarAlu2Op::XorB32
                            | ScalarAlu2Op::Andn2B32
                            | ScalarAlu2Op::Orn2B32
                            | ScalarAlu2Op::NandB32
                            | ScalarAlu2Op::NorB32
                            | ScalarAlu2Op::XnorB32
                    ) && (sdst == ScalarDst::VccLo
                        || src0 == Operand::VccLo
                        || src1 == Operand::VccLo)
                    {
                        has_w32 = true;
                    }
                }
                Inst::Vopc { dst: ScalarDst::Sgpr(s), .. } if s & 1 == 1 => {
                    has_w32 = true;
                }
                Inst::Vcmp { op, dst: ScalarDst::Sgpr(s), .. } if !op.cmpx && s & 1 == 1 => {
                    has_w32 = true;
                }
                Inst::VopCarry { sdst: ScalarDst::Sgpr(s), .. } if s & 1 == 1 => {
                    has_w32 = true;
                }
                Inst::Sdwa(ref i)
                    if matches!(i.op, hamlet_rdna::SdwaOp::Vopc(op) if !op.cmpx)
                        && matches!(i.sdst, ScalarDst::Sgpr(s) if s & 1 == 1) =>
                {
                    has_w32 = true;
                }
                _ => {}
            }
        }
    }
    has_w32 && !has_w64
}
