//! Emitter **wave geometry**: the one place that knows how guest lanes map onto host subgroup
//! invocations and how guest lane masks (`EXEC`, `VCC`, SGPR masks) are represented.
//!
//! Every construction whose SPIR-V depends on the guest wave size lives here: guest lane id,
//! guest wave id / count (`tg_size` info word), lane bit / half selection, ballot to a 64-bit
//! guest mask, the lane-active test, mask reductions (zero test, `EXECZ` / `VCCZ`, `EXEC`
//! width masking), broadcast-first, readfirstlane / readlane and shuffles, plus the split-`u32`
//! `exec_lo` / `exec_hi` representation under fast codegen. The rest of the emitter talks in
//! guest terms only: guest lane indices and 64-bit guest masks (`(lo, hi)` halves).
//!
//! Two kinds of decisions live here:
//! - **Lane mapping** (guest lane id, lane bit / half selection, ballot halves, first active
//!   lane, mask reductions, broadcasts, readlane / readfirstlane, shuffles, wave votes): every
//!   such method branches with an exhaustive `match self.geom`, so a new geometry variant
//!   (M7-V3 `Narrowed64on32`: a guest Wave64 program on a host Wave32 subgroup) fails to
//!   compile at each of them instead of silently inheriting native behaviour.
//! - **Mask representation** (`u32_masks`, `pair_u32_masks`, `EXEC_HI` reads 0, `EXEC` width
//!   masking): this follows the *guest* lane-mask width, [`WaveGeometry::guest_wave32`], which
//!   a narrowed guest Wave64 program shares with `Native64`.
//!
//! # `Narrowed64on32` (M7-V3 **Wave32 Narrowing**, compute only)
//! A guest Wave64 compute program that `hamlet_ir::can_narrow_wave32` accepts runs on 32-lane
//! subgroups, one guest half-wave per subgroup, each with its own copy of the scalar state. It
//! keeps full guest Wave64 semantics, under the verifier's emission contract:
//! - guest lane id = `LocalInvocationIndex & 63`; the guest half is `SubgroupId & 1`, which is
//!   `(LocalInvocationIndex >> 5) & 1` because invocation `i` is lane `i & 31` of subgroup
//!   `i >> 5` (the `hamlet-vk` subgroup-geometry conformance test checks this on the device).
//!   Spec Decision 5 writes the half as `(LocalInvocationIndex >> 5) & 1`. The emitter uses
//!   `SubgroupId & 1` deliberately: `SubgroupId` is subgroup-uniform by definition, so the compiler
//!   sees the half, and every own-half select of a lane-mask dword, as a scalar. Derived from
//!   `LocalInvocationIndex` it would be a per-lane value, so LLPC could keep the masks in VGPRs
//!   and add per-lane selects;
//! - a lane mask holds the own half's bits in the own-half dword; ballots write that dword and
//!   zero the other one, which is never observed;
//! - a 64-bit zero test listed in `NarrowReport::masked_zero_tests` (`EXECZ` / `VCCZ`, SCC of a
//!   64-bit mask op, `s_cmp_{eq,lg}_u64` against zero) looks only at the own-half dword; every
//!   other zero test is over all 64 bits (its operand is half-invariant);
//! - lane reads (`v_readlane`, `v_readfirstlane`, DPP / swizzle / permlane sources) address the
//!   own subgroup at `guest lane & 31`: the verifier only admits own-half sources.
//! - Guest-visible launch values (`tg_size` wave index and count) follow the guest ABI's wave
//!   size (64), as in `Native64`.

use super::*;

/// `requiredSubgroupSize` of every NGG `MeshEXT` module: one guest Wave64 per subgroup. A Mesh GS
/// never narrows in M7-V3 (spec A5); [`WaveGeometry::select`] and
/// [`WaveGeometry::required_subgroup_size`] are the only places that decide it.
pub const MESH_SUBGROUP_SIZE: u32 = 64;

/// How a guest wave maps onto a host subgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaveGeometry {
    /// Guest Wave64 program on a host subgroup of 64: guest lane `L` is subgroup lane `L`, lane
    /// masks are SGPR pairs.
    Native64,
    /// Guest-native Wave32 program on a host subgroup of 32: guest lane `L` is subgroup lane
    /// `L`, lane masks are single SGPRs and `EXEC_HI` is hardwired to 0.
    Native32,
    /// Guest Wave64 compute program on host subgroups of 32 (M7-V3 Wave32 Narrowing): guest
    /// lane `L` is lane `L & 31` of the subgroup that runs guest half `L >> 5`; lane masks are
    /// SGPR pairs whose own-half dword is the only one observed (see the module docs).
    Narrowed64on32,
}

impl WaveGeometry {
    /// Geometry of a guest program whose lane masks are single SGPRs iff `guest_wave32`.
    pub(super) fn from_guest_wave32(guest_wave32: bool) -> Self {
        if guest_wave32 { Self::Native32 } else { Self::Native64 }
    }

    /// The geometry a module starts with. This is the one narrowing-scope decision.
    /// `Narrowed64on32` requires all three:
    /// - `narrow`: an `Ok` `hamlet_ir::NarrowReport` with the Wave32 Narrowing switch on;
    /// - a `Compute` stage (spec A5: a Mesh GS is verified but never narrowed);
    /// - no lifted HW-RT loops (their wave votes and waterfall leaders span the whole guest wave).
    ///
    /// Otherwise the native geometry of the guest mask width. Single-lane stages refine it in
    /// [`Self::single_lane`].
    pub(super) fn select(stage: ShaderStage, guest_wave32: bool, narrow: bool, lifted_rt: bool) -> Self {
        if narrow && stage == ShaderStage::Compute && !lifted_rt {
            Self::Narrowed64on32
        } else {
            Self::from_guest_wave32(guest_wave32)
        }
    }

    /// Single-lane graphics stages always run a native geometry. Only multi-lane mesh and compute
    /// programs are ever lowered onto a different host subgroup size. The guest mask width comes
    /// from the hardware register `hw_wave32`, or, when that is absent, from the code
    /// `heuristic`. Returns the refined geometry and any `(hardware, heuristic)` disagreement.
    pub(super) fn single_lane(self, hw_wave32: Option<bool>, heuristic: bool) -> (Self, Option<(bool, bool)>) {
        match self {
            Self::Native64 | Self::Native32 => match hw_wave32 {
                Some(hw) => (Self::from_guest_wave32(hw), (hw != heuristic).then_some((hw, heuristic))),
                None if !self.guest_wave32() && heuristic => (Self::Native32, None),
                None => (self, None),
            },
            // Compute only; single-lane stages never narrow.
            Self::Narrowed64on32 => (self, None),
        }
    }

    /// `requiredSubgroupSize` a pipeline stage running a `stage` module of this geometry must
    /// request (`CompiledShader::subgroup_size`). Compute requests the host subgroup size: the
    /// guest wave size, or 32 when narrowed. Mesh requests [`MESH_SUBGROUP_SIZE`]. Vertex and
    /// pixel request 0 = don't care (a pixel stage's Wave32 request is decided at pipeline creation).
    pub(super) fn required_subgroup_size(self, stage: ShaderStage) -> u32 {
        match stage {
            ShaderStage::Compute => self.host_subgroup_size(),
            ShaderStage::Mesh => MESH_SUBGROUP_SIZE,
            ShaderStage::Vertex | ShaderStage::Pixel => 0,
        }
    }

    /// Whether the guest ISA runs Wave32 (lane masks are single SGPRs, `EXEC_HI` reads 0).
    /// This is a fact about guest register widths, used by the static SGPR / EXEC analyses
    /// and the mask representation; it is not the host subgroup size.
    pub(super) fn guest_wave32(self) -> bool {
        match self {
            Self::Native64 | Self::Narrowed64on32 => false,
            Self::Native32 => true,
        }
    }

    /// Guest lanes per wave.
    pub(super) fn guest_wave_lanes(self) -> u32 {
        match self {
            Self::Native64 | Self::Narrowed64on32 => 64,
            Self::Native32 => 32,
        }
    }

    /// Mask applied to a guest lane-select operand (`v_readlane_b32` / `v_writelane_b32`).
    pub(super) fn guest_lane_select_mask(self) -> u32 {
        self.guest_wave_lanes() - 1
    }

    /// Launch `EXEC` of a full guest wave (multi-lane stages other than compute).
    pub(super) fn full_wave_exec(self) -> u64 {
        match self {
            Self::Native64 | Self::Narrowed64on32 => u64::MAX,
            Self::Native32 => 0xFFFF_FFFF,
        }
    }

    /// Host subgroup size a compute module of this geometry runs on.
    fn host_subgroup_size(self) -> u32 {
        match self {
            Self::Native64 => 64,
            Self::Native32 | Self::Narrowed64on32 => 32,
        }
    }
}

impl SpvBuilder {
    // ------------------------------------------------------------------------------------
    // Mask representation (`EXEC` / `VCC` Function variables)
    // ------------------------------------------------------------------------------------

    /// True when `var_exec` and `var_vcc` are stored natively as `ty_u32` (with `var_vcc_hi`
    /// holding `s107` separately), eliminating thousands of `u32 <-> u64` `OpUConvert` ops in Wave32.
    #[inline]
    pub(super) fn u32_masks(&self) -> bool {
        self.fast_codegen && self.geom.guest_wave32()
    }

    /// True when `EXEC` and `VCC` are stored as split `ty_u32` Function variables
    /// (`var_exec` + `var_exec_hi` when the guest wave has an `EXEC_HI`, `var_vcc` +
    /// `var_vcc_hi`), eliminating `u32 <-> u64` `OpUConvert` round-trips in both Wave32 and Wave64.
    #[inline]
    pub(super) fn split_u32_masks(&self) -> bool {
        self.fast_codegen
    }

    /// True when 64-bit guest lane masks and SGPR pairs are handled as `(lo, hi)` `ty_u32`
    /// halves (`split_u32_masks()` with a live `EXEC_HI`); otherwise 64-bit scalar ops go
    /// through `ty_u64`.
    #[inline]
    pub(super) fn pair_u32_masks(&self) -> bool {
        self.split_u32_masks() && !self.geom.guest_wave32()
    }

    /// Allocate the `EXEC` Function variable(s) in the representation of this geometry.
    pub(super) fn alloc_exec_vars(&mut self) {
        if self.split_u32_masks() {
            self.var_exec = self.alloc_func_u32();
            if !self.geom.guest_wave32() {
                self.var_exec_hi = self.alloc_func_u32();
            }
        } else {
            self.var_exec = self.alloc_func_u64();
        }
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
            let hi = if self.geom.guest_wave32() {
                self.const_u32(0)
            } else {
                self.load_var_u32(self.var_exec_hi)
            };
            (lo, hi)
        } else {
            let v = self.load_var_u64(self.var_exec);
            let lo = self.u64_lo(v);
            let hi = if self.geom.guest_wave32() {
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
            if self.geom.guest_wave32() {
                self.zext64(lo)
            } else {
                let hi = self.load_var_u32(self.var_exec_hi);
                self.pack_u64(lo, hi)
            }
        } else {
            self.load_var_u64(self.var_exec)
        }
    }

    /// Read `EXEC_HI` as a `ty_u32` operand.
    pub(super) fn read_exec_hi(&mut self) -> u32 {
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

    /// Load `vcc_lo` (`ty_u32`) natively without `u64` conversion.
    pub(super) fn load_vcc_u32(&mut self) -> u32 {
        if self.split_u32_masks() {
            self.load_var_u32(self.var_vcc)
        } else {
            let v = self.load_var_u64(self.var_vcc);
            self.u64_lo(v)
        }
    }

    /// Read `vcc_hi` (`s107`) as a `ty_u32` operand.
    pub(super) fn read_vcc_hi(&mut self) -> u32 {
        if self.split_u32_masks() {
            self.load_var_u32(self.var_vcc_hi)
        } else {
            let v = self.load_var_u64(self.var_vcc);
            self.u64_hi(v)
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

    /// Write `vcc_lo`, preserving `vcc_hi`.
    pub(super) fn write_vcc_lo(&mut self, val: u32) {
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

    /// Write `vcc_hi` (`s107`), preserving `vcc_lo`.
    pub(super) fn write_vcc_hi(&mut self, val: u32) {
        if self.split_u32_masks() {
            self.store_var(self.var_vcc_hi, val);
        } else {
            let cur = self.load_var_u64(self.var_vcc);
            let lo = self.u64_lo(cur);
            let packed = self.pack_u64(lo, val);
            self.store_var(self.var_vcc, packed);
        }
    }

    /// Write full `VCC` from `(lo, hi)` `ty_u32` halves.
    pub(super) fn write_vcc_pair(&mut self, lo: u32, hi: u32) {
        if self.split_u32_masks() {
            self.store_var(self.var_vcc, lo);
            self.store_var(self.var_vcc_hi, hi);
        } else {
            let v64 = self.pack_u64(lo, hi);
            self.store_var(self.var_vcc, v64);
        }
    }

    /// Write full `VCC` from a `ty_u64` value.
    pub(super) fn write_vcc_u64(&mut self, val64: u32) {
        if self.split_u32_masks() {
            let lo = self.u64_lo(val64);
            let hi = self.u64_hi(val64);
            self.store_var(self.var_vcc, lo);
            self.store_var(self.var_vcc_hi, hi);
        } else {
            self.store_var(self.var_vcc, val64);
        }
    }

    /// Write `var_exec` (and `var_exec_hi` in Wave64) natively from `(lo, hi)` `ty_u32` halves
    /// and keep `var_lane_active` in sync with zero `OpUConvert`.
    pub(super) fn set_exec_pair(&mut self, lo: u32, hi: u32) {
        assert!(!self.exec_always_active, "set_exec_pair called on exec_always_active shader");
        if self.split_u32_masks() {
            self.store_var(self.var_exec, lo);
            if !self.geom.guest_wave32() {
                self.store_var(self.var_exec_hi, hi);
            }
            if self.var_lane_active != 0 {
                let active = if self.geom.guest_wave32() {
                    self.lane_bit_u32(lo)
                } else {
                    self.lane_bit_pair(lo, hi)
                };
                self.store_var(self.var_lane_active, active);
            }
        } else {
            let packed = if self.geom.guest_wave32() {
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

    /// `ScalarDst::ExecLo` write of a 32-bit value (keeps `EXEC_HI`).
    pub(super) fn write_exec_lo(&mut self, val: u32) {
        if self.u32_masks() {
            self.set_exec_u32(val);
        } else if self.split_u32_masks() {
            let hi = self.load_var_u32(self.var_exec_hi);
            self.set_exec_pair(val, hi);
        } else {
            let hi = if self.geom.guest_wave32() {
                self.const_u32(0)
            } else {
                let cur = self.load_var_u64(self.var_exec);
                self.u64_hi(cur)
            };
            let packed = self.pack_u64(val, hi);
            self.set_exec(packed);
        }
    }

    /// `ScalarDst::ExecHi` write of a 32-bit value (keeps `EXEC_LO`).
    pub(super) fn write_exec_hi(&mut self, val: u32) {
        // RDNA 2 Wave32 hardware hardwires `EXEC_HI` to 0; writes to `EXEC_HI` are no-ops.
        if self.u32_masks() {
            // no-op
        } else if self.split_u32_masks() {
            let lo = self.load_var_u32(self.var_exec);
            self.set_exec_pair(lo, val);
        } else if !self.geom.guest_wave32() {
            let cur = self.load_var_u64(self.var_exec);
            let lo = self.u64_lo(cur);
            let packed = self.pack_u64(lo, val);
            self.set_exec(packed);
        }
    }

    /// Mask a 64-bit EXEC value to the active wave width: in Wave32 mode, hardware `EXEC_HI`
    /// is hardwired to 0, so `_b64` `saveexec`/`wrexec` writes 0 cleanly to `sdst + 1` and
    /// never pollutes `EXEC_HI` or `SCC` with upper bits.
    pub(super) fn mask_exec_for_wave(&mut self, mask64: u32) -> u32 {
        if self.geom.guest_wave32() {
            let lo = self.u64_lo(mask64);
            self.zext64(lo)
        } else {
            mask64
        }
    }

    pub(super) fn load_exec_effective(&mut self) -> u32 {
        let exec = self.load_exec_u64();
        self.mask_exec_for_wave(exec)
    }

    /// Lane mask operand (SGPR pair / VCC / EXEC in wave64, a single SGPR in wave32).
    fn read_lane_mask(&mut self, op: Operand) -> u32 {
        if self.geom.guest_wave32() {
            let lo = self.read_operand_u32(op);
            self.zext64(lo)
        } else {
            self.read_operand_u64(op)
        }
    }

    /// Lane mask held in a scalar destination register (`ty_u64`; `0` for other destinations).
    pub(super) fn read_lane_mask_dst(&mut self, dst: ScalarDst) -> u32 {
        match dst {
            ScalarDst::VccLo => self.load_vcc_u64(),
            ScalarDst::ExecLo => self.load_exec_u64(),
            ScalarDst::Sgpr(s) => {
                let lo = self.read_sgpr(s);
                let hi = if self.geom.guest_wave32() { self.const_u32(0) } else { self.read_sgpr(s + 1) };
                self.pack_u64(lo, hi)
            }
            _ => self.const_u64(0),
        }
    }

    pub(super) fn write_lane_mask(&mut self, dst: ScalarDst, mask64: u32) {
        if self.geom.guest_wave32() {
            let lo = self.u64_lo(mask64);
            self.write_sdst_u32(dst, lo);
        } else {
            self.write_sdst_u64(dst, mask64);
        }
    }

    // ------------------------------------------------------------------------------------
    // Mask reductions
    // ------------------------------------------------------------------------------------

    /// Compare guest `VCC` (`is_vcc`) or `EXEC` against zero with `op_cmp` (`OP_I_EQUAL` for
    /// `VCCZ` / `EXECZ`, `OP_I_NOT_EQUAL` for the `NZ` forms). Wave32 inspects only the low
    /// dword (`vcc_hi` is a general-purpose SGPR there).
    pub(super) fn mask_reg_cmp_zero(&mut self, is_vcc: bool, op_cmp: u16) -> u32 {
        match self.geom {
            WaveGeometry::Narrowed64on32 => {
                let (lo, hi) = if is_vcc { self.load_vcc_pair() } else { self.load_exec_pair() };
                let word = if self.own_half_zero_test() {
                    self.own_half(lo, hi)
                } else {
                    self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi)
                };
                let c0 = self.const_u32(0);
                self.op2(op_cmp, self.ty_bool, word, c0)
            }
            WaveGeometry::Native32 => {
                let lo = if is_vcc {
                    self.load_vcc_u32()
                } else {
                    self.load_exec_u32()
                };
                let c0 = self.const_u32(0);
                self.op2(op_cmp, self.ty_bool, lo, c0)
            }
            WaveGeometry::Native64 if self.split_u32_masks() => {
                let (lo, hi) = if is_vcc {
                    self.load_vcc_pair()
                } else {
                    self.load_exec_pair()
                };
                let both = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
                let c0 = self.const_u32(0);
                self.op2(op_cmp, self.ty_bool, both, c0)
            }
            WaveGeometry::Native64 => {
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

    /// Narrowed: whether the zero test of the instruction being emitted looks only at the own
    /// half (`NarrowReport::masked_zero_tests`).
    pub(super) fn own_half_zero_test(&self) -> bool {
        self.geom == WaveGeometry::Narrowed64on32 && self.narrow_masked_zero_tests.contains(&self.cur_pc)
    }

    /// Narrowed: whether this subgroup runs guest half 1 (lanes 32..63), a subgroup-uniform
    /// `ty_bool` computed once in the entry block from `SubgroupId & 1` (not from
    /// `LocalInvocationIndex`, so the compiler sees a scalar; see the module docs).
    fn narrow_half_hi(&mut self) -> u32 {
        if self.val_half_hi == 0 {
            let sg = self.id();
            self.body.push(inst(OP_LOAD, &[self.ty_u32, sg, self.var_sg_id]));
            let half = self.u32_and_const(sg, 1);
            self.val_half_hi = self.u32_nonzero(half);
        }
        self.val_half_hi
    }

    /// Narrowed: the own-half dword of a 64-bit lane mask.
    fn own_half(&mut self, lo: u32, hi: u32) -> u32 {
        let h = self.narrow_half_hi();
        self.select(self.ty_u32, h, hi, lo)
    }

    /// `(lo, hi) != 0` as a mask reduction (SCC of a 64-bit SALU result).
    pub(super) fn mask_pair_nonzero(&mut self, lo: u32, hi: u32) -> u32 {
        if self.own_half_zero_test() {
            let own = self.own_half(lo, hi);
            return self.u32_nonzero(own);
        }
        let both = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
        self.u32_nonzero(both)
    }

    /// `val64 != 0` (`ty_u64`) as a mask reduction (SCC of a 64-bit SALU result).
    pub(super) fn mask_u64_nonzero(&mut self, val64: u32) -> u32 {
        if self.own_half_zero_test() {
            let lo = self.u64_lo(val64);
            let hi = self.u64_hi(val64);
            let own = self.own_half(lo, hi);
            return self.u32_nonzero(own);
        }
        let c0 = self.const_u64(0);
        let nz = self.id();
        self.body.push(inst(OP_I_NOT_EQUAL, &[self.ty_bool, nz, val64, c0]));
        nz
    }

    /// Narrowed `s_cmp_{eq,lg}_u64` listed as an own-half zero test: compares the own-half
    /// dwords (the other operand is zero). `None` when the compare is an ordinary 64-bit one.
    pub(super) fn own_half_cmp_u64(&mut self, src0: Operand, src1: Operand, eq: bool) -> Option<u32> {
        if !self.own_half_zero_test() {
            return None;
        }
        let (a_lo, a_hi) = self.read_scalar64_pair(src0);
        let (b_lo, b_hi) = self.read_scalar64_pair(src1);
        let a = self.own_half(a_lo, a_hi);
        let b = self.own_half(b_lo, b_hi);
        Some(self.op2(if eq { OP_I_EQUAL } else { OP_I_NOT_EQUAL }, self.ty_bool, a, b))
    }

    /// Number of active guest lanes (`popcount(EXEC)`).
    pub(super) fn exec_popcount(&mut self) -> u32 {
        match self.geom {
            // Only `ds_append` counts lanes, and the narrowing verifier rejects it: the own half.
            WaveGeometry::Narrowed64on32 => {
                let (lo, hi) = self.load_exec_pair();
                let own = self.own_half(lo, hi);
                self.op1(OP_BIT_COUNT, self.ty_u32, own)
            }
            WaveGeometry::Native32 if self.u32_masks() => {
                let lo = self.load_exec_u32();
                self.op1(OP_BIT_COUNT, self.ty_u32, lo)
            }
            WaveGeometry::Native32 | WaveGeometry::Native64 => {
                let exec = self.load_exec_u64();
                let lo = self.u64_lo(exec);
                let hi = self.u64_hi(exec);
                let nlo = self.op1(OP_BIT_COUNT, self.ty_u32, lo);
                let nhi = self.op1(OP_BIT_COUNT, self.ty_u32, hi);
                self.op2(OP_I_ADD, self.ty_u32, nlo, nhi)
            }
        }
    }

    /// Lowest guest lane set in a 64-bit guest mask given as `lo` and a loader for its high
    /// dword (lane 0 when the mask is empty). Wave32 never loads the high dword.
    pub(super) fn first_active_lane(&mut self, lo: u32, load_hi: impl FnOnce(&mut Self) -> u32) -> u32 {
        let c0 = self.const_u32(0);
        let lo_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, lo, c0);
        let lsb_lo = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[lo]);
        match self.geom {
            WaveGeometry::Native32 => self.select(self.ty_u32, lo_nz, lsb_lo, c0),
            // First active lane of the own half (guest lane `32 * half` when it has none).
            WaveGeometry::Narrowed64on32 => {
                let hi = load_hi(self);
                let own = self.own_half(lo, hi);
                let own_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, own, c0);
                let lsb = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[own]);
                let local = self.select(self.ty_u32, own_nz, lsb, c0);
                let h = self.narrow_half_hi();
                let c32 = self.const_u32(32);
                let base = self.select(self.ty_u32, h, c32, c0);
                self.op2(OP_I_ADD, self.ty_u32, local, base)
            }
            WaveGeometry::Native64 => {
                let hi = load_hi(self);
                let c32 = self.const_u32(32);
                let hi_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, hi, c0);
                let lsb_hi = self.glsl(self.ty_u32, GLSL_FIND_ILSB, &[hi]);
                let hi_lane_raw = self.op2(OP_I_ADD, self.ty_u32, lsb_hi, c32);
                let hi_lane = self.select(self.ty_u32, hi_nz, hi_lane_raw, c0);
                self.select(self.ty_u32, lo_nz, lsb_lo, hi_lane)
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // Lane id, lane bit and lane-active test
    // ------------------------------------------------------------------------------------

    /// Load the guest lane id (`val_lane_id`) of a multi-lane stage and, for Wave64 under fast
    /// codegen, the entry-hoisted `val_lane_bit_mask` / `val_lane_in_hi` half-selection pair.
    pub(super) fn emit_guest_lane_id(&mut self) {
        match self.geom {
            WaveGeometry::Native64 | WaveGeometry::Native32 => {
                // Guest lane = `SubgroupLocalInvocationId`.
                self.val_lane_id = self.id();
                self.body.push(inst(
                    OP_LOAD,
                    &[self.ty_u32, self.val_lane_id, self.var_sg_lid],
                ));
            }
            WaveGeometry::Narrowed64on32 => {
                // Guest lane = `LocalInvocationIndex & 63` (guest waves are 64 consecutive
                // invocations of the workgroup).
                let idx = self.id();
                self.body.push(inst(OP_LOAD, &[self.ty_u32, idx, self.var_lidx]));
                self.val_lane_id = self.u32_and_const(idx, 63);
            }
        }
        match self.geom {
            WaveGeometry::Native64 if self.fast_codegen => {
                let c1 = self.const_u32(1);
                let c32 = self.const_u32(32);
                let bit_pos = self.u32_and_const(self.val_lane_id, 31);
                self.val_lane_bit_mask =
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, bit_pos);
                self.val_lane_in_hi =
                    self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, self.val_lane_id, c32);
            }
            WaveGeometry::Narrowed64on32 if self.fast_codegen => {
                let c1 = self.const_u32(1);
                let bit_pos = self.u32_and_const(self.val_lane_id, 31);
                self.val_lane_bit_mask =
                    self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, c1, bit_pos);
                // `lane >= 32` is the subgroup's half.
                self.val_lane_in_hi = self.narrow_half_hi();
            }
            WaveGeometry::Native64 | WaveGeometry::Native32 | WaveGeometry::Narrowed64on32 => {}
        }
    }

    /// Guest workgroup info SGPR value: `{first_wave[31], index of this wave in the group,
    /// waves_in_group[5:0]}` computed from `LocalInvocationId` (`lid_vec`).
    ///
    /// Guest wave id and count follow the guest ABI's wave size (`ShaderAbi::wave32`), which
    /// is what the guest program decodes; every geometry presents the same launch values.
    pub(super) fn guest_workgroup_info(&mut self, abi: &ShaderAbi, lid_vec: u32) -> u32 {
        let extract = |b: &mut Self, vec: u32, k: u32| {
            let r = b.id();
            b.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[b.ty_u32, r, vec, k]));
            r
        };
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
        self.op2(OP_BITWISE_OR, self.ty_u32, base, field)
    }

    /// Launch `EXEC` as `(exec0, exec0_hi)` in this geometry's representation (`exec0_hi` is
    /// only meaningful under [`Self::pair_u32_masks`]). R7: a quad-mode fragment starts with
    /// helpers disabled, as the hardware does. Multi-lane compute starts with the subgroup's
    /// real active-lane mask (so partial waves such as `[1, 1, 1]` or `[16, 1, 1]` do not set
    /// non-existent EXEC bits).
    pub(super) fn initial_exec(&mut self, c0: u32, c_all_lanes: u32) -> (u32, u32) {
        if self.geom == WaveGeometry::Narrowed64on32 {
            // The half selector every narrowed ballot uses, defined in the entry block.
            self.narrow_half_hi();
        }
        if self.u32_masks() {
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
        }
    }

    /// Store the launch `EXEC` computed by [`Self::initial_exec`].
    pub(super) fn store_initial_exec(&mut self, exec0: u32, exec0_hi: u32) {
        self.store_var(self.var_exec, exec0);
        if self.pair_u32_masks() {
            self.store_var(self.var_exec_hi, exec0_hi);
        }
    }

    /// Lane-active test of the launch `EXEC` (quad-mode fragments).
    pub(super) fn initial_lane_active(&mut self, exec0: u32, exec0_hi: u32) -> u32 {
        if self.u32_masks() {
            self.lane_bit_u32(exec0)
        } else if self.split_u32_masks() {
            self.lane_bit_pair(exec0, exec0_hi)
        } else {
            self.compute_lane_active_from_exec(exec0)
        }
    }

    /// Evaluate whether the current lane is active in `EXEC`.
    pub(super) fn emit_lane_active(&mut self) -> u32 {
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

    /// Pure 32-bit lane-bit test for Wave32 masks (`((mask32 >> lane_id) & 1) != 0`), avoiding
    /// all `u64` / `OpUConvert` round-trips.
    fn lane_bit_u32(&mut self, mask32: u32) -> u32 {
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

    /// Whether guest lane `src_lane` (any invocation's choice, `< 64`) is set in `EXEC`.
    pub(super) fn exec_lane_bit_at(&mut self, src_lane: u32) -> u32 {
        match self.geom {
            WaveGeometry::Native32 if self.u32_masks() => {
                let exec32 = self.load_exec_u32();
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, exec32, src_lane);
                let bit = self.u32_and_const(sh, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            }
            // `src_lane` is a guest lane of the own half (row-local sources only).
            WaveGeometry::Native32 | WaveGeometry::Native64 | WaveGeometry::Narrowed64on32
                if self.split_u32_masks() =>
            {
                let (lo, hi) = self.load_exec_pair();
                let c32 = self.const_u32(32);
                let in_hi = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, src_lane, c32);
                let word = self.select(self.ty_u32, in_hi, hi, lo);
                let bit_pos = self.u32_and_const(src_lane, 31);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, word, bit_pos);
                let bit = self.u32_and_const(sh, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            }
            WaveGeometry::Native32 | WaveGeometry::Native64 | WaveGeometry::Narrowed64on32 => {
                let exec = self.load_exec_u64();
                let src64 = self.zext64(src_lane);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, exec, src64);
                let c1 = self.const_u64(1);
                let bit = self.op2(OP_BITWISE_AND, self.ty_u64, sh, c1);
                let c0 = self.const_u64(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            }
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
    fn lane_bit_pair(&mut self, lo: u32, hi: u32) -> u32 {
        if self.fast_codegen && self.single_lane {
            let bit = self.u32_and_const(lo, 1);
            let c0 = self.const_u32(0);
            return self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0);
        }
        match self.geom {
            WaveGeometry::Native32 => self.lane_bit_u32(lo),
            // Guest lane id + half select (a narrowed subgroup's own dword holds its bits).
            WaveGeometry::Native64 | WaveGeometry::Narrowed64on32
                if self.fast_codegen && self.val_lane_bit_mask != 0 =>
            {
                let word = self.select(self.ty_u32, self.val_lane_in_hi, hi, lo);
                let masked = self.op2(OP_BITWISE_AND, self.ty_u32, word, self.val_lane_bit_mask);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, masked, c0)
            }
            WaveGeometry::Native64 | WaveGeometry::Narrowed64on32 => {
                let mask64 = self.pack_u64(lo, hi);
                self.lane_bit(mask64)
            }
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
    pub(super) fn lane_bit(&mut self, mask64: u32) -> u32 {
        if self.fast_codegen && self.single_lane {
            let lo = self.u64_lo(mask64);
            let bit = self.u32_and_const(lo, 1);
            let c0 = self.const_u32(0);
            return self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0);
        }
        match self.geom {
            WaveGeometry::Native32 if self.fast_codegen && self.lifted_bvh64_by_block.is_empty() => {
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
            }
            WaveGeometry::Native32 if self.fast_codegen => {
                let lo = self.u64_lo(mask64);
                let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lo, self.val_lane_id);
                let bit = self.u32_and_const(shifted, 1);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            }
            WaveGeometry::Native64 | WaveGeometry::Narrowed64on32
                if self.fast_codegen && self.val_lane_bit_mask != 0 =>
            {
                let lo = self.u64_lo(mask64);
                let hi = self.u64_hi(mask64);
                let word = self.select(self.ty_u32, self.val_lane_in_hi, hi, lo);
                let masked = self.op2(OP_BITWISE_AND, self.ty_u32, word, self.val_lane_bit_mask);
                let c0 = self.const_u32(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, masked, c0)
            }
            WaveGeometry::Native32 | WaveGeometry::Native64 | WaveGeometry::Narrowed64on32 => {
                let lane64 = self.zext64(self.val_lane_id);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, mask64, lane64);
                let c1 = self.const_u64(1);
                let bit = self.op2(OP_BITWISE_AND, self.ty_u64, sh, c1);
                let c0 = self.const_u64(0);
                self.op2(OP_I_NOT_EQUAL, self.ty_bool, bit, c0)
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // Ballots
    // ------------------------------------------------------------------------------------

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

    /// 64-bit guest-mask ballot of `pred` as `(lo, hi)` `ty_u32` halves from a subgroup
    /// ballot `ballot` (upper 32 bits zero in Wave32).
    fn ballot_halves(&mut self, ballot: u32) -> (u32, u32) {
        let lo = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, lo, ballot, 0]));
        let hi = match self.geom {
            WaveGeometry::Native32 => self.const_u32(0),
            WaveGeometry::Native64 => {
                let h = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, h, ballot, 1]));
                h
            }
            // The subgroup's 32 bits are the own half's guest lanes; the other dword is 0.
            WaveGeometry::Narrowed64on32 => {
                let half = self.narrow_half_hi();
                let c0 = self.const_u32(0);
                let own_lo = self.select(self.ty_u32, half, c0, lo);
                let own_hi = self.select(self.ty_u32, half, lo, c0);
                return (own_lo, own_hi);
            }
        };
        (lo, hi)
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
        self.ballot_halves(ballot)
    }

    /// 64-bit ballot of `pred` over the subgroup (upper 32 bits zero in wave32).
    pub(super) fn ballot_mask(&mut self, pred: u32) -> u32 {
        let (lo, hi) = self.ballot_mask_pair(pred);
        self.pack_u64(lo, hi)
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

    /// Ballot `result` over the active lanes into `dst`, or AND it into EXEC for `cmpx`.
    pub(super) fn write_cmp_mask(&mut self, cmpx: bool, dst: ScalarDst, result: u32) {
        let active = self.emit_lane_active();
        let pred = self.op2(OP_LOGICAL_AND, self.ty_bool, active, result);
        if self.u32_masks() {
            let mask32 = self.ballot_mask_u32(pred);
            if cmpx {
                self.set_exec_u32(mask32);
            } else {
                self.write_sdst_u32(dst, mask32);
            }
            return;
        }
        if self.split_u32_masks() {
            let (lo, hi) = self.ballot_mask_pair(pred);
            if cmpx {
                // The ballot already excludes inactive lanes, so it is the new EXEC.
                self.set_exec_pair(lo, hi);
            } else {
                self.write_scalar64_pair(dst, lo, hi);
            }
            return;
        }
        let mask = self.ballot_mask(pred);
        if cmpx {
            // The ballot already excludes inactive lanes, so it is the new EXEC.
            self.set_exec(mask);
        } else {
            self.write_lane_mask(dst, mask);
        }
    }

    /// Whether `pred` holds on any invocation of the guest wave.
    pub(super) fn wave_any(&mut self, pred: u32) -> u32 {
        match self.geom {
            // Narrowed: only lifted HW-RT loops vote, and those modules are never narrowed.
            WaveGeometry::Native64 | WaveGeometry::Native32 | WaveGeometry::Narrowed64on32 => {
                let c_sg = self.const_u32(SCOPE_SUBGROUP);
                let r = self.id();
                self.body.push(inst(OP_GROUP_NON_UNIFORM_ANY, &[self.ty_bool, r, c_sg, pred]));
                r
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // Broadcasts and shuffles
    // ------------------------------------------------------------------------------------

    /// Prove subgroup uniformity of a `u32` value via `OpGroupNonUniformBroadcastFirst` under
    /// `fast_codegen` in multi-lane stages (Compute and Mesh) outside lifted RT callbacks.
    /// Returns `val` unchanged otherwise.
    pub(super) fn subgroup_broadcast_first_u32(&mut self, val: u32) -> u32 {
        match self.geom {
            // Guest wave = subgroup: the subgroup's first invocation is in the same guest wave.
            // Narrowed: the value is uniform over the own half, which is the subgroup.
            WaveGeometry::Native64 | WaveGeometry::Native32 | WaveGeometry::Narrowed64on32 => {}
        }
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

    /// `v_readfirstlane_b32`: `val` of the lowest active guest lane in `EXEC` (lane 0 when
    /// `EXEC == 0`).
    pub(super) fn readfirstlane(&mut self, val: u32) -> u32 {
        match self.geom {
            // Guest wave = subgroup, so the subgroup's first active invocation is the guest's.
            // Narrowed: the verifier admits only a uniform value (any own lane) or a waterfall
            // (the first active own lane).
            WaveGeometry::Native64 | WaveGeometry::Native32 | WaveGeometry::Narrowed64on32 => {}
        }
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        if self.fast_codegen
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
            let first_lane = self.first_active_lane(lo, |s| {
                if s.split_u32_masks() {
                    s.load_var_u32(s.var_exec_hi)
                } else {
                    let exec = s.load_exec_u64();
                    s.u64_hi(exec)
                }
            });
            // `first_lane` is computed purely from wave-uniform `EXEC` outside lifted
            // RT callbacks, so `OpGroupNonUniformBroadcast` preserves subgroup
            // uniformity (lowering to `v_readlane_b32 sDst, vVal, sFirstLane`).
            let first_lane = match self.geom {
                // Guest lane = subgroup lane.
                WaveGeometry::Native64 | WaveGeometry::Native32 => first_lane,
                WaveGeometry::Narrowed64on32 => self.u32_and_const(first_lane, 31),
            };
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
        }
    }

    /// `v_readlane_b32`: `val` of guest lane `lane_sel` (masked to the guest wave). A
    /// wave-uniform `lane_sel` (`lane_uniform`) lowers to `OpGroupNonUniformBroadcast` under
    /// fast codegen; otherwise a shuffle.
    pub(super) fn readlane(&mut self, val: u32, lane_sel: u32, lane_uniform: bool) -> u32 {
        let select_mask = match self.geom {
            // Guest lane = subgroup lane.
            WaveGeometry::Native64 | WaveGeometry::Native32 => self.geom.guest_lane_select_mask(),
            // An own-half lane (the verifier admits only uniform sources): `lane & 31`.
            WaveGeometry::Narrowed64on32 => 31,
        };
        let c_mask = self.const_u32(select_mask);
        let lane = self.id();
        self.body
            .push(inst(OP_BITWISE_AND, &[self.ty_u32, lane, lane_sel, c_mask]));
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let op_bc = if self.fast_codegen
            && !self.single_lane
            && !self.in_lifted_callback
            && lane_uniform
        {
            OP_GROUP_NON_UNIFORM_BROADCAST
        } else {
            OP_GROUP_NON_UNIFORM_SHUFFLE
        };
        let res = self.id();
        self.body.push(inst(
            op_bc,
            &[self.ty_u32, res, c_sg, val, lane],
        ));
        res
    }

    /// `ds_bpermute_b32`: `val` of guest lane `dword_index & 63`. Must run in uniform control
    /// flow so inactive lanes still supply their VGPR data.
    pub(super) fn bpermute(&mut self, val: u32, dword_index: u32) -> u32 {
        match self.geom {
            WaveGeometry::Native64 | WaveGeometry::Native32 | WaveGeometry::Narrowed64on32 => {
                let c63 = self.const_u32(63);
                let lane = self.id();
                self.body
                    .push(inst(OP_BITWISE_AND, &[self.ty_u32, lane, dword_index, c63]));
                self.shuffle(val, lane)
            }
        }
    }

    /// `val` of guest lane `lane` (each invocation picks its own source lane).
    pub(super) fn shuffle(&mut self, val: u32, lane: u32) -> u32 {
        let lane = match self.geom {
            // Guest lane = subgroup lane.
            WaveGeometry::Native64 | WaveGeometry::Native32 => lane,
            // Row-local sources stay in the own half: subgroup lane `lane & 31`.
            WaveGeometry::Narrowed64on32 => self.u32_and_const(lane, 31),
        };
        let c_sg = self.const_u32(SCOPE_SUBGROUP);
        let r = self.id();
        self.body.push(inst(
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            &[self.ty_u32, r, c_sg, val, lane],
        ));
        r
    }
}
