//! Hardware shader ABI decoded from `COMPUTE_PGM_RSRC1/2` (`SPI_SHADER_PGM_RSRC1/2_*`).
//!
//! Field positions follow LLVM `SIDefines.h` (`S_00B848_*` = RSRC1, `S_00B84C_*` = compute
//! RSRC2) and the granule rules of LLVM `AMDGPUUsage.rst` (GFX10: VGPR blocks of 4 (wave64)
//! or 8 (wave32), SGPR field reserved with a fixed allocation, LDS in 128-dword units).
//! The initial SGPR order after user SGPRs is the AMDHSA order: work-group id X, Y, Z,
//! work-group info, scratch wave offset (each only when enabled).

/// Maximum user SGPRs a compute dispatch can preload (`COMPUTE_USER_DATA_0..15`).
pub const MAX_ABI_USER_SGPRS: usize = 16;

/// Addressable SGPRs `s0..s105` on GFX10 (the SGPR count field is reserved; the hardware
/// always allocates the full SGPR file).
const GFX10_ADDRESSABLE_SGPRS: u8 = 106;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Pixel,
    /// RDNA 2 NGG primitive shader (the merged ES/GS slot) lowered to a `MeshEXT` workgroup of
    /// 128 invocations = 2 x wave64 (`m6_ngg_geometry_spec.md` section 5).
    Mesh,
}

/// Invocations of a mesh workgroup (2 x wave64): one vertex and one primitive per lane.
pub const MESH_LOCAL_SIZE: u32 = 128;
/// First hardware SGPR of the mesh stage's user data: user SGPR `k` of the merged GS stage is
/// `s(k + 8)` and the root parameters start at user SGPR 8, so push-constant user slot `j`
/// seeds `s(16 + j)` (`m6_p3a1_results.md` section 4.3).
pub const MESH_USER_SGPR_BASE: u8 = 16;
/// First hardware SGPR of a pixel shader paired with an NGG/mesh stage: `pack_mesh_user_sgprs`
/// places root data and heap bases from push-constant user slot 0, while the hardware pixel
/// stage receives those same root parameters from `s8` onward (`ROOT_SGPR_BASE = 8`), so
/// push-constant user slot `j` seeds `s(8 + j)` (`s8..s23`).
pub const MESH_PS_USER_SGPR_BASE: u8 = 8;
/// Workgroup memory a mesh shader's LDS array may take: the device's 32 KiB
/// `maxMeshSharedMemorySize` minus what the lowering adds (allocation word, phase counters).
pub const MESH_LDS_LIMIT_BYTES: u32 = 32_768 - 256;

impl ShaderStage {
    /// Stages that run one RDNA 2 wave per subgroup (lanes are invocations of a workgroup).
    pub fn is_multi_lane(self) -> bool {
        matches!(self, ShaderStage::Compute | ShaderStage::Mesh)
    }
}

/// `FLOAT_MODE` (`RSRC1[19:12]`): round modes `0` = nearest-even .. `3` = toward zero;
/// denorm modes `0` = flush in+out, `1` = flush out, `2` = flush in, `3` = preserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatMode {
    pub round_f32: u8,
    pub round_f16_f64: u8,
    pub denorm_f32: u8,
    pub denorm_f16_f64: u8,
}

impl FloatMode {
    pub fn from_bits(bits: u8) -> Self {
        Self {
            round_f32: bits & 3,
            round_f16_f64: (bits >> 2) & 3,
            denorm_f32: (bits >> 4) & 3,
            denorm_f16_f64: (bits >> 6) & 3,
        }
    }

    pub fn to_bits(self) -> u8 {
        (self.round_f32 & 3)
            | ((self.round_f16_f64 & 3) << 2)
            | ((self.denorm_f32 & 3) << 4)
            | ((self.denorm_f16_f64 & 3) << 6)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderAbi {
    pub stage: ShaderStage,
    pub wave32: bool,
    /// Allocated VGPRs per lane (`(RSRC1[5:0] + 1) * granule`).
    pub vgpr_count: u16,
    /// Addressable SGPRs (fixed on GFX10).
    pub sgpr_count: u8,
    pub float_mode: FloatMode,
    pub dx10_clamp: bool,
    pub ieee_mode: bool,
    /// `RSRC2[5:1]`.
    pub user_sgpr_count: u8,
    /// First hardware SGPR seeded from push-constant `user_sgprs[0]` (`0` for compute/VS/VS-PS;
    /// [`MESH_PS_USER_SGPR_BASE`] = `8` for pixel shaders paired with a mesh stage).
    pub user_sgpr_base: u8,
    /// Compute only (`RSRC2[0]`): a scratch wave-offset SGPR follows the system SGPRs.
    pub scratch_en: bool,
    /// Compute only (`RSRC2[7]`, `[8]`, `[9]`).
    pub tgid_x_en: bool,
    pub tgid_y_en: bool,
    pub tgid_z_en: bool,
    /// Compute only (`RSRC2[10]`): work-group info SGPR follows the work-group ids.
    pub tg_size_en: bool,
    /// Compute only (`RSRC2[12:11]`): `0` = x, `1` = xy, `2` = xyz work-item id VGPRs.
    pub tidig_comp_cnt: u8,
    /// Compute only (`RSRC2[23:15] * 512`).
    pub lds_bytes: u32,
    /// Pixel only: `SPI_PS_INPUT_ENA` (which system values are preloaded into VGPRs, in
    /// hardware order). `0` = unknown; nothing but the user SGPRs is seeded then.
    pub ps_input_ena: u32,
    /// Optional explicit wave-size flag from the hardware pipeline packet (e.g.
    /// `SPI_PS_IN_CONTROL.PS_W32_EN` bit 15). `Some(true)` forces Wave32, `Some(false)` forces
    /// Wave64 (disabling the single-lane code heuristic), and `None` keeps the heuristic fallback
    /// for stream/classic PSOs without a packet.
    pub explicit_wave32: Option<bool>,
    /// Pixel only: `SPI_SHADER_COL_FORMAT` (4-bit export format per MRT `0..7`; `0` = unset /
    /// default `FP16_ABGR` for `compr` and identity channels for non-`compr`; m6 p3m14b C4).
    pub ps_col_format: u32,
    /// Pixel only: `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8). When `true`, `exp mrtz`
    /// component Z (`en` bit 2, `vsrc[2]`) exports `BuiltIn SampleMask[0]` (m6 p3m14b C5).
    pub ps_mask_export: bool,
}

/// AMD GFX10 `SPI_SHADER_EX_FORMAT` codes (`V_028714_SPI_SHADER_*`, 4 bits per MRT).
pub const SPI_SHADER_ZERO: u8 = 0;
pub const SPI_SHADER_32_R: u8 = 1;
pub const SPI_SHADER_32_GR: u8 = 2;
pub const SPI_SHADER_32_AR: u8 = 3;
pub const SPI_SHADER_FP16_ABGR: u8 = 4;
pub const SPI_SHADER_UNORM16_ABGR: u8 = 5;
pub const SPI_SHADER_SNORM16_ABGR: u8 = 6;
pub const SPI_SHADER_UINT16_ABGR: u8 = 7;
pub const SPI_SHADER_SINT16_ABGR: u8 = 8;
pub const SPI_SHADER_32_ABGR: u8 = 9;

/// Returns `true` if any MRT nibble in `SPI_SHADER_COL_FORMAT` requires non-default export
/// decoding (`32_AR`, `UNORM16`, `SNORM16`, `UINT16`, or `SINT16`). Standard `FP16_ABGR`,
/// `32_R`, `32_GR`, `32_ABGR`, and `ZERO` produce identical SPIR-V to `0`.
pub fn col_format_needs_special_export(col_format: u32) -> bool {
    for mrt in 0..8u32 {
        let fmt = ((col_format >> (4 * mrt)) & 0xF) as u8;
        if matches!(
            fmt,
            SPI_SHADER_32_AR
                | SPI_SHADER_UNORM16_ABGR
                | SPI_SHADER_SNORM16_ABGR
                | SPI_SHADER_UINT16_ABGR
                | SPI_SHADER_SINT16_ABGR
        ) {
            return true;
        }
    }
    false
}

/// One pixel-shader system value preloaded into VGPRs at wave launch (`SPI_PS_INPUT_ENA`
/// bit order, see LLVM `SIDefines.h` / Mesa `sid.h` `S_0286CC_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsInput {
    PerspSample,
    PerspCenter,
    PerspCentroid,
    PerspPullModel,
    LinearSample,
    LinearCenter,
    LinearCentroid,
    LineStipple,
    PosX,
    PosY,
    PosZ,
    PosW,
    FrontFace,
    Ancillary,
    SampleCoverage,
    PosFixedPt,
}

impl PsInput {
    const ORDER: [PsInput; 16] = [
        PsInput::PerspSample,
        PsInput::PerspCenter,
        PsInput::PerspCentroid,
        PsInput::PerspPullModel,
        PsInput::LinearSample,
        PsInput::LinearCenter,
        PsInput::LinearCentroid,
        PsInput::LineStipple,
        PsInput::PosX,
        PsInput::PosY,
        PsInput::PosZ,
        PsInput::PosW,
        PsInput::FrontFace,
        PsInput::Ancillary,
        PsInput::SampleCoverage,
        PsInput::PosFixedPt,
    ];

    /// VGPRs occupied by this input (barycentric pairs take two, the pull model three).
    pub fn vgprs(self) -> u8 {
        match self {
            PsInput::PerspSample
            | PsInput::PerspCenter
            | PsInput::PerspCentroid
            | PsInput::LinearSample
            | PsInput::LinearCenter
            | PsInput::LinearCentroid => 2,
            PsInput::PerspPullModel => 3,
            _ => 1,
        }
    }
}

impl ShaderAbi {
    /// Decode an RDNA 2 `PGM_RSRC1` / `PGM_RSRC2` pair.
    ///
    /// RSRC1 fields are common to all stages. For `Vertex` / `Pixel` only `USER_SGPR`
    /// (`RSRC2[5:1]`, the compute position) is taken from RSRC2: the stage-specific graphics
    /// RSRC2 bits are not decoded and the compute-only fields are reported as disabled.
    pub fn from_pgm_rsrc(stage: ShaderStage, rsrc1: u32, rsrc2: u32, wave32: bool) -> ShaderAbi {
        let bit = |reg: u32, n: u32| (reg >> n) & 1 != 0;
        let granule: u16 = if wave32 { 8 } else { 4 };
        let compute = stage == ShaderStage::Compute;
        ShaderAbi {
            stage,
            wave32,
            vgpr_count: ((rsrc1 & 0x3F) as u16 + 1) * granule,
            sgpr_count: GFX10_ADDRESSABLE_SGPRS,
            float_mode: FloatMode::from_bits(((rsrc1 >> 12) & 0xFF) as u8),
            dx10_clamp: bit(rsrc1, 21),
            ieee_mode: bit(rsrc1, 23),
            user_sgpr_count: ((rsrc2 >> 1) & 0x1F) as u8,
            user_sgpr_base: 0,
            scratch_en: compute && bit(rsrc2, 0),
            tgid_x_en: compute && bit(rsrc2, 7),
            tgid_y_en: compute && bit(rsrc2, 8),
            tgid_z_en: compute && bit(rsrc2, 9),
            tg_size_en: compute && bit(rsrc2, 10),
            tidig_comp_cnt: if compute {
                ((rsrc2 >> 11) & 3) as u8
            } else {
                0
            },
            lds_bytes: if compute {
                ((rsrc2 >> 15) & 0x1FF) * 512
            } else {
                0
            },
            ps_input_ena: 0,
            explicit_wave32: None,
            ps_col_format: 0,
            ps_mask_export: false,
        }
    }

    /// Attach the pixel shader's `SPI_PS_INPUT_ENA` register value.
    pub fn with_ps_input_ena(mut self, spi_ps_input_ena: u32) -> ShaderAbi {
        self.ps_input_ena = spi_ps_input_ena & 0xFFFF;
        self
    }

    /// Attach the pixel shader's `SPI_SHADER_COL_FORMAT` register value (4 bits per MRT).
    pub fn with_ps_col_format(mut self, spi_shader_col_format: u32) -> ShaderAbi {
        self.ps_col_format = spi_shader_col_format;
        self
    }

    /// Attach `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8) for `mrtz` sample-mask export.
    pub fn with_ps_mask_export(mut self, enable: bool) -> ShaderAbi {
        self.ps_mask_export = enable;
        self
    }

    /// Export format nibble for MRT `n` (`0..=7`) from `SPI_SHADER_COL_FORMAT`.
    pub fn mrt_col_format(&self, mrt: u8) -> u8 {
        if mrt >= 8 {
            0
        } else {
            ((self.ps_col_format >> (4 * mrt)) & 0xF) as u8
        }
    }

    /// Attach an explicit hardware wave-size bit (e.g. `SPI_PS_IN_CONTROL.PS_W32_EN`).
    /// `Some(w32)` overrides the single-lane code heuristic; `None` keeps the fallback.
    pub fn with_explicit_wave32(mut self, wave32: Option<bool>) -> ShaderAbi {
        self.explicit_wave32 = wave32;
        if let Some(w32) = wave32 {
            self.wave32 = w32;
        }
        self
    }

    /// Shift the hardware SGPR base seeded from push-constant `user_sgprs[0..user_sgpr_count]`.
    pub fn with_user_sgpr_base(mut self, base: u8) -> ShaderAbi {
        self.user_sgpr_base = base;
        self
    }

    /// Pixel-shader system values in VGPR order: `(input, first VGPR)`.
    pub fn ps_input_layout(&self) -> Vec<(PsInput, u8)> {
        let mut out = Vec::new();
        if self.stage != ShaderStage::Pixel {
            return out;
        }
        let mut next = 0u8;
        for (bit, input) in PsInput::ORDER.into_iter().enumerate() {
            if (self.ps_input_ena >> bit) & 1 != 0 {
                out.push((input, next));
                next += input.vgprs();
            }
        }
        out
    }

    fn tgid_enabled(&self) -> [bool; 3] {
        [self.tgid_x_en, self.tgid_y_en, self.tgid_z_en]
    }

    /// SGPR holding the work-group id of dimension `dim` (0 = X), if enabled.
    pub fn workgroup_id_sgpr(&self, dim: usize) -> Option<u8> {
        let en = self.tgid_enabled();
        if dim >= 3 || !en[dim] {
            return None;
        }
        Some(self.user_sgpr_count + en[..dim].iter().filter(|&&e| e).count() as u8)
    }

    fn after_tgids(&self) -> u8 {
        self.user_sgpr_count + self.tgid_enabled().iter().filter(|&&e| e).count() as u8
    }

    /// SGPR holding `{first_wave[31], wave index in the group, waves_in_group[5:0]}`; the
    /// wave index is at `[11:6]` for wave64 programs and `[24:20]` for wave32 ones.
    pub fn workgroup_info_sgpr(&self) -> Option<u8> {
        self.tg_size_en.then(|| self.after_tgids())
    }

    /// SGPR holding the private-segment (scratch) wave offset.
    pub fn scratch_offset_sgpr(&self) -> Option<u8> {
        self.scratch_en
            .then(|| self.after_tgids() + u8::from(self.tg_size_en))
    }

    /// One past the last SGPR initialised by the hardware at wave launch.
    pub fn system_sgpr_end(&self) -> u8 {
        self.after_tgids() + u8::from(self.tg_size_en) + u8::from(self.scratch_en)
    }

    /// Work-item id VGPRs initialised at launch (`v0` = x, `v1` = y, `v2` = z).
    pub fn workitem_id_vgprs(&self) -> u8 {
        match self.stage {
            ShaderStage::Compute => self.tidig_comp_cnt.min(2) + 1,
            ShaderStage::Vertex | ShaderStage::Pixel | ShaderStage::Mesh => 0,
        }
    }

    pub fn wave_size(&self) -> u32 {
        if self.wave32 { 32 } else { 64 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_compute_rsrc_fields_and_system_sgpr_layout() {
        // VGPRS=3, FLOAT_MODE=0xF0 (denorm preserve f32+f16/f64), DX10_CLAMP, IEEE_MODE.
        let rsrc1 = 3 | (0xF0 << 12) | (1 << 21) | (1 << 23);
        // USER_SGPR=4, TGID_X/Y/Z, TG_SIZE_EN, TIDIG_COMP_CNT=2, LDS_SIZE=8 (4 KiB).
        let rsrc2 = (4 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (2 << 11) | (8 << 15);
        let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, rsrc1, rsrc2, false);
        assert_eq!(abi.vgpr_count, 16);
        assert_eq!(abi.sgpr_count, 106);
        assert_eq!(abi.float_mode.denorm_f32, 3);
        assert_eq!(abi.float_mode.denorm_f16_f64, 3);
        assert_eq!(abi.float_mode.round_f32, 0);
        assert_eq!(abi.float_mode.to_bits(), 0xF0);
        assert!(abi.dx10_clamp && abi.ieee_mode);
        assert_eq!(abi.user_sgpr_count, 4);
        assert_eq!(abi.tidig_comp_cnt, 2);
        assert_eq!(abi.lds_bytes, 4096);
        assert_eq!(abi.workgroup_id_sgpr(0), Some(4));
        assert_eq!(abi.workgroup_id_sgpr(1), Some(5));
        assert_eq!(abi.workgroup_id_sgpr(2), Some(6));
        assert_eq!(abi.workgroup_info_sgpr(), Some(7));
        assert_eq!(abi.scratch_offset_sgpr(), None);
        assert_eq!(abi.system_sgpr_end(), 8);
        assert_eq!(abi.workitem_id_vgprs(), 3);
        assert_eq!(
            ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, rsrc1, rsrc2, true).vgpr_count,
            32
        );
    }

    #[test]
    fn sparse_tgid_and_scratch_positions() {
        // USER_SGPR=2, SCRATCH_EN, only TGID_Y.
        let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, (2 << 1) | 1 | (1 << 8), false);
        assert_eq!(abi.workgroup_id_sgpr(0), None);
        assert_eq!(abi.workgroup_id_sgpr(1), Some(2));
        assert_eq!(abi.workgroup_id_sgpr(2), None);
        assert_eq!(abi.scratch_offset_sgpr(), Some(3));
        assert_eq!(abi.system_sgpr_end(), 4);
        assert_eq!(abi.workitem_id_vgprs(), 1);
    }

    #[test]
    fn graphics_stages_ignore_compute_only_rsrc2_fields() {
        let rsrc2 = (5 << 1) | (1 << 7) | (2 << 11) | (8 << 15);
        let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0x3F, rsrc2, false);
        assert_eq!(abi.vgpr_count, 256);
        assert_eq!(abi.user_sgpr_count, 5);
        assert!(!abi.tgid_x_en);
        assert_eq!(abi.tidig_comp_cnt, 0);
        assert_eq!(abi.lds_bytes, 0);
        assert_eq!(abi.system_sgpr_end(), 5);
        assert_eq!(abi.workitem_id_vgprs(), 0);
        assert!(abi.ps_input_layout().is_empty());
    }

    #[test]
    fn pixel_system_values_follow_spi_ps_input_ena_order() {
        // PERSP_CENTER | POS_X | POS_Y | FRONT_FACE
        let ena = (1 << 1) | (1 << 8) | (1 << 9) | (1 << 12);
        let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 0, false).with_ps_input_ena(ena);
        assert_eq!(
            abi.ps_input_layout(),
            vec![
                (PsInput::PerspCenter, 0),
                (PsInput::PosX, 2),
                (PsInput::PosY, 3),
                (PsInput::FrontFace, 4),
            ]
        );
        // The input enables are meaningless outside the pixel stage.
        let vs = ShaderAbi::from_pgm_rsrc(ShaderStage::Vertex, 0, 0, false).with_ps_input_ena(ena);
        assert!(vs.ps_input_layout().is_empty());
    }
}
