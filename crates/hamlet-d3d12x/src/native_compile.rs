//! RDNA 2 -> SPIR-V compile entry points and their options (ABI, work-group size, LDS).
//!
//! This is the only file of this crate the compiler id hashes (`build.rs`, with the
//! `hamlet-rdna`, `hamlet-ir` and `hamlet-spv` sources): a change here changes the emitted
//! SPIR-V, so it starts a new on-disk SPIR-V pack. Before m6 p3g the id hashed all of `gpu.rs`,
//! and an edit to unrelated code there (texture tracking, slot encodings) emptied the cache.

/// User SGPRs every compiled stage is seeded with (`ShaderAbi::from_pgm_rsrc(.., 16 << 1, ..)`).
pub const USER_SGPRS: u32 = 16;

/// Dispatch registers of a native compute pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputeRegs {
    pub rsrc1: u32,
    pub rsrc2: u32,
    /// `COMPUTE_NUM_THREAD_X/Y/Z`.
    pub threads: [u32; 3],
    /// Wave32 program (bit 20 of the `+0x10` word, see [`ComputeRegs::from_packet`]).
    pub wave32: bool,
}

impl ComputeRegs {
    /// Decode the deserialized compute packet. **Measured** layout (milestone 6 phase 2A, the
    /// three compute PSOs the title dispatches; not documented): `+0x0C` thread X and Y as two
    /// `u16`, `+0x10` thread Z, `+0x14` `COMPUTE_PGM_RSRC1`, `+0x18` `COMPUTE_PGM_RSRC2`.
    /// Checked against the code: `RSRC2.USER_SGPR = 6` and `TGID_X/Y/Z` put the work-group ids
    /// in s6..s8 (the shaders read s6/s7 with `v_lshl_add_u32 v, s6, 3, v0` for an 8x8 group),
    /// and a 128x1x1 shader enables only `TGID_X` and one work-item id VGPR.
    ///
    /// `+0x10` holds thread Z in its low 16 bits; bit 20 marks a **wave32** program (m6 p3c,
    /// measured in run `c3`: all 560 compute PSOs with `0x0010_000N` there were wave32 by their
    /// code, 505 using only 32-bit EXEC operations and none only 64-bit ones; of the 467 with
    /// `0x0000_000N`, 312 were wave64-only and 1 wave32-only). Reading the whole word as Z
    /// rejected every wave32 PSO (992,392 dispatches skipped in `c3`). Other high bits are
    /// not decoded and reject the packet.
    pub fn from_packet(p: &[u8]) -> Option<Self> {
        let u = |o: usize| p.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let xy = u(0x0C)?;
        let zw = u(0x10)?;
        if (zw >> 16) & !0x10 != 0 {
            return None;
        }
        let threads = [xy & 0xFFFF, xy >> 16, zw & 0xFFFF];
        let (rsrc1, rsrc2) = (u(0x14)?, u(0x18)?);
        let total = threads.iter().try_fold(1u32, |a, &t| (t != 0).then(|| a.saturating_mul(t)))?;
        (total <= 1024).then_some(Self { rsrc1, rsrc2, threads, wave32: zw & (1 << 20) != 0 })
    }

    pub fn abi(&self) -> hamlet_ir::ShaderAbi {
        // Wave64 unless the packet says wave32: wave64 programs manipulate EXEC as 64 bits
        // (`s_mov_b64 s[12:13], exec`), wave32 ones as 32 (`s_and_saveexec_b32`).
        hamlet_ir::ShaderAbi::from_pgm_rsrc(hamlet_ir::ShaderStage::Compute, self.rsrc1, self.rsrc2, self.wave32)
    }

    /// Subgroup size the pipeline must run with.
    pub fn wave_size(&self) -> u32 {
        if self.wave32 { 32 } else { 64 }
    }

    pub fn user_sgpr_count(&self) -> u32 {
        (self.rsrc2 >> 1) & 0x1F
    }

    /// Override `self.wave32` when the decoded RDNA 2 compute shader uses strictly one EXEC
    /// width (`_b32` only with 0 `_b64`, or `_b64` only with 0 `_b32`) and disagrees with
    /// the packet flag (e.g. `311b9e5fc666d0b5`: 15 `_b32` ops, 0 `_b64`, packet bit 0).
    /// Returns `Some((packet_wave32, b32_count, b64_count))` when overridden.
    pub fn resolve_wave32_with_code(&mut self, cs: &[u8]) -> Option<(bool, u32, u32)> {
        let (b32, b64) = compute_exec_width_counts(cs);
        let code_w32 = match (b32 > 0, b64 > 0) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        if let Some(w32) = code_w32 && w32 != self.wave32 {
            let old = self.wave32;
            self.wave32 = w32;
            return Some((old, b32, b64));
        }
        None
    }
}

/// Count `SOP1` EXEC operations in decoded RDNA 2 code: `(b32_count, b64_count)`.
/// - `_b32`: `SOP1` opcodes `0x3C..=0x47` (`ScalarAlu1Op::is_exec_b32`).
/// - `_b64`: `SOP1` opcodes `0x24..=0x2B`, `0x37..=0x3A` (`is_saveexec() && !is_exec_b32()`).
pub fn compute_exec_width_counts(cs: &[u8]) -> (u32, u32) {
    let Ok(prog) = hamlet_rdna::decode_program(&words(cs)) else {
        return (0, 0);
    };
    let (mut b32, mut b64) = (0u32, 0u32);
    for inst in &prog.instructions {
        if let hamlet_rdna::Inst::Sop1 { op, .. } = inst.op {
            if op.is_exec_b32() {
                b32 += 1;
            } else if op.is_saveexec() {
                b64 += 1;
            }
        }
    }
    (b32, b64)
}

/// Parse `SPI_PS_IN_CONTROL.PS_W32_EN` (bit 15) from a graphics pipeline packet:
/// word `+0x5C` for VS/PS packets, `+0xB0` (`+0x5C + 0x54`) for NGG packets.
/// Returns `None` when the packet is too short or is a zero-padded synthetic test packet
/// (all of `SPI_PS_INPUT_ENA`, `SPI_PS_IN_CONTROL`, and `CB_COLOR_CONTROL` are zero).
pub fn ps_w32_en_from_packet(packet: &[u8], mesh: bool) -> Option<bool> {
    let (ena_off, ctrl_off, cb_off) = if mesh { (0xAC, 0xB0, 0xD0) } else { (0x58, 0x5C, 0x7C) };
    let u = |o: usize| packet.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let ctrl = u(ctrl_off)?;
    let ena = u(ena_off).unwrap_or(0);
    let cb = u(cb_off).unwrap_or(0);
    if ctrl == 0 && ena == 0 && cb == 0 {
        return None;
    }
    Some((ctrl >> 15) & 1 != 0)
}

/// Parse `SPI_SHADER_COL_FORMAT` (`+0x70` VS/PS, `+0xC4` NGG) from a graphics pipeline packet
/// (m6 p3m14b C4). Returns `0` when all enabled MRT nibbles use standard `FP16`/`32_R`/`32_GR`/`32_ABGR`
/// decoding so unchanged shaders keep identical keys and byte-identical SPIR-V.
pub fn ps_col_format_from_packet(packet: &[u8], mesh: bool) -> u32 {
    let off = if mesh { 0xC4 } else { 0x70 };
    let Some(w) = packet.get(off..off + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) else {
        return 0;
    };
    if hamlet_ir::col_format_needs_special_export(w) { w } else { 0 }
}

/// Parse `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8) from a graphics pipeline packet
/// (`+0x68` VS/PS, `+0xBC` NGG; m6 p3m14b C5).
pub fn ps_mask_export_from_packet(packet: &[u8], mesh: bool) -> bool {
    let off = if mesh { 0xBC } else { 0x68 };
    let Some(w) = packet.get(off..off + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) else {
        return false;
    };
    (w >> 8) & 1 != 0
}

/// A compiled compute program: its module and the `requiredSubgroupSize` its pipeline must
/// request ([`hamlet_spv::CompiledShader::subgroup_size`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeSpirv {
    pub spirv: Vec<u32>,
    pub subgroup_size: u32,
}

/// A compiled graphics or NGG program: the vertex or `MeshEXT` module, the pixel module
/// (empty = no pixel stage) and the `requiredSubgroupSize` of the first stage (0 for vertex).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramSpirv {
    pub first: Vec<u32>,
    pub pixel: Vec<u32>,
    pub subgroup_size: u32,
}

impl ProgramSpirv {
    pub fn into_pair(self) -> (Vec<u32>, Vec<u32>) {
        (self.first, self.pixel)
    }
}

/// Compile one native compute shader with its hardware ABI and work-group size.
/// `code_va` is the guest VA of the first code byte (needed by `s_getpc_b64`).
pub fn compile_native_compute(cs: &[u8], regs: &ComputeRegs, code_va: Option<u64>) -> Result<Vec<u32>, String> {
    compile_native_compute_spirv(cs, regs, code_va, None).map(|c| c.spirv)
}


/// [`compile_native_compute`] with an explicit per-job `sparse_va` mode snapshot (so concurrent
/// runtime mode transitions cannot split a compile across modes) and the subgroup size the
/// pipeline must request.
pub fn compile_native_compute_spirv(
    cs: &[u8],
    regs: &ComputeRegs,
    code_va: Option<u64>,
    sparse_va: Option<bool>,
) -> Result<ComputeSpirv, String> {
    use hamlet_ir::CompileOptions;
    let abi = regs.abi();
    let opts = CompileOptions {
        local_size: regs.threads,
        use_page_table: true,
        lds_bytes: abi.lds_bytes,
        abi: Some(abi),
        code_va,
        sparse_va,
        ..Default::default()
    };
    let opts = CompileOptions { probe: probe_for(cs), ..opts }; // @probe
    hamlet_spv::compile_rdna_to_spirv(&words(cs), &opts)
        .map(|c| ComputeSpirv { spirv: c.spirv, subgroup_size: c.subgroup_size })
        .map_err(|e| format!("CS: {e}"))
}

// @probe-begin
/// `HAMLET_PIXEL_PRINTF=<shader hash>[+<shader hash>...]@x,y` (`<shader hash>` = 16 hex digits of
/// [`crate::gpu::fnv1a64`] of the shader's code bytes, as in the `vs=` / `ps=` / `cs=` log fields):
/// the probe targets. A pixel shader is also probed when its *paired vertex shader* is named
/// (m6 p3m9: one lighting VS drives about 180 per-class pixel shaders). `@nan` is the NaN-birth
/// mode, `@grid:PX,PY,OX,OY` the pixel lattice (`x % PX == OX && y % PY == OY`), and
/// `@trace:PX,PY,OX,OY` the lattice with every float VALU result recorded.
/// Parsed once; `None` when unset or malformed.
pub fn parse_probe_targets(spec: &str) -> Option<(Vec<u64>, hamlet_ir::ProbeSpec)> {
    let (hashes, xy) = spec.trim().split_once('@')?;
    let hashes: Option<Vec<u64>> = hashes.split('+').map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect();
    let hashes = hashes.filter(|h| !h.is_empty())?;
    let xy = xy.trim();
    if xy == "nan" {
        // NaN-birth mode: every invocation, records only non-finite float results of finite sources.
        return Some((hashes, hamlet_ir::ProbeSpec { x: u32::MAX, y: u32::MAX }));
    }
    let (grid, trace) = (xy.strip_prefix("grid:"), xy.strip_prefix("trace:"));
    if let Some(g) = grid.or(trace) {
        let v: Option<Vec<u32>> = g.split(',').map(|t| t.trim().parse().ok()).collect();
        let v = v.filter(|v| v.len() == 4)?;
        use hamlet_spv::emit::probe::{PROBE_TRACE, probe_lattice_coord};
        let flag = if trace.is_some() { PROBE_TRACE } else { 0 };
        return Some((hashes, hamlet_ir::ProbeSpec { x: probe_lattice_coord(v[0], v[2])? | flag, y: probe_lattice_coord(v[1], v[3])? }));
    }
    let (x, y) = xy.split_once(',')?;
    Some((hashes, hamlet_ir::ProbeSpec { x: x.trim().parse().ok()?, y: y.trim().parse().ok()? }))
}

/// [`parse_probe_targets`] of a single-shader spec (the first hash).
pub fn parse_probe_spec(spec: &str) -> Option<(u64, hamlet_ir::ProbeSpec)> {
    parse_probe_targets(spec).map(|(h, p)| (h[0], p))
}

fn probe_target() -> Option<&'static (Vec<u64>, hamlet_ir::ProbeSpec)> {
    static T: std::sync::OnceLock<Option<(Vec<u64>, hamlet_ir::ProbeSpec)>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let v = std::env::var("HAMLET_PIXEL_PRINTF").ok().filter(|s| !s.trim().is_empty())?;
        let t = parse_probe_targets(&v);
        match &t {
            Some((h, p)) => eprintln!("[hamlet-d3d12x] pixel-printf target: shader(s) {h:016x?} at ({:#x},{:#x})", p.x, p.y),
            None => eprintln!("[hamlet-d3d12x] pixel-printf off: cannot parse HAMLET_PIXEL_PRINTF={v:?} (want <hash16>[+<hash16>]@x,y | @nan | @grid:PX,PY,OX,OY)"),
        }
        t
    })
    .as_ref()
}

/// The probe for the shader with code bytes `code`: `Some` only for a hash named by
/// `HAMLET_PIXEL_PRINTF`. Costs one `OnceLock` read when the variable is unset.
pub fn probe_for(code: &[u8]) -> Option<hamlet_ir::ProbeSpec> {
    let (h, p) = probe_target()?;
    h.contains(&crate::gpu::fnv1a64(code)).then_some(*p)
}

/// The probe for pixel shader `ps` drawn with vertex shader `vs`: named itself, or through its
/// vertex shader.
pub fn probe_for_pair(vs: &[u8], ps: &[u8]) -> Option<hamlet_ir::ProbeSpec> {
    let (h, p) = probe_target()?;
    (h.contains(&crate::gpu::fnv1a64(ps)) || h.contains(&crate::gpu::fnv1a64(vs))).then_some(*p)
}

/// [`probe_for`] against an explicit `HAMLET_PIXEL_PRINTF` value (tests, tools).
pub fn probe_for_spec(spec: &str, code: &[u8]) -> Option<hamlet_ir::ProbeSpec> {
    let (h, p) = parse_probe_targets(spec)?;
    h.contains(&crate::gpu::fnv1a64(code)).then_some(p)
}

/// `true` when `hash` (a shader code hash) is a probe target: the disk-cached SPIR-V of a
/// program with it must be neither read nor written (the probed module differs).
pub fn is_probe_hash(hash: u64) -> bool {
    probe_target().is_some_and(|(h, _)| h.contains(&hash))
}
// @probe-end
fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Compile one VS/PS pair with the intro ABI: 16 user SGPRs, page table on, the pixel
/// stage seeded with one barycentric pair (`SPI_PS_INPUT_ENA = PERSP_CENTER`).
pub fn compile_native_pair(vs: &[u8], ps: &[u8]) -> Result<(Vec<u32>, Vec<u32>), String> {
    compile_native_pair_at(vs, ps, None, None)
}

/// [`compile_native_pair`] with the guest code VAs of the two stages (`s_getpc_b64`).
pub fn compile_native_pair_at(vs: &[u8], ps: &[u8], vs_va: Option<u64>, ps_va: Option<u64>) -> Result<(Vec<u32>, Vec<u32>), String> {
    compile_native_pair_spirv(vs, ps, vs_va, ps_va, None).map(ProgramSpirv::into_pair)
}


/// [`compile_native_pair_at`] with an explicit per-job `sparse_va` mode snapshot and the vertex
/// stage's subgroup size (0).
pub fn compile_native_pair_spirv(
    vs: &[u8],
    ps: &[u8],
    vs_va: Option<u64>,
    ps_va: Option<u64>,
    sparse_va: Option<bool>,
) -> Result<ProgramSpirv, String> {
    use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
    let vs_w = words(vs);
    let ps_w = if ps.is_empty() { Vec::new() } else { words(ps) };
    let f16_params = if ps_w.is_empty() { Default::default() } else { hamlet_ir::compute_f16_params(&vs_w, &ps_w) };
    let opts = |stage: ShaderStage, code_va: Option<u64>| {
        let abi = ShaderAbi::from_pgm_rsrc(stage, 0, USER_SGPRS << 1, false);
        CompileOptions {
            abi: Some(if stage == ShaderStage::Pixel { abi.with_ps_input_ena(0x2) } else { abi }),
            use_page_table: true,
            code_va,
            f16_params: f16_params.clone(),
            sparse_va,
            ..Default::default()
        }
    };
    // @probe-begin
    let opts = {
        let base = opts;
        move |stage: ShaderStage, code_va: Option<u64>| {
            let probe = if stage == ShaderStage::Pixel { probe_for_pair(vs, ps) } else { probe_for(vs) };
            CompileOptions { probe, ..base(stage, code_va) }
        }
    };
    // @probe-end
    let v = hamlet_spv::compile_rdna_to_spirv(&vs_w, &opts(ShaderStage::Vertex, vs_va)).map_err(|e| format!("VS: {e}"))?;
    let p = if ps_w.is_empty() {
        Vec::new()
    } else {
        hamlet_spv::compile_rdna_to_spirv(&ps_w, &opts(ShaderStage::Pixel, ps_va)).map_err(|e| format!("PS: {e}"))?.spirv
    };
    Ok(ProgramSpirv { first: v.spirv, pixel: p, subgroup_size: v.subgroup_size })
}

/// Workgroup LDS of a compiled NGG shader (12 B used by 7,492 of 7,498 dumped; the largest
/// static reach is 10,380 B; `m6_ngg_geometry_spec.md` 1.4).
pub const NGG_LDS_BYTES: u32 = 16 * 1024;
/// Measured NGG GS `PGM_RSRC1/2` (`m6_p3a1_results.md` 4.1), used when a packet is too short.
pub const NGG_DEFAULT_RSRC: (u32, u32) = (0x022c_0343, 0x0009_0022);

/// Compile an NGG program: the GS as `MeshEXT` (user data from s16, `m6_p3a1_results.md` 4.3)
/// and, when present, the PS with the usual pixel ABI. An empty `ps` gives an empty module.
pub fn compile_native_mesh_at(gs: &[u8], ps: &[u8], rsrc: (u32, u32), gs_va: Option<u64>, ps_va: Option<u64>) -> Result<(Vec<u32>, Vec<u32>), String> {
    compile_native_mesh_spirv(gs, ps, rsrc, gs_va, ps_va, None).map(ProgramSpirv::into_pair)
}


/// [`compile_native_mesh_at`] with an explicit per-job `sparse_va` mode snapshot and the mesh
/// stage's subgroup size.
pub fn compile_native_mesh_spirv(
    gs: &[u8],
    ps: &[u8],
    rsrc: (u32, u32),
    gs_va: Option<u64>,
    ps_va: Option<u64>,
    sparse_va: Option<bool>,
) -> Result<ProgramSpirv, String> {
    use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
    let (r1, r2) = if rsrc == (0, 0) { NGG_DEFAULT_RSRC } else { rsrc };
    let gs_w = words(gs);
    let ps_w = if ps.is_empty() { Vec::new() } else { words(ps) };
    let f16_params = if ps_w.is_empty() { Default::default() } else { hamlet_ir::compute_f16_params(&gs_w, &ps_w) };
    let m_opts = CompileOptions {
        local_size: [hamlet_ir::MESH_LOCAL_SIZE, 1, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, r1, r2, false)),
        use_page_table: true,
        lds_bytes: NGG_LDS_BYTES,
        code_va: gs_va,
        f16_params: f16_params.clone(),
        sparse_va,
        ..Default::default()
    };
    let m = hamlet_spv::compile_rdna_to_spirv(&gs_w, &m_opts).map_err(|e| format!("GS(mesh): {e}"))?;
    let p = if ps_w.is_empty() {
        Vec::new()
    } else {
        let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, USER_SGPRS << 1, false)
            .with_user_sgpr_base(hamlet_ir::MESH_PS_USER_SGPR_BASE)
            .with_ps_input_ena(0x2);
        let opts = CompileOptions { abi: Some(abi), use_page_table: true, code_va: ps_va, f16_params, sparse_va, ..Default::default() };
        let opts = CompileOptions { probe: probe_for(ps), ..opts }; // @probe
        hamlet_spv::compile_rdna_to_spirv(&ps_w, &opts).map_err(|e| format!("PS: {e}"))?.spirv
    };
    Ok(ProgramSpirv { first: m.spirv, pixel: p, subgroup_size: m.subgroup_size })
}

