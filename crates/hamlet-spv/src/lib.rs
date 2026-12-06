pub mod cfg;
pub mod emit;
pub mod spv_defs;

#[cfg(test)]
mod p3e_tests;
#[cfg(test)]
mod narrow_tests;
#[cfg(test)]
mod narrow_emit_tests;
#[cfg(test)]
mod p3g_tests;
#[cfg(test)]
mod p3k2_tests;
// @probe-begin
#[cfg(test)]
mod p3m6b_tests;
// @probe-end
#[cfg(test)]
mod p3m7b_tests;
#[cfg(test)]
mod p3m10_tests;
#[cfg(test)]
mod p3m13b_tests;
#[cfg(test)]
mod p3m14b_tests;
#[cfg(test)]
mod batch2_tests;

#[cfg(test)]
mod m2_tests;
#[cfg(test)]
mod m4_tests;
#[cfg(test)]
mod m6_tests;
#[cfg(test)]
mod default_on_tests;
#[cfg(test)]
mod module_record;
#[cfg(test)]
mod rollback_suite_tests;
#[cfg(test)]
mod direct_mesh_tests;
#[cfg(test)]
mod mesh_tests;
#[cfg(test)]
mod p3b_tests;
#[cfg(test)]
mod sparse_va_tests;
#[cfg(test)]
mod subgroup_size_tests;
#[cfg(test)]
mod wave_geometry_tests;

pub use emit::MESH_SUBGROUP_SIZE;
use emit::EmitError;
use hamlet_ir::{
    CompileOptions, IrError, IrModule, MeshExportPlan, NarrowReport, ShaderAbi, ShaderStage,
    lower_program, mesh_export_plan,
};
use hamlet_rdna::{DecodeError, decode_program};
use std::cell::Cell;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use thiserror::Error;

thread_local! {
    static LEGACY_CFG_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static LEGACY_BDA_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static HW_RT_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static SPV_FAST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static SPV_DIAG_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static SPARSE_VA_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static DIRECT_MESH_EXPORT_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static NARROW_WAVE32_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn env_flag(name: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| std::env::var(name).is_ok_and(|v| v == "1"))
}

/// Default-on flag (`HAMLET_SPARSE_VA`, `HAMLET_DIRECT_MESH_EXPORT`, `HAMLET_NARROW_WAVE32`):
/// on when unset; only `0` / `false` / `off` / `no` (trimmed, any case) turn it off.
fn env_flag_default_on(name: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| parse_default_on_env(std::env::var(name).ok().as_deref()))
}

/// Value parser of [`env_flag_default_on`] (`None` = variable unset).
fn parse_default_on_env(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        let t = v.trim();
        t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no")
    })
}

/// `HAMLET_LEGACY_CFG=1`: lower every multi-block module with the `OpSwitch` state machine
/// (before m6 p3e) instead of the structured CFG (`cfg.rs`). Default off.
pub fn legacy_cfg() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    LEGACY_CFG_OVERRIDE.with(Cell::get).unwrap_or_else(|| env_flag("HAMLET_LEGACY_CFG", &ENV))
}

/// `HAMLET_LEGACY_BDA=1`: translate every dword of a multi-dword load through the page table
/// (before m6 p3e) instead of two lookups and `uvec4` loads per instruction. Default off.
pub fn legacy_bda() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    LEGACY_BDA_OVERRIDE.with(Cell::get).unwrap_or_else(|| env_flag("HAMLET_LEGACY_BDA", &ENV))
}

/// `HAMLET_HW_RT=1`: lift RDNA 2 `Bvh64` traversal loops to hardware `SPV_KHR_ray_query`.
pub fn hw_rt_lift_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    HW_RT_OVERRIDE.with(Cell::get).unwrap_or_else(|| env_flag("HAMLET_HW_RT", &ENV))
}

/// Override [`hw_rt_lift_enabled`] on this thread (`None` = back to the environment).
pub fn set_hw_rt_override(on: Option<bool>) {
    HW_RT_OVERRIDE.with(|c| c.set(on));
}

/// Override [`legacy_cfg`] / [`legacy_bda`] on this thread (`None` = back to the environment).
/// For tests and A/B tools that compile both forms in one process.
pub fn set_legacy_override(cfg: Option<bool>, bda: Option<bool>) {
    LEGACY_CFG_OVERRIDE.with(|c| c.set(cfg));
    LEGACY_BDA_OVERRIDE.with(|c| c.set(bda));
}

/// `HAMLET_SPV_FAST`: fast SPIR-V codegen (cached per-lane `EXEC` active bool, `exec_always_active`
/// unmasked VGPR writes, hoisted null/sink page-table entries, collapsed `MUBUF` OOB branches).
/// Enabled by default (`HAMLET_SPV_FAST=0` + `HAMLET_SPV_DIAG=1` for A/B checks against the legacy
/// codegen path).
pub fn spv_fast_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    SPV_FAST_OVERRIDE.with(Cell::get).unwrap_or_else(|| {
        *ENV.get_or_init(|| !std::env::var("HAMLET_SPV_FAST").is_ok_and(|v| v == "0"))
    })
}

/// Emit per-store, per-image, CFG-guard, and mesh-epilogue `diag_bda` instrumentation blocks in
/// compiled SPIR-V. Automatically enabled in unit tests (`cfg!(test)`), when `HAMLET_SPV_DIAG=1`,
/// `HAMLET_GPU_MARKERS=1`, `HAMLET_MESH_DIAG=1`, or `HAMLET_PIXEL_PRINTF` is set; disabled in
/// normal gameplay so production RDNA 3 shaders omit dead atomic/branch diagnostic blocks while
/// keeping all runtime safety clamps (write sink, zero page, image slot 0 clamp, loop guard).
pub fn spv_diag_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    SPV_DIAG_OVERRIDE.with(Cell::get).unwrap_or_else(|| {
        *ENV.get_or_init(|| {
            cfg!(test)
                || std::env::var("HAMLET_SPV_DIAG").is_ok_and(|v| v == "1")
                || std::env::var("HAMLET_GPU_MARKERS").is_ok_and(|v| v == "1")
                || std::env::var("HAMLET_MESH_DIAG").is_ok_and(|v| v == "1")
                || std::env::var("HAMLET_PIXEL_PRINTF").is_ok_and(|v| !v.is_empty() && v != "0")
        })
    })
}

/// Override [`spv_fast_enabled`] / [`spv_diag_enabled`] on this thread (`None` = back to env).
pub fn set_spv_opt_override(fast: Option<bool>, diag: Option<bool>) {
    SPV_FAST_OVERRIDE.with(|c| c.set(fast));
    SPV_DIAG_OVERRIDE.with(|c| c.set(diag));
}

/// A process-wide `Option<bool>` shared by every thread (stored as `0` = `None`,
/// `1` = `Some(false)`, `2` = `Some(true)`; release store, acquire load).
struct AtomicOptionBool(AtomicU8);

impl AtomicOptionBool {
    const fn new() -> Self {
        Self(AtomicU8::new(0))
    }

    fn load(&self) -> Option<bool> {
        match self.0.load(Ordering::Acquire) {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    fn store(&self, v: Option<bool>) {
        let encoded = match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        self.0.store(encoded, Ordering::Release);
    }
}

/// Process-wide runtime sparse VA mode synchronized across ALL threads (main thread, title
/// threads, background shader compile workers, and `hamlet-cli warm` workers):
/// `None` = unset (follow `HAMLET_SPARSE_VA` env), `Some(false)` = forced off (legacy PT),
/// `Some(true)` = forced on.
static SPARSE_VA_RUNTIME_MODE: AtomicOptionBool = AtomicOptionBool::new();

/// `HAMLET_SPARSE_VA` (default `1` / ON): lower guest buffer addresses through the 512-byte Dual
/// **Chunk Table** (`32 × 2 GiB` hardware **Sparse VA Chunk** RW + RO arrays) instead of the 8 MiB
/// per-64-KiB software page table. Set `HAMLET_SPARSE_VA=0` (`false`/`off`/`no`) to revert
/// cleanly to legacy software PT mode.
///
/// Resolution precedence:
/// 1. Thread-local [`set_sparse_va_override`] (unit tests / offline A-B comparison tools).
/// 2. Process-wide [`set_sparse_va_runtime_mode`] (synchronized with live `VkPageTable::is_sparse`).
/// 3. `HAMLET_SPARSE_VA` environment variable (`1`/`true` by default; `0`/`false`/`off`/`no` disables).
pub fn sparse_va_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    SPARSE_VA_OVERRIDE
        .with(Cell::get)
        .or_else(|| SPARSE_VA_RUNTIME_MODE.load())
        .unwrap_or_else(|| env_flag_default_on("HAMLET_SPARSE_VA", &ENV))
}

/// Set the process-wide runtime sparse VA mode across ALL threads (`Some(true)` = sparse
/// **Chunk Table**, `Some(false)` = legacy 8 MiB PT, `None` = follow `HAMLET_SPARSE_VA` env).
///
/// Called by runtime initialization (`D3D12XRuntime::new`, `VkPresenter` attach, and
/// `hamlet-cli warm`) so shader compilation and [`codegen_variant`] cache keys never diverge
/// from `VkPageTable::is_sparse()` (e.g. when `HAMLET_SPARSE_VA=1` falls back due to
/// `!has_sparse_va` or `HAMLET_VRAM_MIRROR=0`). Thread-local [`set_sparse_va_override`]
/// takes precedence over this setting.
pub fn set_sparse_va_runtime_mode(mode: Option<bool>) {
    SPARSE_VA_RUNTIME_MODE.store(mode);
}

/// Override [`sparse_va_enabled`] on this thread (`None` = back to runtime mode / environment).
/// For unit tests and offline A/B comparison tools compiling both modes in one process.
pub fn set_sparse_va_override(on: Option<bool>) {
    SPARSE_VA_OVERRIDE.with(|c| c.set(on));
}

/// Scoped thread-local override of one codegen switch for tests: `set` replaces the override
/// and drop restores the previous one. [`SparseVaGuard`], [`DirectMeshExportGuard`] and
/// [`NarrowWave32Guard`] are its instances.
#[cfg(test)]
pub(crate) struct OverrideGuard<F: OverrideFlag> {
    prev: Option<bool>,
    flag: std::marker::PhantomData<F>,
}

/// The thread-local override cell of one switch ([`OverrideGuard`]).
#[cfg(test)]
pub(crate) trait OverrideFlag {
    fn cell() -> &'static std::thread::LocalKey<Cell<Option<bool>>>;
}

#[cfg(test)]
impl<F: OverrideFlag> OverrideGuard<F> {
    pub(crate) fn set(on: bool) -> Self {
        Self { prev: F::cell().with(|c| c.replace(Some(on))), flag: std::marker::PhantomData }
    }
}

#[cfg(test)]
impl<F: OverrideFlag> Drop for OverrideGuard<F> {
    fn drop(&mut self) {
        F::cell().with(|c| c.set(self.prev));
    }
}

macro_rules! override_guard {
    ($(#[$doc:meta])* $guard:ident, $flag:ident, $cell:ident) => {
        #[cfg(test)]
        pub(crate) enum $flag {}

        #[cfg(test)]
        impl OverrideFlag for $flag {
            fn cell() -> &'static std::thread::LocalKey<Cell<Option<bool>>> {
                &$cell
            }
        }

        $(#[$doc])*
        #[cfg(test)]
        pub(crate) type $guard = OverrideGuard<$flag>;
    };
}

override_guard!(
    /// Scoped [`set_sparse_va_override`].
    SparseVaGuard, SparseVaFlag, SPARSE_VA_OVERRIDE
);

/// `HAMLET_DIRECT_MESH_EXPORT` (M7-V3 **Direct Mesh Export**, default **on**;
/// `HAMLET_DIRECT_MESH_EXPORT=0` / `false` / `off` / `no` is the rollback): a Mesh GS whose
/// [`hamlet_ir::mesh_export_plan`] is `Direct` lowers `exp` straight into its `MeshEXT` outputs
/// after one workgroup-uniform `OpSetMeshOutputsEXT`, without the per-attribute Workgroup
/// `[vec4; 128]` staging (`emit/mesh.rs`). `Staged` shaders, and every shader with the flag off,
/// keep the M7-V2 staged lowering bit for bit. A thread-local
/// [`set_direct_mesh_export_override`] replaces the environment.
///
/// The four wave/mesh switches are independent:
/// - `HAMLET_DIRECT_MESH` (`hamlet-d3d12x`): forwards guest `DispatchMesh` draws to
///   `vkCmdDrawMeshTasks*` (the M6 mesh pipeline path). It decides *whether* mesh pipelines run.
/// - `HAMLET_COMPUTE_WAVE32` (`hamlet-d3d12x`): runs guest-native Wave32 compute programs as
///   Wave32 with their own 32-bit lane masks.
/// - `HAMLET_DIRECT_MESH_EXPORT` (this flag): *how* a mesh module writes its outputs.
/// - `HAMLET_NARROW_WAVE32` ([`narrow_wave32_enabled`]): runs verified guest Wave64 compute
///   programs on host subgroups of 32. Compute only (spec A5): mesh never narrows.
pub fn direct_mesh_export_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    DIRECT_MESH_EXPORT_OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(|| env_flag_default_on("HAMLET_DIRECT_MESH_EXPORT", &ENV))
}

/// Override [`direct_mesh_export_enabled`] on this thread (`None` = back to the environment).
/// For tests and offline A/B tools that compile both lowerings in one process.
pub fn set_direct_mesh_export_override(on: Option<bool>) {
    DIRECT_MESH_EXPORT_OVERRIDE.with(|c| c.set(on));
}

override_guard!(
    /// Scoped [`set_direct_mesh_export_override`].
    DirectMeshExportGuard, DirectMeshExportFlag, DIRECT_MESH_EXPORT_OVERRIDE
);

/// Device support for `requiredSubgroupSize = 32` on the `COMPUTE` stage, snapshotted from
/// `hamlet_vk::DeviceCaps::supports_required_subgroup32` by the runtime / warm initialization:
/// `None` = unknown (no device seen: never narrow), `Some(false)` = unsupported,
/// `Some(true)` = supported.
static NARROW_WAVE32_COMPUTE_CAP: AtomicOptionBool = AtomicOptionBool::new();

/// `HAMLET_NARROW_WAVE32` (M7-V3 **Wave32 Narrowing**, default **on**;
/// `HAMLET_NARROW_WAVE32=0` / `false` / `off` / `no` is the rollback): the user asked for
/// narrowing. See [`narrow_wave32_enabled`] for when it applies.
pub fn narrow_wave32_requested() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    env_flag_default_on("HAMLET_NARROW_WAVE32", &ENV)
}

/// Record whether the device supports required subgroup size 32 for compute (`None` = unknown).
/// Called with the device capability before any compute shader compiles, so
/// [`codegen_variant`] and the compiles agree.
pub fn set_narrow_wave32_compute_capability(supported: Option<bool>) {
    NARROW_WAVE32_COMPUTE_CAP.store(supported);
}

/// M7-V3 **Wave32 Narrowing** is on: [`narrow_wave32_requested`] (default on) **and** the device
/// supports required subgroup size 32 for compute ([`set_narrow_wave32_compute_capability`]; no
/// device seen yet = off). A guest Wave64 compute program that `hamlet_ir::can_narrow_wave32`
/// accepts is then lowered with the `Narrowed64on32` wave geometry and reports
/// `subgroup_size = 32`; rejected programs, mesh shaders (never narrowed in M7-V3, spec A5) and
/// every program with the switch off lower exactly as in M7-V2. A thread-local
/// [`set_narrow_wave32_override`] replaces the whole predicate.
///
/// Not to be confused with `HAMLET_COMPUTE_WAVE32` (`hamlet-d3d12x`: guest-native Wave32
/// compute programs, which keep their own lane masks), `HAMLET_DIRECT_MESH` (`DispatchMesh`
/// forwarding) or `HAMLET_DIRECT_MESH_EXPORT` (mesh output lowering); see
/// [`direct_mesh_export_enabled`] for all four.
pub fn narrow_wave32_enabled() -> bool {
    NARROW_WAVE32_OVERRIDE.with(Cell::get).unwrap_or_else(|| {
        narrow_wave32_requested() && NARROW_WAVE32_COMPUTE_CAP.load() == Some(true)
    })
}

/// Override [`narrow_wave32_enabled`] on this thread (`None` = back to environment + device
/// capability). For tests and offline A/B tools that compile both lowerings in one process.
pub fn set_narrow_wave32_override(on: Option<bool>) {
    NARROW_WAVE32_OVERRIDE.with(|c| c.set(on));
}

override_guard!(
    /// Scoped [`set_narrow_wave32_override`].
    NarrowWave32Guard, NarrowWave32Flag, NARROW_WAVE32_OVERRIDE
);

/// Monotonic codegen epoch mixed into [`codegen_variant`] whenever SPIR-V lowering changes
/// (Phase M7-V3: Direct Mesh Export, bit 6, and Wave32 Narrowing; no Epoch-6 module is read).
const CODEGEN_EPOCH: u64 = 7;

/// [`codegen_variant`] computed with an explicit `sparse_va` snapshot (so an in-flight compile
/// job stays bound to one variant even if process-wide runtime mode changes concurrently).
pub fn codegen_variant_for_sparse_va(sparse_va: bool) -> u64 {
    (legacy_cfg() as u64)
        | ((legacy_bda() as u64) << 1)
        | ((hw_rt_lift_enabled() as u64) << 2)
        | ((spv_fast_enabled() as u64) << 3)
        | ((spv_diag_enabled() as u64) << 4)
        | ((sparse_va as u64) << 5)
        | ((direct_mesh_export_enabled() as u64) << 6)
        | ((narrow_wave32_enabled() as u64) << 7)
        | (CODEGEN_EPOCH << 8)
}

/// Bits mixed into on-disk cache keys so modules of different lowerings never share a cache.
pub fn codegen_variant() -> u64 {
    codegen_variant_for_sparse_va(sparse_va_enabled())
}

#[derive(Debug, Error)]
pub enum SpvError {
    #[error("RDNA decode error: {0}")]
    Decode(#[from] DecodeError),
    #[error("IR lowering error: {0}")]
    Ir(#[from] IrError),
    #[error("SPIR-V validation failed:\n{0}")]
    ValidationFailed(String),
    #[error("spirv-val not found (checked VULKAN_SDK and PATH)")]
    SpirvValNotFound,
    #[error("I/O error invoking spirv-val: {0}")]
    Io(#[from] std::io::Error),
    #[error("instruction at byte 0x{pc_bytes:x} cannot be lowered to SPIR-V yet: {inst}")]
    UnimplementedInstruction { pc_bytes: u32, inst: String },
    #[error("shader stage {0:?} cannot be emitted")]
    UnsupportedShaderStage(ShaderStage),
}

impl From<EmitError> for SpvError {
    fn from(e: EmitError) -> Self {
        match e {
            EmitError::UnimplementedInstruction { pc_bytes, inst } => {
                SpvError::UnimplementedInstruction { pc_bytes, inst }
            }
            EmitError::UnsupportedStage(stage) => SpvError::UnsupportedShaderStage(stage),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub spirv: Vec<u32>,
    pub uses_ray_query: bool,
    pub uses_lds: bool,
    pub lds_bytes: u32,
    pub uses_float_controls2: bool,
    pub rdna_instruction_count: usize,
    pub block_count: usize,
    /// Descriptor bindings the module declares (image / sampler arrays in descriptor set
    /// [`emit::RESOURCE_DESCRIPTOR_SET`]).
    pub resources: Vec<emit::ResourceBinding>,
    /// Immediate AMD sampler descriptors (four hardware sampler-state dwords written by
    /// constant scalar moves instead of being loaded from a descriptor), in order of first
    /// use, without duplicates. Every sample through one of them reads sampler slot
    /// [`emit::INLINE_SAMPLER_SLOT`]; the words are kept so the runtime can create the
    /// exact sampler.
    pub inline_samplers: Vec<[u32; 4]>,
    /// Control-flow class the module was lowered as.
    pub cfg_class: cfg::CfgClass,
    /// Effective wave-32 mode used to lower the module.
    pub wave32: bool,
    /// Disagreement between hardware `explicit_wave32` and the single-lane code heuristic:
    /// `Some((hw_wave32, heuristic_wave32))`.
    pub ps_w32_disagreement: Option<(bool, bool)>,
    /// Subgroup size the module's pipeline stage must request (`requiredSubgroupSize`): 64 or
    /// 32 for compute and mesh, 0 = the module does not depend on it (vertex, pixel; a pixel
    /// stage's Wave32 request is decided at pipeline creation from its subgroup-op use). Compute
    /// reports the host subgroup size it was lowered for (the guest wave size, or 32 when
    /// [`Self::narrowed`]); mesh reports 64 (one guest wave64 per subgroup, never narrowed).
    pub subgroup_size: u32,
    /// Lowered as a Wave32-narrowed compute module ([`narrow_wave32_enabled`] and an `Ok`
    /// [`Self::narrow_wave32`] verdict): a guest Wave64 program on 32-lane subgroups.
    pub narrowed: bool,
    /// Mesh stage: the Direct Mesh Export verdict ([`hamlet_ir::mesh_export_plan`]). The module
    /// uses the direct lowering when this is `Direct` and [`direct_mesh_export_enabled`] was on
    /// for the compile. `None` for every other stage.
    pub mesh_export_plan: Option<MeshExportPlan>,
    /// Static Wave32 Narrowing verdict ([`narrow_wave32_verdict`]), for every guest Wave64 mesh
    /// or compute program. A compute module is narrowed when it is `Ok` and
    /// [`narrow_wave32_enabled`] (see [`Self::narrowed`]).
    pub narrow_wave32: Option<NarrowReport>,
}

/// Static Wave32 Narrowing verdict for a lowered program: `Some` for a guest Wave64 mesh or
/// compute program (no ABI = compute, as in emission), `None` for every other program.
pub fn narrow_wave32_verdict(ir: &IrModule, opts: &CompileOptions) -> Option<NarrowReport> {
    let abi = opts
        .abi
        .unwrap_or_else(|| ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 0, false));
    let wave64 = !abi.explicit_wave32.unwrap_or(abi.wave32);
    (wave64 && matches!(abi.stage, ShaderStage::Compute | ShaderStage::Mesh))
        .then(|| hamlet_ir::narrow_wave32_report(ir, &abi))
}

/// Full pipeline: raw RDNA 2 machine words -> decoded Program -> IR -> SPIR-V 1.6 word stream.
pub fn compile_rdna_to_spirv(
    words: &[u32],
    opts: &CompileOptions,
) -> Result<CompiledShader, SpvError> {
    let prog = decode_program(words)?;
    let ir = lower_program(&prog, opts)?;
    let narrow_wave32 = narrow_wave32_verdict(&ir, opts);
    // Whether an accepted program narrows (compute only, spec A5) is the emitter's
    // `WaveGeometry::select`.
    let narrow_masked_zero_tests = narrow_wave32
        .as_ref()
        .filter(|r| r.verdict == hamlet_ir::NarrowVerdict::Ok && narrow_wave32_enabled())
        .map(|r| &r.masked_zero_tests);
    let mesh_export_plan = opts
        .abi
        .as_ref()
        .is_some_and(|a| a.stage == ShaderStage::Mesh)
        .then(|| mesh_export_plan(&ir));
    let emit::EmittedModule {
        spirv,
        resources,
        inline_samplers,
        cfg_class,
        wave32,
        ps_w32_disagreement,
        uses_ray_query,
        narrowed,
        subgroup_size,
    } = emit::try_emit_module_narrowed(&ir, opts, narrow_masked_zero_tests)?;
    Ok(CompiledShader {
        subgroup_size,
        narrowed,
        spirv,
        resources,
        inline_samplers,
        cfg_class,
        wave32,
        ps_w32_disagreement,
        uses_ray_query: uses_ray_query,
        uses_lds: ir.uses_lds,
        lds_bytes: ir.lds_bytes,
        uses_float_controls2: opts.enable_float_controls2 && ir.uses_fp_ops,
        rdna_instruction_count: ir.instruction_count,
        block_count: ir.blocks.len(),
        narrow_wave32,
        mesh_export_plan,
    })
}

fn find_spirv_val() -> Option<PathBuf> {
    if let Ok(sdk) = std::env::var("VULKAN_SDK") {
        let cand = PathBuf::from(sdk).join("Bin").join("spirv-val.exe");
        if cand.exists() {
            return Some(cand);
        }
    }
    let default_sdk = PathBuf::from(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
    if default_sdk.exists() {
        return Some(default_sdk);
    }
    Some(PathBuf::from("spirv-val"))
}

/// Run `spirv-val --target-env vulkan1.4` on an emitted SPIR-V 1.6 module.
pub fn validate_spirv(words: &[u32]) -> Result<(), SpvError> {
    let exe = find_spirv_val().ok_or(SpvError::SpirvValNotFound)?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    // Unique per call so concurrent validations never share a file.
    static NEXT_FILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp_path = std::env::temp_dir().join(format!(
        "hamlet_spv_val_{}_{}.spv",
        std::process::id(),
        NEXT_FILE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(&bytes)?;
    }

    let output = Command::new(&exe)
        .arg("--target-env")
        .arg("vulkan1.4")
        .arg(&tmp_path)
        .output();

    let _ = std::fs::remove_file(&tmp_path);

    let output = match output {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(SpvError::SpirvValNotFound);
        }
        Err(e) => return Err(SpvError::Io(e)),
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(SpvError::ValidationFailed(format!("{stderr}{stdout}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hamlet_rdna::kernels;

    #[test]
    fn validate_all_m1_kernels_with_spirv_val() {
        let cases: [(&str, Vec<u32>, CompileOptions); 10] = [
            (
                "wave64_ops",
                kernels::kernel_wave64_ops(),
                CompileOptions {
                    shader_id: 1,
                    ..Default::default()
                },
            ),
            (
                "divergent_exec",
                kernels::kernel_divergent_exec(),
                CompileOptions {
                    shader_id: 2,
                    ..Default::default()
                },
            ),
            (
                "lds_reduction",
                kernels::kernel_lds_reduction(),
                CompileOptions {
                    shader_id: 3,
                    lds_bytes: 1024,
                    ..Default::default()
                },
            ),
            (
                "float_controls2_clean",
                kernels::kernel_float_controls2(None),
                CompileOptions {
                    shader_id: 4,
                    verify_fp: true,
                    enable_float_controls2: true,
                    ..Default::default()
                },
            ),
            (
                "float_controls2_nan_inject",
                kernels::kernel_float_controls2(Some(13)),
                CompileOptions {
                    shader_id: 5,
                    verify_fp: true,
                    enable_float_controls2: true,
                    ..Default::default()
                },
            ),
            (
                "uma_pointer_chase_direct",
                kernels::kernel_uma_pointer_chase(),
                CompileOptions {
                    shader_id: 6,
                    use_page_table: false,
                    ..Default::default()
                },
            ),
            (
                "uma_pointer_chase_pagetable",
                kernels::kernel_uma_pointer_chase(),
                CompileOptions {
                    shader_id: 7,
                    use_page_table: true,
                    ..Default::default()
                },
            ),
            (
                "ray_query_bvh",
                kernels::kernel_ray_query_bvh(),
                CompileOptions {
                    shader_id: 8,
                    use_page_table: false,
                    ..Default::default()
                },
            ),
            (
                "ray_query_bvh_pagetable",
                kernels::kernel_ray_query_bvh(),
                CompileOptions {
                    shader_id: 9,
                    use_page_table: true,
                    ..Default::default()
                },
            ),
            (
                "scalar_carry64",
                kernels::kernel_scalar_carry64(),
                CompileOptions {
                    shader_id: 10,
                    ..Default::default()
                },
            ),
        ];

        for (name, words, opts) in cases {
            let compiled = compile_rdna_to_spirv(&words, &opts)
                .unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
            validate_spirv(&compiled.spirv)
                .unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
        }
    }
}
