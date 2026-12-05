pub mod cfg;
pub mod emit;
pub mod spv_defs;

#[cfg(test)]
mod p3e_tests;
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
mod mesh_tests;
#[cfg(test)]
mod p3b_tests;
#[cfg(test)]
mod sparse_va_tests;

use emit::EmitError;
use hamlet_ir::{CompileOptions, IrError, ShaderStage, lower_program};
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
}

fn env_flag(name: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| std::env::var(name).is_ok_and(|v| v == "1"))
}

fn parse_sparse_va_env(val: Option<&str>) -> bool {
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

/// Process-wide runtime sparse VA mode synchronized across ALL threads (main thread, title
/// threads, background shader compile workers, and `hamlet-cli warm` workers):
/// `0` = unset (follow `HAMLET_SPARSE_VA` env), `1` = forced off (legacy PT), `2` = forced on.
static SPARSE_VA_RUNTIME_MODE: AtomicU8 = AtomicU8::new(0);

fn decode_sparse_va_runtime_mode() -> Option<bool> {
    match SPARSE_VA_RUNTIME_MODE.load(Ordering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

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
        .or_else(decode_sparse_va_runtime_mode)
        .unwrap_or_else(|| {
            *ENV.get_or_init(|| parse_sparse_va_env(std::env::var("HAMLET_SPARSE_VA").ok().as_deref()))
        })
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
    let encoded = match mode {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    SPARSE_VA_RUNTIME_MODE.store(encoded, Ordering::Release);
}

/// Override [`sparse_va_enabled`] on this thread (`None` = back to runtime mode / environment).
/// For unit tests and offline A/B comparison tools compiling both modes in one process.
pub fn set_sparse_va_override(on: Option<bool>) {
    SPARSE_VA_OVERRIDE.with(|c| c.set(on));
}

#[cfg(test)]
pub(crate) struct SparseVaGuard(Option<bool>);

#[cfg(test)]
impl SparseVaGuard {
    pub(crate) fn set(on: bool) -> Self {
        let prev = SPARSE_VA_OVERRIDE.with(|c| c.replace(Some(on)));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for SparseVaGuard {
    fn drop(&mut self) {
        SPARSE_VA_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Monotonic codegen epoch mixed into [`codegen_variant`] whenever SPIR-V lowering changes
/// (Phase M7-V2.5: dual RW+RO 512-byte **Chunk Table** restoring K$-cached scalar SMEM `s_load_*`).
const CODEGEN_EPOCH: u64 = 6;

/// [`codegen_variant`] computed with an explicit `sparse_va` snapshot (so an in-flight compile
/// job stays bound to one variant even if process-wide runtime mode changes concurrently).
pub fn codegen_variant_for_sparse_va(sparse_va: bool) -> u64 {
    (legacy_cfg() as u64)
        | ((legacy_bda() as u64) << 1)
        | ((hw_rt_lift_enabled() as u64) << 2)
        | ((spv_fast_enabled() as u64) << 3)
        | ((spv_diag_enabled() as u64) << 4)
        | ((sparse_va as u64) << 5)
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
}

/// Full pipeline: raw RDNA 2 machine words -> decoded Program -> IR -> SPIR-V 1.6 word stream.
pub fn compile_rdna_to_spirv(
    words: &[u32],
    opts: &CompileOptions,
) -> Result<CompiledShader, SpvError> {
    let prog = decode_program(words)?;
    let ir = lower_program(&prog, opts)?;
    let emit::EmittedModule {
        spirv,
        resources,
        inline_samplers,
        cfg_class,
        wave32,
        ps_w32_disagreement,
        uses_ray_query,
    } = emit::try_emit_module_full(&ir, opts)?;
    Ok(CompiledShader {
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
