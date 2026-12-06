# Hamlet

A clean-room **Xbox Series X|S → Windows** compatibility layer written in **Rust (edition 2024)**, built on **Vulkan 1.4** and a direct zero-dependency **RDNA 2 → SPIR-V 1.6** shader compiler.

Hamlet translates guest D3D12X command buffers, RDNA 2 (`gfx1030`) shaders, unified memory semantics, and hardware ray tracing directly to native Vulkan 1.4 on desktop GPUs — targeting **AMD RDNA 3** (`gfx1101`, e.g., Radeon RX 7800 XT) first at full native console quality without modifying or patching guest binaries.

---

## Architecture

Hamlet is organized as a 10-crate Cargo workspace:

| Crate | Responsibility |
|---|---|
| `crates/hamlet-rdna` | Clean-room RDNA 2 (`gfx1030`) binary decoder, disassembler, and synthetic test assembler. |
| `crates/hamlet-ir` | Guest-to-IR lowering, structured CFG analysis, `MeshExportPlan` static direct-export analyzer, and `can_narrow_wave32` static lane-safety verifier. |
| `crates/hamlet-spv` | Direct zero-dependency SPIR-V 1.6 word-stream emitter (`PhysicalStorageBuffer64`, `SPV_EXT_mesh_shader`, `SPV_KHR_ray_query`, `SPV_KHR_float_controls2`), Direct Mesh Export, and `Narrowed64on32` compute Wave32 lowering. |
| `crates/hamlet-vk` | Vulkan 1.4 device/queue management (Graphics, Async Compute, DMA/Sparse Transfer), Coherent GDDR6 VRAM Mirror (`VramMirrorPool`), 32 × 2 GiB hardware Sparse VA array, pooled bindless textures, hardware RT BLAS/TLAS manager, async pipeline compile pool, and disk `VkPipelineCache` persistence. |
| `crates/hamlet-d3d12x` | D3D12X runtime translation, command-list recording & submission, descriptor/SRV/UAV mapping, host↔VRAM coherency (`mirror_sync`), on-disk SPIR-V pack cache, and offline pipeline warmer (`warm`). |
| `crates/hamlet-hle` | Host-level OS/runtime emulation (`XMem` physical/virtual memory pools, `XGameSave` store, threading/sync primitives, boot loader) and the `hamlet-cli` binary. |
| `crates/hamlet-pe` | PE/COFF loader, import/export resolution, and executable inspection utilities. |
| `crates/hamlet-mem` | Memory-mapping utilities and legacy/test page-table primitives. |
| `crates/hamlet-diag` | Validation-layer verifier, 64-bit GPU timestamps, crash breadcrumbs (`VK_AMD_buffer_marker`), and diagnostic hooks. |
| `crates/hamlet-m1-bench` | Empirical micro-benchmark and hardware-feature verification suite. |

### Architecture Decision Records & Standards
- [GLOSSARY.md](GLOSSARY.md) — Canonical domain vocabulary.
- [CODING_STANDARDS.md](CODING_STANDARDS.md) — Engineering and review standards.
- [ADR 0001: Coherent GDDR6 VRAM Mirror with Write-Back Host Shadow](docs/adr/0001-coherent-gddr6-vram-mirror.md)
- [ADR 0002: 32 × 2 GiB Hardware Sparse VA Array with Chunk Table](docs/adr/0002-hardware-sparse-va-chunk-table.md)
- [ADR 0003: Pure-Rust Mid-Level SSA IR, Direct MeshEXT Export & Sound Wave32 Lowering](docs/adr/0003-pure-rust-ssa-ir-and-meshext-occupancy.md)

---

## Requirements

- **OS:** Windows 11 (x64)
- **Toolchain:** Rust toolchain supporting `edition = "2024"` (MSVC target)
- **Vulkan SDK:** Vulkan 1.4 SDK installed (`VULKAN_SDK` set, with `spirv-val` available on `PATH` or under `%VULKAN_SDK%\Bin\`)
- **GPU (Primary Target):** AMD RDNA 3 (e.g., RX 7800 XT, 16 GiB GDDR6 with Resizable BAR enabled, stock 2 s Windows TDR) exposing Vulkan 1.4 plus:
  - `sparseBinding`, `sparseResidencyBuffer`, `sparseResidencyAliased` (`residencyNonResidentStrict = true`)
  - `VK_EXT_mesh_shader`, `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`
  - `VK_EXT_subgroup_size_control` (`minSubgroupSize <= 32`, `COMPUTE` / `MESH_EXT` / `FRAGMENT`)
  - `VK_EXT_extended_dynamic_state`, `VK_EXT_memory_budget`, `VK_KHR_buffer_device_address`

---

## Building & Testing

```powershell
# Release build of hamlet-cli
cargo build --release -p hamlet-hle

# Full workspace check (zero warnings)
$env:RUSTFLAGS = "-D warnings"
cargo check --workspace --tests
Remove-Item Env:RUSTFLAGS

# Unit & compiler tests (CPU-only crates)
cargo test --release -p hamlet-rdna -p hamlet-ir -p hamlet-spv

# Vulkan GPU tests (serialize GPU tests with --test-threads=1)
cargo test --release -p hamlet-vk -- --test-threads=1
cargo test --release -p hamlet-d3d12x -- --test-threads=1
```

> **Tip:** Many compiler tests validate emitted SPIR-V against `spirv-val --target-env vulkan1.4` automatically when the Vulkan SDK is installed.

---

## CLI Reference (`hamlet-cli`)

```text
hamlet-cli boot <pe-file> [--timeout <secs>] [--vulkan] [--dump-shaders <dir>] [--report <json>] [--d3d12-report <json>]
hamlet-cli warm <cache-dir> [--seed <cache-dir>]... [--shaders <dump-dir>]... [--workers <n>] [--dry-run] [--verbose] [--json <report.json>]
hamlet-cli compile-shaders <dir> [--json <report.json>] [--no-val] [--only <substr>] [--code-va <hex>] [--disasm <hash>]
hamlet-cli inspect <pe-file> [--json <report.json>]
hamlet-cli scan-shaders <dir-or-bin> [--json <report.json>]
hamlet-cli scan-embedded <file> [--json <report.json>]
```

### Booting a Title

```powershell
$env:HAMLET_CACHE_DIR        = "<path-to-cache>"
$env:HAMLET_SHADER_CACHE_DIR = $env:HAMLET_CACHE_DIR
$env:HAMLET_PLS_DIR          = "<path-to-pls>"
$env:HAMLET_TEMP_DIR         = "<path-to-temp>"
$env:HAMLET_SAVE_DIR         = "<path-to-saves>"
$env:HAMLET_SAVE_MODE        = "persist"   # or "readonly" / "memory"

# Recommended shipped switches (all default ON as of Epoch 7)
$env:HAMLET_HW_RT               = "1"
$env:HAMLET_GPU_MARKERS         = "0"
$env:HAMLET_COMPUTE_WAVE32      = "1"
$env:HAMLET_DIRECT_MESH         = "1"
$env:HAMLET_DIRECT_MESH_EXPORT  = "1"
$env:HAMLET_NARROW_WAVE32       = "1"
$env:HAMLET_HUD                 = "1"

.\target\release\hamlet-cli.exe boot "<path-to-title.exe>" --vulkan
```

---

## Shader & Pipeline Cache / Offline Warm-Up

Hamlet persists compiled SPIR-V modules and Vulkan driver pipelines under `HAMLET_CACHE_DIR\v1\`:

```text
<cache-dir>\v1\
├── pipelines.bin               # Recorded PSO state & render-pass variants
├── recipes.bin                 # Key log of recorded draw/dispatch recipes
├── code\<hash>.bin             # Guest RDNA bytecode blobs captured at runtime
├── spirv\<compiler_id>.pack    # Compiled SPIR-V 1.6 pack (keyed by compiler & flags)
└── pipeline_cache.bin          # Serialized Vulkan VkPipelineCache (driver ISA)
```

### 1. First Run (Required Before Offline Warm-Up)
`hamlet-cli warm` does **not** extract shaders directly from a title executable on disk — it compiles from the recorded `pipelines.bin` recipes and `code\<hash>.bin` blobs captured while running the title.

On a fresh setup:
1. Boot and play the title once with `HAMLET_CACHE_DIR` set.
2. Hamlet compiles pipelines asynchronously on background worker threads as they are first seen, automatically recording `pipelines.bin`, `code\*.bin`, `spirv\*.pack`, and `pipeline_cache.bin`.

*(Never commit or redistribute `v1\code\*.bin` or `v1\spirv\*.pack` — those contain bytecode derived from your local copy of the title.)*

### 2. Offline Cache Warm-Up (`hamlet-cli warm`)
Use `hamlet-cli warm` whenever:
- **Hamlet's compiler changes** (new `CODEGEN_EPOCH` or `compiler_id`),
- **Your GPU driver updates** (invalidating `pipeline_cache.bin`), or
- You want to finish compiling every recorded shader/pipeline offline before playing.

**Critical requirement:** `hamlet-cli warm` **must** run with the exact same device- and codegen-affecting environment variables as live play (`HAMLET_HW_RT`, `HAMLET_GPU_MARKERS`, `HAMLET_SPARSE_VA`, `HAMLET_EDS`, and the four wave/mesh flags). Changing device extensions (such as `HAMLET_GPU_MARKERS=1`) or codegen flags changes the cache identity and causes runtime misses.

```powershell
# Match live-play flags exactly
$env:HAMLET_HW_RT              = "1"
$env:HAMLET_GPU_MARKERS        = "0"
$env:HAMLET_COMPUTE_WAVE32     = "1"
$env:HAMLET_DIRECT_MESH        = "1"
$env:HAMLET_DIRECT_MESH_EXPORT = "1"
$env:HAMLET_NARROW_WAVE32      = "1"

# Warm in place (or migrate recipes/code from an older cache with --seed)
.\target\release\hamlet-cli.exe warm "<new-cache-dir>" `
  --seed "<old-cache-dir>" `
  --workers 12 `
  --json "<warm-report.json>"
```

- **Resumable:** `pipeline_cache.bin` and the `.pack` file flush periodically during warming, so interrupting and re-running `hamlet-cli warm` resumes from prior progress.
- **Worker count:** `--workers` defaults to `6` (clamped `1..=32`). Using `~75%` of logical cores (e.g., `12` on a 16-thread CPU) keeps the desktop responsive while compiling; the heaviest shaders compile first and throughput accelerates sharply after the opening minutes.
- **Additional shader dumps:** Pass `--shaders <dump-dir>` if you also captured `<Stage>_<hash>.bin` files via `boot --dump-shaders`.

---

## Environment Switches

### The Four Wave & Mesh Switches
These four switches are independent and intentionally distinct:

| Variable | Default | Purpose |
|---|---|---|
| `HAMLET_DIRECT_MESH` | `1` | Forwards guest `DispatchMesh` / NGG draws to `vkCmdDrawMeshTasks*` (`VK_EXT_mesh_shader`). |
| `HAMLET_COMPUTE_WAVE32` | `1` | Runs guest-native Wave32 compute shaders at subgroup size 32. |
| `HAMLET_DIRECT_MESH_EXPORT` | `1` | **Direct Mesh Export (Epoch 7):** writes `MeshEXT` outputs directly at `exp` sites instead of staging in `Workgroup` LDS arrays (reduces hot Mesh GS LDS from ~16.8 KiB to 512 B). Set `=0` to roll back to staged lowering. |
| `HAMLET_NARROW_WAVE32` | `1` | **Static Wave32 Narrowing (Epoch 7):** lowers `can_narrow_wave32`-verified guest Wave64 compute shaders onto 32-lane hardware subgroups while preserving Wave64 semantics. Set `=0` to roll back to Wave64. |

### Memory, Rendering & Runtime Switches

| Variable | Default | Purpose |
|---|---|---|
| `HAMLET_VRAM_MIRROR` | `1` | Coherent GDDR6 ReBAR VRAM mirror + write-back host shadow (ADR 0001). |
| `HAMLET_SPARSE_VA` | `1` | 32 × 2 GiB hardware sparse VA chunk array + chunk table (ADR 0002). Set `=0` to fall back to the software 64 KiB page table. |
| `HAMLET_HW_RT` | `0` (`1` recommended) | Enables hardware ray tracing (`VK_KHR_ray_query` + `VK_KHR_acceleration_structure`). |
| `HAMLET_EDS` | `1` | Enables `VK_EXT_extended_dynamic_state` pipeline deduplication. |
| `HAMLET_PS_WAVE32` | `1` | Requests Wave32 for subgroup-independent fragment shaders. |
| `HAMLET_PIPELINE_CACHE` | `1` | Set `=0` to disable on-disk `pipeline_cache.bin`. |
| `HAMLET_RELEASE_WARM_CACHE` | `0` | Opt-in low-RAM mode: releases the large warm `VkPipelineCache` after startup prebuild drains, merging future gameplay misses back into disk on save. |
| `HAMLET_COMPILE_WORKERS` | `8` | Background pipeline compile threads during startup (`HAMLET_COMPILE_WORKERS_3D`, default `2`, caps non-urgent workers during live 3D). |
| `HAMLET_PIPELINE_WAIT_MS` | `4` | Per-frame wait budget on the present thread for async pipelines (`0` = never stall present). |
| `HAMLET_SAVE_MODE` | `persist` | `XGameSave` mode: `persist`, `readonly`, or `memory`. |

### Validation & Diagnostics

| Variable | Default | Purpose |
|---|---|---|
| `HAMLET_VALIDATION` | `0` | Set `=1` to enable Vulkan Validation Layers + Synchronization Validation. |
| `HAMLET_GPU_MARKERS` | `0` | Set `=1` to enable `VK_EXT_device_fault` / GPU marker attribution (changes driver cache compatibility). |
| `HAMLET_PIPE_STATS` | `0` | Set `=1` to log `VK_KHR_pipeline_executable_properties` (LDS, VGPR, SGPR, scratch) without overwriting `pipeline_cache.bin`. |
| `HAMLET_HUD` | `0` | Set `=1` to draw the live performance/VRAM/RAM HUD overlay. |
| `HAMLET_PRESENT_TIMING` | `0` | Set `=1` to log periodic present/frame breakdown lines (`HAMLET_PRESENT_TIMING_MS` sets threshold). |
| `HAMLET_MESH_DIAG` | `0` | Enables mesh vertex/primitive diagnostic readback counters. |
| `HAMLET_LEGACY_CFG` / `HAMLET_LEGACY_BDA` | `0` | Rollback flags for legacy `OpSwitch` CFG or legacy BDA lowering. |

---

## License

Clean-room Rust implementation using permissive open-source dependencies (MIT / Apache-2.0 / BSD).
