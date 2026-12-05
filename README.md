# Hamlet

> **Private Repository — Clean-Room Development Only**  
> All code in this repository is written 100% clean-room in pure Rust (edition 2024) from public hardware/API specifications and live runtime telemetry. Do **not** commit proprietary binaries, assets, saves, shader dumps, or non-permissive code. Refer to the target workload exclusively as **"the title"** across code, comments, logs, PRs, and docs.

Hamlet is a clean-room **Xbox Series X|S → Windows** compatibility layer built directly on **Vulkan 1.4** and **Direct SPIR-V 1.6** (zero C++/LLVM compiler backend dependencies), targeting **AMD RDNA 3** (`gfx1101`, RX 7800 XT, stock 2 s Windows TDR) at full native quality including Hardware Ray Tracing (`VK_KHR_ray_query` / `VK_KHR_acceleration_structure`) and `VK_EXT_mesh_shader`.

---

## Current Status

The title boots, renders full 3D scenes with HW RT, MeshEXT, and audio, and passes **Vulkan Validation Layers + Synchronization Validation (`HAMLET_VALIDATION=1`) with 0 errors and 0 warnings**.

We are currently in **Milestone 7 (Performance & Memory Architecture)** — working toward a locked **30+ FPS** floor (`≤ 33.3 ms`) and **45–60+ FPS** (`16–22 ms`) stretch ceiling.

| Subsystem / Metric | Current State (RX 7800 XT, Native Quality + HW RT) |
|---|---|
| **Memory Architecture** | Coherent GDDR6 ReBAR VRAM Mirror + `HOST_CACHED` Spill Slabs (`0 MiB` legacy `VK_EXT_external_memory_host` imports) |
| **Shader Addressing** | Hardware **Dual Sparse VA** (`32 × 2 GiB` RW + RO chunks, 512-byte L1 Chunk Table, K$-cached `s_load_*` SMEM) |
| **GPU Frame Time** | **`66.4 ms`** Interior (`-50%` vs `132 ms`) · **`84.3 ms`** Exterior (`-25%` vs `113 ms`) |
| **VRAM Usage** | **`10.1 GiB`** `DEVICE_LOCAL` / `15.0 GiB` WDDM budget (`~3.2 GiB` ReBAR Mirror, `~2.9 GiB` RTs, `~2.0 GiB` Tex, `~0.7 GiB` HW RT) |
| **Host RAM** | **`~19.4 GiB`** Working Set (`~1.3 GiB` Rust heap) |
| **Real CPU Work** | **`~26.8 ms`** median (`~10 ms` Vulkan record, `~9.6 ms` mirror sync, `~4.4 ms` tex/sparse) |
| **Quality / Stability Bar** | `0` VVL errors, `0` SyncVal hazards, `0` compiler warnings, `spirv-val --target-env vulkan1.4` clean |

---

## Roadmap & Where We Need Help

| Phase | Scope | Status | Target Impact |
|---|---|---|---|
| **M7-V1** | Coherent GDDR6 VRAM Mirror (`ReBAR` + `Spill Slabs`, 3-tier dirty tracking) | Done | Eliminates PCIe 4.0 bottleneck (`28.8 → 279 GB/s`) |
| **M7-V2 / V2.5** | Hardware Dual Sparse VA (`32 × 2 GiB` RW/RO chunks + K$ `SMEM` + coherency hardening) | Done (`V2.5b`) | Removes software PT overhead (`-25%` to `-50%` GPU ms) & GPU-fence stalls |
| **M7-V3** | **Direct `MeshEXT` Export** (`-97%` LDS: `16.9 KiB → 512 B`) + static **Wave32 Narrowing** | **Up Next** | **30+ FPS Floor Gate** (`≤ 30 ms p50`, `≤ 33.3 ms p95`) |
| **M7-V4** | **Pure-Rust Mid-Level SSA IR (`hamlet-ir`)** — copy/const prop, DCE, CSE, scalarization | Planned | Cuts shader `.text` & VGPR pressure → GPU `~16–22 ms` |
| **M7-V5** | **CPU `record` / `psrv` trimming** + configurable frame pacing (`SetFrameIntervalX`) | Planned | **45–60+ FPS Stretch Ceiling** (`≤ 16.7–22 ms`) |

**Highest-leverage areas for contributors:**
- **Shader Compiler / SPIR-V (`hamlet-rdna`, `hamlet-ir`, `hamlet-spv`):** Direct `MeshEXT` export lowering, static Wave32 narrowing proofs, and pure-Rust SSA optimization passes.
- **Vulkan Runtime & Memory Coherency (`hamlet-vk`, `hamlet-d3d12x`):** Eliminating remaining synchronous GPU readback stalls, BVH refit throughput, and CPU command-recording overhead.
- **HLE / Platform (`hamlet-hle`, `hamlet-pe`):** Win32/GDK kernel/storage/audio parity and long-soak stability.

---

## Workspace Layout

```text
crates/
├── hamlet-rdna      # Clean-room RDNA 2 (gfx1030) ISA decoder, disassembler & encoder
├── hamlet-ir        # Pure-Rust typed SSA IR, structured CFG, EXEC/Wave64 modeling & passes
├── hamlet-spv       # Zero-dependency SPIR-V 1.6 emitter (PSB64, MeshEXT, RayQuery, Sparse VA)
├── hamlet-vk        # Vulkan 1.4 runtime, VramMirrorPool, Dual Sparse VA, HW RT, Swapchain
├── hamlet-d3d12x    # D3D12X frontend, descriptor/resource tracking, BVH builder, Mirror sync
├── hamlet-mem       # Virtual memory layout, page tracking & allocation primitives
├── hamlet-pe        # PE loader, relocation, TLS patching & import resolution
├── hamlet-hle       # High-level OS / GDK / XMem / GameInput / XGameSave / audio thunks + hamlet-cli
├── hamlet-diag      # GPU timestamps, crash breadcrumbs, VVL verifier & capture hooks
└── hamlet-m1-bench  # Microbenchmarks & hardware ablation probes
```

### Architecture & Standards Docs (Read Before Coding)
- [`CODING_STANDARDS.md`](CODING_STANDARDS.md) — Rust, `unsafe`, concurrency, and Vulkan coding standards.
- [`GLOSSARY.md`](GLOSSARY.md) — Canonical domain terminology (`Host Shadow`, `Spill Slab`, `Sparse VA Chunk`, etc.).
- [`docs/adr/`](docs/adr/) — Architectural Decision Records:
  - [`0001-coherent-gddr6-vram-mirror.md`](docs/adr/0001-coherent-gddr6-vram-mirror.md)
  - [`0002-hardware-sparse-va-chunk-table.md`](docs/adr/0002-hardware-sparse-va-chunk-table.md)
  - [`0003-pure-rust-ssa-ir-and-meshext-occupancy.md`](docs/adr/0003-pure-rust-ssa-ir-and-meshext-occupancy.md)

---

## Prerequisites & Local Setup

- **OS:** Windows 11 (x64, stock 2 s Windows TDR — do not raise TDR)
- **GPU:** AMD RDNA 3 (tested on RX 7800 XT 16 GiB with Resizable BAR enabled; latest Adrenalin Vulkan 1.4 driver)
- **Toolchain:** Rust `edition = "2024"` (`rustup` stable MSVC)
- **Vulkan SDK:** LunarG Vulkan SDK (provides `spirv-val`, `VK_LAYER_KHRONOS_validation`, and Synchronization Validation)
- **Workload Binary (External):** Keep any local test binary strictly **outside** this repository.

---

## Building & Testing

> **Note:** Vulkan crate tests (`hamlet-vk`, `hamlet-d3d12x`) share a live Vulkan device and must be run with `-- --test-threads=1`.

```powershell
# Type-check & warnings check
$env:RUSTFLAGS = "-D warnings"
cargo check --workspace --tests

# Build release binary (hamlet-cli)
cargo build --release -p hamlet-hle

# Run pure-CPU compiler / ISA / IR / SPIR-V tests
cargo test --release -p hamlet-rdna -p hamlet-ir -p hamlet-spv -p hamlet-mem -p hamlet-pe

# Run Vulkan / D3D12X runtime tests (single-threaded for GPU isolation)
cargo test --release -p hamlet-vk -p hamlet-d3d12x -- --test-threads=1

# Run hardware microbenchmarks
cargo run --release -p hamlet-m1-bench -- --all
```

### Booting via `hamlet-cli`
```powershell
$env:HAMLET_HW_RT = "1"
$env:HAMLET_HUD = "1"
$env:HAMLET_VALIDATION = "0"         # Set to "1" for VVL + Sync Validation gate
$env:HAMLET_SAVE_MODE = "readonly"   # Isolated readonly save mode for testing
$env:HAMLET_CACHE_DIR = ".\runtime-data\cache"
$env:HAMLET_SAVE_DIR  = ".\runtime-data\saves"
$env:HAMLET_TEMP_DIR  = ".\runtime-data\temp"
$env:HAMLET_PLS_DIR   = ".\runtime-data\pls"

.\target\release\hamlet-cli.exe boot "X:\path\to\title.exe" --vulkan
```

---

## Contributor Rules

1. **Clean-Room & Permissive Only:** MIT / Apache-2.0 / BSD dependencies only. No copying non-permissive code or shipping proprietary artifacts.
2. **Root-Cause Fixes Only:** Fix compiler, memory-coherency, and hardware-state root causes directly. Never clamp NaNs, skip broken shaders, downgrade native quality, or patch binaries.
3. **Zero-Warning / Zero-VVL Bar:** Every PR must pass `RUSTFLAGS="-D warnings"`, `spirv-val --target-env vulkan1.4` on changed SPIR-V emission, and `HAMLET_VALIDATION=1` (VVL + SyncVal) with `0` errors, `0` warnings, `0` TDRs/faults, and `0` visual regressions.
4. **No Sensitive Data in Git:** Never commit title binaries, saves, `runtime-data/`, captures/screenshots, or local machine paths.
