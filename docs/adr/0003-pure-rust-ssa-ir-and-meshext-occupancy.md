# Pure-Rust Mid-Level SSA IR, Direct MeshEXT Export & Sound Wave32 Lowering

Hamlet keeps its pure-Rust `hamlet-ir` → SPIR-V 1.6 → Vulkan 1.4 (AMD LLPC) pipeline and resolves the remaining Mesh GS and Compute execution walls in two flag-gated stages: Stage 1 ships **Direct MeshEXT Output Writes** (eliminating `16,384 B` of export-LDS staging whenever `GS_ALLOC_REQ` dominates exports) and static **`narrow_wave32`** lowering for Mesh GS + safe Wave64 Compute; Stage 2 upgrades `hamlet-ir` into a **pure-Rust mid-level SSA IR** (`HAMLET_SSA_IR=1`) performing cross-block SSA register promotion, Uniformity/Live-`EXEC` subgroup-op elimination, and `OOB_SELECT`/descriptor folding.

## Considered Options

- **External C++/LLVM direct AMDGCN backend:** Rejected because Probe C proved AMD LLPC scales cleanly down from `6.4×–7.15×` to `3.5×–4.0×` `.text` expansion on `SPARSE_BDA + LDS0` alone without changing LLPC, making a non-Rust C++/LLVM backend an unnecessary clean-room and maintenance burden.
- **Emitter-only peepholes without a mid-level SSA IR:** Rejected as the final destination because line-by-line emission over `240` `OpVariable Function` slots leaves `1,482–5,693` redundant `EXEC`/`VCC`/`BroadcastFirst`/`Ballot` ops and `224–256` VGPRs / `107` SGPRs intact, risking stalling near ~30 FPS instead of scaling toward 45–60+ FPS.
- **Big-bang SSA rewrite before residency / sparse VA:** Rejected to avoid multi-week dark-tunnel risk; staging quick occupancy wins alongside [ADR 0001](0001-coherent-gddr6-vram-mirror.md) and [ADR 0002](0002-hardware-sparse-va-chunk-table.md) verifies real FPS gains early and gives Stage 2 a strict parity oracle.

## Consequences

- **Mesh GS occupancy recovery:** Direct MeshEXT output writes drop `ldsUsageSizeInBytes` by `-97%` (`16,896 → 512 B`) and halve scratch spills (`96 → 32–48 B/lane`); static `narrow_wave32` doubles Mesh GS SIMD occupancy (`18.8% → 37.5%+`) and removes `25%` dead lanes on `8×6×1` Wave64 Compute (`cc3f6347`).
- **Compiler headroom & compile speed:** Replacing `240` `Function` variables with real SSA values and eliminating redundant `EXEC`/`BroadcastFirst`/`OOB_SELECT` targets `~2.0×–2.5×` GFX1101 `.text` expansion, pulls MAT-115K and top Mesh GS shaders off the `256`-VGPR / `107`-SGPR spill cliff, and cuts LLPC compile time `2×–4×` on top of [ADR 0002](0002-hardware-sparse-va-chunk-table.md)'s `1.7×–2.6×` speedup.
- **Parity safety:** Stage 2 ships behind `HAMLET_SSA_IR=1` so every shader can be A/B-validated (`spirv-val --target-env vulkan1.4` + `Validation=1` + visual parity) against the proven Stage 1 emitter.
