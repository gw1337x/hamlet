# 32 × 2 GiB Hardware Sparse VA Array with 256-Byte L1 Chunk Table

Hamlet replaces the per-64-KiB software BDA page table (`8 MiB`) with **32 × 2 GiB hardware sparse `VkBuffer`s** (`SPARSE_BINDING | SPARSE_RESIDENCY | SPARSE_ALIASED`, 64 KiB granularity) indexed by a **256-byte `chunk_base[32]` L1 table** (`chunk_base[guest_va >> 31] + (guest_va & 0x7FFF_FFFF)`), reusing the existing `page_table_bda` push-constant slot and retaining the software 64 KiB table strictly behind `HAMLET_SPARSE_VA=0` as a debug/fallback mode.

## Considered Options

- **Single 4–48 GiB hardware sparse `VkBuffer`:** Rejected because `amdvlk64.dll` caps `maxBufferSize = 2 GiB` (`0x8000_0000`) and Vulkan 1.4 `VUID-VkBufferCreateInfo-size-06409` applies unconditionally to sparse buffers (failing `Validation=1`).
- **Keep software 64 KiB page table + aligned no-straddle fast paths only:** Rejected because RX 7800 XT LLPC ablations proved removing straddle helpers alone cuts GFX1101 `.text` by only `-13%..-19%`, whereas the 32 × 2 GiB sparse L1 chunk table cuts `.text` by `-42.5%..-44.2%` on Mesh GS and `-36.2%..-37.9%` on MAT-115K, frees `18–22` Mesh SGPRs, speeds LLPC compilation `1.67×–2.58×`, and runs at `278.9 GB/s` (`0.0%` hardware sparse TLB penalty).

## Consequences

- **Pre-frame coalesced sparse binding:** Contiguous 64 KiB runs merge into single multi-megabyte `VkSparseMemoryBind` entries, and non-conflicting `CopyPageMappingsBatchX` remaps hoist into one pre-frame `vkQueueBindSparse` batch on a dedicated queue (avoiding WDDM `UpdateGpuVirtualAddress` multi-ms serialization and unnecessary command-buffer splits; mid-frame split occurs only on true same-destination overwrite conflicts).
- **Zero straddle branches in shaders:** `GuestAliasSpace` never places a low-space buffer across a 2 GiB chunk boundary and pads rare sub-64-KiB host views into aligned 64 KiB slots; in the title-addressed 24 GiB high window, naturally aligned power-of-two loads (`98.3%–99.1%`, `0%` sub-dword) cannot straddle 2 GiB boundaries (any statically unaligned multi-dword high-window access can guard or assert if ever observed).
- **Hardware guard bands (`residencyNonResidentStrict`):** Low 16 MiB and high 256 MiB guard bands remain unbound in sparse buffers so hardware guarantees zero-read and drop-write with zero shader instructions; software store-diagnostic tags (`ADOPTED_TAG` / `CMDMEM_TAG`) remain available via `HAMLET_SPARSE_VA=0`.
- **Requires native `VkDeviceMemory`:** Directly depends on [ADR 0001](0001-coherent-gddr6-vram-mirror.md) (`mem_type=2` mirror slabs + `mem_type=3` Spill Slabs) because `amdvlk64.dll` forbids `VK_EXT_external_memory_host` inside sparse buffers (`VUID-VkBufferCreateInfo-pNext-00920`).

## Amendment (2026-12-05): GFX1101 Hardware SMEM PRT Fault & 2 GiB Chunk-Tail Safety

Live RX 7800 XT (GFX1101, `amdvlk64.dll 26.10.1`) bring-up during Phase M7-V2 Tickets 04–05 established two hardware/correctness amendments to the original design:

1. **VMEM Lowering for Sparse Guest Buffer Loads vs. K$-Cached `s_load_b64` Chunk Table Lookups:**
   - On AMD RDNA 3 (GFX1101), SMEM scalar loads (`s_load_*` via SQC/K$) targeting an unbound sparse PRT page do **not** apply VMEM `residencyNonResidentStrict` zero-return and instead fault/abort the wave.
   - Accordingly, when sparse VA is active, `hamlet-spv` emits `NonPrivatePointer` (`0x20`) (and omits `NonWritable`) on guest `PhysicalStorageBuffer` `OpLoad` instructions (`guest_psb_load_mem_ops`). Verified via `VK_KHR_pipeline_executable_properties` on pure read-only compute and pixel shaders (0 `PhysicalStorageBuffer` stores), AMD LLPC lowers `NonPrivatePointer` to LLVM `load atomic ... unordered`, which always emits L1$-cached (`glc=0`, `slc=0`, `dlc=0`) VMEM `global_load_*` — returning `0` cleanly on unbound low-guard, poison, unmapped, and OOB pages with `0` TDRs.
   - Meanwhile, the permanently resident 256-byte **Chunk Table** lookup (`load_psb_u64` via `NonWritable` `ty_ptr_psb_u64_struct`, without `NonPrivatePointer`) remains K$-cached scalar `s_load_b64` in GFX1101 ISA.

2. **Branchless 2 GiB Chunk-Tail Bounds Clamp, Chunk-Safe Typed Loads & `bvh_refit` Guard/Poison/Tail Checks:**
   - **Branchless 2-ALU chunk-tail clamp (`translate_sparse_va_sized`):** Multi-byte guest accesses (`access_bytes > 1`) check `(lo32 & 0x7FFF_FFFF) <= (0x8000_0000 - access_bytes)` branchlessly alongside `hi32 < 16` and clamp any chunk-tail overrun directly to `chunk_base[0] + 0` inside the permanently unbound 16 MiB low guard band, preventing a single wide access from overrunning `chunk_buffer[c]` and escaping `residencyNonResidentStrict`.
   - **Chunk-safe typed-load fallback (`load_guest_dwords_chunk_safe`):** Unaligned multi-dword typed/MUBUF loads that could legally straddle a `2 GiB` chunk boundary in the high window fall back cleanly to per-dword chunk-translated loads rather than overrunning a chunk end.
   - **Internal `bvh_refit` software guard/poison/tail checks (`bvh_refit_leaves.comp`, `bvh_refit_boxes.comp`):** Because BVH refit shaders abort invalid jobs whenever `pt_translate_bytes(gva, bytes) == 0ul` (just as `base == null_bda` does in legacy PT mode), sparse **Chunk Table** mode (`pc.null_bda == 0ul`) explicitly rejects `[0, 16 MiB)` low guard, `[0xF000_0000, 4 GiB)` poison window (and spans crossing into poison), `>= 64 GiB` OOB, and `2 GiB` chunk-tail overruns by returning `0ul`, while keeping contiguous multi-dword reads across 64 KiB seams inside each 2 GiB chunk.

## Amendment (2026-12-05): Zero-Copy `RebarSlabPool` Binding & Sparse-Mode `Spill Slab` `VramGpuDirty` Coherency

Final Phase M7-V2 integration (`HAMLET_SPARSE_VA=1` default ON) adds two native-memory residency rules:

1. **Zero-copy native `RebarSlabPool` sparse binding (`host_mem.rs`, `page_table.rs`):**
   - `RebarSlabPool` already backs title-owned `D3D12_HEAP_TYPE_DEFAULT` committed buffers directly in native `DEVICE_LOCAL` ReBAR `VkDeviceMemory` (never `VK_EXT_external_memory_host`). Sparse VA binds those 64 KiB pages directly from `HostMemoryImporter::lookup_native_rebar_page` / `lookup_native_rebar_by_bda` without duplicating them into a second `VramMirrorPool` ReBAR slab.
   - `VkPageTable::try_init_sparse` explicitly verifies that every sparse chunk's `memory_type_bits` covers `RebarSlabPool`'s memory type alongside `VramMirrorPool`'s ReBAR and Spill Slab memory types, every zero-copy bind calls `VramMirrorPool::detach_guest_pages_sync` so stale reverse mappings cannot overwrite it on mirror eviction/demotion, and `RebarSlabPool` slabs stay append-only until teardown after `VkPresenter`/`VkPageTable` drop.

2. **Sparse-mode `Spill Slab` `VramGpuDirty` tracking & direct `HOST_CACHED` readback (`vram_mirror.rs`):**
   - Because `VK_EXT_external_memory_host` cannot bind into sparse buffers (`VUID-VkBufferCreateInfo-pNext-00920`), `gpu_write_excluded` and `PinnedHost` buffer pages remain in native `HOST_CACHED` (`mem_type=3`) **Spill Slab**s under `HAMLET_SPARSE_VA=1` rather than detaching to `VkHostMemory`.
   - `VramMirrorPool` therefore tracks `VramGpuDirty` on Spill Slab pages in sparse mode and synchronizes GPU→HOST reads directly through `SlotPtr::spill_read_ptr()` after a queue-ordered `ALL_COMMANDS (MEMORY_WRITE) -> HOST (HOST_READ)` barrier + fence wait (zero staging copy, preserving structural write-only ReBAR `RebarWritePtr`, guarded by `active_sync_readbacks` and `producing_epoch == snap_epoch && snap_epoch <= submitted_epoch`).

## Amendment (2026-12-05): Dual Sparse VA 512-Byte Chunk Table (`chunk_base_rw[32]` + `chunk_base_ro[32]`) for K$-Cached SMEM `s_load_*`

Phase M7-V2.5 (`CODEGEN_EPOCH = 6`) permanently extends hardware sparse VA (`HAMLET_SPARSE_VA=1`; rolls back to legacy software page tables via `HAMLET_SPARSE_VA=0`) to restore K$-cached GFX1101 scalar SMEM loads (`s_load_*`) for non-GLC RDNA 2 SMEM instructions without reintroducing unbound-PRT faults:

- **512-byte Chunk Table (`page_table.rs`):** Expands the resident **Chunk Table** from `256` to `512` bytes:
  - `[0..256)` = `chunk_base_rw[32]`: `32 × 2 GiB` RW sparse buffers where unmapped/guard/poison pages remain `VK_NULL_HANDLE` (hardware PRT drop-write / zero-read for VMEM loads, GLC SMEM loads, stores, and atomics).
  - `[256..512)` = `chunk_base_ro[32]`: `32 × 2 GiB` RO sparse alias buffers pre-bound 100% (`128 × 16 MiB` binds per chunk at init) to a single `16 MiB` zero-initialized `DEVICE_LOCAL` Zero Slab (`sparse_zero_slab_memory`). Every RW sparse bind mirrors identically to `sparse_chunks_ro`, and every RW unbind re-binds the corresponding `sparse_chunks_ro` range back to `sparse_zero_slab_memory` so `chunk_base_ro` is 100% hardware-resident at all times.
- **SPIR-V Lowering (`hamlet-spv/src/emit.rs`):** Non-GLC SMEM loads (`ro == true`) translate via `chunk_base_ro` (`page_table_bda + 256 + (chunk_idx << 3)`), use `NonWritable`-decorated `PhysicalStorageBuffer` structs (`ty_ptr_psb_ro_*`), and omit `NonPrivatePointer` — verified on live RX 7800 XT (RDNA 3 / GFX1101) via `VK_KHR_pipeline_executable_properties` unit test (`seam_ab_sparse_va_readonly_shader_gfx1101_isa_and_execution`) to emit K$-cached GFX1101 `s_load_b128` (no `glc/slc/dlc`) returning `[0; 4]` cleanly on guard/poison/unmapped/OOB/straddle/unbound pages with `0` faults and `0` VVL errors. GLC SMEM loads (`glc = true`), VMEM loads, stores, and atomics continue using `chunk_base_rw` (`+0`) with `NonPrivatePointer` so writes can never touch `sparse_zero_slab_memory`.
