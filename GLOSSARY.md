# Hamlet

Clean-room Xbox Series X|S to Windows Vulkan 1.4 compatibility layer translating unified-memory D3D12.X workloads and RDNA 2 shaders onto discrete Windows GPUs.

## Language

### Unified Memory Residency

**Host Shadow**:
The authoritative Write-Back cached system-RAM backing of a guest allocation where CPU reads, Win32 section aliasing, and DirectStorage writes always operate at full DDR5 speed.
_Avoid_: CPU copy, host mirror, staging RAM

**Physical Mirror Page**:
A 64 KiB device-memory residency slot keyed by guest physical/host page rather than guest virtual address, ensuring aliased virtual mappings observe identical bytes.
_Avoid_: Remap slot, virtual mirror, dst-page cache

**Page Owner State**:
The per-64-KiB coherency state (`HostClean`, `VramClean`, `VramGpuDirty`, or `PinnedHost`) defining whether the **Host Shadow** or **Physical Mirror Page** holds the newest bytes and whether the page stays off VRAM.
_Avoid_: Dirty flag, sync mode

**Spill Slab**:
A native Vulkan host-cached system-RAM allocation holding evicted or `PinnedHost` pages so sparse GPU virtual memory remains valid without external host-pointer imports.
_Avoid_: PCIe fallback, host import tile

**VRAM Watermark**:
The hard total device-memory ceiling (`13.5 GiB` on 16 GiB cards) at which Hamlet evicts the coldest **Physical Mirror Page** entries to **Spill Slab** memory to prevent OS paging freezes.
_Avoid_: VRAM cap, OOM limit

### Virtual Address Translation

**Sparse VA Chunk**:
One contiguous 2 GiB hardware sparse buffer slice covering a fixed 2 GiB band of the 64 GiB guest virtual address space, populated with **Physical Mirror Page** and **Spill Slab** tiles at 64 KiB granularity.
_Avoid_: Sparse slab, page band

**Chunk Table**:
The 256-byte lookup table mapping the top bits of a guest virtual address to the base device address of its **Sparse VA Chunk**.
_Avoid_: L1 page table, sparse directory

### Shader Compilation

**Direct Mesh Export**:
Writing guest mesh vertex, parameter and primitive exports straight into Vulkan `MeshEXT` outputs when the shader's `GS_ALLOC_REQ` completes in an earlier barrier phase than all of its exports (counting an alloc sent right after a barrier from a pure scalar prefix as completing before that barrier), instead of staging them in Workgroup LDS arrays.
_Avoid_: Zero-LDS epilogue, fast export

**Wave32 Narrowing**:
Static lane-safety verification that lowers a guest Wave64 compute shader onto 32-lane host subgroups, one guest half-wave per subgroup, when no lane operation crosses the half-wave boundary. Mesh shaders are verified but never narrowed (deferred to M7-V4).
_Avoid_: Force Wave32, wave shrink


