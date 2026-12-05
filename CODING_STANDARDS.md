# Hamlet Coding Standards

Loaded during code review (`$code-review` Standards axis). Mechanical rules (compiler warnings, test suite, poison-safe lock checks, naming guardrails) are enforced by `tools/check.ps1`; this file covers judgement-call invariants that deterministic linters cannot prove.

## 1. Lock Hierarchy & Concurrency
- **No cross-crate callbacks under locks:** Never invoke a callback into another crate (`hamlet-vk` -> `hamlet-d3d12x` / `hamlet-hle`) while holding a `Mutex` or `RwLock`. On Windows `SRWLOCK`, a recursive `read()` deadlocks immediately when any writer queues in between.
- **Leaf-lock discipline:** Keep `XMem` and `VEH` handlers as leaf boundaries. Inside `XMem::state()`, perform only OS virtual-memory calls and lock-free atomic updates; defer cross-crate notifications outside the lock wherever possible.
- **Lock-free fast path in VEH:** Tier 3 write-fault handling (`PAGE_READONLY` -> `PAGE_READWRITE`) acquires zero locks and performs zero heap allocations. Any slow readback path must document its exact lock order and never share a lock with code that can fault inside it.
- **Serialize page protection changes:** Any path tightening memory protection (`PAGE_READONLY`, `PAGE_NOACCESS`) must synchronize with active kernel I/O guards (`TIER3_PROTECT_LOCK` / `io_pin_count`) so Win32 syscalls (`ReadFile`, `DeviceIoControl`, `ReadFileScatter`, DirectStorage) never receive `ERROR_NOACCESS`.

## 2. `unsafe` & `SAFETY` Soundness
- **Prove lifetime for every reachable address class:** A `SAFETY` comment on raw pointer reads/writes (`copy_nonoverlapping`, `from_raw_parts`) must hold for *every* address class that can enter the function. Holding `POOL_REGISTRY.read()` protects `pool.cpu_view` pages only — private `VirtualAlloc` pages must either hold `WRITE_WATCH_RANGES.read()` or use fault-free `sys::try_read_into` / `sys::try_write`.
- **Structural write-only ReBAR:** Never expose raw readable CPU pointers into Write-Combined ReBAR (`mem_type=2`) slabs; CPU reads must go through `HOST_CACHED` (`mem_type=3`) staging.
- **No large stack buffers on title threads:** VEH and thunk entry points run on title threads with small stacks; avoid stack-allocating multi-KiB buffers (`[u8; 65536]`) inside handlers.

## 3. GPU <-> CPU Memory Coherency
- **Real extents over fixed guesses:** Derive buffer, UAV, copy, and query spans from the bound D3D12 descriptor or resource range — never silently truncate with fixed 4 KiB/64 KiB guesses or arbitrary drop caps.
- **Trackability precondition:** Never promote a host page into a separate VRAM copy unless CPU writes to that page are demonstrably tracked (`is_pool_host_va` or `is_write_watched`).
- **Dual-path completeness:** Every GPU-write claim, exclusion, promotion, and invalidation path must account for:
  1. High-window GPU-only reservations (`gpu_only_reservation_of` / guest-VA mapping),
  2. Multi-alias Win32 section views (all title aliases redirect to one canonical slot),
  3. Sub-page 4 KiB preservation (never overwrite unrelated live `MEM_PRIVATE` CPU heap bytes during GPU write-backs or collision flushes),
  4. `ReadProcessMemory` (`sys::try_read`) failure on `PAGE_NOACCESS` pages (textures/volumes must read via `pool.cpu_view` or `overlay_mirrored_reads`).
- **Strict order on state transitions:** In Tier 3 fault handling, restore `PAGE_READWRITE` *before* setting `tier3_dirty`; in Tier 3 re-arm, clear `tier3_dirty` -> arm `PAGE_READONLY` -> copy from `pool.cpu_view`; in readbacks, check `producing_epoch` before clearing `VramGpuDirty`.

## 4. Feature Flags, Rollback & Scope
- **Clean rollback:** Every new runtime/compiler feature stays gated behind an env flag whose `"0"` / `"false"` / `"off"` value reverts cleanly to the prior baseline with `0` VVL errors.
- **Root-cause fixes:** Fix hardware, compiler, or runtime root causes directly; keep ADRs (`docs/adr/`) updated when an implementation decision deliberately amends an earlier ADR.
