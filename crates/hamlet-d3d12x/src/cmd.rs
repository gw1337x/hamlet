//! `ID3D12CommandQueue`, `ID3D12CommandAllocator` and `ID3D12GraphicsCommandList` proxies.
//!
//! Queue `Signal` completes once the GPU finished the frame holding the work before it when the
//! Vulkan presenter runs (see [`crate::signals`]); headless it completes immediately. Command lists record telemetry plus a replayable
//! command stream ([`RecordedCmd`]); `ExecuteCommandLists` appends that stream to the
//! runtime's current frame and `PresentX` hands the frame to the Vulkan presenter (see
//! [`crate::vk_bridge`]). `CopyBufferRegion` / `CopyResource` perform the copy on the host
//! backing so uploads become visible to later CPU reads.

use crate::com::*;
use crate::gpu::{self, RootLayout};
use crate::proxy::{self, ProxyState, define_fallback, fallback_slots, iface, obj, rec, rt};
use crate::sys;
use crate::trace;
use crate::D3D12XRuntime;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub use hamlet_vk::{RecordedCmd, RenderTargetDesc, VertexBufferView};

/// Per-list cap on recorded commands; a list that never resets stops recording past it.
pub const MAX_RECORDED_CMDS_PER_LIST: usize = 1 << 20;
/// `D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT`.
const MAX_VERTEX_BUFFER_SLOTS: u32 = 32;

/// Timestamp frequency reported by `GetTimestampFrequency` (Hz).
pub const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

pub struct QueueState {
    pub desc: CommandQueueDesc,
    pub executed_lists: AtomicU64,
}

/// Root data dwords tracked per list (s8 .. s8 + 64; only s8..s15 reach the shader).
pub const ROOT_DATA_DWORDS: usize = 64;

/// Graphics state a list accumulates for packing user SGPRs at each draw.
pub struct GfxState {
    pub root_signature: usize,
    pub root_layout: Option<RootLayout>,
    /// Root data by `first_sgpr - 8` (descriptor tables as 32-bit guest addresses, root
    /// CBV/SRV/UAV as 64-bit guest addresses, constants as given).
    pub root_data: [u32; ROOT_DATA_DWORDS],
    pub vbs: [VertexBufferView; gpu::VB_SLOTS],
    /// Guest address of the block holding `vbs` (0 = rewrite before the next draw).
    pub vb_block: u64,
    pub rtvs: Vec<RenderTargetDesc>,
    pub dsv: Option<RenderTargetDesc>,
}

impl Default for GfxState {
    fn default() -> Self {
        Self {
            root_signature: 0,
            root_layout: None,
            root_data: [0; ROOT_DATA_DWORDS],
            vbs: [VertexBufferView::default(); gpu::VB_SLOTS],
            vb_block: 0,
            rtvs: Vec::new(),
            dsv: None,
        }
    }
}

impl GfxState {
    /// `(first root-data dword, dwords)` of root parameter `index`. Without a parsed layout
    /// every parameter is assumed to be one dword in order.
    fn param_slot(&self, index: u32) -> Option<(usize, u32)> {
        match &self.root_layout {
            Some(l) => l.params.get(index as usize).map(|p| ((p.first_sgpr - gpu::ROOT_SGPR_BASE) as usize, p.dwords)),
            None => Some((index as usize, 1)),
        }
    }

    fn set_root(&mut self, at: usize, values: &[u32]) {
        for (i, v) in values.iter().enumerate() {
            if let Some(d) = self.root_data.get_mut(at + i) {
                *d = *v;
            }
        }
    }
}

/// Compute root arguments a list accumulates (independent of the graphics root, as in D3D12).
pub struct ComputeRootState {
    pub root_signature: usize,
    pub root_layout: Option<RootLayout>,
    /// Root data in parameter order (`first_sgpr - ROOT_SGPR_BASE` of the layout).
    pub root_data: [u32; ROOT_DATA_DWORDS],
    /// One past the highest root dword written (used when no layout was parsed).
    pub written: usize,
}

impl Default for ComputeRootState {
    fn default() -> Self {
        Self { root_signature: 0, root_layout: None, root_data: [0; ROOT_DATA_DWORDS], written: 0 }
    }
}

impl ComputeRootState {
    fn param_slot(&self, index: u32) -> Option<(usize, u32)> {
        match &self.root_layout {
            Some(l) => l.params.get(index as usize).map(|p| ((p.first_sgpr - gpu::ROOT_SGPR_BASE) as usize, p.dwords)),
            None => Some((index as usize, 1)),
        }
    }

    fn set_root(&mut self, at: usize, values: &[u32]) {
        for (i, v) in values.iter().enumerate() {
            if let Some(d) = self.root_data.get_mut(at + i) {
                *d = *v;
                self.written = self.written.max(at + i + 1);
            }
        }
    }

    /// Root dwords the shader receives.
    pub fn total_dwords(&self) -> u32 {
        match &self.root_layout {
            Some(l) => l.total_dwords(),
            None => self.written as u32,
        }
    }
}

/// User SGPRs of one dispatch: the root data, then the directly indexed heap handles, packed
/// into the last SGPRs of the `user_sgpr_count` (see [`gpu::compute_root_base`]). Measured on
/// the title's post-loading compute shaders (phase 3A-1): with heap flags the count grows by
/// one per heap and the root still starts at s4, e.g. flags `0x400` + tables in s4, s5 +
/// two constants in s6, s7 -> resource heap in s8 (9 user SGPRs); flags `0xC00` + one table
/// in s4 -> heaps in s5, s6 (7). `None` when it does not fit.
pub fn pack_compute_user_sgprs(user_sgpr_count: u32, root: &ComputeRootState, heaps: DescriptorHeapBases) -> Option<[u32; 16]> {
    let total = root.total_dwords().min(16);
    let flags = root.root_layout.as_ref().map_or(0, |l| l.flags);
    let n_heaps = [ROOT_FLAG_RESOURCE_HEAP_DIRECTLY_INDEXED, ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED].iter().filter(|&&f| flags & f != 0).count() as u32;
    let base = gpu::compute_root_base(user_sgpr_count.min(16), total + n_heaps)?;
    let mut s = [0u32; 16];
    for i in 0..total as usize {
        s[base as usize + i] = root.root_data[i];
    }
    place_heap_bases_at(&mut s, flags, (base + total) as usize, heaps);
    Some(s)
}

/// A `Write{32,64}BitValueBottomOfPipeX` performed when the list executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipeWrite {
    pub dst: u64,
    pub value: u64,
    pub bytes: u8,
}

/// Recorded `Wait{32,64}BitValueX` sync condition (`D3D12_COMPARISON_FUNC` in `op`, `7` = `>=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitOp {
    pub cmd_idx: usize,
    pub va: u64,
    pub op: u32,
    pub val: u64,
    pub is_64: bool,
}

/// Unified record-order sync event inside a command list so `Write` and `Wait` at the same
/// `cmd_idx` preserve exact causal order (preventing intra-frame ping-pong deadlocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncOp {
    Wait(WaitOp),
    Write { cmd_idx: usize, write: PipeWrite, is_timestamp: bool },
}

/// `HAMLET_WAIT64_SCHED=0` disables cross-queue segment deferral (A/B switch; default ON).
pub(crate) fn wait64_sched_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("HAMLET_WAIT64_SCHED").is_ok_and(|v| v == "0"))
}

/// Evaluate standard `D3D12_COMPARISON_FUNC` (`1=NEVER .. 8=ALWAYS`, `7=GREATER_EQUAL`).
pub(crate) fn eval_wait_cmp(op: u32, cur: u64, target: u64) -> bool {
    match op {
        1 => false,
        2 => cur < target,
        3 => cur == target,
        4 => cur <= target,
        5 => cur > target,
        6 => cur != target,
        7 => cur >= target,
        8 => true,
        _ => cur >= target,
    }
}

/// One slice of a submitted command list bounded by `Wait{32,64}BitValueX` / `Write*BottomOfPipeX`.
struct QueueSegment {
    queue: usize,
    enqueue_seq: u64,
    was_deferred: bool,
    /// `true` for segments 1..N produced by splitting a single command list on
    /// `Write*BottomOfPipeX` / `Wait*X` boundaries. A same-queue continuation with no wait
    /// needs no synthetic cross-CL boundary `GpuBarrier`.
    is_cl_continuation: bool,
    waits: Vec<WaitOp>,
    cmds: Vec<RecordedCmd>,
    bvh_ops: Vec<(usize, crate::bvh::BvhCmd)>,
    writes: Vec<(PipeWrite, bool)>,
    /// Deferred `Queue::Signal(fence, val)` entries attached to this segment (add-ref'd proxies).
    signals: Vec<(usize, u64)>,
    /// Deferred `CopyPageMappings*X` CPU-side `texsrc` + dirty-mark updates applied when this
    /// segment is actually emitted (not early at enqueue time).
    page_map_steps: Vec<PageMapStep>,
}

impl Drop for QueueSegment {
    fn drop(&mut self) {
        for (fence, _) in self.signals.drain(..) {
            unsafe { proxy::com_release(fence as *mut c_void) };
        }
    }
}

/// Maximum entries retained per logical memory / fence tracking map before evicting the
/// oldest half by last-write generation age (bounds memory across multi-hour sessions while
/// retaining recently written sync addresses).
const MAX_LOGICAL_MEM_ENTRIES: usize = 4096;

fn insert_bounded<K: Eq + std::hash::Hash + Copy, V: Copy>(
    map: &mut std::collections::HashMap<K, (V, u64)>,
    gen_ctr: &mut u64,
    key: K,
    val: V,
) {
    *gen_ctr = gen_ctr.wrapping_add(1);
    let g = *gen_ctr;
    if map.len() >= MAX_LOGICAL_MEM_ENTRIES && !map.contains_key(&key) {
        let mut gens: Vec<u64> = map.values().map(|&(_, wg)| wg).collect();
        let mid = gens.len() / 2;
        let (_, &mut cutoff, _) = gens.select_nth_unstable(mid);
        map.retain(|_, &mut (_, wg)| wg > cutoff);
    }
    map.insert(key, (val, g));
}

/// Per-runtime cross-queue `Wait{32,64}BitValueX` / `Write*BottomOfPipeX` segment scheduler.
///
/// Each `ID3D12CommandQueue` owns a strict FIFO of [`QueueSegment`]s. A queue's head segment
/// emits as soon as every [`WaitOp`] in `waits` is satisfied by `logical_mem` / live memory /
/// fence state; its `writes` immediately publish to `logical_mem` (and queue to
/// `DeferredSignals`), unblocking other queues waiting on them. Always selecting the ready head
/// with the smallest `enqueue_seq` guarantees starvation-free causal execution.
#[derive(Default)]
pub(crate) struct Wait64Scheduler {
    queues: std::collections::HashMap<usize, std::collections::VecDeque<QueueSegment>>,
    logical_mem64: std::collections::HashMap<u64, (u64, u64)>,
    logical_mem32: std::collections::HashMap<u64, (u32, u64)>,
    logical_fences: std::collections::HashMap<usize, (u64, u64)>,
    write_gen: u64,
    last_emitted_queue: Option<usize>,
    next_seq: u64,
    deferred: u64,
    satisfied: u64,
    forced_drains: u64,
    segments: u64,
    forced_logs: u64,
}

impl Wait64Scheduler {
    pub(crate) fn stats(&self) -> [u64; 4] {
        [self.deferred, self.satisfied, self.forced_drains, self.segments]
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.queues.values().any(|q| !q.is_empty())
    }

    /// Fire any attached pending `Queue::Signal` fence values and drop all pending segments
    /// (releasing their add-ref'd fence proxies) during presentation shutdown.
    pub(crate) fn clear_pending(&mut self, rt: &D3D12XRuntime) {
        for (_, mut fifo) in self.queues.drain() {
            while let Some(mut seg) = fifo.pop_front() {
                for (fence_ptr, val) in seg.signals.drain(..) {
                    let fp = fence_ptr as *mut c_void;
                    if let Some(f) = rt.fence_state(fp) {
                        f.signal(val);
                    }
                    unsafe { proxy::com_release(fp) };
                }
            }
        }
    }

    fn set_mem64(&mut self, va: u64, val: u64) {
        insert_bounded(&mut self.logical_mem64, &mut self.write_gen, va, val);
    }

    fn set_mem32(&mut self, va: u64, val: u32) {
        insert_bounded(&mut self.logical_mem32, &mut self.write_gen, va, val);
    }

    fn set_fence(&mut self, fence_ptr: usize, val: u64) {
        insert_bounded(&mut self.logical_fences, &mut self.write_gen, fence_ptr, val);
    }

    fn live_mem64(&self, rt: &D3D12XRuntime, va: u64) -> u64 {
        if let Some(fp) = rt.fence_at_address(va) {
            let real = rt.fence_state(fp).map_or(0, |f| f.value.load(Ordering::Acquire));
            let logical = self.logical_fences.get(&(fp as usize)).map_or(0, |&(v, _)| v);
            return logical.max(real);
        }
        if let Some(h) = rt.gpu.host_of_guest(va) {
            if let Some(b) = sys::try_read(h as usize, 8) {
                return u64::from_le_bytes(b.try_into().unwrap());
            }
        } else if proxy::plausible_ptr(va as *const u64) {
            if let Some(b) = sys::try_read(va as usize, 8) {
                return u64::from_le_bytes(b.try_into().unwrap());
            }
        }
        0
    }

    fn live_mem32(&self, rt: &D3D12XRuntime, va: u64) -> u64 {
        if let Some(h) = rt.gpu.host_of_guest(va) {
            if let Some(b) = sys::try_read(h as usize, 4) {
                return u32::from_le_bytes(b.try_into().unwrap()) as u64;
            }
        } else if proxy::plausible_ptr(va as *const u32) {
            if let Some(b) = sys::try_read(va as usize, 4) {
                return u32::from_le_bytes(b.try_into().unwrap()) as u64;
            }
        }
        0
    }

    fn read_wait_val(&self, rt: &D3D12XRuntime, w: &WaitOp) -> u64 {
        if w.is_64 {
            let live = self.live_mem64(rt, w.va);
            match self.logical_mem64.get(&w.va).map(|&(v, _)| v) {
                // `logical_mem64` leads deferred GPU writes; if CPU wrote a newer value directly
                // into host memory, allow `>=` (`op == 7`) to see the higher live value.
                Some(v) if w.op == 7 => v.max(live),
                Some(v) => v,
                None => live,
            }
        } else {
            let live = self.live_mem32(rt, w.va);
            match self.logical_mem32.get(&w.va).map(|&(v, _)| v as u64) {
                Some(v) if w.op == 7 => v.max(live),
                Some(v) => v,
                None => live,
            }
        }
    }

    fn waits_satisfied(&self, rt: &D3D12XRuntime, waits: &[WaitOp]) -> bool {
        waits.iter().all(|w| eval_wait_cmp(w.op, self.read_wait_val(rt, w), w.val))
    }

    fn publish_write(&mut self, rt: &D3D12XRuntime, w: PipeWrite, is_timestamp: bool) {
        if !is_timestamp {
            if w.bytes == 8 {
                self.set_mem64(w.dst, w.value);
                if let Some(fp) = rt.fence_at_address(w.dst) {
                    self.set_fence(fp as usize, w.value);
                }
            } else if w.bytes == 4 {
                self.set_mem32(w.dst, w.value as u32);
            }
        }
    }

    fn emit_segment(&mut self, rt: &D3D12XRuntime, mut seg: QueueSegment, t_exec: Option<std::time::Instant>) {
        if !seg.page_map_steps.is_empty() {
            apply_page_map_steps_cpu(rt, &seg.page_map_steps);
        }
        let switched = self.last_emitted_queue.is_some_and(|prev| prev != seg.queue);
        let prepend_barrier = switched || !seg.waits.is_empty();
        let allow_boundary_barrier = !seg.is_cl_continuation || switched || !seg.waits.is_empty();
        execute_cmd_slice(rt, &seg.cmds, &seg.bvh_ops, prepend_barrier, allow_boundary_barrier, t_exec);
        if !seg.cmds.is_empty() || !seg.bvh_ops.is_empty() {
            self.last_emitted_queue = Some(seg.queue);
        }
        self.segments += 1;
        if !seg.writes.is_empty() {
            let mut raw_writes = Vec::with_capacity(seg.writes.len());
            for &(w, is_ts) in &seg.writes {
                self.publish_write(rt, w, is_ts);
                raw_writes.push(w);
            }
            rt.presentation.signals.queue_writes(&raw_writes, |dst| rt.fence_at_address(dst));
        }
        for (fence_ptr, val) in seg.signals.drain(..) {
            let fp = fence_ptr as *mut c_void;
            if let Some(f) = rt.fence_state(fp) {
                let va = &f.value as *const AtomicU64 as u64;
                self.set_fence(fence_ptr, val);
                self.set_mem64(va, val);
                rt.presentation.signals.queue_signal(fp, val, f);
            }
            unsafe { proxy::com_release(fp) };
        }
    }

    /// Pop and emit every ready head segment across all queues in oldest-`enqueue_seq` order
    /// until all non-empty queues are blocked on an unsatisfied wait.
    fn pump_ready(&mut self, rt: &D3D12XRuntime, t_exec: Option<std::time::Instant>) {
        loop {
            let best_q = self
                .queues
                .iter()
                .filter_map(|(&q, fifo)| {
                    let head = fifo.front()?;
                    self.waits_satisfied(rt, &head.waits).then_some((head.enqueue_seq, q))
                })
                .min_by_key(|&(seq, _)| seq)
                .map(|(_, q)| q);
            let Some(q) = best_q else { break };
            let seg = self.queues.get_mut(&q).unwrap().pop_front().unwrap();
            if seg.was_deferred {
                self.satisfied += 1;
            }
            self.emit_segment(rt, seg, t_exec);
        }
        for fifo in self.queues.values_mut() {
            for seg in fifo.iter_mut() {
                if !seg.was_deferred {
                    seg.was_deferred = true;
                    self.deferred += 1;
                }
            }
        }
    }

    /// Deadlock safety net at `PresentX`: pump ready segments first, then force-drain any
    /// remaining unsatisfied segments in oldest-`enqueue_seq` order, re-pumping after each forced
    /// segment so downstream dependencies still unblock cleanly.
    fn drain_all(&mut self, rt: &D3D12XRuntime) {
        self.pump_ready(rt, None);
        while let Some(q) = self
            .queues
            .iter()
            .filter_map(|(&q, fifo)| fifo.front().map(|h| (h.enqueue_seq, q)))
            .min_by_key(|&(seq, _)| seq)
            .map(|(_, q)| q)
        {
            let seg = self.queues.get_mut(&q).unwrap().pop_front().unwrap();
            self.forced_drains += 1;
            if self.forced_logs < 16 {
                self.forced_logs += 1;
                let desc: Vec<String> = seg
                    .waits
                    .iter()
                    .map(|w| format!("va={:#x} op={} want={} cur={}", w.va, w.op, w.val, self.read_wait_val(rt, w)))
                    .collect();
                eprintln!(
                    "[hamlet-d3d12x] wait64 forced drain #{}: q=0x{:x} cmds={} waits=[{}]",
                    self.forced_logs,
                    seg.queue,
                    seg.cmds.len(),
                    desc.join(", ")
                );
            }
            self.emit_segment(rt, seg, None);
            self.pump_ready(rt, None);
        }
    }

    fn enqueue_segments(&mut self, queue: usize, segs: Vec<QueueSegment>) {
        let fifo = self.queues.entry(queue).or_default();
        for mut seg in segs {
            self.next_seq += 1;
            seg.enqueue_seq = self.next_seq;
            fifo.push_back(seg);
        }
    }
}

/// Split one recorded command list into [`QueueSegment`]s at every `Wait` / `Write` boundary,
/// preserving exact record order even when a `Write` and `Wait` share the same `cmd_idx`, and
/// slicing `bvh_ops` into each segment with remapped local command indices.
fn split_into_segments(
    queue: usize,
    cmds: &[RecordedCmd],
    bvh_ops: &[(usize, usize, crate::bvh::BvhCmd)],
    sync_ops: &[SyncOp],
) -> Vec<QueueSegment> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let mut bvh_cursor = 0usize;
    let mut cur_waits: Vec<WaitOp> = Vec::new();
    let mut cur_cmds: Vec<RecordedCmd> = Vec::new();
    let mut cur_bvh: Vec<(usize, crate::bvh::BvhCmd)> = Vec::new();
    let mut cur_writes: Vec<(PipeWrite, bool)> = Vec::new();

    let close_cur = |out: &mut Vec<QueueSegment>,
                     cur_waits: &mut Vec<WaitOp>,
                     cur_cmds: &mut Vec<RecordedCmd>,
                     cur_bvh: &mut Vec<(usize, crate::bvh::BvhCmd)>,
                     cur_writes: &mut Vec<(PipeWrite, bool)>| {
        if !cur_waits.is_empty() || !cur_cmds.is_empty() || !cur_bvh.is_empty() || !cur_writes.is_empty() {
            let is_cl_continuation = !out.is_empty();
            out.push(QueueSegment {
                queue,
                enqueue_seq: 0,
                was_deferred: false,
                is_cl_continuation,
                waits: std::mem::take(cur_waits),
                cmds: std::mem::take(cur_cmds),
                bvh_ops: std::mem::take(cur_bvh),
                writes: std::mem::take(cur_writes),
                signals: Vec::new(),
                page_map_steps: Vec::new(),
            });
        }
    };

    let mut append_range = |target_cmd_idx: usize,
                            max_sync_seq: usize,
                            out: &mut Vec<QueueSegment>,
                            cur_waits: &mut Vec<WaitOp>,
                            cur_cmds: &mut Vec<RecordedCmd>,
                            cur_bvh: &mut Vec<(usize, crate::bvh::BvhCmd)>,
                            cur_writes: &mut Vec<(PipeWrite, bool)>| {
        let target = target_cmd_idx.min(cmds.len());
        let has_bvh = bvh_cursor < bvh_ops.len() && bvh_ops[bvh_cursor].1 <= max_sync_seq;
        if !cur_writes.is_empty() && (target > cursor || has_bvh) {
            close_cur(out, cur_waits, cur_cmds, cur_bvh, cur_writes);
        }
        let base_len = cur_cmds.len();
        let span = target.saturating_sub(cursor);
        while bvh_cursor < bvh_ops.len() && bvh_ops[bvh_cursor].1 <= max_sync_seq {
            let (orig_idx, _, ref op) = bvh_ops[bvh_cursor];
            let local_idx = base_len + orig_idx.saturating_sub(cursor).min(span);
            cur_bvh.push((local_idx, op.clone()));
            bvh_cursor += 1;
        }
        if target > cursor {
            cur_cmds.extend_from_slice(&cmds[cursor..target]);
            cursor = target;
        }
    };

    for (si, sop) in sync_ops.iter().enumerate() {
        match *sop {
            SyncOp::Wait(w) => {
                append_range(w.cmd_idx, si, &mut out, &mut cur_waits, &mut cur_cmds, &mut cur_bvh, &mut cur_writes);
                if !cur_cmds.is_empty() || !cur_bvh.is_empty() || !cur_writes.is_empty() {
                    close_cur(&mut out, &mut cur_waits, &mut cur_cmds, &mut cur_bvh, &mut cur_writes);
                }
                cur_waits.push(w);
            }
            SyncOp::Write { cmd_idx, write, is_timestamp } => {
                append_range(cmd_idx, si, &mut out, &mut cur_waits, &mut cur_cmds, &mut cur_bvh, &mut cur_writes);
                cur_writes.push((write, is_timestamp));
            }
        }
    }
    append_range(cmds.len(), usize::MAX, &mut out, &mut cur_waits, &mut cur_cmds, &mut cur_bvh, &mut cur_writes);
    close_cur(&mut out, &mut cur_waits, &mut cur_cmds, &mut cur_bvh, &mut cur_writes);
    out
}

/// Trace-only (`HAMLET_WAIT64_TRACE=1`) record of `Wait{32,64}BitValueX` raw x64 ABI args.
#[derive(Debug, Clone, Copy)]
pub struct TraceWait {
    pub cmd_idx: usize,
    pub bits: u8,
    pub a1: u64,
    pub a2: u64,
    pub a3: u64,
    pub a4: u64,
}

/// Trace-only (`HAMLET_WAIT64_TRACE=1`) record of `Write{32,64}BitValueBottomOfPipeX`.
#[derive(Debug, Clone, Copy)]
pub struct TracePipeWrite {
    pub cmd_idx: usize,
    pub dst: u64,
    pub value: u64,
    pub bytes: u8,
    pub flush: u32,
    pub flags: u32,
}

pub(crate) fn wait64_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_WAIT64_TRACE").is_ok_and(|v| v == "1"))
}

static WAIT64_SEQ: AtomicU64 = AtomicU64::new(0);
static WAIT64_LINES: AtomicU64 = AtomicU64::new(0);
const WAIT64_LINE_CAP: u64 = 2000;

/// Optional frame filter `HAMLET_WAIT64_TRACE_FRAME=<N|A..B|A..=B>` for `HAMLET_WAIT64_TRACE=1`.
fn wait64_trace_frame_range() -> Option<(u64, u64)> {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| {
        let raw = std::env::var("HAMLET_WAIT64_TRACE_FRAME").ok()?;
        let s = raw.trim();
        if let Some((a, b)) = s.split_once("..=") {
            Some((a.parse().ok()?, b.parse().ok()?))
        } else if let Some((a, b)) = s.split_once("..") {
            let lo: u64 = a.parse().ok()?;
            let hi: u64 = b.parse().ok()?;
            Some((lo, hi.saturating_sub(1)))
        } else {
            let f: u64 = s.parse().ok()?;
            Some((f, f.saturating_add(1)))
        }
    })
}

/// Active when `HAMLET_WAIT64_TRACE=1` (optionally filtered to `HAMLET_WAIT64_TRACE_FRAME`),
/// capped at [`WAIT64_LINE_CAP`].
pub(crate) fn wait64_trace_active() -> bool {
    if !wait64_trace_enabled() || WAIT64_LINES.load(Ordering::Relaxed) >= WAIT64_LINE_CAP {
        return false;
    }
    match wait64_trace_frame_range() {
        Some((lo, hi)) => (lo..=hi).contains(&crate::vk_bridge::present_count()),
        None => true,
    }
}

pub(crate) fn wait64_next_seq() -> u64 {
    WAIT64_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

pub(crate) fn wait64_log_line(line: &str) {
    let n = WAIT64_LINES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= WAIT64_LINE_CAP {
        eprintln!("[hamlet-wait64] {line}");
    } else if n == WAIT64_LINE_CAP + 1 {
        eprintln!("[hamlet-wait64] (truncated at {WAIT64_LINE_CAP} lines)");
    }
}

fn wait64_probe_addr(rt: &D3D12XRuntime, addr: u64) -> String {
    let mut parts = Vec::new();
    if let Some(fp) = rt.fence_at_address(addr) {
        let cur = rt.fence_state(fp).map_or(0, |f| f.value.load(Ordering::Acquire));
        parts.push(format!("FENCE=0x{:x}(cur={cur})", fp as usize));
    }
    if let Some(h) = rt.gpu.host_of_guest(addr) {
        let mem = sys::try_read(h as usize, 8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .map_or_else(|| "unreadable".into(), |v| format!("{v:#x}({v})"));
        parts.push(format!("guest->host=0x{h:x} mem64={mem}"));
    } else if proxy::plausible_ptr(addr as *const u64) {
        let mem = sys::try_read(addr as usize, 8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .map_or_else(|| "unreadable".into(), |v| format!("{v:#x}({v})"));
        parts.push(format!("host_mem64={mem}"));
    }
    if parts.is_empty() {
        "unmapped".into()
    } else {
        parts.join(" ")
    }
}

pub struct CommandListState {
    pub list_type: u32,
    pub open: AtomicBool,
    pub draws: AtomicU64,
    pub dispatches: AtomicU64,
    pub barriers: AtomicU64,
    /// Graphics PSO bound (`SetPipelineState` with a graphics PSO).
    pub pso: AtomicUsize,
    /// Compute PSO bound (`SetPipelineState` with a compute PSO).
    pub compute_pso: AtomicUsize,
    pub topology: AtomicU32,
    /// Commands recorded since the last `Reset` / `ResetX`.
    pub cmds: Mutex<Vec<RecordedCmd>>,
    pub gfx: Mutex<GfxState>,
    pub comp: Mutex<ComputeRootState>,
    /// Bottom-of-pipe memory writes, in record order.
    pub writes: Mutex<Vec<PipeWrite>>,
    /// `SetDescriptorHeaps`: guest addresses of the bound `CBV_SRV_UAV` and `SAMPLER` heaps'
    /// first descriptor (0 = none bound), for root signatures with directly indexed heaps.
    pub heaps: Mutex<DescriptorHeapBases>,
    /// `HAMLET_3D_LOG=1`: the last compute dispatches / compute `ExecuteIndirect`s recorded on
    /// this list (one line each), so a `DISPATCH_MESH` can name what ran before it.
    pub recent_compute: Mutex<std::collections::VecDeque<String>>,
    /// A non-zero PSO depth bias was recorded on this list and not reset since (m6 p3m12).
    pub desc_bias_live: AtomicBool,
    /// The depth bounds last set on this list are narrower than 0..1 (m6 p3m12): draws
    /// recorded while this is set are counted in the state census with their depth state.
    pub bounds_narrowed: AtomicBool,
    /// Dynamic 64-bit 2x2-quad AA sample mask (`OMSetSampleMaskX`, default `u64::MAX`; m6 p3m14a Z6).
    pub sample_mask: AtomicU64,
    /// Dynamic forced early-Z (`SetPixelShaderDepthForceZOrderX`, default `false`; m6 p3m14a Z7).
    pub force_early_z: AtomicBool,
    /// Deferred BVH operations (`(cmd_idx, sync_seq, BvhCmd)`) recorded on this list so inline
    /// GPU refits splice at the exact command-list position between GPU skinning and RT traversal.
    pub bvh_ops: Mutex<Vec<(usize, usize, crate::bvh::BvhCmd)>>,
    /// Ordered `Wait{32,64}BitValueX` / `Write*BottomOfPipeX` sync points for cross-queue
    /// segment scheduling.
    pub sync_ops: Mutex<Vec<SyncOp>>,
    /// Trace-only (`HAMLET_WAIT64_TRACE=1`): recorded `Wait{32,64}BitValueX` calls.
    pub trace_waits: Mutex<Vec<TraceWait>>,
    /// Trace-only (`HAMLET_WAIT64_TRACE=1`): recorded bottom-of-pipe writes with command index.
    pub trace_writes: Mutex<Vec<TracePipeWrite>>,
    /// Host VAs bound via `Set{Compute,Graphics}RootUnorderedAccessView` on this list, flushed to
    /// `rt.gpu.note_gpu_uav_write_range` only when the list actually executes.
    pub root_uav_writes: Mutex<std::collections::HashSet<u64>>,
}

/// Guest addresses (32-bit descriptor-heap handles) of the heaps bound with `SetDescriptorHeaps`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DescriptorHeapBases {
    pub resources: u32,
    pub samplers: u32,
}

/// `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` (`ResourceDescriptorHeap[i]`).
pub const ROOT_FLAG_RESOURCE_HEAP_DIRECTLY_INDEXED: u32 = 0x400;
/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED` (`SamplerDescriptorHeap[i]`).
pub const ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED: u32 = 0x800;

/// Graphics user SGPRs of a root signature with directly indexed heaps: the heap handles
/// follow the root parameters, the resource heap first, then the sampler heap (each only when
/// its flag is set). Measured on the title's post-loading pixel shaders (phase 3A-1): with two
/// one-dword root tables in `s8`, `s9` and flags `0xC00`, the shader loads its image
/// descriptors from `s10 + index·32` and its samplers from `s11 + index·16`, both as 32-bit
/// pointers. Without these the shader read descriptors from guest address `index·32`, i.e.
/// unrelated memory, and an image index far past the bindless array lost the device.
pub fn place_heap_bases(sgprs: &mut [u32; 16], layout: Option<&RootLayout>, heaps: DescriptorHeapBases) {
    let Some(l) = layout else { return };
    place_heap_bases_at(sgprs, l.flags, (gpu::ROOT_SGPR_BASE + l.total_dwords()) as usize, heaps);
}

/// The heap handles `flags` asks for, from SGPR `at` on (resource heap first).
fn place_heap_bases_at(sgprs: &mut [u32; 16], flags: u32, mut at: usize, heaps: DescriptorHeapBases) {
    for (flag, base) in [(ROOT_FLAG_RESOURCE_HEAP_DIRECTLY_INDEXED, heaps.resources), (ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED, heaps.samplers)] {
        if flags & flag != 0 {
            if let Some(s) = sgprs.get_mut(at) {
                *s = base;
            }
            at += 1;
        }
    }
}

impl CommandListState {
    pub fn new(list_type: u32, initial_pso: *mut c_void, open: bool) -> Self {
        Self {
            list_type,
            open: AtomicBool::new(open),
            draws: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            barriers: AtomicU64::new(0),
            pso: AtomicUsize::new(initial_pso as usize),
            compute_pso: AtomicUsize::new(0),
            topology: AtomicU32::new(0),
            cmds: Mutex::new(Vec::new()),
            gfx: Mutex::new(GfxState::default()),
            comp: Mutex::new(ComputeRootState::default()),
            writes: Mutex::new(Vec::new()),
            heaps: Mutex::new(DescriptorHeapBases::default()),
            recent_compute: Mutex::new(Default::default()),
            desc_bias_live: AtomicBool::new(false),
            bounds_narrowed: AtomicBool::new(false),
            sample_mask: AtomicU64::new(u64::MAX),
            force_early_z: AtomicBool::new(false),
            bvh_ops: Mutex::new(Vec::new()),
            sync_ops: Mutex::new(Vec::new()),
            trace_waits: Mutex::new(Vec::new()),
            trace_writes: Mutex::new(Vec::new()),
            root_uav_writes: Mutex::new(std::collections::HashSet::new()),
        }
    }

    /// Bottom-of-pipe writes recorded so far.
    pub fn pipe_writes(&self) -> Vec<PipeWrite> {
        self.writes.lock().unwrap().clone()
    }

    pub fn record(&self, c: RecordedCmd) {
        let mut v = self.cmds.lock().unwrap();
        if v.len() < MAX_RECORDED_CMDS_PER_LIST {
            v.push(c);
        }
    }

    /// Record a BVH operation tagged with the current `(cmds.len(), sync_ops.len())` position so
    /// inline GPU refits splice at the exact point in the command list (and segment) where the
    /// build was recorded.
    pub fn record_bvh_op(&self, op: crate::bvh::BvhCmd) {
        let idx = self.cmds.lock().unwrap().len();
        let sync_seq = self.sync_ops.lock().unwrap().len();
        self.bvh_ops.lock().unwrap().push((idx, sync_seq, op));
    }

    /// Copy of the commands recorded so far.
    pub fn recorded(&self) -> Vec<RecordedCmd> {
        self.cmds.lock().unwrap().clone()
    }
}

/// Assign `f::<N>` to slot `N` for each listed slot.
macro_rules! set_named {
    ($t:ident, $f:ident; $($n:literal)*) => { $( $t[$n] = $f::<$n> as *const (); )* };
}

// ---------------------------------------------------------------------------------------------
// ID3D12CommandQueue (33 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(queue_unimpl_slot, queue_named_slot, iface::COMMAND_QUEUE);

unsafe fn queue<'a>(this: *mut c_void) -> &'a QueueState {
    match unsafe { &obj(this).state } {
        ProxyState::Queue(q) => q,
        _ => unreachable!("queue vtable on other object"),
    }
}

unsafe extern "system" fn queue_execute_command_lists(this: *mut c_void, n: u32, lists: *const *mut c_void) {
    let t_exec = crate::vk_bridge::timing_enabled().then(std::time::Instant::now);
    unsafe { rec(this, "ExecuteCommandLists") };
    if lists.is_null() {
        return;
    }
    let rt = unsafe { rt(this) };
    let q = unsafe { queue(this) };
    rt.presentation.signals.note_activity(false);
    let trace_on = wait64_trace_active();
    if trace_on {
        let seq = wait64_next_seq();
        wait64_log_line(&format!(
            "EXEC seq={seq} f={} tid={:?} q=0x{:x} qtype={} n={n}",
            crate::vk_bridge::present_count(),
            std::thread::current().id(),
            this as usize,
            q.desc.list_type,
        ));
    }
    if let Some(t) = trace::on() {
        let ptrs: Vec<usize> = (0..n as usize).map(|i| unsafe { *lists.add(i) } as usize).collect();
        t.execute(this as usize, &ptrs);
    }
    for i in 0..n as usize {
        let l = unsafe { *lists.add(i) };
        if let Some(o) = rt.proxy_of(l, iface::COMMAND_LIST) {
            q.executed_lists.fetch_add(1, Ordering::Relaxed);
            if let ProxyState::CommandList(c) = &o.state {
                if trace_on {
                    let waits = c.trace_waits.lock().unwrap().clone();
                    let twrites = c.trace_writes.lock().unwrap().clone();
                    let (n_cmds, n_draws, n_disps) = {
                        let cmds_r = c.cmds.lock().unwrap();
                        let mut dr = 0usize;
                        let mut di = 0usize;
                        for cmd in cmds_r.iter() {
                            match cmd {
                                RecordedCmd::DrawInstanced { .. }
                                | RecordedCmd::DrawIndexedInstanced { .. }
                                | RecordedCmd::DrawIndirect { .. }
                                | RecordedCmd::DrawMeshTasks { .. }
                                | RecordedCmd::DrawMeshTasksIndirect { .. } => dr += 1,
                                RecordedCmd::Dispatch { .. } | RecordedCmd::DispatchIndirect { .. } => di += 1,
                                _ => {}
                            }
                        }
                        (cmds_r.len(), dr, di)
                    };
                    wait64_log_line(&format!(
                        "  LIST[{i}] list=0x{:x} ltype={} cmds={n_cmds} draws={n_draws} disps={n_disps} waits={} writes={}",
                        l as usize,
                        c.list_type,
                        waits.len(),
                        twrites.len(),
                    ));
                    for w in &waits {
                        let p1 = wait64_probe_addr(rt, w.a1);
                        let p2 = rt
                            .fence_at_address(w.a2)
                            .map(|fp| {
                                let cur = rt.fence_state(fp).map_or(0, |f| f.value.load(Ordering::Acquire));
                                format!(" a2_FENCE=0x{:x}(cur={cur})", fp as usize)
                            })
                            .unwrap_or_default();
                        wait64_log_line(&format!(
                            "    WAIT{} @{}/{n_cmds} a1={:#x} a2={:#x} a3={:#x} a4={:#x} | {p1}{p2}",
                            w.bits, w.cmd_idx, w.a1, w.a2, w.a3, w.a4
                        ));
                    }
                    for w in &twrites {
                        let probe = wait64_probe_addr(rt, w.dst);
                        wait64_log_line(&format!(
                            "    WRITE{}_BOP @{}/{n_cmds} dst={:#x} val={:#x}({}) flush={:#x} flags={:#x} | {probe}",
                            w.bytes * 8,
                            w.cmd_idx,
                            w.dst,
                            w.value,
                            w.value,
                            w.flush,
                            w.flags
                        ));
                    }
                }
                {
                    let root_uavs = c.root_uav_writes.lock().unwrap();
                    for &va in root_uavs.iter() {
                        let ext = rt.gpu.bound_extent_from(va);
                        rt.gpu.note_gpu_writable_range(va, ext);
                        rt.gpu.note_gpu_uav_write_range(va, ext);
                    }
                }
                if !wait64_sched_enabled() {
                    let cmds = c.cmds.lock().unwrap();
                    let bvh_flat: Vec<(usize, crate::bvh::BvhCmd)> =
                        c.bvh_ops.lock().unwrap().iter().map(|(idx, _, op)| (*idx, op.clone())).collect();
                    execute_cmd_slice(rt, &cmds, &bvh_flat, false, true, t_exec);
                    drop(cmds);
                    // Bottom-of-pipe writes complete with the GPU work before them (m6 p3c P1).
                    let writes = c.writes.lock().unwrap();
                    rt.presentation.signals.queue_writes(&writes, |dst| rt.fence_at_address(dst));
                } else {
                    let sync_ops = c.sync_ops.lock().unwrap().clone();
                    let queue_id = this as usize;
                    let mut sched = rt.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
                    // Re-check any CPU-memory-unblocked waits before executing new work.
                    if sched.has_pending() {
                        sched.pump_ready(rt, t_exec);
                    }
                    let queue_empty = sched.queues.get(&queue_id).is_none_or(|f| f.is_empty());
                    if queue_empty && sync_ops.is_empty() {
                        // Fast path: zero `cmds.clone()` when this queue has no blocked head and
                        // the list has no sync points.
                        let cmds = c.cmds.lock().unwrap();
                        let bvh_flat: Vec<(usize, crate::bvh::BvhCmd)> =
                            c.bvh_ops.lock().unwrap().iter().map(|(idx, _, op)| (*idx, op.clone())).collect();
                        let switched = sched.last_emitted_queue.is_some_and(|prev| prev != queue_id);
                        execute_cmd_slice(rt, &cmds, &bvh_flat, switched, true, t_exec);
                        if !cmds.is_empty() || !bvh_flat.is_empty() {
                            sched.last_emitted_queue = Some(queue_id);
                        }
                        sched.segments += 1;
                    } else {
                        let cmds = c.cmds.lock().unwrap().clone();
                        let bvh_ops = c.bvh_ops.lock().unwrap().clone();
                        let segs = if sync_ops.is_empty() {
                            let flat_bvh = bvh_ops.into_iter().map(|(idx, _, op)| (idx, op)).collect();
                            vec![QueueSegment {
                                queue: queue_id,
                                enqueue_seq: 0,
                                was_deferred: false,
                                is_cl_continuation: false,
                                waits: Vec::new(),
                                cmds,
                                bvh_ops: flat_bvh,
                                writes: Vec::new(),
                                signals: Vec::new(),
                                page_map_steps: Vec::new(),
                            }]
                        } else {
                            split_into_segments(queue_id, &cmds, &bvh_ops, &sync_ops)
                        };
                        sched.enqueue_segments(queue_id, segs);
                        sched.pump_ready(rt, t_exec);
                    }
                }
            }
        } else {
            unsafe { rec(this, "ExecuteCommandLists(foreign-list)") };
        }
    }
    if let Some(te) = t_exec {
        rt.presentation.gap_prof.exec_total_us.fetch_add(te.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Invalidate mirrored BVH VRAM pages covered by `remaps` right as the `RemapGuestPages`
/// command is emitted to the open frame.
fn invalidate_bvh_for_remaps(rt: &D3D12XRuntime, remaps: &[hamlet_vk::GuestPageRemap]) {
    let mirror = rt.presentation.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(pool) = mirror {
        for r in remaps {
            pool.invalidate_pages(r.dst_page, r.count);
        }
    }
}

/// Execute one contiguous command slice (with its copies and sliced `bvh_ops`) onto the runtime's
/// open Vulkan frame, optionally prepending a `GpuBarrier` for queue switches / satisfied waits.
fn execute_cmd_slice(
    rt: &D3D12XRuntime,
    cmds: &[RecordedCmd],
    bvh_ops: &[(usize, crate::bvh::BvhCmd)],
    prepend_barrier: bool,
    allow_boundary_barrier: bool,
    t_exec: Option<std::time::Instant>,
) {
    if prepend_barrier && (!cmds.is_empty() || !bvh_ops.is_empty()) && !matches!(cmds.first(), Some(RecordedCmd::GpuBarrier)) {
        rt.submit_recorded(&[RecordedCmd::GpuBarrier]);
    }
    if cmds.is_empty() && bvh_ops.is_empty() {
        return;
    }
    let first_bvh_idx = bvh_ops.iter().map(|(i, _)| *i).min();
    for (idx, c) in cmds.iter().enumerate() {
        if first_bvh_idx.is_none_or(|b| idx < b)
            && let RecordedCmd::RemapGuestPages { remaps, .. } = c
        {
            invalidate_bvh_for_remaps(rt, remaps);
        }
    }
    // Resolve GPU-only index buffers at emit time (after any preceding deferred `CopyPageMappings`
    // have updated `rt.texsrc`) instead of eagerly at command-list record time.
    let resolved_ib_cmds: Option<Vec<RecordedCmd>> = if cmds.iter().any(|c| {
        matches!(c, RecordedCmd::SetIndexBuffer { buffer_location, .. }
            if *buffer_location != 0 && crate::sys::gpu_only_reservation_of(*buffer_location as usize).is_some())
    }) {
        let mut out = cmds.to_vec();
        for c in &mut out {
            if let RecordedCmd::SetIndexBuffer { buffer_location, size_in_bytes, .. } = c
                && *buffer_location != 0
                && crate::sys::gpu_only_reservation_of(*buffer_location as usize).is_some()
            {
                match rt.texsrc.pool_segments(*buffer_location, *size_in_bytes as u64).as_deref() {
                    Some(&[(host, _)]) => {
                        rt.telemetry.record("ID3D12GraphicsCommandList::IASetIndexBuffer(gpu-only)");
                        *buffer_location = host;
                    }
                    _ => {
                        rt.telemetry.record("ID3D12GraphicsCommandList::IASetIndexBuffer(gpu-only-unmapped)");
                        *buffer_location = 0;
                    }
                }
            }
        }
        Some(out)
    } else {
        None
    };
    let cmds: &[RecordedCmd] = resolved_ib_cmds.as_deref().unwrap_or(cmds);
    let has_copies = cmds.iter().any(|x| matches!(x, RecordedCmd::CopyBuffer { .. } | RecordedCmd::CopyImageToBuffer { .. }));
    let kept = if has_copies {
        let t_c = t_exec.map(|_| std::time::Instant::now());
        let k = rt.execute_copies_indexed(cmds);
        if let Some(tc) = t_c {
            rt.presentation.gap_prof.exec_copy_us.fetch_add(tc.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        Some(k)
    } else {
        None
    };
    let refit_cmds = if !bvh_ops.is_empty() {
        let t_b = t_exec.map(|_| std::time::Instant::now());
        let mut rc = crate::bvh::execute_bvh_ops(rt, bvh_ops);
        let pt_updates = std::mem::take(&mut *rt.presentation.bvh_pt_updates.lock().unwrap_or_else(|e| e.into_inner()));
        if !pt_updates.is_empty() {
            let first_idx = first_bvh_idx.unwrap_or(0);
            rc.insert(0, (first_idx, RecordedCmd::UpdatePageTableEntries(pt_updates)));
        }
        // Any `RemapGuestPages` at or after `first_bvh_idx` runs after the spliced BVH page-table
        // update on the GPU timeline; retire those VRAM slots now so `VramMirrorPool` never keeps
        // orphaned entries for pages overwritten by that later remap.
        if let Some(b) = first_bvh_idx {
            for c in cmds.iter().skip(b) {
                if let RecordedCmd::RemapGuestPages { remaps, .. } = c {
                    invalidate_bvh_for_remaps(rt, remaps);
                }
            }
        }
        if let Some(tb) = t_b {
            rt.presentation.gap_prof.exec_bvh_us.fetch_add(tb.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        rc
    } else {
        Vec::new()
    };
    if refit_cmds.is_empty() {
        if let Some((kept_cmds, _)) = kept {
            rt.submit_recorded_ex(&kept_cmds, allow_boundary_barrier);
        } else if !cmds.is_empty() {
            rt.submit_recorded_ex(cmds, allow_boundary_barrier);
        }
    } else {
        let spliced = match kept {
            Some((kept_cmds, orig_idxs)) => splice_bvh_refits(&kept_cmds, Some(&orig_idxs), refit_cmds),
            None => splice_bvh_refits(cmds, None, refit_cmds),
        };
        rt.submit_recorded_ex(&spliced, allow_boundary_barrier);
    }
}

impl D3D12XRuntime {
    /// Pump any ready segments in the cross-queue `Wait64BitValueX` scheduler (non-forcing).
    pub(crate) fn pump_wait64_queues(&self) {
        if !wait64_sched_enabled() {
            return;
        }
        let mut sched = self.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
        if sched.has_pending() {
            sched.pump_ready(self, None);
        }
    }

    /// Drain all remaining segments at `PresentX` (pumps ready segments first, force-drains any
    /// unsatisfied segments as a deadlock safety net).
    pub(crate) fn drain_wait64_queues(&self) {
        if !wait64_sched_enabled() {
            return;
        }
        let mut sched = self.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
        if sched.has_pending() {
            sched.drain_all(self);
        }
    }

    /// Notify the scheduler after a CPU `ID3D12Fence::Signal` so any queue waiting on that fence
    /// unblocks immediately.
    pub(crate) fn on_cpu_fence_signal(&self, fence: *mut c_void, value: u64) {
        if !wait64_sched_enabled() {
            return;
        }
        let mut sched = self.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.set_fence(fence as usize, value);
        if let Some(f) = self.fence_state(fence) {
            let va = &f.value as *const AtomicU64 as u64;
            sched.set_mem64(va, value);
        }
        if sched.has_pending() {
            sched.pump_ready(self, None);
        }
    }
}

/// Splice `(orig_cmd_idx, RecordedCmd::Refit*Batch)` commands into `cmds` at their exact
/// original command-list positions, preserving order even when `execute_copies_indexed` stripped
/// CPU-handled copies from earlier indices.
pub(crate) fn splice_bvh_refits(
    cmds: &[RecordedCmd],
    orig_idxs: Option<&[usize]>,
    refits: Vec<(usize, RecordedCmd)>,
) -> Vec<RecordedCmd> {
    let mut merged = Vec::with_capacity(cmds.len() + refits.len());
    let mut ri = 0usize;
    for (pos, cmd) in cmds.iter().enumerate() {
        let orig = orig_idxs.map_or(pos, |m| m[pos]);
        while ri < refits.len() && refits[ri].0 <= orig {
            merged.push(refits[ri].1.clone());
            ri += 1;
        }
        merged.push(cmd.clone());
    }
    while ri < refits.len() {
        merged.push(refits[ri].1.clone());
        ri += 1;
    }
    merged
}

impl crate::D3D12XRuntime {
    /// The live fence proxy whose value lives at `addr` (handed out by `GetGpuAddressX`).
    pub(crate) fn fence_at_address(&self, addr: u64) -> Option<*mut c_void> {
        let p = *self.presentation.fence_addrs.lock().unwrap().get(&addr)? as *mut c_void;
        let f = self.fence_state(p)?;
        (&f.value as *const AtomicU64 as u64 == addr).then_some(p)
    }

    /// `ExecuteCommandLists` of a list holding buffer copies: in live mode a copy stays in the
    /// stream for the GPU (both ranges are aliased now so the presenter imports them before the
    /// frame); headless, or into a tracked sampled texture (whose texels the CPU reads), it is
    /// copied by the CPU here, in list order, and dropped from the stream (m6 p3c P2).
    #[cfg(test)]
    pub(crate) fn execute_copies(&self, cmds: &[RecordedCmd]) -> Vec<RecordedCmd> {
        self.execute_copies_indexed(cmds).0
    }

    /// Execute CPU-handled copies in `cmds` and return `(surviving_cmds, orig_cmd_indices)` so
    /// inline GPU BVH refits splice at exact original command positions.
    pub(crate) fn execute_copies_indexed(&self, cmds: &[RecordedCmd]) -> (Vec<RecordedCmd>, Vec<usize>) {
        let live = self.presentation.signals.is_live();
        let mut out = Vec::with_capacity(cmds.len());
        let mut orig = Vec::with_capacity(cmds.len());
        for (idx, c) in cmds.iter().enumerate() {
            if let RecordedCmd::CopyImageToBuffer { dst_host, dst_bytes, .. } = *c {
                crate::bvh::invalidate_built_blas_meta_range(dst_host, dst_bytes);
                if live {
                    if self.gpu.guest_va_range_high_ok(dst_host, dst_bytes, "copy-i2b").is_some_and(|g| g != 0) {
                        crate::pagetrack::record_range(dst_host, dst_bytes, crate::pagetrack::WriterKind::GpuCopy);
                        out.push(c.clone());
                        orig.push(idx);
                    } else {
                        static DROPPED: AtomicU64 = AtomicU64::new(0);
                        let n = DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 16 {
                            eprintln!(
                                "[hamlet-d3d12x] dropped CopyImageToBuffer #{n}: dst={dst_host:#x}+{dst_bytes:#x} not covered by one alias region"
                            );
                        }
                    }
                }
                continue;
            }
            if let RecordedCmd::ResolveQueryData { dst_host, num_queries, .. } = *c {
                crate::bvh::invalidate_built_blas_meta_range(dst_host, (num_queries as u64).saturating_mul(8));
            }
            let RecordedCmd::CopyBuffer { src_host, dst_host, bytes } = *c else {
                out.push(c.clone());
                orig.push(idx);
                continue;
            };
            // m6 p3f: a range in a GPU-only reservation has no memory at its own address; the
            // copy runs on the pool pages mapped there (CPU, at execute), or not at all.
            let gpu_only = |h: u64| crate::sys::gpu_only_reservation_of(h as usize).is_some();
            if gpu_only(src_host) || gpu_only(dst_host) {
                self.copy_through_pool(src_host, dst_host, bytes);
                continue;
            }
            // `record_copy_buffer` resolves both ends via 64-bit `HostMemoryImporter` host VAs
            // (never 32-bit `s_buffer`), so high-window fallback (`guest_va_range_high_ok`) is
            // safe when low 4 GiB alias space is full and prevents premature CPU fallback copies.
            // If `dst_host` lands in any tracked sampled texture OR any registered texture backing
            // (including textures whose SRV has not been created yet), run the CPU copy so host
            // RAM holds the new texels immediately and `mark_sampled_dirty` notifies live slots.
            let gpu = live
                && !self.gpu.sampled_overlaps(dst_host, bytes)
                && self.gpu.texture_at(dst_host).is_none()
                && self.gpu.guest_va_range_high_ok(src_host, bytes, "copy").is_some_and(|g| g != 0)
                && self.gpu.guest_va_range_high_ok(dst_host, bytes, "copy").is_some_and(|g| g != 0);
            if gpu {
                crate::pagetrack::record_range(dst_host, bytes, crate::pagetrack::WriterKind::GpuCopy);
                crate::bvh::invalidate_built_blas_meta_range(dst_host, bytes);
                self.gpu.note_buffer_mirror_range(src_host, bytes, true);
                self.gpu.note_gpu_writable_range(dst_host, bytes);
                self.presentation.gpu_copies_queued.fetch_add(1, Ordering::Relaxed);
                out.push(c.clone());
                orig.push(idx);
            } else {
                crate::mirror_sync::prepare_kernel_write_target(dst_host as usize, bytes as usize);
                // SAFETY: both ranges were checked against their resources' backing at record time.
                unsafe { std::ptr::copy(src_host as *const u8, dst_host as *mut u8, bytes as usize) };
                crate::pagetrack::record_range(dst_host, bytes, crate::pagetrack::WriterKind::CpuCopyAtExecute);
                crate::bvh::invalidate_built_blas_meta_range(dst_host, bytes);
                crate::mirror_sync::mark_host_range_tier2_dirty(dst_host, bytes);
                self.gpu.mark_sampled_dirty(dst_host, bytes, "CopyBufferRegion");
                self.presentation.cpu_copies_at_execute.fetch_add(1, Ordering::Relaxed);
            }
        }
        (out, orig)
    }
}

impl D3D12XRuntime {
    /// The memory behind `[host, host + len)`: the pool pages mapped there for a GPU-only
    /// reservation, the range itself otherwise. `None` when a page is unmapped.
    fn backing_runs(&self, host: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        if crate::sys::gpu_only_reservation_of(host as usize).is_some() {
            self.texsrc.pool_segments(host, len)
        } else {
            Some(vec![(host, len)])
        }
    }

    /// `CopyBufferRegion` with an end in a GPU-only reservation: copy between the backing runs
    /// of both ranges. Counted as `CopyBufferRegion(gpu-only)` / `(gpu-only-unmapped)`.
    fn copy_through_pool(&self, src_host: u64, dst_host: u64, bytes: u64) {
        let (Some(src), Some(dst)) = (self.backing_runs(src_host, bytes), self.backing_runs(dst_host, bytes)) else {
            self.telemetry.record("ID3D12GraphicsCommandList::CopyBufferRegion(gpu-only-unmapped)");
            return;
        };
        let (mut si, mut di, mut so, mut dof) = (0usize, 0usize, 0u64, 0u64);
        while si < src.len() && di < dst.len() {
            let n = (src[si].1 - so).min(dst[di].1 - dof);
            let dst_addr = dst[di].0 + dof;
            crate::mirror_sync::prepare_kernel_write_target(dst_addr as usize, n as usize);
            // SAFETY: both runs are committed memory: pool pages recorded by `CopyPageMappings*X`
            // or a range checked against its resource's backing at record time.
            unsafe { std::ptr::copy((src[si].0 + so) as *const u8, dst_addr as *mut u8, n as usize) };
            crate::pagetrack::record_range(dst_addr, n, crate::pagetrack::WriterKind::CpuCopyAtExecute);
            crate::mirror_sync::mark_host_range_tier2_dirty(dst_addr, n);
            so += n;
            dof += n;
            if so == src[si].1 {
                si += 1;
                so = 0;
            }
            if dof == dst[di].1 {
                di += 1;
                dof = 0;
            }
        }
        self.gpu.mark_sampled_dirty(dst_host, bytes, "CopyBufferRegion");
        self.telemetry.record("ID3D12GraphicsCommandList::CopyBufferRegion(gpu-only)");
        self.presentation.cpu_copies_at_execute.fetch_add(1, Ordering::Relaxed);
    }
}

/// Store each bottom-of-pipe value at its destination. Destinations that are not plausible,
/// naturally aligned pointers are skipped. In live mode the writes are held until the GPU work
/// before them has finished ([`crate::signals::DeferredSignals::queue_writes`]).
pub fn perform_pipe_writes(writes: &[PipeWrite]) {
    for w in writes {
        match w.bytes {
            4 if proxy::plausible_ptr(w.dst as *const u32) => {
                unsafe { (*(w.dst as *const std::sync::atomic::AtomicU32)).store(w.value as u32, Ordering::Release) };
                crate::pagetrack::record_range(w.dst, 4, crate::pagetrack::WriterKind::GpuCopy);
            }
            8 if proxy::plausible_ptr(w.dst as *const u64) => {
                unsafe { (*(w.dst as *const AtomicU64)).store(w.value, Ordering::Release) };
                crate::pagetrack::record_range(w.dst, 8, crate::pagetrack::WriterKind::GpuCopy);
            }
            _ => {}
        }
    }
}

/// `D3D12XBOX_PRESENT_PLANE_PARAMETERS` plane 0: `ResourceCount` @8, `ppResources` @0x10,
/// `pSrcViewRects` @0x18 (section 1). Returns the first resource and its source rect.
unsafe fn present_plane0(planes: *const c_void) -> Option<(*mut c_void, [i32; 4])> {
    let b = sys::try_read(planes as usize, 0x20)?;
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let count = u32::from_le_bytes(b[8..12].try_into().unwrap());
    if count == 0 {
        return None;
    }
    let res = sys::try_read(u64_at(0x10) as usize, 8).map(|r| u64::from_le_bytes(r.try_into().unwrap()))?;
    let rect = sys::try_read(u64_at(0x18) as usize, 16)
        .map(|r| std::array::from_fn(|i| i32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap())))
        .unwrap_or([0; 4]);
    Some((res as *mut c_void, rect))
}

/// 32 — `PresentX(planeCount, pPlaneParameters, pPresentParameters)`: ends the frame. Plane
/// 0's first resource becomes the frame's `PresentSource` (blitted to the window).
unsafe extern "system" fn queue_present_x(
    this: *mut c_void,
    plane_count: u32,
    planes: *const c_void,
    params: *const c_void,
) -> HResult {
    unsafe { rec(this, "PresentX") };
    let rt = unsafe { rt(this) };
    if let Some(t) = trace::on() {
        t.present(rt, plane_count, planes as usize, params as usize);
    }
    if wait64_trace_active() {
        let seq = wait64_next_seq();
        let q = unsafe { queue(this) };
        wait64_log_line(&format!(
            "PRESENT seq={seq} f={} tid={:?} q=0x{:x} qtype={}",
            crate::vk_bridge::present_count(),
            std::thread::current().id(),
            this as usize,
            q.desc.list_type,
        ));
    }
    // Drain any still-pending cross-queue segments before presenting (deadlock safety net).
    rt.drain_wait64_queues();
    if plane_count > 0 && !planes.is_null() {
        if let Some((res, src_rect)) = unsafe { present_plane0(planes) } {
            if let Some(target) = rt.target_desc(res, false) {
                rt.submit_recorded(&[RecordedCmd::PresentSource { target, src_rect }]);
            }
        }
    }
    rt.present_x()
}

unsafe extern "system" fn queue_signal(this: *mut c_void, fence: *mut c_void, value: u64) -> HResult {
    unsafe { rec(this, "Signal") };
    let rt = unsafe { rt(this) };
    match rt.fence_state(fence) {
        Some(f) => {
            if wait64_trace_active() {
                let seq = wait64_next_seq();
                let q = unsafe { queue(this) };
                let va = &f.value as *const AtomicU64 as u64;
                let prev = f.value.load(Ordering::Acquire);
                wait64_log_line(&format!(
                    "Q_SIGNAL seq={seq} f={} tid={:?} q=0x{:x} qtype={} fence=0x{:x} va=0x{va:x} prev={prev} val={value}",
                    crate::vk_bridge::present_count(),
                    std::thread::current().id(),
                    this as usize,
                    q.desc.list_type,
                    fence as usize,
                ));
            }
            if wait64_sched_enabled() {
                let queue_id = this as usize;
                let mut sched = rt.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(tail) = sched.queues.get_mut(&queue_id).and_then(|fifo| fifo.back_mut()) {
                    unsafe { proxy::com_add_ref(fence) };
                    tail.signals.push((fence as usize, value));
                } else {
                    let va = &f.value as *const AtomicU64 as u64;
                    sched.set_fence(fence as usize, value);
                    sched.set_mem64(va, value);
                    rt.queue_signal_fast(fence, value, f);
                    if sched.has_pending() {
                        sched.pump_ready(rt, None);
                    }
                }
            } else {
                rt.queue_signal_fast(fence, value, f);
            }
            S_OK
        }
        None => {
            unsafe { rec(this, "Signal(foreign-fence)") };
            E_INVALIDARG
        }
    }
}

fn schedule_queue_wait(this: *mut c_void, fence: *mut c_void, value: u64) {
    let rt = unsafe { rt(this) };
    if wait64_sched_enabled()
        && let Some(f) = rt.fence_state(fence)
    {
        let va = &f.value as *const AtomicU64 as u64;
        rt.presentation.fence_addrs.lock().unwrap().insert(va, fence as usize);
        let queue_id = this as usize;
        let mut sched = rt.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
        let seg = QueueSegment {
            queue: queue_id,
            enqueue_seq: 0,
            was_deferred: false,
            is_cl_continuation: false,
            waits: vec![WaitOp { cmd_idx: 0, va, op: 7, val: value, is_64: true }],
            cmds: vec![RecordedCmd::GpuBarrier],
            bvh_ops: Vec::new(),
            writes: Vec::new(),
            signals: Vec::new(),
            page_map_steps: Vec::new(),
        };
        sched.enqueue_segments(queue_id, vec![seg]);
        sched.pump_ready(rt, None);
    } else {
        rt.submit_recorded(&[RecordedCmd::GpuBarrier]);
    }
}

unsafe extern "system" fn queue_wait(this: *mut c_void, fence: *mut c_void, value: u64) -> HResult {
    unsafe { rec(this, "Wait") };
    if wait64_trace_active() {
        let seq = wait64_next_seq();
        let q = unsafe { queue(this) };
        wait64_log_line(&format!(
            "Q_WAIT seq={seq} f={} tid={:?} q=0x{:x} qtype={} fence=0x{:x} val={value}",
            crate::vk_bridge::present_count(),
            std::thread::current().id(),
            this as usize,
            q.desc.list_type,
            fence as usize,
        ));
    }
    schedule_queue_wait(this, fence, value);
    S_OK
}

unsafe extern "system" fn queue_wait_x(this: *mut c_void, fence: *mut c_void, value: u64) -> HResult {
    unsafe { rec(this, "WaitX") };
    if wait64_trace_active() {
        let seq = wait64_next_seq();
        let q = unsafe { queue(this) };
        wait64_log_line(&format!(
            "Q_WAIT_X seq={seq} f={} tid={:?} q=0x{:x} qtype={} fence=0x{:x} val={value}",
            crate::vk_bridge::present_count(),
            std::thread::current().id(),
            this as usize,
            q.desc.list_type,
            fence as usize,
        ));
    }
    schedule_queue_wait(this, fence, value);
    S_OK
}

unsafe extern "system" fn queue_get_timestamp_frequency(this: *mut c_void, out: *mut u64) -> HResult {
    unsafe { rec(this, "GetTimestampFrequency") };
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = TIMESTAMP_FREQUENCY };
    S_OK
}

unsafe extern "system" fn queue_get_clock_calibration(this: *mut c_void, gpu: *mut u64, cpu: *mut u64) -> HResult {
    unsafe { rec(this, "GetClockCalibration") };
    if gpu.is_null() || cpu.is_null() {
        return E_POINTER;
    }
    let c = sys::qpc();
    let g = (c as u128 * TIMESTAMP_FREQUENCY as u128 / sys::qpc_frequency() as u128) as u64;
    unsafe {
        *cpu = c;
        *gpu = g;
    }
    S_OK
}

/// `D3D12_COMMAND_QUEUE_DESC GetDesc()` — MSVC member sret ABI.
unsafe extern "system" fn queue_get_desc(this: *mut c_void, out: *mut CommandQueueDesc) -> *mut CommandQueueDesc {
    unsafe {
        rec(this, "GetDesc");
        if !out.is_null() {
            *out = queue(this).desc;
        }
    }
    out
}

unsafe extern "system" fn queue_signal_x(this: *mut c_void, fence: *mut c_void, value: u64, _flags: u32) -> HResult {
    unsafe {
        rec(this, "SignalX");
        queue_signal(this, fence, value)
    }
}

unsafe extern "system" fn queue_signal_2x(
    this: *mut c_void,
    fence: *mut c_void,
    value: u64,
    _bop: *const c_void,
    _top: *const c_void,
) -> HResult {
    unsafe {
        rec(this, "Signal2X");
        queue_signal(this, fence, value)
    }
}

// ---------------------------------------------------------------------------------------------
// Page mappings (queue slots 29..31)
// ---------------------------------------------------------------------------------------------

/// `D3D12XBOX_PAGE_MAPPING_RANGE` (12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageMappingRange {
    pub range_type: u32,
    pub start_page_index_in_pool: u32,
    pub page_count: u32,
}

/// `D3D12XBOX_PAGE_MAPPING_BATCH` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PageMappingBatch {
    pub destination_address: u64,
    pub range_count: u32,
    pub _pad: u32,
    pub p_ranges: *const PageMappingRange,
}

pub const PAGE_MAPPING_RANGE_INCREMENTING: u32 = 0;
pub const PAGE_MAPPING_RANGE_CONSTANT: u32 = 1;
pub const PAGE_MAPPING_RANGE_NULL: u32 = 2;
pub const PAGE_MAPPING_RANGE_SKIP: u32 = 3;
/// `D3D12XBOX_PAGE_MAPPING_FLAG_NO_HAZARD` / `_2MB_PAGES`.
pub const PAGE_MAPPING_FLAG_NO_HAZARD: u32 = 1;
pub const PAGE_MAPPING_FLAG_2MB_PAGES: u32 = 2;
/// 64 KiB pages; a 2 MiB page is 32 of them.
pub const MAPPING_PAGE_BYTES: u64 = 64 * 1024;

/// One mapping step in 64 KiB pages: destination page VA -> pool page VA (`None` = null page).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageMapStep {
    pub dst_va: u64,
    pub src_va: Option<u64>,
    pub pages: u64,
    /// Every destination page maps the same source page (`CONSTANT` range).
    pub constant: bool,
}

/// Validate and expand one destination run of ranges (`flags` as passed). Pool page indices
/// are checked against `pool_pages`; an unknown range type or an out-of-pool index fails the
/// whole call (`E_INVALIDARG`), as nothing may be half applied.
pub fn expand_page_ranges(dst: u64, ranges: &[PageMappingRange], pool_va: u64, pool_pages: u32, flags: u32) -> Result<Vec<PageMapStep>, HResult> {
    let unit = if flags & PAGE_MAPPING_FLAG_2MB_PAGES != 0 { 32 } else { 1 };
    let page = MAPPING_PAGE_BYTES * unit;
    if dst % page != 0 {
        return Err(E_INVALIDARG);
    }
    let mut cursor = dst;
    let mut out = Vec::new();
    for r in ranges {
        let n = r.page_count as u64;
        let span = n.checked_mul(page).ok_or(E_INVALIDARG)?;
        match r.range_type {
            PAGE_MAPPING_RANGE_INCREMENTING | PAGE_MAPPING_RANGE_CONSTANT => {
                let last = if r.range_type == PAGE_MAPPING_RANGE_CONSTANT { r.start_page_index_in_pool as u64 + u64::from(n > 0) } else { r.start_page_index_in_pool as u64 + n };
                if last > pool_pages as u64 || pool_va % MAPPING_PAGE_BYTES != 0 || (n > 0 && pool_va == 0) {
                    return Err(E_INVALIDARG);
                }
                let src = pool_va + r.start_page_index_in_pool as u64 * page;
                if r.range_type == PAGE_MAPPING_RANGE_CONSTANT && unit > 1 {
                    // One 2 MiB source page repeated: each destination page takes its 32 pages.
                    for i in 0..n {
                        out.push(PageMapStep { dst_va: cursor + i * page, src_va: Some(src), pages: unit, constant: false });
                    }
                } else if n > 0 {
                    out.push(PageMapStep {
                        dst_va: cursor,
                        src_va: Some(src),
                        pages: n * unit,
                        constant: r.range_type == PAGE_MAPPING_RANGE_CONSTANT,
                    });
                }
            }
            PAGE_MAPPING_RANGE_NULL => {
                if n > 0 {
                    out.push(PageMapStep { dst_va: cursor, src_va: None, pages: n * unit, constant: false });
                }
            }
            PAGE_MAPPING_RANGE_SKIP => {}
            _ => return Err(E_INVALIDARG),
        }
        cursor = cursor.checked_add(span).ok_or(E_INVALIDARG)?;
    }
    Ok(out)
}

/// Page-mapping totals for the report.
#[derive(Debug, Default)]
pub struct PageMappingStats {
    pub calls: AtomicU64,
    pub mapped_pages: AtomicU64,
    pub unmapped_pages: AtomicU64,
    /// Steps whose destination is not GPU-visible memory Hamlet knows (nothing to remap).
    pub unaliased_pages: AtomicU64,
    /// Pages mapped / unmapped in a GPU-only reservation (virtual region, m6 p3f).
    pub virtual_mapped_pages: AtomicU64,
    pub virtual_unmapped_pages: AtomicU64,
    pub rejected: AtomicU64,
}

/// Apply the CPU-side `texsrc` mapping and sampled-texture dirty marks for `CopyPageMappings*X`
/// at the exact point the remap segment is emitted (never early while deferred behind a wait).
fn apply_page_map_steps_cpu(rt: &D3D12XRuntime, steps: &[PageMapStep]) {
    if steps.is_empty() {
        return;
    }
    let mut map_batch = Vec::with_capacity(steps.len());
    let mut dirty_batch = Vec::new();
    let mut unmap_batch = Vec::new();
    for s in steps {
        map_batch.push((s.dst_va, s.pages, s.src_va, s.constant));
        let range = (s.dst_va, s.pages * MAPPING_PAGE_BYTES);
        if s.src_va.is_some() {
            dirty_batch.push(range);
        } else {
            unmap_batch.push(range);
        }
    }
    rt.texsrc.record_mappings_batch(&map_batch);
    if !dirty_batch.is_empty() {
        rt.gpu.mark_sampled_dirty_batch(&dirty_batch, "PageMappings");
    }
    if !unmap_batch.is_empty() {
        rt.gpu.mark_sampled_unmapped_batch(&unmap_batch);
    }
    if crate::services::xtrace_on() {
        for s in steps {
            crate::services::xtrace(|| {
                format!(
                    "CPM dst_va={:#x} pages={} src_va={:#x} constant={}",
                    s.dst_va,
                    s.pages,
                    s.src_va.unwrap_or(0),
                    s.constant
                )
            });
        }
    }
}

impl D3D12XRuntime {
    /// Turn validated steps into guest page-table remaps and queue them after the work already
    /// submitted (`ExecuteCommandLists` order).
    ///
    /// * A destination in a GPU-only title reservation (m6 p3f) is remapped in that
    ///   reservation's virtual region of the guest high window; the source is passed as the
    ///   pool page's host address (the presenter imports the pool, no guest alias needed).
    /// * Any other destination is remapped only if the GPU already addresses it through the
    ///   page table (aliasing a fresh destination here would import memory that cannot be
    ///   imported, e.g. `MEM_PHYSICAL` reservations; measured in phase 2A); other pages, and
    ///   pool pages outside Hamlet-visible memory, are counted and left alone.
    #[cfg(test)]
    pub(crate) fn submit_page_mappings(&self, steps: &[PageMapStep], flags: u32) {
        self.submit_page_mappings_on_queue(0, steps, flags);
    }

    /// Submit page mappings ordered through `queue_id`'s `Wait64Scheduler` FIFO (`queue_id == 0`
    /// submits directly, used by tests). Prevents `CopyPageMappings*X` / `ClearPageMappingsX`
    /// from jumping ahead of deferred `Wait64BitValueX` work on the same queue.
    pub(crate) fn submit_page_mappings_on_queue(&self, queue_id: usize, steps: &[PageMapStep], flags: u32) {
        let t_pm = crate::vk_bridge::timing_enabled().then(std::time::Instant::now);
        let mut remaps = Vec::new();
        let st = &self.page_mappings;
        for s in steps {
            if let Some(g) = self.gpu.virtual_guest_va(s.dst_va) {
                let bytes = s.pages * MAPPING_PAGE_BYTES;
                let whole = self.gpu.virtual_guest_va(s.dst_va + bytes - 1) == Some(g + bytes - 1);
                if !whole || g % MAPPING_PAGE_BYTES != 0 || s.pages > u32::MAX as u64 {
                    st.unaliased_pages.fetch_add(s.pages, Ordering::Relaxed);
                    continue;
                }
                remaps.push(hamlet_vk::GuestPageRemap {
                    dst_page: (g >> 16) as u32,
                    src_page: 0,
                    count: s.pages as u32,
                    constant: s.constant,
                    src_host: s.src_va.unwrap_or(0),
                });
                let c = if s.src_va.is_some() { &st.virtual_mapped_pages } else { &st.virtual_unmapped_pages };
                c.fetch_add(s.pages, Ordering::Relaxed);
                continue;
            }
            let dst_bytes = s.pages.saturating_mul(MAPPING_PAGE_BYTES);
            let src_bytes = if s.constant { MAPPING_PAGE_BYTES } else { dst_bytes };
            let dst_guest = self.gpu.existing_guest_va_range(s.dst_va, dst_bytes).unwrap_or(0);
            let src_guest = s.src_va.map(|v| self.gpu.guest_va_range_strict(v, src_bytes, "page_map").unwrap_or(0));
            if dst_guest == 0
                || src_guest == Some(0)
                || dst_guest % MAPPING_PAGE_BYTES != 0
                || src_guest.is_some_and(|g| g % MAPPING_PAGE_BYTES != 0)
            {
                st.unaliased_pages.fetch_add(s.pages, Ordering::Relaxed);
                continue;
            }
            remaps.push(hamlet_vk::GuestPageRemap {
                dst_page: (dst_guest >> 16) as u32,
                src_page: src_guest.map_or(0, |g| (g >> 16) as u32),
                count: s.pages as u32,
                constant: s.constant,
                src_host: 0,
            });
            if s.src_va.is_some() {
                st.mapped_pages.fetch_add(s.pages, Ordering::Relaxed);
            } else {
                st.unmapped_pages.fetch_add(s.pages, Ordering::Relaxed);
            }
        }
        let remap_cmd = (!remaps.is_empty()).then(|| RecordedCmd::RemapGuestPages {
            remaps,
            no_hazard: flags & PAGE_MAPPING_FLAG_NO_HAZARD != 0,
        });
        if queue_id == 0 || !wait64_sched_enabled() {
            apply_page_map_steps_cpu(self, steps);
            if let Some(rc) = remap_cmd {
                if let RecordedCmd::RemapGuestPages { ref remaps, .. } = rc {
                    invalidate_bvh_for_remaps(self, remaps);
                }
                self.submit_recorded(&[rc]);
            }
        } else {
            let mut sched = self.presentation.wait64_sched.lock().unwrap_or_else(|e| e.into_inner());
            if sched.has_pending() {
                sched.pump_ready(self, None);
            }
            let queue_empty = sched.queues.get(&queue_id).is_none_or(|f| f.is_empty());
            if queue_empty {
                apply_page_map_steps_cpu(self, steps);
                if let Some(rc) = remap_cmd {
                    let switched = sched.last_emitted_queue.is_some_and(|prev| prev != queue_id);
                    execute_cmd_slice(self, &[rc], &[], switched, true, None);
                    sched.last_emitted_queue = Some(queue_id);
                    sched.segments += 1;
                }
            } else if !steps.is_empty() || remap_cmd.is_some() {
                let seg = QueueSegment {
                    queue: queue_id,
                    enqueue_seq: 0,
                    was_deferred: false,
                    is_cl_continuation: false,
                    waits: Vec::new(),
                    cmds: remap_cmd.into_iter().collect(),
                    bvh_ops: Vec::new(),
                    writes: Vec::new(),
                    signals: Vec::new(),
                    page_map_steps: steps.to_vec(),
                };
                sched.enqueue_segments(queue_id, vec![seg]);
                sched.pump_ready(self, None);
            }
        }
        if let Some(tp) = t_pm {
            self.presentation.gap_prof.page_map_us.fetch_add(tp.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

unsafe fn read_array<T: Copy>(p: *const T, n: u32) -> Option<Vec<T>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let bytes = sys::try_read(p as usize, n as usize * std::mem::size_of::<T>())?;
    Some((0..n as usize).map(|i| unsafe { (bytes.as_ptr() as *const T).add(i).read_unaligned() }).collect())
}

/// 29 — `CopyPageMappingsX(DestinationAddress, RangeCount, pRanges, SourcePagePoolAddress,
/// SourcePagePoolPageCount, Flags)`.
unsafe extern "system" fn queue_copy_page_mappings_x(
    this: *mut c_void,
    dst: u64,
    range_count: u32,
    ranges: *const PageMappingRange,
    pool_va: u64,
    pool_pages: u32,
    flags: u32,
) -> HResult {
    unsafe { rec(this, "CopyPageMappingsX") };
    let rt = unsafe { rt(this) };
    rt.page_mappings.calls.fetch_add(1, Ordering::Relaxed);
    let Some(r) = (unsafe { read_array(ranges, range_count.min(1 << 20)) }) else {
        rt.page_mappings.rejected.fetch_add(1, Ordering::Relaxed);
        return E_INVALIDARG;
    };
    match expand_page_ranges(dst, &r, pool_va, pool_pages, flags) {
        Ok(steps) => {
            rt.submit_page_mappings_on_queue(this as usize, &steps, flags);
            S_OK
        }
        Err(hr) => {
            rt.page_mappings.rejected.fetch_add(1, Ordering::Relaxed);
            hr
        }
    }
}

/// 30 — `ClearPageMappingsX(DestinationAddress, PageCount, Flags)`: unmap to the null page.
unsafe extern "system" fn queue_clear_page_mappings_x(this: *mut c_void, dst: u64, page_count: u32, flags: u32) -> HResult {
    unsafe { rec(this, "ClearPageMappingsX") };
    let rt = unsafe { rt(this) };
    rt.page_mappings.calls.fetch_add(1, Ordering::Relaxed);
    let r = [PageMappingRange { range_type: PAGE_MAPPING_RANGE_NULL, start_page_index_in_pool: 0, page_count }];
    match expand_page_ranges(dst, &r, 0, 0, flags) {
        Ok(steps) => {
            rt.submit_page_mappings_on_queue(this as usize, &steps, flags);
            S_OK
        }
        Err(hr) => {
            rt.page_mappings.rejected.fetch_add(1, Ordering::Relaxed);
            hr
        }
    }
}

/// 31 — `CopyPageMappingsBatchX(BatchCount, pBatches, SourcePagePoolAddress,
/// SourcePagePoolPageCount, Flags)`. Every batch is validated before any is applied.
unsafe extern "system" fn queue_copy_page_mappings_batch_x(
    this: *mut c_void,
    batch_count: u32,
    batches: *const PageMappingBatch,
    pool_va: u64,
    pool_pages: u32,
    flags: u32,
) -> HResult {
    unsafe { rec(this, "CopyPageMappingsBatchX") };
    let rt = unsafe { rt(this) };
    rt.page_mappings.calls.fetch_add(1, Ordering::Relaxed);
    let reject = |hr: HResult| {
        rt.page_mappings.rejected.fetch_add(1, Ordering::Relaxed);
        hr
    };
    if batch_count == 0 {
        return S_OK;
    }
    let Some(bs) = (unsafe { read_array(batches, batch_count.min(1 << 16)) }) else { return reject(E_INVALIDARG) };
    let mut steps = Vec::new();
    for b in &bs {
        let Some(r) = (unsafe { read_array(b.p_ranges, b.range_count.min(1 << 20)) }) else { return reject(E_INVALIDARG) };
        match expand_page_ranges(b.destination_address, &r, pool_va, pool_pages, flags) {
            Ok(s) => steps.extend(s),
            Err(hr) => return reject(hr),
        }
    }
    rt.submit_page_mappings_on_queue(this as usize, &steps, flags);
    S_OK
}

pub static QUEUE_VTBL: RawVtbl<40> = {
    let mut t = fallback_slots!(queue_unimpl_slot, 40);
    proxy::fill_device_child(&mut t);
    set_named!(t, queue_named_slot; 8 9 11 12 13 14 15 20 21 22 23 24 26 27 32 33 36 37);
    t[29] = queue_copy_page_mappings_x as *const ();
    t[30] = queue_clear_page_mappings_x as *const ();
    t[31] = queue_copy_page_mappings_batch_x as *const ();
    t[10] = queue_execute_command_lists as *const ();
    t[16] = queue_signal as *const ();
    t[17] = queue_wait as *const ();
    t[18] = queue_get_timestamp_frequency as *const ();
    t[19] = queue_get_clock_calibration as *const ();
    t[25] = queue_signal_x as *const ();
    t[28] = queue_get_desc as *const ();
    t[34] = queue_signal_2x as *const ();
    t[32] = queue_present_x as *const ();
    t[35] = queue_execute_command_lists as *const (); // ExecuteCommandLists2X
    t[37] = queue_wait_x as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// ID3D12CommandAllocator (17 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(allocator_unimpl_slot, allocator_named_slot, iface::COMMAND_ALLOCATOR);

unsafe extern "system" fn allocator_reset(this: *mut c_void) -> HResult {
    unsafe { rec(this, "Reset") };
    S_OK
}

unsafe extern "system" fn allocator_set_callback_x(
    this: *mut c_void,
    _callback: *const c_void,
    _context: u64,
) {
    unsafe { rec(this, "SetAllocatorCallbackX") };
}

pub static ALLOCATOR_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(allocator_unimpl_slot, 17);
    proxy::fill_device_child(&mut t);
    t[8] = allocator_reset as *const ();
    t[9] = allocator_set_callback_x as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// ID3D12GraphicsCommandList .. 10 (96 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(cmdlist_unimpl_slot, cmdlist_named_slot, iface::COMMAND_LIST);

unsafe fn cl<'a>(this: *mut c_void) -> &'a CommandListState {
    match unsafe { &obj(this).state } {
        ProxyState::CommandList(c) => c,
        _ => unreachable!("command list vtable on other object"),
    }
}

/// Hand one command to the opt-in draw trace (nothing is built unless it is on).
unsafe fn tr(this: *mut c_void, c: impl FnOnce() -> trace::Cmd) {
    if let Some(t) = trace::on() {
        t.cmd(unsafe { rt(this) }, this as usize, c());
    }
}

unsafe extern "system" fn cl_get_type(this: *mut c_void) -> u32 {
    unsafe {
        rec(this, "GetType");
        cl(this).list_type
    }
}

unsafe extern "system" fn cl_close(this: *mut c_void) -> HResult {
    unsafe {
        rec(this, "Close");
        cl(this).open.store(false, Ordering::Relaxed);
    }
    S_OK
}

unsafe extern "system" fn cl_reset(this: *mut c_void, _alloc: *mut c_void, pso: *mut c_void) -> HResult {
    unsafe {
        rec(this, "Reset");
        let c = cl(this);
        c.open.store(true, Ordering::Relaxed);
        c.pso.store(0, Ordering::Relaxed);
        c.compute_pso.store(0, Ordering::Relaxed);
        c.cmds.lock().unwrap().clear();
        *c.gfx.lock().unwrap() = GfxState::default();
        *c.comp.lock().unwrap() = ComputeRootState::default();
        c.writes.lock().unwrap().clear();
        *c.heaps.lock().unwrap() = DescriptorHeapBases::default();
        c.recent_compute.lock().unwrap().clear();
        c.desc_bias_live.store(false, Ordering::Relaxed);
        c.bounds_narrowed.store(false, Ordering::Relaxed);
        c.sample_mask.store(u64::MAX, Ordering::Relaxed);
        c.force_early_z.store(false, Ordering::Relaxed);
        c.bvh_ops.lock().unwrap().clear();
        c.sync_ops.lock().unwrap().clear();
        c.root_uav_writes.lock().unwrap().clear();
        if wait64_trace_enabled() {
            c.trace_waits.lock().unwrap().clear();
            c.trace_writes.lock().unwrap().clear();
        }
        if !pso.is_null() {
            bind_pso(this, pso as usize);
        }
        tr(this, || trace::Cmd::Reset { pso: pso as usize });
    }
    S_OK
}

unsafe extern "system" fn cl_clear_state(this: *mut c_void, pso: *mut c_void) {
    unsafe {
        rec(this, "ClearState");
        let c = cl(this);
        c.pso.store(pso as usize, Ordering::Relaxed);
        c.sample_mask.store(u64::MAX, Ordering::Relaxed);
        c.force_early_z.store(false, Ordering::Relaxed);
    }
}

impl D3D12XRuntime {
    /// Compile (once, cached by code hash) and register the native program of PSO `pso`.
    /// `false` when the PSO has no native program or it failed to compile.
    pub(crate) fn ensure_native_pso(&self, pso: usize) -> bool {
        let Some(o) = self.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return false };
        let ProxyState::Pso(p) = &o.state else { return false };
        let Some(native) = &p.native else { return false };
        // Only code that uses `s_getpc_b64` needs its guest VA. `guest_va` adopts (imports) the
        // memory run around the address, so it is not called for any other shader (measured in
        // m6 phase 2C: resolving every shader's code address changed the title's behaviour).
        // Code that exists only decompressed (FSSM in XBCH: host 0) gets its own guest-visible
        // copy (m6 prep K §4.2).
        *p.registered.get_or_init(|| {
            let sparse_va = hamlet_spv::sparse_va_enabled();
            let pack_id = crate::spirv_disk::compiler_id_for_variant(hamlet_spv::codegen_variant_for_sparse_va(sparse_va));
            let vs_va = self.resolve_getpc_va(native.vs_uses_getpc, native.vs_host, native.vs_hash, || {
                native.with_bytecode(|vs, _| self.gpu.code_copy(vs))
            });
            let ps_va = self.resolve_getpc_va(native.ps_uses_getpc, native.ps_host, native.ps_hash, || {
                native.with_bytecode(|_, ps| self.gpu.code_copy(ps))
            });
            match self.compile_cache.get_or_compile_program(native, vs_va, ps_va, sparse_va) {
                Ok(gpu::CompiledProgram { pair, subgroup_size }) => {
                    crate::recipes::note(crate::recipes::graphics_key(native));
                    // m6 p3g: the passes earlier draws of this program ran in, so its Vulkan
                    // pipelines start building now instead of at the first draw.
                    let variants = crate::recipes::note_graphics_program(
                        native,
                        vs_va.filter(|_| native.vs_uses_getpc),
                        ps_va.filter(|_| native.ps_uses_getpc),
                    );
                    note_native_pso(pso, native, &p.kind.to_string());
                    let disk_key = gpu::graphics_disk_key(native, vs_va, ps_va);
                    self.register_compiled_program(pso, pair.0, pair.1, native.state, crate::gpu::first_stage(native.mesh, subgroup_size), variants, disk_key, Some(sparse_va));
                    if !crate::device::log_3d()
                        && std::env::var_os("HAMLET_GFX_DUMP_DIR").is_none()
                        && disk_key.is_some_and(|k| crate::spirv_disk::contains_for_compiler_id(pack_id, &k))
                    {
                        native.release_bytecode();
                    }
                    true
                }
                Err(e) => {
                    // m6 p3i: say why (a cached failure is otherwise silent).
                    eprintln!(
                        "[hamlet-d3d12x] native pso 0x{pso:x} ({}) vs={:016x} ps={:016x} not compiled: {e}",
                        p.kind, native.vs_hash, native.ps_hash
                    );
                    if let Some(dir) = std::env::var_os("HAMLET_GFX_DUMP_DIR") {
                        let dir = std::path::PathBuf::from(dir);
                        let _ = std::fs::create_dir_all(&dir);
                        native.with_bytecode(|vs, ps| {
                            let _ = std::fs::write(dir.join(format!("Vertex_{:016x}.bin", native.vs_hash)), vs);
                            if !ps.is_empty() {
                                let _ = std::fs::write(dir.join(format!("Pixel_{:016x}.bin", native.ps_hash)), ps);
                            }
                        });
                    }
                    false
                }
            }
        })
    }
}

/// `HAMLET_3D_LOG=1`: one line per registered native graphics PSO (its proxy and shader
/// hashes, so a GPU-marker draw `pso=` names its code). `HAMLET_GFX_DUMP_DIR=<dir>` also writes
/// each stage's code as `<hash>.vs.bin` / `<hash>.ps.bin` (decode with the `disasm_dir` test).
fn note_native_pso(pso: usize, native: &gpu::NativeProgram, kind: &str) {
    // `HAMLET_PIXEL_WATCH` names passes by these hashes (`pixel_watch.json` `shaders`).
    hamlet_vk::pixel_watch::register_pso(
        pso,
        hamlet_vk::pixel_watch::PsoHashes {
            vs: if native.mesh { 0 } else { native.vs_hash },
            ps: native.ps_hash,
            ms: if native.mesh { native.vs_hash } else { 0 },
            cs: 0,
        },
    );
    if crate::device::log_3d() {
        eprintln!(
            "[hamlet-d3d12x] native-pso pso=0x{pso:x} kind={kind} vs={:016x} ({} B, host 0x{:x}) ps={:016x} ({} B, host 0x{:x}) frame={}",
            native.vs_hash,
            native.vs_len(),
            native.vs_host,
            native.ps_hash,
            native.ps_len(),
            native.ps_host,
            crate::vk_bridge::present_count()
        );
    }
    if let Some(dir) = std::env::var_os("HAMLET_GFX_DUMP_DIR") {
        let dir = std::path::Path::new(&dir);
        let _ = std::fs::create_dir_all(dir);
        native.with_bytecode(|vs, ps| {
            let _ = std::fs::write(dir.join(format!("{:016x}.vs.bin", native.vs_hash)), vs);
            if !ps.is_empty() {
                let _ = std::fs::write(dir.join(format!("{:016x}.ps.bin", native.ps_hash)), ps);
            }
        });
    }
}

/// `HAMLET_3D_LOG=1`: draws whose PSO has no compiled native program, per PSO: the first
/// draw and every 1000th, with the PSO's kind and captured stages (NGG / geometry PSOs show
/// a `Geometry`, `Mesh` or `Amplification` stage).
fn note_uncompiled_draw(rt: &D3D12XRuntime, pso: usize, base_vertex: u32) {
    static SEEN: std::sync::OnceLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::OnceLock::new();
    let n = {
        let mut m = SEEN.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
        let e = m.entry(pso).or_insert(0);
        *e += 1;
        *e
    };
    if n != 1 && n % 1000 != 0 {
        return;
    }
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return };
    let ProxyState::Pso(p) = &o.state else { return };
    let stages: Vec<String> = p.stages.iter().map(|(s, h)| format!("{s:?}:{h:016x}")).collect();
    let geo = p.stages.iter().any(|(s, _)| matches!(s, crate::capture::CapturedStage::Geometry | crate::capture::CapturedStage::Mesh | crate::capture::CapturedStage::Amplification));
    eprintln!(
        "[hamlet-d3d12x] uncompiled-draw pso=0x{pso:x} n={n} kind={} geometry={geo} native={} base_vertex={base_vertex} stages=[{}] frame={}",
        p.kind,
        p.native.is_some(),
        stages.join(" "),
        crate::vk_bridge::present_count()
    );
}

/// `HAMLET_3D_LOG=1`: remember one compute operation of list `c` (the last 6 are kept).
fn note_recent_compute(rt: &D3D12XRuntime, c: &CommandListState, pso: usize, what: String) {
    let cs = match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => p.compute.as_ref().map(|n| format!("{:016x}", n.cs_hash)).unwrap_or_else(|| "-".into()),
        _ => "-".into(),
    };
    let root = {
        let r = c.comp.lock().unwrap();
        let n = (r.total_dwords() as usize).clamp(1, 16);
        r.root_data[..n].iter().map(|v| format!("{v:#x}")).collect::<Vec<_>>().join(",")
    };
    let mut q = c.recent_compute.lock().unwrap();
    if q.len() >= 6 {
        q.pop_front();
    }
    q.push_back(format!("{what} pso={pso:#x} cs={cs} root=[{root}]"));
}

/// Hex dwords of `b`.
fn hex_dwords(b: &[u8]) -> String {
    b.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes(std::array::from_fn(|i| c.get(i).copied().unwrap_or(0))))).collect::<Vec<_>>().join(" ")
}

/// Dwords of a graphics PSO packet at the offsets phase-2 prep H decoded (`+0x9C`, `+0xA0`,
/// `+0xB8`, `+0xBC..0xC4`, `+0xD0..0xEC`).
fn packet_fields(packet: &[u8]) -> String {
    let d = |o: usize| packet.get(o..o + 4).map(|b| format!("{:08x}", u32::from_le_bytes(b.try_into().unwrap()))).unwrap_or_else(|| "-".into());
    let mut f = vec![format!("+9c={}", d(0x9c)), format!("+a0={}", d(0xa0)), format!("+b8={}", d(0xb8))];
    f.extend((0xbc..=0xc4).step_by(4).map(|o| format!("+{o:x}={}", d(o))));
    f.extend((0xd0..=0xec).step_by(4).map(|o| format!("+{o:x}={}", d(o))));
    f.join(" ")
}

/// `HAMLET_3D_LOG=1`: one line per PSO (at most `cap` per tag) with its packet and metadata
/// bytes, the decoded prep-H fields and its captured stages.
fn dump_pso_packet_once(rt: &D3D12XRuntime, pso: usize, tag: &'static str, cap: usize) {
    static SEEN: Mutex<Option<std::collections::HashMap<&'static str, std::collections::HashSet<usize>>>> = Mutex::new(None);
    {
        let mut m = SEEN.lock().unwrap();
        let set = m.get_or_insert_with(Default::default).entry(tag).or_default();
        if set.contains(&pso) || set.len() >= cap {
            return;
        }
        set.insert(pso);
    }
    let Some(ProxyState::Pso(p)) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) else { return };
    let stages: Vec<String> = p.stages.iter().map(|(s, h)| format!("{s:?}:{h:016x}")).collect();
    eprintln!(
        "[hamlet-d3d12x] pso-packet {tag} pso=0x{pso:x} kind={} stages=[{}] fields: {} | packet[{}]={} | meta[{}]={} frame={}",
        p.kind,
        stages.join(" "),
        packet_fields(&p.packet),
        p.packet.len(),
        hex_dwords(&p.packet),
        p.metadata.len(),
        hex_dwords(&p.metadata[..p.metadata.len().min(512)]),
        crate::vk_bridge::present_count()
    );
}

/// `HAMLET_3D_LOG=1`: compute twin of [`note_native_draw_root`] (once per PSO), with the
/// shader's user-SGPR count.
fn note_native_dispatch_root(rt: &D3D12XRuntime, pso: usize, regs: &gpu::ComputeRegs, root: &ComputeRootState, sgprs: &[u32; 16]) {
    static SEEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
    if !SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(pso) {
        return;
    }
    let (flags, params) = match &root.root_layout {
        Some(l) => (l.flags, l.params.iter().map(|p| format!("k{}x{}@s{}", p.kind, p.dwords, p.first_sgpr)).collect::<Vec<_>>().join(",")),
        None => (0, "none".to_string()),
    };
    let cs = pso_stage_hashes(rt, pso);
    if let Some(ProxyState::Pso(p)) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state)
        && let Some(&(_, h)) = p.stages.first()
    {
        hamlet_vk::pixel_watch::register_pso(pso, hamlet_vk::pixel_watch::PsoHashes { cs: h, ..Default::default() });
    }
    eprintln!(
        "[hamlet-d3d12x] native-dispatch-root pso=0x{pso:x} cs={cs} rs=0x{:x} flags=0x{flags:x} params=[{params}] user_sgprs={} rsrc2=0x{:x} threads={:?} sgprs={sgprs:x?} frame={}",
        root.root_signature,
        regs.user_sgpr_count(),
        regs.rsrc2,
        regs.threads,
        crate::vk_bridge::present_count()
    );
}

/// `HAMLET_3D_LOG=1`: the root signature, flags, parameter layout and user SGPRs of the first
/// native draw of each PSO (once per PSO).
fn note_native_draw_root(pso: usize, g: &GfxState, heaps: DescriptorHeapBases, sgprs: &[u32; 16]) {
    static SEEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
    if !SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(pso) {
        return;
    }
    let (flags, params) = match &g.root_layout {
        Some(l) => (l.flags, l.params.iter().map(|p| format!("k{}x{}@s{}", p.kind, p.dwords, p.first_sgpr)).collect::<Vec<_>>().join(",")),
        None => (0, "none".to_string()),
    };
    eprintln!(
        "[hamlet-d3d12x] native-draw-root pso=0x{pso:x} rs=0x{:x} flags=0x{flags:x} params=[{params}] heaps=res 0x{:x} smp 0x{:x} sgprs={sgprs:x?} frame={}",
        g.root_signature,
        heaps.resources,
        heaps.samplers,
        crate::vk_bridge::present_count()
    );
}

/// `HAMLET_PROBE_VS=<hash>[,<hash>]` (m6 p3i): at the `HAMLET_PROBE_AT`-th (default 150) and
/// the next two native draws of each PSO whose VS or PS hash is listed, log its user SGPRs
/// and, per root descriptor table, the slots `HAMLET_PROBE_SLOTS` names (`<param>:<slot>,..`
/// groups joined by `;`, default `0:178;1:6,7,8`): tag, native dwords, the viewed resource
/// (dimension, size, format, flags) and, for a CBV, its first 32 dwords at record time.
/// Off unless set.
fn probe_native_draw(rt: &D3D12XRuntime, pso: usize, g: &GfxState, s: &[u32; 16]) {
    static CFG: std::sync::OnceLock<Option<(Vec<u64>, u32, Vec<(usize, Vec<u32>)>)>> = std::sync::OnceLock::new();
    let Some((hashes, at, slots)) = CFG.get_or_init(|| {
        let v = std::env::var("HAMLET_PROBE_VS").ok().filter(|v| !v.is_empty())?;
        let hashes = v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect();
        let at = std::env::var("HAMLET_PROBE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
        let spec = std::env::var("HAMLET_PROBE_SLOTS").unwrap_or_else(|_| "0:178;1:6,7,8".into());
        let slots = spec
            .split([';', '/'])
            .filter_map(|g| {
                let (p, l) = g.split_once(':')?;
                Some((p.trim().parse().ok()?, l.split(',').filter_map(|x| x.trim().parse().ok()).collect()))
            })
            .collect();
        Some((hashes, at, slots))
    }) else {
        return;
    };
    static COUNTS: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
    let n = {
        let mut m = COUNTS.lock().unwrap_or_else(|p| p.into_inner());
        let e = m.get_or_insert_with(Default::default).entry(pso).or_insert(0);
        *e += 1;
        *e
    };
    if n < *at || n > at + 2 {
        return;
    }
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return };
    let ProxyState::Pso(p) = &o.state else { return };
    if !p.stages.iter().any(|(_, h)| hashes.contains(h)) {
        return;
    }
    let stages: Vec<String> = p.stages.iter().map(|(st, h)| format!("{st:?}:{h:016x}")).collect();
    let pk = |o: usize| p.packet.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut out = format!(
        "[hamlet-d3d12x] probe-draw pso=0x{pso:x} n={n} frame={} stages=[{}] packet_len={} packet+50..+60=[{:x} {:x} {:x} {:x} {:x}] sgprs={s:x?}",
        crate::vk_bridge::present_count(),
        stages.join(" "),
        p.packet.len(),
        pk(0x50),
        pk(0x54),
        pk(0x58),
        pk(0x5C),
        pk(0x60)
    );
    if n == *at {
        let dws: Vec<String> = p.packet.chunks_exact(4).enumerate().map(|(i, c)| format!("{:03x}:{:08x}", i * 4, u32::from_le_bytes(c.try_into().unwrap()))).collect();
        let st = crate::gpu::deserialized_state(&p.packet);
        eprintln!(
            "[hamlet-d3d12x] probe-draw-packet pso=0x{pso:x} len={} mrt0={:?} cull={} ccw={} dep=({},{},{}) sten=({},rm={:#x},wm={:#x}) [{}]",
            p.packet.len(),
            st.blend,
            st.cull_mode,
            st.front_counter_clockwise,
            st.depth_enable,
            st.depth_write,
            st.depth_func,
            st.stencil_enable,
            st.stencil_read_mask,
            st.stencil_write_mask,
            dws.join(" ")
        );
    }
    // m6 p3k1: bound vertex buffers and the first vertices at record time.
    for (i, v) in g.vbs.iter().enumerate().filter(|(_, v)| v.buffer_location != 0 || v.size_in_bytes != 0) {
        out += &format!(" | vb{i} loc={:#x} size={} stride={}", v.buffer_location, v.size_in_bytes, v.stride_in_bytes);
        let n = (v.size_in_bytes as usize).min(6 * v.stride_in_bytes.max(4) as usize).min(256);
        if let Some(b) = crate::sys::try_read(v.buffer_location as usize, n) {
            let w: Vec<String> = b.chunks_exact(4).map(|c| {
                let u = u32::from_le_bytes(c.try_into().unwrap());
                format!("{u:08x}({:.4})", f32::from_bits(u))
            }).collect();
            out += &format!(" data=[{}]", w.join(" "));
        } else {
            out += " data=unreadable";
        }
    }
    let params = g.root_layout.as_ref().map(|l| l.params.clone()).unwrap_or_default();
    probe_tables(rt, &mut out, &params, &g.root_data, slots);
    if oob_probe_enabled() && n == *at {
        // Inspect material buffer (`p0` +2752) at `s[6]` (`s14`) and descriptor slots at `s[7]` (`s15`, 0x1be00000).
        let (p0_guest, mat_off, heap_guest) = (s[0] as u64, (s[6] & !3) as u64, s[7] as u64);
        if let (Some(p0_host), Some(heap_host)) = (rt.gpu.host_of_guest(p0_guest), rt.gpu.host_of_guest(heap_guest)) {
            if let Some(mat_desc) = crate::sys::try_read(p0_host as usize + 2752, 16) {
                let q0 = u64::from_le_bytes(mat_desc[0..8].try_into().unwrap());
                let q1 = u64::from_le_bytes(mat_desc[8..16].try_into().unwrap());
                let mat_va = q0 & 0x0000_FFFF_FFFF_FFFF;
                out += &format!(" | mat_buf=0x{mat_va:x} q1=0x{q1:x} s14=0x{mat_off:x}");
                if let Some(mat_host) = rt.gpu.host_of_guest(mat_va.wrapping_add(mat_off)) {
                    if let Some(mb) = crate::sys::try_read(mat_host as usize, 128) {
                        let dws: Vec<u32> = mb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                        out += &format!(" mat[0..32]={dws:x?}");
                        for (di, &idx) in dws.iter().enumerate() {
                            if idx > 0 && idx < 0x10_0000 {
                                if let Some(slot) = crate::sys::try_read(heap_host as usize + (idx as usize) * 32, 32) {
                                    let sq: [u64; 4] = [
                                        u64::from_le_bytes(slot[0..8].try_into().unwrap()),
                                        u64::from_le_bytes(slot[8..16].try_into().unwrap()),
                                        u64::from_le_bytes(slot[16..24].try_into().unwrap()),
                                        u64::from_le_bytes(slot[24..32].try_into().unwrap()),
                                    ];
                                    if (sq[0] as u32) >= hamlet_vk::textures::MAX_SAMPLED_IMAGES || di == 16 {
                                        let rinfo = rt
                                            .resource_state(sq[2] as *mut c_void)
                                            .map(|r| format!("dim{} {}x{}x{} fmt={} flags={:#x} va={:#x}", r.desc.dimension, r.desc.width, r.desc.height, r.desc.depth_or_array_size, r.desc.format, r.desc.flags, r.gpu_va))
                                            .unwrap_or_else(|| "no-res".into());
                                        out += &format!(" slot[{di}:idx=0x{idx:x}]=[{:x},{:x},{:x},{:x}]({rinfo})", sq[0], sq[1], sq[2], sq[3]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Other live resources over the pass targets' memory (aliases the presenter keeps apart).
    if n == *at {
        for t in g.rtvs.iter().chain(g.dsv.iter()) {
            let Some(r) = rt.resource_state(t.key as *mut c_void) else { continue };
            let (lo, hi) = (r.gpu_va, r.gpu_va.saturating_add(r.size.max(1)));
            out += &format!(" | target 0x{:x} va={lo:#x}+{:#x} fmt={} aliases=[", t.key, r.size, r.desc.format);
            for p in rt.reg.live_of(iface::RESOURCE) {
                if p as u64 == t.key {
                    continue;
                }
                let Some(o) = rt.resource_state(p as *mut c_void) else { continue };
                if o.gpu_va < hi && o.gpu_va.saturating_add(o.size.max(1)) > lo {
                    let d = &o.desc;
                    out += &format!(
                        "0x{p:x}:va={:#x}+{:#x} dim{} {}x{}x{} fmt={} flags={:#x}; ",
                        o.gpu_va, o.size, d.dimension, d.width, d.height, d.depth_or_array_size, d.format, d.flags
                    );
                }
            }
            out += "]";
        }
    }
    eprintln!("{out}");
}

/// `"Compute:<hash> .."` of a PSO's captured stages (`?` when unknown).
fn pso_stage_hashes(rt: &D3D12XRuntime, pso: usize) -> String {
    match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => p.stages.iter().map(|(st, h)| format!("{st:?}:{h:016x}")).collect::<Vec<_>>().join(" "),
        _ => "?".into(),
    }
}

/// `HAMLET_SKIP_CS=<hash>[,<hash>]` (m6 p3i, diagnosis only): dispatches of these compute
/// shaders are not recorded, to see what a pass contributes downstream.
fn skip_cs(rt: &D3D12XRuntime, pso: usize) -> bool {
    static H: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let h = H.get_or_init(|| std::env::var("HAMLET_SKIP_CS").unwrap_or_default().split(',').filter_map(|x| u64::from_str_radix(x.trim(), 16).ok()).collect());
    if h.is_empty() {
        return false;
    }
    matches!(rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state), Some(ProxyState::Pso(p)) if p.stages.iter().any(|(_, x)| h.contains(x)))
}

/// `HAMLET_PROBE_CS=<hash>[,<hash>]` (m6 p3i); `*` probes every compute PSO.
fn probe_cs_on() -> bool {
    probe_cs_hashes().is_some()
}

fn probe_cs_hashes() -> Option<&'static Vec<u64>> {
    static H: std::sync::OnceLock<Option<Vec<u64>>> = std::sync::OnceLock::new();
    H.get_or_init(|| {
        let v = std::env::var("HAMLET_PROBE_CS").ok().filter(|v| !v.is_empty())?;
        Some(v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect())
    })
    .as_ref()
}

/// Like [`probe_native_draw`] for dispatches of the CS hashes in `HAMLET_PROBE_CS`: at the
/// `HAMLET_PROBE_AT`-th dispatch of each matching PSO, slots 0..16 of every root table.
fn probe_native_dispatch(rt: &D3D12XRuntime, pso: usize, root: &ComputeRootState, s: &[u32; 16]) {
    let Some(hashes) = probe_cs_hashes() else { return };
    static COUNTS: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
    let at = std::env::var("HAMLET_PROBE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(150u32);
    let n = {
        let mut m = COUNTS.lock().unwrap_or_else(|p| p.into_inner());
        let e = m.get_or_insert_with(Default::default).entry(pso).or_insert(0);
        *e += 1;
        *e
    };
    if n != at {
        return;
    }
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return };
    let ProxyState::Pso(p) = &o.state else { return };
    if !hashes.is_empty() && !p.stages.iter().any(|(_, h)| hashes.contains(h)) {
        return;
    }
    let mut out = format!(
        "[hamlet-d3d12x] probe-dispatch pso=0x{pso:x} n={n} frame={} cs={} sgprs={s:x?}",
        crate::vk_bridge::present_count(),
        pso_stage_hashes(rt, pso)
    );
    let params = root.root_layout.as_ref().map(|l| l.params.clone()).unwrap_or_default();
    let slots: Vec<(usize, Vec<u32>)> = match std::env::var("HAMLET_PROBE_CS_SLOTS") {
        Ok(spec) => spec
            .split([';', '/'])
            .filter_map(|g| {
                let (p, l) = g.split_once(':')?;
                Some((p.trim().parse().ok()?, l.split(',').filter_map(|x| x.trim().parse().ok()).collect()))
            })
            .collect(),
        Err(_) => (0..params.len()).map(|i| (i, (0..16).collect())).collect(),
    };
    probe_tables(rt, &mut out, &params, &root.root_data, &slots);
    eprintln!("{out}");
}

/// Append the listed slots of each root descriptor table (see [`probe_native_draw`]).
fn probe_tables(rt: &D3D12XRuntime, out: &mut String, params: &[gpu::RootParam], root_data: &[u32], slots: &[(usize, Vec<u32>)]) {
    for (pi, list) in slots {
        let Some(param) = params.get(*pi) else { continue };
        if param.kind != gpu::ROOT_PARAM_TABLE {
            continue;
        }
        let table = root_data[(param.first_sgpr - gpu::ROOT_SGPR_BASE) as usize] as u64;
        let Some(host) = rt.gpu.host_of_guest(table) else {
            *out += &format!(" | p{pi} table={table:#x}: no host");
            continue;
        };
        for &slot in list {
            let Some(b) = crate::sys::try_read(host as usize + slot as usize * 32, 32) else {
                *out += &format!(" | p{pi}[{slot}] unreadable");
                continue;
            };
            let q = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
            let (q0, q1, extra, tag) = (q(0), q(1), q(2), q(3) as u32);
            *out += &format!(" | p{pi}[{slot}] tag={tag} q0={q0:#x} q1={q1:#x} extra={extra:#x}");
            if tag == crate::device::DESC_TAG_CBV {
                // `HAMLET_PROBE_CB_SKIP` / `HAMLET_PROBE_CB_BYTES` (m6 p3lb): the window of the
                // constant buffer to print (default: its first 128 bytes).
                let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
                let (skip, bytes) = (env("HAMLET_PROBE_CB_SKIP", 0) & !3, env("HAMLET_PROBE_CB_BYTES", 128).clamp(4, 4096) & !3);
                if skip != 0 {
                    *out += &format!(" cb+{skip:#x}");
                }
                let dw = crate::sys::try_read(extra as usize + skip, bytes)
                    .map(|v| v.chunks_exact(4).map(|d| format!("{:x}", u32::from_le_bytes(d.try_into().unwrap()))).collect::<Vec<_>>().join(","))
                    .unwrap_or_else(|| "?".into());
                *out += &format!(" cb=[{dw}]");
            } else if rt.resource_state(extra as *mut c_void).is_some_and(|r| r.desc.dimension != RESOURCE_DIMENSION_BUFFER) {
                let r = rt.resource_state(extra as *mut c_void).unwrap();
                let d = &r.desc;
                *out += &format!(
                    " res=dim{} {}x{}x{} fmt={} mips={} flags={:#x} va={:#x}",
                    d.dimension, d.width, d.height, d.depth_or_array_size, d.format, d.mip_levels, d.flags, r.gpu_va
                );
            } else if q1 != 0 && (q1 >> 32) & 0xFFF != 0xFAC && q0 & 0xFFFF_FFFF_FFFF != 0 {
                // Buffer view: its first 32 dwords at record time.
                let dw = rt
                    .gpu
                    .host_of_guest(q0 & 0xFFFF_FFFF_FFFF)
                    .and_then(|h| crate::sys::try_read(h as usize, 128))
                    .map(|v| v.chunks_exact(4).map(|d| format!("{:x}", u32::from_le_bytes(d.try_into().unwrap()))).collect::<Vec<_>>().join(","))
                    .unwrap_or_else(|| "?".into());
                *out += &format!(" buf=[{dw}]");
            } else if let Some(r) = rt.resource_state(extra as *mut c_void) {
                let d = &r.desc;
                *out += &format!(
                    " res=dim{} {}x{}x{} fmt={} mips={} flags={:#x} va={:#x}",
                    d.dimension, d.width, d.height, d.depth_or_array_size, d.format, d.mip_levels, d.flags, r.gpu_va
                );
            } else if extra != 0 {
                let targets = rt.gpu.targets_at(extra);
                if !targets.is_empty() {
                    let ts: Vec<String> = targets
                        .iter()
                        .filter_map(|&k| rt.resource_state(k as *mut c_void).map(|r| format!("0x{k:x}:dim{} {}x{}x{} fmt={} flags={:#x}", r.desc.dimension, r.desc.width, r.desc.height, r.desc.depth_or_array_size, r.desc.format, r.desc.flags)))
                        .collect();
                    *out += &format!(" placed_targets=[{}]", ts.join(", "));
                }
                if let Some(desc) = rt.gpu.describe_sampled_key(extra) {
                    *out += &format!(" {desc}");
                }
            }
        }
    }
}

/// Push-constant user slots of an NGG (mesh) draw: slot `j` seeds hardware `s(16 + j)`, i.e.
/// graphics user SGPR `8 + j` (`m6_p3a1_results.md` 4.3): the root data from slot 0, then the
/// directly indexed heap handles (resource heap, then sampler heap).
pub fn pack_mesh_user_sgprs(root_data: &[u32], layout: Option<&RootLayout>, heaps: DescriptorHeapBases) -> [u32; 16] {
    let mut s = [0u32; 16];
    for (i, v) in root_data.iter().take(16).enumerate() {
        s[i] = *v;
    }
    if let Some(l) = layout {
        place_heap_bases_at(&mut s, l.flags, l.total_dwords() as usize, heaps);
    }
    s
}

/// `HAMLET_OOB_PROBE=1` (read once; per-draw env lookups are not free).
fn oob_probe_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_OOB_PROBE").is_ok_and(|v| v == "1"))
}

/// Diagnostic (`HAMLET_OOB_PROBE=1`, m6 p3m7b): after 60,000 mesh draws, every 4,096th one (at
/// most 2 reports) scans the bound CBV/SRV/UAV heap (`s7`) for 32-byte slots whose first dword
/// (the bindless image index a `MIMG` instruction reads) is outside the 65,536 sampled images.
/// Slots are classed as image views ([`crate::device::texture_slot`]: swizzle `0xFAC` in
/// `dw3[11:0]`, SRV / UAV tag), other tagged views (buffers, CBVs) and untagged; each class
/// reports its count, its out-of-range count and its first three out-of-range slots.
fn probe_heap_bad_slots(rt: &D3D12XRuntime, s: &[u32; 16]) {
    static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static REPORTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    if n < 60_000 || n % 4096 != 0 || REPORTS.load(Ordering::Relaxed) >= 2 {
        return;
    }
    let heap_guest = s[7] as u64;
    let Some(region) = rt.gpu.alias_regions().into_iter().find(|r| heap_guest >= r.guest_base && heap_guest - r.guest_base < r.len) else { return };
    let host = region.host_base + (heap_guest - region.guest_base);
    let slots = (((region.len - (heap_guest - region.guest_base)) / 32) as usize).min(4 << 20);
    // Classes: 0 image view, 1 buffer SRV/UAV, 2 CBV, 3 other tag, 4 untagged non-zero.
    const NAMES: [&str; 5] = ["image", "buffer-view", "cbv", "other-tag", "untagged"];
    let mut total = [0u64; 5];
    let mut bad = [0u64; 5];
    let mut first: [Vec<String>; 5] = Default::default();
    let mut unreadable = 0u64;
    const CHUNK: usize = 32768;
    let mut base = 0usize;
    while base < slots {
        let n = CHUNK.min(slots - base);
        let Some(bytes) = crate::sys::try_read(host as usize + base * 32, n * 32) else {
            unreadable += n as u64;
            base += n;
            continue;
        };
        for i in 0..n {
            let b = &bytes[i * 32..i * 32 + 32];
            let q = |k: usize| u64::from_le_bytes(b[k * 8..k * 8 + 8].try_into().unwrap());
            let (dw0, dw3, tag) = (q(0) as u32, (q(1) >> 32) as u32, q(3) as u32);
            if q(0) == 0 && q(1) == 0 && q(2) == 0 && q(3) == 0 {
                continue;
            }
            let view = tag == crate::device::DESC_TAG_SRV || tag == crate::device::DESC_TAG_UAV;
            let class = if view && dw3 & 0xFFF == 0xFAC {
                0
            } else if view {
                1
            } else if tag == crate::device::DESC_TAG_CBV {
                2
            } else if tag != 0 {
                3
            } else {
                4
            };
            total[class] += 1;
            if dw0 < hamlet_vk::textures::MAX_SAMPLED_IMAGES {
                continue;
            }
            bad[class] += 1;
            if first[class].len() < 3 {
                first[class].push(format!("slot {} q0={:#x} q1={:#x} extra={:#x} tag={tag}", base + i, q(0), q(1), q(2)));
            }
        }
        base += n;
    }
    REPORTS.fetch_add(1, Ordering::Relaxed);
    let text: Vec<String> = (0..5).map(|c| format!("{}: {} slots, {} with dw0>={} [{}]", NAMES[c], total[c], bad[c], hamlet_vk::textures::MAX_SAMPLED_IMAGES, first[c].join("; "))).collect();
    eprintln!(
        "[hamlet-d3d12x] oob-heap-scan frame={} heap={heap_guest:#x} slots={slots} unreadable={unreadable} | {}",
        crate::vk_bridge::present_count(),
        text.join(" | ")
    );
}

/// Diagnostic (`HAMLET_OOB_PROBE=1`): inspect the exact material-buffer texture index slots
/// used by mesh material PS shaders that report `image index out of range`.
fn probe_mesh_oob(rt: &D3D12XRuntime, pso: usize, s: &[u32; 16]) {
    static HITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if HITS.load(Ordering::Relaxed) >= 16 {
        return;
    }
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return };
    let ProxyState::Pso(p) = &o.state else { return };
    let ps_hash = p
        .stages
        .iter()
        .find_map(|(_, h)| matches!(*h, 0x0f48228dfb0b2e47 | 0xa61853e3d056fb59 | 0x7f978bf592b196c8 | 0xb3e81540b9c73119 | 0x3b73a72b044e0374 | 0x9c6dcd6842161188).then_some(*h));
    let Some(ps_hash) = ps_hash else { return };
    let (p0_guest, mat_off, heap_guest) = (s[0] as u64, (s[6] & !3) as u64, s[7] as u64);
    if p0_guest == 0 || heap_guest == 0 {
        return;
    }
    let (Some(p0_host), Some(heap_host)) = (rt.gpu.host_of_guest(p0_guest), rt.gpu.host_of_guest(heap_guest)) else {
        return;
    };
    let Some(mat_desc) = crate::sys::try_read(p0_host as usize + 2752, 32) else { return };
    let mat_q0 = u64::from_le_bytes(mat_desc[0..8].try_into().unwrap());
    let mat_va = mat_q0 & 0x0000_FFFF_FFFF_FFFF;
    let Some(mat_host) = rt.gpu.host_of_guest(mat_va.wrapping_add(mat_off)) else { return };
    let Some(mb) = crate::sys::try_read(mat_host as usize, 128) else { return };
    let dws: Vec<u32> = mb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    // Only inspect the actual texture-index dwords for each shader (skip float fields).
    let check_slots: &[usize] = match ps_hash {
        0xa61853e3d056fb59 => &[0, 1, 4, 6],
        0x7f978bf592b196c8 => &[0, 10, 11],
        0x0f48228dfb0b2e47 => &[0, 1, 2, 3, 16],
        _ => &[0, 1, 2, 3, 4, 5, 6, 7],
    };
    let mut bad = Vec::new();
    for &di in check_slots {
        let idx = dws[di];
        let off = idx.wrapping_shl(5) as usize;
        if let Some(slot) = crate::sys::try_read(heap_host as usize + off, 32) {
            let sq = |i: usize| u64::from_le_bytes(slot[i * 8..i * 8 + 8].try_into().unwrap());
            let (q0, q1, extra, tag) = (sq(0), sq(1), sq(2), sq(3) as u32);
            if (q0 as u32) >= hamlet_vk::textures::MAX_SAMPLED_IMAGES {
                let rinfo = rt
                    .resource_state(extra as *mut c_void)
                    .map(|r| format!("dim{} {}x{}x{} fmt={} flags={:#x} va={:#x}", r.desc.dimension, r.desc.width, r.desc.height, r.desc.depth_or_array_size, r.desc.format, r.desc.flags, r.gpu_va))
                    .unwrap_or_else(|| "no-res".into());
                bad.push(format!("dw[{di}:idx=0x{idx:x}] tag={tag} q0=0x{q0:x} q1=0x{q1:x} extra=0x{extra:x} ({rinfo})"));
            }
        } else {
            bad.push(format!("dw[{di}:idx=0x{idx:x}] UNREADABLE_SLOT"));
        }
    }
    if !bad.is_empty() && HITS.fetch_add(1, Ordering::Relaxed) < 16 {
        eprintln!(
            "[hamlet-d3d12x] oob-mesh-hit frame={} pso=0x{pso:x} ps={ps_hash:016x} sgprs={s:x?} mat_buf=0x{mat_va:x} s14=0x{mat_off:x} mat[0..18]={:x?} | {}",
            crate::vk_bridge::present_count(),
            &dws[..18],
            bad.join(" | ")
        );
    }
}

/// Why a mesh draw was not recorded ([`prepare_native_mesh_draw`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeshSkip {
    NoPso,
    NoNggProgram,
    CompileFailed,
}

impl MeshSkip {
    /// Telemetry name of the skip: `direct` = `DispatchMesh`, else `ExecuteIndirect`.
    pub(crate) fn name(self, direct: bool) -> &'static str {
        match (self, direct) {
            (Self::NoPso, false) => "ExecuteIndirect(skipped:DISPATCH_MESH-no-pso)",
            (Self::NoNggProgram, false) => "ExecuteIndirect(skipped:DISPATCH_MESH-no-ngg-program)",
            (Self::CompileFailed, false) => "ExecuteIndirect(skipped:DISPATCH_MESH-compile-failed)",
            (Self::NoPso, true) => "DispatchMesh(skipped:no-pso)",
            (Self::NoNggProgram, true) => "DispatchMesh(skipped:no-ngg-program)",
            (Self::CompileFailed, true) => "DispatchMesh(skipped:compile-failed)",
        }
    }
}

/// Before a mesh draw: the bound PSO must be a compiled NGG program; records its user SGPRs.
unsafe fn prepare_native_mesh_draw(this: *mut c_void) -> Result<(), MeshSkip> {
    let rt = unsafe { rt(this) };
    let c = unsafe { cl(this) };
    let pso = c.pso.load(Ordering::Relaxed);
    if pso == 0 {
        return Err(MeshSkip::NoPso);
    }
    let is_mesh = match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => p.native.as_ref().is_some_and(|n| n.mesh),
        _ => false,
    };
    if !is_mesh {
        return Err(MeshSkip::NoNggProgram);
    }
    if !rt.ensure_native_pso(pso) {
        return Err(MeshSkip::CompileFailed);
    }
    note_draw_under_bounds(rt, c, pso, "mesh draw");
    let heaps = *c.heaps.lock().unwrap();
    let sgprs = {
        let g = c.gfx.lock().unwrap();
        let s = pack_mesh_user_sgprs(&g.root_data, g.root_layout.as_ref(), heaps);
        probe_native_draw(rt, pso, &g, &s);
        if oob_probe_enabled() {
            probe_mesh_oob(rt, pso, &s);
            probe_heap_bad_slots(rt, &s);
        }
        s
    };
    c.record(RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 0 });
    if bbox_diag_enabled() {
        bbox_diag_draw(rt, c, pso, &sgprs, "mesh", 0, 1);
    }
    Ok(())
}

/// User SGPRs of one draw (section 6): `s0:s1` = 40-bit guest address of the vertex-buffer
/// block, `s2` = start / base vertex, `s8..s15` = root data.
pub fn pack_user_sgprs(vb_block: u64, base_vertex: u32, root_data: &[u32]) -> [u32; 16] {
    let mut s = [0u32; 16];
    s[0] = vb_block as u32;
    s[1] = ((vb_block >> 32) & 0xFF) as u32;
    s[2] = base_vertex;
    let base = gpu::ROOT_SGPR_BASE as usize;
    for (i, v) in root_data.iter().take(16 - base).enumerate() {
        s[base + i] = *v;
    }
    s
}

/// Before a draw with a native PSO bound: record its user SGPRs and return `true` (the
/// draw is then recorded with start vertex 0: the title's vertex shader adds `s2` itself).
unsafe fn prepare_native_draw(this: *mut c_void, base_vertex: u32, draw_kind: &'static str, verts: u32, instances: u32) -> bool {
    let rt = unsafe { rt(this) };
    let c = unsafe { cl(this) };
    let pso = c.pso.load(Ordering::Relaxed);
    if pso == 0 || !rt.ensure_native_pso(pso) {
        if pso != 0 && crate::device::log_3d() {
            note_uncompiled_draw(rt, pso, base_vertex);
        }
        return false;
    }
    note_draw_under_bounds(rt, c, pso, "draw");
    let heaps = *c.heaps.lock().unwrap();
    let sgprs = {
        let mut g = c.gfx.lock().unwrap();
        if g.vb_block == 0 {
            g.vb_block = rt.gpu.write_vb_block(&g.vbs);
        }
        let mut s = pack_user_sgprs(g.vb_block, base_vertex, &g.root_data);
        place_heap_bases(&mut s, g.root_layout.as_ref(), heaps);
        if crate::device::log_3d() {
            note_native_draw_root(pso, &g, heaps, &s);
            dump_pso_packet_once(rt, pso, "gfx", 24);
        }
        probe_native_draw(rt, pso, &g, &s);
        s
    };
    c.record(RecordedCmd::SetGraphicsUserSgprs { sgprs, page_table_bda: 0, shader_id: 0 });
    if bbox_diag_enabled() {
        bbox_diag_draw(rt, c, pso, &sgprs, draw_kind, verts, instances);
    }
    true
}

fn bbox_diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_BBOX_DIAG").is_ok_and(|v| v == "1"))
}

fn bbox_diag_draw(
    rt: &D3D12XRuntime,
    c: &CommandListState,
    pso: usize,
    sgprs: &[u32; 16],
    draw_kind: &'static str,
    verts: u32,
    instances: u32,
) {
    const BBOX_VS: u64 = 0xbbc5_1827_454f_67d7;
    const BBOX_PS: u64 = 0x8efe_6ab2_5ece_d54a;
    let Some(ProxyState::Pso(p)) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) else {
        return;
    };
    let Some(n) = p.native.as_ref() else { return };
    let st = n.state;
    let is_named_bbox = n.vs_hash == BBOX_VS || n.ps_hash == BBOX_PS;
    let is_bbox_sig_wm = st.cull_mode == 1
        && !st.blend.enable
        && st.depth_enable
        && !st.depth_write
        && st.depth_func == 7
        && !st.stencil_enable
        && st.blend.write_mask != 0;
    if !is_named_bbox && !is_bbox_sig_wm {
        return;
    }
    let idx = {
        static COUNTS: Mutex<Option<(u64, std::collections::HashMap<(u64, u64, u8), u32>)>> = Mutex::new(None);
        let mut guard = COUNTS.lock().unwrap();
        let (total, per_pair) = guard.get_or_insert_with(|| (0, std::collections::HashMap::new()));
        if *total >= 96 {
            return;
        }
        let key = (n.vs_hash, n.ps_hash, st.blend.write_mask);
        let cnt = per_pair.entry(key).or_insert(0);
        if *cnt >= 4 {
            return;
        }
        *cnt += 1;
        let cur = *total;
        *total += 1;
        cur
    };
    let (rtvs, dsv, root_head, s27_root) = {
        let g = c.gfx.lock().unwrap();
        let rtvs: Vec<String> = g.rtvs.iter().map(|t| format!("0x{:x}:dxgi{}:{}x{}", t.key, t.dxgi_format, t.width, t.height)).collect();
        let dsv = g.dsv.map_or_else(|| "none".to_string(), |t| format!("0x{:x}:dxgi{}:{}x{}", t.key, t.dxgi_format, t.width, t.height));
        let mut rh = [0u32; 24];
        rh.copy_from_slice(&g.root_data[..24]);
        let s27 = g.root_data.get(27).copied().unwrap_or(0);
        (rtvs, dsv, rh, s27)
    };
    let (active_oq, dyn_bounds) = {
        let cmds = c.cmds.lock().unwrap();
        let mut oq: Option<(u32, u64, u32)> = None;
        for cmd in cmds.iter().rev() {
            match *cmd {
                RecordedCmd::BeginQuery { heap, query_type, index } => {
                    oq = Some((query_type, heap, index));
                    break;
                }
                RecordedCmd::EndQuery { .. } => break,
                _ => {}
            }
        }
        let mut db = [0.0f32, 1.0f32];
        for cmd in cmds.iter().rev() {
            if let RecordedCmd::SetDepthBounds { min, max } = *cmd {
                db = [min, max];
                break;
            }
        }
        (oq, db)
    };
    let pso_sm = pso_sample_mask(rt, pso);
    let dyn_sm = c.sample_mask.load(Ordering::Relaxed);
    let oq_str = active_oq.map_or_else(|| "none".to_string(), |(qt, h, i)| format!("type={qt}:heap=0x{h:x}:idx={i}"));
    let regs_str = crate::gpu::packet_bbox_regs(&p.packet, n.mesh).map_or_else(
        || "none".to_string(),
        |[cf, tm, cb, sm]| format!("colfmt={cf:#x},tmask={tm:#x},cbctrl={cb:#x},smask={sm:#x}"),
    );
    let tag = if is_named_bbox { "named-bbox" } else { "bbox-sig-wm" };
    eprintln!(
        "[hamlet-d3d12x] bbox-diag #{idx} ({tag}) frame={} draw={draw_kind} verts={verts} inst={instances} pso=0x{pso:x} kind={} vs={:016x} ps={:016x} rtvs({})=[{}] dsv={} oq={} pso_sm={pso_sm:#x} dyn_sm={dyn_sm:#x} db_en={} db_narrow={} dyn_db=[{:.4},{:.4}] blend=(en={},wm0={:#x}) depth=(en={},wr={},fn={}) cull={} stencil={} pkt=({regs_str}) s27={s27_root:#x} sgprs={:x?} root24={:x?}",
        crate::vk_bridge::present_count(),
        p.kind,
        n.vs_hash,
        n.ps_hash,
        rtvs.len(),
        rtvs.join(","),
        dsv,
        oq_str,
        st.depth_bounds as u8,
        c.bounds_narrowed.load(Ordering::Relaxed) as u8,
        dyn_bounds[0],
        dyn_bounds[1],
        st.blend.enable as u8,
        st.blend.write_mask,
        st.depth_enable as u8,
        st.depth_write as u8,
        st.depth_func,
        st.cull_mode,
        st.stencil_enable as u8,
        sgprs,
        root_head,
    );
}

unsafe extern "system" fn cl_draw_instanced(this: *mut c_void, vc: u32, ic: u32, sv: u32, si: u32) {
    unsafe {
        rec(this, "DrawInstanced");
        let c = cl(this);
        c.draws.fetch_add(1, Ordering::Relaxed);
        if draw_suppressed_by_sample_mask(rt(this), c) {
            return;
        }
        let start_vertex = if prepare_native_draw(this, sv, "draw", vc, ic) { 0 } else { sv };
        c.record(RecordedCmd::DrawInstanced { vertex_count: vc, instance_count: ic, start_vertex, start_instance: si });
        tr(this, || trace::Cmd::Draw { indexed: false, args: [vc as i64, ic as i64, sv as i64, si as i64, 0] });
    }
}

unsafe extern "system" fn cl_draw_indexed_instanced(this: *mut c_void, ic: u32, inst: u32, si: u32, bv: i32, sinst: u32) {
    unsafe {
        rec(this, "DrawIndexedInstanced");
        let c = cl(this);
        c.draws.fetch_add(1, Ordering::Relaxed);
        if draw_suppressed_by_sample_mask(rt(this), c) {
            return;
        }
        let native = prepare_native_draw(this, bv as u32, "draw-indexed", ic, inst);
        c.record(RecordedCmd::DrawIndexedInstanced {
            index_count: ic,
            instance_count: inst,
            start_index: si,
            base_vertex: if native { 0 } else { bv },
            start_instance: sinst,
        });
        tr(this, || trace::Cmd::Draw { indexed: true, args: [ic as i64, inst as i64, si as i64, bv as i64, sinst as i64] });
    }
}

/// Diagnosis (`HAMLET_DS_TEXLOG` file): hex of the packet / metadata of each compute PSO the
/// first time it is dispatched.
fn dump_compute_pso_once(rt: &D3D12XRuntime, pso: usize) {
    static SEEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
    if !SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(pso) {
        return;
    }
    let Some(ProxyState::Pso(p)) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) else { return };
    let Some(n) = &p.compute else { return };
    if let Some(dir) = std::env::var_os("HAMLET_CS_DUMP_DIR") {
        let _ = std::fs::create_dir_all(&dir);
        n.with_blobs(|cs, _, _, _| {
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{:016x}.bin", n.cs_hash)), cs);
        });
    }
    let hex = |b: &[u8]| b.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes(std::array::from_fn(|i| c.get(i).copied().unwrap_or(0))))).collect::<Vec<_>>().join(" ");
    crate::services::diag_log(|| {
        n.with_blobs(|cs, packet, metadata, cs_metadata| {
            format!(
                "cspso pso={pso:#x} kind={} cs={:016x} cs_len={} packet[{}]={} | meta[{}]={} | csmeta[{}]={}",
                p.kind,
                n.cs_hash,
                cs.len(),
                packet.len(),
                hex(packet),
                metadata.len(),
                hex(&metadata[..metadata.len().min(1024)]),
                cs_metadata.len(),
                hex(&cs_metadata[..cs_metadata.len().min(1024)])
            )
        })
        .unwrap_or_else(|| format!("cspso pso={pso:#x} kind={} cs={:016x} cs_len={} (bytecode released)", p.kind, n.cs_hash, n.cs_len()))
    });
}

unsafe extern "system" fn cl_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    unsafe {
        rec(this, "Dispatch");
        let rt = rt(this);
        let c = cl(this);
        c.dispatches.fetch_add(1, Ordering::Relaxed);
        let pso = match c.compute_pso.load(Ordering::Relaxed) {
            0 => c.pso.load(Ordering::Relaxed),
            p => p,
        };
        dump_compute_pso_once(rt, pso);
        if crate::device::log_3d() {
            note_recent_compute(rt, c, pso, format!("Dispatch {x}x{y}x{z}"));
        }
        let mut syncs = Vec::new();
        match prepare_native_dispatch(rt, c, pso) {
            Ok(sgprs) => {
                syncs = depth_storage_uses(rt, c);
                for &k in &syncs {
                    c.record(RecordedCmd::SyncDepthStorage { depth: k, to_storage: true });
                }
                c.record(RecordedCmd::SetComputePipelineState(pso));
                c.record(RecordedCmd::SetComputeUserSgprs { sgprs, page_table_bda: 0, shader_id: 0 });
                rec(this, "Dispatch(native)");
            }
            Err(why) => {
                c.record(RecordedCmd::SetComputePipelineState(0));
                rec(this, why);
            }
        }
        c.record(RecordedCmd::Dispatch { x, y, z });
        for &k in &syncs {
            c.record(RecordedCmd::SyncDepthStorage { depth: k, to_storage: false });
        }
        tr(this, || trace::Cmd::Dispatch([x, y, z]));
    }
}

/// Slots of each compute root table scanned for depth-UAV descriptors.
const DEPTH_UAV_SCAN_SLOTS: usize = 64;

/// Depth resources (with a UAV stand-in) whose UAV descriptor sits in the first
/// [DEPTH_UAV_SCAN_SLOTS] slots of a descriptor table bound to the list's compute root
/// (m6 p3i). Empty, at no cost, until the title has created such a UAV.
fn depth_storage_uses(rt: &D3D12XRuntime, c: &CommandListState) -> Vec<u64> {
    if !crate::device::any_depth_storage() {
        return Vec::new();
    }
    let root = c.comp.lock().unwrap();
    let Some(layout) = root.root_layout.as_ref() else { return Vec::new() };
    let mut out = Vec::new();
    for p in layout.params.iter().filter(|p| p.kind == gpu::ROOT_PARAM_TABLE) {
        let table = root.root_data[(p.first_sgpr - gpu::ROOT_SGPR_BASE) as usize] as u64;
        let Some(host) = rt.gpu.host_of_guest(table) else { continue };
        let mut n = DEPTH_UAV_SCAN_SLOTS;
        let bytes = loop {
            match crate::sys::try_read(host as usize, n * 32) {
                Some(b) => break Some(b),
                None if n > 1 => n /= 2,
                None => break None,
            }
        };
        let Some(b) = bytes else { continue };
        for slot in b.chunks_exact(32) {
            let q = |i: usize| u64::from_le_bytes(slot[i * 8..i * 8 + 8].try_into().unwrap());
            if q(3) as u32 == crate::device::DESC_TAG_UAV && crate::device::is_depth_storage(q(2)) && !out.contains(&q(2)) {
                out.push(q(2));
            }
        }
    }
    out
}

impl D3D12XRuntime {
    /// Compile (once per PSO) and register the native compute program of `pso`; its dispatch
    /// registers on success, the telemetry reason otherwise.
    pub(crate) fn ensure_native_compute(&self, pso: usize) -> Result<gpu::ComputeRegs, &'static str> {
        let Some(o) = self.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return Err("Dispatch(skipped:no-pso)") };
        let ProxyState::Pso(p) = &o.state else { return Err("Dispatch(skipped:no-pso)") };
        let Some(native) = &p.compute else { return Err("Dispatch(skipped:no-native-program)") };
        *p.compute_registered.get_or_init(|| {
            let regs = native.regs().ok_or("Dispatch(skipped:undecoded-packet)")?;
            // m6 p3c: wave32 programs decode now, but the one run with them on (`c5`) lost the
            // device ~150 3D frames in; until that is measured they stay skipped unless
            // `HAMLET_COMPUTE_WAVE32=1`.
            if regs.wave32 && !compute_wave32_enabled() {
                return Err("Dispatch(skipped:wave32-off)");
            }
            let sparse_va = hamlet_spv::sparse_va_enabled();
            let pack_id = crate::spirv_disk::compiler_id_for_variant(hamlet_spv::codegen_variant_for_sparse_va(sparse_va));
            let code_va = self.resolve_getpc_va(native.cs_uses_getpc, native.cs_host, native.cs_hash, || {
                native.with_blobs(|cs, _, _, _| self.gpu.code_copy(cs))
            });
            match self.compute_cache.get_or_compile_compute(native, &regs, code_va, sparse_va) {
                Ok(gpu::CompiledCompute { spirv, subgroup_size }) => {
                    hamlet_vk::pixel_watch::register_pso(
                        pso,
                        hamlet_vk::pixel_watch::PsoHashes { cs: native.cs_hash, ..Default::default() },
                    );
                    crate::recipes::note(crate::recipes::compute_key(native));
                    crate::recipes::note_compute_program(native, &regs, code_va);
                    let disk_key = (!crate::native_compile::is_probe_hash(native.cs_hash)).then_some((
                        crate::spirv_disk::KIND_COMPUTE,
                        [
                            native.cs_hash,
                            ((regs.rsrc1 as u64) << 32) | regs.rsrc2 as u64,
                            regs.threads[0] as u64
                                | (regs.threads[1] as u64) << 21
                                | (regs.threads[2] as u64) << 42
                                | (regs.wave32 as u64) << 63,
                            code_va.filter(|&v| v != 0 && native.cs_uses_getpc).unwrap_or(0),
                        ],
                    ));
                    self.register_compiled_compute_shared_with_key(pso, spirv, regs.threads[0], subgroup_size, disk_key, Some(sparse_va));
                    if !crate::device::log_3d()
                        && std::env::var_os("HAMLET_CS_DUMP_DIR").is_none()
                        && disk_key.is_some_and(|k| crate::spirv_disk::contains_for_compiler_id(pack_id, &k))
                    {
                        native.release_bytecode();
                    }
                    Ok(regs)
                }
                Err(_) => Err(SKIP_COMPILE_FAILED),
            }
        })
    }
}

/// `HAMLET_COMPUTE_WAVE32=1`: run guest-native Wave32 compute programs as Wave32 with their own
/// 32-bit lane masks (off by default, see `ensure_native_compute`). Not to be confused with
/// `HAMLET_NARROW_WAVE32` (`hamlet_spv::narrow_wave32_enabled`, default on), which runs verified
/// guest *Wave64* compute programs on host subgroups of 32; see
/// `hamlet_spv::direct_mesh_export_enabled` for all four wave/mesh switches.
pub fn compute_wave32_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_COMPUTE_WAVE32").is_ok_and(|v| v == "1"))
}

/// `D3D12_DESCRIPTOR_HEAP_TYPE` of the live descriptor heap containing host address `host`.
fn descriptor_heap_type_at(rt: &D3D12XRuntime, host: u64) -> Option<u32> {
    rt.reg.live_of(iface::DESCRIPTOR_HEAP).into_iter().find_map(|p| match rt.proxy_of(p as *const c_void, iface::DESCRIPTOR_HEAP).map(|o| &o.state) {
        Some(ProxyState::DescriptorHeap(d)) if host >= d.mem.ptr() as u64 && host - (d.mem.ptr() as u64) < d.mem.len() as u64 => Some(d.desc.heap_type),
        _ => None,
    })
}

/// Telemetry reason of a dispatch whose compute program has no SPIR-V lowering.
pub(crate) const SKIP_COMPILE_FAILED: &str = "Dispatch(skipped:compile-failed)";

/// [`probe_native_dispatch`] for a dispatch that is skipped because its program did not
/// compile: the user SGPRs are packed as they would be for a real dispatch, so the probe line
/// has the same shape (m6 p3m8).
fn probe_unlowered_dispatch(rt: &D3D12XRuntime, c: &CommandListState, pso: usize) {
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return };
    let ProxyState::Pso(p) = &o.state else { return };
    let Some(regs) = p.compute.as_ref().and_then(|n| n.regs()) else { return };
    let heaps = *c.heaps.lock().unwrap();
    let root = c.comp.lock().unwrap();
    if let Some(sgprs) = pack_compute_user_sgprs(regs.user_sgpr_count(), &root, heaps) {
        probe_native_dispatch(rt, pso, &root, &sgprs);
    }
}

/// The per-light ray-cast compute shader (m6 p3m9): one thread per light casts one ray and
/// stores `hit distance + 0.04`, or `f32::MAX` when the light needs no ray, the acceleration
/// structure has no root or the ray misses, into dword 0 of the light's 8-byte record (UAV
/// buffer, pass table slot 2). The deferred-lighting pixel shaders light a pixel only where
/// that value is not below its distance along the light's axis. `BvhIntersectRay` has no
/// lowering yet, so the dispatch is skipped and the buffer stays 0: every such light is cut
/// off at distance 0.
pub(crate) const RT_LIGHT_RANGE_CS: u64 = 0xf54b_0bce_31df_bd4c;
/// Pass-table slot of [`RT_LIGHT_RANGE_CS`]'s output buffer.
pub(crate) const RT_LIGHT_RANGE_SLOT: usize = 2;

/// `HAMLET_RT_MISS_STANDIN=1` (m6 p3m9, **diagnosis only**, default off): see
/// [`rt_miss_standin`].
fn rt_miss_standin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_RT_MISS_STANDIN").is_ok_and(|v| v == "1"))
}

/// The records [`RT_LIGHT_RANGE_CS`] stores when no ray hits: `count` records of `stride`
/// bytes whose first dword is `f32::MAX` (`0x7f7fffff`), the other bytes taken from `old`.
pub(crate) fn rt_light_range_miss_records(old: &[u8], stride: usize) -> Vec<u8> {
    let mut out = old.to_vec();
    if stride >= 4 {
        for rec in out.chunks_exact_mut(stride) {
            rec[..4].copy_from_slice(&f32::MAX.to_bits().to_le_bytes());
        }
    }
    out
}

/// `(guest VA, stride, records)` of a native buffer view's first two qwords.
pub(crate) fn buffer_view_extent(q0: u64, q1: u64) -> (u64, usize, usize) {
    (q0 & 0xFFFF_FFFF_FFFF, ((q0 >> 48) & 0x3FFF) as usize, (q1 & 0xFFFF_FFFF) as usize)
}

/// Diagnostic stand-in for a skipped dispatch of [`RT_LIGHT_RANGE_CS`]: write the shader's
/// own "no hit" result (`f32::MAX`) into every light's record, on the CPU, at record time.
/// It shows what the scene looks like when no light is cut off; it is **not** a lowering of
/// the ray query (lights then shine through walls) and stays off by default.
fn rt_miss_standin(rt: &D3D12XRuntime, c: &CommandListState, pso: usize) {
    let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return };
    let ProxyState::Pso(p) = &o.state else { return };
    if !p.stages.iter().any(|(_, h)| *h == RT_LIGHT_RANGE_CS) {
        return;
    }
    let root = c.comp.lock().unwrap();
    let Some(layout) = root.root_layout.as_ref() else { return };
    // The pass table is root parameter 1 (`p1` of the `HAMLET_PROBE_CS` lines).
    let Some(param) = layout.params.get(1).filter(|p| p.kind == gpu::ROOT_PARAM_TABLE) else { return };
    let table = root.root_data[(param.first_sgpr - gpu::ROOT_SGPR_BASE) as usize] as u64;
    let Some(host) = rt.gpu.host_of_guest(table) else { return };
    let Some(b) = crate::sys::try_read(host as usize + RT_LIGHT_RANGE_SLOT * 32, 32) else { return };
    let q = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    if q(3) as u32 != crate::device::DESC_TAG_UAV {
        return;
    }
    let (va, stride, count) = buffer_view_extent(q(0), q(1));
    if stride < 4 || count == 0 || count > 65_536 {
        return;
    }
    let Some(dst) = rt.gpu.host_of_guest(va) else { return };
    let Some(old) = crate::sys::try_read(dst as usize, stride * count) else { return };
    let ok = crate::sys::try_write(dst as usize, &rt_light_range_miss_records(&old, stride));
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
        eprintln!(
            "[hamlet-d3d12x] HAMLET_RT_MISS_STANDIN: per-light range buffer va={va:#x} {count} x {stride} B set to f32::MAX (ok={ok}); diagnosis only, ray query not lowered"
        );
    }
}

/// User SGPRs of a native dispatch of `pso` with the list's compute root arguments.
fn prepare_native_dispatch(rt: &D3D12XRuntime, c: &CommandListState, pso: usize) -> Result<[u32; 16], &'static str> {
    if pso == 0 {
        return Err("Dispatch(skipped:no-pso)");
    }
    let regs = match rt.ensure_native_compute(pso) {
        Ok(r) => r,
        Err(e) => {
            // m6 p3m8: `HAMLET_PROBE_CS` also reports dispatches whose shader has no lowering
            // yet (the ray-query programs), so their bindings can be read from a run.
            if e == SKIP_COMPILE_FAILED && probe_cs_on() {
                probe_unlowered_dispatch(rt, c, pso);
            }
            if e == SKIP_COMPILE_FAILED && rt_miss_standin_on() {
                rt_miss_standin(rt, c, pso);
            }
            return Err(e);
        }
    };
    if skip_cs(rt, pso) {
        return Err("Dispatch(skipped:HAMLET_SKIP_CS)");
    }
    let heaps = *c.heaps.lock().unwrap();
    let root = c.comp.lock().unwrap();
    let sgprs = pack_compute_user_sgprs(regs.user_sgpr_count(), &root, heaps).ok_or("Dispatch(skipped:root-exceeds-user-sgprs)")?;
    if crate::device::log_3d() {
        note_native_dispatch_root(rt, pso, &regs, &root, &sgprs);
    }
    if probe_cs_on() {
        probe_native_dispatch(rt, pso, &root, &sgprs);
    }
    if crate::bvh::bvh_trace_enabled() {
        crate::bvh::trace_rt_dispatch(rt, pso, &root, &sgprs);
    }
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
        let params: Vec<String> = root
            .root_layout
            .as_ref()
            .map(|l| l.params.iter().map(|p| format!("kind{}x{}@{}", p.kind, p.dwords, p.first_sgpr - gpu::ROOT_SGPR_BASE)).collect())
            .unwrap_or_default();
        let heaps: Vec<String> = (0..root.total_dwords() as usize)
            .map(|i| {
                let g = root.root_data[i] as u64;
                let host = rt.gpu.host_of_guest(g);
                let heap = host.and_then(|h| descriptor_heap_type_at(rt, h));
                let slots = host
                    .and_then(|h| crate::sys::try_read(h as usize, 96))
                    .map(|b| b.chunks(8).map(|q| format!("{:016x}", u64::from_le_bytes(q.try_into().unwrap()))).collect::<Vec<_>>().join(" "))
                    .unwrap_or_default();
                format!("{g:#x}:heap{}[{slots}]", heap.map_or("-".to_string(), |t| t.to_string()))
            })
            .collect();
        crate::services::diag_log(|| {
            format!(
                "dispatch pso={pso:#x} user_sgprs={} rsrc2={:#x} threads={:?} root=[{}] root_data=[{}] sgprs={sgprs:x?}",
                regs.user_sgpr_count(),
                regs.rsrc2,
                regs.threads,
                params.join(","),
                heaps.join(",")
            )
        });
    }
    Ok(sgprs)
}

unsafe extern "system" fn cl_copy_buffer_region(
    this: *mut c_void,
    dst: *mut c_void,
    dst_off: u64,
    src: *mut c_void,
    src_off: u64,
    n: u64,
) {
    unsafe {
        rec(this, "CopyBufferRegion");
        tr(this, || trace::Cmd::CopyBuffer { dst: dst as usize, dst_off, src: src as usize, src_off, bytes: n });
    }
    let rt = unsafe { rt(this) };
    let (Some(d), Some(s)) = (rt.resource_state(dst), rt.resource_state(src)) else {
        unsafe { rec(this, "CopyBufferRegion(foreign-resource)") };
        return;
    };
    let (Some((dp, dl)), Some((sp, sl))) = (d.backing.cpu(), s.backing.cpu()) else { return };
    let ok = dst_off.checked_add(n).is_some_and(|e| e <= dl as u64) && src_off.checked_add(n).is_some_and(|e| e <= sl as u64);
    if ok {
        // Performed in stream order on the GPU, or by the CPU at `ExecuteCommandLists`
        // (`execute_copies`), never at record time (m6 p3c P2).
        if n > 0 {
            unsafe { cl(this) }.record(RecordedCmd::CopyBuffer { src_host: sp as u64 + src_off, dst_host: dp as u64 + dst_off, bytes: n });
        }
    } else {
        unsafe { rec(this, "CopyBufferRegion(out-of-bounds)") };
    }
}

/// `D3D12_BOX` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3D12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// `D3D12_SUBRESOURCE_FOOTPRINT` (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` (32 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: SubresourceFootprint,
}

/// `D3D12_TEXTURE_COPY_LOCATION` (48 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextureCopyLocation {
    pub resource: *mut c_void,
    pub copy_type: u32,
    pub _pad: u32,
    pub placed: PlacedSubresourceFootprint,
}

const _: () = {
    assert!(size_of::<D3D12Box>() == 24);
    assert!(size_of::<PlacedSubresourceFootprint>() == 32);
    assert!(size_of::<TextureCopyLocation>() == 48);
};

impl TextureCopyLocation {
    /// `SubresourceIndex` union arm (shares offset `0x10` with `PlacedFootprint.Offset`).
    pub fn subresource_index(&self) -> u32 {
        self.placed.offset as u32
    }
}

fn describe_copy_res(rt: &D3D12XRuntime, res: *mut c_void) -> String {
    let Some(rs) = rt.resource_state(res) else {
        return format!("0x{:x}(foreign)", res as usize);
    };
    format!(
        "0x{:x}(dim={} fmt={} {}x{}x{} mips={} layout=0x{:x} flags=0x{:x} cpu={})",
        res as usize,
        rs.desc.dimension,
        rs.desc.format,
        rs.desc.width,
        rs.desc.height,
        rs.desc.depth_or_array_size,
        rs.desc.mip_levels,
        rs.desc.layout,
        rs.desc.flags,
        rs.backing.cpu().is_some(),
    )
}

fn describe_copy_loc(rt: &D3D12XRuntime, loc: &TextureCopyLocation) -> String {
    let r = describe_copy_res(rt, loc.resource);
    if loc.copy_type == 0 {
        format!("{r} sub={}", loc.subresource_index())
    } else {
        let f = loc.placed.footprint;
        format!(
            "{r} fp(off=0x{:x} fmt={} {}x{}x{} pitch={})",
            loc.placed.offset, f.format, f.width, f.height, f.depth, f.row_pitch
        )
    }
}

unsafe extern "system" fn cl_copy_texture_region(
    this: *mut c_void,
    dst: *const TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const TextureCopyLocation,
    src_box: *const D3D12Box,
) {
    unsafe { rec(this, "CopyTextureRegion") };
    copy_texture_region_impl(this, dst, dst_x, dst_y, dst_z, src, src_box, 0);
}

unsafe extern "system" fn cl_copy_texture_region_x(
    this: *mut c_void,
    dst: *const TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const TextureCopyLocation,
    src_box: *const D3D12Box,
    flags: u32,
) {
    unsafe { rec(this, "CopyTextureRegionX") };
    copy_texture_region_impl(this, dst, dst_x, dst_y, dst_z, src, src_box, flags);
}

/// Resolve `res` to its presenter-owned GPU target (`TargetImage`), if it is a 2D render
/// target, depth/stencil target, UAV texture, or placed alias over one.
fn gpu_target_desc_of(rt: &D3D12XRuntime, res: *mut c_void) -> Option<(hamlet_vk::RenderTargetDesc, u16)> {
    const FLAG_RT: u32 = 0x1;
    const FLAG_DS: u32 = 0x2;
    const FLAG_UAV: u32 = 0x4;
    let rs = rt.resource_state(res)?;
    if rs.desc.dimension != 3 {
        return None;
    }
    if rs.desc.flags & (FLAG_RT | FLAG_DS | FLAG_UAV) != 0 {
        let is_depth = rs.desc.flags & FLAG_DS != 0;
        let desc = rt.target_desc(res, is_depth)?;
        return Some((desc, rs.desc.mip_levels.max(1)));
    }
    if let Some(target_key) = rt.resolve_target_at(rs.gpu_va, &rs.desc.base(), res as u64) {
        let trs = rt.resource_state(target_key as *mut c_void)?;
        let is_depth = trs.desc.flags & FLAG_DS != 0;
        let desc = rt.target_desc(target_key as *mut c_void, is_depth)?;
        return Some((desc, trs.desc.mip_levels.max(1)));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_texture_region_impl(
    this: *mut c_void,
    dst: *const TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const TextureCopyLocation,
    src_box: *const D3D12Box,
    flags: u32,
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let rt = unsafe { rt(this) };
    let d = unsafe { *dst };
    let s = unsafe { *src };
    let b = (!src_box.is_null()).then(|| unsafe { *src_box });
    let dst_tgt = (d.copy_type == 0).then(|| gpu_target_desc_of(rt, d.resource)).flatten();
    let src_tgt = (s.copy_type == 0).then(|| gpu_target_desc_of(rt, s.resource)).flatten();

    // Log up to 32 distinct (src_tgt, dst_tgt, src_type, dst_type, src_fmt, dst_fmt, src_layout, dst_layout, smip, dmip) patterns.
    {
        static PATTERNS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashSet<(bool, bool, u32, u32, u32, u32, u32, u32, u32, u32)>>,
        > = std::sync::OnceLock::new();
        let set = PATTERNS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
        let (sf, sl, smips_pat) = rt.resource_state(s.resource).map_or((0, 0, 1), |r| (r.desc.format, r.desc.layout, r.desc.mip_levels.max(1) as u32));
        let (df, dl, dmips_pat) = rt.resource_state(d.resource).map_or((0, 0, 1), |r| (r.desc.format, r.desc.layout, r.desc.mip_levels.max(1) as u32));
        let smip_pat = if s.copy_type == 0 { s.subresource_index() % smips_pat } else { 0 };
        let dmip_pat = if d.copy_type == 0 { d.subresource_index() % dmips_pat } else { 0 };
        let pat = (src_tgt.is_some(), dst_tgt.is_some(), s.copy_type, d.copy_type, sf, df, sl, dl, smip_pat, dmip_pat);
        let mut g = set.lock().unwrap();
        if g.len() < 32 && g.insert(pat) {
            eprintln!(
                "[hamlet-d3d12x] CopyTextureRegion pattern#{} (tgt s={} d={}) dst=[{}]@({dst_x},{dst_y},{dst_z}) src=[{}] box={b:?} flags=0x{flags:x}",
                g.len() - 1,
                src_tgt.is_some(),
                dst_tgt.is_some(),
                describe_copy_loc(rt, &d),
                describe_copy_loc(rt, &s),
            );
        }
    }

    if let (Some((st, smips)), Some((dt, dmips))) = (src_tgt, dst_tgt) {
        let ssub = s.subresource_index();
        let dsub = d.subresource_index();
        let (smip, slayer) = (ssub % smips as u32, (ssub / smips as u32) as u16);
        let (dmip, dlayer) = (dsub % dmips as u32, (dsub / dmips as u32) as u16);
        if smip == 0 && dmip == 0 {
            let (sx, sy, w, h) = match b {
                Some(bx) => (
                    bx.left,
                    bx.top,
                    bx.right.saturating_sub(bx.left),
                    bx.bottom.saturating_sub(bx.top),
                ),
                None => (0, 0, st.width, st.height),
            };
            if w > 0 && h > 0 {
                unsafe { cl(this) }.record(RecordedCmd::CopyImage {
                    src: st,
                    dst: dt,
                    src_offset: [sx, sy],
                    dst_offset: [dst_x, dst_y],
                    extent: [w, h],
                    src_layer: slayer,
                    dst_layer: dlayer,
                });
                unsafe { rec(this, "CopyTextureRegion(gpu-image)") };
                return;
            }
        } else {
            // Target<->target mip > 0: do not fall through to non-target/CPU path.
            unsafe { rec(this, "CopyTextureRegion(gpu-image-mip)") };
            return;
        }
    }
    if let Some((st, smips)) = src_tgt
        && d.copy_type == 1
        && let Some(drs) = rt.resource_state(d.resource)
        && let Some((dp, dl)) = drs.backing.cpu()
    {
        let ssub = s.subresource_index();
        let (smip, slayer) = (ssub % smips as u32, (ssub / smips as u32) as u16);
        let fp = d.placed.footprint;
        let bpp = hamlet_vk::textures::dxgi_texel_format(fp.format)
            .filter(|f| !f.is_compressed())
            .map(|f| f.block_bytes);
        if smip == 0
            && let Some(bpp) = bpp
            && bpp > 0
            && fp.row_pitch % bpp == 0
        {
            let (sx, sy, w, h) = match b {
                Some(bx) => (bx.left, bx.top, bx.right.saturating_sub(bx.left), bx.bottom.saturating_sub(bx.top)),
                None => (0, 0, fp.width.min(st.width), fp.height.min(st.height)),
            };
            let row_texels = fp.row_pitch / bpp;
            let bytes = if h > 0 {
                (h.saturating_sub(1) as u64) * (fp.row_pitch as u64) + (w as u64) * (bpp as u64)
            } else {
                0
            };
            if w > 0
                && h > 0
                && row_texels >= w
                && d.placed.offset.checked_add(bytes).is_some_and(|e| e <= dl as u64)
            {
                let dst_host = dp as u64 + d.placed.offset;
                rt.gpu.note_gpu_writable_range(dst_host, bytes);
                unsafe { cl(this) }.record(RecordedCmd::CopyImageToBuffer {
                    src: st,
                    src_offset: [sx, sy],
                    extent: [w, h],
                    src_layer: slayer,
                    dst_host,
                    dst_bytes: bytes,
                    row_texels,
                });
                unsafe { rec(this, "CopyTextureRegion(gpu-i2b)") };
                return;
            }
        } else if smip > 0 {
            unsafe { rec(this, "CopyTextureRegion(gpu-i2b-mip)") };
            return;
        }
    }
    // m6 p3m4: raw BC blocks copied out of a UAV texture (or another GPU-filled BC texture)
    // into a block-compressed sampled texture.
    if d.copy_type == 0
        && dst_tgt.is_none()
        && let Some(outcome) = unsafe { try_copy_to_bc(this, rt, &d, [dst_x, dst_y, dst_z], &s, b) }
    {
        unsafe { rec(this, outcome) };
        return;
    }
    // m6 p3la: upload buffer -> texture and texture -> texture into a plain (non-target)
    // texture. Its texels live in its memory, which the sampled-texture checks read; the copy
    // becomes block-row `CopyBuffer`s, performed in stream order at `ExecuteCommandLists`
    // like `CopyBufferRegion` (which also marks the destination texture dirty).
    if dst_tgt.is_none() && src_tgt.is_none() && d.copy_type == 0 {
        match texture_copy_rows(rt, &d, [dst_x, dst_y, dst_z], &s, b) {
            Ok(rows) => {
                let l = unsafe { cl(this) };
                for (src_host, dst_host, bytes) in rows {
                    l.record(RecordedCmd::CopyBuffer { src_host, dst_host, bytes });
                }
                unsafe { rec(this, if s.copy_type == 1 { "CopyTextureRegion(buffer-to-texture)" } else { "CopyTextureRegion(texture-to-texture)" }) };
                return;
            }
            Err(why) => {
                unsafe { rec(this, why) };
                return;
            }
        }
    }
    unsafe { rec(this, "CopyTextureRegion(non-target)") };
}

/// m6 p3m4: `CopyTextureRegion` into a block-compressed 2D texture `d` from either a GPU UAV
/// texture holding raw blocks (one texel = one block: `R32G32B32A32_UINT` for 16-byte BC2 /
/// BC3 / BC5 / BC6H / BC7 blocks, `R32G32_UINT` for 8-byte BC1 / BC4 blocks) or a BC texture
/// the GPU already fills. The destination is promoted to a presenter-owned multi-mip BC image
/// (its SRV slots bind it, CPU uploads leave it alone) and the copy is recorded in stream
/// order. `None` = not such a copy (the other paths handle it); `Some(name)` = handled or
/// dropped with a counted reason.
///
/// # Safety
/// `this` must be a live command list proxy.
unsafe fn try_copy_to_bc(
    this: *mut c_void,
    rt: &D3D12XRuntime,
    d: &TextureCopyLocation,
    dst_xyz: [u32; 3],
    s: &TextureCopyLocation,
    b: Option<D3D12Box>,
) -> Option<&'static str> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if s.copy_type != 0 || !*ENABLED.get_or_init(|| std::env::var("HAMLET_BC_COPY").map_or(true, |v| v != "0")) {
        return None;
    }
    let drs = rt.resource_state(d.resource)?;
    if drs.desc.dimension != crate::com::RESOURCE_DIMENSION_TEXTURE2D {
        return None;
    }
    let dfmt = hamlet_vk::textures::dxgi_texel_format(drs.desc.format).filter(|f| f.is_compressed())?;
    let srs = rt.resource_state(s.resource)?;
    let src_bc = rt.gpu.bc_desc_of(s.resource as u64);
    let src_tgt = gpu_target_desc_of(rt, s.resource);
    if src_bc.is_none() && src_tgt.is_none() {
        return None;
    }
    let dmips = crate::resource::mip_count(&drs.desc.base()).max(1);
    let dlayers = (drs.desc.depth_or_array_size as u32).max(1);
    let dsub = d.subresource_index();
    let (dmip, dlayer) = (dsub % dmips, dsub / dmips);
    if dlayer >= dlayers {
        return Some("CopyTextureRegion(bc-subresource)");
    }
    if dst_xyz[2] != 0 || b.is_some_and(|bx| bx.front != 0 || bx.back > 1) {
        return Some("CopyTextureRegion(bc-depth-slice)");
    }
    let smips = crate::resource::mip_count(&srs.desc.base()).max(1);
    let ssub = s.subresource_index();
    let (smip, slayer) = (ssub % smips, ssub / smips);
    let width = drs.desc.width.min(u32::MAX as u64) as u32;
    let height = drs.desc.height.max(1);

    if let Some(sbc) = src_bc {
        // GPU BC -> BC (mip streaming from a texture whose texels the GPU wrote): whole mips.
        let same_format = hamlet_vk::textures::dxgi_texel_format(srs.desc.format).is_some_and(|f| f.vk == dfmt.vk);
        if !same_format {
            return Some("CopyTextureRegion(bc-format-mismatch)");
        }
        if b.is_some() || dst_xyz != [0, 0, 0] {
            return Some("CopyTextureRegion(bc-partial)");
        }
        let desc = rt.gpu.bc_promote(d.resource as u64, drs.desc.format, width, height, dmips, dlayers);
        unsafe { cl(this) }.record(RecordedCmd::CopyBcImage { src: sbc, dst: desc, src_mip: smip, dst_mip: dmip, src_layer: slayer, dst_layer: dlayer });
        return Some("CopyTextureRegion(gpu-bc-to-bc)");
    }

    let (st, _) = src_tgt?;
    let Some(sfmt) = hamlet_vk::textures::dxgi_texel_format(st.dxgi_format).filter(|f| !f.is_compressed() && !st.is_depth) else {
        return Some("CopyTextureRegion(bc-src-format)");
    };
    if sfmt.block_bytes != dfmt.block_bytes {
        return Some("CopyTextureRegion(bc-block-size)");
    }
    if dst_xyz[0] % 4 != 0 || dst_xyz[1] % 4 != 0 {
        return Some("CopyTextureRegion(bc-unaligned)");
    }
    if dmip >= dmips || smip >= smips {
        return Some("CopyTextureRegion(bc-subresource)");
    }
    let sdesc = rt.mip_target_desc(st, smip);
    let (sx, sy, w, h) = match b {
        Some(bx) => (bx.left, bx.top, bx.right.saturating_sub(bx.left), bx.bottom.saturating_sub(bx.top)),
        None => (0, 0, sdesc.width, sdesc.height),
    };
    if w == 0 || h == 0 {
        return Some("CopyTextureRegion(bc-empty)");
    }
    let desc = rt.gpu.bc_promote(d.resource as u64, drs.desc.format, width, height, dmips, dlayers);
    rt.gpu.queue_target(sdesc);
    unsafe { cl(this) }.record(RecordedCmd::CopyImageToBc {
        src: sdesc,
        dst: desc,
        src_offset: [sx, sy],
        dst_offset: [dst_xyz[0], dst_xyz[1]],
        extent: [w, h],
        src_layer: slayer as u16,
        dst_mip: dmip,
        dst_layer: dlayer,
    });
    Some("CopyTextureRegion(gpu-to-bc)")
}

/// Location of subresource `sub` of linear texture `desc` in its memory: `(offset, row pitch,
/// block rows, width, height)` (Hamlet footprint layout, the one the sampled-texture plan reads).
fn linear_subresource(desc: &crate::com::ResourceDesc, sub: u32) -> Option<(u64, u64, u32, u32, u32)> {
    let total = crate::resource::mip_count(desc).max(1) * (desc.depth_or_array_size as u32).max(1);
    if sub >= total || desc.dimension != 3 || crate::gfx10_tiling::SwMode::from_layout(desc.layout).is_some() {
        return None;
    }
    let (fps, _) = crate::resource::copyable_footprints(desc, 0, sub + 1, 0);
    let (p, info) = *fps.last()?;
    Some((p.offset, p.footprint.row_pitch as u64, info.num_rows, p.footprint.width, p.footprint.height))
}

/// The block-row copies `(src host, dst host, bytes)` of a `CopyTextureRegion` into linear
/// texture `d` from an upload-buffer footprint or another linear texture (adjacent rows are
/// merged). `Err` = the reason the copy is skipped (counted, never faults).
pub(crate) fn texture_copy_rows(
    rt: &D3D12XRuntime,
    d: &TextureCopyLocation,
    dst_xyz: [u32; 3],
    s: &TextureCopyLocation,
    b: Option<D3D12Box>,
) -> Result<Vec<(u64, u64, u64)>, &'static str> {
    let drs = rt.resource_state(d.resource).ok_or("CopyTextureRegion(foreign-dst)")?;
    let srs = rt.resource_state(s.resource).ok_or("CopyTextureRegion(foreign-src)")?;
    let (dp, dl) = drs.backing.cpu().ok_or("CopyTextureRegion(dst-no-cpu)")?;
    let (sp, sl) = srs.backing.cpu().ok_or("CopyTextureRegion(src-no-cpu)")?;
    let (doff, dpitch, _, dw, dh) = linear_subresource(&drs.desc.base(), d.subresource_index()).ok_or("CopyTextureRegion(dst-tiled-or-3d)")?;
    let (soff, spitch, sw, sh, sfmt) = match s.copy_type {
        1 => {
            let f = s.placed.footprint;
            (s.placed.offset, f.row_pitch as u64, f.width, f.height, f.format)
        }
        0 => {
            let (o, p, _, w, h) = linear_subresource(&srs.desc.base(), s.subresource_index()).ok_or("CopyTextureRegion(src-tiled-or-3d)")?;
            (o, p, w, h, srs.desc.format)
        }
        _ => return Err("CopyTextureRegion(src-type)"),
    };
    let (bpb, block) = crate::resource::format_block_info(drs.desc.format);
    let (sbpb, sblock) = crate::resource::format_block_info(sfmt);
    if bpb == 0 || block == 0 || (sfmt != 0 && (sbpb, sblock) != (bpb, block)) {
        return Err("CopyTextureRegion(format-mismatch)");
    }
    if dst_xyz[2] != 0 || b.is_some_and(|bx| bx.front != 0 || bx.back > 1) {
        return Err("CopyTextureRegion(depth-slice)");
    }
    let (sx, sy, w, h) = match b {
        Some(bx) => (bx.left, bx.top, bx.right.saturating_sub(bx.left), bx.bottom.saturating_sub(bx.top)),
        None => (0, 0, sw, sh),
    };
    let (dx, dy) = (dst_xyz[0], dst_xyz[1]);
    // Clamp to both extents; block formats copy whole blocks.
    let w = w.min(sw.saturating_sub(sx)).min(dw.saturating_sub(dx));
    let h = h.min(sh.saturating_sub(sy)).min(dh.saturating_sub(dy));
    if w == 0 || h == 0 {
        return Err("CopyTextureRegion(empty)");
    }
    if sx % block != 0 || sy % block != 0 || dx % block != 0 || dy % block != 0 {
        return Err("CopyTextureRegion(unaligned-block)");
    }
    let row_bytes = w.div_ceil(block) as u64 * bpb as u64;
    let rows = h.div_ceil(block) as u64;
    let src0 = soff + (sy / block) as u64 * spitch + (sx / block) as u64 * bpb as u64;
    let dst0 = doff + (dy / block) as u64 * dpitch + (dx / block) as u64 * bpb as u64;
    let end = |base: u64, pitch: u64| base + (rows - 1) * pitch + row_bytes;
    if row_bytes > spitch || row_bytes > dpitch || end(src0, spitch) > sl as u64 || end(dst0, dpitch) > dl as u64 {
        return Err("CopyTextureRegion(out-of-bounds)");
    }
    let mut out: Vec<(u64, u64, u64)> = Vec::new();
    for r in 0..rows {
        let (s_at, d_at) = (sp as u64 + src0 + r * spitch, dp as u64 + dst0 + r * dpitch);
        match out.last_mut() {
            Some((ls, ld, n)) if *ls + *n == s_at && *ld + *n == d_at => *n += row_bytes,
            _ => out.push((s_at, d_at, row_bytes)),
        }
    }
    Ok(out)
}

unsafe extern "system" fn cl_copy_resource(this: *mut c_void, dst: *mut c_void, src: *mut c_void) {
    unsafe { rec(this, "CopyResource") };
    let rt = unsafe { rt(this) };
    let (Some(d), Some(s)) = (rt.resource_state(dst), rt.resource_state(src)) else { return };
    let src_tgt = gpu_target_desc_of(rt, src);
    let dst_tgt = gpu_target_desc_of(rt, dst);
    if let (Some((st, _)), Some((dt, _))) = (src_tgt, dst_tgt) {
        let layers = st.layers().min(dt.layers());
        let w = st.width.min(dt.width);
        let h = st.height.min(dt.height);
        if w > 0 && h > 0 {
            for layer in 0..layers {
                unsafe { cl(this) }.record(RecordedCmd::CopyImage {
                    src: st,
                    dst: dt,
                    src_offset: [0, 0],
                    dst_offset: [0, 0],
                    extent: [w, h],
                    src_layer: layer as u16,
                    dst_layer: layer as u16,
                });
            }
            unsafe { rec(this, "CopyResource(gpu-image)") };
            return;
        }
    } else if let Some((st, _)) = src_tgt {
        // GPU render target -> CPU-backed buffer/readback resource: emit `CopyImageToBuffer`
        // instead of copying stale host RAM from the GPU-owned target.
        if let Some((dp, dl)) = d.backing.cpu()
            && let Some(bpp) = hamlet_vk::textures::dxgi_texel_format(st.dxgi_format)
                .filter(|f| !f.is_compressed())
                .map(|f| f.block_bytes)
            && bpp > 0
        {
            let bytes = (st.width as u64)
                .saturating_mul(st.height as u64)
                .saturating_mul(bpp as u64);
            if bytes > 0 && bytes <= dl as u64 {
                rt.gpu.note_gpu_writable_range(dp as u64, bytes);
                unsafe { cl(this) }.record(RecordedCmd::CopyImageToBuffer {
                    src: st,
                    src_offset: [0, 0],
                    extent: [st.width, st.height],
                    src_layer: 0,
                    dst_host: dp as u64,
                    dst_bytes: bytes,
                    row_texels: st.width,
                });
                unsafe { rec(this, "CopyResource(gpu-i2b)") };
                return;
            }
        }
        unsafe { rec(this, "CopyResource(gpu-src-unsupported)") };
        return;
    } else if dst_tgt.is_some() {
        // CPU-backed source -> GPU-owned target: do not silently copy into unused host RAM.
        unsafe { rec(this, "CopyResource(gpu-dst-unsupported)") };
        return;
    }
    if let (Some((dp, dl)), Some((sp, sl))) = (d.backing.cpu(), s.backing.cpu()) {
        let n = (d.size.min(s.size) as usize).min(dl).min(sl);
        if n > 0 {
            unsafe { cl(this) }.record(RecordedCmd::CopyBuffer { src_host: sp as u64, dst_host: dp as u64, bytes: n as u64 });
        }
    }
}

unsafe extern "system" fn cl_ia_set_primitive_topology(this: *mut c_void, topo: u32) {
    unsafe {
        rec(this, "IASetPrimitiveTopology");
        let c = cl(this);
        c.topology.store(topo, Ordering::Relaxed);
        c.record(RecordedCmd::SetPrimitiveTopology(topo));
        tr(this, || trace::Cmd::Topology(topo));
    }
}

/// `D3D12_VIEWPORT`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// `D3D12_RECT`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub format: u32,
}

/// Records viewport 0 (the presenter draws into a single viewport).
unsafe extern "system" fn cl_rs_set_viewports(this: *mut c_void, n: u32, p: *const Viewport) {
    unsafe { rec(this, "RSSetViewports") };
    if n == 0 || !proxy::plausible_ptr(p) {
        return;
    }
    unsafe {
        tr(this, || {
            let all = std::slice::from_raw_parts(p, n.min(16) as usize);
            trace::Cmd::Viewports(all.iter().map(|v| [v.x, v.y, v.w, v.h, v.min_depth, v.max_depth]).collect())
        })
    };
    let v = unsafe { *p };
    unsafe { cl(this) }.record(RecordedCmd::SetViewport {
        x: v.x,
        y: v.y,
        w: v.w,
        h: v.h,
        min_depth: v.min_depth,
        max_depth: v.max_depth,
    });
}

/// Records scissor rect 0.
unsafe extern "system" fn cl_rs_set_scissor_rects(this: *mut c_void, n: u32, p: *const Rect) {
    unsafe { rec(this, "RSSetScissorRects") };
    if n == 0 || !proxy::plausible_ptr(p) {
        return;
    }
    unsafe {
        tr(this, || {
            let all = std::slice::from_raw_parts(p, n.min(16) as usize);
            trace::Cmd::Scissors(all.iter().map(|r| [r.left, r.top, r.right, r.bottom]).collect())
        })
    };
    let r = unsafe { *p };
    unsafe { cl(this) }.record(RecordedCmd::SetScissor { left: r.left, top: r.top, right: r.right, bottom: r.bottom });
}

/// `RSSetDepthBiasX`: polygon offset of the following draws. **Inferred signature**: the
/// three floats of the public desktop `RSSetDepthBias(DepthBias, DepthBiasClamp,
/// SlopeScaledDepthBias)`. Not observed in any run so far (0 calls up to m6 p3lb), so the
/// values are logged on first use. The first non-zero bias turns the dynamic depth bias on
/// for the pipelines registered from then on.
unsafe extern "system" fn cl_rs_set_depth_bias_x(this: *mut c_void, bias: f32, clamp: f32, slope: f32) {
    unsafe { rec(this, "RSSetDepthBiasX") };
    static SEEN: std::sync::Once = std::sync::Once::new();
    SEEN.call_once(|| eprintln!("[hamlet-d3d12x] RSSetDepthBiasX first call: bias={bias} clamp={clamp} slope={slope} (signature inferred)"));
    if depth_bias_is_set(bias, slope) && hamlet_vk::pipeline::note_depth_bias_used() {
        eprintln!("[hamlet-d3d12x] RSSetDepthBiasX non-zero bias={bias} clamp={clamp} slope={slope}: dynamic depth bias on for new pipelines");
    }
    unsafe { cl(this) }.record(RecordedCmd::SetDepthBias { constant: bias, clamp, slope });
}

/// A bias that changes rasterized depth (finite and not all zero).
pub(crate) fn depth_bias_is_set(bias: f32, slope: f32) -> bool {
    bias.is_finite() && slope.is_finite() && (bias != 0.0 || slope != 0.0)
}

/// Depth bounds the title may set: both finite, `0 <= min <= max <= 1`.
pub(crate) fn depth_bounds_valid(min: f32, max: f32) -> bool {
    min.is_finite() && max.is_finite() && 0.0 <= min && min <= max && max <= 1.0
}

/// Record the depth bounds of the following draws and count them in the state census.
unsafe fn record_depth_bounds(this: *mut c_void, api: &'static str, min: f32, max: f32) {
    crate::hwstate::note(|| {
        let kind = if !depth_bounds_valid(min, max) {
            "invalid"
        } else if min == 0.0 && max == 1.0 {
            "whole-range"
        } else {
            "narrowed"
        };
        format!("{api} {kind}")
    });
    if depth_bounds_valid(min, max) {
        let c = unsafe { cl(this) };
        c.record(RecordedCmd::SetDepthBounds { min, max });
        c.bounds_narrowed.store(min != 0.0 || max != 1.0, Ordering::Relaxed);
    }
}

/// A draw recorded while the list's depth bounds are narrower than 0..1: counted in the state
/// census with the bound PSO's depth state, so a run shows which passes the title means to
/// limit and whether their pipelines carry the depth-bounds enable (m6 p3m12 gate `g1`: 713
/// narrowed `OMSetDepthBoundsX` calls, no pipeline with the test).
fn note_draw_under_bounds(rt: &D3D12XRuntime, c: &CommandListState, pso: usize, what: &'static str) {
    if !c.bounds_narrowed.load(Ordering::Relaxed) {
        return;
    }
    crate::hwstate::note(|| match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => match &p.native {
            Some(n) => format!(
                "{what} under narrowed depth bounds: pso kind={} vs={:016x} ps={:016x} depth={} write={} func={} stencil={} state_depth_bounds={} type5={}",
                p.kind, n.vs_hash, n.ps_hash, n.state.depth_enable as u8, n.state.depth_write as u8, n.state.depth_func, n.state.stencil_enable as u8, n.state.depth_bounds, n.has_derived_type5 as u8
            ),
            None => format!("{what} under narrowed depth bounds: pso kind={} (no native program)", p.kind),
        },
        _ => format!("{what} under narrowed depth bounds: no pso"),
    });
}

/// 109 — `OMSetDepthBounds(FLOAT Min, FLOAT Max)` (public `ID3D12GraphicsCommandList1`): the
/// depth bounds of the following draws, used by pipelines whose depth-stencil state enables the
/// test. Values outside `0 <= Min <= Max <= 1` are counted and ignored.
unsafe extern "system" fn cl_om_set_depth_bounds(this: *mut c_void, min: f32, max: f32) {
    unsafe {
        rec(this, "OMSetDepthBounds");
        record_depth_bounds(this, "OMSetDepthBounds", min, max);
    }
}

/// Raw argument registers of a call whose parameter types are not known: `rdx`, `r8`, `r9` and
/// the low dwords of `xmm1`, `xmm2`, `xmm3` (a Win64 float argument is in the `xmm` register of
/// its position, an integer one in the general register).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct RawArgs {
    pub ints: [u64; 3],
    pub floats: [f32; 3],
}

/// 70 — `OMSetDepthBoundsX`. Entry stub: saves the six argument registers and calls
/// [`om_set_depth_bounds_x`] with a pointer to them (`rcx` = `this` is passed on).
#[unsafe(naked)]
unsafe extern "system" fn cl_om_set_depth_bounds_x(_this: *mut c_void) {
    // On entry `rsp` is 8 mod 16; 0x48 bytes realign it and hold the callee's 32-byte home
    // area plus the 36-byte `RawArgs` at `rsp + 0x20`.
    core::arch::naked_asm!(
        "sub rsp, 0x48",
        "mov [rsp + 0x20], rdx",
        "mov [rsp + 0x28], r8",
        "mov [rsp + 0x30], r9",
        "movd dword ptr [rsp + 0x38], xmm1",
        "movd dword ptr [rsp + 0x3c], xmm2",
        "movd dword ptr [rsp + 0x40], xmm3",
        "lea rdx, [rsp + 0x20]",
        "call {inner}",
        "add rsp, 0x48",
        "ret",
        inner = sym om_set_depth_bounds_x,
    )
}

/// `(min, max)` of an `OMSetDepthBoundsX` call from its raw registers: the two floats of the
/// public `OMSetDepthBounds(FLOAT Min, FLOAT Max)`, i.e. `xmm1`, `xmm2`. Measured (m6 p3m12
/// runs d1 and d2, 25,867 calls): `xmm1` = 0.0 and `xmm2` = 1.0 in every call, while `rdx` is 0
/// or a leftover value and `xmm3` changes from call to call. The title never narrows the
/// bounds in the intro and the first 140 3D frames, so the order of the two floats rests on
/// that one pair.
pub(crate) fn depth_bounds_x_args(a: &RawArgs) -> (f32, f32) {
    (a.floats[0], a.floats[1])
}

/// Body of [`cl_om_set_depth_bounds_x`]. The first calls are logged with every raw register so
/// the inferred signature can be checked against what the title passes.
unsafe extern "system" fn om_set_depth_bounds_x(this: *mut c_void, raw: *const RawArgs) {
    let a = unsafe { *raw };
    unsafe { rec(this, "OMSetDepthBoundsX") };
    crate::callring::amend_args(a.ints);
    static SITE: AtomicU32 = AtomicU32::new(0);
    if crate::hwstate::first(&SITE, 16) {
        eprintln!(
            "[hamlet-d3d12x] OMSetDepthBoundsX first calls: rdx={:#x} r8={:#x} r9={:#x} xmm1={} xmm2={} xmm3={} frame={} (taken as Min = xmm1, Max = xmm2)",
            a.ints[0],
            a.ints[1],
            a.ints[2],
            crate::hwstate::f(a.floats[0]),
            crate::hwstate::f(a.floats[1]),
            crate::hwstate::f(a.floats[2]),
            crate::vk_bridge::present_count()
        );
    }
    let (min, max) = depth_bounds_x_args(&a);
    // The first calls that narrow the bounds, with every raw register and the bound PSO.
    static NARROWED: AtomicU32 = AtomicU32::new(0);
    if depth_bounds_valid(min, max) && (min != 0.0 || max != 1.0) {
        crate::hwstate::note(|| format!("OMSetDepthBoundsX narrowed to {min:.3}..{max:.3}"));
        if crate::hwstate::first(&NARROWED, 32) {
            eprintln!(
                "[hamlet-d3d12x] OMSetDepthBoundsX narrowed: min={min} max={max} rdx={:#x} r8={:#x} r9={:#x} xmm3={} gfx_pso={:#x} frame={}",
                a.ints[0],
                a.ints[1],
                a.ints[2],
                crate::hwstate::f(a.floats[2]),
                unsafe { cl(this) }.pso.load(Ordering::Relaxed),
                crate::vk_bridge::present_count()
            );
        }
    }
    // `rdx` is not a parameter of the inferred signature; its value is counted so a run shows
    // whether it follows the bounds (it would if the call carried an enable flag there).
    crate::hwstate::note(|| {
        let rdx = match a.ints[0] {
            0 => "0",
            1 => "1",
            _ => "other",
        };
        format!("OMSetDepthBoundsX rdx={rdx} with {}", if min == 0.0 && max == 1.0 { "0..1" } else { "other bounds" })
    });
    unsafe { record_depth_bounds(this, "OMSetDepthBoundsX", min, max) };
}

/// Sample mask of the bound graphics PSO (`0xFFFF_FFFF` when absent or default).
pub(crate) fn pso_sample_mask(rt: &D3D12XRuntime, pso: usize) -> u32 {
    match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => p.native.as_ref().map_or(u32::MAX, |n| n.sample_mask),
        _ => u32::MAX,
    }
}

/// Z6 (m6 p3m14a / p3m14b): suppress a draw ONLY when the effective sample mask
/// `(pso_sample_mask & dynamic_sample_mask)` is completely zero (`0x0000_0000`).
/// Alternating half-masks (`0xffff_0000` / `0x0000_ffff`) are NOT zero masks and must not be
/// dropped; log the first 8 distinct PSO hashes drawn under each of those masks (plus `0x0`) in
/// `hw_state_census`.
pub(crate) fn draw_suppressed_by_sample_mask(rt: &D3D12XRuntime, c: &CommandListState) -> bool {
    let pso = c.pso.load(Ordering::Relaxed);
    let pso_sm = pso_sample_mask(rt, pso);
    let dyn_sm = c.sample_mask.load(Ordering::Relaxed);
    // `OMSetSampleMaskX` carries a 64-bit 2x2-quad AA mask (4 x 16-bit per-pixel masks:
    // `PA_SC_AA_MASK_X0Y0_X1Y0` in [31:0], `PA_SC_AA_MASK_X0Y1_X1Y1` in [63:32]).
    // Fold all four 16-bit quad lanes before ANDing with `pso_sm` so upper-32 stipple masks
    // such as `0x0000_ffff_0000_0000` are never truncated to 0 and falsely dropped.
    let q = (dyn_sm as u16) | ((dyn_sm >> 16) as u16) | ((dyn_sm >> 32) as u16) | ((dyn_sm >> 48) as u16);
    let eff = pso_sm & ((q as u32) | ((q as u32) << 16));
    if matches!(eff, 0x0000_0000 | 0xffff_0000 | 0x0000_ffff) {
        let (vs_h, ps_h, mesh) = match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
            Some(ProxyState::Pso(p)) => p.native.as_ref().map_or((0, 0, false), |n| (n.vs_hash, n.ps_hash, n.mesh)),
            _ => (0, 0, false),
        };
        static SEEN: std::sync::LazyLock<std::sync::Mutex<[std::collections::HashSet<(u64, u64)>; 3]>> =
            std::sync::LazyLock::new(Default::default);
        let bucket = match eff {
            0x0000_0000 => 0,
            0xffff_0000 => 1,
            _ => 2,
        };
        let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
        let record = seen[bucket].contains(&(vs_h, ps_h))
            || (seen[bucket].len() < 8 && seen[bucket].insert((vs_h, ps_h)));
        drop(seen);
        if record {
            let stg = if mesh { "ms" } else { "vs" };
            crate::hwstate::note(|| format!("sample-mask draw eff={eff:#x} {stg}={vs_h:016x} ps={ps_h:016x}"));
        }
    }
    if eff == 0 {
        rt.presentation.sample_mask_suppressed_draws.fetch_add(1, Ordering::Relaxed);
        crate::hwstate::note(|| format!("sample-mask suppressed draw pso_sm={pso_sm:#x} dyn_sm={dyn_sm:#x}"));
        return true;
    }
    false
}

/// 142 — `OMSetSampleMaskX(UINT64 SampleMask)` (m6 p3m14a Z6 / M7 Sprint 4B). Entry stub saves raw registers.
#[unsafe(naked)]
unsafe extern "system" fn cl_om_set_sample_mask_x(_this: *mut c_void) {
    core::arch::naked_asm!(
        "sub rsp, 0x48",
        "mov [rsp + 0x20], rdx",
        "mov [rsp + 0x28], r8",
        "mov [rsp + 0x30], r9",
        "movd dword ptr [rsp + 0x38], xmm1",
        "movd dword ptr [rsp + 0x3c], xmm2",
        "movd dword ptr [rsp + 0x40], xmm3",
        "lea rdx, [rsp + 0x20]",
        "call {inner}",
        "add rsp, 0x48",
        "ret",
        inner = sym om_set_sample_mask_x,
    )
}

unsafe extern "system" fn om_set_sample_mask_x(this: *mut c_void, raw: *const RawArgs) {
    let a = unsafe { *raw };
    unsafe { rec(this, "OMSetSampleMaskX") };
    crate::callring::amend_args(a.ints);
    let mask = a.ints[0];
    let c = unsafe { cl(this) };
    c.sample_mask.store(mask, Ordering::Relaxed);
    let frame = crate::vk_bridge::present_count();
    crate::hwstate::note(|| format!("OMSetSampleMaskX mask={mask:#x}"));
    static FIRST: AtomicU32 = AtomicU32::new(0);
    if crate::hwstate::first(&FIRST, 16) {
        eprintln!(
            "[hamlet-d3d12x] OMSetSampleMaskX first calls: rdx={:#x} r8={:#x} r9={:#x} mask={mask:#x} frame={frame}",
            a.ints[0], a.ints[1], a.ints[2]
        );
    }
    static ZERO_MASK: AtomicU32 = AtomicU32::new(0);
    if mask == 0 && crate::hwstate::first(&ZERO_MASK, 16) {
        eprintln!(
            "[hamlet-d3d12x] OMSetSampleMaskX zero: mask={mask:#x} rdx={:#x} r8={:#x} gfx_pso={:#x} frame={frame}",
            a.ints[0],
            a.ints[1],
            c.pso.load(Ordering::Relaxed)
        );
    }
}

/// 75 — `SetPixelShaderDepthForceZOrderX` (m6 p3m14a Z7). Entry stub saves raw registers.
#[unsafe(naked)]
unsafe extern "system" fn cl_set_ps_depth_force_z_order_x(_this: *mut c_void) {
    core::arch::naked_asm!(
        "sub rsp, 0x48",
        "mov [rsp + 0x20], rdx",
        "mov [rsp + 0x28], r8",
        "mov [rsp + 0x30], r9",
        "movd dword ptr [rsp + 0x38], xmm1",
        "movd dword ptr [rsp + 0x3c], xmm2",
        "movd dword ptr [rsp + 0x40], xmm3",
        "lea rdx, [rsp + 0x20]",
        "call {inner}",
        "add rsp, 0x48",
        "ret",
        inner = sym set_ps_depth_force_z_order_x,
    )
}

/// Decode `SetPixelShaderDepthForceZOrderX` raw argument: `1` (or `u32::MAX`) forces early Z;
/// `0` (default) or `2` (late Z) leaves early Z off.
pub(crate) fn force_early_z_from_arg(arg0: u32) -> bool {
    arg0 == 1 || arg0 == u32::MAX
}

unsafe extern "system" fn set_ps_depth_force_z_order_x(this: *mut c_void, raw: *const RawArgs) {
    let a = unsafe { *raw };
    unsafe { rec(this, "SetPixelShaderDepthForceZOrderX") };
    crate::callring::amend_args(a.ints);
    let arg0 = a.ints[0] as u32;
    let force = force_early_z_from_arg(arg0);
    let c = unsafe { cl(this) };
    c.force_early_z.store(force, Ordering::Relaxed);
    c.record(RecordedCmd::SetForceEarlyZ(force));
    let frame = crate::vk_bridge::present_count();
    crate::hwstate::note(|| format!("SetPixelShaderDepthForceZOrderX arg0={arg0:#x} force_early_z={force}"));
    static FIRST: AtomicU32 = AtomicU32::new(0);
    if crate::hwstate::first(&FIRST, 16) {
        eprintln!(
            "[hamlet-d3d12x] SetPixelShaderDepthForceZOrderX first calls: rdx={:#x} r8={:#x} r9={:#x} arg0={arg0:#x} force={force} gfx_pso={:#x} frame={frame}",
            a.ints[0],
            a.ints[1],
            a.ints[2],
            c.pso.load(Ordering::Relaxed)
        );
    }
    static NONZERO: AtomicU32 = AtomicU32::new(0);
    if arg0 != 0 && crate::hwstate::first(&NONZERO, 16) {
        eprintln!(
            "[hamlet-d3d12x] SetPixelShaderDepthForceZOrderX nonzero: arg0={arg0:#x} r8={:#x} r9={:#x} force={force} gfx_pso={:#x} frame={frame}",
            a.ints[1],
            a.ints[2],
            c.pso.load(Ordering::Relaxed)
        );
    }
}

/// Name of a `D3D12_QUERY_TYPE` value.
pub(crate) fn query_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "OCCLUSION",
        1 => "BINARY_OCCLUSION",
        2 => "TIMESTAMP",
        3 => "PIPELINE_STATISTICS",
        4 => "SO_STATISTICS_STREAM0",
        5 => "SO_STATISTICS_STREAM1",
        6 => "SO_STATISTICS_STREAM2",
        7 => "SO_STATISTICS_STREAM3",
        8 => "VIDEO_DECODE_STATISTICS",
        9 => "PIPELINE_STATISTICS1",
        _ => "OTHER",
    }
}

/// 28 — `BeginQuery(pQueryHeap, Type, Index)` (m6 p3m14a Z9).
unsafe extern "system" fn cl_begin_query(this: *mut c_void, heap: *mut c_void, query_type: u32, index: u32) {
    unsafe { rec(this, "BeginQuery") };
    crate::hwstate::note(|| format!("BeginQuery type={query_type}({})", query_type_name(query_type)));
    if query_type == 0 || query_type == 1 {
        unsafe { cl(this) }.record(RecordedCmd::BeginQuery { heap: heap as u64, query_type, index });
    }
}

/// 29 — `EndQuery(pQueryHeap, Type, Index)` (m6 p3m14a Z9).
unsafe extern "system" fn cl_end_query(this: *mut c_void, heap: *mut c_void, query_type: u32, index: u32) {
    unsafe { rec(this, "EndQuery") };
    crate::hwstate::note(|| format!("EndQuery type={query_type}({})", query_type_name(query_type)));
    if query_type == 0 || query_type == 1 {
        unsafe { cl(this) }.record(RecordedCmd::EndQuery { heap: heap as u64, query_type, index });
    }
}

/// 30 — `ResolveQueryData(pQueryHeap, Type, StartIndex, NumQueries, pDestinationBuffer, AlignedDestinationBufferOffset)` (m6 p3m14a Z9).
unsafe extern "system" fn cl_resolve_query_data(
    this: *mut c_void,
    heap: *mut c_void,
    query_type: u32,
    start_index: u32,
    num_queries: u32,
    dst_buffer: *mut c_void,
    aligned_dst_offset: u64,
) {
    unsafe { rec(this, "ResolveQueryData") };
    crate::hwstate::note(|| format!("ResolveQueryData type={query_type}({})", query_type_name(query_type)));
    if (query_type != 0 && query_type != 1) || num_queries == 0 {
        return;
    }
    let rt = unsafe { rt(this) };
    let byte_len = (num_queries as u64).saturating_mul(8);
    if let Some(dst_host) = indirect_host_address(rt, dst_buffer, aligned_dst_offset, byte_len) {
        crate::pagetrack::record_range(dst_host, byte_len, crate::pagetrack::WriterKind::GpuCopy);
        rt.gpu.note_gpu_writable_range(dst_host, byte_len.max(4096));
        unsafe { cl(this) }.record(RecordedCmd::ResolveQueryData {
            heap: heap as u64,
            query_type,
            start_index,
            num_queries,
            dst_host,
        });
    } else {
        crate::hwstate::note(|| format!("ResolveQueryData unresolved-dst type={query_type}"));
    }
}

/// `HAMLET_DIRECT_MESH=0`: direct `DispatchMesh` calls are counted and dropped, as before
/// m6 p3m12 (A/B check). Default on: guest `DispatchMesh` is forwarded to
/// `vkCmdDrawMeshTasks*`. Not to be confused with `HAMLET_DIRECT_MESH_EXPORT`
/// (`hamlet_spv::direct_mesh_export_enabled`, default on), which changes how a mesh module writes
/// its outputs; that doc lists all four wave/mesh switches.
fn direct_mesh_on() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("HAMLET_DIRECT_MESH").map_or(true, |v| v != "0"))
}

/// 129 — `DispatchMesh(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ)` (public
/// `ID3D12GraphicsCommandList6`): one mesh draw with the bound PSO, on the same path as
/// `ExecuteIndirect(DISPATCH_MESH)`: the PSO must be a compiled NGG program
/// ([`prepare_native_mesh_draw`] compiles and registers it and records the user SGPRs), then the
/// group counts are recorded for `vkCmdDrawMeshTasksEXT`. The presenter drops counts of zero and
/// counts past the device's mesh limits.
unsafe extern "system" fn cl_dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
    unsafe { rec(this, "DispatchMesh") };
    crate::callring::amend_args([x as u64, y as u64, z as u64]);
    let c = unsafe { cl(this) };
    c.draws.fetch_add(1, Ordering::Relaxed);
    static SITE: AtomicU32 = AtomicU32::new(0);
    if crate::device::log_3d() && crate::hwstate::first(&SITE, 16) {
        eprintln!(
            "[hamlet-d3d12x] DispatchMesh first calls: groups={x}x{y}x{z} gfx_pso={:#x} frame={}",
            c.pso.load(Ordering::Relaxed),
            crate::vk_bridge::present_count()
        );
    }
    if !hamlet_vk::mesh_stage_enabled() || !direct_mesh_on() {
        unsafe { rec(this, "DispatchMesh(skipped:off)") };
        return;
    }
    if draw_suppressed_by_sample_mask(unsafe { rt(this) }, c) {
        return;
    }
    match unsafe { prepare_native_mesh_draw(this) } {
        Ok(()) => {
            c.record(RecordedCmd::DrawMeshTasks { x, y, z });
            unsafe { rec(this, "DispatchMesh(recorded)") };
        }
        Err(why) => unsafe { rec(this, why.name(true)) },
    }
}

/// `OMSetStencilRef(ref)`: recorded as dynamic stencil reference (prep H §1.3).
unsafe extern "system" fn cl_om_set_stencil_ref(this: *mut c_void, r: u32) {
    unsafe { rec(this, "OMSetStencilRef") };
    unsafe { cl(this) }.record(RecordedCmd::SetStencilRef(r));
}

/// `OMSetBlendFactor(const FLOAT[4])` (null = all ones, as in D3D12).
unsafe extern "system" fn cl_om_set_blend_factor(this: *mut c_void, p: *const [f32; 4]) {
    unsafe { rec(this, "OMSetBlendFactor") };
    let c = if proxy::plausible_ptr(p) { unsafe { *p } } else { [1.0; 4] };
    unsafe { cl(this) }.record(RecordedCmd::SetBlendFactor(c));
}

unsafe extern "system" fn cl_set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
    unsafe {
        rec(this, "SetPipelineState");
        bind_pso(this, pso as usize);
        tr(this, || trace::Cmd::SetPso(pso as usize));
    }
}

/// `true` for a compute pipeline proxy (native or classic compute desc).
fn is_compute_pso(rt: &D3D12XRuntime, pso: usize) -> bool {
    match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => p.compute.is_some() || p.kind.contains("Compute"),
        _ => false,
    }
}

/// Bind `pso` to the slot of its kind: a compute PSO only changes what `Dispatch` runs, a
/// graphics PSO what draws run (D3D12 keeps the two separately).
unsafe fn bind_pso(this: *mut c_void, pso: usize) {
    let c = unsafe { cl(this) };
    let rt = unsafe { rt(this) };
    if pso != 0 && is_compute_pso(rt, pso) {
        c.compute_pso.store(pso, Ordering::Relaxed);
    } else {
        c.pso.store(pso, Ordering::Relaxed);
        c.record(RecordedCmd::SetPipelineState(pso));
        if let Some(bias) = desc_bias_of(rt, pso) {
            record_desc_bias(c, bias);
        }
    }
}

/// Depth bias of the rasterizer desc graphics PSO `pso` was created or derived with.
fn desc_bias_of(rt: &D3D12XRuntime, pso: usize) -> Option<[f32; 3]> {
    match rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => p.native.as_ref().and_then(|n| n.desc_bias),
        _ => None,
    }
}

/// A PSO with a rasterizer desc sets the depth bias of the draws after it (m6 p3m12). A zero
/// bias is recorded only to end a non-zero one: a pipeline without bias has no dynamic depth
/// bias, so the value would never be read.
fn record_desc_bias(c: &CommandListState, [constant, clamp, slope]: [f32; 3]) {
    let set = depth_bias_is_set(constant, slope);
    if set || c.desc_bias_live.load(Ordering::Relaxed) || hamlet_vk::pipeline::depth_bias_used() {
        c.record(RecordedCmd::SetDepthBias { constant, clamp, slope });
    }
    c.desc_bias_live.store(set, Ordering::Relaxed);
}

/// 47 — `IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW*)` (null unbinds).
unsafe extern "system" fn cl_ia_set_index_buffer(this: *mut c_void, view: *const IndexBufferView) {
    unsafe { rec(this, "IASetIndexBuffer") };
    let v = if proxy::plausible_ptr(view) {
        unsafe { *view }
    } else {
        IndexBufferView { buffer_location: 0, size_in_bytes: 0, format: 0 }
    };
    unsafe { tr(this, || trace::Cmd::IndexBuffer(v.buffer_location, v.size_in_bytes, v.format)) };
    // m6 p3f + Batch 1A P1-4: an index buffer in a GPU-only reservation is kept at its raw
    // reservation VA at record time and resolved through `rt.texsrc.pool_segments` at emit time
    // (`execute_cmd_slice`), after any preceding deferred `CopyPageMappings` have been applied.
    let rt = unsafe { rt(this) };
    if v.buffer_location == 0 || crate::sys::gpu_only_reservation_of(v.buffer_location as usize).is_none() {
        // Aliasing the index buffer's range gets it imported, so the presenter can bind it.
        let _ = rt.gpu.guest_va_range_checked(v.buffer_location, v.size_in_bytes as u64, "ib");
        if v.buffer_location != 0 && v.size_in_bytes > 0 {
            rt.gpu.note_buffer_mirror_range(v.buffer_location, v.size_in_bytes as u64, true);
        }
    }
    unsafe { cl(this) }.record(RecordedCmd::SetIndexBuffer {
        buffer_location: v.buffer_location,
        size_in_bytes: v.size_in_bytes,
        format: v.format,
    });
}

/// 48 — `IASetVertexBuffers(StartSlot, NumViews, const D3D12_VERTEX_BUFFER_VIEW*)` (null views unbind).
unsafe extern "system" fn cl_ia_set_vertex_buffers(this: *mut c_void, start: u32, n: u32, views: *const VertexBufferView) {
    unsafe { rec(this, "IASetVertexBuffers") };
    let n = n.min(MAX_VERTEX_BUFFER_SLOTS.saturating_sub(start));
    let views = if proxy::plausible_ptr(views) {
        unsafe { std::slice::from_raw_parts(views, n as usize) }.to_vec()
    } else {
        vec![VertexBufferView::default(); n as usize]
    };
    unsafe {
        tr(this, || trace::Cmd::VertexBuffers {
            start,
            views: views.iter().map(|v| (v.buffer_location, v.size_in_bytes, v.stride_in_bytes)).collect(),
        })
    };
    let c = unsafe { cl(this) };
    {
        let mut g = c.gfx.lock().unwrap();
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = g.vbs.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
        g.vb_block = 0;
    }
    c.record(RecordedCmd::SetVertexBuffers { start_slot: start, views });
}

/// Whether Enhanced (`Barrier`) and legacy (`ResourceBarrier` / `ResourceBarrierX`) barrier
/// filtering is enabled (`HAMLET_FILTER_BARRIERS=0` disables and restores unconditional `GpuBarrier`).
fn filter_barriers_enabled() -> bool {
    static FILTER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FILTER.get_or_init(|| !std::env::var("HAMLET_FILTER_BARRIERS").is_ok_and(|v| v == "0"))
}

const D3D12_RESOURCE_BARRIER_STRIDE: usize = 32;

/// Classify one desktop legacy `D3D12_RESOURCE_BARRIER` (`ty`: 0=Transition, 1=Aliasing, 2=UAV)
/// using a fail-safe allowlist:
/// - `Transition` with `BEGIN_ONLY` (`flags == 1`) is elided (split-barrier start; synchronization
///   occurs at the matching `END_ONLY` barrier).
/// - `Transition` (`flags` in `NONE | END_ONLY`) where both `state_before` and `state_after` are
///   non-zero and contain ONLY read-only states (`VERTEX_AND_CONSTANT_BUFFER | INDEX_BUFFER |
///   DEPTH_READ | NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE | INDIRECT_ARGUMENT |
///   COPY_SOURCE`, covering `GENERIC_READ = 0xAC3`) is elided (`BarrierKind::None`).
/// - Everything else (including untyped `UAV` which may order pixel-shader UAV writes, `COMMON = 0`,
///   write/target states, `Aliasing`, unknown types or flags) conservatively maps to `BarrierKind::Full`.
pub(crate) fn classify_legacy_barrier_item(ty: u32, flags: u32, state_before: u32, state_after: u32) -> BarrierKind {
    const TYPE_TRANSITION: u32 = 0;
    const FLAG_NONE: u32 = 0;
    const FLAG_BEGIN_ONLY: u32 = 1;
    const FLAG_END_ONLY: u32 = 2;

    const STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
    const STATE_INDEX_BUFFER: u32 = 0x2;
    const STATE_DEPTH_READ: u32 = 0x20;
    const STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    const STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
    const STATE_INDIRECT_ARGUMENT: u32 = 0x200;
    const STATE_COPY_SOURCE: u32 = 0x800;
    const READ_ONLY_STATES: u32 = STATE_VERTEX_AND_CONSTANT_BUFFER
        | STATE_INDEX_BUFFER
        | STATE_DEPTH_READ
        | STATE_NON_PIXEL_SHADER_RESOURCE
        | STATE_PIXEL_SHADER_RESOURCE
        | STATE_INDIRECT_ARGUMENT
        | STATE_COPY_SOURCE;

    match ty {
        TYPE_TRANSITION => {
            if flags == FLAG_BEGIN_ONLY {
                BarrierKind::None
            } else if (flags == FLAG_NONE || flags == FLAG_END_ONLY)
                && state_before != 0
                && state_after != 0
                && ((state_before | state_after) & !READ_ONLY_STATES) == 0
            {
                BarrierKind::None
            } else {
                BarrierKind::Full
            }
        }
        _ => BarrierKind::Full,
    }
}

/// Classify a contiguous raw array of `count` x64 `D3D12_RESOURCE_BARRIER` structs.
pub(crate) fn classify_legacy_barrier_bytes(raw: &[u8], count: usize) -> BarrierKind {
    let stride = D3D12_RESOURCE_BARRIER_STRIDE;
    if count == 0 {
        return BarrierKind::None;
    }
    let Some(need) = count.checked_mul(stride) else {
        return BarrierKind::Full;
    };
    if raw.len() < need {
        return BarrierKind::Full;
    }
    for i in 0..count {
        let o = i * stride;
        let ty = u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let flags = u32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
        let state_before = u32::from_le_bytes(raw[o + 20..o + 24].try_into().unwrap());
        let state_after = u32::from_le_bytes(raw[o + 24..o + 28].try_into().unwrap());
        if classify_legacy_barrier_item(ty, flags, state_before, state_after) != BarrierKind::None {
            return BarrierKind::Full;
        }
    }
    BarrierKind::None
}

fn record_legacy_barriers(c: &CommandListState, n: u32, p: *const c_void) {
    c.barriers.fetch_add(n as u64, Ordering::Relaxed);
    if n == 0 {
        return;
    }
    if !filter_barriers_enabled() || p.is_null() {
        c.record(RecordedCmd::GpuBarrier);
        return;
    }
    let count = n as usize;
    let Some(total_bytes) = count.checked_mul(D3D12_RESOURCE_BARRIER_STRIDE) else {
        c.record(RecordedCmd::GpuBarrier);
        return;
    };
    let Some(raw) = crate::sys::try_read(p as usize, total_bytes) else {
        c.record(RecordedCmd::GpuBarrier);
        return;
    };
    if classify_legacy_barrier_bytes(&raw, count) != BarrierKind::None {
        c.record(RecordedCmd::GpuBarrier);
    }
}

unsafe extern "system" fn cl_resource_barrier(this: *mut c_void, n: u32, p: *const c_void) -> u64 {
    unsafe {
        rec(this, "ResourceBarrier");
        record_legacy_barriers(cl(this), n, p);
    }
    0
}

/// Public DirectX-Headers x64 layout mirrors for `ID3D12GraphicsCommandList7::Barrier`.
#[repr(C)]
struct D3D12BarrierGroupLayout {
    ty: u32,
    num_barriers: u32,
    ptr: u64,
}
#[repr(C)]
struct D3D12GlobalBarrierLayout {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}
#[repr(C)]
struct D3D12TextureBarrierLayout {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    resource: u64,
    subresources: [u32; 6],
    flags: u32,
    _pad: u32,
}
#[repr(C)]
struct D3D12BufferBarrierLayout {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    resource: u64,
    offset: u64,
    size: u64,
}
const _: () = assert!(std::mem::size_of::<D3D12BarrierGroupLayout>() == 16);
const _: () = assert!(std::mem::size_of::<D3D12GlobalBarrierLayout>() == 16);
const _: () = assert!(std::mem::size_of::<D3D12TextureBarrierLayout>() == 64);
const _: () = assert!(std::mem::size_of::<D3D12BufferBarrierLayout>() == 40);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BarrierKind {
    None,
    Compute,
    Full,
}

/// Classify one Enhanced Barrier item (`ty`: 0=global, 1=texture, 2=buffer) using a fail-safe
/// allowlist:
/// - Elide pure no-ops (`sb == 0 && sa == 0`) or non-UAV pixel/RT/DS/copy/resolve texture
///   transitions managed by `targets.rs`.
/// - Narrow pure shader-to-shader barriers (`sb` in `COMPUTE | RAYTRACING | ALL_SHADING`, `sa` in
///   `COMPUTE | RAYTRACING | ALL_SHADING | EXECUTE_INDIRECT`, `ab` in `CBV | UAV | SRV`, `aa` in
///   `CBV | UAV | SRV | INDIRECT_ARGUMENT`) to `BarrierKind::Compute`. In `swapchain.rs`,
///   `non_compute_dirty` is already set by every non-compute command (graphics passes, copies,
///   clears, remaps, HW RT builds, query resolves), so preserving `non_compute_dirty` on
///   `ComputeBarrier` keeps full `ALL_COMMANDS -> COMPUTE` ordering after non-compute work while
///   avoiding full-chip graphics/ROP drains; `ComputeBarrier` also clears `indirect_barrier_valid`
///   so the next indirect dispatch emits `COMPUTE -> DRAW_INDIRECT` and the next indirect draw
///   re-emits `indirect_read_barrier` (`ALL_COMMANDS -> DRAW_INDIRECT`) or a sanitizer batch.
/// - All acquire (`sb == 0`), release (`sa == 0`), `VERTEX_SHADING` (`0x8`), `CLEAR_UAV` (`0x8000`),
///   `EXECUTE_INDIRECT` / `INDIRECT_ARGUMENT` on `before`, PS UAV, split, or unknown/Xbox bits
///   conservatively map to `BarrierKind::Full`.
pub(crate) fn classify_barrier_item(ty: u32, sb: u32, sa: u32, ab: u32, aa: u32) -> BarrierKind {
    const SYNC_PIXEL_SHADING: u32 = 0x10;
    const SYNC_DEPTH_STENCIL: u32 = 0x20;
    const SYNC_RENDER_TARGET: u32 = 0x40;
    const SYNC_COMPUTE: u32 = 0x80;
    const SYNC_RAYTRACING: u32 = 0x100;
    const SYNC_COPY: u32 = 0x200;
    const SYNC_RESOLVE: u32 = 0x400;
    const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
    const SYNC_ALL_SHADING: u32 = 0x1000;
    const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
    const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
    const ACCESS_SHADER_RESOURCE: u32 = 0x80;
    const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;

    const SHADER_ONLY_SYNC_BEFORE: u32 = SYNC_COMPUTE | SYNC_RAYTRACING | SYNC_ALL_SHADING;
    const SHADER_ONLY_SYNC_AFTER: u32 = SHADER_ONLY_SYNC_BEFORE | SYNC_EXECUTE_INDIRECT;
    const SHADER_ONLY_ACCESS_BEFORE: u32 = ACCESS_CONSTANT_BUFFER | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
    const SHADER_ONLY_ACCESS_AFTER: u32 = SHADER_ONLY_ACCESS_BEFORE | ACCESS_INDIRECT_ARGUMENT;
    const TEX_ELIDABLE_SYNC_MASK: u32 =
        SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET | SYNC_COPY | SYNC_RESOLVE;

    if sb == 0 && sa == 0 {
        return BarrierKind::None;
    }
    if ty == 1
        && sa != 0
        && ((sb | sa) & !TEX_ELIDABLE_SYNC_MASK) == 0
        && ((ab | aa) & ACCESS_UNORDERED_ACCESS) == 0
    {
        return BarrierKind::None;
    }
    if sb != 0
        && sa != 0
        && (sb & !SHADER_ONLY_SYNC_BEFORE) == 0
        && (sa & !SHADER_ONLY_SYNC_AFTER) == 0
        && (ab & !SHADER_ONLY_ACCESS_BEFORE) == 0
        && (aa & !SHADER_ONLY_ACCESS_AFTER) == 0
    {
        BarrierKind::Compute
    } else {
        BarrierKind::Full
    }
}

unsafe extern "system" fn cl_barrier(this: *mut c_void, n: u32, p: *const c_void) -> u64 {
    unsafe {
        rec(this, "Barrier");
        let c = cl(this);
        c.barriers.fetch_add(n as u64, Ordering::Relaxed);
        if n > 0 {
            if !filter_barriers_enabled() || p.is_null() {
                c.record(RecordedCmd::GpuBarrier);
                return 0;
            }
            let n_groups = n as usize;
            let group_size = std::mem::size_of::<D3D12BarrierGroupLayout>();
            let Some(gb) = crate::sys::try_read(p as usize, n_groups.saturating_mul(group_size)) else {
                c.record(RecordedCmd::GpuBarrier);
                return 0;
            };
            let mut needs_full = false;
            let mut needs_compute = false;
            for g in 0..n_groups {
                let o = g * group_size;
                let ty = u32::from_le_bytes(gb[o..o + 4].try_into().unwrap());
                let cnt = u32::from_le_bytes(gb[o + 4..o + 8].try_into().unwrap()) as usize;
                let ptr = u64::from_le_bytes(gb[o + 8..o + 16].try_into().unwrap());
                if cnt == 0 {
                    continue;
                }
                let stride = match ty {
                    0 => std::mem::size_of::<D3D12GlobalBarrierLayout>(),
                    1 => std::mem::size_of::<D3D12TextureBarrierLayout>(),
                    2 => std::mem::size_of::<D3D12BufferBarrierLayout>(),
                    _ => {
                        needs_full = true;
                        break;
                    }
                };
                let Some(items) = (ptr != 0).then(|| crate::sys::try_read(ptr as usize, cnt.saturating_mul(stride))).flatten() else {
                    needs_full = true;
                    break;
                };
                for i in 0..cnt {
                    let bo = i * stride;
                    let sb = u32::from_le_bytes(items[bo..bo + 4].try_into().unwrap());
                    let sa = u32::from_le_bytes(items[bo + 4..bo + 8].try_into().unwrap());
                    let ab = u32::from_le_bytes(items[bo + 8..bo + 12].try_into().unwrap());
                    let aa = u32::from_le_bytes(items[bo + 12..bo + 16].try_into().unwrap());
                    match classify_barrier_item(ty, sb, sa, ab, aa) {
                        BarrierKind::None => {}
                        BarrierKind::Compute => needs_compute = true,
                        BarrierKind::Full => {
                            needs_full = true;
                            break;
                        }
                    }
                }
                if needs_full {
                    break;
                }
            }
            if needs_full {
                c.record(RecordedCmd::GpuBarrier);
            } else if needs_compute {
                c.record(RecordedCmd::ComputeBarrier);
            }
        }
    }
    0
}

unsafe extern "system" fn cl_resource_barrier_x(this: *mut c_void, n: u32, _p: *const c_void) -> u64 {
    unsafe {
        rec(this, "ResourceBarrierX");
        let c = cl(this);
        c.barriers.fetch_add(n as u64, Ordering::Relaxed);
        if n > 0 {
            c.record(RecordedCmd::GpuBarrier);
        }
    }
    0
}

unsafe extern "system" fn cl_flush_pipeline_x(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "FlushPipelineX");
        let c = cl(this);
        c.barriers.fetch_add(1, Ordering::Relaxed);
        c.record(RecordedCmd::GpuBarrier);
    }
    0
}

unsafe extern "system" fn cl_sync_top_of_pipe_x(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "SyncTopOfPipeX");
        let c = cl(this);
        c.barriers.fetch_add(1, Ordering::Relaxed);
        c.record(RecordedCmd::GpuBarrier);
    }
    0
}

unsafe extern "system" fn cl_sync_bottom_of_pipe_x(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "SyncBottomOfPipeX");
        let c = cl(this);
        c.barriers.fetch_add(1, Ordering::Relaxed);
        c.record(RecordedCmd::GpuBarrier);
    }
    0
}

unsafe extern "system" fn cl_wait32_x(this: *mut c_void, a1: u64, a2: u64, a3: u64, a4: u64) -> u64 {
    unsafe {
        rec(this, "Wait32BitValueX");
        let c = cl(this);
        let cmd_idx = c.cmds.lock().unwrap().len();
        c.sync_ops.lock().unwrap().push(SyncOp::Wait(WaitOp {
            cmd_idx,
            va: a1,
            op: a2 as u32,
            val: a3 as u32 as u64,
            is_64: false,
        }));
        if wait64_trace_enabled() {
            c.trace_waits.lock().unwrap().push(TraceWait { cmd_idx, bits: 32, a1, a2, a3, a4 });
        }
        c.barriers.fetch_add(1, Ordering::Relaxed);
        c.record(RecordedCmd::GpuBarrier);
    }
    0
}

unsafe extern "system" fn cl_wait64_x(this: *mut c_void, a1: u64, a2: u64, a3: u64, a4: u64) -> u64 {
    unsafe {
        rec(this, "Wait64BitValueX");
        let c = cl(this);
        let cmd_idx = c.cmds.lock().unwrap().len();
        c.sync_ops.lock().unwrap().push(SyncOp::Wait(WaitOp {
            cmd_idx,
            va: a1,
            op: a2 as u32,
            val: a3,
            is_64: true,
        }));
        if wait64_trace_enabled() {
            c.trace_waits.lock().unwrap().push(TraceWait { cmd_idx, bits: 64, a1, a2, a3, a4 });
        }
        c.barriers.fetch_add(1, Ordering::Relaxed);
        c.record(RecordedCmd::GpuBarrier);
    }
    0
}

unsafe extern "system" fn cl_copy_resource_x(this: *mut c_void, dst: *mut c_void, src: *mut c_void, _flags: u32) {
    unsafe {
        rec(this, "CopyResourceX");
        cl_copy_resource(this, dst, src);
    }
}

unsafe extern "system" fn cl_reset_x(
    this: *mut c_void,
    alloc: *mut c_void,
    pso: *mut c_void,
    _flags: u32,
) -> HResult {
    unsafe {
        rec(this, "ResetX");
        cl_reset(this, alloc, pso)
    }
}

/// Slots 87 & 88 (`Deprecated_SetPredicationBufferX` / `Deprecated_AdvancePredicationX`) take zero arguments.
unsafe extern "system" fn cl_deprecated_noarg() {}

unsafe extern "system" fn cl_set_descriptor_heaps(this: *mut c_void, n: u32, pp: *const *mut c_void) {
    unsafe {
        rec(this, "SetDescriptorHeaps");
        tr(this, || {
            let heaps = if proxy::plausible_ptr(pp) { std::slice::from_raw_parts(pp, n.min(8) as usize) } else { &[] };
            trace::Cmd::Heaps(heaps.iter().map(|&h| h as usize).collect())
        });
        let rt = rt(this);
        let heaps = if proxy::plausible_ptr(pp) { std::slice::from_raw_parts(pp, n.min(8) as usize) } else { &[] };
        let mut bases = DescriptorHeapBases::default();
        for &h in heaps {
            if let Some(ProxyState::DescriptorHeap(d)) = rt.proxy_of(h, iface::DESCRIPTOR_HEAP).map(|o| &o.state) {
                // The GPU handle of the heap start is its memory (`GetGPUDescriptorHandleForHeapStart`).
                let guest = rt.gpu.guest_va(d.mem.ptr() as u64) as u32;
                match d.desc.heap_type {
                    DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => bases.resources = guest,
                    DESCRIPTOR_HEAP_TYPE_SAMPLER => bases.samplers = guest,
                    _ => {}
                }
            }
        }
        *cl(this).heaps.lock().unwrap() = bases;
    }
}

/// Parsed parameter layout of root signature proxy `rs`.
fn root_layout_of(rt: &D3D12XRuntime, rs: *mut c_void) -> Option<RootLayout> {
    match rt.proxy_of(rs, iface::DEVICE_CHILD).map(|o| &o.state) {
        Some(ProxyState::RootSignature { layout, .. }) => layout.clone(),
        _ => None,
    }
}

unsafe extern "system" fn cl_set_compute_root_signature(this: *mut c_void, rs: *mut c_void) {
    unsafe {
        rec(this, "SetComputeRootSignature");
        tr(this, || trace::Cmd::RootSig { gfx: false, ptr: rs as usize });
    }
    let layout = root_layout_of(unsafe { rt(this) }, rs);
    let mut c = unsafe { cl(this) }.comp.lock().unwrap();
    *c = ComputeRootState { root_signature: rs as usize, root_layout: layout, ..Default::default() };
}

unsafe extern "system" fn cl_set_graphics_root_signature(this: *mut c_void, rs: *mut c_void) {
    unsafe {
        rec(this, "SetGraphicsRootSignature");
        tr(this, || trace::Cmd::RootSig { gfx: true, ptr: rs as usize });
    }
    let layout = root_layout_of(unsafe { rt(this) }, rs);
    let mut g = unsafe { cl(this) }.gfx.lock().unwrap();
    g.root_signature = rs as usize;
    g.root_layout = layout;
    g.root_data = [0; ROOT_DATA_DWORDS];
}

// Root arguments (slots 35..46). Graphics and compute ones update the list's graphics /
// compute root data (packed into user SGPRs at each draw / dispatch). The draw trace keeps
// every value.

unsafe extern "system" fn cl_set_compute_root_descriptor_table(this: *mut c_void, index: u32, handle: u64) {
    unsafe {
        rec(this, "SetComputeRootDescriptorTable");
        tr(this, || trace::Cmd::RootTable { gfx: false, index, handle });
    }
    let guest = table_guest_va(unsafe { rt(this) }, handle);
    let mut c = unsafe { cl(this) }.comp.lock().unwrap();
    if let Some((at, _)) = c.param_slot(index) {
        c.set_root(at, &[guest as u32]);
    }
}

unsafe fn compute_root_constants(this: *mut c_void, index: u32, values: &[u32], offset: u32) {
    let mut c = unsafe { cl(this) }.comp.lock().unwrap();
    if let Some((at, n)) = c.param_slot(index) {
        let take = if c.root_layout.is_some() { values.len().min((n as usize).saturating_sub(offset as usize)) } else { values.len() };
        c.set_root(at + offset as usize, &values[..take]);
    }
}

/// Guest address of a descriptor table: a table argument is 32 bits wide, so a handle in a
/// virtual region of the guest high window (never seen; tables are CPU-written) cannot be
/// passed and reads the poison window instead of a truncated address.
fn table_guest_va(rt: &D3D12XRuntime, handle: u64) -> u64 {
    let guest = rt.gpu.root_guest_va(handle, "table");
    if guest >> 32 != 0 {
        rt.telemetry.record("ID3D12GraphicsCommandList::SetRootDescriptorTable(high-window-handle)");
        return hamlet_vk::page_table::POISON_GUEST_VA;
    }
    guest
}

/// A table argument is one dword: the low 32 bits of the handle's guest alias (the shader
/// zero-extends it, section 6).
unsafe extern "system" fn cl_set_graphics_root_descriptor_table(this: *mut c_void, index: u32, handle: u64) {
    unsafe {
        rec(this, "SetGraphicsRootDescriptorTable");
        tr(this, || trace::Cmd::RootTable { gfx: true, index, handle });
    }
    let guest = table_guest_va(unsafe { rt(this) }, handle);
    let mut g = unsafe { cl(this) }.gfx.lock().unwrap();
    if let Some((at, _)) = g.param_slot(index) {
        g.set_root(at, &[guest as u32]);
    }
}

unsafe fn graphics_root_constants(this: *mut c_void, index: u32, values: &[u32], offset: u32) {
    let mut g = unsafe { cl(this) }.gfx.lock().unwrap();
    if let Some((at, n)) = g.param_slot(index) {
        // With a layout, constants never spill past their parameter.
        let take = if g.root_layout.is_some() { values.len().min((n as usize).saturating_sub(offset as usize)) } else { values.len() };
        g.set_root(at + offset as usize, &values[..take]);
    }
}

unsafe fn root_constants(this: *mut c_void, gfx: bool, index: u32, n: u32, src: *const u32, offset: u32) {
    let values = if proxy::plausible_ptr(src) { unsafe { std::slice::from_raw_parts(src, n.min(64) as usize) }.to_vec() } else { Vec::new() };
    if gfx {
        unsafe { graphics_root_constants(this, index, &values, offset) };
    } else {
        unsafe { compute_root_constants(this, index, &values, offset) };
    }
    unsafe { tr(this, || trace::Cmd::RootConsts { gfx, index, offset, values }) };
}

unsafe extern "system" fn cl_set_compute_root_32bit_constant(this: *mut c_void, index: u32, value: u32, offset: u32) {
    unsafe {
        rec(this, "SetComputeRoot32BitConstant");
        compute_root_constants(this, index, &[value], offset);
        tr(this, || trace::Cmd::RootConsts { gfx: false, index, offset, values: vec![value] });
    }
}

unsafe extern "system" fn cl_set_graphics_root_32bit_constant(this: *mut c_void, index: u32, value: u32, offset: u32) {
    unsafe {
        rec(this, "SetGraphicsRoot32BitConstant");
        graphics_root_constants(this, index, &[value], offset);
        tr(this, || trace::Cmd::RootConsts { gfx: true, index, offset, values: vec![value] });
    }
}

unsafe extern "system" fn cl_set_compute_root_32bit_constants(this: *mut c_void, index: u32, n: u32, src: *const u32, offset: u32) {
    unsafe {
        rec(this, "SetComputeRoot32BitConstants");
        root_constants(this, false, index, n, src, offset);
    }
}

unsafe extern "system" fn cl_set_graphics_root_32bit_constants(this: *mut c_void, index: u32, n: u32, src: *const u32, offset: u32) {
    unsafe {
        rec(this, "SetGraphicsRoot32BitConstants");
        root_constants(this, true, index, n, src, offset);
    }
}

/// A root CBV/SRV/UAV argument is two dwords: the 64-bit guest alias of `va`.
unsafe fn root_view(this: *mut c_void, gfx: bool, index: u32, va: u64, is_uav: bool) {
    let guest = unsafe { rt(this) }.gpu.root_guest_va_ex(va, "root_view", is_uav);
    let words = [guest as u32, (guest >> 32) as u32];
    if gfx {
        let mut g = unsafe { cl(this) }.gfx.lock().unwrap();
        if let Some((at, _)) = g.param_slot(index) {
            g.set_root(at, &words);
        }
    } else {
        let mut c = unsafe { cl(this) }.comp.lock().unwrap();
        if let Some((at, _)) = c.param_slot(index) {
            c.set_root(at, &words);
        }
    }
}

/// One `Set{Compute,Graphics}Root{ConstantBuffer,ShaderResource,UnorderedAccess}View` slot.
macro_rules! root_view_slot {
    ($name:ident, $method:literal, $gfx:literal, $kind:literal) => {
        unsafe extern "system" fn $name(this: *mut c_void, index: u32, va: u64) {
            unsafe {
                rec(this, $method);
                let is_uav = $kind == "uav";
                root_view(this, $gfx, index, va, is_uav);
                if is_uav && va != 0 {
                    let gpu = &rt(this).gpu;
                    let ext = gpu.bound_extent_from(va);
                    gpu.note_gpu_writable_range(va, ext);
                    cl(this).root_uav_writes.lock().unwrap().insert(va);
                }
                tr(this, || trace::Cmd::RootView { gfx: $gfx, kind: $kind, index, va });
            }
        }
    };
}
root_view_slot!(cl_set_compute_root_cbv, "SetComputeRootConstantBufferView", false, "cbv");
root_view_slot!(cl_set_graphics_root_cbv, "SetGraphicsRootConstantBufferView", true, "cbv");
root_view_slot!(cl_set_compute_root_srv, "SetComputeRootShaderResourceView", false, "srv");
root_view_slot!(cl_set_graphics_root_srv, "SetGraphicsRootShaderResourceView", true, "srv");
root_view_slot!(cl_set_compute_root_uav, "SetComputeRootUnorderedAccessView", false, "uav");
root_view_slot!(cl_set_graphics_root_uav, "SetGraphicsRootUnorderedAccessView", true, "uav");

/// Resolve an RTV / DSV handle to the presenter's image of its resource (the view record
/// `CreateRenderTargetView` / `CreateDepthStencilView` wrote names the resource).
fn resolve_target_view(rt: &D3D12XRuntime, handle: u64, depth: bool) -> Option<RenderTargetDesc> {
    let r = rt.reg.with_valid_descriptor_range(handle as usize, std::mem::size_of::<crate::device::DescriptorRecord>(), || {
        unsafe { (handle as *const crate::device::DescriptorRecord).read_unaligned() }
    })?;
    let want = if depth { crate::device::DESC_TAG_DSV } else { crate::device::DESC_TAG_RTV };
    if r.tag != want || r.resource == 0 {
        return None;
    }
    rt.target_desc(r.resource as *mut c_void, depth).map(|mut d| {
        d.slice = (r.first_slice.min(u16::MAX as u32) as u16).min(d.array_size.max(1) - 1);
        d
    })
}
/// 50 — `OMSetRenderTargets(count, pRTVs, RTsSingleHandleToDescriptorRange, pDSV)`:
/// records the resolved colour and depth images (interior null/unresolvable RTVs keep their
/// slot as `key == 0`; trailing null RTVs are trimmed).
unsafe extern "system" fn cl_om_set_render_targets(
    this: *mut c_void,
    n: u32,
    rtvs: *const u64,
    single: i32,
    dsv: *const u64,
) {
    unsafe { rec(this, "OMSetRenderTargets") };
    let n = n.min(8) as usize;
    let rtv_step = crate::resource::descriptor_increment(DESCRIPTOR_HEAP_TYPE_RTV) as u64;
    let handles: Vec<u64> = match (proxy::plausible_ptr(rtvs), single != 0) {
        (false, _) => Vec::new(),
        (true, true) => (0..n as u64).map(|i| unsafe { *rtvs } + i * rtv_step).collect(),
        (true, false) => unsafe { std::slice::from_raw_parts(rtvs, n) }.to_vec(),
    };
    let dsv_handle = proxy::plausible_ptr(dsv).then(|| unsafe { *dsv });
    unsafe {
        tr(this, || trace::Cmd::RenderTargets { rtvs: handles.clone(), single_range: single != 0, dsv: dsv_handle })
    };
    let rt = unsafe { rt(this) };
    // Preserve interior null/unresolvable RTV slots (`key == 0`) so MRT output indices
    // (`SV_Target0..7`) never shift left; trim trailing null slots so depth-only /
    // attachmentless passes keep `colors.is_empty()`.
    let mut colors: Vec<RenderTargetDesc> =
        handles.iter().map(|&h| resolve_target_view(rt, h, false).unwrap_or_default()).collect();
    while colors.last().is_some_and(|c| c.key == 0) {
        colors.pop();
    }
    let depth = dsv_handle.and_then(|h| resolve_target_view(rt, h, true));
    let c = unsafe { cl(this) };
    {
        let mut g = c.gfx.lock().unwrap();
        g.rtvs = colors.clone();
        g.dsv = depth;
    }
    c.record(RecordedCmd::SetRenderTargets { colors, depth });
}

/// Read up to 64 `D3D12_RECT` (`[left, top, right, bottom]`) structs from `p` (m6 p3m14a Z13).
pub(crate) fn read_clear_rects(n: u32, p: *const c_void) -> Vec<[i32; 4]> {
    if n == 0 || !proxy::plausible_ptr(p) {
        return Vec::new();
    }
    let count = n.min(64) as usize;
    let Some(bytes) = crate::sys::try_read(p as usize, count * 16) else { return Vec::new() };
    bytes
        .chunks_exact(16)
        .map(|c| {
            [
                i32::from_le_bytes(c[0..4].try_into().unwrap()),
                i32::from_le_bytes(c[4..8].try_into().unwrap()),
                i32::from_le_bytes(c[8..12].try_into().unwrap()),
                i32::from_le_bytes(c[12..16].try_into().unwrap()),
            ]
        })
        .collect()
}

unsafe extern "system" fn cl_clear_depth_stencil_view(
    this: *mut c_void,
    dsv: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    n: u32,
    rects_ptr: *const c_void,
) {
    unsafe {
        rec(this, "ClearDepthStencilView");
        tr(this, || trace::Cmd::ClearDsv { dsv, flags, depth, stencil });
    }
    let rects = read_clear_rects(n, rects_ptr);
    if !rects.is_empty() {
        crate::hwstate::note(|| format!("ClearDepthStencilView num_rects={n}"));
    }
    if let Some(target) = resolve_target_view(unsafe { rt(this) }, dsv, true) {
        unsafe { cl(this) }.record(RecordedCmd::ClearDepthStencil { target, flags, depth, stencil, rects });
    }
}

/// Records a clear of the resolved render target, or a swapchain clear (legacy path) when
/// the view cannot be resolved.
unsafe extern "system" fn cl_clear_render_target_view(
    this: *mut c_void,
    rtv: u64,
    color: *const [f32; 4],
    n: u32,
    rects_ptr: *const c_void,
) {
    unsafe { rec(this, "ClearRenderTargetView") };
    // Read raw 32-bit lane bit patterns so non-finite sentinel clears (such as `0xFFFFFFFF`
    // bit-cast into `f32` on `R32_UINT` targets) are preserved verbatim without dropping them.
    let bits = proxy::plausible_ptr(color).then(|| unsafe { *(color as *const [u32; 4]) });
    let rgba = bits.map(|b| b.map(f32::from_bits));
    unsafe { tr(this, || trace::Cmd::ClearRtv { rtv, rgba, rects: n }) };
    let rects = read_clear_rects(n, rects_ptr);
    if !rects.is_empty() {
        crate::hwstate::note(|| format!("ClearRenderTargetView num_rects={n}"));
    }
    if let Some(rgba_bits) = bits {
        match resolve_target_view(unsafe { rt(this) }, rtv, false) {
            Some(target) => unsafe { cl(this) }.record(RecordedCmd::ClearTarget { target, rgba_bits, rects }),
            None => {
                let f = rgba_bits.map(f32::from_bits);
                if f.iter().all(|c| c.is_finite()) {
                    unsafe { cl(this) }.record(RecordedCmd::ClearRenderTarget { rgba: f });
                }
            }
        }
    }
}

/// 71 — `Write32BitValueBottomOfPipeX(DestGpuVa, Value, Flush, Flags)`.
unsafe extern "system" fn cl_write32_bottom_of_pipe_x(this: *mut c_void, dst: u64, value: u32, flush: u32, flags: u32) {
    unsafe {
        rec(this, "Write32BitValueBottomOfPipeX");
        let c = cl(this);
        let cmd_idx = c.cmds.lock().unwrap().len();
        let write = PipeWrite { dst, value: value as u64, bytes: 4 };
        c.sync_ops.lock().unwrap().push(SyncOp::Write { cmd_idx, write, is_timestamp: flags & 1 != 0 });
        if wait64_trace_enabled() {
            c.trace_writes.lock().unwrap().push(TracePipeWrite { cmd_idx, dst, value: value as u64, bytes: 4, flush, flags });
        }
        c.writes.lock().unwrap().push(write);
    }
}

/// 72 — `Write64BitValueBottomOfPipeX(DestGpuVa, Value, Flush, Flags)`.
unsafe extern "system" fn cl_write64_bottom_of_pipe_x(this: *mut c_void, dst: u64, value: u64, flush: u32, flags: u32) {
    unsafe {
        rec(this, "Write64BitValueBottomOfPipeX");
        let c = cl(this);
        let cmd_idx = c.cmds.lock().unwrap().len();
        let write = PipeWrite { dst, value, bytes: 8 };
        c.sync_ops.lock().unwrap().push(SyncOp::Write { cmd_idx, write, is_timestamp: flags & 1 != 0 });
        if wait64_trace_enabled() {
            c.trace_writes.lock().unwrap().push(TracePipeWrite { cmd_idx, dst, value, bytes: 8, flush, flags });
        }
        c.writes.lock().unwrap().push(write);
    }
}
/// How one command signature is executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndirectLowering {
    /// `DRAW` (16-byte commands) / `DRAW_INDEXED` (20-byte) → `vkCmdDraw[Indexed]Indirect`.
    Draw { indexed: bool },
    /// `DISPATCH` / `X_DISPATCH_L2` / `X_DISPATCHX` (12-byte group counts first) →
    /// `vkCmdDispatchIndirect`.
    Dispatch,
    /// `DISPATCH_MESH` (Phase 3A-3: `VK_EXT_mesh_shader`): logged and skipped.
    Mesh,
    /// Anything else (root-argument changes, PSO switches ...): skipped.
    Unsupported,
}

/// Lowering of a signature with `(type, param0)` argument descriptors (`param0` = `ByteSize`
/// for `X_PADDING = 100`), returning `(lowering, leading_padding_bytes)`. Any `X_PADDING` before
/// the draw/dispatch/mesh argument shifts the starting byte offset; non-4-byte-aligned leading
/// padding is rejected as `Unsupported`.
pub fn indirect_lowering_with_offset(args: &[(u32, u32)]) -> (IndirectLowering, u32) {
    let mut lead_pad = 0u32;
    let mut seen_real = false;
    let mut real = Vec::with_capacity(args.len());
    for &(t, p0) in args {
        if t == 100 {
            if !seen_real {
                let Some(next) = lead_pad.checked_add(p0) else {
                    return (IndirectLowering::Unsupported, 0);
                };
                lead_pad = next;
            }
        } else {
            seen_real = true;
            real.push(t);
        }
    }
    if lead_pad % 4 != 0 {
        return (IndirectLowering::Unsupported, 0);
    }
    let lowering = match real.as_slice() {
        [0] => IndirectLowering::Draw { indexed: false },
        [1] => IndirectLowering::Draw { indexed: true },
        [2] | [104] | [105] => IndirectLowering::Dispatch,
        [10] | [107] => IndirectLowering::Mesh,
        _ => IndirectLowering::Unsupported,
    };
    (lowering, if lowering == IndirectLowering::Unsupported { 0 } else { lead_pad })
}

/// Lowering of a signature with these argument types (`X_PADDING` entries are ignored).
pub fn indirect_lowering(types: &[u32]) -> IndirectLowering {
    let pairs: Vec<(u32, u32)> = types.iter().copied().map(|t| (t, 0)).collect();
    indirect_lowering_with_offset(&pairs).0
}

/// 61 — `ExecuteIndirect(sig, MaxCommandCount, pArgumentBuffer, ArgumentBufferOffset,
/// pCountBuffer, CountBufferOffset)`. Signatures with a single `DRAW`, `DRAW_INDEXED`,
/// `DISPATCH` or `X_DISPATCH_L2` argument are recorded for the presenter, which reads the
/// arguments on the GPU from the title's (imported) buffer ([`IndirectLowering`]); the bound
/// PSO and root arguments are packed into user SGPRs as for a direct draw / dispatch.
/// `DISPATCH_MESH` and other signatures are counted and skipped. With `HAMLET_3D_LOG=1` the
/// first 32 calls per signature are logged ([`log_execute_indirect`]).
unsafe extern "system" fn cl_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max_commands: u32,
    args: *mut c_void,
    args_offset: u64,
    count: *mut c_void,
    count_offset: u64,
) {
    unsafe { rec(this, "ExecuteIndirect") };
    if crate::device::log_3d() {
        unsafe { log_execute_indirect(this, sig, max_commands, args, args_offset, count, count_offset) };
    }
    unsafe { record_execute_indirect(this, sig, max_commands, args, args_offset, count, count_offset) };
}

/// `HAMLET_EXECUTE_INDIRECT`: which lowerings run, for A/B runs. Unset = all; `0` = none (the
/// pre-3A-2 behaviour); otherwise a comma list of `draw`, `dispatch`.
fn execute_indirect_kinds() -> (bool, bool) {
    static K: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *K.get_or_init(|| match std::env::var("HAMLET_EXECUTE_INDIRECT") {
        Err(_) => (true, true),
        Ok(v) => {
            let has = |k: &str| v.split(',').any(|x| x.trim().eq_ignore_ascii_case(k));
            (has("draw"), has("dispatch"))
        }
    })
}

/// `HAMLET_EXECUTE_INDIRECT` also gates `DISPATCH_MESH`: unset = on; a list must name `mesh`.
fn execute_indirect_mesh_on() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| match std::env::var("HAMLET_EXECUTE_INDIRECT") {
        Err(_) => true,
        Ok(v) => v.split(',').any(|x| x.trim().eq_ignore_ascii_case("mesh")),
    })
}

/// Host address of `offset` in buffer resource `r` (its backing), made GPU-visible (aliasing the
/// range imports it).
fn indirect_host_address(rt: &D3D12XRuntime, r: *mut c_void, offset: u64, bytes: u64) -> Option<u64> {
    let st = rt.resource_state(r)?;
    let (ptr, len) = st.backing.cpu()?;
    // The resource's own size, not its (rounded-up) backing, bounds the arguments.
    let d = st.desc.base();
    let own = if d.dimension == 1 { d.width } else { st.size };
    let limit = if own != 0 { (len as u64).min(own) } else { len as u64 };
    if offset.checked_add(bytes)? > limit {
        return None;
    }
    let host = ptr as u64 + offset;
    rt.gpu.guest_va(host);
    Some(host)
}

/// Log each distinct `ExecuteIndirect` command signature shape once (at `CreateCommandSignature`),
/// explicitly flagging whether `X_PADDING` (`100`) appears in the signature or precedes a
/// draw/dispatch/mesh arg.
pub(crate) fn log_distinct_indirect_sig(stride: u32, args: &[(u32, u32)]) {
    static SHAPES: std::sync::OnceLock<Mutex<std::collections::HashSet<(u32, Vec<u32>)>>> = std::sync::OnceLock::new();
    let types: Vec<u32> = args.iter().map(|&(t, _)| t).collect();
    let mut g = SHAPES.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
    if !g.insert((stride, types.clone())) {
        return;
    }
    let idx = g.len();
    let (lowering, lead_pad) = indirect_lowering_with_offset(args);
    let names: Vec<&str> = types.iter().map(|&t| crate::device::indirect_arg_name(t)).collect();
    let has_x_padding = types.contains(&100);
    let leading_x_padding = types.iter().position(|&t| t == 100).is_some_and(|pad_idx| {
        types[pad_idx + 1..].iter().any(|&t| matches!(t, 0 | 1 | 2 | 10 | 104 | 105 | 107))
    });
    eprintln!(
        "[hamlet-d3d12x] execute-indirect-sig #{idx}: stride={stride} types={types:?} names={names:?} lowering={lowering:?} lead_pad={lead_pad} has_x_padding={has_x_padding} leading_x_padding={leading_x_padding}"
    );
}

unsafe fn record_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max_commands: u32,
    args: *mut c_void,
    args_offset: u64,
    count: *mut c_void,
    count_offset: u64,
) {
    let rt = unsafe { rt(this) };
    let c = unsafe { cl(this) };
    let Some(sig_desc) = crate::device::COMMAND_SIGNATURES.lock().unwrap_or_else(|p| p.into_inner()).get(&(sig as usize)).cloned() else {
        unsafe { rec(this, "ExecuteIndirect(skipped:unknown-signature)") };
        return;
    };
    let stride = sig_desc.stride;
    let (lowering, lead_pad) = indirect_lowering_with_offset(&sig_desc.args);
    let (draws_on, dispatches_on) = execute_indirect_kinds();
    let mesh_on = execute_indirect_mesh_on();
    let off = match lowering {
        IndirectLowering::Draw { .. } => !draws_on,
        IndirectLowering::Dispatch => !dispatches_on,
        _ => false,
    };
    if off {
        unsafe { rec(this, "ExecuteIndirect(skipped:switched-off)") };
        return;
    }
    let max = max_commands.clamp(1, 65_535);
    let Some(padded_args_offset) = args_offset.checked_add(lead_pad as u64) else {
        unsafe { rec(this, "ExecuteIndirect(skipped:args-offset-overflow)") };
        return;
    };
    let arg_bytes = |cmd: u64| stride as u64 * (max - 1) as u64 + cmd;
    match lowering {
        IndirectLowering::Draw { indexed } => {
            c.draws.fetch_add(1, Ordering::Relaxed);
            if draw_suppressed_by_sample_mask(rt, c) {
                return;
            }
            let cmd_bytes = if indexed { 20u32 } else { 16u32 };
            if stride != 0 && lead_pad.saturating_add(cmd_bytes) > stride {
                unsafe { rec(this, "ExecuteIndirect(skipped:unsupported-signature)") };
                return;
            }
            let Some(host) = indirect_host_address(rt, args, padded_args_offset, arg_bytes(cmd_bytes as u64)) else {
                unsafe { rec(this, "ExecuteIndirect(skipped:args-not-cpu-visible)") };
                return;
            };
            let count_args = if count.is_null() { Some(0) } else { indirect_host_address(rt, count, count_offset, 4) };
            let Some(count_args) = count_args else {
                unsafe { rec(this, "ExecuteIndirect(skipped:count-not-cpu-visible)") };
                return;
            };
            // Base vertex 0 in s2: the command's firstVertex / vertexOffset arrive via VertexIndex.
            let draw_kind = if indexed { "draw-indexed-indirect" } else { "draw-indirect" };
            if !unsafe { prepare_native_draw(this, 0, draw_kind, 0, max) } {
                unsafe { rec(this, "ExecuteIndirect(skipped:no-native-pso)") };
                return;
            }
            rt.gpu.note_buffer_mirror_range(host, arg_bytes(if indexed { 20 } else { 16 }), true);
            if count_args != 0 {
                rt.gpu.note_buffer_mirror_range(count_args, 4, true);
            }
            c.record(RecordedCmd::DrawIndirect { args: host, max_count: max, stride, indexed, count_args });
            unsafe { rec(this, if indexed { "ExecuteIndirect(DRAW_INDEXED)" } else { "ExecuteIndirect(DRAW)" }) };
        }
        IndirectLowering::Dispatch => {
            c.dispatches.fetch_add(1, Ordering::Relaxed);
            if !count.is_null() {
                // Vulkan has no dispatch-indirect count; not used by the measured signatures.
                unsafe { rec(this, "ExecuteIndirect(skipped:dispatch-count-buffer)") };
                return;
            }
            if stride != 0 && lead_pad.saturating_add(12) > stride {
                unsafe { rec(this, "ExecuteIndirect(skipped:unsupported-signature)") };
                return;
            }
            let Some(host) = indirect_host_address(rt, args, padded_args_offset, arg_bytes(12)) else {
                unsafe { rec(this, "ExecuteIndirect(skipped:args-not-cpu-visible)") };
                return;
            };
            let pso = match c.compute_pso.load(Ordering::Relaxed) {
                0 => c.pso.load(Ordering::Relaxed),
                p => p,
            };
            dump_compute_pso_once(rt, pso);
            match prepare_native_dispatch(rt, c, pso) {
                Ok(sgprs) => {
                    let syncs = depth_storage_uses(rt, c);
                    for &k in &syncs {
                        c.record(RecordedCmd::SyncDepthStorage { depth: k, to_storage: true });
                    }
                    c.record(RecordedCmd::SetComputePipelineState(pso));
                    c.record(RecordedCmd::SetComputeUserSgprs { sgprs, page_table_bda: 0, shader_id: 0 });
                    rt.gpu.note_buffer_mirror_range(host, arg_bytes(12), true);
                    c.record(RecordedCmd::DispatchIndirect { args: host, max_count: max, stride });
                    for &k in &syncs {
                        c.record(RecordedCmd::SyncDepthStorage { depth: k, to_storage: false });
                    }
                    let name = if sig_desc.args.iter().any(|&(t, _)| t == 105) { "ExecuteIndirect(X_DISPATCH_L2)" } else { "ExecuteIndirect(DISPATCH)" };
                    unsafe { rec(this, name) };
                }
                Err(why) => unsafe { rec(this, why) },
            }
        }
        IndirectLowering::Mesh => {
            c.draws.fetch_add(1, Ordering::Relaxed);
            if !hamlet_vk::mesh_stage_enabled() || !mesh_on {
                unsafe { rec(this, "ExecuteIndirect(skipped:DISPATCH_MESH-off)") };
                return;
            }
            if draw_suppressed_by_sample_mask(rt, c) {
                return;
            }
            if stride != 0 && lead_pad.saturating_add(12) > stride {
                unsafe { rec(this, "ExecuteIndirect(skipped:unsupported-signature)") };
                return;
            }
            // The 12-byte group counts lead the command (`D3D12_DISPATCH_MESH_ARGUMENTS`).
            let Some(host) = indirect_host_address(rt, args, padded_args_offset, arg_bytes(12)) else {
                unsafe { rec(this, "ExecuteIndirect(skipped:args-not-cpu-visible)") };
                return;
            };
            let count_args = if count.is_null() { Some(0) } else { indirect_host_address(rt, count, count_offset, 4) };
            let Some(count_args) = count_args else {
                unsafe { rec(this, "ExecuteIndirect(skipped:count-not-cpu-visible)") };
                return;
            };
            match unsafe { prepare_native_mesh_draw(this) } {
                Ok(()) => {
                    c.record(RecordedCmd::DrawMeshTasksIndirect { args: host, max_count: max, stride, count_args });
                    unsafe { rec(this, "ExecuteIndirect(DISPATCH_MESH)") };
                }
                Err(why) => unsafe { rec(this, why.name(false)) },
            }
        }
        IndirectLowering::Unsupported => unsafe { rec(this, "ExecuteIndirect(skipped:unsupported-signature)") },
    }
}

/// `HAMLET_3D_LOG=1`: the first 32 `ExecuteIndirect` calls per command signature, with the
/// signature's argument types, the first command's argument bytes as the CPU sees them at
/// record time (GPU-written arguments may not be there yet), the bound graphics / compute PSO
/// with its captured stages, and the first 16 root dwords of the matching root (graphics for
/// draws and mesh dispatches, compute for dispatches). Phase 3A input (`m6_ngg_geometry_spec.md`
/// section 7).
unsafe fn log_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max_commands: u32,
    args: *mut c_void,
    args_offset: u64,
    count: *mut c_void,
    count_offset: u64,
) {
    static PER_SIG: std::sync::OnceLock<Mutex<std::collections::HashMap<usize, u32>>> = std::sync::OnceLock::new();
    let n = {
        let mut m = PER_SIG.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
        let e = m.entry(sig as usize).or_insert(0);
        *e += 1;
        *e
    };
    if n > 32 {
        return;
    }
    let rt = unsafe { rt(this) };
    let c = unsafe { cl(this) };
    let (stride, types) = crate::device::COMMAND_SIGNATURES
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(sig as usize))
        .map(|d| (d.stride, d.args.iter().map(|&(t, _)| t).collect()))
        .unwrap_or((0, Vec::new()));
    let names: Vec<&str> = types.iter().map(|&t| crate::device::indirect_arg_name(t)).collect();
    let read_res = |r: *mut c_void, off: u64, len: usize| -> Option<Vec<u8>> {
        let st = rt.resource_state(r)?;
        let (ptr, blen) = st.backing.cpu()?;
        if off as usize + len > blen {
            return None;
        }
        crate::sys::try_read(ptr as usize + off as usize, len)
    };
    let arg_dwords = read_res(args, args_offset, stride.max(4) as usize)
        .map(|b| b.chunks_exact(4).map(|d| format!("{:#x}", u32::from_le_bytes(d.try_into().unwrap()))).collect::<Vec<_>>().join(","))
        .unwrap_or_else(|| "?".into());
    let count_val = if count.is_null() {
        "none".to_string()
    } else {
        read_res(count, count_offset, 4).map(|b| format!("{}", u32::from_le_bytes(b[..4].try_into().unwrap()))).unwrap_or_else(|| "?".into())
    };
    let pso_text = |pso: usize| -> String {
        if pso == 0 {
            return "0".into();
        }
        let Some(o) = rt.proxy_of(pso as *const c_void, iface::PIPELINE_STATE) else { return format!("{pso:#x}(?)") };
        let ProxyState::Pso(p) = &o.state else { return format!("{pso:#x}(?)") };
        let stages: Vec<String> = p.stages.iter().map(|(s, h)| format!("{s:?}:{h:016x}")).collect();
        format!("{pso:#x} kind={} native={} stages=[{}]", p.kind, p.native.is_some(), stages.join(" "))
    };
    let compute = types.iter().any(|&t| matches!(t, 2 | 104 | 105 | 109));
    let (root, layout): (Vec<String>, String) = if compute {
        let r = c.comp.lock().unwrap();
        (r.root_data[..16].iter().map(|v| format!("{v:#x}")).collect(), format!("{:?}", r.root_layout))
    } else {
        let g = c.gfx.lock().unwrap();
        (g.root_data[..16].iter().map(|v| format!("{v:#x}")).collect(), format!("{:?}", g.root_layout))
    };
    let flags = rt.resource_state(args).map(|s| format!("{:#x}", s.desc.flags)).unwrap_or_else(|| "?".into());
    let mesh = types.contains(&10) || types.contains(&107);
    let args_guest = rt.resource_state(args).map(|s| rt.gpu.guest_va(s.gpu_va.wrapping_add(args_offset))).unwrap_or(0);
    if compute {
        note_recent_compute(rt, c, c.compute_pso.load(Ordering::Relaxed), format!("EI[{}] args={args_guest:#x}", names.join(" ")));
    }
    if mesh {
        let gpso = c.pso.load(Ordering::Relaxed);
        dump_pso_packet_once(rt, gpso, "ngg", 12);
        let heaps = *c.heaps.lock().unwrap();
        let g = c.gfx.lock().unwrap();
        let mut s = pack_user_sgprs(0, 0, &g.root_data);
        place_heap_bases(&mut s, g.root_layout.as_ref(), heaps);
        let recent: Vec<String> = c.recent_compute.lock().unwrap().iter().cloned().collect();
        eprintln!(
            "[hamlet-d3d12x] execute-indirect-mesh #{n} gfx_pso={gpso:#x} args_guest={args_guest:#x} rs=0x{:x} root_layout={:?} heaps={heaps:?} user_sgprs(s8..s15)={:x?} recent_compute=[{}]",
            g.root_signature,
            g.root_layout,
            &s[8..16],
            recent.join(" | ")
        );
    }
    eprintln!(
        "[hamlet-d3d12x] execute-indirect #{n} sig=0x{:x} [{}] stride={stride} max={max_commands} args=0x{:x}+{args_offset:#x} (flags {flags}) arg0=[{arg_dwords}] count={count_val} gfx_pso={} compute_pso={} topology={} {}_root=[{}] root_layout={layout} frame={}",
        sig as usize,
        names.join(" "),
        args as usize,
        pso_text(c.pso.load(Ordering::Relaxed)),
        pso_text(c.compute_pso.load(Ordering::Relaxed)),
        c.topology.load(Ordering::Relaxed),
        if compute { "compute" } else { "gfx" },
        root.join(","),
        crate::vk_bridge::present_count()
    );
}

pub static COMMAND_LIST_VTBL: RawVtbl<152> = {
    let mut t = fallback_slots!(cmdlist_unimpl_slot, 152);
    proxy::fill_device_child(&mut t);
    // Verified Xbox Series X|S D3D12GraphicsCommandList8_Function_Table (slots 0..149).
    set_named!(t, cmdlist_named_slot;
        16 18 19 23 24 27 28 29 30 31
        47 48 49
        53 54 55 56 57 58 59 60
        62 63 64 65 66 67 68 69 70 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106
        107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129
        130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149);
    t[8] = cl_get_type as *const ();
    t[9] = cl_close as *const ();
    t[10] = cl_reset as *const ();
    t[11] = cl_clear_state as *const ();
    t[12] = cl_draw_instanced as *const ();
    t[13] = cl_draw_indexed_instanced as *const ();
    t[14] = cl_dispatch as *const ();
    t[15] = cl_copy_buffer_region as *const ();
    t[16] = cl_copy_texture_region as *const ();
    t[17] = cl_copy_resource as *const ();
    t[20] = cl_ia_set_primitive_topology as *const ();
    t[21] = cl_rs_set_viewports as *const ();
    t[22] = cl_rs_set_scissor_rects as *const ();
    t[23] = cl_om_set_blend_factor as *const ();
    t[24] = cl_om_set_stencil_ref as *const ();
    t[25] = cl_set_pipeline_state as *const ();
    t[26] = cl_resource_barrier as *const ();
    t[28] = cl_begin_query as *const ();
    t[29] = cl_end_query as *const ();
    t[30] = cl_resolve_query_data as *const ();
    t[32] = cl_set_descriptor_heaps as *const ();
    t[33] = cl_set_compute_root_signature as *const ();
    t[34] = cl_set_graphics_root_signature as *const ();
    t[35] = cl_set_compute_root_descriptor_table as *const ();
    t[36] = cl_set_graphics_root_descriptor_table as *const ();
    t[37] = cl_set_compute_root_32bit_constant as *const ();
    t[38] = cl_set_graphics_root_32bit_constant as *const ();
    t[39] = cl_set_compute_root_32bit_constants as *const ();
    t[40] = cl_set_graphics_root_32bit_constants as *const ();
    t[41] = cl_set_compute_root_cbv as *const ();
    t[42] = cl_set_graphics_root_cbv as *const ();
    t[43] = cl_set_compute_root_srv as *const ();
    t[44] = cl_set_graphics_root_srv as *const ();
    t[45] = cl_set_compute_root_uav as *const ();
    t[46] = cl_set_graphics_root_uav as *const ();
    t[47] = cl_ia_set_index_buffer as *const ();
    t[61] = cl_execute_indirect as *const ();
    t[48] = cl_ia_set_vertex_buffers as *const ();
    t[50] = cl_om_set_render_targets as *const ();
    t[51] = cl_clear_depth_stencil_view as *const ();
    t[52] = cl_clear_render_target_view as *const ();
    t[69] = cl_flush_pipeline_x as *const ();
    t[70] = cl_om_set_depth_bounds_x as *const ();
    t[109] = cl_om_set_depth_bounds as *const ();
    t[129] = cl_dispatch_mesh as *const ();
    t[131] = cl_sync_top_of_pipe_x as *const ();
    t[132] = cl_sync_bottom_of_pipe_x as *const ();
    t[71] = cl_write32_bottom_of_pipe_x as *const ();
    t[72] = cl_write64_bottom_of_pipe_x as *const ();
    t[73] = cl_wait32_x as *const ();
    t[74] = cl_wait64_x as *const ();
    t[75] = cl_set_ps_depth_force_z_order_x as *const ();
    t[85] = cl_copy_texture_region_x as *const ();
    t[96] = cl_rs_set_depth_bias_x as *const ();
    t[86] = cl_copy_resource_x as *const ();
    t[87] = cl_deprecated_noarg as *const ();
    t[88] = cl_deprecated_noarg as *const ();
    t[139] = cl_reset_x as *const ();
    t[140] = cl_resource_barrier_x as *const ();
    t[142] = cl_om_set_sample_mask_x as *const ();
    t[146] = cl_barrier as *const ();
    RawVtbl(t)
};

#[cfg(test)]
mod wait64_sched_tests {
    use super::*;
    use std::ptr::null_mut;
    use std::sync::Arc;

    unsafe fn vfn<F: Copy>(obj: *mut c_void, slot: usize) -> F {
        let vtbl = unsafe { *(obj as *const *const *const ()) };
        let f = unsafe { *vtbl.add(slot) };
        unsafe { std::mem::transmute_copy(&f) }
    }

    unsafe fn make_env() -> (Arc<D3D12XRuntime>, *mut c_void, *mut c_void, *mut c_void) {
        let rt = Arc::new(D3D12XRuntime::new(false, None).unwrap());
        let dev = rt.create_device_com();
        let mut q_a: *mut c_void = null_mut();
        let mut q_b: *mut c_void = null_mut();
        let desc_comp = CommandQueueDesc { list_type: 2, priority: 0, flags: 0, node_mask: 0 };
        let desc_gfx = CommandQueueDesc { list_type: 0, priority: 0, flags: 0, node_mask: 0 };
        let mk_q: unsafe extern "system" fn(*mut c_void, *const CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult =
            unsafe { vfn(dev, 8) };
        assert_eq!(unsafe { mk_q(dev, &desc_comp, &Guid::default(), &mut q_a) }, S_OK);
        assert_eq!(unsafe { mk_q(dev, &desc_gfx, &Guid::default(), &mut q_b) }, S_OK);
        (rt, dev, q_a, q_b)
    }

    unsafe fn make_list(dev: *mut c_void, list_type: u32) -> *mut c_void {
        let mut alloc: *mut c_void = null_mut();
        let mk_a: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult =
            unsafe { vfn(dev, 9) };
        assert_eq!(unsafe { mk_a(dev, list_type, &Guid::default(), &mut alloc) }, S_OK);
        let mut list: *mut c_void = null_mut();
        let mk_l: unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            unsafe { vfn(dev, 12) };
        assert_eq!(unsafe { mk_l(dev, 0, list_type, alloc, null_mut(), &Guid::default(), &mut list) }, S_OK);
        list
    }

    unsafe fn make_fence(dev: *mut c_void, init: u64) -> *mut c_void {
        let mut f: *mut c_void = null_mut();
        let mk_f: unsafe extern "system" fn(*mut c_void, u64, u32, *const Guid, *mut *mut c_void) -> HResult =
            unsafe { vfn(dev, 36) };
        assert_eq!(unsafe { mk_f(dev, init, 0, &Guid::default(), &mut f) }, S_OK);
        f
    }

    unsafe fn rec_wait64(list: *mut c_void, va: u64, op: u32, val: u64) {
        let f: unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64) -> u64 = unsafe { vfn(list, 74) };
        unsafe { f(list, va, op as u64, val, 0) };
    }

    unsafe fn rec_write64(list: *mut c_void, va: u64, val: u64) {
        let f: unsafe extern "system" fn(*mut c_void, u64, u64, u32, u32) = unsafe { vfn(list, 72) };
        unsafe { f(list, va, val, 0x800, 0) };
    }

    unsafe fn rec_tag(list: *mut c_void, tag: u32) {
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32) = unsafe { vfn(list, 14) };
        unsafe { f(list, tag, 1, 1) };
    }

    unsafe fn exec_list(q: *mut c_void, list: *mut c_void) {
        let lists = [list];
        let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) = unsafe { vfn(q, 10) };
        unsafe { f(q, 1, lists.as_ptr()) };
    }

    unsafe fn q_signal(q: *mut c_void, fence: *mut c_void, val: u64) {
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HResult = unsafe { vfn(q, 16) };
        assert_eq!(unsafe { f(q, fence, val) }, S_OK);
    }

    unsafe fn q_present(q: *mut c_void) {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *const c_void) -> HResult = unsafe { vfn(q, 32) };
        let _ = unsafe { f(q, 0, null_mut(), null_mut()) };
    }

    fn dispatch_tags(cmds: &[RecordedCmd]) -> Vec<u32> {
        cmds.iter()
            .filter_map(|c| match *c {
                RecordedCmd::Dispatch { x, .. } => Some(x),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn cross_queue_ping_pong_executes_in_exact_causal_order() {
        unsafe {
            let (rt, dev, q_comp, q_gfx) = make_env();
            let mut sem = [1u64; 4]; // va1..va4 initialized to frame 1
            let va1 = &mut sem[0] as *mut u64 as u64;
            let va2 = &mut sem[1] as *mut u64 as u64;
            let va3 = &mut sem[2] as *mut u64 as u64;
            let va4 = &mut sem[3] as *mut u64 as u64;

            // Queue A (Compute) submitted FIRST:
            // [WAIT(va1>=2), cmd_c1(101), WRITE(va2=2), WAIT(va3>=2), cmd_c2(102), WRITE(va4=2)]
            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, va1, 7, 2);
            rec_tag(l_comp, 101);
            rec_write64(l_comp, va2, 2);
            rec_wait64(l_comp, va3, 7, 2);
            rec_tag(l_comp, 102);
            rec_write64(l_comp, va4, 2);

            // Queue B (Graphics) submitted SECOND:
            // [cmd_g1(201), WRITE(va1=2), cmd_g2(202), WRITE(va3=2), WAIT(va2>=2), cmd_g3(203), WAIT(va4>=2), cmd_g4(204)]
            let l_gfx = make_list(dev, 0);
            rec_tag(l_gfx, 201);
            rec_write64(l_gfx, va1, 2);
            rec_tag(l_gfx, 202);
            rec_write64(l_gfx, va3, 2);
            rec_wait64(l_gfx, va2, 7, 2);
            rec_tag(l_gfx, 203);
            rec_wait64(l_gfx, va4, 7, 2);
            rec_tag(l_gfx, 204);

            // Submit Compute BEFORE Graphics (exact #136 trace order):
            exec_list(q_comp, l_comp);
            assert!(rt.take_recorded_cmds().is_empty(), "blocked compute list must not emit before va1>=2");

            exec_list(q_gfx, l_gfx);
            let emitted = rt.take_recorded_cmds();
            assert_eq!(
                dispatch_tags(&emitted),
                vec![201, 101, 202, 102, 203, 204],
                "expected exact [cmd_g1, cmd_c1, cmd_g2, cmd_c2, cmd_g3, cmd_g4] order"
            );
            let st = rt.presentation.wait64_sched.lock().unwrap().stats();
            assert_eq!(st[0], 2, "2 compute segments deferred");
            assert_eq!(st[1], 2, "both deferred segments satisfied");
            assert_eq!(st[2], 0, "zero forced drains");
            assert_eq!(st[3], 6, "6 total segments");
        }
    }

    #[test]
    fn same_cmd_idx_write_before_wait_does_not_deadlock() {
        // Exact `seq=12` / `seq=18` pattern from wait64_trace.txt:
        // Queue A: [WAIT(fe00>=2), WRITE(fe08=2), WAIT(fef8>=2), cmd_c(301), WRITE(ff00=2)]
        // Queue B: [cmd_g1(401), WRITE(fe00=2), WAIT(fe08>=2), cmd_g2(402), WRITE(fef8=2), WAIT(ff00>=2), cmd_g3(403)]
        unsafe {
            let (rt, dev, q_comp, q_gfx) = make_env();
            let mut sem = [1u64; 4];
            let fe00 = &mut sem[0] as *mut u64 as u64;
            let fe08 = &mut sem[1] as *mut u64 as u64;
            let fef8 = &mut sem[2] as *mut u64 as u64;
            let ff00 = &mut sem[3] as *mut u64 as u64;

            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, fe00, 7, 2);
            rec_write64(l_comp, fe08, 2);
            rec_wait64(l_comp, fef8, 7, 2);
            rec_tag(l_comp, 301);
            rec_write64(l_comp, ff00, 2);

            let l_gfx = make_list(dev, 0);
            rec_tag(l_gfx, 401);
            rec_write64(l_gfx, fe00, 2);
            rec_wait64(l_gfx, fe08, 7, 2);
            rec_tag(l_gfx, 402);
            rec_write64(l_gfx, fef8, 2);
            rec_wait64(l_gfx, ff00, 7, 2);
            rec_tag(l_gfx, 403);

            exec_list(q_comp, l_comp);
            exec_list(q_gfx, l_gfx);

            let emitted = rt.take_recorded_cmds();
            assert_eq!(dispatch_tags(&emitted), vec![401, 402, 301, 403]);
            let st = rt.presentation.wait64_sched.lock().unwrap().stats();
            assert_eq!(st[2], 0, "zero forced drains on same-cmd_idx write-before-wait");
        }
    }

    #[test]
    fn present_force_drains_unsatisfied_wait_without_deadlock() {
        unsafe {
            let (rt, dev, q_comp, q_gfx) = make_env();
            let mut sem = [0u64; 2];
            let never_written = &mut sem[0] as *mut u64 as u64;
            let downstream = &mut sem[1] as *mut u64 as u64;

            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, never_written, 7, 99);
            rec_tag(l_comp, 501);
            rec_write64(l_comp, downstream, 99);

            let l_gfx = make_list(dev, 0);
            rec_wait64(l_gfx, downstream, 7, 99);
            rec_tag(l_gfx, 502);

            exec_list(q_comp, l_comp);
            exec_list(q_gfx, l_gfx);
            assert!(rt.take_recorded_cmds().is_empty());

            // PresentX triggers drain_wait64_queues safety net.
            q_present(q_gfx);
            let st = rt.presentation.wait64_sched.lock().unwrap().stats();
            assert_eq!(st[2], 1, "only the truly unsatisfied segment counts as forced_drain");
            assert_eq!(st[1], 1, "downstream segment unblocks cleanly after forced segment writes");
            assert!(!rt.presentation.wait64_sched.lock().unwrap().has_pending());
        }
    }

    #[test]
    fn queue_signal_waits_for_deferred_segments_on_same_queue() {
        unsafe {
            let (_rt, dev, q_comp, q_gfx) = make_env();
            let mut sem = [0u64; 1];
            let va = &mut sem[0] as *mut u64 as u64;
            let fence = make_fence(dev, 0);

            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, va, 7, 1);
            rec_tag(l_comp, 601);
            exec_list(q_comp, l_comp);
            q_signal(q_comp, fence, 42);

            let get_val: unsafe extern "system" fn(*mut c_void) -> u64 = vfn(fence, 8);
            assert_eq!(get_val(fence), 0, "Signal must stay deferred while queue has blocked segment");

            let l_gfx = make_list(dev, 0);
            rec_write64(l_gfx, va, 1);
            exec_list(q_gfx, l_gfx);

            assert_eq!(get_val(fence), 42, "Signal fires once deferred compute segment unblocks");
        }
    }

    #[test]
    fn split_segments_slices_bvh_ops_with_local_indices() {
        let cmds = vec![
            RecordedCmd::Dispatch { x: 1, y: 1, z: 1 },
            RecordedCmd::Dispatch { x: 2, y: 1, z: 1 },
            RecordedCmd::GpuBarrier,
            RecordedCmd::Dispatch { x: 3, y: 1, z: 1 },
        ];
        let sync_ops = vec![
            SyncOp::Write { cmd_idx: 2, write: PipeWrite { dst: 0x1000, value: 1, bytes: 8 }, is_timestamp: false },
            SyncOp::Wait(WaitOp { cmd_idx: 2, va: 0x2000, op: 7, val: 1, is_64: true }),
        ];
        let bvh_ops = vec![
            (1usize, 0usize, crate::bvh::BvhCmd::BuildBatch(Vec::new())),
            (3usize, 2usize, crate::bvh::BvhCmd::BuildBatch(Vec::new())),
        ];
        let segs = split_into_segments(0x10, &cmds, &bvh_ops, &sync_ops);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].cmds.len(), 2);
        assert_eq!(segs[0].bvh_ops.len(), 1);
        assert_eq!(segs[0].bvh_ops[0].0, 1);
        assert_eq!(segs[1].cmds.len(), 2);
        assert_eq!(segs[1].bvh_ops.len(), 1);
        assert_eq!(segs[1].bvh_ops[0].0, 1, "orig_idx 3 - seg_start 2 == local_idx 1");
    }

    #[test]
    fn external_fence_signal_unblocks_wait_despite_stale_logical_entry() {
        unsafe {
            let (rt, dev, q_comp, q_gfx) = make_env();
            let fence = make_fence(dev, 0);
            let get_va: unsafe extern "system" fn(*mut c_void) -> u64 = vfn(fence, 12);
            let fence_va = get_va(fence);

            // Populate `logical_fences[fence] = 1` via normal Queue::Signal.
            q_signal(q_gfx, fence, 1);

            // Submit compute list waiting on `fence_va >= 5` -> stays deferred.
            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, fence_va, 7, 5);
            rec_tag(l_comp, 701);
            exec_list(q_comp, l_comp);
            assert!(rt.take_recorded_cmds().is_empty(), "wait on fence>=5 must defer while fence==1");

            // External signal (e.g. DirectStorage `f.signal(5)`) updates the fence's atomic
            // directly without going through `on_cpu_fence_signal`.
            rt.fence_state(fence).unwrap().signal(5);
            rt.pump_wait64_queues();

            let emitted = rt.take_recorded_cmds();
            assert_eq!(dispatch_tags(&emitted), vec![701], "external fence signal must unblock deferred wait");
            let st = rt.presentation.wait64_sched.lock().unwrap().stats();
            assert_eq!(st[0], 1, "1 segment deferred");
            assert_eq!(st[1], 1, "1 segment satisfied");
            assert_eq!(st[2], 0, "0 forced drains");
        }
    }

    #[test]
    fn copy_page_mappings_waits_for_deferred_segments_on_same_queue() {
        unsafe {
            let (rt, dev, q_comp, q_gfx) = make_env();
            let mut sem = [0u64; 1];
            let va = &mut sem[0] as *mut u64 as u64;

            // Allocate a 64 KiB-aligned committed resource so `ClearPageMappingsX` produces a
            // real `RecordedCmd::RemapGuestPages`.
            let hp = HeapProperties { heap_type: 1, ..Default::default() };
            let rd = ResourceDesc {
                dimension: RESOURCE_DIMENSION_BUFFER,
                width: MAPPING_PAGE_BYTES,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_desc: SampleDesc { count: 1, quality: 0 },
                layout: 1,
                ..Default::default()
            };
            let mut res: *mut c_void = null_mut();
            let mk_r: unsafe extern "system" fn(
                *mut c_void,
                *const HeapProperties,
                u32,
                *const ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> HResult = vfn(dev, 27);
            assert_eq!(mk_r(dev, &hp, 0, &rd, 0, null_mut(), &Guid::default(), &mut res), S_OK);
            let get_va: unsafe extern "system" fn(*mut c_void) -> u64 = vfn(res, 11);
            let aligned = get_va(res);
            assert_ne!(rt.gpu.guest_va(aligned), 0);

            // Queue A submits a deferred segment waiting on `va >= 1`.
            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, va, 7, 1);
            rec_tag(l_comp, 801);
            exec_list(q_comp, l_comp);
            assert!(rt.take_recorded_cmds().is_empty());

            // Queue A then calls `ClearPageMappingsX` (slot 30): must stay ordered BEHIND `801`.
            let clear_pm: unsafe extern "system" fn(*mut c_void, u64, u32, u32) -> HResult = vfn(q_comp, 30);
            assert_eq!(clear_pm(q_comp, aligned, 1, 0), S_OK);
            assert!(
                rt.take_recorded_cmds().is_empty(),
                "RemapGuestPages must not jump ahead of deferred Wait64 segment on the same queue"
            );

            // Queue B writes `va = 1`, unblocking `801` and then `RemapGuestPages`.
            let l_gfx = make_list(dev, 0);
            rec_write64(l_gfx, va, 1);
            exec_list(q_gfx, l_gfx);

            let emitted = rt.take_recorded_cmds();
            let pos_disp = emitted.iter().position(|c| matches!(c, RecordedCmd::Dispatch { x: 801, .. })).expect("dispatch 801");
            let pos_remap = emitted.iter().position(|c| matches!(c, RecordedCmd::RemapGuestPages { .. })).expect("remap");
            assert!(pos_disp < pos_remap, "Dispatch 801 ({pos_disp}) must precede RemapGuestPages ({pos_remap})");
            let st = rt.presentation.wait64_sched.lock().unwrap().stats();
            assert_eq!(st[2], 0, "zero forced drains");
        }
    }

    #[test]
    fn deferred_page_mappings_and_gpu_only_ib_resolve_at_emit_time() {
        unsafe {
            let (rt, dev, q_comp, q_gfx) = make_env();
            let mut sem = [0u64; 1];
            let va = &mut sem[0] as *mut u64 as u64;

            let resv_base = 0x7_1000_0000usize;
            let resv_len = 2 * MAPPING_PAGE_BYTES as usize;
            let pool_va = 0x7_2000_0000u64;
            crate::sys::register_gpu_only_reservation(resv_base, resv_len);

            // Queue A submits a deferred segment waiting on `va >= 1`.
            let l_comp = make_list(dev, 2);
            rec_wait64(l_comp, va, 7, 1);
            rec_tag(l_comp, 901);
            exec_list(q_comp, l_comp);

            // Defer a `CopyPageMappings` step on Queue A: must NOT update `rt.texsrc` yet!
            let step = PageMapStep {
                dst_va: resv_base as u64,
                pages: 1,
                src_va: Some(pool_va),
                constant: false,
            };
            rt.submit_page_mappings_on_queue(q_comp as usize, &[step], 0);
            assert!(
                rt.texsrc.pool_segments(resv_base as u64, 64).is_none(),
                "deferred CopyPageMappings must not apply texsrc mapping before emit"
            );

            // Record `IASetIndexBuffer` for the GPU-only VA BEFORE the page mapping is emitted.
            let l_ib = make_list(dev, 2);
            let ib_view = IndexBufferView {
                buffer_location: resv_base as u64 + 128,
                size_in_bytes: 64,
                format: 57,
            };
            let set_ib: unsafe extern "system" fn(*mut c_void, *const IndexBufferView) = vfn(l_ib, 47);
            set_ib(l_ib, &ib_view);
            exec_list(q_comp, l_ib);
            assert!(rt.take_recorded_cmds().is_empty());

            // Unblock Queue A via Queue B `va = 1`: remap applies, then IB resolves to `pool_va + 128`!
            let l_gfx = make_list(dev, 0);
            rec_write64(l_gfx, va, 1);
            exec_list(q_gfx, l_gfx);

            let emitted = rt.take_recorded_cmds();
            let resolved_ib = emitted.iter().find_map(|c| match *c {
                RecordedCmd::SetIndexBuffer { buffer_location, .. } => Some(buffer_location),
                _ => None,
            });
            assert_eq!(
                resolved_ib,
                Some(pool_va + 128),
                "GPU-only SetIndexBuffer must resolve at emit time after deferred CopyPageMappings"
            );
            crate::sys::unregister_gpu_only_reservation(resv_base);
        }
    }

    #[test]
    fn enhanced_barrier_constant_buffer_is_0x2_and_index_buffer_is_full() {
        // D3D12_BARRIER_ACCESS_CONSTANT_BUFFER = 0x2 (narrow ComputeBarrier for shader-to-shader);
        // D3D12_BARRIER_ACCESS_INDEX_BUFFER = 0x4 (must remain Full).
        assert_eq!(classify_barrier_item(2, 0x80, 0x80, 0x10, 0x2), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x1000, 0x10, 0x2), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x80, 0x80, 0x2, 0x10), BarrierKind::Compute);
        assert_eq!(classify_barrier_item(2, 0x80, 0x80, 0x10, 0x4), BarrierKind::Full);
        assert_eq!(classify_barrier_item(2, 0x1000, 0x1000, 0x10, 0x4), BarrierKind::Full);
    }

    #[test]
    fn write64_same_queue_segment_split_does_not_inject_gpu_barrier() {
        unsafe {
            let (rt, dev, q_comp, _q_gfx) = make_env();
            let mut mem_val = 0u64;
            let va = &mut mem_val as *mut u64 as u64;
            let list = make_list(dev, 2);
            // Record Dispatch -> Write64BitValueBottomOfPipeX -> Dispatch on one list.
            rec_tag(list, 10);
            rec_write64(list, va, 42);
            rec_tag(list, 20);
            exec_list(q_comp, list);
            let emitted = rt.take_recorded_cmds();
            assert_eq!(dispatch_tags(&emitted), vec![10, 20]);
            assert!(
                !emitted.iter().any(|c| matches!(c, RecordedCmd::GpuBarrier)),
                "same-queue Write64 segment split must not inject a synthetic GpuBarrier; got {emitted:?}"
            );
        }
    }

    #[test]
    fn legacy_resource_barrier_classification_and_recording() {
        // Untyped legacy UAV -> Full (may order pixel-shader UAV writes against later graphics/compute reads).
        assert_eq!(classify_legacy_barrier_item(2, 0, 0, 0), BarrierKind::Full);
        // Pure read-to-read transitions -> skipped (None).
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x80, 0x40), BarrierKind::None);
        assert_eq!(classify_legacy_barrier_item(0, 0, 0xAC3, 0x20), BarrierKind::None);
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x1, 0x800), BarrierKind::None);
        // Split barrier BEGIN_ONLY -> skipped; END_ONLY on write state -> Full.
        assert_eq!(classify_legacy_barrier_item(0, 1, 0x4, 0x80), BarrierKind::None);
        assert_eq!(classify_legacy_barrier_item(0, 2, 0x4, 0x80), BarrierKind::Full);
        // Write/target/COMMON/Aliasing/unknown -> Full.
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x4, 0x80), BarrierKind::Full); // RT -> PSR
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x400, 0x800), BarrierKind::Full); // COPY_DEST -> COPY_SRC
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x8, 0x40), BarrierKind::Full); // UAV -> NPSR
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x10, 0x20), BarrierKind::Full); // DEPTH_WRITE -> DEPTH_READ
        assert_eq!(classify_legacy_barrier_item(0, 0, 0, 0x80), BarrierKind::Full); // COMMON -> PSR
        assert_eq!(classify_legacy_barrier_item(0, 0, 0x400000, 0x40), BarrierKind::Full); // RT_AS -> NPSR
        assert_eq!(classify_legacy_barrier_item(1, 0, 0, 0), BarrierKind::Full); // Aliasing
        assert_eq!(classify_legacy_barrier_item(99, 0, 0, 0), BarrierKind::Full); // Unknown

        // Verify live COM vtable recording for ResourceBarrier (slot 26) and conservative ResourceBarrierX (slot 140).
        let mk_barrier = |ty: u32, flags: u32, sb: u32, sa: u32| -> [u8; 32] {
            let mut b = [0u8; 32];
            b[0..4].copy_from_slice(&ty.to_le_bytes());
            b[4..8].copy_from_slice(&flags.to_le_bytes());
            b[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
            b[16..20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            b[20..24].copy_from_slice(&sb.to_le_bytes());
            b[24..28].copy_from_slice(&sa.to_le_bytes());
            b
        };
        unsafe {
            let (rt, dev, _q_comp, q_gfx) = make_env();
            let list = make_list(dev, 0);
            let rb: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> u64 = vfn(list, 26);
            let rbx: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> u64 = vfn(list, 140);

            // 1. Pure read-to-read transition on desktop ResourceBarrier -> skipped.
            let ro = [mk_barrier(0, 0, 0x80, 0x40)];
            rb(list, ro.len() as u32, ro.as_ptr().cast());
            // 2. UAV on desktop ResourceBarrier -> Full GpuBarrier.
            let uav = [mk_barrier(2, 0, 0, 0)];
            rb(list, uav.len() as u32, uav.as_ptr().cast());
            // 3. RT -> SRV transition -> GpuBarrier.
            let rt_to_srv = [mk_barrier(0, 0, 0x4, 0x80)];
            rb(list, rt_to_srv.len() as u32, rt_to_srv.as_ptr().cast());
            // 4. ResourceBarrierX stays conservative -> GpuBarrier even for read-only desktop layout.
            rbx(list, ro.len() as u32, ro.as_ptr().cast());

            exec_list(q_gfx, list);
            let emitted = rt.take_recorded_cmds();
            assert_eq!(
                emitted,
                vec![
                    RecordedCmd::GpuBarrier,
                    RecordedCmd::GpuBarrier,
                    RecordedCmd::GpuBarrier,
                ],
                "expected 3 GpuBarriers, got {emitted:?}"
            );
        }
    }
}
