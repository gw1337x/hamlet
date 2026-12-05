//! GPU-completion queue: deferred `ID3D12CommandQueue::Signal` and bottom-of-pipe writes while
//! the Vulkan presenter runs the frames.
//!
//! The title reuses its dynamic vertex / constant rings and its command-memory chunks once the
//! fence value it signalled after their work is reached. Signalling that value on the CPU at
//! `Signal` time lets it overwrite memory the GPU has not read yet (the frame only reaches
//! Vulkan at `PresentX` and finishes a frame or two later). The same holds for
//! `Write{32,64}BitValueBottomOfPipeX`, which the title also uses as completion flags (m6 p3c
//! spec §1.2 F2). So in live mode both are held, in queue order, in one list:
//!
//! * **open**: recorded since the last submission (its work is not on the GPU yet);
//! * **in flight**: a submission (`PresentX`, or a flush-submit) holds its work; tagged with
//!   that submission's timeline serial and performed once the GPU finishes it.
//!
//! A retire thread performs in-flight entries as the timeline advances, so a title blocked on
//! an event or polling a fence never needs another `PresentX`. No-deadlock rules:
//! * a wait (`SetEventOnCompletion`, multi-fence wait) on a value still **open** releases the
//!   open entries of that fence (and the writes queued before them) at once;
//! * open entries older than [`OPEN_MAX_AGE`] are **flush-submitted**: the retire thread asks
//!   the runtime to record and submit the open frame without presenting it
//!   ([`DeferredSignals::set_flusher`]), and they retire with that submission. Only when no
//!   flush is possible are they performed by age (`forced_by_age`);
//! * when progress cannot be read (presenter gone, device lost) everything is performed.
//!
//! Headless (no presenter) signals and writes stay immediate. `HAMLET_DEFER_SIGNALS=0` restores
//! immediate signalling, `HAMLET_DEFER_PIPE_WRITES=0` immediate pipe writes (A/B runs).

use crate::cmd::PipeWrite;
use crate::proxy::{self, ProxyState};
use hamlet_vk::GpuProgress;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Open entries with active draws/dispatches idle for longer than this are flush-submitted.
/// Configurable via `HAMLET_OPEN_MAX_AGE_MS`.
pub const OPEN_MAX_AGE: Duration = Duration::from_millis(200);
/// Idle age for open entries when NO draws/dispatches are recorded yet (e.g., copy-queue
/// `CopyPageMappingsBatchX` / `Signal` / `WriteBottomOfPipe` sync points that never call
/// `PresentX`). Flushes in 2 ms in live runs (50 ms under `#[cfg(test)]` so immediate
/// pre-age assertions never race).
const OPEN_NO_DRAW_AGE: Duration = if cfg!(test) {
    Duration::from_millis(50)
} else {
    Duration::from_millis(2)
};
/// Hard cap on how long open entries may stay unsubmitted even when command lists keep arriving
/// without a `PresentX` (e.g., long loading loops that submit work without presenting).
const OPEN_HARD_MAX_AGE: Duration = Duration::from_millis(2000);
/// Longest single timeline wait of the retire thread (it re-checks its queue in between).
const RETIRE_WAIT: Duration = Duration::from_millis(2);

fn open_max_age() -> Duration {
    static AGE: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *AGE.get_or_init(|| {
        std::env::var("HAMLET_OPEN_MAX_AGE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(Duration::from_millis)
            .unwrap_or(OPEN_MAX_AGE)
    })
}

/// A held entry.
enum Held {
    /// A queue signal, or a 64-bit pipe write onto a fence's value: an add-ref'd fence proxy
    /// and its value.
    Fence { fence: usize, value: u64 },
    /// A bottom-of-pipe write into memory.
    Write(PipeWrite),
}

/// Entries taken from the open list by a submission, on their way to the in-flight queue.
#[must_use]
pub(crate) struct OpenBatch(Vec<Held>);

impl OpenBatch {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Records and submits the open frame without presenting it; `true` when the open entries
/// were taken (by this flush or by a present that won the race).
pub(crate) type Flusher = Arc<dyn Fn() -> bool + Send + Sync>;

#[derive(Default)]
struct Inner {
    open: Vec<Held>,
    open_since: Option<Instant>,
    /// Last time open entries or command lists arrived; prevents slicing an active 3D frame in
    /// half while the title is still recording command lists toward `PresentX`.
    open_last_activity: Option<Instant>,
    /// True once the open frame contains draws or dispatches (distinguishes an active 3D frame
    /// from copy-queue / bare-signal sync points that never call `PresentX`).
    open_has_draws: bool,
    inflight: VecDeque<(u64, Instant, Vec<Held>)>,
    progress: Option<Arc<dyn GpuProgress>>,
    flusher: Option<Flusher>,
    stop: bool,
}

/// Counters for the report.
#[derive(Default)]
pub struct SignalStats {
    pub immediate: AtomicU64,
    pub deferred: AtomicU64,
    /// Signalled once the GPU finished their frame.
    pub retired_by_gpu: AtomicU64,
    /// Open entries signalled because the title waited on them before `PresentX`.
    pub forced_by_wait: AtomicU64,
    /// Open entries signalled after [`OPEN_MAX_AGE`] without any submission (no flush possible).
    pub forced_by_age: AtomicU64,
    /// Signalled because GPU progress could no longer be read.
    pub forced_by_loss: AtomicU64,
    /// Pipe writes performed at once / held / performed after the GPU finished their work /
    /// performed early (wait, age or lost progress).
    pub writes_immediate: AtomicU64,
    pub writes_deferred: AtomicU64,
    pub writes_retired_by_gpu: AtomicU64,
    pub writes_forced: AtomicU64,
    /// 64-bit pipe writes onto a fence's value, held as that fence's signal.
    pub writes_to_fences: AtomicU64,
    /// Open frames submitted without a present because their entries aged.
    pub flush_submits: AtomicU64,
}

pub(crate) struct DeferredSignals {
    inner: Arc<(Mutex<Inner>, Condvar)>,
    thread: Mutex<Option<JoinHandle<()>>>,
    pub stats: Arc<SignalStats>,
    enabled: bool,
    defer_writes: bool,
}

impl Default for DeferredSignals {
    fn default() -> Self {
        let on = |k: &str| std::env::var(k).map(|v| v != "0").unwrap_or(true);
        let mut s = Self::with_enabled(on("HAMLET_DEFER_SIGNALS"));
        s.defer_writes = on("HAMLET_DEFER_PIPE_WRITES");
        s
    }
}

/// Signal the fence proxy `fence` to `value` and drop the reference taken when it was held.
/// Held signals never move a fence backwards: an open entry released early by a wait can
/// overtake an older in-flight one of the same fence, which then has nothing left to do.
fn fire_fence(fence: usize, value: u64) {
    let p = fence as *mut c_void;
    if let ProxyState::Fence(f) = unsafe { &proxy::obj(p).state }
        && value >= f.value.load(Ordering::Acquire)
    {
        f.signal(value);
    }
    unsafe { proxy::com_release(p) };
}

/// Perform `v` in order; returns `(fence entries, writes)`.
fn fire_all(v: Vec<Held>) -> (u64, u64) {
    let (mut f, mut w) = (0, 0);
    for h in v {
        match h {
            Held::Fence { fence, value } => {
                fire_fence(fence, value);
                f += 1;
            }
            Held::Write(pw) => {
                crate::cmd::perform_pipe_writes(&[pw]);
                w += 1;
            }
        }
    }
    (f, w)
}

impl SignalStats {
    /// Count a performed batch: fence entries in `fences`, writes in `writes`.
    fn add(&self, (f, w): (u64, u64), fences: &AtomicU64, writes: &AtomicU64) {
        fences.fetch_add(f, Ordering::Relaxed);
        writes.fetch_add(w, Ordering::Relaxed);
    }
}

impl DeferredSignals {
    pub(crate) fn with_enabled(enabled: bool) -> Self {
        Self { inner: Arc::default(), thread: Mutex::new(None), stats: Arc::default(), enabled, defer_writes: true }
    }

    /// Test constructor: signals per `enabled`, pipe writes per `defer_writes`.
    #[cfg(test)]
    pub(crate) fn with_modes(enabled: bool, defer_writes: bool) -> Self {
        let mut s = Self::with_enabled(enabled);
        s.defer_writes = defer_writes;
        s
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Live mode: frames reach the GPU through `progress`. `None` (presenter gone) signals
    /// everything held.
    pub(crate) fn set_progress(&self, progress: Option<Arc<dyn GpuProgress>>) {
        let mut g = self.lock();
        let same = match (&g.progress, &progress) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A replaced or dropped presenter waited for its device first: its in-flight frames are
        // done. Their serials mean nothing on a new timeline, so they are signalled now. Open
        // entries go to the new presenter's next frame, or are signalled without one.
        let lost = progress.is_none();
        g.progress = progress;
        let mut taken = Vec::new();
        for (_, _, v) in g.inflight.drain(..) {
            taken.extend(v);
        }
        if lost {
            taken.append(&mut g.open);
            g.open_since = None;
            g.open_last_activity = None;
            g.open_has_draws = false;
        }
        drop(g);
        self.inner.1.notify_all();
        let n = fire_all(taken);
        self.stats.add(n, &self.stats.forced_by_loss, &self.stats.writes_forced);
    }

    /// Whether entries are being held (a presenter's GPU progress is attached).
    pub(crate) fn is_live(&self) -> bool {
        self.enabled && self.lock().progress.is_some()
    }

    /// The runtime's flush-submit (see the module docs). Set once a presenter exists.
    pub(crate) fn set_flusher(&self, f: Option<Flusher>) {
        self.lock().flusher = f;
    }

    /// Note active command-list submission on the current open frame so the retire thread does
    /// not flush-submit mid-frame while the title is still actively building work for `PresentX`.
    pub(crate) fn note_activity(&self, has_draws_or_dispatches: bool) {
        let mut g = self.lock();
        if has_draws_or_dispatches {
            g.open_has_draws = true;
        }
        if !g.open.is_empty() {
            g.open_last_activity = Some(Instant::now());
        }
    }

    fn hold(&self, h: Held) -> bool {
        let mut g = self.lock();
        if g.progress.is_none() {
            return false;
        }
        let now = Instant::now();
        g.open.push(h);
        g.open_since.get_or_insert(now);
        g.open_last_activity = Some(now);
        drop(g);
        self.ensure_thread();
        self.inner.1.notify_all();
        true
    }

    /// `ID3D12CommandQueue::Signal(fence, value)`. `fence_state` is the proxy's state.
    pub(crate) fn queue_signal(&self, fence: *mut c_void, value: u64, fence_state: &crate::resource::FenceState) {
        if self.enabled {
            unsafe { proxy::com_add_ref(fence) };
            if self.hold(Held::Fence { fence: fence as usize, value }) {
                self.stats.deferred.fetch_add(1, Ordering::Relaxed);
                return;
            }
            unsafe { proxy::com_release(fence) };
        }
        self.stats.immediate.fetch_add(1, Ordering::Relaxed);
        fence_state.signal(value);
    }

    /// Fast path for a `Queue::Signal` emitted when no new GPU commands have been recorded
    /// since the last submission (e.g., a frame-completion signal right after `PresentX`):
    /// attach this signal (and any earlier empty-cmd `open` entries) directly to the latest
    /// submitted GPU serial instead of parking it in `open` where the next frame's commands
    /// would swallow it and delay retirement by an extra full GPU frame.
    pub(crate) fn queue_signal_attached(&self, fence: *mut c_void, value: u64, fence_state: &crate::resource::FenceState) {
        if !self.enabled {
            self.stats.immediate.fetch_add(1, Ordering::Relaxed);
            fence_state.signal(value);
            return;
        }
        let mut g = self.lock();
        let Some(p) = g.progress.clone() else {
            drop(g);
            self.stats.immediate.fetch_add(1, Ordering::Relaxed);
            fence_state.signal(value);
            return;
        };
        if g.open_has_draws {
            let now = Instant::now();
            unsafe { proxy::com_add_ref(fence) };
            g.open.push(Held::Fence { fence: fence as usize, value });
            g.open_since.get_or_insert(now);
            g.open_last_activity = Some(now);
            drop(g);
            self.stats.deferred.fetch_add(1, Ordering::Relaxed);
            self.ensure_thread();
            self.inner.1.notify_all();
            return;
        }
        let mut batch = std::mem::take(&mut g.open);
        g.open_since = None;
        g.open_last_activity = None;
        unsafe { proxy::com_add_ref(fence) };
        batch.push(Held::Fence { fence: fence as usize, value });
        self.stats.deferred.fetch_add(1, Ordering::Relaxed);
        let serial = p.submitted();
        match p.completed() {
            None => {
                drop(g);
                let n = fire_all(batch);
                self.stats.add(n, &self.stats.forced_by_loss, &self.stats.writes_forced);
            }
            Some(done) if done >= serial && g.inflight.is_empty() => {
                drop(g);
                let n = fire_all(batch);
                self.stats.add(n, &self.stats.retired_by_gpu, &self.stats.writes_retired_by_gpu);
            }
            Some(_) => {
                let now = Instant::now();
                match g.inflight.back_mut() {
                    Some((s, _, v)) if *s == serial => v.extend(batch),
                    _ => g.inflight.push_back((serial, now, batch)),
                }
                drop(g);
                self.ensure_thread();
                self.inner.1.notify_all();
            }
        }
    }

    /// `ExecuteCommandLists`: the bottom-of-pipe writes of one list, in record order.
    /// `fence_at(dst)` names the live fence proxy whose value lives at `dst` (the title takes
    /// fence addresses with `GetGpuAddressX`): a 64-bit write there is that fence's signal, so
    /// its events fire too.
    pub(crate) fn queue_writes(&self, writes: &[PipeWrite], fence_at: impl Fn(u64) -> Option<*mut c_void>) {
        for w in writes {
            let fence = if w.bytes == 8 { fence_at(w.dst) } else { None };
            if self.enabled && self.defer_writes {
                let held = match fence {
                    Some(f) => {
                        unsafe { proxy::com_add_ref(f) };
                        let ok = self.hold(Held::Fence { fence: f as usize, value: w.value });
                        if !ok {
                            unsafe { proxy::com_release(f) };
                        }
                        ok
                    }
                    None => self.hold(Held::Write(*w)),
                };
                if held {
                    self.stats.writes_deferred.fetch_add(1, Ordering::Relaxed);
                    if fence.is_some() {
                        self.stats.writes_to_fences.fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
            }
            self.stats.writes_immediate.fetch_add(1, Ordering::Relaxed);
            crate::cmd::perform_pipe_writes(std::slice::from_ref(w));
            if let Some(f) = fence
                && let ProxyState::Fence(s) = unsafe { &proxy::obj(f).state }
            {
                s.signal(s.value.load(Ordering::Acquire));
            }
        }
    }

    /// A submission took the frame: the entries open so far belong to it. Call while holding
    /// the frame lock, so an entry for work of the next frame cannot join this batch.
    pub(crate) fn take_open(&self) -> OpenBatch {
        let mut g = self.lock();
        g.open_since = None;
        g.open_last_activity = None;
        g.open_has_draws = false;
        OpenBatch(std::mem::take(&mut g.open))
    }

    /// A submission could not be made after all: `batch` goes back in front of the open list.
    pub(crate) fn reopen(&self, batch: OpenBatch) {
        if batch.0.is_empty() {
            return;
        }
        let mut g = self.lock();
        let later = std::mem::replace(&mut g.open, batch.0);
        g.open.extend(later);
        let aged = Instant::now() - open_max_age();
        g.open_since = Some(aged);
        g.open_last_activity = Some(aged);
        drop(g);
        self.inner.1.notify_all();
    }

    /// A submission handed (or failed to hand) the frame of `batch` to the GPU. Its entries
    /// complete with the GPU's latest submission (`progress.submitted()`, which includes this
    /// frame when it was submitted; a skipped frame waits for the work before it). Without
    /// progress they are performed now.
    pub(crate) fn frame_submitted(&self, batch: OpenBatch) {
        if batch.0.is_empty() {
            return;
        }
        let mut g = self.lock();
        let Some(p) = g.progress.clone() else {
            drop(g);
            let n = fire_all(batch.0);
            self.stats.add(n, &self.stats.forced_by_loss, &self.stats.writes_forced);
            return;
        };
        let serial = p.submitted();
        let now = Instant::now();
        match g.inflight.back_mut() {
            Some((s, _, v)) if *s == serial => v.extend(batch.0),
            _ => g.inflight.push_back((serial, now, batch.0)),
        }
        drop(g);
        self.inner.1.notify_all();
    }

    /// Whether any signal of `fence` is still held.
    pub(crate) fn holds(&self, fence: *mut c_void) -> bool {
        let f = fence as usize;
        let is = |h: &Held| matches!(h, Held::Fence { fence, .. } if *fence == f);
        let g = self.lock();
        g.open.iter().any(is) || g.inflight.iter().any(|(_, _, v)| v.iter().any(is))
    }

    /// The title waits for `fence` to reach `value`: release its open entries up to `value`
    /// now, with the pipe writes queued before them (their work cannot reach the GPU before
    /// the title submits again, and it is waiting first).
    pub(crate) fn flush_open_for(&self, fence: *mut c_void, value: u64) {
        let mut g = self.lock();
        if g.open.is_empty() {
            return;
        }
        let fence = fence as usize;
        let is_target = |h: &Held| matches!(h, Held::Fence { fence: f, value: v } if *f == fence && *v <= value);
        // Release this fence's entries in order, up to the last one the wait is satisfied by
        // (`value >= held`). A wait past every held value is satisfied by a later signal.
        let Some(cut) = g.open.iter().rposition(is_target) else { return };
        let mut taken = Vec::new();
        let mut kept = Vec::with_capacity(g.open.len());
        for (i, h) in std::mem::take(&mut g.open).into_iter().enumerate() {
            let release = i <= cut && (matches!(h, Held::Write(_)) || matches!(h, Held::Fence { fence: f, .. } if f == fence));
            if release {
                taken.push(h);
            } else {
                kept.push(h);
            }
        }
        g.open = kept;
        if g.open.is_empty() {
            g.open_since = None;
            g.open_last_activity = None;
            g.open_has_draws = false;
        }
        drop(g);
        let n = fire_all(taken);
        self.stats.add(n, &self.stats.forced_by_wait, &self.stats.writes_forced);
    }

    /// Entries held (open, in flight).
    pub(crate) fn held(&self) -> (usize, usize) {
        let g = self.lock();
        (g.open.len(), g.inflight.iter().map(|(_, _, v)| v.len()).sum())
    }

    fn ensure_thread(&self) {
        let mut t = self.thread.lock().unwrap_or_else(|p| p.into_inner());
        if t.is_some() {
            return;
        }
        let inner = Arc::clone(&self.inner);
        let stats = Arc::clone(&self.stats);
        *t = std::thread::Builder::new()
            .name("hamlet-fence-retire".into())
            .spawn(move || retire_loop(&inner, &stats))
            .ok();
    }

    /// Stop the retire thread and signal everything still held. Called before the runtime
    /// (which owns the fence proxies) goes away.
    pub(crate) fn shutdown(&self) {
        {
            let mut g = self.lock();
            g.stop = true;
            g.flusher = None;
        }
        self.inner.1.notify_all();
        if let Some(h) = self.thread.lock().unwrap_or_else(|p| p.into_inner()).take() {
            let _ = h.join();
        }
        let mut g = self.lock();
        let mut taken = std::mem::take(&mut g.open);
        for (_, _, v) in g.inflight.drain(..) {
            taken.extend(v);
        }
        g.progress = None;
        drop(g);
        let n = fire_all(taken);
        self.stats.add(n, &self.stats.forced_by_loss, &self.stats.writes_forced);
    }
}

fn retire_loop(inner: &(Mutex<Inner>, Condvar), stats: &SignalStats) {
    let (m, cv) = inner;
    let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
    loop {
        if g.stop {
            return;
        }
        let mut retired = Vec::new();
        let mut lost = Vec::new();
        let mut aged = Vec::new();
        let mut retired_latencies: Vec<(u64, f64)> = Vec::new();
        let log_gpu = crate::vk_bridge::timing_enabled();
        match g.progress.as_ref().map(|p| p.completed()) {
            Some(Some(done)) => {
                while g.inflight.front().is_some_and(|(s, _, _)| *s <= done) {
                    let (s, ts, v) = g.inflight.pop_front().unwrap();
                    if log_gpu {
                        let ms = ts.elapsed().as_secs_f64() * 1e3;
                        if ms >= 50.0 || s % 100 == 0 {
                            retired_latencies.push((s, ms));
                        }
                    }
                    retired.extend(v);
                }
            }
            // No progress source, or progress unreadable: nothing will retire these.
            _ => {
                for (_, _, v) in g.inflight.drain(..) {
                    lost.extend(v);
                }
            }
        }
        let idle_age = if g.open_has_draws { open_max_age() } else { OPEN_NO_DRAW_AGE };
        let is_aged = |g: &Inner, age: Duration| {
            g.open_last_activity.is_some_and(|t| t.elapsed() >= age)
                || g.open_since.is_some_and(|t| t.elapsed() >= OPEN_HARD_MAX_AGE)
        };
        if is_aged(&g, idle_age) {
            // Submit the open work instead of pretending it finished (m6 p3c P1.3). The flush
            // takes the presenter and frame locks, so this lock is not held across it.
            if let Some(f) = g.flusher.clone().filter(|_| g.progress.is_some()) {
                drop(g);
                stats.add(fire_all(std::mem::take(&mut retired)), &stats.retired_by_gpu, &stats.writes_retired_by_gpu);
                stats.add(fire_all(std::mem::take(&mut lost)), &stats.forced_by_loss, &stats.writes_forced);
                for (s, ms) in retired_latencies.drain(..) {
                    eprintln!("[hamlet-d3d12x] gpu-retire serial={s} gpu_ms={ms:.1}");
                }
                let flushed = f();
                g = m.lock().unwrap_or_else(|p| p.into_inner());
                if flushed {
                    continue;
                }
            }
            let age_now = if g.open_has_draws { open_max_age() } else { OPEN_NO_DRAW_AGE };
            if is_aged(&g, age_now) {
                aged = std::mem::take(&mut g.open);
                g.open_since = None;
                g.open_last_activity = None;
                g.open_has_draws = false;
            }
        }
        if !retired.is_empty() || !lost.is_empty() || !aged.is_empty() {
            drop(g);
            stats.add(fire_all(retired), &stats.retired_by_gpu, &stats.writes_retired_by_gpu);
            stats.add(fire_all(lost), &stats.forced_by_loss, &stats.writes_forced);
            stats.add(fire_all(aged), &stats.forced_by_age, &stats.writes_forced);
            for (s, ms) in retired_latencies.drain(..) {
                eprintln!("[hamlet-d3d12x] gpu-retire serial={s} gpu_ms={ms:.1}");
            }
            g = m.lock().unwrap_or_else(|p| p.into_inner());
            continue;
        }
        if let (Some((serial, _, _)), Some(p)) = (g.inflight.front(), g.progress.clone()) {
            let serial = *serial;
            drop(g);
            let _ = p.wait(serial, RETIRE_WAIT);
            g = m.lock().unwrap_or_else(|p| p.into_inner());
            continue;
        }
        let age_now = if g.open_has_draws { open_max_age() } else { OPEN_NO_DRAW_AGE };
        let timeout = match (g.open_last_activity, g.open_since) {
            (Some(act), Some(since)) => {
                let t1 = age_now.saturating_sub(act.elapsed());
                let t2 = OPEN_HARD_MAX_AGE.saturating_sub(since.elapsed());
                t1.min(t2).max(Duration::from_millis(1))
            }
            (Some(t), None) | (None, Some(t)) => age_now.saturating_sub(t.elapsed()).max(Duration::from_millis(1)),
            (None, None) => Duration::from_secs(1),
        };
        g = cv.wait_timeout(g, timeout).unwrap_or_else(|p| p.into_inner()).0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::D3D12XRuntime;
    use crate::resource::FenceState;
    use hamlet_vk::RecordedCmd;

    #[derive(Default)]
    struct MockGpu {
        submitted: AtomicU64,
        completed: AtomicU64,
    }

    impl GpuProgress for MockGpu {
        fn submitted(&self) -> u64 {
            self.submitted.load(Ordering::Acquire)
        }
        fn completed(&self) -> Option<u64> {
            Some(self.completed.load(Ordering::Acquire))
        }
        fn wait(&self, serial: u64, timeout: Duration) -> Option<bool> {
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
            self.completed().map(|c| c >= serial)
        }
    }

    fn fstate<'a>(f: *mut c_void) -> &'a FenceState {
        match unsafe { &proxy::obj(f).state } {
            ProxyState::Fence(s) => s,
            _ => unreachable!(),
        }
    }

    fn wait_until(cond: impl Fn() -> bool) -> bool {
        let dl = Instant::now() + Duration::from_secs(2);
        while Instant::now() < dl {
            if cond() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        cond()
    }

    #[test]
    fn post_present_empty_cmd_signal_attaches_to_submitted_serial_not_next_frame() {
        let gpu = Arc::new(MockGpu::default());
        let rt = D3D12XRuntime::new(false, None).unwrap();
        rt.presentation.signals.set_progress(Some(Arc::clone(&gpu) as Arc<dyn GpuProgress>));
        let fence = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);

        // Frame 1 submits work on serial 1.
        rt.submit_recorded(&[RecordedCmd::GpuBarrier]);
        let batch1 = {
            let mut f = rt.presentation.frame.lock().unwrap();
            let _ = std::mem::take(&mut *f);
            rt.presentation.signals.take_open()
        };
        gpu.submitted.store(1, Ordering::Release);
        rt.presentation.signals.frame_submitted(batch1);

        // Immediately after PresentX(1), frame.cmds is empty: title emits frame-1 completion signal.
        rt.queue_signal_fast(fence, 1, fstate(fence));
        assert_eq!(rt.presentation.signals.held(), (0, 1), "must attach directly to inflight serial 1, not open");
        assert_eq!(fstate(fence).value.load(Ordering::Acquire), 0);

        // Frame 2 immediately records commands and submits serial 2 before serial 1 finishes.
        rt.submit_recorded(&[RecordedCmd::GpuBarrier]);
        rt.queue_signal_fast(fence, 2, fstate(fence));
        assert_eq!(rt.presentation.signals.held(), (1, 1), "non-empty frame signal stays in open until PresentX(2)");
        let batch2 = {
            let mut f = rt.presentation.frame.lock().unwrap();
            let _ = std::mem::take(&mut *f);
            rt.presentation.signals.take_open()
        };
        gpu.submitted.store(2, Ordering::Release);
        rt.presentation.signals.frame_submitted(batch2);
        assert_eq!(rt.presentation.signals.held(), (0, 2));

        // When serial 1 completes (serial 2 still running), fence=1 MUST fire without waiting for serial 2.
        gpu.completed.store(1, Ordering::Release);
        assert!(wait_until(|| fstate(fence).value.load(Ordering::Acquire) == 1));
        assert!(wait_until(|| rt.presentation.signals.held() == (0, 1)));

        // When serial 2 completes, fence=2 fires.
        gpu.completed.store(2, Ordering::Release);
        assert!(wait_until(|| fstate(fence).value.load(Ordering::Acquire) == 2));
        assert!(wait_until(|| rt.presentation.signals.held() == (0, 0)));

        rt.presentation.signals.shutdown();
        assert_eq!(unsafe { proxy::com_release(fence) }, 0);
    }

    #[test]
    fn empty_cmd_signal_fires_immediately_when_gpu_already_completed_submitted_serial() {
        let gpu = Arc::new(MockGpu::default());
        gpu.submitted.store(3, Ordering::Release);
        gpu.completed.store(3, Ordering::Release);
        let rt = D3D12XRuntime::new(false, None).unwrap();
        rt.presentation.signals.set_progress(Some(Arc::clone(&gpu) as Arc<dyn GpuProgress>));
        let fence = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);

        rt.queue_signal_fast(fence, 42, fstate(fence));
        assert_eq!(fstate(fence).value.load(Ordering::Acquire), 42);
        assert_eq!(rt.presentation.signals.held(), (0, 0));
        assert_eq!(rt.presentation.signals.stats.retired_by_gpu.load(Ordering::Relaxed), 1);

        rt.presentation.signals.shutdown();
        assert_eq!(unsafe { proxy::com_release(fence) }, 0);
    }
}
