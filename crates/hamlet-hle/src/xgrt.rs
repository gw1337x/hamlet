//! Clean-room XGameRuntime provider surface (`xgameruntime.dll!QueryApiImpl`).
//!
//! The GDK static thunk layer linked into the title resolves every runtime API the same way:
//! `QueryApiImpl(&provider, &iid, &object)`, then one call through `object->vtbl[slot]` with the
//! public API's arguments shifted right by `this`, then `Release` (slot 2). Only the provider/IID
//! pairs and slot numbers were taken from observation of that thunk layer, so the binary ABI
//! matches; every behaviour below is written fresh for Hamlet.
//!
//! Providers served:
//! - XTaskQueue / XAsync / XThread (`{073b7dcb-...}`) — functional queues, ports, thread pool,
//!   manual dispatch, delayed callbacks, waiters, monitors, terminate, process-default queue and
//!   the full async-block lifecycle.
//! - XUser (`{01acd177-...}` and derived IIDs, plus the gamertag IID) — one offline local user.
//! - XNetworking (`{37e56907-...}` / `{bf2346b2-...}`) — offline, network initialised, no access.
//! - XPersistentLocalStorage (`{f4faf4d4-...}` / `{41a4e10c-...}`) — host directory backed.
//! - XSystem, XPackage, XGame, XError — offline single-package console values.
//! - XStore (`{0dd112ac-...}` / `{b09d803c-...}` and `{2d42fea5-...}`) — offline: a full,
//!   active game licence, empty product queries, no add-ons, store UI and services unreachable.
//!
//! Anything else is logged once per `(provider, iid)` via `boot::record_dynamic_load` and
//! answered with `E_NOINTERFACE`, which the thunks forward as the API's failure result.

use hamlet_d3d12x::com::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, Guid, S_OK};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak, mpsc};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::Threading::{
    INFINITE, RegisterWaitForSingleObject, UnregisterWaitEx, WT_EXECUTEONLYONCE,
};

// ---------------------------------------------------------------------------------------------
// HRESULTs
// ---------------------------------------------------------------------------------------------

pub const E_PENDING: i32 = 0x8000_000Au32 as i32;
pub const E_ABORT: i32 = 0x8000_4004u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: i32 = 0x8000_000Eu32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)` — every online operation fails with this.
pub const E_NETWORK_UNREACHABLE: i32 = 0x8007_04CFu32 as i32;
pub const E_GAMEUSER_DEFERRAL_NOT_AVAILABLE: i32 = 0x8924_5103u32 as i32;
pub const E_GAMEUSER_USER_NOT_FOUND: i32 = 0x8924_5104u32 as i32;

// ---------------------------------------------------------------------------------------------
// Provider / interface identities
// ---------------------------------------------------------------------------------------------

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Guid {
    Guid { data1, data2, data3, data4 }
}

pub const IID_IUNKNOWN: Guid = guid(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// XTaskQueue + XAsync + XThread share one provider whose IID equals the provider id.
pub const PROVIDER_TASK_QUEUE: Guid =
    guid(0x073b7dcb, 0x1fcf, 0x4030, [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28]);
pub const PROVIDER_NETWORKING: Guid =
    guid(0x37e56907, 0x2f10, 0x41e8, [0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a]);
pub const IID_NETWORKING: Guid =
    guid(0xbf2346b2, 0x39af, 0x4658, [0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3]);
pub const PROVIDER_USER: Guid =
    guid(0x01acd177, 0x91f9, 0x4763, [0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0]);
/// Derived XUser interfaces: each extends the base vtable (slots 37+, 39+, 42, 43+, 47+).
const IID_USER_ADD_BY_ID: Guid =
    guid(0xeb9bf948, 0x18dc, 0x4d82, [0xbb, 0xcc, 0x40, 0xe0, 0xa8, 0x09, 0xc4, 0xc0]);
const IID_USER_MSA_TOKEN: Guid =
    guid(0x1bf2f8c5, 0xd507, 0x4e52, [0xbb, 0x05, 0xf7, 0x26, 0xd0, 0xe7, 0x11, 0x61]);
const IID_USER_STORE_USER: Guid =
    guid(0x079415e3, 0x6727, 0x437f, [0x8e, 0x9d, 0x8f, 0x8f, 0x9b, 0x24, 0x39, 0xf7]);
const IID_USER_PLATFORM: Guid =
    guid(0x26f3c674, 0xa2fe, 0x44fa, [0xb6, 0xc4, 0xa3, 0x23, 0xbc, 0x94, 0xff, 0x53]);
const IID_USER_SIGN_OUT: Guid =
    guid(0x5131d685, 0x4394, 0x4ee6, [0x8c, 0x18, 0xbf, 0xb5, 0xd4, 0xae, 0xf1, 0xff]);
/// Separate small XUser interface carrying only `XUserGetGamertag` at slot 3.
pub const IID_USER_GAMERTAG: Guid =
    guid(0xcef4fac0, 0x7676, 0x4a94, [0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74]);
pub const PROVIDER_PERSISTENT_LOCAL_STORAGE: Guid =
    guid(0xf4faf4d4, 0x2d04, 0x4fce, [0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84]);
pub const IID_PERSISTENT_LOCAL_STORAGE: Guid =
    guid(0x41a4e10c, 0x5a7e, 0x41d9, [0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6]);
pub const PROVIDER_SYSTEM: Guid =
    guid(0xe349bd1a, 0xfc20, 0x4e40, [0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f]);
pub const IID_SYSTEM: Guid =
    guid(0x1861cf2e, 0xe18b, 0x4834, [0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf]);
pub const PROVIDER_PACKAGE: Guid =
    guid(0xaf406016, 0xe850, 0x4aa8, [0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e]);
pub const IID_PACKAGE: Guid =
    guid(0xe2a4734b, 0x2f4a, 0x456d, [0xaa, 0x8f, 0xd0, 0x65, 0xe0, 0x4f, 0xb2, 0x09]);
pub const IID_PACKAGE_ALT: Guid =
    guid(0x0b9d556e, 0xab70, 0x43f4, [0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40]);
pub const PROVIDER_GAME: Guid =
    guid(0x973a344e, 0x24bf, 0x4d0f, [0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29]);
pub const IID_GAME: Guid =
    guid(0x2549f142, 0x6419, 0x4a06, [0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34]);
pub const PROVIDER_ERROR: Guid =
    guid(0x8ca467f7, 0x22e8, 0x4096, [0x84, 0x56, 0xbb, 0x8a, 0xa1, 0x3f, 0x79, 0xd8]);
pub const PROVIDER_GAME_SAVE: Guid =
    guid(0x704c3f58, 0xe629, 0x4cc2, [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2]);
pub const IID_GAME_SAVE: Guid =
    guid(0x1bfff3af, 0xf14a, 0x40a3, [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9]);

// ---------------------------------------------------------------------------------------------
// COM object table
// ---------------------------------------------------------------------------------------------

type Slot = *const c_void;

/// The object handed back through `QueryApiImpl`: just a vtable pointer, like any COM object.
#[repr(C)]
struct ApiObject {
    vtbl: *const Slot,
}

struct Interface {
    name: &'static str,
    provider: Guid,
    iids: &'static [Guid],
    object: Box<ApiObject>,
    _slots: Box<[Slot]>,
}

// SAFETY: interfaces are built once, never mutated, and only hold pointers to code and to their
// own boxed vtable.
unsafe impl Send for Interface {}
unsafe impl Sync for Interface {}

impl Interface {
    fn new(
        name: &'static str,
        provider: Guid,
        iids: &'static [Guid],
        slot_count: usize,
        entries: &[(usize, Slot)],
    ) -> Self {
        let mut slots = vec![not_implemented as Slot; slot_count].into_boxed_slice();
        slots[0] = obj_query_interface as Slot;
        slots[1] = obj_add_ref as Slot;
        slots[2] = obj_release as Slot;
        let mut implemented = vec![false; slot_count];
        for &(index, f) in entries {
            debug_assert!(index >= 3 && index < slot_count, "{name}: slot {index} out of range");
            slots[index] = f;
            implemented[index] = true;
        }
        // Every API slot goes through a counting trampoline, so the boot trace shows which
        // slots of which provider the title used and which of those are unimplemented fillers.
        for index in 3..slot_count {
            let label = slot_label(name, &provider, index, implemented[index]);
            slots[index] = crate::callstats::counted(&label, slots[index] as usize) as Slot;
        }
        let object = Box::new(ApiObject { vtbl: slots.as_ptr() });
        Self { name, provider, iids, object, _slots: slots }
    }

    fn object_ptr(&self) -> *mut c_void {
        &*self.object as *const ApiObject as *mut c_void
    }

    fn answers(&self, iid: &Guid) -> bool {
        *iid == IID_IUNKNOWN || self.iids.contains(iid)
    }
}

fn interfaces() -> &'static [Interface] {
    static TABLE: OnceLock<Vec<Interface>> = OnceLock::new();
    TABLE.get_or_init(|| {
        vec![
            task_queue_interface(),
            user_interface(),
            user_gamertag_interface(),
            networking_interface(),
            pls_interface(),
            system_interface(),
            package_interface(),
            game_interface(),
            error_interface(),
            game_save_interface(),
            store_interface(),
        ]
    })
}

fn find_interface(provider: &Guid, iid: &Guid) -> Option<&'static Interface> {
    interfaces().iter().find(|i| i.provider == *provider && i.iids.contains(iid))
}

/// Call-count label of one provider vtable slot, e.g.
/// `xgrt {704c3f58} Hamlet XGameSave provider (isolated local store) slot 04 (+0x20)`.
/// Unimplemented fillers carry a `NOT IMPLEMENTED` suffix.
fn slot_label(name: &str, provider: &Guid, index: usize, implemented: bool) -> String {
    let suffix = if implemented { "" } else { " NOT IMPLEMENTED (E_NOTIMPL)" };
    format!("xgrt {{{:08x}}} {name} slot {index:02} (+0x{:x}){suffix}", provider.data1, index * 8)
}

type QueryKey = ([u8; 16], [u8; 16]);

fn guid_bytes(g: &Guid) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&g.data1.to_le_bytes());
    b[4..6].copy_from_slice(&g.data2.to_le_bytes());
    b[6..8].copy_from_slice(&g.data3.to_le_bytes());
    b[8..16].copy_from_slice(&g.data4);
    b
}

fn guid_from_bytes(b: &[u8; 16]) -> Guid {
    guid(
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u16::from_le_bytes([b[4], b[5]]),
        u16::from_le_bytes([b[6], b[7]]),
        [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
    )
}

/// How often each `(provider, iid)` pair was queried, with the outcome it got.
fn query_counters() -> &'static Mutex<HashMap<QueryKey, (u64, &'static str)>> {
    static COUNTS: OnceLock<Mutex<HashMap<QueryKey, (u64, &'static str)>>> = OnceLock::new();
    COUNTS.get_or_init(Default::default)
}

/// Snapshot of `QueryApiImpl` call counts per `(provider, iid)` and outcome.
pub fn query_counts() -> BTreeMap<String, u64> {
    lock(query_counters())
        .iter()
        .map(|((provider, iid), (n, outcome))| {
            (
                format!(
                    "QueryApiImpl provider={} iid={} -> {outcome}",
                    guid_from_bytes(provider).to_braced_string(),
                    guid_from_bytes(iid).to_braced_string()
                ),
                *n,
            )
        })
        .collect()
}

/// `xgameruntime.dll!QueryApiImpl(provider, iid, out)`. Every thunk call goes through here, so
/// each distinct `(provider, iid)` outcome is logged once and counted after that.
pub unsafe extern "system" fn query_api_impl(
    provider: *const Guid,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    if provider.is_null() || iid.is_null() {
        return E_INVALIDARG;
    }
    let (provider, iid) = unsafe { (provider.read_unaligned(), iid.read_unaligned()) };
    let found = find_interface(&provider, &iid);
    let outcome = found.map_or("E_NOINTERFACE (unknown provider/iid)", |i| i.name);
    let first = {
        let mut counts = lock(query_counters());
        let entry = counts.entry((guid_bytes(&provider), guid_bytes(&iid))).or_insert((0, outcome));
        entry.0 += 1;
        entry.0 == 1
    };
    if first {
        crate::boot::record_dynamic_load(format!(
            "QueryApiImpl(provider={}, iid={}) -> {outcome}",
            provider.to_braced_string(),
            iid.to_braced_string()
        ));
    }
    match found {
        Some(interface) => {
            unsafe { *out = interface.object_ptr() };
            S_OK
        }
        None => E_NOINTERFACE,
    }
}

unsafe extern "system" fn obj_query_interface(
    this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    if iid.is_null() {
        return E_INVALIDARG;
    }
    let iid = unsafe { iid.read_unaligned() };
    let owner = interfaces().iter().find(|i| i.object_ptr() == this);
    match owner {
        Some(i) if i.answers(&iid) => {
            unsafe { *out = this };
            S_OK
        }
        _ => E_NOINTERFACE,
    }
}

/// Provider objects are process-lifetime singletons, so reference counting is a no-op.
unsafe extern "system" fn obj_add_ref(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn obj_release(_this: *mut c_void) -> u32 {
    1
}

/// Filler for slots Hamlet does not implement. Safe for any arity under the x64 convention.
unsafe extern "system" fn not_implemented() -> i32 {
    E_NOTIMPL
}

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn next_token() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Opaque handle values for queues, ports, monitors and mounts. Never dereferenced by callers.
fn next_handle_value() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0x0000_4858_0000_0010);
    NEXT.fetch_add(0x10, Ordering::Relaxed)
}

unsafe fn write_out<T>(out: *mut T, value: T) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write_unaligned(value) };
    S_OK
}

/// Copy `text` plus a NUL terminator into a caller buffer, reporting the size needed.
unsafe fn write_cstr(text: &str, size: usize, buffer: *mut u8, used: *mut usize) -> i32 {
    let needed = text.len() + 1;
    if !used.is_null() {
        unsafe { used.write_unaligned(needed) };
    }
    if buffer.is_null() || size < needed {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), buffer, text.len());
        *buffer.add(text.len()) = 0;
    }
    S_OK
}

/// Issue a registration token (callbacks registered this way are accepted but never fire, since
/// nothing about the offline user, network or package ever changes).
unsafe fn register_inert(token: *mut u64) -> i32 {
    unsafe { write_out(token, next_token()) }
}

// ---------------------------------------------------------------------------------------------
// Thread pool
// ---------------------------------------------------------------------------------------------

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Elastic worker pool: grows whenever work arrives and no worker is idle, so a callback that
/// blocks on another callback cannot starve the queue.
struct ThreadPool {
    sender: Mutex<mpsc::Sender<Job>>,
    receiver: Arc<Mutex<mpsc::Receiver<Job>>>,
    idle: Arc<AtomicUsize>,
    workers: AtomicUsize,
}

const POOL_MIN_WORKERS: usize = 2;
const POOL_MAX_WORKERS: usize = 64;

impl ThreadPool {
    fn new() -> Self {
        let (sender, receiver) = mpsc::channel();
        let pool = Self {
            sender: Mutex::new(sender),
            receiver: Arc::new(Mutex::new(receiver)),
            idle: Arc::new(AtomicUsize::new(0)),
            workers: AtomicUsize::new(0),
        };
        for _ in 0..POOL_MIN_WORKERS {
            pool.add_worker();
        }
        pool
    }

    fn add_worker(&self) {
        let n = self.workers.fetch_add(1, Ordering::SeqCst);
        if n >= POOL_MAX_WORKERS {
            self.workers.fetch_sub(1, Ordering::SeqCst);
            return;
        }
        let receiver = Arc::clone(&self.receiver);
        let idle = Arc::clone(&self.idle);
        let spawned = std::thread::Builder::new()
            .name(format!("hamlet-xtq-{n}"))
            .spawn(move || {
                loop {
                    idle.fetch_add(1, Ordering::SeqCst);
                    let job = lock(&receiver).recv();
                    idle.fetch_sub(1, Ordering::SeqCst);
                    match job {
                        Ok(job) => {
                            let _ = catch_unwind(AssertUnwindSafe(job));
                        }
                        Err(_) => break,
                    }
                }
            });
        if spawned.is_err() {
            self.workers.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn spawn(&self, job: Job) {
        let _ = lock(&self.sender).send(job);
        if self.idle.load(Ordering::SeqCst) == 0 {
            self.add_worker();
        }
    }
}

fn pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(ThreadPool::new)
}

// ---------------------------------------------------------------------------------------------
// Timer (delayed callbacks, delayed XAsyncSchedule)
// ---------------------------------------------------------------------------------------------

struct Timer {
    jobs: Mutex<BTreeMap<(Instant, u64), Job>>,
    wake: Condvar,
}

fn timer() -> &'static Timer {
    static TIMER: OnceLock<Timer> = OnceLock::new();
    static STARTED: AtomicBool = AtomicBool::new(false);
    let t = TIMER.get_or_init(|| Timer { jobs: Mutex::new(BTreeMap::new()), wake: Condvar::new() });
    if !STARTED.swap(true, Ordering::SeqCst) {
        let _ = std::thread::Builder::new().name("hamlet-xtq-timer".into()).spawn(timer_loop);
    }
    t
}

fn timer_loop() {
    let t = timer();
    let mut jobs = lock(&t.jobs);
    loop {
        let next = jobs.keys().next().copied();
        match next {
            None => jobs = t.wake.wait(jobs).unwrap_or_else(|p| p.into_inner()),
            Some(key) => {
                let now = Instant::now();
                if key.0 <= now {
                    let job = jobs.remove(&key);
                    drop(jobs);
                    if let Some(job) = job {
                        pool().spawn(job);
                    }
                    jobs = lock(&t.jobs);
                } else {
                    jobs = t
                        .wake
                        .wait_timeout(jobs, key.0 - now)
                        .map(|(g, _)| g)
                        .unwrap_or_else(|p| p.into_inner().0);
                }
            }
        }
    }
}

fn run_after(delay: Duration, job: Job) {
    let t = timer();
    lock(&t.jobs).insert((Instant::now() + delay, next_token()), job);
    t.wake.notify_one();
}

// ---------------------------------------------------------------------------------------------
// XTaskQueue
// ---------------------------------------------------------------------------------------------

type TaskQueueCallback = unsafe extern "system" fn(context: *mut c_void, canceled: bool);
type TaskQueueTerminatedCallback = unsafe extern "system" fn(context: *mut c_void);
type TaskQueueMonitorCallback = unsafe extern "system" fn(context: *mut c_void, queue: usize, port: u32);

const PORT_WORK: u32 = 0;
const PORT_COMPLETION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DispatchMode {
    Manual,
    ThreadPool,
    SerializedThreadPool,
    Immediate,
}

impl DispatchMode {
    fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Manual),
            1 => Some(Self::ThreadPool),
            2 => Some(Self::SerializedThreadPool),
            3 => Some(Self::Immediate),
            _ => None,
        }
    }
}

/// One unit of queued work: a guest callback or an internal continuation (async machinery).
enum Task {
    Guest { context: usize, callback: TaskQueueCallback },
    Host(Box<dyn FnOnce(bool) + Send + 'static>),
}

impl Task {
    fn run(self, canceled: bool) {
        match self {
            Task::Guest { context, callback } => unsafe { callback(context as *mut c_void, canceled) },
            Task::Host(f) => {
                let _ = catch_unwind(AssertUnwindSafe(move || f(canceled)));
            }
        }
    }
}

#[derive(Default)]
struct PortState {
    pending: VecDeque<Task>,
    in_flight: usize,
    serial_running: bool,
}

struct Port {
    handle: usize,
    mode: DispatchMode,
    state: Mutex<PortState>,
    ready: Condvar,
    idle: Condvar,
}

fn port_registry() -> &'static Mutex<HashMap<usize, Weak<Port>>> {
    static PORTS: OnceLock<Mutex<HashMap<usize, Weak<Port>>>> = OnceLock::new();
    PORTS.get_or_init(Default::default)
}

impl Port {
    fn new(mode: DispatchMode) -> Arc<Self> {
        let port = Arc::new(Self {
            handle: next_handle_value(),
            mode,
            state: Mutex::new(PortState::default()),
            ready: Condvar::new(),
            idle: Condvar::new(),
        });
        lock(port_registry()).insert(port.handle, Arc::downgrade(&port));
        port
    }

    fn from_handle(handle: usize) -> Option<Arc<Self>> {
        let weak = lock(port_registry()).get(&handle).cloned();
        weak.and_then(|w| w.upgrade())
    }

    fn finish_one(&self) {
        let mut st = lock(&self.state);
        st.in_flight -= 1;
        if st.in_flight == 0 && !st.serial_running {
            self.idle.notify_all();
        }
    }

    fn submit(self: &Arc<Self>, task: Task) {
        match self.mode {
            DispatchMode::Immediate => {
                lock(&self.state).in_flight += 1;
                task.run(false);
                self.finish_one();
            }
            DispatchMode::ThreadPool => {
                lock(&self.state).in_flight += 1;
                let port = Arc::clone(self);
                pool().spawn(Box::new(move || {
                    task.run(false);
                    port.finish_one();
                }));
            }
            DispatchMode::SerializedThreadPool => {
                let start = {
                    let mut st = lock(&self.state);
                    st.pending.push_back(task);
                    !std::mem::replace(&mut st.serial_running, true)
                };
                if start {
                    let port = Arc::clone(self);
                    pool().spawn(Box::new(move || port.drain_serial()));
                }
            }
            DispatchMode::Manual => {
                lock(&self.state).pending.push_back(task);
                self.ready.notify_one();
            }
        }
    }

    fn drain_serial(&self) {
        loop {
            let next = {
                let mut st = lock(&self.state);
                match st.pending.pop_front() {
                    Some(t) => {
                        st.in_flight += 1;
                        Some(t)
                    }
                    None => {
                        st.serial_running = false;
                        if st.in_flight == 0 {
                            self.idle.notify_all();
                        }
                        None
                    }
                }
            };
            match next {
                Some(task) => {
                    task.run(false);
                    self.finish_one();
                }
                None => return,
            }
        }
    }

    /// Run one pending callback of a manual port, waiting up to `timeout_ms` for one to arrive.
    fn dispatch(&self, timeout_ms: u32) -> bool {
        if self.mode != DispatchMode::Manual {
            return false;
        }
        let deadline = (timeout_ms != INFINITE)
            .then(|| Instant::now() + Duration::from_millis(u64::from(timeout_ms)));
        let mut st = lock(&self.state);
        let task = loop {
            if let Some(t) = st.pending.pop_front() {
                break t;
            }
            match deadline {
                None => st = self.ready.wait(st).unwrap_or_else(|p| p.into_inner()),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return false;
                    }
                    st = self
                        .ready
                        .wait_timeout(st, d - now)
                        .map(|(g, _)| g)
                        .unwrap_or_else(|p| p.into_inner().0);
                }
            }
        };
        st.in_flight += 1;
        drop(st);
        task.run(false);
        self.finish_one();
        true
    }

    /// Hand every not-yet-started callback back with `canceled = true`.
    fn cancel_pending(&self) {
        let drained: Vec<Task> = lock(&self.state).pending.drain(..).collect();
        for task in drained {
            task.run(true);
        }
    }

    fn wait_idle(&self) {
        let mut st = lock(&self.state);
        while st.in_flight > 0 || st.serial_running {
            st = self.idle.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }
}

struct Monitor {
    token: u64,
    context: usize,
    callback: TaskQueueMonitorCallback,
    queue_handle: usize,
}

struct Queue {
    work: Arc<Port>,
    completion: Arc<Port>,
    owns_ports: bool,
    terminated: AtomicBool,
    monitors: Mutex<Vec<Monitor>>,
}

impl Queue {
    fn new(work: DispatchMode, completion: DispatchMode) -> Arc<Self> {
        Arc::new(Self {
            work: Port::new(work),
            completion: Port::new(completion),
            owns_ports: true,
            terminated: AtomicBool::new(false),
            monitors: Mutex::new(Vec::new()),
        })
    }

    fn port(&self, port: u32) -> Option<&Arc<Port>> {
        match port {
            PORT_WORK => Some(&self.work),
            PORT_COMPLETION => Some(&self.completion),
            _ => None,
        }
    }

    fn submit(&self, port: u32, task: Task) -> i32 {
        if self.terminated.load(Ordering::SeqCst) {
            return E_ABORT;
        }
        let Some(p) = self.port(port) else {
            return E_INVALIDARG;
        };
        p.submit(task);
        let monitors: Vec<(usize, TaskQueueMonitorCallback, usize)> = lock(&self.monitors)
            .iter()
            .map(|m| (m.context, m.callback, m.queue_handle))
            .collect();
        for (context, callback, handle) in monitors {
            unsafe { callback(context as *mut c_void, handle, port) };
        }
        S_OK
    }
}

fn queue_registry() -> &'static Mutex<HashMap<usize, Arc<Queue>>> {
    static QUEUES: OnceLock<Mutex<HashMap<usize, Arc<Queue>>>> = OnceLock::new();
    QUEUES.get_or_init(Default::default)
}

fn open_handle(queue: Arc<Queue>) -> usize {
    let handle = next_handle_value();
    lock(queue_registry()).insert(handle, queue);
    handle
}

/// Process-default queue: `None` until first use, `Some(None)` if the title cleared it.
fn process_queue_slot() -> &'static Mutex<Option<Option<Arc<Queue>>>> {
    static SLOT: OnceLock<Mutex<Option<Option<Arc<Queue>>>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn process_queue() -> Option<Arc<Queue>> {
    lock(process_queue_slot())
        .get_or_insert_with(|| Some(Queue::new(DispatchMode::ThreadPool, DispatchMode::ThreadPool)))
        .clone()
}

/// Resolve a guest queue handle; null means the process-default queue.
fn resolve_queue(handle: usize) -> Option<Arc<Queue>> {
    if handle == 0 {
        process_queue()
    } else {
        lock(queue_registry()).get(&handle).cloned()
    }
}

unsafe extern "system" fn tq_create(
    _this: *mut c_void,
    work_mode: u32,
    completion_mode: u32,
    out: *mut usize,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let (Some(work), Some(completion)) =
        (DispatchMode::from_raw(work_mode), DispatchMode::from_raw(completion_mode))
    else {
        return E_INVALIDARG;
    };
    unsafe { write_out(out, open_handle(Queue::new(work, completion))) }
}

unsafe extern "system" fn tq_create_composite(
    _this: *mut c_void,
    work_port: usize,
    completion_port: usize,
    out: *mut usize,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let (Some(work), Some(completion)) = (Port::from_handle(work_port), Port::from_handle(completion_port))
    else {
        return E_INVALIDARG;
    };
    let queue = Arc::new(Queue {
        work,
        completion,
        owns_ports: false,
        terminated: AtomicBool::new(false),
        monitors: Mutex::new(Vec::new()),
    });
    unsafe { write_out(out, open_handle(queue)) }
}

unsafe extern "system" fn tq_get_port(_this: *mut c_void, queue: usize, port: u32, out: *mut usize) -> i32 {
    let Some(q) = resolve_queue(queue) else {
        return E_INVALIDARG;
    };
    match q.port(port) {
        Some(p) => unsafe { write_out(out, p.handle) },
        None => E_INVALIDARG,
    }
}

unsafe extern "system" fn tq_duplicate_handle(_this: *mut c_void, queue: usize, out: *mut usize) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    match resolve_queue(queue) {
        Some(q) => unsafe { write_out(out, open_handle(q)) },
        None => E_INVALIDARG,
    }
}

unsafe extern "system" fn tq_dispatch(_this: *mut c_void, queue: usize, port: u32, timeout_ms: u32) -> bool {
    resolve_queue(queue)
        .and_then(|q| q.port(port).cloned())
        .is_some_and(|p| p.dispatch(timeout_ms))
}

unsafe extern "system" fn tq_close_handle(_this: *mut c_void, queue: usize) {
    let removed = lock(queue_registry()).remove(&queue);
    drop(removed);
}

unsafe extern "system" fn tq_submit_callback(
    _this: *mut c_void,
    queue: usize,
    port: u32,
    context: *mut c_void,
    callback: Option<TaskQueueCallback>,
) -> i32 {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    match resolve_queue(queue) {
        Some(q) => q.submit(port, Task::Guest { context: context as usize, callback }),
        None => E_INVALIDARG,
    }
}

unsafe extern "system" fn tq_submit_delayed_callback(
    _this: *mut c_void,
    queue: usize,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<TaskQueueCallback>,
) -> i32 {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let Some(q) = resolve_queue(queue) else {
        return E_INVALIDARG;
    };
    if q.port(port).is_none() {
        return E_INVALIDARG;
    }
    if q.terminated.load(Ordering::SeqCst) {
        return E_ABORT;
    }
    if delay_ms == 0 {
        return q.submit(port, Task::Guest { context: context as usize, callback });
    }
    let context = context as usize;
    run_after(
        Duration::from_millis(u64::from(delay_ms)),
        Box::new(move || {
            if q.submit(port, Task::Guest { context, callback }) != S_OK {
                // Queue terminated while the timer was pending: deliver as canceled.
                unsafe { callback(context as *mut c_void, true) };
            }
        }),
    );
    S_OK
}

struct Waiter {
    queue: Arc<Queue>,
    port: u32,
    context: usize,
    callback: TaskQueueCallback,
}

struct WaiterRegistration {
    wait_object: usize,
    waiter: usize,
}

fn waiter_registry() -> &'static Mutex<HashMap<u64, WaiterRegistration>> {
    static WAITERS: OnceLock<Mutex<HashMap<u64, WaiterRegistration>>> = OnceLock::new();
    WAITERS.get_or_init(Default::default)
}

unsafe extern "system" fn waiter_signaled(param: *mut c_void, _timed_out: u8) {
    let w = unsafe { &*(param as *const Waiter) };
    let _ = w.queue.submit(w.port, Task::Guest { context: w.context, callback: w.callback });
}

/// Waiters fire once, when the handle is first signaled.
unsafe extern "system" fn tq_register_waiter(
    _this: *mut c_void,
    queue: usize,
    port: u32,
    wait_handle: HANDLE,
    context: *mut c_void,
    callback: Option<TaskQueueCallback>,
    token: *mut u64,
) -> i32 {
    let (Some(callback), false) = (callback, token.is_null()) else {
        return E_INVALIDARG;
    };
    let Some(q) = resolve_queue(queue) else {
        return E_INVALIDARG;
    };
    if q.port(port).is_none() || wait_handle.is_null() {
        return E_INVALIDARG;
    }
    let waiter = Box::into_raw(Box::new(Waiter { queue: q, port, context: context as usize, callback }));
    let mut wait_object: HANDLE = std::ptr::null_mut();
    let ok = unsafe {
        RegisterWaitForSingleObject(
            &mut wait_object,
            wait_handle,
            Some(waiter_signaled),
            waiter as *const c_void,
            INFINITE,
            WT_EXECUTEONLYONCE,
        )
    };
    if ok == 0 {
        drop(unsafe { Box::from_raw(waiter) });
        return E_FAIL;
    }
    let id = next_token();
    lock(waiter_registry())
        .insert(id, WaiterRegistration { wait_object: wait_object as usize, waiter: waiter as usize });
    unsafe { write_out(token, id) }
}

unsafe extern "system" fn tq_unregister_waiter(_this: *mut c_void, _queue: usize, token: u64) {
    let reg = lock(waiter_registry()).remove(&token);
    if let Some(reg) = reg {
        // INVALID_HANDLE_VALUE: block until any in-progress callback has returned.
        unsafe { UnregisterWaitEx(reg.wait_object as HANDLE, INVALID_HANDLE_VALUE) };
        drop(unsafe { Box::from_raw(reg.waiter as *mut Waiter) });
    }
}

unsafe extern "system" fn tq_terminate(
    _this: *mut c_void,
    queue: usize,
    wait: bool,
    context: *mut c_void,
    callback: Option<TaskQueueTerminatedCallback>,
) -> i32 {
    let Some(q) = resolve_queue(queue) else {
        return E_INVALIDARG;
    };
    q.terminated.store(true, Ordering::SeqCst);
    let ports: Vec<Arc<Port>> = if q.owns_ports {
        vec![Arc::clone(&q.work), Arc::clone(&q.completion)]
    } else {
        Vec::new()
    };
    for p in &ports {
        p.cancel_pending();
    }
    let context = context as usize;
    let finish = move || {
        for p in &ports {
            p.wait_idle();
        }
        if let Some(cb) = callback {
            unsafe { cb(context as *mut c_void) };
        }
    };
    if wait {
        finish();
    } else {
        pool().spawn(Box::new(finish));
    }
    S_OK
}

unsafe extern "system" fn tq_register_monitor(
    _this: *mut c_void,
    queue: usize,
    context: *mut c_void,
    callback: Option<TaskQueueMonitorCallback>,
    token: *mut u64,
) -> i32 {
    let (Some(callback), false) = (callback, token.is_null()) else {
        return E_INVALIDARG;
    };
    let Some(q) = resolve_queue(queue) else {
        return E_INVALIDARG;
    };
    let id = next_token();
    lock(&q.monitors).push(Monitor { token: id, context: context as usize, callback, queue_handle: queue });
    unsafe { write_out(token, id) }
}

unsafe extern "system" fn tq_unregister_monitor(_this: *mut c_void, queue: usize, token: u64) {
    if let Some(q) = resolve_queue(queue) {
        lock(&q.monitors).retain(|m| m.token != token);
    }
}

unsafe extern "system" fn tq_get_current_process_task_queue(_this: *mut c_void, out: *mut usize) -> bool {
    if out.is_null() {
        return false;
    }
    match process_queue() {
        Some(q) => {
            unsafe { out.write_unaligned(open_handle(q)) };
            true
        }
        None => {
            unsafe { out.write_unaligned(0) };
            false
        }
    }
}

unsafe extern "system" fn tq_set_current_process_task_queue(_this: *mut c_void, queue: usize) {
    let resolved = if queue == 0 { None } else { lock(queue_registry()).get(&queue).cloned() };
    if queue != 0 && resolved.is_none() {
        return;
    }
    *lock(process_queue_slot()) = Some(resolved);
}

// ----- XThread ------------------------------------------------------------------------------

thread_local! {
    static TIME_SENSITIVE: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "system" fn thread_set_time_sensitive(_this: *mut c_void, value: bool) -> i32 {
    TIME_SENSITIVE.with(|c| c.set(value));
    S_OK
}

unsafe extern "system" fn thread_verify_not_time_sensitive(_this: *mut c_void) -> i32 {
    S_OK
}

/// Every thunk calls this first; it must stay cheap and silent.
unsafe extern "system" fn thread_assert_not_time_sensitive(_this: *mut c_void) {}

unsafe extern "system" fn thread_is_time_sensitive(_this: *mut c_void) -> bool {
    TIME_SENSITIVE.with(|c| c.get())
}

// ---------------------------------------------------------------------------------------------
// XAsync
// ---------------------------------------------------------------------------------------------

pub type XAsyncCompletionRoutine = unsafe extern "system" fn(block: *mut XAsyncBlock);
pub type XAsyncProvider = unsafe extern "system" fn(op: u32, data: *const XAsyncProviderData) -> i32;
pub type XAsyncWork = unsafe extern "system" fn(block: *mut XAsyncBlock) -> i32;

/// Caller-owned async block. `internal` is Hamlet's to use: a status cache that outlives the
/// in-flight operation record.
#[repr(C)]
pub struct XAsyncBlock {
    pub queue: usize,
    pub context: *mut c_void,
    pub callback: Option<XAsyncCompletionRoutine>,
    pub internal: [u8; 32],
}

#[repr(C)]
pub struct XAsyncProviderData {
    pub async_block: *mut XAsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

pub const ASYNC_OP_BEGIN: u32 = 0;
pub const ASYNC_OP_DO_WORK: u32 = 1;
pub const ASYNC_OP_GET_RESULT: u32 = 2;
pub const ASYNC_OP_CANCEL: u32 = 3;
pub const ASYNC_OP_CLEANUP: u32 = 4;

const BLOCK_MAGIC: u32 = 0x4241_5848; // "HXAB"

/// Status cache inside `XAsyncBlock::internal`: [0..4] magic, [4..8] status, [8..16] size.
struct BlockCache(*mut XAsyncBlock);

impl BlockCache {
    fn base(&self) -> *mut u8 {
        unsafe { std::ptr::addr_of_mut!((*self.0).internal) as *mut u8 }
    }
    fn magic(&self) -> &AtomicU32 {
        unsafe { &*(self.base() as *const AtomicU32) }
    }
    fn status(&self) -> &AtomicI32 {
        unsafe { &*(self.base().add(4) as *const AtomicI32) }
    }
    fn size(&self) -> &AtomicU64 {
        unsafe { &*(self.base().add(8) as *const AtomicU64) }
    }
    fn store(&self, status: i32, size: usize) {
        self.size().store(size as u64, Ordering::SeqCst);
        self.status().store(status, Ordering::SeqCst);
        self.magic().store(BLOCK_MAGIC, Ordering::SeqCst);
    }
    fn load(&self) -> Option<(i32, usize)> {
        (self.magic().load(Ordering::SeqCst) == BLOCK_MAGIC).then(|| {
            (self.status().load(Ordering::SeqCst), self.size().load(Ordering::SeqCst) as usize)
        })
    }
}

struct OpState {
    status: i32,
    required: usize,
    /// Completion callback has been delivered (or there was none).
    finished: bool,
    /// Thread currently executing the completion callback, if any.
    callback_thread: Option<std::thread::ThreadId>,
    /// Provider `Cleanup` has run.
    cleaned: bool,
}

struct AsyncOp {
    block: usize,
    queue: Arc<Queue>,
    provider: XAsyncProvider,
    context: usize,
    identity: usize,
    state: Mutex<OpState>,
    done: Condvar,
}

// SAFETY: the raw block/context values are opaque guest addresses passed back to guest code.
unsafe impl Send for AsyncOp {}
unsafe impl Sync for AsyncOp {}

impl AsyncOp {
    fn call_provider(&self, op: u32, buffer_size: usize, buffer: *mut c_void) -> i32 {
        let data = XAsyncProviderData {
            async_block: self.block as *mut XAsyncBlock,
            buffer_size,
            buffer,
            context: self.context as *mut c_void,
        };
        unsafe { (self.provider)(op, &data) }
    }
}

fn op_registry() -> &'static Mutex<HashMap<usize, Arc<AsyncOp>>> {
    static OPS: OnceLock<Mutex<HashMap<usize, Arc<AsyncOp>>>> = OnceLock::new();
    OPS.get_or_init(Default::default)
}

fn find_op(block: *mut XAsyncBlock) -> Option<Arc<AsyncOp>> {
    lock(op_registry()).get(&(block as usize)).cloned()
}

/// Drop the in-flight record once the callback is delivered and the provider cleaned up.
fn retire_if_done(op: &Arc<AsyncOp>) {
    let done = {
        let st = lock(&op.state);
        st.finished && st.cleaned
    };
    if done {
        let mut ops = lock(op_registry());
        if ops.get(&op.block).is_some_and(|cur| Arc::ptr_eq(cur, op)) {
            ops.remove(&op.block);
        }
    }
}

fn cleanup_op(op: &Arc<AsyncOp>) {
    let first = !std::mem::replace(&mut lock(&op.state).cleaned, true);
    if first {
        op.call_provider(ASYNC_OP_CLEANUP, 0, std::ptr::null_mut());
    }
    retire_if_done(op);
}

fn mark_finished(op: &Arc<AsyncOp>) {
    {
        let mut st = lock(&op.state);
        st.callback_thread = None;
        st.finished = true;
    }
    op.done.notify_all();
    retire_if_done(op);
}

fn complete_op(op: &Arc<AsyncOp>, result: i32, required: usize) {
    if result == E_PENDING {
        return;
    }
    let required = if result >= 0 { required } else { 0 };
    {
        let mut st = lock(&op.state);
        if st.status != E_PENDING {
            return;
        }
        st.status = result;
        st.required = required;
    }
    op.done.notify_all();
    let block = op.block as *mut XAsyncBlock;
    BlockCache(block).store(result, required);
    // Nothing left to hand back: release provider resources now.
    if result < 0 || required == 0 {
        cleanup_op(op);
    }
    // Read the routine before posting; the block may be freed by the callback itself, so it is
    // never touched again after delivery.
    let routine = unsafe { (*block).callback };
    match routine {
        Some(routine) => {
            let op_for_task = Arc::clone(op);
            let task = Task::Host(Box::new(move |_canceled| {
                lock(&op_for_task.state).callback_thread = Some(std::thread::current().id());
                unsafe { routine(op_for_task.block as *mut XAsyncBlock) };
                mark_finished(&op_for_task);
            }));
            if op.queue.submit(PORT_COMPLETION, task) != S_OK {
                // Queue terminated: deliver inline so waiters are not stranded.
                lock(&op.state).callback_thread = Some(std::thread::current().id());
                unsafe { routine(block) };
                mark_finished(op);
            }
        }
        None => mark_finished(op),
    }
}

fn run_do_work(op: &Arc<AsyncOp>) {
    if lock(&op.state).status != E_PENDING {
        return;
    }
    let hr = op.call_provider(ASYNC_OP_DO_WORK, 0, std::ptr::null_mut());
    if hr != E_PENDING {
        complete_op(op, hr, 0);
    }
}

/// Begin an async operation. Returns the HRESULT and whether the provider was ever invoked
/// (if it was, its `Cleanup` has already run on failure).
fn begin_op(
    block: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    provider: Option<XAsyncProvider>,
) -> (i32, bool) {
    let Some(provider) = provider else {
        return (E_INVALIDARG, false);
    };
    if block.is_null() {
        return (E_INVALIDARG, false);
    }
    let Some(queue) = resolve_queue(unsafe { (*block).queue }) else {
        return (E_INVALIDARG, false);
    };
    let op = Arc::new(AsyncOp {
        block: block as usize,
        queue,
        provider,
        context: context as usize,
        identity: identity as usize,
        state: Mutex::new(OpState {
            status: E_PENDING,
            required: 0,
            finished: false,
            callback_thread: None,
            cleaned: false,
        }),
        done: Condvar::new(),
    });
    BlockCache(block).store(E_PENDING, 0);
    lock(op_registry()).insert(block as usize, Arc::clone(&op));
    let hr = op.call_provider(ASYNC_OP_BEGIN, 0, std::ptr::null_mut());
    if hr < 0 {
        {
            let mut st = lock(&op.state);
            st.status = hr;
            st.finished = true;
        }
        BlockCache(block).store(hr, 0);
        cleanup_op(&op);
        op.done.notify_all();
        return (hr, true);
    }
    (S_OK, true)
}

pub unsafe extern "system" fn xasync_begin(
    block: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<XAsyncProvider>,
) -> i32 {
    begin_op(block, context, identity, provider).0
}

pub unsafe extern "system" fn xasync_schedule(block: *mut XAsyncBlock, delay_ms: u32) -> i32 {
    let Some(op) = find_op(block) else {
        return E_INVALIDARG;
    };
    if lock(&op.state).status != E_PENDING {
        return E_ILLEGAL_METHOD_CALL;
    }
    let work_op = Arc::clone(&op);
    let make_task = move || {
        Task::Host(Box::new(move |canceled| {
            if canceled {
                complete_op(&work_op, E_ABORT, 0);
            } else {
                run_do_work(&work_op);
            }
        }))
    };
    if delay_ms == 0 {
        return op.queue.submit(PORT_WORK, make_task());
    }
    if op.queue.terminated.load(Ordering::SeqCst) {
        return E_ABORT;
    }
    let delayed_op = Arc::clone(&op);
    run_after(
        Duration::from_millis(u64::from(delay_ms)),
        Box::new(move || {
            if delayed_op.queue.submit(PORT_WORK, make_task()) != S_OK {
                complete_op(&delayed_op, E_ABORT, 0);
            }
        }),
    );
    S_OK
}

pub unsafe extern "system" fn xasync_complete(block: *mut XAsyncBlock, result: i32, required: usize) {
    if let Some(op) = find_op(block) {
        complete_op(&op, result, required);
    }
}

pub unsafe extern "system" fn xasync_get_status(block: *mut XAsyncBlock, wait: bool) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if let Some(op) = find_op(block) {
        let mut st = lock(&op.state);
        if wait {
            let me = std::thread::current().id();
            while st.status == E_PENDING
                || (!st.finished
                    && st.callback_thread != Some(me)
                    && !(op.queue.completion.mode == DispatchMode::Manual && st.callback_thread.is_none()))
            {
                st = op.done.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }
        return st.status;
    }
    BlockCache(block).load().map_or(E_INVALIDARG, |(status, _)| status)
}

pub unsafe extern "system" fn xasync_get_result_size(block: *mut XAsyncBlock, size: *mut usize) -> i32 {
    if block.is_null() || size.is_null() {
        return E_INVALIDARG;
    }
    let snapshot = match find_op(block) {
        Some(op) => {
            let st = lock(&op.state);
            Some((st.status, st.required))
        }
        None => BlockCache(block).load(),
    };
    match snapshot {
        Some((status, required)) if status >= 0 => unsafe { write_out(size, required) },
        Some((status, _)) => status,
        None => E_INVALIDARG,
    }
}

pub unsafe extern "system" fn xasync_get_result(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let set_used = |n: usize| {
        if !used.is_null() {
            unsafe { used.write_unaligned(n) };
        }
    };
    let Some(op) = find_op(block) else {
        return match BlockCache(block).load() {
            Some((status, _)) if status < 0 => status,
            Some((status, 0)) => {
                set_used(0);
                status
            }
            Some(_) => E_ILLEGAL_METHOD_CALL, // payload already retrieved
            None => E_INVALIDARG,
        };
    };
    let (status, required, cleaned) = {
        let st = lock(&op.state);
        (st.status, st.required, st.cleaned)
    };
    if status == E_PENDING {
        return E_PENDING;
    }
    if !identity.is_null() && op.identity != 0 && op.identity != identity as usize {
        return E_INVALIDARG;
    }
    if status < 0 {
        return status;
    }
    if required == 0 {
        set_used(0);
        return status;
    }
    if cleaned {
        return E_ILLEGAL_METHOD_CALL;
    }
    if buffer.is_null() || buffer_size < required {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let hr = op.call_provider(ASYNC_OP_GET_RESULT, buffer_size, buffer);
    set_used(required);
    cleanup_op(&op);
    hr
}

pub unsafe extern "system" fn xasync_cancel(block: *mut XAsyncBlock) {
    let Some(op) = find_op(block) else {
        return;
    };
    if lock(&op.state).status != E_PENDING {
        return;
    }
    op.call_provider(ASYNC_OP_CANCEL, 0, std::ptr::null_mut());
    complete_op(&op, E_ABORT, 0);
}

static RUN_IDENTITY: u8 = 0;

unsafe extern "system" fn run_provider(op: u32, data: *const XAsyncProviderData) -> i32 {
    if op != ASYNC_OP_DO_WORK {
        return S_OK;
    }
    let data = unsafe { &*data };
    let work: XAsyncWork = unsafe { std::mem::transmute::<*mut c_void, XAsyncWork>(data.context) };
    unsafe { work(data.async_block) }
}

pub unsafe extern "system" fn xasync_run(block: *mut XAsyncBlock, work: Option<XAsyncWork>) -> i32 {
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = &RUN_IDENTITY as *const u8 as *const c_void;
    let (hr, _) = begin_op(block, work as *mut c_void, identity, Some(run_provider));
    if hr < 0 {
        return hr;
    }
    let hr = unsafe { xasync_schedule(block, 0) };
    if hr < 0 {
        unsafe { xasync_complete(block, hr, 0) };
    }
    hr
}

// ----- Provider-object slot adapters (vtable takes `this` first) ---------------------------

unsafe extern "system" fn slot_async_get_status(_this: *mut c_void, block: *mut XAsyncBlock, wait: bool) -> i32 {
    unsafe { xasync_get_status(block, wait) }
}

unsafe extern "system" fn slot_async_get_result_size(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    size: *mut usize,
) -> i32 {
    unsafe { xasync_get_result_size(block, size) }
}

unsafe extern "system" fn slot_async_cancel(_this: *mut c_void, block: *mut XAsyncBlock) {
    unsafe { xasync_cancel(block) }
}

unsafe extern "system" fn slot_async_run(_this: *mut c_void, block: *mut XAsyncBlock, work: Option<XAsyncWork>) -> i32 {
    unsafe { xasync_run(block, work) }
}

unsafe extern "system" fn slot_async_begin(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    identity_name: *const u8,
    provider: Option<XAsyncProvider>,
) -> i32 {
    unsafe { xasync_begin(block, context, identity, identity_name, provider) }
}

unsafe extern "system" fn slot_async_schedule(_this: *mut c_void, block: *mut XAsyncBlock, delay_ms: u32) -> i32 {
    unsafe { xasync_schedule(block, delay_ms) }
}

unsafe extern "system" fn slot_async_complete(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    result: i32,
    required: usize,
) {
    unsafe { xasync_complete(block, result, required) }
}

unsafe extern "system" fn slot_async_get_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> i32 {
    unsafe { xasync_get_result(block, identity, buffer_size, buffer, used) }
}

/// Slot numbers of the XTaskQueue/XAsync/XThread provider vtable.
pub mod task_queue_slots {
    pub const ASYNC_GET_STATUS: usize = 3;
    pub const ASYNC_GET_RESULT_SIZE: usize = 4;
    pub const ASYNC_CANCEL: usize = 5;
    pub const ASYNC_RUN: usize = 6;
    pub const ASYNC_BEGIN: usize = 7;
    pub const ASYNC_SCHEDULE: usize = 9;
    pub const ASYNC_COMPLETE: usize = 10;
    pub const ASYNC_GET_RESULT: usize = 11;
    pub const CREATE: usize = 12;
    pub const CREATE_COMPOSITE: usize = 13;
    pub const GET_PORT: usize = 14;
    pub const DUPLICATE_HANDLE: usize = 15;
    pub const DISPATCH: usize = 16;
    pub const CLOSE_HANDLE: usize = 17;
    pub const SUBMIT_CALLBACK: usize = 18;
    pub const SUBMIT_DELAYED_CALLBACK: usize = 19;
    pub const REGISTER_WAITER: usize = 20;
    pub const UNREGISTER_WAITER: usize = 21;
    pub const TERMINATE: usize = 22;
    pub const REGISTER_MONITOR: usize = 23;
    pub const UNREGISTER_MONITOR: usize = 24;
    pub const GET_CURRENT_PROCESS_TASK_QUEUE: usize = 25;
    pub const SET_CURRENT_PROCESS_TASK_QUEUE: usize = 26;
    pub const THREAD_SET_TIME_SENSITIVE: usize = 27;
    pub const THREAD_VERIFY_NOT_TIME_SENSITIVE: usize = 28;
    pub const THREAD_ASSERT_NOT_TIME_SENSITIVE: usize = 29;
    pub const THREAD_IS_TIME_SENSITIVE: usize = 30;
    pub const COUNT: usize = 31;
}

fn task_queue_interface() -> Interface {
    use task_queue_slots as s;
    Interface::new(
        "Hamlet XTaskQueue/XAsync provider",
        PROVIDER_TASK_QUEUE,
        &[PROVIDER_TASK_QUEUE],
        s::COUNT,
        &[
            (s::ASYNC_GET_STATUS, slot_async_get_status as Slot),
            (s::ASYNC_GET_RESULT_SIZE, slot_async_get_result_size as Slot),
            (s::ASYNC_CANCEL, slot_async_cancel as Slot),
            (s::ASYNC_RUN, slot_async_run as Slot),
            (s::ASYNC_BEGIN, slot_async_begin as Slot),
            (s::ASYNC_SCHEDULE, slot_async_schedule as Slot),
            (s::ASYNC_COMPLETE, slot_async_complete as Slot),
            (s::ASYNC_GET_RESULT, slot_async_get_result as Slot),
            (s::CREATE, tq_create as Slot),
            (s::CREATE_COMPOSITE, tq_create_composite as Slot),
            (s::GET_PORT, tq_get_port as Slot),
            (s::DUPLICATE_HANDLE, tq_duplicate_handle as Slot),
            (s::DISPATCH, tq_dispatch as Slot),
            (s::CLOSE_HANDLE, tq_close_handle as Slot),
            (s::SUBMIT_CALLBACK, tq_submit_callback as Slot),
            (s::SUBMIT_DELAYED_CALLBACK, tq_submit_delayed_callback as Slot),
            (s::REGISTER_WAITER, tq_register_waiter as Slot),
            (s::UNREGISTER_WAITER, tq_unregister_waiter as Slot),
            (s::TERMINATE, tq_terminate as Slot),
            (s::REGISTER_MONITOR, tq_register_monitor as Slot),
            (s::UNREGISTER_MONITOR, tq_unregister_monitor as Slot),
            (s::GET_CURRENT_PROCESS_TASK_QUEUE, tq_get_current_process_task_queue as Slot),
            (s::SET_CURRENT_PROCESS_TASK_QUEUE, tq_set_current_process_task_queue as Slot),
            (s::THREAD_SET_TIME_SENSITIVE, thread_set_time_sensitive as Slot),
            (s::THREAD_VERIFY_NOT_TIME_SENSITIVE, thread_verify_not_time_sensitive as Slot),
            (s::THREAD_ASSERT_NOT_TIME_SENSITIVE, thread_assert_not_time_sensitive as Slot),
            (s::THREAD_IS_TIME_SENSITIVE, thread_is_time_sensitive as Slot),
        ],
    )
}

/// Flat `xgameruntime.dll!XTaskQueueCreate` export for callers that bind it by name.
pub unsafe extern "system" fn xtask_queue_create_export(work_mode: u32, completion_mode: u32, out: *mut usize) -> i32 {
    unsafe { tq_create(std::ptr::null_mut(), work_mode, completion_mode, out) }
}

// ----- Fixed-payload async operations used by Hamlet's own providers ------------------------

struct Payload {
    result: i32,
    bytes: Vec<u8>,
}

unsafe extern "system" fn payload_provider(op: u32, data: *const XAsyncProviderData) -> i32 {
    let data = unsafe { &*data };
    let payload = data.context as *mut Payload;
    match op {
        ASYNC_OP_BEGIN => unsafe { xasync_schedule(data.async_block, 0) },
        ASYNC_OP_DO_WORK => {
            let p = unsafe { &*payload };
            unsafe { xasync_complete(data.async_block, p.result, p.bytes.len()) };
            S_OK
        }
        ASYNC_OP_GET_RESULT => {
            let p = unsafe { &*payload };
            let n = p.bytes.len().min(data.buffer_size);
            if !data.buffer.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(p.bytes.as_ptr(), data.buffer as *mut u8, n) };
            }
            S_OK
        }
        ASYNC_OP_CLEANUP => {
            drop(unsafe { Box::from_raw(payload) });
            S_OK
        }
        _ => S_OK,
    }
}

/// Start an async op that completes on the block's queue with a fixed result and payload.
fn begin_payload_async(block: *mut XAsyncBlock, identity: &'static u8, result: i32, bytes: Vec<u8>) -> i32 {
    let bytes = if result >= 0 { bytes } else { Vec::new() };
    let payload = Box::into_raw(Box::new(Payload { result, bytes }));
    let (hr, provider_invoked) =
        begin_op(block, payload as *mut c_void, identity as *const u8 as *const c_void, Some(payload_provider));
    if !provider_invoked {
        drop(unsafe { Box::from_raw(payload) });
    }
    hr
}

fn value_bytes<T: Copy>(value: T) -> Vec<u8> {
    let p = &value as *const T as *const u8;
    unsafe { std::slice::from_raw_parts(p, std::mem::size_of::<T>()) }.to_vec()
}

unsafe fn payload_result<T>(block: *mut XAsyncBlock, identity: &'static u8, out: *mut T) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        xasync_get_result(
            block,
            identity as *const u8 as *const c_void,
            std::mem::size_of::<T>(),
            out as *mut c_void,
            std::ptr::null_mut(),
        )
    }
}

unsafe extern "system" fn slot_async_status_only(_this: *mut c_void, block: *mut XAsyncBlock) -> i32 {
    unsafe { xasync_get_status(block, false) }
}

// ---------------------------------------------------------------------------------------------
// XUser — one offline local user
// ---------------------------------------------------------------------------------------------

pub const LOCAL_USER_GAMERTAG: &str = "Player";
pub const LOCAL_USER_LOCAL_ID: u64 = 1;
pub const LOCAL_USER_XUID: u64 = 0x0009_0000_4841_4D4C;

#[repr(C)]
struct LocalUser {
    tag: u64,
}

static LOCAL_USER: LocalUser = LocalUser { tag: 0x5245_5355_4C41_434C };

pub fn local_user_handle() -> usize {
    &LOCAL_USER as *const LocalUser as usize
}

fn is_local_user(handle: usize) -> bool {
    handle == local_user_handle()
}

static USER_ADD_IDENTITY: u8 = 0;
static USER_ADD_BY_ID_IDENTITY: u8 = 0;
static USER_PICTURE_IDENTITY: u8 = 0;
static USER_PRIVILEGE_IDENTITY: u8 = 0;
static USER_TOKEN_IDENTITY: u8 = 0;
static USER_TOKEN_UTF16_IDENTITY: u8 = 0;
static USER_ISSUE_IDENTITY: u8 = 0;
static USER_SIGN_OUT_IDENTITY: u8 = 0;

unsafe extern "system" fn user_duplicate_handle(_this: *mut c_void, user: usize, out: *mut usize) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    unsafe { write_out(out, user) }
}

unsafe extern "system" fn user_close_handle(_this: *mut c_void, _user: usize) {}

unsafe extern "system" fn user_compare(_this: *mut c_void, a: usize, b: usize) -> i32 {
    a.cmp(&b) as i32
}

unsafe extern "system" fn user_get_max_users(_this: *mut c_void, out: *mut u32) -> i32 {
    unsafe { write_out(out, 1) }
}

/// One timestamped line per XUser provider call (each runs a few times per boot).
fn xuser_log(slot: usize, name: &str, detail: String) {
    static SITE: AtomicUsize = AtomicUsize::new(0);
    crate::callstats::event_limited(&SITE, 64, || format!("XUser slot {slot} {name} {detail}"));
}

unsafe extern "system" fn user_add_async(_this: *mut c_void, options: u32, block: *mut XAsyncBlock) -> i32 {
    xuser_log(user_slots::ADD_ASYNC, "AddAsync", format!("options={options:#x} -> S_OK"));
    begin_payload_async(block, &USER_ADD_IDENTITY, S_OK, value_bytes(local_user_handle()))
}

unsafe extern "system" fn user_add_result(_this: *mut c_void, block: *mut XAsyncBlock, out: *mut usize) -> i32 {
    let hr = unsafe { payload_result(block, &USER_ADD_IDENTITY, out) };
    xuser_log(user_slots::ADD_RESULT, "AddResult", format!("-> hr={:#x}", hr as u32));
    hr
}

unsafe extern "system" fn user_get_local_id(_this: *mut c_void, user: usize, out: *mut u64) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    unsafe { write_out(out, LOCAL_USER_LOCAL_ID) }
}

unsafe extern "system" fn user_find_by_local_id(_this: *mut c_void, local_id: u64, out: *mut usize) -> i32 {
    if local_id != LOCAL_USER_LOCAL_ID {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    unsafe { write_out(out, local_user_handle()) }
}

unsafe extern "system" fn user_get_id(_this: *mut c_void, user: usize, out: *mut u64) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    unsafe { write_out(out, LOCAL_USER_XUID) }
}

unsafe extern "system" fn user_find_by_id(_this: *mut c_void, xuid: u64, out: *mut usize) -> i32 {
    if xuid != LOCAL_USER_XUID {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    unsafe { write_out(out, local_user_handle()) }
}

unsafe extern "system" fn user_get_is_guest(_this: *mut c_void, user: usize, out: *mut bool) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    xuser_log(user_slots::GET_IS_GUEST, "GetIsGuest", "-> false".into());
    unsafe { write_out(out, false) }
}

unsafe extern "system" fn user_get_state(_this: *mut c_void, user: usize, out: *mut u32) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    unsafe { write_out(out, 0) } // SignedIn
}

unsafe extern "system" fn user_get_gamer_picture_async(
    _this: *mut c_void,
    _user: usize,
    _size: u32,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &USER_PICTURE_IDENTITY, E_NETWORK_UNREACHABLE, Vec::new())
}

unsafe extern "system" fn user_get_gamer_picture_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> i32 {
    unsafe { xasync_get_result(block, &USER_PICTURE_IDENTITY as *const u8 as *const c_void, size, buffer, used) }
}

unsafe extern "system" fn user_get_age_group(_this: *mut c_void, user: usize, out: *mut u32) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    xuser_log(user_slots::GET_AGE_GROUP, "GetAgeGroup", "-> 3 (Adult)".into());
    unsafe { write_out(out, 3) } // Adult
}

unsafe extern "system" fn user_check_privilege(
    _this: *mut c_void,
    user: usize,
    _options: u32,
    _privilege: u32,
    has_privilege: *mut bool,
    reason: *mut u32,
) -> i32 {
    if !is_local_user(user) {
        return E_INVALIDARG;
    }
    if !reason.is_null() {
        unsafe { reason.write_unaligned(0) }; // None
    }
    unsafe { write_out(has_privilege, true) }
}

unsafe extern "system" fn user_resolve_privilege_async(
    _this: *mut c_void,
    _user: usize,
    _options: u32,
    _privilege: u32,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &USER_PRIVILEGE_IDENTITY, S_OK, Vec::new())
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn user_get_token_async(
    _this: *mut c_void,
    _user: usize,
    _options: u32,
    _method: *const c_void,
    _url: *const c_void,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &USER_TOKEN_IDENTITY, E_NETWORK_UNREACHABLE, Vec::new())
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn user_get_token_utf16_async(
    _this: *mut c_void,
    _user: usize,
    _options: u32,
    _method: *const c_void,
    _url: *const c_void,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &USER_TOKEN_UTF16_IDENTITY, E_NETWORK_UNREACHABLE, Vec::new())
}

unsafe extern "system" fn user_get_token_result_size(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    size: *mut usize,
) -> i32 {
    unsafe { xasync_get_result_size(block, size) }
}

unsafe extern "system" fn user_get_token_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    size: usize,
    buffer: *mut c_void,
    ptr_to_buffer: *mut *mut c_void,
    used: *mut usize,
) -> i32 {
    if !ptr_to_buffer.is_null() {
        unsafe { ptr_to_buffer.write_unaligned(buffer) };
    }
    unsafe { xasync_get_result(block, std::ptr::null(), size, buffer, used) }
}

unsafe extern "system" fn user_resolve_issue_async(
    _this: *mut c_void,
    _user: usize,
    _url: *const c_void,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &USER_ISSUE_IDENTITY, S_OK, Vec::new())
}

unsafe extern "system" fn user_register_change_event(
    _this: *mut c_void,
    _queue: usize,
    _context: *mut c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    xuser_log(user_slots::REGISTER_FOR_CHANGE_EVENT, "RegisterForChangeEvent", "-> inert token, S_OK".into());
    unsafe { register_inert(token) }
}

unsafe extern "system" fn unregister_inert(_this: *mut c_void, _token: u64, _wait: bool) -> bool {
    true
}

unsafe extern "system" fn user_get_sign_out_deferral(_this: *mut c_void, out: *mut usize) -> i32 {
    if !out.is_null() {
        unsafe { out.write_unaligned(0) };
    }
    E_GAMEUSER_DEFERRAL_NOT_AVAILABLE
}

unsafe extern "system" fn user_close_sign_out_deferral(_this: *mut c_void, _deferral: usize) {}

unsafe extern "system" fn user_add_by_id_async(_this: *mut c_void, xuid: u64, block: *mut XAsyncBlock) -> i32 {
    let result = if xuid == LOCAL_USER_XUID { S_OK } else { E_GAMEUSER_USER_NOT_FOUND };
    begin_payload_async(block, &USER_ADD_BY_ID_IDENTITY, result, value_bytes(local_user_handle()))
}

unsafe extern "system" fn user_add_by_id_result(_this: *mut c_void, block: *mut XAsyncBlock, out: *mut usize) -> i32 {
    unsafe { payload_result(block, &USER_ADD_BY_ID_IDENTITY, out) }
}

unsafe extern "system" fn user_is_store_user(_this: *mut c_void, _user: usize) -> bool {
    false
}

unsafe extern "system" fn return_s_ok() -> i32 {
    S_OK
}

unsafe extern "system" fn return_false() -> bool {
    false
}

unsafe extern "system" fn user_sign_out_async(_this: *mut c_void, _user: usize, block: *mut XAsyncBlock) -> i32 {
    begin_payload_async(block, &USER_SIGN_OUT_IDENTITY, S_OK, Vec::new())
}

/// Slot numbers of the XUser provider vtable (base IID plus derived extensions).
pub mod user_slots {
    pub const DUPLICATE_HANDLE: usize = 3;
    pub const CLOSE_HANDLE: usize = 4;
    pub const COMPARE: usize = 5;
    pub const GET_MAX_USERS: usize = 6;
    pub const ADD_ASYNC: usize = 7;
    pub const ADD_RESULT: usize = 8;
    pub const GET_LOCAL_ID: usize = 9;
    pub const FIND_USER_BY_LOCAL_ID: usize = 10;
    pub const GET_ID: usize = 11;
    pub const FIND_USER_BY_ID: usize = 12;
    pub const GET_IS_GUEST: usize = 13;
    pub const GET_STATE: usize = 14;
    pub const GET_GAMER_PICTURE_ASYNC: usize = 16;
    pub const GET_GAMER_PICTURE_RESULT_SIZE: usize = 17;
    pub const GET_GAMER_PICTURE_RESULT: usize = 18;
    pub const GET_AGE_GROUP: usize = 19;
    pub const CHECK_PRIVILEGE: usize = 20;
    pub const RESOLVE_PRIVILEGE_ASYNC: usize = 21;
    pub const RESOLVE_PRIVILEGE_RESULT: usize = 22;
    pub const GET_TOKEN_ASYNC: usize = 23;
    pub const GET_TOKEN_RESULT_SIZE: usize = 24;
    pub const GET_TOKEN_RESULT: usize = 25;
    pub const GET_TOKEN_UTF16_ASYNC: usize = 26;
    pub const GET_TOKEN_UTF16_RESULT_SIZE: usize = 27;
    pub const GET_TOKEN_UTF16_RESULT: usize = 28;
    pub const RESOLVE_ISSUE_ASYNC: usize = 29;
    pub const RESOLVE_ISSUE_RESULT: usize = 30;
    pub const RESOLVE_ISSUE_UTF16_ASYNC: usize = 31;
    pub const RESOLVE_ISSUE_UTF16_RESULT: usize = 32;
    pub const REGISTER_FOR_CHANGE_EVENT: usize = 33;
    pub const UNREGISTER_FOR_CHANGE_EVENT: usize = 34;
    pub const GET_SIGN_OUT_DEFERRAL: usize = 35;
    pub const CLOSE_SIGN_OUT_DEFERRAL: usize = 36;
    pub const ADD_BY_ID_WITH_UI_ASYNC: usize = 37;
    pub const ADD_BY_ID_WITH_UI_RESULT: usize = 38;
    pub const IS_STORE_USER: usize = 42;
    pub const PLATFORM_REMOTE_CONNECT_SET_HANDLERS: usize = 43;
    pub const PLATFORM_REMOTE_CONNECT_CANCEL: usize = 44;
    pub const PLATFORM_SPOP_SET_HANDLERS: usize = 45;
    pub const PLATFORM_SPOP_COMPLETE: usize = 46;
    pub const IS_SIGN_OUT_PRESENT: usize = 47;
    pub const SIGN_OUT_ASYNC: usize = 48;
    pub const SIGN_OUT_RESULT: usize = 49;
    pub const COUNT: usize = 50;
    /// Gamertag interface (separate IID).
    pub const GET_GAMERTAG: usize = 3;
}

fn user_interface() -> Interface {
    use user_slots as s;
    Interface::new(
        "Hamlet XUser provider (offline local user)",
        PROVIDER_USER,
        &[
            PROVIDER_USER,
            IID_USER_ADD_BY_ID,
            IID_USER_MSA_TOKEN,
            IID_USER_STORE_USER,
            IID_USER_PLATFORM,
            IID_USER_SIGN_OUT,
        ],
        s::COUNT,
        &[
            (s::DUPLICATE_HANDLE, user_duplicate_handle as Slot),
            (s::CLOSE_HANDLE, user_close_handle as Slot),
            (s::COMPARE, user_compare as Slot),
            (s::GET_MAX_USERS, user_get_max_users as Slot),
            (s::ADD_ASYNC, user_add_async as Slot),
            (s::ADD_RESULT, user_add_result as Slot),
            (s::GET_LOCAL_ID, user_get_local_id as Slot),
            (s::FIND_USER_BY_LOCAL_ID, user_find_by_local_id as Slot),
            (s::GET_ID, user_get_id as Slot),
            (s::FIND_USER_BY_ID, user_find_by_id as Slot),
            (s::GET_IS_GUEST, user_get_is_guest as Slot),
            (s::GET_STATE, user_get_state as Slot),
            (s::GET_GAMER_PICTURE_ASYNC, user_get_gamer_picture_async as Slot),
            (s::GET_GAMER_PICTURE_RESULT_SIZE, slot_async_get_result_size as Slot),
            (s::GET_GAMER_PICTURE_RESULT, user_get_gamer_picture_result as Slot),
            (s::GET_AGE_GROUP, user_get_age_group as Slot),
            (s::CHECK_PRIVILEGE, user_check_privilege as Slot),
            (s::RESOLVE_PRIVILEGE_ASYNC, user_resolve_privilege_async as Slot),
            (s::RESOLVE_PRIVILEGE_RESULT, slot_async_status_only as Slot),
            (s::GET_TOKEN_ASYNC, user_get_token_async as Slot),
            (s::GET_TOKEN_RESULT_SIZE, user_get_token_result_size as Slot),
            (s::GET_TOKEN_RESULT, user_get_token_result as Slot),
            (s::GET_TOKEN_UTF16_ASYNC, user_get_token_utf16_async as Slot),
            (s::GET_TOKEN_UTF16_RESULT_SIZE, user_get_token_result_size as Slot),
            (s::GET_TOKEN_UTF16_RESULT, user_get_token_result as Slot),
            (s::RESOLVE_ISSUE_ASYNC, user_resolve_issue_async as Slot),
            (s::RESOLVE_ISSUE_RESULT, slot_async_status_only as Slot),
            (s::RESOLVE_ISSUE_UTF16_ASYNC, user_resolve_issue_async as Slot),
            (s::RESOLVE_ISSUE_UTF16_RESULT, slot_async_status_only as Slot),
            (s::REGISTER_FOR_CHANGE_EVENT, user_register_change_event as Slot),
            (s::UNREGISTER_FOR_CHANGE_EVENT, unregister_inert as Slot),
            (s::GET_SIGN_OUT_DEFERRAL, user_get_sign_out_deferral as Slot),
            (s::CLOSE_SIGN_OUT_DEFERRAL, user_close_sign_out_deferral as Slot),
            (s::ADD_BY_ID_WITH_UI_ASYNC, user_add_by_id_async as Slot),
            (s::ADD_BY_ID_WITH_UI_RESULT, user_add_by_id_result as Slot),
            (s::IS_STORE_USER, user_is_store_user as Slot),
            (s::PLATFORM_REMOTE_CONNECT_SET_HANDLERS, return_s_ok as Slot),
            (s::PLATFORM_REMOTE_CONNECT_CANCEL, return_s_ok as Slot),
            (s::PLATFORM_SPOP_SET_HANDLERS, return_s_ok as Slot),
            (s::PLATFORM_SPOP_COMPLETE, return_s_ok as Slot),
            (s::IS_SIGN_OUT_PRESENT, return_false as Slot),
            (s::SIGN_OUT_ASYNC, user_sign_out_async as Slot),
            (s::SIGN_OUT_RESULT, slot_async_status_only as Slot),
        ],
    )
}

unsafe extern "system" fn user_get_gamertag(
    _this: *mut c_void,
    user: usize,
    component: u32,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    if !is_local_user(user) || component > 3 {
        return E_INVALIDARG;
    }
    // Components: Classic, Modern, ModernSuffix (empty for a classic-style tag), UniqueModern.
    let text = if component == 2 { "" } else { LOCAL_USER_GAMERTAG };
    unsafe { write_cstr(text, size, buffer, used) }
}

fn user_gamertag_interface() -> Interface {
    Interface::new(
        "Hamlet XUser gamertag interface",
        PROVIDER_USER,
        &[IID_USER_GAMERTAG],
        4,
        &[(user_slots::GET_GAMERTAG, user_get_gamertag as Slot)],
    )
}

// ---------------------------------------------------------------------------------------------
// XNetworking — offline
// ---------------------------------------------------------------------------------------------

/// Layout of the public `XNetworkingConnectivityHint` struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConnectivityHint {
    pub connectivity_level: u32,
    pub connectivity_cost: u32,
    pub iana_interface_type: u32,
    pub network_initialized: bool,
    pub approaching_data_limit: bool,
    pub over_data_limit: bool,
    pub roaming: bool,
}

/// Offline but settled: initialised, connectivity level `None`, unmetered ethernet.
pub const OFFLINE_HINT: ConnectivityHint = ConnectivityHint {
    connectivity_level: 1,
    connectivity_cost: 1,
    iana_interface_type: 6,
    network_initialized: true,
    approaching_data_limit: false,
    over_data_limit: false,
    roaming: false,
};

const PREFERRED_UDP_PORT: u16 = 3074;

static NET_PORT_IDENTITY: u8 = 0;
static NET_SECURITY_IDENTITY: u8 = 0;

unsafe extern "system" fn net_query_udp_port(_this: *mut c_void, out: *mut u16) -> i32 {
    unsafe { write_out(out, PREFERRED_UDP_PORT) }
}

unsafe extern "system" fn net_query_udp_port_async(_this: *mut c_void, block: *mut XAsyncBlock) -> i32 {
    begin_payload_async(block, &NET_PORT_IDENTITY, S_OK, value_bytes(PREFERRED_UDP_PORT))
}

unsafe extern "system" fn net_query_udp_port_result(_this: *mut c_void, block: *mut XAsyncBlock, out: *mut u16) -> i32 {
    unsafe { payload_result(block, &NET_PORT_IDENTITY, out) }
}

unsafe extern "system" fn net_register_inert(
    _this: *mut c_void,
    _queue: usize,
    _context: *mut c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    unsafe { register_inert(token) }
}

unsafe extern "system" fn net_query_security_async(
    _this: *mut c_void,
    _url: *const c_void,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &NET_SECURITY_IDENTITY, E_NETWORK_UNREACHABLE, Vec::new())
}

unsafe extern "system" fn net_query_security_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    size: usize,
    used: *mut usize,
    buffer: *mut u8,
    info: *mut *mut c_void,
) -> i32 {
    if !info.is_null() {
        unsafe { info.write_unaligned(std::ptr::null_mut()) };
    }
    unsafe { xasync_get_result(block, std::ptr::null(), size, buffer as *mut c_void, used) }
}

unsafe extern "system" fn net_verify_server_certificate(
    _this: *mut c_void,
    _request: *mut c_void,
    _info: *const c_void,
) -> i32 {
    E_NETWORK_UNREACHABLE
}

unsafe extern "system" fn net_get_connectivity_hint(_this: *mut c_void, out: *mut ConnectivityHint) -> i32 {
    unsafe { write_out(out, OFFLINE_HINT) }
}

unsafe extern "system" fn net_query_configuration(_this: *mut c_void, _setting: u32, out: *mut u64) -> i32 {
    unsafe { write_out(out, 1 << 20) }
}

unsafe extern "system" fn net_set_configuration(_this: *mut c_void, _setting: u32, _value: u64) -> i32 {
    S_OK
}

pub mod networking_slots {
    pub const QUERY_PREFERRED_UDP_PORT: usize = 3;
    pub const QUERY_PREFERRED_UDP_PORT_ASYNC: usize = 4;
    pub const QUERY_PREFERRED_UDP_PORT_RESULT: usize = 5;
    pub const REGISTER_UDP_PORT_CHANGED: usize = 6;
    pub const UNREGISTER_UDP_PORT_CHANGED: usize = 7;
    pub const QUERY_SECURITY_ASYNC: usize = 8;
    pub const QUERY_SECURITY_RESULT_SIZE: usize = 9;
    pub const QUERY_SECURITY_RESULT: usize = 10;
    pub const QUERY_SECURITY_UTF16_ASYNC: usize = 11;
    pub const QUERY_SECURITY_UTF16_RESULT_SIZE: usize = 12;
    pub const QUERY_SECURITY_UTF16_RESULT: usize = 13;
    pub const VERIFY_SERVER_CERTIFICATE: usize = 14;
    pub const GET_CONNECTIVITY_HINT: usize = 15;
    pub const REGISTER_CONNECTIVITY_HINT_CHANGED: usize = 16;
    pub const UNREGISTER_CONNECTIVITY_HINT_CHANGED: usize = 17;
    pub const QUERY_CONFIGURATION_SETTING: usize = 18;
    pub const SET_CONFIGURATION_SETTING: usize = 19;
    pub const QUERY_STATISTICS: usize = 20;
    pub const COUNT: usize = 21;
}

fn networking_interface() -> Interface {
    use networking_slots as s;
    Interface::new(
        "Hamlet XNetworking provider (offline)",
        PROVIDER_NETWORKING,
        &[IID_NETWORKING],
        s::COUNT,
        &[
            (s::QUERY_PREFERRED_UDP_PORT, net_query_udp_port as Slot),
            (s::QUERY_PREFERRED_UDP_PORT_ASYNC, net_query_udp_port_async as Slot),
            (s::QUERY_PREFERRED_UDP_PORT_RESULT, net_query_udp_port_result as Slot),
            (s::REGISTER_UDP_PORT_CHANGED, net_register_inert as Slot),
            (s::UNREGISTER_UDP_PORT_CHANGED, unregister_inert as Slot),
            (s::QUERY_SECURITY_ASYNC, net_query_security_async as Slot),
            (s::QUERY_SECURITY_RESULT_SIZE, slot_async_get_result_size as Slot),
            (s::QUERY_SECURITY_RESULT, net_query_security_result as Slot),
            (s::QUERY_SECURITY_UTF16_ASYNC, net_query_security_async as Slot),
            (s::QUERY_SECURITY_UTF16_RESULT_SIZE, slot_async_get_result_size as Slot),
            (s::QUERY_SECURITY_UTF16_RESULT, net_query_security_result as Slot),
            (s::VERIFY_SERVER_CERTIFICATE, net_verify_server_certificate as Slot),
            (s::GET_CONNECTIVITY_HINT, net_get_connectivity_hint as Slot),
            (s::REGISTER_CONNECTIVITY_HINT_CHANGED, net_register_inert as Slot),
            (s::UNREGISTER_CONNECTIVITY_HINT_CHANGED, unregister_inert as Slot),
            (s::QUERY_CONFIGURATION_SETTING, net_query_configuration as Slot),
            (s::SET_CONFIGURATION_SETTING, net_set_configuration as Slot),
        ],
    )
}

// ---------------------------------------------------------------------------------------------
// XPersistentLocalStorage — backed by a host directory
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PersistentLocalStorageSpaceInfo {
    pub available_free_bytes: u64,
    pub total_free_bytes: u64,
    pub used_bytes: u64,
    pub total_bytes: u64,
}

/// Host directory for persistent local storage: `HAMLET_PLS_DIR`, else
/// `%LOCALAPPDATA%\Hamlet\PersistentLocalStorage`. Always ends in a backslash.
pub fn persistent_local_storage_dir() -> &'static str {
    static DIR: OnceLock<String> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::var_os("HAMLET_PLS_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("LOCALAPPDATA")
                    .map(|p| PathBuf::from(p).join("Hamlet").join("PersistentLocalStorage"))
            })
            .unwrap_or_else(|| std::env::temp_dir().join("Hamlet").join("PersistentLocalStorage"));
        let _ = std::fs::create_dir_all(&dir);
        let mut s = dir.to_string_lossy().into_owned();
        if !s.ends_with('\\') {
            s.push('\\');
        }
        s
    })
}

/// Path the title is told persistent local storage lives at. On a console that is the root of
/// its own drive (`D:\`), and titles also build paths straight from that drive root; so once the
/// boot has mounted `D:` onto the host directory the console form is reported. Without the
/// mount (unit tests, tools) the host directory itself is reported.
pub fn persistent_local_storage_guest_path() -> String {
    if crate::vfs::is_mounted(PLS_DRIVE) {
        format!("{PLS_DRIVE}:\\")
    } else {
        persistent_local_storage_dir().to_string()
    }
}

/// Console drive letter of persistent local storage.
pub const PLS_DRIVE: char = 'D';

const PLS_QUOTA_BYTES: u64 = 64 << 30;

static PLS_PROMPT_IDENTITY: u8 = 0;

unsafe extern "system" fn pls_get_path_size(_this: *mut c_void, out: *mut usize) -> i32 {
    unsafe { write_out(out, persistent_local_storage_guest_path().len() + 1) }
}

unsafe extern "system" fn pls_get_path(_this: *mut c_void, size: usize, buffer: *mut u8, used: *mut usize) -> i32 {
    unsafe { write_cstr(&persistent_local_storage_guest_path(), size, buffer, used) }
}

unsafe extern "system" fn pls_get_space_info(_this: *mut c_void, out: *mut PersistentLocalStorageSpaceInfo) -> i32 {
    let wide: Vec<u16> = persistent_local_storage_dir().encode_utf16().chain(Some(0)).collect();
    let mut free_to_caller = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_to_caller, std::ptr::null_mut(), std::ptr::null_mut())
    };
    let free = if ok != 0 { free_to_caller.min(PLS_QUOTA_BYTES) } else { PLS_QUOTA_BYTES };
    let info = PersistentLocalStorageSpaceInfo {
        available_free_bytes: free,
        total_free_bytes: free,
        used_bytes: PLS_QUOTA_BYTES - free,
        total_bytes: PLS_QUOTA_BYTES,
    };
    unsafe { write_out(out, info) }
}

unsafe extern "system" fn pls_prompt_for_space_async(
    _this: *mut c_void,
    _requested_bytes: u64,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &PLS_PROMPT_IDENTITY, S_OK, Vec::new())
}

pub mod pls_slots {
    pub const GET_PATH_SIZE: usize = 3;
    pub const GET_PATH: usize = 4;
    pub const GET_SPACE_INFO: usize = 5;
    pub const PROMPT_USER_FOR_SPACE_ASYNC: usize = 6;
    pub const PROMPT_USER_FOR_SPACE_RESULT: usize = 7;
    pub const MOUNT_FOR_PACKAGE: usize = 8;
    pub const COUNT: usize = 9;
}

fn pls_interface() -> Interface {
    use pls_slots as s;
    Interface::new(
        "Hamlet XPersistentLocalStorage provider",
        PROVIDER_PERSISTENT_LOCAL_STORAGE,
        &[IID_PERSISTENT_LOCAL_STORAGE],
        s::COUNT,
        &[
            (s::GET_PATH_SIZE, pls_get_path_size as Slot),
            (s::GET_PATH, pls_get_path as Slot),
            (s::GET_SPACE_INFO, pls_get_space_info as Slot),
            (s::PROMPT_USER_FOR_SPACE_ASYNC, pls_prompt_for_space_async as Slot),
            (s::PROMPT_USER_FOR_SPACE_RESULT, slot_async_status_only as Slot),
        ],
    )
}

// ---------------------------------------------------------------------------------------------
// XSystem — console identity (device type is answered by the export stub in thunks.rs)
// ---------------------------------------------------------------------------------------------

/// 38 characters + NUL = public `XSystemConsoleIdBytes` (39).
pub const CONSOLE_ID: &str = "48414D4C45542D4C4F43414C2D434F4E534F4C";
/// 44 characters + NUL = public `XSystemAppSpecificDeviceIdBytes` (45).
pub const APP_SPECIFIC_DEVICE_ID: &str = "SGFtbGV0LWxvY2FsLWFwcC1kZXZpY2UtaWQtMDAwMDE=";
pub const SANDBOX_ID: &str = "RETAIL";

unsafe extern "system" fn system_get_console_id(_this: *mut c_void, size: usize, buffer: *mut u8, used: *mut usize) -> i32 {
    unsafe { write_cstr(CONSOLE_ID, size, buffer, used) }
}

unsafe extern "system" fn system_get_sandbox_id(_this: *mut c_void, size: usize, buffer: *mut u8, used: *mut usize) -> i32 {
    unsafe { write_cstr(SANDBOX_ID, size, buffer, used) }
}

unsafe extern "system" fn system_get_app_device_id(
    _this: *mut c_void,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    unsafe { write_cstr(APP_SPECIFIC_DEVICE_ID, size, buffer, used) }
}

unsafe extern "system" fn system_handle_track(_this: *mut c_void, _callback: *const c_void, _context: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn system_is_handle_valid(_this: *mut c_void, _handle: usize) -> bool {
    true
}

unsafe extern "system" fn system_allow_full_download_bandwidth(_this: *mut c_void, _enable: bool) {}

pub mod system_slots {
    pub const GET_CONSOLE_ID: usize = 3;
    pub const GET_XBOX_LIVE_SANDBOX_ID: usize = 4;
    pub const GET_APP_SPECIFIC_DEVICE_ID: usize = 5;
    pub const HANDLE_TRACK: usize = 6;
    pub const IS_HANDLE_VALID: usize = 7;
    pub const ALLOW_FULL_DOWNLOAD_BANDWIDTH: usize = 8;
    pub const COUNT: usize = 9;
}

fn system_interface() -> Interface {
    use system_slots as s;
    Interface::new(
        "Hamlet XSystem provider",
        PROVIDER_SYSTEM,
        &[IID_SYSTEM],
        s::COUNT,
        &[
            (s::GET_CONSOLE_ID, system_get_console_id as Slot),
            (s::GET_XBOX_LIVE_SANDBOX_ID, system_get_sandbox_id as Slot),
            (s::GET_APP_SPECIFIC_DEVICE_ID, system_get_app_device_id as Slot),
            (s::HANDLE_TRACK, system_handle_track as Slot),
            (s::IS_HANDLE_VALID, system_is_handle_valid as Slot),
            (s::ALLOW_FULL_DOWNLOAD_BANDWIDTH, system_allow_full_download_bandwidth as Slot),
        ],
    )
}

/// Public `XSystemDeviceType::XboxScarlettAnaconda`.
pub const DEVICE_TYPE_SERIES_X: u32 = 7;

// ---------------------------------------------------------------------------------------------
// XPackage — one fully installed package
// ---------------------------------------------------------------------------------------------

pub const PACKAGE_IDENTIFIER: &str = "HAMLET.LOCAL.PACKAGE";
pub const USER_LOCALE: &str = "en-US";
const INSTALLED_BYTES: u64 = 1 << 30;

/// Layout of the public `XPackageInstallationProgress` struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct InstallationProgress {
    pub total_bytes: u64,
    pub installed_bytes: u64,
    pub launch_bytes: u64,
    pub launchable: bool,
    pub completed: bool,
}

static PACKAGE_INSTALL_IDENTITY: u8 = 0;
static PACKAGE_MOUNT_IDENTITY: u8 = 0;

unsafe extern "system" fn package_get_current_identifier(_this: *mut c_void, size: usize, buffer: *mut u8) -> i32 {
    unsafe { write_cstr(PACKAGE_IDENTIFIER, size, buffer, std::ptr::null_mut()) }
}

unsafe extern "system" fn package_is_packaged_process(_this: *mut c_void) -> bool {
    true
}

unsafe extern "system" fn package_create_installation_monitor(
    _this: *mut c_void,
    _identifier: *const u8,
    _selector_count: u32,
    _selectors: *const c_void,
    _interval_ms: u32,
    _queue: usize,
    out: *mut usize,
) -> i32 {
    unsafe { write_out(out, next_handle_value()) }
}

unsafe extern "system" fn package_close_monitor(_this: *mut c_void, _monitor: usize) {}

unsafe extern "system" fn package_get_installation_progress(
    _this: *mut c_void,
    _monitor: usize,
    out: *mut InstallationProgress,
) {
    let progress = InstallationProgress {
        total_bytes: INSTALLED_BYTES,
        installed_bytes: INSTALLED_BYTES,
        launch_bytes: INSTALLED_BYTES,
        launchable: true,
        completed: true,
    };
    let _ = unsafe { write_out(out, progress) };
}

unsafe extern "system" fn package_update_monitor(_this: *mut c_void, _monitor: usize) -> bool {
    false
}

unsafe extern "system" fn package_register_progress_changed(
    _this: *mut c_void,
    _monitor: usize,
    _context: *mut c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    unsafe { register_inert(token) }
}

unsafe extern "system" fn package_unregister_progress_changed(
    _this: *mut c_void,
    _monitor: usize,
    _token: u64,
    _wait: bool,
) -> bool {
    true
}

unsafe extern "system" fn package_get_user_locale(_this: *mut c_void, size: usize, buffer: *mut u8) -> i32 {
    unsafe { write_cstr(USER_LOCALE, size, buffer, std::ptr::null_mut()) }
}

unsafe extern "system" fn package_find_chunk_availability(
    _this: *mut c_void,
    _identifier: *const u8,
    _selector_count: u32,
    _selectors: *const c_void,
    out: *mut u32,
) -> i32 {
    unsafe { write_out(out, 0) } // Ready
}

/// Enumeration callbacks (chunks, features, packages): nothing beyond the base package exists.
unsafe extern "system" fn package_enumerate_none(
    _this: *mut c_void,
    _a: usize,
    _b: usize,
    _context: *mut c_void,
    _callback: *const c_void,
) -> i32 {
    S_OK
}

unsafe extern "system" fn package_enumerate_features(
    _this: *mut c_void,
    _identifier: *const u8,
    _context: *mut c_void,
    _callback: *const c_void,
) -> i32 {
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn package_install_chunks(
    _this: *mut c_void,
    _identifier: *const u8,
    _selector_count: u32,
    _selectors: *const c_void,
    _interval_ms: u32,
    _suppress_confirmation: bool,
    _queue: usize,
    out: *mut usize,
) -> i32 {
    unsafe { write_out(out, next_handle_value()) }
}

unsafe extern "system" fn package_install_chunks_async(
    _this: *mut c_void,
    _identifier: *const u8,
    _selector_count: u32,
    _selectors: *const c_void,
    _interval_ms: u32,
    _suppress_confirmation: bool,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &PACKAGE_INSTALL_IDENTITY, S_OK, value_bytes(next_handle_value()))
}

unsafe extern "system" fn package_install_chunks_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> i32 {
    unsafe { payload_result(block, &PACKAGE_INSTALL_IDENTITY, out) }
}

unsafe extern "system" fn package_estimate_download_size(
    _this: *mut c_void,
    _identifier: *const u8,
    _selector_count: u32,
    _selectors: *const c_void,
    size: *mut u64,
    should_confirm: *mut bool,
) -> i32 {
    if !should_confirm.is_null() {
        unsafe { should_confirm.write_unaligned(false) };
    }
    unsafe { write_out(size, 0) }
}

unsafe extern "system" fn package_register_installed(
    _this: *mut c_void,
    _queue: usize,
    _context: *mut c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    unsafe { register_inert(token) }
}

unsafe extern "system" fn package_mount_with_ui_async(
    _this: *mut c_void,
    _identifier: *const u8,
    block: *mut XAsyncBlock,
) -> i32 {
    begin_payload_async(block, &PACKAGE_MOUNT_IDENTITY, S_OK, value_bytes(next_handle_value()))
}

unsafe extern "system" fn package_mount_with_ui_result(_this: *mut c_void, block: *mut XAsyncBlock, out: *mut usize) -> i32 {
    unsafe { payload_result(block, &PACKAGE_MOUNT_IDENTITY, out) }
}

/// Mounted content resolves to the title's own directory.
fn mount_path() -> String {
    // The package root is the console `G:` drive once the boot has mounted it; a host path
    // would be misread by the drive remapper if the title happens to live on a remapped letter.
    if crate::vfs::is_mounted('G') {
        return "G:".to_string();
    }
    std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| ".".into())
}

unsafe extern "system" fn package_get_mount_path_size(_this: *mut c_void, _mount: usize, out: *mut usize) -> i32 {
    unsafe { write_out(out, mount_path().len() + 1) }
}

unsafe extern "system" fn package_get_mount_path(_this: *mut c_void, _mount: usize, size: usize, buffer: *mut u8) -> i32 {
    unsafe { write_cstr(&mount_path(), size, buffer, std::ptr::null_mut()) }
}

unsafe extern "system" fn package_close_mount(_this: *mut c_void, _mount: usize) {}

pub mod package_slots {
    pub const GET_CURRENT_PROCESS_PACKAGE_IDENTIFIER: usize = 3;
    pub const IS_PACKAGED_PROCESS: usize = 4;
    pub const CREATE_INSTALLATION_MONITOR: usize = 5;
    pub const CLOSE_INSTALLATION_MONITOR: usize = 6;
    pub const GET_INSTALLATION_PROGRESS: usize = 7;
    pub const UPDATE_INSTALLATION_MONITOR: usize = 8;
    pub const REGISTER_INSTALLATION_PROGRESS_CHANGED: usize = 9;
    pub const UNREGISTER_INSTALLATION_PROGRESS_CHANGED: usize = 10;
    pub const GET_USER_LOCALE: usize = 11;
    pub const FIND_CHUNK_AVAILABILITY: usize = 12;
    pub const ENUMERATE_CHUNK_AVAILABILITY: usize = 13;
    pub const CHANGE_CHUNK_INSTALL_ORDER: usize = 14;
    pub const INSTALL_CHUNKS: usize = 15;
    pub const INSTALL_CHUNKS_ASYNC: usize = 16;
    pub const INSTALL_CHUNKS_RESULT: usize = 17;
    pub const ESTIMATE_DOWNLOAD_SIZE: usize = 18;
    pub const UNINSTALL_CHUNKS: usize = 19;
    pub const UNREGISTER_PACKAGE_INSTALLED: usize = 22;
    pub const GET_MOUNT_PATH_SIZE: usize = 24;
    pub const GET_MOUNT_PATH: usize = 25;
    pub const CLOSE_MOUNT_HANDLE: usize = 26;
    pub const ENUMERATE_FEATURES: usize = 33;
    pub const UNINSTALL_PACKAGE: usize = 34;
    pub const MOUNT_WITH_UI_ASYNC: usize = 37;
    pub const MOUNT_WITH_UI_RESULT: usize = 38;
    pub const ENUMERATE_PACKAGES: usize = 39;
    pub const REGISTER_PACKAGE_INSTALLED: usize = 40;
    pub const COUNT: usize = 41;
}

fn package_interface() -> Interface {
    use package_slots as s;
    Interface::new(
        "Hamlet XPackage provider (single installed package)",
        PROVIDER_PACKAGE,
        &[IID_PACKAGE, IID_PACKAGE_ALT],
        s::COUNT,
        &[
            (s::GET_CURRENT_PROCESS_PACKAGE_IDENTIFIER, package_get_current_identifier as Slot),
            (s::IS_PACKAGED_PROCESS, package_is_packaged_process as Slot),
            (s::CREATE_INSTALLATION_MONITOR, package_create_installation_monitor as Slot),
            (s::CLOSE_INSTALLATION_MONITOR, package_close_monitor as Slot),
            (s::GET_INSTALLATION_PROGRESS, package_get_installation_progress as Slot),
            (s::UPDATE_INSTALLATION_MONITOR, package_update_monitor as Slot),
            (s::REGISTER_INSTALLATION_PROGRESS_CHANGED, package_register_progress_changed as Slot),
            (s::UNREGISTER_INSTALLATION_PROGRESS_CHANGED, package_unregister_progress_changed as Slot),
            (s::GET_USER_LOCALE, package_get_user_locale as Slot),
            (s::FIND_CHUNK_AVAILABILITY, package_find_chunk_availability as Slot),
            (s::ENUMERATE_CHUNK_AVAILABILITY, package_enumerate_none as Slot),
            (s::CHANGE_CHUNK_INSTALL_ORDER, return_s_ok as Slot),
            (s::INSTALL_CHUNKS, package_install_chunks as Slot),
            (s::INSTALL_CHUNKS_ASYNC, package_install_chunks_async as Slot),
            (s::INSTALL_CHUNKS_RESULT, package_install_chunks_result as Slot),
            (s::ESTIMATE_DOWNLOAD_SIZE, package_estimate_download_size as Slot),
            (s::UNINSTALL_CHUNKS, return_s_ok as Slot),
            (s::UNREGISTER_PACKAGE_INSTALLED, unregister_inert as Slot),
            (s::GET_MOUNT_PATH_SIZE, package_get_mount_path_size as Slot),
            (s::GET_MOUNT_PATH, package_get_mount_path as Slot),
            (s::CLOSE_MOUNT_HANDLE, package_close_mount as Slot),
            (s::ENUMERATE_FEATURES, package_enumerate_features as Slot),
            (s::UNINSTALL_PACKAGE, return_false as Slot),
            (s::MOUNT_WITH_UI_ASYNC, package_mount_with_ui_async as Slot),
            (s::MOUNT_WITH_UI_RESULT, package_mount_with_ui_result as Slot),
            (s::ENUMERATE_PACKAGES, package_enumerate_none as Slot),
            (s::REGISTER_PACKAGE_INSTALLED, package_register_installed as Slot),
        ],
    )
}

// ---------------------------------------------------------------------------------------------
// XGame / XLaunch and XError
// ---------------------------------------------------------------------------------------------

/// Title id reported by `XGameGetXboxTitleId`: `HAMLET_TITLE_ID` (hex) or a fixed local value.
pub fn title_id() -> u32 {
    std::env::var("HAMLET_TITLE_ID")
        .ok()
        .and_then(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x4841_4D4C)
}

unsafe extern "system" fn game_get_title_id(_this: *mut c_void, out: *mut u32) -> i32 {
    unsafe { write_out(out, title_id()) }
}

unsafe extern "system" fn game_launch_new_game(
    _this: *mut c_void,
    _exe: *const u8,
    _args: *const u8,
    _user: usize,
) {
    crate::boot::record_dynamic_load("XLaunchNewGame ignored".into());
}

pub mod game_slots {
    pub const GET_XBOX_TITLE_ID: usize = 3;
    pub const LAUNCH_NEW_GAME: usize = 4;
    pub const LAUNCH_RESTART_ON_CRASH: usize = 5;
    pub const COUNT: usize = 6;
}

fn game_interface() -> Interface {
    use game_slots as s;
    Interface::new(
        "Hamlet XGame provider",
        PROVIDER_GAME,
        &[IID_GAME],
        s::COUNT,
        &[
            (s::GET_XBOX_TITLE_ID, game_get_title_id as Slot),
            (s::LAUNCH_NEW_GAME, game_launch_new_game as Slot),
            (s::LAUNCH_RESTART_ON_CRASH, return_s_ok as Slot),
        ],
    )
}

unsafe extern "system" fn error_report(_this: *mut c_void, hr: i32, message: *const u8) -> i32 {
    static REPORTED: AtomicUsize = AtomicUsize::new(0);
    if REPORTED.fetch_add(1, Ordering::Relaxed) < 16 {
        let text = if message.is_null() {
            String::new()
        } else {
            unsafe { std::ffi::CStr::from_ptr(message as *const std::ffi::c_char) }
                .to_string_lossy()
                .into_owned()
        };
        crate::boot::record_dynamic_load(format!("XErrorReport(hr=0x{:08x}, {text:?})", hr as u32));
    }
    S_OK
}

pub mod error_slots {
    pub const REPORT: usize = 3;
    pub const SET_CALLBACK: usize = 4;
    pub const SET_OPTIONS: usize = 5;
    pub const COUNT: usize = 6;
}

fn error_interface() -> Interface {
    use error_slots as s;
    Interface::new(
        "Hamlet XError provider",
        PROVIDER_ERROR,
        &[PROVIDER_ERROR],
        s::COUNT,
        &[
            (s::REPORT, error_report as Slot),
            (s::SET_CALLBACK, return_s_ok as Slot),
            (s::SET_OPTIONS, return_s_ok as Slot),
        ],
    )
}

// ---------------------------------------------------------------------------------------------
// XGameSave — local in-memory container/blob store (isolated, never touches pristine saves)
// ---------------------------------------------------------------------------------------------

const E_GS_PROVIDED_BUFFER_TOO_SMALL: i32 = 0x8083_0007u32 as i32;
const E_GS_BLOB_NOT_FOUND: i32 = 0x8083_0008u32 as i32;
const GAME_SAVE_QUOTA_BYTES: i64 = 256 * 1024 * 1024;

#[repr(C)]
struct GsBlobInfo {
    name: *const std::ffi::c_char,
    size: u32,
}

#[repr(C)]
struct GsBlob {
    info: GsBlobInfo,
    data: *mut u8,
}

#[repr(C)]
struct GsContainerInfo {
    name: *const std::ffi::c_char,
    display_name: *const std::ffi::c_char,
    blob_count: u32,
    total_size: u64,
    last_modified_time: i64,
    needs_sync: bool,
}

type GsBlobInfoCb = unsafe extern "system" fn(*const GsBlobInfo, *mut c_void) -> bool;
type GsContainerInfoCb = unsafe extern "system" fn(*const GsContainerInfo, *mut c_void) -> bool;

struct GsContainer {
    display_name: String,
    blobs: HashMap<String, Vec<u8>>,
    last_modified: i64,
}

struct GsUpdate {
    container_name: String,
    display_name: String,
    writes: HashMap<String, Vec<u8>>,
    deletes: Vec<String>,
}

#[derive(Default)]
struct GsState {
    next_handle: usize,
    providers: HashSet<usize>,
    containers: HashMap<String, GsContainer>,
    open_containers: HashMap<usize, String>,
    open_updates: HashMap<usize, GsUpdate>,
    /// Disk store, opened at the first `InitializeProvider*` (`None` before).
    store: Option<crate::savestore::SaveStore>,
}

impl GsState {
    /// Open the disk store for `scid` once and load what it holds (see [`crate::savestore`]).
    fn open_store(&mut self, scid: &str) {
        if self.store.is_some() {
            return;
        }
        let title = crate::vfs::mount_root('G');
        let (store, note) = crate::savestore::SaveStore::from_env(LOCAL_USER_XUID, scid, title.as_deref());
        if let Some(why) = note {
            eprintln!("[hamlet-hle] XGameSave store: {why}; mode=memory");
        }
        self.open_store_with(store);
    }

    fn open_store_with(&mut self, store: crate::savestore::SaveStore) {
        let rep = store.load_all();
        for n in &rep.notes {
            eprintln!("[hamlet-hle] XGameSave store: {n}");
        }
        let count = rep.containers.len();
        for (name, c) in rep.containers {
            self.containers.insert(
                name,
                GsContainer { display_name: c.display_name, blobs: c.blobs.into_iter().collect(), last_modified: c.last_modified },
            );
        }
        let mode = store.mode().as_str();
        eprintln!("[hamlet-hle] XGameSave store: {count} containers, {} bytes, mode={mode}", rep.bytes);
        gs_event(|| format!("store: {count} containers, {} bytes, mode={mode}", rep.bytes));
        self.store = Some(store);
    }

    /// Write container `name` through to the store (`persist` mode).
    fn persist(&self, name: &str) {
        let (Some(s), Some(c)) = (&self.store, self.containers.get(name)) else { return };
        let stored = crate::savestore::StoredContainer {
            display_name: c.display_name.clone(),
            last_modified: c.last_modified,
            blobs: c.blobs.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        };
        if let Err(e) = s.persist(name, &stored) {
            eprintln!("[hamlet-hle] XGameSave store: writing {name:?} failed: {e}");
        }
    }

    fn remove_container(&mut self, name: &str) {
        self.containers.remove(name);
        if let Some(s) = &self.store
            && let Err(e) = s.remove(name)
        {
            eprintln!("[hamlet-hle] XGameSave store: deleting {name:?} failed: {e}");
        }
    }
}

impl GsState {
    fn alloc_handle(&mut self) -> usize {
        if self.next_handle < 0x5A00_0000 {
            self.next_handle = 0x5A00_0000;
        }
        self.next_handle += 8;
        self.next_handle
    }

    fn total_bytes(&self) -> i64 {
        self.containers
            .values()
            .flat_map(|c| c.blobs.values())
            .map(|v| v.len() as i64)
            .sum()
    }
}

static GS_STATE: OnceLock<Mutex<GsState>> = OnceLock::new();

fn gs_state() -> &'static Mutex<GsState> {
    GS_STATE.get_or_init(|| Mutex::new(GsState::default()))
}

unsafe fn cstr_to_string(ptr: *const u8) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    Some(
        unsafe { std::ffi::CStr::from_ptr(ptr as *const std::ffi::c_char) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Record one save-provider call in the boot trace's event log (bounded per process).
fn gs_event(message: impl FnOnce() -> String) {
    static SITE: AtomicUsize = AtomicUsize::new(0);
    crate::callstats::event_limited(&SITE, 400, || format!("XGameSave {}", message()));
}

static GS_INIT_IDENTITY: u8 = 0;
static GS_QUOTA_IDENTITY: u8 = 0;
static GS_DELETE_IDENTITY: u8 = 0;
static GS_READ_IDENTITY: u8 = 0;
static GS_SUBMIT_IDENTITY: u8 = 0;

unsafe extern "system" fn gs_init_provider(
    _this: *mut c_void,
    _user: usize,
    config_id: *const u8,
    _sync_on_demand: bool,
    out: *mut usize,
) -> i32 {
    let scid = unsafe { cstr_to_string(config_id) }.unwrap_or_default();
    let mut g = lock(gs_state());
    g.open_store(&scid);
    let h = g.alloc_handle();
    g.providers.insert(h);
    drop(g);
    let hr = unsafe { write_out(out, h) };
    gs_event(|| format!("InitializeProvider(sync) -> provider=0x{h:x} hr=0x{:08x}", hr as u32));
    hr
}

unsafe extern "system" fn gs_init_provider_async(
    _this: *mut c_void,
    user: usize,
    config_id: *const u8,
    sync_on_demand: bool,
    block: *mut XAsyncBlock,
) -> i32 {
    let scid = unsafe { cstr_to_string(config_id) }.unwrap_or_default();
    let mut g = lock(gs_state());
    g.open_store(&scid);
    let h = g.alloc_handle();
    g.providers.insert(h);
    drop(g);
    let hr = begin_payload_async(block, &GS_INIT_IDENTITY, S_OK, value_bytes(h));
    gs_event(|| {
        let queue = if block.is_null() { 0 } else { unsafe { (*block).queue } };
        let has_callback = !block.is_null() && unsafe { (*block).callback.is_some() };
        format!(
            "InitializeProviderAsync(user=0x{user:x} local_user={} scid={:?} sync_on_demand={sync_on_demand} block=0x{:x} queue=0x{queue:x} callback={has_callback}) -> provider=0x{h:x} hr=0x{:08x}",
            is_local_user(user),
            unsafe { cstr_to_string(config_id) },
            block as usize,
            hr as u32
        )
    });
    hr
}

unsafe extern "system" fn gs_init_provider_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> i32 {
    let hr = unsafe { payload_result(block, &GS_INIT_IDENTITY, out) };
    gs_event(|| {
        let value = if out.is_null() || hr < 0 { 0 } else { unsafe { out.read_unaligned() } };
        format!("InitializeProviderResult(block=0x{:x}) -> provider=0x{value:x} hr=0x{:08x}", block as usize, hr as u32)
    });
    hr
}

unsafe extern "system" fn gs_close_provider(_this: *mut c_void, handle: usize) {
    gs_event(|| format!("CloseProvider(0x{handle:x})"));
    lock(gs_state()).providers.remove(&handle);
}

unsafe extern "system" fn gs_get_remaining_quota(
    _this: *mut c_void,
    _provider: usize,
    out: *mut i64,
) -> i32 {
    let rem = (GAME_SAVE_QUOTA_BYTES - lock(gs_state()).total_bytes()).max(0);
    gs_event(|| format!("GetRemainingQuota(sync) -> {rem}"));
    unsafe { write_out(out, rem) }
}

unsafe extern "system" fn gs_get_remaining_quota_async(
    _this: *mut c_void,
    _provider: usize,
    block: *mut XAsyncBlock,
) -> i32 {
    let rem = (GAME_SAVE_QUOTA_BYTES - lock(gs_state()).total_bytes()).max(0);
    gs_event(|| format!("GetRemainingQuotaAsync -> {rem}"));
    begin_payload_async(block, &GS_QUOTA_IDENTITY, S_OK, value_bytes(rem))
}

unsafe extern "system" fn gs_get_remaining_quota_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    out: *mut i64,
) -> i32 {
    let hr = unsafe { payload_result(block, &GS_QUOTA_IDENTITY, out) };
    gs_event(|| format!("GetRemainingQuotaResult -> hr=0x{:08x}", hr as u32));
    hr
}

unsafe extern "system" fn gs_delete_container(
    _this: *mut c_void,
    _provider: usize,
    name: *const u8,
) -> i32 {
    gs_event(|| format!("DeleteContainer(sync, {:?})", unsafe { cstr_to_string(name) }));
    if let Some(n) = unsafe { cstr_to_string(name) } {
        lock(gs_state()).remove_container(&n);
    }
    S_OK
}

unsafe extern "system" fn gs_delete_container_async(
    _this: *mut c_void,
    _provider: usize,
    name: *const u8,
    block: *mut XAsyncBlock,
) -> i32 {
    gs_event(|| format!("DeleteContainerAsync({:?})", unsafe { cstr_to_string(name) }));
    if let Some(n) = unsafe { cstr_to_string(name) } {
        lock(gs_state()).remove_container(&n);
    }
    begin_payload_async(block, &GS_DELETE_IDENTITY, S_OK, Vec::new())
}

unsafe extern "system" fn gs_get_container_info(
    _this: *mut c_void,
    _provider: usize,
    name: *const u8,
    context: *mut c_void,
    cb: Option<GsContainerInfoCb>,
) -> i32 {
    let Some(cb) = cb else { return E_INVALIDARG };
    let Some(n) = (unsafe { cstr_to_string(name) }) else { return E_INVALIDARG };
    let snapshot: Option<(String, Vec<(String, usize)>, i64)> = {
        let g = lock(gs_state());
        g.containers.get(&n).map(|c| {
            (
                c.display_name.clone(),
                c.blobs.iter().map(|(k, v)| (k.clone(), v.len())).collect(),
                c.last_modified,
            )
        })
    };
    gs_event(|| format!("GetContainerInfo({n:?}) -> found={}", snapshot.is_some()));
    // A container that does not exist is not an error: the query succeeds and the callback is
    // simply never invoked. Callers detect "no such container" by their callback not having
    // run, and treat a failure HRESULT as the whole save check having failed.
    let Some((display_name, blobs, last_modified)) = snapshot else {
        return S_OK;
    };
    let cname = std::ffi::CString::new(n).unwrap_or_default();
    let dname = std::ffi::CString::new(display_name).unwrap_or_default();
    let total: u64 = blobs.iter().map(|(_, len)| *len as u64).sum();
    let info = GsContainerInfo {
        name: cname.as_ptr(),
        display_name: dname.as_ptr(),
        blob_count: blobs.len() as u32,
        total_size: total,
        last_modified_time: last_modified,
        needs_sync: false,
    };
    unsafe { cb(&info, context) };
    S_OK
}

unsafe extern "system" fn gs_enumerate_containers_by_name(
    _this: *mut c_void,
    _provider: usize,
    prefix: *const u8,
    context: *mut c_void,
    cb: Option<GsContainerInfoCb>,
) -> i32 {
    let Some(cb) = cb else { return E_INVALIDARG };
    let pfx = unsafe { cstr_to_string(prefix) }.unwrap_or_default();
    let items: Vec<(String, String, u32, u64, i64)> = {
        let g = lock(gs_state());
        g.containers
            .iter()
            .filter(|(k, _)| pfx.is_empty() || k.starts_with(&pfx))
            .map(|(k, c)| {
                let total: u64 = c.blobs.values().map(|v| v.len() as u64).sum();
                (k.clone(), c.display_name.clone(), c.blobs.len() as u32, total, c.last_modified)
            })
            .collect()
    };
    gs_event(|| format!("EnumerateContainerInfo(prefix={pfx:?}) -> {} containers", items.len()));
    for (name, display_name, blob_count, total_size, last_modified_time) in items {
        let cname = std::ffi::CString::new(name).unwrap_or_default();
        let dname = std::ffi::CString::new(display_name).unwrap_or_default();
        let info = GsContainerInfo {
            name: cname.as_ptr(),
            display_name: dname.as_ptr(),
            blob_count,
            total_size,
            last_modified_time,
            needs_sync: false,
        };
        if !unsafe { cb(&info, context) } {
            break;
        }
    }
    S_OK
}

unsafe extern "system" fn gs_enumerate_containers(
    this: *mut c_void,
    provider: usize,
    context: *mut c_void,
    cb: Option<GsContainerInfoCb>,
) -> i32 {
    unsafe { gs_enumerate_containers_by_name(this, provider, std::ptr::null(), context, cb) }
}

unsafe extern "system" fn gs_create_container(
    _this: *mut c_void,
    _provider: usize,
    name: *const u8,
    out: *mut usize,
) -> i32 {
    let Some(n) = (unsafe { cstr_to_string(name) }) else { return E_INVALIDARG };
    let mut g = lock(gs_state());
    let h = g.alloc_handle();
    gs_event(|| format!("CreateContainer({n:?}) -> container=0x{h:x} exists={}", g.containers.contains_key(&n)));
    g.open_containers.insert(h, n);
    unsafe { write_out(out, h) }
}

unsafe extern "system" fn gs_close_container(_this: *mut c_void, handle: usize) {
    gs_event(|| format!("CloseContainer(0x{handle:x})"));
    lock(gs_state()).open_containers.remove(&handle);
}

unsafe extern "system" fn gs_enumerate_blobs_by_name(
    _this: *mut c_void,
    container: usize,
    prefix: *const u8,
    context: *mut c_void,
    cb: Option<GsBlobInfoCb>,
) -> i32 {
    let Some(cb) = cb else { return E_INVALIDARG };
    let pfx = unsafe { cstr_to_string(prefix) }.unwrap_or_default();
    let items: Vec<(String, u32)> = {
        let g = lock(gs_state());
        let Some(cname) = g.open_containers.get(&container) else {
            return S_OK;
        };
        let Some(c) = g.containers.get(cname) else {
            return S_OK;
        };
        c.blobs
            .iter()
            .filter(|(k, _)| pfx.is_empty() || k.starts_with(&pfx))
            .map(|(k, v)| (k.clone(), v.len() as u32))
            .collect()
    };
    gs_event(|| format!("EnumerateBlobInfo(container=0x{container:x}, prefix={pfx:?}) -> {} blobs", items.len()));
    for (name, size) in items {
        let cname = std::ffi::CString::new(name).unwrap_or_default();
        let info = GsBlobInfo { name: cname.as_ptr(), size };
        if !unsafe { cb(&info, context) } {
            break;
        }
    }
    S_OK
}

unsafe extern "system" fn gs_enumerate_blobs(
    this: *mut c_void,
    container: usize,
    context: *mut c_void,
    cb: Option<GsBlobInfoCb>,
) -> i32 {
    unsafe { gs_enumerate_blobs_by_name(this, container, std::ptr::null(), context, cb) }
}

fn gs_collect_blobs(container: usize, names: &[String]) -> Result<Vec<(String, Vec<u8>)>, i32> {
    let g = lock(gs_state());
    let Some(cname) = g.open_containers.get(&container) else {
        return Err(E_GS_BLOB_NOT_FOUND);
    };
    let Some(c) = g.containers.get(cname) else {
        return Err(E_GS_BLOB_NOT_FOUND);
    };
    let mut out = Vec::with_capacity(names.len());
    for n in names {
        let Some(data) = c.blobs.get(n) else {
            return Err(E_GS_BLOB_NOT_FOUND);
        };
        out.push((n.clone(), data.clone()));
    }
    Ok(out)
}

/// Bytes `gs_pack_blobs_into_buffer` needs for `blobs`.
fn gs_packed_len(blobs: &[(String, Vec<u8>)]) -> usize {
    blobs.iter().map(|(n, d)| std::mem::size_of::<GsBlob>() + n.len() + 1 + d.len()).sum()
}

unsafe fn gs_pack_blobs_into_buffer(
    blobs: &[(String, Vec<u8>)],
    buf: *mut u8,
    buf_size: usize,
) -> i32 {
    let header_bytes = blobs.len().saturating_mul(std::mem::size_of::<GsBlob>());
    let mut needed = header_bytes;
    for (name, data) in blobs {
        needed = needed.saturating_add(name.len() + 1).saturating_add(data.len());
    }
    if needed > buf_size {
        return E_GS_PROVIDED_BUFFER_TOO_SMALL;
    }
    if buf.is_null() && !blobs.is_empty() {
        return E_POINTER;
    }
    let mut cursor = header_bytes;
    let headers = buf as *mut GsBlob;
    for (i, (name, data)) in blobs.iter().enumerate() {
        unsafe {
            let name_ptr = buf.add(cursor);
            std::ptr::copy_nonoverlapping(name.as_ptr(), name_ptr, name.len());
            *name_ptr.add(name.len()) = 0;
            cursor += name.len() + 1;
            let data_ptr = buf.add(cursor);
            if !data.is_empty() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), data_ptr, data.len());
            }
            cursor += data.len();
            *headers.add(i) = GsBlob {
                info: GsBlobInfo {
                    name: name_ptr as *const std::ffi::c_char,
                    size: data.len() as u32,
                },
                data: data_ptr,
            };
        }
    }
    S_OK
}

unsafe fn read_name_array(names_ptr: *const *const u8, count: u32) -> Vec<String> {
    if names_ptr.is_null() || count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count.min(1024) as usize);
    for i in 0..count.min(1024) as usize {
        let p = unsafe { *names_ptr.add(i) };
        if let Some(s) = unsafe { cstr_to_string(p) } {
            out.push(s);
        }
    }
    out
}

unsafe extern "system" fn gs_read_blob_data(
    _this: *mut c_void,
    container: usize,
    blob_names: *const *const u8,
    count_inout: *mut u32,
    blobs_size: usize,
    blob_data: *mut u8,
) -> i32 {
    if count_inout.is_null() {
        return E_POINTER;
    }
    let count = unsafe { *count_inout };
    let names = unsafe { read_name_array(blob_names, count) };
    gs_event(|| format!("ReadBlobData(sync, container=0x{container:x}, names={names:?}, buffer={blobs_size})"));
    match gs_collect_blobs(container, &names) {
        Ok(blobs) => {
            let hr = unsafe { gs_pack_blobs_into_buffer(&blobs, blob_data, blobs_size) };
            if hr == S_OK {
                unsafe { *count_inout = blobs.len() as u32 };
            }
            gs_event(|| format!("ReadBlobData(sync) -> hr=0x{:08x}", hr as u32));
            hr
        }
        Err(hr) => hr,
    }
}

unsafe extern "system" fn gs_read_blob_data_async(
    _this: *mut c_void,
    container: usize,
    blob_names: *const *const u8,
    count: u32,
    block: *mut XAsyncBlock,
) -> i32 {
    let names = unsafe { read_name_array(blob_names, count) };
    gs_event(|| format!("ReadBlobDataAsync(container=0x{container:x}, names={names:?})"));
    match gs_collect_blobs(container, &names) {
        Ok(blobs) => {
            // Serialize as u32 count, then [u32 name_len, name_bytes, u32 data_len, data_bytes]...
            let mut payload = Vec::new();
            payload.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
            let packed_len = gs_packed_len(&blobs);
            for (name, data) in blobs {
                payload.extend_from_slice(&(name.len() as u32).to_le_bytes());
                payload.extend_from_slice(name.as_bytes());
                payload.extend_from_slice(&(data.len() as u32).to_le_bytes());
                payload.extend_from_slice(&data);
            }
            // `XAsyncGetResultSize` is what titles size the `ReadBlobDataResult` buffer from,
            // and that buffer holds the packed `XGameSaveBlob` layout, which is larger than
            // this payload (24 B header + NUL per blob vs. 8 B of lengths). The parser reads by
            // count, so the zero padding is ignored.
            payload.resize(payload.len().max(packed_len), 0);
            begin_payload_async(block, &GS_READ_IDENTITY, S_OK, payload)
        }
        Err(hr) => begin_payload_async(block, &GS_READ_IDENTITY, hr, Vec::new()),
    }
}

unsafe extern "system" fn gs_read_blob_data_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    blobs_size: usize,
    blob_data: *mut u8,
    count_out: *mut u32,
) -> i32 {
    let mut payload_len = 0usize;
    let hr = unsafe { xasync_get_result_size(block, &mut payload_len) };
    if hr != S_OK {
        return hr;
    }
    let mut raw = vec![0u8; payload_len];
    let mut written = 0usize;
    let hr = unsafe {
        xasync_get_result(
            block,
            &GS_READ_IDENTITY as *const u8 as *const c_void,
            raw.len(),
            raw.as_mut_ptr() as *mut c_void,
            &mut written,
        )
    };
    if hr != S_OK {
        return hr;
    }
    if written < 4 {
        return E_FAIL;
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut blobs = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > written {
            return E_FAIL;
        }
        let nlen = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + nlen + 4 > written {
            return E_FAIL;
        }
        let name = String::from_utf8_lossy(&raw[pos..pos + nlen]).into_owned();
        pos += nlen;
        let dlen = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + dlen > written {
            return E_FAIL;
        }
        blobs.push((name, raw[pos..pos + dlen].to_vec()));
        pos += dlen;
    }
    let hr = unsafe { gs_pack_blobs_into_buffer(&blobs, blob_data, blobs_size) };
    if hr == S_OK && !count_out.is_null() {
        unsafe { *count_out = blobs.len() as u32 };
    }
    if hr == S_OK && blobs.iter().any(|(n, _)| n == "Save Game Data") {
        crate::profile_watch::note_read_ok();
    }
    gs_event(|| {
        let sizes: Vec<String> = blobs.iter().map(|(n, d)| format!("{n:?}={}", d.len())).collect();
        format!("ReadBlobDataResult(buffer={blobs_size}) -> hr=0x{:08x} [{}]", hr as u32, sizes.join(", "))
    });
    hr
}

unsafe extern "system" fn gs_create_update(
    _this: *mut c_void,
    container: usize,
    display_name: *const u8,
    out: *mut usize,
) -> i32 {
    let mut g = lock(gs_state());
    let Some(cname) = g.open_containers.get(&container).cloned() else {
        return E_INVALIDARG;
    };
    let dname = unsafe { cstr_to_string(display_name) }.unwrap_or_else(|| cname.clone());
    let h = g.alloc_handle();
    gs_event(|| format!("CreateUpdate(container=0x{container:x} {cname:?}, display={dname:?}) -> update=0x{h:x}"));
    g.open_updates.insert(
        h,
        GsUpdate {
            container_name: cname,
            display_name: dname,
            writes: HashMap::new(),
            deletes: Vec::new(),
        },
    );
    unsafe { write_out(out, h) }
}

unsafe extern "system" fn gs_close_update(_this: *mut c_void, handle: usize) {
    gs_event(|| format!("CloseUpdate(update=0x{handle:x})"));
    lock(gs_state()).open_updates.remove(&handle);
}

unsafe extern "system" fn gs_submit_blob_write(
    _this: *mut c_void,
    update: usize,
    blob_name: *const u8,
    data: *const u8,
    byte_count: usize,
) -> i32 {
    let Some(name) = (unsafe { cstr_to_string(blob_name) }) else {
        return E_INVALIDARG;
    };
    let bytes = if data.is_null() || byte_count == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, byte_count) }.to_vec()
    };
    gs_event(|| format!("SubmitBlobWrite(update=0x{update:x}, {name:?}, {} bytes)", bytes.len()));
    let mut g = lock(gs_state());
    let Some(u) = g.open_updates.get_mut(&update) else {
        return E_INVALIDARG;
    };
    u.writes.insert(name, bytes);
    S_OK
}

unsafe extern "system" fn gs_submit_blob_delete(
    _this: *mut c_void,
    update: usize,
    blob_name: *const u8,
) -> i32 {
    let Some(name) = (unsafe { cstr_to_string(blob_name) }) else {
        return E_INVALIDARG;
    };
    let mut g = lock(gs_state());
    let Some(u) = g.open_updates.get_mut(&update) else {
        return E_INVALIDARG;
    };
    u.writes.remove(&name);
    u.deletes.push(name);
    S_OK
}

fn gs_commit_update(update: usize, label: &str) -> i32 {
    gs_event(|| format!("{label}(update=0x{update:x})"));
    let mut g = lock(gs_state());
    let Some(u) = g.open_updates.get(&update) else {
        return E_INVALIDARG;
    };
    let cname = u.container_name.clone();
    let dname = u.display_name.clone();
    let writes = u.writes.clone();
    let deletes = u.deletes.clone();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let entry = g.containers.entry(cname.clone()).or_insert_with(|| GsContainer {
        display_name: dname.clone(),
        blobs: HashMap::new(),
        last_modified: now,
    });
    entry.display_name = dname;
    entry.last_modified = now;
    for k in deletes {
        entry.blobs.remove(&k);
    }
    for (k, v) in writes {
        entry.blobs.insert(k, v);
    }
    g.persist(&cname);
    S_OK
}

unsafe extern "system" fn gs_submit_update(_this: *mut c_void, update: usize) -> i32 {
    gs_commit_update(update, "SubmitUpdate")
}

unsafe extern "system" fn gs_submit_update_async(
    _this: *mut c_void,
    update: usize,
    block: *mut XAsyncBlock,
) -> i32 {
    let hr = gs_commit_update(update, "SubmitUpdateAsync");
    begin_payload_async(block, &GS_SUBMIT_IDENTITY, hr, Vec::new())
}

/// `SubmitUpdateResult(block)`: the async status of `SubmitUpdateAsync`, logged.
unsafe extern "system" fn gs_submit_update_result(this: *mut c_void, block: *mut XAsyncBlock) -> i32 {
    let hr = unsafe { slot_async_status_only(this, block) };
    gs_event(|| format!("SubmitUpdateResult -> hr=0x{:08x}", hr as u32));
    hr
}

pub mod game_save_slots {
    pub const INIT_PROVIDER: usize = 3;
    pub const INIT_PROVIDER_ASYNC: usize = 4;
    pub const INIT_PROVIDER_RESULT: usize = 5;
    pub const CLOSE_PROVIDER: usize = 6;
    pub const GET_REMAINING_QUOTA: usize = 7;
    pub const GET_REMAINING_QUOTA_ASYNC: usize = 8;
    pub const GET_REMAINING_QUOTA_RESULT: usize = 9;
    pub const DELETE_CONTAINER: usize = 10;
    pub const DELETE_CONTAINER_ASYNC: usize = 11;
    pub const DELETE_CONTAINER_RESULT: usize = 12;
    pub const GET_CONTAINER_INFO: usize = 13;
    pub const ENUMERATE_CONTAINER_INFO: usize = 14;
    pub const ENUMERATE_CONTAINER_INFO_BY_NAME: usize = 15;
    pub const CREATE_CONTAINER: usize = 16;
    pub const CLOSE_CONTAINER: usize = 17;
    pub const ENUMERATE_BLOB_INFO: usize = 18;
    pub const ENUMERATE_BLOB_INFO_BY_NAME: usize = 19;
    pub const READ_BLOB_DATA: usize = 20;
    pub const READ_BLOB_DATA_ASYNC: usize = 21;
    pub const READ_BLOB_DATA_RESULT: usize = 22;
    pub const CREATE_UPDATE: usize = 23;
    pub const CLOSE_UPDATE: usize = 24;
    pub const SUBMIT_BLOB_WRITE: usize = 25;
    pub const SUBMIT_BLOB_DELETE: usize = 26;
    pub const SUBMIT_UPDATE: usize = 27;
    pub const SUBMIT_UPDATE_ASYNC: usize = 28;
    pub const SUBMIT_UPDATE_RESULT: usize = 29;
    pub const COUNT: usize = 30;
}

fn game_save_interface() -> Interface {
    use game_save_slots as s;
    Interface::new(
        "Hamlet XGameSave provider (isolated local store)",
        PROVIDER_GAME_SAVE,
        &[IID_GAME_SAVE],
        s::COUNT,
        &[
            (s::INIT_PROVIDER, gs_init_provider as Slot),
            (s::INIT_PROVIDER_ASYNC, gs_init_provider_async as Slot),
            (s::INIT_PROVIDER_RESULT, gs_init_provider_result as Slot),
            (s::CLOSE_PROVIDER, gs_close_provider as Slot),
            (s::GET_REMAINING_QUOTA, gs_get_remaining_quota as Slot),
            (s::GET_REMAINING_QUOTA_ASYNC, gs_get_remaining_quota_async as Slot),
            (s::GET_REMAINING_QUOTA_RESULT, gs_get_remaining_quota_result as Slot),
            (s::DELETE_CONTAINER, gs_delete_container as Slot),
            (s::DELETE_CONTAINER_ASYNC, gs_delete_container_async as Slot),
            (s::DELETE_CONTAINER_RESULT, slot_async_status_only as Slot),
            (s::GET_CONTAINER_INFO, gs_get_container_info as Slot),
            (s::ENUMERATE_CONTAINER_INFO, gs_enumerate_containers as Slot),
            (s::ENUMERATE_CONTAINER_INFO_BY_NAME, gs_enumerate_containers_by_name as Slot),
            (s::CREATE_CONTAINER, gs_create_container as Slot),
            (s::CLOSE_CONTAINER, gs_close_container as Slot),
            (s::ENUMERATE_BLOB_INFO, gs_enumerate_blobs as Slot),
            (s::ENUMERATE_BLOB_INFO_BY_NAME, gs_enumerate_blobs_by_name as Slot),
            (s::READ_BLOB_DATA, gs_read_blob_data as Slot),
            (s::READ_BLOB_DATA_ASYNC, gs_read_blob_data_async as Slot),
            (s::READ_BLOB_DATA_RESULT, gs_read_blob_data_result as Slot),
            (s::CREATE_UPDATE, gs_create_update as Slot),
            (s::CLOSE_UPDATE, gs_close_update as Slot),
            (s::SUBMIT_BLOB_WRITE, gs_submit_blob_write as Slot),
            (s::SUBMIT_BLOB_DELETE, gs_submit_blob_delete as Slot),
            (s::SUBMIT_UPDATE, gs_submit_update as Slot),
            (s::SUBMIT_UPDATE_ASYNC, gs_submit_update_async as Slot),
            (s::SUBMIT_UPDATE_RESULT, gs_submit_update_result as Slot),
        ],
    )
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// XStore — offline: full game licence, no add-ons, no store UI
// ---------------------------------------------------------------------------------------------

pub const PROVIDER_STORE: Guid =
    guid(0x0dd112ac, 0x7c24, 0x448c, [0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c]);
pub const IID_STORE: Guid =
    guid(0xb09d803c, 0x2414, 0x4a05, [0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44]);
/// Later addition carrying `XStoreAcquireLicenseForDurables` (slots `0x238` / `0x240`); the same
/// object answers it, since the slot numbers continue the main table.
pub const IID_STORE_DURABLES: Guid =
    guid(0x2d42fea5, 0xe71d, 0x4b76, [0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d]);

/// `E_GAMESTORE_NETWORK_ERROR`: every store-service call (UI, purchase, consumables, ids,
/// downloads) fails with this offline.
pub const E_GAMESTORE_NETWORK_ERROR: i32 = 0x8924_5301u32 as i32;
/// `E_GAMESTORE_LICENSE_ACTION_NOT_APPLICABLE_TO_PRODUCT`: no add-on licence exists offline.
pub const E_GAMESTORE_LICENSE_ACTION_NOT_APPLICABLE_TO_PRODUCT: i32 = 0x8924_5300u32 as i32;
/// `E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER`: no installed package belongs to a store id.
pub const E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER: i32 = 0x8924_5208u32 as i32;

/// Store id reported for the offline game licence (fits `STORE_SKU_ID_SIZE` = 18 with its NUL).
pub const STORE_SKU_ID: &str = "HAMLETOFFLINE0001";
/// `expirationDate` of the offline licence: never expires.
pub const STORE_LICENSE_EXPIRATION: i64 = i64::MAX;

/// Public `XStoreGameLicense` (0x68 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StoreGameLicense {
    pub sku_store_id: [u8; 18],
    pub is_active: bool,
    pub is_trial_owned_by_this_user: bool,
    pub is_disc_license: bool,
    pub is_trial: bool,
    pub trial_time_remaining_in_seconds: u32,
    pub trial_unique_id: [u8; 64],
    pub expiration_date: i64,
}

const _: () = assert!(std::mem::size_of::<StoreGameLicense>() == 0x68);

/// The licence every `XStoreQueryGameLicenseResult` returns: full, active, not a trial.
pub fn offline_game_license() -> StoreGameLicense {
    let mut sku = [0u8; 18];
    sku[..STORE_SKU_ID.len()].copy_from_slice(STORE_SKU_ID.as_bytes());
    StoreGameLicense {
        sku_store_id: sku,
        is_active: true,
        is_trial_owned_by_this_user: false,
        is_disc_license: false,
        is_trial: false,
        trial_time_remaining_in_seconds: 0,
        trial_unique_id: [0; 64],
        expiration_date: STORE_LICENSE_EXPIRATION,
    }
}

/// Field-by-field image of a licence (padding stays zero).
fn license_bytes(l: &StoreGameLicense) -> Vec<u8> {
    let mut b = vec![0u8; std::mem::size_of::<StoreGameLicense>()];
    b[0x00..0x12].copy_from_slice(&l.sku_store_id);
    b[0x12] = l.is_active as u8;
    b[0x13] = l.is_trial_owned_by_this_user as u8;
    b[0x14] = l.is_disc_license as u8;
    b[0x15] = l.is_trial as u8;
    b[0x18..0x1c].copy_from_slice(&l.trial_time_remaining_in_seconds.to_le_bytes());
    b[0x1c..0x5c].copy_from_slice(&l.trial_unique_id);
    b[0x60..0x68].copy_from_slice(&l.expiration_date.to_le_bytes());
    b
}

static STORE_LICENSE_IDENTITY: u8 = 0;
static STORE_QUERY_IDENTITY: u8 = 0;
static STORE_UPDATES_IDENTITY: u8 = 0;
static STORE_FAILED_IDENTITY: u8 = 0;

/// Product-query handles the provider has handed out (all empty).
fn store_product_queries() -> &'static Mutex<HashSet<usize>> {
    static Q: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    Q.get_or_init(Default::default)
}

fn store_event(message: impl FnOnce() -> String) {
    static SITE: AtomicUsize = AtomicUsize::new(0);
    crate::callstats::event_limited(&SITE, 64, || format!("XStore {}", message()));
}

/// Complete `block` with `hr` and no payload (offline failure).
fn store_fail_async(block: *mut XAsyncBlock, what: &'static str, hr: i32) -> i32 {
    store_event(|| format!("{what} -> {hr:#010x} (offline)"));
    begin_payload_async(block, &STORE_FAILED_IDENTITY, hr, Vec::new())
}

unsafe extern "system" fn store_create_context(_this: *mut c_void, _user: usize, out: *mut usize) -> i32 {
    store_event(|| "CreateContext".into());
    unsafe { write_out(out, next_handle_value()) }
}

unsafe extern "system" fn store_close_handle(_this: *mut c_void, _handle: usize) {}

unsafe extern "system" fn store_close_products_query(_this: *mut c_void, handle: usize) {
    lock(store_product_queries()).remove(&handle);
}

/// `QueryAssociatedProductsAsync` / `QueryEntitledProductsAsync(ctx, kinds, maxPerPage, async)`.
unsafe extern "system" fn store_query_products_async(
    _this: *mut c_void,
    _ctx: usize,
    kinds: u32,
    _max_per_page: u32,
    block: *mut XAsyncBlock,
) -> i32 {
    store_event(|| format!("product query kinds={kinds:#x} -> empty"));
    let handle = next_handle_value();
    lock(store_product_queries()).insert(handle);
    begin_payload_async(block, &STORE_QUERY_IDENTITY, S_OK, value_bytes(handle))
}

unsafe extern "system" fn store_query_products_result(_this: *mut c_void, block: *mut XAsyncBlock, out: *mut usize) -> i32 {
    unsafe { payload_result(block, &STORE_QUERY_IDENTITY, out) }
}

/// `XStoreEnumerateProductsQuery(handle, context, callback)`: no products, callback never runs.
unsafe extern "system" fn store_enumerate_products(
    _this: *mut c_void,
    _handle: usize,
    _context: *mut c_void,
    _callback: *const c_void,
) -> i32 {
    S_OK
}

/// `XStoreProductsQueryNextPageAsync(handle, async)`: there is never a next page.
unsafe extern "system" fn store_next_page_async(_this: *mut c_void, _handle: usize, block: *mut XAsyncBlock) -> i32 {
    store_fail_async(block, "ProductsQueryNextPageAsync", E_ILLEGAL_METHOD_CALL)
}

/// `Result(async, out handle)` of an operation that completed with a failure.
unsafe extern "system" fn store_failed_result(_this: *mut c_void, block: *mut XAsyncBlock, _out: *mut c_void) -> i32 {
    unsafe {
        xasync_get_result(
            block,
            &STORE_FAILED_IDENTITY as *const u8 as *const c_void,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
}

/// `Result(async, size, buffer)` / `ResultSize(async, out)` of a failed operation.
unsafe extern "system" fn store_failed_result_sized(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    _size: usize,
    _buffer: *mut c_void,
) -> i32 {
    unsafe { store_failed_result(this, block, std::ptr::null_mut()) }
}

/// `AcquireLicenseForPackageAsync` / `AcquireLicenseForDurablesAsync(ctx, id, async)`.
unsafe extern "system" fn store_acquire_license_async(
    _this: *mut c_void,
    _ctx: usize,
    _id: *const u8,
    block: *mut XAsyncBlock,
) -> i32 {
    store_fail_async(block, "AcquireLicense", E_GAMESTORE_LICENSE_ACTION_NOT_APPLICABLE_TO_PRODUCT)
}

unsafe extern "system" fn store_is_license_valid(_this: *mut c_void, _license: usize) -> bool {
    true
}

unsafe extern "system" fn store_query_game_license_async(_this: *mut c_void, _ctx: usize, block: *mut XAsyncBlock) -> i32 {
    store_event(|| "QueryGameLicenseAsync -> full licence".into());
    begin_payload_async(block, &STORE_LICENSE_IDENTITY, S_OK, license_bytes(&offline_game_license()))
}

unsafe extern "system" fn store_query_game_license_result(
    _this: *mut c_void,
    block: *mut XAsyncBlock,
    out: *mut StoreGameLicense,
) -> i32 {
    if !out.is_null() {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, std::mem::size_of::<StoreGameLicense>()) };
    }
    unsafe { payload_result(block, &STORE_LICENSE_IDENTITY, out) }
}

/// `(ctx, id, async)`: consumable balance, product page UI.
unsafe extern "system" fn store_fail_ctx_id_async(_this: *mut c_void, _ctx: usize, _id: *const u8, block: *mut XAsyncBlock) -> i32 {
    store_fail_async(block, "store service call", E_GAMESTORE_NETWORK_ERROR)
}

/// `ReportConsumableFulfillmentAsync(ctx, id, quantity, &trackingId, async)`.
unsafe extern "system" fn store_report_fulfillment_async(
    _this: *mut c_void,
    _ctx: usize,
    _id: *const u8,
    _quantity: u32,
    _tracking_id: *const Guid,
    block: *mut XAsyncBlock,
) -> i32 {
    store_fail_async(block, "ReportConsumableFulfillmentAsync", E_GAMESTORE_NETWORK_ERROR)
}

/// `GetUserCollectionsIdAsync` / `GetUserPurchaseIdAsync(ctx, ticket, publisherUserId, async)`.
unsafe extern "system" fn store_get_user_id_async(
    _this: *mut c_void,
    _ctx: usize,
    _ticket: *const u8,
    _publisher_user_id: *const u8,
    block: *mut XAsyncBlock,
) -> i32 {
    store_fail_async(block, "GetUser*IdAsync", E_GAMESTORE_NETWORK_ERROR)
}

/// `ShowPurchaseUIAsync(ctx, storeId, name, extendedJson, async)`.
unsafe extern "system" fn store_show_purchase_ui_async(
    _this: *mut c_void,
    _ctx: usize,
    _store_id: *const u8,
    _name: *const u8,
    _json: *const u8,
    block: *mut XAsyncBlock,
) -> i32 {
    store_fail_async(block, "ShowPurchaseUIAsync", E_GAMESTORE_NETWORK_ERROR)
}

/// `ShowRedeemTokenUIAsync(ctx, token, allowedIds, count, disallowCsv, async)`.
unsafe extern "system" fn store_show_redeem_token_ui_async(
    _this: *mut c_void,
    _ctx: usize,
    _token: *const u8,
    _ids: *const *const u8,
    _count: usize,
    _disallow_csv: bool,
    block: *mut XAsyncBlock,
) -> i32 {
    store_fail_async(block, "ShowRedeemTokenUIAsync", E_GAMESTORE_NETWORK_ERROR)
}

unsafe extern "system" fn store_query_updates_async(_this: *mut c_void, _ctx: usize, block: *mut XAsyncBlock) -> i32 {
    store_event(|| "QueryGameAndDlcPackageUpdatesAsync -> none".into());
    begin_payload_async(block, &STORE_UPDATES_IDENTITY, S_OK, Vec::new())
}

/// `ResultCount(async, out count)`: completed operations with nothing to report.
unsafe extern "system" fn store_result_count_zero(_this: *mut c_void, block: *mut XAsyncBlock, out: *mut u32) -> i32 {
    let hr = unsafe { xasync_get_status(block, false) };
    if hr < 0 {
        return hr;
    }
    unsafe { write_out(out, 0) }
}

/// `Result(async, count, out array)` for an empty result: writes nothing.
unsafe extern "system" fn store_result_empty(_this: *mut c_void, block: *mut XAsyncBlock, _count: u32, _out: *mut c_void) -> i32 {
    unsafe {
        xasync_get_result(
            block,
            &STORE_UPDATES_IDENTITY as *const u8 as *const c_void,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
}

/// `DownloadAndInstallPackage(s/Updates)Async(ctx, ids, count, async)`.
unsafe extern "system" fn store_download_async(
    _this: *mut c_void,
    _ctx: usize,
    _ids: *const *const u8,
    _count: usize,
    block: *mut XAsyncBlock,
) -> i32 {
    store_fail_async(block, "DownloadAndInstall*Async", E_GAMESTORE_NETWORK_ERROR)
}

/// `XStoreQueryPackageIdentifier(storeId, size, out)`: no add-on package is installed.
unsafe extern "system" fn store_query_package_identifier(
    _this: *mut c_void,
    _store_id: *const u8,
    _size: usize,
    _out: *mut u8,
) -> i32 {
    store_event(|| "QueryPackageIdentifier -> no package".into());
    E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER
}

/// `Register{GameLicenseChanged,PackageLicenseLost}(handle, queue, context, callback, token)`.
unsafe extern "system" fn store_register_inert(
    _this: *mut c_void,
    _handle: usize,
    _queue: usize,
    _context: *mut c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    unsafe { register_inert(token) }
}

/// `Unregister*(handle, token, wait)`.
unsafe extern "system" fn store_unregister_inert(_this: *mut c_void, _handle: usize, _token: u64, _wait: bool) -> bool {
    true
}

pub mod store_slots {
    pub const CREATE_CONTEXT: usize = 0x18 / 8;
    pub const CLOSE_CONTEXT_HANDLE: usize = 0x20 / 8;
    pub const QUERY_ASSOCIATED_PRODUCTS_ASYNC: usize = 0x28 / 8;
    pub const QUERY_ASSOCIATED_PRODUCTS_RESULT: usize = 0x30 / 8;
    pub const QUERY_ENTITLED_PRODUCTS_ASYNC: usize = 0x48 / 8;
    pub const QUERY_ENTITLED_PRODUCTS_RESULT: usize = 0x50 / 8;
    pub const ENUMERATE_PRODUCTS_QUERY: usize = 0x78 / 8;
    pub const PRODUCTS_QUERY_HAS_MORE_PAGES: usize = 0x80 / 8;
    pub const PRODUCTS_QUERY_NEXT_PAGE_ASYNC: usize = 0x88 / 8;
    pub const PRODUCTS_QUERY_NEXT_PAGE_RESULT: usize = 0x90 / 8;
    pub const CLOSE_PRODUCTS_QUERY_HANDLE: usize = 0x98 / 8;
    pub const ACQUIRE_LICENSE_FOR_PACKAGE_ASYNC: usize = 0xa0 / 8;
    pub const ACQUIRE_LICENSE_FOR_PACKAGE_RESULT: usize = 0xa8 / 8;
    pub const IS_LICENSE_VALID: usize = 0xb0 / 8;
    pub const CLOSE_LICENSE_HANDLE: usize = 0xb8 / 8;
    pub const QUERY_GAME_LICENSE_ASYNC: usize = 0xe0 / 8;
    pub const QUERY_GAME_LICENSE_RESULT: usize = 0xe8 / 8;
    pub const QUERY_CONSUMABLE_BALANCE_ASYNC: usize = 0x108 / 8;
    pub const QUERY_CONSUMABLE_BALANCE_RESULT: usize = 0x110 / 8;
    pub const REPORT_CONSUMABLE_FULFILLMENT_ASYNC: usize = 0x118 / 8;
    pub const GET_USER_COLLECTIONS_ID_ASYNC: usize = 0x128 / 8;
    pub const GET_USER_COLLECTIONS_ID_RESULT_SIZE: usize = 0x130 / 8;
    pub const GET_USER_COLLECTIONS_ID_RESULT: usize = 0x138 / 8;
    pub const GET_USER_PURCHASE_ID_ASYNC: usize = 0x140 / 8;
    pub const GET_USER_PURCHASE_ID_RESULT_SIZE: usize = 0x148 / 8;
    pub const GET_USER_PURCHASE_ID_RESULT: usize = 0x150 / 8;
    pub const SHOW_PURCHASE_UI_ASYNC: usize = 0x188 / 8;
    pub const SHOW_REDEEM_TOKEN_UI_ASYNC: usize = 0x1a8 / 8;
    pub const QUERY_GAME_AND_DLC_PACKAGE_UPDATES_ASYNC: usize = 0x1b8 / 8;
    pub const QUERY_GAME_AND_DLC_PACKAGE_UPDATES_RESULT_COUNT: usize = 0x1c0 / 8;
    pub const QUERY_GAME_AND_DLC_PACKAGE_UPDATES_RESULT: usize = 0x1c8 / 8;
    pub const DOWNLOAD_AND_INSTALL_PACKAGE_UPDATES_ASYNC: usize = 0x1e0 / 8;
    pub const DOWNLOAD_AND_INSTALL_PACKAGE_UPDATES_RESULT: usize = 0x1e8 / 8;
    pub const DOWNLOAD_AND_INSTALL_PACKAGES_ASYNC: usize = 0x1f0 / 8;
    pub const DOWNLOAD_AND_INSTALL_PACKAGES_RESULT_COUNT: usize = 0x1f8 / 8;
    pub const DOWNLOAD_AND_INSTALL_PACKAGES_RESULT: usize = 0x200 / 8;
    pub const QUERY_PACKAGE_IDENTIFIER: usize = 0x208 / 8;
    pub const REGISTER_GAME_LICENSE_CHANGED: usize = 0x210 / 8;
    pub const UNREGISTER_GAME_LICENSE_CHANGED: usize = 0x218 / 8;
    pub const REGISTER_PACKAGE_LICENSE_LOST: usize = 0x220 / 8;
    pub const UNREGISTER_PACKAGE_LICENSE_LOST: usize = 0x228 / 8;
    pub const SHOW_PRODUCT_PAGE_UI_ASYNC: usize = 0x258 / 8;
    pub const ACQUIRE_LICENSE_FOR_DURABLES_ASYNC: usize = 0x238 / 8;
    pub const ACQUIRE_LICENSE_FOR_DURABLES_RESULT: usize = 0x240 / 8;
    /// Highest SDK slot is `0x298`.
    pub const COUNT: usize = 0x298 / 8 + 1;
}

fn store_interface() -> Interface {
    use store_slots as s;
    Interface::new(
        "Hamlet XStore provider (offline, full licence, no add-ons)",
        PROVIDER_STORE,
        &[IID_STORE, IID_STORE_DURABLES],
        s::COUNT,
        &[
            (s::CREATE_CONTEXT, store_create_context as Slot),
            (s::CLOSE_CONTEXT_HANDLE, store_close_handle as Slot),
            (s::QUERY_ASSOCIATED_PRODUCTS_ASYNC, store_query_products_async as Slot),
            (s::QUERY_ASSOCIATED_PRODUCTS_RESULT, store_query_products_result as Slot),
            (s::QUERY_ENTITLED_PRODUCTS_ASYNC, store_query_products_async as Slot),
            (s::QUERY_ENTITLED_PRODUCTS_RESULT, store_query_products_result as Slot),
            (s::ENUMERATE_PRODUCTS_QUERY, store_enumerate_products as Slot),
            (s::PRODUCTS_QUERY_HAS_MORE_PAGES, return_false as Slot),
            (s::PRODUCTS_QUERY_NEXT_PAGE_ASYNC, store_next_page_async as Slot),
            (s::PRODUCTS_QUERY_NEXT_PAGE_RESULT, store_failed_result as Slot),
            (s::CLOSE_PRODUCTS_QUERY_HANDLE, store_close_products_query as Slot),
            (s::ACQUIRE_LICENSE_FOR_PACKAGE_ASYNC, store_acquire_license_async as Slot),
            (s::ACQUIRE_LICENSE_FOR_PACKAGE_RESULT, store_failed_result as Slot),
            (s::IS_LICENSE_VALID, store_is_license_valid as Slot),
            (s::CLOSE_LICENSE_HANDLE, store_close_handle as Slot),
            (s::QUERY_GAME_LICENSE_ASYNC, store_query_game_license_async as Slot),
            (s::QUERY_GAME_LICENSE_RESULT, store_query_game_license_result as Slot),
            (s::QUERY_CONSUMABLE_BALANCE_ASYNC, store_fail_ctx_id_async as Slot),
            (s::QUERY_CONSUMABLE_BALANCE_RESULT, store_failed_result as Slot),
            (s::REPORT_CONSUMABLE_FULFILLMENT_ASYNC, store_report_fulfillment_async as Slot),
            (s::GET_USER_COLLECTIONS_ID_ASYNC, store_get_user_id_async as Slot),
            (s::GET_USER_COLLECTIONS_ID_RESULT_SIZE, store_failed_result as Slot),
            (s::GET_USER_COLLECTIONS_ID_RESULT, store_failed_result_sized as Slot),
            (s::GET_USER_PURCHASE_ID_ASYNC, store_get_user_id_async as Slot),
            (s::GET_USER_PURCHASE_ID_RESULT_SIZE, store_failed_result as Slot),
            (s::GET_USER_PURCHASE_ID_RESULT, store_failed_result_sized as Slot),
            (s::SHOW_PURCHASE_UI_ASYNC, store_show_purchase_ui_async as Slot),
            (s::SHOW_REDEEM_TOKEN_UI_ASYNC, store_show_redeem_token_ui_async as Slot),
            (s::QUERY_GAME_AND_DLC_PACKAGE_UPDATES_ASYNC, store_query_updates_async as Slot),
            (s::QUERY_GAME_AND_DLC_PACKAGE_UPDATES_RESULT_COUNT, store_result_count_zero as Slot),
            (s::QUERY_GAME_AND_DLC_PACKAGE_UPDATES_RESULT, store_result_empty as Slot),
            (s::DOWNLOAD_AND_INSTALL_PACKAGE_UPDATES_ASYNC, store_download_async as Slot),
            (s::DOWNLOAD_AND_INSTALL_PACKAGE_UPDATES_RESULT, store_failed_result as Slot),
            (s::DOWNLOAD_AND_INSTALL_PACKAGES_ASYNC, store_download_async as Slot),
            (s::DOWNLOAD_AND_INSTALL_PACKAGES_RESULT_COUNT, store_failed_result as Slot),
            (s::DOWNLOAD_AND_INSTALL_PACKAGES_RESULT, store_failed_result_sized as Slot),
            (s::QUERY_PACKAGE_IDENTIFIER, store_query_package_identifier as Slot),
            (s::REGISTER_GAME_LICENSE_CHANGED, store_register_inert as Slot),
            (s::UNREGISTER_GAME_LICENSE_CHANGED, store_unregister_inert as Slot),
            (s::REGISTER_PACKAGE_LICENSE_LOST, store_register_inert as Slot),
            (s::UNREGISTER_PACKAGE_LICENSE_LOST, store_unregister_inert as Slot),
            (s::SHOW_PRODUCT_PAGE_UI_ASYNC, store_fail_ctx_id_async as Slot),
            (s::ACQUIRE_LICENSE_FOR_DURABLES_ASYNC, store_acquire_license_async as Slot),
            (s::ACQUIRE_LICENSE_FOR_DURABLES_RESULT, store_failed_result as Slot),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Receiver, Sender, channel};

    /// Resolve `(provider, iid)` exactly as a thunk would.
    fn query(provider: Guid, iid: Guid) -> (i32, *mut c_void) {
        let mut out = std::ptr::null_mut();
        let hr = unsafe { query_api_impl(&provider, &iid, &mut out) };
        (hr, out)
    }

    fn object(provider: Guid, iid: Guid) -> *mut c_void {
        let (hr, obj) = query(provider, iid);
        assert_eq!(hr, S_OK, "QueryApiImpl({}, {})", provider.to_braced_string(), iid.to_braced_string());
        assert!(!obj.is_null());
        obj
    }

    /// Read vtable slot `index` of a COM object as a typed function pointer.
    unsafe fn slot<F: Copy>(obj: *mut c_void, index: usize) -> F {
        assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
        unsafe {
            let vtbl = *(obj as *const *const usize);
            std::mem::transmute_copy::<usize, F>(&*vtbl.add(index))
        }
    }

    fn tq() -> *mut c_void {
        object(PROVIDER_TASK_QUEUE, PROVIDER_TASK_QUEUE)
    }

    type CreateFn = unsafe extern "system" fn(*mut c_void, u32, u32, *mut usize) -> i32;
    type SubmitFn =
        unsafe extern "system" fn(*mut c_void, usize, u32, *mut c_void, Option<TaskQueueCallback>) -> i32;
    type DispatchFn = unsafe extern "system" fn(*mut c_void, usize, u32, u32) -> bool;
    type CloseFn = unsafe extern "system" fn(*mut c_void, usize);
    type BeginFn = unsafe extern "system" fn(
        *mut c_void,
        *mut XAsyncBlock,
        *mut c_void,
        *const c_void,
        *const u8,
        Option<XAsyncProvider>,
    ) -> i32;
    type ScheduleFn = unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, u32) -> i32;
    type CompleteFn = unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, i32, usize);
    type GetResultFn =
        unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *const c_void, usize, *mut c_void, *mut usize) -> i32;
    type GetStatusFn = unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, bool) -> i32;

    fn new_block(queue: usize, context: *mut c_void, callback: Option<XAsyncCompletionRoutine>) -> Box<XAsyncBlock> {
        Box::new(XAsyncBlock { queue, context, callback, internal: [0; 32] })
    }

    #[test]
    fn store_provider_serves_both_iids_and_an_offline_full_licence() {
        use store_slots as s;
        // Both IIDs the title links resolve to the one store object.
        let store = object(PROVIDER_STORE, IID_STORE);
        let durables = object(PROVIDER_STORE, IID_STORE_DURABLES);
        assert_eq!(store, durables);
        assert_eq!(PROVIDER_STORE.to_braced_string(), "{0dd112ac-7c24-448c-b92b-3960fb5bd30c}");
        assert_eq!(IID_STORE.to_braced_string(), "{b09d803c-2414-4a05-82c6-66dfdc9e9a44}");
        assert_eq!(IID_STORE_DURABLES.to_braced_string(), "{2d42fea5-e71d-4b76-97cd-c50afbb3ae5d}");
        let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 = unsafe { slot(store, 0) };
        let mut again = std::ptr::null_mut();
        assert_eq!(unsafe { qi(store, &IID_STORE_DURABLES, &mut again) }, S_OK);
        assert_eq!(again, store);
        assert_eq!(query(PROVIDER_STORE, PROVIDER_STORE).0, E_NOINTERFACE);

        // XStoreCreateContext -> non-zero handle.
        let create: unsafe extern "system" fn(*mut c_void, usize, *mut usize) -> i32 = unsafe { slot(store, s::CREATE_CONTEXT) };
        let mut ctx = 0usize;
        assert_eq!(unsafe { create(store, local_user_handle(), &mut ctx) }, S_OK);
        assert_ne!(ctx, 0);

        // QueryGameLicenseAsync / Result roundtrip: full, active, never expiring.
        let lic_async: unsafe extern "system" fn(*mut c_void, usize, *mut XAsyncBlock) -> i32 =
            unsafe { slot(store, s::QUERY_GAME_LICENSE_ASYNC) };
        let lic_result: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut StoreGameLicense) -> i32 =
            unsafe { slot(store, s::QUERY_GAME_LICENSE_RESULT) };
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { lic_async(store, ctx, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, S_OK);
        let mut raw = [0xFFu8; 0x68];
        assert_eq!(unsafe { lic_result(store, &mut *block, raw.as_mut_ptr() as *mut StoreGameLicense) }, S_OK);
        assert_eq!(&raw[..STORE_SKU_ID.len()], STORE_SKU_ID.as_bytes());
        assert_eq!(raw[STORE_SKU_ID.len()], 0, "sku id is NUL-terminated");
        assert_eq!(raw[0x12], 1, "isActive");
        assert_eq!(raw[0x13], 0, "isTrialOwnedByThisUser");
        assert_eq!(raw[0x14], 0, "isDiscLicense");
        assert_eq!(raw[0x15], 0, "isTrial");
        assert_eq!(u32::from_le_bytes(raw[0x18..0x1c].try_into().unwrap()), 0);
        assert!(raw[0x1c..0x5c].iter().all(|&b| b == 0), "trialUniqueId empty");
        assert_eq!(i64::from_le_bytes(raw[0x60..0x68].try_into().unwrap()), i64::MAX);

        // Durable licences (the second IID's slots) complete with the offline failure.
        let durable_async: unsafe extern "system" fn(*mut c_void, usize, *const u8, *mut XAsyncBlock) -> i32 =
            unsafe { slot(durables, s::ACQUIRE_LICENSE_FOR_DURABLES_ASYNC) };
        let durable_result: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> i32 =
            unsafe { slot(durables, s::ACQUIRE_LICENSE_FOR_DURABLES_RESULT) };
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { durable_async(durables, ctx, c"9NBLGGH00000".as_ptr() as *const u8, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, E_GAMESTORE_LICENSE_ACTION_NOT_APPLICABLE_TO_PRODUCT);
        let mut lic = 0usize;
        assert_eq!(unsafe { durable_result(durables, &mut *block, &mut lic) }, E_GAMESTORE_LICENSE_ACTION_NOT_APPLICABLE_TO_PRODUCT);

        // Empty entitled-product query: a handle, no products, no more pages.
        let ent_async: unsafe extern "system" fn(*mut c_void, usize, u32, u32, *mut XAsyncBlock) -> i32 =
            unsafe { slot(store, s::QUERY_ENTITLED_PRODUCTS_ASYNC) };
        let ent_result: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> i32 =
            unsafe { slot(store, s::QUERY_ENTITLED_PRODUCTS_RESULT) };
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { ent_async(store, ctx, 0x1FF, 25, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, S_OK);
        let mut q = 0usize;
        assert_eq!(unsafe { ent_result(store, &mut *block, &mut q) }, S_OK);
        assert_ne!(q, 0);
        let more: unsafe extern "system" fn(*mut c_void, usize) -> bool = unsafe { slot(store, s::PRODUCTS_QUERY_HAS_MORE_PAGES) };
        assert!(!unsafe { more(store, q) });

        // Package updates: none.
        let upd_async: unsafe extern "system" fn(*mut c_void, usize, *mut XAsyncBlock) -> i32 =
            unsafe { slot(store, s::QUERY_GAME_AND_DLC_PACKAGE_UPDATES_ASYNC) };
        let upd_count: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut u32) -> i32 =
            unsafe { slot(store, s::QUERY_GAME_AND_DLC_PACKAGE_UPDATES_RESULT_COUNT) };
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { upd_async(store, ctx, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, S_OK);
        let mut n = 7u32;
        assert_eq!(unsafe { upd_count(store, &mut *block, &mut n) }, S_OK);
        assert_eq!(n, 0);

        // Store UI fails offline; the licence-changed callback registers inertly.
        let ui: unsafe extern "system" fn(*mut c_void, usize, *const u8, *const u8, *const u8, *mut XAsyncBlock) -> i32 =
            unsafe { slot(store, s::SHOW_PURCHASE_UI_ASYNC) };
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { ui(store, ctx, c"x".as_ptr() as *const u8, std::ptr::null(), std::ptr::null(), &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, E_GAMESTORE_NETWORK_ERROR);
        let reg: unsafe extern "system" fn(*mut c_void, usize, usize, *mut c_void, *const c_void, *mut u64) -> i32 =
            unsafe { slot(store, s::REGISTER_GAME_LICENSE_CHANGED) };
        let mut token = 0u64;
        assert_eq!(unsafe { reg(store, ctx, 0, std::ptr::null_mut(), std::ptr::null(), &mut token) }, S_OK);
        assert_ne!(token, 0);
        let pkg: unsafe extern "system" fn(*mut c_void, *const u8, usize, *mut u8) -> i32 =
            unsafe { slot(store, s::QUERY_PACKAGE_IDENTIFIER) };
        let mut buf = [0u8; 64];
        assert_eq!(unsafe { pkg(store, c"9NBLGGH00000".as_ptr() as *const u8, buf.len(), buf.as_mut_ptr()) }, E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER);
        let close: unsafe extern "system" fn(*mut c_void, usize) = unsafe { slot(store, s::CLOSE_CONTEXT_HANDLE) };
        unsafe { close(store, ctx) };
    }

    #[test]
    fn query_api_impl_resolves_boot_trace_pairs() {
        let pairs = [
            (PROVIDER_TASK_QUEUE, PROVIDER_TASK_QUEUE),
            (PROVIDER_NETWORKING, IID_NETWORKING),
            (PROVIDER_USER, PROVIDER_USER),
            (PROVIDER_PERSISTENT_LOCAL_STORAGE, IID_PERSISTENT_LOCAL_STORAGE),
            (PROVIDER_USER, IID_USER_GAMERTAG),
            (PROVIDER_SYSTEM, IID_SYSTEM),
            (PROVIDER_PACKAGE, IID_PACKAGE),
            (PROVIDER_GAME, IID_GAME),
            (PROVIDER_ERROR, PROVIDER_ERROR),
        ];
        for (p, i) in pairs {
            let obj = object(p, i);
            // QueryInterface on the returned object answers the same IID and IUnknown.
            let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
                unsafe { slot(obj, 0) };
            let mut again = std::ptr::null_mut();
            assert_eq!(unsafe { qi(obj, &i, &mut again) }, S_OK);
            assert_eq!(again, obj);
            assert_eq!(unsafe { qi(obj, &IID_IUNKNOWN, &mut again) }, S_OK);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = unsafe { slot(obj, 2) };
            assert_eq!(unsafe { release(obj) }, 1);
        }
        // The task-queue string in the trace parses to the same identity.
        assert_eq!(PROVIDER_TASK_QUEUE.to_braced_string(), "{073b7dcb-1fcf-4030-94be-e3c9eb623428}");
        assert_eq!(IID_PERSISTENT_LOCAL_STORAGE.to_braced_string(), "{41a4e10c-5a7e-41d9-8c37-37bde62a07d6}");
    }

    #[test]
    fn query_api_impl_rejects_unknown_and_bad_args() {
        let unknown = guid(0xdeadbeef, 1, 2, [3; 8]);
        let (hr, obj) = query(unknown, unknown);
        assert_eq!(hr, E_NOINTERFACE);
        assert!(obj.is_null());
        // Known provider, wrong IID.
        assert_eq!(query(PROVIDER_NETWORKING, PROVIDER_NETWORKING).0, E_NOINTERFACE);
        let hr = unsafe { query_api_impl(&PROVIDER_USER, &PROVIDER_USER, std::ptr::null_mut()) };
        assert_eq!(hr, E_POINTER);
        let mut out = 1usize as *mut c_void;
        let hr = unsafe { query_api_impl(std::ptr::null(), &PROVIDER_USER, &mut out) };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
    }

    #[test]
    fn user_provider_reports_offline_local_user() {
        let user = object(PROVIDER_USER, PROVIDER_USER);
        type GetIdFn = unsafe extern "system" fn(*mut c_void, usize, *mut u64) -> i32;
        let get_id: GetIdFn = unsafe { slot(user, user_slots::GET_ID) };
        let get_local_id: GetIdFn = unsafe { slot(user, user_slots::GET_LOCAL_ID) };
        let h = local_user_handle();
        let mut v = 0u64;
        assert_eq!(unsafe { get_id(user, h, &mut v) }, S_OK);
        assert_eq!(v, LOCAL_USER_XUID);
        assert_eq!(unsafe { get_local_id(user, h, &mut v) }, S_OK);
        assert_eq!(v, LOCAL_USER_LOCAL_ID);

        // XUserAddAsync -> completion -> XUserAddResult yields the same handle.
        let add: unsafe extern "system" fn(*mut c_void, u32, *mut XAsyncBlock) -> i32 =
            unsafe { slot(user, user_slots::ADD_ASYNC) };
        let add_result: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> i32 =
            unsafe { slot(user, user_slots::ADD_RESULT) };
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { add(user, 1, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, S_OK);
        let mut out = 0usize;
        assert_eq!(unsafe { add_result(user, &mut *block, &mut out) }, S_OK);
        assert_eq!(out, h);

        let tag = object(PROVIDER_USER, IID_USER_GAMERTAG);
        type TagFn = unsafe extern "system" fn(*mut c_void, usize, u32, usize, *mut u8, *mut usize) -> i32;
        let get_tag: TagFn = unsafe { slot(tag, user_slots::GET_GAMERTAG) };
        let mut buf = [0u8; 16];
        let mut used = 0usize;
        assert_eq!(unsafe { get_tag(tag, h, 0, buf.len(), buf.as_mut_ptr(), &mut used) }, S_OK);
        assert_eq!(&buf[..used], b"Player\0");
        assert_eq!(unsafe { get_tag(tag, h, 0, 3, buf.as_mut_ptr(), &mut used) }, E_NOT_SUFFICIENT_BUFFER);
    }

    #[test]
    fn networking_pls_system_package_values() {
        let net = object(PROVIDER_NETWORKING, IID_NETWORKING);
        let hint_fn: unsafe extern "system" fn(*mut c_void, *mut ConnectivityHint) -> i32 =
            unsafe { slot(net, networking_slots::GET_CONNECTIVITY_HINT) };
        let mut hint = ConnectivityHint::default();
        assert_eq!(unsafe { hint_fn(net, &mut hint) }, S_OK);
        assert_eq!(hint, OFFLINE_HINT);
        assert_eq!(std::mem::size_of::<ConnectivityHint>(), 16);

        let pls = object(PROVIDER_PERSISTENT_LOCAL_STORAGE, IID_PERSISTENT_LOCAL_STORAGE);
        let size_fn: unsafe extern "system" fn(*mut c_void, *mut usize) -> i32 =
            unsafe { slot(pls, pls_slots::GET_PATH_SIZE) };
        let path_fn: unsafe extern "system" fn(*mut c_void, usize, *mut u8, *mut usize) -> i32 =
            unsafe { slot(pls, pls_slots::GET_PATH) };
        let mut size = 0usize;
        assert_eq!(unsafe { size_fn(pls, &mut size) }, S_OK);
        let mut buf = vec![0u8; size];
        let mut used = 0usize;
        assert_eq!(unsafe { path_fn(pls, size, buf.as_mut_ptr(), &mut used) }, S_OK);
        assert_eq!(used, size);
        assert_eq!(buf[size - 2], b'\\');
        assert!(std::path::Path::new(persistent_local_storage_dir()).is_dir());

        assert_eq!(CONSOLE_ID.len() + 1, 39);
        assert_eq!(APP_SPECIFIC_DEVICE_ID.len() + 1, 45);
        let sys = object(PROVIDER_SYSTEM, IID_SYSTEM);
        let id_fn: unsafe extern "system" fn(*mut c_void, usize, *mut u8, *mut usize) -> i32 =
            unsafe { slot(sys, system_slots::GET_CONSOLE_ID) };
        let mut id = [0u8; 39];
        assert_eq!(unsafe { id_fn(sys, id.len(), id.as_mut_ptr(), &mut used) }, S_OK);
        assert_eq!(used, 39);

        let pkg = object(PROVIDER_PACKAGE, IID_PACKAGE);
        let packaged: unsafe extern "system" fn(*mut c_void) -> bool =
            unsafe { slot(pkg, package_slots::IS_PACKAGED_PROCESS) };
        assert!(unsafe { packaged(pkg) });
        let ident: unsafe extern "system" fn(*mut c_void, usize, *mut u8) -> i32 =
            unsafe { slot(pkg, package_slots::GET_CURRENT_PROCESS_PACKAGE_IDENTIFIER) };
        let mut buf = [0u8; 33];
        assert_eq!(unsafe { ident(pkg, buf.len(), buf.as_mut_ptr()) }, S_OK);
        assert!(buf.starts_with(PACKAGE_IDENTIFIER.as_bytes()));
    }

    // ----- Task queue + async roundtrip ----------------------------------------------------

    struct Probe {
        tx: Mutex<Sender<(String, bool)>>,
    }

    unsafe extern "system" fn probe_callback(context: *mut c_void, canceled: bool) {
        let probe = unsafe { &*(context as *const Probe) };
        let _ = lock(&probe.tx).send(("work".into(), canceled));
    }

    fn probe() -> (Box<Probe>, Receiver<(String, bool)>) {
        let (tx, rx) = channel();
        (Box::new(Probe { tx: Mutex::new(tx) }), rx)
    }

    #[test]
    fn task_queue_thread_pool_and_manual_dispatch() {
        let obj = tq();
        let create: CreateFn = unsafe { slot(obj, task_queue_slots::CREATE) };
        let submit: SubmitFn = unsafe { slot(obj, task_queue_slots::SUBMIT_CALLBACK) };
        let dispatch: DispatchFn = unsafe { slot(obj, task_queue_slots::DISPATCH) };
        let close: CloseFn = unsafe { slot(obj, task_queue_slots::CLOSE_HANDLE) };
        let (p, rx) = probe();
        let ctx = &*p as *const Probe as *mut c_void;

        // ThreadPool: runs on a worker without any dispatch call.
        let mut pooled = 0usize;
        assert_eq!(unsafe { create(obj, 1, 1, &mut pooled) }, S_OK);
        assert_eq!(unsafe { submit(obj, pooled, PORT_WORK, ctx, Some(probe_callback)) }, S_OK);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), ("work".into(), false));

        // Manual: nothing runs until XTaskQueueDispatch is called on that port.
        let mut manual = 0usize;
        assert_eq!(unsafe { create(obj, 0, 0, &mut manual) }, S_OK);
        assert_eq!(unsafe { submit(obj, manual, PORT_WORK, ctx, Some(probe_callback)) }, S_OK);
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
        assert!(!unsafe { dispatch(obj, manual, PORT_COMPLETION, 0) });
        assert!(unsafe { dispatch(obj, manual, PORT_WORK, 0) });
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), ("work".into(), false));
        assert!(!unsafe { dispatch(obj, manual, PORT_WORK, 10) });

        // Terminate hands queued callbacks back as canceled, then rejects new work.
        assert_eq!(unsafe { submit(obj, manual, PORT_WORK, ctx, Some(probe_callback)) }, S_OK);
        let terminate: unsafe extern "system" fn(
            *mut c_void,
            usize,
            bool,
            *mut c_void,
            Option<TaskQueueTerminatedCallback>,
        ) -> i32 = unsafe { slot(obj, task_queue_slots::TERMINATE) };
        assert_eq!(unsafe { terminate(obj, manual, true, std::ptr::null_mut(), None) }, S_OK);
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), ("work".into(), true));
        assert_eq!(unsafe { submit(obj, manual, PORT_WORK, ctx, Some(probe_callback)) }, E_ABORT);

        unsafe {
            close(obj, pooled);
            close(obj, manual);
        }

        // Process-default queue exists and hands out a closable duplicate.
        let get_default: unsafe extern "system" fn(*mut c_void, *mut usize) -> bool =
            unsafe { slot(obj, task_queue_slots::GET_CURRENT_PROCESS_TASK_QUEUE) };
        let mut dflt = 0usize;
        assert!(unsafe { get_default(obj, &mut dflt) });
        assert_ne!(dflt, 0);
        assert_eq!(unsafe { submit(obj, 0, PORT_WORK, ctx, Some(probe_callback)) }, S_OK);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), ("work".into(), false));
        unsafe { close(obj, dflt) };
    }

    /// A guest-style async provider: DoWork produces a u32 payload, GetResult copies it out.
    struct GuestOp {
        value: u32,
        events: Mutex<Vec<u32>>,
        /// (GetResult HRESULT, bytes used, value read, provider-visible buffer size)
        done: Mutex<Option<Sender<(i32, usize, u32)>>>,
        seen_buffer_size: AtomicUsize,
    }

    static GUEST_IDENTITY: u8 = 0;

    unsafe extern "system" fn guest_provider(op: u32, data: *const XAsyncProviderData) -> i32 {
        let data = unsafe { &*data };
        let g = unsafe { &*(data.context as *const GuestOp) };
        lock(&g.events).push(op);
        let obj = tq();
        match op {
            ASYNC_OP_BEGIN => {
                let schedule: ScheduleFn = unsafe { slot(obj, task_queue_slots::ASYNC_SCHEDULE) };
                unsafe { schedule(obj, data.async_block, 0) }
            }
            ASYNC_OP_DO_WORK => {
                let complete: CompleteFn = unsafe { slot(obj, task_queue_slots::ASYNC_COMPLETE) };
                unsafe { complete(obj, data.async_block, S_OK, std::mem::size_of::<u32>()) };
                S_OK
            }
            ASYNC_OP_GET_RESULT => {
                g.seen_buffer_size.store(data.buffer_size, Ordering::SeqCst);
                unsafe { (data.buffer as *mut u32).write_unaligned(g.value) };
                S_OK
            }
            _ => S_OK,
        }
    }

    unsafe extern "system" fn guest_completion(block: *mut XAsyncBlock) {
        let g = unsafe { &*((*block).context as *const GuestOp) };
        let obj = tq();
        let get_result: GetResultFn = unsafe { slot(obj, task_queue_slots::ASYNC_GET_RESULT) };
        let mut value = 0u32;
        let mut used = 0usize;
        let hr = unsafe {
            get_result(
                obj,
                block,
                &GUEST_IDENTITY as *const u8 as *const c_void,
                std::mem::size_of::<u32>(),
                &mut value as *mut u32 as *mut c_void,
                &mut used,
            )
        };
        if let Some(tx) = lock(&g.done).take() {
            let _ = tx.send((hr, used, value));
        }
    }

    #[test]
    fn xasync_work_and_completion_roundtrip_through_vtable() {
        let obj = tq();
        let create: CreateFn = unsafe { slot(obj, task_queue_slots::CREATE) };
        let begin: BeginFn = unsafe { slot(obj, task_queue_slots::ASYNC_BEGIN) };
        let get_status: GetStatusFn = unsafe { slot(obj, task_queue_slots::ASYNC_GET_STATUS) };
        let close: CloseFn = unsafe { slot(obj, task_queue_slots::CLOSE_HANDLE) };

        for (work_mode, completion_mode) in [(1u32, 1u32), (2, 3), (3, 3)] {
            let mut queue = 0usize;
            assert_eq!(unsafe { create(obj, work_mode, completion_mode, &mut queue) }, S_OK);
            let (tx, rx) = channel();
            let guest = Box::new(GuestOp {
                value: 0xC0FFEE,
                events: Mutex::new(Vec::new()),
                done: Mutex::new(Some(tx)),
                seen_buffer_size: AtomicUsize::new(0),
            });
            let ctx = &*guest as *const GuestOp as *mut c_void;
            let mut block = new_block(queue, ctx, Some(guest_completion));
            let hr = unsafe {
                begin(
                    obj,
                    &mut *block,
                    ctx,
                    &GUEST_IDENTITY as *const u8 as *const c_void,
                    c"guest".as_ptr() as *const u8,
                    Some(guest_provider),
                )
            };
            assert_eq!(hr, S_OK);
            let (hr, used, value) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!((hr, used, value), (S_OK, 4, 0xC0FFEE), "modes {work_mode}/{completion_mode}");
            assert_eq!(guest.seen_buffer_size.load(Ordering::SeqCst), 4);
            assert_eq!(unsafe { get_status(obj, &mut *block, true) }, S_OK);
            assert_eq!(
                *lock(&guest.events),
                vec![ASYNC_OP_BEGIN, ASYNC_OP_DO_WORK, ASYNC_OP_GET_RESULT, ASYNC_OP_CLEANUP]
            );
            unsafe { close(obj, queue) };
        }
    }

    unsafe extern "system" fn failing_work(_block: *mut XAsyncBlock) -> i32 {
        E_FAIL
    }

    #[test]
    fn xasync_run_on_manual_queue_and_failure_status() {
        let obj = tq();
        let create: CreateFn = unsafe { slot(obj, task_queue_slots::CREATE) };
        let dispatch: DispatchFn = unsafe { slot(obj, task_queue_slots::DISPATCH) };
        let run: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, Option<XAsyncWork>) -> i32 =
            unsafe { slot(obj, task_queue_slots::ASYNC_RUN) };
        let get_status: GetStatusFn = unsafe { slot(obj, task_queue_slots::ASYNC_GET_STATUS) };

        let mut queue = 0usize;
        assert_eq!(unsafe { create(obj, 0, 0, &mut queue) }, S_OK);
        let mut block = new_block(queue, std::ptr::null_mut(), None);
        assert_eq!(unsafe { run(obj, &mut *block, Some(failing_work)) }, S_OK);
        assert_eq!(unsafe { get_status(obj, &mut *block, false) }, E_PENDING);
        assert!(unsafe { dispatch(obj, queue, PORT_WORK, 0) });
        assert_eq!(unsafe { get_status(obj, &mut *block, true) }, E_FAIL);
        let mut size = 0usize;
        assert_eq!(unsafe { xasync_get_result_size(&mut *block, &mut size) }, E_FAIL);
    }

    unsafe extern "system" fn ok_work(_block: *mut XAsyncBlock) -> i32 {
        S_OK
    }

    unsafe extern "system" fn wait_and_free_completion(block: *mut XAsyncBlock) {
        let tx_ptr = unsafe { (*block).context as *mut std::sync::mpsc::Sender<i32> };
        let hr = unsafe { xasync_get_status(block, true) };
        drop(unsafe { Box::from_raw(block) });
        let tx = unsafe { Box::from_raw(tx_ptr) };
        let _ = tx.send(hr);
    }

    #[test]
    fn xasync_get_status_wait_inside_completion_callback_does_not_deadlock() {
        let obj = tq();
        let create: CreateFn = unsafe { slot(obj, task_queue_slots::CREATE) };
        let run: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, Option<XAsyncWork>) -> i32 =
            unsafe { slot(obj, task_queue_slots::ASYNC_RUN) };
        let close: CloseFn = unsafe { slot(obj, task_queue_slots::CLOSE_HANDLE) };

        for (work_mode, completion_mode) in [(1u32, 1u32), (2, 2), (1, 3)] {
            let mut queue = 0usize;
            assert_eq!(unsafe { create(obj, work_mode, completion_mode, &mut queue) }, S_OK);
            for _ in 0..3 {
                let (tx, rx) = channel::<i32>();
                let ctx = Box::into_raw(Box::new(tx)) as *mut c_void;
                let block = Box::into_raw(new_block(queue, ctx, Some(wait_and_free_completion)));
                assert_eq!(unsafe { run(obj, block, Some(ok_work)) }, S_OK);
                assert_eq!(
                    rx.recv_timeout(Duration::from_secs(5)).expect("completion callback must not deadlock"),
                    S_OK
                );
            }
            unsafe { close(obj, queue) };
        }
    }

    #[test]
    fn game_save_containers_survive_a_restart_through_the_store() {
        let root = std::env::temp_dir().join(format!("hamlet-gs-restart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = || crate::savestore::SaveStore::new(&root, LOCAL_USER_XUID, "scid", crate::savestore::SaveMode::Persist);
        let mut a = GsState::default();
        a.open_store_with(store());
        a.containers.insert(
            "Player".into(),
            GsContainer { display_name: "Player".into(), blobs: [("Save Game Header".to_string(), vec![1u8; 296])].into_iter().collect(), last_modified: 42 },
        );
        a.persist("Player");
        // A new process: the container is back, with its blobs.
        let mut b = GsState::default();
        b.open_store_with(store());
        let c = b.containers.get("Player").expect("loaded");
        assert_eq!((c.display_name.as_str(), c.last_modified), ("Player", 42));
        assert_eq!(c.blobs.get("Save Game Header").map(|v| v.len()), Some(296));
        b.remove_container("Player");
        let mut c2 = GsState::default();
        c2.open_store_with(store());
        assert!(c2.containers.is_empty(), "deleted on disk too");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn game_save_async_read_is_sized_for_the_packed_blobs() {
        let obj = object(PROVIDER_GAME_SAVE, IID_GAME_SAVE);
        let create_cont: unsafe extern "system" fn(*mut c_void, usize, *const u8, *mut usize) -> i32 =
            unsafe { slot(obj, game_save_slots::CREATE_CONTAINER) };
        let create_upd: unsafe extern "system" fn(*mut c_void, usize, *const u8, *mut usize) -> i32 =
            unsafe { slot(obj, game_save_slots::CREATE_UPDATE) };
        let write_blob: unsafe extern "system" fn(*mut c_void, usize, *const u8, *const u8, usize) -> i32 =
            unsafe { slot(obj, game_save_slots::SUBMIT_BLOB_WRITE) };
        let submit_upd: unsafe extern "system" fn(*mut c_void, usize) -> i32 = unsafe { slot(obj, game_save_slots::SUBMIT_UPDATE) };
        let read_async: unsafe extern "system" fn(*mut c_void, usize, *const *const u8, u32, *mut XAsyncBlock) -> i32 =
            unsafe { slot(obj, game_save_slots::READ_BLOB_DATA_ASYNC) };
        let read_res: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, usize, *mut u8, *mut u32) -> i32 =
            unsafe { slot(obj, game_save_slots::READ_BLOB_DATA_RESULT) };
        let close_cont: unsafe extern "system" fn(*mut c_void, usize) = unsafe { slot(obj, game_save_slots::CLOSE_CONTAINER) };
        // The title's container: a 296 B header and a 2,012 B data blob.
        let mut cont = 0usize;
        assert_eq!(unsafe { create_cont(obj, 1, c"async-read-player".as_ptr() as *const u8, &mut cont) }, S_OK);
        let mut upd = 0usize;
        assert_eq!(unsafe { create_upd(obj, cont, c"Player".as_ptr() as *const u8, &mut upd) }, S_OK);
        let header = vec![0x11u8; 296];
        let data: Vec<u8> = (0..2012u32).map(|i| i as u8).collect();
        assert_eq!(unsafe { write_blob(obj, upd, c"Save Game Header".as_ptr() as *const u8, header.as_ptr(), header.len()) }, S_OK);
        assert_eq!(unsafe { write_blob(obj, upd, c"Save Game Data".as_ptr() as *const u8, data.as_ptr(), data.len()) }, S_OK);
        assert_eq!(unsafe { submit_upd(obj, upd) }, S_OK);
        let names = [c"Save Game Header".as_ptr() as *const u8, c"Save Game Data".as_ptr() as *const u8];
        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { read_async(obj, cont, names.as_ptr(), 2, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, S_OK);
        let mut size = 0usize;
        assert_eq!(unsafe { xasync_get_result_size(&mut *block, &mut size) }, S_OK);
        // 2 x (24 B XGameSaveBlob + name + NUL) + data, not the 2,358 B serialized payload.
        assert_eq!(size, 2 * 24 + 17 + 15 + 296 + 2012);
        assert_eq!(size, 2388);
        let mut buf = vec![0u8; size];
        let mut count = 0u32;
        assert_eq!(unsafe { read_res(obj, &mut *block, buf.len(), buf.as_mut_ptr(), &mut count) }, S_OK);
        assert_eq!(count, 2);
        let blobs = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const GsBlob, 2) };
        let got: Vec<(String, Vec<u8>)> = blobs
            .iter()
            .map(|b| unsafe {
                (
                    std::ffi::CStr::from_ptr(b.info.name).to_string_lossy().into_owned(),
                    std::slice::from_raw_parts(b.data, b.info.size as usize).to_vec(),
                )
            })
            .collect();
        assert_eq!(got, vec![("Save Game Header".to_string(), header), ("Save Game Data".to_string(), data)]);
        unsafe { close_cont(obj, cont) };
    }

    #[test]
    fn game_save_provider_roundtrips_containers_and_blobs() {
        let obj = object(PROVIDER_GAME_SAVE, IID_GAME_SAVE);
        let init_async: unsafe extern "system" fn(*mut c_void, usize, *const u8, bool, *mut XAsyncBlock) -> i32 =
            unsafe { slot(obj, game_save_slots::INIT_PROVIDER_ASYNC) };
        let init_res: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> i32 =
            unsafe { slot(obj, game_save_slots::INIT_PROVIDER_RESULT) };
        let create_cont: unsafe extern "system" fn(*mut c_void, usize, *const u8, *mut usize) -> i32 =
            unsafe { slot(obj, game_save_slots::CREATE_CONTAINER) };
        let create_upd: unsafe extern "system" fn(*mut c_void, usize, *const u8, *mut usize) -> i32 =
            unsafe { slot(obj, game_save_slots::CREATE_UPDATE) };
        let write_blob: unsafe extern "system" fn(*mut c_void, usize, *const u8, *const u8, usize) -> i32 =
            unsafe { slot(obj, game_save_slots::SUBMIT_BLOB_WRITE) };
        let submit_upd: unsafe extern "system" fn(*mut c_void, usize) -> i32 =
            unsafe { slot(obj, game_save_slots::SUBMIT_UPDATE) };
        let read_blob: unsafe extern "system" fn(*mut c_void, usize, *const *const u8, *mut u32, usize, *mut u8) -> i32 =
            unsafe { slot(obj, game_save_slots::READ_BLOB_DATA) };
        let close_upd: unsafe extern "system" fn(*mut c_void, usize) =
            unsafe { slot(obj, game_save_slots::CLOSE_UPDATE) };
        let close_cont: unsafe extern "system" fn(*mut c_void, usize) =
            unsafe { slot(obj, game_save_slots::CLOSE_CONTAINER) };
        let close_prov: unsafe extern "system" fn(*mut c_void, usize) =
            unsafe { slot(obj, game_save_slots::CLOSE_PROVIDER) };

        let mut block = new_block(0, std::ptr::null_mut(), None);
        assert_eq!(unsafe { init_async(obj, local_user_handle(), c"scid".as_ptr() as *const u8, false, &mut *block) }, S_OK);
        assert_eq!(unsafe { xasync_get_status(&mut *block, true) }, S_OK);
        let mut prov = 0usize;
        assert_eq!(unsafe { init_res(obj, &mut *block, &mut prov) }, S_OK);
        assert_ne!(prov, 0);

        let mut cont = 0usize;
        assert_eq!(unsafe { create_cont(obj, prov, c"settings".as_ptr() as *const u8, &mut cont) }, S_OK);
        let mut upd = 0usize;
        assert_eq!(unsafe { create_upd(obj, cont, c"Settings".as_ptr() as *const u8, &mut upd) }, S_OK);
        let payload = b"hamlet-save-ok";
        assert_eq!(unsafe { write_blob(obj, upd, c"cfg".as_ptr() as *const u8, payload.as_ptr(), payload.len()) }, S_OK);
        assert_eq!(unsafe { submit_upd(obj, upd) }, S_OK);
        unsafe { close_upd(obj, upd) };

        let names = [c"cfg".as_ptr() as *const u8];
        let mut count = 1u32;
        let mut buf = vec![0u8; 256];
        assert_eq!(unsafe { read_blob(obj, cont, names.as_ptr(), &mut count, buf.len(), buf.as_mut_ptr()) }, S_OK);
        assert_eq!(count, 1);
        let hdr = unsafe { &*(buf.as_ptr() as *const GsBlob) };
        assert_eq!(hdr.info.size as usize, payload.len());
        let got = unsafe { std::slice::from_raw_parts(hdr.data, hdr.info.size as usize) };
        assert_eq!(got, payload);

        // Container info: an existing container is reported through the callback once; a
        // missing one is a successful query whose callback never runs.
        unsafe extern "system" fn note_container(info: *const GsContainerInfo, context: *mut c_void) -> bool {
            let seen = unsafe { &mut *(context as *mut Vec<(String, u32, u64)>) };
            let info = unsafe { &*info };
            let name = unsafe { std::ffi::CStr::from_ptr(info.name) }.to_string_lossy().into_owned();
            seen.push((name, info.blob_count, info.total_size));
            true
        }
        let get_info: unsafe extern "system" fn(*mut c_void, usize, *const u8, *mut c_void, Option<GsContainerInfoCb>) -> i32 =
            unsafe { slot(obj, game_save_slots::GET_CONTAINER_INFO) };
        let mut seen: Vec<(String, u32, u64)> = Vec::new();
        let ctx = &mut seen as *mut Vec<(String, u32, u64)> as *mut c_void;
        assert_eq!(unsafe { get_info(obj, prov, c"no-such-container".as_ptr() as *const u8, ctx, Some(note_container)) }, S_OK);
        assert!(seen.is_empty(), "missing container must not invoke the callback");
        assert_eq!(unsafe { get_info(obj, prov, c"settings".as_ptr() as *const u8, ctx, Some(note_container)) }, S_OK);
        assert_eq!(seen, vec![("settings".to_string(), 1, payload.len() as u64)]);

        unsafe {
            close_cont(obj, cont);
            close_prov(obj, prov);
        }
    }
}
