//! Call accounting for HLE entry points the title reaches through import thunks and provider
//! vtables, plus a bounded event log and an optional title-memory watch.
//!
//! Counting uses one small trampoline per entry point:
//!
//! ```text
//! lock inc qword ptr [rip + counter]
//! push rax / push rcx
//! ... claim a sequence number, write one ring record ...
//! pop rcx / pop rax
//! jmp      qword ptr [rip + target]
//! ```
//!
//! It restores every register it uses (`rax`, `rcx`; the flags are undefined at a call boundary
//! anyway) and leaves the stack as it found it, so it is transparent for any signature
//! (including the argument-agnostic stubs). Code lives in one read-execute block, counters,
//! targets and the ring in a separate read-write block, so counting never writes to an
//! executing page.
//!
//! The ring (m6 p3m12, systematic audit section 5.3 item 2) holds the last
//! [`RING_ENTRIES`] HLE calls of the process: sequence number, thread id, entry index, the four
//! argument registers and the return address. Sequence numbers come from the counter the
//! D3D12 frontend's own ring uses (`hamlet_d3d12x::callring`), so the crash handler can print
//! both in one time order.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};

/// Entry points the table holds.
const CAPACITY: usize = 4096;
/// Bytes of code per entry (the trampoline is 118 bytes).
const CODE_STRIDE: usize = 128;
const CODE_BYTES: usize = CAPACITY * CODE_STRIDE;
/// Bytes of data per entry: call counter, then target address.
const DATA_STRIDE: usize = 16;
const DATA_BYTES: usize = CAPACITY * DATA_STRIDE;
/// Records in the call ring (a power of two) and bytes per record.
pub const RING_ENTRIES: usize = 4096;
const RING_STRIDE: usize = 64;
const RING_BYTES: usize = RING_ENTRIES * RING_STRIDE;

/// The trampoline of entry `index` in a table at `base` whose ring is at `ring` and whose
/// sequence counter is at `seq`.
///
/// Ring record (64 bytes): `+0` sequence number + 1, `+8` thread id (`gs:[0x48]`, the TEB's
/// `ClientId.UniqueThread`), `+12` entry index, `+16` `rcx`, `+24` `rdx`, `+32` `r8`, `+40` `r9`,
/// `+48` return address.
fn entry_code(index: usize, base: usize, ring: usize, seq: usize) -> [u8; CODE_STRIDE] {
    let at = base + index * CODE_STRIDE;
    let data = base + CODE_BYTES + index * DATA_STRIDE;
    let mut c = Vec::with_capacity(CODE_STRIDE);
    let rel = |c: &Vec<u8>, target: usize| ((target as i64) - (at as i64 + c.len() as i64 + 4)) as i32;
    // lock inc qword ptr [rip + counter]
    c.extend_from_slice(&[0xF0, 0x48, 0xFF, 0x05]);
    let r = rel(&c, data);
    c.extend_from_slice(&r.to_le_bytes());
    c.extend_from_slice(&[0x50, 0x51]); // push rax ; push rcx
    c.extend_from_slice(&[0x48, 0xB9]); // mov rcx, seq
    c.extend_from_slice(&(seq as u64).to_le_bytes());
    c.extend_from_slice(&[0xB8, 1, 0, 0, 0]); // mov eax, 1
    c.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x01]); // lock xadd [rcx], rax
    c.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax (the sequence number)
    c.push(0x25); // and eax, RING_ENTRIES - 1
    c.extend_from_slice(&((RING_ENTRIES - 1) as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x06]); // shl rax, 6
    c.push(0x51); // push rcx
    c.extend_from_slice(&[0x48, 0xB9]); // mov rcx, ring
    c.extend_from_slice(&(ring as u64).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx (the record)
    c.push(0x59); // pop rcx
    c.extend_from_slice(&[0x48, 0xFF, 0xC1]); // inc rcx
    c.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
    c.extend_from_slice(&[0x65, 0x8B, 0x0C, 0x25, 0x48, 0, 0, 0]); // mov ecx, gs:[0x48]
    c.extend_from_slice(&[0x89, 0x48, 0x08]); // mov [rax + 8], ecx
    c.extend_from_slice(&[0xC7, 0x40, 0x0C]); // mov dword ptr [rax + 12], index
    c.extend_from_slice(&(index as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x0C, 0x24]); // mov rcx, [rsp] (the caller's rcx)
    c.extend_from_slice(&[0x48, 0x89, 0x48, 0x10]); // mov [rax + 16], rcx
    c.extend_from_slice(&[0x48, 0x89, 0x50, 0x18]); // mov [rax + 24], rdx
    c.extend_from_slice(&[0x4C, 0x89, 0x40, 0x20]); // mov [rax + 32], r8
    c.extend_from_slice(&[0x4C, 0x89, 0x48, 0x28]); // mov [rax + 40], r9
    c.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x10]); // mov rcx, [rsp + 16] (return address)
    c.extend_from_slice(&[0x48, 0x89, 0x48, 0x30]); // mov [rax + 48], rcx
    c.extend_from_slice(&[0x59, 0x58]); // pop rcx ; pop rax
    c.extend_from_slice(&[0xFF, 0x25]); // jmp qword ptr [rip + target]
    let r = rel(&c, data + 8);
    c.extend_from_slice(&r.to_le_bytes());
    let mut out = [0xCCu8; CODE_STRIDE];
    out[..c.len()].copy_from_slice(&c);
    out
}

struct Table {
    /// Start of the code block; the data block follows at `+ CODE_BYTES`, the ring after it.
    base: usize,
    labels: Vec<String>,
    by_key: HashMap<(String, usize), usize>,
}

impl Table {
    fn ring(&self) -> usize {
        self.base + CODE_BYTES + DATA_BYTES
    }
}

fn table() -> Option<&'static Mutex<Table>> {
    static TABLE: OnceLock<Option<Mutex<Table>>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            let base = unsafe {
                VirtualAlloc(std::ptr::null(), CODE_BYTES + DATA_BYTES + RING_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            } as *mut u8;
            if base.is_null() {
                return None;
            }
            let seq = hamlet_d3d12x::callring::sequence_counter() as *const AtomicU64 as usize;
            let ring = base as usize + CODE_BYTES + DATA_BYTES;
            for i in 0..CAPACITY {
                let code = entry_code(i, base as usize, ring, seq);
                unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), base.add(i * CODE_STRIDE), CODE_STRIDE) };
            }
            let mut old = 0u32;
            let ok = unsafe { VirtualProtect(base as *const _, CODE_BYTES, PAGE_EXECUTE_READ, &mut old) };
            if ok == 0 {
                return None;
            }
            Some(Mutex::new(Table { base: base as usize, labels: Vec::new(), by_key: HashMap::new() }))
        })
        .as_ref()
}

fn lock_table(m: &Mutex<Table>) -> std::sync::MutexGuard<'_, Table> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// One HLE call from the ring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HleCall {
    pub seq: u64,
    pub tid: u32,
    /// The counted entry's label (`dll!symbol`, a provider slot, ...).
    pub label: String,
    /// `rcx`, `rdx`, `r8`, `r9` at the call.
    pub args: [u64; 4],
    pub return_address: u64,
}

/// The newest ring records, oldest first: at most `max` of thread `tid` (`None` = any thread).
/// A record a trampoline is writing right now can come back torn; this is a crash diagnostic.
pub fn recent_calls(tid: Option<u32>, max: usize) -> Vec<HleCall> {
    let Some(table) = table() else { return Vec::new() };
    let t = lock_table(table);
    let ring = t.ring() as *const u64;
    let end = hamlet_d3d12x::callring::sequence_counter().load(Ordering::Relaxed);
    let mut out = Vec::new();
    // The frontend's ring shares the counter, so look further back than one ring length.
    for back in 0..(RING_ENTRIES as u64 * 8).min(end) {
        if out.len() >= max {
            break;
        }
        let seq = end - 1 - back;
        let rec = unsafe { ring.add((seq as usize & (RING_ENTRIES - 1)) * (RING_STRIDE / 8)) };
        let q = |i: usize| unsafe { rec.add(i).read_volatile() };
        if q(0) != seq + 1 {
            continue;
        }
        let (rec_tid, index) = (q(1) as u32, (q(1) >> 32) as usize);
        if tid.is_some_and(|want| want != rec_tid) {
            continue;
        }
        let label = t.labels.get(index).cloned().unwrap_or_else(|| format!("entry {index}"));
        out.push(HleCall { seq, tid: rec_tid, label, args: [q(2), q(3), q(4), q(5)], return_address: q(6) });
    }
    out.reverse();
    out
}

/// Return an entry point that counts one call under `label` and then continues at `target`.
/// The same `(label, target)` pair always yields the same entry. If the trampoline table is
/// unavailable or full, `target` is returned unchanged (calls then go uncounted).
pub fn counted(label: &str, target: usize) -> usize {
    let Some(table) = table() else {
        return target;
    };
    let mut t = lock_table(table);
    let key = (label.to_string(), target);
    if let Some(&index) = t.by_key.get(&key) {
        return t.base + index * CODE_STRIDE;
    }
    let index = t.labels.len();
    if index >= CAPACITY {
        return target;
    }
    let data = (t.base + CODE_BYTES + index * DATA_STRIDE) as *mut u64;
    unsafe {
        data.write(0);
        data.add(1).write(target as u64);
    }
    t.labels.push(key.0.clone());
    t.by_key.insert(key, index);
    t.base + index * CODE_STRIDE
}

/// Call counts of every counted entry point that was called at least once (or all of them when
/// `include_zero` is set).
pub fn snapshot(include_zero: bool) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let Some(table) = table() else {
        return out;
    };
    // Registration holds this lock only for a few instructions and never calls out, so
    // blocking here is safe even from the exception handler.
    let t = lock_table(table);
    for (index, label) in t.labels.iter().enumerate() {
        let counter = (t.base + CODE_BYTES + index * DATA_STRIDE) as *const AtomicU64;
        let n = unsafe { (*counter).load(Ordering::Relaxed) };
        if n != 0 || include_zero {
            *out.entry(label.clone()).or_insert(0) += n;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Event log
// ---------------------------------------------------------------------------------------------

const EVENT_CAP: usize = 2048;

struct Events {
    started: Instant,
    lines: Mutex<Vec<String>>,
    dropped: AtomicUsize,
}

fn events_state() -> &'static Events {
    static EVENTS: OnceLock<Events> = OnceLock::new();
    EVENTS.get_or_init(|| Events {
        started: Instant::now(),
        lines: Mutex::new(Vec::new()),
        dropped: AtomicUsize::new(0),
    })
}

/// Start the event clock (called at boot so timestamps are relative to the entry-point jump).
pub fn start_clock() {
    let _ = events_state();
}

/// Seconds since the event clock started.
pub fn elapsed_secs() -> f64 {
    events_state().started.elapsed().as_secs_f64()
}

/// Append one timestamped line to the bounded HLE event log.
pub fn event(message: impl AsRef<str>) {
    let e = events_state();
    let mut lines = e.lines.lock().unwrap_or_else(|p| p.into_inner());
    if lines.len() >= EVENT_CAP {
        e.dropped.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let t = e.started.elapsed().as_secs_f64();
    lines.push(format!("t={t:.3}s {}", message.as_ref()));
}

/// Log `message` only the first `limit` times this `site` counter is used.
pub fn event_limited(site: &AtomicUsize, limit: usize, message: impl FnOnce() -> String) {
    let n = site.fetch_add(1, Ordering::Relaxed);
    if n < limit {
        event(message());
    } else if n == limit {
        event(format!("(further events from this call site suppressed after {limit})"));
    }
}

pub fn events() -> Vec<String> {
    let e = events_state();
    let mut out = e.lines.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let dropped = e.dropped.load(Ordering::Relaxed);
    if dropped != 0 {
        out.push(format!("({dropped} later events dropped at the {EVENT_CAP}-line cap)"));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Title-memory watch
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchSpec {
    pub rva: usize,
    pub len: usize,
}

/// Parse `HAMLET_WATCH`-style text: comma-separated `rva[:bytes]`, hex with or without `0x`.
/// `bytes` defaults to 4 and is clamped to 1..=64.
pub fn parse_watch_spec(text: &str) -> Vec<WatchSpec> {
    text.split(',')
        .filter_map(|item| {
            let item = item.trim();
            if item.is_empty() {
                return None;
            }
            let (rva, len) = match item.split_once(':') {
                Some((r, l)) => (r, l.trim().parse::<usize>().ok()?),
                None => (item, 4),
            };
            let rva = rva.trim().trim_start_matches("0x").trim_start_matches("0X");
            let rva = usize::from_str_radix(rva, 16).ok()?;
            Some(WatchSpec { rva, len: len.clamp(1, 64) })
        })
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Sample `specs` inside the mapped image every `period_ms` and log the first value and every
/// change (at most `max_changes` per location) to the event log. Out-of-image ranges are
/// skipped. Image memory stays committed for the life of the process, so plain reads are safe.
pub fn spawn_memory_watch(image_base: usize, image_size: usize, specs: Vec<WatchSpec>, period_ms: u64) {
    const MAX_CHANGES: usize = 64;
    let specs: Vec<WatchSpec> =
        specs.into_iter().filter(|s| s.rva.checked_add(s.len).is_some_and(|end| end <= image_size)).collect();
    if specs.is_empty() {
        return;
    }
    let _ = std::thread::Builder::new().name("hamlet-watch".into()).spawn(move || {
        let read = |s: &WatchSpec| -> Vec<u8> {
            (0..s.len).map(|i| unsafe { std::ptr::read_volatile((image_base + s.rva + i) as *const u8) }).collect()
        };
        let mut last: Vec<Option<Vec<u8>>> = vec![None; specs.len()];
        let mut changes = vec![0usize; specs.len()];
        loop {
            for (i, s) in specs.iter().enumerate() {
                let now = read(s);
                if last[i].as_ref() != Some(&now) && changes[i] < MAX_CHANGES {
                    changes[i] += 1;
                    event(format!("watch image+0x{:x}[{}] = {}", s.rva, s.len, hex(&now)));
                    last[i] = Some(now);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(period_ms.max(1)));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "system" fn add3(a: u64, b: u64, c: u64) -> u64 {
        a + b + c
    }

    unsafe extern "system" fn six_args(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
        a ^ (b << 1) ^ (c << 2) ^ (d << 3) ^ (e << 4) ^ (f << 5)
    }

    #[test]
    fn trampoline_counts_and_forwards_arguments() {
        let label = "test:add3";
        let entry = counted(label, add3 as *const () as usize);
        assert_ne!(entry, add3 as *const () as usize);
        assert_eq!(entry, counted(label, add3 as *const () as usize), "same pair, same entry");
        let f: unsafe extern "system" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        assert_eq!(snapshot(true).get(label), Some(&0));
        for i in 0..5u64 {
            assert_eq!(unsafe { f(i, 10, 100) }, i + 110);
        }
        assert_eq!(snapshot(false).get(label), Some(&5));
    }

    unsafe extern "system" fn add4(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a + b + c + d
    }

    /// m6 p3m12: every counted call leaves a ring record with the thread, the entry, the four
    /// argument registers and a return address inside the caller.
    #[test]
    fn trampoline_records_calls_in_the_ring() {
        let label = "test:ring-add4";
        let entry = counted(label, add4 as *const () as usize);
        let f: unsafe extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        let me = hamlet_d3d12x::callring::current_thread_id();
        assert_eq!(unsafe { f(0x11, 0x22, 0x33, 0x44) }, 0xAA);
        assert_eq!(unsafe { f(0x1, 0x2, 0x3, 0x4) }, 0xA);
        let mine: Vec<HleCall> = recent_calls(Some(me), RING_ENTRIES).into_iter().filter(|c| c.label == label).collect();
        assert_eq!(mine.len(), 2, "{mine:?}");
        assert_eq!(mine[0].args, [0x11, 0x22, 0x33, 0x44]);
        assert_eq!(mine[1].args, [0x1, 0x2, 0x3, 0x4]);
        assert!(mine[0].seq < mine[1].seq);
        assert!(mine.iter().all(|c| c.tid == me && c.return_address != 0));
        // Another thread's calls are kept apart by thread id.
        let other = std::thread::spawn(move || {
            let f: unsafe extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
            unsafe { f(9, 9, 9, 9) };
            hamlet_d3d12x::callring::current_thread_id()
        })
        .join()
        .unwrap();
        assert_eq!(recent_calls(Some(me), RING_ENTRIES).into_iter().filter(|c| c.label == label).count(), 2);
        let theirs: Vec<HleCall> = recent_calls(Some(other), RING_ENTRIES).into_iter().filter(|c| c.label == label).collect();
        assert_eq!(theirs.len(), 1);
        assert_eq!(theirs[0].args, [9, 9, 9, 9]);
        assert_eq!(snapshot(false).get(label), Some(&3));
    }

    /// The generated code is position dependent: both `rip`-relative operands must land on the
    /// entry's own counter and target.
    #[test]
    fn trampoline_code_addresses_its_own_data() {
        let (base, ring, seq) = (0x7000_0000usize, 0x7100_0000usize, 0x1234_5678_9ABCusize);
        for index in [0usize, 1, 1000, CAPACITY - 1] {
            let c = entry_code(index, base, ring, seq);
            let at = base + index * CODE_STRIDE;
            let data = base + CODE_BYTES + index * DATA_STRIDE;
            let rel = |o: usize| i32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as i64;
            assert_eq!(&c[..4], &[0xF0, 0x48, 0xFF, 0x05]);
            assert_eq!((at as i64 + 8 + rel(4)) as usize, data, "counter of entry {index}");
            let jmp = c.windows(2).rposition(|w| w == [0xFF, 0x25]).unwrap();
            assert_eq!((at as i64 + jmp as i64 + 6 + rel(jmp + 2)) as usize, data + 8, "target of entry {index}");
            assert!(jmp + 6 <= CODE_STRIDE);
            assert_eq!(u64::from_le_bytes(c[12..20].try_into().unwrap()), seq as u64);
            let idx = c.windows(3).position(|w| w == [0xC7, 0x40, 0x0C]).unwrap();
            assert_eq!(u32::from_le_bytes(c[idx + 3..idx + 7].try_into().unwrap()), index as u32);
        }
    }

    #[test]
    fn trampoline_preserves_stack_arguments() {
        let entry = counted("test:six", six_args as *const () as usize);
        let f: unsafe extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(entry) };
        assert_eq!(unsafe { f(1, 2, 3, 4, 5, 6) }, unsafe { six_args(1, 2, 3, 4, 5, 6) });
        assert_eq!(snapshot(false).get("test:six"), Some(&1));
    }

    #[test]
    fn distinct_labels_get_distinct_counters() {
        let a = counted("test:a", add3 as *const () as usize);
        let b = counted("test:b", add3 as *const () as usize);
        assert_ne!(a, b);
        let fa: unsafe extern "system" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(a) };
        unsafe { fa(1, 1, 1) };
        let snap = snapshot(true);
        assert_eq!(snap.get("test:a"), Some(&1));
        assert_eq!(snap.get("test:b"), Some(&0));
    }

    #[test]
    fn watch_spec_parsing() {
        assert_eq!(
            parse_watch_spec("0x98f828c:4, 78acb20 ,0x10:999,bogus,"),
            vec![
                WatchSpec { rva: 0x98f828c, len: 4 },
                WatchSpec { rva: 0x78acb20, len: 4 },
                WatchSpec { rva: 0x10, len: 64 },
            ]
        );
    }

    #[test]
    fn events_are_timestamped_and_site_limited() {
        static SITE: AtomicUsize = AtomicUsize::new(0);
        for i in 0..5 {
            event_limited(&SITE, 2, || format!("callstats-test-event {i}"));
        }
        let all = events();
        let mine: Vec<&String> = all.iter().filter(|l| l.contains("callstats-test-event")).collect();
        assert_eq!(mine.len(), 2);
        assert!(mine[0].starts_with("t="));
    }
}
