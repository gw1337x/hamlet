//! Process-wide ring of the most recent frontend calls (m6 p3m12; systematic audit section 5.3,
//! items 1 and 2), read by the crash handler in `hamlet-hle`.
//!
//! Every recorded D3D12 / XG / DirectStorage / GameInput proxy call ([`crate::proxy::rec`])
//! writes one fixed-size record: sequence number, thread id, presented frame, `this`, up to
//! three argument registers and the `"<kind>::<method>"` name. The HLE import trampolines of
//! `hamlet-hle` draw their sequence numbers from the same counter ([`sequence_counter`]), so the
//! two rings merge into one time order.
//!
//! Writers never block and never allocate: a record is claimed with one `fetch_add` and then
//! written in place. A reader (the exception handler) can therefore see a record that is being
//! overwritten; it is a diagnostic, and a torn record shows up at worst as a wrong name on the
//! oldest line.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicU64, Ordering};

/// Records kept (a power of two).
pub const RING_ENTRIES: usize = 8192;
/// Bytes of `"<kind>::<method>"` kept per record.
pub const NAME_BYTES: usize = 56;

#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    /// Sequence number + 1 (0 = never written).
    seq1: u64,
    tid: u32,
    frame: u32,
    this: u64,
    args: [u64; 3],
    name_len: u8,
    name: [u8; NAME_BYTES],
}

const EMPTY: Entry = Entry { seq1: 0, tid: 0, frame: 0, this: 0, args: [0; 3], name_len: 0, name: [0; NAME_BYTES] };

struct Ring(UnsafeCell<[Entry; RING_ENTRIES]>);
// Racy by design (see the module comment): plain-old-data records, claimed by sequence number.
unsafe impl Sync for Ring {}

static RING: Ring = Ring(UnsafeCell::new([EMPTY; RING_ENTRIES]));
static SEQ: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Slot of this thread's last record + 1 (0 = none), for [`amend_args`].
    static LAST: Cell<usize> = const { Cell::new(0) };
    /// `seq1` stored in `LAST`, so [`amend_args`] never overwrites a newer record after wrap.
    static LAST_SEQ1: Cell<u64> = const { Cell::new(0) };
}

unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
}

/// Id of the calling thread.
pub fn current_thread_id() -> u32 {
    unsafe { GetCurrentThreadId() }
}

/// The shared sequence counter (one increment per recorded call, here and in the HLE
/// trampolines). Its address is stable for the life of the process.
pub fn sequence_counter() -> &'static AtomicU64 {
    &SEQ
}

/// One call, as the crash handler prints it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallRecord {
    pub seq: u64,
    pub tid: u32,
    pub frame: u32,
    pub this: u64,
    pub args: [u64; 3],
    pub name: String,
}

/// Record a call `"<kind>::<method>"` on object `this`.
#[inline]
pub fn push(kind: &str, method: &str, this: u64) {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let slot = seq as usize & (RING_ENTRIES - 1);
    let mut name = [0u8; NAME_BYTES];
    let mut n = 0;
    for part in [kind.as_bytes(), b"::", method.as_bytes()] {
        let take = part.len().min(NAME_BYTES - n);
        name[n..n + take].copy_from_slice(&part[..take]);
        n += take;
    }
    let e = Entry { seq1: seq + 1, tid: current_thread_id(), frame: crate::vk_bridge::present_count() as u32, this, args: [0; 3], name_len: n as u8, name };
    unsafe { (RING.0.get() as *mut Entry).add(slot).write(e) };
    LAST.with(|l| l.set(slot + 1));
    LAST_SEQ1.with(|s| s.set(seq + 1));
}

/// Attach up to three raw argument words to the call this thread recorded last.
#[inline]
pub fn amend_args(args: [u64; 3]) {
    let slot = LAST.with(|l| l.get());
    let seq1 = LAST_SEQ1.with(|s| s.get());
    if slot == 0 || seq1 == 0 {
        return;
    }
    let e = unsafe { &mut *(RING.0.get() as *mut Entry).add(slot - 1) };
    // Only while the record is still this exact call (the ring may have wrapped).
    if e.seq1 == seq1 && e.tid == current_thread_id() {
        e.args = args;
    }
}

/// The newest records, oldest first: at most `max` of thread `tid` (`None` = every thread).
pub fn recent(tid: Option<u32>, max: usize) -> Vec<CallRecord> {
    let end = SEQ.load(Ordering::Relaxed);
    let mut out = Vec::new();
    let base = RING.0.get() as *const Entry;
    for back in 0..RING_ENTRIES as u64 {
        if out.len() >= max || back >= end {
            break;
        }
        let seq = end - 1 - back;
        let e = unsafe { base.add(seq as usize & (RING_ENTRIES - 1)).read() };
        // A slot the HLE trampolines took (or a record overwritten since) has another number.
        if e.seq1 != seq + 1 || tid.is_some_and(|t| t != e.tid) {
            continue;
        }
        let len = (e.name_len as usize).min(NAME_BYTES);
        out.push(CallRecord { seq, tid: e.tid, frame: e.frame, this: e.this, args: e.args, name: String::from_utf8_lossy(&e.name[..len]).into_owned() });
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_per_thread_and_ordered() {
        let me = current_thread_id();
        push("KindA", "First", 0x10);
        amend_args([1, 2, 3]);
        let other = std::thread::spawn(|| {
            push("KindB", "Elsewhere", 0x20);
            current_thread_id()
        })
        .join()
        .unwrap();
        push("KindA", "Second", 0x30);
        let mine = recent(Some(me), 4096);
        let first = mine.iter().position(|r| r.name == "KindA::First" && r.this == 0x10).expect("first call recorded");
        let second = mine.iter().position(|r| r.name == "KindA::Second" && r.this == 0x30).expect("second call recorded");
        assert!(first < second && mine[first].seq < mine[second].seq);
        assert_eq!(mine[first].args, [1, 2, 3]);
        assert_eq!(mine[second].args, [0; 3], "arguments belong to the call they were attached to");
        assert!(mine.iter().all(|r| r.tid == me));
        assert!(!mine.iter().any(|r| r.name == "KindB::Elsewhere"));
        let theirs = recent(Some(other), 4096);
        assert!(theirs.iter().any(|r| r.name == "KindB::Elsewhere" && r.this == 0x20));
    }

    #[test]
    fn long_names_are_truncated_not_dropped() {
        let me = current_thread_id();
        let long = "M".repeat(200);
        push("Kind", &long, 0x77);
        let r = recent(Some(me), 4096).into_iter().rev().find(|r| r.this == 0x77).expect("recorded");
        assert_eq!(r.name.len(), NAME_BYTES);
        assert!(r.name.starts_with("Kind::MMM"));
    }

    #[test]
    fn amend_args_ignores_stale_sequence_after_wrap() {
        let me = current_thread_id();
        push("KindWrap", "Target", 0x99);
        let saved_slot = LAST.with(|l| l.get());
        let saved_seq1 = LAST_SEQ1.with(|s| s.get());
        // Simulate ring wrap overwriting the saved slot with a newer call from this thread.
        for i in 0..RING_ENTRIES {
            push("KindWrap", "Fill", 0x1000 + i as u64);
        }
        let newest = recent(Some(me), 1)[0].clone();
        assert_eq!(newest.args, [0; 3]);
        // Restore stale thread-local cursor pointing at the overwritten slot; amend must be a no-op.
        LAST.with(|l| l.set(saved_slot));
        LAST_SEQ1.with(|s| s.set(saved_seq1));
        amend_args([0xdead, 0xbeef, 0xcafe]);
        let after = recent(Some(me), 1)[0].clone();
        assert_eq!(after.seq, newest.seq);
        assert_eq!(after.args, [0; 3], "stale amend must not clobber a newer entry");
    }
}
