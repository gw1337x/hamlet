//! Page-granular last-writer tracker for adopted title memory runs (m6 p3m14a, audit §5.3 item 4).
//!
//! Tracks the last writer of each 4 KiB host page touched by DirectStorage, CPU buffer copies at
//! `ExecuteCommandLists`, GPU copies / pipe writes / query resolves, XG texture copies, or host
//! subresource/descriptor writes. Safe to query from the VEH crash handler via `try_lock`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

fn parse_enabled(page_track: Option<&str>, markers: Option<&str>) -> bool {
    page_track == Some("1") || markers == Some("1")
}

/// Page-granular last-writer tracking is a crash-forensics diagnostic tool. Disabled by default
/// outside unit tests unless `HAMLET_PAGE_TRACK=1` or `HAMLET_GPU_MARKERS=1` is set.
pub fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let pt = std::env::var("HAMLET_PAGE_TRACK").ok();
        let gm = std::env::var("HAMLET_GPU_MARKERS").ok();
        parse_enabled(pt.as_deref(), gm.as_deref())
    })
}

/// Maximum number of 4 KiB page entries kept before pruning non-adopted pages.
const MAX_ENTRIES: usize = 262_144;
/// Maximum number of 4 KiB pages recorded per single call (16 MiB cap to keep hot paths O(1)/bounded).
const MAX_PAGES_PER_WRITE: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriterKind {
    DirectStorage,
    CpuCopyAtExecute,
    GpuCopy,
    XgCopy,
    HostWrite,
    MirrorReadback,
}

impl WriterKind {
    pub fn as_str(self) -> &'static str {
        match self {
            WriterKind::DirectStorage => "DirectStorage",
            WriterKind::CpuCopyAtExecute => "CpuCopyAtExecute",
            WriterKind::GpuCopy => "GpuCopy",
            WriterKind::XgCopy => "XgCopy",
            WriterKind::HostWrite => "HostWrite",
            WriterKind::MirrorReadback => "MirrorReadback",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageWriter {
    pub kind: WriterKind,
    pub frame: u64,
    pub tid: u32,
    pub seq: u64,
}

struct State {
    pages: HashMap<u64, PageWriter>,
    adopted: Vec<(u64, u64)>, // (start_page, end_page_excl)
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        pages: HashMap::with_capacity(4096),
        adopted: Vec::new(),
    })
});

static SEQ: AtomicU64 = AtomicU64::new(1);

/// Register an adopted title memory run `[base, base + len)` so pruning prefers keeping its pages.
pub fn register_adopted_run(base: u64, len: u64) {
    if len == 0 {
        return;
    }
    let start = base >> 12;
    let end = base.saturating_add(len.saturating_sub(1)) >> 12;
    let mut st = STATE.lock().unwrap_or_else(|p| p.into_inner());
    st.adopted.push((start, end.saturating_add(1)));
}

/// Record a write of `[addr, addr + len)` by `kind`.
pub fn record_range(addr: u64, len: u64, kind: WriterKind) {
    record_range_inner(addr, len, kind, false);
}

/// Non-blocking `try_lock` variant of [`record_range`] safe to invoke inside VEH handlers.
pub fn record_range_try(addr: u64, len: u64, kind: WriterKind) {
    record_range_inner(addr, len, kind, true);
}

fn record_range_inner(addr: u64, len: u64, kind: WriterKind, non_blocking: bool) {
    if !cfg!(test) && !is_enabled() {
        return;
    }
    if addr < 0x10000 || len == 0 {
        return;
    }
    let start_page = addr >> 12;
    let end_page = addr.saturating_add(len.saturating_sub(1)) >> 12;
    let count = end_page.saturating_sub(start_page).saturating_add(1).min(MAX_PAGES_PER_WRITE);
    let writer = PageWriter {
        kind,
        frame: crate::vk_bridge::present_count(),
        tid: crate::callring::current_thread_id(),
        seq: SEQ.fetch_add(1, Ordering::Relaxed),
    };
    let mut st = if non_blocking {
        match STATE.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        }
    } else {
        STATE.lock().unwrap_or_else(|p| p.into_inner())
    };
    if st.pages.len().saturating_add(count as usize) > MAX_ENTRIES {
        let adopted = st.adopted.clone();
        st.pages.retain(|&p, _| adopted.iter().any(|&(s, e)| p >= s && p < e));
        if st.pages.len().saturating_add(count as usize) > MAX_ENTRIES {
            st.pages.clear();
        }
    }
    for p in start_page..start_page.saturating_add(count) {
        st.pages.insert(p, writer);
    }
}

/// Look up the last writer of the 4 KiB page containing `addr` without blocking (VEH-safe).
pub fn last_writer_try(addr: u64) -> Option<PageWriter> {
    if addr < 0x10000 {
        return None;
    }
    let page = addr >> 12;
    STATE.try_lock().ok().and_then(|st| st.pages.get(&page).copied())
}

/// Human-readable description of the last writer of the 4 KiB page containing `addr` (VEH-safe).
pub fn describe_page(addr: u64) -> String {
    if addr < 0x10000 {
        return "none".to_string();
    }
    let page = addr >> 12;
    match STATE.try_lock() {
        Ok(st) => {
            let adopted = st.adopted.iter().any(|&(s, e)| page >= s && page < e);
            match st.pages.get(&page) {
                Some(w) => format!(
                    "{}(frame={} tid={} seq={} page={:#x} adopted={})",
                    w.kind.as_str(),
                    w.frame,
                    w.tid,
                    w.seq,
                    page << 12,
                    adopted
                ),
                None => format!("none(page={:#x} adopted={})", page << 12, adopted),
            }
        }
        Err(_) => "locked".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pagetrack_env_gating_defaults_off_and_honors_flags() {
        assert!(!parse_enabled(None, None));
        assert!(!parse_enabled(Some("0"), None));
        assert!(!parse_enabled(None, Some("0")));
        assert!(!parse_enabled(Some("0"), Some("0")));
        assert!(parse_enabled(Some("1"), None));
        assert!(parse_enabled(None, Some("1")));
        assert!(parse_enabled(Some("1"), Some("0")));
        assert!(parse_enabled(Some("0"), Some("1")));
    }
}
