//! `HAMLET_GPU_MARKERS=1`: `VK_EXT_device_address_binding_report` log for device-loss diagnosis.
//!
//! With the extension enabled the driver reports, through the debug-utils messenger, every
//! bind and unbind of a GPU virtual-address range to a Vulkan object (buffers, images,
//! device memory and the driver's own internal allocations). The callback appends each event
//! here; after a device loss [`describe`] names every object whose range ever covered a
//! `VK_EXT_device_fault` address, with whether it was still bound.

use ash::vk;
use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// One reported bind or unbind.
#[derive(Debug, Clone)]
pub struct BindingEvent {
    pub seq: u64,
    pub base: u64,
    pub size: u64,
    pub bind: bool,
    /// `VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT`: a driver-internal allocation.
    pub internal: bool,
    pub object_type: vk::ObjectType,
    pub handle: u64,
    pub name: Option<String>,
}

/// Events kept (older ones are still counted). About 80 bytes each.
const MAX_EVENTS: usize = 2_000_000;

static ENABLED: AtomicBool = AtomicBool::new(false);
static SEQ: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static EVENTS: Mutex<Vec<BindingEvent>> = Mutex::new(Vec::new());

pub(crate) fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// The extension is on for this process's device.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Record the binding event carried by a messenger callback, if it has one. Returns `true`
/// when the message was a binding report (the caller then ignores it).
///
/// # Safety
/// `data` must be a valid callback-data struct from the loader.
pub(crate) unsafe fn record(data: &vk::DebugUtilsMessengerCallbackDataEXT<'_>) -> bool {
    let mut p = data.p_next as *const vk::BaseInStructure<'_>;
    while !p.is_null() {
        let s = unsafe { &*p };
        if s.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
            let b = unsafe { &*(p as *const vk::DeviceAddressBindingCallbackDataEXT<'_>) };
            let (object_type, handle, name) = if data.object_count > 0 && !data.p_objects.is_null() {
                let o = unsafe { &*data.p_objects };
                let name = (!o.p_object_name.is_null()).then(|| unsafe { CStr::from_ptr(o.p_object_name) }.to_string_lossy().into_owned());
                (o.object_type, o.object_handle, name)
            } else {
                (vk::ObjectType::UNKNOWN, 0, None)
            };
            push(BindingEvent {
                seq: SEQ.fetch_add(1, Ordering::Relaxed),
                base: b.base_address,
                size: b.size,
                bind: b.binding_type == vk::DeviceAddressBindingTypeEXT::BIND,
                internal: b.flags.contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT),
                object_type,
                handle,
                name,
            });
            return true;
        }
        p = s.p_next;
    }
    false
}

/// Append one event (also used by tests).
pub fn push(e: BindingEvent) {
    let mut v = EVENTS.lock().unwrap_or_else(|p| p.into_inner());
    if v.len() < MAX_EVENTS {
        v.push(e);
    } else {
        DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Events whose range covers `addr`, oldest first.
pub fn covering(addr: u64) -> Vec<BindingEvent> {
    let v = EVENTS.lock().unwrap_or_else(|p| p.into_inner());
    v.iter().filter(|e| addr >= e.base && addr - e.base < e.size.max(1)).cloned().collect()
}

/// Lines naming the objects whose range covered `addr` (last 12 events), then the bound-range
/// totals per object type (lowest and highest address), so a fault address can be placed.
pub fn describe(addr: u64) -> Vec<String> {
    let mut out = Vec::new();
    let hits = covering(addr);
    let total = SEQ.load(Ordering::Relaxed);
    if hits.is_empty() {
        out.push(format!("0x{addr:x}: no binding event covers it ({total} events, {} dropped)", DROPPED.load(Ordering::Relaxed)));
    } else {
        out.push(format!("0x{addr:x}: {} binding events cover it ({total} events)", hits.len()));
    }
    for e in hits.iter().rev().take(12).rev() {
        out.push(format!(
            "  #{} {} {:?} 0x{:x} base 0x{:x}+0x{:x} (offset 0x{:x}){}{}",
            e.seq,
            if e.bind { "BIND  " } else { "UNBIND" },
            e.object_type,
            e.handle,
            e.base,
            e.size,
            addr - e.base,
            if e.internal { " internal" } else { "" },
            e.name.as_ref().map(|n| format!(" \"{n}\"")).unwrap_or_default()
        ));
    }
    out
}

/// Per object type: binds, the lowest and the highest bound address (one line each).
pub fn ranges_summary() -> Vec<String> {
    let v = EVENTS.lock().unwrap_or_else(|p| p.into_inner());
    let mut m: std::collections::BTreeMap<(i32, bool), (u64, u64, u64)> = Default::default();
    for e in v.iter().filter(|e| e.bind) {
        let r = m.entry((e.object_type.as_raw(), e.internal)).or_insert((0, u64::MAX, 0));
        r.0 += 1;
        r.1 = r.1.min(e.base);
        r.2 = r.2.max(e.base + e.size);
    }
    m.into_iter()
        .map(|((t, internal), (n, lo, hi))| {
            format!("  {:?}{}: {n} binds, lowest 0x{lo:x}, highest end 0x{hi:x}", vk::ObjectType::from_raw(t), if internal { " (internal)" } else { "" })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covering_finds_bind_and_unbind_of_an_address() {
        let ev = |seq, base, size, bind| BindingEvent {
            seq,
            base,
            size,
            bind,
            internal: false,
            object_type: vk::ObjectType::IMAGE,
            handle: 0x77,
            name: Some("t".into()),
        };
        // A unique range far from anything a live device in another test reports.
        push(ev(u64::MAX - 3, 0x7fff_0000_0000, 0x10000, true));
        push(ev(u64::MAX - 2, 0x7fff_0000_0000, 0x10000, false));
        push(ev(u64::MAX - 1, 0x7fff_0002_0000, 0x10000, true));
        let hits = covering(0x7fff_0000_8000);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].bind && !hits[1].bind);
        let d = describe(0x7fff_0000_8000);
        assert!(d[0].contains("2 binding events"), "{d:?}");
        assert!(d.last().unwrap().contains("UNBIND") && d.last().unwrap().contains("offset 0x8000"), "{d:?}");
        assert!(covering(0x7fff_0001_0000).is_empty());
    }
}
