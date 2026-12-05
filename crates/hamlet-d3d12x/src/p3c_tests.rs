//! Milestone 6 phase 3C: GPU-completion queue (deferred pipe writes, flush-submit), GPU-ordered
//! copies, null / poison views for unresolvable addresses, the own-range deny-list and the
//! texture re-dirty rule.

use crate::D3D12XRuntime;
use crate::cmd::PipeWrite;
use crate::proxy::{self, ProxyState};
use crate::com::{RESOURCE_DIMENSION_TEXTURE2D, ResourceDesc, SampleDesc};
use crate::resource::FenceState;
use crate::signals::DeferredSignals;
use hamlet_vk::{GpuProgress, RecordedCmd};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Default)]
struct FakeGpu {
    submitted: AtomicU64,
    completed: AtomicU64,
}

impl GpuProgress for FakeGpu {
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

fn eventually(cond: impl Fn() -> bool) -> bool {
    let until = Instant::now() + Duration::from_secs(2);
    while Instant::now() < until {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    cond()
}

fn fence_state<'a>(f: *mut c_void) -> &'a FenceState {
    match unsafe { &proxy::obj(f).state } {
        ProxyState::Fence(s) => s,
        _ => unreachable!(),
    }
}

fn live_rt(gpu: &Arc<FakeGpu>) -> D3D12XRuntime {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    rt.presentation.signals.set_progress(Some(Arc::clone(gpu) as Arc<dyn GpuProgress>));
    rt
}

fn present(s: &DeferredSignals, gpu: &FakeGpu) {
    let batch = s.take_open();
    gpu.submitted.fetch_add(1, Ordering::AcqRel);
    s.frame_submitted(batch);
}

fn read(p: *const u64) -> u64 {
    unsafe { p.read_volatile() }
}

#[test]
fn pipe_writes_land_when_the_gpu_finishes_and_ab_switch_restores_immediate() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let mut mem = Box::new([0u64; 2]);
    let dst = mem.as_mut_ptr() as u64;
    let s = &rt.presentation.signals;
    s.queue_writes(&[PipeWrite { dst, value: 0x77, bytes: 8 }, PipeWrite { dst: dst + 8, value: 0x55, bytes: 4 }], |_| None);
    assert_eq!(read(dst as *const u64), 0, "not stored at ExecuteCommandLists");
    assert_eq!(s.held(), (2, 0));
    present(s, &gpu);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(read(dst as *const u64), 0, "submitted, not finished");
    gpu.completed.store(1, Ordering::Release);
    assert!(eventually(|| read(dst as *const u64) == 0x77 && read((dst + 8) as *const u64) == 0x55));
    assert!(eventually(|| s.stats.writes_retired_by_gpu.load(Ordering::Relaxed) == 2));
    assert_eq!(s.stats.writes_deferred.load(Ordering::Relaxed), 2);

    // `HAMLET_DEFER_PIPE_WRITES=0`: immediate, even while live.
    let ab = DeferredSignals::with_modes(true, false);
    ab.set_progress(Some(Arc::clone(&gpu) as Arc<dyn GpuProgress>));
    ab.queue_writes(&[PipeWrite { dst, value: 0x99, bytes: 8 }], |_| None);
    assert_eq!(read(dst as *const u64), 0x99);
    assert_eq!(ab.stats.writes_immediate.load(Ordering::Relaxed), 1);
    ab.shutdown();
    drop(mem);
}

#[test]
fn a_pipe_write_onto_a_fence_value_is_that_fences_signal() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    let addr = &fence_state(f).value as *const AtomicU64 as u64;
    rt.presentation.fence_addrs.lock().unwrap().insert(addr, f as usize);
    assert_eq!(rt.fence_at_address(addr), Some(f));
    assert_eq!(rt.fence_at_address(addr + 8), None);
    let ev = crate::sys::create_event(true);
    assert!(!fence_state(f).set_event_on_completion(3, ev));
    let s = &rt.presentation.signals;
    s.queue_writes(&[PipeWrite { dst: addr, value: 3, bytes: 8 }], |d| rt.fence_at_address(d));
    assert_eq!(fence_state(f).value.load(Ordering::Acquire), 0);
    assert!(s.holds(f), "held as a fence entry");
    // A wait on it before the next submission releases it (never deadlocks).
    s.flush_open_for(f, 3);
    assert_eq!(fence_state(f).value.load(Ordering::Acquire), 3);
    if !ev.is_null() {
        assert!(crate::sys::event_is_signalled(ev), "the fence's event fired");
        crate::sys::close_handle(ev);
    }
    assert_eq!(s.stats.writes_to_fences.load(Ordering::Relaxed), 1);
    assert_eq!(unsafe { proxy::com_release(f) }, 0, "held reference released");
}

#[test]
fn a_wait_releases_the_writes_queued_before_its_signal() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    let mut mem = Box::new([0u64; 2]);
    let dst = mem.as_mut_ptr() as u64;
    let s = &rt.presentation.signals;
    s.queue_writes(&[PipeWrite { dst, value: 1, bytes: 8 }], |_| None);
    s.queue_signal(f, 2, fence_state(f));
    s.queue_writes(&[PipeWrite { dst: dst + 8, value: 2, bytes: 8 }], |_| None);
    s.flush_open_for(f, 2);
    assert_eq!(read(dst as *const u64), 1, "earlier write released with the signal");
    assert_eq!(read((dst + 8) as *const u64), 0, "later write still held");
    assert_eq!(s.held(), (1, 0));
    s.shutdown();
    assert_eq!(read((dst + 8) as *const u64), 2);
    assert_eq!(unsafe { proxy::com_release(f) }, 0);
    drop(mem);
}

#[test]
fn aged_open_entries_are_flush_submitted_not_released() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    let flushes = Arc::new(AtomicU64::new(0));
    {
        // The runtime's flusher reaches it the same way: by address (shutdown joins the thread).
        let sp = &rt.presentation.signals as *const DeferredSignals as usize;
        let (gpu2, n) = (Arc::clone(&gpu), Arc::clone(&flushes));
        let flusher: crate::signals::Flusher = Arc::new(move || {
            n.fetch_add(1, Ordering::Relaxed);
            present(unsafe { &*(sp as *const DeferredSignals) }, &gpu2);
            true
        });
        rt.presentation.signals.set_flusher(Some(flusher));
    }
    let s = &rt.presentation.signals;
    s.queue_signal(f, 4, fence_state(f));
    assert!(eventually(|| flushes.load(Ordering::Relaxed) == 1), "flushed after OPEN_MAX_AGE");
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(fence_state(f).value.load(Ordering::Acquire), 0, "flushed work is not done until the GPU finishes it");
    assert_eq!(s.held(), (0, 1));
    gpu.completed.store(1, Ordering::Release);
    assert!(eventually(|| fence_state(f).value.load(Ordering::Acquire) == 4));
    assert!(eventually(|| s.stats.retired_by_gpu.load(Ordering::Relaxed) == 1));
    assert_eq!(s.stats.forced_by_age.load(Ordering::Relaxed), 0);

    // A flush that cannot be made falls back to the age release.
    s.set_flusher(Some(Arc::new(|| false)));
    s.queue_signal(f, 5, fence_state(f));
    assert!(eventually(|| fence_state(f).value.load(Ordering::Acquire) == 5));
    assert!(eventually(|| s.stats.forced_by_age.load(Ordering::Relaxed) == 1));
    s.shutdown(); // drops the flusher and joins the thread
    assert_eq!(unsafe { proxy::com_release(f) }, 0);
}

#[test]
fn copies_run_at_execute_headless_and_stay_queued_for_the_gpu_live() {
    let src = crate::sys::HostAlloc::new(0x10000).unwrap();
    let dst = crate::sys::HostAlloc::new(0x10000).unwrap();
    unsafe { std::ptr::write_bytes(src.ptr(), 0xAB, 0x100) };
    let copy = RecordedCmd::CopyBuffer { src_host: src.ptr() as u64, dst_host: dst.ptr() as u64, bytes: 0x100 };
    // Headless: the CPU copies at ExecuteCommandLists, in list order; the command is dropped.
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let kept = rt.execute_copies(&[RecordedCmd::SetPrimitiveTopology(4), copy.clone()]);
    assert_eq!(kept.len(), 1);
    assert_eq!(unsafe { *dst.ptr().add(0xFF) }, 0xAB);
    assert_eq!(rt.presentation.cpu_copies_at_execute.load(Ordering::Relaxed), 1);
    // Live: kept in the stream for vkCmdCopyBuffer; both ranges aliased for import.
    unsafe { std::ptr::write_bytes(dst.ptr(), 0, 0x100) };
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    rt.gpu.register_range(src.ptr() as u64, 0x10000);
    rt.gpu.register_range(dst.ptr() as u64, 0x10000);
    let kept = rt.execute_copies(std::slice::from_ref(&copy));
    assert_eq!(kept, vec![copy.clone()]);
    assert_eq!(unsafe { *dst.ptr() }, 0, "not copied by the CPU");
    assert_eq!(rt.presentation.gpu_copies_queued.load(Ordering::Relaxed), 1);
    assert!(rt.gpu.existing_guest_va(dst.ptr() as u64).is_some());
    // Live, into a tracked sampled texture: CPU at execute, texture marked dirty.
    let desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 8,
        height: 8,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 65,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..Default::default()
    };
    let t = crate::device::sampled_texture(9, None, &desc, None, dst.ptr() as u64, 0x10000).unwrap();
    rt.gpu.track_sampled(t);
    let kept = rt.execute_copies(std::slice::from_ref(&copy));
    assert!(kept.is_empty());
    assert_eq!(unsafe { *dst.ptr() }, 0xAB);
    assert!(rt.gpu.with_sampled(|s| s.by_key.get(&9).is_some_and(|t| t.dirty)));
}

#[test]
fn unresolvable_views_are_null_and_roots_point_at_the_poison_window() {
    use hamlet_vk::page_table::{GUARD_PAGES, GuestAliasSpace, HIGH_GUARD_FIRST, POISON_GUEST_VA};
    let rt = D3D12XRuntime::new(false, None).unwrap();
    // The first 64 KiB are never committed: unresolvable.
    let host = 0x1000u64;
    assert_eq!(rt.gpu.guest_va_checked(host, "test"), None);
    assert_eq!(rt.gpu.guest_va_checked(0, "test"), Some(0));
    assert_eq!(rt.gpu.buffer_view_base(host, 1000), (0, 0), "null buffer view: num_records = 0");
    assert_eq!(rt.gpu.cbv_slot_checked(host, 256), crate::gpu::cbv_slot(0, 0));
    assert_eq!(rt.gpu.root_guest_va(host, "root_view"), POISON_GUEST_VA);
    assert_eq!(rt.gpu.null_views_unresolved.load(Ordering::Relaxed), 2);
    assert_eq!(rt.gpu.poison_roots_unresolved.load(Ordering::Relaxed), 1);
    // A resolvable address keeps its records.
    let mem = crate::sys::HostAlloc::new(0x10000).unwrap();
    rt.gpu.register_range(mem.ptr() as u64, 0x10000);
    let (g, n) = rt.gpu.buffer_view_base(mem.ptr() as u64 + 0x40, 7);
    assert!(g != 0 && n == 7);
    // Both crates agree on the guard pages, and the poison window is never handed out.
    assert_eq!(hamlet_spv::emit::STORE_HIGH_GUARD_FIRST, HIGH_GUARD_FIRST);
    assert_eq!(hamlet_spv::emit::STORE_GUARD_PAGES, GUARD_PAGES);
    assert_eq!(POISON_GUEST_VA >> 16, HIGH_GUARD_FIRST as u64);
    assert!(GuestAliasSpace::is_guard(0) && GuestAliasSpace::is_guard(GUARD_PAGES - 1));
    assert!(!GuestAliasSpace::is_guard(GUARD_PAGES) && !GuestAliasSpace::is_guard(HIGH_GUARD_FIRST - 1));
    assert!(GuestAliasSpace::is_guard(HIGH_GUARD_FIRST) && GuestAliasSpace::is_guard(0xFFFF));
    let mut a = GuestAliasSpace::new();
    assert_eq!(a.free_pages(), HIGH_GUARD_FIRST - GUARD_PAGES);
    // Ask for every free page: granted up to the poison window, never into it.
    let g = a.alias(0x7000_0000_0000, (a.free_pages() as u64) << 16).unwrap();
    assert_eq!(g, (GUARD_PAGES as u64) << 16);
    assert_eq!(a.free_pages(), 0);
    assert_eq!(a.alias(0x7100_0000_0000, 0x10000), None);
}

/// m6 p3f: a GPU-only title reservation (reserved, never committed) resolves through a virtual
/// region of the guest high window: buffer views and root views keep their records, and
/// `CopyPageMappings*X` into it becomes remaps whose source is the pool page's host address.
#[test]
fn gpu_only_reservation_resolves_through_the_high_window() {
    use crate::cmd::{MAPPING_PAGE_BYTES as P, PAGE_MAPPING_RANGE_INCREMENTING, PAGE_MAPPING_RANGE_NULL, PageMappingRange, expand_page_ranges};
    use hamlet_vk::page_table::{HIGH_FIRST, POISON_GUEST_VA, TABLE_PAGES};
    use hamlet_vk::{GuestPageRemap, RecordedCmd};
    // Both crates agree on the table shape.
    assert_eq!(hamlet_spv::emit::GUEST_TABLE_PAGES, TABLE_PAGES);
    assert_eq!(hamlet_spv::emit::GUEST_HIGH_FIRST, HIGH_FIRST);

    let rt = D3D12XRuntime::new(false, None).unwrap();
    // An address range nothing is mapped at (a reservation the CPU never touches).
    let (resv, len) = (0x0000_6100_0000_0000u64, 1u64 << 30);
    crate::sys::register_gpu_only_reservation(resv as usize, len as usize);
    let host = resv + 5 * P + 0x40;
    let g = rt.gpu.guest_va_checked(host, "test").expect("virtual region");
    assert_eq!(g, ((HIGH_FIRST as u64) << 16) + 5 * P + 0x40);
    assert!(crate::gpu::GpuMemory::is_virtual_guest(g));
    assert_eq!(rt.gpu.buffer_view_base(host, 9), (g, 9));
    assert_eq!(rt.gpu.root_guest_va(host, "root_view"), g);
    assert_ne!(rt.gpu.root_guest_va(host, "root_view"), POISON_GUEST_VA);
    assert_eq!(rt.gpu.null_views_unresolved.load(Ordering::Relaxed), 0);
    // The native buffer slot carries the 48-bit base.
    assert_eq!(crate::gpu::buffer_slot(g, 16, 9)[0] & 0xFFFF_FFFF_FFFF, g);

    // Mappings: 3 pool pages from pool page 2, then 1 page unmapped.
    let pool = crate::sys::HostAlloc::new(8 * P as usize).unwrap();
    let pva = (pool.ptr() as u64).next_multiple_of(P);
    let ranges = [
        PageMappingRange { range_type: PAGE_MAPPING_RANGE_INCREMENTING, start_page_index_in_pool: 2, page_count: 3 },
        PageMappingRange { range_type: PAGE_MAPPING_RANGE_NULL, start_page_index_in_pool: 0, page_count: 1 },
    ];
    let steps = expand_page_ranges(resv + 4 * P, &ranges, pva, 6, 0).unwrap();
    let before = rt.pending_frame_cmds().len();
    rt.submit_page_mappings(&steps, 0);
    let first = HIGH_FIRST + 4;
    assert_eq!(
        &rt.pending_frame_cmds()[before..],
        &[RecordedCmd::RemapGuestPages {
            remaps: vec![
                GuestPageRemap { dst_page: first, src_page: 0, count: 3, constant: false, src_host: pva + 2 * P },
                GuestPageRemap { dst_page: first + 3, src_page: 0, count: 1, constant: false, src_host: 0 },
            ],
            no_hazard: false,
        }]
    );
    let rep = rt.presentation_report();
    assert_eq!((rep.page_mapping_virtual_mapped_pages, rep.page_mapping_virtual_unmapped_pages, rep.page_mapping_unaliased_pages), (3, 1, 0));
    // The pool needed no guest alias.
    assert_eq!(rt.gpu.existing_guest_va(pva), None);
    crate::sys::unregister_gpu_only_reservation(resv as usize);
}

#[test]
fn hamlet_owned_memory_is_never_adopted_or_aliased() {
    let mem = crate::sys::HostAlloc::new(0x40000).unwrap();
    let base = mem.ptr() as u64;
    hamlet_vk::own_ranges::register_raw(base + 0x20000, 0x20000, "test.page_table");
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let before = crate::sys::RUN_OWN_STOPS.load(Ordering::Relaxed);
    // One allocation, one OS region: the run would cover the own mapping, so it is refused.
    assert_eq!(rt.gpu.guest_va_checked(base + 0x100, "test"), None);
    assert!(crate::sys::RUN_OWN_STOPS.load(Ordering::Relaxed) > before);
    assert_eq!(rt.gpu.adopted.load(Ordering::Relaxed), 0);
    // The alias space refuses it even when asked directly.
    let mut a = hamlet_vk::GuestAliasSpace::new();
    assert_eq!(a.alias(base + 0x20000, 0x1000), None);
    assert!(a.alias(base, 0x10000).is_some(), "the title part below it is fine");
    hamlet_vk::own_ranges::release_raw(base + 0x20000);
    assert!(rt.gpu.guest_va_checked(base + 0x100, "test").is_some_and(|g| g != 0), "adopted once released");
}

#[test]
fn deferred_texture_uploads_only_count_large_textures_against_the_cap() {
    use crate::vk_bridge::{SMALL_TEXTURE_BYTES, TEXTURE_UPLOADS_PER_PRESENT, defer_upload};
    let budget = 32 << 20;
    // The first upload of a present always goes.
    assert!(!defer_upload(64 << 20, 0, 0, 0, budget));
    // Small textures are bounded by bytes only.
    assert!(!defer_upload(SMALL_TEXTURE_BYTES, 500, TEXTURE_UPLOADS_PER_PRESENT, 1 << 20, budget));
    assert!(defer_upload(SMALL_TEXTURE_BYTES, 500, 0, budget, budget));
    // Large ones also by count.
    assert!(defer_upload(SMALL_TEXTURE_BYTES + 1, 100, TEXTURE_UPLOADS_PER_PRESENT, 1 << 20, budget));
    assert!(!defer_upload(SMALL_TEXTURE_BYTES + 1, 100, TEXTURE_UPLOADS_PER_PRESENT - 1, 1 << 20, budget));
}

#[test]
fn ray_query_modules_are_detected_from_their_capabilities() {
    use crate::vk_bridge::uses_ray_query;
    let header = [0x0723_0203u32, 0x0001_0600, 0, 100, 0];
    let cap = |c: u32| [(2 << 16) | 17, c];
    let mut m: Vec<u32> = header.to_vec();
    m.extend(cap(1)); // Shader
    assert!(!uses_ray_query(&m));
    m.extend(cap(4472)); // RayQueryKHR
    assert!(uses_ray_query(&m));
    assert!(!uses_ray_query(&[]));
}
