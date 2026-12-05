//! Deferred queue signals ([`crate::signals`]) against a fake GPU timeline.

use crate::D3D12XRuntime;
use crate::proxy::{self, ProxyState};
use crate::resource::FenceState;
use crate::sys;
use hamlet_vk::GpuProgress;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Default)]
struct FakeGpu {
    submitted: AtomicU64,
    completed: AtomicU64,
    lost: std::sync::atomic::AtomicBool,
}

impl GpuProgress for FakeGpu {
    fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::Acquire)
    }
    fn completed(&self) -> Option<u64> {
        (!self.lost.load(Ordering::Acquire)).then(|| self.completed.load(Ordering::Acquire))
    }
    fn wait(&self, serial: u64, timeout: Duration) -> Option<bool> {
        std::thread::sleep(timeout.min(Duration::from_millis(1)));
        self.completed().map(|c| c >= serial)
    }
}

fn fence_state<'a>(f: *mut c_void) -> &'a FenceState {
    match unsafe { &proxy::obj(f).state } {
        ProxyState::Fence(s) => s,
        _ => unreachable!(),
    }
}

fn value(f: *mut c_void) -> u64 {
    fence_state(f).value.load(Ordering::Acquire)
}

/// Poll until `cond` holds (or 2 s pass).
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

/// Headless runtime whose signals behave as if a presenter were live, driven by `gpu`.
fn live_rt(gpu: &Arc<FakeGpu>) -> D3D12XRuntime {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    rt.presentation.signals.set_progress(Some(Arc::clone(gpu) as Arc<dyn GpuProgress>));
    rt
}

fn signal(rt: &D3D12XRuntime, f: *mut c_void, v: u64) {
    rt.presentation.signals.queue_signal(f, v, fence_state(f));
}

/// `PresentX` as the bridge does it: take the open batch with the frame, "submit" it on the
/// fake GPU, hand the batch over.
fn present(rt: &D3D12XRuntime, gpu: &FakeGpu) {
    let batch = rt.presentation.signals.take_open();
    gpu.submitted.fetch_add(1, Ordering::AcqRel);
    rt.presentation.signals.frame_submitted(batch);
}

#[test]
fn headless_queue_signal_stays_immediate() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    signal(&rt, f, 3);
    assert_eq!(value(f), 3);
    assert_eq!(rt.presentation.signals.stats.deferred.load(Ordering::Relaxed), 0);
    assert_eq!(unsafe { proxy::com_release(f) }, 0);
}

#[test]
fn signal_waits_for_the_gpu_to_finish_its_frame() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    let ev = sys::create_event(true);
    // Registered before the signal: fires only once the GPU finished the frame.
    assert!(!fence_state(f).set_event_on_completion(5, ev));
    signal(&rt, f, 5);
    assert_eq!(value(f), 0, "not signalled at Signal time");
    present(&rt, &gpu);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(value(f), 0, "frame submitted but not finished on the GPU");
    assert_eq!(rt.presentation.signals.held(), (0, 1));
    gpu.completed.store(1, Ordering::Release);
    assert!(eventually(|| value(f) == 5), "signalled once the GPU finished the frame");
    if !ev.is_null() {
        assert!(eventually(|| sys::event_is_signalled(ev)), "event fired by the retire thread");
        sys::close_handle(ev);
    }
    assert!(eventually(|| rt.presentation.signals.held() == (0, 0)));
    assert!(eventually(|| rt.presentation.signals.stats.retired_by_gpu.load(Ordering::Relaxed) == 1), "counted after it fired");
    assert_eq!(unsafe { proxy::com_release(f) }, 0, "the held reference was released");
}

#[test]
fn waiting_on_an_unsubmitted_value_never_deadlocks() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    signal(&rt, f, 6);
    signal(&rt, f, 7);
    signal(&rt, f, 9);
    // The title waits for 7 before it presents: 6 and 7 are released now, 9 stays held.
    let ev = sys::create_event(true);
    let seoc = unsafe { crate::present_tests::vfn::<unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> i32>(f, 9) };
    assert_eq!(unsafe { seoc(f, 7, ev) }, 0);
    assert_eq!(value(f), 7);
    if !ev.is_null() {
        assert!(sys::event_is_signalled(ev));
        sys::close_handle(ev);
    }
    assert_eq!(rt.presentation.signals.stats.forced_by_wait.load(Ordering::Relaxed), 2);
    assert_eq!(rt.presentation.signals.held(), (1, 0));
    // A null event blocks until reached: 9 is open, so it is released, not waited on forever.
    let t = Instant::now();
    assert_eq!(unsafe { seoc(f, 9, std::ptr::null_mut()) }, 0);
    assert_eq!(value(f), 9);
    assert!(t.elapsed() < Duration::from_secs(1));
    assert_eq!(unsafe { proxy::com_release(f) }, 0);
}

#[test]
fn open_signals_age_out_without_a_present() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    signal(&rt, f, 4);
    assert_eq!(value(f), 0);
    assert!(eventually(|| value(f) == 4), "signalled after OPEN_MAX_AGE");
    // The retire thread fires the signal first and counts it after, so the counter can lag
    // the fence value for a moment (this assert read 0 in 5 of 8 isolated runs, phase 2G).
    assert!(eventually(|| rt.presentation.signals.stats.forced_by_age.load(Ordering::Relaxed) == 1));
    assert!(eventually(|| rt.presentation.signals.held() == (0, 0)));
    assert_eq!(unsafe { proxy::com_release(f) }, 0);
}

#[test]
fn lost_progress_and_shutdown_signal_everything_and_never_go_backwards() {
    let gpu = Arc::new(FakeGpu::default());
    let rt = live_rt(&gpu);
    let f = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    let g = rt.create_fence_proxy(std::ptr::null_mut(), 0, 0);
    signal(&rt, f, 4);
    present(&rt, &gpu); // 4 in flight
    signal(&rt, f, 5);
    rt.presentation.signals.flush_open_for(f, 5); // the title waits for 5 first
    assert_eq!(value(f), 5);
    gpu.completed.store(1, Ordering::Release);
    assert!(eventually(|| rt.presentation.signals.held() == (0, 0)));
    assert_eq!(value(f), 5, "the older in-flight 4 does not move the fence back");
    // Device lost: everything in flight is signalled.
    signal(&rt, g, 11);
    present(&rt, &gpu);
    gpu.lost.store(true, Ordering::Release);
    assert!(eventually(|| value(g) == 11));
    gpu.lost.store(false, Ordering::Release);
    // Presenter gone: open entries are signalled at once, later signals are immediate.
    signal(&rt, g, 12);
    rt.presentation.signals.set_progress(None);
    assert_eq!(value(g), 12);
    signal(&rt, g, 13);
    assert_eq!(value(g), 13);
    // Shutdown with something held.
    rt.presentation.signals.set_progress(Some(Arc::clone(&gpu) as Arc<dyn GpuProgress>));
    signal(&rt, g, 14);
    present(&rt, &gpu);
    rt.presentation.signals.shutdown();
    assert_eq!(value(g), 14);
    for p in [f, g] {
        assert_eq!(unsafe { proxy::com_release(p) }, 0);
    }
}
