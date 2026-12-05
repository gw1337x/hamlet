//! GPU progress of the presenter's frame submissions, readable from any thread.
//!
//! Each `present_frame` submission signals one timeline semaphore with the next serial. The
//! frontend uses it to signal the title's D3D12 fences only once the GPU has finished the
//! frame that executed the work before the signal (see `hamlet-d3d12x` `signals`).

use ash::vk;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Something that reports how far the GPU has got (real: [`GpuTimeline`]; tests: a fake).
pub trait GpuProgress: Send + Sync {
    /// Highest serial submitted so far (0 = nothing submitted).
    fn submitted(&self) -> u64;
    /// Highest serial the GPU has finished, or `None` when progress can no longer be read
    /// (semaphore destroyed, device lost): callers must then treat everything as finished.
    fn completed(&self) -> Option<u64>;
    /// Block until `serial` finishes or `timeout` passes. `None` as for [`Self::completed`].
    fn wait(&self, serial: u64, timeout: Duration) -> Option<bool>;
}

/// Timeline semaphore signalled by every frame submission.
pub struct GpuTimeline {
    device: ash::Device,
    /// Null once destroyed. Readers hold the read lock across a wait, so destruction (write
    /// lock) never frees the semaphore under a waiting thread.
    sem: RwLock<vk::Semaphore>,
    submitted: AtomicU64,
}

impl GpuTimeline {
    pub fn new(device: &ash::Device) -> anyhow::Result<Self> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        let sem = unsafe { device.create_semaphore(&info, None) }?;
        Ok(Self { device: device.clone(), sem: RwLock::new(sem), submitted: AtomicU64::new(0) })
    }

    /// The underlying timeline `VkSemaphore` handle, or `None` once destroyed.
    pub fn semaphore(&self) -> Option<vk::Semaphore> {
        let s = *self.sem.read().unwrap_or_else(|p| p.into_inner());
        (s != vk::Semaphore::null()).then_some(s)
    }

    /// The semaphore and the serial the next submission must signal it with.
    pub fn next_signal(&self) -> Option<(vk::Semaphore, u64)> {
        let s = *self.sem.read().unwrap_or_else(|p| p.into_inner());
        (s != vk::Semaphore::null()).then(|| (s, self.submitted.load(Ordering::Acquire) + 1))
    }

    /// Record that the submission signalling `serial` was queued.
    pub fn mark_submitted(&self, serial: u64) {
        self.submitted.fetch_max(serial, Ordering::AcqRel);
    }

    /// Destroy the semaphore (the device must be idle). Later reads report `None`.
    pub fn destroy(&self) {
        let mut s = self.sem.write().unwrap_or_else(|p| p.into_inner());
        if *s != vk::Semaphore::null() {
            unsafe { self.device.destroy_semaphore(*s, None) };
            *s = vk::Semaphore::null();
        }
    }
}

impl Drop for GpuTimeline {
    fn drop(&mut self) {
        self.destroy();
    }
}

impl GpuProgress for GpuTimeline {
    fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::Acquire)
    }

    fn completed(&self) -> Option<u64> {
        let s = self.sem.read().unwrap_or_else(|p| p.into_inner());
        if *s == vk::Semaphore::null() {
            return None;
        }
        unsafe { self.device.get_semaphore_counter_value(*s) }.ok()
    }

    fn wait(&self, serial: u64, timeout: Duration) -> Option<bool> {
        let s = self.sem.read().unwrap_or_else(|p| p.into_inner());
        if *s == vk::Semaphore::null() {
            return None;
        }
        let sems = [*s];
        let values = [serial];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values);
        match unsafe { self.device.wait_semaphores(&info, timeout.as_nanos().min(u64::MAX as u128) as u64) } {
            Ok(()) => Some(true),
            Err(vk::Result::TIMEOUT) => Some(false),
            Err(_) => None,
        }
    }
}
