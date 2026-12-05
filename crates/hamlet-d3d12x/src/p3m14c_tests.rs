//! Phase 3M-14C unit and multi-threaded stress tests:
//! - DirectStorage `EnqueueStatus` slot reset on reuse
//! - DirectStorage concurrent `Submit` FIFO completion ordering (`exec_lock`)
//! - Non-overlapping adopted title memory runs on backward/adjacent probes
//! - `c5-mask-export` `hw_state_census` key aggregation

use crate::D3D12XRuntime;
use crate::com::{Guid, HResult, S_OK};
use crate::services::DsRequestRaw;
use std::ffi::c_void;
use std::io::Write;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

unsafe fn vfn<F: Copy>(obj: *mut c_void, idx: usize) -> F {
    unsafe {
        let vtbl = *(obj as *const *const usize);
        std::mem::transmute_copy::<usize, F>(&*vtbl.add(idx))
    }
}

type FnCreateQueue = unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult;
type FnCreateStatus = unsafe extern "system" fn(*mut c_void, u32, *const i8, *const Guid, *mut *mut c_void) -> HResult;
type FnEnqueueReq = unsafe extern "system" fn(*mut c_void, *const DsRequestRaw);
type FnEnqueueStatus = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
type FnSubmit = unsafe extern "system" fn(*mut c_void);
type FnIsComplete = unsafe extern "system" fn(*mut c_void, u32) -> bool;
type FnGetHResult = unsafe extern "system" fn(*mut c_void, u32) -> HResult;
type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;

const OPT_ZLIB: u64 = 1;
const OPT_MEMORY_SOURCE: u64 = 1 << 22;
const E_PENDING: HResult = 0x8000_000Au32 as i32;

#[test]
fn dstorage_enqueue_status_resets_reused_slot_before_submit() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let factory = rt.create_dstorage_factory();
    unsafe {
        let mut queue = null_mut();
        assert_eq!(vfn::<FnCreateQueue>(factory, 3)(factory, std::ptr::null(), &Guid::default(), &mut queue), S_OK);
        let mut status = null_mut();
        assert_eq!(vfn::<FnCreateStatus>(factory, 5)(factory, 4, std::ptr::null(), &Guid::default(), &mut status), S_OK);

        let enqueue_req = vfn::<FnEnqueueReq>(queue, 3);
        let enqueue_status = vfn::<FnEnqueueStatus>(queue, 4);
        let submit = vfn::<FnSubmit>(queue, 6);
        let is_complete = vfn::<FnIsComplete>(status, 3);
        let get_hr = vfn::<FnGetHResult>(status, 4);

        let src1 = vec![0xA1u8; 4096];
        let mut dst1 = vec![0u8; 4096];
        let req1 = DsRequestRaw {
            options: OPT_MEMORY_SOURCE,
            destination: dst1.as_mut_ptr() as u64,
            destination_size: dst1.len() as u32,
            source: src1.as_ptr() as u64,
            source_size: src1.len() as u32,
            ..Default::default()
        };
        enqueue_req(queue, &req1);
        enqueue_status(queue, status, 0);
        assert!(!is_complete(status, 0), "status must be incomplete before first Submit");
        assert_eq!(get_hr(status, 0), E_PENDING);

        submit(queue);
        assert!(is_complete(status, 0), "status must be complete after first Submit");
        assert_eq!(get_hr(status, 0), S_OK);
        assert_eq!(dst1, src1);

        // Reuse the exact same status array slot 0 for a second request.
        let src2 = vec![0xB2u8; 4096];
        let mut dst2 = vec![0u8; 4096];
        let req2 = DsRequestRaw {
            options: OPT_MEMORY_SOURCE,
            destination: dst2.as_mut_ptr() as u64,
            destination_size: dst2.len() as u32,
            source: src2.as_ptr() as u64,
            source_size: src2.len() as u32,
            ..Default::default()
        };
        enqueue_req(queue, &req2);
        enqueue_status(queue, status, 0);
        // CRITICAL: reused slot must immediately become incomplete before Submit runs!
        assert!(!is_complete(status, 0), "reused status slot must reset to incomplete on EnqueueStatus");
        assert_eq!(get_hr(status, 0), E_PENDING);
        assert_eq!(dst2[0], 0, "destination not written yet before Submit");

        submit(queue);
        assert!(is_complete(status, 0));
        assert_eq!(get_hr(status, 0), S_OK);
        assert_eq!(dst2, src2);

        for o in [status, queue, factory] {
            vfn::<FnRelease>(o, 2)(o);
        }
    }
}

#[test]
fn dstorage_concurrent_submits_preserve_fifo_completion_order() {
    let rt = Arc::new(D3D12XRuntime::new(false, None).unwrap());
    let factory = rt.create_dstorage_factory();
    unsafe {
        let mut queue = null_mut();
        assert_eq!(vfn::<FnCreateQueue>(factory, 3)(factory, std::ptr::null(), &Guid::default(), &mut queue), S_OK);
        let mut status = null_mut();
        assert_eq!(vfn::<FnCreateStatus>(factory, 5)(factory, 8, std::ptr::null(), &Guid::default(), &mut status), S_OK);

        // Prepare a 512 KiB zlib payload so batch A takes measurable CPU time to inflate.
        let payload_a: Vec<u8> = (0..512 * 1024usize).map(|i| ((i.wrapping_mul(31) ^ (i >> 5)) & 0xFF) as u8).collect();
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&payload_a).unwrap();
        let zdata_a = Arc::new(enc.finish().unwrap());

        let payload_b = Arc::new(vec![0x5Au8; 64]);

        let q_addr = queue as usize;
        let s_addr = status as usize;

        for round in 0..8usize {
            let mut dst_a = vec![0u8; payload_a.len()];
            let mut dst_b = vec![0u8; payload_b.len()];
            let dst_a_ptr = dst_a.as_mut_ptr() as usize;
            let dst_b_ptr = dst_b.as_mut_ptr() as usize;
            let z_a = Arc::clone(&zdata_a);
            let p_b = Arc::clone(&payload_b);

            let enqueue_req = vfn::<FnEnqueueReq>(queue, 3);
            let enqueue_status = vfn::<FnEnqueueStatus>(queue, 4);
            let submit = vfn::<FnSubmit>(queue, 6);
            let is_complete = vfn::<FnIsComplete>(status, 3);

            // Enqueue heavy zlib request A (multiple times to stretch Submit A's execution time).
            let req_a = DsRequestRaw {
                options: OPT_MEMORY_SOURCE | OPT_ZLIB,
                destination: dst_a_ptr as u64,
                destination_size: payload_a.len() as u32,
                source: z_a.as_ptr() as u64,
                source_size: z_a.len() as u32,
                ..Default::default()
            };
            for _ in 0..4 {
                enqueue_req(queue, &req_a);
            }
            enqueue_status(queue, status, 0);

            let barrier = Arc::new(Barrier::new(2));
            let b_clone = Arc::clone(&barrier);
            let a_done = Arc::new(AtomicBool::new(false));
            let a_done_clone = Arc::clone(&a_done);

            // Thread A submits the heavy batch (draining req_a x4 + status[0]).
            let th_a = std::thread::spawn(move || {
                b_clone.wait();
                submit(q_addr as *mut c_void);
                a_done_clone.store(true, Ordering::Release);
            });

            // Thread B waits briefly for A to enter Submit, then enqueues tiny req B + status[1] + Submit.
            barrier.wait();
            std::thread::yield_now();
            let req_b = DsRequestRaw {
                options: OPT_MEMORY_SOURCE,
                destination: dst_b_ptr as u64,
                destination_size: p_b.len() as u32,
                source: p_b.as_ptr() as u64,
                source_size: p_b.len() as u32,
                ..Default::default()
            };
            enqueue_req(q_addr as *mut c_void, &req_b);
            enqueue_status(q_addr as *mut c_void, s_addr as *mut c_void, 1);
            submit(q_addr as *mut c_void);

            // By the time status[1] is complete, ALL earlier work on this queue (req_a + status[0])
            // MUST already be completely finished and visible in dst_a!
            assert!(is_complete(s_addr as *mut c_void, 1), "round {round}: status[1] complete");
            assert!(is_complete(s_addr as *mut c_void, 0), "round {round}: status[0] must complete before status[1]");
            assert_eq!(dst_a[0], payload_a[0], "round {round}: dst_a start must be written before status[1]");
            assert_eq!(
                dst_a[payload_a.len() - 1],
                payload_a[payload_a.len() - 1],
                "round {round}: dst_a tail must be written before status[1]"
            );
            assert_eq!(dst_b, *payload_b, "round {round}: dst_b written");

            th_a.join().unwrap();
            assert!(a_done.load(Ordering::Acquire));
        }

        for o in [status, queue, factory] {
            vfn::<FnRelease>(o, 2)(o);
        }
    }
}

#[test]
fn adopted_runs_never_overlap_on_backward_probes() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    // Allocate a standalone 8 MiB committed RW HostAlloc (not registered with GpuMemory, so
    // probing it exercises the title-memory adoption path).
    let alloc = crate::sys::HostAlloc::new(8 << 20).expect("HostAlloc 8 MiB");
    let base = alloc.ptr() as u64;

    // Probe high address first, then lower addresses inside the same allocation (exact pattern
    // that previously created overlapping 256 MiB runs #8/#9 and #10/#11).
    let p_high = base + (6 << 20) + 0x180;
    let p_mid = base + (4 << 20) + 0x100;
    let p_low = base + 0x200;

    let g_high = rt.gpu.guest_va_checked(p_high, "test-high").expect("adopt high");
    let g_mid = rt.gpu.guest_va_checked(p_mid, "test-mid").expect("resolve mid");
    let g_low = rt.gpu.guest_va_checked(p_low, "test-low").expect("resolve low");

    // All three probes must share one linear guest mapping with zero overlapping regions.
    assert_eq!(g_high - g_mid, p_high - p_mid, "high and mid share one contiguous alias");
    assert_eq!(g_mid - g_low, p_mid - p_low, "mid and low share one contiguous alias");

    let regions = rt.gpu.alias_regions();
    let matching: Vec<_> = regions.iter().filter(|r| !r.virtual_only && r.contains_host(p_high)).collect();
    assert_eq!(matching.len(), 1, "exactly one alias region covers the allocation: {matching:?}");
    // Verify no pair of non-virtual alias regions overlaps on the host side.
    for (i, a) in regions.iter().enumerate() {
        if a.virtual_only {
            continue;
        }
        for b in &regions[i + 1..] {
            if b.virtual_only {
                continue;
            }
            let disjoint = a.host_base + a.len <= b.host_base || b.host_base + b.len <= a.host_base;
            assert!(disjoint, "overlapping alias regions: {a:?} vs {b:?}");
        }
    }
    drop(alloc);
}

#[test]
fn c5_mask_export_census_aggregates_by_mesh_flag() {
    crate::hwstate::note(|| "c5-mask-export mesh=true".to_string());
    crate::hwstate::note(|| "c5-mask-export mesh=false".to_string());
    let snap = crate::hwstate::snapshot();
    assert!(snap.get("c5-mask-export mesh=true").copied().unwrap_or(0) >= 1);
    assert!(snap.get("c5-mask-export mesh=false").copied().unwrap_or(0) >= 1);
}
