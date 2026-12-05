//! Milestone 6 phase 3M-13A regression tests:
//!
//! 1. `CreatePlacedRawShaderResourceViewX` (slot 70) and `CopyDescriptorsSimple` (slot 24)
//!    record real arguments in [`crate::callring`];
//! 2. Zero-count and out-of-range / overflowing `CopyDescriptorsSimple` calls are safe;
//! 3. Multi-threaded concurrency stress test across `CreatePlacedRawShaderResourceViewX`,
//!    `CopyDescriptorsSimple`, concurrent descriptor-heap create/destroy, and `guest_va_checked`
//!    adoption.

use super::*;
use crate::com::*;
use crate::present_tests::{Objects, release, vfn};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Arc, Barrier};

type FnCreateDescriptorHeap =
    unsafe extern "system" fn(*mut c_void, *const DescriptorHeapDesc, *const Guid, *mut *mut c_void) -> HResult;
type FnCpuStart = unsafe extern "system" fn(*mut c_void) -> u64;
type FnCreatePlacedRawSrvX = unsafe extern "system" fn(*mut c_void, *const ResourceDesc, *const c_void, u64);
type FnCopyDescriptorsSimple = unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32);

fn make_buffer_srv_desc(location: u64, num_elements: u32, stride: u32, flags: u32) -> [u8; 64] {
    let mut b = [0u8; 64];
    // Format = 0 (RAW/structured), ViewDimension = 1 (BUFFER), Shader4ComponentMapping = 0x1688
    b[0..4].copy_from_slice(&0u32.to_le_bytes());
    b[4..8].copy_from_slice(&1u32.to_le_bytes());
    b[8..12].copy_from_slice(&0x1688u32.to_le_bytes());
    // FirstElement @16 = 0, NumElements @24, StructureByteStride @28, Flags @32
    b[24..28].copy_from_slice(&num_elements.to_le_bytes());
    b[28..32].copy_from_slice(&stride.to_le_bytes());
    b[32..36].copy_from_slice(&flags.to_le_bytes());
    // ResourceLocation @40
    b[40..48].copy_from_slice(&location.to_le_bytes());
    b
}

fn create_cbv_srv_uav_heap(dev: *mut c_void, count: u32) -> (*mut c_void, u64) {
    let create_heap: FnCreateDescriptorHeap = unsafe { vfn(dev, 14) };
    let desc = DescriptorHeapDesc {
        heap_type: DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: count,
        flags: 1,
        node_mask: 0,
    };
    let mut heap = null_mut();
    let guid = Guid::default();
    let hr = unsafe { create_heap(dev, &desc, &guid, &mut heap) };
    assert_eq!(hr, S_OK);
    assert!(!heap.is_null());
    let cpu_start: FnCpuStart = unsafe { vfn(heap, 9) };
    let start = unsafe { cpu_start(heap) };
    assert_ne!(start, 0);
    (heap, start)
}

#[test]
fn placed_raw_srv_and_copy_descriptors_simple_record_callring_args() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let o = unsafe { Objects::new(&rt) };
    let (src_heap, src_base) = create_cbv_srv_uav_heap(o.dev, 8);
    let (dst_heap, dst_base) = create_cbv_srv_uav_heap(o.dev, 8);

    // Back a host buffer so `guest_va` resolves cleanly.
    let backing = crate::sys::HostAlloc::new(4096).expect("host alloc");
    let loc = backing.ptr() as u64;
    rt.gpu.register_range(loc, backing.len() as u64);

    let srv_desc = make_buffer_srv_desc(loc, 64, 16, 0);
    let rdesc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_BUFFER,
        width: 1024,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        ..Default::default()
    };

    let create_srv: FnCreatePlacedRawSrvX = unsafe { vfn(o.dev, 70) };
    let copy_simple: FnCopyDescriptorsSimple = unsafe { vfn(o.dev, 24) };

    let me = crate::callring::current_thread_id();
    let src_slot = src_base + 32 * 2;
    let dst_slot = dst_base + 32 * 5;

    unsafe {
        create_srv(o.dev, &rdesc, srv_desc.as_ptr() as *const c_void, src_slot);
        copy_simple(o.dev, 1, dst_slot, src_slot, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    // Destination slot must match source slot byte-for-byte (32 bytes).
    let src_bytes = unsafe { std::slice::from_raw_parts(src_slot as *const u8, 32) };
    let dst_bytes = unsafe { std::slice::from_raw_parts(dst_slot as *const u8, 32) };
    assert_eq!(dst_bytes, src_bytes);
    let tag = u64::from_le_bytes(dst_bytes[24..32].try_into().unwrap());
    assert_eq!(tag, crate::device::DESC_TAG_SRV as u64);

    // Call ring must contain the real arguments for both calls.
    let rec = crate::callring::recent(Some(me), 128);
    let srv_rec = rec
        .iter()
        .rev()
        .find(|r| r.name == "ID3D12Device::CreatePlacedRawShaderResourceViewX" && r.args[0] == src_slot)
        .expect("CreatePlacedRawShaderResourceViewX recorded with args");
    assert_eq!(srv_rec.args[1], loc);
    assert_eq!(srv_rec.args[2], 1u64 << 32, "view_dim=1, format=0");

    let copy_rec = rec
        .iter()
        .rev()
        .find(|r| r.name == "ID3D12Device::CopyDescriptorsSimple" && r.args[1] == dst_slot)
        .expect("CopyDescriptorsSimple recorded with args");
    assert_eq!(copy_rec.args[0], ((DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV as u64) << 32) | 1);
    assert_eq!(copy_rec.args[2], src_slot);

    unsafe {
        release(dst_heap);
        release(src_heap);
    }
}

#[test]
fn copy_descriptors_zero_count_and_foreign_handles_are_safe() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let o = unsafe { Objects::new(&rt) };
    let (heap, base) = create_cbv_srv_uav_heap(o.dev, 4);
    let copy_simple: FnCopyDescriptorsSimple = unsafe { vfn(o.dev, 24) };

    // Zero count is a clean no-op and must not increment foreign-handle telemetry.
    unsafe { copy_simple(o.dev, 0, base, base, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let counts = rt.telemetry.snapshot().call_counts;
    assert_eq!(counts.get("ID3D12Device::CopyDescriptors(foreign-handle)").copied().unwrap_or(0), 0);

    // Out-of-bounds count and foreign handles are safely rejected.
    unsafe {
        copy_simple(o.dev, 8, base, base, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        copy_simple(o.dev, u32::MAX, base, base, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        copy_simple(o.dev, 1, 0x1000, base, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    let counts = rt.telemetry.snapshot().call_counts;
    assert_eq!(counts.get("ID3D12Device::CopyDescriptors(foreign-handle)").copied().unwrap_or(0), 3);

    unsafe { release(heap) };
}

#[test]
fn concurrent_placed_raw_srv_and_copy_descriptors_stress() {
    const THREADS: usize = 8;
    const SLOTS_PER_THREAD: usize = 64;

    let rt = D3D12XRuntime::new(false, None).unwrap();
    let o = unsafe { Objects::new(&rt) };
    let total_slots = (THREADS * SLOTS_PER_THREAD) as u32;
    let (src_heap, src_base) = create_cbv_srv_uav_heap(o.dev, total_slots);
    let (dst_heap, dst_base) = create_cbv_srv_uav_heap(o.dev, total_slots);

    // A single committed RW allocation that all threads concurrently ask `guest_va_checked`
    // to adopt (exercising the `adopt_lock` slow-path serialization).
    let shared_buf = crate::sys::HostAlloc::new(64 * 1024).expect("host alloc");
    let shared_base = shared_buf.ptr() as u64;

    let dev_addr = o.dev as usize;
    let barrier = Arc::new(Barrier::new(THREADS + 1));

    let mut handles = Vec::with_capacity(THREADS + 1);
    for tid in 0..THREADS {
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let dev = dev_addr as *mut c_void;
            let create_srv: FnCreatePlacedRawSrvX = unsafe { vfn(dev, 70) };
            let copy_simple: FnCopyDescriptorsSimple = unsafe { vfn(dev, 24) };
            let rdesc = ResourceDesc {
                dimension: RESOURCE_DIMENSION_BUFFER,
                width: 4096,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                ..Default::default()
            };
            bar.wait();
            for i in 0..SLOTS_PER_THREAD {
                let slot_idx = tid * SLOTS_PER_THREAD + i;
                // Keep all addresses inside the first 4 KiB page of `shared_buf` so every worker
                // thread races to adopt the exact same run through `guest_va_checked`.
                let loc = shared_base + ((slot_idx as u64) % 64) * 64;
                let srv_desc = make_buffer_srv_desc(loc, (i as u32) + 1, 16, 0);
                let src_slot = src_base + (slot_idx as u64) * 32;
                let dst_slot = dst_base + (slot_idx as u64) * 32;
                unsafe {
                    create_srv(dev, &rdesc, srv_desc.as_ptr() as *const c_void, src_slot);
                    copy_simple(dev, 1, dst_slot, src_slot, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                }
            }
        }));
    }

    // Extra thread concurrently creating and releasing temporary descriptor heaps so the
    // `descriptor_ranges` RwLock write path runs concurrently with all reader threads.
    {
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let dev = dev_addr as *mut c_void;
            bar.wait();
            for _ in 0..32 {
                let (tmp_heap, _) = create_cbv_srv_uav_heap(dev, 4);
                unsafe { release(tmp_heap) };
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    // Every copied descriptor must match its source slot byte-for-byte with valid guest VA & tag.
    for slot_idx in 0..(THREADS * SLOTS_PER_THREAD) {
        let src_slot = src_base + (slot_idx as u64) * 32;
        let dst_slot = dst_base + (slot_idx as u64) * 32;
        let src_bytes = unsafe { std::slice::from_raw_parts(src_slot as *const u8, 32) };
        let dst_bytes = unsafe { std::slice::from_raw_parts(dst_slot as *const u8, 32) };
        assert_eq!(dst_bytes, src_bytes, "mismatch at slot {slot_idx}");
        let extra = u64::from_le_bytes(dst_bytes[16..24].try_into().unwrap());
        let tag = u64::from_le_bytes(dst_bytes[24..32].try_into().unwrap());
        assert_eq!(extra, shared_base + ((slot_idx as u64) % 64) * 64);
        assert_eq!(tag, crate::device::DESC_TAG_SRV as u64);
    }

    // Concurrent adoption of the shared page must adopt it at most once.
    assert_eq!(
        rt.gpu.adopted.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "shared page must be adopted exactly once under concurrency"
    );
    let counts = rt.telemetry.snapshot().call_counts;
    assert_eq!(counts.get("ID3D12Device::DescriptorWrite(foreign-handle)").copied().unwrap_or(0), 0);
    assert_eq!(counts.get("ID3D12Device::CopyDescriptors(foreign-handle)").copied().unwrap_or(0), 0);

    unsafe {
        release(dst_heap);
        release(src_heap);
    }
}
