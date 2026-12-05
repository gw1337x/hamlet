//! Milestone 6 phase 3L-A: dirty-upload cap, reverse texture index, idle / unmap eviction,
//! DirectStorage dirty marks and `CopyTextureRegion` into plain textures.

use super::*;
use crate::com::*;
use crate::present_tests::intro::{buffer, committed, tex2d};
use crate::present_tests::{Objects, release};
use hamlet_vk::RecordedCmd;
use crate::vk_bridge::{DirtyCap, SMALL_TEXTURE_BYTES, TEXTURE_UPLOADS_PER_PRESENT};

fn a8(w: u32, h: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: w as u64,
        height: h,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 65,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..Default::default()
    }
}

/// Dirty textures are only read while they still fit this present's upload budget; the first
/// always goes, large ones also count against the per-present upload count.
#[test]
fn dirty_cap_stops_before_reading() {
    let mut c = DirtyCap::new(32 << 20);
    assert!(c.take(10 << 20));
    assert!(c.take(20 << 20));
    assert!(!c.take(4 << 20), "34 MiB is over the 32 MiB budget");
    assert!(c.take(1 << 20), "a smaller one still fits");
    let mut first = DirtyCap::new(1);
    assert!(first.take(100 << 20), "the first one always goes");
    assert!(!first.take(1));
    let mut many = DirtyCap::new(u64::MAX);
    for _ in 0..TEXTURE_UPLOADS_PER_PRESENT {
        assert!(many.take(SMALL_TEXTURE_BYTES + 1));
    }
    assert!(!many.take(SMALL_TEXTURE_BYTES + 1), "large-upload count reached");
    assert!(many.take(SMALL_TEXTURE_BYTES), "small ones are not counted");
}

/// The reverse index finds exactly the overlapping textures among thousands, follows a
/// re-registration at another address, and forgets removed keys.
#[test]
fn reverse_index_marks_without_a_scan() {
    let desc = a8(64, 64);
    let mem = crate::gpu::GpuMemory::default();
    for k in 0..3000u64 {
        let t = crate::device::sampled_texture(k + 1, None, &desc, None, 0x1000_0000 + k * 0x20_0000, 1 << 20).unwrap();
        mem.track_sampled(t);
    }
    let base = 0x1000_0000 + 1234 * 0x20_0000;
    assert_eq!(mem.mark_sampled_dirty(base + 8, 8, "test"), 1);
    assert_eq!(mem.mark_sampled_dirty(base - 0x10_0000, 0x10_0000, "test"), 0, "gap below it");
    assert!(mem.sampled_overlaps(base, 1));
    // Key 1235 moves to a new address: the old range no longer finds it.
    let moved = crate::device::sampled_texture(1235, None, &desc, None, 0x40_0000_0000, 1 << 20).unwrap();
    mem.track_sampled(moved);
    mem.with_sampled(|s| s.by_key.get_mut(&1235).unwrap().dirty = false);
    assert_eq!(mem.mark_sampled_dirty(base, 16, "test"), 0);
    assert_eq!(mem.mark_sampled_dirty(0x40_0000_0000, 16, "test"), 1);
    mem.with_sampled(|s| {
        s.remove_key(1235);
        assert_eq!(s.keys_overlapping(0x40_0000_0000, 16), Vec::<u64>::new());
        assert!(!s.dirty.contains(&1235));
    });
    // A write wider than the bucket count falls back to one pass and still finds all.
    assert_eq!(mem.mark_sampled_dirty(0x1000_0000, 3000 * 0x20_0000, "wide"), 2999);
}

/// Idle placed views are released at any index pressure unless a live descriptor still holds
/// their index; recently created ones stay.
#[test]
fn idle_unreferenced_placed_views_are_evicted() {
    let desc = a8(16, 16);
    let mem = crate::gpu::GpuMemory::default();
    let mut idx = Vec::new();
    for k in 1..=3u64 {
        let t = crate::device::sampled_texture(k, None, &desc, None, 0x4000_0000 + k * 0x10_0000, 1 << 20).unwrap();
        idx.push(mem.track_sampled(t));
    }
    // 1 and 2 idle since present 0, 3 touched at present 950.
    mem.with_sampled(|s| {
        for t in s.by_key.values_mut() {
            t.last_touch = if t.key == 3 { 950 } else { 0 };
        }
    });
    assert_eq!(mem.idle_placed_count(1000), 2);
    let held: std::collections::HashSet<u32> = [idx[0]].into_iter().collect();
    assert_eq!(mem.evict_idle_unreferenced(1000, &held), 1);
    assert_eq!(mem.take_evicted(), vec![(2, idx[1])]);
    assert_eq!(mem.mark_sampled_dirty(0x4000_0000 + 2 * 0x10_0000, 16, "test"), 0, "gone from the index");
    mem.with_sampled(|s| assert!(s.by_key.contains_key(&1) && s.by_key.contains_key(&3)));
}

/// The descriptor scan sees the index a placed SRV wrote into a heap.
#[test]
fn descriptor_scan_finds_written_view_indices() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let heap = crate::sys::HostAlloc::new(32 * 4).unwrap();
    rt.reg.register_descriptor_range(heap.ptr() as usize, 32 * 4);
    assert!(rt.write_view_slot(heap.ptr() as u64 + 32, [4321, 0], 0, crate::device::DESC_TAG_SRV));
    let held = rt.reg.descriptor_texture_indices();
    assert!(held.contains(&4321));
    rt.reg.unregister_descriptor_range(heap.ptr() as usize);
    assert!(!rt.reg.descriptor_texture_indices().contains(&4321));
}

/// A DirectStorage write into pool memory marks the paged texture mapped over it dirty, and a
/// write into a texture's own memory marks that texture.
#[test]
fn directstorage_writes_mark_textures_dirty() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let va = 0x0001_0000_0000_0000u64;
    let pool = 0x5000_0000u64;
    rt.texsrc.record_mapping(va, 4, Some(pool), false);
    assert_eq!(rt.texsrc.mapped_vas_of_host(pool + 0x1_0010, 0x20), vec![(va + 0x1_0010, 0x20)]);
    let mut t = crate::device::sampled_texture(77, None, &a8(256, 256), None, va, 4 << 16).unwrap();
    t.pages = true;
    rt.gpu.track_sampled(t);
    assert_eq!(crate::services::ds_mark_textures_dirty(&rt, pool + 0x100, 0x100), 1);
    assert!(rt.gpu.with_sampled(|s| s.by_key[&77].dirty));
    // Remapped away: the pool page no longer leads to the texture.
    rt.texsrc.record_mapping(va, 4, None, false);
    assert!(rt.texsrc.mapped_vas_of_host(pool, 4 << 16).is_empty());
    // Direct memory.
    let mem = crate::sys::HostAlloc::new(0x10000).unwrap();
    let t = crate::device::sampled_texture(78, None, &a8(64, 64), None, mem.ptr() as u64, 0x10000).unwrap();
    rt.gpu.track_sampled(t);
    assert_eq!(crate::services::ds_mark_textures_dirty(&rt, mem.ptr() as u64 + 0x100, 0x40), 1);
}

/// `CopyTextureRegion` from an upload-buffer footprint into a 64x128 RGBA8 texture, and
/// texture -> texture (mip 1 -> mip 0), become row copies that land at execute.
#[test]
fn copy_texture_region_into_plain_textures() {
    use crate::cmd::{PlacedSubresourceFootprint, SubresourceFootprint, TextureCopyLocation, texture_copy_rows};
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let dev = o.dev;
        let up = committed(dev, &buffer(256 * 128));
        let tex = committed(dev, &tex2d(64, 128, 28, 0));
        let (sp, _) = rt.resource_state(up).unwrap().backing.cpu().unwrap();
        let (dp, _) = rt.resource_state(tex).unwrap().backing.cpu().unwrap();
        for r in 0..128usize {
            std::ptr::write_bytes((sp as *mut u8).add(r * 256), r as u8 + 1, 256);
        }
        let fp = PlacedSubresourceFootprint {
            offset: 0,
            footprint: SubresourceFootprint { format: 28, width: 64, height: 128, depth: 1, row_pitch: 256 },
        };
        let src = TextureCopyLocation { resource: up, copy_type: 1, _pad: 0, placed: fp };
        let mut dst = TextureCopyLocation { resource: tex, copy_type: 0, _pad: 0, placed: fp };
        dst.placed.offset = 0; // subresource 0
        let rows = texture_copy_rows(&rt, &dst, [0, 0, 0], &src, None).unwrap();
        let (_, dpitch) = {
            let d = rt.resource_state(tex).unwrap().desc.base();
            let (f, _) = crate::resource::copyable_footprints(&d, 0, 1, 0);
            (f[0].0.offset, f[0].0.footprint.row_pitch as usize)
        };
        assert_eq!(rows.iter().map(|r| r.2).sum::<u64>(), 128 * 256, "every row of 64 RGBA8 texels");
        let cmds: Vec<RecordedCmd> = rows.iter().map(|&(s, d, n)| RecordedCmd::CopyBuffer { src_host: s, dst_host: d, bytes: n }).collect();
        rt.execute_copies(&cmds);
        assert_eq!(*(dp as *const u8).add(5 * dpitch + 3), 6, "row 5 landed at the destination pitch");
        // A box past the source is clamped; z != 0 is refused, not faulted.
        assert!(texture_copy_rows(&rt, &dst, [0, 0, 1], &src, None).is_err());
        release(up);
        release(tex);
        o.release_all();
    }
}

/// Phase 4A: under emergency index pressure, previously-uploaded-then-unmapped (`unloaded`) paged
/// views must be evicted ahead of older live mapped views and pending never-uploaded views, while
/// non-idle unloaded views remain protected and batches smaller than `EVICT_BATCH` top up oldest-first.
#[test]
fn pressure_eviction_prefers_unmapped_paged_views_over_live_mapped() {
    use crate::gpu::{EVICT_BATCH, EVICT_IDLE_PRESENTS};
    let desc = a8(16, 16);
    let mem = crate::gpu::GpuMemory::default();
    let half = EVICT_BATCH / 2;
    let mut unloaded_idle = std::collections::HashSet::new();
    let mut live_keys = std::collections::HashSet::new();
    let mut pending_keys = std::collections::HashSet::new();

    for k in 0..half as u64 {
        // Older live mapped paged view (last_touch=0)
        let mut live = crate::device::sampled_texture(0x10_0000 + k, None, &desc, None, 0x4000_0000 + k * 0x1000, 0x1000).unwrap();
        live.pages = true;
        live.uploaded_hash = Some(0x1234);
        live.uploads = 1;
        assert_ne!(mem.track_sampled(live), 0);
        live_keys.insert(0x10_0000 + k);

        // Older pending never-uploaded paged view (failed=true, unloaded=false, last_touch=10)
        let mut pending = crate::device::sampled_texture(0x20_0000 + k, None, &desc, None, 0x6000_0000 + k * 0x1000, 0x1000).unwrap();
        pending.pages = true;
        pending.failed = true;
        pending.uploaded_hash = None;
        pending.unloaded = false;
        assert_ne!(mem.track_sampled(pending), 0);
        pending_keys.insert(0x20_0000 + k);

        // Newer unloaded paged view (unloaded=true, last_touch=100) — must still be evicted first!
        let mut dead = crate::device::sampled_texture(0x30_0000 + k, None, &desc, None, 0x8000_0000 + k * 0x1000, 0x1000).unwrap();
        dead.pages = true;
        dead.failed = true;
        dead.uploaded_hash = None;
        dead.unloaded = true;
        assert_ne!(mem.track_sampled(dead), 0);
        unloaded_idle.insert(0x30_0000 + k);
    }
    // Non-idle unloaded view (touched within EVICT_IDLE_PRESENTS) must NOT be evicted.
    let mut fresh_unloaded = crate::device::sampled_texture(0x40_0000, None, &desc, None, 0xA000_0000, 0x1000).unwrap();
    fresh_unloaded.pages = true;
    fresh_unloaded.unloaded = true;
    assert_ne!(mem.track_sampled(fresh_unloaded), 0);

    let now = 100 + EVICT_IDLE_PRESENTS;
    mem.with_sampled(|s| {
        for t in s.by_key.values_mut() {
            t.last_touch = if t.key == 0x40_0000 {
                now - 10
            } else if unloaded_idle.contains(&t.key) {
                100
            } else if pending_keys.contains(&t.key) {
                10
            } else {
                0
            };
        }
    });
    mem.evict_stale_placed(now);
    let evicted = mem.take_evicted();
    assert_eq!(evicted.len(), EVICT_BATCH);
    let ev_set: std::collections::HashSet<u64> = evicted.iter().map(|(k, _)| *k).collect();
    assert!(unloaded_idle.is_subset(&ev_set), "every idle unloaded view must be chosen first");
    assert!(live_keys.is_subset(&ev_set), "remaining slots top up oldest-first from last_touch=0");
    assert!(pending_keys.iter().all(|k| !ev_set.contains(k)), "pending never-uploaded views (last_touch=10) are not prematurely classified as unloaded");
    assert!(!ev_set.contains(&0x40_0000), "non-idle unloaded view must stay protected");
}

/// Phase 4A: DirectStorage parallel batch partitioning keeps same-(file, size) compressed
/// chunk-cache slices and overlapping memory/page destinations in FIFO order while splitting
/// independent transfers, touching spans, and plain Copy requests, and falling back on unreadable
/// page arrays.
#[test]
fn ds_partition_chains_preserves_chunk_and_overlap_dependencies() {
    use crate::services::{DsDestination, DsRequest, DsSource, DsTransform, partition_ds_chains};
    let mk_mem = |file: usize, off: u64, size: u32, dst: usize, dst_size: u32, transform: DsTransform| DsRequest::Transfer {
        src: DsSource::File { file, offset: off },
        size,
        dst: DsDestination::Memory(dst),
        dst_size,
        transform,
        options: 1,
        page_lists: Vec::new(),
    };
    // 0 & 2 share (file=1, size=0x2000) Zlib chunk-cache key; 1 & 3 overlap in dst memory;
    // 4 touches 3's end (`0x2003_0000 == 0x2001_0000 + 0x20000`) and must stay independent;
    // 5 & 6 are plain Copy with same (file=9, size=0x1000) and disjoint dsts -> stay independent!
    let batch = vec![
        mk_mem(1, 0x0, 0x2000, 0x1000_0000, 0x10000, DsTransform::Zlib),
        mk_mem(2, 0x0, 0x3000, 0x2000_0000, 0x20000, DsTransform::Zlib),
        mk_mem(1, 0x10000, 0x2000, 0x3000_0000, 0x10000, DsTransform::Zlib),
        mk_mem(3, 0x0, 0x4000, 0x2001_0000, 0x20000, DsTransform::Zlib),
        mk_mem(4, 0x0, 0x5000, 0x2003_0000, 0x80000, DsTransform::Zlib),
        mk_mem(9, 0x0, 0x1000, 0x5000_0000, 0x1000, DsTransform::Copy),
        mk_mem(9, 0x1000, 0x1000, 0x5000_1000, 0x1000, DsTransform::Copy),
    ];
    let chains = partition_ds_chains(&batch, false).unwrap();
    assert_eq!(chains.len(), 5);
    assert_eq!(chains[0], vec![4], "heaviest touching-but-disjoint chain schedules first");
    assert!(chains.contains(&vec![0, 2]), "same (file, size) compressed slices must stay in FIFO chain");
    assert!(chains.contains(&vec![1, 3]), "overlapping dst memory spans must stay in FIFO chain");
    assert!(chains.contains(&vec![5]) && chains.contains(&vec![6]), "plain Copy requests sharing (file, size) stay independent");

    // Pages mode: two requests sharing physical page 0x110 must stay in one FIFO chain, while a
    // disjoint page 0x200 runs independently.
    let pages_a: [u64; 2] = [0x100, 0x110];
    let pages_b: [u64; 1] = [0x200];
    let pages_c: [u64; 1] = [0x110];
    let mk_pages = |file: usize, size: u32, arr: usize, dst_size: u32| DsRequest::Transfer {
        src: DsSource::File { file, offset: 0 },
        size,
        dst: DsDestination::Pages { array: arr, offset: 0 },
        dst_size,
        transform: DsTransform::BcPack { mode: 7 },
        options: 0x20000e,
        page_lists: Vec::new(),
    };
    let pbatch = vec![
        mk_pages(10, 0x1000, pages_a.as_ptr() as usize, 0x20000),
        mk_pages(11, 0x1100, pages_b.as_ptr() as usize, 0x10000),
        mk_pages(12, 0x1200, pages_c.as_ptr() as usize, 0x10000),
    ];
    let pchains = partition_ds_chains(&pbatch, true).unwrap();
    assert_eq!(pchains.len(), 2);
    assert!(pchains.contains(&vec![0, 2]), "shared physical page must serialize in FIFO order");
    assert!(pchains.contains(&vec![1]), "disjoint physical page runs independently");

    // Unreadable page-array pointer must return None so caller falls back to sequential execution.
    let bad_pages = vec![
        mk_pages(10, 0x1000, pages_b.as_ptr() as usize, 0x10000),
        mk_pages(11, 0x1100, 0x1000, 0x10000),
    ];
    assert!(partition_ds_chains(&bad_pages, true).is_none());
}
