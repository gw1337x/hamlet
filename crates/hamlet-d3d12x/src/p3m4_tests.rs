//! m6 p3m4: raw-block GPU copies from UAV textures into block-compressed sampled textures
//! (and BC -> BC copies of GPU-filled ones): frontend ownership tracking, per-mip UAV images
//! and a live RX 7800 XT copy / readback with VVL + Sync Validation.

use super::*;
use crate::cmd::{D3D12Box, PlacedSubresourceFootprint, SubresourceFootprint, TextureCopyLocation};
use crate::proxy::ProxyState;
use crate::com::*;
use crate::present_tests::intro::{committed, heap, tex2d};
use crate::present_tests::{Objects, release, vfn};
use hamlet_vk::{BcImageDesc, RecordedCmd, mip_key};
use std::ffi::c_void;

fn loc(res: *mut c_void, sub: u32) -> TextureCopyLocation {
    let fp = PlacedSubresourceFootprint { offset: sub as u64, footprint: SubresourceFootprint { format: 0, width: 0, height: 0, depth: 1, row_pitch: 0 } };
    TextureCopyLocation { resource: res, copy_type: 0, _pad: 0, placed: fp }
}

fn mipped(w: u32, h: u32, format: u32, flags: u32, mips: u16) -> ResourceDesc {
    ResourceDesc { mip_levels: mips, ..tex2d(w, h, format, flags) }
}

fn copy(list: *mut c_void, dst: &TextureCopyLocation, dxy: [u32; 2], src: &TextureCopyLocation, b: Option<D3D12Box>) {
    let bp = b.as_ref().map_or(std::ptr::null(), |x| x as *const D3D12Box);
    crate::cmd::copy_texture_region_impl(list, dst, dxy[0], dxy[1], 0, src, bp, 0);
}

fn last_cmds(rt: &D3D12XRuntime, list: *mut c_void) -> Vec<RecordedCmd> {
    let _ = rt;
    let ProxyState::CommandList(ref cls) = unsafe { crate::proxy::obj(list) }.state else { panic!("command list") };
    cls.recorded()
}

unsafe fn create_srv(dev: *mut c_void, res: *mut c_void, dest: u64) -> u32 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64)>(dev, 18)(dev, res, std::ptr::null(), dest) };
    unsafe { *(dest as *const u64) as u32 }
}

/// UAV -> BC copies promote the destination, honour SRVs created before and after the first
/// copy, address mip images of the UAV, copy BC -> BC from a GPU-filled texture, and retire the
/// image and slots when the destination is destroyed.
#[test]
fn uav_to_bc_copy_promotes_destination_and_binds_slots() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let dev = o.dev;
        let (srv_heap, srv_base) = heap(dev, 0, 8, 1);
        let uav = committed(dev, &mipped(64, 64, 3, RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 7));
        let bc_a = committed(dev, &mipped(256, 256, 99, 0, 9));
        let bc_b = committed(dev, &mipped(256, 256, 78, 0, 9));
        let bc_c = committed(dev, &mipped(256, 256, 99, 0, 9));

        // SRV before the first copy: a CPU-fed sampled texture until the GPU writes it.
        let slot_a = create_srv(dev, bc_a, srv_base);
        assert_ne!(slot_a, 0);
        assert!(!rt.gpu.with_sampled(|s| s.by_key[&(bc_a as u64)].gpu_owned));

        copy(o.list, &loc(bc_a, 0), [0, 0], &loc(uav, 0), None);
        let cmds = last_cmds(&rt, o.list);
        let [RecordedCmd::CopyImageToBc { src, dst, extent, dst_mip, dst_layer, .. }] = cmds.as_slice() else { panic!("{cmds:?}") };
        assert_eq!((src.key, src.width, src.dxgi_format), (uav as u64, 64, 3));
        assert_eq!((dst.width, dst.height, dst.mips, dst.layers, dst.dxgi_format), (256, 256, 9, 1, 99));
        assert_eq!((*extent, *dst_mip, *dst_layer), ([64, 64], 0, 0));
        assert!(rt.gpu.with_sampled(|s| s.by_key[&(bc_a as u64)].gpu_owned), "SRV created before the copy is claimed");
        let pending = rt.gpu.take_pending_bc();
        assert_eq!(pending, vec![(*dst, slot_a)]);

        // Mip 3: the UAV's own mip image (8x8 blocks) into BC mip 3 (32x32 texels).
        copy(o.list, &loc(bc_a, 3), [0, 0], &loc(uav, 3), None);
        let cmds = last_cmds(&rt, o.list);
        let Some(RecordedCmd::CopyImageToBc { src, dst: d2, extent, dst_mip, .. }) = cmds.last() else { panic!("{cmds:?}") };
        assert_eq!((src.key, src.width, src.height), (mip_key(uav as u64, 3), 8, 8));
        assert_eq!((*extent, *dst_mip, d2.key), ([8, 8], 3, dst.key), "same image, new mip");
        assert!(rt.gpu.take_pending_bc().is_empty(), "the slot is bound once");

        // SRV after the first copy binds the image at its new slot.
        copy(o.list, &loc(bc_b, 0), [0, 0], &loc(uav, 0), None);
        let slot_b = create_srv(dev, bc_b, srv_base + 32);
        assert_ne!(slot_b, slot_a);
        let pending = rt.gpu.take_pending_bc();
        assert!(pending.iter().any(|(d, s)| *s == slot_b && d.dxgi_format == 78), "{pending:?}");
        assert!(rt.gpu.with_sampled(|s| s.by_key[&(bc_b as u64)].gpu_owned));

        // BC -> BC from a GPU-filled texture, mip 1 -> mip 0 of another (mip streaming).
        copy(o.list, &loc(bc_c, 0), [0, 0], &loc(bc_a, 1), None);
        let cmds = last_cmds(&rt, o.list);
        let Some(RecordedCmd::CopyBcImage { src, dst: dc, src_mip, dst_mip, .. }) = cmds.last() else { panic!("{cmds:?}") };
        assert_eq!((src.key, *src_mip, *dst_mip), (rt.gpu.bc_desc_of(bc_a as u64).unwrap().key, 1, 0));
        assert_eq!(dc.key, rt.gpu.bc_desc_of(bc_c as u64).unwrap().key);

        // A format that does not match the block size is refused, not recorded.
        let before = last_cmds(&rt, o.list).len();
        let uav32 = committed(dev, &mipped(64, 64, 42, RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 1));
        copy(o.list, &loc(bc_c, 0), [0, 0], &loc(uav32, 0), None);
        assert_eq!(last_cmds(&rt, o.list).len(), before);
        // An unaligned destination offset is refused.
        copy(o.list, &loc(bc_c, 0), [2, 0], &loc(uav, 0), None);
        assert_eq!(last_cmds(&rt, o.list).len(), before);

        // Destroying the destination resets its slot and retires its image after the frames in flight.
        let img = rt.gpu.bc_desc_of(bc_a as u64).unwrap().key;
        release(bc_a);
        assert!(rt.gpu.bc_desc_of(bc_a as u64).is_none());
        assert_eq!(rt.gpu.take_gone_bc().iter().filter(|(_, s)| *s == slot_a).count(), 1);
        assert!(rt.gpu.take_due_retired_bc(crate::vk_bridge::present_count()).is_empty());
        assert!(rt.gpu.take_due_retired_bc(crate::vk_bridge::present_count() + 10).contains(&img));
        // A new texture at a reused pointer is not claimed until it is copied into.
        let again = committed(dev, &mipped(256, 256, 99, 0, 9));
        assert!(rt.gpu.bc_desc_of(again as u64).is_none());

        for r in [uav, uav32, bc_b, bc_c, again, srv_heap] {
            release(r);
        }
        o.release_all();
    }
}

/// A UAV of mip slice `m` writes mip `m`'s own image (before, every slice wrote mip 0).
#[test]
fn uav_mip_slices_get_their_own_images() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let dev = o.dev;
        let (uav_heap, uav_base) = heap(dev, 0, 8, 1);
        let uav = committed(dev, &mipped(64, 64, 3, RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 7));
        let create_uav = vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const c_void, u64)>(dev, 19);
        let mut desc = [0u8; 40];
        desc[0..4].copy_from_slice(&3u32.to_le_bytes());
        desc[4..8].copy_from_slice(&4u32.to_le_bytes()); // TEXTURE2D
        let mut slots = Vec::new();
        for mip in [0u32, 2, 5] {
            desc[8..12].copy_from_slice(&mip.to_le_bytes());
            create_uav(dev, uav, std::ptr::null_mut(), desc.as_ptr().cast(), uav_base + 32 * mip as u64);
            slots.push(*((uav_base + 32 * mip as u64) as *const u64) as u32);
        }
        assert!(slots.iter().all(|&s| s != 0) && slots[0] != slots[1] && slots[1] != slots[2], "{slots:?}");
        let pending = rt.gpu.take_pending_storage();
        let find = |key: u64| pending.iter().find(|(d, _)| d.key == key).copied();
        let (m0, _) = find(uav as u64).expect("mip 0 image");
        let (m2, s2) = find(mip_key(uav as u64, 2)).expect("mip 2 image");
        let (m5, _) = find(mip_key(uav as u64, 5)).expect("mip 5 image");
        assert_eq!((m0.width, m2.width, m2.height, m5.width), (64, 16, 16, 2));
        assert_eq!(s2, slots[1]);
        release(uav);
        release(uav_heap);
        o.release_all();
    }
}

#[cfg(windows)]
#[test]
fn vulkan_live_uav_to_bc_raw_block_copies() {
    use crate::present_tests::win32::*;
    use hamlet_vk::{RenderTargetDesc, RecordedFrame, VkConfig, VkContext, VkPresenter};
    use std::ptr::null_mut;

    let class = wide("HamletBcTest");
    let title = wide("Hamlet BC test");
    let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
    let wc = WndClassExW {
        cb_size: size_of::<WndClassExW>() as u32,
        style: 0,
        wnd_proc,
        cls_extra: 0,
        wnd_extra: 0,
        instance: hinst,
        icon: null_mut(),
        cursor: null_mut(),
        background: null_mut(),
        menu_name: std::ptr::null(),
        class_name: class.as_ptr(),
        icon_sm: null_mut(),
    };
    assert_ne!(unsafe { RegisterClassExW(&wc) }, 0, "RegisterClassExW");
    let hwnd = unsafe {
        CreateWindowExW(0, class.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, 320, 200, null_mut(), null_mut(), hinst, null_mut())
    };
    assert!(!hwnd.is_null(), "CreateWindowExW");
    pump();

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-BcCopy".into(), enable_presentation: true, ..Default::default() }).expect("Vulkan context");
    let validation = std::sync::Arc::clone(&vk.validation);
    let mut presenter = VkPresenter::new(&vk, hinst, hwnd).expect("presenter");

    // A UAV texture of raw blocks (one texel = one block): mip `m` is its own image.
    let src = |base: u64, mip: u32, dxgi: u32, size: u32| RenderTargetDesc {
        key: mip_key(base, mip),
        width: (size >> mip).max(1),
        height: (size >> mip).max(1),
        dxgi_format: dxgi,
        srv_index: 0,
        array_size: 1,
        ..Default::default()
    };
    let bits = |v: u32| [0xA000_0000 | v, 0xB000_0000 | v, 0xC000_0000 | v, 0xD000_0000 | v];
    let bc3 = BcImageDesc { key: 1, width: 256, height: 256, mips: 9, layers: 1, dxgi_format: 78 };
    let bc7 = BcImageDesc { key: 2, width: 256, height: 256, mips: 9, layers: 1, dxgi_format: 99 };
    let bc1 = BcImageDesc { key: 3, width: 256, height: 256, mips: 9, layers: 1, dxgi_format: 71 };
    let bc3b = BcImageDesc { key: 4, width: 128, height: 128, mips: 8, layers: 1, dxgi_format: 78 };
    let arr = BcImageDesc { key: 5, width: 64, height: 64, mips: 7, layers: 3, dxgi_format: 98 };
    let mut cmds = Vec::new();
    // BC3: every mip from its own UAV mip image, then the 2x2 and 1x1 tails from the 1x1 mip.
    for mip in 0..7u32 {
        let s = src(0x7400, mip, 3, 64);
        cmds.push(RecordedCmd::ClearTarget { target: s, rgba_bits: bits(mip), rects: Vec::new() });
        cmds.push(RecordedCmd::CopyImageToBc { src: s, dst: bc3, src_offset: [0, 0], dst_offset: [0, 0], extent: [s.width, s.height], src_layer: 0, dst_mip: mip, dst_layer: 0 });
    }
    let tail = src(0x7400, 6, 3, 64);
    for mip in [7u32, 8] {
        cmds.push(RecordedCmd::CopyImageToBc { src: tail, dst: bc3, src_offset: [0, 0], dst_offset: [0, 0], extent: [1, 1], src_layer: 0, dst_mip: mip, dst_layer: 0 });
    }
    // BC7 from the same UAV image (mip 0, shared source), BC1 from an R32G32_UINT one.
    let s0 = src(0x7400, 0, 3, 64);
    cmds.push(RecordedCmd::CopyImageToBc { src: s0, dst: bc7, src_offset: [0, 0], dst_offset: [0, 0], extent: [64, 64], src_layer: 0, dst_mip: 0, dst_layer: 0 });
    let s1 = src(0x7500, 0, 17, 64);
    cmds.push(RecordedCmd::ClearTarget { target: s1, rgba_bits: [0x0000_F800, 0x1234_5678, 0, 0], rects: Vec::new() });
    cmds.push(RecordedCmd::CopyImageToBc { src: s1, dst: bc1, src_offset: [0, 0], dst_offset: [0, 0], extent: [64, 64], src_layer: 0, dst_mip: 0, dst_layer: 0 });
    // A partial copy: 2x2 blocks of mip 1 (value 1) land at block (2, 2) of BC7 mip 0 (value 0).
    let s1m = src(0x7400, 1, 3, 64);
    cmds.push(RecordedCmd::CopyImageToBc { src: s1m, dst: bc7, src_offset: [0, 0], dst_offset: [8, 8], extent: [2, 2], src_layer: 0, dst_mip: 0, dst_layer: 0 });
    // BC -> BC (mip 1 of the BC3 image into mip 0 of a 128x128 one) and an array layer.
    cmds.push(RecordedCmd::CopyBcImage { src: bc3, dst: bc3b, src_mip: 1, dst_mip: 0, src_layer: 0, dst_layer: 0 });
    cmds.push(RecordedCmd::CopyImageToBc { src: s0, dst: arr, src_offset: [0, 0], dst_offset: [0, 0], extent: [64, 64], src_layer: 0, dst_mip: 0, dst_layer: 2 });

    for i in 0..3 {
        presenter.present_frame(&vk, &RecordedFrame { index: i, cmds: if i == 0 { cmds.clone() } else { Vec::new() } }).expect("present_frame");
        pump();
    }
    let stats = presenter.stats();
    eprintln!("presenter stats: {stats:?}");
    assert_eq!(stats.bc_copy_skipped, 0, "{stats:?}");
    assert_eq!(stats.bc_copies, 7 + 2 + 1 + 1 + 1 + 1, "{stats:?}");
    assert_eq!(stats.bc_to_bc_copies, 1, "{stats:?}");
    assert_eq!(presenter.bc_image_count(), 5);

    // The slot bindings (2D + 2D-array descriptors of the BC views) validate cleanly.
    presenter.register_bc_image(&vk, &bc3, hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE + 5).expect("bind BC image at a slot");
    presenter.register_bc_image(&vk, &arr, hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE + 6).expect("bind BC array image at a slot");

    let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let uniform = |b: &[u8], want: [u32; 4]| words(b).chunks_exact(4).all(|c| c == want);
    for mip in 0..9u32 {
        let (bw, bh, raw) = presenter.read_back_bc(&vk, 1, mip, 0).expect("BC3 readback");
        let blocks = (256u32 >> mip).max(1).div_ceil(4);
        assert_eq!((bw, bh, raw.len() as u32), (blocks, blocks, blocks * blocks * 16), "mip {mip} geometry");
        // Mips 7 and 8 are the 1x1 UAV mip (value 6).
        assert!(uniform(&raw, bits(mip.min(6))), "BC3 mip {mip} holds the raw blocks of UAV mip {}", mip.min(6));
    }
    // BC7: value 0 everywhere except the 2x2 patch (blocks 2..4) of value 1.
    let (bw, _, raw) = presenter.read_back_bc(&vk, 2, 0, 0).expect("BC7 readback");
    let w = words(&raw);
    for y in 0..64usize {
        for x in 0..bw as usize {
            let want = if (2..4).contains(&x) && (2..4).contains(&y) { bits(1) } else { bits(0) };
            assert_eq!(&w[(y * bw as usize + x) * 4..][..4], &want, "BC7 block ({x}, {y})");
        }
    }
    let (_, _, raw) = presenter.read_back_bc(&vk, 3, 0, 0).expect("BC1 readback");
    assert!(words(&raw).chunks_exact(2).all(|c| c == [0x0000_F800, 0x1234_5678]), "8-byte BC1 blocks");
    let (_, _, raw) = presenter.read_back_bc(&vk, 4, 0, 0).expect("BC3 -> BC3 readback");
    assert!(uniform(&raw, bits(1)), "BC -> BC copy of mip 1");
    let (_, _, raw) = presenter.read_back_bc(&vk, 5, 0, 2).expect("array layer readback");
    assert!(uniform(&raw, bits(0)), "layer 2 holds the copy");

    assert!(presenter.retire_bc_image(1));
    assert_eq!(presenter.bc_image_count(), 4);
    drop(presenter);
    drop(vk);
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}
