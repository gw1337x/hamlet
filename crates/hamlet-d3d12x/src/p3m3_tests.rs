//! m6 p3m3: 2D/3D UAV target registration, format-reinterpreted SAMPLED alias views,
//! and raw bit-pattern integer RTV clears (`0xFFFFFFFF` sentinel preservation).

use crate::com::*;
use crate::proxy::{self, ProxyState};
use crate::D3D12XRuntime;
use hamlet_vk::RecordedCmd;
use std::ffi::c_void;

fn make_placed_srv_desc(format: u32, dim: u32, location: u64) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[0..4].copy_from_slice(&format.to_le_bytes());
    b[4..8].copy_from_slice(&dim.to_le_bytes());
    b[8..12].copy_from_slice(&0x1688u32.to_le_bytes());
    b[16..20].copy_from_slice(&0u32.to_le_bytes());
    b[20..24].copy_from_slice(&1u32.to_le_bytes());
    b[40..48].copy_from_slice(&location.to_le_bytes());
    b
}

#[test]
fn uav_2d_and_3d_placed_raw_srvs_allocate_format_aliases_and_avoid_collisions() {
    let rt = D3D12XRuntime::new(false, None).expect("runtime");
    let dev = rt.create_device_com();
    let heap = rt
        .create_heap_proxy(
            dev,
            HeapDesc {
                size_in_bytes: 4 * 1024 * 1024,
                properties: HeapProperties { heap_type: 1, ..Default::default() },
                alignment: 65536,
                flags: 0,
            },
        )
        .expect("heap");

    // Place BOTH a 2D 1280x720 R32_UINT UAV and a 3D 80x45x64 R32_UINT UAV at the SAME heap VA
    // to verify shape-matched target_bases resolution (transient frame-graph aliasing).
    let desc_2d = ResourceDesc1 {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 1280,
        height: 720,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 42, // R32_UINT
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let desc_3d = ResourceDesc1 {
        dimension: RESOURCE_DIMENSION_TEXTURE3D,
        width: 80,
        height: 45,
        depth_or_array_size: 64,
        mip_levels: 1,
        format: 42, // R32_UINT
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let res_2d = rt
        .create_resource_proxy(dev, desc_2d, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Placed { heap, offset: 0 })
        .expect("2D UAV");
    let res_3d = rt
        .create_resource_proxy(dev, desc_3d, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Placed { heap, offset: 0 })
        .expect("3D UAV");
    let va = rt.resource_state(res_2d).unwrap().gpu_va;
    assert_eq!(va, rt.resource_state(res_3d).unwrap().gpu_va);

    let srv_heap = rt
        .create_descriptor_heap_proxy(dev, DescriptorHeapDesc { heap_type: 0, num_descriptors: 8, flags: 1, node_mask: 0 })
        .expect("srv heap");
    let ProxyState::DescriptorHeap(ref dh) = unsafe { proxy::obj(srv_heap) }.state else { panic!("heap") };
    let base_handle = dh.mem.ptr() as u64;
    let inc = dh.increment as u64;

    // Invoke CreatePlacedRawShaderResourceViewX (device slot 70) for 2D and 3D R9G9B9E5 views.
    let vtbl = unsafe { *(dev as *const *const usize) };
    let create_placed_srv: unsafe extern "system" fn(*mut c_void, *const ResourceDesc, *const c_void, u64) =
        unsafe { std::mem::transmute(*vtbl.add(70)) };

    let raw_2d_desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 1280,
        height: 720,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 67, // R9G9B9E5_SHAREDEXP
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: 0,
        ..Default::default()
    };
    let raw_3d_desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE3D,
        width: 80,
        height: 45,
        depth_or_array_size: 64,
        mip_levels: 1,
        format: 67, // R9G9B9E5_SHAREDEXP
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: 0,
        ..Default::default()
    };
    let srv_2d = make_placed_srv_desc(67, crate::texsrc::SRV_DIM_TEXTURE2D, va);
    let srv_3d = make_placed_srv_desc(67, crate::texsrc::SRV_DIM_TEXTURE3D, va);

    unsafe {
        create_placed_srv(dev, &raw_2d_desc, srv_2d.as_ptr().cast(), base_handle);
        create_placed_srv(dev, &raw_3d_desc, srv_3d.as_ptr().cast(), base_handle + inc);
    }

    let slot_2d = unsafe { *(base_handle as *const u64) } as u32;
    let slot_3d = unsafe { *((base_handle + inc) as *const u64) } as u32;
    assert_ne!(slot_2d, 0, "2D R9G9B9E5 placed raw SRV must resolve to an alias slot");
    assert_ne!(slot_3d, 0, "3D R9G9B9E5 placed raw SRV must resolve to an alias slot");
    assert_ne!(slot_2d, slot_3d, "2D and 3D alias slots must be distinct");

    let pending = rt.gpu.take_pending_aliases();
    assert_eq!(pending.len(), 2);
    assert!(pending.iter().any(|a| {
        a.key == res_2d as u64
            && a.dxgi_format == 67
            && a.srv_index == slot_2d
            && matches!(a.kind, crate::gpu::PendingTargetAliasKind::Target(_))
    }));
    assert!(pending.iter().any(|a| {
        a.key == res_3d as u64
            && a.dxgi_format == 67
            && a.srv_index == slot_3d
            && matches!(a.kind, crate::gpu::PendingTargetAliasKind::Volume(_))
    }));

    // Destroying res_3d retires its alias slot without affecting res_2d's alias.
    unsafe { proxy::com_release(res_3d) };
    assert!(rt.gpu.targets_at(va).contains(&(res_2d as u64)));
    assert!(!rt.gpu.targets_at(va).contains(&(res_3d as u64)));
    let due = rt.gpu.take_due_retired_aliases(crate::vk_bridge::present_count() + 10);
    assert_eq!(due, vec![(slot_3d, false)]);

    unsafe {
        proxy::com_release(res_2d);
        proxy::com_release(srv_heap);
        proxy::com_release(heap);
        proxy::com_release(dev);
    }
}

#[test]
fn clear_rtv_preserves_non_finite_sentinel_bits_on_integer_target() {
    let rt = D3D12XRuntime::new(false, None).expect("runtime");
    let dev = rt.create_device_com();
    let res = rt
        .create_resource_proxy(
            dev,
            ResourceDesc1 {
                dimension: RESOURCE_DIMENSION_TEXTURE2D,
                width: 1280,
                height: 720,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 42, // R32_UINT
                sample_desc: SampleDesc { count: 1, quality: 0 },
                flags: RESOURCE_FLAG_ALLOW_RENDER_TARGET | RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            HeapProperties::default(),
            0,
            0,
            crate::resource::ResourcePlacement::Committed,
        )
        .expect("R32_UINT RT");
    let rtv_heap = rt
        .create_descriptor_heap_proxy(dev, DescriptorHeapDesc { heap_type: 2, num_descriptors: 2, flags: 0, node_mask: 0 })
        .expect("rtv heap");
    let ProxyState::DescriptorHeap(ref dh) = unsafe { proxy::obj(rtv_heap) }.state else { panic!("rtv heap") };
    let rtv_handle = dh.mem.ptr() as u64;

    let dev_vtbl = unsafe { *(dev as *const *const usize) };
    let create_rtv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64) =
        unsafe { std::mem::transmute(*dev_vtbl.add(20)) };
    unsafe { create_rtv(dev, res, std::ptr::null(), rtv_handle) };

    let create_alloc: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult =
        unsafe { std::mem::transmute(*dev_vtbl.add(9)) };
    let create_cl: unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult =
        unsafe { std::mem::transmute(*dev_vtbl.add(12)) };
    let mut alloc = std::ptr::null_mut();
    let mut cl = std::ptr::null_mut();
    assert_eq!(unsafe { create_alloc(dev, 0, &Guid::default(), &mut alloc) }, S_OK);
    assert_eq!(unsafe { create_cl(dev, 0, 0, alloc, std::ptr::null_mut(), &Guid::default(), &mut cl) }, S_OK);

    let cl_vtbl = unsafe { *(cl as *const *const usize) };
    let clear_rtv: unsafe extern "system" fn(*mut c_void, u64, *const [f32; 4], u32, *const c_void) =
        unsafe { std::mem::transmute(*cl_vtbl.add(52)) };

    let sentinel_bits = [0xFFFF_FFFFu32, 0xFFFF_FFFF, 0x0000_0000, 0x3F80_0000];
    let sentinel_f32 = sentinel_bits.map(f32::from_bits);
    unsafe { clear_rtv(cl, rtv_handle, &sentinel_f32, 0, std::ptr::null()) };

    let ProxyState::CommandList(ref cls) = unsafe { proxy::obj(cl) }.state else { panic!("cl") };
    let cmds = cls.recorded();
    assert_eq!(cmds.len(), 1, "sentinel clear must not be dropped");
    match cmds[0] {
        RecordedCmd::ClearTarget { target, rgba_bits, .. } => {
            assert_eq!(target.key, res as u64);
            assert_eq!(target.dxgi_format, 42);
            assert_eq!(rgba_bits, sentinel_bits);
        }
        ref other => panic!("expected ClearTarget, got {other:?}"),
    }

    unsafe {
        proxy::com_release(cl);
        proxy::com_release(alloc);
        proxy::com_release(rtv_heap);
        proxy::com_release(res);
        proxy::com_release(dev);
    }
}

/// Phase 3M-6:
/// 1) Depth-stencil SRVs with DXGI stencil formats (`22` / `120`) or `PlaneSlice == 1` allocate
///    a dedicated `TargetStencil` alias slot distinct from the depth-aspect SRV slot;
/// 2) Stencil-plane UAVs of `D16_UNORM_S8_UINT` (`fmt=118`, viewed as `R8_UINT` `fmt=62`) create
///    a `STENCIL_STORAGE_TAG` `R8_UINT` stand-in and register for `SyncDepthStorage`;
/// 3) Non-raw-block multi-mip UAVs (`R16G16_FLOAT`, `mips=5`) share ONE multi-mip `RenderTargetDesc`
///    and allocate distinct per-mip UAV slots (`TargetMipUav`) in the UAV slot range (`< 2048`),
///    while mip-subrange SRVs allocate `TargetMip` alias slots.
#[test]
fn stencil_srv_uav_and_multimip_uav_routing() {
    let rt = D3D12XRuntime::new(false, None).expect("runtime");
    let dev = rt.create_device_com();

    let ds_desc = ResourceDesc1 {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 256,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 118, // D16_UNORM_S8_UINT
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let ds_res = rt
        .create_resource_proxy(dev, ds_desc, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Committed)
        .expect("D16S8 resource");

    let mip_desc = ResourceDesc1 {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 5,
        format: 34, // R16G16_FLOAT
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mip_res = rt
        .create_resource_proxy(dev, mip_desc, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Committed)
        .expect("multi-mip UAV resource");

    let heap = rt
        .create_descriptor_heap_proxy(dev, DescriptorHeapDesc { heap_type: 0, num_descriptors: 12, flags: 1, node_mask: 0 })
        .expect("cbv/srv/uav heap");
    let ProxyState::DescriptorHeap(ref h) = unsafe { proxy::obj(heap) }.state else { panic!("heap") };
    let base = h.mem.ptr() as u64;

    let dev_vtbl = unsafe { *(dev as *const *const usize) };
    let create_srv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32, u64) =
        unsafe { std::mem::transmute(*dev_vtbl.add(18)) };
    let create_uav: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const u32, u64) =
        unsafe { std::mem::transmute(*dev_vtbl.add(19)) };

    // 1. Depth SRV (fmt=119, plane 0) vs Stencil SRV (fmt=120, plane 1).
    let srv_depth: [u32; 10] = [119, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
    let srv_stencil: [u32; 10] = [120, 4, 0x1688, 0, 0, 1, 1, 0, 0, 0];
    unsafe {
        create_srv(dev, ds_res, srv_depth.as_ptr(), base);
        create_srv(dev, ds_res, srv_stencil.as_ptr(), base + 32);
    }
    let idx_depth = unsafe { *(base as *const u32) };
    let idx_stencil = unsafe { *((base + 32) as *const u32) };
    assert_ne!(idx_depth, 0);
    assert_ne!(idx_stencil, 0);
    assert_ne!(idx_depth, idx_stencil, "stencil SRV must get its own bindless slot");

    // 2. Depth UAV (R16_UINT = 57) + Stencil UAV (R8_UINT = 62, plane 1) on fmt=118.
    let uav_depth: [u32; 10] = [57, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let uav_stencil: [u32; 10] = [62, 4, 0, 1, 0, 0, 0, 0, 0, 0];
    unsafe {
        create_uav(dev, ds_res, std::ptr::null_mut(), uav_depth.as_ptr(), base + 64);
        create_uav(dev, ds_res, std::ptr::null_mut(), uav_stencil.as_ptr(), base + 96);
    }
    let u_depth = unsafe { *((base + 64) as *const u32) };
    let u_stencil = unsafe { *((base + 96) as *const u32) };
    assert_ne!(u_depth, 0);
    assert_ne!(u_stencil, 0);
    assert_ne!(u_depth, u_stencil, "stencil UAV must get its own R8_UINT stand-in slot");
    assert!(crate::device::is_depth_storage(ds_res as u64));

    // 3. Multi-mip UAV (mips 0, 1, 2) + full-chain SRV + mip-subrange SRV (first_mip=2, count=2).
    let uav_m0: [u32; 10] = [34, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let uav_m1: [u32; 10] = [34, 4, 1, 0, 0, 0, 0, 0, 0, 0];
    let uav_m2: [u32; 10] = [34, 4, 2, 0, 0, 0, 0, 0, 0, 0];
    let srv_full: [u32; 10] = [34, 4, 0x1688, 0, 0, u32::MAX, 0, 0, 0, 0];
    let srv_sub: [u32; 10] = [34, 4, 0x1688, 0, 2, 2, 0, 0, 0, 0];
    unsafe {
        create_uav(dev, mip_res, std::ptr::null_mut(), uav_m0.as_ptr(), base + 128);
        create_uav(dev, mip_res, std::ptr::null_mut(), uav_m1.as_ptr(), base + 160);
        create_uav(dev, mip_res, std::ptr::null_mut(), uav_m2.as_ptr(), base + 192);
        create_srv(dev, mip_res, srv_full.as_ptr(), base + 224);
        create_srv(dev, mip_res, srv_sub.as_ptr(), base + 256);
    }
    let um0 = unsafe { *((base + 128) as *const u32) };
    let um1 = unsafe { *((base + 160) as *const u32) };
    let um2 = unsafe { *((base + 192) as *const u32) };
    let sf = unsafe { *((base + 224) as *const u32) };
    let ss = unsafe { *((base + 256) as *const u32) };
    assert_eq!(um0, sf, "mip 0 UAV and full-chain SRV share base target slot");
    assert_ne!(um1, um0);
    assert_ne!(um2, um1);
    assert!(um1 < 2048 && um2 < 2048, "per-mip UAV slots must lie in storage range");
    assert_ne!(ss, sf, "mip-subrange SRV must get its own alias slot");

    let pending_aliases = rt.gpu.take_pending_aliases();
    assert!(pending_aliases.iter().any(|a| matches!(a.kind, crate::gpu::PendingTargetAliasKind::TargetStencil(_)) && a.srv_index == idx_stencil));
    assert!(pending_aliases.iter().any(|a| matches!(a.kind, crate::gpu::PendingTargetAliasKind::TargetMipUav { mip: 1, desc } if desc.mips == 5) && a.srv_index == um1));
    assert!(pending_aliases.iter().any(|a| matches!(a.kind, crate::gpu::PendingTargetAliasKind::TargetMipUav { mip: 2, desc } if desc.mips == 5) && a.srv_index == um2));
    assert!(pending_aliases.iter().any(|a| matches!(a.kind, crate::gpu::PendingTargetAliasKind::TargetMip { first_mip: 2, mip_count: 2, .. }) && a.srv_index == ss));

    let pending_targets = rt.gpu.take_pending_targets();
    assert!(pending_targets.iter().any(|t| t.key == (ds_res as u64 | hamlet_vk::STENCIL_STORAGE_TAG) && t.dxgi_format == 62));

    unsafe {
        proxy::com_release(heap);
        proxy::com_release(mip_res);
        proxy::com_release(ds_res);
        proxy::com_release(dev);
    }
}

#[test]
fn placed_raw_uav_writes_buffer_and_texture_descriptors() {
    let rt = D3D12XRuntime::new(false, None).expect("runtime");
    let dev = rt.create_device_com();

    // Backing buffer (committed so its VA is in guest-addressable heap memory) and a 2D UAV target.
    let buf_desc = ResourceDesc1 {
        dimension: 1, // BUFFER
        width: 4096,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let buf_res = rt
        .create_resource_proxy(dev, buf_desc, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Committed)
        .expect("buffer resource");
    let buf_va = rt.resource_state(buf_res).expect("buf state").gpu_va;

    let tex_desc = ResourceDesc1 {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 3,
        format: 42, // R32_UINT
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let tex_res = rt
        .create_resource_proxy(dev, tex_desc, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Committed)
        .expect("tex resource");
    let tex_va = rt.resource_state(tex_res).expect("tex state").gpu_va;

    let heap = rt
        .create_descriptor_heap_proxy(dev, DescriptorHeapDesc { heap_type: 0, num_descriptors: 8, flags: 1, node_mask: 0 })
        .expect("cbv/srv/uav heap");
    let ProxyState::DescriptorHeap(ref h) = unsafe { proxy::obj(heap) }.state else { panic!("heap") };
    let base = h.mem.ptr() as u64;

    let dev_vtbl = unsafe { *(dev as *const *const usize) };
    let create_raw_uav: unsafe extern "system" fn(*mut c_void, *const ResourceDesc, *const u8, u64) =
        unsafe { std::mem::transmute(*dev_vtbl.add(71)) };

    let make_uav_desc = |fmt: u32, dim: u32, first: u64, num: u32, stride: u32, flags: u32, loc: u64| -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&fmt.to_le_bytes());
        b[4..8].copy_from_slice(&dim.to_le_bytes());
        b[8..16].copy_from_slice(&first.to_le_bytes());
        b[16..20].copy_from_slice(&num.to_le_bytes());
        b[20..24].copy_from_slice(&stride.to_le_bytes());
        b[32..36].copy_from_slice(&flags.to_le_bytes());
        b[40..48].copy_from_slice(&loc.to_le_bytes());
        b
    };

    let b_base = buf_desc.base();
    // 1. Structured buffer UAV (stride=16, num=64).
    let d_struct = make_uav_desc(0, 1, 0, 64, 16, 0, buf_va);
    // 2. Typed R32_UINT buffer UAV (fmt=42, num=73).
    let d_typed = make_uav_desc(42, 1, 0, 73, 0, 0, buf_va);
    // 3. Raw R32_TYPELESS buffer UAV (fmt=39, num=348, flags=1).
    let d_raw = make_uav_desc(39, 1, 0, 348, 0, 1, buf_va);
    // 4. Placed Texture2D UAV (mip 1) resolved at `tex_va`.
    let t_base = tex_desc.base();
    let d_tex = make_uav_desc(42, 4, 1, 0, 0, 0, tex_va);

    unsafe {
        create_raw_uav(dev, &b_base, d_struct.as_ptr(), base);
        create_raw_uav(dev, &b_base, d_typed.as_ptr(), base + 32);
        create_raw_uav(dev, &b_base, d_raw.as_ptr(), base + 64);
        create_raw_uav(dev, &t_base, d_tex.as_ptr(), base + 96);
    }

    let read_q = |off: u64| -> [u64; 4] {
        unsafe { [*(off as *const u64), *((off + 8) as *const u64), *((off + 16) as *const u64), *((off + 24) as *const u64)] }
    };
    let s0 = read_q(base);
    assert_eq!(s0[0] >> 48, 16, "structured stride");
    assert_eq!(s0[1] as u32, 64, "structured num elements");
    assert_eq!(s0[2], buf_va);
    assert_eq!(s0[3] as u32, crate::device::DESC_TAG_UAV);

    let s1 = read_q(base + 32);
    assert_eq!(s1[0] >> 48, 4, "typed R32_UINT stride");
    assert_eq!(s1[1] as u32, 73, "typed R32_UINT num elements");
    assert_ne!(s1[1] >> 32, 0, "typed format word must be set");

    let s2 = read_q(base + 64);
    assert_eq!(s2[0] >> 48, 0, "raw buffer stride is 0");
    assert_eq!(s2[1] as u32, 348 * 4, "raw buffer byte count");
    assert_eq!(s2[1] >> 32, 0, "raw buffer has no typed format word");

    let s3 = read_q(base + 96);
    let tex_slot = s3[0] as u32;
    assert!(tex_slot >= 256 && tex_slot < 2048, "placed texture UAV must resolve to storage slot, got {tex_slot}");

    unsafe {
        proxy::com_release(heap);
        proxy::com_release(tex_res);
        proxy::com_release(buf_res);
        proxy::com_release(dev);
    }
}

#[test]
fn multimip_depth_target_and_placed_raw_depth_uav_key() {
    let rt = D3D12XRuntime::new(false, None).expect("runtime");
    let dev = rt.create_device_com();

    // Multi-mip depth-stencil resource with ALLOW_UNORDERED_ACCESS (e.g. Hi-Z / depth pyramid).
    let ds_desc = ResourceDesc1 {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 4,
        format: 19, // R32G8X24_TYPELESS / D32_SFLOAT_S8_UINT
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let ds_res = rt
        .create_resource_proxy(dev, ds_desc, HeapProperties::default(), 0, 0, crate::resource::ResourcePlacement::Committed)
        .expect("multi-mip depth resource");
    let ds_va = rt.resource_state(ds_res).unwrap().gpu_va;
    assert_ne!(ds_va, 0);

    // Register target at its VA so `CreatePlacedRawUnorderedAccessViewX` resolves it.
    let target_desc = rt.target_desc(ds_res, true).expect("depth target_desc");
    assert_eq!(target_desc.mips, 4, "depth target_desc must preserve mip count");

    let heap = rt
        .create_descriptor_heap_proxy(dev, DescriptorHeapDesc { heap_type: 0, num_descriptors: 6, flags: 1, node_mask: 0 })
        .expect("cbv/srv/uav heap");
    let ProxyState::DescriptorHeap(ref h) = unsafe { proxy::obj(heap) }.state else { panic!("heap") };
    let base = h.mem.ptr() as u64;

    let dev_vtbl = unsafe { *(dev as *const *const usize) };
    let create_srv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32, u64) =
        unsafe { std::mem::transmute(*dev_vtbl.add(18)) };
    let create_raw_uav: unsafe extern "system" fn(*mut c_void, *const ResourceDesc, *const u8, u64) =
        unsafe { std::mem::transmute(*dev_vtbl.add(71)) };

    // 1. Placed raw depth UAV at mip 0 and mip 1: descriptor q(2) MUST store `ds_res` (not raw `ds_va`)
    //    so `depth_storage_uses` (`is_depth_storage(q(2))`) triggers `SyncDepthStorage`.
    let make_uav_desc = |fmt: u32, dim: u32, mip: u32, loc: u64| -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&fmt.to_le_bytes());
        b[4..8].copy_from_slice(&dim.to_le_bytes());
        b[8..12].copy_from_slice(&mip.to_le_bytes());
        b[40..48].copy_from_slice(&loc.to_le_bytes());
        b
    };
    let ds_base = ds_desc.base();
    let uav_m0 = make_uav_desc(41, 4, 0, ds_va);
    let uav_m1 = make_uav_desc(41, 4, 1, ds_va);
    let srv_sub: [u32; 10] = [21, 4, 0x1688, 0, 1, 2, 0, 0, 0, 0]; // R32_FLOAT_X8X24_TYPELESS, first_mip=1, mip_levels=2
    unsafe {
        create_raw_uav(dev, &ds_base, uav_m0.as_ptr(), base);
        create_raw_uav(dev, &ds_base, uav_m1.as_ptr(), base + 32);
        create_srv(dev, ds_res, srv_sub.as_ptr(), base + 64);
    }

    let read_q = |off: u64| -> [u64; 4] {
        unsafe { [*(off as *const u64), *((off + 8) as *const u64), *((off + 16) as *const u64), *((off + 24) as *const u64)] }
    };
    let s0 = read_q(base);
    let s1 = read_q(base + 32);
    assert_eq!(s0[2], ds_res as u64, "placed raw depth UAV q(2) must carry resolved target key");
    assert_eq!(s1[2], ds_res as u64, "placed raw depth mip 1 UAV q(2) must carry resolved target key");
    assert!(crate::device::is_depth_storage(s0[2]), "is_depth_storage must match placed raw depth UAV q(2)");
    assert_ne!(s0[0] as u32, s1[0] as u32, "mip 0 and mip 1 depth UAV stand-ins must use distinct slots");

    let pending_targets = rt.gpu.take_pending_targets();
    assert!(
        pending_targets.iter().any(|t| t.key == (ds_res as u64 | hamlet_vk::DEPTH_STORAGE_TAG) && t.mips == 4),
        "DEPTH_STORAGE_TAG stand-in must preserve mips=4"
    );
    let pending_aliases = rt.gpu.take_pending_aliases();
    assert!(
        pending_aliases.iter().any(|a| matches!(
            a.kind,
            crate::gpu::PendingTargetAliasKind::TargetMipUav { mip: 1, desc }
                if desc.key == (ds_res as u64 | hamlet_vk::DEPTH_STORAGE_TAG) && desc.mips == 4
        )),
        "mip 1 depth UAV must enqueue TargetMipUav with mips=4"
    );
    assert!(
        pending_aliases.iter().any(|a| matches!(
            a.kind,
            crate::gpu::PendingTargetAliasKind::TargetMip { first_mip: 1, mip_count: 2, desc }
                if desc.key == ds_res as u64 && desc.is_depth && desc.mips == 4
        )),
        "mip-subrange depth SRV must enqueue TargetMip with mips=4"
    );

    unsafe {
        proxy::com_release(heap);
        proxy::com_release(ds_res);
        proxy::com_release(dev);
    }
}
