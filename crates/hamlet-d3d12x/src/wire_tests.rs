//! Milestone 5 Track 3B unit tests: slot encodings, root-signature packing, SGPR packing,
//! inferred packet blend decode, sampler slots, bottom-of-pipe writes, XG tiling.

use super::*;
use crate::com::*;
use crate::gpu::*;
use hamlet_vk::VertexBufferView;

#[test]
fn native_slot_encodings_match_section_7_4() {
    // CBV: base | 16 << 48, ((size + 15) >> 4) | 0x0002403C << 32.
    assert_eq!(cbv_slot(0x2_FF20, 96), [0x2_FF20 | (16 << 48), 6 | (0x0002_403C << 32)]);
    assert_eq!(cbv_slot(0x1_0000, 480)[1] & 0xFFFF_FFFF, 30);
    assert_eq!(cbv_slot(0x1_0000, 17)[1] & 0xFFFF_FFFF, 2, "rounded up");
    // Buffer view and vertex-buffer entry: base | stride << 48, records in dword 2.
    assert_eq!(buffer_slot(0x2_DE20, 0, 128), [0x2_DE20, 128]);
    let v = VertexBufferView { buffer_location: 0xdead, size_in_bytes: 4080, stride_in_bytes: 24 };
    assert_eq!(vb_entry(0x2_EF30, &v), [0x2_EF30 | (24 << 48), 170]);
    assert_eq!(vb_entry(0, &v), [0, 0]);
    assert_eq!(vb_entry(0x1000, &VertexBufferView { stride_in_bytes: 0, ..v }), [0, 0]);
    // What hamlet-spv reads from the CBV: base = dword0 | (dword1 & 0xFFFF) << 32, stride = dword1[29:16].
    let q = cbv_slot(0x0000_00AB_1234_5670, 64)[0];
    let (d0, d1) = (q as u32, (q >> 32) as u32);
    assert_eq!(d0 as u64 | ((d1 as u64 & 0xFFFF) << 32), 0xAB_1234_5670);
    assert_eq!((d1 >> 16) & 0x3FFF, 16);
}

#[test]
fn root_signature_blob_round_trips_and_packs_from_s8() {
    // RS-1 (root SRV) and RS-2 (one table), as captured.
    let rs1 = parse_root_blob(&root_blob(2, 0, 0, &[(ROOT_PARAM_SRV, 2, 0, 3, 0)])).unwrap();
    assert_eq!(rs1.param_sgpr_offsets(), vec![(8, 2)]);
    let rs2 = parse_root_blob(&root_blob(2, 0, 1, &[(ROOT_PARAM_TABLE, 1, 0, 0, 0)])).unwrap();
    assert_eq!((rs2.param_sgpr_offsets(), rs2.flags), (vec![(8, 1)], 1));
    // Several parameters pack in order (inferred rule, section 4).
    let multi = RootLayout::from_params(&[(0, 1, 0, 0, 0), (1, 4, 0, 0, 0), (2, 2, 1, 0, 0), (0, 2, 0, 0, 0)], 0);
    assert_eq!(multi.param_sgpr_offsets(), vec![(8, 1), (9, 4), (13, 2), (15, 1)]);
    assert_eq!(multi.total_dwords(), 8);
    // Header-only / foreign blobs carry no layout.
    assert!(parse_root_blob(b"HMLTRS01\x02\0\0\0\x03\0\0\0\0\0\0\0\0\0\0\0").is_none());
    assert!(parse_root_blob(b"DXBC....").is_none());
}

#[test]
fn root_parameters_are_read_from_the_title_desc() {
    let mut p = [0u8; 64];
    p[0..4].copy_from_slice(&3u32.to_le_bytes()); // SRV
    p[8..12].copy_from_slice(&5u32.to_le_bytes()); // register
    p[12..16].copy_from_slice(&3u32.to_le_bytes()); // space
    p[32..36].copy_from_slice(&1u32.to_le_bytes()); // 32BIT_CONSTANTS
    p[32 + 16..32 + 20].copy_from_slice(&6u32.to_le_bytes()); // Num32BitValues
    p[32 + 24..32 + 28].copy_from_slice(&5u32.to_le_bytes()); // visibility PIXEL
    let params = unsafe { read_root_params(p.as_ptr(), 2) };
    assert_eq!(params, vec![(3, 2, 5, 3, 0), (1, 6, 0, 0, 5)]);
    assert_eq!(RootLayout::from_params(&params, 0).param_sgpr_offsets(), vec![(8, 2), (10, 6)]);
}

#[test]
fn user_sgprs_follow_section_6() {
    let mut root = [0u32; 64];
    root[0] = 0x0002_DEA0;
    root[1] = 0x77;
    let s = cmd::pack_user_sgprs(0x00AB_0003_0400, 7, &root);
    assert_eq!((s[0], s[1], s[2]), (0x0003_0400, 0xAB, 7), "s0:s1 = 40-bit VB block, s2 = start vertex");
    assert_eq!((s[8], s[9]), (0x0002_DEA0, 0x77));
    assert!(s[3..8].iter().all(|&x| x == 0));
}

#[test]
fn deserialized_packet_blend_is_decoded_as_cb_blend0_control() {
    let packet = |w: u32| {
        let mut p = vec![0u8; 388];
        p[0xD0..0xD4].copy_from_slice(&w.to_le_bytes());
        p
    };
    // PSO-3: ONE, INV_SRC_ALPHA (colour and alpha). PSO-2b: SRC_ALPHA, INV_SRC_ALPHA.
    let b3 = blend_from_packet(&packet(0xe501_0501)).unwrap();
    assert_eq!((b3.enable, b3.src, b3.dst, b3.src_alpha, b3.dst_alpha, b3.op), (true, 2, 6, 2, 6, 1));
    let b2 = blend_from_packet(&packet(0xe504_0504)).unwrap();
    assert_eq!((b2.enable, b2.src, b2.dst, b2.src_alpha, b2.dst_alpha), (true, 5, 6, 5, 6));
    assert!(!blend_from_packet(&packet(0)).unwrap().enable);
    assert!(blend_from_packet(&[0u8; 16]).is_none());
    let st = deserialized_state(&packet(0xe501_0501));
    assert_eq!((st.cull_mode, st.depth_enable), (1, false));
}

#[test]
fn d3d12_blend_rasterizer_depth_descs_decode() {
    let mut blend = [0u8; 328];
    for (off, v) in [(8usize, 1u32), (16, 5), (20, 6), (24, 1), (28, 2), (32, 6), (36, 1)] {
        blend[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    blend[44] = 0xF;
    let b = blend_from_desc(&blend).unwrap();
    assert_eq!((b.enable, b.src, b.dst, b.op, b.src_alpha, b.dst_alpha, b.op_alpha, b.write_mask), (true, 5, 6, 1, 2, 6, 1, 0xF));
    let mut st = pso::d3d12_default_state();
    let mut r = [0u8; 44];
    r[4..8].copy_from_slice(&3u32.to_le_bytes());
    r[8..12].copy_from_slice(&1u32.to_le_bytes());
    apply_rasterizer(&mut st, &r);
    assert_eq!((st.cull_mode, st.front_counter_clockwise), (3, true));
    let mut d = [0u8; 52];
    d[8..12].copy_from_slice(&8u32.to_le_bytes());
    apply_depth_stencil(&mut st, &d);
    assert_eq!((st.depth_enable, st.depth_write, st.depth_func), (false, false, 8));
}

#[test]
fn sampler_slots_name_the_fixed_presenter_samplers() {
    assert_eq!(device::sampler_index(0x15, 3), 0, "linear clamp");
    assert_eq!(device::sampler_index(0x55, 1), 1, "anisotropic wrap");
    assert_eq!(device::sampler_index(0, 3), 2, "point clamp");
    assert_eq!(device::sampler_index(0, 1), 3, "point wrap");
    for (i, (linear, clamp)) in hamlet_vk::textures::FIXED_SAMPLERS.iter().enumerate() {
        let filter = if *linear { 0x15 } else { 0 };
        let addr = if *clamp { 3 } else { 1 };
        assert_eq!(device::sampler_index(filter, addr) as usize, i);
    }
}

#[test]
fn bottom_of_pipe_writes_store_values() {
    let mut mem = [0u64; 4];
    let base = mem.as_mut_ptr() as u64;
    cmd::perform_pipe_writes(&[
        cmd::PipeWrite { dst: base, value: 0x1234_5678_9ABC_DEF0, bytes: 8 },
        cmd::PipeWrite { dst: base + 8, value: 0x29A5_EE15, bytes: 4 },
        cmd::PipeWrite { dst: base + 17, value: 1, bytes: 4 }, // misaligned: skipped
        cmd::PipeWrite { dst: 0x40, value: 1, bytes: 8 },       // implausible: skipped
    ]);
    assert_eq!(mem, [0x1234_5678_9ABC_DEF0, 0x29A5_EE15, 0, 0]);
}

#[test]
fn guest_aliases_cover_registered_ranges_only() {
    use std::sync::atomic::Ordering::Relaxed;
    let rt = D3D12XRuntime::new(false, None).unwrap();
    // The first 64 KiB of the address space are never committed: not adoptable.
    assert_eq!(rt.gpu.guest_va(0x1000), 0, "unregistered, uncommitted");
    assert_eq!(rt.gpu.unresolved.load(Relaxed), 1);
    let mem = crate::sys::HostAlloc::new(0x20000).unwrap();
    let base = mem.ptr() as u64;
    // Committed read-write title memory no resource owns is adopted as one run.
    assert_ne!(rt.gpu.guest_va(base + 0x100), 0, "adopted");
    assert_eq!(rt.gpu.adopted.load(Relaxed), 1);
    rt.gpu.register_range(base, 0x20000);
    let g = rt.gpu.guest_va(base + 0x1EF00);
    assert!(g != 0 && g < 1 << 32);
    assert_eq!(rt.gpu.guest_va(base), g - 0x1EF00);
    let regions = rt.gpu.alias_regions();
    assert!(regions.iter().any(|r| r.host_base == base && r.len == 0x20000));
    // A VB block lands in the slab alias and encodes the views natively.
    let mut vbs = [VertexBufferView::default(); VB_SLOTS];
    vbs[0] = VertexBufferView { buffer_location: base + 0x1EF30, size_in_bytes: 4080, stride_in_bytes: 24 };
    let blk = rt.gpu.write_vb_block(&vbs);
    assert!(blk != 0 && blk < 1 << 40);
    let all = rt.gpu.alias_regions();
    let host = all.iter().find(|r| blk >= r.guest_base && blk - r.guest_base < r.len).unwrap();
    let e = unsafe { *((host.host_base + (blk - host.guest_base)) as *const [u64; 2]) };
    assert_eq!(e, [(g + 0x30) | (24 << 48), 170]);
}

#[test]
fn xg_get_resource_tiling_is_implemented() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 1024,
        height: 512,
        depth_or_array_size: 2,
        mip_levels: 11,
        format: 28,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0,
    };
    let c = rt.create_texture_computer(desc);
    let (mut tiles, mut packed, mut shape, mut n) = (0u32, [0u8; 12], [0u32; 3], 16u32);
    let mut subs = [0u8; 16 * 12];
    type F = unsafe extern "system" fn(*mut c_void, *mut u32, *mut u8, *mut u32, *mut u32, u32, *mut u8) -> HResult;
    let hr = unsafe {
        let vt = *(c as *const *const *const ());
        std::mem::transmute::<*const (), F>(*vt.add(10))(c, &mut tiles, packed.as_mut_ptr(), shape.as_mut_ptr(), &mut n, 0, subs.as_mut_ptr())
    };
    assert_eq!(hr, S_OK);
    // RGBA8: 128x128 tiles; mips 1024x512 (32), 512x256 (8), 256x128 (2), 128x64.. packed.
    assert_eq!(shape, [128, 128, 1]);
    assert_eq!((packed[0], packed[1]), (3, 8));
    let packed_tiles = u32::from_le_bytes(packed[4..8].try_into().unwrap());
    assert!(packed_tiles >= 1);
    assert_eq!(tiles, 2 * (32 + 8 + 2 + packed_tiles));
    assert_eq!(n, 16, "11 mips x 2 slices available, 16 requested");
    let sub = |i: usize| (u32::from_le_bytes(subs[i * 12..i * 12 + 4].try_into().unwrap()), u32::from_le_bytes(subs[i * 12 + 8..i * 12 + 12].try_into().unwrap()));
    // Slice-major, tail first inside a slice: [packed][mip 2][mip 1][mip 0] (the console order
    // the title's stream records assume: packed level at tile 0).
    let p = packed_tiles;
    assert_eq!(sub(0), (8, p + 8 + 2));
    assert_eq!(sub(1), (4, p + 2));
    assert_eq!(sub(2), (2, p));
    assert_eq!(sub(3).1, u32::MAX, "packed mip");
    assert_eq!(sub(11), (8, (32 + 8 + 2 + p) + p + 8 + 2), "slice 1 mip 0");
    assert_eq!(u32::from_le_bytes(packed[8..12].try_into().unwrap()), 0, "slice 0 packed tail");
    // XGTextureAddressComputer has no QueryInterface: Release is slot 1.
    unsafe {
        let vt = *(c as *const *const *const ());
        std::mem::transmute::<*const (), unsafe extern "system" fn(*mut c_void) -> u32>(*vt.add(1))(c);
    }
    assert!(rt.unimplemented_slot_hits().is_empty(), "{:?}", rt.unimplemented_slot_hits());
}

/// The texture behind the first multi-slice `0x4ffd879` run (measured, phase 2A): BC7
/// 512x512x32, 10 mips, `XG_TEXTURE_LAYOUT_SWIZZLE_MODE_64KB_D` (0x10A). The title writes each
/// mip of slice `s` at the tile Hamlet reports, so the resource must hold all 32 x (4 + 1 + 1)
/// tiles. Since phase 2G the tiles of a slice are tail first: tail 0, mip 1 at 1, mip 0 at 2..6
/// (phase 2G `g0`: with mip 0 first, mip 1's one-tile per-slice reads landed inside the file's
/// four-tile mip 0 blocks).
#[test]
fn tiled_array_tiles_and_allocates_whole_tiles() {
    use crate::services::{TileLayout, is_64kb_tiled_layout, tiled_allocation_bytes};
    let desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 512,
        height: 512,
        depth_or_array_size: 32,
        mip_levels: 10,
        format: 98,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0x10A,
        ..Default::default()
    };
    assert!(is_64kb_tiled_layout(0x10A) && is_64kb_tiled_layout(0x11B) && !is_64kb_tiled_layout(0x100) && !is_64kb_tiled_layout(0x105));
    let tl = TileLayout::of(&desc);
    assert_eq!((tl.n_std, tl.n_packed, tl.packed_tiles), (2, 8, 1));
    assert_eq!(tl.total_tiles(), 32 * 6);
    for s in 0..32 {
        assert_eq!(tl.packed_start(s), 6 * s);
        assert_eq!(tl.standard_start(1, s), 6 * s + 1);
        assert_eq!(tl.standard_start(0, s), 6 * s + 2);
    }
    assert_eq!(tiled_allocation_bytes(&desc), Some(0xC0_0000));
    // The device answers whole tiles (the linear footprint is 0xAC_7F00), also when the layout
    // is left to it (a 64 KiB mode); the old linear answer stays available for A/B checks.
    assert_eq!(crate::resource::allocation_info(&desc).size_in_bytes, 0xC0_0000);
    assert_eq!(crate::resource::allocation_info(&ResourceDesc { layout: 0, ..desc }).size_in_bytes, 0xC0_0000);
    assert_eq!(crate::resource::allocation_info_linear(&ResourceDesc { layout: 0, ..desc }).size_in_bytes, 0xAD_0000);
}

#[test]
fn sampled_textures_use_the_linear_footprint_and_frontend_indices() {
    use crate::device::{SRV_DIMENSION_TEXTURE2D, sampled_texture};
    let desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 100,
        height: 50,
        depth_or_array_size: 1,
        mip_levels: 3,
        format: 28, // R8G8B8A8_UNORM
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..Default::default()
    };
    use crate::texsrc::SrvView;
    let tri = |t: (u32, u32, u32)| Some(SrvView::from_triple(t));
    // Mip 0: 400-byte rows padded to 512; the whole 3-mip chain from the resource base.
    let t = sampled_texture(7, Some(7), &desc, None, 0x10_0000, 1 << 20).unwrap();
    assert_eq!((t.width, t.height, t.row_pitch, t.ptr, t.mips, t.layers), (100, 50, 512, 0x10_0000, 3, 1));
    // Mip 2 (25x12, 100-byte rows -> 256) ends the span: offsets 0, 25600, 32256.
    assert_eq!(t.bytes, 32256 + 256 * 11 + 100);
    // MostDetailedMip 1: 50x25 with 2 mips, 200-byte rows -> 256 pitch.
    let t1 = sampled_texture(7, Some(7), &desc, tri((0, SRV_DIMENSION_TEXTURE2D, 1)), 0x10_0000, 1 << 20).unwrap();
    assert_eq!((t1.width, t1.height, t1.row_pitch, t1.mips), (50, 25, 256, 2));
    // BC1 (8-byte 4x4 blocks): 25 blocks * 8 = 200 -> 256 pitch.
    let bc = ResourceDesc { format: 71, mip_levels: 1, ..desc };
    let b = sampled_texture(8, None, &bc, None, 0x20_0000, 1 << 20).unwrap();
    assert_eq!((b.row_pitch, b.bytes), (256, 256 * 12 + 200));
    // Arrays are tracked with every layer; unknown formats, size-incompatible views and short
    // ranges are not tracked and name their reason.
    let a = sampled_texture(9, None, &ResourceDesc { depth_or_array_size: 6, ..desc }, None, 0x1000, 1 << 20).unwrap();
    assert_eq!(a.layers, 6);
    assert_eq!(sampled_texture(9, None, &ResourceDesc { format: 0, ..desc }, None, 0x1000, 1 << 20).err(), Some("format"));
    assert_eq!(sampled_texture(9, None, &desc, tri((61, SRV_DIMENSION_TEXTURE2D, 0)), 0x1000, 1 << 20).err(), Some("format-mismatch"));
    assert_eq!(sampled_texture(9, None, &desc, None, 0x1000, 1000).err(), Some("range"));

    let mem = GpuMemory::default();
    let i = mem.track_sampled(t.clone());
    assert!(i >= hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE);
    assert_eq!(mem.track_sampled(t.clone()), i, "same key, same index");
    assert_ne!(mem.track_sampled(b), i);
    mem.with_sampled(|s| {
        assert_eq!(s.order, vec![7, 8]);
        assert_eq!(s.by_key[&7].index, i);
    });
    assert_ne!(content_hash(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), content_hash(&[1, 2, 3, 4, 5, 6, 7, 8, 0]));
}

#[test]
fn xbox_sampler_desc_decodes_at_the_header_offsets() {
    // D3D12XBOX_SAMPLER_DESC: Flags +0, FilterMag/Min/Mip/Z +4..+16, FilterMode +20,
    // AddressU/V/W +24/+28/+32, MinLOD +36, MaxLOD +40, MipLODBias +44, MaxAnisotropy +52,
    // ComparisonFunc +64, BorderColor +68.
    let mut b = vec![0u8; 108];
    let put = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut b, 4, 3); // mag: aniso bilinear
    put(&mut b, 8, 1); // min: bilinear
    put(&mut b, 12, 2); // mip: linear
    put(&mut b, 20, 0);
    put(&mut b, 24, 1); // wrap
    put(&mut b, 28, 3); // clamp
    put(&mut b, 32, 4); // border
    put(&mut b, 36, 1.0f32.to_bits());
    put(&mut b, 40, 8.0f32.to_bits());
    put(&mut b, 44, (-0.5f32).to_bits());
    put(&mut b, 52, 8);
    put(&mut b, 64, 5); // GREATER
    put(&mut b, 80, 1.0f32.to_bits()); // border alpha
    let d = device::decode_sampler_desc_x(&b).unwrap();
    assert!(d.mag_linear && d.min_linear);
    assert_eq!((d.mip, d.anisotropy, d.reduction), (2, 8, 0));
    assert_eq!(d.address, [1, 3, 4]);
    assert_eq!((f32::from_bits(d.min_lod_bits), f32::from_bits(d.max_lod_bits), f32::from_bits(d.mip_bias_bits)), (1.0, 8.0, -0.5));
    assert_eq!(d.compare_func, 5);
    assert_eq!(f32::from_bits(d.border_bits[3]), 1.0);
    assert!(!d.unnormalized);
    // Point everything, mip NONE, MIN reduction, unnormalized.
    let mut p = vec![0u8; 108];
    put(&mut p, 0, 1);
    put(&mut p, 20, 1);
    let d = device::decode_sampler_desc_x(&p).unwrap();
    assert!(!d.mag_linear && !d.min_linear);
    assert_eq!((d.mip, d.anisotropy, d.reduction, d.address), (0, 0, 1, [1, 1, 1]));
    assert!(d.unnormalized);
    // The old decode read FilterMag as the filter and FilterMin as AddressU.
    assert!(device::decode_sampler_desc_x(&b[..100]).is_none());
}

#[test]
fn d3d12_sampler_desc_decodes_filter_bits() {
    let mut b = vec![0u8; 52];
    let put = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut b, 0, 0x95); // COMPARISON_MIN_MAG_MIP_LINEAR
    for o in [4, 8, 12] {
        put(&mut b, o, 3);
    }
    put(&mut b, 24, 3); // EQUAL
    put(&mut b, 48, f32::MAX.to_bits());
    let d = device::decode_sampler_desc(&b).unwrap();
    assert!(d.mag_linear && d.min_linear);
    assert_eq!((d.mip, d.anisotropy, d.reduction, d.compare_func), (2, 0, 0, 3));
    put(&mut b, 0, 0x155); // MINIMUM_ANISOTROPIC
    put(&mut b, 20, 16);
    let d = device::decode_sampler_desc(&b).unwrap();
    assert_eq!((d.anisotropy, d.reduction), (16, 1));
}

#[test]
fn sampler_table_hands_out_title_indices_with_room_for_compare_twins() {
    let mut t = device::SamplerTable::default();
    let a = hamlet_vk::SamplerDesc::default();
    let b = hamlet_vk::SamplerDesc { mag_linear: false, ..a };
    assert_eq!(t.index_of(&a), Some(4));
    assert_eq!(t.index_of(&b), Some(5));
    assert_eq!(t.index_of(&a), Some(4), "cached by desc");
    assert_eq!(t.take_pending().len(), 2);
    for i in 0..200u32 {
        let d = hamlet_vk::SamplerDesc { mip_bias_bits: i + 1, ..a };
        let got = t.index_of(&d);
        assert!(got.is_none_or(|x| x < 128), "never reaches the compare-twin range");
    }
    assert!(t.overflow > 0);
}