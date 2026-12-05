//! Milestone 6 Phase 3M-15A unit & live GPU verification tests:
//! - B2 real 256-byte-aligned RDNA 2 BVH4 prebuild sizing (TLAS + BLAS, device slots 102/116 & XboxBvhBuilder)
//! - AS SRV (`ViewDimension == 11`) mapping `Location` to guest VA
//! - Conservative `f32 -> f16` floor/ceil Box16 AABB rounding
//! - B3 command-list-ordered `RehydrateRaytracingAccelerationStructureBatched2X` (Box16 + Box32,
//!   paired & unpaired triangle leaves, `vtx_fmt=6` & `vtx_fmt=16`, parent pointer table,
//!   0 OOB sentinel check, idempotency, Reset cancellation, `Set64BitMortonCodes`, `CopyAS`)
//! - Live RX 7800 XT (VVL + SyncVal) `BvhIntersectRay` traversal of a rehydrated BLAS.

use crate::bvh::*;
use crate::com::*;
use crate::exports::*;
use crate::services::*;
use crate::D3D12XRuntime;
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;
use hamlet_spv::emit::GUEST_TABLE_PAGES;
use hamlet_vk::ash::vk;
use hamlet_vk::frame::AbiPushConstants;
use hamlet_vk::{VkConfig, VkContext};
use std::ffi::c_void;
use std::ptr::{null, null_mut};

unsafe fn vfn<F: Copy>(obj: *mut c_void, idx: usize) -> F {
    unsafe {
        let vt = *(obj as *const *const *const ());
        let p = *vt.add(idx);
        assert!(!p.is_null(), "slot {idx} is NULL");
        std::mem::transmute_copy::<*const (), F>(&p)
    }
}

unsafe fn release(p: *mut c_void) -> u32 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(p, 2)(p) }
}

fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn put_f32(b: &mut [u8], off: usize, v: f32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn get_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

fn get_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn put_u24_le(b: &mut [u8], off: usize, v: u32) {
    b[off] = (v & 0xFF) as u8;
    b[off + 1] = ((v >> 8) & 0xFF) as u8;
    b[off + 2] = ((v >> 16) & 0xFF) as u8;
}

/// Encode `[x, y, z]` into 8-byte `Signed22_22_20Fixed11` (`1/2048` quantum).
fn pack_s22_22_20_f11(p: [f32; 3]) -> [u8; 8] {
    let qx = (p[0] * 2048.0).round() as i64;
    let qy = (p[1] * 2048.0).round() as i64;
    let qz = (p[2] * 2048.0).round() as i64;
    let w = ((qx as u64) & ((1u64 << 22) - 1))
        | (((qy as u64) & ((1u64 << 22) - 1)) << 22)
        | (((qz as u64) & ((1u64 << 20) - 1)) << 44);
    w.to_le_bytes()
}

/// Build a raw 56-byte `D3D12_RAYTRACING_GEOMETRY_DESC` for triangles.
fn make_tri_geom_desc_bytes(
    flags: u32,
    xform: u64,
    idx_fmt: u32,
    vtx_fmt: u32,
    idx_cnt: u32,
    vtx_cnt: u32,
    ib: u64,
    vb: u64,
    stride: u64,
) -> [u8; GEOMETRY_DESC_SIZE] {
    let mut g = [0u8; GEOMETRY_DESC_SIZE];
    put_u32(&mut g, 0, RAYTRACING_GEOMETRY_TYPE_TRIANGLES);
    put_u32(&mut g, 4, flags);
    put_u64(&mut g, 8, xform);
    put_u32(&mut g, 16, idx_fmt);
    put_u32(&mut g, 20, vtx_fmt);
    put_u32(&mut g, 24, idx_cnt);
    put_u32(&mut g, 28, vtx_cnt);
    put_u64(&mut g, 32, ib);
    put_u64(&mut g, 40, vb);
    put_u64(&mut g, 48, stride);
    g
}

fn make_aabb_geom_desc_bytes(flags: u32, count: u64) -> [u8; GEOMETRY_DESC_SIZE] {
    let mut g = [0u8; GEOMETRY_DESC_SIZE];
    put_u32(&mut g, 0, 1); // D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS
    put_u32(&mut g, 4, flags);
    put_u64(&mut g, 8, count);
    g
}

/// Compute `hdr[+0x38]` (`parents_off`) matching the exact RDNA shader formula so that
/// `parent_pointer_byte_offset(int_off_ptr, leaf_off, parents_off) == 0x40`.
fn compute_parents_off(leaf_off: u32, int_off: u32) -> u32 {
    let leaf_chunk = leaf_off >> 6;
    let int_chunk = int_off >> 6;
    let delta_chunks = int_chunk.wrapping_sub(leaf_chunk);
    // We want: ((int_chunk - (leaf_chunk - (parents_off >> 2))) << 2) == 0x40
    // => (delta_chunks + (parents_off >> 2)) << 2 == 0x40
    // => parents_off == 0x40 - (delta_chunks << 2) (wrapping u32!)
    0x40u32.wrapping_sub(delta_chunks << 2)
}

#[test]
fn b2_prebuild_tlas_and_blas_sizing() {
    let _serial = crate::tests::global_runtime_tests();

    // 1. TLAS sizing across real title instance counts (0, 1, 64, 3072, 32768).
    let mut prev_res = 0u64;
    for &n in &[0u32, 1, 64, 256, 3072, 32768] {
        let inp = BuildRaytracingInputsPrefix {
            as_type: RAYTRACING_AS_TYPE_TOP_LEVEL,
            flags: 0,
            num_descs: n,
            descs_layout: 0,
            p_descs: null(),
        };
        let mut info = RaytracingPrebuildInfo::default();
        unsafe { write_real_prebuild_info(&inp, null(), &mut info) };
        assert_eq!(info.result_data_max_size_in_bytes & 255, 0, "TLAS {n} result 256B aligned");
        assert_eq!(info.scratch_data_size_in_bytes & 255, 0, "TLAS {n} scratch 256B aligned");
        assert_eq!(info.update_scratch_data_size_in_bytes, 0, "TLAS {n} no ALLOW_UPDATE");
        assert!(info.result_data_max_size_in_bytes >= 512 + 288 * n as u64);
        assert!(info.result_data_max_size_in_bytes >= prev_res);
        prev_res = info.result_data_max_size_in_bytes;

        // With ALLOW_UPDATE (0x1), update scratch becomes non-zero and 256B-aligned.
        let inp_upd = BuildRaytracingInputsPrefix { flags: 0x1, ..inp };
        let mut info_upd = RaytracingPrebuildInfo::default();
        unsafe { write_real_prebuild_info(&inp_upd, null(), &mut info_upd) };
        assert!(info_upd.update_scratch_data_size_in_bytes >= 512);
        assert_eq!(info_upd.update_scratch_data_size_in_bytes & 255, 0);
    }

    // 2. BLAS multi-geometry array (R16_UINT=57, R16_TYPELESS=53, R32_UINT=42, non-indexed=0, AABB).
    let geoms = [
        make_tri_geom_desc_bytes(1, 0, 57, 6, 300, 120, 0x1000, 0x2000, 12),   // 100 tris
        make_tri_geom_desc_bytes(1, 0, 53, 16, 600, 250, 0x3000, 0x4000, 8),   // 200 tris
        make_tri_geom_desc_bytes(0, 0, 42, 6, 90, 50, 0x5000, 0x6000, 12),     // 30 tris
        make_tri_geom_desc_bytes(1, 0, 0, 6, 0, 60, 0, 0x7000, 12),            // 20 tris
        make_aabb_geom_desc_bytes(1, 50),                                      // 50 AABBs
    ];
    let total_prims = 100u64 + 200 + 30 + 20 + 50; // 400
    let inp_arr = BuildRaytracingInputsPrefix {
        as_type: RAYTRACING_AS_TYPE_BOTTOM_LEVEL,
        flags: 0x0B, // ALLOW_UPDATE | PREFER_FAST_TRACE | MINIMIZE_MEMORY
        num_descs: geoms.len() as u32,
        descs_layout: 0,
        p_descs: geoms.as_ptr() as *const c_void,
    };
    let mut info_arr = RaytracingPrebuildInfo::default();
    unsafe { bvh_builder_get_prebuild_info(null_mut(), &inp_arr as *const _ as _, 0x1234 as _, &mut info_arr as *mut _ as _) };
    assert_eq!(info_arr.result_data_max_size_in_bytes & 255, 0);
    assert_eq!(info_arr.scratch_data_size_in_bytes & 255, 0);
    assert_eq!(info_arr.update_scratch_data_size_in_bytes & 255, 0);
    assert!(info_arr.result_data_max_size_in_bytes >= 512 + 208 * total_prims);
    assert!(info_arr.scratch_data_size_in_bytes >= 512 + 64 * total_prims);
    assert!(info_arr.update_scratch_data_size_in_bytes >= 512 + 32 * total_prims);

    // 3. ARRAY_OF_POINTERS layout yields identical sizing.
    let ptrs: Vec<u64> = geoms.iter().map(|g| g.as_ptr() as u64).collect();
    let inp_ptrs = BuildRaytracingInputsPrefix {
        descs_layout: ELEMENTS_LAYOUT_ARRAY_OF_POINTERS,
        p_descs: ptrs.as_ptr() as *const c_void,
        ..inp_arr
    };
    let mut info_ptrs = RaytracingPrebuildInfo::default();
    unsafe { write_real_prebuild_info(&inp_ptrs, null(), &mut info_ptrs) };
    assert_eq!(info_ptrs.result_data_max_size_in_bytes, info_arr.result_data_max_size_in_bytes);
    assert_eq!(info_ptrs.scratch_data_size_in_bytes, info_arr.scratch_data_size_in_bytes);
    assert_eq!(info_ptrs.update_scratch_data_size_in_bytes, info_arr.update_scratch_data_size_in_bytes);

    // 4. Device vtable slots 102 and 116 agree with XboxBvhBuilder.
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let dev = rt.create_device_com();
    unsafe {
        let mut i102 = RaytracingPrebuildInfo::default();
        let mut i116 = RaytracingPrebuildInfo::default();
        vfn::<unsafe extern "system" fn(*mut c_void, *const c_void, *mut RaytracingPrebuildInfo)>(dev, 102)(
            dev,
            &inp_arr as *const _ as _,
            &mut i102,
        );
        vfn::<unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut RaytracingPrebuildInfo)>(dev, 116)(
            dev,
            &inp_arr as *const _ as _,
            null(),
            &mut i116,
        );
        assert_eq!(i102.result_data_max_size_in_bytes, info_arr.result_data_max_size_in_bytes);
        assert_eq!(i116.result_data_max_size_in_bytes, info_arr.result_data_max_size_in_bytes);
        release(dev);
    }

    // 5. Legacy null-input fallback preserves 64 KiB.
    let mut info_null = RaytracingPrebuildInfo::default();
    unsafe { write_real_prebuild_info(null(), null(), &mut info_null) };
    assert_eq!(info_null.result_data_max_size_in_bytes, 64 * 1024);
    assert_eq!(info_null.scratch_data_size_in_bytes, 64 * 1024);
}

#[test]
fn as_srv_view_dim_11_maps_location_to_guest_va() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let dev = rt.create_device_com();

    // Allocate a 64 KiB backing buffer for a TLAS and a real CBV_SRV_UAV descriptor heap.
    let mut tlas_buf = vec![0u8; 65536];
    let tlas_host = tlas_buf.as_mut_ptr() as u64;

    let hdesc = DescriptorHeapDesc {
        heap_type: 0, // CBV_SRV_UAV
        num_descriptors: 4,
        flags: 1, // SHADER_VISIBLE
        node_mask: 0,
    };
    let g = Guid::default();
    let mut heap = null_mut();

    // D3D12_SHADER_RESOURCE_VIEW_DESC with ViewDimension = 11 (RAYTRACING_ACCELERATION_STRUCTURE),
    // Shader4ComponentMapping = 0x1688, RaytracingAccelerationStructure.Location at +16.
    let mut srv_desc = [0u8; 40];
    put_u32(&mut srv_desc, 0, 0);      // Format = UNKNOWN
    put_u32(&mut srv_desc, 4, 11);     // ViewDimension = RAYTRACING_ACCELERATION_STRUCTURE
    put_u32(&mut srv_desc, 8, 0x1688); // Shader4ComponentMapping
    put_u64(&mut srv_desc, 16, tlas_host);

    let (q0, q1) = unsafe {
        assert_eq!(
            vfn::<unsafe extern "system" fn(*mut c_void, *const DescriptorHeapDesc, *const Guid, *mut *mut c_void) -> HResult>(dev, 14)(
                dev, &hdesc, &g, &mut heap
            ),
            S_OK
        );
        let cpu_start = vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(heap, 9)(heap);
        assert_ne!(cpu_start, 0);

        let create_srv = vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64)>(dev, 18);
        create_srv(dev, null_mut(), srv_desc.as_ptr() as _, cpu_start);

        let slot = std::slice::from_raw_parts(cpu_start as *const u64, 4);
        let res = (slot[0], slot[1]);
        release(heap);
        release(dev);
        res
    };

    let expected_gva = rt.gpu.existing_guest_va(tlas_host).expect("TLAS host must be aliased");
    assert_ne!(expected_gva, 0);
    assert_eq!(q0, expected_gva, "AS SRV q0 must hold TLAS guest VA");
    assert_eq!(q1, 0, "AS SRV q1 must be 0");
}

#[test]
fn f16_conservative_floor_and_ceil_bounds() {
    let samples: &[f32] = &[
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 0.1, -0.1, 1.0001, -1.0001,
        12.805664, -12.805664, 0.6831064, -0.76953125, 5.95752,
        1e-4, -1e-4, 1e-6, -1e-6, 1e-9, -1e-9, 65504.0, -65504.0,
        100000.0, -100000.0, 781.92627, -656.85645,
    ];
    for &v in samples {
        let fl = f16_to_f32(f32_to_f16_floor(v));
        let ce = f16_to_f32(f32_to_f16_ceil(v));
        assert!(fl <= v, "floor({v}) = {fl} > {v}");
        assert!(ce >= v, "ceil({v}) = {ce} < {v}");
    }
}

/// Build a synthetic dehydrated BLAS (`magic=0x81020006`) + geometry buffers matching Run 1:
/// - 3 leaves (`leaf_off = 0x80`, `int_off = 0x140`):
///   - Leaf 0 (`0x80`, ptr `0x10`): paired shared-edge quad in geom 0 (`vtx_fmt=6`), `[0,0,5]-[0,4,5]-[4,0,5]-[4,4,5]`, opaque
///   - Leaf 1 (`0xC0`, ptr `0x18`): single triangle in geom 1 (`vtx_fmt=6`), `z=9`, opaque
///   - Leaf 2 (`0x100`, ptr `0x20`): paired quad in geom 2 (`vtx_fmt=16`, `Signed22_22_20Fixed11`), `[-2,-1,3]..[-1,1,4]`, non-opaque
/// - Interior nodes (`int_off = 0x140`, `total_bytes = 0x200` = 8 chunks):
///   - `0x140` (chunks 5..6, ptr `(5<<3)|5 = 0x2D`): dehydrated `Box32` containing Leaf 0 & Leaf 1
///   - `0x1C0` (chunk 7, ptr `(7<<3)|4 = 0x3C`): dehydrated `Box16` root containing Box32 (`0x2D`) & Leaf 2 (`0x20`)
/// - Plus 64 bytes of `0xA5` guard sentinel past `total_bytes` to detect any OOB write.
fn build_synthetic_dehydrated_blas() -> (Vec<u8>, Vec<CachedGeom>, usize) {
    let leaf_off = 0x80usize;
    let int_off = 0x140usize;
    let total_bytes = 0x200usize;
    let total_chunks = (total_bytes / 64) as u32;
    let nleaf = 3usize;
    let box32_ptr = (5u32 << 3) | 5;
    let root_ptr = (7u32 << 3) | 4;
    let parents_off = compute_parents_off(leaf_off as u32, int_off as u32);

    // Geom 0: f32x3 quad (2 triangles sharing edge v1-v2).
    let g0_verts: [[f32; 3]; 4] = [
        [0.0, 0.0, 5.0],
        [0.0, 4.0, 5.0],
        [4.0, 0.0, 5.0],
        [4.0, 4.0, 5.0],
    ];
    let g0_vb: Vec<u8> = g0_verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    let g0_ib_u16: [u16; 6] = [0, 1, 2, 1, 3, 2];
    let g0_ib: Vec<u8> = g0_ib_u16.iter().flat_map(|i| i.to_le_bytes()).collect();

    // Geom 1: f32x3 single triangle at z = 9 (using idx_fmt = 53 R16_TYPELESS!).
    let g1_verts: [[f32; 3]; 3] = [
        [0.0, 0.0, 9.0],
        [0.0, 2.0, 9.0],
        [2.0, 0.0, 9.0],
    ];
    let g1_vb: Vec<u8> = g1_verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    let g1_ib_u16: [u16; 3] = [0, 1, 2];
    let g1_ib: Vec<u8> = g1_ib_u16.iter().flat_map(|i| i.to_le_bytes()).collect();

    // Geom 2: vtx_fmt=16 (Signed22_22_20Fixed11) paired quad.
    let g2_verts: [[f32; 3]; 4] = [
        [-2.0, -1.0, 3.0],
        [-2.0, 1.0, 3.0],
        [-1.0, -1.0, 4.0],
        [-1.0, 1.0, 4.0],
    ];
    let g2_vb: Vec<u8> = g2_verts.iter().flat_map(|&p| pack_s22_22_20_f11(p)).collect();
    let g2_ib_u16: [u16; 6] = [0, 1, 2, 1, 3, 2];
    let g2_ib: Vec<u8> = g2_ib_u16.iter().flat_map(|i| i.to_le_bytes()).collect();

    let geoms = vec![
        CachedGeom {
            desc: GeomDescSnapshot {
                geom_type: 0, flags: 1, transform_3x4: 0,
                index_format: 57, vertex_format: 6, index_count: 6, vertex_count: 4,
                index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
            },
            ib: g0_ib.into(), vb: g0_vb.into(), stride: 12, xform: None, v16_quant: None, meshlet: None,
        },
        CachedGeom {
            desc: GeomDescSnapshot {
                geom_type: 0, flags: 1, transform_3x4: 0,
                index_format: 53, vertex_format: 6, index_count: 3, vertex_count: 3,
                index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
            },
            ib: g1_ib.into(), vb: g1_vb.into(), stride: 12, xform: None, v16_quant: None, meshlet: None,
        },
        CachedGeom {
            desc: GeomDescSnapshot {
                geom_type: 0, flags: 0, transform_3x4: 0,
                index_format: 57, vertex_format: 16, index_count: 6, vertex_count: 4,
                index_buffer: 0, vertex_buffer: 0, vertex_stride: 8,
            },
            ib: g2_ib.into(), vb: g2_vb.into(), stride: 8, xform: None, v16_quant: None, meshlet: None,
        },
    ];

    let mut buf = vec![0u8; total_bytes + 64];
    buf[total_bytes..].fill(0xA5); // guard sentinel

    // Header [0x00..0x3F]
    put_u32(&mut buf, 0x00, DEHYDRATED_BLAS_MAGIC);
    put_u32(&mut buf, 0x04, total_chunks);
    put_u32(&mut buf, 0x08, 0x1234_5678);
    put_u32(&mut buf, 0x0C, nleaf as u32);
    // Exact root AABB enclosing all 3 geometries: [-2,-1,3] .. [4,4,9]
    for (i, &v) in [-2.0f32, -1.0, 3.0, 4.0, 4.0, 9.0].iter().enumerate() {
        put_f32(&mut buf, 0x10 + i * 4, v);
    }
    put_u32(&mut buf, 0x28, int_off as u32);
    put_u32(&mut buf, 0x30, root_ptr);
    put_u32(&mut buf, 0x34, leaf_off as u32);
    put_u32(&mut buf, 0x38, parents_off);
    put_u32(&mut buf, 0x3C, 0x808C_8F8B); // non-zero pre-call quant word

    // SoA leaf table at leaf_off (3*nleaf geom_idx, nleaf flags, 3*nleaf prim0, 3*nleaf prim1)
    let g_idx = [0u32, 1, 2];
    let l_flg = [0x81u8, 0x01, 0x80];
    let p0 = [0u32, 0, 0];
    let p1 = [1u32, 0x00FF_FFFF, 1];
    for i in 0..nleaf {
        put_u24_le(&mut buf, leaf_off + 3 * i, g_idx[i]);
        buf[leaf_off + 3 * nleaf + i] = l_flg[i];
        put_u24_le(&mut buf, leaf_off + 4 * nleaf + 3 * i, p0[i]);
        put_u24_le(&mut buf, leaf_off + 7 * nleaf + 3 * i, p1[i]);
    }

    // Dehydrated Box32 at 0x140 (children Leaf 0 @ 0x80 -> 0x10, Leaf 1 @ 0xC0 -> 0x18)
    put_u32(&mut buf, 0x140, 0x0200_0000);
    put_u32(&mut buf, 0x144, (2u32 << 3) | 0);
    put_u32(&mut buf, 0x148, (3u32 << 3) | 0);

    // Dehydrated Box16 root at 0x1C0 (children Box32 @ 0x140 -> 0x2D, Leaf 2 @ 0x100 -> 0x20)
    put_u32(&mut buf, 0x1C0, 0x0200_0000);
    put_u32(&mut buf, 0x1C4, box32_ptr);
    put_u32(&mut buf, 0x1C8, (4u32 << 3) | 0);

    (buf, geoms, total_bytes)
}

#[test]
fn b3_rehydrate_box16_box32_paired_and_unpaired_f32x3_and_vtx8() {
    let (mut buf, geoms, total_bytes) = build_synthetic_dehydrated_blas();
    let leaf_off = 0x80u32;
    let parents_off = get_u32(&buf, 0x38);
    let box32_ptr = (5u32 << 3) | 5;
    let root_ptr = (7u32 << 3) | 4;

    let out = rehydrate_blas_slice(&mut buf, &geoms).expect("rehydrate succeeds");
    assert!(!out.already_hydrated);
    assert_eq!(out.total_bytes, total_bytes);
    assert_eq!(out.leaf_count, 3);
    assert_eq!(out.paired_leaves, 2);
    assert_eq!(out.interior_box16, 1);
    assert_eq!(out.interior_box32, 1);
    assert_eq!(out.decode_mode, "s22_22_20_f11");
    assert!(out.aabb_max_err < 1e-4, "aabb_max_err={}", out.aabb_max_err);

    // Header +0x3C cleared to 0.
    assert_eq!(get_u32(&buf, 0x3C), 0);

    // Sentinel guard bytes past total_bytes strictly untouched!
    assert!(buf[total_bytes..].iter().all(|&b| b == 0xA5), "OOB write detected!");

    // Parent pointers: Box32's parent is root_ptr; root's parent is BVH_INVALID_NODE.
    let p_box32 = parent_pointer_byte_offset(box32_ptr, leaf_off, parents_off);
    let p_root = parent_pointer_byte_offset(root_ptr, leaf_off, parents_off);
    assert!(p_box32 >= 0x40 && p_box32 + 4 <= leaf_off as usize);
    assert!(p_root >= 0x40 && p_root + 4 <= leaf_off as usize);
    assert_eq!(get_u32(&buf, p_box32), root_ptr);
    assert_eq!(get_u32(&buf, p_root), BVH_INVALID_NODE);

    // Hydrated Box16 root at 0x1C0: children at +0x00..+0x0F, conservative f16 AABBs at +0x10..+0x3F.
    assert_eq!(get_u32(&buf, 0x1C0), box32_ptr);
    assert_eq!(get_u32(&buf, 0x1C4), (4u32 << 3) | 0);
    assert_eq!(get_u32(&buf, 0x1C8), BVH_INVALID_NODE);
    assert_eq!(get_u32(&buf, 0x1CC), BVH_INVALID_NODE);
    // Child 0 (Box32 enclosing [0,0,5]..[4,4,9]):
    assert!(f16_to_f32(get_u16(&buf, 0x1D0)) <= 0.0);
    assert!(f16_to_f32(get_u16(&buf, 0x1D2)) <= 0.0);
    assert!(f16_to_f32(get_u16(&buf, 0x1D4)) <= 5.0);
    assert!(f16_to_f32(get_u16(&buf, 0x1D6)) >= 4.0);
    assert!(f16_to_f32(get_u16(&buf, 0x1D8)) >= 4.0);
    assert!(f16_to_f32(get_u16(&buf, 0x1DA)) >= 9.0);

    // Hydrated Box32 at 0x140: children at +0x00..+0x0F, exact f32 AABBs at +0x10..+0x6F.
    assert_eq!(get_u32(&buf, 0x140), (2u32 << 3) | 0);
    assert_eq!(get_u32(&buf, 0x144), (3u32 << 3) | 0);
    assert_eq!(get_u32(&buf, 0x148), BVH_INVALID_NODE);
    assert_eq!(get_f32(&buf, 0x150), 0.0);
    assert_eq!(get_f32(&buf, 0x158), 5.0);
    assert_eq!(get_f32(&buf, 0x15C), 4.0);
    assert_eq!(get_f32(&buf, 0x164), 5.0);

    // Hydrated Leaf 0 (paired quad, opaque, geom 0) & Leaf 1 (single tri, opaque, geom 1) & Leaf 2 (non-opaque, geom 2).
    assert_eq!(get_u32(&buf, 0x80 + 0x30), (0 << 8) | 0x81);
    assert_eq!(get_u32(&buf, 0x80 + 0x34), 0);
    assert_eq!(get_u32(&buf, 0x80 + 0x38), 1);
    assert_eq!(get_u32(&buf, 0x80 + 0x3C), 0x0000_0909);

    assert_eq!(get_u32(&buf, 0xC0 + 0x30), (1 << 8) | 0x01);
    assert_eq!(get_u32(&buf, 0xC0 + 0x34), 0);
    assert_eq!(get_u32(&buf, 0xC0 + 0x38), BVH_INVALID_NODE);
    assert_eq!(get_u32(&buf, 0xC0 + 0x3C), 0x0000_0909);

    assert_eq!(get_u32(&buf, 0x100 + 0x30), (2 << 8) | 0x80);
    assert_eq!(get_u32(&buf, 0x100 + 0x34), 0);
    assert_eq!(get_u32(&buf, 0x100 + 0x38), 1);
    assert_eq!(get_u32(&buf, 0x100 + 0x3C), 0x0000_0909);

    // Idempotency: second call is a clean no-op leaving bytes bit-for-bit identical!
    let snap = buf.clone();
    let out2 = rehydrate_blas_slice(&mut buf, &geoms).expect("idempotent second call");
    assert!(out2.already_hydrated);
    assert_eq!(buf, snap);
}

#[test]
fn b3_rehydrate_single_leaf_blas_and_idempotency() {
    // 1-leaf BLAS with int_off == total_bytes (no interior nodes, root_type == 0).
    let verts: [[f32; 3]; 3] = [[0.0, 0.0, 2.0], [0.0, 1.0, 2.0], [1.0, 0.0, 2.0]];
    let vb: Vec<u8> = verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    let ib: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
    let geoms = vec![CachedGeom {
        desc: GeomDescSnapshot {
            geom_type: 0, flags: 1, transform_3x4: 0,
            index_format: 57, vertex_format: 6, index_count: 3, vertex_count: 3,
            index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
        },
        ib: ib.into(), vb: vb.into(), stride: 12, xform: None, v16_quant: None, meshlet: None,
    }];

    let mut buf = vec![0u8; 0x80];
    put_u32(&mut buf, 0x00, DEHYDRATED_BLAS_MAGIC);
    put_u32(&mut buf, 0x04, 2); // 128 B
    put_u32(&mut buf, 0x0C, 1);
    for (i, &v) in [0.0f32, 0.0, 2.0, 1.0, 1.0, 2.0].iter().enumerate() {
        put_f32(&mut buf, 0x10 + i * 4, v);
    }
    put_u32(&mut buf, 0x28, 0x80); // int_off == total_bytes
    put_u32(&mut buf, 0x30, (1u32 << 3) | 0); // leaf 0 at 0x40
    put_u32(&mut buf, 0x34, 0x40);
    put_u32(&mut buf, 0x38, 0x40);
    put_u32(&mut buf, 0x3C, 0x8080_8080);
    put_u24_le(&mut buf, 0x40, 0);
    buf[0x43] = 0x01;
    put_u24_le(&mut buf, 0x44, 0);
    put_u24_le(&mut buf, 0x47, 0x00FF_FFFF);

    let out = rehydrate_blas_slice(&mut buf, &geoms).expect("single-leaf rehydrate");
    assert!(!out.already_hydrated);
    assert_eq!(out.leaf_count, 1);
    assert_eq!(get_u32(&buf, 0x3C), 0);
    assert_eq!(get_u32(&buf, 0x40 + 0x3C), 0x0000_0909);

    let snap = buf.clone();
    let out2 = rehydrate_blas_slice(&mut buf, &geoms).expect("single-leaf idempotent");
    assert!(out2.already_hydrated);
    assert_eq!(buf, snap);
}

#[test]
fn b3_rehydrate_cmdlist_order_reset_and_morton64() {
    let _serial = crate::tests::global_runtime_tests();

    // Test Set64BitMortonCodes tracking.
    unsafe {
        bvh_builder_set_64bit_morton_codes(null_mut(), 1);
        assert!(morton_64_enabled());
        bvh_builder_set_64bit_morton_codes(null_mut(), 0);
        assert!(!morton_64_enabled());
    }

    // Create device, queue, allocator, command list on the global runtime (same runtime XboxBvhBuilder uses).
    let mut dev = null_mut();
    unsafe {
        assert_eq!(d3d12_create_device(null_mut(), 0, null(), &mut dev), S_OK);
        let qdesc = [0u32; 4];
        let mut queue = null_mut();
        let mut alloc = null_mut();
        let mut cl = null_mut();
        let g = Guid::default();
        assert_eq!(
            vfn::<unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult>(dev, 8)(
                dev, qdesc.as_ptr() as _, &g, &mut queue
            ),
            S_OK
        );
        assert_eq!(
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult>(dev, 9)(
                dev, 0, &g, &mut alloc
            ),
            S_OK
        );
        assert_eq!(
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult>(dev, 12)(
                dev, 0, 0, alloc, null_mut(), &g, &mut cl
            ),
            S_OK
        );

        let (mut blas_buf, geoms, total_bytes) = build_synthetic_dehydrated_blas();
        let geom_descs: Vec<[u8; GEOMETRY_DESC_SIZE]> = geoms
            .iter()
            .map(|g| {
                make_tri_geom_desc_bytes(
                    g.desc.flags,
                    0,
                    g.desc.index_format,
                    g.desc.vertex_format,
                    g.desc.index_count,
                    g.desc.vertex_count,
                    g.ib.as_ptr() as u64,
                    g.vb.as_ptr() as u64,
                    g.desc.vertex_stride,
                )
            })
            .collect();

        // 48-byte D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC
        let mut desc48 = [0u8; 48];
        let blas_va = blas_buf.as_mut_ptr() as u64;
        put_u64(&mut desc48, 0, blas_va);
        put_u32(&mut desc48, 8, RAYTRACING_AS_TYPE_BOTTOM_LEVEL);
        put_u32(&mut desc48, 12, 0x14);
        put_u32(&mut desc48, 16, geom_descs.len() as u32);
        put_u32(&mut desc48, 20, 0);
        put_u64(&mut desc48, 24, geom_descs.as_ptr() as u64);
        put_u64(&mut desc48, 32, blas_va);
        let cpu_ptrs = [blas_va];

        // 1. Record Rehydrate -> must NOT mutate buffer yet!
        assert_eq!(
            bvh_builder_rehydrate_batched_2x(null_mut(), cl, 1, desc48.as_ptr() as _, cpu_ptrs.as_ptr()),
            S_OK
        );
        assert_eq!(get_u32(&blas_buf, 0x3C), 0x808C_8F8B, "must not run at record time");

        // 2. Reset command list -> cancels unexecuted Rehydrate!
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(cl, 9)(cl), S_OK); // Close
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(cl, 10)(cl, alloc, null_mut()), S_OK); // Reset
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(cl, 9)(cl), S_OK); // Close empty
        let lists = [cl];
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(queue, 10)(queue, 1, lists.as_ptr());
        assert_eq!(get_u32(&blas_buf, 0x3C), 0x808C_8F8B, "Reset must discard unexecuted Rehydrate");

        // 3. Re-record Rehydrate + CopyAS, Close, and ExecuteCommandLists -> both execute in order!
        let mut copy_dst = vec![0u8; total_bytes];
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(cl, 10)(cl, alloc, null_mut()), S_OK);
        assert_eq!(
            bvh_builder_rehydrate_batched_2x(null_mut(), cl, 1, desc48.as_ptr() as _, cpu_ptrs.as_ptr()),
            S_OK
        );
        bvh_builder_copy_as(null_mut(), cl, copy_dst.as_mut_ptr() as u64, blas_va, 0);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(cl, 9)(cl), S_OK);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(queue, 10)(queue, 1, lists.as_ptr());

        assert_eq!(get_u32(&blas_buf, 0x3C), 0, "Rehydrate ran at ExecuteCommandLists");
        assert_eq!(get_u32(&blas_buf, 0x80 + 0x3C), 0x0000_0909);
        assert_eq!(&copy_dst[..total_bytes], &blas_buf[..total_bytes], "CopyAS cloned hydrated BLAS");

        release(cl);
        release(alloc);
        release(queue);
        release(dev);
    }
}

/// Live RX 7800 XT (VVL + SyncVal) verification: rehydrate a dehydrated BLAS via
/// `rehydrate_blas_slice`, upload it into the guest page table, and trace rays through the
/// hydrated Box16 root, Box32 child, paired Triangle subtype 0, paired Triangle subtype 1,
/// and single Triangle leaf using compiled RDNA 2 `BvhIntersectRay`!
#[test]
fn b3_rehydrated_blas_live_gpu_bvh_intersect_ray() {
    const GUEST_BASE: u64 = 0x0200_0000;

    let (mut blas_buf, geoms, total_bytes) = build_synthetic_dehydrated_blas();
    let out = rehydrate_blas_slice(&mut blas_buf, &geoms).expect("rehydrate for GPU test");
    assert!(!out.already_hydrated);
    let root_ptr = out.root_ptr; // Box16 at 0x1C0
    let box32_ptr = (5u32 << 3) | 5;
    let leaf0_t0 = (2u32 << 3) | 0;
    let leaf0_t1 = (2u32 << 3) | 1;
    let leaf1_t0 = (3u32 << 3) | 0;

    // Minimal 1-instruction RDNA 2 BvhIntersectRay compute kernel (same ABI as p3m10_tests).
    let mut a = RdnaAssembler::new();
    a.vop2(VectorAlu2Op::LshlrevB32, 1, Operand::InlineInt(6), 0);
    a.global_mem(GlobalMemOp::LoadDwordx4, 10, 1, 0, Some(4), 0);
    a.global_mem(GlobalMemOp::LoadDwordx4, 14, 1, 0, Some(4), 16);
    a.global_mem(GlobalMemOp::LoadDwordx4, 18, 1, 0, Some(4), 32);
    a.inst(Inst::Mimg(MimgInst {
        op: MimgOp::BvhIntersectRay,
        vdata: 24,
        vaddr: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 0],
        nsa_dwords: 3,
        srsrc: 0,
        ssamp: 0,
        dmask: 0xF,
        dim: MimgDim::D1,
        unrm: true,
        glc: false,
        slc: false,
        dlc: false,
        r128: true,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    }));
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(4), 0);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 24, Some(6), 0);
    a.s_endpgm();
    let words = a.finish();

    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0xC0 << 12, (8 << 1) | (1 << 7), true)),
        use_page_table: true,
        local_size: [8, 1, 1],
        // Test constructs a manual legacy 64 KiB page table (`pt_buf`).
        sparse_va: Some(false),
        ..Default::default()
    };
    let compiled = hamlet_spv::compile_rdna_to_spirv(&words, &opts).expect("compile");
    hamlet_spv::validate_spirv(&compiled.spirv).expect("spirv-val");

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-M6P3M15A-Rehydrate".into(),
        ..Default::default()
    })
    .expect("Vulkan context");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;

    let pt_bytes = ((GUEST_TABLE_PAGES as usize + 2) * 8) as u64;
    let page_bytes = 65536u64;
    let mut out_lanes = vec![[0u32; 4]; 8];

    unsafe {
        let mk_buf = |size: u64| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            let reqs = d.get_buffer_memory_requirements(buf);
            let ty = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(ty)
                        .push_next(&mut flags),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
            let bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            (buf, mem, ptr, bda)
        };

        let (pt_buf, pt_mem, pt_ptr, pt_bda) = mk_buf(pt_bytes);
        let (zero_buf, zero_mem, zero_ptr, zero_bda) = mk_buf(page_bytes);
        let (data_buf, data_mem, data_ptr, data_bda) = mk_buf(page_bytes);

        std::ptr::write_bytes(zero_ptr, 0, page_bytes as usize);
        std::ptr::write_bytes(data_ptr, 0, page_bytes as usize);

        let pt_slice = std::slice::from_raw_parts_mut(pt_ptr as *mut u64, GUEST_TABLE_PAGES as usize + 2);
        pt_slice.fill(zero_bda);
        pt_slice[(GUEST_BASE >> 16) as usize] = data_bda;

        // Copy rehydrated BLAS straight to offset 0 of GUEST_BASE.
        std::ptr::copy_nonoverlapping(blas_buf.as_ptr(), data_ptr, total_bytes);

        let page_u32 = std::slice::from_raw_parts_mut(data_ptr as *mut u32, (page_bytes / 4) as usize);
        let in_off = 0x1000usize;
        let out_off = 0x2000usize;
        let fill_ray = |page: &mut [u32], lane: usize, nptr: u32, origin: [f32; 3], dir: [f32; 3]| {
            let inv = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
            let mut i = (in_off + lane * 64) / 4;
            page[i] = nptr;
            page[i + 1] = 100.0f32.to_bits();
            i += 2;
            for v in origin.into_iter().chain(dir).chain(inv) {
                page[i] = v.to_bits();
                i += 1;
            }
        };

        // Lane 0: Rehydrated Box16 root hit on Box32 branch only
        fill_ray(page_u32, 0, root_ptr, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
        // Lane 1: Rehydrated Box32 child hit -> sorted [leaf0_t0 (z=5), leaf1_t0 (z=9), inv, inv]
        fill_ray(page_u32, 1, box32_ptr, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
        // Lane 2: Rehydrated Leaf 0 subtype 0 hit at (1,1,5) -> t = 5.0
        fill_ray(page_u32, 2, leaf0_t0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 3: Rehydrated Leaf 0 subtype 1 (paired tri1!) hit at (3,3,5) -> t = 5.0
        fill_ray(page_u32, 3, leaf0_t1, [3.0, 3.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 4: Rehydrated Leaf 0 subtype 0 miss at (3,3,5)
        fill_ray(page_u32, 4, leaf0_t0, [3.0, 3.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 5: Rehydrated Leaf 1 (single tri at z=9) hit at (0.5,0.5,9) -> t = 9.0
        fill_ray(page_u32, 5, leaf1_t0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
        // Lane 6: Rehydrated Box16 root hit on vtx_fmt=16 Leaf 2 branch at (-1.6, -0.2, 0) -> [leaf2, inv, inv, inv]
        fill_ray(page_u32, 6, root_ptr, [-1.6, -0.2, 0.0], [0.0, 0.0, 1.0]);
        // Lane 7: Rehydrated Leaf 2 (vtx_fmt=16 paired quad!) hit at (-1.6, -0.2, 3.4) -> t = 3.4
        fill_ray(page_u32, 7, (4u32 << 3) | 0, [-1.6, -0.2, 0.0], [0.0, 0.0, 1.0]);

        let pc = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(112)];
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None)
            .unwrap();
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&compiled.spirv), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                None,
            )
            .map_err(|e| e.1)
            .expect("compute pipeline")[0];

        let cp = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();

        let in_va = GUEST_BASE + in_off as u64;
        let out_va = GUEST_BASE + out_off as u64;
        let mut abi = AbiPushConstants { page_table_bda: pt_bda, ..Default::default() };
        abi.user_sgprs[..8].copy_from_slice(&[
            (GUEST_BASE >> 8) as u32,
            0x8000_0000,
            0xFFFF_FFFF,
            0x8900_03FF,
            in_va as u32,
            (in_va >> 32) as u32,
            out_va as u32,
            (out_va >> 32) as u32,
        ]);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, abi.as_bytes());
        d.cmd_dispatch(cmd, 1, 1, 1);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        d.end_command_buffer(cmd).unwrap();

        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();

        let out_ptr = (data_ptr as *const u32).add(out_off / 4);
        for (lane, dst) in out_lanes.iter_mut().enumerate() {
            for k in 0..4 {
                dst[k] = out_ptr.add(lane * 4 + k).read_volatile();
            }
        }

        d.destroy_command_pool(cp, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        for (buf, mem) in [(data_buf, data_mem), (zero_buf, zero_mem), (pt_buf, pt_mem)] {
            d.unmap_memory(mem);
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
    }

    assert_eq!((validation.error_count(), validation.warning_count()), (0, 0), "VVL/SyncVal clean");
    assert_eq!(out_lanes[0], [box32_ptr, BVH_INVALID_NODE, BVH_INVALID_NODE, BVH_INVALID_NODE], "Box16 root -> Box32");
    assert_eq!(out_lanes[1], [leaf0_t0, leaf1_t0, BVH_INVALID_NODE, BVH_INVALID_NODE], "Box32 -> sorted leaves");

    let [tn, td, _, _] = out_lanes[2].map(f32::from_bits);
    assert!(td > 0.0 && (tn / td - 5.0).abs() < 1e-4, "rehydrated leaf0 tri0 hit t={}", tn / td);

    let [tn, td, _, _] = out_lanes[3].map(f32::from_bits);
    assert!(td > 0.0 && (tn / td - 5.0).abs() < 1e-4, "rehydrated leaf0 paired tri1 hit t={}", tn / td);

    assert_eq!(out_lanes[4], [0x7F80_0000, 0x3F80_0000, 0, 0], "rehydrated leaf0 tri0 miss");

    let [tn, td, _, _] = out_lanes[5].map(f32::from_bits);
    assert!(td > 0.0 && (tn / td - 9.0).abs() < 1e-4, "rehydrated leaf1 single tri hit t={}", tn / td);

    assert_eq!(out_lanes[6], [(4u32 << 3) | 0, BVH_INVALID_NODE, BVH_INVALID_NODE, BVH_INVALID_NODE], "Box16 root -> vtx8 leaf2");

    let [tn, td, _, _] = out_lanes[7].map(f32::from_bits);
    assert!(td > 0.0 && (tn / td - 3.4).abs() < 1e-3, "rehydrated vtx8 leaf2 tri0 hit t={}", tn / td);
}
