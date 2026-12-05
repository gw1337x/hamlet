//! Milestone 6 Phase 3M-15B unit and live RX 7800 XT (VVL + SyncVal) GPU tests:
//! - Target 1: `idx_fmt == 53` multi-meshlet IB decoding, `vtx_fmt == 16` `U24/U24/U16` UNORM
//!   `[vb - 0x24 .. vb)` quantization header decoding + `Transform3x4`, and level-by-level SoA
//!   dehydrated interior node unpacking (both standard `depth = 3` and deep `depth = 8` trailer
//!   overflow before `total_bytes`).
//! - Target 2: `build_blas_bytes` (paired/unpaired triangles, `vtx_fmt=6`/`16`, `idx_fmt=53`/`57`/`0`,
//!   degenerate filtering, prebuild upper-bound compliance), `build_tlas_bytes` + `invert_transform_3x4`
//!   (rotated/scaled & translation-only 128B InstanceNodes, bit-31 flag, `InstanceIndex`, `tlas_parent_ptr`,
//!   empty TLAS), and `BuildRaytracingAccelerationStructureBatched2X` command-list order, `Reset()`
//!   cancellation, `PERFORM_UPDATE` (`0x20`), and `PostbuildInfoDescs` writeback.
//! - Target 3: Live RX 7800 XT (VVL + SyncVal) `Bvh64IntersectRay` traversal through built TLAS ->
//!   rotated/scaled/translated 128B InstanceNode -> `WorldToObject` -> built BLAS `Box32` -> Triangle!

use crate::bvh::{
    BUILT_AS_MAGIC, BUILD_FLAG_PERFORM_UPDATE, BVH_INVALID_NODE, CachedGeom, DEHYDRATED_BLAS_MAGIC,
    GeomDescSnapshot, MeshletIbTable, ResolvedInstance, V16QuantHeader, build_blas_bytes,
    build_tlas_bytes, f16_to_f32, invert_transform_3x4, parent_pointer_byte_offset,
    rehydrate_blas_slice_with_trailer,
};
use crate::com::{BuildRaytracingInputsPrefix, Guid, HResult, S_OK};
use crate::exports::{
    bvh_builder_build_batched_2x, d3d12_create_device,
};
use crate::services::{
    GEOMETRY_DESC_SIZE, RAYTRACING_AS_TYPE_BOTTOM_LEVEL,
    RAYTRACING_AS_TYPE_TOP_LEVEL, RAYTRACING_GEOMETRY_TYPE_TRIANGLES, raytracing_prebuild_info,
};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{GlobalMemOp, Inst, MimgDim, MimgInst, MimgOp, Operand, VectorAlu2Op};
use hamlet_spv::emit::GUEST_TABLE_PAGES;
use hamlet_vk::ash::vk;
use hamlet_vk::frame::AbiPushConstants;
use hamlet_vk::{VkConfig, VkContext};
use std::ffi::c_void;
use std::ptr::{null, null_mut};

#[inline]
fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u24_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off] = (v & 0xFF) as u8;
    buf[off + 1] = ((v >> 8) & 0xFF) as u8;
    buf[off + 2] = ((v >> 16) & 0xFF) as u8;
}
#[inline]
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_f32(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn get_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
}
#[inline]
fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}
#[inline]
fn get_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

unsafe fn vfn<F: Copy>(this: *mut c_void, slot: usize) -> F {
    unsafe {
        let vt = *(this as *const *const *const c_void);
        let fp = *vt.add(slot);
        std::mem::transmute_copy(&fp)
    }
}

unsafe fn release(this: *mut c_void) {
    if !this.is_null() {
        unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u32>(this, 2)(this) };
    }
}

/// Build an exact 36-byte `[vb - 0x24 .. vb)` `vtx_fmt == 16` quantization prefix.
fn make_v16_prefix36(orig: [f32; 3], scale: [f32; 3], meta: u32) -> [u8; 36] {
    let mut pre = [0u8; 36];
    put_u32(&mut pre, 0, 0x0000_0200);
    put_f32(&mut pre, 4, orig[0]);
    put_f32(&mut pre, 8, orig[1]);
    put_f32(&mut pre, 12, orig[2]);
    put_u32(&mut pre, 16, meta);
    put_f32(&mut pre, 20, scale[0]);
    put_f32(&mut pre, 24, scale[1]);
    put_f32(&mut pre, 28, scale[2]);
    put_u32(&mut pre, 32, 0x4080_0000); // 4.0f
    pre
}

/// Pack a vertex `p` into 8-byte `U24/U24/U16` UNORM relative to `q`.
fn pack_v16_vertex(p: [f32; 3], q: V16QuantHeader) -> [u8; 8] {
    let q0 = if q.scale[0] > 0.0 {
        (((p[0] - q.orig[0]) / q.scale[0]).round().clamp(0.0, 16_777_215.0)) as u32
    } else {
        0
    };
    let q1 = if q.scale[1] > 0.0 {
        (((p[1] - q.orig[1]) / q.scale[1]).round().clamp(0.0, 16_777_215.0)) as u32
    } else {
        0
    };
    let q2 = if q.scale[2] > 0.0 {
        (((p[2] - q.orig[2]) / q.scale[2]).round().clamp(0.0, 65_535.0)) as u32
    } else {
        0
    };
    let dw0 = (q0 << 8) | (q1 & 0xFF);
    let dw1 = (q2 << 16) | ((q1 >> 8) & 0xFFFF);
    let mut out = [0u8; 8];
    put_u32(&mut out, 0, dw0);
    put_u32(&mut out, 4, dw1);
    out
}

/// Build an exact `idx_fmt == 53` meshlet/cluster index buffer from per-meshlet `(local_tris, remap)`.
fn make_meshlet_ib(meshlets: &[(&[[u8; 3]], &[u16])]) -> Vec<u8> {
    let num_m = meshlets.len() as u32;
    let total_tris: u32 = meshlets.iter().map(|(t, _)| t.len() as u32).sum();
    let total_mverts: u32 = meshlets.iter().map(|(_, v)| v.len() as u32).sum();
    let total_bytes = 12 + (num_m as usize) * 16 + (total_tris as usize) * 4 + (total_mverts as usize) * 2;
    let mut ib = vec![0u8; total_bytes];
    put_u32(&mut ib, 0, 0x8000_0000 | num_m);
    put_u32(&mut ib, 4, total_tris);
    put_u32(&mut ib, 8, total_mverts);

    let mut cur_tri = 0u32;
    let mut cur_vert = 0u32;
    let tris_off = 12 + (num_m as usize) * 16;
    let vremap_off = tris_off + (total_tris as usize) * 4;

    for (mi, (tris, remap)) in meshlets.iter().enumerate() {
        let doff = 12 + mi * 16;
        put_u32(&mut ib, doff, 0x3F80_0000);
        put_u32(&mut ib, doff + 4, ((cur_tri & 0xFFFF) << 16) | (cur_vert & 0xFFFF));
        put_u32(&mut ib, doff + 8, 0);
        put_u32(&mut ib, doff + 12, 0);
        for &[a, b, c] in *tris {
            let packed = (a as u32 & 0x7F) | ((b as u32 & 0x7F) << 7) | ((c as u32 & 0x7F) << 14);
            put_u32(&mut ib, tris_off + (cur_tri as usize) * 4, packed);
            cur_tri += 1;
        }
        for &gv in *remap {
            put_u16(&mut ib, vremap_off + (cur_vert as usize) * 2, gv);
            cur_vert += 1;
        }
    }
    ib
}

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

// ---------------------------------------------------------------------------------------------
// Test 1: idx_fmt=53 multi-meshlet IB & vtx_fmt=16 U24/U24/U16 quantization header
// ---------------------------------------------------------------------------------------------

#[test]
fn t1_meshlet_ib_multi_meshlet_and_v16_quant_header() {
    // 1. Multi-meshlet IB: 2 meshlets (5 tris, 8 local verts -> 80 bytes > index_count*2 = 30 bytes).
    let ib = make_meshlet_ib(&[
        (&[[0, 1, 2], [1, 3, 2]], &[10, 11, 12, 13]),
        (&[[0, 2, 1], [1, 2, 3], [0, 3, 1]], &[200, 300, 400, 500]),
    ]);
    assert_eq!(ib.len(), 80);
    assert_eq!(MeshletIbTable::required_bytes_from_hdr12(&ib[..12]), Some(80));
    let tbl = MeshletIbTable::parse(&ib).expect("parse multi-meshlet IB");
    assert_eq!(tbl.num_meshlets, 2);
    assert_eq!(tbl.total_tris, 5);
    assert_eq!(tbl.total_mverts, 8);
    assert_eq!(tbl.tri_indices(&ib, 0), Some([10, 11, 12]));
    assert_eq!(tbl.tri_indices(&ib, 1), Some([11, 13, 12]));
    assert_eq!(tbl.tri_indices(&ib, 2), Some([200, 400, 300]));
    assert_eq!(tbl.tri_indices(&ib, 3), Some([300, 400, 500]));
    assert_eq!(tbl.tri_indices(&ib, 4), Some([200, 500, 300]));
    assert_eq!(tbl.tri_indices(&ib, 5), None);

    // Non-meshlet raw u16 IB (no bit 31 magic) returns None.
    assert!(MeshletIbTable::required_bytes_from_hdr12(&[0u8; 12]).is_none());

    // 2. vtx_fmt=16 quantization header: verify both synthetic & exact Run 1 3x3 quad bytes!
    let q = V16QuantHeader {
        orig: [-1.5, 0.0, 0.0],
        scale: [3.0 / 16_777_215.0, 3.0 / 16_777_215.0, 1e-17],
    };
    let pre = make_v16_prefix36(q.orig, q.scale, 2);
    let parsed = V16QuantHeader::parse_prefix36(&pre).expect("parse v16 prefix36");
    assert_eq!(parsed, q);

    // Reject corrupted tag or tail.
    let mut bad_tag = pre;
    put_u32(&mut bad_tag, 0, 0xDEAD_BEEF);
    assert!(V16QuantHeader::parse_prefix36(&bad_tag).is_none());
    let mut bad_tail = pre;
    put_u32(&mut bad_tail, 32, 0x3F80_0000);
    assert!(V16QuantHeader::parse_prefix36(&bad_tail).is_none());

    // Decode exact 4 corners of the 3x3 quad from [-1.5, 0, 0] to [+1.5, +3.0, 0].
    let corners = [
        [-1.5, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [1.5, 3.0, 0.0],
        [-1.5, 3.0, 0.0],
    ];
    let vb: Vec<u8> = corners.iter().flat_map(|&p| pack_v16_vertex(p, q)).collect();
    // Apply a 90-degree Z rotation + translation (10, 20, 5): (x, y, z) -> (-y + 10, x + 20, z + 5)
    let xform = [
        0.0, -1.0, 0.0, 10.0,
        1.0,  0.0, 0.0, 20.0,
        0.0,  0.0, 1.0,  5.0,
    ];
    let geom = CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            flags: 1,
            transform_3x4: 0,
            index_format: 53,
            vertex_format: 16,
            index_count: 6,
            vertex_count: 4,
            index_buffer: 0,
            vertex_buffer: 0,
            vertex_stride: 0x8008,
        },
        make_meshlet_ib(&[(&[[0, 1, 2], [0, 2, 3]], &[0, 1, 2, 3])]),
        vb,
        8,
        Some(xform),
        Some(q),
    );
    assert_eq!(geom.prim_count(), 2);
    assert_eq!(geom.tri_indices(0), Some([0, 1, 2]));
    assert_eq!(geom.tri_indices(1), Some([0, 2, 3]));
    for (vi, &[cx, cy, cz]) in corners.iter().enumerate() {
        let got = geom.vertex_pos(vi as u32, crate::bvh::Vtx8Mode::U24U24U16InAabb, [0.0; 6]).unwrap();
        let want = [-cy + 10.0, cx + 20.0, cz + 5.0];
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 1e-5, "v{vi}[{c}]: got={} want={}", got[c], want[c]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Test 2: Level-by-level SoA Rehydrate (depth=3 standard & depth=8 overflow before total_bytes)
// ---------------------------------------------------------------------------------------------

#[test]
fn t1_rehydrate_level_soa_depth3_and_deep_depth8_overflow() {
    // --- Sub-case A: depth = 3 with vtx_fmt=16 + idx_fmt=53 + Transform3x4 + SoA bands ---
    // 6 paired quad leaves at x = [0..1], [2..3], [4..5], [6..7], [8..9], [10..11], y=[0..1], z=2.
    let q = V16QuantHeader {
        orig: [0.0, 0.0, 0.0],
        scale: [12.0 / 16_777_215.0, 4.0 / 16_777_215.0, 4.0 / 65_535.0],
    };
    let mut vb = Vec::new();
    let mut tris = Vec::new();
    let mut remap = Vec::new();
    for qi in 0..6u16 {
        let x0 = (qi as f32) * 2.0;
        let base = (qi * 4) as u8;
        for &[dx, dy] in &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            vb.extend_from_slice(&pack_v16_vertex([x0 + dx, dy, 2.0], q));
        }
        tris.push([base, base + 1, base + 2]);
        tris.push([base + 1, base + 3, base + 2]);
        for k in 0..4u16 {
            remap.push(qi * 4 + k);
        }
    }
    let ib = make_meshlet_ib(&[(&tris, &remap)]);
    let xform = [
        1.0, 0.0, 0.0, 10.0, // translate +10 in X -> x in [10..21]
        0.0, 1.0, 0.0, -5.0, // translate -5 in Y -> y in [-5..-4]
        0.0, 0.0, 1.0,  3.0, // translate +3 in Z -> z = 5
    ];
    let geoms = vec![CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            flags: 1,
            transform_3x4: 0,
            index_format: 53,
            vertex_format: 16,
            index_count: (tris.len() * 3) as u32,
            vertex_count: 24,
            index_buffer: 0,
            vertex_buffer: 0,
            vertex_stride: 8,
        },
        ib,
        vb,
        8,
        Some(xform),
        Some(q),
    )];

    // Layout:
    //   [0x000..0x040): header
    //   [0x040..0x080): parent table (16 dwords, plenty for 5 chunks)
    //   [0x080..0x200): 6 leaves (6 * 64B = 0x180)
    //   [0x200..0x340): interior SoA (5 chunks = 0x140):
    //     lvl 0 (bottom): Box32 band [0x00..0x100) (2 nodes: node0 @0x200 has 3 leaves, node1 @0x280 has 3 leaves), Box16 band empty [0x100..0x100)
    //     lvl 1 (root):   Box32 band empty [0x100..0x100), Box16 band [0x100..0x140) (1 root @0x300 with 2 Box32 children)
    let nleaf = 6usize;
    let leaf_off = 0x80usize;
    let int_off = 0x200usize;
    let total_bytes = 0x340usize;
    let parents_off = crate::bvh::compute_parents_base_off(leaf_off as u32, int_off as u32);
    let leaf_ptr = |i: usize| -> u32 { ((((leaf_off + i * 64) >> 6) as u32) << 3) | 0 };
    let box32_0 = (((0x200usize >> 6) as u32) << 3) | 5;
    let box32_1 = (((0x280usize >> 6) as u32) << 3) | 5;
    let root_ptr = (((0x300usize >> 6) as u32) << 3) | 4;

    let mut buf = vec![0u8; total_bytes + 32];
    buf[total_bytes..].fill(0xCC); // guard sentinel
    put_u32(&mut buf, 0x00, DEHYDRATED_BLAS_MAGIC);
    put_u32(&mut buf, 0x04, (total_bytes / 64) as u32);
    put_u32(&mut buf, 0x0C, nleaf as u32);
    for (i, &v) in [10.0f32, -5.0, 5.0, 21.0, -4.0, 5.0].iter().enumerate() {
        put_f32(&mut buf, 0x10 + i * 4, v);
    }
    put_u32(&mut buf, 0x28, int_off as u32);
    put_u32(&mut buf, 0x30, root_ptr);
    put_u32(&mut buf, 0x34, leaf_off as u32);
    put_u32(&mut buf, 0x38, parents_off);
    put_u32(&mut buf, 0x3C, 0x8080_8080);

    // SoA leaf table at leaf_off
    for i in 0..nleaf {
        put_u24_le(&mut buf, leaf_off + 3 * i, 0);
        buf[leaf_off + 3 * nleaf + i] = 0x81; // paired + opaque
        put_u24_le(&mut buf, leaf_off + 4 * nleaf + 3 * i, (i * 2) as u32);
        put_u24_le(&mut buf, leaf_off + 7 * nleaf + 3 * i, (i * 2 + 1) as u32);
    }

    // Level 0 Box32 band at 0x200 (2 nodes, variable-length SoA: 2 headers + 3 + 3 = 6 child ptrs!)
    put_u32(&mut buf, 0x200, 3u32 << 24);
    put_u32(&mut buf, 0x204, 3u32 << 24);
    put_u32(&mut buf, 0x208, leaf_ptr(0));
    put_u32(&mut buf, 0x20C, leaf_ptr(1));
    put_u32(&mut buf, 0x210, leaf_ptr(2));
    put_u32(&mut buf, 0x214, leaf_ptr(3));
    put_u32(&mut buf, 0x218, leaf_ptr(4));
    put_u32(&mut buf, 0x21C, leaf_ptr(5));

    // Level 1 Box16 root band at 0x300 (1 node: 1 header + 2 child ptrs)
    put_u32(&mut buf, 0x300, 2u32 << 24);
    put_u32(&mut buf, 0x304, box32_0);
    put_u32(&mut buf, 0x308, box32_1);

    // 64-byte trailer at total_bytes..total_bytes+64: depth=2 -> 5 offsets right-aligned before +60
    let mut trailer = [0u8; 64];
    let offs = [0u32, 0x100, 0x100, 0x100, 0x140];
    let start_off = 64 - (offs.len() + 1) * 4;
    for (k, &v) in offs.iter().enumerate() {
        put_u32(&mut trailer, start_off + k * 4, v);
    }
    put_u32(&mut trailer, 60, 2); // depth = 2

    let out = rehydrate_blas_slice_with_trailer(&mut buf, Some(&trailer), &geoms).expect("SoA rehydrate");
    assert!(!out.already_hydrated);
    assert!(out.soa_unpacked, "must unpack via SoA trailer");
    assert_eq!(out.leaf_count, 6);
    assert_eq!(out.paired_leaves, 6);
    assert_eq!(out.want_paired_leaves, 6);
    assert_eq!(out.zero_fallback_leaves, 0);
    assert_eq!(out.interior_box32, 2);
    assert_eq!(out.interior_box16, 1);
    assert!(out.aabb_max_err < 1e-4, "aabb_max_err={}", out.aabb_max_err);
    assert_eq!(get_u32(&buf, 0x3C), 0);
    assert!(buf[total_bytes..].iter().all(|&b| b == 0xCC), "no OOB write past total_bytes");

    // Verify hydrated Box32 #1 @ 0x280 has exact transformed bounds for leaves 3, 4, 5 (x=[16..17],[18..19],[20..21]).
    assert_eq!(get_u32(&buf, 0x280), leaf_ptr(3));
    assert_eq!(get_u32(&buf, 0x284), leaf_ptr(4));
    assert_eq!(get_u32(&buf, 0x288), leaf_ptr(5));
    assert_eq!(get_u32(&buf, 0x28C), BVH_INVALID_NODE);
    assert!((get_f32(&buf, 0x290) - 16.0).abs() < 1e-4);
    assert!((get_f32(&buf, 0x29C) - 17.0).abs() < 1e-4);

    // Verify Box16 root @ 0x300 conservatively encloses Box32 #0 [10..15] and Box32 #1 [16..21].
    assert_eq!(get_u32(&buf, 0x300), box32_0);
    assert_eq!(get_u32(&buf, 0x304), box32_1);
    assert!(f16_to_f32(get_u16(&buf, 0x310)) <= 10.0);
    assert!(f16_to_f32(get_u16(&buf, 0x316)) >= 15.0);
    assert!(f16_to_f32(get_u16(&buf, 0x31C)) <= 16.0);
    assert!(f16_to_f32(get_u16(&buf, 0x322)) >= 21.0);

    // Parent pointers
    assert_eq!(get_u32(&buf, parent_pointer_byte_offset(box32_0, leaf_off as u32, parents_off)), root_ptr);
    assert_eq!(get_u32(&buf, parent_pointer_byte_offset(box32_1, leaf_off as u32, parents_off)), root_ptr);
    assert_eq!(get_u32(&buf, parent_pointer_byte_offset(root_ptr, leaf_off as u32, parents_off)), BVH_INVALID_NODE);

    // Idempotent second pass
    let snap = buf.clone();
    let out2 = rehydrate_blas_slice_with_trailer(&mut buf, Some(&trailer), &geoms).expect("idempotent");
    assert!(out2.already_hydrated);
    assert_eq!(buf, snap);

    // --- Sub-case B: deep depth = 8 tree whose trailer overflows 8 bytes BEFORE total_bytes ---
    let leaf_off_b = 0x80usize;
    let int_off_b = 0xC0usize; // 1 leaf at 0x80
    // 8 chained Box16 nodes at 0xC0..0x2C0 (8 * 64B = 0x200), plus 64B padding chunk at 0x2C0..0x300 holding overflow!
    let total_bytes_b = 0x300usize;
    let parents_off_b = crate::bvh::compute_parents_base_off(leaf_off_b as u32, int_off_b as u32);
    let b16_ptr = |lvl: usize| -> u32 { ((((int_off_b + lvl * 64) >> 6) as u32) << 3) | 4 };
    let root_b = b16_ptr(7);

    let mut bufb = vec![0u8; total_bytes_b];
    put_u32(&mut bufb, 0x00, DEHYDRATED_BLAS_MAGIC);
    put_u32(&mut bufb, 0x04, (total_bytes_b / 64) as u32);
    put_u32(&mut bufb, 0x0C, 1);
    for (i, &v) in [10.0f32, -5.0, 5.0, 11.0, -4.0, 5.0].iter().enumerate() {
        put_f32(&mut bufb, 0x10 + i * 4, v);
    }
    put_u32(&mut bufb, 0x28, int_off_b as u32);
    put_u32(&mut bufb, 0x30, root_b);
    put_u32(&mut bufb, 0x34, leaf_off_b as u32);
    put_u32(&mut bufb, 0x38, parents_off_b);
    put_u32(&mut bufb, 0x3C, 0x8080_8080);

    // 1 leaf at 0x80 (prim0=0, prim1=1)
    put_u24_le(&mut bufb, leaf_off_b, 0);
    bufb[leaf_off_b + 3] = 0x81;
    put_u24_le(&mut bufb, leaf_off_b + 4, 0);
    put_u24_le(&mut bufb, leaf_off_b + 7, 1);

    // 8 levels: each level has empty Box32 band, 1 Box16 node whose sole child is previous level (or leaf 0)
    for lvl in 0..8usize {
        let noff = int_off_b + lvl * 64;
        put_u32(&mut bufb, noff, 1u32 << 24);
        let child = if lvl == 0 {
            (((leaf_off_b >> 6) as u32) << 3) | 0
        } else {
            b16_ptr(lvl - 1)
        };
        put_u32(&mut bufb, noff + 4, child);
    }

    // Trailer for depth = 8 has 2*8 + 1 = 17 offsets + depth = 18 dwords = 72 bytes -> spills 8 bytes into bufb[0x2F8..0x300]!
    let mut offs_b = Vec::with_capacity(17);
    offs_b.push(0u32);
    for lvl in 0..8u32 {
        offs_b.push(lvl * 64);       // end of empty Box32 band
        offs_b.push((lvl + 1) * 64); // end of 1-node Box16 band
    }
    let mut trailer_b = [0u8; 64];
    let virtual_end = total_bytes_b + 64;
    let table_start = virtual_end - 72; // 0x2F8
    for (k, &v) in offs_b.iter().enumerate() {
        let pos = table_start + k * 4;
        if pos < total_bytes_b {
            put_u32(&mut bufb, pos, v);
        } else {
            put_u32(&mut trailer_b, pos - total_bytes_b, v);
        }
    }
    put_u32(&mut trailer_b, 60, 8); // depth = 8

    let out_b = rehydrate_blas_slice_with_trailer(&mut bufb, Some(&trailer_b), &geoms).expect("depth=8 SoA");
    assert!(out_b.soa_unpacked, "depth=8 overflow trailer must unpack");
    assert_eq!(out_b.interior_box16, 8);
    assert_eq!(out_b.zero_fallback_leaves, 0);
    // Walk parent chain from level 0 up to level 7 root -> BVH_INVALID_NODE!
    let mut cur = b16_ptr(0);
    for lvl in 1..8usize {
        let p = get_u32(&bufb, parent_pointer_byte_offset(cur, leaf_off_b as u32, parents_off_b));
        assert_eq!(p, b16_ptr(lvl));
        cur = p;
    }
    assert_eq!(
        get_u32(&bufb, parent_pointer_byte_offset(root_b, leaf_off_b as u32, parents_off_b)),
        BVH_INVALID_NODE
    );
}

// ---------------------------------------------------------------------------------------------
// Test 3: BLAS Builder (paired/unpaired, vtx16+meshlet, degenerate filter, prebuild bound)
// ---------------------------------------------------------------------------------------------

#[test]
fn t2_build_blas_paired_unpaired_v16_meshlet_degen_and_prebuild_bound() {
    // 1. All-degenerate VB (frame-0 dynamic skinned mesh) -> clean empty 64B BLAS.
    let degen_geom = CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            flags: 1,
            transform_3x4: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 6,
            vertex_count: 4,
            index_buffer: 0,
            vertex_buffer: 0,
            vertex_stride: 12,
        },
        [0u16, 1, 2, 1, 3, 2].iter().flat_map(|i| i.to_le_bytes()).collect(),
        vec![0u8; 48],
        12,
        None,
        None,
    );
    let (empty_buf, empty_info) = build_blas_bytes(&[degen_geom]);
    assert_eq!(empty_buf.len(), 64);
    assert_eq!(empty_info.num_tris, 0);
    assert_eq!(empty_info.root_ptr, BVH_INVALID_NODE);
    assert_eq!(get_u32(&empty_buf, 0x00), BUILT_AS_MAGIC);
    assert_eq!(get_u32(&empty_buf, 0x30), BVH_INVALID_NODE);

    // 2. Mixed real BLAS: Geom 0 (vtx_fmt=6, idx_fmt=57, paired quad + 1 degen tri),
    //    Geom 1 (vtx_fmt=16 + V16QuantHeader, idx_fmt=53 meshlet IB, Transform3x4),
    //    Geom 2 (vtx_fmt=6, unindexed idx_fmt=0 single triangle).
    let g0_verts: [[f32; 3]; 4] = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    let g0 = CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: 0, flags: 1, transform_3x4: 0, index_format: 57, vertex_format: 6,
            index_count: 9, vertex_count: 4, index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
        },
        [0u16, 1, 2, 1, 3, 2, 0, 0, 1].iter().flat_map(|i| i.to_le_bytes()).collect(),
        g0_verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect(),
        12,
        None,
        None,
    );
    let q = V16QuantHeader { orig: [0.0, 0.0, 0.0], scale: [4.0 / 16_777_215.0, 4.0 / 16_777_215.0, 4.0 / 65_535.0] };
    let g1_vb: Vec<u8> = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0]]
        .iter()
        .flat_map(|&p| pack_v16_vertex(p, q))
        .collect();
    let g1 = CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: 0, flags: 0, transform_3x4: 0, index_format: 53, vertex_format: 16,
            index_count: 6, vertex_count: 4, index_buffer: 0, vertex_buffer: 0, vertex_stride: 8,
        },
        make_meshlet_ib(&[(&[[0, 1, 2], [1, 3, 2]], &[0, 1, 2, 3])]),
        g1_vb,
        8,
        Some([1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        Some(q),
    );
    let g2 = CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: 0, flags: 1, transform_3x4: 0, index_format: 0, vertex_format: 6,
            index_count: 0, vertex_count: 3, index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
        },
        Vec::new(),
        [[10.0f32, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]]
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect(),
        12,
        None,
        None,
    );

    let (buf, info) = build_blas_bytes(&[g0, g1, g2]);
    assert_eq!(info.num_tris, 5);
    assert_eq!(info.num_leaves, 3);
    assert_eq!(info.paired_leaves, 2);
    assert_eq!(get_u32(&buf, 0x00), BUILT_AS_MAGIC);
    assert_eq!(get_u32(&buf, 0x3C), 0);
    assert_eq!(info.root_aabb, [0.0, 0.0, 0.0, 11.0, 2.0, 1.0]);
    // All Box32 nodes are 128B aligned.
    let int_off = get_u32(&buf, 0x28) as usize;
    assert_eq!(int_off % 128, 0);
    assert_eq!(info.root_ptr, (((int_off >> 6) as u32) << 3) | 5);

    // 3. Verify worst-case built size strictly <= raytracing_prebuild_info across sizes 1..=512!
    for &ntris in &[1usize, 2, 5, 8, 17, 64, 512] {
        let mut vb = Vec::with_capacity(ntris * 36);
        for t in 0..ntris {
            let x = (t as f32) * 3.0;
            for p in [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]] {
                for f in p {
                    vb.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        let g = CachedGeom::from_buffers(
            GeomDescSnapshot {
                geom_type: 0, flags: 1, transform_3x4: 0, index_format: 0, vertex_format: 6,
                index_count: 0, vertex_count: (ntris * 3) as u32, index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
            },
            Vec::new(),
            vb,
            12,
            None,
            None,
        );
        let (_, bi) = build_blas_bytes(&[g]);
        let gdesc_pre = make_tri_geom_desc_bytes(1, 0, 0, 6, 0, (ntris * 3) as u32, 0, 0, 12);
        let inputs = BuildRaytracingInputsPrefix {
            as_type: RAYTRACING_AS_TYPE_BOTTOM_LEVEL,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            p_descs: gdesc_pre.as_ptr() as *const c_void,
        };
        let pre = unsafe { raytracing_prebuild_info(&inputs) };
        assert!(
            bi.aligned_bytes <= pre.result_data_max_size_in_bytes,
            "ntris={ntris}: built={} > prebuild={}",
            bi.aligned_bytes,
            pre.result_data_max_size_in_bytes
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Test 4: TLAS Builder, WorldToObject inversion, empty TLAS & BuildBatched2X command-list order
// ---------------------------------------------------------------------------------------------

#[test]
fn t2_build_tlas_instances_w2o_inverse_trans_only_empty_and_cmdlist_order() {
    // 1. Empty TLAS -> 64B header with root_ptr = 0xFFFF_FFFF.
    let (ebuf, einfo) = build_tlas_bytes(&[]);
    assert_eq!(ebuf.len(), 64);
    assert_eq!(einfo.root_ptr, BVH_INVALID_NODE);
    assert_eq!(get_u32(&ebuf, 0x30), BVH_INVALID_NODE);

    // 2. Transform inversion: rotated + scaled + translated vs pure translation.
    // o2w = R_z(90 deg) * diag(2, 3, 0.5) + (10, -5, 2)
    let o2w_rot: [f32; 12] = [
        0.0, -3.0, 0.0, 10.0,
        2.0,  0.0, 0.0, -5.0,
        0.0,  0.0, 0.5,  2.0,
    ];
    let (wt0, wm0, to0) = invert_transform_3x4(&o2w_rot).expect("invert rot+scale");
    assert!(!to0);
    // Verify w2o(o2w(p)) == p for arbitrary point (1.25, -2.5, 4.0)
    let p = [1.25f32, -2.5, 4.0];
    let wp = [
        o2w_rot[0] * p[0] + o2w_rot[1] * p[1] + o2w_rot[2] * p[2] + o2w_rot[3],
        o2w_rot[4] * p[0] + o2w_rot[5] * p[1] + o2w_rot[6] * p[2] + o2w_rot[7],
        o2w_rot[8] * p[0] + o2w_rot[9] * p[1] + o2w_rot[10] * p[2] + o2w_rot[11],
    ];
    let back = [
        wm0[0] * wp[0] + wm0[1] * wp[1] + wm0[2] * wp[2] + wt0[0],
        wm0[3] * wp[0] + wm0[4] * wp[1] + wm0[5] * wp[2] + wt0[1],
        wm0[6] * wp[0] + wm0[7] * wp[1] + wm0[8] * wp[2] + wt0[2],
    ];
    for c in 0..3 {
        assert!((back[c] - p[c]).abs() < 1e-5, "inverse mismatch axis {c}: got={} want={}", back[c], p[c]);
    }

    let o2w_tr: [f32; 12] = [
        1.0, 0.0, 0.0, -4.0,
        0.0, 1.0, 0.0,  7.0,
        0.0, 0.0, 1.0, 12.0,
    ];
    let (wt1, wm1, to1) = invert_transform_3x4(&o2w_tr).expect("invert trans-only");
    assert!(to1);
    assert_eq!(wt1, [4.0, -7.0, -12.0]);
    assert_eq!(wm1, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    // Build TLAS with 2 active instances (original indices 1 and 5) and verify every 128B InstanceNode field.
    let insts = vec![
        ResolvedInstance {
            object_to_world: o2w_rot,
            id_and_mask: (0x60u32 << 24) | 0x1234,
            contrib_and_flags: (0x04u32 << 24) | 7,
            blas_root_ptr: 0x0000_0025,
            blas_guest_va: 0x0000_0001_480F_0100,
            w2o_translation: wt0,
            w2o_matrix_3x3: wm0,
            is_translation_only: false,
            instance_index: 1,
            world_aabb: [7.0, -5.0, 2.0, 10.0, -3.0, 3.0],
        },
        ResolvedInstance {
            object_to_world: o2w_tr,
            id_and_mask: (0xFFu32 << 24) | 0x5678,
            contrib_and_flags: 0,
            blas_root_ptr: 0x0000_0035,
            blas_guest_va: 0x0000_0000_3AF5_8700,
            w2o_translation: wt1,
            w2o_matrix_3x3: wm1,
            is_translation_only: true,
            instance_index: 5,
            world_aabb: [-4.0, 7.0, 12.0, -3.0, 8.0, 13.0],
        },
    ];
    let (tbuf, tinfo) = build_tlas_bytes(&insts);
    assert_eq!(tinfo.active_instances, 2);
    let leaf_off = get_u32(&tbuf, 0x34) as usize;
    let int_off = get_u32(&tbuf, 0x28) as usize;
    assert_eq!(leaf_off % 128, 0);
    assert_eq!(int_off % 128, 0);

    // Instance 0 at leaf_off
    assert_eq!(get_u32(&tbuf, leaf_off + 0x30), (0x60u32 << 24) | 0x1234);
    assert_eq!(get_u32(&tbuf, leaf_off + 0x34), (0x04u32 << 24) | 7);
    assert_eq!(get_u32(&tbuf, leaf_off + 0x38), 0x0000_0025); // bit 31 == 0
    assert_eq!(get_u32(&tbuf, leaf_off + 0x3C), (0x0000_0001_480F_0100u64 >> 8) as u32);
    assert_eq!(get_u32(&tbuf, leaf_off + 0x70), 1); // preserved InstanceIndex
    assert_eq!(get_u32(&tbuf, leaf_off + 0x74), tinfo.root_ptr);

    // Instance 1 at leaf_off + 128
    let i1 = leaf_off + 128;
    assert_eq!(get_u32(&tbuf, i1 + 0x38), 0x8000_0000 | 0x0000_0035); // bit 31 == 1!
    assert_eq!(get_u32(&tbuf, i1 + 0x3C), (0x0000_0000_3AF5_8700u64 >> 8) as u32);
    assert_eq!(get_u32(&tbuf, i1 + 0x70), 5); // preserved InstanceIndex
    assert_eq!(get_u32(&tbuf, i1 + 0x74), tinfo.root_ptr);

    // 3. Command-list order, Reset() cancellation, PostbuildInfo, PERFORM_UPDATE & BLAS->TLAS chaining!
    let _serial = crate::tests::global_runtime_tests();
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

        // Allocate 256B-aligned BLAS & TLAS destination buffers (via over-allocated Vec slice).
        let mut blas_raw = vec![0u8; 4096 + 256];
        let blas_align = (256 - (blas_raw.as_ptr() as usize % 256)) % 256;
        let blas_va = blas_raw.as_mut_ptr().add(blas_align) as u64;

        let mut tlas_raw = vec![0u8; 4096 + 256];
        let tlas_align = (256 - (tlas_raw.as_ptr() as usize % 256)) % 256;
        let tlas_va = tlas_raw.as_mut_ptr().add(tlas_align) as u64;

        let vb: Vec<u8> = [[0.0f32, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]]
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let ib: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
        let gdesc = make_tri_geom_desc_bytes(1, 0, 57, 6, 3, 3, ib.as_ptr() as u64, vb.as_ptr() as u64, 12);

        let mut pb_out = 0u64;
        let mut pb_desc = [0u8; 16];
        put_u64(&mut pb_desc, 0, &mut pb_out as *mut u64 as u64);
        put_u32(&mut pb_desc, 8, 0); // COMPACTED_SIZE

        // 2 InstanceDescs: [0] mask=0 (skipped), [1] active pointing at blas_va
        let mut inst_descs = vec![0u8; 128];
        // Instance 1 at offset 64: identity + translation (3, 4, 5), mask 0xFF, id 42
        let o2w_1: [f32; 12] = [1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, 5.0];
        for (k, &v) in o2w_1.iter().enumerate() {
            put_f32(&mut inst_descs, 64 + k * 4, v);
        }
        put_u32(&mut inst_descs, 64 + 0x30, (0xFFu32 << 24) | 42);
        put_u32(&mut inst_descs, 64 + 0x34, 0);
        put_u64(&mut inst_descs, 64 + 0x38, blas_va);

        // Two 80-byte BATCHED_DESC2 entries: entry 0 = BLAS, entry 1 = TLAS.
        let mut batch = vec![0u8; 160];
        // Entry 0: BLAS
        put_u64(&mut batch, 0, blas_va);
        put_u32(&mut batch, 8, RAYTRACING_AS_TYPE_BOTTOM_LEVEL);
        put_u32(&mut batch, 12, 0x0B);
        put_u32(&mut batch, 16, 1);
        put_u32(&mut batch, 20, 0);
        put_u64(&mut batch, 24, gdesc.as_ptr() as u64);
        put_u32(&mut batch, 48, 1);
        put_u64(&mut batch, 56, pb_desc.as_ptr() as u64);
        // Entry 1: TLAS
        put_u64(&mut batch, 80, tlas_va);
        put_u32(&mut batch, 88, RAYTRACING_AS_TYPE_TOP_LEVEL);
        put_u32(&mut batch, 92, 0x04);
        put_u32(&mut batch, 96, 2);
        put_u32(&mut batch, 100, 0);
        put_u64(&mut batch, 104, inst_descs.as_ptr() as u64);

        // Record -> MUST NOT execute yet!
        bvh_builder_build_batched_2x(null_mut(), cl, 2, batch.as_ptr() as _);
        assert_eq!(get_u32(&blas_raw, blas_align), 0, "BLAS must not run at record time");
        assert_eq!(get_u32(&tlas_raw, tlas_align), 0, "TLAS must not run at record time");
        assert_eq!(pb_out, 0, "PostbuildInfo must not write at record time");

        // Close + Reset -> discards recorded batch!
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(cl, 9)(cl), S_OK);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(cl, 10)(cl, alloc, null_mut()), S_OK);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(cl, 9)(cl), S_OK);
        let lists = [cl];
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(queue, 10)(queue, 1, lists.as_ptr());
        assert_eq!(get_u32(&blas_raw, blas_align), 0, "Reset must discard unexecuted BuildBatched2X");

        // Re-record BLAS (with PERFORM_UPDATE flag) + TLAS, Close, Execute -> BLAS runs BEFORE TLAS!
        put_u32(&mut batch, 12, 0x0B | BUILD_FLAG_PERFORM_UPDATE);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(cl, 10)(cl, alloc, null_mut()), S_OK);
        bvh_builder_build_batched_2x(null_mut(), cl, 2, batch.as_ptr() as _);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(cl, 9)(cl), S_OK);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(queue, 10)(queue, 1, lists.as_ptr());

        assert_eq!(get_u32(&blas_raw, blas_align), BUILT_AS_MAGIC, "BLAS built at execute time");
        assert!(pb_out >= 256 && pb_out % 256 == 0, "PostbuildInfo COMPACTED_SIZE={pb_out}");
        assert_eq!(get_u32(&tlas_raw, tlas_align), BUILT_AS_MAGIC, "TLAS built after BLAS");
        assert_eq!(get_u32(&tlas_raw, tlas_align + 0x0C), 1, "only 1 active instance (mask=0 skipped)");
        let tlas_leaf_off = get_u32(&tlas_raw, tlas_align + 0x34) as usize;
        assert_eq!(get_u32(&tlas_raw, tlas_align + tlas_leaf_off + 0x70), 1, "original InstanceIndex=1");
        assert_ne!(get_u32(&tlas_raw, tlas_align + tlas_leaf_off + 0x3C), 0, "blas_guest_va>>8 populated");
        assert_eq!(get_f32(&tlas_raw, tlas_align + 0x10), 3.0, "TLAS root world AABB min.x");
        assert_eq!(get_f32(&tlas_raw, tlas_align + 0x1C), 5.0, "TLAS root world AABB max.x");

        release(cl);
        release(alloc);
        release(queue);
        release(dev);
    }
}

// ---------------------------------------------------------------------------------------------
// Test 5: Live RX 7800 XT (VVL + SyncVal) GPU Bvh64IntersectRay: TLAS -> Instance -> BLAS -> Tri
// ---------------------------------------------------------------------------------------------

#[test]
fn t2_tlas_instance_blas_live_gpu_bvh64_intersect_ray() {
    const TLAS_GUEST_VA: u64 = 0x0200_0000;
    const BLAS_GUEST_VA: u64 = 0x0201_0000;

    // 1. Build a real BLAS: object-space quad [0..2] x [0..2] x {0} (paired into 1 quad leaf!).
    let blas_verts: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 2.0, 0.0],
    ];
    let blas_geom = CachedGeom::from_buffers(
        GeomDescSnapshot {
            geom_type: 0, flags: 1, transform_3x4: 0, index_format: 57, vertex_format: 6,
            index_count: 6, vertex_count: 4, index_buffer: 0, vertex_buffer: 0, vertex_stride: 12,
        },
        [0u16, 1, 2, 1, 3, 2].iter().flat_map(|i| i.to_le_bytes()).collect(),
        blas_verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect(),
        12,
        None,
        None,
    );
    let (blas_buf, blas_info) = build_blas_bytes(&[blas_geom]);
    assert_eq!(blas_info.num_tris, 2);
    assert_eq!(blas_info.num_leaves, 1);
    assert_eq!(blas_info.paired_leaves, 1);
    let blas_leaf0_t0 = (((get_u32(&blas_buf, 0x34) >> 6) as u32) << 3) | 0;
    let blas_leaf0_t1 = blas_leaf0_t0 | 1;

    // 2. Build a real TLAS with 2 instances referencing BLAS_GUEST_VA:
    //    - Inst 0: 90 deg Y-rotation + uniform scale 2.0 + translation (10, 2, 5):
    //        (x, y, z) -> (2z + 10, 2y + 2, -2x + 5)
    //        Quad [0..2]x[0..2]x{0} -> plane x = 10, y in [2..6], z in [1..5]!
    //    - Inst 1: translation-only (0, 0, 20) -> plane z = 20, x in [0..2], y in [0..2]!
    let o2w0: [f32; 12] = [
         0.0, 0.0, 2.0, 10.0,
         0.0, 2.0, 0.0,  2.0,
        -2.0, 0.0, 0.0,  5.0,
    ];
    let (wt0, wm0, to0) = invert_transform_3x4(&o2w0).unwrap();
    assert!(!to0);

    let o2w1: [f32; 12] = [
        1.0, 0.0, 0.0,  0.0,
        0.0, 1.0, 0.0,  0.0,
        0.0, 0.0, 1.0, 20.0,
    ];
    let (wt1, wm1, to1) = invert_transform_3x4(&o2w1).unwrap();
    assert!(to1);

    let (tlas_buf, tlas_info) = build_tlas_bytes(&[
        ResolvedInstance {
            object_to_world: o2w0,
            id_and_mask: (0xFFu32 << 24) | 1,
            contrib_and_flags: 0,
            blas_root_ptr: blas_info.root_ptr,
            blas_guest_va: BLAS_GUEST_VA,
            w2o_translation: wt0,
            w2o_matrix_3x3: wm0,
            is_translation_only: false,
            instance_index: 0,
            world_aabb: [10.0, 2.0, 1.0, 10.0, 6.0, 5.0],
        },
        ResolvedInstance {
            object_to_world: o2w1,
            id_and_mask: (0xFFu32 << 24) | 2,
            contrib_and_flags: 0,
            blas_root_ptr: blas_info.root_ptr,
            blas_guest_va: BLAS_GUEST_VA,
            w2o_translation: wt1,
            w2o_matrix_3x3: wm1,
            is_translation_only: true,
            instance_index: 1,
            world_aabb: [0.0, 0.0, 20.0, 2.0, 2.0, 20.0],
        },
    ]);
    let tlas_leaf_off = get_u32(&tlas_buf, 0x34) as usize;
    let inst0_ptr = (((tlas_leaf_off >> 6) as u32) << 3) | 6;
    let inst1_ptr = ((((tlas_leaf_off + 128) >> 6) as u32) << 3) | 6;

    // Helper: read InstanceNode directly from built TLAS bytes and transform a world ray identically to shader 7d5f7297!
    let fetch_inst_and_xform = |inst_ptr: u32, w_orig: [f32; 3], w_dir: [f32; 3]| -> (u64, u32, [f32; 3], [f32; 3]) {
        let off = ((inst_ptr >> 3) as usize) << 6;
        let dw38 = get_u32(&tlas_buf, off + 0x38);
        let dw3c = get_u32(&tlas_buf, off + 0x3C);
        let blas_base = (dw3c as u64) << 8;
        let blas_root = dw38 & 0x3FFF_FFFF;
        let tx = get_f32(&tlas_buf, off + 0x40);
        let ty = get_f32(&tlas_buf, off + 0x44);
        let tz = get_f32(&tlas_buf, off + 0x48);
        if (dw38 as i32) < 0 {
            // Bit 31 == 1: translation-only fast path!
            (blas_base, blas_root, [w_orig[0] + tx, w_orig[1] + ty, w_orig[2] + tz], w_dir)
        } else {
            let mut m = [0.0f32; 9];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = get_f32(&tlas_buf, off + 0x4C + k * 4);
            }
            let o = [
                m[0] * w_orig[0] + m[1] * w_orig[1] + m[2] * w_orig[2] + tx,
                m[3] * w_orig[0] + m[4] * w_orig[1] + m[5] * w_orig[2] + ty,
                m[6] * w_orig[0] + m[7] * w_orig[1] + m[8] * w_orig[2] + tz,
            ];
            let d = [
                m[0] * w_dir[0] + m[1] * w_dir[1] + m[2] * w_dir[2],
                m[3] * w_dir[0] + m[4] * w_dir[1] + m[5] * w_dir[2],
                m[6] * w_dir[0] + m[7] * w_dir[1] + m[8] * w_dir[2],
            ];
            (blas_base, blas_root, o, d)
        }
    };

    // 3. Assemble a real RDNA 2 Bvh64IntersectRay compute shader (exact instruction used by title RT shaders!).
    //    Each lane reads 12 dwords at in_va + lane*64: [ptr64_lo, ptr64_hi, extent, ox, oy, oz, dx, dy, dz, ix, iy, iz].
    let mut a = RdnaAssembler::new();
    a.vop2(VectorAlu2Op::LshlrevB32, 1, Operand::InlineInt(6), 0);
    a.global_mem(GlobalMemOp::LoadDwordx4, 10, 1, 0, Some(4), 0);
    a.global_mem(GlobalMemOp::LoadDwordx4, 14, 1, 0, Some(4), 16);
    a.global_mem(GlobalMemOp::LoadDwordx4, 18, 1, 0, Some(4), 32);
    a.inst(Inst::Mimg(MimgInst {
        op: MimgOp::Bvh64IntersectRay,
        vdata: 24,
        vaddr: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0],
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
    let compiled = hamlet_spv::compile_rdna_to_spirv(&words, &opts).expect("compile Bvh64IntersectRay");
    hamlet_spv::validate_spirv(&compiled.spirv).expect("spirv-val");

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-M6P3M15B-TLAS-BLAS".into(),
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
        let (tlas_vbuf, tlas_vmem, tlas_vptr, tlas_vbda) = mk_buf(page_bytes);
        let (blas_vbuf, blas_vmem, blas_vptr, blas_vbda) = mk_buf(page_bytes);

        std::ptr::write_bytes(zero_ptr, 0, page_bytes as usize);
        std::ptr::write_bytes(tlas_vptr, 0, page_bytes as usize);
        std::ptr::write_bytes(blas_vptr, 0, page_bytes as usize);

        let pt_slice = std::slice::from_raw_parts_mut(pt_ptr as *mut u64, GUEST_TABLE_PAGES as usize + 2);
        pt_slice.fill(zero_bda);
        pt_slice[(TLAS_GUEST_VA >> 16) as usize] = tlas_vbda;
        pt_slice[(BLAS_GUEST_VA >> 16) as usize] = blas_vbda;

        // Upload built TLAS to TLAS_GUEST_VA and built BLAS to BLAS_GUEST_VA.
        std::ptr::copy_nonoverlapping(tlas_buf.as_ptr(), tlas_vptr, tlas_buf.len());
        std::ptr::copy_nonoverlapping(blas_buf.as_ptr(), blas_vptr, blas_buf.len());

        let page_u32 = std::slice::from_raw_parts_mut(tlas_vptr as *mut u32, (page_bytes / 4) as usize);
        let in_off = 0x4000usize;
        let out_off = 0x5000usize;
        let fill_ray64 = |page: &mut [u32], lane: usize, as_base: u64, nptr: u32, origin: [f32; 3], dir: [f32; 3]| {
            let ptr64 = (as_base >> 3) + (nptr as u64);
            let inv = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
            let mut i = (in_off + lane * 64) / 4;
            page[i] = ptr64 as u32;
            page[i + 1] = (ptr64 >> 32) as u32;
            page[i + 2] = 100.0f32.to_bits();
            i += 3;
            for v in origin.into_iter().chain(dir).chain(inv) {
                page[i] = v.to_bits();
                i += 1;
            }
        };

        // World rays targeting Inst 0 tri0 (object ~(0.5, 0.5, 0) -> world (10, 3, 4)),
        // Inst 0 tri1 (object ~(1.5, 1.5, 0) -> world (10, 5, 2)), and Inst 1 tri0 (world (0.5, 0.5, 20)).
        let ray_i0_t0 = ([0.0, 3.0, 4.0], [1.0, 0.0, 0.0]);
        let ray_i0_t1 = ([0.0, 5.0, 2.0], [1.0, 0.0, 0.0]);
        let ray_i1_t0 = ([0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
        let ray_miss = ([-50.0, -50.0, 0.0], [0.0, 0.0, 1.0]);

        let (b0_base, b0_root, o0_t0, d0_t0) = fetch_inst_and_xform(inst0_ptr, ray_i0_t0.0, ray_i0_t0.1);
        let (_, _, o0_t1, d0_t1) = fetch_inst_and_xform(inst0_ptr, ray_i0_t1.0, ray_i0_t1.1);
        let (b1_base, b1_root, o1_t0, d1_t0) = fetch_inst_and_xform(inst1_ptr, ray_i1_t0.0, ray_i1_t0.1);
        assert_eq!(b0_base, BLAS_GUEST_VA);
        assert_eq!(b1_base, BLAS_GUEST_VA);

        // Lanes 0..2: TLAS Box32 traversal via Bvh64IntersectRay
        fill_ray64(page_u32, 0, TLAS_GUEST_VA, tlas_info.root_ptr, ray_i0_t0.0, ray_i0_t0.1);
        fill_ray64(page_u32, 1, TLAS_GUEST_VA, tlas_info.root_ptr, ray_i1_t0.0, ray_i1_t0.1);
        fill_ray64(page_u32, 2, TLAS_GUEST_VA, tlas_info.root_ptr, ray_miss.0, ray_miss.1);
        // Lanes 3..5: Rotated/scaled/translated Inst 0 -> BLAS Box32 -> paired tri0 & paired tri1 (t == 10.0!)
        fill_ray64(page_u32, 3, b0_base, b0_root, o0_t0, d0_t0);
        fill_ray64(page_u32, 4, b0_base, blas_leaf0_t0, o0_t0, d0_t0);
        fill_ray64(page_u32, 5, b0_base, blas_leaf0_t1, o0_t1, d0_t1);
        // Lanes 6..7: Translation-only Inst 1 -> BLAS Box32 -> paired tri0 (t == 20.0!)
        fill_ray64(page_u32, 6, b1_base, b1_root, o1_t0, d1_t0);
        fill_ray64(page_u32, 7, b1_base, blas_leaf0_t0, o1_t0, d1_t0);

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

        let in_va = TLAS_GUEST_VA + in_off as u64;
        let out_va = TLAS_GUEST_VA + out_off as u64;
        let mut abi = AbiPushConstants { page_table_bda: pt_bda, ..Default::default() };
        abi.user_sgprs[..8].copy_from_slice(&[
            0, // base_va = 0 for 64-bit node pointers!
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

        let out_ptr = (tlas_vptr as *const u32).add(out_off / 4);
        for (lane, dst) in out_lanes.iter_mut().enumerate() {
            for k in 0..4 {
                dst[k] = out_ptr.add(lane * 4 + k).read_volatile();
            }
        }

        d.destroy_command_pool(cp, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        for (buf, mem) in [
            (blas_vbuf, blas_vmem),
            (tlas_vbuf, tlas_vmem),
            (zero_buf, zero_mem),
            (pt_buf, pt_mem),
        ] {
            d.unmap_memory(mem);
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
    }

    assert_eq!((validation.error_count(), validation.warning_count()), (0, 0), "VVL/SyncVal clean");
    assert_eq!(out_lanes[0], [inst0_ptr, BVH_INVALID_NODE, BVH_INVALID_NODE, BVH_INVALID_NODE], "TLAS -> Inst 0");
    assert_eq!(out_lanes[1], [inst1_ptr, BVH_INVALID_NODE, BVH_INVALID_NODE, BVH_INVALID_NODE], "TLAS -> Inst 1");
    assert_eq!(out_lanes[2], [BVH_INVALID_NODE; 4], "TLAS miss");
    assert_eq!(out_lanes[3], [blas_leaf0_t0, BVH_INVALID_NODE, BVH_INVALID_NODE, BVH_INVALID_NODE], "Inst 0 -> BLAS Box32 -> leaf0");

    let [tn, td, u, v] = out_lanes[4].map(f32::from_bits);
    assert!(td.abs() > 1e-6 && (tn / td - 10.0).abs() < 1e-4, "Inst 0 tri0 hit t={} u={} v={}", tn / td, u / td, v / td);

    let [tn, td, u, v] = out_lanes[5].map(f32::from_bits);
    assert!(td.abs() > 1e-6 && (tn / td - 10.0).abs() < 1e-4, "Inst 0 paired tri1 hit t={} u={} v={}", tn / td, u / td, v / td);

    assert_eq!(out_lanes[6], [blas_leaf0_t0, BVH_INVALID_NODE, BVH_INVALID_NODE, BVH_INVALID_NODE], "Inst 1 -> BLAS Box32 -> leaf0");

    let [tn, td, u, v] = out_lanes[7].map(f32::from_bits);
    assert!(td.abs() > 1e-6 && (tn / td - 20.0).abs() < 1e-4, "Inst 1 tri0 hit t={} u={} v={}", tn / td, u / td, v / td);
}
