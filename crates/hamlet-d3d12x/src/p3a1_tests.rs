//! Milestone 6 phase 3A-1: directly indexed descriptor heaps and the image-index range check.

use super::*;
use crate::cmd::{DescriptorHeapBases, ROOT_FLAG_RESOURCE_HEAP_DIRECTLY_INDEXED, ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED, place_heap_bases};
use crate::com::*;
use crate::gpu::RootLayout;
use crate::present_tests::intro::{deserialize, heap, root_param, root_signature, shader};
use crate::present_tests::{Objects, vfn};
use hamlet_vk::RecordedCmd;
use std::ffi::c_void;
use std::ptr::null_mut;

fn tables(n: usize, flags: u32) -> RootLayout {
    RootLayout::from_params(&vec![(gpu::ROOT_PARAM_TABLE, 0, 0, 0, 0); n], flags)
}

const HEAPS: DescriptorHeapBases = DescriptorHeapBases { resources: 0x0012_0000, samplers: 0x0034_0000 };

#[test]
fn heap_bases_follow_the_root_parameters() {
    // The measured case: two one-dword tables (s8, s9), both heaps directly indexed.
    let mut s = [0u32; 16];
    place_heap_bases(&mut s, Some(&tables(2, 0xC00)), HEAPS);
    assert_eq!((s[10], s[11]), (0x0012_0000, 0x0034_0000));
    // Resource heap only: just the next SGPR.
    let mut s = [0u32; 16];
    place_heap_bases(&mut s, Some(&tables(3, ROOT_FLAG_RESOURCE_HEAP_DIRECTLY_INDEXED)), HEAPS);
    assert_eq!((s[11], s[12]), (0x0012_0000, 0));
    // Sampler heap only.
    let mut s = [0u32; 16];
    place_heap_bases(&mut s, Some(&tables(1, ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED)), HEAPS);
    assert_eq!((s[9], s[10]), (0x0034_0000, 0));
    // No flag, no layout, or no room: nothing is written.
    let mut s = [7u32; 16];
    place_heap_bases(&mut s, Some(&tables(2, 0)), HEAPS);
    place_heap_bases(&mut s, None, HEAPS);
    place_heap_bases(&mut s, Some(&tables(8, 0xC00)), HEAPS);
    assert_eq!(s, [7u32; 16]);
}

/// Compute: root from s4, heap handles after it (the four measured title shaders).
#[test]
fn compute_heap_bases_follow_the_root_from_s4() {
    use crate::cmd::{ComputeRootState, pack_compute_user_sgprs};
    let root = |params: &[(u32, u32, u32, u32, u32)], flags: u32, data: &[u32]| {
        let mut r = ComputeRootState { root_layout: Some(RootLayout::from_params(params, flags)), ..Default::default() };
        r.root_data[..data.len()].copy_from_slice(data);
        r
    };
    let t = (gpu::ROOT_PARAM_TABLE, 0, 0, 0, 0);
    // CS c2b595e0: flags 0x400, tables + 2 constants, 9 user SGPRs: s4..s7 root, s8 resource heap.
    let r = root(&[t, t, (gpu::ROOT_PARAM_CONSTANTS, 2, 0, 0, 0)], 0x400, &[0xA, 0xB, 0xC, 0xD]);
    let s = pack_compute_user_sgprs(9, &r, HEAPS).unwrap();
    assert_eq!(&s[..9], &[0, 0, 0, 0, 0xA, 0xB, 0xC, 0xD, 0x0012_0000]);
    // CS 34e660b3: flags 0xC00, one table, 7 user SGPRs: s4 table, s5 / s6 heaps.
    let r = root(&[t], 0xC00, &[0xA]);
    assert_eq!(&pack_compute_user_sgprs(7, &r, HEAPS).unwrap()[..7], &[0, 0, 0, 0, 0xA, 0x0012_0000, 0x0034_0000]);
    // CS baffae84: flags 0x800, three tables, 8 user SGPRs: s7 sampler heap.
    let r = root(&[t, t, t], 0x800, &[0xA, 0xB, 0xC]);
    assert_eq!(&pack_compute_user_sgprs(8, &r, HEAPS).unwrap()[..8], &[0, 0, 0, 0, 0xA, 0xB, 0xC, 0x0034_0000]);
    // Without heap flags nothing changes: the root fills the last SGPRs.
    let r = root(&[t, t], 0, &[0xA, 0xB]);
    assert_eq!(&pack_compute_user_sgprs(6, &r, HEAPS).unwrap()[..6], &[0, 0, 0, 0, 0xA, 0xB]);
}

/// Through the COM vtables: `SetDescriptorHeaps` + a `0xC00` root signature put the heaps'
/// guest addresses in s10 / s11 of the draw, and `Reset` forgets them.
#[test]
fn draw_with_directly_indexed_heaps_gets_heap_handles() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let (dev, l) = (o.dev, o.list);
        let (res_heap, res_gpu) = heap(dev, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4096, 1);
        let (smp_heap, smp_gpu) = heap(dev, DESCRIPTOR_HEAP_TYPE_SAMPLER, 256, 1);
        let ranges = [0u32, 1, 0, 0, 0, u32::MAX];
        let table = root_param([(0, 0), (8, 1), (16, ranges.as_ptr() as u64), (24, 0)]);
        let rs = root_signature(dev, &[table, table], 0xC00);
        let pso = deserialize(dev, rs, &[0u8; 388], &shader("Vertex_d1_VS_Clear.bin"), &shader("Pixel_d1_PS_Clear.bin"));

        type FPtr = unsafe extern "system" fn(*mut c_void, *mut c_void);
        type FRoot = unsafe extern "system" fn(*mut c_void, u32, u64);
        let heaps = [res_heap, smp_heap];
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(l, 32)(l, 2, heaps.as_ptr());
        vfn::<FPtr>(l, 25)(l, pso);
        vfn::<FPtr>(l, 34)(l, rs);
        vfn::<FRoot>(l, 36)(l, 0, res_gpu + 5 * 32);
        vfn::<FRoot>(l, 36)(l, 1, res_gpu + 9 * 32);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
        let sgprs = |l: *mut c_void| -> Vec<[u32; 16]> {
            match &proxy::obj(l).state {
                proxy::ProxyState::CommandList(c) => c
                    .recorded()
                    .into_iter()
                    .filter_map(|c| match c {
                        RecordedCmd::SetGraphicsUserSgprs { sgprs, .. } => Some(sgprs),
                        _ => None,
                    })
                    .collect(),
                _ => unreachable!(),
            }
        };
        let s = sgprs(l);
        assert_eq!(s.len(), 1, "the PS_Clear pair compiles natively");
        let g = |h: u64| rt.gpu.guest_va(h) as u32;
        assert_eq!((s[0][8], s[0][9]), (g(res_gpu + 5 * 32), g(res_gpu + 9 * 32)), "root tables");
        assert_eq!(s[0][10], g(res_gpu), "s10 = CBV_SRV_UAV heap start");
        assert_eq!(s[0][11], g(smp_gpu), "s11 = sampler heap start");
        assert!(s[0][10] != 0 && s[0][11] != 0);

        // Reset clears the bound heaps (D3D12 list state).
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(l, 9)(l), S_OK);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(l, 10)(l, o.alloc, null_mut()), S_OK);
        vfn::<FPtr>(l, 25)(l, pso);
        vfn::<FPtr>(l, 34)(l, rs);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
        let s = sgprs(l);
        assert_eq!((s[0][10], s[0][11]), (0, 0));
        for p in [pso, rs, res_heap, smp_heap] {
            crate::present_tests::release(p);
        }
        o.release_all();
    }
}

/// Phase 2G record `0x92`: the title reads a 256x32x8 DXGI 54 volume (layout `0x105`) as one
/// 0x40000-byte block of its file; the console size is 4 KiB thick blocks of 8x16x16.
#[test]
fn volume_texture_gets_the_4kb_thick_size() {
    let mut d = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE3D,
        alignment: 0x1000,
        width: 256,
        height: 32,
        depth_or_array_size: 8,
        mip_levels: 1,
        format: 54,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0x105,
        flags: 0,
    };
    assert_eq!(crate::resource::thick_4kb_block(2), Some((8, 16, 16)));
    let a = crate::resource::allocation_info(&d);
    assert_eq!((a.size_in_bytes, a.alignment), (0x40000, 0x1000));
    // Without the 4 KiB request it is placed at 64 KiB (same size, already 64 KiB-aligned).
    d.alignment = 0;
    let a = crate::resource::allocation_info(&d);
    assert_eq!((a.size_in_bytes, a.alignment), (0x40000, 0x10000));
    // Every block size holds 4 KiB.
    for bpe in [1u32, 2, 4, 8, 16] {
        let (w, h, z) = crate::resource::thick_4kb_block(bpe).unwrap();
        assert_eq!(w * h * z * bpe, 4096, "bpe {bpe}");
    }
    // Multi-mip volumes keep the old (linear) answer: their console layout is not measured.
    d.mip_levels = 2;
    assert_eq!(crate::resource::console_texture_allocation(&d), None);
}

/// `hamlet-spv`'s range check and diagnostics layout match the presenter's arrays and reader.
#[test]
fn image_index_check_matches_the_presenter() {
    assert_eq!(hamlet_spv::emit::SAMPLED_IMAGE_ARRAY_SLOTS, hamlet_vk::textures::MAX_SAMPLED_IMAGES);
    assert_eq!(hamlet_spv::emit::STORAGE_IMAGE_ARRAY_SLOTS, hamlet_vk::textures::MAX_STORAGE_IMAGES);
    assert_eq!(hamlet_spv::emit::DIAG_IMAGE_OOB_COUNT, hamlet_vk::markers::DIAG_IMAGE_OOB_COUNT);
    let e = |o: u64| ((o - hamlet_spv::emit::DIAG_IMAGE_OOB_COUNT) / 4) as usize;
    assert_eq!(
        [
            e(hamlet_spv::emit::DIAG_IMAGE_OOB_SHADER),
            e(hamlet_spv::emit::DIAG_IMAGE_OOB_PC),
            e(hamlet_spv::emit::DIAG_IMAGE_OOB_INDEX),
            e(hamlet_spv::emit::DIAG_IMAGE_OOB_BINDING)
        ],
        [1, 2, 3, 4]
    );
    assert_eq!(hamlet_spv::emit::DIAG_CFG_GUARD_COUNT, hamlet_vk::markers::DIAG_CFG_GUARD_COUNT);
    assert_eq!((hamlet_spv::emit::DIAG_CFG_GUARD_SHADER, hamlet_spv::emit::DIAG_CFG_GUARD_BLOCK), (56, 60));
    assert_eq!(hamlet_spv::emit::DIAG_STRAY_STORE_COUNT, hamlet_vk::markers::DIAG_STRAY_STORE_COUNT);
    assert!(hamlet_spv::emit::DIAG_STRAY_STORE_VA_HI + 4 <= hamlet_vk::markers::DIAG_SLOT_BYTES);
    assert_eq!(hamlet_spv::emit::STORE_GUARD_PAGES, hamlet_vk::page_table::GUARD_PAGES);
    let mut dw = [0u32; 32];
    assert_eq!(hamlet_vk::markers::decode_image_oob(&dw), None);
    assert_eq!(hamlet_vk::markers::decode_cfg_guard(&dw), None);
    dw[13..16].copy_from_slice(&[64, 85, 7]);
    let g = hamlet_vk::markers::decode_cfg_guard(&dw).unwrap();
    assert_eq!((g.count, g.work, g.block), (64, 85, 7));
    dw = [0u32; 32];
    dw[8..13].copy_from_slice(&[196_608, 18, 0x48c, 0x11e760, 1]);
    let r = hamlet_vk::markers::decode_image_oob(&dw).unwrap();
    assert_eq!((r.count, r.work, r.pc, r.index, r.binding), (196_608, 18, 0x48c, 0x11e760, 1));
}

/// A fragment output bound to an integer attachment is retyped to `vec4<u32>` with a bit-cast
/// store (VVL warning `Undefined-Value-ShaderFragmentOutputMismatch`, phase 3A-1),
/// and the patched module is valid SPIR-V.
#[test]
fn integer_attachment_outputs_are_retyped() {
    use hamlet_vk::pipeline::{int_class, retype_integer_outputs};
    use hamlet_vk::ash::vk;
    let (_, ps) = gpu::compile_native_pair(&shader("Vertex_d1_VS_Clear.bin"), &shader("Pixel_d1_PS_Clear.bin")).unwrap();
    assert_eq!(retype_integer_outputs(&ps, &[vk::Format::R8G8B8A8_UNORM]), None, "float targets keep the module");
    assert_eq!(int_class(vk::Format::R32G32_UINT), 1);
    assert_eq!(int_class(vk::Format::R16G16B16A16_SINT), 2);
    for f in [vk::Format::R32G32_UINT, vk::Format::R16G16B16A16_SINT] {
        let patched = retype_integer_outputs(&ps, &[f]).expect("location 0 is retyped");
        hamlet_spv::validate_spirv(&patched).unwrap_or_else(|e| panic!("{f:?}: {e:?}"));
        // One OpBitcast (opcode 124) per store to the output.
        let mut casts = 0;
        let mut i = 5;
        while i < patched.len() {
            let n = (patched[i] >> 16) as usize;
            casts += usize::from(patched[i] & 0xFFFF == 124);
            i += n.max(1);
        }
        assert!(casts >= 1, "{f:?}");
    }
}

/// m6 p3d: a colour output with no attachment in the pass becomes a `Private` variable without
/// a `Location` (VVL `Undefined-Value-ShaderOutputNotConsumed-DynamicRendering`), the result is
/// valid SPIR-V, and outputs that have an attachment are left alone.
#[test]
fn unconsumed_fragment_outputs_are_dropped() {
    use hamlet_vk::ash::vk;
    use hamlet_vk::pipeline::{drop_unconsumed_outputs, interface_locations, prepare_fragment_outputs};
    let (_, ps) = gpu::compile_native_pair(&shader("Vertex_d1_VS_Clear.bin"), &shader("Pixel_d1_PS_Clear.bin")).unwrap();
    assert!(!interface_locations(&ps, 3).unwrap().is_empty(), "the clear PS exports mrt0");
    assert_eq!(drop_unconsumed_outputs(&ps, 1), None, "mrt0 has an attachment");
    assert_eq!(prepare_fragment_outputs(&ps, &[vk::Format::R8G8B8A8_UNORM]), None);
    let patched = drop_unconsumed_outputs(&ps, 0).expect("mrt0 is dropped without attachments");
    hamlet_spv::validate_spirv(&patched).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(interface_locations(&patched, 3).unwrap().is_empty(), "no Output Location left");
    let both = prepare_fragment_outputs(&ps, &[]).expect("dropped");
    assert_eq!(both, patched);
}
