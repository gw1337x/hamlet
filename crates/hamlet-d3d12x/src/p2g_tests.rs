//! Milestone 6 phase 2G tests: console texture sizes from `GetResourceAllocationInfo` (slot 25)
//! and the tail-first tile order of XG `GetResourceTiling` (slot 10), checked against the
//! title's file blocks measured at the `0x4ffd879` / `0x4ffd868` asserts (`m6_p2g_results.md`).

use crate::com::*;
use crate::resource::{allocation_info, allocation_info_linear, backing_bytes, small_4kb_eligible};
use crate::services::TileLayout;

fn tex(w: u64, h: u32, a: u16, mips: u16, format: u32, layout: u32, alignment: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        alignment,
        width: w,
        height: h,
        depth_or_array_size: a,
        mip_levels: mips,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout,
        ..Default::default()
    }
}

/// `(w, h, mips, DXGI format, file block bytes)` of textures whose stream reads asserted with
/// the old 64 KiB-rounded linear answer (phase 2G `g1`, the texture's own block in the file).
const MEASURED_4KB: [(u64, u32, u16, u32, u64); 12] = [
    (32, 16, 1, 28, 0x1000),
    (128, 4, 1, 11, 0x4000),
    (4, 4, 1, 71, 0x1000),
    (128, 128, 6, 71, 0x3000),
    (128, 64, 5, 72, 0x2000),
    (128, 128, 1, 98, 0x4000),
    (64, 128, 5, 80, 0x3000),
    (256, 2, 1, 10, 0x8000),
    (256, 256, 1, 71, 0x8000),
    (64, 64, 5, 72, 0x1000),
    (128, 64, 5, 83, 0x4000),
    (256, 32, 4, 71, 0x4000),
];

#[test]
fn small_textures_asking_4kb_get_the_sw_4kb_s_size() {
    for (w, h, m, f, want) in MEASURED_4KB {
        let d = tex(w, h, 1, m, f, 0, 0x1000);
        assert!(small_4kb_eligible(&d), "{w}x{h} m{m} fmt {f}");
        let i = allocation_info(&d);
        assert_eq!((i.size_in_bytes, i.alignment), (want, 0x1000), "{w}x{h} m{m} fmt {f}");
        // Hamlet still backs the resource with at least the linear footprint.
        assert!(backing_bytes(&d) >= want);
    }
}

#[test]
fn other_textures_get_64kb_alignment_and_the_tiled_size() {
    // Too big for 4 KiB placement: BC7 256x256, 9 mips (SW_4KB_S 0x15000 > 64 KiB) -> the
    // 64 KiB surface (tail block + mip 0).
    let d = tex(256, 256, 1, 9, 98, 0, 0x1000);
    assert!(!small_4kb_eligible(&d));
    let i = allocation_info(&d);
    assert_eq!((i.size_in_bytes, i.alignment), (0x20000, 0x10000));
    // No 4 KiB request: 64 KiB even for a small texture.
    let i = allocation_info(&tex(32, 16, 1, 1, 28, 0, 0));
    assert_eq!((i.size_in_bytes, i.alignment), (0x10000, 0x10000));
    // An explicit 4 KiB swizzle without the 4 KiB request: SW_4KB_S size, 64 KiB placement.
    let i = allocation_info(&tex(128, 128, 1, 6, 71, 0x105, 0));
    assert_eq!((i.size_in_bytes, i.alignment), (0x10000, 0x10000));
    let i = allocation_info(&tex(128, 128, 1, 6, 71, 0x105, 0x1000));
    assert_eq!((i.size_in_bytes, i.alignment), (0x3000, 0x1000));
    // BC7 2048x2048, 10 mips at 0x10A: the GFX10 surface (86 blocks).
    assert_eq!(allocation_info(&tex(2048, 2048, 1, 10, 98, 0x10A, 0)).size_in_bytes, 86 * 0x10000);
    // Render targets keep the old answer (and never a 4 KiB alignment).
    let rt = ResourceDesc { flags: RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..tex(64, 64, 1, 1, 28, 0, 0x1000) };
    let i = allocation_info(&rt);
    assert_eq!(i.alignment, 0x10000);
    assert_eq!(i.size_in_bytes, allocation_info_linear(&rt).size_in_bytes.next_multiple_of(0x10000));
}

#[test]
fn combined_answer_keeps_a_4kb_alignment() {
    let one = [tex(128, 128, 1, 6, 71, 0, 0x1000)];
    let i = unsafe { crate::device::allocation_info_many(1, one.as_ptr() as *const u8, size_of::<ResourceDesc>(), std::ptr::null_mut()) };
    assert_eq!((i.size_in_bytes, i.alignment), (0x3000, 0x1000), "the title accepts only Alignment == 0x1000");
    let two = [tex(128, 128, 1, 6, 71, 0, 0x1000), tex(256, 256, 1, 9, 98, 0, 0)];
    let mut infos = [ResourceAllocationInfo1::default(); 2];
    let i = unsafe { crate::device::allocation_info_many(2, two.as_ptr() as *const u8, size_of::<ResourceDesc>(), infos.as_mut_ptr()) };
    assert_eq!(i.alignment, 0x10000);
    assert_eq!((infos[0].offset, infos[1].offset), (0, 0x10000));
    assert_eq!(i.size_in_bytes, 0x30000);
}

#[test]
fn tiles_are_numbered_tail_first() {
    // BC7 2048x2048, 10 mips at 0x10A (phase 2G `g1`: with mip 0 first the title read mip 0 from
    // file offset 0 and ran through the file's 0x160000 bytes of smaller levels first).
    let tl = TileLayout::of(&tex(2048, 2048, 1, 10, 98, 0x10A, 0));
    assert_eq!((tl.n_std, tl.n_packed, tl.packed_tiles, tl.per_slice()), (4, 6, 1, 86));
    let starts: Vec<u32> = (0..4).map(|m| tl.standard_start(m, 0)).collect();
    assert_eq!(starts, [22, 6, 2, 1]);
    assert_eq!(tl.packed_start(0), 0);
    // Every tile of the slice is owned once.
    let mut owner = vec![false; 86];
    for m in 0..4u32 {
        let n = tl.standard[m as usize].0 * tl.standard[m as usize].1 as u32;
        for t in tl.standard_start(m, 0)..tl.standard_start(m, 0) + n {
            assert!(!owner[t as usize]);
            owner[t as usize] = true;
        }
    }
    assert!(!owner[0]);
    owner[0] = true;
    assert!(owner.iter().all(|&o| o));
    // The detiler reads each mip at the tile XG reported (the GFX10 surface offset).
    let d = tex(2048, 2048, 1, 10, 98, 0x10A, 0);
    let len = allocation_info(&d).size_in_bytes;
    let p = crate::texsrc::plan_texture(&d, None, len, true).unwrap();
    let crate::texsrc::UploadPlan::Tiled { subs, .. } = &p.plan else { panic!("not tiled") };
    for m in 0..4 {
        assert_eq!(subs[m].offset, tl.standard_start(m as u32, 0) as u64 * 0x10000, "mip {m}");
    }
    assert_eq!(subs[4].offset, 0, "first tail mip");
}
