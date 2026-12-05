//! Milestone 6 phase 2C tests: 64 KiB tile counts, DirectStorage chunk cache and BCPack fill,
//! `s_getpc_b64` code VAs, and a live upload of sRGB UAV / 2D-array / `0x10A` textures under
//! VVL with synchronization validation.

use super::*;
use crate::com::*;
use crate::present_tests::{Objects, intro, release, vfn};
use crate::services::TileLayout;
use std::ffi::c_void;
use std::ptr::null_mut;

fn tex(w: u64, h: u32, a: u16, mips: u16, format: u32, layout: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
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

/// `(std mips, packed mips, packed tiles, tiles per slice)` of Hamlet's XG answer.
fn tiling(d: &ResourceDesc) -> (u32, u32, u32, u32) {
    let tl = TileLayout::of(d);
    (tl.n_std, tl.n_packed, tl.packed_tiles, tl.total_tiles() / tl.slices)
}

#[test]
fn non_square_64kb_d_tile_counts_follow_gfx10() {
    // The 27 wrong shapes of m6_detile_and_bcpack_spec.md 2.4 (one per row group). Since phase
    // 2G the standard / packed split is the GFX10 one too: the standard mips are those before
    // the hardware tail (a single mip never has a tail), the packed region is the tail block.
    let rows: [(u64, u32, u16, u32, (u32, u32, u32, u32)); 10] = [
        (1024, 128, 1, 98, (1, 0, 0, 4)),
        (1024, 128, 1, 77, (1, 0, 0, 4)),
        (2048, 64, 1, 98, (1, 0, 0, 8)),
        (4, 2048, 1, 71, (1, 0, 0, 8)),
        (256, 1024, 1, 71, (1, 0, 0, 4)),
        (2048, 1024, 9, 98, (4, 5, 1, 44)),
        (2048, 512, 8, 98, (4, 4, 1, 24)),
        (1024, 2048, 9, 71, (3, 6, 1, 23)),
        (4096, 2048, 10, 98, (5, 5, 1, 172)),
        (2048, 4096, 10, 71, (4, 6, 1, 87)),
    ];
    for (w, h, m, f, want) in rows {
        assert_eq!(tiling(&tex(w, h, 1, m, f, 0x10A)), want, "{w}x{h} m{m} fmt {f}");
    }
    // Shapes that were already right stay the same.
    assert_eq!(tiling(&tex(512, 512, 32, 10, 98, 0x10A)), (2, 8, 1, 6));
    assert_eq!(tiling(&tex(256, 256, 64, 9, 71, 0x10A)), (0, 9, 1, 1));
    assert_eq!(tiling(&tex(256, 256, 8, 9, 83, 0x10A)), (1, 8, 1, 2));
    assert_eq!(tiling(&tex(1024, 1024, 1, 9, 98, 0x10A)), (3, 6, 1, 22));
    // Linear layouts keep the byte rule.
    assert_eq!(tiling(&tex(2048, 64, 1, 1, 98, 0x100)), (0, 1, 2, 2));
}

#[test]
fn chunk_cache_serves_split_reads_of_one_chunk() {
    use crate::services::{DS_E_INSUFFICIENT_BUFFER, chunk_cache_insert, chunk_cache_lookup, inflate_all, inflate_into};
    use std::io::Write;
    // One 256 KiB chunk holding four 64 KiB slices, compressed as one zlib stream.
    let plain: Vec<u8> = (0..0x40000u32).map(|i| (i / 0x10000 * 37 + i % 251) as u8).collect();
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(&plain).unwrap();
    let z = e.finish().unwrap();
    let mut slice = vec![0u8; 0x10000];
    assert_eq!(inflate_into(&z, &mut slice), Err(DS_E_INSUFFICIENT_BUFFER));
    let all = inflate_all(&z, 16 << 20).unwrap();
    assert_eq!(all, plain);
    let (file, size, cfo) = (0x5150usize, z.len() as u32, 0x1213_d000u64);
    chunk_cache_insert(file, size, cfo, all);
    for s in 1..4u64 {
        let mut out = vec![0u8; 0x10000];
        assert_eq!(chunk_cache_lookup(file, size, cfo + s * 0x10000, &mut out), Some(0x10000));
        assert_eq!(out[..], plain[(s * 0x10000) as usize..((s + 1) * 0x10000) as usize], "slice {s}");
    }
    let mut out = vec![0u8; 0x10000];
    assert_eq!(chunk_cache_lookup(file, size, cfo + 0x10001, &mut out), None, "unaligned delta");
    assert_eq!(chunk_cache_lookup(file + 1, size, cfo + 0x10000, &mut out), None, "other file");
    assert_eq!(chunk_cache_lookup(file, size + 1, cfo + 0x10000, &mut out), None, "other chunk size");
    assert_eq!(chunk_cache_lookup(file, size, cfo + 0x40000, &mut out), None, "past the chunk");
}

#[test]
fn bcpack_neutral_blocks() {
    use crate::services::bcpack_fill_block;
    assert_eq!(bcpack_fill_block(1), [0x10, 0x84, 0x10, 0x84, 0, 0, 0, 0]);
    assert_eq!(bcpack_fill_block(5), [0x80, 0x80, 0, 0, 0, 0, 0, 0, 0x80, 0x80, 0, 0, 0, 0, 0, 0]);
    let b7 = u128::from_le_bytes(bcpack_fill_block(7).try_into().unwrap());
    assert_eq!(b7 & 0x7F, 0x40, "BC7 mode 6");
    let field = |pos: u32| ((b7 >> pos) & 0x7F) as u32;
    assert_eq!([field(7), field(14), field(21), field(28), field(35), field(42)], [64; 6]);
    assert_eq!([field(49), field(56)], [127, 127]);
    assert_eq!((b7 >> 63) & 3, 3, "P bits");
    assert_eq!(b7 >> 65, 0, "indices");
}

#[test]
fn getpc_shaders_compile_only_with_a_code_va() {
    use crate::gpu::{ComputeRegs, compile_native_compute, uses_getpc};
    // s_getpc_b64 s[0:1]; s_endpgm.
    let cs: Vec<u8> = [0xBE80_1F00u32, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(uses_getpc(&cs));
    assert!(!uses_getpc(&0xBF81_0000u32.to_le_bytes()));
    let regs = ComputeRegs { rsrc1: 0, rsrc2: 0, threads: [64, 1, 1], wave32: false };
    assert!(compile_native_compute(&cs, &regs, None).is_err());
    let spv = compile_native_compute(&cs, &regs, Some(0x1_2345_6000)).expect("compiles with a code VA");
    hamlet_spv::validate_spirv(&spv).expect("spirv-val");
}

type FnSrv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32, u64);
type FnUav = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const u32, u64);

unsafe fn host_of(res: *mut c_void) -> *mut u8 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(res, 11)(res) as *mut u8 }
}

/// Live GPU test: an `R8G8B8A8_UNORM_SRGB` UAV gets a storage image (mutable sRGB image with a
/// UNORM storage view), and a BC7 `0x10A` 2D array, a linear BC1 2D array and a linear RGBA8
/// mip chain upload every layer and mip into bindings 1 / 5, with 0 VVL errors / warnings.
#[cfg(windows)]
#[test]
fn vulkan_live_srgb_uav_and_array_uploads() {
    use crate::present_tests::win32::*;
    let class = wide("HamletP2cTest");
    let title = wide("Hamlet p2c test");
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
    let rt = D3D12XRuntime::new(true, None).expect("Vulkan runtime with presentation");
    let validation = std::sync::Arc::clone(&rt.vk.as_ref().unwrap().validation);
    rt.set_window_override(Some((hinst, hwnd)));
    unsafe {
        let o = Objects::new(&rt);
        let (heap, cpu) = intro::heap(o.dev, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16, 0);
        let slot = |i: u64| cpu + 32 * i;
        // sRGB UAV.
        let srgb = intro::committed(o.dev, &intro::tex2d(64, 64, 29, RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        vfn::<FnUav>(o.dev, 19)(o.dev, srgb, null_mut(), std::ptr::null(), slot(0));
        assert!(*(slot(0) as *const u64) as u32 >= 1, "storage index");
        // BC7 256x256 x4, 9 mips, SW_64KB_D; filled with BC7 mode-6 grey blocks.
        let bc7 = tex(256, 256, 4, 9, 98, 0x10A);
        let r7 = intro::committed(o.dev, &bc7);
        let len7 = crate::resource::allocation_info(&bc7).size_in_bytes as usize;
        let blk = crate::services::bcpack_fill_block(7);
        let p7 = host_of(r7);
        for i in 0..len7 {
            *p7.add(i) = blk[i % 16];
        }
        vfn::<FnSrv>(o.dev, 18)(o.dev, r7, std::ptr::null(), slot(1));
        // Linear BC1 256x256 x3, 9 mips, viewed as slices 1..2 from mip 1.
        let bc1 = tex(256, 256, 3, 9, 71, 0);
        let r1 = intro::committed(o.dev, &bc1);
        let mut v = [0u32; 10];
        v[0] = 71;
        v[1] = 5; // TEXTURE2DARRAY
        v[4] = 1; // MostDetailedMip
        v[5] = u32::MAX; // MipLevels
        v[6] = 1; // FirstArraySlice
        v[7] = 2; // ArraySize
        vfn::<FnSrv>(o.dev, 18)(o.dev, r1, v.as_ptr(), slot(2));
        // Linear RGBA8 100x60 with 4 mips.
        let rgba = tex(100, 60, 1, 4, 28, 0);
        let r8 = intro::committed(o.dev, &rgba);
        vfn::<FnSrv>(o.dev, 18)(o.dev, r8, std::ptr::null(), slot(3));
        for i in 1..4 {
            assert!(*(slot(i) as *const u64) as u32 >= hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE, "slot {i} has a frontend index");
        }
        for f in 0..2 {
            o.record_and_execute(f, [0.1, 0.2, 0.3, 1.0]);
            assert_eq!(o.present(), S_OK);
            pump();
        }
        rt.with_presenter(|_, vk| vk.device.device_wait_idle()).expect("presenter").expect("idle");
        let rep = rt.presentation_report();
        let tr = rt.texture_report();
        eprintln!("presentation: {rep:?}\ntextures: {tr:?}");
        assert_eq!(rep.failure, None);
        assert_eq!((rep.storage_failures, rep.texture_upload_failures), (0, 0), "{rep:?}");
        assert!(rep.storage_targets >= 1);
        assert!(rep.texture_uploads >= 3, "{rep:?}");
        assert_eq!((tr.tiled_views, tr.detile_errors), (1, 0), "{tr:?}");
        assert!(tr.array_views >= 2, "{tr:?}");
        for r in [srgb, r7, r1, r8, heap] {
            release(r);
        }
        o.release_all();
    }
    rt.shutdown_presentation();
    drop(rt);
    unsafe {
        DestroyWindow(hwnd);
        UnregisterClassW(class.as_ptr(), hinst);
    }
    pump();
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}
