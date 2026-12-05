//! Compute dispatch, page-mapping and UAV tests (milestone 6 phase 2A).

use super::*;
use crate::cmd::{
    self, ComputeRootState, PAGE_MAPPING_FLAG_2MB_PAGES, PAGE_MAPPING_RANGE_CONSTANT, PAGE_MAPPING_RANGE_INCREMENTING, PAGE_MAPPING_RANGE_NULL,
    PAGE_MAPPING_RANGE_SKIP, PageMapStep, PageMappingRange, expand_page_ranges, pack_compute_user_sgprs,
};
use crate::com::*;
use crate::gpu::{ComputeRegs, RootLayout};
use crate::present_tests::{FnCreate3, Objects, intro, release, vfn};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{GlobalMemOp, Operand, VectorAlu2Op, VectorAlu3Op};
use hamlet_vk::{GuestPageRemap, RecordedCmd};
use std::ffi::c_void;
use std::ptr::null_mut;

/// Cache migration helper (m6 p3lb): prints `live <file stem>` for every `*.bin` blob in
/// `HAMLET_DISASM_DIR` whose launch-time instance id (`v1` / `v3`) may be read. Those are the
/// vertex programs whose module changed with the `InstanceIndex - BaseInstance` fix.
#[test]
#[ignore]
fn instance_id_scan() {
    let Some(dir) = std::env::var_os("HAMLET_DISASM_DIR") else { return };
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "bin") {
            let b = std::fs::read(&p).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            match hamlet_rdna::decode_program(&w) {
                Ok(prog) if hamlet_ir::vgpr_live_in(&prog, 1) || hamlet_ir::vgpr_live_in(&prog, 3) => println!("live {stem}"),
                Ok(_) => println!("dead {stem}"),
                Err(_) => println!("undecoded {stem}"),
            }
        }
    }
}

/// Cache migration helper (m6 p3m2): classifies every `*.bin` RDNA 2 blob in `HAMLET_DISASM_DIR`
/// by whether CFG-wide inline-sampler propagation (`across`) or non-zero fixed slot decoding (`slot`)
/// changes its sampler lookup.
#[test]
#[ignore]
fn sampler_bug_scan() {
    let Some(dir) = std::env::var_os("HAMLET_DISASM_DIR") else { return };
    let opts = hamlet_ir::CompileOptions::default();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "bin") {
            let b = std::fs::read(&p).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            match hamlet_rdna::decode_program(&w).ok().and_then(|prog| hamlet_ir::lower_program(&prog, &opts).ok()) {
                Some(ir) => {
                    let (across, slot) = hamlet_spv::emit::sampler_fix_impact(&ir);
                    let tag = match (across, slot) {
                        (true, true) => "across_slot",
                        (true, false) => "across",
                        (false, true) => "slot",
                        (false, false) => "clean",
                    };
                    println!("{tag} {stem}");
                }
                None => println!("undecoded {stem}"),
            }
        }
    }
}

/// Cache migration helper (m6 p3m2): prints `atomic64 <file stem>` for every `*.bin` blob in
/// `HAMLET_DISASM_DIR` containing a 64-bit `image_atomic_*`.
#[test]
#[ignore]
fn atomic64_scan() {
    let Some(dir) = std::env::var_os("HAMLET_DISASM_DIR") else { return };
    let opts = hamlet_ir::CompileOptions::default();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "bin") {
            let b = std::fs::read(&p).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            if let Some(ir) = hamlet_rdna::decode_program(&w).ok().and_then(|prog| hamlet_ir::lower_program(&prog, &opts).ok()) {
                if hamlet_spv::emit::has_image_atomic64(&ir) {
                    println!("atomic64 {stem}");
                }
            }
        }
    }
}

/// Diagnosis helper: `HAMLET_DISASM_DIR=<dir> cargo test -p hamlet-d3d12x disasm_dir -- --ignored
/// --nocapture` prints Hamlet's decode of every `*.bin` RDNA 2 blob in the directory.
#[test]
#[ignore]
fn disasm_dir() {
    let Some(dir) = std::env::var_os("HAMLET_DISASM_DIR") else { return };
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "bin") {
            let b = std::fs::read(&p).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            println!("== {}", p.display());
            match hamlet_rdna::decode_program(&w) {
                Ok(prog) => print!("{}", prog.disassemble()),
                Err(err) => println!("decode error: {err:?}"),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Packet / ABI
// ---------------------------------------------------------------------------------------------

fn packet(threads: [u32; 3], rsrc1: u32, rsrc2: u32) -> Vec<u8> {
    [0x4005_cf00u32, 0x6c09_0102, 0, threads[0] | threads[1] << 16, threads[2], rsrc1, rsrc2].iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The two packets measured on the title's dispatched compute PSOs.
#[test]
fn compute_packet_decodes_measured_registers() {
    let a = ComputeRegs::from_packet(&packet([8, 8, 1], 0x402c_0349, 0xb8c)).unwrap();
    assert_eq!(a.threads, [8, 8, 1]);
    let abi = a.abi();
    assert_eq!(abi.user_sgpr_count, 6);
    assert_eq!((abi.workgroup_id_sgpr(0), abi.workgroup_id_sgpr(1), abi.workgroup_id_sgpr(2)), (Some(6), Some(7), Some(8)));
    assert_eq!(abi.tidig_comp_cnt, 1, "v0 = x, v1 = y");
    let b = ComputeRegs::from_packet(&packet([128, 1, 1], 0x402c_0343, 0x8c)).unwrap();
    assert_eq!(b.threads, [128, 1, 1]);
    assert_eq!((b.abi().workgroup_id_sgpr(0), b.abi().workgroup_id_sgpr(1)), (Some(6), None));
    assert!(!a.wave32 && a.wave_size() == 64);
    // m6 p3c: `+0x10 = 0x0010_0001` is Z = 1 of a wave32 program (measured), not Z = 1,048,577.
    let mut w = packet([32, 1, 1], 0x402c_0345, 0x8c);
    w[0x10..0x14].copy_from_slice(&0x0010_0001u32.to_le_bytes());
    let c = ComputeRegs::from_packet(&w).unwrap();
    assert_eq!((c.threads, c.wave32, c.wave_size()), ([32, 1, 1], true, 32));
    assert!(c.abi().wave32);
    w[0x10..0x14].copy_from_slice(&0x0030_0001u32.to_le_bytes());
    assert!(ComputeRegs::from_packet(&w).is_none(), "undecoded high bits");
    // Too short, zero-sized and oversized groups are rejected.
    assert!(ComputeRegs::from_packet(&[0u8; 20]).is_none());
    assert!(ComputeRegs::from_packet(&packet([0, 8, 1], 0, 0)).is_none());
    assert!(ComputeRegs::from_packet(&packet([64, 64, 1], 0, 0)).is_none());
}

#[test]
fn compute_root_data_fills_the_last_user_sgprs() {
    // Two tables (1 dword each): parameter 1 lands in s5 of 6, parameter 0 in s4.
    let layout = RootLayout::from_params(&[(0, 1, 0, 0, 0), (0, 1, 0, 0, 0)], 0);
    let mut root = ComputeRootState { root_layout: Some(layout), ..Default::default() };
    root.root_data[0] = 0x1111;
    root.root_data[1] = 0x2222;
    let s = pack_compute_user_sgprs(6, &root, Default::default()).unwrap();
    assert_eq!((s[4], s[5]), (0x1111, 0x2222));
    assert_eq!(&s[..4], &[0; 4]);
    // A root UAV (2 dwords) with 6 user SGPRs sits in s4:s5.
    let uav = ComputeRootState { root_layout: Some(RootLayout::from_params(&[(4, 2, 0, 0, 0)], 0)), ..Default::default() };
    assert!(pack_compute_user_sgprs(6, &uav, Default::default()).is_some());
    // More root dwords than user SGPRs cannot be packed.
    let big = ComputeRootState { root_layout: Some(RootLayout::from_params(&[(1, 8, 0, 0, 0)], 0)), ..Default::default() };
    assert!(pack_compute_user_sgprs(6, &big, Default::default()).is_none());
}

// ---------------------------------------------------------------------------------------------
// Page-mapping range walker
// ---------------------------------------------------------------------------------------------

const P: u64 = 0x1_0000;

fn range(range_type: u32, start: u32, count: u32) -> PageMappingRange {
    PageMappingRange { range_type, start_page_index_in_pool: start, page_count: count }
}

#[test]
fn page_ranges_expand_every_range_type() {
    let dst = 0x10_0000_0000u64;
    let pool = 0x20_0000_0000u64;
    let r = [
        range(PAGE_MAPPING_RANGE_INCREMENTING, 2, 3),
        range(PAGE_MAPPING_RANGE_SKIP, 0, 2),
        range(PAGE_MAPPING_RANGE_CONSTANT, 7, 4),
        range(PAGE_MAPPING_RANGE_NULL, 0, 1),
    ];
    let s = expand_page_ranges(dst, &r, pool, 8, 0).unwrap();
    assert_eq!(
        s,
        vec![
            PageMapStep { dst_va: dst, src_va: Some(pool + 2 * P), pages: 3, constant: false },
            PageMapStep { dst_va: dst + 5 * P, src_va: Some(pool + 7 * P), pages: 4, constant: true },
            PageMapStep { dst_va: dst + 9 * P, src_va: None, pages: 1, constant: false },
        ]
    );
    // 2 MiB pages: 32 x 64 KiB each.
    let big = expand_page_ranges(0, &[range(PAGE_MAPPING_RANGE_INCREMENTING, 1, 2)], pool, 4, PAGE_MAPPING_FLAG_2MB_PAGES).unwrap();
    assert_eq!(big, vec![PageMapStep { dst_va: 0, src_va: Some(pool + 32 * P), pages: 64, constant: false }]);
}

#[test]
fn page_ranges_reject_out_of_pool_and_bad_input() {
    let pool = 0x20_0000_0000u64;
    assert_eq!(expand_page_ranges(0, &[range(PAGE_MAPPING_RANGE_INCREMENTING, 6, 3)], pool, 8, 0), Err(E_INVALIDARG));
    assert_eq!(expand_page_ranges(0, &[range(PAGE_MAPPING_RANGE_CONSTANT, 8, 1)], pool, 8, 0), Err(E_INVALIDARG));
    assert_eq!(expand_page_ranges(0, &[range(9, 0, 1)], pool, 8, 0), Err(E_INVALIDARG));
    assert_eq!(expand_page_ranges(0x1234, &[range(PAGE_MAPPING_RANGE_NULL, 0, 1)], pool, 8, 0), Err(E_INVALIDARG));
    assert!(expand_page_ranges(P, &[range(PAGE_MAPPING_RANGE_CONSTANT, 7, 100)], pool, 8, 0).is_ok(), "constant uses one pool page");
}

type FnCopyMappings = unsafe extern "system" fn(*mut c_void, u64, u32, *const PageMappingRange, u64, u32, u32) -> HResult;
type FnBatch = unsafe extern "system" fn(*mut c_void, u32, *const cmd::PageMappingBatch, u64, u32, u32) -> HResult;
type FnClear = unsafe extern "system" fn(*mut c_void, u64, u32, u32) -> HResult;

unsafe fn gpu_va(res: *mut c_void) -> u64 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(res, 11)(res) }
}

/// Slots 29..31 validate, translate into guest pages and land in the frame stream after the
/// lists executed before them.
#[test]
fn page_mappings_are_queue_ordered_guest_remaps() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let dst = intro::committed(o.dev, &intro::buffer(4 * P));
        let pool = intro::committed(o.dev, &intro::buffer(8 * P));
        let (dva, pva) = (gpu_va(dst), gpu_va(pool));
        // The destination is GPU-addressed already (as a root UAV would make it).
        assert_ne!(rt.gpu.guest_va(dva), 0);
        o.record_and_execute(0, [0.0; 4]);
        let before = rt.pending_frame_cmds().len();
        let ranges = [range(PAGE_MAPPING_RANGE_INCREMENTING, 3, 2), range(PAGE_MAPPING_RANGE_NULL, 0, 1)];
        assert_eq!(vfn::<FnCopyMappings>(o.queue, 29)(o.queue, dva, 2, ranges.as_ptr(), pva, 8, 0), S_OK);
        let batch = [cmd::PageMappingBatch { destination_address: dva + 3 * P, range_count: 1, _pad: 0, p_ranges: &range(PAGE_MAPPING_RANGE_CONSTANT, 0, 1) }];
        assert_eq!(vfn::<FnBatch>(o.queue, 31)(o.queue, 1, batch.as_ptr(), pva, 8, 1), S_OK);
        assert_eq!(vfn::<FnClear>(o.queue, 30)(o.queue, dva, 1, 0), S_OK);
        // Out-of-pool index: rejected, nothing recorded.
        let bad = [range(PAGE_MAPPING_RANGE_INCREMENTING, 7, 2)];
        assert_eq!(vfn::<FnCopyMappings>(o.queue, 29)(o.queue, dva, 1, bad.as_ptr(), pva, 8, 0), E_INVALIDARG);

        let cmds = rt.pending_frame_cmds();
        let page = |va: u64| (rt.gpu.guest_va(va) >> 16) as u32;
        assert_eq!(
            &cmds[before..],
            &[
                RecordedCmd::RemapGuestPages {
                    remaps: vec![
                        GuestPageRemap { dst_page: page(dva), src_page: page(pva + 3 * P), count: 2, constant: false, src_host: 0 },
                        GuestPageRemap { dst_page: page(dva + 2 * P), src_page: 0, count: 1, constant: false, src_host: 0 },
                    ],
                    no_hazard: false,
                },
                RecordedCmd::RemapGuestPages {
                    remaps: vec![GuestPageRemap { dst_page: page(dva + 3 * P), src_page: page(pva), count: 1, constant: true, src_host: 0 }],
                    no_hazard: true,
                },
                RecordedCmd::RemapGuestPages { remaps: vec![GuestPageRemap { dst_page: page(dva), src_page: 0, count: 1, constant: false, src_host: 0 }], no_hazard: false },
            ]
        );
        let rep = rt.presentation_report();
        assert_eq!((rep.page_mapping_calls, rep.page_mapping_mapped_pages, rep.page_mapping_unmapped_pages, rep.page_mapping_rejected), (4, 3, 2, 1));
        release(dst);
        release(pool);
        o.release_all();
    }
}

// ---------------------------------------------------------------------------------------------
// PSO binding, UAV slots and target SRVs
// ---------------------------------------------------------------------------------------------

/// A test kernel with the title's compute ABI (6 user SGPRs, `TGID_X` in s6, 64x1x1): writes
/// `id ^ 0xA5A5_0000` to `root UAV (s4:s5) + 4 * id`, `id = tgid_x * 64 + local_x`.
fn store_kernel() -> Vec<u8> {
    let mut a = RdnaAssembler::new();
    a.vop3(VectorAlu3Op::LshlAddU32, 1, Operand::Sgpr(6), Operand::InlineInt(6), Operand::Vgpr(0));
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(2), 1);
    a.vop2(VectorAlu2Op::XorB32, 3, Operand::Literal(0xA5A5_0000), 1);
    a.global_mem(GlobalMemOp::StoreDword, 0, 2, 3, Some(4), 0);
    a.s_endpgm();
    a.finish().iter().flat_map(|w| w.to_le_bytes()).collect()
}

const KERNEL_RSRC1: u32 = 0x402c_0341;
const KERNEL_RSRC2: u32 = 0x8c;

unsafe fn compute_pso(dev: *mut c_void, rs: *mut c_void, packet: &[u8], cs: &[u8]) -> *mut c_void {
    use crate::pso::{DeserializeComputePsoX, DeserializeShaderX};
    let d = DeserializeComputePsoX {
        p_root_signature: rs,
        p_packet: packet.as_ptr() as *mut c_void,
        packet_size: packet.len(),
        p_meta_data: null_mut(),
        meta_data_size: 0,
        cs: DeserializeShaderX { p_gpu_instructions: cs.as_ptr(), gpu_instructions_size: cs.len(), p_meta_data: std::ptr::null(), meta_data_size: 0 },
    };
    let mut p = null_mut();
    unsafe { assert_eq!(vfn::<FnCreate3>(dev, 67)(dev, &d as *const _ as _, &Guid::default(), &mut p), S_OK) };
    p
}

/// Root signature with one root UAV (2 dwords).
unsafe fn uav_root(dev: *mut c_void) -> *mut c_void {
    unsafe { intro::root_signature(dev, &[intro::root_param([(0, 4), (8, 0), (16, 0), (24, 0)])], 0) }
}

/// Record `SetComputeRootSignature` + root UAV `va` + `SetPipelineState(pso)` + `Dispatch(groups)`.
unsafe fn record_dispatch(l: *mut c_void, rs: *mut c_void, pso: *mut c_void, va: u64, groups: u32) {
    unsafe {
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(l, 33)(l, rs);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u64)>(l, 45)(l, 0, va);
        vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(l, 25)(l, pso);
        vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32)>(l, 14)(l, groups, 1, 1);
    }
}

#[test]
fn compute_pso_binds_separately_and_dispatch_carries_root_sgprs() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let rs = uav_root(o.dev);
        let pso = compute_pso(o.dev, rs, &packet([64, 1, 1], KERNEL_RSRC1, KERNEL_RSRC2), &store_kernel());
        let buf = intro::committed(o.dev, &intro::buffer(P));
        let va = gpu_va(buf);
        record_dispatch(o.list, rs, pso, va, 4);
        let cmds = rt.pending_frame_cmds();
        assert!(cmds.is_empty(), "not executed yet");
        let lc = match &crate::proxy::obj(o.list).state {
            crate::proxy::ProxyState::CommandList(c) => c,
            _ => unreachable!(),
        };
        let rec = lc.recorded();
        // A compute PSO never reaches the graphics binding.
        assert!(!rec.iter().any(|c| matches!(c, RecordedCmd::SetPipelineState(p) if *p == pso as usize)));
        let g = rt.gpu.guest_va(va);
        assert_eq!(
            &rec[rec.len() - 3..],
            &[
                RecordedCmd::SetComputePipelineState(pso as usize),
                RecordedCmd::SetComputeUserSgprs {
                    sgprs: [0, 0, 0, 0, g as u32, (g >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    page_table_bda: 0,
                    shader_id: 0
                },
                RecordedCmd::Dispatch { x: 4, y: 1, z: 1 },
            ]
        );
        assert_eq!(rt.compute_cache.compiles.load(std::sync::atomic::Ordering::Relaxed), 1);
        release(buf);
        release(pso);
        release(rs);
        o.release_all();
    }
}

type FnUav = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const u32, u64);

#[test]
fn texture_uav_gets_a_storage_slot_and_raw_srv_of_a_target_samples_it() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let (heap, cpu) = intro::heap(o.dev, DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16, 0);
        // A colour target placed at a known address; a UAV of it and a raw SRV of the same memory.
        let backing = intro::committed(o.dev, &intro::buffer(16 * P));
        let at = gpu_va(backing);
        let mut rtex = null_mut();
        let desc = intro::tex2d(256, 256, 28, RESOURCE_FLAG_ALLOW_RENDER_TARGET | RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert_eq!(vfn::<intro::FnPlacedX>(o.dev, 44)(o.dev, at, &desc, 0, std::ptr::null(), &Guid::default(), &mut rtex), S_OK);
        vfn::<FnUav>(o.dev, 19)(o.dev, rtex, null_mut(), std::ptr::null(), cpu);
        let uav_slot = *(cpu as *const u64) as u32;
        assert!(uav_slot >= 1, "texture UAV dword 0 is a storage index");
        assert_eq!(rt.gpu.take_pending_storage().len(), 1);
        let target = rt.target_desc(rtex, false).unwrap();
        let mut raw = [0u8; 64];
        raw[0..4].copy_from_slice(&28u32.to_le_bytes());
        raw[4..8].copy_from_slice(&4u32.to_le_bytes()); // TEXTURE2D
        raw[40..48].copy_from_slice(&at.to_le_bytes());
        vfn::<intro::FnPlacedRawSrv>(o.dev, 70)(o.dev, &desc, raw.as_ptr(), cpu + 32);
        assert_eq!(*((cpu + 32) as *const u64) as u32, target.srv_index, "raw SRV at the target's address samples its image");
        release(rtex);
        release(backing);
        release(heap);
        o.release_all();
    }
}

// ---------------------------------------------------------------------------------------------
// Live RX 7800 XT: vkCmdDispatch + queue-ordered page remap, 0 VVL messages
// ---------------------------------------------------------------------------------------------

/// Live GPU test: the store kernel is dispatched by `vkCmdDispatch` through the D3D12.X COM
/// path (deserialized compute PSO, root UAV, `Dispatch`) and writes title (host) memory through
/// the guest page table. A second frame remaps the destination's first page onto a pool page
/// with `CopyPageMappingsX` before the same dispatch, so those writes land in the pool page.
/// VVL with synchronization validation must stay at 0 errors and 0 warnings.
#[cfg(windows)]
#[test]
fn vulkan_live_compute_dispatch_and_page_remap() {
    use crate::present_tests::win32::*;
    let class = wide("HamletComputeTest");
    let title = wide("Hamlet compute test");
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
    const GROUPS: u32 = 4;
    const N: usize = GROUPS as usize * 64;
    let expect = |i: usize| i as u32 ^ 0xA5A5_0000;
    unsafe {
        let o = Objects::new(&rt);
        let rs = uav_root(o.dev);
        let pso = compute_pso(o.dev, rs, &packet([64, 1, 1], KERNEL_RSRC1, KERNEL_RSRC2), &store_kernel());
        let dst = intro::committed(o.dev, &intro::buffer(2 * P));
        let pool = intro::committed(o.dev, &intro::buffer(2 * P));
        let (dva, pva) = (gpu_va(dst), gpu_va(pool));
        let reset = |l: *mut c_void| assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(l, 10)(l, o.alloc, null_mut()), S_OK);
        let close_execute = |l: *mut c_void| {
            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(l, 9)(l), S_OK);
            let lists = [l];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(o.queue, 10)(o.queue, 1, lists.as_ptr());
        };
        let wait_idle = || rt.with_presenter(|_, vk| vk.device.device_wait_idle()).expect("presenter").expect("idle");
        let words = |va: u64| std::slice::from_raw_parts(va as *const u32, N).to_vec();

        // Frame 1: plain dispatch into dst.
        record_dispatch(o.list, rs, pso, dva, GROUPS);
        close_execute(o.list);
        assert_eq!(o.present(), S_OK);
        pump();
        wait_idle();
        let got = words(dva);
        assert!((0..N).all(|i| got[i] == expect(i)), "dispatch output: {:x?}", &got[..8]);

        // Frame 2: clear dst, remap its first page onto pool page 1, dispatch again.
        std::ptr::write_bytes(dva as *mut u8, 0, 2 * P as usize);
        let r = [range(PAGE_MAPPING_RANGE_INCREMENTING, 1, 1)];
        assert_eq!(vfn::<FnCopyMappings>(o.queue, 29)(o.queue, dva, 1, r.as_ptr(), pva, 2, 0), S_OK);
        reset(o.list);
        record_dispatch(o.list, rs, pso, dva, GROUPS);
        close_execute(o.list);
        assert_eq!(o.present(), S_OK);
        pump();
        wait_idle();
        let (d, p) = (words(dva), words(pva + P));
        assert!(d.iter().all(|&w| w == 0), "remapped page must not receive writes: {:x?}", &d[..8]);
        assert!((0..N).all(|i| p[i] == expect(i)), "pool page output: {:x?}", &p[..8]);

        let rep = rt.presentation_report();
        eprintln!("presentation report: {rep:?}");
        assert_eq!(rep.gpu_dispatches, 2, "{rep:?}");
        assert_eq!((rep.page_remaps_replayed, rep.page_table_entries_remapped), (1, 1));
        release(dst);
        release(pool);
        release(pso);
        release(rs);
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

/// Phase 3A-2 live: `ExecuteIndirect(DISPATCH)` and `ExecuteIndirect(X_DISPATCH_L2)` run the
/// bound compute PSO with the group counts read on the GPU from the title's argument buffer
/// (`vkCmdDispatchIndirect` on the imported buffer), with VVL (sync validation on) at 0 / 0.
#[test]
fn vulkan_live_execute_indirect_dispatch() {
    use crate::p3a2_tests::{FnExecuteIndirect, command_signature};
    use crate::present_tests::win32::*;
    let class = wide("HamletIndirectTest");
    let title = wide("Hamlet indirect test");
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
    let expect = |i: usize| i as u32 ^ 0xA5A5_0000;
    unsafe {
        let o = Objects::new(&rt);
        let rs = uav_root(o.dev);
        let pso = compute_pso(o.dev, rs, &packet([64, 1, 1], KERNEL_RSRC1, KERNEL_RSRC2), &store_kernel());
        let dst = intro::committed(o.dev, &intro::buffer(2 * P));
        let args = intro::committed(o.dev, &intro::buffer(P));
        let (dva, ava) = (gpu_va(dst), gpu_va(args));
        let sig_dispatch = command_signature(o.dev, 12, 2);
        let sig_l2 = command_signature(o.dev, 12, 105);
        let reset = |l: *mut c_void| assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(l, 10)(l, o.alloc, null_mut()), S_OK);
        let close_execute = |l: *mut c_void| {
            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(l, 9)(l), S_OK);
            let lists = [l];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(o.queue, 10)(o.queue, 1, lists.as_ptr());
        };
        let wait_idle = || rt.with_presenter(|_, vk| vk.device.device_wait_idle()).expect("presenter").expect("idle");
        let words = |va: u64, n: usize| std::slice::from_raw_parts(va as *const u32, n).to_vec();
        let ei = vfn::<FnExecuteIndirect>(o.list, 61);
        let bind = |l: *mut c_void| {
            vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(l, 33)(l, rs);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u64)>(l, 45)(l, 0, dva);
            vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(l, 25)(l, pso);
        };

        // Frame 1: DISPATCH with {4, 1, 1} at +256.
        std::ptr::copy_nonoverlapping([4u32, 1, 1].as_ptr(), (ava + 256) as *mut u32, 3);
        bind(o.list);
        ei(o.list, sig_dispatch, 1, args, 256, null_mut(), 0);
        close_execute(o.list);
        assert_eq!(o.present(), S_OK);
        pump();
        wait_idle();
        let got = words(dva, 4 * 64);
        assert!((0..4 * 64).all(|i| got[i] == expect(i)), "indirect dispatch output: {:x?}", &got[..8]);
        assert_eq!(words(dva + 4 * 4 * 64, 64), vec![0u32; 64], "exactly 4 groups ran");

        // Frame 2: X_DISPATCH_L2 with {2, 1, 1}; dst cleared first.
        std::ptr::write_bytes(dva as *mut u8, 0, 2 * P as usize);
        std::ptr::copy_nonoverlapping([2u32, 1, 1].as_ptr(), (ava + 1024) as *mut u32, 3);
        reset(o.list);
        bind(o.list);
        ei(o.list, sig_l2, 1, args, 1024, null_mut(), 0);
        close_execute(o.list);
        assert_eq!(o.present(), S_OK);
        pump();
        wait_idle();
        let got = words(dva, 3 * 64);
        assert!((0..2 * 64).all(|i| got[i] == expect(i)), "X_DISPATCH_L2 output: {:x?}", &got[..8]);
        assert!(got[2 * 64..].iter().all(|&w| w == 0), "exactly 2 groups ran");

        let rep = rt.presentation_report();
        eprintln!("presentation report: {rep:?}");
        assert_eq!((rep.indirect_dispatches, rep.gpu_dispatches), (2, 2), "{rep:?}");
        assert_eq!(rep.indirect_skipped, [0; 4]);
        for p in [sig_dispatch, sig_l2, args, dst, pso, rs] {
            release(p);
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

// ---------------------------------------------------------------------------------------------
// Typed buffer views (m6 phase 3G)
// ---------------------------------------------------------------------------------------------

/// DXGI formats and their Hamlet typed-buffer format words; a typed view carries the element
/// size as its stride, the element count as its records and the word in dword 3.
#[test]
fn typed_buffer_views_carry_stride_records_and_format() {
    use crate::resource::typed_buffer_word_of as word;
    use hamlet_spv::emit::{TYPED_FLOAT, TYPED_PACKED, TYPED_UINT, TYPED_UNORM, TYPED_W8, TYPED_W16, TYPED_W32, typed_buffer_bytes, typed_buffer_word as w};
    assert_eq!(word(42), Some(w(TYPED_W32, 1, TYPED_UINT)), "R32_UINT");
    assert_eq!(word(57), Some(w(TYPED_W16, 1, TYPED_UINT)), "R16_UINT");
    assert_eq!(word(10), Some(w(TYPED_W16, 4, TYPED_FLOAT)), "R16G16B16A16_FLOAT");
    assert_eq!(word(28), Some(w(TYPED_W8, 4, TYPED_UNORM)), "R8G8B8A8_UNORM");
    assert_eq!(word(24), Some(w(TYPED_PACKED, 4, TYPED_UNORM)), "R10G10B10A2_UNORM");
    assert_eq!(word(26), Some(w(TYPED_PACKED, 3, TYPED_FLOAT)), "R11G11B10_FLOAT");
    assert_eq!(word(0), None, "UNKNOWN");
    assert_eq!(word(71), None, "BC1");
    // Every mapped format's element size agrees with the resource footprint math.
    for f in 1..=116u32 {
        if let Some(wd) = word(f) {
            assert_eq!(typed_buffer_bytes(wd), Some(crate::resource::format_block_info(f).0), "DXGI format {f}");
        }
    }

    let rt = D3D12XRuntime::new(false, None).unwrap();
    let mem = crate::sys::HostAlloc::new(0x10000).unwrap();
    let host = mem.ptr() as u64;
    rt.gpu.register_range(host, 0x10000);
    let g = rt.gpu.guest_va(host);
    assert_ne!(g, 0);
    let fields = |s: [u64; 2]| (s[0] & 0xFFFF_FFFF_FFFF, (s[0] >> 48) & 0x3FFF, s[1] as u32, (s[1] >> 32) as u32);
    // Typed R16_UINT, 100 elements from element 8: base advances by 8 elements of 2 bytes.
    assert_eq!(fields(rt.buffer_view(host, 57, 8, 100, 0, false)), (g + 16, 2, 100, w(TYPED_W16, 1, TYPED_UINT)));
    // Typed R32G32B32A32_FLOAT.
    assert_eq!(fields(rt.buffer_view(host, 2, 1, 7, 0, false)), (g + 16, 16, 7, w(TYPED_W32, 4, TYPED_FLOAT)));
    // Structured (stride 24) and raw views are unchanged: no format word.
    assert_eq!(fields(rt.buffer_view(host, 0, 2, 9, 24, false)), (g + 48, 24, 9, 0));
    assert_eq!(fields(rt.buffer_view(host, 39, 4, 64, 0, true)), (g + 16, 0, 256, 0));
    // A null resource stays a null view.
    assert_eq!(rt.buffer_view(0, 42, 0, 16, 0, false)[0] & 0xFFFF_FFFF_FFFF, 0);
    let census = crate::device::buffer_view_census().join("\n");
    assert!(census.contains("fmt=57 stride=0 typed"), "{census}");
}

/// The typed-view kernel: per invocation `id = tgid_x * 64 + local_x`, with the six views of
/// the table at the root UAV (`s4:s5`):
/// `dst32[id] = src16[id] + 1` (R16_UINT -> R32_UINT through `store_format_xyzw`),
/// `dst8[id] = id ^ 0x5A` (R8_UINT), `dstf[id] = srcf[id]` (R16G16_FLOAT -> R32G32_FLOAT),
/// `dstun[id] = (0, 1, 0.5, 1)` (R8G8B8A8_UNORM).
fn typed_kernel() -> Vec<u8> {
    use hamlet_rdna::{Inst, MubufOp, ScalarDst, SmemOp, VectorAlu1Op};
    let mut a = RdnaAssembler::new();
    for k in 0..6u8 {
        a.inst(Inst::Smem { op: SmemOp::LoadDwordx4, sdst: ScalarDst::Sgpr(12 + 4 * k), sbase: 4, soffset: None, offset: 16 * k as i32, glc: false, dlc: false });
    }
    let buf = |op, vdata, srsrc| Inst::Mubuf { op, vdata, vaddr: 1, srsrc, soffset: None, offset: 0, offen: false, idxen: true, glc: false, slc: false, dlc: false, tfe: false };
    a.vop3(VectorAlu3Op::LshlAddU32, 1, Operand::Sgpr(6), Operand::InlineInt(6), Operand::Vgpr(0));
    a.inst(buf(MubufOp::LoadFormatX, 2, 12));
    a.vop2(VectorAlu2Op::AddNcU32, 3, Operand::InlineInt(1), 2);
    for r in 4..7 {
        a.vop1(VectorAlu1Op::MovB32, r, Operand::Vgpr(3));
    }
    a.inst(buf(MubufOp::StoreFormatXyzw, 3, 16));
    a.vop2(VectorAlu2Op::XorB32, 7, Operand::Literal(0x5A), 1);
    a.inst(buf(MubufOp::StoreFormatX, 7, 20));
    a.inst(buf(MubufOp::LoadFormatXy, 8, 24));
    a.inst(buf(MubufOp::StoreFormatXy, 8, 28));
    for (r, f) in [(10u8, 0.0f32), (11, 1.0), (12, 0.5), (13, 1.0)] {
        a.vop1(VectorAlu1Op::MovB32, r, Operand::Literal(f.to_bits()));
    }
    a.inst(buf(MubufOp::StoreFormatXyzw, 10, 32));
    a.s_endpgm();
    a.finish().iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Live RX 7800 XT: indexed typed loads read element `index` in the view's format (not element
/// 0 as a raw dword), typed stores write exactly one element (a 4-component store into a
/// 1-component view does not touch the neighbours), 8-bit stores from all lanes of a wave land
/// in their own bytes, VVL 0 / 0.
#[test]
fn vulkan_live_typed_buffer_views() {
    use crate::present_tests::win32::*;
    let class = wide("HamletTypedTest");
    let title = wide("Hamlet typed buffer test");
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
    const GROUPS: u32 = 2;
    const N: usize = GROUPS as usize * 64;
    const GUARD: u8 = 0xEE;
    unsafe {
        let o = Objects::new(&rt);
        let rs = uav_root(o.dev);
        let pso = compute_pso(o.dev, rs, &packet([64, 1, 1], KERNEL_RSRC1, KERNEL_RSRC2), &typed_kernel());
        let table = intro::committed(o.dev, &intro::buffer(P));
        let data = intro::committed(o.dev, &intro::buffer(P));
        let (tva, dva) = (gpu_va(table), gpu_va(data));
        std::ptr::write_bytes(dva as *mut u8, GUARD, P as usize);
        // Six regions of the data buffer, 0x1000 apart.
        let at = |k: u64| dva + 0x1000 * k;
        let src16 = std::slice::from_raw_parts_mut(at(0) as *mut u16, N);
        let srcf = std::slice::from_raw_parts_mut(at(3) as *mut u16, 2 * N);
        // f16 bits of small non-negative integers and 0.5 (exact in f16).
        let half = |x: f32| -> u16 {
            let b = x.to_bits();
            if x == 0.0 { 0 } else { ((((b >> 23) & 0xFF) as i32 - 127 + 15) as u16) << 10 | ((b >> 13) & 0x3FF) as u16 }
        };
        for i in 0..N {
            src16[i] = (i * 3 + 7) as u16 | 0x8000 * (i as u16 & 1);
            srcf[2 * i] = half(i as f32);
            srcf[2 * i + 1] = half(0.5);
        }
        // DXGI: R16_UINT 57, R32_UINT 42, R8_UINT 62, R16G16_FLOAT 34, R32G32_FLOAT 16, R8G8B8A8_UNORM 28.
        let views = [(0u64, 57u32, 2u64), (1, 42, 4), (2, 62, 1), (3, 34, 4), (4, 16, 8), (5, 28, 4)];
        for (k, format, elem) in views {
            let slot = rt.buffer_view(at(k), format, 0, N as u32, 0, false);
            assert_eq!((slot[0] >> 48) & 0x3FFF, elem, "format {format} stride");
            std::ptr::copy_nonoverlapping(slot.as_ptr(), (tva + 16 * k) as *mut u64, 2);
        }
        record_dispatch(o.list, rs, pso, tva, GROUPS);
        assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(o.list, 9)(o.list), S_OK);
        let lists = [o.list];
        vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(o.queue, 10)(o.queue, 1, lists.as_ptr());
        assert_eq!(o.present(), S_OK);
        pump();
        rt.with_presenter(|_, vk| vk.device.device_wait_idle()).expect("presenter").expect("idle");

        let bytes = |k: u64, n: usize| std::slice::from_raw_parts(at(k) as *const u8, n).to_vec();
        let dst32 = std::slice::from_raw_parts(at(1) as *const u32, N + 4);
        for i in 0..N {
            assert_eq!(dst32[i], src16[i] as u32 + 1, "dst32[{i}] = src16[{i}] + 1 (zero-extended 16-bit element)");
        }
        assert!(dst32[N..].iter().all(|&w| w == u32::from_le_bytes([GUARD; 4])), "store_format_xyzw into R32_UINT wrote past element {}: {:x?}", N - 1, &dst32[N..]);
        let d8 = bytes(2, N + 8);
        for i in 0..N {
            assert_eq!(d8[i], (i as u8) ^ 0x5A, "dst8[{i}]");
        }
        assert!(d8[N..].iter().all(|&b| b == GUARD), "R8 store wrote past the last element: {:x?}", &d8[N..]);
        let df = std::slice::from_raw_parts(at(4) as *const f32, 2 * N + 2);
        for i in 0..N {
            assert_eq!((df[2 * i], df[2 * i + 1]), (i as f32, 0.5), "dstf[{i}]");
        }
        assert_eq!(df[2 * N].to_bits(), u32::from_le_bytes([GUARD; 4]));
        let un = bytes(5, 4 * N + 4);
        for i in 0..N {
            assert_eq!(&un[4 * i..4 * i + 4], &[0, 255, 128, 255], "dstun[{i}]");
        }
        assert!(un[4 * N..].iter().all(|&b| b == GUARD));
        // The sources are untouched.
        assert_eq!(src16[5], 22 | 0x8000);

        release(table);
        release(data);
        release(pso);
        release(rs);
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
