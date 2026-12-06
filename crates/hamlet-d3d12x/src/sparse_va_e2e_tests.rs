//! Phase M7-V2 (Ticket 05) Seam A + Seam B end-to-end Vulkan 1.4 integration tests
//! (`Validation=1` + Sync Validation ON):
//!
//! - (a) `hamlet-spv`-compiled RDNA 2 compute shader executing normal and cross-64-KiB-seam
//!   `uvec4` loads/stores across physically discontiguous ReBAR + Spill pages in a live sparse
//!   `VkPageTable` + `VramMirrorPool`.
//! - (b) OOB `>= 64 GiB`, low guard `[0, 16 MiB)`, poison `[0xF000_0000, 4 GiB)`, and unmapped
//!   high-window zero-read and silent drop-write via hardware `residencyNonResidentStrict`.
//! - (c) Mid-frame remap split visibility (`UpdatePageTableEntries` between Segment 0 and
//!   Segment 1 on `VkPresenter` with `0` SyncVal hazards).
//! - (d) Bit-exact `BvhRefitPass` BLAS (cross-64-KiB-seam f32x3 + f16x4) and TLAS AABB parity
//!   between sparse **Chunk Table** mode (`null_bda == 0`) and legacy 8 MiB PT mode (`null_bda != 0`),
//!   plus 2 GiB chunk-tail & guard/poison rejection safety.
//! - (e) Safe synchronized fallback across main + worker threads, `codegen_variant()`,
//!   `spirv_disk::current_compiler_id()`, and `ComputeCompileCache` when
//!   `HAMLET_SPARSE_VA=1` + `HAMLET_VRAM_MIRROR=0`.

use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{ExpTarget, GlobalMemOp, Inst, MimgDim, MimgInst, MimgOp, Operand, ScalarDst, SmemOp, VectorAlu1Op};
use hamlet_spv::{
    codegen_variant, compile_rdna_to_spirv, set_sparse_va_override, set_sparse_va_runtime_mode,
    sparse_va_enabled, validate_spirv,
};
use hamlet_vk::ash::vk;
use hamlet_vk::bvh_refit::{BlasRefitGeom, BlasRefitJob, BvhRefitPass, TlasRefitJob};
use hamlet_vk::frame::AbiPushConstants;
use hamlet_vk::page_table::{
    GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, HIGH_FIRST, SparsePageTarget, VkPageTable,
};
use hamlet_vk::vram_mirror::{PhysicalPageKey, VramMirrorConfig, VramMirrorPool};
use hamlet_vk::{
    GpuProgress, PipelineCompileMode, RecordedCmd, RecordedFrame, VkConfig, VkContext, VkPresenter,
};
use std::time::Duration;

struct RuntimeSparseModeGuard;

impl RuntimeSparseModeGuard {
    fn new() -> Self {
        Self
    }
}

impl Drop for RuntimeSparseModeGuard {
    fn drop(&mut self) {
        set_sparse_va_override(None);
        set_sparse_va_runtime_mode(None);
    }
}

/// RDNA 2 compute shader: loads one `uvec4` from 64-bit guest VA `s[0:1]` via
/// `global_load_dwordx4` and stores it to 64-bit guest VA `s[2:3]` via `global_store_dwordx4`.
fn rdna_copy_uvec4_words() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::Sgpr(0));
    a.vop1(VectorAlu1Op::MovB32, 1, Operand::Sgpr(1));
    a.vop1(VectorAlu1Op::MovB32, 2, Operand::Sgpr(2));
    a.vop1(VectorAlu1Op::MovB32, 3, Operand::Sgpr(3));
    a.global_mem(GlobalMemOp::LoadDwordx4, 4, 0, 0, None, 0);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 4, None, 0);
    a.s_endpgm();
    a.finish()
}

fn compile_rdna_copy_uvec4_current_mode() -> Vec<u32> {
    let words = rdna_copy_uvec4_words();
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9),
            true,
        )),
        use_page_table: true,
        local_size: [1, 1, 1],
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&words, &opts).expect("compile RDNA uvec4 copy");
    validate_spirv(&compiled.spirv).expect("spirv-val vulkan1.4 RDNA uvec4 copy");
    compiled.spirv
}

/// RDNA 2 compute shader exercising `SmemOp::LoadDwordx4` (`ro = true` uniform load) from
/// `s[0:1]` followed by `GlobalMemOp::StoreDwordx4` to `s[2:3]`. Proves that under Dual Sparse VA,
/// non-GLC RDNA 2 SMEM loads lower to K$-cached scalar `s_load_b128` against the permanently-resident
/// Zero-Slab-backed RO chunk table (`page_table_bda + 256`), so unbound/guard/poison/OOB reads
/// return `[0; 4]` without faulting GFX1101 SQC/SMEM.
fn compile_rdna_smem_copy_uvec4_sparse() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(8),
        sbase: 0,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    a.vop1(VectorAlu1Op::MovB32, 2, Operand::Sgpr(2));
    a.vop1(VectorAlu1Op::MovB32, 3, Operand::Sgpr(3));
    for k in 0..4u8 {
        a.vop1(VectorAlu1Op::MovB32, 4 + k, Operand::Sgpr(8 + k));
    }
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 4, None, 0);
    a.s_endpgm();
    let words = a.finish();
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9),
            true,
        )),
        use_page_table: true,
        local_size: [1, 1, 1],
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&words, &opts).expect("compile RDNA SMEM uvec4 copy");
    validate_spirv(&compiled.spirv).expect("spirv-val vulkan1.4 RDNA SMEM uvec4 copy");
    compiled.spirv
}

fn make_sgprs(src_gva: u64, dst_gva: u64) -> [u32; 16] {
    let mut s = [0u32; 16];
    s[0] = src_gva as u32;
    s[1] = (src_gva >> 32) as u32;
    s[2] = dst_gva as u32;
    s[3] = (dst_gva >> 32) as u32;
    s
}

fn read_u32x4(bytes: &[u8]) -> [u32; 4] {
    [
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
    ]
}

fn write_u32x4(dst: &mut [u8], words: [u32; 4]) {
    for (i, w) in words.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
}

#[cfg(windows)]
fn create_hidden_test_window(class_name: &str) -> (*mut std::ffi::c_void, *mut std::ffi::c_void) {
    use std::ffi::c_void;
    use std::ptr::null_mut;

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        cls_extra: i32,
        wnd_extra: i32,
        instance: *mut c_void,
        icon: *mut c_void,
        cursor: *mut c_void,
        background: *mut c_void,
        menu_name: *const u16,
        class_name: *const u16,
        icon_sm: *mut c_void,
    }
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn RegisterClassExW(wc: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            ex: u32,
            cls: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: *mut c_void,
            menu: *mut c_void,
            inst: *mut c_void,
            param: *mut c_void,
        ) -> *mut c_void;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize;
    }
    unsafe extern "system" fn wnd_proc(
        hwnd: *mut c_void,
        msg: u32,
        wp: usize,
        lp: isize,
    ) -> isize {
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let class = wide(class_name);
    let title = wide(class_name);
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
    let _ = unsafe { RegisterClassExW(&wc) };
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            title.as_ptr(),
            0x00CF_0000,
            0,
            0,
            128,
            128,
            null_mut(),
            null_mut(),
            hinst,
            null_mut(),
        )
    };
    assert!(!hwnd.is_null(), "CreateWindowExW failed");
    (hinst, hwnd)
}

#[cfg(windows)]
fn destroy_test_window(hwnd: *mut std::ffi::c_void) {
    unsafe extern "system" {
        fn DestroyWindow(hwnd: *mut std::ffi::c_void) -> i32;
    }
    unsafe {
        DestroyWindow(hwnd);
    }
}

/// Seam A + Seam B parts (a), (b), (c):
/// Executes a real `hamlet-spv`-compiled RDNA 2 `global_load_dwordx4` + `global_store_dwordx4`
/// compute shader against a live sparse `VkPresenter` (`VkPageTable` + `VramMirrorPool`) with
/// `Validation=1` + Sync Validation ON, verifying:
///   (a) normal and cross-64-KiB-seam `uvec4` loads/stores across physically discontiguous
///       ReBAR + Spill pages,
///   (b) OOB `>= 64 GiB`, low guard `[0, 16 MiB)`, poison `[0xF000_0000, 4 GiB)`, and unmapped
///       high-window zero-read and silent drop-write, and
///   (c) mid-frame remap split visibility (`UpdatePageTableEntries` between Segment 0 and
///       Segment 1 in one frame).
#[cfg(windows)]
#[test]
fn seam_ab_sparse_va_rdna_compute_seam_guards_and_midframe_split_zero_vvl() {
    let _guard = RuntimeSparseModeGuard::new();
    set_sparse_va_override(Some(true));
    let sparse_spv = compile_rdna_copy_uvec4_current_mode();
    let sparse_smem_spv = compile_rdna_smem_copy_uvec4_sparse();
    set_sparse_va_override(None);

    let (hinst, hwnd) = create_hidden_test_window("HamletSparseE2eAbc");
    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-SparseVA-E2E-ABC".into(),
        enable_validation: true,
        enable_sync_validation: true,
        enable_presentation: true,
        ..Default::default()
    })
    .expect("VkContext with VVL + SyncVal");
    assert!(vk.caps.has_sparse_va, "RX 7800 XT must support hardware sparse VA");
    let validation = std::sync::Arc::clone(&vk.validation);

    {
        let mut presenter = VkPresenter::new_with_options(
            &vk,
            hinst,
            hwnd,
            Some(VramMirrorConfig::enabled_with_caps(256 << 20, 256 << 20)),
            Some(true),
            Some(0), // unlimited cold budget for deterministic binding
        )
        .expect("VkPresenter sparse");
        assert!(presenter.sparse_va_active(), "presenter must activate sparse VA");
        assert_eq!(
            presenter.page_table().unwrap().bvh_refit_params().null_bda,
            0,
            "sparse VkPageTable must report null_bda == 0 for Chunk Table mode"
        );
        presenter.set_pipeline_compile_mode(PipelineCompileMode::Sync);

        const COPY_PSO: usize = 0x7200_0001;
        const SMEM_COPY_PSO: usize = 0x7200_0002;
        presenter.compute_cache_mut().insert_compute(COPY_PSO, sparse_spv, 1, 32);
        presenter.compute_cache_mut().insert_compute(SMEM_COPY_PSO, sparse_smem_spv, 1, 32);

        let mirror = presenter.vram_mirror();
        let page_bytes = GUEST_PAGE_SIZE as usize;

        // Backing pages for (a) normal & cross-64-KiB-seam loads/stores across ReBAR + Spill:
        let pat_normal = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01];
        let pat_seam = [0xCAFE_0001u32, 0xCAFE_0002, 0xBEEF_0003, 0xBEEF_0004];
        let pat_a = [0xAAAA_1001u32, 0xAAAA_1002, 0xAAAA_1003, 0xAAAA_1004];
        let pat_b = [0xBBBB_2001u32, 0xBBBB_2002, 0xBBBB_2003, 0xBBBB_2004];
        let sentinel = [0xDEAD_BEEFu32; 4];

        // ReBAR source page (normal) & ReBAR first half of seam source:
        let b_norm_src = mirror
            .ensure_native_backing_for_page(0xA000, &[], true, &|dst| {
                dst.fill(0);
                write_u32x4(&mut dst[0..16], pat_normal);
                true
            })
            .expect("ReBAR normal src");
        let b_seam_src0 = mirror
            .ensure_native_backing_for_page(0xA001, &[], true, &|dst| {
                dst.fill(0);
                dst[0xFFF8..0xFFFC].copy_from_slice(&pat_seam[0].to_le_bytes());
                dst[0xFFFC..0x10000].copy_from_slice(&pat_seam[1].to_le_bytes());
                true
            })
            .expect("ReBAR seam src0");
        // Physically discontiguous Spill Slab page for second half of seam source:
        let key_seam_src1 = PhysicalPageKey(0xA002);
        let mut seam_src1_init = vec![0u8; page_bytes];
        seam_src1_init[0..4].copy_from_slice(&pat_seam[2].to_le_bytes());
        seam_src1_init[4..8].copy_from_slice(&pat_seam[3].to_le_bytes());
        let _ = mirror
            .place_in_spill_slab(key_seam_src1, &seam_src1_init, &[])
            .expect("Spill seam src1");
        let b_seam_src1 = mirror.lookup_native_binding_by_key(key_seam_src1).unwrap();

        // Output pages:
        // - Spill page for normal dst + OOB/guard zero-read verification (pre-filled with sentinel)
        let key_out_spill = PhysicalPageKey(0xA010);
        let mut out_spill_init = vec![0u8; page_bytes];
        for slot in 0..20 {
            write_u32x4(&mut out_spill_init[slot * 16..(slot + 1) * 16], sentinel);
        }
        let _ = mirror
            .place_in_spill_slab(key_out_spill, &out_spill_init, &[])
            .expect("Spill out");
        let b_out_spill = mirror.lookup_native_binding_by_key(key_out_spill).unwrap();

        // - Cross-64-KiB-seam store target: Spill page (dst0) + ReBAR page (dst1)
        let key_seam_dst0 = PhysicalPageKey(0xA011);
        let _ = mirror
            .place_in_spill_slab(key_seam_dst0, &vec![0x5Au8; page_bytes], &[])
            .expect("Spill seam dst0");
        let b_seam_dst0 = mirror.lookup_native_binding_by_key(key_seam_dst0).unwrap();
        let key_seam_dst1 = PhysicalPageKey(0xA012);
        let b_seam_dst1 = mirror
            .ensure_native_backing_for_page(key_seam_dst1.0, &[], true, &|dst| {
                dst.fill(0xA5);
                true
            })
            .expect("ReBAR seam dst1");

        // - Mid-frame remap backings A & B + split output page
        let b_remap_a = mirror
            .ensure_native_backing_for_page(0xA020, &[], true, &|dst| {
                dst.fill(0);
                write_u32x4(&mut dst[0..16], pat_a);
                true
            })
            .expect("ReBAR remap A");
        let b_remap_b = mirror
            .ensure_native_backing_for_page(0xA021, &[], true, &|dst| {
                dst.fill(0);
                write_u32x4(&mut dst[0..16], pat_b);
                true
            })
            .expect("ReBAR remap B");
        let key_split_out = PhysicalPageKey(0xA022);
        let _ = mirror
            .place_in_spill_slab(key_split_out, &vec![0u8; page_bytes], &[])
            .expect("Spill split out");
        let b_split_out = mirror.lookup_native_binding_by_key(key_split_out).unwrap();
        let _ = mirror.take_pending_sparse_binds();

        // Guest page assignments inside high-window chunk 2 (4..6 GiB):
        let gp_norm_src = HIGH_FIRST + 0x10;
        let gp_seam_src0 = HIGH_FIRST + 0x20;
        let gp_seam_src1 = HIGH_FIRST + 0x21; // adjacent guest page across 64 KiB seam!
        let gp_out_spill = HIGH_FIRST + 0x30;
        let gp_seam_dst0 = HIGH_FIRST + 0x40;
        let gp_seam_dst1 = HIGH_FIRST + 0x41; // adjacent guest page across 64 KiB seam!
        let gp_remap = HIGH_FIRST + 0x50;
        let gp_split_out = HIGH_FIRST + 0x60;

        {
            let pt = presenter.page_table_mut().unwrap();
            pt.queue_sparse_bind(gp_norm_src, Some(SparsePageTarget::from(b_norm_src)));
            pt.queue_sparse_bind(gp_seam_src0, Some(SparsePageTarget::from(b_seam_src0)));
            pt.queue_sparse_bind(gp_seam_src1, Some(SparsePageTarget::from(b_seam_src1)));
            pt.queue_sparse_bind(gp_out_spill, Some(SparsePageTarget::from(b_out_spill)));
            pt.queue_sparse_bind(gp_seam_dst0, Some(SparsePageTarget::from(b_seam_dst0)));
            pt.queue_sparse_bind(gp_seam_dst1, Some(SparsePageTarget::from(b_seam_dst1)));
            pt.queue_sparse_bind(gp_remap, Some(SparsePageTarget::from(b_remap_a)));
            pt.queue_sparse_bind(gp_split_out, Some(SparsePageTarget::from(b_split_out)));
        }

        let gva = |gp: u32| (gp as u64) << GUEST_PAGE_SHIFT;
        let wait_gpu = |p: &VkPresenter| {
            let tl = p.gpu_timeline().expect("gpu_timeline");
            let s = tl.submitted();
            assert_eq!(tl.wait(s, Duration::from_secs(5)), Some(true));
        };

        let dispatch_copy = |cmds: &mut Vec<RecordedCmd>, src: u64, dst: u64, id: u32| {
            cmds.push(RecordedCmd::SetComputeUserSgprs {
                sgprs: make_sgprs(src, dst),
                page_table_bda: 0,
                shader_id: id,
            });
            cmds.push(RecordedCmd::Dispatch { x: 1, y: 1, z: 1 });
        };

        // Frame 0: Parts (a) and (b) — normal uvec4, cross-64-KiB-seam uvec4 load+store,
        // and guard/poison/unmapped/OOB>=64GiB zero-reads + drop-writes!
        let mut cmds0 = vec![RecordedCmd::SetComputePipelineState(COPY_PSO)];
        // (a1) normal uvec4 copy -> slot 0
        dispatch_copy(&mut cmds0, gva(gp_norm_src), gva(gp_out_spill), 1);
        // (a2) cross-64-KiB-seam uvec4 load (ReBAR|Spill) -> cross-64-KiB-seam uvec4 store (Spill|ReBAR)
        dispatch_copy(
            &mut cmds0,
            gva(gp_seam_src0) + 0xFFF8,
            gva(gp_seam_dst0) + 0xFFF8,
            2,
        );
        // (b1) zero-reads from low guard, poison, unmapped chunk 6, OOB 64 GiB, OOB u64::MAX-15
        let forbidden_addrs: [u64; 5] = [
            0x0001_0000,            // low guard [0, 16 MiB)
            0xF001_0000,            // poison window [0xF000_0000, 4 GiB)
            0x3_0001_0000,          // unmapped high-window page (chunk 6)
            0x10_0001_0000,         // OOB >= 64 GiB
            0xFFFF_FFFF_FFFF_FFF0,  // extreme OOB
        ];
        for (i, &bad) in forbidden_addrs.iter().enumerate() {
            // Read from forbidden -> overwrite sentinel slot (1 + i)
            dispatch_copy(&mut cmds0, bad, gva(gp_out_spill) + ((1 + i) as u64) * 16, 10 + i as u32);
        }
        for (i, &bad) in forbidden_addrs.iter().enumerate() {
            // Write non-zero `pat_normal` TO forbidden address (must be silently dropped)
            dispatch_copy(&mut cmds0, gva(gp_norm_src), bad, 20 + i as u32);
        }
        for (i, &bad) in forbidden_addrs.iter().enumerate() {
            // Re-read forbidden address into sentinel slot (6 + i) -> must STILL read zero!
            dispatch_copy(&mut cmds0, bad, gva(gp_out_spill) + ((6 + i) as u64) * 16, 30 + i as u32);
        }
        // (b2) RDNA 2 `SmemOp::LoadDwordx4` (uniform `ro=true` K$-cached `s_load_b128` on RO chunk
        // table) on resident, low-guard, OOB, and previously-written-to poison/unmapped pages
        // (proving `chunk_base_rw` drop-writes never touch `sparse_zero_slab_memory`):
        cmds0.push(RecordedCmd::SetComputePipelineState(SMEM_COPY_PSO));
        dispatch_copy(&mut cmds0, gva(gp_norm_src), gva(gp_out_spill) + 11 * 16, 36);
        dispatch_copy(&mut cmds0, 0x0001_0000, gva(gp_out_spill) + 12 * 16, 37);
        dispatch_copy(&mut cmds0, 0x10_0001_0000, gva(gp_out_spill) + 13 * 16, 38);
        dispatch_copy(&mut cmds0, 0xF001_0000, gva(gp_out_spill) + 16 * 16, 381);
        dispatch_copy(&mut cmds0, 0x3_0001_0000, gva(gp_out_spill) + 17 * 16, 382);
        // Final normal copy -> slot 14 (writes `pat_normal` via RW chunk table), then SMEM read
        // from slot 14 -> slot 18 (proves RW-store -> barrier -> RO-SMEM-load coherency!).
        cmds0.push(RecordedCmd::SetComputePipelineState(COPY_PSO));
        dispatch_copy(&mut cmds0, gva(gp_norm_src), gva(gp_out_spill) + 14 * 16, 39);
        cmds0.push(RecordedCmd::GpuBarrier);
        cmds0.push(RecordedCmd::SetComputePipelineState(SMEM_COPY_PSO));
        dispatch_copy(&mut cmds0, gva(gp_out_spill) + 14 * 16, gva(gp_out_spill) + 18 * 16, 391);

        presenter
            .present_frame(&vk, &RecordedFrame { index: 0, cmds: cmds0 })
            .expect("present frame 0");
        wait_gpu(&presenter);

        // Verify (a1) normal uvec4 + (b) zero-read/drop-write slots:
        let mut out_rb = vec![0u8; 20 * 16];
        assert!(mirror.overlay_mirrored_reads(key_out_spill.0 << GUEST_PAGE_SHIFT, &mut out_rb));
        assert_eq!(read_u32x4(&out_rb[0..16]), pat_normal, "(a) normal uvec4 copy must be bit-exact");
        assert_eq!(read_u32x4(&out_rb[11 * 16..12 * 16]), pat_normal, "(a) SMEM normal uvec4 copy must be bit-exact");
        assert_eq!(read_u32x4(&out_rb[12 * 16..13 * 16]), [0u32; 4], "(b) SMEM low-guard read must return 0");
        assert_eq!(read_u32x4(&out_rb[13 * 16..14 * 16]), [0u32; 4], "(b) SMEM OOB>=64GiB read must return 0");
        assert_eq!(read_u32x4(&out_rb[16 * 16..17 * 16]), [0u32; 4], "(b) SMEM poison read after RW write must stay 0");
        assert_eq!(read_u32x4(&out_rb[17 * 16..18 * 16]), [0u32; 4], "(b) SMEM unmapped read after RW write must stay 0");
        assert_eq!(read_u32x4(&out_rb[14 * 16..15 * 16]), pat_normal, "(b) post-forbidden dispatch must still succeed");
        assert_eq!(read_u32x4(&out_rb[18 * 16..19 * 16]), pat_normal, "(b) RW-write -> barrier -> RO-SMEM-read must be coherent");
        for (i, &bad) in forbidden_addrs.iter().enumerate() {
            let pre_slot = read_u32x4(&out_rb[(1 + i) * 16..(2 + i) * 16]);
            let post_slot = read_u32x4(&out_rb[(6 + i) * 16..(7 + i) * 16]);
            assert_eq!(pre_slot, [0u32; 4], "(b) read from forbidden addr {bad:#x} must return 0");
            assert_eq!(post_slot, [0u32; 4], "(b) write to forbidden addr {bad:#x} must be dropped");
        }
        // Verify untouched sentinel slots stayed 0xDEAD_BEEF:
        assert_eq!(read_u32x4(&out_rb[15 * 16..16 * 16]), sentinel);
        assert_eq!(read_u32x4(&out_rb[19 * 16..20 * 16]), sentinel);

        // Verify (a2) cross-64-KiB-seam uvec4 load/store across BOTH physically discontiguous dst pages:
        let mut dst0_tail = [0u8; 8];
        let mut dst1_head = [0u8; 8];
        assert!(mirror.overlay_mirrored_reads(
            (key_seam_dst0.0 << GUEST_PAGE_SHIFT) + 0xFFF8,
            &mut dst0_tail
        ));
        assert!(mirror.overlay_mirrored_reads(key_seam_dst1.0 << GUEST_PAGE_SHIFT, &mut dst1_head));
        let mut combined = [0u8; 16];
        combined[0..8].copy_from_slice(&dst0_tail);
        combined[8..16].copy_from_slice(&dst1_head);
        assert_eq!(
            read_u32x4(&combined),
            pat_seam,
            "(a) cross-64-KiB-seam uvec4 load+store across ReBAR<->Spill must be bit-exact"
        );
        assert_eq!(presenter.sparse_va_stats().bind_batches_mid_frame_split, 0);

        // Frame 1: Part (c) — mid-frame remap split visibility using the `hamlet-spv`-compiled
        // RDNA 2 compute shader!
        let mut cmds1 = vec![RecordedCmd::SetComputePipelineState(COPY_PSO)];
        dispatch_copy(&mut cmds1, gva(gp_remap), gva(gp_split_out), 40);
        cmds1.push(RecordedCmd::UpdatePageTableEntries(vec![(gp_remap, b_remap_b.bda)]));
        dispatch_copy(&mut cmds1, gva(gp_remap), gva(gp_split_out) + 16, 41);

        presenter
            .present_frame(&vk, &RecordedFrame { index: 1, cmds: cmds1 })
            .expect("present frame 1 (mid-frame split)");
        wait_gpu(&presenter);

        assert_eq!(
            presenter.sparse_va_stats().bind_batches_mid_frame_split,
            1,
            "(c) mid-frame overwrite must trigger exactly 1 sparse conflict split"
        );
        let mut split_rb = [0u8; 32];
        assert!(mirror.overlay_mirrored_reads(key_split_out.0 << GUEST_PAGE_SHIFT, &mut split_rb));
        assert_eq!(read_u32x4(&split_rb[0..16]), pat_a, "(c) segment 0 must observe backing A");
        assert_eq!(read_u32x4(&split_rb[16..32]), pat_b, "(c) segment 1 must observe backing B");
    }

    destroy_test_window(hwnd);
    validation.assert_clean().expect("0 VVL errors, 0 VVL warnings, 0 SyncVal hazards");
}

/// Seam A + Seam B part (d):
/// Executes `BvhRefitPass` (`bvh_refit_leaves.spv` + `bvh_refit_boxes.spv`) on a multi-level
/// BLAS (R32G32B32_FLOAT at offset `0xFFF8` + R16G16B16A16_FLOAT at offset `0xFFFC`, both
/// straddling a 64 KiB boundary across physically discontiguous tiles) + TLAS with non-identity
/// 3x4 transforms in BOTH:
///   1. Sparse **Chunk Table** mode (`pt.is_sparse() == true`, `null_bda == 0`), including
///      malformed 2 GiB chunk-tail & guard/poison jobs to prove safe rejection, and
///   2. Legacy 8 MiB PT mode (`pt.is_sparse() == false`, `null_bda != 0`).
/// Asserts bit-exact BLAS + TLAS parity between sparse and legacy modes, CPU ground-truth root
/// AABB parity, and `0` VVL / SyncVal errors.
#[test]
fn seam_ab_bvh_refit_sparse_chunk_table_bit_exact_parity_vs_legacy_pt_zero_vvl() {
    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-SparseVA-E2E-BvhRefit".into(),
        enable_validation: true,
        enable_sync_validation: true,
        enable_descriptor_buffer: false,
        enable_ray_query: false,
        enable_mesh_shader: false,
        ..Default::default()
    })
    .expect("VkContext with VVL + SyncVal");
    assert!(vk.caps.has_sparse_va, "RX 7800 XT must support hardware sparse VA");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;

    // Guest pages in low space (outside [0, 16 MiB) guard and [0xF000_0000, 4 GiB) poison):
    const GP_F32_SRC: u32 = 0x200;
    const GP_F32_DST: u32 = 0x210; // out-of-place refit
    const GP_F32_VB0: u32 = 0x220; // 64 KiB seam VB page 0
    const GP_F32_VB1: u32 = 0x221; // 64 KiB seam VB page 1
    const GP_F32_IB: u32 = 0x230;
    const GP_F16_AS: u32 = 0x240;  // in-place refit
    const GP_F16_VB0: u32 = 0x250; // 64 KiB seam VB page 0
    const GP_F16_VB1: u32 = 0x251; // 64 KiB seam VB page 1
    const GP_TLAS: u32 = 0x260;

    let gva = |gp: u32| (gp as u64) << GUEST_PAGE_SHIFT;
    let fix = crate::bvh::build_sparse_va_bvh_refit_fixture(gva(GP_F32_DST), gva(GP_F16_AS));
    let page_bytes = GUEST_PAGE_SIZE as usize;

    // Prepare 2-page seam-straddling VB buffers (`f32` at 0xFFF8, `f16` at 0xFFFC):
    let mut f32_vb_p0 = vec![0u8; page_bytes];
    let mut f32_vb_p1 = vec![0u8; page_bytes];
    let f32_p0_len = page_bytes - fix.vb_f32_offset;
    f32_vb_p0[fix.vb_f32_offset..].copy_from_slice(&fix.def_vb_f32[..f32_p0_len]);
    f32_vb_p1[..fix.def_vb_f32.len() - f32_p0_len].copy_from_slice(&fix.def_vb_f32[f32_p0_len..]);

    let mut f16_vb_p0 = vec![0u8; page_bytes];
    let mut f16_vb_p1 = vec![0u8; page_bytes];
    let f16_p0_len = page_bytes - fix.vb_f16_offset;
    f16_vb_p0[fix.vb_f16_offset..].copy_from_slice(&fix.def_vb_f16[..f16_p0_len]);
    f16_vb_p1[..fix.def_vb_f16.len() - f16_p0_len].copy_from_slice(&fix.def_vb_f16[f16_p0_len..]);

    let mut blas_jobs = vec![
        // Out-of-place R32G32B32_FLOAT BLAS with VB straddling 64 KiB seam at 0xFFF8:
        BlasRefitJob {
            dst_gva: gva(GP_F32_DST),
            src_gva: gva(GP_F32_SRC),
            leaf_off: fix.blas_f32_leaf_off,
            int_off: fix.blas_f32_int_off,
            parents_off: fix.blas_f32_parents_off,
            nleaf: fix.blas_f32_nleaf,
            nbox: fix.blas_f32_nbox,
            geoms: vec![BlasRefitGeom {
                vb_gva: gva(GP_F32_VB0) + fix.vb_f32_offset as u64,
                ib_gva: gva(GP_F32_IB),
                xform_gva: 0,
                vb_stride: fix.vb_f32_stride,
                vertex_count: fix.vb_f32_count,
                index_count: fix.ib_f32_count,
                index_format: 57,
                vertex_format: 6,
                flags: 1,
                meshlet: None,
            }],
        },
        // In-place R16G16B16A16_FLOAT BLAS with VB straddling 64 KiB seam at 0xFFFC (`pt_load_u32x2_ok`):
        BlasRefitJob {
            dst_gva: gva(GP_F16_AS),
            src_gva: gva(GP_F16_AS),
            leaf_off: fix.blas_f16_leaf_off,
            int_off: fix.blas_f16_int_off,
            parents_off: fix.blas_f16_parents_off,
            nleaf: fix.blas_f16_nleaf,
            nbox: fix.blas_f16_nbox,
            geoms: vec![BlasRefitGeom {
                vb_gva: gva(GP_F16_VB0) + fix.vb_f16_offset as u64,
                ib_gva: 0,
                xform_gva: 0,
                vb_stride: fix.vb_f16_stride,
                vertex_count: fix.vb_f16_count,
                index_count: 0,
                index_format: 0,
                vertex_format: 10,
                flags: 1,
                meshlet: None,
            }],
        },
    ];
    let tlas_jobs = vec![TlasRefitJob {
        tlas_gva: gva(GP_TLAS),
        leaf_off: fix.tlas_leaf_off,
        int_off: fix.tlas_int_off,
        parents_off: fix.tlas_parents_off,
        nbox: fix.tlas_nbox,
    }];

    // Shared pipeline layout & BvhRefitPass:
    let push_stages = vk::ShaderStageFlags::COMPUTE;
    let pc_ranges = [vk::PushConstantRange::default().stage_flags(push_stages).size(112)];
    let layout = unsafe {
        d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_ranges), None)
    }
    .unwrap();
    let mut refit = BvhRefitPass::new(&vk, layout, 2).expect("BvhRefitPass");
    let pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(vk.queue_families.graphics_compute)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    }
    .unwrap();
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .unwrap()[0];
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();

    // --- Run 1: Sparse VA Chunk Table mode (`null_bda == 0`) ---
    let (sparse_f32, sparse_f16, sparse_tlas) = {
        let mirror = VramMirrorPool::new_with_config(
            &vk,
            VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20),
        );
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true)
            .expect("sparse VkPageTable");
        assert!(pt.is_sparse(), "Run 1 must use sparse Chunk Table mode");
        let pt_params = pt.bvh_refit_params();
        assert_ne!(pt_params.pt_bda, 0);
        assert_eq!((pt_params.null_bda, pt_params.sink_bda), (0, 0));

        let place_rebar = |key: u64, data: &[u8]| -> SparsePageTarget {
            let b = mirror
                .ensure_native_backing_for_page(key, &[], true, &|dst| {
                    dst.fill(0);
                    dst[..data.len()].copy_from_slice(data);
                    true
                })
                .expect("ReBAR backing");
            SparsePageTarget::from(b)
        };
        let place_spill = |key: u64, data: &[u8]| -> SparsePageTarget {
            let mut full = vec![0u8; page_bytes];
            full[..data.len()].copy_from_slice(data);
            let _ = mirror
                .place_in_spill_slab(PhysicalPageKey(key), &full, &[])
                .expect("Spill backing");
            SparsePageTarget::from(mirror.lookup_native_binding_by_key(PhysicalPageKey(key)).unwrap())
        };

        // Mix ReBAR and Spill pages across EVERY 64 KiB seam (VB0=ReBAR, VB1=Spill):
        let key_f32_dst = 0xB002u64;
        let key_f16_as = 0xB006u64;
        let key_tlas = 0xB009u64;
        pt.queue_sparse_bind(GP_F32_SRC, Some(place_rebar(0xB001, &fix.init_blas_f32)));
        pt.queue_sparse_bind(GP_F32_DST, Some(place_spill(key_f32_dst, &vec![0u8; fix.init_blas_f32.len()])));
        pt.queue_sparse_bind(GP_F32_VB0, Some(place_rebar(0xB003, &f32_vb_p0)));
        pt.queue_sparse_bind(GP_F32_VB1, Some(place_spill(0xB004, &f32_vb_p1)));
        pt.queue_sparse_bind(GP_F32_IB, Some(place_rebar(0xB005, &fix.ib_f32)));
        pt.queue_sparse_bind(GP_F16_AS, Some(place_spill(key_f16_as, &fix.init_blas_f16)));
        pt.queue_sparse_bind(GP_F16_VB0, Some(place_rebar(0xB007, &f16_vb_p0)));
        pt.queue_sparse_bind(GP_F16_VB1, Some(place_spill(0xB008, &f16_vb_p1)));
        pt.queue_sparse_bind(GP_TLAS, Some(place_spill(key_tlas, &fix.init_tlas)));
        let _ = mirror.take_pending_sparse_binds();
        pt.flush_sparse_binds_sync(&vk).expect("flush sparse binds");

        // Append guard/poison/2GiB-chunk-tail + unbound high-window jobs to verify
        // `pt_translate_bytes` & hardware `residencyNonResidentStrict` handle them cleanly:
        let mut sparse_blas_jobs = blas_jobs.clone();
        for bad_gva in [0x0001_0000u64, 0xF000_0000u64, 0x7FFF_FFE0u64, 0x3_0001_0000u64] {
            sparse_blas_jobs.push(BlasRefitJob {
                dst_gva: bad_gva,
                src_gva: bad_gva,
                leaf_off: 0,
                int_off: 0,
                parents_off: 0,
                nleaf: 1,
                nbox: 1,
                geoms: vec![BlasRefitGeom {
                    vb_gva: bad_gva,
                    ib_gva: 0,
                    xform_gva: 0,
                    vb_stride: 16,
                    vertex_count: 3,
                    index_count: 0,
                    index_format: 0,
                    vertex_format: 6,
                    flags: 1,
                    meshlet: None,
                }],
            });
        }

        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        assert!(
            refit
                .record_blas_batch(cmd, layout, push_stages, 0, pt_params, &sparse_blas_jobs)
                .expect("sparse record_blas_batch")
        );
        assert!(
            refit
                .record_tlas_batch(cmd, layout, push_stages, 0, pt_params, &tlas_jobs)
                .expect("sparse record_tlas_batch")
        );
        unsafe {
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd).unwrap();
            let cbs = [cmd];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let q = *vk.graphics_queue.lock().unwrap();
            d.queue_submit(q, &sub, fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            d.reset_fences(&[fence]).unwrap();
        }

        let mut out_f32 = vec![0u8; fix.init_blas_f32.len()];
        let mut out_f16 = vec![0u8; fix.init_blas_f16.len()];
        let mut out_tlas = vec![0u8; fix.init_tlas.len()];
        assert!(mirror.overlay_mirrored_reads(key_f32_dst << GUEST_PAGE_SHIFT, &mut out_f32));
        assert!(mirror.overlay_mirrored_reads(key_f16_as << GUEST_PAGE_SHIFT, &mut out_f16));
        assert!(mirror.overlay_mirrored_reads(key_tlas << GUEST_PAGE_SHIFT, &mut out_tlas));
        drop(pt);
        mirror.destroy();
        (out_f32, out_f16, out_tlas)
    };

    // --- Run 2: Legacy 8 MiB PT mode (`null_bda != 0`) ---
    let (legacy_f32, legacy_f16, legacy_tlas) = {
        let mut pt = VkPageTable::new_with_sparse_mode(&vk, None, false).expect("legacy VkPageTable");
        assert!(!pt.is_sparse(), "Run 2 must use legacy 8 MiB PT mode");
        let pt_params = pt.bvh_refit_params();
        assert_ne!(pt_params.pt_bda, 0);
        assert_ne!(pt_params.null_bda, 0, "legacy PT must pass non-zero null_bda");
        assert_ne!(pt_params.sink_bda, 0, "legacy PT must pass non-zero sink_bda");

        let alloc_page = |init: &[u8]| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = unsafe {
                d.create_buffer(&vk::BufferCreateInfo::default().size(GUEST_PAGE_SIZE).usage(usage), None)
            }
            .unwrap();
            let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
            let mt = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = unsafe {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mt)
                        .push_next(&mut flags),
                    None,
                )
            }
            .unwrap();
            unsafe { d.bind_buffer_memory(buf, mem, 0).unwrap() };
            let ptr = unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() } as *mut u8;
            unsafe {
                std::ptr::write_bytes(ptr, 0, page_bytes);
                std::ptr::copy_nonoverlapping(init.as_ptr(), ptr, init.len());
            }
            let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
            (buf, mem, ptr, bda)
        };

        let bufs = [
            (GP_F32_SRC, alloc_page(&fix.init_blas_f32)),
            (GP_F32_DST, alloc_page(&[])),
            (GP_F32_VB0, alloc_page(&f32_vb_p0)),
            (GP_F32_VB1, alloc_page(&f32_vb_p1)),
            (GP_F32_IB, alloc_page(&fix.ib_f32)),
            (GP_F16_AS, alloc_page(&fix.init_blas_f16)),
            (GP_F16_VB0, alloc_page(&f16_vb_p0)),
            (GP_F16_VB1, alloc_page(&f16_vb_p1)),
            (GP_TLAS, alloc_page(&fix.init_tlas)),
        ];
        // Remove any non-finite/guard extras: run exact same valid BLAS + TLAS jobs in legacy PT.
        blas_jobs.truncate(2);
        unsafe {
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).unwrap();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        }
        let direct_updates: Vec<(u32, u64)> = bufs.iter().map(|&(gp, (_, _, _, bda))| (gp, bda)).collect();
        pt.record_direct_updates(cmd, &direct_updates);
        assert!(
            refit
                .record_blas_batch(cmd, layout, push_stages, 1, pt_params, &blas_jobs)
                .expect("legacy record_blas_batch")
        );
        assert!(
            refit
                .record_tlas_batch(cmd, layout, push_stages, 1, pt_params, &tlas_jobs)
                .expect("legacy record_tlas_batch")
        );
        unsafe {
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd).unwrap();
            let cbs = [cmd];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let q = *vk.graphics_queue.lock().unwrap();
            d.queue_submit(q, &sub, fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        }

        let out_f32 = unsafe { std::slice::from_raw_parts(bufs[1].1.2, fix.init_blas_f32.len()).to_vec() };
        let out_f16 = unsafe { std::slice::from_raw_parts(bufs[5].1.2, fix.init_blas_f16.len()).to_vec() };
        let out_tlas = unsafe { std::slice::from_raw_parts(bufs[8].1.2, fix.init_tlas.len()).to_vec() };
        drop(pt);
        for (_, (buf, mem, _, _)) in bufs {
            unsafe {
                d.unmap_memory(mem);
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
        }
        (out_f32, out_f16, out_tlas)
    };

    // (d) Bit-exact parity between sparse Chunk Table mode and legacy 8 MiB PT mode:
    assert_eq!(
        sparse_f32, legacy_f32,
        "(d) sparse Chunk Table BLAS (f32x3 cross-64KiB-seam out-of-place) must match legacy PT bit-for-bit"
    );
    assert_eq!(
        sparse_f16, legacy_f16,
        "(d) sparse Chunk Table BLAS (f16x4 cross-64KiB-seam in-place) must match legacy PT bit-for-bit"
    );
    assert_eq!(
        sparse_tlas, legacy_tlas,
        "(d) sparse Chunk Table TLAS (transformed child + root AABBs) must match legacy PT bit-for-bit"
    );

    // Independent CPU ground-truth sanity check on root AABBs (non-tautological):
    let read_f32_at = |b: &[u8], off: usize| f32::from_le_bytes(b[off..off + 4].try_into().unwrap());
    for (label, gpu, cpu) in [
        ("f32_blas", &sparse_f32, &fix.cpu_refit_blas_f32),
        ("f16_blas", &sparse_f16, &fix.cpu_refit_blas_f16),
    ] {
        for k in 0..6 {
            let g = read_f32_at(gpu, 0x10 + k * 4);
            let c = read_f32_at(cpu, 0x10 + k * 4);
            assert!(
                (g - c).abs() < 1e-5,
                "{label} root_aabb[{k}] mismatch vs CPU ground truth: gpu={g} cpu={c}"
            );
        }
    }

    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        drop(refit);
        d.destroy_pipeline_layout(layout, None);
    }
    validation.assert_clean().expect("0 VVL errors, 0 VVL warnings, 0 SyncVal hazards");
}

/// Seam A + Seam B part (e):
/// Verifies safe synchronized fallback when `HAMLET_SPARSE_VA=1` + `HAMLET_VRAM_MIRROR=0`:
/// - `resolve_and_sync_sparse_va_mode(&vk, Some(&gpu), true, false)` forces BOTH runtime and
///   compiler to legacy PT across main AND spawned worker threads,
/// - `VkPageTable::new_with_sparse_mode(&vk, Some(&disabled_mirror), true)` falls back to
///   `is_sparse() == false` (`null_bda != 0`),
/// - `codegen_variant()` and `spirv_disk::current_compiler_id()` match legacy PT (bit 5 == 0)
///   and differ from sparse VA (bit 5 == 1),
/// - `ComputeCompileCache` isolates cached SPIR-V by `codegen_variant()`, and
/// - A worker-thread-compiled RDNA 2 compute shader executes cleanly on the live GPU against
///   the fallback legacy `VkPageTable` with `0` VVL errors and `0` warnings.
#[test]
fn seam_ab_sparse_va_synchronized_fallback_when_vram_mirror_disabled_zero_vvl() {
    let _guard = RuntimeSparseModeGuard::new();
    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-SparseVA-E2E-Fallback".into(),
        enable_validation: true,
        enable_sync_validation: true,
        enable_descriptor_buffer: false,
        enable_ray_query: false,
        enable_mesh_shader: false,
        ..Default::default()
    })
    .expect("VkContext with VVL + SyncVal");
    assert!(vk.caps.has_sparse_va, "RX 7800 XT must support hardware sparse VA");
    let validation = std::sync::Arc::clone(&vk.validation);
    let gpu = crate::gpu::GpuMemory::default();

    // 1. Simulate `HAMLET_SPARSE_VA=1` + `HAMLET_VRAM_MIRROR=0` -> MUST fall back cleanly:
    let active_fallback =
        crate::vk_bridge::resolve_and_sync_sparse_va_mode(&vk, Some(&gpu), true, false);
    assert!(!active_fallback, "HAMLET_SPARSE_VA=1 + HAMLET_VRAM_MIRROR=0 must fall back to legacy PT");
    assert!(!gpu.is_sparse_va_active());
    assert!(!sparse_va_enabled(), "main thread must see legacy PT after fallback");

    // Verify a spawned worker thread (like ProactiveCompiler / hamlet-cli warm) sees the exact
    // same fallback mode, legacy codegen_variant, and legacy spirv_disk pack ID, AND compiles a
    // real RDNA 2 compute shader in legacy PT mode:
    let (worker_sparse, worker_variant, worker_pack_id, fallback_spv) = std::thread::spawn(|| {
        (
            sparse_va_enabled(),
            codegen_variant(),
            crate::spirv_disk::current_compiler_id(),
            compile_rdna_copy_uvec4_current_mode(),
        )
    })
    .join()
    .expect("worker thread join");
    assert!(!worker_sparse, "worker thread must see synchronized legacy PT fallback");
    assert_eq!(worker_variant & (1 << 5), 0, "legacy fallback codegen_variant bit 5 must be 0");

    // Verify `VkPageTable` with disabled mirror falls back identically:
    let disabled_mirror = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::disabled());
    assert!(!disabled_mirror.is_enabled());
    let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&disabled_mirror), true)
        .expect("fallback VkPageTable");
    assert!(!pt.is_sparse(), "VkPageTable must fall back to legacy 8 MiB PT when mirror is disabled");
    let pt_params = pt.bvh_refit_params();
    assert_ne!(pt_params.pt_bda, 0);
    assert_ne!(pt_params.null_bda, 0);

    // Execute the worker-compiled legacy-PT RDNA 2 compute shader against the fallback `VkPageTable`
    // on the live GPU with VVL + SyncVal ON:
    let d = &vk.device;
    let pat = [0x1357_9BDFu32, 0x2468_ACE0, 0xFEDC_BA98, 0x7654_3210];
    let alloc_page = |init: Option<[u32; 4]>| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buf = unsafe {
            d.create_buffer(&vk::BufferCreateInfo::default().size(GUEST_PAGE_SIZE).usage(usage), None)
        }
        .unwrap();
        let reqs = unsafe { d.get_buffer_memory_requirements(buf) };
        let mt = vk
            .find_memory_type(
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
            )
            .unwrap();
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mt)
                    .push_next(&mut flags),
                None,
            )
        }
        .unwrap();
        unsafe { d.bind_buffer_memory(buf, mem, 0).unwrap() };
        let ptr = unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() } as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, GUEST_PAGE_SIZE as usize);
            if let Some(words) = init {
                write_u32x4(std::slice::from_raw_parts_mut(ptr, 16), words);
            }
        }
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        (buf, mem, ptr, bda)
    };
    let src_buf = alloc_page(Some(pat));
    let dst_buf = alloc_page(None);
    const GP_SRC: u32 = 0x300;
    const GP_DST: u32 = 0x301;

    unsafe {
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(112)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fallback_spv), None).unwrap();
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
            .expect("fallback compute pipeline")[0];
        let cp = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
            .unwrap();
        let cmd = d
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        pt.record_direct_updates(cmd, &[(GP_SRC, src_buf.3), (GP_DST, dst_buf.3)]);
        let pt_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pt_barrier));
        let mut abi = AbiPushConstants { page_table_bda: pt_params.pt_bda, shader_id: 77, ..Default::default() };
        abi.user_sgprs = make_sgprs((GP_SRC as u64) << GUEST_PAGE_SHIFT, (GP_DST as u64) << GUEST_PAGE_SHIFT);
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
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sub = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &sub, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();

        let got = read_u32x4(std::slice::from_raw_parts(dst_buf.2, 16));
        assert_eq!(
            got, pat,
            "(e) worker-compiled fallback legacy-PT shader must execute bit-exact against fallback VkPageTable"
        );
        d.destroy_command_pool(cp, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
    }
    drop(pt);
    disabled_mirror.destroy();
    for (buf, mem, _, _) in [src_buf, dst_buf] {
        unsafe {
            d.unmap_memory(mem);
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
    }

    // 2. Verify ComputeCompileCache + spirv_disk::current_compiler_id + cross-thread positive sync:
    let cs_bytes: Vec<u8> = rdna_copy_uvec4_words()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let native_cs = crate::gpu::NativeCompute::new(cs_bytes, Vec::new(), Vec::new(), Vec::new());
    let regs = crate::gpu::ComputeRegs {
        rsrc1: 0xC0 << 12,
        rsrc2: (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9),
        threads: [1, 1, 1],
        wave32: true,
    };
    let cache = crate::gpu::ComputeCompileCache::default();
    let cached_legacy = cache.get_or_compile(&native_cs, &regs, None).expect("compile legacy cached");
    assert_eq!(cache.compiles.load(std::sync::atomic::Ordering::Relaxed), 1);

    let active_on = crate::vk_bridge::resolve_and_sync_sparse_va_mode(&vk, Some(&gpu), true, true);
    assert!(active_on, "HAMLET_SPARSE_VA=1 + HAMLET_VRAM_MIRROR=1 must activate sparse VA on RX 7800 XT");
    assert!(gpu.is_sparse_va_active());
    let (w_on, w_var_on, w_pack_on) = std::thread::spawn(|| {
        (sparse_va_enabled(), codegen_variant(), crate::spirv_disk::current_compiler_id())
    })
    .join()
    .expect("worker join");
    assert!(w_on, "worker thread must observe synchronized sparse VA mode");
    assert_ne!(w_var_on & (1 << 5), 0, "sparse VA codegen_variant bit 5 must be 1");
    assert_ne!(w_pack_on, worker_pack_id, "sparse VA and legacy PT must use distinct spirv_disk pack IDs");

    let cached_sparse = cache.get_or_compile(&native_cs, &regs, None).expect("compile sparse cached");
    assert_eq!(
        cache.compiles.load(std::sync::atomic::Ordering::Relaxed),
        2,
        "ComputeCompileCache must not return stale legacy SPIR-V after mode switch"
    );
    assert_ne!(&*cached_legacy, &*cached_sparse, "sparse and legacy SPIR-V modules must differ");
    validate_spirv(&cached_sparse).expect("spirv-val cached sparse");

    // Verify explicit `get_or_compile_compute` pinning & `purge_other_variants`:
    // Even while process-wide mode is sparse (`true`), explicit `sparse_va = false` hits/compiles
    // the exact legacy module without cross-mode contamination, and purging drops old entries.
    let pinned_legacy = cache
        .get_or_compile_compute(&native_cs, &regs, None, false)
        .expect("pinned legacy lookup")
        .spirv;
    assert_eq!(&*pinned_legacy, &*cached_legacy, "pinned legacy mode must match legacy SPIR-V");
    let keep_var = hamlet_spv::codegen_variant_for_sparse_va(true);
    assert_eq!(cache.purge_other_variants(keep_var), 1, "purge must evict the 1 stale legacy entry");
    assert_eq!(cache.purge_other_variants(keep_var), 0, "second purge must be a no-op");

    // Verify thread-local override still takes precedence on this thread without mutating workers:
    set_sparse_va_override(Some(false));
    assert!(!sparse_va_enabled());
    let worker_still_on = std::thread::spawn(sparse_va_enabled).join().unwrap();
    assert!(worker_still_on, "thread-local override must not leak to worker threads");

    validation.assert_clean().expect("0 VVL errors, 0 VVL warnings, 0 SyncVal hazards");
}

/// Pure read-only RDNA 2 pixel shader: ZERO `PhysicalStorageBuffer` stores.
/// Loads one `uvec4` from uniform guest VA `s[0:1]` via `SmemOp::LoadDwordx4` and exports it to
/// `MRT0`.
fn compile_rdna_readonly_pixel_smem_sparse() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(8),
        sbase: 0,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    for k in 0..4u8 {
        a.vop1(VectorAlu1Op::MovB32, k, Operand::Sgpr(8 + k));
    }
    a.inst(Inst::Exp {
        target: ExpTarget::Mrt(0),
        en: 0xF,
        vsrc: [0, 1, 2, 3],
        compr: false,
        done: true,
        vm: false,
    });
    a.s_endpgm();
    let words = a.finish();
    let abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, true).with_ps_input_ena(0x2);
    let opts = CompileOptions {
        abi: Some(abi),
        use_page_table: true,
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&words, &opts).expect("compile pure RO pixel SMEM");
    validate_spirv(&compiled.spirv).expect("spirv-val pure RO pixel SMEM");
    compiled.spirv
}

/// Pure read-only RDNA 2 compute shader: ZERO `PhysicalStorageBuffer` stores.
/// Loads one `uvec4` from uniform guest VA `s[0:1]` via `SmemOp::LoadDwordx4` and writes it only
/// via `image_store` (`MimgOp::Store`) to a bindless 2D storage image.
fn compile_rdna_readonly_compute_smem_sparse() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.inst(Inst::Smem {
        op: SmemOp::LoadDwordx4,
        sdst: ScalarDst::Sgpr(8),
        sbase: 0,
        soffset: None,
        offset: 0,
        glc: false,
        dlc: false,
    });
    for k in 0..4u8 {
        a.vop1(VectorAlu1Op::MovB32, 4 + k, Operand::Sgpr(8 + k));
    }
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
    a.vop1(VectorAlu1Op::MovB32, 1, Operand::InlineInt(0));
    let mut vaddr = [0u8; 13];
    vaddr[0] = 0;
    vaddr[1] = 1;
    a.inst(Inst::Mimg(MimgInst {
        op: MimgOp::Store,
        vdata: 4,
        vaddr,
        nsa_dwords: 0,
        srsrc: 16,
        ssamp: 0,
        dmask: 0xF,
        dim: MimgDim::D2,
        unrm: true,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    }));
    a.s_endpgm();
    let words = a.finish();
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9),
            true,
        )),
        use_page_table: true,
        local_size: [32, 1, 1],
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&words, &opts).expect("compile pure RO compute SMEM");
    validate_spirv(&compiled.spirv).expect("spirv-val pure RO compute SMEM");
    compiled.spirv
}

/// Returns the number of SPIR-V `OpStore` instructions targeting a `PhysicalStorageBuffer`
/// pointer (`StorageClass = 5349`). Used to prove a shader is strictly read-only on guest memory.
fn count_psb_stores(spv: &[u32]) -> usize {
    const OP_TYPE_POINTER: u16 = 32;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    let mut psb_ptr_types = std::collections::HashSet::new();
    let mut psb_ptrs = std::collections::HashSet::new();
    let mut stores = 0usize;
    let mut i = 5;
    while i < spv.len() {
        let word = spv[i];
        let op = (word & 0xFFFF) as u16;
        let len = (word >> 16) as usize;
        let ops = &spv[i + 1..i + len];
        match op {
            OP_TYPE_POINTER if ops.len() >= 3 && ops[1] == SC_PHYSICAL_STORAGE_BUFFER => {
                psb_ptr_types.insert(ops[0]);
            }
            OP_VARIABLE | OP_ACCESS_CHAIN | OP_CONVERT_U_TO_PTR | OP_LOAD
                if ops.len() >= 2 && psb_ptr_types.contains(&ops[0]) =>
            {
                psb_ptrs.insert(ops[1]);
            }
            OP_STORE if !ops.is_empty() && psb_ptrs.contains(&ops[0]) => {
                stores += 1;
            }
            _ => {}
        }
        i += len.max(1);
    }
    stores
}

/// Minimal fullscreen-triangle RDNA 2 vertex shader (`Pos(0)` covering the whole 1x1 viewport).
fn compile_rdna_fullscreen_vs() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    // Emit a degenerate-free triangle via vertex index v0:
    // Actually easiest: use VertexID (v0):
    // x = -1 + (v0 & 1) * 4, y = -1 + ((v0 >> 1) & 1) * 4, z = 0, w = 1
    // In RDNA 2:
    //   v_and_b32 v1, 1, v0
    //   v_lshlrev_b32 v1, 2, v1
    //   v_cvt_f32_u32 v1, v1
    //   v_add_f32 v1, -1.0, v1
    //   v_lshrrev_b32 v2, 1, v0
    //   v_and_b32 v2, 1, v2
    //   v_lshlrev_b32 v2, 2, v2
    //   v_cvt_f32_u32 v2, v2
    //   v_add_f32 v2, -1.0, v2
    //   v_mov_b32 v3, 0.0
    //   v_mov_b32 v4, 1.0
    //   exp pos0, v1, v2, v3, v4 done
    use hamlet_rdna::VectorAlu2Op;
    a.vop2(VectorAlu2Op::AndB32, 1, Operand::InlineInt(1), 0);
    a.vop2(VectorAlu2Op::LshlrevB32, 1, Operand::InlineInt(2), 1);
    a.vop1(VectorAlu1Op::CvtF32U32, 1, Operand::Vgpr(1));
    a.vop2(VectorAlu2Op::AddF32, 1, Operand::InlineFloat((-1.0f32).to_bits()), 1);
    a.vop2(VectorAlu2Op::LshrrevB32, 2, Operand::InlineInt(1), 0);
    a.vop2(VectorAlu2Op::AndB32, 2, Operand::InlineInt(1), 2);
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(2), 2);
    a.vop1(VectorAlu1Op::CvtF32U32, 2, Operand::Vgpr(2));
    a.vop2(VectorAlu2Op::AddF32, 2, Operand::InlineFloat((-1.0f32).to_bits()), 2);
    a.vop1(VectorAlu1Op::MovB32, 3, Operand::InlineInt(0));
    a.vop1(VectorAlu1Op::MovB32, 4, Operand::InlineFloat(1.0f32.to_bits()));
    a.inst(Inst::Exp {
        target: ExpTarget::Pos(0),
        en: 0xF,
        vsrc: [1, 2, 3, 4],
        compr: false,
        done: true,
        vm: false,
    });
    a.s_endpgm();
    let words = a.finish();
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Vertex, 0, 16 << 1, true)),
        use_page_table: true,
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&words, &opts).expect("compile fullscreen VS");
    validate_spirv(&compiled.spirv).expect("spirv-val fullscreen VS");
    compiled.spirv
}

#[cfg(windows)]
#[test]
fn seam_ab_sparse_va_readonly_shader_gfx1101_isa_and_execution() {
    let _guard = RuntimeSparseModeGuard::new();
    set_sparse_va_override(Some(true));
    let ps_spv = compile_rdna_readonly_pixel_smem_sparse();
    let cs_spv = compile_rdna_readonly_compute_smem_sparse();
    let vs_spv = compile_rdna_fullscreen_vs();
    set_sparse_va_override(None);

    // Prove both shaders have ZERO PhysicalStorageBuffer stores in SPIR-V (pure read-only).
    assert_eq!(count_psb_stores(&ps_spv), 0, "pure RO pixel shader must emit 0 PSB stores");
    assert_eq!(count_psb_stores(&cs_spv), 0, "pure RO compute shader must emit 0 PSB stores");

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-SparseVA-RO-ISA".into(),
        enable_validation: true,
        enable_sync_validation: true,
        enable_pipeline_executable_properties: true,
        ..Default::default()
    })
    .expect("VkContext with pipeline_executable_properties");
    assert!(vk.caps.has_sparse_va, "RX 7800 XT must support sparse VA");
    let ext = vk
        .khr_pipeline_executable_properties
        .as_ref()
        .expect("VK_KHR_pipeline_executable_properties must be enabled");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;

    let bindless = hamlet_vk::BindlessResources::new(&vk).expect("bindless");
    let sets = [bindless.set0_layout(), bindless.set1_layout()];
    let push_stages = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(push_stages)
        .size(hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES)];
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&ranges),
            None,
        )
    }
    .expect("pipeline layout");

    let cap_flags = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
        | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;

    // 1. Inspect pure read-only Compute shader GFX1101 ISA (s_load_dwordx4 -> image_store, 0 PSB stores)
    let cs_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&cs_spv), None) }
        .expect("cs module");
    let mut cs_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let cs_stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(cs_mod)
        .name(c"main")
        .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
        .push_next(&mut cs_sg);
    let cs_pipe = unsafe {
        d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .flags(cap_flags)
                .stage(cs_stage)
                .layout(layout)],
            None,
        )
    }
    .expect("create RO compute pipeline")[0];
    let cs_reps = hamlet_vk::capture_pipeline_executable_text_reps(ext, cs_pipe);
    let cs_isa = cs_reps
        .iter()
        .find(|(_, rn, _)| rn == "ISA.cs")
        .map(|(_, _, txt)| txt.as_str())
        .expect("AMD LLPC must expose ISA.cs text representation");
    assert!(
        cs_isa.contains("s_load_b64 "),
        "pure RO compute Chunk Table lookup must lower to K$-cached s_load_b64:\n{cs_isa}"
    );
    let cs_guest_load_line = cs_isa
        .lines()
        .find(|l| l.contains("s_load_b128"))
        .unwrap_or_else(|| {
            panic!("pure RO compute non-GLC SMEM load must lower to K$-cached scalar s_load_b128:\n{cs_isa}")
        });
    assert!(
        !cs_guest_load_line.contains("glc")
            && !cs_guest_load_line.contains("slc")
            && !cs_guest_load_line.contains("dlc"),
        "pure RO compute guest SMEM load must remain K$-cached (no glc/slc/dlc): {cs_guest_load_line}"
    );
    assert!(
        !cs_isa.contains("global_load_b128") && !cs_isa.contains("flat_load_b128"),
        "pure RO compute non-GLC SMEM load must NOT be forced to VMEM global_load_b128:\n{cs_isa}"
    );

    // 2. Inspect pure read-only Pixel shader GFX1101 ISA (s_load_dwordx4 -> MRT0, 0 PSB stores)
    let vs_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_spv), None) }
        .expect("vs module");
    let ps_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ps_spv), None) }
        .expect("ps module");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(ps_mod)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp_rect = [vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }];
    let sc_rect = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 } }];
    let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&vp_rect).scissors(&sc_rect);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let cb_att = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_att);
    let color_fmts = [vk::Format::R32G32B32A32_SFLOAT];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);
    let gfx_pipe = unsafe {
        d.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .flags(cap_flags)
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .color_blend_state(&cb)
                .layout(layout)
                .push_next(&mut rendering)],
            None,
        )
    }
    .expect("create RO graphics pipeline")[0];
    let gfx_reps = hamlet_vk::capture_pipeline_executable_text_reps(ext, gfx_pipe);
    let ps_isa = gfx_reps
        .iter()
        .find(|(_, rn, _)| rn == "ISA.ps")
        .map(|(_, _, txt)| txt.as_str())
        .expect("AMD LLPC must expose ISA.ps text representation");
    assert!(
        ps_isa.contains("s_load_b64 "),
        "pure RO pixel Chunk Table lookup must lower to K$-cached s_load_b64:\n{ps_isa}"
    );
    let ps_guest_load_line = ps_isa
        .lines()
        .find(|l| l.contains("s_load_b128"))
        .unwrap_or_else(|| {
            panic!("pure RO pixel non-GLC SMEM load must lower to K$-cached scalar s_load_b128:\n{ps_isa}")
        });
    assert!(
        !ps_guest_load_line.contains("glc")
            && !ps_guest_load_line.contains("slc")
            && !ps_guest_load_line.contains("dlc"),
        "pure RO pixel guest SMEM load must remain K$-cached (no glc/slc/dlc): {ps_guest_load_line}"
    );
    assert!(
        !ps_isa.contains("global_load_b128") && !ps_isa.contains("flat_load_b128"),
        "pure RO pixel non-GLC SMEM load must NOT be forced to VMEM global_load_b128:\n{ps_isa}"
    );

    // 3. Execute the pure read-only Pixel shader LIVE on the RX 7800 XT against a real sparse
    //    VkPageTable + VramMirrorPool on bound, low-guard, poison, unmapped, and OOB pages!
    let mirror = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(256 << 20, 256 << 20));
    let mut pt = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).expect("sparse VkPageTable");
    assert!(pt.is_sparse(), "VkPageTable must be in sparse mode");

    let bound_floats = [1.25f32, -2.5f32, 3.75f32, 42.0f32];
    let bound_bits = bound_floats.map(f32::to_bits);
    let b_src = mirror
        .ensure_native_backing_for_page(0xD001, &[], true, &|dst| {
            dst.fill(0);
            write_u32x4(&mut dst[0..16], bound_bits);
            true
        })
        .expect("ReBAR bound page");
    const GP_BOUND: u32 = HIGH_FIRST + 0x10;
    const GP_UNMAPPED: u32 = HIGH_FIRST + 0x20;
    pt.queue_sparse_bind(GP_BOUND, Some(SparsePageTarget::new(b_src.memory, b_src.memory_offset)));
    pt.flush_sparse_binds_sync(&vk).expect("bind sparse page");

    let find_mem_type = |bits: u32, req: vk::MemoryPropertyFlags| -> u32 {
        (0..vk.memory_properties.memory_type_count)
            .find(|&i| (bits & (1 << i)) != 0 && vk.memory_properties.memory_types[i as usize].property_flags.contains(req))
            .expect("memory type")
    };
    let (rt_img, rt_mem, rt_view, rb_buf, rb_mem, rb_ptr) = unsafe {
        let img = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC),
                None,
            )
            .unwrap();
        let ireq = d.get_image_memory_requirements(img);
        let imt = find_mem_type(ireq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let imem = d
            .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(ireq.size).memory_type_index(imt), None)
            .unwrap();
        d.bind_image_memory(img, imem, 0).unwrap();
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .unwrap();

        let buf = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(16 * 7)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
            .unwrap();
        let breq = d.get_buffer_memory_requirements(buf);
        let bmt = find_mem_type(
            breq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let bmem = d
            .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(breq.size).memory_type_index(bmt), None)
            .unwrap();
        d.bind_buffer_memory(buf, bmem, 0).unwrap();
        let ptr = d.map_memory(bmem, 0, 16 * 7, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
        std::ptr::write_bytes(ptr, 0xCC, 16 * 7);
        (img, imem, view, buf, bmem, ptr)
    };

    let probes: [(&str, u64, [u32; 4]); 6] = [
        ("bound", (GP_BOUND as u64) << GUEST_PAGE_SHIFT, bound_bits),
        ("low-guard", 0x0000_0000, [0; 4]),
        ("poison", 0xF000_0000, [0; 4]),
        ("unmapped-high", (GP_UNMAPPED as u64) << GUEST_PAGE_SHIFT, [0; 4]),
        ("oob-64gib", 0x10_0000_0000, [0; 4]),
        ("chunk-tail-straddle", 0x7FFF_FFF8, [0; 4]),
    ];

    unsafe {
        let cp = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();

        let subrange = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let mut cur_layout = vk::ImageLayout::UNDEFINED;
        for (slot, &(_, probe_gva, _)) in probes.iter().enumerate() {
            let to_att = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(if cur_layout == vk::ImageLayout::UNDEFINED {
                    vk::PipelineStageFlags2::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags2::COPY
                })
                .src_access_mask(if cur_layout == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags2::empty()
                } else {
                    vk::AccessFlags2::TRANSFER_READ
                })
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(cur_layout)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(rt_img)
                .subresource_range(subrange)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_att));

            let clear = vk::ClearValue { color: vk::ClearColorValue { float32: [-9.0, -9.0, -9.0, -9.0] } };
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(rt_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear)];
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 } })
                    .layer_count(1)
                    .color_attachments(&att),
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
            let mut abi = AbiPushConstants { page_table_bda: pt.table_bda(), shader_id: 99, ..Default::default() };
            abi.user_sgprs = make_sgprs(probe_gva, 0);
            d.cmd_push_constants(cmd, layout, push_stages, 0, abi.as_bytes());
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);

            let to_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(rt_img)
                .subresource_range(subrange)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
            cur_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;

            let region = [vk::BufferImageCopy::default()
                .buffer_offset((slot * 16) as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })];
            d.cmd_copy_image_to_buffer(cmd, rt_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &region);
        }

        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
        d.end_command_buffer(cmd).unwrap();

        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sub = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &sub, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();

        let out_bytes = std::slice::from_raw_parts(rb_ptr, 16 * probes.len());
        for (slot, &(label, _, expected)) in probes.iter().enumerate() {
            let got = read_u32x4(&out_bytes[slot * 16..(slot + 1) * 16]);
            assert_eq!(
                got, expected,
                "pure RO pixel shader sparse VA probe '{label}' mismatch"
            );
        }

        // Unbind `GP_BOUND` -> RO chunk must re-bind to `sparse_zero_slab_memory` so SMEM
        // `s_load_b128` on the newly-unmapped page returns `[0; 4]` with 0 faults!
        pt.queue_sparse_bind(GP_BOUND, None);
        pt.flush_sparse_binds_sync(&vk).expect("unbind sparse page");

        d.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let to_att = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(rt_img)
            .subresource_range(subrange)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_att));
        let clear = vk::ClearValue { color: vk::ClearColorValue { float32: [-9.0, -9.0, -9.0, -9.0] } };
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(rt_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear)];
        d.cmd_begin_rendering(
            cmd,
            &vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 } })
                .layer_count(1)
                .color_attachments(&att),
        );
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
        let mut abi = AbiPushConstants { page_table_bda: pt.table_bda(), shader_id: 100, ..Default::default() };
        abi.user_sgprs = make_sgprs((GP_BOUND as u64) << GUEST_PAGE_SHIFT, 0);
        d.cmd_push_constants(cmd, layout, push_stages, 0, abi.as_bytes());
        d.cmd_draw(cmd, 3, 1, 0, 0);
        d.cmd_end_rendering(cmd);
        let to_src = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(rt_img)
            .subresource_range(subrange)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(16 * 6)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })];
        d.cmd_copy_image_to_buffer(cmd, rt_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &region);
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
        d.end_command_buffer(cmd).unwrap();
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &sub, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();
        let unbound_got = read_u32x4(std::slice::from_raw_parts(rb_ptr.add(16 * 6), 16));
        assert_eq!(
            unbound_got,
            [0u32; 4],
            "unbinding GP_BOUND must re-bind RO chunk to Zero Slab so SMEM s_load_b128 returns [0; 4]"
        );

        d.destroy_command_pool(cp, None);
        d.unmap_memory(rb_mem);
        d.destroy_buffer(rb_buf, None);
        d.free_memory(rb_mem, None);
        d.destroy_image_view(rt_view, None);
        d.destroy_image(rt_img, None);
        d.free_memory(rt_mem, None);
        d.destroy_pipeline(cs_pipe, None);
        d.destroy_pipeline(gfx_pipe, None);
        d.destroy_shader_module(cs_mod, None);
        d.destroy_shader_module(vs_mod, None);
        d.destroy_shader_module(ps_mod, None);
        d.destroy_pipeline_layout(layout, None);
    }
    drop(pt);
    mirror.destroy();
    drop(bindless);
    validation.assert_clean().expect("0 VVL errors, 0 VVL warnings, 0 SyncVal hazards");
}

/// Ticket 06 default-ON enablement, `HAMLET_SPARSE_VA=0` rollback parity (runtime + shader
/// codegen + `bvh_refit`), sparse-mode `Spill Slab` `VramGpuDirty` GPU->CPU readback coherency,
/// and zero-copy `RebarSlabPool` sparse chunk binding under `Validation=1` + SyncVal ON.
#[test]
fn seam_ab_default_on_rollback_to_legacy_pt_and_spill_rebar_coherency_zero_vvl() {
    let _guard = RuntimeSparseModeGuard::new();
    set_sparse_va_override(None);
    set_sparse_va_runtime_mode(None);

    let vk = std::sync::Arc::new(
        VkContext::new(&VkConfig {
            app_name: "Hamlet-SparseVA-DefaultOn-Rollback".into(),
            enable_validation: true,
            enable_sync_validation: true,
            enable_descriptor_buffer: false,
            enable_ray_query: false,
            enable_mesh_shader: false,
            ..Default::default()
        })
        .expect("VkContext with VVL + SyncVal"),
    );
    assert!(vk.caps.has_sparse_va, "RX 7800 XT must support hardware sparse VA");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;
    let gpu = crate::gpu::GpuMemory::default();

    // 1. Default-ON verification when `HAMLET_SPARSE_VA` is unset.
    if std::env::var_os("HAMLET_SPARSE_VA").is_none() {
        assert!(hamlet_vk::sparse_va_enabled(), "hamlet-vk must default HAMLET_SPARSE_VA=1");
        assert!(sparse_va_enabled(), "hamlet-spv must default HAMLET_SPARSE_VA=1");
    }
    let mirror = VramMirrorPool::new_with_config(&vk, VramMirrorConfig::enabled_with_caps(128 << 20, 128 << 20));
    let pt_default = VkPageTable::new_with_mirror(&vk, &mirror).expect("default VkPageTable");
    if std::env::var_os("HAMLET_SPARSE_VA").is_none() {
        assert!(pt_default.is_sparse(), "VkPageTable::new_with_mirror must activate sparse VA by default");
        assert_eq!(pt_default.bvh_refit_params().null_bda, 0, "default sparse VA must select Chunk Table bvh_refit");
    }

    // 2. Sparse VA `Spill Slab` (`gpu_write_excluded` / `PinnedHost`) GPU->CPU readback coherency
    //    AND zero-copy `RebarSlabPool` sparse binding (no duplicate VramMirrorPool ReBAR copy).
    let active_on = crate::vk_bridge::resolve_and_sync_sparse_va_mode(&vk, Some(&gpu), true, true);
    assert!(active_on);
    let sparse_spv = compile_rdna_copy_uvec4_current_mode();
    let sparse_pack_id = crate::spirv_disk::current_compiler_id();

    // Verify `RebarSlabPool` pages bind directly into Sparse VA Chunks without creating any
    // duplicate `VramMirrorPool` ReBAR slabs.
    let rebar_pool = hamlet_vk::host_mem::RebarSlabPool::new(&vk);
    assert!(rebar_pool.is_enabled(), "RebarSlabPool must enable on RX 7800 XT");
    let rebar_alloc = rebar_pool.alloc(GUEST_PAGE_SIZE as usize, GUEST_PAGE_SIZE as usize).expect("rebar alloc");
    let rebar_va = rebar_alloc.ptr() as u64;
    let pat_rebar = [0xCAFE_1111u32, 0xBABE_2222, 0xDEAD_3333, 0xBEEF_4444];
    unsafe {
        std::ptr::write_bytes(rebar_alloc.ptr(), 0, GUEST_PAGE_SIZE as usize);
        write_u32x4(std::slice::from_raw_parts_mut(rebar_alloc.ptr(), 16), pat_rebar);
    }
    let mut importer = hamlet_vk::HostMemoryImporter::new(&vk);
    for slab in rebar_pool.slabs_snapshot() {
        importer.register_rebar_slab(&slab);
    }
    assert!(
        importer.lookup_native_rebar_page(rebar_va).is_some(),
        "registered RebarSlabPool page must resolve via lookup_native_rebar_page"
    );

    // Sync `rebar_va` via `sync_with_mirror` into a fresh sparse `VkPageTable` and confirm
    // `mirror.stats().rebar_slabs == 0` (zero duplicate ReBAR copy).
    let mut pt_sparse = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), true).expect("sparse VkPageTable");
    let mut alias_space = hamlet_vk::page_table::GuestAliasSpace::default();
    let rebar_gva = alias_space.alias(rebar_va, GUEST_PAGE_SIZE).expect("alias rebar page");
    pt_sparse.sync_with_mirror(&vk, &mut importer, alias_space.regions(), Some(&mirror));
    assert_eq!(
        mirror.stats().rebar_slabs,
        0,
        "RebarSlabPool pages must bind directly into Sparse VA Chunks without duplicating into VramMirrorPool"
    );

    // Allocate a `gpu_write_excluded` Spill Slab destination page for GPU write + readback proof.
    const SPILL_HOST_PAGE: u64 = 0xE100;
    const SPILL_HOST_VA: u64 = SPILL_HOST_PAGE << GUEST_PAGE_SHIFT;
    const GP_SPILL_DST: u32 = HIGH_FIRST + 0x40;
    let _ = mirror.mark_gpu_writable_range(SPILL_HOST_VA, GUEST_PAGE_SIZE);
    let spill_binding = mirror
        .ensure_native_backing_for_page(SPILL_HOST_PAGE, &[GP_SPILL_DST], true, &|dst| {
            dst.fill(0);
            true
        })
        .expect("gpu_write_excluded page must allocate in native Spill Slab");
    assert_eq!(spill_binding.backing, hamlet_vk::vram_mirror::MirrorBacking::Spill);
    pt_sparse.queue_sparse_bind(GP_SPILL_DST, Some(SparsePageTarget::from(spill_binding)));
    pt_sparse.flush_sparse_binds_sync(&vk).expect("bind rebar + spill sparse pages");

    // Dispatch sparse-VA shader copying `rebar_gva` -> `GP_SPILL_DST` (ReBAR direct -> Spill Slab)
    // and verify `mark_gpu_write_range` + `readback_vram_gpu_dirty_page_with_copy` delivers exact bytes!
    unsafe {
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(112)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&sparse_spv), None).unwrap();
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
            .expect("sparse compute pipeline")[0];
        let cp = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
            .unwrap();
        let cmd = d
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let mut abi = AbiPushConstants { page_table_bda: pt_sparse.table_bda(), shader_id: 91, ..Default::default() };
        abi.user_sgprs = make_sgprs(rebar_gva, (GP_SPILL_DST as u64) << GUEST_PAGE_SHIFT);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, abi.as_bytes());
        d.cmd_dispatch(cmd, 1, 1, 1);
        d.end_command_buffer(cmd).unwrap();
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sub = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &sub, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();
        d.destroy_command_pool(cp, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
    }

    let dirty_spill = mirror.mark_gpu_write_range(SPILL_HOST_VA, 16);
    assert_eq!(
        dirty_spill,
        vec![(SPILL_HOST_PAGE, 0x0001)],
        "sparse mode must mark GPU-written Spill Slab page VramGpuDirty"
    );
    let mut got_spill = [0u32; 4];
    let kept_pinned = mirror
        .readback_vram_gpu_dirty_page_with_copy(PhysicalPageKey(SPILL_HOST_PAGE), |bytes, _base, mask| {
            assert_eq!(mask, 0x0001);
            got_spill = read_u32x4(&bytes[0..16]);
        })
        .expect("Spill Slab VramGpuDirty readback must succeed");
    assert!(!kept_pinned, "non-pinned gpu_write_excluded Spill Slab readback must keep page fault-tracked (HostClean)");
    assert_eq!(
        got_spill, pat_rebar,
        "sparse-mode Spill Slab GPU->CPU readback must match direct RebarSlabPool source bit-for-bit"
    );
    assert_eq!(
        mirror.page_owner_state(PhysicalPageKey(SPILL_HOST_PAGE)),
        Some(hamlet_vk::vram_mirror::PageOwnerState::HostClean),
        "after readback, non-pinned gpu_write_excluded Spill page must return to HostClean (not PinnedHost)"
    );

    // 3. `HAMLET_SPARSE_VA=0` rollback parity: runtime + shader codegen + `bvh_refit`.
    let active_rollback = crate::vk_bridge::resolve_and_sync_sparse_va_mode(&vk, Some(&gpu), false, true);
    assert!(!active_rollback, "HAMLET_SPARSE_VA=0 must cleanly revert to legacy PT");
    assert!(!gpu.is_sparse_va_active());
    assert!(!sparse_va_enabled(), "main thread must observe legacy PT under HAMLET_SPARSE_VA=0");
    let (w_sparse, w_var, w_pack_id, legacy_spv) = std::thread::spawn(|| {
        (
            sparse_va_enabled(),
            codegen_variant(),
            crate::spirv_disk::current_compiler_id(),
            compile_rdna_copy_uvec4_current_mode(),
        )
    })
    .join()
    .expect("rollback worker join");
    assert!(!w_sparse, "worker thread must observe legacy PT under HAMLET_SPARSE_VA=0");
    assert_eq!(w_var & (1 << 5), 0, "legacy rollback codegen_variant bit 5 must be 0");
    assert_ne!(w_pack_id, sparse_pack_id, "rollback pack ID must stay isolated from sparse VA pack ID");
    assert_ne!(legacy_spv, sparse_spv, "rollback legacy SPIR-V must differ from sparse SPIR-V");

    let mut pt_legacy = VkPageTable::new_with_sparse_mode(&vk, Some(&mirror), false).expect("rollback legacy VkPageTable");
    assert!(!pt_legacy.is_sparse(), "rollback VkPageTable must run in legacy 8 MiB PT mode");
    let legacy_params = pt_legacy.bvh_refit_params();
    assert_ne!(legacy_params.pt_bda, 0);
    assert_ne!(legacy_params.null_bda, 0, "rollback bvh_refit must pass non-zero null_bda (legacy PT mode)");
    assert_ne!(legacy_params.sink_bda, 0, "rollback bvh_refit must pass non-zero sink_bda");

    // Verify `BvhRefitPass` executes cleanly in legacy PT rollback mode (`null_bda != 0`).
    const GP_SRC: u32 = 0x3000;
    const GP_DST: u32 = 0x3001;
    const GP_VB0: u32 = 0x3002;
    const GP_VB1: u32 = 0x3003;
    const GP_IB: u32 = 0x3004;
    let fix = crate::bvh::build_sparse_va_bvh_refit_fixture(
        (GP_DST as u64) << GUEST_PAGE_SHIFT,
        (0x3100u64) << GUEST_PAGE_SHIFT,
    );
    unsafe {
        let alloc_host_page = |init: &[u8]| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = d
                .create_buffer(&vk::BufferCreateInfo::default().size(GUEST_PAGE_SIZE).usage(usage), None)
                .unwrap();
            let reqs = d.get_buffer_memory_requirements(buf);
            let mt = vk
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
                        .memory_type_index(mt)
                        .push_next(&mut flags),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
            std::ptr::write_bytes(ptr, 0, GUEST_PAGE_SIZE as usize);
            std::ptr::copy_nonoverlapping(init.as_ptr(), ptr, init.len());
            let bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            (buf, mem, ptr, bda)
        };

        let page_bytes = GUEST_PAGE_SIZE as usize;
        let p0_len = page_bytes - fix.vb_f32_offset;
        let mut vb_p0 = vec![0u8; page_bytes];
        let mut vb_p1 = vec![0u8; page_bytes];
        vb_p0[fix.vb_f32_offset..].copy_from_slice(&fix.def_vb_f32[..p0_len]);
        vb_p1[..fix.def_vb_f32.len() - p0_len].copy_from_slice(&fix.def_vb_f32[p0_len..]);
        let bufs = [
            (GP_SRC, alloc_host_page(&fix.init_blas_f32)),
            (GP_DST, alloc_host_page(&[])),
            (GP_VB0, alloc_host_page(&vb_p0)),
            (GP_VB1, alloc_host_page(&vb_p1)),
            (GP_IB, alloc_host_page(&fix.ib_f32)),
        ];
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(112)];
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range), None)
            .unwrap();
        let mut refit = BvhRefitPass::new(&vk, layout, 2).expect("BvhRefitPass");
        let cp = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
            .unwrap();
        let cmd = d
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))
            .unwrap()[0];
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
        let direct: Vec<(u32, u64)> = bufs.iter().map(|&(gp, (_, _, _, bda))| (gp, bda)).collect();
        pt_legacy.record_direct_updates(cmd, &direct);
        let blas_job = BlasRefitJob {
            src_gva: (GP_SRC as u64) << GUEST_PAGE_SHIFT,
            dst_gva: (GP_DST as u64) << GUEST_PAGE_SHIFT,
            leaf_off: fix.blas_f32_leaf_off,
            nleaf: fix.blas_f32_nleaf,
            int_off: fix.blas_f32_int_off,
            parents_off: fix.blas_f32_parents_off,
            nbox: fix.blas_f32_nbox,
            geoms: vec![BlasRefitGeom {
                vb_gva: ((GP_VB0 as u64) << GUEST_PAGE_SHIFT) + fix.vb_f32_offset as u64,
                ib_gva: (GP_IB as u64) << GUEST_PAGE_SHIFT,
                xform_gva: 0,
                vb_stride: fix.vb_f32_stride,
                vertex_count: fix.vb_f32_count,
                index_count: fix.ib_f32_count,
                index_format: 57,
                vertex_format: 6,
                flags: 1,
                meshlet: None,
            }],
        };
        assert!(
            refit
                .record_blas_batch(cmd, layout, vk::ShaderStageFlags::COMPUTE, 1, legacy_params, &[blas_job])
                .expect("rollback legacy bvh_refit")
        );
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        d.end_command_buffer(cmd).unwrap();
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sub = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &sub, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();
        let out_f32 = std::slice::from_raw_parts(bufs[1].1.2, fix.init_blas_f32.len());
        for k in 0..6 {
            let g = f32::from_le_bytes(out_f32[0x10 + k * 4..0x14 + k * 4].try_into().unwrap());
            let c = f32::from_le_bytes(fix.cpu_refit_blas_f32[0x10 + k * 4..0x14 + k * 4].try_into().unwrap());
            assert!(
                (g - c).abs() < 1e-5,
                "rollback legacy bvh_refit root_aabb[{k}] mismatch: gpu={g} cpu={c}"
            );
        }
        d.destroy_command_pool(cp, None);
        drop(refit);
        d.destroy_pipeline_layout(layout, None);
        for (_, (buf, mem, _, _)) in bufs {
            d.unmap_memory(mem);
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
    }

    drop(pt_legacy);
    drop(pt_sparse);
    drop(pt_default);
    drop(importer);
    drop(rebar_alloc);
    drop(rebar_pool);
    mirror.destroy();
    validation.assert_clean().expect("0 VVL errors, 0 VVL warnings, 0 SyncVal hazards");
}
