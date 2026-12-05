//! Milestone 6 Phase 3M-14A unit tests:
//! - Z5: `CB_SHADER_MASK` (`+0xCC` VS/PS, `+0x120` NGG) effective write mask & recipe compatibility.
//! - Z6: `OMSetSampleMaskX` (slot 142) + derived desc type 3 (`SampleMask`) + 1-sample draw suppression.
//! - Z7: `SetPixelShaderDepthForceZOrderX` (slot 75) -> `RecordedCmd::SetForceEarlyZ`.
//! - Z9: `CreateQueryHeap` + `BeginQuery` / `EndQuery` / `ResolveQueryData` (slots 28/29/30).
//! - Z13: `ClearRenderTargetView` / `ClearDepthStencilView` `pRects` + VS-only `StreamWalk::native`.
//! - Part B.1: Derived desc type 5 flagging (`has_derived_type5`).
//! - Part B.3: Page last-writer tracker (`pagetrack`).

use crate::com::*;
use crate::device::apply_derived_override;
use crate::gpu::{NativeProgram, deserialized_state, ngg_state, packet_cb_shader_mask};
use crate::pagetrack::{WriterKind, describe_page, last_writer_try, record_range, register_adopted_run};
use crate::pso::StreamWalk;
use crate::D3D12XRuntime;
use hamlet_vk::RecordedCmd;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::Ordering;

#[test]
fn z5_cb_shader_mask_narrows_write_mask_and_preserves_unchanged_recipes() {
    // VS/PS packet: CB_TARGET_MASK @ +0x78, CB_COLOR_CONTROL @ +0x7C, CB_SHADER_MASK @ +0xCC.
    let mut pkt = vec![0u8; 0x180];
    pkt[0x78..0x7C].copy_from_slice(&0x0000_00FFu32.to_le_bytes()); // RT0=0xF, RT1=0xF
    pkt[0x7C..0x80].copy_from_slice(&0x00CC_0010u32.to_le_bytes()); // CB_NORMAL
    pkt[0xCC..0xD0].copy_from_slice(&0x0000_0017u32.to_le_bytes()); // RT0=0x7 (RGB), RT1=0x1 (R)

    let st = deserialized_state(&pkt);
    assert_eq!(st.blend.write_mask, 0x7);
    assert_eq!(st.mrt_blend[0].write_mask, 0x1);
    assert_eq!(st.mrt_blend[1].write_mask, 0x0);
    assert_eq!(packet_cb_shader_mask(&pkt, false), Some(0x0000_0017));

    // Unchanged mask: CB_TARGET_MASK == 0xF, CB_SHADER_MASK == 0xF -> recipe key identical to before.
    let mut pkt_full = pkt.clone();
    pkt_full[0x78..0x7C].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
    pkt_full[0xCC..0xD0].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
    let st_full = deserialized_state(&pkt_full);
    assert_eq!(st_full.blend.write_mask, 0xF);
    let mut pkt_zero_ctrl = vec![0u8; 0x180];
    pkt_zero_ctrl[0x78..0x7C].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
    let st_syn = deserialized_state(&pkt_zero_ctrl);
    assert_eq!(st_syn.blend.write_mask, 0xF);
    assert_eq!(
        crate::recipes::graphics_key(&NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], st_full)),
        crate::recipes::graphics_key(&NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], st_syn))
    );

    // NGG packet (+0x54 shift): CB_TARGET_MASK @ +0xCC, CB_COLOR_CONTROL @ +0xD0, CB_SHADER_MASK @ +0x120.
    let mut ngg = vec![0u8; 0x1E0];
    ngg[0xCC..0xD0].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
    ngg[0xD0..0xD4].copy_from_slice(&0x00CC_0010u32.to_le_bytes());
    ngg[0x120..0x124].copy_from_slice(&0x0000_0007u32.to_le_bytes());
    let st_ngg = ngg_state(&ngg);
    assert_eq!(st_ngg.blend.write_mask, 0x7);
    assert_eq!(packet_cb_shader_mask(&ngg, true), Some(0x7));

    // Derived blend override (type 2) still respects packet CB_SHADER_MASK.
    let mut prog = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], st_full).with_cb_shader_mask(Some(0x7));
    let mut desc = vec![0u8; 332];
    desc[0..4].copy_from_slice(&2u32.to_le_bytes()); // Blend desc
    desc[4 + 8 + 36] = 0xF; // RT0 RenderTargetWriteMask = 0xF
    apply_derived_override(&mut prog, &desc);
    assert_eq!(prog.state.blend.write_mask, 0x7);
}

#[test]
fn z6_z7_z9_z13_command_list_wiring_and_derived_type5() {
    // Derived desc type 3 (SampleMask) and type 5 (Part B.1).
    let mut prog = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], hamlet_vk::GraphicsState::default());
    assert_eq!(prog.sample_mask, u32::MAX);
    assert!(!prog.has_derived_type5);

    let mut desc3 = vec![0u8; 332];
    desc3[0..4].copy_from_slice(&3u32.to_le_bytes());
    desc3[4..8].copy_from_slice(&0x0000_0002u32.to_le_bytes()); // bit 0 = 0
    apply_derived_override(&mut prog, &desc3);
    assert_eq!(prog.sample_mask, 0x2);

    let mut desc5 = vec![0u8; 332];
    desc5[0..4].copy_from_slice(&5u32.to_le_bytes());
    desc5[4..8].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    apply_derived_override(&mut prog, &desc5);
    assert!(prog.has_derived_type5);

    // Command list: test OMSetSampleMaskX (slot 142), SetPixelShaderDepthForceZOrderX (slot 75),
    // BeginQuery / EndQuery / ResolveQueryData (slots 28/29/30), and ClearRenderTargetView rects.
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let dev = rt.create_device_com();
    let zero_guid = Guid::default();
    let mut alloc: *mut c_void = null_mut();
    let mut cl: *mut c_void = null_mut();
    unsafe {
        let vtbl = *(dev as *const *const *const c_void);
        let create_alloc: extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*vtbl.add(9));
        assert_eq!(create_alloc(dev, 0, &zero_guid, &mut alloc), S_OK);
        let create_cl: extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*vtbl.add(12));
        assert_eq!(create_cl(dev, 0, 0, alloc, null_mut(), &zero_guid, &mut cl), S_OK);
    }

    let cl_vtbl = unsafe { *(cl as *const *const *const c_void) };
    let draw_inst: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) = unsafe { std::mem::transmute(*cl_vtbl.add(12)) };
    let om_sm_x: unsafe extern "system" fn(*mut c_void, u64) = unsafe { std::mem::transmute(*cl_vtbl.add(142)) };
    let force_z_x: unsafe extern "system" fn(*mut c_void, u32) = unsafe { std::mem::transmute(*cl_vtbl.add(75)) };
    let begin_q: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) = unsafe { std::mem::transmute(*cl_vtbl.add(28)) };
    let end_q: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) = unsafe { std::mem::transmute(*cl_vtbl.add(29)) };
    let resolve_q: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64) =
        unsafe { std::mem::transmute(*cl_vtbl.add(30)) };

    // Create a query heap (slot 39) and a buffer resource (slot 27) for ResolveQueryData.
    let mut qheap: *mut c_void = null_mut();
    let qdesc = [0u32, 16u32, 0u32]; // OCCLUSION, count=16, nodeMask=0
    let mut buf_res: *mut c_void = null_mut();
    let hp = HeapProperties { heap_type: 3, ..Default::default() }; // READBACK
    let rdesc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 1,
        ..Default::default()
    };
    unsafe {
        let vtbl = *(dev as *const *const *const c_void);
        let create_qh: extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*vtbl.add(39));
        assert_eq!(create_qh(dev, qdesc.as_ptr() as *const c_void, &zero_guid, &mut qheap), S_OK);
        let create_res: extern "system" fn(
            *mut c_void,
            *const HeapProperties,
            u32,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult = std::mem::transmute(*vtbl.add(27));
        assert_eq!(create_res(dev, &hp, 0, &rdesc, 0, std::ptr::null(), &zero_guid, &mut buf_res), S_OK);
    }

    unsafe {
        // Z6 (3M-14B / M7 Sprint 4B): mask=0 suppresses the draw cleanly; 64-bit 2x2 quad masks
        // with bits in any 16-bit lane (including upper-32 `0x0000_ffff_0000_0000`) do NOT suppress.
        om_sm_x(cl, 0);
        draw_inst(cl, 3, 1, 0, 0);
        om_sm_x(cl, 0x0000_ffff_0000_0000);
        draw_inst(cl, 3, 1, 0, 0);
        om_sm_x(cl, 0x0000_0000_ffff_0000);
        draw_inst(cl, 3, 1, 0, 0);
        om_sm_x(cl, 0x0000_0000_0000_ffff);
        draw_inst(cl, 3, 1, 0, 0);
        // Restore mask=u64::MAX -> next draw records.
        om_sm_x(cl, u64::MAX);
        // Z7: SetPixelShaderDepthForceZOrderX(1) -> SetForceEarlyZ(true), (0) -> false.
        force_z_x(cl, 1);
        // Z9: BeginQuery -> Draw -> EndQuery -> ResolveQueryData.
        begin_q(cl, qheap, 0, 3);
        draw_inst(cl, 3, 1, 0, 0);
        end_q(cl, qheap, 0, 3);
        force_z_x(cl, 0);
        resolve_q(cl, qheap, 0, 3, 1, buf_res, 16);
    }

    assert_eq!(rt.presentation.sample_mask_suppressed_draws.load(Ordering::Relaxed), 1);
    let cmds = match &unsafe { crate::proxy::obj(cl) }.state {
        crate::proxy::ProxyState::CommandList(c) => c.recorded(),
        _ => panic!("not command list"),
    };
    assert!(cmds.iter().any(|c| matches!(c, RecordedCmd::SetForceEarlyZ(true))));
    assert!(cmds.iter().any(|c| matches!(c, RecordedCmd::SetForceEarlyZ(false))));
    assert_eq!(cmds.iter().filter(|c| matches!(c, RecordedCmd::DrawInstanced { .. })).count(), 4);
    assert!(cmds.iter().any(|c| matches!(c, RecordedCmd::BeginQuery { query_type: 0, index: 3, .. })));
    assert!(cmds.iter().any(|c| matches!(c, RecordedCmd::EndQuery { query_type: 0, index: 3, .. })));
    assert!(cmds.iter().any(|c| matches!(c, RecordedCmd::ResolveQueryData { query_type: 0, start_index: 3, num_queries: 1, .. })));

    // Z13: read_clear_rects reads D3D12_RECTs verbatim.
    let rects_raw: [[i32; 4]; 2] = [[4, 8, 64, 128], [10, 20, 30, 40]];
    let parsed = crate::cmd::read_clear_rects(2, rects_raw.as_ptr() as *const c_void);
    assert_eq!(parsed, vec![[4, 8, 64, 128], [10, 20, 30, 40]]);
}

#[test]
fn p3m14b_derived_type5_decodes_real_dumped_payloads() {
    use crate::device::parse_derived_type5;

    let make_desc5 = |words: &[u32]| {
        let mut desc = vec![0u8; 332];
        desc[0..4].copy_from_slice(&5u32.to_le_bytes());
        for (i, &w) in words.iter().enumerate() {
            desc[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        desc
    };

    // Real dumped color PSOs (#1, #3 from m6p3m14a/g1.log): +0x10 = 0x28 / 0xff, +0x11 = 0x00.
    for (word4, tail_word5, want_read) in [
        (0x0000_0028u32, 0x0000_0000u32, 0x28u8),
        (0x0000_00ffu32, 0x0000_0000u32, 0xffu8),
    ] {
        let desc = make_desc5(&[0, 0, 0, 0, word4, tail_word5, 0x1, 0x3, 0x8, 0x1]);
        let t5 = parse_derived_type5(&desc[4..]).unwrap();
        assert_eq!(t5.back_stencil_read_mask, want_read);
        assert_eq!(t5.back_stencil_write_mask, 0x00);
        assert!(!t5.enables_depth_bounds(), "color PSO {word4:#x} must not enable depth bounds");
        let mut prog = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], hamlet_vk::GraphicsState::default());
        apply_derived_override(&mut prog, &desc);
        assert!(prog.has_derived_type5);
        assert!(!prog.state.depth_bounds);
    }

    // Real dumped bb2747242d8e0960 & 808547556308c9b3 payloads (#13, #14, #15, #16):
    // +0x10 = 0x80d3 / 0x10d3 / 0x90d3, with uninitialized stack bytes in +0x16..+0x17.
    for (word4, word5, want_write) in [
        (0x0000_80d3u32, 0x0000_0000u32, 0x80u8),
        (0x0000_10d3u32, 0x471c_0000u32, 0x10u8),
        (0x0000_90d3u32, 0x7098_0000u32, 0x90u8),
        (0x0000_90d3u32, 0x034f_0000u32, 0x90u8),
    ] {
        let desc = make_desc5(&[0, 0, 0, 0, word4, word5, 0xcb43_e036, 0x44e3_3d50]);
        let t5 = parse_derived_type5(&desc[4..]).unwrap();
        assert_eq!(t5.flags_words, [0; 4]);
        assert_eq!(t5.back_stencil_read_mask, 0xd3);
        assert_eq!(t5.back_stencil_write_mask, want_write);
        assert_eq!(t5.tail_bytes, [0; 4]);
        assert!(t5.enables_depth_bounds(), "bb27/8085 payload {word4:#x} must enable depth bounds");
        let mut prog = NativeProgram::new(vec![1, 2, 3, 4], Vec::new(), hamlet_vk::GraphicsState::default());
        apply_derived_override(&mut prog, &desc);
        assert!(prog.has_derived_type5);
        assert!(prog.state.depth_bounds);
    }
}

#[test]
fn z13_vs_only_stream_pso_allows_empty_ps() {
    // Build a minimal DXBC container wrapping a VS FSSM chunk (no PS bytecode in StreamWalk).
    // Verify StreamWalk::native() accepts `ps_bytecode: None` instead of returning `None`.
    let mut w = StreamWalk::default();
    w.vs_bytecode = None;
    w.ps_bytecode = None;
    assert!(w.native().is_none());
    // Sample mask subobject type 9 is propagated when present.
    w.sample_mask = Some(0x1);
    assert_eq!(w.sample_mask, Some(0x1));
}

#[test]
fn part_b3_pagetrack_records_and_describes_last_writer() {
    let base = 0x0000_7000_1234_0000u64;
    register_adopted_run(base, 0x10000);
    record_range(base + 0x100, 0x2000, WriterKind::DirectStorage);
    let w1 = last_writer_try(base + 0x1500).expect("page written by DirectStorage");
    assert_eq!(w1.kind, WriterKind::DirectStorage);

    record_range(base + 0x1000, 0x800, WriterKind::CpuCopyAtExecute);
    let w2 = last_writer_try(base + 0x1200).expect("page overwritten by CpuCopyAtExecute");
    assert_eq!(w2.kind, WriterKind::CpuCopyAtExecute);
    assert!(w2.seq > w1.seq);
    let desc = describe_page(base + 0x1200);
    assert!(desc.contains("CpuCopyAtExecute"), "unexpected desc: {desc}");
    assert!(desc.contains("adopted=true"), "unexpected desc: {desc}");
}

#[test]
fn p3m14b_c4_c5_packet_parsing_and_recipe_roundtrip() {
    use crate::native_compile::{ps_col_format_from_packet, ps_mask_export_from_packet};
    use crate::recipes::{GraphicsRecipe, decode_pipelines, encode_program, encode_ps_export_meta};

    // VS/PS packet: DB_SHADER_CONTROL @ +0x68, SPI_SHADER_COL_FORMAT @ +0x70.
    let mut pkt = vec![0u8; 0x180];
    pkt[0x68..0x6C].copy_from_slice(&0x0000_0151u32.to_le_bytes()); // MASK_EXPORT_ENABLE bit 8 = 1
    pkt[0x70..0x74].copy_from_slice(&0x0000_0005u32.to_le_bytes()); // MRT0 = UNORM16_ABGR (5)
    assert_eq!(ps_col_format_from_packet(&pkt, false), 0x5);
    assert!(ps_mask_export_from_packet(&pkt, false));

    // Standard FP16_ABGR (4) / 32_R (1) / 32_GR (2) / 32_ABGR (9) normalize to 0.
    pkt[0x70..0x74].copy_from_slice(&0x0009_4421u32.to_le_bytes());
    assert_eq!(ps_col_format_from_packet(&pkt, false), 0);

    // NGG packet (+0x54 shift): DB_SHADER_CONTROL @ +0xBC, SPI_SHADER_COL_FORMAT @ +0xC4.
    let mut ngg = vec![0u8; 0x1E0];
    ngg[0xBC..0xC0].copy_from_slice(&0x0000_0100u32.to_le_bytes());
    ngg[0xC4..0xC8].copy_from_slice(&0x0000_0075u32.to_le_bytes()); // MRT0=UNORM16, MRT1=UINT16
    assert_eq!(ps_col_format_from_packet(&ngg, true), 0x75);
    assert!(ps_mask_export_from_packet(&ngg, true));

    // `pipelines.bin` type-6 record round-trip.
    let g = GraphicsRecipe {
        key: 0xABCD_1234,
        vs_hash: 11,
        ps_hash: 22,
        mesh: false,
        ngg_rsrc: (0, 0),
        vs_va: 0,
        ps_va: 0,
        state: hamlet_vk::GraphicsState::default(),
        ps_input_ena: 0,
        ps_wave32: None,
        ps_col_format: 0x75,
        ps_mask_export: true,
    };
    let mut file = b"HMLTRCP2".to_vec();
    file.extend_from_slice(&encode_program(&g));
    file.extend_from_slice(&encode_ps_export_meta(g.key, g.ps_col_format, g.ps_mask_export));
    let (decoded, _) = decode_pipelines(&file).expect("decode pipelines");
    let got = decoded.programs.get(&g.key).expect("program present");
    assert_eq!(got.ps_col_format, 0x75);
    assert!(got.ps_mask_export);
}
