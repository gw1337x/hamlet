//! Milestone 6 phase 3M-13B unit tests:
//! 1. `HAMLET_EXIT_ON_DEVICE_LOST` env-var parser (`DEVICE_LOST_EXIT_CODE == 77`);
//! 2. `SPI_PS_IN_CONTROL.PS_W32_EN` packet parsing (`+0x5C` VS/PS, `+0xB0` NGG) and propagation;
//! 3. Compute single-width EXEC override (`311b9e5fc666d0b5` Wave32 override + `spirv-val`);
//! 4. Vertex-only (depth/stencil-only) deserialized & derived graphics PSO creation & compilation.

use crate::gpu::{CompileCache, NativeCompute, NativeProgram};
use crate::native_compile::{ComputeRegs, compute_exec_width_counts, ps_w32_en_from_packet};
use crate::pso::{DeserializeGraphicsPsoX, DeserializeShaderX, native_from_deserialized};
use crate::vk_bridge::{DEVICE_LOST_EXIT_CODE, parse_exit_on_device_lost};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{ExpTarget, Inst, Operand, ScalarAlu1Op, ScalarDst};
use std::ptr::{null, null_mut};

fn assemble_bytes(insts: Vec<Inst>) -> Vec<u8> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish().into_iter().flat_map(u32::to_le_bytes).collect()
}

fn make_compute_packet(threads: [u32; 3], wave32_bit: bool) -> Vec<u8> {
    let mut p = vec![0u8; 28];
    let xy = (threads[0] & 0xFFFF) | ((threads[1] & 0xFFFF) << 16);
    let zw = (threads[2] & 0xFFFF) | if wave32_bit { 1 << 20 } else { 0 };
    p[0x0C..0x10].copy_from_slice(&xy.to_le_bytes());
    p[0x10..0x14].copy_from_slice(&zw.to_le_bytes());
    p[0x14..0x18].copy_from_slice(&0x0000_0003u32.to_le_bytes()); // rsrc1
    p[0x18..0x1C].copy_from_slice(&((6u32 << 1) | (1 << 7) | (1 << 8)).to_le_bytes()); // rsrc2
    p
}

#[test]
fn exit_on_device_lost_parser_and_code() {
    assert_eq!(DEVICE_LOST_EXIT_CODE, 77);
    assert!(!parse_exit_on_device_lost(None));
    assert!(!parse_exit_on_device_lost(Some("")));
    assert!(!parse_exit_on_device_lost(Some("0")));
    assert!(!parse_exit_on_device_lost(Some("false")));
    assert!(!parse_exit_on_device_lost(Some("no")));
    assert!(parse_exit_on_device_lost(Some("1")));
    assert!(parse_exit_on_device_lost(Some(" 1 ")));
    assert!(parse_exit_on_device_lost(Some("true")));
    assert!(parse_exit_on_device_lost(Some("TRUE")));
    assert!(parse_exit_on_device_lost(Some("yes")));
}

#[test]
fn ps_w32_en_packet_parsing_vsps_and_ngg() {
    // Short packet -> None
    assert_eq!(ps_w32_en_from_packet(&[0u8; 0x5C], false), None);
    assert_eq!(ps_w32_en_from_packet(&[0u8; 0xB0], true), None);

    // Zero-padded synthetic packet -> None (heuristic fallback)
    let zero_pkt = vec![0u8; 0x180];
    assert_eq!(ps_w32_en_from_packet(&zero_pkt, false), None);
    assert_eq!(ps_w32_en_from_packet(&zero_pkt, true), None);

    // Real VS/PS packet: SPI_PS_INPUT_ENA (+0x58) = 0x2, SPI_PS_IN_CONTROL (+0x5C) bit 15 clear -> Some(false)
    let mut vs_pkt = vec![0u8; 0x180];
    vs_pkt[0x58..0x5C].copy_from_slice(&0x2u32.to_le_bytes());
    vs_pkt[0x5C..0x60].copy_from_slice(&0x0000_0002u32.to_le_bytes());
    assert_eq!(ps_w32_en_from_packet(&vs_pkt, false), Some(false));

    // Set bit 15 (`PS_W32_EN`) at +0x5C -> Some(true)
    vs_pkt[0x5C..0x60].copy_from_slice(&0x0000_8002u32.to_le_bytes());
    assert_eq!(ps_w32_en_from_packet(&vs_pkt, false), Some(true));

    // Real NGG packet (+0x54 shift): SPI_PS_INPUT_ENA (+0xAC), SPI_PS_IN_CONTROL (+0xB0)
    let mut ngg_pkt = vec![0u8; 0x1E0];
    ngg_pkt[0xAC..0xB0].copy_from_slice(&0x8802u32.to_le_bytes());
    ngg_pkt[0xB0..0xB4].copy_from_slice(&0x0000_0004u32.to_le_bytes());
    assert_eq!(ps_w32_en_from_packet(&ngg_pkt, true), Some(false));
    ngg_pkt[0xB0..0xB4].copy_from_slice(&0x0000_8004u32.to_le_bytes());
    assert_eq!(ps_w32_en_from_packet(&ngg_pkt, true), Some(true));

    // Propagation through `native_from_deserialized`
    let vs = assemble_bytes(vec![Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: true, vm: false, vsrc: [0, 0, 0, 0] }]);
    let ps = assemble_bytes(vec![
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(20), src0: Operand::InlineInt(1) },
        Inst::Sop1 { op: ScalarAlu1Op::OrSaveExecB64, sdst: ScalarDst::Sgpr(22), src0: Operand::InlineInt(1) },
        Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, compr: false, done: true, vm: false, vsrc: [0, 0, 0, 0] },
    ]);
    let none = DeserializeShaderX { p_gpu_instructions: null(), gpu_instructions_size: 0, p_meta_data: null(), meta_data_size: 0 };
    let desc = DeserializeGraphicsPsoX {
        p_root_signature: null_mut(),
        p_packet: vs_pkt.as_ptr() as *mut _,
        packet_size: vs_pkt.len(),
        p_meta_data: null_mut(),
        meta_data_size: 0,
        vs: DeserializeShaderX { p_gpu_instructions: vs.as_ptr(), gpu_instructions_size: vs.len(), p_meta_data: null(), meta_data_size: 0 },
        ps: DeserializeShaderX { p_gpu_instructions: ps.as_ptr(), gpu_instructions_size: ps.len(), p_meta_data: null(), meta_data_size: 0 },
        gs: none,
        es: none,
        hs: none,
        ls: none,
        fs: none,
    };
    let prog = unsafe { native_from_deserialized(&desc) }.expect("deserialized VS/PS");
    assert_eq!(prog.ps_wave32, Some(true));
    let cache = CompileCache::default();
    let (vs_spv, ps_spv) = cache.get_or_compile(&prog, None, None).expect("compile with PS_W32_EN");
    hamlet_spv::validate_spirv(&vs_spv).expect("spirv-val VS");
    hamlet_spv::validate_spirv(&ps_spv).expect("spirv-val PS");
}

#[test]
fn compute_single_width_exec_overrides_conflicting_packet_flag() {
    let cs_b32 = assemble_bytes(vec![
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(10), src0: Operand::InlineInt(1) },
    ]);
    let cs_b64 = assemble_bytes(vec![
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB64, sdst: ScalarDst::Sgpr(10), src0: Operand::InlineInt(1) },
    ]);
    let cs_mixed = assemble_bytes(vec![
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB32, sdst: ScalarDst::Sgpr(10), src0: Operand::InlineInt(1) },
        Inst::Sop1 { op: ScalarAlu1Op::AndSaveExecB64, sdst: ScalarDst::Sgpr(12), src0: Operand::InlineInt(1) },
    ]);

    // `_b32` only with packet wave64 -> overrides to wave32
    let mut r = ComputeRegs::from_packet(&make_compute_packet([8, 8, 1], false)).unwrap();
    assert!(!r.wave32);
    assert_eq!(r.resolve_wave32_with_code(&cs_b32), Some((false, 1, 0)));
    assert!(r.wave32);
    assert_eq!(r.wave_size(), 32);

    // `_b64` only with packet wave32 -> overrides to wave64
    let mut r = ComputeRegs::from_packet(&make_compute_packet([8, 8, 1], true)).unwrap();
    assert!(r.wave32);
    assert_eq!(r.resolve_wave32_with_code(&cs_b64), Some((true, 0, 1)));
    assert!(!r.wave32);
    assert_eq!(r.wave_size(), 64);

    // Mixed `_b32` + `_b64` with packet wave32 -> keeps packet wave32 (no override)
    let mut r = ComputeRegs::from_packet(&make_compute_packet([32, 1, 1], true)).unwrap();
    assert_eq!(r.resolve_wave32_with_code(&cs_mixed), None);
    assert!(r.wave32);

    // NativeCompute::regs() applies the override transparently
    let nc = NativeCompute::new(cs_b32, make_compute_packet([8, 8, 1], false), Vec::new(), Vec::new());
    let regs = nc.regs().unwrap();
    assert!(regs.wave32);
    assert_eq!(regs.wave_size(), 32);

    // Real cached shader `311b9e5fc666d0b5` (when present in shared cache):
    // Its 15 occurrences of `0xbeff3f87` are IEEE-754 float literal `-0.49853155f` operands of
    // `v_fmaak_f32`, NOT `SOP1` `s_andn2_saveexec_b32` instructions. Decoded scanning must report
    // `(0, 0)` and preserve its packet wave size (Wave64) rather than mis-classifying a literal.
    let cached = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m6p3h\cache\v1\code\311b9e5fc666d0b5.bin");
    if let Ok(bytes) = std::fs::read(cached) {
        assert_eq!(compute_exec_width_counts(&bytes), (0, 0));
        let nc_real = NativeCompute::new(bytes.clone(), make_compute_packet([8, 8, 1], false), Vec::new(), Vec::new());
        let regs_real = nc_real.regs().unwrap();
        assert!(!regs_real.wave32);
        assert_eq!(regs_real.wave_size(), 64);
        let spv = crate::native_compile::compile_native_compute(&bytes, &regs_real, None).expect("compile 311b9e5fc666d0b5");
        hamlet_spv::validate_spirv(&spv).expect("spirv-val 311b9e5fc666d0b5");
    }
}

#[test]
fn vertex_only_deserialized_pso_compiles_with_empty_fragment() {
    let vs = assemble_bytes(vec![
        Inst::Exp { target: ExpTarget::Pos(0), en: 0xF, compr: false, done: true, vm: false, vsrc: [0, 0, 0, 0] },
    ]);
    let mut pkt = vec![0u8; 0x180];
    // DB_DEPTH_CONTROL at +0xB8: Z_ENABLE (bit 1) | Z_WRITE (bit 2) | DEPTH_BOUNDS_ENABLE (bit 3) | ZFUNC=GEQUAL (6<<4)
    let db_depth = (1u32 << 1) | (1 << 2) | (1 << 3) | (6 << 4);
    pkt[0xB8..0xBC].copy_from_slice(&db_depth.to_le_bytes());

    let none = DeserializeShaderX { p_gpu_instructions: null(), gpu_instructions_size: 0, p_meta_data: null(), meta_data_size: 0 };
    let desc = DeserializeGraphicsPsoX {
        p_root_signature: null_mut(),
        p_packet: pkt.as_ptr() as *mut _,
        packet_size: pkt.len(),
        p_meta_data: null_mut(),
        meta_data_size: 0,
        vs: DeserializeShaderX { p_gpu_instructions: vs.as_ptr(), gpu_instructions_size: vs.len(), p_meta_data: null(), meta_data_size: 0 },
        ps: none,
        gs: none,
        es: none,
        hs: none,
        ls: none,
        fs: none,
    };

    let prog: NativeProgram = unsafe { native_from_deserialized(&desc) }.expect("VS-only PSO must produce NativeProgram");
    assert!(!prog.mesh);
    assert!(!prog.has_ps);
    assert_eq!(prog.ps_hash, 0);
    assert_eq!(prog.ps_wave32, None);
    assert!(prog.state.depth_enable && prog.state.depth_write && prog.state.depth_bounds);

    let cache = CompileCache::default();
    let (vs_spv, ps_spv) = cache.get_or_compile(&prog, None, None).expect("compile VS-only PSO");
    assert!(!vs_spv.is_empty());
    assert!(ps_spv.is_empty());
    hamlet_spv::validate_spirv(&vs_spv).expect("spirv-val VS-only");
}
