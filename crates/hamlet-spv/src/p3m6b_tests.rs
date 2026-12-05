//! Milestone 6 phase 3M-6B: `HAMLET_PIXEL_PRINTF` probe emission. Modules compiled without
//! `CompileOptions::probe` must be byte-identical to the ones before the probe existed (so no
//! disk-cached SPIR-V changes); with it they validate under `spirv-val --target-env vulkan1.4`
//! and carry the probe-region offsets.

use crate::emit::probe::*;
use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ProbeSpec, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn fnv(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for b in w.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// `v_mov_b32 v0, 1.0; exp mrt0 v0 v0 v0 v0; s_endpgm`.
fn ps_words() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineFloat(1.0f32.to_bits()));
    a.inst(Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, vsrc: [0, 0, 0, 0], compr: false, done: true, vm: true });
    a.s_endpgm();
    a.finish()
}

/// `s_mov_b32 s9, 7; v_mov_b32 v1, 2.0; s_endpgm`.
fn cs_words() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(9), Operand::InlineInt(7));
    a.vop1(VectorAlu1Op::MovB32, 1, Operand::InlineFloat(2.0f32.to_bits()));
    a.s_endpgm();
    a.finish()
}

fn ps_opts(probe: Option<ProbeSpec>) -> CompileOptions {
    CompileOptions { abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 6 << 1, false)), use_page_table: true, probe, ..Default::default() }
}

fn cs_opts(probe: Option<ProbeSpec>) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 6 << 1, false)),
        use_page_table: true,
        local_size: [8, 8, 1],
        probe,
        ..Default::default()
    }
}

fn compile(name: &str, words: &[u32], opts: &CompileOptions) -> Vec<u32> {
    let c = compile_rdna_to_spirv(words, opts).unwrap_or_else(|e| panic!("compile {name}: {e}"));
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val {name}:\n{e}"));
    c.spirv
}

fn constants32(words: &[u32]) -> Vec<u32> {
    let (mut i, mut out) = (5, Vec::new());
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if (words[i] & 0xFFFF) as u16 == OP_CONSTANT && wc == 4 {
            out.push(words[i + 3]);
        }
        i += wc.max(1);
    }
    out
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    let (mut i, mut n) = (5, 0);
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        n += usize::from((words[i] & 0xFFFF) as u16 == opcode);
        i += wc.max(1);
    }
    n
}

/// FNV-1a of the probe-off modules, measured on the tree before the probe was added
/// (3M-6A `crates/`). A change here means un-probed shaders changed and every `.pack` entry
/// would be stale.
// m6 p3m7b: the pixel module (it has float work and the graphics ABI) is now `DenormFlushToZero 32`
// (capability and mode words only; compiler id and pack changed with that fix), was 0x2d263bdc197166b5.
const GOLDEN_PS_OFF: u64 = 0xe4641a881598cb57;
const GOLDEN_CS_OFF: u64 = 0x781b6e5db8f1d349;

#[test]
fn probe_off_modules_are_byte_identical_to_before_the_probe() {
    // With `HAMLET_SPV_FAST=0` + `HAMLET_SPARSE_VA=0`, probe-off modules remain byte-identical to
    // pre-probe legacy PT goldens.
    let (ps, cs) = {
        let _legacy_pt = crate::SparseVaGuard::set(false);
        crate::set_spv_opt_override(Some(false), Some(true));
        let ps = compile("ps off", &ps_words(), &ps_opts(None));
        let cs = compile("cs off", &cs_words(), &cs_opts(None));
        crate::set_spv_opt_override(None, None);
        (ps, cs)
    };
    assert_eq!(fnv(&ps), GOLDEN_PS_OFF, "pixel module changed with the probe off: {:#x}", fnv(&ps));
    assert_eq!(fnv(&cs), GOLDEN_CS_OFF, "compute module changed with the probe off: {:#x}", fnv(&cs));
    // And the default options carry no probe (and validate cleanly under default sparse VA + fast codegen).
    assert!(CompileOptions::default().probe.is_none());
    let _ = compile("ps off fast", &ps_words(), &ps_opts(None));
    let _ = compile("cs off fast", &cs_words(), &cs_opts(None));
}

#[test]
fn probe_on_pixel_module_validates_and_carries_probe_offsets() {
    let off = compile("ps off", &ps_words(), &ps_opts(None));
    let on = compile("ps on", &ps_words(), &ps_opts(Some(ProbeSpec { x: 1280, y: 720 })));
    assert_ne!(off, on);
    let c = constants32(&on);
    assert!(c.contains(&1280) && c.contains(&720), "watched pixel constants");
    for tag in [PROBE_TAG_ENTRY0, PROBE_TAG_ENTRY1, PROBE_TAG_EXIT] {
        assert!(c.contains(&tag), "tag {tag}");
    }
    assert!(c.contains(&PROBE_MAX_RECORDS));
    // Atomic claim of the record slot, once per record site (2 entry + 1 export (m6 p3m9) + 1 exit).
    assert_eq!(count_op(&on, OP_ATOMIC_I_ADD) - count_op(&off, OP_ATOMIC_I_ADD), 4);
    assert!(c.contains(&PROBE_TAG_EXPORT), "export record of `exp mrt0`");
}

#[test]
fn probe_on_compute_module_validates_and_matches_the_global_id() {
    let off = compile("cs off", &cs_words(), &cs_opts(None));
    let on = compile("cs on", &cs_words(), &cs_opts(Some(ProbeSpec { x: 80, y: 45 })));
    assert_ne!(off, on);
    let c = constants32(&on);
    assert!(c.contains(&80) && c.contains(&45) && c.contains(&8), "watched thread and local size");
    assert_eq!(count_op(&on, OP_ATOMIC_I_ADD) - count_op(&off, OP_ATOMIC_I_ADD), 3);
}

#[test]
fn probe_layout_fits_the_diagnostics_slot() {
    assert!(PROBE_COUNT >= 512, "past the existing reports");
    assert!(PROBE_END <= 4608);
    assert_eq!(PROBE_REC % 16, 0);
    assert_eq!(PROBE_REC_BYTES % 4, 0);
}

/// m6 p3m9: the pixel lattice (`@grid:PX,PY,OX,OY`) compiles to a modulo test per axis, keeps
/// the larger record cap and validates.
#[test]
fn probe_lattice_pixel_module_validates_and_carries_the_lattice() {
    let (x, y) = (probe_lattice_coord(512, 256).unwrap(), probe_lattice_coord(360, 180).unwrap());
    assert!(probe_is_lattice(x, y));
    assert_eq!(probe_lattice_axis(x), Some((512, 256)));
    assert_eq!(probe_lattice_axis(y), Some((360, 180)));
    assert_eq!(probe_lattice_axis(1280), None, "an exact coordinate");
    assert_eq!(probe_lattice_axis(PROBE_NAN), None, "the NaN mode");
    assert!(!probe_is_lattice(x, 720) && !probe_is_lattice(PROBE_NAN, PROBE_NAN));
    assert!(probe_lattice_coord(512, 512).is_none() && probe_lattice_coord(0, 0).is_none() && probe_lattice_coord(4095, 0).is_none());
    let exact = compile("ps exact", &ps_words(), &ps_opts(Some(ProbeSpec { x: 1280, y: 720 })));
    let on = compile("ps lattice", &ps_words(), &ps_opts(Some(ProbeSpec { x, y })));
    let c = constants32(&on);
    for k in [512, 256, 360, 180, PROBE_LATTICE_MAX_RECORDS] {
        assert!(c.contains(&k), "constant {k}");
    }
    assert_eq!(count_op(&on, OP_U_MOD) - count_op(&exact, OP_U_MOD), 2, "one modulo per axis");
    assert_eq!(count_op(&on, OP_ATOMIC_I_ADD), count_op(&exact, OP_ATOMIC_I_ADD), "same record sites");
    assert!(PROBE_LATTICE_END > PROBE_END);
    // A lattice spec on a compute stage keeps the exact-thread behaviour's validity.
    compile("cs lattice", &cs_words(), &cs_opts(Some(ProbeSpec { x, y })));
}

/// m6 p3m9: the trace flag adds one record per float VALU op (and the export / scalar-load
/// records exist without it); the module validates.
#[test]
fn probe_trace_records_float_valu_results() {
    let (x, y) = (probe_lattice_coord(512, 256).unwrap(), probe_lattice_coord(360, 180).unwrap());
    assert!(!probe_is_trace(x, y) && probe_is_trace(x | PROBE_TRACE, y));
    assert_eq!(probe_lattice_axis(x | PROBE_TRACE), Some((512, 256)), "the flag is outside the period bits");
    // `v_mul_f32 v1, v0, v0; v_add_f32 v0, v1, v0; exp mrt0; s_endpgm`: two float ops.
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineFloat(1.5f32.to_bits()));
    a.inst(Inst::Vop2 { op: VectorAlu2Op::MulF32, vdst: 1, src0: Operand::Vgpr(0), vsrc1: 0 });
    a.inst(Inst::Vop2 { op: VectorAlu2Op::AddF32, vdst: 0, src0: Operand::Vgpr(1), vsrc1: 0 });
    a.inst(Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, vsrc: [0, 0, 0, 0], compr: false, done: true, vm: true });
    a.s_endpgm();
    let words = a.finish();
    let grid = compile("ps grid", &words, &ps_opts(Some(ProbeSpec { x, y })));
    let trace = compile("ps trace", &words, &ps_opts(Some(ProbeSpec { x: x | PROBE_TRACE, y })));
    assert_eq!(count_op(&trace, OP_ATOMIC_I_ADD) - count_op(&grid, OP_ATOMIC_I_ADD), 2, "one record per float VALU op");
    assert!(constants32(&trace).contains(&PROBE_TAG_VALU));
}
