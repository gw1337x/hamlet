//! m6 p3j: inline vertex fetch for fetch-calling native vertex shaders.

use crate::fetch::{InputElement, SigElement, fetch_call_offset, splice_fetch};
use hamlet_rdna::enc::encode_inst;
use hamlet_rdna::{ExpTarget, Inst, MtbufOp, Operand, ScalarAlu1Op, ScalarDst, VectorAlu1Op};

/// The shape of the three live fetch-calling VS: call, w = 1.0, three exports, end.
fn fetch_calling_vs() -> Vec<u8> {
    let prog = [
        Inst::Sop1 { op: ScalarAlu1Op::SwapPcB64, sdst: ScalarDst::Sgpr(4), src0: Operand::Sgpr(4) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 7, src0: Operand::InlineFloat(1.0f32.to_bits()) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: Operand::InlineInt(0) },
        Inst::WaitCnt(0x3F70),
        Inst::Exp { target: ExpTarget::Pos(0), en: 15, vsrc: [4, 5, 6, 7], compr: false, done: true, vm: false },
        Inst::Exp { target: ExpTarget::Param(0), en: 15, vsrc: [8, 9, 10, 11], compr: false, done: false, vm: false },
        Inst::Exp { target: ExpTarget::Param(1), en: 15, vsrc: [12, 13, 2, 7], compr: false, done: false, vm: false },
        Inst::EndPgm,
        Inst::CodeEnd,
    ];
    prog.iter().flat_map(encode_inst).flat_map(u32::to_le_bytes).collect()
}

fn el(semantic: &str, format: u32, slot: u32, offset: u32) -> InputElement {
    InputElement { semantic: semantic.into(), index: 0, format, slot, offset, per_instance: false, step_rate: 0 }
}

fn sig(semantic: &str, register: u32, mask: u8) -> SigElement {
    SigElement { semantic: semantic.into(), index: 0, system_value: 0, register, mask }
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn fetch_call_is_replaced_by_typed_loads_into_v4_plus_4r() {
    let vs = fetch_calling_vs();
    assert_eq!(fetch_call_offset(&vs), Some(0));
    let layout = [el("POSITION", 6, 0, 0), el("COLOR", 87, 0, 12), el("TEXCOORD", 34, 1, 0)];
    let sigs = [sig("POSITION", 0, 7), sig("COLOR", 1, 15), sig("TEXCOORD", 2, 3)];
    let out = splice_fetch(&vs, &layout, &sigs).unwrap();
    assert_eq!(fetch_call_offset(&out), None);
    let prog = hamlet_rdna::decode_program(&words(&out)).unwrap();
    let loads: Vec<(u8, u8, u16, u8)> = prog
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            Inst::Mtbuf { op: MtbufOp::LoadFormatXyzw, vdata, srsrc, offset, format, idxen: true, .. } => Some((vdata, srsrc, offset, format)),
            _ => None,
        })
        .collect();
    // Two slots -> descriptors at s[96:99] (slot 0) and s[100:103] (slot 1).
    assert_eq!(loads, vec![(4, 96, 0, 74), (8, 96, 12, 56), (12, 100, 0, 29)]);
    // B8G8R8A8: x and z swapped after the load.
    let movs = prog.instructions.iter().filter(|i| matches!(i.op, Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 8 | 10 | 253, .. })).count();
    assert_eq!(movs, 3);
    // The rest of the shader is unchanged and the result compiles and validates.
    let ps: Vec<u8> = [Inst::EndPgm, Inst::CodeEnd].iter().flat_map(encode_inst).flat_map(u32::to_le_bytes).collect();
    let (v, _) = crate::gpu::compile_native_pair(&out, &ps).expect("compile");
    hamlet_spv::validate_spirv(&v).expect("spirv-val");
}

#[test]
fn fetch_without_layout_or_match_is_refused() {
    let vs = fetch_calling_vs();
    assert!(splice_fetch(&vs, &[], &[sig("POSITION", 0, 7)]).is_err());
    // Unmatched signature entries read 0, a missing layout keeps the shader as it was.
    let out = splice_fetch(&vs, &[el("POSITION", 2, 0, 0)], &[sig("POSITION", 0, 15), sig("NORMAL", 1, 7)]).unwrap();
    let prog = hamlet_rdna::decode_program(&words(&out)).unwrap();
    let zeroed = prog.instructions.iter().filter(|i| matches!(i.op, Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 8..=11, src0: Operand::InlineInt(0) })).count();
    assert_eq!(zeroed, 4);
    assert_eq!(crate::fetch::resolve_vs(vs.clone(), &[], None), vs);
}

#[test]
fn input_signature_reads_isg1_registers() {
    // DXBC container with one ISG1 chunk: POSITION r0 .xyz, TEXCOORD1 r2 .xy.
    let mut chunk = Vec::new();
    let names_at = 8 + 2 * 32;
    chunk.extend_from_slice(&2u32.to_le_bytes());
    chunk.extend_from_slice(&8u32.to_le_bytes());
    for (name_off, idx, reg, mask) in [(names_at, 0u32, 0u32, 7u8), (names_at + 9, 1, 2, 3)] {
        for v in [0u32, name_off as u32, idx, 0, 3, reg] {
            chunk.extend_from_slice(&v.to_le_bytes());
        }
        chunk.extend_from_slice(&[mask, mask, 0, 0]);
        chunk.extend_from_slice(&0u32.to_le_bytes());
    }
    chunk.extend_from_slice(b"POSITION\0TEXCOORD\0");
    while chunk.len() % 4 != 0 {
        chunk.push(0);
    }
    let mut c = Vec::new();
    let total = 32 + 4 + 8 + chunk.len();
    c.extend_from_slice(b"DXBC");
    c.extend_from_slice(&[0u8; 16]);
    c.extend_from_slice(&1u32.to_le_bytes());
    c.extend_from_slice(&(total as u32).to_le_bytes());
    c.extend_from_slice(&1u32.to_le_bytes());
    c.extend_from_slice(&36u32.to_le_bytes());
    c.extend_from_slice(b"ISG1");
    c.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    c.extend_from_slice(&chunk);
    let s = crate::fetch::input_signature(&c);
    assert_eq!(s, vec![sig("POSITION", 0, 7), SigElement { semantic: "TEXCOORD".into(), index: 1, system_value: 0, register: 2, mask: 3 }]);
}

/// A UAV image's storage slot is also its sampled index (UAV reads go through the sampled
/// array), below the storage array size; plain textures take indices above it.
#[test]
fn uav_images_share_one_index_for_storage_and_sampling() {
    use hamlet_vk::textures::{FRONTEND_TEXTURE_INDEX_BASE, MAX_STORAGE_IMAGES};
    let rt = crate::D3D12XRuntime::new(false, None).unwrap();
    let g = &rt.gpu;
    let plain = g.texture_index(0x5000);
    assert_eq!(plain, crate::gpu::UAV_INDEX_END);
    let desc = hamlet_vk::RenderTargetDesc { key: 0x7000, width: 64, height: 64, dxgi_format: 10, srv_index: 0, is_depth: false, array_size: 1, slice: 0, mips: 1 };
    let slot = g.storage_index(desc);
    assert_eq!(slot, FRONTEND_TEXTURE_INDEX_BASE);
    assert!(slot < MAX_STORAGE_IMAGES);
    assert_eq!(g.uav_index(0x7000), slot, "same index again");
    assert_eq!(g.texture_index(0x7000), slot, "its SRV reads the same image");
    let pending = g.take_pending_storage();
    assert_eq!(pending.len(), 1);
    assert_eq!((pending[0].0.srv_index, pending[0].1), (slot, slot), "bound in both arrays");
    // Volumes too.
    let v = g.volume_storage_slot(0x9000);
    assert_eq!(v, slot + 1);
    assert_eq!(g.uav_index(0x9000), v);
    // Released UAV indices are reused.
    g.release_texture_index(0x9000, v);
    assert_eq!(g.uav_index(0xA000), v);
}
