//! Milestone 4 lowering tests: synthetic Vertex / Pixel / extended Compute shaders assembled
//! from `gfx1030` machine code, compiled to SPIR-V 1.6 and validated with
//! `spirv-val --target-env vulkan1.4`, plus the real captured shader corpus.

use crate::emit::{RESOURCE_DESCRIPTOR_SET, ResourceBinding, ResourceKind, SAMPLER_BINDING};
use crate::spv_defs::*;
use crate::{CompiledShader, SpvError, compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

fn imm(i: i32) -> Operand {
    Operand::InlineInt(i)
}

fn f(x: f32) -> Operand {
    Operand::InlineFloat(x.to_bits())
}

fn sd(n: u8) -> ScalarDst {
    ScalarDst::Sgpr(n)
}

fn assemble(insts: Vec<Inst>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    for i in insts {
        a.inst(i);
    }
    a.s_endpgm();
    a.finish()
}

fn abi(stage: ShaderStage) -> ShaderAbi {
    // 16 user SGPRs, wave64.
    ShaderAbi::from_pgm_rsrc(stage, 0, 16 << 1, false)
}

fn opts(stage: ShaderStage) -> CompileOptions {
    CompileOptions {
        abi: Some(abi(stage)),
        use_page_table: true,
        ..Default::default()
    }
}

fn compile_and_validate(name: &str, words: &[u32], opts: &CompileOptions) -> CompiledShader {
    let compiled = compile_rdna_to_spirv(words, opts)
        .unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
    validate_spirv(&compiled.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
    compiled
}

/// `(opcode, operands)` of every instruction in a SPIR-V module.
fn spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        out.push(((words[i] & 0xFFFF) as u16, &words[i + 1..i + len]));
        i += len;
    }
    out
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    spv_insts(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

fn execution_model(words: &[u32]) -> u32 {
    spv_insts(words)
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, ops)| ops[0])
        .expect("module has an entry point")
}

fn has_execution_mode(words: &[u32], mode: u32) -> bool {
    spv_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops[1] == mode)
}

/// Number of `OpDecorate <id> <decoration> [value]` instructions.
fn count_decoration(words: &[u32], decoration: u32, value: Option<u32>) -> usize {
    spv_insts(words)
        .iter()
        .filter(|(op, ops)| {
            *op == OP_DECORATE
                && ops[1] == decoration
                && value.is_none_or(|v| ops.get(2) == Some(&v))
        })
        .count()
}

fn has_capability(words: &[u32], cap: u32) -> bool {
    spv_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == cap)
}

fn smem(op: SmemOp, sdst: u8, sbase: u8, offset: i32) -> Inst {
    Inst::Smem {
        op,
        sdst: sd(sdst),
        sbase,
        soffset: None,
        offset,
        glc: false,
        dlc: false,
    }
}

fn vop2(op: VectorAlu2Op, vdst: u8, src0: Operand, vsrc1: u8) -> Inst {
    Inst::Vop2 {
        op,
        vdst,
        src0,
        vsrc1,
    }
}

fn vop3(op: VectorAlu3Op, vdst: u8, src0: Operand, src1: Operand, src2: Operand) -> Inst {
    Inst::Vop3 {
        op,
        vdst,
        src0,
        src1,
        src2,
        clamp: false,
        abs_mask: 0,
        neg_mask: 0,
    }
}

fn mubuf(
    op: MubufOp,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
) -> Inst {
    Inst::Mubuf {
        op,
        vdata,
        vaddr,
        srsrc,
        soffset: Some(imm(0)),
        offset,
        offen,
        idxen,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    }
}

fn mtbuf(op: MtbufOp, vdata: u8, vaddr: u8, srsrc: u8, offset: u16, format: u8) -> Inst {
    Inst::Mtbuf {
        op,
        vdata,
        vaddr,
        srsrc,
        soffset: Some(imm(0)),
        offset,
        format,
        offen: false,
        idxen: true,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    }
}

fn exp(target: ExpTarget, en: u8, vsrc: [u8; 4], compr: bool, done: bool, vm: bool) -> Inst {
    Inst::Exp {
        target,
        en,
        vsrc,
        compr,
        done,
        vm,
    }
}

fn vintrp(op: InterpOp, vdst: u8, vsrc: u8, attr: u8, attrchan: u8) -> Inst {
    Inst::Vintrp {
        op,
        vdst,
        vsrc,
        attr,
        attrchan,
    }
}

#[allow(clippy::too_many_arguments)]
fn mimg(
    op: MimgOp,
    dim: MimgDim,
    vdata: u8,
    vaddr0: u8,
    srsrc: u8,
    ssamp: u8,
    dmask: u8,
    unrm: bool,
) -> Inst {
    let mut vaddr = [0u8; 13];
    vaddr[0] = vaddr0;
    Inst::Mimg(MimgInst {
        op,
        vdata,
        vaddr,
        nsa_dwords: 0,
        srsrc,
        ssamp,
        dmask,
        dim,
        unrm,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    })
}

fn dpp16(
    op: DppOp,
    vdst: u8,
    vsrc0: u8,
    vsrc1: Option<u8>,
    dpp_ctrl: u16,
    bound_ctrl: bool,
) -> Inst {
    Inst::Dpp(DppInst {
        op,
        vdst,
        vsrc0,
        vsrc1,
        ctrl: DppCtrl::Dpp16 {
            dpp_ctrl,
            fi: false,
            bound_ctrl,
            bank_mask: 0xF,
            row_mask: 0xF,
        },
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
    })
}

fn vcmp(
    pred: VcmpPred,
    ty: VcmpType,
    cmpx: bool,
    dst: ScalarDst,
    src0: Operand,
    src1: Operand,
) -> Inst {
    Inst::Vcmp {
        op: VcmpOp { pred, ty, cmpx },
        dst: if cmpx { ScalarDst::ExecLo } else { dst },
        src0,
        src1,
        abs_mask: 0,
        neg_mask: 0,
    }
}

fn fma_mix(op: Vop3pOp, vdst: u8, src0: Operand, src1: Operand) -> Inst {
    // a * b + (-0.0 as f16): the packing idiom of compressed colour exports.
    Inst::Vop3p {
        op,
        vdst,
        src0,
        src1,
        src2: imm(0),
        clamp: false,
        op_sel: 0,
        op_sel_hi: 0b100,
        neg_lo: 0b100,
        neg_hi: 0,
    }
}

/// Vertex shader in the shape of the title's: descriptor tables from user SGPRs, typed and
/// raw vertex fetches indexed by the vertex id, a constant-buffer transform, position and
/// parameter exports.
fn vertex_shader() -> Vec<u32> {
    use VectorAlu2Op as V2;
    assemble(vec![
        Inst::Sop1 {
            op: ScalarAlu1Op::MovB64,
            sdst: sd(12),
            src0: s(0),
        },
        smem(SmemOp::LoadDwordx4, 8, 12, 0),
        smem(SmemOp::LoadDwordx4, 16, 12, 16),
        // v0 = vertex id + base vertex (s2)
        vop2(V2::AddNcU32, 0, s(2), 0),
        mtbuf(MtbufOp::LoadFormatXyzw, 4, 0, 8, 0, 56), // 8_8_8_8_UNORM colour
        mubuf(MubufOp::LoadDwordx3, 1, 0, 8, 4, false, true), // raw f32 position
        mtbuf(MtbufOp::LoadFormatXy, 8, 0, 8, 16, 29),  // 16_16_FLOAT texcoord
        mtbuf(MtbufOp::LoadFormatXyz, 12, 0, 8, 20, 45), // 10_10_10_2_SNORM normal
        mtbuf(MtbufOp::LoadFormatX, 15, 0, 8, 24, 5),   // 8_UINT
        mtbuf(MtbufOp::LoadFormatXyz, 20, 0, 8, 28, 43), // 11_11_10_FLOAT
        smem(SmemOp::BufferLoadDwordx4, 20, 16, 0),
        vop2(V2::MulF32, 10, s(20), 1),
        vop2(V2::FmacF32, 10, s(21), 2),
        vop3(VectorAlu3Op::FmaF32, 10, s(22), v(3), v(10)),
        vop2(V2::AddF32, 10, s(23), 10),
        Inst::Vop1 {
            op: VectorAlu1Op::MovB32,
            vdst: 11,
            src0: f(1.0),
        },
        exp(ExpTarget::Pos(0), 0xF, [10, 2, 3, 11], false, true, false),
        exp(ExpTarget::Param(0), 0xF, [4, 5, 6, 7], false, false, false),
        exp(
            ExpTarget::Param(1),
            0x3,
            [8, 9, 128, 128],
            false,
            false,
            false,
        ),
        exp(
            ExpTarget::Param(3),
            0x7,
            [12, 13, 14, 128],
            false,
            false,
            false,
        ),
    ])
}

#[test]
fn vertex_shader_compiles_to_a_valid_vertex_module() {
    let c = compile_and_validate("vertex", &vertex_shader(), &opts(ShaderStage::Vertex));
    let w = &c.spirv;
    assert_eq!(execution_model(w), EXEC_MODEL_VERTEX);
    assert_eq!(count_decoration(w, DEC_BUILTIN, Some(BUILTIN_POSITION)), 1);
    assert_eq!(
        count_decoration(w, DEC_BUILTIN, Some(BUILTIN_VERTEX_INDEX)),
        1
    );
    // param0, param1, param3 -> Output Location 0, 1, 3
    for loc in [0, 1, 3] {
        assert_eq!(
            count_decoration(w, DEC_LOCATION, Some(loc)),
            1,
            "location {loc}"
        );
    }
    assert_eq!(count_decoration(w, DEC_LOCATION, None), 3);
    // One lane per invocation: no subgroup operations, no compute built-ins.
    assert!(!has_capability(w, CAP_GROUP_NON_UNIFORM));
    assert_eq!(count_op(w, OP_GROUP_NON_UNIFORM_BALLOT), 0);
    assert_eq!(
        count_decoration(w, DEC_BUILTIN, Some(BUILTIN_WORKGROUP_ID)),
        0
    );
    assert!(!has_execution_mode(w, EXEC_MODE_LOCAL_SIZE));
    // Vertex data comes through guest memory, not descriptors.
    assert!(c.resources.is_empty());
}

/// Pixel shader in the shape of the title's: WQM prologue, attribute interpolation, a
/// texture sample, literal-carrying FMAs, an alpha-test kill, f16 packing and a compressed
/// MRT export with the valid mask.
fn pixel_shader() -> Vec<u32> {
    use VectorAlu2Op as V2;
    let mut a = RdnaAssembler::new();
    let emit = |a: &mut RdnaAssembler, insts: Vec<Inst>| {
        for i in insts {
            a.inst(i);
        }
    };
    emit(
        &mut a,
        vec![
            Inst::Sop1 {
                op: ScalarAlu1Op::MovB64,
                sdst: sd(14),
                src0: Operand::ExecLo,
            },
            Inst::Sop1 {
                op: ScalarAlu1Op::WqmB64,
                sdst: ScalarDst::ExecLo,
                src0: Operand::ExecLo,
            },
            Inst::Sop1 {
                op: ScalarAlu1Op::MovB32,
                sdst: sd(9),
                src0: imm(0),
            },
            smem(SmemOp::LoadDwordx8, 32, 8, 0),
            smem(SmemOp::LoadDwordx4, 24, 8, 32),
            smem(SmemOp::LoadDwordx4, 16, 8, 96),
            smem(SmemOp::BufferLoadDwordx4, 20, 16, 0),
            vintrp(InterpOp::P1F32, 2, 0, 0, 0),
            vintrp(InterpOp::P2F32, 2, 1, 0, 0),
            vintrp(InterpOp::P1F32, 3, 0, 0, 1),
            vintrp(InterpOp::P2F32, 3, 1, 0, 1),
            vintrp(InterpOp::MovF32, 4, 2, 1, 0),
            mimg(MimgOp::Sample, MimgDim::D2, 5, 2, 32, 24, 0xF, false),
            Inst::Vop2K {
                op: Vop2KOp::FmamkF32,
                vdst: 5,
                src0: v(5),
                vsrc1: 4,
                k: 0.25f32.to_bits(),
            },
            Inst::Vop2K {
                op: Vop2KOp::FmaakF32,
                vdst: 6,
                src0: f(-2.0),
                vsrc1: 6,
                k: 3.0f32.to_bits(),
            },
            // Alpha test: kill where !(alpha >= threshold).
            vcmp(
                VcmpPred::Nge,
                VcmpType::F32,
                false,
                ScalarDst::VccLo,
                v(8),
                s(20),
            ),
            Inst::Sop2 {
                op: ScalarAlu2Op::Andn2B64,
                sdst: ScalarDst::ExecLo,
                src0: Operand::ExecLo,
                src1: Operand::VccLo,
            },
            Inst::SopcExt {
                op: ScalarCmpExtOp::Bitcmp1B32,
                src0: s(10),
                src1: imm(3),
            },
        ],
    );
    a.s_branch(BranchCond::Scc0, "no_tint");
    emit(
        &mut a,
        vec![
            Inst::Vop3Omod {
                omod: 1,
                inst: Box::new(Inst::Vop3Vop2 {
                    op: V2::MulF32,
                    vdst: 7,
                    src0: v(7),
                    src1: s(21),
                    src2: imm(0),
                    clamp: true,
                    abs_mask: 0,
                    neg_mask: 0,
                }),
            },
            vcmp(
                VcmpPred::Neq,
                VcmpType::F32,
                true,
                ScalarDst::ExecLo,
                f(1.0),
                v(7),
            ),
        ],
    );
    a.label("no_tint");
    emit(
        &mut a,
        vec![
            vop3(VectorAlu3Op::Min3F32, 5, v(5), v(6), v(7)),
            vop3(VectorAlu3Op::Max3F32, 6, v(5), v(6), v(7)),
            fma_mix(Vop3pOp::FmaMixloF16, 9, v(5), v(8)),
            fma_mix(Vop3pOp::FmaMixhiF16, 9, v(6), v(8)),
            vop2(V2::CvtPkrtzF16F32, 10, v(7), 8),
            Inst::Sop1 {
                op: ScalarAlu1Op::MovB32,
                sdst: sd(22),
                src0: Operand::Scc,
            },
            exp(ExpTarget::Mrt(0), 0xF, [9, 10, 128, 128], true, true, true),
        ],
    );
    a.s_endpgm();
    a.finish()
}

#[test]
fn pixel_shader_compiles_to_a_valid_fragment_module() {
    let c = compile_and_validate("pixel", &pixel_shader(), &opts(ShaderStage::Pixel));
    let w = &c.spirv;
    assert_eq!(execution_model(w), EXEC_MODEL_FRAGMENT);
    assert!(has_execution_mode(w, EXEC_MODE_ORIGIN_UPPER_LEFT));
    assert!(!has_execution_mode(w, EXEC_MODE_DEPTH_REPLACING));
    // attr0 (interpolated), attr1 (flat: only v_interp_mov) and mrt0 share location numbers
    // across the Input / Output storage classes.
    assert_eq!(count_decoration(w, DEC_LOCATION, Some(0)), 2);
    assert_eq!(count_decoration(w, DEC_LOCATION, Some(1)), 1);
    assert_eq!(count_decoration(w, DEC_FLAT, None), 1);
    // image_sample in a fragment shader keeps implicit derivatives.
    assert_eq!(count_op(w, OP_IMAGE_SAMPLE_IMPLICIT_LOD), 1);
    assert_eq!(count_op(w, OP_SAMPLED_IMAGE), 1);
    // The valid-mask export discards killed fragments.
    assert_eq!(count_op(w, OP_TERMINATE_INVOCATION), 1);
    assert_eq!(count_op(w, OP_GROUP_NON_UNIFORM_BALLOT), 0);
    assert_eq!(count_op(w, OP_GROUP_NON_UNIFORM_SHUFFLE), 0);
    assert_eq!(
        c.resources,
        vec![
            ResourceBinding {
                set: RESOURCE_DESCRIPTOR_SET,
                binding: MimgDim::D2.to_bits(),
                kind: ResourceKind::SampledImage,
                dim: Some(MimgDim::D2),
            },
            ResourceBinding {
                set: RESOURCE_DESCRIPTOR_SET,
                binding: SAMPLER_BINDING,
                kind: ResourceKind::Sampler,
                dim: None,
            },
        ]
    );
    assert!(c.block_count > 1);
}

#[test]
fn pixel_system_values_depth_export_and_quad_derivatives() {
    use VectorAlu2Op as V2;
    let words = assemble(vec![
        // v0 = frag x, v1 = frag y, v2 = front face (per SPI_PS_INPUT_ENA below)
        vop2(V2::MulF32, 3, v(0), 1),
        // ddx-style quad permutes: neighbour minus self, and a plain permuted move.
        dpp16(DppOp::Vop2(V2::SubrevF32), 4, 3, Some(3), 0x55, true),
        dpp16(DppOp::Vop1(VectorAlu1Op::MovB32), 5, 3, None, 0xAA, true),
        Inst::Vopc {
            cmp: CmpOp::Ne,
            is_float: false,
            signed: false,
            dst: ScalarDst::VccLo,
            src0: imm(0),
            src1: v(2),
        },
        Inst::Vop2 {
            op: V2::CndmaskB32,
            vdst: 6,
            src0: v(4),
            vsrc1: 5,
        },
        exp(ExpTarget::MrtZ, 0x1, [6, 128, 128, 128], false, false, true),
        exp(ExpTarget::Mrt(2), 0x5, [4, 128, 5, 128], false, true, true),
    ]);
    // POS_X_FLOAT | POS_Y_FLOAT | FRONT_FACE
    let ena = (1 << 8) | (1 << 9) | (1 << 12);
    let o = CompileOptions {
        abi: Some(abi(ShaderStage::Pixel).with_ps_input_ena(ena)),
        ..Default::default()
    };
    let c = compile_and_validate("pixel system values", &words, &o);
    let w = &c.spirv;
    assert!(has_execution_mode(w, EXEC_MODE_DEPTH_REPLACING));
    assert_eq!(
        count_decoration(w, DEC_BUILTIN, Some(BUILTIN_FRAG_COORD)),
        1
    );
    assert_eq!(
        count_decoration(w, DEC_BUILTIN, Some(BUILTIN_FRONT_FACING)),
        1
    );
    assert_eq!(
        count_decoration(w, DEC_BUILTIN, Some(BUILTIN_FRAG_DEPTH)),
        1
    );
    assert_eq!(count_decoration(w, DEC_LOCATION, Some(2)), 1);
    // Quad permutes are real quad operations (m6 p3b, prep K R6), bit-exact for any payload;
    // the former fine-derivative emulation is gone.
    assert!(has_capability(w, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(count_op(w, OP_GROUP_NON_UNIFORM_QUAD_SWAP) + count_op(w, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST) >= 2);
    assert_eq!(count_op(w, OP_DPDX_FINE), 0);
    assert_eq!(count_op(w, OP_DPDY_FINE), 0);
}

/// Compute shader exercising the non-graphics Milestone 4 forms: buffer descriptors, SDWA,
/// DPP, 64-bit vector shifts, class / cmpx compares, bit tests and descriptor-indexed images.
fn extended_compute_shader() -> Vec<u32> {
    use VectorAlu2Op as V2;
    let sdwa_src = |operand, sel| SdwaSrc {
        operand,
        sel,
        sext: false,
        neg: false,
        abs: false,
    };
    assemble(vec![
        // s[0:3] = buffer descriptor (M1 ABI seeds s0..s7)
        smem(SmemOp::BufferLoadDwordx2, 8, 0, 16),
        smem(SmemOp::LoadDwordx8, 32, 4, 0),
        smem(SmemOp::LoadDwordx4, 24, 4, 32),
        mubuf(MubufOp::LoadDwordx4, 4, 0, 0, 8, true, false),
        mubuf(MubufOp::LoadUbyte, 8, 0, 0, 3, true, false),
        mubuf(MubufOp::LoadSshort, 9, 0, 0, 2, true, false),
        mubuf(MubufOp::LoadFormatX, 18, 0, 0, 0, false, false),
        mubuf(MubufOp::StoreDwordx2, 4, 0, 0, 64, true, false),
        mubuf(MubufOp::StoreByte, 8, 0, 0, 80, true, false),
        Inst::Sdwa(SdwaInst {
            op: SdwaOp::Vop1(VectorAlu1Op::CvtF32U32),
            vdst: 9,
            sdst: ScalarDst::Null,
            src0: sdwa_src(v(4), SdwaSel::Word1),
            src1: None,
            dst_sel: SdwaSel::Dword,
            dst_unused: SdwaDstUnused::Pad,
            clamp: false,
            omod: 0,
        }),
        Inst::Sdwa(SdwaInst {
            op: SdwaOp::Vop2(V2::AndB32),
            vdst: 10,
            sdst: ScalarDst::Null,
            src0: sdwa_src(imm(63), SdwaSel::Dword),
            src1: Some(sdwa_src(v(4), SdwaSel::Word0)),
            dst_sel: SdwaSel::Dword,
            dst_unused: SdwaDstUnused::Pad,
            clamp: false,
            omod: 0,
        }),
        Inst::Sdwa(SdwaInst {
            op: SdwaOp::Vop2(V2::AddNcU32),
            vdst: 10,
            sdst: ScalarDst::Null,
            src0: SdwaSrc {
                sext: true,
                ..sdwa_src(v(5), SdwaSel::Byte2)
            },
            src1: Some(sdwa_src(v(4), SdwaSel::Byte1)),
            dst_sel: SdwaSel::Word1,
            dst_unused: SdwaDstUnused::Preserve,
            clamp: false,
            omod: 0,
        }),
        // Horizontal pair sum, row-half swap and a bounded shift from the previous lane.
        dpp16(DppOp::Vop2(V2::AddF32), 11, 9, Some(9), 0xB1, true),
        dpp16(DppOp::Vop2(V2::AddF32), 11, 11, Some(11), 0x128, true),
        dpp16(
            DppOp::Vop1(VectorAlu1Op::MovB32),
            12,
            11,
            None,
            0x111,
            false,
        ),
        Inst::Dpp(DppInst {
            op: DppOp::Vop2(V2::MaxF32),
            vdst: 12,
            vsrc0: 11,
            vsrc1: Some(12),
            ctrl: DppCtrl::Dpp16 {
                dpp_ctrl: 0x101,
                fi: true,
                bound_ctrl: false,
                bank_mask: 0x5,
                row_mask: 0x3,
            },
            src0_neg: true,
            src0_abs: false,
            src1_neg: false,
            src1_abs: true,
        }),
        vop3(VectorAlu3Op::Min3F32, 13, v(9), v(11), v(12)),
        vop3(VectorAlu3Op::Max3F32, 14, v(9), v(11), v(12)),
        vop3(VectorAlu3Op::Med3I32, 15, v(4), v(5), v(6)),
        vop3(VectorAlu3Op::Max3U32, 15, v(15), v(5), imm(7)),
        vop3(VectorAlu3Op::MadF32, 13, v(13), v(14), f(0.5)),
        vop3(VectorAlu3Op::LshrrevB64, 16, imm(4), v(4), s(0)),
        vop3(VectorAlu3Op::LshlrevB64, 16, s(4), v(16), s(0)),
        vop3(VectorAlu3Op::AshrrevI64, 16, imm(0), imm(-1), s(0)),
        Inst::Vop2 {
            op: V2::XnorB32,
            vdst: 15,
            src0: v(15),
            vsrc1: 4,
        },
        Inst::Vop2 {
            op: V2::MacF32,
            vdst: 13,
            src0: v(9),
            vsrc1: 11,
        },
        Inst::Vop1 {
            op: VectorAlu1Op::SwapB32,
            vdst: 13,
            src0: v(14),
        },
        Inst::Vop1 {
            op: VectorAlu1Op::CvtFlrI32F32,
            vdst: 19,
            src0: v(13),
        },
        // Bit-0 test of a per-lane word through the f16 class compare idiom.
        vcmp(
            VcmpPred::Class,
            VcmpType::F16,
            false,
            ScalarDst::VccLo,
            Operand::Literal(0x7C01),
            v(10),
        ),
        vcmp(VcmpPred::Class, VcmpType::F32, false, sd(40), v(13), imm(3)),
        vcmp(VcmpPred::O, VcmpType::F32, false, sd(42), v(13), v(14)),
        vcmp(
            VcmpPred::Eq,
            VcmpType::I32,
            true,
            ScalarDst::ExecLo,
            v(10),
            v(4),
        ),
        Inst::Sop2 {
            op: ScalarAlu2Op::BfmB64,
            sdst: sd(44),
            src0: imm(2),
            src1: imm(54),
        },
        Inst::Sop2 {
            op: ScalarAlu2Op::PackLlB32B16,
            sdst: sd(46),
            src0: s(8),
            src1: s(9),
        },
        Inst::Sop2 {
            op: ScalarAlu2Op::Lshl3AddU32,
            sdst: sd(47),
            src0: s(8),
            src1: s(9),
        },
        Inst::Sop2 {
            op: ScalarAlu2Op::XnorB32,
            sdst: sd(47),
            src0: s(47),
            src1: s(46),
        },
        Inst::SopcExt {
            op: ScalarCmpExtOp::Bitcmp0B32,
            src0: s(46),
            src1: imm(2),
        },
        Inst::SopcExt {
            op: ScalarCmpExtOp::Bitcmp1B64,
            src0: s(44),
            src1: imm(55),
        },
        Inst::SopcExt {
            op: ScalarCmpExtOp::CmpLgU64,
            src0: s(44),
            src1: s(46),
        },
        Inst::Sopk {
            op: ScalarKOp::CmpkLtI32,
            sdst: sd(47),
            simm16: -3,
        },
        Inst::Sop1 {
            op: ScalarAlu1Op::MovB32,
            sdst: sd(48),
            src0: Operand::Scc,
        },
        Inst::Sop1 {
            op: ScalarAlu1Op::WqmB64,
            sdst: sd(50),
            src0: Operand::ExecLo,
        },
        Inst::Sop1 {
            op: ScalarAlu1Op::AndN1WrExecB64,
            sdst: sd(52),
            src0: s(50),
        },
        Inst::Sop1 {
            op: ScalarAlu1Op::OrN2SaveExecB64,
            sdst: sd(52),
            src0: s(50),
        },
        // Images: fetch, base-level sample, explicit LOD, gather, array store.
        mimg(MimgOp::Load, MimgDim::D2, 20, 0, 32, 0, 0x7, true),
        mimg(MimgOp::SampleLz, MimgDim::D2, 20, 9, 32, 24, 0xF, false),
        mimg(
            MimgOp::SampleL,
            MimgDim::D2Array,
            20,
            11,
            32,
            24,
            0x3,
            false,
        ),
        mimg(MimgOp::Gather4Lz, MimgDim::D2, 20, 9, 32, 24, 0x1, false),
        mimg(MimgOp::SampleCLz, MimgDim::D2, 24, 11, 32, 24, 0x1, false),
        mimg(MimgOp::SampleD, MimgDim::D3, 24, 9, 32, 24, 0xF, false),
        mimg(MimgOp::Store, MimgDim::D2Array, 20, 4, 32, 0, 0xF, true),
        mimg(MimgOp::Store, MimgDim::Cube, 20, 4, 32, 0, 0x3, true),
    ])
}

#[test]
fn extended_compute_shader_validates() {
    let c = compile_and_validate(
        "extended compute",
        &extended_compute_shader(),
        &CompileOptions {
            use_page_table: true,
            ..Default::default()
        },
    );
    let w = &c.spirv;
    assert_eq!(execution_model(w), EXEC_MODEL_GL_COMPUTE);
    // Compute keeps the wave-per-subgroup model: DPP is a subgroup shuffle.
    assert!(has_capability(w, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert_eq!(count_op(w, OP_GROUP_NON_UNIFORM_SHUFFLE), 4);
    // Without implicit derivatives every sample is an explicit-LOD one.
    assert_eq!(count_op(w, OP_IMAGE_SAMPLE_IMPLICIT_LOD), 0);
    assert_eq!(count_op(w, OP_IMAGE_SAMPLE_EXPLICIT_LOD), 3);
    assert_eq!(count_op(w, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD), 1);
    assert_eq!(count_op(w, OP_IMAGE_GATHER), 1);
    assert_eq!(count_op(w, OP_IMAGE_FETCH), 1);
    assert_eq!(count_op(w, OP_IMAGE_WRITE), 2);
    let kinds: Vec<(ResourceKind, Option<MimgDim>, u32)> = c
        .resources
        .iter()
        .map(|r| (r.kind, r.dim, r.binding))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (ResourceKind::SampledImage, Some(MimgDim::D2), 1),
            (ResourceKind::SampledImage, Some(MimgDim::D3), 2),
            (ResourceKind::SampledImage, Some(MimgDim::D2Array), 5),
            // Cube storage ops route to the 2D-array binding (layer = slice * 6 + face).
            (ResourceKind::StorageImage, Some(MimgDim::D2Array), 13),
            (ResourceKind::Sampler, None, SAMPLER_BINDING),
        ]
    );
    assert!(c.resources.iter().all(|r| r.set == RESOURCE_DESCRIPTOR_SET));
    // Image types are unique: 2D, 3D, 2D-array sampled + one shared 2D-array storage type.
    assert_eq!(count_op(w, OP_TYPE_IMAGE), 4);

    // The same program in wave32 form (single-SGPR lane masks) also validates.
    let wave32 = ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 8 << 1, true);
    compile_and_validate(
        "extended compute wave32",
        &extended_compute_shader(),
        &CompileOptions {
            abi: Some(wave32),
            local_size: [32, 1, 1],
            ..Default::default()
        },
    );
}

#[test]
fn unmodelled_forms_fail_gracefully() {
    let unimplemented =
        |name: &str, insts: Vec<Inst>, o: &CompileOptions| match compile_rdna_to_spirv(
            &assemble(insts),
            o,
        ) {
            Err(SpvError::UnimplementedInstruction { .. }) => {}
            other => panic!("`{name}` should be UnimplementedInstruction, got {other:?}"),
        };
    let compute = CompileOptions::default();
    unimplemented(
        "v_pk_add_i16 with a float negate on an integer op",
        vec![Inst::Vop3p {
            op: Vop3pOp::PkAddI16,
            vdst: 1,
            src0: v(0),
            src1: v(0),
            src2: imm(0),
            clamp: false,
            op_sel: 0,
            op_sel_hi: 0b11,
            neg_lo: 1,
            neg_hi: 0,
        }],
        &compute,
    );
    unimplemented(
        "s_getpc_b64 without a code VA",
        vec![Inst::Sop1 {
            op: ScalarAlu1Op::GetPcB64,
            sdst: sd(4),
            src0: imm(0),
        }],
        &compute,
    );
    unimplemented(
        "v_cmp_lt_f64",
        vec![vcmp(
            VcmpPred::Lt,
            VcmpType::F64,
            false,
            ScalarDst::VccLo,
            v(0),
            v(2),
        )],
        &compute,
    );
    unimplemented(
        "image_sample_o (dynamic texel offset)",
        vec![mimg(MimgOp::SampleO, MimgDim::D2, 4, 0, 8, 16, 0xF, false)],
        &compute,
    );
    unimplemented(
        "tbuffer_store_format_x",
        vec![mtbuf(MtbufOp::StoreFormatX, 1, 0, 0, 0, 22)],
        &compute,
    );
    unimplemented(
        "wave-level DPP shift",
        vec![dpp16(
            DppOp::Vop1(VectorAlu1Op::MovB32),
            1,
            0,
            None,
            0x130,
            true,
        )],
        &compute,
    );
    // Stage mismatches: exports of the other stage, cross-lane ops without lanes.
    unimplemented(
        "exp param0 in a pixel shader",
        vec![exp(
            ExpTarget::Param(0),
            0xF,
            [0, 1, 2, 3],
            false,
            false,
            false,
        )],
        &opts(ShaderStage::Pixel),
    );
    unimplemented(
        "exp mrt0 in a vertex shader",
        vec![exp(ExpTarget::Mrt(0), 0xF, [0, 1, 2, 3], false, true, true)],
        &opts(ShaderStage::Vertex),
    );
    unimplemented(
        "v_interp_p1_f32 in a vertex shader",
        vec![vintrp(InterpOp::P1F32, 1, 0, 0, 0)],
        &opts(ShaderStage::Vertex),
    );
    unimplemented(
        "DPP in a vertex shader",
        vec![dpp16(
            DppOp::Vop1(VectorAlu1Op::MovB32),
            1,
            0,
            None,
            0xB1,
            true,
        )],
        &opts(ShaderStage::Vertex),
    );
    unimplemented(
        "row DPP in a pixel shader",
        vec![dpp16(
            DppOp::Vop1(VectorAlu1Op::MovB32),
            1,
            0,
            None,
            0x111,
            true,
        )],
        &opts(ShaderStage::Pixel),
    );
    unimplemented(
        "s_barrier in a pixel shader",
        vec![Inst::Barrier],
        &opts(ShaderStage::Pixel),
    );
}

// ----------------------------------------------------------------------------------------
// Immediate samplers and the sampler-index range check
// ----------------------------------------------------------------------------------------

/// The immediate sampler of the title's intro draw 3 pixel shader (`s24..s27`).
const DRAW3_SAMPLER: [u32; 4] = [0x0001_0400, 0x08C0_0000, 0x18F0_0000, 0];

/// How one `OpAccessChain` into the sampler array (set 1, binding 16) picks its slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SamplerIndex {
    /// A constant slot.
    Constant(u32),
    /// `index < SAMPLER_ARRAY_SLOTS ? index : INLINE_SAMPLER_SLOT`.
    RangeChecked,
    /// A run-time value with no range check.
    Unchecked,
}

fn sampler_indices(words: &[u32]) -> Vec<SamplerIndex> {
    let insts = spv_insts(words);
    let decorated = |decoration: u32, value: u32| -> Vec<u32> {
        insts
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops[1] == decoration && ops[2] == value)
            .map(|(_, ops)| ops[0])
            .collect()
    };
    let in_set = decorated(DEC_DESCRIPTOR_SET, RESOURCE_DESCRIPTOR_SET);
    let Some(var) = decorated(DEC_BINDING, SAMPLER_BINDING)
        .into_iter()
        .find(|v| in_set.contains(v))
    else {
        return Vec::new();
    };
    let constant = |id: u32| {
        insts
            .iter()
            .find(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3 && ops[1] == id)
            .map(|(_, ops)| ops[2])
    };
    let result = |opcode: u16, id: u32| {
        insts
            .iter()
            .find(|(op, ops)| *op == opcode && ops[1] == id)
            .map(|(_, ops)| *ops)
    };
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_ACCESS_CHAIN && ops[2] == var)
        .map(|(_, ops)| {
            let index = ops[3];
            if let Some(c) = constant(index) {
                return SamplerIndex::Constant(c);
            }
            // OpSelect [ty, result, cond, d0, fallback]; cond = OpLogicalAnd(in_range, desc_host)
            // where in_range = OpULessThan(d0, COMPARE_SAMPLER_OFFSET).
            let checked = result(OP_SELECT, index).is_some_and(|sel| {
                result(OP_LOGICAL_AND, sel[2]).is_some_and(|and| {
                    result(OP_U_LESS_THAN, and[2]).is_some_and(|cmp| {
                        cmp[2] == sel[3]
                            && constant(cmp[3]) == Some(crate::emit::COMPARE_SAMPLER_OFFSET)
                    })
                })
            });
            if checked {
                SamplerIndex::RangeChecked
            } else {
                SamplerIndex::Unchecked
            }
        })
        .collect()
}

/// Index kinds of every access to the descriptor array at `binding` of the resource set:
/// range-checked means `index < slots ? index : fallback`.
fn array_indices(words: &[u32], binding: u32, slots: u32, fallback: u32) -> Vec<SamplerIndex> {
    let insts = spv_insts(words);
    let decorated = |decoration: u32, value: u32| -> Vec<u32> {
        insts.iter().filter(|(op, ops)| *op == OP_DECORATE && ops[1] == decoration && ops[2] == value).map(|(_, ops)| ops[0]).collect()
    };
    let in_set = decorated(DEC_DESCRIPTOR_SET, RESOURCE_DESCRIPTOR_SET);
    let Some(var) = decorated(DEC_BINDING, binding).into_iter().find(|v| in_set.contains(v)) else { return Vec::new() };
    let constant = |id: u32| insts.iter().find(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3 && ops[1] == id).map(|(_, ops)| ops[2]);
    let result = |opcode: u16, id: u32| insts.iter().find(|(op, ops)| *op == opcode && ops[1] == id).map(|(_, ops)| *ops);
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_ACCESS_CHAIN && ops[2] == var)
        .map(|(_, ops)| {
            let index = ops[3];
            if let Some(c) = constant(index) {
                return SamplerIndex::Constant(c);
            }
            let checked = result(OP_SELECT, index).is_some_and(|sel| {
                constant(sel[4]) == Some(fallback)
                    && result(OP_U_LESS_THAN, sel[2]).is_some_and(|cmp| cmp[2] == sel[3] && constant(cmp[3]) == Some(slots))
            });
            if checked { SamplerIndex::RangeChecked } else { SamplerIndex::Unchecked }
        })
        .collect()
}

/// Phase 3A-1: the image index (dword 0 of the T# in SGPRs) is range-checked like the
/// sampler index. The title's post-loading pixel shaders read their T# from a directly
/// indexed heap; with a bad heap base the index was `0x11e760`, past the 4,096-slot array,
/// and the out-of-bounds descriptor read lost the device.
#[test]
fn image_index_is_range_checked_against_the_bindless_array() {
    let c = compile_and_validate("image index check", &immediate_sampler_shader(Vec::new(), 1), &opts(ShaderStage::Pixel));
    let d2 = MimgDim::D2.to_bits();
    assert_eq!(
        array_indices(&c.spirv, d2, crate::emit::SAMPLED_IMAGE_ARRAY_SLOTS, 0),
        vec![SamplerIndex::RangeChecked]
    );
    // The out-of-range report stores into the diagnostics buffer only behind `diag_bda != 0`.
    assert!(count_op(&c.spirv, OP_ATOMIC_I_ADD) >= 1);
}

fn mov32(sdst: u8, src0: Operand) -> Inst {
    Inst::Sop1 {
        op: ScalarAlu1Op::MovB32,
        sdst: sd(sdst),
        src0,
    }
}

/// The three constant moves that build [`DRAW3_SAMPLER`] in `s24..s27`, as the title's
/// shader encodes them: two 32-bit literal moves and one 64-bit literal move.
fn draw3_sampler_moves() -> Vec<Inst> {
    vec![
        mov32(24, Operand::Literal(DRAW3_SAMPLER[0])),
        mov32(25, Operand::Literal(DRAW3_SAMPLER[1])),
        Inst::Sop1 {
            op: ScalarAlu1Op::MovB64,
            sdst: sd(26),
            src0: Operand::Literal(DRAW3_SAMPLER[2]),
        },
    ]
}

/// Pixel shader in the shape of the title's intro draw 3: texture descriptor loaded from a
/// table, sampler built from immediates, `after_sampler` between the sampler setup and
/// `samples` `image_sample` instructions.
fn immediate_sampler_shader(after_sampler: Vec<Inst>, samples: usize) -> Vec<u32> {
    let mut insts = vec![mov32(9, imm(0)), smem(SmemOp::LoadDwordx8, 16, 8, 32)];
    insts.extend(draw3_sampler_moves());
    insts.extend([
        vintrp(InterpOp::P1F32, 2, 0, 1, 0),
        vintrp(InterpOp::P1F32, 3, 0, 1, 1),
        vintrp(InterpOp::P2F32, 2, 1, 1, 0),
        vintrp(InterpOp::P2F32, 3, 1, 1, 1),
    ]);
    insts.extend(after_sampler);
    for _ in 0..samples {
        insts.push(mimg(MimgOp::Sample, MimgDim::D2, 4, 2, 16, 24, 0xF, false));
    }
    insts.extend([
        fma_mix(Vop3pOp::FmaMixloF16, 9, v(4), v(4)),
        fma_mix(Vop3pOp::FmaMixhiF16, 9, v(5), v(5)),
        fma_mix(Vop3pOp::FmaMixloF16, 10, v(6), v(6)),
        fma_mix(Vop3pOp::FmaMixhiF16, 10, v(7), v(7)),
        exp(ExpTarget::Mrt(0), 0xF, [9, 10, 128, 128], true, true, true),
    ]);
    assemble(insts)
}

#[test]
fn immediate_sampler_is_recorded_and_sampled_through_slot_0() {
    let c = compile_and_validate(
        "immediate sampler",
        &immediate_sampler_shader(Vec::new(), 1),
        &opts(ShaderStage::Pixel),
    );
    assert_eq!(c.inline_samplers, vec![DRAW3_SAMPLER]);
    // 0x00010400 is wrap + aniso-linear -> fixed slot 1 (linear/wrap), never an OOB index.
    assert_eq!(crate::emit::INLINE_SAMPLER_SLOT, 0);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(1)]);
    assert_eq!(count_op(&c.spirv, OP_IMAGE_SAMPLE_IMPLICIT_LOD), 1);

    // Two samples through the same immediate sampler record it once.
    let c = compile_and_validate(
        "immediate sampler, two samples",
        &immediate_sampler_shader(Vec::new(), 2),
        &opts(ShaderStage::Pixel),
    );
    assert_eq!(c.inline_samplers, vec![DRAW3_SAMPLER]);
    assert_eq!(
        sampler_indices(&c.spirv),
        vec![SamplerIndex::Constant(1); 2]
    );

    // The two other forms of the live capture: word 0 from `s_movk_i32` (146 is three
    // clamp-to-edge address modes, not sampler slot 146) with word 1 from `s_bfm_b32`, and
    // words 0..1 from one `s_bfm_b64`.
    let bfm = |op: ScalarAlu2Op, sdst: u8, width: i32, offset: i32| Inst::Sop2 {
        op,
        sdst: sd(sdst),
        src0: imm(width),
        src1: imm(offset),
    };
    let c = compile_and_validate(
        "immediate sampler from s_movk_i32 + s_bfm_b32",
        &immediate_sampler_shader(
            vec![
                Inst::SopkMovI32 {
                    sdst: sd(24),
                    simm16: 146,
                },
                bfm(ScalarAlu2Op::BfmB32, 25, 2, 22),
            ],
            1,
        ),
        &opts(ShaderStage::Pixel),
    );
    assert_eq!(c.inline_samplers, vec![[146, 0x00C0_0000, 0x18F0_0000, 0]]);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(0)]);
    let c = compile_and_validate(
        "immediate sampler from s_bfm_b64",
        &immediate_sampler_shader(vec![bfm(ScalarAlu2Op::BfmB64, 24, 2, 54)], 1),
        &opts(ShaderStage::Pixel),
    );
    assert_eq!(c.inline_samplers, vec![[0, 0x00C0_0000, 0x18F0_0000, 0]]);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(1)]);

    // Point + clamp (`0x1400_0000`, XY_MAG=0, XY_MIN=0, CLAMP_X=2) maps to fixed slot 2.
    let c = compile_and_validate(
        "immediate point/clamp sampler",
        &immediate_sampler_shader(
            vec![
                Inst::SopkMovI32 { sdst: sd(24), simm16: 146 },
                bfm(ScalarAlu2Op::BfmB32, 25, 2, 22),
                Inst::Sop1 {
                    op: ScalarAlu1Op::MovB64,
                    sdst: sd(26),
                    src0: Operand::Literal(0x1400_0000),
                },
            ],
            1,
        ),
        &opts(ShaderStage::Pixel),
    );
    assert_eq!(c.inline_samplers, vec![[146, 0x00C0_0000, 0x1400_0000, 0]]);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(2)]);

    // Constants reach the sampler SGPRs through copies and `s_movk_i32` as well.
    let c = compile_and_validate(
        "immediate sampler via copies",
        &immediate_sampler_shader(
            vec![
                mov32(40, Operand::Literal(0x1234_5678)),
                mov32(24, s(40)),
                Inst::SopkMovI32 {
                    sdst: sd(25),
                    simm16: -2,
                },
                Inst::Sop1 {
                    op: ScalarAlu1Op::MovB64,
                    sdst: sd(26),
                    src0: s(24),
                },
            ],
            1,
        ),
        &opts(ShaderStage::Pixel),
    );
    assert_eq!(
        c.inline_samplers,
        vec![[0x1234_5678, 0xFFFF_FFFE, 0x1234_5678, 0xFFFF_FFFE]]
    );
    // 0x1234_5678: CLAMP_X=0 (wrap), WORD2[23:20]=0x3 (linear) -> slot 1.
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(1)]);
}

#[test]
fn non_constant_sampler_index_is_range_checked() {
    let pixel = opts(ShaderStage::Pixel);
    let dynamic = |name: &str, words: &[u32], samples: usize| {
        let c = compile_and_validate(name, words, &pixel);
        assert!(
            c.inline_samplers.is_empty(),
            "{name}: {:?}",
            c.inline_samplers
        );
        assert_eq!(
            sampler_indices(&c.spirv),
            vec![SamplerIndex::RangeChecked; samples],
            "{name}"
        );
    };
    // A sampler descriptor loaded from a table: the usual case.
    dynamic("loaded sampler", &pixel_shader(), 1);
    // Loading over the immediates makes the SGPRs unknown again.
    dynamic(
        "immediates overwritten by a load",
        &immediate_sampler_shader(vec![smem(SmemOp::LoadDwordx4, 24, 8, 64)], 1),
        1,
    );
    // One unknown dword out of four is enough.
    dynamic(
        "one dword copied from a user SGPR",
        &immediate_sampler_shader(vec![mov32(27, s(10))], 1),
        1,
    );
    // A 64-bit move from a non-constant source clears both halves.
    dynamic(
        "64-bit move from EXEC",
        &immediate_sampler_shader(
            vec![Inst::Sop1 {
                op: ScalarAlu1Op::MovB64,
                sdst: sd(24),
                src0: Operand::ExecLo,
            }],
            1,
        ),
        1,
    );

    // Constants are dropped at basic-block boundaries: a sampler set up before a branch
    // target is an unknown (and therefore range-checked) index after it...
    let across_blocks = |redo_in_block: bool| {
        let mut a = RdnaAssembler::new();
        a.inst(mov32(9, imm(0)));
        a.inst(smem(SmemOp::LoadDwordx8, 16, 8, 32));
        for i in draw3_sampler_moves() {
            a.inst(i);
        }
        a.inst(vintrp(InterpOp::MovF32, 2, 2, 1, 0));
        a.inst(vintrp(InterpOp::MovF32, 3, 2, 1, 1));
        a.inst(Inst::SopcExt {
            op: ScalarCmpExtOp::Bitcmp1B32,
            src0: s(10),
            src1: imm(3),
        });
        a.s_branch(BranchCond::Scc0, "sample");
        a.inst(vop2(VectorAlu2Op::AddF32, 2, f(0.5), 2));
        a.label("sample");
        if redo_in_block {
            for i in draw3_sampler_moves() {
                a.inst(i);
            }
        }
        a.inst(mimg(
            MimgOp::SampleLz,
            MimgDim::D2,
            4,
            2,
            16,
            24,
            0xF,
            false,
        ));
        a.inst(exp(ExpTarget::Mrt(0), 0xF, [4, 5, 6, 7], false, true, true));
        a.s_endpgm();
        a.finish()
    };
    // CFG-wide constant propagation preserves an immediate sampler set up in a dominating
    // block across branches; overwriting one SGPR on a side branch drops it back to runtime.
    let c = compile_and_validate("sampler set up in an earlier block", &across_blocks(false), &pixel);
    assert_eq!(c.inline_samplers, vec![DRAW3_SAMPLER]);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(1)]);
    // ...and one set up inside the sampling block is an immediate sampler too.
    let c = compile_and_validate("sampler set up in the block", &across_blocks(true), &pixel);
    assert_eq!(c.inline_samplers, vec![DRAW3_SAMPLER]);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(1)]);

    // Clobbering one of the four SGPRs on a branch path prevents constant propagation across
    // the merge and uses the range-checked (< COMPARE_SAMPLER_OFFSET) runtime path.
    let clobbered_branch = {
        let mut a = RdnaAssembler::new();
        a.inst(mov32(9, imm(0)));
        a.inst(smem(SmemOp::LoadDwordx8, 16, 8, 32));
        a.inst(Inst::SopkMovI32 { sdst: sd(24), simm16: 146 });
        a.inst(Inst::Sop2 { op: ScalarAlu2Op::BfmB32, sdst: sd(25), src0: imm(2), src1: imm(22) });
        a.inst(Inst::Sop1 { op: ScalarAlu1Op::MovB64, sdst: sd(26), src0: Operand::Literal(0x1400_0000) });
        a.inst(vintrp(InterpOp::MovF32, 2, 2, 1, 0));
        a.inst(vintrp(InterpOp::MovF32, 3, 2, 1, 1));
        a.inst(Inst::SopcExt { op: ScalarCmpExtOp::Bitcmp1B32, src0: s(10), src1: imm(3) });
        a.s_branch(BranchCond::Scc0, "sample");
        a.inst(smem(SmemOp::LoadDwordx4, 24, 8, 64));
        a.label("sample");
        a.inst(mimg(MimgOp::SampleLz, MimgDim::D2, 4, 2, 16, 24, 0xF, false));
        a.inst(exp(ExpTarget::Mrt(0), 0xF, [4, 5, 6, 7], false, true, true));
        a.s_endpgm();
        a.finish()
    };
    dynamic("clobbered on one branch", &clobbered_branch, 1);

    // Inline sampler (`146`, point/clamp) set up before a branch + loop survives both!
    let across_loop = {
        let mut a = RdnaAssembler::new();
        a.inst(mov32(9, imm(0)));
        a.inst(smem(SmemOp::LoadDwordx8, 16, 8, 32));
        a.inst(Inst::SopkMovI32 { sdst: sd(48), simm16: 146 });
        a.inst(Inst::Sop2 { op: ScalarAlu2Op::BfmB32, sdst: sd(49), src0: imm(2), src1: imm(22) });
        a.inst(Inst::Sop1 { op: ScalarAlu1Op::MovB64, sdst: sd(50), src0: Operand::Literal(0x1400_0000) });
        a.inst(mov32(12, imm(0)));
        a.label("loop");
        a.inst(mimg(MimgOp::SampleLz, MimgDim::D2, 4, 2, 16, 48, 0xF, false));
        a.inst(Inst::Sop2 { op: ScalarAlu2Op::AddU32, sdst: sd(12), src0: s(12), src1: imm(1) });
        a.inst(Inst::Sopc { cmp: hamlet_rdna::CmpOp::Lt, signed: false, src0: s(12), src1: imm(4) });
        a.s_branch(BranchCond::Scc1, "loop");
        a.s_endpgm();
        a.finish()
    };
    let c = compile_and_validate("inline 146 across loop", &across_loop, &opts(ShaderStage::Compute));
    assert_eq!(c.inline_samplers, vec![[146, 0x00C0_0000, 0x1400_0000, 0]]);
    assert_eq!(sampler_indices(&c.spirv), vec![SamplerIndex::Constant(2)]);
}

/// The six real intro-screen shaders (when the capture is present on this machine): all
/// compile and validate, and draw 3's pixel shader is the one with an immediate sampler.
#[test]
fn intro_draw_shaders_use_the_immediate_sampler() {
    let dir = std::env::var("HAMLET_INTRO_SHADERS")
        .unwrap_or_else(|_| r"D:\gw\hamlet\captures\m5_intro_shaders".to_string());
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("intro shaders {dir} not present; skipping");
        return;
    };
    let mut seen_draw3_ps = false;
    for path in entries.filter_map(|e| e.ok()).map(|e| e.path()) {
        if path.extension().is_none_or(|x| x != "bin") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let stage = match name.split('_').next() {
            Some("Vertex") => ShaderStage::Vertex,
            Some("Pixel") => ShaderStage::Pixel,
            _ => continue,
        };
        let bytes = std::fs::read(&path).unwrap();
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let c = compile_and_validate(&name, &words, &opts(stage));
        // No real shader may index the sampler array without a range check.
        assert!(
            !sampler_indices(&c.spirv).contains(&SamplerIndex::Unchecked),
            "{name}"
        );
        if name.contains("f961cb1ad25eb42f") {
            seen_draw3_ps = true;
            assert_eq!(c.inline_samplers, vec![DRAW3_SAMPLER], "{name}");
            assert_eq!(
                sampler_indices(&c.spirv),
                vec![SamplerIndex::Constant(1)],
                "{name}"
            );
            assert_eq!(
                count_op(&c.spirv, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
                1,
                "{name}"
            );
        } else {
            assert!(c.inline_samplers.is_empty(), "{name}");
        }
    }
    assert!(
        seen_draw3_ps,
        "{dir} is present but holds no draw 3 pixel shader"
    );
}

/// Whether some `image_sample*` of the program takes its sampler from an SGPR that a
/// constant scalar move writes anywhere in the program (a flow-insensitive upper bound on
/// immediate-sampler use).
fn samples_through_constant_move(words: &[u32]) -> bool {
    let Ok(prog) = decode_program(words) else {
        return false;
    };
    let constant_src = |o: &Operand| matches!(o, Operand::Literal(_) | Operand::InlineInt(_));
    let written: Vec<u8> = prog
        .instructions
        .iter()
        .filter_map(|d| match &d.op {
            Inst::SopkMovI32 {
                sdst: ScalarDst::Sgpr(s),
                ..
            } => Some(*s),
            Inst::Sop1 {
                op: ScalarAlu1Op::MovB32 | ScalarAlu1Op::MovB64,
                sdst: ScalarDst::Sgpr(s),
                src0,
            } if constant_src(src0) => Some(*s),
            Inst::Sop2 {
                op: ScalarAlu2Op::BfmB32 | ScalarAlu2Op::BfmB64,
                sdst: ScalarDst::Sgpr(s),
                src0,
                src1,
            } if constant_src(src0) && constant_src(src1) => Some(*s),
            _ => None,
        })
        .collect();
    prog.instructions.iter().any(|d| match &d.op {
        Inst::Mimg(m) => m.op.sample_mods().is_some() && written.contains(&m.ssamp),
        _ => false,
    })
}

/// Every real captured shader of the title (when the live capture is present on this
/// machine) goes through `census_program` + `compile_rdna_to_spirv` + `validate_spirv`.
/// No module that compiles may ever fail validation, and at least 99% of the Vertex,
/// Pixel and Compute shaders must compile.
#[test]
fn live_capture_corpus_compiles_and_validates() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = std::env::var("HAMLET_SHADER_CORPUS")
        .unwrap_or_else(|_| r"D:\gw\hamlet\captures\m3_shaders_live".to_string());
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("shader corpus {dir} not present; skipping");
        return;
    };
    let mut files: Vec<(ShaderStage, std::path::PathBuf)> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().to_string();
            let stage = match name.split('_').next()? {
                "Vertex" => ShaderStage::Vertex,
                "Pixel" => ShaderStage::Pixel,
                "Compute" => ShaderStage::Compute,
                _ => return None,
            };
            Some((stage, p))
        })
        .collect();
    files.sort_by(|a, b| a.1.cmp(&b.1));
    if files.is_empty() {
        eprintln!("shader corpus {dir} holds no shaders; skipping");
        return;
    }

    let stage_index = |s: ShaderStage| match s {
        ShaderStage::Vertex => 0,
        ShaderStage::Pixel => 1,
        ShaderStage::Compute | ShaderStage::Mesh => 2,
    };
    // Per stage: [raw shaders, fully decoded, compiled, validated]
    let totals = Mutex::new([[0usize; 4]; 3]);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    // Shaders that sample through a sampler SGPR some constant move writes, and shaders
    // the compiler recognised an immediate sampler in.
    let immediate_candidates = AtomicUsize::new(0);
    let immediate_detected = AtomicUsize::new(0);
    // Sampler-array accesses by kind: [constant slot, range-checked index].
    let sampler_accesses = [AtomicUsize::new(0), AtomicUsize::new(0)];
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| {
                while let Some((stage, path)) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let bytes = std::fs::read(path).unwrap();
                    if bytes.starts_with(b"DXBC") {
                        continue; // DXBC containers are not machine code
                    }
                    let words: Vec<u32> = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect();
                    let mut row = [1usize, 0, 0, 0];
                    let census = census_program(&words);
                    row[1] = usize::from(census.is_fully_supported());
                    match compile_rdna_to_spirv(&words, &opts(*stage)) {
                        Ok(compiled) => {
                            row[2] = 1;
                            assert_eq!(compiled.rdna_instruction_count, census.instructions);
                            if samples_through_constant_move(&words) {
                                immediate_candidates.fetch_add(1, Ordering::Relaxed);
                            }
                            if !compiled.inline_samplers.is_empty() {
                                immediate_detected.fetch_add(1, Ordering::Relaxed);
                            }
                            for index in sampler_indices(&compiled.spirv) {
                                match index {
                                    SamplerIndex::Constant(_) => {
                                        sampler_accesses[0].fetch_add(1, Ordering::Relaxed);
                                    }
                                    SamplerIndex::RangeChecked => {
                                        sampler_accesses[1].fetch_add(1, Ordering::Relaxed);
                                    }
                                    SamplerIndex::Unchecked => {
                                        failures.lock().unwrap().push(format!(
                                            "{}: sampler index without a range check",
                                            path.display()
                                        ))
                                    }
                                }
                            }
                            match validate_spirv(&compiled.spirv) {
                                Ok(()) => row[3] = 1,
                                Err(e) => failures
                                    .lock()
                                    .unwrap()
                                    .push(format!("{}: {e}", path.display())),
                            }
                        }
                        Err(SpvError::UnimplementedInstruction { .. }) => {}
                        Err(e) => failures
                            .lock()
                            .unwrap()
                            .push(format!("{}: {e}", path.display())),
                    }
                    let mut t = totals.lock().unwrap();
                    for (acc, v) in t[stage_index(*stage)].iter_mut().zip(row) {
                        *acc += v;
                    }
                }
            });
        }
    });

    let totals = totals.into_inner().unwrap();
    let failures = failures.into_inner().unwrap();
    for (name, t) in ["Vertex", "Pixel", "Compute"].iter().zip(totals) {
        eprintln!(
            "{name:8} raw {:4}  decoded {:4}  compiled {:4}  spirv-val ok {:4}",
            t[0], t[1], t[2], t[3]
        );
    }
    eprintln!(
        "immediate samplers: recognised in {} shaders; {} shaders sample through an SGPR a constant move writes",
        immediate_detected.into_inner(),
        immediate_candidates.into_inner()
    );
    let [constant_slot, range_checked] = sampler_accesses.map(AtomicUsize::into_inner);
    eprintln!(
        "sampler accesses: {constant_slot} through the immediate slot, {range_checked} through a range-checked index"
    );
    assert!(
        failures.is_empty(),
        "{} shaders failed decode / validation, first: {}",
        failures.len(),
        failures[0]
    );
    for (name, t) in ["Vertex", "Pixel", "Compute"].iter().zip(totals) {
        assert_eq!(t[2], t[3], "{name}: a compiled module failed spirv-val");
        assert!(
            t[2] * 100 >= t[0] * 99,
            "{name}: only {} of {} shaders compile",
            t[2],
            t[0]
        );
    }
}

// ---------------------------------------------------------------------------------------------
// m6 p3lb: the vertex instance id excludes the first instance of the draw
// ---------------------------------------------------------------------------------------------

/// A vertex program that reads the instance id it is launched with (`v3`) gets
/// `InstanceIndex - BaseInstance`: the hardware id counts from 0 for every draw.
#[test]
fn vertex_instance_id_excludes_the_first_instance() {
    let words = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::CvtF32U32, vdst: 5, src0: Operand::Vgpr(3) },
        exp(ExpTarget::Pos(0), 0xF, [5, 5, 5, 5], false, true, false),
    ]);
    let c = compile_and_validate("instance id", &words, &opts(ShaderStage::Vertex));
    let w = &c.spirv;
    assert_eq!(count_decoration(w, DEC_BUILTIN, Some(BUILTIN_INSTANCE_INDEX)), 1);
    assert_eq!(count_decoration(w, DEC_BUILTIN, Some(BUILTIN_BASE_INSTANCE)), 1);
    let insts = spv_insts(w);
    assert!(insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_DRAW_PARAMETERS));
    assert!(insts.iter().any(|(op, _)| *op == OP_I_SUB), "InstanceIndex - BaseInstance");
}

/// A program that only uses `v1` / `v3` as scratch keeps its module: no `BaseInstance`, no
/// `DrawParameters` (the warm cache stays valid for it).
#[test]
fn vertex_scratch_use_of_v1_v3_leaves_the_module_alone() {
    // `vertex_shader` loads three dwords into v1..v3 before anything reads them.
    let c = compile_and_validate("vertex", &vertex_shader(), &opts(ShaderStage::Vertex));
    let w = &c.spirv;
    assert_eq!(count_decoration(w, DEC_BUILTIN, Some(BUILTIN_BASE_INSTANCE)), 0);
    assert!(!spv_insts(w).iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_DRAW_PARAMETERS));
    // An accumulating op reads its destination: `v_fmac v3, v0, v0` consumes the instance id.
    let words = assemble(vec![
        vop2(VectorAlu2Op::FmacF32, 3, Operand::Vgpr(0), 0),
        exp(ExpTarget::Pos(0), 0xF, [3, 3, 3, 3], false, true, false),
    ]);
    let c = compile_and_validate("fmac", &words, &opts(ShaderStage::Vertex));
    assert_eq!(count_decoration(&c.spirv, DEC_BUILTIN, Some(BUILTIN_BASE_INSTANCE)), 1);
}

/// 64-bit `image_atomic_umax` (`dmask = 0x3`) emits `R64ui` (`Int64ImageEXT` + `Int64Atomics`
/// + `SPV_EXT_shader_image_int64`) and offsets the storage slot by `ATOMIC64_STORAGE_OFFSET`,
/// and can coexist with 32-bit `R32ui` image atomics on the same binding.
#[test]
fn image_atomic_64bit_emits_r64ui_and_coexists_with_r32ui() {
    let a32 = mimg(MimgOp::AtomicUmin, MimgDim::D2, 4, 0, 8, 0, 0x1, true);
    let mut a64 = mimg(MimgOp::AtomicUmax, MimgDim::D2, 6, 0, 8, 0, 0x3, true);
    if let Inst::Mimg(ref mut m) = a64 {
        m.glc = true;
    }
    let words = assemble(vec![a32, a64]);
    let c = compile_and_validate("image_atomic_64bit", &words, &opts(ShaderStage::Compute));
    let insts = spv_insts(&c.spirv);
    assert!(insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_INT64_ATOMICS));
    assert!(insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == CAP_INT64_IMAGE_EXT));
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.len() >= 8 && ops[7] == IMAGE_FORMAT_R64UI),
        "must declare an R64ui storage image type"
    );
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.len() >= 8 && ops[7] == IMAGE_FORMAT_R32UI),
        "must keep the R32ui storage image type for 32-bit atomics"
    );
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3 && ops[2] == crate::emit::ATOMIC64_STORAGE_OFFSET),
        "must shift 64-bit atomic storage index by ATOMIC64_STORAGE_OFFSET"
    );
    assert_eq!(c.resources.len(), 1, "both aliases share binding 9");
    assert_eq!(c.resources[0].binding, 9);
}

// ---------------------------------------------------------------------------------------------
// m6 p3m5: mesh-paired pixel shaders seed user SGPRs starting at s8 (slot j -> s(8 + j))
// ---------------------------------------------------------------------------------------------

/// A pixel shader paired with an NGG mesh shader receives `pack_mesh_user_sgprs` slots 0..16
/// in hardware `s8..s23` (`MESH_PS_USER_SGPR_BASE = 8`), so `s8` reads push-constant slot 0,
/// `s15` reads slot 7 (resource heap), and `s16` reads slot 8 (sampler heap).
#[test]
fn mesh_pixel_shader_seeds_user_sgprs_from_base_8() {
    let words = assemble(vec![
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 0, src0: s(8) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 1, src0: s(15) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 2, src0: s(16) },
        Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: 3, src0: f(1.0) },
        exp(ExpTarget::Mrt(0), 0xF, [0, 1, 2, 3], false, true, true),
    ]);

    // Extract integer constant values used as push-constant struct member indices in OpAccessChain.
    let pc_member_indices = |spv: &[u32]| -> Vec<u32> {
        let insts = spv_insts(spv);
        let mut const_u32 = std::collections::HashMap::new();
        for &(op, ops) in &insts {
            if op == OP_CONSTANT && ops.len() == 3 {
                const_u32.insert(ops[1], ops[2]);
            }
        }
        let mut pc_vars = std::collections::HashSet::new();
        for &(op, ops) in &insts {
            if op == OP_VARIABLE && ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT {
                pc_vars.insert(ops[1]);
            }
        }
        let mut members = Vec::new();
        for &(op, ops) in &insts {
            if op == OP_ACCESS_CHAIN && ops.len() >= 4 && pc_vars.contains(&ops[2]) {
                if let Some(&idx) = const_u32.get(&ops[3]) {
                    members.push(idx);
                }
            }
        }
        members.sort_unstable();
        members.dedup();
        members
    };

    // Mesh-paired PS: base = 8 -> only used SGPRs s8, s15, s16 are seeded from slots 0, 7, 8
    // (push-constant members 8, 15, 16), leaving s0..s7 undeclared.
    let mut mesh_ps_opts = opts(ShaderStage::Pixel);
    mesh_ps_opts.abi = Some(abi(ShaderStage::Pixel).with_user_sgpr_base(hamlet_ir::MESH_PS_USER_SGPR_BASE));
    let mesh_ps = compile_and_validate("mesh_ps_user_sgprs", &words, &mesh_ps_opts);
    let m_user: Vec<u32> = pc_member_indices(&mesh_ps.spirv).into_iter().filter(|&m| m >= 8).collect();
    assert_eq!(m_user, vec![8, 15, 16], "mesh PS must seed s8/s15/s16 from slots 0/7/8");

    // Standard VS+PS: base = 0 -> pre-seeds s0..s15 from slots 0..15 (members 8..=23), so s16
    // is never seeded from push constants.
    let vs_ps = compile_and_validate("vs_ps_user_sgprs", &words, &opts(ShaderStage::Pixel));
    let v_user: Vec<u32> = pc_member_indices(&vs_ps.spirv).into_iter().filter(|&m| m >= 8).collect();
    assert_eq!(v_user, (8..=23).collect::<Vec<u32>>(), "base=0 PS seeds s0..s15 from slots 0..15");
    assert_ne!(mesh_ps.spirv, vs_ps.spirv, "user_sgpr_base=8 must emit distinct SPIR-V from base=0");
}
