//! Milestone 2 lowering tests: every kernel is assembled from `gfx1030` machine code, compiled
//! to SPIR-V 1.6 and validated with `spirv-val --target-env vulkan1.4`.

use crate::{SpvError, compile_rdna_to_spirv, validate_spirv};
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

fn sd(n: u8) -> ScalarDst {
    ScalarDst::Sgpr(n)
}

fn smem(op: SmemOp, sdst: u8, sbase: u8, soffset: Option<Operand>, offset: i32) -> Inst {
    Inst::Smem {
        op,
        sdst: sd(sdst),
        sbase,
        soffset,
        offset,
        glc: false,
        dlc: false,
    }
}

fn vop1(a: &mut RdnaAssembler, op: VectorAlu1Op, vdst: u8, src0: Operand) {
    a.vop1(op, vdst, src0);
}

fn vop1_e64(op: VectorAlu1Op, vdst: u8, src0: Operand, clamp: bool, abs: bool, neg: bool) -> Inst {
    Inst::Vop3Vop1 {
        op,
        vdst,
        src0,
        clamp,
        abs,
        neg,
    }
}

#[allow(clippy::too_many_arguments)]
fn vop2_e64(
    op: VectorAlu2Op,
    vdst: u8,
    src0: Operand,
    src1: Operand,
    src2: Operand,
    clamp: bool,
    abs_mask: u8,
    neg_mask: u8,
) -> Inst {
    Inst::Vop3Vop2 {
        op,
        vdst,
        src0,
        src1,
        src2,
        clamp,
        abs_mask,
        neg_mask,
    }
}

fn carry(
    op: VectorCarryOp,
    vdst: u8,
    sdst: ScalarDst,
    src0: Operand,
    src1: Operand,
    carry_in: Option<Operand>,
) -> Inst {
    Inst::VopCarry {
        op,
        vdst,
        sdst,
        src0,
        src1,
        carry_in,
    }
}

fn compile_and_validate(name: &str, words: &[u32], opts: &CompileOptions) {
    let compiled = compile_rdna_to_spirv(words, opts)
        .unwrap_or_else(|e| panic!("compile failed for {name}: {e}"));
    validate_spirv(&compiled.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {name}:\n{e}"));
}

/// SMEM constant fetch + VOP3B 64-bit vector address add + extended VOP1/VOP2/VOP3 ALU.
fn kernel_smem_vop3b_valu() -> Vec<u32> {
    use VectorAlu1Op as V1;
    use VectorAlu2Op as V2;
    use VectorAlu3Op as V3;
    let mut a = RdnaAssembler::new();
    // s[8:11] = *(arg0), s[12:13] = *(arg0 + 16 + param0)
    a.inst(smem(SmemOp::LoadDwordx4, 8, 0, None, 0));
    a.inst(smem(SmemOp::LoadDwordx2, 12, 0, Some(s(4)), 16));
    a.inst(smem(SmemOp::LoadDword, 14, 0, None, -4));
    a.inst(Inst::Sopk {
        op: ScalarKOp::WaitcntLgkmcnt,
        sdst: ScalarDst::Null,
        simm16: 0,
    });
    a.vop2(V2::LshlrevB32, 1, imm(3), 0); // v1 = lid * 8
    a.vop1(V1::MovB32, 4, imm(0));
    // 64-bit add: v[2:3] = s[8:9] + zext(v1)
    a.inst(carry(
        VectorCarryOp::AddCoU32,
        2,
        ScalarDst::VccLo,
        s(8),
        v(1),
        None,
    ));
    a.inst(carry(
        VectorCarryOp::AddCoCiU32,
        3,
        ScalarDst::VccLo,
        s(9),
        v(4),
        Some(Operand::VccLo),
    ));
    a.global_mem(GlobalMemOp::LoadDwordx2, 5, 2, 0, None, 0);
    // extended VOP1
    vop1(&mut a, V1::CvtF32U32, 7, v(5));
    for (k, op) in [
        V1::FractF32,
        V1::FloorF32,
        V1::CeilF32,
        V1::TruncF32,
        V1::RndneF32,
        V1::ExpF32,
        V1::LogF32,
        V1::RsqF32,
        V1::SinF32,
        V1::CosF32,
        V1::CvtF16F32,
        V1::CvtF32F16,
        V1::CvtF32Ubyte0,
        V1::CvtF32Ubyte3,
        V1::NotB32,
        V1::BfrevB32,
        V1::FfbhU32,
        V1::FfblB32,
    ]
    .into_iter()
    .enumerate()
    {
        vop1(&mut a, op, 40 + k as u8, v(7));
    }
    a.vop1(V1::Nop, 0, imm(0));
    a.inst(vop1_e64(V1::FloorF32, 8, v(7), true, true, true));
    a.inst(vop1_e64(V1::CvtF32I32, 9, v(5), true, false, false));
    // extended VOP2 (+ VOP3 forms with modifiers)
    for (k, op) in [
        V2::SubrevF32,
        V2::MulLegacyF32,
        V2::MulU32U24,
        V2::MulI32I24,
        V2::MinI32,
        V2::MaxI32,
        V2::MinU32,
        V2::MaxU32,
        V2::SubrevNcU32,
    ]
    .into_iter()
    .enumerate()
    {
        a.vop2(op, 60 + k as u8, v(5), 6);
    }
    a.inst(vop2_e64(V2::AddF32, 10, v(7), v(8), imm(0), true, 1, 2));
    a.inst(vop2_e64(V2::MaxU32, 11, s(10), imm(7), imm(0), false, 0, 0));
    a.inst(vop2_e64(V2::FmacF32, 12, v(7), v(8), v(12), false, 0, 0));
    // explicit SGPR-pair lane mask for v_cndmask_b32_e64
    a.vopc_vop3(CmpOp::Lt, false, false, sd(20), v(5), v(6));
    a.inst(vop2_e64(V2::CndmaskB32, 13, v(5), v(6), s(20), false, 0, 0));
    a.inst(vop2_e64(
        V2::CndmaskB32,
        14,
        v(7),
        v(8),
        Operand::VccLo,
        false,
        1,
        1,
    ));
    // extended VOP3
    a.vop3(V3::BfeU32, 15, v(5), imm(4), imm(8));
    a.vop3(V3::BfeI32, 16, v(5), s(11), v(6));
    a.vop3(V3::BfiB32, 17, v(5), v(6), s(10));
    a.vop3(V3::AlignbitB32, 18, v(5), v(6), imm(7));
    a.vop3(V3::AlignbyteB32, 19, v(5), v(6), imm(2));
    a.vop3(V3::MulHiU32, 20, v(5), v(6), imm(0));
    a.vop3(V3::MulHiI32, 21, v(5), s(12), imm(0));
    a.vop3(V3::Add3U32, 22, v(5), v(6), imm(1));
    a.vop3(V3::LshlOrB32, 23, v(5), imm(4), v(6));
    a.vop3(V3::AndOrB32, 24, v(5), v(6), s(13));
    a.vop3(V3::Or3B32, 25, v(5), v(6), v(1));
    a.vop3(V3::PermB32, 26, v(5), v(6), Operand::Literal(0x0C0D_0801));
    a.inst(Inst::Permlane {
        op: PermlaneOp::Permlane16B32,
        vdst: 27,
        src0: v(5),
        src1: s(12),
        src2: s(13),
        fi: false,
        bound_ctrl: false,
    });
    a.inst(Inst::Permlane {
        op: PermlaneOp::Permlanex16B32,
        vdst: 28,
        src0: v(5),
        src1: s(12),
        src2: s(13),
        fi: true,
        bound_ctrl: true,
    });
    a.inst(Inst::Permlane {
        op: PermlaneOp::Permlanex16B32,
        vdst: 29,
        src0: v(5),
        src1: s(12),
        src2: s(13),
        fi: false,
        bound_ctrl: true,
    });
    // remaining carry ops with explicit SGPR-pair carries
    a.inst(carry(VectorCarryOp::SubCoU32, 32, sd(22), v(5), v(6), None));
    a.inst(carry(
        VectorCarryOp::SubrevCoU32,
        33,
        sd(24),
        v(5),
        v(6),
        None,
    ));
    a.inst(carry(
        VectorCarryOp::SubCoCiU32,
        34,
        sd(26),
        v(5),
        v(6),
        Some(s(22)),
    ));
    a.inst(carry(
        VectorCarryOp::SubrevCoCiU32,
        35,
        sd(28),
        v(5),
        v(6),
        Some(s(24)),
    ));
    // output address v[30:31] = s[2:3] + zext(v1) via VOP3B with SGPR-pair carry
    a.inst(carry(VectorCarryOp::AddCoU32, 30, sd(30), s(2), v(1), None));
    a.inst(carry(
        VectorCarryOp::AddCoCiU32,
        31,
        sd(32),
        s(3),
        imm(0),
        Some(s(30)),
    ));
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 30, 10, None, 0);
    a.global_mem(GlobalMemOp::StoreDwordx3, 0, 30, 20, None, 16);
    a.s_endpgm();
    a.finish()
}

/// Extended SOP1 / SOP2 / SOPK scalar ALU, including EXEC save/restore.
fn kernel_scalar_ext() -> Vec<u32> {
    use ScalarAlu1Op as S1;
    use ScalarAlu2Op as S2;
    let mut a = RdnaAssembler::new();
    a.inst(smem(SmemOp::LoadDword, 8, 0, None, 4));
    a.inst(smem(SmemOp::LoadDwordx2, 16, 0, None, 8));
    let one = [
        (S1::NotB32, 9, s(8)),
        (S1::CmovB32, 10, s(9)),
        (S1::Bcnt1I32B32, 11, s(8)),
        (S1::Ff1I32B32, 12, s(8)),
        (S1::Ff1I32B64, 13, s(16)),
        (S1::FlbitI32B32, 14, s(8)),
        (S1::BrevB32, 15, s(8)),
        (S1::SextI32I16, 18, s(8)),
        (S1::AbsI32, 19, s(9)),
        (S1::CmovB64, 20, s(16)),
    ];
    for (op, d, src) in one {
        a.sop1(op, sd(d), src);
    }
    let two = [
        (S2::SubbU32, 22, s(8), s(9)),
        (S2::MinI32, 23, s(8), s(9)),
        (S2::MinU32, 24, s(8), s(9)),
        (S2::MaxI32, 25, s(8), imm(-3)),
        (S2::MaxU32, 26, s(8), s(9)),
        (S2::Andn2B32, 27, s(8), s(9)),
        (S2::Orn2B32, 28, s(8), s(9)),
        (S2::BfeU32, 29, s(8), Operand::Literal(0x0008_0004)),
        (S2::BfeI32, 30, s(8), Operand::Literal(0x0020_0003)),
        (S2::BfmB32, 31, imm(5), imm(3)),
        (S2::MulHiU32, 32, s(8), s(9)),
        (S2::MulHiI32, 33, s(8), s(9)),
        (S2::Andn2B64, 34, s(16), s(20)),
        (S2::Orn2B64, 36, s(16), s(20)),
        (S2::NandB64, 38, s(16), s(20)),
        (S2::NorB64, 40, s(16), s(20)),
        (S2::XnorB64, 42, s(16), s(20)),
        (S2::LshlB64, 44, s(16), imm(7)),
        (S2::LshrB64, 46, s(16), s(8)),
        (S2::AshrI64, 48, s(16), imm(63)),
    ];
    for (op, d, x, y) in two {
        a.sop2(op, sd(d), x, y);
    }
    for (op, k) in [
        (ScalarKOp::CmovkI32, -7i16),
        (ScalarKOp::AddkI32, 0x7FFF),
        (ScalarKOp::MulkI32, -2),
        (ScalarKOp::WaitcntVscnt, 0),
    ] {
        a.inst(Inst::Sopk {
            op,
            sdst: sd(50),
            simm16: k,
        });
    }
    a.inst(Inst::SoppHint {
        op: SoppHintOp::Clause,
        simm16: 1,
    });
    // EXEC save / restore through the new saveexec forms
    a.vopc(CmpOp::Gt, false, false, v(0), 0);
    a.sop1(S1::AndN2SaveExecB64, sd(52), Operand::VccLo);
    a.vop1(VectorAlu1Op::MovB32, 1, s(50));
    a.sop1(S1::XorSaveExecB64, sd(54), s(52));
    a.sop1(S1::MovB64, ScalarDst::ExecLo, s(52));
    // store s29 per lane through the saddr form
    a.vop2(VectorAlu2Op::LshlrevB32, 2, imm(2), 0);
    a.vop1(VectorAlu1Op::MovB32, 3, s(29));
    a.global_mem(GlobalMemOp::StoreDword, 0, 2, 3, Some(2), 0);
    a.s_endpgm();
    a.finish()
}

/// GLOBAL sub-dword / x3 traffic and the new DS ops (add_rtn, write2/read2, swizzle).
fn kernel_memory_ext() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.vop2(VectorAlu2Op::LshlrevB32, 1, imm(2), 0);
    for (op, vdst, off) in [
        (GlobalMemOp::LoadUbyte, 2, 0i16),
        (GlobalMemOp::LoadSbyte, 3, 1),
        (GlobalMemOp::LoadUshort, 4, 2),
        (GlobalMemOp::LoadSshort, 5, 3),
        (GlobalMemOp::LoadDwordx3, 6, 16),
    ] {
        a.global_mem(op, vdst, 1, 0, Some(0), off);
    }
    a.global_mem(GlobalMemOp::StoreByte, 0, 1, 2, Some(2), 0);
    a.global_mem(GlobalMemOp::StoreShort, 0, 1, 5, Some(2), 3);
    a.global_mem(GlobalMemOp::StoreDwordx3, 0, 1, 6, Some(2), 16);
    a.inst(Inst::Ds2 {
        op: Ds2Op::Write2B32,
        vdst: 0,
        addr: 1,
        data0: 2,
        data1: 3,
        offset0: 0,
        offset1: 64,
    });
    a.s_barrier();
    a.inst(Inst::Ds2 {
        op: Ds2Op::Read2B32,
        vdst: 9,
        addr: 1,
        data0: 0,
        data1: 0,
        offset0: 1,
        offset1: 2,
    });
    a.ds(DsOp::AddRtnU32, 11, 1, 2, 0, 0);
    // bitmask-perm swizzle (xor 1) and quad-perm swizzle [3,2,1,0]
    let bitmask: u16 = 0x1F | (1 << 10);
    a.ds(
        DsOp::SwizzleB32,
        12,
        2,
        0,
        bitmask as u8,
        (bitmask >> 8) as u8,
    );
    a.ds(DsOp::SwizzleB32, 13, 2, 0, 0x1B, 0x80);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 1, 9, Some(2), 32);
    a.s_endpgm();
    a.finish()
}

/// Hardware-ABI compute shader: 4 user SGPRs (`s[0:1]` output, `s2` stride, `s3` bias),
/// work-group ids in `s4..s6`, work-group info in `s7`, local ids in `v0..v2`.
fn kernel_dynamic_abi() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.sop2(ScalarAlu2Op::MulI32, sd(8), s(5), s(2));
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), s(4));
    a.sop2(ScalarAlu2Op::AddU32, sd(8), s(8), s(6));
    a.vop3(VectorAlu3Op::Add3U32, 3, v(0), v(1), v(2));
    a.vop3(VectorAlu3Op::LshlOrB32, 4, v(1), imm(3), v(0));
    a.inst(carry(
        VectorCarryOp::AddCoU32,
        5,
        ScalarDst::VccLo,
        s(8),
        v(3),
        None,
    ));
    a.vop2(VectorAlu2Op::AddNcU32, 5, s(3), 5);
    a.vop1(VectorAlu1Op::MovB32, 6, s(7));
    a.vop2(VectorAlu2Op::LshlrevB32, 7, imm(3), 4);
    a.global_mem(GlobalMemOp::StoreDwordx2, 0, 7, 5, Some(0), 0);
    a.s_endpgm();
    a.finish()
}

fn dynamic_abi(wave32: bool) -> ShaderAbi {
    // VGPRS=15, FLOAT_MODE=0xF0 (denorm preserve), IEEE_MODE
    let rsrc1 = 15 | (0xF0 << 12) | (1 << 23);
    // USER_SGPR=4, TGID_X/Y/Z, TG_SIZE_EN, TIDIG_COMP_CNT=2 (xyz)
    let rsrc2 = (4 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (2 << 11);
    ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, rsrc1, rsrc2, wave32)
}

#[test]
fn smem_vop3b_and_extended_valu_kernel_validates() {
    let words = kernel_smem_vop3b_valu();
    for (name, use_page_table, verify_fp) in [
        ("smem_vop3b_valu_direct", false, false),
        ("smem_vop3b_valu_pagetable", true, false),
        ("smem_vop3b_valu_verify_fp", false, true),
    ] {
        compile_and_validate(
            name,
            &words,
            &CompileOptions {
                shader_id: 201,
                use_page_table,
                verify_fp,
                ..Default::default()
            },
        );
    }
}

#[test]
fn extended_scalar_alu_kernel_validates() {
    compile_and_validate(
        "scalar_ext",
        &kernel_scalar_ext(),
        &CompileOptions {
            shader_id: 202,
            ..Default::default()
        },
    );
}

#[test]
fn extended_memory_kernel_validates() {
    for use_page_table in [false, true] {
        compile_and_validate(
            "memory_ext",
            &kernel_memory_ext(),
            &CompileOptions {
                shader_id: 203,
                lds_bytes: 2048,
                use_page_table,
                ..Default::default()
            },
        );
    }
}

#[test]
fn dynamic_pgm_rsrc_abi_kernel_validates() {
    let abi = dynamic_abi(false);
    assert_eq!(abi.vgpr_count, 64);
    assert_eq!(abi.system_sgpr_end(), 8);
    let opts = CompileOptions {
        shader_id: 204,
        local_size: [8, 8, 1],
        abi: Some(abi),
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&kernel_dynamic_abi(), &opts).expect("compile");
    validate_spirv(&compiled.spirv).expect("spirv-val dynamic ABI");

    // wave32: lane masks are single SGPRs, initial EXEC = 0xFFFF_FFFF.
    let opts32 = CompileOptions {
        abi: Some(dynamic_abi(true)),
        local_size: [32, 1, 1],
        ..opts
    };
    compile_and_validate("dynamic_abi_wave32", &kernel_dynamic_abi(), &opts32);
    compile_and_validate("smem_vop3b_valu_wave32", &kernel_smem_vop3b_valu(), &opts32);
}

#[test]
fn stage_mismatched_and_unmodelled_instructions_report_unimplemented() {
    // Graphics exports / interpolation in a compute program, PC-relative control flow
    // (without `code_va`), and FFT swizzles have no lowering.
    let end = [0xBF81_0000u32];
    let cases: [(&str, Vec<u32>); 4] = [
        ("exp mrt0 done", vec![0xF800_080F, 0x0000_0000]),
        ("v_interp_p1_f32 v1, v0, attr0.x", vec![0xC804_0000]),
        ("s_getpc_b64 s[10:11]", vec![0xBE8A_1F00]),
        ("ds_swizzle_b32 FFT mode", vec![0xD8D4_E01F, 0x0100_0002]),
    ];
    for (name, mut words) in cases {
        words.extend(end);
        match compile_rdna_to_spirv(&words, &CompileOptions::default()) {
            Err(SpvError::UnimplementedInstruction { pc_bytes: 0, .. }) => {}
            other => panic!("`{name}` should be UnimplementedInstruction, got {other:?}"),
        }
    }

    // Milestone 4 / 6: descriptor-based buffer / image access and single-node BVH4
    // intersection are lowered (Milestone 2 reported these as unimplemented).
    let lowered: [(&str, Vec<u32>); 4] = [
        (
            "buffer_load_dword v5, off, s[8:11], s3",
            vec![0xE030_0FFF, 0x0302_0500],
        ),
        (
            "image_sample v[64:66], v32, s[4:11], s[100:103]",
            vec![0xF080_0700, 0x0321_4020],
        ),
        (
            "s_buffer_load_dword s5, s[4:7], s0",
            vec![0xF420_0142, 0x0000_0000],
        ),
        (
            "image_bvh_intersect_ray (NSA)",
            vec![
                0xF198_9F07,
                0x0003_2732,
                0x1011_172E,
                0x1314_150F,
                0x0000_2825,
            ],
        ),
    ];
    for (name, mut words) in lowered {
        words.extend(end);
        compile_and_validate(name, &words, &CompileOptions::default());
    }
    let pixel = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 2 << 1, false);
    let opts = CompileOptions {
        abi: Some(pixel),
        ..Default::default()
    };
    compile_and_validate("empty pixel shader", &end, &opts);
}

#[test]
fn milestone2_kernels_roundtrip_through_decoder_and_census() {
    for words in [
        kernel_smem_vop3b_valu(),
        kernel_scalar_ext(),
        kernel_memory_ext(),
        kernel_dynamic_abi(),
    ] {
        let census = census_program(&words);
        assert!(census.is_fully_supported(), "{census:?}");
        assert_eq!(census.dwords_scanned, words.len());
        let prog = decode_program(&words).unwrap();
        assert_eq!(prog.instructions.len(), census.instructions);
    }
}

#[test]
fn spirv_val_is_live_and_rejects_corrupt_modules() {
    let compiled =
        compile_rdna_to_spirv(&kernel_scalar_ext(), &CompileOptions::default()).expect("compile");
    let mut bad = compiled.spirv.clone();
    bad[3] = 1; // ID bound smaller than the IDs in use
    assert!(matches!(
        validate_spirv(&bad),
        Err(SpvError::ValidationFailed(_))
    ));
}
