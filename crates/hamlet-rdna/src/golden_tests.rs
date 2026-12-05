//! Independent golden decoding tests: every machine word below is copied from the upstream
//! LLVM MC `gfx10` encoding tests (`llvm/test/MC/AMDGPU/gfx10_asm_*.s`, `gfx1030_new.s`,
//! `flat-global.s`, `exp-gfx10.s`, `vintrp.s` SI/GFX10 VINTRP form), converted from the
//! little-endian `encoding: [..]` byte lists. None of them is produced by `RdnaAssembler`.

use crate::enc::encode_inst;
use crate::*;

fn s(n: u8) -> Operand {
    Operand::Sgpr(n)
}

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

fn mimg(op: MimgOp, dim: MimgDim, vdata: u8, addrs: &[u8], nsa_dwords: u8) -> MimgInst {
    let mut vaddr = [0u8; 13];
    vaddr[..addrs.len()].copy_from_slice(addrs);
    MimgInst {
        op,
        vdata,
        vaddr,
        nsa_dwords,
        srsrc: 0,
        ssamp: 0,
        dmask: 0xF,
        dim,
        unrm: false,
        glc: false,
        slc: false,
        dlc: false,
        r128: false,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    }
}

fn smem(op: SmemOp, sdst: ScalarDst, sbase: u8, soffset: Option<Operand>, offset: i32) -> Inst {
    Inst::Smem {
        op,
        sdst,
        sbase,
        soffset,
        offset,
        glc: false,
        dlc: false,
    }
}

fn mubuf(op: MubufOp, vdata: u8, srsrc: u8, soffset: u8) -> Inst {
    Inst::Mubuf {
        op,
        vdata,
        vaddr: 0,
        srsrc,
        soffset: Some(s(soffset)),
        offset: 4095,
        offen: false,
        idxen: false,
        glc: false,
        slc: false,
        dlc: false,
        tfe: false,
    }
}

fn vop3(op: VectorAlu3Op, src2: Operand) -> Inst {
    Inst::Vop3 {
        op,
        vdst: 5,
        src0: v(1),
        src1: v(2),
        src2,
        clamp: false,
        abs_mask: 0,
        neg_mask: 0,
    }
}

fn vop3_vop2(op: VectorAlu2Op, src2: Operand, clamp: bool, abs_mask: u8) -> Inst {
    Inst::Vop3Vop2 {
        op,
        vdst: 5,
        src0: v(1),
        src1: v(2),
        src2,
        clamp,
        abs_mask,
        neg_mask: 0,
    }
}

fn carry(op: VectorCarryOp, sdst: u8, carry_in: Option<Operand>) -> Inst {
    Inst::VopCarry {
        op,
        vdst: 5,
        sdst: ScalarDst::Sgpr(sdst),
        src0: v(1),
        src1: v(2),
        carry_in,
    }
}

fn sop1(op: ScalarAlu1Op, sdst: ScalarDst, src0: Operand) -> Inst {
    Inst::Sop1 { op, sdst, src0 }
}

fn sop2_32(op: ScalarAlu2Op, sdst: ScalarDst) -> Inst {
    Inst::Sop2 {
        op,
        sdst,
        src0: s(1),
        src1: s(2),
    }
}

fn sop2_64(op: ScalarAlu2Op, src1: u8) -> Inst {
    Inst::Sop2 {
        op,
        sdst: ScalarDst::ExecLo,
        src0: s(2),
        src1: s(src1),
    }
}

fn vop1(op: VectorAlu1Op) -> Inst {
    Inst::Vop1 {
        op,
        vdst: 5,
        src0: v(1),
    }
}

fn vop2(op: VectorAlu2Op) -> Inst {
    Inst::Vop2 {
        op,
        vdst: 5,
        src0: v(1),
        vsrc1: 2,
    }
}

fn global(op: GlobalMemOp, vdst: u8, vdata: u8) -> Inst {
    Inst::Global {
        op,
        vdst,
        vaddr: 3,
        vdata,
        saddr: None,
        offset: 0,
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

fn golden_cases() -> Vec<(&'static str, Vec<u32>, Inst)> {
    use ScalarDst::{ExecHi, ExecLo, Null};
    let sgpr = ScalarDst::Sgpr;
    let mut cases: Vec<(&'static str, Vec<u32>, Inst)> = vec![
        // ---------------- SMEM ----------------
        (
            "s_load_dword s5, s[2:3], s0",
            vec![0xF400_0141, 0x0000_0000],
            smem(SmemOp::LoadDword, sgpr(5), 2, Some(s(0)), 0),
        ),
        (
            "s_load_dword s5, s[2:3], 0x1234 glc dlc",
            vec![0xF401_4141, 0xFA00_1234],
            Inst::Smem {
                op: SmemOp::LoadDword,
                sdst: sgpr(5),
                sbase: 2,
                soffset: None,
                offset: 0x1234,
                glc: true,
                dlc: true,
            },
        ),
        (
            "s_load_dwordx2 s[10:11], s[2:3], s0",
            vec![0xF404_0281, 0],
            smem(SmemOp::LoadDwordx2, sgpr(10), 2, Some(s(0)), 0),
        ),
        (
            "s_load_dwordx4 s[20:23], s[2:3], s0",
            vec![0xF408_0501, 0],
            smem(SmemOp::LoadDwordx4, sgpr(20), 2, Some(s(0)), 0),
        ),
        (
            "s_load_dwordx8 null, s[2:3], s0",
            vec![0xF40C_1F41, 0],
            smem(SmemOp::LoadDwordx8, Null, 2, Some(s(0)), 0),
        ),
        (
            "s_load_dwordx16 null, s[2:3], s0",
            vec![0xF410_1F41, 0],
            smem(SmemOp::LoadDwordx16, Null, 2, Some(s(0)), 0),
        ),
        (
            "s_buffer_load_dword s5, s[4:7], s0",
            vec![0xF420_0142, 0],
            smem(SmemOp::BufferLoadDword, sgpr(5), 4, Some(s(0)), 0),
        ),
        (
            "s_buffer_load_dwordx2 s[100:101], s[4:7], s0",
            vec![0xF424_1902, 0],
            smem(SmemOp::BufferLoadDwordx2, sgpr(100), 4, Some(s(0)), 0),
        ),
        (
            "s_buffer_load_dwordx4 s[20:23], s[4:7], 0x0",
            vec![0xF428_0502, 0xFA00_0000],
            smem(SmemOp::BufferLoadDwordx4, sgpr(20), 4, None, 0),
        ),
        (
            "s_buffer_load_dwordx8 s[20:27], s[4:7], 0x0",
            vec![0xF42C_0502, 0xFA00_0000],
            smem(SmemOp::BufferLoadDwordx8, sgpr(20), 4, None, 0),
        ),
        (
            "s_buffer_load_dwordx16 s[20:35], s[4:7], 0x0",
            vec![0xF430_0502, 0xFA00_0000],
            smem(SmemOp::BufferLoadDwordx16, sgpr(20), 4, None, 0),
        ),
        (
            "s_load_dword s5, s[2:3], s0 glc",
            vec![0xF401_0141, 0],
            Inst::Smem {
                op: SmemOp::LoadDword,
                sdst: sgpr(5),
                sbase: 2,
                soffset: Some(s(0)),
                offset: 0,
                glc: true,
                dlc: false,
            },
        ),
        // ---------------- MUBUF ----------------
        (
            "buffer_load_dword v5, off, s[8:11], s3 offset:4095",
            vec![0xE030_0FFF, 0x0302_0500],
            mubuf(MubufOp::LoadDword, 5, 8, 3),
        ),
        (
            "buffer_load_dword v5, v0, s[8:11], s3 offen offset:4095",
            vec![0xE030_1FFF, 0x0302_0500],
            Inst::Mubuf {
                op: MubufOp::LoadDword,
                vdata: 5,
                vaddr: 0,
                srsrc: 8,
                soffset: Some(s(3)),
                offset: 4095,
                offen: true,
                idxen: false,
                glc: false,
                slc: false,
                dlc: false,
                tfe: false,
            },
        ),
        (
            "buffer_load_dword v5, v0, s[8:11], s3 idxen offset:4095",
            vec![0xE030_2FFF, 0x0302_0500],
            Inst::Mubuf {
                op: MubufOp::LoadDword,
                vdata: 5,
                vaddr: 0,
                srsrc: 8,
                soffset: Some(s(3)),
                offset: 4095,
                offen: false,
                idxen: true,
                glc: false,
                slc: false,
                dlc: false,
                tfe: false,
            },
        ),
        (
            "buffer_load_dword ... glc",
            vec![0xE030_4FFF, 0x0302_0500],
            Inst::Mubuf {
                op: MubufOp::LoadDword,
                vdata: 5,
                vaddr: 0,
                srsrc: 8,
                soffset: Some(s(3)),
                offset: 4095,
                offen: false,
                idxen: false,
                glc: true,
                slc: false,
                dlc: false,
                tfe: false,
            },
        ),
        (
            "buffer_load_dword ... slc",
            vec![0xE030_0FFF, 0x0342_0500],
            Inst::Mubuf {
                op: MubufOp::LoadDword,
                vdata: 5,
                vaddr: 0,
                srsrc: 8,
                soffset: Some(s(3)),
                offset: 4095,
                offen: false,
                idxen: false,
                glc: false,
                slc: true,
                dlc: false,
                tfe: false,
            },
        ),
        (
            "buffer_load_dword ... dlc",
            vec![0xE030_8FFF, 0x0302_0500],
            Inst::Mubuf {
                op: MubufOp::LoadDword,
                vdata: 5,
                vaddr: 0,
                srsrc: 8,
                soffset: Some(s(3)),
                offset: 4095,
                offen: false,
                idxen: false,
                glc: false,
                slc: false,
                dlc: true,
                tfe: false,
            },
        ),
        (
            "buffer_load_dwordx2",
            vec![0xE034_0FFF, 0x0302_0500],
            mubuf(MubufOp::LoadDwordx2, 5, 8, 3),
        ),
        (
            "buffer_load_dwordx3",
            vec![0xE03C_0FFF, 0x0302_0500],
            mubuf(MubufOp::LoadDwordx3, 5, 8, 3),
        ),
        (
            "buffer_load_dwordx4",
            vec![0xE038_0FFF, 0x0302_0500],
            mubuf(MubufOp::LoadDwordx4, 5, 8, 3),
        ),
        (
            "buffer_store_dword v1, off, s[12:15], s4",
            vec![0xE070_0FFF, 0x0403_0100],
            mubuf(MubufOp::StoreDword, 1, 12, 4),
        ),
        (
            "buffer_store_dwordx2",
            vec![0xE074_0FFF, 0x0403_0100],
            mubuf(MubufOp::StoreDwordx2, 1, 12, 4),
        ),
        (
            "buffer_store_dwordx3",
            vec![0xE07C_0FFF, 0x0403_0100],
            mubuf(MubufOp::StoreDwordx3, 1, 12, 4),
        ),
        (
            "buffer_store_dwordx4",
            vec![0xE078_0FFF, 0x0403_0100],
            mubuf(MubufOp::StoreDwordx4, 1, 12, 4),
        ),
        // ---------------- EXP ----------------
        (
            "exp mrt0 v0, v0, v0, v0",
            vec![0xF800_000F, 0],
            exp(ExpTarget::Mrt(0), 0xF, [0; 4], false, false, false),
        ),
        (
            "exp mrtz",
            vec![0xF800_008F, 0],
            exp(ExpTarget::MrtZ, 0xF, [0; 4], false, false, false),
        ),
        (
            "exp null",
            vec![0xF800_009F, 0],
            exp(ExpTarget::Null, 0xF, [0; 4], false, false, false),
        ),
        (
            "exp pos0",
            vec![0xF800_00CF, 0],
            exp(ExpTarget::Pos(0), 0xF, [0; 4], false, false, false),
        ),
        (
            "exp param0",
            vec![0xF800_020F, 0],
            exp(ExpTarget::Param(0), 0xF, [0; 4], false, false, false),
        ),
        (
            "exp mrt0 done",
            vec![0xF800_080F, 0],
            exp(ExpTarget::Mrt(0), 0xF, [0; 4], false, true, false),
        ),
        (
            "exp prim done",
            vec![0xF800_094F, 0],
            exp(ExpTarget::Prim, 0xF, [0; 4], false, true, false),
        ),
        (
            "exp mrt0 compr",
            vec![0xF800_040F, 0],
            exp(ExpTarget::Mrt(0), 0xF, [0; 4], true, false, false),
        ),
        (
            "exp mrt0 vm",
            vec![0xF800_100F, 0],
            exp(ExpTarget::Mrt(0), 0xF, [0; 4], false, false, true),
        ),
        (
            "exp pos4, v4, v3, v2, v1",
            vec![0xF800_010F, 0x0102_0304],
            exp(ExpTarget::Pos(4), 0xF, [4, 3, 2, 1], false, false, false),
        ),
        (
            "exp prim, v1, off, off, off",
            vec![0xF800_0141, 0x0000_0001],
            exp(ExpTarget::Prim, 0x1, [1, 0, 0, 0], false, false, false),
        ),
        // ---------------- VINTRP ----------------
        (
            "v_interp_p1_f32 v1, v0, attr0.x",
            vec![0xC804_0000],
            Inst::Vintrp {
                op: InterpOp::P1F32,
                vdst: 1,
                vsrc: 0,
                attr: 0,
                attrchan: 0,
            },
        ),
        (
            "v_interp_p1_f32 v10, v0, attr32.w",
            vec![0xC828_8300],
            Inst::Vintrp {
                op: InterpOp::P1F32,
                vdst: 10,
                vsrc: 0,
                attr: 32,
                attrchan: 3,
            },
        ),
        (
            "v_interp_p2_f32 v2, v1, attr0.x",
            vec![0xC809_0001],
            Inst::Vintrp {
                op: InterpOp::P2F32,
                vdst: 2,
                vsrc: 1,
                attr: 0,
                attrchan: 0,
            },
        ),
        (
            "v_interp_mov_f32 v1, p20, attr0.x",
            vec![0xC806_0001],
            Inst::Vintrp {
                op: InterpOp::MovF32,
                vdst: 1,
                vsrc: 1,
                attr: 0,
                attrchan: 0,
            },
        ),
        // ---------------- VOP3 (VOP2/VOP1 forms) ----------------
        (
            "v_add_f32_e64 v5, v1, v2 clamp",
            vec![0xD503_8005, 0x0202_0501],
            vop3_vop2(VectorAlu2Op::AddF32, Operand::InlineInt(0), true, 0),
        ),
        (
            "v_add_f32_e64 v5, |v1|, v2",
            vec![0xD503_0105, 0x0202_0501],
            vop3_vop2(VectorAlu2Op::AddF32, Operand::InlineInt(0), false, 1),
        ),
        (
            "v_min_i32_e64 v5, v1, v2",
            vec![0xD511_0005, 0x0202_0501],
            vop3_vop2(VectorAlu2Op::MinI32, Operand::InlineInt(0), false, 0),
        ),
        (
            "v_add_nc_u32_e64 v5, v1, v2",
            vec![0xD525_0005, 0x0202_0501],
            vop3_vop2(VectorAlu2Op::AddNcU32, Operand::InlineInt(0), false, 0),
        ),
        (
            "v_fmac_f32_e64 v5, v1, v2",
            vec![0xD52B_0005, 0x0202_0501],
            vop3_vop2(VectorAlu2Op::FmacF32, v(5), false, 0),
        ),
        (
            "v_cndmask_b32_e64 v5, v1, v2, s[6:7]",
            vec![0xD501_0005, 0x001A_0501],
            vop3_vop2(VectorAlu2Op::CndmaskB32, s(6), false, 0),
        ),
        (
            "v_mov_b32_e64 v5, v1",
            vec![0xD581_0005, 0x0201_0101],
            Inst::Vop3Vop1 {
                op: VectorAlu1Op::MovB32,
                vdst: 5,
                src0: v(1),
                clamp: false,
                abs: false,
                neg: false,
            },
        ),
        (
            "v_floor_f32_e64 v5, v1 clamp",
            vec![0xD5A4_8005, 0x0201_0101],
            Inst::Vop3Vop1 {
                op: VectorAlu1Op::FloorF32,
                vdst: 5,
                src0: v(1),
                clamp: true,
                abs: false,
                neg: false,
            },
        ),
        (
            "v_floor_f32_e64 v5, -1",
            vec![0xD5A4_0005, 0x0201_00C1],
            Inst::Vop3Vop1 {
                op: VectorAlu1Op::FloorF32,
                vdst: 5,
                src0: Operand::InlineInt(-1),
                clamp: false,
                abs: false,
                neg: false,
            },
        ),
        // ---------------- VOP3B carry ops ----------------
        (
            "v_add_co_u32 v5, s[0:1], v1, v2",
            vec![0xD70F_0005, 0x0202_0501],
            carry(VectorCarryOp::AddCoU32, 0, None),
        ),
        (
            "v_sub_co_u32 v5, s[0:1], v1, v2",
            vec![0xD710_0005, 0x0202_0501],
            carry(VectorCarryOp::SubCoU32, 0, None),
        ),
        (
            "v_subrev_co_u32 v5, s[0:1], v1, v2",
            vec![0xD719_0005, 0x0202_0501],
            carry(VectorCarryOp::SubrevCoU32, 0, None),
        ),
        (
            "v_add_co_ci_u32_e64 v5, s[12:13], v1, v2, s[6:7]",
            vec![0xD528_0C05, 0x001A_0501],
            carry(VectorCarryOp::AddCoCiU32, 12, Some(s(6))),
        ),
        (
            "v_sub_co_ci_u32_e64 v5, s[12:13], v1, v2, s[6:7]",
            vec![0xD529_0C05, 0x001A_0501],
            carry(VectorCarryOp::SubCoCiU32, 12, Some(s(6))),
        ),
        (
            "v_subrev_co_ci_u32_e64 v5, s[12:13], v1, v2, s[6:7]",
            vec![0xD52A_0C05, 0x001A_0501],
            carry(VectorCarryOp::SubrevCoCiU32, 12, Some(s(6))),
        ),
        (
            "v_add_co_ci_u32_e32 v5, vcc, v1, v2, vcc",
            vec![0x500A_0501],
            Inst::VopCarry {
                op: VectorCarryOp::AddCoCiU32,
                vdst: 5,
                sdst: ScalarDst::VccLo,
                src0: v(1),
                src1: v(2),
                carry_in: Some(Operand::VccLo),
            },
        ),
        // ---------------- VOP3-only extended ALU ----------------
        (
            "v_bfe_u32 v5, v1, v2, v3",
            vec![0xD548_0005, 0x040E_0501],
            vop3(VectorAlu3Op::BfeU32, v(3)),
        ),
        (
            "v_bfe_i32 v5, v1, v2, v3",
            vec![0xD549_0005, 0x040E_0501],
            vop3(VectorAlu3Op::BfeI32, v(3)),
        ),
        (
            "v_bfi_b32 v5, v1, v2, v3",
            vec![0xD54A_0005, 0x040E_0501],
            vop3(VectorAlu3Op::BfiB32, v(3)),
        ),
        (
            "v_alignbit_b32 v5, v1, v2, v3",
            vec![0xD54E_0005, 0x040E_0501],
            vop3(VectorAlu3Op::AlignbitB32, v(3)),
        ),
        (
            "v_alignbyte_b32 v5, v1, v2, v3",
            vec![0xD54F_0005, 0x040E_0501],
            vop3(VectorAlu3Op::AlignbyteB32, v(3)),
        ),
        (
            "v_mul_hi_u32 v5, v1, v2",
            vec![0xD56A_0005, 0x0202_0501],
            vop3(VectorAlu3Op::MulHiU32, Operand::InlineInt(0)),
        ),
        (
            "v_mul_hi_i32 v5, v1, v2",
            vec![0xD56C_0005, 0x0202_0501],
            vop3(VectorAlu3Op::MulHiI32, Operand::InlineInt(0)),
        ),
        (
            "v_add3_u32 v5, v1, v2, v3",
            vec![0xD76D_0005, 0x040E_0501],
            vop3(VectorAlu3Op::Add3U32, v(3)),
        ),
        (
            "v_lshl_or_b32 v5, v1, v2, v3",
            vec![0xD76F_0005, 0x040E_0501],
            vop3(VectorAlu3Op::LshlOrB32, v(3)),
        ),
        (
            "v_and_or_b32 v5, v1, v2, v3",
            vec![0xD771_0005, 0x040E_0501],
            vop3(VectorAlu3Op::AndOrB32, v(3)),
        ),
        (
            "v_or3_b32 v5, v1, v2, v3",
            vec![0xD772_0005, 0x040E_0501],
            vop3(VectorAlu3Op::Or3B32, v(3)),
        ),
        (
            "v_perm_b32 v5, v1, v2, v3",
            vec![0xD744_0005, 0x040E_0501],
            vop3(VectorAlu3Op::PermB32, v(3)),
        ),
        (
            "v_permlane16_b32 v5, v1, s2, s3",
            vec![0xD777_0005, 0x000C_0501],
            Inst::Permlane {
                op: PermlaneOp::Permlane16B32,
                vdst: 5,
                src0: v(1),
                src1: s(2),
                src2: s(3),
                fi: false,
                bound_ctrl: false,
            },
        ),
        (
            "v_permlanex16_b32 v5, v1, s2, s3",
            vec![0xD778_0005, 0x000C_0501],
            Inst::Permlane {
                op: PermlaneOp::Permlanex16B32,
                vdst: 5,
                src0: v(1),
                src1: s(2),
                src2: s(3),
                fi: false,
                bound_ctrl: false,
            },
        ),
        // ---------------- extended VOP1 / VOP2 (e32) ----------------
        (
            "v_nop",
            vec![0x7E00_0000],
            Inst::Vop1 {
                op: VectorAlu1Op::Nop,
                vdst: 0,
                src0: s(0),
            },
        ),
        (
            "v_cvt_f16_f32 v5, v1",
            vec![0x7E0A_1501],
            vop1(VectorAlu1Op::CvtF16F32),
        ),
        (
            "v_cvt_f32_f16 v5, v1",
            vec![0x7E0A_1701],
            vop1(VectorAlu1Op::CvtF32F16),
        ),
        (
            "v_cvt_f32_ubyte0 v5, v1",
            vec![0x7E0A_2301],
            vop1(VectorAlu1Op::CvtF32Ubyte0),
        ),
        (
            "v_cvt_f32_ubyte1 v5, v1",
            vec![0x7E0A_2501],
            vop1(VectorAlu1Op::CvtF32Ubyte1),
        ),
        (
            "v_cvt_f32_ubyte2 v5, v1",
            vec![0x7E0A_2701],
            vop1(VectorAlu1Op::CvtF32Ubyte2),
        ),
        (
            "v_cvt_f32_ubyte3 v5, v1",
            vec![0x7E0A_2901],
            vop1(VectorAlu1Op::CvtF32Ubyte3),
        ),
        (
            "v_fract_f32 v5, v1",
            vec![0x7E0A_4101],
            vop1(VectorAlu1Op::FractF32),
        ),
        (
            "v_trunc_f32 v5, v1",
            vec![0x7E0A_4301],
            vop1(VectorAlu1Op::TruncF32),
        ),
        (
            "v_ceil_f32 v5, v1",
            vec![0x7E0A_4501],
            vop1(VectorAlu1Op::CeilF32),
        ),
        (
            "v_rndne_f32 v5, v1",
            vec![0x7E0A_4701],
            vop1(VectorAlu1Op::RndneF32),
        ),
        (
            "v_floor_f32 v5, v1",
            vec![0x7E0A_4901],
            vop1(VectorAlu1Op::FloorF32),
        ),
        (
            "v_exp_f32 v5, v1",
            vec![0x7E0A_4B01],
            vop1(VectorAlu1Op::ExpF32),
        ),
        (
            "v_log_f32 v5, v1",
            vec![0x7E0A_4F01],
            vop1(VectorAlu1Op::LogF32),
        ),
        (
            "v_rsq_f32 v5, v1",
            vec![0x7E0A_5D01],
            vop1(VectorAlu1Op::RsqF32),
        ),
        (
            "v_sin_f32 v5, v1",
            vec![0x7E0A_6B01],
            vop1(VectorAlu1Op::SinF32),
        ),
        (
            "v_cos_f32 v5, v1",
            vec![0x7E0A_6D01],
            vop1(VectorAlu1Op::CosF32),
        ),
        (
            "v_not_b32 v5, v1",
            vec![0x7E0A_6F01],
            vop1(VectorAlu1Op::NotB32),
        ),
        (
            "v_bfrev_b32 v5, v1",
            vec![0x7E0A_7101],
            vop1(VectorAlu1Op::BfrevB32),
        ),
        (
            "v_ffbh_u32 v5, v1",
            vec![0x7E0A_7301],
            vop1(VectorAlu1Op::FfbhU32),
        ),
        (
            "v_ffbl_b32 v5, v1",
            vec![0x7E0A_7501],
            vop1(VectorAlu1Op::FfblB32),
        ),
        (
            "v_subrev_f32 v5, v1, v2",
            vec![0x0A0A_0501],
            vop2(VectorAlu2Op::SubrevF32),
        ),
        (
            "v_mul_legacy_f32 v5, v1, v2",
            vec![0x0E0A_0501],
            vop2(VectorAlu2Op::MulLegacyF32),
        ),
        (
            "v_mul_i32_i24 v5, v1, v2",
            vec![0x120A_0501],
            vop2(VectorAlu2Op::MulI32I24),
        ),
        (
            "v_mul_u32_u24 v5, v1, v2",
            vec![0x160A_0501],
            vop2(VectorAlu2Op::MulU32U24),
        ),
        (
            "v_min_i32 v5, v1, v2",
            vec![0x220A_0501],
            vop2(VectorAlu2Op::MinI32),
        ),
        (
            "v_max_i32 v5, v1, v2",
            vec![0x240A_0501],
            vop2(VectorAlu2Op::MaxI32),
        ),
        (
            "v_min_u32 v5, v1, v2",
            vec![0x260A_0501],
            vop2(VectorAlu2Op::MinU32),
        ),
        (
            "v_max_u32 v5, v1, v2",
            vec![0x280A_0501],
            vop2(VectorAlu2Op::MaxU32),
        ),
        (
            "v_subrev_nc_u32 v5, v1, v2",
            vec![0x4E0A_0501],
            vop2(VectorAlu2Op::SubrevNcU32),
        ),
        // ---------------- extended SOP1 ----------------
        (
            "s_abs_i32 exec_hi, s1",
            vec![0xBEFF_3401],
            sop1(ScalarAlu1Op::AbsI32, ExecHi, s(1)),
        ),
        (
            "s_andn2_saveexec_b64 exec, s[2:3]",
            vec![0xBEFE_2702],
            sop1(ScalarAlu1Op::AndN2SaveExecB64, ExecLo, s(2)),
        ),
        (
            "s_xor_saveexec_b64 exec, s[2:3]",
            vec![0xBEFE_2602],
            sop1(ScalarAlu1Op::XorSaveExecB64, ExecLo, s(2)),
        ),
        (
            "s_bcnt1_i32_b32 exec_hi, s1",
            vec![0xBEFF_0F01],
            sop1(ScalarAlu1Op::Bcnt1I32B32, ExecHi, s(1)),
        ),
        (
            "s_brev_b32 exec_hi, s1",
            vec![0xBEFF_0B01],
            sop1(ScalarAlu1Op::BrevB32, ExecHi, s(1)),
        ),
        (
            "s_cmov_b32 exec_hi, s1",
            vec![0xBEFF_0501],
            sop1(ScalarAlu1Op::CmovB32, ExecHi, s(1)),
        ),
        (
            "s_cmov_b64 exec, s[2:3]",
            vec![0xBEFE_0602],
            sop1(ScalarAlu1Op::CmovB64, ExecLo, s(2)),
        ),
        (
            "s_ff1_i32_b32 exec_hi, s1",
            vec![0xBEFF_1301],
            sop1(ScalarAlu1Op::Ff1I32B32, ExecHi, s(1)),
        ),
        (
            "s_ff1_i32_b64 exec_hi, s[2:3]",
            vec![0xBEFF_1402],
            sop1(ScalarAlu1Op::Ff1I32B64, ExecHi, s(2)),
        ),
        (
            "s_flbit_i32_b32 exec_hi, s1",
            vec![0xBEFF_1501],
            sop1(ScalarAlu1Op::FlbitI32B32, ExecHi, s(1)),
        ),
        (
            "s_not_b32 exec_hi, s1",
            vec![0xBEFF_0701],
            sop1(ScalarAlu1Op::NotB32, ExecHi, s(1)),
        ),
        (
            "s_sext_i32_i16 exec_hi, s1",
            vec![0xBEFF_1A01],
            sop1(ScalarAlu1Op::SextI32I16, ExecHi, s(1)),
        ),
        (
            "s_getpc_b64 exec",
            vec![0xBEFE_1F00],
            sop1(ScalarAlu1Op::GetPcB64, ExecLo, Operand::InlineInt(0)),
        ),
        (
            "s_setpc_b64 s[0:1]",
            vec![0xBE80_2000],
            sop1(ScalarAlu1Op::SetPcB64, Null, s(0)),
        ),
        (
            "s_swappc_b64 s[0:1], s[102:103]",
            vec![0xBE80_2166],
            sop1(ScalarAlu1Op::SwapPcB64, sgpr(0), s(102)),
        ),
        // ---------------- extended SOP2 ----------------
        (
            "s_subb_u32 exec_hi, s1, s2",
            vec![0x82FF_0201],
            sop2_32(ScalarAlu2Op::SubbU32, ExecHi),
        ),
        (
            "s_min_i32 exec_hi, s1, s2",
            vec![0x837F_0201],
            sop2_32(ScalarAlu2Op::MinI32, ExecHi),
        ),
        (
            "s_min_u32 exec_hi, s1, s2",
            vec![0x83FF_0201],
            sop2_32(ScalarAlu2Op::MinU32, ExecHi),
        ),
        (
            "s_max_i32 exec_hi, s1, s2",
            vec![0x847F_0201],
            sop2_32(ScalarAlu2Op::MaxI32, ExecHi),
        ),
        (
            "s_max_u32 exec_hi, s1, s2",
            vec![0x84FF_0201],
            sop2_32(ScalarAlu2Op::MaxU32, ExecHi),
        ),
        (
            "s_andn2_b32 exec_hi, s1, s2",
            vec![0x8A7F_0201],
            sop2_32(ScalarAlu2Op::Andn2B32, ExecHi),
        ),
        (
            "s_orn2_b32 exec_hi, s1, s2",
            vec![0x8B7F_0201],
            sop2_32(ScalarAlu2Op::Orn2B32, ExecHi),
        ),
        (
            "s_bfm_b32 exec_hi, s1, s2",
            vec![0x927F_0201],
            sop2_32(ScalarAlu2Op::BfmB32, ExecHi),
        ),
        (
            "s_bfe_u32 exec_hi, s1, s2",
            vec![0x93FF_0201],
            sop2_32(ScalarAlu2Op::BfeU32, ExecHi),
        ),
        (
            "s_bfe_i32 exec_hi, s1, s2",
            vec![0x947F_0201],
            sop2_32(ScalarAlu2Op::BfeI32, ExecHi),
        ),
        (
            "s_mul_hi_u32 exec_hi, s1, s2",
            vec![0x9AFF_0201],
            sop2_32(ScalarAlu2Op::MulHiU32, ExecHi),
        ),
        (
            "s_mul_hi_i32 exec_hi, s1, s2",
            vec![0x9B7F_0201],
            sop2_32(ScalarAlu2Op::MulHiI32, ExecHi),
        ),
        (
            "s_andn2_b64 exec, s[2:3], s[4:5]",
            vec![0x8AFE_0402],
            sop2_64(ScalarAlu2Op::Andn2B64, 4),
        ),
        (
            "s_orn2_b64 exec, s[2:3], s[4:5]",
            vec![0x8BFE_0402],
            sop2_64(ScalarAlu2Op::Orn2B64, 4),
        ),
        (
            "s_nand_b64 exec, s[2:3], s[4:5]",
            vec![0x8CFE_0402],
            sop2_64(ScalarAlu2Op::NandB64, 4),
        ),
        (
            "s_nor_b64 exec, s[2:3], s[4:5]",
            vec![0x8DFE_0402],
            sop2_64(ScalarAlu2Op::NorB64, 4),
        ),
        (
            "s_xnor_b64 exec, s[2:3], s[4:5]",
            vec![0x8EFE_0402],
            sop2_64(ScalarAlu2Op::XnorB64, 4),
        ),
        (
            "s_lshl_b64 exec, s[2:3], s4",
            vec![0x8FFE_0402],
            sop2_64(ScalarAlu2Op::LshlB64, 4),
        ),
        (
            "s_lshr_b64 exec, s[2:3], s4",
            vec![0x90FE_0402],
            sop2_64(ScalarAlu2Op::LshrB64, 4),
        ),
        (
            "s_ashr_i64 exec, s[2:3], s4",
            vec![0x91FE_0402],
            sop2_64(ScalarAlu2Op::AshrI64, 4),
        ),
        // ---------------- extended SOPK / SOPP ----------------
        (
            "s_cmovk_i32 exec_hi, 0x1234",
            vec![0xB17F_1234],
            Inst::Sopk {
                op: ScalarKOp::CmovkI32,
                sdst: ExecHi,
                simm16: 0x1234,
            },
        ),
        (
            "s_addk_i32 exec_hi, 0x1234",
            vec![0xB7FF_1234],
            Inst::Sopk {
                op: ScalarKOp::AddkI32,
                sdst: ExecHi,
                simm16: 0x1234,
            },
        ),
        (
            "s_mulk_i32 exec_hi, 0x1234",
            vec![0xB87F_1234],
            Inst::Sopk {
                op: ScalarKOp::MulkI32,
                sdst: ExecHi,
                simm16: 0x1234,
            },
        ),
        (
            "s_waitcnt_vscnt exec_hi, 0x1234",
            vec![0xBBFF_1234],
            Inst::Sopk {
                op: ScalarKOp::WaitcntVscnt,
                sdst: ExecHi,
                simm16: 0x1234,
            },
        ),
        (
            "s_waitcnt_vmcnt exec_hi, 0x1234",
            vec![0xBC7F_1234],
            Inst::Sopk {
                op: ScalarKOp::WaitcntVmcnt,
                sdst: ExecHi,
                simm16: 0x1234,
            },
        ),
        (
            "s_waitcnt_lgkmcnt exec_hi, 0x1234",
            vec![0xBD7F_1234],
            Inst::Sopk {
                op: ScalarKOp::WaitcntLgkmcnt,
                sdst: ExecHi,
                simm16: 0x1234,
            },
        ),
        (
            "s_clause 0x0",
            vec![0xBFA1_0000],
            Inst::SoppHint {
                op: SoppHintOp::Clause,
                simm16: 0,
            },
        ),
        (
            "s_inst_prefetch 0x0",
            vec![0xBFA0_0000],
            Inst::SoppHint {
                op: SoppHintOp::InstPrefetch,
                simm16: 0,
            },
        ),
        (
            "s_waitcnt_depctr 0",
            vec![0xBFA3_0000],
            Inst::SoppHint {
                op: SoppHintOp::WaitcntDepctr,
                simm16: 0,
            },
        ),
        (
            "s_setprio 0x0",
            vec![0xBF8F_0000],
            Inst::SoppHint {
                op: SoppHintOp::SetPrio,
                simm16: 0,
            },
        ),
        (
            "s_sleep 0x0",
            vec![0xBF8E_0000],
            Inst::SoppHint {
                op: SoppHintOp::Sleep,
                simm16: 0,
            },
        ),
        ("s_code_end", vec![0xBF9F_0000], Inst::CodeEnd),
        // ---------------- GLOBAL sub-dword / x3 ----------------
        (
            "global_load_ubyte v1, v[3:4], off",
            vec![0xDC20_8000, 0x017D_0003],
            global(GlobalMemOp::LoadUbyte, 1, 0),
        ),
        (
            "global_load_sbyte v1, v[3:4], off",
            vec![0xDC24_8000, 0x017D_0003],
            global(GlobalMemOp::LoadSbyte, 1, 0),
        ),
        (
            "global_load_ushort v1, v[3:4], off",
            vec![0xDC28_8000, 0x017D_0003],
            global(GlobalMemOp::LoadUshort, 1, 0),
        ),
        (
            "global_load_sshort v1, v[3:4], off",
            vec![0xDC2C_8000, 0x017D_0003],
            global(GlobalMemOp::LoadSshort, 1, 0),
        ),
        (
            "global_load_dwordx3 v[1:3], v[3:4], off",
            vec![0xDC3C_8000, 0x017D_0003],
            global(GlobalMemOp::LoadDwordx3, 1, 0),
        ),
        (
            "global_store_byte v[3:4], v1, off",
            vec![0xDC60_8000, 0x007D_0103],
            global(GlobalMemOp::StoreByte, 0, 1),
        ),
        (
            "global_store_short v[3:4], v1, off",
            vec![0xDC68_8000, 0x007D_0103],
            global(GlobalMemOp::StoreShort, 0, 1),
        ),
        (
            "global_store_dwordx3 v[3:4], v[1:3], off",
            vec![0xDC7C_8000, 0x007D_0103],
            global(GlobalMemOp::StoreDwordx3, 0, 1),
        ),
        // ---------------- DS ----------------
        (
            "ds_add_rtn_u32 v0, v1, v2",
            vec![0xD880_0000, 0x0000_0201],
            Inst::Ds {
                op: DsOp::AddRtnU32,
                vdst: 0,
                addr: 1,
                data0: 2,
                offset0: 0,
                offset1: 0,
            },
        ),
        (
            "ds_swizzle_b32 v255, v1 offset:65535",
            vec![0xD8D4_FFFF, 0xFF00_0001],
            Inst::Ds {
                op: DsOp::SwizzleB32,
                vdst: 255,
                addr: 1,
                data0: 0,
                offset0: 0xFF,
                offset1: 0xFF,
            },
        ),
        (
            "ds_write2_b32 v0, v1, v2",
            vec![0xD838_0000, 0x0002_0100],
            Inst::Ds2 {
                op: Ds2Op::Write2B32,
                vdst: 0,
                addr: 0,
                data0: 1,
                data1: 2,
                offset0: 0,
                offset1: 0,
            },
        ),
        (
            "ds_read2_b32 v[254:255], v1 offset0:127 offset1:255",
            vec![0xD8DC_FF7F, 0xFE00_0001],
            Inst::Ds2 {
                op: Ds2Op::Read2B32,
                vdst: 254,
                addr: 1,
                data0: 0,
                data1: 0,
                offset0: 127,
                offset1: 255,
            },
        ),
    ];

    // ---------------- MIMG (incl. NSA) ----------------
    let mut m = mimg(MimgOp::Load, MimgDim::D1, 0, &[0], 0);
    m.unrm = true;
    cases.push((
        "image_load v[0:3], v0, s[0:7] dmask:0xf dim:1D unorm",
        vec![0xF000_1F00, 0x0000_0000],
        Inst::Mimg(m),
    ));
    let mut m = mimg(MimgOp::Load, MimgDim::D2, 1, &[2, 3, 0, 0, 0], 1);
    m.unrm = true;
    m.srsrc = 4;
    cases.push((
        "image_load v[1:4], [v2, v3], s[4:11] dmask:0xf dim:2D unorm (NSA)",
        vec![0xF000_1F0A, 0x0001_0102, 0x0000_0003],
        Inst::Mimg(m),
    ));
    let mut m = mimg(MimgOp::Load, MimgDim::D3, 0, &[4, 5, 6, 0, 0], 1);
    m.unrm = true;
    m.srsrc = 8;
    cases.push((
        "image_load v[0:3], [v4, v5, v6], s[8:15] dim:3D (NSA)",
        vec![0xF000_1F12, 0x0002_0004, 0x0000_0605],
        Inst::Mimg(m),
    ));
    let mut m = mimg(
        MimgOp::LoadMip,
        MimgDim::D3,
        255,
        &[254, 255, 253, 252, 0],
        1,
    );
    m.dmask = 0x8;
    cases.push((
        "image_load_mip v255, [v254, v255, v253, v252], s[0:7] dmask:0x8 dim:3D",
        vec![0xF004_0812, 0x0000_FFFE, 0x00FC_FDFF],
        Inst::Mimg(m),
    ));
    let mut m = mimg(
        MimgOp::Store,
        MimgDim::D2MsaaArray,
        0,
        &[254, 255, 253, 255, 0],
        1,
    );
    m.srsrc = 96;
    cases.push((
        "image_store v[0:3], [v254, v255, v253, v255], s[96:103] dim:2D_MSAA_ARRAY",
        vec![0xF020_0F3A, 0x0018_00FE, 0x00FF_FDFF],
        Inst::Mimg(m),
    ));
    let mut m = mimg(MimgOp::GetResinfo, MimgDim::D3, 4, &[32], 0);
    m.srsrc = 96;
    cases.push((
        "image_get_resinfo v[4:7], v32, s[96:103] dmask:0xf dim:3D",
        vec![0xF038_0F10, 0x0018_0420],
        Inst::Mimg(m),
    ));
    let sample = |op, dim, addrs: &[u8], nsa| {
        let mut m = mimg(op, dim, 64, addrs, nsa);
        m.dmask = 0x7;
        m.srsrc = 4;
        m.ssamp = 100;
        m
    };
    cases.push((
        "image_sample v[64:66], v32, s[4:11], s[100:103] dmask:0x7 dim:1D",
        vec![0xF080_0700, 0x0321_4020],
        Inst::Mimg(sample(MimgOp::Sample, MimgDim::D1, &[32], 0)),
    ));
    cases.push((
        "image_sample_d v[64:66], [v32, v16, v8] dim:1D",
        vec![0xF088_0702, 0x0321_4020, 0x0000_0810],
        Inst::Mimg(sample(MimgOp::SampleD, MimgDim::D1, &[32, 16, 8, 0, 0], 1)),
    ));
    cases.push((
        "image_sample_l v[64:66], [v32, v16, v8] dim:1D_ARRAY",
        vec![0xF090_0722, 0x0321_4020, 0x0000_0810],
        Inst::Mimg(sample(
            MimgOp::SampleL,
            MimgDim::D1Array,
            &[32, 16, 8, 0, 0],
            1,
        )),
    ));
    cases.push((
        "image_sample_b v[64:66], [v32, v16, v8] dim:1D_ARRAY",
        vec![0xF094_0722, 0x0321_4020, 0x0000_0810],
        Inst::Mimg(sample(
            MimgOp::SampleB,
            MimgDim::D1Array,
            &[32, 16, 8, 0, 0],
            1,
        )),
    ));
    cases.push((
        "image_sample_lz v[64:66], [v32, v16] dim:1D_ARRAY",
        vec![0xF09C_0722, 0x0321_4020, 0x0000_0010],
        Inst::Mimg(sample(
            MimgOp::SampleLz,
            MimgDim::D1Array,
            &[32, 16, 0, 0, 0],
            1,
        )),
    ));
    cases.push((
        "image_sample_c v[64:66], [v32, v16, v0, v2] dim:CUBE",
        vec![0xF0A0_071A, 0x0321_4020, 0x0002_0010],
        Inst::Mimg(sample(
            MimgOp::SampleC,
            MimgDim::Cube,
            &[32, 16, 0, 2, 0],
            1,
        )),
    ));
    cases.push((
        "image_sample_c_lz v[64:66], [v32, v16, v0, v2] dim:3D",
        vec![0xF0BC_0712, 0x0321_4020, 0x0002_0010],
        Inst::Mimg(sample(
            MimgOp::SampleCLz,
            MimgDim::D3,
            &[32, 16, 0, 2, 0],
            1,
        )),
    ));
    let mut m = sample(MimgOp::Gather4, MimgDim::D1, &[32], 0);
    m.dmask = 0x1;
    cases.push((
        "image_gather4 v[64:67], v32, s[4:11], s[100:103] dmask:0x1 dim:1D",
        vec![0xF100_0100, 0x0321_4020],
        Inst::Mimg(m),
    ));
    let mut m = mimg(MimgOp::Load, MimgDim::D1, 0, &[255], 0);
    m.dmask = 0x6;
    m.d16 = true;
    cases.push((
        "image_load v0, v255, s[0:7] dmask:0x6 dim:1D d16",
        vec![0xF000_0600, 0x8000_00FF],
        Inst::Mimg(m),
    ));
    let mut m = mimg(MimgOp::Load, MimgDim::D2, 1, &[1], 0);
    m.dmask = 0x1;
    m.srsrc = 16;
    m.a16 = true;
    m.tfe = true;
    cases.push((
        "image_load v[1:2], v1, s[16:23] dmask:0x1 dim:2D a16 tfe",
        vec![0xF001_0108, 0x4004_0101],
        Inst::Mimg(m),
    ));
    let bvh = |op, vaddr: &[u8], nsa, a16| {
        let mut m = mimg(op, MimgDim::D1, 39, vaddr, nsa);
        m.unrm = true;
        m.r128 = true;
        m.srsrc = 12;
        m.a16 = a16;
        m
    };
    cases.push((
        "image_bvh64_intersect_ray v[39:42], [12 x NSA], s[12:15]",
        vec![
            0xF19C_9F07,
            0x0003_2732,
            0x1011_172E,
            0x1314_150F,
            0x002A_2825,
        ],
        Inst::Mimg(bvh(
            MimgOp::Bvh64IntersectRay,
            &[50, 46, 23, 17, 16, 15, 21, 20, 19, 37, 40, 42, 0],
            3,
            false,
        )),
    ));
    cases.push((
        "image_bvh_intersect_ray v[39:42], [11 x NSA], s[12:15]",
        vec![
            0xF198_9F07,
            0x0003_2732,
            0x1011_172E,
            0x1314_150F,
            0x0000_2825,
        ],
        Inst::Mimg(bvh(
            MimgOp::BvhIntersectRay,
            &[50, 46, 23, 17, 16, 15, 21, 20, 19, 37, 40, 0, 0],
            3,
            false,
        )),
    ));
    let mut m = bvh(MimgOp::Bvh64IntersectRay, &[9], 0, true);
    m.vdata = 4;
    m.srsrc = 4;
    cases.push((
        "image_bvh64_intersect_ray v[4:7], v[9:17], s[4:7] a16",
        vec![0xF19C_9F01, 0x4001_0409],
        Inst::Mimg(m),
    ));
    cases.push((
        "image_bvh64_intersect_ray v[4:7], v[9:20], s[4:7] (M1 convention form)",
        vec![0xF19C_9F01, 0x0001_0409],
        Inst::ImageBvh64IntersectRay {
            vdst: 4,
            vaddr: 9,
            srsrc: 1,
        },
    ));
    cases
}

#[test]
fn llvm_gfx1030_golden_words_decode_exactly() {
    for (asm, words, expected) in golden_cases() {
        let (inst, len) =
            decode_inst(&words, 0).unwrap_or_else(|e| panic!("`{asm}` failed to decode: {e}"));
        assert_eq!(inst, expected, "`{asm}` decoded to the wrong instruction");
        assert_eq!(len, words.len(), "`{asm}` decoded with the wrong length");
        assert_eq!(
            instruction_dwords(&words, 0),
            Some(words.len()),
            "`{asm}` format-level length mismatch"
        );
    }
}

#[test]
fn encoder_roundtrips_every_golden_instruction() {
    for (asm, _, expected) in golden_cases() {
        let words = encode_inst(&expected);
        let (inst, len) = decode_inst(&words, 0)
            .unwrap_or_else(|e| panic!("re-encoded `{asm}` failed to decode: {e}"));
        assert_eq!(inst, expected, "`{asm}` did not survive encode -> decode");
        assert_eq!(len, words.len());
    }
}

#[test]
fn golden_words_that_are_bit_exact_after_reencoding() {
    // Families whose canonical encoding matches LLVM bit-for-bit.
    let exact = [
        "s_load_dword s5, s[2:3], 0x1234 glc dlc",
        "buffer_store_dwordx3",
        "exp pos4, v4, v3, v2, v1",
        "v_interp_p1_f32 v10, v0, attr32.w",
        "v_cndmask_b32_e64 v5, v1, v2, s[6:7]",
        "v_add_co_ci_u32_e64 v5, s[12:13], v1, v2, s[6:7]",
        "v_add_co_ci_u32_e32 v5, vcc, v1, v2, vcc",
        "v_floor_f32_e64 v5, -1",
        "v_permlanex16_b32 v5, v1, s2, s3",
        "s_setpc_b64 s[0:1]",
        "s_getpc_b64 exec",
        "image_bvh64_intersect_ray v[39:42], [12 x NSA], s[12:15]",
        "image_sample_c v[64:66], [v32, v16, v0, v2] dim:CUBE",
        "ds_read2_b32 v[254:255], v1 offset0:127 offset1:255",
    ];
    for (asm, words, inst) in golden_cases() {
        if exact.contains(&asm) {
            assert_eq!(encode_inst(&inst), words, "`{asm}` is not bit-exact");
        }
    }
}

#[test]
fn mimg_address_and_data_accounting() {
    let find = |name: &str| {
        golden_cases()
            .into_iter()
            .find(|(asm, _, _)| asm.starts_with(name))
            .map(|(_, _, inst)| inst)
            .unwrap()
    };
    let Inst::Mimg(bvh) = find("image_bvh64_intersect_ray v[39:42], [12") else {
        panic!()
    };
    assert_eq!(
        bvh.address_registers(),
        vec![50, 46, 23, 17, 16, 15, 21, 20, 19, 37, 40, 42]
    );
    assert_eq!(bvh.data_dwords(), 4);
    let Inst::Mimg(c) = find("image_sample_c ") else {
        panic!()
    };
    assert_eq!(c.address_registers(), vec![32, 16, 0, 2]);
    assert_eq!(c.data_dwords(), 3);
    let Inst::Mimg(a16) = find("image_load v[1:2], v1") else {
        panic!()
    };
    assert_eq!(a16.address_registers(), vec![1]);
    assert_eq!(a16.data_dwords(), 2);
    let Inst::Mimg(store) = find("image_store ") else {
        panic!()
    };
    assert_eq!(store.address_registers(), vec![254, 255, 253, 255]);
}

#[test]
fn smem_signed_21bit_offset_and_rejections() {
    // soffset = null (0x7D), offset field 0x1FFFFC = -4.
    let (inst, _) = decode_inst(&[0xF400_0141, 0xFA1F_FFFC], 0).unwrap();
    assert!(matches!(
        inst,
        Inst::Smem {
            offset: -4,
            soffset: None,
            ..
        }
    ));
    // VOP3 integer op with a clamp bit must be rejected, not silently ignored.
    assert!(matches!(
        decode_inst(&[0xD56A_8005, 0x0202_0501], 0),
        Err(DecodeError::UnsupportedModifierOp { opcode: 0x16A, .. })
    ));
    // GLOBAL with lds=1 (llvm `global_load_ubyte v2, s[4:5] offset:1024 lds`) is rejected.
    assert!(matches!(
        decode_inst(&[0xDC20_A400, 0x0004_0002], 0),
        Err(DecodeError::UnsupportedModifier { .. })
    ));
}

#[test]
fn census_profiles_mixed_stream_and_resyncs_past_unknown_opcodes() {
    let mut words: Vec<u32> = Vec::new();
    words.extend([0xBFA1_0000]); // s_clause
    words.extend([0xF408_0501, 0x0000_0000]); // s_load_dwordx4
    words.extend([0xBF8C_0000]); // s_waitcnt
    words.extend([0xD70F_0005, 0x0202_0501]); // v_add_co_u32
    words.extend([0xD776_0005, 0x040E_0501]); // VOP3 opcode 0x376 (not modelled by this crate)
    words.extend([0xF088_0702, 0x0321_4020, 0x0000_0810]); // image_sample_d (NSA)
    words.extend([0xBF85_0001]); // s_cbranch_scc1 +1 (skips the early s_endpgm)
    words.extend([0xBF81_0000]); // early-exit s_endpgm (branch target pending)
    words.extend([0xF800_080F, 0x0000_0000]); // exp mrt0 done
    words.extend([0xBF81_0000]); // final s_endpgm
    words.extend([0xBF9F_0000; 4]); // s_code_end padding
    let c = census_program(&words);
    assert_eq!(c.instructions, 9);
    assert_eq!(c.unsupported_instructions, 1);
    assert_eq!(c.unsupported_kinds.get("VOP3 0x376"), Some(&1));
    let first = c.first_unsupported.as_ref().unwrap();
    assert_eq!(first.offset_dwords, 6);
    assert_eq!(first.word, 0xD776_0005);
    assert_eq!(c.family_counts[&InstFamily::Sopp], 5);
    assert_eq!(c.family_counts[&InstFamily::Smem], 1);
    assert_eq!(c.family_counts[&InstFamily::Vop3b], 1);
    assert_eq!(c.family_counts[&InstFamily::Mimg], 1);
    assert_eq!(c.family_counts[&InstFamily::Exp], 1);
    assert_eq!(c.end, CensusEnd::EndPgm { pc_bytes: 15 * 4 });
    assert_eq!(c.dwords_scanned, 16);
    assert!(!c.is_fully_supported());

    // An unassigned opcode of a two-dword encoding (VOP3P 0x7F) still resyncs; truncated
    // streams end in Desync.
    let c = census_program(&[0xCC7F_0000, 0x0000_0000, 0xBF81_0000]);
    assert_eq!(c.unsupported_instructions, 1);
    assert_eq!(c.end, CensusEnd::EndPgm { pc_bytes: 8 });
    let c = census_program(&[0xD548_0005]);
    assert_eq!(c.end, CensusEnd::Desync { offset_dwords: 0 });
    assert_eq!(census_program(&[]).end, CensusEnd::EndOfStream);
}

#[test]
fn decode_program_stops_at_code_end_padding() {
    let prog = decode_program(&[0xBF81_0000, 0xBF9F_0000, 0xFFFF_FFFF]).unwrap();
    assert_eq!(prog.instructions.len(), 1);
}
