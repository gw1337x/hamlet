use crate::enc::RdnaAssembler;
use crate::{
    BranchCond, CmpOp, DsOp, GlobalMemOp, Operand, ScalarAlu1Op, ScalarAlu2Op, ScalarDst,
    VectorAlu1Op, VectorAlu2Op, VectorAlu3Op,
};

/// Output layout per lane for `kernel_wave64_ops` (32 bytes / 8 u32s per lane).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Wave64LaneOutput {
    pub subgroup_size: u32,
    pub mbcnt_lane: u32,
    pub readfirst_lane0: u32,
    pub readlane7: u32,
    pub ballot_popcnt: u32,
    pub lane_id: u32,
    pub wg_x: u32,
    pub magic: u32,
}

/// Ray input layout per lane for `kernel_ray_query_bvh` (32 bytes / 8 f32s per lane).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RayInput {
    pub origin: [f32; 3],
    pub tmin: f32,
    pub dir: [f32; 3],
    pub tmax: f32,
}

/// Ray output layout per lane for `kernel_ray_query_bvh` (32 bytes / 8 u32s per lane).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RayOutput {
    pub hit: u32,
    pub t_bits: u32,
    pub prim_id: u32,
    pub bary_u_bits: u32,
    pub bary_v_bits: u32,
    pub pad: [u32; 3],
}

/// M1.2 Kernel 1: Native Wave64 hardware proof.
///
/// Exercises `SubgroupSize` (`s7`), `v_mbcnt_lo` + `v_mbcnt_hi`, `v_readfirstlane_b32`,
/// `v_readlane_b32(lane=7)`, `v_cmp_lt_u32` (64-bit ballot), and `s_bcnt1_i32_b64`.
/// Writes one `Wave64LaneOutput` (32 bytes) per invocation at `arg1_va` (`s2..s3`).
pub fn kernel_wave64_ops() -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // global_id = v1 = (s6 << 6) + v0
    a.vop2(VectorAlu2Op::LshlrevB32, 1, Operand::InlineInt(6), 0); // dummy overwritten below
    // Actually compute v1 = s6 * 64 + v0 cleanly via v_lshl_add_u32(v1, s6, 6, v0)
    a.vop3(
        VectorAlu3Op::LshlAddU32,
        1,
        Operand::Sgpr(6),
        Operand::InlineInt(6),
        Operand::Vgpr(0),
    );

    // v2 = lane_val = v0 + 100
    a.vop2(VectorAlu2Op::AddNcU32, 2, Operand::Literal(100), 0);

    // v3 = v_mbcnt_lo_u32_b32(0xFFFFFFFF, 0); v3 = v_mbcnt_hi_u32_b32(0xFFFFFFFF, v3)
    a.vop3(
        VectorAlu3Op::MbcntLoU32B32,
        3,
        Operand::Literal(0xFFFF_FFFF),
        Operand::InlineInt(0),
        Operand::InlineInt(0),
    );
    a.vop3(
        VectorAlu3Op::MbcntHiU32B32,
        3,
        Operand::Literal(0xFFFF_FFFF),
        Operand::Vgpr(3),
        Operand::InlineInt(0),
    );

    // s8 = v_readfirstlane_b32(v2) -> expected 100
    a.vop1(VectorAlu1Op::ReadFirstLaneB32, 8, Operand::Vgpr(2));

    // s9 = v_readlane_b32(v2, 7) -> expected 107
    a.vop3(
        VectorAlu3Op::ReadLaneB32,
        9,
        Operand::Vgpr(2),
        Operand::InlineInt(7),
        Operand::InlineInt(0),
    );

    // vcc = v_cmp_lt_u32(v0, 37)  (Note VOPC checks src0 < vsrc1, so put 37 in v4 and v0 in src0!)
    a.vop1(VectorAlu1Op::MovB32, 4, Operand::Literal(37));
    a.vopc(CmpOp::Lt, false, false, Operand::Vgpr(0), 4);
    // s10 = s_bcnt1_i32_b64(vcc) -> expected 37
    a.sop1(
        ScalarAlu1Op::Bcnt1I32B64,
        ScalarDst::Sgpr(10),
        Operand::VccLo,
    );

    // Byte offset = v5 = v1 << 5 (32 bytes per lane)
    a.vop2(VectorAlu2Op::LshlrevB32, 5, Operand::InlineInt(5), 1);

    // Pack first 4 dwords into v10..v13: [subgroup_size(s7), mbcnt_lane(v3), readfirst(s8), readlane7(s9)]
    a.vop1(VectorAlu1Op::MovB32, 10, Operand::Sgpr(7));
    a.vop1(VectorAlu1Op::MovB32, 11, Operand::Vgpr(3));
    a.vop1(VectorAlu1Op::MovB32, 12, Operand::Sgpr(8));
    a.vop1(VectorAlu1Op::MovB32, 13, Operand::Sgpr(9));
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 5, 10, Some(2), 0);

    // Pack next 4 dwords into v14..v17: [ballot_popcnt(s10), lane_id(v0), wg_x(s6), 0xCAFEBABE]
    a.vop1(VectorAlu1Op::MovB32, 14, Operand::Sgpr(10));
    a.vop1(VectorAlu1Op::MovB32, 15, Operand::Vgpr(0));
    a.vop1(VectorAlu1Op::MovB32, 16, Operand::Sgpr(6));
    a.vop1(VectorAlu1Op::MovB32, 17, Operand::Literal(0xCAFE_BABE));
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 5, 14, Some(2), 16);

    a.s_endpgm();
    a.finish()
}

/// CPU reference oracle for `kernel_divergent_exec`.
pub fn ref_divergent_exec(global_id: u32) -> u32 {
    let lane = global_id & 63;
    let base = if (lane & 1) == 0 {
        (global_id.wrapping_mul(3)).wrapping_add(11)
    } else {
        (global_id.wrapping_mul(5)).wrapping_add(29)
    };
    let iters = (lane & 3) + 1;
    let mut acc = base;
    for k in 0..iters {
        acc = acc.wrapping_add((k + 1) * 7);
    }
    acc
}

/// M1.2 Kernel 2: Divergent EXEC control-flow (`if/else` + lane-dependent loop).
/// Writes `ref_divergent_exec(global_id)` to `arg1_va[global_id * 4]`.
pub fn kernel_divergent_exec() -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // v1 = global_id = (s6 << 6) + v0
    a.vop3(
        VectorAlu3Op::LshlAddU32,
        1,
        Operand::Sgpr(6),
        Operand::InlineInt(6),
        Operand::Vgpr(0),
    );
    // v2 = lane & 1
    a.vop2(VectorAlu2Op::AndB32, 2, Operand::InlineInt(1), 0);
    // v3 = 0
    a.vop1(VectorAlu1Op::MovB32, 3, Operand::InlineInt(0));
    // vcc = (v2 == 0)
    a.vopc(CmpOp::Eq, false, false, Operand::Vgpr(2), 3);

    // Save EXEC into s8..s9 and apply then-mask: s8..s9 = s_and_saveexec_b64(vcc)
    a.sop1(
        ScalarAlu1Op::AndSaveExecB64,
        ScalarDst::Sgpr(8),
        Operand::VccLo,
    );
    a.s_branch(BranchCond::ExecZ, "else_branch");

    // THEN (even lanes): v4 = global_id * 3 + 11
    a.vop3(
        VectorAlu3Op::MulLoU32,
        4,
        Operand::Vgpr(1),
        Operand::InlineInt(3),
        Operand::InlineInt(0),
    );
    a.vop2(VectorAlu2Op::AddNcU32, 4, Operand::InlineInt(11), 4);

    a.label("else_branch");
    // Flip EXEC to else lanes: exec = s8..s9 ^ exec
    a.sop2(
        ScalarAlu2Op::XorB64,
        ScalarDst::ExecLo,
        Operand::Sgpr(8),
        Operand::ExecLo,
    );
    a.s_branch(BranchCond::ExecZ, "merge_if");

    // ELSE (odd lanes): v4 = global_id * 5 + 29
    a.vop3(
        VectorAlu3Op::MulLoU32,
        4,
        Operand::Vgpr(1),
        Operand::InlineInt(5),
        Operand::InlineInt(0),
    );
    a.vop2(VectorAlu2Op::AddNcU32, 4, Operand::InlineInt(29), 4);

    a.label("merge_if");
    // Restore full EXEC: exec = s8..s9 | exec
    a.sop2(
        ScalarAlu2Op::OrB64,
        ScalarDst::ExecLo,
        Operand::Sgpr(8),
        Operand::ExecLo,
    );

    // Lane-dependent counted loop: iters = v5 = (v0 & 3) + 1; k = v6 = 0
    a.vop2(VectorAlu2Op::AndB32, 5, Operand::InlineInt(3), 0);
    a.vop2(VectorAlu2Op::AddNcU32, 5, Operand::InlineInt(1), 5);
    a.vop1(VectorAlu1Op::MovB32, 6, Operand::InlineInt(0));

    // Save full EXEC in s10..s11 before divergent loop
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::Sgpr(10), Operand::ExecLo);

    a.label("loop_head");
    // vcc = (v6 < v5)
    a.vopc(CmpOp::Lt, false, false, Operand::Vgpr(6), 5);
    // exec = exec & vcc
    a.sop2(
        ScalarAlu2Op::AndB64,
        ScalarDst::ExecLo,
        Operand::ExecLo,
        Operand::VccLo,
    );
    a.s_branch(BranchCond::ExecZ, "loop_exit");

    // k += 1; v4 += k * 7
    a.vop2(VectorAlu2Op::AddNcU32, 6, Operand::InlineInt(1), 6);
    a.vop3(
        VectorAlu3Op::MulLoU32,
        7,
        Operand::Vgpr(6),
        Operand::InlineInt(7),
        Operand::InlineInt(0),
    );
    a.vop2(VectorAlu2Op::AddNcU32, 4, Operand::Vgpr(7), 4);
    a.s_branch(BranchCond::Always, "loop_head");

    a.label("loop_exit");
    // Restore EXEC
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(10));

    // Store v4 to arg1_va[global_id * 4]
    a.vop2(VectorAlu2Op::LshlrevB32, 8, Operand::InlineInt(2), 1);
    a.global_mem(GlobalMemOp::StoreDword, 0, 8, 4, Some(2), 0);
    a.s_endpgm();
    a.finish()
}

/// M1.2 Kernel 3: LDS 64-lane tree reduction (`ds_write_b32`, `s_barrier`, `ds_read_b32`).
/// Reads 64 `u32` inputs per workgroup from `arg0_va[global_id * 4]` and writes the
/// workgroup sum to `arg1_va[wg_x * 4]`.
pub fn kernel_lds_reduction() -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // v1 = global_id = (s6 << 6) + v0
    a.vop3(
        VectorAlu3Op::LshlAddU32,
        1,
        Operand::Sgpr(6),
        Operand::InlineInt(6),
        Operand::Vgpr(0),
    );
    // v2 = global byte offset = v1 << 2
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(2), 1);
    // v3 = input[global_id]
    a.global_mem(GlobalMemOp::LoadDword, 3, 2, 0, Some(0), 0);
    a.s_waitcnt(0);

    // v4 = lds_addr = v0 << 2 (256 bytes total LDS)
    a.vop2(VectorAlu2Op::LshlrevB32, 4, Operand::InlineInt(2), 0);
    a.ds(DsOp::WriteB32, 0, 4, 3, 0, 0);
    a.s_waitcnt(0);
    a.s_barrier();

    // Unrolled 6-step tree reduction: stride = 32, 16, 8, 4, 2, 1
    for &stride in &[32u32, 16, 8, 4, 2, 1] {
        // v5 = partner_addr = ((v0 + stride) & 63) << 2
        a.vop2(VectorAlu2Op::AddNcU32, 5, Operand::Literal(stride), 0);
        a.vop2(VectorAlu2Op::AndB32, 5, Operand::InlineInt(63), 5);
        a.vop2(VectorAlu2Op::LshlrevB32, 5, Operand::InlineInt(2), 5);
        // Read self (v6) and partner (v7)
        a.ds(DsOp::ReadB32, 6, 4, 0, 0, 0);
        a.ds(DsOp::ReadB32, 7, 5, 0, 0, 0);
        a.s_waitcnt(0);
        // v8 = v6 + v7
        a.vop2(VectorAlu2Op::AddNcU32, 8, Operand::Vgpr(6), 7);
        a.s_barrier();
        // Write back for lanes < stride (actually safe for all lanes? Only lanes < stride!)
        a.vop1(VectorAlu1Op::MovB32, 9, Operand::Literal(stride));
        a.vopc(CmpOp::Lt, false, false, Operand::Vgpr(0), 9);
        a.sop1(
            ScalarAlu1Op::AndSaveExecB64,
            ScalarDst::Sgpr(8),
            Operand::VccLo,
        );
        a.ds(DsOp::WriteB32, 0, 4, 8, 0, 0);
        a.s_waitcnt(0);
        a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(8));
        a.s_barrier();
    }

    // Lane 0 writes final reduced sum to arg1_va[wg_x * 4]
    a.vop1(VectorAlu1Op::MovB32, 9, Operand::InlineInt(0));
    a.vopc(CmpOp::Eq, false, false, Operand::Vgpr(0), 9);
    a.sop1(
        ScalarAlu1Op::AndSaveExecB64,
        ScalarDst::Sgpr(8),
        Operand::VccLo,
    );
    a.ds(DsOp::ReadB32, 10, 4, 0, 0, 0);
    a.s_waitcnt(0);
    // v11 = wg_x << 2
    a.vop1(VectorAlu1Op::MovB32, 11, Operand::Sgpr(6));
    a.vop2(VectorAlu2Op::LshlrevB32, 11, Operand::InlineInt(2), 11);
    a.global_mem(GlobalMemOp::StoreDword, 0, 11, 10, Some(2), 0);
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(8));

    a.s_endpgm();
    a.finish()
}

/// M1.2 Kernel 4: `SPV_KHR_float_controls2` IEEE FP corner-case verification + optional NaN fault injection.
///
/// Reads 4 f32 inputs `(a, b, c, d)` per lane from `arg0_va[global_id * 16]`.
/// Writes 4 f32 outputs `[min(a,b), max(a,b), fma(a,b,c), add(c,d)]` to `arg1_va[global_id * 16]`.
/// If `inject_nan_lane == Some(k)`, lane `k` multiplies `0.0 * +Inf` into output slot 3 to trigger
/// the `--verify-fp` BDA sentinel watchdog.
pub fn kernel_float_controls2(inject_nan_lane: Option<u32>) -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // v1 = global_id = (s6 << 6) + v0
    a.vop3(
        VectorAlu3Op::LshlAddU32,
        1,
        Operand::Sgpr(6),
        Operand::InlineInt(6),
        Operand::Vgpr(0),
    );
    // v2 = byte_offset = v1 << 4 (16 bytes per lane)
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(4), 1);

    // Load v4..v7 = (a, b, c, d)
    a.global_mem(GlobalMemOp::LoadDwordx4, 4, 2, 0, Some(0), 0);
    a.s_waitcnt(0);

    // v8  = v_min_f32(a, b)
    a.vop2(VectorAlu2Op::MinF32, 8, Operand::Vgpr(4), 5);
    // v9  = v_max_f32(a, b)
    a.vop2(VectorAlu2Op::MaxF32, 9, Operand::Vgpr(4), 5);
    // v10 = v_fma_f32(a, b, c)
    a.vop3(
        VectorAlu3Op::FmaF32,
        10,
        Operand::Vgpr(4),
        Operand::Vgpr(5),
        Operand::Vgpr(6),
    );
    // v11 = v_add_f32(c, d)
    a.vop2(VectorAlu2Op::AddF32, 11, Operand::Vgpr(6), 7);

    if let Some(target_lane) = inject_nan_lane {
        a.vop1(VectorAlu1Op::MovB32, 12, Operand::Literal(target_lane));
        a.vopc(CmpOp::Eq, false, false, Operand::Vgpr(0), 12);
        a.sop1(
            ScalarAlu1Op::AndSaveExecB64,
            ScalarDst::Sgpr(8),
            Operand::VccLo,
        );
        // Force quiet NaN via 0.0 * +Inf
        a.vop1(VectorAlu1Op::MovB32, 13, Operand::Literal(0.0f32.to_bits()));
        a.vop1(
            VectorAlu1Op::MovB32,
            14,
            Operand::Literal(f32::INFINITY.to_bits()),
        );
        a.vop2(VectorAlu2Op::MulF32, 11, Operand::Vgpr(13), 14);
        a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(8));
    }

    // Store v8..v11 to arg1_va[global_id * 16]
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 8, Some(2), 0);
    a.s_endpgm();
    a.finish()
}

/// M1.1 Kernel 5: Zero-copy UMA pointer-chasing kernel across multiple 256 MiB host slabs.
///
/// Each node at guest VA `ptr` is 16 bytes:
///   `[next_guest_va_lo: u32, next_guest_va_hi: u32, payload: u32, tag: u32]`
/// Starting guest VA for invocation `global_id` is read from `arg0_va[global_id * 8]` (`u64`).
/// Follows `param0` (`s4`) hops via 64-bit `global_load_dwordx4` (page-table translated!),
/// XOR-accumulating `payload ^ tag`, and stores the final `u32` checksum to `arg1_va[global_id * 4]`.
pub fn kernel_uma_pointer_chase() -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // v1 = global_id = (s6 << 6) + v0
    a.vop3(
        VectorAlu3Op::LshlAddU32,
        1,
        Operand::Sgpr(6),
        Operand::InlineInt(6),
        Operand::Vgpr(0),
    );
    // v2 = start_table_off = v1 << 3 (8 bytes per u64 start pointer)
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(3), 1);
    // Load 64-bit start guest VA into v4..v5
    a.global_mem(GlobalMemOp::LoadDwordx2, 4, 2, 0, Some(0), 0);
    a.s_waitcnt(0);

    // v6 = acc = 0; s8 = remaining steps = s4 (param0)
    a.vop1(VectorAlu1Op::MovB32, 6, Operand::InlineInt(0));
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8), Operand::Sgpr(4));

    a.label("chase_loop");
    // if s8 == 0 goto chase_done
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(8), Operand::InlineInt(0));
    a.s_branch(BranchCond::Scc1, "chase_done");

    // Load 16-byte node at 64-bit VGPR guest VA (v4..v5, saddr = None):
    // v8 = next_lo, v9 = next_hi, v10 = payload, v11 = tag
    a.global_mem(GlobalMemOp::LoadDwordx4, 8, 4, 0, None, 0);
    a.s_waitcnt(0);

    // acc = acc ^ payload ^ tag
    a.vop2(VectorAlu2Op::XorB32, 6, Operand::Vgpr(10), 6);
    a.vop2(VectorAlu2Op::XorB32, 6, Operand::Vgpr(11), 6);

    // ptr = next_ptr (v4 = v8, v5 = v9)
    a.vop1(VectorAlu1Op::MovB32, 4, Operand::Vgpr(8));
    a.vop1(VectorAlu1Op::MovB32, 5, Operand::Vgpr(9));

    // s8 -= 1
    a.sop2(
        ScalarAlu2Op::SubU32,
        ScalarDst::Sgpr(8),
        Operand::Sgpr(8),
        Operand::InlineInt(1),
    );
    a.s_branch(BranchCond::Always, "chase_loop");

    a.label("chase_done");
    // Store v6 to arg1_va[global_id * 4]
    a.vop2(VectorAlu2Op::LshlrevB32, 12, Operand::InlineInt(2), 1);
    a.global_mem(GlobalMemOp::StoreDword, 0, 12, 6, Some(2), 0);
    a.s_endpgm();
    a.finish()
}

/// M1.3 Kernel 6: Hardware Ray Query kernel using RDNA 2 `image_bvh64_intersect_ray`.
///
/// Reads `RayInput` (32 bytes = 8 f32s) per invocation from `arg0_va[global_id * 32]`,
/// invokes `image_bvh64_intersect_ray` (lowered to `VK_KHR_ray_query` against TLAS at set=0, binding=0),
/// and writes `RayOutput` (32 bytes) to `arg1_va[global_id * 32]`.
pub fn kernel_ray_query_bvh() -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // v1 = global_id = (s6 << 6) + v0
    a.vop3(
        VectorAlu3Op::LshlAddU32,
        1,
        Operand::Sgpr(6),
        Operand::InlineInt(6),
        Operand::Vgpr(0),
    );
    // v2 = byte_offset = v1 << 5 (32 bytes per ray)
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(5), 1);

    // Load RayInput into v4..v11: (ox, oy, oz, tmin, dx, dy, dz, tmax)
    a.global_mem(GlobalMemOp::LoadDwordx4, 4, 2, 0, Some(0), 0);
    a.global_mem(GlobalMemOp::LoadDwordx4, 8, 2, 0, Some(0), 16);
    a.s_waitcnt(0);

    // Intersect ray against TLAS -> writes v16..v20 = (hit, t_bits, prim_id, bary_u_bits, bary_v_bits)
    a.image_bvh64_intersect_ray(16, 4, 0);
    a.s_waitcnt(0);

    // Zero pad v21..v23
    a.vop1(VectorAlu1Op::MovB32, 21, Operand::InlineInt(0));
    a.vop1(VectorAlu1Op::MovB32, 22, Operand::InlineInt(0));
    a.vop1(VectorAlu1Op::MovB32, 23, Operand::InlineInt(0));

    // Store RayOutput (32 bytes) to arg1_va[global_id * 32]
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 16, Some(2), 0);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 20, Some(2), 16);

    a.s_endpgm();
    a.finish()
}

/// M1.2 Kernel 7: 64-bit scalar carry propagation (`s_add_u32` + `s_addc_u32` + `s_mul_i32` preserving SCC).
/// Computes 64-bit `(param0, param1) + (0xFFFF_FFFF, 0x0000_0001)` using `s_add_u32` (sets carry in SCC),
/// runs `s_mul_i32` (MUST NOT clobber SCC!), then `s_addc_u32` (adds carry into high dword),
/// and stores `[lo, hi, mul_res, carry_out]` at `arg1_va` (lane 0).
pub fn kernel_scalar_carry64() -> Vec<u32> {
    let mut a = RdnaAssembler::new();

    // s8 = s4 + 1 (if s4 == 0xFFFF_FFFF, s8 == 0 and SCC == 1)
    a.sop2(
        ScalarAlu2Op::AddU32,
        ScalarDst::Sgpr(8),
        Operand::Sgpr(4),
        Operand::InlineInt(1),
    );
    // s10 = s4 * 3 (s_mul_i32 MUST NOT modify SCC!)
    a.sop2(
        ScalarAlu2Op::MulI32,
        ScalarDst::Sgpr(10),
        Operand::Sgpr(4),
        Operand::InlineInt(3),
    );
    // s9 = s5 + 0 + SCC (expected: s5 + 1 when s4 wrapped!)
    a.sop2(
        ScalarAlu2Op::AddcU32,
        ScalarDst::Sgpr(9),
        Operand::Sgpr(5),
        Operand::InlineInt(0),
    );
    // s11 = s_cselect_b32(1, 0) captures carry-out of s_addc_u32
    a.sop2(
        ScalarAlu2Op::CselectB32,
        ScalarDst::Sgpr(11),
        Operand::InlineInt(1),
        Operand::InlineInt(0),
    );

    // Lane 0 writes [s8, s9, s10, s11] to arg1_va
    a.vop1(VectorAlu1Op::MovB32, 1, Operand::InlineInt(0));
    a.vopc(CmpOp::Eq, false, false, Operand::Vgpr(0), 1);
    a.sop1(
        ScalarAlu1Op::AndSaveExecB64,
        ScalarDst::Sgpr(12),
        Operand::VccLo,
    );
    a.vop1(VectorAlu1Op::MovB32, 4, Operand::Sgpr(8));
    a.vop1(VectorAlu1Op::MovB32, 5, Operand::Sgpr(9));
    a.vop1(VectorAlu1Op::MovB32, 6, Operand::Sgpr(10));
    a.vop1(VectorAlu1Op::MovB32, 7, Operand::Sgpr(11));
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 1, 4, Some(2), 0);
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(12));

    a.s_endpgm();
    a.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DecodeError, Inst, decode_program};

    #[test]
    fn roundtrip_all_m1_kernels() {
        let kernels: [(&str, Vec<u32>); 7] = [
            ("wave64_ops", kernel_wave64_ops()),
            ("divergent_exec", kernel_divergent_exec()),
            ("lds_reduction", kernel_lds_reduction()),
            ("float_controls2", kernel_float_controls2(Some(13))),
            ("uma_pointer_chase", kernel_uma_pointer_chase()),
            ("ray_query_bvh", kernel_ray_query_bvh()),
            ("scalar_carry64", kernel_scalar_carry64()),
        ];
        for (name, words) in kernels {
            let prog = decode_program(&words)
                .unwrap_or_else(|e| panic!("failed to decode kernel '{name}': {e}"));
            assert!(
                prog.instructions.len() >= 5,
                "kernel '{name}' decoded suspiciously few instructions"
            );
            assert!(
                matches!(prog.instructions.last().unwrap().op, Inst::EndPgm),
                "kernel '{name}' did not terminate with s_endpgm"
            );
        }
    }

    /// Independent golden machine-code test verifying raw LLVM AMDGPU `gfx1030` binary encodings
    /// (hand-assembled from LLVM TableGen bitfields, NOT generated by `RdnaAssembler`).
    #[test]
    fn golden_llvm_gfx1030_opcodes_decode_correctly() {
        let golden_words: &[u32] = &[
            // s_bcnt1_i32_b64 s10, vcc_lo  -> SOP1 op=0x10, sdst=10, src0=106 (0x6A)
            0xBE8A_106A,
            // s_and_saveexec_b64 s[8:9], vcc_lo -> SOP1 op=0x24, sdst=8, src0=106
            0xBE88_246A,
            // s_lshl_b32 s4, s0, 2 -> SOP2 op=0x1E, sdst=4, src1=130(2), src0=0
            0x8F04_8200,
            // s_lshr_b32 s4, s0, 2 -> SOP2 op=0x20, sdst=4, src1=130(2), src0=0
            0x9004_8200,
            // s_ashr_i32 s4, s0, 2 -> SOP2 op=0x22, sdst=4, src1=130(2), src0=0
            0x9104_8200,
            // s_mul_i32 s4, s0, s1 -> SOP2 op=0x26, sdst=4, src1=1, src0=0
            0x9304_0100,
            // v_mul_f32 v2, v0, v1 -> VOP2 op=0x08, vdst=2, vsrc1=1, src0=256(v0)
            0x1004_0300,
            // v_lshrrev_b32 v2, 2, v1 -> VOP2 op=0x16, vdst=2, vsrc1=1, src0=130(2)
            0x2C04_0282,
            // v_ashrrev_i32 v2, 2, v1 -> VOP2 op=0x18, vdst=2, vsrc1=1, src0=130(2)
            0x3004_0282,
            // v_cmp_lt_f32 vcc, v0, v1 -> VOPC op=0x01, vsrc1=1, src0=256(v0)
            0x7C02_0300,
            // v_cmp_neq_f32 vcc, v0, v1 -> VOPC op=0x0D, vsrc1=1, src0=256(v0)
            0x7C1A_0300,
            // v_med3_f32 v3, v0, v1, v2 -> VOP3 op=0x157, vdst=3 | src2=258, src1=257, src0=256
            0xD557_0003,
            0x040A_0300,
            // v_lshl_add_u32 v1, s6, 6, v0 -> VOP3 op=0x346, vdst=1 | src2=256, src1=134(6), src0=6
            0xD746_0001,
            0x0401_0C06,
            // v_mbcnt_lo_u32_b32 v3, 0, 0 -> VOP3 op=0x365, vdst=3 | src2=128, src1=128, src0=128
            0xD765_0003,
            0x0201_0080,
            // v_mbcnt_hi_u32_b32 v3, 0, v3 -> VOP3 op=0x366, vdst=3 | src2=128, src1=259, src0=128
            0xD766_0003,
            0x0202_0680,
            // ds_bpermute_b32 v2, v0, v1 -> DS op=0xB3 | vdst=2, data0=1, addr=0
            0xDACE_0000,
            0x0200_0100,
            // image_bvh64_intersect_ray v[16:19], v[4:11], s[0:3] -> MIMG op=0xE7 (bit7=1 in w0[0], low7=0x67 in w0[24:18])
            0xF19C_0F01,
            0x0000_1004,
            // s_endpgm
            0xBF81_0000,
        ];
        let prog = decode_program(golden_words).expect("golden gfx1030 stream must decode");
        assert_eq!(prog.instructions.len(), 18);
        assert!(matches!(
            prog.instructions[0].op,
            Inst::Sop1 {
                op: ScalarAlu1Op::Bcnt1I32B64,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[1].op,
            Inst::Sop1 {
                op: ScalarAlu1Op::AndSaveExecB64,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[2].op,
            Inst::Sop2 {
                op: ScalarAlu2Op::LshlB32,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[5].op,
            Inst::Sop2 {
                op: ScalarAlu2Op::MulI32,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[6].op,
            Inst::Vop2 {
                op: VectorAlu2Op::MulF32,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[9].op,
            Inst::Vopc {
                cmp: CmpOp::Lt,
                is_float: true,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[10].op,
            Inst::Vopc {
                cmp: CmpOp::Ne,
                is_float: true,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[12].op,
            Inst::Vop3 {
                op: VectorAlu3Op::LshlAddU32,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[15].op,
            Inst::Ds {
                op: DsOp::BpermuteB32,
                ..
            }
        ));
        assert!(matches!(
            prog.instructions[16].op,
            Inst::ImageBvh64IntersectRay {
                vdst: 16,
                vaddr: 4,
                srsrc: 0
            }
        ));

        // C3 check: an unknown operand code MUST fail loudly, not decode to InlineInt(0).
        // (Code 250 selects the DPP form since Milestone 4; 209 is reserved.)
        let reserved_word = [0x7E00_02D1u32]; // v_mov_b32 v0, <reserved 209>
        assert!(matches!(
            decode_program(&reserved_word),
            Err(DecodeError::UnsupportedOperand { code: 209, .. })
        ));
        // A DPP instruction cut off before its control dword is an error, never a guess.
        let dpp_word = [0x7E00_02FAu32]; // v_mov_b32_dpp v0, ...
        assert!(matches!(
            decode_program(&dpp_word),
            Err(DecodeError::UnexpectedEof { .. })
        ));
    }
}

/// Shape of [`kernel_ngg_triangle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NggTriangle {
    /// `param0..` exports (each `(s16 bits, 0.5, 0.0, s16 bits)`).
    pub params: u8,
    /// Also export one clip distance (`pos1`, x = 1.0).
    pub clip: bool,
}

/// A hand-assembled RDNA 2 NGG primitive shader shaped like the title's (m6 NGG spec 2.1):
/// 2 x wave64 per group, the wave id from `s3[27:24]`, the group index from `v5 >> 7` through
/// LDS, three barriers at different static sites per wave, `GS_ALLOC_REQ` with 3 vertices and
/// 1 triangle from wave 0, then per-lane `exp pos0` (a full-screen triangle at depth 0.5:
/// `x = (lane & 1) * 4 - 1`, `y = (lane & 2) * 2 - 1`), optional `pos1` and `param*`, and
/// `exp prim` with indices 0, 1, 2. `param` colours carry user SGPR `s16` (the first mesh
/// user-data SGPR) in x and w.
pub fn kernel_ngg_triangle(k: NggTriangle) -> Vec<u32> {
    use crate::{ExpTarget, Inst, SoppHintOp};
    let mut a = RdnaAssembler::new();
    let one = Operand::InlineFloat(1.0f32.to_bits());
    let half = Operand::InlineFloat(0.5f32.to_bits());
    let neg_one = Operand::InlineFloat((-1.0f32).to_bits());
    // s11 = wave id in the group
    a.sop2(ScalarAlu2Op::BfeU32, ScalarDst::Sgpr(11), Operand::Sgpr(3), Operand::Literal(0x40018));
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(11), Operand::InlineInt(0));
    a.s_branch(BranchCond::Scc0, "other");
    // wave 0: LDS[8] = group index
    a.vop2(VectorAlu2Op::LshrrevB32, 6, Operand::InlineInt(7), 5);
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
    a.ds(DsOp::WriteB32, 0, 0, 6, 8, 0);
    a.s_waitcnt(0);
    a.s_barrier();
    a.s_branch(BranchCond::Always, "join");
    a.label("other");
    a.s_barrier();
    a.label("join");
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineInt(0));
    a.ds(DsOp::ReadB32, 6, 0, 0, 8, 0);
    a.s_waitcnt(0);
    // v1 = thread id in the group
    a.vop3(VectorAlu3Op::MbcntLoU32B32, 1, Operand::InlineInt(-1), Operand::InlineInt(0), Operand::InlineInt(0));
    a.vop3(VectorAlu3Op::MbcntHiU32B32, 1, Operand::InlineInt(-1), Operand::Vgpr(1), Operand::InlineInt(0));
    a.sop2(ScalarAlu2Op::LshlB32, ScalarDst::Sgpr(12), Operand::Sgpr(11), Operand::InlineInt(6));
    a.vop2(VectorAlu2Op::AddNcU32, 1, Operand::Sgpr(12), 1);
    a.s_barrier();
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(11), Operand::InlineInt(0));
    a.s_branch(BranchCond::Scc0, "w1");
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal((1 << 12) | 3));
    a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
    a.label("w1");
    a.s_barrier();
    // position
    a.vop2(VectorAlu2Op::AndB32, 2, Operand::InlineInt(1), 1);
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(2), 2);
    a.vop1(VectorAlu1Op::CvtF32U32, 2, Operand::Vgpr(2));
    a.vop2(VectorAlu2Op::AddF32, 2, neg_one, 2);
    a.vop2(VectorAlu2Op::AndB32, 3, Operand::InlineInt(2), 1);
    a.vop2(VectorAlu2Op::LshlrevB32, 3, Operand::InlineInt(1), 3);
    a.vop1(VectorAlu1Op::CvtF32U32, 3, Operand::Vgpr(3));
    a.vop2(VectorAlu2Op::AddF32, 3, neg_one, 3);
    a.vop1(VectorAlu1Op::MovB32, 4, half);
    a.vop1(VectorAlu1Op::MovB32, 7, one);
    a.vop1(VectorAlu1Op::MovB32, 8, Operand::Sgpr(16));
    a.vop1(VectorAlu1Op::MovB32, 9, half);
    a.vop1(VectorAlu1Op::MovB32, 10, Operand::InlineInt(0));
    a.vop1(VectorAlu1Op::MovB32, 12, one);
    let exp = |target, en, vsrc, done| Inst::Exp { target, en, vsrc, compr: false, done, vm: false };
    a.inst(exp(ExpTarget::Pos(0), 0xF, [2, 3, 4, 7], !k.clip));
    if k.clip {
        a.inst(exp(ExpTarget::Pos(1), 0x1, [12, 0, 0, 0], true));
    }
    for p in 0..k.params {
        a.inst(exp(ExpTarget::Param(p), 0xF, [8, 9, 10, 8], false));
    }
    a.vop1(VectorAlu1Op::MovB32, 11, Operand::Literal(2 << 20 | 1 << 10));
    a.inst(exp(ExpTarget::Prim, 0x1, [11, 0, 0, 0], true));
    a.s_endpgm();
    a.finish()
}

/// Shape of [`kernel_ngg_parity`] (M7-V3 Direct Mesh Export parity cases).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NggParity {
    /// Guest wave 0 sends `GS_ALLOC_REQ` straight after its own barrier, from a pure SALU `m0`
    /// prefix (the title's shape, hoisted by spec A1). Otherwise it sends under a wave-id branch
    /// after a common barrier (no hoist).
    pub hoisted_alloc: bool,
    /// Extra common barriers between the allocation phase and the exports.
    pub extra_barriers: u8,
    /// `GS_ALLOC_REQ` counts (12-bit fields; values above 128 are not counts).
    pub verts: u32,
    pub prims: u32,
    /// Threads `tid < vert_lanes` export a vertex, `tid < prim_lanes` a triangle.
    pub vert_lanes: u32,
    pub prim_lanes: u32,
    /// `pos0` exports `w` (`en = 0xF`); otherwise `en = 0x7` and `w` is implied 1.0.
    pub pos_w: bool,
    /// `pos1` exports one clip distance `(tid & 3) - 0.5`.
    pub clip: bool,
    /// `pos1` exports the misc vector instead (`en = 0xC`: layer `0x800`, viewport `0x10`,
    /// both 0 after masking).
    pub misc: bool,
    /// With `misc`: layer `0x800 | (tid & 3)` and viewport `0x10 | ((tid >> 2) & 3)`, so after
    /// masking triangle `tid` (provoking vertex `tid`) gets layer `tid & 3` and viewport
    /// `(tid >> 2) & 3`.
    pub misc_nonzero: bool,
    /// `param0..`: `(tid / 128, 0.5, p / 4, tid / 128)`.
    pub params: u8,
    /// `param0` exports only `x, y` (`en = 0x3`).
    pub partial_en: bool,
    /// One more parameter exported `compr` (two packed `f16` pairs).
    pub compr_param: bool,
    /// Every wave ends before the first barrier when user SGPR `s17` is non-zero.
    pub end_if_s17: bool,
    /// How the hoisted (`hoisted_alloc`) `GS_ALLOC_REQ` forms `m0`.
    pub alloc_prefix: AllocPrefix,
    /// Bit `w`: wave `w` ends straight after the allocation phase, before any export.
    pub end_after_alloc_waves: u8,
}

/// `m0` for the hoisted `GS_ALLOC_REQ` of [`kernel_ngg_parity`]; each form yields
/// `prims << 12 | verts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocPrefix {
    /// `s_mov s8, prims; s_lshl s8, s8, 12; s_or m0, s8, verts`.
    Literal,
    /// The title's shape: `s_lshl s8, s21, 12; s_or m0, s8, s10` from `s21` / `s10` set before
    /// the first barrier (`s10` from user SGPR `s17`, zero unless `end_if_s17`).
    LiveSgprs,
    /// Every op the A1 prefix accepts, over registers set before the first barrier and in the
    /// prefix itself: `s_movk` (negative), `s_not`, `s_add/sub_{u,i}32`, `s_mul`, `s_ashr`,
    /// `s_lshr`, `s_xor`, `s_and`, `s_cmp`, `s_mov`, `s_lshl`, `s_or`.
    Arith,
    /// `m0` written before the wave's barrier, empty prefix.
    M0BeforeBarrier,
}

impl Default for NggParity {
    fn default() -> Self {
        Self {
            hoisted_alloc: true,
            extra_barriers: 0,
            verts: 128,
            prims: 112,
            vert_lanes: 128,
            prim_lanes: 128,
            pos_w: true,
            clip: false,
            misc: false,
            misc_nonzero: false,
            params: 1,
            partial_en: false,
            compr_param: false,
            end_if_s17: false,
            alloc_prefix: AllocPrefix::Literal,
            end_after_alloc_waves: 0,
        }
    }
}

/// An RDNA 2 NGG primitive shader for staged-vs-direct mesh export parity: 2 x wave64, a
/// `16 x 8` vertex grid over the viewport (vertex `tid` at `x = (tid & 15) * 2/15 - 1`,
/// `y = (tid >> 4) * 2/7 - 1`, `z = 0.5`), triangle `tid` = `(tid, tid + 1, tid + 16)` (the
/// last ones clamp to `verts - 1`), culled when `tid & 7 == 7`, with the options of
/// [`NggParity`].
pub fn kernel_ngg_parity(k: NggParity) -> Vec<u32> {
    use crate::{ExpTarget, Inst, SoppHintOp};
    let mut a = RdnaAssembler::new();
    let f = |v: f32| Operand::Literal(v.to_bits());
    let exp = |target, en, vsrc, compr| Inst::Exp { target, en, vsrc, compr, done: false, vm: false };
    let send_alloc = |a: &mut RdnaAssembler| a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 9 });
    // s11 = wave id, v1 = thread id in the group.
    a.sop2(ScalarAlu2Op::BfeU32, ScalarDst::Sgpr(11), Operand::Sgpr(3), Operand::Literal(0x40018));
    a.vop3(VectorAlu3Op::MbcntLoU32B32, 1, Operand::InlineInt(-1), Operand::InlineInt(0), Operand::InlineInt(0));
    a.vop3(VectorAlu3Op::MbcntHiU32B32, 1, Operand::InlineInt(-1), Operand::Vgpr(1), Operand::InlineInt(0));
    a.sop2(ScalarAlu2Op::LshlB32, ScalarDst::Sgpr(12), Operand::Sgpr(11), Operand::InlineInt(6));
    a.vop2(VectorAlu2Op::AddNcU32, 1, Operand::Sgpr(12), 1);
    if k.end_if_s17 {
        a.sopc(CmpOp::Lg, false, Operand::Sgpr(17), Operand::InlineInt(0));
        a.s_branch(BranchCond::Scc1, "end");
    }
    // Counts held across the barriers for the live-register prefixes.
    a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(21), Operand::Literal(k.prims));
    a.sop2(ScalarAlu2Op::AddU32, ScalarDst::Sgpr(10), Operand::Sgpr(17), Operand::Literal(k.verts));
    a.s_barrier();
    a.sopc(CmpOp::Eq, false, Operand::Sgpr(11), Operand::InlineInt(0));
    if k.hoisted_alloc {
        a.s_branch(BranchCond::Scc0, "other");
        if k.alloc_prefix == AllocPrefix::M0BeforeBarrier {
            a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal(k.prims << 12 | k.verts));
        }
        a.s_barrier();
        let s2 = |a: &mut RdnaAssembler, op, d: u8, x, y| a.sop2(op, ScalarDst::Sgpr(d), x, y);
        let (sg, lit) = (Operand::Sgpr, Operand::Literal);
        match k.alloc_prefix {
            AllocPrefix::Literal => {
                a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(8), lit(k.prims));
                s2(&mut a, ScalarAlu2Op::LshlB32, 8, sg(8), Operand::InlineInt(12));
                a.sop2(ScalarAlu2Op::OrB32, ScalarDst::M0, sg(8), lit(k.verts));
            }
            AllocPrefix::LiveSgprs => {
                s2(&mut a, ScalarAlu2Op::LshlB32, 8, sg(21), Operand::InlineInt(12));
                a.sop2(ScalarAlu2Op::OrB32, ScalarDst::M0, sg(8), sg(10));
            }
            AllocPrefix::Arith => {
                // s8 = prims << 12: ~(-7) = 6; 6 + prims - 6 = prims; (prims * -4096) * -1.
                a.sopk_mov_i32(ScalarDst::Sgpr(8), -7);
                a.sop1(ScalarAlu1Op::NotB32, ScalarDst::Sgpr(8), sg(8));
                s2(&mut a, ScalarAlu2Op::AddI32, 9, sg(21), sg(8));
                s2(&mut a, ScalarAlu2Op::SubU32, 9, sg(9), Operand::InlineInt(6));
                s2(&mut a, ScalarAlu2Op::MulI32, 9, sg(9), lit(0xFFFF_F000));
                s2(&mut a, ScalarAlu2Op::SubI32, 9, Operand::InlineInt(0), sg(9));
                // s12 = verts: ((verts << 8 as negative) >> 8 arithmetic), xor-masked twice.
                s2(&mut a, ScalarAlu2Op::LshlB32, 12, sg(10), Operand::InlineInt(8));
                s2(&mut a, ScalarAlu2Op::OrB32, 12, sg(12), lit(0x8000_0000));
                s2(&mut a, ScalarAlu2Op::AshrI32, 12, sg(12), Operand::InlineInt(8));
                s2(&mut a, ScalarAlu2Op::XorB32, 12, sg(12), lit(0x5A5A_5A5A));
                s2(&mut a, ScalarAlu2Op::XorB32, 12, sg(12), lit(0x5A5A_5A5A));
                s2(&mut a, ScalarAlu2Op::AndB32, 12, sg(12), lit(0x007F_FFFF));
                s2(&mut a, ScalarAlu2Op::LshrB32, 13, lit(0x0001_0000), Operand::InlineInt(16));
                s2(&mut a, ScalarAlu2Op::AddU32, 12, sg(12), sg(13));
                s2(&mut a, ScalarAlu2Op::SubU32, 12, sg(12), Operand::InlineInt(1));
                a.sopc(CmpOp::Eq, false, sg(12), Operand::InlineInt(0));
                a.sop1(ScalarAlu1Op::MovB32, ScalarDst::Sgpr(13), sg(12));
                a.sop2(ScalarAlu2Op::OrB32, ScalarDst::M0, sg(9), sg(13));
            }
            AllocPrefix::M0BeforeBarrier => {}
        }
        send_alloc(&mut a);
        a.s_branch(BranchCond::Always, "join");
        a.label("other");
        a.s_barrier();
        a.label("join");
    } else {
        a.s_branch(BranchCond::Scc0, "w1");
        a.sop1(ScalarAlu1Op::MovB32, ScalarDst::M0, Operand::Literal(k.prims << 12 | k.verts));
        send_alloc(&mut a);
        a.label("w1");
        a.s_barrier();
    }
    for _ in 0..k.extra_barriers {
        a.s_barrier();
    }
    if k.end_after_alloc_waves != 0 {
        a.sop2(ScalarAlu2Op::LshrB32, ScalarDst::Sgpr(13), Operand::Literal(k.end_after_alloc_waves.into()), Operand::Sgpr(11));
        a.sop2(ScalarAlu2Op::AndB32, ScalarDst::Sgpr(13), Operand::Sgpr(13), Operand::InlineInt(1));
        a.sopc(CmpOp::Lg, false, Operand::Sgpr(13), Operand::InlineInt(0));
        a.s_branch(BranchCond::Scc1, "end");
    }
    // Vertex exports from `tid < vert_lanes`.
    a.vopc(CmpOp::Gt, false, false, Operand::Literal(k.vert_lanes), 1);
    a.sop1(ScalarAlu1Op::AndSaveExecB64, ScalarDst::Sgpr(30), Operand::VccLo);
    a.vop2(VectorAlu2Op::AndB32, 2, Operand::InlineInt(15), 1);
    a.vop1(VectorAlu1Op::CvtF32U32, 2, Operand::Vgpr(2));
    a.vop2(VectorAlu2Op::MulF32, 2, f(2.0 / 15.0), 2);
    a.vop2(VectorAlu2Op::AddF32, 2, f(-1.0), 2);
    a.vop2(VectorAlu2Op::LshrrevB32, 3, Operand::InlineInt(4), 1);
    a.vop1(VectorAlu1Op::CvtF32U32, 3, Operand::Vgpr(3));
    a.vop2(VectorAlu2Op::MulF32, 3, f(2.0 / 7.0), 3);
    a.vop2(VectorAlu2Op::AddF32, 3, f(-1.0), 3);
    a.vop1(VectorAlu1Op::MovB32, 4, f(0.5));
    a.vop1(VectorAlu1Op::MovB32, 7, f(1.0));
    a.inst(exp(ExpTarget::Pos(0), if k.pos_w { 0xF } else { 0x7 }, [2, 3, 4, 7], false));
    if k.clip {
        a.vop2(VectorAlu2Op::AndB32, 12, Operand::InlineInt(3), 1);
        a.vop1(VectorAlu1Op::CvtF32U32, 12, Operand::Vgpr(12));
        a.vop2(VectorAlu2Op::AddF32, 12, f(-0.5), 12);
        a.inst(exp(ExpTarget::Pos(1), 0x1, [12, 0, 0, 0], false));
    } else if k.misc && k.misc_nonzero {
        a.vop2(VectorAlu2Op::AndB32, 12, Operand::InlineInt(3), 1);
        a.vop2(VectorAlu2Op::OrB32, 12, Operand::Literal(0x800), 12);
        a.vop2(VectorAlu2Op::LshrrevB32, 13, Operand::InlineInt(2), 1);
        a.vop2(VectorAlu2Op::AndB32, 13, Operand::InlineInt(3), 13);
        a.vop2(VectorAlu2Op::OrB32, 13, Operand::Literal(0x10), 13);
        a.inst(exp(ExpTarget::Pos(1), 0xC, [0, 0, 12, 13], false));
    } else if k.misc {
        a.vop1(VectorAlu1Op::MovB32, 12, Operand::Literal(0x800));
        a.vop1(VectorAlu1Op::MovB32, 13, Operand::Literal(0x10));
        a.inst(exp(ExpTarget::Pos(1), 0xC, [0, 0, 12, 13], false));
    }
    a.vop1(VectorAlu1Op::CvtF32U32, 8, Operand::Vgpr(1));
    a.vop2(VectorAlu2Op::MulF32, 8, f(1.0 / 128.0), 8);
    a.vop1(VectorAlu1Op::MovB32, 9, f(0.5));
    for p in 0..k.params {
        a.vop1(VectorAlu1Op::MovB32, 10, f(p as f32 * 0.25));
        let en = if p == 0 && k.partial_en { 0x3 } else { 0xF };
        a.inst(exp(ExpTarget::Param(p), en, [8, 9, 10, 8], false));
    }
    if k.compr_param {
        a.vop1(VectorAlu1Op::MovB32, 14, Operand::Literal(0x3C00_3800));
        a.vop1(VectorAlu1Op::MovB32, 15, Operand::Literal(0x3400_3000));
        a.inst(exp(ExpTarget::Param(k.params), 0xF, [14, 15, 0, 0], true));
    }
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(30));
    // Triangle exports from `tid < prim_lanes`.
    a.vopc(CmpOp::Gt, false, false, Operand::Literal(k.prim_lanes), 1);
    a.sop1(ScalarAlu1Op::AndSaveExecB64, ScalarDst::Sgpr(30), Operand::VccLo);
    a.vop2(VectorAlu2Op::AddNcU32, 15, Operand::InlineInt(1), 1);
    a.vop2(VectorAlu2Op::LshlrevB32, 15, Operand::InlineInt(10), 15);
    a.vop2(VectorAlu2Op::AddNcU32, 16, Operand::InlineInt(16), 1);
    a.vop2(VectorAlu2Op::LshlrevB32, 16, Operand::InlineInt(20), 16);
    a.vop2(VectorAlu2Op::OrB32, 11, Operand::Vgpr(15), 1);
    a.vop2(VectorAlu2Op::OrB32, 11, Operand::Vgpr(16), 11);
    a.vop2(VectorAlu2Op::AndB32, 17, Operand::InlineInt(7), 1);
    a.vopc(CmpOp::Eq, false, false, Operand::InlineInt(7), 17);
    a.vop1(VectorAlu1Op::MovB32, 18, Operand::Literal(0x8000_0000));
    a.vop2(VectorAlu2Op::CndmaskB32, 18, Operand::InlineInt(0), 18);
    a.vop2(VectorAlu2Op::OrB32, 11, Operand::Vgpr(18), 11);
    a.inst(Inst::Exp { target: ExpTarget::Prim, en: 0x1, vsrc: [11, 0, 0, 0], compr: false, done: true, vm: false });
    a.sop1(ScalarAlu1Op::MovB64, ScalarDst::ExecLo, Operand::Sgpr(30));
    a.label("end");
    a.s_endpgm();
    a.finish()
}

/// Pixel shader for [`kernel_ngg_triangle`]: `mrt0 = attr0` read flat (`v_interp_mov_f32 p0`).
pub fn kernel_flat_param_ps() -> Vec<u32> {
    use crate::{ExpTarget, Inst, InterpOp};
    let mut a = RdnaAssembler::new();
    for c in 0..4u8 {
        a.inst(Inst::Vintrp { op: InterpOp::MovF32, vdst: c, vsrc: 2, attr: 0, attrchan: c });
    }
    a.inst(Inst::Exp { target: ExpTarget::Mrt(0), en: 0xF, vsrc: [0, 1, 2, 3], compr: false, done: true, vm: true });
    a.s_endpgm();
    a.finish()
}
