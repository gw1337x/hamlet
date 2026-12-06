//! M7-V3 ticket 06: **Wave32 Narrowing** GPU parity. Synthetic guest Wave64 compute kernels
//! (saveexec nests, an `EXECZ`-exit loop, a remaining-lanes latch, waterfall scalarisation
//! (including one entered with an empty half and an SMEM load in the body), DPP, an LDS exchange
//! across halves and waves, `s_mov_b64 exec, -1`) run on the live device
//! once lowered for Wave64 (subgroup size 64) and once narrowed (subgroup size 32), in a full
//! `128 x 1 x 1` and a partial `8 x 6 x 1` work group. Output buffers must be bit-identical,
//! with `0` VVL errors / warnings and `0` SyncVal hazards.

use hamlet_ir::{CompileOptions, NarrowVerdict, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{
    BranchCond, CmpOp, DppCtrl, DppInst, DppOp, DsOp, GlobalMemOp, Inst, Operand, ScalarAlu1Op as S1,
    ScalarAlu2Op as S2, ScalarDst, SmemOp, VcmpOp, VcmpPred, VcmpType, VectorAlu1Op as V1, VectorAlu2Op as V2,
    VectorAlu3Op as V3,
};
use hamlet_spv::CompiledShader;
use hamlet_vk::ash::vk;
use hamlet_vk::frame::AbiPushConstants;
use hamlet_vk::{VkConfig, VkContext};

/// Work groups per dispatch (the kernels index the output by `tgid.x`).
const GROUPS: u32 = 2;
/// LDS bytes (`PGM_RSRC2.LDS_SIZE` = 16 granules of 512 bytes).
const LDS_BYTES: u32 = 8192;
const LDS_XOR: u32 = 0x5A5A_0000;
const EXEC: ScalarDst = ScalarDst::ExecLo;

/// Guest ABI: user SGPRs `s[0:1]` = output buffer address, `s2` = `tgid.x`, `s3` = `tg_size`,
/// `v0` / `v1` = local id x / y; 64 VGPRs, `FLOAT_MODE 0xC0`.
fn opts(local: [u32; 3]) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            (0xC0 << 12) | 15,
            (2 << 1) | (1 << 7) | (1 << 10) | (1 << 11) | ((LDS_BYTES / 512) << 15),
            false,
        )),
        use_page_table: false,
        local_size: local,
        lds_bytes: LDS_BYTES,
        ..Default::default()
    }
}

fn int(v: u32) -> Operand {
    if v <= 64 { Operand::InlineInt(v as i32) } else { Operand::Literal(v) }
}

/// Kernel frame: `v2` = local flat index, `v3` = output offset (16 bytes per invocation),
/// `v10..v13` = results (zeroed), stored as one `dwordx4` under the launch `EXEC`.
fn kernel(local: [u32; 3], body: impl FnOnce(&mut RdnaAssembler, u32)) -> Vec<u32> {
    let n = local[0] * local[1];
    let mut a = RdnaAssembler::new();
    a.vop3(V3::MadU32U24, 2, Operand::Vgpr(1), int(local[0]), Operand::Vgpr(0));
    a.vop3(V3::MadU32U24, 9, Operand::Sgpr(2), int(n), Operand::Vgpr(2));
    a.vop2(V2::LshlrevB32, 3, int(4), 9);
    for v in 10..14 {
        a.vop1(V1::MovB32, v, int(0));
    }
    body(&mut a, n);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 3, 10, Some(0), 0);
    a.s_endpgm();
    a.finish()
}

/// `v_cmp_gt_u32 vcc, k, v2` (lanes with local index `< k`) and `s_and_saveexec_b64 s[s:s+1]`.
fn if_index_below(a: &mut RdnaAssembler, k: u32, s: u8) {
    a.vopc(CmpOp::Gt, false, false, int(k), 2);
    a.sop1(S1::AndSaveExecB64, ScalarDst::Sgpr(s), Operand::VccLo);
}

fn join(a: &mut RdnaAssembler, s: u8) {
    a.sop2(S2::OrB64, EXEC, Operand::ExecLo, Operand::Sgpr(s));
}

fn add(a: &mut RdnaAssembler, v: u8, k: u32) {
    a.vop2(V2::AddNcU32, v, int(k), v);
}

/// Three nested `if`s (`EXECZ` skips), an `if` / `else`, and `tg_size` in `v13`.
fn saveexec_nest(a: &mut RdnaAssembler, _n: u32) {
    a.vop1(V1::MovB32, 13, Operand::Sgpr(3));
    if_index_below(a, 40, 10);
    a.s_branch(BranchCond::ExecZ, "l1");
    add(a, 10, 1);
    a.vop2(V2::AndB32, 6, int(1), 2);
    a.vopc(CmpOp::Eq, false, false, int(0), 6);
    a.sop1(S1::AndSaveExecB64, ScalarDst::Sgpr(12), Operand::VccLo);
    a.s_branch(BranchCond::ExecZ, "l2");
    add(a, 10, 16);
    if_index_below(a, 20, 14);
    a.s_branch(BranchCond::ExecZ, "l3");
    add(a, 10, 256);
    a.label("l3");
    join(a, 14);
    a.label("l2");
    join(a, 12);
    a.label("l1");
    join(a, 10);
    // if (index < 33) v11 = 7 else v11 = 9: the then side of guest wave 0 is lane 32 only in
    // half 1 and all of half 0.
    if_index_below(a, 33, 16);
    a.sop2(S2::XorB64, ScalarDst::Sgpr(16), Operand::ExecLo, Operand::Sgpr(16));
    a.s_branch(BranchCond::ExecZ, "else");
    a.vop1(V1::MovB32, 11, int(7));
    a.label("else");
    a.sop1(S1::OrSaveExecB64, ScalarDst::Sgpr(16), Operand::Sgpr(16));
    a.sop2(S2::XorB64, EXEC, Operand::ExecLo, Operand::Sgpr(16));
    a.s_branch(BranchCond::ExecZ, "endif");
    a.vop1(V1::MovB32, 11, int(9));
    a.label("endif");
    join(a, 16);
}

/// Per-lane trip count `(index >> 3) & 7` (half 0 of a wave runs 0..3, half 1 4..7): the loop
/// leaves on `EXECZ`.
fn execz_loop(a: &mut RdnaAssembler, _n: u32) {
    a.vop2(V2::LshrrevB32, 6, int(3), 2);
    a.vop2(V2::AndB32, 6, int(7), 6);
    a.sop1(S1::MovB64, ScalarDst::Sgpr(10), Operand::ExecLo);
    a.label("loop");
    a.vopc(CmpOp::Ne, false, false, int(0), 6);
    a.sop2(S2::AndB64, EXEC, Operand::ExecLo, Operand::VccLo);
    a.s_branch(BranchCond::ExecZ, "done");
    add(a, 10, 3);
    a.vop2(V2::AddNcU32, 11, Operand::Vgpr(6), 11);
    a.vop2(V2::AddNcU32, 6, Operand::InlineInt(-1), 6);
    a.s_branch(BranchCond::Always, "loop");
    a.label("done");
    a.sop1(S1::MovB64, EXEC, Operand::Sgpr(10));
}

fn cmpx_eq(src0: Operand, src1: Operand) -> Inst {
    Inst::Vcmp {
        op: VcmpOp { pred: VcmpPred::Eq, ty: VcmpType::U32, cmpx: true },
        dst: EXEC,
        src0,
        src1,
        abs_mask: 0,
        neg_mask: 0,
    }
}

/// Remaining-lanes latch (spec A5 R2): lanes leave when their key `index & 3` equals the
/// iteration counter; `SCC` of `s_andn2_b64 s[38:39], s[38:39], exec` is copied into `EXEC` at
/// the loop head.
fn remaining_latch(a: &mut RdnaAssembler, _n: u32) {
    a.vop2(V2::AndB32, 6, int(3), 2);
    a.vop1(V1::MovB32, 7, Operand::InlineInt(-1));
    a.sop1(S1::MovB64, ScalarDst::Sgpr(38), Operand::ExecLo);
    a.sop1(S1::MovB64, ScalarDst::Sgpr(18), Operand::ExecLo);
    a.label("head");
    a.sop1(S1::MovB64, EXEC, Operand::Sgpr(38));
    add(a, 7, 1);
    a.inst(cmpx_eq(Operand::Vgpr(7), Operand::Vgpr(6)));
    a.vop2(V2::AddNcU32, 10, int(5), 7);
    a.sop2(S2::Andn2B64, ScalarDst::Sgpr(38), Operand::Sgpr(38), Operand::ExecLo);
    a.s_branch(BranchCond::Scc1, "head");
    a.sop1(S1::MovB64, EXEC, Operand::Sgpr(18));
}

/// `v_readfirstlane` waterfall over key `index >> 4`: `v10 = 5 * key`, `v11 = key`.
fn waterfall(a: &mut RdnaAssembler, _n: u32) {
    a.vop2(V2::LshrrevB32, 54, int(4), 2);
    a.sop1(S1::MovB64, ScalarDst::Sgpr(46), Operand::ExecLo);
    a.sop1(S1::MovB64, ScalarDst::Sgpr(52), Operand::ExecLo);
    a.label("wf");
    a.vop1(V1::ReadFirstLaneB32, 21, Operand::Vgpr(54));
    a.inst(cmpx_eq(Operand::Sgpr(21), Operand::Vgpr(54)));
    a.sop2(S2::MulI32, ScalarDst::Sgpr(22), Operand::Sgpr(21), int(5));
    a.vop1(V1::MovB32, 10, Operand::Sgpr(22));
    a.vop1(V1::MovB32, 11, Operand::Sgpr(21));
    a.sop1(S1::AndN2WrExecB64, ScalarDst::Sgpr(52), Operand::Sgpr(52));
    a.s_branch(BranchCond::Scc1, "wf");
    a.sop1(S1::MovB64, EXEC, Operand::Sgpr(46));
    a.sop1(S1::MovB64, ScalarDst::Sgpr(52), Operand::ExecLo);
}

/// Byte offset of the read-only table that follows the output in the same buffer (the host
/// writes it before every dispatch), and its size: one word per waterfall key `index >> 2`.
const TABLE_OFFSET: u32 = (OUT_DWORDS * 4) as u32;
const TABLE_DWORDS: usize = 32;

fn table_word(k: u32) -> u32 {
    0x7A00_0000 ^ k.wrapping_mul(0x9E37_79B9)
}

/// Waterfall entered with one half's own `EXEC` empty (review finding 2). Only lanes with
/// `index >> 4` in {0, 6} are active, via `s_and_saveexec_b64`:
/// - guest wave 0: lanes 0..15 of half 0; half 1 is empty;
/// - guest wave 1 (128 x 1 x 1): lanes 96..111 of half 1; half 0 is empty.
///
/// So the guest `EXEC` is non-zero, and a Wave64 wave runs the loop. The empty narrowed half
/// enters it too, without an `EXECZ` skip. The loop is a `v_readfirstlane` waterfall over key
/// `index >> 2`. Its body reads `table[key]` with `s_load_dword` at an SGPR offset formed from the
/// readfirstlane'd key: `v12 = table[key]`, `v13 = key`. The key is computed under the launch
/// `EXEC`, so lane 0 of the empty half's subgroup, which the narrowed `v_readfirstlane` reads
/// (`EXEC == 0` reads lane 0, as on the hardware), holds a valid table index.
fn waterfall_empty_half(a: &mut RdnaAssembler, _n: u32) {
    a.vop2(V2::LshrrevB32, 54, int(2), 2);
    a.vop2(V2::LshrrevB32, 6, int(4), 2);
    a.vop1(V1::MovB32, 7, int(0x41));
    a.vop2(V2::LshrrevB32, 7, Operand::Vgpr(6), 7);
    a.vop2(V2::AndB32, 7, int(1), 7);
    a.vopc(CmpOp::Ne, false, false, int(0), 7);
    a.sop1(S1::AndSaveExecB64, ScalarDst::Sgpr(46), Operand::VccLo);
    a.sop1(S1::MovB64, ScalarDst::Sgpr(52), Operand::ExecLo);
    a.label("wf");
    a.vop1(V1::ReadFirstLaneB32, 21, Operand::Vgpr(54));
    a.inst(cmpx_eq(Operand::Sgpr(21), Operand::Vgpr(54)));
    a.sop2(S2::LshlB32, ScalarDst::Sgpr(24), Operand::Sgpr(21), int(2));
    a.sop2(S2::AddU32, ScalarDst::Sgpr(24), Operand::Sgpr(24), Operand::Literal(TABLE_OFFSET));
    a.inst(Inst::Smem {
        op: SmemOp::LoadDword,
        sdst: ScalarDst::Sgpr(23),
        sbase: 0,
        soffset: Some(Operand::Sgpr(24)),
        offset: 0,
        glc: false,
        dlc: false,
    });
    a.s_waitcnt(0xC07F);
    a.vop1(V1::MovB32, 12, Operand::Sgpr(23));
    a.vop1(V1::MovB32, 13, Operand::Sgpr(21));
    a.sop1(S1::AndN2WrExecB64, ScalarDst::Sgpr(52), Operand::Sgpr(52));
    a.s_branch(BranchCond::Scc1, "wf");
    a.sop1(S1::MovB64, EXEC, Operand::Sgpr(46));
}

fn dpp(op: DppOp, vdst: u8, vsrc0: u8, vsrc1: Option<u8>, ctrl: DppCtrl) -> Inst {
    Inst::Dpp(DppInst { op, vdst, vsrc0, vsrc1, ctrl, src0_neg: false, src0_abs: false, src1_neg: false, src1_abs: false })
}

fn dpp16(dpp_ctrl: u16, bound_ctrl: bool, row_mask: u8) -> DppCtrl {
    DppCtrl::Dpp16 { dpp_ctrl, fi: false, bound_ctrl, bank_mask: 0xF, row_mask }
}

/// `quad_perm [1,0,3,2]`, `row_shr:1` with `bound_ctrl`, `row_ror:3` writing rows 0 and 2 only,
/// and a `dpp8` lane reversal.
fn dpp_kernel(a: &mut RdnaAssembler, _n: u32) {
    a.inst(dpp(DppOp::Vop1(V1::MovB32), 10, 2, None, dpp16(0xB1, false, 0xF)));
    a.inst(dpp(DppOp::Vop2(V2::AddNcU32), 11, 2, Some(2), dpp16(0x111, true, 0xF)));
    a.vop1(V1::MovB32, 12, Operand::Literal(0xDEAD));
    a.inst(dpp(DppOp::Vop1(V1::MovB32), 12, 2, None, dpp16(0x123, false, 0x5)));
    let reverse = (0..8).fold(0u32, |m, j| m | ((7 - j) << (3 * j)));
    a.inst(dpp(DppOp::Vop1(V1::MovB32), 13, 2, None, DppCtrl::Dpp8 { lane_sel: reverse, fi: false }));
}

/// Every invocation writes `index ^ LDS_XOR` to LDS; after a barrier it reads its neighbour
/// (`index ^ 1`), its mirror (`n - 1 - index`, across halves and waves) and `(index + 32) % n`.
fn lds_exchange(a: &mut RdnaAssembler, n: u32) {
    a.vop2(V2::LshlrevB32, 4, int(2), 2);
    a.vop2(V2::XorB32, 7, Operand::Literal(LDS_XOR), 2);
    a.ds(DsOp::WriteB32, 0, 4, 7, 0, 0);
    a.s_barrier();
    a.vop2(V2::XorB32, 5, int(1), 2);
    a.vop2(V2::LshlrevB32, 5, int(2), 5);
    a.ds(DsOp::ReadB32, 10, 5, 0, 0, 0);
    a.vop2(V2::SubNcU32, 5, int(n - 1), 2);
    a.vop2(V2::LshlrevB32, 5, int(2), 5);
    a.ds(DsOp::ReadB32, 11, 5, 0, 0, 0);
    a.vop2(V2::AddNcU32, 5, int(32), 2);
    a.vop2(V2::SubrevNcU32, 8, int(n), 5);
    a.vopc(CmpOp::Gt, false, false, int(n), 5);
    a.vop2(V2::CndmaskB32, 5, Operand::Vgpr(8), 5);
    a.vop2(V2::LshlrevB32, 5, int(2), 5);
    a.ds(DsOp::ReadB32, 12, 5, 0, 0, 0);
}

/// `s_mov_b64 exec, -1` inside an `if`, then the saved mask restored.
fn exec_all(a: &mut RdnaAssembler, _n: u32) {
    if_index_below(a, 10, 10);
    a.vop1(V1::MovB32, 10, int(1));
    a.sop1(S1::MovB64, EXEC, Operand::InlineInt(-1));
    a.vop2(V2::AddNcU32, 11, int(2), 2);
    a.sop1(S1::MovB64, EXEC, Operand::Sgpr(10));
    a.vop1(V1::MovB32, 12, int(3));
}

type Body = fn(&mut RdnaAssembler, u32);
type Check = fn(u32, u32, [u32; 4]) -> Option<String>;

/// `(name, body, CPU expectation for (local index, n, v10..v13))`.
fn kernels() -> Vec<(&'static str, Body, Check)> {
    fn want(got: [u32; 4], exp: [Option<u32>; 4]) -> Option<String> {
        (0..4).any(|k| exp[k].is_some_and(|e| e != got[k])).then(|| format!("got {got:x?}, want {exp:x?}"))
    }
    vec![
        ("saveexec_nest", saveexec_nest, |i, _, g| {
            let v10 = (i < 40) as u32 + 16 * (i < 40 && i % 2 == 0) as u32 + 256 * (i < 20 && i % 2 == 0) as u32;
            want(g, [Some(v10), Some(if i < 33 { 7 } else { 9 }), Some(0), None])
        }),
        ("execz_loop", execz_loop, |i, _, g| {
            let t = (i >> 3) & 7;
            want(g, [Some(3 * t), Some(t * (t + 1) / 2), Some(0), Some(0)])
        }),
        ("remaining_latch", remaining_latch, |i, _, g| want(g, [Some((i & 3) + 5), Some(0), Some(0), Some(0)])),
        ("waterfall", waterfall, |i, _, g| want(g, [Some(5 * (i >> 4)), Some(i >> 4), Some(0), Some(0)])),
        ("waterfall_empty_half", waterfall_empty_half, |i, _, g| {
            let on = matches!(i >> 4, 0 | 6);
            want(g, [Some(0), Some(0), Some(if on { table_word(i >> 2) } else { 0 }), Some(if on { i >> 2 } else { 0 })])
        }),
        ("dpp", dpp_kernel, |i, _, g| want(g, [Some(i ^ 1), None, None, Some((i & !7) | (7 - (i & 7)))])),
        ("lds_exchange", lds_exchange, |i, n, g| {
            want(g, [Some(LDS_XOR ^ (i ^ 1)), Some(LDS_XOR ^ (n - 1 - i)), Some(LDS_XOR ^ ((i + 32) % n)), Some(0)])
        }),
        ("exec_all", exec_all, |i, _, g| want(g, [Some((i < 10) as u32), Some(i + 2), Some(3), Some(0)])),
    ]
}

const LOCALS: [[u32; 3]; 2] = [[128, 1, 1], [8, 6, 1]];

fn compile(words: &[u32], local: [u32; 3], narrow: bool) -> CompiledShader {
    hamlet_spv::set_narrow_wave32_override(Some(narrow));
    hamlet_spv::set_sparse_va_override(Some(false));
    let c = hamlet_spv::compile_rdna_to_spirv(words, &opts(local));
    hamlet_spv::set_narrow_wave32_override(None);
    hamlet_spv::set_sparse_va_override(None);
    let c = c.unwrap_or_else(|e| panic!("compile (narrow {narrow}): {e}"));
    hamlet_spv::validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("spirv-val vulkan1.4 (narrow {narrow}): {e}"));
    c
}

/// Both lowerings of every kernel: verdict `Ok`, Wave64 at subgroup size 64, narrowed at 32,
/// `spirv-val` clean. CPU only.
#[test]
fn parity_kernels_are_accepted_and_narrow_to_subgroup_size_32() {
    for (name, body, _) in kernels() {
        for local in LOCALS {
            let words = kernel(local, body);
            let wide = compile(&words, local, false);
            assert_eq!(
                wide.narrow_wave32.as_ref().map(|r| r.verdict),
                Some(NarrowVerdict::Ok),
                "{name} {local:?}: the verifier must accept the kernel"
            );
            assert!(!wide.narrowed && wide.subgroup_size == 64, "{name}: flag off lowers Wave64");
            let narrow = compile(&words, local, true);
            assert!(narrow.narrowed && narrow.subgroup_size == 32, "{name}: flag on narrows");
        }
    }
}

/// Host-visible output buffer plus one compute dispatch harness on a validation-enabled device.
struct Gpu {
    vk: VkContext,
    layout: vk::PipelineLayout,
    pool: vk::CommandPool,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u32,
    bda: u64,
}

const OUT_DWORDS: usize = (GROUPS * 128 * 4) as usize;

impl Gpu {
    fn new() -> Self {
        let vk = VkContext::new(&VkConfig {
            app_name: "Hamlet-M7V3-NarrowParity".into(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext with Validation=1 + SyncVal");
        assert!(vk.caps.supports_required_subgroup32(vk::ShaderStageFlags::COMPUTE), "compute subgroup size 32");
        let d = &vk.device;
        unsafe {
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(((OUT_DWORDS + TABLE_DWORDS) * 4) as u64)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            let reqs = d.get_buffer_memory_requirements(buf);
            let ty = vk
                .find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
                .unwrap();
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty).push_next(&mut flags),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u32;
            let bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            let pc = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES)];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
                .unwrap();
            Self { vk, layout, pool, buf, mem, ptr, bda }
        }
    }

    /// Dispatch `GROUPS` work groups of `c` (local X `local_x`) and return the output buffer
    /// (pre-filled with `0xFFFF_FFFF`; the table after it holds [`table_word`]).
    fn run(&self, c: &CompiledShader, local_x: u32) -> Vec<u32> {
        let d = &self.vk.device;
        unsafe {
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&c.spirv), None).unwrap();
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(c.subgroup_size);
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            if local_x % c.subgroup_size == 0 {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            let stage = stage.push_next(&mut size);
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)], None)
                .map_err(|e| e.1)
                .expect("compute pipeline")[0];
            std::ptr::write_bytes(self.ptr, 0xFF, OUT_DWORDS);
            for k in 0..TABLE_DWORDS {
                self.ptr.add(OUT_DWORDS + k).write_volatile(table_word(k as u32));
            }
            let cmd = d
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))
                .unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            let mut abi = AbiPushConstants { shader_id: 6, ..Default::default() };
            abi.user_sgprs[0] = self.bda as u32;
            abi.user_sgprs[1] = (self.bda >> 32) as u32;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, abi.as_bytes());
            d.cmd_dispatch(cmd, GROUPS, 1, 1);
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd).unwrap();
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
            {
                let q = self.vk.graphics_queue.lock().unwrap();
                d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
            }
            d.device_wait_idle().unwrap();
            let out = (0..OUT_DWORDS).map(|i| self.ptr.add(i).read_volatile()).collect();
            d.free_command_buffers(self.pool, &[cmd]);
            d.destroy_pipeline(pipe, None);
            d.destroy_shader_module(module, None);
            out
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let d = &self.vk.device;
        unsafe {
            d.destroy_command_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.unmap_memory(self.mem);
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
        }
    }
}

/// Live RX 7800 XT, `Validation=1` + SyncVal: every kernel gives bit-identical output buffers
/// in Wave64 and narrowed mode, in full and partial work groups, and matches its CPU model.
#[test]
fn narrowed_kernels_match_wave64_output_bit_for_bit_validation_clean() {
    let gpu = Gpu::new();
    let validation = std::sync::Arc::clone(&gpu.vk.validation);
    for (name, body, check) in kernels() {
        for local in LOCALS {
            let n = local[0] * local[1];
            let words = kernel(local, body);
            let wide = compile(&words, local, false);
            let narrow = compile(&words, local, true);
            assert!(narrow.narrowed, "{name}: narrowed");
            let a = gpu.run(&wide, local[0]);
            let b = gpu.run(&narrow, local[0]);
            let used = (GROUPS * n * 4) as usize;
            for g in 0..GROUPS {
                for i in 0..n {
                    let at = ((g * n + i) * 4) as usize;
                    let got: [u32; 4] = a[at..at + 4].try_into().unwrap();
                    if let Some(e) = check(i, n, got) {
                        panic!("{name} {local:?} group {g} index {i} (Wave64): {e}");
                    }
                }
            }
            if let Some(i) = (0..used).find(|&i| a[i] != b[i]) {
                let inv = i / 4;
                panic!(
                    "{name} {local:?}: narrowed output differs at invocation {inv} (group {}, index {}): \
                     Wave64 {:x?}, narrowed {:x?}",
                    inv as u32 / n,
                    inv as u32 % n,
                    &a[inv * 4..inv * 4 + 4],
                    &b[inv * 4..inv * 4 + 4]
                );
            }
            assert!(a[used..].iter().all(|&w| w == u32::MAX), "{name}: no writes past the dispatch");
            if name == "saveexec_nest" && n == 128 {
                assert_ne!(a[3], a[64 * 4 + 3], "tg_size wave index differs between guest waves 0 and 1");
            }
            eprintln!("{name} {local:?}: {used} dwords bit-identical (Wave64 vs narrowed)");
        }
    }
    drop(gpu);
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    eprintln!("vvl_errors={errors} vvl_warnings={warnings}");
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}

/// Offline LLPC statistics for the hot `8 x 6 x 1` compute `cc3f6347`, Wave64 (the M7-V2
/// lowering) vs narrowed: builds both pipelines through `hamlet_vk::warm::Warmer` into an
/// in-memory pipeline cache (nothing is written to disk) and logs
/// `VK_KHR_pipeline_executable_properties` (requested subgroup size, VGPRs, SGPRs, scratch, LDS).
/// The driver's executable `subgroupSize` reports the work-group size for compute, so the
/// actual size 32 is shown by the subgroup-geometry conformance test in `hamlet-vk`. Run:
/// `HAMLET_PIPE_STATS=1 cargo test -p hamlet-d3d12x narrow_hot_compute_llpc_stats -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: needs HAMLET_PIPE_STATS=1, the corpus and the GPU"]
fn narrow_hot_compute_llpc_stats() {
    use hamlet_vk::warm::{WarmJob, Warmer};
    assert!(hamlet_vk::pipe_stats_enabled(), "set HAMLET_PIPE_STATS=1");
    let path = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m6p3a1\shaders").join("Compute_cc3f6347de3e5187.bin");
    let raw = std::fs::read(&path).expect("hot-set blob");
    let words: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let cache = std::env::temp_dir().join("hamlet-m7v3-06-no-such-cache.bin");
    let warmer = Warmer::new(&cache).expect("warmer");
    assert!(warmer.compute_subgroup32_supported());
    let local = [8, 6, 1];
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (16 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11) | (16 << 15),
            false,
        )),
        use_page_table: true,
        local_size: local,
        code_va: Some(0x1000_0000),
        ..Default::default()
    };
    for narrow in [false, true] {
        hamlet_spv::set_narrow_wave32_override(Some(narrow));
        let c = hamlet_spv::compile_rdna_to_spirv(&words, &opts);
        hamlet_spv::set_narrow_wave32_override(None);
        let c = c.expect("cc3f6347 compiles");
        hamlet_spv::validate_spirv(&c.spirv).expect("spirv-val vulkan1.4");
        assert_eq!(c.narrowed, narrow);
        assert_eq!(c.subgroup_size, if narrow { 32 } else { 64 });
        let label = format!("cc3f6347-{}", if narrow { "narrowed" } else { "wave64" });
        eprintln!(
            "{label}: requiredSubgroupSize {}, {} SPIR-V words, verdict {:?}",
            c.subgroup_size,
            c.spirv.len(),
            c.narrow_wave32.as_ref().map(|r| r.verdict)
        );
        let t = warmer
            .build_labeled(WarmJob::Compute { spirv: &c.spirv, local_x: local[0], wave: c.subgroup_size }, &label)
            .expect("pipeline");
        eprintln!("{label}: create {:.1} ms", t.create_ms);
    }
}
