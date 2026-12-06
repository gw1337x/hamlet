//! Milestone 6 phase 3M-10: live RX 7800 XT (VVL + SyncVal) verification of clean-room RDNA 2
//! `BvhIntersectRay` (32-bit) & `Bvh64IntersectRay` (64-bit) lowering, plus non-BVH SPIR-V
//! byte-identity check against the pre-3M-10 pack (`4ed1ec9e03e60e9e.pack`).

use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;
use hamlet_spv::emit::GUEST_TABLE_PAGES;
use hamlet_vk::ash::vk;
use hamlet_vk::frame::AbiPushConstants;
use hamlet_vk::{VkConfig, VkContext};

const BVH_INVALID: u32 = 0xFFFF_FFFF;
const GUEST_BASE: u64 = 0x0200_0000; // page 512 (mapped, above STORE_GUARD_PAGES=256)
const UNMAPPED_VA: u64 = 0x0210_0040; // page 528 (unmapped -> zero page)

fn f32_to_f16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0 {
        return sign;
    }
    if exp == 255 {
        return sign | 0x7C00;
    }
    let e16 = exp - 127 + 15;
    if e16 <= 0 {
        return sign;
    }
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    sign | ((e16 as u16) << 10) | ((mant >> 13) as u16)
}

fn pack_f16x2(a: f32, b: f32) -> u32 {
    (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
}

/// Build a compute kernel that runs `op` (`BvhIntersectRay` or `Bvh64IntersectRay`) per lane `v0`.
/// User SGPRs:
/// - `s[0..3]`: 4-dword BVH resource descriptor (`srsrc`)
/// - `s[4:5]`: guest VA of per-lane input array (16 dwords = 64 B per lane)
/// - `s[6:7]`: guest VA of per-lane output array (4 dwords = 16 B per lane)
///
/// Per-lane input (16 dwords):
/// - `BvhIntersectRay`: `dw[0]=node_ptr32, dw[1]=ray_extent, dw[2..5]=origin, dw[5..8]=dir, dw[8..11]=inv_dir`
/// - `Bvh64IntersectRay`: `dw[0..2]=node_ptr64, dw[2]=ray_extent, dw[3..6]=origin, dw[6..9]=dir, dw[9..12]=inv_dir`
fn bvh_test_kernel(op: MimgOp) -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    // v1 = v0 << 6 (64 B stride into input buffer)
    a.vop2(VectorAlu2Op::LshlrevB32, 1, Operand::InlineInt(6), 0);
    // Load 12 input dwords into v[10..22] from s[4:5] + v1
    a.global_mem(GlobalMemOp::LoadDwordx4, 10, 1, 0, Some(4), 0);
    a.global_mem(GlobalMemOp::LoadDwordx4, 14, 1, 0, Some(4), 16);
    a.global_mem(GlobalMemOp::LoadDwordx4, 18, 1, 0, Some(4), 32);

    let vaddr = match op {
        MimgOp::BvhIntersectRay => [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 0],
        MimgOp::Bvh64IntersectRay => [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0],
        _ => unreachable!(),
    };
    a.inst(Inst::Mimg(MimgInst {
        op,
        vdata: 24,
        vaddr,
        nsa_dwords: 3,
        srsrc: 0,
        ssamp: 0,
        dmask: 0xF,
        dim: MimgDim::D1,
        unrm: true,
        glc: false,
        slc: false,
        dlc: false,
        r128: true,
        tfe: false,
        lwe: false,
        a16: false,
        d16: false,
    }));

    // v2 = v0 << 4 (16 B stride into output buffer), store v[24..28] to s[6:7] + v2
    a.vop2(VectorAlu2Op::LshlrevB32, 2, Operand::InlineInt(4), 0);
    a.global_mem(GlobalMemOp::StoreDwordx4, 0, 2, 24, Some(6), 0);
    a.s_endpgm();
    a.finish()
}

fn fill_bvh_nodes(page: &mut [u32]) {
    let put_f32 = |buf: &mut [u32], byte_off: usize, vals: &[f32]| {
        let base = byte_off / 4;
        for (i, &v) in vals.iter().enumerate() {
            buf[base + i] = v.to_bits();
        }
    };

    // +0x40 (chunk 1, ptr = (1 << 3) | 5 = 13): Box32 (128 B)
    let b32 = 0x40 / 4;
    page[b32] = 0x101; // far hit
    page[b32 + 1] = 0x201; // miss
    page[b32 + 2] = 0x301; // near hit
    page[b32 + 3] = BVH_INVALID; // invalid child (huge box, must be rejected)
    put_f32(page, 0x40 + 16, &[-1.0, -1.0, 10.0, 1.0, 1.0, 12.0]);
    put_f32(page, 0x40 + 40, &[5.0, 5.0, 5.0, 6.0, 6.0, 6.0]);
    put_f32(page, 0x40 + 64, &[-1.0, -1.0, 2.0, 1.0, 1.0, 4.0]);
    put_f32(page, 0x40 + 88, &[-10.0, -10.0, -10.0, 10.0, 10.0, 10.0]);

    // +0xC0 (chunk 3, ptr = (3 << 3) | 4 = 28): Box16 (64 B)
    let b16 = 0xC0 / 4;
    page[b16] = 0x401; // NaN box -> must miss
    page[b16 + 1] = 0x501; // far hit [8..9]
    page[b16 + 2] = 0x601; // near hit [3..4]
    page[b16 + 3] = 0x701; // miss [10..11]
    // child 0: NaN
    page[b16 + 4] = pack_f16x2(f32::NAN, f32::NAN);
    page[b16 + 5] = pack_f16x2(f32::NAN, f32::NAN);
    page[b16 + 6] = pack_f16x2(f32::NAN, f32::NAN);
    // child 1: (-1,-1,8)..(1,1,9)
    page[b16 + 7] = pack_f16x2(-1.0, -1.0);
    page[b16 + 8] = pack_f16x2(8.0, 1.0);
    page[b16 + 9] = pack_f16x2(1.0, 9.0);
    // child 2: (-1,-1,3)..(1,1,4)
    page[b16 + 10] = pack_f16x2(-1.0, -1.0);
    page[b16 + 11] = pack_f16x2(3.0, 1.0);
    page[b16 + 12] = pack_f16x2(1.0, 4.0);
    // child 3: (10,10,10)..(11,11,11)
    page[b16 + 13] = pack_f16x2(10.0, 10.0);
    page[b16 + 14] = pack_f16x2(10.0, 11.0);
    page[b16 + 15] = pack_f16x2(11.0, 11.0);

    // +0x100 (chunk 4, ptr = 32 for tri0, 33 for tri1): Triangle node (64 B)
    // v0=(0,0,5), v1=(0,4,5), v2=(4,0,5), v3=(4,4,5)
    put_f32(
        page,
        0x100,
        &[0.0, 0.0, 5.0, 0.0, 4.0, 5.0, 4.0, 0.0, 5.0, 4.0, 4.0, 5.0],
    );
}

fn fill_ray_lane(
    page: &mut [u32],
    in_off_bytes: usize,
    lane: usize,
    is_64: bool,
    ptr64: u64,
    extent: f32,
    origin: [f32; 3],
    dir: [f32; 3],
) {
    let inv = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
    let base = (in_off_bytes + lane * 64) / 4;
    let mut i = base;
    if is_64 {
        page[i] = ptr64 as u32;
        page[i + 1] = (ptr64 >> 32) as u32;
        i += 2;
    } else {
        page[i] = ptr64 as u32;
        i += 1;
    }
    page[i] = extent.to_bits();
    i += 1;
    for v in origin.into_iter().chain(dir).chain(inv) {
        page[i] = v.to_bits();
        i += 1;
    }
}

fn run_bvh_live(op: MimgOp) -> (Vec<[u32; 4]>, u64, u64) {
    let is_64 = op == MimgOp::Bvh64IntersectRay;
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (8 << 1) | (1 << 7),
            true,
        )),
        use_page_table: true,
        local_size: [8, 1, 1],
        // Test constructs a manual legacy 64 KiB page table (`pt_buf`).
        sparse_va: Some(false),
        ..Default::default()
    };
    let compiled = hamlet_spv::compile_rdna_to_spirv(&bvh_test_kernel(op), &opts).expect("compile");
    assert!(!compiled.uses_ray_query);
    hamlet_spv::validate_spirv(&compiled.spirv).expect("spirv-val vulkan1.4");

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-M6P3M10-BVH4".into(),
        ..Default::default()
    })
    .expect("Vulkan context");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;

    let pt_bytes = ((GUEST_TABLE_PAGES as usize + 2) * 8) as u64;
    let page_bytes = 65536u64;

    let mut out_lanes = vec![[0u32; 4]; 8];
    unsafe {
        let mk_buf = |size: u64| -> (vk::Buffer, vk::DeviceMemory, *mut u8, u64) {
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                        )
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
            let mut flags =
                vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(ty)
                        .push_next(&mut flags),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = d
                .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .unwrap() as *mut u8;
            let bda =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            (buf, mem, ptr, bda)
        };

        let (pt_buf, pt_mem, pt_ptr, pt_bda) = mk_buf(pt_bytes);
        let (zero_buf, zero_mem, zero_ptr, zero_bda) = mk_buf(page_bytes);
        let (data_buf, data_mem, data_ptr, data_bda) = mk_buf(page_bytes);

        std::ptr::write_bytes(zero_ptr, 0, page_bytes as usize);
        std::ptr::write_bytes(data_ptr, 0, page_bytes as usize);

        // Initialize every page table entry to the zero page, then map page 16 (`GUEST_BASE`).
        let pt_slice =
            std::slice::from_raw_parts_mut(pt_ptr as *mut u64, GUEST_TABLE_PAGES as usize + 2);
        pt_slice.fill(zero_bda);
        pt_slice[(GUEST_BASE >> 16) as usize] = data_bda;

        let page_u32 = std::slice::from_raw_parts_mut(data_ptr as *mut u32, (page_bytes / 4) as usize);
        fill_bvh_nodes(page_u32);

        let in_off = 0x1000usize;
        let out_off = 0x2000usize;

        let ptr = |chunk: u64, ty: u64| -> u64 {
            if is_64 {
                ((GUEST_BASE + (chunk << 6)) >> 3) | ty
            } else {
                (chunk << 3) | ty
            }
        };
        let unmapped_ptr = if is_64 {
            (UNMAPPED_VA >> 3) | 5
        } else {
            (((UNMAPPED_VA - GUEST_BASE) >> 6) << 3) | 5
        };

        // Lane 0: Box32 hit (far, miss, near, invalid) -> sorted [near=0x301, far=0x101, inv, inv]
        fill_ray_lane(page_u32, in_off, 0, is_64, ptr(1, 5), 100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 1: Box16 hit (NaN, far, near, miss) -> sorted [near=0x601, far=0x501, inv, inv]
        fill_ray_lane(page_u32, in_off, 1, is_64, ptr(3, 4), 100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 2: Triangle type 0 front-face hit at (1, 1, 5) -> t=5, u=0.25, v=0.25, t_den=+16
        fill_ray_lane(page_u32, in_off, 2, is_64, ptr(4, 0), 100.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 3: Triangle type 0 miss at (3, 3, 5) -> [+Inf, 1.0, 0, 0]
        fill_ray_lane(page_u32, in_off, 3, is_64, ptr(4, 0), 100.0, [3.0, 3.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 4: Triangle type 1 (v1,v3,v2) front-face hit at (3, 3, 5) -> t=5, u=0.5, v=0.25, t_den=+16
        fill_ray_lane(page_u32, in_off, 4, is_64, ptr(4, 1), 100.0, [3.0, 3.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 5: Triangle type 0 back-face hit from z=10 looking -Z -> t=5, u=0.25, v=0.25, t_den=-16
        fill_ray_lane(page_u32, in_off, 5, is_64, ptr(4, 0), 100.0, [1.0, 1.0, 10.0], [0.0, 0.0, -1.0]);
        // Lane 6: Invalid 0xFFFFFFFF node -> [0xFFFFFFFF; 4]
        fill_ray_lane(page_u32, in_off, 6, is_64, u64::MAX, 100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        // Lane 7: Unmapped page Box32 -> [0xFFFFFFFF; 4] with 0 GPU faults
        fill_ray_lane(page_u32, in_off, 7, is_64, unmapped_ptr, 100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);

        let pc = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(112)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc),
                None,
            )
            .unwrap();
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&compiled.spirv), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            )
            .map_err(|e| e.1)
            .expect("compute pipeline")[0];

        let cp = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();

        let in_va = GUEST_BASE + in_off as u64;
        let out_va = GUEST_BASE + out_off as u64;
        let sr0 = if is_64 { 0 } else { (GUEST_BASE >> 8) as u32 };
        let sr1 = 0x8000_0000u32; // box_sort_en = 1
        let sr2 = 0xFFFF_FFFFu32;
        let sr3 = 0x8900_03FFu32; // heuristic = 0 (closest)
        let mut abi = AbiPushConstants {
            page_table_bda: pt_bda,
            ..Default::default()
        };
        abi.user_sgprs[..8].copy_from_slice(&[
            sr0,
            sr1,
            sr2,
            sr3,
            in_va as u32,
            (in_va >> 32) as u32,
            out_va as u32,
            (out_va >> 32) as u32,
        ]);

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

        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
        {
            let q = vk.graphics_queue.lock().unwrap();
            d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
        }
        d.device_wait_idle().unwrap();

        let out_ptr = (data_ptr as *const u32).add(out_off / 4);
        for (lane, dst) in out_lanes.iter_mut().enumerate() {
            for k in 0..4 {
                dst[k] = out_ptr.add(lane * 4 + k).read_volatile();
            }
        }

        d.destroy_command_pool(cp, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        for (buf, mem) in [(data_buf, data_mem), (zero_buf, zero_mem), (pt_buf, pt_mem)] {
            d.unmap_memory(mem);
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
    }

    (out_lanes, validation.error_count(), validation.warning_count())
}

fn assert_bvh_lanes(tag: &str, lanes: &[[u32; 4]]) {
    // Lane 0: Box32 sorted closest-first
    assert_eq!(lanes[0], [0x301, 0x101, BVH_INVALID, BVH_INVALID], "{tag} Box32");
    // Lane 1: Box16 sorted closest-first (NaN rejected)
    assert_eq!(lanes[1], [0x601, 0x501, BVH_INVALID, BVH_INVALID], "{tag} Box16");

    // Lane 2: Triangle type 0 front-face hit
    let [t_num, t_den, u_num, v_num] = lanes[2].map(f32::from_bits);
    assert!(t_den > 0.0, "{tag} tri0 front-face t_den={t_den}");
    assert!((t_num / t_den - 5.0).abs() < 1e-4, "{tag} tri0 t={}", t_num / t_den);
    assert!((u_num / t_den - 0.25).abs() < 1e-4, "{tag} tri0 u={}", u_num / t_den);
    assert!((v_num / t_den - 0.25).abs() < 1e-4, "{tag} tri0 v={}", v_num / t_den);

    // Lane 3: Triangle type 0 miss -> (+Inf, 1.0, 0.0, 0.0)
    assert_eq!(lanes[3], [0x7F80_0000, 0x3F80_0000, 0, 0], "{tag} tri0 miss");

    // Lane 4: Triangle type 1 (v1,v3,v2) front-face hit
    let [t_num, t_den, u_num, v_num] = lanes[4].map(f32::from_bits);
    assert!(t_den > 0.0, "{tag} tri1 front-face t_den={t_den}");
    assert!((t_num / t_den - 5.0).abs() < 1e-4, "{tag} tri1 t={}", t_num / t_den);
    assert!((u_num / t_den - 0.5).abs() < 1e-4, "{tag} tri1 u={}", u_num / t_den);
    assert!((v_num / t_den - 0.25).abs() < 1e-4, "{tag} tri1 v={}", v_num / t_den);

    // Lane 5: Triangle type 0 back-face hit (t_den < 0)
    let [t_num, t_den, u_num, v_num] = lanes[5].map(f32::from_bits);
    assert!(t_den < 0.0, "{tag} tri0 back-face t_den={t_den}");
    assert!((t_num / t_den - 5.0).abs() < 1e-4, "{tag} tri0 bf t={}", t_num / t_den);
    assert!((u_num / t_den - 0.25).abs() < 1e-4, "{tag} tri0 bf u={}", u_num / t_den);
    assert!((v_num / t_den - 0.25).abs() < 1e-4, "{tag} tri0 bf v={}", v_num / t_den);

    // Lane 6: Invalid node -> [0xFFFFFFFF; 4]
    assert_eq!(lanes[6], [BVH_INVALID; 4], "{tag} invalid node");
    // Lane 7: Unmapped page -> [0xFFFFFFFF; 4]
    assert_eq!(lanes[7], [BVH_INVALID; 4], "{tag} unmapped node");
}

#[test]
fn bvh_intersect_ray_32_and_64_live_gpu_vvl_syncval_clean() {
    let (lanes32, e32, w32) = run_bvh_live(MimgOp::BvhIntersectRay);
    assert_eq!((e32, w32), (0, 0), "VVL/SyncVal errors/warnings (BvhIntersectRay)");
    assert_bvh_lanes("BvhIntersectRay", &lanes32);

    let (lanes64, e64, w64) = run_bvh_live(MimgOp::Bvh64IntersectRay);
    assert_eq!((e64, w64), (0, 0), "VVL/SyncVal errors/warnings (Bvh64IntersectRay)");
    assert_bvh_lanes("Bvh64IntersectRay", &lanes64);
}

#[test]
fn non_bvh_shader_spirv_is_byte_identical_to_previous_pack() {
    let cache = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m6p3h\cache\v1");
    let pack_path = cache.join(r"spirv\4ed1ec9e03e60e9e.pack");
    let code_dir = cache.join("code");
    if !pack_path.exists() || !code_dir.exists() {
        return;
    }
    let pack_bytes = std::fs::read(&pack_path).expect("read prev pack");
    // A format-1 pack (written before M7-V3 added the subgroup size) no longer decodes.
    let Some((prev_map, _)) = crate::spirv_disk::scan(&pack_bytes, 0x4ed1_ec9e_03e6_0e9eu64) else {
        return;
    };
    let mut checked = 0usize;
    for (&(kind, key), entry) in &prev_map {
        if kind != crate::spirv_disk::KIND_COMPUTE {
            continue;
        }
        let Ok(prev) = entry else { continue };
        let code_hash = key[0];
        let code_path = code_dir.join(format!("{code_hash:016x}.bin"));
        let Ok(code) = std::fs::read(&code_path) else {
            continue;
        };
        let rsrc1 = (key[1] >> 32) as u32;
        let rsrc2 = key[1] as u32;
        let tx = (key[2] & 0x1F_FFFF) as u32;
        let ty = ((key[2] >> 21) & 0x1F_FFFF) as u32;
        let tz = ((key[2] >> 42) & 0x1F_FFFF) as u32;
        let wave32 = (key[2] >> 63) != 0;
        let regs = crate::native_compile::ComputeRegs {
            rsrc1,
            rsrc2,
            threads: [tx, ty, tz],
            wave32,
        };
        let code_va = (key[3] != 0).then_some(key[3]);
        let fresh = crate::native_compile::compile_native_compute(&code, &regs, code_va)
            .unwrap_or_else(|e| panic!("recompile non-BVH 0x{code_hash:016x}: {e}"));
        assert_eq!(
            fresh, prev.modules[0],
            "non-BVH compute shader 0x{code_hash:016x} SPIR-V diverged from 4ed1ec9e03e60e9e.pack!"
        );
        checked += 1;
        if checked >= 20 {
            break;
        }
    }
    assert!(
        checked >= 20,
        "expected >= 20 non-BVH shaders verified against previous pack, got {checked}"
    );
}
