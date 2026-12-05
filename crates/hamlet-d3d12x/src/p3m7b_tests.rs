//! Milestone 6 phase 3M-7B: `f32` denormals follow the wave's `FLOAT_MODE` on the live GPU, and
//! the `HAMLET_PIXEL_PRINTF=<hash>@nan` spec.
//!
//! The title's screen-space scattering pixel shader divides by a weight sum behind a
//! `sum == 0` guard. Hamlet compiled every module `DenormPreserve 32`; the title's waves run
//! with `f32` denormals flushed (`FLOAT_MODE` `0xC0` / `0xCC`), so on the console an underflowed
//! sum is 0 and takes the guard, while here it stayed a denormal and `rcp` returned +Inf.

use crate::native_compile::parse_probe_spec;
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{Operand, VectorAlu1Op, VectorAlu2Op};
use hamlet_spv::emit::probe::*;
use hamlet_vk::ash::vk;

const DENORM: u32 = 0x0001_16c2; // 1e-40
const SMALL: u32 = 0x1e3c_e508; // 1e-20

/// ```text
/// v_mov_b32 v0, s0          ; s0 = 1e-40 (a denormal), moved as bits
/// v_add_f32 v1, v0, v0      ; denormal in
/// v_mov_b32 v2, s1          ; s1 = 1e-20
/// v_mul_f32 v2, v2, v2      ; denormal out (1e-40)
/// v_rcp_f32 v3, v1          ; the title's pattern: rcp of an underflowed sum
/// s_endpgm
/// ```
fn denorm_cs() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::Sgpr(0));
    a.vop2(VectorAlu2Op::AddF32, 1, Operand::Vgpr(0), 0);
    a.vop1(VectorAlu1Op::MovB32, 2, Operand::Sgpr(1));
    a.vop2(VectorAlu2Op::MulF32, 2, Operand::Vgpr(2), 2);
    a.vop1(VectorAlu1Op::RcpF32, 3, Operand::Vgpr(1));
    a.s_endpgm();
    a.finish()
}

/// Run `denorm_cs` compiled with `FLOAT_MODE = float_mode` once and return thread (5, 0)'s
/// exit `v0..v3` (through the `HAMLET_PIXEL_PRINTF` probe), plus the VVL error / warning counts.
fn run(float_mode: u32) -> ([u32; 4], u64, u64) {
    use hamlet_vk::frame::AbiPushConstants;
    use hamlet_vk::{VkConfig, VkContext};
    let opts = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, float_mode << 12, 6 << 1, false)),
        use_page_table: true,
        local_size: [64, 1, 1],
        probe: Some(hamlet_ir::ProbeSpec { x: 5, y: 0 }),
        ..Default::default()
    };
    let m = hamlet_spv::compile_rdna_to_spirv(&denorm_cs(), &opts).expect("compile");
    hamlet_spv::validate_spirv(&m.spirv).expect("spirv-val vulkan1.4");

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-M6P3M7B-Denorm".into(), ..Default::default() }).expect("Vulkan context");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;
    let dwords = (PROBE_END / 4) as usize;
    let mut dw = vec![0u32; dwords];
    unsafe {
        let buf = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(PROBE_END)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .unwrap();
        let reqs = d.get_buffer_memory_requirements(buf);
        let ty = vk
            .find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::empty())
            .unwrap();
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = d
            .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty).push_next(&mut flags), None)
            .unwrap();
        d.bind_buffer_memory(buf, mem, 0).unwrap();
        let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u32;
        std::ptr::write_bytes(ptr, 0, dwords);
        let bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));

        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(112)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&m.spirv), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = d
            .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
            .map_err(|e| e.1)
            .expect("compute pipeline")[0];

        let cp = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1)).unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let mut abi = AbiPushConstants { diag_bda: bda, shader_id: 9, ..Default::default() };
        abi.user_sgprs[..2].copy_from_slice(&[DENORM, SMALL]);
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
        for (i, w) in dw.iter_mut().enumerate() {
            *w = ptr.add(i).read_volatile();
        }
        d.unmap_memory(mem);
        d.destroy_command_pool(cp, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_buffer(buf, None);
        d.free_memory(mem, None);
    }
    let po = (PROBE_COUNT / 4) as usize;
    assert_eq!(dw[po], 3, "entry s0..s3, entry s4..s7 and exit records of thread (5, 0)");
    let b = (PROBE_REC / 4) as usize + 2 * (PROBE_REC_BYTES / 4) as usize;
    assert_eq!(dw[b], PROBE_TAG_EXIT);
    ([dw[b + 1], dw[b + 2], dw[b + 3], dw[b + 4]], validation.error_count(), validation.warning_count())
}

/// Live RX 7800 XT, VVL + Sync Validation ON. `FLOAT_MODE 0xC0` (the title's waves): a denormal
/// input and a denormal result are 0, a plain move keeps its bits, and `rcp` of the flushed sum
/// is the +Inf the title's `sum == 0` guard is written for. `FLOAT_MODE 0xF0`: both survive.
#[test]
fn f32_denormals_follow_float_mode_on_the_gpu_vvl_clean() {
    let (flush, e, w) = run(0xC0);
    assert_eq!((e, w), (0, 0), "VVL messages (flush)");
    assert_eq!(flush[0], DENORM, "v_mov_b32 is not a float operation: bits kept");
    assert_eq!(flush[1] & 0x7fff_ffff, 0, "denormal + denormal with f32 flush: {:#010x}", flush[1]);
    assert_eq!(flush[2] & 0x7fff_ffff, 0, "1e-20 * 1e-20 with f32 flush: {:#010x}", flush[2]);
    assert_eq!(flush[3] & 0x7fff_ffff, 0x7f80_0000, "rcp(0) = Inf: {:#010x}", flush[3]);

    let (keep, e, w) = run(0xF0);
    assert_eq!((e, w), (0, 0), "VVL messages (preserve)");
    assert_eq!(keep[0], DENORM);
    assert_eq!(keep[1], 2 * DENORM, "denormal + denormal preserved: {:#010x}", keep[1]);
    assert!(keep[2] != 0 && keep[2] < 0x0080_0000, "1e-20 * 1e-20 stays a denormal: {:#010x}", keep[2]);
}

#[test]
fn nan_birth_spec_parses() {
    let (h, p) = parse_probe_spec("b5030b3286ca7ede@nan").expect("nan spec");
    assert_eq!(h, 0xb503_0b32_86ca_7ede);
    assert_eq!((p.x, p.y), (PROBE_NAN, PROBE_NAN));
    assert_eq!(parse_probe_spec("0f48228dfb0b2e47@1280,720").map(|(_, p)| (p.x, p.y)), Some((1280, 720)));
    assert!(parse_probe_spec("0f48228dfb0b2e47@nope").is_none());
}
