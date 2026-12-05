//! Milestone 6 phase 3M-6B: `HAMLET_PIXEL_PRINTF` option plumbing and a live probed dispatch.

use crate::native_compile::{is_probe_hash, parse_probe_spec, probe_for, probe_for_spec};
use hamlet_vk::ash::vk;
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::{Operand, ScalarAlu1Op, VectorAlu1Op};
use hamlet_spv::emit::probe::*;

#[test]
fn probe_spec_parses_hash_and_coordinate() {
    let (h, p) = parse_probe_spec("5dc15bee0b3a8ffb@1280,720").unwrap();
    assert_eq!((h, p.x, p.y), (0x5dc15bee0b3a8ffb, 1280, 720));
    let (h, p) = parse_probe_spec(" 0x3E0FBC972544C3F2 @ 80 , 45 ").unwrap();
    assert_eq!((h, p.x, p.y), (0x3e0fbc972544c3f2, 80, 45));
    for bad in ["", "5dc15bee0b3a8ffb", "zz@1,2", "5dc15bee0b3a8ffb@1", "5dc15bee0b3a8ffb@a,b", "@1,2"] {
        assert!(parse_probe_spec(bad).is_none(), "{bad:?}");
    }
}

#[test]
fn probe_for_matches_only_the_exact_code_hash() {
    let code = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let h = crate::gpu::fnv1a64(&code);
    let spec = format!("{h:016x}@3,4");
    let p = probe_for_spec(&spec, &code).expect("same code");
    assert_eq!((p.x, p.y), (3, 4));
    let mut other = code;
    other[7] ^= 1;
    assert!(probe_for_spec(&spec, &other).is_none(), "different code bytes");
    assert!(probe_for_spec("garbage", &code).is_none());
}

/// The test process does not set `HAMLET_PIXEL_PRINTF`: nothing is probed and no cache is bypassed.
#[test]
fn env_unset_means_no_probe_and_no_bypass() {
    if std::env::var_os("HAMLET_PIXEL_PRINTF").is_some() {
        return;
    }
    assert!(probe_for(&[1, 2, 3, 4]).is_none());
    assert!(!is_probe_hash(0x1234));
}

/// `s_mov_b32 s9, 7; v_mov_b32 v0, 1.0; v_mov_b32 v1, 2.0; s_endpgm` (64-wide group).
fn probe_cs() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.sop1(ScalarAlu1Op::MovB32, hamlet_rdna::ScalarDst::Sgpr(9), Operand::InlineInt(7));
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::InlineFloat(1.0f32.to_bits()));
    a.vop1(VectorAlu1Op::MovB32, 1, Operand::InlineFloat(2.0f32.to_bits()));
    a.s_endpgm();
    a.finish()
}

fn cs_opts(probe: Option<hamlet_ir::ProbeSpec>) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 6 << 1, false)),
        use_page_table: true,
        local_size: [64, 1, 1],
        probe,
        ..Default::default()
    }
}

/// Live RX 7800 XT, VVL + Sync Validation ON: dispatch a probed 1-group compute shader with
/// the diagnostics buffer bound; the thread (5, 0) records its entry SGPRs and exit VGPRs.
#[test]
fn pixel_printf_probe_vvl_clean() {
    use hamlet_vk::frame::AbiPushConstants;
    use hamlet_vk::{VkConfig, VkContext};
    let plain = hamlet_spv::compile_rdna_to_spirv(&probe_cs(), &cs_opts(None)).expect("plain compile");
    let probed = hamlet_spv::compile_rdna_to_spirv(&probe_cs(), &cs_opts(Some(hamlet_ir::ProbeSpec { x: 5, y: 0 }))).expect("probed compile");
    hamlet_spv::validate_spirv(&probed.spirv).expect("spirv-val vulkan1.4 (probe on)");
    assert_ne!(plain.spirv, probed.spirv);

    let vk = VkContext::new(&VkConfig { app_name: "Hamlet-M6P3M6B-PixelPrintf".into(), ..Default::default() }).expect("Vulkan context");
    let validation = std::sync::Arc::clone(&vk.validation);
    let d = &vk.device;
    let diag_bytes = 1024u64;
    let mut dw = [0u32; 256];
    unsafe {
        // Host-visible diagnostics buffer with a device address.
        let buf = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(diag_bytes)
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
        std::ptr::write_bytes(ptr, 0, 256);
        let bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));

        // Pipeline: push constants only.
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(112)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&probed.spirv), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = d
            .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
            .map_err(|e| e.1)
            .expect("compute pipeline")[0];

        let cp = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1)).unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let mut abi = AbiPushConstants { diag_bda: bda, shader_id: 7, ..Default::default() };
        abi.user_sgprs[..6].copy_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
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
    assert_eq!(dw[po], 3, "entry s0..s3, entry s4..s7 and exit: three records from exactly one thread");
    assert_eq!((dw[po + 1], dw[po + 2]), (5, 0), "watched coordinate");
    let rec = |i: usize| -> [u32; 8] { std::array::from_fn(|k| dw[(PROBE_REC / 4) as usize + i * (PROBE_REC_BYTES / 4) as usize + k]) };
    // Record order = claim order: the three records are written by one thread in program order.
    let (r0, r1, r2) = (rec(0), rec(1), rec(2));
    assert_eq!(r0[0], PROBE_TAG_ENTRY0);
    assert_eq!(&r0[1..5], &[0x11, 0x22, 0x33, 0x44], "user SGPRs s0..s3");
    assert!(r0[6] < 64, "aux = lane id: {}", r0[6]);
    assert_eq!(r0[7], 7, "work number = shader_id push constant");
    assert_eq!(r1[0], PROBE_TAG_ENTRY1);
    assert_eq!(&r1[1..3], &[0x55, 0x66], "user SGPRs s4, s5");
    assert_eq!(r2[0], PROBE_TAG_EXIT);
    assert_eq!(&r2[1..5], &[1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0], "exit v0..v3");
    assert!(r2[5] > 0, "pc of s_endpgm");
    assert_eq!(dw[(PROBE_REC / 4) as usize + 3 * (PROBE_REC_BYTES / 4) as usize], 0, "no fourth record");
    let (e, w) = (validation.error_count(), validation.warning_count());
    assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}

/// m6 p3m9: several shaders (`+`) and the pixel lattice (`@grid:PX,PY,OX,OY`).
#[test]
fn probe_targets_parse_shader_lists_and_the_lattice() {
    use crate::native_compile::parse_probe_targets;
    let (h, p) = parse_probe_targets("9e9ed8a186a9c572+aa24f48bea396751 + 0xdfa62d57cf177929@grid:512,360,256,180").unwrap();
    assert_eq!(h, vec![0x9e9ed8a186a9c572, 0xaa24f48bea396751, 0xdfa62d57cf177929]);
    assert_eq!(probe_lattice_axis(p.x), Some((512, 256)));
    assert_eq!(probe_lattice_axis(p.y), Some((360, 180)));
    assert!(probe_is_lattice(p.x, p.y));
    let (h, p) = parse_probe_targets("5dc15bee0b3a8ffb+3e0fbc972544c3f2@7,9").unwrap();
    assert_eq!((h.len(), p.x, p.y), (2, 7, 9));
    assert!(!probe_is_lattice(p.x, p.y));
    let (_, p) = parse_probe_targets("5dc15bee0b3a8ffb@nan").unwrap();
    assert_eq!((p.x, p.y), (PROBE_NAN, PROBE_NAN));
    for bad in ["5dc15bee0b3a8ffb+@1,2", "5dc15bee0b3a8ffb@grid:512,360,256", "5dc15bee0b3a8ffb@grid:512,360,512,0", "5dc15bee0b3a8ffb@grid:0,360,0,0", "+@grid:1,1,0,0"] {
        assert!(parse_probe_targets(bad).is_none(), "{bad:?}");
    }
    // A single-shader spec still parses as before.
    assert_eq!(parse_probe_spec("5dc15bee0b3a8ffb@1280,720").map(|(h, p)| (h, p.x, p.y)), Some((0x5dc15bee0b3a8ffb, 1280, 720)));
}

/// m6 p3m9: `@trace:` is the lattice with the trace flag.
#[test]
fn probe_targets_parse_the_trace_lattice() {
    use crate::native_compile::parse_probe_targets;
    let (h, p) = parse_probe_targets("5ce6a13566a3e7f7+7c27e3651cae110f@trace:320,240,160,120").unwrap();
    assert_eq!(h.len(), 2);
    assert!(probe_is_trace(p.x, p.y));
    assert_eq!((probe_lattice_axis(p.x), probe_lattice_axis(p.y)), (Some((320, 160)), Some((240, 120))));
    let (_, g) = parse_probe_targets("5ce6a13566a3e7f7@grid:320,240,160,120").unwrap();
    assert!(!probe_is_trace(g.x, g.y));
}

/// m6 p3m9: the diagnostic stand-in of the skipped per-light ray-cast shader writes what the
/// shader itself stores without a hit (`f32::MAX` in dword 0 of every record) and nothing else.
#[test]
fn rt_light_range_stand_in_writes_the_shader_miss_value() {
    use crate::cmd::{RT_LIGHT_RANGE_CS, RT_LIGHT_RANGE_SLOT, buffer_view_extent, rt_light_range_miss_records};
    assert_eq!((RT_LIGHT_RANGE_CS, RT_LIGHT_RANGE_SLOT), (0xf54b0bce31dfbd4c, 2));
    // The view measured in the title: guest VA 0x26aaeb00, 384 records of 8 bytes.
    assert_eq!(buffer_view_extent(0x8000026aaeb00, 0x180), (0x26aaeb00, 8, 384));
    let old: Vec<u8> = (0u8..24).collect();
    let new = rt_light_range_miss_records(&old, 8);
    assert_eq!(new.len(), 24);
    for (i, rec) in new.chunks_exact(8).enumerate() {
        assert_eq!(u32::from_le_bytes(rec[..4].try_into().unwrap()), 0x7f7f_ffff, "record {i}: f32::MAX");
        assert_eq!(&rec[4..], &old[i * 8 + 4..i * 8 + 8], "record {i}: second dword untouched");
    }
    // The lighting test `range >= distance along the light axis` then passes for any distance.
    assert!(f32::from_bits(0x7f7f_ffff) >= 14.196);
    assert!(0.0f32 < 14.196, "the unwritten buffer (0) fails it: the measured dark scene");
    // A stride below one dword leaves the bytes alone.
    assert_eq!(rt_light_range_miss_records(&old, 2), old);
}
