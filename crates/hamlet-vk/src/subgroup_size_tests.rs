//! M7-V3 ticket 02: pipelines request the subgroup size carried by the compiled artifact
//! (`hamlet_spv::CompiledShader::subgroup_size`), for the mesh stage as for compute, and the
//! device reports per stage whether `requiredSubgroupSize = 32` is available.
//! M7-V3 ticket 06: at `requiredSubgroupSize = 32` the device maps invocation `i` to lane
//! `i & 31` of subgroup `i >> 5` (the Wave32 Narrowing half selector depends on it).

use crate::pipeline::{self, GraphicsState, MeshStage, PassFormats};
use crate::{VkConfig, VkContext, required_subgroup32_stages};
use ash::vk;

const MESH_EXT: vk::ShaderStageFlags = vk::ShaderStageFlags::MESH_EXT;
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
/// Work-group X of the test mesh module (the NGG lowering's 128).
const MESH_LOCAL_X: u32 = 128;

#[test]
fn required_subgroup32_stages_follow_the_vulkan_properties() {
    let both = MESH_EXT | COMPUTE;
    let rdna3 = vk::ShaderStageFlags::ALL;
    assert_eq!(required_subgroup32_stages(true, rdna3, 32, 64, true), both, "RDNA 3");
    assert_eq!(required_subgroup32_stages(true, rdna3, 32, 64, false), COMPUTE, "no mesh stage");
    assert_eq!(required_subgroup32_stages(false, rdna3, 32, 64, true), vk::ShaderStageFlags::empty(), "subgroupSizeControl off");
    assert_eq!(required_subgroup32_stages(true, rdna3, 64, 64, true), vk::ShaderStageFlags::empty(), "minSubgroupSize 64");
    assert_eq!(required_subgroup32_stages(true, rdna3, 8, 16, true), vk::ShaderStageFlags::empty(), "maxSubgroupSize 16");
    assert_eq!(required_subgroup32_stages(true, COMPUTE | vk::ShaderStageFlags::FRAGMENT, 32, 64, true), COMPUTE, "mesh not in requiredSubgroupSizeStages");
    assert_eq!(required_subgroup32_stages(true, MESH_EXT, 4, 128, true), MESH_EXT, "compute not in requiredSubgroupSizeStages");
}

/// SPIR-V 1.6 assembler for the two test modules.
fn inst(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | u32::from(op));
    out.extend_from_slice(operands);
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    b.resize(b.len().div_ceil(4) * 4, 0);
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Empty `main` of `model` with `modes` (each `[mode, literals..]`); `mesh` adds the mesh
/// capability, extension and a zero-output `OpSetMeshOutputsEXT`.
fn empty_module(model: u32, modes: &[&[u32]], mesh: bool) -> Vec<u32> {
    const VOID: u32 = 1;
    const FN_TY: u32 = 2;
    const MAIN: u32 = 3;
    const LABEL: u32 = 4;
    const U32: u32 = 5;
    const ZERO: u32 = 6;
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 7, 0];
    inst(&mut w, 17, &[1]); // OpCapability Shader
    if mesh {
        inst(&mut w, 17, &[5283]); // OpCapability MeshShadingEXT
        inst(&mut w, 10, &string_words("SPV_EXT_mesh_shader")); // OpExtension
    }
    inst(&mut w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut ep = vec![model, MAIN];
    ep.extend(string_words("main"));
    inst(&mut w, 15, &ep); // OpEntryPoint
    for m in modes {
        let mut ops = vec![MAIN];
        ops.extend_from_slice(m);
        inst(&mut w, 16, &ops); // OpExecutionMode
    }
    inst(&mut w, 19, &[VOID]); // OpTypeVoid
    inst(&mut w, 33, &[FN_TY, VOID]); // OpTypeFunction
    inst(&mut w, 21, &[U32, 32, 0]); // OpTypeInt 32 unsigned
    inst(&mut w, 43, &[U32, ZERO, 0]); // OpConstant 0
    inst(&mut w, 54, &[VOID, MAIN, 0, FN_TY]); // OpFunction
    inst(&mut w, 248, &[LABEL]); // OpLabel
    if mesh {
        inst(&mut w, 5295, &[ZERO, ZERO]); // OpSetMeshOutputsEXT 0 0
    }
    inst(&mut w, 253, &[]); // OpReturn
    inst(&mut w, 56, &[]); // OpFunctionEnd
    w
}

fn compute_module(local: [u32; 3]) -> Vec<u32> {
    empty_module(5, &[&[17, local[0], local[1], local[2]]], false) // GLCompute, LocalSize
}

fn mesh_module() -> Vec<u32> {
    // MeshEXT; LocalSize 128 1 1, OutputVertices 3, OutputPrimitivesEXT 1, OutputTrianglesEXT.
    empty_module(5365, &[&[17, MESH_LOCAL_X, 1, 1], &[26, 3], &[5270, 1], &[5298]], true)
}

/// The compiled-artifact metadata pipeline creation consumes: SPIR-V, work-group X and the
/// artifact's `subgroup_size`.
struct Artifact {
    spirv: Vec<u32>,
    local_x: u32,
    subgroup_size: u32,
}

/// Log `(stage, subgroupSize)` of every executable of `pipeline`. Informational only: on this
/// driver graphics executables report 0 and an empty 128-wide compute reports 128 whatever was
/// requested, so the property is not an observable of the requested size.
fn log_executables(vk: &VkContext, pipeline: vk::Pipeline, kind: &str, local_x: u32, requested: u32) {
    let ext = vk.khr_pipeline_executable_properties.as_ref().expect("VK_KHR_pipeline_executable_properties");
    let execs = unsafe { ext.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline)) }
        .expect("vkGetPipelineExecutablePropertiesKHR");
    let sizes: Vec<_> = execs.iter().map(|e| (e.stages, e.subgroup_size)).collect();
    eprintln!("{kind} local X {local_x} requested subgroup size {requested}: executables {sizes:?}");
}

/// Mesh and compute pipelines build from artifacts at subgroup sizes 64 and 32 with `0` VVL /
/// SyncVal messages. VVL checks each request against `requiredSubgroupSizeStages`,
/// `[minSubgroupSize, maxSubgroupSize]` and, with `REQUIRE_FULL_SUBGROUPS`, local X.
#[test]
fn mesh_and_compute_pipelines_request_the_artifact_subgroup_size_validation_clean() {
    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-M7V3-SubgroupSize".into(),
        enable_validation: true,
        enable_sync_validation: true,
        enable_pipeline_executable_properties: true,
        ..Default::default()
    })
    .expect("VkContext with Validation=1 + SyncVal");
    let validation = std::sync::Arc::clone(&vk.validation);
    assert!(vk.caps.has_mesh_shader, "RX 7800 XT runs MeshEXT");
    assert!(vk.caps.supports_required_subgroup32(MESH_EXT), "RX 7800 XT: mesh stage can request subgroup size 32");
    assert!(vk.caps.supports_required_subgroup32(COMPUTE), "RX 7800 XT: compute stage can request subgroup size 32");
    let d = &vk.device;
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }.expect("pipeline layout");
    let module = |words: &[u32]| {
        crate::spirv::tests::spirv_val("m7v3-subgroup", words);
        unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.expect("shader module")
    };

    for subgroup_size in [64, 32] {
        // Mesh: 128 x 1 x 1, full subgroups at both sizes.
        let ms = Artifact { spirv: mesh_module(), local_x: MESH_LOCAL_X, subgroup_size };
        let m = module(&ms.spirv);
        let pass = PassFormats { colors: Vec::new(), depth: vk::Format::UNDEFINED };
        let p = pipeline::create_mesh_pipeline(
            d,
            vk::PipelineCache::null(),
            layout,
            &pass,
            m,
            None,
            &GraphicsState::default(),
            false,
            pipeline::eds_enabled(),
            false,
            MeshStage { local_x: ms.local_x, subgroup_size: ms.subgroup_size },
        )
        .unwrap_or_else(|e| panic!("mesh pipeline at subgroup size {subgroup_size}: {e:#}"));
        log_executables(&vk, p, "mesh", ms.local_x, subgroup_size);
        unsafe {
            d.destroy_pipeline(p, None);
            d.destroy_shader_module(m, None);
        }

        // Compute: 128 x 1 x 1 (full subgroups) and 8 x 6 x 1 (partial last subgroup).
        for local in [[128, 1, 1], [8, 6, 1]] {
            let cs = Artifact { spirv: compute_module(local), local_x: local[0], subgroup_size };
            let m = module(&cs.spirv);
            let p = pipeline::create_compute_pipeline(d, vk::PipelineCache::null(), layout, m, cs.local_x, cs.subgroup_size)
                .unwrap_or_else(|e| panic!("compute {local:?} pipeline at subgroup size {subgroup_size}: {e:#}"));
            log_executables(&vk, p, "compute", cs.local_x, subgroup_size);
            unsafe {
                d.destroy_pipeline(p, None);
                d.destroy_shader_module(m, None);
            }
        }
    }
    unsafe { d.destroy_pipeline_layout(layout, None) };
    drop(vk);
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    eprintln!("vvl_errors={errors} vvl_warnings={warnings}");
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}

/// GLCompute module of local size `local` in which every invocation `i`
/// (`LocalInvocationIndex`) stores `(SubgroupSize, SubgroupId, SubgroupLocalInvocationId,
/// NumSubgroups)` to dwords `4 i .. 4 i + 3` of the buffer at push-constant address `+0`.
fn subgroup_geometry_module(local: [u32; 3]) -> Vec<u32> {
    // Result ids.
    const VOID: u32 = 1;
    const FN_TY: u32 = 2;
    const MAIN: u32 = 3;
    const LABEL: u32 = 4;
    const U32: u32 = 5;
    const U64: u32 = 6;
    const PTR_IN_U32: u32 = 7;
    const PC_STRUCT: u32 = 8;
    const PTR_PC_STRUCT: u32 = 9;
    const PTR_PC_U64: u32 = 10;
    const PTR_PSB_U32: u32 = 11;
    const C0: u32 = 12;
    const C16: u32 = 13;
    const V_IDX: u32 = 14;
    const V_PC: u32 = 15;
    // Builtin inputs 16..20, their loads 21..25, then temporaries from 30.
    const BUILTINS: [u32; 4] = [36, 40, 41, 38]; // SubgroupSize, SubgroupId, SubgroupLocalInvocationId, NumSubgroups
    const C_OFF: [u32; 4] = [26, 27, 28, 29]; // u64 0, 4, 8, 12
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 64, 0];
    for cap in [1, 11, 61, 5347] {
        // Shader, Int64, GroupNonUniform, PhysicalStorageBufferAddresses
        inst(&mut w, 17, &[cap]);
    }
    inst(&mut w, 14, &[5348, 1]); // OpMemoryModel PhysicalStorageBuffer64 GLSL450
    let mut ep = vec![5, MAIN];
    ep.extend(string_words("main"));
    ep.extend([V_IDX, 16, 17, 18, 19, V_PC]);
    inst(&mut w, 15, &ep);
    inst(&mut w, 16, &[MAIN, 17, local[0], local[1], local[2]]); // LocalSize
    inst(&mut w, 71, &[V_IDX, 11, 29]); // BuiltIn LocalInvocationIndex
    for (k, b) in BUILTINS.iter().enumerate() {
        inst(&mut w, 71, &[16 + k as u32, 11, *b]);
    }
    inst(&mut w, 71, &[PC_STRUCT, 2]); // Block
    inst(&mut w, 72, &[PC_STRUCT, 0, 35, 0]); // member 0 Offset 0
    inst(&mut w, 19, &[VOID]);
    inst(&mut w, 33, &[FN_TY, VOID]);
    inst(&mut w, 21, &[U32, 32, 0]);
    inst(&mut w, 21, &[U64, 64, 0]);
    inst(&mut w, 32, &[PTR_IN_U32, 1, U32]); // Input
    inst(&mut w, 30, &[PC_STRUCT, U64]);
    inst(&mut w, 32, &[PTR_PC_STRUCT, 9, PC_STRUCT]); // PushConstant
    inst(&mut w, 32, &[PTR_PC_U64, 9, U64]);
    inst(&mut w, 32, &[PTR_PSB_U32, 5349, U32]); // PhysicalStorageBuffer
    inst(&mut w, 43, &[U32, C0, 0]);
    inst(&mut w, 43, &[U32, C16, 16]);
    for (k, c) in C_OFF.iter().enumerate() {
        inst(&mut w, 43, &[U64, *c, 4 * k as u32, 0]);
    }
    inst(&mut w, 59, &[PTR_IN_U32, V_IDX, 1]);
    for k in 0..4 {
        inst(&mut w, 59, &[PTR_IN_U32, 16 + k, 1]);
    }
    inst(&mut w, 59, &[PTR_PC_STRUCT, V_PC, 9]);
    inst(&mut w, 54, &[VOID, MAIN, 0, FN_TY]);
    inst(&mut w, 248, &[LABEL]);
    for k in 0..4 {
        inst(&mut w, 61, &[U32, 21 + k, 16 + k]); // OpLoad builtin
    }
    let (idx, pc, base, off, off64, addr) = (30, 31, 32, 33, 34, 35);
    inst(&mut w, 61, &[U32, idx, V_IDX]);
    inst(&mut w, 65, &[PTR_PC_U64, pc, V_PC, C0]); // OpAccessChain
    inst(&mut w, 61, &[U64, base, pc]);
    inst(&mut w, 132, &[U32, off, idx, C16]); // OpIMul
    inst(&mut w, 113, &[U64, off64, off]); // OpUConvert
    inst(&mut w, 128, &[U64, addr, base, off64]); // OpIAdd
    for k in 0..4u32 {
        let (a, p) = (40 + 2 * k, 41 + 2 * k);
        inst(&mut w, 128, &[U64, a, addr, C_OFF[k as usize]]);
        inst(&mut w, 120, &[PTR_PSB_U32, p, a]); // OpConvertUToPtr
        inst(&mut w, 62, &[p, 21 + k, 2, 4]); // OpStore Aligned 4
    }
    inst(&mut w, 253, &[]);
    inst(&mut w, 56, &[]);
    w
}

/// M7-V3 ticket 06 (Wave32 Narrowing relies on it): with `requiredSubgroupSize = 32`, in a
/// `128 x 1 x 1` work group (full subgroups) and an `8 x 6 x 1` one (partial last subgroup),
/// invocation `i` is lane `i & 31` of subgroup `i >> 5`, measured from inside the shader (the
/// driver's executable `subgroupSize` property is not an observable of the request). VVL +
/// SyncVal clean.
#[test]
fn required_subgroup_size_32_maps_invocation_i_to_lane_i_mod_32_of_subgroup_i_div_32() {
    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-M7V3-SubgroupGeometry".into(),
        enable_validation: true,
        enable_sync_validation: true,
        ..Default::default()
    })
    .expect("VkContext with Validation=1 + SyncVal");
    let validation = std::sync::Arc::clone(&vk.validation);
    assert!(vk.caps.supports_required_subgroup32(COMPUTE), "RX 7800 XT: compute stage can request subgroup size 32");
    let d = &vk.device;
    const BYTES: u64 = 128 * 16;
    unsafe {
        let buf = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(BYTES)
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
            .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty).push_next(&mut flags), None)
            .unwrap();
        d.bind_buffer_memory(buf, mem, 0).unwrap();
        let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u32;
        let bda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
        let pc = [vk::PushConstantRange::default().stage_flags(COMPUTE).offset(0).size(8)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
        let cp = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
            .unwrap();

        for local in [[128, 1, 1], [8, 6, 1]] {
            let n = (local[0] * local[1] * local[2]) as usize;
            let words = subgroup_geometry_module(local);
            crate::spirv::tests::spirv_val("m7v3-subgroup-geometry", &words);
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
            let pipe = pipeline::create_compute_pipeline(d, vk::PipelineCache::null(), layout, module, local[0], 32)
                .unwrap_or_else(|e| panic!("compute {local:?} pipeline at subgroup size 32: {e:#}"));
            std::ptr::write_bytes(ptr, 0xFF, (BYTES / 4) as usize);
            let cmd = d
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))
                .unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_push_constants(cmd, layout, COMPUTE, 0, &bda.to_le_bytes());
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
            let got: Vec<[u32; 4]> = (0..n)
                .map(|i| std::array::from_fn(|k| ptr.add(4 * i + k).read_volatile()))
                .collect();
            let subgroups = n.div_ceil(32) as u32;
            for (i, g) in got.iter().enumerate() {
                let want = [32, (i >> 5) as u32, (i & 31) as u32, subgroups];
                assert_eq!(*g, want, "local {local:?} invocation {i}: (SubgroupSize, SubgroupId, lane, NumSubgroups)");
            }
            eprintln!("local {local:?}: {n} invocations, {subgroups} subgroups of 32, invocation i = lane i&31 of subgroup i>>5");
            d.free_command_buffers(cp, &[cmd]);
            d.destroy_pipeline(pipe, None);
            d.destroy_shader_module(module, None);
        }
        d.destroy_command_pool(cp, None);
        d.destroy_pipeline_layout(layout, None);
        d.unmap_memory(mem);
        d.destroy_buffer(buf, None);
        d.free_memory(mem, None);
    }
    drop(vk);
    let (errors, warnings) = (validation.error_count(), validation.warning_count());
    eprintln!("vvl_errors={errors} vvl_warnings={warnings}");
    assert_eq!((errors, warnings), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
}
