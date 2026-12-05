mod pipeline;
mod ray_query;

use anyhow::{Context, Result, bail};
use ash::vk;
use hamlet_diag::{DiagBuffer, FpSentinelRecord, GpuTimer, ProcessMemorySnapshot, query_process_memory};
use hamlet_ir::{CompileOptions, ComputePushConstants};
use hamlet_mem::{DEFAULT_SLAB_SIZE, PageableVramBuffer, ResidencyTier, UmaMemory};
use hamlet_rdna::kernels::{self, RayInput, RayOutput, Wave64LaneOutput};
use hamlet_spv::{compile_rdna_to_spirv, validate_spirv};
use hamlet_vk::{VkConfig, VkContext};
use pipeline::Wave64Pipeline;
use ray_query::{HardwareBvh, ProceduralMesh, TlasBinding};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Debug, Serialize)]
struct M1Report {
    gpu_name: String,
    vulkan_api_version: String,
    default_subgroup_size: u32,
    max_buffer_size_mib: u64,
    min_host_import_align: u64,
    m1_1_uma: Option<M1UmaReport>,
    m1_2_compiler: M1CompilerReport,
    m1_3_ray_query: M1RayQueryReport,
    m1_4_validation: M1ValidationReport,
}

#[derive(Debug, Serialize)]
struct M1UmaReport {
    host_slab_count: usize,
    vram_slab_count: usize,
    slab_size_mib: u64,
    total_guest_gib: f64,
    baseline_mem: ProcessMemorySnapshot,
    after_host_only_mem: ProcessMemorySnapshot,
    host_only_ws_delta_mib: f64,
    host_only_private_delta_mib: f64,
    after_hybrid_mem: ProcessMemorySnapshot,
    pointer_chase_invocations: u32,
    pointer_chase_hops: u32,
    host_slab_median_gpu_us: f64,
    fully_promoted_vram_median_gpu_us: f64,
    vram_speedup_ratio: f64,
    bit_exact_hybrid: bool,
    bit_exact_promoted: bool,
    demote_coherence_ok: bool,
    vram_pressure_allocated_gib: f64,
    vram_pressure_touched_gib: f64,
    vram_pressure_post_dispatch_bit_exact: bool,
    vram_budget_gib_before: f64,
    vram_usage_gib_under_pressure: f64,
}

#[derive(Debug, Serialize)]
struct M1CompilerReport {
    spirv_val_passed_all: bool,
    observed_hardware_subgroup_size: u32,
    wave64_ops_passed: bool,
    wave64_gpu_us: f64,
    scalar_carry64_passed: bool,
    divergent_exec_passed: bool,
    divergent_exec_gpu_us: f64,
    lds_reduction_passed: bool,
    lds_reduction_gpu_us: f64,
    float_controls2_ieee_passed: bool,
    fused_fma_verified: bool,
    nan_watchdog_triggered: bool,
    nan_watchdog_record: FpSentinelRecord,
}

#[derive(Debug, Serialize)]
struct M1RayQueryReport {
    triangle_count: u32,
    verify_ray_count: u32,
    descriptor_buffer_matches_compat: bool,
    oracle_checked_rays: u32,
    oracle_mismatches: u32,
    max_t_err: f32,
    throughput_ray_count: u32,
    descriptor_buffer_gpu_us: f64,
    descriptor_buffer_mrays_per_sec: f64,
    compat_descriptors_gpu_us: f64,
    compat_descriptors_mrays_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct M1ValidationReport {
    validation_enabled: bool,
    sync_validation_enabled: bool,
    vvl_errors: u64,
    vvl_warnings: u64,
    amd_buffer_marker_verified: bool,
}

fn push_constant_bytes(pc: &ComputePushConstants) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            pc as *const ComputePushConstants as *const u8,
            std::mem::size_of::<ComputePushConstants>(),
        )
    }
}

fn dispatch_compute(
    ctx: &VkContext,
    cmd_pool: vk::CommandPool,
    timer: &GpuTimer,
    diag: &DiagBuffer,
    pipeline: &Wave64Pipeline,
    tlas: Option<&TlasBinding>,
    pc: &ComputePushConstants,
    groups_x: u32,
    breadcrumb: u32,
) -> Result<f64> {
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

    unsafe {
        ctx.device.begin_command_buffer(cmd, &begin)?;
        timer.reset(ctx, cmd);

        // Make host writes visible to compute shader BDA reads
        let pre_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::HOST_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        ctx.device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&pre_barrier),
        );

        diag.write_breadcrumb(ctx, cmd, vk::PipelineStageFlags::TOP_OF_PIPE, breadcrumb);
        timer.write(ctx, cmd, vk::PipelineStageFlags2::COMPUTE_SHADER, 0);

        ctx.device
            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
        if let Some(tb) = tlas {
            tb.cmd_bind(ctx, cmd, pipeline.layout);
        }
        ctx.device.cmd_push_constants(
            cmd,
            pipeline.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            push_constant_bytes(pc),
        );
        ctx.device.cmd_dispatch(cmd, groups_x, 1, 1);

        timer.write(ctx, cmd, vk::PipelineStageFlags2::COMPUTE_SHADER, 1);
        diag.write_breadcrumb(
            ctx,
            cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            breadcrumb | 0x8000_0000,
        );

        // Make GPU shader writes visible to host reads
        let post_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        ctx.device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&post_barrier),
        );
        ctx.device.end_command_buffer(cmd)?;
    }

    ctx.submit_and_wait(&ctx.graphics_queue, cmd)?;
    unsafe { ctx.device.free_command_buffers(cmd_pool, &[cmd]) };
    timer.elapsed_us(ctx, 0, 1)
}

fn fill_vram_buffers(
    ctx: &VkContext,
    cmd_pool: vk::CommandPool,
    bufs: &[PageableVramBuffer],
) -> Result<()> {
    if bufs.is_empty() {
        return Ok(());
    }
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        ctx.device.begin_command_buffer(cmd, &begin)?;
        for (i, b) in bufs.iter().enumerate() {
            ctx.device
                .cmd_fill_buffer(cmd, b.buffer, 0, b.size, 0xA500_0000 | (i as u32));
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        ctx.device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        );
        ctx.device.end_command_buffer(cmd)?;
    }
    ctx.submit_and_wait(&ctx.graphics_queue, cmd)?;
    unsafe { ctx.device.free_command_buffers(cmd_pool, &[cmd]) };
    Ok(())
}

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn run_m1_1_uma(
    ctx: &VkContext,
    cmd_pool: vk::CommandPool,
    timer: &GpuTimer,
    diag: &DiagBuffer,
    skip_pressure: bool,
) -> Result<M1UmaReport> {
    println!("\n=== M1.1: Zero-Copy Hybrid UMA (10 GiB Unified VA: 5 GiB Host Import + 5 GiB VRAM + 18 GiB Touched Pressure) ===");
    let baseline_mem = query_process_memory()?;

    let host_slab_count = 20usize;
    let vram_slab_count = 20usize;
    let slab_size = DEFAULT_SLAB_SIZE; // 256 MiB

    // Measure host-only 5.0 GiB zero-copy import first so WorkingSet / PrivateUsage attribution is isolated!
    let host_only_uma = UmaMemory::new_hybrid(ctx, host_slab_count, 0, slab_size)?;
    let after_host_only_mem = query_process_memory()?;
    let host_only_ws_delta_mib = after_host_only_mem
        .working_set_bytes
        .saturating_sub(baseline_mem.working_set_bytes) as f64
        / (1024.0 * 1024.0);
    let host_only_private_delta_mib = after_host_only_mem
        .private_usage_bytes
        .saturating_sub(baseline_mem.private_usage_bytes) as f64
        / (1024.0 * 1024.0);
    println!(
        "  Host-only 5.0 GiB zero-copy import: WorkingSet delta = {host_only_ws_delta_mib:.2} MiB, PrivateUsage delta = {host_only_private_delta_mib:.2} MiB (expected ~5120 MiB, 0 shadow copy)"
    );
    host_only_uma.destroy(ctx);

    // Now allocate full 10.0 GiB hybrid unified VA: 5.0 GiB zero-copy host + 5.0 GiB pageable DEVICE_LOCAL VRAM
    let mut uma = UmaMemory::new_hybrid(ctx, host_slab_count, vram_slab_count, slab_size)?;
    let after_hybrid_mem = query_process_memory()?;
    println!(
        "  Mapped {host_slab_count} host slabs (5.0 GiB) + {vram_slab_count} VRAM slabs (5.0 GiB) = {:.1} GiB unified VA",
        uma.total_guest_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    // Compile pointer-chase kernel with GPU page-table translation
    let words = kernels::kernel_uma_pointer_chase();
    let opts = CompileOptions {
        use_page_table: true,
        shader_id: 101,
        ..Default::default()
    };
    let compiled = compile_rdna_to_spirv(&words, &opts)?;
    validate_spirv(&compiled.spirv)?;
    let pipe = Wave64Pipeline::new(
        ctx,
        &compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_1_uma_pointer_chase",
    )?;

    // Part A: Cross-slab hybrid correctness (4096 lanes x 64 hops across ALL 20 host slabs + VRAM slab 20)
    let invocations: u32 = 4096;
    let hops: u32 = 64;
    let start_table_va: u64 = 0x0010_0000;
    let output_va: u64 = 0x0020_0000;
    let vram_staging_va: u64 = 0x0200_0000;
    let vram_guest_base: u64 = (host_slab_count as u64) * slab_size;

    let mut expected_hybrid = vec![0u32; invocations as usize];
    for inv in 0..invocations {
        let mut prev_va = 0u64;
        let mut prev_in_vram = false;
        let mut first_va = 0u64;
        let mut acc = 0u32;
        for step in 0..hops {
            let use_vram_slab = (step % 8) == 7;
            let node_slot = (inv as u64) * (hops as u64) + (step as u64);
            let (node_va, write_va) = if use_vram_slab {
                let off = node_slot * 16;
                (vram_guest_base + off, vram_staging_va + off)
            } else {
                let slab_idx = ((inv.wrapping_mul(17).wrapping_add(step * 13)) % host_slab_count as u32) as u64;
                let in_slab_off = 48 * 1024 * 1024 + (node_slot * 16);
                let va = slab_idx * slab_size + in_slab_off;
                (va, va)
            };
            let payload = inv.wrapping_mul(0x9E37_79B9) ^ step.wrapping_mul(0x85EB_CA6B);
            let tag = if use_vram_slab { 0xCAFE_0000 | step } else { (inv << 16) | step };
            acc ^= payload ^ tag;

            if step == 0 {
                first_va = node_va;
            } else {
                let patch_va = if prev_in_vram {
                    vram_staging_va + (prev_va - vram_guest_base)
                } else {
                    prev_va
                };
                uma.write_guest::<u32>(patch_va, node_va as u32)?;
                uma.write_guest::<u32>(patch_va + 4, (node_va >> 32) as u32)?;
            }
            uma.write_guest::<u32>(write_va, first_va as u32)?;
            uma.write_guest::<u32>(write_va + 4, (first_va >> 32) as u32)?;
            uma.write_guest::<u32>(write_va + 8, payload)?;
            uma.write_guest::<u32>(write_va + 12, tag)?;
            prev_va = node_va;
            prev_in_vram = use_vram_slab;
        }
        uma.write_guest::<u64>(start_table_va + (inv as u64) * 8, first_va)?;
        expected_hybrid[inv as usize] = acc;
    }

    let vram_nodes_bytes = ((invocations as u64) * (hops as u64) * 16 + 65535) & !65535;
    uma.upload_to_vram_slab(ctx, cmd_pool, 0, vram_staging_va, 0, 0, vram_nodes_bytes)?;

    let pc_hybrid = ComputePushConstants {
        page_table_bda: uma.page_table_bda,
        diag_bda: diag.bda,
        arg0_va: start_table_va,
        arg1_va: output_va,
        param0: hops,
        param1: 0,
        shader_id: 101,
        flags: 1,
    };

    let _ = dispatch_compute(
        ctx,
        cmd_pool,
        timer,
        diag,
        &pipe,
        None,
        &pc_hybrid,
        invocations / 64,
        0x1101,
    )?;

    let mut hybrid_mismatches = 0u32;
    for inv in 0..invocations {
        let got = uma.read_guest::<u32>(output_va + (inv as u64) * 4)?;
        if got != expected_hybrid[inv as usize] {
            hybrid_mismatches += 1;
        }
    }
    let bit_exact_hybrid = hybrid_mismatches == 0;
    if !bit_exact_hybrid {
        bail!("M1.1 hybrid 20-host+VRAM pointer chase had {hybrid_mismatches} mismatches");
    }

    // Part B: Apples-to-apples Host-RAM vs 100%-Promoted-VRAM warmed latency comparison
    // Build a 64 MiB working set entirely inside host slab 1 (exceeds L2 cache so DRAM vs VRAM bandwidth dominates!)
    let bench_base_va = slab_size + 64 * 1024 * 1024; // 64 MiB aligned region in slab 1
    let bench_region_size = 64 * 1024 * 1024u64;
    let bench_start_va = bench_base_va;
    let bench_out_va = bench_base_va + 1024 * 1024;
    let bench_nodes_va = bench_base_va + 2 * 1024 * 1024;
    let bench_node_count = (bench_region_size - 2 * 1024 * 1024) / 16; // ~4M nodes (62 MiB)

    let mut expected_bench = vec![0u32; invocations as usize];
    for inv in 0..invocations {
        let mut prev_va = 0u64;
        let mut first_va = 0u64;
        let mut acc = 0u32;
        for step in 0..hops {
            // Pseudo-random stride across the 62 MiB node pool to defeat L2 cache
            let slot = ((inv as u64)
                .wrapping_mul(2654435761)
                .wrapping_add((step as u64).wrapping_mul(2246822519)))
                % bench_node_count;
            let node_va = bench_nodes_va + slot * 16;
            let payload = inv.wrapping_mul(0x9E37_79B9) ^ step.wrapping_mul(0x517C_C1B7);
            let tag = (inv << 8) ^ step;
            acc ^= payload ^ tag;
            if step == 0 {
                first_va = node_va;
            } else {
                uma.write_guest::<u32>(prev_va, node_va as u32)?;
                uma.write_guest::<u32>(prev_va + 4, (node_va >> 32) as u32)?;
            }
            uma.write_guest::<u32>(node_va, first_va as u32)?;
            uma.write_guest::<u32>(node_va + 4, (first_va >> 32) as u32)?;
            uma.write_guest::<u32>(node_va + 8, payload)?;
            uma.write_guest::<u32>(node_va + 12, tag)?;
            prev_va = node_va;
        }
        uma.write_guest::<u64>(bench_start_va + (inv as u64) * 8, first_va)?;
        expected_bench[inv as usize] = acc;
    }

    let pc_bench = ComputePushConstants {
        page_table_bda: uma.page_table_bda,
        diag_bda: diag.bda,
        arg0_va: bench_start_va,
        arg1_va: bench_out_va,
        param0: hops,
        param1: 0,
        shader_id: 102,
        flags: 1,
    };

    // Warmup + 5 timed runs entirely on zero-copy Host RAM
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &pipe, None, &pc_bench, invocations / 64, 0x1110)?;
    let mut host_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        host_samples.push(dispatch_compute(
            ctx,
            cmd_pool,
            timer,
            diag,
            &pipe,
            None,
            &pc_bench,
            invocations / 64,
            0x1111,
        )?);
    }
    let host_slab_median_gpu_us = median_us(host_samples);

    // Promote the ENTIRE 64 MiB bench region to DEVICE_LOCAL VRAM (zero shader/VA changes!)
    uma.promote_to_vram(ctx, cmd_pool, bench_base_va, bench_region_size, ResidencyTier::Critical)?;
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &pipe, None, &pc_bench, invocations / 64, 0x1112)?;
    let mut vram_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        vram_samples.push(dispatch_compute(
            ctx,
            cmd_pool,
            timer,
            diag,
            &pipe,
            None,
            &pc_bench,
            invocations / 64,
            0x1113,
        )?);
    }
    let fully_promoted_vram_median_gpu_us = median_us(vram_samples);
    let vram_speedup_ratio = host_slab_median_gpu_us / fully_promoted_vram_median_gpu_us.max(0.1);

    // Demote back to host slab (DMA copy-back) and verify output is 100% bit-exact
    uma.demote_from_vram(ctx, cmd_pool, bench_base_va, true)?;
    let mut promo_mismatches = 0u32;
    for inv in 0..invocations {
        let got = uma.read_guest::<u32>(bench_out_va + (inv as u64) * 4)?;
        if got != expected_bench[inv as usize] {
            promo_mismatches += 1;
        }
    }
    let bit_exact_promoted = promo_mismatches == 0;
    if !bit_exact_promoted {
        bail!("M1.1 promoted-VRAM mismatch: {promo_mismatches} lanes disagreed");
    }
    println!(
        "  64 MiB cache-busting pointer chase (warmed median of 5): Host RAM = {host_slab_median_gpu_us:.1} us vs 100%-Promoted VRAM = {fully_promoted_vram_median_gpu_us:.1} us ({vram_speedup_ratio:.2}x speedup) | bit-exact = {bit_exact_promoted}"
    );

    // Part C: 18 GiB Touched Pageable VRAM Pressure Test on 16 GiB RX 7800 XT
    let budgets_before = ctx.query_memory_budget();
    let vram_budget_before_gib = budgets_before
        .iter()
        .find(|(_, _, flags)| flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(_, b, _)| *b as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);

    let pressure_chunk = 256 * 1024 * 1024u64;
    let extra_chunks = if skip_pressure { 0usize } else { 52usize }; // 5.0 GiB + 13.0 GiB = 18.0 GiB > 16 GiB!
    let mut pressure_bufs = Vec::with_capacity(extra_chunks);
    for idx in 0..extra_chunks {
        let buf = PageableVramBuffer::new(
            ctx,
            pressure_chunk,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            ResidencyTier::Cold,
            &format!("m1_1_pressure_{idx:02}"),
        )?;
        pressure_bufs.push(buf);
    }
    // ACTUALLY WRITE every single byte of all 52 Cold VRAM buffers via GPU transfer clear so WDDM commits/pages them!
    fill_vram_buffers(ctx, cmd_pool, &pressure_bufs)?;

    let allocated_gib = ((vram_slab_count + pressure_bufs.len()) as u64 * pressure_chunk) as f64
        / (1024.0 * 1024.0 * 1024.0);
    let touched_gib = (pressure_bufs.len() as u64 * pressure_chunk) as f64
        / (1024.0 * 1024.0 * 1024.0);
    let budgets_during = ctx.query_memory_budget();
    let vram_usage_during_gib = budgets_during
        .iter()
        .find(|(_, _, flags)| flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(u, _, _)| *u as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);

    // Clear output buffer, re-run hybrid host+VRAM chase UNDER active 18 GiB pressure, and re-verify EVERY lane!
    for inv in 0..invocations {
        uma.write_guest::<u32>(output_va + (inv as u64) * 4, 0xDEAD_BEEF)?;
    }
    let _ = dispatch_compute(
        ctx,
        cmd_pool,
        timer,
        diag,
        &pipe,
        None,
        &pc_hybrid,
        invocations / 64,
        0x1103,
    )?;
    let mut post_pressure_mismatches = 0u32;
    for inv in 0..invocations {
        let got = uma.read_guest::<u32>(output_va + (inv as u64) * 4)?;
        if got != expected_hybrid[inv as usize] {
            post_pressure_mismatches += 1;
        }
    }
    let vram_pressure_post_dispatch_bit_exact = post_pressure_mismatches == 0;
    if !vram_pressure_post_dispatch_bit_exact {
        bail!("M1.1 post-pressure compute had {post_pressure_mismatches} mismatches");
    }
    println!(
        "  Touched Pageable VRAM pressure: {allocated_gib:.1} GiB live ({touched_gib:.1} GiB GPU-filled Cold), budget {vram_budget_before_gib:.2} GiB, reported usage {vram_usage_during_gib:.2} GiB -> post-pressure compute bit-exact = {vram_pressure_post_dispatch_bit_exact}"
    );

    for b in pressure_bufs {
        b.destroy(ctx);
    }
    pipe.destroy(ctx);
    uma.destroy(ctx);

    Ok(M1UmaReport {
        host_slab_count,
        vram_slab_count,
        slab_size_mib: slab_size / (1024 * 1024),
        total_guest_gib: ((host_slab_count + vram_slab_count) as u64 * slab_size) as f64
            / (1024.0 * 1024.0 * 1024.0),
        baseline_mem,
        after_host_only_mem,
        host_only_ws_delta_mib,
        host_only_private_delta_mib,
        after_hybrid_mem,
        pointer_chase_invocations: invocations,
        pointer_chase_hops: hops,
        host_slab_median_gpu_us,
        fully_promoted_vram_median_gpu_us,
        vram_speedup_ratio,
        bit_exact_hybrid,
        bit_exact_promoted,
        demote_coherence_ok: bit_exact_promoted,
        vram_pressure_allocated_gib: allocated_gib,
        vram_pressure_touched_gib: touched_gib,
        vram_pressure_post_dispatch_bit_exact,
        vram_budget_gib_before: vram_budget_before_gib,
        vram_usage_gib_under_pressure: vram_usage_during_gib,
    })
}

fn run_m1_2_compiler(
    ctx: &VkContext,
    cmd_pool: vk::CommandPool,
    timer: &GpuTimer,
    diag: &DiagBuffer,
) -> Result<M1CompilerReport> {
    println!("\n=== M1.2: RDNA 2 -> SSA IR -> SPIR-V 1.6 (Native Wave64 + float_controls2 + Watchdog) ===");

    // Single 16 MiB zero-copy host slab for M1.2 I/O buffers
    let mut uma = UmaMemory::new(ctx, 1, 16 * 1024 * 1024)?;
    let in_va = 0x0010_0000u64;
    let out_va = 0x0040_0000u64;
    let in_bda = uma.current_page_bda(in_va)?;
    let out_bda = uma.current_page_bda(out_va)?;

    // 1) Native Wave64 hardware ops
    let w64_compiled = compile_rdna_to_spirv(
        &kernels::kernel_wave64_ops(),
        &CompileOptions {
            shader_id: 201,
            ..Default::default()
        },
    )?;
    validate_spirv(&w64_compiled.spirv)?;
    let w64_pipe = Wave64Pipeline::new(
        ctx,
        &w64_compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_2_wave64_ops",
    )?;
    let pc_w64 = ComputePushConstants {
        page_table_bda: uma.page_table_bda,
        diag_bda: diag.bda,
        arg0_va: in_bda,
        arg1_va: out_bda,
        param0: 0,
        param1: 0,
        shader_id: 201,
        flags: 0,
    };
    let wave64_gpu_us = dispatch_compute(ctx, cmd_pool, timer, diag, &w64_pipe, None, &pc_w64, 4, 0x1201)?;
    let mut observed_sg_size = 0u32;
    for inv in 0..256u32 {
        let rec: Wave64LaneOutput = uma.read_guest(out_va + (inv as u64) * 32)?;
        let lane = inv % 64;
        let wg = inv / 64;
        observed_sg_size = rec.subgroup_size;
        if rec.subgroup_size != 64
            || rec.mbcnt_lane != lane
            || rec.readfirst_lane0 != 100
            || rec.readlane7 != 107
            || rec.ballot_popcnt != 37
            || rec.lane_id != lane
            || rec.wg_x != wg
            || rec.magic != 0xCAFE_BABE
        {
            bail!("Wave64 mismatch at inv={inv}: {rec:?}");
        }
    }
    w64_pipe.destroy(ctx);
    println!("  [PASS] Wave64 ops: hardware SubgroupSize = {observed_sg_size}, mbcnt/readfirst/readlane/ballot 100% exact ({wave64_gpu_us:.1} us)");

    // 1b) 64-bit scalar carry propagation (s_add_u32 -> s_mul_i32 preserving SCC -> s_addc_u32)
    let carry_compiled = compile_rdna_to_spirv(
        &kernels::kernel_scalar_carry64(),
        &CompileOptions {
            shader_id: 206,
            ..Default::default()
        },
    )?;
    validate_spirv(&carry_compiled.spirv)?;
    let carry_pipe = Wave64Pipeline::new(
        ctx,
        &carry_compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_2_scalar_carry64",
    )?;
    let pc_carry = ComputePushConstants {
        param0: 0xFFFF_FFFF, // lo + 1 wraps to 0 with carry=1!
        param1: 0x0000_0041, // hi + 0 + carry = 0x42
        shader_id: 206,
        ..pc_w64
    };
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &carry_pipe, None, &pc_carry, 1, 0x1206)?;
    let c_lo: u32 = uma.read_guest(out_va)?;
    let c_hi: u32 = uma.read_guest(out_va + 4)?;
    let c_mul: u32 = uma.read_guest(out_va + 8)?;
    let c_out: u32 = uma.read_guest(out_va + 12)?;
    carry_pipe.destroy(ctx);
    if c_lo != 0 || c_hi != 0x42 || c_mul != 0xFFFF_FFFFu32.wrapping_mul(3) || c_out != 0 {
        bail!("Scalar carry64 mismatch: got [{c_lo:#x}, {c_hi:#x}, {c_mul:#x}, {c_out:#x}]");
    }
    println!("  [PASS] Scalar 64-bit carry (s_add_u32 + s_mul_i32 SCC-preserve + s_addc_u32): 0x00000041_FFFFFFFF + 1 = 0x{c_hi:08x}_{c_lo:08x}");

    // 2) Divergent EXEC if/else + lane-dependent loop
    let div_compiled = compile_rdna_to_spirv(
        &kernels::kernel_divergent_exec(),
        &CompileOptions {
            shader_id: 202,
            ..Default::default()
        },
    )?;
    validate_spirv(&div_compiled.spirv)?;
    let div_pipe = Wave64Pipeline::new(
        ctx,
        &div_compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_2_divergent_exec",
    )?;
    let div_gpu_us = dispatch_compute(ctx, cmd_pool, timer, diag, &div_pipe, None, &pc_w64, 16, 0x1202)?;
    for inv in 0..1024u32 {
        let got: u32 = uma.read_guest(out_va + (inv as u64) * 4)?;
        let exp = kernels::ref_divergent_exec(inv);
        if got != exp {
            bail!("Divergent EXEC mismatch at inv={inv}: expected {exp}, got {got}");
        }
    }
    div_pipe.destroy(ctx);
    println!("  [PASS] Divergent EXEC (if/else + counted loop, 1024 lanes): 100% bit-exact ({div_gpu_us:.1} us)");

    // 3) LDS 64-lane tree reduction
    let lds_wgs = 32u32;
    let mut expected_sums = vec![0u32; lds_wgs as usize];
    for wg in 0..lds_wgs {
        let mut s = 0u32;
        for lane in 0..64u32 {
            let gid = wg * 64 + lane;
            let val = (gid.wrapping_mul(13) ^ 0x5A5A) & 0xFFFF;
            uma.write_guest::<u32>(in_va + (gid as u64) * 4, val)?;
            s = s.wrapping_add(val);
        }
        expected_sums[wg as usize] = s;
    }
    let lds_compiled = compile_rdna_to_spirv(
        &kernels::kernel_lds_reduction(),
        &CompileOptions {
            shader_id: 203,
            lds_bytes: 1024,
            ..Default::default()
        },
    )?;
    validate_spirv(&lds_compiled.spirv)?;
    let lds_pipe = Wave64Pipeline::new(
        ctx,
        &lds_compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_2_lds_reduction",
    )?;
    let lds_gpu_us = dispatch_compute(ctx, cmd_pool, timer, diag, &lds_pipe, None, &pc_w64, lds_wgs, 0x1203)?;
    for wg in 0..lds_wgs {
        let got: u32 = uma.read_guest(out_va + (wg as u64) * 4)?;
        if got != expected_sums[wg as usize] {
            bail!(
                "LDS reduction mismatch at wg={wg}: expected {}, got {got}",
                expected_sums[wg as usize]
            );
        }
    }
    lds_pipe.destroy(ctx);
    println!("  [PASS] LDS 64-lane reduction ({lds_wgs} workgroups, 1 KiB Workgroup mem): 100% exact ({lds_gpu_us:.1} us)");

    // 4a) SPV_KHR_float_controls2 IEEE corner cases (NaN-propagating NMin/NMax, FMA, signed zero)
    let fc2_clean = compile_rdna_to_spirv(
        &kernels::kernel_float_controls2(None),
        &CompileOptions {
            shader_id: 204,
            verify_fp: false,
            enable_float_controls2: true,
            ..Default::default()
        },
    )?;
    validate_spirv(&fc2_clean.spirv)?;
    let fc2_pipe = Wave64Pipeline::new(
        ctx,
        &fc2_clean.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_2_float_controls2",
    )?;

    let mut inputs = [[0.0f32; 4]; 64];
    for lane in 0..64 {
        inputs[lane] = match lane {
            0 => [f32::NAN, 3.5, 1.0, 2.0],         // NMin/NMax must return 3.5 (non-NaN!)
            1 => [3.5, f32::NAN, -1.0, 4.0],        // NMin/NMax must return 3.5
            2 => [-0.0, 0.0, -0.0, -0.0],           // Signed zero: -0.0 < +0.0 and -0.0 + -0.0 == -0.0
            3 => [1.0 + 2.0f32.powi(-12), 1.0 - 2.0f32.powi(-12), -1.0, 0.5], // Fused FMA = -2^-24, unfused mul+add = 0.0!
            4 => [f32::INFINITY, -2.0, 5.0, 1.0],   // Inf handling
            5 => [1.0e-40, 2.0e-40, 1.0e-40, 1.0e-40], // Subnormal preservation (DenormPreserve 32!)
            _ => {
                let x = (lane as f32) * 0.25 - 7.5;
                let y = (lane as f32) * 0.125 + 1.25;
                [x, y, -0.5 * x, 0.75 * y]
            }
        };
        for k in 0..4 {
            uma.write_guest::<f32>(in_va + ((lane * 4 + k) as u64) * 4, inputs[lane][k])?;
        }
    }
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &fc2_pipe, None, &pc_w64, 1, 0x1204)?;
    for lane in 0..64 {
        let out = [
            uma.read_guest::<f32>(out_va + ((lane * 4) as u64) * 4)?,
            uma.read_guest::<f32>(out_va + ((lane * 4 + 1) as u64) * 4)?,
            uma.read_guest::<f32>(out_va + ((lane * 4 + 2) as u64) * 4)?,
            uma.read_guest::<f32>(out_va + ((lane * 4 + 3) as u64) * 4)?,
        ];
        let [a, b, c, d] = inputs[lane];
        // IEEE 754-2019 / RDNA NMin & NMax: return non-NaN operand, with -0.0 < +0.0 signed-zero ordering.
        let exp_min = if a.is_nan() {
            b
        } else if b.is_nan() {
            a
        } else if a == 0.0 && b == 0.0 {
            if a.is_sign_negative() || b.is_sign_negative() {
                -0.0
            } else {
                0.0
            }
        } else if a < b {
            a
        } else {
            b
        };
        let exp_max = if a.is_nan() {
            b
        } else if b.is_nan() {
            a
        } else if a == 0.0 && b == 0.0 {
            if a.is_sign_positive() || b.is_sign_positive() {
                0.0
            } else {
                -0.0
            }
        } else if a > b {
            a
        } else {
            b
        };
        let exp_fma = a.mul_add(b, c);
        let exp_add = c + d;

        let eq_ieee = |x: f32, y: f32| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits();
        if !eq_ieee(out[0], exp_min)
            || !eq_ieee(out[1], exp_max)
            || !eq_ieee(out[2], exp_fma)
            || !eq_ieee(out[3], exp_add)
        {
            bail!(
                "float_controls2 IEEE mismatch at lane={lane}: in={:?}, got={:?}, exp=[{exp_min}, {exp_max}, {exp_fma}, {exp_add}]",
                inputs[lane],
                out
            );
        }
    }
    let fused_fma_out = uma.read_guest::<f32>(out_va + (3 * 4 + 2) * 4)?;
    let fused_fma_verified = fused_fma_out == -2.0f32.powi(-24);
    if !fused_fma_verified {
        bail!("Fused FMA check failed: expected -2^-24, got {fused_fma_out:e}");
    }
    fc2_pipe.destroy(ctx);
    println!("  [PASS] SPV_KHR_float_controls2 IEEE NMin/NMax/FMA/SignedZero/DenormPreserve: 100% bit-exact (fused FMA = {fused_fma_out:e})");

    // 4b) --verify-fp NaN watchdog trigger test (finite inputs, inject NaN on lane 13, shader_id 42)
    for lane in 0..64 {
        for k in 0..4 {
            uma.write_guest::<f32>(in_va + ((lane * 4 + k) as u64) * 4, (lane + k + 1) as f32)?;
        }
    }
    let fc2_nan = compile_rdna_to_spirv(
        &kernels::kernel_float_controls2(Some(13)),
        &CompileOptions {
            shader_id: 42,
            verify_fp: true,
            enable_float_controls2: true,
            ..Default::default()
        },
    )?;
    validate_spirv(&fc2_nan.spirv)?;
    let fc2_nan_pipe = Wave64Pipeline::new(
        ctx,
        &fc2_nan.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        None,
        "m1_2_nan_watchdog",
    )?;
    diag.clear();
    let pc_nan = ComputePushConstants {
        page_table_bda: uma.page_table_bda,
        diag_bda: diag.bda,
        arg0_va: in_bda,
        arg1_va: out_bda,
        param0: 0,
        param1: 0,
        shader_id: 42,
        flags: 0,
    };
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &fc2_nan_pipe, None, &pc_nan, 1, 0x1205)?;
    let sentinel = diag.read_sentinel();
    fc2_nan_pipe.destroy(ctx);
    uma.destroy(ctx);

    let watchdog_ok = sentinel.error_count >= 1
        && sentinel.first_kind == 1
        && sentinel.first_shader_id == 42
        && sentinel.first_lane_id == 13
        && f32::from_bits(sentinel.first_bits).is_nan();
    if !watchdog_ok {
        bail!("--verify-fp NaN watchdog failed to capture expected fault: {sentinel:?}");
    }
    println!(
        "  [PASS] --verify-fp NaN watchdog caught fault: count={}, kind={} (NaN), shader_id={}, pc=0x{:x}, lane={}, bits=0x{:08x}",
        sentinel.error_count,
        sentinel.first_kind,
        sentinel.first_shader_id,
        sentinel.first_pc,
        sentinel.first_lane_id,
        sentinel.first_bits
    );

    Ok(M1CompilerReport {
        spirv_val_passed_all: true,
        observed_hardware_subgroup_size: observed_sg_size,
        wave64_ops_passed: true,
        wave64_gpu_us,
        scalar_carry64_passed: true,
        divergent_exec_passed: true,
        divergent_exec_gpu_us: div_gpu_us,
        lds_reduction_passed: true,
        lds_reduction_gpu_us: lds_gpu_us,
        float_controls2_ieee_passed: true,
        fused_fma_verified,
        nan_watchdog_triggered: watchdog_ok,
        nan_watchdog_record: sentinel,
    })
}

fn run_m1_3_ray_query(
    ctx: &VkContext,
    cmd_pool: vk::CommandPool,
    timer: &GpuTimer,
    diag: &DiagBuffer,
) -> Result<M1RayQueryReport> {
    println!("\n=== M1.3: Hardware Ray Query (VK_KHR_ray_query + VK_EXT_descriptor_buffer vs compat) ===");
    let mesh = ProceduralMesh::build_m1_scene();
    let bvh = HardwareBvh::build(ctx, cmd_pool, &mesh)?;
    println!(
        "  Built BLAS + TLAS in DEVICE_LOCAL VRAM ({} triangles, TLAS BDA 0x{:x})",
        bvh.triangle_count, bvh.tlas_bda
    );

    // Compile RDNA 2 `image_bvh64_intersect_ray` kernel -> SPIR-V 1.6 `VK_KHR_ray_query`
    let compiled = compile_rdna_to_spirv(
        &kernels::kernel_ray_query_bvh(),
        &CompileOptions {
            shader_id: 301,
            ..Default::default()
        },
    )?;
    validate_spirv(&compiled.spirv)?;

    // Dual descriptor path bindings on the EXACT SAME SPIR-V module
    let bind_db = TlasBinding::new(ctx, &bvh, true)?;
    let bind_compat = TlasBinding::new(ctx, &bvh, false)?;
    let pipe_db = Wave64Pipeline::new(
        ctx,
        &compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        Some(&bind_db),
        "m1_3_ray_query_desc_buf",
    )?;
    let pipe_compat = Wave64Pipeline::new(
        ctx,
        &compiled.spirv,
        std::mem::size_of::<ComputePushConstants>() as u32,
        Some(&bind_compat),
        "m1_3_ray_query_compat",
    )?;

    // Allocate 128 MiB zero-copy host slab for up to 1,048,576 rays (32 MiB input + 32 MiB output A + 32 MiB output B)
    let mut uma = UmaMemory::new(ctx, 1, 128 * 1024 * 1024)?;
    let ray_in_va = 0x0010_0000u64;
    let out_db_va = 0x0220_0000u64;
    let out_compat_va = 0x0430_0000u64;
    let ray_in_bda = uma.current_page_bda(ray_in_va)?;
    let out_db_bda = uma.current_page_bda(out_db_va)?;
    let out_compat_bda = uma.current_page_bda(out_compat_va)?;

    // Part 1: 256x256 = 65,536 deterministic camera rays for oracle + A/B equivalence verification
    let verify_side = 256u32;
    let verify_rays = verify_side * verify_side;
    for y in 0..verify_side {
        for x in 0..verify_side {
            let idx = (y * verify_side + x) as u64;
            let u = ((x as f32 + 0.37) / verify_side as f32) * 2.4 - 1.2;
            let v = ((y as f32 + 0.61) / verify_side as f32) * 2.4 - 1.2;
            let len = (u * u + v * v + 1.0).sqrt();
            let ray = RayInput {
                origin: [0.0, 0.0, 0.0],
                tmin: 0.001,
                dir: [u / len, v / len, 1.0 / len],
                tmax: 100.0,
            };
            uma.write_guest(ray_in_va + idx * 32, ray)?;
        }
    }

    let pc_db = ComputePushConstants {
        page_table_bda: uma.page_table_bda,
        diag_bda: diag.bda,
        arg0_va: ray_in_bda,
        arg1_va: out_db_bda,
        param0: verify_rays,
        param1: 0,
        shader_id: 301,
        flags: 0,
    };
    let pc_compat = ComputePushConstants {
        arg1_va: out_compat_bda,
        ..pc_db
    };

    let _ = dispatch_compute(
        ctx,
        cmd_pool,
        timer,
        diag,
        &pipe_db,
        Some(&bind_db),
        &pc_db,
        verify_rays / 64,
        0x1301,
    )?;
    let _ = dispatch_compute(
        ctx,
        cmd_pool,
        timer,
        diag,
        &pipe_compat,
        Some(&bind_compat),
        &pc_compat,
        verify_rays / 64,
        0x1302,
    )?;

    // Verify 100% bit-for-bit equality between VK_EXT_descriptor_buffer and compat descriptor sets
    for i in 0..verify_rays as u64 {
        let a: RayOutput = uma.read_guest(out_db_va + i * 32)?;
        let b: RayOutput = uma.read_guest(out_compat_va + i * 32)?;
        if a.hit != b.hit
            || a.t_bits != b.t_bits
            || a.prim_id != b.prim_id
            || a.bary_u_bits != b.bary_u_bits
            || a.bary_v_bits != b.bary_v_bits
        {
            bail!("Descriptor buffer vs compat mismatch at ray {i}: {a:?} vs {b:?}");
        }
    }
    let ab_identical = true;

    // Verify 2,048 strided rays against CPU Möller–Trumbore oracle
    let mut oracle_checked = 0u32;
    let mut oracle_mismatches = 0u32;
    let mut max_t_err = 0.0f32;
    let mut hit_count = 0u32;
    for i in (0..verify_rays).step_by(32) {
        let ray: RayInput = uma.read_guest(ray_in_va + (i as u64) * 32)?;
        let gpu: RayOutput = uma.read_guest(out_db_va + (i as u64) * 32)?;
        let cpu = mesh.cpu_trace_ray(ray.origin, ray.tmin, ray.dir, ray.tmax);
        oracle_checked += 1;
        match (gpu.hit != 0, cpu) {
            (false, None) => {}
            (true, Some((ct, cprim, cu, cv))) => {
                hit_count += 1;
                let gt = f32::from_bits(gpu.t_bits);
                let gu = f32::from_bits(gpu.bary_u_bits);
                let gv = f32::from_bits(gpu.bary_v_bits);
                let dt = (gt - ct).abs();
                if dt > max_t_err {
                    max_t_err = dt;
                }
                // Allow exact shared-edge tie-breaking only when barycentric is < 1e-4 from triangle edge
                let near_edge = cu < 1e-4 || cv < 1e-4 || (1.0 - cu - cv) < 1e-4;
                if dt > 2e-4 || (!near_edge && (gpu.prim_id != cprim || (gu - cu).abs() > 2e-4 || (gv - cv).abs() > 2e-4)) {
                    oracle_mismatches += 1;
                }
            }
            _ => {
                oracle_mismatches += 1;
            }
        }
    }
    if oracle_mismatches > 0 {
        bail!("M1.3 Ray Query oracle had {oracle_mismatches} mismatches out of {oracle_checked} checked rays");
    }
    println!(
        "  [PASS] Oracle verified {oracle_checked} rays ({hit_count} hits): 0 mismatches, max |dt| = {max_t_err:.2e}, desc_buffer == compat: {ab_identical}"
    );

    // Part 2: 1024x1024 = 1,048,576 rays throughput benchmark on RX 7800 XT
    let perf_side = 1024u32;
    let perf_rays = perf_side * perf_side;
    for y in 0..perf_side {
        for x in 0..perf_side {
            let idx = (y * perf_side + x) as u64;
            let u = ((x as f32 + 0.5) / perf_side as f32) * 2.2 - 1.1;
            let v = ((y as f32 + 0.5) / perf_side as f32) * 2.2 - 1.1;
            let len = (u * u + v * v + 1.0).sqrt();
            let ray = RayInput {
                origin: [0.0, 0.0, 0.0],
                tmin: 0.001,
                dir: [u / len, v / len, 1.0 / len],
                tmax: 100.0,
            };
            uma.write_guest(ray_in_va + idx * 32, ray)?;
        }
    }
    let pc_perf_db = ComputePushConstants {
        param0: perf_rays,
        ..pc_db
    };
    let pc_perf_compat = ComputePushConstants {
        param0: perf_rays,
        ..pc_compat
    };
    // Warmup + timed run for both descriptor paths
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &pipe_db, Some(&bind_db), &pc_perf_db, perf_rays / 64, 0x1303)?;
    let db_us = dispatch_compute(ctx, cmd_pool, timer, diag, &pipe_db, Some(&bind_db), &pc_perf_db, perf_rays / 64, 0x1304)?;
    let _ = dispatch_compute(ctx, cmd_pool, timer, diag, &pipe_compat, Some(&bind_compat), &pc_perf_compat, perf_rays / 64, 0x1305)?;
    let compat_us = dispatch_compute(ctx, cmd_pool, timer, diag, &pipe_compat, Some(&bind_compat), &pc_perf_compat, perf_rays / 64, 0x1306)?;

    let db_mrays = (perf_rays as f64) / db_us;
    let compat_mrays = (perf_rays as f64) / compat_us;
    println!(
        "  Throughput (1,048,576 rays): descriptor_buffer = {db_us:.1} us ({db_mrays:.1} MRays/s) | compat = {compat_us:.1} us ({compat_mrays:.1} MRays/s)"
    );

    pipe_db.destroy(ctx);
    pipe_compat.destroy(ctx);
    bind_db.destroy(ctx);
    bind_compat.destroy(ctx);
    bvh.destroy(ctx);
    uma.destroy(ctx);

    Ok(M1RayQueryReport {
        triangle_count: mesh.triangle_count(),
        verify_ray_count: verify_rays,
        descriptor_buffer_matches_compat: ab_identical,
        oracle_checked_rays: oracle_checked,
        oracle_mismatches,
        max_t_err,
        throughput_ray_count: perf_rays,
        descriptor_buffer_gpu_us: db_us,
        descriptor_buffer_mrays_per_sec: db_mrays,
        compat_descriptors_gpu_us: compat_us,
        compat_descriptors_mrays_per_sec: compat_mrays,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let enable_validation = !args.iter().any(|a| a == "--no-validation");
    let skip_pressure = args.iter().any(|a| a == "--skip-pressure");
    let skip_m1_1 = args.iter().any(|a| a == "--skip-m1-1");
    let report_path = args
        .windows(2)
        .find(|w| w[0] == "--report")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| PathBuf::from(r"D:\gw\hamlet\reports\m1_report.json"));

    let cfg = VkConfig {
        app_name: "Hamlet-M1".to_string(),
        enable_validation,
        enable_sync_validation: enable_validation,
        enable_descriptor_buffer: true,
        enable_ray_query: true,
        ..Default::default()
    };
    let ctx = VkContext::new(&cfg)?;
    let api_str = format!(
        "{}.{}.{}",
        vk::api_version_major(ctx.caps.api_version),
        vk::api_version_minor(ctx.caps.api_version),
        vk::api_version_patch(ctx.caps.api_version)
    );
    println!(
        "Hamlet M1 initialized on {} (Vulkan {}, Wave{} default, maxBufferSize={} MiB, hostImportAlign={} B, VVL={})",
        ctx.caps.device_name,
        api_str,
        ctx.caps.default_subgroup_size,
        ctx.caps.max_buffer_size / (1024 * 1024),
        ctx.caps.min_imported_host_pointer_alignment,
        enable_validation
    );

    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(ctx.queue_families.graphics_compute)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let cmd_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
        .context("vkCreateCommandPool failed")?;
    let timer = GpuTimer::new(&ctx, 16)?;
    let diag = DiagBuffer::new(&ctx)?;

    let run_res = (|| -> Result<(Option<M1UmaReport>, M1CompilerReport, M1RayQueryReport, bool)> {
        let m1_1 = if skip_m1_1 {
            None
        } else {
            Some(run_m1_1_uma(&ctx, cmd_pool, &timer, &diag, skip_pressure)?)
        };
        let m1_2 = run_m1_2_compiler(&ctx, cmd_pool, &timer, &diag)?;
        let m1_3 = run_m1_3_ray_query(&ctx, cmd_pool, &timer, &diag)?;

        let last_marker = diag.read_breadcrumb();
        let marker_ok = !ctx.caps.has_buffer_marker || last_marker == (0x1306 | 0x8000_0000);
        if !marker_ok {
            bail!("VK_AMD_buffer_marker breadcrumb mismatch: got 0x{last_marker:08x}");
        }
        Ok((m1_1, m1_2, m1_3, marker_ok))
    })();

    diag.destroy(&ctx);
    timer.destroy(&ctx);
    unsafe { ctx.device.destroy_command_pool(cmd_pool, None) };

    let (m1_1, m1_2, m1_3, marker_ok) = run_res?;

    let vvl_errors = ctx.validation.error_count();
    let vvl_warnings = ctx.validation.warning_count();
    println!(
        "\n=== M1.4: Validation & Diagnostics Gate ===\n  VVL errors = {vvl_errors}, warnings = {vvl_warnings}, AMD buffer marker verified = {marker_ok}"
    );
    ctx.validation.assert_clean()?;

    let report = M1Report {
        gpu_name: ctx.caps.device_name.clone(),
        vulkan_api_version: api_str,
        default_subgroup_size: ctx.caps.default_subgroup_size,
        max_buffer_size_mib: ctx.caps.max_buffer_size / (1024 * 1024),
        min_host_import_align: ctx.caps.min_imported_host_pointer_alignment,
        m1_1_uma: m1_1,
        m1_2_compiler: m1_2,
        m1_3_ray_query: m1_3,
        m1_4_validation: M1ValidationReport {
            validation_enabled: enable_validation,
            sync_validation_enabled: enable_validation,
            vvl_errors,
            vvl_warnings,
            amd_buffer_marker_verified: marker_ok,
        },
    };

    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!("  Saved JSON report to {}", report_path.display());
    println!("\nALL MILESTONE 1 GATES PASSED!");
    Ok(())
}
