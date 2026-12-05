use anyhow::{Context, Result};
use ash::vk;
use hamlet_vk::VkContext;
use serde::Serialize;
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Snapshot of OS process memory usage (used to prove zero shadow-copy overhead).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ProcessMemorySnapshot {
    pub working_set_bytes: u64,
    pub private_usage_bytes: u64,
}

pub fn query_process_memory() -> Result<ProcessMemorySnapshot> {
    let mut counters: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters as *mut PROCESS_MEMORY_COUNTERS_EX as *mut _,
            counters.cb,
        )
    };
    if ok == 0 {
        anyhow::bail!("K32GetProcessMemoryInfo failed");
    }
    Ok(ProcessMemorySnapshot {
        working_set_bytes: counters.WorkingSetSize as u64,
        private_usage_bytes: counters.PrivateUsage as u64,
    })
}

/// 64-bit GPU timestamp query pool for micro-profiling compute/DMA passes.
pub struct GpuTimer {
    pool: vk::QueryPool,
    capacity: u32,
    timestamp_period_ns: f64,
}

impl GpuTimer {
    pub fn new(ctx: &VkContext, capacity: u32) -> Result<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(capacity);
        let pool = unsafe { ctx.device.create_query_pool(&info, None) }
            .context("vkCreateQueryPool(TIMESTAMP) failed")?;
        Ok(Self {
            pool,
            capacity,
            timestamp_period_ns: ctx.caps.timestamp_period_ns as f64,
        })
    }

    pub fn reset(&self, ctx: &VkContext, cmd: vk::CommandBuffer) {
        unsafe { ctx.device.cmd_reset_query_pool(cmd, self.pool, 0, self.capacity) };
    }

    pub fn write(&self, ctx: &VkContext, cmd: vk::CommandBuffer, stage: vk::PipelineStageFlags2, slot: u32) {
        unsafe { ctx.device.cmd_write_timestamp2(cmd, stage, self.pool, slot) };
    }

    /// Read elapsed microseconds between `start_slot` and `end_slot` after GPU completion.
    pub fn elapsed_us(&self, ctx: &VkContext, start_slot: u32, end_slot: u32) -> Result<f64> {
        let count = (end_slot - start_slot + 1) as usize;
        let mut results = vec![0u64; count];
        unsafe {
            ctx.device.get_query_pool_results(
                self.pool,
                start_slot,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .context("vkGetQueryPoolResults failed")?;
        let ticks = results[count - 1].saturating_sub(results[0]);
        Ok((ticks as f64 * self.timestamp_period_ns) / 1_000.0)
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe { ctx.device.destroy_query_pool(self.pool, None) };
    }
}

/// GPU-side NaN/Inf/OOB sentinel buffer layout (addressed via BDA in instrumented shaders).
/// Layout (32 bytes, 8-byte aligned):
///   offset  0: u32 error_count (atomic increment)
///   offset  4: u32 first_kind (1 = NaN, 2 = Inf, 3 = OOB)
///   offset  8: u32 first_shader_id
///   offset 12: u32 first_pc
///   offset 16: u32 first_lane_id
///   offset 20: u32 first_workgroup_x
///   offset 24: u32 first_bits (raw f32 bits that triggered the fault)
///   offset 28: u32 reserved
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct FpSentinelRecord {
    pub error_count: u32,
    pub first_kind: u32,
    pub first_shader_id: u32,
    pub first_pc: u32,
    pub first_lane_id: u32,
    pub first_workgroup_x: u32,
    pub first_bits: u32,
    pub reserved: u32,
}

/// Host-coherent BDA buffer for per-pass NaN/Inf verification + AMD crash breadcrumbs.
pub struct DiagBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bda: u64,
    mapped: *mut u8,
    size: u64,
}

unsafe impl Send for DiagBuffer {}
unsafe impl Sync for DiagBuffer {}

impl DiagBuffer {
    pub fn new(ctx: &VkContext) -> Result<Self> {
        let size = 4096u64;
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None) }?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_type = ctx.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut alloc_flags);
        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }?;
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }?;
        let bda = unsafe {
            ctx.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        let mapped =
            unsafe { ctx.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }?
                as *mut u8;
        unsafe { std::ptr::write_bytes(mapped, 0, size as usize) };
        ctx.set_object_name(buffer, "hamlet_diag_sentinel");
        Ok(Self {
            buffer,
            memory,
            bda,
            mapped,
            size,
        })
    }

    pub fn clear(&self) {
        unsafe { std::ptr::write_bytes(self.mapped, 0, self.size as usize) };
    }

    pub fn read_sentinel(&self) -> FpSentinelRecord {
        unsafe { std::ptr::read_volatile(self.mapped as *const FpSentinelRecord) }
    }

    /// Stamp a crash-diagnostic breadcrumb into offset 256 of the diag buffer via `VK_AMD_buffer_marker`.
    pub fn write_breadcrumb(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        stage: vk::PipelineStageFlags,
        marker: u32,
    ) {
        if let Some(ref bm) = ctx.amd_buffer_marker {
            unsafe {
                (bm.fp().cmd_write_buffer_marker_amd)(cmd, stage, self.buffer, 256, marker);
            }
        }
    }

    pub fn read_breadcrumb(&self) -> u32 {
        unsafe { std::ptr::read_volatile(self.mapped.add(256) as *const u32) }
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.unmap_memory(self.memory);
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}
