use anyhow::{Context, Result, bail};
use ash::vk;
use hamlet_vk::VkContext;
use std::collections::HashMap;
use std::ptr::NonNull;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

/// 64 KiB guest virtual memory page size (matches Xbox/Windows large virtual granularity).
pub const GUEST_PAGE_SIZE: u64 = 64 * 1024;
pub const GUEST_PAGE_SHIFT: u32 = 16;

/// 256 MiB host-imported slab size (1/8th of RX 7800 XT's 2 GiB maxBufferSize).
pub const DEFAULT_SLAB_SIZE: u64 = 256 * 1024 * 1024;

/// Residency priority tiers for `VK_EXT_pageable_device_local_memory`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResidencyTier {
    /// Active render targets, depth buffers, BVHs, GPU page table.
    Critical,
    /// Hot sampled textures, active vertex/index/uniform buffers.
    Hot,
    /// Cold streamed assets / mip tails eligible for WDDM paging first.
    Cold,
}

impl ResidencyTier {
    pub fn priority(self) -> f32 {
        match self {
            ResidencyTier::Critical => 1.0,
            ResidencyTier::Hot => 0.7,
            ResidencyTier::Cold => 0.2,
        }
    }
}

/// A single 4 KiB-aligned OS allocation imported zero-copy into Vulkan via `VK_EXT_external_memory_host`.
pub struct HostSlab {
    pub guest_base: u64,
    pub size: u64,
    pub host_ptr: NonNull<u8>,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bda: u64,
    pub coherent: bool,
}

unsafe impl Send for HostSlab {}

impl HostSlab {
    pub fn new(ctx: &VkContext, guest_base: u64, size: u64, name: &str) -> Result<Self> {
        let align = ctx.caps.min_imported_host_pointer_alignment.max(4096);
        if size == 0 || (size % align) != 0 {
            bail!("HostSlab size {size} must be a non-zero multiple of {align}");
        }
        if size > ctx.caps.max_buffer_size {
            bail!(
                "HostSlab size {size} exceeds device maxBufferSize {}",
                ctx.caps.max_buffer_size
            );
        }

        // VirtualAlloc guarantees 64 KiB base alignment on Windows x64.
        let raw_ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size as usize,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        let host_ptr = NonNull::new(raw_ptr as *mut u8)
            .ok_or_else(|| anyhow::anyhow!("VirtualAlloc({size} bytes) failed"))?;

        let ptr_addr = host_ptr.as_ptr() as u64;
        if (ptr_addr % align) != 0 {
            unsafe { VirtualFree(host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE) };
            bail!("VirtualAlloc pointer 0x{ptr_addr:x} is not aligned to {align}");
        }

        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);

        let buffer = match unsafe { ctx.device.create_buffer(&buf_info, None) } {
            Ok(b) => b,
            Err(e) => {
                unsafe { VirtualFree(host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE) };
                return Err(e).context("vkCreateBuffer for HostSlab failed");
            }
        };

        let buf_req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        if buf_req.size > size {
            unsafe {
                ctx.device.destroy_buffer(buffer, None);
                VirtualFree(host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE);
            }
            bail!(
                "Buffer memory requirement {} exceeds VirtualAlloc host slab size {size}",
                buf_req.size
            );
        }

        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        let host_props_res = unsafe {
            (ctx.ext_external_memory_host
                .fp()
                .get_memory_host_pointer_properties_ext)(
                ctx.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr.as_ptr() as *const _,
                &mut host_props,
            )
            .result()
        };
        if let Err(e) = host_props_res {
            unsafe {
                ctx.device.destroy_buffer(buffer, None);
                VirtualFree(host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE);
            }
            return Err(e).context("vkGetMemoryHostPointerPropertiesEXT failed");
        }

        let valid_type_bits = buf_req.memory_type_bits & host_props.memory_type_bits;
        // Require HOST_COHERENT (preferring HOST_CACHED for full DDR5 CPU read speed).
        let mem_type = ctx
            .find_memory_type(
                valid_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|_| {
                ctx.find_memory_type(
                    valid_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
            })
            .context("No HOST_COHERENT memory type available for VK_EXT_external_memory_host")?;
        let coherent = true;

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(host_ptr.as_ptr() as *mut _);
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        // Imported allocation_size must not exceed the VirtualAlloc host allocation size.
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(mem_type)
            .push_next(&mut import_info)
            .push_next(&mut alloc_flags);

        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                eprintln!(
                    "[HostSlab::new] allocate_memory failed for {name}: err={e:?}, size={size}, req.size={}, req.align={}, buf_bits=0x{:x}, host_bits=0x{:x}, chosen_type={mem_type} (flags={:?})",
                    buf_req.size,
                    buf_req.alignment,
                    buf_req.memory_type_bits,
                    host_props.memory_type_bits,
                    ctx.memory_properties.memory_types[mem_type as usize].property_flags
                );
                unsafe {
                    ctx.device.destroy_buffer(buffer, None);
                    VirtualFree(host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE);
                }
                return Err(e).context("vkAllocateMemory(HOST_ALLOCATION_EXT) failed");
            }
        };

        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
                VirtualFree(host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE);
            }
            return Err(e).context("vkBindBufferMemory for HostSlab failed");
        }

        let bda = unsafe {
            ctx.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        ctx.set_object_name(buffer, name);

        Ok(Self {
            guest_base,
            size,
            host_ptr,
            buffer,
            memory,
            bda,
            coherent,
        })
    }

    /// Raw pointer to the zero-copy host slab (never hand out `&[u8]` slices while GPU may access).
    pub fn as_ptr(&self) -> *mut u8 {
        self.host_ptr.as_ptr()
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
            VirtualFree(self.host_ptr.as_ptr() as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// A pageable `DEVICE_LOCAL` VRAM buffer managed with `VK_EXT_pageable_device_local_memory`.
pub struct PageableVramBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub bda: u64,
    pub tier: ResidencyTier,
}

impl PageableVramBuffer {
    pub fn new(
        ctx: &VkContext,
        size: u64,
        usage: vk::BufferUsageFlags,
        tier: ResidencyTier,
        name: &str,
    ) -> Result<Self> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None) }?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        let mem_type = ctx.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )?;

        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut priority_info =
            vk::MemoryPriorityAllocateInfoEXT::default().priority(tier.priority());
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut alloc_flags);
        if ctx.caps.has_pageable_device_local_memory {
            alloc_info = alloc_info.push_next(&mut priority_info);
        }

        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory(DEVICE_LOCAL) failed");
            }
        };

        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(e).context("vkBindBufferMemory(DEVICE_LOCAL) failed");
        }

        let bda = unsafe {
            ctx.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        ctx.set_object_name(buffer, name);

        Ok(Self {
            buffer,
            memory,
            size,
            bda,
            tier,
        })
    }

    pub fn set_tier(&mut self, ctx: &VkContext, tier: ResidencyTier) {
        self.tier = tier;
        if let Some(ref pageable) = ctx.ext_pageable_device_local_memory {
            unsafe {
                (pageable.fp().set_device_memory_priority_ext)(
                    ctx.device.handle(),
                    self.memory,
                    tier.priority(),
                );
            }
        }
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}

/// Promoted VRAM mirror for a contiguous guest VA range.
pub struct PromotedRange {
    pub guest_va: u64,
    pub size: u64,
    pub vram: PageableVramBuffer,
}

/// Unified zero-shadow-copy UMA memory manager.
///
/// Maps an arbitrary guest VA space (e.g. 10 GiB across 40 x 256 MiB slabs) combining:
/// - Zero-copy OS RAM slabs via `VK_EXT_external_memory_host` (CPU+GPU direct access, zero shadow copy)
/// - Optional `DEVICE_LOCAL` pageable VRAM slabs via `VK_EXT_pageable_device_local_memory`
/// All slabs are published into a single unified GPU-resident BDA page table (`page_table[guest_va >> 16]`).
pub struct UmaMemory {
    pub slab_size: u64,
    pub total_guest_bytes: u64,
    pub page_count: usize,
    pub slabs: Vec<HostSlab>,
    pub vram_slabs: Vec<PageableVramBuffer>,
    pub page_table_buffer: vk::Buffer,
    pub page_table_memory: vk::DeviceMemory,
    pub page_table_bda: u64,
    page_table_mapped: *mut u64,
    promoted: HashMap<u64, PromotedRange>,
}

unsafe impl Send for UmaMemory {}

impl UmaMemory {
    /// Allocate `slab_count` zero-copy host slabs of `slab_size` bytes each and build the GPU page table.
    pub fn new(ctx: &VkContext, slab_count: usize, slab_size: u64) -> Result<Self> {
        Self::new_hybrid(ctx, slab_count, 0, slab_size)
    }

    /// Allocate `host_slab_count` zero-copy host-imported slabs followed by `vram_slab_count`
    /// pageable `DEVICE_LOCAL` VRAM slabs, unified under one contiguous guest VA BDA page table.
    pub fn new_hybrid(
        ctx: &VkContext,
        host_slab_count: usize,
        vram_slab_count: usize,
        slab_size: u64,
    ) -> Result<Self> {
        if slab_size % GUEST_PAGE_SIZE != 0 {
            bail!("slab_size {slab_size} must be a multiple of GUEST_PAGE_SIZE ({GUEST_PAGE_SIZE})");
        }
        let total_slabs = host_slab_count + vram_slab_count;
        let total_guest_bytes = total_slabs as u64 * slab_size;
        let page_count = (total_guest_bytes / GUEST_PAGE_SIZE) as usize;
        let pt_bytes = (page_count as u64) * std::mem::size_of::<u64>() as u64;

        let mut slabs = Vec::with_capacity(host_slab_count);
        for i in 0..host_slab_count {
            let guest_base = i as u64 * slab_size;
            let name = format!("hamlet_uma_host_slab_{i:02}");
            match HostSlab::new(ctx, guest_base, slab_size, &name) {
                Ok(slab) => slabs.push(slab),
                Err(e) => {
                    for s in slabs {
                        s.destroy(ctx);
                    }
                    return Err(e);
                }
            }
        }

        let mut vram_slabs = Vec::with_capacity(vram_slab_count);
        for j in 0..vram_slab_count {
            let name = format!("hamlet_uma_vram_slab_{j:02}");
            match PageableVramBuffer::new(
                ctx,
                slab_size,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                ResidencyTier::Hot,
                &name,
            ) {
                Ok(vb) => vram_slabs.push(vb),
                Err(e) => {
                    for vb in vram_slabs {
                        vb.destroy(ctx);
                    }
                    for s in slabs {
                        s.destroy(ctx);
                    }
                    return Err(e);
                }
            }
        }

        // Allocate host-coherent BDA page table buffer so CPU updates are immediately visible to GPU.
        let pt_buf_info = vk::BufferCreateInfo::default()
            .size(pt_bytes.max(64))
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let page_table_buffer = unsafe { ctx.device.create_buffer(&pt_buf_info, None) }?;
        let pt_req = unsafe { ctx.device.get_buffer_memory_requirements(page_table_buffer) };
        let pt_mem_type = ctx.find_memory_type(
            pt_req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let pt_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(pt_req.size)
            .memory_type_index(pt_mem_type)
            .push_next(&mut alloc_flags);
        let page_table_memory = unsafe { ctx.device.allocate_memory(&pt_alloc, None) }?;
        unsafe {
            ctx.device
                .bind_buffer_memory(page_table_buffer, page_table_memory, 0)
        }?;
        let page_table_bda = unsafe {
            ctx.device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(page_table_buffer),
            )
        };
        let page_table_mapped = unsafe {
            ctx.device
                .map_memory(page_table_memory, 0, pt_bytes, vk::MemoryMapFlags::empty())
        }? as *mut u64;
        ctx.set_object_name(page_table_buffer, "hamlet_uma_page_table");

        // Populate initial page table: host slabs first, then pageable VRAM slabs.
        let pages_per_slab = (slab_size / GUEST_PAGE_SIZE) as usize;
        for (slab_idx, slab) in slabs.iter().enumerate() {
            let base_page = slab_idx * pages_per_slab;
            for p in 0..pages_per_slab {
                let bda = slab.bda + (p as u64) * GUEST_PAGE_SIZE;
                unsafe {
                    *page_table_mapped.add(base_page + p) = bda;
                }
            }
        }
        for (j, vslab) in vram_slabs.iter().enumerate() {
            let base_page = (host_slab_count + j) * pages_per_slab;
            for p in 0..pages_per_slab {
                let bda = vslab.bda + (p as u64) * GUEST_PAGE_SIZE;
                unsafe {
                    *page_table_mapped.add(base_page + p) = bda;
                }
            }
        }

        Ok(Self {
            slab_size,
            total_guest_bytes,
            page_count,
            slabs,
            vram_slabs,
            page_table_buffer,
            page_table_memory,
            page_table_bda,
            page_table_mapped,
            promoted: HashMap::new(),
        })
    }

    /// DMA-copy a host-slab range into a VRAM slab offset (used to seed GPU-resident VRAM slabs).
    pub fn upload_to_vram_slab(
        &self,
        ctx: &VkContext,
        cmd_pool: vk::CommandPool,
        src_host_slab: usize,
        src_offset: u64,
        dst_vram_slab: usize,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            ctx.device.begin_command_buffer(cmd, &begin)?;
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::HOST)
                .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            let region = [vk::BufferCopy::default()
                .src_offset(src_offset)
                .dst_offset(dst_offset)
                .size(size)];
            ctx.device.cmd_copy_buffer(
                cmd,
                self.slabs[src_host_slab].buffer,
                self.vram_slabs[dst_vram_slab].buffer,
                &region,
            );
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
            ctx.device.end_command_buffer(cmd)?;
        }
        ctx.submit_and_wait(&ctx.graphics_queue, cmd)?;
        unsafe { ctx.device.free_command_buffers(cmd_pool, &[cmd]) };
        Ok(())
    }

    fn is_promoted(&self, guest_va: u64, len: usize) -> bool {
        let end = guest_va.saturating_add(len as u64);
        self.promoted
            .values()
            .any(|r| guest_va < r.guest_va + r.size && end > r.guest_va)
    }

    /// Translate a guest VA to a direct CPU raw pointer inside its backing host slab.
    /// Rejects addresses currently promoted to `DEVICE_LOCAL` VRAM (must demote first to avoid stale reads).
    pub fn host_ptr_at(&self, guest_va: u64, len: usize) -> Result<*mut u8> {
        if self.is_promoted(guest_va, len) {
            bail!("guest VA 0x{guest_va:x} is currently promoted to DEVICE_LOCAL VRAM; demote before CPU access");
        }
        let slab_idx = (guest_va / self.slab_size) as usize;
        let offset = (guest_va % self.slab_size) as usize;
        let slab = self
            .slabs
            .get(slab_idx)
            .ok_or_else(|| anyhow::anyhow!("guest VA 0x{guest_va:x} out of host-slab range"))?;
        if offset + len > slab.size as usize {
            bail!("access at guest VA 0x{guest_va:x} len {len} crosses slab boundary");
        }
        Ok(unsafe { slab.host_ptr.as_ptr().add(offset) })
    }

    /// Write a `Copy` value directly into zero-copy guest RAM (unaligned-safe, requires `&mut self`).
    pub fn write_guest<T: Copy>(&mut self, guest_va: u64, value: T) -> Result<()> {
        let ptr = self.host_ptr_at(guest_va, std::mem::size_of::<T>())? as *mut T;
        unsafe { std::ptr::write_unaligned(ptr, value) };
        Ok(())
    }

    /// Read a `Copy` value directly from zero-copy guest RAM (unaligned-safe).
    pub fn read_guest<T: Copy>(&self, guest_va: u64) -> Result<T> {
        let ptr = self.host_ptr_at(guest_va, std::mem::size_of::<T>())? as *const T;
        Ok(unsafe { std::ptr::read_unaligned(ptr) })
    }

    /// Look up the current GPU BDA for a 64 KiB-aligned guest VA from the page table.
    pub fn current_page_bda(&self, guest_va: u64) -> Result<u64> {
        let page = (guest_va >> GUEST_PAGE_SHIFT) as usize;
        if page >= self.page_count {
            bail!("guest VA 0x{guest_va:x} page {page} out of range");
        }
        Ok(unsafe { *self.page_table_mapped.add(page) } + (guest_va & (GUEST_PAGE_SIZE - 1)))
    }

    /// Promote a page-aligned guest VA range (contained within one slab) to `DEVICE_LOCAL` VRAM.
    /// Records the DMA copy on `cmd` and updates the GPU page table to point to the VRAM BDA.
    pub fn promote_to_vram(
        &mut self,
        ctx: &VkContext,
        cmd_pool: vk::CommandPool,
        guest_va: u64,
        size: u64,
        tier: ResidencyTier,
    ) -> Result<u64> {
        if guest_va % GUEST_PAGE_SIZE != 0 || size % GUEST_PAGE_SIZE != 0 || size == 0 {
            bail!("promote_to_vram requires 64 KiB aligned guest_va and non-zero aligned size");
        }
        let slab_idx = (guest_va / self.slab_size) as usize;
        let slab_offset = guest_va % self.slab_size;
        if slab_idx >= self.slabs.len() || slab_offset + size > self.slab_size {
            bail!("promote_to_vram range 0x{guest_va:x}+{size} must lie inside a single slab");
        }

        if self.is_promoted(guest_va, size as usize) {
            bail!("guest VA range 0x{guest_va:x}+{size} overlaps an already promoted VRAM range");
        }
        // Fence-gate before repointing GPU page table entries.
        unsafe { ctx.device.device_wait_idle() }?;

        let name = format!("hamlet_promoted_0x{guest_va:x}");
        let vram = PageableVramBuffer::new(
            ctx,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            tier,
            &name,
        )?;
        let vram_bda = vram.bda;

        // DMA copy from host slab -> DEVICE_LOCAL VRAM
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            ctx.device.begin_command_buffer(cmd, &begin)?;
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::HOST)
                .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            let region = [vk::BufferCopy::default()
                .src_offset(slab_offset)
                .dst_offset(0)
                .size(size)];
            ctx.device
                .cmd_copy_buffer(cmd, self.slabs[slab_idx].buffer, vram.buffer, &region);
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
            ctx.device.end_command_buffer(cmd)?;
        }
        ctx.submit_and_wait(&ctx.graphics_queue, cmd)?;
        unsafe { ctx.device.free_command_buffers(cmd_pool, &[cmd]) };

        // Repoint page table entries to VRAM BDA
        let start_page = (guest_va >> GUEST_PAGE_SHIFT) as usize;
        let num_pages = (size >> GUEST_PAGE_SHIFT) as usize;
        for p in 0..num_pages {
            unsafe {
                *self.page_table_mapped.add(start_page + p) =
                    vram_bda + (p as u64) * GUEST_PAGE_SIZE;
            }
        }

        self.promoted.insert(
            guest_va,
            PromotedRange {
                guest_va,
                size,
                vram,
            },
        );
        Ok(vram_bda)
    }

    /// Demote a promoted VRAM range back to its zero-copy host slab (copying data back if `copy_back`).
    pub fn demote_from_vram(
        &mut self,
        ctx: &VkContext,
        cmd_pool: vk::CommandPool,
        guest_va: u64,
        copy_back: bool,
    ) -> Result<()> {
        unsafe { ctx.device.device_wait_idle() }?;
        let range = self
            .promoted
            .remove(&guest_va)
            .ok_or_else(|| anyhow::anyhow!("guest VA 0x{guest_va:x} is not promoted"))?;
        let slab_idx = (guest_va / self.slab_size) as usize;
        let slab_offset = guest_va % self.slab_size;

        if copy_back {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                ctx.device.begin_command_buffer(cmd, &begin)?;
                let region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(slab_offset)
                    .size(range.size)];
                ctx.device.cmd_copy_buffer(
                    cmd,
                    range.vram.buffer,
                    self.slabs[slab_idx].buffer,
                    &region,
                );
                let host_barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&host_barrier);
                ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                ctx.device.end_command_buffer(cmd)?;
            }
            ctx.submit_and_wait(&ctx.graphics_queue, cmd)?;
            unsafe { ctx.device.free_command_buffers(cmd_pool, &[cmd]) };
        }

        // Restore page table entries to zero-copy host slab BDA
        let start_page = (guest_va >> GUEST_PAGE_SHIFT) as usize;
        let num_pages = (range.size >> GUEST_PAGE_SHIFT) as usize;
        let slab_base_bda = self.slabs[slab_idx].bda + slab_offset;
        for p in 0..num_pages {
            unsafe {
                *self.page_table_mapped.add(start_page + p) =
                    slab_base_bda + (p as u64) * GUEST_PAGE_SIZE;
            }
        }

        range.vram.destroy(ctx);
        Ok(())
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        for (_, r) in self.promoted.drain() {
            r.vram.destroy(ctx);
        }
        unsafe {
            ctx.device.unmap_memory(self.page_table_memory);
            ctx.device.destroy_buffer(self.page_table_buffer, None);
            ctx.device.free_memory(self.page_table_memory, None);
        }
        for vslab in self.vram_slabs {
            vslab.destroy(ctx);
        }
        for slab in self.slabs {
            slab.destroy(ctx);
        }
    }
}
