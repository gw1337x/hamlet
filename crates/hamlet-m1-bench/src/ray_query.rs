use anyhow::{Context, Result, bail};
use ash::vk;
use hamlet_mem::{PageableVramBuffer, ResidencyTier};
use hamlet_vk::VkContext;

/// Deterministic scene geometry for M1.3 hardware Ray Query verification.
pub struct ProceduralMesh {
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl ProceduralMesh {
    /// Generates a deterministic 32x32 corrugated wave grid (2048 triangles) + 4 foreground occluders (2052 tris).
    pub fn build_m1_scene() -> Self {
        let grid = 32usize;
        let mut vertices = Vec::with_capacity((grid + 1) * (grid + 1) + 12);
        let mut indices = Vec::with_capacity(grid * grid * 6 + 12);

        for gy in 0..=grid {
            for gx in 0..=grid {
                let u = (gx as f32 / grid as f32) * 2.0 - 1.0; // [-1, 1]
                let v = (gy as f32 / grid as f32) * 2.0 - 1.0; // [-1, 1]
                let z = 3.0 + 0.25 * (u * 5.0).sin() * (v * 5.0).cos();
                vertices.push([u * 2.0, v * 2.0, z]);
            }
        }
        let stride = (grid + 1) as u32;
        for gy in 0..grid as u32 {
            for gx in 0..grid as u32 {
                let i0 = gy * stride + gx;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
            }
        }

        // Foreground occluder quad (2 triangles) + side fins (2 triangles) at z ~ 1.8
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&[
            [-0.45, -0.35, 1.80],
            [0.45, -0.35, 1.85],
            [0.40, 0.40, 1.75],
            [-0.40, 0.45, 1.82],
            [-1.30, -0.50, 2.20],
            [-0.75, -0.20, 2.10],
            [-1.00, 0.60, 2.30],
            [0.80, -0.40, 2.15],
            [1.35, 0.10, 2.05],
            [0.95, 0.65, 2.25],
        ]);
        indices.extend_from_slice(&[
            base,
            base + 1,
            base + 2,
            base,
            base + 2,
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
            base + 8,
            base + 9,
        ]);

        Self { vertices, indices }
    }

    pub fn triangle_count(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }

    /// Exact CPU Möller–Trumbore closest-hit oracle for verifying RX 7800 XT `VK_KHR_ray_query`.
    pub fn cpu_trace_ray(
        &self,
        origin: [f32; 3],
        tmin: f32,
        dir: [f32; 3],
        tmax: f32,
    ) -> Option<(f32, u32, f32, f32)> {
        let mut best_t = tmax;
        let mut best_hit: Option<(f32, u32, f32, f32)> = None;

        for tri_idx in 0..self.triangle_count() {
            let i0 = self.indices[(tri_idx * 3) as usize] as usize;
            let i1 = self.indices[(tri_idx * 3 + 1) as usize] as usize;
            let i2 = self.indices[(tri_idx * 3 + 2) as usize] as usize;
            let v0 = self.vertices[i0];
            let v1 = self.vertices[i1];
            let v2 = self.vertices[i2];

            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let pvec = cross(dir, e2);
            let det = dot(e1, pvec);
            if det.abs() < 1e-8 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
            let u = dot(tvec, pvec) * inv_det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let qvec = cross(tvec, e1);
            let v = dot(dir, qvec) * inv_det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = dot(e2, qvec) * inv_det;
            if t >= tmin && t < best_t {
                best_t = t;
                best_hit = Some((t, tri_idx, u, v));
            }
        }
        best_hit
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Owned hardware BLAS + TLAS living in `DEVICE_LOCAL` VRAM.
pub struct HardwareBvh {
    pub blas: vk::AccelerationStructureKHR,
    pub blas_buffer: PageableVramBuffer,
    pub tlas: vk::AccelerationStructureKHR,
    pub tlas_buffer: PageableVramBuffer,
    pub tlas_bda: u64,
    pub triangle_count: u32,
}

struct HostStagingBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bda: u64,
}

impl HostStagingBuffer {
    fn from_bytes(ctx: &VkContext, data: &[u8], usage: vk::BufferUsageFlags) -> Result<Self> {
        let size = (data.len() as u64).max(16);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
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
        let ptr =
            unsafe { ctx.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }?
                as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            ctx.device.unmap_memory(memory);
        }
        let bda = unsafe {
            ctx.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        Ok(Self {
            buffer,
            memory,
            bda,
        })
    }

    fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}

impl HardwareBvh {
    pub fn build(ctx: &VkContext, cmd_pool: vk::CommandPool, mesh: &ProceduralMesh) -> Result<Self> {
        let as_loader = ctx
            .khr_acceleration_structure
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("VK_KHR_acceleration_structure not enabled"))?;

        let vtx_bytes = unsafe {
            std::slice::from_raw_parts(
                mesh.vertices.as_ptr() as *const u8,
                mesh.vertices.len() * std::mem::size_of::<[f32; 3]>(),
            )
        };
        let idx_bytes = unsafe {
            std::slice::from_raw_parts(
                mesh.indices.as_ptr() as *const u8,
                mesh.indices.len() * std::mem::size_of::<u32>(),
            )
        };

        let vtx_buf = HostStagingBuffer::from_bytes(
            ctx,
            vtx_bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )?;
        let idx_buf = HostStagingBuffer::from_bytes(
            ctx,
            idx_bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )?;

        let tri_count = mesh.triangle_count();
        let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vtx_buf.bda,
            })
            .vertex_stride(std::mem::size_of::<[f32; 3]>() as u64)
            .max_vertex((mesh.vertices.len() as u32).saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR {
                device_address: idx_buf.bda,
            });
        let blas_geometries = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })];
        let blas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&blas_geometries);

        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            as_loader.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &blas_build_info,
                &[tri_count],
                &mut blas_sizes,
            );
        }

        let blas_buffer = PageableVramBuffer::new(
            ctx,
            blas_sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            ResidencyTier::Critical,
            "hamlet_m1_blas",
        )?;
        let blas_create = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(blas_buffer.buffer)
            .size(blas_sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        let blas = unsafe { as_loader.create_acceleration_structure(&blas_create, None) }
            .context("vkCreateAccelerationStructureKHR(BLAS) failed")?;
        let blas_bda = unsafe {
            as_loader.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(blas),
            )
        };

        // Instance buffer for TLAS
        let identity_transform = vk::TransformMatrixKHR {
            matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        };
        let instance = vk::AccelerationStructureInstanceKHR {
            transform: identity_transform,
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xFF),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas_bda,
            },
        };
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                &instance as *const _ as *const u8,
                std::mem::size_of::<vk::AccelerationStructureInstanceKHR>(),
            )
        };
        let inst_buf = HostStagingBuffer::from_bytes(
            ctx,
            inst_bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )?;

        let instances_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: inst_buf.bda,
            });
        let tlas_geometries = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: instances_data,
            })];
        let tlas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geometries);

        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            as_loader.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tlas_build_info,
                &[1],
                &mut tlas_sizes,
            );
        }

        let tlas_buffer = PageableVramBuffer::new(
            ctx,
            tlas_sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            ResidencyTier::Critical,
            "hamlet_m1_tlas",
        )?;
        let tlas_create = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(tlas_buffer.buffer)
            .size(tlas_sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        let tlas = unsafe { as_loader.create_acceleration_structure(&tlas_create, None) }
            .context("vkCreateAccelerationStructureKHR(TLAS) failed")?;
        let tlas_bda = unsafe {
            as_loader.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(tlas),
            )
        };

        // Scratch buffer aligned to device-queried minAccelerationStructureScratchOffsetAlignment
        let scratch_align = ctx.min_as_scratch_offset_alignment.max(256);
        let scratch_size = blas_sizes
            .build_scratch_size
            .max(tlas_sizes.build_scratch_size)
            + scratch_align * 2;
        let scratch = PageableVramBuffer::new(
            ctx,
            scratch_size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            ResidencyTier::Hot,
            "hamlet_m1_as_scratch",
        )?;
        let scratch_bda = (scratch.bda + scratch_align - 1) & !(scratch_align - 1);

        let blas_build = blas_build_info
            .dst_acceleration_structure(blas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        let tlas_build = tlas_build_info
            .dst_acceleration_structure(tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });

        let blas_range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(tri_count)];
        let tlas_range =
            [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

        unsafe {
            ctx.device.begin_command_buffer(cmd, &begin)?;
            as_loader.cmd_build_acceleration_structures(cmd, &[blas_build], &[&blas_range]);

            let blas_to_tlas = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .dst_access_mask(
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                )];
            ctx.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&blas_to_tlas),
            );

            as_loader.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&tlas_range]);

            let tlas_to_compute = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
            ctx.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&tlas_to_compute),
            );
            ctx.device.end_command_buffer(cmd)?;
        }

        ctx.submit_and_wait(&ctx.graphics_queue, cmd)?;
        unsafe { ctx.device.free_command_buffers(cmd_pool, &[cmd]) };

        scratch.destroy(ctx);
        inst_buf.destroy(ctx);
        idx_buf.destroy(ctx);
        vtx_buf.destroy(ctx);

        Ok(Self {
            blas,
            blas_buffer,
            tlas,
            tlas_buffer,
            tlas_bda,
            triangle_count: tri_count,
        })
    }

    pub fn destroy(self, ctx: &VkContext) {
        if let Some(ref as_loader) = ctx.khr_acceleration_structure {
            unsafe {
                as_loader.destroy_acceleration_structure(self.tlas, None);
                as_loader.destroy_acceleration_structure(self.blas, None);
            }
        }
        self.tlas_buffer.destroy(ctx);
        self.blas_buffer.destroy(ctx);
    }
}

/// Helper that binds `DescriptorSet 0, Binding 0 = AccelerationStructureKHR` via either
/// `VK_EXT_descriptor_buffer` (primary) or classic descriptor sets (`--compat-descriptors`).
pub enum TlasBinding {
    DescriptorBuffer {
        layout: vk::DescriptorSetLayout,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bda: u64,
    },
    DescriptorSet {
        layout: vk::DescriptorSetLayout,
        pool: vk::DescriptorPool,
        set: vk::DescriptorSet,
    },
}

impl TlasBinding {
    pub fn new(ctx: &VkContext, bvh: &HardwareBvh, use_descriptor_buffer: bool) -> Result<Self> {
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];

        if use_descriptor_buffer {
            let db = ctx
                .ext_descriptor_buffer
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("VK_EXT_descriptor_buffer not enabled"))?;
            let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
                .bindings(&binding)
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT);
            let layout = unsafe { ctx.device.create_descriptor_set_layout(&layout_info, None) }?;
            let mut layout_size = 0u64;
            unsafe {
                (db.fp().get_descriptor_set_layout_size_ext)(
                    ctx.device.handle(),
                    layout,
                    &mut layout_size,
                );
            }
            let align = ctx.caps.descriptor_buffer_offset_alignment.max(16);
            layout_size = (layout_size + align - 1) & !(align - 1);
            let mut binding_offset = 0u64;
            unsafe {
                (db.fp().get_descriptor_set_layout_binding_offset_ext)(
                    ctx.device.handle(),
                    layout,
                    0,
                    &mut binding_offset,
                );
            }
            let desc_size = ctx.caps.acceleration_structure_descriptor_size;
            if desc_size == 0 {
                bail!("accelerationStructureDescriptorSize is 0");
            }

            let buf_info = vk::BufferCreateInfo::default()
                .size(layout_size.max(64))
                .usage(
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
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
                ctx.device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                )
            };

            let ptr = unsafe {
                ctx.device
                    .map_memory(memory, 0, layout_size, vk::MemoryMapFlags::empty())
            }? as *mut u8;
            let get_info = vk::DescriptorGetInfoEXT::default()
                .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .data(vk::DescriptorDataEXT {
                    acceleration_structure: bvh.tlas_bda,
                });
            unsafe {
                (db.fp().get_descriptor_ext)(
                    ctx.device.handle(),
                    &get_info,
                    desc_size,
                    ptr.add(binding_offset as usize) as *mut _,
                );
                ctx.device.unmap_memory(memory);
            }
            ctx.set_object_name(buffer, "hamlet_m1_tlas_descriptor_buffer");

            Ok(Self::DescriptorBuffer {
                layout,
                buffer,
                memory,
                bda,
            })
        } else {
            let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
            let layout = unsafe { ctx.device.create_descriptor_set_layout(&layout_info, None) }?;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            let pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }?;
            let layouts = [layout];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            let set = unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) }?[0];

            let tlas_arr = [bvh.tlas];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&tlas_arr);
            let mut write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write);
            write.descriptor_count = 1;
            unsafe { ctx.device.update_descriptor_sets(&[write], &[]) };

            Ok(Self::DescriptorSet { layout, pool, set })
        }
    }

    pub fn layout(&self) -> vk::DescriptorSetLayout {
        match self {
            TlasBinding::DescriptorBuffer { layout, .. } => *layout,
            TlasBinding::DescriptorSet { layout, .. } => *layout,
        }
    }

    pub fn pipeline_flags(&self) -> vk::PipelineCreateFlags {
        match self {
            TlasBinding::DescriptorBuffer { .. } => {
                vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
            }
            TlasBinding::DescriptorSet { .. } => vk::PipelineCreateFlags::empty(),
        }
    }

    pub fn cmd_bind(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        pipeline_layout: vk::PipelineLayout,
    ) {
        match self {
            TlasBinding::DescriptorBuffer { bda, .. } => {
                let db = ctx.ext_descriptor_buffer.as_ref().unwrap();
                let binding_info = [vk::DescriptorBufferBindingInfoEXT::default()
                    .address(*bda)
                    .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
                let indices = [0u32];
                let offsets = [0u64];
                unsafe {
                    (db.fp().cmd_bind_descriptor_buffers_ext)(
                        cmd,
                        binding_info.len() as u32,
                        binding_info.as_ptr(),
                    );
                    (db.fp().cmd_set_descriptor_buffer_offsets_ext)(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline_layout,
                        0,
                        1,
                        indices.as_ptr(),
                        offsets.as_ptr(),
                    );
                }
            }
            TlasBinding::DescriptorSet { set, .. } => unsafe {
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &[*set],
                    &[],
                );
            },
        }
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            match self {
                TlasBinding::DescriptorBuffer {
                    layout,
                    buffer,
                    memory,
                    ..
                } => {
                    ctx.device.destroy_buffer(buffer, None);
                    ctx.device.free_memory(memory, None);
                    ctx.device.destroy_descriptor_set_layout(layout, None);
                }
                TlasBinding::DescriptorSet { layout, pool, .. } => {
                    ctx.device.destroy_descriptor_pool(pool, None);
                    ctx.device.destroy_descriptor_set_layout(layout, None);
                }
            }
        }
    }
}
