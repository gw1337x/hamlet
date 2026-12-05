use anyhow::{Context, Result};
use ash::vk;
use hamlet_vk::VkContext;
use std::ffi::CStr;

use crate::ray_query::TlasBinding;

/// Compiled Wave64 Vulkan compute pipeline ready for dispatch.
pub struct Wave64Pipeline {
    pub shader_module: vk::ShaderModule,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

impl Wave64Pipeline {
    pub fn new(
        ctx: &VkContext,
        spirv: &[u32],
        push_constant_size: u32,
        tlas_binding: Option<&TlasBinding>,
        name: &str,
    ) -> Result<Self> {
        let mod_info = vk::ShaderModuleCreateInfo::default().code(spirv);
        let shader_module = unsafe { ctx.device.create_shader_module(&mod_info, None) }
            .with_context(|| format!("vkCreateShaderModule({name}) failed"))?;
        ctx.set_object_name(shader_module, &format!("{name}_sm"));

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_size)];

        let mut set_layouts = Vec::new();
        let mut flags = vk::PipelineCreateFlags::empty();
        if let Some(tb) = tlas_binding {
            set_layouts.push(tb.layout());
            flags |= tb.pipeline_flags();
        }

        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let layout = match unsafe { ctx.device.create_pipeline_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { ctx.device.destroy_shader_module(shader_module, None) };
                return Err(e).context("vkCreatePipelineLayout failed");
            }
        };

        let entry = CStr::from_bytes_with_nul(b"main\0").unwrap();
        let mut subgroup_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let stage = VkContext::compute_stage_wave64(shader_module, entry, &mut subgroup_info);

        let pipe_info = [vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(layout)];
        let pipeline = match unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipe_info, None)
        } {
            Ok(mut v) => v.remove(0),
            Err((_, e)) => {
                unsafe {
                    ctx.device.destroy_pipeline_layout(layout, None);
                    ctx.device.destroy_shader_module(shader_module, None);
                }
                return Err(e).with_context(|| format!("vkCreateComputePipelines({name}) failed"));
            }
        };
        ctx.set_object_name(pipeline, name);

        Ok(Self {
            shader_module,
            layout,
            pipeline,
        })
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipeline, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_shader_module(self.shader_module, None);
        }
    }
}
