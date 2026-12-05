//! GPU-owned block-compressed (BC) sampled textures (m6 p3m4).
//!
//! The title's compute passes encode raw BC blocks into `R32G32[B32A32]_UINT` UAV textures (one
//! texel = one 4x4 block) and `CopyTextureRegion` them into the real `BCn` texture it samples.
//! The destination's texels never exist in title memory, so the frontend promotes such a
//! resource to a [`BcImage`]: a multi-mip `VkImage` filled by `vkCmdCopyImageToBuffer` ->
//! `vkCmdCopyBufferToImage` through the frame's transfer scratch buffer (raw blocks, no
//! encoder, no size-compatible `vkCmdCopyImage` quirks on mip tails) and bound at every
//! bindless slot the resource's SRVs use.

use crate::VkContext;
use crate::frame::BcImageDesc;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::HashMap;

/// Width and height of mip `mip` of a `width x height` image (at least 1).
pub fn mip_dims(width: u32, height: u32, mip: u32) -> (u32, u32) {
    ((width >> mip.min(31)).max(1), (height >> mip.min(31)).max(1))
}

/// Blocks across and down mip `mip` (BC blocks are 4x4 texels; partial blocks count).
pub fn mip_blocks(width: u32, height: u32, mip: u32) -> (u32, u32) {
    let (w, h) = mip_dims(width, height, mip);
    (w.div_ceil(4), h.div_ceil(4))
}

/// Mip levels of a full chain for `width x height`.
pub fn full_chain(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

const MAX_BC_LAYERS: u32 = 2048;

/// One GPU-owned BC image.
pub struct BcImage {
    pub desc: BcImageDesc,
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    /// Backing `VkDeviceMemory` allocation size in bytes (`reqs.size`).
    pub alloc_bytes: u64,
    /// 2D view of layer 0, every mip.
    pub view: vk::ImageView,
    /// 2D-array view of every layer and mip.
    pub view_array: vk::ImageView,
    /// Cube-array view when `width == height && layers >= 6 && layers % 6 == 0`.
    pub view_cube: vk::ImageView,
    pub format: vk::Format,
    /// Bytes of one 4x4 block.
    pub block_bytes: u32,
    /// Whether the first-use layout transition was recorded.
    initialised: bool,
}

impl BcImage {
    /// Every mip and layer.
    pub fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: self.desc.mips,
            base_array_layer: 0,
            layer_count: self.desc.layers,
        }
    }

    /// Mip `mip` of layer `layer`.
    pub fn sub_range(&self, mip: u32, layer: u32) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange { base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: 1, ..self.range() }
    }

    /// Layout the bindless descriptors of the image name.
    pub fn resting_layout() -> vk::ImageLayout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

/// Owner of every GPU-owned BC image. Must be dropped before the [`VkContext`].
pub struct BcImagePool {
    device: ash::Device,
    images: HashMap<u64, BcImage>,
    /// Keys created since the last [`Self::init_fresh`] (still `UNDEFINED`).
    fresh: Vec<u64>,
    pub created: u64,
    pub destroyed: u64,
    /// Zero-filled source of every new image's initial texels (texels no copy writes would
    /// otherwise show leftover VRAM): `(buffer, memory, bytes)`, refilled when replaced.
    zero: (vk::Buffer, vk::DeviceMemory, u64),
    /// Backing `VkDeviceMemory` allocation size of `self.zero` (`reqs.size`).
    zero_alloc_bytes: u64,
    zero_dirty: bool,
    /// Monotonic frame epoch incremented by [`Self::tick_epoch`].
    epoch: u64,
    /// Replaced zero buffers `(buffer, memory, alloc_bytes, retired_at_epoch)` drained once
    /// `FRAMES_IN_FLIGHT + 1` frames have elapsed in [`Self::tick_epoch`].
    old_zero: Vec<(vk::Buffer, vk::DeviceMemory, u64, u64)>,
}

impl BcImagePool {
    pub fn new(vk: &VkContext) -> Self {
        Self {
            device: vk.device.clone(),
            images: HashMap::new(),
            fresh: Vec::new(),
            created: 0,
            destroyed: 0,
            zero: (vk::Buffer::null(), vk::DeviceMemory::null(), 0),
            zero_alloc_bytes: 0,
            zero_dirty: false,
            epoch: 0,
            old_zero: Vec::new(),
        }
    }

    /// Total `DEVICE_LOCAL` VRAM currently committed by [`BcImagePool`] (all live BC images,
    /// the current zero-fill source buffer, and any replaced zero-fill buffers awaiting retirement).
    pub fn vram_bytes(&self) -> u64 {
        let images: u64 = self.images.values().map(|i| i.alloc_bytes).sum();
        let old_zero: u64 = self.old_zero.iter().map(|&(_, _, bytes, _)| bytes).sum();
        images
            .saturating_add(self.zero_alloc_bytes)
            .saturating_add(old_zero)
    }

    /// Advance the frame epoch by one and destroy any replaced zero-fill staging buffers whose
    /// `FRAMES_IN_FLIGHT + 1` frame retirement window has elapsed.
    pub fn tick_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
        if self.old_zero.is_empty() {
            return;
        }
        let done = self.epoch.saturating_sub(crate::swapchain::FRAMES_IN_FLIGHT as u64 + 1);
        let d = self.device.clone();
        self.old_zero.retain(|&(b, m, _, retired_at)| {
            if retired_at > done {
                return true;
            }
            unsafe {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            false
        });
    }

    pub fn get(&self, key: u64) -> Option<&BcImage> {
        self.images.get(&key)
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// Create the image of `desc` if it does not exist. `true` = created now.
    pub fn ensure(&mut self, vk: &VkContext, desc: &BcImageDesc) -> Result<bool> {
        if let Some(i) = self.images.get(&desc.key) {
            if i.desc == *desc {
                return Ok(false);
            }
            bail!("BC image 0x{:x} exists with another shape ({:?} vs {:?})", desc.key, i.desc, desc);
        }
        let fmt = crate::textures::dxgi_texel_format(desc.dxgi_format).filter(|f| f.is_compressed()).with_context(|| format!("DXGI {} is not a BC format", desc.dxgi_format))?;
        if desc.width == 0 || desc.height == 0 || desc.mips == 0 || desc.mips > full_chain(desc.width, desc.height) || desc.layers == 0 || desc.layers > MAX_BC_LAYERS {
            bail!("BC image 0x{:x} has an invalid shape {}x{} m{} x{}", desc.key, desc.width, desc.height, desc.mips, desc.layers);
        }
        let feature = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, fmt.vk) };
        if !props.optimal_tiling_features.contains(feature) {
            bail!("{:?} lacks {feature:?} with optimal tiling", fmt.vk);
        }
        let (bw0, bh0) = mip_blocks(desc.width, desc.height, 0);
        self.ensure_zero(vk, bw0 as u64 * bh0 as u64 * fmt.block_bytes as u64 * desc.layers as u64)?;
        let d = &self.device;
        let cube_compat = desc.width == desc.height && desc.layers >= 6 && desc.layers % 6 == 0;
        let info = vk::ImageCreateInfo::default()
            .flags(if cube_compat { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() })
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt.vk)
            .extent(vk::Extent3D { width: desc.width, height: desc.height, depth: 1 })
            .mip_levels(desc.mips)
            .array_layers(desc.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { d.create_image(&info, None) }.context("vkCreateImage (BC image)")?;
        let mut memory = vk::DeviceMemory::null();
        let mut alloc_bytes = 0u64;
        let built = (|| -> Result<(vk::ImageView, vk::ImageView, vk::ImageView)> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            alloc_bytes = reqs.size;
            let ty = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty);
            memory = unsafe { d.allocate_memory(&alloc, None) }.context("vkAllocateMemory (BC image)")?;
            unsafe { d.bind_image_memory(image, memory, 0) }.context("vkBindImageMemory (BC image)")?;
            let all = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: desc.mips,
                base_array_layer: 0,
                layer_count: desc.layers,
            };
            let vi = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt.vk)
                .subresource_range(vk::ImageSubresourceRange { layer_count: 1, ..all });
            let v2d = unsafe { d.create_image_view(&vi, None) }.context("vkCreateImageView (BC image)")?;
            let va = vi.view_type(vk::ImageViewType::TYPE_2D_ARRAY).subresource_range(all);
            let v2da = match unsafe { d.create_image_view(&va, None) } {
                Ok(v) => v,
                Err(e) => {
                    unsafe { d.destroy_image_view(v2d, None) };
                    return Err(e).context("vkCreateImageView (BC image, 2D array)");
                }
            };
            let vcube = if cube_compat {
                let vc = vi.view_type(vk::ImageViewType::CUBE_ARRAY).subresource_range(all);
                match unsafe { d.create_image_view(&vc, None) } {
                    Ok(v) => v,
                    Err(e) => {
                        unsafe {
                            d.destroy_image_view(v2da, None);
                            d.destroy_image_view(v2d, None);
                        }
                        return Err(e).context("vkCreateImageView (BC image, cube array)");
                    }
                }
            } else {
                vk::ImageView::null()
            };
            Ok((v2d, v2da, vcube))
        })();
        let (view, view_array, view_cube) = match built {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    d.destroy_image(image, None);
                    if memory != vk::DeviceMemory::null() {
                        d.free_memory(memory, None);
                    }
                }
                return Err(e);
            }
        };
        vk.set_object_name(image, &format!("hamlet.bc[0x{:x} {}x{} m{} x{} dxgi {}]", desc.key, desc.width, desc.height, desc.mips, desc.layers, desc.dxgi_format));
        self.images.insert(
            desc.key,
            BcImage { desc: *desc, image, memory, alloc_bytes, view, view_array, view_cube, format: fmt.vk, block_bytes: fmt.block_bytes, initialised: false },
        );
        self.fresh.push(desc.key);
        self.created += 1;
        Ok(true)
    }

    /// Make the zero buffer at least `need` bytes (a replaced one is retired epoch-safely via [`Self::tick_epoch`]).
    fn ensure_zero(&mut self, vk: &VkContext, need: u64) -> Result<()> {
        let (buf, mem, cap) = self.zero;
        if buf != vk::Buffer::null() && cap >= need {
            return Ok(());
        }
        let size = need.max(cap.saturating_mul(2)).max(1 << 20).next_multiple_of(4096);
        let d = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let nb = unsafe { d.create_buffer(&info, None) }.context("vkCreateBuffer (BC zero source)")?;
        let reqs = unsafe { d.get_buffer_memory_requirements(nb) };
        let made = (|| -> Result<vk::DeviceMemory> {
            let ty = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty);
            let m = unsafe { d.allocate_memory(&alloc, None) }.context("vkAllocateMemory (BC zero source)")?;
            if let Err(e) = unsafe { d.bind_buffer_memory(nb, m, 0) } {
                unsafe { d.free_memory(m, None) };
                return Err(e).context("vkBindBufferMemory (BC zero source)");
            }
            Ok(m)
        })();
        let nm = match made {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(nb, None) };
                return Err(e);
            }
        };
        if buf != vk::Buffer::null() {
            self.old_zero.push((buf, mem, self.zero_alloc_bytes, self.epoch.saturating_add(1)));
        }
        self.zero = (nb, nm, size);
        self.zero_alloc_bytes = reqs.size;
        self.zero_dirty = true;
        Ok(())
    }

    /// First-use initialisation of every image created since the last call: every mip and layer
    /// is filled with zero blocks (texels no copy writes read as zero, as an unwritten CPU
    /// texture did) and moved from `UNDEFINED` to the resting layout.
    pub fn init_fresh(&mut self, cmd: vk::CommandBuffer) {
        let keys = std::mem::take(&mut self.fresh);
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let d = self.device.clone();
        let (zbuf, _, zcap) = self.zero;
        let keys: Vec<u64> = keys.into_iter().filter(|k| self.images.get(k).is_some_and(|i| !i.initialised)).collect();
        if keys.is_empty() || zbuf == vk::Buffer::null() {
            return;
        }
        if self.zero_dirty {
            self.zero_dirty = false;
            let before = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(zbuf)
                .offset(0)
                .size(zcap)];
            let after = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(zbuf)
                .offset(0)
                .size(zcap)];
            unsafe {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&before));
                d.cmd_fill_buffer(cmd, zbuf, 0, zcap, 0);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&after));
            }
        }
        let image_barrier = |i: &BcImage, from: vk::ImageLayout, to: vk::ImageLayout| {
            [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(rw)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(rw)
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(i.image)
                .subresource_range(i.range())]
        };
        for k in keys {
            let Some(i) = self.images.get_mut(&k) else { continue };
            i.initialised = true;
            let regions: Vec<vk::BufferImageCopy> = (0..i.desc.mips)
                .map(|m| {
                    let (mw, mh) = mip_dims(i.desc.width, i.desc.height, m);
                    vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: m,
                            base_array_layer: 0,
                            layer_count: i.desc.layers,
                        },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D { width: mw, height: mh, depth: 1 },
                    }
                })
                .collect();
            let to_dst = image_barrier(i, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let to_rest = image_barrier(i, vk::ImageLayout::TRANSFER_DST_OPTIMAL, BcImage::resting_layout());
            unsafe {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
                d.cmd_copy_buffer_to_image(cmd, zbuf, i.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_rest));
            }
        }
    }

    /// Transition mip `mip` of layer `layer` of image `key` between the resting layout and
    /// `TRANSFER_DST_OPTIMAL` / `TRANSFER_SRC_OPTIMAL` (`to_rest` = back to rest).
    pub fn transition_sub(&self, cmd: vk::CommandBuffer, key: u64, mip: u32, layer: u32, to: vk::ImageLayout, to_rest: bool) {
        let Some(i) = self.images.get(&key) else { return };
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let (old, new) = if to_rest { (to, BcImage::resting_layout()) } else { (BcImage::resting_layout(), to) };
        let b = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(rw)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(rw)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(i.image)
            .subresource_range(i.sub_range(mip, layer))];
        unsafe { self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
    }

    /// Destroy image `key` (the GPU must be done with it).
    pub fn destroy(&mut self, key: u64) -> bool {
        let Some(i) = self.images.remove(&key) else { return false };
        self.fresh.retain(|k| *k != key);
        unsafe { destroy_image(&self.device, &i) };
        self.destroyed += 1;
        true
    }
}

/// # Safety
/// The GPU must be done with `i`.
unsafe fn destroy_image(d: &ash::Device, i: &BcImage) {
    unsafe {
        d.destroy_image_view(i.view, None);
        d.destroy_image_view(i.view_array, None);
        if i.view_cube != vk::ImageView::null() {
            d.destroy_image_view(i.view_cube, None);
        }
        d.destroy_image(i.image, None);
        d.free_memory(i.memory, None);
    }
}

impl Drop for BcImagePool {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, i) in self.images.drain() {
                destroy_image(&self.device, &i);
            }
            for (b, m) in self
                .old_zero
                .drain(..)
                .map(|(b, m, _, _)| (b, m))
                .chain(std::iter::once((self.zero.0, self.zero.1)))
            {
                if b != vk::Buffer::null() {
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(m, None);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_geometry() {
        assert_eq!(mip_dims(256, 256, 0), (256, 256));
        assert_eq!(mip_dims(256, 256, 8), (1, 1));
        assert_eq!(mip_dims(256, 64, 7), (2, 1));
        assert_eq!(mip_blocks(256, 256, 0), (64, 64));
        // The mip tail: 4x4, 2x2 and 1x1 texels are each one block.
        assert_eq!(mip_blocks(256, 256, 6), (1, 1));
        assert_eq!(mip_blocks(256, 256, 7), (1, 1));
        assert_eq!(mip_blocks(256, 256, 8), (1, 1));
        assert_eq!(mip_blocks(2048, 2048, 2), (128, 128));
        assert_eq!(full_chain(256, 256), 9);
        assert_eq!(full_chain(2048, 2048), 12);
        assert_eq!(full_chain(1, 1), 1);
    }
}
