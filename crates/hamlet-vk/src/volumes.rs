//! Presenter-owned 3D images backing the title's volume textures that GPU work writes through
//! a UAV (m6 p3g): clustered-light bitmask volumes (`R32_UINT`, e.g. 80x45x64), froxel fog
//! volumes, probe grids.
//!
//! Before this module no 3D texture had an image: every 3D SRV read the white 1x1x1 default
//! and every 3D UAV store went to the default storage image. The lighting pixel shaders read
//! their per-cluster light mask with a 3D image load, so each pixel saw the bits of `1.0f`
//! (`0x3F800000`, seven "lights" per mask word) and ran its light loop on garbage: single
//! lighting draws took 180 to 1,030 ms (run `r2`) and the device was lost.
//!
//! A volume has one `TYPE_3D` view, used both as the storage image (binding 8 + `D3`) and as
//! the sampled image (binding `D3`). It rests in `GENERAL` for its whole life, like the
//! storage-capable 2D targets, so compute stores and later loads need no layout transition;
//! the presenter's memory barriers between dispatches and passes order the accesses. A new
//! volume is cleared to zero in the frame that first records work.

use crate::VkContext;
use crate::targets::{
    atomic64_storage_format, clear_color_value, mutable_atomic64_supported, supported_mutable_view_formats, vk_target_format,
};
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Active [`VolumePool`] instances; avoids growing [`RELEASED_VOLUME_KEYS`] during headless
/// tests that never construct a presenter.
static ACTIVE_VOLUME_POOLS: AtomicUsize = AtomicUsize::new(0);
/// Keys (`ID3D12Resource*`) of released volume resources awaiting epoch-safe retirement.
static RELEASED_VOLUME_KEYS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Queue a released volume `ID3D12Resource` key for deferred epoch-safe retirement in
/// [`VolumePool`]. No-op when no `VolumePool` is live.
pub fn queue_released_volume(key: u64) {
    if key != 0 && ACTIVE_VOLUME_POOLS.load(Ordering::Relaxed) > 0 {
        if let Ok(mut q) = RELEASED_VOLUME_KEYS.lock() {
            q.push(key);
        }
    }
}

/// Drain keys of volume `ID3D12Resource`s released since the last call.
pub fn take_released_volumes() -> Vec<u64> {
    RELEASED_VOLUME_KEYS
        .lock()
        .map(|mut q| std::mem::take(&mut *q))
        .unwrap_or_default()
}

/// Bindless descriptor slots owned by a retired [`VolumeImage`] so the presenter can point them
/// back at default views before the underlying `VkImage`/`VkImageView` are destroyed.
#[derive(Debug, Default)]
pub struct RetiredVolumeSlots {
    pub srv_index: u32,
    pub storage_index: u32,
    pub is_1d: bool,
    pub alias_slots: Vec<u32>,
}

/// One volume texture (`key` = the resource pointer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumeDesc {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub dxgi_format: u32,
    /// Frontend sampled-image index (0 = not sampled).
    pub srv_index: u32,
    /// Storage-image slot (0 = not written through a UAV).
    pub storage_index: u32,
}

pub struct VolumeImage {
    pub desc: VolumeDesc,
    pub image: vk::Image,
    pub view: vk::ImageView,
    /// 1D images only (m6 p3j): the `TYPE_1D_ARRAY` view for the 1D-array bindings.
    pub view_array: vk::ImageView,
    /// `R64_UINT` storage view for 64-bit `image_atomic_*` on 64bpp 3D/1D volumes, or null.
    pub atomic64_view: vk::ImageView,
    pub format: vk::Format,
    /// Allowed view formats from `VkImageFormatListCreateInfo` (`[format]` when non-mutable).
    pub view_formats: Vec<vk::Format>,
    /// Format-reinterpreted `SAMPLED`-only alias views `(3D/1D, 1D-array)` keyed by DXGI format.
    pub alias_views: HashMap<u32, (vk::ImageView, vk::ImageView)>,
    /// Bindless sampled slots currently bound to alias views of this volume.
    pub alias_slots: Vec<u32>,
    memory: vk::DeviceMemory,
    /// Backing `VkDeviceMemory` allocation size in bytes (`reqs.size`).
    pub alloc_bytes: u64,
}

/// Largest edge of a volume image (D3D12's 3D limit is 2048).
pub const MAX_VOLUME_EDGE: u32 = 2048;
/// Largest 1D image (D3D12's 1D limit).
pub const MAX_1D_EDGE: u32 = 16384;

impl VolumeDesc {
    /// A D3D12 `TEXTURE1D` written through a UAV (m6 p3j): `dxgi_format` carries
    /// [`crate::textures::DXGI_1D_FLAG`]; the image is a Vulkan 1D image bound at the 1D and
    /// 1D-array sampled / storage bindings.
    pub fn is_1d(&self) -> bool {
        self.dxgi_format & crate::textures::DXGI_1D_FLAG != 0
    }
}

fn full_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

fn destroy_volume_image(device: &ash::Device, v: VolumeImage) {
    unsafe {
        for &(av, ava) in v.alias_views.values() {
            if av != vk::ImageView::null() {
                device.destroy_image_view(av, None);
            }
            if ava != vk::ImageView::null() {
                device.destroy_image_view(ava, None);
            }
        }
        device.destroy_image_view(v.view, None);
        if v.view_array != vk::ImageView::null() {
            device.destroy_image_view(v.view_array, None);
        }
        if v.atomic64_view != vk::ImageView::null() {
            device.destroy_image_view(v.atomic64_view, None);
        }
        device.destroy_image(v.image, None);
        device.free_memory(v.memory, None);
    }
}

/// Owner of every volume image. Must be dropped before the [`VkContext`].
pub struct VolumePool {
    device: ash::Device,
    images: HashMap<u64, VolumeImage>,
    /// Keys created since the last [`VolumePool::init_fresh`]: still `UNDEFINED`.
    fresh: Vec<u64>,
    /// Images replaced by a re-registration, paired with the upcoming frame number
    /// (`self.records + 1`) at replacement time; freed once `FRAMES_IN_FLIGHT + 1` subsequent
    /// frames have elapsed in `record_uploads`.
    retired: Vec<(VolumeImage, u64)>,
    /// m6 p3j: texel data waiting for the next frame (`key`, staging buffer, memory).
    pending_data: Vec<(u64, vk::Buffer, vk::DeviceMemory)>,
    /// Staging buffers already recorded, with the record count they were recorded in.
    staged: Vec<(vk::Buffer, vk::DeviceMemory, u64)>,
    records: u64,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// Bindless alias slots whose owning volume was replaced (need resetting to default).
    replaced_alias_slots: Vec<u32>,
}

unsafe impl Send for VolumePool {}

impl VolumePool {
    pub fn new(vk: &VkContext) -> Self {
        ACTIVE_VOLUME_POOLS.fetch_add(1, Ordering::Relaxed);
        Self {
            device: vk.device.clone(),
            images: HashMap::new(),
            fresh: Vec::new(),
            retired: Vec::new(),
            pending_data: Vec::new(),
            staged: Vec::new(),
            records: 0,
            memory_properties: vk.memory_properties,
            replaced_alias_slots: Vec::new(),
        }
    }

    /// Total `DEVICE_LOCAL` VRAM currently committed by [`VolumePool`] (live + retired volumes).
    pub fn vram_bytes(&self) -> u64 {
        let live: u64 = self.images.values().map(|v| v.alloc_bytes).sum();
        let retired: u64 = self.retired.iter().map(|(v, _)| v.alloc_bytes).sum();
        live.saturating_add(retired)
    }

    /// Retire live volume `key` (if present) for epoch-safe destruction once `FRAMES_IN_FLIGHT + 1`
    /// frames have elapsed in [`Self::record_uploads`]. Returns its bindless slots so the
    /// presenter can reset them to defaults.
    pub fn retire_key(&mut self, key: u64) -> Option<RetiredVolumeSlots> {
        let old = self.images.remove(&key)?;
        self.fresh.retain(|k| *k != key);
        let d = &self.device;
        self.pending_data.retain(|&(k, b, m)| {
            if k != key {
                return true;
            }
            unsafe {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            false
        });
        let slots = RetiredVolumeSlots {
            srv_index: old.desc.srv_index,
            storage_index: old.desc.storage_index,
            is_1d: old.desc.is_1d(),
            alias_slots: old.alias_slots.clone(),
        };
        self.retired.push((old, self.records + 1));
        Some(slots)
    }

    /// Drain bindless sampled slots that belonged to replaced volume images.
    pub fn take_replaced_alias_slots(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.replaced_alias_slots)
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    pub fn get(&self, key: u64) -> Option<&VolumeImage> {
        self.images.get(&key)
    }

    /// Keys of every live volume (m6 p3i: volume dumps).
    pub fn keys(&self) -> Vec<u64> {
        self.images.keys().copied().collect()
    }

    /// Create the image of `desc` unless one of the same shape exists. `Some(view)` when a new
    /// image was created (its view then needs writing into the bindless set).
    pub fn ensure(&mut self, vk: &VkContext, desc: &VolumeDesc) -> Result<Option<vk::ImageView>> {
        if let Some(v) = self.images.get_mut(&desc.key) {
            let same = (v.desc.width, v.desc.height, v.desc.depth, v.desc.dxgi_format) == (desc.width, desc.height, desc.depth, desc.dxgi_format);
            if same {
                // Later registrations may add the index the first one did not have.
                let changed = (v.desc.srv_index, v.desc.storage_index) != (desc.srv_index.max(v.desc.srv_index), desc.storage_index.max(v.desc.storage_index));
                v.desc.srv_index = v.desc.srv_index.max(desc.srv_index);
                v.desc.storage_index = v.desc.storage_index.max(desc.storage_index);
                return Ok(changed.then_some(v.view));
            }
            // The key (a resource pointer) now names another resource: the old image may still
            // be referenced by commands in flight, so retire it by upcoming frame counter and
            // free once `FRAMES_IN_FLIGHT + 1` subsequent frames have elapsed.
            let old = self.images.remove(&desc.key).expect("present above");
            self.replaced_alias_slots.extend_from_slice(&old.alias_slots);
            self.fresh.retain(|k| *k != desc.key);
            // Only destroy early after `FRAMES_IN_FLIGHT + 1` frames if the replacement will
            // overwrite every bindless slot (`srv_index` and `storage_index`) that `old` occupied;
            // otherwise keep `old` alive until `Drop` so no descriptor ever references a freed view.
            let same_slots = (old.desc.srv_index == 0 || old.desc.srv_index == desc.srv_index)
                && (old.desc.storage_index == 0 || old.desc.storage_index == desc.storage_index);
            let retire_at = if same_slots { self.records + 1 } else { u64::MAX };
            self.retired.push((old, retire_at));
        }
        let one_d = desc.is_1d();
        let dims = [desc.width, desc.height, desc.depth];
        let max_edge = if one_d { MAX_1D_EDGE } else { MAX_VOLUME_EDGE };
        if dims.iter().any(|&d| d == 0 || d > max_edge) || (one_d && (desc.height, desc.depth) != (1, 1)) {
            bail!("volume 0x{:x} has unusable extent {}x{}x{}", desc.key, desc.width, desc.height, desc.depth);
        }
        let dxgi = desc.dxgi_format & !crate::textures::DXGI_1D_FLAG;
        let format = vk_target_format(dxgi, false).with_context(|| format!("unsupported volume DXGI format {dxgi}"))?;
        let image_type = if one_d { vk::ImageType::TYPE_1D } else { vk::ImageType::TYPE_3D };
        let rw_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let ro_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let check_usage = |u: vk::ImageUsageFlags| unsafe {
            vk.instance.get_physical_device_image_format_properties(vk.physical_device, format, image_type, vk::ImageTiling::OPTIMAL, u, vk::ImageCreateFlags::empty()).is_ok()
        };
        let usage = if check_usage(rw_usage) {
            rw_usage
        } else if desc.storage_index == 0 && check_usage(ro_usage) {
            ro_usage
        } else {
            bail!("format {format:?} (DXGI {dxgi}) cannot be a {image_type:?} storage + sampled image here");
        };
        let atomic64_twin = if vk.caps.has_image_int64_atomics {
            atomic64_storage_format(format).filter(|&twin| {
                mutable_atomic64_supported(vk, image_type, format, twin, usage)
            })
        } else {
            None
        };
        let d = &self.device;
        let extra_twins: Vec<vk::Format> = atomic64_twin.into_iter().collect();
        let view_formats = supported_mutable_view_formats(vk, image_type, format, usage, &extra_twins);
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut info = vk::ImageCreateInfo::default()
            .image_type(image_type)
            .format(format)
            .extent(vk::Extent3D { width: desc.width, height: desc.height, depth: desc.depth })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if view_formats.len() > 1 {
            info = info
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
                .push_next(&mut format_list);
        }
        let image = unsafe { d.create_image(&info, None) }.context("vkCreateImage (volume)")?;
        let mut memory = vk::DeviceMemory::null();
        let mut alloc_bytes = 0u64;
        let mut view_array = vk::ImageView::null();
        let mut atomic64_view = vk::ImageView::null();
        let res = (|| -> Result<vk::ImageView> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            alloc_bytes = reqs.size;
            let ty = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            memory = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty), None) }
                .context("vkAllocateMemory (volume)")?;
            unsafe { d.bind_image_memory(image, memory, 0) }.context("vkBindImageMemory (volume)")?;
            let view_type = if one_d { vk::ImageViewType::TYPE_1D } else { vk::ImageViewType::TYPE_3D };
            let view_info = vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(format).subresource_range(full_range());
            let view = unsafe { d.create_image_view(&view_info, None) }.context("vkCreateImageView (volume)")?;
            if one_d {
                match unsafe { d.create_image_view(&view_info.view_type(vk::ImageViewType::TYPE_1D_ARRAY), None) } {
                    Ok(a) => view_array = a,
                    Err(e) => {
                        unsafe { d.destroy_image_view(view, None) };
                        return Err(e).context("vkCreateImageView (1D array)");
                    }
                }
            }
            if let Some(a64_fmt) = atomic64_twin {
                let mut a64_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
                let a64_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(view_type)
                    .format(a64_fmt)
                    .subresource_range(full_range())
                    .push_next(&mut a64_usage);
                match unsafe { d.create_image_view(&a64_info, None) } {
                    Ok(v) => atomic64_view = v,
                    Err(e) => {
                        unsafe {
                            if view_array != vk::ImageView::null() {
                                d.destroy_image_view(view_array, None);
                            }
                            d.destroy_image_view(view, None);
                        }
                        return Err(e).context("vkCreateImageView (volume, R64_UINT storage)");
                    }
                }
            }
            Ok(view)
        })();
        let view = match res {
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
        vk.set_object_name(image, &format!("hamlet.volume.0x{:x}.{}x{}x{}", desc.key, desc.width, desc.height, desc.depth));
        self.images.insert(
            desc.key,
            VolumeImage {
                desc: *desc,
                image,
                view,
                view_array,
                atomic64_view,
                format,
                view_formats,
                alias_views: HashMap::new(),
                alias_slots: Vec::new(),
                memory,
                alloc_bytes,
            },
        );
        self.fresh.push(desc.key);
        Ok(Some(view))
    }

    /// Create (or reuse) a `SAMPLED`-only format-reinterpreted alias view of volume `key` in
    /// `dxgi_format`, returning `(view, view_array, is_1d)`. Uses
    /// `VkImageViewUsageCreateInfo { usage: SAMPLED }` so packed formats like
    /// `E5B9G9R9_UFLOAT_PACK32` validate cleanly on `STORAGE | SAMPLED` volume images.
    pub fn ensure_alias_view(
        &mut self,
        key: u64,
        dxgi_format: u32,
        srv_index: u32,
    ) -> Result<(vk::ImageView, vk::ImageView, bool)> {
        let v = self.images.get_mut(&key).with_context(|| format!("no volume image for alias key 0x{key:x}"))?;
        let one_d = v.desc.is_1d();
        let dxgi = dxgi_format & !crate::textures::DXGI_1D_FLAG;
        let alias_fmt = vk_target_format(dxgi, false)
            .with_context(|| format!("unsupported alias DXGI format {dxgi} for volume 0x{key:x}"))?;
        if alias_fmt == v.format {
            if srv_index != 0 && !v.alias_slots.contains(&srv_index) {
                v.alias_slots.push(srv_index);
            }
            return Ok((v.view, v.view_array, one_d));
        }
        if !v.view_formats.contains(&alias_fmt) {
            bail!(
                "alias format {alias_fmt:?} (DXGI {dxgi}) is not in volume 0x{key:x} format list {:?}",
                v.view_formats
            );
        }
        if let Some(&(view, view_array)) = v.alias_views.get(&dxgi) {
            if srv_index != 0 && !v.alias_slots.contains(&srv_index) {
                v.alias_slots.push(srv_index);
            }
            return Ok((view, view_array, one_d));
        }
        let view_type = if one_d { vk::ImageViewType::TYPE_1D } else { vk::ImageViewType::TYPE_3D };
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info = vk::ImageViewCreateInfo::default()
            .image(v.image)
            .view_type(view_type)
            .format(alias_fmt)
            .subresource_range(full_range())
            .push_next(&mut usage_ci);
        let view = unsafe { self.device.create_image_view(&info, None) }
            .with_context(|| format!("vkCreateImageView (volume 0x{key:x} alias {alias_fmt:?})"))?;
        let view_array = if one_d {
            match unsafe { self.device.create_image_view(&info.view_type(vk::ImageViewType::TYPE_1D_ARRAY), None) } {
                Ok(a) => a,
                Err(e) => {
                    unsafe { self.device.destroy_image_view(view, None) };
                    return Err(e).with_context(|| format!("vkCreateImageView (1D-array volume 0x{key:x} alias {alias_fmt:?})"));
                }
            }
        } else {
            vk::ImageView::null()
        };
        v.alias_views.insert(dxgi, (view, view_array));
        if srv_index != 0 && !v.alias_slots.contains(&srv_index) {
            v.alias_slots.push(srv_index);
        }
        Ok((view, view_array, one_d))
    }

    /// Record the first-use initialisation of every image created since the last call: cleared
    /// to zero and left in `GENERAL` (its only layout from then on).
    pub fn init_fresh(&mut self, cmd: vk::CommandBuffer) {
        let keys = std::mem::take(&mut self.fresh);
        for k in keys {
            let Some(v) = self.images.get(&k) else { continue };
            let barrier = |old, new, src_access, dst_access| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(dst_access)
                    .old_layout(old)
                    .new_layout(new)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(v.image)
                    .subresource_range(full_range())
            };
            let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            unsafe {
                let b = [barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags2::NONE, rw)];
                self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                let zero = clear_color_value(v.format, [0; 4]);
                self.device.cmd_clear_color_image(cmd, v.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &zero, &[full_range()]);
                let b = [barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL, rw, rw)];
                self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            }
        }
    }

    /// Queue `data` (tightly packed `width * height * depth` texels) for the image of `key`
    /// (m6 p3j: sampled 3D textures whose texels come from title memory, e.g. 17^3 colour
    /// grading LUTs). Copied by the next [`Self::record_uploads`].
    pub fn set_data(&mut self, key: u64, data: &[u8]) -> Result<()> {
        let Some(v) = self.images.get(&key) else { bail!("no volume image 0x{key:x}") };
        let dxgi = v.desc.dxgi_format & !crate::textures::DXGI_1D_FLAG;
        let texel = crate::textures::dxgi_texel_format(dxgi).with_context(|| format!("DXGI {dxgi}"))?;
        if texel.block != 1 {
            bail!("block-compressed volume data (DXGI {dxgi})");
        }
        let need = v.desc.width as u64 * v.desc.height as u64 * v.desc.depth as u64 * texel.block_bytes as u64;
        if (data.len() as u64) < need {
            bail!("volume data is {} bytes, needs {need}", data.len());
        }
        let d = &self.device;
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(need).usage(vk::BufferUsageFlags::TRANSFER_SRC).sharing_mode(vk::SharingMode::EXCLUSIVE), None) }
            .context("vkCreateBuffer (volume staging)")?;
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mp = &self.memory_properties;
        let Some(ty) = (0..mp.memory_type_count as usize).find(|&i| reqs.memory_type_bits & (1 << i) != 0 && mp.memory_types[i].property_flags.contains(want)) else {
            unsafe { d.destroy_buffer(buffer, None) };
            bail!("no host-visible memory type for volume staging");
        };
        let memory = match unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty as u32), None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory (volume staging)");
            }
        };
        let r = unsafe {
            d.bind_buffer_memory(buffer, memory, 0).and_then(|_| d.map_memory(memory, 0, need, vk::MemoryMapFlags::empty())).map(|p| {
                std::ptr::copy_nonoverlapping(data.as_ptr(), p as *mut u8, need as usize);
                d.unmap_memory(memory);
            })
        };
        if let Err(e) = r {
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(e).context("volume staging write");
        }
        // A newer upload of the same key replaces one still waiting.
        if let Some(i) = self.pending_data.iter().position(|p| p.0 == key) {
            let (_, b, m) = self.pending_data.remove(i);
            unsafe {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
        }
        self.pending_data.push((key, buffer, memory));
        Ok(())
    }

    /// Record the copies queued by [`Self::set_data`] (after [`Self::init_fresh`]; the images
    /// stay in `GENERAL`) and free staging buffers and retired volumes whose frames have finished.
    pub fn record_uploads(&mut self, cmd: vk::CommandBuffer) {
        self.records += 1;
        let done = self.records.saturating_sub(crate::swapchain::FRAMES_IN_FLIGHT as u64 + 2);
        let d = self.device.clone();
        self.staged.retain(|&(b, m, at)| {
            if at > done {
                return true;
            }
            unsafe {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            false
        });
        if !self.retired.is_empty() {
            let retired_done = self.records.saturating_sub(crate::swapchain::FRAMES_IN_FLIGHT as u64 + 1);
            let mut keep = Vec::with_capacity(self.retired.len());
            for (v, at) in std::mem::take(&mut self.retired) {
                if at > retired_done {
                    keep.push((v, at));
                } else {
                    destroy_volume_image(&d, v);
                }
            }
            self.retired = keep;
        }
        for (key, buffer, memory) in std::mem::take(&mut self.pending_data) {
            let Some(v) = self.images.get(&key) else {
                self.staged.push((buffer, memory, self.records));
                continue;
            };
            let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let barrier = |src_stage, src, dst_stage, dst| {
                [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(v.image)
                    .subresource_range(full_range())]
            };
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: v.desc.width, height: v.desc.height, depth: v.desc.depth });
            unsafe {
                let b = barrier(vk::PipelineStageFlags2::ALL_COMMANDS, rw, vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                d.cmd_copy_buffer_to_image(cmd, buffer, v.image, vk::ImageLayout::GENERAL, &[region]);
                let b = barrier(vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE, vk::PipelineStageFlags2::ALL_COMMANDS, rw);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            }
            self.staged.push((buffer, memory, self.records));
        }
    }

    /// Whether any image still waits for [`Self::init_fresh`].
    pub fn has_fresh(&self) -> bool {
        !self.fresh.is_empty()
    }

    /// Destroy every image (the GPU must be idle).
    pub fn destroy_all(&mut self) {
        let all: Vec<VolumeImage> = self
            .images
            .drain()
            .map(|(_, v)| v)
            .chain(self.retired.drain(..).map(|(v, _)| v))
            .collect();
        for v in all {
            destroy_volume_image(&self.device, v);
        }
        self.fresh.clear();
        let d = self.device.clone();
        for (b, m) in self.pending_data.drain(..).map(|(_, b, m)| (b, m)).chain(self.staged.drain(..).map(|(b, m, _)| (b, m))) {
            unsafe {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
        }
    }
}

impl Drop for VolumePool {
    fn drop(&mut self) {
        ACTIVE_VOLUME_POOLS.fetch_sub(1, Ordering::Relaxed);
        if !self.images.is_empty()
            || !self.retired.is_empty()
            || !self.pending_data.is_empty()
            || !self.staged.is_empty()
        {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            self.destroy_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BindlessResources, VkConfig};

    /// Live RX 7800 XT, VVL + sync validation on: volume images of the formats the title uses
    /// are created, bound at their sampled and storage indices, cleared and left in `GENERAL`.
    #[test]
    fn vulkan_live_volume_images_are_created_bound_and_cleared() {
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-Volumes".into(), ..Default::default() }).expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = BindlessResources::new(&vk).expect("bindless sets");
            let mut pool = VolumePool::new(&vk);
            // The cluster light masks (R32_UINT 80x45x64) and the other measured formats:
            // R11G11B10_FLOAT, R10G10B10A2_UNORM, RGBA16F, R8_UINT, R16_FLOAT, R8_UNORM, RG16F, RGBA8.
            let shapes = [(42u32, 80u32, 45u32, 64u32), (26, 160, 90, 68), (24, 160, 90, 68), (10, 64, 64, 64), (62, 8, 8, 40), (54, 64, 64, 32), (61, 80, 45, 64), (34, 66, 66, 66), (28, 32, 16, 64)];
            for (i, (fmt, w, h, d)) in shapes.into_iter().enumerate() {
                let desc = VolumeDesc { key: 0x1000 + i as u64, width: w, height: h, depth: d, dxgi_format: fmt, srv_index: 0, storage_index: 1 + i as u32 };
                let view = pool.ensure(&vk, &desc).unwrap_or_else(|e| panic!("DXGI {fmt}: {e:#}")).expect("new image");
                bindless.write_volume(0, desc.storage_index, view).expect("storage slot");
                // The same shape again: nothing new; with a sampled index: the binding is due.
                assert!(pool.ensure(&vk, &desc).unwrap().is_none());
                let srv = VolumeDesc { srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + i as u32, storage_index: 0, ..desc };
                let again = pool.ensure(&vk, &srv).unwrap().expect("index added");
                assert_eq!(again, view, "same image");
                let d = pool.get(desc.key).unwrap().desc;
                assert_eq!((d.srv_index, d.storage_index), (srv.srv_index, desc.storage_index), "both indices kept");
                bindless.write_volume(d.srv_index, d.storage_index, view).expect("both bindings");
            }
            assert_eq!(pool.len(), shapes.len());
            // A re-shaped key replaces its image; an unusable extent and index are refused.
            let re = VolumeDesc { key: 0x1000, width: 16, height: 16, depth: 16, dxgi_format: 42, srv_index: 0, storage_index: 1 };
            assert!(pool.ensure(&vk, &re).unwrap().is_some());
            assert_eq!(pool.len(), shapes.len());
            assert!(pool.ensure(&vk, &VolumeDesc { key: 0x9000, depth: 0, ..re }).is_err());
            assert!(pool.ensure(&vk, &VolumeDesc { key: 0x9001, width: MAX_VOLUME_EDGE + 1, ..re }).is_err());
            assert!(bindless.write_volume(5, 0, pool.get(0x1000).unwrap().view).is_err(), "index below the frontend range");
            assert!(bindless.write_volume(0, crate::textures::MAX_STORAGE_IMAGES, pool.get(0x1000).unwrap().view).is_err());

            // First-use initialisation in a real command buffer.
            let d = &vk.device;
            unsafe {
                let cp = d
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
                    .unwrap();
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1)).unwrap()[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                assert!(pool.has_fresh());
                pool.init_fresh(cmd);
                assert!(!pool.has_fresh());
                d.end_command_buffer(cmd).unwrap();
                let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
                {
                    let q = vk.graphics_queue.lock().unwrap();
                    d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
                }
                d.device_wait_idle().unwrap();
                d.destroy_command_pool(cp, None);
            }
            pool.destroy_all();
            assert!(pool.is_empty());
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }

    #[test]
    fn vulkan_live_retired_volumes_freed_after_frames_in_flight() {
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-VolumesRetire".into(), ..Default::default() })
            .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut pool = VolumePool::new(&vk);
            let d0 = VolumeDesc { key: 0x2000, width: 16, height: 16, depth: 16, dxgi_format: 42, srv_index: 0, storage_index: 1 };
            let d1 = VolumeDesc { width: 32, height: 32, depth: 16, ..d0 };
            assert!(pool.ensure(&vk, &d0).unwrap().is_some());
            assert!(pool.ensure(&vk, &d1).unwrap().is_some());
            assert_eq!(pool.retired.len(), 1, "replaced volume enters retired queue");

            let d = &vk.device;
            let cp = unsafe {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute),
                    None,
                )
            }
            .unwrap();
            let cmd = unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1),
                )
            }
            .unwrap()[0];
            unsafe { d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap() };
            pool.init_fresh(cmd);
            // Advance `FRAMES_IN_FLIGHT + 1` frames: retired volume stays alive while frames could be in flight.
            for _ in 0..(crate::swapchain::FRAMES_IN_FLIGHT + 1) {
                pool.record_uploads(cmd);
                assert_eq!(pool.retired.len(), 1, "retired volume must stay alive across FRAMES_IN_FLIGHT");
            }
            // One more frame completes the window -> retired volume is freed immediately.
            pool.record_uploads(cmd);
            assert!(pool.retired.is_empty(), "retired volume must be freed once FRAMES_IN_FLIGHT + 2 frames elapse");
            unsafe {
                d.end_command_buffer(cmd).unwrap();
                let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
                {
                    let q = vk.graphics_queue.lock().unwrap();
                    d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
                }
                d.device_wait_idle().unwrap();
                d.destroy_command_pool(cp, None);
            }
            pool.destroy_all();
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }
}
